"""
CUDA 双边滤波（朴素 / shared tile）实测 —— 严格对齐 scikit-image 0.20.0

对齐依据（见 reference/ 目录）：
  skimage/restoration/_denoise.py::denoise_bilateral / _compute_color_lut /
  _compute_spatial_lut，以及 skimage/restoration/_denoise_cy.pyx::_denoise_bilateral。

关键语义（win_size=12, sigma_color=0.1, sigma_spatial=16, bins=10000）：
  1) skimage 先用 np.atleast_3d 把 (256,256) 变成 (256,256,1)，dims=1。
  2) window_ext = (win_size-1)/2 = 5（C 整数除法）=> 实际循环 wr,wc ∈ [-5,5]，
     即 11x11=121 个抽头；kr=wr+5, kc=wc+5。
  3) range_lut 由 np.arange(-win_size//2, win_size//2+1) = -6..6 构造，形状 13x13=169，
     但 Cython 用 stride=win_size(12) 索引：range_lut[kr*12+kc]（skimage 偶数窗口 quirk，必须复现）。
  4) dist_scale = bins/dims/max_value = 10000/max_value（dims=1，C 整数除法后为 double）。
     color_lut_bin = min(int(dist*dist_scale), bins-1)，截断向零（dist>=0 即 floor）。
  5) max_value 是“该切片 img_as_float 后的最大值”，逐切片计算 => color_lut 逐切片重算。
  6) mode='constant', cval=0：越界像素取 0。
  7) 输出 img_as_ubyte = np.rint(v*255).astype(uint8)（round-half-to-even），再 >100 -> 0/255。

实现：CuPy RawKernel（NVRTC 运行时编译，不改驱动、不需 nvcc）。全程 double 运算以逐位对齐 skimage。

用法（隔离 venv）：
  outputs/gpu/env/Scripts/python.exe outputs/gpu/bilateral_gpu.py
  outputs/gpu/env/Scripts/python.exe outputs/gpu/bilateral_gpu.py --slices 16 --repeats 3
"""
import argparse
import ctypes
import hashlib
import json
import platform
import time
import traceback
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
DATA = WORKSPACE / "data" / "powder_particles_256" / "powder_256_3d_flipz.npy"
OUT = WORKSPACE / "outputs" / "gpu"
REF_BINARY = WORKSPACE / "outputs" / "cpu" / "binary_core_flipz.npy"

W_SIZE = 12
SIGMA_COLOR = 0.1
SIGMA_SPATIAL = 16.0
BINS = 10000
THRESH = 100
EXT = (W_SIZE - 1) // 2  # 5


# ---------------------------------------------------------------------------
# 数据 / LUT（严格复刻 baseline_core.py 与 skimage wrapper）
# ---------------------------------------------------------------------------
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_like_official(imgs):
    """等价于 baseline_core.normalize_like_official（cv2 NORM_MINMAX, CV_8U）。"""
    import cv2
    img = imgs.copy()
    img[img < 0] = 0
    img[img > 255] = 255
    out = img.copy()
    cv2.normalize(img, out, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    return out


def compute_range_lut():
    """直接调用 skimage 0.20 的 _compute_spatial_lut，保证逐位一致。"""
    from skimage.restoration._denoise import _compute_spatial_lut
    return np.ascontiguousarray(
        _compute_spatial_lut(W_SIZE, SIGMA_SPATIAL, dtype=np.float64), dtype=np.float64)


def compute_color_lut(max_value):
    """直接调用 skimage 0.20 的 _compute_color_lut；max_value 逐切片。"""
    from skimage.restoration._denoise import _compute_color_lut
    return np.ascontiguousarray(
        _compute_color_lut(BINS, SIGMA_COLOR, max_value, dtype=np.float64), dtype=np.float64)


# ---------------------------------------------------------------------------
# CPU 串行参考：向量化 121 抽头，逐抽头累加顺序与 Cython 完全一致
# ---------------------------------------------------------------------------
def serial_bilateral_slice(img, max_value, color_lut, range_lut):
    """img: (rows, cols) float64。返回 float64 去噪结果。"""
    rows, cols = img.shape
    total = np.zeros_like(img)
    wsum = np.zeros_like(img)
    dist_scale = (BINS // 1) / max_value  # dims=1，C 整数除法 BINS/dims
    max_bin = BINS - 1
    for wr in range(-EXT, EXT + 1):
        kr = wr + EXT
        rr0, rr1 = max(0, -wr), min(rows, rows - wr)
        for wc in range(-EXT, EXT + 1):
            kc = wc + EXT
            cc0, cc1 = max(0, -wc), min(cols, cols - wc)
            val = np.zeros_like(img)
            if rr1 > rr0 and cc1 > cc0:
                val[rr0:rr1, cc0:cc1] = img[rr0 + wr:rr1 + wr, cc0 + wc:cc1 + wc]
            t = img - val
            dist = np.sqrt(t * t)
            bin_idx = np.minimum((dist * dist_scale).astype(np.int64), max_bin)
            rw = range_lut[kr * W_SIZE + kc]
            weight = rw * color_lut[bin_idx]
            total += val * weight
            wsum += weight
    return total / wsum


def to_binary(float_img):
    """img_as_ubyte(x) > THRESH，np.rint = round-half-to-even。"""
    from skimage.util import img_as_ubyte
    return (img_as_ubyte(float_img) > THRESH).astype(np.uint8) * 255


# ---------------------------------------------------------------------------
# CUDA 核（double 精度，逐位对齐；禁用 fast-math）
# ---------------------------------------------------------------------------
KERNEL_SRC = r'''
extern "C" {

__device__ __forceinline__ long long color_bin_of(double dist, double dist_scale, int max_bin) {
    double x = dist * dist_scale;
    long long b = (long long)x;          // C 转换：截断向零；dist>=0 时为 floor
    return b > (long long)max_bin ? (long long)max_bin : b;
}

// 朴素：每线程一个输出像素，121 次全局内存读取
__global__ void bilateral_naive(
        const double* __restrict__ img,
        const double* __restrict__ color_lut,
        const double* __restrict__ range_lut,
        double* __restrict__ out,
        int rows, int cols, int win_size, int bins, int ext, double dist_scale) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= rows || c >= cols) return;
    double centre = img[(size_t)r * cols + c];
    double sum = 0.0, wsum = 0.0;
    int max_bin = bins - 1;
    for (int wr = -ext; wr <= ext; ++wr) {
        int rr = r + wr;
        int kr = wr + ext;
        for (int wc = -ext; wc <= ext; ++wc) {
            int cc = c + wc;
            int kc = wc + ext;
            double val = 0.0;
            if (rr >= 0 && rr < rows && cc >= 0 && cc < cols)
                val = img[(size_t)rr * cols + cc];
            double t = centre - val;
            double dist = sqrt(t * t);
            double range_weight = range_lut[kr * win_size + kc];
            double color_weight = color_lut[color_bin_of(dist, dist_scale, max_bin)];
            double w = range_weight * color_weight;
            sum += val * w;
            wsum += w;
        }
    }
    out[(size_t)r * cols + c] = sum / wsum;
}

// shared tile：块内协作加载 tile+halo 到 shared memory，121 次读取转为 shared 读取
__global__ void bilateral_shared(
        const double* __restrict__ img,
        const double* __restrict__ color_lut,
        const double* __restrict__ range_lut,
        double* __restrict__ out,
        int rows, int cols, int win_size, int bins, int ext, double dist_scale) {
    extern __shared__ double tile[];
    int bx = blockDim.x, by = blockDim.y;
    int sW = bx + 2 * ext;
    int tx = threadIdx.x, ty = threadIdx.y;
    // 协作加载 (bx+2*ext) x (by+2*ext)，越界填 0
    for (int y = ty; y < by + 2 * ext; y += by) {
        int rr = (int)blockIdx.y * by + y - ext;
        for (int x = tx; x < bx + 2 * ext; x += bx) {
            int cc = (int)blockIdx.x * bx + x - ext;
            tile[y * sW + x] = (rr >= 0 && rr < rows && cc >= 0 && cc < cols)
                               ? img[(size_t)rr * cols + cc] : 0.0;
        }
    }
    __syncthreads();
    int c = (int)blockIdx.x * bx + tx;
    int r = (int)blockIdx.y * by + ty;
    if (r >= rows || c >= cols) return;
    int sy = ty + ext, sx = tx + ext;
    double centre = tile[sy * sW + sx];
    double sum = 0.0, wsum = 0.0;
    int max_bin = bins - 1;
    for (int wr = -ext; wr <= ext; ++wr) {
        int kr = wr + ext;
        for (int wc = -ext; wc <= ext; ++wc) {
            int kc = wc + ext;
            double val = tile[(sy + wr) * sW + (sx + wc)];
            double t = centre - val;
            double dist = sqrt(t * t);
            double range_weight = range_lut[kr * win_size + kc];
            double color_weight = color_lut[color_bin_of(dist, dist_scale, max_bin)];
            double w = range_weight * color_weight;
            sum += val * w;
            wsum += w;
        }
    }
    out[(size_t)r * cols + c] = sum / wsum;
}

// img_as_ubyte(x) > THRESH：np.rint 默认为 round-half-to-even，CUDA nearbyint 同语义
__global__ void threshold_kernel(const double* __restrict__ img,
                                 unsigned char* __restrict__ out,
                                 long long n, int thresh) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double v = nearbyint(img[i] * 255.0);
    out[i] = (v > (double)thresh) ? (unsigned char)255 : (unsigned char)0;
}

} // extern "C"
'''


class GPUBackend:
    def __init__(self):
        import cupy as cp
        self.cp = cp
        self.k_naive = cp.RawKernel(KERNEL_SRC, "bilateral_naive")
        self.k_shared = cp.RawKernel(KERNEL_SRC, "bilateral_shared")
        self.k_thresh = cp.RawKernel(KERNEL_SRC, "threshold_kernel")
        dev = cp.cuda.Device()
        self.props = dev.attributes
        self.name = cp.cuda.runtime.getDeviceProperties(0)["name"]
        if isinstance(self.name, bytes):
            self.name = self.name.decode("utf-8", "replace")

    def info(self):
        p = self.props
        keys = ["MultiProcessorCount", "MaxThreadsPerBlock", "SharedMemPerBlock",
                "MaxThreadsPerMultiProcessor", "ComputeCapabilityMajor",
                "ComputeCapabilityMinor", "TotalGlobalMem"]
        return {k: p[k] for k in keys if k in p}

    @staticmethod
    def _grid(cp, rows, cols, block):
        return ((cols + block[0] - 1) // block[0],
                (rows + block[1] - 1) // block[1])

    def bilateral_volume(self, volume_float, max_values, color_luts, range_lut, variant):
        """对整卷 (n,256,256) 逐切片跑双边核，返回 (n,256,256) float64 GPU 数组。
        max_values/color_luts 为主机端逐切片数据，先一次性上传，计时仅含 kernel。"""
        cp = self.cp
        n, rows, cols = volume_float.shape
        d_img = cp.asarray(volume_float, dtype=cp.float64)
        d_out = cp.empty_like(d_img)
        d_color = cp.asarray(color_luts, dtype=cp.float64)
        d_range = cp.asarray(range_lut, dtype=cp.float64)
        block = (16, 16)
        grid = self._grid(cp, rows, cols, block)
        kernel = self.k_naive if variant == "naive" else self.k_shared
        shared_bytes = (block[0] + 2 * EXT) * (block[1] + 2 * EXT) * 8 if variant == "shared" else 0
        stream = cp.cuda.Stream()
        with stream:
            for m in range(n):
                ds = (BINS // 1) / float(max_values[m])
                args = (d_img[m].data,
                        d_color[m].data,
                        d_range.data,
                        d_out[m].data,
                        np.int32(rows), np.int32(cols), np.int32(W_SIZE),
                        np.int32(BINS), np.int32(EXT), np.float64(ds))
                if variant == "shared":
                    kernel(grid, block, args, shared_mem=shared_bytes, stream=stream)
                else:
                    kernel(grid, block, args, stream=stream)
        return d_out

    def threshold_volume(self, d_img):
        cp = self.cp
        n = d_img.shape[0]
        d_out = cp.empty((n,) + d_img.shape[1:], dtype=cp.uint8)
        blk = 256
        grid = ((d_img.size + blk - 1) // blk,)
        self.k_thresh(grid, (blk,),
                      (d_img.data,
                       d_out.data,
                       np.int64(d_img.size), np.int32(THRESH)))
        return d_out

    def timed_bilateral(self, volume_float, max_values, color_luts,
                        range_lut, variant):
        """用 CUDA event 计时 bilateral_volume；返回 (GPU 数组, event秒, wall秒)。"""
        cp = self.cp
        start = cp.cuda.Event()
        end = cp.cuda.Event()
        t0 = time.perf_counter()
        start.record()
        d = self.bilateral_volume(volume_float, max_values, color_luts,
                                  range_lut, variant)
        end.record()
        end.synchronize()
        wall = time.perf_counter() - t0
        return d, cp.cuda.get_elapsed_time(start, end) / 1000.0, wall

    def per_slice_bilateral(self, volume_float, max_values, color_luts,
                            range_lut, variant):
        """同一批次内逐切片 CUDA event 计时（真实 GPU 时间，非估算）。
        返回 (GPU 数组, 每切片秒数列表)。"""
        cp = self.cp
        n, rows, cols = volume_float.shape
        d_img = cp.asarray(volume_float, dtype=cp.float64)
        d_out = cp.empty_like(d_img)
        d_color = cp.asarray(color_luts, dtype=cp.float64)
        d_range = cp.asarray(range_lut, dtype=cp.float64)
        block = (16, 16)
        grid = self._grid(cp, rows, cols, block)
        kernel = self.k_naive if variant == "naive" else self.k_shared
        shared_bytes = (block[0] + 2 * EXT) * (block[1] + 2 * EXT) * 8 if variant == "shared" else 0
        events = []
        stream = cp.cuda.Stream()
        with stream:
            for m in range(n):
                s = cp.cuda.Event()
                e = cp.cuda.Event()
                s.record(stream)
                ds = (BINS // 1) / float(max_values[m])
                args = (d_img[m].data,
                        d_color[m].data,
                        d_range.data,
                        d_out[m].data,
                        np.int32(rows), np.int32(cols), np.int32(W_SIZE),
                        np.int32(BINS), np.int32(EXT), np.float64(ds))
                if variant == "shared":
                    kernel(grid, block, args, shared_mem=shared_bytes, stream=stream)
                else:
                    kernel(grid, block, args, stream=stream)
                e.record(stream)
                events.append((s, e))
        stream.synchronize()
        return d_out, [cp.cuda.get_elapsed_time(s, e) / 1000.0 for s, e in events]


# ---------------------------------------------------------------------------
# 计时工具
# ---------------------------------------------------------------------------
def measure_callable(fn, repeats, warmup=1):
    """返回每次耗时列表（秒），fn 内部自行同步。"""
    times = []
    for _ in range(warmup):
        fn()
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return times


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slices", type=int, default=0, help="0=全部256；>0 只测前 n 片")
    ap.add_argument("--repeats", type=int, default=5, help="每种实现的重复测量次数")
    ap.add_argument("--no-gt", action="store_true", help="跳过 skimage 全量 ground truth（仅调试用）")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "reference").mkdir(parents=True, exist_ok=True)
    report = {"status": "running", "script": "outputs/gpu/bilateral_gpu.py"}
    try:
        import cupy as cp
        from skimage import restoration as rest
        import skimage
        import cv2

        backend = GPUBackend()
        sync = cp.cuda.Stream().synchronize

        raw = np.load(DATA)
        assert raw.shape == (256, 256, 256) and raw.dtype == np.uint8
        n = args.slices if args.slices > 0 else raw.shape[0]
        n = min(n, raw.shape[0])
        norm = normalize_like_official(raw[:n])
        vol_float = np.ascontiguousarray(norm.astype(np.float64) / 255.0)

        max_values = np.array([vol_float[m].max() for m in range(n)], dtype=np.float64)
        color_luts = np.stack([compute_color_lut(max_values[m]) for m in range(n)])
        range_lut = compute_range_lut()

        report["environment"] = {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor() or "unknown",
            "numpy": np.__version__,
            "skimage": skimage.__version__,
            "opencv": cv2.__version__,
            "cupy": cp.__version__,
            "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
            "driver_version": cp.cuda.runtime.driverGetVersion(),
        }
        report["gpu"] = {"name": backend.name, "properties": backend.info(),
                         "nvidia_smi_note": "见 outputs/gpu/nvidia_smi.txt"}
        report["input"] = {
            "path": str(DATA), "sha256": sha256_file(DATA),
            "shape": list(raw.shape), "dtype": str(raw.dtype),
            "slices_used": n,
        }
        report["params"] = {"win_size": W_SIZE, "sigma_color": SIGMA_COLOR,
                            "sigma_spatial": SIGMA_SPATIAL, "bins": BINS,
                            "threshold": THRESH,
                            "window_ext": EXT,
                            "spatial_taps": (2 * EXT + 1) ** 2,
                            "range_lut_shape": [W_SIZE + 1, W_SIZE + 1],
                            "range_lut_stride": W_SIZE}

        # ---------------- 正确性：skimage ground truth ----------------
        gt_float = []
        gt_binary = np.empty((n, 256, 256), dtype=np.uint8)
        gt_times = []
        for m in range(n):
            t0 = time.perf_counter()
            d = rest.denoise_bilateral(vol_float[m], win_size=W_SIZE,
                                       sigma_color=SIGMA_COLOR,
                                       sigma_spatial=SIGMA_SPATIAL)
            gt_times.append(time.perf_counter() - t0)
            gt_binary[m] = to_binary(d)
            if m in {0, n // 4, n // 2, (3 * n) // 4, n - 1}:
                gt_float.append((m, np.ascontiguousarray(d)))

        # ---------------- CPU 串行参考 ----------------
        serial_times = measure_callable(
            lambda: [serial_bilateral_slice(vol_float[m], max_values[m],
                                            color_luts[m], range_lut) for m in range(n)],
            repeats=args.repeats, warmup=0)
        serial_out = np.stack(
            [serial_bilateral_slice(vol_float[m], max_values[m], color_luts[m], range_lut)
             for m in range(n)])
        report["cpu_serial"] = {
            "seconds_per_run": serial_times,
            "seconds_median": float(np.median(serial_times)),
            "method": "numpy 向量化 121 抽头，逐抽头累加顺序与 _denoise_cy.pyx 一致",
        }

        # ---------------- GPU naive / shared ----------------
        gpu_results = {}
        gpu_outputs = {}
        for variant in ("naive", "shared"):
            # 预热：触发 NVRTC 编译（不计入测量）
            backend.bilateral_volume(vol_float[:1], max_values[:1],
                                     color_luts[:1], range_lut, variant)
            sync()
            event_times, wall_times = [], []
            for rep in range(args.repeats):
                _d, ev, wl = backend.timed_bilateral(
                    vol_float, max_values, color_luts, range_lut, variant)
                event_times.append(ev)
                wall_times.append(wl)
            # 真实逐切片 CUDA event 时间（单次批次内测量）
            d_out, per_slice = backend.per_slice_bilateral(
                vol_float, max_values, color_luts, range_lut, variant)
            ps = np.asarray(per_slice)
            out = cp.asnumpy(d_out)
            db = cp.asnumpy(backend.threshold_volume(d_out))
            gpu_outputs[variant] = (out, db)
            gpu_results[variant] = {
                "cuda_event_seconds_per_run": event_times,
                "cuda_event_seconds_median": float(np.median(event_times)),
                "wall_seconds_per_run": wall_times,
                "wall_seconds_median": float(np.median(wall_times)),
                "per_slice_seconds": {
                    "first": float(ps[0]), "last": float(ps[-1]),
                    "mean": float(ps.mean()), "median": float(np.median(ps)),
                    "min": float(ps.min()), "max": float(ps.max()),
                    "all": [float(x) for x in ps],
                },
                "speedup_vs_cpu_serial": float(np.median(serial_times) /
                                               np.median(event_times)),
                "speedup_vs_skimage_loop": float(sum(gt_times) /
                                                 np.median(event_times)),
            }

        # ---------------- 正确性汇总 ----------------
        correctness = {}
        for variant, (out, db) in gpu_outputs.items():
            diffs = []
            for m, ref in gt_float:
                diffs.append(float(np.max(np.abs(out[m] - ref))))
            corr = {
                "float_max_abs_diff_vs_skimage_sampled": diffs,
                "binary_mismatch_vs_skimage_gt": int(np.count_nonzero(db != gt_binary)),
                "binary_nonzero": int(np.count_nonzero(db)),
                "gt_binary_nonzero": int(np.count_nonzero(gt_binary)),
                "values_unique": np.unique(db).tolist(),
            }
            if REF_BINARY.exists():
                refb = np.load(REF_BINARY)[:n]
                corr["binary_mismatch_vs_cpu_baseline_npy"] = int(np.count_nonzero(db != refb))
            correctness[variant] = corr
        serial_bin = np.stack([to_binary(serial_out[m]) for m in range(n)])
        correctness["cpu_serial"] = {
            "float_max_abs_diff_vs_skimage_sampled": [
                float(np.max(np.abs(serial_out[m] - ref))) for m, ref in gt_float],
            "binary_mismatch_vs_skimage_gt": int(np.count_nonzero(serial_bin != gt_binary)),
        }
        report["correctness"] = correctness
        report["skimage_gt"] = {
            "loop_seconds_total": float(sum(gt_times)),
            "per_slice_mean": float(np.mean(gt_times)),
            "used_all_slices": not args.no_gt,
        }
        np.save(OUT / "gpu_binary_naive.npy", gpu_outputs["naive"][1][:n])
        np.save(OUT / "gpu_binary_shared.npy", gpu_outputs["shared"][1][:n])
        np.save(OUT / "cpu_serial_binary.npy", serial_bin)

        report["results"] = gpu_results
        report["status"] = "success"
    except Exception as e:
        report["status"] = "failed"
        report["error"] = f"{type(e).__name__}: {e}"
        report["traceback"] = traceback.format_exc()
        print(report["traceback"])

    with open(OUT / "gpu_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in report.items() if k not in ("traceback",)},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
