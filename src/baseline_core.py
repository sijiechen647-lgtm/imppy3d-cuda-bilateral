"""
IMPPY3D 官方合成粉末示例的核心 CPU 热循环基线（可独立运行）。

完全复刻官方 segment_3D_powder_particles.py 中
"REDUCE IMAGE NOISE AND THRESHOLD" 一段的运算与参数：

    imgs = normalize_histogram(imgs)                  # cv2 NORM_MINMAX, 全局
    imgs_64bit = img_as_float(imgs)                   # uint8 -> float64 [0,1]
    for m, cur_img in enumerate(imgs_64bit):
        img_temp = rest.denoise_bilateral(cur_img,
                       win_size=12, sigma_color=0.1, sigma_spatial=16)
        img_temp = img_as_ubyte(img_temp)
        img_mask = img_temp > 100
        img_temp = img_as_ubyte(img_mask)
        imgs[m] = img_temp.copy()

输入为官方仓库同一份 256^3 TIFF 序列生成的 .npy（flipz=True 后的顺序）。
用法（隔离 venv 的 python）：
    python outputs/cpu/baseline_core.py
    python outputs/cpu/baseline_core.py --n 8          # 快速烟测
    python outputs/cpu/baseline_core.py --input raw    # 用未翻转原始数据
"""
import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import cv2
import numpy as np
from skimage import img_as_float, img_as_ubyte, restoration as rest

WORKSPACE = Path(__file__).resolve().parents[1]
DATA = WORKSPACE / "data" / "powder_particles_256"
OUT = WORKSPACE / "outputs" / "cpu"
TIMING = OUT / "core_timing.json"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_like_official(imgs):
    """等价于 imppy3d.cv_processing_wrappers.normalize_histogram(quiet=True)。

    官方先 reshape 成 (num_imgs*num_rows, num_cols) 再对整块做 cv2 NORM_MINMAX，
    等价于对整个 volume 做一次全局 min-max 拉伸到 uint8 [0,255]。
    """
    img = imgs.copy()
    img[img < 0] = 0
    img[img > 255] = 255
    out = img.copy()
    cv2.normalize(img, out, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    return out


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", choices=["flipz", "raw"], default="flipz",
                   help="使用 flipz=True(官方) 或原始文件顺序的数据")
    p.add_argument("--n", type=int, default=0,
                   help="只处理前 n 个切片做烟测；0 表示全部 256")
    return p.parse_args()


def main():
    args = parse_args()
    np.random.seed(0)  # 固定随机性（本流程本身无随机步骤，仅为可复现）

    src = DATA / ("powder_256_3d_flipz.npy" if args.input == "flipz"
                  else "powder_256_3d_raw.npy")
    imgs = np.load(src)
    assert imgs.shape == (256, 256, 256) and imgs.dtype == np.uint8

    # 完整输入校验（与 data_manifest.json 对齐）
    input_sha256 = sha256_file(src)

    n = args.n if args.n > 0 else imgs.shape[0]
    n = min(n, imgs.shape[0])
    work = imgs[:n].copy()

    t0 = time.perf_counter()
    work = normalize_like_official(work)
    t_norm = time.perf_counter() - t0

    t0 = time.perf_counter()
    imgs_64bit = img_as_float(work)
    t_float = time.perf_counter() - t0

    # ---- 官方热循环 ----
    w_size, sig_col, sig_spt, thresh = 12, 0.1, 16, 100
    per_slice = []
    binary = np.empty_like(work)
    t_loop_start = time.perf_counter()
    for m, cur_img in enumerate(imgs_64bit):
        ts = time.perf_counter()
        img_temp = rest.denoise_bilateral(cur_img, win_size=w_size,
                    sigma_color=sig_col, sigma_spatial=sig_spt)
        img_temp = img_as_ubyte(img_temp)
        img_mask = img_temp > thresh
        binary[m] = img_as_ubyte(img_mask)
        per_slice.append(time.perf_counter() - ts)
    t_loop = time.perf_counter() - t_loop_start

    # ---- 正确性检查 ----
    uniq = np.unique(binary)
    assert set(uniq.tolist()).issubset({0, 255}), f"二值输出异常: {uniq}"

    # 复算第 0 片，验证确定性（相同输入 -> 相同输出）
    ref = rest.denoise_bilateral(imgs_64bit[0], win_size=w_size,
            sigma_color=sig_col, sigma_spatial=sig_spt)
    ref = img_as_ubyte(ref) > thresh
    assert np.array_equal(binary[0] > 0, ref), "单片复算不一致"

    out_npy = OUT / ("binary_core_flipz.npy" if args.input == "flipz"
                     else "binary_core_raw.npy") if n == 256 else \
              OUT / f"binary_core_{args.input}_n{n}.npy"
    np.save(out_npy, binary)

    arr = np.asarray(per_slice)
    result = {
        "status": "success",
        "script": "outputs/cpu/baseline_core.py",
        "pipeline": "official segment_3D_powder_particles.py hot loop (bilateral + threshold)",
        "input": {
            "path": str(src), "sha256": input_sha256,
            "shape": list(imgs.shape), "dtype": str(imgs.dtype),
            "variant": args.input,
        },
        "params": {"win_size": w_size, "sigma_color": sig_col,
                   "sigma_spatial": sig_spt, "threshold": thresh},
        "slices_processed": n,
        "seconds": {
            "normalize_histogram": t_norm,
            "img_as_float": t_float,
            "bilateral_threshold_loop_total": t_loop,
            "end_to_end": t_norm + t_float + t_loop,
        },
        "per_slice_seconds": {
            "first": per_slice[0], "last": per_slice[-1],
            "mean": float(arr.mean()), "median": float(np.median(arr)),
            "min": float(arr.min()), "max": float(arr.max()),
            "std": float(arr.std()),
            "all": [float(x) for x in per_slice],
        },
        "throughput": {
            "slices_per_sec": n / t_loop,
            "Mvoxels_per_sec": n * 256 * 256 / t_loop / 1e6,
        },
        "output": {
            "path": str(out_npy), "shape": list(binary.shape),
            "dtype": str(binary.dtype), "unique_values": uniq.tolist(),
            "nonzero_voxels": int(np.count_nonzero(binary)),
        },
        "correctness": {
            "binary_only_0_255": True,
            "single_slice_recompute_matches": True,
            "note": "逐片与官方参数、顺序一致；归一化用等效 cv2 实现而非 import imppy3d",
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor() or "unknown",
            "cpu_count_logical": os.cpu_count(),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "skimage": __import__("skimage").__version__,
        },
    }
    with open(TIMING, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(json.dumps({k: v for k, v in result.items() if k != "per_slice_seconds"},
                     indent=2, ensure_ascii=False))
    print(f"\nper-slice mean/median/min/max = {arr.mean():.4f}/"
          f"{np.median(arr):.4f}/{arr.min():.4f}/{arr.max():.4f} s")


if __name__ == "__main__":
    main()
