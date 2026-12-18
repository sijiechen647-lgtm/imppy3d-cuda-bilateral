"""Benchmark fused bilateral+threshold CUDA kernel against split kernels."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "outputs" / "gpu"))
from bilateral_gpu import (BINS, EXT, SIGMA_COLOR, SIGMA_SPATIAL, THRESH,
                           W_SIZE, GPUBackend, compute_color_lut,
                           compute_range_lut, normalize_like_official)

FUSED_SRC = r'''
extern "C" {
__device__ __forceinline__ long long color_bin_of(double dist, double dist_scale, int max_bin) {
    double x = dist * dist_scale;
    long long b = (long long)x;
    return b > (long long)max_bin ? (long long)max_bin : b;
}
__global__ void bilateral_threshold_fused(
        const double* __restrict__ img,
        const double* __restrict__ color_lut,
        const double* __restrict__ range_lut,
        unsigned char* __restrict__ out,
        int rows, int cols, int win_size, int bins, int ext,
        double dist_scale, int thresh) {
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
            double rw = range_lut[kr * win_size + kc];
            double cw = color_lut[color_bin_of(dist, dist_scale, max_bin)];
            double w = rw * cw;
            sum += val * w;
            wsum += w;
        }
    }
    double ubyte_value = nearbyint((sum / wsum) * 255.0);
    out[(size_t)r * cols + c] =
        (ubyte_value > (double)thresh) ? (unsigned char)255 : (unsigned char)0;
}
}
'''


def make_fused(cp):
    return cp.RawKernel(FUSED_SRC, "bilateral_threshold_fused")


def run_fused(cp, kernel, volume, max_values, color_luts, range_lut):
    n, rows, cols = volume.shape
    d_img = cp.asarray(volume, dtype=cp.float64)
    d_color = cp.asarray(color_luts, dtype=cp.float64)
    d_range = cp.asarray(range_lut, dtype=cp.float64)
    d_out = cp.empty((n, rows, cols), dtype=cp.uint8)
    block = (16, 16)
    grid = ((cols + 15) // 16, (rows + 15) // 16)
    stream = cp.cuda.Stream()
    with stream:
        for m in range(n):
            ds = (BINS // 1) / float(max_values[m])
            kernel(grid, block, (d_img[m].data, d_color[m].data,
                                 d_range.data, d_out[m].data,
                                 np.int32(rows), np.int32(cols),
                                 np.int32(W_SIZE), np.int32(BINS), np.int32(EXT),
                                 np.float64(ds), np.int32(THRESH)), stream=stream)
    stream.synchronize()
    return d_out


def main():
    import cupy as cp
    data = ROOT / "data" / "powder_particles_256" / "powder_256_3d_flipz.npy"
    raw = np.load(data)
    norm = normalize_like_official(raw)
    volume = np.ascontiguousarray(norm.astype(np.float64) / 255.0)
    max_values = np.max(volume, axis=(1, 2)).astype(np.float64)
    color_luts = np.stack([compute_color_lut(v) for v in max_values])
    range_lut = compute_range_lut()
    backend = GPUBackend()
    fused = make_fused(cp)
    reference = np.load(ROOT / "outputs" / "cpu" / "binary_core_flipz.npy")

    # Compile/warm up both paths before measuring.
    backend.bilateral_volume(volume[:1], max_values[:1], color_luts[:1], range_lut, "naive")
    run_fused(cp, fused, volume[:1], max_values[:1], color_luts[:1], range_lut)
    cp.cuda.Stream.null.synchronize()

    split_times, fused_times = [], []
    split_out = fused_out = None
    for _ in range(5):
        t0 = time.perf_counter()
        d = backend.bilateral_volume(volume, max_values, color_luts, range_lut, "naive")
        split_out = cp.asnumpy(backend.threshold_volume(d))
        cp.cuda.Stream.null.synchronize()
        split_times.append(time.perf_counter() - t0)
        del d
        t0 = time.perf_counter()
        fused_out = cp.asnumpy(run_fused(cp, fused, volume, max_values, color_luts, range_lut))
        fused_times.append(time.perf_counter() - t0)

    result = {
        "status": "success",
        "input_shape": list(raw.shape),
        "gpu": backend.name,
        "params": {"win_size": W_SIZE, "spatial_taps": (2 * EXT + 1) ** 2,
                   "threshold": THRESH, "dtype": "float64"},
        "split_bilateral_then_threshold_seconds": {"values": split_times,
            "median": float(np.median(split_times))},
        "fused_bilateral_threshold_seconds": {"values": fused_times,
            "median": float(np.median(fused_times))},
        "speedup_fused_vs_split": float(np.median(split_times) / np.median(fused_times)),
        "binary_mismatch_fused_vs_split": int(np.count_nonzero(fused_out != split_out)),
        "binary_mismatch_fused_vs_cpu": int(np.count_nonzero(fused_out != reference)),
        "binary_values": np.unique(fused_out).tolist(),
        "nonzero_voxels": int(np.count_nonzero(fused_out)),
        "note": "Split includes bilateral kernel plus threshold kernel; fused writes uint8 binary output directly. Timings include device allocation/upload/download for both paths and exclude first compilation warmup.",
    }
    out = ROOT / "outputs" / "fused_benchmark.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
