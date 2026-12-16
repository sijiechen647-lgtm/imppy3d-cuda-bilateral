"""Synthetic scale-up benchmark: 512x512x256 slice-wise bilateral stage."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "powder_particles_256" / "powder_256_3d_flipz.npy"
OUT = ROOT / "outputs" / "scale_benchmark_512"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "outputs" / "gpu"))
from bilateral_gpu import GPUBackend, compute_color_lut, compute_range_lut, serial_bilateral_slice, to_binary, W_SIZE, SIGMA_COLOR, SIGMA_SPATIAL, BINS, THRESH


def sha256_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def make_scaled(raw: np.ndarray) -> np.ndarray:
    out = np.empty((raw.shape[0], 512, 512), dtype=np.uint8)
    for i, sl in enumerate(raw):
        out[i] = cv2.resize(sl, (512, 512), interpolation=cv2.INTER_LINEAR)
    return out


def median_stats(values):
    a = np.asarray(values, dtype=np.float64)
    return {"values": [float(x) for x in a], "median": float(np.median(a)), "min": float(a.min()), "max": float(a.max()), "std": float(a.std())}


def main():
    raw = np.load(SRC)
    assert raw.shape == (256, 256, 256) and raw.dtype == np.uint8
    t0 = time.perf_counter()
    scaled = make_scaled(raw)
    resize_seconds = time.perf_counter() - t0
    np.save(OUT / "powder_512x512x256_synthetic.npy", scaled)

    norm = scaled.copy()
    cv2.normalize(norm, norm, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    vol = np.ascontiguousarray(norm.astype(np.float64) / 255.0)
    n, rows, cols = vol.shape
    max_values = np.array([vol[i].max() for i in range(n)], dtype=np.float64)
    color_luts = np.stack([compute_color_lut(v) for v in max_values])
    range_lut = compute_range_lut()

    # CPU serial: cache the expensive 512x512 reference after the first run.
    cpu_cache = OUT / "cpu_serial_reference.npz"
    cpu_times = []
    cpu_binary_ref = None
    if cpu_cache.exists():
        cached = np.load(cpu_cache)
        cpu_binary_ref = cached["binary"]
        cpu_times = [float(x) for x in cached["times"]]
    else:
        for rep in range(2):
            t0 = time.perf_counter()
            outputs = [serial_bilateral_slice(vol[i], max_values[i], color_luts[i], range_lut) for i in range(n)]
            binary = np.stack([to_binary(x) for x in outputs])
            cpu_times.append(time.perf_counter() - t0)
            if cpu_binary_ref is None:
                cpu_binary_ref = binary
        np.savez_compressed(cpu_cache, binary=cpu_binary_ref, times=np.asarray(cpu_times))

    import cupy as cp
    backend = GPUBackend()
    cp.cuda.Stream.null.synchronize()
    gpu = {}
    for variant in ("naive", "shared"):
        times = []
        binaries = []
        # first run is warm-up/compile, then two measured runs
        for rep in range(3):
            t0 = time.perf_counter()
            d = backend.bilateral_volume(vol, max_values, color_luts, range_lut, variant)
            b = backend.threshold_volume(d)
            cp.cuda.Stream.null.synchronize()
            elapsed = time.perf_counter() - t0
            if rep > 0:
                times.append(elapsed)
            binaries.append(cp.asnumpy(b))
        gpu[variant] = {
            "seconds": median_stats(times),
            "binary_mismatch_vs_cpu": int(np.count_nonzero(binaries[-1] != cpu_binary_ref)),
            "nonzero_voxels": int(np.count_nonzero(binaries[-1])),
        }

    result = {
        "status": "success",
        "benchmark_type": "synthetic_scale_up",
        "note": "Each official 256x256 slice was resized to 512x512 using bilinear interpolation; this is not the paper's real XCT dataset.",
        "source": {"path": str(SRC), "shape": list(raw.shape), "sha256": sha256_array(raw)},
        "scaled_input": {"path": str(OUT / "powder_512x512x256_synthetic.npy"), "shape": list(scaled.shape), "dtype": str(scaled.dtype), "sha256": sha256_array(scaled), "resize_seconds": resize_seconds},
        "params": {"win_size": W_SIZE, "sigma_color": SIGMA_COLOR, "sigma_spatial": SIGMA_SPATIAL, "bins": BINS, "threshold": THRESH, "spatial_taps": 121},
        "cpu_serial_seconds": median_stats(cpu_times),
        "gpu": {"name": backend.name, "properties": backend.info(), "variants": gpu},
        "correctness": {"cpu_binary_nonzero": int(np.count_nonzero(cpu_binary_ref)), "cpu_binary_values": np.unique(cpu_binary_ref).tolist()},
        "speedups": {"naive_vs_cpu_median": float(np.median(cpu_times) / gpu["naive"]["seconds"]["median"]), "shared_vs_cpu_median": float(np.median(cpu_times) / gpu["shared"]["seconds"]["median"])},
    }
    (OUT / "scale_benchmark_512.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
