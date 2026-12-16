"""Repeat CPU/GPU full-pipeline benchmark and preserve each timing JSON snapshot."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CPU_PY = ROOT / "outputs" / "cpu" / "env" / "Scripts" / "python.exe"
GPU_PY = ROOT / "outputs" / "gpu" / "env" / "Scripts" / "python.exe"
CPU_SCRIPT = ROOT / "outputs" / "cpu" / "baseline_full.py"
GPU_SCRIPT = ROOT / "outputs" / "gpu" / "baseline_full_gpu.py"
CPU_TIMING = ROOT / "outputs" / "cpu" / "run_full" / "full_timing.json"
GPU_TIMING = ROOT / "outputs" / "gpu" / "run_full" / "full_timing_gpu.json"
OUT = ROOT / "outputs" / "repeated_benchmark"
OUT.mkdir(parents=True, exist_ok=True)


def run_one(kind: str, py: Path, script: Path, timing: Path, count: int = 3):
    records = []
    for i in range(1, count + 1):
        env = os.environ.copy()
        if kind == "gpu":
            env["CUPY_COMPILE_WITH_PTX"] = "1"
            env["PATH"] = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin;" + env.get("PATH", "")
        started = time.perf_counter()
        proc = subprocess.run(
            [str(py), str(script)],
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        wall_seconds = time.perf_counter() - started
        snapshot = OUT / kind / f"run_{i}"
        snapshot.mkdir(parents=True, exist_ok=True)
        (snapshot / "console.log").write_text(proc.stdout, encoding="utf-8")
        if timing.exists():
            shutil.copy2(timing, snapshot / timing.name)
        if proc.returncode != 0 or not timing.exists():
            raise RuntimeError(f"{kind} run {i} failed, returncode={proc.returncode}")
        payload = json.loads(timing.read_text(encoding="utf-8"))
        timing_map = payload.get("timing", {})
        records.append({
            "run": i,
            "returncode": proc.returncode,
            "wall_seconds": wall_seconds,
            "reported_total_seconds": payload.get("total_seconds"),
            "stage03_seconds": timing_map.get("03_bilateral_threshold_loop", {}).get("seconds"),
            "save_binary_seconds": timing_map.get("08_save_binary_sequence", {}).get("seconds"),
            "status": payload.get("status"),
            "particles": payload.get("num_particles"),
        })
    return records


def stats(values):
    vals = sorted(float(v) for v in values)
    n = len(vals)
    median = vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2
    mean = sum(vals) / n
    variance = sum((x - mean) ** 2 for x in vals) / n
    return {"median": median, "mean": mean, "min": vals[0], "max": vals[-1], "population_std": variance ** 0.5}


def main():
    cpu = run_one("cpu", CPU_PY, CPU_SCRIPT, CPU_TIMING)
    gpu = run_one("gpu", GPU_PY, GPU_SCRIPT, GPU_TIMING)
    summary = {
        "project_root": str(ROOT),
        "repeat_count": 3,
        "cpu": cpu,
        "gpu": gpu,
        "statistics": {
            "cpu_total": stats([x["reported_total_seconds"] for x in cpu]),
            "gpu_total": stats([x["reported_total_seconds"] for x in gpu]),
            "cpu_stage03": stats([x["stage03_seconds"] for x in cpu]),
            "gpu_stage03": stats([x["stage03_seconds"] for x in gpu]),
            "cpu_save_binary": stats([x["save_binary_seconds"] for x in cpu]),
            "gpu_save_binary": stats([x["save_binary_seconds"] for x in gpu]),
        },
    }
    summary["speedups"] = {
        "total_median": summary["statistics"]["cpu_total"]["median"] / summary["statistics"]["gpu_total"]["median"],
        "stage03_median": summary["statistics"]["cpu_stage03"]["median"] / summary["statistics"]["gpu_stage03"]["median"],
    }
    (OUT / "repeated_benchmark.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
