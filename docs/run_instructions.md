# 运行说明

## 1. 准备输入

本仓库不提交大型数据。请将官方粉末示例数据整理为：

```text
data/
└── powder_particles_256/
    ├── powder_0000.tif ... powder_0255.tif
    ├── powder_0127.tif
    └── powder_256_3d_flipz.npy
```

其中 `powder_256_3d_flipz.npy` 是官方 TIFF 序列按示例 `flipz=True` 读取后的 `(256, 256, 256)`、`uint8` 数组。

## 2. CPU 基线

```bash
python -m venv .venv-cpu
.venv-cpu/Scripts/python.exe -m pip install -r requirements-cpu.txt
.venv-cpu/Scripts/python.exe src/baseline_core.py
.venv-cpu/Scripts/python.exe src/baseline_full.py
```

## 3. GPU 算子 benchmark

```bash
python -m venv .venv-gpu
.venv-gpu/Scripts/python.exe -m pip install -r requirements-gpu.txt

export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.4/bin:/usr/bin:/bin:$PATH"
export CUPY_COMPILE_WITH_PTX=1

.venv-gpu/Scripts/python.exe src/bilateral_gpu.py --repeats 5
.venv-gpu/Scripts/python.exe src/baseline_full_gpu.py
```

`CUPY_COMPILE_WITH_PTX=1` 用于让当前驱动将 PTX JIT 编译到本机架构；具体要求取决于本机 CUDA/驱动版本。

## 4. 结果

实验结果已经保存于 `results/`。重新运行时，脚本默认将详细产物写入根目录 `outputs/`，这些运行产物不应提交到仓库。

## 5. 结果解释

- `kernel` 加速比只反映双边滤波 CUDA kernel 与 CPU 向量化参考的差异。
- `stage 03` 包括逐切片颜色 LUT、数据传输、双边滤波和阈值。
- `full pipeline` 还包含 TIFF 写出、三维连通域和颗粒表征，因此受 Amdahl 定律限制。
