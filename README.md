# IMPPY3D CUDA Bilateral Filter

课程项目：CUDA 加速三维粉末颗粒图像分割流程中的二维逐切片双边滤波。

> 当前优化对象是三维图像栈上的 **2D slice-wise bilateral filter**，不是使用 z 方向邻域的真正 3D bilateral filter。

## 项目内容

- `src/baseline_core.py`：官方逐切片双边滤波 + 阈值的 CPU 基线。
- `src/baseline_full.py`：IMPPY3D 官方粉末颗粒完整流程 CPU 复现与逐阶段计时。
- `src/bilateral_gpu.py`：CPU 参考、CUDA naive、CUDA shared-tile 和 threshold kernel。
- `src/baseline_full_gpu.py`：将完整流程 stage 03 替换为 CUDA 实现。
- `benchmarks/`：完整流程重复测量、512×512 synthetic scale-up，以及 bilateral-threshold 融合实验。
- `results/`：实验 JSON、正确性报告和性能结果。

## 核心结果

基于官方合成 `256×256×256` 数据、RTX 5060 Laptop GPU：

| 层级 | CPU | GPU | 加速比 |
|---|---:|---:|---:|
| stage 03 双边滤波 + 阈值 | 10.857 s | 0.835 s | 13.01× |
| 完整流程 | 19.973 s | 9.848 s | 2.03× |

- 二值输出 mismatch：`0 / 16,777,216`。
- 颗粒数：CPU/GPU 均为 `29`。
- CUDA naive kernel 中位数约 `0.449 s`，约为 CPU 向量化参考的 `22.7×`。
- shared tile 实测约比 naive 慢 `0.7%`，因此报告中将原因表述为基于结构与实验结果的推测，而非硬件计数器证明。
- fused bilateral-threshold 与拆分版本二值结果 mismatch 为 `0`，但完整计时下约为 `0.999×`，说明当前主要瓶颈仍是双边滤波内部的 FP64 邻域计算。

## 数据与环境

仓库不包含大型 TIFF、NPY 数据和虚拟环境。请准备：

1. IMPPY3D 官方仓库及其官方粉末示例数据；
2. 与实验一致的 `powder_256_3d_flipz.npy`，放置到 `data/powder_particles_256/`；
3. Python 3.10 环境（官方 `imppy3d` Windows wheel 为实验使用版本）；
4. GPU 实验需要 CUDA、CuPy 13.x 和 RTX/CUDA 兼容设备。

## 运行提示

GPU 运行前，在当前进程设置 CUDA 12.4 bin 和 PTX JIT：

```bash
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.4/bin:/usr/bin:/bin:$PATH"
export CUPY_COMPILE_WITH_PTX=1
```

然后根据本地目录结构运行：

```bash
python src/baseline_core.py
python src/baseline_full.py
python src/bilateral_gpu.py --repeats 5
python src/baseline_full_gpu.py
```

注意：这些脚本保留了本次实验的路径约定，默认从仓库根目录下的 `data/` 读取输入，并将可运行时产物写入 `outputs/`。为避免提交大文件，仓库只保留源码、结果摘要和运行说明。

## 参考项目

- IMPPY3D：https://github.com/usnistgov/imppy3d
- Moser N. H. et al. *IMPPY3D: Image Processing in Python for 3D Image Stacks*. JOSS, 2025. DOI: 10.21105/joss.07405.
- scikit-image 0.20.0 bilateral filter implementation.

## 许可证

本仓库新增代码采用 MIT License；IMPPY3D 及其依赖遵循各自原许可证。
