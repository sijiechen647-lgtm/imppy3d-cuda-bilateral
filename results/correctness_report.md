# 正确性报告：CUDA 双边滤波 vs skimage 0.20.0 / CPU 串行

生成时间：2026-12-14。所有数字来自本目录实测 JSON，无模拟耗时。

## 1. 严格对齐的语义（读源码所得）

依据：`reference/_denoise_cy.v0.20.0.excerpt.pyx`（scikit-image v0.20.0 标签）、
安装包内 `skimage/restoration/_denoise.py` 与 `skimage/util/dtype.py`。

| 项目 | skimage 0.20 实际行为 | 本实现 |
|---|---|---|
| 输入形状 | `np.atleast_3d` → (256,256,1)，dims=1 | dims=1 |
| 偶数窗口 | `window_ext=(win_size-1)/2=5` → 实际 **11×11=121** 抽头（不是 13×13） | 同 |
| 空间 LUT | 由 `np.arange(-6,7)` 构造 **13×13=169**，但 Cython 以 stride=`win_size`(12) 索引 `range_lut[kr*12+kc]` | 同（保留该 quirk） |
| 颜色 LUT | `bins=10000`, `exp(-0.5*(linspace(0,max_value,10000,endpoint=False))²/0.1²)`，**逐切片** max_value | 同 |
| 索引 | `dist_scale = bins/dims/max_value = 10000/max_value`；`bin = min(int(dist*dist_scale), 9999)` | 同 |
| 边界 | mode='constant', cval=0，越界取 0 | 同 |
| 归一化 | `out = Σ(val·range_weight·color_weight) / Σweight` | 同 |
| 阈值 | `img_as_ubyte(x) = np.rint(x*255)`（half-to-even），再 `>100` → 0/255 | CUDA `nearbyint`，同 |

## 2. CPU 串行参考（先于 GPU 验证）

`validate_serial.py` 用现有 CPU 基线 venv（只读）对 4 个切片逐位比对：

- `float_max_abs_diff = 0.0`，`float_exact_equal = true`
- `binary_mismatch = 0`（4/4 切片）

结论：串行参考（numpy 向量化、逐抽头累加顺序与 Cython 一致）与 skimage 0.20 **逐位相同**。

## 3. GPU 实现（256 切片，全量）

来源：`gpu_benchmark.json`。

### 浮点输出 vs skimage（5 个采样切片：0, 64, 128, 192, 255）
| 实现 | 各切片 max abs diff |
|---|---|
| GPU naive | 1.1e-16, 5.6e-16, 4.4e-16, 3.3e-16, 1.1e-16 |
| GPU shared tile | 1.1e-16, 5.6e-16, 4.4e-16, 3.3e-16, 1.1e-16 |
| CPU serial | 0.0, 0.0, 0.0, 0.0, 0.0 |

差异 ≤ 5.6e-16（约 2⁻⁵¹），来自 GPU 上 `sqrt`/除法在 PTX→sm_120 JIT 时与 CPU libm 的舍入差别，
不影响阈值判定。

### 二值输出（256 切片 × 256 × 256 = 16,777,216 体素）
| 检查 | GPU naive | GPU shared |
|---|---|---|
| vs skimage GT 不匹配体素 | **0** | **0** |
| vs 已有 CPU 基线 `binary_core_flipz.npy` 不匹配体素 | **0** | **0** |
| 非零体素 | 988,057 | 988,057（GT 同为 988,057） |
| 取值集合 | {0, 255} | {0, 255} |

结论：两种 GPU 实现的二值结果与官方 skimage 0.20 及现有 CPU 基线**逐字节一致**。

## 4. 性能（真实 GPU，CUDA event 计时，5 次测量）

GPU：NVIDIA GeForce RTX 5060 Laptop GPU（sm_120），驱动 616.56，
CuPy 13.6.0 + NVRTC(PTX) → 驱动 JIT。测量时 GPU 被其它进程占用约 21%（未改动）。

| 实现 | 5 次 event 时间 (s) | 中位数 (s) | 相对 CPU 串行 | 相对 skimage 循环 |
|---|---|---|---|---|
| CPU 串行（numpy 向量化） | 10.48, 10.11, 10.11, 10.29, 10.20 | **10.20** | 1× | 1.17× |
| skimage 逐片循环 | 单次全量 11.92 | 11.92 | — | 1× |
| GPU naive | 0.467, 0.447, 0.454, 0.449, 0.449 | **0.449** | **22.7×** | **26.5×** |
| GPU shared tile | 0.448, 0.458, 0.452, 0.453, 0.451 | **0.452** | **22.5×** | **26.3×** |

逐切片 GPU 中位数约 1.30 ms，偶发 ~4.5 ms 尖峰（与桌面游戏共用 GPU 的调度抖动）。

**观察**：shared tile 未比 naive 更快（约慢 0.7%）。该核是 FP64 计算受限
（每抽头 1 次 `sqrt` + LUT 随机读 + FMA，共 121×65,536×256 ≈ 20 亿次 sqrt），
而非全局内存带宽受限；L1/L2 已缓存相邻像素，shared memory 的收益被
协作加载 + `__syncthreads()` 开销抵消。这是实测结果，不做有利化修饰。

## 5. 可重跑与隔离性

- 隔离 venv：`outputs/gpu/env/`；未修改系统 Python、未修改 `outputs/cpu/env`、未改驱动。
- 运行命令见 `run_benchmark.sh`；只需本进程设置
  `CUPY_COMPILE_WITH_PTX=1` 与 CUDA 12.4 bin 的 PATH（细节见 `reference/environment_notes.md`）。
- 产物：`gpu_benchmark.json`、`serial_validation.json`、`gpu_binary_naive.npy`、
  `gpu_binary_shared.npy`、`cpu_serial_binary.npy`。

## 6. 全流程嵌入复测（`baseline_full_gpu.py`）

除 stage 03 外逐阶段原样复制 `outputs/cpu/baseline_full.py`，输出写到 `outputs/gpu/run_full/`，
计时写入 `full_timing_gpu.json`（不覆盖原基线）。

| 指标 | CPU 基线 | GPU 嵌入版 |
|---|---|---|
| stage 03 bilateral+threshold | 12.212 s | **0.798 s** |
| 全流程 total_seconds | 21.703 s | **11.894 s** |
| 状态 | success | success（14/14 阶段 ok） |
| 与 `binary_core_flipz.npy` 交叉检查 | — | `true` |
| 颗粒数 / 表征网格 | 与基线一致 | 29 / 29 |

stage 03 的 0.798 s 包含逐切片 color LUT 计算（CPU）、H2D、GPU 核、D2H 与阈值核；
纯 GPU 核时间见第 4 节（0.449–0.452 s）。全流程剩余阶段仍为 CPU，因此总加速比约 1.82×，
不是 22×（后者仅针对双边滤波热循环）。
