# 两款聚流器整机验证的输入、运行与复现

[研究结论](CONC_3D_ZH.md) · [推导](CONC_METHOD_ZH.md) · [水平与竖向收敛诊断](CONC_CONVERGENCE_ZH.md) · [高网格误差反转](CONC_REVERSAL_ZH.md) · [独立周期单胞复核](CONC_PERIODIC_ZH.md)

## 1　先查几何

本轮从两版真实 CAD 压缩包读入 `layouts/*.npz`，逐项校验 [25 件回归证据](data/cad_p0/cad_delivery_regression.json)。交付生产代码为 [ef9750f](https://github.com/dudaxing/Complex-shaped-hydrodynamic-metamaterials/commit/ef9750fc19e83c0acb20dad20bfea4097cd6a3c6)，交付数据来自 [43668d6](https://github.com/dudaxing/Complex-shaped-hydrodynamic-metamaterials/commit/43668d68d486363f3f09e12f133659674fb05229)。历史三维算法及对照来自 [01f3a33](https://github.com/dudaxing/Complex-shaped-hydrodynamic-metamaterials/tree/01f3a33964ae525ebc73c81ea287bb025a0222b6)。主线不必回退。

| 比较对象 | CAD 截面键前缀 | fab 截面键前缀 | 与 fab 不同的单元数 |
|---|---|---|---:|
| 圆形聚流器 | lead / `cbb8ede9` | `0239703d` | 376 |
| 复杂聚流器 | best / `a225dff0` | `52d91149` | 173 |

同工况背景的键前缀为 `1a352f92`。每组先按小端 `int32` 和 `float64` 校验有序布局，随后对照源曲线。五组共 8,114,304 个顶点和 100,000 个距离探针，局部旋转、阵列坐标到物理坐标的偏差均低于 $10^{-7}$ μm。这个量只衡量坐标映射的一致性。对两版各两种 STEP 的 8 个实际文件核对字节摘要与既有回读记录，原 STEP 回读最大偏差为圆形 0.124186 μm、复杂 0.223360 μm。求解使用源布局的未拟合轮廓。详见[输入核验](conc_inputs.py)、[五套数组](data/conc3d/inputs.npz)及[对应凭据](data/conc3d/inputs.json)。

## 2　计算矩阵

每组含圆形 CAD、圆形 fab、复杂 CAD、复杂 fab 和均匀方柱背景。每个系统同时加载两列独立仿射压驱动。矩形文献对照、其他研究选型及其他柱高的三维场均未代入本轮。

| 路径 | 板距 / 柱高，μm | 三维 Z1 | 三维 Z2 | 三维 Z3 |
|---|---|---|---|---|
| 无隙 | 1600 / 1600 | M8、10、12、16、20、30 | M8、12 | M8 |
| 短柱 80 | 1600 / 1520 | M10 | — | — |
| 抬盖 80 | 1680 / 1600 | M10 | — | — |
| 短柱 160 | 1600 / 1440 | M8、10、12、16 | M8 | — |
| 抬盖 160 | 1760 / 1600 | M8、10、12、16 | M8 | — |

对每个不同的板距和水平网格，另外解一次含板阻的二维整机方程，记为 Z0，再逐状态施加原顶隙模型。同一张 Z0 网格有多个竖向阶次时只计算一次。板距不变的短柱共享同一标称 Z0 场。板距变化时重新匹配板阻和背景。M50、M60 的细网格对照来自历史 2.5D 数据，无三维细网格记录混入。

共 105 个三维系统和 55 个二维系统。新求解 76 个三维、41 个二维系统，复用 29 个三维和 14 个二维历史对照。新求解包含 M8 均匀背景无隙的 Z0、Z1 两个独立重复点，均有原始归档可交叉验证。具体来源见[逐系统账本](data/conc3d/ledger.csv)。参与复用的条件包括源截面完整摘要、板距、顶隙、M、Z、方程源码指纹和结果数组摘要。Z0 文件名中的零间隙代表开隙传递之前的满高板阻求解。每个新三维点独立装配，求解过程中未用任何 2.5D 水力指标或预测器反馈。

## 3　运行环境与故障核验

本次 117 个新算点在独立 Google Colab 运行时计算。43 个复用点来自原研究环境，其 `runtime` 和 `work_residual` 留空。以下配置和计时说明均针对新增任务。系统 RAM 约 52.96 GiB，12 个逻辑 CPU，另挂载 NVIDIA L4。稀疏直接分解使用 CPU 版 Intel MKL 2025.3.1 和 PyPardiso 0.4.7，未将 CPU 分解声称为 GPU 加速。Python 3.13.18、SciPy 1.16.3、NumPy 2.4.6、Shapely 2.2.0。逐任务线程数和输出版本记录在 `ledger.csv`。计算成本为成功点的进程内耗时，含几何、装配、分解、回代和输出量重建，不含下载、环境配置、失败重试和进程启动等开销。不同任务并发，不能把这些耗时之和当成壁钟时间。

最初 7 个 M8 的 Z0 任务在 Linux 单次调用原 PARDISO 接口时非正常退出，未生成可接受的结果。二维块改为与三维相同的对称均衡、分步分解与残差精化。对原系统 $Sx=f$，取正对角 $D_{ii}=1/\sqrt{\max_j |S_{ij}|}$，求 $(DSD)y=Df$ 并令 $x=Dy$。代回原始全矩阵检查两列残差。7 个点全部重算。早期已经完成的 Z1 使用相同的三维方程。[回放脚本](conc_study.py)通过还原唯一一次二维求解入口变更同时核验两版驱动源码。早期驱动仅允许用于 M8、Z1。启动程序允许在原序失败后改用反序置换，仍在原方程上检查残差。

[重算对照](data/conc3d/repeats.csv) 中，M8 背景无隙的二维和三维通量相对归档差分别为 $3.33\times10^{-14}$、$1.01\times10^{-14}$，三维压力投影相对差为 $4.30\times10^{-11}$。这是同算法跨环境复现检查。[周期单胞](CONC_PERIODIC_ZH.md)提供独立三方向 MAC 对照。[微型算例](CONC_METHOD_ZH.md)含空板解析解、单柱同组装的独立求解和后处理。

## 4　离线回放

主线已收录 [50 × 50 的通量和压力响应](data/conc3d/fields.npz)。每个键对应 `ledger.csv` 中的 `label`，三维压力键另带 `__p`。通量末两轴的顺序为响应分量和驱动方向。Z0 记录尚未乘以无量纲板距，Z1 至 Z3 记录整深积分。压力为横向单元均值的竖向加权投影。文件不能恢复所有高度和所有切壁面上的原始自由度。

```bash
python -m pip install -r requirements.txt
python -B -m verification.conc_evidence
python -B -m verification.conc_study
python -B -m unittest discover -s verification -t . -p "test_conc_*.py"
```

## 6　实际回传与发布边界

本次独立运行时的最终回传包为 `conc43668_117_2963.zip`，SHA-256 为 `df2f01fcd1b397e6414187fd997d4782cd3fdf6e99ecb46438fe180fb3eac8b1`。本地保留于 `output/Conc3D/`，单次系统文件位于该目录下的 `results/`。原始回传含 117 个独立输出、各自的求解日志及批次日志，未纳入 Git。首批的非零退出码保留了第 3 节所述 7 个早期平面失败点。补算批次与后续两批均正常结束。逐文件验收后清单缺项为零。

主线的[证据索引](data/conc3d/evidence.json)绑定压缩场库、锁定输入、表格、图件及计算脚本。每个系统还有独立的场摘要，见[逐系统账本](data/conc3d/ledger.csv)。重跑时压缩文件容器、耗时和内存均可能变化。跨环境比较以矩阵、几何身份、求解残差及浮点场为准。完整场库的每个响应均能从主线离线读出，无需访问这份本地 ZIP。

如需重绘两幅主图，运行 `python -B -m verification.conc_plot`。不同 Matplotlib 版本会改变图片字节，请先核验原版摘要。重新生成的文件不自动覆盖原有凭据。

## 5　从锁定输入重算

从完整 Git 克隆的仓库根目录运行。下列路径须选用空目录，推荐在单独的高内存运行时运行。按运行时实际可用系统内存调整进程数。`--memory` 指估算并发内存预算，单位 GiB，不能替代系统内存监视。重算需安装 Shapely 2 和 PyPardiso，使用已有完整计算结果回放时不需要它们。

```bash
git fetch origin research/robust-3d-archive
python -B -m verification.conc_reversal
python -B -m verification.conc_periodic --archive
python -B -m verification.conc_bench --recompute
python -B -m verification.conc_bundle output/conc_rerun
cd output/conc_rerun
python -B -m verification.conc_batch solves --extended --list
python -B -m verification.conc_batch solves --extended --threads 3 --workers 2 --memory 40
cd ../..
python -B -m verification.conc_study --collect output/conc_rerun/solves
```

对实际 CAD 包做完整溯源时，另用安装 `.[cad]` 的环境运行 `python -B -m verification.conc_inputs`。该命令需要两份制造稳健完整交付 ZIP。云端计算只需要打包后的独立源码和输入目录。`conc_bundle` 从固定研究提交取出 Python 文件，再加上本次输入和求解入口。实际云端传输只带入其运行依赖与冻结几何模块，不需发送完整 CAD 文件。

`--redo-controls` 可独立重算全部旧对照。额外复算只用于 `--collect` 比较。为保持本次发布来源不变，写入模式只接受协议规定的 117 个新算点与两次背景重复。`--collect` 默认检查重跑结果，不改动发布数据。只有同时给出 `--write` 才会重建本轮结果表和场库。为防止旧缓存掩盖失败，收集时如发现已经存在但身份错误的文件即报错。重新生成摘要前请先审核变更及重复点，切勿将部分算例当作完整回归。

在 Colab 执行批处理时，先把中间结果和最终文件同步到持久目录或本地工作区，核对文件数、数组摘要及回放结果后再执行以下收尾。仅在本任务独占的运行时执行。

```python
from google.colab import runtime
if batch_finished and persistent_copy_verified:
    runtime.unassign()
```
