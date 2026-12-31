# 聚流器三维开隙研究复核

## 数据来源

以 `5202573efc69dbefd57355611ce2ecccd0cc03b8` 的 [40 mm 输入](data/conc3d/inputs.json)、[速度场](data/conc3d/fields.npz)和[账本](data/conc3d/ledger.csv)为基线。数值内核来自不可变提交 `01f3a33964ae525ebc73c81ea287bb025a0222b6`。当前主线包含全部离线检查、扩展方程和候选，不要求覆盖已导出的 STEP、切换主工作树或变更六器件交付锁。

- [总清单](data/gap2/manifest.json)分别固定源代码、输入、账本、结果表、图片及每一份原始算例。文本摘要按 LF 计算。原始二进制数据逐字节比对。清单锁定复核时的源码版本，不能从中逆推云端机器镜像。
- [整机结果](data/gap2/solves.zip)只含非 pickle 的 NumPy 存档。两个 beam 文件各含三个控制及 16 个布局的 sid、params、原始响应场和运行统计。每份整机存档保留双载荷单元平均通量、元数据和残差，标准三维交错网格还保存两列压力及耗散检查。没有保留全部三维节点未知量、稀疏分解或临时求解器缓存。
- [高网格对照](data/gap2/gate_sources.npz)独立固定历史 M50、M60 的背景、CAD、fab 原场。新的 Z0 候选按相同的二维口径重新算。标准归档与去除界面模态的 reduced、增加界面模态的 rich 分目录存放，标签无复用。
- [R6 候选](data/gap2/beam.csv)、[逐格替换](data/gap2/edits.csv)及[晋级记录](data/gap2/screen.csv)可直接还原每一处改动。i、j 从 0 开始，按源数组第一和第二维，角度为弧度。几何键按原类型及参数数组字节复核。
- [交错网格账本](data/gap2/mac.csv)、[贴体账本](data/gap2/fitted.csv)、[减模态账本](data/gap2/mode_cost.csv)、[增模态账本](data/gap2/rich_cost.csv)区分来源和近似空间。[计算预算](data/gap2/cost.csv)只累计成功的实算。并行任务用时相加不同于总历时。历史场复用、重试及迁移时未完成的作业没有折入每个成功解的时间，不能解释为等硬件加速比。
- 云端独立 L4 高内存运行时使用 CPU 版 PARDISO 和 SciPy。切换到本机纯 CPU 规则前已接收 60 个归档，其中两个 beam、34 个交错网格、24 个贴体。下载包整体 SHA-256 为 `67f27183aba79569e81fe24a8db568c063ce6fa881b02def20d5b4426ed99d2d`。按实际清点核实各项来源，以[运行清单](data/gap2/origin.csv)为准。后续计算在本机运行。同一几何键不保证不同库版本产生相同浮点网格，贴体正反消融附网格键检查。

## 离线重放

两份原归档内核 `lid_limit_fem.py`、`lid_limit_nested.py` 以相同 LF 源码及固定摘要放回主线，避免在 Gmsh 4 的 Windows 进程里临时调用 Git。迁移后，24 个云端贴体系统全部在本地重算，压缩包的 `paircheck/` 存放本机重复解。主表按统一平台优先使用重复解，不按数值优劣择取。原云端结果仍在压缩包根目录，[重复性表](data/gap2/repeated.csv)逐例报告两套场及网格的摘要、通量场相对差和重复耗时。[被拒绝的求解](data/gap2/rejected.csv)记录本机首次分解未达标时的线性求解耗时和残差，未混入成功账本。完整内核与生成器保留原数组布局，实际出表按最新校验器重放。

在项目根目录执行。常规复核无需切换分支、无需 Gmsh、无需重新因式分解。Python 3.11 或更新，依赖见项目 requirements。复核使用预先存储的源轮廓和矩阵，生成贴体网格的扩展才需要 Shapely。

```powershell
python -B -m verification.gap_holdout
python -B -m verification.gap_publish
python -B -m unittest discover -s verification -t . -p 'test_gap*.py'
```

重放检查原始摘要与几何键、双载荷残差、通量、互易性、预期算例集合、晋级结果、核心与背景的全套配对、区间推导、模态差和高网格门。CSV 读数值采用相对 $2\times10^{-9}$、绝对 $2\times10^{-11}$ 的跨平台比较容差，表文件另有逐字节摘要。判决标签、键、列顺序和工况计数保留完全匹配检查。旧布局留出预测由独立模块复核。若需验证 M50、M60 来源，可在取得下述 Git 历史后运行 `python -B -m verification.gap_gate --archive-check`。

## 从源代码重算

标准稀疏路径使用 pypardiso 0.4.7、MKL、NumPy、SciPy、Shapely 2.2。验证数值参考为单个 Windows 128 GB 主机及迁移前的 Colab Linux 主机。稀疏高网格算例需数十 GB 主机内存，下例串行执行并复用已有成功记录。惟有全新且为空的工作目录可用作 bundle 目标。

```powershell
git fetch origin research/robust-3d-archive
python -B -m verification.gap_campaign bundle --dest output/gap_recompute
Push-Location output/gap_recompute
$env:MKL_NUM_THREADS='5'
$env:OMP_NUM_THREADS='5'
$env:OPENBLAS_NUM_THREADS='1'
python -B -m verification.gap_campaign beam
python -B -m verification.gap_campaign screen
python -B -m verification.gap_campaign confirm
python -B -m verification.gap_campaign fit
python -B -m verification.gap_campaign tip
python -B -m verification.gap_campaign mode
python -B -m verification.gap_campaign rich
Pop-Location
python -B -m verification.gap_publish --preview output/gap_recompute/results
```

bundle 在独立目录中还原历史源码，再加主线适配器、校验及固定输入。生成阶段只使用两个控制方向的训练信息与六阶响应。screen 只调用晋级前允许的 M10 直接求解。后续阶段从相同八项筛选记录还原晋级键。独立确认的作业与控制求解可乱序，晋级只认允许的字段。稀疏线性系统翻转未知量顺序对应正交置换 $P$，解 $PAP^\top y=Pf$ 后再以 $x=P^\top y$ 对原系统求残差；不改变壁面、网格、矩阵系数或验收阈值。归档中保留实际成功的 ordering。若正反排列均失败，命令报错，缺失状态不会按通过处理。

`--preview` 始终写入工作目录下的 preview，不更新发布记录。允许整机确认部分缺项，需具备两款完整 beam 和 M10 筛选。只有在排除缺失、重复或额外结果后，才可用 `--publish` 更新项目归档。完整清单使用两个候选的实测排序，其他硬件若因束搜索近似并列而生成不同几何，必须先比对键再比较结果。
