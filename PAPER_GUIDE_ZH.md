# 论文发表与审稿复现指南（Paper Mainline vs. Supplementary Information）

从论文锁定布局制作 40 mm 样件，参见[布局来源、V6 对照与六款器件的 CAD 回读验证](verification/CAD_MFDCO_ZH.md)。样件标识应同时包含器件、边界条件、策略、几何 SHA-256 和尺寸参数。

本指南面向论文撰写、投稿审稿人与外部复现者，将本仓库的 8 个阶段研究工作清晰划分为**论文主线（Main Text Core）**与**补充材料 / 消融与负面结论（Supplementary Information, SI）**，并给出**推荐的轻量级设计主流程（`verification/paper_design.py`）**及三级可复现验证协议。

---

## 一、论文主线（Main Text Core）：五根核心方法支柱 + 基础复现

论文主线以“**从周期均匀化失配诊断 → 界面降阶算子构建 → 跨网格稳健设计与可计算误差证书**”为逻辑闭环，保留最具普遍性、高收益低复杂度、且数学与数值严格闭合的五根支柱：

### 基础层：论文复现与 V1–V5 机理审查
- **核心发现**：
  - 完整数值复现 Zhu et al. (*IJHMT* 269, 2026, 129131) 全部 6 款器件与 Figs. 1g–7，并通过非奇异指数径向映射复现 $\kappa_1,\kappa_2,\kappa_3$ 至 $\le 7.4\times 10^{-5}$ 精度（详见 [`reproduction/README.md`](reproduction/README.md)）。
  - 系统揭示并修正了 10 项关键数学与物理问题：Eq. (5) 边界系数笔误、奇异映射超库审计、172× 标度核查、周期 PARDISO `mtype=11` 求解稳定性修复、扩展矩形库对角各向异性 5.8× 跃升、$h_{\min}\ge 8\,\mu\text{m}$ 制造约束、4 参数 MF-DCO 与 $3\times 3$ 非周期近邻耦合效应（详见 [`verification/REPORT.md`](verification/REPORT.md)）。
- **核心代码与数据**：[`reproduction/`](reproduction/), [`verification/study_theory.py`](verification/study_theory.py), [`study_microscale.py`](verification/study_microscale.py), [`study_macro.py`](verification/study_macro.py), [`study_v2.py`](verification/study_v2.py)–[`study_v5.py`](verification/study_v5.py)。

---

### 支柱 1：晶格旋转耦合与少角度对称代理（`lattice`）
- **核心问题**：将各向异性微柱旋转置于固定周期晶格时，宏观张量旋转公式 $\mathbf{R}(\theta)\mathbf{K}_0\mathbf{R}(\theta)^\mathsf{T}$ 失效。
- **核心理论与量化结果**：
  - 证明固定 $D_4$ 正方晶格上弱变形旋转耦合为 $O(s)$（与单柱 $\mathbf{K}_0$ 同阶），而 $D_6$ 六方晶格推迟至 $O(s^2)$；由单圆参考柱的一阶/二阶形状导数 $\beta_4, \beta_6$ 给出精确解析系数。
  - 提出 2/3/5 角度 Chebyshev-SPD 代理模型：在 9,023 个留出角度上误差下降 **91.1%**；在全 V6 目录上折叠角度数减少 **32.51%**。
- **主线文档与图表**：
  - [`LATTICE_COUPLING_ZH.md`](verification/LATTICE_COUPLING_ZH.md) · [`SHAPE_DERIVATIVE_ZH.md`](verification/SHAPE_DERIVATIVE_ZH.md) · [`LATTICE_WALL_SHEAR_ZH.md`](verification/LATTICE_WALL_SHEAR_ZH.md) · [`LATTICE_MFDCO_ZH.md`](verification/LATTICE_MFDCO_ZH.md)
  - 图表：[`lattice_prediction.png`](verification/figures/lattice_prediction.png), [`lattice_beta.png`](verification/figures/lattice_beta.png), [`lattice_mfdco.png`](verification/figures/lattice_mfdco.png) · 数据：[`lattice_mfdco_summary.csv`](verification/data/lattice_mfdco_summary.csv)

---

### 支柱 2：非周期近邻耦合不可辨识定理与 Schur 界面分解（`neighbor`）
- **核心问题**：即使每个单胞的周期有效渗透率张量完全一致，非周期相邻微柱拼装仍会产生不可忽略的输运偏差。
- **核心理论与量化结果**：
  - **$\pm\pi/8$ 棋盘不可辨识定理**：严格构造两类周期单胞张量完全相同、但宏观有效渗透率严格分离的阵列（$k_C=\Theta(\delta^2)$ 随狭缝关闭趋零，而 $k_U\ge k_*>0$；在 $8.92\,\mu\text{m}$ 间隙处差值下界达 **37.79%**）。
  - 复杂旋转器反事实归因：证明 **95.07%** 的性能差异源自坐标映射参数 $B$ 而非单胞替换；建立精确 MAC 界面 Schur 补恒等式（误差 $\le 5.64\times 10^{-13}$）。
- **主线文档与图表**：
  - [`ROTATOR_DIAGNOSIS_ZH.md`](verification/ROTATOR_DIAGNOSIS_ZH.md) · [`NEIGHBOR_SCHUR_ZH.md`](verification/NEIGHBOR_SCHUR_ZH.md) · [`NEIGHBOR_BUDGET_ZH.md`](verification/NEIGHBOR_BUDGET_ZH.md) · [`NEIGHBOR_MFDCO_ZH.md`](verification/NEIGHBOR_MFDCO_ZH.md)
  - 图表：[`neighbor_schur.png`](verification/figures/neighbor_schur.png), [`rotator_diagnosis.png`](verification/figures/rotator_diagnosis.png), [`neighbor_mfdco.png`](verification/figures/neighbor_mfdco.png) · 数据：[`neighbor_mfdco_summary.csv`](verification/data/neighbor_mfdco_summary.csv)

---

### 支柱 3：6 模态界面静态凝聚（R6）与匹配边界映射（`port`）
- **核心问题**：全尺度 2D Stokes MAC 求解（$M_{\text{cell}}=20\text{–}30$ 对应 200 万至 450 万自由度）计算昂贵，无法直接支撑多候选与多网格筛选。
- **核心理论与量化结果**：
  - 在每个单胞界面仅保留 6 个共享速度模态构建缓存 Schur 补算子 **R6**：全局自由度由 ~2.1M 压缩至 **63,802**（**-97%**），热缓存相比 M14 提速 **8.54×**，外场误差 $e_W$ 降低 **84.21%**，12 臂候选菜单 Top-1 命中 **10/12**，平均后悔值仅 **$7.2\times 10^{-6}$**。
  - 引入 8 阶径向剖面模态 $d$ 与连续 $\det J > 0$ 证书；量化自由边界（F）与双边匹配边界（M）权衡（M 在 6/6 款器件上均改善核心速度均匀性 CV）。
- **主线文档与图表**：
  - [`PORT_OPERATOR_ZH.md`](verification/PORT_OPERATOR_ZH.md) · [`PORT_BENCHMARK_ZH.md`](verification/PORT_BENCHMARK_ZH.md) · [`PORT_MAPS_ZH.md`](verification/PORT_MAPS_ZH.md) · [`PORT_INTERFACES_ZH.md`](verification/PORT_INTERFACES_ZH.md) · [`PORT_MFDCO_ZH.md`](verification/PORT_MFDCO_ZH.md)
  - 图表：[`port_benchmark.png`](verification/figures/port_benchmark.png), [`port_mfdco.png`](verification/figures/port_mfdco.png), [`port_mfdco_prediction.png`](verification/figures/port_mfdco_prediction.png) · 数据：[`port_mfdco_summary.csv`](verification/data/port_mfdco_summary.csv)

---

### 支柱 4：网格敏感性机理剖析与跨网格最小最大后悔选择（`grid`）
- **核心问题**：粗网格（M20）上表现最优的布局在细网格（M30/M35）上可能发生排序反转。
- **核心理论与量化结果**：
  - 揭示复杂隐身衣反转的主因：**86.4%** 源于有符号核心漂移（$t_*=-0.01064$）；同时诊断出 M25 网格下 `0.56` 背景方柱恰好压线引发的 54,131 个压力点对齐畸变。
  - 提出**单锚点跨网格 R6 漂移迁移 + Minimax Regret 决策**：将 M30 预测 MAE 降低 **78.3%**；12 臂上全三档最优命中由 5/12 提升至 **12/12**，最坏后悔值下降 **58.02%**；在独立留出的 M35 细网格上实现 **7/7 胜率**，平均损失 $L$ 由 `0.03847` 降至 `0.03617`（**-5.99%**）；低成本 `common` 策略仅用一半 R6 求解量即选出完全相同的 12 套布局。
- **主线文档与图表**：
  - [`GRID_THEORY_ZH.md`](verification/GRID_THEORY_ZH.md) · [`GRID_REVERSAL_ZH.md`](verification/GRID_REVERSAL_ZH.md) · [`GRID_GEOMETRY_ZH.md`](verification/GRID_GEOMETRY_ZH.md) · [`GRID_ALIGNMENT_ZH.md`](verification/GRID_ALIGNMENT_ZH.md) · [`GRID_RESIDUAL_ZH.md`](verification/GRID_RESIDUAL_ZH.md) · [`GRID_MFDCO_ZH.md`](verification/GRID_MFDCO_ZH.md)
  - 图表：[`grid_reversal.png`](verification/figures/grid_reversal.png), [`grid_geometry.png`](verification/figures/grid_geometry.png), [`grid_prediction.png`](verification/figures/grid_prediction.png), [`grid_decisions.png`](verification/figures/grid_decisions.png) · 数据：[`grid_decisions.csv`](verification/data/grid_decisions.csv)

---

### 支柱 5：统一单位周期壁面采样与可计算残差界证书（`limit` 核心）
- **核心问题**：如何从根源消除压线对齐畸变，并在不求解细网格全尺度 MAC 的前提下给出严格数学误差区间？
- **核心理论与量化结果**：
  - **统一单位周期壁面约定（`Wall`，$|\phi|\le 10^{-12}\to 0$）**：将 M25 均匀背景核心 CV 从 `0.02188` 降至 **`3.0\times 10^{-6}`**，并修正了历史 M25 对比中 75/252 对布局的伪反转。
  - **6 步局部松弛 CG + Sylvester 残差界证书**：仅依赖局部全迹块即可构造严格后验误差半径，在全套验证中达到 **72/72（100%）覆盖率**，严格分离 **23/24** 候选对。
- **主线文档与图表**：
  - [`LIMIT_THEORY_ZH.md`](verification/LIMIT_THEORY_ZH.md) · [`LIMIT_STENCIL_ZH.md`](verification/LIMIT_STENCIL_ZH.md) · [`LIMIT_CELL_ZH.md`](verification/LIMIT_CELL_ZH.md) · [`LIMIT_RESIDUAL_ZH.md`](verification/LIMIT_RESIDUAL_ZH.md) · [`LIMIT_MFDCO_ZH.md`](verification/LIMIT_MFDCO_ZH.md)
  - 图表：[`limit_cell.png`](verification/figures/limit_cell.png), [`limit_transfer.png`](verification/figures/limit_transfer.png), [`limit_certificates.png`](verification/figures/limit_certificates.png), [`limit_selection.png`](verification/figures/limit_selection.png) · 数据：[`limit_decisions.csv`](verification/data/limit_decisions.csv), [`limit_bounds.csv`](verification/data/limit_bounds.csv)

---

## 二、推荐的轻量级论文主流程（`verification/paper_design.py`）

汇总全部 12 臂的统一壁面基准实验（由 `python -B -m verification.paper_design inspect` 离线复核）：

| 方法层级 | 策略 | 平均 3 档后悔 $R$ | 最坏后悔 $\max R$ | M30 $L$ | 留出 M35 $L$ | 留出 M40 $L$ | R6 次数 | Lift 次数 | 代理耗时 (s/臂) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 主线基线 | `plain / legacy`（仅 M20） | `0.00304` | `0.00970` | `0.03848` | `0.03847` | — | `8.0` | `0.0` | `379.3` |
| **主线推荐（默认）** | **`plain / common`（共享锚点漂移）** | **`0.00192`** | **`0.00440`** | **`0.03646`** | **`0.03619`** | — | **`12.0`** | **`0.0`** | **`418.1`** |
| **主线增强** | **`plain / screen`（自适应区间筛选）** | **`0.00160`** | **`0.00379`** | **`0.03657`** | **`0.03620`** | — | **`15.8`** | **`0.0`** | **`505.1`** |
| 主线可选认证 | `plain / certified`（`screen` + 6 步残差界） | `0.00160` | `0.00379` | `0.03657` | `0.03620` | — | `15.8` | `4.2` | `842.7` |
| SI 对照 | `SI: plain / flat`（22 R6 + 强制 6 步 lift） | `0.00177` | `0.00334` | `0.03652` | `0.03612` | `0.03497` | `22.0` | `6.0` | `1027.1` |
| SI 对照 | `SI: mixed / active`（最低 3 档 $R$） | `0.00157` | `0.00311` | `0.03636` | `0.03612` | `0.03484` | `22.0` | `6.0` | `1041.0` |
| SI 对照 | `SI: integral / active`（最低 M35/M40） | `0.00165` | `0.00402` | `0.03575` | `0.03561` | `0.03439` | `22.0` | `6.0` | `989.7` |

**论文方法论主张**：
1. 仅在 `plain / legacy` 基础上增加 **4 次 R6 求解（+38.8 s/臂）**，`plain / common` 即将最坏后悔值削减 **54.6%**、留出 M35 平均损失改善 **5.9%**；
2. `plain / screen`（~15.8 次 R6，505 s/臂）在 3 档后悔值（`0.00160`）与留出 M35（`0.03620`）上已基本追平计算代价翻倍的 `SI: mixed / active`（`0.00157` / `0.03612`，1041 s/臂），实现最佳性能/复杂度帕累托平衡；
3. 当需要审稿或工程级的严格数学证明时，只需追加 `--certify` 开关即可触发 6 步局部松弛 Sylvester 残差界，而不必把昂贵的后验提升绑定为常规设计的必选开销。

```bash
# 1. 纯离线查看 12 臂基准对比表（零 PDE 求解，无需 pypardiso）
python -B -m verification.paper_design inspect

# 2. 纯离线重建并 SHA-256 校验单器件 50×50 布局，导出 .npz
python -B -m verification.paper_design inspect --arm circ_cloak_free --policy common --output circ_cloak_free.npz

# 3. 实机运行单器件论文主线设计（需 pypardiso + V6 目录数据）
python -B -m verification.paper_design run work_dir --device circ_cloak --policy common
# 可选：启用自适应筛选 + 6 步残差界认证
python -B -m verification.paper_design run work_dir --device circ_cloak --matched --policy screen --certify
```

---

## 三、补充材料（Supplementary Information）：消融研究、负面结论与物理边界

以下研究包含极具科学诚实度与方法论价值的诊断与证伪结论，建议放入论文 **Supplementary Information (SI)**，避免稀释正文主线、同时向审稿人主动交代所有边界条件：

### SI-A：有限厚度界面规则消融与复杂隐身衣目录瓶颈（`band`）
- **核心诊断（强洞见）**：在复杂隐身衣中，通过区域替换与 6 模态伴随敏感度分析证明 **99% 的高误差源自中壳层微结构目录覆盖不足（catalog-limited）**，而非仅靠修改界面规则能解决。
- **诚实负面/边际消融**：有限厚度规则 B 使 M30 平均损失恶化 **+0.78%**；守恒规则 C 仅使 M30 均值微降 **1.32%**（仅 5/12 臂变好，配对中位差 `+0.000151`）。
- **文档**：[`BAND_DIAGNOSIS_ZH.md`](verification/BAND_DIAGNOSIS_ZH.md) · [`BAND_SWAP_ZH.md`](verification/BAND_SWAP_ZH.md) · [`BAND_ADJOINT_ZH.md`](verification/BAND_ADJOINT_ZH.md) · [`BAND_RULE_ZH.md`](verification/BAND_RULE_ZH.md) · [`BAND_LAMINATE_ZH.md`](verification/BAND_LAMINATE_ZH.md) · [`BAND_CONSERVATION_ZH.md`](verification/BAND_CONSERVATION_ZH.md) · [`BAND_MFDCO_ZH.md`](verification/BAND_MFDCO_ZH.md)

### SI-B：留一历史统计界限、连续极限代理与早期稳健生成失败分析（`limit` 消融）
- **历史统计样本量界限（[`LIMIT_HISTORY_ZH.md`](verification/LIMIT_HISTORY_ZH.md)）**：诚实证明 6 款器件样本量不足以给出 90% 分布无关有限样本置信界（留一法可判定 307/756 对，错 1 对，但无法单靠统计确认任一臂的唯一最优性）——这从正面解释了为何正文需要采用确定性的 6 步局部松弛残差界。
- **`phase` 与 `early` 的负面验证（[`LIMIT_MFDCO_ZH.md`](verification/LIMIT_MFDCO_ZH.md)）**：连续极限权重代理 `phase` 改变了 **0/24** 次决策；在生成阶段强行注入单锚点固定漂移的 `early` 规则使平均后悔值恶化 **+72.4%**（8/12 臂变差，圆形旋转器 F 臂额外损失 `+0.0144`）。

### SI-C：布局依赖切线模型证伪与路径积分主动采样（`tangent`）
- **一阶 JVP 证伪**：在真实全布局替换上，一阶切线线性化（JVP）的中位相对误差高达 **1.08–1.22**，明确否定了局部分析线性化直接外推到全局离散布局切换的可行性。
- **路径积分与主动方差采样**：提出基于 3 试探布局的路径积分投影 + 主动方差策略；`mixed / active` 成功修复了 `early` 在圆形旋转器 F 上的回退，达到全库最低 3 档后悔值（`R = 0.001573`），`integral / active` 达到最低留出 M35/M40 损失（`0.03561 / 0.03439`），但计算开销约为轻量主线 `plain / common` 的 **2.4×**，因此在论文中定位于**高精度极限参照与消融上限**。
- **文档**：[`TANGENT_THEORY_ZH.md`](verification/TANGENT_THEORY_ZH.md) · [`TANGENT_DIAGNOSIS_ZH.md`](verification/TANGENT_DIAGNOSIS_ZH.md) · [`TANGENT_SCHUR_ZH.md`](verification/TANGENT_SCHUR_ZH.md) · [`TANGENT_GLOBAL_ZH.md`](verification/TANGENT_GLOBAL_ZH.md) · [`TANGENT_TRANSFER_ZH.md`](verification/TANGENT_TRANSFER_ZH.md) · [`TANGENT_MFDCO_ZH.md`](verification/TANGENT_MFDCO_ZH.md)

### SI-D：明确声明的物理与工程适用边界
1. **流态假设**：全部算子与验证严格限定于 2D 不可压缩蠕动流（$Re \to 0$ Stokes 方程），未包含 3D 顶底板 Hele-Shaw 黏性阻尼或有限雷诺数惯性项；
2. **器件性能天花板**：圆形旋转器（$60^\circ$）在 $50\times 50$ 阵列与 $8\,\mu\text{m}$ 最小特征间隙约束下，误差稳定在 $L\approx 0.117$ 的物理/离散下限附近；
3. **制造公差裕度**：部分最优布局的名义微柱净距略高于 $8\,\mu\text{m}$ 下限（裕度 $8\text{–}62\,\text{nm}$），在真实光刻工艺中需额外引入腐蚀/加工偏置鲁棒裕度；
4. **有限网格 vs 连续极限**：所有残差界认证的是离散 MAC 算子（M20/M25/M30）上的误差上界，而非偏微分方程 $h\to 0$ 连续极限的先验界（M35/M40 作为独立细网格事后检验）。

---

## 四、审稿人三级复现验证协议

本仓库已消除对 Intel MKL（`pypardiso`）和兄弟 Git 分支（`v6-tomas-supershapes`）的隐式硬依赖，支持按计算资源分级验证：

| 验证层级 | 依赖要求 | 运行时间 | 验证命令 | 覆盖范围 |
| :--- | :--- | :---: | :--- | :--- |
| **Tier 1：纯离线/理论/小网格验证**（GitHub CI 默认） | 仅 `numpy`, `scipy`, `matplotlib`（**无需 `pypardiso`、无需 `.git` 历史**） | ~15 秒 | `python -B -m unittest discover -s verification -t . -p "test_*.py"`<br>`python -B -m verification.paper_design inspect` | 全部 **213 项单元测试**（含 `reproduction/` 回归、4 份 SHA-256 冻结 V6 模块、R6/Schur/残差界/策略/离线档案一致性校验） |
| **Tier 2：单器件实机设计与复现** | 追加 `pip install pypardiso` + `git fetch origin v6-tomas-supershapes` | ~7–15 分钟/臂 | `python -B -m verification.paper_design run work --device circ_cloak --policy common`<br>`python -B -m reproduction.run_all` | 实机执行完整 2D Stokes MAC（~2M DOFs）、R6 界面凝聚与论文主线设计 |
| **Tier 3：全量 12 臂基准与 V6 原始目录重建** | 多核 CPU + `pypardiso` + 完整 Git 远端对象 | 数小时 | 参见各专题文档（如 `LIMIT_MFDCO_ZH.md`, `TANGENT_MFDCO_ZH.md`） | 完整重算 152+ 候选布局在 M20–M40 上的全部档案数据 |
