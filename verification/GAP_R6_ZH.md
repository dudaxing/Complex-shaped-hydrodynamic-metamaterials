# 从锁定 CAD 生成聚流器候选的六阶界面响应算子

[候选生成器](gap_r6.py)从[锁定输入](data/conc3d/inputs.json)取得两款聚流器的 CAD、历史制造优化对照 fab 和均匀方柱背景。[三维验证方法](CONC_METHOD_ZH.md)定义了目标和工况。此处给出标称 2.5D 界面响应如何进入多保真离散协同优化（MF-DCO）的候选生成、几何筛查和有限替换复算。三维修正经目标函数显式传入，R6 输出始终保留原始双载荷场。

## 1　固定起点和可制造的离散变量

节距 $a=800\,\mu\mathrm m$，标称柱高与板距均为 $1600\,\mu\mathrm m$，无初始顶隙。圆形与复杂的起点分别是 `lead` 和 `best`。每个截面键由种类和 9 个双精度参数组成。程序先核对全部 $50\times50$ 个单元的布局散列，并验证两端点在壳层以外逐元素相同，均保持背景方柱。

一种编辑是把当前 CAD 单元替换成相同位置的 fab 单元。圆形和复杂布局的两端点各有 376 和 173 个不同位置。另在壳层内选 96 个位置，按四邻域划分为壳层边缘和内部，分别按极角排序各取 48 个，交错排列。每个位置尝试在原角度上增加或减去 $2.5^\circ$。其中每三个位置取一个，尝试把前两个截面尺寸参数同时乘 $1\pm0.0125$。全部角度和尺寸变化都从 CAD 起点生成，截面类型及其他参数不变。最多新增 256 个提议，再按位置和目标截面去重。

沿用历史 [fab_generate](https://github.com/dudaxing/Complex-shaped-hydrodynamic-metamaterials/blob/01f3a33964ae525ebc73c81ea287bb025a0222b6/verification/fab_generate.py) 的几何规则。每次扩展检查三项。

- 局部最大坐标绝对值不超过 $380.50\,\mu\mathrm m$，距所在单元边界至少 $19.50\,\mu\mathrm m$。
- 14 种均匀面内工况的最小有效宽度不低于 $80.20\,\mu\mathrm m$。宽度采用历史截面采样规则，旋转不改变局部坐标系下的读数。
- 新柱和当前布局的八个相邻位置之间，标称净距均不小于 $90.40\,\mu\mathrm m$。先用坐标轴投影给出下界，判不清时求实际多边形距离。一条路径上同一位置至多改变一次，新邻接关系在后进入的柱被选入时核对。

对候选及两个对照还要调用 [fab_qa](https://github.com/dudaxing/Complex-shaped-hydrodynamic-metamaterials/blob/01f3a33964ae525ebc73c81ea287bb025a0222b6/verification/fab_qa.py) 独立重扫 14 种均匀及 16 种空间偏差。每个布局都必须有完整且不重复的 30 条源几何记录，宽度和净距均满足 $80\,\mu\mathrm m$ 下限，数值容差 $10^{-8}\,\mu\mathrm m$。若任一项失败，整批拒绝。该检查针对源截面，未涵盖 STEP 回读、局部短弦试片及实际成品良率。

## 2　有限板阻下的局部凝聚

使用 [01f3a33 归档的 port_operator](https://github.com/dudaxing/Complex-shaped-hydrodynamic-metamaterials/blob/01f3a33964ae525ebc73c81ea287bb025a0222b6/verification/port_operator.py) 的 `distances` 与 `condense_tile`，轮廓以 `ProcessWall(samples=2880)` 构造。按相同几何键复用局部块，不依赖历史大规模截面库。面内步长为 $1/M$ 个节距，板阻 $q=12/(D/a)^2=3$。若界面速度或压力中心出现为维持通道而裁切的情况，直接拒绝该离散。

设 $\mathcal A$ 为单格 MAC 鞍点矩阵，包含速度耗散、板阻项 $qM_u$ 及散度约束。$M_u$ 是面速度双元面积对角阵，压力行取零。写局部速度压力向量为 $Pz+Lx$，其中 $z$ 为消去的自由度，$x$ 为保留的局部界面系数，$P$ 为内部注入，$L$ 为法向通量与单格压力常数的提升。内部压力去掉一个参照自由度。记 $R$ 取切向内侧速度，$T$ 把界面系数映射到切向迹，$W$ 记录对切向迹的半格弹簧权重。两列载荷中任取一列 $f$，其驻值泛函为

$$
\frac12(Pz+Lx)^T\mathcal A(Pz+Lx)
+\frac12\|R(Pz+Lx)-Tx\|_W^2-f^T(Pz+Lx).
$$

令 $H=RL-T$。逐项求导并把两个右端组成 $F$，得到

$$
A=P^T\mathcal AP+(RP)^TW(RP),\quad
B=P^T\mathcal AL+(RP)^TWH,\quad
C_0=L^T\mathcal AL+H^TWH.
$$

内部方程给出 $Z=A^{-1}(P^TF-BX)$，代回界面方程和速度均值观测，得

$$
S=C_0-B^TA^{-1}B,\quad d=L^TF-B^TA^{-1}P^TF,\quad
B_0=F^TPA^{-1}P^TF,\qquad U=B_0+d^TX.
$$

$B_0$ 是单格的两列体力响应，$U$ 是该格未乘深度的两方向平均速度矩阵。最后一个等式利用了离散体力与速度平均之间的功共轭。每条边保留 6 个法向余弦模式和 5 个切向正弦模式，另有 8 个角点速度及一个单格压力自由度，共 $4\times(6+5)+8+1=53$ 个局部系数。R6 表示每条边的法向模态数。

设 $J_i$ 从全局系数中取出第 $i$ 格的局部系数。历史 [fab_adjoint.assemble](https://github.com/dudaxing/Complex-shaped-hydrodynamic-metamaterials/blob/01f3a33964ae525ebc73c81ea287bb025a0222b6/verification/fab_adjoint.py) 组装

$$
K=\sum_iJ_i^TS_iJ_i,\qquad D_0=\sum_iJ_i^Td_i,\qquad
KY=D_0,\qquad U_i=B_{0i}+d_i^TJ_iY.
$$

全局维数为 $2(50)(51)(11)+2(51)^2+50^2=63802$。压力仅与常数法向模式耦合。求解采用归档 `lid_full.solve` 的对称对角均衡、稀疏分解及原方程残差检查。每个候选都重新组装完整的 R6 系统，检查原系统相对残差、单元积分通量残差、整体互易性均小于 $10^{-7}$，且平均流动度的最小特征值为正。

## 3　双载荷观测与伴随替换导数

令 $V$ 为同网格背景场，$\mathcal C,\mathcal E$ 分别为核心和外区采样格集合。把所有外区的 $2\times2$ 矩阵纵向堆叠，定义

$$
W_b=(V_{\mathcal E}^TV_{\mathcal E})^{-1/2},\quad
R_b=(U_{\mathcal E}-V_{\mathcal E})W_b,\quad
G=R_b^TR_b,\quad C=\overline U_{\mathcal C}\overline V_{\mathcal C}^{-1}.
$$

优化用的七分量为 $w=(G_{11},G_{12},G_{22},C_{11},C_{12},C_{21},C_{22})$。这里 $G$ 为外场 Gram 矩阵，标量核心增益另记为 $\sqrt{\det C}$。外场误差是 $\sqrt{\lambda_\max(G)}$，非共形误差为 $\tfrac12\sqrt{(C_{11}-C_{22})^2+(C_{12}+C_{21})^2}$。$C$ 尚未扣除目标。若提供同网格 MAC 标称锚点 $U_{\rm ref},V_{\rm ref}$，则仅在观测阶段采用 $U_{\rm ref}+U-U_{\rm CAD}$ 和 $V_{\rm ref}$。未提供时直接采用 R6 场。该偏移不改变 $dU$，但会改变观测导数的取值点。

令 $T_{i,k}=\partial w_k/\partial U_i$，双点积采用 Frobenius 内积。由于背景冻结，

$$
dG=(dU_{\mathcal E}W_b)^TR_b+R_b^T(dU_{\mathcal E}W_b),\qquad
dC=\overline{dU}_{\mathcal C}\overline V_{\mathcal C}^{-1}.
$$

对单格替换，把该格的 $(S_i,d_i,B_{0i})$ 在旧块和新块之间做仿射插值，用上点表示相对于插值参数在零点的导数。令 $Y_i=J_iY$。由 $KY=D_0$ 得

$$
K\dot Y=J_i^T(\dot d_i-\dot S_iY_i).
$$

对每个观测量求两列伴随方程 $K^T\Lambda_k=\sum_lJ_l^Td_l T_{l,k}$。利用 $\dot U_l=d_l^TJ_l\dot Y+\mathbf 1_{l=i}(\dot B_{0i}+\dot d_i^TY_i)$ 有

$$
\dot w_k=T_{i,k}:(\dot B_{0i}+\dot d_i^TY_i)
+(J_i\Lambda_k):(\dot d_i-\dot S_iY_i).
$$

程序调用同一归档的 `describe` 和 `swap_derivatives`。14 个伴随列一次提交，完全为零的列可直接置零。非零列先归一化求解，再恢复尺度。对多格同时替换，右端在起点可加，有限步长的相互作用仍需重装配。该导数针对凝聚块之间的插值，不等同于连续截面形状导数。

## 4　候选生成、回调和预算

`generate(root, device, mesh=30, budget=12, score=None, anchor=None)` 返回布局字典、原始 R6 场字典和逐项账本。布局与场按 `bg`、`cad`、`fab`、`c00` 等标签对应。每个场为 $(50,50,2,2)$，最后两个轴分别为速度分量和驱动方向。标称深度积分场需乘 2。可选 `anchor` 是一对同网格的原始 CAD 与背景场。

传入的目标 `score(device, center, trial, arm)` 对每次路径扩展直接计算排序代价。`center` 是长度为 7 的中心观测，`trial` 形状为 $(N,7)$，每行是 $w_0+\sum_{i\in P}\dot w_i+\dot w_j$。$P$ 表示已选替换，$j$ 表示拟加入的单格动作。`arm` 取 0 至 3。返回长度 $N$ 的代价向量，越小越好，正无穷表示排除。输入的一阶 Gram 可能不是半正定，目标中至少应把负的最大特征值截至零再开平方。省略 `score` 才会使用仅含标称增益、非共形与外场的消融目标。

每个搜索方向都从同一个 CAD 重新出发。每层枚举尚未编辑的位置，先用回调打分，再在代价顺序中核验几何。合并仅编辑顺序不同的路径，每层保留最多六个状态。四个方向共享已输出的几何集合。预算 12 时每个方向保留 1、4、12 格处的最优未重复布局。预算 16 时取 1、4、10、20 格。没有符合规则的扩展时报告失败。候选经完整几何筛查和非线性 R6 重装配，再调用相同的代价函数，便于量化初筛误差。

新布局预算 $B$ 对应 $B+3$ 次双列 R6 前向求解和一次最多 14 列的伴随求解。这里把背景、CAD 与 fab 单列计入前向次数。每个不同几何键还需要一次局部凝聚。`score_evals` 累加的是扩展时提交给目标的行数，与实际重装配次数、完整整机 Stokes 次数分别记账。四个方向是同一起点的候选探索，和多个独立初始布局有所区别。

## 5　独立小型导数复核

[复核程序](test_gap_r6.py)在 $3\times3$ 个单格、M12、R6、板阻 3 的小型系统上，采用归档的真实交错网格凝聚与显式稀疏直接解。对 3 个单格方向及其线性组合 $(1,-0.5,0.6)$，直接重新组装正负扰动系统。比较 $\{w(h)-w(-h)\}/(2h)$ 与伴随预测的七维方向导数，按方向导数二范数归一。下表是四个方向中的最大值。

| 块插值步长 $h$ | 最大相对差 |
|---:|---:|
| $10^{-2}$ | $5.12973\times10^{-4}$ |
| $10^{-3}$ | $5.12774\times10^{-6}$ |
| $10^{-4}$ | $5.12456\times10^{-8}$ |

双载荷与伴随最大相对残差为 $9.43\times10^{-15}$。每缩小十倍步长，误差约缩小百倍，符合中心差分二阶截断误差。这只验证离散导数，不能据此推定整格替换的预测误差或三维流动精度。

主线测试无需历史分支。小型复核使用[统一归档打包器](conc_bundle.py)生成的独立源码树，示例中的目录须为空。

```powershell
python -B -m unittest verification.test_gap_r6
git fetch origin research/robust-3d-archive
python -B -m verification.conc_bundle output/gap_r6_check
Copy-Item -LiteralPath verification/gap_r6.py,verification/test_gap_r6.py -Destination output/gap_r6_check/verification
Push-Location output/gap_r6_check
python -B -m verification.test_gap_r6 --archive-check
Pop-Location
```
