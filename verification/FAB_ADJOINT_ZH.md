# 六阶界面算子的换块伴随导数与可信范围

[候选打分实现](fab_adjoint.py) · [独立核验程序](fab_adjoint_check.py) · [单元测试](test_fab_adjoint.py) · [逐分量记录](data/fab_adjoint.csv) · [深度模型](TOL_MODEL_ZH.md)

换块导数可在同一次全局分解中筛查大量单元替换。它描述两个凝聚块之间的仿射插值在起点的变化。**一个完整替换可能使该近似给出的改善方向反转。** 本文以七个观测量为微分对象，避免在外场或核心误差出现重特征值时强行指定唯一最坏方向。

## 1　固定工况、固定校正项下的响应

取 $n\times n$ 个单元，记 $N=n^2$。每个单元已经独立处理该工况下的几何变形、板面阻力和迹基约束。$R_i$ 从全局界面未知量提取第 $i$ 格的局部量。固定一个网格、几何工况和无量纲板间距 $D$，记对称 Schur 块、两列载荷、自响应矩阵分别为 $S_i,d_i,B_i$。全域及局部观测方程是

$$
A=\sum_iR_i^\top S_iR_i,\qquad
F=\sum_iR_i^\top d_i,\qquad AY=F,\qquad Y_i=R_iY,
$$

$$
U_i=B_i+d_i^\top Y_i+\Omega_i .
$$

$Y$ 有两列，分别对应两个仿射压力驱动。$\Omega$ 为已选定的标称全域解与 R6 标称场之差，或为零。它在本次微扰中固定。若将每个新布局都重新锚定，其真实变化还包含 $\dot\Omega_i$，下式未估计该项。新布局接受或独立验证时需要明确采用的锚点。

对每个待换单元，设 $\Delta S_i,\Delta d_i,\Delta B_i$ 为目标块减去原块，其他单元的增量为零。以 $t$ 沿三个矩阵同时作线性插值。在 $A$ 可逆的邻域内，逆矩阵连续可微。对 $A(t)Y(t)=F(t)$ 求导，

$$
A\dot Y=\sum_i R_i^\top(\Delta d_i-\Delta S_iY_i),\quad
\dot U_i=\Delta B_i+\Delta d_i^\top Y_i+d_i^\top R_i\dot Y.
$$

单独插值每个形状参数一般不生成这条矩阵路径。物理布局只对应起点和目标块终点。中心差分用到的负 $t$ 只用来检查代数微分。

## 2　有限顶隙消元及其反向传播

设 $K=N^{-1}\sum_i U_i$，无量纲顶隙 $0\le g<D$，定义

$$
q=\frac{12}{D^2},\quad \alpha=\left(\frac gD\right)^3,\quad
J=(I-\alpha q K)^{-1},\quad P=(1-\alpha)J,\quad c=\frac{qg^3}{12}.
$$

若 $0\preceq qK\preceq I$，则逆矩阵存在。按共同流道和均匀旁路消元，局部深度积分响应为

$$
Q_i=DU_iP+\frac{g^3}{12}(I-qKP).
$$

固定 $D,g$，由逆矩阵求导得 $\dot P=\alpha qJ\dot K P$。代回得到

$$
\dot Q_i=D\dot U_iP+Z_i\dot K P,\qquad
Z_i=(DU_i-cK)\alpha qJ-cI .
$$

若标量观测 $z$ 满足 $\dot z=\sum_i\langle T_i,\dot Q_i\rangle_F$，其中 $\langle X,Y\rangle_F=\operatorname{tr}(X^\top Y)$，将 $\dot K=N^{-1}\sum_j\dot U_j$ 代入并交换求和，

$$
\dot z=\sum_i\langle H_i,\dot U_i\rangle_F,\qquad
H_i=\left(DT_i+\frac1N\sum_j Z_j^\top T_j\right)P^\top.
$$

即使本单元不在核心与外场观察区，只要有限顶隙引起的整体反馈项非零，仍可能有 $H_i\ne0$。$g=0$ 时 $H_i=DT_i$。同一套平面块允许不同的 $g$ 共享分解，前提是 $D$、面内几何及阻力不变。抬盖若改变了 $D$，应换用相应的块库。

## 3　七项观测与矩阵伴随

背景也按相同工况求取深度积分场 $Q_i^{\rm bg}$，在当前单元替换中保持固定。记外场和核心索引集为 $\mathcal O,\mathcal C$，要求背景外场 Gram 正定、核心平均可逆。定义

$$
W=\left[\sum_{i\in\mathcal O}(Q_i^{\rm bg})^\top Q_i^{\rm bg}\right]^{-1/2},\qquad
V=\left[\frac1{|\mathcal C|}\sum_{i\in\mathcal C}Q_i^{\rm bg}\right]^{-1},
$$
$$
L_i=(Q_i-Q_i^{\rm bg})W,\qquad
G=\sum_{i\in\mathcal O}L_i^\top L_i,\qquad
C=\frac1{|\mathcal C|}\sum_{i\in\mathcal C} Q_i V-C_* .
$$

此处 $C$ 已扣除目标，$L_i$ 只表示局部归一化外场残差。七个观测量和全局损失定义为

$$
z=(G_{00},G_{01},G_{11},C_{00},C_{01},C_{10},C_{11}),\qquad
L^2=\lambda_{\max}(G)+\|C\|_2^2.
$$

令 $e_j$ 为第 $j$ 个单位列向量。由乘积求导，七项在 $Q_i$ 上对应的梯度分别为

$$
T_i^{G_{jk}}=\mathbf1_{i\in\mathcal O}\left[
(L_i e_j)(We_k)^\top+(L_i e_k)(We_j)^\top\right],
\quad
T_i^{C_{jk}}=\frac{\mathbf1_{i\in\mathcal C}}{|\mathcal C|}e_j(Ve_k)^\top .
$$

对每个分量 $\ell$ 按第 2 节求 $H_i^\ell$，定义伴随矩阵

$$
A^\top\Lambda^\ell=\sum_i R_i^\top d_i H_i^\ell .
$$

它有两个右端，可与原方程共享分解。将 $\dot Y$ 从全局求导项中消去，

$$
\boxed{
\dot z_\ell=
\sum_{i\ \mathrm{changed}}\left[
\left\langle H_i^\ell,\Delta B_i+\Delta d_i^\top Y_i\right\rangle_F
+\left\langle R_i\Lambda^\ell,\Delta d_i-\Delta S_iY_i\right\rangle_F
\right].
}
$$

每个独立的平面系统用两列原始右端，每组观测再加 14 列伴随右端。对同一基点的联合替换，七项方向导数等于各单换方向导数之和，求和时须避免重复更新同一单元。各方向另有局部矩阵收缩开销，不再新增全局分解。

## 4　有限替换与误判来源

设 $A_1=A+\Delta A$ 可逆，$Y_1$ 为整步解。用上文切向方程可得精确余项

$$
Y_1-Y=A_1^{-1}A\dot Y,\qquad
Y_1-Y-\dot Y=-A_1^{-1}\Delta A\dot Y,
$$

$$
U_{i,1}-U_i-\dot U_i
=d_i^\top R_i(Y_1-Y-\dot Y)+\Delta d_i^\top R_i(Y_1-Y).
$$

例如固定某一可逆邻域时，$\|Y_1-Y-\dot Y\|\le\|A_1^{-1}\|\|\Delta A\|\|\dot Y\|$。若 $\Delta A$ 大或替换后系统病态，就不能据此认定整步误差很小。即使局部场线性，外场 Gram 仍有二次项，顶隙还引入 $P(K)$ 的非线性映射。

`loss2` 对预测的 $G+\dot G$ 取最大特征值并将负值截到零，对 $C+\dot C$ 重算谱范数平方。它给出一阶七量对应的分数，不是对 $L^2$ 作一次线性 Taylor 展开。若目标真值为 $G_1,C_1$、预测为 $\widehat G,\widehat C$，由最大 Rayleigh 商和谱范数反三角不等式，

$$
|\widehat L^2-L_1^2|
\le \|\widehat G-G_1\|_2
+(\|\widehat C\|_2+\|C_1\|_2)\|\widehat C-C_1\|_2.
$$

第一项也适用于截零，因为 $G_1\succeq0$。这项不等式需要观测余量，无法仅凭微分残差证明换块顺序。使用时应对入围的整步布局重装 R6，再依据多网格和多场景实算结果选择，并用独立全域计算检查预测漂移。

## 5　独立数值核验

选用 $4\times4$ 个异质单元，每节距 12 个压力格和六阶迹基，含六种矩形及旋转椭圆。固定总深度 $D=2.05$，即 1640 μm，顶隙分别为 0、80 μm，对应柱高 1640、1560 μm。以固定的全域方柱阵列为参考背景，核心目标为旋转 60°。这是导数诊断阵列，损失值不能用于给 40 mm 器件排名。

沿扁平索引 0、5、6、11 的四个单独替换和这四格的联合方向，分别取无校正、固定校正两种模式。固定偏置由同截面同深度的全域 MAC 初始解减初始 R6 解，沿方向保持不变。联合方向不重复同一单元。五个中心差分步长为 $2^{-4}$ 到 $2^{-8}$，总计 100 行，存储每项的伴随值、切向值和中心差分值。

- 将原始场与 [R6 原装配路径](port_operator.py) 的全局解直接比较。另将每个完整 $S_i$ 散入全局矩阵，利用 SuperLU 直接求 $\dot Y$，不通过伴随求导。
- 对有限顶隙，独立求解 $P+q(g/D)W_g=I$ 及 $qKP+12W_g/g^2=I$ 构成的 $4\times4$ 系统，并直接求导。利用 $Q_i=DU_iP+gW_g$ 核对观测及七个方向导数。
- 中心差分在 $S_i,d_i,B_i$ 插值后重新解全局方程，使用 [原有观测函数](neighbor_fields.py) 取值。令 $e_h=\|(z(h)-z(-h))/(2h)-\dot z\|_2/\|\dot z\|_2$，由沿路径的三阶可微性，期望 $e_h=O(h^2)$。
- 当前常体力加载在固定法向迹的局部无散空间中可由压力吸收。对本例第 5 格，物理替换的 $\|\Delta d\|_F$ 与 $\|\Delta B\|_F$ 分别仅约 $7.2\times10^{-16}$、$4.4\times10^{-18}$。因此另设非退化代数探针，单独改变 $S$、$d$、$B$ 后核对直接切向及中心差分，并跨过 160 个候选的分批边界。人工探针不算作新的物理设计。

| 检验项 | 本次结果 |
|---|---:|
| 初始原始场与原 R6 的最大绝对元素差 | 0 |
| 初始七量的最大绝对差 | $4.45\times10^{-16}$ 以内 |
| 原方程与伴随方程最大相对残差 | $8.45\times10^{-15}$ 以内 |
| 七项伴随与直接切向最大绝对差 | $6.67\times10^{-15}$ 以内 |
| 80 个相邻步长对的 $\log_2(e_h/e_{h/2})$ | 2.000 至 2.059 |
| 20 条方向与工况组合在 $h=1/256$ 的最大 $e_h$ | $2.09\times10^{-4}$ 以内 |

### 整步反例

下表固定 80 μm 顶隙和初始校正项，基点 $L^2=3.480505$。预测按七量线性增量重算分数。整步列在目标块上重装并求解 R6，沿用同一偏置。

| 换块方向 | 预测 $L^2$ | 整步重算 $L^2$ |
|---|---:|---:|
| 第 0 格 | 2.799692 | 3.085402 |
| 第 5 格 | 7.759100 | 2.708785 |
| 第 6 格 | 3.601745 | 3.954806 |
| 第 11 格 | 3.481623 | 3.495330 |
| 四格联合 | 8.714516 | 3.001540 |

两种顶隙与两种偏置下，第 5 格和四格联合均将实际下降预测为上升，合计 8/20 条。四格联合的七量整步相对增量误差最高约为 5.046。此结果表明过强的一阶筛选会漏掉真正有利的候选，不能把上述样本中的比例当作整机失效率。

## 6　复现

~~~powershell
python -B -m verification.fab_adjoint_check
python -B -m unittest -v verification.test_fab_adjoint
~~~

默认生成 [fab_adjoint.csv](data/fab_adjoint.csv)。可用 `--output` 指定新的表路径。表中 `C00` 至 `C11` 是核心残差在给定方向上的导数，`replace_obs_rel` 为 $\|z(1)-z(0)-\dot z\|_2/\|z(1)-z(0)\|_2$。同一方向与工况的整步数据在不同中心差分步长上重复，统计整步误判时仅计一次。
