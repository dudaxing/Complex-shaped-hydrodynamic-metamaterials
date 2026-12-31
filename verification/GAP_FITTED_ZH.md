# 无隙聚流器的独立贴体有限元复核

[求解器](gap_fitted.py)对同一横截面起两次独立计算，平面板阻模型与无隙三分量 Stokes 模型各自组装。每次求解都是完整阵列的两个单位驱动，包含所有内外接缝自由度。没有使用 MAC 切壁弹簧、周期拼接或六阶界面基。输入几何、外侧自然边界、核心与外场掩模、增益目标仍沿用[整机定义](CONC_METHOD_ZH.md)，这样便能在相同物理口径下检验水平离散的影响。

## 1　几何与近似空间

用节距 $a=800\,\mu\mathrm m$ 归一化全部长度，板距为 $t=D/a$。无隙取 $H_p=D$，锁定样件 $D=1600\,\mu\mathrm m$ 对应 $t=2$。第 $(i,j)$ 个柱的源截面顶点为

$$
x_{ij,k}=(i+1/2,j+1/2)^\top+R(\theta_{ij})\xi_{ij,k}.
$$

$\xi_{ij,k}$ 来自 [V6 冻结轮廓](./_v6_frozen/study_v6_tomas_micro.py)的 `shape_local_polygon`，曲线用 `n_pts=2880`。与 CAD 坐标的关系是 $x_{\rm mm}=0.8x_{ij,k}-(20,20)^\top$。程序按单元顺序计算 `int32` 形状数组和 `float64` 九参数数组的小端字节摘要。锁定布局及对照的匹配由[输入复核](conc_inputs.py)提供。新候选必须按其自身键记录。

$P$ 表示每条单元外边的分段数，速度边界有 $2P$ 段，压力边界有 $P$ 段。柱壁轮廓按默认容差 $0.012/P^2$ 简化，分裂长弦，在壁面附近加两圈内部点。Delaunay 三角剖分后检查外轮廓、内轮廓、面积和正向性。若有遗漏的内轮廓边，沿原弦中分并重新构网。网格变化会同时改变三角剖分及柱壁近似。`phase` 仅移动内部初始点，`chord` 调整简化容差的分子。$P$ 与 MAC 的 $M$ 数字不可直接等同。

记各多边形柱从平面正方形剔除后所得区域为 $S_h$，深度不变时流域为 $S_h\times(0,t)$。每个速度标量使用连续二次 Lagrange 元 $V_h$，柱壁上的顶点和边中点取零。压力用连续一次元 $Q_h$，保留柱壁压力。相邻单元共享整条接缝上的二次速度和一次压力。外边界保留所有变量，对压强扰动采用拉普拉斯弱式的自然条件 $\partial_n u-pn=0$，两列驱动力为 $e_1,e_2$。常数压力能通过开放边界功被检测，故不另加零均值条件。

令 $v_i$ 为 $V_h$ 的自由节点基，$\eta_r$ 为 $Q_h$ 的节点基，定义

$$
\begin{aligned}
K_{ij}&=\int_{S_h}\nabla v_i\cdot\nabla v_j,\qquad
M_{ij}=\int_{S_h}v_i v_j,\qquad f_i=\int_{S_h}v_i,\\
(D_\ell)_{ri}&=-P\int_{S_h}\eta_r\partial_\ell v_i,\qquad
C_{ri}=\int_{S_h}\eta_r v_i,\qquad
D_h=[D_1\ D_2].
\end{aligned}
$$

压力测试函数乘 $P$ 仅用于变量尺度。三角形面积为 $A$，重心坐标为 $\ell_i$，节点次序为三个顶点和边 $12,23,31$。二次基为 $(2\ell_i-1)\ell_i,4\ell_i\ell_j$。由

$$
\int_T\ell_1^r\ell_2^s\ell_3^k
=2A\frac{r!s!k!}{(r+s+k+2)!}
$$

可得载荷在顶点为零、边中点为 $A/3$，二次质量阵可逐项精确积分。完整单元上的一次基可由二次基线性组合，因此先按下式计算混合质量，再剔除无滑移速度列，

$$
C_T=\begin{bmatrix}
1&0&0&1/2&0&1/2\\
0&1&0&1/2&1/2&0\\
0&0&1&0&1/2&1/2
\end{bmatrix}M_T.
$$

刚度和散度项的被积函数 均至多二次，三条边的中点等权求积即精确。以上结论针对直边三角形。弯曲柱壁的多边形近似误差另计。

## 2　两种较低成本的参照计算

**`level=0`** 返回均匀板距下 2.5D 模型的满高基场。分量阵为 $K+12M/t^2$，右端与观测载荷均为 $\sqrt t\,f$，散度块为 $D_h$。Stokes 型线性问题下，速度和压力随右端同步缩放。观察量因此恰为单位驱动深度均值乘 $t$。若把该基场交给旧顶隙传递函数，需要先除以 $t$ 恢复深度均值。

**`level=-1`** 仅保留一个抛物线速度模态，限制竖向分量为零。取 $\phi(z)=4(z/t)(1-z/t)$，有

$$
\int_0^t\phi=\frac{2t}{3},\qquad
\int_0^t\phi^2=\frac{8t}{15},\qquad
\int_0^t(\phi')^2=\frac{16}{3t}.
$$

将 $\phi$ 按 $L^2(0,t)$ 单位化，分量阵为 $K+10M/t^2$，载荷与观测因子为 $\sqrt{5t/6}$。系数 $10$ 来自按速度模态加权的耗散投影，系数 $12$ 来自原模型的深度平均壁面阻力。二者仅在无柱平板解析流动度上必然一致。

## 3　无隙三分量模型

### 3.1 竖向模态与连续性

**`level=1`** 沿用无隙 MAC Z1 的两支水平原始基组成列向量 $\phi$，

$$
\phi_0=4(z/t)(1-z/t),\qquad
\phi_1=(1-e^{-8z})(1-e^{-8(t-z)}).
$$

二者关于中面对称，在板面为零。令 $J_j(z)=\int_0^z\phi_j$，$c_j=J_j(t)$。以 $s=z/t$、$a_z=e^{-8z}$、$b_z=e^{-8(t-z)}$、$e=e^{-8t}$ 记

$$
J_0=t(2s^2-4s^3/3),\qquad
J_1=(1+e)z-(1-a_z+b_z-e)/8,\qquad
c=(2t/3,(1+e)t-2(1-e)/8)^\top.
$$

设 $H=\int\phi\phi^\top$，$T=\int\phi'\phi'^\top$。两支函数线性无关，且端点为零，所以 $H,T$ 均正定。取 $TV=HV\Lambda$、$V^\top HV=I$，定义 $\Phi=V^\top\phi$ 和 $w=V^\top c$。这样可分别组装两个水平模式的速度刚度，避免在水平分量间引入稠密质量耦合。代码对 $H,T$ 和竖向范数用 64 点 Gauss–Legendre 积分。

取 $u=(-c_1/c_0,1)^\top$、$N=\|u^\top J\|_{L^2(0,t)}$。仅有一个独立的零均值水平模态组合。其原函数是适合竖向速度的奇模态

$$
\psi=u^\top J/N,\quad
\psi(0)=\psi(t)=0,\quad
\psi'=\Phi^\top\beta,\quad
\beta=V^{-1}u/N,\quad
w^\top\beta=0.
$$

考虑水平速度 $U=\sum_{j=0}^1\Phi_j U_j$ 与竖向速度 $W=\psi\,W_h$，其中 $U_j\in V_h^2$，$W_h\in V_h$。因此能在柱边和板间出现非零竖向流动。三维散度逐项为

$$
\nabla\cdot(U,W)=
\sum_{j=0}^1\Phi_j(\nabla_\parallel\cdot U_j+\beta_jW_h).
$$

用 $P\Phi_j\eta_r$ 分别测试，有

$$
D_h U_j-P\beta_j C W_h=0,\qquad j=0,1.
$$

这里已将函数与节点系数按上下文对应。故任一高度上对每个平面压力测试函数的散度矩均为零，乘 $w_j$ 后求和还得到深度积分通量的弱连续性。该离散采用 Taylor–Hood 弱约束，通常不会逐点满足散度为零。与 MAC 直接由差分散度积分重建 $W$ 相比，此处三个分量均为独立有限元未知量。

### 3.2 黏性耗散与压力块

将上式代入 $\int|\nabla(U,W)|^2$，由水平模态在质量及导数内积下的正交性，以及 $\|\psi\|^2=1,\|\psi'\|^2=\beta^\top\beta$，可得速度矩阵

$$
\begin{aligned}
A_j&=K+\Lambda_{jj}M,\qquad A_w=K+(\beta^\top\beta)M,\\
A&=\operatorname{diag}(A_0,A_0,A_1,A_1,A_w),\\
B&=\begin{bmatrix}D_h&0&-P\beta_0 C\\0&D_h&-P\beta_1 C\end{bmatrix}.
\end{aligned}
$$

设 $f_d=\operatorname{diag}(f,f)$ 为两方向平面单位载荷，$F=[w_0 f_d^\top,w_1 f_d^\top,0]^\top$。整机系统为

$$
\begin{bmatrix}A&B^\top\\B&0\end{bmatrix}
\begin{bmatrix}X\\p_h\end{bmatrix}
=\begin{bmatrix}F\\0\end{bmatrix}.
$$

速度矩阵正定，若平面 $D_h$ 满行秩，各自的水平列即保证 $B$ 满行秩，故离散解唯一。局部和全局消元遇到奇异块或残差超限时不能接受该结果。单个网格求解成功不能提供跨网格一致的稳定性常数。

## 4　全迹凝聚和数值验收

每个单元保留外边的全部二次速度与一次压力。单个速度分量有 $8P$ 个外围节点，单个压力模态有 $4P$ 个。因此平面和抛物线参照每格保留 $20P$ 个自由度，三分量模型保留 $48P$ 个。以 $b,i$ 表示接缝及内部自由度，含压力的单格矩阵为 $T$，两列右端为 $f$。消去内部自由度，

$$
S=T_{bb}-T_{bi}T_{ii}^{-1}T_{ib},\quad
d=f_b-T_{bi}T_{ii}^{-1}f_i,\quad
C_*=f_i^\top T_{ii}^{-1} f_i .
$$

取出所有接缝解 $y_b$ 后，单位面积格上的深度积分通量直接由功共轭载荷给出，

$$
f_b^\top y_b+f_i^\top T_{ii}^{-1}(f_i-T_{ib}y_b)=C_*+d^\top y_b.
$$

[局部有限元](https://github.com/dudaxing/Complex-shaped-hydrodynamic-metamaterials/blob/01f3a33964ae525ebc73c81ea287bb025a0222b6/verification/lid_limit_fem.py)和[递归消元](https://github.com/dudaxing/Complex-shaped-hydrodynamic-metamaterials/blob/01f3a33964ae525ebc73c81ea287bb025a0222b6/verification/lid_limit_nested.py)来自固定研究提交。递归消元保留每块与其余区域共享的接缝，最外边也是自由变量。设正方形阵列每边 $n$ 格、速度和压力分量数为 $N_v,N_p$，全部单元边界上不同自由度的计数为

$$
N_{\rm tr}=(n+1)[N_v(4Pn+1-n)+N_p(2Pn+1-n)].
$$

每个标量沿 $n+1$ 纵横网线各计一次再减掉重复的 $(n+1)^2$ 个交点，即得上式。程序逐次累计消元行数与此值核对。

- `local_res` 是单格内部多右端相对残差的最大值，`asym` 检查凝聚矩阵、观测常数项及载荷的对称关系。`residuals` 是所有接缝上回代后两方向装配残差相对于凝聚右端的二范数比。它不等于显式重构全部内部未知量后的残差。
- `reciprocity` 为整机深度积分流动度矩阵 $\bar K$ 的相对反对称误差。以上量要求小于 $10^{-7}$。对称部分的两个特征值要求在 $(0,t^3/12)$ 内。上界来自放宽柱约束并用空平板抛物线解极大化驱动功减耗散。无隙三维子空间包含单抛物线解空间，固定水平网格下应有 $\bar K_{1}-\bar K_{-1}\succeq0$，但归一化后的增益没有同样的单调性。
- `delta_area` 为源轮廓多边形与简化多边形对称差面积除以阵列面积，`hmax` 是以节距为单位的最大三角形边长，`min_quality` 取 $4\sqrt3 A/\sum_e |e|^2$ 的最小值。网格变化时应同时关注边界形状、劣质三角形及观测漂移。`mesh_sha256` 按单元顺序组合水平网格指纹，`key` 和 `field_sha256` 分别对应实际输入与输出。

本验证对无隙三维仅取一个已明确给出的模态空间。水平加密不能消除其竖向截断误差。短柱或抬盖导致流域不再是上述直积，此版本不作三维开隙计算。使用 `level=0` 满高场外加顶隙传递仍属于 2.5D。除非有进一步余项控制，贴体与 MAC 的差异或相邻贴体网格的差异均不构成连续极限的严格误差上界。

## 5　复算与单元测试

需要 NumPy、SciPy 和 Shapely 2。首次在主线工作树执行时，本地应有 `git fetch origin research/robust-3d-archive` 获取的固定提交。离线运行可将两个归档模块放在 `verification` 下，另保留 `verification/_v6_frozen/study_v6_tomas_micro.py`。上述三份源码在加载前核对统一换行符的 SHA-256。对两种布局和同网格同模型背景可共享 `cache={}`，不同分辨率应及时释放。`budget` 是递归块的内存保留阈值，超出时转入临时文件，求解过程的总内存还包括局部块和稠密分解工作区。

```python
from verification.conc_inputs import case
from verification.gap_fitted import solve

cache = {}
responses = {}
for dev, tag in (("uniform", "bg"), ("circ_conc", "cad"), ("circ_conc", "fab"),
                 ("comp_conc", "cad"), ("comp_conc", "fab")):
    sid, params = case(dev, tag)
    responses[dev, tag] = solve(dev, sid, params, 6, level=1, cache=cache)
```

执行 `python -B -m unittest verification.test_gap_fitted -v`。小型核验包括两三角形空板的解析流动度、单个旋转矩形的非零竖向速度和独立三次 Hammer 求积散度检查、$2\times2$ 异质阵列的全部混合未知量直接组装与凝聚解逐格对照。独立积分的压力测试残差及逐格双驱动通量差均按 $10^{-11}$ 绝对容差核对。没有可用的固定研究模块或几何依赖时，对应数值测试会明确跳过。
