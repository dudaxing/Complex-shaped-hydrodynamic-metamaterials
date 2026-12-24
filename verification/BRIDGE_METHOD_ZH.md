# 跨工况补偿、跨区配对与有量纲逐点验收

[主结果](BRIDGE_ZH.md) · [反转的全因子实验](BRIDGE_GAIN_ZH.md) · [圆形隐身器机制](BRIDGE_CLOAK_ZH.md) · [实际配对拆解](BRIDGE_LOCAL_ZH.md) · [容限校核](BRIDGE_TOL_ZH.md) · [搜索审计](BRIDGE_AUDIT_ZH.md)

## 1　比较对象与证据层级

起点为 [59778cf](https://github.com/dudaxing/Complex-shaped-hydrodynamic-metamaterials/tree/59778cf7556971378c9140bb0b49e8ffc6ce07e0/verification)。器件边长 40 mm，固定 50×50 单元，节距 $p=800$ μm。M30、M40 分别在每节距上用 30、40 个压力格。沿用两列正交载荷、匹配工艺和器件区域的背景、固定晶格与[既有菜单](data/guard_domain.npz)。只改变壳区截面、尺寸、方向。制造几何采用上一轮规则，生成时依次检查原子涉及的八邻边及标称净距 90.40 μm，归档时按 30 种面内几何复查规定测线最小特征与净距 80 μm。[几何检查](fab_qa.py)不覆盖刀具可达性、封盖形变或粘接质量。

记 $H$ 为[上一轮](data/coop_revised.csv)两类逐点限制一起启用时三个实验组中综合分最低的 57 工况获选几何，始终按同一件实物比较。另取两个不同起点用于探测局部权衡。表内均为上一轮名称，后文用 inc、alt、repair 作为本轮标签。

|器件|inc，即 $H$|alt|repair|
|---|---|---|---|
|复杂聚流|full|free|fixed_refine|
|圆形隐身|fixed_refine|full|coop_refine|
|复杂隐身|coop_refine|full|peak_refine|
|圆形聚流|full|fixed_refine|coop_refine|
|圆形旋转|fixed_refine|coop_refine|peak_refine|
|复杂旋转|full|coop_refine|peak_trial|

一个点 $i=(m,s)$ 由网格和工况构成。按[场通道](bridge_fields.py)使用以下层级。下表训练通道均有独立面内场，尺寸以 μm 表示。MAC 指沿用的交错网格整机数值解。表中同一行不同顶隙共享面内场，独立计算旁路修正。

|工况名称|面内工艺|总板距|顶隙|
|---|---|---:|---:|
|nominal、short160|标称|1600|0、160|
|mix_minus_1560_80、mix_minus_1640_0|复合减材|1640|80、0|
|plus5、plus5_short160|外移 5|1600|0、160|
|mix_plus_1640_0、mix_plus_1560_80|收缩 0.5%、外移 5、开运算 20|1640|0、80|
|plus2_shell|仅壳区外移 2|1600|0|

* train 每网格 9 点。每个中心分别用 5 个面内场校正 R6。仅本层参与候选生成、两次提名及初选。
* supported 每网格 17 点。增加 minus5、mix_minus_1560_0 两个独立 MAC 场及固定板距下的另外六个顶隙点。此时仍未读取本轮额外留出场。
* pilot 用上述 17 点与 40 个按标称场校正的 R6 预测形成 57 工况预判。该分支只用于研究预测误差。
* expanded 在 17 点上加 1600 μm、无顶隙的复合增材 mix_plus。按冻结几何重算三起点及六提名，参照分母同时替换。此时每网格 8 个面内 MAC 场、10 个基于它们的顶隙点。该工况在历史资料中有预测值，新增的是独立整机解。
* panel 对预判中的 mix_plus 作相同替换，形成每网格 18 个有直接场支持的点和 39 个预测。按 train → supported → expanded → panel 继承硬约束，pilot 仅继承 supported。每次扩展均用冻结池重新核验，不能把参与最终筛选的工况继续当作该筛选的盲测。

## 2　六阶响应、固定板距闭合与布局导数

### 2.1　双载荷凝聚

设第 $j$ 格内部未知量为 $y_j$，界面通量系数为 $Y_j=R_jY$。每一共享界面保留仓库原有六阶基，规范固定后写成

$$
K_j y_j+T_jY_j=f_j,\qquad
\sum_j R_j^\top (T_j^\top y_j+D_jY_j-g_j)=0.
$$

在对称、消元可逆的子空间内，代入 $y_j=K_j^{-1}(f_j-T_jY_j)$ 得

$$
S_j=D_j-T_j^\top K_j^{-1}T_j,\quad
d_j=g_j-T_j^\top K_j^{-1}f_j,\quad B_j=f_j^\top K_j^{-1} f_j ,
$$

$$
\mathcal A=\sum_j R_j^\top S_j R_j,\qquad
\mathcal A Y=\sum_j R_j^\top d_j,\qquad
U_j^6=B_j+d_j^\top Y_j .
$$

最后一式使用 $f_j^\top y_j+g_j^\top Y_j$。布局生成时对每个网格和通道分别计算 $\widehat U(x)=U^6(x)+U^{MAC}(x_c)-U^6(x_c)$，使用同工况 MAC 背景。反馈中心 $x_c$ 是本组首轮提名。legacy 对照只把器件端偏差换成同中心标称偏差，保持背景一致。仅壳外移时，菜单第零项在壳内可能出现，故在库尾另存一个标称背景块，仅给壳外固定格使用。工况外推则对同一布局、器件和背景各用 $U^{MAC}_0+U^6_s-U^6_0$，二者有不同的误差来源。

### 2.2　顶隙与七观测

总板距 $h$、顶隙 $g$ 均除以 $p$，令 $q=12/h^2,\ c=1/q,\ K=\sum U_j/2500,\ \alpha=(g/h)^3$。由[两层压降平衡](TOL_MODEL_ZH.md)，$(I-\alpha qK)P=(1-\alpha)I$。若 $\alpha\|qK\|_2<1$，Neumann 级数确保可逆。代回 $hU_jP+g^3(I-qKP)/12$ 有

$$
P=(1-\alpha)(I-\alpha qK)^{-1},\qquad Q_j=h[cI+(U_j-cI)P].
$$

固定 $h,g$ 的扰动满足 $\dot P=(I-\alpha qK)^{-1}\alpha q\dot K P$，所以 $\dot Q_j=h[\dot U_jP+(U_j-cI)\dot P]$。保留第二项才能反映旁路的全域反馈。

记上横线为核心平均，下标 0 在以下观测式中代表**同工况背景**。将外区各 $Q_j$ 垂直堆叠为 $Z$。令

$$
C=\bar Q\bar Q_0^{-1},\qquad V=(Z_0^\top Z_0)^{-1/2},\qquad
R=(Z-Z_0)V,\quad G=R^\top R.
$$

要求背景均值可逆、堆叠矩阵列满秩。对驱动 $\xi=V\eta$，$\|Z_0\xi\|=\|\eta\|$，故最大相对外场误差 $E=\sqrt{\lambda_{\max}(G)}$。目标 $C_*=\rho_*\mathcal R(\theta_*)$，置 $J=\|C-C_*\|_2,\ L=\sqrt{E^2+J^2}$。两个峰值的驱动方向可以不同。七个观测 $z$ 为 $G$ 上三角及 $C-C_*$ 按行展开。固定背景下，$\dot C=\dot{\bar Q}\bar Q_0^{-1}$，$\dot G=\dot R^\top R+R^\top\dot R$，$\dot R=\dot ZV$。这些线性式确定每个分量 $z_\ell$ 关于 $U_j$ 的 Frobenius 梯度 $T_{j\ell}$。

### 2.3　伴随与有限步修正

沿被替换块的割线作仿射路径，点表示在零处求导。校正项在该中心保持不变。直接微分给出

$$
\mathcal A\dot Y=\sum_jR_j^\top(\dot d_j-\dot S_jY_j),\quad
\dot U_j=\dot B_j+\dot d_j^\top Y_j+d_j^\top R_j\dot Y .
$$

令 $\mathcal A^\top\Lambda_\ell=\sum R_j^\top d_j T_{j\ell}$，对 $\dot Y$ 消元得到[伴随实现](fab_adjoint.py)

$$
\dot z_\ell=\sum_j \left[\langle T_{j\ell},\dot B_j+\dot d_j^\top Y_j\rangle_F+
\langle R_j\Lambda_\ell,\dot d_j-\dot S_jY_j\rangle_F\right] .
$$

若 $\mathcal A+t\dot{\mathcal A}$ 可逆，则 $Y(t)-Y(0)=t(\mathcal A+t\dot{\mathcal A})^{-1}\mathcal A\dot Y$。减 $t\dot Y$ 后余项恰为 $-t^2(\mathcal A+t\dot{\mathcal A})^{-1}\dot{\mathcal A}\dot Y$。因此两动作切向量可加，整步解一般不可加。贪心阶段先在 $z+\sum\dot z$ 上重算非线性指标，再对每个入围半径重解 R6，最终用 MAC 裁决。块路径仅用于求导，路径中间值未必对应实柱。

当主特征值或主奇异值单重且相关范数非零时，用单位主特征向量 $w$、奇异向量 $p_1,q_1$ 得

$$
\dot E=w^\top\dot G w/(2E),\quad \dot J=p_1^\top\dot C q_1,\qquad
\dot L=(E\dot E+J\dot J)/L .
$$

重根改在最大特征子空间取扰动的最大 Rayleigh 商，奇异值可对称嵌入 $\left(\begin{smallmatrix}0&C-C_*\\(C-C_*)^\top&0\end{smallmatrix}\right)$。零范数取原始线性映射在给定方向上的范数。搜索不依赖这些简根假设，使用七观测重建。切向预测若离开半正定锥，代码将根号内负值截为零，不能从截断获得物理可行性证明。

## 3　复合增材反转与共同补偿

### 3.1　方向、有限步和相消

对 $C$ 定义复数

$$
u=(C_{11}+C_{22}+\mathrm i(C_{21}-C_{12}))/2,\qquad
v=(C_{11}-C_{22}+\mathrm i(C_{21}+C_{12}))/2.
$$

实线性作用为 $z\mapsto uz+v\bar z$。令 $|z|=1$，调节 $2\arg z$ 使两项同向或反向，即得奇异值 $|u|+|v|,\ \big||u|-|v|\big|$。在 $\det C>0$ 下记 $b=|v|,\ k=\sqrt{\det C},\ \theta=\arg u,\ a=\sqrt{k^2+b^2}=|u|$，则

$$
J=|u-\rho_*e^{\mathrm i\theta_*}|+b
=\sqrt{(a-\rho_*\cos\Delta)^2+\rho_*^2\sin^2\Delta}+b,\quad \Delta=\theta-\theta_* .
$$

只要 $\det C>0,u\ne0$，$\dot k=k\,{\rm tr}(C^{-1}\dot C)/2,\ \dot\theta=\Im(\dot u/u)$。非共形功率的导数为 $2\Re(\bar v\dot v)$。幅值在零处单侧导数是 $|\dot v|$，非零处是 $\Re(\bar v\dot v)/b$。

对任意点记 $w=v(x)-v(H)$，在复数观测的弦上

$$
b(t)^2-b_H^2=2t\Re(\bar v_H w)+t^2|w|^2.
$$

若 $w\ne0$，非负 $t$ 的非退化区间是 $[0,\max(0,-2\Re(\bar v_H w)/|w|^2)]$。若 $w=0$ 则没有限制。故同一布局在纯增材有效、复合增材失效的充要判据是前者包含 1 而后者不包含 1。投影为负仍可在有限步反转。若容许 $b$ 到 $B\ge b_H$，上界变为
$(-c+\sqrt{c^2+|w|^2(B^2-b_H^2)})/|w|^2$，其中 $c=\Re(\bar v_H w)$。多个工况取交集。弦参数属于观测空间，不保证沿几何路径也有同一上界。单独限制 $b$ 会漏掉 $E,k,\theta$ 的补偿，故用于引导的量为

$$
D_b=\max_{i\in\mathcal G}
\left[\frac{2\Re(\bar v_i^H w_i)+|w_i|^2}{(L_i^H)^2}\right]_+ .
$$

$\mathcal G$ 是两网格的满高 plus5、两种 1640 复合增材、plus2_shell 共八点。用 $L^H$ 归一避免 $b_H\approx0$ 的奇性。代码中 $v$ 可直接由残差求出，因为三类目标的反线性分量皆为零。

对两格的切向变化 $w_1,w_2$，功率交叉项是 $2\Re(\bar w_1 w_2)$。它可以为负。若有限步实际两格响应多出 $r=v_{12}-v_1-v_2+v_0$，交叉项还须加 $2\Re(\overline{v_0+w_1+w_2}r)+|r|^2$。对外区同理，归一化矩阵 $R$ 的交叉项为 $\delta R_1^\top\delta R_2+\delta R_2^\top\delta R_1$，最后仍要取主特征值。不能用两个孤立动作的标量分数之和裁决组合。

### 3.2　共同增益平移的精确可行区间

聚流器取 $\theta_*=0$，功能偏差 $F=|k-\rho_*|$。给工况 $i$ 两个界 $\tau_i,\phi_i$。保持 $E_i,b_i,\theta_i$ 冻结，只给 $k_i$ 加同一实数 $\delta$。$L_i\le\tau_i$ 要求

$$
E_i\le\tau_i,\quad h_i=\sqrt{\tau_i^2-E_i^2}-b_i\ge|\rho_*\sin\theta_i|.
$$

若任一失败则空集。否则 $a_i=\sqrt{(k_i+\delta)^2+b_i^2}$ 必、且只须落在
$[\rho_*\cos\theta_i-r_i,\rho_*\cos\theta_i+r_i]\cap(b_i,\infty)$，
$r_i=\sqrt{h_i^2-\rho_*^2\sin^2\theta_i}$。这是对非负量移项平方的等价变换。用严格递增的 $a\mapsto\sqrt{a^2-b_i^2}$ 映回正增益，再交 $[\rho_*-\phi_i,\rho_*+\phi_i]$ 得 $I_i$，零端点始终开。于是

$$
\mathcal D_m=[0,\infty)\ \cap\ \bigcap_{i\in\mathcal G_m}(I_i-k_i).
$$

若零可行，最小上端点就是该网格的共同正向余量。若两网格强制同一平移还须取两者交集。若零不可行，区间空或与零分离，不应把此时的上端点称为可用余量。以 $\tau=L^H+\epsilon/U,\phi=F^H+\epsilon/U$ 分别算零与工程容限。[独立计算](bridge_comp.py)还加入留出 mix_plus 作为第五支，并直接将端点代回验证。

复杂聚流器按网格取已有 Joint 短柱增益为 $k_m^\dagger$，圆聚流取目标。令 $\delta_m=[k_m^\dagger-k_{m,short}]_+$，$T_i=L_i(k_i+\delta_m)/L_i^H$。若零可行、$\delta_m$ 超过共同上端，则即便完全维持当前各工况的增益差，也无法靠共同平移补齐短柱增益。必须改变相对增益响应，或同时调整外场、角度与非共形分量。搜索对 $T$ 与 $D_b$ 同时定价，另用真实功能与短柱约束筛选。$T$ 不含 $\phi$，不能单独证明可行。工艺变化不会自动产生冻结条件所需的自由度。

## 4　带有物理单位的非退化判据

总流量 $\mathcal Q=1.624\times10^{-6}/60$ m³/s，器件宽 0.04 m。取固定通量下的截面平均速度
$U_i=10^{12}\mathcal Q/[0.04(h_i^{\mu m}+g_i^{\mu m})]$ μm/s，此处 $h_i^{\mu m}$ 是**柱高**。总深度 1600 μm 时为 422.9167 μm/s。隐身器 $F=E$，聚流器如上，旋转器 $F$ 是目标角与极分解转角的最小绝对角差（度）。令 $\psi(F)=F$，仅旋转器改为 $2\sin(\pi F/360)$，由两个单位方向相差 $F$ 时的弦长得到。定义

$$
d^L_i=U_i(L_i-L_i^H),\quad d^F_i=U_i[\psi(F_i)-\psi(F_i^H)],\qquad
D_L=\max_i d^L_i,\quad D_F=\max_i d^F_i .
$$

取 $\epsilon=0.10$ μm/s，要求 $D_L,D_F\le\epsilon$。这与每一点两条不等式等价，跨工况改善不能抵销超标。它是**等效速度设计预算**。$L$ 汇合不同输入方向的两个范数，$E$ 还含背景归一化，故无法把它们直接解释为某个 PIV 像素的测速偏差。未取得仪器重复性或制造批次分布。详情见[容限推导](BRIDGE_TOL_ZH.md)。若要认证真实逐点限值，需有可信的配对误差界 $|d_i-\widehat d_i|\le e_i$，再以 $\widehat d_i+e_i\le\epsilon$ 验收。本轮未假定留出误差能给出其余工况的统一上界。

对有限最大值 $D=\max f_i$，若各分量单侧可导，则 $D'(x;\xi)=\max_{i:f_i=D}f_i'(x;\xi)$。证明是非活动项具有正间隔，充分小步内不可能领先，有限个 $o(t)$ 的最大值仍是 $o(t)$。故参照点全部并列时，正负方向要分别取最大值，不能对最大值作普通中心差分。旋转器乘 $\psi'=\pi\cos(\pi F/360)/180$，绝对值在零点取单侧导数。非光滑点检验见[正负扰动](bridge_probe.py)。

在固定池和其他门槛下，方案临界预算恰为 $\epsilon_*=\max(0,D_L,D_F)$。按临界值排序，最小可行分数随容限扩大为非增阶梯函数，最优布局的单个指标未必单调。只改变重判容限与重新生成候选是两个不同实验。

## 5　选型、成对布局与等预算协议

### 5.1　目标与不可放松的条件

对当前层的点集 $\mathcal I$，记 $\mathcal N$ 为两标称点，$\mathcal S$ 为两 short160 点，$\mathcal X$ 为两 plus5_short160 点。最大值、分母均用同一层、同一几何基准。记

$$
N=\max_\mathcal N L,\quad W=\max_\mathcal I L,\quad
S=\max_\mathcal S F/F^H,\quad X=\max_\mathcal X L/L^H,\quad
A=|\mathcal I|^{-1}\sum_\mathcal I L_i/L_i^H,\quad K=\max_\mathcal I F/\max_\mathcal I F^H .
$$

$S,X$ 先逐点相除再取最大。置 $u=N/N^H,w=W/W^H$，本组除数逐一检验为正。用原始前六工况继承 [Floor](floor_model.py) 的 full 规则。每个网格均检查标称 $L,F$、前五和前六工况的功能峰值、满高 plus5 的 $L$，旋转器另查标称 $b$。这些比值以上一代 Fab 对应值作分母，最大记为 $R_f$。再令 $n$ 为 Guard、Joint 两者双网格标称峰值中较小者，$f_m$ 是 Balance 的 local 短柱偏差。

$$
H_c=\max(H_{\rm parent},u,w,K,N/n,\max_m F_{m,short}/f_m,R_f),\qquad
G_c=\max\left(H_c,1+\frac{\max(D_L,D_F)-\epsilon}{10\,\mu{\rm m/s}}\right).
$$

首层 $H_{\rm parent}=0$，后续继承父层 $H_c$，从而不让新增大分母掩盖较小层级上的峰值超限。逐点限制在嵌套集自动保留。$G_c\le1+10^{-10}$ 才能入选，分母 10 仅用于把不同违约量排在一起。该数值容差相当于物理判据附加 $10^{-9}$ μm/s。

在可行池上最小化八元组 $(N,W,S,X,A,K,D_L,D_F)$，同时输出二维 $N,W$ 前沿。对同一池，所有分量不劣且至少一个严格较小构成支配。并列几何的不同标签可同时保留。定义

$$
P=\max(u,w,S,X,K)+0.30u+0.45w+0.50S+0.19X+0.24A+0.25K+0.012(D_L+D_F).
$$

数值中 $D_L,D_F$ 以 μm/s 代入，系数带倒速度单位。所有分量都有严格正权重，因此被支配点不可能最小化 $P$。同分按八元组字典序，最后按输入次序。该命题只保证给定有限可行池内的 Pareto 性。权重、阈值与邻域是本轮设计选择，未由实测数据拟合。

### 5.2　把工况代价前移

在[生成程序](bridge_search.py)的每一条路径上，用七观测的切向累计值重算
$P+9[H_c-1+\eta]_++8[G_c-1+\eta]_++B$。margin 路径 $\eta=0.001,B=0.7u$，其余 $\eta=0.00015$。对 bridge 与 zero，pair 路径取 $B=B_0$，risk 取 $0.28B_0$。令 $e=\max_{\mathcal I} E_i/L_i^H,\ c_\mathcal B=\max_{i\in\mathcal B} b_i/L_i^H$。训练集上

$$
B_0=\begin{cases}
1.55S+1.45\max_{\mathcal G}T+0.50\operatorname{mean}_{\mathcal G}T+1.4D_b,&\text{聚流},\\
1.20X+0.75 e+0.35c_{\mathcal G}+1.4D_b,&\text{隐身},\\
0.9S+0.45 e+0.50c_{\mathcal I}+0.75D_b,&\text{旋转}.
\end{cases}
$$

普通分支保留原有单格、同菜单 2×2 子块及四分之一转动轨道动作。圆旋转器在 margin 路径禁止半径 $[7,7+8/3)$ 格的第一尺寸减小。新的 pair 分支枚举两种跨区动作，先去重后排序。

1. 格号 $p=50r+c$ 的中心对称格为 $2499-p$。保留两端各自单动作排名前 3 的笛卡尔积及同菜单行可同时变更的组合。此类按中心反演定义，不另加最短距离。
2. 从单动作总排名前 48，以及各网格的标称、短柱、满高外移、外移短柱、满高复合增材、仅壳外移各自 $L,F$ 最低的 6 项取并集。枚举其中格心距离至少 10 个节距的两格动作。该条件允许不同径向带与非对跖组合。

动作必须同时通过几何检查，每条路径不重用格点。照[代码](bridge_search.py)每个半径选至累计变更格数，pair 和旋转器每次更新排序，其他每增加至少三格或到达目标半径时更新。首轮 risk、pair、margin 分别在 $(1,4,9),(2,4,8),(2,6)$ 格重解，反馈轮分别为 $(1,3,6),(2,4,6),(1,4)$。每中心加上中心本身为 9 个记录。

|实验组|生成容限，μm/s|方向代价与配对|首轮圆形隐身候选|
|---|---:|---|---|
|bridge|0.10|上述三分支|仅从 pair 路径提名|
|plain|0.10|改用普通动作，risk 无引导，pair 用 $0.70S+0.55X$|全部路径|
|zero|0|同 bridge|仅从 pair 路径提名|

plain 同时撤掉协同代价、专门的远距配对和首轮配额，是组合消融。zero 对照改变生成和提名容限。再用同一冻结池做无逐点限制、仅限制 $L$、零容限、七档双指标容限及移除反馈提名的决策消融。新策略不能靠事后从其他组借入候选获得优势。

### 5.3　冻结顺序、计数和不确定性

每组每器件的首轮在三起点合计 27 个记录中排除 Floor 和 Coop 直接池的既知几何，按可提名路径过滤并以几何指纹去重。按 $(\max(0,G_c-1-10^{-10}),P)$ 排序。预测无可行点时允许将最小违约点送验，最终验收不允许降低标准。用该 trial 的 MAC 偏差重新锚定，并在 9 个反馈记录中另提名一个未见的 refine。以三起点和这两个候选构成五点直接池。组内初选、扩展核验、最终选型均采用同一主容限，同时输出严格判决。union 是三组九标签的事后联合诊断，不参与等预算胜负比较。

* 每中心 10 个网格通道，先解一次获得偏差，再做中心含伴随计算和 8 个非中心 R6 重解。每组每器件 $4(1+9)10=400$ 次全局 R6 分解、800 原始列、$4\times18\times7\times2=1008$ 伴随列。分解、列、几何三种口径须分开。
* 两个新提名各有 $2(5+2)=14$ 个 MAC 解，合计 28 个，每解两载荷。另有 4 个 mix_plus 留出解。六器件三组共 $18(28+4)=576$ 个，另三起点各器件两网格共 36 个及两共享背景，合计 614 个。已存起点场复用单列。每组每器件还要重放 $2\times2\times44=176$ 个 R6 状态，微块库可共享。验证与机制分解均在选型预算外。
* 分别按同一菜单半径 2 的首个 pair 记录作独立扰动，步长 $2^{-10},\ldots,2^{-13}$。每个基准解加八个有符号求解，共 $18\times10\times9=1620$ 次额外 R6。光滑观测比较中心差分，最大值用对应方向的正步差分。另有机制实验的开销，见各专题。它们不增加任一组的候选、训练或反馈。
* [误差核验](guard_error.py)将 $\delta=\|\widehat C-C\|_2$ 与外场绝对误差 $e_E$ 合成 $|\widehat L-L|\le\sqrt{e_E^2+\delta^2}$，来自逆三角不等式和二维范数的 Lipschitz 性。增益用奇异值区间的乘积，旋角用复系数圆盘切线给界。这些是有真值时的误差分解。留出检验同时报告绝对偏差和对同工况 $H$ 作差后的偏差。多个顶隙共享场，标签可能重复，均不作独立样本的显著性推断。

### 5.4　不进入主排序的事后证伪

在复杂聚流器首批核验中，主组反馈提名在 18 工况通过，但预测的最大功能超差出现在 minus2_background。为检验这条结论，在已有提名冻结后，给每器件九标签及相应均匀参考各补两网格 MAC，固定壳区，只把核心和外区的柱壁内缩 2 μm。参考几何同样按区域处理。[独立实现](bridge_outside.py)逐根生成有符号距离，再合并跨格覆盖，核对区域掩码与几何摘要。[重判程序](bridge_scrutiny.py)同时更换候选和参照，在 expanded 后插入 audit19，再按同一规则重判 57 工况，记作 recheck。原始 18、57 工况和所有搜索记录保持不变。工况的选择已看过一个器件的结果，不能当作随机盲样本。

这组单列开销为每器件每组 4 次，另有 36 个共享起点解和 12 个分器件背景解，共 120 次。加主试验为 734 次新 MAC，其中组内等额为每器件每组 36 次，共享 86 次。事后对照只检验所选的空间偏移，不提供其他 38 个预测工况的误差保证。

## 6　连续顶隙差值的覆盖检查

另对标称、plus5 两个 1600 μm 面内场检查整段 $g\in[0,160]$ μm。令 $t=(g/160)^3,\alpha_0=10^{-3},H=qK,M=(I-\alpha_0 tH)^{-1}$。则
$P=(1-\alpha_0t)M,\ P'=\alpha_0(H-I)M^2,\ P''=2\alpha_0^2(H-I)HM^3$。在中心 $t$、半径 $r$ 的子区间，Taylor 余项按谱范数有界

$$
e_P\le \frac{r^2\alpha_0^2\|H-I\|\|H\|}{(1-\alpha_0\|H\|)^3}.
$$

核心矩阵及外场堆叠均形如 $B_0+B_1P$，余项乘 $\|B_1\|$ 即得相应界。记核心对为 $A,B$，外区对为 $U,V$，总变差界 $\delta_B=r\|B'\|+e_B$，其余类同。若 $\sigma_{\min}(B)>\delta_B$，由 $C=AB^{-1}$ 和 $(\widetilde C-C)\widetilde B=\Delta A-C\Delta B$ 得

$$
\delta_C=\frac{r\|A'-CB'\|+e_A+\|C\|e_B}{\sigma_{\min}(B)-\delta_B}.
$$

对每个驱动用商的三角不等式，再对上下两侧取上确界，有
$\delta_E=(r\|U'-V'\|+e_U+e_V+E\delta_V)/(\sigma_{\min}(V)-\delta_V)$。
于是 $\delta_L=\sqrt{\delta_C^2+\delta_E^2}$。功能误差对隐身取 $\delta_E$，聚流按 $C$ 两奇异值各加减 $\delta_C$ 后计算几何均值差的最大绝对值。旋转器有 $|\Delta u|\le\delta_C,\ |u|=(\sigma_1+\sigma_2)/2$，故用 $\arcsin(\delta_C/|u|)$ 弧度上界直接约束弦长差。程序检查各分母、行列式和取向条件。

[区间覆盖](bridge_gap.py)从 32 段开始。每段差值的上界是中心等效速度差加候选、参照两侧变差界之和乘速度。若上界严格低于 $\epsilon-10^{-9}$ μm/s，关闭此段。若采样超过 $\epsilon+10^{-9}$ 给出反例，否则二分直至闭合，达到上限即报错。通过时报告所有已关闭子段上界的最大值，失败时只报告样本反例。独立保存[各候选顶隙峰值](data/bridge_continuous.csv)与[聚流增益单调性检查](data/bridge_monotone.csv)。这些计算在给定 MAC 场和有限深度闭合内进行，差值覆盖用双精度，未做浮点有向舍入，它不认证其他工艺或三维黏性解。该额外检验不反向修改离散选型。

## 7　复算

在仓库根目录使用与[上一阶段](COOP_METHOD_ZH.md)一致的环境。冷启动全量运行需要历史原始场和单元库。Git 中保留汇总、筛选、响应、布局与指纹，未包含 output 下的整机缓存。缺少时先依次按前几轮流程恢复，在 output 同级准备 Coop1 及其各组、附加通道等，详见[流程入口](bridge_pipeline.py)。下例 full run 要使用空的新根目录，并重建 verification/data 的本轮结果。流水线以独立解释器隔离 V6 模块，实际并行运行按器件就绪顺序启动，不跨组借用新求解。

~~~powershell
python -B -m verification.bridge_pipeline output/BridgeNew --workers 4 --mac-workers 3 --dry-run
python -B -m verification.bridge_pipeline output/BridgeNew --workers 4 --mac-workers 3
~~~

离线重判、绘图和单测可直接使用已提交的数据，无需重解整机。重建证据文件会读取当前版本的脚本和数据，审计已有交付时先运行单测再重建。

~~~powershell
python -B -m unittest discover -s verification -t . -p 'test_bridge_*.py' -v
python -B -m verification.bridge_comp
python -B -m verification.bridge_gap
python -B -m verification.bridge_analysis
python -B -m verification.bridge_scrutiny
python -B -m verification.plot_bridge
~~~
