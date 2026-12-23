# 从制造偏差到整机水力响应

[双网格与直接验证结果](TOLERANCE_ZH.md) · [单胞三维变分校验](TOL_DEPTH_ZH.md) · [响应导数实验](TOL_DERIVATIVE_ZH.md) · [几何与网格相位](TOL_PHASE_ZH.md)

## 1. 物理问题与可识别性

考虑牛顿流体、定常低惯性、小压差、无滑移。名义节距 $a=800$ μm，面内长度和宽度均为 $50a$。以 $a$ 无量纲化空间，压力梯度标度为 $G$，速度标度为 $Ga^2/\mu$，单位横向长度的深度积分通量标度为 $Ga^3/\mu$。记 $h$ 为柱高，$g$ 为均匀非负顶隙，$D=h+g$ 为板间距。下文无量纲名义 $h=D=2$。柱脚位置和取向锁定，固体的水平投影记作 $B$，方形阵列为 $A$，开孔区为 $F=A\setminus B$。

$$
\Omega=(A\times(0,D))\setminus(\overline B\times[0,h]).
$$

以体力 $e$ 代表仿射压力的负梯度。侧面延续论文的四边开放加载，扣去仿射压力后的扰动满足对应自然边界。上下板及微柱表面无滑移。在容许的无散速度空间上以

$$
\mathcal{J}(v)= \frac1{2|A|}\int_\Omega |\nabla v|^2
-\frac1{|A|}\int_\Omega e\cdot v_{\parallel}
$$

定义弱问题。它对应向量拉普拉斯形式的黏性弱式和该形式的自然边界。刚体模态由板面约束排除。对容许试验函数取一阶变分得到动量平衡，压力为无散约束的乘子。对两列独立驱动互换试验函数，得到整机导通矩阵的互易性，令试验等于解得到功率非负。此处没有使用封闭上下游侧壁的两端口边界。

注意装配约束。固定板间距时，短柱产生 $g=D-h$，长柱若 $h>D$ 则发生干涉，应先分析封盖变形或拒收。本模型禁止负顶隙。改变柱高且封盖随动时 $g=0$。在柱高不动时抬升封盖则同时改变 $D$ 与 $g$。这三种实验不可以当作独立误差项直接相加。

## 2. 平面几何映射

每个格点的无量纲固体 $B_i$ 来自锁定形状参数，以 [ProcessWall](tol_geometry.py) 中 2880 个请求采样点的冻结轮廓为输入，直边保留顶点。对局部线收缩率 $s$、有符号外移 $b$ 及圆化半径 $r$，设 $B_t^\circ$ 表示半径为 $t$ 的闭圆盘。先关于各格中心缩放，再作平行偏移，最后对凸角和窄突起作开运算。

$$
P_b(U)=
\begin{cases}
U\oplus B_b^\circ & b\ge0,\\
U\ominus B_{-b}^\circ & b<0,
\end{cases}
\qquad
\widetilde B_i =
\left[P_b((1-s)B_i)\ominus B_r^\circ\right]\oplus B_r^\circ .
$$

上式 $b,r$ 需先由 μm 除以 800。局部尺度误差保持节距，$s<0$ 表示膨胀。开运算并不填充凹角。偏移采用每象限 48 段的圆弧近似，须保持单连通、非空、无孔及格内放置。所有几何工况用自己的轮廓计算距离与面积。源轮廓与实物之间的偏差尚未经标定。

设相邻闭集最短距离为 $d_{ij}$，若两者向外的 Hausdorff 偏移受 $e_i,e_j$ 限制，由三角不等式可得 $\widetilde d_{ij}\ge d_{ij}-e_i-e_j$。仅等幅向外膨胀且未接触时，沿原最短连线达到等号。矩形和胶囊较小跨度在向内等幅偏移 $e$ 下缩短 $2e$，若希望仍有 80 μm，则名义较小跨度至少为 $80+2e$。这个简单的宽度公式不能替代复杂形状重新截面检查。实际厚度与净距仍按原定义、扣除 0.05 μm 数值容差判断。三维偏差和偏移后的几何合规是不同问题。

## 3. 顶隙与平面阻力的耦合

### 3.1 从试探函数到二通道方程

将面内速度写为

$$
v_{\parallel}(x,z)=\phi_D(z)U(x)+\psi_g(z)W,\qquad v_z=0,
$$

$$
\phi_D(z)=6z(D-z)/D^2,\qquad
\psi_g(z)=\mathbf1_{z>h}\,6(z-h)(D-z)/g^2.
$$

$U$ 为在 $F$ 内无散、在柱壁上为零的平面向量场，零延拓到柱投影。$W$ 为全域常向量。$g=0$ 时删去第二项。两项在真实固壁均满足无滑移，跨越 $z=h$ 的速度连续。限制 $W$ 为空间常量忽略沿盖板的局部压力再分配与竖向交换。记 $\langle\cdot\rangle=|A|^{-1}\int_A(\cdot)\,dx$，使用整个面内面积归一。直接积分给出

$$
\int\phi_D=D,\quad \int\phi_D^2=\frac65D,\quad
\int|\phi_D'|^2=\frac{12}D,\quad
\int\psi_g=g,\quad\int|\psi_g'|^2=\frac{12}g.
$$

在 $(h,D)$ 分部积分，因 $\psi_g$ 两端为零，有

$$
\int \phi_D'\psi_g'=-\int_h^D\phi_D''\psi_g=12g/D^2.
$$

这项耦合使两个通道不能简单相加。记 $\lambda=12/D^2$，引入横向黏性系数 $\kappa$。约化能量为

$$
\mathcal J_r =
\frac{D}2\big(\kappa\langle|\nabla U|^2\rangle+
\lambda\langle|U|^2\rangle\big)
+\frac{6}g|W|^2+\lambda g W\cdot\langle U\rangle
-e\cdot(D\langle U\rangle+gW).
$$

严格代入试探函数得到 $\kappa=6/5$。本研究主比较沿用仓库 Track A 取 $\kappa=1$，并将 $6/5$ 作为单独模型对照。前者不能宣称具有完整连续三维 Ritz 下界。对 $U,W$ 分别取变分并除以 $D,g$，得到

$$
-\kappa\Delta U +\lambda U+\nabla p=e-\lambda(g/D)W,\quad
\nabla\cdot U=0,\qquad
(12/g^2)W+\lambda\langle U\rangle=e.
$$

对 $W$ 消元，二次型中与 $U$ 有关的部分为 $D[\kappa\langle|\nabla U|^2\rangle+\lambda\langle|U|^2\rangle-\alpha\lambda|\langle U\rangle|^2]$，其中 $\alpha=(g/D)^3<1$。由 Jensen 不等式，该形式对速度强制，线性解唯一。

### 3.2 解析消元与局部响应

设 $U_0(x)$ 为只保留左侧第一方程、用两个单位驱动算出的 $2\times2$ 场，$K=\langle U_0\rangle$。驱动 $e$ 下 $U=U_0 b$，其中 $b=e-\lambda(g/D)W$。用 $W=g^2(e-\lambda Kb)/12$ 代入有

$$
(I-\alpha\lambda K)b=(1-\alpha)e.
$$

记 $P=(1-\alpha)(I-\alpha\lambda K)^{-1}$。需要保留逐单元观测和整机平均的区别。对于两列加载，单位面积的深度积分响应和整体导通分别为

$$
Q(x)=D U_0(x)P+\frac{g^3}{12}(I-\lambda KP),\qquad
T=\langle Q\rangle=D(1-\alpha)^2 K(I-\alpha\lambda K)^{-1}+\frac{g^3}{12}I .
$$

第二式使用 $\langle U_0\rangle=K$，不得将其中所有 $K$ 替成局部场。用能量等式、Cauchy 不等式可得 $0\preceq \lambda K\preceq I$，从而逆矩阵最小特征值的分母至少为 $1-\alpha$。在 $K$ 的各特征方向，令 $x=\lambda k$。则

$$
\frac{12t}{D^3} =
\alpha+\frac{(1-\alpha)^2x}{1-\alpha x}
=x+\frac{\alpha(1-x)^2}{1-\alpha x}.
$$

无柱极限 $x=1$ 时恢复 $D^3/12$。不通极限 $x=0$ 时只剩 $g^3/12$。$g=0$ 时回到 $DK$。固定 $D$ 时对 $\alpha$ 的导数为 $(1-x)^2/(1-\alpha x)^2\ge0$，小顶隙增量以三次项起始。这个单调性适用于本模型的整体通量，并未断言 $E,J,L$ 单调。

固定柱高时 $D=h+g$。记 $S(D)=DK(D)$，则 $T=S(h)+gS'(h)+O(g^2)$。在固定平面几何上，变分算子的逆求导给出

$$
\frac{d K}{dD}=\frac{24}{D^3}\langle U_0^\top U_0\rangle,\qquad
S'(D)=K+\frac{24}{D^2}\langle U_0^\top U_0\rangle.
$$

此处 $U_0$ 为连续平面解，离散时应用双网格面积矩阵而非单元均值平方。柱高与封盖一起变化的贡献是一阶。用独立上下层 $hK(h)+g^3I/12$ 近似会忽略开孔区跨层运动。见[背景单胞的三维校验](TOL_DEPTH_ZH.md)，其中额外引入非常量顶层模式和连续界面迹，给出与本节不同的检验空间。

## 4. 离散、凝聚与微分

在 $M$ 点每节距的 MAC 网格上，定义速度双网格面积矩阵 $M_u$，每个内点权重 $M^{-2}$，外法向边界为一半。压力行权重为零。每个格块的鞍点算子与两列右端为

$$
A=\begin{pmatrix}A_{\rm cut}+(\lambda/\kappa) M_u & B^\top\\ B&0\end{pmatrix},
\qquad X=A^{-1}F_{\rm load}.
$$

计算的速度再除以 $\kappa$。外边界使用仿射压力对应的双体力。壳内并没有使用独立周期单胞拼接。去除不与开放外域相通的封闭流腔。压力自由度经参考点分解保留每格常压作为净通量乘子，切向弹簧在界面两侧配对。令 $y$ 含共享边迹、角点和这些压力乘子，$x_i$ 表示格内自由量。块消元得到

$$
x_i=A_i^{-1}(f_i-B_i y_i),\quad
S_i=C_i-B_i^\top A_i^{-1}B_i,\quad
d_i=l_i-B_i^\top A_i^{-1}f_i,
$$

$$
\left(\sum_i R_i^\top S_iR_i\right)y=\sum_i R_i^\top d_i,\qquad
U_{0,i}=(f_i^\top A_i^{-1}f_i+d_i^\top R_i y)/\kappa.
$$

其中 $R_i$ 取本格共享量。R6 保留原[界面基](port_operator.py)的六个法向余弦模态、五个切向正弦模态和角点补偿。凝聚对所选迹空间精确，截断迹空间仍可产生响应误差。独立整机 MAC 使用同一网格和压力载荷并直接解全域方程。小线性残差不等于小离散误差。

固定活动集、最短边界点和截断分支时，$X'=A^{-1}(F_{\rm load}'-A'X)$。若加载与 $\kappa$ 不变，整体平均的离散导数为 $-X^\top A'X/(\kappa |A|)$。改变 $\kappa$ 时，除 $A'$ 内的阻力变化还要加上 $-\kappa'K/\kappa$。切割链路中 $\alpha_c=d_0/(d_0-d_1)$，有

$$
\alpha_c'=\frac{d_0 d_1'-d_1d_0'}{(d_0-d_1)^2},\qquad
(w/\alpha_c)'=-w\alpha_c'/\alpha_c^2 .
$$

当 $\alpha_c$ 在固定分支内被夹到 0.05 或 1 时对应导数为零。不可微处须重新装配。[局部导数数值实验](TOL_DERIVATIVE_ZH.md) 给出全体和相邻单柱微扰的验证。线性化不用于替代本次有限偏差下的整机求解。

对一般参数 $\tau$，令 $R=I-\alpha\lambda K$。由 $RP=(1-\alpha)I$，

$$
P'=R^{-1}\left[-\alpha'I+((\alpha'\lambda+\alpha\lambda')K+\alpha\lambda K')P\right].
$$

结合 $Q(x)$ 的乘法求导即可传递到局部和整体观测。$\lambda'=-24D'/D^3$，$\alpha'=3g^2g'/D^3-3g^3D'/D^4$，在 $g=0$ 也有定义。

## 5. 可观测量与工程单位

将外场掩码上的速度分量按行堆叠为 $Z$，同工况同偏差的均匀背景为 $Z_b$。按原仓库掩码排除外边框，核心平均记 $\overline Q_c$。对任意驱动单位向量，Rayleigh 商给出

$$
E^2=\sup_{e\ne0}\frac{\|(Z-Z_b)e\|^2}{\|Z_b e\|^2}
=\lambda_{\max}((Z-Z_b)^\top(Z-Z_b),Z_b^\top Z_b),
$$

$$
C=\overline Q_c\overline Q_{b,c}^{-1},\quad
J=\|C-C_*\|_2,\qquad L=\sqrt{E^2+J^2}.
$$

目标依次为圆形及复杂隐身器 $e^{-1}I$、圆形聚流器 $1.5I$、复杂聚流器 $e^{1/2}I$、圆形和复杂旋转器 $R(60^\circ)$ 与 $R(22.5^\circ)$。两个范数各取最坏加载，其方向可以不同。对 $\det C>0$，正交极因子的转角由 $\operatorname{atan2}(C_{21}-C_{12},C_{11}+C_{22})$ 得出，因为它最大化 $\mathrm{tr}(R^\top C)$。同时保存极分解旋角、$\sqrt{\det C}$ 及相对名义未扰动背景的 `E_fixed,J_fixed,L_fixed`。同工况背景反映功能对比，固定背景还包含整体输运漂移。对异质偏移给背景施加与该器件相同的空间偏差图，壳区偏差仍按器件壳区坐标施加。

可微处核心导数 $C'=(\overline Q_c'-C\overline Q_{b,c}')\overline Q_{b,c}^{-1}$。令 $G=(Z-Z_b)^\top(Z-Z_b)$，$H=Z_b^\top Z_b$。若最大广义特征值简单、特征向量以 $e^\top He=1$ 归一且 $E>0$，有 $E'=e^\top(G'-E^2H')e/(2E)$。$J$ 为正且最大奇异值简单时，$J'=u^\top C'v$，其中 $u,v$ 是对应奇异向量。$L>0$ 时 $L'=(EE'+JJ')/L$。重根处不能任选一个方向作为双侧导数。

沿 $+X$ 施加压力降，方形样件 $W/L_x=1$，与驱动力功率共轭的等效流量为 $Q_x^{\rm phys}=a^3 T_{xx}\Delta p/\mu$。取原实验说明中的 $\mu=3.72$ mPa·s，$Q_x^{\rm phys}=1.624$ mL/min，则

$$
\Delta p=\frac{\mu Q_x^{\rm phys}}{a^3T_{xx}},\qquad
\frac{(\Delta p)'}{\Delta p}=-\frac{T_{xx}'}{T_{xx}}-3\frac{a'}a
$$

后式固定流量与黏度。该压差适用于四边仿射加载的等效阻力，不是进出管、压头、侧壁和密封在内的实验总压降。若包括节距、板间距和样件边长的全部尺寸都乘 $\sigma$，无量纲解不变，功能指标不变，压降严格按 $\sigma^{-3}$ 变化。若仅柱截面相对节距收缩，须重新求解。

## 6. 降阶偏差校正及稳健选型

对每个网格、每套器件和每个对应的均匀基准，记全域直接求解、R6 得到的**柱脚流道单元均值场**为 $U_M(\xi),U_R(\xi)$。$\xi$ 包含平面几何和 $D$。定义标称点 $0$ 和残差 $r=U_M-U_R$。仅以标称直接解为基准，

$$
\widehat U(\xi)=U_M(0)+U_R(\xi)-U_R(0),\qquad
\widehat U(\xi)-U_M(\xi)=r(0)-r(\xi).
$$

若沿参数路径 $r$ 绝对连续，则右侧范数至多为 $\int_0^1\Vert Dr(t\xi)\xi\Vert\,dt$。若网格活动集跳变，还须加上沿途各跳跃范数。校正只能抵消共同部分。我们在乘深度及顶隙消元**之前**校正器件和同工艺背景，分别检查平均互易性、正定性和顶隙消元的谱条件。校正后的单元均值未必对应新流域中满足壁面条件的速度场，没有 Galerkin 投影界。只对同一 $\kappa=1$ 的 53 个场景使用此式。独立验证见[逐例对照](data/tol_transfer40.csv)。

对器件 $d$、候选 $v$、工况 $s$ 和网格 $m$，记 $L_{vms}$ 为观测损失。给定有限场景集 $\mathcal S$，

$$
W_v=\max_{m\in\{30,40\},s\in\mathcal S} L_{vms},
\quad
R_v=\max_{m,s}\left(L_{vms}-\min_w L_{wms}\right).
$$

二者分别衡量绝对最坏功能损失与同条件下相对最佳候选的最大差距。几何合格须另外取各条件的交集，任何不合格项都不能通过低 $W_v$ 抵销。若已知每项损失误差 $\epsilon_{vms}$，由逐项单调性立即有
$$
\max_{m,s}(\widehat L_{vms}-\epsilon_{vms})\le W_v
\le\max_{m,s}(\widehat L_{vms}+\epsilon_{vms}).
$$
仅当某候选上界小于其他所有下界时，才由这些界保证排序。两个留出偏移点的误差不能直接充当其他场景的 $\epsilon$。对压差，若 $|\widehat T_{xx}-T_{xx}|\le\eta<T_{xx}$，则相对误差不超过 $\eta/(T_{xx}-\eta)$，由倒数作差得到。这里也未假设验证点以外已有该 $\eta$。

在相同槽深、同一开放边界和均匀壁移下，向外膨胀缩小真实流体域。小域零迹速度零延拓到大域仍容许。按变分极值，任意给定压力梯度下的整体导通二次型只可能下降。这个次序对连续问题成立，离散截断和标称校正需另验。功能损失含同工况背景、核心目标和局部观测，不能由此推出单调性。
