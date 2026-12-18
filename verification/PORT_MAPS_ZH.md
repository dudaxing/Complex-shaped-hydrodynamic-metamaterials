# 双界面一阶匹配的变换族

[实现](port_maps.py)将六款器件的壳层逆映射接到外部恒等映射与内部相似变换。约束组要求两个接口上的位置和一阶导数连续，无约束组只固定位置。两组使用同一组基函数、增益与角度范围，约束组通过固定部分系数得到。此处的“一阶”指**坐标映射的一阶导数**，由此可得目标渗透率连续。渗透率的法向导数、实际柱阵的界面过渡和最终散射均需另行检验。

## 1. 逆映射与张量

物理坐标写为 $(r,\theta)$，虚拟坐标为 $(\rho,\phi)$。令

$$
D=\log(R_2/R_1),\quad s=\log(r/R_1)/D,\quad
w_i=R_i'/R_i,\quad \gamma=(1-s)w_1+sw_2.
$$

于是 $ds=(d\log r-\gamma\,d\theta)/D$。令 $J=\partial(\log\rho,\phi)/\partial(\log r,\theta)$。对应的笛卡尔导数为 $F=(\rho/r)R_\phi J R_\theta^\mathsf{T}$，其中 $R_\theta$ 表示平面旋转矩阵。归一渗透率为

$$
K=\det(F)F^{-1}F^{-\mathsf T}
=R_\theta \big[\det(J)J^{-1}J^{-\mathsf T}\big] R_\theta^\mathsf{T}.
$$

当 $\det J>0$ 时，$K$ 对称正定且 $\det K=1$。当 $J=I$ 时，$K=I$。核心的逆映射为 $\eta R_{-\omega}$，外部取恒等。两侧的目标 $K$ 都是单位阵。检查壳层极限必须从壳内计算。直接向分段求值器传入边界点会命中背景分支，无法测量跳变。

### 共用剖面的五款器件

令 $z=2s-1$、$t=s(1-s)$，定义

$$
P=1+Az+B(1-6t)+Ctz+d\left[\frac98(1-z^8)-6t\right],
\qquad u(s)=1-\int_0^s P(v)\,dv.
$$

新增模式的积分为零，且两端为零。$d=0$ 恢复 V6，始终有 $u(0)=1,\ u(1)=0$。圆形隐身与集中器取 $\omega=0$。三款复杂器件保留角度预补偿。以 $\alpha=\log\eta$ 表示径向补偿，

$$
\log\rho=\log r+\alpha u,\qquad \phi=\theta-\omega u,\qquad
J=I+\frac{P}{D}
\begin{pmatrix}-\alpha &\alpha\gamma\\ \omega&-\omega\gamma\end{pmatrix},
\quad \det J=1-\frac{P}{D}(\alpha+\omega\gamma).
$$

除恒等映射这一退化情形外，$J=I$ 要求 $P(0)=1-A+B=0$ 和 $P(1)=1+A+B=0$，即 **$A=0,\ B=-1$**。该结论对变半径内外轮廓同样成立。

为何增加 $d$？双边匹配时，原剖面在 $s=1/2$ 恒为 $1.5$，改变 $C$ 也无法降低中点。对 $\omega=0$、$\eta>1$，要求 $\det J>0.08$ 必须有 $\eta<\exp(0.92\min D/1.5)$。在 16,384 个角度上估算，圆形集中器对应约 1.596，复杂集中器约 1.653，后者容不下原初值 1.78。取 $d=1,C=0$ 后，匹配剖面变成 $\tfrac98(1-z^8)$，峰值降至 1.125，保留相同端值与总积分。这里的峰值限制来自原双边匹配多项式，对一般映射并不成立。

### 圆形旋转器

使用两个剖面 $P_r=P(0,B_r,0,d_r)$、$Q=P(A,B,C,d_\theta)$，括号表示系数。分别记积分余量为 $u_r,u_\theta$。保留原四重角向模式并加入一个两端平坦的模式，

$$
\log\rho=\log r+\alpha u_r,\quad
\phi=\theta-\omega u_\theta+h(s)\sin4\theta,\quad
h=\beta t+4\beta_s t^2,
$$

$$
J=\begin{pmatrix}
1-\alpha P_r/D &0\\
(\omega Q+h'\sin4\theta)/D & 1+4h\cos4\theta
\end{pmatrix}.
$$

两端均有 $h=0$，但 $h'(0)=\beta,\ h'(1)=-\beta$。对所有方位施加一阶匹配，因此取 **$A=0,\ B=-1,\ B_r=-1,\ \beta=0$**。即使 $\eta=1$ 时 $B_r$ 失去作用，也采用同一约束。保留 $\beta_s$ 后，中心位置的角向调节能力仍在，界面导数不受影响。

匹配时壳层 $F$ 在内外两端分别等于 $\eta R_{-\omega}$ 和 $I$。若整个壳层 $\det J>0$，拼接后的全平面映射为处处局部可逆的 $C^1$ 映射，且在有界区域以外为恒等，因而是固有映射。全局逆函数定理给出全局可逆性。该论证针对连续坐标变换。

## 2. 可复现的参数与筛选

| 器件 | 完整参数顺序 | 约束组自由下标，从 0 起 |
|---|---|---|
| 圆形隐身、集中 | $A,B,C,\eta,d$ | 2, 3, 4 |
| 三款复杂器件 | $A,B,C,\eta,\omega,d$ | 2, 3, 4, 5 |
| 圆形旋转 | $A,B,C,\omega,\eta,B_r,\beta,d_\theta,d_r,\beta_s$ | 2, 3, 4, 7, 8, 9 |

`initial(cap,dev,seed)` 给出未约束的完整向量，`project(dev,x)` 只覆盖上面列出的固定量。共三组确定性初值，双方在所有自由坐标上的初值严格一致。第 0 组保留复杂旋转器的 $d=0$ 和圆形旋转器的 $\beta_s=-0.41$，第 1 组两种集中器改用较低的增益及 $d=0$。完整向量见[核验记录](data/port_maps_results.json)。$A,B,C,\eta,\omega,B_r,\beta$ 的坐标范围沿用 [V6](https://github.com/dudaxing/Complex-shaped-hydrodynamic-metamaterials/tree/38a13bf75838086cfc32d3edddf1dfb49212e1e2)。新增剖面系数均在 $[-1,1.5]$，$\beta_s$ 与 $\beta$ 均在 $[-0.58,0.45]$。

两组均要求 $|\beta|+|\beta_s|<0.92$（圆形旋转器）和 $\det J>0.08$。`kfunc` 先作采样检查，再检查实际单元位置。采样不排除格点之间的折叠。`certificate` 另给连续下界，最终候选应以此核验。统一的行列式门槛与 V6 圆形旋转器原先分别检查两个对角项略有区别。嵌套性指变换表达式一致，筛选后的可行域可能不同。匹配组的独立变量少于无约束组，等次数的离散搜索也不能保证同样的全局寻优精度。

### 连续行列式下界

令 $f=\det J$，$M_{ss},M_{\theta\theta}$ 分别为两个纯二阶偏导绝对值的上界。在半径和周期角度分别划分 $n_s,n_\theta$ 个区间，先后作一次线性插值。由于线性插值对无穷范数不扩张，

$$
\min f \ \ge\ \min f_{\rm grid}
-\frac{M_{ss}}{8n_s^2}
-\frac{M_{\theta\theta}}8\left(\frac{2\pi}{n_\theta}\right)^2.
$$

以下各界按实数算术推导，程序用双精度计算，未做区间舍入。用 $p,p_1,p_2$ 表示 $P,P',P''$ 的绝对值上界，直接由 $|z|\le1,\ 0\le t\le1/4$ 得

$$
p=1+|A|+|B|+|C|/4+1.5|d|,\quad
p_1=2|A|+6|B|+|C|+24|d|,\quad
p_2=12|B|+6|C|+240|d|.
$$

对三款复杂器件，[轮廓谐波](../reproduction/geometry.py)给出 $|R_i^{(j)}|/R_i$ 的界，$j=1,2,3$ 依次为内侧 $(10,24,64)/12$ 和外侧 $(13,55,259)/11$。记这三列为 $v_i,u_i,q_i$，则 $|w_i'|\le v_{1i}=u_i+v_i^2$、$|w_i''|\le v_{2i}=q_i+3u_iv_i+2v_i^3$。取 $D_1=\sum_i v_i,\ D_2=\sum_i v_{1i}$，由同一插值界得 $D_0=\min D_{\rm grid}-D_2(2\pi/n_\theta)^2/8$。设 $N=|\alpha|+|\omega|\max v_i$，$N_j=|\omega|\max v_{ji}$。当 $D_0>0$ 时可取

$$
M_{ss}=(p_2N+2p_1|\omega|D_1)/D_0,\quad
M_{\theta\theta}=p\left[\frac{N_2}{D_0}+
\frac{2N_1D_1+ND_2}{D_0^2}+\frac{2ND_1^2}{D_0^3}\right].
$$

圆形器件的角向最小值可直接取得。纯径向型用 $M_{ss}=p_2|\alpha|/D$。旋转型只需比较 $\cos4\theta=\pm1$，按 $P_r$ 计算 $p,p_1,p_2$，令 $a=|\alpha|/D,\ b=|\beta|,\ c=|\beta_s|$，由乘积法则取

$$
M_{ss}=ap_2(1+b+c)+8ap_1(b+2c)+4(1+ap)(2b+8c).
$$

## 3. 独立验证

下表给出每组初值在 $n_s=256,n_\theta=1024$ 下的连续 $\det J$ 下界，斜线前为无约束，后为双边匹配。36 个初值均高于 0.08。

| 器件 | 第 0 组 | 第 1 组 | 第 2 组 |
|---|---:|---:|---:|
| circ_cloak | 1.658643 / 0.999812 | 1.658794 / 0.999962 | 1.658191 / 0.999359 |
| circ_conc | 0.299377 / 0.289545 | 0.388186 / 0.201975 | 0.254140 / 0.333880 |
| circ_rot | 0.220743 / 0.176902 | 0.223228 / 0.268699 | 0.306958 / 0.300633 |
| comp_cloak | 0.998299 / 0.998271 | 0.998730 / 0.998702 | 0.997006 / 0.996978 |
| comp_conc | 0.189481 / 0.181063 | 0.273116 / 0.127721 | 0.165539 / 0.207418 |
| comp_rot | 0.574303 / 0.484629 | 0.526106 / 0.523028 | 0.433638 / 0.531117 |

[验证脚本](check_port_maps.py)用积分写出逆映射，独立作笛卡尔中心差分，步长 $2\times10^{-6}$ mm。每组在 256 个壳内点对照张量，最大相对 Frobenius 误差为 $1.78\times10^{-9}$。每条界面取 256 个角度，用壳层公式的光滑延拓检验壳侧导数。18 个匹配初值相对目标导数的最大绝对 Frobenius 偏差为 $1.98\times10^{-9}$，解析壳侧张量跳变均为零。六款器件关闭新增模式并代入 V6 原初值，在 $50^2$ 个单元中心与原实现的最大分量差为 $2.49\times10^{-14}$。

从仓库根目录运行。第一条需要本地有上述 V6 Git 对象，仅在临时目录中展开代码。

```powershell
python -B -m verification.check_port_maps
python -B -m unittest verification.test_port_maps
```
