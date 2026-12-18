# 布局改变时，网格误差如何随之改变

[整机实验与复现](TANGENT_MFDCO_ZH.md) · [退化原因](TANGENT_DIAGNOSIS_ZH.md) · [局部推导与算例](TANGENT_SCHUR_ZH.md) · [全阵列导数检验](TANGENT_GLOBAL_ZH.md) · [历史场交叉检验](TANGENT_TRANSFER_ZH.md)

## 1　问题、空间和两类误差

设 $i$ 表示一张可制造的 50×50 单胞版图，$a$ 表示锚点。令 $m\in G=\{20,25,30\}$ 为每节距的压力格数。每一档的单位载荷、背景、壁面与观测沿用[统一壁面约定](LIMIT_THEORY_ZH.md)。分别记全阶 MAC 响应为 $H_m(i)$，六阶响应为 $Z_m(i)$，低成本 Darcy 响应为 $D(i)$。它们都返回同一个双载荷观测空间中的矩阵。对速度阵列取外区堆叠 $U_o$、核心均值 $U_c$，上标 b 表示本算子同档背景，

$$
 W=(U_o-U_o^b)[(U_o^b)^T U_o^b]^{-1/2},\qquad
 V=U_c(U_c^b)^{-1},\quad Y=[W;V].
$$

需 $U_o^b$ 满列秩且 $U_c^b$ 可逆。令 $\|Y\|_B=(\|W\|_2^2+\|V\|_2^2)^{1/2}$，下标 2 表示矩阵谱范数。目标 $T$ 固定，损失 $L(Y)=\|Y-[0;T]\|_B$。由两次三角不等式，

$$
 |L(Y+E)-L(Y)|\le\|E\|_B\le\|E\|_F.
$$

先用差分算子 $\delta_i Y_m=Y_m(i)-Y_m(a)$ 和 $\Delta_mY(i)=Y_m(i)-Y_{20}(i)$ 分离布局与网格效应。它们作用于不同下标而交换。定义

$$
 X_m(i)=\Delta_m\delta_i H,\quad Q_m(i)=\Delta_m\delta_i Z,\qquad
 H_m(i)=H_{20}(a)+\delta_i H_{20}+\Delta_m H(a)+X_m(i).
$$

共享网格漂移会删去 $X$。只校正 M20 锚点的完整六阶预测 $H_{20}(a)+Z_m(i)-Z_{20}(a)$ 的误差恰为

$$
 \underbrace{\delta_i(Z_{20}-H_{20})}_{\text{粗档布局误差}}+
 \underbrace{\Delta_m(Z-H)(a)}_{\text{共用锚点漂移误差}}+
 \underbrace{Q_m(i)-X_m(i)}_{\text{混合项误差}}.
$$

若只补算部分六阶场，还要加上 $\widehat Q-Q$。第二次 M20 观测只能消去该挑战者的第一项。即使第二项在各行完全相同，经过谱范数后也通常不会相消。例如标量的两行 $-\epsilon,\epsilon$ 取绝对值本来打平，共同加 $\epsilon$ 即分出胜负。若 $Z$ 内有边缘裁剪，其影响也包含在 $Z-H$ 内。

## 2　离散布局的微分与有限替换

### 2.1　在六阶凝聚块上求导

将每条共享边的法向速度展开到六个模态，切向内部保留五个，两端与相邻边共享顶点速度。保留单胞压力约束。令 $P_c$ 取出单胞 $c$ 的局部变量，$S_{mc}(u)$ 为材料 $u$ 在该胞的对称凝聚块。用各材料的单热向量 $e_u$ 表示布局，暂将每个向量放松到概率单纯形，记其系数为 $\lambda_{cu}$。则

$$
 A_m(\lambda)=\sum_{c,u}\lambda_{cu}P_c^T S_{mc}(u)P_c,\quad
 A_m X^{\rm st}_m=F_m,\quad Z_m=B_m+\mathcal C_m X^{\rm st}_m.
$$

这里 $X^{\rm st}$ 是迹与压力解，区别于混合场 $X$。在本研究的开放单胞、固定规范、完整活跃外圈及恒定体力条件下，内部单位力等于离散线性压力的梯度，内部解速度为零。剩余边界功和均速算子互为转置，故 $F_m,B_m,\mathcal C_m$ 与材料无关。[逐面推导](TANGENT_SCHUR_ZH.md)含一般四项都变化时的公式。以下等式在精确算术下成立。

假设一致的压力约束已去除零空间，各材料在无散迹空间上的黏性块正定。约束行与材料无关，取速度约束的核基 $N_m$，嵌入完整变量时补零压力行。则 $K_m=N_m^TA_m N_m$ 在凸组合上仍正定，因为每个端点对任意非零核向量能量为正。对两张可逆且满足该条件的布局之间的整段线性插值，同样只需检查这两个端点。以下写 $A^{-1}$ 表示已固定规范的解算子，也可在核中用 $N K^{-1}N^T$ 恢复满足零散度约束的速度，压力若需要则单独回代。下文第 2.2 节只使用速度观测。不要将含压力的原鞍点矩阵当作正定矩阵。

对各胞行和为零的方向 $v$，$\dot A_m=\sum_{c,u}v_{cu}P_c^TS_{mc}(u)P_c$。对状态方程逐项微分，得

$$
 DZ_m[v]=-\mathcal C_m A_m^{-1}\dot A_m X_m^{\rm st},\qquad
 D^2Z_m[v,w]=\mathcal C_m A_m^{-1}
 (\dot A_m[v]A_m^{-1}\dot A_m[w]+\dot A_m[w]A_m^{-1}\dot A_m[v])X_m^{\rm st}.
$$

第二式保留了不同胞经全域解算子传递的交叉项。对任意观测方向 $G_0$，令 $A_m^T\Lambda_m=\mathcal C_m^*G_0$，星号取 Frobenius 内积下的伴随。则

$$
 \langle G_0,DZ_m[v]\rangle_F
 =-\sum_{c,u}v_{cu}\langle P_c\Lambda_m,S_{mc}(u)P_cX_m^{\rm st}\rangle_F .
$$

同一胞的局部替换代价依赖于全布局的正向场与伴随场。跨档导数就是 $D Z_m[v]-D Z_{20}[v]$，先将两档观测到同一空间，再相减。网格间距和固壁点数的改变含跳跃，本文没有对整数 $m$ 求导。

### 2.2　从导数到可复用的端点差

取 $v_i=\lambda_i-\lambda_a$，沿直线 $\lambda(t)=\lambda_a+t v_i$。可逆性及有限维逆映射的光滑性给出

$$
 Q_m(i)=\int_0^1 (DZ_m(\lambda(t))-DZ_{20}(\lambda(t)))[v_i]\,dt .
$$

积分可由四个端点响应精确给出。对单档令 $S=K_a^{-1/2}\Delta K K_a^{-1/2}$、$U=K_a^{-1/2}N^TF$、$\mathcal P=\mathcal C N K_a^{-1/2}$。由 $(I+tS)^{-1}=I-tS+t^2(I+tS)^{-1}S^2$，

$$
 \|Z(t)-Z(0)-tZ'(0)\|_F
 \le t^2\|\mathcal P\|_{F\to F}\|S^2U\|_F/(1+t\lambda_{\min}(S)).
$$

两档界相加即混合余项界。分母可能很小，且一阶余项对完整换柱可以大于待预测量。这解释了为何在线算法沿**已测方向**使用端点积分。每个方向都来自同一组的换柱，不需要将单纯形内部解释为实体几何。对**未测方向**仍需近似。下面的投影不需要在每次搜索评价中求解切线方程，也没有把有限差或目录最近邻离散化当作连续形状导数。

## 3　低预算下的投影模型

### 3.1　用几何和场共同表示方向

令 $n$ 为壳层单胞数，$u_c(i)$ 为部署目录的行号。将一个便宜的场 $B(i)$ 与实际布局组合，

$$
 \phi_i=\left(\bigoplus_c e_{u_c(i)}/\sqrt n,\ {\rm vec}(B(i))/\sigma\right),\quad
 x_i=\phi_i-\phi_a,\quad
 \sigma^2=\max(10^{-16},\tfrac12\!\sum_{p\in P}\|B(p)-B(a)\|_F^2).
$$

$P$ 为第一轮三个可行优胜者，包含 $a$。几何部分的点积是相同索引的单胞比例，方向长度平方为替换比例的两倍，能区分换柱位置和材料。归一化使观测与布局都能参与投影，是建模选择。生成时取 $B=D$，选型时取 $B=Z_{20}$。

对某档已测非锚点集合 $I$，记 $X_I$ 为以 $x_p$ 为列的矩阵，$K_{ij}=x_i^Tx_j$。求 $\min_\alpha\|x_i-X_I\alpha\|^2$ 的最小长度解。正规方程和正交投影给出

$$
 \alpha_i=K_{II}^\dagger K_{Ii},\quad
 \Pi_I=X_I K_{II}^\dagger X_I^T,\quad
 C=K-K_{:I}K_{II}^\dagger K_{I:},\quad
 C_{ij}=\langle(I-\Pi_I)x_i,(I-\Pi_I)x_j\rangle .
$$

于是 $C\succeq0$，$\rho_i=\sqrt{C_{ii}}$ 量化方向空间外的距离。实现用对称伪逆，特征值截断比 $10^{-12}$。恒等式在保留的子空间上使用。精确插值要求试点独立，或其观测满足相同线性关系且未截去有效方向。生成代码核查试点重构，选型代码总是将已测行写回。

### 3.2　候选生成

用三个试点的 Darcy 与三档六阶场，将投影系数应用于积分响应减去廉价基线，构造

$$
 \widehat H_m^{\rm gen}(i)
 =H_{20}(a)+\Delta_m Z(a)+\delta_i D
 +\sum_{p\in P\setminus\{a\}}\alpha_{ip}(\delta_p Z_m-\delta_p D).
$$

其中 $\delta_p Z_m$ 为第 2 节单档积分。相减两档只留下 $\Delta_m Z(a)+\sum_p\alpha_{ip}Q_m(p)$。若将 $\delta_p D$ 也视为积分，只需在特征空间沿两端点线性插值 $D$，无须对真实目录查找求导。公式同时改动 M20 布局差与跨档漂移。

定义 $\widehat H_\star=\sum_m w_m\widehat H_m$，$w=(0.26155749,0.19296028,0.54548224)$ 为[方柱单胞标定](limit_search.py)的权重，代码使用未舍入值。令 $S=G\cup\{\star\}$。冻结 $b_s=\min_{p\in P} L(\widehat H_s^{\rm gen}(p))$ 后，用

$$
 f(i)=\max_{s\in S}\left[L(\widehat H_s^{\rm gen}(i))-b_s\right]
$$

驱动第二轮单纯形。试点外可以得到负值。锚点来源的初值在混合方案中另保留原目标 $L(H_{20}(a)+\delta_i D)$。三个初值各自排序，先各留一个优胜者，再从各自前十个剩余候选中优先取与已选行最小 Hamming 距离大的可行行，不行时顺次向后找。不能跨初值直接比较不同目标值。旧的共享漂移基准取相同公式但去掉投影项，并用对应场重新计算 $b_s$。故新旧生成对比包含试点基准的联动变化。

### 3.3　自适应选型

选型菜单 $M$ 是七个候选与三个试点的去重并集，含共同锚点，理论上有 7 至 9 行。初始请求包括三个背景、全部行的 M20 和三个试点的 M25、M30，共 $|M|+9$ 次，余下 $13-|M|$ 次补算。拿到菜单的所有 $Z_{20}$ 后，用它代替 $D$，按网格分别维护 $I_m$。由第 1 节分解，

$$
 \widehat Z_m(i)=Z_{20}(i)+\Delta_m Z(a)+
 \sum_{p\in I_m}\alpha^{(m)}_{ip} Q_m(p),\qquad
 \widehat H_m(i)=H_{20}(a)+\widehat Z_m(i)-Z_{20}(a).
$$

M20 的 $\widehat Z$ 等于已知 $Z_{20}$。每次补算一行一个网格，重建该档投影。令 $r_i=(I-\Pi_I)x_i$，新测 $j$ 且 $C_{jj}>0$。正交补缩小了 $r_j/\|r_j\|$ 张成的一个方向。满秩且精确插值时，

$$
 C^+=C-\frac{C_{:j}C_{j:}}{C_{jj}},\qquad
 \widehat Q^+(i)=\widehat Q(i)+
 \frac{C_{ij}}{C_{jj}}\big[Q(j)-\widehat Q(j)\big].
$$

第二式由在新增正交单位方向上要求精确拟合 $j$ 得到。实现重算小矩阵伪逆。零残差方向不提供独立信息，仍可实测其非线性偏差。

### 3.4　如何理解误差

设目标积分余量 $Y_i$ 可写成 $Y_i=\mathcal L x_i+e_i$。在生成阶段取 $Y_i=\delta_i Z_m-\delta_iD$，在选型阶段取 $Q_m(i)$。将 $Y_i-\sum_p\alpha_{ip}Y_p$ 展开并取范数，得

$$
 \|Y_i-\widehat Y_i\|_F
 \le \|\mathcal L\|_{2\to F}\rho_i+\|e_i\|_F+
 \sum_p|\alpha_{ip}|\|e_p\|_F .
$$

可取 $\mathcal L$ 为锚点处第 2 节的导数，先从 $x_i$ 的第一部分还原布局方向，再扣除相应场线性项。则 $e_i$ 由同伦余项控制。也可在特征空间有二阶可微延拓且二阶导数上界为 $M_2$ 时，以 $M_2\|x_i\|^2/2$ 代入。应用第一种界要求新布局的局部块，后一种要求已知统一曲率。优化中没有把 $\rho$ 当作经过校准的数值误差条。

若所有真实场到预测场的块范数误差不超过 $\eta$，则每个场景最小损失误差也不超过 $\eta$，最大后悔值误差不超过 $2\eta$。在**同一**候选集和场景下预测最优的真实次优差至多 $4\eta$，因为排序两端各损失 $2\eta$。凸组合代理也服从同一场界。这里 $\eta$ 需覆盖第 1 节的所有误差。换菜单、遗漏候选、使用不同目标或连续极限偏差均超出该结论。

## 4　用排序的导数分配补算名额

### 4.1　从响应场到后悔值

令 $B_1=W,B_2=V-T$，$v_k$ 为 $B_k^TB_k$ 最大特征值对应的单位向量。由 Rayleigh 商，非零块最大奇异值简单时，$\mathrm d\|B_k\|_2^2=2\langle B_k v_kv_k^T,\mathrm dB_k\rangle_F$。于是 $L>0$ 时

$$
 G_{si}=\nabla L(Y_{si})=\frac{1}{L(Y_{si})}
 \begin{bmatrix} B_1v_1v_1^T\\ B_2v_2v_2^T\end{bmatrix}.
$$

零块对平方范数的导数为零。重根时最大化向量随方向而变，取一个特征向量给出合法次梯度，因为在该点投影到这两个向量后的范数等于原范数，其他点上则不超过原范数。$L=0$ 时选零。实现用 $10^{-15}$ 作分母下限。重根处不能把选定次梯度理解为对所有方向精确的微分。

令 $l_{si}=L(\widehat H_s(i))$。实际排序用 $R_i=\max_s(l_{si}-\min_k l_{sk})$。只在选点时做光滑化，

$$
 d_{si}=l_{si}/\tau+\log\sum_k e^{-l_{sk}/\tau},\qquad
 \widetilde R_i=\tau\log\sum_s e^{d_{si}},\quad
 0\le\widetilde R_i-R_i\le\tau\log(|M|\,|S|).
$$

界由两次最大项与指数和比较直接推出。一次选点内固定 $\tau=\max(10^{-9},0.05\,{\rm median}(l))$。记 $p_{si}={\rm softmax}_s(d_{si})$、$b_{sk}={\rm softmax}_k(-l_{sk}/\tau)$。用链式法则，

$$
 \mathrm d\widetilde R_i=\sum_s p_{si}
 \left(\langle G_{si},\mathrm dY_{si}\rangle_F
 -\sum_k b_{sk}\langle G_{sk},\mathrm dY_{sk}\rangle_F\right).
$$

第二项保留所有布局对该档最优基准的影响，包括不参与挑战者竞争的锚点。

### 4.2　一次观测预计能分清哪些排序

对待测 $(m,j)$ 令 $c=C_{:j}/\sqrt{C_{jj}}$，$m=25,30$。假设给定已测集合，剩余向量误差在各档间独立，档内协方差为 $\gamma_m C\otimes I$，具有联合高斯分布。这里先用固定的 $\gamma_m$。对第 $j$ 行做无噪声观测，则条件均值的随机更新可写作 $\mathrm dY_{mi}=c_i U$，其中 $\operatorname{Cov}({\rm vec}\,U)=\gamma_m I$。这由上一节秩一公式将新息除以 $\sqrt{C_{jj}}$ 得到。代理场同步更新 $w_m c_i U$。故

$$
 \mathrm d\widetilde R_i=\langle A_i,U\rangle_F,\qquad
 A_i=\sum_{s\in\{m,\star\}} a_s p_{si}
 \left(c_i G_{si}-\sum_k b_{sk}c_kG_{sk}\right),
 \qquad (a_m,a_\star)=(1,w_m).
$$

挑战者权重固定为 $\pi_i=0.9\,{\rm softmax}_{i\ne a}(-\widetilde R_i/\tau)+0.1/(|M|-1)$。关注任取两名挑战者的差。全方差公式表明，冻结线性化后，两人得分差的条件方差期望减少 $\gamma_m\|A_i-A_k\|_F^2$。用 $\sum_i\pi_i=1$ 展开平方得到选点准则

$$
 V(m,j)=\frac{\gamma_m}{2}\sum_{i,k\ne a}\pi_i\pi_k\|A_i-A_k\|_F^2
 =\gamma_m\sum_{i\ne a}\pi_i
 \left\|A_i-\sum_{k\ne a}\pi_k A_k\right\|_F^2.
$$

主动策略 active 每次取 $V$ 最大的未测项，获得真实六阶观测后重算。代码以 $\sum_{p\in P}\|Q_m(p)\|_F^2/\sum_{p\in P} K_{pp}$ 作相对尺度，分母下限 $10^{-12}$，比值下限 $10^{-18}$。这是总场能量的尺度，若按分量估方差还需除以共同的输出维数，不影响同组排序。$C_{jj}\le10^{-12}$ 时记零。另两种对照 flat、secant 先选未测完且预测后悔值最低的行，再选该行未测档中 $l_{mi}-\min_k l_{mk}+0.1 w_m\operatorname{median}(l_{G,M})$ 最大者。flat 对未测交互用零，secant 与 active 共用第 3 节的投影。

场相关性、非线性、经验尺度及重新线性化均会改变真实收益。这里没有证明贪心全局最优，也不把工作模型的方差当作物理误差证书。

## 5　从挑战者到部署选择

用完预算，选择本菜单除锚点外 $R_i$ 最小的 $j$，先保存查询轨迹、预测场摘要及候选哈希，再测 $H_{20}(j)$。对 $a,j$ 各用自己的 M20 校正。为免共享锚点误差改变符号，两行的 M25、M30 绝对场再由相同的六步残差修正独立估计。具体约束和界见[遗漏模态推导](LIMIT_RESIDUAL_ZH.md)与[统一背景归一化](LIMIT_THEORY_ZH.md)。

简述这一层与投影误差的区别。消去已保留的迹及压力后，遗漏迹满足 $S q=b$，$S$ 在该空间正定。六步后显式重算双列残差 $r=b-S\widehat q$。将残差按共享次数均分到各胞，以局部限制 $R_c$ 和分配 $D_c$ 满足 $\sum_c R_c^TD_c=I$。若局部可用正定下界 $S\succeq \sum_c R_c^T L_c R_c$，则

$$
 r^TS^{-1}r \preceq r^T M r,\qquad M=\sum_c D_c^TL_c^{-1}D_c.
$$

证明只需对每个双载荷系数向量 $v$，在 $\max_z(2z^Trv-z^TSz)$ 中代入分配，逐胞放松共享约束，再分别完成平方。用 $\lambda_{\max}(r^T M r)$ 乘区域观测常数并开方，即该区域绝对速度误差半径。实际实现采用局部约束消元的能量下界，区域叠放和均值对应不同常数。器件和背景都需计算。用最小奇异值下界与 Gram 平方根的 Sylvester 方程将其传到两块归一化场。这个界适用于对应离散模型，前提是局部与全域掩模、拓扑、壁面一致，背景可逆，且忽略浮点舍入与线性解误差。不能据此约束不同壁面、实际加工或连续极限。

令两块半径合成为 $\epsilon_{si}$，M20 在数值比较中按实测取零，代理场按非负权加权半径。由第 1 节得到损失区间 $[l^-_{si},l^+_{si}]=[\max(0,\widehat l_{si}-\epsilon_{si}),\widehat l_{si}+\epsilon_{si}]$。记

$$
 d_s=L_{sj}-L_{sa},\quad d^-_s=l^-_{sj}-l^+_{sa},\qquad d^+_s=l^+_{sj}-l^-_{sa}.
$$

对两行四场景，挑战者后悔值为 $\max(0,\max d)$，锚点为 $\max(0,-\min d)$。分全正、全负和跨零三种情况可知，两者之差与 $t(d)=\min d+\max d$ 同号。单调性给出 $t(d^-)\le t(d)\le t(d^+)$。区间不含零即可判号。无论能否分开，预算用尽时都选两行上界 $\max(0,\max d^+)$ 与 $\max(0,-\min d^-)$ 较小者，打平取挑战者。若区间跨零则保留未判定标记。符号已确定时该上界规则必取同一胜者。

该规则只回答两行问题。离线评价在五种搜索及试点并集 $U$ 上重定三档共同最小值，记其后悔值为 $R^U$。对最终行 $k$ 恒有

$$
\begin{aligned}
R^U_k-\min_U R^U
={}&(\min_M R^U-\min_U R^U)\\
&+(\min_{a,j} R^U-\min_M R^U)
 +(R^U_k-\min_{a,j} R^U).
\end{aligned}
$$

三项依次衡量候选缺失、提案未覆盖和最终二选一相对并集目标的代价，均非负。即使两行判号完全正确，末项仍可能非零。M35、M40 仅核验所有入围布局的泛化，不进入这三个分量。
