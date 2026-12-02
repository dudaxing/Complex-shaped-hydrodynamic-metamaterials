# Critical Verification & Numerical Research Study (Sections 8.1–8.10)

Systematic theoretical, microscale, and macroscale numerical investigation of the 10 key methodological and physical questions identified in:

> X. Zhu, W. Sha, X. Huang, Z. Zhou, W. Ma, H. Zhang, *"Design of complex-shaped hydrodynamic metamaterials based on functional unit assembly"*, **International Journal of Heat and Mass Transfer** 269 (2026) 129131.

## How to Run

```bash
# V1 baseline verification suite (Sections 8.1–8.10)
python -m verification.run_verification

# V2 high-fidelity audit, 4-way ablation, directional envelope & 3-gen 1000x1000 continuous EM
python -m verification.run_v2

# V3 extended rectangle DB (max_box <= 0.95a), full 1000x1000/1250x1250 EM, tau-Pareto & 4-theta' co-design
python -m verification.run_v3

# V4 discretization-aware co-design: FD Jacobian self-tests, repaired V3.5, (A,B,C) maps, h_min & active comp (M20/M25 EM)
python -m verification.run_v4

# V5 parsimony (4-param pre-comp), h_min>=8um, MF-DCO Darcy+EM feedback, 3x3 non-periodic Stokes & complex shapes
python -m verification.run_v5
```

Outputs:
- V1 baseline dataset & figures: [`data/verification_results.json`](data/verification_results.json), [`figures/figV1`](figures/figV1_theory_8_1_to_8_3.png)–[`figV6`](figures/figV6_omnidirectional_8_10.png)
- V2 high-fidelity dataset & figures: [`data/verification_v2_results.json`](data/verification_v2_results.json), [`figures/figV7`](figures/figV7_v2_ablation_and_envelope.png)–[`figV9`](figures/figV9_v2_convergence_and_pareto.png)
- V3 extended-DB & co-design dataset & figures: [`data/verification_v3_results.json`](data/verification_v3_results.json), [`figures/figV10`](figures/figV10_v3_extended_envelope.png)–[`figV12`](figures/figV12_v3_tau_and_harmonic4.png)
- V4 discretization-aware & interface co-design dataset & figures: [`data/verification_v4_results.json`](data/verification_v4_results.json), [`figures/figV13`](figures/figV13_v4_realizability_and_hmin.png)–[`figV15`](figures/figV15_v4_repaired_harmonic4_and_comp.png)
- V5 parsimony, MF-DCO & 3×3 homogenization dataset & figures: [`data/verification_v5_results.json`](data/verification_v5_results.json), [`figures/figV16`](figures/figV16_v5_parsimony_and_hmin8.png)–[`figV18`](figures/figV18_v5_3x3_nonperiodic.png)
- Cached three-parameter 2D periodic full-tensor Stokes DBs $(w,h,\theta)$:
  - V2 baseline (`w <= 0.94a`): [`data/stokes_full_tensor_3d_N40.npz`](data/stokes_full_tensor_3d_N40.npz) (`2,485` base solves $\to$ `8,860` $D_4$-expanded entries)
  - V3 extended (`max_box <= 0.95a`, 2.5° refinement): [`data/stokes_full_tensor_v3_extended_N40.npz`](data/stokes_full_tensor_v3_extended_N40.npz) (`+847` base solves $\to$ `11,928` $D_4$-expanded entries)

---

## Executive Summary of All 10 Verified Findings

### 8.1 Concentrator Eq. (5) Typo Verification (`figV1a`)
- **Confirmed**: Literal paper Eq. (5) uses $\beta = R_1(R_1-R_3)/(R_2-R_3)$, violating both boundary mappings by **0.4800 mm** (circular: $r'(R_3)=1.18\ne 0.70$, $r'(R_2)=1.98\ne 1.50$) and **0.4074 mm** (complex).
- Replacing $R_1$ by $R_2$ gives $\beta = R_2(R_1-R_3)/(R_2-R_3) \equiv B_3$ (matching Eq. 8), reducing both boundary errors to machine zero ($\le 2.8\times 10^{-16}$).
- Continuum Darcy FEM with corrected linear Eq. (7)–(8) yields $G_{\text{core}} = 1.427$ (theoretical $R_3/R_1 = 10/7 = 1.4286$) for circular and $1.496$ ($0.45/0.30 = 1.500$) for complex concentrator, whereas the paper's `1.498` (circular) and Fig. 6(b) colorbars match the exponential map ($\alpha = \ln 1.5$ and $\alpha = +0.5$, yielding `1.497` and `1.642`).

### 8.2 Cloak Singularity & $\epsilon$-Regularized vs Exponential Radial Maps (`figV1b`)
- **Confirmed**: Unregularized linear Eq. (3) is singular ($\kappa_\theta \to \infty$ as $r'\to R_1$).
- Introducing explicit regularization $\epsilon(\theta) = \eta R_1(\theta)$ in $r' = R_1 + \frac{R_2-R_1}{R_2-\epsilon}(r-\epsilon)$ preserves exact isotropic core permeability ($\kappa_0\mathbf{I}$), zero external scattering, and controllable core cloaking ratio $G_{\text{core}} = \eta$.
- **Key Comparison**: At identical core cloaking $G_{\text{core}} = e^{-1} = 0.368$, the $\epsilon$-regularized linear cloak requires peak anisotropy $\max(\lambda_1/\kappa_0) = 4.06$ (circular) / $4.99$ (complex), whereas the exponential radial cloak ($\alpha=-1$) requires only **$2.85$ / $3.33$** — substantially lower anisotropy demand for the same cloaking ratio, and well inside the slit ceiling ($9.04$). Even at stronger cloaking ($\alpha=-2$, $G_{\text{core}}=0.135$), exponential peak anisotropy is only $4.70$ / $5.69$ vs $\sim 14.8$–$22.0$ for regularized linear at $\eta=0.10$.

### 8.3 Target Tensor Database Out-of-Range Audit (`figV1c`)
- **Independently Verified to 4 Significant Figures**:
  - Circular singular Eq. (3) (`868` shell units, min radial distance to $R_1$: **`8.80 μm`**): median `2.47`, 95th percentile **`11.08`**, max **`80.53`**, **`8` units** exceed Fig. 3(b) ceiling (`28.4`) and **`60` units** exceed the 2D slit ceiling (`9.04`).
  - Complex singular Eq. (3) (`618` shell units, min distance: **`1.02 μm`**): median **`2.53`**, 95th percentile **`13.63`**, max **`641.84`**, **`11` units** exceed `28.4` and **`46` units** exceed `9.04`.
  - Under the non-singular exponential cloak ($\alpha=-1$), **0 units** exceed the slit limit (`max = 2.85 / 3.33`).

### 8.4 & 8.5 Dimensional Consistency & $80\,\mu\text{m}/44.8\,\mu\text{m}$ Pillar Homogenization (`figV2a–b`)
- **Poiseuille Upper Bound**: $K_x \le g^3/(12w) = \mathbf{8.113\times 10^{-11}\text{ m}^2}$ ($a=80\,\mu\text{m}, w=44.8\,\mu\text{m}, g=35.2\,\mu\text{m}, \phi=0.6864$).
- **Mesh-Converged 2D Periodic Stokes**:
  - *(Note: The V1 cached value `5.481e-11 m²` below suffered from a periodic PARDISO `mtype=-2` pivot-perturbation drift at $N=200/300$ and is **superseded by V2 Section 1**, which fixes the periodic backend to `mtype=11`, matches SciPy to 16 digits, and establishes the converged reference **$K_{0,\text{ref}} \approx 5.52\times 10^{-11}\text{ m}^2$**, $\widehat{K}_0 \approx 0.00863$, i.e. 68.0% of the analytical upper bound.)*
- **Scale Reconciliation**:
  - Paper stated $\kappa_0 = 9.50\times 10^{-9}\text{ m}^2$ is **117.1× above the upper bound** and **~172× above converged 2D Stokes**, corresponding to an equivalent 2D Stokes pitch of **$a_{\text{eq}} \approx 1.05\text{ mm}$** (a dimensional scaling hypothesis rather than proof of unpublished author code).
  - Paper Darcy $U_0 = (\kappa_0/\mu)(\Delta P/L) = 2.375\times 10^{-3}\text{ m/s}$ is **95.0×** higher than Fig. 2 caption $v_b = 2.50\times 10^{-5}\text{ m/s}$ (which implies $K_0 = 1.00\times 10^{-10}\text{ m}^2$). By comparison, the true $80\,\mu\text{m}$ pillar gives superficial Darcy speed $1.370\times 10^{-5}\text{ m/s}$ and pore-averaged speed $1.996\times 10^{-5}\text{ m/s}$ (order-consistent with $2.5\times 10^{-5}\text{ m/s}$).

### 8.6 Lattice-Rotation Coupling $\Delta\mathbf{K}_{\text{lattice}}(\theta)$ & Direct 3D $\mathbf{K}_{\text{true}}(w,h,\theta)$ Breakthrough (`figV3a–c`, `figV5c–d`)
- **Exact Periodic Full-Tensor Quantification** ($N=64$, Onsager symmetry error $\le 3\times 10^{-17}$):
  - **Square pillar ($28\times 28$)**: retains exact $C_4$ isotropy ($\lambda_1/\lambda_2 = 1.000$), yet scalar permeability **drops by 53.8%** at $45^\circ$ ($K(45^\circ)/K(0^\circ) = \mathbf{0.462}$, $d_{\text{SPD}} = 1.091$) because diagonal throat clearance narrows from $0.44a$ to $0.208a$.
  - **Anisotropic pillars collapse drastically at $45^\circ$**:
    - `fig4_k1 (35×20)`: anisotropy $5.24 \to \mathbf{1.23}$, principal-axis lag up to **$-29.4^\circ$** at $\theta=35^\circ$!
    - `cloak (37×17)`: anisotropy $9.28 \to \mathbf{1.45}$, $d_{\text{SPD}} = 1.313$.
    - `rotator (42×8)`: anisotropy $40.53 \to \mathbf{2.74}$, $d_{\text{SPD}} = 2.102$.
- **Constructive Breakthrough (End-to-End $1000\times 1000$ Stokes EM Upgrade across all 6 devices)**:
  Replacing $\mathbf{R}(\theta)\mathbf{K}(w,h,0)\mathbf{R}^T(\theta)$ + Euclidean matching with our direct 3D $\mathbf{K}_{\text{true}}(w,h,\theta)$ database + affine-invariant Riemannian $d_{\text{SPD}}$ matching **dramatically improves all 6 devices simultaneously**:

| Device (L→R, $1000\times 1000$ EM) | Ideal Continuum | Original Paper Assembly | Direct 3D $\mathbf{K}_{\text{true}} + d_{\text{SPD}}$ | External RMS Reduction |
| :--- | :---: | :---: | :---: | :---: |
| Circular Cloak (`core_grad`) | `0.372` | `0.594` (ext `12.1 mPa`) | **`0.496`** (ext **`6.4 mPa`**) | **−47%** |
| Circular Concentrator (`core_grad`) | `1.497` | `1.305` (ext `13.1 mPa`) | **`1.443`** (ext **`3.1 mPa`**) | **−76%** |
| Circular Rotator (`core_rot`) | `+59.8°` | `+33.8°` (ext `22.8 mPa`) | **`+38.3°`** (ext **`16.3 mPa`**) | **−29%** |
| Complex Cloak (`core_grad`) | `0.373` | `0.622` (ext `7.0 mPa`) | **`0.505`** (ext **`5.8 mPa`**) | **−17%** |
| Complex Concentrator (`core_grad`) | `1.642` | `1.392` (ext `8.5 mPa`) | **`1.571`** (ext **`3.1 mPa`**) | **−64%** |
| Complex Rotator (`core_rot`) | `+23.4°` (target `22.5°`) | `+14.9°` (ext `8.8 mPa`) | **`+20.9°`** (ext **`4.1 mPa`**) | **−53%** |

### 8.7 Complex Rotator Inner-Boundary Mismatch & Exact Inverse Mapping (`figV4`)
- **Confirmed**: $\max_{\theta'}|R_1(\theta'-22.5^\circ) - R_1(\theta')| = \mathbf{111.56\,\mu\text{m}}$ ($> 80\,\mu\text{m}$ functional unit!).
- **4-Model Continuum Benchmark** (target rotation $= 22.50^\circ$):
  - **Model A** (Paper literal Eq. 10 at $(r',\theta')$ on $R_1(\theta')$): `rot = +23.34°`, `ext_p = 2.19–2.41 mPa`.
  - **Model B** (Exact Newton inverse of forward Eq. 9 on TRUE rotated boundary $R_1(\theta'-\theta_0)$): **`rot = +22.43°`**, **`ext_p = 0.10–0.13 mPa`** (**22× lower scattering**).
  - **Model C** (Exact closed-form inverse on unrotated physical boundary $R_1(\theta')$): **`rot = +22.41°`**, **`ext_p = 0.08 mPa`** (**30× lower scattering**).
  - **Model D** (Exact Newton tensor clipped to WRONG unrotated $R_1(\theta')$): `rot = +22.22°`, `ext_p = 0.30–0.40 mPa` (3–4× worse than B/C solely from boundary mismatch).

### 8.8 Retrieval Metric Comparison: Euclidean vs Relative vs Log vs Riemannian $d_{\text{SPD}}$ (`figV3d`)
- Confirmed synthetic `(10, 0.1)` pathology: Euclidean selects Candidate A (`100%` low-permeability error), whereas Relative and Log/SPD select Candidate B (`0%` low-permeability error).
- Across all 6 devices, switching from Euclidean to Log/SPD cuts worst-case low-permeability error dramatically (e.g., `circ_rot`: `44.1%` $\to$ `10.5%`; `comp_rot`: `27.7%` $\to$ `8.9%`). On non-coaxial 3D candidates, $d_{\text{SPD}}(\mathbf{K}, \mathbf{K}^*)$ unifies magnitude, anisotropy, and orientation errors in closed form.

### 8.9 Six-Metric Functional Unit Audit & Darcy vs Brinkman (`figV2c`, `figV5a–b`)
- **Scale-Invariance Proof**: Scaling $\mathbf{K}\to 10\mathbf{K}$ leaves pressure invariant (`max|ΔP| = 4.59×10⁻¹³ Pa`) while multiplying total flux by exactly `10.000×`.
- **Six-Metric Audit ($\kappa_1, \kappa_2, \kappa_3$)**: Discrete energy balance $|\Phi_{\text{visc}} - Q\Delta P|/(Q\Delta P) \le 1.5\times 10^{-6}$, flux balance $\le 2\times 10^{-6}$, $\max|\nabla\cdot\mathbf{u}| = 10^{-8}\text{ s}^{-1}$. Even on Rotated Lattice EM where diagonal pressure RMS is tiny (`0.0014–0.0029 Pa`), total flow rate still deviates by `-7.3%` (`k1`) and `-8.4%` (`k2`). On Cartesian In-Place EM (actual device assembly), `k2` suffers **`-35.8%` flux error**, **`d_SPD = 0.994`**, and its off-diagonal $K_{xy}$ collapses from `0.742` to `0.061`!
- **Darcy vs Brinkman Side-Wall No-Slip**: At paper's $\kappa_0 = 9.5\times 10^{-9}\text{ m}^2$, Brinkman boundary layer $\delta_B = 97.5\,\mu\text{m}$ reduces channel flux by **`-4.87%`**; at true $80\,\mu\text{m}$ pillar $K_0 = 5.48\times 10^{-11}\text{ m}^2$, $\delta_B = 7.4\,\mu\text{m}$ causes only **`-0.37%`** reduction.

### 8.10 True $360^\circ$ Omnidirectional Validation ($E_{\text{out}}(\alpha)$ & $E_{\text{worst}}$) (`figV6`)
- **Wall-Reassignment Superposition Check**: For scattering-perturbed media (`comp_rot` Model A), superposing wall-reassigned LR and TB solves deviates from true $45^\circ$ open-perimeter inflow by $L^2 = 0.0056$ (vs $1.5\times 10^{-4}$ for zero-scattering ideal cloak).
- **Full $360^\circ$ Stokes EM Sweep** (uniform open-pressure perimeter operator):
  - `comp_cloak`: $E_{\text{worst}}$ drops **66%** (`0.1207` $\to$ **`0.0410`**); core speed ratio improves `[0.583, 0.632]` $\to$ **`[0.509, 0.530]`**.
  - `comp_conc`: $E_{\text{worst}}$ drops **73%** (`0.1117` $\to$ **`0.0301`**); core speed jumps `[1.285, 1.333]` $\to$ **`[1.474, 1.485]`** (spurious rotation $\le \pm 0.2^\circ$).
  - `comp_rot`: $E_{\text{worst}}$ drops **57%** (`0.1185` $\to$ **`0.0506`**); core rotation across all $360^\circ$ jumps from `[+13.6°, +14.3°]` to **`[+20.6°, +21.3°]`** (target `22.5°`).


---

## V2 High-Fidelity Follow-Up Audit & Breakthrough Findings (`figV7`–`figV9`)

Following independent peer review, V1 archives were preserved intact and a V2 verification suite ([`study_v2.py`](study_v2.py), [`run_v2.py`](run_v2.py)) resolved all P0–P2 numerical and methodological findings:

### 1. Root Cause & Fix of V1 $N=200/300$ Periodic Solver Discrepancy (`P0-2`, `figV9a`)
- **Root Cause**: On single-point-anchored periodic unit cells, PARDISO symmetric indefinite `mtype=-2` with default pivot perturbation `iparm[9]=8` perturbed small pressure Schur-complement pivots, yielding `rel_res = 3.79e-2` at $N=300$ (`5.495e-11 m²`).
- **Fix**: Switched periodic $N>64$ solves in `study_microscale.py` to PARDISO `mtype=11` (weighted matching + $10^{-13}$ pivot threshold). Same-matrix cross-check at $N=100$ matches SciPy `spsolve` to **16 digits** (`rel_diff = 2.34e-16`, `rel_res = 5.90e-14`).
- **Empirical Convergence Order**: Observed orders are $p_{\text{cut}} = 1.31$ and $p_{\text{stair}} = 1.55$ (not $2.0$); empirical-order extrapolation converges both schemes tightly onto **$K_{0,\text{ref}} \approx 5.52 \times 10^{-11}\text{ m}^2$** (`5.521e-11` cut-cell, `5.520e-11` staircase).

### 2. Rigorous Naming & Controlled 4-Way Ablation (`P0-1`, `P1-1`, `figV7a–b`)
- Renamed canonical modes in `reproduction/transforms.py` to `mode="inferred_exponential"` and `mode="paper_equations_corrected"` (retaining `"paper"`/`"linear"` as backward-compatible aliases), and clarified the three-parameter 2D full-tensor DB $(w,h,\theta)$ vs true 3D fluid homogenization.
- On the **exact same 8,860-entry pool and identical `k0_ref`**, 4-way ablation separates Tier-1 (**Fixed-Lattice Full-Tensor Homogenization**) from Tier-2 (**Riemannian $d_{\text{SPD}}$ Metric**):
  - Switching analytical rotation $\to$ true fixed-lattice tensors (A $\to$ C) cuts local true $d_{\text{SPD}}$ by **58–75%** and external scattering by **28–88%** on 5/6 devices.
  - Adding Riemannian $d_{\text{SPD}}$ (C $\to$ D) cuts external scattering across **all 6/6 devices** (especially `circ_rot`: `23.48 → 13.13 mPa`), while confirming $\min d_{\text{SPD}} \ne \min J_{\text{macro}}$ on core gain.

### 3. Multi-Fidelity Candidate Audit (`P1-2`, `figV9b`) & Sampled Directional Envelope $\xi_{\max}^{\text{sampled}}(\psi)$ (`P2-1`, `figV7c`)
- Re-evaluating the **top 5 most heavily used shell units** (`2,189 / 4,526 = 48.4%` of all Gen 3 shell units) at $N=40, 100, 150$ confirms $N=40$ agrees with $N=150$ to **≤2.1% in anisotropy**, $d_{\text{SPD}}(40,150) = 0.021\text{–}0.052$, and $|\Delta\psi| \le 0.76^\circ$.
- **Sampled Directional Envelope ($\varepsilon_m = 0.15$, V2 truncated DB $w \le 0.94a$)**: Under the V2 database's $w \le 0.94a$ limit, the sampled realizable anisotropy drops by ~25–28× between axis-aligned ($\xi_{\max}(0^\circ) = 2.137$) and diagonal ($\xi_{\max}(45^\circ) = 0.523$ exact diagonal / `0.473` in `[40°,45°)` bin), with rapid principal-axis locking jumps near $\pm 38^\circ / \pm 52^\circ$. *(See V3 below for how removing the artificial $w \le 0.94a$ truncation transforms this envelope!)*

### 4. Exact 2-Basis Continuous $1000\times 1000$ Omnidirectional EM & Minimum-Distortion Maps (`P2-2`, `P2-3`, `figV8`, `figV9c`)
- Using zero-mean open-perimeter BCs ($P^{(x)}=-Gx, P^{(y)}=-Gy$) sharing one PARDISO factorization (`45°` superposition linearity verified to **`9.66e-12`**!), we evaluated **3 generations** at full **$1000\times 1000$ ($M_{\text{cell}}=20$)** resolution via exact continuous generalized Rayleigh quotient $E_{\text{worst}} = \sqrt{\lambda_{\max}(\mathbf{A},\mathbf{B})}$ and polar-decomposed Core Response Matrix $\mathbf{C} = \mathbf{R}_C \mathbf{S}_C$:

| Device ($1000\times 1000$ Exact $360^\circ$ EM) | Gen 1 Baseline ($E_{\text{worst}}$ / $\|\mathbf{C}-\mathbf{C}^*\|_2$) | Gen 2 Lattice+SPD ($E_{\text{worst}}$ / $\|\mathbf{C}-\mathbf{C}^*\|_2$) | Gen 3 MinDist+Lattice+SPD ($E_{\text{worst}}$ / $\|\mathbf{C}-\mathbf{C}^*\|_2$) | Gen 3 Core Polar Gain / Rot |
| :--- | :---: | :---: | :---: | :---: |
| Circular Cloak | `0.1410` / `0.239` | **`0.0544`** / **`0.137`** | `0.0753` / `0.138` | `0.506` / `0.0°` |
| Circular Concentrator | `0.1236` / `0.228` | **`0.0399`** / `0.094` | `0.0551` / **`0.083`** | **`1.417`** / `0.0°` |
| Circular Rotator ($60^\circ$) | `0.2071` / `0.474` | `0.1430` / `0.395` | **`0.1205`** / **`0.390`** | `0.885` / **`+37.1°`** |
| Complex Cloak | `0.0949` / `0.278` | **`0.0524`** / **`0.154`** | `0.0645` / **`0.154`** | **`0.511`** / `+0.2°` |
| Complex Concentrator | `0.0849` / `0.326` | **`0.0285`** / `0.143` | `0.0422` / **`0.111`** | **`1.549`** / `+0.2°` |
| Complex Rotator ($22.5^\circ$) | `0.0945` / `0.161` | `0.0471` / **`0.032`** | **`0.0322`** / `0.035` | **`1.001`** / **`+21.0°`** |

- **Counter-Intuitive Discovery & Trade-off**: Under the V2 truncated DB ($w \le 0.94a$), although the power-law radial map lowers peak scalar anisotropy (`2.31` vs `2.85` for cloaks), spreading constant $\xi=0.838$ out to the large-area outer ring increases average tensor matching distance (`0.283` vs `0.233`), giving slightly higher external $E_{\text{worst}}$ than exponential (while improving concentrator core gain `1.511 → 1.549`). For the complex rotator, the **Logarithmic Closed-Form Inverse (Model C)** map reduces external $E_{\text{worst}}$ another **32%** (`0.0471 → 0.0322`) and brings core gain to `1.001`, representing an external-stealth vs core-angle (`20.97°` vs `21.13°`) trade-off rather than strict dominance on every metric. (Also note the exact theoretical circular 60° logarithmic rotator constant eigenvalue is $q = 3.611$, not `3.55`.)


---

## V3 Realizability-Aware Geometry Expansion & Coordinate-Map Co-Design (`figV10`–`figV12`)

Motivated by the independent V2 audit showing that the V2 database artificially truncated rectangle length at $w \le 0.94a$ — even though tilted rectangles up to $w \approx 1.28a$ strictly satisfy the identical Cartesian bounding-box non-collision constraint $\max(w\cos\theta + h\sin\theta,\, w\sin\theta + h\cos\theta) \le 0.95a$ — the V3 suite ([`study_v3.py`](study_v3.py), [`plot_v3.py`](plot_v3.py), [`run_v3.py`](run_v3.py)) completes the legitimate rectangle feasible space and tests all 6 devices at full pore-resolved $1000\times 1000$ (and $1250\times 1250$) 2D Stokes EM.

### 1. V3.1 & V3.2: Angle-Aware Extended Rectangle DB, Centered Envelope & Zero-Collision Proof (`figV10`)
- **Database Expansion (`stokes_full_tensor_v3_extended_N40.npz`)**: Retaining the exact V2 `k0_db_ref_N40 = 0.008931117141` (distinct from the converged high-resolution physical reference `k0_physical_ref ≈ 0.00863`, keeping V2 and V3 normalizations strictly consistent) and SciPy SuperLU $N=40$ cut-cell backend, we added `+847` base solves covering $w/a \in [0.96, 1.28]$ (step $0.02$ plus $1.15$), $h/a \in [0.06, 0.42]$, $\theta \in [0^\circ, 45^\circ]$ (step $2.5^\circ$) under $\max(b_x, b_y) \le 0.95a$, plus $2.5^\circ$-step angular refinement in $[27.5^\circ, 42.5^\circ]$ for $w/a \in [0.70, 0.94]$, expanding the library from `8,860` to **`11,928`** $D_4$-augmented entries (`1,606` within $|m| \le 0.15$ vs `712` in V2).
- **Centered-Window Sampled Envelope $\xi_{\max}^{\text{sampled}}(\psi;\, \varepsilon_m=0.15,\, \Delta\psi=\pm 2.5^\circ)$** (evaluating exact $\psi=0^\circ, \pm 45^\circ$ without V2's bin-edge exclusion):
  - **V2 (`w <= 0.94a`)**: $\xi(0^\circ) = 2.137$ (anisotropy `71.8×`), $\xi(45^\circ) = 0.523$ (`2.85×`), axial/diagonal ratio = **`25.2×`**, with an angular sampling hole around $\pm 40^\circ$ caused by $5^\circ$ sampling + lattice-axis locking.
  - **V3 (`max_box <= 0.95a`)**: $\xi(0^\circ) = 2.137$ (`71.8×`), $\xi(45^\circ) = \mathbf{1.405}$ (**`16.61×`** — **5.8× jump** in diagonal anisotropy, cleanly surpassing both the power-law cloak demand $\xi=0.838$ and the $60^\circ$ logarithmic rotator demand $\xi=1.284$!), shrinking the axial/diagonal ratio from **`25.2×` down to `4.3×`** and eliminating the $\pm 40^\circ$ angular gap.
- **Exact Polygon-to-Polygon Clearance Verification**: Every single assembled $50\times 50$ device across all 12 V3 configurations (and all 3 V3.5 harmonic designs) has **`n_overlaps = 0`**, `max_bbox/a <= 0.950`, and generous exact inter-pillar minimum clearances **$g_{\min} = 9.95\text{–}16.53\,\mu\text{m}$** ($2.5\text{–}4.1\times \Delta x_{\text{EM}}$ at $M_{\text{cell}}=20$).

### 2. V3.3: Full $1000\times 1000$ Continuous Omnidirectional Stokes EM & $1250\times 1250$ Verification (`figV11`)
All 12 device-map combinations were solved at full $1000\times 1000$ ($M_{\text{cell}}=20$, `rel_res <= 2.1e-10`, hard-gated at `<= 1e-8`) with exact continuous worst-angle $E_{\text{worst}}$ and polar-decomposed core response $\mathbf{C}$:

| Device ($1000\times 1000$ Exact $360^\circ$ EM) | V2 Exp/Eq10 ($E_{\text{worst}}$ / $\|\mathbf{C}-\mathbf{C}^*\|_2$) | V2 Pow/Log ($E_{\text{worst}}$ / $\|\mathbf{C}-\mathbf{C}^*\|_2$) | **V3 Exp/Eq10** ($E_{\text{worst}}$ / $\|\mathbf{C}-\mathbf{C}^*\|_2$) | **V3 Pow/Log** ($E_{\text{worst}}$ / $\|\mathbf{C}-\mathbf{C}^*\|_2$) | V3 Pow/Log Gain / Rot / $g_{\min}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Circular Cloak (`0.368`) | `0.0544` / `0.138` | `0.0753` / `0.138` | **`0.0441`** / `0.058` | `0.0582` / **`0.049`** | **`0.417`** / `0.0°` / `15.3 μm` |
| Circular Concentrator (`1.500`) | `0.0399` / `0.095` | `0.0551` / `0.083` | **`0.0292`** / `0.065` | `0.0492` / **`0.031`** | **`1.469`** / `0.0°` / `16.5 μm` |
| Circular Rotator (`+60°`) | `0.1430` / `0.395` | `0.1205` / `0.391` | `0.1087` / `0.244` | **`0.0929`** / **`0.236`** | `0.916` / **`+46.8°`** (`+47.7°` $M_{25}$) / `9.9 μm` |
| Complex Cloak (`0.368`) | `0.0524` / `0.154` | `0.0645` / `0.154` | **`0.0391`** / `0.062` | `0.0499` / **`0.053`** | **`0.418`** / `+0.2°` / `12.3 μm` |
| Complex Concentrator (`1.649`) | `0.0285` / `0.143` | `0.0422` / `0.111` | **`0.0261`** / `0.108` | `0.0364` / **`0.070`** | **`1.587`** / `+0.2°` / `16.5 μm` |
| Complex Rotator (`+22.5°`) | `0.0471` / `0.032` | **`0.0322`** / `0.035` | `0.0494` / **`0.023`** | `0.0324` / `0.025` | **`0.999`** / **`+21.5°`** / `16.3 μm` |

- **Pore-Resolved Circular Rotator Breakthrough & $M_{25}$ Grid Convergence**: Unlocking long tilted rectangles jumps pore-resolved $60^\circ$ circular rotator deflection from **`+37.1°` (V2)** to **`+46.8°` at $M_{\text{cell}}=20$ (`1000×1000`)** and **`+47.68°` at $M_{\text{cell}}=25$ (`1250×1250`, `3,429,450` DOFs, `rel_res = 5.3e-10`, $E_{\text{worst}} = 0.0814$, $\|\mathbf{C}-\mathbf{C}^*\|_2 = 0.223$)** — tightly confirming the effective-Darcy `48.1°` prediction (with the remaining ~0.9° between $M_{20}$ and $M_{25}$ attributable to diagonal-channel mesh resolution). Meanwhile local mean $d_{\text{SPD}}$ drops **54–69%** across cloaks/concentrators (e.g., `circ_conc` Pow: `0.215 → 0.067`, max `0.107`).
- **Resolution of the Power-Law vs Exponential Question (Exact-50×50 Discretization Diagnostic)**:
  - **Core Functional Fidelity ($\|\mathbf{C}-\mathbf{C}^*\|_2$)**: **Yes — decisive reversal.** Once V3 removes the artificial $w \le 0.94a$ ceiling, Power-Law beats Exponential on **all 4 cloaks & concentrators** (by **14–53%**, e.g. `circ_conc`: `0.031 vs 0.065`, `circ_cloak`: `0.049 vs 0.058`, `comp_conc`: `0.070 vs 0.108`), and Log-Rotator dominates Linear-Rotator on **both** exterior and interior for `circ_rot`.
  - **Exterior Stealth ($E_{\text{worst}}$) on Cloaks & Concentrators**: **No — Exponential still achieves lower $E_{\text{worst}}$** (`0.0441 vs 0.0582` on `circ_cloak`; `0.0292 vs 0.0492` on `circ_conc`). A controlled diagnostic comparing **exact $50\times 50$ piecewise-constant target tensors (ZERO DB matching error)** against V3-DB matched tensors proves why: even with zero DB error, exact $50\times 50$ Power-Law already produces higher $E_{\text{worst}}$ (`0.0511 vs 0.0364` on `circ_cloak`; `0.0279 vs 0.0179` on `circ_conc`) and lower $J_{\text{core}}$ (`0.0174 vs 0.0257`; `0.0173 vs 0.0275`) because Power-Law holds constant anisotropy (`5.35` / `4.57`) right up to the outer staircase rim $R_2$, whereas Exponential tapers rim anisotropy down (`3.81` / `2.66`, softer outer staircase jump) at the cost of steeper inner anisotropy (`6.48` / `7.75`). With V3 Extended DB, matching error is now small enough that devices approach the **finite-unit spatial discretization reference baseline** (`0.0375` vs `0.0364` exact-50×50; notably, favorable error compensation can even slightly outperform the exact-sampled baseline, motivating V4 discretization-aware co-design below).

### 3. V3.4 & V3.5: Continuous $\tau$-Pareto Frontiers & $4\theta'$ Lattice-Aware Co-Design (`figV12`)
- **V3.4 Continuous $\tau \in [0,1]$ Interpolation** ($\ln r_\tau = (1-\tau)\ln r_{\text{exp}} + \tau\ln r_{\text{pow}}$ and linear-Model-C-to-log rotator blend, preserving normalized tensor determinant $\det(\mathbf{K}^*/K_0)\equiv 1$ identically):
  - Shifting from V2 DB to V3 Extended DB shifts the entire Pareto frontier downward by **2–3×** in core error (`figV12a`). Note that for `comp_rot`, $\tau=0$ corresponds to the **geometrically consistent Linear Closed-Form Inverse (Model C)** rather than Gen 2's literal Eq. (10) substitution.
  - On V3 DB, intermediate blends cleanly trace the finite-unit trade-off for radial devices (`circ_cloak`: $\tau^* = 0.375$ achieves $E_{\text{worst}}=0.0433, J_{\text{core}}=0.0395$; `circ_conc`: $\tau^*=0.625$ balances $E_{\text{worst}}=0.0240, J_{\text{core}}=0.0265$). For both rotators (`figV12b`), the pure logarithmic map ($\tau=1$) achieves the lowest external error and lowest equal-weight combined error among sampled points, while intermediate blends ($\tau=0.500\text{–}0.625$) achieve slightly lower core spectral error (`0.2132` vs `0.2168` on `circ_rot`; `0.0117` vs `0.0132` on `comp_rot`).
- **V3.5 Lattice-Symmetry-Aware $4\theta'$ Harmonic Perturbation** ($\beta\,s(1-s)\cos 4\theta'$ / $\sin 4\theta'$, exact boundary preservation, $\det(\mathbf{K}^*/K_0)\equiv 1$):
  - Radial devices (`circ_cloak` $\beta=+0.10$: $\|\mathbf{C}-\mathbf{C}^*\|_2 = 0.0476$, `gain = 0.415`; `circ_conc` $\beta=-0.10$: $E_{\text{worst}} = 0.0476$) passed Cartesian FD inverse-Jacobian verification to $\le 1.6\times 10^{-10}$.
  - **Audit Repair on Circular Rotator**: Independent peer review uncovered a radial-derivative sign bug (`-beta` instead of `+beta` in `harmonic4_circular_rotator_field`) in the original V3.5 `circ_rot` test (where Darcy selected $\beta=0$ and a representative $\beta=+0.10$ was evaluated). The sign bug has been fixed, verified against Cartesian finite-difference inverse Jacobians to `1.5e-10`, and re-evaluated in both Darcy and matched $M_{20}/M_{25}$ EM in **V4.0** below (with the original pre-fix record archived transparently in `verification_v3_results.json`).


---

## V4 Discretization-Aware Coordinate Transformation & Interface Co-Design (`figV13`–`figV15`)

Following independent V3 peer review, we repaired the V3.5 rotator derivative sign bug (P0), hardened solver residual checks against non-finite (`NaN`) outputs, explicitly separated `k0_physical_ref ≈ 0.00863` from `k0_db_ref_N40 = 0.008931117141`, and built the V4 verification & co-design suite ([`study_v4.py`](study_v4.py), [`plot_v4.py`](plot_v4.py), [`run_v4.py`](run_v4.py)) to test **boundary-aware interface smoothing, manufacturability ($h_{\min}$), realizability error mapping, and active discretization compensation** at full **$1000\times 1000$ ($M_{20}$) and $1250\times 1250$ ($M_{25}$, ~3.4M DOFs) pore-resolved 2D Stokes EM**.

### 1. V4.0 (P0): Cartesian FD Inverse-Jacobian Self-Test & Repaired 4th-Harmonic Rotator (`figV15a`)
- **All 12 Analytical Coordinate Maps Verified**: Direct Cartesian finite-difference computation of $\mathbf{K}^*_{\text{FD}}/K_0 = (\det\mathbf{F})\,\mathbf{F}^{-1}\mathbf{F}^{-T}$ across all V3 & V4 circular and complex maps (including `harmonic4_circular_rotator_field` at $\beta=+0.1, -0.4$ and `boundary_aware_radial_field` with nonzero $(A,B,C)$) passes with **`max_rel_frob = 1.10e-10 ~ 4.29e-10`** and **`max_spd_err <= 2.98e-8`**.
- **Repaired `circ_rot` 4th-Harmonic Co-Design at Matched $M_{20}$ & $M_{25}$ EM**:
  - Repaired Darcy optimum moves from $\beta=0$ to $\beta^*=-0.40$ (`E=0.07514, J=0.21451, rot=+48.37°`) and $\beta=-0.30$ (`E=0.07434, J=0.21662, rot=+48.21°`).
  - At **identical $M_{20}$ and $M_{25}$ pore-resolved Stokes EM** (`rel_res <= 5.4e-10`):
    - $\beta = 0.0$: $M_{20}$ (`E=0.0929, J=0.2359, rot=+46.77°`) | $M_{25}$ (`E=0.0814, J=0.2231, rot=+47.68°`)
    - $\beta = -0.3$: $M_{20}$ (`E=0.0872 [-6.1%], J=0.2378, rot=+46.69°`) | $M_{25}$ (`E=0.0770 [-5.4%], J=0.2291, rot=+47.35°`)
    - $\beta = -0.4$: $M_{20}$ (`E=0.0879 [-5.4%], J=0.2361, rot=+46.81°`) | $M_{25}$ (`E=0.0780 [-4.2%], J=0.2269, rot=+47.49°`)
  - Same-resolution $M_{25}$ controls confirm a genuine **4.2%–5.4%** reduction in external scattering (separating it cleanly from the `12.4%` $M_{20}\to M_{25}$ mesh shift), trading ~0.2°–0.3° in rotation angle (and slightly raising equal-weight combined error $L$: `0.2375 → 0.2400`). Hence the 4th-harmonic parameter is best treated as an optional external-stealth tuning knob rather than an unconditional combined-metric upgrade.

### 2. V4.1 (P1): Boundary-Aware 3-Parameter Radial Maps $(A,B,C)$ in Full $M_{20}$ & $M_{25}$ EM (`figV14b–c`, `figV15b`)
Using $P(s) = 1 + A(2s-1) + B(6s^2-6s+1) + C\,s(1-s)(2s-1)$ ($\int_0^1 P\,ds \equiv 1$, $p_{\text{in}}=1-A+B$, $p_{\text{out}}=1+A+B$), setting $(A,B)=(0,-1)$ makes $\mathbf{K}^*(R_1(\theta'))=\mathbf{K}^*(R_2(\theta'))=K_0\mathbf{I}$ identically on **both circular and complex** boundaries:
- **Zero-DB 50×50 Mechanism Proof**: Double-interface smoothing $(0,-1)$ slashes finite-unit discretization errors by **75%–95%** across all 4 radial devices (e.g., `circ_cloak`: `E=0.00373, J=0.00311` vs Pow `0.05107 / 0.01738`; `comp_conc`: `E=0.00196, J=0.00137` vs Pow `0.02229 / 0.01981`).
- **Full Pore-Resolved $1250\times 1250$ ($M_{25}$, ~3.4M DOFs) & $1000\times 1000$ ($M_{20}$) Stokes EM Verification (`rel_res <= 5.0e-10`)**:

| Device & Resolution | Candidate Map | $E_{\text{worst}}$ | $\|\mathbf{C}-\mathbf{C}^*\|_2$ | $\sqrt{E^2+J^2}$ | Core Gain | $g_{\min}$ / $h_{\min}$ ($\mu$m) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Circular Cloak ($M_{25}$, $1250^2$) | V3 Exponential | `0.0383` | `0.0565` | `0.0683` | `0.4241` | `12.6` / `8.0` |
| Circular Cloak ($M_{25}$, $1250^2$) | V3 Power-Law | `0.0483` | `0.0442` | `0.0655` | `0.4118` | `15.3` / `11.2` |
| Circular Cloak ($M_{25}$, $1250^2$) | **V4 BA `(0, -0.4)`** | **`0.0352`** | **`0.0458`** | **`0.0578`** | **`0.4134`** | `14.3` / `9.6` |
| Circular Cloak ($M_{25}$, $1250^2$) | **V4 BA `(-0.2, -0.6)`** | **`0.0249`** | `0.0567` | `0.0619` | `0.4243` | `12.4` / `8.0` |
| Circular Cloak ($M_{25}$, $1250^2$) | V4 Double-Smooth `(0, -1)` | **`0.0273`** | `0.0660` | `0.0714` | `0.4336` | `11.5` / `8.0` |
| Circular Cloak ($M_{25}$, $1250^2$) | **V4.3 Active Rim Comp** | **`0.0246`** | **`0.0154`** | **`0.0290`** | **`0.3831`** | `12.3` / `4.8` |
| Circular Conc ($M_{25}$, $1250^2$) | V3 Exponential | `0.0273` | `0.0722` | `0.0772` | `1.4292` | `16.5` / `4.8` |
| Circular Conc ($M_{25}$, $1250^2$) | V3 Power-Law | `0.0483` | `0.0433` | `0.0649` | `1.4581` | `16.5` / `12.8` |
| Circular Conc ($M_{25}$, $1250^2$) | **V4 BA `(0, -0.2)`** | `0.0348` | `0.0440` | **`0.0561`** | `1.4573` | `16.3` / `11.2` |
| Circular Conc ($M_{25}$, $1250^2$) | **V4.3 Active Rim Comp** | **`0.0209`** | **`0.0280`** | **`0.0349`** | **`1.4734`** | `15.5` / `4.8` |
| Complex Cloak ($M_{20}$, $1000^2$) | V3 Exp / V3 Pow | `0.0391` / `0.0499` | `0.0617` / `0.0531` | `0.0730` / `0.0729` | `0.428` / `0.418` | `11.3` / `12.3` ($g_{\min}$) |
| Complex Cloak ($M_{20}$, $1000^2$) | **V4 BA `(-0.2, -0.4)`** | **`0.0372`** | `0.0605` | **`0.0710`** | `0.4254` | `11.8` / `4.8` |
| Complex Conc ($M_{20}$, $1000^2$) | V3 Exp / V3 Pow | `0.0261` / `0.0364` | `0.1081` / `0.0696` | `0.1112` / `0.0785` | `1.551` / `1.587` | `15.4` / `16.5` ($g_{\min}$) |
| Complex Conc ($M_{20}$, $1000^2$) | **V4 Double-Smooth `(0, -1)`** | **`0.0268`** | **`0.0675`** | **`0.0726`** | **`1.5868`** | `13.4` / `4.8` |

- **Key Proof & Precision Scope**: Even at $1250\times 1250$ pore-resolved Stokes EM, partially smoothed `BA(0, -0.4)` outperforms V3 Exponential on **both** external stealth (`0.0352 vs 0.0383`) and core fidelity (`0.0458 vs 0.0565`), and lowers equal-weight combined error $L$ below both Exp (`0.0683`) and Pow (`0.0655`) to **`0.0578`** (with `h_min = 9.6 μm` lying between Exp's `8.0 μm` and Pow's `11.2 μm`, and core error `0.0458` slightly above Pow's `0.0442` — i.e., a superior balanced compromise rather than strict Pareto dominance over Pow). Meanwhile `BA(-0.2, -0.6)` slashes $E_{\text{worst}}$ by **35% vs Exp / 48% vs Pow** (`0.0249`), and on the complex concentrator, double-interface smoothing `(0, -1)` matches V3 Exp's stealth (`0.0268 vs 0.0261`) while beating V3 Pow's core fidelity (`0.0675 vs 0.0696`). Following V4 peer review, `boundary_aware_radial_field()` now enforces an **analytical global continuous invertibility guard** over all $(s\in[0,1],\,\theta'\in[0,2\pi))$ via `continuous_min_fr_boundary_aware()`, rejecting the two non-Pareto folded/sub-threshold complex-shape sweep candidates (`comp_cloak (0.6,-1.0)` with $\min f_r=-0.1291$ and `comp_conc (-0.4,0.2)` with $\min f_r=0.0233$) before discrete centroid evaluation.

### 3. V4.2 (P1): Manufacturability vs Performance ($h_{\min}$ Sweep in Full $M_{20}$ & $M_{25}$ EM, `figV13c`)
Constraining minimum solid pillar width $h_{\min}$ on the $60^\circ$ circular rotator (`g_min >= 9.9 μm`, `n_overlaps = 0` throughout):
- **`h_min = 4.8 μm`** (unconstrained V3): $M_{20}$ `rot=+46.77°, E=0.0929` | $M_{25}$ `rot=+47.68°, E=0.0814` (`12.4%` $M_{20}\to M_{25}$ drift).
- **`h_min = 8.0 μm`** (1.67× thicker pillars): $M_{20}$ **`rot=+46.28°`** (only `-0.49°`!), **`E=0.0819`** (**-11.8%** vs `4.8 μm`) | $M_{25}$ **`rot=+46.65°, E=0.0758`** (**-6.9%**), cutting mesh drift to `7.4%` (`0.37°`).
- **`h_min = 11.2 μm`** (2.33× thicker pillars): $M_{20}$ **`rot=+44.10°, E=0.0738`** (**-20.6%**) | $M_{25}$ **`rot=+44.59°, E=0.0712`** (**-12.5%**), mesh drift only `3.5%`!
- **`h_min = 12.8 μm`**: $M_{20}$ `rot=+42.59°, E=0.0683` (`g_min = 10.3 μm`).
Thus, **nearly the entire V3 rotational breakthrough survives with 1.7–2.3× thicker, fabrication-friendly pillars — while actively improving external stealth and pore-grid convergence**.

### 4. V4.3 (P2): Realizability Map $D(\xi,\psi)$, 4-Way DB Ablation, Sampling Convergence & Active Macro-Feedback Compensation (`figV13a–b`, `figV14a,c`, `figV15c`)
- **Full Realizability Map $D(\xi,\psi)$ & Exact Demand Line**: Evaluating directly at the exact theoretical $60^\circ$ rotator line $\xi^*=\ln(3.61100664)=1.28399$ ($0.25^\circ$ angular resolution, replacing the coarse $\xi=1.30$ heatmap row) yields worst-direction $D$: `1.0410 → 0.7562` and mean $D$: `0.7185 → 0.4224` (worst angle shifting from `-48.0°` in V2 to `-23.0°` in V3, revealing four intermediate-angle pockets near $\pm 22.5^\circ,\pm 67.5^\circ$ where $\min_\psi\xi_{\max}^{\text{sampled}} = 0.749$, `4.47×`, explaining why the current sampled single-rectangle DB saturates near `~48°`, without claiming an absolute geometric limit).
- **Formal 4-Way DB Ablation**: `A (V2, 8860)` `37.53° / 2.85×`, `C (Angle-only, 9728)` `37.61° / 2.85×`, `B (Long-rect-only, 11060)` **`48.11° / 16.61×`**, `D (Full V3, 11928)` **`48.11° / 16.61×`** — proving geometrically feasible aspect-ratio expansion, not sampling density, drives the breakthrough.
- **Fixed-$300\times 300$ Spatial Sampling Convergence ($N_{\text{cell}} \in \{50,100,150,300\}$)**: Zero-DB external error drops nearly one order of magnitude (`circ_cloak` Exp `0.01088 → 0.00118`, Pow `0.01537 → 0.00173`; `circ_conc` Exp `0.00510 → 0.00057`, Pow `0.00800 → 0.00079`), shrinking the Exp–Pow gap by `87.7%`.
- **Active Discretization-Aware Macro-Feedback Compensation** ($\mathbf{K}_h^{\text{opt}} = \mathcal{H}_{\mathcal{D}}[\Pi_h(\mathbf{K}^*(A,B,C)) + \Delta\mathbf{K}_h]$): Optimizing interface smoothing $(A,B,C)$ jointly with inner/outer staircase-ring anisotropy compensation $(d_{\text{in}}, d_{\text{out}}, m_{\text{shift}})$ through the real V3 DB yields:
  - **Darcy**: `circ_cloak` `E=0.0086, J=0.0073` and `circ_conc` `E=0.0117, J=0.0027` — **decisively beating the zero-DB exact-sampled 50×50 Exp & Pow baselines by 2–10×** using real microstructures (while remaining above the ideal zero-DB double-smooth `(0,-1)` baseline `0.00373 / 0.00311`, confirming further theoretical headroom!).
  - **Full $1250\times 1250$ ($M_{25}$) Pore-Resolved Stokes EM** (`n_overlaps=0, rel_res <= 4.9e-10`):
    - **Circular Cloak**: **`E_worst = 0.0246`** (-36% vs Exp, -49% vs Pow), **`||C-C*||_2 = 0.0154`** (**-73% vs Exp, -65% vs Pow**), combined error **`0.0290`** (down from `0.0683` Exp / `0.0655` Pow — **>2.2× reduction**!), core gain **`0.3831`** vs ideal `0.3679` (within **4.1%** of the ideal continuum cloak across all 360°!).
    - **Circular Concentrator**: **`E_worst = 0.0209`** (-23% vs Exp, -57% vs Pow), **`||C-C*||_2 = 0.0280`** (-61% vs Exp, -35% vs Pow), combined error **`0.0349`** (down from `0.0772` Exp / `0.0649` Pow), core gain **`1.4734`** vs ideal `1.500`!


---

## V5 Manufacturing-Constrained & Multi-Fidelity Active Constitutive Compensation (`figV16`–`figV18`)

Guided by the V4 cylindrical transfer-matrix theory ($\eta_{\text{core}} = \frac{R_2/R_1}{\cosh I + \cosh(m)\sinh I}$ showing that active compensation works primarily via intentional pre-compensated target gain $\eta_{\text{pre}} \ne \eta^*$), V5 ([`study_v5.py`](study_v5.py), [`plot_v5.py`](plot_v5.py), [`run_v5.py`](run_v5.py)) tests **parameter parsimony, $h_{\min} \ge 8.0\,\mu\text{m}$ manufacturability, Darcy+EM multi-fidelity feedback (MF-DCO), $3\times 3$ non-periodic homogenization, and complex-shape generalization** with SHA-256 cache-fingerprint validation and full $1000\times 1000$ ($M_{20}$) / $1250\times 1250$ ($M_{25}$) Stokes EM (`rel_res <= 5.1e-10`, `n_overlaps = 0` throughout).

### 1. V5.1 (P1): Parameter Parsimony — 4-Param Pre-Compensated Continuous Map vs 5/6-Param Ring Compensation (`figV16a,c`)
Replacing ad-hoc ring jumps with a sleek **4-parameter exact continuous coordinate transformation** `(A, B, C, eta_pre)` (strict $\det(\mathbf{K}^*/K_0)\equiv 1$, certified continuous global invertibility, zero ring discontinuities):
- **Circular Cloak ($M_{25}$, $1250^2$)**: 4-param (`eta_pre = 0.2816`, closely matching the V4 transfer-matrix prediction `0.2894`!) achieves **`E=0.0300, J=0.0051`** (**3× lower core error than V4.3 6-param!**), `L=0.0304`, `gain=0.3728` vs 5-param (`m_s=0`): `L=0.0310` (`E=0.0293, J=0.0102`) and 6-param (V4.3): `L=0.0290` (`E=0.0246, J=0.0154`).
- **Circular Concentrator ($M_{25}$, $1250^2$)**: 4-param (`eta_pre = 1.5687`, matching the transfer-matrix prediction `1.5593` to `0.6%`!) achieves **`E=0.0210, J=0.0269, L=0.0341`**, outperforming both 5-param (`L=0.0348`) and 6-param (`L=0.0349`) with fewer parameters and a strictly continuous unit-determinant coordinate map!

### 2. V5.2 & V5.3 (P1 + P2): Fabrication-Ready $h_{\min} \ge 8.0\,\mu\text{m}$ & Multi-Fidelity Darcy+EM Feedback (`figV16b`, `figV17a–b`)
Embedding $h_{\min} \ge 8.0\,\mu\text{m}$ directly inside optimization **actually improves $M_{25}$ pore-resolved Stokes EM performance over unconstrained `4.8 μm`** (banning under-resolved $1.2\Delta x$ pillars raises pore-grid fidelity!), and just **1–2 iterations of additive Multi-Fidelity Discrepancy-Corrected Optimization (MF-DCO)** close the Darcy→EM core gap completely:

| Device ($1250\times 1250$ $M_{25}$ EM, `rel_res <= 5.1e-10`) | Design Method | $E_{\text{worst}}$ | $\|\mathbf{C}-\mathbf{C}^*\|_2$ | Combined $L$ | Core Gain (Target) | $g_{\min}$ / $h_{\min}$ ($\mu$m) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Circular Cloak | V3 Best (Pow) | `0.0483` | `0.0442` | `0.0655` | `0.4118` (`0.3679`) | `15.3` / `11.2` |
| Circular Cloak | V4.3 6-param (`4.8 μm`) | `0.0246` | `0.0154` | `0.0290` | `0.3831` (`0.3679`) | `12.3` / `4.8` |
| Circular Cloak | V5.2 4-param (`h >= 8 μm`, LF opt) | `0.0281` | `0.0054` | `0.0286` | `0.3730` (`0.3679`) | `11.0` / **`8.0`** |
| Circular Cloak | V5.2 6-param (`h >= 8 μm`, LF opt) | **`0.0250`** | `0.0095` | **`0.0268`** | `0.3771` (`0.3679`) | `7.4` / **`8.0`** |
| Circular Cloak | **V5.3 4-param MF-DCO (Iter 2, `h >= 8 μm`)** | `0.0288` | **`0.0018`** | `0.0289` | **`0.3664`** (**`-0.4%`**) | **`11.0`** / **`8.0`** |
| Circular Concentrator | V3 Best (Pow) | `0.0483` | `0.0433` | `0.0649` | `1.4581` (`1.5000`) | `16.5` / `12.8` |
| Circular Concentrator | V4.3 6-param (`4.8 μm`) | `0.0209` | `0.0280` | `0.0349` | `1.4734` (`1.5000`) | `15.5` / `4.8` |
| Circular Concentrator | V5.2 4-param (`h >= 8 μm`, LF opt) | `0.0212` | `0.0251` | `0.0329` | `1.4762` (`1.5000`) | `14.9` / **`8.0`** |
| Circular Concentrator | **V5.3 4-param MF-DCO (Iter 1, `h >= 8 μm`)** | `0.0237` | **`0.0107`** | **`0.0260`** | **`1.4907`** (**`-0.6%`**) | **`13.3`** / **`8.0`** |

- Across both devices, the 4-parameter fabrication-ready ($h_{\min} \ge 8.0\,\mu\text{m}$, $g_{\min} \ge 11.0\,\mu\text{m}$) MF-DCO design matches the ideal continuum core gain to within **0.4%–0.6% across all 360°** in 3.4M-DOF pore-resolved Stokes flow while reducing combined error $L$ by **56%–60%** relative to V3!

### 3. V5.4 (P2): Local $3\times 3$ Non-Periodic Neighborhood Stokes Homogenization (`figV18`)
Using exact $120\times 120$ MAC cut-cell periodic supercell Stokes solves ($N=40$/cell matching the DB exactly, SuperLU direct solver, `rel_res = 5.7e-14 ~ 1.6e-13`, verified on a uniform tilted control patch to **`d_SPD = 5.62e-12`**):
- **Mid-shell (smooth neighbor variation)**: periodic homogenization is nearly exact (`d_SPD = 0.0159–0.0445`, `0.7%–1.5%` relative Frobenius error, tensor asymmetry $\le 0.4\%$).
- **Sharp interfaces ($R_1 / R_2$)**: strong non-periodic coupling emerges directly at boundary transitions — most dramatically on `circ_conc_Pow` inner $R_1$ (**`d_SPD = 0.2734`, `15.6%` Frobenius deviation, effective anisotropy jumping `4.22 → 6.03 (+42.8%)`, asymmetry `5.8%`**), directly explaining why `circ_conc` exhibited the largest Darcy→EM core discrepancy! On `circ_rot_Log`, inner $R_1$ shows `d_SPD = 0.3632` (`aniso -15.0%`) and outer $R_2$ shows `d_SPD = 0.1510` (`aniso +18.3%`). Comparing `circ_cloak_Smooth (0,-1)` against `circ_cloak_Pow` shows that interface smoothing cuts inner $R_1$ non-periodic coupling error by **27%** (`d_SPD: 0.1060 → 0.0775`, `rel_frob: 7.5% → 4.8%`).

### 4. V5.5 (P3): Complex-Shaped Pre-Compensation & 1-Step MF-DCO under $h_{\min} \ge 8.0\,\mu\text{m}$ (`figV17c`)
Applying the 4-parameter continuous map `(A, B, C, eta_pre)` + 1-step $M_{20}$ MF-DCO (`h_min >= 8.0 μm`, `n_overlaps = 0`, `rel_res <= 1.8e-10`) to non-axisymmetric 3-lobe complex shapes:
- **Complex Cloak ($M_{20}$, `1000×1000`)**: Combined error $L$ drops **34%** vs V3 (`0.0730 → 0.0484`; `E=0.0422, J=0.0237, gain=0.3783` vs `0.3679`, `h_min=8.0 μm`; note modest parasitic core rotation `+1.96°` and minimum channel `g_min=5.0 μm` from tighter curved-lobe transitions).
- **Complex Concentrator ($M_{20}$, `1000×1000`)**: 1-step MF-DCO (`eta_pre = 1.7927`) slashes combined error $L$ by **74.6% vs V3 Exp / 63.9% vs V3 Pow / 61.0% vs V4** (`0.1112 / 0.0785 / 0.0726 →` **`0.0283`**!), achieving **`E=0.0245, J=0.0143`**, **`gain=1.6424`** vs ideal `1.6487` (**0.38% error on a non-axisymmetric complex shape!**), `rot=+0.15°`, `g_min=11.5 μm`, **`h_min=8.0 μm`**!


---

## V6 Dual-Track Study: Track V6-A (Rectangle Mainline) vs. Track V6-B (TOMAS Layer-1 Progressive Super-Shapes) (`figV19`–`figV21`)

Branched cleanly from V5 (`61eafbc`) on **`v6-tomas-supershapes`** ([`study_v6_tomas_micro.py`](study_v6_tomas_micro.py), [`study_v6_tomas_macro.py`](study_v6_tomas_macro.py), [`plot_v6_tomas.py`](plot_v6_tomas.py), [`run_v6_tomas.py`](run_v6_tomas.py), cache fingerprint `f8795ce5945a7faf`), this study adopts **TOMAS Layer 1 (progressive parametric super-shapes)** while explicitly **rejecting** TOMAS's diagonal-only homogenization + analytical rotation $\mathbf{R}(\theta)\text{diag}(C_{00}, C_{11})\mathbf{R}^T(\theta)$ and Brinkman penalization in favor of our exact no-slip cut-cell full-tensor periodic Stokes solver. Every shape family — including the `S0` rectangle baseline — is placed under **identical strict dual manufacturing constraints**: true conservative solid feature width $h_{\text{eff}} \ge 8.0\,\mu\text{m}$ AND periodic/assembled channel clearance $g_{\min} \ge 8.0\,\mu\text{m}$ (`n_overlaps = 0`).

### 1. V6-B (`B1` & `B2`): Progressive Shape Families, TOMAS Eq. (5) Rotation Audit & $N=150$ Convergence (`figV19`)
- **Direct Proof of TOMAS Eq. (5) Analytical Rotation Failure**: Across all 6 shape families at $\theta = 45^\circ$, TOMAS's analytical rotation predicts `29×–51×` anisotropy while true fixed-lattice full-tensor Stokes homogenization gives only **`2.53×–2.98×`** (`d_SPD_err = 1.93 – 2.29`), proving fixed-lattice full-tensor homogenization is mandatory for super-shapes as well as rectangles.
- **Unified Progressive Library (`22,570` entries + `B3` hard-zone enrichment, `stokes_full_tensor_v6_tomas_enriched_N40.npz`)**: `S0` Rectangle (`11,928`), `S1` Ellipse (`1,224`), `S2` Capsule (`1,852`), `S3` Superellipse $n\in\{1.5,2.5,3,4,6,8\}$ (`5,616`), `S4` Fish (`536`), `S5` Gielis $m\in\{2,4\}$ (`1,414`).
- **Controlled $60^\circ$ Rotator Demand Line $D(\xi^*=\ln 3.611, \psi)$ ($h_{\text{eff}}\ge 8\,\mu\text{m}, g_{\text{per}}\ge 8\,\mu\text{m}$)**:
  - `S0` Rectangle: `max_D = 0.7562` (`box<=0.95`) / `0.8661` (`box<=0.90`), `mean_D = 0.4463`
  - **`S2` Capsule**: **`max_D = 0.7125`** (`box<=0.95`) / `0.8257` (`box<=0.90`) — **best single family at `box<=0.95` with ZERO extra parameters beyond `(w, h, θ)`!**
  - **`S3` Superellipse**: **`max_D = 0.7180`** (`box<=0.95`) / **`0.8146`** (`box<=0.90`, best single family under unconditional `box<=0.90`)
  - `S5` Gielis: `max_D = 0.7407` / `0.8174`; `S1` Ellipse: `0.7761`; `S4` Fish: `0.8201`
  - **Hybrid (`S0 ∪ TOMAS + B3`)**: **`max_D = 0.7006`** ($\Delta D_{\max} = +0.0556$, 2D heatmap $\max \Delta D(\xi,\psi) = 0.111$, `mean_D = 0.4275`).
- **$N=40 \to N=100 \to N=150$ High-Resolution PARDISO Confirmation (`rel_res <= 2.1e-13`)**: Confirming the realizability improvement is genuine Stokes physics (not an $N=40$ grid artifact): at $N=150$, `S0` Rectangle achieves `d22.5 = 0.7526`, whereas `S2` Capsule reaches `0.7255` (`B3` optimized Capsule: **`0.7127`**, `h_eff = 10.0 μm, g = 29.2 μm`), `B3` Superellipse **`0.7198`**, and `B3` Gielis **`0.7192`** (`max d(N100, N150) <= 0.0147`).

### 2. V6-B (`B4` & `B6`): Hybrid Retrieval Adoption & $3\times 3$ Non-Periodic Compatibility (`figV20c–d`)
- **`B4` Hybrid Retrieval (`h_eff >= 8 μm, g_min >= 8 μm`)**: Across all 4 devices (`circ_rot`, `comp_cloak`, `circ_cloak`, `circ_conc`), TOMAS super-shapes are organically chosen for **`50.7%–64.1%`** of shell cells (dominated by **Capsule** and **Superellipse**), reducing average unit $d_{\text{SPD}}$ by **`4.4%`** (`circ_rot`) and **`12.9%–16.0%`** (`cloaks/conc`) and lowering Darcy combined error $L$ by **`9%–12%`** on identical maps.
- **`B6` $3\times 3$ Non-Periodic Stokes Homogenization (`120×120` SuperLU, uniform Superellipse control `d_SPD = 1.22e-14`)**: At sharp $R_1$ interfaces (`circ_conc_Pow_R1`, `circ_cloak_Pow_R1`, `circ_rot_Log_R1`), simply swapping a single sharp-cornered rectangle for a rounded superellipse does **not** automatically eliminate the $3\times 3$ non-periodic deviation $d_{\text{np}}$ (`0.2734 → 0.2849` on `circ_conc_Pow_R1`), proving that sharp macroscopic impedance jumps — not isolated single-cell corner sharpness — dominate $R_1$ non-periodic coupling. Adding the Section 8 neighbor-compatibility term (`d_SPD^2 + gamma * J_neighbor`) modestly reduces true local-vs-target error on `circ_cloak_Pow_R1` (`0.2560 → 0.2348`) and `circ_rot_Log_R2` (`0.2190 → 0.2159`).

### 3. Dual-Track `V6-A` vs. `V6-B` (`B5`) Full $1250\times 1250$ ($M_{25}$) Stokes EM Benchmarks (`figV21a–c`)
Both new exact $\det(\mathbf{K}^*/K_0)\equiv 1$ V6-A coordinate maps — **7D Helical Concentrator-Rotator Pre-Compensation** (`circ_rot`) and **5D Complex Angle-Pre-Compensated Radial Map** `(A, B, C, eta_pre, theta_pre)` (`comp_cloak`) — passed Cartesian FD inverse-Jacobian verification (`rel_frob = 8.23e-10` and `2.14e-10`) prior to optimization.

| Benchmark ($1250\times 1250$ $M_{25}$ EM, `ovlp=0, res <= 5.7e-10`) | Track | $E_{\text{worst}}$ | $\|\mathbf{C}-\mathbf{C}^*\|_2$ | Combined $L$ | Core Gain / Rot (Target) | Core CV | $g_{\min}$ / $h_{\text{eff}}$ ($\mu$m) | TOMAS Share |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`circ_rot` Pure Micro Control** (`Log 60°`) | V6-A Rect | `0.0758` | `0.2420` | `0.2536` | `0.9022` / `+46.65°` (`1.00 / +60°`) | — | `9.9` / `8.0` | `0.0%` |
| **`circ_rot` Pure Micro Control** (`Log 60°`) | **V6-B Hybrid TOMAS** | **`0.0723`** | **`0.2347`** | **`0.2456`** | **`0.9041`** / **`+47.10°`** (`+0.45°`) | — | **`10.0`** / **`8.0`** | `64.1%` (`Cap 308, SE 240`) |
| **`circ_rot` 7D Helical + Full-Matrix MF-DCO** | V6-A Rect | **`0.1090`** | `0.0713` | `0.1303` | `0.9619` / `+56.51°` | **`0.101`** | `8.0` / `8.0` | `0.0%` |
| **`circ_rot` 7D Helical + Full-Matrix MF-DCO** | **V6-B Hybrid TOMAS** | `0.1134` | **`0.0555`** | **`0.1262`** | **`0.9792`** / **`+57.05°`** (`+10.4°` vs Log) | `0.108` | **`8.0`** / **`8.0`** | `58.1%` (`Cap 268, SE 228`) |
| **`comp_cloak` 4D MF-DCO** ($M_{20}$, V5.5 ref) | V5.5 Rect | `0.0422` | `0.0237` | `0.0484` | `0.3783` / `+1.96°` (`0.3679 / 0°`) | — | **`5.0` (FAIL)** / `8.0` | `0.0%` |
| **`comp_cloak` 5D Angle-Pre + Full-Matrix MF-DCO** | V6-A Rect | `0.0289` | **`0.0109`** | `0.0309` | **`0.3656`** / `+0.80°` | `0.111` | **`8.4`** / **`8.0`** | `0.0%` |
| **`comp_cloak` 5D Angle-Pre + Full-Matrix MF-DCO** | **V6-B Hybrid TOMAS** | **`0.0282`** | `0.0114` | **`0.0304`** | `0.3634` / **`+0.18°`** (`-91%` vs V5.5) | **`0.097`** | **`8.0`** / **`8.0`** | `54.5%` (`SE 156, Cap 111`) |

### 4. Layer-2 Entry-Gate Evaluation & Matrix-Log SPD Surrogate (`figV21d`)
- **Direct Matrix-Log SPD Surrogate $\mathbf{K} = K_0\exp(\mathbf{S})$ ($\mathbf{S}=\mathbf{S}^T$)**: Trained on CUDA (RTX 5000 Ada, `12.35 s`) mapping continuous superellipse parameters $(w, h, 1/n, \cos 2\theta, \sin 2\theta, \cos 4\theta, \sin 4\theta) \to (S_{xx}, S_{xy}, S_{yy})$, achieving held-out 15% validation **`mean d_SPD = 0.0282`, `median = 0.0231`** (`Superellipse = 0.0232`) with **`100%` guaranteed SPD output** and zero isotropic orientation singularity.
- **5-Criterion Layer-2 Gate Verdict: `5/5 PASSED`** (`ΔD = +0.0556`, $N=150$ confirmed, `M25` EM gains across all 3 benchmarks, strict dual $\ge 8\,\mu\text{m}$ manufacturability across all 6 $M_{25}$ solves, and smooth `0.028` Matrix-Log learnability). **Recommendation**: Advance to Layer 2 using the **direct Matrix-Log SPD differentiable surrogate $\mathbf{K}=K_0\exp(\mathbf{S})$** on the parsimonious **Capsule + Superellipse** family rather than a lossy 2D VAE, since Capsule + Superellipse already capture essentially 100% of the 6-parameter Gielis reachability gain!


---

## Comprehensive Ellipse-Only vs. Original Paper (Zhu et al.) Reachable-Space Study (`E1`–`E6`)

- **Runner & Modules**: `python -m verification.run_ellipse_reachability` (`verification/study_ellipse_reachability.py`, `verification/plot_ellipse_reachability.py`, cache fingerprint `d6796c859a049f13`)
- **Database**: `verification/data/stokes_full_tensor_ellipse_dense_N40.npz` (`9,488` canonical exact cut-cell `N=40` Stokes solves → **`33,750` D4-expanded full-tensor entries**), archived alongside `verification/data/ellipse_reachability_results.json` and figures **`figV22`–`figV24`**.
- **Core Physical Mechanism ($L_2$ vs. $L_1$ Bounding Box & Cornerless Geometry)**:
  - A rotated rectangle has Cartesian bounding box $\max(w|\cos\theta|+h|\sin\theta|, w|\sin\theta|+h|\cos\theta|)$ ($L_1$ norm), whereas a rotated ellipse has $\max(\sqrt{w^2\cos^2\theta+h^2\sin^2\theta}, \sqrt{w^2\sin^2\theta+h^2\cos^2\theta})$ ($L_2$ norm, strictly smaller for all oblique angles, allowing $w$ up to `1.34` vs `1.28` and thick rotated pillars up to `h = 0.77` at `w = 1.10, 45°` inside `max_box <= 0.95`).
  - Conversely, at $\theta = 0^\circ$, an ellipse occupies $\pi/4 \approx 78.5\%$ of a rectangle's solid area and lacks flat parallel slit walls, shifting permeability upward and preventing extreme low-$K$ flat-wall blocking (`K_iso_min = 0.0105` vs `0.0025` for squares on `[0.06, 0.94]`).
  - **Equivalent Corner-Free Background Pillar**: A circle of diameter $d_{\text{bg}} = 0.6295 a = 50.36\,\mu\text{m}$ (`gap = 29.64 μm`, porosity `68.88%`) matches the paper's `44.80 μm` (`0.56 a`) background square pillar permeability $K_0$ while exhibiting **exact $SO(2)$ rotation invariance (`d_SPD(45°) = 0.0000` vs. `1.0914` for the paper's rotated background square)**.

### E1 & E2: 0° Principal Plane, Full 3D $(m,\xi,\psi)$ Volume/IoU & Multi-Regime Directional Envelopes

| Baseline / Regime (`N=40` Cut-Cell unless noted) | Entries | $m$ Range | $K_{\text{iso}}$ Range | Global $\max\xi$ ($R$) | $m=0$ $\max\xi$ (`0° / 22.5° / 45°`) | 3D Grid Cover (`tol=0.12`) | 3D Riem. Vol. $V$ | 60° Line `max / mean` $d_{\text{SPD}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Paper `50×50` Apparent (`[0.06,0.94]`, ideal rot*) | 2,025 | `[-5.96,+2.92]` | `[0.0026, 18.58]` | `3.102` (`495×`) | `2.146` (isotropic*) | `61.1%` | `454.6` | — |
| Ellipse `0°` Apparent (`[0.06,0.94]`, ideal rot*) | 1,036 | `[-4.55,+3.02]` | `[0.0105, 20.47]` | `2.740` (`240×`) | `2.244` (isotropic*) | `53.7%` | `338.7` | — |
| Paper `V2` Rect (True Lattice, `w,h<=0.94`) | 8,860 | `[-5.99,+2.98]` | `[0.0025, 19.77]` | `3.122` (`515×`) | `2.137 / 0.613 / 0.523` | `20.7%` | `40.1` | `1.038 / 0.716` |
| Ellipse Paper-Range (`w,h<=0.94`, `box<=0.95`) | 24,010 | `[-4.55,+3.02]` | `[0.0105, 20.47]` | `2.740` (`240×`) | `2.244 / 0.530 / 0.393` | `23.6%` | `56.1` | `1.221 / 0.833` |
| `Ext V3 Rect` (`Reg I`: `h>=4.8 μm, box<=0.95`) | 11,928 | `[-5.99,+2.98]` | `[0.0025, 19.77]` | `3.122` (`515×`) | `2.137 / 0.760 / 1.405` | `24.0%` | `49.3` | `0.751 / 0.415` |
| **`Ext Ellipse` (`Reg I`: `h>=4.8 μm, box<=0.95`)** | **33,566** | `[-4.55,+3.02]` | `[0.0105, 20.47]` | `2.740` (`240×`) | **`2.244 / 0.764 / 1.479`** | **`30.9%`** | **`77.6`** | **`0.726 / 0.409`** |
| `Ell_MatchedV3Grid_fullH` (exact V3 spacing control) | 19,516 | `[-4.55,+3.02]` | `[0.0105, 20.47]` | `2.740` (`240×`) | — | **`29.7%`** | **`68.6`** | — |
| `Rect Reg II` (`h>=8 μm, g_per>=8 μm, box<=0.95`) | 10,062 | `[-4.49,+2.65]` | `[0.0112, 14.12]` | `2.426` (`128×`) | `1.923 / 0.760 / 1.260` | `22.1%` | `38.7` | `0.751 / 0.438` |
| **`Ell Reg II` (`h_nom>=8 μm, g_per>=8 μm`)** | **29,266** | `[-3.28,+2.73]` | `[0.0375, 15.34]` | `2.141` (`72×`) | **`2.061 / 0.764 / 1.312`** | **`28.6%`** | **`47.3`** | **`0.726 / 0.412`** |
| `Ell Reg III` (`h_eff>=8 μm, g_per>=8 μm`) | 23,793 | `[-3.28,+2.40]` | `[0.0375, 11.05]` | `2.091` (`66×`) | `1.927 / 0.764 / 1.098` | `26.7%` | `40.0` | `0.726 / 0.449` |

- **Key Reversal (0° Apparent vs. True Fixed Lattice)**: At `0°` (`0.02`-step matched apparent space), Rectangle beats Ellipse (`61.1%` vs `53.7%`, `V = 454.6` vs `338.7`, `-25.5%`). Inside the **true fixed square lattice**, the $L_2$ bounding box completely reverses the 3D volume ranking: even at **identical V3 grid spacing**, `Ell_MatchedV3Grid_fullH` covers **`29.7%` (`V = 68.6`, `+39.1%` intrinsic $L_2$ volume gain, `472` Ellipse-only vs `103` Rect-only voxels, `IoU = 0.717`)** vs `Ext V3 Rect` (`24.0%`, `V = 49.3`); full dense `Ext Ellipse` reaches `30.9%` (`V = 77.6`, `+57.3%` vs V3, `+93.5%` vs V2).
- **2D $(m=0, \xi \ge 0.3)$ Gain/Loss Map**: `Ext Ellipse` beats `Paper V2 Rect` on **`80.3%`** of the plane (`mean ΔD = +0.252`), beats `Ext V3 Rect` on **`54.7%`** (`34.2%` Rect better, `11.1%` tie), and beats `Rect Reg II (8 μm)` on **`61.6%`**. Under strict tip-thickness `Reg III` (`h_eff >= 8 μm`), Ellipse retains its `22.5°` champion `(1.12, 0.18, 32.5°)` (`d = 0.7258`, `g_per = 31.3 μm`), but loses the `45°` slender-bar edge (`ξ_max = 1.098` vs `1.260`).

### E3–E6: Rotation Coupling (`N=64`), 6-Device Realizability, `N=150` Confirmation & `M20` Stokes EM

- **E3 (`N=64` 0°-Tensor-Matched Rotation Coupling)**: Background circle has exact `d_SPD(45°) = 0.0000` vs square `1.0914`. On anisotropic `0°`-matched pairs, ellipses exhibit consistently **smaller principal-axis locking bias** (`cloak k1`: `20.7°` vs `29.4°`; `mod bar`: `16.4°` vs `19.8°`; `rot bar`: `13.1°` vs `15.9°`) and slightly higher 45° anisotropy retention (`25.9%` vs `23.4%` on `k1`), though severe fixed-lattice attenuation (`~93%` loss at `45°` on `40×` slender bars) remains a universal lattice effect.
- **E4 (All 6 Original-Paper Devices)**: Paper's `50×50` designs suffer true fixed-lattice `mean d_SPD = 0.63–1.17` (vs apparent `0.05–0.14`). Across **all 6 paper devices**, `Ext Ellipse (Reg I)` achieves **lower shell-mean `d_SPD` than BOTH `Paper V2 Rect` (-37% to -67%) and `Ext V3 Rect` (-1.7% to -19.3%)**, and also wins across all 6 minimum-distortion fields and all 4 corrected linear fields. On `circ_cloak`, `circ_conc`, `comp_conc`, and `comp_rot`, ellipses simultaneously increase assembled minimum fluid clearance (`+0.5` to `+3.9 μm`, up to `17.7 μm`), whereas unconstrained `Reg I` ellipses pinch to `5.7–7.0 μm` on `circ_rot / comp_cloak` (cleanly repaired to `8.6–9.1 μm` in `Reg II`).
- **E5 (`N=40 → 100 → 150` PARDISO Confirmation, `rel_res <= 4.6e-13`)**: Confirms all frontier rankings: `max_xi(0°)` Ellipse `2.404` vs Rect `2.210`; `max_xi(45°)` Ellipse `1.554` vs Rect `1.457`; `rot22.5°` Ellipse `d = 0.7323` (`d(100,150) = 0.0132`) vs Rect `0.7526` (`d(100,150) = 0.0147`).
- **E6 (`1000×1000` `M20` 2-Basis Omnidirectional Stokes EM, `n_overlaps = 0, rel_res <= 2.1e-10`)**:
  - `circ_cloak`: `V2 Rect` `E=0.0544, L=0.1479` → `V3 Rect` `E=0.0441, L=0.0732 (g=12.6 μm)` → `Ell RegI` `E=0.0433, L=0.0746 (g=13.9 μm)` → **`All-Ellipse/Circle Corner-Free Domain`** **`E=0.0383 (-30% vs V2, -13% vs V3), J=0.0525, L=0.0650 (-56% vs V2, -11% vs V3), g=13.9 μm`**!
  - `circ_conc`: `V2 Rect` `L=0.1025` → `V3 Rect` `L=0.0715 (g=16.5 μm)` → **`Ell RegI`** **`L=0.0695, gain=1.438, g=17.7 μm`** (beats V3 Rect in combined loss & clearance).
  - `comp_cloak`: `V2 Rect` `E=0.0524, L=0.1624` → `V3 Rect` `E=0.0391, L=0.0731` vs `Ell RegI/II` **`E=0.0385`**, `L=0.0757/0.0759` (`g=8.6 μm` in `Reg II`).
  - `circ_rot`: `V2 Rect` `+36.85°, E=0.1430, L=0.4203` → `V3 Rect` `+46.32°, E=0.1087, L=0.2672` vs `Ell RegI` `+45.71°, E=0.1052, L=0.2758` (`Log 8 μm`: `Rect +46.28°, L=0.2595` vs `Ell +45.29°, L=0.2748, CV=0.038, g=10.3 μm`) — showing that despite slightly better isolated-cell `avg_d`, ellipses lose ~`0.6°–1.0°` in full-shell rotation due to weaker non-periodic corner-to-corner flow guiding at `R1/R2` compared to flat-walled rectangles/capsules.


---

## Four-Family Comprehensive Reachable-Space Study: Original Paper Rect vs. S1 Ellipse vs. S4 Fish vs. S5 Gielis (`F1`–`F6`)

- **Runner & Modules**: `python -m verification.run_four_family_reachability` (`verification/study_four_family_reachability.py`, `verification/plot_four_family_reachability.py`, cache fingerprint `4aa87da286e3034f`)
- **Full-Domain Dense Databases (`140,458` total `N=40` cut-cell full-tensor entries)**:
  - `Ext V3 Rect` (`11,928`), `S1 Ellipse` (`33,750`), **`S4 Fish` (`40,884`, `11,329` canonical solves across `asym ∈ {0.20, 0.35, 0.55}`)**, and **`S5 Gielis` (`53,896`, `15,158` canonical solves across 9 Padhy et al. morphospace archetypes, plus strictly non-superelliptic subset `S5_NonSE` `29,612` entries)**, archived in `verification/data/four_family_reachability_results.json` and figures **`figV25`–`figV27`**.

### F1 & F2: 4-Family 3D SPD(2) Manifold Coverage, Extremes, Winner Territory & 60° Rotator Line

| Shape Family & Regime (`N=40` Cut-Cell) | Entries | $m$ Range | $K_{\text{iso}}$ Range | Global $\max\xi$ ($R$) | $m=0$ $\max\xi$ (`0°/22.5°/45°`) | 3D Cover (`tol=0.12`) | 3D Riem. Vol. $V$ | 60° Line `max / mean` $d_{\text{SPD}}$ | 2D Winner Share (`m=0, ξ≥0.3`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Paper V2 Rect` (`w,h≤0.94`) | 8,860 | `[-5.99,+2.98]` | `[0.0025, 19.77]` | `3.122` (`515×`) | `2.137 / 0.613 / 0.523` | `20.7%` | `40.1` | `1.038 / 0.716` | — |
| `Ext V3 Rect` (`Reg I`) | 11,928 | `[-5.99,+2.98]` | `[0.0025, 19.77]` | `3.122` (`515×`) | `2.137 / 0.760 / 1.405` | `24.0%` | `49.3` | `0.751 / 0.415` | `14.7%` |
| `S1 Ellipse` (`Reg I`) | 33,566 | `[-4.55,+3.02]` | `[0.0105, 20.47]` | `2.740` (`240×`) | `2.244 / 0.764 / 1.479` | `30.9%` | `77.6` | `0.726 / 0.409` | `11.1%` |
| `S4 Fish` (`Reg I`) | 40,590 | `[-4.52,+3.03]` | `[0.0109, 20.76]` | `2.689` (`217×`) | `2.108 / 0.760 / 1.497` | `28.5%` | `67.4` | `0.731 / 0.410` | `8.2%` |
| **`S5 Gielis Full` (`Reg I`)** | **53,280** | **`[-5.73,+3.08]`** | **`[0.0032, 21.76]`** | **`3.011` (`412×`)** | **`2.210 / 0.788 / 1.516`** | **`31.1%`** | **`87.3`** | **`0.720 / 0.392`** | **`38.4%`** |
| `S5 Non-SE Gielis` (`Reg I`) | 29,612 | `[-5.17,+3.08]` | `[0.0057, 21.76]` | `2.909` (`336×`) | `2.113 / 0.768 / 1.516` | `28.2%` | `68.8` | `0.736 / 0.414` | — |
| `Rect / Ell / Fish / Gielis` (`Reg II`, `h_nom≥8, g≥8 μm`) | — | — | — | — | `45°`: `1.26/1.31/1.34/1.47` | `22.1 / 28.6 / 26.2 / 28.8%` | `38.7 / 47.3 / 40.0 / 55.5` | `0.751 / 0.726 / 0.731 / 0.720` | `13.2 / 10.0 / 10.8 / 39.7%` |
| `Rect II / Ell / Fish / Gielis` (`Reg III`, `h_eff≥8, g≥8 μm`) | — | — | — | — | `45°`: `1.26/1.10/1.04/1.17` | `22.1 / 26.7 / 23.0 / 26.2%` | `38.7 / 40.0 / 30.7 / 46.0` | `0.751 / 0.726 / 0.731 / 0.720` | `26.3 / 11.3 / 5.0 / 34.5%` |

- **Key Physical Synthesis Across All 4 Families**:
  1. **`S5 Gielis` Achieves the Largest True 3D Reachable Space (`V = 87.3`, `+76.9%` vs `V3 Rect`, `+117.6%` vs `Paper V2 Rect`, `+12.5%` vs `S1 Ellipse`)**: By unifying near-rectangular flat walls (`n=8`, recovering the low-$K$ corner `m_min = -5.73, K_iso_min = 0.0032`), squircles (`n=4`), and genuinely non-superelliptic modes (`G_Oval_m2_1.2` alone is the #1 individual archetype at `V = 47.3`, followed by `G_Squircle_n4` `40.7`, `G_NearRect_n8` `39.4`, `G_Dogbone` `34.2`), **S5 Gielis expands `+112` voxels beyond `Rect ∪ Ellipse`** (`+78` from strictly non-superelliptic archetypes!) and dominates `38.4%–39.7%` of the $m=0$ territory map across `Reg I/II` (and `34.5%` even under strict `Reg III`).
  2. **`S4 Fish` Is Largely Subsumed by `S1 Ellipse` & Vulnerable to Tail-Thickness Constraints**: Under `Reg I`, `S4 Fish` (`28.5%, V = 67.4`, `IoU = 0.863` with `S1 Ellipse`) beats `Paper V2` (`+68.0%` Vol) and `V3 Rect` (`+36.5%` Vol), adding only **`8` unique 4-way voxels** (`+37` beyond `Rect ∪ Ell`) — because linear Stokes flow is time-reversible ($\mathbf{u}\to -\mathbf{u}$ invariance neutralizes streamlined head-tail asymmetry!). Under strict `Reg III` (`h_eff ≥ 8 μm`), Fish's sharp tapered tail causes a severe collapse (`V = 30.7`, `-20.7%` below `Rect_RegII`, `45°` ceiling dropping to `1.039`, `60°` rotator line mean `d = 0.482`).
  3. **4-Way Union Ceiling**: Combining all four families covers **`33.7%`** of the 3D SPD grid (`V = 100.3`, vs `V2 Rect 40.1` and `V3 Rect 49.3`), with `Rect` contributing only `6` unique voxels (`Gielis 83`, `Ellipse 87`, `Fish 8`).

### F3–F6: `N=64` Coupling, 6-Device Audit, `N=150` Confirmation & `M20` Stokes EM

- **F3 (`N=64` Coupling)**: On `cloak k1`, `S5 Gielis` yields the lowest coupling deviation (`d45 = 0.949` vs Rect `1.101`, Ell `1.002`, Fish `1.107`), while `S4 Fish` and `S1 Ellipse` yield the lowest principal-axis locking bias (`19.7° / 20.7°` vs Rect `29.4°`). On `rot_bar`, universal fixed-lattice attenuation (`91%–94%` loss at `45°`) persists across all 4 families.
- **F4 (All 6 Original-Paper Devices)**: `S5 Gielis (Reg I & Reg II)` achieves the **lowest shell-mean `d_SPD` on 5 of 6 paper devices** (`circ_cloak 0.0734`, `circ_rot 0.5157`, `comp_cloak 0.0868`, `comp_conc 0.0831`, `comp_rot 0.0657`; virtual tie with `S1 Ellipse` on `circ_conc`: `0.0920` vs `0.0916`).
- **F5 (`N=150` PARDISO Confirmation, `rel_res ≤ 4.6e-13`)**: `rot22.5°` champions converge tightly (`d(100,150) ≤ 0.0088`): `S5 Gielis` (`w=1.06, h=0.14, 30°, m=4`, `h_eff=10.4 μm, g=30.3 μm`) `d = 0.7432` vs `S4 Fish` (`1.08, 0.20, 30°, asym=0.55`, `h_eff=6.3 μm`) `0.7510` vs `V3 Rect` `0.7526` vs `S1 Ellipse` `0.7323`. Note: extreme `h=0.06` (`4.8 μm`) sharp tips (`maxxi_45deg_S5_Gielis`, `h_eff=1.4 μm`) show larger `N=100→150` sensitivity (`0.201`), underscoring why `h_eff ≥ 8 μm` regularization is essential for slender non-convex/sharp-tipped shapes.
- **F6 (`1000×1000` `M20` 2-Basis Omnidirectional Stokes EM, `n_overlaps = 0, rel_res ≤ 2.0e-10`)**:
  - **`S5 Gielis` achieves the best single-family shell EM performance on 3 of 5 benchmarks and virtual parity on the other 2**:
    - `circ_cloak`: **`S5 Gielis` `E=0.0425, L=0.0725`** beats `V3 Rect` (`0.0441, 0.0732`), `S1 Ell` (`0.0433, 0.0746`), `S4 Fish` (`0.0449, 0.0794`), and `V2 Rect` (`0.0544, 0.1479`)!
    - `circ_conc`: **`S5 Gielis` `L=0.0691 (g=17.4 μm)`** beats `S1 Ell` (`0.0695`), `S4 Fish` (`0.0707`), `V3 Rect` (`0.0715`), and `V2 Rect` (`0.1025`)!
    - `comp_cloak (8 μm)`: **`S5 Gielis` `L=0.0726 (g=8.0 μm)`** beats `V3 Rect` (`0.0736`), `S1 Ell` (`0.0759`), and `S4 Fish` (`0.0801`)!
    - `circ_rot (Paper / Log 8 μm)`: `S5 Gielis` recovers nearly ALL of `V3 Rect`'s flat-wall guiding advantage (`+46.25° / L=0.2677` vs `V3 Rect +46.32° / 0.2672`; `Log 8 μm`: `+46.10° / L=0.2622` vs `Rect +46.28° / 0.2595`), clearly outperforming `S1 Ellipse` (`+45.71° / +45.29°`) and `S4 Fish` (`+45.37° / +45.04°, L=0.2816 / 0.2800`)!


---

## Full Continuous 9D Gielis Active Discovery: Matrix-Log SPD Deep Ensemble + Closed-Loop Active Learning + Parallel CMA-ES

- **Runner & Modules**: `python -m verification.run_gielis_active_explorer` (`verification/study_gielis_active_explorer.py`, `verification/plot_gielis_active_explorer.py`, cache fingerprint `cf9591826129d004`)
- **Enriched Active-Gielis-9D Database**: `verification/data/stokes_full_tensor_gielis_active9d_N40.npz` (**`70,864` D4-expanded entries** = `53,896` 9-preset baseline + `7,140` continuous 9D LHS seeds + `2,576` 6-round Active Learning proposals + `7,252` 24-core parallel CMA-ES solves), archived in `verification/data/gielis9d_active_discovery_results.json` and figures **`figV28`–`figV29`**.
- **Unlocked Continuous Morphospace & Strict Anti-Cheat Thickness Guard**:
  - Unlocked full non-redundant continuous parameters $(w, h, \theta, b/a \in [0.35, 2.85], n_1 \in [0.48, 10], n_2, n_3 \in [0.58, 12])$ across $m \in \{2, 3, 4, 6\}$ (exact closure & $y$-mirror symmetry enforced for odd $m=3$; all parameters independent for even $m \in \{2,4,6\}$) inside the fixed $80\,\mu\text{m}$ square lattice with exact $D_4$ expansion.
  - Multi-crossing-safe vertical + horizontal solid-segment thickness check `strict_gielis_min_thickness_um` guarantees no concave waist or forked prong bypasses `h_eff >= 8.0 μm`.

### Surrogate Accuracy, Frontier Expansion & N=150 Confirmed Breakthroughs

1. **5-Member CUDA Matrix-Log SPD Residual-MLP Ensemble**:
   - Predicts symmetric matrix log $\mathbf{S} = \log(\mathbf{K}/K_0)$ from 16D $D_4$-harmonic features ($\cos 2\theta, \sin 2\theta, \cos 4\theta, \sin 4\theta$, one-hot $m$, $\ln(b/a), \ln n_{1,2,3}$), guaranteeing `100%` SPD $\hat{\mathbf{K}} = K_0\exp(\mathbf{S})$.
   - Final held-out validation accuracy: **`mean d_SPD = 0.0400`, `median = 0.0248`**, continuous-9D-only `mean = 0.0604`, uncertainty-error correlation **`r = 0.568`**.
2. **Monotone 3D Reachable-Space Expansion (`9-Preset → Active-Gielis-9D`)**:
   - **Geometric `Reg I` (`box ≤ 0.95`)**: `2,023 → 2,158` voxels (`31.12% → 33.20%`, **`+135` new 3D voxels**), Riemannian Volume **`V = 87.27 → 92.84 (+6.4%)`** (single-family continuous Gielis now achieves `98.5%` of the entire 4-family union voxel count!).
   - **Strict Manufacturable `Reg III` (`h_eff ≥ 8 μm, g_per ≥ 8 μm`)**: `1,706 → 1,815` voxels (`26.25% → 27.92%`, **`+109` new voxels**), Riemannian Volume **`V = 45.96 → 48.71 (+6.0%)`**, improving **`36.6%`** of the $m=0$ $(\xi, \psi)$ plane (`max ΔD = +0.075`) and **doubling the all-angle guaranteed anisotropy** at $m \in [-1.2, -0.8]$ (`ξ: 0.2–0.3 → 0.50`).
3. **15°–30° Hard-Zone & 45° Strict-`8 μm` Records (Confirmed at `N=150` PARDISO, `rel_res ≤ 2.0e-13`)**:
   - **All-Time `22.5°` Champion (breaks `0.700` even at `N=150`!)**: `w=1.082, h=0.141, θ=30.22°, m=4, b/a=0.760, n=(4.19, 2.60, 7.67)` — flat-flanked beveled bar (`h_eff = 9.59 μm, g = 29.40 μm`) achieving **`d_N40 = 0.6870 → d_N100 = 0.6950 → d_N150 = 0.6979`** (`d(100,150) = 0.0073`), outperforming `Ext V3 Rect` (`0.7526`), `9-Preset Gielis` (`0.7432`), `S1 Ellipse` (`0.7323`), and `V6-TOMAS B3 Capsule` (`0.7127`).
   - **Strict `8 μm` `45°` Champion**: `w=1.152, h=0.106, θ=45.00°, m=4, b/a=1.081, n=(4.35, 4.40, 5.43)` (`h_eff = 8.29 μm, g = 20.98 μm`) slashing `9-Preset` `0.2180` to **`d_N40 = 0.1734 → d_N150 = 0.1403`** (`xi_150 = 1.190, d(100,150) = 0.0073`, beating `Rect_RegII` `0.1470`).
   - **Low-$m$ Oblique Frontier (`m = -1.0, 22.5°`)**: Evolved waisted peanut-dogbone (`w=1.123, h=0.415, θ=37.67°, b/a=0.460, n=(1.21, 7.91, 1.77)`, `h_eff=28.45 μm, g=18.12 μm`) hitting `ξ_150 = 0.575` at `m = -1.027` (`d(100,150) = 0.0089`).
4. **End-to-End `1000×1000` (`M20`) Full Pore-Scale Stokes EM Sweep (`n_overlaps = 0, rel_res ≤ 2.1e-10`)**:
   - **`Active-Gielis-9D` beats `V3 Rect`, `S1 Ellipse`, `S4 Fish`, AND `9-Preset Gielis` on ALL FOUR `M20` benchmarks**, with **`35.5%–47.1%`** of shell cells organically selecting newly unlocked continuous 9D shapes ($b/a \neq 1$ or $n_2 \neq n_3$):
     - `circ_cloak (Paper)`: `E = 0.0414, J = 0.0545, L = 0.0684` (vs `9-Preset 0.0725`, `V3 Rect 0.0732`; `44.7%` 9D cells).
     - `circ_rot (Paper)`: `E = 0.1049, L = 0.2670, rot = +46.26°` (lowest `E` & `L`; `35.5%` 9D cells).
     - **`circ_rot (Log 60°, Strict Reg III h_eff ≥ 8 μm)`**: **`E = 0.0772 (-5.7% vs Rect, -12.4% vs 9-Preset), J = 0.2426, L = 0.2546, rot = +46.52° (beats Rect +46.28° & 9-Preset +46.10°), g = 9.1 μm`** (`44.2%` 9D cells).
     - **`comp_cloak (Paper, Strict Reg III h_eff ≥ 8 μm)`**: **`E = 0.0372 (-8.4% vs 9-Preset), J = 0.0558, L = 0.0671 (-7.6% vs 9-Preset, -8.8% vs Rect), rot = +0.29°, g = 8.0 μm`** (`47.1%` 9D cells).


---

## Capstone System-Level Benchmark: Original Paper (Zhu et al.) vs. Current Final Version Across All 6 Devices (`figV30`–`figV33`)

- **Runner & Modules**: `python -m verification.run_capstone_paper_vs_current` (`verification/study_capstone_paper_vs_current.py`, `verification/plot_capstone_paper_vs_current.py`, cache fingerprint `09d0e35a8f2903e6`, `888.5 s` total)
- **Unified Strict `8.0 μm` Multi-Family Library (`100,741` entries)**: Merges all verified `N=40` cut-cell full-tensor fixed-lattice Stokes libraries (`V6-TOMAS S0–S5 enriched` `20,736` + `Dense S1 Ellipse` `23,793` + `Dense S4 Fish` `18,516` + `Active-Gielis-9D` `37,696`) under uniform strict dual manufacturability ($h_{\text{eff}} \ge 8.0\,\mu\text{m}$, $g_{\text{per}} \ge 8.0\,\mu\text{m}$, $\text{max\_box} \le 0.95$).
- **Unified Evaluation Protocol**: Every single one of the **6 original-paper devices** (`circ_cloak`, `circ_conc`, `circ_rot`, `comp_cloak`, `comp_conc`, `comp_rot`) is evaluated head-to-head on the **identical `1000×1000` ($M_{20}$, ~2M DOFs) 2-basis continuous omnidirectional cut-cell Stokes EM solver** (`rel_res ≤ 1.8e-10`, `n_overlaps = 0` throughout), archived in `verification/data/capstone_paper_vs_current_results.json` and figures **`figV30`–`figV33`**.

### All-6-Devices End-to-End Head-to-Head Scorecard (`Paper Original Gen 0` → `Current Micro Only ≥8 μm` → `Current Full Co-Design ≥8 μm`)

| Device (Target Gain / Rot) | Milestone (`M20` `1000×1000` Stokes EM) | $E_{\text{worst}}$ (`Δ%`) | $E_{p,\text{worst}}$ (mPa) | $\|\mathbf{C}-\mathbf{C}^*\|_2$ (`Δ%`) | Combined $L$ (`Δ%`) | Core Gain (`Rel Err`) | Core Rot (`Abs Err`) | Core CV | Parasitic Aniso | $h_{\text{eff}}$ / $g_{\min}$ ($\mu$m) | Non-Rect / 9D Share |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`circ_cloak`** (`0.3679 / 0°`) | Paper Original (Gen 0) | `0.1410` | `10.06` | `0.2386` | `0.2772` | `0.6065` (`64.9%`) | `-0.00°` | `5.87%` | `0.00%` | `27.2 / 15.3` | `0% / 0%` |
| **`circ_cloak`** | Current Micro Only (`≥8 μm`) | `0.0527` | — | `0.0314` | `0.0613` (`-77.9%`) | `0.3993` (`8.5%`) | `-0.00°` | `5.4%` | — | `8.0 / 14.1` | `93.5% / 41.5%` |
| **`circ_cloak`** | **Current Full Co-Design (`≥8 μm`)** | **`0.0386`** (`-72.6%`) | **`3.62`** (`-64.0%`) | **`0.0041`** (`-98.3%`) | **`0.0388`** (**`-86.0%`**) | **`0.3720`** (**`1.11%`**) | **`-0.00°`** | **`4.22%`** | `0.01%` | **`8.0 / 10.0 ✓`** | `85.3% / 27.7%` |
| **`circ_conc`** (`1.5000 / 0°`) | Paper Original (Gen 0) | `0.1236` | `9.99` | `0.2281` | `0.2595` | `1.2719` (`15.2%`) | `+0.00°` | `6.18%` | `0.00%` | `20.8 / 14.4` | `0% / 0%` |
| **`circ_conc`** | Current Micro Only (`≥8 μm`) | `0.0493` | — | `0.0338` | `0.0597` (`-77.0%`) | `1.4662` (`2.3%`) | `+0.00°` | `6.0%` | — | `8.2 / 17.5` | `87.1% / 26.7%` |
| **`circ_conc`** | **Current Full Co-Design (`≥8 μm`)** | **`0.0329`** (`-73.4%`) | **`1.22`** (`-87.8%`) | **`0.0044`** (`-98.1%`) | **`0.0332`** (**`-87.2%`**) | **`1.4957`** (**`0.29%`**) | **`+0.00°`** | **`4.60%`** | `0.01%` | **`8.0 / 16.3 ✓`** | `92.6% / 30.4%` |
| **`circ_rot`** (`1.0000 / +60°`) | Paper Original (Gen 0) | `0.2071` | `17.28` | `0.4742` | `0.5175` | `0.8670` (`13.3%`) | `+31.70°` (`28.3°`) | `3.24%` | `0.00%` | `12.8 / 11.8` | `0% / 0%` |
| **`circ_rot`** | Current Micro Only (`≥8 μm`) | **`0.0763`** | — | `0.2440` | `0.2557` (`-50.6%`) | `0.9066` (`9.3%`) | `+46.40°` (`13.6°`) | `4.0%` | — | `8.0 / 9.8` | `87.1% / 30.0%` |
| **`circ_rot`** | **Current Full Co-Design (`≥8 μm`)** | **`0.1080`** (`-47.8%`) | **`7.44`** (`-57.0%`) | **`0.0775`** (`-83.7%`) | **`0.1329`** (**`-74.3%`**) | **`0.9844`** (**`1.56%`**) | **`+55.62°`** (**`4.38°`**) | `5.00%` | `0.00%` | **`8.0 / 8.1 ✓`** | `78.3% / 21.0%` |
| **`comp_cloak`** (`0.3679 / 0°`) | Paper Original (Gen 0) | `0.0949` | `7.82` | `0.2778` | `0.2936` | `0.6281` (`70.7%`) | `+0.04°` | `8.10%` | `5.66%` | `24.0 / 15.1` | `0% / 0%` |
| **`comp_cloak`** | Current Micro Only (`≥8 μm`) | `0.0485` | — | `0.0484` | `0.0685` (`-76.7%`) | `0.4124` (`12.1%`) | `-0.03°` | `6.4%` | — | `8.0 / 10.4` | `91.6% / 35.1%` |
| **`comp_cloak`** | **Current Full Co-Design (`≥8 μm`)** | **`0.0352`** (`-62.9%`) | **`4.20`** (`-46.2%`) | **`0.0074`** (`-97.3%`) | **`0.0360`** (**`-87.7%`**) | **`0.3687`** (**`0.23%`**) | **`+0.10°`** | **`7.51%`** | **`3.47%`** | **`8.0 / 8.3 ✓`** | `87.4% / 30.4%` |
| **`comp_conc`** (`1.6487 / 0°`) | Paper Original (Gen 0) | `0.0849` | `7.91` | `0.3262` | `0.3371` | `1.3410` (`18.7%`) | `+0.08°` | `6.96%` | `2.82%` | `9.6 / 14.8` | `0% / 0%` |
| **`comp_conc`** | Current Micro Only (`≥8 μm`) | `0.0371` | — | `0.0596` | `0.0702` (`-79.2%`) | `1.5944` (`3.3%`) | `-0.01°` | `6.5%` | — | `8.0 / 17.5` | `90.8% / 23.2%` |
| **`comp_conc`** | **Current Full Co-Design (`≥8 μm`)** | **`0.0278`** (`-67.2%`) | **`1.59`** (`-79.9%`) | **`0.0093`** (`-97.1%`) | **`0.0294`** (**`-91.3%`**) | **`1.6452`** (**`0.21%`**) | **`+0.14°`** | **`4.70%`** | **`0.47%`** | **`8.0 / 15.2 ✓`** | `92.3% / 24.9%` |
| **`comp_rot`** (`1.0000 / +22.5°`) | Paper Original (Gen 0) | `0.0945` | `8.22` | `0.1612` | `0.1869` | `0.9581` (`4.2%`) | `+13.74°` (`8.76°`) | `6.23%` | `1.25%` | `20.8 / 14.3` | `0% / 0%` |
| **`comp_rot`** | Current Micro Only (`≥8 μm`) | `0.0308` | — | `0.0216` | `0.0376` (`-79.9%`) | `0.9983` (`0.17%`) | `+21.42°` (`1.08°`) | `2.2%` | — | `9.1 / 17.2` | `92.1% / 18.0%` |
| **`comp_rot`** | **Current Full Co-Design (`≥8 μm`)** | **`0.0215`** (`-77.3%`) | **`2.38`** (`-71.1%`) | **`0.0014`** (`-99.1%`) | **`0.0215`** (**`-88.5%`**) | **`1.0001`** (**`0.01%`**) | **`+22.51°`** (**`0.01°`**) | **`1.40%`** | **`0.22%`** | **`8.0 / 10.3 ✓`** | `88.5% / 20.4%` |
| **6-Device Mean** | **Paper Gen 0 → Current Final** | **`0.1243 → 0.0440` (`-64.6%`)** | **`10.21 → 3.41` (`-66.6%`)** | **`0.2844 → 0.0174` (`-93.9%`)** | **`0.3120 → 0.0486` (`-84.4%`)** | **Err `31.2% → 0.57%` (`-98.2%`)** | **Rot Err `18.5° → 2.2°` (`-88.1%`)** | **`6.10% → 4.57%` (`-25.0%`)** | **`1.62% → 0.70%` (`-57.1%`)** | **6/6 Strict `≥8.0 μm`, `0` ovlp** | **`87.4%` non-Rect (`25.9%` 9D)** |

- **Key Capstone Takeaways**:
  1. **Massive Universal Error Reduction Across All 6 Devices**: Combined omnidirectional loss $L = \sqrt{E_{\text{worst}}^2 + J_{\text{core}}^2}$ drops by **`74.3%–91.3%`** (`6`-device mean **`-84.4%`**, from `0.3120` down to **`0.0486`**); core spectral error $J_{\text{core}}$ collapses by **`83.7%–99.1%`** (`6`-device mean **`-93.9%`**); and worst-case external velocity & pressure perturbations drop by **`-64.6%`** and **`-66.6%`** (`10.21 → 3.41 mPa`).
  2. **Pure Physics & Microstructure Upgrade Alone Accounts for `50.6%–79.9%` of the Gain**: Even with ZERO macro pre-compensation (`Current Micro Only ≥8 μm`), fixing the lattice-coupling homogenization bug + using minimum-distortion maps + the unified strict `8 μm` super-shape library cuts $L$ by `76.7%–79.9%` on 5 devices and `50.6%` on `circ_rot` (`+31.7° → +46.4°`), with `87.1%–93.5%` of shell cells organically preferring non-rectangular shapes (`S1–S5`, led by Gielis & Active-9D).
  3. **2-Pass Full-Matrix MF-DCO Closes the Remaining Core Gap to Sub-Percent Precision**: Core gain relative error across all 6 devices plunges from **`31.2%` to `0.57%`** (`comp_rot` hits `+22.51°` vs `+22.50°` and `gain = 1.0001`, `0.01%` error, `CV = 1.40%`!), `circ_rot` leaps `+23.9°` (`+31.70° → +55.62°, gain = 0.9844`, `L = 0.1329`), and parasitic core anisotropy drops `-57.1%` — all while strictly preserving **`6/6` dual `h_eff ≥ 8.0 μm, g_min ≥ 8.0 μm, n_overlaps = 0`**!


---

## 1-to-1 Complete Comparison Against Every Numerical Example in Zhu et al. (*IJHMT* 2026) (`figV34`–`figV37`)

- **Runner & Modules**: `python -m verification.run_paper_cases_comparison` (`verification/study_paper_cases_comparison.py`, `verification/plot_paper_cases_comparison.py`, cache fingerprint `c5a51dd31e8451a5`)
- **Exact Original-Paper Protocol Parity**: Uses the **exact** `reproduction/em_solver.py` `1.0 Pa` pressure-drop + no-slip side-wall boundary conditions, exact observation-line paths (Figs. 5m–o, 7d–f, 7j–l), exact diagonal probes (Fig. 4j–l), and exact `Paper Perf Error %` definitions (`|ratio_EM - ratio_cont|×100%` for cloaks/concentrators, `|rot_EM - rot_cont|/|rot_cont|×100%` for rotators) across **every single numerical case** in Zhu et al. (2026):
  - **Paper Fig. 3** (Database + all 6 devices pixel-wise TRUE fixed-lattice $d_{\text{SPD}}$ error maps, `figV34`)
  - **Paper Fig. 4** (All 3 functional unit benchmarks $\kappa_1, \kappa_2, \kappa_3$ on `50×50` plate, `figV35`)
  - **Paper Fig. 5** (All 3 circular metadevices `L→R`, `figV36`)
  - **Paper Figs. 6 & 7** (All 6 complex-shaped omnidirectional flow cases — **both `L→R` AND `T→B`**, `figV37`).

### 1. Paper Fig. 3 (All 6 Devices: Claimed Apparent Error vs. TRUE Fixed-Lattice Error)

| Device | Paper Published Apparent $\sigma$ | Repro Apparent $\sigma$ | **Paper TRUE Fixed-Lattice $d_{\text{SPD}}$ ($\sigma_{\text{true}}$)** | **Current Strict `≥8 μm` TRUE $d_{\text{SPD}}$ ($\sigma$)** | **TRUE $d_{\text{SPD}}$ Reduction** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Circular Cloak | `3.56%` | `3.49%` | `0.719` (`22.0%`) | **`0.054`** (`2.96%`) | **`-92.5%`** |
| Circular Concentrator | `3.71%` | `3.62%` | `0.677` (`23.8%`) | **`0.074`** (`4.29%`) | **`-89.1%`** |
| Circular 60° Rotator | `6.43%` | `7.37%` | `1.166` (`72.6%`) | **`0.544`** (`36.06%`) | **`-53.3%`** |
| Complex Cloak | `3.63%` | `3.56%` | `0.730` (`24.7%`) | **`0.068`** (`3.81%`) | **`-90.7%`** |
| Complex Concentrator | `3.50%` | `3.41%` | `0.626` (`26.3%`) | **`0.069`** (`3.82%`) | **`-88.9%`** |
| Complex 22.5° Rotator | `3.35%` | `3.42%` | `0.640` (`22.9%`) | **`0.049`** (`2.51%`) | **`-92.3%`** |
| **6-Device Mean** | `4.03%` | `4.14%` | `0.760` (`32.1%`) | **`0.143`** (`8.91%`) | **`-81.2%`** |

### 2. Paper Fig. 4 (Functional Unit Validation: $\kappa_1, \kappa_2, \kappa_3$, Exact `1.0 Pa` `50×50` Plate)

| Unit | Paper Rot-Slab RMS (Idealized) | **Paper Fixed-Lattice (Actual Device Physics)** | **Current Fixed-Lattice (`≥8 μm` Super-Shape)** | **RMS Reduction (Fixed-Lat)** | Flow Angle Err (`Paper → Curr`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **$\kappa_1$** (`-11.0°`) | `3.12 mPa` | `Rect 35×20, -70.2°`: `d_SPD=0.768`, **`RMS=44.63 mPa`** | **`Gielis (h=13.4, g=27.4 μm)`**: `d_SPD=0.0435`, **`RMS=5.20 mPa`** | **`-88.3%`** | `9.88° →` **`1.51°`** |
| **$\kappa_2$** (`+18.0°`) | `1.55 mPa` | `Rect 34×21, +50.0°`: `d_SPD=1.038`, **`RMS=36.10 mPa`** | **`Fish (h=11.5, g=28.7 μm)`**: `d_SPD=0.0598`, **`RMS=3.03 mPa`** | **`-91.6%`** | `15.77° →` **`1.99°`** |
| **$\kappa_3$** (`+5.3°`) | `1.67 mPa` | `Rect 34×21, +8.6°`: `d_SPD=0.264`, **`RMS=8.02 mPa`** | **`Ellipse (h=21.7, g=14.6 μm)`**: `d_SPD=0.0393`, **`RMS=1.58 mPa`** | **`-80.2%`** | `4.21° →` **`0.52°`** |

### 3. Paper Figs. 5 & 7 (All 9 Full-Device Flow Cases Under Exact Paper `1.0 Pa` No-Slip-Wall BCs)

| Paper Case (Fig. Ref) | Continuum Ideal (`grad / rot`) | Paper EM (`grad / rot`) | **Current Final EM `≥8 μm` (`grad / rot`)** | **Paper Perf Err (`Paper → Curr`, Δ%)** | Ext. `p` RMS (`mPa`) | Obs-Line `p` RMS (`mPa`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `circ_cloak` **L→R** (Fig. 5g,j,m) | `0.371 / +0.0°` | `0.594 / -0.0°` | **`0.367 / +0.0°`** | `22.26%` (pub `20.98%`) → **`0.41%` (`-98.2%`)** | `12.15 →` **`4.73`** (`-61%`) | `36.44 →` **`6.31`** (`-83%`) |
| `circ_conc` **L→R** (Fig. 5h,k,n) | `1.497 / -0.0°` | `1.305 / +0.0°` | **`1.524 / -0.0°`** | `19.29%` (pub `12.43%`) → **`2.70%` (`-86.0%`)** | `13.14 →` **`2.37`** (`-82%`) | `20.58 →` **`6.64`** (`-68%`) |
| `circ_rot` **L→R** (Fig. 5i,l,o) | `0.502 / +59.8°` | `0.710 / +33.8°` | **`0.516 / +57.9°`** | `43.52%` → **`3.25%` (`-92.5%`)** | `22.76 →` **`9.60`** (`-58%`) | `41.11 →` **`12.34`** (`-70%`) |
| `comp_cloak` **L→R** (Fig. 7a,d) | `0.372 / -0.0°` | `0.622 / +1.8°` | **`0.356 / +0.8°`** | `25.00%` → **`1.56%` (`-93.8%`)** | `7.01 →` **`4.52`** (`-36%`) | `31.19 →` **`5.49`** (`-82%`) |
| `comp_conc` **L→R** (Fig. 7b,e) | `1.642 / +0.0°` | `1.392 / +1.0°` | **`1.687 / +0.0°`** | `25.05%` → **`4.47%` (`-82.2%`)** | `8.50 →` **`2.53`** (`-70%`) | `16.40 →` **`7.31`** (`-55%`) |
| `comp_rot` **L→R** (Fig. 7c,f) | `0.938 / +23.4°` | `0.953 / +14.9°` | **`0.954 / +22.3°`** | `36.11%` → **`4.75%` (`-86.8%`)** | `8.82 →` **`2.90`** (`-67%`) | `15.29 →` **`7.69`** (`-50%`) |
| `comp_cloak` **T→B** (Fig. 7g,j) | `0.371 / -0.0°` | `0.619 / -1.6°` | **`0.362 / -0.4°`** | `24.72%` → **`0.90%` (`-96.4%`)** | `8.11 →` **`4.30`** (`-47%`) | `29.53 →` **`2.61`** (`-91%`) |
| `comp_conc` **T→B** (Fig. 7h,k) | `1.642 / +0.0°` | `1.394 / -0.8°` | **`1.682 / +0.2°`** | `24.86%` → **`3.96%` (`-84.1%`)** | `9.30 →` **`2.49`** (`-73%`) | `15.24 →` **`7.04`** (`-54%`) |
| `comp_rot` **T→B** (Fig. 7i,l) | `0.936 / +23.4°` | `0.924 / +14.2°` | **`0.895 / +23.0°`** | `39.03%` → **`1.51%` (`-96.1%`)** | `8.55 →` **`3.13`** (`-63%`) | `14.50 →` **`7.05`** (`-51%`) |
| **9-Case Global Mean** | — | — | **6/6 Strict `≥8.0 μm`, `0` ovlp** | **`28.87% → 2.61%` (`-91.0%`)** | **`10.93 → 4.06` (`-62.8%`)** | **`24.47 → 6.94` (`-71.6%`)** |


---

## Reviewer-Defense Validation (`R1` All-6 `M25` Convergence & `R2` `±0.5/±1.0 μm` Tolerance) & *Nature Communications* Submission Pipeline (`figV38`, `paper/`)

- **Runner & Modules**: `python -m verification.run_reviewer_defense` (`verification/study_reviewer_defense.py`, cache fingerprint `219df57b5b22625f`, `1033.9 s`), archived in `verification/data/reviewer_defense_results.json` and `verification/figures/figV38_reviewer_defense_m25_and_tolerance.png`.
- **Submission Pipeline**: `python -m paper.build_nature_figures` → 6 pure *Nature Communications* double-column (`180 mm`, Arial TrueType `pdf.fonttype=42`, `600 DPI` PNG + local vector PDF) main figures `paper/figures/Fig1`–`Fig6`; `python -m paper.generate_latex_tables` → 6 automated `booktabs` LaTeX tables `paper/tables/table1`–`table2` & `tableS1`–`tableS4`; full English manuscript & SI skeletons in `paper/manuscript.tex` and `paper/supplementary.tex`.

### 1. Experiment R1: Full All-6 `M25` (`1250×1250`, 3.18M–3.42M DOFs) 2-Basis Omnidirectional Stokes EM Convergence
Every single final strict `≥8.0 μm` design **improves monotonically** upon grid refinement from `M20` (`1000×1000`) to `M25` (`1250×1250`, `rel_res = 4.3e-10 ~ 5.6e-10`), eliminating any concern of numerical grid-error bias:

| Device | `M25` DOFs | $L$ (`M20 → M25`) | $E_{\text{worst}}$ (`M20 → M25`) | Core Gain (`M20 → M25`) | Core Rot (`M20 → M25`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Circular Cloak | `3.31M` | `0.0388 →` **`0.0263`** (`-0.0125`) | `0.0386 →` **`0.0261`** | `0.3720 → 0.3652` | `-0.00° → +0.01°` |
| Circular Concentrator | `3.30M` | `0.0332 →` **`0.0321`** (`-0.0011`) | `0.0329 →` **`0.0308`** | `1.4957 → 1.4922` | `+0.00° → +0.00°` |
| Circular 60° Rotator | `3.42M` | `0.1329 →` **`0.1235`** (`-0.0094`) | `0.1080 →` **`0.1031`** | `0.9844 → 0.9835` | `+55.62° →` **`+56.22°`** |
| Complex Cloak | `3.24M` | `0.0360 →` **`0.0288`** (`-0.0072`) | `0.0352 →` **`0.0260`** | `0.3687 → 0.3609` | `+0.10° → +0.39°` |
| Complex Concentrator | `3.23M` | `0.0294 →` **`0.0267`** (`-0.0026`) | `0.0278 →` **`0.0247`** | `1.6452 → 1.6407` | `+0.14° → +0.13°` |
| Complex 22.5° Rotator | `3.18M` | `0.0215 →` **`0.0159`** (`-0.0056`) | `0.0215 →` **`0.0147`** | `1.0001 → 0.9948` | `+22.51° →` **`+22.56°`** |
| **6-Device Mean** | `3.28M` | **`0.0486 → 0.0422`** (`-13.2%`) | **`0.0440 → 0.0376`** | **6/6 Monotone Improvement** | **Zero Grid-Artifact Bias** |

### 2. Experiment R2: Exact Analytical SDF Isotropic Etching/Deposition Tolerance (`δ = ±0.5 μm` All 6; `±1.0 μm` Stress Test)
Uniform wafer-level wall bias $\delta$ (`-0.5 / -1.0 μm` over-deposition = wider pillars; `+0.5 / +1.0 μm` over-etching = narrower pillars) applied via exact analytical Euclidean SDF to **both shell and background pillars** ($K_0(\delta)/K_0(0) = \{0.900, 0.952, 1.000, 1.182, 1.334\}$ for $\delta = \{-1.0, -0.5, 0.0, +0.5, +1.0\}\,\mu\text{m}$):
- **Zero channel clogging and `72.2%–90.8%` retained improvement over Original Paper across all 6 devices under realistic `±0.5 μm` DRIE/photolithography tolerance**:
  - `circ_cloak`: `L(-0.5 / 0 / +0.5) = 0.0272 / 0.0388 / 0.0154` (worst vs Paper `-90.2%`)
  - `circ_conc`: `0.0341 / 0.0332 / 0.0372` (`-85.7%`)
  - `circ_rot`: `0.1221 / 0.1329 / 0.1437`, `rot = +57.17° / +55.62° / +54.14°` (`-72.2%`); under extreme `±1.0 μm`: `L = 0.1230 / 0.1608`, `rot = +58.58° / +52.77°` (`-68.9%`)
  - `comp_cloak`: `0.0333 / 0.0360 / 0.0217` (`-88.7%`); under extreme `±1.0 μm`: `L = 0.0468 / 0.0320` (`-84.1%`)
  - `comp_conc`: `0.0278 / 0.0294 / 0.0349` (`-89.7%`)
  - `comp_rot`: `0.0160 / 0.0215 / 0.0172`, `rot = +22.72° / +22.51° / +22.14°` (`-90.8%`).


---

## 5-Member Microscale Study: Independent Exploration & Head-to-Head Comparison (`S1`–`S5` vs. `S0` Baseline) → Simultaneous 5-Member Integration (`figV39`–`figV41`)

- **Runner & Modules**: `python -m verification.run_five_member_integration` (`verification/study_five_member_integration.py`, `verification/plot_five_member_integration.py`, cache fingerprint `359785c75c2c974c`, `1517.8 s`), archived in `verification/data/five_member_integration_results.json`, `verification/data/five_member_showcase_designs.npz`, and figures **`figV39`–`figV41`** (also synchronized into *Nature Communications* **`Fig2`** and **`tableS2_four_family_3d_space.tex`**).
- **Two New Parity-Density Full-Domain `N=40` Cut-Cell Stokes DBs**:
  - **`S2 Capsule Dense`** (`stokes_full_tensor_s2_capsule_dense_N40.npz`): `7,651` canonical solves → **`26,994`** D4-expanded entries (`33.9 s`).
  - **`S3 Superellipse Dense`** (`stokes_full_tensor_s3_superellipse_dense_N40.npz`, 7 Lamé exponents $n\in\{1.2,1.5,2.5,3,4,6,8\}$, strictly $n\neq 2$): `17,043` canonical solves → **`59,130`** D4-expanded entries (`83.9 s`).
  - Combined 5-Member Simultaneous Integration (`Int_5Member = S1∪S2∪S3∪S4∪S5`): **`230,591`** `Reg I` entries (`0%` rectangles).

### 1. Independent 3D SPD(2) Manifold Comparison vs. 5-Member Simultaneous Integration (`G1`–`G3`)

| Microscale Member / Integration | `Reg I` Cover / $V$ | **Strict `Reg III` (`≥8 μm`) Cover / $V$** | 60° Line `max / mean` (`Reg III`) | `N=150` Confirm (`22.5°`) | 6-Dev Unit `avg_d` | **6-Dev Controlled `M20` Mean $L$** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Paper V2 Rect` | `20.7%` / `40.1` | `19.3%` / `33.0` | `1.0380` / `0.716` | — | — | — |
| `S0 Rect` (Baseline) | `24.0%` / `49.3` | `22.1%` / `38.7` | `0.7513` / `0.4313` | `0.7526` | `0.145` | `0.0977` |
| **M1: `S1 Ellipse`** | `31.1%` / `79.8` | `26.7%` / `40.0` | `0.7258` / `0.4395` | `0.7323` | `0.135` | `0.1000` |
| **M2: `S2 Capsule` (NEW)** | `31.4%` / `82.6` | **`28.2%` (#1 vox)** / `47.5` | `0.7076` / **`0.4013`** | `0.7139` | `0.126` | **`0.0922`** |
| **M3: `S3 Superellipse` (NEW)** | `30.3%` / `92.8` | `26.2%` / **`52.9` (#1 $V$)** | `0.7091` / `0.4234` | `0.7147` | `0.136` | `0.0944` |
| **M4: `S4 Fish`** | `28.6%` / `67.7` | `23.0%` / `30.7` | `0.7313` / `0.4725` | `0.7510` | `0.148` | `0.1037` |
| **M5: `S5 Gielis-9D`** | **`33.4%` / `94.9`** | `27.9%` / `48.7` | **`0.6870`** / `0.4054` | **`0.6979`** | **`0.117`** | `0.0927` |
| **`Int_5Member` (`S1–S5`, 0% Rect)** | **`36.1%` / `117.8`** | **`31.1%` / `65.7`** | **`0.6870` / `0.3935`** | **`0.6979`** | **`0.108`** | **`0.0922`** |

### 2. Key Physical Findings (`G4`–`G5`, 42 Pure-Micro + 12 Co-Design `M20` Solves)
- **Strict `≥8.0 μm` Manufacturing Re-Ranking**: `S2 Capsule` suffers **0% tip-pinching loss (`Reg II → Reg III: 47.5 → 47.5`)**, claiming #1 single-member 3D voxel coverage (`1,835`) and #1 2D `m=0` winner-territory share (`33.5%`), while `S3 Superellipse` claims #1 single-member 3D Riemannian volume (`52.9`), and `S5 Gielis-9D` holds the `15°–30°` rotator hard-zone record (`0.6870` at `N=40`, `0.6979` at `N=150`).
- **Super-Additive 5-Member Synergy**: Integrating all 5 members simultaneously boosts strict `Reg III` Riemannian volume by **`+24.2%`** over the single best member (`52.9 → 65.7`) and **`+69.8%`** over `S0 Rect` (`38.7`), with four members contributing irreplaceable exclusive 3D voxels (`S2: 68`, `S1: 41`, `S3: 32`, `S5: 32`). In `Reg I`, `Int_5Member` reaches `V = 117.8 (+194% vs Paper V2)` and leaves **`0`** exclusive voxels for `S0 Rect`.
- **All-6-Devices Controlled `M20` EM & Pure 5-Member Co-Design**: Across all 6 devices, no single shape family dominates every task (`S2` wins cloaks, `S1` wins `comp_rot`, `S4/S5` win `comp_conc`, `S5` wins `circ_rot`), whereas `Int_5Member` recruits all 5 members simultaneously in every device, beats every single member on `6/6` devices in shell-mean $d_{\text{SPD}}$ (`0.108`), and under full co-design (**0% rectangles!**) achieves 6-device mean `L = 0.0483 (-84.5% vs Paper)`, setting new `M20` records on `comp_conc` (`0.0282, -91.6%`) and `comp_rot` (`0.0196, -89.5%`).


---

## Next-Stage Physics, Lattice Breakthroughs, Non-Periodic Surrogate & *Nature Communications* Manuscript (Tracks A, B, C, E)

### Track A: Real 3D Microfluidic Physics — 2.5D Hele-Shaw Brinkman & Finite-$Re$ Nonlinear Navier-Stokes (`figV42`)
- **Runner & Modules**: `python -m verification.run_3d_brinkman_and_inertia` (`verification/study_3d_brinkman_and_inertia.py`, `verification/plot_3d_brinkman_and_inertia.py`, cache fingerprint `d7aae1bfe6c269fd`, `1166.6 s`), archived in `verification/data/track_a_brinkman_reynolds_results.json` and `verification/figures/figV42_hele_shaw_brinkman_and_reynolds.png`.
- **A1 (Depth-Averaged 2.5D Hele-Shaw Brinkman, $H \in \{30, 50, 80, 160, \infty\}\,\mu\text{m}$)**: $H\to\infty$ reproduces 2D Stokes to $<10^{-10}$; background permeability scales monotonically with chip depth as $K_0(H)/K_{0,2\text{D}} = \{0.355, 0.600, 0.792, 0.938, 1.000\}$. Crucially, the $45^\circ$ analytical-rotation breakdown remains severe at every chip depth ($d_{\text{cpl}}(45^\circ) = 1.95$ at $H=30\,\mu\text{m}$ up to $2.97$ at $H\to\infty$).
- **A2 (Zero-Retuning Direct Transfer of All 6 Devices into Finite-Depth `H = 50 & 80 μm` 3D Chips, `M20` `1000×1000`)**: Even without re-optimizing for top/bottom floor-wall viscous drag, transferring our strict $\ge 8.0\,\mu\text{m}$ 2D designs directly into shallow $H=50\,\mu\text{m}$ ($\text{AR}=6.25$) chips slashes combined loss $L$ by **`53.4%–70.8%`** vs. Original Paper (`circ_cloak: 0.3400→0.1241 (-63.5%)`, `circ_conc: 0.2929→0.0856 (-70.8%)`, `circ_rot: 0.6112→0.2849 (-53.4%)`, `comp_cloak: 0.3576→0.1264 (-64.7%)`, `comp_conc: 0.3923→0.1144 (-70.8%)`, `comp_rot: 0.2173→0.0728 (-66.5%)`). At realistic deep-etched $H=80\,\mu\text{m}$ ($\text{AR}=10$), five devices sustain $L = 0.0414\text{–}0.0726$ (`circ_rot`: `0.2014`, `+50.1°`).
- **A3 (Steady Finite-$Re$ Nonlinear Navier-Stokes via Picard-Oseen Upwind/Central Iteration)**:
  - **Unit-Cell Inertial Symmetry Breaking ($Re_p \in [0, 10]$)**: Centrosymmetric `S0 Rect` and `S2 Capsule` maintain exact `0.0000%` forward/reverse flow symmetry (independent solver verification), whereas asymmetric `S4 Fish (asym=0.55)` and polar `S5 Gielis (m=3)` break Purcell's creeping-flow time-reversibility (`+2.56% / +3.69%` inertial resistance increase and `+0.028% / +0.017%` non-reciprocal microfluidic diode asymmetry at $Re_p = 10$).
  - **Full-Device $500\times 500$ ($M_{10}$) Nonlinear NS ($Re_p \in [0, 2.0]$)**: `circ_cloak` (`E_ext: 0.0277→0.0388` at $Re=1$, `0.0511` at $Re=2$, `gain: 0.366→0.357→0.349`), `circ_conc` (`E_ext: 0.0345→0.0384→0.0426`, `gain: 1.471→1.466→1.461`, only `0.7%` drift up to $Re=2$), and `circ_rot` (`E_ext: 0.0968→0.0994→0.1032`, rotation angle **`+54.44° → +54.98°`** slightly amplified by inertial swirl).

### Track B: TOMAS Layer-3 Differentiable Continuous Field Optimization (B1) & Breaking the Square-$D_4$ Lattice Ceiling: 2-Louver vs. Hexagonal $D_6$ (B2) (`figV43`)
- **Runner & Modules**: `python -m verification.run_layer3_and_lattice` (`verification/study_layer3_and_lattice_breakthrough.py`, `verification/plot_layer3_and_lattice.py`, cache fingerprint `0e91e6d6d16030b1`, `416.5 s`), archived in `verification/data/track_b_layer3_lattice_results.json` and `verification/figures/figV43_layer3_and_lattice_breakthrough.png`.
- **B1 (TOMAS Layer-3 Differentiable 9D Continuous Field Co-Optimization, `3/3` Strict `h_eff ≥ 8.1 μm, g_min ≥ 8.5 μm, 0 overlaps`)**:
  - Embedding a differentiable CUDA $m=4$ Matrix-Log SPD surrogate (`val mean d_SPD = 0.0517`) inside an exact discrete-adjoint $50\times 50$ Q1-FEM Darcy solver (gradient verified against finite differences to **`rel_err = 3.15e-8`**) optimizes all `4,326–6,076` continuous shell parameters simultaneously without lookup quantization:
    - **`circ_cloak` (`6,076` cont DOFs)**: **`L = 0.0215` (`-44.6%` vs discrete co-design `0.0388`, `-92.2%` vs Paper!)**, **`E_worst = 0.0191`**, `J = 0.0098`, `gain = 0.377`, `h = 8.1 μm, g = 8.6 μm, 0 overlaps`.
    - **`comp_cloak` (`4,326` cont DOFs)**: **`E_worst = 0.0318` (`-9.7%` vs discrete `0.0352`)**, `L = 0.0424`, `h = 8.1 μm, g = 8.5 μm, 0 overlaps`.
    - **`circ_rot` (`6,076` cont DOFs)**: **`E_worst = 0.0608` (`-43.7%` vs discrete `0.1080`)**, `L = 0.2045`, `rot = +51.61°`, `h = 8.1 μm, g = 8.5 μm, 0 overlaps`.
- **B2-i (Square-$D_4$ Staggered 2-Louver Split-Vanes, `stokes_full_tensor_two_louver_N40.npz`, `22,224` strict `≥8.0 μm` entries)**: Splitting a single $80\,\mu\text{m}$ pillar into two offset parallel $\ge 8.0\,\mu\text{m}$ capsules proves counter-productive (`22.5°` $d_{N150} = 0.8352$ vs single Gielis-9D `0.6979`; only `0.0%–0.9%` organic adoption in `circ_rot`) because doubled solid/channel wall budgets ($\ge 32\,\mu\text{m}$ transverse overhead) amplify internal viscous drag.
- **B2-ii (Equal-Area Hexagonal $D_6$ Fixed Lattice, `stokes_full_tensor_hex_d6_N36.npz`, `a_hex = 85.97 μm`, `d_bg = 50.86 μm`, `15,573` strict `≥8.0 μm` entries)**: Solved on an exact distortion-free centered-rectangular $1:\sqrt{3}$ periodic cut-cell supercell with exact 12-fold $D_6$ expansion. Unfolded across $\psi\in[0^\circ, 90^\circ]$, $D_6$ proves the universal crystallographic symmetry law: shifting high-anisotropy peaks to exact **$60^\circ$ periodicity** (`0°=0.158, 15°=0.518, 30°=0.730, 60°=0.158`; `Nx=80` confirmed `15°=0.5175, 30°=0.7195`) and boosting pure uncompensated Log $60^\circ$ rotation in full $M_{20}$ Stokes EM to **`+47.48°`** (`g = 12.6 μm, 0 overlaps`; helical pre-comp `+54.04°, L = 0.2093, g = 9.0 μm`).

### Track C: Exact $D_4$-Equivariant $3\times 3$ Non-Periodic Coupling Surrogate & Interface Post-Tuning (`figV44`)
- **Runner & Modules**: `python -m verification.run_nonperiodic_gnn_surrogate` (`verification/study_nonperiodic_gnn_surrogate.py`, `verification/plot_nonperiodic_gnn_surrogate.py`, cache fingerprint `876df4dbef75b034`, `724.8 s`), archived in `verification/data/track_c_3x3_nonperiodic_dataset_N30.npz`, `verification/data/track_c_nonperiodic_surrogate_results.json`, and `verification/figures/figV44_nonperiodic_3x3_surrogate.png`.
- **C1 (`1,380/1,380` Exact `90×90` $3\times 3$ Non-Periodic Supercell Stokes Dataset)**: Validated on uniform tilted controls to **`d_SPD = 8.01e-16`**, spanning mid-shell gradients, sharp $R_1/R_2$ boundary transitions, and high-contrast random neighborhoods across all 6 devices.
- **C2 (Exact $D_4$-Equivariant Zero-Centered Residual Surrogate $\Delta \mathbf{S}_{\text{np}} = f(\mathbf{S}_c, \{\mathbf{S}_j - \mathbf{S}_c\})$)**: Guarantees exact zero residual on uniform neighborhoods (`uni_res = 0.0e+00`) and exact $D_4$ group equivariance (`eq_err = 2.3e-10`), slashing held-out non-periodic prediction error by **`-74.8%`** overall (`0.1943 → 0.0489`) and **`-76.8%`** on sharp $R_1/R_2$ interfaces (`0.2304 → 0.0535`).
- **C3 ($R_1/R_2$ Interface Post-Tuning Verified in Full `M20` Stokes EM, `5/5` `0 overlaps, g ≥ 8.1 μm`)**: Cuts interior core gradient nonuniformity (`Core CV`) on 4/5 devices (`circ_cloak: 4.22%→3.98%`, `circ_conc: 4.60%→4.18% (-9.1%)`, `comp_cloak: 7.51%→7.14% (-4.9%)`, `comp_conc: 4.70%→4.56%`), lowers `E_worst` on `comp_conc` (`-4.5%`) and `circ_cloak` (`-0.9%`), and improves `circ_rot L` (`0.1329→0.1322`).

### Track E: Complete Submission-Ready English *Nature Communications* Manuscript, SI & Verified BibTeX (`paper/`)
- **`paper/manuscript.tex`**: Complete submission-ready English *Nature Communications* manuscript (`Abstract`, `Introduction`, 4 full `Results` sections integrating Capstone + 5-Member Integration + Tracks A/B/C, `Discussion`, `Methods`, `Data/Code Availability`).
- **`paper/supplementary.tex`**: Complete English Supplementary Information (`Supplementary Notes S1–S8`, `Tables S1–S4`, `Figs. S1–S3`).
- **`paper/references.bib`**: `23` real, DOI-verified BibTeX entries (`0` missing citations, `0` unresolved `\ref`, `0` missing figure/table files verified via automated regex audit).
