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
```

Outputs:
- V1 baseline dataset & figures: [`data/verification_results.json`](data/verification_results.json), [`figures/figV1`](figures/figV1_theory_8_1_to_8_3.png)–[`figV6`](figures/figV6_omnidirectional_8_10.png)
- V2 high-fidelity dataset & figures: [`data/verification_v2_results.json`](data/verification_v2_results.json), [`figures/figV7`](figures/figV7_v2_ablation_and_envelope.png)–[`figV9`](figures/figV9_v2_convergence_and_pareto.png)
- V3 extended-DB & co-design dataset & figures: [`data/verification_v3_results.json`](data/verification_v3_results.json), [`figures/figV10`](figures/figV10_v3_extended_envelope.png)–[`figV12`](figures/figV12_v3_tau_and_harmonic4.png)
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
- **Database Expansion (`stokes_full_tensor_v3_extended_N40.npz`)**: Retaining the exact V2 `k0_ref` and SciPy SuperLU $N=40$ cut-cell backend, we added `+847` base solves covering $w/a \in [0.96, 1.28]$ (step $0.02$ plus $1.15$), $h/a \in [0.06, 0.42]$, $\theta \in [0^\circ, 45^\circ]$ (step $2.5^\circ$) under $\max(b_x, b_y) \le 0.95a$, plus $2.5^\circ$-step angular refinement in $[27.5^\circ, 42.5^\circ]$ for $w/a \in [0.70, 0.94]$, expanding the library from `8,860` to **`11,928`** $D_4$-augmented entries (`1,606` within $|m| \le 0.15$ vs `712` in V2).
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
  - **Exterior Stealth ($E_{\text{worst}}$) on Cloaks & Concentrators**: **No — Exponential still achieves lower $E_{\text{worst}}$** (`0.0441 vs 0.0582` on `circ_cloak`; `0.0292 vs 0.0492` on `circ_conc`). A controlled diagnostic comparing **exact $50\times 50$ piecewise-constant target tensors (ZERO DB matching error)** against V3-DB matched tensors proves why: even with zero DB error, exact $50\times 50$ Power-Law already produces higher $E_{\text{worst}}$ (`0.0511 vs 0.0364` on `circ_cloak`; `0.0279 vs 0.0179` on `circ_conc`) and lower $J_{\text{core}}$ (`0.0174 vs 0.0257`; `0.0173 vs 0.0275`) because Power-Law holds constant anisotropy (`5.35` / `4.57`) right up to the outer staircase rim $R_2$, whereas Exponential tapers rim anisotropy down (`3.81` / `2.66`, softer outer staircase jump) at the cost of steeper inner anisotropy (`6.48` / `7.75`). With V3 Extended DB, matching error is now so small that devices essentially hit the **intrinsic $50\times 50$ finite-unit discretization Pareto floor** (`0.0375` vs `0.0364` exact-50×50!).

### 3. V3.4 & V3.5: Continuous $\tau$-Pareto Frontiers & $4\theta'$ Lattice-Aware Co-Design (`figV12`)
- **V3.4 Continuous $\tau \in [0,1]$ Interpolation** ($\ln r_\tau = (1-\tau)\ln r_{\text{exp}} + \tau\ln r_{\text{pow}}$ and linear-to-log rotator blend, $\det\equiv 1$ identically):
  - Shifting from V2 DB to V3 Extended DB shifts the entire Pareto frontier downward by **2–3×** in core error (`figV12a`).
  - On V3 DB, intermediate blends cleanly trace the finite-unit Pareto knee for radial devices (`circ_cloak`: $\tau^* = 0.375$ achieves $E_{\text{worst}}=0.0433, J_{\text{core}}=0.0395$ — matching pure Power-Law core accuracy while cutting exterior scattering by 13%; `circ_conc`: $\tau^*=0.625$ balances $E_{\text{worst}}=0.0240, J_{\text{core}}=0.0265$), whereas for **both rotators** (`circ_rot`, `comp_rot`), $\tau^* = 1.000$ (pure Logarithmic map) strictly dominates along the entire curve (`figV12b`).
- **V3.5 Lattice-Symmetry-Aware $4\theta'$ Harmonic Perturbation** ($\beta\,s(1-s)\cos 4\theta'$ / $\sin 4\theta'$, exact boundary preservation, $\det\equiv 1$):
  - Because V3 Extended DB already shrinks the $0^\circ/45^\circ$ envelope gap from `25.2×` down to `4.3×`, $4\theta'$ harmonic redistribution acts as a modest secondary refinement rather than a primary bottleneck fix (`figV12c`): in full $1000\times 1000$ EM verification (`n_overlaps=0`), `circ_rot` at $\beta=+0.10$ lowers $E_{\text{worst}}$ by **5.5%** (`0.0929 → 0.0878`, gain `0.916 → 0.926`, `rot = +46.58°`), `circ_cloak` at $\beta=+0.10$ nudges $\|\mathbf{C}-\mathbf{C}^*\|_2$ from `0.0489 → 0.0476` (`gain = 0.415`), and `circ_conc` at $\beta=-0.10$ reduces $E_{\text{worst}}$ from `0.0492 → 0.0476` (trading core error `0.0308 → 0.0376`).
