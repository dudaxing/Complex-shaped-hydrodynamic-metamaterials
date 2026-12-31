"""Partner-facing CAD documentation derived from one export and its QA records."""
from __future__ import annotations

import math
from pathlib import Path
import re

from reproduction.geometry import BG_PILLAR_N, DOMAIN_SIZE_MM, N_UNITS
from .study_microscale import solve_periodic_stokes_full_tensor
from .study_v4 import K0_DB_REF_N40_DIMLESS


def compute_hydraulic_table(scale_mm: float, pillar_height_mm: float, track_a_json: dict) -> dict:
    """Uniform-background engineering estimates, with SI units in the calculation."""
    if not all(math.isfinite(x) and x > 0 for x in (scale_mm, pillar_height_mm)):
        raise ValueError("Expected positive, finite dimensions in mm")
    pitch = scale_mm / N_UNITS
    depth_ratio = pillar_height_mm / pitch
    k2 = float(K0_DB_REF_N40_DIMLESS)
    # Re-solve the uniform square cell at the actual H/a. Switching between
    # Track A and a scalar series resistance at H/a = 2 caused a pressure jump.
    drag = 12. / depth_ratio**2
    w = BG_PILLAR_N / 50.
    cell = solve_periodic_stokes_full_tensor(w, w, 0., N=40, brinkman_drag=drag)
    k = .5 * (cell["Kxx"] + cell["Kyy"])
    if not (0 < k <= k2*(1+1e-10) and cell["rel_res"] < 1e-8 and
            max(abs(cell["Kxx"] - cell["Kyy"]), abs(cell["Kxy"]), abs(cell["Kyx"])) < 1e-8*k):
        raise ValueError("Invalid Track A background solution")
    ratio = k / k2
    if math.isclose(depth_ratio, 2., rel_tol=1e-12):
        ref = track_a_json["a1_micro_brinkman_depth"]["by_depth"]["160um"]
        if not (math.isclose(k, ref["K0_raw"], rel_tol=1e-9)
                and math.isclose(ratio, ref["K0_over_K0_2d"], rel_tol=1e-9)):
            raise ValueError("Background permeability disagrees with the archived Track A cell")
    a, side, height = pitch * 1e-3, scale_mm * 1e-3, pillar_height_mm * 1e-3
    # Values in kg/m³ and Pa s, using the same material inputs as the V6 guide.
    water = ("纯水（20 °C）", 998.2, 1.002e-3)
    glycerol = ("40 wt% 甘油水溶液（20 °C）", 1099.3, 3.72e-3)

    def point(fluid, re_p):
        name, rho, mu = fluid
        u = re_p * mu / (rho * a)
        return dict(
            fluid=name, rho_kg_m3=rho, mu_mPa_s=mu*1e3, Re_p=re_p,
            K0_2d_mm2=k2*pitch**2, K0_eff_mm2=k*pitch**2,
            U_mm_s=u*1e3, Q_mL_min=u*side*height*6e7,
            dP_2d_Pa=mu*u*side/(k2*a**2), dP_eff_Pa=mu*u*side/(k*a**2),
        )

    return dict(
        scale_mm=scale_mm, a_mm=pitch, H_mm=pillar_height_mm, H_over_a=depth_ratio,
        k0_norm_2d=k2, k0_norm_eff=k, brinkman_ratio=ratio,
        K0_2d_mm2=k2*pitch**2, K0_eff_mm2=k*pitch**2, model="track_a_brinkman_n40",
        brinkman_drag=drag, cell_relative_residual=cell["rel_res"],
        rows=[point(f, r) for f in (water, glycerol) for r in (.1, .2, .5)],
        glycerol_window=[point(glycerol, r) for r in (.1, .3)],
    )


def readback_value(qa, fmt):
    """Never substitute pre-export fitting error for a missing measurement."""
    key = {"dxf": "dxf_qa", "stl": "stl_qa", "pillars": "step_pillars_qa",
           "insert": "step_insert_qa"}[fmt]
    record = qa.get(key, {})
    if record.get("skipped"):
        return "SKIP"
    result = record.get("readback", record)
    if result.get("ok") is False or result.get("error"):
        return "FAIL"
    error = result.get("max_profile_error_um")
    if not result.get("ok") or error is None or not math.isfinite(error):
        return "N/A"
    return f"{error:.3f}"


def readback_text(qa):
    labels = (("DXF", "dxf"), ("STEP pillars", "pillars"), ("STEP insert", "insert"), ("STL", "stl"))
    return "Max readback error (μm)   " + "   |   ".join(
        f"{label} {readback_value(qa, key)}" for label, key in labels)


def _metrics(record):
    p = record["provenance"]
    meshes = {int(m["mesh"]): m for m in p.get("metrics", []) if "mesh" in m}
    return p["source"] in ("paper_design", "robust_40mm"), meshes


def _loss(m):
    e, j = m.get("E", m.get("E_worst")), m.get("J", m.get("J_core_spectral"))
    return "N/A" if e is None or j is None else f"{math.hypot(e, j):.4f}"


def _polar(m):
    gain, rot = m.get("polar_iso_gain"), m.get("polar_rot_deg")
    return "N/A" if gain is None or rot is None else f"{gain:.4f} / {rot:+.2f}°"


def _x_projection(m):
    """Action on a unit +X *background response*, in the archived normalization."""
    c = m.get("C")
    if c is None:
        return "N/A"
    x, y = c[0][0], c[1][0]
    magnitude = math.hypot(x, y)
    angle = f"{math.degrees(math.atan2(y, x)):+.2f}°" if magnitude else "N/A"
    return f"{magnitude:.4f} / {angle}"


def review_status(q):
    """File QA is independent of functional screening and process qualification."""
    high = q["provenance"].get("high_grid")
    label = "未作本项功能筛查"
    if high:
        label = "四网格筛查通过" if high["strict_pass"] else "**高网格超线，暂缓功能放行**"
    if q.get("manufacturing", {}).get("requires_geometry_review"):
        label += "，复查轮廓"
    return label


def blueprint_performance(ref_ev):
    p = ref_ev["provenance"]
    paper, metrics = _metrics(ref_ev)
    wall = "unified" if paper else "legacy"
    if p.get("source") == "robust_40mm" and "finite_height_1p6mm" in p:
        fh = p["finite_height_1p6mm"]
        m40 = fh["M40_nominal"]
        m35 = metrics.get(35, {})
        status = "screen only" if p["high_grid"]["strict_pass"] else "HOLD: fine grid"
        return (f"2D M35 L={_loss(m35)}  |  2.5D M40 L={m40['L']:.4f} "
                f"({m40['gain']:.4f}/{m40['angle_deg']:+.2f}°)  W57={fh['W_worst_57_L']:.4f}  |  {status}")
    cells = [f"M{grid} L={_loss(metrics[grid])}, {_polar(metrics[grid])}"
             if grid in metrics else f"M{grid} N/A" for grid in (20, 35)]
    return f"2D Stokes ({wall}), polar gain / angle   |   " + "   |   ".join(cells)


def write_partner_readme(out_dir, specs, qa_map, args, hyd, email_step_stems):
    """Render the dimensions, records and hydraulic model actually used by this run."""
    side, height = args.scale_mm, args.pillar_height_mm
    if (hyd["scale_mm"], hyd["H_mm"]) != (side, height):
        raise ValueError("Hydraulic dimensions do not match the exported geometry")
    pitch, base = side / N_UNITS, side + 2*args.base_margin_mm
    bg_um = BG_PILLAR_N / 50 * pitch * 1000
    floor_um = 100*pitch
    tolerance_um, = {qa_map[s.stem]["floor_tolerance_um"] for s in specs}
    aspect = height*1000/floor_um
    layer = "00_ACTIVE_ARRAY_40MM_BOX" if side == 40 else "00_ACTIVE_ARRAY_BOX"
    lines = [
        f"# {side:g} mm 超构材料样件 · CAD 装配与水力参考",
        "",
        "## 1. 样件与检查结果",
        "",
        f"本包共 {len(specs)} 件。有效阵列 {side:g} × {side:g} mm，{N_UNITS} × {N_UNITS} 根微柱，"
        f"阵列平面尺寸为原型的 {side/DOMAIN_SIZE_MM:g} 倍。节距 {pitch:g} mm，"
        f"背景方柱边长 {bg_um:g} μm，柱高 {height:g} mm。"
        f"底板 {base:g} × {base:g} × {args.base_thickness_mm:g} mm，单边压边 {args.base_margin_mm:g} mm。"
        "DXF 和 STEP 采用毫米，导入 STL 时请选择毫米。",
        "",
        f"优化件的有效厚度与流道净距名义下限均为 {floor_um:g} μm。"
        f"按此临界尺寸计算，柱高与特征宽度之比为 {aspect:g}。"
        f"下表分别列出各项检查中的最小值。有效厚度按规定截面取样，{tolerance_um:g} μm 的数值容差不能充当制造公差。"
        "建议先做含临界截面和窄缝的试片，核实体积收缩、柱体完整性和沟槽排液。",
        "",
        "| 文件前缀 | 布局 | 有效厚度 μm | 净距 μm | 布局 SHA-256 前缀 | 复核状态 |",
        "|---|---|---:|---:|---|---|",
    ]
    performance = []
    for sp in specs:
        q = qa_map[sp.stem]
        key = q["layout_sha256"][:16]
        lines.append(f"| `{sp.stem}` | {sp.role_zh} | {q['min_width_all_checks_um']:.4f} | "
                     f"{q['min_gap_all_checks_um']:.4f} | `{key}` | {review_status(q)} |")
        paper, meshes = _metrics(q)
        wall = "统一壁面" if paper else "历史壁面"
        cells = [f"`{sp.stem}`", wall]
        for mesh in (20, 35):
            m = meshes.get(mesh, {})
            cells.extend((_loss(m), _polar(m), _x_projection(m)))
        performance.append("| " + " | ".join(cells) + " |")

    run = getattr(args, "run_provenance", None)
    if run:
        lines += [
            "", "### 送样前的工艺复查", "",
            f"批次摘要 `{run['run_sha256']}`。两类 STEP 已检查端盖、侧壁拓扑、分层截面、体积和侧面积。"
            "CAD 通过仅表明满足数值验收要求。请结合试片确定工艺窗口。",
            "",
            f"下表使用半径 {floor_um/2:g} μm 的平面圆盘筛查源轮廓。侵蚀后仅剩线或点表示缺少正面积余量。"
            "加密短弦列汇总源轮廓和四类回读，接近支瓣切点的短弦不能直接视为承力颈厚。"
            "双侧余量仅针对相邻两柱等幅向流道扩张。具体单元请查 QA 报告。",
            "",
            "| 文件前缀 | 侵蚀后空 / 退化 / 分裂 | 最大开运算损失 | 双侧余量 μm/侧 | 加密短弦柱数 |",
            "|---|---:|---:|---:|---:|",
        ]
        for sp in specs:
            m = qa_map[sp.stem]["manufacturing"]
            b = m["probes"][-1]
            lines.append(f"| `{sp.stem}` | {b['eroded_empty_count']} / {b['eroded_degenerate_count']} / "
                         f"{b['eroded_split_count']} | {b['max_opening_loss_pct']:.3f}% | "
                         f"{m['bilateral_gap_margin_um']:.4f} | {len(m['all_short_cells'])} |")

    lines += [
        "",
        "## 2. 同一布局的二维 Stokes 归档",
        "",
        "按文件前缀查找性能记录。M20 与 M35 表示每节距的网格分辨率。"
        "论文和制造稳健布局采用统一壁面，V6 与文献矩形基准沿用历史壁面。只在相同网格、壁面和背景约定下对比。"
        "N/A 表示缺少记录或量未定义。变更样件尺寸不会触发新的流场计算。",
        "",
        "损失 L = √(E² + J²)。极分解列给出归档核心响应矩阵 C 的各向同性增益和旋转角。"
        "方向列取单位背景响应沿 +X 时向量 C·eₓ 的模长和方向角，逆时针为正。"
        "极分解角不能直接当作单向流动偏角。归档采用四边开放的压力边界。若采用左右进出口、上下封闭侧壁，"
        "须按实验边界重算器件与背景，再按同一核心区域归一化。",
        "",
        "| 文件前缀 | 离散 | M20 L | M20 极分解增益 / 角 | M20 +X 模长 / 角 | "
        "M35 L | M35 极分解增益 / 角 | M35 +X 模长 / 角 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *performance,
    ]
    robust_rows = []
    fine_rows = []
    for sp in specs:
        p = qa_map[sp.stem]["provenance"]
        if p.get("source") == "robust_40mm":
            if (side, height) != (p["target_scale_mm"], p["target_height_mm"]):
                raise ValueError("Geometry outside robust experiment")
            high = p["high_grid"]
            units = {"E": "外场误差", "gain_error": "增益绝对误差",
                     "angle_error_deg": "角度绝对误差 °"}
            fields = [f"{high[m]['F']:.7f} / {high[m]['fab_F']:.7f}" for m in ("M50", "M60")]
            fine_rows.append(f"| `{sp.stem}` | {p['source_variant']} | {units[high['function']]} | "
                             f"{fields[0]} | {fields[1]} | {review_status(qa_map[sp.stem])} |")
            study = p["source_study"]
            commit = p["archive_commit"]
            fh = p["finite_height_1p6mm"]
            m40 = fh["M40_nominal"]
            robust_rows.append(
                f"| `{sp.stem}` | {m40['L']:.4f} ({m40['E']:.4f} / {m40['J']:.4f}) | "
                f"{m40['gain']:.4f} / {m40['angle_deg']:+.2f}° | {fh['W_worst_57_L']:.4f} | "
                f"{fh['worst_30case_h_min_um']:.2f} / {fh['worst_30case_g_min_um']:.2f} |"
            )
    if robust_rows:
        lines += [
            "",
            "### 2.1 制造稳健研究样件的有限高度预测",
            "",
            f"布局来自 `{study}`，研究快照 `{commit}`。40 mm 阵列的标称柱高和板距均为 1.60 mm，"
            "标称顶隙为零。H/a = 2，q = 12(a/H)² = 3。下表为 2.5D Brinkman 模型预测，尚无逐件实机达标结论。",
            "W57 取 M30 和 M40 各 57 个离散状态的最大损失。每张网格共享 44 个面内源。"
            "几何筛查包括标称和 29 种面内偏差，其中有 ±5 μm 均匀壁移和 16 种 ±2 μm 级空间扰动。"
            "宽与净距分别取规定测线与间距检查的最小值。未覆盖任意逐柱 ±5 μm 组合或实际良率。",
            "归档器件压差按 1.624 mL/min、3.72 mPa·s 估算。二维外区压力偏差与第 5 节均匀背景压差另行定义。",
            "",
            "| 文件前缀 | M40 标称 L (E / J) | M40 核心增益 / 极分解角 | W57 | 30 种几何状态最小宽 / 净距 μm |",
            "|---|---:|---:|---:|---:|",
            *robust_rows,
            "",
            "### 2.2 高网格功能复核",
            "",
            "四网格严格筛查覆盖每件 146 个状态，M50 和 M60 各 16 个。下表列标称误差与同网格 fab 对照。"
            "任一高网格误差大于对照即暂缓功能放行。暂缓件仅供研究复核。筛查通过仍需实测，并不保证连续极限或实机性能。",
            "",
            "| 文件前缀 | 历史变体 | 功能量 | M50 样件 / fab | M60 样件 / fab | 复核状态 |",
            "|---|---|---|---:|---:|---|",
            *fine_rows,
        ]
    lines += [
        "",
        "## 3. 文件及 DXF 图层",
        "",
        "完整 CAD 包提供 DXF、两种 STEP、单壳水密 STL、蓝图、锁定布局与质量报告。"
        "审阅包可能分卷，请将同批各卷解压到同一目录。审阅包内的 STEP 文件为 "
        + ("、".join(f"`{s}`" for s in email_step_stems) or "无") + "。",
        "",
        "| DXF 图层 | 说明 | 加工微柱 |",
        "|---|---|---|",
        f"| `{layer}` | {side:g} × {side:g} mm 阵列框、{base:g} × {base:g} mm 底板外框和中心线 | 否 |",
        "| `01_R1_R2_REF_CURVES` | 内外边界与相机视场定位 | 否 |",
        "| `02_PILLARS_SHELL` | 功能壳层微柱 | 是 |",
        f"| `03_PILLARS_BG_AND_CORE` | 背景与核心方柱，边长 {bg_um:g} μm | 是 |",
        "| `04_ORIENTATION_MARK` | +X 来流方向、俯视与倒角标记 | 否 |",
        "",
        "## 4. 装配和检漏",
        "",
        f"1. 独立柱阵 `*_pillars_only_compound.step` 含 {N_UNITS**2:,} 根微柱，"
        f"z ∈ [0, {height:g}] mm。阵列中心位于 (0, 0)，以 z = 0 面对齐腔底。",
        f"2. 带底板插件 `*_plugin_insert_with_base.step` 内的柱与底板分别为独立接触的实体。"
        f"若选用单边 0.1 mm 装配间隙，沉槽名义尺寸为 {base+.2:g} × {base+.2:g} × "
        f"{args.base_thickness_mm:g} mm。实际间隙需结合加工公差确认。",
        f"3. 俯视时 {args.chamfer_mm:g} mm × 45° 倒角位于左上角 (−X, +Y)，"
        f"微柱朝 +Z，来流沿 +X。顶盖内表面的目标高度为 z = {height:g} mm。",
        "4. 分别检查盖板平整度、柱顶间隙和插件外围密封。安装间隙可能形成旁路。"
        "先用空白件检漏，记录实测顶隙及流量与压差，再测试各方案。几何回读无法证明实际装配已密封。",
        "",
        "## 5. 均匀背景的量程估计",
        "",
        f"当前 H/a = {hyd['H_over_a']:.9g}。按 V6 Track A 求解 N = 40 周期背景方柱单元，"
        f"Brinkman 无量纲阻力系数 12(a/H)² = {hyd['brinkman_drag']:.8g}。"
        "该深度平均模型用于估计均匀阵列的量程，不能代替具体样件的三维验证。",
        "",
        f"均匀参考阵列的二维渗透率为 {hyd['K0_2d_mm2']:.6g} mm²，高度修正值为 "
        f"{hyd['K0_eff_mm2']:.6g} mm²。表观流速 U 按 Reₚ = ρUa/μ 计算。"
        f"流量 Q = UWH，压差 ΔP = μUL/K，W = L = {side:g} mm，H = {height:g} mm。"
        "压力估算未计入接头、管路和旁路。",
        "",
        "| 工作介质 | 密度 kg/m³ | 动力黏度 mPa·s | Reₚ | U mm/s | Q mL/min | ΔP Pa，高度修正 / 二维 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in hyd["rows"]:
        lines.append(f"| {r['fluid']} | {r['rho_kg_m3']:g} | {r['mu_mPa_s']:g} | {r['Re_p']:g} | "
                     f"{r['U_mm_s']:.3f} | {r['Q_mL_min']:.3f} | {r['dP_eff_Pa']:.2f} / {r['dP_2d_Pa']:.2f} |")

    low, high = hyd["glycerol_window"]
    # Use a safe, relative example even when the original output path contains
    # shell metacharacters. External input NPZ locations stay out of the guide.
    folder = out_dir.name if re.fullmatch(r"[\w. -]+", out_dir.name) else "cad_delivery"
    lines += [
        "",
        f"以{low['fluid']}为例，若目标 Reₚ 为 {low['Re_p']:g}–{high['Re_p']:g}，"
        f"对应流量约 {low['Q_mL_min']:.3f}–{high['Q_mL_min']:.3f} mL/min，"
        f"高度修正后的背景压差约 {low['dP_eff_Pa']:.2f}–{high['dP_eff_Pa']:.2f} Pa。"
        "设置实验工况前请核对实际温度、介质物性和有效流道尺寸。",
        "",
        "## 6. 复现锁定样件",
        "",
        "单个审阅卷或完整 ZIP 可独立校验。将文件名和另行收到的整包摘要代入 "
        "`python -B -m verification.cad_delivery PACKAGE.zip --sha256 DIGEST`。"
        "省略摘要只检查包内一致性。",
        "",
        f"将含 `delivery_manifest.json`、`replay.json` 和 `layouts` 的解压目录置于源码仓库根目录下，命名为 `{folder}`。"
        "使用配有 CAD 依赖的环境从仓库根目录运行。"
        + ("V6 对照还需事先执行 `git fetch origin v6-tomas-supershapes`。"
           if any(s.mode == "ours_codesign" for s in specs) else ""),
        "",
        "```bash",
        f'python -B scripts/export_partner_cad_package.py --replay "{folder}/replay.json"',
        "```",
        "",
        ("制造稳健归档及其回放固定为 40 mm 阵列、1.60 mm 柱高。"
         if robust_rows else
         f"调整尺寸时，在上述命令末尾追加 `--scale-mm {side:g} --pillar-height-mm {height:g}` 并替换所需数值。"),
        "首次复现请保持尺寸不变，核对件数、边界条件、布局哈希和倒角。每次导出均使用新目录。",
        "",
    ]
    (Path(out_dir) / f"README_{side:g}mm实验样件CAD与水力参数说明.md").write_text(
        "\n".join(lines), encoding="utf-8")
