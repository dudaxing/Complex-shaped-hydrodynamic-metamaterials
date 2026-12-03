"""Build a Publication-Grade 5-Stage Conceptual Flowchart of the Entire Paper:
  paper/figures/paper_conceptual_flowchart.{png,pdf}

Maps the complete logical arc of our Nature Communications manuscript:
  Stage 1: Hidden Physical Breakdown Diagnosis (Lattice Coupling, R1/R2 Distortion, D4 Ceiling)
  Stage 2: Microscale Full-Tensor Physics & 5-Member Super-Shape Integration
  Stage 3: Physics-Constrained AI Discovery, Layer-3 Adjoint Opt & Lattice Symmetry Law (D4 vs D6)
  Stage 4: Macro-Micro Closed-Loop Co-Design (MF-DCO) & D4-Equivariant 3x3 Interfacial Coupling
  Stage 5: Full-Scale Validation, M25/Tolerance/3D Brinkman/Finite-Re Robustness & Deliverables
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = os.path.join(os.path.dirname(__file__), "figures")


def _draw_band(ax, x0, y0, w, h, title, bg_col, border_col, title_bg):
    """Draw a rounded stage container band with a crisp left/top stage header pill."""
    band = FancyBboxPatch(
        (x0, y0), w, h,
        boxstyle="round,pad=0.35,rounding_size=1.2",
        facecolor=bg_col, edgecolor=border_col, linewidth=1.6, zorder=1,
    )
    ax.add_patch(band)
    # Top title pill spanning inside band top edge
    pill = FancyBboxPatch(
        (x0 + 1.0, y0 + h - 2.65), w - 2.0, 2.25,
        boxstyle="round,pad=0.15,rounding_size=0.65",
        facecolor=title_bg, edgecolor="none", zorder=2,
    )
    ax.add_patch(pill)
    ax.text(x0 + 2.0, y0 + h - 1.52, title, ha="left", va="center",
            fontsize=10.6, fontweight="bold", color="white", zorder=3)


def _draw_card(ax, x0, y0, w, h, title, lines, accent_col, badge=None, badge_col=None):
    """Draw a clean white sub-module card with colored top accent strip, bullets, and optional KPI pill."""
    card = FancyBboxPatch(
        (x0, y0), w, h,
        boxstyle="round,pad=0.2,rounding_size=0.85",
        facecolor="white", edgecolor=accent_col, linewidth=1.15, zorder=4,
    )
    ax.add_patch(card)
    # Subtle top bar inside card
    bar = FancyBboxPatch(
        (x0 + 0.12, y0 + h - 2.45), w - 0.24, 2.33,
        boxstyle="round,pad=0.05,rounding_size=0.65",
        facecolor=accent_col, alpha=0.13, edgecolor="none", zorder=5,
    )
    ax.add_patch(bar)
    ax.text(x0 + 0.9, y0 + h - 1.28, title, ha="left", va="center",
            fontsize=9.2, fontweight="bold", color="#0F172A", zorder=6)

    # Body bullets
    y_cur = y0 + h - 3.35
    line_step = (h - (4.9 if badge else 3.8)) / max(len(lines), 1)
    for ln in lines:
        ax.text(x0 + 0.9, y_cur, ln, ha="left", va="top",
                fontsize=7.95, color="#1E293B", zorder=6, linespacing=1.22)
        y_cur -= line_step

    # Optional bottom KPI badge pill
    if badge:
        bc = badge_col if badge_col else accent_col
        pill = FancyBboxPatch(
            (x0 + 0.85, y0 + 0.55), w - 1.70, 1.75,
            boxstyle="round,pad=0.08,rounding_size=0.5",
            facecolor=bc, alpha=0.14, edgecolor=bc, linewidth=0.85, zorder=6,
        )
        ax.add_patch(pill)
        ax.text(x0 + 0.5 * w, y0 + 1.42, badge, ha="center", va="center",
                fontsize=7.85, fontweight="bold", color=bc, zorder=7)


def _arrow(ax, p1, p2, col="#334155", lw=1.7, ls="-", rad=0.0, style="-|>", ms=13, z=10):
    arr = FancyArrowPatch(
        p1, p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=style, mutation_scale=ms,
        color=col, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(arr)


def build_paper_flowchart():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "Noto Sans SC", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    fig = plt.figure(figsize=(18.6, 14.0), dpi=240)
    ax = fig.add_axes([0.008, 0.008, 0.984, 0.984])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # ==========================================================================
    # HEADER BANNER
    # ==========================================================================
    hdr = FancyBboxPatch(
        (1.2, 94.0), 97.6, 5.1,
        boxstyle="round,pad=0.2,rounding_size=1.0",
        facecolor="#0F172A", edgecolor="none", zorder=1,
    )
    ax.add_patch(hdr)
    ax.text(50.0, 97.35,
            "复杂形状流体超构材料：整篇文章科学逻辑与闭环方法流程图",
            ha="center", va="center", fontsize=15.0, fontweight="bold", color="white", zorder=2)
    ax.text(50.0, 95.15,
            "物理失效机制诊断  →  5 成员微观几何集成  →  物理约束 AI 与晶格对称律  →  宏观-微观多保真闭环与界面耦合  →  全尺度鲁棒及 3D 物理验证",
            ha="center", va="center", fontsize=9.2, color="#CBD5E1", zorder=2)

    # ==========================================================================
    # STAGE 1: PROBLEM DIAGNOSIS (Y = 77.2 .. 92.2)
    # ==========================================================================
    _draw_band(ax, 1.4, 77.2, 97.2, 14.9,
               "阶段一 · 科学问题诊断：固定晶格功能单元组装的三重隐蔽物理失效（Fig. 1, Notes S1 & S3）",
               bg_col="#FEF2F2", border_col="#DC2626", title_bg="#B91C1C")

    _draw_card(ax, 2.8, 78.2, 30.2, 10.6,
               "① 微尺度晶格-流道耦合失效",
               [
                   "• 原地旋转破坏解析旋转公式 $\\mathbf{R}\\mathbf{K}(0)\\mathbf{R}^\\top$",
                   "• $45^\\circ$ 强各向异性骤降 93%，主轴被晶格锁定",
                   "• 原文表观误差 3.5–6.4% 掩盖真实误差 22–73%",
               ],
               accent_col="#DC2626",
               badge="真实 $d_{\\mathrm{SPD}}=0.63\\!-\\!1.17$ | 单胞压差 RMS 8–45 mPa")

    _draw_card(ax, 34.9, 78.2, 30.2, 10.6,
               "② 内外界面 $R_1/R_2$ 非周期畸变",
               [
                   "• 壳层微柱与背景方柱跨界阻抗剧烈跳变",
                   "• 孤立 $1\\times 1$ 周期假设失效，触发非对称旁路绕流",
                   "• 界面有效张量非对称度飙升至 1.8%–5.8%",
               ],
               accent_col="#DC2626",
               badge="界面 $d_{\\mathrm{SPD}}$ 暴增 3.5×–17.2× | 各向异性畸变 +42.8%")

    _draw_card(ax, 67.0, 78.2, 30.2, 10.6,
               "③ $D_4$ 晶格死区与工艺约束缺失",
               [
                   "• 正方 $D_4$ 晶格在 $22.5^\\circ$ 存在固有各向异性低谷",
                   "• 原文 $60^\\circ$ 旋转器仅实现 $+31.7^\\circ$（滞后 $28.3^\\circ$）",
                   "• 旋转尖角过细或邻胞干涉，缺乏光刻/DRIE 保障",
               ],
               accent_col="#DC2626",
               badge="基准全 6 器件综合误差 $L=0.312$ | 9 算例均值 28.9%")

    # Stage 1 -> Stage 2 arrows
    for xc in (17.9, 50.0, 82.1):
        _arrow(ax, (xc, 76.85), (xc, 74.05), col="#B91C1C", lw=2.0)

    # ==========================================================================
    # STAGE 2: MICROSCALE PHYSICS & 5-MEMBER INTEGRATION (Y = 58.6 .. 73.7)
    # ==========================================================================
    _draw_band(ax, 1.4, 58.6, 97.2, 15.1,
               "阶段二 · 微尺度物理基座：固定晶格全张量 Stokes 均质化与 5 成员超形状集成（Fig. 2, Note S3）",
               bg_col="#EFF6FF", border_col="#2563EB", title_bg="#1D4ED8")

    _draw_card(ax, 2.8, 59.6, 29.0, 10.8,
               "固定晶格全张量 Stokes 求解器",
               [
                   "• 精确切割网格无滑移周期求解（$N=40$ 建库）",
                   "• $N=150$ PARDISO 独立复核（残差 $\\leq 4.6\\times 10^{-13}$）",
                   "• 仿射不变黎曼距 $d_{\\mathrm{SPD}}$ + 严格双重 $\\geq 8.0\\,\\mu\\mathrm{m}$ 护栏",
               ],
               accent_col="#2563EB",
               badge="$h_{\\mathrm{eff}}\\geq 8.0\\,\\mu\\mathrm{m}$ & $g_{\\min}\\geq 8.0\\,\\mu\\mathrm{m}$ | 0 重叠")

    _draw_card(ax, 34.4, 59.6, 31.4, 10.8,
               "5 成员独立探索（S1–S5 vs. S0 矩形）",
               [
                   "• S1 椭圆（$L_2$ 无尖角）| S2 胶囊（0% 缩颈，覆盖率 #1）",
                   "• S3 超椭圆（单族体积 #1: 52.9）| S4 鱼形（流线非对称）",
                   "• S5 Gielis-9D（9 维连续形态，占领 $22.5^\\circ$ 前沿）",
               ],
               accent_col="#2563EB",
               badge="230,591 条严格全张量样本 | 揭示 $\\geq 8\\,\\mu\\mathrm{m}$ 排名翻转")

    _draw_card(ax, 68.4, 59.6, 28.8, 10.8,
               "5 成员同时集成（超加性协同）",
               [
                   "• 4 大成员贡献不可替代的独占 3D $\\mathrm{SPD}(2)$ 体素",
                   "• 6/6 器件壳层单胞匹配误差全面低于任意单族",
                   "• 纯非矩形（0% Rect）全器件均损降至 $L=0.0483$",
               ],
               accent_col="#2563EB",
               badge="严格 3D 体积 +69.8%（几何 +194% vs. 原文）")

    # Horizontal arrows inside Stage 2
    _arrow(ax, (31.9, 65.0), (34.2, 65.0), col="#1D4ED8", lw=1.8)
    _arrow(ax, (65.9, 65.0), (68.2, 65.0), col="#1D4ED8", lw=1.8)

    # Stage 2 -> Stage 3 arrows
    for xc in (17.9, 50.0, 82.1):
        _arrow(ax, (xc, 58.25), (xc, 55.45), col="#1D4ED8", lw=2.0)

    # ==========================================================================
    # STAGE 3: AI DISCOVERY, LAYER-3 ADJOINT OPT & LATTICE SYMMETRY (Y = 39.8 .. 55.1)
    # ==========================================================================
    _draw_band(ax, 1.4, 39.8, 97.2, 15.3,
               "阶段三 · 物理约束 AI 探索、可微连续场优化与晶格对称群突破（Fig. 3, Notes S4 & S5）",
               bg_col="#F5F3FF", border_col="#7C3AED", title_bg="#6D28D9")

    _draw_card(ax, 2.8, 40.8, 29.8, 11.0,
               "Active-Gielis-9D 闭环主动发现",
               [
                   "• CUDA 5 成员 Matrix-Log SPD 代理 $\\hat{\\mathbf{K}}=K_0\\exp(\\mathbf{S})$",
                   "• 100% 保证正定对称（验证均值 $d_{\\mathrm{SPD}}=0.040$）",
                   "• 6 轮主动学习 + 24 核并行 CMA-ES（70,864 库）",
               ],
               accent_col="#7C3AED",
               badge="$22.5^\\circ$ 纪录 $d_{N150}=0.6979$ | 闭环主动探索")

    _draw_card(ax, 34.8, 40.8, 30.2, 11.0,
               "TOMAS Layer-3 离散伴随连续场优化",
               [
                   "• 可微代理嵌入精确伴随 $50\\times 50$ Q1-FEM Darcy",
                   "• 伴随梯度有限差分精度验证 $3.15\\times 10^{-8}$",
                   "• 联合优化 4,326–6,076 连续 DOF（$h\\geq 8.1, g\\geq 8.5\\,\\mu\\mathrm{m}$）",
               ],
               accent_col="#7C3AED",
               badge="圆形斗篷 $L=0.0215$（较离散再降 44.6%，较原文 -92.2%）")

    _draw_card(ax, 67.2, 40.8, 30.0, 11.0,
               "突破正方 $D_4$ 天花板：对称群定律",
               [
                   "• 错排双百叶（22,224 库）：壁面阻力翻倍劣化（$d=0.835$）",
                   "• 等面积六角 $D_6$（$a_{\\mathrm{hex}}=85.97\\,\\mu\\mathrm{m}$，15,573 库）：",
                   "  高各向异性主峰切换为精确 $60^\\circ$ 周期（$0^\\circ, 60^\\circ$）",
               ],
               accent_col="#7C3AED",
               badge="六角 $D_6$ 未补偿纯 Log $60^\\circ$ 旋转提升至 $+47.48^\\circ$")

    # Horizontal transfer arrow from Active-Gielis-9D surrogate to Layer-3
    _arrow(ax, (32.7, 46.3), (34.6, 46.3), col="#6D28D9", lw=1.7)

    # Stage 3 -> Stage 4 arrows
    for xc in (17.9, 50.0, 82.1):
        _arrow(ax, (xc, 39.45), (xc, 36.65), col="#6D28D9", lw=2.0)

    # ==========================================================================
    # STAGE 4: MACRO-MICRO CO-DESIGN & 3x3 INTERFACIAL COUPLING (Y = 20.8 .. 36.3)
    # ==========================================================================
    _draw_band(ax, 1.4, 20.8, 97.2, 15.5,
               "阶段四 · 宏观-微观多保真闭环协同设计与 $R_1/R_2$ 非周期界面补偿（Figs. 1, 4–5, Notes S1 & S6）",
               bg_col="#F0FDFA", border_col="#0D9488", title_bg="#0F766E")

    _draw_card(ax, 2.8, 21.9, 29.0, 11.1,
               "全局可逆单位行列式预补偿映射",
               [
                   "• 解析逆映射消除奇异（FD 雅可比误差 $\\leq 8.2\\times 10^{-10}$）",
                   "• 4D 径向映射（斗篷/聚焦）| 5D 角度预补偿（复杂斗篷）",
                   "• 7D 螺旋映射主动抵消 $60^\\circ$ 旋转器晶格滞后",
               ],
               accent_col="#0D9488",
               badge="严格 $\\det(\\mathbf{K}^*/K_0)\\equiv 1$ | 零外部阻抗失配")

    _draw_card(ax, 34.4, 21.9, 31.2, 11.1,
               "2-Pass 全矩阵多保真协同（MF-DCO）",
               [
                   "• 低保真 Darcy FEM $\\leftrightarrow$ 高保真 $1000\\times 1000$ Stokes EM",
                   "• 矩阵差异修正 $\\Delta\\mathbf{C}=\\mathbf{C}_{\\mathrm{EM}}-\\mathbf{C}_{\\mathrm{Darcy}}$ 迭代补偿",
                   "• 仅需 2 轮即可将内核误差收敛至亚百分比精度",
               ],
               accent_col="#0D9488",
               badge="6 器件内核增益误差 31.2% → 0.57% | 闭环迭代反馈")

    _draw_card(ax, 68.2, 21.9, 29.0, 11.1,
               "精确 $D_4$ 等变 $3\\times 3$ 非周期代理",
               [
                   "• 1,380 个精确 $90\\times 90$ 超胞（均匀残差 0.0，等变 $2.3\\times 10^{-10}$）",
                   "• $R_1/R_2$ 界面预测误差大降 -76.8%（$0.230\\to 0.053$）",
                   "• 界面微调直接改善 4/5 器件全尺度内核均匀性",
               ],
               accent_col="#0D9488",
               badge="界面耦合降 43–75% | Core CV 最高再降 -9.1%")

    # Horizontal arrows connecting Macro Maps -> MF-DCO -> 3x3 Interface Refinement
    _arrow(ax, (31.9, 27.4), (34.2, 27.4), col="#0F766E", lw=1.8)
    _arrow(ax, (65.7, 27.4), (68.0, 27.4), col="#0F766E", lw=1.8)

    # Stage 4 -> Stage 5 arrows
    for xc in (15.0, 38.8, 62.5, 86.2):
        _arrow(ax, (xc, 20.45), (xc, 17.65), col="#0F766E", lw=2.0)

    # ==========================================================================
    # STAGE 5: FULL-SCALE VALIDATION & REAL-WORLD ROBUSTNESS (Y = 1.4 .. 17.3)
    # ==========================================================================
    _draw_band(ax, 1.4, 1.4, 97.2, 15.9,
               "阶段五 · 全尺度多物理场独立验证、制造鲁棒性与 Nature Communications 完整交付（Figs. 4–6, S1–S3, Notes S2 & S7–S8）",
               bg_col="#ECFDF5", border_col="#059669", title_bg="#047857")

    _draw_card(ax, 2.8, 2.5, 22.8, 11.4,
               "全 6 器件全向 & 9 算例 1:1 对比",
               [
                   "• 全 6 器件全向损 $L$ 均值 -84.4%",
                   "• 内核谱误差 $J$ 均值暴降 -93.9%",
                   "• 原文 9 算例误差 28.9% → 2.61%",
               ],
               accent_col="#059669",
               badge="圆形转角 +55.6° | 复杂 +22.51°")

    _draw_card(ax, 26.8, 2.5, 22.8, 11.4,
               "M25 收敛 & 晶圆刻蚀容差",
               [
                   "• $1250\\times 1250$（340 万 DOF）6/6 更优",
                   "• 均损单调收敛 $0.0486\\to 0.0422$",
                   "• $\\pm 0.5/\\pm 1.0\\,\\mu\\mathrm{m}$ 刻蚀零堵塞",
               ],
               accent_col="#059669",
               badge="容差下 6/6 保持 72–91% 提升")

    _draw_card(ax, 50.8, 2.5, 22.8, 11.4,
               "真实 3D 微流控物理扩展",
               [
                   "• 2.5D Brinkman（$H=50\\,\\mu\\mathrm{m}$ 浅芯片）",
                   "• 零重调直接降损 53.4%–70.8%",
                   "• 有限 $Re$ NS：$Re_p\\leq 10$ 非互易 & $Re_p\\leq 2$ 稳健",
               ],
               accent_col="#059669",
               badge="跨 2D→3D & 惯性流稳健迁移")

    _draw_card(ax, 74.8, 2.5, 22.4, 11.4,
               "光刻级蓝图 & 完整投稿包",
               [
                   "• 全 6 器件 $50\\times 50$ CAD 与掩模",
                   "• 6 张 180 mm 矢量主图 + 6 表",
                   "• 完整英文正文/SI + 23 真实 DOI",
               ],
               accent_col="#059669",
               badge="6/6 严格 ≥8.0 μm | 100% 可复现")

    out_png = os.path.join(OUT_DIR, "paper_conceptual_flowchart.png")
    out_pdf = os.path.join(OUT_DIR, "paper_conceptual_flowchart.pdf")
    fig.savefig(out_png, dpi=240)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_png} & .pdf", flush=True)
    return out_png


if __name__ == "__main__":
    build_paper_flowchart()
