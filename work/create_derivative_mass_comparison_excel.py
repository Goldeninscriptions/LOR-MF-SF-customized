#!/usr/bin/env python3
"""Create the K/P and exact/Greville derivative-mass comparison workbook."""

from __future__ import annotations

import csv
from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


ROOT = Path(__file__).resolve().parents[1]
NEW_SUMMARY = ROOT / "work/results/derivative_mass_condition_batch_2d/summary.tsv"
P_SUMMARY = ROOT / "work/results/eps_derivative_greville_condition_batch_2d/summary.tsv"
OUTPUT = ROOT / "work/results/derivative_mass_condition_batch_2d/condition_number_comparison_2d.xlsx"
PS = tuple(range(3, 8))
NS = (4, 8, 16, 32, 64, 128, 256, 512, 1024)

BLUE = "1F4E78"
LIGHT_BLUE = "D9EAF7"
LIGHT_GREEN = "E2F0D9"
LIGHT_ORANGE = "FCE4D6"
LIGHT_YELLOW = "FFF2CC"
WHITE = "FFFFFF"
GRID = Side(style="thin", color="B7B7B7")


def read_tsv(path: Path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def f(row, key):
    value = row.get(key, "")
    return float(value) if value not in ("", None) else None


def i(row, key):
    value = row.get(key, "")
    return int(value) if value not in ("", None) else None


new_rows = read_tsv(NEW_SUMMARY)
p_rows = read_tsv(P_SUMMARY)
if len(new_rows) != 225 or any(row["status"] != "success" for row in new_rows):
    raise RuntimeError("The derivative-mass batch must contain 225 successful rows")
if len(p_rows) != 90:
    raise RuntimeError("The derivative-Greville P batch must contain 90 rows")

new = {(i(r, "p"), i(r, "n"), r["target"]): r for r in new_rows}
old = {(i(r, "p"), i(r, "Ex"), r["target"]): r for r in p_rows}
expected_new = {(p, n, t) for p in PS for n in NS for t in
                ("k", "exact_dx", "greville_dx", "exact_dy", "greville_dy")}
expected_old = {(p, n, t) for p in PS for n in NS for t in ("p", "pinv_k")}
if set(new) != expected_new or set(old) != expected_old:
    raise RuntimeError("Input summaries do not contain exactly the expected parameter grid")


def combined(p, n):
    k = new[p, n, "k"]
    ex = new[p, n, "exact_dx"]
    ey = new[p, n, "exact_dy"]
    gx = new[p, n, "greville_dx"]
    gy = new[p, n, "greville_dy"]
    prow = old[p, n, "p"]
    pk = old[p, n, "pinv_k"]
    m_min = min(f(ex, "lambda_min"), f(ey, "lambda_min"))
    m_max = max(f(ex, "lambda_max"), f(ey, "lambda_max"))
    t_min = min(f(gx, "lambda_min"), f(gy, "lambda_min"))
    t_max = max(f(gx, "lambda_max"), f(gy, "lambda_max"))
    kappa_k = f(k, "condition_number")
    kappa_p = f(prow, "condition_number")
    kappa_m = m_max / m_min
    kappa_t = t_max / t_min
    mass_stability = any(r["eps_min_criterion"] == "ritz_stability"
                         for r in (ex, ey, gx, gy))
    return {
        "p": p, "n": n,
        "k": kappa_k, "pcond": kappa_p, "p_over_k": kappa_p / kappa_k,
        "pinvk": f(pk, "condition_number"),
        "m_min": m_min, "m_max": m_max, "mcond": kappa_m,
        "t_min": t_min, "t_max": t_max, "tcond": kappa_t,
        "t_over_m": kappa_t / kappa_m,
        "exact_dx_cond": f(ex, "condition_number"),
        "exact_dy_cond": f(ey, "condition_number"),
        "greville_dx_cond": f(gx, "condition_number"),
        "greville_dy_cond": f(gy, "condition_number"),
        "mass_stability": mass_stability,
        "mass_max_min_error": max(f(r, "eps_relative_error_min")
                                  for r in (ex, ey, gx, gy)),
    }


data = {(p, n): combined(p, n) for p in PS for n in NS}
wb = Workbook()
wb.remove(wb.active)


def title_style(cell, fill=BLUE):
    cell.font = Font(color=WHITE, bold=True)
    cell.fill = PatternFill("solid", fgColor=fill)
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    cell.border = Border(left=GRID, right=GRID, top=GRID, bottom=GRID)


def body_style(cell, fill=None):
    cell.alignment = Alignment(horizontal="center", vertical="center")
    cell.border = Border(left=GRID, right=GRID, top=GRID, bottom=GRID)
    if fill:
        cell.fill = PatternFill("solid", fgColor=fill)


def finish_sheet(ws, freeze="B3", autofilter=None):
    ws.freeze_panes = freeze
    ws.sheet_view.showGridLines = False
    if autofilter:
        ws.auto_filter.ref = autofilter


def grouped_sheet(name, metrics):
    ws = wb.create_sheet(name)
    ws.cell(1, 1, "p")
    ws.merge_cells(start_row=1, start_column=1, end_row=2, end_column=1)
    title_style(ws.cell(1, 1))
    width = len(metrics)
    for block, n in enumerate(NS):
        start = 2 + block * width
        ws.merge_cells(start_row=1, start_column=start,
                       end_row=1, end_column=start + width - 1)
        ws.cell(1, start, f"{n}×{n}")
        title_style(ws.cell(1, start))
        for offset, (_, label) in enumerate(metrics):
            cell = ws.cell(2, start + offset, label)
            title_style(cell, "5B9BD5")
    for ridx, p in enumerate(PS, 3):
        ws.cell(ridx, 1, p)
        body_style(ws.cell(ridx, 1), LIGHT_BLUE)
        for block, n in enumerate(NS):
            record = data[p, n]
            for offset, (key, _) in enumerate(metrics):
                cell = ws.cell(ridx, 2 + block * width + offset, record[key])
                body_style(cell, LIGHT_YELLOW if record["mass_stability"] and
                           key in {"mcond", "tcond", "t_over_m"} else None)
                cell.number_format = "0.000000E+00"
    ws.column_dimensions["A"].width = 8
    for col in range(2, 2 + len(NS) * width):
        ws.column_dimensions[get_column_letter(col)].width = 16
    ws.row_dimensions[1].height = 24
    ws.row_dimensions[2].height = 38
    finish_sheet(ws)
    return ws


overview_metrics = (
    ("k", "κ(K)"), ("pcond", "κ(P)"), ("p_over_k", "κ(P)/κ(K)"),
    ("mcond", "κ(Mₚ₋₁)"), ("tcond", "κ(TᵀM_gT)"),
    ("t_over_m", "κ(TᵀM_gT)/κ(Mₚ₋₁)"), ("pinvk", "κ(P⁻¹K)"),
)
grouped_sheet("条件数总览", overview_metrics)
grouped_sheet("P与K", (
    ("k", "κ(K)"), ("pcond", "κ(P)"),
    ("p_over_k", "κ(P)/κ(K)"), ("pinvk", "κ(P⁻¹K)"),
))
grouped_sheet("M与TMT", (
    ("mcond", "κ(Mₚ₋₁)"), ("tcond", "κ(TᵀM_gT)"),
    ("t_over_m", "κ(TᵀM_gT)/κ(Mₚ₋₁)"),
))

# Put the space distinction next to the main tables: the word "mass" in the
# stiffness factorization does not mean the ordinary scalar (p,p) mass matrix.
ws = wb.create_sheet("预条件子结构", 1)
structure_rows = [
    ("核心结论", "这里的“质量阵”不是原方程中通常的二维标量质量阵 M^(p,p)，而是梯度两个分量所在混合次数空间上的加权分块对角质量算子。"),
    ("原始解空间", "u_h ∈ V_h^(p,p) = S_x^p ⊗ S_y^p；K 和 P 最终都作用于该空间经过 Dirichlet 消元后的自由系数。"),
    ("x 导数空间", "∂_x u_h ∈ V_h^(p-1,p) = S_x^(p-1) ⊗ S_y^p。"),
    ("y 导数空间", "∂_y u_h ∈ V_h^(p,p-1) = S_x^p ⊗ S_y^(p-1)。"),
    ("整体梯度空间", "V_∇ = V_h^(p-1,p) ⊕ V_h^(p,p-1)，即两个不同混合次数空间的直和；不是单个 (p-1,p-1) 空间。"),
    ("精确内部质量算子", "𝓜_(p-1) = diag((1/2) M_x^(p-1,p), 2 M_y^(p,p-1))。1/2 与 2 来自物理域 (0,2)×(0,1)。"),
    ("Greville 近似", "𝓜_G = diag((1/2) T_xᵀ M_(g,x) T_x, 2 T_yᵀ M_(g,y) T_y)。T_x、T_y 分别在上述两个混合次数导数空间构造。"),
    ("精确刚度分解", "K = D_xᵀ[(1/2)M_x^(p-1,p)]D_x + D_yᵀ[2M_y^(p,p-1)]D_y = 𝓓ᵀ𝓜_(p-1)𝓓。"),
    ("当前预条件子", "P = D_xᵀ[(1/2)T_xᵀM_(g,x)T_x]D_x + D_yᵀ[2T_yᵀM_(g,y)T_y]D_y = 𝓓ᵀ𝓜_G𝓓。"),
    ("D 的空间映射", "𝓓=[D_x;D_y]：V_h^(p,p) → V_h^(p-1,p) ⊕ V_h^(p,p-1)。D 是含 knot-span 尺度的精确导数差分算子。"),
    ("不同于普通质量阵", "普通质量阵 M^(p,p) 计算 ∫u_hv_h，作用于标量 (p,p) 解空间；这里的 𝓜_(p-1) 与 𝓜_G 计算两个导数分量的 L² 内积，维数、次数、Greville 网格和边界处理均不同。"),
    ("边界约定", "只消去原始 (p,p) 解空间的 Dirichlet 边界自由度；导数空间的边界行/Greville 顶点不删除。"),
    ("实现说明", "程序可按 x、y 两项分别应用和累加，无须显式存储一个两倍尺寸的分块矩阵；但数学上的梯度空间仍然是上述直和结构。"),
]
ws.append(["项目", "说明"])
for cell in ws[1]:
    title_style(cell)
for topic, description in structure_rows:
    ws.append([topic, description])
    body_style(ws.cell(ws.max_row, 1), LIGHT_BLUE)
    body_style(ws.cell(ws.max_row, 2),
               LIGHT_YELLOW if topic in {"核心结论", "不同于普通质量阵"} else None)
    ws.cell(ws.max_row, 1).font = Font(bold=True)
    ws.cell(ws.max_row, 2).alignment = Alignment(wrap_text=True, vertical="top")
    ws.row_dimensions[ws.max_row].height = 42
ws.column_dimensions["A"].width = 24
ws.column_dimensions["B"].width = 115
finish_sheet(ws, "A2")

# Long-form extrema and audit data used to combine the two derivative blocks.
ws = wb.create_sheet("二维质量极值")
headers = ["p", "n", "λmin(Mₚ₋₁)", "λmax(Mₚ₋₁)", "κ(Mₚ₋₁)",
           "λmin(TᵀM_gT)", "λmax(TᵀM_gT)", "κ(TᵀM_gT)", "T/M 条件数比",
           "κ(Mx)", "κ(My)", "κ(TxᵀMgxTx)", "κ(TyᵀMgyTy)",
           "最小特征值判定", "四项最大最小特征对相对残差"]
ws.append(headers)
for cell in ws[1]:
    title_style(cell)
for p in PS:
    for n in NS:
        d = data[p, n]
        ws.append([p, n, d["m_min"], d["m_max"], d["mcond"],
                   d["t_min"], d["t_max"], d["tcond"], d["t_over_m"],
                   d["exact_dx_cond"], d["exact_dy_cond"],
                   d["greville_dx_cond"], d["greville_dy_cond"],
                   "含 Ritz stability" if d["mass_stability"] else "全部 residual",
                   d["mass_max_min_error"]])
        for c in ws[ws.max_row]:
            body_style(c, LIGHT_YELLOW if d["mass_stability"] else None)
        for c in ws[ws.max_row][2:13] + ws[ws.max_row][14:15]:
            c.number_format = "0.000000E+00"
for col, width in enumerate((8, 10, 18, 18, 18, 18, 18, 18, 18,
                             16, 16, 18, 18, 18, 24), 1):
    ws.column_dimensions[get_column_letter(col)].width = width
finish_sheet(ws, "A2", f"A1:O{ws.max_row}")

# Compact macro comparison and ratio trends.
ws = wb.create_sheet("宏观对比")
ws.append(["p", "n=4 κ(P)/κ(K)", "n=1024 κ(P)/κ(K)",
           "全 n 最小 P/K", "全 n 最大 P/K",
           "n=4 κ(TᵀM_gT)/κ(Mₚ₋₁)", "n=1024 T/M",
           "全 n 最小 T/M", "全 n 最大 T/M", "κ(P⁻¹K), n=1024"])
for cell in ws[1]:
    title_style(cell)
for p in PS:
    pk = [data[p, n]["p_over_k"] for n in NS]
    tm = [data[p, n]["t_over_m"] for n in NS]
    ws.append([p, pk[0], pk[-1], min(pk), max(pk),
               tm[0], tm[-1], min(tm), max(tm), data[p, 1024]["pinvk"]])
    for cell in ws[ws.max_row]:
        body_style(cell)
    for cell in ws[ws.max_row][1:]:
        cell.number_format = "0.0000"

notes_start = ws.max_row + 3
notes = [
    ("空间结构", "K/P 作用于原始 (p,p) 解空间，但其内部“质量阵”作用于 (p-1,p)⊕(p,p-1) 梯度空间；不是普通 (p,p) 标量质量阵，也不是单个 (p-1,p-1) 质量阵。"),
    ("整体定义", "Mₚ₋₁ 与 TᵀM_gT 均按二维梯度空间的加权分块对角矩阵合成；dx/dy 权重已在原始特征值中包含。"),
    ("P 与 K", "κ(P) 与 κ(K) 的数量级总体相近，但比值依赖 p 和 n；κ(P) 较小并不是预条件有效性的必要条件。"),
    ("真正的预条件指标", "κ(P⁻¹K) 在网格加密时基本稳定，但随 p 上升：约从 p=3 的 4.12 增至 p=7 的 13.91。"),
    ("质量矩阵对比", "TᵀM_gT 的标准条件数始终高于精确 Mₚ₋₁；大网格时 T/M 比约为 2.67、3.56、4.58、5.51、6.57（p=3…7）。"),
    ("网格趋势", "固定 p 后，两个质量矩阵的条件数随 n 增大趋于平台；主要恶化来自次数 p，而不是持续的 h 依赖。"),
    ("精度提示", "黄色项目的最小特征值由长窗口 Ritz 稳定性判据接受；高阶大网格的相对残差最高接近 10⁻²，适合宏观趋势比较，不宜解读过多有效数字。"),
    ("解释边界", "单个矩阵的标准条件数依赖所选系数基。M 与 TᵀM_gT 各自条件数的差异不能替代二者的广义谱等价分析。"),
]
for offset, (topic, text) in enumerate(notes):
    row = notes_start + offset
    ws.cell(row, 1, topic)
    ws.cell(row, 2, text)
    ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=10)
    title_style(ws.cell(row, 1), "5B9BD5")
    body_style(ws.cell(row, 2), LIGHT_YELLOW if topic == "精度提示" else None)
    ws.cell(row, 2).alignment = Alignment(wrap_text=True, vertical="top")
    ws.row_dimensions[row].height = 36
for col in range(1, 11):
    ws.column_dimensions[get_column_letter(col)].width = 18
ws.column_dimensions["A"].width = 20
finish_sheet(ws, "A2")

# Ratio trend chart data and charts, kept separate from the presentation table.
chart_start = notes_start + len(notes) + 3
ws.cell(chart_start, 1, "n")
for idx, p in enumerate(PS, 2):
    ws.cell(chart_start, idx, f"P/K, p={p}")
    ws.cell(chart_start, idx + 6, f"T/M, p={p}")
for row_offset, n in enumerate(NS, 1):
    ws.cell(chart_start + row_offset, 1, n)
    for idx, p in enumerate(PS, 2):
        ws.cell(chart_start + row_offset, idx, data[p, n]["p_over_k"])
        ws.cell(chart_start + row_offset, idx + 6, data[p, n]["t_over_m"])
chart1 = LineChart()
chart1.title = "κ(P)/κ(K) 随网格变化"
chart1.x_axis.title = "n"
chart1.y_axis.title = "条件数比"
chart1.add_data(Reference(ws, min_col=2, max_col=6, min_row=chart_start,
                          max_row=chart_start + len(NS)), titles_from_data=True)
chart1.set_categories(Reference(ws, min_col=1, min_row=chart_start + 1,
                                max_row=chart_start + len(NS)))
chart1.height, chart1.width = 8, 15
ws.add_chart(chart1, f"A{chart_start + len(NS) + 2}")
chart2 = LineChart()
chart2.title = "κ(TᵀM_gT)/κ(Mₚ₋₁) 随网格变化"
chart2.x_axis.title = "n"
chart2.y_axis.title = "条件数比"
chart2.add_data(Reference(ws, min_col=8, max_col=12, min_row=chart_start,
                          max_row=chart_start + len(NS)), titles_from_data=True)
chart2.set_categories(Reference(ws, min_col=1, min_row=chart_start + 1,
                                max_row=chart_start + len(NS)))
chart2.height, chart2.width = 8, 15
ws.add_chart(chart2, f"I{chart_start + len(NS) + 2}")


def raw_sheet(name, rows):
    ws = wb.create_sheet(name)
    headers = list(rows[0].keys())
    ws.append(headers)
    for cell in ws[1]:
        title_style(cell)
    for row in rows:
        values = []
        for key in headers:
            value = row[key]
            if value == "":
                values.append(None)
            else:
                try:
                    values.append(float(value) if any(ch in value for ch in ".eE") else int(value))
                except ValueError:
                    values.append(value)
        ws.append(values)
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.border = Border(bottom=Side(style="hair", color="D9D9D9"))
    for idx, header in enumerate(headers, 1):
        width = 55 if "file" in header else max(12, min(24, len(header) + 2))
        ws.column_dimensions[get_column_letter(idx)].width = width
    finish_sheet(ws, "A2", f"A1:{get_column_letter(len(headers))}{len(rows)+1}")


raw_sheet("质量计算原始数据", new_rows)
raw_sheet("P计算原始数据", p_rows)

ws = wb.create_sheet("说明")
explanations = [
    ("工作簿", "二维 K/P 与导数空间质量矩阵标准谱条件数对比"),
    ("新数据源", str(NEW_SUMMARY)),
    ("P 数据源", str(P_SUMMARY)),
    ("物理域", "(0,2)×(0,1)，dx/dy 几何权重分别为 1/2 与 2"),
    ("空间关系", "D: V^(p,p) → V^(p-1,p) ⊕ V^(p,p-1)；K/P 作用于原始解空间，内部质量算子作用于梯度直和空间"),
    ("重要区别", "本表中的 Mₚ₋₁ 与 TᵀM_gT 不是原问题通常的标量质量阵 M^(p,p)，也不是单一 (p-1,p-1) 空间的质量阵"),
    ("Mₚ₋₁", "diag((1/2) Mx^(p-1,p), 2 My^(p,p-1))"),
    ("TᵀM_gT", "diag((1/2) TxᵀMg,xTx, 2 TyᵀMg,yTy)"),
    ("组合方法", "分块对角矩阵 λmin 取两块最小值，λmax 取两块最大值，再计算 λmax/λmin"),
    ("谱问题", "所有单矩阵条件数均来自标准 Hermitian EPS；不是广义条件数"),
    ("黄色标记", "至少一个质量块的最小特征值由 Ritz stability 判据接受"),
    ("生成脚本", str(Path(__file__).resolve())),
]
for row in explanations:
    ws.append(row)
for cell in ws[1]:
    title_style(cell)
for row in range(2, ws.max_row + 1):
    body_style(ws.cell(row, 1), LIGHT_BLUE)
    body_style(ws.cell(row, 2))
    ws.cell(row, 2).alignment = Alignment(wrap_text=True, vertical="top")
ws.column_dimensions["A"].width = 18
ws.column_dimensions["B"].width = 110
finish_sheet(ws, "A2")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
wb.save(OUTPUT)
print(OUTPUT)
