#!/usr/bin/env python3
"""Build the original (p,p) mass / Greville mass condition workbook."""

from __future__ import annotations

import csv
from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "work/results/eps_original_mass_condition_batch_2d/summary.tsv"
OUTPUT = SOURCE.parent / "original_mass_condition_numbers_2d.xlsx"
PS = tuple(range(3, 8))
NS = (4, 8, 16, 32, 64, 128, 256, 512, 1024)
TARGETS = ("m", "pm", "pminv_m")

BLUE = "1F4E78"
MID_BLUE = "5B9BD5"
LIGHT_BLUE = "D9EAF7"
LIGHT_GREEN = "E2F0D9"
YELLOW = "FFF2CC"
ORANGE = "FCE4D6"
WHITE = "FFFFFF"
GRID = Side(style="thin", color="B7B7B7")


def read_rows():
    with SOURCE.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if len(rows) != 135 or any(r["status"] != "success" for r in rows):
        raise RuntimeError("Expected exactly 135 successful results")
    keyed = {(int(r["p"]), int(r["n"]), r["target"]): r for r in rows}
    expected = {(p, n, t) for p in PS for n in NS for t in TARGETS}
    if set(keyed) != expected:
        raise RuntimeError("Result grid is incomplete or contains duplicates")
    return rows, keyed


rows, data = read_rows()


def number(row, key):
    return float(row[key])


def integer(row, key):
    return int(row[key])


def style_header(cell, fill=BLUE):
    cell.font = Font(color=WHITE, bold=True)
    cell.fill = PatternFill("solid", fgColor=fill)
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    cell.border = Border(left=GRID, right=GRID, top=GRID, bottom=GRID)


def style_body(cell, fill=None):
    cell.alignment = Alignment(horizontal="center", vertical="center")
    cell.border = Border(left=GRID, right=GRID, top=GRID, bottom=GRID)
    if fill:
        cell.fill = PatternFill("solid", fgColor=fill)


def finish(ws, freeze="B3", filter_ref=None):
    ws.freeze_panes = freeze
    ws.sheet_view.showGridLines = False
    if filter_ref:
        ws.auto_filter.ref = filter_ref


wb = Workbook()
wb.remove(wb.active)

# Main horizontal table, matching the prior workbook convention.
ws = wb.create_sheet("条件数总览")
metrics = (
    ("m", "κ(M)"),
    ("pm", "κ(P_m)"),
    ("ratio", "κ(P_m)/κ(M)"),
    ("pminv_m", "κ(P_m⁻¹M)"),
)
ws.cell(1, 1, "p")
ws.merge_cells(start_row=1, start_column=1, end_row=2, end_column=1)
style_header(ws.cell(1, 1))
for block, n in enumerate(NS):
    start = 2 + block * len(metrics)
    ws.merge_cells(start_row=1, start_column=start,
                   end_row=1, end_column=start + len(metrics) - 1)
    ws.cell(1, start, f"{n}×{n}")
    style_header(ws.cell(1, start))
    for offset, (_, label) in enumerate(metrics):
        ws.cell(2, start + offset, label)
        style_header(ws.cell(2, start + offset), MID_BLUE)
for row_index, p in enumerate(PS, 3):
    ws.cell(row_index, 1, p)
    style_body(ws.cell(row_index, 1), LIGHT_BLUE)
    for block, n in enumerate(NS):
        m = number(data[p, n, "m"], "condition_number")
        pm = number(data[p, n, "pm"], "condition_number")
        values = (m, pm, pm / m,
                  number(data[p, n, "pminv_m"], "condition_number"))
        for offset, value in enumerate(values):
            cell = ws.cell(row_index, 2 + block * len(metrics) + offset, value)
            criterion = data[p, n, TARGETS[min(offset, 2)]]["eps_min_criterion"] \
                if offset != 2 else ("ritz_stability" if
                    data[p, n, "m"]["eps_min_criterion"] == "ritz_stability" or
                    data[p, n, "pm"]["eps_min_criterion"] == "ritz_stability"
                    else "residual")
            style_body(cell, YELLOW if criterion == "ritz_stability" else None)
            cell.number_format = "0.000000E+00"
ws.column_dimensions["A"].width = 8
for column in range(2, 2 + len(NS) * len(metrics)):
    ws.column_dimensions[get_column_letter(column)].width = 17
ws.row_dimensions[2].height = 36
finish(ws)

# Long-form condition and eigenvalue audit sheet.
ws = wb.create_sheet("谱极值与精度")
headers = ["p", "n", "target", "谱问题", "MPI ranks", "DOFs",
           "λmin", "λmax", "条件数", "min迭代", "max迭代",
           "min相对误差", "max相对误差", "最小特征值判据",
           "min reason", "max reason"]
ws.append(headers)
for cell in ws[1]:
    style_header(cell)
for p in PS:
    for n in NS:
        for target in TARGETS:
            r = data[p, n, target]
            ws.append([p, n, target, r["spectral_problem"],
                       integer(r, "mpi_ranks"), integer(r, "total_dofs"),
                       number(r, "lambda_min"), number(r, "lambda_max"),
                       number(r, "condition_number"),
                       integer(r, "eps_iterations_min"),
                       integer(r, "eps_iterations_max"),
                       number(r, "eps_relative_error_min"),
                       number(r, "eps_relative_error_max"),
                       r["eps_min_criterion"], integer(r, "eps_reason_min"),
                       integer(r, "eps_reason_max")])
            fill = YELLOW if r["eps_min_criterion"] == "ritz_stability" else None
            for cell in ws[ws.max_row]:
                style_body(cell, fill)
            for cell in ws[ws.max_row][6:13]:
                cell.number_format = "0.000000E+00"
for idx, width in enumerate((7, 9, 13, 30, 11, 14, 18, 18, 18, 12, 12,
                             18, 18, 20, 12, 12), 1):
    ws.column_dimensions[get_column_letter(idx)].width = width
finish(ws, "A2", f"A1:P{ws.max_row}")

# Time table: seconds and hours are both explicit.
ws = wb.create_sheet("运行时间")
headers = ["p", "n", "target", "MPI ranks", "构造时间(s)",
           "λmin EPS(s)", "λmax EPS(s)", "EPS总时间(s)", "EPS总时间(h)",
           "min迭代", "max迭代", "最小特征值判据"]
ws.append(headers)
for cell in ws[1]:
    style_header(cell)
for p in PS:
    for n in NS:
        for target in TARGETS:
            r = data[p, n, target]
            total = number(r, "time_eps_total_s")
            ws.append([p, n, target, integer(r, "mpi_ranks"),
                       number(r, "time_construction_s"),
                       number(r, "time_eps_min_s"),
                       number(r, "time_eps_max_s"), total, total / 3600.0,
                       integer(r, "eps_iterations_min"),
                       integer(r, "eps_iterations_max"),
                       r["eps_min_criterion"]])
            fill = YELLOW if r["eps_min_criterion"] == "ritz_stability" else None
            for cell in ws[ws.max_row]:
                style_body(cell, fill)
            for cell in ws[ws.max_row][4:9]:
                cell.number_format = "0.000000E+00"
for col in range(1, 13):
    ws.column_dimensions[get_column_letter(col)].width = 18
finish(ws, "A2", f"A1:L{ws.max_row}")

# Equivalent explicit sparsity. MatShell avoids materializing these 2D arrays.
ws = wb.create_sheet("等价稀疏度")
headers = ["p", "n", "DOFs", "nnz(M)", "nnz(M_g)", "nnz(T)",
           "nnz(P_m)", "nnz(P_m)/nnz(M)", "nnz(T)/nnz(M)",
           "说明"]
ws.append(headers)
for cell in ws[1]:
    style_header(cell)
for p in PS:
    for n in NS:
        r = data[p, n, "m"]
        nnz_m = integer(r, "nnz_M")
        nnz_pm = integer(r, "nnz_Pm")
        ws.append([p, n, integer(r, "total_dofs"), nnz_m,
                   integer(r, "nnz_Mg"), integer(r, "nnz_T"), nnz_pm,
                   nnz_pm / nnz_m, integer(r, "nnz_T") / nnz_m,
                   "等价显式矩阵统计；实际EPS使用分布式张量MatShell"])
        for cell in ws[ws.max_row]:
            style_body(cell)
        for cell in ws[ws.max_row][7:9]:
            cell.number_format = "0.000000"
for idx, width in enumerate((7, 9, 14, 17, 17, 17, 17, 20, 18, 46), 1):
    ws.column_dimensions[get_column_letter(idx)].width = width
finish(ws, "A2", f"A1:J{ws.max_row}")

# Macro table, notes, and ratio charts.
ws = wb.create_sheet("宏观评价")
headers = ["p", "n=4 κ(M)", "n=1024 κ(M)", "n=4 κ(P_m)",
           "n=1024 κ(P_m)", "n=4 κ(P_m⁻¹M)", "n=1024 κ(P_m⁻¹M)",
           "全n最小预条件数", "全n最大预条件数", "n=1024 P_m/M条件数比"]
ws.append(headers)
for cell in ws[1]:
    style_header(cell)
for p in PS:
    pre = [number(data[p, n, "pminv_m"], "condition_number") for n in NS]
    m4 = number(data[p, 4, "m"], "condition_number")
    mlast = number(data[p, 1024, "m"], "condition_number")
    pm4 = number(data[p, 4, "pm"], "condition_number")
    pmlast = number(data[p, 1024, "pm"], "condition_number")
    ws.append([p, m4, mlast, pm4, pmlast, pre[0], pre[-1],
               min(pre), max(pre), pmlast / mlast])
    for cell in ws[ws.max_row]:
        style_body(cell)
    for cell in ws[ws.max_row][1:]:
        cell.number_format = "0.000000E+00"

notes_start = ws.max_row + 3
notes = [
    ("总体结论", "P_m 对 M 具有明显的网格稳健性：固定 p 后 κ(P_m⁻¹M) 随 n 加密趋于平台，而 κ(M)、κ(P_m) 也呈质量矩阵典型的 h 稳定平台。"),
    ("次数依赖", "该方法不是 p 无关的。n=1024 时 κ(P_m⁻¹M) 约为 4.43、6.61、8.51、10.40、12.41（p=3…7），近似随次数线性增长。"),
    ("改善幅度", "尽管原始 M 与 P_m 在高 p 时自身非常病态，例如 p=7,n=1024 分别约 1.43×10^6 与 1.05×10^7，预条件后约为 12.41。"),
    ("P_m自身", "P_m 的标准条件数比 M 更大，n=1024 时比值从 p=3 的 2.79 增至 p=7 的 7.37；单个预条件子自身条件数较大并不意味着广义预条件效果差。"),
    ("小网格效应", "p=6、7 的极粗网格存在明显边界/次数效应，预条件条件数非单调；从中等网格开始迅速稳定。"),
    ("耗时", "标准 κ(P_m) 的最小特征值最难计算。p=7,n=1024 时 P_m EPS约1153.4秒，M约377.5秒，而广义问题约135.3秒。"),
    ("精度限制", "共有43项采用Ritz稳定性判据，主要集中于p≥5的M/P_m。高阶大网格最小特征对相对残差可接近10^-2，因此平台数量级可靠，但不应解读过多有效数字。"),
    ("稀疏度解释", "nnz为等价显式二维矩阵统计；实际计算使用张量MatShell。P_m带宽略大于M，但耗时差异还受到最小谱聚集和EPS收敛速度影响。"),
]
for offset, (topic, text) in enumerate(notes):
    row = notes_start + offset
    ws.cell(row, 1, topic)
    ws.cell(row, 2, text)
    ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=10)
    style_header(ws.cell(row, 1), MID_BLUE)
    style_body(ws.cell(row, 2), YELLOW if topic == "精度限制" else None)
    ws.cell(row, 2).alignment = Alignment(wrap_text=True, vertical="top")
    ws.row_dimensions[row].height = 38

chart_row = notes_start + len(notes) + 3
ws.cell(chart_row, 1, "n")
for index, p in enumerate(PS, 2):
    ws.cell(chart_row, index, f"κ(Pm^-1M), p={p}")
    ws.cell(chart_row, index + 6, f"κ(Pm)/κ(M), p={p}")
for offset, n in enumerate(NS, 1):
    ws.cell(chart_row + offset, 1, n)
    for index, p in enumerate(PS, 2):
        m = number(data[p, n, "m"], "condition_number")
        pm = number(data[p, n, "pm"], "condition_number")
        ws.cell(chart_row + offset, index,
                number(data[p, n, "pminv_m"], "condition_number"))
        ws.cell(chart_row + offset, index + 6, pm / m)
chart1 = LineChart()
chart1.title = "κ(P_m⁻¹M) 随网格变化"
chart1.x_axis.title = "n"
chart1.y_axis.title = "广义条件数"
chart1.add_data(Reference(ws, min_col=2, max_col=6, min_row=chart_row,
                          max_row=chart_row + len(NS)), titles_from_data=True)
chart1.set_categories(Reference(ws, min_col=1, min_row=chart_row + 1,
                                max_row=chart_row + len(NS)))
chart1.height, chart1.width = 8, 15
ws.add_chart(chart1, f"A{chart_row + len(NS) + 2}")
chart2 = LineChart()
chart2.title = "κ(P_m)/κ(M) 随网格变化"
chart2.x_axis.title = "n"
chart2.y_axis.title = "标准条件数比"
chart2.add_data(Reference(ws, min_col=8, max_col=12, min_row=chart_row,
                          max_row=chart_row + len(NS)), titles_from_data=True)
chart2.set_categories(Reference(ws, min_col=1, min_row=chart_row + 1,
                                max_row=chart_row + len(NS)))
chart2.height, chart2.width = 8, 15
ws.add_chart(chart2, f"I{chart_row + len(NS) + 2}")
for col in range(1, 13):
    ws.column_dimensions[get_column_letter(col)].width = 19
finish(ws, "A2")

# Preserve every source field for reproducibility.
ws = wb.create_sheet("原始数据")
raw_headers = list(rows[0].keys())
ws.append(raw_headers)
for cell in ws[1]:
    style_header(cell)
for source_row in rows:
    values = []
    for key in raw_headers:
        value = source_row[key]
        if value == "":
            values.append(None)
            continue
        try:
            values.append(float(value) if any(ch in value for ch in ".eE")
                          else int(value))
        except ValueError:
            values.append(value)
    ws.append(values)
    fill = YELLOW if source_row["eps_min_criterion"] == "ritz_stability" else None
    for cell in ws[ws.max_row]:
        cell.border = Border(bottom=Side(style="hair", color="D9D9D9"))
        if fill:
            cell.fill = PatternFill("solid", fgColor=fill)
for index, header in enumerate(raw_headers, 1):
    ws.column_dimensions[get_column_letter(index)].width = \
        58 if "file" in header else max(12, min(25, len(header) + 3))
finish(ws, "A2", f"A1:{get_column_letter(len(raw_headers))}{len(rows)+1}")

ws = wb.create_sheet("说明")
descriptions = [
    ("工作簿", "原始(p,p)高阶B-spline质量阵、Greville质量预条件子及广义预条件谱结果"),
    ("数据源", str(SOURCE)),
    ("原始空间", "V_h^(p,p)=S_x^p⊗S_y^p；不是刚度分解内部的混合导数空间"),
    ("M", "物理域(0,2)×(0,1)上的原始标量高阶B-spline consistent mass，只保留Dirichlet自由系数"),
    ("P_m", "T_(p,p)^T M_g^(p,p) T_(p,p)，M_g为原始Greville网格上的Q1 consistent mass，不使用lumping"),
    ("标准谱", "M与P_m均由EPS直接作用于完整二维MatShell计算；不是一维条件数乘积"),
    ("广义谱", "求解 Mv=λP_mv，报告λmax/λmin；不显式构造P_m^-1"),
    ("黄色", "最小特征值由受残差保护的长窗口Ritz稳定性判据接受"),
    ("nnz", "等价显式二维矩阵的非零元统计；运行时保持张量MatShell表示"),
    ("生成脚本", str(Path(__file__).resolve())),
]
ws.append(["项目", "内容"])
for cell in ws[1]:
    style_header(cell)
for topic, description in descriptions:
    ws.append([topic, description])
    style_body(ws.cell(ws.max_row, 1), LIGHT_BLUE)
    style_body(ws.cell(ws.max_row, 2))
    ws.cell(ws.max_row, 1).font = Font(bold=True)
    ws.cell(ws.max_row, 2).alignment = Alignment(wrap_text=True, vertical="top")
ws.column_dimensions["A"].width = 18
ws.column_dimensions["B"].width = 110
finish(ws, "A2")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
wb.save(OUTPUT)
print(OUTPUT)
