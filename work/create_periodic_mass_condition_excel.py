#!/usr/bin/env python3
"""Create the formatted periodic mass shift-and-invert workbook."""

from __future__ import annotations

import csv
from pathlib import Path
from statistics import mean

from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "work/results/periodic_mass_condition_batch_2d_shift_invert"
SOURCE = RESULT_DIR / "summary.tsv"
BASELINE = RESULT_DIR / "baseline_summary.tsv"
OUTPUT = RESULT_DIR / "periodic_mass_condition_numbers_2d_shift_invert.xlsx"
PS = tuple(range(3, 8))
NS = (4, 8, 16, 32, 64, 128, 256, 512, 1024)
TARGETS = ("m", "pm", "pminv_m")

BLUE = "1F4E78"
MID_BLUE = "5B9BD5"
LIGHT_BLUE = "D9EAF7"
LIGHT_GREEN = "E2F0D9"
YELLOW = "FFF2CC"
ORANGE = "FCE4D6"
GRAY = "E7E6E6"
WHITE = "FFFFFF"
GRID = Side(style="thin", color="B7B7B7")


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def validate_new(rows: list[dict[str, str]]) -> dict[tuple[int, int, str], dict[str, str]]:
    if len(rows) != 135:
        raise RuntimeError(f"Expected 135 rows, found {len(rows)}")
    keyed = {(int(r["p"]), int(r["n"]), r["target"]): r for r in rows}
    expected = {(p, n, target) for p in PS for n in NS for target in TARGETS}
    if set(keyed) != expected or len(keyed) != len(rows):
        raise RuntimeError("Result grid is incomplete or contains duplicates")
    success = 0
    unsupported = 0
    for (p, n, _), row in keyed.items():
        expected_status = "unsupported" if n <= p else "success"
        if row["status"] != expected_status:
            raise RuntimeError(
                f"Unexpected status for p={p}, n={n}, target={row['target']}: "
                f"{row['status']} (expected {expected_status})"
            )
        success += row["status"] == "success"
        unsupported += row["status"] == "unsupported"
    if success != 123 or unsupported != 12:
        raise RuntimeError(
            f"Expected 123 success and 12 unsupported, found {success} and {unsupported}"
        )
    return keyed


def number(row: dict[str, str], key: str) -> float:
    return float(row[key])


def integer(row: dict[str, str], key: str) -> int:
    return int(row[key])


def relative_difference(old: float, new: float) -> float:
    return abs(new - old) / abs(old) if old else abs(new - old)


def style_header(cell, fill: str = BLUE) -> None:
    cell.font = Font(color=WHITE, bold=True)
    cell.fill = PatternFill("solid", fgColor=fill)
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    cell.border = Border(left=GRID, right=GRID, top=GRID, bottom=GRID)


def style_body(cell, fill: str | None = None) -> None:
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    cell.border = Border(left=GRID, right=GRID, top=GRID, bottom=GRID)
    if fill:
        cell.fill = PatternFill("solid", fgColor=fill)


def finish(ws, freeze: str = "A2", filter_ref: str | None = None) -> None:
    ws.freeze_panes = freeze
    ws.sheet_view.showGridLines = False
    if filter_ref:
        ws.auto_filter.ref = filter_ref


rows = read_tsv(SOURCE)
data = validate_new(rows)
baseline_rows = read_tsv(BASELINE)
baseline = {
    (int(r["p"]), int(r["n"]), r["target"]): r
    for r in baseline_rows
}

wb = Workbook()
wb.remove(wb.active)

# Horizontal overview matching the previous mass-condition workbook.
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
        start = 2 + block * len(metrics)
        if n <= p:
            for offset in range(len(metrics)):
                cell = ws.cell(row_index, start + offset, "—")
                style_body(cell, GRAY)
            continue
        m = number(data[p, n, "m"], "condition_number")
        pm = number(data[p, n, "pm"], "condition_number")
        values = (m, pm, pm / m,
                  number(data[p, n, "pminv_m"], "condition_number"))
        for offset, value in enumerate(values):
            cell = ws.cell(row_index, start + offset, value)
            style_body(cell)
            cell.number_format = "0.000000E+00"
ws.column_dimensions["A"].width = 8
for column in range(2, 2 + len(NS) * len(metrics)):
    ws.column_dimensions[get_column_letter(column)].width = 17
ws.row_dimensions[2].height = 36
finish(ws, "B3")

# Long-form spectral audit, including unsupported rows.
ws = wb.create_sheet("谱极值与精度")
headers = ["p", "n", "target", "状态", "谱问题", "最小值变换", "最大值变换",
           "MPI ranks", "DOFs", "λmin", "λmax", "条件数", "min迭代", "max迭代",
           "min相对误差", "max相对误差", "最小特征值判据", "min reason", "max reason"]
ws.append(headers)
for cell in ws[1]:
    style_header(cell)
for p in PS:
    for n in NS:
        for target in TARGETS:
            r = data[p, n, target]
            if r["status"] == "unsupported":
                ws.append([p, n, target, "unsupported"] + [None] * (len(headers) - 4))
                fill = GRAY
            else:
                ws.append([
                    p, n, target, "success", r["spectral_problem"],
                    r["eps_min_transform"], r["eps_max_transform"],
                    integer(r, "mpi_ranks"), integer(r, "total_dofs"),
                    number(r, "lambda_min"), number(r, "lambda_max"),
                    number(r, "condition_number"), integer(r, "eps_iterations_min"),
                    integer(r, "eps_iterations_max"),
                    number(r, "eps_relative_error_min"),
                    number(r, "eps_relative_error_max"), r["eps_min_criterion"],
                    integer(r, "eps_reason_min"), integer(r, "eps_reason_max"),
                ])
                error = number(r, "eps_relative_error_min")
                fill = ORANGE if error > 1.0e-4 else None
            for cell in ws[ws.max_row]:
                style_body(cell, fill)
            for cell in ws[ws.max_row][9:16]:
                cell.number_format = "0.000000E+00"
for index, width in enumerate((7, 9, 13, 13, 30, 31, 18, 11, 14, 18, 18, 18,
                               12, 12, 18, 18, 20, 12, 12), 1):
    ws.column_dimensions[get_column_letter(index)].width = width
finish(ws, "A2", f"A1:S{ws.max_row}")

# Timing table.
ws = wb.create_sheet("运行时间")
headers = ["p", "n", "target", "状态", "MPI ranks", "构造时间(s)", "λmin EPS(s)",
           "λmax EPS(s)", "EPS总时间(s)", "EPS总时间(h)", "min迭代", "max迭代"]
ws.append(headers)
for cell in ws[1]:
    style_header(cell)
for p in PS:
    for n in NS:
        for target in TARGETS:
            r = data[p, n, target]
            if r["status"] == "unsupported":
                ws.append([p, n, target, "unsupported"] + [None] * 8)
                fill = GRAY
            else:
                total = number(r, "time_eps_total_s")
                ws.append([p, n, target, "success", integer(r, "mpi_ranks"),
                           number(r, "time_construction_s"),
                           number(r, "time_eps_min_s"), number(r, "time_eps_max_s"),
                           total, total / 3600.0, integer(r, "eps_iterations_min"),
                           integer(r, "eps_iterations_max")])
                fill = None
            for cell in ws[ws.max_row]:
                style_body(cell, fill)
            for cell in ws[ws.max_row][5:10]:
                cell.number_format = "0.000000E+00"
for column in range(1, len(headers) + 1):
    ws.column_dimensions[get_column_letter(column)].width = 18
finish(ws, "A2", f"A1:L{ws.max_row}")

# Equivalent explicit sparsity for each supported (p,n).
ws = wb.create_sheet("等价稀疏度")
headers = ["p", "n", "状态", "DOFs", "nnz(M)", "nnz(M_g)", "nnz(T)",
           "nnz(P_m)", "nnz(P_m)/nnz(M)", "nnz(T)/nnz(M)", "说明"]
ws.append(headers)
for cell in ws[1]:
    style_header(cell)
for p in PS:
    for n in NS:
        r = data[p, n, "m"]
        if r["status"] == "unsupported":
            ws.append([p, n, "unsupported"] + [None] * 8)
            fill = GRAY
        else:
            nnz_m = integer(r, "nnz_M")
            nnz_t = integer(r, "nnz_T")
            nnz_pm = integer(r, "nnz_Pm")
            ws.append([p, n, "success", integer(r, "total_dofs"), nnz_m,
                       integer(r, "nnz_Mg"), nnz_t, nnz_pm, nnz_pm / nnz_m,
                       nnz_t / nnz_m, "等价显式矩阵；实际EPS使用分布式张量MatShell"])
            fill = None
        for cell in ws[ws.max_row]:
            style_body(cell, fill)
        for cell in ws[ws.max_row][8:10]:
            cell.number_format = "0.000000"
for index, width in enumerate((7, 9, 13, 14, 17, 17, 17, 17, 20, 18, 48), 1):
    ws.column_dimensions[get_column_letter(index)].width = width
finish(ws, "A2", f"A1:K{ws.max_row}")

# h-independence summary and charts.
ws = wb.create_sheet("宏观评价")
headers = ["p", "target", "支持n数", "条件数最小值", "条件数最大值", "跨n相对跨度",
           "最小支持n", "最小支持n条件数", "n=1024条件数"]
ws.append(headers)
for cell in ws[1]:
    style_header(cell)
for p in PS:
    for target in TARGETS:
        supported = [n for n in NS if n > p]
        values = [number(data[p, n, target], "condition_number") for n in supported]
        ws.append([p, target, len(supported), min(values), max(values),
                   (max(values) - min(values)) / min(values), supported[0],
                   values[0], values[-1]])
        for cell in ws[ws.max_row]:
            style_body(cell)
        for cell in ws[ws.max_row][3:6] + ws[ws.max_row][7:9]:
            cell.number_format = "0.000000E+00"

notes_start = ws.max_row + 3
notes = [
    ("状态", "新批共135行：123个支持组合全部成功，12个n≤p组合按设计不支持。"),
    ("h依赖", "固定p后，κ(M)与κ(P_m)跨n的相对跨度处于浮点舍入量级；κ(P_m⁻¹M)在极粗网格有可见变化，但n≥128后各p的相对跨度均不超过5.5×10^-4。"),
    ("旧结果", "114个新旧共同有效案例中，广义条件数在输出精度下完全一致；标准条件数最大相对变化约5.65×10^-4。"),
    ("失败补全", "旧批9个标准问题失败，新批全部完成；这些案例只出现在M或P_m标准最小特征值搜索。"),
    ("颜色", "谱极值与精度表中橙色表示报告的最小特征对相对误差大于10^-4；灰色表示n≤p不支持。"),
]
for offset, (topic, text) in enumerate(notes):
    row = notes_start + offset
    ws.cell(row, 1, topic)
    ws.cell(row, 2, text)
    ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=9)
    style_header(ws.cell(row, 1), MID_BLUE)
    style_body(ws.cell(row, 2), YELLOW if topic == "颜色" else None)
    ws.cell(row, 2).alignment = Alignment(wrap_text=True, vertical="top")
    ws.row_dimensions[row].height = 34

chart_row = notes_start + len(notes) + 3
ws.cell(chart_row, 1, "n")
for index, p in enumerate(PS, 2):
    ws.cell(chart_row, index, f"κ(Pm^-1M), p={p}")
    ws.cell(chart_row, index + 6, f"κ(Pm)/κ(M), p={p}")
for offset, n in enumerate(NS, 1):
    ws.cell(chart_row + offset, 1, n)
    for index, p in enumerate(PS, 2):
        if n <= p:
            continue
        m = number(data[p, n, "m"], "condition_number")
        pm = number(data[p, n, "pm"], "condition_number")
        ws.cell(chart_row + offset, index,
                number(data[p, n, "pminv_m"], "condition_number"))
        ws.cell(chart_row + offset, index + 6, pm / m)
chart1 = LineChart()
chart1.title = "周期 κ(P_m⁻¹M) 随网格变化"
chart1.x_axis.title = "n"
chart1.y_axis.title = "广义条件数"
chart1.add_data(Reference(ws, min_col=2, max_col=6, min_row=chart_row,
                          max_row=chart_row + len(NS)), titles_from_data=True)
chart1.set_categories(Reference(ws, min_col=1, min_row=chart_row + 1,
                                max_row=chart_row + len(NS)))
chart1.height, chart1.width = 8, 15
ws.add_chart(chart1, f"A{chart_row + len(NS) + 2}")
chart2 = LineChart()
chart2.title = "周期 κ(P_m)/κ(M) 随网格变化"
chart2.x_axis.title = "n"
chart2.y_axis.title = "标准条件数比"
chart2.add_data(Reference(ws, min_col=8, max_col=12, min_row=chart_row,
                          max_row=chart_row + len(NS)), titles_from_data=True)
chart2.set_categories(Reference(ws, min_col=1, min_row=chart_row + 1,
                                max_row=chart_row + len(NS)))
chart2.height, chart2.width = 8, 15
ws.add_chart(chart2, f"I{chart_row + len(NS) + 2}")
for column in range(1, 13):
    ws.column_dimensions[get_column_letter(column)].width = 20
finish(ws, "A2")

# Old/new comparison: only common successful cases receive numerical differences.
ws = wb.create_sheet("新旧有效结果对比")
headers = ["p", "n", "target", "旧状态", "新状态", "旧λmin", "新λmin", "λmin相对差",
           "旧λmax", "新λmax", "λmax相对差", "旧条件数", "新条件数", "条件数相对差",
           "旧min判据", "新min判据", "旧min迭代", "新min迭代", "旧min误差", "新min误差"]
ws.append(headers)
for cell in ws[1]:
    style_header(cell)
common_differences: list[float] = []
for p in PS:
    for n in NS:
        for target in TARGETS:
            old = baseline[p, n, target]
            new = data[p, n, target]
            if old["status"] == "success" and new["status"] == "success":
                old_min = number(old, "lambda_min")
                new_min = number(new, "lambda_min")
                old_max = number(old, "lambda_max")
                new_max = number(new, "lambda_max")
                old_cond = number(old, "condition_number")
                new_cond = number(new, "condition_number")
                cond_difference = relative_difference(old_cond, new_cond)
                common_differences.append(cond_difference)
                ws.append([p, n, target, "success", "success", old_min, new_min,
                           relative_difference(old_min, new_min), old_max, new_max,
                           relative_difference(old_max, new_max), old_cond, new_cond,
                           cond_difference, old["eps_min_criterion"],
                           new["eps_min_criterion"], integer(old, "eps_iterations_min"),
                           integer(new, "eps_iterations_min"),
                           number(old, "eps_relative_error_min"),
                           number(new, "eps_relative_error_min")])
                fill = YELLOW if old["eps_min_criterion"] == "ritz_stability" else None
            elif old["status"] == "failure" and new["status"] == "success":
                ws.append([p, n, target, "failure", "success", None,
                           number(new, "lambda_min"), None, None,
                           number(new, "lambda_max"), None, None,
                           number(new, "condition_number"), None, None,
                           new["eps_min_criterion"], None,
                           integer(new, "eps_iterations_min"), None,
                           number(new, "eps_relative_error_min")])
                fill = LIGHT_GREEN
            else:
                ws.append([p, n, target, old["status"], new["status"]] + [None] * 15)
                fill = GRAY
            for cell in ws[ws.max_row]:
                style_body(cell, fill)
            for cell in ws[ws.max_row][5:14] + ws[ws.max_row][18:20]:
                cell.number_format = "0.000000E+00"
for index, width in enumerate((7, 9, 13, 12, 12, 18, 18, 18, 18, 18, 18, 18, 18,
                               18, 20, 20, 12, 12, 18, 18), 1):
    ws.column_dimensions[get_column_letter(index)].width = width
finish(ws, "A2", f"A1:T{ws.max_row}")

# Preserve every new source field.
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
            values.append(float(value) if any(ch in value for ch in ".eE") else int(value))
        except ValueError:
            values.append(value)
    ws.append(values)
    fill = GRAY if source_row["status"] == "unsupported" else None
    for cell in ws[ws.max_row]:
        cell.border = Border(bottom=Side(style="hair", color="D9D9D9"))
        if fill:
            cell.fill = PatternFill("solid", fgColor=fill)
for index, header in enumerate(raw_headers, 1):
    ws.column_dimensions[get_column_letter(index)].width = (
        58 if "file" in header else max(12, min(31, len(header) + 3))
    )
finish(ws, "A2", f"A1:{get_column_letter(len(raw_headers))}{len(rows) + 1}")

ws = wb.create_sheet("说明")
descriptions = [
    ("工作簿", "二维周期(p,p)高阶B-spline质量阵、周期Greville质量预条件子及广义谱结果"),
    ("新数据源", str(SOURCE)),
    ("旧基线", str(BASELINE)),
    ("边界", "每方向n个周期自由度，不重复端点，不做Dirichlet消元；当前要求n>p"),
    ("M", "在物理knot spans上直接积分折叠后的周期B-spline基函数"),
    ("P_m", "T^T M_g T；M_g为闭合周期Greville网格上的P1 consistent mass"),
    ("标准最小值", "零位移shift-and-invert，分别精确应用周期张量M^-1或P_m^-1"),
    ("广义谱", "求解Mv=λP_mv；完整二维SLEPc EPS，不以一维极值乘积或Fourier公式替代"),
    ("灰色", "n≤p，当前周期基础不支持，不是数值求解失败"),
    ("橙色", "报告的最小特征对相对误差大于10^-4；条件数仍由对应Ritz值计算"),
    ("黄色", "旧批最小值由Ritz稳定性判据接受；只用于标识新旧对比中的旧结果"),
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
ws.column_dimensions["A"].width = 20
ws.column_dimensions["B"].width = 115
finish(ws, "A2")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
wb.save(OUTPUT)
print(OUTPUT)
print(f"validated_rows={len(rows)} success=123 unsupported=12")
print(f"common_old_new={len(common_differences)} max_relative_condition_difference={max(common_differences):.6e}")
print(f"mean_relative_condition_difference={mean(common_differences):.6e}")
