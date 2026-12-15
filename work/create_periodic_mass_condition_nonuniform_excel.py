#!/usr/bin/env python3
"""Create a self-contained workbook for the nonuniform periodic mass batch."""

from __future__ import annotations

import csv
import hashlib
import subprocess
from datetime import datetime
from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "work/results/periodic_mass_condition_nonuniform_batch_2d"
SOURCE = RESULT_DIR / "summary.tsv"
MANIFEST = RESULT_DIR / "manifest.tsv"
UNIFORM_SOURCE = (
    ROOT / "work/results/periodic_mass_condition_batch_2d_shift_invert/summary.tsv"
)
OUTPUT = RESULT_DIR / "periodic_mass_condition_numbers_2d_nonuniform.xlsx"

PS = tuple(range(3, 8))
NS = (4, 8, 16, 32, 64, 128, 256, 512, 1024)
TARGETS = ("m", "pm", "pminv_m")
TARGET_LABELS = {
    "m": "κ(M)",
    "pm": "κ(P)",
    "pminv_m": "κ(P⁻¹M)",
}

BLUE = "1F4E78"
MID_BLUE = "5B9BD5"
LIGHT_BLUE = "D9EAF7"
LIGHT_GREEN = "E2F0D9"
YELLOW = "FFF2CC"
ORANGE = "FCE4D6"
GRAY = "E7E6E6"
WHITE = "FFFFFF"
RED = "C00000"
GRID = Side(style="thin", color="B7B7B7")


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def validate(rows: list[dict[str, str]]) -> dict[tuple[int, int, str], dict[str, str]]:
    if len(rows) != 135:
        raise RuntimeError(f"Expected 135 rows, found {len(rows)}")
    keyed = {(int(row["p"]), int(row["n"]), row["target"]): row for row in rows}
    expected = {(p, n, target) for p in PS for n in NS for target in TARGETS}
    if set(keyed) != expected or len(keyed) != len(rows):
        raise RuntimeError("Result grid is incomplete or contains duplicate keys")

    success = 0
    unsupported = 0
    for (p, n, target), row in keyed.items():
        expected_status = "unsupported" if n <= p else "success"
        if row["status"] != expected_status:
            raise RuntimeError(
                f"Unexpected status p={p}, n={n}, target={target}: "
                f"{row['status']} (expected {expected_status})"
            )
        if expected_status == "success":
            success += 1
            if row["knot_profile"] != "nonuniform_xy_sine":
                raise RuntimeError(f"Wrong knot profile at p={p}, n={n}, target={target}")
            if row["eps_min_criterion"] != "residual":
                raise RuntimeError(
                    f"Non-residual convergence at p={p}, n={n}, target={target}"
                )
        else:
            unsupported += 1
    if success != 123 or unsupported != 12:
        raise RuntimeError(
            f"Expected 123 successes and 12 unsupported, got {success} and {unsupported}"
        )

    # Knot statistics must be target-independent for each physical grid.
    grid_fields = (
        "h_x_min", "h_x_max", "h_y_min", "h_y_max",
        "mesh_ratio_x", "mesh_ratio_y",
    )
    for p in PS:
        for n in NS:
            if n <= p:
                continue
            reference = keyed[p, n, "m"]
            for target in ("pm", "pminv_m"):
                for field in grid_fields:
                    if keyed[p, n, target][field] != reference[field]:
                        raise RuntimeError(
                            f"Inconsistent {field} at p={p}, n={n}, target={target}"
                        )
    return keyed


def number(row: dict[str, str], key: str) -> float:
    return float(row[key])


def integer(row: dict[str, str], key: str) -> int:
    return int(row[key])


def relative_span(values: list[float]) -> float:
    return (max(values) - min(values)) / min(values)


def style_header(cell, fill: str = BLUE) -> None:
    cell.font = Font(color=WHITE, bold=True)
    cell.fill = PatternFill("solid", fgColor=fill)
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    cell.border = Border(left=GRID, right=GRID, top=GRID, bottom=GRID)


def style_body(cell, fill: str | None = None, bold: bool = False) -> None:
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    cell.border = Border(left=GRID, right=GRID, top=GRID, bottom=GRID)
    if fill:
        cell.fill = PatternFill("solid", fgColor=fill)
    if bold:
        cell.font = Font(bold=True)


def finish(ws, freeze: str = "A2", filter_ref: str | None = None) -> None:
    ws.freeze_panes = freeze
    ws.sheet_view.showGridLines = False
    if filter_ref:
        ws.auto_filter.ref = filter_ref


def add_title(ws, title: str, subtitle: str, end_column: int) -> None:
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=end_column)
    ws.cell(1, 1, title)
    ws.cell(1, 1).font = Font(size=16, bold=True, color=WHITE)
    ws.cell(1, 1).fill = PatternFill("solid", fgColor=BLUE)
    ws.cell(1, 1).alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 28
    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=end_column)
    ws.cell(2, 1, subtitle)
    ws.cell(2, 1).alignment = Alignment(wrap_text=True, vertical="center")
    ws.cell(2, 1).fill = PatternFill("solid", fgColor=LIGHT_BLUE)
    ws.row_dimensions[2].height = 38


def convert_raw(value: str):
    if value == "":
        return None
    try:
        return float(value) if any(ch in value for ch in ".eE") else int(value)
    except ValueError:
        return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_value(*args: str) -> str:
    try:
        return subprocess.check_output(
            ("git", *args), cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


rows = read_tsv(SOURCE)
data = validate(rows)
uniform_rows = read_tsv(UNIFORM_SOURCE) if UNIFORM_SOURCE.exists() else []
uniform = {
    (int(row["p"]), int(row["n"]), row["target"]): row
    for row in uniform_rows
    if row.get("status") == "success"
}

tail_spans: dict[int, float] = {}
for p in PS:
    values = [number(data[p, n, "pminv_m"], "condition_number") for n in (128, 256, 512, 1024)]
    tail_spans[p] = relative_span(values)

worst_generalized_error = max(
    number(row, "eps_relative_error_min")
    for row in rows
    if row["status"] == "success" and row["target"] == "pminv_m"
)
wb = Workbook()
wb.remove(wb.active)
wb.properties.title = "二维非均匀周期B样条质量预条件谱实验"
wb.properties.subject = "M、P=T^T M_g T及广义谱条件数，含完整实验配置与复现说明"
wb.properties.creator = "LOR-MF-SF-customized reproducible workbook generator"
wb.properties.description = (
    "Self-contained nonuniform periodic B-spline mass spectrum workbook; "
    "includes knot construction, extension rule, solver settings and raw data."
)

# 1. Objective experiment overview.
ws = wb.create_sheet("实验概览")
add_title(
    ws,
    "二维非均匀周期B样条质量谱实验",
    "本工作簿包含完整原始数据、非均匀knot规则、周期延拓、EPS设置和复现命令，可独立阅读。",
    7,
)
summary_rows = [
    ("实验对象", "周期标量质量阵 M、P=TᵀM_gT，以及广义问题 Mv=λPv"),
    ("参数范围", "p=3,…,7；n=4,8,…,1024；二维物理域 [0,2]×[0,1]"),
    ("状态", "135个登记组合：123个成功，12个n≤p按设计不支持，0个失败"),
    ("节点来源", "x/y方向分别由两套固定解析正弦映射生成，无随机扰动；完整公式见“非均匀网格规则”。"),
    ("谱算法", "完整二维SLEPc EPS；标准最小值用零位移shift-and-invert，广义问题求Mv=λPv。"),
    ("谱精度记录", f"所有案例均由residual判据收敛；广义问题最差最小特征对误差={worst_generalized_error:.3e}。"),
    ("数据源", "work/results/periodic_mass_condition_nonuniform_batch_2d/summary.tsv"),
]
ws.append([])
ws.append(["项目", "内容"])
for cell in ws[4]:
    style_header(cell)
for topic, description in summary_rows:
    ws.append([topic, description])
    style_body(ws.cell(ws.max_row, 1), LIGHT_BLUE, True)
    style_body(ws.cell(ws.max_row, 2))
    ws.cell(ws.max_row, 2).alignment = Alignment(wrap_text=True, vertical="top")

table_start = ws.max_row + 2
headers = ["p", "κ(M), n=1024", "κ(P), n=1024", "λmin(P⁻¹M)", "λmax(P⁻¹M)",
           "κ(P⁻¹M)", "n=128…1024相对跨度"]
for col, header in enumerate(headers, 1):
    ws.cell(table_start, col, header)
    style_header(ws.cell(table_start, col))
for p in PS:
    row = table_start + p - 2
    generalized = data[p, 1024, "pminv_m"]
    values = [
        p,
        number(data[p, 1024, "m"], "condition_number"),
        number(data[p, 1024, "pm"], "condition_number"),
        number(generalized, "lambda_min"),
        number(generalized, "lambda_max"),
        number(generalized, "condition_number"),
        tail_spans[p],
    ]
    for col, value in enumerate(values, 1):
        ws.cell(row, col, value)
        style_body(ws.cell(row, col), LIGHT_GREEN if col in (6, 7) else None)
    for col in range(2, 8):
        ws.cell(row, col).number_format = "0.000000E+00"
for col, width in enumerate((10, 20, 20, 20, 20, 20, 23), 1):
    ws.column_dimensions[get_column_letter(col)].width = width
finish(ws, "A4")

# 2. Condition overview matching prior workbooks.
ws = wb.create_sheet("条件数总览")
metrics = (("m", "κ(M)"), ("pm", "κ(P)"), ("pminv_m", "κ(P⁻¹M)"))
ws.cell(1, 1, "p")
ws.merge_cells(start_row=1, start_column=1, end_row=2, end_column=1)
style_header(ws.cell(1, 1))
for block, n in enumerate(NS):
    start = 2 + block * len(metrics)
    ws.merge_cells(start_row=1, start_column=start, end_row=1,
                   end_column=start + len(metrics) - 1)
    ws.cell(1, start, f"n={n}×{n}")
    style_header(ws.cell(1, start))
    for offset, (_, label) in enumerate(metrics):
        ws.cell(2, start + offset, label)
        style_header(ws.cell(2, start + offset), MID_BLUE)
for row_index, p in enumerate(PS, 3):
    ws.cell(row_index, 1, p)
    style_body(ws.cell(row_index, 1), LIGHT_BLUE, True)
    for block, n in enumerate(NS):
        start = 2 + block * len(metrics)
        if n <= p:
            for offset in range(len(metrics)):
                style_body(ws.cell(row_index, start + offset, "—"), GRAY)
            continue
        for offset, (target, _) in enumerate(metrics):
            cell = ws.cell(
                row_index, start + offset,
                number(data[p, n, target], "condition_number"),
            )
            style_body(cell, LIGHT_GREEN if target == "pminv_m" else None)
            cell.number_format = "0.000000E+00"
ws.column_dimensions["A"].width = 8
for col in range(2, 2 + len(NS) * len(metrics)):
    ws.column_dimensions[get_column_letter(col)].width = 18
finish(ws, "B3")

# 3. Values at fixed p across n and chart.
ws = wb.create_sheet("固定p随n变化")
headers = ["p", "n", "h=1/n", "h_x,min", "h_x,max", "ρ_x", "h_y,min", "h_y,max", "ρ_y",
           "λmin(P⁻¹M)", "λmax(P⁻¹M)", "κ(P⁻¹M)", "相对n=1024", "min误差", "max误差"]
ws.append(headers)
for cell in ws[1]:
    style_header(cell)
for p in PS:
    reference = number(data[p, 1024, "pminv_m"], "condition_number")
    for n in NS:
        if n <= p:
            continue
        source = data[p, n, "pminv_m"]
        ws.append([
            p, n, 1.0 / n,
            number(source, "h_x_min"), number(source, "h_x_max"), number(source, "mesh_ratio_x"),
            number(source, "h_y_min"), number(source, "h_y_max"), number(source, "mesh_ratio_y"),
            number(source, "lambda_min"), number(source, "lambda_max"),
            number(source, "condition_number"),
            number(source, "condition_number") / reference - 1.0,
            number(source, "eps_relative_error_min"), number(source, "eps_relative_error_max"),
        ])
        for cell in ws[ws.max_row]:
            style_body(cell)
        for cell in ws[ws.max_row][2:]:
            cell.number_format = "0.000000E+00"
for col in range(1, len(headers) + 1):
    ws.column_dimensions[get_column_letter(col)].width = 17

# Pivot data for a readable five-curve chart.
pivot_col = 18
ws.cell(1, pivot_col, "n")
style_header(ws.cell(1, pivot_col))
for offset, p in enumerate(PS, 1):
    ws.cell(1, pivot_col + offset, f"p={p}")
    style_header(ws.cell(1, pivot_col + offset))
for index, n in enumerate(NS, 2):
    ws.cell(index, pivot_col, n)
    style_body(ws.cell(index, pivot_col))
    for offset, p in enumerate(PS, 1):
        cell = ws.cell(index, pivot_col + offset)
        if n > p:
            cell.value = number(data[p, n, "pminv_m"], "condition_number")
            cell.number_format = "0.000000"
        style_body(cell, GRAY if n <= p else None)
chart = LineChart()
chart.title = "固定p时 κ(P⁻¹M) 随n变化"
chart.y_axis.title = "κ(P⁻¹M)"
chart.x_axis.title = "n"
chart.height = 9
chart.width = 17
chart.add_data(
    Reference(ws, min_col=pivot_col + 1, max_col=pivot_col + len(PS),
              min_row=1, max_row=1 + len(NS)),
    titles_from_data=True,
)
chart.set_categories(Reference(ws, min_col=pivot_col, min_row=2, max_row=1 + len(NS)))
chart.legend.position = "r"
ws.add_chart(chart, "R13")
finish(ws, "A2", f"A1:O{ws.max_row}")

# 4. Values at fixed n across p.
ws = wb.create_sheet("固定n随p变化")
headers = ["p", "κ(M)", "κ(P)", "λmin(P⁻¹M)", "λmax(P⁻¹M)", "κ(P⁻¹M)",
           "κ(M)/p=3", "κ(P)/p=3", "κ(P⁻¹M)/p=3"]
ws.append(headers)
for cell in ws[1]:
    style_header(cell)
references = {target: number(data[3, 1024, target], "condition_number") for target in TARGETS}
for p in PS:
    generalized = data[p, 1024, "pminv_m"]
    m = number(data[p, 1024, "m"], "condition_number")
    pm = number(data[p, 1024, "pm"], "condition_number")
    pre = number(generalized, "condition_number")
    ws.append([
        p, m, pm, number(generalized, "lambda_min"), number(generalized, "lambda_max"), pre,
        m / references["m"], pm / references["pm"], pre / references["pminv_m"],
    ])
    for cell in ws[ws.max_row]:
        style_body(cell, LIGHT_GREEN if cell.column in (6, 9) else None)
    for cell in ws[ws.max_row][1:9]:
        cell.number_format = "0.000000E+00"
for col, width in enumerate((8, 18, 18, 19, 19, 19, 17, 17, 20), 1):
    ws.column_dimensions[get_column_letter(col)].width = width
chart = LineChart()
chart.title = "n=1024时 κ(P⁻¹M) 随p变化"
chart.y_axis.title = "κ(P⁻¹M)"
chart.x_axis.title = "p"
chart.height = 8
chart.width = 14
chart.add_data(Reference(ws, min_col=6, min_row=1, max_row=1 + len(PS)), titles_from_data=True)
chart.set_categories(Reference(ws, min_col=1, min_row=2, max_row=1 + len(PS)))
ws.add_chart(chart, "K2")
finish(ws, "A2", f"A1:I{ws.max_row}")

# 5. Knot construction, extension, and actual grid statistics.
ws = wb.create_sheet("非均匀网格规则")
add_title(
    ws,
    "确定性非均匀周期knot构造",
    "无随机数；同一n下所有p共享相同物理断点，不同n从同一解析映射采样。",
    7,
)
rules = [
    ("归一化采样", "s_i=i/n,  i=0,…,n；本实验E=n且要求n>p。"),
    ("x方向映射", "F_x(s)=s+[0.35/(2π)] sin(2πs)；x_i=L_x F_x(s_i)，L_x=2。"),
    ("y方向映射", "F_y(s)=s+[0.25/(4π)]{sin(4πs+π/3)-sin(π/3)}；y_i=L_y F_y(s_i)，L_y=1。"),
    ("严格单调性", "F'_x=1+0.35cos(2πs)∈[0.65,1.35]；F'_y=1+0.25cos(4πs+π/3)∈[0.75,1.25]。"),
    ("理论网格比上界", "ρ_x≤1.35/0.65=2.076923…；ρ_y≤1.25/0.75=1.666667…。"),
    ("周期延拓", "若物理断点为ξ_0=0<…<ξ_E=L，则扩展向量为 "
     "{ξ_{E-p}-L,…,ξ_{E-1}-L, ξ_0,…,ξ_E, ξ_1+L,…,ξ_p+L}。"),
    ("延拓含义", "左侧复制本周期最后p个span，右侧复制本周期开头p个span；不重复端点。"),
    ("周期自由度", "扩展基函数索引按 i mod E 折叠，因此每方向有E=n个自由度且不删除端点。"),
    ("质量与预条件子", "M在物理spans上直接积分周期基函数；T在周期Greville点配点；"
     "M_g为含首尾闭合单元的P1 consistent mass；P=TᵀM_gT。"),
    ("可复现伪代码", "for i=0..n: s=i/n; x[i]=2*Fx(s); y[i]=Fy(s); "
     "然后按上述公式各向延拓p个spans。"),
]
ws.cell(4, 1, "项目")
ws.cell(4, 2, "规则")
style_header(ws.cell(4, 1))
style_header(ws.cell(4, 2))
for topic, description in rules:
    ws.append([topic, description])
    style_body(ws.cell(ws.max_row, 1), LIGHT_BLUE, True)
    style_body(ws.cell(ws.max_row, 2))
    ws.cell(ws.max_row, 2).alignment = Alignment(wrap_text=True, vertical="top")

stats_start = ws.max_row + 2
stats_headers = ["n", "h_x,min", "h_x,max", "ρ_x", "h_y,min", "h_y,max", "ρ_y"]
for col, header in enumerate(stats_headers, 1):
    ws.cell(stats_start, col, header)
    style_header(ws.cell(stats_start, col))
for offset, n in enumerate(NS, 1):
    # Grid statistics are independent of p; choose any supported p.
    p = min(candidate for candidate in PS if n > candidate)
    source = data[p, n, "m"]
    values = [n, number(source, "h_x_min"), number(source, "h_x_max"), number(source, "mesh_ratio_x"),
              number(source, "h_y_min"), number(source, "h_y_max"), number(source, "mesh_ratio_y")]
    for col, value in enumerate(values, 1):
        ws.cell(stats_start + offset, col, value)
        style_body(ws.cell(stats_start + offset, col))
        if col > 1:
            ws.cell(stats_start + offset, col).number_format = "0.000000E+00"
ws.column_dimensions["A"].width = 24
ws.column_dimensions["B"].width = 105
for col in range(3, 8):
    ws.column_dimensions[get_column_letter(col)].width = 18
finish(ws, "A4")

# 6. Reproduction recipe and provenance.
ws = wb.create_sheet("复现步骤")
add_title(
    ws,
    "从源码复现完整批次",
    "以下信息固化了构建、批处理、EPS参数、并行配置和输入文件指纹。",
    4,
)
reproduction = [
    ("仓库", "LOR-MF-SF-customized"),
    ("构建命令", "cmake -S examples -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j"),
    ("预览命令", "./work/run_periodic_mass_condition_nonuniform_batch_2d.sh"),
    ("正式命令", "BATCH_DRY_RUN=0 RESUME=1 CONTINUE_ON_ERROR=1 "
     "./work/run_periodic_mass_condition_nonuniform_batch_2d.sh"),
    ("参数扫描", "p={3,4,5,6,7}; n={4,8,16,32,64,128,256,512,1024}; "
     "target={m,pm,pminv_m}; n≤p记为unsupported。"),
    ("物理区域", "L_x=2, L_y=1；两个方向均周期识别，不重复端点，不做Dirichlet消元。"),
    ("线程", "OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=BLIS_NUM_THREADS=1；MKL_DYNAMIC=FALSE。"),
    ("MPI ranks", "n≤64:1；n=128:2；n=256:7；n=512:27；n=1024:56。"),
    ("EPS公共设置", "eps_tol=1e-8, eps_ncv=40, eps_max_it=10000。"),
    ("标准M/P最小值", "zero-shift shift-and-invert；分别用循环带状Woodbury精确应用张量M⁻¹或P⁻¹。"),
    ("标准最大值", "shift变换。"),
    ("广义问题", "完整二维GHEP: Mv=λPv；在EPS/ST中精确应用P⁻¹，不显式形成P⁻¹M。"),
    ("稳定性后备判据", "window=100, relative-span tol=5e-6, residual cap=1e-2, min_it=300；"
     "本批全部由residual判据收敛，未使用后备提前停止。"),
    ("结果目录", "work/results/periodic_mass_condition_nonuniform_batch_2d/"),
    ("工作簿生成", "python3 work/create_periodic_mass_condition_nonuniform_excel.py"),
    ("生成时间", datetime.now().astimezone().isoformat(timespec="seconds")),
    ("Git commit", git_value("rev-parse", "HEAD")),
    ("Git工作树", "dirty" if git_value("status", "--porcelain") else "clean"),
]
ws.cell(4, 1, "项目")
ws.cell(4, 2, "取值/命令")
style_header(ws.cell(4, 1))
style_header(ws.cell(4, 2))
for topic, value in reproduction:
    ws.append([topic, value])
    style_body(ws.cell(ws.max_row, 1), LIGHT_BLUE, True)
    style_body(ws.cell(ws.max_row, 2))
    ws.cell(ws.max_row, 2).alignment = Alignment(wrap_text=True, vertical="top")

hash_start = ws.max_row + 2
ws.cell(hash_start, 1, "文件")
ws.cell(hash_start, 2, "SHA-256")
style_header(ws.cell(hash_start, 1))
style_header(ws.cell(hash_start, 2))
provenance_files = [
    SOURCE,
    MANIFEST,
    ROOT / "examples/periodic_mass_condition_2d.cpp",
    ROOT / "work/run_periodic_mass_condition_2d.sh",
    ROOT / "work/run_periodic_mass_condition_batch_2d.sh",
    ROOT / "work/run_periodic_mass_condition_nonuniform_batch_2d.sh",
    Path(__file__).resolve(),
]
for path in provenance_files:
    if not path.exists():
        continue
    ws.append([str(path.relative_to(ROOT)), sha256(path)])
    style_body(ws.cell(ws.max_row, 1))
    style_body(ws.cell(ws.max_row, 2))
    ws.cell(ws.max_row, 2).font = Font(name="Consolas", size=9)
ws.column_dimensions["A"].width = 48
ws.column_dimensions["B"].width = 110
finish(ws, "A4")

# 7. Spectral accuracy and status for every registered row.
ws = wb.create_sheet("谱精度与状态")
headers = ["p", "n", "target", "状态", "谱问题", "min变换", "max变换", "MPI ranks", "DOFs",
           "λmin", "λmax", "条件数", "min迭代", "max迭代", "min误差", "max误差",
           "min判据", "min reason", "max reason"]
ws.append(headers)
for cell in ws[1]:
    style_header(cell)
for p in PS:
    for n in NS:
        for target in TARGETS:
            source = data[p, n, target]
            if source["status"] == "unsupported":
                ws.append([p, n, target, "unsupported"] + [None] * (len(headers) - 4))
                fill = GRAY
            else:
                ws.append([
                    p, n, target, "success", source["spectral_problem"],
                    source["eps_min_transform"], source["eps_max_transform"],
                    integer(source, "mpi_ranks"), integer(source, "total_dofs"),
                    number(source, "lambda_min"), number(source, "lambda_max"),
                    number(source, "condition_number"), integer(source, "eps_iterations_min"),
                    integer(source, "eps_iterations_max"), number(source, "eps_relative_error_min"),
                    number(source, "eps_relative_error_max"), source["eps_min_criterion"],
                    integer(source, "eps_reason_min"), integer(source, "eps_reason_max"),
                ])
                fill = ORANGE if number(source, "eps_relative_error_min") > 1.0e-4 else None
            for cell in ws[ws.max_row]:
                style_body(cell, fill)
            for cell in ws[ws.max_row][9:16]:
                cell.number_format = "0.000000E+00"
for col, width in enumerate((7, 9, 13, 13, 30, 31, 18, 11, 14, 18, 18, 18,
                             12, 12, 18, 18, 16, 12, 12), 1):
    ws.column_dimensions[get_column_letter(col)].width = width
finish(ws, "A2", f"A1:S{ws.max_row}")

# 8. Equivalent sparsity table.
ws = wb.create_sheet("等价稀疏度")
headers = ["p", "n", "状态", "DOFs", "nnz(M)", "nnz(M_g)", "nnz(T)", "nnz(P)",
           "nnz(P)/nnz(M)", "nnz(T)/nnz(M)"]
ws.append(headers)
for cell in ws[1]:
    style_header(cell)
for p in PS:
    for n in NS:
        source = data[p, n, "m"]
        if source["status"] == "unsupported":
            ws.append([p, n, "unsupported"] + [None] * 7)
            fill = GRAY
        else:
            nnz_m = integer(source, "nnz_M")
            nnz_t = integer(source, "nnz_T")
            nnz_p = integer(source, "nnz_Pm")
            ws.append([
                p, n, "success", integer(source, "total_dofs"), nnz_m,
                integer(source, "nnz_Mg"), nnz_t, nnz_p,
                nnz_p / nnz_m, nnz_t / nnz_m,
            ])
            fill = None
        for cell in ws[ws.max_row]:
            style_body(cell, fill)
        for cell in ws[ws.max_row][8:10]:
            cell.number_format = "0.000000"
for col in range(1, len(headers) + 1):
    ws.column_dimensions[get_column_letter(col)].width = 18
finish(ws, "A2", f"A1:J{ws.max_row}")

# 9. Runtime table.
ws = wb.create_sheet("运行时间")
headers = ["p", "n", "target", "状态", "MPI ranks", "构造(s)", "λmin EPS(s)",
           "λmax EPS(s)", "EPS总计(s)", "EPS总计(h)", "min迭代", "max迭代"]
ws.append(headers)
for cell in ws[1]:
    style_header(cell)
for p in PS:
    for n in NS:
        for target in TARGETS:
            source = data[p, n, target]
            if source["status"] == "unsupported":
                ws.append([p, n, target, "unsupported"] + [None] * 8)
                fill = GRAY
            else:
                total = number(source, "time_eps_total_s")
                ws.append([
                    p, n, target, "success", integer(source, "mpi_ranks"),
                    number(source, "time_construction_s"), number(source, "time_eps_min_s"),
                    number(source, "time_eps_max_s"), total, total / 3600.0,
                    integer(source, "eps_iterations_min"), integer(source, "eps_iterations_max"),
                ])
                fill = None
            for cell in ws[ws.max_row]:
                style_body(cell, fill)
            for cell in ws[ws.max_row][5:10]:
                cell.number_format = "0.000000E+00"
for col in range(1, len(headers) + 1):
    ws.column_dimensions[get_column_letter(col)].width = 18
finish(ws, "A2", f"A1:L{ws.max_row}")

# 10. Uniform/nonuniform comparison, if the verified uniform batch is available.
ws = wb.create_sheet("均匀网格对比")
headers = ["p", "n", "target", "κ(均匀)", "κ(非均匀)", "非均匀/均匀"]
ws.append(headers)
for cell in ws[1]:
    style_header(cell)
if uniform:
    for p in PS:
        for n in NS:
            for target in TARGETS:
                key = (p, n, target)
                if key not in uniform or data[key]["status"] != "success":
                    continue
                old = number(uniform[key], "condition_number")
                new = number(data[key], "condition_number")
                ws.append([p, n, target, old, new, new / old])
                for cell in ws[ws.max_row]:
                    style_body(cell, LIGHT_GREEN if target == "pminv_m" and n >= 128 else None)
                for cell in ws[ws.max_row][3:6]:
                    cell.number_format = "0.000000E+00"
else:
    ws.append([None, None, None, None, None, "未找到已验证的均匀shift-and-invert批次。"])
    for cell in ws[2]:
        style_body(cell, YELLOW)
for col, width in enumerate((8, 10, 14, 20, 20, 20), 1):
    ws.column_dimensions[get_column_letter(col)].width = width
finish(ws, "A2", f"A1:F{ws.max_row}")

# 11. Preserve every source field inside the workbook.
ws = wb.create_sheet("原始数据")
raw_headers = list(rows[0].keys())
ws.append(raw_headers)
for cell in ws[1]:
    style_header(cell)
for source_row in rows:
    ws.append([convert_raw(source_row[key]) for key in raw_headers])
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

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
wb.save(OUTPUT)
print(OUTPUT)
print("sheets=" + ",".join(wb.sheetnames))
print(f"validated_rows={len(rows)} success=123 unsupported=12")
