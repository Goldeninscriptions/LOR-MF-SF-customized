#!/usr/bin/env python3
"""Create the uniform-periodic 1D n=128, p=3,...,40 workbook."""

from __future__ import annotations

import csv
import hashlib
import math
import subprocess
from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "work/results/periodic_mass_condition_uniform_p3_p40_n128_batch_1d"
SOURCE = RESULT_DIR / "summary.tsv"
MANIFEST = RESULT_DIR / "manifest.tsv"
OUTPUT = RESULT_DIR / "periodic_mass_condition_uniform_p3_p40_n128_1d.xlsx"
PS = tuple(range(3, 41))

BLUE = "1F4E78"
LIGHT_BLUE = "D9EAF7"
LIGHT_GREEN = "E2F0D9"
LIGHT_ORANGE = "FCE4D6"
WHITE = "FFFFFF"
GRID = Side(style="thin", color="B7B7B7")


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def read_manifest(path: Path) -> dict[str, str]:
    return {row["key"]: row["value"] for row in read_tsv(path)}


def number(row: dict[str, str], key: str) -> float:
    return float(row[key])


def integer(row: dict[str, str], key: str) -> int:
    return int(row[key])


def validate(rows: list[dict[str, str]], manifest: dict[str, str]) -> list[dict[str, str]]:
    if len(rows) != len(PS):
        raise RuntimeError(f"Expected {len(PS)} rows, found {len(rows)}")
    keyed = {integer(row, "p"): row for row in rows}
    if set(keyed) != set(PS) or len(keyed) != len(rows):
        raise RuntimeError("Expected exactly one row for every p=3,...,40")

    expected_manifest = {
        "experiment": "periodic_mass_condition_uniform_p3_p40_n128_1d",
        "dimension": "1",
        "knot_profile": "uniform",
        "boundary_rule": "periodic_identification_no_endpoint_removal",
        "degrees": " ".join(str(p) for p in PS),
        "sizes": "128",
        "targets": "pminv_m",
        "total_combinations": "38",
        "executable_combinations": "38",
        "mpi_ranks": "1",
        "eps_type": "lapack",
        "eps_tol": "1.0e-10",
        "eps_ncv": "40",
        "eps_max_it": "10000",
        "eigmin_stability_stop": "false",
    }
    for key, expected in expected_manifest.items():
        if manifest.get(key) != expected:
            raise RuntimeError(
                f"Unexpected manifest {key}: {manifest.get(key)!r}; expected {expected!r}"
            )

    for p in PS:
        row = keyed[p]
        expected_fields = {
            "n": "128",
            "target": "pminv_m",
            "status": "success",
            "knot_profile": "uniform",
            "spectral_problem": "generalized_hermitian_definite",
            "spectral_backend": "slepc_eps_full_1d",
            "eps_type": "lapack",
            "eps_min_criterion": "residual",
            "mpi_ranks": "1",
            "dofs": "128",
        }
        for key, expected in expected_fields.items():
            if row[key] != expected:
                raise RuntimeError(
                    f"Unexpected {key} for p={p}: {row[key]!r}; expected {expected!r}"
                )
        for key in ("lambda_min", "lambda_max", "condition_number"):
            value = number(row, key)
            if not math.isfinite(value) or value <= 0.0:
                raise RuntimeError(f"Invalid {key} for p={p}: {value}")
        for key in ("result_file", "console_file"):
            if not Path(row[key]).is_file():
                raise RuntimeError(f"Missing {key} for p={p}: {row[key]}")

    ordered = [keyed[p] for p in PS]
    regular = [number(row, "condition_number") for row in ordered if integer(row, "p") <= 38]
    if not all(right > left for left, right in zip(regular, regular[1:])):
        raise RuntimeError("Expected the recorded p=3,...,38 condition numbers to increase")
    return ordered


def style_header(cell) -> None:
    cell.font = Font(color=WHITE, bold=True)
    cell.fill = PatternFill("solid", fgColor=BLUE)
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
    cell = ws.cell(1, 1, title)
    cell.font = Font(size=16, bold=True, color=WHITE)
    cell.fill = PatternFill("solid", fgColor=BLUE)
    cell.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 28
    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=end_column)
    cell = ws.cell(2, 1, subtitle)
    cell.fill = PatternFill("solid", fgColor=LIGHT_BLUE)
    cell.alignment = Alignment(wrap_text=True, vertical="center")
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
manifest = read_manifest(MANIFEST)
data = validate(rows, manifest)

wb = Workbook()
wb.remove(wb.active)
wb.properties.title = "一维均匀周期B样条p=3,...,40质量预条件广义谱"
wb.properties.subject = "n=128时Mv=lambda Pv谱极值与条件数"
wb.properties.creator = "LOR-MF-SF-customized reproducible workbook generator"

# 1. Numerical summary and charts.
ws = wb.create_sheet("条件数总览")
headers = [
    "p", "n", "DOFs", "λmin(P⁻¹M)", "λmax(P⁻¹M)", "κ(P⁻¹M)",
    "3-κ", "参考线3", "min相对误差", "max相对误差", "状态", "数值备注",
]
ws.append(headers)
for cell in ws[1]:
    style_header(cell)
for row in data:
    p = integer(row, "p")
    note = ""
    if p == 39:
        note = "λmin=0.8709168，与p=3..38时约为1的序列不连续"
    elif p == 40:
        note = "λmax与κ跳升至5.8612633，与p=3..38序列不连续"
    ws.append([
        p, integer(row, "n"), integer(row, "dofs"), number(row, "lambda_min"),
        number(row, "lambda_max"), number(row, "condition_number"),
        3.0 - number(row, "condition_number"), 3.0,
        number(row, "eps_relative_error_min"), number(row, "eps_relative_error_max"),
        row["status"], note,
    ])
    fill = LIGHT_ORANGE if p >= 39 else None
    for cell in ws[ws.max_row]:
        style_body(cell, fill if cell.column in (1, 6, 12) else None)
    for cell in ws[ws.max_row][3:10]:
        cell.number_format = "0.000000E+00"
for column, width in enumerate((8, 10, 10, 19, 19, 19, 17, 14, 18, 18, 12, 54), 1):
    ws.column_dimensions[get_column_letter(column)].width = width

chart = LineChart()
chart.title = "全部EPS结果：κ(P⁻¹M)随p变化"
chart.y_axis.title = "κ(P⁻¹M)"
chart.x_axis.title = "p"
chart.height = 9
chart.width = 17
chart.style = 13
chart.add_data(Reference(ws, min_col=6, min_row=1, max_row=1 + len(data)), titles_from_data=True)
chart.add_data(Reference(ws, min_col=8, min_row=1, max_row=1 + len(data)), titles_from_data=True)
chart.set_categories(Reference(ws, min_col=1, min_row=2, max_row=1 + len(data)))
ws.add_chart(chart, "N2")

trend_chart = LineChart()
trend_chart.title = "p=3..38记录值与参考线3"
trend_chart.y_axis.title = "κ(P⁻¹M)"
trend_chart.x_axis.title = "p"
trend_chart.height = 9
trend_chart.width = 17
trend_chart.style = 13
trend_chart.add_data(Reference(ws, min_col=6, min_row=1, max_row=37), titles_from_data=True)
trend_chart.add_data(Reference(ws, min_col=8, min_row=1, max_row=37), titles_from_data=True)
trend_chart.set_categories(Reference(ws, min_col=1, min_row=2, max_row=37))
ws.add_chart(trend_chart, "N20")
finish(ws, "A2", f"A1:L{ws.max_row}")

# 2. EPS audit fields.
ws = wb.create_sheet("谱精度与迭代")
headers = [
    "p", "EPS类型", "谱问题", "谱后端", "最小值变换", "最大值变换",
    "λmin", "λmax", "条件数", "min判据", "min迭代", "max迭代",
    "min reason", "max reason", "min相对误差", "max相对误差",
]
ws.append(headers)
for cell in ws[1]:
    style_header(cell)
for row in data:
    ws.append([
        integer(row, "p"), row["eps_type"], row["spectral_problem"],
        row["spectral_backend"], row["eps_min_transform"], row["eps_max_transform"],
        number(row, "lambda_min"), number(row, "lambda_max"),
        number(row, "condition_number"), row["eps_min_criterion"],
        integer(row, "eps_iterations_min"), integer(row, "eps_iterations_max"),
        integer(row, "eps_reason_min"), integer(row, "eps_reason_max"),
        number(row, "eps_relative_error_min"), number(row, "eps_relative_error_max"),
    ])
    for cell in ws[ws.max_row]:
        style_body(cell, LIGHT_ORANGE if integer(row, "p") >= 39 else None)
    for cell in ws[ws.max_row][6:9] + ws[ws.max_row][14:16]:
        cell.number_format = "0.000000E+00"
for column, width in enumerate((8, 13, 31, 23, 25, 25, 18, 18, 18, 14, 12, 12, 12, 12, 18, 18), 1):
    ws.column_dimensions[get_column_letter(column)].width = width
finish(ws, "A2", f"A1:P{ws.max_row}")

# 3. Sparsity and timing.
ws = wb.create_sheet("稀疏度与时间")
headers = [
    "p", "DOFs", "nnz(M)", "nnz(M_g)", "nnz(T)", "nnz(P)",
    "nnz(P)/nnz(M)", "构造(s)", "λmin EPS(s)", "λmax EPS(s)", "EPS总计(s)",
]
ws.append(headers)
for cell in ws[1]:
    style_header(cell)
for row in data:
    nnz_m = integer(row, "nnz_M")
    ws.append([
        integer(row, "p"), integer(row, "dofs"), nnz_m, integer(row, "nnz_Mg"),
        integer(row, "nnz_T"), integer(row, "nnz_Pm"), integer(row, "nnz_Pm") / nnz_m,
        number(row, "time_construction_s"), number(row, "time_eps_min_s"),
        number(row, "time_eps_max_s"), number(row, "time_eps_total_s"),
    ])
    for cell in ws[ws.max_row]:
        style_body(cell)
    ws.cell(ws.max_row, 7).number_format = "0.000000"
    for cell in ws[ws.max_row][7:11]:
        cell.number_format = "0.000000E+00"
for column, width in enumerate((8, 10, 14, 14, 14, 14, 20, 18, 18, 18, 18), 1):
    ws.column_dimensions[get_column_letter(column)].width = width
finish(ws, "A2", f"A1:K{ws.max_row}")

# 4. Self-contained experiment definition and provenance.
ws = wb.create_sheet("实验与复现说明")
add_title(
    ws,
    "一维均匀周期B样条 p=3,...,40 广义谱实验",
    "本页记录实验口径、求解设置、原始结果中的高次数异常和输入文件指纹；参考线3仅用于数值对照。",
    4,
)
description = [
    ("实验网格", "一维均匀周期区间，n=128；128个周期自由度；不重复端点。"),
    ("次数范围", "p=3,4,...,40，共38个案例；全部在summary.tsv中记录为success。"),
    ("周期knots", "均匀简单物理断点；区间外分别复制本周期末端和开头的p个spans。"),
    ("精确质量阵", "一维M在全部物理spans上直接积分折叠后的周期B样条。"),
    ("预条件子", "P=TᵀM_gT；T为周期Greville配置矩阵，M_g为闭合周期P1 consistent mass。"),
    ("谱问题", "SLEPc EPS广义Hermitian-definite问题 Mv=λPv；不显式形成P⁻¹M。"),
    ("EPS后端", "每个极值均使用EPS/LAPACK完整谱后端；顺序AIJ矩阵，单MPI rank。"),
    ("EPS设置", f"tol={manifest['eps_tol']}, ncv={manifest['eps_ncv']}, max_it={manifest['eps_max_it']}；Ritz稳定性提前停止={manifest['eigmin_stability_stop']}。"),
    ("收敛记录", "38个案例的最小特征值均记录为residual判据；原始误差、迭代和reason保留在对应工作表。"),
    ("p=3..38记录", "条件数从1.8171889955严格递增到2.9079926983；λmin均在浮点误差内接近1。"),
    ("p=39原始异常", "summary原值：λmin=0.8709167757、λmax=2.8985173897、κ=3.3281221243；与p=3..38时λmin约为1的序列不连续。"),
    ("p=40原始异常", "summary原值：λmin≈1、λmax=κ=5.8612633497；与p=3..38的条件数序列不连续。"),
    ("展示规则", "全部38个EPS结果原样保留；另提供p=3..38趋势图。水平线3是数值参考，不在本工作簿中声明为已证明上界。"),
    ("正式运行", "BATCH_DRY_RUN=0 RESUME=1 CONTINUE_ON_ERROR=1 ./work/run_periodic_mass_condition_uniform_p3_p40_n128_batch_1d.sh"),
    ("生成Excel", "python3 work/create_periodic_mass_condition_uniform_p3_p40_n128_1d_excel.py"),
    ("结果目录", "work/results/periodic_mass_condition_uniform_p3_p40_n128_batch_1d/"),
    ("Git commit", git_value("rev-parse", "HEAD")),
    ("Git工作树", "dirty" if git_value("status", "--porcelain") else "clean"),
]
ws.cell(4, 1, "项目")
ws.cell(4, 2, "内容")
style_header(ws.cell(4, 1))
style_header(ws.cell(4, 2))
for topic, value in description:
    ws.append([topic, value])
    fill = LIGHT_ORANGE if "异常" in topic else LIGHT_BLUE
    style_body(ws.cell(ws.max_row, 1), fill, True)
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
    ROOT / "examples/periodic_mass_condition_1d.cpp",
    ROOT / "work/run_periodic_mass_condition_1d.sh",
    ROOT / "work/run_periodic_mass_condition_uniform_p3_p40_n128_batch_1d.sh",
    Path(__file__).resolve(),
]
for path in provenance_files:
    ws.append([str(path.relative_to(ROOT)), sha256(path)])
    style_body(ws.cell(ws.max_row, 1))
    style_body(ws.cell(ws.max_row, 2))
    ws.cell(ws.max_row, 2).font = Font(name="Consolas", size=9)
ws.column_dimensions["A"].width = 54
ws.column_dimensions["B"].width = 118
finish(ws, "A4")

# 5. Preserve every source field.
ws = wb.create_sheet("原始数据")
raw_headers = list(rows[0].keys())
ws.append(raw_headers)
for cell in ws[1]:
    style_header(cell)
for source_row in rows:
    ws.append([convert_raw(source_row[key]) for key in raw_headers])
    for cell in ws[ws.max_row]:
        cell.border = Border(bottom=Side(style="hair", color="D9D9D9"))
for index, header in enumerate(raw_headers, 1):
    ws.column_dimensions[get_column_letter(index)].width = (
        62 if "file" in header else max(12, min(31, len(header) + 3))
    )
finish(ws, "A2", f"A1:{get_column_letter(len(raw_headers))}{len(rows) + 1}")

wb.save(OUTPUT)
print(OUTPUT)
print("sheets=" + ",".join(wb.sheetnames))
print(f"validated_rows={len(data)} success={len(data)} charts={len(wb['条件数总览']._charts)}")
