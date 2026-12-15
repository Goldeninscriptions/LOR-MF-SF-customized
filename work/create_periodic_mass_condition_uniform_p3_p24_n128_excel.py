#!/usr/bin/env python3
"""Create the merged uniform-periodic n=128, p=3,...,24 workbook."""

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
BASE_DIR = ROOT / "work/results/periodic_mass_condition_batch_2d_shift_invert"
HIGH_DIR = ROOT / "work/results/periodic_mass_condition_uniform_high_p_n128_batch_2d"
EXT_DIR = ROOT / "work/results/periodic_mass_condition_uniform_p20_p40_n128_batch_2d"
OUTPUT_DIR = ROOT / "work/results/periodic_mass_condition_uniform_p3_p24_n128_combined"
OUTPUT = OUTPUT_DIR / "periodic_mass_condition_uniform_p3_p24_n128.xlsx"
SOURCES = {
    "p3-p7_shift_invert": BASE_DIR / "summary.tsv",
    "p8-p20_high_p": HIGH_DIR / "summary.tsv",
    "p20-p40_extension": EXT_DIR / "summary.tsv",
}
MANIFESTS = [HIGH_DIR / "manifest.tsv", EXT_DIR / "manifest.tsv"]
PS = tuple(range(3, 25))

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


def selected(rows: list[dict[str, str]], first: int, last: int) -> list[dict[str, str]]:
    return [
        row for row in rows
        if first <= integer(row, "p") <= last
        and row["n"] == "128" and row["target"] == "pminv_m"
    ]


def validate() -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, str]]:
    source_rows = {name: read_tsv(path) for name, path in SOURCES.items()}
    base = selected(source_rows["p3-p7_shift_invert"], 3, 7)
    high = selected(source_rows["p8-p20_high_p"], 8, 20)
    extension = selected(source_rows["p20-p40_extension"], 21, 24)
    if [integer(row, "p") for row in base] != list(range(3, 8)):
        raise RuntimeError("Base source must contain exactly p=3,...,7 at n=128")
    if [integer(row, "p") for row in high] != list(range(8, 21)):
        raise RuntimeError("High-p source must contain exactly p=8,...,20")
    if [integer(row, "p") for row in extension] != list(range(21, 25)):
        raise RuntimeError("Extension source must contain exactly p=21,...,24")

    high_p20 = selected(source_rows["p8-p20_high_p"], 20, 20)[0]
    ext_p20 = selected(source_rows["p20-p40_extension"], 20, 20)[0]
    overlap_fields = (
        "lambda_min", "lambda_max", "condition_number", "eps_iterations_min",
        "eps_iterations_max", "eps_relative_error_min", "eps_relative_error_max",
        "eps_min_criterion", "status",
    )
    for key in overlap_fields:
        if high_p20[key] != ext_p20[key]:
            raise RuntimeError(f"p=20 overlap differs in {key}")

    data: list[dict[str, str]] = []
    for label, rows in (
        ("p3-p7_shift_invert", base),
        ("p8-p20_high_p", high),
        ("p20-p40_extension", extension),
    ):
        for source_row in rows:
            row = dict(source_row)
            row["source_batch"] = label
            row["knot_profile"] = row.get("knot_profile") or "uniform"
            data.append(row)

    if [integer(row, "p") for row in data] != list(PS):
        raise RuntimeError("Merged data must contain exactly one row for p=3,...,24")
    for row in data:
        p = integer(row, "p")
        expected = {
            "n": "128", "target": "pminv_m", "status": "success",
            "spectral_problem": "generalized_hermitian_definite",
            "spectral_backend": "slepc_eps_full_2d", "eps_min_criterion": "residual",
            "mpi_ranks": "2", "knot_profile": "uniform",
        }
        for key, value in expected.items():
            if row[key] != value:
                raise RuntimeError(f"Unexpected {key} for p={p}: {row[key]!r}")
        if integer(row, "dofs_x") != 128 or integer(row, "dofs_y") != 128:
            raise RuntimeError(f"Unexpected tensor dimensions for p={p}")
        for key in ("lambda_min", "lambda_max", "condition_number"):
            value = number(row, key)
            if not math.isfinite(value) or value <= 0.0:
                raise RuntimeError(f"Invalid {key} for p={p}: {value}")
        for key in ("result_file", "console_file"):
            if not Path(row[key]).is_file():
                raise RuntimeError(f"Missing {key} for p={p}: {row[key]}")

    all_extension = source_rows["p20-p40_extension"]
    statuses = {integer(row, "p"): row["status"] for row in all_extension}
    if any(statuses[p] != "success" for p in range(20, 27)):
        raise RuntimeError("Expected extension p=20,...,26 to be successful")
    if any(statuses[p] != "failure" for p in range(27, 41)):
        raise RuntimeError("Expected extension p=27,...,40 to have failed")

    manifests = [read_manifest(path) for path in MANIFESTS]
    for manifest in manifests:
        for key, value in {
            "knot_profile": "uniform", "sizes": "128", "targets": "pminv_m",
            "mpi_ranks": "2", "eps_tol": "1.0e-8", "eps_ncv": "40",
            "eps_max_it": "10000",
        }.items():
            if manifest.get(key) != value:
                raise RuntimeError(f"Unexpected manifest {key}: {manifest.get(key)!r}")
    return data, all_extension, manifests[0]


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


data, extension_rows, manifest = validate()
wb = Workbook()
wb.remove(wb.active)
wb.properties.title = "二维均匀周期B样条p=3,...,24质量预条件广义谱"
wb.properties.subject = "n=128时Mv=lambda Pv谱极值与条件数的跨批合并"
wb.properties.creator = "LOR-MF-SF-customized reproducible workbook generator"

# 1. Main numerical summary and chart.
ws = wb.create_sheet("条件数总览")
headers = [
    "p", "n_x", "n_y", "总DOFs", "λmin(P⁻¹M)", "λmax(P⁻¹M)",
    "κ(P⁻¹M)", "κ/κ(p=3)", "min相对误差", "max相对误差",
    "min迭代", "max迭代", "MPI ranks", "来源批次",
]
ws.append(headers)
for cell in ws[1]:
    style_header(cell)
reference = number(data[0], "condition_number")
for row in data:
    ws.append([
        integer(row, "p"), integer(row, "dofs_x"), integer(row, "dofs_y"),
        integer(row, "total_dofs"), number(row, "lambda_min"),
        number(row, "lambda_max"), number(row, "condition_number"),
        number(row, "condition_number") / reference,
        number(row, "eps_relative_error_min"), number(row, "eps_relative_error_max"),
        integer(row, "eps_iterations_min"), integer(row, "eps_iterations_max"),
        integer(row, "mpi_ranks"), row["source_batch"],
    ])
    for cell in ws[ws.max_row]:
        style_body(cell, LIGHT_GREEN if cell.column in (7, 8) else None)
    for cell in ws[ws.max_row][4:10]:
        cell.number_format = "0.000000E+00"
for column, width in enumerate((8, 10, 10, 14, 19, 19, 19, 17, 18, 18, 12, 12, 12, 24), 1):
    ws.column_dimensions[get_column_letter(column)].width = width
chart = LineChart()
chart.title = "n=128时 κ(P⁻¹M) 随p变化"
chart.y_axis.title = "κ(P⁻¹M)"
chart.x_axis.title = "p"
chart.height = 9
chart.width = 16
chart.style = 13
chart.add_data(Reference(ws, min_col=7, min_row=1, max_row=1 + len(data)), titles_from_data=True)
chart.set_categories(Reference(ws, min_col=1, min_row=2, max_row=1 + len(data)))
ws.add_chart(chart, "P2")
finish(ws, "A2", f"A1:N{ws.max_row}")

# 2. Spectral audit fields.
ws = wb.create_sheet("谱精度与迭代")
headers = [
    "p", "状态", "谱问题", "谱后端", "最小值变换", "最大值变换",
    "λmin", "λmax", "条件数", "min判据", "min迭代", "max迭代",
    "min reason", "max reason", "min相对误差", "max相对误差", "来源批次",
]
ws.append(headers)
for cell in ws[1]:
    style_header(cell)
for row in data:
    ws.append([
        integer(row, "p"), row["status"], row["spectral_problem"], row["spectral_backend"],
        row["eps_min_transform"], row["eps_max_transform"], number(row, "lambda_min"),
        number(row, "lambda_max"), number(row, "condition_number"), row["eps_min_criterion"],
        integer(row, "eps_iterations_min"), integer(row, "eps_iterations_max"),
        integer(row, "eps_reason_min"), integer(row, "eps_reason_max"),
        number(row, "eps_relative_error_min"), number(row, "eps_relative_error_max"),
        row["source_batch"],
    ])
    for cell in ws[ws.max_row]:
        style_body(cell)
    for cell in ws[ws.max_row][6:9] + ws[ws.max_row][14:16]:
        cell.number_format = "0.000000E+00"
for column, width in enumerate((8, 12, 31, 24, 28, 18, 18, 18, 18, 14, 12, 12, 12, 12, 18, 18, 24), 1):
    ws.column_dimensions[get_column_letter(column)].width = width
finish(ws, "A2", f"A1:Q{ws.max_row}")

# 3. Equivalent assembled sparsity.
ws = wb.create_sheet("等价稀疏度")
headers = ["p", "总DOFs", "nnz(M)", "nnz(M_g)", "nnz(T)", "nnz(P)", "nnz(P)/nnz(M)", "nnz(T)/nnz(M)"]
ws.append(headers)
for cell in ws[1]:
    style_header(cell)
for row in data:
    nnz_m = integer(row, "nnz_M")
    nnz_t = integer(row, "nnz_T")
    nnz_p = integer(row, "nnz_Pm")
    ws.append([
        integer(row, "p"), integer(row, "total_dofs"), nnz_m, integer(row, "nnz_Mg"),
        nnz_t, nnz_p, nnz_p / nnz_m, nnz_t / nnz_m,
    ])
    for cell in ws[ws.max_row]:
        style_body(cell)
    for cell in ws[ws.max_row][6:8]:
        cell.number_format = "0.000000"
for column, width in enumerate((8, 15, 16, 16, 16, 16, 20, 20), 1):
    ws.column_dimensions[get_column_letter(column)].width = width
finish(ws, "A2", f"A1:H{ws.max_row}")

# 4. Runtime details.
ws = wb.create_sheet("运行时间")
headers = ["p", "MPI ranks", "构造(s)", "λmin EPS(s)", "λmax EPS(s)", "EPS总计(s)", "总计/3600(h)", "min迭代", "max迭代"]
ws.append(headers)
for cell in ws[1]:
    style_header(cell)
for row in data:
    total = number(row, "time_eps_total_s")
    ws.append([
        integer(row, "p"), integer(row, "mpi_ranks"), number(row, "time_construction_s"),
        number(row, "time_eps_min_s"), number(row, "time_eps_max_s"), total, total / 3600.0,
        integer(row, "eps_iterations_min"), integer(row, "eps_iterations_max"),
    ])
    for cell in ws[ws.max_row]:
        style_body(cell)
    for cell in ws[ws.max_row][2:7]:
        cell.number_format = "0.000000E+00"
for column, width in enumerate((8, 12, 18, 18, 18, 18, 20, 12, 12), 1):
    ws.column_dimensions[get_column_letter(column)].width = width
finish(ws, "A2", f"A1:I{ws.max_row}")

# 5. Self-contained experiment definition, provenance, and current bottleneck.
ws = wb.create_sheet("实验与瓶颈说明")
add_title(
    ws,
    "二维均匀周期B样条 p=3,...,24 广义谱合并实验",
    "本页记录合并口径、矩阵含义、数据来源和当前高次数数值瓶颈；数值结果页不加入主观结论。",
    4,
)
description = [
    ("实验网格", "n_x=n_y=128；每方向128个周期自由度；总自由度16384。"),
    ("纳入次数", "p=3,4,...,24，共22个案例；每个p恰有一行。"),
    ("合并来源", "p=3..7来自shift-and-invert全批次；p=8..20来自高次数批次；p=21..24来自p=20..40延伸批次。"),
    ("重叠核对", "p=20在后两批中重复；λmin、λmax、条件数、迭代、误差、判据和状态逐字段完全一致，合并时采用p=8..20批次中的一行。"),
    ("周期knots", "均匀简单物理断点；区间外各延拓p个均匀spans；首尾自由度周期识别，不重复端点。"),
    ("精确质量阵", "M=M_y⊗M_x；一维M在物理spans上直接积分周期B样条。"),
    ("预条件子", "P=P_y⊗P_x，其中每方向P_d=T_dᵀM_{g,d}T_d，M_g为周期P1 consistent mass。"),
    ("谱问题", "完整二维广义Hermitian definite问题 Mv=λPv；不显式形成P⁻¹M。"),
    ("谱目标", "只汇总λmin、λmax和κ(P⁻¹M)=λmax/λmin；不汇总单独的κ(M)或κ(P)。"),
    ("MPI/线程", "所有纳入行均使用2个MPI ranks；批处理将OpenMP和常见BLAS线程数设为1。"),
    ("EPS设置", f"tol={manifest['eps_tol']}, ncv={manifest['eps_ncv']}, max_it={manifest['eps_max_it']}；纳入行的最小特征值均由residual判据收敛。"),
    ("未纳入p=25,26", "两点虽被EPS标为success，但相对均匀循环符号参考值的条件数偏差约为5.1e-3和2.35e-1，因此本合并表止于p=24。"),
    ("p=27..38瓶颈", "延伸批次的最小广义Ritz值被算成非正数，并由SPD检查拒绝；这些失败行没有有效条件数。"),
    ("p=39,40瓶颈", "SLEPc在以P为内积做正交化时报告度量数值不定；这些失败行没有有效条件数。"),
    ("数值尺度诊断", "p=27时一维P的条件数约7.21E+10；二维张量度量的条件数估计约为其平方5.20E+21，超过双精度可稳定分辨范围。"),
    ("当前瓶颈口径", "现有证据指向高次数下P的浮点正定性丢失，而非周期knot延拓或批处理状态错误；p=27及以上不得汇总为有效谱结果。"),
    ("生成Excel", "python3 work/create_periodic_mass_condition_uniform_p3_p24_n128_excel.py"),
    ("输出文件", "work/results/periodic_mass_condition_uniform_p3_p24_n128_combined/periodic_mass_condition_uniform_p3_p24_n128.xlsx"),
    ("Git commit", git_value("rev-parse", "HEAD")),
    ("Git工作树", "dirty" if git_value("status", "--porcelain") else "clean"),
]
ws.cell(4, 1, "项目")
ws.cell(4, 2, "内容")
style_header(ws.cell(4, 1))
style_header(ws.cell(4, 2))
for topic, value in description:
    ws.append([topic, value])
    fill = LIGHT_ORANGE if "瓶颈" in topic or topic == "未纳入p=25,26" else LIGHT_BLUE
    style_body(ws.cell(ws.max_row, 1), fill, True)
    style_body(ws.cell(ws.max_row, 2))
    ws.cell(ws.max_row, 2).alignment = Alignment(wrap_text=True, vertical="top")

hash_start = ws.max_row + 2
ws.cell(hash_start, 1, "文件")
ws.cell(hash_start, 2, "SHA-256")
style_header(ws.cell(hash_start, 1))
style_header(ws.cell(hash_start, 2))
provenance_files = [
    *SOURCES.values(), *MANIFESTS,
    ROOT / "examples/periodic_mass_condition_2d.cpp",
    ROOT / "work/run_periodic_mass_condition_uniform_high_p_n128_batch_2d.sh",
    ROOT / "work/run_periodic_mass_condition_uniform_p20_p40_n128_batch_2d.sh",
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

# 6. Preserve all merged source fields, plus explicit provenance.
ws = wb.create_sheet("合并原始数据")
raw_headers: list[str] = []
for row in data:
    for key in row:
        if key not in raw_headers:
            raw_headers.append(key)
ws.append(raw_headers)
for cell in ws[1]:
    style_header(cell)
for source_row in data:
    ws.append([convert_raw(source_row.get(key, "")) for key in raw_headers])
    for cell in ws[ws.max_row]:
        cell.border = Border(bottom=Side(style="hair", color="D9D9D9"))
for index, header in enumerate(raw_headers, 1):
    ws.column_dimensions[get_column_letter(index)].width = 62 if "file" in header else max(12, min(31, len(header) + 3))
finish(ws, "A2", f"A1:{get_column_letter(len(raw_headers))}{len(data) + 1}")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
wb.save(OUTPUT)
print(OUTPUT)
print("sheets=" + ",".join(wb.sheetnames))
print(f"validated_rows={len(data)} p_min={PS[0]} p_max={PS[-1]} charts={len(wb['条件数总览']._charts)}")
