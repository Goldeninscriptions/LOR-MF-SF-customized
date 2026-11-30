#!/usr/bin/env python3
"""Combine derivative-Greville nested solves and direct-K GAMG in one workbook."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import Any

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


WORK_DIR = Path(__file__).resolve().parent
OLD_RUN = (
    WORK_DIR
    / "results"
    / "derivative_greville_solve_2d"
    / "dmg-p3-p7-n8-n1024-left-right-nested-gamg"
)
DIRECT_RUN = (
    WORK_DIR
    / "results"
    / "direct_k_gmres_gamg_2d"
    / "direct-k-gmres-gamg-match-dmg-p3-p7-n8-n1024-left-right-nested-gamg"
)
OLD_SOURCE = OLD_RUN / "summary.tsv"
DIRECT_SOURCE = DIRECT_RUN / "summary.tsv"
OUTPUT_DIR = WORK_DIR / "results" / "derivative_greville_solve_comparison_2d"
OUTPUT = OUTPUT_DIR / "derivative_greville_vs_direct_k_gmres_gamg_2d.xlsx"

DEGREES = [3, 4, 5, 6, 7]
MESHES = [8, 16, 32, 64, 128, 256, 512, 1024]
OLD_METHODS = ["left_gmres_cg", "right_fgmres_cg"]
DIRECT_METHOD = "left_gmres_k_gamg"
METHODS = OLD_METHODS + [DIRECT_METHOD]
METHOD_LABELS = {
    "left_gmres_cg": "P-DMG 左 GMRES+CG/GAMG",
    "right_fgmres_cg": "P-DMG 右 FGMRES+CG/GAMG",
    "left_gmres_k_gamg": "K 直接 GMRES+GAMG",
}
SHORT_LABELS = {
    "left_gmres_cg": "P左GMRES",
    "right_fgmres_cg": "P右FGMRES",
    "left_gmres_k_gamg": "K直接GMRES",
}

DARK_BLUE = PatternFill("solid", fgColor="1F4E78")
MID_BLUE = PatternFill("solid", fgColor="5B9BD5")
GREEN = PatternFill("solid", fgColor="70AD47")
ORANGE = PatternFill("solid", fgColor="ED7D31")
PALE_BLUE = PatternFill("solid", fgColor="D9EAF7")
PALE_GREEN = PatternFill("solid", fgColor="E2F0D9")
PALE_ORANGE = PatternFill("solid", fgColor="FCE4D6")
WHITE_FONT = Font(color="FFFFFF", bold=True)
THIN = Side(style="thin", color="A6A6A6")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def read_tsv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise RuntimeError(f"missing input: {path}")
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def validate_and_index(
    old_rows: list[dict[str, str]], direct_rows: list[dict[str, str]]
) -> dict[tuple[int, int, str], dict[str, str]]:
    expected = {
        (degree, mesh, method)
        for degree in DEGREES
        for mesh in MESHES
        for method in METHODS
    }
    records: dict[tuple[int, int, str], dict[str, str]] = {}
    for row in old_rows:
        if row["status"] != "success":
            raise RuntimeError(f"old experiment is not successful: {row['case_id']}")
        key = (int(row["p"]), int(row["Ex"]), row["method"])
        if int(row["Ex"]) != int(row["Ey"]):
            raise RuntimeError(f"non-square old case: {row['case_id']}")
        if key in records:
            raise RuntimeError(f"duplicate result: {key}")
        records[key] = row
    for row in direct_rows:
        if row["status"] != "success":
            raise RuntimeError(f"direct-K experiment is not successful: {row['case_id']}")
        key = (int(row["p"]), int(row["Ex"]), row["method"])
        if int(row["Ex"]) != int(row["Ey"]):
            raise RuntimeError(f"non-square direct-K case: {row['case_id']}")
        if key in records:
            raise RuntimeError(f"duplicate result: {key}")
        records[key] = row
    actual = set(records)
    if actual != expected:
        raise RuntimeError(
            f"incomplete result set: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )

    # The comparison is meaningful only if all three methods used the same
    # decomposition and outer stopping tolerances for each discretization.
    for degree in DEGREES:
        for mesh in MESHES:
            rows = [records[(degree, mesh, method)] for method in METHODS]
            ranks = {row["mpi_ranks"] for row in rows}
            rtols = {row["outer_rtol"] for row in rows}
            atols = {row["outer_atol"] for row in rows}
            if len(ranks) != 1 or len(rtols) != 1 or len(atols) != 1:
                raise RuntimeError(
                    f"unfair comparison at p={degree}, n={mesh}: "
                    f"ranks={ranks}, rtol={rtols}, atol={atols}"
                )
    return records


def number(row: dict[str, str], old_key: str, direct_key: str) -> float:
    key = direct_key if row["method"] == DIRECT_METHOD else old_key
    return float(row[key])


def integer(row: dict[str, str], key: str) -> int:
    return int(float(row[key]))


def style_header(cell: Any, fill: PatternFill = DARK_BLUE) -> None:
    cell.fill = fill
    cell.font = WHITE_FONT
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    cell.border = BORDER


def add_overview(
    workbook: Workbook,
    records: dict[tuple[int, int, str], dict[str, str]],
) -> None:
    sheet = workbook.active
    sheet.title = "综合对比"
    headers = [
        "p", "n×n", "MPI ranks", "自由DOF",
        "P左 总时间(h)", "P左 P构造(s)", "P左 setup(s)", "P左 solve(s)",
        "P左 外迭代", "P左 内迭代总数", "P左 真相对残差", "P左 L2误差",
        "P右 总时间(h)", "P右 P构造(s)", "P右 setup(s)", "P右 solve(s)",
        "P右 外迭代", "P右 内迭代总数", "P右 真相对残差", "P右 L2误差",
        "K直接 总时间(h)", "K直接 setup(s)", "K直接 solve(s)",
        "K直接 外迭代", "K直接 真相对残差", "K直接 L2误差",
        "总时间加速比 K/P左", "总时间加速比 K/P右",
        "solve加速比 K/P左", "solve加速比 K/P右",
    ]
    for column, header in enumerate(headers, start=1):
        fill = DARK_BLUE
        if 5 <= column <= 12:
            fill = MID_BLUE
        elif 13 <= column <= 20:
            fill = GREEN
        elif 21 <= column <= 26:
            fill = ORANGE
        style_header(sheet.cell(1, column, header), fill)

    row_index = 2
    for degree in DEGREES:
        for mesh in MESHES:
            left = records[(degree, mesh, "left_gmres_cg")]
            right = records[(degree, mesh, "right_fgmres_cg")]
            direct = records[(degree, mesh, DIRECT_METHOD)]
            left_total = float(left["T_end_to_end_s"])
            right_total = float(right["T_end_to_end_s"])
            direct_total = float(direct["T_end_to_end_s"])
            left_solve = float(left["T_outer_solve_s"])
            right_solve = float(right["T_outer_solve_s"])
            direct_solve = float(direct["T_outer_solve_s"])
            values: list[Any] = [
                degree, f"{mesh}×{mesh}", integer(left, "mpi_ranks"),
                integer(left, "free_dofs"),
                left_total / 3600.0, float(left["T_P_construction_s"]),
                float(left["T_outer_setup_s"]), left_solve,
                integer(left, "N_outer"), integer(left, "N_inner_total"),
                float(left["relative_true_residual"]), float(left["L2_error"]),
                right_total / 3600.0, float(right["T_P_construction_s"]),
                float(right["T_outer_setup_s"]), right_solve,
                integer(right, "N_outer"), integer(right, "N_inner_total"),
                float(right["relative_true_residual"]), float(right["L2_error"]),
                direct_total / 3600.0,
                float(direct["T_GMRES_GAMG_setup_s"]), direct_solve,
                integer(direct, "N_outer"),
                float(direct["relative_true_residual"]), float(direct["L2_error"]),
                direct_total / left_total, direct_total / right_total,
                direct_solve / left_solve, direct_solve / right_solve,
            ]
            for column, value in enumerate(values, start=1):
                cell = sheet.cell(row_index, column, value)
                cell.border = BORDER
                if column in {5, 13, 21}:
                    cell.number_format = "0.000000"
                elif column in {7, 8, 15, 16, 22, 23}:
                    cell.number_format = "0.000000"
                elif column in {11, 12, 19, 20, 25, 26}:
                    cell.number_format = "0.000000E+00"
                elif column >= 27:
                    cell.number_format = "0.000"
            row_index += 1

    sheet.freeze_panes = "E2"
    sheet.auto_filter.ref = sheet.dimensions
    sheet.sheet_view.showGridLines = False
    sheet.row_dimensions[1].height = 42
    widths = [7, 12, 11, 14] + [16] * (len(headers) - 4)
    for column, width in enumerate(widths, start=1):
        sheet.column_dimensions[get_column_letter(column)].width = width


def add_pivot_sheet(
    workbook: Workbook,
    title: str,
    records: dict[tuple[int, int, str], dict[str, str]],
    value_getter: Any,
    number_format: str,
) -> None:
    sheet = workbook.create_sheet(title)
    sheet.merge_cells("A1:A2")
    style_header(sheet["A1"])
    sheet["A1"] = "p"
    column = 2
    fills = [MID_BLUE, GREEN, ORANGE]
    for mesh in MESHES:
        start = column
        end = column + len(METHODS) - 1
        sheet.merge_cells(start_row=1, start_column=start, end_row=1, end_column=end)
        top = sheet.cell(1, start, f"{mesh}×{mesh}")
        style_header(top)
        for method, fill in zip(METHODS, fills):
            cell = sheet.cell(2, column, SHORT_LABELS[method])
            style_header(cell, fill)
            column += 1
    for row_index, degree in enumerate(DEGREES, start=3):
        p_cell = sheet.cell(row_index, 1, degree)
        p_cell.fill = PALE_BLUE
        p_cell.font = Font(bold=True)
        p_cell.alignment = Alignment(horizontal="center")
        p_cell.border = BORDER
        column = 2
        for mesh in MESHES:
            for method in METHODS:
                cell = sheet.cell(
                    row_index,
                    column,
                    value_getter(records[(degree, mesh, method)]),
                )
                cell.number_format = number_format
                cell.border = BORDER
                column += 1
    max_column = 1 + len(MESHES) * len(METHODS)
    for row in sheet.iter_rows(min_row=1, max_row=2, min_col=1, max_col=max_column):
        for cell in row:
            cell.border = BORDER
    sheet.freeze_panes = "B3"
    sheet.sheet_view.showGridLines = False
    sheet.column_dimensions["A"].width = 7
    for column in range(2, max_column + 1):
        sheet.column_dimensions[get_column_letter(column)].width = 15
    sheet.row_dimensions[1].height = 24
    sheet.row_dimensions[2].height = 32


def convert_raw_value(header: str, value: str) -> Any:
    if value in {"NA", "not_recorded", "not_applicable", ""}:
        return value
    integer_fields = {
        "return_code", "p", "Ex", "Ey", "mpi_ranks", "outer_max_it",
        "gamg_smooth_steps", "free_dofs", "N_outer", "N_pc_apply",
        "N_inner_total", "N_inner_maximum", "N_inner_failed", "outer_reason",
    }
    numeric_prefixes = ("T_", "memory_bytes", "nnz_")
    numeric_fields = {
        "outer_rtol", "outer_atol", "outer_dtol", "inner_rtol", "inner_atol",
        "gamg_threshold", "N_inner_average", "abs_true_residual",
        "relative_true_residual", "L2_error",
    }
    try:
        if header in integer_fields:
            return int(float(value))
        if header.startswith(numeric_prefixes) or header in numeric_fields:
            return float(value)
    except ValueError:
        return value
    return value


def add_raw_sheet(
    workbook: Workbook, title: str, rows: list[dict[str, str]]
) -> None:
    sheet = workbook.create_sheet(title)
    headers = list(rows[0])
    for column, header in enumerate(headers, start=1):
        style_header(sheet.cell(1, column, header))
    for row_index, row in enumerate(rows, start=2):
        for column, header in enumerate(headers, start=1):
            value = convert_raw_value(header, row[header])
            cell = sheet.cell(row_index, column, value)
            cell.border = BORDER
            if isinstance(value, float):
                cell.number_format = "0.000000E+00"
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    sheet.sheet_view.showGridLines = False
    for column, header in enumerate(headers, start=1):
        width = 16
        if header in {"case_id", "source_case_id"}:
            width = 42
        elif header in {"result_file", "console_file"}:
            width = 72
        sheet.column_dimensions[get_column_letter(column)].width = width


def add_notes(workbook: Workbook) -> None:
    sheet = workbook.create_sheet("说明")
    rows = [
        ("项目", "内容"),
        ("旧实验数据", str(OLD_SOURCE)),
        ("直接 K 数据", str(DIRECT_SOURCE)),
        ("P-DMG 左", "derivative_greville_mass；左预条件 GMRES；每次应用 P⁻¹ 时使用内层 CG+GAMG"),
        ("P-DMG 右", "derivative_greville_mass；右预条件 FGMRES；每次应用 P⁻¹ 时使用内层 CG+GAMG"),
        ("K 直接", "不构造 P-DMG；PETSc PCGAMG 直接建立在高阶刚度矩阵 K 上，外层为左预条件 GMRES"),
        ("公平性检查", "每个 (p,n) 的三种方法必须具有相同 MPI ranks、outer_rtol 和 outer_atol，否则生成程序直接报错"),
        ("setup 时间", "P-DMG 方法为 T_outer_setup_s；直接 K 方法为 T_GMRES_GAMG_setup_s。二者均包含相应 AMG 与外层 KSP setup"),
        ("总时间", "T_end_to_end_s/3600，包括矩阵装配、预条件器构造（若适用）、setup、solve 和 L2 误差计算"),
        ("加速比", "K 直接方法时间 ÷ P-DMG 方法时间；大于 1 表示 P-DMG 方法更快"),
        ("直接 K 的 AMG 次数", "当前直接 PETSc PCGAMG 不经过项目的 shell 计数器，因此未记录 V-cycle/PCApply 次数；不要把原始 pc_applications=0 当作真实次数"),
        ("空值", "直接 K 方法没有 P-DMG 构造时间和内层 CG 迭代数；综合表中这些项目不设置对应列，而不是用 0 代替"),
        ("生成时间", datetime.now().astimezone().isoformat(timespec="seconds")),
    ]
    for row_index, values in enumerate(rows, start=1):
        for column, value in enumerate(values, start=1):
            cell = sheet.cell(row_index, column, value)
            cell.border = BORDER
            cell.alignment = Alignment(vertical="top", wrap_text=True)
            if row_index == 1:
                style_header(cell)
    sheet.column_dimensions["A"].width = 24
    sheet.column_dimensions["B"].width = 115
    sheet.sheet_view.showGridLines = False


def main() -> None:
    old_rows = read_tsv(OLD_SOURCE)
    direct_rows = read_tsv(DIRECT_SOURCE)
    records = validate_and_index(old_rows, direct_rows)

    workbook = Workbook()
    add_overview(workbook, records)
    add_pivot_sheet(
        workbook,
        "总时间(h)",
        records,
        lambda row: number(row, "T_end_to_end_h", "T_end_to_end_h"),
        "0.000000",
    )
    add_pivot_sheet(
        workbook,
        "求解时间(s)",
        records,
        lambda row: number(row, "T_outer_solve_s", "T_outer_solve_s"),
        "0.000000",
    )
    add_pivot_sheet(
        workbook,
        "外迭代数",
        records,
        lambda row: integer(row, "N_outer"),
        "0",
    )
    add_pivot_sheet(
        workbook,
        "真相对残差",
        records,
        lambda row: number(row, "relative_true_residual", "relative_true_residual"),
        "0.000000E+00",
    )
    add_raw_sheet(workbook, "新P实验明细", old_rows)
    add_raw_sheet(workbook, "直接K实验明细", direct_rows)
    add_notes(workbook)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    workbook.save(OUTPUT)

    # Reopen the artifact so a corrupt or partially written xlsx is detected.
    checked = load_workbook(OUTPUT, read_only=True, data_only=False)
    expected_sheets = {
        "综合对比", "总时间(h)", "求解时间(s)", "外迭代数", "真相对残差",
        "新P实验明细", "直接K实验明细", "说明",
    }
    if set(checked.sheetnames) != expected_sheets:
        raise RuntimeError(f"unexpected workbook sheets: {checked.sheetnames}")
    if checked["综合对比"].max_row != 1 + len(DEGREES) * len(MESHES):
        raise RuntimeError("overview row count is incorrect")
    checked.close()
    print(OUTPUT)


if __name__ == "__main__":
    main()
