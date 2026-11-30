#!/usr/bin/env python3
"""Create a formatted workbook for the 2D ten-method DMG solve sweep."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


WORK_DIR = Path(__file__).resolve().parent
RUN_DIR = (
    WORK_DIR
    / "results"
    / "derivative_greville_solve_2d"
    / "dmg-p3-p7-n4-n1024-ten-method-fixed-tolerances"
)
SOURCE = RUN_DIR / "summary.tsv"
OUTPUT = RUN_DIR / "dmg_ten_method_solve_2d.xlsx"

DEGREES = [3, 4, 5, 6, 7]
MESHES = [4, 8, 16, 32, 64, 128, 256, 512, 1024]
METHODS = [
    "left_p_amg_once",
    "left_p_jacobi_once",
    "left_p_cg_amg",
    "left_p_cg_jacobi",
    "right_p_amg_once",
    "right_p_jacobi_once",
    "right_p_cg_amg",
    "right_p_cg_jacobi",
    "direct_k_gamg",
    "direct_k_jacobi",
]
METHOD_LABELS = {
    "left_p_amg_once": "左P GMRES+1×AMG",
    "left_p_jacobi_once": "左P GMRES+1×Jacobi",
    "left_p_cg_amg": "左P GMRES+CG/AMG",
    "left_p_cg_jacobi": "左P GMRES+CG/Jacobi",
    "right_p_amg_once": "右P FGMRES+1×AMG",
    "right_p_jacobi_once": "右P FGMRES+1×Jacobi",
    "right_p_cg_amg": "右P FGMRES+CG/AMG",
    "right_p_cg_jacobi": "右P FGMRES+CG/Jacobi",
    "direct_k_gamg": "无P GMRES+自由GAMG",
    "direct_k_jacobi": "无P GMRES+自由Jacobi",
}

DARK = PatternFill("solid", fgColor="1F4E78")
BLUE = PatternFill("solid", fgColor="5B9BD5")
GREEN = PatternFill("solid", fgColor="70AD47")
ORANGE = PatternFill("solid", fgColor="ED7D31")
PALE = PatternFill("solid", fgColor="D9EAF7")
WHITE_BOLD = Font(color="FFFFFF", bold=True)
THIN = Side(style="thin", color="A6A6A6")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
NA_VALUES = {"", "NA", "not_recorded", "not_applicable"}


def read_rows() -> list[dict[str, str]]:
    if not SOURCE.is_file():
        raise RuntimeError(f"missing input: {SOURCE}")
    with SOURCE.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def validate(rows: list[dict[str, str]]) -> dict[tuple[int, int, str], dict[str, str]]:
    expected = {
        (degree, mesh, method)
        for degree in DEGREES
        for mesh in MESHES
        for method in METHODS
    }
    records: dict[tuple[int, int, str], dict[str, str]] = {}
    for row in rows:
        if row["status"] not in {"success", "reused", "resumed"}:
            raise RuntimeError(f"unsuccessful result: {row['case_id']} ({row['status']})")
        if int(row["return_code"]) != 0:
            raise RuntimeError(f"nonzero return code: {row['case_id']}")
        if int(row["Ex"]) != int(row["Ey"]):
            raise RuntimeError(f"non-square case: {row['case_id']}")
        key = (int(row["p"]), int(row["Ex"]), row["method"])
        if key in records:
            raise RuntimeError(f"duplicate result: {key}")
        records[key] = row
    actual = set(records)
    if actual != expected:
        raise RuntimeError(
            f"incomplete result set: missing={sorted(expected-actual)}, "
            f"extra={sorted(actual-expected)}"
        )

    # All methods at one discretization must use identical resources/tolerances.
    for degree in DEGREES:
        for mesh in MESHES:
            group = [records[(degree, mesh, method)] for method in METHODS]
            for field in ("mpi_ranks", "outer_rtol", "outer_atol"):
                values = {row[field] for row in group}
                if len(values) != 1:
                    raise RuntimeError(
                        f"unfair comparison at p={degree}, n={mesh}: "
                        f"{field}={sorted(values)}"
                    )
    return records


def header(cell: Any, fill: PatternFill = DARK) -> None:
    cell.fill = fill
    cell.font = WHITE_BOLD
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    cell.border = BORDER


def number(row: dict[str, str], field: str) -> float | None:
    value = row[field]
    return None if value in NA_VALUES else float(value)


def integer(row: dict[str, str], field: str) -> int | None:
    value = row[field]
    return None if value in NA_VALUES else int(float(value))


def pc_apply_total(row: dict[str, str]) -> float | None:
    # Direct-K PETSc PCs bypass the project's shell-PC timer, whose reported
    # zero is not a measurement of the true GAMG/Jacobi application cost.
    if row["method"].startswith("direct_k_"):
        return None
    return number(row, "T_PC_apply_s")


def pc_apply_count(row: dict[str, str]) -> int | None:
    if row["method"].startswith("direct_k_"):
        return None
    return integer(row, "N_PC_apply")


def pc_apply_average(row: dict[str, str]) -> float | None:
    total = pc_apply_total(row)
    count = pc_apply_count(row)
    if total is None or count in {None, 0}:
        return None
    return total / count


def method_time(row: dict[str, str]) -> float | None:
    parts = [
        number(row, "T_P_construction_s"),
        number(row, "T_outer_setup_s"),
        number(row, "T_outer_solve_s"),
    ]
    if any(value is None for value in parts):
        return None
    return sum(value for value in parts if value is not None)


def add_overview(
    workbook: Workbook,
    records: dict[tuple[int, int, str], dict[str, str]],
) -> None:
    sheet = workbook.active
    sheet.title = "综合明细"
    columns: list[tuple[str, str, str]] = [
        ("p", "p", "int"), ("n×n", "mesh", "text"),
        ("MPI ranks", "mpi_ranks", "int"), ("方法", "method_label", "text"),
        ("状态", "status", "text"), ("自由DOF", "free_dofs", "int"),
        ("nnz(K)", "nnz_K", "sci"), ("nnz(P)", "nnz_P", "sci"),
        ("K组装(s)", "T_K_assembly_s", "sec"),
        ("P构造(s)", "T_P_construction_s", "sec"),
        ("PC/KSP setup(s)", "T_PC_setup_s", "sec"),
        ("外层setup(s)", "T_outer_setup_s", "sec"),
        ("外层solve(s)", "T_outer_solve_s", "sec"),
        ("PC应用总计(s)", "pc_apply_total", "sec"),
        ("平均每次PC应用(s)", "pc_apply_average", "sec"),
        ("L2计算(s)", "T_L2_s", "sec"),
        ("总时间(s)", "T_total_s", "sec"),
        ("外迭代", "N_outer", "int"), ("PC应用", "N_PC_apply", "int"),
        ("内迭代总数", "N_inner_total", "int"),
        ("内迭代平均", "N_inner_average", "float"),
        ("内迭代最大", "N_inner_maximum", "int"),
        ("内层失败", "N_inner_failed", "int"),
        ("外层原因", "outer_reason", "int"),
        ("真相对残差", "relative_true_residual", "sci"),
        ("L2误差", "L2_error", "sci"),
    ]
    for col, (label, _, _) in enumerate(columns, 1):
        header(sheet.cell(1, col, label))

    out_row = 2
    for degree in DEGREES:
        for mesh in MESHES:
            for method in METHODS:
                row = records[(degree, mesh, method)]
                special: dict[str, Any] = {
                    "p": degree,
                    "mesh": f"{mesh}×{mesh}",
                    "method_label": METHOD_LABELS[method],
                    "pc_apply_total": pc_apply_total(row),
                    "pc_apply_average": pc_apply_average(row),
                    "N_PC_apply": pc_apply_count(row),
                }
                for col, (_, field, kind) in enumerate(columns, 1):
                    if field in special:
                        value = special[field]
                    elif kind == "int":
                        value = integer(row, field)
                    elif kind in {"sci", "sec", "hour", "float"}:
                        value = number(row, field)
                    else:
                        value = row[field]
                    cell = sheet.cell(out_row, col, value)
                    cell.border = BORDER
                    if kind == "sci":
                        cell.number_format = "0.000000E+00"
                    elif kind == "sec":
                        cell.number_format = "0.000000"
                    elif kind == "float":
                        cell.number_format = "0.000"
                out_row += 1

    sheet.freeze_panes = "F2"
    sheet.auto_filter.ref = sheet.dimensions
    sheet.sheet_view.showGridLines = False
    widths = [7, 11, 11, 27, 11, 13, 15, 15] + [17] * (len(columns) - 8)
    for col, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(col)].width = width
    sheet.row_dimensions[1].height = 38


def add_pivot(
    workbook: Workbook,
    title: str,
    records: dict[tuple[int, int, str], dict[str, str]],
    getter: Callable[[dict[str, str]], Any],
    number_format: str,
) -> None:
    sheet = workbook.create_sheet(title)
    sheet.merge_cells("A1:A2")
    sheet["A1"] = "p"
    header(sheet["A1"])
    fills = [BLUE] * 4 + [GREEN] * 4 + [ORANGE] * 2
    col = 2
    for mesh in MESHES:
        start = col
        end = col + len(METHODS) - 1
        sheet.merge_cells(start_row=1, start_column=start, end_row=1, end_column=end)
        header(sheet.cell(1, start, f"{mesh}×{mesh}"))
        for method, fill in zip(METHODS, fills):
            header(sheet.cell(2, col, METHOD_LABELS[method]), fill)
            col += 1

    for out_row, degree in enumerate(DEGREES, 3):
        pcell = sheet.cell(out_row, 1, degree)
        pcell.fill = PALE
        pcell.font = Font(bold=True)
        pcell.alignment = Alignment(horizontal="center")
        pcell.border = BORDER
        col = 2
        for mesh in MESHES:
            for method in METHODS:
                cell = sheet.cell(out_row, col, getter(records[(degree, mesh, method)]))
                cell.number_format = number_format
                cell.border = BORDER
                col += 1

    max_col = 1 + len(MESHES) * len(METHODS)
    for row in sheet.iter_rows(min_row=1, max_row=2, max_col=max_col):
        for cell in row:
            cell.border = BORDER
    sheet.freeze_panes = "B3"
    sheet.sheet_view.showGridLines = False
    sheet.column_dimensions["A"].width = 7
    for col in range(2, max_col + 1):
        sheet.column_dimensions[get_column_letter(col)].width = 18
    sheet.row_dimensions[1].height = 24
    sheet.row_dimensions[2].height = 54


def convert_raw(header_name: str, value: str) -> Any:
    if value in NA_VALUES:
        return None
    integer_fields = {
        "return_code", "p", "Ex", "Ey", "mpi_ranks", "free_dofs",
        "N_outer", "N_PC_apply", "N_inner_total", "N_inner_maximum",
        "N_inner_failed", "inner_last_reason", "outer_reason",
    }
    float_fields = {
        "outer_rtol", "outer_atol", "inner_rtol", "inner_atol",
        "nnz_K", "nnz_P", "N_inner_average", "absolute_true_residual",
        "relative_true_residual", "L2_error",
    }
    try:
        if header_name in integer_fields:
            return int(float(value))
        if header_name.startswith("T_") or header_name in float_fields:
            return float(value)
    except ValueError:
        pass
    return value


def add_raw(workbook: Workbook, rows: list[dict[str, str]]) -> None:
    sheet = workbook.create_sheet("原始数据")
    headers = list(rows[0])
    for col, name in enumerate(headers, 1):
        header(sheet.cell(1, col, name))
    for out_row, row in enumerate(rows, 2):
        for col, name in enumerate(headers, 1):
            value = convert_raw(name, row[name])
            cell = sheet.cell(out_row, col, value)
            cell.border = BORDER
            if isinstance(value, float):
                cell.number_format = "0.000000E+00"
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    sheet.sheet_view.showGridLines = False
    for col, name in enumerate(headers, 1):
        width = 16
        if name in {"case_id", "result_file", "console_file", "reused_from"}:
            width = 60
        sheet.column_dimensions[get_column_letter(col)].width = width


def add_notes(workbook: Workbook, rows: list[dict[str, str]]) -> None:
    sheet = workbook.create_sheet("说明")
    statuses: dict[str, int] = {}
    for row in rows:
        statuses[row["status"]] = statuses.get(row["status"], 0) + 1
    entries = [
        ("项目", "内容"),
        ("数据源", str(SOURCE)),
        ("结果完整性", "450/450：5 个 p × 9 个网格 × 10 种方法；失败清单为空"),
        ("状态统计", ", ".join(f"{key}={value}" for key, value in sorted(statuses.items()))),
        ("公平性检查", "同一个 (p,n) 的 10 种方法使用相同 MPI ranks、outer_rtol 和 outer_atol"),
        ("一次 AMG/Jacobi", "直接执行一次预条件器应用，不启动内层 CG"),
        ("CG/AMG 与 CG/Jacobi", "每次应用 P⁻¹ 时启动内层 CG，并分别使用 GAMG 或 Jacobi 作为内层 PC"),
        ("无 P", "不构造 derivative-Greville P；GAMG/Jacobi 直接作为高阶 K 的 PETSc PC，由外层 GMRES 自由调用"),
        ("总时间", "T_total_s = time_case_total_s，单位为秒；包含组装、预条件器构造、setup、solve 和 L2 误差计算"),
        ("方法所耗时间", "T_method = T_P_construction + T_outer_setup + T_outer_solve，单位为秒；无 P 方法的 P 构造时间为 0"),
        ("阶段时间的嵌套关系", "PC/KSP setup 包含在完整外层 setup 中；PC 应用总计包含在外层 solve 中。各列不能直接相加"),
        ("PC应用计时", "对 8 种 P 方法，PC应用总计为全部 P⁻¹ 应用时间，平均值由总计/应用次数得到；直接 K 方法绕过项目计时器，原始 0 不代表真实成本，因此汇总表留空"),
        ("直接K的PC setup", "直接 K 的独立 GAMG/Jacobi setup 未被项目计时器可靠拆出；比较时应使用完整外层 setup 时间"),
        ("空白单元格", "该方法不适用或原始结果记录为 NA；没有用 0 替代"),
        ("收敛说明", "表中保留真实残差和 L2 误差，不因误差大小过滤结果；outer_reason > 0 表示 PETSc 正收敛"),
        ("生成时间", datetime.now().astimezone().isoformat(timespec="seconds")),
    ]
    for row_index, values in enumerate(entries, 1):
        for col, value in enumerate(values, 1):
            cell = sheet.cell(row_index, col, value)
            cell.border = BORDER
            cell.alignment = Alignment(vertical="top", wrap_text=True)
            if row_index == 1:
                header(cell)
    sheet.column_dimensions["A"].width = 22
    sheet.column_dimensions["B"].width = 115
    sheet.sheet_view.showGridLines = False


def main() -> None:
    rows = read_rows()
    records = validate(rows)
    workbook = Workbook()
    add_overview(workbook, records)
    add_pivot(workbook, "总时间(s)", records, lambda r: number(r, "T_total_s"), "0.000000")
    add_pivot(workbook, "K组装时间(s)", records, lambda r: number(r, "T_K_assembly_s"), "0.000000")
    add_pivot(workbook, "方法所耗时间(s)", records, method_time, "0.000000")
    add_pivot(workbook, "P构造时间(s)", records, lambda r: number(r, "T_P_construction_s"), "0.000000")
    add_pivot(workbook, "PC设置时间(s)", records, lambda r: number(r, "T_PC_setup_s"), "0.000000")
    add_pivot(workbook, "外层设置时间(s)", records, lambda r: number(r, "T_outer_setup_s"), "0.000000")
    add_pivot(workbook, "求解时间(s)", records, lambda r: number(r, "T_outer_solve_s"), "0.000000")
    add_pivot(workbook, "PC应用总时间(s)", records, pc_apply_total, "0.000000")
    add_pivot(workbook, "平均PC应用时间(s)", records, pc_apply_average, "0.000000E+00")
    add_pivot(workbook, "L2计算时间(s)", records, lambda r: number(r, "T_L2_s"), "0.000000")
    add_pivot(workbook, "外迭代数", records, lambda r: integer(r, "N_outer"), "0")
    add_pivot(workbook, "内迭代总数", records, lambda r: integer(r, "N_inner_total"), "0")
    add_pivot(workbook, "真相对残差", records, lambda r: number(r, "relative_true_residual"), "0.000000E+00")
    add_pivot(workbook, "L2误差", records, lambda r: number(r, "L2_error"), "0.000000E+00")
    add_raw(workbook, rows)
    add_notes(workbook, rows)
    workbook.save(OUTPUT)

    checked = load_workbook(OUTPUT, read_only=True, data_only=False)
    expected_sheets = [
        "综合明细", "总时间(s)", "K组装时间(s)", "方法所耗时间(s)", "P构造时间(s)",
        "PC设置时间(s)", "外层设置时间(s)", "求解时间(s)",
        "PC应用总时间(s)", "平均PC应用时间(s)", "L2计算时间(s)",
        "外迭代数", "内迭代总数", "真相对残差",
        "L2误差", "原始数据", "说明",
    ]
    if checked.sheetnames != expected_sheets:
        raise RuntimeError(f"unexpected workbook sheets: {checked.sheetnames}")
    if checked["综合明细"].max_row != 451 or checked["原始数据"].max_row != 451:
        raise RuntimeError("workbook row count is incorrect")
    checked.close()
    print(OUTPUT)


if __name__ == "__main__":
    main()
