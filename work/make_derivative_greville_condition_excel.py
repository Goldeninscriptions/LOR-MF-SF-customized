#!/usr/bin/env python3
"""Create the formatted 2D derivative-Greville spectral workbook."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


WORK_DIR = Path(__file__).resolve().parent
RESULT_DIR = WORK_DIR / "results" / "eps_derivative_greville_condition_batch_2d"
SOURCE = RESULT_DIR / "summary.tsv"
OUTPUT = RESULT_DIR / "derivative_greville_condition_numbers_2d.xlsx"
DEGREES = [3, 4, 5, 6, 7]
MESHES = [4, 8, 16, 32, 64, 128, 256, 512, 1024]
TARGETS = ("p", "pinv_k")


def load_rows() -> list[dict[str, str]]:
    with SOURCE.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))

    expected = {
        (str(degree), str(mesh), str(mesh), target)
        for degree in DEGREES
        for mesh in MESHES
        for target in TARGETS
    }
    actual = {
        (row["p"], row["Ex"], row["Ey"], row["target"])
        for row in rows
    }
    if len(rows) != len(actual):
        raise RuntimeError("summary.tsv contains duplicate (p, Ex, Ey, target) rows")
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise RuntimeError(
            f"incomplete result set: missing={missing}, extra={extra}"
        )
    return rows


def make_workbook(rows: list[dict[str, str]]) -> Workbook:
    records = {
        (int(row["p"]), int(row["Ex"]), row["target"]): row
        for row in rows
    }

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "条件数与时间"

    dark_blue = PatternFill("solid", fgColor="1F4E78")
    condition_blue = PatternFill("solid", fgColor="5B9BD5")
    time_green = PatternFill("solid", fgColor="70AD47")
    pale_blue = PatternFill("solid", fgColor="D9EAF7")
    white_font = Font(color="FFFFFF", bold=True)
    thin = Side(style="thin", color="A6A6A6")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    sheet.merge_cells("A1:A2")
    sheet["A1"] = "p"
    sheet["A1"].fill = dark_blue
    sheet["A1"].font = white_font
    sheet["A1"].alignment = Alignment(horizontal="center", vertical="center")

    subcolumns = (
        ("κ(P)", condition_blue),
        ("P 时间 (h)", time_green),
        ("κ(P⁻¹K)", condition_blue),
        ("P⁻¹K 时间 (h)", time_green),
    )
    column = 2
    for mesh in MESHES:
        start = column
        end = column + len(subcolumns) - 1
        sheet.merge_cells(
            start_row=1, start_column=start, end_row=1, end_column=end
        )
        cell = sheet.cell(1, start, f"{mesh}×{mesh}")
        cell.fill = dark_blue
        cell.font = white_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
        for label, fill in subcolumns:
            cell = sheet.cell(2, column, label)
            cell.fill = fill
            cell.font = white_font
            cell.alignment = Alignment(horizontal="center", vertical="center")
            column += 1

    for row_index, degree in enumerate(DEGREES, start=3):
        degree_cell = sheet.cell(row_index, 1, degree)
        degree_cell.fill = pale_blue
        degree_cell.font = Font(bold=True)
        degree_cell.alignment = Alignment(horizontal="center")
        column = 2
        for mesh in MESHES:
            p_record = records[(degree, mesh, "p")]
            pk_record = records[(degree, mesh, "pinv_k")]
            values = (
                (float(p_record["condition_number"]), "0.000000E+00"),
                (float(p_record["time_case_total_s"]) / 3600.0, "0.000"),
                (float(pk_record["condition_number"]), "0.000000E+00"),
                (float(pk_record["time_case_total_s"]) / 3600.0, "0.000"),
            )
            for value, number_format in values:
                cell = sheet.cell(row_index, column, value)
                cell.number_format = number_format
                cell.alignment = Alignment(horizontal="right")
                column += 1

    max_column = 1 + len(MESHES) * len(subcolumns)
    for row in sheet.iter_rows(
        min_row=1,
        max_row=2 + len(DEGREES),
        min_col=1,
        max_col=max_column,
    ):
        for cell in row:
            cell.border = border
    for column in range(1, max_column + 1):
        sheet.cell(1, column).border = border
        sheet.cell(2, column).border = border

    sheet.freeze_panes = "B3"
    sheet.sheet_view.showGridLines = False
    sheet.row_dimensions[1].height = 24
    sheet.row_dimensions[2].height = 26
    sheet.column_dimensions["A"].width = 7
    for column in range(2, max_column + 1):
        label = sheet.cell(2, column).value
        sheet.column_dimensions[get_column_letter(column)].width = (
            17 if "时间" in label else 16
        )

    raw = workbook.create_sheet("原始数据")
    source_headers = list(rows[0])
    derived_headers = ["time_eps_h", "time_case_total_h"]
    raw_headers = source_headers + derived_headers
    for column, header in enumerate(raw_headers, start=1):
        cell = raw.cell(1, column, header)
        cell.fill = dark_blue
        cell.font = white_font
        cell.alignment = Alignment(horizontal="center")
        cell.border = border

    integer_fields = {
        "p", "Ex", "Ey", "mpi_ranks", "free_dofs",
        "eps_iterations_min", "eps_iterations_max",
    }
    float_fields = {
        "nnz_K", "nnz_P", "lambda_min", "lambda_max",
        "condition_number", "eps_relative_error_min",
        "eps_relative_error_max", "assembly_K_s", "assembly_P_s",
        "time_eps_s", "time_case_total_s",
    }
    for row_index, result in enumerate(rows, start=2):
        values: list[object] = []
        for header in source_headers:
            value: object = result[header]
            if header in integer_fields:
                value = int(value)
            elif header in float_fields:
                value = float(value)
            values.append(value)
        values.extend(
            [
                float(result["time_eps_s"]) / 3600.0,
                float(result["time_case_total_s"]) / 3600.0,
            ]
        )
        for column, (header, value) in enumerate(zip(raw_headers, values), start=1):
            cell = raw.cell(row_index, column, value)
            cell.border = border
            if header in {
                "lambda_min", "lambda_max", "condition_number",
                "eps_relative_error_min", "eps_relative_error_max",
            }:
                cell.number_format = "0.000000000000E+00"
            elif header.endswith("_h"):
                cell.number_format = "0.000000"
            elif header.endswith("_s"):
                cell.number_format = "0.000"

    raw.freeze_panes = "A2"
    raw.auto_filter.ref = raw.dimensions
    raw.sheet_view.showGridLines = False
    for column, header in enumerate(raw_headers, start=1):
        width = 16
        if header == "result_file":
            width = 72
        raw.column_dimensions[get_column_letter(column)].width = width

    notes = workbook.create_sheet("说明")
    note_rows = (
        ("项目", "内容"),
        ("数据源", str(SOURCE)),
        ("预条件子", "derivative_greville_mass (P_DMG)"),
        ("κ(P)", "新预条件子矩阵 P 的谱条件数"),
        ("κ(P⁻¹K)", "广义特征值问题 K_s v = λ P v 的 λ_max/λ_min；未显式构造 P⁻¹K"),
        ("主表时间", "time_case_total_s / 3600，即该案例从组装到谱计算完成的总 wall-clock 小时"),
        ("明细 EPS 时间", "time_eps_s / 3600，仅包含两个极端特征值的 EPS 总时间"),
        ("生成时间", datetime.now().astimezone().isoformat(timespec="seconds")),
    )
    for row_index, row_values in enumerate(note_rows, start=1):
        for column, value in enumerate(row_values, start=1):
            cell = notes.cell(row_index, column, value)
            cell.border = border
            cell.alignment = Alignment(vertical="top", wrap_text=True)
            if row_index == 1:
                cell.fill = dark_blue
                cell.font = white_font
    notes.column_dimensions["A"].width = 20
    notes.column_dimensions["B"].width = 100
    notes.sheet_view.showGridLines = False

    return workbook


def main() -> None:
    rows = load_rows()
    workbook = make_workbook(rows)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
