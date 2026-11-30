#!/usr/bin/env python3
"""Combine all four 2D FD parameter sweeps into one formatted workbook."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from openpyxl import Workbook, load_workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


WORK_DIR = Path(__file__).resolve().parent
RESULT_ROOT = WORK_DIR / "results" / "fast_diagonalization_2d"
OUTPUT = RESULT_ROOT / "all_fd_results_2d.xlsx"

DEGREES = [3, 4, 5, 6, 7]
MESHES = [4, 8, 16, 32, 64, 128, 256, 512, 1024]
METHODS = ["p_left", "p_right", "k_left", "k_right"]
METHODS_INFO = {
    "p_left": {
        "label": "P-FD 左GMRES",
        "short": "P左",
        "directory": "fd-left-gmres-p3-p7-n4-n1024",
        "solver": "left_gmres_fd",
        "source": "derivative_greville_mass",
        "fill": "5B9BD5",
    },
    "p_right": {
        "label": "P-FD 右FGMRES",
        "short": "P右",
        "directory": "fd-right-fgmres-p3-p7-n4-n1024",
        "solver": "right_fgmres_fd",
        "source": "derivative_greville_mass",
        "fill": "70AD47",
    },
    "k_left": {
        "label": "K-FD 左GMRES",
        "short": "K左",
        "directory": "fd-left-gmres-high-order-k-p3-p7-n4-n1024",
        "solver": "left_gmres_k_fd",
        "source": "high_order_stiffness_tensor",
        "fill": "ED7D31",
    },
    "k_right": {
        "label": "K-FD 右FGMRES",
        "short": "K右",
        "directory": "fd-right-fgmres-high-order-k-p3-p7-n4-n1024",
        "solver": "right_fgmres_k_fd",
        "source": "high_order_stiffness_tensor",
        "fill": "8064A2",
    },
}
MEMORY_RUNS = {
    "p_left": "fd-memory-p7-n1024-p-left",
    "p_right": "fd-memory-p7-n1024-p-right",
    "k_left": "fd-memory-p7-n1024-k-left",
    "k_right": "fd-memory-p7-n1024-k-right",
}

DARK = PatternFill("solid", fgColor="1F4E78")
PALE = PatternFill("solid", fgColor="D9EAF7")
GOOD = PatternFill("solid", fgColor="C6EFCE")
BAD = PatternFill("solid", fgColor="FFC7CE")
WHITE_BOLD = Font(color="FFFFFF", bold=True)
THIN = Side(style="thin", color="A6A6A6")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def read_tsv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise RuntimeError(f"missing input: {path}")
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def load_and_validate() -> dict[tuple[int, int, str], dict[str, str]]:
    expected = {
        (degree, mesh, method)
        for degree in DEGREES
        for mesh in MESHES
        for method in METHODS
    }
    records: dict[tuple[int, int, str], dict[str, str]] = {}
    for method in METHODS:
        info = METHODS_INFO[method]
        run_dir = RESULT_ROOT / str(info["directory"])
        failures = read_tsv(run_dir / "failures.tsv")
        if failures:
            raise RuntimeError(f"{method} has {len(failures)} failed cases")
        rows = read_tsv(run_dir / "summary.tsv")
        for row in rows:
            degree, mesh = int(row["p"]), int(row["n"])
            if int(row["Ex"]) != mesh or int(row["Ey"]) != mesh:
                raise RuntimeError(f"non-square or inconsistent case: {row['case_id']}")
            if row["status"] != "success" or int(row["return_code"]) != 0:
                raise RuntimeError(
                    f"unsuccessful case: {row['case_id']} "
                    f"status={row['status']} rc={row['return_code']}"
                )
            row = dict(row)
            row["method"] = method
            row["method_label"] = str(info["label"])
            row["solver"] = str(info["solver"])
            row["matrix_source"] = str(info["source"])
            row["run_directory"] = str(run_dir)
            key = (degree, mesh, method)
            if key in records:
                raise RuntimeError(f"duplicate case: {key}")
            records[key] = row

    actual = set(records)
    if actual != expected:
        raise RuntimeError(
            f"incomplete result set: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )

    # Comparisons at fixed (p,n) must use exactly the same MPI decomposition
    # and the same single-threaded BLAS/OpenMP configuration.
    fields = (
        "MPI_ranks", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "MKL_DYNAMIC",
    )
    for degree in DEGREES:
        for mesh in MESHES:
            group = [records[(degree, mesh, method)] for method in METHODS]
            for field in fields:
                values = {row[field] for row in group}
                if len(values) != 1:
                    raise RuntimeError(
                        f"inconsistent {field} at p={degree}, n={mesh}: {values}"
                    )
    return records


def load_memory_comparison() -> dict[str, dict[str, str]]:
    records: dict[str, dict[str, str]] = {}
    for method in METHODS:
        path = RESULT_ROOT / MEMORY_RUNS[method] / "summary.tsv"
        rows = read_tsv(path)
        selected = [row for row in rows if row["p"] == "7" and row["n"] == "1024"]
        if len(selected) != 1:
            raise RuntimeError(f"expected one p=7,n=1024 memory result in {path}")
        row = selected[0]
        if row["status"] != "success" or int(row["return_code"]) != 0:
            raise RuntimeError(f"unsuccessful memory result: {path}")
        for field in (
            "FD_estimated_memory_bytes_per_rank_max",
            "peak_RSS_bytes_per_rank_max",
            "peak_RSS_bytes_rank_sum_upper_bound",
        ):
            if number(row, field) is None:
                raise RuntimeError(f"missing {field} in {path}")
        records[method] = row
    if {records[method]["MPI_ranks"] for method in METHODS} != {"56"}:
        raise RuntimeError("memory comparison did not consistently use 56 MPI ranks")
    return records


def number(row: dict[str, str], field: str) -> float | None:
    value = row.get(field, "")
    return None if value in {"", "NA", "not_recorded", "not_applicable"} else float(value)


def integer(row: dict[str, str], field: str) -> int | None:
    value = number(row, field)
    return None if value is None else int(value)


def style_header(cell: Any, fill: PatternFill = DARK) -> None:
    cell.fill = fill
    cell.font = WHITE_BOLD
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    cell.border = BORDER


def style_body(cell: Any) -> None:
    cell.border = BORDER
    cell.alignment = Alignment(vertical="center")


def add_readme(workbook: Workbook) -> None:
    sheet = workbook.active
    sheet.title = "说明"
    rows = [
        ("2D Fast Diagonalization 全部批量实验汇总", None),
        ("生成时间", datetime.now().astimezone().isoformat(timespec="seconds")),
        ("算例范围", "p=3,4,5,6,7；n=4,8,...,1024；每种方法45组，共180组"),
        ("网格与区域", "n×n，k_refine，最高连续性；(0,2)×(0,1)，全Dirichlet"),
        ("P-FD", "derivative_greville_mass 的 Fast Diagonalization 近似逆"),
        ("K-FD", "高阶刚度矩阵张量结构的 Fast Diagonalization；该批结果中通常1次外迭代"),
        ("方法", "P-FD左GMRES、P-FD右FGMRES、K-FD左GMRES、K-FD右FGMRES"),
        ("容差", "outer_rtol=1e-8，outer_atol=1e-12（由批处理manifest记录）"),
        ("MPI ranks", "n=4–64: 1；128: 2；256: 7；512: 27；1024: 56"),
        ("线程", "OMP/OpenBLAS/MKL/BLIS均为1，MKL_DYNAMIC=FALSE"),
        ("时间口径", "全部时间单位为秒；case总时间是程序记录的端到端时间；wall_s仅为外层shell整秒计时"),
        ("outer_total", "outer_setup + outer_solve；不要再与FD setup相加，FD setup已发生在outer setup路径内"),
        ("FD apply", "累计时间、平均单次时间和调用次数均来自求解器内部计时"),
        ("完整性", "生成前强制检查四批各45组、全部success、返回码0，并核对同一(p,n)的MPI/线程配置"),
        ("峰值内存页", "四种方法重新运行p=7,n=1024,56 ranks；峰值RSS来自每个rank的OS生命周期高水位"),
    ]
    sheet.merge_cells("A1:B1")
    sheet["A1"] = rows[0][0]
    style_header(sheet["A1"])
    sheet["A1"].font = Font(color="FFFFFF", bold=True, size=14)
    for index, (key, value) in enumerate(rows[1:], 2):
        sheet.cell(index, 1, key)
        sheet.cell(index, 2, value)
        for col in (1, 2):
            style_body(sheet.cell(index, col))
            sheet.cell(index, col).alignment = Alignment(vertical="top", wrap_text=True)
        sheet.cell(index, 1).fill = PALE
        sheet.cell(index, 1).font = Font(bold=True)
    sheet.column_dimensions["A"].width = 21
    sheet.column_dimensions["B"].width = 110
    sheet.row_dimensions[1].height = 30
    sheet.sheet_view.showGridLines = False


def add_overview(
    workbook: Workbook,
    records: dict[tuple[int, int, str], dict[str, str]],
) -> None:
    sheet = workbook.create_sheet("综合明细")
    columns: list[tuple[str, str, str]] = [
        ("p", "p", "int"), ("n×n", "mesh", "text"),
        ("MPI ranks", "MPI_ranks", "int"), ("方法", "method_label", "text"),
        ("求解器选项", "solver", "text"), ("矩阵来源", "matrix_source", "text"),
        ("状态", "status", "text"), ("返回码", "return_code", "int"),
        ("FD setup(s)", "FD_setup_s", "sec"),
        ("FD apply平均(s)", "FD_apply_average_s", "sec"),
        ("FD apply累计(s)", "FD_apply_total_s", "sec"),
        ("FD apply次数", "FD_apply_calls", "int"),
        ("外层setup(s)", "outer_setup_s", "sec"),
        ("外层solve(s)", "outer_solve_s", "sec"),
        ("外层总计(s)", "outer_total_s", "sec"),
        ("case总时间(s)", "case_total_s", "sec"),
        ("shell wall(s)", "wall_s", "sec"),
        ("外迭代", "outer_iterations", "int"),
        ("真相对残差", "relative_true_residual", "sci"),
        ("L2误差", "L2_error", "sci"),
        ("PETSc收敛原因", "PETSc_convergence_reason", "int"),
        ("CPU affinity", "CPU_affinity", "text"),
        ("OMP线程", "OMP_NUM_THREADS", "int"),
        ("BLAS线程min", "FD_BLAS_threads_min", "int"),
        ("BLAS线程max", "FD_BLAS_threads_max", "int"),
        ("结果文件", "result_file", "path"),
        ("控制台日志", "console_file", "path"),
    ]
    for col, (label, _, _) in enumerate(columns, 1):
        style_header(sheet.cell(1, col, label))

    out_row = 2
    for degree in DEGREES:
        for mesh in MESHES:
            for method in METHODS:
                row = records[(degree, mesh, method)]
                special: dict[str, Any] = {"p": degree, "mesh": f"{mesh}×{mesh}"}
                for col, (_, field, kind) in enumerate(columns, 1):
                    if field in special:
                        value = special[field]
                    elif kind == "int":
                        value = integer(row, field)
                    elif kind in {"sec", "sci"}:
                        value = number(row, field)
                    else:
                        value = row.get(field, "")
                    cell = sheet.cell(out_row, col, value)
                    style_body(cell)
                    if kind == "sec":
                        cell.number_format = "0.000000"
                    elif kind == "sci":
                        cell.number_format = "0.000000E+00"
                    elif kind == "path" and value:
                        cell.hyperlink = f"file://{value}"
                        cell.style = "Hyperlink"
                        cell.border = BORDER
                out_row += 1

    sheet.freeze_panes = "I2"
    sheet.auto_filter.ref = sheet.dimensions
    sheet.sheet_view.showGridLines = False
    sheet.row_dimensions[1].height = 42
    widths = [6, 10, 11, 18, 22, 29, 10, 9] + [17] * 13 + [18, 11, 13, 13, 55, 55]
    for col, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(col)].width = width


def add_case_comparison(
    workbook: Workbook,
    records: dict[tuple[int, int, str], dict[str, str]],
) -> None:
    sheet = workbook.create_sheet("逐算例横向对比")
    base_headers = ["p", "n×n", "MPI ranks"]
    metrics = [
        ("总时间(s)", "case_total_s", "0.000000"),
        ("外层总计(s)", "outer_total_s", "0.000000"),
        ("FD建立(s)", "FD_setup_s", "0.000000"),
        ("FD应用累计(s)", "FD_apply_total_s", "0.000000"),
        ("外迭代", "outer_iterations", "0"),
        ("真相对残差", "relative_true_residual", "0.000000E+00"),
        ("L2误差", "L2_error", "0.000000E+00"),
    ]
    for col, label in enumerate(base_headers, 1):
        sheet.merge_cells(start_row=1, start_column=col, end_row=2, end_column=col)
        style_header(sheet.cell(1, col, label))
    col = len(base_headers) + 1
    for method in METHODS:
        info = METHODS_INFO[method]
        fill = PatternFill("solid", fgColor=str(info["fill"]))
        start = col
        end = col + len(metrics) - 1
        sheet.merge_cells(start_row=1, start_column=start, end_row=1, end_column=end)
        style_header(sheet.cell(1, start, str(info["label"])), fill)
        for label, _, _ in metrics:
            style_header(sheet.cell(2, col, label), fill)
            col += 1

    out_row = 3
    for degree in DEGREES:
        for mesh in MESHES:
            reference = records[(degree, mesh, METHODS[0])]
            values: list[Any] = [degree, f"{mesh}×{mesh}", integer(reference, "MPI_ranks")]
            formats = ["0", "@", "0"]
            for method in METHODS:
                row = records[(degree, mesh, method)]
                for _, field, fmt in metrics:
                    value = integer(row, field) if field == "outer_iterations" else number(row, field)
                    values.append(value)
                    formats.append(fmt)
            for out_col, (value, fmt) in enumerate(zip(values, formats), 1):
                cell = sheet.cell(out_row, out_col, value)
                style_body(cell)
                cell.number_format = fmt
            out_row += 1

    sheet.freeze_panes = "D3"
    sheet.auto_filter.ref = f"A2:{get_column_letter(sheet.max_column)}{sheet.max_row}"
    sheet.sheet_view.showGridLines = False
    sheet.column_dimensions["A"].width = 7
    sheet.column_dimensions["B"].width = 11
    sheet.column_dimensions["C"].width = 11
    for col in range(4, sheet.max_column + 1):
        sheet.column_dimensions[get_column_letter(col)].width = 16
    sheet.row_dimensions[1].height = 28
    sheet.row_dimensions[2].height = 38


def add_memory_comparison(
    workbook: Workbook,
    records: dict[str, dict[str, str]],
) -> None:
    sheet = workbook.create_sheet("峰值内存_p7n1024", 3)
    headers = [
        "方法", "MPI ranks", "状态", "FD结构估算(MiB/rank)",
        "进程峰值RSS(MiB/rank max)", "各rank峰值之和(GiB,上界)",
        "外迭代", "case总时间(s)", "真相对残差",
    ]
    for col, label in enumerate(headers, 1):
        style_header(sheet.cell(1, col, label))
    for out_row, method in enumerate(METHODS, 2):
        row = records[method]
        values = [
            METHODS_INFO[method]["label"], integer(row, "MPI_ranks"), row["status"],
            number(row, "FD_estimated_memory_bytes_per_rank_max") / 2**20,
            number(row, "peak_RSS_bytes_per_rank_max") / 2**20,
            number(row, "peak_RSS_bytes_rank_sum_upper_bound") / 2**30,
            integer(row, "outer_iterations"), number(row, "case_total_s"),
            number(row, "relative_true_residual"),
        ]
        for col, value in enumerate(values, 1):
            cell = sheet.cell(out_row, col, value)
            style_body(cell)
            if col in {4, 5, 6, 8}:
                cell.number_format = "0.000"
            elif col == 9:
                cell.number_format = "0.000000E+00"
    note_row = 7
    sheet.merge_cells(start_row=note_row, start_column=1, end_row=note_row, end_column=9)
    sheet.cell(note_row, 1,
        "说明：FD结构估算只计FD持久数组；峰值RSS包含MPI、PETSc、Krylov向量、装配与FD。"
        "“各rank峰值之和”是保守上界，不表示所有rank在同一时刻同时达到峰值。")
    sheet.cell(note_row, 1).alignment = Alignment(wrap_text=True, vertical="top")
    sheet.cell(note_row, 1).fill = PALE
    sheet.cell(note_row, 1).border = BORDER
    sheet.row_dimensions[note_row].height = 42
    sheet.freeze_panes = "B2"
    sheet.auto_filter.ref = "A1:I5"
    sheet.sheet_view.showGridLines = False
    widths = [20, 11, 11, 24, 28, 29, 11, 18, 19]
    for col, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(col)].width = width
    sheet.row_dimensions[1].height = 42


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
    style_header(sheet["A1"])
    col = 2
    for mesh in MESHES:
        start, end = col, col + len(METHODS) - 1
        sheet.merge_cells(start_row=1, start_column=start, end_row=1, end_column=end)
        style_header(sheet.cell(1, start, f"{mesh}×{mesh}"))
        for method in METHODS:
            info = METHODS_INFO[method]
            fill = PatternFill("solid", fgColor=str(info["fill"]))
            style_header(sheet.cell(2, col, str(info["short"])), fill)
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
                style_body(cell)
                cell.alignment = Alignment(horizontal="center")
                cell.number_format = number_format
                col += 1

    sheet.freeze_panes = "B3"
    sheet.sheet_view.showGridLines = False
    sheet.column_dimensions["A"].width = 7
    for col in range(2, sheet.max_column + 1):
        sheet.column_dimensions[get_column_letter(col)].width = 13
    sheet.row_dimensions[1].height = 26
    sheet.row_dimensions[2].height = 32


def build_workbook(
    records: dict[tuple[int, int, str], dict[str, str]],
    memory_records: dict[str, dict[str, str]],
) -> Workbook:
    workbook = Workbook()
    add_readme(workbook)
    add_overview(workbook, records)
    add_case_comparison(workbook, records)
    add_memory_comparison(workbook, memory_records)
    pivots: list[tuple[str, str, str]] = [
        ("状态", "status", "@"),
        ("case总时间_s", "case_total_s", "0.000000"),
        ("外层总时间_s", "outer_total_s", "0.000000"),
        ("FD建立_s", "FD_setup_s", "0.000000"),
        ("FD应用累计_s", "FD_apply_total_s", "0.000000"),
        ("FD应用平均_s", "FD_apply_average_s", "0.000000E+00"),
        ("FD应用次数", "FD_apply_calls", "0"),
        ("外层setup_s", "outer_setup_s", "0.000000"),
        ("外层solve_s", "outer_solve_s", "0.000000"),
        ("外迭代数", "outer_iterations", "0"),
        ("真相对残差", "relative_true_residual", "0.000000E+00"),
        ("L2误差", "L2_error", "0.000000E+00"),
        ("PETSc收敛原因", "PETSc_convergence_reason", "0"),
        ("MPI ranks", "MPI_ranks", "0"),
    ]
    integer_fields = {"FD_apply_calls", "outer_iterations", "PETSc_convergence_reason", "MPI_ranks"}
    for title, field, fmt in pivots:
        if field == "status":
            getter = lambda row, key=field: row[key]
        elif field in integer_fields:
            getter = lambda row, key=field: integer(row, key)
        else:
            getter = lambda row, key=field: number(row, key)
        add_pivot(workbook, title, records, getter, fmt)

    status_sheet = workbook["状态"]
    data_range = f"B3:{get_column_letter(status_sheet.max_column)}{status_sheet.max_row}"
    status_sheet.conditional_formatting.add(
        data_range, CellIsRule(operator="equal", formula=['"success"'], fill=GOOD)
    )
    status_sheet.conditional_formatting.add(
        data_range, CellIsRule(operator="notEqual", formula=['"success"'], fill=BAD)
    )
    return workbook


def verify_output() -> None:
    workbook = load_workbook(OUTPUT, read_only=True, data_only=False)
    expected_sheets = {
        "说明", "综合明细", "逐算例横向对比", "峰值内存_p7n1024",
        "状态", "case总时间_s",
        "外层总时间_s", "FD建立_s", "FD应用累计_s", "FD应用平均_s",
        "FD应用次数", "外层setup_s", "外层solve_s", "外迭代数",
        "真相对残差", "L2误差", "PETSc收敛原因", "MPI ranks",
    }
    if set(workbook.sheetnames) != expected_sheets:
        raise RuntimeError(f"unexpected workbook sheets: {workbook.sheetnames}")
    if workbook["综合明细"].max_row != 181:
        raise RuntimeError("overview does not contain 180 result rows")
    if workbook["逐算例横向对比"].max_row != 47:
        raise RuntimeError("comparison sheet does not contain 45 case rows")
    workbook.close()


def main() -> None:
    records = load_and_validate()
    memory_records = load_memory_comparison()
    workbook = build_workbook(records, memory_records)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(OUTPUT)
    verify_output()
    print(f"wrote {OUTPUT}")
    print(f"validated {len(records)} successful results across {len(METHODS)} methods")
    print("included four p=7,n=1024 peak-RSS comparison runs")


if __name__ == "__main__":
    main()
