#!/usr/bin/env bash
set -euo pipefail

# Diagnose fixed 1/2/3 residual-correction GAMG V-cycles on P_DMG.
# The rank count, outer tolerances, and GAMG controls are imported from the
# completed derivative-Greville solve manifest for p=7,n=256^2.

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
project_dir=$(cd "$script_dir/.." && pwd)
runner="$script_dir/run_case.sh"
geometry="$script_dir/input/square_2d.txt"
source_manifest=${SOURCE_MANIFEST:-$script_dir/results/derivative_greville_solve_2d/dmg-p3-p7-n8-n1024-left-right-nested-gamg/manifest.tsv}
run_dir=${RUN_DIR:-$script_dir/results/amg_cycle_diagnostics_2d/p7-n256-cycles-1-2-3}
dry_run=${BATCH_DRY_RUN:-1}
resume=${RESUME:-1}

[[ "$dry_run" == 0 || "$dry_run" == 1 ]] || { echo "BATCH_DRY_RUN must be 0 or 1" >&2; exit 2; }
[[ "$resume" == 0 || "$resume" == 1 ]] || { echo "RESUME must be 0 or 1" >&2; exit 2; }
[[ -x "$runner" ]] || { echo "missing runner: $runner" >&2; exit 2; }
[[ -s "$source_manifest" ]] || { echo "missing source manifest: $source_manifest" >&2; exit 2; }

source_row=$(awk -F '\t' '$2=="left_gmres_cg" && $3==7 && $4==256 && $5==256 {print; exit}' "$source_manifest")
[[ -n "$source_row" ]] || { echo "p=7,n=256 source row not found" >&2; exit 2; }
IFS=$'\t' read -r source_case source_method p ex ey ranks outer_rtol \
  outer_atol outer_dtol outer_max_it inner_pc source_inner_rtol \
  source_inner_atol source_inner_dtol source_inner_max_it gamg_threshold \
  gamg_smooth_steps rest <<< "$source_row"
[[ "$inner_pc" == gamg ]] || { echo "source case did not use GAMG" >&2; exit 2; }

mkdir -p "$run_dir/cases" "$run_dir/logs"
summary="$run_dir/summary.tsv"
manifest="$run_dir/manifest.tsv"
printf 'cycles\tp\tEx\tEy\tmpi_ranks\touter_rtol\touter_atol\tgamg_threshold\tgamg_smooth_steps\tresult_file\tconsole_file\n' > "$manifest"
printf 'cycles\tstatus\tmpi_ranks\tfree_dofs\tnnz_K\tnnz_P\tP_construction_s\tAMG_setup_s\touter_solve_s\ttotal_s\touter_iterations\touter_pc_applications\tV_cycles_total\tV_cycle_average_s\ttrue_relative_residual\tL2_error\tAMG_levels\tgrid_complexity\toperator_complexity\tsingle_cycle_residual_ratio\tprobe_cycle_s\tlevel_dofs_coarse_to_fine\tlevel_nnz_coarse_to_fine\tresult_file\tconsole_file\n' > "$summary"

value() {
  awk -F ' = ' -v key="$2" '$1==key {print $2; exit}' "$1"
}

complete() {
  local file=$1 cycles=$2
  [[ -s "$file" ]] &&
    grep -qx 'lor_pc = right_fgmres_amg' "$file" &&
    grep -qx 'preconditioner_matrix_source = derivative_greville_mass' "$file" &&
    grep -qx "amg_cycles_per_apply = $cycles" "$file" &&
    grep -qx 'amg_diagnostics_collected = true' "$file" &&
    grep -Eq '^ksp_reason = [1-9][0-9]*$' "$file"
}

for cycles in 1 2 3; do
  result_file="$run_dir/cases/p7_n256_cycles${cycles}.result.log"
  console_file="$run_dir/logs/p7_n256_cycles${cycles}.console.log"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$cycles" "$p" "$ex" "$ey" "$ranks" "$outer_rtol" "$outer_atol" \
    "$gamg_threshold" "$gamg_smooth_steps" "$result_file" "$console_file" >> "$manifest"
  if (( dry_run == 1 )); then
    continue
  fi
  if (( resume == 1 )) && complete "$result_file" "$cycles"; then
    echo "[resume] cycles=$cycles"
  else
    tmp_result="$run_dir/cases/.p7_n256_cycles${cycles}.tmp.$$"
    tmp_console="$run_dir/logs/.p7_n256_cycles${cycles}.tmp.$$"
    echo "[run] p=7 n=256x256 ranks=$ranks cycles=$cycles"
    PRECONDITIONER_MATRIX_SOURCE=derivative_greville_mass \
    COMPUTE_SOLUTION=true COMPUTE_UNPRECONDITIONED_SOLUTION=false \
    COMPUTE_L2_ERROR=true COMPUTE_CONDITION_NUMBER=false \
    COMPUTE_SPECTRAL_CONDITION_NUMBER=false \
    COMPUTE_TRUNCATION_CERTIFICATE=false VERIFY_TENSOR_IDENTITY=false \
    AMG_CYCLES_PER_APPLY="$cycles" AMG_DIAGNOSTICS=true \
    OUTER_RTOL="$outer_rtol" OUTER_ATOL="$outer_atol" \
    OUTER_DTOL="$outer_dtol" OUTER_MAX_IT="$outer_max_it" \
    PETSC_OPTIONS="-inner_pc_gamg_threshold $gamg_threshold -inner_mg_levels_ksp_max_it $gamg_smooth_steps -log_view -ksp_view -info :pc" \
    "$runner" "$ranks" "$geometry" k_refine "$p" "$ex,$ey" greville \
      right_fgmres_amg "$tmp_result" > "$tmp_console" 2>&1
    complete "$tmp_result" "$cycles" || {
      mv "$tmp_console" "$console_file"
      mv "$tmp_result" "$result_file.partial"
      echo "incomplete/nonconverged result for cycles=$cycles" >&2
      exit 1
    }
    mv "$tmp_result" "$result_file"
    mv "$tmp_console" "$console_file"
  fi

  levels=$(value "$result_file" amg_levels)
  dofs=""; nnz=""
  for ((level=0; level<levels; ++level)); do
    level_dofs=$(value "$result_file" "amg_level_${level}_dofs")
    level_nnz=$(value "$result_file" "amg_level_${level}_nnz")
    dofs+="${dofs:+,}$level_dofs"
    nnz+="${nnz:+,}$level_nnz"
  done
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$cycles" success "$(value "$result_file" mpi_ranks)" \
    "$(value "$result_file" total_free_dofs)" \
    "$(value "$result_file" nnz_K)" "$(value "$result_file" nnz_P)" \
    "$(value "$result_file" time_preconditioner_matrix_construction_s)" \
    "$(value "$result_file" amg_setup_time_seconds)" \
    "$(value "$result_file" time_outer_solve_s)" \
    "$(value "$result_file" time_case_total_s)" \
    "$(value "$result_file" outer_iterations)" \
    "$(value "$result_file" amg_outer_pc_applications)" \
    "$(value "$result_file" amg_vcycle_applications)" \
    "$(value "$result_file" amg_cycle_time_average_seconds)" \
    "$(value "$result_file" relative_true_residual)" \
    "$(value "$result_file" l2_error)" "$levels" \
    "$(value "$result_file" amg_grid_complexity)" \
    "$(value "$result_file" amg_operator_complexity)" \
    "$(value "$result_file" amg_single_cycle_residual_ratio)" \
    "$(value "$result_file" amg_diagnostic_probe_cycle_time_seconds)" \
    "$dofs" "$nnz" "$result_file" "$console_file" >> "$summary"
done

if (( dry_run == 1 )); then
  echo "Dry run: $manifest"
else
  echo "Completed: $summary"
fi
