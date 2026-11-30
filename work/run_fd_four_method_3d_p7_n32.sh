#!/usr/bin/env bash
# Sequential four-method 3D FD diagnostic: p=7, 32^3. The default 37 MPI
# ranks equal the 37 unconstrained z layers, hence use the largest rank count
# that gives every slow-direction slab at least one owned layer.
set -uo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
project_dir=$(cd "$script_dir/.." && pwd)
runner="$script_dir/run_case.sh"
geometry="$script_dir/input/cube_3d.txt"
dry_run=${BATCH_DRY_RUN:-1}
resume=${RESUME:-1}

degree=7
n=32
ranks=${MPI_RANKS:-37}
run_id=${RUN_ID:-fd-four-method-3d-p7-n32-r${ranks}}
run_dir=${RUN_DIR:-$script_dir/results/fast_diagonalization_3d/$run_id}
outer_rtol=${OUTER_RTOL:-1e-8}
outer_atol=${OUTER_ATOL:-1e-12}
outer_dtol=${OUTER_DTOL:-1e4}
outer_max_it=${OUTER_MAX_IT:-10000}

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export BLIS_NUM_THREADS=${BLIS_NUM_THREADS:-1}
export MKL_DYNAMIC=${MKL_DYNAMIC:-FALSE}

case "$dry_run" in 0|1) ;; *) echo "BATCH_DRY_RUN must be 0 or 1" >&2; exit 2;; esac
case "$resume" in 0|1) ;; *) echo "RESUME must be 0 or 1" >&2; exit 2;; esac
[[ "$ranks" =~ ^[1-9][0-9]*$ ]] || { echo "MPI_RANKS must be positive" >&2; exit 2; }
[[ -x "$runner" ]] || { echo "missing $runner" >&2; exit 2; }
[[ -f "$geometry" ]] || { echo "missing $geometry" >&2; exit 2; }

case_dir="$run_dir/cases"
console_dir="$run_dir/logs"
status_dir="$run_dir/status"
mkdir -p "$case_dir" "$console_dir" "$status_dir"
summary="$run_dir/summary.tsv"
failures="$run_dir/failures.tsv"
manifest="$run_dir/manifest.tsv"

methods=(left_gmres_fd right_fgmres_fd left_gmres_k_fd right_fgmres_k_fd)
sources=(derivative_greville_mass derivative_greville_mass \
         high_order_stiffness_tensor high_order_stiffness_tensor)

driver="$project_dir/build/assembled_driver"
fingerprint=$(
  { git hash-object "$runner" "${BASH_SOURCE[0]}" "$driver" 2>/dev/null ||
      sha256sum "$runner" "${BASH_SOURCE[0]}" "$driver"; } |
    sha256sum | awk '{print substr($1,1,16)}'
)

printf 'method\tmatrix_source\tp\tnx\tny\tnz\tMPI_ranks\touter_rtol\touter_atol\tOMP_NUM_THREADS\tOPENBLAS_NUM_THREADS\tMKL_NUM_THREADS\tBLIS_NUM_THREADS\tMKL_DYNAMIC\tfingerprint\tresult_file\tconsole_file\n' > "$manifest"
printf 'method\tmatrix_source\tstatus\treturn_code\tp\tnx\tny\tnz\tMPI_ranks\tfree_dofs\tnnz_K\testimated_minimum_bytes_K\tK_assembly_s\tFD_1d_assembly_s\tFD_eigendecomposition_s\tFD_broadcast_s\tFD_plan_s\tFD_setup_s\tFD_apply_average_s\tFD_apply_total_s\tFD_apply_calls\tFD_allgather_s\tFD_gemm_s\tFD_diagonal_scale_s\tFD_output_copy_s\tFD_estimated_memory_bytes_per_rank\tpeak_RSS_bytes_per_rank_max\tpeak_RSS_bytes_rank_sum_upper_bound\touter_setup_s\touter_solve_s\touter_total_s\tcase_total_s\twall_s\touter_iterations\trelative_true_residual\tL2_error\tPETSc_convergence_reason\tFD_BLAS_threads_min\tFD_BLAS_threads_max\tresult_file\tconsole_file\treason\n' > "$summary"
printf 'method\tstatus\treturn_code\treason\tresult_file\tconsole_file\n' > "$failures"

value() { awk -F ' = ' -v key="$2" '$1 == key {print $2; exit}' "$1" 2>/dev/null; }
value_or_na() { local x; x=$(value "$1" "$2"); printf '%s' "${x:-NA}"; }
complete() {
  local file=$1 mode=$2 source=$3
  [[ -s "$file" ]] &&
    grep -qx "mpi_ranks = $ranks" "$file" &&
    grep -qx "p = $degree" "$file" &&
    grep -qx "n = ($n,$n,$n)" "$file" &&
    grep -qx "lor_pc = $mode" "$file" &&
    grep -qx "preconditioner_matrix_source = $source" "$file" &&
    grep -qx 'fd_setup_calls = 1' "$file" &&
    grep -qx 'fd_eigensolve_calls = 3' "$file" &&
    grep -Eq '^fd_apply_calls = [1-9][0-9]*$' "$file" &&
    grep -Eq '^peak_rss_bytes_per_rank_max = [0-9.eE+-]+$' "$file" &&
    grep -Eq '^ksp_reason = [1-9][0-9]*$' "$file" &&
    grep -q '^relative_true_residual = ' "$file" &&
    grep -q '^l2_error = ' "$file" &&
    ! grep -Eiq '^(relative_true_residual|l2_error) = (nan|[-+]?inf)$' "$file"
}

append_summary() {
  local mode=$1 source=$2 status=$3 rc=$4 input=$5 result_file=$6
  local console_file=$7 reason=$8 wall=$9
  [[ -s "$input" ]] || input=/dev/null
  local outer_setup outer_solve outer_total
  outer_setup=$(value_or_na "$input" "setup_time_seconds($mode)")
  outer_solve=$(value_or_na "$input" time_outer_solve_s)
  outer_total=NA
  if [[ "$outer_setup" != NA && "$outer_solve" != NA ]]; then
    outer_total=$(awk -v a="$outer_setup" -v b="$outer_solve" \
      'BEGIN {printf "%.16e",a+b}')
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$mode" "$source" "$status" "$rc" "$degree" "$n" "$n" "$n" \
    "$(value_or_na "$input" mpi_ranks)" \
    "$(value_or_na "$input" total_free_dofs)" \
    "$(value_or_na "$input" nnz_K)" \
    "$(value_or_na "$input" 'estimated_minimum_bytes(K)')" \
    "$(value_or_na "$input" time_original_matrix_assembly_s)" \
    "$(value_or_na "$input" fd_1d_assembly_seconds)" \
    "$(value_or_na "$input" fd_eigendecomposition_seconds)" \
    "$(value_or_na "$input" fd_broadcast_seconds)" \
    "$(value_or_na "$input" fd_communication_plan_seconds)" \
    "$(value_or_na "$input" fd_setup_seconds)" \
    "$(value_or_na "$input" fd_apply_average_seconds)" \
    "$(value_or_na "$input" fd_apply_total_seconds)" \
    "$(value_or_na "$input" fd_apply_calls)" \
    "$(value_or_na "$input" fd_PETSc_to_slab_seconds)" \
    "$(value_or_na "$input" fd_gemm_seconds)" \
    "$(value_or_na "$input" fd_diag_scale_seconds)" \
    "$(value_or_na "$input" fd_slab_to_PETSc_seconds)" \
    "$(value_or_na "$input" fd_memory_bytes_per_rank_max)" \
    "$(value_or_na "$input" peak_rss_bytes_per_rank_max)" \
    "$(value_or_na "$input" peak_rss_bytes_rank_sum_upper_bound)" \
    "$outer_setup" "$outer_solve" "$outer_total" \
    "$(value_or_na "$input" time_case_total_s)" "$wall" \
    "$(value_or_na "$input" outer_iterations)" \
    "$(value_or_na "$input" relative_true_residual)" \
    "$(value_or_na "$input" l2_error)" \
    "$(value_or_na "$input" ksp_reason)" \
    "$(value_or_na "$input" fd_blas_threads_per_rank_min)" \
    "$(value_or_na "$input" fd_blas_threads_per_rank_max)" \
    "$result_file" "$console_file" "$reason" >> "$summary"
}

for index in "${!methods[@]}"; do
  mode=${methods[$index]}
  source=${sources[$index]}
  result_file="$case_dir/${mode}.result.log"
  console_file="$console_dir/${mode}.console.log"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$mode" "$source" "$degree" "$n" "$n" "$n" "$ranks" \
    "$outer_rtol" "$outer_atol" "$OMP_NUM_THREADS" \
    "$OPENBLAS_NUM_THREADS" "$MKL_NUM_THREADS" "$BLIS_NUM_THREADS" \
    "$MKL_DYNAMIC" "$fingerprint" "$result_file" "$console_file" >> "$manifest"
done

if (( dry_run == 1 )); then
  echo "Dry run: p=$degree n=${n}x${n}x${n} ranks=$ranks, four sequential methods"
  echo "Manifest: $manifest"
  exit 0
fi

exec 9>"$run_dir/.batch.lock"
flock -n 9 || { echo "another 3D FD comparison is running" >&2; exit 2; }
failures_count=0
for index in "${!methods[@]}"; do
  mode=${methods[$index]}
  source=${sources[$index]}
  result_file="$case_dir/${mode}.result.log"
  console_file="$console_dir/${mode}.console.log"
  if (( resume == 1 )) && complete "$result_file" "$mode" "$source"; then
    echo "[reuse $((index+1))/4] $mode"
    append_summary "$mode" "$source" success_reused 0 "$result_file" \
      "$result_file" "$console_file" valid_existing_success NA
    continue
  fi
  result_tmp="$case_dir/.${mode}.result.tmp.$$"
  console_tmp="$console_dir/.${mode}.console.tmp.$$"
  start=$(date +%s)
  echo "[run $((index+1))/4] $mode p=$degree n=${n}^3 ranks=$ranks"
  PRECONDITIONER_MATRIX_SOURCE="$source" \
  COMPUTE_SOLUTION=true COMPUTE_UNPRECONDITIONED_SOLUTION=false \
  COMPUTE_L2_ERROR=true COMPUTE_CONDITION_NUMBER=false \
  COMPUTE_SPECTRAL_CONDITION_NUMBER=false \
  OUTER_RTOL="$outer_rtol" OUTER_ATOL="$outer_atol" \
  OUTER_DTOL="$outer_dtol" OUTER_MAX_IT="$outer_max_it" \
  "$runner" "$ranks" "$geometry" k_refine "$degree" "$n,$n,$n" \
    greville "$mode" "$result_tmp" >"$console_tmp" 2>&1
  rc=$?
  wall=$(( $(date +%s) - start ))
  status=failed
  reason="driver_returned_$rc"
  observed=/dev/null
  if (( rc == 0 )) && complete "$result_tmp" "$mode" "$source"; then
    status=success
    reason=completed_and_converged
    mv "$result_tmp" "$result_file"
    mv "$console_tmp" "$console_file"
    observed=$result_file
  else
    partial="$case_dir/${mode}.partial.$(date +%Y%m%d-%H%M%S).log"
    [[ -e "$result_tmp" ]] && mv "$result_tmp" "$partial" && observed=$partial
    mv "$console_tmp" "$console_file"
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$mode" "$status" "$rc" \
      "$reason" "$observed" "$console_file" >> "$failures"
    failures_count=$((failures_count + 1))
  fi
  append_summary "$mode" "$source" "$status" "$rc" "$observed" \
    "$result_file" "$console_file" "$reason" "$wall"
  echo "[$status] $mode wall=${wall}s"
done

echo "Summary: $summary"
echo "Failures: $failures"
(( failures_count == 0 ))
