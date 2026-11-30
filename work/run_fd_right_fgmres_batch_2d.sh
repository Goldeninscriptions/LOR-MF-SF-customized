#!/usr/bin/env bash
# Sequential 2D GMRES + distributed Fast Diagonalization sweep.  The public
# right/left entry points select the stable solver mode through FD_LOR_PC.
# The default plan contains all 45 (p,n) pairs and defaults to a dry run.
set -uo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
project_dir=$(cd "$script_dir/.." && pwd)
runner="$script_dir/run_case.sh"
geometry="$script_dir/input/square_2d.txt"
lor_pc=${FD_LOR_PC:-right_fgmres_fd}
case "$lor_pc" in
  right_fgmres_fd)
    preconditioner_side=right
    matrix_source=derivative_greville_mass
    default_run_id=fd-right-fgmres-p3-p7-n4-n1024
    default_lock=.fd_right_fgmres_batch.lock
    ;;
  left_gmres_fd)
    preconditioner_side=left
    matrix_source=derivative_greville_mass
    default_run_id=fd-left-gmres-p3-p7-n4-n1024
    default_lock=.fd_left_gmres_batch.lock
    ;;
  left_gmres_k_fd)
    preconditioner_side=left
    matrix_source=high_order_stiffness_tensor
    default_run_id=fd-left-gmres-high-order-k-p3-p7-n4-n1024
    default_lock=.fd_left_gmres_high_order_k_batch.lock
    ;;
  right_fgmres_k_fd)
    preconditioner_side=right
    matrix_source=high_order_stiffness_tensor
    default_run_id=fd-right-fgmres-high-order-k-p3-p7-n4-n1024
    default_lock=.fd_right_fgmres_high_order_k_batch.lock
    ;;
  *)
    echo "error: FD_LOR_PC must be right_fgmres_fd, left_gmres_fd, left_gmres_k_fd, or right_fgmres_k_fd" >&2
    exit 2
    ;;
esac

all_degrees=(3 4 5 6 7)
all_sizes=(4 8 16 32 64 128 256 512 1024)
selected_degrees=("${all_degrees[@]}")
selected_sizes=("${all_sizes[@]}")

dry_run=${BATCH_DRY_RUN:-1}
resume=${RESUME:-1}
run_id=${RUN_ID:-$default_run_id}
run_root=${RUN_DIR:-$script_dir/results/fast_diagonalization_2d/$run_id}
timeout_sec=${TIMEOUT_SEC:-0}
outer_rtol=${OUTER_RTOL:-1e-8}
outer_atol=${OUTER_ATOL:-1e-12}
outer_dtol=${OUTER_DTOL:-1e4}
outer_max_it=${OUTER_MAX_IT:-10000}
allow_oversubscribe=${ALLOW_OVERSUBSCRIBE:-0}

usage() {
  cat <<EOF
Usage: ${FD_PUBLIC_SCRIPT:-./work/run_fd_right_fgmres_batch_2d.sh} [options]

Options:
  --p LIST          Degrees to run, e.g. "3 5 7" or "3,5,7".
  --n LIST          Sizes to run, e.g. "128 256" or "128,256".
  --run-id ID       Result-set name below work/results/fast_diagonalization_2d.
  --run-dir DIR     Explicit output directory.
  --execute         Run selected cases (default is dry-run planning only).
  --dry-run         Write manifest/summary without launching MPI.
  --resume          Reuse valid successful results (default).
  --no-resume       Rerun selected cases even if a valid result exists.
  -h, --help        Show this help.

Environment overrides: BATCH_DRY_RUN, RESUME, RUN_ID, RUN_DIR, OUTER_RTOL,
OUTER_ATOL, OUTER_DTOL, OUTER_MAX_IT, TIMEOUT_SEC, MPIEXEC, and
ALLOW_OVERSUBSCRIBE. MPIEXEC follows work/run_case.sh and defaults to mpirun.
EOF
}

die() { echo "error: $*" >&2; exit 2; }
normalize_list() {
  local raw=${1//,/ }
  # shellcheck disable=SC2206 # intentional whitespace-separated CLI list
  NORMALIZED_LIST=( $raw )
}

while (( $# > 0 )); do
  case "$1" in
    --p)
      (( $# >= 2 )) || die "--p requires a list"
      normalize_list "$2"; selected_degrees=("${NORMALIZED_LIST[@]}"); shift 2 ;;
    --n)
      (( $# >= 2 )) || die "--n requires a list"
      normalize_list "$2"; selected_sizes=("${NORMALIZED_LIST[@]}"); shift 2 ;;
    --run-id)
      (( $# >= 2 )) || die "--run-id requires a value"
      run_id=$2; run_root="$script_dir/results/fast_diagonalization_2d/$run_id"; shift 2 ;;
    --run-dir)
      (( $# >= 2 )) || die "--run-dir requires a path"
      run_root=$2; shift 2 ;;
    --execute) dry_run=0; shift ;;
    --dry-run) dry_run=1; shift ;;
    --resume) resume=1; shift ;;
    --no-resume) resume=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option '$1'" ;;
  esac
done

[[ "$dry_run" == 0 || "$dry_run" == 1 ]] || die "BATCH_DRY_RUN must be 0 or 1"
[[ "$resume" == 0 || "$resume" == 1 ]] || die "RESUME must be 0 or 1"
[[ "$allow_oversubscribe" == 0 || "$allow_oversubscribe" == 1 ]] ||
  die "ALLOW_OVERSUBSCRIBE must be 0 or 1"
[[ "$timeout_sec" =~ ^[0-9]+$ ]] || die "TIMEOUT_SEC must be a nonnegative integer"
[[ "$outer_max_it" =~ ^[1-9][0-9]*$ ]] || die "OUTER_MAX_IT must be positive"
[[ ${#selected_degrees[@]} -gt 0 ]] || die "degree selection is empty"
[[ ${#selected_sizes[@]} -gt 0 ]] || die "size selection is empty"
[[ -x "$runner" ]] || die "missing executable helper: $runner"
[[ -f "$geometry" ]] || die "missing geometry: $geometry"
if (( timeout_sec > 0 )); then
  command -v timeout >/dev/null 2>&1 || die "TIMEOUT_SEC requires timeout"
fi

contains() {
  local wanted=$1; shift
  local item
  for item in "$@"; do [[ "$item" == "$wanted" ]] && return 0; done
  return 1
}
for p in "${selected_degrees[@]}"; do
  contains "$p" "${all_degrees[@]}" || die "unsupported p=$p (use 3,4,5,6,7)"
done
for n in "${selected_sizes[@]}"; do
  contains "$n" "${all_sizes[@]}" || die "unsupported n=$n (use 4,8,...,1024)"
done

ranks_for_size() {
  case "$1" in
    4|8|16|32|64) printf '1' ;;
    128) printf '2' ;;
    256) printf '7' ;;
    512) printf '27' ;;
    1024) printf '56' ;;
    *) return 1 ;;
  esac
}

# Default every threaded numerical backend to one thread per MPI rank. The
# effective values (including explicit user overrides) are recorded below.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export BLIS_NUM_THREADS=${BLIS_NUM_THREADS:-1}
export MKL_DYNAMIC=${MKL_DYNAMIC:-FALSE}

mpi_launcher=${MPIEXEC:-mpirun}
command -v "$mpi_launcher" >/dev/null 2>&1 || die "MPI launcher not found: $mpi_launcher"
available_cpus=unknown
if command -v nproc >/dev/null 2>&1; then
    available_cpus=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
fi
cpu_affinity=unknown
if command -v taskset >/dev/null 2>&1; then
  cpu_affinity=$(taskset -pc $$ 2>/dev/null | sed 's/^[^:]*: *//' || true)
  cpu_affinity=${cpu_affinity:-unknown}
fi
max_selected_ranks=0
for n in "${selected_sizes[@]}"; do
  ranks=$(ranks_for_size "$n")
  (( ranks > max_selected_ranks )) && max_selected_ranks=$ranks
done
if (( dry_run == 0 )) && [[ "$available_cpus" =~ ^[1-9][0-9]*$ ]] &&
   (( max_selected_ranks > available_cpus )) && (( allow_oversubscribe == 0 )); then
  die "selected cases need up to $max_selected_ranks ranks but the CPU set exposes $available_cpus CPUs; request a larger allocation or set ALLOW_OVERSUBSCRIBE=1"
fi

case_dir="$run_root/cases"
console_dir="$run_root/logs"
status_dir="$run_root/status"
manifest="$run_root/manifest.tsv"
summary="$run_root/summary.tsv"
failures="$run_root/failures.tsv"
mkdir -p "$case_dir" "$console_dir" "$status_dir"

hash_text() { printf '%s' "$1" | sha256sum | awk '{print substr($1,1,16)}'; }
driver="$project_dir/build/assembled_driver"
[[ -x "$driver" ]] || die "missing executable: $driver"
solver_fingerprint=$(
  { git hash-object "$runner" "${BASH_SOURCE[0]}" "$driver" 2>/dev/null ||
      sha256sum "$runner" "${BASH_SOURCE[0]}" "$driver"; } |
    sha256sum | awk '{print substr($1,1,16)}'
)
config="geometry=$geometry;mode=$lor_pc;side=$preconditioner_side;source=$matrix_source;outer=$outer_rtol,$outer_atol,$outer_dtol,$outer_max_it;threads=$OMP_NUM_THREADS,$OPENBLAS_NUM_THREADS,$MKL_NUM_THREADS,$BLIS_NUM_THREADS,$MKL_DYNAMIC;mpi=$mpi_launcher;solver=$solver_fingerprint"
config_hash=$(hash_text "$config")

manifest_header='case_id\tselected\tp\tn\tEx\tEy\trequested_mpi_ranks\trefinement\tgeometry\tlor_pc\tmatrix_source\touter_rtol\touter_atol\touter_dtol\touter_max_it\tOMP_NUM_THREADS\tOPENBLAS_NUM_THREADS\tMKL_NUM_THREADS\tBLIS_NUM_THREADS\tMKL_DYNAMIC\tMPIEXEC\tCPU_affinity\tavailable_CPUs\tconfig_hash\tresult_file\tconsole_file\tcommand'
summary_header='case_id\tp\tn\tEx\tEy\trequested_mpi_ranks\tMPI_ranks\tstatus\treturn_code\tOMP_NUM_THREADS\tOPENBLAS_NUM_THREADS\tMKL_NUM_THREADS\tBLIS_NUM_THREADS\tMKL_DYNAMIC\tFD_BLAS_threads_min\tFD_BLAS_threads_max\tMPIEXEC\tCPU_affinity\tFD_setup_s\tFD_apply_average_s\tFD_apply_total_s\tFD_apply_calls\tFD_estimated_memory_bytes_per_rank_max\tpeak_RSS_bytes_per_rank_max\tpeak_RSS_bytes_rank_sum_upper_bound\touter_setup_s\touter_solve_s\touter_total_s\tcase_total_s\touter_iterations\trelative_true_residual\tL2_error\tPETSc_convergence_reason\twall_s\tconfig_hash\tresult_file\tconsole_file\treason'
printf '%b\n' "$manifest_header" > "$manifest"
printf '%b\n' "$summary_header" > "$summary"
printf 'case_id\tp\tn\trequested_mpi_ranks\tstatus\treturn_code\treason\tresult_file\tconsole_file\n' > "$failures"

result_value() { awk -F ' = ' -v key="$2" '$1 == key {print $2; exit}' "$1" 2>/dev/null; }
value_or_na() {
  local value
  value=$(result_value "$1" "$2")
  printf '%s' "${value:-NA}"
}
is_complete() {
  local file=$1 expected_ranks=$2
  [[ -s "$file" ]] &&
    grep -qx "lor_pc = $lor_pc" "$file" &&
    grep -qx "preconditioner_matrix_source = $matrix_source" "$file" &&
    grep -qx 'compute_solution = true' "$file" &&
    grep -qx 'compute_unpreconditioned_solution = false' "$file" &&
    grep -qx 'compute_condition_number = false' "$file" &&
    grep -qx 'compute_spectral_condition_number = false' "$file" &&
    grep -qx "mpi_ranks = $expected_ranks" "$file" &&
    grep -qx 'fd_setup_calls = 1' "$file" &&
    grep -Eq '^fd_apply_calls = [1-9][0-9]*$' "$file" &&
    grep -Eq '^peak_rss_bytes_per_rank_max = [0-9.eE+-]+$' "$file" &&
    grep -Eq '^peak_rss_bytes_rank_sum_upper_bound = [0-9.eE+-]+$' "$file" &&
    grep -Eq '^ksp_reason = [1-9][0-9]*$' "$file" &&
    grep -q '^relative_true_residual = ' "$file" &&
    grep -q '^l2_error = ' "$file" &&
    ! grep -Eiq '^(relative_true_residual|l2_error) = (nan|[-+]?inf)$' "$file"
}

append_summary() {
  local case_id=$1 p=$2 n=$3 requested_ranks=$4 status=$5 return_code=$6
  local input=$7 result_file=$8 console_file=$9 reason=${10} wall_s=${11}
  [[ -s "$input" ]] || input=/dev/null
  local actual_ranks fd_threads_min fd_threads_max fd_setup fd_apply_avg
  local fd_apply_total fd_apply_calls outer_setup outer_solve outer_total
  local fd_memory peak_rss_rank peak_rss_sum
  local case_total iterations residual l2 ksp_reason
  actual_ranks=$(value_or_na "$input" mpi_ranks)
  fd_threads_min=$(value_or_na "$input" fd_blas_threads_per_rank_min)
  fd_threads_max=$(value_or_na "$input" fd_blas_threads_per_rank_max)
  fd_setup=$(value_or_na "$input" fd_setup_seconds)
  fd_apply_avg=$(value_or_na "$input" fd_apply_average_seconds)
  fd_apply_total=$(value_or_na "$input" fd_apply_total_seconds)
  fd_apply_calls=$(value_or_na "$input" fd_apply_calls)
  fd_memory=$(value_or_na "$input" fd_memory_bytes_per_rank_max)
  peak_rss_rank=$(value_or_na "$input" peak_rss_bytes_per_rank_max)
  peak_rss_sum=$(value_or_na "$input" peak_rss_bytes_rank_sum_upper_bound)
  outer_setup=$(value_or_na "$input" "setup_time_seconds($lor_pc)")
  outer_solve=$(value_or_na "$input" time_outer_solve_s)
  case_total=$(value_or_na "$input" time_case_total_s)
  iterations=$(value_or_na "$input" outer_iterations)
  residual=$(value_or_na "$input" relative_true_residual)
  l2=$(value_or_na "$input" l2_error)
  ksp_reason=$(value_or_na "$input" ksp_reason)
  outer_total=NA
  if [[ "$outer_setup" != NA && "$outer_solve" != NA ]]; then
    outer_total=$(awk -v a="$outer_setup" -v b="$outer_solve" \
      'BEGIN {printf "%.16e",a+b}')
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$case_id" "$p" "$n" "$n" "$n" "$requested_ranks" "$actual_ranks" \
    "$status" "$return_code" "$OMP_NUM_THREADS" "$OPENBLAS_NUM_THREADS" \
    "$MKL_NUM_THREADS" "$BLIS_NUM_THREADS" "$MKL_DYNAMIC" "$fd_threads_min" \
    "$fd_threads_max" "$mpi_launcher" "$cpu_affinity" "$fd_setup" \
    "$fd_apply_avg" "$fd_apply_total" "$fd_apply_calls" "$fd_memory" \
    "$peak_rss_rank" "$peak_rss_sum" "$outer_setup" "$outer_solve" \
    "$outer_total" "$case_total" "$iterations" "$residual" "$l2" \
    "$ksp_reason" "$wall_s" "$config_hash" "$result_file" "$console_file" \
    "$reason" >> "$summary"
}

# Write the deterministic 45-row manifest before any solve starts.
for p in "${all_degrees[@]}"; do
  for n in "${all_sizes[@]}"; do
    ranks=$(ranks_for_size "$n")
    selected=no
    if contains "$p" "${selected_degrees[@]}" && contains "$n" "${selected_sizes[@]}"; then selected=yes; fi
    case_id="fd_p${p}_n${n}_r${ranks}_${config_hash}"
    result_file="$case_dir/$case_id.result.log"
    console_file="$console_dir/$case_id.console.log"
    command_text="PRECONDITIONER_MATRIX_SOURCE=$matrix_source COMPUTE_UNPRECONDITIONED_SOLUTION=false COMPUTE_CONDITION_NUMBER=false COMPUTE_SPECTRAL_CONDITION_NUMBER=false OUTER_RTOL=$outer_rtol OUTER_ATOL=$outer_atol ./work/run_case.sh $ranks work/input/square_2d.txt k_refine $p $n,$n greville $lor_pc $result_file"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
      "$case_id" "$selected" "$p" "$n" "$n" "$n" "$ranks" k_refine \
      "$geometry" "$lor_pc" "$matrix_source" "$outer_rtol" \
      "$outer_atol" "$outer_dtol" "$outer_max_it" "$OMP_NUM_THREADS" \
      "$OPENBLAS_NUM_THREADS" "$MKL_NUM_THREADS" "$BLIS_NUM_THREADS" \
      "$MKL_DYNAMIC" "$mpi_launcher" "$cpu_affinity" "$available_cpus" \
      "$config_hash" "$result_file" "$console_file" "$command_text" >> "$manifest"
  done
done

echo "FD batch plan: mode=$lor_pc side=$preconditioner_side; 45 total combinations; selected p=(${selected_degrees[*]}) n=(${selected_sizes[*]})"
echo "MPI launcher=$mpi_launcher, CPU affinity=$cpu_affinity, available CPUs=$available_cpus"
echo "Threads: OMP=$OMP_NUM_THREADS OPENBLAS=$OPENBLAS_NUM_THREADS MKL=$MKL_NUM_THREADS BLIS=$BLIS_NUM_THREADS MKL_DYNAMIC=$MKL_DYNAMIC"
echo "Manifest: $manifest"

if (( dry_run == 0 )); then
  lock_file=${BATCH_LOCK_FILE:-$script_dir/$default_lock}
  exec 9>"$lock_file"
  flock -n 9 || die "another $lor_pc batch is running"
fi

selected_total=$(( ${#selected_degrees[@]} * ${#selected_sizes[@]} ))
selected_index=0
fail_count=0
success_count=0
reuse_count=0

for p in "${all_degrees[@]}"; do
  for n in "${all_sizes[@]}"; do
    ranks=$(ranks_for_size "$n")
    case_id="fd_p${p}_n${n}_r${ranks}_${config_hash}"
    result_file="$case_dir/$case_id.result.log"
    console_file="$console_dir/$case_id.console.log"
    marker="$status_dir/$case_id.success"
    selected=0
    if contains "$p" "${selected_degrees[@]}" && contains "$n" "${selected_sizes[@]}"; then selected=1; fi

    # Valid prior successes remain visible even in a filtered summary.
    if (( resume == 1 )) && is_complete "$result_file" "$ranks" &&
       { [[ ! -f "$marker" ]] || [[ "$(<"$marker")" == "$config_hash" ]]; }; then
      printf '%s' "$config_hash" > "$marker"
      append_summary "$case_id" "$p" "$n" "$ranks" success_reused 0 \
        "$result_file" "$result_file" "$console_file" valid_existing_success NA
      reuse_count=$((reuse_count + 1))
      (( selected == 1 )) && selected_index=$((selected_index + 1))
      echo "[reuse $selected_index/$selected_total] p=$p n=${n}x${n} ranks=$ranks"
      continue
    fi
    if (( selected == 0 )); then
      append_summary "$case_id" "$p" "$n" "$ranks" not_selected NA \
        /dev/null "$result_file" "$console_file" filtered_out NA
      continue
    fi
    selected_index=$((selected_index + 1))
    if (( dry_run == 1 )); then
      append_summary "$case_id" "$p" "$n" "$ranks" planned NA \
        /dev/null "$result_file" "$console_file" dry_run_not_executed NA
      continue
    fi

    result_tmp="$case_dir/.$case_id.result.tmp.$$"
    console_tmp="$console_dir/.$case_id.console.tmp.$$"
    start_epoch=$(date +%s)
    env_args=(
      PRECONDITIONER_MATRIX_SOURCE="$matrix_source"
      COMPUTE_SOLUTION=true COMPUTE_UNPRECONDITIONED_SOLUTION=false
      COMPUTE_L2_ERROR=true COMPUTE_CONDITION_NUMBER=false
      COMPUTE_SPECTRAL_CONDITION_NUMBER=false
      COMPUTE_TRUNCATION_CERTIFICATE=false VERIFY_TENSOR_IDENTITY=false
      OUTER_RTOL="$outer_rtol" OUTER_ATOL="$outer_atol"
      OUTER_DTOL="$outer_dtol" OUTER_MAX_IT="$outer_max_it"
    )
    command=(env "${env_args[@]}" "$runner" "$ranks" "$geometry" \
      k_refine "$p" "$n,$n" greville "$lor_pc" "$result_tmp")
    printf '[command]' > "$console_tmp"
    printf ' %q' "${command[@]}" >> "$console_tmp"
    printf '\n[environment] OMP_NUM_THREADS=%q OPENBLAS_NUM_THREADS=%q MKL_NUM_THREADS=%q BLIS_NUM_THREADS=%q MKL_DYNAMIC=%q MPIEXEC=%q CPU_affinity=%q\n' \
      "$OMP_NUM_THREADS" "$OPENBLAS_NUM_THREADS" "$MKL_NUM_THREADS" \
      "$BLIS_NUM_THREADS" "$MKL_DYNAMIC" "$mpi_launcher" "$cpu_affinity" >> "$console_tmp"
    echo "[run $selected_index/$selected_total] p=$p n=${n}x${n} ranks=$ranks"
    if (( timeout_sec > 0 )); then
      timeout "$timeout_sec" "${command[@]}" >> "$console_tmp" 2>&1
    else
      "${command[@]}" >> "$console_tmp" 2>&1
    fi
    return_code=$?
    end_epoch=$(date +%s)
    wall_s=$((end_epoch - start_epoch))

    status=failed
    reason="driver_returned_$return_code"
    observed_file=$result_tmp
    if (( return_code == 124 )); then
      status=timeout; reason=timeout
    elif (( return_code == 0 )) && is_complete "$result_tmp" "$ranks"; then
      status=success; reason=completed_and_converged
    elif (( return_code == 0 )); then
      reason=incomplete_or_nonconverged_result
    fi
    mv "$console_tmp" "$console_file"
    if [[ "$status" == success ]]; then
      mv "$result_tmp" "$result_file"
      observed_file=$result_file
      printf '%s' "$config_hash" > "$marker"
      success_count=$((success_count + 1))
    else
      rm -f "$marker"
      if [[ -e "$result_tmp" ]]; then
        partial="$case_dir/$case_id.partial.$(date +%Y%m%d-%H%M%S).log"
        mv "$result_tmp" "$partial"
        observed_file=$partial
      else
        observed_file=/dev/null
      fi
      printf '%s\n' "$return_code" > "$status_dir/$case_id.exit_code"
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$case_id" "$p" "$n" "$ranks" "$status" "$return_code" \
        "$reason" "$observed_file" "$console_file" >> "$failures"
      fail_count=$((fail_count + 1))
    fi
    append_summary "$case_id" "$p" "$n" "$ranks" "$status" "$return_code" \
      "$observed_file" "$result_file" "$console_file" "$reason" "$wall_s"
    echo "[$status] p=$p n=${n}x${n} ranks=$ranks wall=${wall_s}s; log=$console_file"
  done
done

if (( dry_run == 1 )); then
  echo "Dry run complete; no MPI cases were launched."
else
  echo "Batch complete: new_success=$success_count reused=$reuse_count failures=$fail_count"
fi
echo "Summary (always 45 rows): $summary"
echo "Failures: $failures"
(( fail_count == 0 ))
