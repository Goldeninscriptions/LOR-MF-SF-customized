#!/usr/bin/env bash
set -euo pipefail

# Fixed one-dimensional uniform periodic scan: n=128, p=3,...,40.
# Only the generalized problem M v = lambda P_M v is computed.

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
single_case="$script_dir/run_periodic_mass_condition_1d.sh"
result_root=${RESULT_DIR:-$script_dir/results/periodic_mass_condition_uniform_p3_p40_n128_batch_1d}
console_root=${CONSOLE_DIR:-$script_dir/logs/periodic_mass_condition_uniform_p3_p40_n128_batch_1d}
summary_file=${SUMMARY_FILE:-$result_root/summary.tsv}
resume=${RESUME:-1}
dry_run=${BATCH_DRY_RUN:-1}
continue_on_error=${CONTINUE_ON_ERROR:-1}
eps_type=${EPS_TYPE:-lapack}
grid_size=128

for flag in "$resume" "$dry_run" "$continue_on_error"; do
  [[ "$flag" == 0 || "$flag" == 1 ]] || {
    echo "RESUME, BATCH_DRY_RUN, and CONTINUE_ON_ERROR must be 0 or 1" >&2
    exit 2
  }
done
case "$eps_type" in
  lapack|krylovschur) ;;
  *) echo "EPS_TYPE must be lapack or krylovschur" >&2; exit 2 ;;
esac
[[ -x "$single_case" ]] || { echo "Missing runner: $single_case" >&2; exit 3; }
command -v flock >/dev/null || { echo "flock is required" >&2; exit 3; }
lock_file=${BATCH_LOCK_FILE:-$script_dir/.periodic_mass_condition_batch_1d.lock}
exec 9>"$lock_file"
flock -n 9 || { echo "Another periodic 1D mass batch is running" >&2; exit 4; }

degrees=()
for ((p=3; p<=40; ++p)); do
  degrees+=("$p")
done
degrees_text=${degrees[*]}

mkdir -p "$result_root" "$console_root"
manifest="$result_root/manifest.tsv"
printf 'key\tvalue\n' > "$manifest"
printf 'experiment\tperiodic_mass_condition_uniform_p3_p40_n128_1d\n' >> "$manifest"
printf 'dimension\t1\n' >> "$manifest"
printf 'knot_profile\tuniform\n' >> "$manifest"
printf 'boundary_rule\tperiodic_identification_no_endpoint_removal\n' >> "$manifest"
printf 'degrees\t%s\n' "$degrees_text" >> "$manifest"
printf 'sizes\t%s\n' "$grid_size" >> "$manifest"
printf 'targets\tpminv_m\n' >> "$manifest"
printf 'total_combinations\t38\n' >> "$manifest"
printf 'executable_combinations\t38\n' >> "$manifest"
printf 'mpi_ranks\t1\n' >> "$manifest"
printf 'eps_type\t%s\n' "$eps_type" >> "$manifest"
printf 'eps_tol\t%s\n' "${EPS_TOL:-1.0e-10}" >> "$manifest"
printf 'eps_ncv\t%s\n' "${EPS_NCV:-40}" >> "$manifest"
printf 'eps_max_it\t%s\n' "${EPS_MAX_IT:-10000}" >> "$manifest"
printf 'eigmin_stability_stop\tfalse\n' >> "$manifest"

printf 'p\tn\th_parametric\th\ttarget\tspectral_problem\tspectral_backend\teps_type\teps_min_transform\teps_max_transform\tmpi_ranks\tdofs\tstatus\texit_code\tnnz_M\tnnz_Mg\tnnz_T\tnnz_Pm\tlambda_min\tlambda_max\tcondition_number\teps_iterations_min\teps_iterations_max\teps_reason_min\teps_reason_max\teps_relative_error_min\teps_relative_error_max\teps_min_criterion\ttime_construction_s\ttime_eps_min_s\ttime_eps_max_s\ttime_eps_total_s\treason\tresult_file\tconsole_file\tknot_profile\n' > "$summary_file"

value_of() {
  local key=$1 file=$2
  awk -F ' = ' -v key="$key" '$1==key {print $2; exit}' "$file"
}
is_complete() {
  local file=$1 expected_p=$2 expected_n=$3 expected_eps=$4
  [[ -f "$file" ]] &&
    grep -qx 'dimension = 1' "$file" &&
    grep -qx 'operator_type = periodic_scalar_mass' "$file" &&
    grep -qx 'knot_profile = uniform' "$file" &&
    grep -qx 'boundary_rule = periodic_identification_no_endpoint_removal' "$file" &&
    grep -qx 'spectral_target = preconditioned' "$file" &&
    grep -qx 'spectral_problem = generalized_hermitian_definite' "$file" &&
    grep -qx 'spectral_backend = slepc_eps_full_1d' "$file" &&
    grep -qx "eps_type = $expected_eps" "$file" &&
    grep -qx "p = $expected_p" "$file" &&
    grep -qx "n = $expected_n" "$file" &&
    grep -qx 'eigensolver_status = converged' "$file"
}
append_success() {
  local p=$1 file=$2 console=$3
  local fields=(
    "$p" "$grid_size" "$(value_of h_parametric "$file")"
    "$(value_of h "$file")" pminv_m
    "$(value_of spectral_problem "$file")"
    "$(value_of spectral_backend "$file")" "$(value_of eps_type "$file")"
    "$(value_of eps_min_spectral_transform "$file")"
    "$(value_of eps_max_spectral_transform "$file")"
    "$(value_of mpi_ranks "$file")" "$(value_of dofs "$file")"
    success 0 "$(value_of nnz_M "$file")" "$(value_of nnz_Mg "$file")"
    "$(value_of nnz_T "$file")" "$(value_of nnz_Pm "$file")"
    "$(value_of lambda_min "$file")" "$(value_of lambda_max "$file")"
    "$(value_of condition_number "$file")"
    "$(value_of eps_iterations_min "$file")"
    "$(value_of eps_iterations_max "$file")"
    "$(value_of eps_reason_min "$file")" "$(value_of eps_reason_max "$file")"
    "$(value_of eps_relative_error_min "$file")"
    "$(value_of eps_relative_error_max "$file")"
    "$(value_of eps_min_convergence_criterion "$file")"
    "$(value_of time_construction_s "$file")"
    "$(value_of time_eps_lambda_min_s "$file")"
    "$(value_of time_eps_lambda_max_s "$file")"
    "$(value_of time_eps_s "$file")" "" "$file" "$console" uniform
  )
  (IFS=$'\t'; printf '%s\n' "${fields[*]}") >> "$summary_file"
}
append_status() {
  local p=$1 status=$2 code=$3 reason=$4 file=$5 console=$6
  local fields=(
    "$p" "$grid_size" "" "" pminv_m
    generalized_hermitian_definite slepc_eps_full_1d "$eps_type"
    shift_exact_metric_lu shift_exact_metric_lu 1 "$grid_size"
    "$status" "$code" "" "" "" "" "" "" "" "" "" "" "" ""
    "" "" "" "" "" "" "$reason" "$file" "$console" uniform
  )
  (IFS=$'\t'; printf '%s\n' "${fields[*]}") >> "$summary_file"
}

echo "[uniform-1d-p3-p40] results: $result_root"
echo "[uniform-1d-p3-p40] p={3,...,40} n=$grid_size target=pminv_m eps_type=$eps_type"
echo "[uniform-1d-p3-p40] combinations=38 ranks=1 dry_run=$dry_run"

completed=0
failed=0
index=0
for p in "${degrees[@]}"; do
  index=$((index + 1))
  case_dir="$result_root/p${p}/n${grid_size}"
  log_dir="$console_root/p${p}/n${grid_size}"
  result_file="$case_dir/pminv_m.log"
  console_file="$log_dir/pminv_m.console.log"
  mkdir -p "$case_dir" "$log_dir"
  if [[ "$resume" == 1 ]] && is_complete "$result_file" "$p" "$grid_size" "$eps_type"; then
    echo "[$index/38 skip] p=$p n=$grid_size target=pminv_m"
    append_success "$p" "$result_file" "$console_file"
    completed=$((completed + 1))
    continue
  fi
  if [[ "$dry_run" == 1 ]]; then
    echo "[$index/38 dry-run] EPS_TYPE=$eps_type $single_case $p $grid_size $result_file"
    append_status "$p" not_run "" dry_run "$result_file" "$console_file"
    continue
  fi
  echo "[$index/38 run] p=$p n=$grid_size target=pminv_m"
  set +e
  EPS_TYPE="$eps_type" "$single_case" "$p" "$grid_size" "$result_file" \
    > >(tee "$console_file") 2>&1
  code=$?
  set -e
  if (( code == 0 )) && is_complete "$result_file" "$p" "$grid_size" "$eps_type"; then
    append_success "$p" "$result_file" "$console_file"
    completed=$((completed + 1))
  else
    (( code != 0 )) || code=1
    append_status "$p" failure "$code" run_failed "$result_file" "$console_file"
    failed=$((failed + 1))
    echo "[failed] p=$p n=$grid_size target=pminv_m exit=$code" >&2
    (( continue_on_error == 1 )) || exit "$code"
  fi
done

echo "[done] success=$completed failed=$failed summary=$summary_file"
(( failed == 0 ))
