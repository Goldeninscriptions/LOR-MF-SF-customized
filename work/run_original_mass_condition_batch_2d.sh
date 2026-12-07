#!/usr/bin/env bash
set -euo pipefail

# Strictly sequential 45-case x 3-target sweep for the original scalar mass.
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
single_case="$script_dir/run_original_mass_condition_2d.sh"
result_root=${RESULT_DIR:-$script_dir/results/eps_original_mass_condition_batch_2d}
console_root=${CONSOLE_DIR:-$script_dir/logs/eps_original_mass_condition_batch_2d}
summary_file=${SUMMARY_FILE:-$result_root/summary.tsv}
resume=${RESUME:-1}
dry_run=${BATCH_DRY_RUN:-1}
continue_on_error=${CONTINUE_ON_ERROR:-1}
degrees_text=${P_LIST:-"3 4 5 6 7"}
sizes_text=${N_LIST:-"4 8 16 32 64 128 256 512 1024"}
targets=(m pm pminv_m)

for flag in "$resume" "$dry_run" "$continue_on_error"; do
  [[ "$flag" == 0 || "$flag" == 1 ]] || {
    echo "RESUME, BATCH_DRY_RUN, and CONTINUE_ON_ERROR must be 0 or 1" >&2
    exit 2
  }
done
read -r -a degrees <<< "$degrees_text"
read -r -a sizes <<< "$sizes_text"
for p in "${degrees[@]}"; do
  case "$p" in 3|4|5|6|7) ;; *) echo "Invalid P_LIST entry: $p" >&2; exit 2;; esac
done
for n in "${sizes[@]}"; do
  case "$n" in 4|8|16|32|64|128|256|512|1024) ;; *)
    echo "Invalid N_LIST entry: $n" >&2; exit 2;; esac
done
[[ -x "$single_case" ]] || { echo "Missing runner: $single_case" >&2; exit 3; }
command -v flock >/dev/null || { echo "flock is required" >&2; exit 3; }
lock_file=${BATCH_LOCK_FILE:-$script_dir/.original_mass_condition_batch.lock}
exec 9>"$lock_file"
flock -n 9 || { echo "Another original-mass batch is running" >&2; exit 4; }

mkdir -p "$result_root" "$console_root"
printf 'p\tn\ttarget\tspectral_problem\tmpi_ranks\tdofs_x\tdofs_y\ttotal_dofs\tstatus\texit_code\tnnz_M\tnnz_Mg\tnnz_T\tnnz_Pm\tlambda_min\tlambda_max\tcondition_number\teps_iterations_min\teps_iterations_max\teps_reason_min\teps_reason_max\teps_relative_error_min\teps_relative_error_max\teps_min_criterion\ttime_construction_s\ttime_eps_min_s\ttime_eps_max_s\ttime_eps_total_s\tresult_file\tconsole_file\n' > "$summary_file"

driver_target() {
  case "$1" in m) echo mass;; pm) echo preconditioner;; pminv_m) echo preconditioned;; esac
}
value_of() {
  local key=$1 file=$2
  awk -F ' = ' -v key="$key" '$1==key {print $2; exit}' "$file"
}
is_complete() {
  local file=$1 expected=$2
  [[ -f "$file" ]] &&
    grep -qx 'operator_type = original_scalar_mass' "$file" &&
    grep -qx 'restrict_dirichlet = true' "$file" &&
    grep -qx "spectral_target = $(driver_target "$expected")" "$file" &&
    grep -qx 'eigensolver_status = converged' "$file"
}
append_success() {
  local p=$1 n=$2 target=$3 file=$4 console=$5
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\tsuccess\t0\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$p" "$n" "$target" "$(value_of spectral_problem "$file")" \
    "$(value_of mpi_ranks "$file")" "$(value_of dofs_x "$file")" \
    "$(value_of dofs_y "$file")" "$(value_of total_dofs "$file")" \
    "$(value_of nnz_M "$file")" "$(value_of nnz_Mg "$file")" \
    "$(value_of nnz_T "$file")" "$(value_of nnz_Pm "$file")" \
    "$(value_of lambda_min "$file")" "$(value_of lambda_max "$file")" \
    "$(value_of condition_number "$file")" \
    "$(value_of eps_iterations_min "$file")" "$(value_of eps_iterations_max "$file")" \
    "$(value_of eps_reason_min "$file")" "$(value_of eps_reason_max "$file")" \
    "$(value_of eps_relative_error_min "$file")" "$(value_of eps_relative_error_max "$file")" \
    "$(value_of eps_min_convergence_criterion "$file")" \
    "$(value_of time_construction_s "$file")" \
    "$(value_of time_eps_lambda_min_s "$file")" "$(value_of time_eps_lambda_max_s "$file")" \
    "$(value_of time_eps_s "$file")" "$file" "$console" >> "$summary_file"
}
append_status() {
  local p=$1 n=$2 target=$3 status=$4 code=$5 file=$6 console=$7
  printf '%s\t%s\t%s\t\t\t\t\t\t%s\t%s\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t%s\t%s\n' \
    "$p" "$n" "$target" "$status" "$code" "$file" "$console" >> "$summary_file"
}
rank_for_n() {
  case "$1" in
    4|8|16|32|64) echo 1;; 128) echo 2;; 256) echo 7;;
    512) echo 27;; 1024) echo 56;;
  esac
}

completed=0
failed=0
index=0
total=$(( ${#degrees[@]} * ${#sizes[@]} * ${#targets[@]} ))
for p in "${degrees[@]}"; do
  for n in "${sizes[@]}"; do
    ranks=$(rank_for_n "$n")
    for target in "${targets[@]}"; do
      index=$((index + 1))
      case_dir="$result_root/p${p}/n${n}x${n}"
      log_dir="$console_root/p${p}/n${n}x${n}"
      result_file="$case_dir/${target}.log"
      console_file="$log_dir/${target}.console.log"
      mkdir -p "$case_dir" "$log_dir"
      if [[ "$resume" == 1 ]] && is_complete "$result_file" "$target"; then
        echo "[$index/$total skip] p=$p n=$n target=$target"
        append_success "$p" "$n" "$target" "$result_file" "$console_file"
        completed=$((completed + 1))
        continue
      fi
      echo "[$index/$total run] p=$p n=${n}x${n} target=$target ranks=$ranks"
      if [[ "$dry_run" == 1 ]]; then
        echo "MPI_RANKS=$ranks $single_case $p $n $target $result_file"
        append_status "$p" "$n" "$target" not_run "" "$result_file" "$console_file"
        continue
      fi
      set +e
      MPI_RANKS=$ranks "$single_case" "$p" "$n" "$target" "$result_file" \
        > >(tee "$console_file") 2>&1
      code=$?
      set -e
      if (( code == 0 )) && is_complete "$result_file" "$target"; then
        append_success "$p" "$n" "$target" "$result_file" "$console_file"
        completed=$((completed + 1))
      else
        (( code != 0 )) || code=1
        append_status "$p" "$n" "$target" failure "$code" "$result_file" "$console_file"
        failed=$((failed + 1))
        echo "[failed] p=$p n=$n target=$target exit=$code" >&2
        (( continue_on_error == 1 )) || exit "$code"
      fi
    done
  done
done
echo "[done] success=$completed failed=$failed summary=$summary_file"
(( failed == 0 ))
