#!/usr/bin/env bash
set -euo pipefail

# Sequential sweep of the standard condition numbers of K and both complete
# 2D mixed derivative spaces. No jobs are backgrounded.

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mass_runner="$script_dir/run_derivative_mass_condition_2d.sh"
k_runner="$script_dir/run_eps_condition_2d.sh"
result_root=${RESULT_DIR:-$script_dir/results/derivative_mass_condition_batch_2d}
console_root=${CONSOLE_DIR:-$script_dir/logs/derivative_mass_condition_batch_2d}
summary_file=${SUMMARY_FILE:-$result_root/summary.tsv}
reuse_k_root=${REUSE_K_ROOT:-$script_dir/results/eps_condition_batch_2d}
resume=${RESUME:-1}
reuse_existing_k=${REUSE_EXISTING_K:-1}
dry_run=${BATCH_DRY_RUN:-0}
continue_on_error=${CONTINUE_ON_ERROR:-1}
degrees_text=${P_LIST:-"3 4 5 6 7"}
sizes_text=${N_LIST:-"4 8 16 32 64 128 256 512 1024"}

for flag in "$resume" "$reuse_existing_k" "$dry_run" "$continue_on_error"; do
  [[ "$flag" == 0 || "$flag" == 1 ]] || {
    echo "RESUME, REUSE_EXISTING_K, BATCH_DRY_RUN, and CONTINUE_ON_ERROR must be 0 or 1" >&2
    exit 2
  }
done
read -r -a degrees <<< "$degrees_text"
read -r -a sizes <<< "$sizes_text"
for p in "${degrees[@]}"; do
  [[ "$p" =~ ^[3-7]$ ]] || { echo "Invalid P_LIST entry: $p" >&2; exit 2; }
done
for n in "${sizes[@]}"; do
  case "$n" in 4|8|16|32|64|128|256|512|1024) ;; *)
    echo "Invalid N_LIST entry: $n" >&2; exit 2;; esac
done

targets=(k exact_dx greville_dx exact_dy greville_dy)
mkdir -p "$result_root" "$console_root"
printf 'p\tn\ttarget\tspace_degrees\tmpi_ranks\ttotal_dofs\tstatus\texit_code\tlambda_min\tlambda_max\tcondition_number\teps_iterations_min\teps_iterations_max\teps_relative_error_min\teps_relative_error_max\teps_min_criterion\ttime_eps_min_s\ttime_eps_max_s\ttime_eps_total_s\tresult_file\tconsole_file\n' > "$summary_file"

value_of() {
  local key=$1 file=$2
  awk -F ' = ' -v key="$key" '$1==key {print $2; exit}' "$file"
}

is_mass_complete() {
  local file=$1 target=$2
  [[ -f "$file" ]] &&
    grep -qx 'eigensolver_status = converged' "$file" &&
    grep -qx 'spectral_problem = standard_hermitian' "$file" &&
    grep -qx "spectral_target = $target" "$file"
}

is_k_complete() {
  local file=$1
  [[ -f "$file" ]] &&
    grep -qx 'eigensolver_status = converged' "$file" &&
    grep -qx 'spectral_condition_target = k' "$file"
}

append_success() {
  local p=$1 n=$2 target=$3 file=$4 console=$5
  local degrees ranks dofs criterion total_time
  if [[ "$target" == k ]]; then
    degrees="p,p"
    ranks=$(value_of mpi_ranks "$file")
    dofs=$(value_of total_free_dofs "$file")
    criterion=$(value_of eps_min_convergence_criterion "$file")
    total_time=$(value_of time_spectral_eps_s "$file")
  else
    degrees="$(value_of degree_x "$file"),$(value_of degree_y "$file")"
    ranks=$(value_of mpi_ranks "$file")
    dofs=$(value_of total_dofs "$file")
    criterion=$(value_of eps_min_convergence_criterion "$file")
    total_time=$(value_of time_eps_s "$file")
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\tsuccess\t0\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$p" "$n" "$target" "$degrees" "$ranks" "$dofs" \
    "$(value_of lambda_min "$file")" "$(value_of lambda_max "$file")" \
    "$(value_of eps_condition_number "$file")" \
    "$(value_of eps_iterations_min "$file")" "$(value_of eps_iterations_max "$file")" \
    "$(value_of eps_relative_error_min "$file")" "$(value_of eps_relative_error_max "$file")" \
    "$criterion" "$(value_of time_eps_lambda_min_s "$file")" \
    "$(value_of time_eps_lambda_max_s "$file")" "$total_time" "$file" "$console" \
    >> "$summary_file"
}

append_failure() {
  local p=$1 n=$2 target=$3 code=$4 file=$5 console=$6
  printf '%s\t%s\t%s\t\t\t\tfailure\t%s\t\t\t\t\t\t\t\t\t\t\t\t%s\t%s\n' \
    "$p" "$n" "$target" "$code" "$file" "$console" >> "$summary_file"
}

append_not_run() {
  local p=$1 n=$2 target=$3 file=$4 console=$5
  printf '%s\t%s\t%s\t\t\t\tnot_run\t\t\t\t\t\t\t\t\t\t\t\t\t%s\t%s\n' \
    "$p" "$n" "$target" "$file" "$console" >> "$summary_file"
}

rank_for_n() {
  case "$1" in
    4|8|16|32|64) echo 1;; 128) echo 2;; 256) echo 7;;
    512) echo 27;; 1024) echo 56;;
  esac
}

completed=0
failed=0
total=$(( ${#degrees[@]} * ${#sizes[@]} * ${#targets[@]} ))
index=0
for p in "${degrees[@]}"; do
  for n in "${sizes[@]}"; do
    ranks=$(rank_for_n "$n")
    for target in "${targets[@]}"; do
      index=$((index + 1))
      case_dir="$result_root/p${p}/n${n}x${n}"
      log_dir="$console_root/p${p}/n${n}x${n}"
      mkdir -p "$case_dir" "$log_dir"
      result_file="$case_dir/${target}.log"
      console_file="$log_dir/${target}.console.log"

      if [[ "$target" == k && "$reuse_existing_k" == 1 ]]; then
        old_k="$reuse_k_root/p${p}/n${n}x${n}/k.log"
        if is_k_complete "$old_k"; then
          echo "[$index/$total reuse] p=$p n=$n target=k file=$old_k"
          append_success "$p" "$n" "$target" "$old_k" "reused"
          completed=$((completed + 1))
          continue
        fi
      fi
      if [[ "$resume" == 1 ]] && {
        { [[ "$target" == k ]] && is_k_complete "$result_file"; } ||
        { [[ "$target" != k ]] && is_mass_complete "$result_file" "$target"; }
      }; then
        echo "[$index/$total skip] p=$p n=$n target=$target"
        append_success "$p" "$n" "$target" "$result_file" "$console_file"
        completed=$((completed + 1))
        continue
      fi

      echo "[$index/$total run] p=$p n=${n}x${n} target=$target ranks=$ranks"
      if [[ "$dry_run" == 1 ]]; then
        if [[ "$target" == k ]]; then runner=$k_runner; else runner=$mass_runner; fi
        echo "MPI_RANKS=$ranks $runner $p $n $target $result_file"
        append_not_run "$p" "$n" "$target" "$result_file" "$console_file"
        continue
      fi

      if [[ "$target" == k ]]; then runner=$k_runner; else runner=$mass_runner; fi
      set +e
      MPI_RANKS=$ranks "$runner" "$p" "$n" "$target" "$result_file" \
        > >(tee "$console_file") 2>&1
      code=$?
      set -e
      valid=0
      if (( code == 0 )); then
        if [[ "$target" == k ]] && is_k_complete "$result_file"; then valid=1; fi
        if [[ "$target" != k ]] && is_mass_complete "$result_file" "$target"; then valid=1; fi
      fi
      if (( valid == 1 )); then
        append_success "$p" "$n" "$target" "$result_file" "$console_file"
        completed=$((completed + 1))
      else
        (( code == 0 )) && code=1
        append_failure "$p" "$n" "$target" "$code" "$result_file" "$console_file"
        failed=$((failed + 1))
        echo "[failed] p=$p n=$n target=$target exit=$code" >&2
        (( continue_on_error == 1 )) || exit "$code"
      fi
    done
  done
done

echo "[done] success=$completed failed=$failed summary=$summary_file"
(( failed == 0 ))
