#!/usr/bin/env bash
set -euo pipefail

# Sequential periodic scalar-mass sweep.  Defaults match the previous large
# 2D scalar-mass scan; combinations with N <= P are recorded as unsupported.
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
single_case="$script_dir/run_periodic_mass_condition_2d.sh"
result_root=${RESULT_DIR:-$script_dir/results/periodic_mass_condition_batch_2d}
console_root=${CONSOLE_DIR:-$script_dir/logs/periodic_mass_condition_batch_2d}
summary_file=${SUMMARY_FILE:-$result_root/summary.tsv}
resume=${RESUME:-1}
dry_run=${BATCH_DRY_RUN:-1}
continue_on_error=${CONTINUE_ON_ERROR:-1}
degrees_text=${P_LIST:-"3 4 5 6 7"}
sizes_text=${N_LIST:-"4 8 16 32 64 128 256 512 1024"}
targets_text=${TARGETS_LIST:-"m pm pminv_m"}
knot_profile=${KNOT_PROFILE:-uniform}

for flag in "$resume" "$dry_run" "$continue_on_error"; do
  [[ "$flag" == 0 || "$flag" == 1 ]] || {
    echo "RESUME, BATCH_DRY_RUN, and CONTINUE_ON_ERROR must be 0 or 1" >&2
    exit 2
  }
done
read -r -a degrees <<< "$degrees_text"
read -r -a sizes <<< "$sizes_text"
read -r -a targets <<< "$targets_text"
(( ${#degrees[@]} > 0 && ${#sizes[@]} > 0 && ${#targets[@]} > 0 )) || {
  echo "P_LIST, N_LIST, and TARGETS_LIST must not be empty" >&2; exit 2;
}
for p in "${degrees[@]}"; do
  [[ "$p" =~ ^[1-9][0-9]*$ ]] || {
    echo "Invalid P_LIST entry: $p" >&2; exit 2;
  }
done
for n in "${sizes[@]}"; do
  [[ "$n" =~ ^[1-9][0-9]*$ ]] || {
    echo "Invalid N_LIST entry: $n" >&2; exit 2;
  }
done
for target in "${targets[@]}"; do
  case "$target" in m|pm|pminv_m) ;; *)
    echo "Invalid TARGETS_LIST entry: $target" >&2; exit 2;;
  esac
done
case "$knot_profile" in
  uniform|nonuniform_xy_sine) ;;
  *) echo "KNOT_PROFILE must be uniform or nonuniform_xy_sine" >&2; exit 2 ;;
esac
if [[ -n ${MPI_RANKS:-} ]]; then
  [[ "$MPI_RANKS" =~ ^[1-9][0-9]*$ ]] || {
    echo "MPI_RANKS must be a positive integer" >&2; exit 2;
  }
fi
[[ -x "$single_case" ]] || { echo "Missing runner: $single_case" >&2; exit 3; }
command -v flock >/dev/null || { echo "flock is required" >&2; exit 3; }
lock_file=${BATCH_LOCK_FILE:-$script_dir/.periodic_mass_condition_batch.lock}
exec 9>"$lock_file"
flock -n 9 || { echo "Another periodic-mass batch is running" >&2; exit 4; }

mkdir -p "$result_root" "$console_root"
printf 'p\tn\th_parametric\th_x\th_y\ttarget\tspectral_problem\tspectral_backend\teps_min_transform\teps_max_transform\tmpi_ranks\tdofs_x\tdofs_y\ttotal_dofs\tstatus\texit_code\tnnz_M\tnnz_Mg\tnnz_T\tnnz_Pm\tlambda_min\tlambda_max\tcondition_number\teps_iterations_min\teps_iterations_max\teps_reason_min\teps_reason_max\teps_relative_error_min\teps_relative_error_max\teps_min_criterion\ttime_construction_s\ttime_eps_min_s\ttime_eps_max_s\ttime_eps_total_s\treason\tresult_file\tconsole_file\tknot_profile\th_x_min\th_x_max\th_y_min\th_y_max\tmesh_ratio_x\tmesh_ratio_y\n' > "$summary_file"

driver_target() {
  case "$1" in m) echo mass;; pm) echo preconditioner;; pminv_m) echo preconditioned;; esac
}
value_of() {
  local key=$1 file=$2
  awk -F ' = ' -v key="$key" '$1==key {print $2; exit}' "$file"
}
is_complete() {
  local file=$1 expected=$2 expected_p=$3 expected_n=$4 expected_profile=$5
  [[ -f "$file" ]] &&
    grep -qx 'operator_type = periodic_scalar_mass' "$file" &&
    grep -qx 'boundary_rule = periodic_identification_no_endpoint_removal' "$file" &&
    grep -qx "spectral_target = $(driver_target "$expected")" "$file" &&
    grep -qx "p = $expected_p" "$file" &&
    grep -qx "n = $expected_n,$expected_n" "$file" &&
    grep -qx 'spectral_backend = slepc_eps_full_2d' "$file" &&
    grep -qx 'eigensolver_status = converged' "$file" || return 1
  if grep -qx "knot_profile = $expected_profile" "$file"; then
    return 0
  fi
  # Uniform logs produced before knot profiles were introduced remain valid.
  [[ "$expected_profile" == uniform ]] &&
    ! grep -q '^knot_profile = ' "$file"
}
append_success() {
  local p=$1 n=$2 target=$3 file=$4 console=$5
  local min_transform max_transform result_profile
  min_transform=$(value_of eps_min_spectral_transform "$file")
  max_transform=$(value_of eps_max_spectral_transform "$file")
  [[ -n "$min_transform" ]] || min_transform=legacy_shift_smallest_real
  [[ -n "$max_transform" ]] || max_transform=shift
  result_profile=$(value_of knot_profile "$file")
  [[ -n "$result_profile" ]] || result_profile=uniform
  local fields=(
    "$p" "$n" "$(value_of h_parametric "$file")"
    "$(value_of h_x "$file")" "$(value_of h_y "$file")" "$target"
    "$(value_of spectral_problem "$file")"
    "$(value_of spectral_backend "$file")"
    "$min_transform" "$max_transform"
    "$(value_of mpi_ranks "$file")" "$(value_of dofs_x "$file")"
    "$(value_of dofs_y "$file")" "$(value_of total_dofs "$file")"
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
    "$(value_of time_eps_s "$file")" "" "$file" "$console"
    "$result_profile"
    "$(value_of h_x_min "$file")" "$(value_of h_x_max "$file")"
    "$(value_of h_y_min "$file")" "$(value_of h_y_max "$file")"
    "$(value_of mesh_ratio_x "$file")" "$(value_of mesh_ratio_y "$file")"
  )
  (IFS=$'\t'; printf '%s\n' "${fields[*]}") >> "$summary_file"
}
append_status() {
  local p=$1 n=$2 target=$3 status=$4 code=$5 reason=$6 file=$7 console=$8
  local fields=(
    "$p" "$n" "" "" "" "$target" "" "" "" "" "" "" "" ""
    "$status" "$code" "" "" "" "" "" "" "" "" "" "" "" ""
    "" "" "" "" "" "" "$reason" "$file" "$console"
    "$knot_profile" "" "" "" "" "" ""
  )
  (IFS=$'\t'; printf '%s\n' "${fields[*]}") >> "$summary_file"
}

completed=0
failed=0
unsupported=0
index=0
total=$(( ${#degrees[@]} * ${#sizes[@]} * ${#targets[@]} ))
for p in "${degrees[@]}"; do
  for n in "${sizes[@]}"; do
    for target in "${targets[@]}"; do
      index=$((index + 1))
      case_dir="$result_root/p${p}/n${n}x${n}"
      log_dir="$console_root/p${p}/n${n}x${n}"
      result_file="$case_dir/${target}.log"
      console_file="$log_dir/${target}.console.log"
      if (( n <= p )); then
        echo "[$index/$total unsupported] p=$p n=$n target=$target requires n>p"
        append_status "$p" "$n" "$target" unsupported "" \
          periodic_basis_requires_n_gt_p "$result_file" "$console_file"
        unsupported=$((unsupported + 1))
        continue
      fi
      mkdir -p "$case_dir" "$log_dir"
      if [[ "$resume" == 1 ]] && is_complete "$result_file" "$target" "$p" "$n" "$knot_profile"; then
        echo "[$index/$total skip] p=$p n=$n target=$target"
        append_success "$p" "$n" "$target" "$result_file" "$console_file"
        completed=$((completed + 1))
        continue
      fi
      echo "[$index/$total run] p=$p n=${n}x${n} target=$target"
      if [[ "$dry_run" == 1 ]]; then
        if [[ -n ${MPI_RANKS:-} ]]; then
          ranks=$MPI_RANKS
          (( ranks <= n )) || {
            echo "MPI_RANKS must be no larger than N=$n" >&2
            exit 2
          }
        else
          case "$n" in
            4|8|16|32|64) ranks=1;; 128) ranks=2;; 256) ranks=7;;
            512) ranks=27;; 1024) ranks=56;; *) ranks=1;;
          esac
        fi
        echo "KNOT_PROFILE=$knot_profile MPI_RANKS=$ranks $single_case $p $n $target $result_file"
        append_status "$p" "$n" "$target" not_run "" dry_run \
          "$result_file" "$console_file"
        continue
      fi
      set +e
      "$single_case" "$p" "$n" "$target" "$result_file" \
        > >(tee "$console_file") 2>&1
      code=$?
      set -e
      if (( code == 0 )) && is_complete "$result_file" "$target" "$p" "$n" "$knot_profile"; then
        append_success "$p" "$n" "$target" "$result_file" "$console_file"
        completed=$((completed + 1))
      else
        (( code != 0 )) || code=1
        append_status "$p" "$n" "$target" failure "$code" run_failed \
          "$result_file" "$console_file"
        failed=$((failed + 1))
        echo "[failed] p=$p n=$n target=$target exit=$code" >&2
        (( continue_on_error == 1 )) || exit "$code"
      fi
    done
  done
done
echo "[done] success=$completed unsupported=$unsupported failed=$failed summary=$summary_file"
(( failed == 0 ))
