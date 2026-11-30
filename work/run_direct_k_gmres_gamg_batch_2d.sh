#!/usr/bin/env bash
set -uo pipefail

# Direct high-order-K reference for the derivative-Greville solve batch.
#
# This is "without the new preconditioner P", not PCNONE:
#   outer: left-preconditioned GMRES
#   PC:    PETSc GAMG built directly from the high-order stiffness K
#
# The p/n/rank counts, outer tolerances, and GAMG controls are imported from
# one method in the completed derivative-Greville manifest.  One independent
# mpirun is executed at a time.  Safe default: manifest generation only.

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
project_dir=$(cd "$script_dir/.." && pwd)
runner="$script_dir/run_case.sh"
driver=${DRIVER:-$project_dir/build/assembled_driver}
geometry=${GEOMETRY:-$script_dir/input/square_2d.txt}

source_run_id=${SOURCE_RUN_ID:-dmg-p3-p7-n8-n1024-left-right-nested-gamg}
source_manifest=${SOURCE_MANIFEST:-$script_dir/results/derivative_greville_solve_2d/$source_run_id/manifest.tsv}
source_method=${SOURCE_METHOD:-left_gmres_cg}
method=left_gmres_k_gamg

run_id=${RUN_ID:-direct-k-gmres-gamg-match-$source_run_id}
run_root=${RUN_DIR:-$script_dir/results/direct_k_gmres_gamg_2d/$run_id}
case_dir="$run_root/cases"
log_dir="$run_root/logs"
status_dir="$run_root/status"
manifest="$run_root/manifest.tsv"
summary="$run_root/summary.tsv"
failures="$run_root/failures.tsv"

dry_run=${BATCH_DRY_RUN:-1}
resume=${RESUME:-1}
fail_fast=${FAIL_FAST:-0}
timeout_sec=${TIMEOUT_SEC:-0}
cooldown_seconds=${COOLDOWN_SECONDS:-0}
extra_petsc_options=${EXTRA_PETSC_OPTIONS:-}

die() { echo "error: $*" >&2; exit 2; }
for value in "$dry_run" "$resume" "$fail_fast"; do
  [[ "$value" == 0 || "$value" == 1 ]] ||
    die "BATCH_DRY_RUN, RESUME, and FAIL_FAST must be 0 or 1"
done
[[ "$timeout_sec" =~ ^[0-9]+$ ]] || die "TIMEOUT_SEC must be a nonnegative integer"
[[ "$cooldown_seconds" =~ ^[0-9]+([.][0-9]+)?$ ]] ||
  die "COOLDOWN_SECONDS must be nonnegative"
[[ "$source_method" == left_gmres_cg || "$source_method" == right_fgmres_cg ]] ||
  die "SOURCE_METHOD must be left_gmres_cg or right_fgmres_cg"
[[ -x "$runner" ]] || die "missing executable helper: $runner"
[[ -x "$driver" ]] || die "missing executable: $driver"
[[ -f "$geometry" ]] || die "missing geometry: $geometry"
[[ -s "$source_manifest" ]] || die "missing source manifest: $source_manifest"
if (( timeout_sec > 0 )) && ! command -v timeout >/dev/null 2>&1; then
  die "TIMEOUT_SEC requires the timeout command"
fi

required_header='case_id\tmethod\tp\tEx\tEy\tmpi_ranks\touter_rtol\touter_atol\touter_dtol\touter_max_it\tinner_pc\tinner_rtol\tinner_atol\tinner_dtol\tinner_max_it\tgamg_threshold\tgamg_smooth_steps'
actual_header=$(head -n 1 "$source_manifest" | cut -f1-17)
[[ "$actual_header" == "$(printf '%b' "$required_header")" ]] ||
  die "source manifest has an incompatible first 17 columns"

# Refuse a stale driver before producing commands that cannot be trusted.
newer_input=$(find "$project_dir/include" "$project_dir/src" \
  -type f \( -name '*.hpp' -o -name '*.cpp' \) \
  -newer "$driver" -print -quit)
if [[ -n "$newer_input" || "$project_dir/CMakeLists.txt" -nt "$driver" ]]; then
  echo "Stale executable: $driver" >&2
  echo "Rebuild with: cmake --build $project_dir/build -j" >&2
  exit 3
fi

hash_text() {
  if command -v sha256sum >/dev/null 2>&1; then
    printf '%s' "$1" | sha256sum | awk '{print substr($1,1,16)}'
  else
    printf '%s' "$1" | shasum -a 256 | awk '{print substr($1,1,16)}'
  fi
}

solver_fingerprint=$(
  {
    find "$project_dir/include" "$project_dir/src" -type f \
      \( -name '*.hpp' -o -name '*.cpp' \) -print0 |
      sort -z | xargs -0 git hash-object
    git hash-object "$runner" "${BASH_SOURCE[0]}" "$source_manifest"
  } | sha256sum | awk '{print substr($1,1,16)}'
)
short_commit=$(git -C "$project_dir" rev-parse --short HEAD 2>/dev/null || printf unknown)

mkdir -p "$case_dir" "$log_dir" "$status_dir"
manifest_header='source_case_id\tcase_id\tmethod\tp\tEx\tEy\tmpi_ranks\touter_rtol\touter_atol\touter_dtol\touter_max_it\tgamg_threshold\tgamg_smooth_steps\tsource_inner_rtol_not_used\tsource_inner_atol_not_used\tcommit\tsolver_fingerprint\tconfig_hash\tresult_file\tconsole_file\tcommand'
summary_header='source_case_id\tcase_id\tmethod\tstatus\treturn_code\tconfig_hash\tp\tEx\tEy\tmpi_ranks\tpreconditioner_side\toperator\tpc\touter_rtol\touter_atol\touter_dtol\touter_max_it\tgamg_threshold\tgamg_smooth_steps\tfree_dofs\tnnz_K\tmemory_bytes_K\tassembled_new_P\tT_K_assembly_s\tT_new_P_construction_s\tT_GMRES_GAMG_setup_s\tT_outer_solve_s\tT_outer_solve_h\tT_L2_s\tT_end_to_end_s\tT_end_to_end_h\tN_outer\tN_AMG_apply\touter_reason\tabs_true_residual\trelative_true_residual\tL2_error\tresult_file\tconsole_file\treason'
printf '%b\n' "$manifest_header" > "$manifest"
printf '%b\n' "$summary_header" > "$summary"
printf 'source_case_id\tcase_id\tp\tEx\tEy\tstatus\treturn_code\treason\tconsole_file\n' > "$failures"

declare -a records=()
declare -A seen_discretizations=()
while IFS=$'\t' read -r source_case_id source_row_method p ex ey ranks \
    outer_rtol outer_atol outer_dtol outer_max_it inner_pc inner_rtol \
    inner_atol inner_dtol inner_max_it gamg_threshold gamg_smooth_steps rest; do
  [[ "$source_row_method" == "$source_method" ]] || continue
  [[ "$p" =~ ^[2-9][0-9]*$ ]] || die "invalid p='$p' in $source_case_id"
  [[ "$ex" =~ ^[1-9][0-9]*$ && "$ey" =~ ^[1-9][0-9]*$ ]] ||
    die "invalid mesh in $source_case_id"
  [[ "$ranks" =~ ^[1-9][0-9]*$ ]] || die "invalid ranks in $source_case_id"
  [[ "$inner_pc" == gamg ]] || die "$source_case_id did not use inner GAMG"
  [[ "$gamg_smooth_steps" =~ ^[1-9][0-9]*$ ]] ||
    die "invalid GAMG smooth-step count in $source_case_id"
  key="$p,$ex,$ey"
  [[ -z ${seen_discretizations[$key]+x} ]] ||
    die "duplicate source rows for p=$p n=$ex,$ey and method=$source_method"
  seen_discretizations[$key]=1

  config="mode=$method;operator=K;geometry=$geometry;p=$p;n=$ex,$ey;ranks=$ranks;outer=$outer_rtol,$outer_atol,$outer_dtol,$outer_max_it;gamg=$gamg_threshold,$gamg_smooth_steps;extra=$extra_petsc_options;source_case=$source_case_id;solver=$solver_fingerprint"
  config_hash=$(hash_text "$config")
  case_id="direct_k_gmres_gamg_p${p}_n${ex}-${ey}_${config_hash}"
  result_file="$case_dir/$case_id.result.log"
  console_file="$log_dir/$case_id.console.log"
  command_text="PRECONDITIONER_MATRIX_SOURCE=lor_q1 OUTER_RTOL=$outer_rtol OUTER_ATOL=$outer_atol OUTER_DTOL=$outer_dtol OUTER_MAX_IT=$outer_max_it PETSC_OPTIONS='-pc_gamg_threshold $gamg_threshold -mg_levels_ksp_max_it $gamg_smooth_steps $extra_petsc_options' ./work/run_case.sh $ranks work/input/square_2d.txt k_refine $p $ex,$ey greville $method $result_file"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$source_case_id" "$case_id" "$method" "$p" "$ex" "$ey" "$ranks" \
    "$outer_rtol" "$outer_atol" "$outer_dtol" "$outer_max_it" \
    "$gamg_threshold" "$gamg_smooth_steps" "$inner_rtol" "$inner_atol" \
    "$short_commit" "$solver_fingerprint" "$config_hash" "$result_file" \
    "$console_file" "$command_text" >> "$manifest"
  records+=("$source_case_id|$case_id|$p|$ex|$ey|$ranks|$outer_rtol|$outer_atol|$outer_dtol|$outer_max_it|$gamg_threshold|$gamg_smooth_steps|$config_hash|$result_file|$console_file")
done < <(tail -n +2 "$source_manifest")

(( ${#records[@]} > 0 )) || die "no rows matched SOURCE_METHOD=$source_method"
echo "Planned ${#records[@]} direct-K GMRES+GAMG jobs; manifest: $manifest"
echo "Imported ranks/tolerances/GAMG controls from: $source_manifest ($source_method rows)"
if (( dry_run == 1 )); then
  echo "Dry run only. Review the manifest, then rerun with the same RUN_ID and BATCH_DRY_RUN=0."
  exit 0
fi

lock_file=${BATCH_LOCK_FILE:-$script_dir/.direct_k_gmres_gamg_batch.lock}
exec 9>"$lock_file"
flock -n 9 || { echo "Another direct-K GMRES+GAMG batch is running" >&2; exit 4; }

result_value() {
  awk -F ' = ' -v key="$2" '$1 == key {print $2; exit}' "$1" 2>/dev/null
}
value_or_na() {
  local value
  value=$(result_value "$1" "$2")
  printf '%s' "${value:-NA}"
}
is_complete() {
  local file=$1
  [[ -s "$file" ]] &&
    grep -qx "lor_pc = $method" "$file" &&
    grep -qx 'assembled(K_LOR) = false' "$file" &&
    grep -qx 'compute_solution = true' "$file" &&
    grep -qx 'compute_spectral_condition_number = false' "$file" &&
    grep -Eq '^ksp_reason = [1-9][0-9]*$' "$file" &&
    grep -q '^relative_true_residual = ' "$file" &&
    grep -q '^l2_error = ' "$file"
}

append_summary() {
  local source_case_id=$1 case_id=$2 status=$3 return_code=$4 config_hash=$5
  local p=$6 ex=$7 ey=$8 ranks=$9 outer_rtol=${10} outer_atol=${11}
  local outer_dtol=${12} outer_max_it=${13} gamg_threshold=${14}
  local gamg_smooth_steps=${15} result_file=${16} console_file=${17} reason=${18}
  local input=$result_file
  [[ -s "$input" ]] || input=/dev/null
  local dofs nnz_k mem_k assembled_p t_k t_p t_setup t_solve solve_h t_l2
  local t_total total_h n_outer outer_reason abs_res rel_res l2
  dofs=$(value_or_na "$input" total_free_dofs)
  nnz_k=$(value_or_na "$input" nnz_K)
  mem_k=$(value_or_na "$input" memory_bytes_K)
  assembled_p=$(value_or_na "$input" 'assembled(K_LOR)')
  t_k=$(value_or_na "$input" time_original_matrix_assembly_s)
  t_p=$(value_or_na "$input" time_preconditioner_matrix_construction_s)
  t_setup=$(value_or_na "$input" "setup_time_seconds($method)")
  t_solve=$(value_or_na "$input" time_outer_solve_s)
  t_l2=$(value_or_na "$input" time_l2_error_s)
  t_total=$(value_or_na "$input" time_case_total_s)
  solve_h=NA; total_h=NA
  [[ "$t_solve" != NA ]] && solve_h=$(awk -v x="$t_solve" 'BEGIN{printf "%.16e",x/3600}')
  [[ "$t_total" != NA ]] && total_h=$(awk -v x="$t_total" 'BEGIN{printf "%.16e",x/3600}')
  n_outer=$(value_or_na "$input" outer_iterations)
  outer_reason=$(value_or_na "$input" ksp_reason)
  abs_res=$(value_or_na "$input" "residual($method)")
  rel_res=$(value_or_na "$input" relative_true_residual)
  l2=$(value_or_na "$input" l2_error)
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$source_case_id" "$case_id" "$method" "$status" "$return_code" \
    "$config_hash" "$p" "$ex" "$ey" "$ranks" left K gamg \
    "$outer_rtol" "$outer_atol" "$outer_dtol" "$outer_max_it" \
    "$gamg_threshold" "$gamg_smooth_steps" "$dofs" "$nnz_k" "$mem_k" \
    "$assembled_p" "$t_k" "$t_p" "$t_setup" "$t_solve" "$solve_h" \
    "$t_l2" "$t_total" "$total_h" "$n_outer" not_recorded \
    "$outer_reason" "$abs_res" "$rel_res" "$l2" "$result_file" \
    "$console_file" "$reason" >> "$summary"
}

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
if [[ -z ${UCX_TLS:-} ]]; then
  export UCX_MM_FIFO_SIZE=${UCX_MM_FIFO_SIZE:-4096}
  export UCX_MM_FIFO_MAX_POLL=${UCX_MM_FIFO_MAX_POLL:-64}
fi

failed=0
visited=0
for record in "${records[@]}"; do
  visited=$((visited + 1))
  IFS='|' read -r source_case_id case_id p ex ey ranks outer_rtol outer_atol \
    outer_dtol outer_max_it gamg_threshold gamg_smooth_steps config_hash \
    result_file console_file <<< "$record"
  success_marker="$status_dir/$case_id.success"
  if (( resume == 1 )) && is_complete "$result_file" &&
      [[ -f "$success_marker" && "$(<"$success_marker")" == "$config_hash" ]]; then
    echo "[resume $visited/${#records[@]}] $case_id"
    append_summary "$source_case_id" "$case_id" resumed 0 "$config_hash" \
      "$p" "$ex" "$ey" "$ranks" "$outer_rtol" "$outer_atol" \
      "$outer_dtol" "$outer_max_it" "$gamg_threshold" \
      "$gamg_smooth_steps" "$result_file" "$console_file" \
      existing_success_with_matching_hash
    continue
  fi

  result_tmp="$case_dir/.$case_id.result.tmp.$$"
  console_tmp="$log_dir/.$case_id.console.tmp.$$"
  petsc_options="-pc_gamg_threshold $gamg_threshold -mg_levels_ksp_max_it $gamg_smooth_steps $extra_petsc_options"
  env_args=(
    PRECONDITIONER_MATRIX_SOURCE=lor_q1
    COMPUTE_SOLUTION=true
    COMPUTE_UNPRECONDITIONED_SOLUTION=false
    COMPUTE_L2_ERROR=true
    COMPUTE_CONDITION_NUMBER=false
    COMPUTE_SPECTRAL_CONDITION_NUMBER=false
    COMPUTE_TRUNCATION_CERTIFICATE=false
    VERIFY_TENSOR_IDENTITY=false
    OUTER_RTOL="$outer_rtol" OUTER_ATOL="$outer_atol"
    OUTER_DTOL="$outer_dtol" OUTER_MAX_IT="$outer_max_it"
    PETSC_OPTIONS="$petsc_options"
  )
  command=(env "${env_args[@]}" "$runner" "$ranks" "$geometry" \
    k_refine "$p" "$ex,$ey" greville "$method" "$result_tmp")
  printf '[command]' > "$console_tmp"
  printf ' %q' "${command[@]}" >> "$console_tmp"
  printf '\n' >> "$console_tmp"
  echo "[run $visited/${#records[@]}] method=$method p=$p n=$ex,$ey ranks=$ranks"

  set +e
  if (( timeout_sec > 0 )); then
    timeout "$timeout_sec" "${command[@]}" >> "$console_tmp" 2>&1
  else
    "${command[@]}" >> "$console_tmp" 2>&1
  fi
  return_code=$?
  set -e

  status=failed
  reason="driver_returned_$return_code"
  if (( return_code == 124 )); then
    status=timeout; reason=timeout
  elif (( return_code == 0 )) && is_complete "$result_tmp"; then
    status=success; reason=completed
  elif (( return_code == 0 )); then
    reason=incomplete_or_nonconverged_result
  fi
  mv "$console_tmp" "$console_file"
  if [[ "$status" == success ]]; then
    mv "$result_tmp" "$result_file"
    printf '%s' "$config_hash" > "$success_marker"
  elif [[ -e "$result_tmp" ]]; then
    mv "$result_tmp" "$case_dir/$case_id.partial.$(date +%Y%m%d-%H%M%S).log"
  fi
  append_summary "$source_case_id" "$case_id" "$status" "$return_code" \
    "$config_hash" "$p" "$ex" "$ey" "$ranks" "$outer_rtol" \
    "$outer_atol" "$outer_dtol" "$outer_max_it" "$gamg_threshold" \
    "$gamg_smooth_steps" "$result_file" "$console_file" "$reason"
  if [[ "$status" != success ]]; then
    failed=$((failed + 1))
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
      "$source_case_id" "$case_id" "$p" "$ex" "$ey" "$status" \
      "$return_code" "$reason" "$console_file" >> "$failures"
    (( fail_fast == 1 )) && break
  fi
  echo "[$status] $case_id"
  if [[ "$cooldown_seconds" != 0 ]]; then sleep "$cooldown_seconds"; fi
done

echo "Batch finished with $failed failed/timeout jobs."
echo "Summary:  $summary"
echo "Failures: $failures"
(( failed == 0 ))
