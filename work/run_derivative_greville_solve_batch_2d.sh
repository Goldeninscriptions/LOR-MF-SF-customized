#!/usr/bin/env bash
set -uo pipefail

# Large-scale 2D linear-solve comparison for the explicit derivative-space
# Greville-mass stiffness preconditioner P_DMG.  This batch computes no EPS or
# SVD diagnostics and compares exactly two nested solvers:
#
#   left_gmres_cg  : left-preconditioned GMRES + inner CG/GAMG on P_DMG
#   right_fgmres_cg: right-preconditioned FGMRES + inner CG/GAMG on P_DMG
#
# Each method runs in a separate mpirun.  No jobs are backgrounded, so all
# PETSc matrices and AMG hierarchies are released before the next method/case.
# Safe default: write manifest.tsv only.  Set BATCH_DRY_RUN=0 to execute.
#
# Default sweep: p=3..7 and n=8,16,...,1024 (80 jobs total).
# Common overrides:
#   DEGREES_LIST="3 4 5 6 7" SIZES_LIST="8 16 32 64 128 256 512 1024"
#   MAX_MPI_RANKS=56 RUN_ID=my-run BATCH_DRY_RUN=0
#   OUTER_RTOL=1e-8 INNER_RTOL=1e-3 GAMG_THRESHOLD=0.0

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
project_dir=$(cd "$script_dir/.." && pwd)
runner="$script_dir/run_case.sh"
planner=${PLANNER:-$project_dir/build/case_planner}
driver=${DRIVER:-$project_dir/build/assembled_driver}
geometry=${GEOMETRY:-$script_dir/input/square_2d.txt}

read -r -a degrees <<< "${DEGREES_LIST:-3 4 5 6 7}"
if [[ -n ${MESHES_LIST:-} ]]; then
  read -r -a meshes <<< "$MESHES_LIST"
else
  read -r -a sizes <<< "${SIZES_LIST:-8 16 32 64 128 256 512 1024}"
  meshes=()
  for n in "${sizes[@]}"; do meshes+=("$n,$n"); done
fi
methods=(left_gmres_cg right_fgmres_cg)

run_id=${RUN_ID:-dmg-p3-p7-n8-n1024-left-right-nested-gamg}
run_root=${RUN_DIR:-$script_dir/results/derivative_greville_solve_2d/$run_id}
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
max_mpi_ranks=${MAX_MPI_RANKS:-56}

outer_rtol=${OUTER_RTOL:-1e-8}
outer_atol=${OUTER_ATOL:-1e-12}
outer_dtol=${OUTER_DTOL:-1e4}
outer_max_it=${OUTER_MAX_IT:-10000}
inner_rtol=${INNER_RTOL:-1e-3}
inner_atol=${INNER_ATOL:-1e-14}
inner_dtol=${INNER_DTOL:-1e4}
inner_max_it=${INNER_MAX_IT:-10000}
gamg_threshold=${GAMG_THRESHOLD:-0.0}
gamg_smooth_steps=${GAMG_SMOOTH_STEPS:-1}
extra_petsc_options=${EXTRA_PETSC_OPTIONS:-}

die() { echo "error: $*" >&2; exit 2; }
for value in "$dry_run" "$resume" "$fail_fast"; do
  [[ "$value" == 0 || "$value" == 1 ]] ||
    die "BATCH_DRY_RUN, RESUME, and FAIL_FAST must be 0 or 1"
done
[[ "$timeout_sec" =~ ^[0-9]+$ ]] || die "TIMEOUT_SEC must be a nonnegative integer"
[[ "$cooldown_seconds" =~ ^[0-9]+([.][0-9]+)?$ ]] ||
  die "COOLDOWN_SECONDS must be nonnegative"
[[ "$max_mpi_ranks" =~ ^[1-9][0-9]*$ ]] ||
  die "MAX_MPI_RANKS must be a positive integer"
[[ "$gamg_smooth_steps" =~ ^[1-9][0-9]*$ ]] ||
  die "GAMG_SMOOTH_STEPS must be a positive integer"
for p in "${degrees[@]}"; do
  [[ "$p" =~ ^[2-9][0-9]*$ ]] || die "invalid degree '$p' (expected p>=2)"
done
for mesh in "${meshes[@]}"; do
  [[ "$mesh" =~ ^[1-9][0-9]*,[1-9][0-9]*$ ]] ||
    die "invalid mesh '$mesh' (expected Ex,Ey)"
done
[[ -x "$runner" ]] || die "missing executable helper: $runner"
[[ -x "$planner" ]] || die "missing executable: $planner"
[[ -x "$driver" ]] || die "missing executable: $driver"
[[ -f "$geometry" ]] || die "missing geometry: $geometry"
if (( timeout_sec > 0 )) && ! command -v timeout >/dev/null 2>&1; then
  die "TIMEOUT_SEC requires the timeout command"
fi

# Refuse a stale driver before producing a manifest that cannot be executed.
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
    git hash-object "$runner" "${BASH_SOURCE[0]}"
  } | sha256sum | awk '{print substr($1,1,16)}'
)
short_commit=$(git -C "$project_dir" rev-parse --short HEAD 2>/dev/null || printf unknown)

mkdir -p "$case_dir" "$log_dir" "$status_dir"
manifest_header='case_id\tmethod\tp\tEx\tEy\tmpi_ranks\touter_rtol\touter_atol\touter_dtol\touter_max_it\tinner_pc\tinner_rtol\tinner_atol\tinner_dtol\tinner_max_it\tgamg_threshold\tgamg_smooth_steps\tcommit\tsolver_fingerprint\tconfig_hash\tresult_file\tconsole_file\tcommand'
summary_header='case_id\tmethod\tstatus\treturn_code\tconfig_hash\tp\tEx\tEy\tmpi_ranks\tpreconditioner_side\tinner_pc\touter_rtol\touter_atol\tinner_rtol\tinner_atol\tfree_dofs\tnnz_K\tnnz_P\tmemory_bytes_K\tmemory_bytes_P\tT_K_assembly_s\tT_P_construction_s\tT_AMG_setup_s\tT_outer_setup_s\tT_outer_solve_s\tT_outer_solve_h\tT_pc_apply_inner_s\tT_inner_average_s\tT_L2_s\tT_end_to_end_s\tT_end_to_end_h\tN_outer\tN_pc_apply\tN_inner_total\tN_inner_average\tN_inner_maximum\tN_inner_failed\tinner_last_reason\touter_reason\tabs_true_residual\trelative_true_residual\tL2_error\tresult_file\tconsole_file\treason'
printf '%b\n' "$manifest_header" > "$manifest"
printf '%b\n' "$summary_header" > "$summary"
printf 'case_id\tmethod\tp\tEx\tEy\tstatus\treturn_code\treason\tconsole_file\n' > "$failures"

declare -a records=()
for p in "${degrees[@]}"; do
  for mesh in "${meshes[@]}"; do
    IFS=, read -r ex ey <<< "$mesh"
    ranks=$("$planner" -geometry "$geometry" -refinement k_refine \
      -p "$p" -n "$mesh" --recommended-ranks-only \
      --max-ranks "$max_mpi_ranks")
    [[ "$ranks" =~ ^[1-9][0-9]*$ ]] ||
      die "planner returned invalid rank count '$ranks' for p=$p n=$mesh"
    for method in "${methods[@]}"; do
      [[ "$method" == left_* ]] && side=left || side=right
      config="source=derivative_greville_mass;geometry=$geometry;p=$p;n=$mesh;ranks=$ranks;method=$method;side=$side;outer=$outer_rtol,$outer_atol,$outer_dtol,$outer_max_it;inner=gamg,$inner_rtol,$inner_atol,$inner_dtol,$inner_max_it;gamg=$gamg_threshold,$gamg_smooth_steps;extra=$extra_petsc_options;solver=$solver_fingerprint"
      config_hash=$(hash_text "$config")
      mesh_tag=${mesh//,/-}
      case_id="${method}_p${p}_n${mesh_tag}_${config_hash}"
      result_file="$case_dir/$case_id.result.log"
      console_file="$log_dir/$case_id.console.log"
      command_text="PRECONDITIONER_MATRIX_SOURCE=derivative_greville_mass INNER_PC=gamg OUTER_RTOL=$outer_rtol INNER_RTOL=$inner_rtol ./work/run_case.sh $ranks work/input/square_2d.txt k_refine $p $mesh greville $method $result_file"
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$case_id" "$method" "$p" "$ex" "$ey" "$ranks" \
        "$outer_rtol" "$outer_atol" "$outer_dtol" "$outer_max_it" \
        gamg "$inner_rtol" "$inner_atol" "$inner_dtol" "$inner_max_it" \
        "$gamg_threshold" "$gamg_smooth_steps" "$short_commit" \
        "$solver_fingerprint" "$config_hash" "$result_file" \
        "$console_file" "$command_text" >> "$manifest"
      records+=("$case_id|$method|$p|$ex|$ey|$mesh|$ranks|$side|$config_hash|$result_file|$console_file")
    done
  done
done

echo "Planned ${#records[@]} jobs; manifest: $manifest"
echo "Methods: left_gmres_cg and right_fgmres_cg, both with inner CG/GAMG."
if (( dry_run == 1 )); then
  echo "Dry run only. Review the manifest, then rerun with the same RUN_ID and BATCH_DRY_RUN=0."
  exit 0
fi

lock_file=${BATCH_LOCK_FILE:-$script_dir/.derivative_greville_explicit_batch.lock}
exec 9>"$lock_file"
flock -n 9 || { echo "Another explicit derivative-Greville batch is running" >&2; exit 4; }

result_value() {
  awk -F ' = ' -v key="$2" '$1 == key {print $2; exit}' "$1" 2>/dev/null
}
value_or_na() {
  local value
  value=$(result_value "$1" "$2")
  printf '%s' "${value:-NA}"
}
is_complete() {
  local file=$1 method=$2
  [[ -s "$file" ]] &&
    grep -qx 'preconditioner_matrix_source = derivative_greville_mass' "$file" &&
    grep -qx "lor_pc = $method" "$file" &&
    grep -qx 'compute_solution = true' "$file" &&
    grep -qx 'compute_spectral_condition_number = false' "$file" &&
    grep -Eq '^ksp_reason = [1-9][0-9]*$' "$file" &&
    grep -q '^relative_true_residual = ' "$file" &&
    grep -q '^l2_error = ' "$file"
}

append_summary() {
  local case_id=$1 method=$2 status=$3 return_code=$4 config_hash=$5
  local p=$6 ex=$7 ey=$8 side=$9 result_file=${10} console_file=${11} reason=${12}
  local input=$result_file
  [[ -s "$input" ]] || input=/dev/null
  local ranks dofs nnz_k nnz_p mem_k mem_p t_k t_p t_amg t_setup t_solve
  local t_apply t_avg t_l2 t_total solve_h total_h n_outer n_apply n_inner
  local n_avg n_max n_failed inner_reason outer_reason abs_res rel_res l2
  ranks=$(value_or_na "$input" mpi_ranks)
  dofs=$(value_or_na "$input" total_free_dofs)
  nnz_k=$(value_or_na "$input" nnz_K)
  nnz_p=$(value_or_na "$input" nnz_P)
  mem_k=$(value_or_na "$input" memory_bytes_K)
  mem_p=$(value_or_na "$input" memory_bytes_P)
  t_k=$(value_or_na "$input" time_original_matrix_assembly_s)
  t_p=$(value_or_na "$input" time_preconditioner_matrix_construction_s)
  t_amg=$(value_or_na "$input" time_pc_ksp_setup_s)
  t_setup=$(value_or_na "$input" "setup_time_seconds($method)")
  t_solve=$(value_or_na "$input" time_outer_solve_s)
  t_apply=$(value_or_na "$input" time_pc_apply_total_s)
  t_avg=$(value_or_na "$input" "inner_solve_time_average_seconds($method)")
  t_l2=$(value_or_na "$input" time_l2_error_s)
  t_total=$(value_or_na "$input" time_case_total_s)
  solve_h=NA; total_h=NA
  [[ "$t_solve" != NA ]] && solve_h=$(awk -v x="$t_solve" 'BEGIN{printf "%.16e",x/3600}')
  [[ "$t_total" != NA ]] && total_h=$(awk -v x="$t_total" 'BEGIN{printf "%.16e",x/3600}')
  n_outer=$(value_or_na "$input" outer_iterations)
  n_apply=$(value_or_na "$input" pc_applications)
  n_inner=$(value_or_na "$input" inner_iterations_total)
  n_avg=$(value_or_na "$input" "inner_iterations_average($method)")
  n_max=$(value_or_na "$input" "inner_iterations_maximum($method)")
  n_failed=$(value_or_na "$input" "inner_failed_applications($method)")
  inner_reason=$(value_or_na "$input" "inner_last_reason($method)")
  outer_reason=$(value_or_na "$input" ksp_reason)
  abs_res=$(value_or_na "$input" "residual($method)")
  rel_res=$(value_or_na "$input" relative_true_residual)
  l2=$(value_or_na "$input" l2_error)
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$case_id" "$method" "$status" "$return_code" "$config_hash" \
    "$p" "$ex" "$ey" "$ranks" "$side" gamg "$outer_rtol" \
    "$outer_atol" "$inner_rtol" "$inner_atol" "$dofs" "$nnz_k" \
    "$nnz_p" "$mem_k" "$mem_p" "$t_k" "$t_p" "$t_amg" "$t_setup" \
    "$t_solve" "$solve_h" "$t_apply" "$t_avg" "$t_l2" "$t_total" \
    "$total_h" "$n_outer" "$n_apply" "$n_inner" "$n_avg" "$n_max" \
    "$n_failed" "$inner_reason" "$outer_reason" "$abs_res" "$rel_res" \
    "$l2" "$result_file" "$console_file" "$reason" >> "$summary"
}

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
if [[ -z ${UCX_TLS:-} ]]; then
  export UCX_MM_FIFO_SIZE=${UCX_MM_FIFO_SIZE:-4096}
  export UCX_MM_FIFO_MAX_POLL=${UCX_MM_FIFO_MAX_POLL:-64}
fi
petsc_options="-inner_pc_gamg_threshold $gamg_threshold -inner_mg_levels_ksp_max_it $gamg_smooth_steps $extra_petsc_options"

failed=0
visited=0
for record in "${records[@]}"; do
  visited=$((visited + 1))
  IFS='|' read -r case_id method p ex ey mesh ranks side config_hash \
    result_file console_file <<< "$record"
  success_marker="$status_dir/$case_id.success"
  if (( resume == 1 )) && is_complete "$result_file" "$method" &&
      [[ -f "$success_marker" && "$(<"$success_marker")" == "$config_hash" ]]; then
    echo "[resume $visited/${#records[@]}] $case_id"
    append_summary "$case_id" "$method" resumed 0 "$config_hash" "$p" \
      "$ex" "$ey" "$side" "$result_file" "$console_file" \
      existing_success_with_matching_hash
    continue
  fi

  result_tmp="$case_dir/.$case_id.result.tmp.$$"
  console_tmp="$log_dir/.$case_id.console.tmp.$$"
  env_args=(
    PRECONDITIONER_MATRIX_SOURCE=derivative_greville_mass
    COMPUTE_SOLUTION=true
    COMPUTE_UNPRECONDITIONED_SOLUTION=false
    COMPUTE_L2_ERROR=true
    COMPUTE_CONDITION_NUMBER=false
    COMPUTE_SPECTRAL_CONDITION_NUMBER=false
    COMPUTE_TRUNCATION_CERTIFICATE=false
    VERIFY_TENSOR_IDENTITY=false
    INNER_PC=gamg
    OUTER_RTOL="$outer_rtol" OUTER_ATOL="$outer_atol"
    OUTER_DTOL="$outer_dtol" OUTER_MAX_IT="$outer_max_it"
    INNER_RTOL="$inner_rtol" INNER_ATOL="$inner_atol"
    INNER_DTOL="$inner_dtol" INNER_MAX_IT="$inner_max_it"
    PETSC_OPTIONS="$petsc_options"
  )
  command=(env "${env_args[@]}" "$runner" "$ranks" "$geometry" \
    k_refine "$p" "$mesh" greville "$method" "$result_tmp")
  printf '[command]' > "$console_tmp"
  printf ' %q' "${command[@]}" >> "$console_tmp"
  printf '\n' >> "$console_tmp"
  echo "[run $visited/${#records[@]}] method=$method p=$p n=$mesh ranks=$ranks"
  if (( timeout_sec > 0 )); then
    timeout "$timeout_sec" "${command[@]}" >> "$console_tmp" 2>&1
  else
    "${command[@]}" >> "$console_tmp" 2>&1
  fi
  return_code=$?

  status=failed
  reason="driver_returned_$return_code"
  if (( return_code == 124 )); then
    status=timeout; reason=timeout
  elif (( return_code == 0 )) && is_complete "$result_tmp" "$method"; then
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
  append_summary "$case_id" "$method" "$status" "$return_code" \
    "$config_hash" "$p" "$ex" "$ey" "$side" "$result_file" \
    "$console_file" "$reason"
  if [[ "$status" != success ]]; then
    failed=$((failed + 1))
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
      "$case_id" "$method" "$p" "$ex" "$ey" "$status" \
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
