#!/usr/bin/env bash
set -uo pipefail

# Serial 2D solve sweep for the derivative-Greville stiffness preconditioner.
#
# For every (p,n), all ten methods use the same planner-selected MPI rank count
# and fixed stopping tolerances.  Jobs are never backgrounded: one mpirun must
# finish and release K/P/AMG storage before the next method starts.
#
# Methods:
#   left_p_amg_once       left GMRES, one GAMG PCApply(P), no inner CG
#   left_p_jacobi_once    left GMRES, one diag(P)^-1 apply, no inner CG
#   left_p_cg_amg         left GMRES, tolerance-driven CG(P)+GAMG
#   left_p_cg_jacobi      left GMRES, tolerance-driven CG(P)+Jacobi
#   right_p_amg_once      right FGMRES, one GAMG PCApply(P), no inner CG
#   right_p_jacobi_once   right FGMRES, one diag(P)^-1 apply, no inner CG
#   right_p_cg_amg        right FGMRES, tolerance-driven CG(P)+GAMG
#   right_p_cg_jacobi     right FGMRES, tolerance-driven CG(P)+Jacobi
#   direct_k_gamg         left GMRES with PCGAMG built directly from K
#   direct_k_jacobi       left GMRES with PCJACOBI built directly from K
#
# "Direct/free" K methods mean that outer GMRES iterates to its tolerance; a
# GAMG/Jacobi PC is still applied once per outer PC request.  They do not build
# the new P and do not contain a nested Krylov solver.
#
# Safe workflow:
#   BATCH_DRY_RUN=1 ./work/run_dmg_ten_method_solve_batch_2d.sh
#   BATCH_DRY_RUN=0 ./work/run_dmg_ten_method_solve_batch_2d.sh
#
# Existing result files with matching p,n,ranks, method, matrix source, and all
# active tolerances are copied into this run and marked "reused".  Set
# REUSE_EXISTING_RESULTS=0 to disable this.  L2 error never changes acceptance
# or tolerances; every converged result is recorded exactly as produced.

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
project_dir=$(cd "$script_dir/.." && pwd)
runner="$script_dir/run_case.sh"
planner=${PLANNER:-$project_dir/build/case_planner}
driver=${DRIVER:-$project_dir/build/assembled_driver}
geometry=${GEOMETRY:-$script_dir/input/square_2d.txt}

read -r -a degrees <<< "${DEGREES_LIST:-3 4 5 6 7}"
read -r -a sizes <<< "${SIZES_LIST:-4 8 16 32 64 128 256 512 1024}"
methods=(
  left_p_amg_once
  left_p_jacobi_once
  left_p_cg_amg
  left_p_cg_jacobi
  right_p_amg_once
  right_p_jacobi_once
  right_p_cg_amg
  right_p_cg_jacobi
  direct_k_gamg
  direct_k_jacobi
)

# These controls are deliberately constants, not environment overrides.  The
# whole comparison therefore uses one stopping policy and can reuse the prior
# derivative-Greville/direct-K batches that used the same policy.
outer_rtol=1e-8
outer_atol=1e-12
outer_dtol=1e4
outer_max_it=10000
inner_rtol=1e-3
inner_atol=1e-14
inner_dtol=1e4
inner_max_it=10000
gamg_threshold=0.0
gamg_smooth_steps=1

run_id=${RUN_ID:-dmg-p3-p7-n4-n1024-ten-method-fixed-tolerances}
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
reuse_existing=${REUSE_EXISTING_RESULTS:-1}
timeout_sec=${TIMEOUT_SEC:-0}
cooldown_seconds=${COOLDOWN_SECONDS:-0}
max_mpi_ranks=${MAX_MPI_RANKS:-56}
extra_petsc_options=${EXTRA_PETSC_OPTIONS:-}

die() { echo "error: $*" >&2; exit 2; }
for value in "$dry_run" "$resume" "$fail_fast" "$reuse_existing"; do
  [[ "$value" == 0 || "$value" == 1 ]] ||
    die "BATCH_DRY_RUN, RESUME, FAIL_FAST, and REUSE_EXISTING_RESULTS must be 0 or 1"
done
[[ "$timeout_sec" =~ ^[0-9]+$ ]] || die "TIMEOUT_SEC must be a nonnegative integer"
[[ "$cooldown_seconds" =~ ^[0-9]+([.][0-9]+)?$ ]] ||
  die "COOLDOWN_SECONDS must be nonnegative"
[[ "$max_mpi_ranks" =~ ^[1-9][0-9]*$ ]] ||
  die "MAX_MPI_RANKS must be a positive integer"
for p in "${degrees[@]}"; do
  [[ "$p" =~ ^[2-9][0-9]*$ ]] || die "invalid degree '$p'"
done
for n in "${sizes[@]}"; do
  [[ "$n" =~ ^[1-9][0-9]*$ ]] || die "invalid size '$n'"
done
[[ -x "$runner" ]] || die "missing runner: $runner"
[[ -x "$planner" ]] || die "missing planner: $planner"
[[ -x "$driver" ]] || die "missing driver: $driver"
[[ -f "$geometry" ]] || die "missing geometry: $geometry"
if (( timeout_sec > 0 )) && ! command -v timeout >/dev/null 2>&1; then
  die "TIMEOUT_SEC requires the timeout command"
fi

newer_input=$(find "$project_dir/include" "$project_dir/src" \
  -type f \( -name '*.hpp' -o -name '*.cpp' \) \
  -newer "$driver" -print -quit)
if [[ -n "$newer_input" || "$project_dir/CMakeLists.txt" -nt "$driver" ]]; then
  echo "Stale executable: $driver" >&2
  echo "Rebuild with: cmake --build $project_dir/build -j" >&2
  exit 3
fi

hash_text() {
  printf '%s' "$1" | sha256sum | awk '{print substr($1,1,16)}'
}

method_metadata() {
  local method=$1
  case "$method" in
    left_p_amg_once)      printf 'left_gmres_amg\tderivative_greville_mass\tleft\tgmres\tamg_once\tnone' ;;
    left_p_jacobi_once)   printf 'left_gmres_jacobi\tderivative_greville_mass\tleft\tgmres\tjacobi_once\tnone' ;;
    left_p_cg_amg)        printf 'left_gmres_cg\tderivative_greville_mass\tleft\tgmres\tcg\tgamg' ;;
    left_p_cg_jacobi)     printf 'left_gmres_cg\tderivative_greville_mass\tleft\tgmres\tcg\tjacobi' ;;
    right_p_amg_once)     printf 'right_fgmres_amg\tderivative_greville_mass\tright\tfgmres\tamg_once\tnone' ;;
    right_p_jacobi_once)  printf 'right_fgmres_jacobi\tderivative_greville_mass\tright\tfgmres\tjacobi_once\tnone' ;;
    right_p_cg_amg)       printf 'right_fgmres_cg\tderivative_greville_mass\tright\tfgmres\tcg\tgamg' ;;
    right_p_cg_jacobi)    printf 'right_fgmres_cg\tderivative_greville_mass\tright\tfgmres\tcg\tjacobi' ;;
    direct_k_gamg)        printf 'left_gmres_k_gamg\tlor_q1\tleft\tgmres\tdirect_k_gamg\tnone' ;;
    direct_k_jacobi)      printf 'left_gmres_k_jacobi\tlor_q1\tleft\tgmres\tdirect_k_jacobi\tnone' ;;
    *) die "unknown method '$method'" ;;
  esac
}

result_value() {
  awk -F ' = ' -v key="$2" '$1 == key {print $2; exit}' "$1" 2>/dev/null
}
value_or_na() {
  local value
  value=$(result_value "$1" "$2")
  printf '%s' "${value:-NA}"
}

# Match numerical fields by value rather than spelling (1e-8 versus the
# scientific notation emitted by C++).  Method-specific inactive controls are
# intentionally ignored.
result_matches() {
  local file=$1 method=$2 p=$3 n=$4 ranks=$5
  local lor_mode source side outer_ksp application inner_pc
  IFS=$'\t' read -r lor_mode source side outer_ksp application inner_pc \
    <<< "$(method_metadata "$method")"
  [[ -s "$file" ]] || return 1
  awk -F ' = ' \
    -v mode="$lor_mode" -v source="$source" -v p="$p" -v n="$n" \
    -v ranks="$ranks" -v ort="$outer_rtol" -v oat="$outer_atol" \
    -v odt="$outer_dtol" -v omi="$outer_max_it" \
    -v inner="$inner_pc" -v irt="$inner_rtol" -v iat="$inner_atol" \
    -v idt="$inner_dtol" -v imi="$inner_max_it" \
    -v application="$application" '
      $1=="lor_pc" {m=$2}
      $1=="preconditioner_matrix_source" {s=$2}
      $1=="p" {degree=$2+0}
      $1=="n" {mesh=$2; gsub(/[() ]/,"",mesh); split(mesh,a,",")}
      $1=="mpi_ranks" {nr=$2+0}
      $1=="outer_rtol" {xort=$2+0}
      $1=="outer_atol" {xoat=$2+0}
      $1=="outer_dtol" {xodt=$2+0}
      $1=="outer_max_it" {xomi=$2+0}
      $1=="inner_pc" {ipc=$2}
      $1=="inner_rtol" {xirt=$2+0}
      $1=="inner_atol" {xiat=$2+0}
      $1=="inner_dtol" {xidt=$2+0}
      $1=="inner_max_it" {ximi=$2+0}
      $1=="amg_cycles_per_apply" {cycles=$2+0}
      $1=="assembled(K_LOR)" {assembled_p=$2}
      $1=="ksp_reason" {reason=$2+0}
      $1=="relative_true_residual" {have_res=1}
      $1=="l2_error" {have_l2=1}
      END {
        ok=(m==mode && s==source && degree==p && a[1]==n && a[2]==n &&
            nr==ranks && xort==ort && xoat==oat && xodt==odt && xomi==omi &&
            reason>0 && have_res && have_l2)
        if (inner!="none")
          ok=ok && ipc==inner && xirt==irt && xiat==iat && xidt==idt && ximi==imi
        if (application=="amg_once") ok=ok && cycles==1
        if (application ~ /^direct_k_/) ok=ok && assembled_p=="false"
        exit(ok ? 0 : 1)
      }' "$file"
}

mkdir -p "$case_dir" "$log_dir" "$status_dir"
manifest_header='case_id\tmethod\tlor_pc\tp\tEx\tEy\tmpi_ranks\tmatrix_source\tside\touter_ksp\tapplication\tinner_pc\touter_rtol\touter_atol\touter_dtol\touter_max_it\tinner_rtol\tinner_atol\tinner_dtol\tinner_max_it\tgamg_threshold\tgamg_smooth_steps\tconfig_hash\tresult_file\tconsole_file'
summary_header='case_id\tmethod\tstatus\treturn_code\tp\tEx\tEy\tmpi_ranks\tmatrix_source\tside\touter_ksp\tapplication\tinner_pc\touter_rtol\touter_atol\tinner_rtol\tinner_atol\tfree_dofs\tnnz_K\tnnz_P\tT_K_assembly_s\tT_P_construction_s\tT_PC_setup_s\tT_outer_setup_s\tT_outer_solve_s\tT_outer_solve_h\tT_PC_apply_s\tT_inner_average_s\tT_L2_s\tT_total_s\tT_total_h\tN_outer\tN_PC_apply\tN_inner_total\tN_inner_average\tN_inner_maximum\tN_inner_failed\tinner_last_reason\touter_reason\tabsolute_true_residual\trelative_true_residual\tL2_error\tresult_file\tconsole_file\treused_from\treason'
printf '%b\n' "$manifest_header" > "$manifest"
printf '%b\n' "$summary_header" > "$summary"
printf 'case_id\tmethod\tp\tEx\tEy\tmpi_ranks\tstatus\treturn_code\treason\tconsole_file\n' > "$failures"

declare -a records=()
total_discretizations=$(( ${#degrees[@]} * ${#sizes[@]} ))
planned_discretizations=0
for p in "${degrees[@]}"; do
  for n in "${sizes[@]}"; do
    planned_discretizations=$((planned_discretizations + 1))
    mesh="$n,$n"
    ranks=$("$planner" -geometry "$geometry" -refinement k_refine \
      -p "$p" -n "$mesh" --recommended-ranks-only \
      --max-ranks "$max_mpi_ranks")
    [[ "$ranks" =~ ^[1-9][0-9]*$ ]] ||
      die "planner returned '$ranks' for p=$p n=$mesh"
    echo "[plan $planned_discretizations/$total_discretizations] p=$p n=$mesh ranks=$ranks (10 methods)"
    for method in "${methods[@]}"; do
      IFS=$'\t' read -r lor_mode source side outer_ksp application inner_pc \
        <<< "$(method_metadata "$method")"
      config="method=$method;mode=$lor_mode;source=$source;p=$p;n=$mesh;ranks=$ranks;outer=$outer_rtol,$outer_atol,$outer_dtol,$outer_max_it;inner=$inner_pc,$inner_rtol,$inner_atol,$inner_dtol,$inner_max_it;gamg=$gamg_threshold,$gamg_smooth_steps"
      config_hash=$(hash_text "$config")
      case_id="${method}_p${p}_n${n}-${n}_${config_hash}"
      result_file="$case_dir/$case_id.result.log"
      console_file="$log_dir/$case_id.console.log"
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$case_id" "$method" "$lor_mode" "$p" "$n" "$n" "$ranks" \
        "$source" "$side" "$outer_ksp" "$application" "$inner_pc" \
        "$outer_rtol" "$outer_atol" "$outer_dtol" "$outer_max_it" \
        "$inner_rtol" "$inner_atol" "$inner_dtol" "$inner_max_it" \
        "$gamg_threshold" "$gamg_smooth_steps" "$config_hash" \
        "$result_file" "$console_file" >> "$manifest"
      records+=("$case_id|$method|$p|$n|$ranks|$config_hash|$result_file|$console_file")
    done
  done
done

echo "Planned ${#records[@]} jobs (${#degrees[@]} degrees x ${#sizes[@]} meshes x ${#methods[@]} methods)."
echo "Manifest: $manifest"
echo "Fixed outer tolerances: rtol=$outer_rtol atol=$outer_atol dtol=$outer_dtol max_it=$outer_max_it"
echo "Fixed inner-CG tolerances: rtol=$inner_rtol atol=$inner_atol dtol=$inner_dtol max_it=$inner_max_it"
if (( dry_run == 1 )); then
  echo "Dry run only. Review the manifest, then set BATCH_DRY_RUN=0."
  exit 0
fi

lock_file=${BATCH_LOCK_FILE:-$script_dir/.dmg_ten_method_solve_batch.lock}
exec 9>"$lock_file"
flock -n 9 || { echo "Another ten-method solve batch is running" >&2; exit 4; }

# Index every old result at most once.  A naive per-job scan would reread the
# whole results tree 450 times and make restart planning unnecessarily slow.
declare -A reuse_index=()
if (( reuse_existing == 1 )); then
  indexed_candidates=0
  scanned_candidates=0
  while IFS= read -r -d '' candidate; do
    [[ "$candidate" == "$run_root"/* ]] && continue
    scanned_candidates=$((scanned_candidates + 1))
    if (( scanned_candidates == 1 || scanned_candidates % 100 == 0 )); then
      echo "[reuse-index] scanned=$scanned_candidates matching=$indexed_candidates unique=${#reuse_index[@]}"
    fi
    metadata=$(awk -F ' = ' '
      $1=="lor_pc" {mode=$2}
      $1=="preconditioner_matrix_source" {source=$2}
      $1=="p" {p=$2+0}
      $1=="n" {mesh=$2; gsub(/[() ]/,"",mesh); split(mesh,a,",")}
      $1=="mpi_ranks" {ranks=$2+0}
      $1=="inner_pc" {inner=$2}
      $1=="assembled(K_LOR)" {assembled=$2}
      END {
        if (inner=="") inner="none"
        printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n", mode,source,p,a[1],ranks,inner,assembled
      }
    ' "$candidate")
    IFS=$'\t' read -r candidate_mode candidate_source candidate_p \
      candidate_n candidate_ranks candidate_inner candidate_assembled \
      <<< "$metadata"
    candidate_method=""
    if [[ "$candidate_source" == derivative_greville_mass ]]; then
      case "$candidate_mode:$candidate_inner" in
        left_gmres_amg:*) candidate_method=left_p_amg_once ;;
        left_gmres_jacobi:*) candidate_method=left_p_jacobi_once ;;
        left_gmres_cg:gamg) candidate_method=left_p_cg_amg ;;
        left_gmres_cg:jacobi) candidate_method=left_p_cg_jacobi ;;
        right_fgmres_amg:*) candidate_method=right_p_amg_once ;;
        right_fgmres_jacobi:*) candidate_method=right_p_jacobi_once ;;
        right_fgmres_cg:gamg) candidate_method=right_p_cg_amg ;;
        right_fgmres_cg:jacobi) candidate_method=right_p_cg_jacobi ;;
      esac
    elif [[ "$candidate_assembled" == false ]]; then
      case "$candidate_mode" in
        left_gmres_k_gamg) candidate_method=direct_k_gamg ;;
        left_gmres_k_jacobi) candidate_method=direct_k_jacobi ;;
      esac
    fi
    [[ -n "$candidate_method" ]] || continue
    if result_matches "$candidate" "$candidate_method" "$candidate_p" \
        "$candidate_n" "$candidate_ranks"; then
      reuse_key="$candidate_method|$candidate_p|$candidate_n|$candidate_ranks"
      [[ -n ${reuse_index[$reuse_key]+x} ]] || reuse_index[$reuse_key]=$candidate
      indexed_candidates=$((indexed_candidates + 1))
    fi
  done < <(find "$script_dir/results" -type f -name '*.result.log' -print0)
  echo "[reuse-index] complete: scanned=$scanned_candidates matching=$indexed_candidates unique=${#reuse_index[@]}"
fi

append_summary() {
  local case_id=$1 method=$2 status=$3 return_code=$4 p=$5 n=$6 ranks=$7
  local result_file=$8 console_file=$9 reused_from=${10} reason=${11}
  local lor_mode source side outer_ksp application inner_pc
  IFS=$'\t' read -r lor_mode source side outer_ksp application inner_pc \
    <<< "$(method_metadata "$method")"
  local input=$result_file
  [[ -s "$input" ]] || input=/dev/null
  local dofs nnz_k nnz_p t_k t_p t_pc_setup t_setup t_solve solve_h
  local t_apply t_inner_avg t_l2 t_total total_h n_outer n_apply n_inner
  local n_inner_avg n_inner_max n_failed inner_reason outer_reason abs_res rel_res l2
  dofs=$(value_or_na "$input" total_free_dofs)
  nnz_k=$(value_or_na "$input" nnz_K)
  nnz_p=$(value_or_na "$input" nnz_P)
  t_k=$(value_or_na "$input" time_original_matrix_assembly_s)
  t_p=$(value_or_na "$input" time_preconditioner_matrix_construction_s)
  t_pc_setup=$(value_or_na "$input" time_pc_ksp_setup_s)
  t_setup=$(value_or_na "$input" "setup_time_seconds($lor_mode)")
  t_solve=$(value_or_na "$input" time_outer_solve_s)
  t_apply=$(value_or_na "$input" time_pc_apply_total_s)
  t_inner_avg=$(value_or_na "$input" "inner_solve_time_average_seconds($lor_mode)")
  t_l2=$(value_or_na "$input" time_l2_error_s)
  t_total=$(value_or_na "$input" time_case_total_s)
  solve_h=NA; total_h=NA
  [[ "$t_solve" != NA ]] && solve_h=$(awk -v x="$t_solve" 'BEGIN{printf "%.16e",x/3600}')
  [[ "$t_total" != NA ]] && total_h=$(awk -v x="$t_total" 'BEGIN{printf "%.16e",x/3600}')
  n_outer=$(value_or_na "$input" outer_iterations)
  n_apply=$(value_or_na "$input" pc_applications)
  n_inner=$(value_or_na "$input" inner_iterations_total)
  n_inner_avg=$(value_or_na "$input" "inner_iterations_average($lor_mode)")
  n_inner_max=$(value_or_na "$input" "inner_iterations_maximum($lor_mode)")
  n_failed=$(value_or_na "$input" "inner_failed_applications($lor_mode)")
  inner_reason=$(value_or_na "$input" "inner_last_reason($lor_mode)")
  outer_reason=$(value_or_na "$input" ksp_reason)
  abs_res=$(value_or_na "$input" "residual($lor_mode)")
  rel_res=$(value_or_na "$input" relative_true_residual)
  l2=$(value_or_na "$input" l2_error)
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$case_id" "$method" "$status" "$return_code" "$p" "$n" "$n" \
    "$ranks" "$source" "$side" "$outer_ksp" "$application" "$inner_pc" \
    "$outer_rtol" "$outer_atol" "$inner_rtol" "$inner_atol" "$dofs" \
    "$nnz_k" "$nnz_p" "$t_k" "$t_p" "$t_pc_setup" "$t_setup" \
    "$t_solve" "$solve_h" "$t_apply" "$t_inner_avg" "$t_l2" "$t_total" \
    "$total_h" "$n_outer" "$n_apply" "$n_inner" "$n_inner_avg" \
    "$n_inner_max" "$n_failed" "$inner_reason" "$outer_reason" "$abs_res" \
    "$rel_res" "$l2" "$result_file" "$console_file" "$reused_from" \
    "$reason" >> "$summary"
}

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
if [[ -z ${UCX_TLS:-} ]]; then
  export UCX_MM_FIFO_SIZE=${UCX_MM_FIFO_SIZE:-4096}
  export UCX_MM_FIFO_MAX_POLL=${UCX_MM_FIFO_MAX_POLL:-64}
fi

failed=0
visited=0
reused=0
resumed=0
executed=0
for record in "${records[@]}"; do
  visited=$((visited + 1))
  IFS='|' read -r case_id method p n ranks config_hash result_file console_file <<< "$record"
  success_marker="$status_dir/$case_id.success"

  if (( resume == 1 )) && result_matches "$result_file" "$method" "$p" "$n" "$ranks"; then
    resumed=$((resumed + 1))
    echo "[resume $visited/${#records[@]}] $case_id"
    append_summary "$case_id" "$method" resumed 0 "$p" "$n" "$ranks" \
      "$result_file" "$console_file" "$(value_or_na "$success_marker" reused_from)" \
      existing_matching_result
    continue
  fi

  reused_from=""
  if (( reuse_existing == 1 )); then
    reuse_key="$method|$p|$n|$ranks"
    reused_from=${reuse_index[$reuse_key]:-}
  fi
  if [[ -n "$reused_from" ]]; then
    reused=$((reused + 1))
    cp -p "$reused_from" "$result_file"
    printf 'config_hash = %s\nreused_from = %s\n' \
      "$config_hash" "$reused_from" > "$success_marker"
    echo "[reuse $visited/${#records[@]}] $case_id <- $reused_from"
    append_summary "$case_id" "$method" reused 0 "$p" "$n" "$ranks" \
      "$result_file" NA "$reused_from" matching_prior_result
    continue
  fi

  IFS=$'\t' read -r lor_mode source side outer_ksp application inner_pc \
    <<< "$(method_metadata "$method")"
  result_tmp="$case_dir/.$case_id.result.tmp.$$"
  console_tmp="$log_dir/.$case_id.console.tmp.$$"
  env_args=(
    PRECONDITIONER_MATRIX_SOURCE="$source"
    COMPUTE_SOLUTION=true COMPUTE_UNPRECONDITIONED_SOLUTION=false
    COMPUTE_L2_ERROR=true COMPUTE_CONDITION_NUMBER=false
    COMPUTE_SPECTRAL_CONDITION_NUMBER=false
    COMPUTE_TRUNCATION_CERTIFICATE=false VERIFY_TENSOR_IDENTITY=false
    OUTER_RTOL="$outer_rtol" OUTER_ATOL="$outer_atol"
    OUTER_DTOL="$outer_dtol" OUTER_MAX_IT="$outer_max_it"
  )
  petsc_options="$extra_petsc_options"
  if [[ "$application" == cg ]]; then
    env_args+=(
      INNER_PC="$inner_pc"
      INNER_RTOL="$inner_rtol" INNER_ATOL="$inner_atol"
      INNER_DTOL="$inner_dtol" INNER_MAX_IT="$inner_max_it"
    )
    if [[ "$inner_pc" == gamg ]]; then
      petsc_options="-inner_pc_gamg_threshold $gamg_threshold -inner_mg_levels_ksp_max_it $gamg_smooth_steps $petsc_options"
    fi
  elif [[ "$application" == amg_once ]]; then
    env_args+=(AMG_CYCLES_PER_APPLY=1 AMG_DIAGNOSTICS=false)
    petsc_options="-inner_pc_gamg_threshold $gamg_threshold -inner_mg_levels_ksp_max_it $gamg_smooth_steps $petsc_options"
  elif [[ "$application" == direct_k_gamg ]]; then
    petsc_options="-pc_gamg_threshold $gamg_threshold -mg_levels_ksp_max_it $gamg_smooth_steps $petsc_options"
  fi
  [[ -z "${petsc_options// }" ]] || env_args+=(PETSC_OPTIONS="$petsc_options")

  command=(env "${env_args[@]}" "$runner" "$ranks" "$geometry" \
    k_refine "$p" "$n,$n" greville "$lor_mode" "$result_tmp")
  printf '[command]' > "$console_tmp"
  printf ' %q' "${command[@]}" >> "$console_tmp"
  printf '\n' >> "$console_tmp"
  echo "[run $visited/${#records[@]}] method=$method p=$p n=$n ranks=$ranks"
  executed=$((executed + 1))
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
  elif (( return_code == 0 )) && result_matches "$result_tmp" "$method" "$p" "$n" "$ranks"; then
    status=success; reason=completed
  elif (( return_code == 0 )); then
    reason=incomplete_or_mismatched_result
  fi
  mv "$console_tmp" "$console_file"
  if [[ "$status" == success ]]; then
    mv "$result_tmp" "$result_file"
    printf 'config_hash = %s\n' "$config_hash" > "$success_marker"
  else
    failed=$((failed + 1))
    [[ -e "$result_tmp" ]] && mv "$result_tmp" "$result_file.partial"
    rm -f "$success_marker"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
      "$case_id" "$method" "$p" "$n" "$n" "$ranks" "$status" \
      "$return_code" "$reason" "$console_file" >> "$failures"
  fi
  append_summary "$case_id" "$method" "$status" "$return_code" "$p" "$n" \
    "$ranks" "$result_file" "$console_file" NA "$reason"
  if [[ "$status" != success && "$fail_fast" == 1 ]]; then
    echo "Stopping after failure: $case_id" >&2
    exit 1
  fi
  if [[ "$cooldown_seconds" != 0 ]]; then sleep "$cooldown_seconds"; fi
done

echo "Completed: total=${#records[@]} executed=$executed reused=$reused resumed=$resumed failed=$failed"
echo "Summary: $summary"
echo "Failures: $failures"
(( failed == 0 ))
