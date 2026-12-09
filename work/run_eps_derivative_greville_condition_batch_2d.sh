#!/usr/bin/env bash
set -euo pipefail

# Sequential 2D spectral batch for the derivative-space Greville-mass
# stiffness preconditioner P_DMG.
#
# For every (p,Ex,Ey), the selected targets are run as separate MPI processes:
#   1. k      : kappa(K_s), a standard Hermitian eigenproblem (optional);
#   2. p      : kappa(P_DMG), a standard Hermitian eigenproblem;
#   3. pinv_k : kappa(P_DMG^{-1} K_s), computed as K_s v=lambda P_DMG v.
# No inverse matrix is formed.  A process must exit (and release all PETSc
# matrices) before the next target starts.
#
# Default sweep (90 independent jobs) remains backward compatible:
#   p = 3,4,5,6,7; Ex=Ey = 4,8,...,1024; targets = p,pinv_k.
# Use TARGETS_LIST="k p pinv_k" for the complete K/P/P^{-1}K study.
# Useful overrides:
#   DEGREES_LIST="3 5 7" SIZES_LIST="16 32 64"
#   MESHES_LIST="8,16 16,32"       # overrides SIZES_LIST
#   TARGETS_LIST="pinv_k"          # partial rerun
#   MAX_MPI_RANKS=56 RESUME=true CONTINUE_ON_ERROR=false
#   EPS_TOL=1e-8 EPS_MAX_IT=5000 EPS_NCV=100
#   INNER_RTOL=1e-10 INNER_MAX_IT=5000
#
# This script intentionally has no background jobs.  It also holds the same
# lock as the other explicit-DMG sweep so two memory-heavy batches cannot run
# concurrently from this checkout.

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
project_dir=$(cd "$script_dir/.." && pwd)
driver=${DRIVER:-$project_dir/build/assembled_driver}
planner=${PLANNER:-$project_dir/build/case_planner}
geometry=${GEOMETRY:-$script_dir/input/square_2d.txt}
mpi_launcher=${MPIEXEC:-mpirun}

result_root=${RESULT_DIR:-$script_dir/results/eps_derivative_greville_condition_batch_2d}
console_root=${CONSOLE_DIR:-$script_dir/logs/eps_derivative_greville_condition_batch_2d}
summary_file=${SUMMARY_FILE:-$result_root/summary.tsv}
failure_file=${FAILURE_FILE:-$result_root/failures.tsv}
lock_file=${BATCH_LOCK_FILE:-$script_dir/.derivative_greville_explicit_batch.lock}

resume=${RESUME:-true}
continue_on_error=${CONTINUE_ON_ERROR:-false}
cooldown_seconds=${COOLDOWN_SECONDS:-0}
max_mpi_ranks=${MAX_MPI_RANKS:-56}

eps_tol=${EPS_TOL:-1e-8}
eps_max_it=${EPS_MAX_IT:-5000}
eps_ncv=${EPS_NCV:-100}
inner_rtol=${INNER_RTOL:-1e-10}
inner_max_it=${INNER_MAX_IT:-5000}
stability_window=${EIGMIN_STABILITY_WINDOW:-100}
stability_tol=${EIGMIN_STABILITY_TOL:-5e-6}
stability_residual=${EIGMIN_STABILITY_RESIDUAL:-1e-2}
stability_min_it=${EIGMIN_STABILITY_MIN_IT:-300}

read -r -a degrees <<< "${DEGREES_LIST:-3 4 5 6 7}"
read -r -a targets <<< "${TARGETS_LIST:-p pinv_k}"
if [[ -n ${MESHES_LIST:-} ]]; then
  read -r -a meshes <<< "$MESHES_LIST"
else
  read -r -a sizes <<< "${SIZES_LIST:-4 8 16 32 64 128 256 512 1024}"
  meshes=()
  for n in "${sizes[@]}"; do meshes+=("$n,$n"); done
fi
read -r -a extra_petsc_options <<< "${EXTRA_PETSC_OPTIONS:-}"

die() { echo "error: $*" >&2; exit 2; }
for value in "$resume" "$continue_on_error"; do
  [[ "$value" == true || "$value" == false ]] ||
    die "RESUME and CONTINUE_ON_ERROR must be true or false"
done
[[ "$cooldown_seconds" =~ ^[0-9]+([.][0-9]+)?$ ]] ||
  die "COOLDOWN_SECONDS must be nonnegative"
[[ "$max_mpi_ranks" =~ ^[1-9][0-9]*$ ]] ||
  die "MAX_MPI_RANKS must be a positive integer"
[[ -x "$driver" ]] || die "missing executable: $driver (build the project first)"
[[ -x "$planner" ]] || die "missing executable: $planner (build the project first)"
[[ -f "$geometry" ]] || die "missing geometry: $geometry"

for p in "${degrees[@]}"; do
  [[ "$p" =~ ^[2-9][0-9]*$ ]] || die "invalid degree '$p' (expected integer p>=2)"
done
for target in "${targets[@]}"; do
  [[ "$target" == k || "$target" == p || "$target" == pinv_k ]] ||
    die "invalid target '$target' (allowed: k p pinv_k)"
done
for mesh in "${meshes[@]}"; do
  [[ "$mesh" =~ ^[1-9][0-9]*,[1-9][0-9]*$ ]] ||
    die "invalid mesh '$mesh' (expected Ex,Ey)"
done

# Refuse to silently run a binary built before the new implementation.
newer_input=$(find "$project_dir/include" "$project_dir/src" \
  -type f \( -name '*.hpp' -o -name '*.cpp' \) \
  -newer "$driver" -print -quit)
if [[ -n "$newer_input" || "$project_dir/CMakeLists.txt" -nt "$driver" ]]; then
  echo "Stale executable: $driver" >&2
  echo "Rebuild with: cmake --build $project_dir/build -j" >&2
  exit 3
fi

mkdir -p "$result_root" "$console_root"
exec 9>"$lock_file"
flock -n 9 || {
  echo "Another explicit derivative-Greville batch is running: $lock_file" >&2
  exit 4
}

printf 'p\tEx\tEy\ttarget\tmpi_ranks\tfree_dofs\tnnz_K\tnnz_P\tlambda_min\tlambda_max\tcondition_number\teps_iterations_min\teps_iterations_max\teps_relative_error_min\teps_relative_error_max\tassembly_K_s\tassembly_P_s\ttime_eps_s\ttime_case_total_s\tresult_file\n' > "$summary_file"
printf 'p\tEx\tEy\ttarget\tmpi_ranks\texit_status\tconsole_file\tresult_file\n' > "$failure_file"

result_value() {
  local file=$1 key=$2
  awk -F ' = ' -v key="$key" '$1==key {print $2; exit}' "$file"
}

is_complete() {
  local file=$1 expected_target=$2
  [[ -f "$file" ]] &&
    grep -qx 'preconditioner_matrix_source = derivative_greville_mass' "$file" &&
    grep -qx "spectral_condition_target = $expected_target" "$file" &&
    grep -qx 'eigensolver_status = converged' "$file"
}

append_summary() {
  local p=$1 ex=$2 ey=$3 target=$4 file=$5
  local ranks dofs nnz_k nnz_p lmin lmax kappa imin imax emin emax tk tp teps tcase
  ranks=$(result_value "$file" mpi_ranks); ranks=${ranks:-NA}
  dofs=$(result_value "$file" total_free_dofs); dofs=${dofs:-NA}
  nnz_k=$(result_value "$file" nnz_K); nnz_k=${nnz_k:-NA}
  nnz_p=$(result_value "$file" nnz_P); nnz_p=${nnz_p:-NA}
  lmin=$(result_value "$file" lambda_min); lmin=${lmin:-NA}
  lmax=$(result_value "$file" lambda_max); lmax=${lmax:-NA}
  kappa=$(result_value "$file" eps_condition_number); kappa=${kappa:-NA}
  imin=$(result_value "$file" eps_iterations_min); imin=${imin:-NA}
  imax=$(result_value "$file" eps_iterations_max); imax=${imax:-NA}
  emin=$(result_value "$file" eps_relative_error_min); emin=${emin:-NA}
  emax=$(result_value "$file" eps_relative_error_max); emax=${emax:-NA}
  tk=$(result_value "$file" time_original_matrix_assembly_s); tk=${tk:-NA}
  tp=$(result_value "$file" time_preconditioner_matrix_construction_s); tp=${tp:-NA}
  teps=$(result_value "$file" time_spectral_eps_s); teps=${teps:-NA}
  tcase=$(result_value "$file" time_case_total_s); tcase=${tcase:-NA}
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$p" "$ex" "$ey" "$target" "$ranks" "$dofs" "$nnz_k" "$nnz_p" \
    "$lmin" "$lmax" "$kappa" "$imin" "$imax" "$emin" "$emax" \
    "$tk" "$tp" "$teps" "$tcase" "$file" >> "$summary_file"
}

plan_ranks() {
  local p=$1 mesh=$2
  "$planner" -geometry "$geometry" -refinement k_refine -p "$p" -n "$mesh" \
    --recommended-ranks-only --max-ranks "$max_mpi_ranks"
}

run_target() {
  local p=$1 mesh=$2 target=$3 ranks=$4 result_file=$5 console_file=$6
  local -a options
  options=(
    -geometry "$geometry"
    -refinement k_refine
    -p "$p"
    -n "$mesh"
    -lor_points greville
    -lor_pc left_cg_lu
    -preconditioner_side left
    -preconditioner_matrix_source derivative_greville_mass
    -compute_solution false
    -compute_unpreconditioned_solution false
    -compute_l2_error false
    -compute_condition_number false
    -compute_spectral_condition_number true
    -spectral_condition_target "$target"
    -eps_tol "$eps_tol"
    -eps_max_it "$eps_max_it"
    -eps_ncv "$eps_ncv"
    -eigmax_st_type shift
    -eigmin_eps_stability_stop true
    -eigmin_eps_stability_window "$stability_window"
    -eigmin_eps_stability_tol "$stability_tol"
    -eigmin_eps_stability_residual "$stability_residual"
    -eigmin_eps_stability_min_it "$stability_min_it"
    -output "$result_file"
  )

  if [[ "$target" == p ]]; then
    # lambda_min(P): zero-target shift-and-invert solves sparse P systems.
    # lambda_max(P) remains an ordinary largest-eigenvalue HEP.
    options+=(
      -eigmin_st_type sinvert
      -eigmin_eps_target 0
      -eigmin_eps_target_magnitude
      -eigmin_st_ksp_type cg
      -eigmin_st_ksp_rtol "$inner_rtol"
      -eigmin_st_ksp_max_it "$inner_max_it"
      -eigmin_st_ksp_error_if_not_converged true
      -eigmin_st_pc_type gamg
    )
  elif [[ "$target" == pinv_k ]]; then
    # K_s v=lambda P v: STSHIFT applies P^{-1}K_s.  Do not use SINVERT here,
    # because a zero-shift inverse transform would solve the denser K_s.
    options+=(
      -eigmin_st_type shift
      -eigmin_eps_smallest_real
      -eigmax_st_ksp_type cg
      -eigmax_st_ksp_rtol "$inner_rtol"
      -eigmax_st_ksp_max_it "$inner_max_it"
      -eigmax_st_ksp_error_if_not_converged true
      -eigmax_st_pc_type gamg
      -eigmin_st_ksp_type cg
      -eigmin_st_ksp_rtol "$inner_rtol"
      -eigmin_st_ksp_max_it "$inner_max_it"
      -eigmin_st_ksp_error_if_not_converged true
      -eigmin_st_pc_type gamg
    )
  else
    # lambda_min/max(K_s): ordinary standard Hermitian problem.  P is still
    # built by this derivative-Greville batch so source and assembly metadata
    # remain directly comparable, but EPS does not apply an inverse.
    options+=(
      -eigmin_st_type shift
      -eigmin_eps_smallest_real
    )
  fi

  "${mpi_launcher}" -n "$ranks" "$driver" \
    "${options[@]}" "${extra_petsc_options[@]}" 2>&1 | tee "$console_file"
}

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
# Retain UCX's native (fast) transport choice.  These settings only enlarge
# the shared-memory receive FIFO; an explicit user UCX_TLS is never changed.
if [[ -z ${UCX_TLS:-} ]]; then
  export UCX_MM_FIFO_SIZE=${UCX_MM_FIFO_SIZE:-4096}
  export UCX_MM_FIFO_MAX_POLL=${UCX_MM_FIFO_MAX_POLL:-64}
fi

total=$(( ${#degrees[@]} * ${#meshes[@]} * ${#targets[@]} ))
visited=0
completed=0
failed=0
for p in "${degrees[@]}"; do
  for mesh in "${meshes[@]}"; do
    IFS=, read -r ex ey <<< "$mesh"
    ranks=$(plan_ranks "$p" "$mesh")
    [[ "$ranks" =~ ^[1-9][0-9]*$ ]] || die "planner returned invalid rank count '$ranks'"
    for target in "${targets[@]}"; do
      visited=$((visited + 1))
      case_dir="$result_root/p${p}/n${ex}x${ey}"
      log_dir="$console_root/p${p}/n${ex}x${ey}"
      result_file="$case_dir/${target}.log"
      console_file="$log_dir/${target}.console.log"
      mkdir -p "$case_dir" "$log_dir"

      if [[ "$resume" == true ]] && is_complete "$result_file" "$target"; then
        echo "[skip $visited/$total] p=$p n=${ex}x${ey} target=$target ranks=$ranks"
        append_summary "$p" "$ex" "$ey" "$target" "$result_file"
        completed=$((completed + 1))
        continue
      fi

      # Remove only an incomplete output for this exact case.  The console is
      # recreated by tee; completed outputs are preserved by RESUME=true.
      if [[ -f "$result_file" ]]; then
        mv "$result_file" "$result_file.incomplete.$(date +%Y%m%d-%H%M%S).$$"
      fi
      echo "[run $visited/$total] p=$p n=${ex}x${ey} target=$target ranks=$ranks"
      status=0
      if ! run_target "$p" "$mesh" "$target" "$ranks" \
          "$result_file" "$console_file"; then
        status=$?
        # `!` normalizes the shell status, so use 1 as the portable failure
        # code; the complete PETSc/MPI diagnostic remains in console_file.
        status=1
      elif ! is_complete "$result_file" "$target"; then
        echo "Run returned zero but did not write a converged result: $result_file" >&2
        status=1
      fi

      if (( status == 0 )); then
        append_summary "$p" "$ex" "$ey" "$target" "$result_file"
        completed=$((completed + 1))
      else
        failed=$((failed + 1))
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
          "$p" "$ex" "$ey" "$target" "$ranks" "$status" \
          "$console_file" "$result_file" >> "$failure_file"
        echo "[failed] p=$p n=${ex}x${ey} target=$target; see $console_file" >&2
        if [[ "$continue_on_error" != true ]]; then
          exit "$status"
        fi
      fi

      # The previous mpirun has already exited, which is the actual memory
      # isolation.  This optional pause is only for schedulers/monitoring.
      if [[ "$cooldown_seconds" != 0 ]]; then sleep "$cooldown_seconds"; fi
    done
  done
done

echo "[done] completed=$completed failed=$failed summary=$summary_file failures=$failure_file"
(( failed == 0 ))
