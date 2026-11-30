#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./run_case.sh MPI_RANK GEOMETRY_FILE REFINEMENT P N_TUPLE LOR_POINTS LOR_PC OUTPUT_FILE \
#       [OUTER_RTOL OUTER_ATOL INNER_RTOL INNER_ATOL]
# Automatic-rank example:
#   ./run_case.sh default input/square_2d.txt k_refine 5 16,16 greville right_fgmres_cg \
#     results/p5_n16x16_right_fgmres_cg.log 1e-10 1e-10 1e-4 1e-50
# Alternative exact-LU research mode (uncomment to use as a command):
# ./run_case.sh 8 input/square_2d.txt k_refine 5 16,16 greville left_cg_lu \
#     results/p5_n16x16_left_cg_lu.log 1e-10 1e-12 1e-10 1e-10
# Optional tensor source keeps the same positional protocol:
# PRECONDITIONER_MATRIX_SOURCE=truncated_cholesky_tensor TRUNC_CHOL_K=2 \
#   COMPUTE_SPECTRAL_CONDITION_NUMBER=true ./run_case.sh 1 \
#   input/square_2d.txt k_refine 4 16,16 greville left_cg_lu results/trunc.log

if [[ $# -ne 8 && $# -ne 12 ]]; then
  echo "Usage: $0 MPI_RANK GEOMETRY_FILE REFINEMENT P N_TUPLE LOR_POINTS LOR_PC OUTPUT_FILE [OUTER_RTOL OUTER_ATOL INNER_RTOL INNER_ATOL]" >&2
  echo "MPI_RANK must be 'default' or a positive integer" >&2
  exit 2
fi

mpi_rank_setting=$1
geometry_file=$2
refinement=$3
degree=$4
element_tuple=$5
lor_points=$6
lor_pc=$7
output_file=$8
inner_pc=${INNER_PC:-jacobi}
fixed_jacobi_steps=${FIXED_JACOBI_STEPS:-4}
fixed_jacobi_omega=${FIXED_JACOBI_OMEGA:-0.6666666666666667}

# Accept either an explicit launch size or per-case automatic planning.
if [[ "$mpi_rank_setting" != "default" ]] &&
   ! [[ "$mpi_rank_setting" =~ ^[1-9][0-9]*$ ]]; then
  echo "MPI_RANK must be 'default' or a positive integer" >&2
  exit 2
fi

# Reject unknown refinement policies before starting the executable.
case "$refinement" in
  p_refine|h_refine|k_refine) ;;
  *)
    echo "REFINEMENT must be p_refine, h_refine, or k_refine" >&2
    exit 2
    ;;
esac

# Accept only the two point-set strategies implemented by LORPointSet.
case "$lor_points" in
  greville|demko) ;;
  *)
    echo "LOR_POINTS must be greville or demko" >&2
    exit 2
    ;;
esac

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
project_dir=$(cd "$script_dir/.." && pwd)
driver="$project_dir/build/assembled_driver"
planner="$project_dir/build/case_planner"

if [[ ! -x "$driver" ]]; then
  echo "Missing executable: $driver" >&2
  echo "Build it with: cd $project_dir/build && cmake ../examples && make -j" >&2
  exit 3
fi

# Refuse to mix a newly updated launcher/source tree with an older executable.
# This catches stale builds that silently ignore recently added PETSc options.
newer_build_input=$(find \
  "$project_dir/include" \
  "$project_dir/src" \
  "$project_dir/conf" \
  -type f \
  \( -name '*.hpp' -o -name '*.cpp' -o -name 'CMakeLists.txt' -o -name '*.cmake' \) \
  -newer "$driver" -print -quit)
for build_input in "$project_dir/CMakeLists.txt" \
                   "$project_dir/examples/CMakeLists.txt" \
                   "$project_dir/examples/assembled_driver.cpp"; do
  if [[ -z "$newer_build_input" && "$build_input" -nt "$driver" ]]; then
    newer_build_input=$build_input
  fi
done
if [[ -n "$newer_build_input" ]]; then
  echo "Stale executable: $driver" >&2
  echo "Newer build input: $newer_build_input" >&2
  echo "Rebuild with: cmake --build $project_dir/build -j" >&2
  exit 3
fi

# Automatic mode computes this case's exact post-refinement free-DOF count.
# MAX_MPI_RANKS optionally imposes a resource limit below detected hardware.
if [[ "$mpi_rank_setting" == "default" ]]; then
  if [[ ! -x "$planner" ]]; then
    echo "Missing executable: $planner" >&2
    echo "Build it with: cd $project_dir/build && cmake ../examples && make -j" >&2
    exit 3
  fi
  planner_command=(
    "$planner"
    -geometry "$geometry_file"
    -refinement "$refinement"
    -p "$degree"
    -n "$element_tuple"
    --recommended-ranks-only
  )
  if [[ -n ${MAX_MPI_RANKS:-} ]]; then
    planner_command+=(--max-ranks "$MAX_MPI_RANKS")
  fi
  mpi_ranks=$("${planner_command[@]}")
else
  mpi_ranks=$mpi_rank_setting
fi

mkdir -p "$(dirname "$output_file")"

# Every scheme name encodes its algebraic direction, outer Krylov method, and
# approximate-inverse implementation, so no independent side can conflict.
# Set only mode flags here; mode-specific options are appended later.
uses_inner_cg=false
uses_fixed_jacobi=false
uses_amg_only=false
case "$lor_pc" in
  left_cg_lu)
    preconditioner_side="left"
    outer_rtol="1.0e-12"
    outer_atol="1.0e-14"
    outer_dtol="1.0e8"
    ;;
  right_gmres_lu)
    preconditioner_side="right"
    outer_rtol="1.0e-10"
    outer_atol="1.0e-10"
    outer_dtol="1.0e4"
    ;;
  left_gmres_cg|right_gmres_cg|right_fgmres_cg)
    [[ "$lor_pc" == left_* ]] && preconditioner_side="left" || preconditioner_side="right"
    uses_inner_cg=true
    outer_rtol="1.0e-10"
    outer_atol="1.0e-10"
    outer_dtol="1.0e4"
    ;;
  right_fgmres_amg|right_fgmres_jacobi)
    preconditioner_side="right"
    [[ "$lor_pc" == right_fgmres_amg ]] && uses_amg_only=true
    outer_rtol="1.0e-10"
    outer_atol="1.0e-10"
    outer_dtol="1.0e4"
    ;;
  right_fgmres_fd|left_gmres_fd|left_gmres_k_fd|right_fgmres_k_fd)
    [[ "$lor_pc" == left_* ]] && preconditioner_side="left" || preconditioner_side="right"
    outer_rtol="1.0e-10"
    outer_atol="1.0e-10"
    outer_dtol="1.0e4"
    ;;
  left_gmres_amg)
    preconditioner_side="left"
    uses_amg_only=true
    outer_rtol="1.0e-10"
    outer_atol="1.0e-10"
    outer_dtol="1.0e4"
    ;;
  left_gmres_jacobi)
    preconditioner_side="left"
    outer_rtol="1.0e-10"
    outer_atol="1.0e-10"
    outer_dtol="1.0e4"
    ;;
  left_gmres_k_jacobi)
    preconditioner_side="left"
    outer_rtol="1.0e-10"
    outer_atol="1.0e-10"
    outer_dtol="1.0e4"
    ;;
  left_gmres_k_gamg|right_gmres_k_gamg)
    [[ "$lor_pc" == left_* ]] && preconditioner_side="left" || preconditioner_side="right"
    outer_rtol="1.0e-10"
    outer_atol="1.0e-10"
    outer_dtol="1.0e4"
    ;;
  left_gmres_fixed_jacobi)
    preconditioner_side="left"
    uses_fixed_jacobi=true
    outer_rtol="1.0e-10"
    outer_atol="1.0e-10"
    outer_dtol="1.0e4"
    ;;
  *)
    echo "LOR_PC must be left_cg_lu, right_gmres_lu, left_gmres_cg, right_gmres_cg, right_fgmres_cg, right_fgmres_amg, right_fgmres_jacobi, right_fgmres_fd, left_gmres_fd, left_gmres_k_fd, right_fgmres_k_fd, left_gmres_amg, left_gmres_jacobi, left_gmres_k_jacobi, left_gmres_k_gamg, right_gmres_k_gamg, or left_gmres_fixed_jacobi" >&2
    exit 2
    ;;
esac
outer_max_it="10000"
inner_rtol="1.0e-10"
inner_atol="1.0e-10"
inner_dtol="1.0e4"
inner_max_it="10000"
amg_cycles_per_apply=${AMG_CYCLES_PER_APPLY:-1}
amg_diagnostics=${AMG_DIAGNOSTICS:-false}
if [[ "$uses_amg_only" == true ]]; then
  [[ "$amg_cycles_per_apply" =~ ^[1-9][0-9]*$ ]] || {
    echo "AMG_CYCLES_PER_APPLY must be a positive integer" >&2; exit 2;
  }
  [[ "$amg_diagnostics" == true || "$amg_diagnostics" == false ]] || {
    echo "AMG_DIAGNOSTICS must be true or false" >&2; exit 2;
  }
elif [[ -n ${AMG_CYCLES_PER_APPLY+x} || -n ${AMG_DIAGNOSTICS+x} ]]; then
  echo "AMG_CYCLES_PER_APPLY/AMG_DIAGNOSTICS require right_fgmres_amg or left_gmres_amg" >&2
  exit 2
fi

# Environment overrides support batch sweeps without lengthening the stable
# positional interface; explicit trailing arguments still take precedence.
outer_rtol=${OUTER_RTOL:-$outer_rtol}
outer_atol=${OUTER_ATOL:-$outer_atol}
outer_dtol=${OUTER_DTOL:-$outer_dtol}
outer_max_it=${OUTER_MAX_IT:-$outer_max_it}
inner_rtol=${INNER_RTOL:-$inner_rtol}
inner_atol=${INNER_ATOL:-$inner_atol}
inner_dtol=${INNER_DTOL:-$inner_dtol}
inner_max_it=${INNER_MAX_IT:-$inner_max_it}

# SLEPc defaults may be overridden through environment variables without
# lengthening the positional single-case interface.
svd_tol=${SVD_TOL:-1.0e-8}
svd_max_it=${SVD_MAX_IT:-100000}
svd_ncv=${SVD_NCV:-100}
eps_tol=${EPS_TOL:-1.0e-8}
eps_max_it=${EPS_MAX_IT:-100000}
eps_ncv=${EPS_NCV:-100}

preconditioner_matrix_source=${PRECONDITIONER_MATRIX_SOURCE:-lor_q1}
trunc_chol_k=${TRUNC_CHOL_K:-auto}
compute_truncation_certificate=${COMPUTE_TRUNCATION_CERTIFICATE:-true}
verify_tensor_identity=${VERIFY_TENSOR_IDENTITY:-false}
trunc_chol_max_memory_bytes=${TRUNC_CHOL_MAX_MEMORY_BYTES:-68719476736}
trunc_chol_boundary_protection=${TRUNC_CHOL_BOUNDARY_PROTECTION:-true}
case "$preconditioner_matrix_source" in
  lor_q1|truncated_cholesky_tensor|greville_mass_tensor|derivative_greville_mass|high_order_stiffness_tensor) ;;
  *) echo "PRECONDITIONER_MATRIX_SOURCE must be lor_q1, truncated_cholesky_tensor, greville_mass_tensor, derivative_greville_mass, or high_order_stiffness_tensor" >&2; exit 2 ;;
esac
if [[ "$lor_pc" == right_fgmres_fd || "$lor_pc" == left_gmres_fd ]]; then
  if [[ "$preconditioner_matrix_source" != derivative_greville_mass ]]; then
    echo "$lor_pc requires PRECONDITIONER_MATRIX_SOURCE=derivative_greville_mass" >&2
    exit 2
  fi
fi
if [[ ( "$lor_pc" == left_gmres_k_fd || "$lor_pc" == right_fgmres_k_fd ) &&
      "$preconditioner_matrix_source" != high_order_stiffness_tensor ]]; then
  echo "$lor_pc requires PRECONDITIONER_MATRIX_SOURCE=high_order_stiffness_tensor" >&2
  exit 2
fi
if [[ "$trunc_chol_k" != auto ]] && ! [[ "$trunc_chol_k" =~ ^[0-9]+$ ]]; then
  echo "TRUNC_CHOL_K must be auto or a nonnegative integer" >&2
  exit 2
fi
if ! [[ "$trunc_chol_max_memory_bytes" =~ ^[0-9]+([.][0-9]+)?$ ]] ||
   [[ "$trunc_chol_max_memory_bytes" == 0 ]]; then
  echo "TRUNC_CHOL_MAX_MEMORY_BYTES must be positive" >&2
  exit 2
fi
if [[ "$preconditioner_matrix_source" == truncated_cholesky_tensor ]]; then
  effective_trunc_chol_k=$trunc_chol_k
  [[ "$effective_trunc_chol_k" == auto ]] && effective_trunc_chol_k=$(( (degree + 1) / 2 ))
  if (( degree <= 1 || effective_trunc_chol_k >= degree - 1 )); then
    echo "Invalid truncated-Cholesky case: p=$degree requested_k=$trunc_chol_k effective_k=$effective_trunc_chol_k must satisfy k < p-1" >&2
    exit 2
  fi
fi

# Independent experiment features. Environment variables make the single-case
# launcher configurable without lengthening its positional interface.
compute_solution=${COMPUTE_SOLUTION:-true}
compute_unpreconditioned_solution=${COMPUTE_UNPRECONDITIONED_SOLUTION:-true}
compute_l2_error=${COMPUTE_L2_ERROR:-true}
compute_condition_number=${COMPUTE_CONDITION_NUMBER:-false}
compute_spectral_condition_number=${COMPUTE_SPECTRAL_CONDITION_NUMBER:-false}
spectral_condition_target=${SPECTRAL_CONDITION_TARGET:-pinv_k}
case "$spectral_condition_target" in
  k|p|pinv_k) ;;
  *) echo "SPECTRAL_CONDITION_TARGET must be k, p, or pinv_k" >&2; exit 2 ;;
esac
for feature_value in \
  "$compute_solution" "$compute_l2_error" "$compute_condition_number" \
  "$compute_spectral_condition_number" "$compute_truncation_certificate" \
  "$compute_unpreconditioned_solution" "$trunc_chol_boundary_protection"; do
  if [[ "$feature_value" != "true" && "$feature_value" != "false" ]]; then
    echo "COMPUTE_* feature switches must be true or false" >&2
    exit 2
  fi
done
if [[ "$verify_tensor_identity" != true && "$verify_tensor_identity" != false ]]; then
  echo "VERIFY_TENSOR_IDENTITY must be true or false" >&2
  exit 2
fi
if [[ "$compute_l2_error" == "true" && "$compute_solution" != "true" ]]; then
  echo "COMPUTE_L2_ERROR=true requires COMPUTE_SOLUTION=true" >&2
  exit 2
fi
if [[ "$compute_condition_number" == "true" &&
      ( "$lor_pc" == "left_gmres_k_gamg" ||
        "$lor_pc" == "right_gmres_k_gamg" ) ]]; then
  echo "COMPUTE_CONDITION_NUMBER=true is not supported for K-GAMG modes" >&2
  exit 2
fi

# Explicit command-line residuals belong only to nested-CG configurations.
if [[ $# -eq 12 ]]; then
  if [[ "$uses_inner_cg" != true ]]; then
    echo "Trailing INNER_RTOL/INNER_ATOL arguments require a *_cg LOR_PC" >&2
    exit 2
  fi
  outer_rtol=$9
  outer_atol=${10}
  inner_rtol=${11}
  inner_atol=${12}
fi

common_options=(
  -geometry "$geometry_file"
  -refinement "$refinement"
  -p "$degree"
  -n "$element_tuple"
  -lor_points "$lor_points"
  -lor_pc "$lor_pc"
  -preconditioner_side "$preconditioner_side"
  -preconditioner_matrix_source "$preconditioner_matrix_source"
  -trunc_chol_k "$trunc_chol_k"
  -compute_truncation_certificate "$compute_truncation_certificate"
  -verify_tensor_identity "$verify_tensor_identity"
  -trunc_chol_max_memory_bytes "$trunc_chol_max_memory_bytes"
  -trunc_chol_boundary_protection "$trunc_chol_boundary_protection"
  -compute_solution "$compute_solution"
  -compute_unpreconditioned_solution "$compute_unpreconditioned_solution"
  -compute_l2_error "$compute_l2_error"
  -compute_condition_number "$compute_condition_number"
  -compute_spectral_condition_number "$compute_spectral_condition_number"
  -spectral_condition_target "$spectral_condition_target"
  -outer_rtol "$outer_rtol"
  -outer_atol "$outer_atol"
  -outer_dtol "$outer_dtol"
  -outer_max_it "$outer_max_it"
  -svd_tol "$svd_tol"
  -svd_max_it "$svd_max_it"
  -svd_ncv "$svd_ncv"
  -eps_tol "$eps_tol"
  -eps_max_it "$eps_max_it"
  -eps_ncv "$eps_ncv"
  -output "$output_file"
)

if [[ "$uses_inner_cg" == true ]]; then
  if [[ "$inner_pc" != "jacobi" && "$inner_pc" != "gamg" ]]; then
    echo "INNER_PC must be jacobi or gamg for a *_cg LOR_PC" >&2
    exit 2
  fi
  common_options+=(
    -inner_pc "$inner_pc"
    -inner_rtol "$inner_rtol"
    -inner_atol "$inner_atol"
    -inner_dtol "$inner_dtol"
    -inner_max_it "$inner_max_it"
  )
elif [[ "$uses_fixed_jacobi" == true ]]; then
  common_options+=(
    -fixed_jacobi_steps "$fixed_jacobi_steps"
    -fixed_jacobi_omega "$fixed_jacobi_omega"
  )
elif [[ "$uses_amg_only" == true ]]; then
  common_options+=(
    -amg_cycles_per_apply "$amg_cycles_per_apply"
    -amg_diagnostics "$amg_diagnostics"
  )
fi

# Keep threaded numerical libraries from competing with the MPI ranks. Users
# can still override MPIEXEC when their cluster exposes another launcher name.
export OMP_NUM_THREADS=1
mpi_launcher=${MPIEXEC:-mpirun}
scheme_log=""
if [[ "$uses_inner_cg" == true ]]; then
  scheme_log=" inner_pc=$inner_pc inner_rtol=$inner_rtol inner_atol=$inner_atol inner_max_it=$inner_max_it"
elif [[ "$uses_fixed_jacobi" == true ]]; then
  scheme_log=" fixed_jacobi_steps=$fixed_jacobi_steps fixed_jacobi_omega=$fixed_jacobi_omega"
elif [[ "$uses_amg_only" == true ]]; then
  scheme_log=" amg_cycles_per_apply=$amg_cycles_per_apply amg_diagnostics=$amg_diagnostics"
fi
echo "[run] mpi_ranks=$mpi_ranks refinement=$refinement requested_p=$degree requested_n=($element_tuple) point_set=$lor_points lor_pc=$lor_pc preconditioner_side=$preconditioner_side matrix_source=$preconditioner_matrix_source spectral_target=$spectral_condition_target trunc_k=$trunc_chol_k boundary_protection=$trunc_chol_boundary_protection verify_tensor=$verify_tensor_identity memory_limit_bytes=$trunc_chol_max_memory_bytes certificate=$compute_truncation_certificate${scheme_log} solve=$compute_solution unpreconditioned_baseline=$compute_unpreconditioned_solution L2=$compute_l2_error condition_svd=$compute_condition_number condition_eps=$compute_spectral_condition_number outer_rtol=$outer_rtol outer_atol=$outer_atol outer_dtol=$outer_dtol outer_max_it=$outer_max_it svd_tol=$svd_tol svd_max_it=$svd_max_it svd_ncv=$svd_ncv eps_tol=$eps_tol eps_max_it=$eps_max_it eps_ncv=$eps_ncv"
"$mpi_launcher" -n "$mpi_ranks" "$driver" "${common_options[@]}"
