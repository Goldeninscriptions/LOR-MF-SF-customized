#!/usr/bin/env bash
set -euo pipefail

# One standard (not generalized) EPS condition-number calculation for a full
# 2D mixed-degree derivative-space mass operator.
#
# Usage:
#   run_derivative_mass_condition_2d.sh P N \
#     exact_dx|greville_dx|exact_dy|greville_dy RESULT [PETSc options...]

if (( $# < 4 )); then
  echo "Usage: $0 P N exact_dx|greville_dx|exact_dy|greville_dy RESULT [PETSc options...]" >&2
  exit 2
fi

degree=$1
elements=$2
target=$3
result_file=$4
shift 4

[[ "$degree" =~ ^[0-9]+$ ]] && (( degree >= 2 )) || {
  echo "P must be an integer >= 2" >&2; exit 2;
}
[[ "$elements" =~ ^[1-9][0-9]*$ ]] || {
  echo "N must be a positive integer" >&2; exit 2;
}
case "$target" in
  exact_dx|greville_dx|exact_dy|greville_dy) ;;
  *) echo "Unknown target: $target" >&2; exit 2 ;;
esac

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
project_dir=$(cd "$script_dir/.." && pwd)
driver=${DRIVER:-$project_dir/build/derivative_mass_condition_2d}
mpi_launcher=${MPIEXEC:-mpirun}

if [[ ! -x "$driver" ]]; then
  echo "Missing executable: $driver" >&2
  echo "Build first with: cmake --build $project_dir/build -j" >&2
  exit 3
fi

if [[ -n ${MPI_RANKS:-} ]]; then
  mpi_ranks=$MPI_RANKS
elif (( elements <= 64 )); then
  mpi_ranks=1
elif (( elements == 128 )); then
  mpi_ranks=2
elif (( elements == 256 )); then
  mpi_ranks=7
elif (( elements == 512 )); then
  mpi_ranks=27
else
  mpi_ranks=56
fi
[[ "$mpi_ranks" =~ ^[1-9][0-9]*$ ]] || {
  echo "MPI_RANKS must be a positive integer" >&2; exit 2;
}

eps_tol=${EPS_TOL:-1.0e-8}
eps_ncv=${EPS_NCV:-40}
eps_max_it=${EPS_MAX_IT:-10000}
stability_window=${EIGMIN_STABILITY_WINDOW:-100}
stability_tol=${EIGMIN_STABILITY_TOL:-5.0e-6}
stability_residual=${EIGMIN_STABILITY_RESIDUAL:-1.0e-2}
stability_min_it=${EIGMIN_STABILITY_MIN_IT:-300}

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export BLIS_NUM_THREADS=${BLIS_NUM_THREADS:-1}
export MKL_DYNAMIC=${MKL_DYNAMIC:-FALSE}

mkdir -p "$(dirname "$result_file")"
options=(
  -p "$degree" -n "$elements"
  -lx 2 -ly 1
  -spectral_target "$target"
  -eps_tol "$eps_tol"
  -eps_max_it "$eps_max_it"
  -eps_ncv "$eps_ncv"
  -eigmax_st_type shift
  -eigmin_st_type shift
  -eigmin_eps_smallest_real
  -eigmin_eps_stability_stop true
  -eigmin_eps_stability_window "$stability_window"
  -eigmin_eps_stability_tol "$stability_tol"
  -eigmin_eps_stability_residual "$stability_residual"
  -eigmin_eps_stability_min_it "$stability_min_it"
  -output "$result_file"
)

echo "[run] standard 2D EPS p=$degree n=${elements}x${elements} target=$target ranks=$mpi_ranks output=$result_file"
"$mpi_launcher" -n "$mpi_ranks" "$driver" "${options[@]}" "$@"
