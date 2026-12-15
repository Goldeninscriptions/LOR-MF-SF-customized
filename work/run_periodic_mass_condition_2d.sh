#!/usr/bin/env bash
set -euo pipefail

# Run one periodic (p,p) scalar-mass spectral experiment.
# Usage: run_periodic_mass_condition_2d.sh P N m|pm|pminv_m RESULT [options]

if (( $# < 4 )); then
  echo "Usage: $0 P N m|pm|pminv_m RESULT_FILE [driver options...]" >&2
  exit 2
fi
degree=$1
elements=$2
requested_target=$3
result_file=$4
shift 4

[[ "$degree" =~ ^[1-9][0-9]*$ ]] || {
  echo "P must be a positive integer" >&2; exit 2;
}
[[ "$elements" =~ ^[1-9][0-9]*$ ]] || {
  echo "N must be a positive integer" >&2; exit 2;
}
(( elements > degree )) || {
  echo "N must be greater than P for the current periodic basis implementation" >&2
  exit 2
}
case "$requested_target" in
  m) driver_target=mass ;;
  pm) driver_target=preconditioner ;;
  pminv_m) driver_target=preconditioned ;;
  *) echo "Target must be m, pm, or pminv_m" >&2; exit 2 ;;
esac

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
project_dir=$(cd "$script_dir/.." && pwd)
driver=${DRIVER:-$project_dir/build/periodic_mass_condition_2d}
mpi_launcher=${MPIEXEC:-mpirun}
[[ -x "$driver" ]] || {
  echo "Missing executable: $driver" >&2
  echo "Build first with: cmake --build $project_dir/build -j" >&2
  exit 3
}
newer_input=$(find "$project_dir/include" "$project_dir/src" "$project_dir/examples" \
  -type f \( -name '*.hpp' -o -name '*.cpp' \) -newer "$driver" -print -quit)
if [[ -n "$newer_input" || "$project_dir/CMakeLists.txt" -nt "$driver" || \
      "$project_dir/examples/CMakeLists.txt" -nt "$driver" ]]; then
  echo "Stale executable: $driver" >&2
  echo "Rebuild with: cmake --build $project_dir/build -j" >&2
  exit 3
fi

lx=${LX:-2}
ly=${LY:-1}
knot_profile=${KNOT_PROFILE:-uniform}
case "$knot_profile" in
  uniform|nonuniform_xy_sine) ;;
  *) echo "KNOT_PROFILE must be uniform or nonuniform_xy_sine" >&2; exit 2 ;;
esac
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
[[ "$mpi_ranks" =~ ^[1-9][0-9]*$ ]] && (( mpi_ranks <= elements )) || {
  echo "MPI_RANKS must be positive and no larger than N" >&2; exit 2;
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
read -r -a mpi_extra_args <<< "${MPIEXEC_EXTRA_ARGS:-}"
if [[ "$requested_target" == "pminv_m" ]]; then
  eigmin_transform_args=(-eigmin_st_type shift -eigmin_eps_smallest_real)
else
  eigmin_transform_args=(-eigmin_st_type sinvert -eigmin_eps_target 0 -eigmin_eps_target_magnitude)
fi
mkdir -p "$(dirname "$result_file")"
echo "[run] periodic mass p=$degree n=${elements}x${elements} target=$requested_target knot_profile=$knot_profile backend=slepc_eps_full_2d ranks=$mpi_ranks output=$result_file"
"$mpi_launcher" "${mpi_extra_args[@]}" -n "$mpi_ranks" "$driver" \
  -spectral_target "$driver_target" \
  -p "$degree" -n "$elements" \
  -knot_profile "$knot_profile" \
  -lx "$lx" -ly "$ly" \
  -eps_tol "$eps_tol" -eps_max_it "$eps_max_it" -eps_ncv "$eps_ncv" \
  -eigmax_st_type shift \
  "${eigmin_transform_args[@]}" \
  -eigmin_eps_stability_stop true \
  -eigmin_eps_stability_window "$stability_window" \
  -eigmin_eps_stability_tol "$stability_tol" \
  -eigmin_eps_stability_residual "$stability_residual" \
  -eigmin_eps_stability_min_it "$stability_min_it" \
  -output "$result_file" "$@"
