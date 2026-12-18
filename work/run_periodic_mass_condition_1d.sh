#!/usr/bin/env bash
set -euo pipefail

# Run one uniform periodic one-dimensional generalized mass-spectrum case.
# Usage: run_periodic_mass_condition_1d.sh P N RESULT_FILE [driver options...]

if (( $# < 3 )); then
  echo "Usage: $0 P N RESULT_FILE [driver options...]" >&2
  exit 2
fi
degree=$1
elements=$2
result_file=$3
shift 3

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

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
project_dir=$(cd "$script_dir/.." && pwd)
driver=${DRIVER:-$project_dir/build/periodic_mass_condition_1d}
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

eps_type=${EPS_TYPE:-lapack}
case "$eps_type" in
  lapack|krylovschur) ;;
  *) echo "EPS_TYPE must be lapack or krylovschur" >&2; exit 2 ;;
esac
eps_tol=${EPS_TOL:-1.0e-10}
eps_ncv=${EPS_NCV:-40}
eps_max_it=${EPS_MAX_IT:-10000}
period_length=${PERIOD_LENGTH:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export BLIS_NUM_THREADS=${BLIS_NUM_THREADS:-1}
export MKL_DYNAMIC=${MKL_DYNAMIC:-FALSE}

mkdir -p "$(dirname "$result_file")"
echo "[run] periodic 1D mass p=$degree n=$elements target=pminv_m backend=slepc_eps_full_1d eps_type=$eps_type ranks=1 output=$result_file"
"$driver" \
  -p "$degree" -n "$elements" -length "$period_length" \
  -eps_type "$eps_type" -eps_tol "$eps_tol" \
  -eps_max_it "$eps_max_it" -eps_ncv "$eps_ncv" \
  -eigmin_eps_stability_stop false \
  -output "$result_file" "$@"
