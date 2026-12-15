#!/usr/bin/env bash
set -euo pipefail

# Uniform periodic continuation sweep at the fixed 128 x 128 grid.
# Includes p=20 as an overlap check with the preceding p=8,...,20 batch.
# The only target is the generalized problem M v = lambda P_M v.
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
batch_runner="$script_dir/run_periodic_mass_condition_batch_2d.sh"
result_root="$script_dir/results/periodic_mass_condition_uniform_p20_p40_n128_batch_2d"
console_root="$script_dir/logs/periodic_mass_condition_uniform_p20_p40_n128_batch_2d"

[[ -x "$batch_runner" ]] || {
  echo "Missing batch runner: $batch_runner" >&2
  exit 3
}

degrees="20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40"
grid_size=128
target=pminv_m
mpi_ranks=${MPI_RANKS:-2}
dry_run=${BATCH_DRY_RUN:-1}
resume=${RESUME:-1}
continue_on_error=${CONTINUE_ON_ERROR:-1}

mkdir -p "$result_root" "$console_root"
manifest="$result_root/manifest.tsv"
printf 'key\tvalue\n' > "$manifest"
printf 'experiment\tperiodic_mass_condition_uniform_p20_p40_n128_2d\n' >> "$manifest"
printf 'knot_profile\tuniform\n' >> "$manifest"
printf 'boundary_rule\tperiodic_identification_no_endpoint_removal\n' >> "$manifest"
printf 'degrees\t%s\n' "$degrees" >> "$manifest"
printf 'sizes\t%s\n' "$grid_size" >> "$manifest"
printf 'targets\t%s\n' "$target" >> "$manifest"
printf 'total_combinations\t21\n' >> "$manifest"
printf 'executable_combinations\t21\n' >> "$manifest"
printf 'overlap_reference_degree\t20\n' >> "$manifest"
printf 'mpi_ranks\t%s\n' "$mpi_ranks" >> "$manifest"
printf 'eps_tol\t%s\n' "${EPS_TOL:-1.0e-8}" >> "$manifest"
printf 'eps_ncv\t%s\n' "${EPS_NCV:-40}" >> "$manifest"
printf 'eps_max_it\t%s\n' "${EPS_MAX_IT:-10000}" >> "$manifest"
printf 'eigmin_stability_window\t%s\n' "${EIGMIN_STABILITY_WINDOW:-100}" >> "$manifest"
printf 'eigmin_stability_tol\t%s\n' "${EIGMIN_STABILITY_TOL:-5.0e-6}" >> "$manifest"
printf 'eigmin_stability_residual\t%s\n' "${EIGMIN_STABILITY_RESIDUAL:-1.0e-2}" >> "$manifest"
printf 'eigmin_stability_min_it\t%s\n' "${EIGMIN_STABILITY_MIN_IT:-300}" >> "$manifest"

echo "[uniform-p20-p40] results: $result_root"
echo "[uniform-p20-p40] p={20,...,40} n=${grid_size}x${grid_size} target=$target"
echo "[uniform-p20-p40] combinations=21 ranks=$mpi_ranks dry_run=$dry_run"

RESULT_DIR="$result_root" \
CONSOLE_DIR="$console_root" \
SUMMARY_FILE="$result_root/summary.tsv" \
KNOT_PROFILE=uniform \
P_LIST="$degrees" \
N_LIST="$grid_size" \
TARGETS_LIST="$target" \
MPI_RANKS="$mpi_ranks" \
BATCH_DRY_RUN="$dry_run" \
RESUME="$resume" \
CONTINUE_ON_ERROR="$continue_on_error" \
exec "$batch_runner"
