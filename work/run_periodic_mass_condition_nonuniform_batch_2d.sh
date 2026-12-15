#!/usr/bin/env bash
set -euo pipefail

# Run the same 5 x 9 x 3 grid as the uniform periodic experiment, but with
# distinct, reproducible nonuniform periodic knot patterns in x and y.
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
batch_runner="$script_dir/run_periodic_mass_condition_batch_2d.sh"
result_root="$script_dir/results/periodic_mass_condition_nonuniform_batch_2d"
console_root="$script_dir/logs/periodic_mass_condition_nonuniform_batch_2d"

[[ -x "$batch_runner" ]] || {
  echo "Missing batch runner: $batch_runner" >&2
  exit 3
}

mkdir -p "$result_root" "$console_root"
manifest="$result_root/manifest.tsv"
printf 'key\tvalue\n' > "$manifest"
printf 'experiment\tperiodic_mass_condition_nonuniform_xy_2d\n' >> "$manifest"
printf 'knot_profile\tnonuniform_xy_sine\n' >> "$manifest"
printf 'x_normalized_map\ts + 0.35/(2*pi)*sin(2*pi*s)\n' >> "$manifest"
printf 'y_normalized_map\ts + 0.25/(4*pi)*(sin(4*pi*s+pi/3)-sin(pi/3))\n' >> "$manifest"
printf 'extension_rule\tcopy last p physical spans left and first p physical spans right\n' >> "$manifest"
printf 'degrees\t3 4 5 6 7\n' >> "$manifest"
printf 'sizes\t4 8 16 32 64 128 256 512 1024\n' >> "$manifest"
printf 'targets\tm pm pminv_m\n' >> "$manifest"
printf 'total_combinations\t135\n' >> "$manifest"
printf 'executable_combinations\t123\n' >> "$manifest"
printf 'unsupported_n_le_p\t12\n' >> "$manifest"

dry_run=${BATCH_DRY_RUN:-1}
resume=${RESUME:-1}
continue_on_error=${CONTINUE_ON_ERROR:-1}

echo "[nonuniform] results: $result_root"
echo "[nonuniform] x/y use different normalized periodic knot patterns"
echo "[nonuniform] combinations=135 executable=123 unsupported=12 dry_run=$dry_run"

RESULT_DIR="$result_root" \
CONSOLE_DIR="$console_root" \
SUMMARY_FILE="$result_root/summary.tsv" \
KNOT_PROFILE=nonuniform_xy_sine \
P_LIST="3 4 5 6 7" \
N_LIST="4 8 16 32 64 128 256 512 1024" \
TARGETS_LIST="m pm pminv_m" \
BATCH_DRY_RUN="$dry_run" \
RESUME="$resume" \
CONTINUE_ON_ERROR="$continue_on_error" \
exec "$batch_runner"
