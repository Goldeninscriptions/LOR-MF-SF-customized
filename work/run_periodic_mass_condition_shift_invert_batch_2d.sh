#!/usr/bin/env bash
set -euo pipefail

# Re-run the complete 5 x 9 x 3 periodic-mass grid with the current
# shift-and-invert backend while preserving the original batch tree.
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
batch_runner="$script_dir/run_periodic_mass_condition_batch_2d.sh"

legacy_result_root="$script_dir/results/periodic_mass_condition_batch_2d"
legacy_console_root="$script_dir/logs/periodic_mass_condition_batch_2d"
new_result_root="$script_dir/results/periodic_mass_condition_batch_2d_shift_invert"
new_console_root="$script_dir/logs/periodic_mass_condition_batch_2d_shift_invert"

[[ -x "$batch_runner" ]] || {
  echo "Missing batch runner: $batch_runner" >&2
  exit 3
}
command -v realpath >/dev/null || {
  echo "realpath is required" >&2
  exit 3
}

legacy_result_root=$(realpath -m "$legacy_result_root")
legacy_console_root=$(realpath -m "$legacy_console_root")
new_result_root=$(realpath -m "$new_result_root")
new_console_root=$(realpath -m "$new_console_root")

path_is_within() {
  local candidate=$1 protected=$2
  [[ "$candidate" == "$protected" || "$candidate" == "$protected/"* ]]
}

if path_is_within "$new_result_root" "$legacy_result_root" ||
   path_is_within "$new_console_root" "$legacy_console_root"; then
  echo "Refusing to place shift-invert output inside the legacy batch tree" >&2
  exit 2
fi

legacy_summary="$legacy_result_root/summary.tsv"
[[ -f "$legacy_summary" ]] || {
  echo "Legacy summary is required for comparison: $legacy_summary" >&2
  exit 3
}

mkdir -p "$new_result_root"
baseline_snapshot="$new_result_root/baseline_summary.tsv"
if [[ ! -e "$baseline_snapshot" ]]; then
  cp -p "$legacy_summary" "$baseline_snapshot"
elif ! cmp -s "$legacy_summary" "$baseline_snapshot"; then
  echo "[note] baseline_summary.tsv is an earlier frozen snapshot; it was not overwritten"
fi

manifest="$new_result_root/comparison_manifest.tsv"
printf 'key\tvalue\n' > "$manifest"
printf 'experiment\tperiodic_mass_condition_2d_shift_invert_full_135\n' >> "$manifest"
printf 'baseline_results\t%s\n' "$legacy_result_root" >> "$manifest"
printf 'baseline_summary_snapshot\t%s\n' "$baseline_snapshot" >> "$manifest"
printf 'new_results\t%s\n' "$new_result_root" >> "$manifest"
printf 'new_console_logs\t%s\n' "$new_console_root" >> "$manifest"
printf 'degrees\t3 4 5 6 7\n' >> "$manifest"
printf 'sizes\t4 8 16 32 64 128 256 512 1024\n' >> "$manifest"
printf 'targets\tm pm pminv_m\n' >> "$manifest"
printf 'total_combinations\t135\n' >> "$manifest"
printf 'executable_combinations\t123\n' >> "$manifest"
printf 'unsupported_n_le_p\t12\n' >> "$manifest"

dry_run=${BATCH_DRY_RUN:-1}
resume=${RESUME:-1}
continue_on_error=${CONTINUE_ON_ERROR:-1}

echo "[comparison] legacy results remain at: $legacy_result_root"
echo "[comparison] frozen baseline summary: $baseline_snapshot"
echo "[comparison] new shift-invert results: $new_result_root"
echo "[comparison] combinations=135 executable=123 unsupported=12 dry_run=$dry_run"

RESULT_DIR="$new_result_root" \
CONSOLE_DIR="$new_console_root" \
SUMMARY_FILE="$new_result_root/summary.tsv" \
P_LIST="3 4 5 6 7" \
N_LIST="4 8 16 32 64 128 256 512 1024" \
TARGETS_LIST="m pm pminv_m" \
BATCH_DRY_RUN="$dry_run" \
RESUME="$resume" \
CONTINUE_ON_ERROR="$continue_on_error" \
exec "$batch_runner"
