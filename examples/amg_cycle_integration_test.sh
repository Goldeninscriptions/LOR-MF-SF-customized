#!/usr/bin/env bash
set -euo pipefail

driver=$1
mpiexec=$2
project_dir=$3
test_dir=$(mktemp -d)
trap 'rm -rf "$test_dir"' EXIT

value() {
  awk -F ' = ' -v key="$2" '$1==key {print $2; exit}' "$1"
}

for cycles in 1 3; do
  output="$test_dir/cycles${cycles}.log"
  "$mpiexec" -n 1 "$driver" \
    -geometry "$project_dir/work/input/square_2d.txt" \
    -refinement k_refine -p 3 -n 8,8 -lor_points greville \
    -lor_pc right_fgmres_amg -preconditioner_side right \
    -preconditioner_matrix_source derivative_greville_mass \
    -compute_solution true -compute_unpreconditioned_solution false \
    -compute_l2_error true -compute_condition_number false \
    -compute_spectral_condition_number false \
    -outer_rtol 1e-8 -outer_atol 1e-12 -outer_max_it 10000 \
    -amg_cycles_per_apply "$cycles" -amg_diagnostics true \
    -inner_pc_gamg_threshold 0.0 -inner_mg_levels_ksp_max_it 1 \
    -output "$output"

  [[ "$(value "$output" amg_cycles_per_apply)" == "$cycles" ]]
  applications=$(value "$output" amg_outer_pc_applications)
  total_cycles=$(value "$output" amg_vcycle_applications)
  (( total_cycles == applications * cycles ))
  (( $(value "$output" amg_levels) >= 2 ))
  (( $(value "$output" ksp_reason) > 0 ))
  awk -v x="$(value "$output" amg_single_cycle_residual_ratio)" \
    'BEGIN {exit !(x > 0.0 && x < 1.0)}'
  awk -v x="$(value "$output" relative_true_residual)" \
    'BEGIN {exit !(x < 1.0e-7)}'
done

