#!/usr/bin/env bash
set -euo pipefail

driver=$1
mpiexec=$2
project_dir=$3
test_dir=$(mktemp -d)
trap 'rm -rf "$test_dir"' EXIT

value() {
  awk -F ' = ' -v key="$2" '$1 == key {print $2; exit}' "$1"
}

for np in 1 2 4; do
  output="$test_dir/fd-solver-np${np}.log"
  "$mpiexec" -n "$np" "$driver" \
    -geometry "$project_dir/work/input/square_2d.txt" \
    -refinement k_refine -p 3 -n 8,12 -lor_points greville \
    -lor_pc right_fgmres_fd -preconditioner_side right \
    -preconditioner_matrix_source derivative_greville_mass \
    -compute_solution true -compute_unpreconditioned_solution false \
    -compute_l2_error true -compute_condition_number false \
    -compute_spectral_condition_number false \
    -outer_rtol 1e-10 -outer_atol 1e-10 -outer_max_it 10000 \
    -output "$output"
  [[ "$(value "$output" lor_pc)" == right_fgmres_fd ]]
  [[ "$(value "$output" outer_ksp_type)" == fgmres ]]
  [[ "$(value "$output" inverse_application_mode)" == fd ]]
  [[ "$(value "$output" 'assembled(K_LOR)')" == false ]]
  [[ "$(value "$output" fd_setup_calls)" == 1 ]]
  [[ "$(value "$output" fd_eigensolve_calls)" == 2 ]]
  applications=$(value "$output" fd_apply_calls)
  (( applications > 0 ))
  [[ "$applications" == "$(value "$output" pc_applications)" ]]
  (( $(value "$output" ksp_reason) > 0 ))
  awk -v x="$(value "$output" relative_true_residual)" \
    'BEGIN {exit !(x < 1.0e-8)}'
  awk -v x="$(value "$output" fd_estimated_memory_bytes)" \
    'BEGIN {exit !(x > 0.0)}'
done

# Same operator/accuracy gate with the existing direct K-GAMG baseline. This
# intentionally compares true residuals, not iteration-count equality.
baseline="$test_dir/k-gamg.log"
"$mpiexec" -n 2 "$driver" \
  -geometry "$project_dir/work/input/square_2d.txt" \
  -refinement k_refine -p 3 -n 8,12 -lor_points greville \
  -lor_pc right_gmres_k_gamg -preconditioner_side right \
  -preconditioner_matrix_source derivative_greville_mass \
  -compute_solution true -compute_unpreconditioned_solution false \
  -compute_l2_error true -compute_condition_number false \
  -compute_spectral_condition_number false \
  -outer_rtol 1e-10 -outer_atol 1e-10 -outer_max_it 10000 \
  -output "$baseline"
awk -v x="$(value "$baseline" relative_true_residual)" \
  'BEGIN {exit !(x < 1.0e-8)}'
