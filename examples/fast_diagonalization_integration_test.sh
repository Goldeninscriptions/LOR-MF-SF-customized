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

# Left-preconditioned ordinary GMRES reuses the identical FD inverse and must
# retain physical-residual accuracy while reporting the distinct side/method.
left_output="$test_dir/fd-solver-left-np2.log"
"$mpiexec" -n 2 "$driver" \
  -geometry "$project_dir/work/input/square_2d.txt" \
  -refinement k_refine -p 3 -n 8,12 -lor_points greville \
  -lor_pc left_gmres_fd -preconditioner_side left \
  -preconditioner_matrix_source derivative_greville_mass \
  -compute_solution true -compute_unpreconditioned_solution false \
  -compute_l2_error true -compute_condition_number false \
  -compute_spectral_condition_number false \
  -outer_rtol 1e-10 -outer_atol 1e-10 -outer_max_it 10000 \
  -output "$left_output"
[[ "$(value "$left_output" lor_pc)" == left_gmres_fd ]]
[[ "$(value "$left_output" preconditioner_side)" == left ]]
[[ "$(value "$left_output" outer_ksp_type)" == gmres ]]
[[ "$(value "$left_output" inverse_application_mode)" == fd ]]
[[ "$(value "$left_output" fd_setup_calls)" == 1 ]]
[[ "$(value "$left_output" fd_eigensolve_calls)" == 2 ]]
[[ "$(value "$left_output" fd_apply_calls)" == \
    "$(value "$left_output" pc_applications)" ]]
(( $(value "$left_output" ksp_reason) > 0 ))
awk -v x="$(value "$left_output" relative_true_residual)" \
  'BEGIN {exit !(x < 1.0e-8)}'

# The high-order K tensor factors must make FD an essentially exact inverse of
# the independently assembled 2D stiffness on the affine rectangle.
k_fd_output="$test_dir/fd-solver-high-order-k-np2.log"
"$mpiexec" -n 2 "$driver" \
  -geometry "$project_dir/work/input/square_2d.txt" \
  -refinement k_refine -p 3 -n 8,12 -lor_points greville \
  -lor_pc left_gmres_k_fd -preconditioner_side left \
  -preconditioner_matrix_source high_order_stiffness_tensor \
  -compute_solution true -compute_unpreconditioned_solution false \
  -compute_l2_error true -compute_condition_number false \
  -compute_spectral_condition_number false \
  -outer_rtol 1e-10 -outer_atol 1e-12 -outer_max_it 10000 \
  -output "$k_fd_output"
[[ "$(value "$k_fd_output" lor_pc)" == left_gmres_k_fd ]]
[[ "$(value "$k_fd_output" preconditioner_side)" == left ]]
[[ "$(value "$k_fd_output" preconditioner_matrix_source)" == \
    high_order_stiffness_tensor ]]
[[ "$(value "$k_fd_output" outer_ksp_type)" == gmres ]]
[[ "$(value "$k_fd_output" inverse_application_mode)" == k_fd ]]
[[ "$(value "$k_fd_output" 'assembled(K_LOR)')" == false ]]
[[ "$(value "$k_fd_output" fd_setup_calls)" == 1 ]]
(( $(value "$k_fd_output" outer_iterations) <= 2 ))
(( $(value "$k_fd_output" ksp_reason) > 0 ))
awk -v x="$(value "$k_fd_output" relative_true_residual)" \
  'BEGIN {exit !(x < 1.0e-8)}'

right_k_fd_output="$test_dir/fd-solver-high-order-k-right-np2.log"
"$mpiexec" -n 2 "$driver" \
  -geometry "$project_dir/work/input/square_2d.txt" \
  -refinement k_refine -p 3 -n 8,12 -lor_points greville \
  -lor_pc right_fgmres_k_fd -preconditioner_side right \
  -preconditioner_matrix_source high_order_stiffness_tensor \
  -compute_solution true -compute_unpreconditioned_solution false \
  -compute_l2_error true -compute_condition_number false \
  -compute_spectral_condition_number false \
  -outer_rtol 1e-10 -outer_atol 1e-12 -outer_max_it 10000 \
  -output "$right_k_fd_output"
[[ "$(value "$right_k_fd_output" lor_pc)" == right_fgmres_k_fd ]]
[[ "$(value "$right_k_fd_output" preconditioner_side)" == right ]]
[[ "$(value "$right_k_fd_output" outer_ksp_type)" == fgmres ]]
[[ "$(value "$right_k_fd_output" inverse_application_mode)" == k_fd ]]
[[ "$(value "$right_k_fd_output" 'assembled(K_LOR)')" == false ]]
(( $(value "$right_k_fd_output" outer_iterations) <= 2 ))
(( $(value "$right_k_fd_output" ksp_reason) > 0 ))
awk -v x="$(value "$right_k_fd_output" relative_true_residual)" \
  'BEGIN {exit !(x < 1.0e-8)}'
awk -v left="$(value "$k_fd_output" l2_error)" \
    -v right="$(value "$right_k_fd_output" l2_error)" \
  'BEGIN {scale=(left>right?left:right); if (scale<1.0) scale=1.0;
          exit !(sqrt((left-right)*(left-right))/scale < 1.0e-12)}'

# Same operator/accuracy gate with the existing direct K-GAMG baseline. This
# intentionally compares true residuals, not iteration-count equality.
baseline="$test_dir/k-gamg.log"
"$mpiexec" -n 2 "$driver" \
  -geometry "$project_dir/work/input/square_2d.txt" \
  -refinement k_refine -p 3 -n 8,12 -lor_points greville \
  -lor_pc right_gmres_k_gamg -preconditioner_side right \
  -preconditioner_matrix_source lor_q1 \
  -compute_solution true -compute_unpreconditioned_solution false \
  -compute_l2_error true -compute_condition_number false \
  -compute_spectral_condition_number false \
  -outer_rtol 1e-10 -outer_atol 1e-10 -outer_max_it 10000 \
  -output "$baseline"
awk -v x="$(value "$baseline" relative_true_residual)" \
  'BEGIN {exit !(x < 1.0e-8)}'
