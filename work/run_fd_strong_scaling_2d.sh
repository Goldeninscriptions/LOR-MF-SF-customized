#!/usr/bin/env bash
# Manual strong-scaling plan for distributed derivative-Greville FD.
# This file is intentionally not invoked by CTest. Run small correctness tests
# first. Each case is sequential, so dense FD workspaces from one run are gone
# before the next begins.
set -euo pipefail

project_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
driver=${FD_DRIVER:-$project_dir/build/assembled_driver}
mpiexec=${MPIEXEC:-mpirun}
result_dir=${FD_RESULT_DIR:-$project_dir/work/results/fd_strong_scaling}
mkdir -p "$result_dir"

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export BLIS_NUM_THREADS=${BLIS_NUM_THREADS:-1}

for p in 3 5 7; do
  for n in 256 512 1024; do
    # mx=my=n+p-2 for open-uniform k-refinement; reject empty slabs here.
    m=$((n + p - 2))
    for np in 1 2 4 8 16 32 56; do
      (( np <= m )) || continue
      for method in right_fgmres_fd right_gmres_k_gamg; do
        output="$result_dir/p${p}_n${n}_np${np}_${method}.log"
        printf 'START p=%d n=%d np=%d method=%s output=%s\n' \
          "$p" "$n" "$np" "$method" "$output"
        "$mpiexec" -n "$np" "$driver" \
          -geometry "$project_dir/work/input/square_2d.txt" \
          -refinement k_refine -p "$p" -n "$n,$n" \
          -lor_points greville -lor_pc "$method" \
          -preconditioner_side right \
          -preconditioner_matrix_source derivative_greville_mass \
          -compute_solution true -compute_unpreconditioned_solution false \
          -compute_l2_error true -compute_condition_number false \
          -compute_spectral_condition_number false \
          -outer_rtol 1e-8 -outer_atol 1e-12 -outer_max_it 10000 \
          -output "$output"
        printf 'DONE  p=%d n=%d np=%d method=%s\n' \
          "$p" "$n" "$np" "$method"
      done
    done
  done
done
