#!/usr/bin/env bash
# Public entry point for the 45-case left GMRES + exact high-order K-FD sweep.
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export FD_LOR_PC=left_gmres_k_fd
export FD_PUBLIC_SCRIPT=./work/run_fd_high_order_k_gmres_batch_2d.sh
exec "$script_dir/run_fd_right_fgmres_batch_2d.sh" "$@"
