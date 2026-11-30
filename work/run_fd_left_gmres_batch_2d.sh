#!/usr/bin/env bash
# Public entry point for the 45-case left GMRES + FD sweep.  The complete
# planner/resume/parser implementation is shared with the proven right-FD
# batch so rank selection and recorded fields cannot drift between sides.
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export FD_LOR_PC=left_gmres_fd
export FD_PUBLIC_SCRIPT=./work/run_fd_left_gmres_batch_2d.sh
exec "$script_dir/run_fd_right_fgmres_batch_2d.sh" "$@"
