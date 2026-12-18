cmake_minimum_required(VERSION 3.18)

# Support the requested standalone workflow:
#   mkdir -p build && cd build && cmake ../examples && make
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  include(${CMAKE_CURRENT_LIST_DIR}/../conf/project_build_setup.cmake)
  lor_include_machine_config()
  lor_apply_machine_compilers()
  project(LOR_MF_SF_examples LANGUAGES C CXX)
  set(LOR_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/..
                   ${CMAKE_BINARY_DIR}/lor_project EXCLUDE_FROM_ALL)
endif()

add_executable(assembled_driver assembled_driver.cpp)
target_link_libraries(assembled_driver PRIVATE lor_solver)

add_executable(case_planner case_planner.cpp)
target_link_libraries(case_planner PRIVATE lor_core)

add_executable(truncated_cholesky_1d_test truncated_cholesky_1d_test.cpp)
target_link_libraries(truncated_cholesky_1d_test PRIVATE lor_core)

add_executable(periodic_bspline_1d_test periodic_bspline_1d_test.cpp)
target_link_libraries(periodic_bspline_1d_test PRIVATE lor_core)

add_executable(periodic_mass_assembly_benchmark
  periodic_mass_assembly_benchmark.cpp)
target_link_libraries(periodic_mass_assembly_benchmark PRIVATE lor_core)

add_executable(periodic_mass_condition_2d
  periodic_mass_condition_2d.cpp)
target_link_libraries(periodic_mass_condition_2d PRIVATE lor_petsc)

add_executable(periodic_mass_condition_1d
  periodic_mass_condition_1d.cpp)
target_link_libraries(periodic_mass_condition_1d PRIVATE lor_petsc)

add_executable(greville_mass_preconditioner_test
  greville_mass_preconditioner_test.cpp)
target_link_libraries(greville_mass_preconditioner_test PRIVATE lor_petsc)

add_executable(greville_mass_pc_application_test
  greville_mass_pc_application_test.cpp)
target_link_libraries(greville_mass_pc_application_test PRIVATE lor_petsc)

add_executable(distributed_greville_mass_benchmark
  distributed_greville_mass_benchmark.cpp)
target_link_libraries(distributed_greville_mass_benchmark PRIVATE lor_petsc)

add_executable(greville_mass_condition_driver
  greville_mass_condition_driver.cpp)
target_link_libraries(greville_mass_condition_driver PRIVATE lor_petsc)

add_executable(derivative_mass_condition_2d
  derivative_mass_condition_2d.cpp)
target_link_libraries(derivative_mass_condition_2d PRIVATE lor_petsc)

add_executable(derivative_greville_stiffness_1d
  derivative_greville_stiffness_1d.cpp)
target_link_libraries(derivative_greville_stiffness_1d PRIVATE lor_petsc)

add_executable(derivative_greville_stiffness_2d
  derivative_greville_stiffness_2d.cpp)
target_link_libraries(derivative_greville_stiffness_2d PRIVATE lor_petsc)

add_executable(derivative_greville_validation
  derivative_greville_validation.cpp)
target_link_libraries(derivative_greville_validation PRIVATE lor_petsc)

add_executable(fast_diagonalization_validation
  fast_diagonalization_validation.cpp)
target_link_libraries(fast_diagonalization_validation PRIVATE lor_petsc)
add_executable(fast_diagonalization_mpi_validation
  fast_diagonalization_mpi_validation.cpp)
target_link_libraries(fast_diagonalization_mpi_validation PRIVATE lor_petsc)

enable_testing()
add_test(NAME truncated_cholesky_1d COMMAND truncated_cholesky_1d_test)
add_test(NAME periodic_bspline_1d COMMAND periodic_bspline_1d_test)
add_test(NAME periodic_mass_condition_1d
  COMMAND $<TARGET_FILE:periodic_mass_condition_1d>
          -p 3 -n 8 -eps_type lapack -eps_tol 1e-10
          -eigmin_eps_stability_stop false
          -output ${CMAKE_CURRENT_BINARY_DIR}/periodic_mass_condition_1d.log)
add_test(NAME periodic_mass_condition_2d
  COMMAND $<TARGET_FILE:periodic_mass_condition_2d>
          -spectral_target preconditioned -p 3 -n 8 -lx 2 -ly 1
          -output ${CMAKE_CURRENT_BINARY_DIR}/periodic_mass_condition_2d.log)
add_test(NAME periodic_mass_condition_2d_mass_shift_invert
  COMMAND $<TARGET_FILE:periodic_mass_condition_2d>
          -spectral_target mass -p 3 -n 8 -lx 2 -ly 1
          -output ${CMAKE_CURRENT_BINARY_DIR}/periodic_mass_condition_2d_mass.log)
add_test(NAME periodic_mass_condition_2d_preconditioner_shift_invert
  COMMAND $<TARGET_FILE:periodic_mass_condition_2d>
          -spectral_target preconditioner -p 3 -n 8 -lx 2 -ly 1
          -output ${CMAKE_CURRENT_BINARY_DIR}/periodic_mass_condition_2d_preconditioner.log)
add_test(NAME periodic_mass_condition_2d_nonuniform_mass
  COMMAND $<TARGET_FILE:periodic_mass_condition_2d>
          -spectral_target mass -knot_profile nonuniform_xy_sine
          -p 3 -n 8 -lx 2 -ly 1 -eps_tol 1e-10 -eps_max_it 1000
          -eps_ncv 20 -eigmin_eps_stability_stop false
          -output ${CMAKE_CURRENT_BINARY_DIR}/periodic_mass_condition_2d_nonuniform_mass.log)
add_test(NAME periodic_mass_condition_2d_nonuniform_preconditioner
  COMMAND $<TARGET_FILE:periodic_mass_condition_2d>
          -spectral_target preconditioner -knot_profile nonuniform_xy_sine
          -p 3 -n 8 -lx 2 -ly 1 -eps_tol 1e-10 -eps_max_it 1000
          -eps_ncv 20 -eigmin_eps_stability_stop false
          -output ${CMAKE_CURRENT_BINARY_DIR}/periodic_mass_condition_2d_nonuniform_preconditioner.log)
add_test(NAME periodic_mass_condition_2d_nonuniform_preconditioned
  COMMAND $<TARGET_FILE:periodic_mass_condition_2d>
          -spectral_target preconditioned -knot_profile nonuniform_xy_sine
          -p 3 -n 8 -lx 2 -ly 1 -eps_tol 1e-10 -eps_max_it 1000
          -eps_ncv 20 -eigmin_eps_stability_stop false
          -output ${CMAKE_CURRENT_BINARY_DIR}/periodic_mass_condition_2d_nonuniform_preconditioned.log)
add_test(NAME greville_mass_preconditioner
  COMMAND greville_mass_preconditioner_test)
add_test(NAME greville_mass_pc_application
  COMMAND greville_mass_pc_application_test)
find_program(LOR_MPIEXEC_EXECUTABLE NAMES mpirun mpiexec REQUIRED)
add_test(NAME distributed_greville_tensor_transpose
  COMMAND ${LOR_MPIEXEC_EXECUTABLE} -n 2
          $<TARGET_FILE:distributed_greville_mass_benchmark>
          -p 3 -n 16 -mode tensor_transpose -rtol 1e-10 -max_it 200)
add_test(NAME distributed_greville_band
  COMMAND ${LOR_MPIEXEC_EXECUTABLE} -n 2
          $<TARGET_FILE:distributed_greville_mass_benchmark>
          -p 3 -n 16 -mode distributed_band -rtol 1e-10 -max_it 200)
set_tests_properties(
  distributed_greville_tensor_transpose distributed_greville_band
  PROPERTIES TIMEOUT 60)
add_test(NAME greville_tensor_mass_condition
  COMMAND ${LOR_MPIEXEC_EXECUTABLE} -n 2
          $<TARGET_FILE:greville_mass_condition_driver>
          -spectral_target preconditioned
          -p 3 -n 4 -eps_tol 1e-10
          -eps_max_it 1000 -eps_ncv 20 -eigmin_eps_stability_stop false
          -output ${CMAKE_CURRENT_BINARY_DIR}/greville_mass_condition.log)
add_test(NAME greville_tensor_mass_preconditioner_condition
  COMMAND $<TARGET_FILE:greville_mass_condition_driver>
          -spectral_target preconditioner
          -p 3 -n 4 -eps_tol 1e-10 -eps_max_it 1000 -eps_ncv 20
          -output ${CMAKE_CURRENT_BINARY_DIR}/greville_mass_P_condition.log)
add_test(NAME original_mass_condition_2d_restricted
  COMMAND ${LOR_MPIEXEC_EXECUTABLE} -n 2
          $<TARGET_FILE:greville_mass_condition_driver>
          -spectral_target mass -p 3 -ex 4 -ey 5
          -restrict_dirichlet true -lx 2 -ly 1
          -eps_tol 1e-10 -eps_max_it 1000 -eps_ncv 20
          -eigmin_eps_stability_stop false
          -output ${CMAKE_CURRENT_BINARY_DIR}/original_mass_restricted.log)
add_test(NAME original_mass_preconditioned_2d_restricted
  COMMAND ${LOR_MPIEXEC_EXECUTABLE} -n 2
          $<TARGET_FILE:greville_mass_condition_driver>
          -spectral_target preconditioned -p 3 -ex 4 -ey 5
          -restrict_dirichlet true -lx 2 -ly 1
          -eps_tol 1e-10 -eps_max_it 1000 -eps_ncv 20
          -eigmin_eps_stability_stop false
          -output ${CMAKE_CURRENT_BINARY_DIR}/original_mass_preconditioned_restricted.log)
set_tests_properties(
  greville_tensor_mass_condition
  greville_tensor_mass_preconditioner_condition
  original_mass_condition_2d_restricted
  original_mass_preconditioned_2d_restricted
  PROPERTIES TIMEOUT 60)
add_test(NAME derivative_mass_condition_2d_exact
  COMMAND ${LOR_MPIEXEC_EXECUTABLE} -n 2
          $<TARGET_FILE:derivative_mass_condition_2d>
          -p 3 -ex 4 -ey 5 -spectral_target exact_dx
          -eps_tol 1e-10 -eps_max_it 1000 -eps_ncv 20
          -eigmin_eps_stability_stop false
          -output ${CMAKE_CURRENT_BINARY_DIR}/derivative_mass_exact_dx.log)
add_test(NAME derivative_mass_condition_2d_greville
  COMMAND ${LOR_MPIEXEC_EXECUTABLE} -n 2
          $<TARGET_FILE:derivative_mass_condition_2d>
          -p 3 -ex 4 -ey 5 -spectral_target greville_dy
          -eps_tol 1e-10 -eps_max_it 1000 -eps_ncv 20
          -eigmin_eps_stability_stop false
          -output ${CMAKE_CURRENT_BINARY_DIR}/derivative_mass_greville_dy.log)
set_tests_properties(
  derivative_mass_condition_2d_exact
  derivative_mass_condition_2d_greville
  PROPERTIES TIMEOUT 60)
add_test(NAME greville_tensor_eps_integration
  COMMAND ${LOR_MPIEXEC_EXECUTABLE} -n 2 $<TARGET_FILE:assembled_driver>
          -geometry ${CMAKE_CURRENT_LIST_DIR}/../work/input/square_2d.txt
          -refinement k_refine -p 3 -n 4,4 -lor_points greville
          -lor_pc left_cg_lu -preconditioner_side left
          -preconditioner_matrix_source greville_mass_tensor
          -compute_solution false -compute_unpreconditioned_solution false
          -compute_l2_error false -compute_condition_number false
          -compute_spectral_condition_number true
          -spectral_condition_target pinv_k -eps_tol 1e-10
          -eps_max_it 1000 -eps_ncv 20
          -output ${CMAKE_CURRENT_BINARY_DIR}/greville_tensor_eps_test.log)
set_tests_properties(greville_tensor_eps_integration PROPERTIES TIMEOUT 60)
add_test(NAME truncated_tensor_integration
  COMMAND bash ${CMAKE_CURRENT_LIST_DIR}/truncated_tensor_integration_test.sh
          $<TARGET_FILE:assembled_driver> ${LOR_MPIEXEC_EXECUTABLE}
          ${CMAKE_CURRENT_LIST_DIR}/..)
set_tests_properties(truncated_tensor_integration PROPERTIES TIMEOUT 120)

add_test(NAME derivative_greville_amg_cycles
  COMMAND bash ${CMAKE_CURRENT_LIST_DIR}/amg_cycle_integration_test.sh
          $<TARGET_FILE:assembled_driver> ${LOR_MPIEXEC_EXECUTABLE}
          ${CMAKE_CURRENT_LIST_DIR}/..)
set_tests_properties(derivative_greville_amg_cycles PROPERTIES TIMEOUT 120)

add_test(NAME derivative_greville_1d_p2
  COMMAND $<TARGET_FILE:derivative_greville_validation>
          -validation_case 1d_p2 -eigmin_eps_stability_stop false)
add_test(NAME derivative_greville_2d_rectangular
  COMMAND $<TARGET_FILE:derivative_greville_validation>
          -validation_case 2d_rectangular)
add_test(NAME fast_diagonalization
  COMMAND $<TARGET_FILE:fast_diagonalization_validation>)
foreach(np 2 4 8)
  add_test(NAME fast_diagonalization_mpi_np${np}
    COMMAND ${LOR_MPIEXEC_EXECUTABLE} -n ${np}
            $<TARGET_FILE:fast_diagonalization_mpi_validation>
            -p 3 -ex 8 -ey 12 -lx 2 -ly 1)
endforeach()
add_test(NAME fast_diagonalization_mpi_p2
  COMMAND ${LOR_MPIEXEC_EXECUTABLE} -n 2
          $<TARGET_FILE:fast_diagonalization_mpi_validation>
          -p 2 -ex 8 -ey 12 -lx 2 -ly 1)
add_test(NAME fast_diagonalization_mpi_reversed_rectangle
  COMMAND ${LOR_MPIEXEC_EXECUTABLE} -n 4
          $<TARGET_FILE:fast_diagonalization_mpi_validation>
          -p 5 -ex 9 -ey 7 -lx 1 -ly 2.5)
add_test(NAME fast_diagonalization_reject_empty_slabs
  COMMAND ${LOR_MPIEXEC_EXECUTABLE} -n 8
          $<TARGET_FILE:fast_diagonalization_mpi_validation>
          -p 2 -ex 4 -ey 4)
set_tests_properties(fast_diagonalization_reject_empty_slabs
  PROPERTIES WILL_FAIL TRUE)
add_test(NAME fast_diagonalization_reject_p1
  COMMAND ${LOR_MPIEXEC_EXECUTABLE} -n 2
          $<TARGET_FILE:fast_diagonalization_mpi_validation>
          -p 1 -ex 8 -ey 12)
set_tests_properties(fast_diagonalization_reject_p1
  PROPERTIES WILL_FAIL TRUE)
add_test(NAME fast_diagonalization_reject_curved_geometry
  COMMAND ${LOR_MPIEXEC_EXECUTABLE} -n 2 $<TARGET_FILE:assembled_driver>
          -geometry ${CMAKE_CURRENT_LIST_DIR}/../work/input/curved_quadrilateral_2d.txt
          -refinement k_refine -p 3 -n 4,4 -lor_points greville
          -lor_pc right_fgmres_fd -preconditioner_side right
          -preconditioner_matrix_source derivative_greville_mass
          -compute_solution true -compute_unpreconditioned_solution false
          -compute_l2_error false -compute_condition_number false
          -compute_spectral_condition_number false
          -output ${CMAKE_CURRENT_BINARY_DIR}/fd_curved_reject.log)
set_tests_properties(fast_diagonalization_reject_curved_geometry
  PROPERTIES WILL_FAIL TRUE)
add_test(NAME fast_diagonalization_solver_integration
  COMMAND bash
          ${CMAKE_CURRENT_LIST_DIR}/fast_diagonalization_integration_test.sh
          $<TARGET_FILE:assembled_driver> ${LOR_MPIEXEC_EXECUTABLE}
          ${CMAKE_CURRENT_LIST_DIR}/..)
set_tests_properties(
  derivative_greville_1d_p2 derivative_greville_2d_rectangular
  fast_diagonalization fast_diagonalization_mpi_np2
  fast_diagonalization_mpi_np4 fast_diagonalization_mpi_np8
  fast_diagonalization_mpi_p2
  fast_diagonalization_mpi_reversed_rectangle
  fast_diagonalization_solver_integration
  PROPERTIES TIMEOUT 120)
