cmake_minimum_required(VERSION 3.16)
project(rumi LANGUAGES CXX)

# Auto-detect optional dependencies (all enabled automatically when found; COLLISIONAL on by default)
option(USE_MPI "Enable MPI for multi-node support (auto-detected when ON)" ON)
option(ENABLE_COLLISIONAL "Compile collisional (unsoftened) support" ON)
# HDF5 restart files and snapshots (src/io/restart.*, src/io/snapshot.*): on when HDF5 is found
# Optional GPLv3 MSTAR library (submodule extern/mstar: KETJU integrator, C++/Kokkos); binaries built with it are GPLv3
option(ENABLE_MSTAR "Build with the MSTAR library (extern/mstar submodule, GPLv3; needs ENABLE_COLLISIONAL)" OFF)
option(USE_HDF5 "HDF5 restart files and snapshots (needs the HDF5 C library, e.g. module hdf5-serial)" ON)

# Find Kokkos (set Kokkos_ROOT or CMAKE_PREFIX_PATH)
find_package(Kokkos REQUIRED)

# Auto-detect MPI when USE_MPI is ON (falls back cleanly to single-rank when absent)
if(USE_MPI)
    find_package(MPI QUIET)
    if(NOT MPI_FOUND)
        message(STATUS "MPI not found: building single-rank (pass -DUSE_MPI=OFF to silence)")
        set(USE_MPI OFF)
    endif()
endif()

set(SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src)
enable_testing()

add_executable(rumi_exe
    ${SRC_DIR}/main.cpp
    ${SRC_DIR}/core/particles.cpp
    ${SRC_DIR}/core/params.cpp
    ${SRC_DIR}/core/run_setup.cpp
    ${SRC_DIR}/core/mpi_comm.cpp
    ${SRC_DIR}/core/domain_particles.cpp
    ${SRC_DIR}/gravity/forces.cpp
    ${SRC_DIR}/gravity/tidal_field.cpp
    ${SRC_DIR}/gravity/tree.cpp
    ${SRC_DIR}/gravity/tree_forces.cpp
    ${SRC_DIR}/gravity/fmm.cpp
    ${SRC_DIR}/gravity/fmm_let.cpp
    ${SRC_DIR}/integrator/integrator.cpp
    ${SRC_DIR}/integrator/force_err_inject.cpp
    ${SRC_DIR}/integrator/fsi_step.cpp
    ${SRC_DIR}/integrator/distributed_forces.cpp
    ${SRC_DIR}/integrator/subsystem_advance.cpp
    ${SRC_DIR}/integrator/host_subtree.cpp
    ${SRC_DIR}/integrator/integrator_diagnostics.cpp
    ${SRC_DIR}/integrator/timestep.cpp
    ${SRC_DIR}/ic_gen/initial_conditions.cpp
    ${SRC_DIR}/ic_gen/sse.cpp
    ${SRC_DIR}/io/diagnostics.cpp
    ${SRC_DIR}/io/cluster_diag.cpp
)

set_target_properties(rumi_exe PROPERTIES OUTPUT_NAME rumi)
# Collisional source files (only compiled when ENABLE_COLLISIONAL=ON)
if(ENABLE_COLLISIONAL)
    target_sources(rumi_exe PRIVATE
        ${SRC_DIR}/collisional/kepler.cpp
        ${SRC_DIR}/collisional/subsystem.cpp
        ${SRC_DIR}/collisional/cm_tide.cpp
        ${SRC_DIR}/collisional/logh.cpp
        ${SRC_DIR}/collisional/gbs.cpp
        ${SRC_DIR}/collisional/gauss_irk.cpp
        ${SRC_DIR}/collisional/logh_step.cpp
        ${SRC_DIR}/collisional/logh_batch.cpp
        ${SRC_DIR}/collisional/secular.cpp
        ${SRC_DIR}/collisional/secular_triple_step.cpp
        ${SRC_DIR}/collisional/post_newtonian_core.cpp
        ${SRC_DIR}/collisional/post_newtonian.cpp
        ${SRC_DIR}/collisional/mergers.cpp
        ${SRC_DIR}/collisional/merger_tree.cpp
        ${SRC_DIR}/collisional/gw_output.cpp
        ${SRC_DIR}/collisional/mst.cpp
        ${SRC_DIR}/collisional/checkpoint.cpp
        ${SRC_DIR}/collisional/runtime_sse.cpp
    )
endif()

if(USE_HDF5)
    find_package(HDF5 COMPONENTS C)
    if(HDF5_FOUND)
        target_sources(rumi_exe PRIVATE ${SRC_DIR}/io/h5_util.cpp ${SRC_DIR}/io/restart.cpp ${SRC_DIR}/io/snapshot.cpp)
        target_include_directories(rumi_exe PRIVATE ${HDF5_INCLUDE_DIRS})
        target_link_libraries(rumi_exe ${HDF5_C_LIBRARIES})
        target_compile_definitions(rumi_exe PRIVATE USE_HDF5 ${HDF5_DEFINITIONS})
        message(STATUS "HDF5 ${HDF5_VERSION}: restart files and snapshots enabled")
    else()
        message(WARNING "HDF5 not found: no restart files or snapshots (set HDF5_ROOT, or USE_HDF5=OFF)")
    endif()
endif()
# git description of the source tree, stored in restart files and snapshots (refreshed at every build)
add_custom_target(nbody_git_version
    COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR} -DOUT=${CMAKE_BINARY_DIR}/generated/git_version.h
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/git_version.cmake
    BYPRODUCTS ${CMAKE_BINARY_DIR}/generated/git_version.h)
add_dependencies(rumi_exe nbody_git_version)

target_include_directories(rumi_exe PRIVATE
    ${CMAKE_BINARY_DIR}/generated
    ${SRC_DIR}/core
    ${SRC_DIR}/gravity
    ${SRC_DIR}/integrator
    ${SRC_DIR}/ic_gen
    ${SRC_DIR}/io
)
if(ENABLE_COLLISIONAL)
    target_include_directories(rumi_exe PRIVATE ${SRC_DIR}/collisional)
    target_compile_definitions(rumi_exe PRIVATE ENABLE_COLLISIONAL)
    message(STATUS "Collisional (unsoftened direct N-body) support enabled")
endif()
target_link_libraries(rumi_exe Kokkos::kokkos)
# MSTAR: the core calls src/collisional/mstar_dispatch.h (BSD); the GPLv3 module implements it, else the BSD stub
if(ENABLE_MSTAR)
    if(NOT ENABLE_COLLISIONAL)
        message(FATAL_ERROR "ENABLE_MSTAR needs ENABLE_COLLISIONAL=ON")
    endif()
    if(NOT EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/extern/mstar/CMakeLists.txt)
        message(FATAL_ERROR "ENABLE_MSTAR needs the submodule: run  submodule update --init extern/mstar")
    endif()
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/extern/mstar extern/mstar)
    target_sources(rumi_exe PRIVATE ${SRC_DIR}/collisional/mstar_glue.cpp)
    target_link_libraries(rumi_exe mstar::mstar)
    target_compile_definitions(rumi_exe PRIVATE ENABLE_MSTAR)
    message(STATUS "MSTAR library enabled (extern/mstar, GPLv3): this build is distributed under the GPLv3")
elseif(ENABLE_COLLISIONAL)
    target_sources(rumi_exe PRIVATE ${SRC_DIR}/collisional/mstar_dispatch_stub.cpp)
endif()

# Kokkos force kernel benchmark, counterpart of tools/hip_bench (tests/n2_bench.cpp)
add_executable(n2-bench ${CMAKE_CURRENT_SOURCE_DIR}/tests/n2_bench.cpp)
target_include_directories(n2-bench PRIVATE ${SRC_DIR}/core ${SRC_DIR}/gravity)
target_link_libraries(n2-bench Kokkos::kokkos)
target_compile_features(n2-bench PRIVATE cxx_std_20)

# Exact tree time-step / neighbour search against the O(N^2) kernels: bitwise check and timings (tests/dt_tree_bench.cpp)
add_executable(dt-tree-bench ${CMAKE_CURRENT_SOURCE_DIR}/tests/dt_tree_bench.cpp)
target_include_directories(dt-tree-bench PRIVATE ${SRC_DIR}/core ${SRC_DIR}/gravity)
target_link_libraries(dt-tree-bench Kokkos::kokkos)
target_compile_features(dt-tree-bench PRIVATE cxx_std_20)
target_compile_options(dt-tree-bench PRIVATE $<$<CONFIG:Release>:-O3 -march=native>)

# UnitSystem presets, CGS conversions, and bitwise astro compatibility (tests/units_test.cpp; ctest case units_unit)
add_executable(units-test ${CMAKE_CURRENT_SOURCE_DIR}/tests/units_test.cpp)
target_include_directories(units-test PRIVATE ${SRC_DIR}/core)
target_link_libraries(units-test Kokkos::kokkos)
target_compile_features(units-test PRIVATE cxx_std_20)
# GW recoil formula with spins (tests/recoil_test.cpp; ctest case gw_recoil_unit)
add_executable(recoil-test ${CMAKE_CURRENT_SOURCE_DIR}/tests/recoil_test.cpp)
target_include_directories(recoil-test PRIVATE ${SRC_DIR}/collisional)
target_compile_features(recoil-test PRIVATE cxx_std_20)
# Very massive stars in the IC stellar evolution (tests/sse_test.cpp; ctest case sse_vms_unit)
add_executable(sse-test ${CMAKE_CURRENT_SOURCE_DIR}/tests/sse_test.cpp ${SRC_DIR}/ic_gen/sse.cpp)
target_include_directories(sse-test PRIVATE ${SRC_DIR}/ic_gen ${SRC_DIR})
target_compile_features(sse-test PRIVATE cxx_std_20)
# Two-body drift check (tests/kepler_test.cpp; ctest case kepler_drift_unit)
if(ENABLE_COLLISIONAL)
    add_executable(kepler-test ${CMAKE_CURRENT_SOURCE_DIR}/tests/kepler_test.cpp ${SRC_DIR}/collisional/kepler.cpp)
    # PN1 energy against the PN1 equations of motion (tests/pn_energy_test.cpp; ctest case pn1_energy_consistency)
    add_executable(pn-energy-test ${CMAKE_CURRENT_SOURCE_DIR}/tests/pn_energy_test.cpp ${SRC_DIR}/collisional/post_newtonian_core.cpp)
    target_include_directories(pn-energy-test PRIVATE ${SRC_DIR}/collisional)
    target_compile_features(pn-energy-test PRIVATE cxx_std_20)
    # PN2-3.5 against Blanchet's review: flux balance, Kepler's law, A_2PN/B_2PN (tests/pn_highorder_test.cpp; ctest pn_highorder)
    add_executable(pn-highorder-test ${CMAKE_CURRENT_SOURCE_DIR}/tests/pn_highorder_test.cpp ${SRC_DIR}/collisional/post_newtonian_core.cpp)
    target_include_directories(pn-highorder-test PRIVATE ${SRC_DIR}/collisional)
    target_compile_features(pn-highorder-test PRIVATE cxx_std_20)
    # The cached-geometry PN evaluation of LogH against the direct functions, bitwise (tests/pn_geom_test.cpp; ctest
    # pn_geom_bitwise). Compiled with the flags of the main code (-O3 -march=native): FMA contraction included
    add_executable(pn-geom-test ${CMAKE_CURRENT_SOURCE_DIR}/tests/pn_geom_test.cpp ${SRC_DIR}/collisional/post_newtonian_core.cpp)
    target_include_directories(pn-geom-test PRIVATE ${SRC_DIR}/collisional)
    target_compile_features(pn-geom-test PRIVATE cxx_std_20)
    target_compile_options(pn-geom-test PRIVATE $<$<CONFIG:Release>:-O3 -march=native> $<$<CONFIG:RelWithDebInfo>:-O2 -g -march=native>)
    # Spin-orbit / spin-spin / Kerr-quadrupole accelerations and spin precession against Kidder 1995's E and J and the
    # Poisson bracket of the canonical spin Hamiltonian (tests/spin_pn_test.cpp; ctest spin_pn_consistency)
    add_executable(spin-pn-test ${CMAKE_CURRENT_SOURCE_DIR}/tests/spin_pn_test.cpp ${SRC_DIR}/collisional/post_newtonian_core.cpp)
    target_include_directories(spin-pn-test PRIVATE ${SRC_DIR}/collisional)
    target_compile_features(spin-pn-test PRIVATE cxx_std_20)
    # Orbit-averaged PN two-body evolution against the equations of motion (tests/secular_pn_test.cpp; ctest secular_pn)
    add_executable(secular-pn-test ${CMAKE_CURRENT_SOURCE_DIR}/tests/secular_pn_test.cpp ${SRC_DIR}/collisional/secular.cpp
                   ${SRC_DIR}/collisional/kepler.cpp ${SRC_DIR}/collisional/post_newtonian_core.cpp)
    target_include_directories(secular-pn-test PRIVATE ${SRC_DIR}/collisional)
    target_compile_features(secular-pn-test PRIVATE cxx_std_20)
    # Secular triple against Hamilton's equations of the averaged Hamiltonian, frame independence, PN terms, direct
    # 3-body (tests/secular_triple_test.cpp; ctest secular_triple)
    add_executable(secular-triple-test ${CMAKE_CURRENT_SOURCE_DIR}/tests/secular_triple_test.cpp
                   ${SRC_DIR}/collisional/secular.cpp ${SRC_DIR}/collisional/secular_triple_step.cpp
                   ${SRC_DIR}/collisional/kepler.cpp ${SRC_DIR}/collisional/post_newtonian_core.cpp)
    target_include_directories(secular-triple-test PRIVATE ${SRC_DIR}/collisional)
    target_compile_features(secular-triple-test PRIVATE cxx_std_20)
    # LogH leapfrog: symplectic defect of the 1/Omega kick as a regression guard (CASES R2), reversibility, P/L;
    # kepler_drift symplectic (tests/symplectic_test.cpp; ctest logh_symplectic; tests/enzyme/symplectic/)
    add_executable(symplectic-test ${CMAKE_CURRENT_SOURCE_DIR}/tests/symplectic_test.cpp ${SRC_DIR}/collisional/logh.cpp
                   ${SRC_DIR}/collisional/kepler.cpp ${SRC_DIR}/collisional/post_newtonian_core.cpp)
    target_include_directories(symplectic-test PRIVATE ${SRC_DIR}/collisional)
    target_compile_features(symplectic-test PRIVATE cxx_std_20)
    # Gauss-IRK subsystem integrator: e = 0.9 binary, 2+2 quadruple, simplified Newton, hard-pericentre failure
    # (tests/gauss_irk_test.cpp; ctest gauss_irk; CASES.md C22)
    add_executable(gauss-irk-test ${CMAKE_CURRENT_SOURCE_DIR}/tests/gauss_irk_test.cpp ${SRC_DIR}/collisional/gauss_irk.cpp
                   ${SRC_DIR}/collisional/logh.cpp ${SRC_DIR}/collisional/post_newtonian_core.cpp)
    target_include_directories(gauss-irk-test PRIVATE ${SRC_DIR}/collisional)
    target_compile_features(gauss-irk-test PRIVATE cxx_std_20)
    target_include_directories(kepler-test PRIVATE ${SRC_DIR}/collisional)
    target_compile_features(kepler-test PRIVATE cxx_std_20)
    # GBS error estimate against its round-off floor: an unreachable ETA_GBS must not collapse the step size
    # (tests/gbs_eta_floor_test.cpp; ctest gbs_eta_floor; digits measured with tests/vfc)
    add_executable(gbs-eta-floor-test ${CMAKE_CURRENT_SOURCE_DIR}/tests/gbs_eta_floor_test.cpp ${SRC_DIR}/collisional/logh.cpp
                   ${SRC_DIR}/collisional/logh_step.cpp ${SRC_DIR}/collisional/post_newtonian_core.cpp)
    target_include_directories(gbs-eta-floor-test PRIVATE ${SRC_DIR}/collisional)
    target_compile_features(gbs-eta-floor-test PRIVATE cxx_std_20)
    # kepler_drift near the parabola ending at the pericentre (tests/kepler_near_parabolic_test.cpp; ctest kepler_near_parabolic)
    add_executable(kepler-near-parabolic-test ${CMAKE_CURRENT_SOURCE_DIR}/tests/kepler_near_parabolic_test.cpp
                   ${SRC_DIR}/collisional/kepler.cpp)
    target_include_directories(kepler-near-parabolic-test PRIVATE ${SRC_DIR}/collisional)
    target_compile_features(kepler-near-parabolic-test PRIVATE cxx_std_20)
endif()

# FSI gradient force against grad(1/2 sum m |a|^2) (tests/grad_force_test.cpp; ctest case grad_force_consistency)
add_executable(grad-force-test ${CMAKE_CURRENT_SOURCE_DIR}/tests/grad_force_test.cpp)
target_include_directories(grad-force-test PRIVATE ${SRC_DIR}/core ${SRC_DIR}/gravity)
target_link_libraries(grad-force-test PRIVATE Kokkos::kokkos)
target_compile_features(grad-force-test PRIVATE cxx_std_20)
# FMM check against direct summation (tests/fmm_test.cpp; ctest case fmm_unit)
add_executable(fmm-test ${CMAKE_CURRENT_SOURCE_DIR}/tests/fmm_test.cpp ${SRC_DIR}/gravity/fmm.cpp)
target_include_directories(fmm-test PRIVATE ${SRC_DIR}/core ${SRC_DIR}/gravity)
target_link_libraries(fmm-test Kokkos::kokkos)
target_compile_features(fmm-test PRIVATE cxx_std_20)
# Barnes-Hut octree force, gradient & dual-monopole check (tests/tree_forces_test.cpp; ctest case barnes_hut_tree_unit)
add_executable(tree-forces-test ${CMAKE_CURRENT_SOURCE_DIR}/tests/tree_forces_test.cpp
               ${SRC_DIR}/core/particles.cpp ${SRC_DIR}/gravity/tree.cpp ${SRC_DIR}/gravity/tree_forces.cpp)
target_include_directories(tree-forces-test PRIVATE ${SRC_DIR}/core ${SRC_DIR}/gravity ${SRC_DIR}/integrator)
target_link_libraries(tree-forces-test Kokkos::kokkos)
target_compile_features(tree-forces-test PRIVATE cxx_std_20)

# Phase 2/3 spatial DomainParticles + LET-FMM + striped HDF5 hyperslab I/O test (tests/domain_particles_test.cpp)
set(_dom_test_src ${CMAKE_CURRENT_SOURCE_DIR}/tests/domain_particles_test.cpp
                  ${SRC_DIR}/core/domain_particles.cpp ${SRC_DIR}/core/particles.cpp ${SRC_DIR}/core/mpi_comm.cpp
                  ${SRC_DIR}/gravity/fmm.cpp ${SRC_DIR}/gravity/fmm_let.cpp)
if(USE_HDF5 AND HDF5_FOUND)
    list(APPEND _dom_test_src ${SRC_DIR}/io/h5_util.cpp)
endif()
add_executable(domain-particles-test ${_dom_test_src})
target_include_directories(domain-particles-test PRIVATE ${SRC_DIR}/core ${SRC_DIR}/gravity ${SRC_DIR}/io)
target_link_libraries(domain-particles-test Kokkos::kokkos)
target_compile_features(domain-particles-test PRIVATE cxx_std_20)
if(ENABLE_COLLISIONAL)
    target_compile_definitions(domain-particles-test PRIVATE ENABLE_COLLISIONAL)
endif()
if(USE_MPI AND MPI_FOUND)
    target_compile_definitions(domain-particles-test PRIVATE USE_MPI)
    target_link_libraries(domain-particles-test MPI::MPI_CXX)
endif()
if(USE_HDF5 AND HDF5_FOUND)
    target_include_directories(domain-particles-test PRIVATE ${HDF5_INCLUDE_DIRS})
    target_link_libraries(domain-particles-test ${HDF5_C_LIBRARIES})
    target_compile_definitions(domain-particles-test PRIVATE USE_HDF5 ${HDF5_DEFINITIONS})
endif()
target_compile_features(rumi_exe PRIVATE cxx_std_20)

# Build type: Release (default), RelWithDebInfo, Debug
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")

# Per-build-type optimization flags
target_compile_options(rumi_exe PRIVATE
    -Wall -Wextra -Wno-unknown-pragmas
    $<$<CONFIG:Release>:-O3 -march=native>
    $<$<CONFIG:RelWithDebInfo>:-O2 -g -march=native>
    $<$<CONFIG:Debug>:-g -O0>
)

# Add MPI + auto-detected NCCL (CUDA builds) when MPI is available
if(USE_MPI AND MPI_FOUND)
    target_compile_definitions(rumi_exe PRIVATE USE_MPI)
    target_link_libraries(rumi_exe MPI::MPI_CXX)
    message(STATUS "MPI enabled (GPU-aware MPI probed automatically at runtime)")

    option(USE_NCCL "Per-particle allgathers through NCCL/RCCL (auto-detected on CUDA/HIP builds)" ON)
    if(USE_NCCL AND (Kokkos_ENABLE_CUDA OR Kokkos_ENABLE_HIP))
        if(Kokkos_ENABLE_HIP)
            find_path(NCCL_INCLUDE_DIR NAMES rccl/rccl.h nccl.h
                      HINTS ${RCCL_ROOT} $ENV{RCCL_HOME} $ENV{ROCM_PATH} ${NCCL_ROOT} $ENV{NCCL_HOME}
                      PATH_SUFFIXES include QUIET)
            find_library(NCCL_LIBRARY NAMES rccl nccl
                         HINTS ${RCCL_ROOT} $ENV{RCCL_HOME} $ENV{ROCM_PATH} ${NCCL_ROOT} $ENV{NCCL_HOME}
                         PATH_SUFFIXES lib lib64 QUIET)
        else()
            find_path(NCCL_INCLUDE_DIR nccl.h HINTS ${NCCL_ROOT} $ENV{NCCL_HOME} PATH_SUFFIXES include QUIET)
            find_library(NCCL_LIBRARY nccl HINTS ${NCCL_ROOT} $ENV{NCCL_HOME} PATH_SUFFIXES lib lib64 QUIET)
        endif()
        if(NCCL_INCLUDE_DIR AND NCCL_LIBRARY)
            target_include_directories(rumi_exe PRIVATE ${NCCL_INCLUDE_DIR})
            target_link_libraries(rumi_exe ${NCCL_LIBRARY})
            target_compile_definitions(rumi_exe PRIVATE USE_NCCL)
            message(STATUS "NCCL/RCCL allgathers auto-enabled: ${NCCL_LIBRARY}")
        endif()
    endif()
endif()
# Compatibility symlink nbody-kokkos -> rumi in the build directory
add_custom_command(TARGET rumi_exe POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E create_symlink $<TARGET_FILE_NAME:rumi_exe> $<TARGET_FILE_DIR:rumi_exe>/nbody-kokkos)
add_custom_target(nbody-kokkos DEPENDS rumi_exe)


# Static library for host codes (src/lib/rumi_lib.h): librumi.a, include/rumi_lib.h and rumi-lib.mk (the include and
# link flags for a Makefile host, e.g. GIZMO's STARS_INTEGRATED_BY_RUMI) under CMAKE_INSTALL_PREFIX. One host process
# runs it: built collisional, without MPI and HDF5, for the Kokkos backend of Kokkos_ROOT (OpenMP, CUDA or HIP).
option(BUILD_RUMI_LIBRARY "Build the RUMI++ library for host codes (needs ENABLE_COLLISIONAL)" OFF)
if(BUILD_RUMI_LIBRARY)
    if(NOT ENABLE_COLLISIONAL)
        message(FATAL_ERROR "BUILD_RUMI_LIBRARY needs ENABLE_COLLISIONAL=ON")
    endif()
    get_target_property(_rumi_exe_src rumi_exe SOURCES)
    set(_rumi_lib_src)
    foreach(f ${_rumi_exe_src})
        if(NOT f MATCHES "main\\.cpp$")
            list(APPEND _rumi_lib_src ${f})
        endif()
    endforeach()
    add_library(rumi STATIC ${_rumi_lib_src} ${SRC_DIR}/lib/rumi_lib.cpp)
    set(_rumi_mstar_libs "")
    if(ENABLE_MSTAR)
        target_link_libraries(rumi PUBLIC mstar::mstar)
        target_compile_definitions(rumi PRIVATE ENABLE_MSTAR)
        include(GNUInstallDirs)
        set(_rumi_mstar_libs "\$(RUMI_LIB_ROOT)/${CMAKE_INSTALL_LIBDIR}/$<TARGET_FILE_NAME:mstar> ")   # installed copy, relative to rumi-lib.mk
    endif()
    target_include_directories(rumi PRIVATE ${CMAKE_BINARY_DIR}/generated ${SRC_DIR}/core ${SRC_DIR}/gravity
                               ${SRC_DIR}/integrator ${SRC_DIR}/ic_gen ${SRC_DIR}/io ${SRC_DIR}/collisional ${SRC_DIR}/lib)
    target_compile_definitions(rumi PRIVATE ENABLE_COLLISIONAL)
    # MPI (RUMI++ ranks on a host sub-communicator, attach_comm) and HDF5 (save_state/load_state): the host's
    # libraries, so build with the host's MPI and (parallel) HDF5 modules
    if(USE_MPI)
        target_compile_definitions(rumi PRIVATE USE_MPI)
        target_link_libraries(rumi PUBLIC MPI::MPI_CXX)
        if(USE_NCCL AND NCCL_INCLUDE_DIR AND NCCL_LIBRARY)
            target_include_directories(rumi PRIVATE ${NCCL_INCLUDE_DIR})
            target_link_libraries(rumi PUBLIC ${NCCL_LIBRARY})
            target_compile_definitions(rumi PRIVATE USE_NCCL)
        endif()
    endif()
    if(USE_HDF5 AND HDF5_FOUND)
        target_include_directories(rumi PRIVATE ${HDF5_INCLUDE_DIRS})
        target_compile_definitions(rumi PRIVATE USE_HDF5 ${HDF5_DEFINITIONS})
    endif()
    target_compile_options(rumi PRIVATE -Wall -Wextra -Wno-unknown-pragmas
        $<$<CONFIG:Release>:-O3 -march=native> $<$<CONFIG:RelWithDebInfo>:-O2 -g -march=native> $<$<CONFIG:Debug>:-g -O0>)
    target_compile_features(rumi PRIVATE cxx_std_20)
    target_link_libraries(rumi PUBLIC Kokkos::kokkos)
    install(TARGETS rumi ARCHIVE DESTINATION lib)
    install(FILES ${SRC_DIR}/lib/rumi_lib.h DESTINATION include)
    # Backend link flags for a host that links with its own compiler driver (not through CMake)
    set(_rumi_backend "")
    if("OPENMP" IN_LIST Kokkos_DEVICES)
        if(TARGET OpenMP::OpenMP_CXX)
            get_target_property(_rumi_omp_libs OpenMP::OpenMP_CXX INTERFACE_LINK_LIBRARIES)
            if(_rumi_omp_libs)
                set(_rumi_omp_rpaths "")
                foreach(_omp_lib ${_rumi_omp_libs})
                    if(IS_ABSOLUTE "${_omp_lib}")
                        get_filename_component(_omp_dir "${_omp_lib}" DIRECTORY)
                        if(_omp_dir)
                            list(APPEND _rumi_omp_rpaths "-Wl,-rpath,${_omp_dir}")
                        endif()
                    endif()
                endforeach()
                list(REMOVE_DUPLICATES _rumi_omp_rpaths)
                string(JOIN " " _rumi_omp_str ${_rumi_omp_rpaths} ${_rumi_omp_libs})
                set(_rumi_backend "${_rumi_backend} ${_rumi_omp_str}")
            else()
                get_target_property(_rumi_omp_opts OpenMP::OpenMP_CXX INTERFACE_LINK_OPTIONS)
                if(_rumi_omp_opts)
                    string(JOIN " " _rumi_omp_str ${_rumi_omp_opts})
                    set(_rumi_backend "${_rumi_backend} ${_rumi_omp_str}")
                else()
                    set(_rumi_backend "${_rumi_backend} -fopenmp")
                endif()
            endif()
        else()
            set(_rumi_backend "${_rumi_backend} -fopenmp")
        endif()
    endif()
    if("CUDA" IN_LIST Kokkos_DEVICES)
        find_package(CUDAToolkit REQUIRED)
        set(_rumi_backend "${_rumi_backend} -L${CUDAToolkit_LIBRARY_DIR} -Wl,-rpath,${CUDAToolkit_LIBRARY_DIR} -lcudart -lcuda")
    endif()
    if("HIP" IN_LIST Kokkos_DEVICES)
        set(_rumi_backend "${_rumi_backend} -L$ENV{ROCM_PATH}/lib -Wl,-rpath,$ENV{ROCM_PATH}/lib -lamdhip64")
    endif()
    file(GENERATE OUTPUT ${CMAKE_BINARY_DIR}/rumi-lib.mk CONTENT
"# RUMI++ library ${Kokkos_DEVICES}: generated by CMake (BUILD_RUMI_LIBRARY)
RUMI_LIB_ROOT := \$(patsubst %/,%,\$(dir \$(abspath \$(lastword \$(MAKEFILE_LIST)))))
RUMI_LIB_DEVICES = ${Kokkos_DEVICES}
RUMI_LIB_INCL = -I\$(RUMI_LIB_ROOT)/include
RUMI_LIB_MPI = ${USE_MPI}
RUMI_LIB_HDF5 = ${HDF5_FOUND}
RUMI_LIB_LIBS = \$(RUMI_LIB_ROOT)/lib/librumi.a ${_rumi_mstar_libs}$<TARGET_FILE:Kokkos::kokkoscontainers> $<TARGET_FILE:Kokkos::kokkoscore> -ldl${_rumi_backend}
")
    install(FILES ${CMAKE_BINARY_DIR}/rumi-lib.mk DESTINATION .)
    add_dependencies(rumi nbody_git_version)
endif()

# Tests: `ctest --test-dir <build>` runs each case through tests/run_case.py (enable_testing() is at the top)
add_test(NAME units_unit COMMAND units-test)
add_test(NAME gw_recoil_unit COMMAND recoil-test)
add_test(NAME sse_vms_unit COMMAND sse-test)
add_test(NAME fmm_unit COMMAND fmm-test)
set_tests_properties(fmm_unit PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
add_test(NAME barnes_hut_tree_unit COMMAND tree-forces-test)
set_tests_properties(barnes_hut_tree_unit PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
add_test(NAME domain_particles_unit COMMAND domain-particles-test)
set_tests_properties(domain_particles_unit PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
if(USE_MPI AND MPI_FOUND)
    add_test(NAME domain_particles_mpi COMMAND ${MPIEXEC_EXECUTABLE} -n 4 --oversubscribe $<TARGET_FILE:domain-particles-test>)
    set_tests_properties(domain_particles_mpi PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
endif()
find_package(Python3 COMPONENTS Interpreter REQUIRED)
# Parameter table (src/core/params.cpp) against docs/CONFIG.md, config.txt, the cfg.get_* reads and the NBODY_* getenvs
add_test(NAME config_table COMMAND Python3::Interpreter ${CMAKE_SOURCE_DIR}/scripts/gen_config_md.py --check)
set(_COLLISIONLESS_CASES
    kepler_e09 kepler_e0 frost4_e09 frost4_e099 planets_hhs planets_fsi floor_binary_e0 floor_planets
    frost4_e09_cpu barnes_hut_fsi fmm_fsi particle_file_roundtrip nbody_units_g1 tree_dt_softened)
set(_COLLISIONAL_CASES
    mergers_gpu_path mergers_cpu_path logh_big_group
    pn1_global_single_rank
    binaries_timestep pn_logh_books
    mergers_sse binaries50_detected triples_detected
    cc_pn1_wide cc_binaries50 cc_min_binaries50 cc_vs_plain_binaries50 cc_consistent_binaries50 force_err_injection cm_cpu_vs_device cc_cm_consistent
    cm_eps_tidal_sampling cm_eps_cpu_vs_device pn_bh_only flyby_group_floor weak_split_bh_binary c19_secular_peri c21_sdar_outside_tide cmtide_res_s202 cmtide_detuned cmtide_kozai cmv_recoil_remnant tidal_floor_bh_binary sec_inner_s432 sec_inner_s1025 sec_inner_s3047 sec_inner_merge c24_triple_gw dense_core_split triple_id_order secular_triples_off sec_triple_energy adv_kozai_triple secular_omega0_steps spin_precession spin_j spin_j_pn1 ic_binaries_no_mergers eta_jerk0_fsi va_without_grad restart_halves_va secular_stellar_no_pn secular_bh_tight_steps logh_hierarchy_complete
    sdar_kozai_triple sdar_f3_flyby sdar_pn_kappa1 gauss_irk_quad22 gauss_irk_s1744
    cm_eps_tidal_components flyby_member_com ngb_mass_scaling
    coll_headon_triple coll_contact_flyby coll_contact_flyby_logh coll_tde_parabolic coll_tde_accretion fryer_rapid_gap pn_boost_logh pn_boost_secular wide_binaries_ngb gbs_deuflhard_pn cluster_diag tidal_ref_orbit tidal_pointmass_orbit tidal_loghalo_cored tidal_energy_books tidal_jacobi_escapers isolated_escapers ss_companion_flyby int_pos_flyby quad22_sdar grad_only_planets bh_merge_radius_fc bh_merge_radius_total coll_mass_loss coll_bh_isco gw_merger natal_kicks_ns natal_kicks_fallback sse_books
    tree_dt_binaries tree_dt_binaries_host tree_dt_binaries_cm tree_dt_binaries50 tree_dt_triples tree_dt_mergers tree_default_on
    tree_dt_tidal tree_dt_tidal_host tree_dt_tidal_cm
    host_subtree_mergers host_subtree_binaries host_subtree_triples gbs_stage_par_identical print_interval_identical
    triple_stability ic_mass_size_rh ic_binary_com_virial ic_r_break
    secular_drift_e0 secular_drift_e1e-8
    kepler2_norb05 kepler2_norb2 kepler2_hyperbolic kepler2_contact
    fmm_hhs_collisional fmm_potential_and_preset domain_let_hhs_collisional profile_accounting)
set(_ACTIVE_CASES ${_COLLISIONLESS_CASES})
if(ENABLE_COLLISIONAL)
    list(APPEND _ACTIVE_CASES ${_COLLISIONAL_CASES})
endif()
foreach(case ${_ACTIVE_CASES})
    add_test(NAME ${case} COMMAND Python3::Interpreter ${CMAKE_SOURCE_DIR}/tests/run_case.py
             $<TARGET_FILE:rumi_exe> ${case})
    # Few-body cases: host threads only add overhead (and timeouts); every incremental pid-map update is
    # checked against a full rebuild, every subsystem must be advanced exactly once per subsystem call, the PN
    # evaluations of LogH (cached geometry) must equal the direct EIH functions bit for bit, and every cached stellar
    # type and radius (stellar_cache.h) must equal the device value
    set_tests_properties(${case} PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1;NBODY_CHECK_PIDMAP=1;NBODY_CHECK_SUBSYS=1;NBODY_CHECK_EIH=1;NBODY_CHECK_STELLAR_CACHE=1")
endforeach()
if(ENABLE_COLLISIONAL)
    add_test(NAME kepler_drift_unit COMMAND Python3::Interpreter ${CMAKE_SOURCE_DIR}/tests/run_case.py
             $<TARGET_FILE:kepler-test> kepler_drift_unit)
    add_test(NAME pn1_energy_consistency COMMAND pn-energy-test)
    add_test(NAME pn_highorder COMMAND pn-highorder-test)
    add_test(NAME pn_geom_bitwise COMMAND pn-geom-test)
    add_test(NAME spin_pn_consistency COMMAND spin-pn-test)
    add_test(NAME secular_pn COMMAND secular-pn-test)
    add_test(NAME secular_triple COMMAND secular-triple-test)
    add_test(NAME gbs_eta_floor COMMAND gbs-eta-floor-test)
    add_test(NAME kepler_near_parabolic COMMAND kepler-near-parabolic-test)
    add_test(NAME logh_symplectic COMMAND symplectic-test)
    add_test(NAME gauss_irk COMMAND gauss-irk-test)
endif()
add_test(NAME grad_force_consistency COMMAND grad-force-test)
# MSTAR subsystems in the cluster code (NBODY_MSTAR=1; the cases skip without the module)
if(ENABLE_MSTAR)
    # MSTAR against RUMI++'s LogH + GBS (Newtonian few-body); the library's own tests are registered by extern/mstar
    add_executable(mstar-vs-logh ${CMAKE_CURRENT_SOURCE_DIR}/tests/mstar_vs_logh.cpp ${SRC_DIR}/collisional/gbs.cpp
                   ${SRC_DIR}/collisional/logh.cpp ${SRC_DIR}/collisional/logh_step.cpp
                   ${SRC_DIR}/collisional/post_newtonian_core.cpp ${SRC_DIR}/collisional/kepler.cpp)
    target_include_directories(mstar-vs-logh PRIVATE ${SRC_DIR}/collisional ${SRC_DIR}/core)
    target_link_libraries(mstar-vs-logh mstar::mstar)
    target_compile_features(mstar-vs-logh PRIVATE cxx_std_20)
    add_test(NAME mstar_vs_logh COMMAND mstar-vs-logh)
    set_tests_properties(mstar_vs_logh PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
    foreach(case mstar_big_group mstar_coll_group mstar_imbh_cusp mstar_imbh_cusp_tide mstar_dense_core
                 mstar_imbh_cusp300)
        add_test(NAME ${case} COMMAND Python3::Interpreter ${CMAKE_SOURCE_DIR}/tests/run_case.py
                 $<TARGET_FILE:rumi_exe> ${case})
        set_tests_properties(${case} PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT
            "OMP_NUM_THREADS=1;OMP_PROC_BIND=false;NBODY_CHECK_PIDMAP=1;NBODY_CHECK_SUBSYS=1;NBODY_CHECK_STELLAR_CACHE=1")
    endforeach()
endif()
if(USE_MPI)
    foreach(case spin_mpi2 mergers_mpi2 mpi_1v2 rankcount_binaries rankcount_mergers rankcount_triples rankcount_natal_kicks rankcount_fmm_hhs rankcount_fmm_hhs_all rankcount_fmm_hhs_all_depths rankcount_fmm_potential rankcount_hhs_cc)
        add_test(NAME ${case} COMMAND Python3::Interpreter ${CMAKE_SOURCE_DIR}/tests/run_case.py
                 $<TARGET_FILE:rumi_exe> ${case})
        set_tests_properties(${case} PROPERTIES
                             ENVIRONMENT "NBODY_TEST_LAUNCHER=${MPIEXEC_EXECUTABLE} -n 2 --oversubscribe;OMP_NUM_THREADS=1;NBODY_CHECK_PIDMAP=1;NBODY_CHECK_SUBSYS=1;NBODY_CHECK_STELLAR_CACHE=1")
    endforeach()
    add_test(NAME domain_let_hhs_mpi4 COMMAND Python3::Interpreter ${CMAKE_SOURCE_DIR}/tests/run_case.py
             $<TARGET_FILE:rumi_exe> domain_let_hhs_collisional)
    set_tests_properties(domain_let_hhs_mpi4 PROPERTIES
                         ENVIRONMENT "NBODY_TEST_LAUNCHER=${MPIEXEC_EXECUTABLE} -n 4 --oversubscribe;OMP_NUM_THREADS=1;NBODY_CHECK_PIDMAP=1;NBODY_CHECK_SUBSYS=1;NBODY_CHECK_STELLAR_CACHE=1")
endif()

# Restart files and snapshots (src/io): bit-identical continuation, snapshot round trip, LUNA's reader
if(USE_HDF5 AND HDF5_FOUND)
    add_executable(h5-roundtrip ${CMAKE_CURRENT_SOURCE_DIR}/tests/h5_roundtrip.cpp ${SRC_DIR}/io/h5_util.cpp)
    target_include_directories(h5-roundtrip PRIVATE ${SRC_DIR}/io ${HDF5_INCLUDE_DIRS})
    target_link_libraries(h5-roundtrip ${HDF5_C_LIBRARIES})
    if(USE_MPI AND MPI_FOUND)
        target_link_libraries(h5-roundtrip MPI::MPI_CXX)
    endif()
    target_compile_features(h5-roundtrip PRIVATE cxx_std_20)
    add_dependencies(rumi_exe h5-roundtrip)
    # LUNA_PYTHON: a Python in which LUNA imports, for the luna_reader case (skipped if empty)
    set(LUNA_PYTHON "" CACHE FILEPATH "Python with LUNA importable (luna_reader test)")
    foreach(case restart_binaries restart_walltime restart_triples stall_capture restart_mergers restart_ngb_mergers restart_tidal restart_mergers_sse restart_natal_kicks restart_pn_logh
                 restart_spin restart_secular restart_secular_triple restart_sdar restart_tidal_sampling restart_cm_velocity restart_spin_imbh
                 restart_fsi snapshot_roundtrip snapshot_cluster_header hdf5_ic_roundtrip luna_reader gw_restart gw_off_identical)
        add_test(NAME ${case} COMMAND Python3::Interpreter ${CMAKE_SOURCE_DIR}/tests/run_case.py
                 $<TARGET_FILE:rumi_exe> ${case})
        set_tests_properties(${case} PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT
            "OMP_NUM_THREADS=1;NBODY_CHECK_PIDMAP=1;NBODY_CHECK_SUBSYS=1;NBODY_CHECK_EIH=1;LUNA_PYTHON=${LUNA_PYTHON}")
    endforeach()
    if(USE_MPI)
        foreach(case restart_mpi2 restart_mpi2_mergers)
            add_test(NAME ${case} COMMAND Python3::Interpreter ${CMAKE_SOURCE_DIR}/tests/run_case.py
                     $<TARGET_FILE:rumi_exe> ${case})
            set_tests_properties(${case} PROPERTIES ENVIRONMENT
                "NBODY_TEST_LAUNCHER=${MPIEXEC_EXECUTABLE} -n 2 --oversubscribe;OMP_NUM_THREADS=1;NBODY_CHECK_PIDMAP=1;NBODY_CHECK_SUBSYS=1")
        endforeach()
    endif()
endif()


# Enzyme autodiff tests (tests/enzyme, docs/ENZYME.md): compiled with a clang matching the plugin (LLVM 18), not CXX
option(RUMI_ENZYME_TESTS "Build and register the Enzyme autodiff tests (needs ENZYME_CLANG and ENZYME_PLUGIN)" OFF)
if(RUMI_ENZYME_TESTS)
    set(ENZYME_CLANG "clang++" CACHE FILEPATH "clang++ of the LLVM the Enzyme plugin was built against (18)")
    set(ENZYME_PLUGIN "" CACHE FILEPATH "ClangEnzyme-18.so")
    if(NOT EXISTS "${ENZYME_PLUGIN}")
        message(FATAL_ERROR "RUMI_ENZYME_TESTS: set ENZYME_PLUGIN to ClangEnzyme-18.so (docs/ENZYME.md)")
    endif()
    find_program(ENZYME_CLANG_PATH NAMES ${ENZYME_CLANG} REQUIRED)
    get_filename_component(ENZYME_CLANG_BIN "${ENZYME_CLANG_PATH}" DIRECTORY)
    get_filename_component(ENZYME_CLANG_LIB "${ENZYME_CLANG_BIN}/../lib" ABSOLUTE)   # libomp at run time
    file(GLOB ENZYME_TEST_HEADERS ${SRC_DIR}/core/*.h ${SRC_DIR}/gravity/*.h ${SRC_DIR}/collisional/*.h
         ${CMAKE_CURRENT_SOURCE_DIR}/tests/enzyme/symplectic/*.h)
    set(ENZYME_OUT ${CMAKE_BINARY_DIR}/enzyme)
    file(MAKE_DIRECTORY ${ENZYME_OUT})
    set(ENZYME_OUTPUTS "")
    # name | source | extra sources, comma separated (the tests #include the code they differentiate where possible)
    set(ENZYME_TESTS
        "gradient_numerics|tests/enzyme/gradient_numerics.cpp|"
        "grad_force|tests/enzyme/grad_force.cpp|"
        "logh_step|tests/enzyme/logh_step.cpp|"
        "spin_consistency|tests/enzyme/spin_consistency.cpp|"
        "pn_rr_balance|tests/enzyme/pn_rr_balance.cpp|src/collisional/secular.cpp,src/collisional/kepler.cpp"
        "symp_fsi|tests/enzyme/symplectic/symp_fsi.cpp|"
        "symp_kepler|tests/enzyme/symplectic/symp_kepler.cpp|")
    foreach(t ${ENZYME_TESTS})
        string(REPLACE "|" ";" f "${t}")
        list(GET f 0 name)
        list(GET f 1 src)
        list(GET f 2 extra_csv)
        string(REPLACE "," ";" extra_rel "${extra_csv}")
        set(extra "")
        foreach(e ${extra_rel})
            list(APPEND extra ${CMAKE_CURRENT_SOURCE_DIR}/${e})
        endforeach()
        add_custom_command(OUTPUT ${ENZYME_OUT}/${name}
            COMMAND ${ENZYME_CLANG_PATH} -std=c++20 -O2 -fopenmp -fplugin=${ENZYME_PLUGIN} -Wno-everything
                    "-I$<JOIN:$<TARGET_PROPERTY:Kokkos::kokkos,INTERFACE_INCLUDE_DIRECTORIES>,;-I>"
                    -I${SRC_DIR}/core -I${SRC_DIR}/gravity -I${SRC_DIR}/collisional
                    ${CMAKE_CURRENT_SOURCE_DIR}/${src} ${extra} -o ${ENZYME_OUT}/${name} -Wl,-rpath,${ENZYME_CLANG_LIB}
            DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${src} ${extra} ${ENZYME_TEST_HEADERS}
            COMMENT "Enzyme test ${name}" COMMAND_EXPAND_LISTS VERBATIM)
        list(APPEND ENZYME_OUTPUTS ${ENZYME_OUT}/${name})
        add_test(NAME enzyme_${name} COMMAND ${ENZYME_OUT}/${name})
    endforeach()
    add_test(NAME enzyme_symp_kepler_parabolic COMMAND ${ENZYME_OUT}/symp_kepler f)
    add_custom_target(enzyme-tests ALL DEPENDS ${ENZYME_OUTPUTS})
endif()

# Shared internal static library fallback when BUILD_RUMI_LIBRARY=OFF (used by rumi_lib_unit and ketju_reference)
if(ENABLE_COLLISIONAL)
    if(TARGET rumi)
        set(_rumi_test_lib rumi)
    else()
        get_target_property(_ref_exe_src rumi_exe SOURCES)
        list(FILTER _ref_exe_src EXCLUDE REGEX "main\\.cpp$")
        add_library(rumi-ketju-ref STATIC ${_ref_exe_src} ${SRC_DIR}/lib/rumi_lib.cpp)
        target_include_directories(rumi-ketju-ref PRIVATE ${CMAKE_BINARY_DIR}/generated ${SRC_DIR}/core ${SRC_DIR}/gravity
                                   ${SRC_DIR}/integrator ${SRC_DIR}/ic_gen ${SRC_DIR}/io ${SRC_DIR}/collisional ${SRC_DIR}/lib)
        target_compile_definitions(rumi-ketju-ref PRIVATE ENABLE_COLLISIONAL)
        if(USE_MPI)
            target_compile_definitions(rumi-ketju-ref PRIVATE USE_MPI)
            target_link_libraries(rumi-ketju-ref PUBLIC MPI::MPI_CXX)
            if(USE_NCCL AND NCCL_INCLUDE_DIR AND NCCL_LIBRARY)
                target_include_directories(rumi-ketju-ref PRIVATE ${NCCL_INCLUDE_DIR})
                target_link_libraries(rumi-ketju-ref PUBLIC ${NCCL_LIBRARY})
                target_compile_definitions(rumi-ketju-ref PRIVATE USE_NCCL)
            endif()
        endif()
        if(USE_HDF5 AND HDF5_FOUND)
            target_include_directories(rumi-ketju-ref PRIVATE ${HDF5_INCLUDE_DIRS})
            target_compile_definitions(rumi-ketju-ref PRIVATE USE_HDF5 ${HDF5_DEFINITIONS})
            target_link_libraries(rumi-ketju-ref PUBLIC ${HDF5_C_LIBRARIES})
        endif()
        target_compile_options(rumi-ketju-ref PRIVATE -Wno-unknown-pragmas $<$<CONFIG:Release>:-O3 -march=native>)
        target_compile_features(rumi-ketju-ref PRIVATE cxx_std_20)
        target_link_libraries(rumi-ketju-ref PUBLIC Kokkos::kokkos)
        if(ENABLE_MSTAR)
            target_link_libraries(rumi-ketju-ref PUBLIC mstar::mstar)
            target_compile_definitions(rumi-ketju-ref PRIVATE ENABLE_MSTAR)
        endif()
        add_dependencies(rumi-ketju-ref nbody_git_version)
        set(_rumi_test_lib rumi-ketju-ref)
    endif()

    # Direct C++ API test for rumi_lib.h (tests/rumi_lib_test.cpp; ctest rumi_lib_unit)
    add_executable(rumi-lib-test ${CMAKE_CURRENT_SOURCE_DIR}/tests/rumi_lib_test.cpp)
    target_include_directories(rumi-lib-test PRIVATE ${SRC_DIR}/lib ${SRC_DIR}/core ${SRC_DIR}/io ${SRC_DIR}/collisional)
    target_compile_definitions(rumi-lib-test PRIVATE ENABLE_COLLISIONAL)
    if(ENABLE_MSTAR)
        target_compile_definitions(rumi-lib-test PRIVATE ENABLE_MSTAR)
    endif()
    if(USE_MPI)
        target_compile_definitions(rumi-lib-test PRIVATE USE_MPI)
    endif()
    target_compile_features(rumi-lib-test PRIVATE cxx_std_20)
    target_link_libraries(rumi-lib-test ${_rumi_test_lib})
    if(USE_HDF5 AND HDF5_FOUND)
        target_compile_definitions(rumi-lib-test PRIVATE USE_HDF5)
        if(TARGET rumi)
            target_link_libraries(rumi-lib-test ${HDF5_C_LIBRARIES})
        endif()
    endif()
    add_test(NAME rumi_lib_unit COMMAND rumi-lib-test)
    set_tests_properties(rumi_lib_unit PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")

    # GIZMO, KETJU, and classic literature hard few-body benchmarks (tests/fewbody_literature_test.cpp; ctest fewbody_literature)
    add_executable(fewbody-literature-test ${CMAKE_CURRENT_SOURCE_DIR}/tests/fewbody_literature_test.cpp)
    target_include_directories(fewbody-literature-test PRIVATE
        ${SRC_DIR}/lib ${SRC_DIR}/core ${SRC_DIR}/collisional ${SRC_DIR}/gravity ${SRC_DIR}/integrator)
    target_compile_definitions(fewbody-literature-test PRIVATE ENABLE_COLLISIONAL)
    target_compile_features(fewbody-literature-test PRIVATE cxx_std_20)
    target_link_libraries(fewbody-literature-test ${_rumi_test_lib})
    if(ENABLE_MSTAR)
        target_compile_definitions(fewbody-literature-test PRIVATE ENABLE_MSTAR)
        target_link_libraries(fewbody-literature-test mstar::mstar)
    endif()
    if(USE_HDF5 AND HDF5_FOUND AND TARGET rumi)
        target_link_libraries(fewbody-literature-test ${HDF5_C_LIBRARIES})
    endif()
    add_test(NAME fewbody_literature COMMAND fewbody-literature-test)
    set_tests_properties(fewbody_literature PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
endif()

# KETJU integrator unit-test cases (tests/mstar_reference/README.md): integration and mergers through the library path
# (HHS + LogH/GBS), MST construction through build_mst; cases RUMI++ cannot express exit 77 (skipped)
option(RUMI_KETJU_REFERENCE_TESTS "Build and register the KETJU reference cases (tests/mstar_reference; needs ENABLE_COLLISIONAL)" ON)
if(RUMI_KETJU_REFERENCE_TESTS AND ENABLE_COLLISIONAL)
    set(_ketju_ref_lib ${_rumi_test_lib})
    add_executable(mstar-reference-test ${CMAKE_CURRENT_SOURCE_DIR}/tests/mstar_reference/mstar_reference_test.cpp
                   ${CMAKE_CURRENT_SOURCE_DIR}/tests/mstar_reference/mstar_reference_adapter.cpp)
    target_include_directories(mstar-reference-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/mstar_reference
                               ${SRC_DIR}/core ${SRC_DIR}/gravity ${SRC_DIR}/collisional ${SRC_DIR}/lib)
    target_compile_definitions(mstar-reference-test PRIVATE ENABLE_COLLISIONAL)
    target_compile_features(mstar-reference-test PRIVATE cxx_std_20)
    target_link_libraries(mstar-reference-test ${_ketju_ref_lib})
    if(TARGET rumi AND USE_HDF5 AND HDF5_FOUND)   # librumi.a leaves HDF5 to the host (rumi-lib.mk)
        target_link_libraries(mstar-reference-test ${HDF5_C_LIBRARIES})
    endif()
    file(GLOB KETJU_REFERENCE_CASES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/mstar_reference/data/*.txt)
    foreach(f ${KETJU_REFERENCE_CASES})
        get_filename_component(case ${f} NAME_WE)
        file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/ketju_reference/${case})
        add_test(NAME ketju_ref_${case} COMMAND mstar-reference-test ${f}
                 WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/ketju_reference/${case})
        set_tests_properties(ketju_ref_${case} PROPERTIES SKIP_RETURN_CODE 77 LABELS ketju_reference
                             ENVIRONMENT "OMP_NUM_THREADS=1")
    endforeach()
    # KETJU's own call pattern, one call over the whole interval: the Peters shortcut must not merge a binary without
    # radiation reaction (PN_ORDER without 2.5PN)
    add_test(NAME ketju_ref_binary_no_pn_one_host_step COMMAND mstar-reference-test
             ${CMAKE_CURRENT_SOURCE_DIR}/tests/mstar_reference/data/binary_no_pn.txt
             WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/ketju_reference/binary_no_pn)
    set_tests_properties(ketju_ref_binary_no_pn_one_host_step PROPERTIES SKIP_RETURN_CODE 77 LABELS ketju_reference
                         ENVIRONMENT "OMP_NUM_THREADS=1;KETJU_REF_HOST_STEPS=1")
endif()

# External SHA-256-locked N-body reference trajectories ($NUMERICAL_REFERENCE_SOLUTIONS / $LUNA_REFERENCE_SOLUTIONS;
# skips with code 77 when the external repository is absent)
add_test(NAME nbody_reference_solutions COMMAND Python3::Interpreter
         ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_reference_solutions.py $<TARGET_FILE:rumi_exe>)
set_tests_properties(nbody_reference_solutions PROPERTIES SKIP_RETURN_CODE 77
                     ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
