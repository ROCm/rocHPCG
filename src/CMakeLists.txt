# Modifications (c) 2019-2026 Advanced Micro Devices, Inc.
#
# Redistribution and use in source and binary forms, with or without modification,
# are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
# 3. Neither the name of the copyright holder nor the names of its contributors
#    may be used to endorse or promote products derived from this software without
#    specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
# ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
# WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.
# IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT,
# INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
# BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA,
# OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
# WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

# This option only works for make/nmake and the ninja generators, but no reason it shouldn't be on all the time
# This tells cmake to create a compile_commands.json file that can be used with clang tooling or vim
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Configure a header file to pass the rocALUTION version
configure_file("${CMAKE_CURRENT_SOURCE_DIR}/Version.hpp.in"
               "${PROJECT_BINARY_DIR}/include/Version.hpp"
)

# HPCG HIP sources
set(rochpcg_hip_source
  ComputeDotProduct.cpp
  ComputeSPMV.cpp
  ComputeSYMGS.cpp
  ComputeProlongation.cpp
  ComputeResidual.cpp
  ComputeRestriction.cpp
  ComputeWAXPBY.cpp
  ExchangeHalo.cpp
  GenerateCoarseProblem.cpp
  GenerateProblem.cpp
  MultiColoring.cpp
  Permute.cpp
  SetupHalo.cpp
  SparseMatrix.cpp
  TestCG.cpp
)

# HPCG sources
set(rochpcg_source
  CG.cpp
  CG_ref.cpp
  CheckAspectRatio.cpp
  CheckProblem.cpp
  ComputeDotProduct_ref.cpp
  ComputeMG.cpp
  ComputeMG_ref.cpp
  ComputeOptimalShapeXYZ.cpp
  ComputeProlongation_ref.cpp
  ComputeRestriction_ref.cpp
  ComputeSPMV_ref.cpp
  ComputeSYMGS_ref.cpp
  ComputeWAXPBY_ref.cpp
  GenerateGeometry.cpp
  init.cpp
  Memory.cpp
  MixedBaseCounter.cpp
  OptimizeProblem.cpp
  OutputFile.cpp
  ReadHpcgDat.cpp
  ReportResults.cpp
  TestNorms.cpp
  TestSymmetry.cpp
  WriteProblem.cpp
  YAML_Doc.cpp
  YAML_Element.cpp
  finalize.cpp
  mytimer.cpp
)

# Flag source files as hip source files
set_source_files_properties(${rochpcg_hip_source} PROPERTIES LANGUAGE HIP)

# Compiler flags
list(APPEND rochpcg_hip_flags -O3 -march=native -Wno-unused-command-line-argument -Wno-duplicate-decl-specifier -ffp-contract=fast -ffast-math -funsafe-math-optimizations)
list(APPEND rochpcg_host_flags -O3 -march=native)

if (CMAKE_BUILD_TYPE STREQUAL "Debug")
list(APPEND rochpcg_hip_flags -g)
list(APPEND rochpcg_host_flags -g)
endif()

# Target executable
if(BUILD_TEST)
  add_executable(rochpcg ${rochpcg_source} rochpcg_gtest_main.cpp test_rochpcg.cpp ${rochpcg_hip_source})
else()
  add_executable(rochpcg ${rochpcg_source} main.cpp ${rochpcg_hip_source})
endif()

target_compile_options(rochpcg PRIVATE
                       "$<$<COMPILE_LANGUAGE:CXX>:${rochpcg_host_flags}>"
                       "$<$<COMPILE_LANGUAGE:HIP>:${rochpcg_hip_flags}>")

# Support only for contiguous arrays
target_compile_definitions(rochpcg PRIVATE HPCG_CONTIGUOUS_ARRAYS)

if(HPCG_DEBUG)
  target_compile_definitions(rochpcg PRIVATE HPCG_DEBUG)
endif()

if(HPCG_DETAILED_DEBUG)
  target_compile_definitions(rochpcg PRIVATE HPCG_DETAILED_DEBUG)
endif()

if(HPCG_DETAILED_TIMING)
  target_compile_definitions(rochpcg PRIVATE HPCG_DETAILED_TIMING)
endif()

if(HPCG_REFERENCE)
  target_compile_definitions(rochpcg PRIVATE HPCG_REFERENCE)
endif()

if(BUILD_TEST)
  target_compile_definitions(rochpcg PRIVATE GOOGLE_TEST)
endif()

# Optimization definitions
if(OPT_MEMMGMT)
  target_compile_definitions(rochpcg PRIVATE HPCG_MEMMGMT)
endif()
if(OPT_DEFRAG)
  target_compile_definitions(rochpcg PRIVATE DEFRAG_OPT)
endif()
if(GPU_TARGETS MATCHES "(^|;)(${tdm_arch_regex}|native)(:|;|$)")
  if(OPT_TDM_SPMV)
    target_compile_definitions(rochpcg PRIVATE HPCG_TDM_SPMV)
  endif()
  if(OPT_TDM_SYMGS)
    target_compile_definitions(rochpcg PRIVATE HPCG_TDM_SYMGS)
  endif()
endif()
if(GPU_AWARE_MPI)
  target_compile_definitions(rochpcg PRIVATE GPU_AWARE_MPI)
endif()

# Target include directories
target_include_directories(rochpcg
                             PRIVATE
                               $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/include>
                               $<BUILD_INTERFACE:${HIP_INCLUDE_DIRS}>)

# HIP
target_link_libraries(rochpcg PRIVATE hip::host)

# Roctx
if(OPT_ROCTX)
  target_compile_definitions(rochpcg PRIVATE OPT_ROCTX)
  target_link_libraries(rochpcg PRIVATE "${ROCM_PATH}/lib/libroctx64.so")
endif()

# MPI
if(HPCG_MPI)
  target_link_libraries(rochpcg PRIVATE MPI::MPI_CXX libnuma::libnuma)
else()
  target_compile_definitions(rochpcg PRIVATE HPCG_NO_MPI)
endif()

# OpenMP
if(HPCG_OPENMP)
  target_link_libraries(rochpcg PRIVATE OpenMP::OpenMP_CXX)
  # Explicitly propagate OpenMP flags to the HIP linker to ensure
  # __kmpc_* symbols are resolved
  target_link_options(rochpcg PRIVATE ${OpenMP_CXX_FLAGS})
else()
  target_compile_definitions(rochpcg PRIVATE HPCG_NO_OPENMP)
endif()

# Target link libraries
target_link_libraries(rochpcg PRIVATE roc::rocprim)

if(BUILD_TEST)
  target_link_libraries(rochpcg PRIVATE GTest::GTest)
endif()




# Target properties
set_target_properties(rochpcg PROPERTIES VERSION ${rochpcg_VERSION})
set_property(TARGET rochpcg PROPERTY HIP_ARCHITECTURES ${GPU_TARGETS})
# The HIP linker can default to PIE even when the host C++ compiler does not.
set_property(TARGET rochpcg PROPERTY POSITION_INDEPENDENT_CODE ON)
if(BUILD_TEST)
  set_target_properties(rochpcg PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests")
  set_target_properties(rochpcg PROPERTIES OUTPUT_NAME "rochpcg-test")
  rocm_package_setup_component(clients)
  rocm_package_setup_client_component(tests)
  rocm_install(TARGETS rochpcg COMPONENT tests)
else()
  set_target_properties(rochpcg PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()
set_target_properties(rochpcg PROPERTIES DEBUG_POSTFIX "-d")

# Install targets
rocm_install_targets(TARGETS rochpcg
                     PREFIX rochpcg)

# Symbolic links
rocm_install_symlink_subdir(rochpcg)

# Package specific CPACK vars
rocm_package_add_dependencies(DEPENDS "hip-runtime-amd >= 4.5.0")
set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_CURRENT_SOURCE_DIR}/../LICENSE.md")

if(NOT CPACK_PACKAGING_INSTALL_PREFIX)
  set(CPACK_PACKAGING_INSTALL_PREFIX "${CMAKE_INSTALL_PREFIX}")
endif()

set(CPACK_RPM_EXCLUDE_FROM_AUTO_FILELIST_ADDITION "\${CPACK_PACKAGING_INSTALL_PREFIX}" "\${CPACK_PACKAGING_INSTALL_PREFIX}/include")

# Package name
set(package_name rochpcg)

rocm_create_package(
  NAME ${package_name}
  DESCRIPTION "ROCm HPCG application"
  MAINTAINER "rocHPCG Maintainer <rochpcg-maintainer@amd.com>")
