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

cmake_minimum_required(VERSION 3.21 FATAL_ERROR)

if(NOT DEFINED ROCM_PATH)
  if(DEFINED ENV{ROCM_PATH})
    set(ROCM_PATH $ENV{ROCM_PATH})
  else()
    set(ROCM_PATH /opt/rocm)
  endif()
endif()

# Consider removing this in the future
# This should appear before the project command, because it does not use FORCE
set(CMAKE_INSTALL_PREFIX ${ROCM_PATH} CACHE PATH "Install path prefix, prepended onto install directories")

# HIP sources are compiled with amdclang++; this must be set before the project command
if(NOT DEFINED CMAKE_HIP_COMPILER AND NOT DEFINED ENV{HIPCXX})
  set(CMAKE_HIP_COMPILER "${ROCM_PATH}/bin/amdclang++" CACHE FILEPATH "HIP compiler")
endif()
# A preset HIP platform keeps CMake and hip-config from querying hipconfig
set(CMAKE_HIP_PLATFORM "amd" CACHE STRING "HIP platform")
set(HIP_PLATFORM "amd")

# CMake modules
list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)

# Set a default build type if none was specified
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  message(STATUS "Setting build type to 'Release' as none was specified.")
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Choose the type of build." FORCE)
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "" "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

# Honor per-config flags in try_compile() source-file signature. cmake v3.7 and up
if(POLICY CMP0066)
  cmake_policy(SET CMP0066 NEW)
endif()

# rocHPCG project
project(rochpcg LANGUAGES CXX HIP)

# Force library install path to lib (CentOS 7 defaults to lib64)
set(CMAKE_INSTALL_LIBDIR "lib" CACHE INTERNAL "Installation directory for libraries" FORCE)

# Build flags
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)

# Build options
option(HPCG_DEBUG "Compile with modest debugging turned on" OFF)
option(HPCG_DETAILED_DEBUG "Compile with voluminous debugging information turned on" OFF)
option(HPCG_DETAILED_TIMING "Enable detail timers" OFF)
option(HPCG_REFERENCE "Build reference mode" OFF)
option(BUILD_TEST "Build rocHPCG single-node test" OFF)

# Optimization options
option(OPT_MEMMGMT "Build with memory management module" ON)
option(OPT_DEFRAG "Build with memory management defragmentation" ON)
option(OPT_TDM_SPMV "Use tensor DMA for interior SpMV on supported gfx1250 builds" ON)
option(OPT_TDM_SYMGS "Use tensor DMA for eligible smoother sweeps on supported gfx1250 builds" ON)
option(GPU_AWARE_MPI "Enable use of GPU-Aware MPI functionality" OFF)

# roctx Markers
option(OPT_ROCTX "Enable rocTX markers" OFF)

# Dependencies
include(cmake/Dependencies.cmake)

# Honor CMake HIP target lists that include gfx1250 before the HIP package
# can cache the host's GPU targets. Keep explicit and legacy overrides.
set(tdm_arch_regex "gfx1250(-strict)?|gfx12-5-generic")
if(NOT DEFINED GPU_TARGETS AND NOT DEFINED AMDGPU_TARGETS
   AND CMAKE_HIP_ARCHITECTURES MATCHES "(^|;)(${tdm_arch_regex})(:|;|$)")
  set(GPU_TARGETS "${CMAKE_HIP_ARCHITECTURES}" CACHE STRING "GPU architectures to build for")
endif()

# Find HIP package
find_package(hip REQUIRED CONFIG)
find_package(rocprim REQUIRED)

# GPU arch targets
if(AMDGPU_TARGETS AND NOT GPU_TARGETS)
  message( DEPRECATION "AMDGPU_TARGETS use is deprecated. Use GPU_TARGETS." )
endif()
set(AMDGPU_TARGETS "gfx900;gfx906" CACHE STRING "List of specific machine types for library to target")
if(hip_VERSION VERSION_GREATER_EQUAL "3.7")
  set(AMDGPU_TARGETS "${AMDGPU_TARGETS};gfx908")
endif()
if(hip_VERSION VERSION_GREATER_EQUAL "4.3")
  set(AMDGPU_TARGETS "${AMDGPU_TARGETS};gfx90a")
endif()
if (hip_VERSION VERSION_GREATER_EQUAL "5.7")
  set(AMDGPU_TARGETS "${AMDGPU_TARGETS};gfx942")
endif()
if (hip_VERSION VERSION_GREATER_EQUAL "6.5")
  set(AMDGPU_TARGETS "${AMDGPU_TARGETS};gfx950;gfx1100")
endif()
# Don't force, as users should be able to override GPU_TARGETS at the command line if desired
set(GPU_TARGETS "${AMDGPU_TARGETS}" CACHE STRING "GPU architectures to build for")

# Setup version
rocm_setup_version(VERSION 0.10.0)

# rocHPCG source directory
add_subdirectory(src)
