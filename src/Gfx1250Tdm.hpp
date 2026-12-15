/* ************************************************************************
 * Copyright (c) 2019-2026 Advanced Micro Devices, Inc.
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 *    list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *    this list of conditions and the following disclaimer in the documentation
 *    and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *    may be used to endorse or promote products derived from this software without
 *    specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 * WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.
 * IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT,
 * INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
 * BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA,
 * OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
 * WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 * ************************************************************************ */

#pragma once

#include "Geometry.hpp"
#include "utils.hpp"

#include <cstdint>
#include <hip/hip_runtime.h>

#if __has_include(<hip/amd_detail/amd_gfx1250_TDM.h>)
#define HPCG_TDM_DISPATCH
#if (defined(__gfx1250__) || defined(__gfx1250_strict__) || defined(__gfx12_5_generic__)) && \
    __has_builtin(__builtin_amdgcn_tensor_load_to_lds) && __has_builtin(__builtin_amdgcn_s_wait_tensorcnt)
#include <hip/amd_detail/amd_gfx1250_TDM.h>
#include <rocprim/intrinsics/warp_shuffle.hpp>
#define HPCG_TDM_DEVICE
#endif

namespace gfx1250_tdm
{
// The header can exist on the host even when the active code object in a
// multi-architecture build has no TDM instructions. Query that object once.
static __device__ __constant__ bool compiled =
#ifdef HPCG_TDM_DEVICE
    sizeof(index_int_t) == sizeof(uint32_t);
#else
    false;
#endif

static bool available()
{
    static thread_local int cached_device = -1;
    static thread_local bool supported = false;
    int device;
    HIP_CHECK(hipGetDevice(&device));
    if(device != cached_device)
    {
        supported = false;
        if(ArchStartsWith("gfx1250"))
            HIP_CHECK(hipMemcpyFromSymbol(&supported, HIP_SYMBOL(compiled), sizeof(supported)));
        cached_device = device;
    }
    return supported;
}

#ifdef HPCG_TDM_DEVICE
// All panel kernels use one-dimensional blocks. Broadcast lane zero's index
// so the compiler can branch once per wave instead of masking individual lanes.
__device__ __forceinline__ bool producer_wave()
{
    return rocprim::warp_readfirstlane(static_cast<unsigned>(threadIdx.x)) == 0;
}

// All threads, including tail lanes, must call this. The issuer drains its own
// copies; the rendezvous also keeps it from recycling a panel still in use.
__device__ __forceinline__ void wait_panel_ready()
{
    __builtin_amdgcn_s_wait_tensorcnt(0);
    __syncthreads();
}

// Copy consecutive ELL slots into LDS. Each global slot has pitch m, while
// the LDS copy packs only the live rows of a tail. Move doubles as dword pairs.
template <typename T>
__device__ __forceinline__ void load_rectangle(T* dst, const T* src, unsigned m,
                                               unsigned rows, unsigned slots)
{
    constexpr unsigned words = sizeof(T) / sizeof(uint32_t);
    gfx1250_TDM_GROUP0 addr{};
    addr.globalAddr(reinterpret_cast<uintptr_t>(src));
    addr.ldsAddr(static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dst)));
    gfx1250_TDM_GROUP1 shape{};
    shape.dataSize(2); // 32-bit elements
    shape.tensorDim0(rows * words);
    shape.tileDim0(rows * words);
    shape.tensorDim1(slots);
    shape.tileDim1(slots);
    // Callers check m <= INT_MAX. Some HIP headers shift a 32-bit argument
    // by 32 in tensorDim0Stride(); set its low dword directly.
    shape.m_tensor_dim0_stride_lo = m * words;
    const __hip_uint32x4 zero4{};
    const __hip_uint32x8 zero8{};
    __builtin_amdgcn_tensor_load_to_lds(addr.m_bitfield, shape.m_bitfield, zero4, zero4, zero8, 0);
}
#endif
} // namespace gfx1250_tdm
#endif
