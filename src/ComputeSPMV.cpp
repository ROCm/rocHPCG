
//@HEADER
// ***************************************************
//
// HPCG: High Performance Conjugate Gradient Benchmark
//
// Contact:
// Michael A. Heroux ( maherou@sandia.gov)
// Jack Dongarra     (dongarra@eecs.utk.edu)
// Piotr Luszczek    (luszczek@eecs.utk.edu)
//
// ***************************************************
//@HEADER

/* ************************************************************************
 * Modifications (c) 2019-2026 Advanced Micro Devices, Inc.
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
 *
 * ************************************************************************ */

/*!
 @file ComputeSPMV.cpp

 HPCG routine
 */

#include "ComputeSPMV.hpp"
#include "ExchangeHalo.hpp"

#include <hip/hip_runtime.h>
#include <climits>
#include <cstdint>

#if defined(HPCG_TDM_SPMV) && __has_include(<hip/amd_detail/amd_gfx1250_TDM.h>)
#define HPCG_TDM_DISPATCH
#if (defined(__gfx1250__) || defined(__gfx1250_strict__) || defined(__gfx12_5_generic__)) && \
    __has_builtin(__builtin_amdgcn_tensor_load_to_lds) && __has_builtin(__builtin_amdgcn_s_wait_tensorcnt)
#include <hip/amd_detail/amd_gfx1250_TDM.h>
#define HPCG_TDM_DEVICE
#endif
#endif

// Blocks of all colors covering the same region of the grid run together,
// which keeps the gathered vector entries in cache. The last color block also
// takes the rows left over by the division, so the grid is sized for it.
#define LAUNCH_SPMV_ELL(kernel, blocksize, width)                                                     \
    {                                                                                                 \
        index_int_t rows_per_block = A.localNumberOfRows / A.nblocks;                                 \
        index_int_t last_block     = A.localNumberOfRows - (A.nblocks - 1) * rows_per_block;          \
                                                                                                      \
        dim3 blocks = dim3(A.nblocks, (last_block - 1) / blocksize + 1);                              \
        dim3 threads(blocksize);                                                                      \
                                                                                                      \
        kernel<blocksize, width><<<blocks, threads, 0, stream_interior>>>(                            \
            A.localNumberOfRows,                                                                      \
            rows_per_block,                                                                           \
            A.ell_col_ind,                                                                            \
            A.ell_val,                                                                                \
            x.d_values,                                                                               \
            y.d_values);                                                                              \
    }

#define LAUNCH_SPMV_HALO(blocksize, width)                       \
    {                                                            \
        dim3 blocks((A.halo_rows - 1) / blocksize + 1);          \
        dim3 threads(blocksize);                                 \
                                                                 \
        kernel_spmv_halo<blocksize, width><<<blocks,             \
                                             threads,            \
                                             0,                  \
                                             stream_interior>>>( \
            A.halo_rows,                                         \
            A.localNumberOfColumns,                              \
            A.halo_row_ind,                                      \
            A.halo_col_ind,                                      \
            A.halo_val,                                          \
            A.perm,                                              \
            x.d_values,                                          \
            y.d_values);                                         \
    }

template <unsigned int BLOCKSIZE>
__launch_bounds__(BLOCKSIZE)
__global__ void kernel_spmv_ell_coarse(index_int_t size,
                                       index_int_t m,
                                       index_int_t n,
                                       index_int_t ell_width,
                                       const index_int_t* __restrict__ ell_col_ind,
                                       const double* __restrict__ ell_val,
                                       const index_int_t* __restrict__ perm,
                                       const index_int_t* __restrict__ f2cOperator,
                                       const double* __restrict__ x,
                                       double* __restrict__ y)
{
    index_int_t gid = blockIdx.x * BLOCKSIZE + threadIdx.x;

    if(gid >= size)
    {
        return;
    }

    index_int_t f2c = __builtin_nontemporal_load(f2cOperator + gid);
    index_int_t row = __builtin_nontemporal_load(perm + f2c);

    double sum = 0.0;

    for(global_int_t p = 0; p < ell_width; ++p)
    {
        global_int_t idx = p * m + row;
        index_int_t col = __builtin_nontemporal_load(ell_col_ind + idx);

        if(col >= 0 && col < n)
        {
            sum = fma(__builtin_nontemporal_load(ell_val + idx), __ldg(x + col), sum);
        }
        else
        {
            break;
        }
    }

    __builtin_nontemporal_store(sum, y + row);
}

// Padding entries are multiplied by zero instead of being skipped by a branch
template <unsigned int BLOCKSIZE, unsigned int WIDTH>
__launch_bounds__(BLOCKSIZE)
__global__ void kernel_spmv_ell_branchfree(index_int_t m,
                                           index_int_t rows_per_block,
                                           const index_int_t* __restrict__ ell_col_ind,
                                           const double* __restrict__ ell_val,
                                           const double* __restrict__ x,
                                           double* __restrict__ y)
{
    // blockIdx.x selects the color block, blockIdx.y the position within it
    index_int_t row = BLOCKSIZE * blockIdx.y + blockIdx.x * rows_per_block + threadIdx.x;

    // Rows past the end of this color block belong to the next one
    if(blockIdx.x + 1 < gridDim.x && row >= (index_int_t)(blockIdx.x + 1) * rows_per_block)
    {
        return;
    }

    if(row >= m)
    {
        return;
    }

    double sum = 0.0;
    global_int_t idx = row;

#pragma unroll
    for(index_int_t p = 0; p < WIDTH; ++p)
    {
        index_int_t col = __builtin_nontemporal_load(ell_col_ind + idx);
        double val = __builtin_nontemporal_load(ell_val + idx);
        bool valid = col >= 0 && col < m;

        sum = fma(valid ? val : 0.0, x[valid ? col : row], sum);

        idx += m;
    }

    __builtin_nontemporal_store(sum, y + row);
}

#ifdef HPCG_TDM_DISPATCH
namespace {
constexpr unsigned tile_rows = 128;
constexpr unsigned panel_slots = 9;
constexpr unsigned panel_count = 3;
static_assert(panel_slots * panel_count == 27);

struct alignas(128) EllPanel
{
    double      val[panel_slots * tile_rows];
    index_int_t col[panel_slots * tile_rows];
};

// Each architecture in a fat binary has its own device pass. In particular,
// seeing the descriptor header on the host does not guarantee TDM codegen.
__device__ __constant__ bool tdm_compiled =
#ifdef HPCG_TDM_DEVICE
    sizeof(index_int_t) == 4;
#else
    false;
#endif

#ifdef HPCG_TDM_DEVICE
template <typename T>
__device__ __forceinline__ void load_rectangle(T* dst, const T* src, unsigned m, unsigned rows)
{
    // Row-contiguous dwords, one ELL slot per pitched line. Transfer doubles
    // bit-for-bit as pairs of dwords. A tail packs only its live rows in LDS.
    constexpr unsigned words = sizeof(T) / sizeof(uint32_t);
    gfx1250_TDM_GROUP0 addr{};
    addr.globalAddr(reinterpret_cast<uintptr_t>(src));
    addr.ldsAddr(static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dst)));
    gfx1250_TDM_GROUP1 shape{};
    shape.dataSize(2); // 32-bit elements
    shape.tensorDim0(rows * words);
    shape.tileDim0(rows * words);
    shape.tensorDim1(panel_slots);
    shape.tileDim1(panel_slots);
    // m is a nonnegative 32-bit index, so even the FP64 dword pitch fits.
    // Some HIP versions shift a 32-bit argument by 32 in tensorDim0Stride().
    shape.m_tensor_dim0_stride_lo = m * words;
    const __hip_uint32x4 zero4{};
    const __hip_uint32x8 zero8{};
    __builtin_amdgcn_tensor_load_to_lds(addr.m_bitfield, shape.m_bitfield, zero4, zero4, zero8, 0);
}

__device__ __forceinline__ void load_panel(EllPanel& panel, const index_int_t* col,
                                           const double* val, unsigned m, unsigned rows)
{
    if(__builtin_amdgcn_readfirstlane(threadIdx.x) == 0) // one producer wave
    {
        load_rectangle(panel.val, val, m, rows);
        load_rectangle(panel.col, col, m, rows);
    }
}
#endif

__global__ __launch_bounds__(tile_rows)
void kernel_spmv_ell_tdm(unsigned m, unsigned rows_per_color,
                         const index_int_t* __restrict__ col, const double* __restrict__ val,
                         const double* __restrict__ x, double* __restrict__ y)
{
#ifdef HPCG_TDM_DEVICE
    const unsigned begin = blockIdx.x * rows_per_color;
    const unsigned end = blockIdx.x + 1 == gridDim.x ? m : begin + rows_per_color;
    const unsigned tile = blockIdx.y + blockIdx.z * gridDim.y;
    const size_t first = begin + size_t(tile) * tile_rows;
    if(first >= end) return; // uniform across the workgroup
    const unsigned rows = min(tile_rows, end - static_cast<unsigned>(first));
    const unsigned lane = threadIdx.x;
    const unsigned row = first + lane;
    __shared__ EllPanel panels[2];

    double sum = 0.0;
    load_panel(panels[0], col + first, val + first, m, rows);
#pragma unroll
    for(unsigned p = 0; p < panel_count; ++p)
    {
        // The producer drains its copies before the rendezvous. All waves
        // also finish reading the old panel before the producer recycles it.
        __builtin_amdgcn_s_wait_tensorcnt(0);
        __syncthreads();
        if(p + 1 < panel_count)
        {
            const size_t next = first + size_t(p + 1) * panel_slots * m;
            load_panel(panels[(p + 1) % 2], col + next, val + next, m, rows);
        }
        if(lane < rows)
        {
#pragma unroll
            for(unsigned s = 0; s < panel_slots; ++s)
            {
                const unsigned i = s * rows + lane;
                const unsigned c = panels[p % 2].col[i];
                // Read both LDS planes before masking padding. Putting the
                // value load inside ?: serializes it behind the column test.
                const double val_i = panels[p % 2].val[i];
                const bool valid = c < m; // excludes negative padding and off-rank columns
                sum = fma(valid ? val_i : 0.0, x[valid ? c : row], sum);
            }
        }
    }
    if(lane < rows) __builtin_nontemporal_store(sum, y + row);
#endif
}

bool use_tdm_spmv()
{
    static thread_local int cached_device = -1;
    static thread_local bool available = false;
    int device;
    HIP_CHECK(hipGetDevice(&device));
    if(device != cached_device)
    {
        available = false;
        if(ArchStartsWith("gfx1250"))
            HIP_CHECK(hipMemcpyFromSymbol(&available, HIP_SYMBOL(tdm_compiled), sizeof(available)));
        cached_device = device;
    }
    return available;
}

void launch_spmv_ell_tdm(const SparseMatrix& A, const Vector& x, Vector& y)
{
    const unsigned m = A.localNumberOfRows, colors = A.nblocks;
    const unsigned per = m / colors, last = m - (colors - 1) * per;
    const unsigned tiles = (last - 1) / tile_rows + 1;
    // Keep neighboring colors adjacent in X. A large color can span more
    // than the 65,535 workgroups allowed in a single Y dimension.
    const unsigned z = (tiles - 1) / 65535 + 1;
    const dim3 grid(colors, (tiles - 1) / z + 1, z);
    kernel_spmv_ell_tdm<<<grid, tile_rows, 0, stream_interior>>>(
        m, per, A.ell_col_ind, A.ell_val, x.d_values, y.d_values);
    HIP_CHECK(hipGetLastError());
}
} // namespace
#endif

template <unsigned int BLOCKSIZE, unsigned int WIDTH>
__launch_bounds__(BLOCKSIZE)
__global__ void kernel_spmv_halo(index_int_t m,
                                 index_int_t n,
                                 const index_int_t* __restrict__ halo_row_ind,
                                 const index_int_t* __restrict__ halo_col_ind,
                                 const double* __restrict__ halo_val,
                                 const index_int_t* __restrict__ perm,
                                 const double* __restrict__ x,
                                 double* __restrict__ y)
{
    index_int_t row = blockIdx.x * BLOCKSIZE + threadIdx.x;

    if(row >= m)
    {
        return;
    }

    double sum = 0.0;

    index_int_t idx = row;

#pragma unroll
    for(index_int_t p = 0; p < WIDTH; ++p)
    {
        index_int_t col = __builtin_nontemporal_load(halo_col_ind + idx);

        if(col >= 0 && col < n)
        {
            sum = fma(__builtin_nontemporal_load(halo_val + idx), x[col], sum);
        }

        idx += m;
    }

    y[perm[halo_row_ind[row]]] += sum;
}

/*!
  Routine to compute sparse matrix vector product y = Ax where:
  Precondition: First call exchange_externals to get off-processor values of x

  This routine calls the reference SpMV implementation by default, but
  can be replaced by a custom, optimized routine suited for
  the target system.

  @param[in]  A the known system matrix
  @param[in]  x the known vector
  @param[out] y the On exit contains the result: Ax.

  @return returns 0 upon success and non-zero otherwise

  @see ComputeSPMV_ref
*/
int ComputeSPMV(const SparseMatrix& A, Vector& x, Vector& y)
{
    assert(x.localLength >= A.localNumberOfColumns);
    assert(y.localLength >= A.localNumberOfRows);

#ifndef HPCG_NO_MPI
    if(A.geom->size > 1)
    {
        PrepareSendBuffer(A, x);
    }
#endif

    if(&y != A.mgData->Axf && A.ell_width == 27 && A.localNumberOfRows > 0)
    {
#ifdef HPCG_TDM_DISPATCH
        if(A.localNumberOfRows <= INT_MAX && use_tdm_spmv())
            launch_spmv_ell_tdm(A, x, y);
        else
#endif
            LAUNCH_SPMV_ELL(kernel_spmv_ell_branchfree, 1024, 27)
    }

#ifndef HPCG_NO_MPI
    if(A.geom->size > 1)
    {
        ExchangeHaloAsync(A, x);
        ObtainRecvBuffer(A, x);

        if(&y != A.mgData->Axf)
        {
            if(A.ell_width == 27) LAUNCH_SPMV_HALO(1024, 27);
        }
    }
#endif

    if(&y == A.mgData->Axf)
    {
        dim3 blocks((A.mgData->rc->localLength - 1) / 1024 + 1);
        dim3 threads(1024);

        kernel_spmv_ell_coarse<1024><<<blocks,
                                       threads,
                                       0,
                                       stream_interior>>>(
            A.mgData->rc->localLength,
            A.localNumberOfRows,
            A.localNumberOfColumns,
            A.ell_width,
            A.ell_col_ind,
            A.ell_val,
            A.perm,
            A.mgData->d_f2cOperator,
            x.d_values,
            y.d_values);
    }

    return 0;
}
