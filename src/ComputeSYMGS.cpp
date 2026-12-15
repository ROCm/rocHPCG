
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
 @file ComputeSYMGS.cpp

 HPCG routine
 */

#include "ComputeSYMGS.hpp"
#include "ExchangeHalo.hpp"

#include <algorithm>
#include <climits>
#include <vector>
#include <hip/hip_runtime.h>
#include <rocprim/rocprim.hpp>

#ifdef HPCG_TDM_SYMGS
#include "Gfx1250Tdm.hpp"
#ifdef HPCG_TDM_DISPATCH
#include "ForwardTdm.hpp"
#endif
#endif

#define LAUNCH_SYMGS_SWEEP(kernel, blocksize, width)                \
    {                                                               \
        dim3 blocks((A.sizes[i] - 1) / blocksize + 1);              \
        dim3 threads(blocksize);                                    \
                                                                    \
        kernel<blocksize, width><<<blocks,                          \
                                               threads,             \
                                               0,                   \
                                               stream_interior>>>(  \
            A.localNumberOfRows,                                    \
            A.localNumberOfColumns,                                 \
            A.sizes[i],                                             \
            A.offsets[i],                                           \
            A.ell_col_ind,                                          \
            A.ell_val,                                              \
            A.inv_diag,                                             \
            r.d_values,                                             \
            x.d_values);                                            \
    }

// Colors with fewer rows than this always use kernel_symgs_sweep_branchfree
#define SYMGS_SMALL_COLOR 200000

#define LAUNCH_SYMGS_INTERIOR(blocksize, width)                      \
    {                                                                \
        dim3 blocks((A.sizes[0] - 1) / blocksize + 1);               \
        dim3 threads(blocksize);                                     \
                                                                     \
        kernel_symgs_interior<blocksize, width><<<blocks,            \
                                                 threads,            \
                                                 0,                  \
                                                 stream_interior>>>( \
            A.localNumberOfRows,                                     \
            A.sizes[0],                                              \
            A.ell_col_ind,                                           \
            A.ell_val,                                               \
            A.inv_diag,                                              \
            r.d_values,                                              \
            x.d_values);                                             \
    }

#define LAUNCH_SYMGS_HALO(blocksize, width)                       \
    {                                                             \
        dim3 blocks((A.halo_rows - 1) / blocksize + 1);           \
        dim3 threads(blocksize);                                  \
                                                                  \
        kernel_symgs_halo<blocksize, width><<<blocks,             \
                                              threads,            \
                                              0,                  \
                                              stream_interior>>>( \
            A.halo_rows,                                          \
            A.localNumberOfColumns,                               \
            A.sizes[0],                                           \
            A.halo_row_ind,                                       \
            A.halo_col_ind,                                       \
            A.halo_val,                                           \
            A.inv_diag,                                           \
            A.perm,                                               \
            r.d_values,                                           \
            x.d_values);                                          \
    }

template<int UF>
__device__ void sweep_unroller(index_int_t m,
                               index_int_t n,
                               global_int_t& idx,
                               index_int_t offset,
                               double& sum,
                               index_int_t row,
                               const index_int_t* __restrict__ ell_col_ind,
                               const double* __restrict__ ell_val,
                               double* __restrict__ y) {
    index_int_t cols[UF];
    index_int_t inbounds_mask = 0;
    global_int_t idx_start = idx;
    #pragma unroll UF
    for(int q = 0; q < UF; q++)
    {
        cols[q] = __builtin_nontemporal_load(&ell_col_ind[idx]);
        // test values here to unroll
        index_int_t inbounds = (cols[q] >= 0 && cols[q] < n && cols[q] != row);
        inbounds_mask |= (inbounds << q);
        idx += m;
    }
    idx = idx_start - m;
    #pragma unroll UF
    for (index_int_t q = 0; q < UF; ++q) {
        idx += m;
        if (!(inbounds_mask & (1 << q))) {
            continue;
        }
        // Every entry above offset is zero
        sum = fma(-__builtin_nontemporal_load(&ell_val[idx]),
                  y[cols[q]],
                  sum);
    }
    idx += m;
}

// Branch-free variant, used for colors with few rows and where
// BranchFreeRows() holds
template <unsigned int BLOCKSIZE, unsigned int WIDTH>
__launch_bounds__(BLOCKSIZE)
__global__ void kernel_symgs_sweep_branchfree(index_int_t m,
                                              index_int_t n,
                                              index_int_t block_nrow,
                                              index_int_t offset,
                                              const index_int_t* __restrict__ ell_col_ind,
                                              const double* __restrict__ ell_val,
                                              const double* __restrict__ inv_diag,
                                              const double* __restrict__ x,
                                              double* __restrict__ y)
{
    index_int_t gid = blockIdx.x * BLOCKSIZE + threadIdx.x;

    if(gid >= block_nrow)
    {
        return;
    }

    index_int_t row = gid + offset;
    global_int_t idx = row;

    double sum = __builtin_nontemporal_load(x + row);

#pragma unroll
    for(index_int_t p = 0; p < WIDTH; ++p)
    {
        index_int_t col = __builtin_nontemporal_load(ell_col_ind + idx);
        double val = __builtin_nontemporal_load(ell_val + idx);
        bool valid = col >= 0 && col < n && col != row;

        double prod = fma(-val, y[valid ? col : row], sum);
        sum = valid ? prod : sum;

        idx += m;
    }

    __builtin_nontemporal_store(sum * __builtin_nontemporal_load(inv_diag + row), y + row);
}

// kernel_symgs_sweep_branchfree for the listed rows, which are stored a second
// time as an ELL matrix with m rows
template <unsigned int BLOCKSIZE, unsigned int WIDTH>
__launch_bounds__(BLOCKSIZE)
__global__ void kernel_symgs_sweep_rows_branchfree(index_int_t m,
                                                   index_int_t n,
                                                   index_int_t block_nrow,
                                                   index_int_t offset,
                                                   const index_int_t* __restrict__ rows,
                                                   const index_int_t* __restrict__ ell_col_ind,
                                                   const double* __restrict__ ell_val,
                                                   const double* __restrict__ inv_diag,
                                                   const double* __restrict__ x,
                                                   double* __restrict__ y)
{
    index_int_t gid = blockIdx.x * BLOCKSIZE + threadIdx.x;

    if(gid >= block_nrow)
    {
        return;
    }

    global_int_t idx = gid + offset;
    index_int_t row = rows[idx];

    double sum = x[row];

#pragma unroll
    for(index_int_t p = 0; p < WIDTH; ++p)
    {
        index_int_t col = ell_col_ind[idx];
        double val = ell_val[idx];
        bool valid = col >= 0 && col < n && col != row;

        double prod = fma(-val, y[valid ? col : row], sum);
        sum = valid ? prod : sum;

        idx += m;
    }

    y[row] = sum * inv_diag[row];
}

// Forward sweep of a color: all rows visit their first WIDTH - 1 - LEN entries
// as far as the diagonal, store the sum reached there for
// kernel_symgs_backward_sweep_branchfree and visit the LEN entries after the
// diagonal. Rows with halo columns need all of their entries and are swept
// again by kernel_symgs_sweep_rows_branchfree
template <unsigned int BLOCKSIZE, int WIDTH, int LEN>
__launch_bounds__(BLOCKSIZE)
__global__ void kernel_symgs_forward_sweep_branchfree(index_int_t m,
                                                      index_int_t block_nrow,
                                                      index_int_t offset,
                                                      const index_int_t* __restrict__ ell_col_ind,
                                                      const double* __restrict__ ell_val,
                                                      const index_int_t* __restrict__ diag_idx,
                                                      const double* __restrict__ inv_diag,
                                                      const double* __restrict__ x,
                                                      double* __restrict__ y,
                                                      double* __restrict__ lower_sum)
{
    index_int_t gid = blockIdx.x * BLOCKSIZE + threadIdx.x;

    if(gid >= block_nrow)
    {
        return;
    }

    index_int_t row  = gid + offset;
    index_int_t diag = __builtin_nontemporal_load(diag_idx + row);

    global_int_t idx = row;

    double sum = __builtin_nontemporal_load(x + row);

#pragma unroll
    for(index_int_t p = 0; p < WIDTH - 1 - LEN; ++p)
    {
        index_int_t col = __builtin_nontemporal_load(ell_col_ind + idx);
        double val = __builtin_nontemporal_load(ell_val + idx);

        bool valid = p < diag;

        double prod = fma(-val, y[valid ? col : row], sum);
        sum = valid ? prod : sum;

        idx += m;
    }

    __builtin_nontemporal_store(sum, lower_sum + row);

    idx = (global_int_t)diag * m + row;

#pragma unroll
    for(index_int_t p = 0; p < LEN; ++p)
    {
        idx += m;

        index_int_t col = __builtin_nontemporal_load(ell_col_ind + idx);
        double val = __builtin_nontemporal_load(ell_val + idx);

        bool valid = col >= 0;

        double prod = fma(-val, y[valid ? col : row], sum);
        sum = valid ? prod : sum;
    }

    __builtin_nontemporal_store(sum * __builtin_nontemporal_load(inv_diag + row), y + row);
}

// Backward sweep of a color: continues from the sums stored by
// kernel_symgs_forward_sweep_branchfree, all rows visit the LEN entries after
// their diagonal. Rows with halo columns are swept again by
// kernel_symgs_sweep_rows_branchfree
template <unsigned int BLOCKSIZE, int LEN>
__launch_bounds__(BLOCKSIZE)
__global__ void kernel_symgs_backward_sweep_branchfree(index_int_t m,
                                                       index_int_t block_nrow,
                                                       index_int_t offset,
                                                       const index_int_t* __restrict__ ell_col_ind,
                                                       const double* __restrict__ ell_val,
                                                       const index_int_t* __restrict__ diag_idx,
                                                       const double* __restrict__ inv_diag,
                                                       const double* __restrict__ lower_sum,
                                                       double* __restrict__ y)
{
    index_int_t gid = blockIdx.x * BLOCKSIZE + threadIdx.x;

    if(gid >= block_nrow)
    {
        return;
    }

    index_int_t row  = gid + offset;
    index_int_t diag = __builtin_nontemporal_load(diag_idx + row);

    global_int_t idx = (global_int_t)diag * m + row;

    double sum = __builtin_nontemporal_load(lower_sum + row);

#pragma unroll
    for(index_int_t p = 0; p < LEN; ++p)
    {
        idx += m;

        index_int_t col = __builtin_nontemporal_load(ell_col_ind + idx);
        double val = __builtin_nontemporal_load(ell_val + idx);

        bool valid = col >= 0;

        double prod = fma(-val, y[valid ? col : row], sum);
        sum = valid ? prod : sum;
    }

    __builtin_nontemporal_store(sum * __builtin_nontemporal_load(inv_diag + row), y + row);
}

// Stored instead of a sum by kernel_backward_sweep_0_keep for the rows where
// kernel_symgs_forward_sweep_keep has to visit all entries after the diagonal.
// The kernels compare the bits, the value itself is never used
#define SYMGS_NO_KEPT_SUM 0x7ff8dead0000beefULL

__device__ __forceinline__ unsigned long long sum_bits(double sum)
{
    unsigned long long bits;
    __builtin_memcpy(&bits, &sum, sizeof(bits));
    return bits;
}

__device__ __forceinline__ double bits_sum(unsigned long long bits)
{
    double sum;
    __builtin_memcpy(&sum, &bits, sizeof(sum));
    return sum;
}

// Variant of kernel_symgs_forward_sweep_branchfree for the post-smoother of
// ComputeMG. The first KEEP entries after the diagonal are columns that did
// not change since kernel_backward_sweep_0_keep stored the sum over them in
// kept_sum, so the sweep adds that sum and visits only the CHG entries behind
// them. kept_sum is A.lower_sum, the row then gets the sum for
// kernel_symgs_backward_sweep_branchfree as usual
template <unsigned int BLOCKSIZE, int WIDTH, int KEEP, int CHG>
__launch_bounds__(BLOCKSIZE)
__global__ void kernel_symgs_forward_sweep_keep(index_int_t m,
                                                index_int_t block_nrow,
                                                index_int_t offset,
                                                const index_int_t* __restrict__ ell_col_ind,
                                                const double* __restrict__ ell_val,
                                                const index_int_t* __restrict__ diag_idx,
                                                const double* __restrict__ inv_diag,
                                                const double* __restrict__ x,
                                                double* __restrict__ y,
                                                double* __restrict__ kept_sum)
{
    index_int_t gid = blockIdx.x * BLOCKSIZE + threadIdx.x;

    if(gid >= block_nrow)
    {
        return;
    }

    index_int_t row  = gid + offset;
    index_int_t diag = __builtin_nontemporal_load(diag_idx + row);

    global_int_t idx = row;

    double sum  = __builtin_nontemporal_load(x + row);
    double kept = __builtin_nontemporal_load(kept_sum + row);

#pragma unroll
    for(index_int_t p = 0; p < WIDTH - 1 - KEEP - CHG; ++p)
    {
        index_int_t col = __builtin_nontemporal_load(ell_col_ind + idx);
        double val = __builtin_nontemporal_load(ell_val + idx);

        bool valid = p < diag;

        double prod = fma(-val, y[valid ? col : row], sum);
        sum = valid ? prod : sum;

        idx += m;
    }

    __builtin_nontemporal_store(sum, kept_sum + row);

    idx = (global_int_t)diag * m + row;

    if(sum_bits(kept) == SYMGS_NO_KEPT_SUM)
    {
#pragma unroll
        for(index_int_t p = 0; p < KEEP; ++p)
        {
            idx += m;

            index_int_t col = __builtin_nontemporal_load(ell_col_ind + idx);
            double val = __builtin_nontemporal_load(ell_val + idx);

            bool valid = col >= 0;

            double prod = fma(-val, y[valid ? col : row], sum);
            sum = valid ? prod : sum;
        }
    }
    else
    {
        sum += kept;
        idx += (global_int_t)KEEP * m;
    }

#pragma unroll
    for(index_int_t p = 0; p < CHG; ++p)
    {
        idx += m;

        index_int_t col = __builtin_nontemporal_load(ell_col_ind + idx);
        double val = __builtin_nontemporal_load(ell_val + idx);

        bool valid = col >= 0;

        double prod = fma(-val, y[valid ? col : row], sum);
        sum = valid ? prod : sum;
    }

    __builtin_nontemporal_store(sum * __builtin_nontemporal_load(inv_diag + row), y + row);
}

template <unsigned int BLOCKSIZE, unsigned int WIDTH, bool UNROLL=true>
__launch_bounds__(BLOCKSIZE)
__global__ void kernel_symgs_sweep(index_int_t m,
                                   index_int_t n,
                                   index_int_t block_nrow,
                                   index_int_t offset,
                                   const index_int_t* __restrict__ ell_col_ind,
                                   const double* __restrict__ ell_val,
                                   const double* __restrict__ inv_diag,
                                   const double* __restrict__ x,
                                   double* __restrict__ y)
{
    index_int_t gid = blockIdx.x * BLOCKSIZE + threadIdx.x;

    if(gid >= block_nrow)
    {
        return;
    }

    index_int_t row = gid + offset;
    global_int_t idx = row;

    double sum = __builtin_nontemporal_load(x + row);

    if (UNROLL) {
        sweep_unroller<6>(m, n, idx, offset, sum, row, ell_col_ind, ell_val, y);
        sweep_unroller<6>(m, n, idx, offset, sum, row, ell_col_ind, ell_val, y);
        sweep_unroller<6>(m, n, idx, offset, sum, row, ell_col_ind, ell_val, y);
        sweep_unroller<6>(m, n, idx, offset, sum, row, ell_col_ind, ell_val, y);
        sweep_unroller<3>(m, n, idx, offset, sum, row, ell_col_ind, ell_val, y);
    } else {
        #pragma unroll
        for(index_int_t p = 0; p < WIDTH; ++p)
        {
            index_int_t col = __builtin_nontemporal_load(ell_col_ind + idx);

            if(col >= 0 && col < n && col != row)
            {
                sum = fma(-__builtin_nontemporal_load(ell_val + idx), y[col], sum);
            }

            idx += m;
        }
    }

    __builtin_nontemporal_store(sum * __builtin_nontemporal_load(inv_diag + row), y + row);
}

template <unsigned int BLOCKSIZE, unsigned int WIDTH>
__launch_bounds__(BLOCKSIZE)
__global__ void kernel_symgs_interior(index_int_t m,
                                      index_int_t block_nrow,
                                      const index_int_t* __restrict__ ell_col_ind,
                                      const double* __restrict__ ell_val,
                                      const double* __restrict__ inv_diag,
                                      const double* __restrict__ x,
                                      double* __restrict__ y)
{
    index_int_t row = blockIdx.x * BLOCKSIZE + threadIdx.x;

    if(row >= block_nrow)
    {
        return;
    }

    global_int_t idx = row;

    double sum = __builtin_nontemporal_load(x + row);

#pragma unroll
    for(index_int_t p = 0; p < WIDTH; ++p)
    {
        index_int_t col = __builtin_nontemporal_load(ell_col_ind + idx);

        if(col >= 0 && col < m && col != row)
        {
            sum = fma(-__builtin_nontemporal_load(ell_val + idx), __ldg(y + col), sum);
        }

        idx += m;
    }

    __builtin_nontemporal_store(sum * __builtin_nontemporal_load(inv_diag + row), y + row);
}

template <unsigned int BLOCKSIZE, unsigned int WIDTH>
__launch_bounds__(BLOCKSIZE)
__global__ void kernel_symgs_halo(index_int_t m,
                                  index_int_t n,
                                  index_int_t block_nrow,
                                  const index_int_t* __restrict__ halo_row_ind,
                                  const index_int_t* __restrict__ halo_col_ind,
                                  const double* __restrict__ halo_val,
                                  const double* __restrict__ inv_diag,
                                  const index_int_t* __restrict__ perm,
                                  const double* __restrict__ x,
                                  double* __restrict__ y)
{
    index_int_t row = blockIdx.x * BLOCKSIZE + threadIdx.x;

    if(row >= m)
    {
        return;
    }

    index_int_t halo_idx = __builtin_nontemporal_load(halo_row_ind + row);
    index_int_t perm_idx = perm[halo_idx];

    if(perm_idx >= block_nrow)
    {
        return;
    }

    index_int_t idx = row;

    double sum = 0.0;

#pragma unroll
    for(index_int_t p = 0; p < WIDTH; ++p)
    {
        index_int_t col = __builtin_nontemporal_load(halo_col_ind + idx);

        if(col >= 0 && col < n)
        {
            sum = fma(-__builtin_nontemporal_load(halo_val + idx), y[col], sum);
        }

        idx += m;
    }

    y[perm_idx] = fma(sum, inv_diag[perm_idx], y[perm_idx]);
}

template <unsigned int BLOCKSIZE>
__launch_bounds__(BLOCKSIZE)
__global__ void kernel_pointwise_mult(index_int_t size,
                                      const double* __restrict__ x,
                                      const double* __restrict__ y,
                                      double* __restrict__ out)
{
    index_int_t gid = blockIdx.x * BLOCKSIZE + threadIdx.x;

    if(gid >= size)
    {
        return;
    }

    out[gid] = x[gid] * y[gid];
}

template<int FUF>
__device__ void fwd_sweep_unroller(index_int_t m,
                               global_int_t& idx,
                               index_int_t offset,
                               double& sum,
                               const index_int_t* __restrict__ ell_col_ind,
                               const double* __restrict__ ell_val,
                               double* __restrict__ y) {
    index_int_t cols[FUF];
    index_int_t inbounds_mask = 0;
    global_int_t idx_start = idx;
    #pragma unroll FUF
    for(index_int_t q = 0; q < FUF; q++)
    {
        cols[q] = __builtin_nontemporal_load(&ell_col_ind[idx]);
        // test values here to unroll
        index_int_t inbounds = (cols[q] >= 0 && cols[q] < offset);
        inbounds_mask |= (inbounds << q);
        idx += m;
    }
    idx = idx_start - m;
    #pragma unroll FUF
    for (index_int_t q = 0; q < FUF; ++q) {
        idx += m;
        if (!(inbounds_mask & (1 << q))) {
            continue;
        }
        // Every entry above offset is zero
        sum = fma(-__builtin_nontemporal_load(&ell_val[idx]),
                  y[cols[q]],
                  sum);
    }
    idx += m;
}

__device__ void fwd_sweep_nounroll(index_int_t p,
                               index_int_t diag,
                               index_int_t m,
                               global_int_t& idx,
                               index_int_t offset,
                               double& sum,
                               const index_int_t* __restrict__ ell_col_ind,
                               const double* __restrict__ ell_val,
                               double* __restrict__ y) {
    for(; p < diag; ++p)
    {
        index_int_t col = __builtin_nontemporal_load(&ell_col_ind[idx]);

        // Every entry above offset is zero
        if(col >= 0 && col < offset)
        {
            sum = fma(-(__builtin_nontemporal_load(&ell_val[idx])),
                      y[col],
                      sum);
        }

        idx += m;
    }
}

// FUF = forward unroll factor
template <unsigned FUF=4>
__device__ void fluff_unroller(
    index_int_t diag,
    index_int_t m,
    global_int_t& idx,
    index_int_t offset,
    double& sum,
    const index_int_t* __restrict__ ell_col_ind,
    const double* __restrict__ ell_val,
    double* __restrict__ y) {
    for(index_int_t p = 0; p < (diag/FUF)*FUF; p+=FUF) {
        fwd_sweep_unroller<FUF>(
            m,
            idx,
            offset,
            sum,
            ell_col_ind,
            ell_val,
            y);
    }
    fwd_sweep_nounroll(
        (diag/FUF)*FUF,
        diag,
        m,
        idx,
        offset,
        sum,
        ell_col_ind,
        ell_val,
        y);
}

template <unsigned int BLOCKSIZE, bool UNROLL=true, unsigned FUF=4>
__launch_bounds__(BLOCKSIZE)
__global__ void kernel_forward_sweep_0(index_int_t m,
                                       index_int_t block_nrow,
                                       index_int_t offset,
                                       const index_int_t* __restrict__ ell_col_ind,
                                       const double* __restrict__ ell_val,
                                       const index_int_t* __restrict__ diag_idx,
                                       const double* __restrict__ x,
                                       double* __restrict__ y)
{
    index_int_t gid = blockIdx.x * BLOCKSIZE + threadIdx.x;

    if(gid >= block_nrow)
    {
        return;
    }

    index_int_t row  = gid + offset;
    index_int_t diag = __builtin_nontemporal_load(diag_idx + row);

    global_int_t idx  = row;

    double sum = __builtin_nontemporal_load(x + row);

    if (UNROLL) {
        fluff_unroller<FUF>(diag, m, idx, offset, sum, ell_col_ind, ell_val, y);
    } else {
        fwd_sweep_nounroll(0, diag, m, idx, offset, sum, ell_col_ind, ell_val, y);
    }

    sum *= __drcp_rn(__builtin_nontemporal_load(ell_val + idx));

    __builtin_nontemporal_store(sum, y + row);
}

template<int BUF>
__device__ void bck_sweep_unroller(index_int_t m,
                               global_int_t& idx,
                               index_int_t offset,
                               double& sum,
                               const index_int_t* __restrict__ ell_col_ind,
                               const double* __restrict__ ell_val,
                               double* __restrict__ y) {
    index_int_t cols[BUF];
    index_int_t inbounds_mask = 0;
    global_int_t idx_start = idx;
    #pragma unroll BUF
    for(index_int_t q = 0; q < BUF; q++)
    {
        cols[q] = __builtin_nontemporal_load(&ell_col_ind[idx]);
        // test values here to unroll
        index_int_t inbounds = (cols[q] >= offset && cols[q] < m);
        inbounds_mask |= (inbounds << q);
        idx += m;
    }
    idx = idx_start - m;
    #pragma unroll BUF
    for (index_int_t q = 0; q < BUF; ++q) {
        idx += m;
        if (!(inbounds_mask & (1 << q))) {
            continue;
        }
        // Every entry above offset is zero
        sum = fma(-__builtin_nontemporal_load(&ell_val[idx]),
                  y[cols[q]],
                  sum);
    }
    idx += m;
}

__device__ void bck_sweep_nounroll(index_int_t p,
                               index_int_t size,
                               index_int_t m,
                               global_int_t& idx,
                               index_int_t offset,
                               double& sum,
                               const index_int_t* __restrict__ ell_col_ind,
                               const double* __restrict__ ell_val,
                               double* __restrict__ y) {
    for(; p < size; ++p)
    {
        index_int_t col = __builtin_nontemporal_load(&ell_col_ind[idx]);

        // Every entry above offset is zero
        if(col >= offset && col < m)
        {
            sum = fma(-__builtin_nontemporal_load(&ell_val[idx]),
                      y[col],
                      sum);
        }

        idx += m;
    }
}

// BUF = forward unroll factor
template <unsigned BUF=4>
__device__ __forceinline__ void bluff_unroller(
    index_int_t size,
    index_int_t m,
    global_int_t& idx,
    index_int_t offset,
    double& sum,
    const index_int_t* __restrict__ ell_col_ind,
    const double* __restrict__ ell_val,
    double* __restrict__ y) {
    for(index_int_t p = 0; p < (size/BUF)*BUF; p+=BUF) {
        bck_sweep_unroller<BUF>(
            m,
            idx,
            offset,
            sum,
            ell_col_ind,
            ell_val,
            y);
    }
    bck_sweep_nounroll(
        (size/BUF)*BUF,
        size,
        m,
        idx,
        offset,
        sum,
        ell_col_ind,
        ell_val,
        y);
}

template <unsigned int BLOCKSIZE, unsigned int WIDTH, bool UNROLL=true, unsigned BUF=4>
__launch_bounds__(BLOCKSIZE)
__global__ void kernel_backward_sweep_0(index_int_t m,
                                        index_int_t block_nrow,
                                        index_int_t offset,
                                        index_int_t ell_width,
                                        const index_int_t* __restrict__ ell_col_ind,
                                        const double* __restrict__ ell_val,
                                        const index_int_t* __restrict__ diag_idx,
                                        double* __restrict__ x)
{
    index_int_t gid = blockIdx.x * BLOCKSIZE + threadIdx.x;

    if(gid >= block_nrow)
    {
        return;
    }

    index_int_t row  = gid + offset;
    index_int_t diag = __builtin_nontemporal_load(diag_idx + row);

    global_int_t idx = (global_int_t)diag * m + row;

    double diag_val = __builtin_nontemporal_load(ell_val + idx);
    idx += m;

    // Scale result with diagonal entry
    double sum = x[row] * diag_val;

    index_int_t size = WIDTH - (diag + 1);
    if (UNROLL) {
        bluff_unroller<BUF>(size,m, idx, offset, sum, ell_col_ind, ell_val, x);
    }
    else {
        bck_sweep_nounroll(0, size, m, idx, offset, sum, ell_col_ind, ell_val, x);
    }

    sum *= __drcp_rn(diag_val);

    __builtin_nontemporal_store(sum, x + row);
}

// Branch-free variant of kernel_forward_sweep_0, all rows visit their first
// LEN entries
template <unsigned int BLOCKSIZE, int LEN>
__launch_bounds__(BLOCKSIZE)
__global__ void kernel_forward_sweep_0_branchfree(index_int_t m,
                                                  index_int_t block_nrow,
                                                  index_int_t offset,
                                                  const index_int_t* __restrict__ ell_col_ind,
                                                  const double* __restrict__ ell_val,
                                                  const index_int_t* __restrict__ diag_idx,
                                                  const double* __restrict__ inv_diag,
                                                  const double* __restrict__ x,
                                                  double* __restrict__ y)
{
    index_int_t gid = blockIdx.x * BLOCKSIZE + threadIdx.x;

    if(gid >= block_nrow)
    {
        return;
    }

    index_int_t row  = gid + offset;
    index_int_t diag = __builtin_nontemporal_load(diag_idx + row);

    global_int_t idx = row;

    double sum = __builtin_nontemporal_load(x + row);

#pragma unroll
    for(index_int_t p = 0; p < LEN; ++p)
    {
        index_int_t col = __builtin_nontemporal_load(ell_col_ind + idx);
        double val = __builtin_nontemporal_load(ell_val + idx);

        // Every entry above offset is zero
        bool valid = p < diag && col >= 0 && col < offset;

        double prod = fma(-val, y[valid ? col : row], sum);
        sum = valid ? prod : sum;

        idx += m;
    }

    __builtin_nontemporal_store(sum * __builtin_nontemporal_load(inv_diag + row), y + row);
}

// Branch-free variant of kernel_backward_sweep_0, all rows visit the LEN
// entries after their diagonal
template <unsigned int BLOCKSIZE, int LEN>
__launch_bounds__(BLOCKSIZE)
__global__ void kernel_backward_sweep_0_branchfree(index_int_t m,
                                                   index_int_t block_nrow,
                                                   index_int_t offset,
                                                   const index_int_t* __restrict__ ell_col_ind,
                                                   const double* __restrict__ ell_val,
                                                   const index_int_t* __restrict__ diag_idx,
                                                   const double* __restrict__ inv_diag,
                                                   double* __restrict__ x)
{
    index_int_t gid = blockIdx.x * BLOCKSIZE + threadIdx.x;

    if(gid >= block_nrow)
    {
        return;
    }

    index_int_t row  = gid + offset;
    index_int_t diag = __builtin_nontemporal_load(diag_idx + row);

    global_int_t idx = (global_int_t)diag * m + row;

    double diag_val = __builtin_nontemporal_load(ell_val + idx);

    // Scale result with diagonal entry
    double sum = x[row] * diag_val;

#pragma unroll
    for(index_int_t p = 0; p < LEN; ++p)
    {
        idx += m;

        index_int_t col = __builtin_nontemporal_load(ell_col_ind + idx);
        double val = __builtin_nontemporal_load(ell_val + idx);

        bool valid = col >= offset && col < m;

        double prod = fma(-val, x[valid ? col : row], sum);
        sum = valid ? prod : sum;
    }

    __builtin_nontemporal_store(sum * __builtin_nontemporal_load(inv_diag + row), x + row);
}

// Replaces each value by the largest one among the 32 consecutive threads the
// calling thread is one of. All 32 threads have to call this.
__device__ void max_of_32_threads(index_int_t& a, index_int_t& b, index_int_t& c)
{
    for(int mask = 1; mask < 32; mask *= 2)
    {
        a = max(a, __shfl_xor(a, mask, 32));
        b = max(b, __shfl_xor(b, mask, 32));
        c = max(c, __shfl_xor(c, mask, 32));
    }
}

// Variant of kernel_backward_sweep_0_branchfree for the pre-smoother of
// ComputeMG: all rows visit the KEEP + CHG entries after their diagonal and
// store the sum over the first KEEP of them for
// kernel_symgs_forward_sweep_keep. That sum is only of use if none of its
// columns changes in between, which are the columns below first_changed. The
// columns of a row ascend, so that holds if it holds for the last one
template <unsigned int BLOCKSIZE, int KEEP, int CHG>
__launch_bounds__(BLOCKSIZE)
__global__ void kernel_backward_sweep_0_keep(index_int_t m,
                                             index_int_t block_nrow,
                                             index_int_t offset,
                                             index_int_t first_changed,
                                             const index_int_t* __restrict__ ell_col_ind,
                                             const double* __restrict__ ell_val,
                                             const index_int_t* __restrict__ diag_idx,
                                             const double* __restrict__ inv_diag,
                                             double* __restrict__ x,
                                             double* __restrict__ kept_sum)
{
    index_int_t gid = blockIdx.x * BLOCKSIZE + threadIdx.x;

    if(gid >= block_nrow)
    {
        return;
    }

    index_int_t row  = gid + offset;
    index_int_t diag = __builtin_nontemporal_load(diag_idx + row);

    global_int_t idx = (global_int_t)diag * m + row;

    double diag_val = __builtin_nontemporal_load(ell_val + idx);

    double kept = 0.0;
    index_int_t last = -1;

#pragma unroll
    for(index_int_t p = 0; p < KEEP; ++p)
    {
        idx += m;

        index_int_t col = __builtin_nontemporal_load(ell_col_ind + idx);
        double val = __builtin_nontemporal_load(ell_val + idx);

        bool valid = col >= offset && col < m;

        double prod = fma(-val, x[valid ? col : row], kept);
        kept = valid ? prod : kept;

        last = col;
    }

    bool unchanged = last >= offset && last < first_changed;

    __builtin_nontemporal_store(bits_sum(unchanged ? sum_bits(kept) : SYMGS_NO_KEPT_SUM), kept_sum + row);

    // Scale result with diagonal entry
    double sum = fma(x[row], diag_val, kept);

#pragma unroll
    for(index_int_t p = 0; p < CHG; ++p)
    {
        idx += m;

        index_int_t col = __builtin_nontemporal_load(ell_col_ind + idx);
        double val = __builtin_nontemporal_load(ell_val + idx);

        bool valid = col >= offset && col < m;

        double prod = fma(-val, x[valid ? col : row], sum);
        sum = valid ? prod : sum;
    }

    __builtin_nontemporal_store(sum * __builtin_nontemporal_load(inv_diag + row), x + row);
}

// Smallest row the prolongation writes
template <unsigned int BLOCKSIZE>
__launch_bounds__(BLOCKSIZE)
__global__ void kernel_first_prolongation_row(index_int_t size,
                                              const index_int_t* __restrict__ f2cOperator,
                                              const index_int_t* __restrict__ perm_fine,
                                              index_int_t* out)
{
    index_int_t gid = blockIdx.x * BLOCKSIZE + threadIdx.x;

    if(gid >= size)
    {
        return;
    }

    atomicMin(out, perm_fine[f2cOperator[gid]]);
}

// Largest number of entries after the diagonal that a row of a color has up
// to its last column below first_changed
template <unsigned int BLOCKSIZE, int WIDTH>
__launch_bounds__(BLOCKSIZE)
__global__ void kernel_kept_length(index_int_t m,
                                   index_int_t block_nrow,
                                   index_int_t offset,
                                   index_int_t first_changed,
                                   const index_int_t* __restrict__ ell_col_ind,
                                   const index_int_t* __restrict__ diag_idx,
                                   index_int_t* out)
{
    index_int_t gid = blockIdx.x * BLOCKSIZE + threadIdx.x;

    if(gid >= block_nrow)
    {
        return;
    }

    index_int_t row  = gid + offset;
    index_int_t diag = diag_idx[row];

    index_int_t kept = 0;

    for(index_int_t p = diag + 1; p < WIDTH; ++p)
    {
        index_int_t col = ell_col_ind[(global_int_t)p * m + row];

        if(col >= offset && col < first_changed)
        {
            kept = p - diag;
        }
    }

    atomicMax(out, kept);
}

// Checks the rows of a color for kernel_backward_sweep_0_keep and
// kernel_symgs_forward_sweep_keep, which visit len entries after the diagonal
// and keep the sum over the first keep of them:
// out[0]: rows where the kernels would leave the row, or that keep their sum
//         although one of its entries is not a column of this process below
//         first_changed
// out[1]: rows that do not keep their sum
template <unsigned int BLOCKSIZE, int WIDTH>
__launch_bounds__(BLOCKSIZE)
__global__ void kernel_kept_rows(index_int_t m,
                                 index_int_t block_nrow,
                                 index_int_t offset,
                                 index_int_t first_changed,
                                 index_int_t keep,
                                 index_int_t len,
                                 const index_int_t* __restrict__ ell_col_ind,
                                 const index_int_t* __restrict__ diag_idx,
                                 index_int_t* out)
{
    index_int_t gid = blockIdx.x * BLOCKSIZE + threadIdx.x;

    if(gid >= block_nrow)
    {
        return;
    }

    index_int_t row  = gid + offset;
    index_int_t diag = diag_idx[row];

    if(diag < 0 || diag + len >= WIDTH)
    {
        atomicAdd(out + 0, 1);
        return;
    }

    index_int_t last = -1;
    bool other = false;

    for(index_int_t p = 1; p <= keep; ++p)
    {
        last = ell_col_ind[(global_int_t)(diag + p) * m + row];

        if(last < offset || last >= first_changed)
        {
            other = true;
        }
    }

    if(last >= offset && last < first_changed)
    {
        if(other)
        {
            atomicAdd(out + 0, 1);
        }
    }
    else
    {
        atomicAdd(out + 1, 1);
    }
}

// Largest extents of the rows of a color:
// out[0]: number of leading entries the forward sweep visits
// out[1]: number of entries after the diagonal the backward sweep visits
// out[2]: position of the diagonal
// The maxima are taken within the block first, which then updates out once.
// out has to be zero on entry.
template <unsigned int BLOCKSIZE, unsigned int WIDTH>
__launch_bounds__(BLOCKSIZE)
__global__ void kernel_sweep_lengths(index_int_t m,
                                     index_int_t block_nrow,
                                     index_int_t offset,
                                     const index_int_t* __restrict__ ell_col_ind,
                                     const index_int_t* __restrict__ diag_idx,
                                     index_int_t* out)
{
    static_assert(BLOCKSIZE % 32 == 0 && BLOCKSIZE <= 1024, "unsupported block size");

    index_int_t gid = blockIdx.x * BLOCKSIZE + threadIdx.x;

    // Threads past the end of the color take part with zeros
    index_int_t lower = 0;
    index_int_t upper = 0;
    index_int_t diag  = 0;

    if(gid < block_nrow)
    {
        index_int_t row = gid + offset;

        diag = diag_idx[row];

        for(index_int_t p = 0; p < WIDTH; ++p)
        {
            index_int_t col = ell_col_ind[(global_int_t)p * m + row];

            if(p < diag && col >= 0 && col < offset)
            {
                lower = p + 1;
            }

            if(p > diag && col >= offset && col < m)
            {
                upper = p - diag;
            }
        }
    }

    // One set of maxima per 32 threads
    __shared__ index_int_t sdata[3 * (BLOCKSIZE / 32)];

    max_of_32_threads(lower, upper, diag);

    if(threadIdx.x % 32 == 0)
    {
        sdata[3 * (threadIdx.x / 32) + 0] = lower;
        sdata[3 * (threadIdx.x / 32) + 1] = upper;
        sdata[3 * (threadIdx.x / 32) + 2] = diag;
    }

    __syncthreads();

    // The first 32 threads reduce them
    if(threadIdx.x < 32)
    {
        bool valid = threadIdx.x < BLOCKSIZE / 32;

        lower = valid ? sdata[3 * threadIdx.x + 0] : 0;
        upper = valid ? sdata[3 * threadIdx.x + 1] : 0;
        diag  = valid ? sdata[3 * threadIdx.x + 2] : 0;

        max_of_32_threads(lower, upper, diag);

        if(threadIdx.x == 0)
        {
            atomicMax(out + 0, lower);
            atomicMax(out + 1, upper);
            atomicMax(out + 2, diag);
        }
    }
}

// Permuted indices of the listed rows
template <unsigned int BLOCKSIZE>
__launch_bounds__(BLOCKSIZE)
__global__ void kernel_permuted_rows(index_int_t nrow,
                                     const index_int_t* __restrict__ rows,
                                     const index_int_t* __restrict__ perm,
                                     index_int_t* __restrict__ out)
{
    index_int_t gid = blockIdx.x * BLOCKSIZE + threadIdx.x;

    if(gid >= nrow)
    {
        return;
    }

    out[gid] = perm[rows[gid]];
}

// Copies the listed rows into an ELL matrix with nrow rows
template <unsigned int BLOCKSIZE, unsigned int WIDTH>
__launch_bounds__(BLOCKSIZE)
__global__ void kernel_copy_rows(index_int_t m,
                                 index_int_t nrow,
                                 const index_int_t* __restrict__ rows,
                                 const index_int_t* __restrict__ ell_col_ind,
                                 const double* __restrict__ ell_val,
                                 index_int_t* __restrict__ out_col_ind,
                                 double* __restrict__ out_val)
{
    index_int_t gid = blockIdx.x * BLOCKSIZE + threadIdx.x;

    if(gid >= nrow)
    {
        return;
    }

    global_int_t in  = rows[gid];
    global_int_t out = gid;

    for(index_int_t p = 0; p < WIDTH; ++p)
    {
        out_col_ind[out] = ell_col_ind[in];
        out_val[out] = ell_val[in];

        in += m;
        out += nrow;
    }
}

#ifndef HPCG_NO_MPI
// Stores the rows with halo columns a second time, ordered by color, for the
// sweeps of ComputeSYMGS that continue from A.lower_sum. Those visit a fixed
// part of each row, rows with halo columns need all of their entries.
static void CopyHaloSweepRows(SparseMatrix& A)
{
    index_int_t nrow = A.halo_rows;
    index_int_t* unsorted;

    HIP_CHECK(deviceMalloc((void**)&A.halo_sweep_rows, sizeof(index_int_t) * nrow));
    HIP_CHECK(deviceMalloc((void**)&unsorted, sizeof(index_int_t) * nrow));

    kernel_permuted_rows<1024><<<(nrow - 1) / 1024 + 1, 1024>>>(nrow, A.halo_row_ind, A.perm, unsorted);

    // Ascending order groups the rows by color
    size_t rocprim_size;
    void* rocprim_buffer = NULL;

    HIP_CHECK(rocprim::radix_sort_keys(rocprim_buffer, rocprim_size, unsorted, A.halo_sweep_rows, nrow));
    HIP_CHECK(deviceMalloc(&rocprim_buffer, rocprim_size));
    HIP_CHECK(rocprim::radix_sort_keys(rocprim_buffer, rocprim_size, unsorted, A.halo_sweep_rows, nrow));
    HIP_CHECK(deviceFree(rocprim_buffer));
    HIP_CHECK(deviceFree(unsorted));

    std::vector<index_int_t> rows(nrow);

    HIP_CHECK(hipMemcpy(rows.data(), A.halo_sweep_rows, sizeof(index_int_t) * nrow, hipMemcpyDeviceToHost));

    A.halo_sweep_ptr = new index_int_t[A.nblocks + 1];

    for(int i = 0; i < A.nblocks; ++i)
    {
        A.halo_sweep_ptr[i] = std::lower_bound(rows.begin(), rows.end(), A.offsets[i]) - rows.begin();
    }

    A.halo_sweep_ptr[A.nblocks] = nrow;

    HIP_CHECK(deviceMalloc((void**)&A.halo_sweep_col_ind, sizeof(index_int_t) * A.ell_width * nrow));
    HIP_CHECK(deviceMalloc((void**)&A.halo_sweep_val, sizeof(double) * A.ell_width * nrow));

    kernel_copy_rows<256, 27><<<(nrow - 1) / 256 + 1, 256>>>(
        A.localNumberOfRows,
        nrow,
        A.halo_sweep_rows,
        A.ell_col_ind,
        A.ell_val,
        A.halo_sweep_col_ind,
        A.halo_sweep_val);
}
#endif

// Whether the backward sweep of color i can continue from the row sums of its
// forward sweep
static bool can_resume_lower_sum(int i, const SparseMatrix& A)
{
    // A parallel run sweeps color 0 with kernel_symgs_interior
    if(i == 0 && A.geom->size > 1)
    {
        return false;
    }

    return i <= A.ublocks && A.upper_len[i] > 0 && A.sizes[i] >= SYMGS_SMALL_COLOR;
}

void ExtractSweepLengths(SparseMatrix& A)
{
    if(A.ell_width != 27)
    {
        return;
    }

    // Three values per color
    index_int_t* d_lengths = reinterpret_cast<index_int_t*>(workspace);
    index_int_t lengths[3 * MAX_COLORS];

    HIP_CHECK(hipMemset(d_lengths, 0, sizeof(index_int_t) * 3 * A.nblocks));

    for(int i = 0; i < A.nblocks; ++i)
    {
        kernel_sweep_lengths<1024, 27><<<(A.sizes[i] - 1) / 1024 + 1, 1024>>>(
            A.localNumberOfRows,
            A.sizes[i],
            A.offsets[i],
            A.ell_col_ind,
            A.diag_idx,
            d_lengths + 3 * i);
    }

    HIP_CHECK(hipMemcpy(lengths, d_lengths, sizeof(index_int_t) * 3 * A.nblocks, hipMemcpyDeviceToHost));

    A.lower_len = new index_int_t[A.nblocks];
    A.upper_len = new index_int_t[A.nblocks];

    for(int i = 0; i < A.nblocks; ++i)
    {
        A.lower_len[i] = lengths[3 * i];

        // The backward sweep has to stay inside of the row
        bool inside = lengths[3 * i + 2] + lengths[3 * i + 1] <= A.ell_width - 1;

        A.upper_len[i] = inside ? lengths[3 * i + 1] : -1;
    }

    // The storage below is only needed if a color continues from the sums
    bool resume = false;

    for(int i = 0; i < A.nblocks; ++i)
    {
        resume = resume || can_resume_lower_sum(i, A);
    }

    if(!resume)
    {
        return;
    }

    // Row sums of the forward sweep of ComputeSYMGS, where its backward sweep
    // continues
    HIP_CHECK(deviceMalloc((void**)&A.lower_sum, sizeof(double) * A.localNumberOfRows));

#ifndef HPCG_NO_MPI
    if(A.halo_rows > 0)
    {
        CopyHaloSweepRows(A);
    }
#endif
}

// Row lengths the branch-free sweeps are compiled for
#define SYMGS_SWEEP_LENGTHS(X)                                              \
    X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13)    \
    X(14) X(15) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(24) X(25) \
    X(26)

// Whether the backward sweep of color i continues from A.lower_sum
static bool resumes_lower_sum(int i, const SparseMatrix& A)
{
    return A.lower_sum != NULL && can_resume_lower_sum(i, A);
}

// Numbers of entries after the diagonal the sweeps that keep a sum are
// compiled for: the entries the sum is kept of, and the ones behind them
#define SYMGS_KEEP_LENGTHS(X)                                              \
    X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15) X(16) \
    X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(24)
#define SYMGS_CHANGED_LENGTHS(X) X(2) X(4) X(8)

// Whether the pre-smoother of ComputeMG keeps sums of color i for its
// post-smoother
static bool keeps_upper_sum(int i, const SparseMatrix& A)
{
    return A.upper_keep != NULL && A.upper_keep[i] > 0;
}

#ifdef HPCG_TDM_DISPATCH
#include "BackwardTdm.hpp"
#endif

size_t MaxBackwardTileBytes(local_int_t rows)
{
#ifdef HPCG_TDM_DISPATCH
    if(rows >= SYMGS_SMALL_COLOR && rows <= INT_MAX && gfx1250_tdm::available())
    {
        const auto colors = std::min<local_int_t>(MAX_COLORS, rows / SYMGS_SMALL_COLOR);
        // Each candidate color needs 1 + floor((n - 1) / tile_rows) tags.
        // Account for its own tail, even when total rows is a multiple of 128.
        return (colors + (rows - colors) / backward_tdm::tile_rows) * sizeof(signed char);
    }
#endif
    return 0;
}

static void extract_kept_lengths(SparseMatrix& A)
{
    // The sums are kept in A.lower_sum, by the branch-free sweeps
    if(!BranchFreeRows() || A.mgData == NULL || A.lower_sum == NULL || A.ell_width != 27)
    {
        return;
    }

    index_int_t m = A.localNumberOfRows;

    // Two values per color
    index_int_t* d_out = reinterpret_cast<index_int_t*>(workspace);
    index_int_t out[2 * MAX_COLORS];

    // Between the pre-smoother and the post-smoother of ComputeMG only the
    // prolongation writes, to no row below this one
    index_int_t size = A.mgData->rc->localLength;

    HIP_CHECK(hipMemcpy(d_out, &m, sizeof(index_int_t), hipMemcpyHostToDevice));

    kernel_first_prolongation_row<1024><<<(size - 1) / 1024 + 1, 1024>>>(
        size,
        A.mgData->d_f2cOperator,
        A.perm,
        d_out);

    HIP_CHECK(hipMemcpy(&A.first_changed, d_out, sizeof(index_int_t), hipMemcpyDeviceToHost));

    // Entries after the diagonal up to the last column below that row
    HIP_CHECK(hipMemset(d_out, 0, sizeof(index_int_t) * A.nblocks));

    for(int i = 0; i < A.nblocks; ++i)
    {
        if(resumes_lower_sum(i, A))
        {
            kernel_kept_length<1024, 27><<<(A.sizes[i] - 1) / 1024 + 1, 1024>>>(
                m,
                A.sizes[i],
                A.offsets[i],
                A.first_changed,
                A.ell_col_ind,
                A.diag_idx,
                d_out + i);
        }
    }

    HIP_CHECK(hipMemcpy(out, d_out, sizeof(index_int_t) * A.nblocks, hipMemcpyDeviceToHost));

    // The sweeps visit the entries behind the kept ones, as many as the next
    // compiled number
    const index_int_t changed_lengths[] = {
#define SYMGS_SWEEP_CASE(CHG) CHG,
        SYMGS_CHANGED_LENGTHS(SYMGS_SWEEP_CASE)
#undef SYMGS_SWEEP_CASE
    };

    index_int_t keep[MAX_COLORS];

    HIP_CHECK(hipMemset(d_out, 0, sizeof(index_int_t) * 2 * A.nblocks));

    for(int i = 0; i < A.nblocks; ++i)
    {
        keep[i] = 0;

        if(!resumes_lower_sum(i, A))
        {
            continue;
        }

        for(index_int_t changed : changed_lengths)
        {
            if(changed >= A.upper_len[i] - out[i])
            {
                keep[i] = A.upper_len[i] - changed;
                break;
            }
        }

        switch(keep[i])
        {
#define SYMGS_SWEEP_CASE(KEEP) case KEEP:
            SYMGS_KEEP_LENGTHS(SYMGS_SWEEP_CASE)
#undef SYMGS_SWEEP_CASE
            kernel_kept_rows<1024, 27><<<(A.sizes[i] - 1) / 1024 + 1, 1024>>>(
                m,
                A.sizes[i],
                A.offsets[i],
                A.first_changed,
                keep[i],
                A.upper_len[i],
                A.ell_col_ind,
                A.diag_idx,
                d_out + 2 * i);
            break;
        default:
            keep[i] = 0;
        }
    }

    HIP_CHECK(hipMemcpy(out, d_out, sizeof(index_int_t) * 2 * A.nblocks, hipMemcpyDeviceToHost));

    A.upper_keep = new index_int_t[A.nblocks];

    for(int i = 0; i < A.nblocks; ++i)
    {
        // The kept sums have to be right, and most rows have to keep theirs
        bool use = keep[i] > 0 && out[2 * i] == 0 && out[2 * i + 1] <= A.sizes[i] / 8;

        A.upper_keep[i] = use ? keep[i] : 0;
    }
}

void ExtractKeptSweepLengths(SparseMatrix& A)
{
    extract_kept_lengths(A);
#ifdef HPCG_TDM_DISPATCH
    backward_tdm::setup(A);
#endif
}

// Sweeps the rows of color i with halo columns
static void launch_symgs_halo_rows_branchfree(int i, const SparseMatrix& A, const Vector& r, Vector& x)
{
#ifndef HPCG_NO_MPI
    if(A.halo_sweep_ptr == NULL)
    {
        return;
    }

    index_int_t nrow = A.halo_sweep_ptr[i + 1] - A.halo_sweep_ptr[i];

    if(nrow > 0)
    {
        kernel_symgs_sweep_rows_branchfree<256, 27><<<(nrow - 1) / 256 + 1, 256, 0, stream_interior>>>(
            A.halo_sweep_ptr[A.nblocks],
            A.localNumberOfColumns,
            nrow,
            A.halo_sweep_ptr[i],
            A.halo_sweep_rows,
            A.halo_sweep_col_ind,
            A.halo_sweep_val,
            A.inv_diag,
            r.d_values,
            x.d_values);
    }
#endif
}

// Launches the forward sweep of color i that fills A.lower_sum
static void launch_symgs_forward_sweep_branchfree(int i, const SparseMatrix& A, const Vector& r, Vector& x)
{
    dim3 blocks((A.sizes[i] - 1) / 1024 + 1);
    dim3 threads(1024);

    switch(A.upper_len[i])
    {
#define SYMGS_SWEEP_CASE(LEN)                                                                          \
    case LEN:                                                                                          \
        kernel_symgs_forward_sweep_branchfree<1024, 27, LEN><<<blocks, threads, 0, stream_interior>>>( \
            A.localNumberOfRows,                                                                       \
            A.sizes[i],                                                                                \
            A.offsets[i],                                                                              \
            A.ell_col_ind,                                                                             \
            A.ell_val,                                                                                 \
            A.diag_idx,                                                                                \
            A.inv_diag,                                                                                \
            r.d_values,                                                                                \
            x.d_values,                                                                                \
            A.lower_sum);                                                                              \
        break;
        SYMGS_SWEEP_LENGTHS(SYMGS_SWEEP_CASE)
#undef SYMGS_SWEEP_CASE
    }

    launch_symgs_halo_rows_branchfree(i, A, r, x);
}

template <int CHG>
static void launch_symgs_forward_sweep_keep_len(int i, const SparseMatrix& A, const Vector& r, Vector& x)
{
    dim3 blocks((A.sizes[i] - 1) / 1024 + 1);
    dim3 threads(1024);

    switch(A.upper_keep[i])
    {
#define SYMGS_SWEEP_CASE(KEEP)                                                                         \
    case KEEP:                                                                                         \
        kernel_symgs_forward_sweep_keep<1024, 27, KEEP, CHG><<<blocks, threads, 0, stream_interior>>>( \
            A.localNumberOfRows,                                                                       \
            A.sizes[i],                                                                                \
            A.offsets[i],                                                                              \
            A.ell_col_ind,                                                                             \
            A.ell_val,                                                                                 \
            A.diag_idx,                                                                                \
            A.inv_diag,                                                                                \
            r.d_values,                                                                                \
            x.d_values,                                                                                \
            A.lower_sum);                                                                              \
        break;
        SYMGS_KEEP_LENGTHS(SYMGS_SWEEP_CASE)
#undef SYMGS_SWEEP_CASE
    }
}

// Launches the forward sweep of color i that continues from the sums the
// pre-smoother kept in A.lower_sum and fills A.lower_sum
static void launch_symgs_forward_sweep_keep(int i, const SparseMatrix& A, const Vector& r, Vector& x)
{
    switch(A.upper_len[i] - A.upper_keep[i])
    {
#define SYMGS_SWEEP_CASE(CHG)                                  \
    case CHG:                                                  \
        launch_symgs_forward_sweep_keep_len<CHG>(i, A, r, x);  \
        break;
        SYMGS_CHANGED_LENGTHS(SYMGS_SWEEP_CASE)
#undef SYMGS_SWEEP_CASE
    }

    launch_symgs_halo_rows_branchfree(i, A, r, x);
}

// Launches the backward sweep of color i that continues from A.lower_sum
static void launch_symgs_backward_sweep_branchfree(int i, const SparseMatrix& A, const Vector& r, Vector& x)
{
#ifdef HPCG_TDM_DISPATCH
    if(backward_tdm::launch<backward_tdm::Sweep::post>(i, A, x))
    {
        launch_symgs_halo_rows_branchfree(i, A, r, x);
        return;
    }
#endif

    dim3 blocks((A.sizes[i] - 1) / 1024 + 1);
    dim3 threads(1024);

    switch(A.upper_len[i])
    {
#define SYMGS_SWEEP_CASE(LEN)                                                                       \
    case LEN:                                                                                       \
        kernel_symgs_backward_sweep_branchfree<1024, LEN><<<blocks, threads, 0, stream_interior>>>( \
            A.localNumberOfRows,                                                                    \
            A.sizes[i],                                                                             \
            A.offsets[i],                                                                           \
            A.ell_col_ind,                                                                          \
            A.ell_val,                                                                              \
            A.diag_idx,                                                                             \
            A.inv_diag,                                                                             \
            A.lower_sum,                                                                            \
            x.d_values);                                                                            \
        break;
        SYMGS_SWEEP_LENGTHS(SYMGS_SWEEP_CASE)
#undef SYMGS_SWEEP_CASE
    }

    launch_symgs_halo_rows_branchfree(i, A, r, x);
}

/*!
  Routine to compute one step of symmetric Gauss-Seidel:

  Assumption about the structure of matrix A:
  - Each row 'i' of the matrix has nonzero diagonal value whose address is matrixDiagonal[i]
  - Entries in row 'i' are ordered such that:
       - lower triangular terms are stored before the diagonal element.
       - upper triangular terms are stored after the diagonal element.
       - No other assumptions are made about entry ordering.

  Symmetric Gauss-Seidel notes:
  - We use the input vector x as the RHS and start with an initial guess for y of all zeros.
  - We perform one forward sweep.  Since y is initially zero we can ignore the upper triangular terms of A.
  - We then perform one back sweep.
       - For simplicity we include the diagonal contribution in the for-j loop, then correct the sum after

  @param[in] A the known system matrix
  @param[in] r the input vector
  @param[inout] x On entry, x should contain relevant values, on exit x contains the result of one symmetric GS sweep with r as the RHS.
  @param[in] kept_sums whether the forward sweep continues from the sums that ComputeSYMGSZeroGuess kept for the same A, r and x. Since that call only the prolongation of A may have changed x.

  @return returns 0 upon success and non-zero otherwise

  @warning Early versions of this kernel (Version 1.1 and earlier) had the r and x arguments in reverse order, and out of sync with other kernels.

  @see ComputeSYMGS_ref
*/
int ComputeSYMGS(const SparseMatrix& A, const Vector& r, Vector& x, bool kept_sums)
{
    assert(x.localLength == A.localNumberOfColumns);

    index_int_t i = 0;

#ifndef HPCG_NO_MPI
    if(A.geom->size > 1)
    {
        PrepareSendBuffer(A, x);

        if(A.ell_width == 27) LAUNCH_SYMGS_INTERIOR(1024, 27);

        ExchangeHaloAsync(A, x);
        ObtainRecvBuffer(A, x);

        if(A.ell_width == 27) LAUNCH_SYMGS_HALO(256, 27);

        ++i;
    }
#endif

    // Solve L
    for(; i < A.nblocks; ++i)
    {
        if(A.ell_width == 27)
        {
            if(kept_sums && keeps_upper_sum(i, A))  launch_symgs_forward_sweep_keep(i, A, r, x);
            else if(resumes_lower_sum(i, A))        launch_symgs_forward_sweep_branchfree(i, A, r, x);
            else if(A.sizes[i] < SYMGS_SMALL_COLOR) LAUNCH_SYMGS_SWEEP(kernel_symgs_sweep_branchfree, 256, 27)
            else if(BranchFreeRows())               LAUNCH_SYMGS_SWEEP(kernel_symgs_sweep_branchfree, 1024, 27)
            else                                    LAUNCH_SYMGS_SWEEP(kernel_symgs_sweep, 1024, 27)
        }
    }

    // Solve U
    for(i = A.ublocks; i >= 0; --i)
    {
        if(A.ell_width == 27)
        {
            if(resumes_lower_sum(i, A))             launch_symgs_backward_sweep_branchfree(i, A, r, x);
            else if(A.sizes[i] < SYMGS_SMALL_COLOR) LAUNCH_SYMGS_SWEEP(kernel_symgs_sweep_branchfree, 256, 27)
            else if(BranchFreeRows())               LAUNCH_SYMGS_SWEEP(kernel_symgs_sweep_branchfree, 1024, 27)
            else                                    LAUNCH_SYMGS_SWEEP(kernel_symgs_sweep, 1024, 27)
        }
    }

    return 0;
}

template <int LEN>
static void launch_fwd_len(int i, const SparseMatrix& A, const Vector& r, Vector& x)
{
    const auto n = A.sizes[i];
#ifdef HPCG_TDM_DISPATCH
    if constexpr(LEN >= 16)
    {
        if(n > 0 && A.localNumberOfRows <= INT_MAX && gfx1250_tdm::available())
        {
            constexpr unsigned rows = forward_tdm::tile_rows;
            forward_tdm::kernel_forward_tdm<LEN><<<(n - 1) / rows + 1, rows, 0, stream_interior>>>(
                A.localNumberOfRows, n, A.offsets[i], A.ell_col_ind, A.ell_val,
                A.diag_idx, A.inv_diag, r.d_values, x.d_values);
            HIP_CHECK(hipGetLastError());
            return;
        }
    }
#endif
    kernel_forward_sweep_0_branchfree<1024, LEN><<<(n - 1) / 1024 + 1, 1024, 0, stream_interior>>>(
        A.localNumberOfRows, n, A.offsets[i], A.ell_col_ind, A.ell_val,
        A.diag_idx, A.inv_diag, r.d_values, x.d_values);
}

// Launches the branch-free forward sweep of color i, if there is one
static bool launch_fwd_sweep_branchfree(int i, const SparseMatrix& A, const Vector& r, Vector& x)
{
    switch(A.lower_len[i])
    {
#define SYMGS_SWEEP_CASE(LEN) case LEN: launch_fwd_len<LEN>(i, A, r, x); return true;
        SYMGS_SWEEP_LENGTHS(SYMGS_SWEEP_CASE)
#undef SYMGS_SWEEP_CASE
    }

    return false;
}

// Launches the branch-free backward sweep of color i, if there is one
static bool launch_back_sweep_branchfree(int i, const SparseMatrix& A, Vector& x)
{
#ifdef HPCG_TDM_DISPATCH
    if(backward_tdm::launch<backward_tdm::Sweep::zero>(i, A, x)) return true;
#endif

    dim3 blocks((A.sizes[i] - 1) / 1024 + 1);
    dim3 threads(1024);

    switch(A.upper_len[i])
    {
#define SYMGS_SWEEP_CASE(LEN)                                                                   \
    case LEN:                                                                                   \
        kernel_backward_sweep_0_branchfree<1024, LEN><<<blocks, threads, 0, stream_interior>>>( \
            A.localNumberOfRows,                                                                \
            A.sizes[i],                                                                         \
            A.offsets[i],                                                                       \
            A.ell_col_ind,                                                                      \
            A.ell_val,                                                                          \
            A.diag_idx,                                                                         \
            A.inv_diag,                                                                         \
            x.d_values);                                                                        \
        return true;
        SYMGS_SWEEP_LENGTHS(SYMGS_SWEEP_CASE)
#undef SYMGS_SWEEP_CASE
    }

    return false;
}

template <int CHG>
static void launch_back_sweep_keep_len(int i, const SparseMatrix& A, Vector& x)
{
    dim3 blocks((A.sizes[i] - 1) / 1024 + 1);
    dim3 threads(1024);

    switch(A.upper_keep[i])
    {
#define SYMGS_SWEEP_CASE(KEEP)                                                                  \
    case KEEP:                                                                                  \
        kernel_backward_sweep_0_keep<1024, KEEP, CHG><<<blocks, threads, 0, stream_interior>>>( \
            A.localNumberOfRows,                                                                \
            A.sizes[i],                                                                         \
            A.offsets[i],                                                                       \
            A.first_changed,                                                                    \
            A.ell_col_ind,                                                                      \
            A.ell_val,                                                                          \
            A.diag_idx,                                                                         \
            A.inv_diag,                                                                         \
            x.d_values,                                                                         \
            A.lower_sum);                                                                       \
        break;
        SYMGS_KEEP_LENGTHS(SYMGS_SWEEP_CASE)
#undef SYMGS_SWEEP_CASE
    }
}

// Launches the backward sweep of color i that keeps sums in A.lower_sum
static void launch_back_sweep_keep(int i, const SparseMatrix& A, Vector& x)
{
#ifdef HPCG_TDM_DISPATCH
    if(backward_tdm::launch<backward_tdm::Sweep::keep>(i, A, x)) return;
#endif

    switch(A.upper_len[i] - A.upper_keep[i])
    {
#define SYMGS_SWEEP_CASE(CHG)                      \
    case CHG:                                      \
        launch_back_sweep_keep_len<CHG>(i, A, x);  \
        break;
        SYMGS_CHANGED_LENGTHS(SYMGS_SWEEP_CASE)
#undef SYMGS_SWEEP_CASE
    }
}

template<int FUF>
void launch_fwd_sweep(int i, const SparseMatrix& A, const Vector& r, Vector& x, hipStream_t stream_interior) {
    kernel_forward_sweep_0<1024, true, FUF><<<(A.sizes[i] - 1) / 1024 + 1, 1024, 0, stream_interior>>>(
        A.localNumberOfRows,
        A.sizes[i],
        A.offsets[i],
        A.ell_col_ind,
        A.ell_val,
        A.diag_idx,
        r.d_values,
        x.d_values);
}

void select_fwd_unroll_factor(int i, const SparseMatrix& A, const Vector& r, Vector& x, hipStream_t stream_interior) {
    if (i == 1) {
        launch_fwd_sweep<2>(i, A, r, x, stream_interior);
    } else if (i == 2) {
        launch_fwd_sweep<3>(i, A, r, x, stream_interior);
    } else if (i == 5) {
        launch_fwd_sweep<5>(i, A, r, x, stream_interior);
    } else {
        launch_fwd_sweep<4>(i, A, r, x, stream_interior);
    }
}

template<int BUF>
void launch_back_sweep(int i, const SparseMatrix& A, const Vector& r, Vector& x, hipStream_t stream_interior) {
    kernel_backward_sweep_0<1024, 27, true, BUF><<<(A.sizes[i] - 1) / 1024 + 1, 1024, 0, stream_interior>>>(
                A.localNumberOfRows,
                A.sizes[i],
                A.offsets[i],
                A.ell_width,
                A.ell_col_ind,
                A.ell_val,
                A.diag_idx,
                x.d_values);
}

void select_bck_unroll_factor(int i, const SparseMatrix& A, const Vector& r, Vector& x, hipStream_t stream_interior) {
    if (i == 0) {
        launch_back_sweep<6>(i, A, r, x, stream_interior);
    } else if (i == 1) {
        launch_back_sweep<4>(i, A, r, x, stream_interior);
    } else if (i == 2) {
        launch_back_sweep<2>(i, A, r, x, stream_interior);;
    } else if (i == 4) {
        launch_back_sweep<5>(i, A, r, x, stream_interior);
    } else if (i == 5) {
        launch_back_sweep<2>(i, A, r, x, stream_interior);
    } else if (i == 7) {
        launch_back_sweep<3>(i, A, r, x, stream_interior);
    } else {
        launch_back_sweep<4>(i, A, r, x, stream_interior);
    }
}

// With keep_sums the backward sweep keeps sums in A.lower_sum, for a
// ComputeSYMGS with kept_sums that follows
int ComputeSYMGSZeroGuess(const SparseMatrix& A, const Vector& r, Vector& x, bool keep_sums)
{
    assert(x.localLength == A.localNumberOfColumns);
    assert(A.ell_width == 27 && "Can't use unroll mask here");

    // Solve L
    kernel_pointwise_mult<256><<<(A.sizes[0] - 1) / 256 + 1,
                                 256,
                                 0,
                                 stream_interior>>>(
        A.sizes[0],
        r.d_values,
        A.inv_diag,
        x.d_values);

    // The branch-free sweeps need the row lengths of ExtractSweepLengths
    const bool branchfree = BranchFreeRows() && A.lower_len != NULL && A.upper_len != NULL;

    for(index_int_t i = 1; i < A.nblocks; ++i)
    {
        if(!branchfree || !launch_fwd_sweep_branchfree(i, A, r, x))
        {
            select_fwd_unroll_factor(i, A, r, x, stream_interior);
        }
    }

    // Solve U
    for(index_int_t i = A.ublocks; i >= 0; --i)
    {
        if(keep_sums && keeps_upper_sum(i, A))
        {
            launch_back_sweep_keep(i, A, x);
        }
        else if(!branchfree || !launch_back_sweep_branchfree(i, A, x))
        {
            select_bck_unroll_factor(i, A, r, x, stream_interior);
        }
    }

    return 0;
}
