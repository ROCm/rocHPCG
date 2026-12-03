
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

#include <hip/hip_runtime.h>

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

    y[perm_idx] = fma(sum, inv_diag[halo_idx], y[perm_idx]);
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

    double sum      = __builtin_nontemporal_load(x + row);
    double diag_val = __builtin_nontemporal_load(ell_val + (global_int_t)diag * m + row);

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

    sum *= __drcp_rn(diag_val);

    __builtin_nontemporal_store(sum, y + row);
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

    sum *= __drcp_rn(diag_val);

    __builtin_nontemporal_store(sum, x + row);
}

// Largest extents of the rows of a color:
// out[0]: number of leading entries the forward sweep visits
// out[1]: number of entries after the diagonal the backward sweep visits
// out[2]: position of the diagonal
template <unsigned int BLOCKSIZE, unsigned int WIDTH>
__launch_bounds__(BLOCKSIZE)
__global__ void kernel_sweep_lengths(index_int_t m,
                                     index_int_t block_nrow,
                                     index_int_t offset,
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

    index_int_t lower = 0;
    index_int_t upper = 0;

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

    atomicMax(out + 0, lower);
    atomicMax(out + 1, upper);
    atomicMax(out + 2, diag);
}

void ExtractSweepLengths(SparseMatrix& A)
{
    if(!BranchFreeRows() || A.ell_width != 27)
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

  @return returns 0 upon success and non-zero otherwise

  @warning Early versions of this kernel (Version 1.1 and earlier) had the r and x arguments in reverse order, and out of sync with other kernels.

  @see ComputeSYMGS_ref
*/
int ComputeSYMGS(const SparseMatrix& A, const Vector& r, Vector& x)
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
            if(A.sizes[i] < SYMGS_SMALL_COLOR) LAUNCH_SYMGS_SWEEP(kernel_symgs_sweep_branchfree, 256, 27)
            else if(BranchFreeRows())          LAUNCH_SYMGS_SWEEP(kernel_symgs_sweep_branchfree, 1024, 27)
            else                               LAUNCH_SYMGS_SWEEP(kernel_symgs_sweep, 1024, 27)
        }
    }

    // Solve U
    for(i = A.ublocks; i >= 0; --i)
    {
        if(A.ell_width == 27)
        {
            if(A.sizes[i] < SYMGS_SMALL_COLOR) LAUNCH_SYMGS_SWEEP(kernel_symgs_sweep_branchfree, 256, 27)
            else if(BranchFreeRows())          LAUNCH_SYMGS_SWEEP(kernel_symgs_sweep_branchfree, 1024, 27)
            else                               LAUNCH_SYMGS_SWEEP(kernel_symgs_sweep, 1024, 27)
        }
    }

    return 0;
}

// Row lengths the branch-free sweeps with zero initial guess are compiled for
#define SYMGS_SWEEP_LENGTHS(X)                                              \
    X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13)    \
    X(14) X(15) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(24) X(25) \
    X(26)

// Launches the branch-free forward sweep of color i, if there is one
static bool launch_fwd_sweep_branchfree(int i, const SparseMatrix& A, const Vector& r, Vector& x)
{
    dim3 blocks((A.sizes[i] - 1) / 1024 + 1);
    dim3 threads(1024);

    switch(A.lower_len[i])
    {
#define SYMGS_SWEEP_CASE(LEN)                                                                   \
    case LEN:                                                                                   \
        kernel_forward_sweep_0_branchfree<1024, LEN><<<blocks, threads, 0, stream_interior>>>(  \
            A.localNumberOfRows,                                                                \
            A.sizes[i],                                                                         \
            A.offsets[i],                                                                       \
            A.ell_col_ind,                                                                      \
            A.ell_val,                                                                          \
            A.diag_idx,                                                                         \
            r.d_values,                                                                         \
            x.d_values);                                                                        \
        return true;
        SYMGS_SWEEP_LENGTHS(SYMGS_SWEEP_CASE)
#undef SYMGS_SWEEP_CASE
    }

    return false;
}

// Launches the branch-free backward sweep of color i, if there is one
static bool launch_back_sweep_branchfree(int i, const SparseMatrix& A, Vector& x)
{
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
            x.d_values);                                                                        \
        return true;
        SYMGS_SWEEP_LENGTHS(SYMGS_SWEEP_CASE)
#undef SYMGS_SWEEP_CASE
    }

    return false;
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

int ComputeSYMGSZeroGuess(const SparseMatrix& A, const Vector& r, Vector& x)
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
        if(!branchfree || !launch_back_sweep_branchfree(i, A, x))
        {
            select_bck_unroll_factor(i, A, r, x, stream_interior);
        }
    }

    return 0;
}
