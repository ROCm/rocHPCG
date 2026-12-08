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
 *
 * ************************************************************************ */

/*!
 @file MultiColoring.cpp

 HPCG routine
 */

#include "utils.hpp"
#include "MultiColoring.hpp"

#include <hip/hip_runtime.h>
#include <rocprim/rocprim.hpp>

#define LAUNCH_JPL(blocksizex, blocksizey)                             \
    {                                                                  \
        dim3 blocks((m - 1) / blocksizey + 1);                         \
        dim3 threads(blocksizex, blocksizey);                          \
        size_t smem = 2 * sizeof(bool) * blocksizey;                   \
                                                                       \
        kernel_jpl<blocksizex, blocksizey><<<blocks, threads, smem>>>( \
            m,                                                         \
            A.d_rowHash,                                               \
            color1,                                                    \
            color2,                                                    \
            A.d_nonzerosInRow,                                         \
            A.d_mtxIndL,                                               \
            A.perm);                                                   \
    }

template <unsigned int BLOCKSIZE>
__launch_bounds__(BLOCKSIZE)
__global__ void kernel_identity(index_int_t size, index_int_t* __restrict__ data)
{
    index_int_t gid = blockIdx.x * BLOCKSIZE + threadIdx.x;

    if(gid >= size)
    {
        return;
    }

    data[gid] = gid;
}

template <unsigned int BLOCKSIZE>
__launch_bounds__(BLOCKSIZE)
__global__ void kernel_create_perm(index_int_t size,
                                   const index_int_t* __restrict__ in,
                                   index_int_t* __restrict__ out)
{
    index_int_t gid = blockIdx.x * BLOCKSIZE + threadIdx.x;

    if(gid >= size)
    {
        return;
    }

    out[in[gid]] = gid;
}

template <unsigned int BLOCKSIZE>
__device__ void reduce_sum(index_int_t tid, index_int_t* data)
{
    __syncthreads();

    if(BLOCKSIZE > 512) { if(tid < 512 && tid + 512 < BLOCKSIZE) { data[tid] += data[tid + 512]; } __syncthreads(); }
    if(BLOCKSIZE > 256) { if(tid < 256 && tid + 256 < BLOCKSIZE) { data[tid] += data[tid + 256]; } __syncthreads(); }
    if(BLOCKSIZE > 128) { if(tid < 128 && tid + 128 < BLOCKSIZE) { data[tid] += data[tid + 128]; } __syncthreads(); } 
    if(BLOCKSIZE >  64) { if(tid <  64 && tid +  64 < BLOCKSIZE) { data[tid] += data[tid +  64]; } __syncthreads(); }
    if(BLOCKSIZE >  32) { if(tid <  32 && tid +  32 < BLOCKSIZE) { data[tid] += data[tid +  32]; } __syncthreads(); }
    if(BLOCKSIZE >  16) { if(tid <  16 && tid +  16 < BLOCKSIZE) { data[tid] += data[tid +  16]; } __syncthreads(); }
    if(BLOCKSIZE >   8) { if(tid <   8 && tid +   8 < BLOCKSIZE) { data[tid] += data[tid +   8]; } __syncthreads(); }
    if(BLOCKSIZE >   4) { if(tid <   4 && tid +   4 < BLOCKSIZE) { data[tid] += data[tid +   4]; } __syncthreads(); }
    if(BLOCKSIZE >   2) { if(tid <   2 && tid +   2 < BLOCKSIZE) { data[tid] += data[tid +   2]; } __syncthreads(); }
    if(BLOCKSIZE >   1) { if(tid <   1 && tid +   1 < BLOCKSIZE) { data[tid] += data[tid +   1]; } __syncthreads(); }
}

template <unsigned int BLOCKSIZE>
__launch_bounds__(BLOCKSIZE)
__global__ void kernel_count_color_part1(index_int_t size,
                                         index_int_t color,
                                         const index_int_t* __restrict__ colors,
                                         index_int_t* __restrict__ workspace)
{
    index_int_t tid = threadIdx.x;
    index_int_t gid = blockIdx.x * BLOCKSIZE + tid;
    index_int_t inc = gridDim.x * BLOCKSIZE;

    __shared__ index_int_t sdata[BLOCKSIZE];

    index_int_t sum = 0;
    for(index_int_t idx = gid; idx < size; idx += inc)
    {
        if(colors[idx] == color)
        {
            ++sum;
        }
    }

    sdata[tid] = sum;

    reduce_sum<BLOCKSIZE>(tid, sdata);

    if(tid == 0)
    {
        workspace[blockIdx.x] = sdata[0];
    }
}

template <unsigned int BLOCKSIZE>
__launch_bounds__(BLOCKSIZE)
__global__ void kernel_count_color_part2(index_int_t* workspace)
{
    __shared__ index_int_t sdata[BLOCKSIZE];
    sdata[threadIdx.x] = workspace[threadIdx.x];

    reduce_sum<BLOCKSIZE>(threadIdx.x, sdata);

    if(threadIdx.x == 0)
    {
        workspace[0] = sdata[0];
    }
}

template <unsigned int BLOCKSIZEX, unsigned int BLOCKSIZEY>
__launch_bounds__(BLOCKSIZEX * BLOCKSIZEY)
__global__ void kernel_jpl(index_int_t m,
                           const local_int_t* __restrict__ hash,
                           int color1,
                           int color2,
                           const char* __restrict__ nonzerosInRow,
                           const local_int_t* __restrict__ mtxIndL,
                           index_int_t* __restrict__ colors)
{
    index_int_t row = blockIdx.x * BLOCKSIZEY + threadIdx.y;

    extern __shared__ bool sdata[];
    bool* min = &sdata[0];
    bool* max = &sdata[BLOCKSIZEY];

    // Assume current vertex is maximum
    if(threadIdx.x == 0)
    {
        min[threadIdx.y] = true;
        max[threadIdx.y] = true;
    }

    __syncthreads();

    if(row >= m)
    {
        return;
    }

    // Do not process already colored vertices
    if(colors[row] != -1)
    {
        return;
    }

    // Get row hash value
    local_int_t row_hash = hash[row];

    local_int_t idx = (local_int_t)row * BLOCKSIZEX + threadIdx.x;
    index_int_t col = __builtin_nontemporal_load(mtxIndL + idx);

    if(col >= 0 && col < m)
    {
        // Skip diagonal
        if(col != row)
        {
            // Get neighbors color
            int color_nb = __ldg(colors + col);

            // Compare only with uncolored neighbors
            if(color_nb == -1 || color_nb == color1 || color_nb == color2)
            {
                // Get column hash value
                local_int_t col_hash = hash[col];

                // If neighbor has larger weight, vertex is not a maximum
                if(col_hash >= row_hash)
                {
                    max[threadIdx.y] = false;
                }

                // If neighbor has lesser weight, vertex is not a minimum
                if(col_hash <= row_hash)
                {
                    min[threadIdx.y] = false;
                }
            }
        }
    }

    __syncthreads();

    // If vertex is a maximum, color it
    if(threadIdx.x == 0)
    {
        if(max[threadIdx.y] == true)
        {
           colors[row] = color1;
        }
        else if(min[threadIdx.y] == true)
        {
            colors[row] = color2;
        }
    }
}

void JPLColoring(SparseMatrix& A)
{
    index_int_t m = A.localNumberOfRows;

    HIP_CHECK(deviceMalloc((void**)&A.perm, sizeof(index_int_t) * m));
    HIP_CHECK(hipMemset(A.perm, -1, sizeof(index_int_t) * m));

    A.nblocks = 0;

    // Color seed
    srand(RNG_SEED);

    // Temporary workspace
    index_int_t* tmp = reinterpret_cast<index_int_t*>(workspace);

    // Counter for uncolored vertices
    index_int_t colored = 0;

    // Number of vertices of each block
    A.sizes = new index_int_t[MAX_COLORS];

    // Offset into blocks, with one entry past the last block
    A.offsets = new index_int_t[MAX_COLORS + 1];
    A.offsets[0] = 0;

    // Determine blocksize
    unsigned int blocksize = 512 / A.numberOfNonzerosPerRow;

    // Compute next power of two
    blocksize |= blocksize >> 1;
    blocksize |= blocksize >> 2;
    blocksize |= blocksize >> 4;
    blocksize |= blocksize >> 8;
    blocksize |= blocksize >> 16;
    ++blocksize;

    // Shift right until we obtain a valid blocksize
    while(blocksize * A.numberOfNonzerosPerRow > 512)
    {
        blocksize >>= 1;
    }

    // Run Jones-Plassmann Luby algorithm until all vertices have been colored
    while(colored != m)
    {
        // The first 8 colors are selected by RNG, afterwards we just count upwards
        int color1 = (A.nblocks < 8) ? rand() % 8 : A.nblocks;
        int color2 = (A.nblocks < 8) ? rand() % 8 : A.nblocks + 1;

        if     (blocksize == 32) LAUNCH_JPL(27, 32)
        else if(blocksize == 16) LAUNCH_JPL(27, 16)
        else if(blocksize ==  8) LAUNCH_JPL(27,  8)
        else                     LAUNCH_JPL(27,  4)

        // Count colored vertices
        kernel_count_color_part1<256><<<256, 256>>>(m, color1, A.perm, tmp);
        kernel_count_color_part2<256><<<1, 256>>>(tmp);

        // Copy colored max vertices for current iteration to host, indexed by
        // color as the rows get sorted by color below
        HIP_CHECK(hipMemcpy(&A.sizes[color1], tmp, sizeof(index_int_t), hipMemcpyDeviceToHost));

        kernel_count_color_part1<256><<<256, 256>>>(m, color2, A.perm, tmp);
        kernel_count_color_part2<256><<<1, 256>>>(tmp);

        // Copy colored min vertices for current iteration to host
        HIP_CHECK(hipMemcpy(&A.sizes[color2], tmp, sizeof(index_int_t), hipMemcpyDeviceToHost));

        // Total number of colored vertices after max and min
        colored += A.sizes[color1] + A.sizes[color2];
        A.nblocks += 2;
    }

    // Offsets of the blocks, in the order of the colors
    for(int i = 0; i < A.nblocks; ++i)
    {
        A.offsets[i + 1] = A.offsets[i] + A.sizes[i];
    }

    A.ublocks = A.nblocks - 1;

    HIP_CHECK(deviceFree(A.d_rowHash));

    index_int_t* tmp_color;
    index_int_t* tmp_perm;
    index_int_t* perm;

    HIP_CHECK(deviceMalloc((void**)&tmp_color, sizeof(index_int_t) * m));
    HIP_CHECK(deviceMalloc((void**)&tmp_perm, sizeof(index_int_t) * m));
    HIP_CHECK(deviceMalloc((void**)&perm, sizeof(index_int_t) * m));

    kernel_identity<1024><<<(m - 1) / 1024 + 1, 1024>>>(m, perm);

    rocprim::double_buffer<index_int_t> keys(A.perm, tmp_color);
    rocprim::double_buffer<index_int_t> vals(perm, tmp_perm);

    size_t size;
    void* buf = NULL;

    int startbit = 0;
    int endbit = 32 - __builtin_clz(A.nblocks);

    HIP_CHECK(rocprim::radix_sort_pairs(buf, size, keys, vals, m, startbit, endbit));
    HIP_CHECK(deviceMalloc(&buf, size));
    HIP_CHECK(rocprim::radix_sort_pairs(buf, size, keys, vals, m, startbit, endbit));
    HIP_CHECK(deviceFree(buf));

    kernel_create_perm<1024><<<(m - 1) / 1024 + 1, 1024>>>(m, vals.current(), A.perm);

    HIP_CHECK(deviceFree(tmp_color));
    HIP_CHECK(deviceFree(tmp_perm));
    HIP_CHECK(deviceFree(perm));

#ifndef HPCG_REFERENCE
    --A.ublocks;
#endif
}
