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

// Private to ComputeSYMGS.cpp. ELL stays in place; only the common diagonal
// position of each candidate 128-row tile is retained.
#pragma once

#include <climits>
#include <new>
#include <utility>
#include <vector>

namespace backward_tdm
{
constexpr int tile_rows = 128;
constexpr int slots = 8; // ELL planes per ping-pong panel
constexpr int width = 27;
enum class Sweep { post, zero, keep };

// Measured fixed loop bounds (upper length, kept prefix). Ordinary and post
// sweeps use the same upper lengths but do not split off a kept prefix.
#define HPCG_BACKWARD_TDM_SHAPES(X) \
    X(26, 18) X(24, 20) X(14, 12) X(16, 14) X(10, 6) X(10, 8)

static bool supported_length(index_int_t length)
{
#define HPCG_MATCH_LENGTH(K, KEEP) if(length == K) return true;
    HPCG_BACKWARD_TDM_SHAPES(HPCG_MATCH_LENGTH)
#undef HPCG_MATCH_LENGTH
    return false;
}

static int tile_count(int rows)
{
    return (rows - 1) / tile_rows + 1; // called only for nonempty colors
}

__global__ __launch_bounds__(tile_rows)
void classify(int n, int offset, int k, const index_int_t* diag, signed char* tags)
{
    const int gid = blockIdx.x * tile_rows;
    const int first = offset + gid;
    const int lane = threadIdx.x;
    const index_int_t d = diag[first];
    const bool same = lane >= n - gid || diag[first + lane] == d;
    const bool uniform = __syncthreads_and(same);
    if(lane == 0)
        tags[blockIdx.x] = uniform && d >= 0 && d < width - k ? static_cast<signed char>(d) : -1;
}

// One workgroup per candidate color. Read the tags in parallel, stopping
// each lane at its first rectangle. No atomic updates or tag copies to host.
__global__ __launch_bounds__(tile_rows)
void has_rectangle(int tiles, const signed char* tags, unsigned char* result)
{
    bool found = false;
    for(int t = threadIdx.x; t < tiles && !found; t += tile_rows)
        found = tags[t] >= 0;
    const bool any = __syncthreads_or(found);
    if(threadIdx.x == 0)
        *result = any;
}

static void setup(SparseMatrix& A)
{
    if(A.backward_tiles)
        ClearBackwardTiles(A);

#ifdef HPCG_MEMMGMT
    if(!allocator.HasBackwardTileBudget())
        return;
#endif
    const auto m = A.localNumberOfRows;
    if(A.ell_width != width || !A.upper_len || !A.diag_idx ||
       A.nblocks <= 0 || A.nblocks > MAX_COLORS || !MaxBackwardTileBytes(m))
        return;

    const bool zero = BranchFreeRows() && A.lower_len;
    std::vector<int> start(A.nblocks, -1);
    int total = 0;
    for(int i = 0; i < A.nblocks && i <= A.ublocks; ++i)
    {
        const auto n = A.sizes[i], offset = A.offsets[i];
        if(n < SYMGS_SMALL_COLOR || offset < 0 || n > m || offset > m - n ||
           !supported_length(A.upper_len[i]) || !(zero || resumes_lower_sum(i, A)))
            continue;

        const int tiles = tile_count(n);
        if(tiles > INT_MAX - total)
            return;
        start[i] = total;
        total += tiles;
    }
    if(total == 0)
        return;

    signed char* tags = nullptr;
    const hipError_t err = deviceMalloc(reinterpret_cast<void**>(&tags), size_t(total) * sizeof(*tags));
    if(err == hipErrorMemoryAllocation)
    {
        // The metadata is optional. Consume hipMalloc's last error (the
        // bounded allocator may instead have returned OOM without a HIP call).
        const hipError_t pending = hipGetLastError();
        if(pending != hipErrorMemoryAllocation)
            HIP_CHECK(pending);
        return;
    }
    HIP_CHECK(err);

    // The setup workspace also holds sweep lengths, but they are already on
    // the host here. Use just one byte per candidate for the return transfer.
    auto* results = static_cast<unsigned char*>(workspace);
    int candidates = 0;
    for(int i = 0; i < A.nblocks; ++i)
    {
        if(start[i] < 0)
            continue;
        const int tiles = tile_count(A.sizes[i]);
        classify<<<tiles, tile_rows>>>(A.sizes[i], A.offsets[i], A.upper_len[i], A.diag_idx, tags + start[i]);
        HIP_CHECK(hipGetLastError());
        has_rectangle<<<1, tile_rows>>>(tiles, tags + start[i], results + candidates++);
        HIP_CHECK(hipGetLastError());
    }

    unsigned char host_results[MAX_COLORS];
    HIP_CHECK(hipMemcpy(host_results, results, candidates * sizeof(*results), hipMemcpyDeviceToHost));
    bool any = false;
    int candidate = 0;
    for(int& first : start)
    {
        if(first < 0)
            continue;
        if(host_results[candidate++])
            any = true;
        else
            first = -1;
    }

    if(any)
        A.backward_tiles = new(std::nothrow) BackwardTilePlan{tags, std::move(start)};
    if(!A.backward_tiles)
        HIP_CHECK(deviceFree(tags));
}

#ifdef HPCG_TDM_DEVICE
template <Sweep S>
__device__ __forceinline__ void begin_row(int row, const double* diagonal, const double* sums,
                                          const double* x, double& diagval, double& sum)
{
    if constexpr(S == Sweep::post)
        sum = __builtin_nontemporal_load(sums + row);
    else
    {
        diagval = __builtin_nontemporal_load(diagonal);
        if constexpr(S == Sweep::zero)
            sum = x[row] * diagval;
        // For a kept sweep the prefix starts at +0.0.
    }
}

// Both LDS and mixed tiles visit slots in the order of the stock sweep. Its
// post-smoother can read halo columns; the zero-guess sweeps cannot.
template <Sweep S, int KEEP>
__device__ __forceinline__ void visit_slot(int slot, index_int_t c, double v, int row, int offset,
                                           int m, int first_changed, double diagval, double* sums,
                                           const double* x, double& sum)
{
    const bool valid = S == Sweep::post ? c >= 0 : c >= offset && c < m;
    const double prod = fma(-v, x[valid ? c : row], sum);
    sum = valid ? prod : sum;
    if constexpr(S == Sweep::keep)
    {
        if(slot + 1 == KEEP)
        {
            const bool unchanged = c >= offset && c < first_changed;
            __builtin_nontemporal_store(bits_sum(unchanged ? sum_bits(sum) : SYMGS_NO_KEPT_SUM), sums + row);
            sum = fma(x[row], diagval, sum);
        }
    }
}
#endif

template <Sweep S, int K, int KEEP>
__global__ __launch_bounds__(tile_rows)
void backward(int m, int n, int offset, int first_changed,
              const signed char* __restrict__ tags, const index_int_t* __restrict__ diag_idx,
              const index_int_t* __restrict__ col, const double* __restrict__ val,
              const double* __restrict__ inv, double* __restrict__ sums, double* __restrict__ x)
{
#ifdef HPCG_TDM_DEVICE
    static_assert(K >= slots && K < width && (S == Sweep::keep ? KEEP > 0 && KEEP < K : KEEP == 0));
    constexpr int panels = (K + slots - 1) / slots;
    const int gid = blockIdx.x * tile_rows;
    const int first = offset + gid, rows = min(tile_rows, n - gid), lane = threadIdx.x;
    const int tag = tags[blockIdx.x];
    double sum = 0.0, diagval = 0.0;
    if(tag < 0)
    {
        if(lane >= rows)
            return;
        const int row = first + lane;
        // ExtractSweepLengths only accepts K if all rows fit inside ELL.
        // Mixed tiles start at each row's own diagonal, not the tile's first.
        const size_t diagonal = size_t(__builtin_nontemporal_load(diag_idx + row)) * m + row;
        begin_row<S>(row, val + diagonal, sums, x, diagval, sum);
#pragma unroll
        for(int p = 0; p < K; ++p)
        {
            const size_t idx = diagonal + size_t(1 + p) * m;
            visit_slot<S, KEEP>(p, __builtin_nontemporal_load(col + idx), __builtin_nontemporal_load(val + idx),
                                row, offset, m, first_changed, diagval, sums, x, sum);
        }
        __builtin_nontemporal_store(sum * __builtin_nontemporal_load(inv + row), x + row);
        return;
    }

    extern __shared__ __align__(128) double bwd_tile_lds[];
    double* sv = bwd_tile_lds;
    auto* sc = reinterpret_cast<index_int_t*>(sv + 2 * slots * tile_rows);
    const size_t diagonal = size_t(tag) * m + first;
    const bool producer = gfx1250_tdm::producer_wave();
    if(producer)
    {
        gfx1250_tdm::load_rectangle(sv, val + diagonal + m, m, rows, slots);
        gfx1250_tdm::load_rectangle(sc, col + diagonal + m, m, rows, slots);
    }
    // Compute first + lane only for live lanes: even the last color may end
    // at INT_MAX. All lanes, including the tail, participate in every barrier.
    if(lane < rows)
        begin_row<S>(first + lane, val + diagonal + lane, sums, x, diagval, sum);

#pragma unroll
    for(int p = 0; p < panels; ++p)
    {
        gfx1250_tdm::wait_panel_ready();
        if(p + 1 < panels && producer)
        {
            const int count = min(slots, K - (p + 1) * slots);
            const int next = ((p + 1) % 2) * slots * tile_rows;
            const size_t g = diagonal + size_t(1 + (p + 1) * slots) * m;
            gfx1250_tdm::load_rectangle(sv + next, val + g, m, rows, count);
            gfx1250_tdm::load_rectangle(sc + next, col + g, m, rows, count);
        }
        if(lane < rows)
        {
            const int row = first + lane;
            const int base = (p % 2) * slots * tile_rows + lane;
#pragma unroll
            for(int s = 0; s < slots; ++s)
            {
                if(p * slots + s < K)
                {
                    // A partial tile is packed at its live-row pitch in LDS.
                    const int idx = base + s * rows;
                    visit_slot<S, KEEP>(p * slots + s, sc[idx], sv[idx], row, offset, m,
                                        first_changed, diagval, sums, x, sum);
                }
            }
        }
    }
    if(lane < rows)
    {
        const int row = first + lane;
        __builtin_nontemporal_store(sum * __builtin_nontemporal_load(inv + row), x + row);
    }
#endif
}

template <Sweep S, int K, int KEEP>
static bool launch_fixed(int i, const SparseMatrix& A, Vector& x, const signed char* tags)
{
    constexpr size_t lds = 2 * slots * tile_rows * (sizeof(double) + sizeof(index_int_t));
    backward<S, K, KEEP><<<tile_count(A.sizes[i]), tile_rows, lds, stream_interior>>>(
        A.localNumberOfRows, A.sizes[i], A.offsets[i], A.first_changed, tags, A.diag_idx,
        A.ell_col_ind, A.ell_val, A.inv_diag, A.lower_sum, x.d_values);
    HIP_CHECK(hipGetLastError());
#ifdef GOOGLE_TEST
    ++A.backward_tiles->launches;
#endif
    return true;
}

template <Sweep S>
static bool launch(int i, const SparseMatrix& A, Vector& x)
{
    const auto* plan = A.backward_tiles;
    if(!plan || plan->start[i] < 0)
        return false;
    const signed char* tags = plan->diag + plan->start[i];
    const auto k = A.upper_len[i];
    const auto keep = S == Sweep::keep && A.upper_keep ? A.upper_keep[i] : 0;
#define HPCG_MATCH_SHAPE(K, KEEP)                                         \
    if(k == K && (S != Sweep::keep || keep == KEEP))                      \
        return launch_fixed<S, K, S == Sweep::keep ? KEEP : 0>(i, A, x, tags);
    HPCG_BACKWARD_TDM_SHAPES(HPCG_MATCH_SHAPE)
#undef HPCG_MATCH_SHAPE
    return false;
}
#undef HPCG_BACKWARD_TDM_SHAPES
} // namespace backward_tdm
