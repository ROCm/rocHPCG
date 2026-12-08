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

// Private to ComputeSYMGS.cpp. One workgroup handles a contiguous tile of a
// single color; only the matrix planes are staged. Prior colors of y stay live.
namespace forward_tdm
{
constexpr unsigned tile_rows = 128;
constexpr int slots = 8;

#ifdef HPCG_TDM_DEVICE
struct alignas(128) Panel
{
    double      val[slots * tile_rows];
    index_int_t col[slots * tile_rows];
};

__device__ __forceinline__ void load_panel(Panel& panel, const index_int_t* col, const double* val,
                                          unsigned m, unsigned rows, unsigned count)
{
    if(gfx1250_tdm::producer_wave())
    {
        gfx1250_tdm::load_rectangle(panel.val, val, m, rows, count);
        gfx1250_tdm::load_rectangle(panel.col, col, m, rows, count);
    }
}
#endif

template <int LEN>
__global__ __launch_bounds__(tile_rows)
void kernel_forward_tdm(unsigned m, unsigned n, index_int_t offset,
                        const index_int_t* __restrict__ col, const double* __restrict__ val,
                        const index_int_t* __restrict__ diag_idx, const double* __restrict__ inv_diag,
                        const double* __restrict__ rhs, double* __restrict__ y)
{
#ifdef HPCG_TDM_DEVICE
    static_assert(LEN >= 16 && LEN <= 26);
    constexpr int count = (LEN + slots - 1) / slots;
    __shared__ Panel panels[2];
    const unsigned start = blockIdx.x * tile_rows;
    const unsigned rows = min(tile_rows, n - start);
    const unsigned first = offset + start, lane = threadIdx.x, row = first + lane;

    load_panel(panels[0], col + first, val + first, m, rows, slots);
    double sum = 0.0;
    index_int_t diag = 0;
    if(lane < rows)
    {
        sum = __builtin_nontemporal_load(rhs + row);
        diag = __builtin_nontemporal_load(diag_idx + row);
    }
#pragma unroll
    for(int p = 0; p < count; ++p)
    {
        gfx1250_tdm::wait_panel_ready();
        if(p + 1 < count)
        {
            const int next_slot = (p + 1) * slots;
            const size_t next = first + size_t(next_slot) * m;
            load_panel(panels[(p + 1) % 2], col + next, val + next, m, rows,
                       min(slots, LEN - next_slot));
        }
        if(lane < rows)
        {
#pragma unroll
            for(int s = 0; s < slots; ++s)
            {
                const int slot = p * slots + s;
                if(slot < LEN)
                {
                    const unsigned idx = s * rows + lane;
                    const index_int_t c = panels[p % 2].col[idx];
                    const double v = panels[p % 2].val[idx];
                    const bool valid = slot < diag && c >= 0 && c < offset;
                    const double prod = fma(-v, y[valid ? c : row], sum);
                    sum = valid ? prod : sum;
                }
            }
        }
    }
    if(lane < rows)
        __builtin_nontemporal_store(sum * __builtin_nontemporal_load(inv_diag + row), y + row);
#endif
}
} // namespace forward_tdm
