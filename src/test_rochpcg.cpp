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
 @file test_rochpcg.cpp

 HPCG routine
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <vector>
#include <hip/hip_runtime_api.h>

#ifndef HPCG_NO_MPI
#include <mpi.h>
#endif

#include "test_rochpcg.hpp"
#include "hpcg.hpp"
#include "utils.hpp"
#include "CheckAspectRatio.hpp"
#include "GenerateGeometry.hpp"
#include "SparseMatrix.hpp"
#include "GenerateProblem.hpp"
#include "GenerateCoarseProblem.hpp"
#include "SetupHalo.hpp"
#include "CheckProblem.hpp"
#include "CGData.hpp"
#include "ComputeSPMV.hpp"
#include "ComputeSPMV_ref.hpp"
#include "ComputeSYMGS.hpp"
#include "ComputeMG_ref.hpp"
#include "CG_ref.hpp"
#include "OptimizeProblem.hpp"
#include "TestCG.hpp"
#include "TestSymmetry.hpp"
#include "TestNorms.hpp"
#include "CG.hpp"
#include "ReportResults.hpp"
#include "mytimer.hpp"

std::vector<std::vector<local_int_t> > rochpcg_dim_range = {{ 16,  16,  16},
                                                            { 32,  32,  32},
                                                            { 48,  48,  48},
                                                            { 64,  64,  64},
                                                            { 80,  80,  80},
                                                            { 96,  96,  96},
                                                            {104, 104, 104},
                                                            {112, 112, 112},
                                                            {120, 120, 120},
                                                            {128, 128, 128},
                                                            {256, 256, 256},
                                                            {280, 280, 280},
                                                            {288, 288, 288}};

class parameterized_rochpcg : public testing::TestWithParam<std::vector<local_int_t> >
{
    protected:
    parameterized_rochpcg() {}
    virtual ~parameterized_rochpcg() {}
    virtual void SetUp() {}
    virtual void TearDown() {}
};

void check_niter(int size, const local_int_t* dim, int niters)
{
         if(size == 1 && dim[0] ==  16 && dim[1] ==  16 && dim[2] ==  16) { EXPECT_LE(niters, 53); }
    else if(size == 2 && dim[0] ==  16 && dim[1] ==  16 && dim[2] ==  16) { EXPECT_LE(niters, 53); }
    else if(size == 4 && dim[0] ==  16 && dim[1] ==  16 && dim[2] ==  16) { EXPECT_LE(niters, 56); }
    else if(size == 1 && dim[0] ==  32 && dim[1] ==  32 && dim[2] ==  32) { EXPECT_LE(niters, 53); }
    else if(size == 4 && dim[0] ==  32 && dim[1] ==  32 && dim[2] ==  32) { EXPECT_LE(niters, 55); }
    else if(size == 2 && dim[0] ==  48 && dim[1] ==  48 && dim[2] ==  48) { EXPECT_LE(niters, 52); }
    else if(size == 4 && dim[0] ==  48 && dim[1] ==  48 && dim[2] ==  48) { EXPECT_LE(niters, 55); }
    else if(size == 2 && dim[0] ==  64 && dim[1] ==  64 && dim[2] ==  64) { EXPECT_LE(niters, 52); }
    else if(size == 4 && dim[0] ==  64 && dim[1] ==  64 && dim[2] ==  64) { EXPECT_LE(niters, 52); }
    else if(size == 2 && dim[0] ==  80 && dim[1] ==  80 && dim[2] ==  80) { EXPECT_LE(niters, 53); }
    else if(size == 4 && dim[0] ==  80 && dim[1] ==  80 && dim[2] ==  80) { EXPECT_LE(niters, 54); }
    else if(size == 2 && dim[0] ==  96 && dim[1] ==  96 && dim[2] ==  96) { EXPECT_LE(niters, 52); }
    else if(size == 4 && dim[0] ==  96 && dim[1] ==  96 && dim[2] ==  96) { EXPECT_LE(niters, 51); }
    else if(size == 1 && dim[0] == 104 && dim[1] == 104 && dim[2] == 104) { EXPECT_LE(niters, 53); }
    else if(size == 2 && dim[0] == 104 && dim[1] == 104 && dim[2] == 104) { EXPECT_LE(niters, 51); }
    else if(size == 4 && dim[0] == 104 && dim[1] == 104 && dim[2] == 104) { EXPECT_LE(niters, 51); }
    else if(size == 2 && dim[0] == 112 && dim[1] == 112 && dim[2] == 112) { EXPECT_LE(niters, 51); }
    else if(size == 4 && dim[0] == 112 && dim[1] == 112 && dim[2] == 112) { EXPECT_LE(niters, 51); }
    else if(size == 2 && dim[0] == 120 && dim[1] == 120 && dim[2] == 120) { EXPECT_LE(niters, 51); }
    else if(size == 4 && dim[0] == 120 && dim[1] == 120 && dim[2] == 120) { EXPECT_LE(niters, 51); }
    else if(size == 2 && dim[0] == 128 && dim[1] == 128 && dim[2] == 128) { EXPECT_LE(niters, 51); }
    else if(size == 4 && dim[0] == 128 && dim[1] == 128 && dim[2] == 128) { EXPECT_LE(niters, 51); }
    else if(size == 1 && dim[0] == 256 && dim[1] == 256 && dim[2] == 256) { EXPECT_LE(niters, 52); }
    else if(size == 2 && dim[0] == 256 && dim[1] == 256 && dim[2] == 256) { EXPECT_LE(niters, 52); }
    else if(size == 4 && dim[0] == 256 && dim[1] == 256 && dim[2] == 256) { EXPECT_LE(niters, 52); }
    else if(size == 1 && dim[0] == 288 && dim[1] == 288 && dim[2] == 288) { EXPECT_LE(niters, 51); }
    else if(size == 2 && dim[0] == 288 && dim[1] == 288 && dim[2] == 288) { EXPECT_LE(niters, 51); }
    else if(size == 4 && dim[0] == 288 && dim[1] == 288 && dim[2] == 288) { EXPECT_LE(niters, 51); }
    else                                                                  { EXPECT_LE(niters, 50); }
}

TEST(SpMV, InteriorColorTails)
{
    // Exercise a one-row tile, full tiles, and short tails in differently
    // sized colors. Nonuniform data exposes mistakes in either panel pitch.
    // The last case also needs a second 1024-thread direct-load block.
    const hipStream_t saved_stream = stream_interior;
    stream_interior = nullptr;
    for(int m : {1, 3 * 127 + 2, 3 * 128, 3 * 128 + 1, 3 * 129 + 2, 3 * 1023 + 2})
    {
        SCOPED_TRACE(m);
        Geometry geom{};
        geom.size = 1;
        MGData mg{};
        SparseMatrix A{};
        A.geom = &geom;
        A.mgData = &mg;
        A.nblocks = 3;
        A.ell_width = 27;
        A.localNumberOfRows = m;
        A.localNumberOfColumns = m + 1;
        Vector x{}, y{};
        x.localLength = m + 1;
        y.localLength = m;

        std::vector<index_int_t> cols(m * 27);
        std::vector<double> vals(cols.size()), input(m + 1);
        std::vector<double> output(m + 2, -1234567.0), expected = output;
        for(int i = 0; i <= m; ++i) input[i] = (i % 37 - 18) / 7.0;
        for(int row = 0; row < m; ++row)
        {
            double sum = 0.0;
            for(int s = 0; s < 27; ++s)
            {
                const int i = s * m + row;
                const int c = i % 11 == 0 ? -1 : i % 13 == 0 ? m : (7 * row + 17 * s) % m;
                cols[i] = c;
                vals[i] = (i % 29 - 14) / 11.0;
                if(c >= 0 && c < m) sum = std::fma(vals[i], input[c], sum);
            }
            expected[row + 1] = sum;
        }

        double* guarded_y;
        HIP_CHECK(hipMalloc(&A.ell_col_ind, cols.size() * sizeof(index_int_t)));
        HIP_CHECK(hipMalloc(&A.ell_val, vals.size() * sizeof(double)));
        HIP_CHECK(hipMalloc(&x.d_values, input.size() * sizeof(double)));
        HIP_CHECK(hipMalloc(&guarded_y, output.size() * sizeof(double)));
        y.d_values = guarded_y + 1;
        HIP_CHECK(hipMemcpy(A.ell_col_ind, cols.data(), cols.size() * sizeof(index_int_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(A.ell_val, vals.data(), vals.size() * sizeof(double), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(x.d_values, input.data(), input.size() * sizeof(double), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(guarded_y, output.data(), output.size() * sizeof(double), hipMemcpyHostToDevice));
        EXPECT_EQ(ComputeSPMV(A, x, y), 0);
        HIP_CHECK(hipMemcpy(output.data(), guarded_y, output.size() * sizeof(double), hipMemcpyDeviceToHost));
        EXPECT_EQ(output, expected); // includes both output guards
        HIP_CHECK(hipFree(guarded_y));
        HIP_CHECK(hipFree(x.d_values));
        HIP_CHECK(hipFree(A.ell_val));
        HIP_CHECK(hipFree(A.ell_col_ind));
    }
    stream_interior = saved_stream;
}

template <typename T>
static T* device_copy(const std::vector<T>& values)
{
    T* ptr;
    const size_t bytes = values.size() * sizeof(T);
    HIP_CHECK(deviceMalloc(reinterpret_cast<void**>(&ptr), bytes));
    HIP_CHECK(hipMemcpy(ptr, values.data(), bytes, hipMemcpyHostToDevice));
    return ptr;
}

TEST(Memory, BackwardTileTagBound)
{
    EXPECT_EQ(MaxBackwardTileBytes(0), 0u);
    EXPECT_EQ(MaxBackwardTileBytes(199999), 0u);
    const auto first = MaxBackwardTileBytes(200000);
    if(first == 0) // Unsupported device, index width or build.
    {
        EXPECT_EQ(MaxBackwardTileBytes(1L << 28), 0u);
        return;
    }

    EXPECT_EQ(first, 1563u);
    // Two colors, each with a one-row tail. Rounding just the total row
    // count would lose a tag.
    EXPECT_EQ(MaxBackwardTileBytes(2 * 262145), 4098u);
    constexpr local_int_t rows = (1L << 28);
    // Split as (rows/2 - 127) + (rows/2 + 127): the tails require a second pool page.
    EXPECT_GT(MaxBackwardTileBytes(rows), 1u << 21);
    EXPECT_LE(MaxBackwardTileBytes(rows), (1u << 21) + MAX_COLORS);
}

static void test_symgs_backward_tiles(bool reuse_panels)
{
    // Both cases have over 200,000 rows in the color under test and a partial
    // final tile. The 10/8 case adds a lower color to mix diagonal positions;
    // the 26/18 case starts at diagonal slot zero and reuses both LDS buffers.
    constexpr int width = 27;
    const int groups = reuse_panels ? 7693 : 8001;
    const int rows_per_group = reuse_panels ? 26 : 25;
    const int upper_neighbors = reuse_panels ? 26 : 10;
    const int kept_neighbors = reuse_panels ? 18 : 8;
    const int middle = reuse_panels ? 0 : groups;
    const int upper = middle + rows_per_group * groups;
    const int first_changed = upper + kept_neighbors * groups;
    const int m = upper + upper_neighbors * groups;
    std::vector<index_int_t> cols(m * width, -1), nnz(m, 0);
    std::vector<double> vals(cols.size(), 0.0), rhs(m), expected(m), actual(m);
    auto append = [&](int row, int col, double value) {
        const int idx = nnz[row]++ * m + row;
        cols[idx] = col;
        vals[idx] = value;
    };
    auto edge = [&](int row, int col) {
        const double value = -(1 + (13 * row + 17 * col) % 7) / 8.0;
        append(row, col, value);
        append(col, row, value);
    };
    for(int row = 0; row < m; ++row)
    {
        rhs[row] = (row % 37 - 18) / 4.0;
        append(row, row, row % 3 ? 32.0 : 64.0);
        if(row < middle)
        {
            // One missing lower edge mixes the diagonal slots of the first middle tile.
            for(int j = 0; j < rows_per_group; ++j)
                if(row != 0 || j != 0) edge(row, middle + rows_per_group * row + j);
        }
        else if(row < upper)
        {
            // Store upper neighbors in order, with the kept prefix before
            // first_changed. In the mixed case, some rows cannot keep a sum.
            for(int j = 0; j < upper_neighbors; ++j)
                if(reuse_panels || j != 0 || row % 31 != 0)
                    edge(row, upper + j * groups + (row - middle) / rows_per_group);
        }
    }

    // Use the ordinary HPCG runtime for the setup workspace and memory pool.
    char name[] = "rochpcg-test", small_dim[] = "64", large_dim[] = "80", dev[32];
    char* dim = reuse_panels ? large_dim : small_dim;
    std::snprintf(dev, sizeof(dev), "--dev=%d", device_id);
    char* args[] = {name, dim, dim, dim, dev, nullptr};
    char** argv = args;
    int argc = 5;
    HPCG_Params params{};
    ASSERT_EQ(HPCG_Init(&argc, &argv, params), 0);

    SparseMatrix A{};
    InitializeSparseMatrix(A, new Geometry{});
    A.geom->size = 1; // Each MPI rank tests an independent local matrix.
    A.localNumberOfRows = A.localNumberOfColumns = m;
    A.ell_width = width;
    A.nblocks = reuse_panels ? 2 : 3;
    A.ublocks = A.nblocks - 2;
    A.sizes = reuse_panels ? new index_int_t[2]{upper, m - upper}
                          : new index_int_t[3]{middle, upper - middle, m - upper};
    A.offsets = reuse_panels ? new index_int_t[3]{0, upper, m}
                            : new index_int_t[4]{0, middle, upper, m};
    A.ell_col_ind = device_copy(cols);
    A.ell_val = device_copy(vals);
    std::vector<index_int_t> identity(m);
    std::iota(identity.begin(), identity.end(), 0);
    A.perm = device_copy(identity);
    A.d_localToGlobalMap = device_copy(std::vector<global_int_t>(identity.begin(), identity.end()));

    // Let production setup infer both the sweep lengths and which sums to keep.
    MGData mg{};
    Vector rc{};
    rc.localLength = m - first_changed;
    mg.rc = &rc;
    mg.d_f2cOperator = device_copy(std::vector<index_int_t>(identity.begin() + first_changed, identity.end()));
    A.mgData = &mg;
    ExtractDiagonal(A);
    ExtractSweepLengths(A);
    ExtractKeptSweepLengths(A);
    bool expect_plan = MaxBackwardTileBytes(m) != 0;
#ifdef HPCG_MEMMGMT
    expect_plan = expect_plan && allocator.HasBackwardTileBudget();
#endif
    EXPECT_EQ(A.backward_tiles != nullptr, reuse_panels || expect_plan);
    EXPECT_EQ(A.upper_len[A.ublocks], upper_neighbors);
    if(BranchFreeRows())
        EXPECT_EQ(A.upper_keep ? A.upper_keep[A.ublocks] : 0, kept_neighbors);
    if(reuse_panels)
    {
        EXPECT_EQ(A.first_changed, first_changed);
        if(A.backward_tiles)
        {
            const int start = A.backward_tiles->start[0];
            EXPECT_GE(start, 0);
            if(start >= 0)
            {
                signed char tag = -1;
                HIP_CHECK(hipMemcpy(&tag, A.backward_tiles->diag + start, sizeof(tag), hipMemcpyDeviceToHost));
                EXPECT_EQ(tag, 0); // A negative tag would take the per-row direct-load path.
            }
        }
    }

    auto check_tdm_launches = [&](unsigned int count) {
        if(reuse_panels && A.backward_tiles)
            EXPECT_EQ(A.backward_tiles->launches, count);
    };

    Vector r{}, x{};
    r.localLength = m;
    r.d_values = device_copy(rhs);
    HIPInitializeVector(x, m);
    auto compare_sweep = [&]() {
        // Direct serial Gauss-Seidel: no tiles, diagonal indices or cached sums.
        auto relax = [&](int row) {
            double sum = rhs[row], diagonal = 0.0;
            for(int p = 0; p < nnz[row]; ++p)
            {
                const int idx = p * m + row, col = cols[idx];
                if(col == row) diagonal = vals[idx];
                else sum = std::fma(-vals[idx], expected[col], sum);
            }
            expected[row] = sum / diagonal;
        };
        for(int row = 0; row < m; ++row) relax(row);
        for(int row = m - 1; row >= 0; --row) relax(row);
        HIP_CHECK(hipStreamSynchronize(stream_interior));
        HIP_CHECK(hipMemcpy(actual.data(), x.d_values, m * sizeof(double), hipMemcpyDeviceToHost));
        for(int row = 0; row < m; ++row)
            ASSERT_NEAR(actual[row], expected[row], 1e-13) << "row " << row;
    };

    for(bool keep : {false, true})
    {
        SCOPED_TRACE(keep ? "keep" : "zero");
        HIPZeroVector(x);
        std::fill(expected.begin(), expected.end(), 0.0);
        EXPECT_EQ(ComputeSYMGSZeroGuess(A, r, x, keep), 0);
        check_tdm_launches(keep ? 2u : 1u);
        compare_sweep();
        if(keep)
        {
            SCOPED_TRACE("post");
            for(int row = first_changed; row < m; ++row)
            {
                const double correction = (1 + row % 7) / 8.0;
                actual[row] += correction;
                expected[row] += correction;
            }
            HIP_CHECK(hipMemcpy(x.d_values + first_changed, actual.data() + first_changed,
                                (m - first_changed) * sizeof(double), hipMemcpyHostToDevice));
            EXPECT_EQ(ComputeSYMGS(A, r, x, true), 0);
            check_tdm_launches(3u);
            compare_sweep();
        }
    }

    HIPDeleteVector(x);
    HIPDeleteVector(r);
    HIP_CHECK(deviceFree(mg.d_f2cOperator));
    A.mgData = nullptr; // The injection description above is borrowed.
    DeleteMatrix(A);
    HPCG_Finalize();
}

TEST(SYMGS, MixedUniformAndTailTiles)
{
    test_symgs_backward_tiles(false);
}

TEST(SYMGS, BackwardTdmReusesPanels)
{
    if(MaxBackwardTileBytes(200000) == 0)
        GTEST_SKIP() << "Requires gfx1250 smoother TDM support";

    test_symgs_backward_tiles(true);
}

TEST_P(parameterized_rochpcg, rochpcg)
{
  std::vector<local_int_t> dim = GetParam();

  int hpcg_argc = 6;
  char** hpcg_argv = (char**)malloc(sizeof(char*) * 7);
  hpcg_argv[0] = (char*)malloc(sizeof(char) * 14);
  hpcg_argv[1] = (char*)malloc(sizeof(char) * 6);
  hpcg_argv[2] = (char*)malloc(sizeof(char) * 6);
  hpcg_argv[3] = (char*)malloc(sizeof(char) * 6);
  hpcg_argv[4] = (char*)malloc(sizeof(char) * 3);
  hpcg_argv[5] = (char*)malloc(sizeof(char) * 7);
  hpcg_argv[6] = NULL;

  sprintf(hpcg_argv[0], "rochpcg-test");
  sprintf(hpcg_argv[1], "%lld", dim[0]);
  sprintf(hpcg_argv[2], "%lld", dim[1]);
  sprintf(hpcg_argv[3], "%lld", dim[2]);
  sprintf(hpcg_argv[4], "%d", 10);
  sprintf(hpcg_argv[5], "--dev=%d", device_id);

  // Do not exceed available device memory
  hipDeviceProp_t prop;
  hipGetDeviceProperties(&prop, device_id);

  size_t total_mem = prop.totalGlobalMem >> 30;

  if(dim[0] * dim[1] * dim[2] >  2097152 && total_mem < 15 ||
     dim[0] * dim[1] * dim[2] > 23887872 && total_mem < 31 ||
     dim[0] * dim[1] * dim[2] > 86016000 && total_mem < 63)
  {
      printf("*** WARNING *** Skipping test due to insufficient memory\n");

      return;
  }

  HPCG_Params params;
  HPCG_Init(&hpcg_argc, &hpcg_argv, params);

  // Check if QuickPath option is enabled.
  // If the running time is set to zero, we minimize all paths through the program
  bool quickPath = (params.runningTime==0);

  int size = params.comm_size, rank = params.comm_rank; // Number of MPI processes, My process ID

#ifndef HPCG_NO_MPI
  MPI_Barrier(MPI_COMM_WORLD);
#endif

  local_int_t nx = (local_int_t)params.nx;
  local_int_t ny = (local_int_t)params.ny;
  local_int_t nz = (local_int_t)params.nz;

  EXPECT_EQ(CheckAspectRatio(0.125, nx, ny, nz, "local problem", rank==0), false);

  /////////////////////////
  // Problem setup Phase //
  /////////////////////////

  // Construct the geometry and linear system
  Geometry * geom = new Geometry;
  GenerateGeometry(size, rank, params.numThreads, params.pz, params.zl, params.zu, nx, ny, nz, params.npx, params.npy, params.npz, geom);

  EXPECT_EQ(CheckAspectRatio(0.125, geom->npx, geom->npy, geom->npz, "process grid", rank==0), false);

  // Use this array for collecting timing information
  std::vector< double > times(10,0.0);

  double setup_time = mytimer();

  SparseMatrix A;
  InitializeSparseMatrix(A, geom);

  Vector b, x, xexact;
  GenerateProblem(A, &b, &x, &xexact);
  SetupHalo(A);

  int numberOfMgLevels = 4; // Number of levels including first
  SparseMatrix * curLevelMatrix = &A;
  for (int level = 1; level< numberOfMgLevels; ++level) {
    GenerateCoarseProblem(*curLevelMatrix);
    curLevelMatrix = curLevelMatrix->Ac; // Make the just-constructed coarse grid the next level
  }

  setup_time = mytimer() - setup_time; // Capture total time of setup
  times[9] = setup_time; // Save it for reporting

  // Copy assembled GPU data to host for reference computations
  CopyProblemToHost(A, &b, &x, &xexact);
  CopyHaloToHost(A);

  curLevelMatrix = &A;
  for(int level = 1; level < numberOfMgLevels; ++level)
  {
    CopyCoarseProblemToHost(*curLevelMatrix);
    curLevelMatrix = curLevelMatrix->Ac;
  }

  curLevelMatrix = &A;
  Vector * curb = &b;
  Vector * curx = &x;
  Vector * curxexact = &xexact;
  for (int level = 0; level< numberOfMgLevels; ++level) {
     CheckProblem(*curLevelMatrix, curb, curx, curxexact);
     curLevelMatrix = curLevelMatrix->Ac; // Make the nextcoarse grid the next level
     curb = 0; // No vectors after the top level
     curx = 0;
     curxexact = 0;
  }

  CGData data;
  InitializeSparseCGData(A, data);



  ////////////////////////////////////
  // Reference SpMV+MG Timing Phase //
  ////////////////////////////////////

  // Call Reference SpMV and MG. Compute Optimization time as ratio of times in these routines

  local_int_t nrow = A.localNumberOfRows;
  local_int_t ncol = A.localNumberOfColumns;

  Vector x_overlap, b_computed;
  InitializeVector(x_overlap, ncol); // Overlapped copy of x vector
  InitializeVector(b_computed, nrow); // Computed RHS vector


  // Record execution time of reference SpMV and MG kernels for reporting times
  // First load vector with random values
  FillRandomVector(x_overlap);

  int numberOfCalls = 10;
  if (quickPath) numberOfCalls = 1; //QuickPath means we do on one call of each block of repetitive code
  double t_begin = mytimer();
  for (int i=0; i< numberOfCalls; ++i) {
    // b_computed = A*x_overlap
    EXPECT_EQ(ComputeSPMV_ref(A, x_overlap, b_computed), false);
    // b_computed = Minv*y_overlap
    EXPECT_EQ(ComputeMG_ref(A, b_computed, x_overlap), false);
  }
  times[8] = (mytimer() - t_begin)/((double) numberOfCalls);  // Total time divided by number of calls.

  ///////////////////////////////
  // Reference CG Timing Phase //
  ///////////////////////////////

  int global_failure = 0; // assume all is well: no failures

  int niters = 0;
  int totalNiters_ref = 0;
  double normr = 0.0;
  double normr0 = 0.0;
  int refMaxIters = 50;
  numberOfCalls = 1; // Only need to run the residual reduction analysis once

  // Compute the residual reduction for the natural ordering and reference kernels
  std::vector< double > ref_times(9,0.0);
  double tolerance = 0.0; // Set tolerance to zero to make all runs do maxIters iterations
  for (int i=0; i< numberOfCalls; ++i) {
    ZeroVector(x);
    EXPECT_EQ(CG_ref( A, data, b, x, refMaxIters, tolerance, niters, normr, normr0, &ref_times[0], true, false), false);
    totalNiters_ref += niters;
  }
  double refTolerance = normr / normr0;

  // Call user-tunable set up function.
  double t7 = mytimer();
  OptimizeProblem(A, data, b, x, xexact);
  t7 = mytimer() - t7;
  times[7] = t7;

  //////////////////////////////
  // Validation Testing Phase //
  //////////////////////////////

  TestCGData testcg_data;
  testcg_data.count_pass = testcg_data.count_fail = 0;
  TestCG(A, data, b, x, testcg_data);

  TestSymmetryData testsymmetry_data;
  TestSymmetry(A, b, xexact, testsymmetry_data);

  //////////////////////////////
  // Optimized CG Setup Phase //
  //////////////////////////////

  niters = 0;
  normr = 0.0;
  normr0 = 0.0;

  int optMaxIters = 10*refMaxIters;
  int optNiters = refMaxIters;
  double opt_worst_time = 0.0;

  std::vector< double > opt_times(10,0.0);

  // Compute the residual reduction and residual count for the user ordering and optimized kernels.
  for (int i=0; i< numberOfCalls; ++i) {
    HIPZeroVector(x); // start x at all zeros
    double last_cummulative_time = opt_times[0];
    EXPECT_EQ(CG( A, data, b, x, optMaxIters, refTolerance, niters, normr, normr0, &opt_times[0], true, false), false);
    EXPECT_LE(normr / normr0, refTolerance);
    check_niter(size, dim.data(), niters);

    // pick the largest number of iterations to guarantee convergence
    if (niters > optNiters) optNiters = niters;

    double current_time = opt_times[0] - last_cummulative_time;
    if (current_time > opt_worst_time) opt_worst_time = current_time;
  }

#ifndef HPCG_NO_MPI
// Get the absolute worst time across all MPI ranks (time in CG can be different)
  double local_opt_worst_time = opt_worst_time;
  MPI_Allreduce(&local_opt_worst_time, &opt_worst_time, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif

  ///////////////////////////////
  // Optimized CG Timing Phase //
  ///////////////////////////////

  // Here we finally run the benchmark phase
  // The variable total_runtime is the target benchmark execution time in seconds

  double total_runtime = params.runningTime;
  int numberOfCgSets = int(total_runtime / opt_worst_time) + 1; // Run at least once, account for rounding

  /* This is the timed run for a specified amount of time. */

  optMaxIters = optNiters;
  double optTolerance = 0.0;  // Force optMaxIters iterations
  TestNormsData testnorms_data;
  testnorms_data.samples = numberOfCgSets;
  testnorms_data.values = new double[numberOfCgSets];

  if(rank == 0)
  {
    opt_times[7] = times[7];
    opt_times[9] = times[9];
  }

  for (int i=0; i< numberOfCgSets; ++i) {
    HIPZeroVector(x); // Zero out x
    EXPECT_EQ(CG( A, data, b, x, optMaxIters, optTolerance, niters, normr, normr0, &times[0], true, false), false);
    check_niter(size, dim.data(), niters);

    testnorms_data.values[i] = normr / normr0; // Record scaled residual from this run
  }

  // Test Norm Results
  EXPECT_EQ(TestNorms(testnorms_data), false);

  // Clean up
  DeleteMatrix(A); // This delete will recursively delete all coarse grid data
  DeleteCGData(data);
  HIPDeleteCGData(data);
  DeleteVector(x);
  DeleteVector(b);
  DeleteVector(xexact);
  HIPDeleteVector(x);
  HIPDeleteVector(b);
  HIPDeleteVector(xexact);
  DeleteVector(x_overlap);
  DeleteVector(b_computed);
  delete [] testnorms_data.values;

  HPCG_Finalize();

  // Check for valid run
  EXPECT_EQ(testcg_data.count_fail, 0);
  EXPECT_EQ(testsymmetry_data.count_fail, 0);
  EXPECT_EQ(testnorms_data.pass, true);
  EXPECT_EQ(global_failure, false);
}

INSTANTIATE_TEST_CASE_P(rochpcg, parameterized_rochpcg, testing::ValuesIn(rochpcg_dim_range));
