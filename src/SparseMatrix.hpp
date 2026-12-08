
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
 @file SparseMatrix.hpp

 HPCG data structures for the sparse matrix
 */

#ifndef SPARSEMATRIX_HPP
#define SPARSEMATRIX_HPP

#ifndef HPCG_NO_MPI
#include <mpi.h>
#include <numa.h>
#endif

#include <vector>
#include <cassert>
#include <hip/hip_runtime_api.h>

#include "utils.hpp"
#include "Geometry.hpp"
#include "Vector.hpp"
#include "MGData.hpp"
#if __cplusplus < 201103L
// for C++03
#include <map>
typedef std::map< global_int_t, index_int_t > GlobalToLocalMap;
#else
// for C++11 or greater
#include <unordered_map>
using GlobalToLocalMap = std::unordered_map< global_int_t, index_int_t >;
#endif

// Only allocated for matrices with backward-sweep tiles suitable for TDM.
struct BackwardTilePlan {
  signed char* diag;       // device: common diagonal slot, -1 for a mixed tile
  std::vector<int> start;  // host: first tag per color, -1 to use the stock launcher
#ifdef GOOGLE_TEST
  unsigned int launches = 0; // Lets tests distinguish TDM dispatch from the stock launcher.
#endif
};

struct SparseMatrix_STRUCT {
  char  * title; //!< name of the sparse matrix
  Geometry * geom; //!< geometry associated with this matrix
  global_int_t totalNumberOfRows; //!< total number of matrix rows across all processes
  global_int_t totalNumberOfNonzeros; //!< total number of matrix nonzeros across all processes
  local_int_t localNumberOfRows; //!< number of rows local to this process
  local_int_t localNumberOfColumns;  //!< number of columns local to this process
  local_int_t localNumberOfNonzeros;  //!< number of nonzeros local to this process
  local_int_t numberOfNonzerosPerRow; //!< maximum number of nonzeros per row
  char  * nonzerosInRow;  //!< The number of nonzeros in a row will always be 27 or fewer
  global_int_t ** mtxIndG; //!< matrix indices as global values
  local_int_t ** mtxIndL; //!< matrix indices as local values
  double ** matrixValues; //!< values of matrix entries
  double ** matrixDiagonal; //!< values of matrix diagonal entries
  GlobalToLocalMap globalToLocalMap; //!< global-to-local mapping
  std::vector< global_int_t > localToGlobalMap; //!< local-to-global mapping
  mutable bool isDotProductOptimized;
  mutable bool isSpmvOptimized;
  mutable bool isMgOptimized;
  mutable bool isWaxpbyOptimized;
  /*!
   This is for storing optimized data structres created in OptimizeProblem and
   used inside optimized ComputeSPMV().
   */
  mutable struct SparseMatrix_STRUCT * Ac; // Coarse grid matrix
  mutable MGData * mgData; // Pointer to the coarse level data for this fine matrix
  void * optimizationData;  // pointer that can be used to store implementation-specific data

#ifndef HPCG_NO_MPI
  index_int_t numberOfExternalValues; //!< number of entries that are external to this process
  int numberOfSendNeighbors; //!< number of neighboring processes that will be send local data
  index_int_t totalToBeSent; //!< total number of entries to be sent
  index_int_t * elementsToSend; //!< elements to send to neighboring processes
  int * neighbors; //!< neighboring processes
  index_int_t * receiveLength; //!< lenghts of messages received from neighboring processes
  index_int_t * sendLength; //!< lenghts of messages sent to neighboring processes
  double * sendBuffer; //!< send buffer for non-blocking sends



  // HIP related structures
  MPI_Request* recv_request;
  MPI_Request* send_request;

  index_int_t* d_elementsToSend;

  double* recv_buffer;
  double* send_buffer;
  double* d_send_buffer;

  // ELL matrix storage format arrays for halo part
  index_int_t halo_rows;
  index_int_t* halo_col_ind;
  double* halo_val;
  index_int_t* halo_sweep_rows; //!< Permuted rows with halo columns, sorted
  index_int_t* halo_sweep_ptr; //!< First row of each color in halo_sweep_rows
  index_int_t* halo_sweep_col_ind; //!< ELL column indices of the rows in halo_sweep_rows
  double* halo_sweep_val; //!< ELL values of the rows in halo_sweep_rows
#endif

  index_int_t* halo_row_ind;

  // HPCG matrix storage format arrays
  char* d_nonzerosInRow;
  global_int_t* d_mtxIndG;
  local_int_t* d_mtxIndL;
  double* d_matrixValues;
  local_int_t* d_matrixDiagonal;
  global_int_t* d_localToGlobalMap;
  local_int_t* d_rowHash;

  // ELL matrix storage format arrays
  index_int_t ell_width; //!< Maximum nnz per row
  index_int_t* ell_col_ind; //!< ELL column indices
  double* ell_val; //!< ELL values

  index_int_t* diag_idx; //!< Index to diagonal value in ell_val
  double* inv_diag; //!< Inverse diagonal values

  // SymGS structures
  int nblocks; //!< Number of independent sets
  int ublocks; //!< Number of upper triangular sets
  index_int_t* sizes; //!< Number of rows of independent sets
  index_int_t* offsets; //!< Pointer to the first row of each independent set
  index_int_t* perm; //!< Permutation obtained by independent set
  index_int_t* lower_len; //!< Row entries visited by the branch-free forward sweep
  index_int_t* upper_len; //!< Row entries visited by the branch-free backward sweep
  double* lower_sum; //!< Row sums of the forward sweep at the diagonal
  index_int_t* upper_keep; //!< Row entries after the diagonal whose sum the pre-smoother keeps for the post-smoother
  index_int_t first_changed; //!< First row the prolongation writes
  BackwardTilePlan* backward_tiles; //!< Optional uniform-diagonal tags for backward TDM sweeps
};
typedef struct SparseMatrix_STRUCT SparseMatrix;

inline void ClearBackwardTiles(SparseMatrix& A) {
  if(A.backward_tiles) {
    HIP_CHECK(deviceFree(A.backward_tiles->diag));
    delete A.backward_tiles;
    A.backward_tiles = nullptr;
  }
}

/*!
  Initializes the known system matrix data structure members to 0.

  @param[in] A the known system matrix
 */
inline void InitializeSparseMatrix(SparseMatrix & A, Geometry * geom) {
  A.title = 0;
  A.geom = geom;
  A.totalNumberOfRows = 0;
  A.totalNumberOfNonzeros = 0;
  A.localNumberOfRows = 0;
  A.localNumberOfColumns = 0;
  A.localNumberOfNonzeros = 0;
  A.nonzerosInRow = 0;
  A.mtxIndG = 0;
  A.mtxIndL = 0;
  A.matrixValues = 0;
  A.matrixDiagonal = 0;

  // Optimization is ON by default. The code that switches it OFF is in the
  // functions that are meant to be optimized.
  A.isDotProductOptimized = true;
  A.isSpmvOptimized       = true;
  A.isMgOptimized      = true;
  A.isWaxpbyOptimized     = true;

#ifndef HPCG_NO_MPI
  A.numberOfExternalValues = 0;
  A.numberOfSendNeighbors = 0;
  A.totalToBeSent = 0;
  A.elementsToSend = 0;
  A.neighbors = 0;
  A.receiveLength = 0;
  A.sendLength = 0;
  A.sendBuffer = 0;

  A.recv_request = NULL;
  A.send_request = NULL;
  A.d_elementsToSend = NULL;
  A.recv_buffer = NULL;
  A.send_buffer = NULL;
  A.d_send_buffer = NULL;

  A.halo_row_ind = NULL;
  A.halo_col_ind = NULL;
  A.halo_val = NULL;
  A.halo_sweep_rows = NULL;
  A.halo_sweep_ptr = NULL;
  A.halo_sweep_col_ind = NULL;
  A.halo_sweep_val = NULL;
#endif
  A.mgData = 0; // Fine-to-coarse grid transfer initially not defined.
  A.Ac =0;

  A.ell_width = 0;
  A.ell_col_ind = NULL;
  A.ell_val = NULL;
  A.diag_idx = NULL;
  A.inv_diag = NULL;

  A.nblocks = 0;
  A.ublocks = 0;
  A.sizes = NULL;
  A.offsets = NULL;
  A.perm = NULL;
  A.lower_len = NULL;
  A.upper_len = NULL;
  A.lower_sum = NULL;
  A.upper_keep = NULL;
  A.first_changed = 0;
  A.backward_tiles = nullptr;

  return;
}

void ConvertToELL(SparseMatrix& A);
void ExtractDiagonal(SparseMatrix& A);

/*!
  Copy values from matrix diagonal into user-provided vector.

  @param[in] A the known system matrix.
  @param[inout] diagonal  Vector of diagonal values (must be allocated before call to this function).
 */
void HIPCopyMatrixDiagonal(const SparseMatrix& A, Vector& diagonal);
inline void CopyMatrixDiagonal(SparseMatrix & A, Vector & diagonal) {
    double ** curDiagA = A.matrixDiagonal;
    double * dv = diagonal.values;
    assert(A.localNumberOfRows==diagonal.localLength);
    for (local_int_t i=0; i<A.localNumberOfRows; ++i) dv[i] = *(curDiagA[i]);
    HIPCopyMatrixDiagonal(A, diagonal);
  return;
}

/*!
  Replace specified matrix diagonal value.

  @param[inout] A The system matrix.
  @param[in] diagonal  Vector of diagonal values that will replace existing matrix diagonal values.
 */
void HIPReplaceMatrixDiagonal(SparseMatrix& A, const Vector& diagonal);
inline void ReplaceMatrixDiagonal(SparseMatrix & A, Vector & diagonal) {
    double ** curDiagA = A.matrixDiagonal;
    double * dv = diagonal.values;
    assert(A.localNumberOfRows==diagonal.localLength);
    for (local_int_t i=0; i<A.localNumberOfRows; ++i) *(curDiagA[i]) = dv[i];
    HIPReplaceMatrixDiagonal(A, diagonal);
  return;
}

/*!
  Deallocates the members of the data structure of the known system matrix provided they are not 0.

  @param[in] A the known system matrix
 */
inline void DeleteMatrix(SparseMatrix & A) {

  if (A.matrixValues) {
#ifndef HPCG_CONTIGUOUS_ARRAYS
    for (local_int_t i = 0; i< A.localNumberOfRows; ++i) {
      if (A.matrixValues[i]) delete [] A.matrixValues[i];
      if (A.mtxIndG[i])      delete [] A.mtxIndG[i];
      if (A.mtxIndL[i])      delete [] A.mtxIndL[i];
    }
#else
    if (A.matrixValues[0]) delete [] A.matrixValues[0];
    if (A.mtxIndG[0])      delete [] A.mtxIndG[0];
    if (A.mtxIndL[0])      delete [] A.mtxIndL[0];
#endif
  }

  if (A.title)          delete [] A.title;
  if (A.nonzerosInRow)  delete [] A.nonzerosInRow;
  if (A.mtxIndG)        delete [] A.mtxIndG;
  if (A.mtxIndL)        delete [] A.mtxIndL;
  if (A.matrixValues)   delete [] A.matrixValues;
  if (A.matrixDiagonal) delete [] A.matrixDiagonal;

#ifndef HPCG_NO_MPI
  if (A.elementsToSend) delete [] A.elementsToSend;
  if (A.neighbors)      delete [] A.neighbors;
  if (A.receiveLength)  delete [] A.receiveLength;
  if (A.sendLength)     delete [] A.sendLength;
  if (A.sendBuffer)     delete [] A.sendBuffer;

  if(A.recv_request) delete[] A.recv_request;
  if(A.send_request) delete[] A.send_request;
  if(A.d_elementsToSend) HIP_CHECK(deviceFree(A.d_elementsToSend));

  if(A.recv_buffer)
  {
    HIP_CHECK(hipHostUnregister(A.recv_buffer));
    numa_free(A.recv_buffer, sizeof(double) * A.totalToBeSent);
  }
  if(A.send_buffer)
  {
    HIP_CHECK(hipHostUnregister(A.send_buffer));
    numa_free(A.send_buffer, sizeof(double) * A.totalToBeSent);
  }
  if(A.d_send_buffer) HIP_CHECK(deviceFree(A.d_send_buffer));

  if(A.halo_row_ind) HIP_CHECK(deviceFree(A.halo_row_ind));
  if(A.halo_col_ind) HIP_CHECK(deviceFree(A.halo_col_ind));
  if(A.halo_val) HIP_CHECK(deviceFree(A.halo_val));
  if(A.halo_sweep_rows) HIP_CHECK(deviceFree(A.halo_sweep_rows));
  if(A.halo_sweep_col_ind) HIP_CHECK(deviceFree(A.halo_sweep_col_ind));
  if(A.halo_sweep_val) HIP_CHECK(deviceFree(A.halo_sweep_val));
  delete[] A.halo_sweep_ptr;
#endif

  if (A.geom!=0) { DeleteGeometry(*A.geom); delete A.geom; A.geom = 0;}
  if (A.Ac!=0) { DeleteMatrix(*A.Ac); delete A.Ac; A.Ac = 0;} // Delete coarse matrix
  if (A.mgData!=0) { DeleteMGData(*A.mgData); delete A.mgData; A.mgData = 0;} // Delete MG data

  HIP_CHECK(deviceFree(A.ell_col_ind));
  HIP_CHECK(deviceFree(A.ell_val));
  HIP_CHECK(deviceFree(A.diag_idx));
  HIP_CHECK(deviceFree(A.inv_diag));
  HIP_CHECK(deviceFree(A.perm));
  HIP_CHECK(deviceFree(A.d_localToGlobalMap));
  if(A.lower_sum) HIP_CHECK(deviceFree(A.lower_sum));

  delete[] A.sizes;
  delete[] A.offsets;
  delete[] A.lower_len;
  delete[] A.upper_len;
  delete[] A.upper_keep;
  ClearBackwardTiles(A);

  return;
}

#endif // SPARSEMATRIX_HPP
