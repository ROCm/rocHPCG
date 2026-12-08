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
 @file Memory.cpp

 HPCG routine
 */

#include "Memory.hpp"
#include "utils.hpp"

#include <algorithm>
#include <hip/hip_runtime_api.h>

namespace {
constexpr size_t pool_alignment = 1UL << 21;
constexpr size_t pool_bytes(size_t bytes)
{
    return bytes == 0 ? 0 : ((bytes - 1) / pool_alignment + 1) * pool_alignment;
}
}

hipAllocator_t::hipAllocator_t(void)
{
    // Initialize sizes
    this->total_mem_ = 0;
    this->free_mem_ = 0;
    this->used_mem_ = 0;

    // Initialize buffer
    this->buffer_ = NULL;
}

hipAllocator_t::~hipAllocator_t(void)
{
    // Call clear function
    HIP_CHECK(this->Clear());
}

hipError_t hipAllocator_t::Initialize(int rank,
                                      int nprocs,
                                      index_int_t nx,
                                      index_int_t ny,
                                      index_int_t nz)
{
    this->rank_ = rank;

    size_t tile_bytes;
    const size_t required = ComputeMaxMemoryRequirements_(nprocs, nx, ny, nz, tile_bytes);
    constexpr size_t minimum = 1UL << 27;
    const size_t base = std::max(required, minimum);

    size_t free_mem;
    size_t total_mem;
    HIP_CHECK(hipMemGetInfo(&free_mem, &total_mem));

    if(base > free_mem)
    {
        if(rank == 0)
        {
            fprintf(stderr, "Insufficient memory. Requesting %lu MB (%lu MB currently available)\n",
                    base >> 20,
                    free_mem >> 20);
        }

        return hipErrorMemoryAllocation;
    }

    // Tags are optional: don't displace mandatory allocations or reject a
    // geometry that fit the original pool. The free-memory snapshot can race
    // another rank's allocation, so also handle OOM on the enlarged request.
    bool budget = tile_bytes != 0 && tile_bytes <= free_mem - required;
    size_t size = budget ? std::max(required + tile_bytes, minimum) : base;
    char* buffer = nullptr;
    hipError_t err = hipMalloc(reinterpret_cast<void**>(&buffer), size);
    if(err == hipErrorMemoryAllocation && size > base)
    {
        const auto pending = hipGetLastError();
        if(pending != hipErrorMemoryAllocation)
            RETURN_IF_HIP_ERROR(pending);
        budget = false;
        size = base;
        err = hipMalloc(reinterpret_cast<void**>(&buffer), size);
    }
    RETURN_IF_HIP_ERROR(err);
    err = hipMemset(buffer, 0, size);
    if(err != hipSuccess)
    {
        HIP_CHECK(hipFree(buffer));
        return err;
    }

    this->buffer_ = buffer;
    this->backward_tile_budget_ = budget;
    this->total_mem_ = size;
    this->free_mem_ = size;

    return hipSuccess;
}

hipError_t hipAllocator_t::Clear(void)
{
    if(this->used_mem_ != 0)
    {
        fprintf(stderr, "*** WARNING *** Memory leak detected on device\n");
        return hipErrorMemoryAllocation;
    }

    if(this->total_mem_ > 0)
    {
        RETURN_IF_HIP_ERROR(hipFree(this->buffer_));

        this->buffer_ = nullptr;
        this->backward_tile_budget_ = false;
        this->total_mem_ = 0;
        this->free_mem_ = 0;
        this->used_mem_ = 0;
    }

    return hipSuccess;
}

hipError_t hipAllocator_t::Alloc(void** ptr, size_t size)
{
    size = pool_bytes(size);

    // Check if sufficient free memory available
    if(this->free_mem_ < size)
    {
        return hipErrorMemoryAllocation;
    }

    // Iterator through the list of objects
    std::list<hipMemObject_t*>::iterator it = this->objects_.begin();

    // Find a spot
    while(true)
    {
        // If list is empty
        if(this->objects_.empty())
        {
            this->objects_.push_back(new hipMemObject_t);

            this->objects_.back()->size = size;
            this->objects_.back()->address = this->buffer_;

            *ptr = reinterpret_cast<void*>(this->buffer_);

            break;
        }
        // If we are at the end of the list, allocate
        // here if sufficient free memory is left
        else if(it == this->objects_.end())
        {
            // Get last object
            hipMemObject_t* obj = this->objects_.back();

            // Check if enough free memory at the end
            size_t slot = (this->buffer_ + this->total_mem_)
                        - (this->objects_.back()->address + this->objects_.back()->size);

            // Out of memory
            if(slot < size)
            {
                return hipErrorMemoryAllocation;
            }

            this->objects_.push_back(new hipMemObject_t);

            this->objects_.back()->size = size;
            this->objects_.back()->address = obj->address + obj->size;

            // Assign memory region to ptr
            *ptr = reinterpret_cast<void*>(this->objects_.back()->address);

            break;
        }
        // Try to squeeze in somewhere
        else
        {
            // Get current object
            hipMemObject_t* curr = *it;
            hipMemObject_t* next = *(++it);

            if(it == this->objects_.end())
            {
                continue;
            }

            // Check if enough free memory between the two objects
            size_t slot = next->address - (curr->address + curr->size);

            // Size not sufficient, keep searching
            if(slot < size)
            {
                continue;
            }

            // Insert new object
            this->objects_.insert(it, new hipMemObject_t);
            --it;

            (*it)->size = size;
            (*it)->address = curr->address + curr->size;

            *ptr = reinterpret_cast<void*>((*it)->address);

            break;
        }
    }

    this->free_mem_ -= size;
    this->used_mem_ += size;

    return hipSuccess;
}

hipError_t hipAllocator_t::Realloc(void* ptr, size_t size)
{
    size = pool_bytes(size);

    std::list<hipMemObject_t*>::iterator it = this->objects_.begin();

    if(this->objects_.empty())
    {
        return hipErrorInvalidDevicePointer;
    }

    while(true)
    {
        if(it == this->objects_.end())
        {
            return hipErrorInvalidDevicePointer;
        }

        if((*it)->address == ptr)
        {
            this->free_mem_ += (*it)->size;
            this->free_mem_ -= size;
            this->used_mem_ -= (*it)->size;
            this->used_mem_ += size;

            (*it)->size = size;

            break;
        }

        ++it;
    }

    return hipSuccess;
}

hipError_t hipAllocator_t::Free(void* ptr)
{
    std::list<hipMemObject_t*>::iterator it = this->objects_.begin();

    if(this->objects_.empty() == true)
    {
        return hipErrorInvalidDevicePointer;
    }

    while(true)
    {
        if(it == this->objects_.end())
        {
            return hipErrorInvalidDevicePointer;
        }

        if((*it)->address == ptr)
        {
            this->free_mem_ += (*it)->size;
            this->used_mem_ -= (*it)->size;

            this->objects_.erase(it);

            break;
        }

        ++it;
    }

    return hipSuccess;
}

size_t hipAllocator_t::ComputeMaxMemoryRequirements_(int nprocs,
                                                     index_int_t nx,
                                                     index_int_t ny,
                                                     index_int_t nz,
                                                     size_t& tile_bytes) const
{
    index_int_t m = nx * ny * nz;
    int numberOfMgLevels = 4;

    // Alignment
    constexpr size_t align = pool_alignment;

    // Each level has at most one device tag allocation. Round separately,
    // just as Alloc does; the host color table and per-workgroup LDS aren't pooled.
    tile_bytes = pool_bytes(MaxBackwardTileBytes(m));

    // rhs, initial guess and exact solution vectors
    size_t size = ((sizeof(double) * m - 1) / align + 1) * align * 3;

    // Workspace
    size += align;

    // Matrix data on finest level

    // mtxIndL
    size += ((sizeof(local_int_t) * 27 * m - 1) / align + 1) * align;

    // mtxIndG
    size += ((std::max(sizeof(global_int_t), sizeof(double)) * 27 * m - 1) / align + 1) * align;

    // matrixValues
    size += ((sizeof(double) * 27 * m - 1) / align + 1) * align;

    // nonzerosInRow
    size += ((sizeof(char) * m - 1) / align + 1) * align;

    // localToGlobalMap
    size += ((sizeof(global_int_t) * m - 1) / align + 1) * align;

    // matrixDiagonal, rowHash, c2fOperator
    size += ((sizeof(local_int_t) * m - 1) / align + 1) * align * 3;

#ifndef HPCG_NO_MPI
    // Determine two largest dimensions
    index_int_t max_dim_1 = std::max(nx, std::max(ny, nz));
    index_int_t max_dim_2 = ((nx >= ny && nx <= nz) || (nx >= nz && nx <= ny)) ? nx
                          : ((ny >= nz && ny <= nx) || (ny >= nx && ny <= nz)) ? ny
                          : nz;
    index_int_t max_sending  = (std::min(nprocs, 27) - 1) * max_dim_1 * max_dim_2;
    index_int_t max_boundary = 27 * (6 * max_dim_1 * max_dim_2 + 12 * max_dim_1 + 8);
    index_int_t max_elements = std::min(max_sending, max_boundary);

    // send_buffer
    size += ((sizeof(double) * max_elements - 1) / align + 1) * align;

    // elementsToSend
    size += ((sizeof(index_int_t) * max_elements - 1) / align + 1) * align;

    // halo_row_ind
    size += ((sizeof(index_int_t) * max_elements - 1) / align + 1) * align;

    // halo_col_ind
    size += ((sizeof(index_int_t) * std::min(max_sending * 27, max_boundary) - 1) / align + 1) * align;

    // halo_val
    size += ((sizeof(double) * std::min(max_sending * 27, max_boundary) - 1) / align + 1) * align;
#endif

    // Multigrid hierarchy
    for(int i = 1; i < numberOfMgLevels; ++i)
    {
#ifdef HPCG_REFERENCE
        // Axf
        size += ((sizeof(double) * m - 1) / align + 1) * align;

#ifndef HPCG_NO_MPI
        // Extend Axf
        size += ((sizeof(double) * max_elements - 1) / align + 1) * align;
#endif
#endif
        // New dimension
        m /= 8;
        tile_bytes += pool_bytes(MaxBackwardTileBytes(m));

        // mtxIndL and matrixValues
        size += ((sizeof(double) * 27 * m - 1) / align + 1) * align * 2;

        // mtxIndG
        size += ((sizeof(global_int_t) * 27 * m - 1) / align + 1) * align;

        // nonzerosInRow
        size += ((sizeof(char) * m - 1) / align + 1) * align;

        // localToGlobalMap
        size += ((sizeof(global_int_t) * m - 1) / align + 1) * align;

        // matrixDiagonal, rowHash, f2cOperator, c2fOperator
        size += ((sizeof(local_int_t) * m - 1) / align + 1) * align * 4;

        // rc, xc
        size += ((sizeof(double) * m - 1) / align + 1) * align * 2;

#ifndef HPCG_NO_MPI
        // New dimensions
        max_dim_1 /= 2;
        max_dim_2 /= 2;
        max_sending  = (std::min(nprocs, 27) - 1) * max_dim_1 * max_dim_2;
        max_boundary = 27 * (6 * max_dim_1 * max_dim_2 + 12 * max_dim_1 + 8);
        max_elements = std::min(max_sending, max_boundary);

        // send_buffer
        size += ((sizeof(double) * max_elements - 1) / align + 1) * align;

        // elementsToSend
        size += ((sizeof(index_int_t) * max_elements - 1) / align + 1) * align;

        // halo_row_ind
        size += ((sizeof(index_int_t) * max_elements - 1) / align + 1) * align;

        // halo_col_ind
        size += ((sizeof(index_int_t) * std::min(max_sending * 27, max_boundary) - 1) / align + 1) * align;

        // halo_val
        size += ((sizeof(double) * std::min(max_sending * 27, max_boundary) - 1) / align + 1) * align;

        // Extend xc
        size += ((sizeof(double) * max_elements - 1) / align + 1) * align;
#endif
    }

    return size;
}

hipError_t deviceMalloc(void** ptr, size_t size)
{
#ifdef HPCG_MEMMGMT
    if(size < 0)
    {
        return hipErrorInvalidValue;
    }
    else if(ptr == NULL)
    {
        return hipErrorInvalidValue;
    }

    if(size == 0)
    {
        return hipSuccess;
    }

    return allocator.Alloc(ptr, size);
#else
    return hipMalloc(ptr, size);
#endif
}

hipError_t deviceRealloc(void* ptr, size_t size)
{
#ifdef HPCG_MEMMGMT
    if(size <= 0)
    {
        return hipErrorInvalidValue;
    }
    else if(ptr == NULL)
    {
        return hipErrorInvalidValue;
    }

    return allocator.Realloc(ptr, size);
#else
    return hipSuccess;
#endif
}

hipError_t deviceDefrag(void** ptr, size_t size)
{
    if(size == 0)
    {
        return hipSuccess;
    }

#if defined(DEFRAG_OPT) && defined(HPCG_MEMMGMT)
    void* defrag;

    RETURN_IF_HIP_ERROR(deviceMalloc(&defrag, size));
    RETURN_IF_HIP_ERROR(hipMemcpy(defrag, *ptr, size, hipMemcpyDeviceToDevice));
    RETURN_IF_HIP_ERROR(deviceFree(*ptr));

    *ptr = defrag;
#endif
    return hipSuccess;
}

hipError_t deviceFree(void* ptr)
{
#ifdef HPCG_MEMMGMT
    if(ptr == NULL)
    {
        return hipErrorInvalidValue;
    }

    return allocator.Free(ptr);
#else
    return hipFree(ptr);
#endif
}
