// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// ctx_head_split's device helpers (C ABI, ctypes). Pool layout = FUSE's: sub-pages
// [S, 16 KV heads, 32 tokens, 64 B] e4m3 (32 KiB); one KV head of one sub-page is 2 KiB contiguous, a 2-head share 4
// KiB at byte 2,048 x first_head. Measured: gather + contiguous copy-engine push,
// O bitwise over 3 x 16 pipelined layers on 8 ranks; flags written by a one-thread kernel (cuStreamWriteValue32 refuses
// a peer's MNNVL word) and waited by a stream memory op on the rank's own word (or a spin
// kernel).
#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>

#define HS_ABI 1
static constexpr size_t kSub = 32768, kHead = 2048, kShare = 4096;
static thread_local cudaError_t g_last = cudaSuccess;

extern "C" int dep8_hs_abi()
{
    return HS_ABI;
}

extern "C" char const* dep8_hs_last_error()
{
    return cudaGetErrorString(g_last);
}

static int rc(cudaError_t e)
{
    g_last = e;
    return (int) e;
}

// Gather: `shares` 2-head shares of `n` sub-pages each (compact order K0, V0, K1, V1, ...: sub[j] = the pool sub-page)
// into dst + share x stride + 4 KiB x j. One launch for every share of a layer; `ctas` CTAs of 512 threads.
__global__ void dep8_hs_gather_kernel(char* __restrict__ dst, long long stride, char const* __restrict__ pool,
    int32_t const* __restrict__ sub, int32_t const* __restrict__ heads, int n, int shares)
{
    constexpr int per = kShare / sizeof(uint4);
    long long const total = (long long) shares * n * per;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long) gridDim.x * blockDim.x)
    {
        long long const piece = i / per;
        int const w = (int) (i - piece * per);
        int const sh = (int) (piece / n), j = (int) (piece - (long long) sh * n);
        uint4 const* src = reinterpret_cast<uint4 const*>(pool + (size_t) sub[j] * kSub + (size_t) heads[sh] * kHead);
        reinterpret_cast<uint4*>(dst + sh * stride + (size_t) j * kShare)[w] = __ldg(src + w);
    }
}

extern "C" int dep8_hs_gather(void* dst, long long stride, void const* pool, void const* sub, void const* heads, int n,
    int shares, int ctas, void* stream)
{
    if (n <= 0 || shares <= 0)
        return 0;
    dep8_hs_gather_kernel<<<ctas, 512, 0, (cudaStream_t) stream>>>(
        (char*) dst, stride, (char const*) pool, (int32_t const*) sub, (int32_t const*) heads, n, shares);
    return rc(cudaGetLastError());
}

// Contiguous / 2-D copy-engine copy (D2D or peer fabric).
extern "C" int dep8_hs_copy2d(
    void* dst, size_t dpitch, void const* src, size_t spitch, size_t width, size_t height, void* stream)
{
    if (!height || !width)
        return 0;
    return rc(
        cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, cudaMemcpyDeviceToDevice, (cudaStream_t) stream));
}

// Flag write (any word, peer fabric included): after the stream's earlier work, fence, store, fence.
__global__ void dep8_hs_write_kernel(unsigned volatile* addr, unsigned value)
{
    __threadfence_system();
    *addr = value;
    __threadfence_system();
}

extern "C" int dep8_hs_flag_write(void* addr, unsigned value, void* stream)
{
    dep8_hs_write_kernel<<<1, 1, 0, (cudaStream_t) stream>>>((unsigned volatile*) addr, value);
    return rc(cudaGetLastError());
}

// Flag wait on this rank's own word (*addr >= value): mode 0 = stream memory op (no SM), 1 = one-thread spin kernel.
__global__ void dep8_hs_spin_kernel(unsigned volatile* addr, unsigned value)
{
    while (*addr < value)
    {
        __nanosleep(256);
    }
    __threadfence_system();
}

extern "C" int dep8_hs_flag_wait(void* addr, unsigned value, int mode, void* stream)
{
    if (mode == 0)
    {
        CUresult r = cuStreamWaitValue32((CUstream) stream, (CUdeviceptr) addr, value, CU_STREAM_WAIT_VALUE_GEQ);
        g_last = r == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
        return (int) r;
    }
    dep8_hs_spin_kernel<<<1, 1, 0, (cudaStream_t) stream>>>((unsigned volatile*) addr, value);
    return rc(cudaGetLastError());
}

// Post-combine signal (captured into a breakable prefill graph segment: fixed parameters): one increment per forward.
__global__ void dep8_hs_signal_kernel(unsigned* addr)
{
    __threadfence();
    atomicAdd(addr, 1u);
}

extern "C" int dep8_hs_signal(void* addr, void* stream)
{
    dep8_hs_signal_kernel<<<1, 1, 0, (cudaStream_t) stream>>>((unsigned*) addr);
    return rc(cudaGetLastError());
}
