// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
#include <cuda_bf16.h>
#include <torch/extension.h>

__device__ __forceinline__ uint2 ld_vol(uint2 const* p)
{
    uint2 v;
    asm volatile("ld.volatile.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void st_vol(uint2* p, uint32_t a, uint32_t b)
{
    asm volatile("st.volatile.global.v2.u32 [%0], {%1,%2};" ::"l"(p), "r"(a), "r"(b) : "memory");
}

__device__ __forceinline__ float2 unpack(uint32_t w)
{
    __nv_bfloat162 h = *reinterpret_cast<__nv_bfloat162*>(&w);
    return __bfloat1622float2(h);
}

__device__ __forceinline__ uint32_t pack(float a, float b)
{
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}

template <int W>
__global__ void ar_kernel(uint32_t const* __restrict__ x, uint32_t* __restrict__ out, uint8_t* mail, int rank,
    int nwords, long slot_stride, long rank_stride, uint32_t* ctr, uint32_t* done, long max_spin)
{
    uint32_t seq = *((uint32_t volatile*) ctr) + 1;
    int slot = seq % 3;
    uint2* mine = (uint2*) (mail + rank * rank_stride + slot * slot_stride);
    if (blockIdx.x == 0)
    {
        // Scrub one chunk of this rank's slot per round: a word beyond this round's rows gets tag 0, which is never a
        // valid tag. Without it, such a word keeps the tag of an old round, and a reader could take it as current
        // when the 32-bit tag repeats. Every rank has the same nwords, so no reader polls a scrubbed word.
        long maxw = slot_stride / 8;
        long nchunks = (maxw + blockDim.x - 1) / blockDim.x;
        long sw = (long) ((seq / 3) % nchunks) * blockDim.x + threadIdx.x;
        if (sw >= nwords && sw < maxw)
        {
            st_vol(mine + sw, 0u, 0u);
        }
    }
    for (int w = blockIdx.x * blockDim.x + threadIdx.x; w < nwords; w += gridDim.x * blockDim.x)
    {
        uint32_t v = x[w];
        st_vol(mine + w, v, seq);
        float2 acc = make_float2(0.f, 0.f);
#pragma unroll
        for (int p = 0; p < W; ++p)
        {
            uint32_t pv;
            if (p == rank)
            {
                pv = v;
            }
            else
            {
                uint2 const* src = (uint2 const*) (mail + p * rank_stride + slot * slot_stride) + w;
                uint2 t = ld_vol(src);
                long it = 0;
                for (; t.y != seq && it < max_spin; ++it)
                {
                    t = ld_vol(src);
                }
                if (t.y != seq)
                {
                    __trap(); // a peer missed the poll budget: abort, never sum stale data
                }
                pv = t.x;
            }
            float2 f = unpack(pv);
            acc.x += f.x;
            acc.y += f.y;
        }
        out[w] = pack(acc.x, acc.y);
    }
    __syncthreads();
    if (threadIdx.x == 0)
    {
        __threadfence();
        uint32_t prev = atomicAdd(done, 1u);
        if (prev == gridDim.x - 1)
        {
            *done = 0;
            __threadfence();
            // Tag 0 is never used (the mailbox starts zeroed). 0xFFFFFFFF and its wrapped successor 0 are both
            // 0 mod 3, so they would share a slot while a slow peer may still read the older round: restart the
            // count at 0, so the next round is 1 and the slot rotation 0 -> 1 -> 2 continues.
            *((uint32_t volatile*) ctr) = (seq == 0xFFFFFFFFu) ? 0u : seq;
        }
    }
}

void host_ar(torch::Tensor x, torch::Tensor out, int64_t mail, int64_t rank, int64_t world, int64_t slot_stride,
    int64_t rank_stride, torch::Tensor ctr, torch::Tensor done, int64_t blocks, int64_t max_spin)
{
    int nwords = x.numel() * 2 / 4;
    auto s = at::cuda::getCurrentCUDAStream();
    dim3 g(blocks), b(512);
    TORCH_CHECK(world == 4, "host mailbox all-reduce supports TP4 only");
    ar_kernel<4><<<g, b, 0, s>>>((uint32_t const*) x.data_ptr(), (uint32_t*) out.data_ptr(), (uint8_t*) mail,
        (int) rank, nwords, slot_stride, rank_stride, (uint32_t*) ctr.data_ptr(), (uint32_t*) done.data_ptr(),
        (long) max_spin);
}
