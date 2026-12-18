// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// dep8_fuse_fmha.cu -- the C ABI of the context_fuse_fmha fast path. JIT-built for sm_107a by library.py next to this
// file (torch.utils.cpp_extension.load, is_python_module=False), once per MMA K (the build adds -DK64ID=0x20000000u
// for the K = 64 FP8 MMA), and bound with ctypes. Every entry returns 0 or a nonzero code; dep8_fuse_last_error()
// names the failure (thread-local).
//
//   dep8_fuse_abi()                        ABI version (kAbi)
//   dep8_fuse_kernel_info(out, n)          registers, local bytes, static smem, dynamic smem, max threads per block,
//                                          K of the MMA (32 or 64), SMs of the current device
//   dep8_fuse_attn(...)                    one layer's context attention (the persistent FUSE kernel, plain launch)
//   dep8_fuse_attn_heads(..., qh, kvh)     the same with qh query heads per token in q and kvh KV heads per sub-page in
//   the pool
//                                          (head split, compact receive buffers: qh = 8 x kvh); dep8_fuse_attn = (128,
//                                          16)
//   dep8_fuse_fold_q(...)                  the query fold: q8[t][i] = e4m3(f32(qkv[t][i]) * bmm1[1]) for the 128 x 64
//                                          query columns of the call's rows, and bmm1_fold = {bmm1[0] / bmm1[1], 1}
//
// Both launches are graph-capturable (no host sync, no allocation); the tensor maps are encoded on the host per call
// and passed by value.

// The served configuration of the kernel's knobs (fuse_fmha.cuh). These are the settings every timing and accuracy
// number of the kernel was measured with; K64ID comes from the build. KORD 2 ("sink tile last": key tiles 1 .. last,
// then tile 0) replaced the research builds' REV 1 (last-to-first): under REV 1 a key dominating late in the visible
// range set the running max first and the P of every older key was rounded to e4m3 against it.
// SUSP, NSTGV and PEEL change scheduling only (bitwise the same results); their served values are per GPU: the VR
// values below, and on GB300 (the sm_103a build, library.py TARGET_DEFINES: DEP8_FUSE_GB300_SCHEDULE) the plain-wait
// MMA warps, 4 K/V stages and the unpeeled main loop (faster on GB300; PEEL 0, SUSP 0 and NSTGV 4 each help),
// bitwise the VR values'
// output.
#if defined(DEP8_FUSE_GB300_SCHEDULE)
#define SUSP 0
#define NSTGV 4
#define PEEL 0
// GB300 at FP32: the softmax warps are register-bound at the 168-register launch cap, so the
// packed row sum (RSUM2) pays only with the REGBAL split (softmax 224 / roles 56): -6.2..-7.2 % per call on 9 served
// shapes, bitwise the previous build (165 registers, no REGBAL, scalar row sum) on every one.
#define REGBAL 1
#define REGHI 224
#define REGLO 56
#define RSUM2 1
#else
#define SUSP 1
#define NSTGV 6
#define PEEL 1
#endif
#define KORD 2
#define F16C 1
#define DESC 1
#define PFAST 1
#define KVSPLIT 1
#define LAZYF 1
#define TPGV 2
#define FUSE 1
// SM32 1 (default): the softmax in FP32 as the stock sm_103a context kernel computes it (f32 exponent
// argument, ex2.approx.ftz.f32 per element, f32 row sum, P scale 448); SM32 0 (the build flag -DSM32=0) is the former
// f16 softmax (f16 exponent argument, ex2.approx.f16x2, f16 row-sum partials), kept only for an A/B and not for any
// served number.
#ifndef SM32
#define SM32 1
#endif
#include "fuse_fmha.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <string>

namespace dep8_fuse
{

constexpr int kAbi = 2; // 2: dep8_fuse_attn_heads (head split)
constexpr int kKT = 128;
using Config = KC<kKT, NSTGV, 0>;
#define DEP8_FUSE_KERNEL ofmha_kernel<kKT, NSTGV, 0>

thread_local std::string g_err;

int fail(int code, std::string const& what)
{
    g_err = what;
    return code;
}

// Per-device "dynamic shared memory attribute set" flags (a process may drive several devices).
bool g_smem_set[64] = {};

int current_device(int* dev)
{
    cudaError_t e = cudaGetDevice(dev);
    if (e != cudaSuccess)
        return fail(1, std::string("cudaGetDevice: ") + cudaGetErrorString(e));
    if (*dev < 0 || *dev >= 64)
        return fail(1, "device index out of range");
    return 0;
}

// The two TMA descriptors: Q as 3-D (64 B, 128 heads, tokens), box (64, 8, 16); the pool as 4-D (64 B, 32 tokens,
// 16 KV heads, sub-pages), box (64, 32, 1, 1); both SWIZZLE_64B, out-of-bounds boxes filled with zeros.
PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;

int encode_maps(OfParams& P, void const* q, int ntok, int qheads, void const* pool, long long nsub, int kvheads)
{
    if (!g_encode)
    {
        cudaDriverEntryPointQueryResult qr;
        if (cudaGetDriverEntryPointByVersion(
                "cuTensorMapEncodeTiled", (void**) &g_encode, 12000, cudaEnableDefault, &qr)
                != cudaSuccess
            || !g_encode)
            return -1;
    }
    cuuint64_t qd[3] = {64, (cuuint64_t) qheads, (cuuint64_t) ntok}, qs[2] = {64, 64 * (cuuint64_t) qheads};
    cuuint32_t qbx[3] = {64, 8, 16}, es[4] = {1, 1, 1, 1};
    CUresult r = g_encode(&P.qmap, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<void*>(q), qd, qs, qbx, es,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS)
        return -2;
    cuuint64_t kd[4] = {64, 32, (cuuint64_t) kvheads, (cuuint64_t) nsub},
               ks[3] = {64, 64 * 32, 64 * 32 * (cuuint64_t) kvheads};
    cuuint32_t kb[4] = {64, 32, 1, 1};
    r = g_encode(&P.kvmap, CU_TENSOR_MAP_DATA_TYPE_UINT8, 4, const_cast<void*>(pool), kd, ks, kb, es,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS)
        return -3;
    return 0;
}

// q8 [tokens][128 * 64] e4m3 from the fused BF16 operand's query columns, 8 elements per thread.
__global__ void __launch_bounds__(256) fold_q_kernel(__nv_bfloat16 const* __restrict__ qkv, long long qkv_stride,
    uint8_t* __restrict__ q8, int ntok, float const* __restrict__ bmm1, float* __restrict__ bmm1_fold)
{
    constexpr int kVecPerRow = 128 * 64 / 8;
    float const c = __ldg(bmm1 + 1);
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        bmm1_fold[0] = __ldg(bmm1) / c;
        bmm1_fold[1] = 1.0f;
    }
    long long const total = (long long) ntok * kVecPerRow;
    for (long long idx = (long long) blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (long long) gridDim.x * blockDim.x)
    {
        long long const t = idx / kVecPerRow;
        int const v = (int) (idx % kVecPerRow);
        const uint4 in = *reinterpret_cast<uint4 const*>(qkv + t * qkv_stride + (long long) v * 8);
        __nv_bfloat162 const* h = reinterpret_cast<__nv_bfloat162 const*>(&in);
        uint16_t o[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            float2 f = __bfloat1622float2(h[i]);
            f.x = __fmul_rn(f.x, c);
            f.y = __fmul_rn(f.y, c);
            o[i] = (uint16_t) __nv_cvt_float2_to_fp8x2(f, __NV_SATFINITE, __NV_E4M3);
        }
        uint2 out;
        out.x = (uint32_t) o[0] | ((uint32_t) o[1] << 16);
        out.y = (uint32_t) o[2] | ((uint32_t) o[3] << 16);
        *reinterpret_cast<uint2*>(q8 + t * (128 * 64) + (long long) v * 8) = out;
    }
}

} // namespace dep8_fuse

extern "C"
{

    char const* dep8_fuse_last_error()
    {
        return dep8_fuse::g_err.c_str();
    }

    int dep8_fuse_abi()
    {
        return dep8_fuse::kAbi;
    }

    // out[0..6] = registers, local bytes, static smem, dynamic smem, max threads per block, MMA K, SMs.
    int dep8_fuse_kernel_info(long long* out, int n)
    {
        using namespace dep8_fuse;
        if (n < 7)
            return fail(2, "kernel_info needs 7 slots");
        cudaFuncAttributes fa;
        cudaError_t e = cudaFuncGetAttributes(&fa, DEP8_FUSE_KERNEL);
        if (e != cudaSuccess)
            return fail(3, std::string("cudaFuncGetAttributes: ") + cudaGetErrorString(e));
        int dev = 0, sms = 0;
        if (current_device(&dev))
            return 1;
        e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        if (e != cudaSuccess)
            return fail(3, std::string("cudaDeviceGetAttribute: ") + cudaGetErrorString(e));
        out[0] = fa.numRegs;
        out[1] = (long long) fa.localSizeBytes;
        out[2] = (long long) fa.sharedSizeBytes;
        out[3] = (long long) Config::SMEM;
        out[4] = fa.maxThreadsPerBlock;
        out[5] = K64ID != 0u ? 64 : 32;
        out[6] = sms;
        return 0;
    }

    // q: e4m3 [ntok][128][64] (folded); pool: the layer's 4-D sub-page view [nsub][16][32][64] e4m3; btab: int32
    // [batch][2][maxb] (row 0 K, row 1 V sub-page ids); reqs: int32 [batch][4] = {q offset, new tokens, kv length, 0};
    // units: int32 [nunits][4] = {request, KV head, first token, 0} in the static schedule's order; bmm1: [2] fp32 with
    // bmm1[1] == 1; bmm2: [1] fp32; out: bf16 rows of out_stride elements, columns head * 64 + d; rec: nullable int64
    // [grid][4] (start / end clock64 and globaltimer per CTA); grid <= SMs.
    int dep8_fuse_attn_heads(void const* q, int ntok, void const* pool, long long nsub, int const* btab, int maxb,
        int const* reqs, int const* units, int nunits, float const* bmm1, float const* bmm2, void* out, int out_stride,
        long long* rec, int grid, void* stream, int qheads, int kvheads)
    {
        using namespace dep8_fuse;
        if (nunits <= 0 || ntok <= 0)
            return 0;
        if (grid <= 0)
            return fail(4, "grid must be positive");
        // The device code addresses heads only through the two maps (query head 8 x kvh, KV head kvh) and the O column
        // 8 x kvh: any (qheads, kvheads) with qheads == 8 x kvheads is the same kernel over a narrower buffer.
        if (kvheads < 1 || kvheads > 16 || qheads != 8 * kvheads)
            return fail(8, "need 1 <= kvheads <= 16 and qheads == 8 x kvheads");
        OfParams P;
        memset(&P, 0, sizeof(P));
        int const e = encode_maps(P, q, ntok, qheads, pool, nsub, kvheads);
        if (e)
            return fail(5, "cuTensorMapEncodeTiled failed (code " + std::to_string(e) + ")");
        P.btab = btab;
        P.reqs = reinterpret_cast<int4 const*>(reqs);
        P.units = reinterpret_cast<int4 const*>(units);
        P.bmm1 = bmm1;
        P.bmm2 = bmm2;
        P.out = reinterpret_cast<uint16_t*>(out);
        P.rec = rec;
        P.maxb = maxb;
        P.nunits = nunits;
        P.out_stride = out_stride;
        P.flags = 0;
        if (grid > nunits)
            grid = nunits;
        int dev = 0;
        if (current_device(&dev))
            return 1;
        if (!g_smem_set[dev])
        {
            cudaError_t a = cudaFuncSetAttribute(
                DEP8_FUSE_KERNEL, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) Config::SMEM);
            if (a != cudaSuccess)
                return fail(6, std::string("cudaFuncSetAttribute: ") + cudaGetErrorString(a));
            g_smem_set[dev] = true;
        }
        DEP8_FUSE_KERNEL<<<grid, 384, Config::SMEM, reinterpret_cast<cudaStream_t>(stream)>>>(P);
        cudaError_t l = cudaGetLastError();
        if (l != cudaSuccess)
            return fail(7, std::string("launch: ") + cudaGetErrorString(l));
        return 0;
    }

    int dep8_fuse_attn(void const* q, int ntok, void const* pool, long long nsub, int const* btab, int maxb,
        int const* reqs, int const* units, int nunits, float const* bmm1, float const* bmm2, void* out, int out_stride,
        long long* rec, int grid, void* stream)
    {
        return dep8_fuse_attn_heads(q, ntok, pool, nsub, btab, maxb, reqs, units, nunits, bmm1, bmm2, out, out_stride,
            rec, grid, stream, 128, 16);
    }

    // qkv: bf16 [>= ntok][>= 128 * 64] with row stride qkv_stride elements (the query columns first), 16-byte aligned
    // rows; q8: e4m3 [ntok][128 * 64]; bmm1: [2] fp32 {s, s * log2 e} as the context preprocess writes it; bmm1_fold:
    // [2] fp32 out.
    int dep8_fuse_fold_q(
        void const* qkv, long long qkv_stride, void* q8, int ntok, float const* bmm1, float* bmm1_fold, void* stream)
    {
        using namespace dep8_fuse;
        if (ntok < 0)
            return fail(8, "negative token count");
        long long const vecs = (long long) (ntok > 0 ? ntok : 1) * (128 * 64 / 8);
        int const blocks = (int) ((vecs + 255) / 256 < 4096 ? (vecs + 255) / 256 : 4096);
        fold_q_kernel<<<blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
            reinterpret_cast<__nv_bfloat16 const*>(qkv), qkv_stride, reinterpret_cast<uint8_t*>(q8), ntok, bmm1,
            bmm1_fold);
        cudaError_t l = cudaGetLastError();
        if (l != cudaSuccess)
            return fail(9, std::string("fold launch: ") + cudaGetErrorString(l));
        return 0;
    }

} // extern "C"
