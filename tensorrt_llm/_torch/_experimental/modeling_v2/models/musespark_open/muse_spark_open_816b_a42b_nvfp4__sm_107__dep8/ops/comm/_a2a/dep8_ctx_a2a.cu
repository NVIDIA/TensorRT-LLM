// C ABI around the dep8 ctx combine kernels (ctx_a2a.cuh), bound with ctypes by the target's a2a_context_combine
// fast path. JIT-built for sm_107a by library.py next to this file (torch.utils.cpp_extension.load).
#include "ctx_a2a.cuh"

#define EXPORT extern "C" __attribute__((visibility("default")))

using namespace dep8ctx;

EXPORT int dep8_ctx_a2a_abi()
{
    return 2;
}

// out[0..2] = sizeof(CtxCombineArgs), max ep, top_k
EXPORT int dep8_ctx_a2a_sizes(int64_t* out)
{
    out[0] = (int64_t) sizeof(CtxCombineArgs);
    out[1] = kMaxEp;
    out[2] = kTopK;
    return 0;
}

// Prepare-combine (flag_val += 1) + persistent combine. Returns 0, a cudaError_t, or -1 outside the supported set.
EXPORT int dep8_ctx_a2a_combine(CtxCombineArgs const* a, int pdl, cudaStream_t s)
{
    return ctx_combine_launch(*a, pdl, s, nullptr);
}
