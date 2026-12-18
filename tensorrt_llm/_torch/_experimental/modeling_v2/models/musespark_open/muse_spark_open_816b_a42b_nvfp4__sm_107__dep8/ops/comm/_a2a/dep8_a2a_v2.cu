// C ABI around the dep8 a2a v2 kernels (a2a_v2.cuh), bound with ctypes by the target's a2a_decode fast path.
// JIT-built for sm_107a by library.py next to this file (torch.utils.cpp_extension.load, is_python_module=False).
#include "a2a_v2.cuh"

#define EXPORT extern "C" __attribute__((visibility("default")))

using namespace dep8a2a;

EXPORT int dep8_a2a_v2_abi()
{
    return 3; // 3: V2DispatchArgs.real_rows (gen lever gen_pad_route)
}

// out[0..7] = sizeof(V2DispatchArgs), sizeof(V2CombineArgs), fence-protocol sync bytes, LL sync bytes for `ep`,
//             max tokens per rank, max ep, LL dispatch row bytes, LL combine row bytes
EXPORT int dep8_a2a_v2_sizes(int64_t* out, int ep)
{
    out[0] = (int64_t) sizeof(V2DispatchArgs);
    out[1] = (int64_t) sizeof(V2CombineArgs);
    out[2] = kSyBytes;
    out[3] = sy_bytes_ll(ep);
    out[4] = kV2MaxTokens;
    out[5] = kV2MaxEp;
    out[6] = kLLRowBytes;
    out[7] = kLLCRowBytes;
    return 0;
}

// ll != 0: LL dispatch; else fence dispatch (256 threads). Returns 0, a cudaError_t, or < 0 outside the envelope.
EXPORT int dep8_a2a_v2_dispatch(V2DispatchArgs const* a, int ll, cudaStream_t s)
{
    return ll ? v2ll_dispatch_launch(*a, 0, s) : v2_dispatch_launch(*a, 256, 0, s);
}

// push_ctas > 0: LL push combine with that many push CTAs; else pull combine (a->split CTAs per token).
EXPORT int dep8_a2a_v2_combine(V2CombineArgs const* a, int push_ctas, cudaStream_t s)
{
    return push_ctas > 0 ? v2ll_combine_launch(*a, push_ctas, 0, s) : v2_combine_launch(*a, 0, s);
}

// After a v2 dispatch whose combine never ran (reset_state): make the next dispatch epoch unused so far.
__global__ void dep8_v2_epoch_resync_kernel(uint8_t* my_sy)
{
    uint32_t volatile* ed = reinterpret_cast<uint32_t volatile*>(my_sy + kSyOffEpochD);
    uint32_t volatile* ec = reinterpret_cast<uint32_t volatile*>(my_sy + kSyOffEpochC);
    uint32_t const m = *ed > *ec ? *ed : *ec;
    *ed = m;
    *ec = m;
}

EXPORT int dep8_a2a_v2_epoch_resync(uint8_t* my_sy, cudaStream_t s)
{
    dep8_v2_epoch_resync_kernel<<<1, 1, 0, s>>>(my_sy);
    return (int) cudaGetLastError();
}
