// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "conversion.h"
#include "tensorrt_llm/visual_gen/common/torchLibrary.h"
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
TRTLLM_VG_NAMESPACE_BEGIN

namespace
{
void checkScale(at::Tensor const& t, at::Device device, bool scalar)
{
    TORCH_CHECK(t.is_cuda() && t.device() == device && t.scalar_type() == at::kFloat && t.is_contiguous()
            && t.numel() > 0 && (!scalar || t.numel() == 1),
        "scale/factor must be same-device contiguous FP32, scalar when requested");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 4 == 0, "unaligned FP32 pointer");
}

bool overlaps(at::Tensor const& a, at::Tensor const& b)
{
    auto ap = reinterpret_cast<uintptr_t>(a.data_ptr()), bp = reinterpret_cast<uintptr_t>(b.data_ptr());
    return ap < bp + b.numel() * b.element_size() && bp < ap + a.numel() * a.element_size();
}

void checkQuantIo(
    at::Tensor const& input, at::Tensor const& scale, at::Tensor const& factor, at::Tensor const& output, int64_t mode)
{
    TORCH_CHECK(mode >= 0 && mode <= 2, "mode must be0,1,2");
    TORCH_CHECK(input.is_cuda() && input.scalar_type() == at::kBFloat16 && input.is_contiguous() && input.dim() >= 2
            && input.numel() > 0,
        "input must be nonempty contiguous CUDA BF16, rank>=2");
    checkScale(scale, input.device(), true);
    checkScale(factor, input.device(), true);
    TORCH_CHECK(output.is_cuda() && output.device() == input.device()
            && output.scalar_type() == at::ScalarType::Float8_e4m3fn && output.is_contiguous()
            && output.sizes() == input.sizes(),
        "output must be same-shape contiguous CUDA E4M3FN");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0
            && reinterpret_cast<uintptr_t>(output.data_ptr()) % 8 == 0,
        "native Vec8 requires16B input and8B output alignment");
    TORCH_CHECK(!overlaps(input, output) && !overlaps(scale, output) && !overlaps(factor, output),
        "output may not overlap input/scale/factor");
}

void checkCastIo(at::Tensor const& input, at::Tensor const& output, int64_t mode)
{
    TORCH_CHECK(mode == 0 || mode == 1, "cast mode must be0 or1");
    TORCH_CHECK(input.is_cuda() && input.scalar_type() == at::kBFloat16 && input.is_contiguous() && input.dim() >= 1
            && input.numel() > 0,
        "cast input must be nonempty contiguous CUDA BF16 rank>=1");
    TORCH_CHECK(output.is_cuda() && output.device() == input.device() && output.scalar_type() == at::kFloat
            && output.is_contiguous() && output.sizes() == input.sizes(),
        "cast output must be same-shape contiguous same-device CUDA FP32");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0
            && reinterpret_cast<uintptr_t>(output.data_ptr()) % 16 == 0,
        "cast pointers need16B alignment");
    TORCH_CHECK(!overlaps(input, output), "cast output must not overlap BF16 input");
}

} // namespace

void quantOutConfig(at::Tensor input, at::Tensor scale, at::Tensor factor, at::Tensor output, int64_t mode, bool pdl,
    int64_t blocks, int64_t threads)
{
    checkQuantIo(input, scale, factor, output, mode);
    TORCH_CHECK(blocks > 0, "blocks must be positive");
    TORCH_CHECK(threads == 128 || threads == 256 || threads == 512, "threads must be128,256,512");
    c10::cuda::CUDAGuard guard(input.device());
    cudaFuncAttributes attrFn{};
    C10_CUDA_CHECK(quantAttributes(&attrFn, mode));
    int gridLimit = 0, threadLimit = 0, registerLimit = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&gridLimit, cudaDevAttrMaxGridDimX, input.get_device()));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&threadLimit, cudaDevAttrMaxThreadsPerBlock, input.get_device()));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&registerLimit, cudaDevAttrMaxRegistersPerBlock, input.get_device()));
    TORCH_CHECK(blocks <= gridLimit, "blocks exceeds actual device grid limit");
    TORCH_CHECK(threads <= threadLimit && threads <= attrFn.maxThreadsPerBlock,
        "threads exceeds actual device/function maximum");
    TORCH_CHECK(
        static_cast<int64_t>(attrFn.numRegs) * threads <= registerLimit, "register budget exceeds actual block limit");
    auto stream = at::cuda::getCurrentCUDAStream();
    C10_CUDA_CHECK(launchQuant(input.data_ptr(), scale.data_ptr<float>(), factor.data_ptr<float>(), output.data_ptr(),
        input.numel(), mode, pdl, blocks, threads, stream));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor quantizeConfig(
    at::Tensor input, at::Tensor scale, at::Tensor factor, int64_t mode, bool pdl, int64_t blocks, int64_t threads)
{
    auto output = at::empty(input.sizes(), input.options().dtype(at::ScalarType::Float8_e4m3fn));
    quantOutConfig(input, scale, factor, output, mode, pdl, blocks, threads);
    return output;
}

void castOut(at::Tensor input, at::Tensor output, int64_t mode, int64_t blocks, int64_t threads)
{
    checkCastIo(input, output, mode);
    TORCH_CHECK(blocks > 0, "cast blocks must be positive");
    TORCH_CHECK(threads == 128 || threads == 256 || threads == 512, "cast threads must be128/256/512");
    c10::cuda::CUDAGuard guard(input.device());
    cudaFuncAttributes attr{};
    C10_CUDA_CHECK(castAttributes(&attr, mode));
    int gridLimit = 0, threadLimit = 0, registerLimit = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&gridLimit, cudaDevAttrMaxGridDimX, input.get_device()));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&threadLimit, cudaDevAttrMaxThreadsPerBlock, input.get_device()));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&registerLimit, cudaDevAttrMaxRegistersPerBlock, input.get_device()));
    TORCH_CHECK(blocks <= gridLimit, "cast grid exceeds actual device limit");
    TORCH_CHECK(threads <= threadLimit && threads <= attr.maxThreadsPerBlock, "cast threads exceeds actual limit");
    TORCH_CHECK(attr.numRegs > 0 && int64_t(attr.numRegs) * threads <= registerLimit,
        "cast register budget exceeds block limit");
    auto stream = at::cuda::getCurrentCUDAStream();
    C10_CUDA_CHECK(
        launchCast(input.data_ptr(), output.data_ptr<float>(), input.numel(), mode, blocks, threads, stream));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor cast(at::Tensor input, int64_t mode, int64_t blocks, int64_t threads)
{
    auto output = at::empty(input.sizes(), input.options().dtype(at::kFloat));
    castOut(input, output, mode, blocks, threads);
    return output;
}

at::Tensor makeFactors(at::Tensor scales, bool exactRn, bool pdl)
{
    checkScale(scales, scales.device(), false);
    c10::cuda::CUDAGuard guard(scales.device());
    auto out = at::empty_like(scales);
    C10_CUDA_CHECK(launchFactors(scales.data_ptr<float>(), out.data_ptr<float>(), scales.numel(), exactRn, pdl,
        at::cuda::getCurrentCUDAStream()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

TRTLLM_VG_LIBRARY_FRAGMENT(m)
{
    m.def(
        "quantize_config(Tensor input, Tensor scale, Tensor factor, int mode, bool pdl, int blocks, int threads) -> "
        "Tensor");
    m.def(
        "quant_out_config(Tensor input, Tensor scale, Tensor factor, Tensor(a!) output, int mode, bool pdl, int "
        "blocks, int threads) -> ()");
    m.def("factors(Tensor scales, bool exact_rn, bool pdl) -> Tensor");
    m.def("cast(Tensor input, int mode, int blocks, int threads) -> Tensor");
    m.def("cast_out(Tensor input, Tensor(a!) output, int mode, int blocks, int threads) -> ()");
}

TRTLLM_VG_LIBRARY_IMPL(CUDA, m)
{
    m.impl("quantize_config", &quantizeConfig);
    m.impl("quant_out_config", &quantOutConfig);
    m.impl("factors", &makeFactors);
    m.impl("cast", &cast);
    m.impl("cast_out", &castOut);
}

TRTLLM_VG_NAMESPACE_END
