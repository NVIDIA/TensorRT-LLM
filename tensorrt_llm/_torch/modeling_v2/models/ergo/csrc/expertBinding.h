// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ergo/csrc/expertLayout.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cmath>
#include <tuple>
#include <vector>

TRTLLM_MV2_NAMESPACE_BEGIN

//! Validate operands and dispatch to the current target's expert group.
template <typename Group>
struct ExpertBinding
{
    //! Probe on the current CUDA device before allocating the workspace.
    static std::vector<int64_t> probe()
    {
        // Test the tensor map format on the active driver before any rank allocates peers.
        auto probe = at::empty({128}, at::TensorOptions().device(at::kCUDA).dtype(at::kByte));
        if (!Group::supported(probe.mutable_data_ptr()))
        {
            return {};
        }
        auto const layout = Group::layout();
        return {layout.bytes, layout.activation, layout.scales, layout.expertIds, layout.weights};
    }

    //! Return the weighted BF16 sums for this rank.
    static at::Tensor run(at::TensorList buffers, int64_t rank, at::Tensor const& fc1, at::Tensor const& fc1Scales,
        at::Tensor const& fc2, at::Tensor const& fc2Scales, at::Tensor const& gamma, int64_t rows, double eps,
        int64_t timeoutSeconds)
    {
        c10::cuda::CUDAGuard const deviceGuard(fc1.device());
        auto const peers = validate(buffers, rank, fc1, fc1Scales, fc2, fc2Scales, gamma, rows, eps, timeoutSeconds);
        auto const stream = at::cuda::getCurrentCUDAStream(fc1.get_device());
        auto out = at::empty({rows, kernels::kHidden}, fc1.options().dtype(at::kBFloat16));
        auto const result = Group::launch(peers, rank, fc1.const_data_ptr(), fc1Scales.const_data_ptr(),
            fc2.const_data_ptr(), fc2Scales.const_data_ptr(), gamma.const_data_ptr<float>(), static_cast<int>(rows),
            static_cast<float>(eps), static_cast<unsigned>(timeoutSeconds), out.mutable_data_ptr(), stream);
        TORCH_CHECK(result == cudaSuccess, "Ergo expert launch failed: ", cudaGetErrorString(result));
        return out;
    }

    //! Return this rank's weighted BF16 sums and the BF16 shared expert's rows for `x` through the [out, in] `up` and
    //! `down` projections, from one launch. The group sets the shared rows per routed row and the shared width.
    static std::tuple<at::Tensor, at::Tensor> runShared(at::TensorList buffers, int64_t rank, at::Tensor const& fc1,
        at::Tensor const& fc1Scales, at::Tensor const& fc2, at::Tensor const& fc2Scales, at::Tensor const& gamma,
        int64_t rows, double eps, int64_t timeoutSeconds, at::Tensor const& x, at::Tensor const& up,
        at::Tensor const& down)
    {
        using kernels::kHidden;
        constexpr int64_t kInter = Group::kSharedInter;
        c10::cuda::CUDAGuard const deviceGuard(fc1.device());
        auto const peers = validate(buffers, rank, fc1, fc1Scales, fc2, fc2Scales, gamma, rows, eps, timeoutSeconds);
        int64_t const sharedRows = rows * Group::kSharedRowsPerRow;
        checkRows(fc1, x, sharedRows, kHidden);
        checkRows(fc1, up, kInter, kHidden);
        checkRows(fc1, down, kHidden, kInter);
        auto const stream = at::cuda::getCurrentCUDAStream(fc1.get_device());
        auto const options = fc1.options().dtype(at::kBFloat16);
        auto out = at::empty({rows, kHidden}, options);
        auto shared = at::empty({sharedRows, kHidden}, options);
        auto inter = at::empty({sharedRows, kInter}, options);
        kernels::SharedOperands const operands{x.const_data_ptr(), up.const_data_ptr(), down.const_data_ptr(),
            inter.mutable_data_ptr(), shared.mutable_data_ptr()};
        auto const result = Group::launchShared(peers, rank, fc1.const_data_ptr(), fc1Scales.const_data_ptr(),
            fc2.const_data_ptr(), fc2Scales.const_data_ptr(), gamma.const_data_ptr<float>(), static_cast<int>(rows),
            static_cast<float>(eps), static_cast<unsigned>(timeoutSeconds), out.mutable_data_ptr(), operands, stream);
        TORCH_CHECK(result == cudaSuccess, "Ergo expert launch failed: ", cudaGetErrorString(result));
        return {out, shared};
    }

    //! `runShared` for a pair: write this rank's half for both ranks' rows `x` into `partials` [2 x rows, kHidden] of
    //! this rank's workspace (its own rows) and of the partner's (the partner's rows, as the block of this rank), then
    //! return this rank's weighted BF16 sums.
    static at::Tensor runPaired(at::TensorList buffers, int64_t rank, at::Tensor const& fc1,
        at::Tensor const& fc1Scales, at::Tensor const& fc2, at::Tensor const& fc2Scales, at::Tensor const& gamma,
        int64_t rows, double eps, int64_t timeoutSeconds, at::Tensor const& x, at::Tensor const& up,
        at::Tensor const& down, at::Tensor const& partials)
    {
        using kernels::kHidden;
        constexpr int64_t kInter = Group::kSharedInter;
        c10::cuda::CUDAGuard const deviceGuard(fc1.device());
        auto const peers = validate(buffers, rank, fc1, fc1Scales, fc2, fc2Scales, gamma, rows, eps, timeoutSeconds);
        int64_t const sharedRows = rows * Group::kSharedRowsPerRow;
        checkRows(fc1, x, sharedRows, kHidden);
        checkRows(fc1, up, kInter, kHidden);
        checkRows(fc1, down, kHidden, kInter);
        checkRows(fc1, partials, sharedRows, kHidden);
        // The partner's partials sit at the same offset of its workspace, past the expert arena.
        auto const base = reinterpret_cast<uintptr_t>(buffers[rank].const_data_ptr());
        auto const start = reinterpret_cast<uintptr_t>(partials.const_data_ptr());
        auto const end = start + static_cast<uintptr_t>(partials.nbytes());
        auto const input = reinterpret_cast<uintptr_t>(x.const_data_ptr());
        TORCH_CHECK(start >= base + static_cast<uintptr_t>(Group::layout().bytes)
                && end <= base + static_cast<uintptr_t>(buffers[rank].numel())
                && (end <= input || input + static_cast<uintptr_t>(x.nbytes()) <= start),
            "Pair partials must lie in this rank's workspace past the expert arena, apart from the rows");
        auto const stream = at::cuda::getCurrentCUDAStream(fc1.get_device());
        auto const options = fc1.options().dtype(at::kBFloat16);
        auto out = at::empty({rows, kHidden}, options);
        auto inter = at::empty({sharedRows, kInter}, options);
        kernels::SharedOperands const operands{x.const_data_ptr(), up.const_data_ptr(), down.const_data_ptr(),
            inter.mutable_data_ptr(), partials.mutable_data_ptr()};
        auto const result = Group::launchShared(peers, rank, fc1.const_data_ptr(), fc1Scales.const_data_ptr(),
            fc2.const_data_ptr(), fc2Scales.const_data_ptr(), gamma.const_data_ptr<float>(), static_cast<int>(rows),
            static_cast<float>(eps), static_cast<unsigned>(timeoutSeconds), out.mutable_data_ptr(), operands, stream);
        TORCH_CHECK(result == cudaSuccess, "Ergo expert launch failed: ", cudaGetErrorString(result));
        return out;
    }

private:
    static void checkRows(at::Tensor const& like, at::Tensor const& tensor, int64_t height, int64_t width)
    {
        TORCH_CHECK(tensor.device() == like.device() && tensor.scalar_type() == at::kBFloat16 && tensor.is_contiguous()
                && tensor.dim() == 2 && tensor.size(0) == height && tensor.size(1) == width
                && reinterpret_cast<uintptr_t>(tensor.const_data_ptr()) % 128 == 0,
            "Expected contiguous, aligned BF16 on ", like.device(), " with shape [", height, ", ", width, "]");
    }

    static typename Group::Peers validate(at::TensorList buffers, int64_t rank, at::Tensor const& fc1,
        at::Tensor const& fc1Scales, at::Tensor const& fc2, at::Tensor const& fc2Scales, at::Tensor const& gamma,
        int64_t rows, double eps, int64_t timeoutSeconds)
    {
        using namespace kernels;
        constexpr int kRanks = Group::kRanks;
        constexpr int kExpertsPerRank = Group::kExpertsPerRank;
        TORCH_CHECK(buffers.size() == kRanks && rank >= 0 && rank < kRanks, "Expected ", kRanks,
            " peer buffers and a valid EP rank");
        TORCH_CHECK(Group::accepts(rows), "Unsupported local expert row count ", rows);
        TORCH_CHECK(timeoutSeconds > 0 && timeoutSeconds <= 86400, "Invalid expert communication timeout");
        float const epsilon = static_cast<float>(eps);
        TORCH_CHECK(std::isfinite(epsilon) && epsilon > 0.0f, "Expected finite positive RMSNorm epsilon");
        TORCH_CHECK(fc1.is_cuda(), "Expected CUDA expert weights");

        auto const check = [&](at::Tensor const& tensor, at::ScalarType dtype, at::IntArrayRef shape)
        {
            TORCH_CHECK(tensor.device() == fc1.device() && tensor.scalar_type() == dtype && tensor.is_contiguous()
                    && tensor.sizes() == shape && reinterpret_cast<uintptr_t>(tensor.const_data_ptr()) % 128 == 0,
                "Expected contiguous, aligned ", dtype, " on ", fc1.device(), " with shape ", shape);
        };
        check(fc1, at::kByte, {kExpertsPerRank, kIntermediate, kHidden / 2});
        check(fc1Scales, at::kByte, {kExpertsPerRank, kIntermediate, kHidden / 32});
        check(fc2, at::kByte, {kExpertsPerRank, kHidden, kIntermediate / 2});
        check(fc2Scales, at::kByte, {kExpertsPerRank, kHidden, kIntermediate / 32});
        check(gamma, at::kFloat, {kExpertsPerRank, kHidden});

        auto const bytes = buffers[0].numel();
        auto const required = Group::layout().bytes;
        TORCH_CHECK(
            bytes == required || (Group::kAllowExtraSpace && bytes > required), "Invalid expert workspace size");
        std::array<int64_t, kRanks> peers{};
        for (int i = 0; i < kRanks; ++i)
        {
            check(buffers[i], at::kByte, {bytes});
            peers[i] = reinterpret_cast<int64_t>(buffers[i].mutable_data_ptr());
            TORCH_CHECK(peers[i] % Group::kAlignment == 0, "Unaligned expert workspace");
            for (int j = 0; j < i; ++j)
            {
                TORCH_CHECK(std::abs(peers[i] - peers[j]) >= bytes, "Overlapping expert peer arenas");
            }
        }
        return peers;
    }
};

TRTLLM_MV2_NAMESPACE_END
