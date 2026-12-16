/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
// The MoE branch of a decode step of up to 32 rows (GLM-5.3-Flash at moe_tp4) in one persistent launch, routing and
// the shared expert included. The shapes are decodeMoe.h's.
#pragma once

#include "glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/csrc/decodeMoe.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cuda_runtime.h>

#include <cstdint>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{

//! The most rows (tokens) one decodeMoeWide() call takes.
constexpr int kDecodeMoeWideMaxRows = 32;
//! The largest activation magnitude (the clamped SwiGLU times the routing weight, at most limit^2 max(1, scaling)) the
//! kernel's e4m3 activation holds: e4m3's largest finite value.
constexpr double kDecodeMoeWideMaxActivation = 448.;

//! The bytes of the workspace every decodeMoeWide() call works in.
constexpr int64_t kDecodeMoeWideWorkspaceBytes = 1439744;
//! The alignment the workspace must start at.
constexpr int64_t kDecodeMoeWideWorkspaceAlignment = 128;

//! One persistent launch on `stream`: the rows' 1 x 128 FP8 quantization, routing, FC1 + SwiGLU and FC2 of every
//! routed expert the rows select (each on only the rows that select it) and of the shared expert. `args` are
//! decodeMoe()'s, with `rows` from 1 to kDecodeMoeWideMaxRows and `limit`^2 max(1, `scaling`) at most
//! kDecodeMoeWideMaxActivation.
//!
//! The kernel's scratch (the quantized rows, activations, per-pass and per-row completion counters double-buffered by
//! call parity, per-CTA call epochs) is `workspace`: kDecodeMoeWideWorkspaceBytes of device memory starting on a
//! kDecodeMoeWideWorkspaceAlignment boundary, zeroed before its first call and then left to the kernel, which keeps
//! it valid for the next call. Calls that share a workspace must be stream-ordered. The kernel needs every CTA
//! resident at once (one per SM).
//!
//! Returns cudaErrorInvalidValue for a row count or limit out of range or a misaligned workspace,
//! cudaErrorNotSupported on a device with fewer SMs than the kernel's smallest grid,
//! cudaErrorCooperativeLaunchTooLarge when the device cannot hold the whole grid at once (the launch would hang rather
//! than fail), and otherwise the result of the CUDA calls.
cudaError_t decodeMoeWide(DecodeMoeArgs const& args, void* workspace, cudaStream_t stream);

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
