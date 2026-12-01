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

// Torch bindings of the target's CUDA-IPC collectives (ipcComm.h). Setup ops (slab allocation, IPC handles,
// workspace registry) carry no tensors or only CPU ones and are registered as catch-all kernels; the data ops are
// CUDA kernels with fakes in ops/comm/fakes.py. Workspaces live in a process-wide registry addressed by the id
// ipc_comm_create returns, so a captured CUDA graph only bakes in pointers that stay valid until
// ipc_comm_destroy (the Python owner destroys only after every graph that used them is gone).

#include "deepseek_v4/v41_flash_1017__sm_120__tp4_moetp2ep2/csrc/ipcComm.h"
#include "tensorrt_llm/common/envUtils.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace torch_ext
{

namespace
{

namespace ic = TRTLLM_MV2_NS::kernels::ipc_comm;

constexpr int64_t kKindF32 = 0;
constexpr int64_t kKindBf16 = 1;

struct Entry
{
    int64_t kind = -1;
    ic::F32Workspace f32;
    ic::Bf16Workspace bf16;
};

std::mutex gMutex;
std::vector<std::unique_ptr<Entry>> gEntries;

// The Entry objects are heap-owned and never move, so a pointer stays valid after the lock is released.
Entry const* lookup(int64_t id)
{
    std::lock_guard<std::mutex> lock(gMutex);
    TORCH_CHECK(id >= 0 && id < static_cast<int64_t>(gEntries.size()) && gEntries[id] != nullptr,
        "ipc_comm: unknown workspace id ", id);
    return gEntries[id].get();
}

Entry const& entry(int64_t id, int64_t kind)
{
    Entry const* e = lookup(id);
    TORCH_CHECK(e->kind == kind, "ipc_comm: workspace ", id, " is of kind ", e->kind, ", expected ", kind);
    return *e;
}

bool pdlOn(bool pdl)
{
    return pdl && tensorrt_llm::common::getEnvEnablePDL();
}

} // namespace

// ---- setup (catch-all) ----------------------------------------------------------------------------------------

int64_t ipcCommSlabAlloc(int64_t bytes)
{
    return reinterpret_cast<int64_t>(ic::slabAlloc(bytes));
}

void ipcCommSlabFree(int64_t ptr, bool opened)
{
    if (opened)
        ic::slabIpcClose(reinterpret_cast<void*>(ptr));
    else
        ic::slabFree(reinterpret_cast<void*>(ptr));
}

torch::Tensor ipcCommSlabHandle(int64_t ptr)
{
    auto t = torch::empty({ic::kIpcHandleBytes}, torch::dtype(torch::kUInt8));
    ic::slabIpcHandle(reinterpret_cast<void*>(ptr), t.data_ptr<uint8_t>());
    return t;
}

int64_t ipcCommSlabOpen(torch::Tensor const& handle)
{
    TORCH_CHECK(handle.device().is_cpu() && handle.scalar_type() == at::kByte && handle.numel() == ic::kIpcHandleBytes,
        "ipc_comm: a handle is a CPU uint8 tensor of ", ic::kIpcHandleBytes, " bytes");
    auto const h = handle.contiguous();
    return reinterpret_cast<int64_t>(ic::slabIpcOpen(h.data_ptr<uint8_t>()));
}

//! Bytes of a workspace kind's flag area (the head of every slab).
int64_t ipcCommFlagsBytes(int64_t kind)
{
    TORCH_CHECK(kind == kKindF32 || kind == kKindBf16, "ipc_comm: kind ", kind);
    return kind == kKindF32 ? ic::kF32FlagsBytes : ic::kBf16FlagsBytes;
}

//! Register a workspace over `slabs` (rank q's slab as mapped here, q = 0..W-1; slabs[rank] is this rank's own).
//! kind 0 (FP32): region = float4 per parity region, grid = blocks; kind 1 (BF16): region = 16-byte units per
//! parity region, grid = (W - 1) x chunks. Allocates the zeroed per-block epochs. Returns the workspace id.
int64_t ipcCommCreate(int64_t kind, c10::ArrayRef<int64_t> slabs, int64_t rank, int64_t region, int64_t grid,
    int64_t threads, double timeoutS)
{
    int64_t const w = static_cast<int64_t>(slabs.size());
    TORCH_CHECK(w == 2 || w == 4 || w == 8, "ipc_comm: world size ", w, " (2, 4 or 8)");
    TORCH_CHECK(rank >= 0 && rank < w, "ipc_comm: rank ", rank);
    TORCH_CHECK(region > 0 && region % 64 == 0, "ipc_comm: region ", region, " (a positive multiple of 64)");
    TORCH_CHECK(threads >= 32 && threads <= 1024 && threads % 32 == 0, "ipc_comm: threads ", threads);
    TORCH_CHECK(timeoutS > 0.0, "ipc_comm: timeout");
    auto e = std::make_unique<Entry>();
    e->kind = kind;
    auto const timeoutNs = static_cast<uint64_t>(timeoutS * 1e9);
    if (kind == kKindF32)
    {
        TORCH_CHECK(grid >= 1 && grid <= ic::kF32MaxBlocks, "ipc_comm f32: blocks ", grid);
        for (int64_t q = 0; q < w; ++q)
            e->f32.slabs[q] = reinterpret_cast<char*>(slabs[q]);
        e->f32.rank = static_cast<int32_t>(rank);
        e->f32.world = static_cast<int32_t>(w);
        e->f32.region4 = region;
        e->f32.blocks = static_cast<int32_t>(grid);
        e->f32.threads = static_cast<int32_t>(threads);
        e->f32.timeoutNs = timeoutNs;
        e->f32.cnt = ic::counterAlloc(ic::kF32MaxBlocks);
    }
    else
    {
        TORCH_CHECK(kind == kKindBf16, "ipc_comm: kind ", kind);
        TORCH_CHECK(grid >= 1 && grid <= ic::kBf16MaxChunks, "ipc_comm bf16: chunks ", grid);
        for (int64_t q = 0; q < w; ++q)
            e->bf16.slabs[q] = reinterpret_cast<char*>(slabs[q]);
        e->bf16.rank = static_cast<int32_t>(rank);
        e->bf16.world = static_cast<int32_t>(w);
        e->bf16.region16 = region;
        e->bf16.chunks = static_cast<int32_t>(grid);
        e->bf16.threads = static_cast<int32_t>(threads);
        e->bf16.timeoutNs = timeoutNs;
        e->bf16.cnt = ic::counterAlloc(ic::kBf16MaxBlocks);
    }
    std::lock_guard<std::mutex> lock(gMutex);
    gEntries.push_back(std::move(e));
    return static_cast<int64_t>(gEntries.size()) - 1;
}

//! Free a workspace's epochs and forget it (its slabs are the caller's). Every graph that captured it must be gone.
void ipcCommDestroy(int64_t id)
{
    std::unique_ptr<Entry> e;
    {
        std::lock_guard<std::mutex> lock(gMutex);
        TORCH_CHECK(id >= 0 && id < static_cast<int64_t>(gEntries.size()) && gEntries[id] != nullptr,
            "ipc_comm: unknown workspace id ", id);
        e = std::move(gEntries[id]);
    }
    ic::counterFree(e->kind == kKindF32 ? e->f32.cnt : e->bf16.cnt);
}

//! {one-shot, two-shot} largest numel of a workspace.
std::vector<int64_t> ipcCommCapacity(int64_t id)
{
    int64_t cap[2];
    Entry const* e = lookup(id);
    if (e->kind == kKindF32)
        ic::f32Capacity(e->f32, cap);
    else
        ic::bf16Capacity(e->bf16, cap);
    return {cap[0], cap[1]};
}

//! Test hook (collective: every rank, same value, no call in flight, then a barrier).
void ipcCommSeedEpoch(int64_t id, int64_t value)
{
    Entry const* e = lookup(id);
    auto const v = static_cast<uint32_t>(static_cast<uint64_t>(value) & 0xffffffffull);
    if (e->kind == kKindF32)
        ic::f32SeedEpoch(e->f32, v);
    else
        ic::bf16SeedEpoch(e->bf16, v);
}

void ipcCommPreload(int64_t world)
{
    ic::preloadF32Kernels(static_cast<int32_t>(world));
    ic::preloadBf16Kernels(static_cast<int32_t>(world));
}

// ---- data ops (CUDA) ------------------------------------------------------------------------------------------

//! out = FP32 rank-order sum over the TP ranks of x (out may alias x). mode 0 / 1 / 2.
void ipcAllReduceF32(
    int64_t id, torch::Tensor const& x, torch::Tensor& out, int64_t mode, bool pdl, bool triggerEarly)
{
    auto const& e = entry(id, kKindF32);
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat && x.is_contiguous(), "ipc_all_reduce_f32: x");
    TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kFloat && out.is_contiguous() && out.numel() == x.numel()
            && out.device() == x.device(),
        "ipc_all_reduce_f32: out");
    c10::cuda::CUDAGuard const guard(x.device());
    ic::invokeAllReduceF32(e.f32, x.data_ptr<float>(), out.data_ptr<float>(), x.numel(), static_cast<int32_t>(mode),
        pdlOn(pdl), triggerEarly, at::cuda::getCurrentCUDAStream(x.get_device()));
}

//! out (BF16) = bf16_rn(FP32 rank-order sum of bf16(x) [+ add]). x FP32 or BF16; add BF16 or None.
void ipcSumBf16(int64_t id, torch::Tensor const& x, std::optional<torch::Tensor> const& add, torch::Tensor& out,
    int64_t mode, bool pdl, bool triggerEarly)
{
    auto const& e = entry(id, kKindBf16);
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && (x.scalar_type() == at::kFloat || x.scalar_type() == at::kBFloat16),
        "ipc_sum_bf16: x must be contiguous FP32 / BF16");
    TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == at::kBFloat16 && out.numel() == x.numel()
            && out.device() == x.device(),
        "ipc_sum_bf16: out must be contiguous BF16 of x's numel");
    TORCH_CHECK(out.data_ptr() != x.data_ptr(), "ipc_sum_bf16: out must not alias x");
    __nv_bfloat16 const* addp = nullptr;
    if (add.has_value())
    {
        TORCH_CHECK(add->is_cuda() && add->is_contiguous() && add->scalar_type() == at::kBFloat16
                && add->numel() == x.numel() && add->device() == x.device(),
            "ipc_sum_bf16: add must be contiguous BF16 of x's numel");
        addp = reinterpret_cast<__nv_bfloat16 const*>(add->data_ptr());
    }
    c10::cuda::CUDAGuard const guard(x.device());
    ic::invokeSumBf16(e.bf16, x.data_ptr(), x.scalar_type() == at::kFloat, addp,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), x.numel(), static_cast<int32_t>(mode), pdlOn(pdl),
        triggerEarly, at::cuda::getCurrentCUDAStream(x.get_device()));
}

//! out = every rank's x as bytes, in rank order (out has W times x's bytes, same dtype).
void ipcAllGatherBytes(int64_t id, torch::Tensor const& x, torch::Tensor& out, bool pdl, bool triggerEarly)
{
    auto const& e = entry(id, kKindBf16);
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && out.is_cuda() && out.is_contiguous() && out.device() == x.device(),
        "ipc_all_gather_bytes: contiguous CUDA tensors on one device");
    TORCH_CHECK(out.scalar_type() == x.scalar_type(), "ipc_all_gather_bytes: dtype");
    int64_t const nb = x.numel() * static_cast<int64_t>(x.element_size());
    TORCH_CHECK(out.numel() * static_cast<int64_t>(out.element_size()) == nb * e.bf16.world,
        "ipc_all_gather_bytes: out must hold W times x's bytes");
    c10::cuda::CUDAGuard const guard(x.device());
    ic::invokeAllGatherBytes(e.bf16, x.data_ptr(), out.data_ptr(), nb, pdlOn(pdl), triggerEarly,
        at::cuda::getCurrentCUDAStream(x.get_device()));
}

//! out (BF16 [t, d]) = bf16_rn(FP32 rank-order sum of RNE-BF16(pair_reduce(c, pos) [+ pre])). mode 0 / 1.
void ipcSumBf16Pr(int64_t id, torch::Tensor const& c, torch::Tensor const& pos, int64_t ktop,
    std::optional<torch::Tensor> const& pre, torch::Tensor& out, int64_t mode, bool pdl, bool triggerEarly)
{
    auto const& e = entry(id, kKindBf16);
    TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == at::kBFloat16 && out.dim() == 2,
        "ipc_sum_bf16_pr: out must be contiguous BF16 [T, D]");
    int64_t const t = out.size(0), d = out.size(1);
    TORCH_CHECK(c.is_cuda() && c.is_contiguous() && c.dim() == 2 && c.size(1) == d
            && (c.scalar_type() == at::kFloat || c.scalar_type() == at::kBFloat16) && c.device() == out.device(),
        "ipc_sum_bf16_pr: c must be contiguous FP32 / BF16 [P, D]");
    TORCH_CHECK(pos.is_cuda() && pos.is_contiguous() && pos.scalar_type() == at::kInt && pos.numel() == t * ktop
            && pos.device() == out.device(),
        "ipc_sum_bf16_pr: pos must be contiguous int32 [T * ktop]");
    float const* prep = nullptr;
    if (pre.has_value())
    {
        TORCH_CHECK(pre->is_cuda() && pre->is_contiguous() && pre->scalar_type() == at::kFloat && pre->dim() == 2
                && pre->size(0) == t && pre->size(1) == d && pre->device() == out.device(),
            "ipc_sum_bf16_pr: pre must be contiguous FP32 [T, D]");
        prep = pre->data_ptr<float>();
    }
    c10::cuda::CUDAGuard const guard(out.device());
    ic::invokeSumBf16Pair(e.bf16, c.data_ptr(), c.scalar_type() == at::kFloat, pos.data_ptr<int32_t>(),
        static_cast<int32_t>(ktop), prep, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), t, d,
        static_cast<int32_t>(mode), pdlOn(pdl), triggerEarly, at::cuda::getCurrentCUDAStream(out.get_device()));
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    // setup: no CUDA tensors, catch-all kernels
    m.def("ipc_comm_slab_alloc(int nbytes) -> int", &TRTLLM_MV2_NS::torch_ext::ipcCommSlabAlloc);
    m.def("ipc_comm_slab_free(int ptr, bool opened) -> ()", &TRTLLM_MV2_NS::torch_ext::ipcCommSlabFree);
    m.def("ipc_comm_slab_handle(int ptr) -> Tensor", &TRTLLM_MV2_NS::torch_ext::ipcCommSlabHandle);
    m.def("ipc_comm_slab_open(Tensor handle) -> int", &TRTLLM_MV2_NS::torch_ext::ipcCommSlabOpen);
    m.def("ipc_comm_flags_bytes(int kind) -> int", &TRTLLM_MV2_NS::torch_ext::ipcCommFlagsBytes);
    m.def("ipc_comm_create(int kind, int[] slabs, int rank, int region, int grid, int threads, float timeout_s) -> int",
        &TRTLLM_MV2_NS::torch_ext::ipcCommCreate);
    m.def("ipc_comm_destroy(int id) -> ()", &TRTLLM_MV2_NS::torch_ext::ipcCommDestroy);
    m.def("ipc_comm_capacity(int id) -> int[]", &TRTLLM_MV2_NS::torch_ext::ipcCommCapacity);
    m.def("ipc_comm_seed_epoch(int id, int value) -> ()", &TRTLLM_MV2_NS::torch_ext::ipcCommSeedEpoch);
    m.def("ipc_comm_preload(int world) -> ()", &TRTLLM_MV2_NS::torch_ext::ipcCommPreload);
    // data ops
    m.def("ipc_all_reduce_f32(int id, Tensor x, Tensor(a!) out, int mode, bool pdl=False, bool trigger_early=False) "
          "-> ()");
    m.def("ipc_sum_bf16(int id, Tensor x, Tensor? add, Tensor(a!) out, int mode, bool pdl=False, "
          "bool trigger_early=False) -> ()");
    m.def("ipc_all_gather_bytes(int id, Tensor x, Tensor(a!) out, bool pdl=False, bool trigger_early=False) -> ()");
    m.def("ipc_sum_bf16_pr(int id, Tensor c, Tensor pos, int ktop, Tensor? pre, Tensor(a!) out, int mode, "
          "bool pdl=False, bool trigger_early=False) -> ()");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("ipc_all_reduce_f32", &TRTLLM_MV2_NS::torch_ext::ipcAllReduceF32);
    m.impl("ipc_sum_bf16", &TRTLLM_MV2_NS::torch_ext::ipcSumBf16);
    m.impl("ipc_all_gather_bytes", &TRTLLM_MV2_NS::torch_ext::ipcAllGatherBytes);
    m.impl("ipc_sum_bf16_pr", &TRTLLM_MV2_NS::torch_ext::ipcSumBf16Pr);
}
