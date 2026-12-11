# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-kernel top-16 select for the MSA-v1 Q8KV4 decode indexer.

Between the Q8KV4 index score and the sparse decode attention, MSA's own path runs its forced-tail top-k
(`m3_topk_kernel`), an ascending sort and a head-major to token-major copy. This module does the three in one
kernel: it runs MSA's selection device code (`m3::block_rank_row` / `m3::warp_rank_row`, compiled from the
MSA-v1 headers, so the selected set, ties included, is the same bits), sorts the 16 ids ascending with -1 last in
registers and writes them token-major `[rows, heads, 16]` into a persistent table (`new_table`) a consumer may
bind to by address.

The kernel launches as a programmatic dependent of the score kernel: it reads its row lengths (written by the step's
plan refresh, a kernel before the score) before the grid-dependency wait and the scores after it. With
`trigger_dependents` it also releases its own dependent right after that wait.

The selection is MSA's (`msa_v1/indexer/_common/topk_select/csrc/kernel/m3`); only the output stage is new. The
extension is JIT-built with torch's cpp_extension outside capture, the first time a Q8KV4 plan is made.
"""

from __future__ import annotations

import functools
import hashlib
import os
from pathlib import Path
from typing import Optional

import torch

from tensorrt_llm.logger import logger

TOPK = 16
_logged: set = set()


def _log_once(key: str, message: str) -> None:
    if key not in _logged:
        _logged.add(key)
        logger.info(f"[M31 msa fused select] {message}")


_CPP = r"""
#include <torch/extension.h>
void m31_msa_select_tm_pdl(torch::Tensor scores, torch::Tensor row_n, torch::Tensor out,
                            int64_t rows_per_head, int64_t heads);
void m31_msa_select_tm_pdl_trigger(torch::Tensor scores, torch::Tensor row_n, torch::Tensor out,
                                    int64_t rows_per_head, int64_t heads);
"""

_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include "m3_topk.cuh"

namespace m31_msa {

// Lanes 0..15 hold one row's 16 ids (-1 padded). Write them ascending, -1 last: the order of
// TRT-LLM's _sort_topk_rows_kernel (key = id < 0 ? INT_MAX : id, ascending). All 32 lanes call.
__device__ __forceinline__ void store_sorted16(int v, int lane, int* __restrict__ dst) {
  const unsigned key = (lane < m3::kTopK) ? (v < 0 ? 0xFFFFFFFFu : static_cast<unsigned>(v)) : 0xFFFFFFFFu;
  int rank = 0;
#pragma unroll
  for (int j = 0; j < m3::kTopK; ++j) {
    const unsigned kj = __shfl_sync(0xFFFFFFFFu, key, j);
    rank += (kj < key) || (kj == key && j < lane);
  }
  if (lane < m3::kTopK) dst[rank] = v;
}

// Grid and thread->row mapping are m3_topk_kernel's compact grid (indexer_topk.cu): the warp family
// (n_max - 1 <= 256) packs kRowsPerBlock rows per CTA, one warp per row; the block family runs one
// row per 256-thread CTA. Row r of the head-major score/length arrays is (head r / R, row r % R);
// its sorted ids go to out[(r % R) * heads + r / R].
// kPdl: launched as a programmatic dependent of the score kernel; the grid-dependency
// wait sits after the row length read and before any score read or table write.
// kTrigger (with kPdl): the CTA releases its dependent right after that wait, so
// the attention kernel launches and runs its prologue while the selection runs; only for a dependent that waits on the
// grid dependency before it reads the table.
__device__ __forceinline__ void grid_dependency_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void launch_dependents() { asm volatile("griddepcontrol.launch_dependents;" :::); }

template <bool kPdl, bool kTrigger = false>
__global__ __launch_bounds__(m3::kThreads) void select_tm_kernel(
    const float* __restrict__ scores, const int* __restrict__ row_n, int* __restrict__ out,
    int n_max, int row_stride, int rows_total, int rows_per_head, int heads) {
  __shared__ m3::SelectSmem s;
  __shared__ int sel[m3::kRowsPerBlock][m3::kTopK];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  if (n_max - 1 <= m3::kThreads) {
    const int warp = tid >> 5;
    const int row = static_cast<int>(blockIdx.x) * m3::kRowsPerBlock + warp;
    if (warp >= m3::kRowsPerBlock || row >= rows_total) return;  // warp family: no block barrier
    int* dst = out + (static_cast<size_t>(row % rows_per_head) * heads + row / rows_per_head) * m3::kTopK;
    // kTrigger: launched while the score kernel may still run, so the row length is read after the wait too.
    int n = kTrigger ? 0 : __ldg(row_n + row);
    if constexpr (kPdl) grid_dependency_wait();
    if constexpr (kTrigger) n = __ldcg(row_n + row);
    if constexpr (kPdl && kTrigger) launch_dependents();
    if (n <= m3::kTopK) {  // m3::row_nvm's short row: ids 0..n-1, then -1 (already ascending)
      if (lane < m3::kTopK) dst[lane] = (lane < n) ? lane : -1;
      return;
    }
    const int nvm = n - 1;
    const float* p = scores + static_cast<size_t>(row) * static_cast<size_t>(row_stride);
    float pre[m3::kWarpKeys];
#pragma unroll
    for (int i = 0; i < m3::kWarpKeys; ++i) {
      const int idx = i * 32 + lane;
      pre[i] = (idx < nvm) ? __ldcg(p + idx) : 0.0f;
    }
    m3::warp_rank_row(nvm, pre, sel[warp]);
    __syncwarp();
    store_sorted16(lane < m3::kTopK ? sel[warp][lane] : 0, lane, dst);
  } else {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows_total) return;  // CTA-uniform
    int* dst = out + (static_cast<size_t>(row % rows_per_head) * heads + row / rows_per_head) * m3::kTopK;
    // kTrigger: launched while the score kernel may still run, so the row length is read after the wait too.
    int n = kTrigger ? 0 : __ldg(row_n + row);
    if constexpr (kPdl) grid_dependency_wait();
    if constexpr (kTrigger) n = __ldcg(row_n + row);
    if constexpr (kPdl && kTrigger) launch_dependents();
    if (n <= m3::kTopK) {  // CTA-uniform
      if (tid < m3::kTopK) dst[tid] = (tid < n) ? tid : -1;
      return;
    }
    const int nvm = n - 1;
    const float* p = scores + static_cast<size_t>(row) * static_cast<size_t>(row_stride);
    float pre[m3::kPrefetchKeys];
#pragma unroll
    for (int i = 0; i < m3::kPrefetchKeys; ++i) {
      const int id = tid + i * m3::kThreads;
      pre[i] = (id < nvm) ? __ldcg(p + id) : 0.0f;
    }
    m3::block_rank_row<0>(nvm, p, pre, s, sel[0]);  // warp 0 writes sel[0][0..15]
    if (tid < 32) {
      __syncwarp();
      store_sorted16(lane < m3::kTopK ? sel[0][lane] : 0, lane, dst);
    }
  }
}

}  // namespace m31_msa

namespace m31_msa {

void launch_select(torch::Tensor scores, torch::Tensor row_n, torch::Tensor out, int64_t rows_per_head,
                   int64_t heads, bool trigger) {
  TORCH_CHECK(scores.is_cuda() && scores.scalar_type() == at::kFloat && scores.dim() == 2 &&
              scores.stride(1) == 1 && scores.stride(0) >= scores.size(1), "scores");
  TORCH_CHECK(scores.size(1) > 0 && scores.size(1) <= m3::kMaximumColumns, "max_cols");
  TORCH_CHECK(row_n.is_cuda() && row_n.is_contiguous() && row_n.scalar_type() == at::kInt &&
              row_n.numel() == scores.size(0), "row_n");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == at::kInt &&
              out.numel() == scores.size(0) * m3::kTopK, "out");
  TORCH_CHECK(rows_per_head * heads == scores.size(0), "rows");
  const int rows_total = static_cast<int>(scores.size(0));
  const int n_max = static_cast<int>(scores.size(1));
  const int rows_per_block = ((n_max - 1) <= m3::kThreads) ? m3::kRowsPerBlock : 1;
  const int blocks = rows_total / rows_per_block + (rows_total % rows_per_block != 0);
  const int threads = rows_per_block > 1 ? rows_per_block * 32 : m3::kThreads;
  c10::cuda::CUDAGuard guard(scores.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const float* s = scores.data_ptr<float>();
  const int* n = row_n.data_ptr<int32_t>();
  int* o = out.data_ptr<int32_t>();
  const int stride = static_cast<int>(scores.stride(0));
  const int rph = static_cast<int>(rows_per_head);
  const int h = static_cast<int>(heads);
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(blocks);
  config.blockDim = dim3(threads);
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  config.attrs = &attribute;
  config.numAttrs = 1;
  if (trigger) {
    C10_CUDA_CHECK(cudaLaunchKernelEx(&config, select_tm_kernel<true, true>, s, n, o, n_max, stride, rows_total, rph,
                                      h));
    return;
  }
  C10_CUDA_CHECK(cudaLaunchKernelEx(&config, select_tm_kernel<true>, s, n, o, n_max, stride, rows_total, rph, h));
}

}  // namespace m31_msa

void m31_msa_select_tm_pdl(torch::Tensor scores, torch::Tensor row_n, torch::Tensor out,
                            int64_t rows_per_head, int64_t heads) {
  m31_msa::launch_select(scores, row_n, out, rows_per_head, heads, false);
}

void m31_msa_select_tm_pdl_trigger(torch::Tensor scores, torch::Tensor row_n, torch::Tensor out,
                                    int64_t rows_per_head, int64_t heads) {
  m31_msa::launch_select(scores, row_n, out, rows_per_head, heads, true);
}
"""  # noqa: E501


def _m3_include_dir() -> Path:
    """MSA-v1's m3 top-k headers."""
    from .msa_v1_indexer import msa_v1_module

    topk_select = msa_v1_module("indexer._common.topk_select")
    path = Path(topk_select.__file__).resolve().parent / "csrc" / "kernel" / "m3"
    if not (path / "m3_topk.cuh").is_file():
        raise ImportError(f"MSA-v1's m3 top-k headers are missing from {path}")
    return path


@functools.lru_cache(maxsize=1)
def _extension():
    """Build (once per process, outside capture) and return the select extension."""
    include = _m3_include_dir()
    from torch.utils import cpp_extension

    previous = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = "10.0a;10.3a"
    try:
        # The name carries a digest of the sources and the headers, so a changed MSA-v1 drop never loads a stale
        # module.
        digest = hashlib.sha256((_CPP + _CUDA).encode())
        for name in ("m3_topk.cuh", "topk_select.cuh"):
            digest.update((include / name).read_bytes())
        return cpp_extension.load_inline(
            name=f"m31_msa_select_{digest.hexdigest()[:12]}",
            cpp_sources=_CPP,
            cuda_sources=_CUDA,
            functions=["m31_msa_select_tm_pdl", "m31_msa_select_tm_pdl_trigger"],
            extra_include_paths=[str(include)],
            extra_cflags=["-O3", "-std=c++20"],
            extra_cuda_cflags=["-O3", "-std=c++20", "--expt-relaxed-constexpr"],
            verbose=False,
        )
    finally:
        if previous is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = previous


def select_waits_on_grid() -> bool:
    """Whether select_token_major waits on the grid dependency before it reads the scores, so the score kernel may
    release it early (always: it launches as a programmatic dependent)."""
    return True


# Whether a model bound its sparse decode attention to the select's token-major tables (enable).
_BOUND = {"decode": False}


def enabled() -> bool:
    """Whether the select extension is usable (builds it on first call)."""
    return _extension() is not None


def enable() -> bool:
    """Bind the sparse decode attention's top-k input to the select's token-major tables in this process (no
    head-major copy between the select and the decode; see `msa_v1_decode`). Builds the extension; returns whether
    it is usable."""
    usable = enabled()
    _BOUND["decode"] = bool(usable)
    return usable


def decode_bound() -> bool:
    """Whether enable() bound the sparse decode attention to the select's tables."""
    return _BOUND["decode"]


def select_token_major(
    scores: torch.Tensor,
    num_valid_pages: torch.Tensor,
    out: torch.Tensor,
    *,
    rows: int,
    heads: int,
    trigger_dependents: bool = False,
) -> torch.Tensor:
    """Forced-tail top-16 per (head, row), sorted ascending (-1 last), written token-major.

    Args:
        scores: [heads, rows, max_pages] FP32 Q8KV4 proxy scores (row stride = max_pages).
        num_valid_pages: [heads, rows] int32, the shared plan's per-row valid pages (local included).
        out: [rows, heads, 16] int32, contiguous.
        trigger_dependents: Release the dependent right after the grid-dependency wait (the caller's next kernel
            must wait on the grid dependency before it reads `out`).
    """
    ext = _extension()
    select = ext.m31_msa_select_tm_pdl_trigger if trigger_dependents else ext.m31_msa_select_tm_pdl
    select(scores.view(-1, scores.shape[-1]), num_valid_pages.view(-1), out, int(rows), int(heads))
    return out


# The token-major tables made for Q8KV4 plans. They live as long as their plan (the metadata's plan cache), so a
# consumer may bind to one of them by address.
_TABLES: dict = {}


def new_table(rows: int, heads: int, device: torch.device) -> torch.Tensor:
    """A persistent [rows, heads, 16] int32 table (-1 filled) registered for in-place binding."""
    table = torch.full((rows, heads, TOPK), -1, dtype=torch.int32, device=device)
    _TABLES[table.data_ptr()] = table
    return table


def registered_table(topk_token_major: torch.Tensor) -> Optional[torch.Tensor]:
    """The registered table this tensor is exactly (same address, shape, contiguous), else None."""
    table = _TABLES.get(topk_token_major.data_ptr())
    if (
        table is None
        or not topk_token_major.is_contiguous()
        or topk_token_major.dtype != torch.int32
        or tuple(topk_token_major.shape) != tuple(table.shape)
    ):
        return None
    return table


def log_engaged(rows: int, heads: int, max_pages: int) -> None:
    _log_once(
        "engaged",
        "one-kernel top-k + sort + token-major select engaged as a programmatic dependent of the Q8KV4 score "
        f"kernel (first plan {rows} rows x {heads} index heads, {max_pages} pages).",
    )


__all__ = [
    "TOPK",
    "decode_bound",
    "enable",
    "enabled",
    "log_engaged",
    "new_table",
    "registered_table",
    "select_token_major",
    "select_waits_on_grid",
]
