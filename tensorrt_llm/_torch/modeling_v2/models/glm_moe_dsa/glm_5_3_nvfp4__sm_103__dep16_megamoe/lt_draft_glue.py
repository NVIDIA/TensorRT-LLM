# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MTP draft loop's integer glue in one launch each, on generation-only steps.

* Step 0's gather ids (``Eagle3OneModelWorker._step0_gather_ids``): ``cumsum(seq_lens) - 1`` for the contexts, and
  ``batch_index * (K + 1) + num_accepted - 1 + num_ctx_tokens`` for the generations, concatenated: a scan, five
  elementwise launches and a cat (~10 us on DEP32 c2). With no context rows it is one launch.
* The next step's new tokens (``SpecWorkerBase._prepare_next_new_tokens``): each request's last accepted token
  ``accepted[batch_index, num_accepted - 1]`` followed by its draft tokens: an index computation, an advanced-indexing
  gather and a cat (~6 us). One launch.

Integer copies and integer arithmetic: the same values and dtypes as the built-in expressions. Any other call (context
rows, other dtypes or layouts) runs the built-in code.
"""

import types

import torch
import triton
import triton.language as tl


@triton.jit
def _gen_gather_ids_kernel(
    batch_idx_ptr,
    num_acc_ptr,
    out_ptr,
    n,
    num_ctx_tokens,
    STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.arange(0, BLOCK)
    ok = i < n
    b = tl.load(batch_idx_ptr + i, mask=ok, other=0).to(tl.int64)
    a = tl.load(num_acc_ptr + i, mask=ok, other=0).to(tl.int64)
    tl.store(out_ptr + i, b * STRIDE + a - 1 + num_ctx_tokens, mask=ok)


@triton.jit
def _next_new_tokens_kernel(
    acc_ptr,
    acc_stride,
    draft_ptr,
    draft_stride,
    batch_idx_ptr,
    num_acc_ptr,
    out_ptr,
    n,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    i = tl.program_id(0)
    b = tl.load(batch_idx_ptr + i).to(tl.int64)
    a = tl.load(num_acc_ptr + i).to(tl.int64)
    last = tl.load(acc_ptr + b * acc_stride + a - 1)
    tl.store(out_ptr + i * (K + 1), last)
    k = tl.arange(0, BLOCK_K)
    ok = k < K
    d = tl.load(draft_ptr + i * draft_stride + k, mask=ok)
    tl.store(out_ptr + i * (K + 1) + 1 + k, d, mask=ok)


def _step0_gather_ids(
    self,
    seq_lens,
    num_accepted_tokens,
    spec_metadata,
    num_contexts,
    num_gens,
    runtime_draft_len,
    num_ctx_tokens,
):
    batch_indices = spec_metadata.batch_indices_cuda
    if (
        num_contexts == 0
        and 0 < num_gens <= 4096
        and batch_indices.is_cuda
        and batch_indices.dtype in (torch.int32, torch.int64)
        and num_accepted_tokens.dtype in (torch.int32, torch.int64)
        and num_accepted_tokens.dim() == 1
        and num_accepted_tokens.is_contiguous()
        and num_accepted_tokens.numel() >= num_gens
    ):
        out = torch.empty(num_gens, dtype=torch.int64, device=batch_indices.device)
        _gen_gather_ids_kernel[(1,)](
            batch_indices,
            num_accepted_tokens,
            out,
            num_gens,
            num_ctx_tokens,
            STRIDE=runtime_draft_len + 1,
            BLOCK=max(16, triton.next_power_of_2(num_gens)),
            num_warps=1,
        )
        return out
    return self._lt_builtin_step0_gather_ids(
        seq_lens,
        num_accepted_tokens,
        spec_metadata,
        num_contexts,
        num_gens,
        runtime_draft_len,
        num_ctx_tokens,
    )


def _prepare_next_new_tokens(
    self, accepted_tokens, next_draft_tokens, batch_indices_cuda, batch_size, num_accepted_tokens
):
    if (
        0 < batch_size <= 65535
        and accepted_tokens.dim() == 2
        and next_draft_tokens.dim() == 2
        and next_draft_tokens.shape[0] == batch_size
        and accepted_tokens.dtype == next_draft_tokens.dtype
        and accepted_tokens.stride(1) == 1
        and next_draft_tokens.stride(1) == 1
        and num_accepted_tokens.dim() == 1
        and num_accepted_tokens.is_contiguous()
        and num_accepted_tokens.shape[0] == batch_size
        and batch_indices_cuda.is_contiguous()
    ):
        k = next_draft_tokens.shape[1]
        out = torch.empty(
            (batch_size, k + 1), dtype=accepted_tokens.dtype, device=accepted_tokens.device
        )
        _next_new_tokens_kernel[(batch_size,)](
            accepted_tokens,
            accepted_tokens.stride(0),
            next_draft_tokens,
            next_draft_tokens.stride(0),
            batch_indices_cuda,
            num_accepted_tokens,
            out,
            batch_size,
            K=k,
            BLOCK_K=max(16, triton.next_power_of_2(k)),
            num_warps=1,
        )
        return out
    return self._lt_builtin_next_new_tokens(
        accepted_tokens, next_draft_tokens, batch_indices_cuda, batch_size, num_accepted_tokens
    )


def enable_draft_glue(model) -> bool:
    """Install the one-launch step-0 gather ids and next new tokens on ``model``'s MTP Eagle spec worker."""
    worker = getattr(model, "spec_worker", None)
    if (
        worker is None
        or not hasattr(worker, "_step0_gather_ids")
        or not hasattr(worker, "_prepare_next_new_tokens")
    ):
        return False
    worker._lt_builtin_step0_gather_ids = worker._step0_gather_ids
    worker._lt_builtin_next_new_tokens = worker._prepare_next_new_tokens
    worker._step0_gather_ids = types.MethodType(_step0_gather_ids, worker)
    worker._prepare_next_new_tokens = types.MethodType(_prepare_next_new_tokens, worker)
    return True
