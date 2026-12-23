# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The drafter's windowed block decode and its later-key merge, with the decode's log-sum-exp folded into the merge
(`DFlashWorker.enable_decode_merge`).

On a non-causal sliding-window drafter layer the trtllm-gen causal decode with `return_lse` runs the attention and
then `ComputeLSEFromMDKernel`, which turns the attention's softmax stats into the base-2 log-sum-exp that the
later-key merge reads. Here:

* `minimax_m31_dep_draft_decode_stats` (csrc/specDraftDecodeStats*) runs the same decode through FlashInfer's own
  trtllm-gen runner, kernel meta info and cubins, with every runner parameter and the workspace layout FlashInfer's
  launcher sets for an LSE request, except that no LSE pointer is set: the attention (and its reduction kernel, where
  it has one) runs as with `return_lse` and leaves the softmax stats at the head of the workspace, and the LSE
  kernel does not run;
* `later_key_merge.launch` with `from_stats` computes the log-sum-exp from those stats with the LSE kernel's
  instructions, then merges as with the stored log-sum-exp.

The merge reads the block K / V the hook is given, the drafter's bf16 activations, also when the draft pool is FP8
E4M3: the values before the pool's conversion. `decode_merge` declines (returns False, nothing written) by shapes,
dtypes and layouts only: those `later_key_merge.takes` accepts, bf16 block K / V, and a [pages, 2, Hkv, page, 128]
HND layer cache of bf16 or FP8 E4M3 with contiguous int32 block tables and lengths.
"""

from __future__ import annotations

import functools
from typing import Tuple

import torch

from tensorrt_llm.logger import logger

from . import later_key_merge

#: FlashInfer's BF16-query / FP8-KV transform mode its decode picks for an FP8 E4M3 cache ("separate_kv").
_BF16Q_FP8KV_SEPARATE_KV = 2
_CACHE_DTYPES = (torch.bfloat16, torch.float8_e4m3fn)


class _Ops:
    """The ModelCore's decode op, fixed at load."""

    decode_stats = None


def bind(ops) -> None:
    """Take the decode op from `ops` (a torch ops namespace)."""
    _Ops.decode_stats = ops.minimax_m31_dep_draft_decode_stats


def takes(
    query, block_key, block_value, layer_cache, block_tables, seq_lens, window_size, out
) -> bool:
    """Whether `decode_merge` takes these operands (shapes, dtypes and layouts only)."""
    if layer_cache.dim() != 5 or not later_key_merge.takes(out, query, block_key, block_value):
        return False
    B, _, _, head_dim = query.shape
    num_kv_heads = block_key.shape[2]
    return (
        window_size[0] >= 0
        and layer_cache.dtype in _CACHE_DTYPES
        and layer_cache.shape[1] == 2
        and layer_cache.shape[2] == num_kv_heads
        and layer_cache.shape[4] == head_dim
        and layer_cache.stride(4) == 1
        and layer_cache.stride(3) == head_dim
        and block_tables.dtype == torch.int32
        and block_tables.dim() == 2
        and block_tables.shape[0] == B
        and block_tables.is_contiguous()
        and seq_lens.dtype == torch.int32
        and tuple(seq_lens.shape) == (B,)
        and seq_lens.is_contiguous()
    )


def decode_merge(
    query: torch.Tensor,
    block_key: torch.Tensor,
    block_value: torch.Tensor,
    layer_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    window_size: Tuple[int, int],
    out: torch.Tensor,
    *,
    draft_model,
    pdl_max_requests: int,
) -> bool:
    """The trtllm-gen windowed block decode of `query` [B, blk, Hq, D] over `layer_cache` (the block's K / V
    already appended) and the later-key merge of `block_key` / `block_value` [B, blk, Hkv, D] into `out`
    [B * blk, Hq, D]: the decode with `return_lse` followed by `later_key_merge.launch` on that log-sum-exp, bit for
    bit, in two launches. False (nothing written) for operands outside `takes`.

    The drafter's trtllm-gen workspace, multi-CTA KV counters and SM count are read from `draft_model` at each call,
    as the stock decode reads them. Both launches take programmatic dependent launch for a block of at most
    `pdl_max_requests` requests."""
    if not takes(
        query, block_key, block_value, layer_cache, block_tables, seq_lens, window_size, out
    ):
        return False
    B, blk, num_heads, head_dim = query.shape
    logger.info_once(
        f"[M3.1 DEP] drafter decode + later-key merge: two launches per windowed layer at block {blk}",
        key=("m31_dep_decode_merge_block", blk),
    )
    workspace = draft_model._dflash_trtllm_gen_workspace
    pdl = 0 < B <= pdl_max_requests
    _Ops.decode_stats(
        out,
        query.view(B * blk, num_heads, head_dim),
        layer_cache[:, 0],
        layer_cache[:, 1],
        workspace,
        draft_model._dflash_trtllm_gen_counters,
        block_tables,
        seq_lens,
        blk,
        max_seq_len,
        head_dim**-0.5,
        window_size[0],
        draft_model._dflash_trtllm_gen_sm_count,
        pdl,
        _BF16Q_FP8KV_SEPARATE_KV if layer_cache.dtype == torch.float8_e4m3fn else 0,
    )
    later_key_merge.launch(
        out,
        workspace[: 8 * B * blk * num_heads].view(torch.float32),
        query,
        block_key,
        block_value,
        head_dim**-0.5,
        window_size[1],
        pdl=pdl,
        from_stats=True,
    )
    return True


def install(worker, draft_model, pdl_max_requests: int) -> bool:
    """Bind this ModelCore's decode op and install `decode_merge` for `draft_model` on `worker`; once, at load."""
    from .. import native_ops

    bind(native_ops)
    return worker.enable_decode_merge(
        draft_model,
        functools.partial(decode_merge, draft_model=draft_model, pdl_max_requests=pdl_max_requests),
    )
