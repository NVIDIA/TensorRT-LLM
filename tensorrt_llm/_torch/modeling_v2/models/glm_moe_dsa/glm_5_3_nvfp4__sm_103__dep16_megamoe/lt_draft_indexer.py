# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""No DSA indexer work in the MTP draft passes that reuse the shared top-k.

With ``mtp_index_share``, draft passes 1..N-1 of a generation-only step take the previous pass's top-k
(``sparse_attn_indexer``'s ``reuse_topk`` branch copies ``shared_topk_indices``). Even so, the draft layer's indexer
still computes its full projection in every such pass:
* the K and head-weight GEMM;
* ``wq_b``;
* the key norm;
* RoPE, the FP8 quantization and the K-cache write in ``indexer_qk_quant``.

That is about 13 us per pass on the critical path (DEP32 c4 nsys, b4), and none of its outputs is read:

* the reuse branch only slices Q, the head weights and the key; it computes nothing from them;
* the K those passes write lands at the draft tokens' positions L .. L+N-2. The next step's pass 0 covers L-1 .. L+N-1:
  it runs the full indexer on the verify window and writes K there (``indexer_qk_quant`` in the projection) before
  its top-k reads the cache. A draft position therefore always gets its key again before any read. A request that
  ends leaves those positions past its last verified token, where the stock path leaves rejected drafts' keys too.

So on those passes the projection runs without the indexer and hands the attention empty placeholders, marked as
already written: no indexer work. Every other call is built-in, including pass 0, steps with contexts, no index
sharing and ragged schedules. The tokens are unchanged.

Check mode (``enable_draft_indexer_skip(check=True)``): the skipped passes instead run the built-in indexer and then
set the scale of every key they wrote to NaN. Every draft-layer pass 0 then counts NaN scales in the draft indexer
cache below each request's KV length, i.e. what its top-k reads, after its own window write. Every counter is kept
per phase: warmup (the engine's ``warmup_scope``: dummy requests whose KV was never prefilled) and serving (after
the outermost scope ends). Pass: 0 NaN read while serving, with serving keys poisoned > 0 and positions scanned > 0.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from tensorrt_llm.logger import logger

_CHECK_MAX_TOKENS = 131072  # check mode scans at most this many positions per request
_COUNTS = None  # check mode: device int64 [poisoned, NaN read, scanned] x [warmup, serving]: index 2 * what + phase
_PHASE = None  # check mode: device int64 [1]: 0 in the engine's warmup scope, 1 after it
_calls = [0]


def _reuses_shared_topk(indexer, md) -> bool:
    """Whether ``sparse_attn_indexer`` takes its ``reuse_topk`` branch for this call on every row (a generation-only
    draft pass after the first, with the shared top-k present)."""
    return bool(
        getattr(indexer, "mtp_index_share", False)
        and getattr(md, "in_mtp_draft_loop", False)
        and getattr(md, "indexer_skip_topk", False)
        and getattr(md, "shared_topk_indices", None) is not None
        and md.num_contexts == 0
        and md.num_generations > 0
        and not getattr(md, "skip_indexer_for_gen_reqs", False)
    )


def _placeholders(indexer, rows: int, device) -> list:
    """[q_fp8, k_fp8, k_scale, weights, q_scale] of the built-in shapes; the reuse branch only slices them."""
    fp8 = torch.float8_e4m3fn
    return [
        torch.empty((rows, indexer.n_heads, indexer.head_dim), dtype=fp8, device=device),
        torch.empty((rows, indexer.head_dim), dtype=fp8, device=device),
        torch.empty((rows, 1), dtype=torch.float32, device=device),
        torch.empty((rows, indexer.n_heads), dtype=torch.float32, device=device),
        torch.empty((rows, indexer.n_heads, 1), dtype=torch.float32, device=device),
    ]


@triton.jit
def _poison_scales_kernel(cache_ptr, slots_ptr, n, counts_ptr, phase_ptr, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    s = tl.load(slots_ptr + i, mask=i < n, other=-1)
    ok = (i < n) & (s >= 0)
    zero = tl.full([BLOCK], 0, tl.uint8)
    # float32 NaN 0x7FC00000, little-endian
    tl.store(cache_ptr + s, zero, mask=ok)
    tl.store(cache_ptr + s + 1, zero, mask=ok)
    tl.store(cache_ptr + s + 2, tl.full([BLOCK], 0xC0, tl.uint8), mask=ok)
    tl.store(cache_ptr + s + 3, tl.full([BLOCK], 0x7F, tl.uint8), mask=ok)
    tl.atomic_add(counts_ptr + tl.load(phase_ptr), tl.sum(ok.to(tl.int64), axis=0))


def _poison(indexer, md, rows: int) -> None:
    if md.kv_cache_manager is None or md.slot_mapping_scale is None:
        return
    k_cache = md.kv_cache_manager.get_indexer_k_cache_buffers(indexer.layer_idx)
    n = min(rows, md.num_tokens)
    block = max(16, triton.next_power_of_2(max(n, 1)))
    _poison_scales_kernel[(1,)](k_cache, md.slot_mapping_scale, n, _COUNTS, _PHASE, BLOCK=block)


def _count_nan_reads(indexer, md) -> None:
    """Pass 0 of the draft layer, after its window write: NaN scales below each request's KV length. A page holds its
    tokens' FP8 keys first and their FP32 scales after them (``scale_base_offset``)."""
    k_cache = md.kv_cache_manager.get_indexer_k_cache_buffers(
        indexer.layer_idx
    )  # (pages, page, 1, head_dim + 4) u8
    page, head_dim = k_cache.shape[1], k_cache.shape[-1] - 4
    seqs = slice(md.num_contexts, md.num_contexts + md.num_generations)
    offs = md.indexer_k_cache_block_offsets[seqs]
    nblk = min(offs.shape[1], -(-_CHECK_MAX_TOKENS // page))
    lens = md.kv_lens_cuda_runtime[seqs].to(torch.int64)
    flat = k_cache.view(k_cache.shape[0], -1)
    scales = (
        flat[offs[:, :nblk].clamp(min=0).long()][..., page * head_dim :]
        .contiguous()
        .view(torch.float32)
    )
    scales = scales.reshape(offs.shape[0], nblk * page)
    live = torch.arange(nblk * page, device=lens.device)[None, :] < lens[:, None]
    _COUNTS[2:4].index_add_(0, _PHASE, (torch.isnan(scales) & live).sum().view(1))
    _COUNTS[4:6].index_add_(0, _PHASE, live.sum().view(1))


def _note(text: str) -> None:
    """Check mode: the engine's log level can drop warnings, so each note also goes to $OUT/lt-mark-*.txt (``OUT``
    set)."""
    line = f"LAB LT_DIX_CHECK {text}"
    logger.warning(line)
    out = os.environ.get("OUT")
    if out:
        with open(os.path.join(out, f"lt-mark-{os.getpid()}.txt"), "a") as f:
            f.write(line + "\n")


def enable_draft_indexer_skip(model, check: bool = False) -> bool:
    """Install on this target's fused DSA projection (``dsa_decode``); returns whether it is on."""
    global _COUNTS, _PHASE
    from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import Indexer
    from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import (
        DSAtrtllmAttentionMetadata,
    )

    from . import dsa_decode

    builtin = dsa_decode._forward_dsa_proj_fused
    if getattr(builtin, "_lt_draft_indexer", False):
        return True

    def _forward_dsa_proj_fused(mla, position_ids, hidden_states, attn_metadata):
        indexer = mla.mqa.indexer
        if indexer is None or not _reuses_shared_topk(indexer, attn_metadata):
            return builtin(mla, position_ids, hidden_states, attn_metadata)
        if check:
            out, written = builtin(mla, position_ids, hidden_states, attn_metadata)
            if written:
                _poison(indexer, attn_metadata, out[0].shape[0])
            return out, written
        mqa = mla.mqa
        mqa.indexer = None
        try:
            out, _ = builtin(mla, position_ids, hidden_states, attn_metadata)
        finally:
            mqa.indexer = indexer
        _calls[0] += 1
        if _calls[0] == 1:
            logger.info(
                f"modeling_v2 GLM-5.3 SM103 DEP: draft pass reusing the shared top-k at layer {indexer.layer_idx}, "
                f"{out[0].shape[0]} rows: no indexer projection or K-cache write"
            )
        return [*out, *_placeholders(indexer, out[0].shape[0], out[0].device)], True

    _forward_dsa_proj_fused._lt_draft_indexer = True
    dsa_decode._forward_dsa_proj_fused = _forward_dsa_proj_fused
    if not check:
        return True

    _COUNTS = torch.zeros(6, dtype=torch.int64, device="cuda")
    _PHASE = torch.zeros(1, dtype=torch.int64, device="cuda")
    from tensorrt_llm._torch.pyexecutor.model_engine import ModelEngine

    effects = ModelEngine._set_warmup_effects

    def _set_warmup_effects(self, in_warmup: bool) -> None:
        effects(self, in_warmup)
        _PHASE.fill_(0 if in_warmup else 1)
        _note(f"phase -> {'warmup' if in_warmup else 'serving'}")

    ModelEngine._set_warmup_effects = _set_warmup_effects
    first_draft_layer = model.config.num_hidden_layers

    def _checked(fill):
        def _fill_decode_topk_checked(metadata, *args, **kwargs):
            done = fill(metadata, *args, **kwargs)
            if getattr(metadata, "in_mtp_draft_loop", False) and not getattr(
                metadata, "indexer_skip_topk", False
            ):
                _count_nan_reads(fill.__self__, metadata)
            return done

        return _fill_decode_topk_checked

    wrapped = 0
    for module in model.modules():
        if isinstance(module, Indexer) and module.layer_idx >= first_draft_layer:
            module._fill_decode_topk = _checked(module._fill_decode_topk)
            wrapped += 1
    prepare = DSAtrtllmAttentionMetadata.prepare
    steps = [0]

    def prepare_reporting(self, *args, **kwargs):
        steps[0] += 1
        if steps[0] % (10 if steps[0] <= 300 else 200) == 0:
            pw, ps, nw, ns, sw, ss = _COUNTS.tolist()
            ok = ns == 0 and ps > 0 and ss > 0
            _note(
                f"after {steps[0]} prepares (phase {int(_PHASE.item())}): warmup {pw} poisoned / {nw} NaN read / "
                f"{sw} scanned; serving {ps} poisoned / {ns} NaN read / {ss} scanned ({'PASS' if ok else 'FAIL'})"
            )
        return prepare(self, *args, **kwargs)

    DSAtrtllmAttentionMetadata.prepare = prepare_reporting
    logger.warning(
        "LAB modeling_v2 GLM-5.3 SM103 DEP: draft indexer skip in CHECK mode (poison + count), "
        f"{wrapped} draft indexers"
    )
    return True


__all__ = ["enable_draft_indexer_skip"]
