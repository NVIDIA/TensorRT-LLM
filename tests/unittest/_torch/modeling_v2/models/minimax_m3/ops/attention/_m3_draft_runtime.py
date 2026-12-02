# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real MiniMax-M3 drafter-attention runtime state at one rank's geometry, and the check of one m3_draft_attention
call on it, for the family-level ``test_modeling_v2_m3_draft_attention_sm103.py`` / ``_sm107.py``.

The drafter parts of the ModelCore test helpers ``_m3_attn_runtime_tp{2,4,8}`` (identical but for the head counts),
with the heads passed in: one hybrid NVFP4 KV cache manager (``MiniMaxM3KVCacheManagerV2``) laid out as the target's
(a dense layer, a sparse MSA layer and the one-model Eagle3 drafter's shared layer, read through the manager's FP8
draft view as the runtime's draft swap reads it), drafter ``TrtllmAttentionMetadata`` filled by its own
``prepare()``, and the drafter's ``TrtllmAttention`` built as ``M3Eagle3Draft`` builds it (fused NeoX RoPE at the
drafter checkpoint's theta, FP8 KV). The mapping is a single rank holding exactly those heads.

``_m3_attn_runtime`` builds the MSA half of the same runtime on these pieces (``make_manager(tp, draft=False)`` is the
target's manager without the drafter layer).
"""

from __future__ import annotations

from typing import Sequence

import pytest
import torch

from tensorrt_llm._torch.attention.backends.interface import (
    AttentionRuntimeFeatures,
    PositionalEmbeddingParams,
    RopeParams,
)
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3 import MiniMaxM3KVCacheManagerV2
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels.msa_scatter import (
    fused_write_layer_caches,
)
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention, TrtllmAttentionMetadata
from tensorrt_llm._torch.attention.backends.utils import create_attention
from tensorrt_llm._torch.metadata import KVCacheParams
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.functional import PositionEmbeddingType
from tensorrt_llm.llmapi.llm_args import (
    Eagle3DecodingConfig,
    KvCacheConfig,
    MiniMaxM3SparseAttentionConfig,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import ULP, assert_within_ulp  # noqa: E402 — needs the path declared above

#: Per-rank (query, KV, index) heads of each MiniMax-M3 target, by tensor-parallel size.
GEOMETRY = {2: (32, 2, 2), 4: (16, 1, 1), 8: (8, 1, 1)}
HEAD_DIM = 128
PAGE = 128
SPARSE, DRAFT = 1, 2
MAX_BATCH = 8
MAX_SEQ_LEN = 8192
MAX_NUM_TOKENS = 8192
#: The Eagle3 drafter checkpoint's RoPE: NeoX over the whole head, theta 5e6.
DRAFT_ROPE_THETA = 5.0e6
#: Rows past the live ones in the fused QKV, as a padded step hands them over.
PAD = 3


def mapping() -> Mapping:
    return Mapping(world_size=1, rank=0, tp_size=1, pp_size=1)


def sparse_attention_config(tp: int) -> MiniMaxM3SparseAttentionConfig:
    """The target's runtime at ``tp``'s geometry: MSA, the FP8 indexer, the fused five-way projection (M3's checkpoint
    selection rule: no forced initial blocks, the query's own block forced)."""
    heads, kv_heads, index_heads = GEOMETRY[tp]
    return MiniMaxM3SparseAttentionConfig(
        implementation="msa",
        indexer_kv_dtype="fp8",
        fuse_qkv_index_projection=True,
        sparse_num_index_heads=index_heads,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
    )


def make_manager(tp: int, *, draft: bool = True) -> MiniMaxM3KVCacheManagerV2:
    """The target's hybrid NVFP4 manager, with the drafter layer when ``draft``."""
    _, kv_heads, _ = GEOMETRY[tp]
    torch.cuda.init()
    return MiniMaxM3KVCacheManagerV2(
        KvCacheConfig(
            max_tokens=4 * MAX_SEQ_LEN,
            enable_block_reuse=False,
            enable_swa_scratch_reuse=False,
            host_cache_size=0,
            event_buffer_max_size=0,
        ),
        CacheType.SELF,
        num_layers=2,
        num_kv_heads=[kv_heads] * (3 if draft else 2),
        head_dim=HEAD_DIM,
        tokens_per_block=PAGE,
        max_seq_len=MAX_SEQ_LEN,
        max_batch_size=MAX_BATCH,
        max_num_tokens=MAX_NUM_TOKENS,
        mapping=mapping(),
        dtype=DataType.NVFP4,
        vocab_size=16,
        spec_config=(
            Eagle3DecodingConfig(max_draft_len=3, speculative_model="unused") if draft else None
        ),
        sparse_layer_ids=[SPARSE],
        sparse_attention_config=sparse_attention_config(tp),
    )


def make_draft_backend(tp: int) -> TrtllmAttention:
    """The drafter layer's attention as ``M3Eagle3Draft`` builds it: fused NeoX RoPE, an FP8 KV cache (the target
    overrides the drafter's KV dtype to FP8), no other quantization."""
    heads, kv_heads, _ = GEOMETRY[tp]
    quant = QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8)
    backend = create_attention(
        "TRTLLM",
        DRAFT,
        heads,
        HEAD_DIM,
        kv_heads,
        pos_embd_params=PositionalEmbeddingParams(
            type=PositionEmbeddingType.rope_gpt_neox,
            rope=RopeParams(dim=HEAD_DIM, theta=DRAFT_ROPE_THETA, max_positions=MAX_SEQ_LEN),
        ),
        quant_config=quant,
        q_scaling=1.0,
        attention_chunk_size=None,
        sparse_params=None,
    )
    backend.update_quant_config(quant)
    assert type(backend) is TrtllmAttention, type(backend).__name__
    return backend


def make_draft_metadata(manager, *, paged: bool) -> TrtllmAttentionMetadata:
    """Drafter metadata over the shared manager's FP8 draft view, the manager the runtime's draft swap installs;
    ``paged``: with the server's runtime features (chunked prefill, Eagle3 draft tokens), which select paged context
    FMHA."""
    view = manager.get_draft_kv_cache_view()
    assert view is not None and view.dtype == DataType.FP8
    features = {}
    if paged:
        features["runtime_features"] = AttentionRuntimeFeatures(
            chunked_prefill=True, has_speculative_draft_tokens=True
        )
    metadata = TrtllmAttentionMetadata(
        max_num_requests=MAX_BATCH,
        max_num_tokens=MAX_NUM_TOKENS,
        kv_cache_manager=view,
        mapping=mapping(),
        **features,
    )
    assert metadata.use_paged_context_fmha or not paged
    return metadata


def prepare(metadata, request_ids, qlens, cached, num_contexts: int, *, paged: bool) -> None:
    """Fill the metadata for one step. ``paged``: as the serving runner prepares it, a context request's prompt length
    is its current chunk's token count with the prefix in ``num_cached_tokens_per_seq``; otherwise the whole prompt."""
    metadata.seq_lens = torch.tensor(list(qlens), dtype=torch.int)
    metadata.num_contexts = num_contexts
    metadata.request_ids = list(request_ids)
    metadata.prompt_lens = [
        (n if paged else c + n) if row < num_contexts else c
        for row, (c, n) in enumerate(zip(cached, qlens))
    ]
    metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=list(cached))
    metadata.prepare()


def flat_slots(manager, layer: int, request_id: int, positions: torch.Tensor) -> torch.Tensor:
    """The cache slots (page slot id * PAGE + offset) of a request's positions in ``layer``."""
    pages = torch.tensor(
        manager.get_batch_cache_indices([request_id], layer_idx=layer)[0],
        dtype=torch.int64,
        device="cuda",
    )
    positions = positions.to(device="cuda", dtype=torch.int64)
    return (pages[positions // PAGE] * PAGE + positions % PAGE).to(torch.int32)


def write_fp8_rows(manager, layer, request_id, positions, k, v) -> None:
    """K / V rows [n, kv heads x 128] (E4M3) into an FP8 layer's cache at ``positions``."""
    view = manager.get_buffers(layer, "HND")
    assert view.dtype == torch.float8_e4m3fn
    slots = flat_slots(manager, layer, request_id, positions)
    assert fused_write_layer_caches(view[:, 0], view[:, 1], None, slots, k, v, None)


def _ulp_stats(out: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    o, r = out.float(), ref.float()
    scale = r.abs().amax(dim=1, keepdim=True).clamp_min(1e-9)
    element = ((o - r).abs() / scale).max().item() / ULP[torch.bfloat16]
    rms = ((o - r).pow(2).mean().sqrt() / r.pow(2).mean().sqrt()).item() / ULP[torch.bfloat16]
    return element, rms


def _rope(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """NeoX RoPE over the whole head at the drafter's theta, float64."""
    half = HEAD_DIM // 2
    inv_freq = DRAFT_ROPE_THETA ** (
        -torch.arange(0, HEAD_DIM, 2, dtype=torch.float64, device=x.device) / HEAD_DIM
    )
    angles = positions.to(torch.float64)[:, None] * inv_freq[None, :]
    x = x.to(torch.float64)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat(
        [x1 * angles.cos() - x2 * angles.sin(), x2 * angles.cos() + x1 * angles.sin()], -1
    )


def check_draft_step(
    op,
    tp: int,
    name: str,
    cached: Sequence[int],
    qlens: Sequence[int],
    contexts: int,
    seed: int,
    *,
    paged: bool,
    element_ulp: float,
    rms_ulp: float,
    arm=None,
) -> None:
    """Run ``op`` once on a fresh manager at ``tp``'s geometry and check it: the output within the band of the float64
    ``reference``, each live row's K / V appended (K rotated, within one E4M3 step of the float64 rotation; V the E4M3
    cast), with ``paged`` the cached prefix's rows left as they were, and the band discriminating (a reference shifted
    by one token is outside it). ``arm(op)``, when given, is the ``certifying`` fixture's arming call."""
    heads, kv_heads, _ = GEOMETRY[tp]
    rids = list(range(len(qlens)))
    gen = torch.Generator(device="cuda").manual_seed(seed)
    manager = make_manager(tp)
    try:
        backend = make_draft_backend(tp)
        metadata = make_draft_metadata(manager, paged=paged)
        if paged:
            assert metadata.tokens_per_block == PAGE == 128
            assert 128 in manager.get_draft_kv_cache_view().trtllm_gen_extra_tokens_per_block
        manager.add_dummy_requests(rids, token_nums=[c + n for c, n in zip(cached, qlens)])
        for rid, c in zip(rids, cached):
            if c:
                hist = torch.randn(2, c, kv_heads * HEAD_DIM, generator=gen, device="cuda")
                hist = hist.to(torch.float8_e4m3fn)
                write_fp8_rows(manager, DRAFT, rid, torch.arange(c), hist[0], hist[1])
        pool = manager.get_buffers(DRAFT, "HND")
        prefix_slots = {
            rid: flat_slots(manager, DRAFT, rid, torch.arange(c, device="cuda")).long()
            for rid, c in zip(rids, cached)
            if c and paged
        }
        prefix_before = {
            rid: pool[sl // PAGE, :, :, sl % PAGE].clone() for rid, sl in prefix_slots.items()
        }
        prepare(metadata, rids, qlens, cached, contexts, paged=paged)
        total = sum(qlens)
        if not paged:
            assert int(metadata.num_tokens) == total
        width = (heads + 2 * kv_heads) * HEAD_DIM
        qkv = torch.randn(total + PAD, width, generator=gen, device="cuda").to(torch.bfloat16)

        if arm is not None:
            arm(op)
        out = op(backend, qkv, metadata)
        torch.cuda.synchronize()
        changed = {
            rid: int(
                (
                    pool[sl // PAGE, :, :, sl % PAGE].view(torch.uint8)
                    != prefix_before[rid].view(torch.uint8)
                )
                .any(dim=-1)
                .sum()
            )
            for rid, sl in prefix_slots.items()
        }
        ref = op.reference(backend, qkv, metadata)
        assert out.shape == (total, heads * HEAD_DIM) and out.dtype == torch.bfloat16
        assert torch.isfinite(out.float()).all()
        element, rms = _ulp_stats(out, ref)
        print(f"\n[tp{tp} {name}] max element {element:.2f} ulp, rms {rms:.3f} ulp")

        # The call's append: each live row's rotated K and its V at the row's position, E4M3 (unit KV scale).
        q_size = heads * HEAD_DIM
        first = 0
        for rid, c, n in zip(rids, cached, qlens):
            positions = torch.arange(c, c + n, device="cuda")
            slots = flat_slots(manager, DRAFT, rid, positions).long()
            rows = qkv[first : first + n]
            for h in range(kv_heads):
                k_cols = q_size + h * HEAD_DIM
                v_cols = q_size + (kv_heads + h) * HEAD_DIM
                want_k = _rope(rows[:, k_cols : k_cols + HEAD_DIM].float(), positions)
                want_v = rows[:, v_cols : v_cols + HEAD_DIM].to(torch.float8_e4m3fn)
                got_k = pool[slots // PAGE, 0, h, slots % PAGE].to(torch.float64)
                got_v = pool[slots // PAGE, 1, h, slots % PAGE]
                step = want_k.abs().clamp_min(2.0**-6) * 2.0**-3
                assert bool(((got_k - want_k).abs() <= step).all()), (
                    f"K head {h} is appended rotated, in E4M3"
                )
                # Tolerance: V exact: the op and the check each convert the same bf16 V once to E4M3 with
                # round-to-nearest-even (unit KV scale, |v| < 448 for these inputs), and that conversion has one result.
                assert torch.equal(got_v.view(torch.uint8), want_v.view(torch.uint8)), f"V head {h}"
            first += n

        assert not any(changed.values()), f"the call overwrote cached prefix K / V rows: {changed}"
        assert_within_ulp(out, ref, element_ulp=element_ulp, rms_ulp=rms_ulp)

        # The band discriminates: a reference whose rows are shifted by one token is outside it.
        shifted = op.reference(backend, qkv.roll(1, 0), metadata)
        with pytest.raises(AssertionError):
            assert_within_ulp(out, shifted, element_ulp=element_ulp, rms_ulp=rms_ulp)
    finally:
        manager.shutdown()
