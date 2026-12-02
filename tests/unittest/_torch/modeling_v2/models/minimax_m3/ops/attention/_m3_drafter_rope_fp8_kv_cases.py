# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The cases of a MiniMax-M3 NVFP4 sm_107 target's ``minimax_m3_sm107tp<N>_drafter_rope_fp8_kv``, the drafter layer's
one-launch generation preprocess, for each ModelCore's ``attention/test_modeling_v2_m3_drafter_rope_fp8_kv.py``,
which passes its own modules in a ``RopeTarget``: the inputs (``_case``: GPT-NeoX RoPE from a cos/sin table at full
and partial rotary width, multi-token (spec-decoding positions) and plain passes, one and two requests, query values
past the E4M3 range), the kernel call (``_op``) and its reference, the in-tree ``thop.trtllm_gen_generation_preprocess``
followed by the torch E4M3 cast of its BF16 query (``_preprocess``). Each ModelCore test compares the two within the
tolerance it derives.
"""

import math
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace
from typing import Optional

import torch

from tensorrt_llm._torch.attention.backends.fmha.utils import (
    get_attention_chunk_size,
    get_bmm1_scale,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm.bindings.internal import thop

PAGE = 128
MAX_LEN = 1 << 20
FP8_KV_QUANT_MODE = 128
ROPE_GPT_NEOX = 2
# Keyed by the ModelCore's fullctx module as well, so each ModelCore keeps its own (as each copy of this code had).
_PERSISTENT = {}


@dataclass(frozen=True)
class RopeTarget:
    """One ModelCore's pieces: its ``m3_drafter_attn`` and ``m3_fullctx_decode`` modules, its pinned
    ``FULLCTX_DECODE_RECIPES`` and ``DRAFTER_ROPE_MODE``, the name of its ``torch.ops.trtllm`` preprocess op, and
    (TP2) ``drafter.ROPE_ONE_REQUEST_MULTI``, which the library is given when not ``None``."""

    drafter: ModuleType
    fullctx: ModuleType
    recipes: dict
    rope_mode: int
    kernel: str
    one_request_multi: Optional[bool] = None


def _persistent(t, name, make):
    key = (t.fullctx.__name__, name)
    if key not in _PERSISTENT:
        _PERSISTENT[key] = make()
    return _PERSISTENT[key]


def _case(t, qlen, kv_lens, rotary_dim, multi, seed):
    H, KVH, D = t.fullctx.HEADS, t.fullctx.KV_HEADS, t.fullctx.HEAD_DIM  # noqa: N806
    dev = torch.device("cuda")
    nreq = len(kv_lens)
    g = torch.Generator(device=dev).manual_seed(seed)
    pages = math.ceil(max(kv_lens) / PAGE)
    nblocks = nreq * pages + 2
    pool = (torch.randn(nblocks, 2, KVH, PAGE, D, device=dev, generator=g) * 2).to(
        torch.float8_e4m3fn
    )
    perm = torch.randperm(nblocks, device=dev, generator=g)[: nreq * pages].view(nreq, pages)
    offsets = torch.zeros(1, nreq, 2, pages, dtype=torch.int32, device=dev)
    offsets[0, :, 0] = 2 * perm
    offsets[0, :, 1] = 2 * perm + 1
    ntok = nreq * qlen
    qkv = torch.randn(ntok, (H + 2 * KVH) * D, device=dev, generator=g) * 4
    # A few query / key values near and past the E4M3 range (both casts saturate at 448).
    hot = torch.rand(qkv.shape, device=dev, generator=g) < 0.01
    qkv = torch.where(
        hot, qkv.sign() * (430 + 80 * torch.rand(qkv.shape, device=dev, generator=g)), qkv
    )
    qkv = qkv.to(torch.bfloat16).contiguous()
    max_pos = max(kv_lens) + 64
    cos_sin = torch.randn(max_pos, rotary_dim // 2, 2, device=dev, generator=g).float().contiguous()
    attn = SimpleNamespace(
        num_heads=H,
        num_kv_heads=KVH,
        head_dim=D,
        q_scaling=1.0,
        attention_chunk_size=None,
        quant_mode=FP8_KV_QUANT_MODE,
        local_layer_idx=0,
        position_embedding_type=ROPE_GPT_NEOX,
        rotary_inv_freq=None,
        rotary_cos_sin=cos_sin,
        predicted_tokens_per_seq=qlen,
        rope_params=SimpleNamespace(
            dim=rotary_dim, theta=10000.0, scale_type=0, scale=1.0, max_positions=max_pos
        ),
    )
    one = torch.ones(1, dtype=torch.float32, device=dev)
    spec_offsets = None
    if multi:
        spec_offsets = _persistent(
            t,
            f"pos{qlen}x{nreq}",
            lambda: torch.arange(qlen, dtype=torch.int32, device=dev).repeat(nreq, 1).contiguous(),
        )
        # Spec positions are not the plain row index: shift them per request.
        spec_offsets.copy_(
            torch.arange(qlen, dtype=torch.int32, device=dev).repeat(nreq, 1)
            + torch.arange(nreq, dtype=torch.int32, device=dev)[:, None]
        )
    params = SimpleNamespace(
        qkv_input=qkv,
        query_input=None,
        attn=attn,
        meta=SimpleNamespace(
            kv_cache_block_offsets=offsets,
            host_kv_cache_pool_pointers=torch.tensor([[pool.data_ptr(), 0]], dtype=torch.int64),
            host_kv_cache_pool_mapping=torch.zeros(1, 2, dtype=torch.int32),
        ),
        fwd=SimpleNamespace(
            kv_scale_orig_quant=one,
            kv_scale_quant_orig=one,
            out_scale=None,
            mrope_position_deltas=None,
        ),
        workspace=_persistent(
            t, "workspace", lambda: torch.empty(512 << 20, dtype=torch.uint8, device=dev)
        ),
        sequence_lengths=torch.tensor(kv_lens, dtype=torch.int32, device=dev),
        spec_decoding_generation_lengths=(
            _persistent(
                t,
                f"len{qlen}x{nreq}",
                lambda: torch.full((nreq,), qlen, dtype=torch.int32, device=dev),
            )
            if multi
            else None
        ),
        spec_decoding_position_offsets=spec_offsets,
        seq_offset=0,
        tokens_per_block=PAGE,
        max_attention_window_size=MAX_LEN,
        cyclic_attention_window_size=MAX_LEN,
        num_tokens=ntok,
        batch_size=nreq,
        input_seq_length=qlen,
        max_past_kv_length=max(kv_lens),
        total_num_blocks=nblocks,
        kv_factor=2,
        is_cross=False,
        output=torch.zeros(ntok, H * D, dtype=torch.bfloat16, device=dev),
    )
    return params, pool


def _preprocess(params, mpc):
    """run_generation's in-tree preprocess call and the E4M3 cast of its query."""
    attn, meta, fwd, rope = params.attn, params.meta, params.fwd, params.attn.rope_params
    q_processed = thop.trtllm_gen_generation_preprocess(
        params.qkv_input,
        params.workspace,
        params.sequence_lengths,
        params.spec_decoding_generation_lengths,
        params.spec_decoding_position_offsets,
        meta.kv_cache_block_offsets,
        meta.host_kv_cache_pool_pointers,
        meta.host_kv_cache_pool_mapping,
        fwd.kv_scale_orig_quant,
        fwd.kv_scale_quant_orig,
        fwd.out_scale,
        attn.rotary_inv_freq,
        attn.rotary_cos_sin,
        fwd.mrope_position_deltas,
        attn.local_layer_idx,
        params.seq_offset,
        attn.num_heads,
        attn.num_kv_heads,
        attn.head_dim,
        params.tokens_per_block,
        attn.quant_mode,
        params.max_attention_window_size,
        params.cyclic_attention_window_size,
        params.num_tokens,
        params.batch_size,
        params.input_seq_length,
        params.max_past_kv_length,
        rope.dim,
        rope.theta,
        int(rope.scale_type),
        rope.scale,
        rope.max_positions,
        attn.position_embedding_type,
        get_bmm1_scale(attn),
        1.0,
        False,
        attn.predicted_tokens_per_seq,
        get_attention_chunk_size(attn),
        mpc,
        params.total_num_blocks,
        params.kv_factor,
        True,
        params.is_cross,
    )[0]
    rows = params.num_tokens * attn.num_heads * attn.head_dim
    return (
        q_processed.flatten()[:rows]
        .to(torch.float8_e4m3fn)
        .view(params.num_tokens, attn.num_heads, attn.head_dim)
    )


def _op(t, params, pool, mode):
    KVH, D = t.fullctx.KV_HEADS, t.fullctx.HEAD_DIM  # noqa: N806
    attn = params.attn
    nreq, qlen = params.batch_size, params.input_seq_length
    kv_pages = pool.view(-1, KVH, PAGE, D)
    tables = params.meta.kv_cache_block_offsets[0, :nreq]
    q = torch.empty(
        params.num_tokens,
        attn.num_heads,
        attn.head_dim,
        dtype=torch.float8_e4m3fn,
        device=pool.device,
    )
    multi = params.spec_decoding_generation_lengths is not None and qlen > 1
    getattr(family_ops(), t.kernel)(
        params.qkv_input,
        attn.rotary_cos_sin,
        params.sequence_lengths,
        params.spec_decoding_position_offsets if multi else None,
        kv_pages,
        tables,
        q,
        qlen,
        attn.num_heads,
        attn.num_kv_heads,
        attn.rope_params.dim,
        PAGE,
        mode,
        True,
    )
    return q


# One-request multi-token passes keep the in-tree preprocess (it reads an unbuilt token map), so the spec cases hold
# two requests.
CASES = [
    (qlen, kv_lens, rotary, multi)
    for qlen, multi in ((1, False), (4, True), (4, False))
    for kv_lens in (((4, 130) if multi else (4,)) if qlen > 1 else (130,), (8191, 131073))
    for rotary in (128, 64)
]


def case_id(c):
    return f"q{c[0]}-{'x'.join(map(str, c[1]))}-r{c[2]}-{'spec' if c[3] else 'plain'}"
