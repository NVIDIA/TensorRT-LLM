# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fake implementations of the MiniMax-M3 decode ops for compile and fake-tensor tracing.

The ops are the family library's (csrc/m3/, namespace mv2_minimax_m3). The family's fake_ops.py registers these
fakes, calling :func:`register` with that namespace, when the library opens (a fake for an op the library does not
define would fail the load). The MiniMax-M3 target packages import this module (it used to register the
torch.ops.trtllm fakes): importing it opens the family library, so the fakes exist before anything traces a target
(a first ``family_ops()`` inside a torch.compile trace could not open it).
"""

import re
import sys

import torch

from ...._native import NativeLoadError
from ...._router_index import NoTarget

_FAKES = []


def _fake(name, target=None):
    """Record a fake of ``<ns>::<name>``, or of the target's ``<ns>_<target>::<name>`` (ops a target keeps in its own
    csrc/)."""

    def record(fn):
        _FAKES.append((name, target, fn))
        return fn

    return record


def register(ns: str) -> None:
    """Register the fakes below as ``<ns>::<op>`` (``<ns>_<target>::<op>`` for a target's op, when this library
    carries the target)."""
    for name, target, fn in _FAKES:
        op_ns = ns if target is None else f"{ns}_{re.sub('_{2,}', '_', target)}"
        if target is not None and not hasattr(getattr(torch.ops, op_ns), name):
            continue
        torch.library.register_fake(f"{op_ns}::{name}")(fn)


def _returns_none(*args, **kwargs):
    return None


def _host_query(name):
    def fake(*args, **kwargs):
        raise NotImplementedError(f"{name} is a setup-time query; call it outside tracing")

    return fake


@_fake("minimax_m3_router_gemv")
def _(x, w, rows, pdl):
    return x.new_empty((x.shape[0], w.shape[0]), dtype=torch.float32)


def _minimax_m3_router_fp4_outputs(x, w):
    m, k = x.shape
    return [
        x.new_empty((m, w.shape[0]), dtype=torch.float32),
        x.new_empty((m, k // 2), dtype=torch.uint8),
        x.new_empty((m * (k // 16),), dtype=torch.uint8),
    ]


@_fake("minimax_m3_router_gemv_fp4")
def _(x, w, sf_scale, pdl):
    return _minimax_m3_router_fp4_outputs(x, w)


@_fake("minimax_m3_router_tc")
def _(x, w, sf_scale, pdl):
    outputs = _minimax_m3_router_fp4_outputs(x, w)
    return outputs if sf_scale is not None else outputs[:1]


@_fake("minimax_m3_producer_pw")
def _(
    packed,
    kv_data,
    kv_scale,
    index_k,
    out_cache_loc,
    kv_quant_scale,
    eps,
    q_weight,
    k_weight,
    index_q_weight,
    index_k_weight,
    rotary_cos_sin,
    position_ids,
    heads_q,
    pdl,
    early,
):
    num_tokens = packed.shape[0]
    return [
        packed.new_empty((num_tokens, heads_q, 128), dtype=torch.float8_e4m3fn),
        packed.new_empty((num_tokens, 1, 128), dtype=torch.float8_e4m3fn),
    ]


# The MiniMax-M3 sm_107 TP2 / TP4 / TP8 decode ops: one producer op per TP width (Q and index-Q heads per rank from
# the kernels' producerPw{2,4,8}.h), and the dense QK-norm + RoPE ops.
def _register_minimax_m3_sm107_fakes(tp: int, heads_q: int, heads_index: int) -> None:
    @_fake(f"minimax_m3_sm107_tp{tp}_producer_pw")
    def _(
        packed,
        kv_data,
        kv_scale,
        index_k,
        out_cache_loc,
        kv_quant_scale,
        eps,
        q_weight,
        k_weight,
        index_q_weight,
        index_k_weight,
        rotary_cos_sin,
        position_ids,
        pdl,
        early,
        prewait_step_inputs=False,
    ):
        # [Q, index Q] in FP8; the K / V / index-K rows go into the caches in place.
        num_tokens = packed.shape[0]
        return [
            packed.new_empty((num_tokens, heads_q, 128), dtype=torch.float8_e4m3fn),
            packed.new_empty((num_tokens, heads_index, 128), dtype=torch.float8_e4m3fn),
        ]


for _tp, _heads_q, _heads_index in ((2, 32, 2), (4, 16, 1), (8, 8, 1)):
    _register_minimax_m3_sm107_fakes(_tp, _heads_q, _heads_index)


def _minimax_m3_sm107_dense_qk_norm_rope_fp8_fake(qkv, *args, **kwargs):
    # A new FP8 tensor shaped like qkv; the KV variant also stores K / V (and the compact Q) in place.
    return torch.empty_like(qkv, dtype=torch.float8_e4m3fn)


for _name in (
    "minimax_m3_sm107_tp2_dense_qk_norm_rope_fp8",
    "minimax_m3_sm107_tp2_dense_qk_norm_rope_fp8_kv",
    "minimax_m3_sm107tp4_dense_qk_norm_rope_fp8",
    "minimax_m3_sm107tp4_dense_qk_norm_rope_fp8_kv",
):
    _fake(_name)(_minimax_m3_sm107_dense_qk_norm_rope_fp8_fake)


# The decode ops that write their tensor arguments in place and return nothing.
for _name in (
    "minimax_m3_capture_norm",
    "minimax_m3_chunk_norm",
    "minimax_m3_draft_input",
    "minimax_m3_draft_step",
    "minimax_m3_sampled_accept",
    "minimax_m3_select_long",
    "minimax_m3_shard_accept",
    "minimax_m3_slot_scatter",
    "minimax_m3_sm107_tp2_fold_tail",
    "minimax_m3_sm107_tp2_fullctx_reduce",
    "minimax_m3_sm107_tp2_select_long",
    "minimax_m3_sm107_tp2_silu_and_mul",
    "minimax_m3_sm107_tp2_spec_offsets",
    "minimax_m3_sm107_tp2_step_prologue",
    "minimax_m3_sm107_tp2_swiglu_oai",
    "minimax_m3_sm107_tp4_fold_tail",
    "minimax_m3_sm107_tp4_select_long",
    "minimax_m3_sm107_tp4_silu_and_mul",
    "minimax_m3_sm107_tp4_sparse_decode_lc",
    "minimax_m3_sm107_tp4_spec_offsets",
    "minimax_m3_sm107_tp4_step_prologue",
    "minimax_m3_sm107_tp4_swiglu_oai",
    "minimax_m3_sm107_tp8_fold_tail",
    "minimax_m3_sm107_tp8_fold_tail_one_warp",
    "minimax_m3_sm107_tp8_silu_and_mul",
    "minimax_m3_sm107_tp8_spec_offsets",
    "minimax_m3_sm107_tp8_step_prologue",
    "minimax_m3_sm107_tp8_swiglu_oai",
    "minimax_m3_sm107tp2_drafter_rope_fp8_kv",
    "minimax_m3_sm107tp4_draft_step",
    "minimax_m3_sm107tp4_drafter_rope_fp8_kv",
    "minimax_m3_sm107tp4_fullctx_reduce",
    "minimax_m3_sm107tp4_sampled_accept",
    "minimax_m3_sm107tp8_draft_step",
    "minimax_m3_sm107tp8_drafter_rope_fp8_kv",
    "minimax_m3_sm107tp8_fullctx_reduce",
    "minimax_m3_sm107tp8_sampled_accept",
    "minimax_m3_sparse_decode_lc",
    "minimax_m3_step_gather",
    "minimax_m3_target_head",
    "minimax_m3_tp8_sparse_decode_lc8",
):
    _fake(_name)(_returns_none)

# Setup-time queries (workspace words, cluster support); tracing never runs them.
for _name in (
    "minimax_m3_router_tc_cluster16",
    "minimax_m3_sampled_accept_ws_words",
    "minimax_m3_sm107tp4_sampled_accept_ws_words",
    "minimax_m3_sm107tp8_sampled_accept_ws_words",
):
    _fake(_name)(_host_query(_name))

# The ops the MiniMax-M3 targets keep in their own csrc/.
for _target, _name in (
    ("minimax_m3_nvfp4__sm_103__tp4", "minimax_m3_attn_c1"),
    ("minimax_m3_nvfp4__sm_103__tp4", "minimax_m3_attn_mega"),
    ("minimax_m3_nvfp4__sm_103__tp4", "minimax_m3_fused_decode_attn"),
    ("minimax_m3_nvfp4__sm_103__tp8", "minimax_m3_tp8_fused_score_select"),
    ("minimax_m3_nvfp4__sm_107__tp2", "minimax_m3_sm107tp2_draft_step"),
    ("minimax_m3_nvfp4__sm_107__tp2", "minimax_m3_sm107tp2_sampled_accept"),
    ("minimax_m3_nvfp4__sm_107__tp8", "minimax_m3_sm107_tp8_sparse_decode_lc8"),
):
    _fake(_name, _target)(_returns_none)
_fake("minimax_m3_sm107tp2_sampled_accept_ws_words", "minimax_m3_nvfp4__sm_107__tp2")(
    _host_query("minimax_m3_sm107tp2_sampled_accept_ws_words")
)


def _open_family_library() -> None:
    """Open the family library unless it is open or opening (then its fake_ops.py registers the fakes above). An
    installation without it, or with one this host cannot load, raises at the first ``family_ops()`` call instead."""
    if f"{__package__.rpartition('.')[0]}.fake_ops" in sys.modules:
        return
    from ..native import family_ops

    try:
        family_ops()
    except (NoTarget, NativeLoadError):
        pass


_open_family_library()
