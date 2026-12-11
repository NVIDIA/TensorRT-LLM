# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``dep_prep_append``: the full-attention layers' decode preprocess folded into the decode prep.

On a DEP rank under ``dep_preattn_prep`` and ``dep_decode_fmha``, a full-attention layer's decode
step of two or more sequences runs three launches between the QKV projection and the FMHA: the
one-launch prep (``attention.DecodePrep``), then ``FlashInferTrtllmGenFmha.run_generation``'s
generation preprocess ``thop.trtllm_gen_generation_preprocess`` (the decoder-info kernel
``computeSeqAndPaddingOffsets`` and ``applyBiasRopeUpdateKVCacheV2``: the FP8 K/V append, the
E4M3 query, the two scale words). This lever re-classes those layers' attention with the TEP
target's ``MultiRequestPrepAppendAttention`` (``kernels/multi_request_prep_append/attention.py``):
the prep is the TEP op ``multi_request_prep_append``, which also writes what the preprocess
writes, and the preprocess call returns the views it would have returned without launching
(``attention_forward.eliding``). Two launches fewer per full-attention layer.

Numerics: none change. The op's fused QKV and gate are ``preattn_prep``'s bits (as
``DecodePrep``'s are), its cache bytes, E4M3 query, scale words and cumulative query lengths
are the built-in preprocess's bits; the op takes any head count (128 query and 16 KV heads
here). A call the fold does not fit (one sequence, a prefill or mixed step, a step whose
projection, metadata or workspace differs, or a preprocess call that is not the one the prep
stood in for) runs the ``DecodePrep`` and the real preprocess, which rewrites the same bytes;
the fold's census (the TEP ``MultiRequestCensus``, over the folded layers) logs one line per
captured graph naming any layer left on the built-in path.

Which layers: the full-attention layers; with ``dep_prep_append_swa`` also the 46
sliding-window layers. Those decode on the built-in FMHA library (``dep_decode_fmha`` selects
trtllm-gen for the full-attention layers only), whose preprocess is inside the built-in op;
``dep_prep_append_swa`` first puts the TEP target's ``DecodeTrtllmGenFmha`` in front of their
libraries too (``select_sliding_fmha``, the TEP ``select_decode_fmha`` over those layers), so
their decode steps run ``run_generation`` and its preprocess can stand down. On sm107 both
libraries launch a trtllm-gen sliding-window kernel on the same E4M3 query and cache. The two
pick the kernel with different selectors, and at some batch sizes pick different variants (KV
split reduction through CGA shared memory or global memory, static or persistent scheduler,
query tile); every one of them gives the same output bits on a step whose host-side maximum
KV length is past the window (device test at 128 / 16 heads, window 2048, 1 to 32 sequences
of 8 rows past the window, with and without one sequence at a generation server's ``max_seq_len``).
Every decode step of a generation server is such a step: its decode graphs are captured with a dummy
request of ``max_seq_len`` tokens. An eager decode step whose whole batch is inside the window
is not: flashinfer's library then launches without the window and with up to 8 x the SM count
reported (``flashinfer_trtllm_gen._decode_sm_scale``), and the two libraries can split the KV
differently. The op's K/V append on a call with the 2048 window writes the real preprocess's
bytes (device test, rows past the window included). The sliding-window layers apply RoPE in
the prep (the op's ``APPLY_ROPE``).

Ordering and ownership (the TEP mixin's, unchanged here): the prep launches with programmatic
dependent launch, waits before its first global read and never triggers early, so the FMHA
(the grouped ``multi_request_split_kv`` of ``dep_full_attention_mr``, or flashinfer's decode
FMHA) launches only after every prep CTA has exited and reads the K/V pages, the E4M3 query and
the scale words after its own wait. The query and scale buffers are views of the attention's
generation workspace, reused per layer in stream order. The host integers the views are built
from (rows, sequences, the workspace layout) are checked against the real preprocess call at
the call: under CUDA-graph capture a mismatch captures the real preprocess, so a replay never
falls back. The grouped MR path reads the 16-head pages the fold writes through its 4-head view
(``attention.group_pool``), so its block table stays valid.

The TEP modules are read through ``attention.tep`` (``attention.TEP_MODULES``).
"""

from __future__ import annotations

from typing import Any, List, Optional

from . import attention as _attention

#: The log tag of this module.
TAG = "[musespark_open dep] prep_fold:"

#: Fewest sequences of a decode step the fold takes (the TEP mixin's ``MIN_SEQS``): a step of
#: one sequence does not reach the grouped path or the folded preprocess.
MIN_SEQS = 2

#: Calls of at least this many rows take the op's packed kernel (``PACKED_GEOMETRY``); fewer
#: rows take its one-warp-per-(row, head) grid. Both write the same bytes. The packed kernel's
#: ``PACKED_GEOMETRY`` row buckets above 32 rows are the TEP target's choice; at a DEP rank's
#: 144 heads the one-warp grid launches ``rows x 144`` programs, which the packed kernel cuts by
#: its items per program. 33 is the TEP target's ``packed_prep_append`` default.
PACKED_MIN_ROWS = 33


def fold_layers(model, sliding: bool = False) -> List[Any]:
    """The decoder layers whose decode preprocess ``dep_prep_append`` folds: the full-attention
    layers (``attention.full_attention_layers``), or every layer with ``sliding``
    (``dep_prep_append_swa``)."""
    if sliding:
        return list(model.layers)
    return _attention.full_attention_layers(model)


def sliding_layers(model) -> List[Any]:
    """The decoder layers whose attention is sliding-window."""
    return [layer for layer in model.layers if layer.self_attn.is_sliding]


def select_sliding_fmha(model, compute_capability) -> int:
    """``dep_prep_append_swa``'s library step: flashinfer's trtllm-gen FMHA in front of the
    sliding-window layers' FMHA libraries (the TEP target's ``select_decode_fmha`` over those
    layers), so their decode steps reach the preprocess the fold stands in for.

    Returns the number of layers whose manager changed.

    Raises:
        ValueError: as ``select_decode_fmha`` (another architecture, a layer the library
            cannot serve); nothing changes then.
    """
    return _attention.tep("attention").select_decode_fmha(sliding_layers(model), compute_capability)


def check_layer(attention, trtllm_gen_fmha) -> List[str]:
    """Why the fold cannot serve one layer's attention (empty: it can)."""
    return [
        why
        for failed, why in (
            (
                not hasattr(attention, "_preattn_prep"),
                "its attention is not the preattn_prep class (dep_preattn_prep)",
            ),
            (getattr(attention, "attn_backend", None) != "TRTLLM", "the backend is not TRTLLM"),
            (
                not getattr(attention, "support_fused_qkv", False),
                "the attention backend takes split Q/K/V",
            ),
            (getattr(attention, "head_dim", None) != 64, "head_dim is not 64"),
            (
                trtllm_gen_fmha(attention.attn) is None,
                "no trtllm-gen FMHA library in its FMHA manager (dep_decode_fmha)",
            ),
        )
        if failed
    ]


def install(model, packed_min_rows: Optional[int] = PACKED_MIN_ROWS, sliding: bool = False) -> int:
    """``dep_prep_append``: re-class the full-attention layers' attention (every layer's with
    ``sliding``, ``dep_prep_append_swa``, after ``select_sliding_fmha``) with the TEP target's
    ``MultiRequestPrepAppendAttention`` in front, sharing one census over those layers.

    Run after every other attention re-class (``dep_preattn_prep``, ``dep_decode_fmha``,
    ``dep_full_attention_mr``): the mixin goes in front of the class each layer carries then.
    Every layer is checked before any is re-classed, so a refusal changes nothing. Returns the
    number of layers re-classed.

    Raises:
        ValueError: if ``eliding`` would not reach the built-in preprocess, or a layer to fold
            is not the ``preattn_prep`` class on the TRTLLM backend over fused QKV with
            64-wide heads and the trtllm-gen FMHA library in its manager.
    """
    reason = _attention.tep("attention_forward").preprocess_reachable()
    if reason is not None:
        raise ValueError(f"{TAG} dep_prep_append cannot skip the built-in preprocess: {reason}")
    trtllm_gen_fmha = _attention.tep("attention").trtllm_gen_fmha
    attentions = [layer.self_attn for layer in fold_layers(model, sliding)]
    refused = [
        f"layer {attention.layer_idx}: " + "; ".join(reasons)
        for attention in attentions
        for reasons in [check_layer(attention, trtllm_gen_fmha)]
        if reasons
    ]
    if refused:
        raise ValueError(
            f"{TAG} dep_prep_append cannot fold the preprocess: " + " | ".join(refused)
        )
    if not attentions:
        return 0
    mr_append = _attention.tep("kernels.multi_request_prep_append.attention")
    census = mr_append.MultiRequestCensus(tuple(attention.layer_idx for attention in attentions))
    for attention in attentions:
        attention.__class__ = mr_append._folded_class(type(attention))
        attention._mr_append_metadata = None
        attention._mr_append_folded = None
        attention._mr_append_census = census
        attention._mr_append_min_seqs = MIN_SEQS
        attention._mr_append_packed_min_rows = packed_min_rows
    return len(attentions)
