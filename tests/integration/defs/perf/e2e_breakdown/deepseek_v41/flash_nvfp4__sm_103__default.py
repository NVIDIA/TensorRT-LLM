# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Forward breakdown: DeepSeek-V4.1-Flash (NVFP4) / sm_103 / default.

This file is the breakdown module of the target (see ``tensorrt_llm/tools/e2e_breakdown/spec.py``). The
breakdown tool loads it from the directory that ``--breakdown-dir`` names. A served engine does not load it.

:func:`breakdown_spec` names the calls of the forward where the segments start. The target refuses dummy weights,
because it loads the Engram tables and the NVFP4 experts of the checkpoint. Thus its breakdown cases set
``load_format: auto``, and this module has no ``initialize_dummy_state``.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from torch import nn

from tensorrt_llm.tools.e2e_breakdown.spec import (
    ATTN,
    EMBED,
    ENTRY,
    EXIT,
    FORWARD_END,
    MHC,
    MOE,
    BreakdownSpec,
    Mark,
)

#: The segment of the Engram module of a layer: its n-gram lookup and projection, added to the residual streams.
ENGRAM = "engram"
#: The model segment of the Engram n-gram hash on the main stream.
ENGRAM_HASH = "engram_hash"
#: The model segment of the boundary where the decoder half of the layers starts (the bounded replay).
REPLAY = "replay"
FINAL_NORM = "final_norm"
LM_HEAD = "lm_head"


def layer_kinds(core: nn.Module) -> Dict[int, str]:
    """The kind of each decoder layer of the decoder model ``core``.

    The kind starts with the attention of the layer. ``swa`` is the sliding-window attention only. ``ratio<r>`` adds
    the sparse attention over the global KV cache, which has one row for each ``r`` tokens. The suffixes:

    * ``_kv``: the layer writes the global KV cache that it and the next layers of its ratio read.
    * ``_index``: the layer runs an indexer that selects the rows of the global KV cache. The other layers use the
      selection of the last indexer before them.
    * ``_candidates``: the indexer also selects the candidate blocks of the next indexers. ``_on_candidates``: the
      indexer scores only these candidate blocks.
    * ``_engram``: the layer adds the Engram lookup to its residual streams.
    """
    kinds = {}
    for layer in core.layers:
        attention = layer.attn
        kind = f"ratio{attention.ratio}" if attention.ratio else "swa"
        if attention.is_owner:
            kind += "_kv"
        if attention.is_index_source:
            kind += "_index"
        if attention.is_cand_source:
            kind += "_candidates"
        elif attention.uses_cands:
            kind += "_on_candidates"
        if layer.engram is not None:
            kind += "_engram"
        kinds[layer.layer_idx] = kind
    return kinds


def _model_marks(core: nn.Module) -> Tuple[str, List[Mark], List[str]]:
    """The first model segment, the model marks and the model segments that run once, of the decoder model ``core``.

    The marks fire only on the main stream. The attention-TP forward hashes, looks up and embeds the tokens of a
    captured decode step on side streams, so its marks skip these calls there.
    """
    run_layers = "model.model._run_layers"
    if hasattr(core, "_engram_launch"):  # attention TP
        launch = "model.model._engram_launch"
        start = EMBED
        marks = [
            Mark(launch, EXIT, FINAL_NORM),
            Mark("model.model._engram_hash", ENTRY, ENGRAM_HASH, outside=launch),
            Mark("model.model._engram_hash", EXIT, FINAL_NORM, outside=launch),
        ]
        segments = [EMBED]
    else:  # attention DP: the hash runs before the embedding
        start = ENGRAM_HASH
        marks = [
            Mark("model.model.embed_tokens", ENTRY, EMBED, within=run_layers),
            Mark("model.model.embed_tokens", EXIT, FINAL_NORM, within=run_layers),
        ]
        segments = [ENGRAM_HASH, EMBED]
    marks += [
        Mark("model.model._enter_decoder", ENTRY, REPLAY),
        Mark("model.model._enter_decoder", EXIT, FINAL_NORM),
        Mark("model.model._close", EXIT, LM_HEAD),
    ]
    segments.append(LM_HEAD)
    return start, marks, segments


def breakdown_spec(model: nn.Module) -> BreakdownSpec:
    """The forward breakdown of the ModelCore ``model``.

    The decoder model runs the attention-TP or the attention-DP forward of the layout. Each decoder layer keeps four
    residual streams (Hyper-Connections). The kinds of the layers are the kinds of :func:`layer_kinds`.

    The segments of a layer:

    * MHC, the Hyper-Connection boundary before the attention. It adds the output of the MoE of the previous layer to
      the streams, mixes the streams into the input of the attention and normalizes it. A fused kernel also reduces
      the partial sums of the ranks of that MoE. In a layer with Engram, the Engram segment comes first.
    * ``engram``: the Engram lookup and its projection, added to the residual streams. In a decode step of the
      attention-TP forward, the lookup and the projection run before the layers. Then this segment holds the wait
      for the projection and the gate.
    * ATTN: the CSA2 attention. It holds the query projection, the indexer and its selection (``_index``), the KV
      compression (``_kv``), the sliding-window and sparse attention, and the output projection.
    * MHC, the boundary before the MoE: the all-reduce of the partial sums of the attention and the boundary of the
      MoE input.
    * MOE: the shared expert and the routed NVFP4 experts. Under attention DP, it also holds their all-to-all
      dispatch and combine. The next boundary reduces its partial sums.

    The first MHC of layer 0 also holds the work between the last model segment and the layer: the replay plan of the
    step and, under attention DP, the copy of the embedding into the residual streams. In a decode step of the
    attention-TP forward, it also holds the wait for the embedding and the Engram lookups, and the gather of the
    Engram rows.

    The segments of the model:

    * ``embed``: the token embedding. Under attention TP, it also holds the inputs of the step. A captured decode
      step of the attention-TP forward embeds the tokens on a side stream that starts before the forward. Then this
      segment holds only the inputs of the step.
    * ``engram_hash``: the Engram n-gram hash on the main stream. Under attention DP, it runs first, so it also holds
      the inputs of the step. Under attention TP, only a step with too many rows for the decode path hashes on the
      main stream.
    * ``replay``: only in a step with a bounded replay. It holds the boundary where the decoder half of the layers
      starts and keeps a subset of the rows.
    * ``final_norm``: the last boundary and the final norm.
    * ``lm_head``: the rows of the target tokens and the LM head.
    * With the DSpark worker, more segments:

      * ``accept``: the target tokens and the verification of the draft tokens.
      * ``draft_inputs``: only in a step with context requests. It holds the context windows of the drafter.
      * ``drafter``: only in a step with generation requests. It holds the drafter forward and the draft tokens.

    The remaining part of the forward is :data:`FORWARD_END`.
    """
    core = model.model
    layers = list(core.layers)
    layer_marks = [
        Mark("layer.engram", ENTRY, ENGRAM),
        Mark("layer.engram", EXIT, MHC),
        Mark("layer.attn", ENTRY, ATTN),
        Mark("layer.attn", EXIT, MHC),
        Mark("layer._ffn", ENTRY, MOE),
    ]
    # The attention-TP forward projects the Engram rows of a decode step ahead of the layer.
    if any(
        callable(getattr(layer.engram, "forward_precomputed", None))
        for layer in layers
        if layer.engram is not None
    ):
        layer_marks += [
            Mark("layer.engram.forward_precomputed", ENTRY, ENGRAM),
            Mark("layer.engram.forward_precomputed", EXIT, MHC),
        ]
    model_start, model_marks, model_segments = _model_marks(core)
    worker = "model.spec_worker"
    if model.spec_worker is None:
        model_marks.append(Mark("model.logits_processor", EXIT, FORWARD_END))
    else:
        model_marks += [
            Mark(worker, ENTRY, "accept"),
            Mark(f"{worker}._seed_context_windows", ENTRY, "draft_inputs"),
            Mark(f"{worker}._draft_gen_block_batched", ENTRY, "drafter"),
            Mark(f"{worker}.write_context_onehot_draft_probs", ENTRY, FORWARD_END),
        ]
        model_segments.append("accept")
    return BreakdownSpec(
        layers=layers,
        layer_kinds=layer_kinds(core),
        layer_marks=layer_marks,
        model_marks=model_marks,
        model_start=model_start,
        model_segments=model_segments,
        layer_segments=((ATTN,), (MOE,)),
    )
