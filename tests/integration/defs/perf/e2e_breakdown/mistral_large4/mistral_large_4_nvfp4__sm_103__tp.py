# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Forward breakdown: Mistral Large 4 (NVFP4) / sm_103 / tp.

This file is the breakdown module of the target (see ``tensorrt_llm/tools/e2e_breakdown/spec.py``). The
breakdown tool loads it from the directory that ``--breakdown-dir`` names. A served engine does not load it.

* :func:`breakdown_spec` names the calls of the forward where the segments start.
* :func:`initialize_dummy_state` gives the DSA indexer of ``load_format: DUMMY`` values of unit gain. Thus its
  scores spread over many FP16 values.
"""

from __future__ import annotations

import math
import zlib
from types import SimpleNamespace
from typing import Dict

import torch
from torch import nn

from tensorrt_llm.tools.e2e_breakdown.spec import (
    ATTN,
    COMM,
    ENTRY,
    EXIT,
    FORWARD_END,
    MLP,
    MOE,
    BreakdownSpec,
    Mark,
    MarkContext,
)

#: The two targets of a step, classes of the module of the ModelCore. ``PrefillTarget`` runs a step with context
#: requests. ``DecodeTarget`` runs a step without them.
TARGETS = ("PrefillTarget", "DecodeTarget")


def layer_kinds(core: nn.Module) -> Dict[int, str]:
    """The kind of each decoder layer of the decoder model ``core``.

    The kind is ``dense`` or ``moe``, the MLP of the layer. A layer that uses the top-k selection of the last layer
    with an indexer has the suffix ``_shared_index``. A layer that attends over the KV cache of a different layer has
    the suffix ``_shared_kv``.
    """
    kinds = {}
    for index in range(core.num_layers):
        kind = "dense" if index < core.dense_layers else "moe"
        if not core.full_indexer[index]:
            kind += "_shared_index"
        if core.kv_source[index] != index:
            kind += "_shared_kv"
        kinds[index] = kind
    return kinds


def _is_moe(context: MarkContext) -> bool:
    return context.layer.is_moe


def _is_dense(context: MarkContext) -> bool:
    return not context.layer.is_moe


def breakdown_spec(model: nn.Module) -> BreakdownSpec:
    """The forward breakdown of the ModelCore ``model``.

    The forward of a target runs the decoder layers as the iterations of a loop. Each iteration starts with a call of
    ``_attention`` of the target, and the return of the forward of the target ends the last layer. The kinds of the
    layers are the kinds of :func:`layer_kinds`.

    The segments of a layer:

    * ATTN: the query projection and its SSMax scale, the DSA indexer and its top-k selection (in a layer without
      ``_shared_index``), the latent KV and its write to the cache (in a layer without ``_shared_kv``), the sparse
      MLA over the selected tokens, and the output projection.
    * COMM: the all-reduce of the partial outputs of the ranks, with the residual add and the RMSNorm that the
      all-reduce kernel fuses. A layer runs it two times: after the attention and after the MLP. The second norm is
      the input norm of the next layer, or the final norm after the last layer. The second COMM also holds the
      capture of the hidden state for the drafter.
    * MOE (the shared expert, the router and the NVFP4 routed experts, a slice of the width of each expert on each
      rank) or MLP (the dense SwiGLU MLP).

    The segments of the model:

    * ``embed``: the inputs of the step, the token embedding and the input norm of the first layer.
    * ``lm_head``: the rows of the last token of each request and the LM head. With the DSpark worker, it also holds
      the soft cap of the logits.
    * With the DSpark worker, three more segments:

      * ``accept``: the target tokens and the verification of the draft tokens.
      * ``draft_inputs``: the accepted state, the context of the drafter and its inputs. In a step with context
        requests, the drafter writes the K/V of their tokens here.
      * ``drafter``: the drafter forward, its logits and the draft tokens. Only a step with generation requests runs
        it.

    The remaining part of the forward is :data:`FORWARD_END`.
    """
    core = model.model
    layers = [
        SimpleNamespace(layer_idx=index, is_moe=index >= core.dense_layers)
        for index in range(core.num_layers)
    ]
    layer_marks = [Mark("module.cute_dsl_allreduce_add_rmsnorm", ENTRY, COMM)]
    model_marks = []
    for target in TARGETS:
        layer_marks += [
            Mark(f"module.{target}._mlp", ENTRY, MOE, when=_is_moe),
            Mark(f"module.{target}._mlp", ENTRY, MLP, when=_is_dense),
        ]
        # The input norm of the first layer is the first RMSNorm of the target outside its layers.
        model_marks.append(
            Mark("module.flashinfer_rmsnorm", EXIT, "lm_head", within=f"module.{target}.forward")
        )
    model_segments = ["embed", "lm_head"]
    worker = "model.spec_worker"
    if model.spec_worker is None:
        model_marks.append(Mark("model.logits_processor", EXIT, FORWARD_END))
    else:
        model_marks += [
            Mark(worker, ENTRY, "accept"),
            Mark(f"{worker}.sample_and_accept_draft_tokens", EXIT, "draft_inputs"),
            Mark(f"{worker}._draft_block_forward", ENTRY, "drafter"),
            Mark(f"{worker}.write_context_onehot_draft_probs", ENTRY, FORWARD_END),
        ]
        model_segments += ["accept", "draft_inputs"]
    return BreakdownSpec(
        layers=layers,
        layer_kinds=layer_kinds(core),
        layer_marks=layer_marks,
        model_marks=model_marks,
        layer_start=ATTN,
        model_segments=model_segments,
        layer_segments=((ATTN,), (MOE, MLP)),
        layer_forwards=(),
        layer_calls=tuple(f"module.{target}._attention" for target in TARGETS),
        layers_end=tuple(f"module.{target}.forward" for target in TARGETS),
    )


#: The byte of each packed UE8M0 block scale of the FP8 query projection of the DSA indexer: 2^-7. The dummy E4M3
#: weights are uniform in [-3, 3], with an RMS of 1.7. Thus the projection of a unit-scale input of 6144 features has a
#: gain of 1.7 * 2^-7 * sqrt(6144): 1.06.
DUMMY_UE8M0_SCALE = 120


def initialize_dummy_state(model: nn.Module, *, seed: int) -> None:
    """Give the DSA indexer of the decoder model ``model`` values of unit gain, in place.

    The tool calls this function after the generic fill of the engine. That fill gives each BF16 and FP32 weight a
    value in [-1e-3, 1e-3], and the decoder model sets each packed UE8M0 scale to 1. Thus the indexer scores are
    near 1e-8, and most of them have the same FP16 value. On such scores, the decode top-k selection runs more radix
    passes than on spread scores. This function sets these values:

    * The input norm of each layer, and the query and key norms of the indexer: weight 1, bias 0.
    * The SSMax scale of the indexer: s 0 and b 1. Thus SSMax keeps the query of the indexer.
    * The key and head-weight projection of the indexer (``ix_wk_wp``): uniform with unit gain, ``U(-sqrt(3 / K),
      sqrt(3 / K))`` for ``K`` input features. The seed comes from the name of the weight. Thus each rank holds the
      same values.
    * The block scales of the FP8 query projection of the indexer: :data:`DUMMY_UE8M0_SCALE`.

    Then the indexer scores spread over many FP16 values. The other weights keep their values.
    """
    core = model.model
    weights = core.w
    packed_scale = int.from_bytes(bytes([DUMMY_UE8M0_SCALE]) * 4, "little", signed=True)
    with torch.no_grad():
        for index in range(core.num_layers):
            weights[f"l{index}_attn_norm"].fill_(1.0)
            if not core.full_indexer[index]:
                continue
            prefix = f"l{index}_ix_"
            for name in ("q_norm_w", "k_norm_w", "ssmax_b"):
                weights[prefix + name].fill_(1.0)
            for name in ("q_norm_b", "k_norm_b", "ssmax_s"):
                weights[prefix + name].zero_()
            weights[prefix + "wq_b_s"].fill_(packed_scale)
            _fill_unit_gain(weights[prefix + "wk_wp"], prefix + "wk_wp", seed)


def _fill_unit_gain(tensor: torch.Tensor, name: str, seed: int) -> None:
    """Fill the matrix ``tensor`` ``[..., K]`` from ``U(-sqrt(3 / K), sqrt(3 / K))``, with a seed from ``name``."""
    generator = torch.Generator(device=tensor.device)
    generator.manual_seed(seed * 1_000_003 + zlib.crc32(name.encode()))
    bound = math.sqrt(3.0 / tensor.shape[-1])
    tensor.uniform_(-bound, bound, generator=generator)
