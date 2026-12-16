# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Forward breakdown: Kimi K3.1 Pro (MXFP4) / sm_103 / tep.

This file is the breakdown module of the target (see ``tensorrt_llm/tools/e2e_breakdown/spec.py``). The
breakdown tool loads it from the directory that ``--breakdown-dir`` names. A served engine does not load it.

* :func:`breakdown_spec` names the calls of the forward where the segments start.
* :func:`initialize_dummy_state` gives the weights of ``load_format: DUMMY`` the values and the derived state that
  the forward needs.
"""

from __future__ import annotations

import math
import zlib
from typing import Dict, Optional, Tuple

import torch
from torch import nn

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__tep import (
    weights as target_weights,
)
from tensorrt_llm.tools.e2e_breakdown.spec import (
    ATTN,
    COMM,
    ENTRY,
    EXIT,
    FORWARD_END,
    MHC,
    MLP,
    MOE,
    BreakdownSpec,
    Mark,
)

# ---------------------------------------------------------------------------
# Segments of the forward.
# ---------------------------------------------------------------------------


def breakdown_spec(model: nn.Module) -> BreakdownSpec:
    """The forward breakdown of the ModelCore ``model``.

    The kind of a layer is its mixer (``kda`` or ``mla``) and its MLP (``moe`` or ``dense``). A tap layer has the
    suffix ``_tap``. A tap layer follows a ``target_layer_ids`` layer of the DFlash2 drafter. It gives the hidden
    state of that layer to the drafter, and this unfuses its first attention-residual mix.

    The segments of a layer, one for each module:

    * MHC: the attention-residual mix, its norm and the block snapshot. The mix kernel also completes a pending MoE
      output, or the ``down_proj`` all-reduce of the dense MLP, of the previous layer.
    * ATTN: KDA, or MLA with DSA. It holds the ``o_proj`` and its all-reduce, where no push chain defers them.
    * MHC: the mix before the MLP. The kernel of the push chain runs the deferred ``o_proj`` and its all-reduce.
    * MOE (the router, the routed and shared experts, and the fused tail with its collectives) or MLP.

    In the sequence-parallel residual stream (``forward_seq_parallel``), COMM holds the all-gather before and the
    reduce-scatter after the attention mixer and the dense MLP. The MoE block runs its own collectives in MOE. In a
    tap layer, the first all-gather is for the tap, and it is in the first MHC.

    The segments of the model:

    * ``embed``: the token embedding.
    * ``final_norm``: the pending output of the last layer, the tap of the drafter, and the final mix and norm.
    * COMM: in the sequence-parallel stream, the all-gather of the final norm.
    * ``lm_head``: the LM head. The drafter also computes its logits with ``llm.logits_processor``, so with the
      DFlash2 worker, ``lm_head`` ends at ``target_logits``.
    * With the DFlash2 worker, three more segments:

      * ``accept``: the target tokens and the verification.
      * ``draft_inputs``: the accepted state, the context of the drafter and its inputs.
      * ``drafter``: the drafter forward and the draft tokens.

    The remaining part of the forward is :data:`FORWARD_END`.
    """
    llm = model.llm
    layers = llm.model.layers
    targets = set()
    if llm.draft_model is not None:
        targets = set(getattr(llm.spec_config, "target_layer_ids", None) or ())
    taps = {
        layer.layer_idx
        for previous, layer in zip(layers, layers[1:])
        if previous.layer_idx in targets
    }
    kinds = {
        layer.layer_idx: ("kda" if layer.is_kda else "mla")
        + ("_moe" if layer.is_moe else "_dense")
        + ("_tap" if layer.layer_idx in taps else "")
        for layer in layers
    }
    seq_parallel = "layer.forward_seq_parallel"
    moe_seq_parallel = "layer.block_sparse_moe.forward_seq_parallel"
    text_layers = "model.llm.model._forward_layers"
    text_seq_parallel = "model.llm.model._forward_seq_parallel"
    layer_marks = [
        Mark("layer.linear_attn", ENTRY, ATTN),
        Mark("layer.self_attn", ENTRY, ATTN),
        Mark("layer.linear_attn", EXIT, MHC, outside=seq_parallel),
        Mark("layer.self_attn", EXIT, MHC, outside=seq_parallel),
        Mark("layer.block_sparse_moe.forward_pending", ENTRY, MOE),
        Mark("layer.block_sparse_moe", ENTRY, MOE),
        Mark("layer.mlp.low_m_forward", ENTRY, MLP),
        Mark(
            "module._SeqParallelRows.gather",
            ENTRY,
            COMM,
            within=seq_parallel,
            outside=moe_seq_parallel,
            when=lambda context: context.count > 0 or context.layer_kwargs.get("capture") is None,
        ),
        Mark("layer.linear_attn", EXIT, COMM, within=seq_parallel),
        Mark("layer.self_attn", EXIT, COMM, within=seq_parallel),
        Mark(
            "module._SeqParallelRows.reduce_scatter",
            EXIT,
            MHC,
            within=seq_parallel,
            when=lambda context: context.count == 0,
        ),
        Mark(moe_seq_parallel, ENTRY, MOE),
        Mark("layer.mlp", ENTRY, MLP, within=seq_parallel),
        # A dense MLP that a subgroup of the TP ranks shards returns its rows without a reduce-scatter.
        Mark(
            "layer.mlp",
            EXIT,
            COMM,
            within=seq_parallel,
            when=lambda context: context.layer.mlp_tp_size == context.layer.tp_size,
        ),
    ]
    model_marks = [
        Mark(text_layers, ENTRY, "final_norm"),
        Mark(text_layers, EXIT, "lm_head"),
        Mark(text_seq_parallel, ENTRY, "final_norm"),
        Mark("module._apply_attn_res_and_rmsnorm", EXIT, COMM, within=text_seq_parallel),
        Mark(text_seq_parallel, EXIT, "lm_head"),
    ]
    model_segments = ["embed", "final_norm", "lm_head"]
    worker = "model.llm.spec_worker"
    if llm.spec_worker is None:
        model_marks.append(Mark("model.llm.logits_processor.forward", EXIT, FORWARD_END))
    else:
        model_marks += [
            Mark(f"{worker}.target_logits", EXIT, "accept"),
            Mark(f"{worker}.sample_and_accept_draft_tokens", EXIT, "draft_inputs"),
            # The fused generation inputs also join the context projection in the drafter inputs.
            Mark(
                f"{worker}._k31_context_join",
                EXIT,
                "drafter",
                outside=f"{worker}.prepare_1st_drafter_inputs",
            ),
            Mark(f"{worker}.write_context_onehot_draft_probs", ENTRY, FORWARD_END),
        ]
        model_segments += ["accept", "draft_inputs", "drafter"]
    return BreakdownSpec(
        layers=list(layers),
        layer_kinds=kinds,
        layer_marks=layer_marks,
        model_marks=model_marks,
        model_segments=model_segments,
        layer_segments=((ATTN,), (MOE, MLP)),
        layer_forwards=("forward", "forward_seq_parallel"),
    )


# ---------------------------------------------------------------------------
# Dummy weights (load_format DUMMY).
# ---------------------------------------------------------------------------


#: The E8M0 byte of each dummy MXFP4 block scale, 2^-7. Random e2m1 codes have an RMS of 2.9. Thus a K-term dot
#: product of a routed expert with unit-scale inputs has a gain of 2.9 * 2^-7 * sqrt(K): 1.4 for K = 3584.
DUMMY_E8M0_SCALE = 120

#: The state-dict names whose values the dummy fill keeps: the calibration scalars, which the generic fill of the
#: engine also keeps.
_DUMMY_KEPT_SUFFIXES = (
    ".input_scale",
    ".inv_input_scale",
    ".kv_scales",
    ".inv_kv_scales",
    ".alpha",
    ".scalar_alpha",
)

#: The tensors of a head-split KDA layer that each rank holds in full. They are the down projection of the low-rank
#: gate and the output norm, which is per head dimension.
_KDA_REPLICATED_CHILDREN = ("f_a_proj", "o_norm")


def initialize_dummy_state(model: nn.Module, *, seed: int) -> None:
    """Give the dummy weights of the ModelCore ``model`` the values and the derived state that the forward needs.

    The tool calls this function after the generic fill of the engine. The function does these steps:

    1. It gives each weight a random value of the scale of a trained checkpoint (:func:`fill_dummy_values`).
    2. It builds the modules that the DFlash2 drafter builds from its checkpoint, from dummy values.
    3. It builds the state that the checkpoint loader builds after the load. This state is the derived decode
       weights of the KDA layers and the packed input projections of the MLA layers.

    The function builds no vision tower. Thus the model serves text only.

    Raises:
        ValueError: The DFlash2 drafter has no ``target_layer_ids``, which set the width of its ``fc``.
    """
    llm = model.llm
    num_params = fill_dummy_values(model, seed)
    draft = llm.draft_model
    if draft is not None:
        layer_ids = getattr(llm.spec_config, "target_layer_ids", None)
        if not layer_ids:
            raise ValueError(
                "Kimi K3.1 dummy weights: the DFlash2 drafter's fc width needs spec_config.target_layer_ids"
            )
        _build_drafter_modules(draft, _dummy_drafter_weights(draft, len(layer_ids), seed))
    num_moe_layers = sum(
        1
        for layer in llm.model.layers
        if getattr(layer, "is_moe", False) and target_weights._has_weights(layer)
    )
    target_weights._finalize_weight_load(llm, num_params, num_moe_layers)


def _split_tensors(model: nn.Module) -> Dict[str, Tuple[str, int]]:
    """The tensors of ``model`` whose ranks hold different parts, by state-dict name.

    Each value is ``(part, row_split)``. ``part`` names the part of this rank. ``row_split`` is the number of parts
    of the input features (the last dimension), or 1 where the parts split the output rows. A tensor that is not in
    the result is replicated.

    * Column-parallel and row-parallel projections (``K31Linear``, the ``Linear`` and ``LMHead`` of the engine): the
      TP rank in the group that splits them.
    * A head-split KDA layer: its TP rank, for each tensor but the :data:`_KDA_REPLICATED_CHILDREN`. Its ``o_proj``
      splits the input features.
    * The per-head tensors of a head-split MLA layer (``k_b_proj_trans``, ``v_b_proj``): its TP rank.
    * Routed experts: the place of this rank in the MoE EP x TP group.
    """
    split: Dict[str, Tuple[str, int]] = {}

    def mark(prefix: str, module: nn.Module, part: int, row_split: int = 1) -> None:
        for name, _ in module.named_parameters(prefix, recurse=False):
            split[name] = (str(part), row_split)
        for name, _ in module.named_buffers(prefix, recurse=False):
            split[name] = (str(part), row_split)

    for prefix, module in model.named_modules(remove_duplicate=False):
        tp_mode = getattr(module, "tp_mode", None)
        mapping = getattr(module, "mapping", None)
        if tp_mode in ("column", "row") and getattr(module, "tp_size", 1) > 1:
            mark(prefix, module, module.tp_rank, module.tp_size if tp_mode == "row" else 1)
        elif getattr(module, "_kda_tp_size", 1) > 1:
            rank, size = module._kda_tp_rank, module._kda_tp_size
            mark(prefix, module, rank)
            for child_name, child in module.named_children():
                if child_name not in _KDA_REPLICATED_CHILDREN:
                    row_split = size if child_name == "o_proj" else 1
                    mark(f"{prefix}.{child_name}", child, rank, row_split)
        elif hasattr(module, "num_heads_tp") and module.num_heads_tp < module.num_heads:
            mark(prefix, module, module.mapping.tp_rank)
        elif hasattr(module, "expert_size_per_partition") and mapping is not None:
            if mapping.moe_ep_size * mapping.moe_tp_size > 1:
                mark(
                    prefix, module, mapping.moe_ep_rank * mapping.moe_tp_size + mapping.moe_tp_rank
                )
    return split


def _fill_dummy_tensor(
    name: str, tensor: torch.Tensor, seed: int, part: Optional[str], row_split: int
) -> None:
    """Fill one tensor as :func:`fill_dummy_values` tells."""
    leaf = name.rsplit(".", 1)[-1]
    key = name if part is None else f"{name}@{part}"
    generator = torch.Generator(device=tensor.device)
    generator.manual_seed(seed * 1_000_003 + zlib.crc32(key.encode()))
    if tensor.dtype == torch.uint8:
        if leaf.endswith("_scale"):
            tensor.fill_(DUMMY_E8M0_SCALE)
        else:
            tensor.random_(0, 256, generator=generator)
    elif not tensor.is_floating_point():
        return
    elif leaf == "A_log":
        tensor.uniform_(1, 16, generator=generator).log_()
    elif leaf == "dt_bias":
        tensor.uniform_(math.log(1e-3), math.log(1e-1), generator=generator)
    elif "_res_proj" in name or leaf.endswith("bias"):
        tensor.zero_()
    elif tensor.dim() <= 1:
        tensor.fill_(1.0)
    else:
        bound = math.sqrt(3.0 / (tensor.shape[-1] * row_split))
        tensor.uniform_(-bound, bound, generator=generator)


def fill_dummy_values(model: nn.Module, seed: int) -> int:
    """Give each weight of ``model`` a seeded random value of the scale of a trained checkpoint, in place.

    With these values, the activations keep unit scale through the layers. The router spreads the tokens over the
    experts, and the scores of the DSA indexer do not tie. The values are these:

    * Packed MXFP4 bytes: uniform over all 256 bytes, because each e2m1 code is finite. Their E8M0 block scales:
      :data:`DUMMY_E8M0_SCALE`.
    * Floating-point matrices ``[..., in]``: uniform with unit gain over the full input, ``U(-sqrt(3 / in), sqrt(3 /
      in))``. For a row-parallel projection, ``in`` counts the parts of all ranks, so the all-reduced sum has unit
      gain.
    * The attention-residual projections and each bias, which includes the score correction of the router: 0. Thus
      the residual mix gives the same weight to each block.
    * Each other vector (the norm weights) and each scalar: 1.
    * KDA ``A_log`` and ``dt_bias``: the ranges that ``K31KdaLayer`` initializes them in.

    Integer tensors and calibration scalars keep their values. The seed of each tensor comes from its name. For a
    tensor that the ranks split (:func:`_split_tensors`), the seed also comes from the part of this rank. Thus each
    rank fills a replicated tensor with the same values, and each part of a split tensor with different values. The
    replicas of one expert on different ranks (EPLB) are different.

    Returns:
        The number of tensors that the function filled.
    """
    split = _split_tensors(model)
    filled = 0
    with torch.no_grad():
        for name, tensor in model.state_dict().items():
            if not name.endswith(_DUMMY_KEPT_SUFFIXES):
                _fill_dummy_tensor(name, tensor, seed, *split.get(name, (None, 1)))
                filled += 1
    return filled


def _dummy_drafter_weights(
    draft: nn.Module, num_captured_layers: int, seed: int
) -> Dict[str, torch.Tensor]:
    """Dummy values of the checkpoint tensors that the DFlash2 drafter ``draft`` builds its modules from.

    The values are unit-gain matrices, a unit ``hidden_norm``, and block convolutions whose base kernel passes each
    position through: 1 at the first tap. ``fc`` reads the hidden states of ``num_captured_layers`` target layers.
    Each rank builds the same values.
    """
    hidden = draft.config.hidden_size
    taps = draft._dflash2_conv_taps
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def unit_gain(*shape: int) -> torch.Tensor:
        bound = math.sqrt(3.0 / shape[-1])
        values = torch.empty(shape, dtype=torch.bfloat16, device="cuda")
        return values.uniform_(-bound, bound, generator=generator)

    weights = {
        "fc.weight": unit_gain(hidden, hidden * num_captured_layers),
        "hidden_norm.weight": torch.ones(hidden, dtype=torch.bfloat16, device="cuda"),
    }
    if draft.context_kv_only:
        return weights
    base_kernel = torch.zeros(2, taps, hidden, dtype=torch.bfloat16, device="cuda")
    base_kernel[:, 0] = 1
    projection_rows = 2 * taps * (hidden // draft._dflash2_conv_group_size)
    for layer_idx in range(len(draft.model.layers)):
        for name in ("attention_conv", "mlp_conv"):
            prefix = f"layers.{layer_idx}.{name}."
            weights[prefix + "base_kernel"] = base_kernel.clone()
            weights[prefix + "kernel_projection.weight"] = unit_gain(projection_rows, hidden)
    rank, vocab = draft._dflash2_selector_rank, draft.config.vocab_size
    weights["candidate_selector.predecessor_codebook"] = unit_gain(vocab, rank)
    weights["candidate_selector.successor_codebook"] = unit_gain(vocab, rank)
    weights["candidate_selector.hidden_projection.weight"] = unit_gain(rank, hidden)
    return weights


def _build_drafter_modules(draft: nn.Module, weights: Dict[str, torch.Tensor]) -> None:
    """Build the modules of the DFlash2 drafter ``draft`` beside its backbone from ``weights``.

    The drafter loads ``weights`` with its own ``load_weights``, as it loads its checkpoint. The backbone keeps the
    dummy values of :func:`fill_dummy_values`, so the load does not copy the backbone weights.
    """
    draft._load_backbone_weights = lambda weights, device: None
    try:
        draft.load_weights(weights)
    finally:
        del draft._load_backbone_weights
