# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight loading for the Kimi K3 text model, `KimiLinearForCausalLM`.

`KimiLinearForCausalLM` inherits the methods of `KimiK3WeightLoaderMixin`.
``modeling_kimi_linear.py`` keeps the model structure and the forward pass,
and this file keeps the code that turns checkpoint tensors into the model's
parameters:

- `KimiK3WeightLoaderMixin.load_weights()` gets the checkpoint tensors from
  `ModelLoader`. It plans the checkpoint name of each parameter
  (`checkpoint_name_plan()`), checks that no key is missing, then loads the
  non-expert ("trunk") parameters, the FP8 attention projections and the
  routed-expert slices of this rank, and ends with `_finalize_weight_load()`.
- `KimiK3WeightLoaderMixin.plan_model_streamer_load()` is used instead with
  ``checkpoint_io_policy="model_streamer"``. It tells the streaming code
  which tensors this rank needs and how to load them, with the same helpers
  as `load_weights()`.
- The module functions convert checkpoint layouts during the load, for
  example FP8 block-scale pairs (`_checkpoint_fp8_pair()`), head-major
  tensor-parallel shards (`_shard_head_major_param()`) and the fused gate/up
  projection (`_gate_up_ckpt_keys()`).
- `_K3ExpertCkptSpec` describes one routed-expert checkpoint layout: its
  tensor names, its per-expert load function and other load details.
  `KimiK3MoERuntime` picks the layout of its layer with
  `_k3_expert_ckpt_spec()` and keeps it as `moe.expert_ckpt_spec`.
- `_finalize_weight_load()` finishes the per-layer state that the forward
  pass needs, so every load path must call it. For example, it builds the
  fused KDA projection and convolution weights, and it puts the FP8
  block-scale GEMM module `Fp8BlockScaleWeightReadLinear` of
  ``modules/fp8_block_scale_weight_read_linear.py`` in place of the FP8
  attention projections of the checkpoint. Optionally, it also converts BF16 MoE-layer MLP
  projections to that module (`_convert_moe_mlps_to_fp8_weight_read()`).
"""

from __future__ import annotations

import functools
import gc
import json
import math
import os
import re
import threading
import weakref
from collections.abc import Collection
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Dict, Iterator, List, NamedTuple, Optional, Set, Tuple

import torch
from torch import nn

from ..._utils import is_sm_100f
from ...logger import logger
from ...models.modeling_utils import QuantAlgo
from ..modules import fp8_block_scale_weight_read_linear
from ..modules.fp8_block_scale_weight_read_linear import Fp8BlockScaleWeightReadLinear
from ..modules.gated_mlp import GatedMLP
from ..modules.kimi_kda import KimiKDALinearAttention
from ..modules.linear import Linear as TrtllmLinear
from ..modules.linear import TensorParallelMode, load_weight_shard
from ..modules.mxfp8_fused_mlp import Mxfp8SharedExpertMLP
from .checkpoints.hf.pinned_safetensors import PinnedSafetensorsFile
from .checkpoints.model_streamer.model_loading import ModelStreamerPlan
from .modeling_utils import run_concurrently

if TYPE_CHECKING:
    from ...mapping import Mapping
    from ..model_config import ModelConfig
    from ..modules.embedding import LMHead
    from .modeling_kimi_linear import KimiK3MoERuntime, KimiLinearModel


# MLA parameters that the load derives from ``kv_b_proj``
# (``_load_mla_fp8_kv_b()`` and the BF16 KV-B path of ``_trunk_param_loader()``).
# They have no checkpoint key, so ``_trunk_parameters()`` skips them.
_KIMI_K3_MLA_DERIVED_PARAM_SUFFIXES = (
    ".self_attn.mixer.k_b_proj_trans",
    ".self_attn.mixer.v_b_proj",
    ".self_attn.mixer.k_b_proj_trans_scale",
    ".self_attn.mixer.v_b_proj_scale",
    ".self_attn.mixer.k_b_proj_trans_dequant",
    ".self_attn.mixer.v_b_proj_dequant",
)

# Set this env var to 1 to run the shared experts with packed MXFP8 weights.
# This needs SM107 and the CuTe DSL Rubin package. For a large batch outside
# torch.compile, one fused kernel computes the whole shared-expert MLP:
# gate_up_proj, the activation and down_proj. For other batches, one MXFP8
# GEMM computes gate_up_proj and a second MXFP8 GEMM computes down_proj.
# MXFP8 works only when each rank holds the whole shared expert, for example
# under attention DP. It does not work when tensor parallelism splits the
# shared expert across ranks. If a shared expert cannot run MXFP8, it keeps
# its current module.
_KIMI_K3_MXFP8_SHARED_EXPERT_ENV = "KIMI_K3_MXFP8_SHARED_EXPERT"


def _has_weights(module: nn.Module) -> bool:
    """False once ``modeling_utils.remove_weights()`` has stripped a module.

    Post-load finalization walks every decoder layer, so it must skip layers
    whose parameters were dropped — the layer-wise benchmarks keep only the
    profiled slice resident.
    """
    return not getattr(module, "_weights_removed", False)


def _convert_shared_experts_to_mxfp8(model: nn.Module) -> Tuple[int, Dict[str, int]]:
    """Swap each loaded shared-expert GatedMLP for its SM107 MXFP8 module and
    free its BF16 weights.

    Returns the number of experts converted and, for the rest, how many each
    unmet condition kept.
    """
    converted = 0
    kept: Dict[str, int] = {}
    for layer in model.layers:
        if not _has_weights(layer):
            continue
        moe = getattr(layer, "block_sparse_moe", None)
        shared = getattr(moe, "shared_experts", None)
        if moe is None or not isinstance(shared, GatedMLP):
            continue
        reason = Mxfp8SharedExpertMLP.unsupported_reason(shared)
        if reason is not None:
            kept[reason] = kept.get(reason, 0) + 1
            continue
        moe.shared_experts = Mxfp8SharedExpertMLP(shared)
        for projection in (shared.gate_up_proj, shared.down_proj):
            projection.weight.data = projection.weight.data.new_empty(0)
        converted += 1
    if converted:
        gc.collect()
        torch.cuda.empty_cache()
    return converted, kept


# ---------------------------------------------------------------------------
# Dense / shared-expert MLP: fused [gate | up] layout (``GatedMLP``).
#
# The HF checkpoint stores separate ``gate_proj`` / ``up_proj`` tensors;
# ``load_weights`` row-concatenates them into ``gate_up_proj`` (see
# ``_gate_up_ckpt_keys``), replacing two GEMMs + torch.cat with one GEMM.
# ---------------------------------------------------------------------------


_GATE_UP_FUSED_SUFFIX = ".gate_up_proj.weight"
# Matches routed-expert tensor names and captures the layer index, e.g.
# "language_model.model.layers.3.block_sparse_moe.experts.17.w1.weight" -> "3".
# Shared experts ("...block_sparse_moe.shared_experts...") do not match.
# `plan_model_streamer_load()` uses it to put a few MoE layers in each batch.
_ROUTED_EXPERT_KEY_RE = re.compile(r"\.layers\.(\d+)\.block_sparse_moe\.experts\.\d+\.")
# Number of MoE layers whose routed experts are streamed in one Model Streamer
# batch. Some MoE backends keep a layer's experts in a staging buffer until the
# layer's last expert arrives, and the tensors of a batch arrive in any order,
# so every layer of a batch can be staged at once. A larger value means fewer
# batches but more staged memory, so a higher OOM risk.
_EXPERT_LAYERS_PER_BATCH = 4


def _gate_up_ckpt_keys(fused_key: str) -> Tuple[str, str]:
    """Checkpoint ``(gate_proj, up_proj)`` keys whose row-concat loads the
    fused ``gate_up_proj`` parameter named by ``fused_key``."""
    return (
        fused_key.replace(_GATE_UP_FUSED_SUFFIX, ".gate_proj.weight"),
        fused_key.replace(_GATE_UP_FUSED_SUFFIX, ".up_proj.weight"),
    )


def _attention_ckpt_key(prefix: str, name: str) -> str:
    """Return the checkpoint name of the weight of an attention projection.

    Both attention implementations use ``self_attn`` names in the checkpoint,
    and the checkpoint has no ``mixer`` scope.

    Args:
        prefix: checkpoint name prefix of the text model, e.g. ``"language_model."``
        name: runtime module path from `_attention_fp8_linears()`, e.g.
            ``"model.layers.1.self_attn.mixer.q_b_proj"`` or
            ``"model.layers.0.linear_attn.q_proj"``

    Returns:
        The checkpoint name, e.g. ``"language_model.model.layers.1.self_attn.q_b_proj.weight"``.
    """
    return (
        prefix
        + name.replace(".linear_attn.", ".self_attn.").replace(".self_attn.mixer.", ".self_attn.")
        + ".weight"
    )


def _q_a_ckpt_key(kv_a_key: str) -> str:
    """Return the checkpoint name of the Q-A weight that the runtime fuses with a KV-A weight.

    The runtime fuses Q-A and KV-A of an MLA layer into one weight, but the
    checkpoint stores them separately.
    Example: ``"...self_attn.kv_a_proj_with_mqa.weight"`` -> ``"...self_attn.q_a_proj.weight"``.
    """
    return kv_a_key.replace("kv_a_proj_with_mqa.weight", "q_a_proj.weight")


def _shard_head_major_param(
    name: str,
    src: torch.Tensor,
    param: torch.nn.Parameter,
    *,
    kda_tp_size: int,
    kda_tp_rank: int,
    model_tp_rank: int,
) -> torch.Tensor:
    """TP-shard a KDA ``linear_attn`` or shared-expert / dense-MLP
    ``down_proj`` checkpoint tensor down to this rank's local slice.

    Returns ``src`` unchanged when it already matches ``param`` (replicated or
    single-rank tensors) and for every other name — the caller then routes
    MLA head-shards and the shape-match copy. The actual slicing is delegated
    to :func:`load_weight_shard` so the framework owns the ceil-divide
    semantics.

    - ``.linear_attn.`` names are KDA head-major tensors (``linear_attn``
      exists only on KDA layers): ``o_proj`` shards its input columns (ROW),
      every other projection its output rows (COLUMN), by ``kda_tp_size``.
    - a shared-expert / dense-MLP ``down_proj`` is ROW-sharded on its input
      columns; the fused ``gate_up_proj`` is row-concatenated and returns
      before this helper, so ``down_proj`` is the only half that reaches here.
      The TP factor comes from the checkpoint-vs-param shapes; a subgroup
      smaller than model TP repeats, so the shard index is ``model_tp_rank``
      modulo the parameter's shard count.
    """
    if src.shape == param.shape:
        return src
    if ".linear_attn." in name:
        mode = (
            TensorParallelMode.ROW if name.endswith(".o_proj.weight") else TensorParallelMode.COLUMN
        )
        return load_weight_shard(src, kda_tp_size, kda_tp_rank, mode, device=param.device)
    if name.endswith(".down_proj.weight") and (".shared_experts." in name or ".mlp." in name):
        assert src.shape[1] % param.shape[1] == 0, (
            f"{name}: checkpoint input dim {src.shape[1]} is not "
            f"divisible by param input dim {param.shape[1]}"
        )
        tp = src.shape[1] // param.shape[1]
        return load_weight_shard(
            src, tp, model_tp_rank % tp, TensorParallelMode.ROW, device=param.device
        )
    return src


def _helix_cp_v_b_shard(
    v_weight: torch.Tensor,
    *,
    num_heads_tp_cp: int,
    cp_rank: int,
) -> torch.Tensor:
    """Select this CP rank's ``v_b_proj`` head chunk from a tp-local KV-B split.

    Under Helix context-parallel (cp_size > 1) ``v_b_proj`` holds only this
    rank's 1/cp post-all-to-all head chunk, while ``kv_b_proj`` and
    ``k_b_proj_trans`` keep every tp-local head. When cp_size == 1
    (``num_heads_tp_cp`` equals the full tp-local head count) the tensor is
    returned unchanged. ``v_weight`` is ``[num_heads_tp, v_head_dim,
    kv_lora_rank]``; only its leading head axis is sliced.
    """
    if num_heads_tp_cp != v_weight.shape[0]:
        lo = cp_rank * num_heads_tp_cp
        v_weight = v_weight[lo : lo + num_heads_tp_cp]
    return v_weight


# ---------------------------------------------------------------------------
# Swap projections to the FP8 block-scale weight-read module after loading.
# The module itself, `Fp8BlockScaleWeightReadLinear`, is in
# modules/fp8_block_scale_weight_read_linear.py.
# ---------------------------------------------------------------------------


def _swap_linear_to_fp8_weight_read(
    parent: nn.Module,
    attr: str,
    linear_types: Tuple[type, ...] = (nn.Linear,),
) -> int:
    """Replace ``parent.<attr>`` with an FP8 weight-read module if it is a
    plain linear of one of ``linear_types``; return the number of modules
    converted (0 or 1), so callers can accumulate a conversion count.

    Transfer checkpoint FP8 storage or release the original BF16 storage
    after conversion. The loader's transient parameter map must not retain
    an unused BF16 copy until loading completes.
    """
    child = getattr(parent, attr, None)
    if not isinstance(child, linear_types):
        return 0
    setattr(parent, attr, Fp8BlockScaleWeightReadLinear.from_linear(child))
    child.weight.data = child.weight.data.new_empty(0)
    return 1


def _convert_moe_mlps_to_fp8_weight_read(
    model: nn.Module, include_fused_gate_up: bool = True
) -> int:
    """Swap the replicated MoE-layer MLP projections to an FP8 weight read.

    Targets the shared-expert MLP (gate/up/down), unless it already runs MXFP8,
    and the latent up/down projection on every MoE layer — the bias-free BF16 projections that
    attention data-parallelism re-reads in full each decode step. Attention
    follows checkpoint quantization separately. Routed experts and the dense
    layer-0 MLP are not converted. Returns the number of projections converted.
    """
    count = 0

    for layer in model.layers:
        if not _has_weights(layer):
            continue
        moe = getattr(layer, "block_sparse_moe", None)
        if moe is None:
            continue
        shared = getattr(moe, "shared_experts", None)
        if shared is not None and not isinstance(shared, Mxfp8SharedExpertMLP):
            # GatedMLP fuses gate and up into gate_up_proj; keep the split
            # names too so either MLP layout converts. The fused gate_up read
            # only pays off when attention DP re-reads it per rank per step;
            # under TP the bf16 GEMM overlaps on the aux stream and the FP8
            # quantize+GEMM would serialize onto the critical path.
            shared_attrs = (
                ("gate_proj", "up_proj", "gate_up_proj", "down_proj")
                if include_fused_gate_up
                else ("gate_proj", "up_proj", "down_proj")
            )
            for attr in shared_attrs:
                child = getattr(shared, attr, None)
                if isinstance(child, TrtllmLinear) and child.tp_size != 1:
                    continue
                count += _swap_linear_to_fp8_weight_read(
                    shared, attr, linear_types=(nn.Linear, TrtllmLinear)
                )
        for attr in ("routed_expert_down_proj", "routed_expert_up_proj"):
            count += _swap_linear_to_fp8_weight_read(moe, attr)

    # Return the freed BF16 blocks to the driver so the raw (non-caching-
    # allocator) allocations made during executor creation succeed on the
    # tight DEP16 memory headroom.
    if count:
        gc.collect()
        torch.cuda.empty_cache()
    return count


# ---------------------------------------------------------------------------
# Checkpoint FP8 block-scale pairs and lazy tensors, read during the load.
# ---------------------------------------------------------------------------


_FP8_BLOCK_SCALE_SUFFIX = "_scale"
_FP8_BLOCK = 128


def _fp8_block_scale_key(weight_key: str) -> str:
    return weight_key + _FP8_BLOCK_SCALE_SUFFIX


def _checkpoint_fp8_pair(ckpt_key: str, src: torch.Tensor, weights):
    """``(fp8 weight, fp32 128x128 block scale)`` if this tensor is FP8_PB_WO.

    ``None`` for an ordinary (BF16) checkpoint tensor. Raises when an FP8
    tensor has no companion scale rather than letting the caller fall through
    to a cast that would silently drop it.
    """
    if src.dtype != torch.float8_e4m3fn:
        return None
    scale_key = _fp8_block_scale_key(ckpt_key)
    if scale_key not in weights and scale_key + "_inv" in weights:
        scale_key += "_inv"
    if scale_key not in weights:
        raise KeyError(
            f"Kimi K3: {ckpt_key} is FP8 E4M3 but has no {scale_key} or {scale_key}_inv; refusing "
            "to load it as if it were unquantized."
        )
    scale = _materialize(weights[scale_key]).float()
    # The checkpoint stores the block scale 4-D as
    # [ceil(N/128), 1, ceil(K/128), 1]. Normalize here, once, so every
    # consumer sees the plain 2-D [n_blocks_m, n_blocks_k] that both the
    # dequantization below and deep_gemm's transform_sf_into_required_layout
    # expect -- the latter asserts on rank and gave an unhelpful
    # ``assert sf.dim() == ...`` when handed the raw 4-D tensor.
    if scale.dim() == 4:
        scale = scale.reshape(scale.shape[0], scale.shape[2])
    return src, scale


def _dequantize_fp8_block_scaled(ckpt_key: str, src: torch.Tensor, weights) -> torch.Tensor:
    """Apply checkpoint scales for projections explicitly configured as BF16.

    Checkpoint-native FP8 attention bypasses this loader. This handles an
    excluded projection or another unquantized trunk parameter whose source
    tensor is quantized; casting the codes alone would discard its scales.
    """
    pair = _checkpoint_fp8_pair(ckpt_key, src, weights)
    if pair is None:
        return src
    src, scale = pair
    out = src.to(torch.float32)
    if scale.numel() == 1:
        return (out * scale.reshape(())).to(torch.bfloat16)
    expanded = scale.repeat_interleave(_FP8_BLOCK, dim=0).repeat_interleave(_FP8_BLOCK, dim=1)
    if expanded.shape[0] < out.shape[0] or expanded.shape[1] < out.shape[1]:
        raise ValueError(
            f"Kimi K3: {_fp8_block_scale_key(ckpt_key)} covers "
            f"{tuple(expanded.shape)} but {ckpt_key} is {tuple(out.shape)}."
        )
    return (out * expanded[: out.shape[0], : out.shape[1]]).to(torch.bfloat16)


def _materialize(value) -> torch.Tensor:
    """Materialize a (possibly lazy safetensors slice) weight value."""
    if isinstance(value, torch.Tensor):
        return value
    # ``[:]`` is how a lazy slice is realized, but it is invalid on a 0-dim
    # entry. The NVFP4 checkpoint stores weight_scale_2 / input_scale as
    # scalars, so realize those entries with ``[()]`` instead.
    get_shape = getattr(value, "get_shape", None)
    if get_shape is not None and len(get_shape()) == 0:
        return value[()]
    return value[:]


# ---------------------------------------------------------------------------
# Routed-expert checkpoint layouts.
#
# K3 streams routed experts one at a time (see ``load_weights``), so the tensor
# names, the per-expert loader and the finalization it needs are all decided by
# the checkpoint's routed-expert quantization rather than by the MoE backend.
# Three call sites need that decision — the expected-key plan, the loader, and
# the file grouping — so it lives in one spec instead of three conditionals.
# ---------------------------------------------------------------------------


def _load_packed_mxfp4_expert(
    backend, base, expert_idx, local_slot_id, get_tensor, get_optional_tensor
) -> None:
    del get_optional_tensor  # this layout stores no optional per-expert tensor
    backend.quant_method.load_packed_mxfp4_expert(
        backend,
        global_expert_id=expert_idx,
        local_slot_id=local_slot_id,
        w1_weight=get_tensor(f"{base}.{expert_idx}.w1.weight_packed"),
        w1_weight_scale=get_tensor(f"{base}.{expert_idx}.w1.weight_scale"),
        w2_weight=get_tensor(f"{base}.{expert_idx}.w2.weight_packed"),
        w2_weight_scale=get_tensor(f"{base}.{expert_idx}.w2.weight_scale"),
        w3_weight=get_tensor(f"{base}.{expert_idx}.w3.weight_packed"),
        w3_weight_scale=get_tensor(f"{base}.{expert_idx}.w3.weight_scale"),
    )


def _load_nvfp4_expert(
    backend, base, expert_idx, local_slot_id, get_tensor, get_optional_tensor
) -> None:
    # Only an NVFP4_AWQ / NVFP4_ARC calibration writes a pre-quant scale; a
    # plain NVFP4 checkpoint has none and the pair stays None, which leaves
    # ``fc31_act_scale`` unset exactly as before. Dropping it for a checkpoint
    # that HAS one would be silently wrong -- the activation would be quantized
    # unsmoothed against an input scale calibrated on the smoothed one.
    pre_quant_scales = {
        f"{w}_pre_quant_scale": get_optional_tensor(f"{base}.{expert_idx}.{w}.pre_quant_scale")
        for w in ("w1", "w3")
    }
    backend.quant_method.load_streaming_nvfp4_expert(
        backend,
        global_expert_id=expert_idx,
        local_slot_id=local_slot_id,
        **{
            f"{w}_{kind}": get_tensor(f"{base}.{expert_idx}.{w}.{kind}")
            for w in ("w1", "w2", "w3")
            for kind in ("weight", "weight_scale", "weight_scale_2", "input_scale")
        },
        **pre_quant_scales,
    )


class _K3ExpertCkptSpec(NamedTuple):
    """How one routed-expert quantization is spelled and loaded."""

    # Per-``w{1,2,3}`` checkpoint tensor suffixes this layout stores. Every
    # combination is required: a missing one fails the key plan.
    kinds: Tuple[str, ...]
    loader: Callable[..., None]
    # Set of filled slots the loader maintains, checked after the load.
    loaded_slots_attr: str
    # NVFP4 defers cat/pad/interleave and the alpha computation to
    # ``process_weights_after_loading``; the MXFP4 loaders write through.
    needs_layer_finalize: bool
    # Whole per-expert key suffixes the loader passes through WHEN PRESENT, for
    # a calibration artifact only some checkpoints of this layout carry. Spelled
    # per weight rather than per kind, because they are not stored for every
    # ``w``, and kept out of ``kinds`` because demanding them would reject the
    # checkpoints that have none.
    optional_suffixes: Tuple[str, ...] = ()


_K3_NVFP4_EXPERT_CKPT_SPEC = _K3ExpertCkptSpec(
    kinds=("weight", "weight_scale", "weight_scale_2", "input_scale"),
    loader=_load_nvfp4_expert,
    loaded_slots_attr="_streamed_expert_slots",
    needs_layer_finalize=True,
    optional_suffixes=("w1.pre_quant_scale", "w3.pre_quant_scale"),
)

_K3_EXPERT_CKPT_SPECS = {
    QuantAlgo.W4A8_MXFP4_MXFP8: _K3ExpertCkptSpec(
        kinds=("weight_packed", "weight_scale"),
        loader=_load_packed_mxfp4_expert,
        loaded_slots_attr="_packed_mxfp4_loaded_slots",
        needs_layer_finalize=False,
    ),
    QuantAlgo.NVFP4: _K3_NVFP4_EXPERT_CKPT_SPEC,
    # The two NVFP4 calibration recipes store plain NVFP4 expert weights plus
    # the per-channel pre-quant scale above, so they share one layout; the MoE
    # quantization method folds them onto the NVFP4 pipeline as well.
    QuantAlgo.NVFP4_AWQ: _K3_NVFP4_EXPERT_CKPT_SPEC,
    QuantAlgo.NVFP4_ARC: _K3_NVFP4_EXPERT_CKPT_SPEC,
}


def _k3_expert_ckpt_spec(quant_algo: Optional[QuantAlgo]) -> _K3ExpertCkptSpec:
    spec = _K3_EXPERT_CKPT_SPECS.get(quant_algo)
    if spec is None:
        raise NotImplementedError(
            f"Kimi K3 routed experts are quantized as {quant_algo}, for which "
            "no per-expert checkpoint layout is known. Supported: "
            f"{sorted(a.name for a in _K3_EXPERT_CKPT_SPECS)}."
        )
    return spec


# ---------------------------------------------------------------------------
# Loading routed experts into the slots of their MoE backend. The regular load
# (`_load_expert_slices()`) and the Model Streamer load (`plan_model_streamer_load()`)
# both load every routed expert with these functions, so they follow the same
# per-layer steps.
# ---------------------------------------------------------------------------


@dataclass
class _ExpertLoadState:
    """MoE backends whose layer staging is prepared or finalized during one load.

    Holds ``id()`` of each backend. `_load_expert_slices()` loads experts from
    several threads, so ``lock`` guards both sets.
    """

    prepared_backend_ids: set[int] = field(default_factory=set)
    finalized_backend_ids: set[int] = field(default_factory=set)
    lock: threading.Lock = field(default_factory=threading.Lock)


def _load_expert_into_slot(
    state: _ExpertLoadState,
    moe: KimiK3MoERuntime,
    base: str,
    slot: int,
    expert_idx: int,
    get_tensor: Callable[[str], torch.Tensor],
    get_optional_tensor: Callable[[str], Optional[torch.Tensor]],
) -> None:
    """Load one routed expert into its slot of the layer's MoE backend.

    A layout whose per-expert loader only stages its input
    (``needs_layer_finalize``) needs two more steps per layer: the first expert
    of a layer prepares the layer's staging buffers, and the expert that fills
    the last slot finalizes the layer. Nothing else on the load path calls
    ``process_weights_after_loading()`` for these layers.

    Args:
        state: the prepared and finalized layers of this load
        moe: MoE runtime of the layer
        base: checkpoint name prefix of the layer's experts, e.g.
            ``"model.layers.3.block_sparse_moe.experts"``
        slot: local slot of the expert in the backend
        expert_idx: global index of the expert in the checkpoint
        get_tensor: returns the checkpoint tensor of a name
        get_optional_tensor: returns the checkpoint tensor of a name, or None if
            the checkpoint does not store it
    """
    spec = moe.expert_ckpt_spec
    backend = moe.routed_experts.backend
    backend_id = id(backend)
    # Prepare a layer's streaming state on its FIRST expert, not up front.
    #
    # Preparing every layer before the load starts is what OOM-ed the
    # MegaMoE CuteDSL backend: it keeps its raw NVFP4 source params as
    # 0-element placeholders and rematerializes them at full shape here,
    # so preparing all 92 layers held 92 layers of raw weights at once
    # instead of the handful actually being filled. Cutlass did not care
    # because its parameters are allocated either way.
    #
    # Bounded lazily instead. The paired shrink already happens per layer
    # in process_weights_after_loading, so the live set is whatever is
    # genuinely in flight -- measured at 1 layer per shard file for this
    # checkpoint (its rank-local experts are 1:1 with files), so ~4 with
    # 4 loader threads. Correctness does not depend on that layout
    # though; a checkpoint that split a layer across files would only
    # raise the peak, not break this.
    #
    # The membership add happens AFTER preparing, so the lock-free fast
    # path can only ever be stale in the safe direction.
    if spec.needs_layer_finalize and backend_id not in state.prepared_backend_ids:
        with state.lock:
            if backend_id not in state.prepared_backend_ids:
                backend.quant_method.prepare_streaming_expert_load(backend)
                state.prepared_backend_ids.add(backend_id)

    spec.loader(backend, base, expert_idx, slot, get_tensor, get_optional_tensor)

    if not spec.needs_layer_finalize:
        return
    # Which thread completes a layer is a race, so the completion test and the
    # "already finalized" bookkeeping are one critical section.
    with state.lock:
        if len(getattr(backend, spec.loaded_slots_attr, ())) != backend.expert_size_per_partition:
            return
        if backend_id in state.finalized_backend_ids:
            return
        state.finalized_backend_ids.add(backend_id)
    # Computes the alphas, interleaves the w2 scales, and (MegaMoE)
    # packs into the mega buffers and shrinks the raw source params
    # back to placeholders. Paired with the preparation above, that
    # pairing is what bounds the per-layer footprint. The per-expert
    # drain inside load_streaming_nvfp4_expert separately bounds the
    # Cutlass w3_w1 staging, which is per expert rather than per layer.
    backend.process_weights_after_loading()


def _check_expert_slots(
    state: _ExpertLoadState, expert_jobs: List[Tuple[int, KimiK3MoERuntime, str]]
) -> None:
    """Check that the load filled every expert slot and finalized every staged layer.

    Called once after all routed experts loaded. Then clears the
    ``_weights_transformed`` flag of each MoE backend.

    Args:
        state: the prepared and finalized layers of this load
        expert_jobs: ``(layer index, MoE runtime, checkpoint name prefix)`` of
            every MoE layer, from `checkpoint_name_plan()`

    Raises:
        RuntimeError: a slot is empty, or a staged layer was never finalized.
    """
    for layer_idx, moe, _ in expert_jobs:
        spec = moe.expert_ckpt_spec
        backend = moe.routed_experts.backend
        loaded_slots = getattr(backend, spec.loaded_slots_attr, set())
        expected_slots = set(range(backend.expert_size_per_partition))
        if loaded_slots != expected_slots:
            missing_slots = sorted(expected_slots - loaded_slots)
            raise RuntimeError(
                f"Kimi K3 load: MoE layer {layer_idx} did not fill "
                f"{len(missing_slots)} of its {len(expected_slots)} expert slots; "
                f"missing slots {missing_slots[:10]}."
            )
        if (
            spec.needs_layer_finalize
            and expected_slots
            and id(backend) not in state.finalized_backend_ids
        ):
            # Unreachable via _load_expert_into_slot() (the last slot
            # finalizes), so reaching it means the two bookkeeping paths
            # disagree. Guarded on expected_slots because a layer that owns no
            # local slots is never prepared and so is legitimately never
            # finalized.
            raise RuntimeError(
                f"Kimi K3 load: MoE layer {layer_idx} filled every expert slot "
                "but was never finalized."
            )
        backend._weights_transformed = False


class KimiK3WeightLoaderMixin:
    """Weight-loading methods of `KimiLinearForCausalLM`.

    This is a base class that does not have ``__init__()``.
    It provides only weight loading related functions so the main Kimi K3
    class `KimiLinearForCausalLM` in ``modeling_kimi_linear.py`` is focused
    on inference implementation.

    The weight loading methods read the model's attributes defined
    in `KimiLinearForCausalLM`, such as ``self.model`` and
    ``self.model_config``, so the methods work only as a base class of
    `KimiLinearForCausalLM`. The annotations below declare the model
    attributes that the methods read. This mixin must come before
    `SpecDecOneEngineForCausalLM` in the bases of `KimiLinearForCausalLM`,
    so that its `load_weights()` replaces the one of
    `SpecDecOneEngineForCausalLM`."""

    model: KimiLinearModel
    model_config: ModelConfig
    lm_head: LMHead
    _repurposed_tp_mapping: Optional[Mapping]
    _fp8_weight_read_moe_mlp: bool
    _mxfp8_shared_expert: bool
    parameters: Callable[..., Iterator[nn.Parameter]]
    named_parameters: Callable[..., Iterator[Tuple[str, nn.Parameter]]]

    # ------------------------------------------------------------------
    # Weight loading (streams the 1.5TB checkpoint; only the rank-local
    # expert slice of each MoE layer is kept: whole experts under MoE EP,
    # the intra-expert intermediate shard of ALL experts under MoE TP —
    # in the TP case every expert tensor is read and sliced, so expect a
    # correspondingly longer load).
    # ------------------------------------------------------------------

    def _attention_fp8_linears(self) -> list[tuple[str, TrtllmLinear, nn.Module]]:
        """Collect checkpoint-backed FP8 attention projections for weight loading.

        The loader uses this list to enumerate required weight/scale keys, exclude
        these parameters from ordinary trunk loading, and load FP8 codes and scales
        together. Derived QKVG fusion is excluded because it is built after loading.

        Returns:
            Tuples of runtime module path, linear, and owning attention module.
        """
        projections = []
        for index, layer in enumerate(self.model.layers):
            if not _has_weights(layer):
                continue
            if layer.is_kda:
                attention = layer.linear_attn
                scope = f"model.layers.{index}.linear_attn"
            else:
                attention = layer.self_attn.mixer
                scope = f"model.layers.{index}.self_attn.mixer"
            for attr, module in attention.named_children():
                if attr == "qkvg_proj":
                    # Decode fusion is derived from separately loaded checkpoint projections.
                    continue
                if isinstance(module, TrtllmLinear) and module.has_fp8_block_scales:
                    projections.append((f"{scope}.{attr}", module, attention))
        return projections

    def _load_attention_fp8(
        self,
        weights: dict[str, torch.Tensor],
        prefix: str,
        projections: list[tuple[str, TrtllmLinear, nn.Module]],
    ) -> int:
        """Load checkpoint FP8 codes/scales without a BF16 projection intermediate.

        Args:
            weights: checkpoint tensors by name
            prefix: checkpoint name prefix of the text model, e.g. ``"language_model."``
            projections: the projections to load, as `_attention_fp8_linears()` returns them

        Returns:
            The number of projections loaded.
        """
        for name, linear, attention in projections:
            key = _attention_ckpt_key(prefix, name)
            attr = name.rsplit(".", 1)[1]
            if attr == "kv_a_proj_with_mqa" and attention.fuse_qkv_a_proj:
                # The runtime fuses Q-A/KV-A, but the checkpoint stores them separately.
                # Construction checks that the fusion boundary aligns with FP8 blocks.
                q_key = _q_a_ckpt_key(key)
                pairs = []
                for part_key, rows in (
                    (q_key, attention.q_lora_rank),
                    (key, attention.kv_lora_rank + attention.qk_rope_head_dim),
                ):
                    part = _materialize(weights[part_key])
                    pair = _checkpoint_fp8_pair(part_key, part, weights)
                    if pair is None:
                        raise ValueError(
                            f"{part_key}: quant config declares FP8 but tensor is not E4M3"
                        )
                    codes, scales = pair
                    expected = (rows, attention.hidden_size)
                    if tuple(codes.shape) != expected:
                        raise ValueError(
                            f"{part_key}: checkpoint shape {tuple(codes.shape)} != {expected}"
                        )
                    if tuple(scales.shape) != tuple(math.ceil(d / _FP8_BLOCK) for d in expected):
                        raise ValueError(f"{part_key}: scale shape does not cover {expected}")
                    pairs.append(pair)
                linear.load_weights(
                    [
                        {
                            "weight": torch.cat([pair[0] for pair in pairs], dim=0),
                            "weight_scale": torch.cat([pair[1] for pair in pairs], dim=0),
                        }
                    ]
                )
                continue
            source = weights[key]
            shape = (
                tuple(source.shape)
                if isinstance(source, torch.Tensor)
                else tuple(source.get_shape())
            )
            local_shape = (linear.out_features, linear.in_features)
            scale_slice = None
            if isinstance(attention, KimiKDALinearAttention):
                # KDA linears already have rank-local dimensions. Slice the lazy source
                # before materializing it, and apply the same shard to its block scales.
                split_dim = 1 if attr == "o_proj" else 0
                tp_size = attention._kda_tp_size
                tp_rank = attention._kda_tp_rank
                expected_shape = list(local_shape)
                expected_shape[split_dim] *= tp_size
                if shape != tuple(expected_shape):
                    raise ValueError(f"{key}: checkpoint shape {shape} != {tuple(expected_shape)}")
                if tp_size > 1:
                    width = local_shape[split_dim]
                    start, end = tp_rank * width, (tp_rank + 1) * width
                    if start % _FP8_BLOCK or end % _FP8_BLOCK:
                        raise ValueError(f"{key}: TP slice [{start}:{end}] is not block-aligned")
                    indices = [slice(None), slice(None)]
                    indices[split_dim] = slice(start, end)
                    source = source[tuple(indices)]
                    scale_indices = [slice(None), slice(None)]
                    scale_indices[split_dim] = slice(
                        start // _FP8_BLOCK, math.ceil(end / _FP8_BLOCK)
                    )
                    scale_slice = tuple(scale_indices)
            pair = _checkpoint_fp8_pair(key, _materialize(source), weights)
            if pair is None:
                raise ValueError(
                    f"{key}: quant config declares FP8 but checkpoint tensor is not E4M3"
                )
            weight, scale = pair
            full_scale_shape = tuple(math.ceil(dim / _FP8_BLOCK) for dim in shape)
            if tuple(scale.shape) != full_scale_shape:
                raise ValueError(f"{key}: scale shape {tuple(scale.shape)} != {full_scale_shape}")
            if scale_slice is not None:
                scale = scale[scale_slice]
            if isinstance(attention, KimiKDALinearAttention):
                if tuple(scale.shape) != tuple(math.ceil(dim / _FP8_BLOCK) for dim in local_shape):
                    raise ValueError(f"{key}: scale shard does not cover local shape {local_shape}")
                linear.load_weights([{"weight": weight, "weight_scale": scale}])
            elif attr == "kv_b_proj":
                # KV-B also supplies decode absorption weights; reorder codes and scales
                # together and retain raw FP8 copies for the absorption kernels.
                self._load_mla_fp8_kv_b(attention, weight, scale)
            else:
                # Other MLA projections delegate TP sharding to the common Linear loader.
                expected_shape = list(local_shape)
                if linear.tp_mode is not None:
                    split_dim = 0 if linear.tp_mode == TensorParallelMode.COLUMN else 1
                    expected_shape[split_dim] *= linear.tp_size
                if shape != tuple(expected_shape):
                    raise ValueError(f"{key}: checkpoint shape {shape} != {tuple(expected_shape)}")
                linear.load_weights([{"weight": weight, "weight_scale": scale}])
        return len(projections)

    @staticmethod
    def _load_mla_fp8_kv_b(attention: nn.Module, weight: torch.Tensor, scale: torch.Tensor) -> None:
        """Reorder checkpoint KV-B heads and their scale grid together."""
        linear = attention.kv_b_proj
        h, n, v, k = (
            attention.num_heads_tp,
            attention.qk_nope_head_dim,
            attention.v_head_dim,
            attention.kv_lora_rank,
        )
        if any(dim % _FP8_BLOCK for dim in (n, v, k)):
            raise ValueError(
                "Kimi MLA FP8 absorption requires block-aligned head and latent dimensions"
            )
        expected_shape = (h * linear.tp_size * (n + v), k)
        if tuple(weight.shape) != expected_shape:
            raise ValueError(f"Kimi MLA KV-B shape {tuple(weight.shape)} != {expected_shape}")
        device = linear.weight.device
        local = linear.load_shard(weight, device=device).reshape(h, n + v, k)
        local_scale = linear.load_shard(scale, scale_span=_FP8_BLOCK, device=device).reshape(
            h, (n + v) // _FP8_BLOCK, k // _FP8_BLOCK
        )
        key_weight, value_weight = local.split((n, v), dim=1)
        key_scale, value_scale = local_scale.split((n // _FP8_BLOCK, v // _FP8_BLOCK), dim=1)
        linear.weight.data.copy_(
            torch.cat((key_weight.reshape(h * n, k), value_weight.reshape(h * v, k)))
        )
        linear.weight_scale.data.copy_(
            torch.cat((key_scale.flatten(0, 1), value_scale.flatten(0, 1)))
        )
        attention.k_b_proj_trans.data.copy_(key_weight.transpose(1, 2))
        attention.k_b_proj_trans_scale.data.copy_(key_scale.transpose(1, 2))
        value_weight = _helix_cp_v_b_shard(
            value_weight,
            num_heads_tp_cp=attention.num_heads_tp_cp,
            cp_rank=attention.mapping.cp_rank,
        )
        value_scale = _helix_cp_v_b_shard(
            value_scale,
            num_heads_tp_cp=attention.num_heads_tp_cp,
            cp_rank=attention.mapping.cp_rank,
        )
        # Absorption must keep raw checkpoint codes independent of Linear's
        # backend-specific weight transformations.
        attention.v_b_proj = nn.Parameter(value_weight.clone().contiguous(), requires_grad=False)
        attention.v_b_proj_scale.data.copy_(value_scale)
        for target, codes, scales in (
            (
                attention.k_b_proj_trans_dequant,
                key_weight.transpose(1, 2),
                key_scale.transpose(1, 2),
            ),
            (attention.v_b_proj_dequant, value_weight, value_scale),
        ):
            if target is not None:
                expanded = scales.repeat_interleave(_FP8_BLOCK, -2).repeat_interleave(
                    _FP8_BLOCK, -1
                )
                target.data.copy_((codes.float() * expanded).to(target.dtype))
        linear.process_weights_after_loading()

    def _trunk_parameters(self) -> Dict[str, torch.nn.Parameter]:
        """Named parameters of the trunk only. Spec-dec draft modules
        (e.g. the DFlash drafter attached by SpecDecOneEngineForCausalLM)
        live in a separate checkpoint loaded by
        ModelLoader.load_draft_weights, not in the target checkpoint. MLA
        K/V absorb Parameters are derived by the KV-B loader and are likewise
        excluded from checkpoint jobs."""
        fp8_prefixes = tuple(name + "." for name, _, _ in self._attention_fp8_linears())
        return {
            name: param
            for name, param in self.named_parameters()
            if not name.startswith("draft_model.")
            and not name.startswith(fp8_prefixes)
            and ".linear_attn.qkvg_proj." not in name
            and not name.endswith(_KIMI_K3_MLA_DERIVED_PARAM_SUFFIXES)
        }

    def checkpoint_name_plan(
        self, prefix: str
    ) -> Tuple[Dict[str, str], Set[str], List[Tuple[int, KimiK3MoERuntime, str]]]:
        """Return ``(name_map, expected_keys, expert_jobs)``.

        ``name_map`` maps every model parameter name to its checkpoint key
        (for fused ``gate_up_proj`` parameters the mapped key is virtual;
        the two real per-half keys come from ``_gate_up_ckpt_keys``);
        ``expected_keys`` additionally covers the rank-local per-expert MXFP4
        tensors; ``expert_jobs`` lists ``(layer_idx, moe_module, key_base)``
        for backend-owned expert slots. Exposed separately so the weight-name
        mapping can be dry-run without touching any tensor data.
        """
        params = self._trunk_parameters()
        expected_keys = set()
        name_map: Dict[str, str] = {}
        for name in params:
            # ConfigurableMoE's backend owns already-packed runtime weights,
            # generated zero biases, and SiTU constants. They do not have
            # one-to-one checkpoint parameter names.
            if ".routed_experts.backend." in name:
                continue
            if name == "lm_head.weight":
                ckpt_key = prefix + "lm_head.weight"
            else:
                if ".linear_attn." in name:
                    ckpt_key = prefix + name.replace(".linear_attn.", ".self_attn.")
                else:
                    # MLA retains its runtime/mixer hierarchy; the checkpoint
                    # has no intermediate ``mixer`` scope.
                    ckpt_key = prefix + name.replace(".self_attn.mixer.", ".self_attn.")
            name_map[name] = ckpt_key
            if name.endswith(_GATE_UP_FUSED_SUFFIX):
                # Fused [gate | up] MLP layout (dense mlp / shared_experts):
                # the checkpoint stores two separate tensors.
                expected_keys.update(_gate_up_ckpt_keys(ckpt_key))
            else:
                expected_keys.add(ckpt_key)

        # Backend-owned expert slots (per-expert checkpoint tensors; the
        # rank-local id range — an EP slice of whole experts, or ALL experts
        # when the routed MoE is TP-sharded (moe_ep=1 -> ids 0..num_experts)).
        expert_jobs = []
        for layer_idx, layer in enumerate(self.model.layers):
            if not getattr(layer, "is_moe", False) or not _has_weights(layer):
                continue
            moe = layer.block_sparse_moe
            base = f"{prefix}model.layers.{layer_idx}.block_sparse_moe.experts"
            # Required suffixes only: ``optional_suffixes`` are per-checkpoint
            # (an AWQ pre-quant scale), and demanding them here would reject
            # every checkpoint of the same layout that does not carry them.
            # Unmatched expert keys only warn, and this validator already
            # exempts expert keys from that, so the present ones stay quiet.
            kinds = moe.expert_ckpt_spec.kinds
            for expert_idx in moe.local_expert_ids:
                for w in ("w1", "w2", "w3"):
                    for kind in kinds:
                        expected_keys.add(f"{base}.{expert_idx}.{w}.{kind}")
            expert_jobs.append((layer_idx, moe, base))
        for name, _, _ in self._attention_fp8_linears():
            key = _attention_ckpt_key(prefix, name)
            expected_keys.update((key, _fp8_block_scale_key(key)))
        for index, layer in enumerate(self.model.layers):
            if getattr(layer, "is_kda", True) or not _has_weights(layer):
                continue
            attention = layer.self_attn.mixer
            if getattr(attention, "fuse_qkv_a_proj", False):
                key = f"{prefix}model.layers.{index}.self_attn.q_a_proj.weight"
                expected_keys.add(key)
                if attention.kv_a_proj_with_mqa.has_fp8_block_scales:
                    expected_keys.add(_fp8_block_scale_key(key))
        return name_map, expected_keys, expert_jobs

    def load_weights(self, weights: Dict[str, torch.Tensor]) -> None:
        if getattr(self.model, "_dense_dwdp_active", False):
            # The dense weights are views of staging slots that several layers share: a load
            # would write into them, and the next gather overwrites that from the row store.
            raise RuntimeError(
                "Kimi K3 load_weights is not supported while dense DWDP is active: the dense "
                "weights live in staging slots shared across layers"
            )
        prefix = "language_model." if any(k.startswith("language_model.") for k in weights) else ""
        params = self._trunk_parameters()
        name_map, expected_keys, expert_jobs = self.checkpoint_name_plan(prefix)

        self._validate_checkpoint_keys(set(weights.keys()), expected_keys, prefix)
        num_params = self._load_trunk_params(weights, params, name_map)
        num_params += self._load_attention_fp8(weights, prefix, self._attention_fp8_linears())
        self._load_expert_slices(weights, expert_jobs)
        self._finalize_weight_load(num_params, len(expert_jobs))
        device = next(self.parameters()).device
        if device.type == "cuda":
            # Lazy source mappings are load-scoped; finish nonblocking H2D
            # work before the caller can release the weights container.
            torch.cuda.synchronize(device)
            # With the copies done, return the expert stream's cached pinned
            # blocks to the OS so the rank does not keep its peak page-locked
            # footprint after load.
            hec = getattr(torch.cuda, "host_empty_cache", None) or getattr(
                torch._C, "_host_emptyCache", None
            )
            if hec is not None:
                hec()

    def plan_model_streamer_load(self, checkpoint_keys: set[str]) -> ModelStreamerPlan:
        """Tell the streaming code which checkpoint tensors this rank needs and how to load them.

        Called by `load_weights_with_model_streamer` for
        ``checkpoint_io_policy="model_streamer"``. Each group loads with the
        same helper as `load_weights()`, so a streamed load gives the same
        weights: one group per trunk parameter (`_trunk_param_loader()`), per FP8
        attention projection (`_load_attention_fp8()`), and per routed expert
        that this rank owns (the MoE backend's expert loader).

        Routed experts stream a few MoE layers per batch. Some MoE backends stage
        a layer's experts until the last one arrives, so this bounds the staged
        memory, like the file workers of `load_weights()` do.

        Args:
            checkpoint_keys: names of all tensors in the checkpoint, e.g.
                ``{"language_model.lm_head.weight",
                "language_model.model.layers.3.block_sparse_moe.experts.17.w1.weight", ...}``.

        Returns:
            The plan for `load_weights_with_model_streamer()`. A group of an FP8 parameter
            looks like ``({"...q_b_proj.weight", "...q_b_proj.weight_scale_inv"},
            load_function)``.

        Raises:
            KeyError: If the checkpoint lacks a tensor that this rank needs.
        """
        # A multimodal checkpoint puts "language_model." before every text-model tensor name.
        prefix = (
            "language_model."
            if any(key.startswith("language_model.") for key in checkpoint_keys)
            else ""
        )
        params = self._trunk_parameters()
        name_map, expected_keys, expert_jobs = self.checkpoint_name_plan(prefix)
        # Fail here, before the streaming code calls other ranks.
        self._validate_checkpoint_keys(checkpoint_keys, expected_keys, prefix)

        def tensor_and_scale_names(key: str) -> set[str]:
            """Return ``key`` and the name of its FP8 block scale, if the checkpoint has one.

            Example: ``"x.weight"`` -> ``{"x.weight", "x.weight_scale_inv"}``.
            """
            names = {key}
            scale_key = _fp8_block_scale_key(key)
            if scale_key in checkpoint_keys:
                names.add(scale_key)
            elif scale_key + "_inv" in checkpoint_keys:
                names.add(scale_key + "_inv")
            return names

        # (tensor names, load function) pairs
        groups: list[tuple[Collection[str], Callable[[dict[str, torch.Tensor]], None]]] = []

        # Groups of trunk parameters. They share one loader, so its lookup tables are built once.
        load_trunk_param = self._trunk_param_loader(name_map)
        # ids of fused Q-A/KV-A weights of MLA layers; each also reads the
        # checkpoint's separate q_a_proj tensor.
        fused_a_param_ids: set[int] = {
            id(layer.self_attn.mixer.kv_a_proj_with_mqa.weight)
            for layer in self.model.layers
            if not getattr(layer, "is_kda", True)
            and _has_weights(layer)
            and getattr(layer.self_attn.mixer, "fuse_qkv_a_proj", False)
        }
        for name, key in name_map.items():
            if name.endswith(_GATE_UP_FUSED_SUFFIX):
                inputs = _gate_up_ckpt_keys(key)
            else:
                inputs = (key,)
            tensor_names = set().union(*(tensor_and_scale_names(input_key) for input_key in inputs))
            if id(params[name]) in fused_a_param_ids:
                tensor_names.update(tensor_and_scale_names(_q_a_ckpt_key(key)))
            load = functools.partial(load_trunk_param, name, params[name])
            groups.append((tensor_names, load))

        # Groups of FP8 attention projections.
        fp8_linears = self._attention_fp8_linears()
        for projection in fp8_linears:
            name, _, attention = projection
            key = _attention_ckpt_key(prefix, name)
            tensor_names = tensor_and_scale_names(key)
            if name.endswith("kv_a_proj_with_mqa") and attention.fuse_qkv_a_proj:
                tensor_names.update(tensor_and_scale_names(_q_a_ckpt_key(key)))
            load = functools.partial(
                self._load_attention_fp8, prefix=prefix, projections=[projection]
            )
            groups.append((tensor_names, load))

        # Groups of routed experts that this rank owns.
        expert_load_state = _ExpertLoadState()

        def load_expert(
            moe: KimiK3MoERuntime,
            base: str,
            slot: int,
            expert_idx: int,
            tensors: dict[str, torch.Tensor],
        ) -> None:
            """Load one routed expert into its backend slot.

            Called by the Model Streamer load when all tensors of the expert have
            arrived. Like `_load_expert_slices()`, it loads through
            `_load_expert_into_slot()`.
            """
            _load_expert_into_slot(
                expert_load_state, moe, base, slot, expert_idx, tensors.__getitem__, tensors.get
            )

        for _, moe, base in expert_jobs:
            for slot, expert_idx in enumerate(moe.local_expert_ids):
                tensor_names = {
                    f"{base}.{expert_idx}.{weight}.{kind}"
                    for weight in ("w1", "w2", "w3")
                    for kind in moe.expert_ckpt_spec.kinds
                }
                # An optional tensor, such as an AWQ pre-quant scale, is streamed
                # only when the checkpoint stores it.
                tensor_names.update(
                    name
                    for name in (
                        f"{base}.{expert_idx}.{suffix}"
                        for suffix in moe.expert_ckpt_spec.optional_suffixes
                    )
                    if name in checkpoint_keys
                )
                load = functools.partial(load_expert, moe, base, slot, expert_idx)
                groups.append((tensor_names, load))

        def finish() -> None:
            """Check every expert slot and finalize the load, as `load_weights()` does.

            Called by the Model Streamer load after every group has loaded.
            """
            _check_expert_slots(expert_load_state, expert_jobs)
            self._finalize_weight_load(len(name_map) + len(fp8_linears), len(expert_jobs))

        # Like the standard loader's file workers, bound how many expert layers
        # are prepared but not yet finalized at once: stream a few MoE layers
        # per batch. ``is_moe`` comes from the config, so every rank builds
        # the same table, even a rank whose layers hold no weights.
        moe_layers: list[int] = [
            index
            for index, layer in enumerate(self.model.layers)
            if getattr(layer, "is_moe", False)
        ]
        # MoE layer index -> batch index, e.g. with 4 layers per batch, MoE
        # layers 1 to 9 -> batches 1, 1, 1, 1, 2, 2, 2, 2, 3.
        moe_layer_to_batch_idx: dict[int, int] = {
            layer: 1 + position // _EXPERT_LAYERS_PER_BATCH
            for position, layer in enumerate(moe_layers)
        }

        def batch_index(name: str) -> int:
            """Return the batch index of a tensor name.

            Called by the Model Streamer load for every tensor name that this
            node streams, which can include names that only other ranks need.
            """
            # Batch 0 holds every non-expert tensor; each later batch holds
            # the routed experts of a few MoE layers.
            match = _ROUTED_EXPERT_KEY_RE.search(name)
            return 0 if match is None else moe_layer_to_batch_idx[int(match.group(1))]

        return ModelStreamerPlan(groups, batch_index=batch_index, finish=finish)

    def _validate_checkpoint_keys(
        self, checkpoint_keys: Set[str], expected_keys: Set[str], prefix: str
    ) -> None:
        """Check the checkpoint tensor names against the names that this rank loads.

        Every expected name must be in the checkpoint. A block scale ``"..._scale"``
        may also be stored as ``"..._scale_inv"``. Unmatched checkpoint tensors
        outside the expected leftovers only log a warning.

        `load_weights()` and `plan_model_streamer_load()` both call it, so both
        loads accept the same checkpoints.

        Args:
            checkpoint_keys: names of all tensors in the checkpoint
            expected_keys: names that this rank loads, from `checkpoint_name_plan()`
            prefix: checkpoint name prefix of the text model, e.g. ``"language_model."``

        Raises:
            KeyError: If the checkpoint lacks an expected tensor.
        """
        relevant_ckpt_keys = {
            k
            for k in checkpoint_keys
            if not (k.startswith("vision_tower.") or k.startswith("mm_projector."))
        }
        missing = sorted(
            key
            for key in expected_keys - checkpoint_keys
            if not (key.endswith(".weight_scale") and key + "_inv" in checkpoint_keys)
        )
        if missing:
            raise KeyError(
                f"Kimi K3 load: {len(missing)} expected checkpoint "
                f"keys are missing, e.g. {missing[:10]}"
            )
        unexpected = relevant_ckpt_keys - expected_keys
        # Non-local experts and (in layer-truncated debug mode) extra layers
        # are expected leftovers.
        surprising = sorted(
            k
            for k in unexpected
            if ".block_sparse_moe.experts." not in k and not k.startswith(f"{prefix}model.layers.")
        )
        if surprising:
            logger.warning(
                f"Kimi K3 load: {len(surprising)} unmatched checkpoint keys, e.g. {surprising[:10]}"
            )

    def _load_trunk_params(
        self,
        weights: Dict[str, torch.Tensor],
        params: Dict[str, torch.nn.Parameter],
        name_map: Dict[str, str],
    ) -> int:
        """Load the trunk parameters of ``name_map`` concurrently and return their number."""
        load_param = self._trunk_param_loader(name_map)
        param_jobs = [(name, params[name], weights) for name in name_map]
        run_concurrently(load_param, param_jobs, num_workers=8)
        return len(param_jobs)

    def _trunk_param_loader(
        self, name_map: Dict[str, str]
    ) -> Callable[[str, torch.nn.Parameter, Dict[str, torch.Tensor]], None]:
        """Return a function that loads one trunk parameter.

        The function ``load_param(name, param, weights)`` loads the checkpoint
        tensor ``name_map[name]`` from ``weights`` into ``param``, with the
        per-parameter TP-shard / pad / fuse conversions. This method builds the
        lookup tables of those conversions once for all parameters.

        Args:
            name_map: checkpoint tensor name of each trunk parameter, by parameter name
        """
        # The checkpoint stores every MLA KV-B head as interleaved [K | V]
        # rows. Runtime keeps one DeepSeek-style [all K | all V] parameter
        # instead, so context can project directly into the FMHA layout and
        # absorbed decode can take zero-copy K/V views.
        mla_mixers = [
            layer.self_attn.mixer
            for layer in self.model.layers
            if not getattr(layer, "is_kda", True) and _has_weights(layer)
        ]
        mla_kv_b_mixers = {id(mixer.kv_b_proj.weight): mixer for mixer in mla_mixers}
        mla_fused_a_mixers = {
            id(mixer.kv_a_proj_with_mqa.weight): mixer
            for mixer in mla_mixers
            if getattr(mixer, "fuse_qkv_a_proj", False)
        }
        mla_head_shard_linears = {}
        for mixer in mla_mixers:
            mla_head_shard_linears[id(mixer.q_b_proj.weight)] = mixer.q_b_proj
            mla_head_shard_linears[id(mixer.o_proj.weight)] = mixer.o_proj
            g_proj = getattr(mixer, "g_proj", None)
            if g_proj is not None:
                mla_head_shard_linears[id(g_proj.weight)] = g_proj

        device = next(self.parameters()).device

        # MLP TP shard index. A dense MLP whose intermediate size does not
        # divide model TP uses a smaller repeated TP subgroup, so its local
        # shard rank is model tp_rank modulo the parameter's shard count.
        # Under helix the modules were sharded against the repurposed
        # mapping; the restored CP original's tp_rank is 0 on every rank.
        model_tp_rank = (
            self._repurposed_tp_mapping.tp_rank
            if self._repurposed_tp_mapping is not None
            else self.model_config.mapping.tp_rank
        )
        # KDA head-shard (attention-DP off): rank r loads head rows/cols
        # [r*local : (r+1)*local] of every head-major KDA tensor.
        kda_tp_size, kda_tp_rank = 1, 0
        for layer in self.model.layers:
            if getattr(layer, "is_kda", False):
                kda_tp_size = layer.linear_attn._kda_tp_size
                kda_tp_rank = layer.linear_attn._kda_tp_rank
                break

        COL = TensorParallelMode.COLUMN  # gate/up column shard (output rows)

        def load_param(
            name: str, param: torch.nn.Parameter, weights: Dict[str, torch.Tensor]
        ) -> None:
            if device.type == "cuda":
                torch.cuda.set_device(device)
            if name.endswith(_GATE_UP_FUSED_SUFFIX):
                # Row-concat the checkpoint's separate gate_proj / up_proj
                # tensors into the fused [gate | up] parameter.
                gate_key, up_key = _gate_up_ckpt_keys(name_map[name])
                inter = param.shape[0] // 2
                # Materialize + FP8-block-dequant each half (this branch reads
                # its own sources, so it needs the same FP8 handling as the
                # single-tensor path below), then column(TP)-shard and
                # row-concat. TP factor from the checkpoint-vs-param shapes; a
                # subgroup smaller than model TP repeats, so the shard index is
                # model tp_rank modulo the half's shard count.
                gate_full = _dequantize_fp8_block_scaled(
                    gate_key, _materialize(weights[gate_key]), weights
                )
                tp = gate_full.shape[0] // inter
                # load_weight_shard returns the whole tensor when tp <= 1, so
                # the rank needs no tp > 1 guard.
                rk = model_tp_rank % tp
                gate = load_weight_shard(gate_full, tp, rk, COL, device=param.device)
                up = load_weight_shard(
                    _dequantize_fp8_block_scaled(up_key, _materialize(weights[up_key]), weights),
                    tp,
                    rk,
                    COL,
                    device=param.device,
                )
                if gate.shape != (inter, param.shape[1]) or up.shape != gate.shape:
                    raise ValueError(
                        f"{name}: checkpoint gate/up shapes "
                        f"{tuple(gate.shape)} / {tuple(up.shape)} do not "
                        f"concat to param shape {tuple(param.shape)}"
                    )
                param.data[:inter].copy_(gate.to(param.dtype))
                param.data[inter:].copy_(up.to(param.dtype))
                return
            src = _materialize(weights[name_map[name]])
            src = _dequantize_fp8_block_scaled(name_map[name], src, weights)
            fused_a = mla_fused_a_mixers.get(id(param))
            if fused_a is not None:
                q_key = _q_a_ckpt_key(name_map[name])
                q_weight = _dequantize_fp8_block_scaled(
                    q_key, _materialize(weights[q_key]), weights
                )
                if q_weight.shape != (fused_a.q_lora_rank, fused_a.hidden_size) or src.shape != (
                    fused_a.kv_lora_rank + fused_a.qk_rope_head_dim,
                    fused_a.hidden_size,
                ):
                    raise ValueError(
                        f"{name}: checkpoint Q-A/KV-A shapes do not match MLA dimensions"
                    )
                src = torch.cat((q_weight, src), dim=0)
            if name == "lm_head.weight":
                # LMHead is vocab-sharded (TP column) + gathered; its
                # load_weights shards the full checkpoint tensor.
                self.lm_head.load_weights(weights=[{"weight": src}])
                return
            mla_mixer = mla_kv_b_mixers.get(id(param))
            if mla_mixer is not None:
                h = mla_mixer.num_heads_tp
                n = mla_mixer.qk_nope_head_dim
                v = mla_mixer.v_head_dim
                kv = mla_mixer.kv_lora_rank
                local = mla_mixer.kv_b_proj.load_shard(src, device=param.device).view(h, n + v, kv)
                k_weight, v_weight = local.split([n, v], dim=1)
                param.data.copy_(
                    torch.cat(
                        [
                            k_weight.reshape(h * n, kv),
                            v_weight.reshape(h * v, kv),
                        ],
                        dim=0,
                    ).to(param.dtype)
                )
                mla_mixer.k_b_proj_trans.data.copy_(k_weight.transpose(1, 2))
                # Share the loaded BF16 V rows with context GEMM instead of keeping a
                # separate copy. Wrap the view to retain v_b_proj's parameter registration.
                v_weight = _helix_cp_v_b_shard(
                    param[h * n :].view(h, v, kv),
                    num_heads_tp_cp=mla_mixer.num_heads_tp_cp,
                    cp_rank=mla_mixer.mapping.cp_rank,
                )
                mla_mixer.v_b_proj = nn.Parameter(v_weight, requires_grad=False)
                return
            if name.endswith(".A_log") and src.numel() != param.numel():
                # The checkpoint pads A_log from [num_heads] to [head_dim]
                # (e.g. [96] -> [128]); the tail must be zeros. Under KDA
                # head-shard TP the param holds this rank's head range
                # instead of the full [num_heads].
                assert src.numel() > param.numel(), (name, src.shape)
                if kda_tp_size > 1:
                    lo = kda_tp_rank * param.numel()
                    src = src[lo : lo + param.numel()]
                else:
                    tail = src[param.numel() :]
                    if tail.abs().max().item() != 0.0:
                        raise ValueError(
                            f"{name}: expected zero padding beyond "
                            f"{param.numel()} entries, got nonzero tail"
                        )
                    src = src[: param.numel()]
            # KDA ``linear_attn`` (head-major) and shared-expert / dense-MLP
            # ``down_proj`` shards are shape-derived; replicated tensors and
            # every other name pass through unchanged. MLA head-shards and the
            # shape-match copy are handled by the block below.
            src = _shard_head_major_param(
                name,
                src,
                param,
                kda_tp_size=kda_tp_size,
                kda_tp_rank=kda_tp_rank,
                model_tp_rank=model_tp_rank,
            )

            if src.shape != param.shape:
                # MLA q_b/g/o head-shard: delegate to the same Linear modules
                # that own their COLUMN/ROW sharding policy (#17684 removed the
                # 96->128 head padding). KV-B is handled above; KDA and
                # shared-expert/MLP shards were resolved in the pre-block above.
                mla_sharded_linear = mla_head_shard_linears.get(id(param))
                if mla_sharded_linear is not None:
                    shard = mla_sharded_linear.load_shard(src, device=param.device)
                    if shard.shape != param.shape:
                        raise ValueError(
                            f"{name}: MLA shard shape {tuple(shard.shape)} does "
                            f"not match param shape {tuple(param.shape)}"
                        )
                    param.data.copy_(shard.to(param.dtype))
                    return
                raise ValueError(
                    f"{name}: shard/pad result {tuple(src.shape)} != param "
                    f"shape {tuple(param.shape)}"
                )
            param.data.copy_(src.to(param.dtype))

        return load_param

    def _load_expert_slices(
        self,
        weights: Dict[str, torch.Tensor],
        expert_jobs: List[Tuple[int, KimiK3MoERuntime, str]],
    ) -> None:
        """Load the rank-local MXFP4 expert slices of every MoE layer into
        the backend expert slots, then verify every slot was filled."""
        device = next(self.parameters()).device

        expert_load_state = _ExpertLoadState()

        def load_expert(
            moe: KimiK3MoERuntime,
            base: str,
            local_slot_id: int,
            expert_idx: int,
            get_tensor,
            get_optional_tensor,
        ):
            if device.type == "cuda":
                torch.cuda.set_device(device)
            # Every route into an expert goes through here (file-grouped,
            # split-file and the shared-dict fallback alike), so this is the
            # one place preparation has to be hooked.
            _load_expert_into_slot(
                expert_load_state,
                moe,
                base,
                local_slot_id,
                expert_idx,
                get_tensor,
                get_optional_tensor,
            )

        def load_experts_from_weights(layer_idx: int, moe: KimiK3MoERuntime, base: str):
            del layer_idx
            for local_slot_id, expert_idx in enumerate(moe.local_expert_ids):
                load_expert(
                    moe,
                    base,
                    local_slot_id,
                    expert_idx,
                    lambda key: _materialize(weights[key]),
                    lambda key: _materialize(weights[key]) if key in weights else None,
                )

        # ---- backend expert slots: file-grouped streaming ----
        # The shared lazy ``weights`` dict keeps every shard mmapped for the
        # whole load, so pages it touches cannot be dropped until the load
        # ends (fadvise skips mapped pages). The expert slices are ~90 GB of
        # DISTINCT pages per rank — with 4 ranks/node that overruns the job
        # cgroup and OOM-kills the step (observed repeatedly on GB300
        # trays). Instead, group the rank-local expert tensors by shard file
        # and stream each file through a short-lived handle:
        # open -> read -> copy -> close -> fadvise(DONTNEED).
        # The lazy loader records the directory it opened; prefer it over
        # ``_name_or_path``, which transformers no longer populates (it is
        # empty on transformers 5.x, which silently sent the whole load down
        # the fallback below and OOM-killed the step).
        ckpt_dir = getattr(weights, "checkpoint_dir", None) or getattr(
            self.model_config.pretrained_config, "_name_or_path", None
        )
        index_path = os.path.join(ckpt_dir or "", "model.safetensors.index.json")
        checkpoint_prefix = getattr(weights, "checkpoint_prefix", "")

        def checkpoint_key(key: str) -> str:
            return f"{checkpoint_prefix}{key}"

        if expert_jobs and ckpt_dir and os.path.isfile(index_path):
            with open(index_path) as f:
                weight_map = json.load(f)["weight_map"]
            per_file: Dict[str, list] = {}
            split_file_jobs = []
            for layer_idx, moe, base in expert_jobs:
                del layer_idx
                spec = moe.expert_ckpt_spec
                for local_slot_id, expert_idx in enumerate(moe.local_expert_ids):
                    keys = [
                        f"{base}.{expert_idx}.{w}.{kind}"
                        for w in ("w1", "w2", "w3")
                        for kind in spec.kinds
                    ]
                    # An optional tensor this checkpoint does store has to be
                    # counted here: it decides which files the job opens, and
                    # ``get_optional_tensor`` below can only read a file that
                    # ``files`` named.
                    keys += [
                        key
                        for key in (
                            f"{base}.{expert_idx}.{suffix}" for suffix in spec.optional_suffixes
                        )
                        if checkpoint_key(key) in weight_map
                    ]
                    files = {weight_map[checkpoint_key(key)] for key in keys}
                    job = (moe, base, local_slot_id, expert_idx)
                    if len(files) == 1:
                        per_file.setdefault(files.pop(), []).append(job)
                    else:
                        split_file_jobs.append((job, files))

            def drop_file_pages(file_name: str):
                path = os.path.join(ckpt_dir, file_name)
                try:
                    fd = os.open(path, os.O_RDONLY)
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    finally:
                        os.close(fd)
                except OSError:
                    pass

            def load_expert_file(file_name: str, jobs: list):
                if device.type == "cuda":
                    torch.cuda.set_device(device)
                path = os.path.join(ckpt_dir, file_name)
                with PinnedSafetensorsFile(path) as fh:
                    # A job lands here only when every key it needs -- optional
                    # ones included, see the grouping above -- is in this file,
                    # so presence in this file is the whole question.
                    file_keys = set(fh.keys())
                    for moe, base, local_slot_id, expert_idx in jobs:
                        load_expert(
                            moe,
                            base,
                            local_slot_id,
                            expert_idx,
                            lambda key: fh.get_tensor(checkpoint_key(key)),
                            lambda key: (
                                fh.get_tensor(checkpoint_key(key))
                                if checkpoint_key(key) in file_keys
                                else None
                            ),
                        )
                # Drop this shard's page cache now that all of its reads are done.
                drop_file_pages(file_name)

            def load_split_file_expert(
                job: Tuple[KimiK3MoERuntime, str, int, int], files: Set[str]
            ):
                if device.type == "cuda":
                    torch.cuda.set_device(device)
                with ExitStack() as stack:
                    handles = {
                        file_name: stack.enter_context(
                            PinnedSafetensorsFile(os.path.join(ckpt_dir, file_name))
                        )
                        for file_name in files
                    }

                    def get_tensor(key):
                        source_key = checkpoint_key(key)
                        return handles[weight_map[source_key]].get_tensor(source_key)

                    def get_optional_tensor(key):
                        source_key = checkpoint_key(key)
                        # Absent from the index means the checkpoint does not
                        # store it; present means the grouping above put its
                        # file in ``handles``.
                        if source_key not in weight_map:
                            return None
                        return handles[weight_map[source_key]].get_tensor(source_key)

                    load_expert(*job, get_tensor, get_optional_tensor)
                for file_name in files:
                    drop_file_pages(file_name)

            run_concurrently(load_expert_file, sorted(per_file.items()), num_workers=4)
            run_concurrently(load_split_file_expert, split_file_jobs, num_workers=4)
        else:
            # Falling back is a silent loss of the whole point of the block
            # above: the shared lazy dict keeps every shard mapped, which is
            # the OOM this streaming path exists to avoid. Say so.
            if expert_jobs:
                logger.warning(
                    f"Kimi K3: no safetensors index at '{index_path}', so routed "
                    "experts are loaded from the shared lazy weight dict instead "
                    "of being streamed per shard file. Every shard stays mapped "
                    "for the whole load, which OOM-kills the step at DEP8 scale."
                )
            run_concurrently(load_experts_from_weights, expert_jobs, num_workers=4)

        _check_expert_slots(expert_load_state, expert_jobs)

    def _finalize_weight_load(self, num_params: int, num_moe_layers: int) -> None:
        """Finalize checkpoint-loaded attention and optional BF16 MLP conversion."""
        num_mla_layers = 0
        for layer in self.model.layers:
            if not _has_weights(layer):
                continue
            if getattr(layer, "is_kda", False):
                attention = layer.linear_attn
                attention.finalize_decode_weights()
                attention._build_mtp_conv_weights()
            else:
                attention = layer.self_attn.mixer
                num_mla_layers += 1
            for name, linear in attention.named_children():
                if isinstance(linear, TrtllmLinear) and linear.has_fp8_block_scales:
                    _swap_linear_to_fp8_weight_read(attention, name, (TrtllmLinear,))
            fused = getattr(attention, "qkvg_proj", None)
            if isinstance(fused, Fp8BlockScaleWeightReadLinear):
                attention.accept_prequantized_qkvg_input(fused.takes_prequantized_input)
                offset = 0
                for name in ("q_proj", "k_proj", "v_proj", "g_proj"):
                    projection = getattr(attention, name)
                    projection._fused_projection = (weakref.ref(fused), offset)
                    offset += projection.out_features
                    # Repoint to the fused rows now rather than in post_load:
                    # deferring kept every layer's standalone codes alongside
                    # its fused copy, ~22.6 GiB at peak across K3's 69 KDA
                    # layers, which overflows a DEP8 context rank.
                    projection.transform_weights()
        logger.info(
            f"Kimi K3: loaded {num_mla_layers} MLA KV-B projections in grouped runtime layout"
        )
        logger.info(
            f"Kimi K3: loaded {num_params} parameters and expert slices of {num_moe_layers} layers"
        )
        if self._mxfp8_shared_expert:
            if fp8_block_scale_weight_read_linear._rubin_mxfp8_is_available():
                converted, kept = _convert_shared_experts_to_mxfp8(self.model)
                kept_note = (
                    f"; {sum(kept.values())} kept their previous path: {kept}" if kept else ""
                )
                if converted:
                    logger.info(f"Kimi K3: {converted} shared experts run SM107 MXFP8{kept_note}")
                else:
                    logger.warning(
                        f"{_KIMI_K3_MXFP8_SHARED_EXPERT_ENV}=1 converted no shared expert"
                        f"{kept_note}"
                    )
            else:
                logger.warning(
                    f"{_KIMI_K3_MXFP8_SHARED_EXPERT_ENV}=1 needs SM107 with the CuTe DSL "
                    "Rubin package; shared experts keep their previous path"
                )
        if self._fp8_weight_read_moe_mlp and is_sm_100f():
            converted = _convert_moe_mlps_to_fp8_weight_read(
                self.model, include_fused_gate_up=self.model_config.mapping.enable_attention_dp
            )
            logger.info(f"Kimi K3: quantized {converted} BF16 shared/latent MLP projections to FP8")
