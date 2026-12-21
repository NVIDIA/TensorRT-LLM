# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where a MiniMaxM3SparseForConditionalGeneration config lands. Read this file and you know.

``route`` is one forward-reading decision: the facts that fix which code runs,
compared against the deployments the targets below were written for. When none
fits it raises ``NoTarget`` stating those facts. In ``auto`` the engine then
uses the built-in MiniMax-M3 implementation; in ``require`` it raises that error.

The KV cache the engine runs with is part of the decision: the targets are
written for an FP8 or NVFP4 main KV cache. The rest of their runtime (the MSA
sparse attention implementation with an FP8 indexer) is an engine argument
rather than a checkpoint fact, so the targets check it at construction
(``_validate_runtime``).

The checkpoint declares the vision-language wrapper, and the language model's
shape lives in its ``text_config``, so that is what this tree reads. The
targets are text-only: they load no vision tower and refuse image input.

MiniMax-M3.1-Flash has the same architecture class and text shape but another
RoPE base, sparse attention on every layer and another quantization, so the
MiniMax-M3 checks decline it. `route` then checks its own targets (sm107, a
standalone MiniMax DSpark drafter or no speculative decoding; and on sm103 the
DEP4 disaggregated context worker, the DEP16 / DEP32 disaggregated generation
worker and the TP4 / TP8 decode workers) before it raises; any other checkpoint
keeps the MiniMax-M3 message.

"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Optional, Tuple

from tensorrt_llm._utils import normalize_disagg_role
from tensorrt_llm.llmapi.llm_args import EagleDecodingConfig, PrefillCudaGraphBackend
from tensorrt_llm.quantization.mode import QuantAlgo

from ..._router_index import (
    NoTarget,
    engine_kv_cache_quant_algo,
    moe_eplb_mode,
    require_checkpoint_router,
    routes,
)

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
    from tensorrt_llm.mapping import Mapping

# The GPU architectures these targets are written for: the tp4 / tp8 decode
# kernels (the tcgen05 GEMVs, the fused MoE engines, the attention megakernels
# and the multicast all-reduce) are built and measured on GB300 (sm103); the
# tp2 and tp4 Rubin (sm107) targets are ports, switched on one certified path
# at a time.
_SM = (10, 3)
_SM_RUBIN = (10, 7)

# The routing knobs of the former separate Rubin tp2 wide-decode target. Its 9..192-row decode cells are now part of the
# one Rubin tp2 target, so there is nothing left to select: a deployment that still sets either knob is stale.
_REMOVED_TP2_KNOBS = ("TRTLLM_M3_TP2_WIDE", "TRTLLM_M3_TP2_WIDE_MIN_BATCH")

# The checkpoint's config shape, read from ``text_config``; see the note in the
# gpt_oss routing module for what shape-sniffing does and does not pin.
#
# (num_hidden_layers, hidden_size, num_local_experts, intermediate_size,
#  num_attention_heads, num_key_value_heads). The expert width and the head
# counts fix the per-rank operand shapes the decode kernels are compiled for.
_SHAPE = (60, 6144, 128, 3072, 64, 4)

# The architecture class and the shape do not pin everything the targets are built for: a newer
# checkpoint revision of this model family has the same architecture class and shapes but a different
# quant packing (compressed-tensors NVFP4 experts). The targets build a 5e6 RoPE table and dense
# attention on layers 0-2 (sparse on 3-59), so these two facts, with the quantization below, keep any
# other revision off the targets.
_ROPE_THETA = 5_000_000
_SPARSE_ATTENTION_FREQ = (0,) * 3 + (1,) * 57


def _field(config: Any, name: str) -> Any:
    """Read ``name`` off a sub-config that may be an object or a plain dict."""
    if isinstance(config, dict):
        return config.get(name)
    return getattr(config, name, None)


def _layout_mismatch(text_config: Any) -> Optional[str]:
    """Why the text model's RoPE base or sparse-attention layers are not the ones the targets build, or None."""
    if text_config is None:
        return None  # the shape check declines it
    theta = _field(text_config, "rope_theta")
    if theta is None:
        rope = _field(text_config, "rope_parameters") or {}
        theta = _field(
            rope.get("full_attention", rope) if isinstance(rope, dict) else rope, "rope_theta"
        )
    sparse = _field(text_config, "sparse_attention_config")
    freq = None if sparse is None else _field(sparse, "sparse_attention_freq")
    # The built-in model reads use_sparse_attention=False as dense attention on every layer.
    enabled = sparse is not None and _field(sparse, "use_sparse_attention") is not False
    reasons = []
    if theta != _ROPE_THETA:
        reasons.append(f"rope_theta {theta}, not {_ROPE_THETA}")
    if not enabled or freq is None or tuple(int(f) for f in freq) != _SPARSE_ATTENTION_FREQ:
        reasons.append("sparse attention layers other than 3-59")
    return "; ".join(reasons) if reasons else None


def _quant_algo(pretrained_config: Any) -> Optional[QuantAlgo]:
    """The quantization the checkpoint's config declares, as the engine reads it.

    The NVFP4 checkpoint is a modelopt mixed-precision export (NVFP4 routed
    experts, MXFP8 dense projections, bf16 router, embedding and head), declared
    in ``config.json`` as ``MIXED_PRECISION``; the per-layer split lives in
    ``hf_quant_config.json``, which ``route`` does not see.
    """
    from tensorrt_llm._torch.model_config import ModelConfig

    declared = getattr(pretrained_config, "quantization_config", None)
    if declared is None:
        return None
    try:
        quant_config, _ = ModelConfig.load_hf_quant_config(declared, "TRTLLM")
    except ValueError:
        return None
    return quant_config.quant_algo


def _parallel(m) -> Optional[str]:
    """Name the parallel topology, or None if no target implements it.

    Attention is head-split and the routed experts are tensor-parallel with
    every expert on every rank: the expert split decides which expert weights
    each rank loads and into which shapes (per-rank expert width 768 at tp4,
    384 at tp8, 1536 at tp2), so it selects a target rather than a runtime branch.
    """
    for tp in (2, 4, 8):
        if (
            m.world_size == tp
            and m.tp_size == tp
            and m.pp_size == 1
            and m.cp_size == 1
            and m.moe_tp_size == tp
            and m.moe_ep_size == 1
            and not m.enable_attention_dp
        ):
            return f"tp{tp}"
    return None


def _eagle3_one_model_or_none(spec_config: Optional[Any]) -> bool:
    """No speculation, or the one-model Eagle3 loop the target's worker extends."""
    if spec_config is None:
        return True
    return (
        isinstance(spec_config, EagleDecodingConfig)
        and spec_config.spec_dec_mode.is_eagle3_one_model()
    )


# MiniMax-M3.1-Flash: the MiniMax-M3 text shape (``_SHAPE``) with a 1e7 RoPE base, sparse attention on every layer, and
# MXFP8 dense projections with packed NVFP4 routed experts. Its speculative decoding is a standalone MiniMax DSpark
# drafter with these target layers and geometry.
_M31_ROPE_THETA = 10_000_000
_M31_SPARSE_ATTENTION_FREQ = (1,) * 60
_M31_EXPERTS = ("NVFP4", "nvfp4-pack-quantized")
_M31_DSPARK_ARCH = "DSparkMiniMaxDraftModel"
_M31_DSPARK_GEOMETRY = dict(
    hidden_size=6144, vocab_size=200064, num_key_value_heads=4, head_dim=128
)
_M31_DSPARK_TARGET_LAYERS = [3, 17, 31, 45, 59]
# The attention-DP generation worker's sizes (DEP4 / DEP8 / DEP16).
_M31_DEP_SIZES = (4, 8, 16)
_M31_DEP_BACKEND = "MEGAMOE_CUTEDSL"


def _rope_theta(text_config: Any) -> Any:
    """The text model's RoPE base, from ``rope_theta`` or ``rope_parameters``."""
    theta = _field(text_config, "rope_theta")
    if theta is None:
        rope = _field(text_config, "rope_parameters") or {}
        theta = _field(
            rope.get("full_attention", rope) if isinstance(rope, dict) else rope, "rope_theta"
        )
    return theta


def _m31_mismatch(
    pretrained_config: Any, text_config: Any, quant_algo: Optional[QuantAlgo]
) -> Optional[str]:
    """Why the checkpoint is not the MiniMax-M3.1-Flash export the M3.1 targets build, or None."""
    if text_config is None:
        return "no text_config"
    reasons = []
    theta = _rope_theta(text_config)
    if theta != _M31_ROPE_THETA:
        reasons.append(f"rope_theta {theta}, not {_M31_ROPE_THETA}")
    sparse = _field(text_config, "sparse_attention_config")
    freq = None if sparse is None else _field(sparse, "sparse_attention_freq")
    enabled = sparse is not None and _field(sparse, "use_sparse_attention") is not False
    if not enabled or freq is None or tuple(int(f) for f in freq) != _M31_SPARSE_ATTENTION_FREQ:
        reasons.append("sparse attention not on every layer")
    declared = getattr(pretrained_config, "quantization_config", None) or {}
    experts = (_field(declared, "moe_quant_algo"), _field(declared, "moe_quant_format"))
    if quant_algo != QuantAlgo.MXFP8 or experts != _M31_EXPERTS:
        reasons.append(
            f"quantization {quant_algo} with experts {experts}, not MXFP8 with {_M31_EXPERTS}"
        )
    return "; ".join(reasons) if reasons else None


def _tp2ctx(m) -> bool:
    """The MiniMax-M3.1-Flash context worker's topology: 2 ranks of tensor-parallel attention (attention DP off) with
    the routed experts split over them by expert parallelism (moe_ep 2)."""
    return (
        m.world_size == 2
        and m.tp_size == 2
        and m.pp_size == 1
        and m.cp_size == 1
        and m.moe_tp_size == 1
        and m.moe_ep_size == 2
        and not m.enable_attention_dp
    )


def _dep2ctx(m) -> bool:
    """The MiniMax-M3.1-Flash context worker on attention DP: 2 ranks, each running the attention on its own requests
    at full heads, with the routed experts split over them by expert parallelism (moe_ep 2)."""
    return (
        m.world_size == 2
        and m.tp_size == 2
        and m.pp_size == 1
        and m.cp_size == 1
        and m.moe_tp_size == 1
        and m.moe_ep_size == 2
        and m.enable_attention_dp
    )


def _dep(m: Mapping) -> bool:
    """The generation worker uses one attention-DP group with experts split over all ranks."""
    return bool(
        m.enable_attention_dp
        and m.world_size in _M31_DEP_SIZES
        and m.tp_size == m.world_size
        and m.moe_ep_size == m.world_size
        and m.moe_tp_size == 1
        and m.pp_size == 1
        and m.cp_size == 1
    )


def check_m31_dep_deployment(mapping: Mapping, moe_backend: str) -> None:
    """Check the DEP requirements shared by routing and direct model construction."""
    missing = []
    if not _dep(mapping):
        missing.append(
            f"DEP4, DEP8 or DEP16 (got world_size={mapping.world_size}, tp={mapping.tp_size}, "
            f"pp={mapping.pp_size}, cp={mapping.cp_size}, moe_ep={mapping.moe_ep_size}, "
            f"moe_tp={mapping.moe_tp_size}, attention_dp={mapping.enable_attention_dp})"
        )
    if moe_backend != _M31_DEP_BACKEND:
        missing.append(f"{_M31_DEP_BACKEND} (got moe_backend={moe_backend!r})")
    if getattr(mapping, "enable_lm_head_tp_in_adp", False):
        missing.append(
            "a replicated lm_head (the DSpark drafter does not support enable_lm_head_tp_in_adp)"
        )
    if missing:
        raise NoTarget("MiniMax DEP requires " + "; ".join(missing))


def m31_dep_combine_format() -> str:
    """Use the same MegaMoE wire format for routing and workspace construction."""
    from tensorrt_llm._torch.moe.core.mega_moe.workspace import SUPPORTED_COMBINE_FORMATS

    combine = os.environ.get("MEGAMOE_COMBINE_FORMAT", "bf16")
    if combine not in SUPPORTED_COMBINE_FORMATS:
        raise NoTarget(f"Unsupported MEGAMOE_COMBINE_FORMAT={combine!r}")
    return combine


def _check_m31_dep(model_config: ModelConfig, text_config: Any) -> None:
    """Only select the fixed DEP kernels when every routed layer has the supported recipe."""
    from tensorrt_llm._torch.models.modeling_utils import moe_experts_quant_config
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op
    from tensorrt_llm._torch.peft.lora.validation import has_moe_lora_targets

    check_m31_dep_deployment(model_config.mapping, model_config.moe_backend)
    # The resolver checks active EPLB modes. Do not silently discard a requested
    # placement when the engine cannot create a balancer for this architecture.
    if model_config.moe_load_balancer is not None and moe_eplb_mode(model_config) is None:
        raise NoTarget(
            "MiniMax DEP cannot apply moe_config.load_balancer without an active balancer"
        )
    if os.environ.get("MEGAMOE_TACTIC_AUTOTUNE", "0") == "1":
        raise NoTarget("MiniMax DEP requires fixed MegaMoE tactics")
    if os.environ.get("MEGAMOE_UGPU_LAYOUT", "none") != "none":
        raise NoTarget("MiniMax DEP requires MEGAMOE_UGPU_LAYOUT=none")
    m31_dep_combine_format()
    if not op.IS_MEGAMOE_OP_AVAILABLE:
        reason = op.MEGAMOE_OP_UNAVAILABLE_REASON
        raise NoTarget("MegaMoE CuTe DSL is unavailable" + (f": {reason}" if reason else ""))
    if has_moe_lora_targets(model_config.lora_config):
        raise NoTarget("MiniMax DEP does not support LoRA on routed experts")
    frequency = _field(text_config, "moe_layer_freq")
    for layer in range(_field(text_config, "num_hidden_layers")):
        if frequency is not None and not int(frequency[layer]):
            continue
        prefix = f"model.layers.{layer}.block_sparse_moe.experts"
        quant = moe_experts_quant_config(model_config, prefix) or model_config.quant_config
        if quant is None or quant.quant_algo != QuantAlgo.NVFP4 or quant.group_size != 16:
            raise NoTarget(f"MiniMax DEP requires NVFP4 with group_size=16 at {prefix}")


def _m31_topology(m) -> Optional[str]:
    """Name the MiniMax-M3.1-Flash target topology, or None if no M3.1 target implements it (``_m31_refused``
    checks the architecture)."""
    parallel = _parallel(m)
    if parallel in ("tp2", "tp4", "tp8"):
        return parallel
    if _tp2ctx(m):
        return "tp2ctx"
    if _dep2ctx(m):
        return "dep2ctx"
    if _dep(m):
        return "dep"
    return None


def _m31_speculation_mismatch(spec_config: Optional[Any]) -> Optional[str]:
    """Why the speculation is not one the M3.1 targets serve, or None when it is (none, or a standalone MiniMax DSpark
    drafter). Read from the drafter checkpoint's ``config.json``."""
    if spec_config is None:
        return None
    mode = spec_config.spec_dec_mode
    if not (mode.use_one_engine() and mode.is_dspark()):
        return f"speculative decoding {mode.name}, not standalone DSpark"
    if getattr(spec_config, "draft_is_embedded_in_target", False):
        return "a DSpark drafter embedded in the target checkpoint"
    path = getattr(spec_config, "speculative_model", None)
    if path is None:
        return "no DSpark drafter checkpoint (speculative_model)"
    try:
        with open(Path(path) / "config.json") as f:
            cfg = json.load(f)
    except (OSError, ValueError) as err:
        return f"the DSpark drafter's config.json is not readable ({err})"
    text = cfg.get("text_config") or {}

    def field(name):
        return text.get(name, cfg.get(name))

    arches = cfg.get("architectures") or text.get("architectures") or []
    if not arches or arches[0] != _M31_DSPARK_ARCH:
        return f"drafter architecture {arches[:1]}, not {_M31_DSPARK_ARCH}"
    if list(field("dspark_target_layer_ids") or []) != _M31_DSPARK_TARGET_LAYERS:
        return f"drafter target layers {field('dspark_target_layer_ids')}, not {_M31_DSPARK_TARGET_LAYERS}"
    for name, want in _M31_DSPARK_GEOMETRY.items():
        if field(name) != want:
            return f"drafter {name} {field(name)}, not {want}"
    return None


# The MiniMax-M3.1-Flash DEP4 disaggregated context worker on 4 GB300 GPUs (sm103).
_M31_SM103_DEP4CTX_WORLD = 4
_M31_SM103_DEP4CTX_MOE_BACKEND = "MEGAMOE_CUTEDSL"
# The role trtllm-serve publishes for a disaggregated server (`--server_role`).
_DISAGG_ROLE_ENV = "TRTLLM_DISAGG_ROLE"


def _m31_sm103_dep4ctx_topology(m) -> bool:
    """Attention DP over 4 ranks with EP4 experts."""
    return _dep(m) and m.world_size == _M31_SM103_DEP4CTX_WORLD


# MoE layers the DEP4 context expert placement covers.
_M31_SM103_DEP4CTX_MOE_LAYERS = tuple(range(3, 60))
# Attention geometry of the DEP4 context producer and MSA kernels: head and index dims, RoPE dim, and the indexer's
# top-k with its forced leading / trailing blocks.
_M31_SM103_DEP4CTX_HEAD_DIM = 128
_M31_SM103_DEP4CTX_ROPE_DIM = 64
_M31_SM103_DEP4CTX_TOPK_INIT_LOCAL = (16, 0, 1)


def _rope_dim(text_config: Any) -> Optional[int]:
    """The RoPE dimension `RopeParams.from_config` gives the attention layers, without changing the config."""
    rope = _field(text_config, "rope_parameters") or {}

    def read(name: str) -> Any:
        return rope[name] if isinstance(rope, dict) and name in rope else _field(text_config, name)

    head_dim = read("head_dim")
    if not isinstance(head_dim, int):
        hidden, heads = read("hidden_size"), read("num_attention_heads")
        head_dim = hidden // heads if hidden and heads else None
    explicit = read("rotary_dim") or read("rotary_emb_base") or read("qk_rope_head_dim")
    if explicit:
        return int(explicit)
    if head_dim is None:
        return None
    return int(head_dim * (read("rotary_pct") or read("partial_rotary_factor") or 1.0))


def _m31_sm103_dep4ctx_checkpoint_refused(text_config: Any) -> List[str]:
    """What the DEP4 context ModelCore does not run in the text config."""
    refused = []
    freq = _field(text_config, "moe_layer_freq")
    layers = int(_field(text_config, "num_hidden_layers") or 0)
    if freq is not None and len(freq) != layers:
        refused.append(f"moe_layer_freq of {len(freq)} entries, not num_hidden_layers {layers}")
    moe_layers = (
        tuple(range(layers))
        if freq is None
        else tuple(i for i, f in enumerate(freq) if int(f) != 0)
    )
    if moe_layers != _M31_SM103_DEP4CTX_MOE_LAYERS:
        refused.append(
            "MoE layers other than 3-59 (moe_layer_freq; the expert placement covers layers 3-59)"
        )
    if (_field(text_config, "qk_norm_type") or "per_layer") != "per_head":
        refused.append("a qk_norm_type other than per_head")
    if not _field(text_config, "use_gemma_norm"):
        refused.append("Q/K norms other than Gemma RMSNorm (use_gemma_norm)")
    head_dim = _field(text_config, "head_dim") or (
        int(_field(text_config, "hidden_size") or 0)
        // max(int(_field(text_config, "num_attention_heads") or 1), 1)
    )
    if head_dim != _M31_SM103_DEP4CTX_HEAD_DIM:
        refused.append(f"head_dim {head_dim}, not {_M31_SM103_DEP4CTX_HEAD_DIM}")
    rope_dim = _rope_dim(text_config)
    if rope_dim != _M31_SM103_DEP4CTX_ROPE_DIM:
        refused.append(f"RoPE dimension {rope_dim}, not {_M31_SM103_DEP4CTX_ROPE_DIM}")
    sparse = _field(text_config, "sparse_attention_config") or {}
    index_dim = _field(sparse, "sparse_index_dim") or _M31_SM103_DEP4CTX_HEAD_DIM
    if int(index_dim) != _M31_SM103_DEP4CTX_HEAD_DIM:
        refused.append(
            f"checkpoint sparse_index_dim {index_dim}, not {_M31_SM103_DEP4CTX_HEAD_DIM}"
        )
    index_heads = _field(sparse, "sparse_num_index_heads") or 4
    if int(index_heads) != int(_field(text_config, "num_key_value_heads") or 0):
        refused.append(f"checkpoint sparse_num_index_heads {index_heads}, not one per KV head")
    return refused


def _m31_sm103_dep4ctx_sparse_refused(sparse: Any, num_kv_heads: int) -> List[str]:
    """What the DEP4 context MSA kernels do not run in the deployment's sparse attention config."""
    refused = []
    if getattr(sparse, "implementation", None) != "msa":
        refused.append("a sparse attention implementation other than msa")
    if getattr(sparse, "indexer_kv_dtype", None) != "nvfp4":
        refused.append("an index-K cache other than NVFP4 (indexer_kv_dtype)")
    if not getattr(sparse, "fuse_qkv_index_projection", False):
        refused.append("no fused QKV and index projection (fuse_qkv_index_projection)")
    if not getattr(sparse, "sparse_disable_index_value", False):
        refused.append("index values on (sparse_disable_index_value off)")
    blocks = tuple(
        getattr(sparse, name, None)
        for name in ("sparse_topk_blocks", "sparse_init_blocks", "sparse_local_blocks")
    )
    if blocks != _M31_SM103_DEP4CTX_TOPK_INIT_LOCAL:
        refused.append(
            "sparse_topk_blocks / sparse_init_blocks / sparse_local_blocks "
            f"{' / '.join(str(b) for b in blocks)}, not "
            f"{' / '.join(str(b) for b in _M31_SM103_DEP4CTX_TOPK_INIT_LOCAL)}"
        )
    if getattr(sparse, "sparse_index_dim", None) != _M31_SM103_DEP4CTX_HEAD_DIM:
        refused.append(
            f"sparse_index_dim {getattr(sparse, 'sparse_index_dim', None)}, not {_M31_SM103_DEP4CTX_HEAD_DIM}"
        )
    if getattr(sparse, "sparse_num_index_heads", None) != num_kv_heads:
        refused.append(
            f"sparse_num_index_heads {getattr(sparse, 'sparse_num_index_heads', None)}, not one per KV head"
        )
    return refused


def _m31_disagg_context(llm_args: TorchLlmArgs) -> bool:
    """Whether this is the context server of a disaggregated deployment (a KV cache transceiver and the CONTEXT
    server role)."""
    return (
        llm_args.cache_transceiver_config is not None
        and normalize_disagg_role(os.environ.get(_DISAGG_ROLE_ENV)) == "context"
    )


def _m31_sm103_dep4ctx_refused(
    llm_args: TorchLlmArgs,
    model_config: ModelConfig,
    compute_capability: Tuple[int, int],
    kv_cache_quant_algo: Any,
    sparse: Any,
) -> List[str]:
    """Why the sm103 DEP4 context ModelCore declines this deployment; empty when it is admitted."""
    mapping = model_config.mapping
    text_config = getattr(model_config.pretrained_config, "text_config", None)
    refused = _m31_sm103_dep4ctx_checkpoint_refused(text_config)
    if compute_capability != _SM:
        refused.append("not sm103 (GB300)")
    if not _m31_sm103_dep4ctx_topology(mapping):
        refused.append("not attention DP over 4 ranks with EP4 experts")
    backend = str(getattr(model_config, "moe_backend", "") or "").upper()
    if backend != _M31_SM103_DEP4CTX_MOE_BACKEND:
        refused.append(f"MoE backend {backend or 'unset'}, not {_M31_SM103_DEP4CTX_MOE_BACKEND}")
    if getattr(model_config, "moe_load_balancer", None) is not None:
        refused.append("an expert load balancer (moe_config.load_balancer)")
    if kv_cache_quant_algo != QuantAlgo.NVFP4:
        refused.append("a KV cache other than NVFP4")
    refused += _m31_sm103_dep4ctx_sparse_refused(
        sparse, int(_field(text_config, "num_key_value_heads") or 0)
    )
    if model_config.spec_config is not None:
        refused.append("speculative decoding, which this context worker does not run")
    if not _m31_disagg_context(llm_args):
        refused.append(
            f"not the context server of a disaggregated deployment (cache_transceiver_config and "
            f"{_DISAGG_ROLE_ENV}=context)"
        )
    return refused


# The sm103 DEP16 / DEP32 disaggregated generation worker's world sizes (its `deployment.WORLD_SIZES`), read before
# its `deployment` module is imported: importing it loads the ModelCore's native ops.
_M31_SM103_DEP_WORLD_SIZES = (16, 32)


def _m31_disagg_generation(llm_args: TorchLlmArgs) -> bool:
    """Whether this is the generation server of a disaggregated deployment (a KV cache transceiver and the GENERATION
    server role)."""
    return (
        llm_args.cache_transceiver_config is not None
        and normalize_disagg_role(os.environ.get(_DISAGG_ROLE_ENV)) == "generation"
    )


def _m31_sm103_dep_refused(
    llm_args: TorchLlmArgs,
    model_config: ModelConfig,
    compute_capability: Tuple[int, int],
    kv_cache_quant_algo: Any,
    sparse: Any,
    deployment: Any,
) -> List[str]:
    """Why the sm103 DEP16 / DEP32 generation ModelCore declines this deployment; empty when it is admitted.

    The ModelCore's own contract (`deployment.deployment_mismatch` and `deployment.megamoe_cap_refusal`, which its
    constructor checks again), then what only the deployment shows: the drafter checkpoint, the server role, LoRA,
    the MSA KV pool zero-initialization and a speculative concurrency gate, which the attention-DP ranks' agreement
    on greedy or sampled drafting (`RuntimeHooks.adp_group_sampling_agreement`) does not run with.
    """
    refused = []
    spec_config = model_config.spec_config
    mismatch = deployment.deployment_mismatch(
        compute_capability,
        model_config.mapping,
        model_config.moe_backend,
        spec_config,
        kv_cache_quant_algo,
        sparse,
    )
    if mismatch is not None:
        refused.append(mismatch)
    text_config = getattr(model_config.pretrained_config, "text_config", None)
    top_k = _field(text_config, "num_experts_per_tok")
    if not isinstance(top_k, int) or top_k <= 0:
        refused.append(f"num_experts_per_tok {top_k!r} (needs a positive top-k)")
    else:
        cap_refusal = deployment.megamoe_cap_refusal(
            deployment.DepPlan.from_model_config(model_config).megamoe_per_rank_cap, top_k
        )
        if cap_refusal is not None:
            refused.append(cap_refusal)
    speculation_miss = _m31_speculation_mismatch(spec_config) if spec_config is not None else None
    if speculation_miss is not None:
        refused.append(speculation_miss)
    if getattr(spec_config, "max_concurrency", None) is not None:
        refused.append("a speculative max_concurrency (every attention-DP rank must draft alike)")
    if llm_args.lora_config is not None:
        refused.append("LoRA adapters (lora_config)")
    zero_init = os.environ.get(_KV_POOL_ZERO_INIT_ENV, "1")
    if zero_init != "1":
        refused.append(
            f"{_KV_POOL_ZERO_INIT_ENV}={zero_init} (the MSA KV pool must be zero-initialized)"
        )
    if not _m31_disagg_generation(llm_args):
        refused.append(
            f"not the generation server of a disaggregated deployment (cache_transceiver_config and "
            f"{_DISAGG_ROLE_ENV}=generation)"
        )
    return refused


# The engine's MSA KV pool zero-initialization switch ("1" = on, the default). The M3.1 targets read page tails no
# request has written, so they decline a process that turns it off.
_KV_POOL_ZERO_INIT_ENV = "TRTLLM_M3_KV_POOL_ZERO_INIT"


def _m31_refused(
    compute_capability: Tuple[int, int],
    topology: Optional[str],
    kv_cache_quant_algo: Any,
    spec_config: Optional[Any],
) -> List[str]:
    """What the MiniMax-M3.1-Flash targets do not run for this deployment of the M3.1 checkpoint; empty when one is
    admitted (``topology`` names it)."""
    refused = []
    speculation_miss = _m31_speculation_mismatch(spec_config)
    if speculation_miss is not None:
        refused.append(speculation_miss)
    if compute_capability != _SM_RUBIN:
        refused.append("not sm107 (Rubin)")
    if kv_cache_quant_algo not in (QuantAlgo.FP8, QuantAlgo.NVFP4):
        refused.append("a KV cache other than FP8 or NVFP4")
    if topology is None:
        refused.append("a parallel layout no target runs")
    zero_init = os.environ.get(_KV_POOL_ZERO_INIT_ENV, "1")
    if zero_init != "1":
        refused.append(
            f"{_KV_POOL_ZERO_INIT_ENV}={zero_init} (the MSA KV pool must be zero-initialized)"
        )
    return refused


@routes("MiniMaxM3SparseForConditionalGeneration")
def route(
    model_config: ModelConfig, llm_args: TorchLlmArgs, compute_capability: Tuple[int, int]
) -> type:
    """Return the target class for this deployment, or raise ``NoTarget`` saying why none fits.

    Each target is imported where it is returned, so declining costs no import
    of modeling code.
    """
    sparse = llm_args.sparse_attention_config or getattr(
        model_config, "sparse_attention_config", None
    )
    if sparse is not None and sparse.get_kv_cache_offload_config() is not None:
        raise NoTarget("MiniMax-M3 sparse KV offload requires the built-in MSA implementation")
    pretrained_config = model_config.pretrained_config
    mapping = model_config.mapping
    spec_config = model_config.spec_config
    kv_cache_quant_algo = engine_kv_cache_quant_algo(model_config, llm_args)
    text_config = getattr(pretrained_config, "text_config", None)
    shape = (
        None
        if text_config is None
        else tuple(
            _field(text_config, name)
            for name in (
                "num_hidden_layers",
                "hidden_size",
                "num_local_experts",
                "intermediate_size",
                "num_attention_heads",
                "num_key_value_heads",
            )
        )
    )
    quant_algo = _quant_algo(pretrained_config)
    parallel = _parallel(mapping)
    layout_miss = _layout_mismatch(text_config)
    speculation = _eagle3_one_model_or_none(spec_config)
    kv_cache = kv_cache_quant_algo in (QuantAlgo.FP8, QuantAlgo.NVFP4)

    # MiniMax-M3 NVFP4 on 4 GB300s (sm103), tensor-parallel attention and
    # experts, one-model Eagle3 or no speculative decoding.
    if (
        compute_capability == _SM
        and shape == _SHAPE
        and layout_miss is None
        and quant_algo == QuantAlgo.MIXED_PRECISION
        and parallel == "tp4"
        and speculation
        and kv_cache
    ):
        from .minimax_m3_nvfp4__sm_103__tp4.modeling import ModelingV2MiniMaxM3Nvfp4Sm103Tp4

        return ModelingV2MiniMaxM3Nvfp4Sm103Tp4

    # The same checkpoint on 8 GB300s over two trays (sm103), tensor-parallel
    # attention and experts, one-model Eagle3 or no speculative decoding.
    if (
        compute_capability == _SM
        and shape == _SHAPE
        and layout_miss is None
        and quant_algo == QuantAlgo.MIXED_PRECISION
        and parallel == "tp8"
        and speculation
        and kv_cache
    ):
        from .minimax_m3_nvfp4__sm_103__tp8.modeling import ModelingV2MiniMaxM3Nvfp4Sm103Tp8

        return ModelingV2MiniMaxM3Nvfp4Sm103Tp8

    # The same checkpoint on 2 Rubin GPUs (sm107), tensor-parallel attention and
    # experts, one-model Eagle3 or no speculative decoding, at any batch size (decode rows 1..192).
    if (
        compute_capability == _SM_RUBIN
        and shape == _SHAPE
        and layout_miss is None
        and quant_algo == QuantAlgo.MIXED_PRECISION
        and parallel == "tp2"
        and speculation
        and kv_cache
    ):
        stale = [knob for knob in _REMOVED_TP2_KNOBS if knob in os.environ]
        if stale:
            raise ValueError(
                f"{', '.join(stale)}: removed; the MiniMax-M3 sm107 tp2 target serves every batch size (its "
                "wide-decode cells are part of it), so unset these variables"
            )
        # Its sparse layers run under a breakable prefill CUDA graph only with the five-way projection.
        if llm_args.prefill_cuda_graph_backend == PrefillCudaGraphBackend.BREAKABLE and not getattr(
            sparse, "fuse_qkv_index_projection", False
        ):
            raise NoTarget(
                "MiniMax-M3 sm107 tp2 supports prefill_cuda_graph_backend='breakable' only with "
                "fuse_qkv_index_projection"
            )
        from .minimax_m3_nvfp4__sm_107__tp2.modeling import ModelingV2MiniMaxM3Nvfp4Sm107Tp2

        return ModelingV2MiniMaxM3Nvfp4Sm107Tp2

    # The same checkpoint on 4 Rubin GPUs (sm107), tensor-parallel attention and
    # experts, one-model Eagle3 or no speculative decoding.
    if (
        compute_capability == _SM_RUBIN
        and shape == _SHAPE
        and layout_miss is None
        and quant_algo == QuantAlgo.MIXED_PRECISION
        and parallel == "tp4"
        and speculation
        and kv_cache
    ):
        from .minimax_m3_nvfp4__sm_107__tp4.modeling import ModelingV2MiniMaxM3Nvfp4Sm107Tp4

        return ModelingV2MiniMaxM3Nvfp4Sm107Tp4

    # The same checkpoint on 8 Rubin GPUs over two trays (sm107), tensor-parallel
    # attention and experts, one-model Eagle3 or no speculative decoding.
    if (
        compute_capability == _SM_RUBIN
        and shape == _SHAPE
        and layout_miss is None
        and quant_algo == QuantAlgo.MIXED_PRECISION
        and parallel == "tp8"
        and speculation
        and kv_cache
    ):
        from .minimax_m3_nvfp4__sm_107__tp8.modeling import ModelingV2MiniMaxM3Nvfp4Sm107Tp8

        return ModelingV2MiniMaxM3Nvfp4Sm107Tp8

    # MiniMax-M3.1-Flash (the same architecture class and shape, another checkpoint): on sm103 the DEP4 context
    # worker, the DEP16 / DEP32 generation worker and the TP4 / TP8 decode workers, and on Rubin GPUs (sm107):
    # tp2 / tp4 / tp8 with tensor-parallel attention and experts; the 2-rank context worker with EP2 experts and
    # tensor-parallel (tp2ctx) or attention-DP (dep2ctx) attention; the DEP4/8/16 generation worker (dep, built only
    # when modeling_v2 is set). A standalone MiniMax DSpark drafter or no speculative decoding.
    if shape == _SHAPE and _m31_mismatch(pretrained_config, text_config, quant_algo) is None:
        # Checked first: the sm107 generation worker has the same attention-DP EP4 layout.
        if compute_capability == _SM and _m31_sm103_dep4ctx_topology(mapping):
            sm103_dep4ctx_refused = _m31_sm103_dep4ctx_refused(
                llm_args, model_config, compute_capability, kv_cache_quant_algo, sparse
            )
            if sm103_dep4ctx_refused:
                raise NoTarget(
                    f"MiniMax-M3.1-Flash sm103 DEP4 context worker: {'; '.join(sm103_dep4ctx_refused)}; the "
                    "sm103 (GB300) DEP4 ModelCore serves the context server of a disaggregated deployment with "
                    "attention DP and EP4 MEGAMOE_CUTEDSL experts over 4 ranks and no expert load balancer, an "
                    "NVFP4 KV cache, the msa sparse attention with an NVFP4 index-K cache, the fused QKV and index "
                    "projection, index values off, top-16 blocks with 0 leading and 1 trailing forced block, head "
                    "and index dims 128 with a RoPE dim of 64, and no speculative decoding"
                )
            from .minimax_m3_1_flash_nvfp4__sm_103__dep4ctx.modeling import (
                ModelingV2MiniMaxM31FlashNvfp4Sm103Dep4ctx,
            )

            return ModelingV2MiniMaxM31FlashNvfp4Sm103Dep4ctx
        # The disaggregated generation worker on 16 or 32 GB300 GPUs (sm103): attention DP over every rank with the
        # experts split over all of them. The ModelCore's own checks are in its `deployment` module; importing it
        # loads the ModelCore's native ops (NoTarget when this build does not carry them), so it is imported only for
        # this topology.
        if (
            compute_capability == _SM
            and mapping.enable_attention_dp
            and mapping.world_size in _M31_SM103_DEP_WORLD_SIZES
        ):
            from .minimax_m3_1_flash_nvfp4__sm_103__dep import deployment as _sm103_dep

            if _sm103_dep.is_dep(mapping):
                sm103_dep_refused = _m31_sm103_dep_refused(
                    llm_args,
                    model_config,
                    compute_capability,
                    kv_cache_quant_algo,
                    sparse,
                    _sm103_dep,
                )
                if sm103_dep_refused:
                    raise NoTarget(
                        f"MiniMax-M3.1-Flash sm103 DEP{mapping.world_size} generation worker: "
                        f"{'; '.join(sm103_dep_refused)}; the ModelCore serves the generation server of a "
                        f"disaggregated deployment with attention DP and EP{mapping.world_size} "
                        f"{_sm103_dep.MOE_BACKEND} experts, an NVFP4 KV cache, the msa sparse attention with an NVFP4 "
                        "index-K cache, the fused QKV and index projection, and the standalone MiniMax DSpark drafter "
                        f"at max_draft_len {_sm103_dep.DRAFT_LEN}"
                    )
                from .minimax_m3_1_flash_nvfp4__sm_103__dep.modeling import (
                    ModelingV2MiniMaxM31FlashNvfp4Sm103Dep,
                )

                return ModelingV2MiniMaxM31FlashNvfp4Sm103Dep
        # The disaggregated decode worker on 4 GB300 GPUs (sm103): tensor-parallel attention and experts (MoE TP4).
        # Its checks are in its `deployment` module, imported only for this topology for the same reason.
        if compute_capability == _SM and parallel == "tp4":
            from .minimax_m3_1_flash_nvfp4__sm_103__tp4 import deployment as _sm103_tp4

            sm103_tp4_refused = _sm103_tp4.refused(
                compute_capability,
                mapping,
                getattr(llm_args.moe_config, "backend", None),
                kv_cache_quant_algo == QuantAlgo.NVFP4,
                sparse,
                spec_config,
                _m31_speculation_mismatch(spec_config),
                llm_args.max_batch_size,
                llm_args.cuda_graph_config,
                text_config,
            )
            if sm103_tp4_refused:
                raise NoTarget(
                    f"MiniMax-M3.1-Flash sm103 TP4 decode worker: {'; '.join(sm103_tp4_refused)}; the ModelCore runs "
                    "4 ranks of tensor-parallel attention and experts with the TRTLLM MoE backend, an NVFP4 KV cache, "
                    "the msa sparse attention with an NVFP4 index-K cache, the fused QKV and index projection and "
                    "top-16 blocks with 0 leading and 1 trailing forced block, the standalone MiniMax DSpark "
                    f"drafter at max_draft_len {_sm103_tp4.DRAFT_LEN} and max_batch_size up to "
                    f"{_sm103_tp4.MAX_BATCH_SIZE} on decode CUDA graphs"
                )
            from .minimax_m3_1_flash_nvfp4__sm_103__tp4.modeling import (
                ModelingV2MiniMaxM31FlashNvfp4Sm103Tp4,
            )

            return ModelingV2MiniMaxM31FlashNvfp4Sm103Tp4
        # The disaggregated decode worker on 8 GB300 GPUs over two trays (sm103): tensor-parallel attention and
        # experts (MoE TP8), at the one request per step its decode CUDA graph is captured for.
        if compute_capability == _SM and parallel == "tp8":
            from .minimax_m3_1_flash_nvfp4__sm_103__tp8 import deployment as _sm103_tp8

            sm103_tp8_refused = _sm103_tp8.refused(
                compute_capability,
                mapping,
                getattr(llm_args.moe_config, "backend", None),
                kv_cache_quant_algo == QuantAlgo.NVFP4,
                sparse,
                spec_config,
                _m31_speculation_mismatch(spec_config),
                llm_args.max_batch_size,
            )
            if sm103_tp8_refused:
                raise NoTarget(
                    f"MiniMax-M3.1-Flash sm103 TP8 decode worker: {'; '.join(sm103_tp8_refused)}; the ModelCore runs "
                    "8 ranks of tensor-parallel attention and experts with the TRTLLM MoE backend, an NVFP4 KV cache, "
                    "the msa sparse attention with an NVFP4 index-K cache, the fused QKV and index projection and "
                    "top-16 blocks with 0 leading and 1 trailing forced block, the standalone MiniMax DSpark "
                    f"drafter at max_draft_len {_sm103_tp8.DRAFT_LEN} and max_batch_size "
                    f"{_sm103_tp8.MAX_BATCH_SIZE}"
                )
            from .minimax_m3_1_flash_nvfp4__sm_103__tp8.modeling import (
                ModelingV2MiniMaxM31FlashNvfp4Sm103Tp8,
            )

            return ModelingV2MiniMaxM31FlashNvfp4Sm103Tp8
        m31_topology = _m31_topology(mapping)
        m31_refused = _m31_refused(
            compute_capability, m31_topology, kv_cache_quant_algo, spec_config
        )
        if not m31_refused and m31_topology == "tp2":
            # Its sparse layers run under a breakable prefill CUDA graph only with the five-way projection.
            if (
                llm_args.prefill_cuda_graph_backend == PrefillCudaGraphBackend.BREAKABLE
                and not getattr(sparse, "fuse_qkv_index_projection", False)
            ):
                raise NoTarget(
                    "MiniMax-M3.1-Flash sm107 tp2 supports prefill_cuda_graph_backend='breakable' only "
                    "with fuse_qkv_index_projection"
                )
            from .minimax_m3_1_flash_nvfp4__sm_107__tp2.modeling import (
                ModelingV2MiniMaxM31FlashNvfp4Sm107Tp2,
            )

            return ModelingV2MiniMaxM31FlashNvfp4Sm107Tp2
        if not m31_refused and m31_topology == "tp4":
            from .minimax_m3_1_flash_nvfp4__sm_107__tp4.modeling import (
                ModelingV2MiniMaxM31FlashNvfp4Sm107Tp4,
            )

            return ModelingV2MiniMaxM31FlashNvfp4Sm107Tp4
        if not m31_refused and m31_topology == "tp8":
            from .minimax_m3_1_flash_nvfp4__sm_107__tp8.modeling import (
                ModelingV2MiniMaxM31FlashNvfp4Sm107Tp8,
            )

            return ModelingV2MiniMaxM31FlashNvfp4Sm107Tp8
        if not m31_refused and m31_topology == "tp2ctx":
            from .minimax_m3_1_flash_nvfp4__sm_107__tp2ctx.modeling import (
                ModelingV2MiniMaxM31FlashNvfp4Sm107Tp2ctx,
            )

            return ModelingV2MiniMaxM31FlashNvfp4Sm107Tp2ctx
        if not m31_refused and m31_topology == "dep2ctx":
            from .minimax_m3_1_flash_nvfp4__sm_107__dep2ctx.modeling import (
                ModelingV2MiniMaxM31FlashNvfp4Sm107Dep2ctx,
            )

            return ModelingV2MiniMaxM31FlashNvfp4Sm107Dep2ctx
        if not m31_refused and m31_topology == "dep":
            require_checkpoint_router(llm_args)
            _check_m31_dep(model_config, text_config)
            from .minimax_m3_1_flash_nvfp4__sm_107__dep.modeling import (
                ModelingV2MiniMaxM31FlashNvfp4Sm107Dep,
            )

            return ModelingV2MiniMaxM31FlashNvfp4Sm107Dep
        raise NoTarget(
            f"MiniMax-M3.1-Flash: {'; '.join(m31_refused)}; got compute capability {compute_capability}, parallel "
            f"ws={mapping.world_size} tp={mapping.tp_size} pp={mapping.pp_size} cp={mapping.cp_size} "
            f"moe_tp={mapping.moe_tp_size} moe_ep={mapping.moe_ep_size} "
            f"attention_dp={mapping.enable_attention_dp}, speculative decoding "
            f"{spec_config.spec_dec_mode.name if spec_config is not None else 'off'}"
            f", KV cache {kv_cache_quant_algo or 'bf16'}; the MiniMax-M3.1-Flash targets run on sm107 (Rubin) "
            "with 2, 4 or 8 ranks of tensor-parallel attention and experts, 2 ranks of tensor-parallel or "
            "attention-DP attention with EP2 experts (the context worker), or attention DP with expert "
            "parallelism over 4, 8 or 16 ranks, with a standalone MiniMax DSpark drafter or no speculative "
            "decoding, and an FP8 or NVFP4 KV cache"
        )

    raise NoTarget(
        f"compute capability {compute_capability}, text_config shape {shape}"
        f"{f' ({layout_miss})' if layout_miss else ''}, "
        f"quantization {quant_algo.name if quant_algo is not None else 'none'}, parallel "
        f"ws={mapping.world_size} tp={mapping.tp_size} pp={mapping.pp_size} cp={mapping.cp_size} "
        f"moe_tp={mapping.moe_tp_size} moe_ep={mapping.moe_ep_size} "
        f"attention_dp={mapping.enable_attention_dp}, speculative decoding "
        f"{spec_config.spec_dec_mode.name if spec_config is not None else 'off'}"
        f", KV cache {kv_cache_quant_algo or 'bf16'}; the "
        "minimax_m3 targets are the MiniMax-M3 NVFP4 checkpoint on sm103 (GB300) with 4 or 8 ranks, or on sm107 "
        "(Rubin) with 2, 4 or 8 ranks, of tensor-parallel attention and experts, with one-model Eagle3 or no "
        "speculative decoding, and an FP8 or NVFP4 KV cache"
    )
