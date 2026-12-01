# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What each MiniMax-M3 ModelCore checks before its weights load: the body of its ``check_deployment``.

``routing.route`` picks the core from the family-wide facts (architecture, checkpoint fingerprint, quantization,
parallel layout, speculative mode, GPU family and KV cache) and then calls that core's ``check_deployment``, which
calls ``check`` with the core's directory name. ``CORE_CHECKS`` states, per core, what the core runs; ``check``
raises ``NoTarget`` naming every fact of the deployment the core does not run, so ``modeling_v2='auto'`` falls back
to the built-in implementation and ``'require'`` fails with that reason before any weight is read.

Validation only (MV2 rule 2 lets config interpretation be family code); kept free of modeling imports so routing
and its tests read it on CPU.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Optional, Tuple

from tensorrt_llm.quantization.mode import QuantAlgo

from ..._router_index import NoTarget, engine_kv_cache_quant_algo

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

_SM103 = (10, 3)
_SM107 = (10, 7)

# The standalone MiniMax DSpark drafter the MiniMax-M3.1-Flash cores serve: its architecture, the target layers it
# reads and its geometry, as its config.json declares them.
_DSPARK_ARCH = "DSparkMiniMaxDraftModel"
_DSPARK_GEOMETRY = dict(hidden_size=6144, vocab_size=200064, num_key_value_heads=4, head_dim=128)
_DSPARK_TARGET_LAYERS = [3, 17, 31, 45, 59]

# The MoE backend the M3.1 DEP generation core is written for (its MegaMoE CuteDSL fused-communication MoE).
DEP_MOE_BACKEND = "MEGAMOE_CUTEDSL"


@dataclass(frozen=True)
class CoreChecks:
    """What one core runs, beyond what routing already matched.

    ``msa_indexer_kv_dtypes``: the decode cores' runtime: the MSA implementation of the MiniMax-M3 sparse attention
    with one of these indexer dtypes. ``ctx_runtime``: the context cores' runtime (the built-in model's MiniMax-M3
    sparse-attention rules) and per-head QK norms. ``attention_dp``: attention DP on (dep2ctx). ``moe_backend``: the
    one MoE backend the core runs (dep). ``speculation``: ``"eagle3"`` (the MiniMax-M3 cores' linear one-model
    Eagle3 with a llama3 drafter) or ``"dspark"`` (the M3.1 cores' standalone MiniMax DSpark drafter).
    ``generation_worker``: the core can be a disaggregated generation worker, which does not receive a windowed
    drafter's KV from the context worker.
    """

    sm: Tuple[int, int]
    speculation: str
    msa_indexer_kv_dtypes: Tuple[str, ...] = ()
    ctx_runtime: bool = False
    attention_dp: bool = False
    moe_backend: Optional[str] = None
    generation_worker: bool = True


_FP8_INDEXER = ("fp8",)
CORE_CHECKS = {
    "minimax_m3_nvfp4__sm_103__tp4": CoreChecks(_SM103, "eagle3", _FP8_INDEXER),
    "minimax_m3_nvfp4__sm_103__tp8": CoreChecks(_SM103, "eagle3", _FP8_INDEXER),
    "minimax_m3_nvfp4__sm_107__tp2": CoreChecks(_SM107, "eagle3", _FP8_INDEXER),
    "minimax_m3_nvfp4__sm_107__tp4": CoreChecks(_SM107, "eagle3", _FP8_INDEXER),
    "minimax_m3_nvfp4__sm_107__tp8": CoreChecks(_SM107, "eagle3", _FP8_INDEXER),
    # tp2 also takes the aggregated deployment's opt-in NVFP4 index-K cache (AGG_NVFP4_INDEXK).
    "minimax_m3_1_flash_nvfp4__sm_107__tp2": CoreChecks(_SM107, "dspark", ("fp8", "nvfp4")),
    "minimax_m3_1_flash_nvfp4__sm_107__tp4": CoreChecks(_SM107, "dspark", _FP8_INDEXER),
    "minimax_m3_1_flash_nvfp4__sm_107__tp8": CoreChecks(_SM107, "dspark", _FP8_INDEXER),
    "minimax_m3_1_flash_nvfp4__sm_107__tp2ctx": CoreChecks(
        _SM107, "dspark", ctx_runtime=True, generation_worker=False
    ),
    "minimax_m3_1_flash_nvfp4__sm_107__dep2ctx": CoreChecks(
        _SM107, "dspark", ctx_runtime=True, attention_dp=True, generation_worker=False
    ),
    "minimax_m3_1_flash_nvfp4__sm_107__dep": CoreChecks(
        _SM107, "dspark", moe_backend=DEP_MOE_BACKEND
    ),
}


def _msa_runtime(model_config: ModelConfig, indexer_kv_dtypes: Tuple[str, ...]) -> List[str]:
    """The decode cores' runtime, which the checkpoint does not carry: the MiniMax-M3 MSA backend (it owns the step
    metadata and the index-K cache, for the fused five-way QKV/index projection or the separate ones) with an
    ``indexer_kv_dtypes`` indexer. The KV cache is routing's."""
    sparse = model_config.sparse_attention_config
    if (
        sparse is None
        or getattr(sparse, "algorithm", None) != "minimax_m3"
        or sparse.implementation != "msa"
    ):
        return [
            "this MiniMax-M3 target requires sparse_attention_config.algorithm='minimax_m3' with implementation='msa'"
        ]
    if getattr(sparse, "indexer_kv_dtype", None) not in indexer_kv_dtypes:
        if indexer_kv_dtypes == _FP8_INDEXER:
            return [
                "this MiniMax-M3 target requires sparse_attention_config.indexer_kv_dtype='fp8'"
            ]
        return [
            "this MiniMax-M3 target requires sparse_attention_config.indexer_kv_dtype='fp8' (or the agg opt-in "
            "'nvfp4', AGG_NVFP4_INDEXK)"
        ]
    return []


def _ctx_runtime(model_config: ModelConfig, kv_cache: Any) -> List[str]:
    """The context cores' runtime: the built-in model's MiniMax-M3 sparse-attention rules (the backend that owns the
    metadata and the index cache, MSA for an NVFP4 KV cache or the fused QKV/index projection), and the per-head QK
    norms their attention layer implements."""
    reasons = []
    sparse = model_config.sparse_attention_config
    if sparse is None or getattr(sparse, "algorithm", None) != "minimax_m3":
        reasons.append(
            "MiniMax-M3 requires sparse_attention_config.algorithm='minimax_m3' to create its KV-cache manager and "
            "prepare attn_metadata.minimax_m3"
        )
    else:
        implementation = sparse.implementation
        if kv_cache == QuantAlgo.NVFP4 and implementation != "msa":
            reasons.append(
                "MiniMax-M3 NVFP4 KV cache requires sparse_attention_config.implementation='msa'"
            )
        if getattr(sparse, "fuse_qkv_index_projection", False):
            if implementation != "msa":
                reasons.append(
                    "MiniMax-M3 fuse_qkv_index_projection=True requires the 'msa' implementation"
                )
            if getattr(sparse, "indexer_kv_dtype", None) not in ("fp8", "nvfp4"):
                reasons.append(
                    "MiniMax-M3 fuse_qkv_index_projection=True requires indexer_kv_dtype='fp8' or 'nvfp4'"
                )
            if kv_cache not in (QuantAlgo.FP8, QuantAlgo.NVFP4):
                reasons.append(
                    "MiniMax-M3 fuse_qkv_index_projection=True requires an FP8 or NVFP4 main KV cache"
                )
    text = getattr(model_config.pretrained_config, "text_config", None)
    # A text config without the field reads as the per-layer norm, as the attention layer reads it.
    if isinstance(text, dict):
        qk_norm_type = text.get("qk_norm_type", "per_layer")
    else:
        qk_norm_type = getattr(text, "qk_norm_type", "per_layer")
    if qk_norm_type != "per_head":
        reasons.append(
            f"MiniMaxM3Attention only supports qk_norm_type='per_head', got {qk_norm_type!r}"
        )
    return reasons


def _eagle3(model_config: ModelConfig) -> List[str]:
    """The MiniMax-M3 cores' speculation: none, or linear one-model Eagle3 with a one-layer Llama-style drafter (per-
    layer fc_norms over several captured layers, the target's hidden size and vocabulary, no biases) whose attention
    backend fuses RoPE and QKV. Reads the drafter checkpoint's config, as the drafter's construction does."""
    spec = model_config.spec_config
    if spec is None:
        return []
    mode = spec.spec_dec_mode
    if (
        not mode.use_one_engine()
        or not mode.is_eagle3_one_model()
        or spec.eagle3_model_arch != "llama3"
        or getattr(spec, "use_dynamic_tree", False)
    ):
        return [
            "this MiniMax-M3 target speculates with linear one-model Eagle3 (llama3 drafter) only"
        ]
    from tensorrt_llm._torch.attention.backends.utils import get_attention_backend
    from tensorrt_llm._torch.model_config import ModelConfig

    reasons = []
    cfg = ModelConfig.from_pretrained(
        spec.speculative_model, trust_remote_code=True
    ).pretrained_config
    eagle = getattr(cfg, "eagle_config", None) or {}
    draft_vocab_size = getattr(cfg, "draft_vocab_size", None)
    if draft_vocab_size is None:
        draft_vocab_size = cfg.vocab_size
    if (
        int(cfg.num_hidden_layers) != 1
        or eagle.get("eh_proj_before_attn", False)
        or eagle.get("norm_before_fc", False)
        or not getattr(cfg, "fc_norm", False)
        or getattr(cfg, "kv_lora_rank", None)
        or int(spec.num_capture_layers) <= 1
        or int(getattr(cfg, "target_hidden_size", cfg.hidden_size)) != int(cfg.hidden_size)
        or draft_vocab_size != cfg.vocab_size
        or getattr(cfg, "attention_bias", False)
        or getattr(cfg, "mlp_bias", False)
        or getattr(cfg, "bias", False)
        or getattr(cfg, "tie_word_embeddings", False)
    ):
        reasons.append(
            "this MiniMax-M3 target drafts with a one-layer Llama-style Eagle3 drafter with per-layer fc_norms "
            "over several captured layers, the target's hidden size and vocabulary and no biases"
        )
    # The drafter's attention is the engine backend's own class (no sparse parameters).
    attention = get_attention_backend(model_config.attn_backend)
    if not attention.support_fused_rope() or not attention.support_fused_qkv():
        reasons.append(
            f"the drafter's attention backend {attention.__name__} must fuse RoPE and QKV"
        )
    return reasons


def _dspark_config(spec_config: Any) -> Tuple[Optional[dict], Optional[str]]:
    """The standalone DSpark drafter checkpoint's config.json, or why there is none to read."""
    if getattr(spec_config, "draft_is_embedded_in_target", False):
        return None, "a DSpark drafter embedded in the target checkpoint"
    path = getattr(spec_config, "speculative_model", None)
    if path is None:
        return None, "no DSpark drafter checkpoint (speculative_model)"
    try:
        with open(Path(path) / "config.json") as f:
            return json.load(f), None
    except (OSError, ValueError) as err:
        return None, f"the DSpark drafter's config.json is not readable ({err})"


def _dspark_window(cfg: dict) -> Optional[int]:
    """The DSpark drafter's attention window as its ``config.json`` declares it, or None for full attention.

    A window from ``dflash_config`` (``use_swa`` with ``swa_window_size``) or from ``sliding_window`` (unless
    ``use_sliding_window`` is false or ``layer_types`` names no sliding layer) counts.
    """
    text = cfg.get("text_config") or {}

    def field(name):
        return text.get(name, cfg.get(name))

    def positive_int(value) -> bool:
        return isinstance(value, int) and not isinstance(value, bool) and value > 0

    dflash = field("dflash_config")
    if (
        isinstance(dflash, dict)
        and dflash.get("use_swa")
        and positive_int(dflash.get("swa_window_size"))
    ):
        return dflash["swa_window_size"]
    window = field("sliding_window")
    layer_types = field("layer_types")
    if field("use_sliding_window") is False or not positive_int(window):
        return None
    if layer_types and not any("sliding" in str(layer_type).lower() for layer_type in layer_types):
        return None
    return window


def _disagg_generation(llm_args: TorchLlmArgs) -> bool:
    """Whether this worker is a disaggregated generation worker: the generation role, or a KV cache transceiver
    without the context role."""
    role = os.environ.get("TRTLLM_DISAGG_ROLE", "").strip().lower()
    if role.startswith(("generation", "gen")):
        return True
    return llm_args.cache_transceiver_config is not None and not role.startswith(("context", "ctx"))


def _dspark(spec_config: Any, llm_args: TorchLlmArgs, generation_worker: bool) -> List[str]:
    """The M3.1 cores' drafter: none, or the standalone MiniMax DSpark drafter (routing matched the mode) whose
    config.json declares the architecture, target layers and geometry above, and whose attention window, if any,
    this engine can serve."""
    if spec_config is None:
        return []
    cfg, unreadable = _dspark_config(spec_config)
    if unreadable is not None:
        return [unreadable]
    text = cfg.get("text_config") or {}

    def field(name):
        return text.get(name, cfg.get(name))

    arches = cfg.get("architectures") or text.get("architectures") or []
    if not arches or arches[0] != _DSPARK_ARCH:
        return [f"drafter architecture {arches[:1]}, not {_DSPARK_ARCH}"]
    if list(field("dspark_target_layer_ids") or []) != _DSPARK_TARGET_LAYERS:
        return [
            f"drafter target layers {field('dspark_target_layer_ids')}, not {_DSPARK_TARGET_LAYERS}"
        ]
    for name, want in _DSPARK_GEOMETRY.items():
        if field(name) != want:
            return [f"drafter {name} {field(name)}, not {want}"]
    reasons = []
    window = _dspark_window(cfg)
    max_seq_len = getattr(llm_args, "max_seq_len", None)
    windowed = window is not None and (max_seq_len is None or window < max_seq_len)
    if (
        windowed
        and llm_args.enable_chunked_prefill
        and llm_args.kv_cache_config.host_cache_size in (None, 0)
    ):
        reasons.append(
            f"a DSpark drafter with a {window}-token window, chunked prefill and no host KV cache, whose separate "
            "draft pool needs a history-first resize this engine does not have"
        )
    if windowed and generation_worker and _disagg_generation(llm_args):
        reasons.append(
            f"a disaggregated generation worker with a {window}-token DSpark draft window, which this engine does "
            "not carry from the context worker"
        )
    return reasons


def check(
    core: str,
    model_config: ModelConfig,
    llm_args: TorchLlmArgs,
    compute_capability: Tuple[int, int],
) -> None:
    """Raise ``NoTarget`` naming every fact of this deployment that ``core`` (a ``CORE_CHECKS`` key) does not run."""
    want = CORE_CHECKS[core]
    mapping = model_config.mapping
    kv_cache = engine_kv_cache_quant_algo(model_config, llm_args)
    reasons = []
    if tuple(compute_capability) != want.sm:
        reasons.append(
            f"compute capability {tuple(compute_capability)}; this target is built for sm_{want.sm[0]}{want.sm[1]}"
        )
    if want.attention_dp and mapping.tp_size > 1 and not mapping.enable_attention_dp:
        reasons.append(
            f"the MiniMax-M3.1 dep2ctx target runs attention DP (no TP all-reduce); got tp {mapping.tp_size} "
            "with attention DP off"
        )
    if want.moe_backend is not None:
        if str(model_config.moe_backend).upper() != want.moe_backend:
            reasons.append(f"moe_backend {model_config.moe_backend}, not {want.moe_backend}")
        if getattr(mapping, "enable_lm_head_tp_in_adp", False):
            reasons.append(
                "enable_lm_head_tp_in_adp is set (the DSpark drafter refuses a vocab-sharded head under ADP)"
            )
    if want.msa_indexer_kv_dtypes:
        reasons += _msa_runtime(model_config, want.msa_indexer_kv_dtypes)
    if want.msa_indexer_kv_dtypes and kv_cache not in (QuantAlgo.FP8, QuantAlgo.NVFP4):
        reasons.append("this MiniMax-M3 target requires an FP8 or NVFP4 KV cache")
    if want.ctx_runtime:
        reasons += _ctx_runtime(model_config, kv_cache)
    if want.speculation == "eagle3":
        reasons += _eagle3(model_config)
    else:
        reasons += _dspark(model_config.spec_config, llm_args, want.generation_worker)
    if reasons:
        raise NoTarget(f"{core}: {'; '.join(reasons)}")
