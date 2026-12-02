# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What each minimax_m3 ModelCore serves: one ``check_<ModelCore>`` per ModelCore, and the checks they share.

``route`` picks the ModelCore from the checkpoint, the GPU and the parallel layout, then calls its check here. The
check raises ``NoTarget`` naming every reason the ModelCore does not serve the deployment, before any weight is read:
under ``auto`` the engine then builds the built-in MiniMax-M3 model, under ``require`` it reports the reasons. Each
check reads the model config, the engine arguments and, with speculation, the drafter checkpoint's config.

This module imports no ModelCore. The M3.1 ModelCore packages load the family library when they are imported, so a
check that lived in one of them could not run before routing decided on it (nor on a host without the library).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Optional, Sequence

from tensorrt_llm.llmapi.llm_args import EagleDecodingConfig, PrefillCudaGraphBackend
from tensorrt_llm.quantization.mode import QuantAlgo

from ..._router_index import NoTarget, engine_kv_cache_quant_algo

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

# The MoE backend the M3.1 DEP generation worker is built on (its experts run MegaMoE).
DEP_MOE_BACKEND = "MEGAMOE_CUTEDSL"

# The standalone MiniMax DSpark drafter the M3.1 ModelCores run: its architecture, the target layers it reads and its
# geometry, as its config.json declares them.
_DSPARK_ARCH = "DSparkMiniMaxDraftModel"
_DSPARK_GEOMETRY = dict(hidden_size=6144, vocab_size=200064, num_key_value_heads=4, head_dim=128)
_DSPARK_TARGET_LAYERS = [3, 17, 31, 45, 59]


def _decline(checkpoint: str, model_core: str, reasons: Sequence[str]) -> None:
    if reasons:
        raise NoTarget(f"{checkpoint}: {'; '.join(reasons)} (the {model_core} target)")


def sparse_config(model_config: ModelConfig, llm_args: TorchLlmArgs) -> Any:
    """The sparse-attention runtime the ModelCore is built with: the engine argument, else the model config's."""
    return llm_args.sparse_attention_config or getattr(
        model_config, "sparse_attention_config", None
    )


# ---------------------------------------------------------------------------------------------------------- runtime


def kv_cache(model_config: ModelConfig, llm_args: TorchLlmArgs) -> List[str]:
    """An FP8 or NVFP4 main KV cache, as the engine will run it (``kv_cache_config.dtype`` over the checkpoint's)."""
    algo = engine_kv_cache_quant_algo(model_config, llm_args)
    if algo in (QuantAlgo.FP8, QuantAlgo.NVFP4):
        return []
    return [f"a KV cache other than FP8 or NVFP4 (KV cache {algo or 'bf16'})"]


def _builds_sparse_backend(attn_backend: str) -> bool:
    """Whether ``create_attention`` builds the MiniMax-M3 sparse backend under ``attn_backend``.

    TRTLLM and VANILLA (and FLASHINFER where it is installed) dispatch the minimax_m3 sparse params to it; any other
    name falls back to the plain TRTLLM backend (``get_attention_backend``).
    """
    name = str(attn_backend).upper()
    if name in ("TRTLLM", "VANILLA"):
        return True
    if name == "FLASHINFER":
        from tensorrt_llm._torch.flashinfer_utils import IS_FLASHINFER_AVAILABLE

        return bool(IS_FLASHINFER_AVAILABLE)
    return False


def msa_runtime(
    model_config: ModelConfig, llm_args: TorchLlmArgs, indexers: Sequence[str] = ("fp8",)
) -> List[str]:
    """The MiniMax-M3 MSA backend (it owns the step metadata and the index-K cache) with an ``indexers`` indexer, on
    every layer: what the ModelCores' own decode kernels are written for."""
    sparse = sparse_config(model_config, llm_args)
    if sparse is None:
        return [
            "no sparse_attention_config (the target runs algorithm='minimax_m3' with implementation='msa')"
        ]
    reasons = []
    algorithm, implementation = (
        getattr(sparse, "algorithm", None),
        getattr(sparse, "implementation", None),
    )
    if (algorithm, implementation) != ("minimax_m3", "msa"):
        reasons.append(
            f"sparse attention {algorithm!r} with implementation {implementation!r}, not 'minimax_m3' with 'msa'"
        )
    indexer = getattr(sparse, "indexer_kv_dtype", None)
    if indexer not in indexers:
        reasons.append(
            f"sparse_attention_config.indexer_kv_dtype {indexer!r}, not {' or '.join(map(repr, indexers))}"
        )
    attn_backend = getattr(model_config, "attn_backend", "TRTLLM")
    if not _builds_sparse_backend(attn_backend):
        reasons.append(
            f"attn_backend {attn_backend!r}, which does not build the MiniMax-M3 MSA backend"
        )
    return reasons


def builtin_sparse_runtime(model_config: ModelConfig, llm_args: TorchLlmArgs) -> List[str]:
    """The sparse-attention runtime the built-in MiniMax-M3 model accepts (its own construction check, which the
    context and DEP ModelCores build on): the minimax_m3 algorithm; MSA under an NVFP4 KV cache; MSA and an FP8 or
    NVFP4 indexer under the fused QKV/index projection."""
    sparse = sparse_config(model_config, llm_args)
    if sparse is None or getattr(sparse, "algorithm", None) != "minimax_m3":
        return ["sparse_attention_config other than algorithm='minimax_m3'"]
    reasons = []
    implementation = getattr(sparse, "implementation", None)
    kv = engine_kv_cache_quant_algo(model_config, llm_args)
    if kv == QuantAlgo.NVFP4 and implementation != "msa":
        reasons.append(
            f"an NVFP4 KV cache with sparse implementation {implementation!r}, not 'msa'"
        )
    if getattr(sparse, "fuse_qkv_index_projection", False):
        if implementation != "msa":
            reasons.append(
                f"the fused QKV/index projection with sparse implementation {implementation!r}"
            )
        if getattr(sparse, "indexer_kv_dtype", None) not in ("fp8", "nvfp4"):
            reasons.append(
                f"the fused QKV/index projection with indexer_kv_dtype {getattr(sparse, 'indexer_kv_dtype', None)!r}"
            )
    return reasons


def prefill_graphs(
    model_config: ModelConfig, llm_args: TorchLlmArgs, breakable: str = "never"
) -> List[str]:
    """The prefill CUDA graphs the ModelCore's prefill layers are written for: none or piecewise ones, and breakable
    ones (eager breaks between captured segments) where ``breakable`` says: ``"never"``, or ``"fused"`` (only with the
    five-way QKV/index projection, whose attention boundary breaks the graph itself)."""
    if getattr(llm_args, "prefill_cuda_graph_backend", None) != PrefillCudaGraphBackend.BREAKABLE:
        return []
    if breakable == "fused":
        sparse = sparse_config(model_config, llm_args)
        if sparse is not None and getattr(sparse, "fuse_qkv_index_projection", False):
            return []
        return [
            "prefill_cuda_graph_backend='breakable' without fuse_qkv_index_projection (the unfused projection is "
            "not written for breakable prefill CUDA graphs)"
        ]
    return [
        "prefill_cuda_graph_backend='breakable' (the target's layers are not written for breakable prefill CUDA "
        "graphs)"
    ]


def _text_field(text: Any, name: str, default: Any = None) -> Any:
    value = text.get(name) if isinstance(text, dict) else getattr(text, name, None)
    return default if value is None else value


def builtin_layers(model_config: ModelConfig, llm_args: TorchLlmArgs) -> List[str]:
    """The text model the built-in MiniMax-M3 layers build (their own construction checks): per-head QK norms, a MoE
    layer list over every layer and, under the fused QKV/index projection, as many index heads as KV heads, of the
    attention head width."""
    text = getattr(model_config.pretrained_config, "text_config", None) or {}
    reasons = []
    qk_norm = _text_field(text, "qk_norm_type", "per_layer")
    if qk_norm != "per_head":
        reasons.append(f"qk_norm_type {qk_norm!r}, not 'per_head'")
    layers = int(_text_field(text, "num_hidden_layers", 0))
    moe_freq = _text_field(text, "moe_layer_freq")
    if moe_freq is not None and len(moe_freq) != layers:
        reasons.append(f"moe_layer_freq of {len(moe_freq)} layers, not {layers}")
    sparse = sparse_config(model_config, llm_args)
    if sparse is not None and getattr(sparse, "fuse_qkv_index_projection", False):
        layout = _text_field(text, "sparse_attention_config", {})
        index_heads = int(layout.get("sparse_num_index_heads", 4))
        index_dim = int(layout.get("sparse_index_dim", 128))
        kv_heads = int(_text_field(text, "num_key_value_heads", 0))
        head_dim = _text_field(text, "head_dim")
        if not isinstance(head_dim, int):
            head_dim = int(_text_field(text, "hidden_size", 0)) // int(
                _text_field(text, "num_attention_heads", 1)
            )
        if (index_heads, index_dim) != (kv_heads, head_dim):
            reasons.append(
                f"the fused QKV/index projection over {index_heads} index heads of {index_dim}, not the "
                f"{kv_heads} KV heads of {head_dim}"
            )
    return reasons


def engine_defaults() -> List[str]:
    """The engine defaults the M3.1 ModelCores run on where this engine has no hook for them (zeroed MSA KV pool)."""
    from .runtime_hooks_compat import missing_defaults

    return missing_defaults()


def megamoe_dep(model_config: ModelConfig) -> List[str]:
    """The DEP worker's MoE backend, and a whole LM head on every attention-DP rank."""
    reasons = []
    backend = getattr(model_config, "moe_backend", None)
    if str(backend).upper() != DEP_MOE_BACKEND:
        reasons.append(f"moe_backend {backend}, not {DEP_MOE_BACKEND}")
    if getattr(model_config.mapping, "enable_lm_head_tp_in_adp", False):
        reasons.append(
            "enable_lm_head_tp_in_adp is set (the DSpark drafter refuses a vocab-sharded head under ADP)"
        )
    return reasons


# ------------------------------------------------------------------------------------------------------- speculation


def eagle3_one_model(model_config: ModelConfig) -> List[str]:
    """No speculation, or linear one-model Eagle3 with a one-layer llama3 drafter of the target's width."""
    spec = model_config.spec_config
    if spec is None:
        return []
    mode = spec.spec_dec_mode
    if not (isinstance(spec, EagleDecodingConfig) and mode.is_eagle3_one_model()):
        return [f"speculative decoding {mode.name}, not one-model Eagle3"]
    if (
        not mode.use_one_engine()
        or spec.eagle3_model_arch != "llama3"
        or getattr(spec, "use_dynamic_tree", False)
    ):
        return [
            f"Eagle3 with drafter architecture {spec.eagle3_model_arch!r} and dynamic tree "
            f"{getattr(spec, 'use_dynamic_tree', False)}, not linear one-model Eagle3 with a llama3 drafter"
        ]
    return _eagle3_drafter(model_config, spec)


def _eagle3_drafter(model_config: ModelConfig, spec: Any) -> List[str]:
    """The Eagle3 drafter checkpoint the ModelCore's drafter is written for, read as the engine reads it."""
    from tensorrt_llm._torch.attention.backends.utils import get_attention_backend
    from tensorrt_llm._torch.model_config import hf_remote_code_lock
    from tensorrt_llm._torch.models.modeling_speculative import _ensure_draft_vocab_size
    from tensorrt_llm._torch.pyexecutor.config_utils import load_pretrained_config

    reasons = []
    try:
        # The drafter loader's own lock: every rank reads this config, as each later builds the drafter.
        with hf_remote_code_lock():
            cfg = load_pretrained_config(spec.speculative_model, trust_remote_code=True)
    except (OSError, ValueError) as err:
        return [f"the Eagle3 drafter's config is not readable ({err})"]
    _ensure_draft_vocab_size(cfg)
    eagle = getattr(cfg, "eagle_config", None) or {}
    if (
        int(cfg.num_hidden_layers) != 1
        or eagle.get("eh_proj_before_attn", False)
        or eagle.get("norm_before_fc", False)
        or not getattr(cfg, "fc_norm", False)
        or getattr(cfg, "kv_lora_rank", None)
        or spec.num_capture_layers <= 1
        or int(getattr(cfg, "target_hidden_size", cfg.hidden_size)) != int(cfg.hidden_size)
        or cfg.draft_vocab_size != cfg.vocab_size
        or getattr(cfg, "attention_bias", False)
        or getattr(cfg, "mlp_bias", False)
        or getattr(cfg, "bias", False)
        or getattr(cfg, "tie_word_embeddings", False)
    ):
        reasons.append(
            "an Eagle3 drafter other than a one-layer Llama-style drafter with per-layer fc_norms over several "
            "captured layers, the target's hidden size and vocabulary and no biases"
        )
    backend = get_attention_backend(getattr(model_config, "attn_backend", "TRTLLM"))
    if not backend.support_fused_rope() or not backend.support_fused_qkv():
        reasons.append(
            f"the drafter's attention backend {backend.__name__} does not fuse RoPE and QKV"
        )
    return reasons


def _dspark_config(spec: Any) -> dict:
    with open(Path(spec.speculative_model) / "config.json") as f:
        return json.load(f)


def _dspark_mismatch(spec: Any) -> Optional[str]:
    """Why the speculation is not a standalone MiniMax DSpark drafter, read from its ``config.json``, or None."""
    mode = spec.spec_dec_mode
    if not (mode.use_one_engine() and mode.is_dspark()):
        return f"speculative decoding {mode.name}, not standalone DSpark"
    if getattr(spec, "draft_is_embedded_in_target", False):
        return "a DSpark drafter embedded in the target checkpoint"
    if getattr(spec, "speculative_model", None) is None:
        return "no DSpark drafter checkpoint (speculative_model)"
    try:
        cfg = _dspark_config(spec)
    except (OSError, ValueError) as err:
        return f"the DSpark drafter's config.json is not readable ({err})"
    text = cfg.get("text_config") or {}

    def field(name):
        return text.get(name, cfg.get(name))

    arches = cfg.get("architectures") or text.get("architectures") or []
    if not arches or arches[0] != _DSPARK_ARCH:
        return f"drafter architecture {arches[:1]}, not {_DSPARK_ARCH}"
    if list(field("dspark_target_layer_ids") or []) != _DSPARK_TARGET_LAYERS:
        return (
            f"drafter target layers {field('dspark_target_layer_ids')}, not {_DSPARK_TARGET_LAYERS}"
        )
    for name, want in _DSPARK_GEOMETRY.items():
        if field(name) != want:
            return f"drafter {name} {field(name)}, not {want}"
    return None


def _dspark_window(spec: Any) -> Optional[int]:
    """The DSpark drafter's attention window as its ``config.json`` declares it, or None for full attention.

    A window from ``dflash_config`` (``use_swa`` with ``swa_window_size``) or from ``sliding_window`` (unless
    ``use_sliding_window`` is false or ``layer_types`` names no sliding layer) counts.
    """
    try:
        cfg = _dspark_config(spec)
    except (OSError, ValueError):
        return None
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


def dspark_or_none(
    model_config: ModelConfig, llm_args: TorchLlmArgs, generation_worker: bool
) -> List[str]:
    """No speculation, or a standalone MiniMax DSpark drafter whose window this engine can serve.

    A windowed drafter needs the separate draft pool's history-first resize under chunked prefill without a host KV
    cache, and, on a disaggregated generation worker (``generation_worker`` ModelCores), the window's KV from the
    context worker: this engine has neither.
    """
    spec = model_config.spec_config
    if spec is None:
        return []
    mismatch = _dspark_mismatch(spec)
    if mismatch is not None:
        return [mismatch]
    window = _dspark_window(spec)
    max_seq_len = getattr(llm_args, "max_seq_len", None)
    if window is None or (max_seq_len is not None and window >= max_seq_len):
        return []
    reasons = []
    if llm_args.enable_chunked_prefill and llm_args.kv_cache_config.host_cache_size in (None, 0):
        reasons.append(
            f"a DSpark drafter with a {window}-token window, chunked prefill and no host KV cache, whose separate "
            "draft pool needs a history-first resize this engine does not have"
        )
    if generation_worker and _disagg_generation(llm_args):
        reasons.append(
            f"a disaggregated generation worker with a {window}-token DSpark draft window, which this engine does "
            "not carry from the context worker"
        )
    return reasons


# -------------------------------------------------------------------------------- MiniMax-M3 NVFP4 ModelCores
#
# The five read the same runtime: the MSA backend with an FP8 indexer, an FP8 or NVFP4 KV cache, and one-model Eagle3
# or no speculation. ``route`` picked them by GPU (sm_103 / sm_107) and tensor-parallel width.

_M3 = "MiniMax-M3 NVFP4"


def _m3(model_core: str, model_config: ModelConfig, llm_args: TorchLlmArgs, *reasons: str) -> None:
    _decline(
        _M3,
        model_core,
        [
            *kv_cache(model_config, llm_args),
            *msa_runtime(model_config, llm_args),
            *eagle3_one_model(model_config),
            *reasons,
        ],
    )


def check_minimax_m3_nvfp4__sm_103__tp4(model_config: ModelConfig, llm_args: TorchLlmArgs) -> None:
    """No breakable prefill CUDA graphs: its prefill and generic layers are not written for them."""
    _m3(
        "minimax_m3_nvfp4__sm_103__tp4",
        model_config,
        llm_args,
        *prefill_graphs(model_config, llm_args),
    )


def check_minimax_m3_nvfp4__sm_103__tp8(model_config: ModelConfig, llm_args: TorchLlmArgs) -> None:
    """No breakable prefill CUDA graphs: its prefill and generic layers are not written for them."""
    _m3(
        "minimax_m3_nvfp4__sm_103__tp8",
        model_config,
        llm_args,
        *prefill_graphs(model_config, llm_args),
    )


def check_minimax_m3_nvfp4__sm_107__tp2(model_config: ModelConfig, llm_args: TorchLlmArgs) -> None:
    """Breakable prefill CUDA graphs only with the five-way projection (its prefill attention boundary breaks the
    graph; the unfused projection's two-stream index branch is not written for it)."""
    _m3(
        "minimax_m3_nvfp4__sm_107__tp2",
        model_config,
        llm_args,
        *prefill_graphs(model_config, llm_args, breakable="fused"),
    )


def check_minimax_m3_nvfp4__sm_107__tp4(model_config: ModelConfig, llm_args: TorchLlmArgs) -> None:
    """No breakable prefill CUDA graphs: its prefill layers run eagerly or in a piecewise (compiled) graph."""
    _m3(
        "minimax_m3_nvfp4__sm_107__tp4",
        model_config,
        llm_args,
        *prefill_graphs(model_config, llm_args),
    )


def check_minimax_m3_nvfp4__sm_107__tp8(model_config: ModelConfig, llm_args: TorchLlmArgs) -> None:
    """No breakable prefill CUDA graphs: its prefill layers run eagerly or in a piecewise (compiled) graph, and its wide
    decode steps run eagerly."""
    _m3(
        "minimax_m3_nvfp4__sm_107__tp8",
        model_config,
        llm_args,
        *prefill_graphs(model_config, llm_args),
    )


# ------------------------------------------------------------------------------ MiniMax-M3.1-Flash ModelCores (sm_107)

_M31 = "MiniMax-M3.1-Flash"


def _m31_tp2_breakable_prefill_needs_fused_projection(
    model_config: ModelConfig, llm_args: TorchLlmArgs
) -> List[str]:
    """Breakable prefill CUDA graphs only with the five-way QKV/index projection: the tp2 ModelCore's prefill attention
    boundary runs eagerly at a graph break for the packed projection only; a sparse layer without it
    (``fuse_qkv_index_projection=False``) has none (its prefill target raised at the first captured step before)."""
    from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend

    backend = getattr(llm_args, "prefill_cuda_graph_backend", PrefillCudaGraphBackend.DISABLED)
    if backend != PrefillCudaGraphBackend.BREAKABLE:
        return []
    # The predicate the ModelCore builds its projection from (imported here: the weight tables load torch).
    from .m31_weights import fused_projection

    if not fused_projection(sparse_config(model_config, llm_args)):
        return [
            f"prefill_cuda_graph_backend {str(backend)!r} (breakable prefill CUDA graphs) without the five-way "
            "QKV/index projection (fuse_qkv_index_projection=False)"
        ]
    return []


def check_minimax_m3_1_flash_nvfp4__sm_107__tp2(
    model_config: ModelConfig, llm_args: TorchLlmArgs
) -> None:
    """Its own decode kernels: the MSA backend with an FP8 (or, AGG_NVFP4_INDEXK, NVFP4) indexer."""
    _decline(
        _M31,
        "minimax_m3_1_flash_nvfp4__sm_107__tp2",
        [
            *kv_cache(model_config, llm_args),
            *msa_runtime(model_config, llm_args, indexers=("fp8", "nvfp4")),
            *dspark_or_none(model_config, llm_args, generation_worker=True),
            *engine_defaults(),
            *_m31_tp2_breakable_prefill_needs_fused_projection(model_config, llm_args),
        ],
    )


def _m31_eager_or_plain_prefill(llm_args: TorchLlmArgs) -> List[str]:
    """No breakable prefill CUDA graphs: the tp4 and tp8 ModelCores' prefill and wide decode steps have no eager
    attention boundary for a graph break (the engine lets a text model through to the capture)."""
    from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend

    backend = getattr(llm_args, "prefill_cuda_graph_backend", PrefillCudaGraphBackend.DISABLED)
    if backend == PrefillCudaGraphBackend.BREAKABLE:
        return [f"prefill_cuda_graph_backend {str(backend)!r} (breakable prefill CUDA graphs)"]
    return []


def check_minimax_m3_1_flash_nvfp4__sm_107__tp4(
    model_config: ModelConfig, llm_args: TorchLlmArgs
) -> None:
    _decline(
        _M31,
        "minimax_m3_1_flash_nvfp4__sm_107__tp4",
        [
            *kv_cache(model_config, llm_args),
            *msa_runtime(model_config, llm_args),
            *dspark_or_none(model_config, llm_args, generation_worker=True),
            *engine_defaults(),
            *_m31_eager_or_plain_prefill(llm_args),
        ],
    )


def check_minimax_m3_1_flash_nvfp4__sm_107__tp8(
    model_config: ModelConfig, llm_args: TorchLlmArgs
) -> None:
    _decline(
        _M31,
        "minimax_m3_1_flash_nvfp4__sm_107__tp8",
        [
            *kv_cache(model_config, llm_args),
            *msa_runtime(model_config, llm_args),
            *dspark_or_none(model_config, llm_args, generation_worker=True),
            *engine_defaults(),
            *_m31_eager_or_plain_prefill(llm_args),
        ],
    )


def check_minimax_m3_1_flash_nvfp4__sm_107__tp2ctx(
    model_config: ModelConfig, llm_args: TorchLlmArgs
) -> None:
    """The context worker: the built-in model's sparse runtime; it hands the draft window to the generation worker."""
    _decline(
        _M31,
        "minimax_m3_1_flash_nvfp4__sm_107__tp2ctx",
        [
            *kv_cache(model_config, llm_args),
            *builtin_sparse_runtime(model_config, llm_args),
            *builtin_layers(model_config, llm_args),
            *dspark_or_none(model_config, llm_args, generation_worker=False),
            *engine_defaults(),
        ],
    )


def check_minimax_m3_1_flash_nvfp4__sm_107__dep2ctx(
    model_config: ModelConfig, llm_args: TorchLlmArgs
) -> None:
    """The context worker on attention DP: as tp2ctx."""
    _decline(
        _M31,
        "minimax_m3_1_flash_nvfp4__sm_107__dep2ctx",
        [
            *kv_cache(model_config, llm_args),
            *builtin_sparse_runtime(model_config, llm_args),
            *builtin_layers(model_config, llm_args),
            *dspark_or_none(model_config, llm_args, generation_worker=False),
            *engine_defaults(),
        ],
    )


def check_minimax_m3_1_flash_nvfp4__sm_107__dep(
    model_config: ModelConfig, llm_args: TorchLlmArgs
) -> None:
    """The DEP generation worker: the built-in model on MegaMoE with its own kernels."""
    _decline(
        _M31,
        "minimax_m3_1_flash_nvfp4__sm_107__dep",
        [
            *kv_cache(model_config, llm_args),
            *builtin_sparse_runtime(model_config, llm_args),
            *builtin_layers(model_config, llm_args),
            *megamoe_dep(model_config),
            *dspark_or_none(model_config, llm_args, generation_worker=True),
            *engine_defaults(),
        ],
    )
