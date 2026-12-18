# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What both Qwen4-35B-A3B ModelCores check before any weight loads.

Routing tells the Qwen4-35B-A3B checkpoint from Qwen3.8-Flash-Next by its shape
(`is_qwen4_35b_a3b`) and picks the FP8 or the BF16 ModelCore by its weight quantization. That
ModelCore's `check_deployment` calls `check_deployment` here, which declines, with the reason, a
checkpoint field, GPU, parallel layout or engine choice neither ModelCore runs, and then adds the
checks of its own checkpoint format.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.modeling_v2._features import PrefillCudaGraph
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget, engine_kv_cache_quant_algo
from tensorrt_llm._torch.pyexecutor.model_loader import effective_mamba_ssm_cache_dtype
from tensorrt_llm._torch.utils import (
    is_gdn_flashinfer_replay_enabled,
    is_gdn_flashinfer_replay_required,
    is_gdn_replay_enabled,
)
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.llmapi.llm_args import (
    LoadFormat,
    MultimodalEncoderSchedulingPolicy,
    PrefillCudaGraphBackend,
)
from tensorrt_llm.quantization.mode import QuantAlgo

from .. import archs
from .. import ple_host_table as _ple_host

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

#: The one GPU the ModelCores run on (GB300).
GPU = archs.SM_103

#: The parallel layouts (routing's `layout`) they serve, all within one node.
LAYOUTS = ("tp1", "tp2", "tep2", "dep2", "tp4", "tep4", "dep4")

#: Qwen4-35B-A3B's (layers, hidden, experts, attention heads, linear value heads, vocab), and its
#: vision tower's (depth, hidden, heads, merge, out_hidden, num_pos, deepstack_indexes, act): what
#: routing tells it from Qwen3.8-Flash-Next by.
SHAPE = (40, 2048, 256, 16, 32, 248320)
VISION_SHAPE = (27, 1152, 16, 2, 2048, 2304, (), "gelu_pytorch_tanh")

# Qwen4-35B-A3B's text tower, field by field, as the engine's normalized `Qwen4ExpTextConfig`
# carries it (`text_fields` reads it): every field that sizes a weight or changes what a
# same-shape checkpoint computes. The FP8 and the BF16 checkpoint declare the same. Lists read as
# tuples; the rope fields come from the rope block; `mtp.` fields from the `mtp` block.
TEXT = {
    # The stack: 40 layers of hidden 2048, every fourth full attention and the rest
    # Gated-DeltaNet, every one with a MoE block.
    "num_hidden_layers": 40,
    "hidden_size": 2048,
    "vocab_size": 248320,
    "tie_word_embeddings": False,
    "layer_types": (("linear_attention",) * 3 + ("full_attention",)) * 10,
    "full_attention_interval": 4,
    "decoder_sparse_step": 1,
    "mlp_only_layers": (),
    "rms_norm_eps": 1e-6,
    # Gated attention: 16 q / 2 kv heads of 256, no bias, a sigmoid output gate on every head
    # (`attn_output_gate`, absent, reads as gated).
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "attention_bias": False,
    "output_gate_type": "sigmoid",
    "attn_output_gate": True,
    # Rope: a quarter of the head, theta 1e7, interleaved mRoPE over 11 / 11 / 10, unscaled.
    "rope_type": "mrope",
    "rope_theta": 1e7,
    "partial_rotary_factor": 0.25,
    "mrope_section": (11, 11, 10),
    "mrope_interleaved": True,
    "factor": None,
    # The QSA indexer: 4 heads of 128 over one key head, top 2048 tokens of 4-token groups.
    "indexer_n_heads": 4,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 128,
    "indexer_budget": 2048,
    "indexer_compress_ratio": 4,
    # Gated DeltaNet: 16 key / 32 value heads of 128, a 4-tap conv.
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    # MoE: 256 experts of 512, renormalized top 8, SiLU, one shared expert of 512.
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "norm_topk_prob": True,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "hidden_act": "silu",
    # Hyper-connections: four residual streams, a 256-wide low-rank mixer.
    "hc_count": 4,
    "hc_lowrank": 256,
    # PLE: the n-gram side path at `ple_layer_ids` (counted from 1), 3-grams hashed into 128 split
    # tables, 8 heads per n-gram.
    "ple_layer_ids": (2,),
    "ple_embed_dim": 2048,
    "ple_conv_kernel_size": 4,
    "ngram_size": 3,
    "heads_per_ngram": 8,
    "ngram_vocab_size_base": 10_000_000,
    "make_ngram_vocab_size_divisible_by": 512,
    "split_ngram_parts": 128,
    # MTP: one full-attention layer on the trunk's embedding that reads the end of the stack.
    "mtp_num_hidden_layers": 1,
    "mtp_use_dedicated_embeddings": False,
    "mtp.num_hidden_layers": 1,
    "mtp.layer_types": ("full_attention",),
    "mtp.mtp_use_hidden_state_from_layer": None,
    "mtp.hybrid": True,
    "mtp.rope_theta": 1e7,
}

#: Fields read from the rope block (`rope_parameters`, else `rope_scaling`), the top level second.
_ROPE_FIELDS = (
    "rope_type",
    "rope_theta",
    "partial_rotary_factor",
    "mrope_section",
    "mrope_interleaved",
    "factor",
)
#: What a field the config omits reads as.
_ABSENT_READS_AS = {"attn_output_gate": True}

# Qwen4-35B-A3B's vision tower, as the normalized `Qwen4ExpVisionConfig` carries it: 27 blocks of
# 1152 (16 heads, MLP 4304), 16-pixel patches over 2 frames, 2x2 merge into the text hidden
# 2048, 48x48 learned positions, no deepstack mergers.
VISION = {
    "depth": 27,
    "hidden_size": 1152,
    "intermediate_size": 4304,
    "num_heads": 16,
    "hidden_act": "gelu_pytorch_tanh",
    "in_channels": 3,
    "patch_size": 16,
    "temporal_patch_size": 2,
    "spatial_merge_size": 2,
    "out_hidden_size": 2048,
    "num_position_embeddings": 2304,
    "deepstack_visual_indexes": (),
}

#: Most query rows per generation request in a verify step (`max_draft_len + 1`): the GDN cached
#: replay kernels assert `T <= 8`, and `thop_attention`'s `predicted_tokens_per_seq` is certified
#: to it.
MAX_VERIFY_WIDTH = 8

#: Recurrent-state cache dtypes (`kv_cache_config.mamba_ssm_cache_dtype`) a layout serves: bf16 at
#: every layout, and at tp1 also the checkpoint's fp32, which verifies through the family's Triton
#: cached replay (the CuTe replay is bf16 only).
_STATE_DTYPES = (torch.bfloat16,)
_TP1_STATE_DTYPES = (torch.float32, torch.bfloat16)

#: `moe_config.backend` requests the routed experts serve.
MOE_BACKENDS = ("AUTO", "TRTLLM")

#: The stock MoE communication override (`communication_factory`), compared upper-cased like the
#: stock factory and, like it, read only under attention DP with `dp_size > 1`: other layouts have
#: no MoE round trip and ignore it. The ModelCores run that round trip as an all-gather /
#: reduce-scatter, so `check_deployment` declines any value other than `ALLGATHER` (or unset).
MOE_COMM_METHOD_ENV = "TRTLLM_FORCE_COMM_METHOD"


def serves_prefill_graph(feature: PrefillCudaGraph) -> bool:
    """Only breakable graphs under attention TP: DEP needs unpadded generation-only ranks."""
    return feature.backend == PrefillCudaGraphBackend.BREAKABLE and not feature.attention_dp


def serves_decode_with_prefill_graph(feature: PrefillCudaGraph) -> bool:
    """The decode target must not be compiled as part of prefill graph capture."""
    return not feature.compiles_decode


def moe_comm_method() -> str:
    """`MOE_COMM_METHOD_ENV` upper-cased, `ALLGATHER` when unset."""
    return os.environ.get(MOE_COMM_METHOD_ENV, "ALLGATHER").upper()


def _field(block, name: str, default=None):
    """`block`'s `name` -- a mapping's entry or an object's attribute -- or `default` where it is
    absent or null; a list reads as a tuple."""
    value = block.get(name) if isinstance(block, dict) else getattr(block, name, None)
    value = default if value is None else value
    return tuple(value) if isinstance(value, list) else value


def text_fields(text) -> dict:
    """`TEXT`'s fields as `text` declares them."""
    rope = dict(getattr(text, "rope_parameters", None) or getattr(text, "rope_scaling", None) or {})
    rope.setdefault("rope_type", rope.get("type"))
    mtp = getattr(text, "mtp", None)
    fields = {}
    for name in TEXT:
        if name.startswith("mtp."):
            fields[name] = _field(mtp, name.removeprefix("mtp."))
        elif name in _ROPE_FIELDS:
            fields[name] = _field(rope, name, _field(text, name))
        else:
            fields[name] = _field(text, name, _ABSENT_READS_AS.get(name))
    return fields


def vision_fields(vision) -> dict:
    """`VISION`'s fields as `vision` declares them."""
    return {name: _field(vision, name) for name in VISION}


def _differs(declared: dict, implemented: dict) -> dict:
    return {k: v for k, v in declared.items() if v != implemented[k]}


def shape(cfg) -> tuple | None:
    """`(text shape, vision shape)` of the composite config `cfg`, read as `SHAPE` and
    `VISION_SHAPE` are, or None without both halves."""
    text = getattr(cfg, "text_config", None)
    vision = getattr(cfg, "vision_config", None)
    if text is None or vision is None:
        return None
    text_shape = tuple(
        getattr(text, name, None)
        for name in (
            "num_hidden_layers",
            "hidden_size",
            "num_experts",
            "num_attention_heads",
            "linear_num_value_heads",
            "vocab_size",
        )
    )
    vision_shape = (
        *(
            getattr(vision, name, None)
            for name in (
                "depth",
                "hidden_size",
                "num_heads",
                "spatial_merge_size",
                "out_hidden_size",
                "num_position_embeddings",
            )
        ),
        tuple(getattr(vision, "deepstack_visual_indexes", None) or ()),
        getattr(vision, "hidden_act", None),
    )
    return text_shape, vision_shape


def is_qwen4_35b_a3b(cfg) -> bool:
    """Whether the composite config `cfg` has Qwen4-35B-A3B's shape (routing's test)."""
    return shape(cfg) == (SHAPE, VISION_SHAPE)


def check_checkpoint(model_config: ModelConfig) -> tuple:
    """Raise `NoTarget` unless the checkpoint declares Qwen4-35B-A3B's text and vision towers
    field by field; return its `(text_config, vision_config)`."""
    cfg = model_config.pretrained_config
    text = getattr(cfg, "text_config", None)
    vision = getattr(cfg, "vision_config", None)
    if text is None or vision is None:
        raise NoTarget(
            f"{type(cfg).__name__} carries no text_config/vision_config; the ModelCore reads "
            "both halves of the normalized Qwen4-Exp composite"
        )
    differs = _differs(text_fields(text), TEXT)
    if differs:
        raise NoTarget(
            f"the text tower declares {differs}; the ModelCore implements Qwen4-35B-A3B's "
            f"{ {k: TEXT[k] for k in differs} }"
        )
    differs = _differs(vision_fields(vision), VISION)
    if differs:
        raise NoTarget(
            f"the vision tower declares {differs}; the ModelCore implements Qwen4-35B-A3B's "
            f"{ {k: VISION[k] for k in differs} }"
        )
    return text, vision


def state_dtypes(layout: str) -> tuple:
    """The recurrent-state cache dtypes the ModelCores serve at `layout`."""
    return _TP1_STATE_DTYPES if layout == "tp1" else _STATE_DTYPES


def _attention_tp_size(mapping) -> int:
    """Ranks the attention heads split over: the TP group, or 1 under attention DP."""
    return 1 if mapping.enable_attention_dp else mapping.tp_size


def check_deployment(
    model_config: ModelConfig,
    llm_args: TorchLlmArgs,
    layout: str,
    compute_capability: tuple[int, int],
    *,
    gpus: frozenset[tuple[int, int]] = frozenset({GPU}),
) -> None:
    """Raise `NoTarget` for a checkpoint field, GPU, layout or engine choice neither ModelCore
    runs.

    `route` has matched a GPU the family serves, `layout` (routing's `layout`) and the draft
    path (one-model MTP-Eagle or none); the ModelCore's own `check_deployment` adds the checks of
    its checkpoint format, so `auto` falls back to the built-in implementation instead of failing
    in the build."""
    if tuple(compute_capability) not in gpus:
        major, minor = compute_capability
        served_gpus = ", ".join(f"sm_{m}{n}" for m, n in sorted(gpus))
        raise NoTarget(
            f"sm_{major}{minor}: this Qwen4-35B-A3B ModelCore runs on {served_gpus} only"
        )
    if layout not in LAYOUTS:
        raise NoTarget(
            f"{layout}: the Qwen4-35B-A3B ModelCores serve {', '.join(LAYOUTS)} within one node"
        )
    text, _ = check_checkpoint(model_config)
    mapping = model_config.mapping
    # Read here so a misspelled value fails before the build.
    _ple_host.host_table_mode()
    strategy = AllReduceStrategy(int(model_config.allreduce_strategy))
    if _attention_tp_size(mapping) > 1 and strategy in (
        AllReduceStrategy.UB,
        AllReduceStrategy.LOWPRECISION,
    ):
        raise NoTarget(
            f"allreduce_strategy={strategy.name} at {layout}: the ModelCore calls the all-reduce "
            "op directly, without the buffers the stock AllReduce module sets up for it"
        )
    # As the stock factory: only an attention-DP group has a MoE round trip to override.
    if mapping.enable_attention_dp and mapping.dp_size > 1:
        comm_method = moe_comm_method()
        if comm_method != "ALLGATHER":
            raise NoTarget(
                f"{MOE_COMM_METHOD_ENV}={comm_method} at {layout}: the ModelCore runs the "
                "attention-DP MoE round trip as an all-gather / reduce-scatter only; unset it or "
                "set ALLGATHER"
            )
    spec = model_config.spec_config
    if spec is not None:
        # One linear MTP chain, verified at `max_draft_len + 1` rows on the GDN cached replay.
        if (
            getattr(spec, "num_nextn_predict_layers", None) not in (None, 1)
            or getattr(spec, "use_dynamic_tree", False)
            or getattr(spec, "eagle_choices", None) is not None
            or spec.max_total_draft_tokens != spec.max_draft_len
        ):
            raise NoTarget(
                "an MTP draft other than one linear chain over the checkpoint's single MTP module"
            )
        if not 1 <= spec.max_draft_len < MAX_VERIFY_WIDTH:
            raise NoTarget(
                f"max_draft_len={spec.max_draft_len}; the verify step is certified at "
                f"max_draft_len 1..{MAX_VERIFY_WIDTH - 1}"
            )
        if (
            getattr(spec, "draft_len_schedule", None) is not None
            or getattr(spec, "acceptance_rate_threshold", None) is not None
        ):
            raise NoTarget(
                "the draft length changes at runtime (draft_len_schedule, max_concurrency or "
                "acceptance_rate_threshold), but the verify step runs at the one width "
                "max_draft_len + 1"
            )
        if not is_gdn_replay_enabled():
            raise NoTarget(
                "MTP with TRTLLM_USE_GDN_REPLAY=0: the verify step runs the GDN cached replay, "
                "not the legacy per-step recurrent states; leave TRTLLM_USE_GDN_REPLAY unset"
            )
        state_dtype = effective_mamba_ssm_cache_dtype(
            model_config, llm_args.kv_cache_config.mamba_ssm_cache_dtype
        )
        if is_gdn_flashinfer_replay_required() or (
            is_gdn_flashinfer_replay_enabled()
            and state_dtype == torch.bfloat16
            and spec.max_draft_len + 1 in (4, 8)
        ):
            raise NoTarget(
                f"TRTLLM_USE_GDN_FLASHINFER_REPLAY with {state_dtype} recurrent state and "
                f"max_draft_len={spec.max_draft_len}: the manager lays the replay history out "
                "for the FlashInfer ring kernel, which the verify step does not run"
            )
    # Unset, max_seq_len is inferred after the build from the text tower's
    # max_position_embeddings (the pinned rope declares no scaling factor).
    windows = llm_args.kv_cache_config.max_attention_window
    full = llm_args.max_seq_len or model_config.max_seq_len or text.max_position_embeddings
    if windows is not None and any(w < full for w in windows):
        raise NoTarget(
            f"kv_cache_config.max_attention_window={windows}; the ModelCore implements no "
            "sliding window: every attention layer's window is max_seq_len"
        )
    if getattr(model_config, "mm_encoder_only", False) or getattr(
        llm_args, "mm_encoder_only", False
    ):
        raise NoTarget(
            "mm_encoder_only=True: the ModelCore serves language generation, not a standalone "
            "multimodal encoder worker"
        )
    disable_mm_encoder = bool(
        getattr(model_config, "disable_mm_encoder", False)
        or getattr(llm_args, "disable_mm_encoder", False)
    )
    mm_config = llm_args.multimodal_config
    if not disable_mm_encoder and mm_config is not None:
        if getattr(mm_config, "vision_gpu_normalize", False):
            raise NoTarget(
                "multimodal_config.vision_gpu_normalize: the input processor then ships uint8 "
                "pixels, and the vision tower runs at the bf16 activation dtype"
            )
        if mm_config.encoder_cuda_graph:
            raise NoTarget(
                "multimodal_config.encoder_cuda_graph: the ModelCore runs its vision tower "
                "inline without encoder CUDA graphs"
            )
        if mm_config.encoder_side_stream_max_ahead > 0:
            raise NoTarget(
                f"multimodal_config.encoder_side_stream_max_ahead="
                f"{mm_config.encoder_side_stream_max_ahead}: the ModelCore runs its vision tower "
                "inline without side-stream prefetch"
            )
        if mm_config.encoder_scheduling_policy == MultimodalEncoderSchedulingPolicy.EAGER:
            raise NoTarget(
                "multimodal_config.encoder_scheduling_policy=EAGER: the ModelCore runs its "
                "vision tower inline without item-level encoder scheduling"
            )
    if mm_config is not None and mm_config.encoder_attention_backend:
        raise NoTarget(
            "multimodal_config.encoder_attention_backend="
            f"{mm_config.encoder_attention_backend}; the ModelCore's vision tower runs its "
            "own attention"
        )
    if mm_config is not None and mm_config.encoder_data_parallel_size is not None:
        raise NoTarget(
            "multimodal_config.encoder_data_parallel_size="
            f"{mm_config.encoder_data_parallel_size}; the ModelCore replicates its vision tower "
            "without encoder data parallelism"
        )
    if llm_args.attn_backend != "TRTLLM":
        raise NoTarget(
            f"attn_backend={llm_args.attn_backend!r}; the ModelCore reads the TRTLLM "
            "attention metadata"
        )
    if llm_args.kv_cache_config.use_kv_cache_manager_v2 is False:
        raise NoTarget(
            "kv_cache_config.use_kv_cache_manager_v2=False: the PLE state and QSA's "
            "index and position planes exist in KV cache manager V2 only"
        )
    sparse = model_config.sparse_attention_config
    threshold = getattr(sparse, "seq_len_threshold", None)
    budget = text.indexer_budget
    if (
        getattr(sparse, "algorithm", None) != "qsa"
        or (threshold is not None and threshold > budget)
        or getattr(sparse, "enable_heuristic_topk", False)
    ):
        raise NoTarget(
            f"sparse_attention_config={sparse!r}; the ModelCore runs QSA at the "
            f"checkpoint's budget ({budget} tokens) with the exact top-k"
        )
    if (llm_args.max_beam_width or 1) > 1:
        raise NoTarget(
            f"max_beam_width={llm_args.max_beam_width}: the ModelCore implements no beam search"
        )
    if llm_args.load_format != LoadFormat.AUTO:
        load_format = getattr(llm_args.load_format, "name", llm_args.load_format)
        raise NoTarget(
            f"load_format={load_format}: the ModelCore builds its host-resident PLE table while "
            "loading checkpoint weights and requires load_format=AUTO"
        )
    if getattr(llm_args, "ray_worker_extension_cls", None) is not None:
        raise NoTarget(
            f"ray_worker_extension_cls={llm_args.ray_worker_extension_cls!r}: the ModelCore "
            "does not support partial weight reloads"
        )
    if llm_args.lora_config is not None:
        raise NoTarget("lora_config: the ModelCore implements no LoRA adapters")
    if getattr(llm_args, "enable_return_routed_experts", False):
        raise NoTarget("enable_return_routed_experts: the ModelCore records no routed experts")
    kv_cache_quant_algo = engine_kv_cache_quant_algo(model_config, llm_args)
    if kv_cache_quant_algo not in (None, QuantAlgo.FP8, QuantAlgo.NVFP4):
        raise NoTarget(
            f"a {kv_cache_quant_algo} KV cache; the ModelCore stores K/V in bf16, as FP8 or as "
            "NVFP4"
        )
    if model_config.torch_dtype != torch.bfloat16:
        raise NoTarget(
            f"the engine runs the model in {model_config.torch_dtype}; the ModelCore is bf16"
        )
    if str(model_config.moe_backend_requested).upper() not in MOE_BACKENDS:
        raise NoTarget(
            f"moe_config.backend={model_config.moe_backend_requested!r}; the ModelCore runs the "
            f"routed experts on {', '.join(MOE_BACKENDS)}"
        )
    if llm_args.moe_config.max_num_tokens is not None:
        raise NoTarget(
            f"moe_config.max_num_tokens={llm_args.moe_config.max_num_tokens}: the ModelCore "
            "uses its own per-call MoE row chunking and does not enforce moe_config.max_num_tokens"
        )
    if llm_args.moe_config.load_balancer is not None and mapping.moe_ep_size > 1:
        raise NoTarget(
            f"moe_config.load_balancer (EPLB) at {layout}: the ModelCore runs fixed contiguous "
            "expert windows and registers no layer with the balancer, so the placement would "
            "do nothing"
        )
    state_dtype = effective_mamba_ssm_cache_dtype(
        model_config, llm_args.kv_cache_config.mamba_ssm_cache_dtype
    )
    served = state_dtypes(layout)
    if state_dtype not in served:
        names = " or ".join(str(dtype).removeprefix("torch.") for dtype in served)
        raise NoTarget(
            f"a {state_dtype} recurrent-state cache; at {layout} the ModelCore serves {names} "
            "(kv_cache_config.mamba_ssm_cache_dtype)"
        )
