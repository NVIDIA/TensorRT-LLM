# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 target routing, driven by synthetic configs on CPU.

Moonshot's MXFP4 checkpoint routes to the general target (``kimi_k31_pro_mxfp4__sm_10x__default``)
and, on sm_103's TEP, DEP16 and Helix CP 8 layouts, to the perf targets
(``kimi_k31_pro_mxfp4__sm_103__{tep,dep,helix8}``).
The ModelOpt NVFP4 export routes on sm_107 to the specialized targets
(``kimi_k31_pro_nvfp4__sm_107__{dep16,helix8,tep8}``) first, and on sm_103 and sm_107 to the NVFP4
default target (``kimi_k31_pro_nvfp4__sm_10x__default``) on the validated cells
(``routing._NVFP4_DEFAULT_CELLS``) the specialized targets do not take. The four NVFP4 targets are
stand-ins, so this exercises the decision in ``routing.py``, not the model. The ModelOpt configs are
shaped as the export's ``config.json`` and ``hf_quant_config.json`` and read through the engine's
ModelOpt parser, as the loader reads them; the server role reaches the config the model is built
from through the model loader's own config path. The two sides of a disaggregated pair the table
admits build the same KV cache layout (the specialized targets imported).
"""

import ast
import importlib
import inspect
import json
import os
import pathlib
import re
import sys
import tempfile
import textwrap
import types
from dataclasses import replace

import pytest
import yaml
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._features import MoeLoadBalancer
from tensorrt_llm._torch.modeling_v2._router_index import (
    ModelingV2Mode,
    engine_kv_cache_quant_algo,
    modeling_v2_resolve,
    moe_eplb_mode,
    resolved_mode,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31 import routing
from tensorrt_llm.llmapi.llm_args import (
    CacheTransceiverConfig,
    CudaGraphConfig,
    DeepSeekSparseAttentionConfig,
    DFlashDecodingConfig,
    DSparkDecodingConfig,
    KvCacheConfig,
    MoeConfig,
    MoeLoadBalancerConfig,
    MoePerLayerDynamicLoadBalancerConfig,
    MoeWarmupPlacementConfig,
    RocketSparseAttentionConfig,
    TorchCompileConfig,
    TorchLlmArgs,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.models.quant_config_utils import update_quant_config_from_compressed_tensors
from tensorrt_llm.quantization.mode import QuantAlgo

__extra_import_path__ = ["."]
from _k31_builders import (  # noqa: E402 — needs the path declared above
    SM103,
    SM107,
    HfConfigOnly,
    checkpoint_dir,
    hf_quant_config,
    inline_quantization_config,
    on_gpu,
    quantized_layers,
)

pytestmark = pytest.mark.cpu_only

_DUMMY_MODEL = "/tmp/dummy_model"
_FAMILY = "tensorrt_llm._torch.modeling_v2.models.kimi_k31"


def _qualified(target) -> str:
    return f"{target.__module__.split('.modeling_v2.')[1]}.{target.__name__}"


@pytest.fixture(autouse=True)
def _on_sm103(monkeypatch):
    """Route as if this were a GB300, wherever the test actually runs."""
    on_gpu(monkeypatch, (10, 3))


def _dflash2(
    max_draft_len=4,
    attention_mode="mla",
    architecture="DFlash2DraftModel",
    fields=None,
    changes=None,
    drafter=None,
    **extra,
) -> DFlashDecodingConfig:
    """One-engine DFlash over a drafter directory holding a DFlash2 config.json of block
    ``max_draft_len + 1`` and ``attention_mode`` (plus ``extra`` dflash_config entries and
    ``drafter`` top-level entries). ``fields`` are further config fields, ``changes`` fields set
    once it read the checkpoint."""
    path = tempfile.mkdtemp(prefix="k31_dflash2_")
    dflash_config = dict(
        block_size=max_draft_len + 1,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=256,
        selector_top_k=32,
        mask_token_id=163824,
        target_layer_ids=[7, 23, 51, 67, 83, 91],
    )
    if attention_mode is not None:
        dflash_config["attention_mode"] = attention_mode
    dflash_config.update(extra)
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(
            dict(
                architectures=[architecture],
                model_type="qwen3",
                dflash_config=dflash_config,
                **(drafter or {}),
            ),
            f,
        )
    config = DFlashDecodingConfig(
        max_draft_len=max_draft_len, speculative_model=path, **(fields or {})
    )
    config.resolve_from_checkpoint()
    for field, value in (changes or {}).items():
        setattr(config, field, value)
    return config


def _dspark(max_draft_len=5, changes=None, layer=None, **top) -> DSparkDecodingConfig:
    """One-engine DSpark over a drafter directory holding the speculators-format config.json of a
    GQA drafter with a causal 2048-token sliding window (``layer`` backbone entries and ``top``
    top-level entries on top; a None value drops the entry). The config reads the checkpoint as
    argument validation does (the mask token and the Markov rank); ``changes`` are config fields set
    after that."""
    path = tempfile.mkdtemp(prefix="k31_dspark_")
    backbone = dict(
        model_type="qwen3",
        hidden_size=7168,
        intermediate_size=14336,
        num_hidden_layers=5,
        num_attention_heads=96,
        num_key_value_heads=16,
        head_dim=64,
        vocab_size=163840,
        rms_norm_eps=1e-5,
        attention_bias=False,
        rope_parameters=dict(rope_theta=10000.0, rope_type="default"),
        sliding_window=2048,
        use_sliding_window=True,
        layer_types=["sliding_attention"] * 5,
    )
    backbone.update(layer or {})
    draft = dict(
        architectures=["DSparkDraftModel"],
        speculators_model_type="dspark",
        transformer_layer_config=backbone,
        aux_hidden_state_layer_ids=[2, 4, 6],
        block_size=7,
        markov_rank=512,
        markov_head_type="vanilla",
        enable_confidence_head=True,
        confidence_head_with_markov=True,
        mask_token_id=163839,
        sliding_window_non_causal=False,
        dtype="bfloat16",
    )
    draft.update(top)
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump({key: value for key, value in draft.items() if value is not None}, f)
    config = DSparkDecodingConfig(max_draft_len=max_draft_len, speculative_model=path)
    config.resolve_draft_config_fields()
    for field, value in (changes or {}).items():
        setattr(config, field, value)
    return config


_DFLASH2 = _dflash2()
_DSPARK = _dspark()

# --- Moonshot's MXFP4 checkpoint: the general target and the sm_103 perf targets ---

_TARGET = "models.kimi_k31.kimi_k31_pro_mxfp4__sm_10x__default.modeling.ModelingV2KimiK31ProMxfp4Sm10xDefault"
_TEP_TARGET = (
    "models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__tep.modeling.ModelingV2KimiK31ProMxfp4Sm103Tep"
)
_DEP_TARGET = (
    "models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__dep.modeling.ModelingV2KimiK31ProMxfp4Sm103Dep"
)
_HELIX8_TARGET = "models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__helix8.modeling.ModelingV2KimiK31ProMxfp4Sm103Helix8"
_TEP8 = dict(world_size=8, tp_size=8, moe_ep_size=8, moe_tp_size=1)


def _dep(size: int) -> dict:
    return dict(world_size=size, tp_size=size, enable_attention_dp=True)


def _helix(cp: int, tp: int = 1) -> dict:
    """Helix TP ``tp`` x CP ``cp``, the experts EP-only over the tp x cp ranks."""
    return dict(
        world_size=tp * cp,
        tp_size=tp,
        cp_size=cp,
        cp_config={"cp_type": "HELIX"},
        moe_ep_size=tp * cp,
        moe_tp_size=1,
    )


_DEP16 = _dep(16)
_LAYOUTS = {
    "tep2": dict(world_size=2, tp_size=2),
    "tep8": _TEP8,
    "tep16-moetp4ep4": dict(world_size=16, tp_size=16, moe_ep_size=4, moe_tp_size=4),
    "dep8": _dep(8),
    "dep16": _DEP16,
}
# Of these layouts, the ones the SM 10.3 perf targets take; the others run the general target.
_SM103_PERF = {
    "tep8": _TEP_TARGET,
    "tep16-moetp4ep4": _TEP_TARGET,
    "dep16": _DEP_TARGET,
}

_DSA_CONFIG = dict(
    dsa_layers=[4, 8],
    index_topk=2048,
    index_num_heads=32,
    index_head_dim=128,
    index_rope_dim=0,
    index_k_norm_type="layernorm",
)
# Layer kinds of the 8-layer test config (1-based, as the checkpoint numbers them): MLA on the
# DSA layers 4 and 8, KDA on the rest.
_LAYER_KINDS = dict(full_attn_layers=[4, 8], kda_layers=[1, 2, 3, 5, 6, 7])


def _k31_config(text_overrides=None, quant_format="mxfp4-pack-quantized"):
    """The shape and layer layout Kimi K3.1 Pro's own config.json declares (layer count of a
    truncated copy)."""
    text = dict(
        num_hidden_layers=8,
        hidden_size=7168,
        num_experts=896,
        num_experts_per_token=16,
        num_attention_heads=96,
        q_lora_rank=1536,
        kv_lora_rank=512,
        vocab_size=163840,
        dsa_config=_DSA_CONFIG,
        linear_attn_config=_LAYER_KINDS,
        attn_res_block_size=12,
        routed_expert_hidden_size=3584,
        latent_moe_use_norm=True,
        activation_situ_beta=4.0,
        activation_situ_linear_beta=25.0,
    )
    text.update(text_overrides or {})
    return PretrainedConfig(
        architectures=["KimiK31ForConditionalGeneration"],
        model_type="kimi_k31",
        text_config=PretrainedConfig(**text),
        quantization_config={"format": quant_format},
    )


def _llm_args(
    mode="auto", kv_dtype="fp8", sparse=True, kv=None, indexer_k_dtype=None, **kwargs
) -> TorchLlmArgs:
    """``sparse``: True for a DSA config (naming ``indexer_k_dtype`` if given), False for none, else
    the sparse attention config itself."""
    if sparse is True:
        named = {} if indexer_k_dtype is None else dict(indexer_k_dtype=indexer_k_dtype)
        sparse = DeepSeekSparseAttentionConfig(**named)
    return TorchLlmArgs(
        model=_DUMMY_MODEL,
        modeling_v2=mode,
        kv_cache_config=KvCacheConfig(dtype=kv_dtype, **(kv or {})),
        sparse_attention_config=None if sparse is False else sparse,
        **kwargs,
    )


def _model_config(
    pretrained_config,
    spec_config=None,
    sparse=True,
    kv_algo=QuantAlgo.FP8,
    indexer_k_dtype="fp8",
    use_cute_dsl_topk=False,
    quant_config=None,
    quant_config_dict=None,
    **mapping_kwargs,
):
    return ModelConfig(
        pretrained_config=pretrained_config,
        mapping=Mapping(**mapping_kwargs),
        spec_config=spec_config,
        quant_config=quant_config or QuantConfig(kv_cache_quant_algo=kv_algo),
        quant_config_dict=quant_config_dict,
        sparse_attention_config=DeepSeekSparseAttentionConfig(
            indexer_k_dtype=indexer_k_dtype, use_cute_dsl_topk=use_cute_dsl_topk
        )
        if sparse
        else None,
    )


def _deployment(monkeypatch, changes) -> tuple:
    """(model config, ``_llm_args`` arguments) of a TEP8 deployment on sm_103 with ``changes``:
    ``config_kwargs`` (``_model_config`` arguments, ``mapping`` among them), ``text`` and
    ``quant_format`` (the checkpoint's config), ``capability``, ``env`` (environment variables)
    and ``patch`` (``routing`` names replaced); the rest are ``_llm_args`` arguments."""
    changes = dict(changes)
    on_gpu(monkeypatch, changes.pop("capability", (10, 3)))
    for name, value in changes.pop("env", {}).items():
        monkeypatch.setenv(name, value)
    for name, value in changes.pop("patch", {}).items():
        monkeypatch.setattr(routing, name, value)
    config_kwargs = dict(changes.pop("config_kwargs", {}))
    mapping = config_kwargs.pop("mapping", _TEP8)
    pretrained = _k31_config(
        changes.pop("text", None), changes.pop("quant_format", "mxfp4-pack-quantized")
    )
    return _model_config(pretrained, **config_kwargs, **mapping), changes


# (capability, layout): each layout on sm_103, where each picks its own target; on sm_107, which
# has no perf target, one TEP layout. The speculation checks read neither the layout
# nor the GPU, so the layouts route without a drafter.
_LAYOUT_CASES = {
    **{f"sm103-{layout}": ((10, 3), layout) for layout in _LAYOUTS},
    "sm107-tep8": ((10, 7), "tep8"),
}


@pytest.mark.parametrize(
    "capability, layout", list(_LAYOUT_CASES.values()), ids=list(_LAYOUT_CASES)
)
def test_k31_layouts_match(monkeypatch, capability, layout):
    on_gpu(monkeypatch, capability)
    config = _model_config(_k31_config(), **_LAYOUTS[layout])
    expected = _SM103_PERF.get(layout, _TARGET) if capability == (10, 3) else _TARGET
    for mode in ("auto", "require"):
        target = modeling_v2_resolve(config, _llm_args(mode))
        assert _qualified(target) == expected
        assert resolved_mode(target) is ModelingV2Mode(mode)


# (checkpoint KV-cache algorithm, kv_cache_config.dtype, layout, capability, target): FP8 latents
# the arguments name or ``auto`` reads off the checkpoint run the perf targets; ``auto`` over a
# checkpoint without a KV-cache scheme keeps its BF16 latents on the general target. One condition
# guards every perf return, so one perf layout stands for the others.
_KV_CASES = {
    "fp8-tep8": (None, "fp8", "tep8", (10, 3), _TEP_TARGET),
    "auto-bf16-tep8-sm103": (None, "auto", "tep8", (10, 3), _TARGET),
    "auto-fp8-tep8": (QuantAlgo.FP8, "auto", "tep8", (10, 3), _TEP_TARGET),
}


@pytest.mark.parametrize("case", list(_KV_CASES.values()), ids=list(_KV_CASES))
def test_k31_kv_cache_dtype_picks_the_target(monkeypatch, case):
    kv_algo, kv_dtype, layout, capability, expected = case
    on_gpu(monkeypatch, capability)
    config = _model_config(_k31_config(), kv_algo=kv_algo, **_LAYOUTS[layout])
    for mode in ("auto", "require"):
        assert _qualified(modeling_v2_resolve(config, _llm_args(mode, kv_dtype))) == expected


# A static expert placement of every routed-MoE layer of the 8-layer config (layers 0-7), and the
# identity placement.
_STATIC_PLACEMENT = MoeLoadBalancerConfig(
    num_slots=896,
    initial_global_assignments={layer: list(range(896))[::-1] for layer in range(8)},
)
_IDENTITY_PLACEMENT = MoeLoadBalancerConfig(
    num_slots=896,
    initial_global_assignments={layer: list(range(896)) for layer in range(8)},
)
# Kimi K3.1 Pro's own text quantization_config (compressed-tensors): MXFP4 routed experts, the
# attention, shared and dense MLPs, router, latent projections, LM head and vision left BF16.
_CHECKPOINT_IGNORE = [
    "re:.*self_attn.*",
    "re:.*shared_experts.*",
    "re:.*mlp\\.(gate|up|gate_up|down)_proj.*",
    "re:.*block_sparse_moe\\.gate$",
    "re:.*block_sparse_moe\\.routed_expert_(up|down)_proj.*",
    "re:.*lm_head.*",
    "re:.*vision_tower.*",
    "re:.*mm_projector.*",
]


def _checkpoint_quant_config(ignore=tuple(_CHECKPOINT_IGNORE)) -> QuantConfig:
    """The engine's QuantConfig for the checkpoint's recipe, with ``ignore`` as its BF16 modules."""
    quant = QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8)
    update_quant_config_from_compressed_tensors(
        quant,
        {
            "config_groups": {
                "group_0": {
                    "format": "mxfp4-pack-quantized",
                    "input_activations": None,
                    "targets": ["Linear"],
                    "weights": {
                        "group_size": 32,
                        "num_bits": 4,
                        "strategy": "group",
                        "type": "float",
                    },
                }
            },
            "format": "mxfp4-pack-quantized",
            "ignore": list(ignore),
            "quant_method": "compressed-tensors",
        },
    )
    return quant


_DEP16_DFLASH2 = dict(config_kwargs=dict(mapping=_DEP16, spec_config=_DFLASH2))
# Deployments a target takes beyond the plain layouts: (``_deployment`` changes, target).
_ADMITTED = {
    # A placed expert runs on the fused routed MoE only: 4096 rows over 16 ranks.
    "dep16-static-expert-placement": (
        dict(
            _DEP16_DFLASH2,
            moe_config=MoeConfig(load_balancer=_STATIC_PLACEMENT),
            max_num_tokens=256,
        ),
        _DEP_TARGET,
    ),
    "dep16-identity-placement": (
        dict(_DEP16_DFLASH2, moe_config=MoeConfig(load_balancer=_IDENTITY_PLACEMENT)),
        _DEP_TARGET,
    ),
    # The same over a 16-rank MoE EP group named in full, where the engine would balance an
    # architecture of moe_model_arch_list (Kimi K3.1 joins it for adaptive EPLB only).
    "dep16-ep16-static-expert-placement": (
        dict(
            config_kwargs=dict(mapping=dict(_DEP16, moe_ep_size=16), spec_config=_DFLASH2),
            moe_config=MoeConfig(load_balancer=_STATIC_PLACEMENT),
            max_num_tokens=256,
        ),
        _DEP_TARGET,
    ),
    "moe-backend-trtllm": (dict(moe_config=MoeConfig(backend="TRTLLM")), _TEP_TARGET),
    # Rejection sampling with the rule the targets run, named or left at its default.
    "rejection-sampling-default-method": (
        dict(config_kwargs=dict(spec_config=_dflash2(changes=dict(use_rejection_sampling=True)))),
        _TEP_TARGET,
    ),
    "rejection-sampling-block": (
        dict(
            config_kwargs=dict(
                spec_config=_dflash2(
                    changes=dict(use_rejection_sampling=True, rejection_sample_method="block")
                )
            )
        ),
        _TEP_TARGET,
    ),
    # Attention TP exchanges no tokens: neither the exchange variable nor the MPI session is read.
    "tep8-exchange-and-mpi-unread": (
        dict(
            env=dict(TRTLLM_FORCE_COMM_METHOD="DEEPEP"),
            patch=dict(mpi_disabled=lambda: True),
        ),
        _TEP_TARGET,
    ),
    "disagg-python-nixl": (
        dict(
            config_kwargs=dict(spec_config=_DFLASH2),
            cache_transceiver_config=CacheTransceiverConfig(
                backend="NIXL", transceiver_runtime="PYTHON"
            ),
        ),
        _TEP_TARGET,
    ),
    # The checkpoint's recipe keeps every attention projection BF16.
    "checkpoint-quantization": (
        dict(config_kwargs=dict(quant_config=_checkpoint_quant_config())),
        _TEP_TARGET,
    ),
}


@pytest.mark.parametrize("case", list(_ADMITTED.values()), ids=list(_ADMITTED))
def test_k31_admitted_deployments(monkeypatch, case):
    changes, expected = case
    config, args = _deployment(monkeypatch, changes)
    llm_args = _llm_args("require", **args)
    # With the load balancer the loader passes, so a static placement meets the EPLB mode check.
    assert _qualified(modeling_v2_resolve(_as_loaded(config, llm_args), llm_args)) == expected


# What the NoTarget of a latent KV cache other than FP8 or the checkpoint's BF16 asks for.
_FP8_KV_ONLY = re.escape(
    "latent KV cache (kv_cache_config.dtype='fp8') or the checkpoint's BF16 latents ('auto')"
)
_LOAD_BALANCER = ("sm_103 DEP16 perf target", "drop moe_config.load_balancer")

# (``_deployment`` changes, what the NoTarget names: a pattern or a tuple of them).
_NEAR_MISSES = {
    "other-shape": (dict(text=dict(hidden_size=6144)), "shape"),
    "no-dsa-config": (dict(text=dict(dsa_config=None)), "dsa_config"),
    "layer-of-two-kinds": (
        dict(text=dict(linear_attn_config=dict(_LAYER_KINDS, kda_layers=[1, 2, 3, 4, 5, 6, 7]))),
        "layer 4 must be exactly one of",
    ),
    "dense-mla-layer": (
        dict(text=dict(dsa_config=dict(_DSA_CONFIG, dsa_layers=[4]))),
        "MLA layers \\[8\\] are not in dsa_config.dsa_layers",
    ),
    "no-latent-moe": (
        dict(text=dict(routed_expert_hidden_size=None)),
        "routed_expert_hidden_size",
    ),
    "nvfp4-experts": (dict(quant_format="nvfp4"), "MXFP4"),
    "no-dsa-sparse": (
        dict(
            config_kwargs=dict(sparse=False),
            sparse=RocketSparseAttentionConfig(),
            kv=dict(enable_block_reuse=False),
        ),
        re.escape("algorithm 'dsa' (got 'rocket')"),
    ),
    "flashinfer-attention": (dict(attn_backend="FLASHINFER"), "attn_backend 'FLASHINFER'"),
    "nvfp4-kv": (dict(kv_dtype="nvfp4"), _FP8_KV_ONLY),
    "bfloat16-kda-state": (
        dict(kv=dict(mamba_ssm_cache_dtype="bfloat16")),
        "KDA recurrent state in FP32",
    ),
    "dflash1-drafter": (
        dict(
            config_kwargs=dict(
                spec_config=_dflash2(
                    architecture="DFlashDraftModel", conv_kernel_size=0, selector_rank=0
                )
            )
        ),
        "spec_dec_variant 1",
    ),
    # A gate trip turns drafting off mid-flight and changes the KDA replay width.
    "speculation-gate": (
        dict(config_kwargs=dict(spec_config=_dflash2(changes=dict(acceptance_rate_threshold=0.3)))),
        "speculation gate",
    ),
    "pp2": (
        dict(config_kwargs=dict(mapping=dict(world_size=16, tp_size=8, pp_size=2))),
        "pipeline",
    ),
    "tep64": (
        dict(config_kwargs=dict(mapping=dict(world_size=64, tp_size=64))),
        "attention TP 64",
    ),
    "dep1": (dict(config_kwargs=dict(mapping=_dep(1))), "attention DP over 1"),
    "helix8-block-reuse": (
        dict(
            config_kwargs=dict(mapping=_helix(8), spec_config=_DFLASH2),
            kv=dict(enable_block_reuse=True),
        ),
        "Helix requires block reuse disabled",
    ),
    "moe-cutlass": (
        dict(moe_config=MoeConfig(backend="CUTLASS")),
        "TRTLLM MoE backend",
    ),
    "softmax-router": (dict(text=dict(moe_router_activation_func="softmax")), "sigmoid"),
    "dep16-without-mpi": (
        dict(config_kwargs=dict(mapping=_DEP16), patch=dict(mpi_disabled=lambda: True)),
        "MPI session",
    ),
    # A static expert placement runs on the sm_103 DEP16 perf target only.
    "load-balancer-tep8": (
        dict(moe_config=MoeConfig(load_balancer=MoeLoadBalancerConfig(num_slots=896))),
        _LOAD_BALANCER,
    ),
    "kv-manager-v1": (dict(kv=dict(use_kv_cache_manager_v2=False)), "V2"),
    "beam2": (dict(max_beam_width=2), "beam width"),
    "disagg-ucx": (
        dict(cache_transceiver_config=CacheTransceiverConfig(backend="UCX")),
        "Python NIXL",
    ),
    "compute-capability-sm100": (dict(capability=(10, 0)), "sm_100 is not validated yet"),
    # The target loads BF16 attention projections: one quantized per layer gets a NoTarget instead
    # of a load-time failure.
    "quantized-attention": (
        dict(
            config_kwargs=dict(
                quant_config=QuantConfig(
                    quant_algo=QuantAlgo.MIXED_PRECISION, kv_cache_quant_algo=QuantAlgo.FP8
                ),
                quant_config_dict={
                    "language_model.model.layers.7.self_attn.kv_b_proj": QuantConfig(
                        quant_algo=QuantAlgo.FP8_BLOCK_SCALES, group_size=128
                    )
                },
            )
        ),
        (
            "model.layers.7.self_attn.kv_b_proj is quantized as FP8_BLOCK_SCALES",
            re.escape("ignore 're:.*self_attn.*'"),
        ),
    ),
    # The routed experts load as MXFP4 only.
    "unquantized-routed-experts": (
        dict(
            config_kwargs=dict(
                quant_config=_checkpoint_quant_config(
                    ignore=[*_CHECKPOINT_IGNORE, "re:.*block_sparse_moe\\.experts.*"]
                )
            )
        ),
        re.escape("language_model.model.layers.0.block_sparse_moe.experts are excluded"),
    ),
}


@pytest.mark.parametrize("case", list(_NEAR_MISSES.values()), ids=list(_NEAR_MISSES))
@pytest.mark.parametrize("mode", ["auto", "require"])
def test_k31_near_misses_do_not_match(monkeypatch, case, mode):
    changes, missed = case
    config, args = _deployment(monkeypatch, changes)
    with pytest.raises(ValueError) as refusal:
        modeling_v2_resolve(config, _llm_args(mode, **args))
    for pattern in missed if isinstance(missed, tuple) else (missed,):
        assert re.search(pattern, str(refusal.value)), (pattern, str(refusal.value))


_HELIX8_NO_REUSE = dict(config_kwargs=dict(mapping=_helix(8)), kv=dict(enable_block_reuse=False))
# Helix CP 8 with a MoE TP split: a layout of the Helix perf target (``_HELIX8_CASES``).
_HELIX8_MOE_TP4 = dict(_helix(8), moe_tp_size=4, moe_ep_size=2)
_DISAGG = CacheTransceiverConfig(backend="NIXL", transceiver_runtime="PYTHON")

# Settings a user sets (the arguments, an environment variable, the layout) that the MXFP4 targets
# refuse at load, refused by routing instead: (``_deployment`` changes, what the NoTarget names).
_LOAD_TIME_REFUSALS = {
    # An AUTO the arguments set stays AUTO, which the engine resolves to CUTLASS for Kimi K3.1.
    "moe-backend-auto-named": (
        dict(moe_config=MoeConfig(backend="AUTO")),
        "TRTLLM MoE backend, got AUTO",
    ),
    "drafter-attention-backend": (
        dict(config_kwargs=dict(spec_config=_dflash2(changes=dict(attention_backend="TRTLLM")))),
        "speculative_config.attention_backend 'TRTLLM'",
    ),
    "rejection-sampling-standard-named": (
        dict(
            config_kwargs=dict(
                spec_config=_dflash2(
                    changes=dict(use_rejection_sampling=True, rejection_sample_method="standard")
                )
            )
        ),
        "rejection_sample_method 'standard'",
    ),
    "k8": (
        dict(config_kwargs=dict(spec_config=_dflash2(8))),
        "max_draft_len 8: the Kimi K3.1 targets verify at most 7 drafts",
    ),
    "kda-heads-over-tep8": (
        dict(text=dict(linear_attn_config=dict(_LAYER_KINDS, num_heads=36))),
        "36 KDA heads",
    ),
    "drafter-heads-over-helix8": (
        dict(
            _HELIX8_NO_REUSE,
            config_kwargs=dict(
                mapping=_helix(8), spec_config=_dflash2(drafter=dict(num_attention_heads=36))
            ),
        ),
        "its 36 attention heads over the 8 Helix ranks",
    ),
    # The DFlash2 drafter shards its one latent over every rank: the target's CP groups at TP 1 only.
    "dflash2-helix-tp2xcp4": (
        dict(
            config_kwargs=dict(mapping=_helix(4, tp=2), spec_config=_DFLASH2),
            kv=dict(enable_block_reuse=False),
        ),
        "run Helix with DFlash2 at tp_size 1, or draft with DSpark",
    ),
    "context-server-without-transceiver": (
        dict(env=dict(TRTLLM_DISAGG_ROLE="context"), config_kwargs=dict(spec_config=_DFLASH2)),
        "without cache_transceiver_config",
    ),
    "unified-draft-cache-swa-scratch-reuse": (
        dict(
            config_kwargs=dict(spec_config=_DFLASH2),
            cache_transceiver_config=_DISAGG,
            kv=dict(enable_swa_scratch_reuse=True),
        ),
        "kv_cache_config.enable_swa_scratch_reuse",
    ),
    "unified-draft-cache-pool-ratio": (
        dict(
            config_kwargs=dict(mapping=_helix(8), spec_config=_DFLASH2),
            kv=dict(enable_block_reuse=False, pool_ratio=[0.5, 0.5]),
        ),
        "kv_cache_config.pool_ratio",
    ),
    "placement-max-num-tokens": (
        dict(_DEP16_DFLASH2, moe_config=MoeConfig(load_balancer=_STATIC_PLACEMENT)),
        "lower max_num_tokens to 256 or use identity placement",
    ),
    "placement-without-a-layer": (
        dict(
            _DEP16_DFLASH2,
            moe_config=MoeConfig(
                load_balancer=MoeLoadBalancerConfig(
                    num_slots=896,
                    initial_global_assignments={layer: list(range(896)) for layer in range(1, 8)},
                )
            ),
        ),
        "no entry for routed-MoE layer 0",
    ),
    "placement-not-a-permutation": (
        dict(
            _DEP16_DFLASH2,
            moe_config=MoeConfig(
                load_balancer=MoeLoadBalancerConfig(
                    num_slots=896,
                    initial_global_assignments={layer: [0] * 896 for layer in range(8)},
                )
            ),
        ),
        "layer 0 is not a permutation of the 896 experts",
    ),
    "dep16-odd-gpus-per-node": (
        dict(config_kwargs=dict(mapping=dict(_DEP16, gpus_per_node=1), spec_config=_DFLASH2)),
        "gpus_per_node 1",
    ),
}


@pytest.mark.parametrize("case", list(_LOAD_TIME_REFUSALS.values()), ids=list(_LOAD_TIME_REFUSALS))
@pytest.mark.parametrize("mode", ["auto", "require"])
def test_k31_refuses_what_the_mxfp4_targets_refuse_at_load(monkeypatch, case, mode):
    changes, missed = case
    config, args = _deployment(monkeypatch, changes)
    with pytest.raises(ValueError, match=re.escape(missed)):
        modeling_v2_resolve(config, _llm_args(mode, **args))


def _mapping(tp, adp=False, moe=None, pp=1, cp=1, helix=False):
    """A Mapping stand-in: the routing reads only these fields."""
    moe_tp, moe_ep = moe if moe is not None else (None, None)
    return types.SimpleNamespace(
        tp_size=tp,
        pp_size=pp,
        cp_size=cp,
        has_cp_helix=lambda: helix and cp > 1,
        enable_attention_dp=adp,
        moe_tp_ep_user_specified=moe is not None,
        moe_tp_size=moe_tp,
        moe_ep_size=moe_ep,
    )


@pytest.mark.parametrize(
    "mapping, missed, widened",
    [
        (_mapping(8, moe=(2, 2)), "must equal tp_size", False),
        (_mapping(16, adp=True, moe=(1, 16)), None, False),
        (_mapping(8, cp=2), "context parallelism is Helix", False),
        (_mapping(4, adp=True, cp=2, helix=True), "context parallelism is Helix", False),
        (_mapping(1, cp=8, helix=True), None, False),
        (_mapping(2, cp=4, helix=True), None, False),
        (_mapping(4, cp=2, helix=True), None, False),
        (_mapping(2, cp=4, helix=True, moe=(2, 4)), None, False),
        (_mapping(2, cp=4, helix=True, moe=(2, 2)), "must equal tp_size 8", False),
        (_mapping(3, cp=2, helix=True), "Helix TP 3 x CP 2", False),
        (_mapping(8, cp=8, helix=True), "Helix TP 8 x CP 8", False),
        (_mapping(3, moe=(1, 3)), "must divide the 896", True),
    ],
    ids=[
        "moe-split-product",
        "dep16-ep16",
        "cp2-not-helix",
        "helix-attention-dp",
        "helix-tp1xcp8",
        "helix-tp2xcp4",
        "helix-tp4xcp2",
        "helix-tp2xcp4-moetp2ep4",
        "helix-moe-split-product",
        "helix-tp3xcp2",
        "helix-tp8xcp8",
        "moe-ep-3",
    ],
)
def test_k31_mapping_rules(monkeypatch, mapping, missed, widened):
    """MoE split and divisibility rules no Mapping built from LLM arguments reaches. Every admitted
    attention TP size divides the 96 heads and the 896 experts, so ``widened`` admits more sizes to
    reach those rules themselves."""
    if widened:
        monkeypatch.setattr(routing, "_ATTENTION_TP_SIZES", (1, 2, 3, 4, 8, 16, 32, 64))
    reason = routing._mapping_mismatch(mapping)
    if missed is None:
        assert reason is None
    else:
        assert reason is not None and missed in reason


@pytest.mark.parametrize(
    "setting, options",
    [
        ("enable_return_routed_experts", {"enable_return_routed_experts": True}),
        (
            "kda_2fp4_replay",
            {
                "kv": {
                    "use_kv_cache_manager_v2": True,
                    "mamba_state_config": {"kda_2fp4_replay": True},
                }
            },
        ),
        ("TRTLLM_ENABLE_PDL", {"env_overrides": {"TRTLLM_ENABLE_PDL": "0"}}),
        (
            "TRTLLM_DISABLE_FUSED_DSA_METADATA",
            {"env_overrides": {"TRTLLM_DISABLE_FUSED_DSA_METADATA": "1"}},
        ),
    ],
)
def test_routing_rejects_unsupported_execution_settings(setting, options):
    config = _model_config(_k31_config(), **_TEP8)
    with pytest.raises(ValueError, match=setting):
        modeling_v2_resolve(config, _llm_args(**options))


# On sm_103 with FP8 KV, TEP/DEP perf layouts route to the SM 10.3 perf targets (which run
# standalone GQA DSpark); sm_107, BF16 latents, and Helix run on the general target.
_DSPARK_ADMITTED = {
    "tep8": (dict(config_kwargs=dict(spec_config=_DSPARK)), _TEP_TARGET),
    "tep16-moetp4ep4": (
        dict(config_kwargs=dict(mapping=_LAYOUTS["tep16-moetp4ep4"], spec_config=_DSPARK)),
        _TEP_TARGET,
    ),
    "dep16": (dict(config_kwargs=dict(mapping=_DEP16, spec_config=_DSPARK)), _DEP_TARGET),
    "sm107-tep8": (dict(capability=(10, 7), config_kwargs=dict(spec_config=_DSPARK)), _TARGET),
    "disagg-generation": (
        dict(config_kwargs=dict(spec_config=_DSPARK), cache_transceiver_config=_DISAGG),
        _TEP_TARGET,
    ),
    "disagg-context": (
        dict(
            env=dict(TRTLLM_DISAGG_ROLE="context"),
            config_kwargs=dict(spec_config=_DSPARK),
            cache_transceiver_config=_DISAGG,
        ),
        _TEP_TARGET,
    ),
    "disagg-helix8-generation": (
        dict(
            config_kwargs=dict(mapping=_helix(8), spec_config=_DSPARK),
            kv=dict(enable_block_reuse=False),
            cache_transceiver_config=_DISAGG,
        ),
        _TARGET,
    ),
    # Helix TP x CP: the drafter's query and KV heads split over the TP ranks, its pages over each CP group.
    **{
        f"disagg-helix-tp{tp}xcp{cp}-generation": (
            dict(
                config_kwargs=dict(mapping=_helix(cp, tp=tp), spec_config=_DSPARK),
                kv=dict(enable_block_reuse=False),
                cache_transceiver_config=_DISAGG,
            ),
            _TARGET,
        )
        for tp, cp in ((2, 2), (2, 4), (4, 2), (2, 8), (4, 4), (8, 2), (16, 2))
    },
    # A hub drafter before download: its config is checked once it is a local directory.
    "drafter-not-local": (
        dict(
            config_kwargs=dict(
                spec_config=DSparkDecodingConfig(max_draft_len=5, speculative_model=_DUMMY_MODEL)
            )
        ),
        _TEP_TARGET,
    ),
    # An aggregated server drafted every block it verifies.
    "aggregated-rejection-sampling": (
        dict(config_kwargs=dict(spec_config=_dspark(changes=dict(use_rejection_sampling=True)))),
        _TEP_TARGET,
    ),
    # A drafter whose config names no mask token takes the arguments'.
    "mask-token-from-the-arguments": (
        dict(
            config_kwargs=dict(
                spec_config=_dspark(mask_token_id=None, changes=dict(mask_token_id=163839))
            )
        ),
        _TEP_TARGET,
    ),
    # A context server's drafter builds no MLP, so its width need not split over the ranks.
    "disagg-context-mlp-width": (
        dict(
            capability=(10, 7),
            env=dict(TRTLLM_DISAGG_ROLE="context"),
            config_kwargs=dict(spec_config=_dspark(layer=dict(intermediate_size=14340))),
            cache_transceiver_config=_DISAGG,
        ),
        _TARGET,
    ),
}

# The batch size of the DSpark cases: the context ring of the default 2048 is refused on the
# general target (``test_k31_dspark_bounds_the_context_ring``).
_DSPARK_BATCH = dict(max_batch_size=8)


@pytest.mark.parametrize("case", list(_DSPARK_ADMITTED.values()), ids=list(_DSPARK_ADMITTED))
def test_k31_dspark_runs_on_the_general_target(monkeypatch, case):
    changes, expected = case
    config, args = _deployment(monkeypatch, changes)
    target = modeling_v2_resolve(config, _llm_args("require", **_DSPARK_BATCH, **args))
    assert _qualified(target) == expected


def test_k31_dspark_bounds_the_context_ring(monkeypatch):
    """Outside Helix the general-target worker keeps a ring of the drafter's window for every
    sequence slot, beside the KV cache: 2080 rows of 5 layers' 4096-byte ``[K | V]`` rows here,
    40.6 MiB a slot, within 16 GiB a rank."""
    config, args = _deployment(
        monkeypatch, dict(capability=(10, 7), config_kwargs=dict(spec_config=_DSPARK))
    )
    with pytest.raises(
        ValueError, match=re.escape("max_batch_size 2048 (the default; it is unset)")
    ):
        modeling_v2_resolve(config, _llm_args("require", **args))
    with pytest.raises(ValueError, match=re.escape("set max_batch_size to at most 402")):
        modeling_v2_resolve(config, _llm_args("require", max_batch_size=403, **args))
    target = modeling_v2_resolve(config, _llm_args("require", max_batch_size=402, **args))
    assert _qualified(target) == _TARGET
    # Under Helix the context lives in the unified draft cache: no ring to bound.
    config, args = _deployment(monkeypatch, _DSPARK_ADMITTED["disagg-helix8-generation"][0])
    assert _qualified(modeling_v2_resolve(config, _llm_args("require", **args))) == _TARGET


def test_k31_dspark_builds_no_separate_draft_kv_cache():
    """The model loader turns the separate draft KV cache off for a standalone DSpark drafter when the routed
    target class declares that it keeps the drafter's context itself, as the Kimi K3.1 hooks do. It reads the
    class, so no target and a target whose hooks are a property of its instances keep the flag, without an error."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.runtime import K31_RUNTIME_HOOKS
    from tensorrt_llm._torch.pyexecutor.model_loader import disable_unused_separate_draft_kv_cache

    class DeclaresHooks:
        runtime_hooks = K31_RUNTIME_HOOKS

    class InstanceHooks:
        @property
        def runtime_hooks(self):
            return K31_RUNTIME_HOOKS

    def separate_cache_allowed(target) -> bool:
        spec_config = _dspark()
        config = _model_config(_k31_config(), spec_config=spec_config, **_TEP8)
        disable_unused_separate_draft_kv_cache(replace(config, modeling_v2_target=target))
        return spec_config._allow_separate_draft_kv_cache

    assert not separate_cache_allowed(DeclaresHooks)
    assert separate_cache_allowed(None)
    assert separate_cache_allowed(InstanceHooks)


# On sm_103 the tep and dep perf targets take their layouts with DSpark too, on the engine's GQA drafter: under
# their own checks (the TRTLLM draft attention the family's drafter refuses is theirs), with its context in the
# engine's separate draft KV cache manager.
_DSPARK_PERF = ("tep8", "tep16-moetp4ep4", "dep16")


@pytest.mark.parametrize("layout", _DSPARK_PERF)
def test_k31_dspark_keeps_the_sm103_perf_targets(monkeypatch, layout):
    from tensorrt_llm._torch.pyexecutor.model_loader import disable_unused_separate_draft_kv_cache

    spec_config = _dspark(changes=dict(attention_backend="TRTLLM"))
    changes = dict(config_kwargs=dict(mapping=_LAYOUTS[layout], spec_config=spec_config))
    config, args = _deployment(monkeypatch, changes)
    target = modeling_v2_resolve(config, _llm_args("require", **args))
    assert _qualified(target) == _SM103_PERF[layout]
    disable_unused_separate_draft_kv_cache(replace(config, modeling_v2_target=target))
    assert spec_config._allow_separate_draft_kv_cache


# The engine's GQA drafter of the tep and dep perf targets keeps its context as K / V planes, the family's drafter as
# one row per token and layer. ``TRTLLM_K31_DSPARK_CONTEXT_ROWS=1`` asks a tep perf context server for the rows (for
# a generation server on the general or the Helix target): it stays on the tep perf target, which builds the
# family's drafter there, under the family's checks. The TRTLLM draft attention tells the two apart: the perf
# targets' own checks take it, the family's refuse it.
_ROWS_ENV = "TRTLLM_K31_DSPARK_CONTEXT_ROWS"
_CONTEXT = dict(TRTLLM_DISAGG_ROLE="context")
_ROWS_CONTEXT = dict(_CONTEXT, **{_ROWS_ENV: "1"})
_DSPARK_TRTLLM = _dspark(changes=dict(attention_backend="TRTLLM"))
# (``_deployment`` changes, the target).
_DSPARK_CONTEXT_ROWS = {
    "tep8-context": (
        dict(
            env=_ROWS_CONTEXT,
            config_kwargs=dict(spec_config=_DSPARK),
            cache_transceiver_config=_DISAGG,
        ),
        _TEP_TARGET,
    ),
    "tep16-context": (
        dict(
            env=_ROWS_CONTEXT,
            config_kwargs=dict(mapping=_LAYOUTS["tep16-moetp4ep4"], spec_config=_DSPARK),
            cache_transceiver_config=_DISAGG,
        ),
        _TEP_TARGET,
    ),
    # The arguments' env_overrides take precedence over the environment: off there, the switch is off.
    "tep8-context-env-overrides-off": (
        dict(
            env=_ROWS_CONTEXT,
            config_kwargs=dict(spec_config=_DSPARK_TRTLLM),
            cache_transceiver_config=_DISAGG,
            env_overrides={_ROWS_ENV: "0"},
        ),
        _TEP_TARGET,
    ),
    # Without the switch a tep context server builds the engine's GQA drafter.
    "tep8-context-unset": (
        dict(
            env=_CONTEXT,
            config_kwargs=dict(spec_config=_DSPARK_TRTLLM),
            cache_transceiver_config=_DISAGG,
        ),
        _TEP_TARGET,
    ),
    "tep8-context-off": (
        dict(
            env=dict(_CONTEXT, **{_ROWS_ENV: "0"}),
            config_kwargs=dict(spec_config=_DSPARK_TRTLLM),
            cache_transceiver_config=_DISAGG,
        ),
        _TEP_TARGET,
    ),
    # Generation and aggregated servers ignore the switch.
    "tep8-generation": (
        dict(
            env={"TRTLLM_DISAGG_ROLE": "generation", _ROWS_ENV: "1"},
            config_kwargs=dict(spec_config=_DSPARK_TRTLLM),
            cache_transceiver_config=_DISAGG,
        ),
        _TEP_TARGET,
    ),
    "tep8-aggregated": (
        dict(env={_ROWS_ENV: "1"}, config_kwargs=dict(spec_config=_DSPARK_TRTLLM)),
        _TEP_TARGET,
    ),
    "dep16-aggregated": (
        dict(
            env={_ROWS_ENV: "1"},
            config_kwargs=dict(mapping=_DEP16, spec_config=_DSPARK_TRTLLM),
        ),
        _DEP_TARGET,
    ),
    # The context-rows drafter builds no MLP. Its width need not split over the 16 ranks, for every spelling of the
    # context role.
    **{
        f"tep16-context-mlp-width-role-{role}": (
            dict(
                env={"TRTLLM_DISAGG_ROLE": role, _ROWS_ENV: "1"},
                config_kwargs=dict(
                    mapping=_LAYOUTS["tep16-moetp4ep4"],
                    spec_config=_dspark(layer=dict(intermediate_size=14344)),
                ),
                cache_transceiver_config=_DISAGG,
            ),
            _TEP_TARGET,
        )
        for role in ("context", "CONTEXT", "ctx0")
    },
    # A context server on the general target builds the family's drafter with or without it.
    "general-context": (
        dict(
            capability=(10, 7),
            env=_ROWS_CONTEXT,
            config_kwargs=dict(spec_config=_DSPARK),
            cache_transceiver_config=_DISAGG,
        ),
        _TARGET,
    ),
}


@pytest.mark.parametrize(
    "case", list(_DSPARK_CONTEXT_ROWS.values()), ids=list(_DSPARK_CONTEXT_ROWS)
)
def test_k31_dspark_context_rows_switch(monkeypatch, case):
    changes, expected = case
    config, args = _deployment(monkeypatch, changes)
    target = modeling_v2_resolve(config, _llm_args("require", **_DSPARK_BATCH, **args))
    assert _qualified(target) == expected


# (``_deployment`` changes, what the NoTarget names): the family's checks on a tep context server asked for the
# rows, and the perf targets' context servers that have no such build.
_DSPARK_CONTEXT_ROWS_REFUSED = {
    "family-checks-draft-attention": (
        dict(
            env=_ROWS_CONTEXT,
            config_kwargs=dict(spec_config=_DSPARK_TRTLLM),
            cache_transceiver_config=_DISAGG,
        ),
        "decodes its block with its own attention (VANILLA)",
    ),
    "family-checks-rejection-sampling": (
        dict(
            env=_ROWS_CONTEXT,
            config_kwargs=dict(spec_config=_dspark(changes=dict(use_rejection_sampling=True))),
            cache_transceiver_config=_DISAGG,
        ),
        "DSpark rejection sampling (use_rejection_sampling) on a disaggregated server",
    ),
    "dep16-context": (
        dict(
            env=_ROWS_CONTEXT,
            config_kwargs=dict(mapping=_DEP16, spec_config=_DSPARK),
            cache_transceiver_config=_DISAGG,
        ),
        f"{_ROWS_ENV}=1 on a context server of the dep perf target",
    ),
    # The arguments' env_overrides take precedence over the environment: on there, the switch is on.
    "env-overrides-switch": (
        dict(
            env=dict(_CONTEXT, **{_ROWS_ENV: "0"}),
            config_kwargs=dict(spec_config=_DSPARK_TRTLLM),
            cache_transceiver_config=_DISAGG,
            env_overrides={_ROWS_ENV: "1"},
        ),
        "decodes its block with its own attention (VANILLA)",
    ),
    "env-overrides-role": (
        dict(
            env={_ROWS_ENV: "1"},
            config_kwargs=dict(spec_config=_DSPARK_TRTLLM),
            cache_transceiver_config=_DISAGG,
            env_overrides={"TRTLLM_DISAGG_ROLE": "context"},
        ),
        "decodes its block with its own attention (VANILLA)",
    ),
    # Every spelling of the context role that the runtime accepts asks for the rows.
    **{
        f"role-{role}": (
            dict(
                env={"TRTLLM_DISAGG_ROLE": role, _ROWS_ENV: "1"},
                config_kwargs=dict(spec_config=_DSPARK_TRTLLM),
                cache_transceiver_config=_DISAGG,
            ),
            "decodes its block with its own attention (VANILLA)",
        )
        for role in ("CONTEXT", "ctx0")
    },
    # A value other than 0 or 1 is refused, with the variable's name.
    **{
        f"switch-value-{value}": (
            dict(
                env={**_CONTEXT, _ROWS_ENV: value},
                config_kwargs=dict(spec_config=_DSPARK),
                cache_transceiver_config=_DISAGG,
            ),
            f"{_ROWS_ENV} must be 0 or 1, got {value!r}",
        )
        for value in ("true", "yes", "2")
    },
    # Every spelling of the context role without a cache transceiver is refused at admission, before a drafter
    # with no destination for its rows is built.
    **{
        f"no-transceiver-role-{role}": (
            dict(
                env={"TRTLLM_DISAGG_ROLE": role, _ROWS_ENV: "1"},
                config_kwargs=dict(spec_config=_DSPARK),
            ),
            "cache_transceiver_config",
        )
        for role in ("context", "CONTEXT", "ctx0")
    },
}


@pytest.mark.parametrize(
    "case",
    list(_DSPARK_CONTEXT_ROWS_REFUSED.values()),
    ids=list(_DSPARK_CONTEXT_ROWS_REFUSED),
)
def test_k31_dspark_context_rows_refusals_name_the_setting(monkeypatch, case):
    changes, missed = case
    config, args = _deployment(monkeypatch, changes)
    with pytest.raises(ValueError, match=re.escape(missed)):
        modeling_v2_resolve(config, _llm_args("require", **_DSPARK_BATCH, **args))


# (``_deployment`` changes, what the NoTarget names).
_DSPARK_REFUSED = {
    "non-causal-window": (
        dict(config_kwargs=dict(spec_config=_dspark(sliding_window_non_causal=True))),
        "window attention is causal",
    ),
    "causality-not-stated": (
        dict(config_kwargs=dict(spec_config=_dspark(sliding_window_non_causal=None))),
        "window attention is causal",
    ),
    "full-attention-layers": (
        dict(
            config_kwargs=dict(spec_config=_dspark(layer=dict(layer_types=["full_attention"] * 5)))
        ),
        "one sliding window over all its layers",
    ),
    "attention-backend-trtllm": (
        dict(config_kwargs=dict(spec_config=_dspark(changes=dict(attention_backend="TRTLLM")))),
        "decodes its block with its own attention (VANILLA)",
    ),
    "confidence-scheduling": (
        dict(
            config_kwargs=dict(spec_config=_dspark(changes=dict(enable_confidence_scheduling=True)))
        ),
        "no DSpark confidence scheduling",
    ),
    "ancestral-draft-sampling": (
        dict(
            config_kwargs=dict(spec_config=_dspark(changes=dict(use_ancestral_draft_sampling=True)))
        ),
        "no use_ancestral_draft_sampling",
    ),
    "context-recompute-tail": (
        dict(config_kwargs=dict(spec_config=_dspark(changes=dict(context_recompute_tail=-1)))),
        "context_recompute_tail -1",
    ),
    "draft-length-8": (
        dict(config_kwargs=dict(spec_config=_dspark(8))),
        "max_draft_len 8",
    ),
    "speculation-gate": (
        dict(config_kwargs=dict(spec_config=_dspark(changes=dict(acceptance_rate_threshold=0.3)))),
        "speculation gate",
    ),
    # 16 KV heads do not split over 32 attention TP ranks.
    "tep32-kv-heads": (
        dict(
            config_kwargs=dict(
                mapping=dict(world_size=32, tp_size=32, moe_ep_size=8, moe_tp_size=4),
                spec_config=_DSPARK,
            )
        ),
        "16 KV heads over the 32 attention TP ranks",
    ),
    "query-heads-over-helix8": (
        dict(
            _HELIX8_NO_REUSE,
            config_kwargs=dict(
                mapping=_helix(8),
                spec_config=_dspark(layer=dict(num_attention_heads=36, num_key_value_heads=6)),
            ),
        ),
        "its 36 query heads over the 8 Helix ranks",
    ),
    # 96 query heads split over the 8 Helix ranks; 6 KV heads do not split over the 4 TP ranks.
    "kv-heads-over-helix-tp4xcp2": (
        dict(
            config_kwargs=dict(
                mapping=_helix(2, tp=4),
                spec_config=_dspark(layer=dict(num_key_value_heads=6)),
            ),
            kv=dict(enable_block_reuse=False),
            cache_transceiver_config=_DISAGG,
        ),
        "its 6 KV heads over the 4 TP ranks of the Helix layout",
    ),
    "context-server-without-transceiver": (
        dict(env=dict(TRTLLM_DISAGG_ROLE="context"), config_kwargs=dict(spec_config=_DSPARK)),
        "without cache_transceiver_config",
    ),
    "watermark": (
        dict(config_kwargs=dict(spec_config=_DSPARK), watermark_config={"key": 1}),
        "DSpark verification does not support watermark_config",
    ),
    # A generation request arrives with a block this server did not draft.
    "disagg-rejection-sampling": (
        dict(
            config_kwargs=dict(spec_config=_dspark(changes=dict(use_rejection_sampling=True))),
            cache_transceiver_config=_DISAGG,
        ),
        "DSpark rejection sampling (use_rejection_sampling) on a disaggregated server",
    ),
    # The Kimi K3.1 embedding has no row past its vocabulary for an unnamed mask token.
    "no-mask-token": (
        dict(config_kwargs=dict(spec_config=_dspark(mask_token_id=None))),
        "names no mask token",
    ),
    # The drafter runs the Markov head its checkpoint ships (rank 512, vanilla).
    "markov-rank-override": (
        dict(config_kwargs=dict(spec_config=_dspark(changes=dict(markov_rank=0)))),
        "speculative_config.markov_rank 0",
    ),
    "markov-head-type-override": (
        dict(config_kwargs=dict(spec_config=_dspark(changes=dict(markov_head_type="gated")))),
        "speculative_config.markov_head_type 'gated'",
    ),
    # 14340 is not a multiple of the 8 attention TP ranks the MLP is split over; 14336 is.
    "mlp-width-over-tep8": (
        dict(config_kwargs=dict(spec_config=_dspark(layer=dict(intermediate_size=14340)))),
        "MLP width 14340 (intermediate_size) over the 8 ranks",
    ),
    "helix-max-concurrency": (
        dict(
            _HELIX8_NO_REUSE,
            config_kwargs=dict(
                mapping=_helix(8), spec_config=_dspark(changes=dict(max_concurrency=1))
            ),
            cache_transceiver_config=_DISAGG,
        ),
        "no max_concurrency",
    ),
    # The Helix perf target builds the family's drafter, so its layouts are under the same checks.
    "helix8-perf-attention-backend-trtllm": (
        dict(
            _HELIX8_NO_REUSE,
            config_kwargs=dict(
                mapping=_HELIX8_MOE_TP4,
                spec_config=_dspark(changes=dict(attention_backend="TRTLLM")),
            ),
        ),
        "decodes its block with its own attention (VANILLA)",
    ),
}


@pytest.mark.parametrize("case", list(_DSPARK_REFUSED.values()), ids=list(_DSPARK_REFUSED))
def test_k31_dspark_refusals_name_the_setting(monkeypatch, case):
    changes, missed = case
    # Test the general-target DSpark refusals on sm_107 (unless a Helix/non-perf case already
    # targets the general target); SM 10.3 perf layouts route to the SM 10.3 GQA DSpark targets.
    raw_mapping = changes.get("config_kwargs", {}).get("mapping")
    is_helix = (isinstance(raw_mapping, Mapping) and raw_mapping.has_cp_helix()) or (
        isinstance(raw_mapping, dict) and raw_mapping.get("cp_config", {}).get("cp_type") == "HELIX"
    )
    if "capability" not in changes and not is_helix:
        changes = dict(changes, capability=(10, 7))
    config, args = _deployment(monkeypatch, changes)
    with pytest.raises(ValueError, match=re.escape(missed)):
        modeling_v2_resolve(config, _llm_args("require", **_DSPARK_BATCH, **args))


def test_k31_dspark_drafter_config_refusals():
    """What the general target reads off the drafter's own config: an MLA-shaped drafter, a backbone
    other than Qwen3, attention biases, a RoPE other than the plain one and a Markov head other than
    the vanilla one are refused."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec import dspark_config

    raw = dspark_config.dspark_checkpoint_config(_DSPARK.speculative_model)
    assert dspark_config.dspark_drafter_mismatch(raw) is None
    assert dspark_config.dspark_sliding_window(raw) == 2048
    backbone = raw["transformer_layer_config"]

    def refusal(top=None, layer=None):
        changed = dict(raw, **(top or {}))
        changed["transformer_layer_config"] = dict(backbone, **(layer or {}))
        return dspark_config.dspark_drafter_mismatch(changed)

    assert "MLA-shaped" in refusal(layer=dict(kv_lora_rank=512, qk_rope_head_dim=64))
    assert "Qwen3 backbone" in refusal(layer=dict(model_type="llama"))
    assert "no bias" in refusal(layer=dict(attention_bias=True))
    linear_rope = dict(rope_type="linear", rope_theta=10000.0, factor=2.0)
    assert "rope_type 'linear'" in refusal(layer=dict(rope_parameters=linear_rope))
    assert "vanilla Markov head" in refusal(top=dict(markov_head_type="rnn"))
    assert "do not group" in refusal(layer=dict(num_key_value_heads=7))
    # The window fields are read from the backbone, else from the top level.
    flat = dict(backbone, **{k: v for k, v in raw.items() if k != "transformer_layer_config"})
    flat.pop("speculators_model_type")
    assert dspark_config.dspark_sliding_window(flat) == 2048


@pytest.mark.parametrize("reject", [False, True])
def test_dflash2_watermark_rejected(reject):
    spec = _dflash2(fields={"use_rejection_sampling": reject})
    config = _model_config(_k31_config(), spec_config=spec, **_TEP8)
    with pytest.raises(ValueError, match="DFlash2 verification does not support watermark_config"):
        modeling_v2_resolve(config, _llm_args(watermark_config={"key": 1}))
    assert modeling_v2_resolve(config, _llm_args()) is not None


@pytest.mark.parametrize("kv", [{}, {"enable_block_reuse": False}])
def test_k31_helix_routes_with_managed_cache(kv):
    # CP 8 with graphs, overlap and DFlash2: the padded batch sizes a helix generation server at
    # batch 16 captures. Routing reads neither the overlap nor the graph settings.
    graph_config = CudaGraphConfig(batch_sizes=[1, 2, 4, 8, 16], enable_padding=True)
    args = _llm_args(
        mode="require",
        cuda_graph_config=graph_config,
        disable_overlap_scheduler=False,
        kv=kv,
    )
    config = _model_config(_k31_config(), spec_config=_DFLASH2, **_helix(8))
    assert _qualified(modeling_v2_resolve(config, args)) == _TARGET


@pytest.mark.parametrize("tp, cp", [(2, 4), (4, 2)], ids=["tp2xcp4", "tp4xcp2"])
def test_k31_helix_tp_x_cp_routes_without_a_drafter(tp, cp):
    """Helix with TP above 1 runs the general target: the heads split over the tp x cp ranks."""
    config = _model_config(_k31_config(), **_helix(cp, tp=tp))
    args = _llm_args(mode="require", kv={"enable_block_reuse": False})
    assert _qualified(modeling_v2_resolve(config, args)) == _TARGET


# (capability, MoE TP x EP, drafter, index-key dtype, target): Helix CP 8 on sm_103 with a MoE TP split, a drafter
# (DFlash2, or standalone DSpark on the family's drafter) and FP8 index keys, as a disaggregated generation server
# without block reuse, runs the Helix perf target; the
# EP-only split, no drafter, FP4 index keys and sm_107 keep the general target.
_HELIX8_CASES = {
    "moe-tp8-ep1": ((10, 3), (8, 1), _DFLASH2, "fp8", _HELIX8_TARGET),
    "moe-tp4-ep2": ((10, 3), (4, 2), _DFLASH2, "fp8", _HELIX8_TARGET),
    "moe-tp2-ep4": ((10, 3), (2, 4), _DFLASH2, "fp8", _HELIX8_TARGET),
    "moe-ep8": ((10, 3), (1, 8), _DFLASH2, "fp8", _TARGET),
    "no-drafter": ((10, 3), (4, 2), None, "fp8", _TARGET),
    "fp4-index-keys": ((10, 3), (4, 2), _DFLASH2, "fp4", _TARGET),
    "sm107": ((10, 7), (4, 2), _DFLASH2, "fp8", _TARGET),
    "dspark-moe-tp8-ep1": ((10, 3), (8, 1), _DSPARK, "fp8", _HELIX8_TARGET),
    "dspark-moe-tp4-ep2": ((10, 3), (4, 2), _DSPARK, "fp8", _HELIX8_TARGET),
    "dspark-moe-tp2-ep4": ((10, 3), (2, 4), _DSPARK, "fp8", _HELIX8_TARGET),
    "dspark-moe-ep8": ((10, 3), (1, 8), _DSPARK, "fp8", _TARGET),
    "dspark-fp4-index-keys": ((10, 3), (4, 2), _DSPARK, "fp4", _TARGET),
    "dspark-sm107": ((10, 7), (4, 2), _DSPARK, "fp8", _TARGET),
}


def _helix8_deployment(monkeypatch, capability=(10, 3), moe=(4, 2), mnnvl_missing=False):
    on_gpu(monkeypatch, capability)
    monkeypatch.setattr(routing, "_mnnvl_missing", lambda *_: mnnvl_missing)
    return _model_config(
        _k31_config(),
        spec_config=_DFLASH2,
        indexer_k_dtype="fp8",
        **dict(_helix(8), moe_tp_size=moe[0], moe_ep_size=moe[1]),
    )


@pytest.mark.parametrize("case", list(_HELIX8_CASES.values()), ids=list(_HELIX8_CASES))
def test_k31_helix8_picks_the_target(monkeypatch, case):
    capability, (moe_tp, moe_ep), spec_config, indexer_k_dtype, expected = case
    on_gpu(monkeypatch, capability)
    monkeypatch.setattr(routing, "_mnnvl_missing", lambda *_: False)
    mapping = dict(_helix(8), moe_tp_size=moe_tp, moe_ep_size=moe_ep)
    config = _model_config(
        _k31_config(), spec_config=spec_config, indexer_k_dtype=indexer_k_dtype, **mapping
    )
    for mode in ("auto", "require"):
        args = _llm_args(
            mode,
            indexer_k_dtype=indexer_k_dtype,
            kv=dict(enable_block_reuse=False),
            cache_transceiver_config=_DISAGG,
        )
        assert _qualified(modeling_v2_resolve(config, args)) == expected


# The Helix perf target is validated for a disaggregated generation server without block reuse on GPUs with
# multicast memory (its accuracy waiver names that deployment): any other Helix deployment of the same shape keeps
# the general target, which also serves an aggregated server and one that cannot allocate multicast workspaces
# (Helix with block reuse has no target at all: ``_NEAR_MISSES["helix8-block-reuse"]`` covers it.)
_HELIX8_FALLBACKS = {
    "aggregated": (dict(kv=dict(enable_block_reuse=False)), False),
    "no-multicast": (
        dict(kv=dict(enable_block_reuse=False), cache_transceiver_config=_DISAGG),
        True,
    ),
    "nccl-collectives": (
        dict(
            kv=dict(enable_block_reuse=False),
            cache_transceiver_config=_DISAGG,
            allreduce_strategy="NCCL",
        ),
        False,
    ),
}


@pytest.mark.parametrize("case", list(_HELIX8_FALLBACKS.values()), ids=list(_HELIX8_FALLBACKS))
def test_k31_helix8_keeps_the_general_target_where_it_is_not_validated(monkeypatch, case):
    args_kwargs, mnnvl_missing = case
    config = _helix8_deployment(monkeypatch, mnnvl_missing=mnnvl_missing)
    for mode in ("auto", "require"):
        args = _llm_args(mode, indexer_k_dtype="fp8", **args_kwargs)
        assert _qualified(modeling_v2_resolve(config, args)) == _TARGET


def test_mnnvl_missing_is_false_without_a_cuda_device(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert routing._mnnvl_missing() is False


@pytest.mark.parametrize("supported", [True, False])
def _probe(monkeypatch, *, nvls=True, nvlink=True, fabric=True):
    """Stand in for the multicast probes on a GPU host."""
    import torch

    from tensorrt_llm import bindings
    from tensorrt_llm._torch.distributed import peer_buffers
    from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(bindings, "ipc_nvls_supported", lambda: nvls)
    monkeypatch.setattr(MnnvlMemory, "supports_mnnvl", staticmethod(lambda: nvlink))
    monkeypatch.setattr(peer_buffers, "device_supports_fabric", lambda ordinal: fabric)


@pytest.mark.parametrize("supported", [True, False])
def test_mnnvl_missing_follows_the_fabric_check(monkeypatch, supported):
    _probe(monkeypatch, nvlink=supported)
    assert routing._mnnvl_missing() is (not supported)


def test_mnnvl_missing_without_multicast_support_on_the_devices(monkeypatch):
    """``McastDeviceMemory`` asserts multicast support on every device, which NVLink being up does not imply."""
    _probe(monkeypatch, nvls=False, nvlink=True)
    assert routing._mnnvl_missing() is True


def test_mnnvl_missing_asks_for_fabric_handles_only_across_nodes(monkeypatch):
    """``McastDeviceMemory`` asserts fabric handle support only for a group that spans nodes."""
    _probe(monkeypatch, fabric=False)
    one_node = Mapping(world_size=8, gpus_per_node=8, tp_size=8)
    two_nodes = Mapping(world_size=8, gpus_per_node=4, tp_size=8)
    assert routing._mnnvl_missing(one_node) is False
    assert routing._mnnvl_missing(two_nodes) is True


def test_mnnvl_missing_when_the_probe_raises_on_a_gpu_host(monkeypatch):
    """A GPU is visible but the fabric probe raises (an NVML error): routing cannot confirm multicast, so it keeps
    the general target, which loads on any host."""
    from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory

    def _probe_fails():
        raise RuntimeError("NVML: the fabric query failed")

    _probe(monkeypatch)
    monkeypatch.setattr(MnnvlMemory, "supports_mnnvl", staticmethod(_probe_fails))
    assert routing._mnnvl_missing() is True


def test_k31_helix8_keeps_the_general_target_on_a_context_server(monkeypatch):
    """The perf target turns the multimodal encoder off, so a Helix context server, which serves image prompts,
    keeps the general target; the same deployment as a generation server takes the perf target."""
    config = _helix8_deployment(monkeypatch)
    args = _llm_args(
        "require",
        indexer_k_dtype="fp8",
        kv=dict(enable_block_reuse=False),
        cache_transceiver_config=_DISAGG,
    )
    monkeypatch.setattr(routing, "server_role", lambda: "context")
    assert _qualified(modeling_v2_resolve(config, args)) == _TARGET
    monkeypatch.setattr(routing, "server_role", lambda: "generation")
    assert _qualified(modeling_v2_resolve(config, args)) == _HELIX8_TARGET


def test_k31_helix8_dspark_keeps_the_family_drafter(monkeypatch):
    """The Helix perf target builds the family's DSpark drafter, as the general target does: a disaggregated
    generation server routes there too, and the model loader builds no separate draft KV cache for it (the
    drafter's context lives in the unified draft cache; the target keeps the family's hooks)."""
    from tensorrt_llm._torch.pyexecutor.model_loader import disable_unused_separate_draft_kv_cache

    spec_config = _dspark()
    changes = dict(
        _HELIX8_NO_REUSE,
        config_kwargs=dict(mapping=_HELIX8_MOE_TP4, spec_config=spec_config),
        cache_transceiver_config=_DISAGG,
        patch=dict(_mnnvl_missing=lambda *_: False),
    )
    config, args = _deployment(monkeypatch, changes)
    target = modeling_v2_resolve(config, _llm_args("require", **args))
    assert _qualified(target) == _HELIX8_TARGET
    disable_unused_separate_draft_kv_cache(replace(config, modeling_v2_target=target))
    assert not spec_config._allow_separate_draft_kv_cache


# --- the ModelOpt NVFP4 export on sm_107: the specialized targets ---

_SPECIALIZED = {
    "dep16": ("kimi_k31_pro_nvfp4__sm_107__dep16", "ModelingV2KimiK31ProNvfp4Sm107Dep16"),
    "helix8": ("kimi_k31_pro_nvfp4__sm_107__helix8", "ModelingV2KimiK31ProNvfp4Sm107Helix8"),
    "tep8": ("kimi_k31_pro_nvfp4__sm_107__tep8", "ModelingV2KimiK31ProNvfp4Sm107Tep8"),
}
_DEFAULT = ("kimi_k31_pro_nvfp4__sm_10x__default", "ModelingV2KimiK31ProNvfp4Sm10xDefault")
_SM103_NVFP4_TEP = (
    "kimi_k31_pro_nvfp4__sm_103__tep",
    "ModelingV2KimiK31ProNvfp4Sm103Tep",
)
_SM103_NVFP4_DEP = (
    "kimi_k31_pro_nvfp4__sm_103__dep",
    "ModelingV2KimiK31ProNvfp4Sm103Dep",
)
# The real role reader; the ``rubin`` fixtures stand a fixed role in for it.
_SERVER_ROLE = routing.server_role
# The variable the runtime publishes the server role in.
_ROLE_ENV = "TRTLLM_DISAGG_ROLE"

_HELIX8 = dict(
    world_size=8, tp_size=1, cp_size=8, cp_config={"cp_type": "HELIX"}, moe_tp_size=2, moe_ep_size=4
)
# Helix CP 8 with the experts EP 8: the NVFP4 default target's helix8 split.
_HELIX8_EP8 = dict(_HELIX8, moe_tp_size=1, moe_ep_size=8)
_RUBIN_LAYOUTS = {"dep16": dict(_DEP16, moe_ep_size=16), "helix8": _HELIX8, "tep8": _TEP8}

# 8 layers, numbered as linear_attn_config numbers them (from 1): MLA (DSA) on 4 and 8, KDA on
# the rest; layer 0's MLP is dense, the others are the latent MoE. The NVFP4 default target reads
# the layer layout and the indexer's rotary width.
_TEXT = dict(
    num_hidden_layers=8,
    hidden_size=7168,
    num_experts=896,
    num_experts_per_token=16,
    num_attention_heads=96,
    q_lora_rank=1536,
    kv_lora_rank=512,
    vocab_size=163840,
    moe_intermediate_size=3072,
    routed_expert_hidden_size=3584,
    latent_moe_use_norm=True,
    activation_situ_beta=4.0,
    activation_situ_linear_beta=25.0,
    attn_res_block_size=12,
    num_shared_experts=2,
    first_k_dense_replace=1,
    linear_attn_config=dict(full_attn_layers=[4, 8], kda_layers=[1, 2, 3, 5, 6, 7]),
    dsa_config=dict(
        dsa_layers=[4, 8],
        index_topk=2048,
        index_num_heads=32,
        index_head_dim=128,
        index_rope_dim=0,
        index_k_norm_type="layernorm",
    ),
)


def _modelopt_config(
    tmp_path, mapping_kwargs, spec_config=None, shared=True, attn_backend="TRTLLM"
) -> ModelConfig:
    """The export's config, its recipes read from hf_quant_config.json as the loader reads them."""
    layers = quantized_layers(shared=shared)
    path = tmp_path / "hf_quant_config.json"
    path.write_text(json.dumps(hf_quant_config(layers)))
    quant_config, layer_quant_config = ModelConfig.load_modelopt_quant_config(
        str(path), str(tmp_path), "TRTLLM"
    )
    pretrained = PretrainedConfig(
        architectures=["KimiK31ForConditionalGeneration"],
        model_type="kimi_k31",
        text_config=PretrainedConfig(**_TEXT),
        quantization_config=inline_quantization_config(layers),
    )
    return ModelConfig(
        pretrained_config=pretrained,
        mapping=Mapping(**mapping_kwargs),
        spec_config=spec_config,
        quant_config=quant_config,
        quant_config_dict=layer_quant_config,
        sparse_attention_config=DeepSeekSparseAttentionConfig(indexer_k_dtype="fp8"),
        attn_backend=attn_backend,
    )


def _export_args(
    mode="require",
    backend="CUTEDSL_FC12",
    kv_dtype="fp8",
    ssm_dtype=None,
    indexer_k_dtype=None,
    disaggregated=True,
    kv_cache=None,
    moe=None,
    **kwargs,
) -> TorchLlmArgs:
    """``indexer_k_dtype`` names the index-key dtype in the arguments' sparse attention config;
    ``ssm_dtype`` the KDA state dtype; ``kv_cache`` adds kv_cache_config fields and ``moe``
    moe_config fields; ``backend`` None leaves moe_config.backend unset."""
    sparse = {} if indexer_k_dtype is None else dict(indexer_k_dtype=indexer_k_dtype)
    moe = dict(moe or {}) if backend is None else dict(moe or {}, backend=backend)
    cache = dict(kv_cache or {})
    if ssm_dtype is not None:
        cache["mamba_ssm_cache_dtype"] = ssm_dtype
    if disaggregated:
        kwargs.setdefault(
            "cache_transceiver_config",
            CacheTransceiverConfig(backend="NIXL", transceiver_runtime="PYTHON"),
        )
    return TorchLlmArgs(
        model=_DUMMY_MODEL,
        modeling_v2=mode,
        kv_cache_config=KvCacheConfig(dtype=kv_dtype, **cache),
        sparse_attention_config=DeepSeekSparseAttentionConfig(**sparse),
        moe_config=MoeConfig(**moe),
        **kwargs,
    )


# What the NVFP4 targets declare for the router index (``@MoeLoadBalancer.supported``, ``moe_impls_honored``), as
# their class bodies spell it and as the ``rubin`` stand-ins declare it; a target not listed declares none of these.
_ADAPTIVE_EPLB = 'MoeLoadBalancer.supported(when=lambda feature: feature.mode == "adaptive")'
_DECLARED_FEATURES = {
    _SPECIALIZED["dep16"][1]: [
        (_ADAPTIVE_EPLB, MoeLoadBalancer.supported(when=lambda feature: feature.mode == "adaptive"))
    ],
}
_DECLARED = {}
_ROUTER_INDEX_ATTRS = ("moe_impls_honored", "draft_moe_impls_honored")


@pytest.mark.parametrize("directory, name", [*_SPECIALIZED.values(), _DEFAULT], ids=lambda v: v)
def test_the_stand_ins_declare_what_the_targets_declare(directory, name):
    """The ``rubin`` stand-ins declare what the target classes declare for the router index, read from
    the class bodies (importing a target needs its GPU kernels)."""
    source = (pathlib.Path(routing.__file__).parent / directory / "modeling.py").read_text()
    (cls,) = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.ClassDef) and node.name == name
    ]
    declared = {
        target.id: ast.unparse(node.value)
        for node in cls.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name) and target.id in _ROUTER_INDEX_ATTRS
    }
    want = {
        attr: ast.unparse(ast.parse(spelled, mode="eval").body)
        for attr, (spelled, _) in _DECLARED.get(name, {}).items()
    }
    assert declared == want
    # The EPLB modes each serves, not how it spells them: the target's decorator, evaluated alone (its
    # module imports GPU kernels), against the stand-in's, on a class of its own each.
    real = [
        eval(
            compile(ast.Expression(decorator), "modeling.py", "eval"),
            {"MoeLoadBalancer": MoeLoadBalancer},
        )
        for decorator in cls.decorator_list
        if ast.unparse(decorator).startswith("MoeLoadBalancer.")
    ]
    stand_in = [decorator for _, decorator in _DECLARED_FEATURES.get(name, [])]
    assert _eplb_modes_served(real) == _eplb_modes_served(stand_in)


def _eplb_modes_served(decorators) -> dict:
    """Per EPLB mode, whether a class with ``decorators`` (``MoeLoadBalancer.supported``) serves it,
    and how it reports a mode it does not (a warning or a refusal)."""
    from tensorrt_llm._torch.moe.fused_moe.moe_load_balancer import MOE_LOAD_BALANCER_MODES

    probe = type("Probe", (), {})
    for decorator in decorators:
        decorator(probe)
    return {
        mode: MoeLoadBalancer._assess(probe, MoeLoadBalancer(mode, 16))
        for mode in sorted(MOE_LOAD_BALANCER_MODES)
    }


def _as_loaded(config: ModelConfig, llm_args: TorchLlmArgs) -> ModelConfig:
    """``config`` with the MoE tactic, the backend it pins and the load balancer of ``llm_args``, as the
    model loader passes them to the config the router index reads."""
    moe = llm_args.moe_config
    changes = dict(moe_load_balancer=moe.load_balancer)
    if moe.tactic is not None:
        changes.update(
            moe_tactic=moe.tactic,
            moe_backend=ModelConfig.pinned_moe_backend(
                moe.tactic,
                config.quant_config,
                config.quant_config_dict,
                architecture=config.pretrained_config.architectures[0],
            ),
        )
    return config.copy_with(**changes)


@pytest.fixture
def rubin(monkeypatch):
    """Route as on Rubin, with stand-ins for the NVFP4 targets (importing one needs its GPU
    kernels), on a generation server."""
    on_gpu(monkeypatch, (10, 7))
    for directory, name in (*_SPECIALIZED.values(), _DEFAULT, _SM103_NVFP4_TEP, _SM103_NVFP4_DEP):
        module = types.ModuleType(f"{_FAMILY}.{directory}.modeling")
        declared = {attr: value for attr, (_, value) in _DECLARED.get(name, {}).items()}
        stand_in = type(name, (), declared)
        for _, decorator in _DECLARED_FEATURES.get(name, []):
            decorator(stand_in)
        if (directory, name) == _SM103_NVFP4_DEP:
            stand_in = MoeLoadBalancer.supported(when=lambda f: f.mode in ("static", "online"))(
                stand_in
            )
        setattr(module, name, stand_in)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(routing, "server_role", lambda: "generation")


def _as_role(monkeypatch, role):
    monkeypatch.setattr(routing, "server_role", lambda: role)


def _resolves(config, **args) -> str:
    """The target class name both modes resolve to (they must agree), on ``config`` as the loader
    passes it with the arguments' MoE settings (the EPLB mode check reads its load balancer)."""
    names = set()
    for mode in ("auto", "require"):
        llm_args = _export_args(mode, **args)
        names.add(modeling_v2_resolve(_as_loaded(config, llm_args), llm_args).__name__)
    assert len(names) == 1, names
    return names.pop()


def _refused(config, named, **args) -> str:
    """Both modes report the setting that ruled out the deployment, on the loader's ``config``."""
    for mode in ("auto", "require"):
        llm_args = _export_args(mode, **args)
        with pytest.raises(ValueError, match=re.escape(named)) as refusal:
            modeling_v2_resolve(_as_loaded(config, llm_args), llm_args)
    return str(refusal.value)


# Each specialized server: (layout, role, the MoE backend it runs). An aggregated server takes
# the generation role.
_SERVERS = {
    "dep16-context": ("dep16", "context", "CUTEDSL"),
    "dep16-generation": ("dep16", "generation", "MEGAMOE_CUTEDSL"),
    "helix8-generation": ("helix8", "generation", "CUTEDSL_FC12"),
    "tep8-context": ("tep8", "context", "CUTEDSL"),
    "tep8-generation": ("tep8", "generation", "CUTEDSL_FC12"),
}


def _export_deployment(monkeypatch, tmp_path, server, changes=None) -> tuple:
    """(model config, MoE backend) of ``server`` in its role, drafting 7 tokens with DFlash2, with
    ``changes``: ``role``, ``draft_len``, ``spec`` ("dspark" or None), ``spec_fields``,
    ``spec_changes`` and ``drafter`` (``_dflash2``'s ``fields``, ``changes`` and ``drafter``),
    ``mapping``, ``dsa_layers`` (of the text config), and ``_modelopt_config`` arguments."""
    layout, role, backend = _SERVERS[server]
    changes = dict(changes or {})
    _as_role(monkeypatch, changes.pop("role", role))
    draft_len = changes.pop("draft_len", 7)
    spec = changes.pop("spec", "dflash2")
    spec_config = None
    if spec == "dflash2":
        spec_config = _dflash2(
            draft_len,
            fields=changes.pop("spec_fields", None),
            changes=changes.pop("spec_changes", None),
            drafter=changes.pop("drafter", None),
        )
    elif spec == "dspark":
        spec_config = DSparkDecodingConfig(max_draft_len=draft_len, speculative_model=_DUMMY_MODEL)
    dsa_layers = changes.pop("dsa_layers", None)
    mapping = changes.pop("mapping", _RUBIN_LAYOUTS[layout])
    config = _modelopt_config(tmp_path, mapping, spec_config, **changes)
    if dsa_layers is not None:
        text = config.pretrained_config.text_config
        text.dsa_config = dict(text.dsa_config, dsa_layers=dsa_layers)
    return config, backend


@pytest.mark.parametrize("server", list(_SERVERS))
def test_every_server_takes_the_recipe(rubin, monkeypatch, tmp_path, server):
    """The export with an FP8 KV cache, FP8 index keys, an FP32 KDA state and DFlash2 at 7 drafts
    lands on the server's specialized target; a context server runs the one of the generation
    server it feeds."""
    config, backend = _export_deployment(monkeypatch, tmp_path, server)
    assert engine_kv_cache_quant_algo(config, _export_args(backend=backend)) is QuantAlgo.FP8
    name = _resolves(config, backend=backend, ssm_dtype="float32")
    assert name == _SPECIALIZED[_SERVERS[server][0]][1]


@pytest.mark.parametrize("draft_len", [2, 8], ids=lambda k: f"k{k}")
def test_every_server_refuses_other_draft_lengths(rubin, monkeypatch, tmp_path, draft_len):
    """The reason names the draft lengths the server takes and, above 7, why a longer draft does
    not fit: the KDA verify kernels and one indexer-logits atom hold at most 7 drafts. Every cell
    holds the same draft lengths, so one server stands for all."""
    server = "tep8-generation"
    config, backend = _export_deployment(monkeypatch, tmp_path, server, dict(draft_len=draft_len))
    layout, role, _ = _SERVERS[server]
    named = f"max_draft_len {draft_len}: a {layout} {role} server runs one of (3, 4, 5, 6, 7)"
    reason = _refused(config, named, backend=backend)
    assert ("KDA verify kernels" in reason and "indexer-logits atom" in reason) == (draft_len > 7)


@pytest.mark.parametrize(
    "setting",
    [
        "use_cute_dsl_topk",
        "index_rope_dim",
        "linear_attn_config",
        "use_cute_dsl_bf16_gemm",
        "TRTLLM_LOW_M_GEMM_BACKEND",
    ],
)
def test_specialized_target_validates_projection_and_index_settings(
    rubin, monkeypatch, tmp_path, setting
):
    config, backend = _export_deployment(monkeypatch, tmp_path, "tep8-generation")
    text = config.pretrained_config.text_config
    args = {}
    if setting == "use_cute_dsl_topk":
        config.sparse_attention_config.use_cute_dsl_topk = True
    elif setting == "index_rope_dim":
        text.dsa_config = dict(text.dsa_config, index_rope_dim=32)
    elif setting == "linear_attn_config":
        text.linear_attn_config = None
    elif setting == "TRTLLM_LOW_M_GEMM_BACKEND":
        monkeypatch.setenv(setting, "cutlass")
    else:
        args[setting] = True
    _refused(config, setting, backend=backend, **args)


def test_an_aggregated_server_takes_the_generation_role(rubin, monkeypatch, tmp_path):
    """Without a cache transceiver a server is aggregated, and runs the generation constants."""
    server = "tep8-generation"
    config, backend = _export_deployment(monkeypatch, tmp_path, server)
    monkeypatch.setattr(routing, "server_role", _SERVER_ROLE)
    monkeypatch.delenv(_ROLE_ENV, raising=False)
    name = _resolves(config, backend=backend, disaggregated=False)
    assert name == _SPECIALIZED[_SERVERS[server][0]][1]


# Refusals: (server, ``_export_deployment`` changes, argument changes, what the reason names).
_SPECIALIZED_REFUSALS = {
    "dspark": ("tep8-generation", dict(spec="dspark"), {}, "DSpark speculative decoding"),
    "flashinfer-attention": (
        "tep8-generation",
        dict(attn_backend="FLASHINFER"),
        {},
        "attention backend FLASHINFER",
    ),
    "bf16-shared-experts": (
        "tep8-generation",
        dict(shared=False),
        {},
        "module(s) the NVFP4 export quantizes are BF16 here",
    ),
    "helix8-context": (
        "helix8-generation",
        dict(role="context"),
        {},
        "helix8 serves generation servers only, not a context server",
    ),
    "tep8-generation-cutedsl": (
        "tep8-generation",
        {},
        dict(backend="CUTEDSL"),
        "a tep8 generation server runs CUTEDSL_FC12",
    ),
    "draft-len-schedule": (
        "tep8-generation",
        dict(spec_changes=dict(draft_len_schedule={4: 7, 8: 3})),
        {},
        "no draft_len_schedule",
    ),
    "torch-compile": (
        "tep8-generation",
        {},
        dict(torch_compile_config=TorchCompileConfig()),
        "no torch_compile_config",
    ),
    "kv-cache-manager-v1": (
        "tep8-generation",
        {},
        dict(kv_cache=dict(use_kv_cache_manager_v2=False)),
        "keep the index keys and the drafter history in KV-V2",
    ),
    "ucx-transceiver": (
        "tep8-generation",
        {},
        dict(cache_transceiver_config=CacheTransceiverConfig(backend="UCX")),
        "Python NIXL transceiver only",
    ),
    "helix8-aggregated": (
        "helix8-generation",
        {},
        dict(disaggregated=False),
        "helix8 serves a disaggregated generation server",
    ),
    "tep8-load-balancer": (
        "tep8-generation",
        {},
        dict(moe=dict(load_balancer=_STATIC_PLACEMENT)),
        "tep8 has a static expert partition: no MoE load balancer",
    ),
    "dep16-online-load-balancer": (
        "dep16-generation",
        {},
        dict(
            moe=dict(load_balancer=MoeLoadBalancerConfig(num_slots=896, layer_updates_per_iter=1))
        ),
        "layer_updates_per_iter=1",
    ),
    "dep16-redundant-slots": (
        "dep16-generation",
        {},
        dict(moe=dict(load_balancer=MoeLoadBalancerConfig(num_slots=1024))),
        "num_slots=1024",
    ),
    "dep16-placement-without-a-layer": (
        "dep16-context",
        {},
        dict(
            moe=dict(
                load_balancer=MoeLoadBalancerConfig(
                    num_slots=896,
                    initial_global_assignments={layer: list(range(896)) for layer in range(2, 8)},
                )
            )
        ),
        "no entry for routed-MoE layer 1",
    ),
    "dep16-warmup-placement": (
        "dep16-generation",
        {},
        dict(
            moe=dict(
                load_balancer=MoeLoadBalancerConfig(
                    num_slots=896,
                    initial_global_assignments=_IDENTITY_PLACEMENT.initial_global_assignments,
                    warmup_placement=MoeWarmupPlacementConfig(start_step=0, interval_steps=1),
                )
            )
        ),
        "warmup_placement",
    ),
}


@pytest.mark.parametrize(
    "case", list(_SPECIALIZED_REFUSALS.values()), ids=list(_SPECIALIZED_REFUSALS)
)
def test_specialized_refusals(rubin, monkeypatch, tmp_path, case):
    server, changes, args_changes, named = case
    config, backend = _export_deployment(monkeypatch, tmp_path, server, changes)
    _refused(config, named, **{"backend": backend, **args_changes})


@pytest.mark.parametrize(
    "placement", [_STATIC_PLACEMENT, _IDENTITY_PLACEMENT], ids=["static", "identity"]
)
@pytest.mark.parametrize("server", ["dep16-context", "dep16-generation"])
def test_dep16_takes_a_static_expert_placement(rubin, monkeypatch, tmp_path, server, placement):
    """A dep16 server of either role takes a static expert placement of every routed-MoE layer."""
    config, backend = _export_deployment(monkeypatch, tmp_path, server)
    name = _resolves(config, backend=backend, moe=dict(load_balancer=placement))
    assert name == _SPECIALIZED["dep16"][1]


# Settings a user sets that the NVFP4 targets refuse at load, refused by routing instead, and a
# config whose layer layout the export's module list cannot be read off: (GPU, server,
# ``_export_deployment`` changes, argument changes, environment, text config changes, what the
# reason names). On sm_107 the specialized targets' reason comes first.
_NVFP4_LOAD_TIME_REFUSALS = {
    "sm107-py-mamba": (
        SM107,
        "tep8-generation",
        {},
        {},
        dict(TRTLLM_USE_PY_MAMBA="1"),
        {},
        "TRTLLM_USE_PY_MAMBA=1",
    ),
    "sm107-context-server-without-transceiver": (
        SM107,
        "tep8-context",
        {},
        dict(disaggregated=False),
        {},
        {},
        "without cache_transceiver_config",
    ),
    "sm107-swa-scratch-reuse": (
        SM107,
        "tep8-generation",
        {},
        dict(kv_cache=dict(enable_swa_scratch_reuse=True)),
        {},
        {},
        "kv_cache_config.enable_swa_scratch_reuse",
    ),
    "sm103-drafter-attention-backend": (
        SM103,
        "tep8-aggregated",
        dict(spec_changes=dict(attention_backend="FA4")),
        {},
        {},
        {},
        "speculative_config.attention_backend 'FA4'",
    ),
    "sm103-rejection-sampling-standard-named": (
        SM103,
        "tep8-aggregated",
        dict(spec_changes=dict(use_rejection_sampling=True, rejection_sample_method="standard")),
        {},
        {},
        {},
        "rejection_sample_method 'standard'",
    ),
    "sm103-kda-heads-over-tep8": (
        SM103,
        "tep8-aggregated",
        {},
        {},
        {},
        dict(linear_attn_config=dict(_TEXT["linear_attn_config"], num_heads=36)),
        "36 KDA heads",
    ),
    "sm103-drafter-heads-over-helix8": (
        SM103,
        "helix8-generation",
        dict(mapping=_HELIX8_EP8, drafter=dict(num_attention_heads=36)),
        {},
        {},
        {},
        "its 36 attention heads over the 8 Helix ranks",
    ),
    "sm103-context-server-without-transceiver": (
        SM103,
        "tep8-context",
        {},
        dict(disaggregated=False, disable_mm_encoder=True),
        {},
        {},
        "without cache_transceiver_config",
    ),
    "sm103-no-linear-attn-config": (
        SM103,
        "tep8-aggregated",
        {},
        {},
        {},
        dict(linear_attn_config=None),
        "the text config has no linear_attn_config",
    ),
}


@pytest.mark.parametrize(
    "case", list(_NVFP4_LOAD_TIME_REFUSALS.values()), ids=list(_NVFP4_LOAD_TIME_REFUSALS)
)
def test_routing_refuses_what_the_nvfp4_targets_refuse_at_load(rubin, monkeypatch, tmp_path, case):
    capability, server, changes, args_changes, env, text_changes, named = case
    on_gpu(monkeypatch, capability)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    layout, kind = server.split("-")
    role = "generation" if kind == "aggregated" else kind
    config, backend = _export_deployment(monkeypatch, tmp_path, f"{layout}-{role}", changes)
    for name, value in text_changes.items():
        setattr(config.pretrained_config.text_config, name, value)
    # The NVFP4 default target runs CUTEDSL; a specialized server its own backend.
    backend = "CUTEDSL" if capability == SM103 else backend
    args = {"backend": backend, "disaggregated": kind != "aggregated", **args_changes}
    _refused(config, named, **args)


# --- the ModelOpt NVFP4 export: the NVFP4 default target ---

_ON_DEFAULT = "not validated on the NVFP4 default target"
# The layouts the NVFP4 default target runs, as a refusal of another one lists them.
_DEFAULT_TARGET_LAYOUTS = (
    "which runs tep8 (TP 8, MoE EP 8), dep16 (attention DP 16, MoE EP 16) and helix8 (Helix CP 8 "
    "over TP 1, MoE EP 8)"
)
# Cases of the settings the NVFP4 default target reads: (GPU, server, ``_export_deployment``
# changes, argument changes, expected). ``server`` is "<layout>-<kind>"; an aggregated server is the
# generation server's deployment without a cache transceiver. The arguments name the CUTEDSL MoE
# backend and the drafter drafts 4 tokens unless the changes say otherwise. ``expected`` is the
# layout of the target the deployment lands on ("default" or a specialized layout), else the texts
# its refusal holds. On sm_103 a refusal past the GPU check is the default target's; on sm_107 the
# specialized targets' reason comes first.
_NVFP4_DEFAULT_CASES = {
    # sm_103: validated cells.
    "sm103-tep8-aggregated": (SM103, "tep8-aggregated", {}, {}, "default"),
    "sm103-tep8-context-without-the-tower": (
        SM103,
        "tep8-context",
        {},
        dict(disable_mm_encoder=True),
        "default",
    ),
    "sm103-dep16-generation": (SM103, "dep16-generation", {}, {}, "default"),
    "sm103-helix8-generation": (
        SM103,
        "helix8-generation",
        dict(mapping=_HELIX8_EP8),
        {},
        "default",
    ),
    # sm_103: the refusals, each of one setting outside the validated cells.
    "sm100": ((10, 0), "tep8-aggregated", {}, {}, ("sm_100 is not validated yet",)),
    "sm103-tep8-context-with-the-tower": (
        SM103,
        "tep8-context",
        {},
        {},
        (
            "the NVFP4 default target: a context server with the vision tower: image requests "
            f"through disaggregated serving are {_ON_DEFAULT}",
        ),
    ),
    "sm103-helix8-moe-tp2": (
        SM103,
        "helix8-generation",
        {},
        {},
        (
            "the NVFP4 default target: layout world_size=8 tp=1 pp=1 cp=8 helix=True "
            f"attention_dp=False moe_tp=2 moe_ep=4: {_ON_DEFAULT}, {_DEFAULT_TARGET_LAYOUTS}",
        ),
    ),
    "sm103-moe-trtllm": (
        SM103,
        "tep8-aggregated",
        {},
        dict(backend="TRTLLM"),
        "sm103_tep",
    ),
    "sm103-nvfp4-kv-cache": (
        SM103,
        "tep8-aggregated",
        {},
        dict(kv_dtype="nvfp4"),
        (
            "the NVFP4 default target: kv_cache_config.dtype 'nvfp4' (KV cache NVFP4): "
            f"{_ON_DEFAULT}",
        ),
    ),
    "sm103-k8": (
        SM103,
        "tep8-aggregated",
        dict(draft_len=8),
        {},
        (
            "the NVFP4 default target: max_draft_len 8: the NVFP4 default target runs one of "
            "(1, 2, 3, 4, 5, 6, 7); a draft of k fills 2k + 1 rows of the KDA verify kernels",
        ),
    ),
    # sm_107: the aggregated servers the specialized targets refuse for their MoE backend.
    "sm107-tep8-aggregated": (SM107, "tep8-aggregated", {}, {}, "default"),
    # The specialized dep16 target keeps the aggregated server of its own backend.
    "sm107-dep16-aggregated-megamoe-cutedsl": (
        SM107,
        "dep16-aggregated",
        {},
        dict(backend="MEGAMOE_CUTEDSL"),
        "dep16",
    ),
    # sm_107: no disaggregated server on the default target.
    "sm107-tep8-generation": (
        SM107,
        "tep8-generation",
        {},
        {},
        (
            "moe_config.backend CUTEDSL: a tep8 generation server runs CUTEDSL_FC12; the NVFP4 "
            f"default target: a tep8 generation server on sm_107: {_ON_DEFAULT} there",
        ),
    ),
}


@pytest.mark.parametrize(
    "case", list(_NVFP4_DEFAULT_CASES.values()), ids=list(_NVFP4_DEFAULT_CASES)
)
def test_the_nvfp4_default_target_takes_its_validated_cells_only(
    rubin, monkeypatch, tmp_path, case
):
    """The export lands on the NVFP4 default target on each validated cell the specialized targets
    do not take, and a deployment one setting away from one is refused naming that setting."""
    capability, server, changes, args_changes, expected = case
    on_gpu(monkeypatch, capability)
    layout, kind = server.split("-")
    config, _ = _export_deployment(
        monkeypatch,
        tmp_path,
        f"{layout}-{'generation' if kind == 'aggregated' else kind}",
        {"draft_len": 4, **changes},
    )
    args = {"backend": "CUTEDSL", "disaggregated": kind != "aggregated", **args_changes}
    if isinstance(expected, str):
        config = _as_loaded(config, _export_args(**args))
        targets = {
            "default": _DEFAULT,
            "sm103_tep": _SM103_NVFP4_TEP,
            "sm103_dep": _SM103_NVFP4_DEP,
            **_SPECIALIZED,
        }
        assert _resolves(config, **args) == targets[expected][1]
        return
    reason = _refused(config, expected[0], **args)
    for named in expected[1:]:
        assert named in reason, (named, reason)


_SM103_MODELOPT_CASES = {
    "tep8-ep8-default-backend": (
        dict(world_size=8, tp_size=8, moe_tp_size=1, moe_ep_size=8),
        "dflash2",
        None,
        "fp8",
        "fp8",
        _SM103_NVFP4_TEP[1],
    ),
    "tep8-ep1-dspark-fp4idx": (
        dict(world_size=8, tp_size=8, moe_tp_size=8, moe_ep_size=1),
        "dspark",
        "TRTLLM",
        "fp4",
        "fp8",
        _SM103_NVFP4_TEP[1],
    ),
    "tep16-ep1-dspark": (
        dict(world_size=16, tp_size=16, moe_tp_size=16, moe_ep_size=1),
        "dspark",
        "TRTLLM",
        "fp4",
        "fp8",
        _SM103_NVFP4_TEP[1],
    ),
    "tep16-ep4-nospec": (
        dict(world_size=16, tp_size=16, moe_tp_size=4, moe_ep_size=4),
        None,
        None,
        "fp8",
        "fp8",
        _SM103_NVFP4_TEP[1],
    ),
    "tep32-ep8-dflash2": (
        dict(world_size=32, tp_size=32, moe_tp_size=4, moe_ep_size=8),
        "dflash2",
        "TRTLLM",
        "fp8",
        "fp8",
        _SM103_NVFP4_TEP[1],
    ),
    "tep32-ep4-dspark-fp4idx": (
        dict(world_size=32, tp_size=32, moe_tp_size=8, moe_ep_size=4),
        "dspark",
        None,
        "fp4",
        "fp8",
        _SM103_NVFP4_TEP[1],
    ),
    "dep8-megamoe-dflash2": (
        dict(world_size=8, tp_size=8, enable_attention_dp=True),
        "dflash2",
        "MEGAMOE_CUTEDSL",
        "fp8",
        "fp8",
        _SM103_NVFP4_DEP[1],
    ),
    "dep8-default-dspark-fp4idx": (
        dict(world_size=8, tp_size=8, enable_attention_dp=True),
        "dspark",
        None,
        "fp4",
        "fp8",
        _SM103_NVFP4_DEP[1],
    ),
    "dep16-default-backend": (
        dict(world_size=16, tp_size=16, enable_attention_dp=True),
        "dflash2",
        None,
        "fp8",
        "fp8",
        _SM103_NVFP4_DEP[1],
    ),
    "dep32-megamoe-dspark": (
        dict(world_size=32, tp_size=32, enable_attention_dp=True),
        "dspark",
        "MEGAMOE_CUTEDSL",
        "fp4",
        "fp8",
        _SM103_NVFP4_DEP[1],
    ),
    "tep8-pass1-unset-kv": (
        dict(world_size=8, tp_size=8, moe_tp_size=1, moe_ep_size=8),
        None,
        None,
        "fp8",
        None,
        _SM103_NVFP4_TEP[1],
    ),
    "dep16-pass1-unset-kv": (
        dict(world_size=16, tp_size=16, enable_attention_dp=True),
        None,
        None,
        "fp8",
        None,
        _SM103_NVFP4_DEP[1],
    ),
}


@pytest.mark.parametrize(
    "case", list(_SM103_MODELOPT_CASES.values()), ids=list(_SM103_MODELOPT_CASES)
)
def test_modelopt_nvfp4_routes_natively_to_sm103_tep_and_dep(rubin, monkeypatch, tmp_path, case):
    """Stock ModelOpt NVFP4 on sm_103 routes directly to the SM103 TEP / DEP perf targets across
    TP8/16/32, DEP8/16/32, DSpark/DFlash2/no-spec, and FP8/FP4 index keys."""
    mapping_kwargs, spec_kind, backend, idx_dtype, kv_dtype, expected = case
    on_gpu(monkeypatch, SM103)
    spec_config = None
    if spec_kind == "dflash2":
        spec_config = _dflash2(5)
    elif spec_kind == "dspark":
        spec_config = DSparkDecodingConfig(max_draft_len=5, speculative_model=_DUMMY_MODEL)
    config = _modelopt_config(tmp_path, mapping_kwargs, spec_config=spec_config)
    kv_cfg = KvCacheConfig() if kv_dtype is None else KvCacheConfig(dtype=kv_dtype)
    moe_cfg = MoeConfig() if backend is None else MoeConfig(backend=backend)
    args = TorchLlmArgs(
        model=_DUMMY_MODEL,
        modeling_v2="require",
        kv_cache_config=kv_cfg,
        sparse_attention_config=DeepSeekSparseAttentionConfig(indexer_k_dtype=idx_dtype),
        moe_config=moe_cfg,
    )
    assert modeling_v2_resolve(config, args).__name__ == expected


def test_modelopt_nvfp4_sm103_context_server_refuses_the_context_rows_switch(
    rubin, monkeypatch, tmp_path
):
    """No NVFP4 target builds the family's DSpark drafter, so an NVFP4 context server refuses the switch."""
    on_gpu(monkeypatch, SM103)
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    monkeypatch.setenv(_ROWS_ENV, "1")
    spec_config = DSparkDecodingConfig(max_draft_len=5, speculative_model=_DUMMY_MODEL)
    config = _modelopt_config(
        tmp_path,
        dict(world_size=8, tp_size=8, moe_tp_size=8, moe_ep_size=1),
        spec_config=spec_config,
    )
    args = TorchLlmArgs(
        model=_DUMMY_MODEL,
        modeling_v2="require",
        kv_cache_config=KvCacheConfig(dtype="fp8"),
        sparse_attention_config=DeepSeekSparseAttentionConfig(indexer_k_dtype="fp4"),
        moe_config=MoeConfig(backend="TRTLLM"),
    )
    with pytest.raises(
        ValueError, match=re.escape(f"{_ROWS_ENV}=1 on a context server of an NVFP4")
    ):
        modeling_v2_resolve(config, args)


@pytest.mark.parametrize(
    "pp, ep, slots, changes, refusal",
    [
        (4, 4, None, {}, None),
        (4, 5, None, {}, None),
        (4, 6, None, {}, None),
        (4, 7, None, {}, None),
        (4, 9, None, {}, None),
        (4, 10, None, {}, None),
        (4, 11, None, {}, None),
        (4, 12, None, {}, None),
        (1, 9, None, {}, "attention DP over 9 ranks"),
        (1, 5, None, {}, "attention DP over 5 ranks"),
        (4, 5, 900, {}, "attention DP over 5 ranks"),
        (2, 10, None, {}, "attention DP over 10 ranks"),
        (4, 10, 900, {}, "attention DP over 10 ranks"),
        (4, 8, None, {}, None),
        (1, 24, None, {}, None),
        (1, 20, None, {}, None),
        (1, 28, None, {}, None),
        (4, 8, 904, {}, "Zero-EPLB"),
        (1, 24, 912, {}, "Zero-EPLB"),
        (1, 20, 900, {"layer_updates_per_iter": 0}, "Zero-EPLB"),
        (4, 8, 896, {"layer_updates_per_iter": 0}, "Zero-EPLB"),
        (4, 9, 900, {}, "attention DP over 9 ranks"),
    ],
)
def test_sm103_nvfp4_pp_dep_eplb(rubin, monkeypatch, tmp_path, pp, ep, slots, changes, refusal):
    on_gpu(monkeypatch, SM103)
    _as_role(monkeypatch, "context" if pp > 1 else "generation")
    mapping = dict(_dep(ep), world_size=pp * ep, pp_size=pp, moe_ep_size=ep, gpus_per_node=4)
    config = _modelopt_config(tmp_path, mapping)
    lb = None
    if slots is not None:
        lb = dict(num_slots=slots, **changes)
        if lb.get("mode", "standard") == "standard":
            lb.setdefault("layer_updates_per_iter", 1)
    args = _llm_args(
        mode="require",
        indexer_k_dtype="fp8",
        kv=dict(mamba_ssm_cache_dtype="float32"),
        cuda_graph_config=None,
        pipeline_parallel_size=pp,
        tensor_parallel_size=ep,
        moe_expert_parallel_size=ep,
        enable_attention_dp=True,
        moe_config=MoeConfig(backend="MEGAMOE_CUTEDSL", load_balancer=lb),
    )
    if pp > 1:
        assert args.use_cute_dsl_bf16_gemm
    if refusal is None:
        assert modeling_v2_resolve(config, args).__name__ == _SM103_NVFP4_DEP[1]
    else:
        with pytest.raises(ValueError, match=refusal):
            modeling_v2_resolve(config, args)


@pytest.mark.parametrize(("ep", "slots"), [(20, 900), (24, 912), (28, 896)])
def test_modelopt_nvfp4_dep_slot_partition(rubin, monkeypatch, tmp_path, ep, slots):
    on_gpu(monkeypatch, SM103)
    cfg = _modelopt_config(tmp_path, dict(_dep(ep), moe_tp_size=1, moe_ep_size=ep))
    lb = MoeLoadBalancerConfig(num_slots=slots, layer_updates_per_iter=1)

    def resolve(placement, index_dtype="fp8"):
        cfg.moe_load_balancer = placement
        args = _export_args(
            backend="MEGAMOE_CUTEDSL",
            indexer_k_dtype=index_dtype,
            moe=dict(load_balancer=placement),
        )
        return modeling_v2_resolve(cfg, args).__name__

    assert resolve(None) == _SM103_NVFP4_DEP[1]
    # Explicit TRTLLM backend is refused on SM103 NVFP4 DEP (always constructs MegaMoE).
    with pytest.raises(ValueError, match="does not implement explicit moe_config.backend='TRTLLM'"):
        modeling_v2_resolve(
            cfg,
            _export_args(backend="TRTLLM", indexer_k_dtype="fp8"),
        )
    # Omitted/default backend and explicit MEGAMOE_CUTEDSL both select SM103 NVFP4 DEP.
    assert (
        modeling_v2_resolve(
            cfg,
            TorchLlmArgs(
                model=_DUMMY_MODEL,
                modeling_v2="require",
                kv_cache_config=KvCacheConfig(dtype="fp8", mamba_ssm_cache_dtype="float32"),
                sparse_attention_config=DeepSeekSparseAttentionConfig(indexer_k_dtype="fp8"),
            ),
        ).__name__
        == _SM103_NVFP4_DEP[1]
    )
    for invalid in (
        lb,
        MoePerLayerDynamicLoadBalancerConfig(num_slots=slots + ep),
        lb.model_copy(update={"layer_updates_per_iter": 0}),
        lb.model_copy(update={"initial_global_assignments": {1: list(range(896))}}),
    ):
        with pytest.raises(ValueError, match="Zero-EPLB"):
            resolve(invalid)
    with pytest.raises(ValueError, match="indexer_k_dtype='fp8'"):
        resolve(None, "fp4")
    if ep == 28:
        text = cfg.pretrained_config.text_config
        monkeypatch.setitem(text.linear_attn_config, "short_conv_kernel_size", 3)
        with pytest.raises(ValueError, match="short_conv_kernel_size=4"):
            resolve(None)


def test_modelopt_nvfp4_sm103_refuses_explicit_bf16_kv_cache(rubin, monkeypatch, tmp_path):
    on_gpu(monkeypatch, SM103)
    config = _modelopt_config(tmp_path, _TEP8, spec_config=None)
    args = TorchLlmArgs(
        model=_DUMMY_MODEL,
        modeling_v2="require",
        kv_cache_config=KvCacheConfig(dtype="auto"),
        sparse_attention_config=DeepSeekSparseAttentionConfig(indexer_k_dtype="fp8"),
    )
    with pytest.raises(ValueError, match="FP8 KV cache"):
        modeling_v2_resolve(config, args)


# --- the server role ---


@pytest.mark.parametrize(
    "environ, role",
    [
        ("context", "context"),
        ("CONTEXT", "context"),
        ("ctx0", "context"),
        ("gen0", "generation"),
        (None, "generation"),
    ],
    ids=["context", "CONTEXT", "ctx0", "gen0", "aggregated"],
)
def test_server_role_is_the_role_the_runtime_published(monkeypatch, environ, role):
    """``trtllm-serve --server_role`` publishes the role to every rank; an aggregated server, which
    publishes none, takes the generation role. Every spelling the runtime accepts gives the same role."""
    if environ is None:
        monkeypatch.delenv(_ROLE_ENV, raising=False)
    else:
        monkeypatch.setenv(_ROLE_ENV, environ)
    assert _SERVER_ROLE() == role


@pytest.mark.parametrize("server_type, rows", [("ctx", True), ("gen", False)])
def test_the_mpi_launch_forwards_the_role_to_the_model_ranks(monkeypatch, server_type, rows):
    """``trtllm-serve disaggregated_mpi_worker`` takes the role from the topology entry. The model ranks run under
    the existing MPI communicator with a clean environment: they get the role, and so select the context-rows
    drafter, only through the forwarded environment overrides."""
    from types import SimpleNamespace
    from unittest import mock

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dspark_config import (
        dspark_context_rows_server,
    )
    from tensorrt_llm.commands import serve

    monkeypatch.setenv(serve.DisaggLauncherEnvs.TLLM_DISAGG_INSTANCE_IDX, "0")
    entry = SimpleNamespace(type=server_type, hostname="127.0.0.1", port=8000)
    config = SimpleNamespace(server_configs=[entry], allow_request_chat_template=False)
    llm_args = {"model": "dummy", "env_overrides": {_ROWS_ENV: "1"}}
    # Record the variable's state before the launcher writes it, so that teardown restores it.
    monkeypatch.setenv(_ROLE_ENV, "")
    with (
        mock.patch.object(serve, "parse_disagg_config_file", return_value=config),
        mock.patch.object(serve, "mpi_rank", return_value=0),
        mock.patch.object(serve, "launch_server") as launch,
    ):
        serve._launch_disaggregated_server("disagg.yaml", llm_args)
    forwarded = launch.call_args.kwargs["llm_args"]
    # A model rank: none of the frontend's environment.
    monkeypatch.delenv(_ROLE_ENV, raising=False)
    monkeypatch.delenv(_ROWS_ENV, raising=False)
    rank_args = SimpleNamespace(env_overrides=forwarded["env_overrides"])
    assert dspark_context_rows_server(rank_args) is rows


def test_the_published_role_reaches_routing(rubin, monkeypatch, tmp_path):
    """The server's role picks its row of the table: helix8 serves generation only."""
    monkeypatch.setattr(routing, "server_role", _SERVER_ROLE)
    monkeypatch.delenv(_ROLE_ENV, raising=False)
    config = _modelopt_config(tmp_path, _HELIX8, _dflash2(5))
    monkeypatch.setenv(_ROLE_ENV, "context")
    _refused(config, "not a context server", backend="CUTEDSL_FC12")
    monkeypatch.delenv(_ROLE_ENV)
    assert _resolves(config, backend="CUTEDSL_FC12") == _SPECIALIZED["helix8"][1]


# --- both loads of a server YAML ---
# The engine routes the config loaded before the target's model defaults apply (the arguments as
# written), then the config the model is built from.


#: What decides the target in a server YAML of the recipe, as ``trtllm-serve --config`` reads it,
#: but its speculative_config (``_SERVER_DRAFT_LEN``): validating a DFlash speculative_config
#: against a local checkpoint imports the engine's drafter ops, which a CPU host lacks.
_SERVER_DRAFT_LEN = {"tep8-generation": 7, "helix8-generation": 5, "dep16-context": 5}
_SERVER_YAML = {
    "tep8-generation": """\
        tensor_parallel_size: 8
        moe_expert_parallel_size: 8
        enable_attention_dp: false
        max_batch_size: 1
        modeling_v2: require
        kv_cache_config:
          dtype: fp8
          mamba_ssm_cache_dtype: float32
        moe_config:
          backend: CUTEDSL_FC12
        sparse_attention_config:
          algorithm: dsa
          indexer_k_dtype: fp8
        cache_transceiver_config:
          backend: NIXL
          transceiver_runtime: PYTHON
        """,
    "helix8-generation": """\
        tensor_parallel_size: 1
        context_parallel_size: 8
        moe_tensor_parallel_size: 2
        moe_expert_parallel_size: 4
        cp_config:
          cp_type: HELIX
          tokens_per_block: 64
        enable_attention_dp: false
        max_batch_size: 16
        modeling_v2: require
        cuda_graph_config:
          batch_sizes: [1, 2, 4, 8, 16]
          enable_padding: true
        disable_overlap_scheduler: false
        kv_cache_config:
          dtype: fp8
          mamba_ssm_cache_dtype: float32
          enable_block_reuse: false
          tokens_per_block: 64
        moe_config:
          backend: CUTEDSL_FC12
        sparse_attention_config:
          algorithm: dsa
          indexer_k_dtype: fp8
        cache_transceiver_config:
          backend: NIXL
          transceiver_runtime: PYTHON
        """,
    "dep16-context": """\
        tensor_parallel_size: 16
        moe_expert_parallel_size: 16
        enable_attention_dp: true
        max_batch_size: 32
        modeling_v2: require
        cuda_graph_config: null
        disable_overlap_scheduler: true
        kv_cache_config:
          dtype: fp8
          mamba_ssm_cache_dtype: float32
          enable_block_reuse: true
        moe_config:
          backend: CUTEDSL
        sparse_attention_config:
          algorithm: dsa
          indexer_k_dtype: fp8
        cache_transceiver_config:
          backend: NIXL
          transceiver_runtime: PYTHON
        """,
}


def _loaded_configs(checkpoint, args, spec_config):
    """The two configs the engine routes on: the one ``load_config_and_apply_defaults`` loads,
    without a sparse attention config, and the one the model is built from, with the arguments'."""
    kwargs = dict(
        trust_remote_code=args.trust_remote_code,
        mm_encoder_only=args.mm_encoder_only,
        mapping=args.parallel_config.to_mapping(),
        spec_config=spec_config,
    )
    first = ModelConfig.from_pretrained(checkpoint, **kwargs)
    built = ModelConfig.from_pretrained(
        checkpoint, sparse_attention_config=args.sparse_attention_config, **kwargs
    )
    return first, built


@pytest.mark.parametrize("server", list(_SERVER_YAML))
def test_a_server_yaml_routes_both_loads(rubin, monkeypatch, tmp_path, server):
    layout, role = server.split("-")
    _as_role(monkeypatch, role)
    checkpoint = checkpoint_dir(tmp_path)
    args = TorchLlmArgs(model=checkpoint, **yaml.safe_load(textwrap.dedent(_SERVER_YAML[server])))
    spec_config = _dflash2(_SERVER_DRAFT_LEN[server])
    for config in _loaded_configs(checkpoint, args, spec_config):
        assert config.quant_config.quant_algo == QuantAlgo.MIXED_PRECISION
        assert engine_kv_cache_quant_algo(config, args) is QuantAlgo.FP8
        assert modeling_v2_resolve(config, args).__name__ == _SPECIALIZED[layout][1]


# --- the role reaches the target ---
# The runtime publishes the server role to every rank; routing and the target read the same role.

#: A TEP8 context server, in front of the TEP8 generation server above.
_TEP8_CONTEXT_YAML = """\
    tensor_parallel_size: 8
    moe_expert_parallel_size: 8
    enable_attention_dp: false
    max_batch_size: 32
    max_num_tokens: 16384
    enable_chunked_prefill: true
    modeling_v2: require
    cuda_graph_config: null
    disable_overlap_scheduler: true
    kv_cache_config:
      dtype: fp8
      mamba_ssm_cache_dtype: float32
      enable_block_reuse: true
      tokens_per_block: 64
    moe_config:
      backend: CUTEDSL
    sparse_attention_config:
      algorithm: dsa
      indexer_k_dtype: fp8
    cache_transceiver_config:
      backend: NIXL
      transceiver_runtime: PYTHON
    """

#: Servers as ``trtllm-serve`` starts them: (server YAML, changes to it (None removes a key), draft
#: length, the ``--server_role`` given (None: none), the role the target builds, the target: a
#: specialized target's layout or "default"). The aggregated TEP8 server is the generation server
#: without a cache transceiver, with chunked prefill; on the CUTEDSL MoE backend, which the
#: specialized tep8 target refuses there, it runs the NVFP4 default target.
_ROLE_SERVERS = {
    "tep8-context": (_TEP8_CONTEXT_YAML, {}, 7, "context", "context", "tep8"),
    "helix8-generation": (_SERVER_YAML["helix8-generation"], {}, 5, None, "generation", "helix8"),
    "tep8-aggregated-cutedsl": (
        _SERVER_YAML["tep8-generation"],
        dict(
            cache_transceiver_config=None,
            max_num_tokens=2048,
            enable_chunked_prefill=True,
            moe_config=dict(backend="CUTEDSL"),
        ),
        7,
        None,
        "generation",
        "default",
    ),
}


def _model_loader():
    """The engine's model loader module; skips on a CPU host whose stand-ins cannot import it."""
    try:
        from tensorrt_llm._torch.pyexecutor import model_loader
    except Exception as exc:  # noqa: BLE001 - the engine runtime is not importable on this host
        pytest.skip(f"the model loader does not import here: {type(exc).__name__}: {exc}")
    return model_loader


@pytest.mark.parametrize("server", list(_ROLE_SERVERS))
def test_the_role_reaches_the_target_through_the_loader(rubin, monkeypatch, tmp_path, server):
    """``ModelLoader._load_and_validate_config`` on the export directory, with the role published
    as ``trtllm-serve --server_role`` publishes it: the config it returns carries the target of
    that role, and the role reads back as published.

    The KDA state check, which imports the KDA package (``fla``), is stood in; it gets the config
    the loader returns."""
    model_loader = _model_loader()
    # The resolved DFlash budget reads device memory on this simulated GPU.
    monkeypatch.setattr(
        "torch.cuda.get_device_properties",
        lambda device: types.SimpleNamespace(total_memory=128 << 30),
    )
    state_checked = []
    monkeypatch.setattr(
        model_loader,
        "validate_and_set_mamba_ssm_cache_dtype",
        lambda config, *args: state_checked.append(config),
    )
    text, changes, draft_len, server_role, role, target = _ROLE_SERVERS[server]
    monkeypatch.setattr(routing, "server_role", _SERVER_ROLE)
    monkeypatch.delenv(_ROLE_ENV, raising=False)
    options = yaml.safe_load(textwrap.dedent(text))
    for key, value in changes.items():
        if value is None:
            options.pop(key)
        else:
            options[key] = value
    if server_role is not None:
        # commands/serve.py: the environment and the overrides the workers apply.
        monkeypatch.setenv(_ROLE_ENV, server_role)
        options["env_overrides"] = {_ROLE_ENV: server_role}
    checkpoint = checkpoint_dir(tmp_path)
    args = TorchLlmArgs(model=checkpoint, **options)
    loader = object.__new__(model_loader.ModelLoader)
    loader.llm_args = args
    loader.mapping = args.parallel_config.to_mapping()
    loader.spec_config = _dflash2(draft_len)
    loader.sparse_attention_config = args.sparse_attention_config
    loader.max_num_tokens = args.max_num_tokens
    loader.max_seq_len = args.max_seq_len
    loader.lora_config = None
    config = loader._load_and_validate_config(checkpoint, HfConfigOnly())
    assert len(state_checked) == 1 and state_checked[0] is config
    expected = _DEFAULT[1] if target == "default" else _SPECIALIZED[target][1]
    assert config.modeling_v2_target.__name__ == expected
    assert config.extra_attrs["kv_cache_dtype"] == "fp8"  # the loader's own keys stay
    assert _SERVER_ROLE() == role


# --- the NVFP4 default target on both loads ---


def test_a_default_server_yaml_routes_both_loads(rubin, monkeypatch, tmp_path):
    """The tep8 generation server's YAML on sm_103 with the CUTEDSL MoE backend lands on the NVFP4
    default target on both loads. The first load has no sparse attention config of its own, so
    routing reads the arguments' index keys: FP4 there refuses both loads alike."""
    on_gpu(monkeypatch, SM103)
    server = "tep8-generation"
    checkpoint = checkpoint_dir(tmp_path)
    options = yaml.safe_load(textwrap.dedent(_SERVER_YAML[server]))
    options["moe_config"]["backend"] = "CUTEDSL"
    spec_config = _dflash2(_SERVER_DRAFT_LEN[server])
    args = TorchLlmArgs(model=checkpoint, **options)
    for config in _loaded_configs(checkpoint, args, spec_config):
        assert modeling_v2_resolve(config, args).__name__ == _DEFAULT[1]
    options["sparse_attention_config"]["indexer_k_dtype"] = "fp4"
    args = TorchLlmArgs(model=checkpoint, **options)
    first, built = _loaded_configs(checkpoint, args, spec_config)
    assert getattr(first.sparse_attention_config, "indexer_k_dtype", "fp8") == "fp8"
    assert built.sparse_attention_config.indexer_k_dtype == "fp4"
    refused = f"the NVFP4 default target: indexer_k_dtype 'fp4': {_ON_DEFAULT}"
    for config in (first, built):
        with pytest.raises(ValueError, match=re.escape(refused)):
            modeling_v2_resolve(config, args)


# --- a disaggregated pair of specialized targets builds one cache layout ---
# The context server's target writes the pages the generation server's target reads: the MLA latent
# KV, the DSA index keys, the KDA state and the DFlash2 drafter's history. Each target binds its cache
# manager's arguments per role (``_CACHE_ARGS``, through ``bind_kv_cache_args``), so the two sides of
# a pair the table above admits are built from two tables that must agree on every argument that
# shapes a page. The targets are imported.

#: (context target, generation target): one pair within a layout, one across layouts.
_PAIRS = (("tep8", "tep8"), ("dep16", "helix8"))
#: The one bound argument that shapes no page: the pools are zeroed once at construction.
_NOT_LAYOUT = frozenset({"zero_gpu_pools"})
#: Recipe and model constants of modeling.py that shape a page on either side.
_PAGE_CONSTANTS = (
    "_INDEXER_K_DTYPE",
    "_STATE_DTYPE",
    "_DRAFT_HISTORY_DTYPE",
    "_K31",
    "_K31_KDA",
    "_K31_DSA",
)
#: Engine defaults that shape a page.
_KV_DEFAULTS = ("tokens_per_block", "dtype", "mamba_ssm_cache_dtype")
#: Shell hooks whose answer must not depend on the side, and the configs they are asked about.
_HOOKS = ("requires_kv_cache_manager_v2", "get_preferred_transceiver_runtime")
_HOOK_CONFIGS = (
    None,
    types.SimpleNamespace(),
    types.SimpleNamespace(dsa_config={}),
    types.SimpleNamespace(text_config=types.SimpleNamespace(dsa_config={})),
)
#: The shells' class attributes the executor reads. Their runtime hooks agree too, apart from the attention backend:
#: helix8 declares the Helix one.
_SHELL_ATTRS = ("mamba_metadata_cls",)


def _specialized_modeling(layout: str):
    return importlib.import_module(f"{_FAMILY}.{_SPECIALIZED[layout][0]}.modeling")


def _shell(module) -> type:
    """The target's shell: its one ``DecoderModelForCausalLM`` class."""
    (shell,) = [
        cls
        for cls in vars(module).values()
        if isinstance(cls, type)
        and cls.__module__ == module.__name__
        and issubclass(cls, module.DecoderModelForCausalLM)
    ]
    return shell


@pytest.mark.parametrize("ctx, gen", _PAIRS, ids=[f"{c}-ctx-to-{g}-gen" for c, g in _PAIRS])
def test_context_and_generation_sides_build_the_same_cache(ctx, gen):
    """The two sides of a disaggregated pair agree on everything that shapes a cache page."""
    c, g = _specialized_modeling(ctx), _specialized_modeling(gen)
    assert "context" in c._ROLES, f"{ctx} serves no context role"
    assert "generation" in g._ROLES, f"{gen} serves no generation role"
    manager = importlib.import_module(f"{_FAMILY}.ops.ssm.rubin_kda_dsa_cache_manager")
    params = inspect.signature(manager.bind_kv_cache_args).parameters.values()
    bound = {p.name for p in params if p.kind is inspect.Parameter.KEYWORD_ONLY}
    c_args, g_args = c._CACHE_ARGS["context"], g._CACHE_ARGS["generation"]
    differ = {k: (c_args[k], g_args[k]) for k in bound - _NOT_LAYOUT if c_args[k] != g_args[k]}
    assert not differ, f"cache arguments differ (context, generation): {differ}"
    for name in _PAGE_CONSTANTS:
        assert hasattr(c, name) and hasattr(g, name), f"{name} is not a constant of both targets"
        assert getattr(c, name) == getattr(g, name), (
            f"{name}: {getattr(c, name)} vs {getattr(g, name)}"
        )
    c_shell, g_shell = _shell(c), _shell(g)
    c_kv = c_shell.get_model_defaults(None).get("kv_cache_config", {})
    g_kv = g_shell.get_model_defaults(None).get("kv_cache_config", {})
    for key in _KV_DEFAULTS:
        assert c_kv.get(key) == g_kv.get(key), f"kv_cache_config.{key}"
    for hook in _HOOKS:
        for config in _HOOK_CONFIGS:
            assert getattr(c_shell, hook)(config) == getattr(g_shell, hook)(config), (hook, config)
    for attr in _SHELL_ATTRS:
        assert getattr(c_shell, attr) is getattr(g_shell, attr), attr
    assert replace(c_shell.runtime_hooks, attention_backend_cls=None) == replace(
        g_shell.runtime_hooks, attention_backend_cls=None
    )


# ------ Adaptive EPLB admission (was test_modeling_v2_routing_adaptive_eplb.py) --------------------

_TARGETS = "the test targets"


def _adaptive_args(mode=None, moe_expert_parallel_size=16):
    """Engine arguments the settings check accepts, with a load balancer of ``mode`` (None: none)."""
    balancer = None if mode is None else types.SimpleNamespace(mode=mode)
    return types.SimpleNamespace(
        prefill_cuda_graph_backend=types.SimpleNamespace(value="disabled"),
        torch_compile_config=None,
        moe_config=types.SimpleNamespace(load_balancer=balancer),
        kv_cache_config=types.SimpleNamespace(
            use_kv_cache_manager_v2=None, enable_kv_pool_rebalance=False, model_fields_set=set()
        ),
        max_beam_width=1,
        cache_transceiver_config=None,
        moe_expert_parallel_size=moe_expert_parallel_size,
    )


def test_a_server_without_a_balancer_passes_the_settings_check_as_before():
    check = routing._engine_settings_mismatch
    assert check(_adaptive_args()) is None
    assert check(_adaptive_args(), admit_adaptive_eplb=True) is None


@pytest.mark.parametrize("mode", ["standard", "adaptive", "per_layer_dynamic"])
def test_targets_that_do_not_admit_adaptive_eplb_keep_refusing_any_balancer(mode):
    why = routing._engine_settings_mismatch(_adaptive_args(mode), _TARGETS)
    assert why == f"{_TARGETS} have a static expert partition: no MoE load balancer"


def test_targets_that_admit_it_take_adaptive_eplb():
    check = routing._engine_settings_mismatch
    assert check(_adaptive_args("adaptive"), _TARGETS, admit_adaptive_eplb=True) is None


@pytest.mark.parametrize("mode", ["standard", "per_layer_dynamic"])
def test_targets_that_admit_it_refuse_every_other_balancer_mode_naming_it(mode):
    why = routing._engine_settings_mismatch(
        _adaptive_args(mode), _TARGETS, admit_adaptive_eplb=True
    )
    assert f"mode {mode!r}" in why and "adaptive EPLB only" in why


def test_adaptive_eplb_needs_the_moe_ep_size_the_engine_builds_the_balancer_over():
    why = routing._engine_settings_mismatch(
        _adaptive_args("adaptive", moe_expert_parallel_size=None),
        _TARGETS,
        admit_adaptive_eplb=True,
    )
    assert "set moe_expert_parallel_size" in why


def test_the_other_settings_checks_still_run_for_an_admitted_balancer():
    args = _adaptive_args("adaptive")
    args.max_beam_width = 2
    why = routing._engine_settings_mismatch(args, _TARGETS, admit_adaptive_eplb=True)
    assert "beam width 1" in why


# ------ Adaptive EPLB applies to generation servers only: dep16 next to a static placement ---------

# dep16 arguments with adaptive EPLB over the 16-rank MoE EP group, and what a server that does not
# take it names.
_DEP16_ADAPTIVE = dict(
    moe=dict(load_balancer=dict(mode="adaptive", num_slots=1024)),
    tensor_parallel_size=16,
    moe_expert_parallel_size=16,
    enable_attention_dp=True,
)
_GENERATION_ONLY = "adaptive EPLB applies to generation servers only"


def _dep16_engine_args(mode=None, moe_expert_parallel_size=16):
    """Engine arguments the settings check accepts, with a load balancer of ``mode``: ``adaptive``,
    ``per_layer_dynamic``, ``standard`` (a static placement of one slot per expert) or None (none)."""
    args = _adaptive_args(None, moe_expert_parallel_size)
    if mode is not None:
        args.moe_config.load_balancer = types.SimpleNamespace(
            mode=mode,
            num_slots=896,
            layer_updates_per_iter=0,
            initial_global_assignments=None,
            warmup_placement=None,
        )
    return args


def _dep16_engine_mismatch(args, layout="dep16", admit_adaptive_eplb=False):
    return routing._specialized_engine_mismatch(
        args, None, None, layout, admit_adaptive_eplb=admit_adaptive_eplb
    )


def test_dep16_generation_server_takes_adaptive_eplb_without_a_placement_check():
    assert _dep16_engine_mismatch(_dep16_engine_args("adaptive"), admit_adaptive_eplb=True) is None


def test_dep16_server_off_the_generation_role_refuses_adaptive_eplb_naming_why():
    why = _dep16_engine_mismatch(_dep16_engine_args("adaptive"), admit_adaptive_eplb=False)
    assert _GENERATION_ONLY in why and "dep16 context server" in why
    assert "static expert placement" in why  # what the context server takes instead


def test_dep16_generation_server_keeps_the_adaptive_checks_of_the_settings_check():
    args = _dep16_engine_args("adaptive", moe_expert_parallel_size=None)
    assert "set moe_expert_parallel_size" in _dep16_engine_mismatch(args, admit_adaptive_eplb=True)
    args = _dep16_engine_args("adaptive")
    args.max_beam_width = 2
    assert "beam width 1" in _dep16_engine_mismatch(args, admit_adaptive_eplb=True)


@pytest.mark.parametrize("admit_adaptive_eplb", [False, True], ids=["off-generation", "generation"])
def test_dep16_without_adaptive_eplb_rules_as_before(admit_adaptive_eplb):
    """No balancer, and a static placement (mode standard), rule the same on either role."""
    for mode in (None, "standard"):
        args = _dep16_engine_args(mode)
        assert _dep16_engine_mismatch(args, admit_adaptive_eplb=admit_adaptive_eplb) is None
    # A balancer that is neither one is refused by the static placement check, naming its mode.
    why = _dep16_engine_mismatch(
        _dep16_engine_args("per_layer_dynamic"), admit_adaptive_eplb=admit_adaptive_eplb
    )
    assert "mode 'per_layer_dynamic'" in why and "static expert placement only" in why
    assert _GENERATION_ONLY not in why


@pytest.mark.parametrize("layout", ["tep8", "helix8"])
def test_layouts_without_adaptive_eplb_keep_refusing_any_balancer(layout):
    for mode in ("standard", "adaptive"):
        why = _dep16_engine_mismatch(_dep16_engine_args(mode), layout=layout)
        assert why.startswith(f"{layout} has a static expert partition: no MoE load balancer")


@pytest.mark.parametrize("server", ["dep16-context", "dep16-generation"])
def test_a_loaded_static_placement_is_no_eplb_mode_of_the_engine(
    rubin, monkeypatch, tmp_path, server
):
    """With the load balancer the loader passes, a static placement creates no engine balancer for
    Kimi K3.1 (the target reads the placement itself), so the EPLB mode check of the dep16 target,
    which lists adaptive EPLB only, passes it on either role; adaptive EPLB is the mode it lists."""
    config, backend = _export_deployment(monkeypatch, tmp_path, server)
    for placement in (_STATIC_PLACEMENT, _IDENTITY_PLACEMENT):
        args = _export_args(backend=backend, moe=dict(load_balancer=placement))
        loaded = _as_loaded(config, args)
        assert loaded.moe_load_balancer is not None and loaded.mapping.moe_ep_size == 16
        assert moe_eplb_mode(loaded) is None
    if server == "dep16-generation":
        args = _export_args(backend=backend, **_DEP16_ADAPTIVE)
        assert moe_eplb_mode(_as_loaded(config, args)) == "adaptive"


def test_dep16_generation_server_resolves_with_adaptive_eplb(rubin, monkeypatch, tmp_path):
    config, backend = _export_deployment(monkeypatch, tmp_path, "dep16-generation")
    assert _resolves(config, backend=backend, **_DEP16_ADAPTIVE) == _SPECIALIZED["dep16"][1]


def test_dep16_context_server_is_refused_adaptive_eplb_on_resolve(rubin, monkeypatch, tmp_path):
    """Adaptive EPLB replicates experts for the decode steps: a dep16 context server refuses it by
    name before its MoE backend is checked, on the MegaMoE backend adaptive EPLB runs on, and still
    takes a static placement (``test_dep16_takes_a_static_expert_placement``). On the server's own
    MoE backend (CUTEDSL) the MoE config refuses adaptive EPLB first, as on any backend without it."""
    config, backend = _export_deployment(monkeypatch, tmp_path, "dep16-context")
    _refused(config, _GENERATION_ONLY, backend="MEGAMOE_CUTEDSL", **_DEP16_ADAPTIVE)
    with pytest.raises(ValueError, match="cannot run adaptive EPLB"):
        _export_args(backend=backend, **_DEP16_ADAPTIVE)


@pytest.mark.parametrize(
    "server,other", [("dep16-context", "MEGAMOE_CUTEDSL"), ("dep16-generation", "CUTEDSL")]
)
def test_dep16_servers_without_adaptive_eplb_keep_the_backend_check(
    rubin, monkeypatch, tmp_path, server, other
):
    """Without adaptive EPLB a dep16 server's MoE backend check is unchanged: another backend than
    the server's own is refused by name, and the refusal is not adaptive EPLB's."""
    config, backend = _export_deployment(monkeypatch, tmp_path, server)
    named = f"moe_config.backend {other}: a dep16 {server.split('-')[1]} server runs {backend}"
    assert _GENERATION_ONLY not in _refused(config, named, backend=other)


@pytest.mark.parametrize("server", ["dep16-context", "dep16-generation"])
def test_dep16_servers_without_a_balancer_are_unchanged(rubin, monkeypatch, tmp_path, server):
    config, backend = _export_deployment(monkeypatch, tmp_path, server)
    assert _resolves(config, backend=backend) == _SPECIALIZED["dep16"][1]


# ------ Adaptive EPLB and the MegaMoE routed experts are the sm_107 dep16 target's only ------------

_RUBIN_DEP16_ONLY = "adaptive EPLB for Kimi K3.1 is available on SM107 (dep16) only"
# ``_export_args`` changes of a dep16 server that asks for MegaMoE or adaptive EPLB, and what the
# refusal on a Blackwell GPU ({gpu}) names first.
_BLACKWELL_ASKS = {
    "megamoe": (dict(backend="MEGAMOE_CUTEDSL"), "moe_config.backend MEGAMOE_CUTEDSL on {gpu}"),
    "megamoe-adaptive": (
        dict(_DEP16_ADAPTIVE, backend="MEGAMOE_CUTEDSL"),
        "moe_config.load_balancer mode 'adaptive' on {gpu}",
    ),
    # The backend left unset: AUTO, which adaptive EPLB resolves to MEGAMOE_CUTEDSL.
    "auto-adaptive": (
        dict(_DEP16_ADAPTIVE, backend=None),
        "moe_config.load_balancer mode 'adaptive' on {gpu}",
    ),
    "tactic-adaptive": (
        dict(
            _DEP16_ADAPTIVE,
            backend=None,
            moe=dict(
                tactic="cutedsl.mega_moe", load_balancer=dict(mode="adaptive", num_slots=1024)
            ),
        ),
        "moe_config.load_balancer mode 'adaptive' on {gpu}",
    ),
}


@pytest.mark.parametrize("server", ["dep16-generation", "dep16-aggregated"])
@pytest.mark.parametrize("case", list(_BLACKWELL_ASKS.values()), ids=list(_BLACKWELL_ASKS))
@pytest.mark.parametrize("capability", [(10, 0), SM103], ids=["sm100", "sm103"])
def test_blackwell_refuses_megamoe_and_adaptive_eplb_naming_sm107_dep16(
    rubin, monkeypatch, tmp_path, capability, case, server
):
    """Adaptive EPLB is SM107 dep16 only; on sm_100 MEGAMOE_CUTEDSL is also refused, while on
    sm_103 the NVFP4 DEP perf target runs MEGAMOE_CUTEDSL without adaptive EPLB."""
    on_gpu(monkeypatch, capability)
    changes, named = case
    gpu = f"sm_{capability[0]}{capability[1]}"
    config, _ = _export_deployment(monkeypatch, tmp_path, "dep16-generation", {"draft_len": 4})
    args = {"disaggregated": server == "dep16-generation", **changes}
    config = _as_loaded(config, _export_args(**args))
    if capability == SM103 and changes == dict(backend="MEGAMOE_CUTEDSL"):
        assert _resolves(config, **args) == _SM103_NVFP4_DEP[1]
        return
    reason = _refused(config, named.format(gpu=gpu), **args)
    assert _RUBIN_DEP16_ONLY in reason, reason


@pytest.mark.parametrize("capability", [(10, 0), SM103], ids=["sm100", "sm103"])
def test_blackwell_default_target_honors_no_megamoe_tactic(
    rubin, monkeypatch, tmp_path, capability
):
    """A tactic that pins MegaMoE without a load balancer leaves the backend AUTO; the NVFP4 default
    target honors no MoE tactic, so the router index refuses it (sm_100 first refuses the GPU)."""
    on_gpu(monkeypatch, capability)
    config, _ = _export_deployment(monkeypatch, tmp_path, "dep16-generation", {"draft_len": 4})
    args = dict(backend=None, moe=dict(tactic="cutedsl.mega_moe"))
    config = _as_loaded(config, _export_args(**args))
    named = "sm_100 is not validated yet" if capability == (10, 0) else "honors no MoE tactic"
    _refused(config, named, **args)


def test_the_mxfp4_checkpoint_refuses_adaptive_eplb_naming_sm107_dep16(monkeypatch):
    """The MXFP4 checkpoint's targets run no adaptive EPLB either; sm_103 DEP16, the layout that
    takes a static expert placement, refuses mode ``adaptive`` naming the dep16 target."""
    config, args = _deployment(
        monkeypatch,
        dict(
            config_kwargs=dict(mapping=dict(_DEP16, moe_ep_size=16), spec_config=_DFLASH2),
            moe_config=MoeConfig(load_balancer=dict(mode="adaptive", num_slots=1024)),
            tensor_parallel_size=16,
            moe_expert_parallel_size=16,
            enable_attention_dp=True,
        ),
    )
    for mode in ("auto", "require"):
        with pytest.raises(ValueError, match=re.escape(_RUBIN_DEP16_ONLY)) as refusal:
            modeling_v2_resolve(config, _llm_args(mode, **args))
        assert "moe_config.load_balancer mode 'adaptive' on sm_103" in str(refusal.value)


def _asks(mode=None, backend="AUTO"):
    balancer = None if mode is None else types.SimpleNamespace(mode=mode)
    return types.SimpleNamespace(
        moe_config=types.SimpleNamespace(load_balancer=balancer, backend=backend)
    )


def test_only_the_blackwell_asks_for_rubin_dep16_features_are_refused():
    check = routing._rubin_dep16_only_mismatch
    # On Rubin the dep16 target rules on them (and the other targets refuse a balancer as before).
    assert check(_asks("adaptive", "MEGAMOE_CUTEDSL"), SM107, nvfp4=True) is None
    # On Blackwell: adaptive EPLB on any checkpoint; MEGAMOE_CUTEDSL on the NVFP4 export, while the
    # MXFP4 targets keep their own backend refusal.
    assert _RUBIN_DEP16_ONLY in check(_asks("adaptive"), SM103, nvfp4=False)
    assert _RUBIN_DEP16_ONLY in check(_asks(None, "MEGAMOE_CUTEDSL"), (10, 0), nvfp4=True)
    assert check(_asks(None, "MEGAMOE_CUTEDSL"), SM103, nvfp4=False) is None
    # A static placement, no balancer and the targets' own backends pass to the targets' checks.
    for asks in (_asks("standard", "CUTEDSL"), _asks(None, "CUTEDSL"), _asks(None, "TRTLLM")):
        assert check(asks, SM103, nvfp4=True) is None


def test_frozen_dep40_generation_route(rubin, monkeypatch, tmp_path):
    """Forty-way attention DP routes frozen block-verify generation for B<=16 with no extra env vars."""
    on_gpu(monkeypatch, SM103)
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
    monkeypatch.setenv("TRTLLM_K31_MEGAMOE", "w4a4")
    mapping = dict(
        world_size=40,
        tp_size=40,
        moe_tp_size=1,
        moe_ep_size=40,
        enable_attention_dp=True,
        gpus_per_node=4,
    )
    spec = DSparkDecodingConfig(
        max_draft_len=5,
        speculative_model=_DUMMY_MODEL,
        use_rejection_sampling=True,
        rejection_sample_method="block",
    )
    config = _modelopt_config(tmp_path, mapping, spec_config=spec)

    def args(**kw):
        return TorchLlmArgs(
            model=_DUMMY_MODEL,
            modeling_v2="require",
            kv_cache_config=KvCacheConfig(dtype="fp8"),
            cache_transceiver_config=CacheTransceiverConfig(
                backend="NIXL", transceiver_runtime="PYTHON"
            ),
            sparse_attention_config=DeepSeekSparseAttentionConfig(indexer_k_dtype="fp8"),
            moe_config=MoeConfig(backend="MEGAMOE_CUTEDSL", use_low_precision_moe_combine=False),
            **(dict(max_batch_size=5, max_num_tokens=30) | kw),
        )

    for cap, tokens in ((5, 30), (6, 36), (12, 72), (16, 96)):
        assert (
            modeling_v2_resolve(config, args(max_batch_size=cap, max_num_tokens=tokens)).__name__
            == _SM103_NVFP4_DEP[1]
        )
    with pytest.raises(ValueError, match="attention DP over 40"):
        modeling_v2_resolve(config, args(max_batch_size=17, max_num_tokens=102))
    with monkeypatch.context() as changed:
        changed.setattr(
            config,
            "spec_config",
            DSparkDecodingConfig(max_draft_len=4, speculative_model=_DUMMY_MODEL),
        )
        with pytest.raises(ValueError, match="attention DP over 40"):
            modeling_v2_resolve(config, args())
    for enabled, method in ((False, "standard"), (True, "standard")):
        with monkeypatch.context() as changed:
            changed.setattr(
                config,
                "spec_config",
                DSparkDecodingConfig(
                    max_draft_len=5,
                    speculative_model=_DUMMY_MODEL,
                    use_rejection_sampling=enabled,
                    rejection_sample_method=method,
                ),
            )
            with pytest.raises(ValueError, match="attention DP over 40"):
                modeling_v2_resolve(config, args())
    _as_role(monkeypatch, "context")
    with pytest.raises(ValueError, match="attention DP over 40"):
        modeling_v2_resolve(config, args())
