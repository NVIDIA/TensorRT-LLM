# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B (BF16) routing, on its config.json as the engine loads it, on CPU.

`qwen4_exp` routes a Qwen4ExpForConditionalGeneration whose weights carry no quantization to
`qwen4_35b_a3b_bf16__sm_103__tp1`. Each case writes the checkpoint's config.json (or a variant of
it) into a directory and resolves the deployment as the loader does: `TorchLlmArgs` from the
options, the built-in implementation's model defaults applied and the MTP config resolved
against the checkpoint (`ModelLoader.load_config_and_apply_defaults`), then the `ModelConfig`
read from that directory with the engine's arguments (`ModelConfig.from_pretrained`). The gates'
options are claimed; every other checkpoint and engine choice falls back under `auto`, and
`require` says why. With `LLM_MODELS_ROOT` holding the checkpoint, its own config.json is routed
too.
"""

import copy
import json
from pathlib import Path

import pytest
import torch
from utils.llm_data import llm_models_root

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget, modeling_v2_resolve
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp import routing
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_bf16__sm_103__tp1.modeling import (  # noqa: E501
    ModelingV2Qwen435bA3bBf16Sm103Tp1,
)
from tensorrt_llm._torch.models.checkpoints.hf.checkpoint_loader import HfCheckpointLoader
from tensorrt_llm._torch.pyexecutor.model_loader import ModelLoader
from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode
from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.quantization.mode import QuantAlgo

pytestmark = pytest.mark.cpu_only

_TARGET = ModelingV2Qwen435bA3bBf16Sm103Tp1

#: The checkpoint's directory under `LLM_MODELS_ROOT`.
_CHECKPOINT = "qwen4_35b_a3b_bf16"

#: Qwen4-35B-A3B's config.json.
_CONFIG = {
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "image_token_id": 248056,
    "language_model_only": False,
    "model_type": "qwen4_moe",
    "text_config": {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 248044,
        "dtype": "bfloat16",
        "eos_token_id": 248044,
        "full_attention_interval": 4,
        "hc_count": 4,
        "hc_lowrank": 256,
        "head_dim": 256,
        "heads_per_ngram": 8,
        "hidden_act": "silu",
        "hidden_size": 2048,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "indexer_head_dim": 128,
        "indexer_kv_heads": 1,
        "indexer_n_heads": 4,
        "initializer_range": 0.02,
        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 10,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_value_head_dim": 128,
        "make_ngram_vocab_size_divisible_by": 512,
        "mamba_ssm_dtype": "float32",
        "max_position_embeddings": 1048576,
        "model_type": "qwen4_moe_text",
        "moe_intermediate_size": 512,
        "mtp": {
            "hybrid": True,
            "layer_types": ["full_attention"],
            "mtp_use_hidden_state_from_layer": None,
            "num_hidden_layers": 1,
            "rope_theta": 10000000,
        },
        "mtp_num_hidden_layers": 1,
        "mtp_use_dedicated_embeddings": False,
        "ngram_size": 3,
        "ngram_vocab_size_base": 10000000,
        "num_attention_heads": 16,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "num_hidden_layers": 40,
        "num_key_value_heads": 2,
        "output_gate_type": "sigmoid",
        "output_router_logits": False,
        "pad_token_id": None,
        "partial_rotary_factor": 0.25,
        "ple_conv_kernel_size": 4,
        "ple_embed_dim": 2048,
        "ple_layer_ids": [2],
        "rms_norm_eps": 1e-06,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
        "router_aux_loss_coef": 0.001,
        "shared_expert_intermediate_size": 512,
        "split_ngram_parts": 128,
        "tie_word_embeddings": False,
        "use_cache": True,
        "vocab_size": 248320,
    },
    "tie_word_embeddings": False,
    "transformers_version": "5.8.0.dev0",
    "video_token_id": 248057,
    "vision_config": {
        "deepstack_visual_indexes": [],
        "depth": 27,
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 1152,
        "in_channels": 3,
        "initializer_range": 0.02,
        "intermediate_size": 4304,
        "model_type": "qwen4_moe_vision",
        "num_heads": 16,
        "num_position_embeddings": 2304,
        "out_hidden_size": 2048,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
    },
    "vision_end_token_id": 248054,
    "vision_start_token_id": 248053,
}

#: The gates' LLM-API options (core: no speculation), and the MTP units' and multimodal's: one-model
#: MTP at depth 1 (`mtp`, `multimodal`) and 3 (the `mtp3` variant), each over the checkpoint's one
#: MTP layer.
_CORE = dict(
    kv_cache_config=dict(enable_block_reuse=False, host_cache_size=8589934592),
    enable_chunked_prefill=False,
    cuda_graph_config=dict(enable_padding=True, max_batch_size=64),
    trust_remote_code=True,
    max_seq_len=5120,
    max_batch_size=64,
)
_GATES = {
    "core": _CORE,
    "mtp": dict(_CORE, speculative_config=dict(decoding_type="MTP", max_draft_len=1)),
    "mtp3": dict(_CORE, speculative_config=dict(decoding_type="MTP", max_draft_len=3)),
}

#: The release deployment (`examples/configs/curated/qwen4-35b-a3b-bf16.yaml` on the release
#: branch), which sets `modeling_v2` to its default, `auto`; served at `max_seq_len` 32768 and
#: with it unset.
_RELEASE = dict(
    trust_remote_code=True,
    max_batch_size=16,
    max_num_tokens=32768,
    max_seq_len=32768,
    enable_chunked_prefill=False,
    encoder_max_batch_size=8,
    encoder_max_num_tokens=65536,
    cuda_graph_config=dict(enable_padding=True, max_batch_size=16),
    kv_cache_config=dict(enable_block_reuse=False, free_gpu_memory_fraction=0.5),
    speculative_config=dict(decoding_type="MTP", max_draft_len=3),
)
_RELEASE_UNSET = {k: v for k, v in _RELEASE.items() if k != "max_seq_len"}


@pytest.fixture(autouse=True)
def _on_sm103(monkeypatch):
    """Route as if this were a GB300, wherever the test runs, with the GDN cached replay at its
    default (on)."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 3))
    monkeypatch.delenv("TRTLLM_USE_GDN_REPLAY", raising=False)


def _checkpoint(directory: Path, text=None, vision=None, config=None, files=None) -> Path:
    """`directory` holding the checkpoint's config.json with `text`, `vision` and `config` merged
    into its text_config, vision_config and top level, and any other `files` (name -> JSON)."""
    data = copy.deepcopy(_CONFIG)
    data["text_config"].update(text or {})
    data["vision_config"].update(vision or {})
    data.update(config or {})
    for name, content in {"config.json": data, **(files or {})}.items():
        (directory / name).write_text(json.dumps(content))
    return directory


def _loaded(path: Path, mode, mapping=None, options=None, **overrides):
    """The arguments and the `ModelConfig` as the loader holds them when it resolves the target:
    the gate options `options` (the core gate's by default) with `overrides` (a dict merged into
    the option's dict), under `modeling_v2=mode` (None leaves it at its default)."""
    kwargs = copy.deepcopy(options or _CORE)
    for name, value in overrides.items():
        if isinstance(value, dict) and isinstance(kwargs.get(name), dict):
            kwargs[name] = {**kwargs[name], **value}
        else:
            kwargs[name] = value
    if mode is not None:
        kwargs["modeling_v2"] = mode
    llm_args = TorchLlmArgs(model=str(path), **kwargs)
    ModelLoader.load_config_and_apply_defaults(str(path), llm_args, HfCheckpointLoader())
    model_config = ModelConfig.from_pretrained(
        str(path),
        trust_remote_code=llm_args.trust_remote_code,
        mapping=mapping or Mapping(),
        spec_config=llm_args.speculative_config,
        sparse_attention_config=llm_args.sparse_attention_config,
        max_seq_len=llm_args.max_seq_len,
        max_batch_size=llm_args.max_batch_size,
        attn_backend=llm_args.attn_backend,
        moe_backend=llm_args.moe_config.backend,
    )
    return llm_args, model_config


def _resolve(path, mode, **kwargs):
    llm_args, model_config = _loaded(path, mode, **kwargs)
    return modeling_v2_resolve(model_config, llm_args)


def _claimed(path, **kwargs) -> None:
    for mode in ("auto", "require"):
        assert _resolve(path, mode, **kwargs) is _TARGET, mode


def _declined(path, match, **kwargs) -> None:
    """`auto` falls back to the built-in model and `require` says why."""
    assert _resolve(path, "auto", **kwargs) is None
    with pytest.raises(ValueError, match=match):
        _resolve(path, "require", **kwargs)


# --- what the gates run lands on the ModelCore --------------------------------------


@pytest.mark.parametrize("gate", sorted(_GATES))
def test_the_gates_options_are_claimed(tmp_path, gate):
    """Both MTP gates resolve to one-model MTP-Eagle on the checkpoint's one MTP layer, at the
    depth each asks."""
    path = _checkpoint(tmp_path)
    llm_args, model_config = _loaded(path, "require", options=_GATES[gate])
    spec = model_config.spec_config
    if gate == "core":
        assert spec is None
    else:
        assert spec.spec_dec_mode == SpeculativeDecodingMode.MTP_EAGLE_ONE_MODEL
        assert spec.num_nextn_predict_layers == 1
        assert spec.max_draft_len == spec.max_total_draft_tokens == {"mtp": 1, "mtp3": 3}[gate]
    assert model_config.quant_config.quant_algo is None
    assert routing.layout(model_config.mapping) == "tp1"
    _claimed(path, options=_GATES[gate])


def test_the_checkpoint_on_disk_is_claimed():
    """The checkpoint's own config.json, where `LLM_MODELS_ROOT` holds it, is the one above and
    routes as it does."""
    root = llm_models_root()
    path = root / _CHECKPOINT if root is not None else None
    if path is None or not (path / "config.json").is_file():
        pytest.skip(f"{_CHECKPOINT}/config.json is not under LLM_MODELS_ROOT")
    assert json.loads((path / "config.json").read_text()) == _CONFIG
    for options in _GATES.values():
        _claimed(path, options=options)


@pytest.mark.parametrize(
    "options",
    [*_GATES.values(), _RELEASE, _RELEASE_UNSET],
    ids=[*_GATES, "release", "release_max_seq_len_unset"],
)
def test_the_default_mode_routes_to_the_model_core(tmp_path, options):
    """The ModelCore is not opt-in: a deployment that leaves `modeling_v2` unset gets it as
    `auto` (the release deployment's setting) does."""
    assert _resolve(_checkpoint(tmp_path), None, options=options) is _TARGET


def test_block_reuse_without_a_snapshot_policy_is_turned_off_and_claimed(tmp_path):
    """The loader turns block reuse off for a recurrent model with no state snapshot policy, so
    the engine runs without it."""
    path = _checkpoint(tmp_path)
    llm_args, _ = _loaded(path, "require", kv_cache_config=dict(enable_block_reuse=True))
    assert not llm_args.kv_cache_config.enable_block_reuse
    _claimed(path, kv_cache_config=dict(enable_block_reuse=True))


def test_speculative_model_naming_the_checkpoint_itself_is_claimed(tmp_path):
    """MTP heads read from the target checkpoint, named explicitly."""
    path = _checkpoint(tmp_path)
    spec = dict(decoding_type="MTP", max_draft_len=1, speculative_model=str(path))
    _claimed(path, speculative_config=spec)


# --- variants of the checkpoint fall back -------------------------------------------

# Qwen3.8-Flash-Next's text shape: what a BF16 export of it declares.
_QWEN3_8_TEXT = dict(
    num_hidden_layers=48,
    layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 12,
    hidden_size=2560,
    num_experts=512,
    num_experts_per_tok=10,
    num_attention_heads=24,
    linear_num_value_heads=48,
    moe_intermediate_size=640,
    shared_expert_intermediate_size=640,
)


@pytest.mark.parametrize(
    "text",
    [
        _QWEN3_8_TEXT,
        dict(
            num_hidden_layers=44, layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 11
        ),
        dict(hidden_size=2560),
        dict(num_experts=512),
        dict(num_experts_per_tok=10),
        dict(moe_intermediate_size=768),
        dict(num_attention_heads=32),
        dict(head_dim=128),
        dict(linear_num_value_heads=48),
        dict(hc_count=2),
        dict(ple_layer_ids=[3]),
        dict(split_ngram_parts=64),
        dict(indexer_budget=1024),
        dict(norm_topk_prob=False),
        dict(tie_word_embeddings=True),
        dict(rms_norm_eps=1e-5),
        dict(
            rope_parameters=dict(
                _CONFIG["text_config"]["rope_parameters"], mrope_section=[16, 24, 24]
            )
        ),
        dict(rope_parameters=dict(_CONFIG["text_config"]["rope_parameters"], rope_theta=1e6)),
        dict(mtp_num_hidden_layers=2, mtp=dict(_CONFIG["text_config"]["mtp"], num_hidden_layers=2)),
    ],
    ids=[
        "qwen3_8-flash-next",
        "44-layers",
        "hidden-2560",
        "512-experts",
        "top-10",
        "expert-inter-768",
        "32-q-heads",
        "head-dim-128",
        "48-gdn-v-heads",
        "2-hc-streams",
        "ple-at-layer-3",
        "64-ngram-splits",
        "qsa-budget-1024",
        "softmax-topk",
        "tied-head",
        "eps-1e-5",
        "mrope-16-24-24",
        "rope-theta-1e6",
        "2-mtp-layers",
    ],
)
def test_another_text_tower_falls_back(tmp_path, text):
    _declined(_checkpoint(tmp_path, text=text), "the text tower declares")


@pytest.mark.parametrize(
    "vision",
    [
        dict(depth=24),
        dict(out_hidden_size=2560),
        dict(deepstack_visual_indexes=[5, 11, 17]),
        dict(patch_size=14),
        dict(hidden_act="gelu"),
    ],
    ids=["depth-24", "out-hidden-2560", "deepstack", "patch-14", "gelu"],
)
def test_another_vision_tower_falls_back(tmp_path, vision):
    _declined(_checkpoint(tmp_path, vision=vision), "the vision tower declares")


def test_a_bf16_qwen3_8_flash_next_falls_back_instead_of_reaching_the_nvfp4_target(tmp_path):
    """Before this route an unquantized Qwen4ExpForConditionalGeneration reached the NVFP4
    target, which loads NVFP4 experts only."""
    _declined(_checkpoint(tmp_path, text=_QWEN3_8_TEXT), "Qwen4-35B-A3B's")


# The weight quantizations a checkpoint declares where `ModelConfig.from_pretrained` reads them:
# the `quantization_config` of its config.json, or ModelOpt's hf_quant_config.json.
_FP8_BLOCKS = {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128]}
_MODELOPT_NVFP4 = {
    "producer": {"name": "modelopt", "version": "0.0"},
    "quantization": {"quant_algo": "NVFP4", "kv_cache_quant_algo": None, "group_size": 16},
}
_MODELOPT_FP8_KV_ONLY = {
    "producer": {"name": "modelopt", "version": "0.0"},
    "quantization": {"quant_algo": None, "kv_cache_quant_algo": "FP8"},
}


@pytest.mark.parametrize(
    "checkpoint, match",
    [
        (dict(files={"hf_quant_config.json": _MODELOPT_NVFP4}), "Qwen3.8-Flash-Next"),
        (dict(files={"hf_quant_config.json": _MODELOPT_FP8_KV_ONLY}), "KV cache"),
    ],
    ids=["modelopt-nvfp4", "modelopt-fp8-kv"],
)
def test_a_quantized_checkpoint_falls_back(tmp_path, checkpoint, match):
    """NVFP4 weights go to the family's NVFP4 target, which declines this shape; a quantized KV
    cache reaches this ModelCore, which declines it."""
    _declined(_checkpoint(tmp_path, **checkpoint), match)


def _fp8_target():
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_fp8__sm_10x__default.modeling import (  # noqa: E501
        ModelingV2Qwen38FlashNextFp8Sm10xDefault,
    )

    return ModelingV2Qwen38FlashNextFp8Sm10xDefault


def _at_fp8_target(path, **kwargs) -> None:
    """This ModelCore declines and the family's FP8 target, which also runs the unquantized
    checkpoint, takes it."""
    for mode in ("auto", "require"):
        assert _resolve(path, mode, **kwargs) is _fp8_target(), mode


def test_fp8_block_weights_go_to_the_fp8_target(tmp_path):
    """FP8 block-scaled weights of this shape are the family's FP8 target's, not this one's."""
    _at_fp8_target(_checkpoint(tmp_path, config=dict(quantization_config=_FP8_BLOCKS)))


def test_check_deployment_declines_quantized_weights(tmp_path):
    """The route sends only unquantized checkpoints here; the ModelCore declines the rest on its
    own as well."""
    llm_args, model_config = _loaded(_checkpoint(tmp_path), "require")
    _TARGET.check_deployment(model_config, llm_args, "tp1", (10, 3))
    model_config.quant_config.quant_algo = QuantAlgo.NVFP4
    with pytest.raises(NoTarget, match="quantized checkpoint"):
        _TARGET.check_deployment(model_config, llm_args, "tp1", (10, 3))


# --- other GPUs and layouts fall back -----------------------------------------------


@pytest.mark.parametrize(
    "gpu, match", [((10, 7), "sm_107 at tp1"), ((10, 0), "the qwen4_exp targets serve")]
)
def test_another_gpu_falls_back(tmp_path, monkeypatch, gpu, match):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: gpu)
    for options in _GATES.values():
        _declined(_checkpoint(tmp_path), match, options=options)


@pytest.mark.parametrize(
    "mapping",
    [
        dict(world_size=2, tp_size=2),
        dict(world_size=2, tp_size=2, moe_tp_size=1, moe_ep_size=2, enable_attention_dp=True),
        dict(world_size=4, tp_size=4),
        dict(world_size=4, tp_size=4, moe_tp_size=1, moe_ep_size=4),
    ],
    ids=["tp2", "dep2", "tp4", "tep4"],
)
def test_another_layout_falls_back(tmp_path, mapping):
    member = routing.layout(Mapping(**mapping))
    _declined(_checkpoint(tmp_path), f"sm_103 at {member}", mapping=Mapping(**mapping))


# --- engine choices the ModelCore does not run: the FP8 target's, or the built-in's ---


@pytest.mark.parametrize(
    "overrides",
    [
        dict(enable_chunked_prefill=True),
        dict(
            kv_cache_config=dict(
                enable_block_reuse=True, mamba_state_config=dict(periodic_snapshot_interval=256)
            )
        ),
        dict(kv_cache_config=dict(dtype="fp8")),
        dict(kv_cache_config=dict(dtype="nvfp4")),
        dict(kv_cache_config=dict(mamba_ssm_cache_dtype="float32")),
        dict(moe_config=dict(backend="TRTLLM")),
        dict(prefill_cuda_graph_backend="breakable"),
        dict(cache_transceiver_config=dict(backend="NIXL", transceiver_runtime="PYTHON")),
    ],
    ids=[
        "chunked-prefill",
        "block-reuse",
        "fp8-kv",
        "nvfp4-kv",
        "fp32-state",
        "trtllm-moe",
        "breakable-prefill-graph",
        "disaggregated-worker",
    ],
)
def test_an_engine_choice_the_fp8_target_runs_goes_there(tmp_path, overrides):
    _at_fp8_target(_checkpoint(tmp_path), **overrides)


@pytest.mark.parametrize(
    "overrides, match",
    [
        (dict(kv_cache_config=dict(mamba_ssm_cache_dtype="float16")), "recurrent-state cache"),
        (dict(kv_cache_config=dict(use_kv_cache_manager_v2=False)), "use_kv_cache_manager_v2"),
        (dict(kv_cache_config=dict(max_attention_window=[1024])), "max_attention_window"),
        (dict(sparse_attention_config=dict(algorithm="qsa", enable_heuristic_topk=True)), "QSA"),
        (dict(sparse_attention_config=dict(algorithm="qsa", seq_len_threshold=4096)), "QSA"),
        (dict(attn_backend="FLASHINFER"), "attn_backend"),
        (dict(prefill_cuda_graph_backend="piecewise"), "prefill_cuda_graph_backend"),
        (
            dict(multimodal_config=dict(encoder_attention_backend={"vision": "TRTLLM"})),
            "encoder_attention_backend",
        ),
    ],
    ids=[
        "fp16-state",
        "kv-manager-v1",
        "sliding-window",
        "qsa-heuristic-topk",
        "qsa-threshold-4096",
        "flashinfer-attention",
        "piecewise-prefill-graph",
        "encoder-attention-backend",
    ],
)
def test_an_engine_choice_the_model_core_does_not_run_falls_back(tmp_path, overrides, match):
    _declined(_checkpoint(tmp_path), match, **overrides)


def test_the_checkpoint_window_and_threshold_are_claimed(tmp_path):
    """A window of the full sequence and a QSA threshold at the checkpoint's budget are what the
    ModelCore runs anyway."""
    _claimed(
        _checkpoint(tmp_path),
        kv_cache_config=dict(max_attention_window=[5120]),
        sparse_attention_config=dict(algorithm="qsa", seq_len_threshold=2048),
    )


# --- speculation other than the gates' falls back -----------------------------------


@pytest.mark.parametrize(
    "spec, match",
    [
        (dict(decoding_type="MTP", max_draft_len=3, use_mtp_vanilla=True), "speculative decoding"),
        (
            dict(
                decoding_type="MTP", max_draft_len=3, use_dynamic_tree=True, dynamic_tree_max_topK=2
            ),
            "linear chain",
        ),
        (
            dict(decoding_type="MTP", max_draft_len=3, draft_len_schedule={4: 3, 8: 1}),
            "speculative_config sets",
        ),
        (
            dict(decoding_type="MTP", max_draft_len=1, use_relaxed_acceptance_for_thinking=True),
            "speculative_config sets",
        ),
        (
            dict(decoding_type="MTP", max_draft_len=1, draft_moe_dtype="nvfp4"),
            "speculative_config sets",
        ),
        (
            dict(decoding_type="NGram", max_draft_len=3, max_matching_ngram_size=2),
            "speculative decoding",
        ),
    ],
    ids=[
        "vanilla-mtp",
        "dynamic-tree",
        "runtime-draft-length",
        "relaxed-acceptance",
        "nvfp4-draft-experts",
        "ngram",
    ],
)
def test_other_speculation_falls_back(tmp_path, spec, match):
    """Speculation neither this ModelCore nor the FP8 target runs."""
    _declined(_checkpoint(tmp_path), match, speculative_config=spec)


@pytest.mark.parametrize("depth", [2, 7])
def test_other_mtp_draft_lengths_go_to_the_fp8_target(tmp_path, depth):
    _at_fp8_target(
        _checkpoint(tmp_path), speculative_config=dict(decoding_type="MTP", max_draft_len=depth)
    )


def test_mtp_without_the_gdn_cached_replay_falls_back(tmp_path, monkeypatch):
    monkeypatch.setenv("TRTLLM_USE_GDN_REPLAY", "0")
    path = _checkpoint(tmp_path)
    _declined(path, "TRTLLM_USE_GDN_REPLAY=0", options=_GATES["mtp"])
    _claimed(path)
