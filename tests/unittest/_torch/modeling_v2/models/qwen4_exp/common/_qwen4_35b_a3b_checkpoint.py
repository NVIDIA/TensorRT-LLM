# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Synthetic Qwen4-35B-A3B checkpoint config and shared routing tables for CPU routing tests."""

import copy
import json
from pathlib import Path

import pytest
import torch

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import modeling_v2_resolve
from tensorrt_llm._torch.models.checkpoints.hf.checkpoint_loader import HfCheckpointLoader
from tensorrt_llm._torch.pyexecutor.model_loader import ModelLoader
from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
from tensorrt_llm.mapping import Mapping

#: Qwen4-35B-A3B's config.json; the FP8 and BF16 exports differ only in `quantization_config`.
CONFIG = {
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
    "transformers_version": "5.26.0.dev0",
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

#: The FP8 export's weight quantization: 128x128 e4m3 blocks.
FP8_QUANTIZATION = {
    "quant_method": "fp8",
    "fmt": "e4m3",
    "activation_scheme": "dynamic",
    "weight_block_size": [128, 128],
}

#: The ModelOpt NVFP4 export's `hf_quant_config.json`: 40 NVFP4 expert layers + FP8 PLE table.
NVFP4_HF_QUANT_CONFIG = {
    "producer": {"name": "modelopt", "version": "0.0.0"},
    "quantization": {
        "quant_algo": "MIXED_PRECISION",
        "kv_cache_quant_algo": None,
        "quantized_layers": {
            **{
                f"model.language_model.layers.{i}.mlp.experts": {
                    "quant_algo": "NVFP4",
                    "group_size": 16,
                }
                for i in range(40)
            },
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding": {
                "quant_algo": "FP8"
            },
        },
    },
}

MEMBERS = {
    "tp1": dict(world_size=1, tp_size=1),
    "tp2": dict(world_size=2, tp_size=2),
    "tep2": dict(world_size=2, tp_size=2, moe_tp_size=1, moe_ep_size=2),
    "dep2": dict(world_size=2, tp_size=2, moe_tp_size=1, moe_ep_size=2, enable_attention_dp=True),
    "tp4": dict(world_size=4, tp_size=4),
    "tep4": dict(world_size=4, tp_size=4, moe_tp_size=1, moe_ep_size=4),
    "dep4": dict(world_size=4, tp_size=4, moe_tp_size=1, moe_ep_size=4, enable_attention_dp=True),
}
DEP8 = dict(
    world_size=8, tp_size=8, moe_tp_size=1, moe_ep_size=8, enable_attention_dp=True, gpus_per_node=4
)


def mapping(member: str, rank: int = 0) -> Mapping:
    return Mapping(rank=rank, gpus_per_node=4, pp_size=1, **MEMBERS[member])


@pytest.fixture
def on_sm103(monkeypatch):
    """Route as if on a GB300, with GDN cached replay and Qwen4 switches at their defaults."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 3))
    for env in (
        "TRTLLM_USE_GDN_REPLAY",
        "TRTLLM_USE_GDN_FLASHINFER_REPLAY",
        "TRTLLM_FORCE_COMM_METHOD",
        "TRTLLM_MODELING_V2_PLE_HOST_TABLE",
        "FORCE_DETERMINISTIC",
        "FORCE_MOE_KERNEL_DETERMINISTIC",
    ):
        monkeypatch.delenv(env, raising=False)


def write_checkpoint(
    directory: Path,
    fp8: bool,
    text=None,
    vision=None,
    config=None,
    files=None,
    *,
    nvfp4: bool = False,
):
    """Write a synthetic Qwen4-35B-A3B `config.json` (plus optional `files`) into `directory`."""
    assert not (fp8 and nvfp4)
    data = copy.deepcopy(CONFIG)
    extra = dict(files or {})
    if fp8:
        data["quantization_config"] = copy.deepcopy(FP8_QUANTIZATION)
    elif nvfp4:
        extra.setdefault("hf_quant_config.json", copy.deepcopy(NVFP4_HF_QUANT_CONFIG))
    data["text_config"].update(text or {})
    data["vision_config"].update(vision or {})
    data.update(config or {})
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in {"config.json": data, **extra}.items():
        (directory / name).write_text(json.dumps(content))
    return directory


def loaded(path: Path, mode, member: str | Mapping = "tp1", options=None, **overrides):
    """Build `(llm_args, model_config)` as the loader holds them when resolving the target."""
    kwargs = copy.deepcopy(options or {})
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
        mapping=member if isinstance(member, Mapping) else mapping(member),
        spec_config=llm_args.speculative_config,
        sparse_attention_config=llm_args.sparse_attention_config,
        max_seq_len=llm_args.max_seq_len,
        max_batch_size=llm_args.max_batch_size,
        mm_encoder_only=llm_args.mm_encoder_only,
        disable_mm_encoder=llm_args.disable_mm_encoder,
        attn_backend=llm_args.attn_backend,
        moe_backend=llm_args.moe_config.backend,
    )
    return llm_args, model_config


def resolve(path, mode, **kwargs):
    llm_args, model_config = loaded(path, mode, **kwargs)
    return modeling_v2_resolve(model_config, llm_args)


def claimed(target, path, **kwargs) -> None:
    for mode in ("auto", "require"):
        assert resolve(path, mode, **kwargs) is target, mode


def declined(path, match, **kwargs) -> None:
    assert resolve(path, "auto", **kwargs) is None
    with pytest.raises(ValueError, match=match):
        resolve(path, "require", **kwargs)


def mtp_options(draft: int, **fields) -> dict:
    return dict(speculative_config=dict(decoding_type="MTP", max_draft_len=draft, **fields))


MTP3_OPTIONS = mtp_options(3)
SERVED_OPTIONS = dict(
    kv_cache_config=dict(enable_block_reuse=False, host_cache_size=8589934592),
    enable_chunked_prefill=False,
    cuda_graph_config=dict(enable_padding=True, max_batch_size=64),
    trust_remote_code=True,
    max_seq_len=5120,
    max_batch_size=64,
)

SHARED_CLAIMED_CASES = (
    ("tp1-no-spec", "tp1", {}, {}),
    ("dep4-served", "dep4", {}, SERVED_OPTIONS),
    ("tp1-chunked-prefill", "tp1", {}, dict(MTP3_OPTIONS, enable_chunked_prefill=True)),
    (
        "tp1-block-reuse",
        "tp1",
        {},
        dict(
            MTP3_OPTIONS,
            kv_cache_config=dict(
                enable_block_reuse=True, mamba_state_config=dict(periodic_snapshot_interval=256)
            ),
        ),
    ),
    ("tp1-nvfp4-kv", "tp1", {}, dict(MTP3_OPTIONS, kv_cache_config=dict(dtype="nvfp4"))),
    ("tep2-fp8-kv", "tep2", {}, dict(MTP3_OPTIONS, kv_cache_config=dict(dtype="fp8"))),
    (
        "tp1-fp32-state",
        "tp1",
        {"TRTLLM_USE_GDN_FLASHINFER_REPLAY": "1"},
        dict(MTP3_OPTIONS, kv_cache_config=dict(mamba_ssm_cache_dtype="float32")),
    ),
    (
        "tp4-bf16-state",
        "tp4",
        {},
        dict(MTP3_OPTIONS, kv_cache_config=dict(mamba_ssm_cache_dtype="bfloat16")),
    ),
    ("tep2-breakable", "tep2", {}, dict(MTP3_OPTIONS, prefill_cuda_graph_backend="breakable")),
    ("dep2-allgather", "dep2", {"TRTLLM_FORCE_COMM_METHOD": "allgather"}, MTP3_OPTIONS),
    (
        "tp1-index-share",
        "tp1",
        {},
        dict(
            MTP3_OPTIONS,
            sparse_attention_config=dict(algorithm="qsa", index_share_for_mtp_iteration=True),
        ),
    ),
    (
        "tp1-disaggregated-worker",
        "tp1",
        {},
        dict(
            MTP3_OPTIONS,
            disable_mm_encoder=True,
            cache_transceiver_config=dict(backend="NIXL", transceiver_runtime="PYTHON"),
        ),
    ),
    (
        "tp1-encoder-cuda-graph-disabled-mm",
        "tp1",
        {},
        dict(
            disable_mm_encoder=True,
            multimodal_config=dict(encoder_cuda_graph={"vision": {"max_batch_size": 4}}),
        ),
    ),
    (
        "tp1-encoder-side-stream-disabled-mm",
        "tp1",
        {},
        dict(
            disable_mm_encoder=True,
            multimodal_config=dict(encoder_side_stream_max_ahead=1),
        ),
    ),
    (
        "tp1-encoder-eager-disabled-mm",
        "tp1",
        {},
        dict(
            disable_mm_encoder=True,
            multimodal_config=dict(encoder_scheduling_policy="EAGER"),
        ),
    ),
)

SHARED_DECLINED_CASES = (
    (
        "sm_107",
        "tp1",
        (10, 7),
        {},
        MTP3_OPTIONS,
        "sm_107: this Qwen4-35B-A3B ModelCore runs on sm_103",
    ),
    ("dep8", Mapping(**DEP8), None, {}, MTP3_OPTIONS, "dep8: the Qwen4-35B-A3B ModelCores serve"),
    (
        "fp16-state",
        "tp1",
        None,
        {},
        dict(MTP3_OPTIONS, kv_cache_config=dict(mamba_ssm_cache_dtype="float16")),
        "recurrent-state cache",
    ),
    (
        "tp2-fp32-state",
        "tp2",
        None,
        {},
        dict(MTP3_OPTIONS, kv_cache_config=dict(mamba_ssm_cache_dtype="float32")),
        "recurrent-state cache",
    ),
    (
        "dep2-all-to-all",
        "dep2",
        None,
        {"TRTLLM_FORCE_COMM_METHOD": "NVLINK_ONE_SIDED"},
        MTP3_OPTIONS,
        "TRTLLM_FORCE_COMM_METHOD=NVLINK_ONE_SIDED at dep2",
    ),
    ("vanilla-mtp", "tp1", None, {}, mtp_options(3, use_mtp_vanilla=True), "one-model MTP-Eagle"),
    (
        "runtime-draft-length",
        "tp1",
        None,
        {},
        mtp_options(3, draft_len_schedule={4: 3, 8: 1}),
        "draft length changes at runtime",
    ),
    (
        "no-gdn-replay",
        "tp1",
        None,
        {"TRTLLM_USE_GDN_REPLAY": "0"},
        MTP3_OPTIONS,
        "TRTLLM_USE_GDN_REPLAY=0",
    ),
    (
        "flashinfer-replay-bf16-state",
        "tp1",
        None,
        {"TRTLLM_USE_GDN_FLASHINFER_REPLAY": "1"},
        MTP3_OPTIONS,
        "TRTLLM_USE_GDN_FLASHINFER_REPLAY",
    ),
    ("piecewise", "tep4", None, {}, dict(prefill_cuda_graph_backend="piecewise"), "piecewise"),
    (
        "dep4-breakable",
        "dep4",
        None,
        {},
        dict(prefill_cuda_graph_backend="breakable"),
        "breakable",
    ),
    (
        "sliding-window",
        "tp1",
        None,
        {},
        dict(max_seq_len=8192, kv_cache_config=dict(max_attention_window=[1024])),
        "max_attention_window",
    ),
    ("cutedsl-moe", "tp1", None, {}, dict(moe_config=dict(backend="CUTEDSL")), "moe_config"),
    ("flashinfer-attention", "tp1", None, {}, dict(attn_backend="FLASHINFER"), "attn_backend"),
    (
        "kv-manager-v1",
        "tp2",
        None,
        {},
        dict(kv_cache_config=dict(use_kv_cache_manager_v2=False)),
        "manager_v2",
    ),
    (
        "qsa-heuristic-topk",
        "tp1",
        None,
        {},
        dict(sparse_attention_config=dict(algorithm="qsa", enable_heuristic_topk=True)),
        "QSA",
    ),
    (
        "encoder-attention-backend",
        "tp1",
        None,
        {},
        dict(multimodal_config=dict(encoder_attention_backend={"vision": "TRTLLM"})),
        "encoder_attention_backend",
    ),
    (
        "encoder-data-parallel",
        "tp2",
        None,
        {},
        dict(tensor_parallel_size=2, multimodal_config=dict(encoder_data_parallel_size=2)),
        "encoder_data_parallel_size",
    ),
    (
        "encoder-cuda-graph",
        "tp1",
        None,
        {},
        dict(multimodal_config=dict(encoder_cuda_graph={"vision": {"max_batch_size": 4}})),
        "encoder_cuda_graph",
    ),
    (
        "encoder-side-stream",
        "tp1",
        None,
        {},
        dict(multimodal_config=dict(encoder_side_stream_max_ahead=1)),
        "encoder_side_stream_max_ahead",
    ),
    (
        "encoder-scheduling-eager",
        "tp1",
        None,
        {},
        dict(multimodal_config=dict(encoder_scheduling_policy="EAGER")),
        "encoder_scheduling_policy",
    ),
    (
        "mm-encoder-only",
        "tp1",
        None,
        {},
        dict(mm_encoder_only=True),
        "mm_encoder_only",
    ),
    ("beam-search", "tp1", None, {}, dict(max_beam_width=2), "beam search"),
    (
        "return-routed-experts",
        "tp1",
        None,
        {},
        dict(enable_return_routed_experts=True),
        "enable_return_routed_experts",
    ),
    (
        "force-deterministic",
        "tp1",
        None,
        {"FORCE_DETERMINISTIC": "1"},
        {},
        "moe_disable_finalize_fusion / FORCE_DETERMINISTIC",
    ),
    (
        "disable-finalize-fusion",
        "tp1",
        None,
        {},
        dict(moe_config=dict(disable_finalize_fusion=True)),
        "moe_disable_finalize_fusion / FORCE_DETERMINISTIC",
    ),
)
