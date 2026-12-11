# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Qwen4-35B-A3B checkpoint as the two Qwen4-35B-A3B ModelCores' CPU tests see it.

`CONFIG` is its config.json (the FP8 export adds `FP8_QUANTIZATION`). `stored` lists every tensor
of the FP8 or the BF16 export by key, shape and dtype, as the safetensors headers declare them, and
`ID_SPACE` holds the n-gram id-space tensors `load` reads. `write_checkpoint` and `loaded` route a
deployment as the engine's loader does, from a directory holding that config.json.
"""

import collections
import copy
import json
import re
from pathlib import Path

import pytest
import torch
import yaml

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import modeling_v2_resolve
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.common import weight_table
from tensorrt_llm._torch.models.checkpoints.hf.checkpoint_loader import HfCheckpointLoader
from tensorrt_llm._torch.pyexecutor.model_loader import ModelLoader
from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
from tensorrt_llm.mapping import Mapping

#: The checkpoints' directories under `LLM_MODELS_ROOT`.
FP8_CHECKPOINT = "qwen4_35b_a3b_fp8"
BF16_CHECKPOINT = "qwen4_35b_a3b_bf16"

#: The curated serving configs.
CURATED = Path(__file__).resolve().parents[7] / "examples" / "configs" / "curated"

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

#: Each layout's mapping, as the LLM API's parallel arguments build it on one node of four GPUs.
MEMBERS = {
    "tp1": dict(world_size=1, tp_size=1),
    "tp2": dict(world_size=2, tp_size=2),
    "tep2": dict(world_size=2, tp_size=2, moe_tp_size=1, moe_ep_size=2),
    "dep2": dict(world_size=2, tp_size=2, moe_tp_size=1, moe_ep_size=2, enable_attention_dp=True),
    "tp4": dict(world_size=4, tp_size=4),
    "tep4": dict(world_size=4, tp_size=4, moe_tp_size=1, moe_ep_size=4),
    "dep4": dict(world_size=4, tp_size=4, moe_tp_size=1, moe_ep_size=4, enable_attention_dp=True),
}
#: Eight ranks over two nodes of four GPUs at attention DP.
DEP8 = dict(
    world_size=8, tp_size=8, moe_tp_size=1, moe_ep_size=8, enable_attention_dp=True, gpus_per_node=4
)


def mapping(member: str, rank: int = 0) -> Mapping:
    return Mapping(rank=rank, gpus_per_node=4, pp_size=1, **MEMBERS[member])


@pytest.fixture
def on_sm103(monkeypatch):
    """Route as if on a GB300, with the GDN cached replay and every switch the Qwen4-35B-A3B
    path reads at its default.
    """
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 3))
    for env in (
        "TRTLLM_USE_GDN_REPLAY",
        "TRTLLM_USE_GDN_FLASHINFER_REPLAY",
        "TRTLLM_FORCE_COMM_METHOD",
        "TRTLLM_MODELING_V2_PLE_HOST_TABLE",
    ):
        monkeypatch.delenv(env, raising=False)


def write_checkpoint(directory: Path, fp8: bool, text=None, vision=None, config=None, files=None):
    """`directory` holding the FP8 or BF16 export's config.json, with `text`, `vision` and
    `config` merged into its text_config, vision_config and top level, and any other `files`
    (name -> JSON).
    """
    data = copy.deepcopy(CONFIG)
    if fp8:
        data["quantization_config"] = copy.deepcopy(FP8_QUANTIZATION)
    data["text_config"].update(text or {})
    data["vision_config"].update(vision or {})
    data.update(config or {})
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in {"config.json": data, **(files or {})}.items():
        (directory / name).write_text(json.dumps(content))
    return directory


#: The GB300 serving profiles, read from `examples/configs/curated/` when present and kept
#: inline here so the Modeling V2 routing tests do not depend on the separate curated-configs PR.
_SERVING_PROFILES: dict[str, dict] = {
    "qwen4-35b-a3b-bf16": {
        "trust_remote_code": True,
        "max_batch_size": 16,
        "max_num_tokens": 32768,
        "encoder_max_batch_size": 8,
        "encoder_max_num_tokens": 65536,
        "cuda_graph_config": {"enable_padding": True, "max_batch_size": 16},
        "kv_cache_config": {"free_gpu_memory_fraction": 0.5},
        "speculative_config": {"decoding_type": "MTP", "max_draft_len": 3},
    },
    "qwen4-35b-a3b-fp8": {
        "trust_remote_code": True,
        "max_batch_size": 16,
        "enable_chunked_prefill": True,
        "encoder_max_batch_size": 8,
        "encoder_max_num_tokens": 65536,
        "cuda_graph_config": {"enable_padding": True, "max_batch_size": 16},
        "kv_cache_config": {
            "free_gpu_memory_fraction": 0.5,
            "enable_block_reuse": True,
            "mamba_state_config": {"periodic_snapshot_interval": 256},
        },
        "speculative_config": {"decoding_type": "MTP", "max_draft_len": 3},
    },
    "qwen4-35b-a3b-fp8-tp4-low-latency": {
        "trust_remote_code": True,
        "tensor_parallel_size": 4,
        "moe_tensor_parallel_size": 4,
        "moe_expert_parallel_size": 1,
        "max_batch_size": 4,
        "enable_chunked_prefill": True,
        "encoder_max_batch_size": 8,
        "encoder_max_num_tokens": 65536,
        "cuda_graph_config": {"enable_padding": True, "max_batch_size": 4},
        "kv_cache_config": {
            "free_gpu_memory_fraction": 0.5,
            "enable_block_reuse": True,
            "mamba_state_config": {"periodic_snapshot_interval": 256},
        },
        "speculative_config": {"decoding_type": "MTP", "max_draft_len": 3},
    },
    "qwen4-35b-a3b-fp8-high-throughput": {
        "trust_remote_code": True,
        "max_batch_size": 160,
        "max_seq_len": 262144,
        "enable_chunked_prefill": True,
        "cuda_graph_config": {"enable_padding": True, "max_batch_size": 160},
        "kv_cache_config": {
            "dtype": "nvfp4",
            "free_gpu_memory_fraction": 0.85,
            "host_cache_size": 137438953472,
            "avg_seq_len": 65536,
            "mamba_ssm_cache_dtype": "bfloat16",
            "enable_block_reuse": True,
            "block_reuse_config": {"policy": "per_conversation", "max_num_turns": 3},
            "mamba_state_config": {"additional_snapshot_offsets_from_end": [2]},
        },
        "speculative_config": {"decoding_type": "MTP", "max_draft_len": 3},
        "sparse_attention_config": {"algorithm": "qsa", "index_share_for_mtp_iteration": True},
        "prefill_cuda_graph_backend": "breakable",
        "prefill_capture_num_tokens": [128, 256, 512, 1024, 2048, 4096, 8192],
    },
}


def curated(name: str) -> dict:
    """The LLM-API options of `examples/configs/curated/<name>.yaml` (or the inline GB300 profile)."""
    path = CURATED / f"{name}.yaml"
    if path.is_file():
        return yaml.safe_load(path.read_text())
    return copy.deepcopy(_SERVING_PROFILES[name])


def loaded(path: Path, mode, member: str | Mapping = "tp1", options=None, **overrides):
    """The arguments and the `ModelConfig` as the loader holds them when it resolves the target:
    `options` with `overrides` (a dict merged into the option's dict) under `modeling_v2=mode`
    (None leaves it at its default), at `member`'s mapping.
    """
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
    """`auto` falls back to the built-in model and `require` says why."""
    assert resolve(path, "auto", **kwargs) is None
    with pytest.raises(ValueError, match=match):
        resolve(path, "require", **kwargs)


# ------------------------------------------------------------------ the tensors ---

_LM = "model.language_model"
_BF16 = torch.bfloat16
_E4M3 = torch.float8_e4m3fn
NUM_LAYERS = 40
NUM_EXPERTS = 256
#: Layer 2 counted from 1 (`ple_layer_ids`).
PLE_LAYER = 1
#: The n-gram table's 128 shards' rows.
NGRAM_ROWS_PER_SHARD = 1250028
#: The 16 n-gram heads' vocabulary sizes (`ngram_heads_vocab_sizes`).
NGRAM_HEAD_VOCAB_SIZES = (
    10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
    10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
)  # fmt: skip
_NGRAM = f"{_LM}.layers.{PLE_LAYER}.ple.ple_embedding"
#: The id-space tensors `load` reads: per-head offsets and vocabulary sizes.
ID_SPACE = {
    f"{_NGRAM}.ngram_heads_offsets": torch.tensor(
        [sum(NGRAM_HEAD_VOCAB_SIZES[:h]) for h in range(16)], dtype=torch.int64
    ),
    f"{_NGRAM}.ngram_heads_vocab_sizes": torch.tensor(NGRAM_HEAD_VOCAB_SIZES, dtype=torch.int64),
}


def _hyper_connections(prefix: str) -> dict:
    return {
        f"{prefix}.{module}.{name}": spec
        for module in ("attn_hyper_connection", "mlp_hyper_connection")
        for name, spec in (
            ("block_inject_weight.weight", ((4, 8192), _BF16)),
            ("hc_norm.weight", ((8192,), _BF16)),
            ("input_mix_weight_down.weight", ((256, 8192), _BF16)),
            ("input_mix_weight_up.weight", ((8192, 256), _BF16)),
        )
    }


def _mixer(prefix: str) -> dict:
    return {
        f"{prefix}.hyper_connection_mixer.hc_norm.weight": ((8192,), _BF16),
        f"{prefix}.hyper_connection_mixer.input_mix_weight_down.weight": ((256, 8192), _BF16),
        f"{prefix}.hyper_connection_mixer.input_mix_weight_up.weight": ((8192, 256), _BF16),
    }


def _attention(prefix: str) -> dict:
    return {
        f"{prefix}.self_attn.{name}": (shape, _BF16)
        for name, shape in (
            ("indexer.index_qk_proj.weight", (640, 2048)),
            ("indexer.k_layernorm.weight", (128,)),
            ("indexer.q_layernorm.weight", (128,)),
            ("k_norm.weight", (256,)),
            ("k_proj.weight", (512, 2048)),
            ("o_proj.weight", (2048, 4096)),
            ("q_norm.weight", (256,)),
            ("q_proj.weight", (8192, 2048)),
            ("v_proj.weight", (512, 2048)),
        )
    }


def _gated_delta_net(prefix: str) -> dict:
    return {
        f"{prefix}.linear_attn.{name}": (shape, _BF16)
        for name, shape in (
            ("A_log", (32,)),
            ("conv1d.weight", (8192, 1, 4)),
            ("dt_bias", (32,)),
            ("in_proj_a.weight", (32, 2048)),
            ("in_proj_b.weight", (32, 2048)),
            ("in_proj_qkv.weight", (8192, 2048)),
            ("in_proj_z.weight", (4096, 2048)),
            ("norm.weight", (128,)),
            ("out_proj.weight", (2048, 4096)),
        )
    }


def _moe(prefix: str, fp8: bool) -> dict:
    out = {
        f"{prefix}.mlp.gate.weight": ((256, 2048), _BF16),
        f"{prefix}.mlp.shared_expert.down_proj.weight": ((2048, 512), _BF16),
        f"{prefix}.mlp.shared_expert.gate_proj.weight": ((512, 2048), _BF16),
        f"{prefix}.mlp.shared_expert.up_proj.weight": ((512, 2048), _BF16),
        f"{prefix}.mlp.shared_expert_gate.weight": ((1, 2048), _BF16),
    }
    if not fp8:
        out[f"{prefix}.mlp.experts.gate_up_proj"] = ((256, 1024, 2048), _BF16)
        out[f"{prefix}.mlp.experts.down_proj"] = ((256, 2048, 512), _BF16)
        return out
    for e in range(NUM_EXPERTS):
        expert = f"{prefix}.mlp.experts.{e}"
        out[f"{expert}.down_proj.weight"] = ((2048, 512), _E4M3)
        out[f"{expert}.down_proj.weight_scale_inv"] = ((16, 4), torch.float32)
        for proj in ("gate_proj", "up_proj"):
            out[f"{expert}.{proj}.weight"] = ((512, 2048), _E4M3)
            out[f"{expert}.{proj}.weight_scale_inv"] = ((4, 16), torch.float32)
    return out


def _ple(fp8: bool) -> dict:
    prefix = f"{_LM}.layers.{PLE_LAYER}.ple"
    out = {
        f"{prefix}.{name}": (shape, _BF16)
        for name, shape in (
            ("conv1d.weight", (8192, 1, 4)),
            ("key_proj.weight", (8192, 2048)),
            ("norm_conv.weight", (8192,)),
            ("norm_key.weight", (8192,)),
            ("norm_query.weight", (8192,)),
            ("value_proj.weight", (2048, 2048)),
        )
    }
    out[f"{_NGRAM}.layer_multipliers"] = ((3,), torch.int64)
    out[f"{_NGRAM}.ngram_heads_offsets"] = ((16,), torch.int64)
    out[f"{_NGRAM}.ngram_heads_vocab_sizes"] = ((16,), torch.int64)
    for s in range(128):
        out[f"{_NGRAM}.ngram_embedding.shard_{s}.weight"] = (
            (NGRAM_ROWS_PER_SHARD, 128),
            _E4M3 if fp8 else _BF16,
        )
    if fp8:
        out[f"{_NGRAM}.ngram_embedding.weight_scale"] = ((1,), _BF16)
    return out


def _vision() -> dict:
    out = {}
    for b in range(27):
        block = f"model.visual.blocks.{b}"
        for name, shape in (
            ("attn.proj.bias", (1152,)),
            ("attn.proj.weight", (1152, 1152)),
            ("attn.qkv.bias", (3456,)),
            ("attn.qkv.weight", (3456, 1152)),
            ("mlp.linear_fc1.bias", (4304,)),
            ("mlp.linear_fc1.weight", (4304, 1152)),
            ("mlp.linear_fc2.bias", (1152,)),
            ("mlp.linear_fc2.weight", (1152, 4304)),
            ("norm1.bias", (1152,)),
            ("norm1.weight", (1152,)),
            ("norm2.bias", (1152,)),
            ("norm2.weight", (1152,)),
        ):
            out[f"{block}.{name}"] = (shape, _BF16)
    for name, shape in (
        ("merger.linear_fc1.bias", (4608,)),
        ("merger.linear_fc1.weight", (4608, 4608)),
        ("merger.linear_fc2.bias", (2048,)),
        ("merger.linear_fc2.weight", (2048, 4608)),
        ("merger.norm.bias", (1152,)),
        ("merger.norm.weight", (1152,)),
        ("patch_embed.proj.bias", (1152,)),
        ("patch_embed.proj.weight", (1152, 3, 2, 16, 16)),
        ("pos_embed.weight", (2304, 1152)),
    ):
        out[f"model.visual.{name}"] = (shape, _BF16)
    return out


def stored(fp8: bool) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """Every tensor of the FP8 or the BF16 export: key -> (shape, dtype)."""
    out = {
        "lm_head.weight": ((248320, 2048), _BF16),
        f"{_LM}.embed_tokens.weight": ((248320, 2048), _BF16),
        **_mixer(_LM),
        **_ple(fp8),
        **_vision(),
    }
    for i in range(NUM_LAYERS):
        layer = f"{_LM}.layers.{i}"
        out.update(_hyper_connections(layer))
        out.update(_attention(layer) if i % 4 == 3 else _gated_delta_net(layer))
        out.update(_moe(layer, fp8))
    mtp = "mtp.layers.0"
    out.update(_hyper_connections(mtp))
    out.update(_attention(mtp))
    out.update(_moe(mtp, fp8))
    out.update(_mixer("mtp"))
    out.update(
        {
            "mtp.fc_embedding.weight": ((2048, 2048), _BF16),
            "mtp.fc_hidden.weight": ((2048, 2048), _BF16),
            "mtp.pre_fc_norm_embedding.weight": ((2048,), _BF16),
            "mtp.pre_fc_norm_hidden.weight": ((8192,), _BF16),
        }
    )
    return out


class HeaderEntry:
    """A checkpoint tensor known by its header: indexing returns a meta tensor, nothing is read."""

    def __init__(self, shape, dtype):
        self.shape, self.dtype = torch.Size(shape), dtype
        self.ndim = len(shape)

    def __getitem__(self, index):
        return torch.empty(self.shape, dtype=self.dtype, device="meta")[index]


def header_entries(tensors: dict) -> dict:
    """Every tensor by its header, but the n-gram id space's, which `load` reads."""
    return {k: ID_SPACE[k] if k in ID_SPACE else HeaderEntry(*spec) for k, spec in tensors.items()}


# ------------------------------------------------------- reading a rank's manifest ---


def world(member: str) -> int:
    return MEMBERS[member]["world_size"]


def attention_tp(member: str) -> int:
    layout = MEMBERS[member]
    return 1 if layout.get("enable_attention_dp", False) else layout["tp_size"]


def keys_and_cuts(ckpt_key, cut) -> list[tuple]:
    """A manifest source's `(checkpoint key, cut)` pairs."""
    if isinstance(ckpt_key, tuple):
        return list(zip(ckpt_key, cut if cut is not None else (None,) * len(ckpt_key)))
    return [(ckpt_key, cut)]


def claimed_keys(manifest) -> set:
    """Every checkpoint key a manifest reads."""
    return {
        key
        for sources in manifest.values()
        for ckpt_key, _, cut, _ in sources
        for key, _ in keys_and_cuts(ckpt_key, cut)
    }


def cut_numel(shape: tuple[int, ...], cut) -> int:
    """Elements of a `shape` tensor `cut` reads, after checking each slice lies inside it."""
    if cut is None:
        return int(torch.Size(shape).numel())
    extents = list(shape)
    for axis, s in enumerate(cut):
        assert isinstance(s, slice) and s.step in (None, 1), (shape, cut)
        start = 0 if s.start is None else s.start
        stop = shape[axis] if s.stop is None else s.stop
        assert 0 <= start < stop <= shape[axis], f"cut {cut} leaves the stored {shape}"
        extents[axis] = stop - start
    return int(torch.Size(extents).numel())


def share(member: str, key: str) -> float:
    """The fraction of `key` a rank of `member` reads: attention and Gated-DeltaNet tensors by
    head over the attention TP ranks (two KV heads), the lm_head by vocabulary, a stacked expert
    tensor by expert over the whole TP group, the rest whole.
    """
    tp = attention_tp(member)
    if re.search(r"\.self_attn\.(q_proj|o_proj)\.weight$", key) or key == "lm_head.weight":
        return 1 / tp
    if re.search(r"\.self_attn\.(k_proj|v_proj)\.weight$", key):
        return 1 / min(tp, 2)
    if re.search(
        r"\.linear_attn\.((in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|conv1d|out_proj)\.weight"
        r"|A_log|dt_bias)$",
        key,
    ):
        return 1 / tp
    if re.search(r"\.mlp\.experts\.(gate_up_proj|down_proj)$", key):
        return 1 / world(member)
    return 1.0


def check_sources_fill_their_parameters(table, d, member: str, tensors: dict, skip=()) -> None:
    """Every source of `table`'s manifest at `d`, read through its cut and transform from the
    tensors' headers (on meta), has its parameter's shape and dtype; every tensor whose key
    contains none of `skip` is read once at the rank's `share`.
    """
    with torch.device("meta"):
        params = dict(table.declare(d))
        params["ple_table"] = torch.empty(
            d.ple_shards * NGRAM_ROWS_PER_SHARD, d.ple_head_dim, dtype=d.ple_table_dtype
        )
        params["lm_head.weight"] = torch.empty(
            d.vocab // attention_tp(member), d.hidden, dtype=torch.bfloat16
        )
    entries = {key: HeaderEntry(*spec) for key, spec in tensors.items()}
    manifest = rank_manifest(table, d, member)
    assert manifest.keys() == params.keys()
    read = collections.Counter()
    results: dict = {}
    for param_key, sources in manifest.items():
        param = params[param_key]
        for ckpt_key, index, cut, transform in sources:
            pairs = keys_and_cuts(ckpt_key, cut)
            for key, key_cut in pairs:
                read[key] += cut_numel(tensors[key][0], key_cut)
            dst = param if index is None else param[index]
            # Equal stored tensors, cuts and transform give equal results: read each once.
            signature = (transform, tuple((tensors[k], c) for k, c in pairs))
            if signature not in results:
                src = table.read(entries, ckpt_key, cut, transform, d)
                results[signature] = (tuple(src.shape), src.dtype)
            assert results[signature] == (tuple(dst.shape), dst.dtype), (param_key, ckpt_key)
    wrong = {
        key: (n, share(member, key))
        for key, n in read.items()
        if not any(s in key for s in skip)
        and n != round(torch.Size(tensors[key][0]).numel() * share(member, key))
    }
    assert not wrong, f"tensors not read at the rank's share, once: {sorted(wrong.items())[:8]}"


def rank_manifest(table, d, member: str) -> dict[str, list[tuple]]:
    """The rank's manifest as `load` builds it, with the n-gram table and the shell's lm_head."""
    manifest = table.manifest(d)
    manifest["ple_table"] = weight_table.ngram_table_sources(d, NGRAM_ROWS_PER_SHARD)
    cut, pad = weight_table.lm_head_share(d.vocab // attention_tp(member), d.vocab, d.tp_rank)
    manifest["lm_head.weight"] = [("lm_head.weight", None, cut, pad)]
    return manifest


# ----------------------------------------- shared routing test tables --


def mtp_options(draft: int, **fields) -> dict:
    return dict(speculative_config=dict(decoding_type="MTP", max_draft_len=draft, **fields))


MTP3_OPTIONS = mtp_options(3)
#: Options the BF16 checkpoint has been served with: whole prompts without block reuse, an 8 GiB
#: host KV tier, decode graphs up to 64 requests.
SERVED_OPTIONS = dict(
    kv_cache_config=dict(enable_block_reuse=False, host_cache_size=8589934592),
    enable_chunked_prefill=False,
    cuda_graph_config=dict(enable_padding=True, max_batch_size=64),
    trust_remote_code=True,
    max_seq_len=5120,
    max_batch_size=64,
)

#: `(id, member, env, options)` claimed by both Qwen4-35B-A3B ModelCores (one per feature branch).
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
            cache_transceiver_config=dict(backend="NIXL", transceiver_runtime="PYTHON"),
        ),
    ),
)

#: `(id, member, gpu, env, options, match)` declined by both Qwen4-35B-A3B ModelCores (one per guard).
SHARED_DECLINED_CASES = (
    (
        "sm_107",
        "tp1",
        (10, 7),
        {},
        MTP3_OPTIONS,
        "sm_107: the Qwen4-35B-A3B ModelCores run on sm_103",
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
    ("beam-search", "tp1", None, {}, dict(max_beam_width=2), "beam search"),
    (
        "return-routed-experts",
        "tp1",
        None,
        {},
        dict(enable_return_routed_experts=True),
        "enable_return_routed_experts",
    ),
)
