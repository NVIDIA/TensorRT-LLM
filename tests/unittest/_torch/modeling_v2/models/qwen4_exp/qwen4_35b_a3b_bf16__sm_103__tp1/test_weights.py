# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The target's weight table against the Qwen4-35B-A3B BF16 checkpoint.

On the CPU, from the index and the safetensors headers: every declared shape is the stored
one, every checkpoint key is read once or skipped with a reason, and `load` runs end to end on
meta tensors. On one GPU: `load` and the built-in loader read the same checkpoint tensors (the
trunk cut to its first four layers, one vision block), and every parameter `load` fills equals
the built-in model's tensor for the same role.
"""

from __future__ import annotations

import collections
import copy
import json
import re
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from utils.llm_data import llm_models_root

from tensorrt_llm._torch.configs import Qwen4ExpTextConfig, Qwen4ExpVisionConfig
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_bf16__sm_103__tp1 import (
    weights as WT,
)
from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig
from tensorrt_llm.mapping import Mapping

CHECKPOINT = "qwen4_35b_a3b_bf16"

_STORED_DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "I64": torch.int64}

#: The trunk and vision depth of the GPU comparison: layer 1 holds PLE, layer 3 is the first
#: full-attention layer, the MTP module follows at index 4.
_REDUCED_LAYERS = 4
_REDUCED_VISION_DEPTH = 1


@pytest.fixture(scope="module")
def checkpoint() -> Path:
    root = llm_models_root()
    path = None if root is None else Path(root) / CHECKPOINT
    if path is None or not (path / "model.safetensors.index.json").is_file():
        pytest.skip(f"{CHECKPOINT} is not under LLM_MODELS_ROOT")
    return path


@pytest.fixture(scope="module")
def index(checkpoint) -> dict[str, str]:
    return json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]


@pytest.fixture(scope="module")
def stored(checkpoint, index) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """Every checkpoint tensor's stored shape and dtype, from the headers."""
    specs = {}
    for file in sorted(set(index.values())):
        with open(checkpoint / file, "rb") as fh:
            (length,) = struct.unpack("<Q", fh.read(8))
            header = json.loads(fh.read(length))
        header.pop("__metadata__", None)
        for key, entry in header.items():
            assert index.get(key) == file, f"{key} is in {file}, the index says {index.get(key)}"
            specs[key] = (tuple(entry["shape"]), _STORED_DTYPES[entry["dtype"]])
    assert specs.keys() == index.keys(), "the index and the headers name different tensors"
    return specs


@pytest.fixture(scope="module")
def id_space(checkpoint, index) -> dict[str, torch.Tensor]:
    """The n-gram heads' offsets and vocabulary sizes, read whole."""
    from safetensors import safe_open

    tensors = {}
    for key, file in index.items():
        if key.endswith((".ngram_heads_offsets", ".ngram_heads_vocab_sizes")):
            with safe_open(str(checkpoint / file), framework="pt") as fh:
                tensors[key] = fh.get_tensor(key)
    assert len(tensors) == 2, sorted(tensors)
    return tensors


@pytest.fixture(scope="module")
def configs(checkpoint):
    raw = json.loads((checkpoint / "config.json").read_text())
    return Qwen4ExpTextConfig(**raw["text_config"]), Qwen4ExpVisionConfig(**raw["vision_config"])


def _spec(mtp: bool):
    return MTPDecodingConfig(max_draft_len=1) if mtp else None


def _dims(text, vision, mtp: bool) -> SimpleNamespace:
    return WT.model_dims(
        text,
        vision,
        Mapping(world_size=1, tp_size=1, rank=0),
        mtp_enabled=WT.mtp_enabled(_spec(mtp)),
        dtype=torch.bfloat16,
    )


class _HeaderEntry:
    """A checkpoint tensor known by its header: indexing returns a meta tensor, nothing is read."""

    def __init__(self, shape, dtype):
        self.shape, self.dtype = torch.Size(shape), dtype

    def __getitem__(self, index):
        return torch.empty(self.shape, dtype=self.dtype, device="meta")[index]


def _header_entries(stored, id_space) -> dict:
    """Every checkpoint tensor by its header, but the n-gram id space's, which `load` reads."""
    return {k: id_space[k] if k in id_space else _HeaderEntry(*spec) for k, spec in stored.items()}


def _manifest(d) -> dict[str, list[tuple]]:
    """`load`'s manifest, with the shell's lm_head."""
    manifest = WT.MODEL_WEIGHTS.manifest(d)
    manifest["lm_head.weight"] = [("lm_head.weight", None, None)]
    return manifest


def _stub_model(text, vision, mtp: bool, device: str):
    """The shell and core `load` reads: configs, mapping, the declared parameters, lm_head."""
    core = SimpleNamespace(
        model_config=SimpleNamespace(
            pretrained_config=text,
            mapping=Mapping(world_size=1, tp_size=1, rank=0),
            spec_config=_spec(mtp),
            torch_dtype=torch.bfloat16,
        ),
        vision_config=vision,
    )
    d = WT.MODEL_WEIGHTS.dims(core)
    with torch.device(device):
        core.w = WT.MODEL_WEIGHTS.declare(d)
        lm_head = torch.nn.Parameter(
            torch.empty(d.vocab, d.hidden, dtype=torch.bfloat16), requires_grad=False
        )

    def named_parameters():
        yield from ((f"model.w.{k}", v) for k, v in core.w.items())
        yield "lm_head.weight", lm_head

    return SimpleNamespace(
        model=core, lm_head=SimpleNamespace(weight=lm_head), named_parameters=named_parameters
    )


@pytest.mark.cpu_only
def test_declared_shapes_are_the_stored_ones(stored, configs):
    """Each source fills its parameter (or its rows) at the stored shape; the dtype is the stored
    one but where a transform widens it; and the sources of a parameter tile it once."""
    d = _dims(*configs, mtp=True)
    with torch.device("meta"):
        params = dict(WT.MODEL_WEIGHTS.declare(d))
        params["lm_head.weight"] = torch.empty(d.vocab, d.hidden, dtype=torch.bfloat16)
    manifest = _manifest(d)
    assert manifest.keys() == params.keys()
    entries = {key: _HeaderEntry(*spec) for key, spec in stored.items()}
    widened = set()
    for param_key, sources in manifest.items():
        param = params[param_key]
        rows = []
        for ckpt_key, index, transform in sources:
            dst = param if index is None else param[index]
            shape, dtype = stored[ckpt_key]
            assert shape == tuple(dst.shape), (param_key, ckpt_key, shape, tuple(dst.shape))
            src = WT.MODEL_WEIGHTS.read(entries, ckpt_key, transform, d, torch.device("meta"))
            assert (tuple(src.shape), src.dtype) == (tuple(dst.shape), dst.dtype), param_key
            if dtype != dst.dtype:
                assert transform is not None, (param_key, dtype, dst.dtype)
                widened.add((param_key.split("_", 1)[1], dtype, dst.dtype))
            rows.append(index)
        if rows != [None]:
            spans = sorted((s.start, s.stop) for (s,) in rows)
            assert spans[0][0] == 0 and spans[-1][1] == param.shape[0], param_key
            assert all(a[1] == b[0] for a, b in zip(spans, spans[1:])), param_key
    assert widened == {
        ("A_log", torch.bfloat16, torch.float32),
        ("dt_bias", torch.bfloat16, torch.float32),
    }


@pytest.mark.cpu_only
@pytest.mark.parametrize("mtp", [True, False], ids=["mtp", "no-mtp"])
def test_every_key_is_read_or_skipped_with_a_reason(stored, configs, id_space, mtp):
    """Each checkpoint key is read by exactly one source or named by `unconsumed` with its
    reason, never both; and `load` itself, on meta tensors, fills every parameter and asserts
    the same coverage."""
    d = _dims(*configs, mtp=mtp)
    reads = collections.Counter(
        ckpt_key for sources in _manifest(d).values() for ckpt_key, _, _ in sources
    )
    twice = sorted(k for k, n in reads.items() if n > 1)
    assert not twice, f"keys read more than once: {twice[:8]}"
    skipped = WT.MODEL_WEIGHTS.unconsumed(d, stored.keys())
    assert set(reads) <= set(stored), sorted(set(reads) - set(stored))[:8]
    assert not set(reads) & set(skipped), sorted(set(reads) & set(skipped))[:8]
    assert set(reads) | set(skipped) == set(stored), sorted(
        set(stored) - set(reads) - set(skipped)
    )[:8]
    assert all(isinstance(why, str) and why for why in skipped.values())
    mtp_keys = {k for k in stored if k.startswith("mtp.")}
    assert set(skipped) == (set() if mtp else mtp_keys)

    text, vision = configs
    model = _stub_model(text, vision, mtp, "meta")
    WT.MODEL_WEIGHTS.load(model, _header_entries(stored, id_space))
    assert tuple(model.model.w["ple_table"].shape) == (d.ple_rows, d.ple_head_dim)
    assert any(k.startswith(f"l{d.mtp_layer}_mtp_") for k in model.model.w) == mtp


@pytest.mark.cpu_only
def test_ngram_table_is_the_hash_id_space(stored, configs, id_space):
    """The table's height, derived from the config, is the 128 shards' rows; the checkpoint's
    per-head sizes and offsets are the hash's; and a table whose ids differ is refused."""
    d = _dims(*configs, mtp=False)
    shard_rows = [stored[key][0] for key in WT.ngram_shard_keys(d)]
    assert len(shard_rows) == d.ple_shards == 128
    assert all(shape == (d.ple_rows // d.ple_shards, d.ple_head_dim) for shape in shard_rows)
    assert sum(shape[0] for shape in shard_rows) == d.ple_rows
    WT.check_ngram_id_space(d, id_space)
    prefix = f"model.language_model.layers.{d.ple_layer}.ple.ple_embedding"
    vocab = id_space[f"{prefix}.ngram_heads_vocab_sizes"].clone()
    vocab[-1] += 2
    with pytest.raises(ValueError, match="are not the hash's"):
        WT.check_ngram_id_space(d, {**id_space, f"{prefix}.ngram_heads_vocab_sizes": vocab})


# ------------------------------------------------------------------ the built-in oracle --


def _reduced(text, vision):
    text, vision = copy.deepcopy(text), copy.deepcopy(vision)
    text.num_hidden_layers = _REDUCED_LAYERS
    text.layer_types = list(text.layer_types[:_REDUCED_LAYERS])
    vision.depth = _REDUCED_VISION_DEPTH
    return text, vision


_LAYER_KEY = re.compile(r"^model\.language_model\.layers\.(\d+)\.")
_BLOCK_KEY = re.compile(r"^model\.visual\.blocks\.(\d+)\.")


def _in_reduced(key: str) -> bool:
    if m := _LAYER_KEY.match(key):
        return int(m.group(1)) < _REDUCED_LAYERS
    if m := _BLOCK_KEY.match(key):
        return int(m.group(1)) < _REDUCED_VISION_DEPTH
    return True


def _builtin_model(checkpoint: Path):
    """The built-in composite model at the reduced depth, MTP on, its parameters allocated."""
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_qwen4_exp import Qwen4ExpForConditionalGeneration
    from tensorrt_llm.llmapi.llm_args import QSASparseAttentionConfig

    config = ModelConfig.from_pretrained(
        str(checkpoint),
        trust_remote_code=True,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        spec_config=_spec(True),
        sparse_attention_config=QSASparseAttentionConfig(),
        moe_backend="CUTLASS",
        attn_backend="TRTLLM",
        max_num_tokens=256,
        max_seq_len=512,
    )
    composite = config.pretrained_config
    composite.text_config, composite.vision_config = _reduced(
        composite.text_config, composite.vision_config
    )
    with torch.device("cuda"):
        return Qwen4ExpForConditionalGeneration(config)


def _builtin_roles(d, p: dict) -> dict:
    """Each parameter of the table (at `d`) -> the built-in model's tensor for its role.

    `p` holds the built-in model's parameters and buffers by name. The built-in packs some
    roles together: q|k|v, the GDN [q|k|v|z] and [b|a] projections, the shared expert's
    gate|up, a hyper-connection's down|inject (16-row aligned); its CUTLASS routed experts hold
    FC1 as `[up ; gate]` (`w3_w1`) and FC2 as stored.
    """
    lm = "llm.model"
    roles = {"embed": p[f"{lm}.embed_tokens.weight"], "lm_head.weight": p["llm.lm_head.weight"]}

    def mixer(key, b):
        roles[f"{key}_norm"] = p[f"{b}.hc_norm.weight"]
        roles[f"{key}_down"] = p[f"{b}.input_mix_weight_down.weight"]
        roles[f"{key}_up"] = p[f"{b}.input_mix_weight_up.weight"]

    def hyper_connections_and_moe(key, b):
        for hc, module in (("ahc", "attn_hyper_connection"), ("mhc", "mlp_hyper_connection")):
            packed = p[f"{b}.{module}.input_mix_weight_down_block_inject.weight"]
            roles[f"{key}{hc}_norm"] = p[f"{b}.{module}.hc_norm.weight"]
            roles[f"{key}{hc}_down"] = packed[: d.hc_lowrank]
            roles[f"{key}{hc}_inject"] = packed[d.hc_lowrank : d.hc_lowrank + d.hc_count]
            roles[f"{key}{hc}_up"] = p[f"{b}.{module}.input_mix_weight_up.weight"]
        m = f"{b}.mlp"
        up_gate = p[f"{m}.experts.backend.w3_w1_weight"]
        gate_up = p[f"{m}.shared_expert.gate_up_proj.weight"]
        roles[f"{key}router"] = p[f"{m}.gate.weight"]
        roles[f"{key}fc1_w"] = torch.cat((up_gate[:, d.moe_inter :], up_gate[:, : d.moe_inter]), 1)
        roles[f"{key}fc2_w"] = p[f"{m}.experts.backend.w2_weight"]
        roles[f"{key}sh_gate_w"] = gate_up[: d.shared_inter]
        roles[f"{key}sh_up_w"] = gate_up[d.shared_inter :]
        roles[f"{key}sh_down_w"] = p[f"{m}.shared_expert.down_proj.weight"]
        roles[f"{key}sh_logit_w"] = p[f"{m}.shared_expert_gate.weight"]

    def attention(key, b):
        a = f"{b}.self_attn"
        qkv = p[f"{a}.qkv_proj.weight"]
        q = 2 * d.q_width
        roles[f"{key}q_w"] = qkv[:q]
        roles[f"{key}k_w"] = qkv[q : q + d.kv_width]
        roles[f"{key}v_w"] = qkv[q + d.kv_width :]
        for role, name in (("o_w", "o_proj"), ("q_norm", "q_norm"), ("k_norm", "k_norm"),
                           ("idx_qk_w", "indexer.index_qk_proj"),
                           ("idx_qn", "indexer.q_layernorm"),
                           ("idx_kn", "indexer.k_layernorm")):  # fmt: skip
            roles[f"{key}{role}"] = p[f"{a}.{name}.weight"]

    def gated_delta_net(key, b):
        g = f"{b}.linear_attn"
        qkvz, ba = p[f"{g}.in_proj_qkvz.weight"], p[f"{g}.in_proj_ba.weight"]
        roles[f"{key}qkv_w"] = qkvz[: d.conv_dim]
        roles[f"{key}z_w"] = qkvz[d.conv_dim :]
        roles[f"{key}b_w"] = ba[: d.num_v_heads]
        roles[f"{key}a_w"] = ba[d.num_v_heads :]
        roles[f"{key}conv_w"] = p[f"{g}.conv1d.weight"].unsqueeze(1)
        roles[f"{key}A_log"] = p[f"{g}.A_log"]
        roles[f"{key}dt_bias"] = p[f"{g}.dt_bias"]
        roles[f"{key}gnorm"] = p[f"{g}.norm.weight"]
        roles[f"{key}out_w"] = p[f"{g}.out_proj.weight"]

    mixer("fhc", f"{lm}.hyper_connection_mixer")
    for i in range(d.num_layers):
        hyper_connections_and_moe(f"l{i}_", f"{lm}.layers.{i}")
        (attention if d.is_attn[i] else gated_delta_net)(f"l{i}_", f"{lm}.layers.{i}")

    ple = f"{lm}.layers.{d.ple_layer}.ple"
    for role, name in (("ple_key_w", "key_proj.weight"), ("ple_val_w", "value_proj.weight"),
                       ("ple_nk", "norm_key.weight"), ("ple_nq", "norm_query.weight"),
                       ("ple_nc", "norm_conv.weight"), ("ple_conv_w", "conv1d.weight"),
                       ("ple_mult", "ple_embedding.layer_multipliers"),
                       ("ple_vocab", "ple_embedding.ngram_heads_vocab_sizes"),
                       ("ple_offs", "ple_embedding.ngram_heads_offsets"),
                       ("ple_table", "ple_embedding.ngram_embedding.weight")):  # fmt: skip
        roles[role] = p[f"{ple}.{name}"]

    if d.mtp_enabled:
        key, b = f"l{d.mtp_layer}_mtp_", f"{lm}.layers.{d.mtp_layer}"
        hyper_connections_and_moe(key, b)
        attention(key, b)
        for role, name in (("pre_e_norm", "pre_fc_norm_embedding"),
                           ("pre_h_norm", "pre_fc_norm_hidden"),
                           ("fc_e", "fc_embedding"), ("fc_h", "fc_hidden")):  # fmt: skip
            roles[f"{key}{role}"] = p[f"{b}.{name}.weight"]
        mixer(f"{key}fhc", f"{b}.shared_head.hyper_connection_mixer")

    v = "mm_encoder.visual"
    for role, name in (("vis_patch_w", "patch_embed.proj.weight"),
                       ("vis_patch_b", "patch_embed.proj.bias"), ("vis_pos", "pos_embed.weight"),
                       ("vis_m_n_w", "merger.norm.weight"), ("vis_m_n_b", "merger.norm.bias"),
                       ("vis_m_fc1_w", "merger.linear_fc1.weight"),
                       ("vis_m_fc1_b", "merger.linear_fc1.bias"),
                       ("vis_m_fc2_w", "merger.linear_fc2.weight"),
                       ("vis_m_fc2_b", "merger.linear_fc2.bias")):  # fmt: skip
        roles[role] = p[f"{v}.{name}"]
    for j in range(d.v_depth):
        for role, name in (("n1", "norm1"), ("n2", "norm2"), ("qkv", "attn.qkv_proj"),
                           ("proj", "attn.o_proj"), ("fc1", "mlp.up_proj"),
                           ("fc2", "mlp.down_proj")):  # fmt: skip
            roles[f"l{j}_vis_{role}_w"] = p[f"{v}.blocks.{j}.{name}.weight"]
            roles[f"l{j}_vis_{role}_b"] = p[f"{v}.blocks.{j}.{name}.bias"]
    return roles


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_values_are_the_builtin_loaders(checkpoint, index, configs):
    """`load` and the built-in loader read the same checkpoint tensors (layers 0-2 Gated
    DeltaNet with PLE on layer 1, layer 3 gated attention, the MTP layer, vision block 0, and
    every tensor outside the trunk and the tower's blocks); every parameter `load` fills,
    lm_head included, equals the built-in model's tensor for its role, bit for bit."""
    from safetensors import safe_open

    from tensorrt_llm._torch.models.checkpoints.hf.qwen4_exp_weight_mapper import (
        Qwen4ExpHfWeightMapper,
    )

    # An engine built earlier in this process (the directory runs in one pytest process) leaves
    # PyTorch's per-process memory fraction at what it gave the KV cache; this test holds two
    # copies of the reduced model's tensors, the 41 GB PLE table among them.
    torch.cuda.set_per_process_memory_fraction(1.0)
    keys = sorted(k for k in index if _in_reduced(k))
    handles = {f: safe_open(str(checkpoint / f), framework="pt") for f in {index[k] for k in keys}}
    lazy = {k: handles[index[k]].get_slice(k) for k in keys}

    text, vision = _reduced(*configs)
    ours = _stub_model(text, vision, True, "cuda")
    WT.MODEL_WEIGHTS.load(ours, lazy)
    d = WT.MODEL_WEIGHTS.dims(ours.model)
    assert d.mtp_layer == _REDUCED_LAYERS and d.v_depth == _REDUCED_VISION_DEPTH

    builtin = _builtin_model(checkpoint)
    mapper = Qwen4ExpHfWeightMapper()
    mapper.init_model_and_config(builtin.llm, builtin.llm.model_config)
    builtin.load_weights({k: v[:] for k, v in lazy.items()}, mapper)
    torch.cuda.synchronize()
    tensors = {**dict(builtin.named_parameters()), **dict(builtin.named_buffers())}
    roles = _builtin_roles(d, tensors)

    filled = {**dict(ours.model.w), "lm_head.weight": ours.lm_head.weight}
    assert roles.keys() == filled.keys(), sorted(roles.keys() ^ filled.keys())
    # Two allocations nobody wrote can both read as zeros: every role holds data.
    empty = sorted(key for key, param in filled.items() if not param.any())
    assert not empty, f"parameters left all zero: {empty}"
    differ = [
        key
        for key, param in filled.items()
        if (param.shape, param.dtype) != (roles[key].shape, roles[key].dtype)
        or not torch.equal(param, roles[key])
    ]
    assert not differ, f"parameters that differ from the built-in's: {differ}"
