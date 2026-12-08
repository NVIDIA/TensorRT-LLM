# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the unified Mapping-driven weight table of
`mistral_large_4_nvfp4__sm_10x__default`.

Covers all five 4-rank layouts without touching a GPU:
* `tp4` (`tp=4, moe_tp=4, moe_ep=1, attn_dp=False`)
* `tep4` (`tp=4, moe_tp=1, moe_ep=4, attn_dp=False`)
* `dep4` (`tp=4, moe_tp=1, moe_ep=4, attn_dp=True, lm_head_tp_in_adp=False`)
* `dep4_lm_head_tp` (`tp=4, moe_tp=1, moe_ep=4, attn_dp=True, lm_head_tp_in_adp=True`)
* `tp4_moetp2_ep2` (`tp=4, moe_tp=2, moe_ep=2, attn_dp=False`)

Checks:
* per-rank declared shapes, dtypes, layer sets and alignment at full checkpoint geometry
  (including 32-row shuffle and 128x4 scale swizzle dimensions at `moe_inter` = 6144, 3072,
  1536, and no vision / draft parameters declared even when `vision_config` / `spec_config`
  are present on the config);
* manifests, expert-window x width-slice tiling across all 4 ranks, and `lm_head_shard`
  matching `LMHead.__init__` (including direct checks against real `LMHead` instances);
* full-checkpoint key coverage (`expected_unconsumed`) against the checkpoint's real key
  schema (vision, DSpark draft, off-rank experts);
* scaled-down synthetic CPU loads verified bit-for-bit on every rank for all five layouts,
  including FP8 packed UE8M0 scale operands, `wkv_b` regroup, FC1/FC2 runner layouts,
  idempotency across repeated `load` calls, per-shard streaming (`load` and `load_checkpoint`
  with and without `consolidated.safetensors.index.json`), page-cache drops, and refusal of
  missing keys, unknown keys, non-UE8M0 scales, and inconsistent per-tensor NVFP4 scalars.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from tensorrt_llm._torch.modeling_v2.models.mistral_large4 import weight_table as WT
from tensorrt_llm._torch.modules.embedding import LMHead
from tensorrt_llm._torch.modules.linear import TensorParallelMode
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.quantization.utils.fp8_utils import (
    check_sf_layout,
    inverse_transform_sf,
    transform_sf_into_required_layout,
)

pytestmark = pytest.mark.cpu_only

# Load weights.py directly if __init__.py has not been committed on this branch yet, while still
# resolving relative `..weight_table` imports through the parent package.
_WEIGHTS_MODULE = (
    "tensorrt_llm._torch.modeling_v2.models.mistral_large4."
    "mistral_large_4_nvfp4__sm_10x__default.weights"
)
try:
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_10x__default import (  # noqa: E501
        weights as W,
    )
except ImportError:
    _repo = Path(__file__).resolve().parents[6]
    _path = (
        _repo
        / "tensorrt_llm/_torch/modeling_v2/models/mistral_large4/"
        "mistral_large_4_nvfp4__sm_10x__default/weights.py"
    )
    _spec = importlib.util.spec_from_file_location(_WEIGHTS_MODULE, _path)
    assert _spec is not None and _spec.loader is not None
    W = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(W)


_WORLD = 4
_GPUS_PER_NODE = 4
_LAYERS = 72
_EXPERTS = 128

_LAYOUTS: dict[str, dict] = {
    "tp4": dict(
        world_size=_WORLD,
        gpus_per_node=_GPUS_PER_NODE,
        tp_size=_WORLD,
        moe_tp_size=4,
        moe_ep_size=1,
        enable_attention_dp=False,
        enable_lm_head_tp_in_adp=False,
    ),
    "tep4": dict(
        world_size=_WORLD,
        gpus_per_node=_GPUS_PER_NODE,
        tp_size=_WORLD,
        moe_tp_size=1,
        moe_ep_size=4,
        enable_attention_dp=False,
        enable_lm_head_tp_in_adp=False,
    ),
    "dep4": dict(
        world_size=_WORLD,
        gpus_per_node=_GPUS_PER_NODE,
        tp_size=_WORLD,
        moe_tp_size=1,
        moe_ep_size=4,
        enable_attention_dp=True,
        enable_lm_head_tp_in_adp=False,
    ),
    "dep4_lm_head_tp": dict(
        world_size=_WORLD,
        gpus_per_node=_GPUS_PER_NODE,
        tp_size=_WORLD,
        moe_tp_size=1,
        moe_ep_size=4,
        enable_attention_dp=True,
        enable_lm_head_tp_in_adp=True,
    ),
    "tp4_moetp2_ep2": dict(
        world_size=_WORLD,
        gpus_per_node=_GPUS_PER_NODE,
        tp_size=_WORLD,
        moe_tp_size=2,
        moe_ep_size=2,
        enable_attention_dp=False,
        enable_lm_head_tp_in_adp=False,
    ),
}

_ALL_LAYOUT_NAMES = tuple(_LAYOUTS.keys())
_EACH_LAYOUT = pytest.mark.parametrize("layout", _ALL_LAYOUT_NAMES)
_EACH_LAYOUT_RANK = pytest.mark.parametrize(
    "layout, rank",
    [(name, r) for name in _ALL_LAYOUT_NAMES for r in range(_WORLD)],
    ids=[f"{name}-rank{r}" for name in _ALL_LAYOUT_NAMES for r in range(_WORLD)],
)

_CONFIG = dict(
    num_hidden_layers=_LAYERS,
    hidden_size=6144,
    num_attention_heads=64,
    qk_nope_head_dim=64,
    qk_rope_head_dim=64,
    v_head_dim=128,
    kv_lora_rank=512,
    nope_layer_flags=[i % 4 == 3 for i in range(_LAYERS)],
    kv_source_layers=[35 if i >= 39 and i % 4 == 3 else i for i in range(_LAYERS)],
    index_sharing=["shared" if i >= 17 and (i - 17) % 4 < 2 else "full" for i in range(_LAYERS)],
    index_n_heads=32,
    index_head_dim=128,
    first_k_dense_replace=1,
    n_routed_experts=_EXPERTS,
    moe_intermediate_size=6144,
    n_shared_experts=1,
    intermediate_size=24576,
    vocab_size=204800,
)

_VISION_CONFIG = SimpleNamespace(
    num_hidden_layers=30,
    hidden_size=2048,
    num_attention_heads=16,
    intermediate_size=6144,
    num_channels=3,
    patch_size=14,
    spatial_merge_size=2,
    rope_theta=10000.0,
    image_token_id=10,
)

_EXPERT_PARAMS = ("fc1_w", "fc1_s", "fc2_w", "fc2_s", "isc1", "isc2", "ws2_13", "ws2_2")
_EXPERT_SUFFIXES = {
    f"{proj}.{s}"
    for proj in ("w1", "w2", "w3")
    for s in ("weight", "weight_scale", "weight_scale_2", "input_scale")
}


@pytest.fixture(autouse=True)
def _no_device_memory():
    """Nothing in these CPU tests allocates GPU memory."""
    yield
    if torch.cuda.is_initialized():
        assert torch.cuda.memory_reserved() == 0, "CPU weight test allocated GPU memory"


def _mapping(layout: str, rank: int) -> Mapping:
    return Mapping(rank=rank, **_LAYOUTS[layout])


def _core(config: dict, layout: str, rank: int, spec_config=None) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(
            pretrained_config=SimpleNamespace(**config),
            mapping=_mapping(layout, rank),
            torch_dtype=torch.bfloat16,
            spec_config=spec_config,
        )
    )


class _Core(nn.Module):
    def __init__(self, config: dict, layout: str, rank: int, device: str):
        super().__init__()
        self.model_config = _core(config, layout, rank).model_config
        with torch.device(device):
            self.w = W.MODEL_WEIGHTS.declare(W.MODEL_WEIGHTS.dims(self))


class _Shell(nn.Module):
    """Causal-LM shell whose `lm_head` shape matches real `LMHead.__init__`."""

    def __init__(
        self,
        config: dict,
        layout: str,
        rank: int,
        device: str,
        lm_rows: int | None = None,
    ):
        super().__init__()
        self.model = _Core(config, layout, rank, device)
        mapping = self.model.model_config.mapping
        if lm_rows is None:
            # LMHead.__init__ forces tensor_parallel_mode=None under attention DP regardless of
            # enable_lm_head_tp_in_adp, keeping full [vocab, hidden] weights on every rank.
            replicated = mapping.enable_attention_dp
            lm_rows = config["vocab_size"] if replicated else config["vocab_size"] // mapping.tp_size
        self.lm_head = nn.Module()
        self.lm_head.weight = nn.Parameter(
            torch.empty(lm_rows, config["hidden_size"], dtype=torch.bfloat16, device=device),
            requires_grad=False,
        )


def _role(key: str) -> str:
    head, _, rest = key.partition("_")
    return rest if head[:1] == "l" and head[1:].isdigit() else key


def _layers_of(declared, name: str) -> dict[int, tuple]:
    out = {}
    for key, param in declared.items():
        head, _, rest = key.partition("_")
        if head.startswith("l") and head[1:].isdigit() and rest == name:
            out[int(head[1:])] = tuple(param.shape)
    return out


def _is_expert(key: str) -> bool:
    return ".experts." in key


def _is_expert_scalar(key: str) -> bool:
    return _is_expert(key) and key.endswith((".weight_scale_2", ".input_scale"))


def _is_vision(key: str) -> bool:
    return key.startswith(WT.VISION_PREFIXES)


def _is_draft(key: str) -> bool:
    return key.startswith("mtp_dspark.")


def _expert_of(key: str) -> tuple[int, int, str]:
    parts = key.split(".")
    assert parts[0] == "layers" and parts[2] == "experts", key
    return int(parts[1]), int(parts[3]), ".".join(parts[4:])


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8) if t.element_size() == 1 else t


def _grid(s: torch.Tensor) -> torch.Tensor:
    return s.reshape(s.shape[0], s.shape[2])


def _packed(grid: torch.Tensor) -> torch.Tensor:
    n_blk, k_blk = grid.shape
    words = -(-k_blk // 4)
    exps = torch.zeros(n_blk, 4 * words, dtype=torch.int64)
    exps[:, :k_blk] = (grid.contiguous().view(torch.int32).to(torch.int64) >> 23) & 0xFF
    packed = exps[:, 0::4] | exps[:, 1::4] << 8 | exps[:, 2::4] << 16 | exps[:, 3::4] << 24
    packed = torch.where(packed >= 2**31, packed - 2**32, packed).to(torch.int32)
    return packed.repeat_interleave(128, dim=0).t().contiguous()


def _decode_sf(storage: torch.Tensor, n: int, k_blocks: int) -> torch.Tensor:
    words = storage.t().contiguous()
    out = torch.empty(n, k_blocks, dtype=torch.float32)
    for kb in range(k_blocks):
        byte = (words[:, kb // 4] >> (8 * (kb % 4))) & 0xFF
        out[:, kb] = torch.exp2(byte.float() - 127)
    return out


def _runner_rows(n: int, interleave: bool) -> torch.Tensor:
    rows = []
    for r in range(n):
        b, within = divmod(r, 32)
        v, u = divmod(within, 8)
        j = 32 * b + 4 * u + v
        rows.append((j // 2 if j % 2 == 0 else n // 2 + j // 2) if interleave else j)
    return torch.tensor(rows)


def _swizzle_offsets(m: int, c: int) -> torch.Tensor:
    r = torch.arange(m).view(-1, 1)
    k = torch.arange(c).view(1, -1)
    return (r // 128) * 128 * c + (k // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + k % 4


def _swizzled(s: torch.Tensor) -> torch.Tensor:
    m, c = s.shape
    out = torch.empty(m * c, dtype=torch.uint8)
    out[_swizzle_offsets(m, c).reshape(-1)] = s.reshape(-1)
    return out.view(m, c)


def _unswizzled(s: torch.Tensor) -> torch.Tensor:
    m, c = s.shape
    return s.reshape(-1)[_swizzle_offsets(m, c)]


# --------------------------------------------------------------------- full-config geometry


_EXPECTED_AT = {
    "tp4": SimpleNamespace(
        heads=16,
        dense=6144,
        shared=1536,
        local_experts=128,
        moe_inter=1536,
        lm_rows=51200,
    ),
    "tep4": SimpleNamespace(
        heads=16,
        dense=6144,
        shared=1536,
        local_experts=32,
        moe_inter=6144,
        lm_rows=51200,
    ),
    "dep4": SimpleNamespace(
        heads=64,
        dense=24576,
        shared=6144,
        local_experts=32,
        moe_inter=6144,
        lm_rows=204800,
    ),
    "dep4_lm_head_tp": SimpleNamespace(
        heads=64,
        dense=24576,
        shared=6144,
        local_experts=32,
        moe_inter=6144,
        lm_rows=204800,
    ),
    "tp4_moetp2_ep2": SimpleNamespace(
        heads=16,
        dense=6144,
        shared=1536,
        local_experts=64,
        moe_inter=3072,
        lm_rows=51200,
    ),
}


@_EACH_LAYOUT
@pytest.mark.parametrize("rank", [0, 3])
def test_full_config_layer_sets_shapes_and_dtypes(layout: str, rank: int):
    """Verify every declared parameter's layer set, per-rank shape, dtype, and MoE runner
    alignment at the real Mistral-Large-4-1T-A52B-NVFP4 geometry across all five layouts."""
    at = _EXPECTED_AT[layout]
    # Include vision_config and a DSpark spec_config to verify neither declares weights.
    cfg = dict(_CONFIG, vision_config=_VISION_CONFIG)
    spec = SimpleNamespace(
        _draft_model_config={"n_layers": 3, "depth": 3, "dspark": {"markov_rank": 512}},
        target_layer_ids=[1, 18, 36, 54, 71],
    )
    core = _core(cfg, layout, rank, spec_config=spec)
    d = W.MODEL_WEIGHTS.dims(core)
    assert (d.heads, d.dense_inter, d.shared_inter, d.local_experts, d.moe_inter) == (
        at.heads,
        at.dense,
        at.shared,
        at.local_experts,
        at.moe_inter,
    )
    with torch.device("meta"):
        declared = W.MODEL_WEIGHTS.declare(d)

    nope = {i for i in range(_LAYERS) if i % 4 == 3}
    sharers = {i for i in range(39, _LAYERS, 4)}
    full = {i for i in range(_LAYERS) if i < 17 or (i - 17) % 4 >= 2}
    moe = range(1, _LAYERS)
    every = range(_LAYERS)

    expect = {
        "attn_norm": {i: (6144,) for i in every},
        "wq": {i: (at.heads * 128, 6144) for i in every},
        "wq_s": {i: (12, at.heads * 128) for i in every},
        "ssmax_s": {i: (at.heads,) for i in every},
        "ssmax_b": {i: (at.heads,) for i in every},
        "wkv_a": {i: (512 if i in nope else 576, 6144) for i in every if i not in sharers},
        "kv_a_norm": {i: (512,) for i in every if i not in sharers},
        "wkv_b": {
            i: (at.heads * (256 if i in nope else 192), 512) for i in every
        },
        "wo": {i: (6144, at.heads * 128) for i in every},
        "wo_s": {i: (WT.sf_words(at.heads * 128), 6144) for i in every},
        "ffn_norm": {i: (6144,) for i in every},
        "ix_q_norm_w": {i: (6144,) for i in full},
        "ix_q_norm_b": {i: (6144,) for i in full},
        "ix_wq_b": {i: (4096, 6144) for i in full},
        "ix_wq_b_s": {i: (12, 4096) for i in full},
        "ix_wk_wp": {i: (160, 6144) for i in full},
        "ix_k_norm_w": {i: (128,) for i in full},
        "ix_k_norm_b": {i: (128,) for i in full},
        "ix_ssmax_s": {i: (32,) for i in full},
        "ix_ssmax_b": {i: (32,) for i in full},
        "mlp_gu": {i: (2 * (at.dense if i == 0 else at.shared), 6144) for i in every},
        "mlp_gu_s": {i: (12, 2 * (at.dense if i == 0 else at.shared)) for i in every},
        "mlp_dn": {i: (6144, at.dense if i == 0 else at.shared) for i in every},
        "mlp_dn_s": {
            i: (WT.sf_words(at.dense if i == 0 else at.shared), 6144) for i in every
        },
        "router": {i: (128, 6144) for i in moe},
        "fc1_w": {i: (at.local_experts, 2 * at.moe_inter, 3072) for i in moe},
        "fc1_s": {i: (at.local_experts, 2 * at.moe_inter, 384) for i in moe},
        "fc2_w": {i: (at.local_experts, 6144, at.moe_inter // 2) for i in moe},
        "fc2_s": {i: (at.local_experts, 6144, at.moe_inter // 16) for i in moe},
        "isc1": {i: (1,) for i in moe},
        "isc2": {i: (1,) for i in moe},
        "ws2_13": {i: (at.local_experts,) for i in moe},
        "ws2_2": {i: (at.local_experts,) for i in moe},
    }
    for name, want in expect.items():
        assert _layers_of(declared, name) == want, (layout, name)
    per_layer = {k for k in declared if k.startswith("l") and k.split("_")[0][1:].isdigit()}
    assert len(per_layer) == sum(len(v) for v in expect.values())
    # No vision or draft parameters declared.
    assert not any(k.startswith(("vis_", "v", "draft_")) or "_draft_" in k for k in declared)
    assert {k: tuple(v.shape) for k, v in declared.items() if k not in per_layer} == {
        "final_norm": (6144,),
        "embed": (204800, 6144),
        "lerope_alpha": (32,),
    }
    dtypes = {_role(k): v.dtype for k, v in declared.items()}
    assert dtypes["wq"] == dtypes["mlp_dn"] == dtypes["ix_wq_b"] == torch.float8_e4m3fn
    assert dtypes["wq_s"] == dtypes["mlp_gu_s"] == dtypes["ix_wq_b_s"] == torch.int32
    assert dtypes["fc1_w"] == dtypes["fc2_w"] == torch.uint8
    assert dtypes["fc1_s"] == dtypes["fc2_s"] == torch.float8_e4m3fn
    assert dtypes["isc1"] == dtypes["isc2"] == dtypes["ws2_13"] == dtypes["ws2_2"] == torch.float32
    assert dtypes["ix_k_norm_w"] == dtypes["lerope_alpha"] == torch.float32
    assert dtypes["wkv_b"] == dtypes["router"] == dtypes["embed"] == torch.bfloat16


@pytest.mark.parametrize("moe_inter", [6144, 3072, 1536])
def test_nvfp4_runner_alignment_and_layout_on_meta(moe_inter: int):
    """At `moe_inter` = 6144 (ep4), 3072 (tp2 x ep2), and 1536 (tp4), FC1 and FC2 codes and
    scales satisfy the 32-row shuffle and 128x4 swizzle divisibility without padding, and the
    layout functions succeed on meta tensors of exact full-checkpoint shapes."""
    hidden = 6144
    fc1_rows = 2 * moe_inter
    fc1_sc_cols = hidden // WT.NVFP4_BLOCK
    fc2_sc_cols = moe_inter // WT.NVFP4_BLOCK

    assert fc1_rows % WT.SHUFFLE_ROWS == 0 and fc1_rows % WT.SWIZZLE_ROWS == 0
    assert hidden % WT.SHUFFLE_ROWS == 0 and hidden % WT.SWIZZLE_ROWS == 0
    assert fc1_sc_cols % WT.SWIZZLE_COLS == 0
    assert fc2_sc_cols % WT.SWIZZLE_COLS == 0

    with torch.device("meta"):
        assert WT.fc1_codes(torch.empty(fc1_rows, hidden // 2, dtype=torch.uint8)).shape == (
            fc1_rows,
            hidden // 2,
        )
        assert WT.fc1_scales(
            torch.empty(fc1_rows, fc1_sc_cols, dtype=torch.float8_e4m3fn)
        ).shape == (fc1_rows, fc1_sc_cols)
        assert WT.fc2_codes(torch.empty(hidden, moe_inter // 2, dtype=torch.uint8)).shape == (
            hidden,
            moe_inter // 2,
        )
        assert WT.fc2_scales(
            torch.empty(hidden, fc2_sc_cols, dtype=torch.float8_e4m3fn)
        ).shape == (hidden, fc2_sc_cols)


@_EACH_LAYOUT
def test_manifest_declaration_agreement_and_expert_partition(layout: str):
    """Manifest and declaration agree on every rank; across all 4 ranks the `(expert, width_slice)`
    pairs tile every MoE layer's 128 experts x `moe_tp_size` width slices exactly once."""
    seen_pairs: list[tuple[int, int, int]] = []
    moe_tp = _LAYOUTS[layout]["moe_tp_size"]
    moe_ep = _LAYOUTS[layout]["moe_ep_size"]
    local_e = _EXPERTS // moe_ep
    for rank in range(_WORLD):
        core = _core(_CONFIG, layout, rank)
        d = W.MODEL_WEIGHTS.dims(core)
        manifest = W.MODEL_WEIGHTS.manifest(core)
        with torch.device("meta"):
            declared = W.MODEL_WEIGHTS.declare(d)
        assert set(manifest) == set(declared)
        assert all(manifest.values())

        lo = local_e * d.moe_ep_rank
        hi = lo + local_e
        assert (d.local_experts, d.expert_offset) == (local_e, lo)
        experts: dict[tuple[int, int], set[str]] = {}
        for key, sources in manifest.items():
            for ckpt, index, *_ in sources:
                keys = WT._keys(ckpt)
                if not any(_is_expert(k) for k in keys):
                    continue
                assert all(_is_expert(k) for k in keys), (key, ckpt)
                param = _role(key)
                assert param in _EXPERT_PARAMS, key
                for k in keys:
                    layer, e, suffix = _expert_of(k)
                    assert lo <= e < hi, (layout, rank, key, k)
                    assert key == f"l{layer}_{param}", (key, k)
                    if param in ("isc1", "isc2"):
                        assert index == (0,), (key, index)
                    else:
                        assert index[0] == e - lo, (key, k, index)
                    experts.setdefault((layer, e), set()).add(suffix)
        assert set(experts) == {(i, e) for i in range(1, _LAYERS) for e in range(lo, hi)}
        assert all(v == _EXPERT_SUFFIXES for v in experts.values())
        for layer, e in experts:
            seen_pairs.append((layer, e, d.moe_tp_rank))

    assert sorted(seen_pairs) == [
        (i, e, mtp) for i in range(1, _LAYERS) for e in range(_EXPERTS) for mtp in range(moe_tp)
    ]


@_EACH_LAYOUT
def test_lm_head_shard_matches_causal_lm_layout(layout: str):
    """`lm_head_shard` returns `None` under attention DP (both `dep4` and `dep4_lm_head_tp`),
    and the rank's exact vocab slice under attention TP — matching a real `LMHead` instance
    constructed as `DecoderModelForCausalLM.__init__` builds it."""
    at = _EXPECTED_AT[layout]
    vocab = _CONFIG["vocab_size"]
    hidden = _CONFIG["hidden_size"]
    attn_dp = _LAYOUTS[layout]["enable_attention_dp"]
    dummy_lm = torch.arange(vocab)[:, None].expand(vocab, 4)
    shards = []
    for rank in range(_WORLD):
        core = _core(_CONFIG, layout, rank)
        mapping = core.model_config.mapping
        d = W.MODEL_WEIGHTS.dims(core)
        shard_fn = W.MODEL_WEIGHTS.lm_head_shard(d)
        # Construct a real LMHead on meta device the same way DecoderModelForCausalLM.__init__
        # builds it (passing TensorParallelMode.COLUMN for dep4_lm_head_tp, which LMHead.__init__
        # clears to None under attention DP).
        with torch.device("meta"):
            if mapping.enable_attention_dp and not mapping.enable_lm_head_tp_in_adp:
                real_lm_head = LMHead(vocab, hidden, dtype=torch.bfloat16)
            else:
                real_lm_head = LMHead(
                    vocab,
                    hidden,
                    dtype=torch.bfloat16,
                    mapping=mapping,
                    tensor_parallel_mode=TensorParallelMode.COLUMN,
                    gather_output=True,
                    reduce_output=False,
                )
        assert tuple(real_lm_head.weight.shape) == (at.lm_rows, hidden), (layout, rank)
        if attn_dp:
            assert shard_fn is None
            got = dummy_lm
            assert real_lm_head.enable_lm_head_tp_in_adp is bool(mapping.enable_lm_head_tp_in_adp)
        else:
            assert shard_fn is not None
            got = shard_fn(dummy_lm)
            assert got.shape == (at.lm_rows, 4)
            assert torch.equal(got[:, 0], torch.arange(rank * at.lm_rows, (rank + 1) * at.lm_rows))
        assert got.shape[0] == real_lm_head.weight.shape[0]
        shards.append(got[:, 0])
    if not attn_dp:
        assert torch.equal(torch.cat(shards), torch.arange(vocab))


@_EACH_LAYOUT
def test_expected_unconsumed_covers_vision_dspark_and_off_rank_experts(layout: str):
    """Dry-run against the real checkpoint's key schema (or real index if mounted): every key is
    either consumed by the manifest + `output.weight` or declared in `expected_unconsumed`."""
    ckpt_index = Path(
        "/lustre/fsw/portfolios/coreai/projects/coreai_tensorrt_ci/llm-models/"
        "Mistral-Large-4-1T-A52B-NVFP4/consolidated.safetensors.index.json"
    )
    if ckpt_index.is_file():
        all_keys = set(json.loads(ckpt_index.read_text())["weight_map"].keys())
    else:
        # Synthetic mirror of all key categories when the checkpoint is unavailable.
        all_keys = {
            "tok_embeddings.weight",
            "norm.weight",
            "output.weight",
            "lerope.alpha",
            "vision_encoder.patch_conv.weight",
            "vision_encoder.ln_pre.weight",
            "patch_merger.merging_layer.weight",
            "pre_mm_projector_norm.weight",
            "vision_language_adapter.w_in.weight",
            "vision_language_adapter.w_out.weight",
            "mtp_dspark.backbone.final_norm.weight",
        }
        core0 = _core(_CONFIG, "tp4", 0)
        for sources in W.MODEL_WEIGHTS.manifest(core0).values():
            for ckpt, *_ in sources:
                all_keys.update(WT._keys(ckpt))
    weights_stub = dict.fromkeys(all_keys)
    for rank in (0, _WORLD - 1):
        core = _core(_CONFIG, layout, rank)
        manifest = W.MODEL_WEIGHTS.manifest(core)
        consumed = {"output.weight"}
        for sources in manifest.values():
            for ckpt, *_ in sources:
                consumed.update(WT._keys(ckpt))
        leftover = all_keys - consumed
        expected = W.MODEL_WEIGHTS.expected_unconsumed(core, weights_stub)
        assert leftover == set(expected), (
            layout,
            rank,
            sorted(leftover - set(expected))[:8],
            sorted(set(expected) - leftover)[:8],
        )
        # Vision and DSpark keys are always in expected_unconsumed and never in consumed.
        vision_keys = {k for k in all_keys if _is_vision(k)}
        draft_keys = {k for k in all_keys if _is_draft(k)}
        assert vision_keys and vision_keys <= set(expected) and not (vision_keys & consumed)
        assert draft_keys and draft_keys <= set(expected) and not (draft_keys & consumed)


# --------------------------------------------------------------------- scaled-down CPU loads

_TINY_LAYERS = 8
#: Scaled-down config exercising every structural feature across all 5 layouts:
#: - 8 layers: dense layer 0, RoPE and NoPE (3, 7), KV sharer (7 -> 3), shared indexers (2, 5, 6)
#: - 8 heads -> 2/rank under attn TP, 8/rank under attn DP
#: - 8 experts -> 8/rank (tp4), 2/rank (tep4/dep4), 4/rank (tp4_moetp2_ep2)
#: - moe_intermediate_size 512 -> 512 (moe_tp=1), 256 (moe_tp=2), 128 (moe_tp=4):
#:   FC1 2*moe_inter in {1024, 512, 256} (all % 128 == 0); FC2 scale cols in {32, 16, 8} (all % 4 == 0).
_TINY = dict(
    num_hidden_layers=_TINY_LAYERS,
    hidden_size=256,
    num_attention_heads=8,
    qk_nope_head_dim=64,
    qk_rope_head_dim=64,
    v_head_dim=128,
    kv_lora_rank=128,
    nope_layer_flags=[i % 4 == 3 for i in range(_TINY_LAYERS)],
    kv_source_layers=[0, 1, 2, 3, 4, 5, 6, 3],
    index_sharing=["full", "full", "shared", "full", "full", "shared", "shared", "full"],
    index_n_heads=4,
    index_head_dim=128,
    first_k_dense_replace=1,
    n_routed_experts=8,
    moe_intermediate_size=512,
    n_shared_experts=1,
    intermediate_size=1024,
    vocab_size=512,
)


def _tiny_checkpoint(seed: int = 0) -> dict[str, torch.Tensor]:
    """Synthetic Mistral-native checkpoint at `_TINY`, including vision and DSpark draft tensors."""
    c = SimpleNamespace(**_TINY)
    g = torch.Generator().manual_seed(seed)
    bf16 = lambda *s: torch.randn(*s, generator=g).to(torch.bfloat16)  # noqa: E731
    scalar = lambda: torch.rand((), generator=g) * 1e-3 + 1e-5  # noqa: E731

    def fp8(name, n, k):
        codes = (torch.rand(n, k, generator=g) * 800 - 400).to(torch.float8_e4m3fn)
        exps = torch.randint(-15, -7, (n // 128, 1, k // 128, 1), generator=g).float()
        return {f"{name}.weight": codes, f"{name}.weight_scale": torch.exp2(exps)}

    def nvfp4(name, n, k, ws2, isc):
        codes = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=g)
        sf = (torch.rand(n, k // 16, generator=g) * 400 + 1).to(torch.float8_e4m3fn)
        return {
            f"{name}.weight": codes,
            f"{name}.weight_scale": sf,
            f"{name}.weight_scale_2": ws2.clone(),
            f"{name}.input_scale": isc.clone(),
        }

    h, qk = c.hidden_size, c.qk_nope_head_dim + c.qk_rope_head_dim
    ck: dict[str, torch.Tensor] = {
        "tok_embeddings.weight": bf16(c.vocab_size, h),
        "norm.weight": bf16(h),
        "output.weight": bf16(c.vocab_size, h),
        "lerope.alpha": bf16(c.qk_rope_head_dim // 2),
        # Vision encoder / projector keys (must be ignored without failing coverage).
        "vision_encoder.patch_conv.weight": bf16(16, 3, 2, 2),
        "vision_encoder.ln_pre.weight": bf16(16),
        "vision_encoder.transformer.layers.0.attention.wq.weight": bf16(16, 16),
        "pre_mm_projector_norm.weight": bf16(16),
        "patch_merger.merging_layer.weight": bf16(16, 64),
        "vision_language_adapter.w_in.weight": bf16(h, 16),
        "vision_language_adapter.w_out.weight": bf16(h, h),
        # DSpark draft keys (must be ignored without failing coverage).
        "mtp_dspark.backbone.final_norm.weight": bf16(32),
        "mtp_dspark.backbone.layers.0.attention.wq.weight": bf16(32, 64),
    }
    for i in range(c.num_hidden_layers):
        p = f"layers.{i}"
        nope = c.nope_layer_flags[i]
        ck[f"{p}.attention_norm.weight"] = bf16(h)
        ck[f"{p}.ffn_norm.weight"] = bf16(h)
        ck.update(fp8(f"{p}.attention.wq", c.num_attention_heads * qk, h))
        ck.update(fp8(f"{p}.attention.wo", h, c.num_attention_heads * c.v_head_dim))
        ck[f"{p}.attention.ssmax_scaling.s"] = bf16(c.num_attention_heads)
        ck[f"{p}.attention.ssmax_scaling.b"] = bf16(c.num_attention_heads)
        per_head = (qk if nope else c.qk_nope_head_dim) + c.v_head_dim
        ck[f"{p}.attention.wkv_b.weight"] = bf16(c.num_attention_heads * per_head, c.kv_lora_rank)
        if c.kv_source_layers[i] == i:
            lat = c.kv_lora_rank + (0 if nope else c.qk_rope_head_dim)
            ck[f"{p}.attention.wkv_a_with_mqa.weight"] = bf16(lat, h)
            ck[f"{p}.attention.kv_a_norm.weight"] = bf16(c.kv_lora_rank)
        if c.index_sharing[i] == "full":
            x = f"{p}.attention.indexer"
            ck.update(fp8(f"{x}.wq_b", c.index_n_heads * c.index_head_dim, h))
            ck[f"{x}.wk.weight"] = bf16(c.index_head_dim, h)
            ck[f"{x}.weights_proj.weight"] = bf16(c.index_n_heads, h)
            for norm, n in (("q_input_norm", h), ("k_norm", c.index_head_dim)):
                ck[f"{x}.{norm}.weight"] = bf16(n)
                ck[f"{x}.{norm}.bias"] = bf16(n)
            ck[f"{x}.ssmax_scaling.s"] = bf16(c.index_n_heads)
            ck[f"{x}.ssmax_scaling.b"] = bf16(c.index_n_heads)
        if i < c.first_k_dense_replace:
            for w, (n, k) in (("w1", (c.intermediate_size, h)), ("w3", (c.intermediate_size, h))):
                ck.update(fp8(f"{p}.feed_forward.{w}", n, k))
            ck.update(fp8(f"{p}.feed_forward.w2", h, c.intermediate_size))
            continue
        ck[f"{p}.gate.weight"] = bf16(c.n_routed_experts, h)
        inter = c.moe_intermediate_size
        m = f"{p}.shared_experts"
        ck.update(fp8(f"{m}.w1", inter, h))
        ck.update(fp8(f"{m}.w3", inter, h))
        ck.update(fp8(f"{m}.w2", h, inter))
        isc1, isc2 = scalar(), scalar()
        for e in range(c.n_routed_experts):
            m = f"{p}.experts.{e}"
            ws2_13 = scalar()
            ck.update(nvfp4(f"{m}.w1", inter, h, ws2_13, isc1))
            ck.update(nvfp4(f"{m}.w3", inter, h, ws2_13, isc1))
            ck.update(nvfp4(f"{m}.w2", h, inter, scalar(), isc2))
    return ck


def _expected(ck: dict[str, torch.Tensor], layout: str, rank: int) -> dict[str, torch.Tensor]:
    """Independent reference of every parameter on `(layout, rank)`."""
    c = SimpleNamespace(**_TINY)
    m = _mapping(layout, rank)
    attn_tp = 1 if m.enable_attention_dp else m.tp_size
    attn_rank = 0 if m.enable_attention_dp else m.tp_rank
    heads = c.num_attention_heads // attn_tp
    qk, v = c.qk_nope_head_dim + c.qk_rope_head_dim, c.v_head_dim
    local_e = c.n_routed_experts // m.moe_ep_size
    e_off = local_e * m.moe_ep_rank
    moe_inter = c.moe_intermediate_size // m.moe_tp_size
    moe_tp_r = m.moe_tp_rank
    out: dict[str, torch.Tensor] = {}

    def a_rows(t, n):
        return t[attn_rank * n : (attn_rank + 1) * n]

    def a_cols(t, n):
        return t[:, attn_rank * n : (attn_rank + 1) * n]

    def m_rows(t, n):
        return t[moe_tp_r * n : (moe_tp_r + 1) * n]

    def m_cols(t, n):
        return t[:, moe_tp_r * n : (moe_tp_r + 1) * n]

    for i in range(c.num_hidden_layers):
        p, q = f"layers.{i}", f"l{i}_"
        nope = qk if c.nope_layer_flags[i] else c.qk_nope_head_dim
        out[q + "attn_norm"] = ck[f"{p}.attention_norm.weight"]
        out[q + "ffn_norm"] = ck[f"{p}.ffn_norm.weight"]
        out[q + "wq"] = a_rows(ck[f"{p}.attention.wq.weight"], heads * qk)
        out[q + "wq_s"] = a_rows(_grid(ck[f"{p}.attention.wq.weight_scale"]), heads * qk // 128)
        out[q + "wo"] = a_cols(ck[f"{p}.attention.wo.weight"], heads * v)
        out[q + "wo_s"] = a_cols(_grid(ck[f"{p}.attention.wo.weight_scale"]), heads * v // 128)
        for s in ("s", "b"):
            out[q + f"ssmax_{s}"] = a_rows(ck[f"{p}.attention.ssmax_scaling.{s}"], heads)
        kvb = a_rows(ck[f"{p}.attention.wkv_b.weight"], heads * (nope + v))
        per_head = [kvb[h * (nope + v) : (h + 1) * (nope + v)] for h in range(heads)]
        out[q + "wkv_b"] = torch.cat([t[:nope] for t in per_head] + [t[nope:] for t in per_head])
        if c.kv_source_layers[i] == i:
            out[q + "wkv_a"] = ck[f"{p}.attention.wkv_a_with_mqa.weight"]
            out[q + "kv_a_norm"] = ck[f"{p}.attention.kv_a_norm.weight"]
        if c.index_sharing[i] == "full":
            x = f"{p}.attention.indexer"
            out[q + "ix_q_norm_w"] = ck[f"{x}.q_input_norm.weight"]
            out[q + "ix_q_norm_b"] = ck[f"{x}.q_input_norm.bias"]
            out[q + "ix_wq_b"] = ck[f"{x}.wq_b.weight"]
            out[q + "ix_wq_b_s"] = _grid(ck[f"{x}.wq_b.weight_scale"])
            out[q + "ix_wk_wp"] = torch.cat([ck[f"{x}.wk.weight"], ck[f"{x}.weights_proj.weight"]])
            out[q + "ix_k_norm_w"] = ck[f"{x}.k_norm.weight"].float()
            out[q + "ix_k_norm_b"] = ck[f"{x}.k_norm.bias"].float()
            out[q + "ix_ssmax_s"] = ck[f"{x}.ssmax_scaling.s"]
            out[q + "ix_ssmax_b"] = ck[f"{x}.ssmax_scaling.b"]
        if i < c.first_k_dense_replace:
            mod, inter = f"{p}.feed_forward", c.intermediate_size // attn_tp
        else:
            mod, inter = f"{p}.shared_experts", c.moe_intermediate_size // attn_tp
        out[q + "mlp_gu"] = torch.cat(
            [_bytes(a_rows(ck[f"{mod}.{w}.weight"], inter)) for w in ("w1", "w3")]
        )
        out[q + "mlp_gu_s"] = torch.cat(
            [a_rows(_grid(ck[f"{mod}.{w}.weight_scale"]), inter // 128) for w in ("w1", "w3")]
        )
        out[q + "mlp_dn"] = a_cols(ck[f"{mod}.w2.weight"], inter)
        out[q + "mlp_dn_s"] = a_cols(_grid(ck[f"{mod}.w2.weight_scale"]), inter // 128)
        if i < c.first_k_dense_replace:
            continue
        out[q + "router"] = ck[f"{p}.gate.weight"]
        experts = [f"{p}.experts.{e_off + s}" for s in range(local_e)]
        fc1 = _runner_rows(2 * moe_inter, True)
        fc2 = _runner_rows(c.hidden_size, False)

        def up_gate(e, suffix):
            return torch.cat(
                [_bytes(m_rows(ck[f"{e}.{w}.{suffix}"], moe_inter)) for w in ("w3", "w1")]
            )[fc1]

        def down(e, suffix, per_column):
            return _bytes(m_cols(ck[f"{e}.w2.{suffix}"], moe_inter // per_column))[fc2]

        out[q + "fc1_w"] = torch.stack([up_gate(e, "weight") for e in experts])
        out[q + "fc1_s"] = torch.stack([_swizzled(up_gate(e, "weight_scale")) for e in experts])
        out[q + "fc2_w"] = torch.stack([down(e, "weight", 2) for e in experts])
        out[q + "fc2_s"] = torch.stack([_swizzled(down(e, "weight_scale", 16)) for e in experts])
        out[q + "isc1"] = ck[f"{experts[0]}.w1.input_scale"].reshape(1)
        out[q + "isc2"] = ck[f"{experts[0]}.w2.input_scale"].reshape(1)
        out[q + "ws2_13"] = torch.stack([ck[f"{e}.w1.weight_scale_2"] for e in experts])
        out[q + "ws2_2"] = torch.stack([ck[f"{e}.w2.weight_scale_2"] for e in experts])
    out["final_norm"] = ck["norm.weight"]
    out["embed"] = ck["tok_embeddings.weight"]
    out["lerope_alpha"] = ck["lerope.alpha"].float()
    return out


@_EACH_LAYOUT_RANK
def test_tiny_load_values(layout: str, rank: int):
    """Every parameter and `lm_head` of every rank across all five layouts matches `_expected`
    bit-for-bit, including DeepGEMM FP8 packed UE8M0 scale storage and NVFP4 MoE layouts."""
    ck = _tiny_checkpoint()
    model = _Shell(_TINY, layout, rank, "cpu")
    W.MODEL_WEIGHTS.load(model, dict(ck))
    got = dict(model.model.w)
    want = _expected(ck, layout, rank)
    assert set(got) == set(want)
    for key, ref in want.items():
        param = got[key].data
        if key.endswith("_s") and param.dtype == torch.int32:
            n = param.shape[1]
            k = ref.shape[1] * 128
            operand = param.t()
            check_sf_layout(
                operand,
                mn=n,
                k=k,
                gran=(1, 128),
                num_groups=None,
                tma_stride_check=True,
                type_check=torch.int,
            )
            assert torch.equal(param, _packed(ref)), (layout, rank, key)
            assert torch.equal(
                _decode_sf(param, n, ref.shape[1]), ref.repeat_interleave(128, dim=0)
            ), (layout, rank, key)
            assert torch.equal(inverse_transform_sf(operand, mn=n, k=k), ref), (layout, rank, key)
            if key.endswith(("wq_s", "wo_s", "ix_wq_b_s", "mlp_dn_s")):
                engine = transform_sf_into_required_layout(
                    ref.contiguous(), mn=n, k=k, recipe=(1, 128, 128), is_sfa=False
                )
                assert torch.equal(engine, operand), (layout, rank, key)
            continue
        if ref.dtype == torch.uint8 and param.dtype == torch.float8_e4m3fn:
            assert key.endswith(("mlp_gu", "fc1_s", "fc2_s")), key
        else:
            assert param.dtype == ref.dtype, (key, param.dtype, ref.dtype)
        assert torch.equal(_bytes(param), _bytes(ref)), (layout, rank, key)

    mapping = model.model.model_config.mapping
    if mapping.enable_attention_dp:
        assert torch.equal(model.lm_head.weight.data, ck["output.weight"])
    else:
        lm_rows = _TINY["vocab_size"] // mapping.tp_size
        assert torch.equal(
            model.lm_head.weight.data,
            ck["output.weight"][mapping.tp_rank * lm_rows : (mapping.tp_rank + 1) * lm_rows],
        )


@_EACH_LAYOUT
def test_tiny_expert_halves_are_up_then_gate(layout: str):
    """Undo FC1's block shuffle and scale swizzle: even rows are `w3` (up) and odd rows `w1`
    (gate) for this rank's expert window and intermediate slice."""
    ck = _tiny_checkpoint()
    rank = 3
    model = _Shell(_TINY, layout, rank, "cpu")
    W.MODEL_WEIGHTS.load(model, dict(ck))
    d = W.MODEL_WEIGHTS.dims(model.model)
    w = model.model.w
    slot = 0
    global_e = d.expert_offset + slot
    mine = slice(d.moe_tp_rank * d.moe_inter, (d.moe_tp_rank + 1) * d.moe_inter)
    shuffled = _runner_rows(2 * d.moe_inter, False)
    unshuffle = torch.empty_like(shuffled)
    unshuffle[shuffled] = torch.arange(2 * d.moe_inter)
    codes = w["l4_fc1_w"][slot][unshuffle]
    assert torch.equal(codes[0::2], ck[f"layers.4.experts.{global_e}.w3.weight"][mine])
    assert torch.equal(codes[1::2], ck[f"layers.4.experts.{global_e}.w1.weight"][mine])
    scales = _unswizzled(_bytes(w["l4_fc1_s"][slot]))[unshuffle]
    assert torch.equal(scales[0::2], _bytes(ck[f"layers.4.experts.{global_e}.w3.weight_scale"][mine]))
    assert torch.equal(scales[1::2], _bytes(ck[f"layers.4.experts.{global_e}.w1.weight_scale"][mine]))


@_EACH_LAYOUT
def test_tiny_layout_is_applied_once_per_load(layout: str):
    """A second `load` into the same parameters produces identical bytes (not re-shuffled)."""
    ck = _tiny_checkpoint()
    model = _Shell(_TINY, layout, 2, "cpu")
    W.MODEL_WEIGHTS.load(model, dict(ck))
    first = {k: _bytes(v.data).clone() for k, v in model.model.w.items() if k.startswith("l5_fc")}
    W.MODEL_WEIGHTS.load(model, dict(ck))
    for key, value in first.items():
        assert torch.equal(_bytes(model.model.w[key].data), value), (layout, key)


def _write_shards(ck: dict[str, torch.Tensor], directory: Path, files: int = 3) -> None:
    from safetensors.torch import save_file

    names = [f"consolidated-{i + 1:05d}-of-{files:05d}.safetensors" for i in range(files)]
    weight_map = {key: names[i % files] for i, key in enumerate(sorted(ck))}
    for name in names:
        part = {k: v.contiguous() for k, v in ck.items() if weight_map[k] == name}
        save_file(part, str(directory / name))
    (directory / WT.SHARD_INDEX).write_text(json.dumps({"weight_map": weight_map}))


class _ReadLog:
    """`safe_open` spy recording every key, slice index and shape read."""

    def __init__(self, real):
        self.real, self.keys, self.reads = real, [], []

    def __call__(self, *args, **kwargs):
        log = self

        class Entry:
            def __init__(self, key, entry):
                self.key, self.entry = key, entry

            def __getitem__(self, index):
                out = self.entry[index]
                log.reads.append((self.key, index, tuple(out.shape)))
                return out

        class Handle:
            def __enter__(self):
                self.h = log.real(*args, **kwargs).__enter__()
                return self

            def __exit__(self, *exc):
                return self.h.__exit__(*exc)

            def get_slice(self, key):
                log.keys.append(key)
                return Entry(key, self.h.get_slice(key))

        return Handle()


@_EACH_LAYOUT
def test_tiny_load_streams_from_shard_files_and_skips_vision_draft_and_off_rank_experts(
    layout: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Streaming `load` reads each needed shard slice once from disk, never reads vision, DSpark
    draft, or off-rank expert codes/scales, slices experts by `moe_tp` when `moe_tp > 1`, drops
    page cache for every shard file, and matches the direct dict load bit-for-bit."""
    ck = _tiny_checkpoint()
    _write_shards(ck, tmp_path)
    rank = 3
    log = _ReadLog(WT.safe_open)
    dropped: list[Path] = []
    drop = WT._drop_page_cache
    monkeypatch.setattr(WT, "safe_open", log)
    monkeypatch.setattr(WT, "_drop_page_cache", lambda path: (dropped.append(path), drop(path)))

    streamed = _Shell(_TINY, layout, rank, "cpu")
    streamed.model.model_config.pretrained_config._name_or_path = str(tmp_path)
    W.MODEL_WEIGHTS.load(streamed, {k: torch.empty_like(v, device="meta") for k, v in ck.items()})
    monkeypatch.undo()

    direct = _Shell(_TINY, layout, rank, "cpu")
    W.MODEL_WEIGHTS.load(direct, dict(ck))
    got, want = dict(streamed.named_parameters()), dict(direct.named_parameters())
    assert set(got) == set(want)
    for key in want:
        assert torch.equal(_bytes(got[key].data), _bytes(want[key].data)), (layout, key)

    d = W.MODEL_WEIGHTS.dims(streamed.model)
    lo, hi = d.expert_offset, d.expert_offset + d.local_experts
    read = set(log.keys)
    assert len(read) == len(log.keys), "a checkpoint key was read more than once"
    assert not any(_is_vision(k) or _is_draft(k) for k in read)

    reads = {k: (idx, shape) for k, idx, shape in log.reads}
    for key in ck:
        if not _is_expert(key):
            continue
        _, e, _ = _expert_of(key)
        if _is_expert_scalar(key):
            assert key in reads and reads[key] == (Ellipsis, ()), key
        elif lo <= e < hi:
            idx, shape = reads[key]
            stored = tuple(ck[key].shape)
            if d.moe_tp_size == 1:
                assert idx == Ellipsis and shape == stored, (layout, key, idx, shape)
            elif ".w2." in key:
                width = d.moe_inter // (2 if key.endswith(".weight") else 16)
                assert idx == (
                    slice(None),
                    slice(d.moe_tp_rank * width, (d.moe_tp_rank + 1) * width),
                )
                assert shape == (stored[0], width)
            else:
                assert idx == slice(
                    d.moe_tp_rank * d.moe_inter, (d.moe_tp_rank + 1) * d.moe_inter
                )
                assert shape == (d.moe_inter, stored[1])
        else:
            assert key not in reads, (layout, key)
    assert sorted(p.name for p in dropped) == sorted(p.name for p in tmp_path.glob("*.safetensors"))


@_EACH_LAYOUT
@pytest.mark.parametrize("with_index", [True, False])
def test_tiny_load_checkpoint_reads_directory(layout: str, with_index: bool, tmp_path: Path):
    """`load_checkpoint` produces identical tensors to `load`, with or without the shard index."""
    ck = _tiny_checkpoint()
    _write_shards(ck, tmp_path)
    if not with_index:
        (tmp_path / WT.SHARD_INDEX).unlink()
    rank = 1
    loaded = _Shell(_TINY, layout, rank, "cpu")
    W.MODEL_WEIGHTS.load_checkpoint(loaded, tmp_path)
    direct = _Shell(_TINY, layout, rank, "cpu")
    W.MODEL_WEIGHTS.load(direct, dict(ck))
    got, want = dict(loaded.named_parameters()), dict(direct.named_parameters())
    assert set(got) == set(want)
    for key in want:
        assert torch.equal(_bytes(got[key].data), _bytes(want[key].data)), (layout, key)


def test_tiny_load_without_vision_or_draft_or_off_rank_codes():
    """Checkpoints without vision, draft, or off-rank expert codes/scales load cleanly."""
    ck = {k: v for k, v in _tiny_checkpoint().items() if not _is_vision(k) and not _is_draft(k)}
    # On tp4_moetp2_ep2 rank 0 owns experts [0, 4); remove codes/scales for [4, 8).
    for e in range(4, 8):
        for proj in ("w1", "w2", "w3"):
            del ck[f"layers.3.experts.{e}.{proj}.weight"]
            del ck[f"layers.3.experts.{e}.{proj}.weight_scale"]
    W.MODEL_WEIGHTS.load(_Shell(_TINY, "tp4_moetp2_ep2", 0, "cpu"), ck)


def test_tiny_load_with_real_lm_head_in_dep4_lm_head_tp():
    """Loading into a shell carrying a real `LMHead` built as `DecoderModelForCausalLM.__init__`
    constructs it for `dep4_lm_head_tp` fills the full `[vocab, hidden]` weight cleanly."""
    ck = _tiny_checkpoint()
    mapping = _mapping("dep4_lm_head_tp", 2)

    class _RealLmHeadShell(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _Core(_TINY, "dep4_lm_head_tp", 2, "cpu")
            self.lm_head = LMHead(
                _TINY["vocab_size"],
                _TINY["hidden_size"],
                dtype=torch.bfloat16,
                mapping=mapping,
                tensor_parallel_mode=TensorParallelMode.COLUMN,
                gather_output=True,
                reduce_output=False,
            )

    shell = _RealLmHeadShell()
    assert shell.lm_head.enable_lm_head_tp_in_adp is True
    assert tuple(shell.lm_head.weight.shape) == (_TINY["vocab_size"], _TINY["hidden_size"])
    W.MODEL_WEIGHTS.load(shell, dict(ck))
    assert torch.equal(shell.lm_head.weight.data, ck["output.weight"])


def test_tiny_load_refusals():
    """Wrong lm_head size, missing keys, unknown keys, non-UE8M0 scales, and inconsistent expert
    scalars are rejected loudly."""
    ck = _tiny_checkpoint()
    # Both dep4 and dep4_lm_head_tp keep a full [vocab, hidden] lm_head and reject a sharded one;
    # tp4 shards lm_head and rejects a full one.
    with pytest.raises(AssertionError, match="output.weight"):
        W.MODEL_WEIGHTS.load(
            _Shell(_TINY, "dep4", 1, "cpu", lm_rows=_TINY["vocab_size"] // _WORLD), dict(ck)
        )
    with pytest.raises(AssertionError, match="output.weight"):
        W.MODEL_WEIGHTS.load(
            _Shell(_TINY, "dep4_lm_head_tp", 1, "cpu", lm_rows=_TINY["vocab_size"] // _WORLD),
            dict(ck),
        )
    with pytest.raises(AssertionError, match="output.weight"):
        W.MODEL_WEIGHTS.load(
            _Shell(_TINY, "tp4", 1, "cpu", lm_rows=_TINY["vocab_size"]), dict(ck)
        )
    # Unknown extra tensor fails coverage.
    extra = dict(ck)
    extra["layers.2.attention.unexpected.weight"] = torch.zeros(4)
    with pytest.raises(AssertionError, match="checkpoint coverage"):
        W.MODEL_WEIGHTS.load(_Shell(_TINY, "tp4_moetp2_ep2", 0, "cpu"), extra)
    # Missing required tensor fails before streaming.
    missing = dict(ck)
    del missing["layers.3.experts.1.w1.weight"]
    with pytest.raises(AssertionError, match="checkpoint key missing: layers.3.experts.1.w1.weight"):
        W.MODEL_WEIGHTS.load(_Shell(_TINY, "tp4_moetp2_ep2", 0, "cpu"), missing)
    # Non-UE8M0 FP8 block scale fails.
    bad_sf = dict(ck)
    bad_sf["layers.0.attention.wq.weight_scale"] = (
        ck["layers.0.attention.wq.weight_scale"].clone() * 1.5
    )
    with pytest.raises(AssertionError, match="not a positive normal power of two"):
        W.MODEL_WEIGHTS.load(_Shell(_TINY, "tep4", 0, "cpu"), bad_sf)
    # Divergent per-expert input_scale (even on an off-rank expert) fails.
    bad_isc = dict(ck)
    bad_isc["layers.6.experts.7.w2.input_scale"] = ck["layers.6.experts.7.w2.input_scale"] * 2
    with pytest.raises(AssertionError, match="layers.6: w2.input_scale is not one value"):
        W.MODEL_WEIGHTS.load(_Shell(_TINY, "tp4_moetp2_ep2", 0, "cpu"), bad_isc)
