# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Mistral Large 4 NVFP4 tep4/tep8 weight table, manifest, and synthetic CPU load tests.

No GPU. Two kinds of evidence, each at both world sizes (tep4: tp 4, moe_ep 4, moe_tp 1 on one
node; tep8: tp 8, moe_ep 8, moe_tp 1 across two nodes of four):

* the table at the checkpoint's language-model configuration on the ranks of the engine's mapping:
  which layers carry which weight at what per-rank shape, that each rank's manifest reads only its
  own routed experts (32 at tep4, 16 at tep8), and that manifest and declaration agree;
* a scaled-down configuration per world size with real CPU tensors, loaded on every rank and
  compared element for element with an independent construction of what each parameter must hold:
  the slices, the `wkv_b` regroup, both half orders, the packed scale operand padding included (at
  tep8 the dense `w2` at a 6-block K too), the expert window in the MoE runner's layout and its
  scalars, DSpark draft manifests, shard streaming, and each assert's refusal.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from tensorrt_llm._torch.modeling_v2.models.mistral_large4 import weight_table as WT
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__tep import (  # noqa: E501
    weights as W,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.quantization.utils.fp8_utils import (
    check_sf_layout,
    inverse_transform_sf,
    transform_sf_into_required_layout,
)

pytestmark = pytest.mark.cpu_only

#: The world sizes the table serves: tep4 on one node, tep8 over two.
WORLDS = (4, 8)
#: GB300 nodes carry four devices: tep4 is one node, tep8 spans two.
GPUS_PER_NODE = 4

_LAYERS = 72

#: The language-model configuration surface the table reads, at the checkpoint's values. The
#: checkpoint's configuration adds its vision encoder, whose rows are checked against the
#: checkpoint below.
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
    n_routed_experts=128,
    moe_intermediate_size=6144,
    n_shared_experts=1,
    intermediate_size=24576,
    vocab_size=204800,
)

_SAFETENSORS_DTYPES = {
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F8_E4M3": torch.float8_e4m3fn,
    "U8": torch.uint8,
}

_EXPERT_PARAMS = ("fc1_w", "fc1_s", "fc2_w", "fc2_s", "isc1", "isc2", "ws2_13", "ws2_2")
_EXPERT_SUFFIXES = {
    f"{proj}.{s}"
    for proj in ("w1", "w2", "w3")
    for s in ("weight", "weight_scale", "weight_scale_2", "input_scale")
}


@pytest.fixture(autouse=True)
def _no_device_memory():
    """Nothing here allocates on a GPU. The context alone proves nothing: `import tensorrt_llm`
    creates one wherever a device is visible."""
    yield
    if torch.cuda.is_initialized():
        assert torch.cuda.memory_reserved() == 0, "the weight table test allocated on a GPU"


def _mapping(world: int, rank: int) -> Mapping:
    m = Mapping(
        world_size=world,
        rank=rank,
        gpus_per_node=GPUS_PER_NODE,
        tp_size=world,
        moe_tp_size=1,
        moe_ep_size=world,
    )
    # A topology that ignores `rank=` would hand every rank rank 0's slices.
    assert (m.tp_rank, m.moe_ep_rank, m.moe_tp_rank) == (rank, rank, 0), m
    return m


def _core(config: dict, world: int, rank: int) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(
            pretrained_config=SimpleNamespace(**config),
            mapping=_mapping(world, rank),
            torch_dtype=torch.bfloat16,
        )
    )


class _Core(nn.Module):
    """The surface `load` reads off the core: its config and its declared weights."""

    def __init__(self, config: dict, world: int, rank: int, device: str):
        super().__init__()
        self.model_config = _core(config, world, rank).model_config
        with torch.device(device):
            self.w = W.MODEL_WEIGHTS.declare(W.MODEL_WEIGHTS.dims(self))


class _Shell(nn.Module):
    """The causal-LM shell: the core as `model`, a vocab-parallel `lm_head`."""

    def __init__(self, config: dict, world: int, rank: int, device: str):
        super().__init__()
        self.model = _Core(config, world, rank, device)
        self.lm_head = nn.Module()
        rows = config["vocab_size"] // world
        self.lm_head.weight = nn.Parameter(
            torch.empty(rows, config["hidden_size"], dtype=torch.bfloat16, device=device),
            requires_grad=False,
        )


def _source_keys(manifest: dict) -> set:
    """Every checkpoint key the manifest reads, key tuples flattened."""
    return {k for sources in manifest.values() for ckpt, *_ in sources for k in WT._keys(ckpt)}


def _is_vision(key: str) -> bool:
    return key.startswith(WT.VISION_PREFIXES)


def _is_draft(key: str) -> bool:
    """A DSpark draft key: the speculative-decoding head, which these targets do not run."""
    return key.startswith("mtp_dspark.")


def _is_expert(key: str) -> bool:
    return ".experts." in key


def _is_expert_scalar(key: str) -> bool:
    return _is_expert(key) and key.endswith((".weight_scale_2", ".input_scale"))


def _role(key: str) -> str:
    """A parameter key's weight role: `l{i}_<role>` per layer, the key itself otherwise."""
    head, _, rest = key.partition("_")
    return rest if head[:1] == "l" and head[1:].isdigit() else key


def _expert_of(key: str) -> tuple[int, int, str]:
    """`layers.N.experts.E.<suffix>` -> (N, E, suffix)."""
    parts = key.split(".")
    assert parts[0] == "layers" and parts[2] == "experts", key
    return int(parts[1]), int(parts[3]), ".".join(parts[4:])


def _packed(grid: torch.Tensor) -> torch.Tensor:
    """Independent construction of the packed scale storage from fp32 `[N/128, K/128]` block
    scales: `[ceil(K/512), N]` int32, word `[w, n]` holding the UE8M0 bytes (the fp32 exponent
    field) of K blocks 4w..4w+3 of row n's block, low byte first, and zero bytes past the last K
    block. Integer arithmetic only, so it shares no code with the engine's packer."""
    n_blk, k_blk = grid.shape
    words = -(-k_blk // 4)
    exps = torch.zeros(n_blk, 4 * words, dtype=torch.int64)
    exps[:, :k_blk] = (grid.contiguous().view(torch.int32).to(torch.int64) >> 23) & 0xFF
    packed = exps[:, 0::4] | exps[:, 1::4] << 8 | exps[:, 2::4] << 16 | exps[:, 3::4] << 24
    packed = torch.where(packed >= 2**31, packed - 2**32, packed).to(torch.int32)
    return packed.repeat_interleave(128, dim=0).t().contiguous()


# --------------------------------------------------------------------- the configuration


def _layers_of(declared, name: str) -> dict[int, tuple]:
    """Layer index -> declared shape, for every `l{i}_<name>`."""
    out = {}
    for key, param in declared.items():
        head, _, rest = key.partition("_")
        if head.startswith("l") and head[1:].isdigit() and rest == name:
            out[int(head[1:])] = tuple(param.shape)
    return out


#: The per-rank shapes, counts and bytes of the checkpoint's configuration that depend on the
#: world size. tep4: 16 of the 64 heads, the dense MLP at 6144 and the shared expert at 1536 of
#: their widths, 32 routed experts, an lm_head of 51200 rows. tep8: 8 heads, 3072, 768, 16
#: routed experts, 25600 rows. `gib` is a rank's language model, `read_gib` what it reads off
#: the checkpoint: that and the vision tower's 3.17 GiB.
_AT = {
    4: SimpleNamespace(
        heads=16,
        dense=6144,
        shared=1536,
        experts=32,
        lm_rows=51200,
        wq=(2048, 6144),
        wq_s=(12, 2048),
        ssmax=(16,),
        # 16 heads x [k_nope 128 | v 128] on NoPE layers, [k_nope 64 | v 128] on RoPE layers.
        wkv_b_nope=(4096, 512),
        wkv_b_rope=(3072, 512),
        wo=(6144, 2048),
        wo_s=(4, 6144),
        gu_dense=(12288, 6144),
        gu_shared=(3072, 6144),
        gu_s_dense=(12, 12288),
        gu_s_shared=(12, 3072),
        dn_dense=(6144, 6144),
        dn_shared=(6144, 1536),
        dn_s_dense=(12, 6144),
        dn_s_shared=(3, 6144),
        expert_keys=27264,
        gib=143.24,
        gib_hi=143.30,
        expert_gib=134.79,
        read_gib=146.42,
    ),
    8: SimpleNamespace(
        heads=8,
        dense=3072,
        shared=768,
        experts=16,
        lm_rows=25600,
        wq=(1024, 6144),
        wq_s=(12, 1024),
        ssmax=(8,),
        # 8 heads x [k_nope 128 | v 128] on NoPE layers, [k_nope 64 | v 128] on RoPE layers.
        wkv_b_nope=(2048, 512),
        wkv_b_rope=(1536, 512),
        wo=(6144, 1024),
        # K 1024: 8 blocks, two whole words.
        wo_s=(2, 6144),
        gu_dense=(6144, 6144),
        gu_shared=(1536, 6144),
        gu_s_dense=(12, 6144),
        gu_s_shared=(12, 1536),
        dn_dense=(6144, 3072),
        dn_shared=(6144, 768),
        # K 3072: 24 blocks, six words; K 768: 6 blocks, two words, the second half padding.
        dn_s_dense=(6, 6144),
        dn_s_shared=(2, 6144),
        expert_keys=13632,
        gib=73.61,
        gib_hi=73.66,
        expert_gib=67.39,
        read_gib=76.78,
    ),
}


@pytest.mark.parametrize("world, rank", [(w, r) for w in WORLDS for r in (0, w - 1)])
def test_layer_sets_and_per_rank_shapes(world, rank):
    """Which layers carry which weight, at what per-rank shape: at tep4 16 of the 64 heads
    (`wq` 2048 rows, `wo` 2048 columns, `wkv_b` 16 heads, SSMax 16), the dense MLP at 6144 and
    the shared expert at 1536 of their widths, 32 routed experts; at tep8 8 heads (1024, 1024,
    8, 8), 3072, 768 and 16 routed experts. The NoPE layers are 3, 7, ..., 71; the KV sharers
    39, 43, ..., 71; the 'shared' indexer layers 17, 18, 21, 22, ..., 69, 70."""
    at = _AT[world]
    core = _core(_CONFIG, world, rank)
    with torch.device("meta"):
        declared = W.MODEL_WEIGHTS.declare(W.MODEL_WEIGHTS.dims(core))
    nope = {i for i in range(_LAYERS) if i % 4 == 3}
    sharers = {i for i in range(39, _LAYERS, 4)}
    full = {i for i in range(_LAYERS) if i < 17 or (i - 17) % 4 >= 2}
    moe = range(1, _LAYERS)
    assert len(nope) == 18 and len(sharers) == 9 and len(full) == 44

    every = {i: None for i in range(_LAYERS)}
    expect = {
        "attn_norm": {i: (6144,) for i in every},
        "wq": {i: at.wq for i in every},
        "wq_s": {i: at.wq_s for i in every},
        "ssmax_s": {i: at.ssmax for i in every},
        "ssmax_b": {i: at.ssmax for i in every},
        "wkv_a": {i: (512 if i in nope else 576, 6144) for i in range(_LAYERS) if i not in sharers},
        "kv_a_norm": {i: (512,) for i in range(_LAYERS) if i not in sharers},
        "wkv_b": {i: at.wkv_b_nope if i in nope else at.wkv_b_rope for i in every},
        "wo": {i: at.wo for i in every},
        "wo_s": {i: at.wo_s for i in every},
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
        "mlp_gu": {i: at.gu_dense if i == 0 else at.gu_shared for i in every},
        "mlp_gu_s": {i: at.gu_s_dense if i == 0 else at.gu_s_shared for i in every},
        "mlp_dn": {i: at.dn_dense if i == 0 else at.dn_shared for i in every},
        "mlp_dn_s": {i: at.dn_s_dense if i == 0 else at.dn_s_shared for i in every},
        "router": {i: (128, 6144) for i in moe},
        "fc1_w": {i: (at.experts, 12288, 3072) for i in moe},
        "fc1_s": {i: (at.experts, 12288, 384) for i in moe},
        "fc2_w": {i: (at.experts, 6144, 3072) for i in moe},
        "fc2_s": {i: (at.experts, 6144, 384) for i in moe},
        "isc1": {i: (1,) for i in moe},
        "isc2": {i: (1,) for i in moe},
        "ws2_13": {i: (at.experts,) for i in moe},
        "ws2_2": {i: (at.experts,) for i in moe},
    }
    for name, want in expect.items():
        assert _layers_of(declared, name) == want, name
    per_layer = {k for k in declared if k.startswith("l") and k.split("_")[0][1:].isdigit()}
    assert len(per_layer) == sum(len(v) for v in expect.values()), "an undeclared-for role"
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

    # Per rank, with the shell's lm_head (51200 rows at tep4, 25600 at tep8). The routed
    # experts are exactly their checkpoint bytes; the FP8 scale operands, one int32 word per
    # four 128-blocks per output row, are a few MiB more than the fp32 grids they are built from.
    nbytes = {k: p.numel() * p.element_size() for k, p in declared.items()}
    experts = sum(n for k, n in nbytes.items() if _role(k) in _EXPERT_PARAMS)
    total = sum(nbytes.values()) + at.lm_rows * 6144 * 2
    assert round(experts / 2**30, 2) == at.expert_gib, experts / 2**30
    assert at.gib * 2**30 < total < at.gib_hi * 2**30, total / 2**30


@pytest.mark.parametrize("world", WORLDS)
def test_each_rank_reads_only_its_expert_window(world):
    """Rank r's manifest names routed experts [n r, n r + n) and nothing else -- n is 32 at
    tep4, 16 at tep8 -- on every MoE layer, local slot s <- global expert n r + s, all twelve
    tensors of each; the one-per-layer scalars read the window's copies. The windows tile the
    128 experts. The known-not-loaded set is the other 96 experts at tep4, 112 at tep8: their
    scalars predicted, their codes and block scales only where found."""
    n = _AT[world].experts
    seen = []
    for rank in range(world):
        core = _core(_CONFIG, world, rank)
        manifest = W.MODEL_WEIGHTS.manifest(core)
        d = W.MODEL_WEIGHTS.dims(core)
        assert (d.local_experts, d.expert_offset) == (n, n * rank)
        lo, hi = n * rank, n * rank + n
        experts: dict = {}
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
                    assert lo <= e < hi, (rank, key, k)
                    assert key == f"l{layer}_{param}", (key, k)
                    if param in ("isc1", "isc2"):
                        assert index == (0,), (key, index)
                    else:
                        assert index[0] == e - lo, (key, k, index)
                    experts.setdefault((layer, e), set()).add(suffix)
        assert set(experts) == {(i, e) for i in range(1, _LAYERS) for e in range(lo, hi)}
        assert all(v == _EXPERT_SUFFIXES for v in experts.values())
        seen.extend(experts)

        predicted = W.MODEL_WEIGHTS.expected_unconsumed(core, {})
        assert len(predicted) == 71 * (128 - n) * 6
        assert all(_is_expert_scalar(k) for k in predicted)
        assert all(not lo <= _expert_of(k)[1] < hi for k in predicted)
    # Exactly once: no (layer, expert) in two windows, none in no window.
    assert sorted(seen) == [(i, e) for i in range(1, _LAYERS) for e in range(128)]


@pytest.mark.parametrize("world", WORLDS)
def test_manifest_and_declaration_agree(world):
    """A declared weight with no source allocates memory nothing fills."""
    for rank in range(world):
        core = _core(_CONFIG, world, rank)
        manifest = W.MODEL_WEIGHTS.manifest(core)
        with torch.device("meta"):
            declared = W.MODEL_WEIGHTS.declare(W.MODEL_WEIGHTS.dims(core))
        assert set(manifest) == set(declared)
        assert all(manifest.values())


# --------------------------------------------------------------------- values, scaled down

_TINY_LAYERS = 8
#: Every structural feature at a size a CPU fills in a second, at tep4: a dense layer, RoPE and
#: NoPE layers (3, 7), a KV sharer (7, reading 3), 'shared' indexer layers (2, 5, 6), two heads
#: and two experts per rank, one 128-block per rank on the shared expert.
_TINY_TEP4 = dict(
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
#: World size -> the scaled-down configuration. At tep8 the same per rank -- two heads, two
#: experts, one 128-block of the shared expert -- and the dense layer at 6 128-blocks per rank,
#: so its `w2` scale operand has tep8's half-padding second word.
_TINY = {
    4: _TINY_TEP4,
    8: dict(
        _TINY_TEP4,
        num_attention_heads=16,
        n_routed_experts=16,
        moe_intermediate_size=1024,
        intermediate_size=6144,
    ),
}


def _tiny_checkpoint(world: int, seed: int = 0) -> dict:
    """A Mistral-named checkpoint at `_TINY[world]`: e4m3 weights with power-of-two fp32 block
    scales stored `[N/128, 1, K/128, 1]` where the real one has them, NVFP4 routed experts --
    packed codes, e4m3 block scales, a weight_scale_2 per expert that w1 and w3 share, one
    input_scale per projection and layer -- bf16 elsewhere, and two DSpark draft tensors."""
    c = SimpleNamespace(**_TINY[world])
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
    ck = {"tok_embeddings.weight": bf16(c.vocab_size, h), "norm.weight": bf16(h)}
    ck["output.weight"] = bf16(c.vocab_size, h)
    ck["lerope.alpha"] = bf16(c.qk_rope_head_dim // 2)
    ck["mtp_dspark.backbone.final_norm.weight"] = bf16(32)
    ck["mtp_dspark.backbone.layers.0.attention.wq.weight"] = bf16(32, 64)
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


def _bytes(t: torch.Tensor) -> torch.Tensor:
    """Compare by bit pattern: e4m3 has no `==`, and it is exactness that is asserted."""
    return t.contiguous().view(torch.uint8) if t.element_size() == 1 else t


def _grid(s: torch.Tensor) -> torch.Tensor:
    """An FP8 block scale as stored, `[N/128, 1, K/128, 1]`, as its `[N/128, K/128]` grid."""
    return s.reshape(s.shape[0], s.shape[2])


def _decode_sf(storage: torch.Tensor, n: int, k_blocks: int) -> torch.Tensor:
    """Independent reading of the packed scale storage `[ceil(k_blocks/4), n]` int32: word
    `[w, row]` holds the UE8M0 bytes of K blocks 4w..4w+3 of `row`, low byte first."""
    words = storage.t().contiguous()  # [n, words]
    out = torch.empty(n, k_blocks, dtype=torch.float32)
    for kb in range(k_blocks):
        byte = (words[:, kb // 4] >> (8 * (kb % 4))) & 0xFF
        out[:, kb] = torch.exp2(byte.float() - 127)
    return out


def _runner_rows(n: int, interleave: bool) -> torch.Tensor:
    """The stored row each row of an expert's runner operand holds, one row at a time: row
    `32b + 8v + u` takes row `32b + 4u + v` of the interleaved stack, whose row `2i` is up row
    `i` (stored row `i`) and row `2i + 1` gate row `i` (stored row `n/2 + i`)."""
    rows = []
    for r in range(n):
        b, within = divmod(r, 32)
        v, u = divmod(within, 8)
        j = 32 * b + 4 * u + v
        rows.append((j // 2 if j % 2 == 0 else n // 2 + j // 2) if interleave else j)
    return torch.tensor(rows)


def _swizzle_offsets(m: int, c: int) -> torch.Tensor:
    """`[m, c]`: where scale byte `(row, col)` lands in the 128x4-swizzled buffer."""
    r = torch.arange(m).view(-1, 1)
    k = torch.arange(c).view(1, -1)
    return (r // 128) * 128 * c + (k // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + k % 4


def _swizzled(s: torch.Tensor) -> torch.Tensor:
    """`[m, c]` scale bytes scattered to their swizzled offsets, viewed `[m, c]` again."""
    m, c = s.shape
    out = torch.empty(m * c, dtype=torch.uint8)
    out[_swizzle_offsets(m, c).reshape(-1)] = s.reshape(-1)
    return out.view(m, c)


def _unswizzled(s: torch.Tensor) -> torch.Tensor:
    m, c = s.shape
    return s.reshape(-1)[_swizzle_offsets(m, c)]


def _expected(ck: dict, world: int, rank: int) -> dict:
    """What each parameter of `rank` must hold, built from the checkpoint by plain slicing,
    with fp32 block-scale grids standing for the packed scale storage (`*_s` int32)."""
    c = SimpleNamespace(**_TINY[world])
    heads = c.num_attention_heads // world
    qk, v = c.qk_nope_head_dim + c.qk_rope_head_dim, c.v_head_dim
    local = c.n_routed_experts // world
    out = {}

    def rows(t, n):
        return t[rank * n : (rank + 1) * n]

    def cols(t, n):
        return t[:, rank * n : (rank + 1) * n]

    for i in range(c.num_hidden_layers):
        p, q = f"layers.{i}", f"l{i}_"
        nope = qk if c.nope_layer_flags[i] else c.qk_nope_head_dim
        out[q + "attn_norm"] = ck[f"{p}.attention_norm.weight"]
        out[q + "ffn_norm"] = ck[f"{p}.ffn_norm.weight"]
        out[q + "wq"] = rows(ck[f"{p}.attention.wq.weight"], heads * qk)
        out[q + "wq_s"] = rows(_grid(ck[f"{p}.attention.wq.weight_scale"]), heads * qk // 128)
        out[q + "wo"] = cols(ck[f"{p}.attention.wo.weight"], heads * v)
        out[q + "wo_s"] = cols(_grid(ck[f"{p}.attention.wo.weight_scale"]), heads * v // 128)
        for s in ("s", "b"):
            out[q + f"ssmax_{s}"] = rows(ck[f"{p}.attention.ssmax_scaling.{s}"], heads)
        kvb = rows(ck[f"{p}.attention.wkv_b.weight"], heads * (nope + v))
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
            m, inter = f"{p}.feed_forward", c.intermediate_size // world
        else:
            m, inter = f"{p}.shared_experts", c.moe_intermediate_size // world
        # Gate rows first.
        out[q + "mlp_gu"] = torch.cat(
            [_bytes(rows(ck[f"{m}.{w}.weight"], inter)) for w in ("w1", "w3")]
        )
        out[q + "mlp_gu_s"] = torch.cat(
            [rows(_grid(ck[f"{m}.{w}.weight_scale"]), inter // 128) for w in ("w1", "w3")]
        )
        out[q + "mlp_dn"] = cols(ck[f"{m}.w2.weight"], inter)
        out[q + "mlp_dn_s"] = cols(_grid(ck[f"{m}.w2.weight_scale"]), inter // 128)
        if i < c.first_k_dense_replace:
            continue
        out[q + "router"] = ck[f"{p}.gate.weight"]
        window = [f"{p}.experts.{rank * local + s}" for s in range(local)]
        # Up rows first, interleaved and block-shuffled; the block scales also swizzled.
        fc1 = _runner_rows(2 * c.moe_intermediate_size, True)
        fc2 = _runner_rows(c.hidden_size, False)

        def up_gate(e, suffix):
            return torch.cat([_bytes(ck[f"{e}.{w}.{suffix}"]) for w in ("w3", "w1")])[fc1]

        out[q + "fc1_w"] = torch.stack([up_gate(e, "weight") for e in window])
        out[q + "fc1_s"] = torch.stack([_swizzled(up_gate(e, "weight_scale")) for e in window])
        out[q + "fc2_w"] = torch.stack([ck[f"{e}.w2.weight"][fc2] for e in window])
        out[q + "fc2_s"] = torch.stack(
            [_swizzled(_bytes(ck[f"{e}.w2.weight_scale"])[fc2]) for e in window]
        )
        out[q + "isc1"] = ck[f"{window[0]}.w1.input_scale"].reshape(1)
        out[q + "isc2"] = ck[f"{window[0]}.w2.input_scale"].reshape(1)
        out[q + "ws2_13"] = torch.stack([ck[f"{e}.w1.weight_scale_2"] for e in window])
        out[q + "ws2_2"] = torch.stack([ck[f"{e}.w2.weight_scale_2"] for e in window])
    out["final_norm"] = ck["norm.weight"]
    out["embed"] = ck["tok_embeddings.weight"]
    out["lerope_alpha"] = ck["lerope.alpha"].float()
    return out


@pytest.mark.parametrize("world", WORLDS)
def test_tiny_scale_operands_cover_whole_and_partial_words(world):
    """The scaled-down table's scale operands at a rank, by K blocks: 2 for every K of the
    hidden size 256 and for `wo` (2 heads x 128), 1 for the shared `w2` (128 of 512 at tep4, of
    1024 at tep8), and for the dense `w2` 2 at tep4 (256 of 1024) and 6 at tep8 (768 of 6144)
    -- the shared expert's case at tep8's full size, 6 blocks in 2 words. Every one has a
    partly padded last word, which the values test below compares whole."""
    d = W.MODEL_WEIGHTS.dims(_core(_TINY[world], world, 0))
    dense, dense_words = {4: (256, 1), 8: (768, 2)}[world]
    assert (d.heads, d.dense_inter, d.shared_inter, d.local_experts) == (2, dense, 128, 2)
    with torch.device("meta"):
        declared = W.MODEL_WEIGHTS.declare(d)
    assert tuple(declared["l0_mlp_dn_s"].shape) == (dense_words, 256)
    assert tuple(declared["l1_mlp_dn_s"].shape) == (1, 256)
    assert tuple(declared["l1_wo_s"].shape) == (1, 256)


@pytest.mark.parametrize("world, rank", [(w, r) for w in WORLDS for r in range(w)])
def test_tiny_load_values(world, rank):
    """Every parameter of every rank, bit for bit against `_expected`; each scale operand's
    whole int32 storage, padding bytes included, against `_packed`."""
    ck = _tiny_checkpoint(world)
    model = _Shell(_TINY[world], world, rank, "cpu")
    W.MODEL_WEIGHTS.load(model, dict(ck))
    got = dict(model.model.w)
    want = _expected(ck, world, rank)
    assert set(got) == set(want)
    for key, ref in want.items():
        param = got[key].data
        if key.endswith("_s") and param.dtype == torch.int32:
            # DeepGEMM's operand is the transpose of the storage: MN-major, row stride N.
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
            assert torch.equal(param, _packed(ref)), key
            per_row = ref.repeat_interleave(128, dim=0)
            assert torch.equal(_decode_sf(param, n, ref.shape[1]), per_row), key
            assert torch.equal(inverse_transform_sf(operand, mn=n, k=k), ref), key
            if key.endswith(("wq_s", "wo_s", "ix_wq_b_s", "mlp_dn_s")):
                engine = transform_sf_into_required_layout(
                    ref.contiguous(), mn=n, k=k, recipe=(1, 128, 128), is_sfa=False
                )
                assert engine.shape == operand.shape and engine.stride() == operand.stride()
                assert torch.equal(engine, operand), key
            continue
        if ref.dtype == torch.uint8 and param.dtype == torch.float8_e4m3fn:
            assert key.endswith(("mlp_gu", "fc1_s", "fc2_s")), key
        else:
            assert param.dtype == ref.dtype, (key, param.dtype, ref.dtype)
        assert torch.equal(_bytes(param), _bytes(ref)), key
    lm_rows = _TINY[world]["vocab_size"] // world
    assert torch.equal(
        model.lm_head.weight.data, ck["output.weight"][rank * lm_rows : (rank + 1) * lm_rows]
    )


@pytest.mark.parametrize("world", WORLDS)
def test_tiny_expert_halves_are_up_then_gate(world):
    """Undo the block shuffle (and the scales' swizzle) of FC1: its even rows are w3 (up), its
    odd rows w1 (gate), codes and block scales alike -- the order the NVFP4 runner's FC1 reads,
    up first, the opposite of `mlp_gu`'s gate first."""
    ck = _tiny_checkpoint(world)
    model = _Shell(_TINY[world], world, 1, "cpu")
    W.MODEL_WEIGHTS.load(model, dict(ck))
    inter, e = _TINY[world]["moe_intermediate_size"], 2  # rank 1's local slot 0
    w = model.model.w
    shuffled = _runner_rows(2 * inter, False)
    unshuffle = torch.empty_like(shuffled)
    unshuffle[shuffled] = torch.arange(2 * inter)
    codes = w["l4_fc1_w"][0][unshuffle]
    assert torch.equal(codes[0::2], ck[f"layers.4.experts.{e}.w3.weight"])
    assert torch.equal(codes[1::2], ck[f"layers.4.experts.{e}.w1.weight"])
    scales = _unswizzled(_bytes(w["l4_fc1_s"][0]))[unshuffle]
    assert torch.equal(scales[0::2], _bytes(ck[f"layers.4.experts.{e}.w3.weight_scale"]))
    assert torch.equal(scales[1::2], _bytes(ck[f"layers.4.experts.{e}.w1.weight_scale"]))


@pytest.mark.parametrize("world", WORLDS)
def test_tiny_layout_is_applied_once_per_load(world):
    """A second `load` into the same parameters starts again from the stored bytes, so it lands
    on the same layout rather than shuffling the first one's result again."""
    ck = _tiny_checkpoint(world)
    model = _Shell(_TINY[world], world, world - 1, "cpu")
    W.MODEL_WEIGHTS.load(model, dict(ck))
    first = {k: _bytes(v.data).clone() for k, v in model.model.w.items() if k.startswith("l5_fc")}
    W.MODEL_WEIGHTS.load(model, dict(ck))
    for key, value in first.items():
        assert torch.equal(_bytes(model.model.w[key].data), value), key


class _ReadLog:
    """`safe_open` that records every key read through it."""

    def __init__(self, real):
        self.real, self.keys = real, []

    def __call__(self, *args, **kwargs):
        log = self

        class Handle:
            def __enter__(self):
                self.h = log.real(*args, **kwargs).__enter__()
                return self

            def __exit__(self, *exc):
                return self.h.__exit__(*exc)

            def get_slice(self, key):
                log.keys.append(key)
                return self.h.get_slice(key)

        return Handle()


@pytest.mark.parametrize("world", WORLDS)
def test_tiny_load_without_off_window_codes(world):
    """The other ranks' expert codes and block scales are never read nor asserted present."""
    ck = _tiny_checkpoint(world)
    for e in range(2, _TINY[world]["n_routed_experts"]):
        for proj in ("w1", "w2", "w3"):
            del ck[f"layers.3.experts.{e}.{proj}.weight"]
            del ck[f"layers.3.experts.{e}.{proj}.weight_scale"]
    W.MODEL_WEIGHTS.load(_Shell(_TINY[world], world, 0, "cpu"), ck)


def _load_raises(ck: dict, world: int, match: str, rank: int = 0) -> None:
    with pytest.raises(ValueError, match=match):
        W.MODEL_WEIGHTS.load(_Shell(_TINY[world], world, rank, "cpu"), ck)


@pytest.mark.parametrize("world", [4, 8])
def test_native_dspark_manifest_shards_and_off_coverage(world):
    native = {
        "n_layers": 3,
        "depth": 3,
        "target_activation_layers": "1,18,36,54,71",
        "dspark": {"markov_rank": 512},
    }
    # Tensor dimensions from the checkpoint's safetensors header, independently
    # of the table's shape lambdas. Values encode the sliced axis so a row /
    # column or head-boundary error is visible without allocating the weights.
    projections = {
        "wq": (8192, 6144, 0),
        "wkv_b": (12288, 512, 0),
        "wo": (6144, 8192, 1),
        "w2": (6144, 24576, 1),
    }
    shards = {key: [] for key in (*projections, "w1", "w3", "target_proj", "markov_out")}
    dense_inter = 24576 // world
    for rank in range(world):
        core = _core(_CONFIG, world=world, rank=rank)
        off = W.MODEL_WEIGHTS.manifest(core)
        core.model_config.spec_config = SimpleNamespace(
            _draft_model_config=native, target_layer_ids=[1, 18, 36, 54, 71]
        )
        manifest = W.MODEL_WEIGHTS.manifest(core)
        added = set(manifest) - set(off)
        assert len(added) == 35
        keys = {src[0] for name in added for src in manifest[name]}
        assert len(keys) == 38 and all(key.startswith("mtp_dspark.") for key in keys)
        assert not keys.intersection(W.MODEL_WEIGHTS.expected_unconsumed(core, dict.fromkeys(keys)))
        with torch.device("meta"):
            declared = W.MODEL_WEIGHTS.declare(W.MODEL_WEIGHTS.dims(core))
        assert tuple(declared["draft_target_projection"].shape) == (6144, 30720 // world)
        assert tuple(declared["draft_markov_output"].shape) == (204800 // world, 512)
        assert tuple(declared["draft_joint"].shape) == (1536, 7168)
        assert tuple(declared["draft_joint_bias"].shape) == (1536,)
        assert tuple(declared["draft_mask"].shape) == (2, 6144)
        for layer_idx in range(3):
            name = f"l{layer_idx}_draft_w13"
            assert tuple(declared[name].shape) == (2 * dense_inter, 6144)
            sources = manifest[name]
            assert len(sources) == 2
            assert sources[0][0] == f"mtp_dspark.backbone.layers.{layer_idx}.feed_forward.w1.weight"
            assert sources[0][1] == (slice(0, dense_inter),)
            assert sources[1][0] == f"mtp_dspark.backbone.layers.{layer_idx}.feed_forward.w3.weight"
            assert sources[1][1] == (slice(dense_inter, 2 * dense_inter),)
        assert all(declared[name].dtype == torch.bfloat16 for name in added)
        for role, (rows, cols, axis) in projections.items():
            ids = torch.arange((rows, cols)[axis])
            source = (
                ids[:, None].expand(rows, cols) if axis == 0 else ids[None, :].expand(rows, cols)
            )
            key, index, transform, shard = manifest[f"l0_draft_{role}"][0]
            assert index is None and transform is None
            sliced = source if shard is None else shard(source)
            assert tuple(sliced.shape) == tuple(declared[f"l0_draft_{role}"].shape)
            shards[role].append(sliced[:, 0] if axis == 0 else sliced[0])
        w13_src = torch.arange(24576)[:, None].expand(24576, 6144)
        for idx, role in enumerate(("w1", "w3")):
            _, _, transform, shard = manifest["l0_draft_w13"][idx]
            assert transform is None and shard is not None
            sliced = shard(w13_src)
            assert tuple(sliced.shape) == (dense_inter, 6144)
            shards[role].append(sliced[:, 0])
        _, index, transform, shard = manifest["draft_target_projection"][0]
        assert index is None and transform is None and shard is not None
        tp_sliced = shard(torch.arange(30720)[None, :].expand(6144, 30720))
        assert tuple(tp_sliced.shape) == tuple(declared["draft_target_projection"].shape)
        shards["target_proj"].append(tp_sliced[0])
        _, index, transform, shard = manifest["draft_markov_output"][0]
        assert index is None and transform is None and shard is not None
        mo_sliced = shard(torch.arange(204800)[:, None].expand(204800, 512))
        assert tuple(mo_sliced.shape) == tuple(declared["draft_markov_output"].shape)
        shards["markov_out"].append(mo_sliced[:, 0])
        core.model_config.spec_config = None
        assert keys.issubset(W.MODEL_WEIGHTS.expected_unconsumed(core, dict.fromkeys(keys)))
    expected_lengths = {
        **{role: (rows, cols)[axis] for role, (rows, cols, axis) in projections.items()},
        "w1": 24576,
        "w3": 24576,
        "target_proj": 30720,
        "markov_out": 204800,
    }
    for role, parts in shards.items():
        torch.testing.assert_close(torch.cat(parts), torch.arange(expected_lengths[role]))


def test_tep_layer_views_prepares_contiguous_decode_v_b():
    """`_layer_views` attaches contiguous `[heads, v_dim, kv_lora]` `v_b` and matching `v_b_t`."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__tep import (  # noqa: E501
        modeling as sm103_tep,
    )

    cfg = SimpleNamespace(**_TINY[4])
    shell = _Shell(_TINY[4], world=4, rank=0, device="cpu")
    W.MODEL_WEIGHTS.load(shell, _tiny_checkpoint(4))
    core = SimpleNamespace(
        w=shell.model.w,
        num_layers=cfg.num_hidden_layers,
        heads=cfg.num_attention_heads // 4,
        nope=cfg.qk_nope_head_dim,
        qk_dim=cfg.qk_nope_head_dim + cfg.qk_rope_head_dim,
        v_dim=cfg.v_head_dim,
        kv_lora=cfg.kv_lora_rank,
        nope_layer=cfg.nope_layer_flags,
        indexer_nope=cfg.nope_layer_flags,
        kv_source=cfg.kv_source_layers,
        full_indexer=[r == "full" for r in cfg.index_sharing],
        dense_layers=cfg.first_k_dense_replace,
    )
    layers = sm103_tep._layer_views(core)
    assert len(layers) == cfg.num_hidden_layers
    for i, layer in enumerate(layers):
        nope = core.qk_dim if core.nope_layer[i] else core.nope
        expected_v_b = core.w[f"l{i}_wkv_b"][core.heads * nope :].reshape(
            core.heads, core.v_dim, core.kv_lora
        )
        assert layer.v_b.is_contiguous()
        assert tuple(layer.v_b.shape) == (core.heads, core.v_dim, core.kv_lora)
        assert tuple(layer.v_b_t.shape) == (core.heads, core.kv_lora, core.v_dim)
        torch.testing.assert_close(layer.v_b, expected_v_b)
        torch.testing.assert_close(layer.v_b_t, expected_v_b.transpose(1, 2))
        assert layer.wq_s_r128c4 is None and layer.wo_s_r128c4 is None
        assert layer.mlp_gu_s_r128c4 is None and layer.mlp_dn_s_r128c4 is None
        if layer.indexer is not None:
            assert layer.indexer.wq_b_s_r128c4 is None

    decode_layers = sm103_tep._layer_views(core, prepare_r128c4=True)
    for layer in decode_layers:
        assert layer.wq_s_r128c4 is not None and layer.wq_s_r128c4.dtype == torch.uint8
        assert layer.wo_s_r128c4 is not None and layer.wo_s_r128c4.dtype == torch.uint8
        assert layer.mlp_gu_s_r128c4 is not None and layer.mlp_gu_s_r128c4.dtype == torch.uint8
        assert layer.mlp_dn_s_r128c4 is not None and layer.mlp_dn_s_r128c4.dtype == torch.uint8
        if layer.indexer is not None:
            assert (
                layer.indexer.wq_b_s_r128c4 is not None
                and layer.indexer.wq_b_s_r128c4.dtype == torch.uint8
            )


def test_tep_decode_indexer_waits_keys_ready_before_q_side_fused(monkeypatch):
    """`DecodeTarget._indexer` synchronizes `keys_ready` before reading `kw` on both low-M and M>=24 paths."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__tep import (  # noqa: E501
        modeling as sm103_tep,
    )

    events: list[str] = []

    class _FakeEvent:
        def wait(self) -> None:
            events.append("keys_ready.wait")

    heads, dim, topk = 2, 4, 2
    captured_kw_w: list[torch.Tensor] = []

    def _fake_ix_q_fused(*args, **kwargs):
        events.append("ml4_ix_q_fused")
        if kwargs.get("keys_ready") is not None:
            kwargs["keys_ready"].wait()
        captured_kw_w.append(kwargs["kw_w"].clone())
        assert kwargs["weight_scale_dg"] is ix.wq_b_s
        return True

    def _fake_ln_fp8(x, *a, **kw):
        events.append("layer_norm_fp8_quantize_dg")
        return None, None

    def _fake_dg_gemm(*a, **kw):
        events.append("fp8_prequantized_swap_ab_gemm")
        return torch.zeros(24, heads * dim, dtype=torch.bfloat16)

    def _fake_q_side_fused(q, pos, s, b, table, kw_w, weight_scale, q_fp8, weights, **kw):
        events.append("ssmax_indexer_q_side_fused")
        captured_kw_w.append(kw_w.clone())
        return q_fp8, weights

    monkeypatch.setattr(sm103_tep, "ml4_ix_q_fused", _fake_ix_q_fused)
    monkeypatch.setattr(sm103_tep, "layer_norm_fp8_quantize_dg", _fake_ln_fp8)
    monkeypatch.setattr(sm103_tep, "fp8_prequantized_swap_ab_gemm", _fake_dg_gemm)
    monkeypatch.setattr(sm103_tep, "ssmax_indexer_q_side_fused", _fake_q_side_fused)
    monkeypatch.setattr(
        sm103_tep,
        "cute_dsl_fp8_paged_mqa_logits",
        lambda *a, **kw: (events.append("paged_mqa_logits"), torch.zeros(a[2].shape[0], 16))[1],
    )
    monkeypatch.setattr(
        sm103_tep,
        "dsa_indexer_topk_decode",
        lambda *a, **k: events.append("dsa_indexer_topk_decode"),
    )

    core = SimpleNamespace(
        idx_dim=dim,
        idx_heads=heads,
        idx_topk=topk,
        idx_eps=1e-5,
        idx_weight_scale=1.0,
        _use_pdl=False,
        _rope=SimpleNamespace(indexer=torch.zeros(16, 4), identity=torch.zeros(16, 4)),
        _max_ctx_len=16,
        _ix_topk_selector=object(),
    )
    target = SimpleNamespace(core=core)
    ix = SimpleNamespace(
        rope=True,
        q_norm_w=None,
        q_norm_b=None,
        wq_b=None,
        wq_b_s=object(),
        wq_b_s_r128c4=object(),
        ssmax_s=None,
        ssmax_b=None,
    )
    step = dict(
        num_seqs=1,
        ix_pools={0: torch.empty(1)},
        kv_lens_cuda=torch.tensor([16], dtype=torch.int32),
        indexer_k_cache_block_offsets=torch.zeros(1, 1, dtype=torch.int32),
        scheduler_metadata_buffer=object(),
        radix_aux_indices=object(),
        radix_aux_logits=object(),
    )

    # Low-M (rows=4): routes to ml4_ix_q_fused with keys_ready forwarded.
    kw4 = torch.arange(4 * (dim + heads), dtype=torch.bfloat16).reshape(4, dim + heads)
    sm103_tep.DecodeTarget._indexer(
        target,
        step,
        torch.zeros(4, dim, dtype=torch.bfloat16),
        torch.arange(4, dtype=torch.int32),
        SimpleNamespace(index=0, indexer=ix),
        torch.empty(4, topk, dtype=torch.int32),
        False,
        kw=kw4,
        keys_ready=_FakeEvent(),
    )
    assert events == [
        "ml4_ix_q_fused",
        "keys_ready.wait",
        "paged_mqa_logits",
        "dsa_indexer_topk_decode",
    ]
    torch.testing.assert_close(captured_kw_w[-1], kw4[:, dim:])

    # Mid/high-M (rows=24, CUDA): routes to layer_norm_fp8_quantize_dg + DeepGEMM + keys_ready.wait + q_side.
    events.clear()
    kw24 = torch.arange(24 * (dim + heads), dtype=torch.bfloat16).reshape(24, dim + heads)
    fake_cuda_x = SimpleNamespace(shape=(24, 128), is_cuda=True, device=torch.device("cpu"))
    sm103_tep.DecodeTarget._indexer(
        target,
        step,
        fake_cuda_x,
        torch.arange(24, dtype=torch.int32),
        SimpleNamespace(index=0, indexer=ix),
        torch.empty(24, topk, dtype=torch.int32),
        False,
        kw=kw24,
        keys_ready=_FakeEvent(),
    )
    assert events == [
        "layer_norm_fp8_quantize_dg",
        "fp8_prequantized_swap_ab_gemm",
        "keys_ready.wait",
        "ssmax_indexer_q_side_fused",
        "paged_mqa_logits",
        "dsa_indexer_topk_decode",
    ]
    torch.testing.assert_close(captured_kw_w[-1], kw24[:, dim:])


def test_tep_prefill_parity_and_no_c4_contract(monkeypatch):
    """Verify TEP prefill workspace/small-ctx/Q-split/MQA-sched, fused FP8 prologues, and no-C=4."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._fp8_dg_prologue_kernels import (  # noqa: E501
        _v_up_launch_config,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._indexer_k_cache_gather_kernel import (  # noqa: E501
        TRITON_MIN_TOKENS,
        can_use_triton_kcache_gather,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__tep import (  # noqa: E501
        modeling as sm103_tep,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_radix_topk_decode import (  # noqa: E501
        DEFAULT_VERIFY_CLUSTERS,
    )

    # Portable C=4/8 through wide C=32 decode top-k verification ladder.
    assert DEFAULT_VERIFY_CLUSTERS == (4, 8, 16, 32)
    assert sm103_tep._TOPK_VERIFY_ROWS == tuple(range(4, 81, 4))
    assert not hasattr(sm103_tep, "_TOPK_VERIFY_CLUSTERS")

    # GB300-tuned V-up launch configs (BLOCK_K=128 for rows <= 128, 2 CTAs/SM for rows > 128).
    assert _v_up_launch_config(16) == (16, 128, 4, 4)
    assert _v_up_launch_config(32) == (32, 128, 4, 3)
    assert _v_up_launch_config(64) == (32, 128, 4, 3)
    assert _v_up_launch_config(128) == (64, 128, 8, 3)
    assert _v_up_launch_config(256) == (128, 64, 8, 3)

    # Triton K-cache gather rejects CPU and below-threshold windows.
    kc = torch.zeros((4, 32, 1, 132), dtype=torch.uint8)
    sm = torch.zeros((TRITON_MIN_TOKENS,), dtype=torch.int64)
    assert not can_use_triton_kcache_gather(kc, sm, sm, 0, TRITON_MIN_TOKENS, 128)
    assert not can_use_triton_kcache_gather(kc, sm, sm, 0, TRITON_MIN_TOKENS - 1, 128)

    # 2**20 workspace scaling and dynamic small-context threshold.
    def _md(max_seq_len: int, max_num_tokens: int):
        return SimpleNamespace(
            max_seq_len=max_seq_len,
            max_num_tokens=max_num_tokens,
            max_num_requests=20,
            runtime_features=SimpleNamespace(chunked_prefill=True, cache_reuse=True),
        )

    assert sm103_tep._ctx_workspace_rows(_md(1 << 20, 16384)) == 1 << 20
    assert sm103_tep._ctx_workspace_rows(_md(131072, 16384)) == 1 << 19
    assert sm103_tep._ctx_workspace_rows(_md(1 << 20, 256)) == 0
    assert sm103_tep._ctx_small_decode_threshold(32_768) == 256
    assert sm103_tep._ctx_small_decode_threshold(330_000) == 644
    assert sm103_tep._ctx_small_decode_threshold(524_288) == 1024
    assert sm103_tep._ctx_small_decode_threshold(1_048_576) == 2048

    def _target(tp_rank: int = 0, tp_size: int = 4, ctx_ws_rows: int = 1024):
        t = sm103_tep.PrefillTarget.__new__(sm103_tep.PrefillTarget)
        t.core = SimpleNamespace(
            tp_rank=tp_rank,
            tp_size=tp_size,
            ctx_workspace_rows=ctx_ws_rows,
            lat_dim=576,
            heads=64 // tp_size,
            v_dim=128,
            kv_lora=512,
            idx_heads=32,
            idx_dim=128,
            idx_topk=2048,
            prefill_logits_budget=1 << 28,
            _max_ctx_len=1 << 20,
            _mla_decode=object(),
        )
        t._ws_profiled = False
        t._gvr_ws = object()
        return t

    dev = torch.device("cpu")
    t0 = _target()
    ctx_small = t0._ctx_workspace(
        dict(
            num_contexts=1,
            ctx_cached_tokens=436,
            num_ctx_tokens=64,
            cu_ctx_kv=torch.tensor([0, 500], dtype=torch.int64),
        ),
        64,
        dev,
    )
    assert ctx_small.ws_buf is None and ctx_small.sched == {}
    assert not hasattr(t0, "_ws_buf") and not hasattr(sm103_tep.PrefillTarget, "_scratch")

    # TP4 local Q-split partitions tc=5755 across 2 blocks cleanly and caches mqa_logits_schedule once.
    blocks = [
        SimpleNamespace(
            token_start=0,
            token_end=3000,
            k_token_start=0,
            k_token_end=330_000,
            cu_seqlen_ks=torch.arange(0, 3000, dtype=torch.int32),
            cu_seqlen_ke=torch.arange(0, 3000, dtype=torch.int32) + 10,
        ),
        SimpleNamespace(
            token_start=3000,
            token_end=5755,
            k_token_start=330_000,
            k_token_end=660_000,
            cu_seqlen_ks=torch.arange(3000, 5755, dtype=torch.int32),
            cu_seqlen_ke=torch.arange(3000, 5755, dtype=torch.int32) + 10,
        ),
    ]
    covered = []
    for rank in range(4):
        tr = _target(tp_rank=rank, tp_size=4)
        st = dict(indexer_prefill_q_split=None, indexer_blocks=blocks)
        qs = tr._ctx_q_split(st, 5755)
        assert qs is not None and qs.local_split and qs.q_sizes is None
        for pb in tr._ix_plan(st, qs):
            for lo, hi, ks, _ in pb.tiles:
                assert qs.q_begin <= lo < hi <= qs.q_end
                assert torch.equal(ks, torch.arange(lo, hi, dtype=torch.int32))
                covered.extend(range(lo, hi))
    assert covered == list(range(5755))

    # _select_ctx builds mqa_logits_schedule once per step and reuses it across layers.
    sched_calls = 0
    mqa_calls = 0

    def _fake_gather(*a):
        return torch.empty((16, 128), dtype=torch.float8_e4m3fn), torch.ones((16, 1))

    def _fake_sched(*a):
        nonlocal sched_calls
        sched_calls += 1
        return torch.zeros(4, dtype=torch.int32)

    def _fake_mqa(*a, **kw):
        nonlocal mqa_calls
        mqa_calls += 1
        assert kw["clean_logits"] is True and kw["schedule_meta"] is not None
        return torch.zeros((a[0].shape[0], 16))

    monkeypatch.setattr(sm103_tep, "indexer_k_cache_gather_op", _fake_gather)
    monkeypatch.setattr(sm103_tep, "mqa_logits_schedule", _fake_sched)
    monkeypatch.setattr(sm103_tep, "fp8_mqa_logits", _fake_mqa)
    monkeypatch.setattr(sm103_tep, "cute_dsl_gvr_topk_prefill", lambda *a: None)

    small_block = SimpleNamespace(
        token_start=0,
        token_end=8,
        k_token_start=0,
        k_token_end=16,
        cu_seqlen_ks=torch.zeros(8, dtype=torch.int32),
        cu_seqlen_ke=torch.full((8,), 16, dtype=torch.int32),
    )
    step_ctx = dict(
        indexer_blocks=[small_block],
        slot_mapping_fp8_fullkv=None,
        slot_mapping_scale_fullkv=None,
    )
    q_fp8 = torch.empty((8, 32, 128), dtype=torch.float8_e4m3fn)
    weights = torch.ones((8, 32), dtype=torch.float32)
    topk_buf = torch.empty((8, 2048), dtype=torch.int32)
    t0._select_ctx(step_ctx, None, q_fp8, weights, topk_buf)
    t0._select_ctx(step_ctx, None, q_fp8, weights, topk_buf)
    assert sched_calls == 1 and mqa_calls == 2
