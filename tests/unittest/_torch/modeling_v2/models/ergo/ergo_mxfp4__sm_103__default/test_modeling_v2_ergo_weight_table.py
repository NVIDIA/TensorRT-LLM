# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the Ergo weight table: each rank's share of the checkpoint.

The layouts the route admits shard the weights five ways: attention TP over 4 or 8 ranks, and
attention DP with the experts over 4, 8 or 16 ranks. `SHARDINGS` writes out a rank's share
under each. A rank that loads the wrong rows computes a plausible wrong answer and no kernel
notices, so each claim below is checked on every rank of every sharding:

* the table, at the model's own numbers, turns every checkpoint tensor into the share it
  declares, and names every checkpoint tensor exactly once;
* `declare` and `manifest` name the same weights;
* `load` reads a rank's experts and nothing else of an expert stack, fills every weight, and
  refuses a checkpoint key the table does not name;
* under attention TP the ranks' q, k and v rows of `wqkv` and columns of `wo` partition the
  heads, and under attention DP every rank holds every head;
* the ranks' expert windows partition the experts;
* under attention TP the dense block and the shared expert are split along their intermediate
  dimension, so the ranks' partial outputs add up to the unsplit product, and under attention
  DP every rank holds both whole;
* the router and the shared expert, stored `[in, out]`, are loaded `[out, in]`.

`checkpoint_layout` restates the checkpoint's tensors (names, shapes, dtypes) for a config.
The load tests use a small config whose matrices are all non-square, so a transposed or
mis-sliced weight fails on shape before it fails on values.

No GPU. The two MXFP4 expert transforms (`kernel_weights`, `kernel_scales`) call FlashInfer's
row shuffles, which keep a stack's shape and reorder rows inside one expert. They are replaced
by the identity here: this file checks which experts a rank holds, not the kernel's row order.
"""

import re
from types import SimpleNamespace
from typing import NamedTuple

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.ergo.ergo_mxfp4__sm_103__default import weights as w
from tensorrt_llm._torch.modeling_v2.models.ergo.routing import _LAYOUTS
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

U8, BF16, F32, F64 = torch.uint8, torch.bfloat16, torch.float32, torch.float64
TABLE = w.MODEL_WEIGHTS
_EXPERT_STACKS = ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale")


class _Share(NamedTuple):
    """What one rank holds."""

    q_heads: int
    kv_heads: int
    experts: int
    shared: int  # intermediate units of the shared expert
    dense: int  # intermediate units of the dense block


class _Sharding(NamedTuple):
    """One way the admitted layouts shard the weights, with a rank's share written out."""

    name: str
    ranks: int
    attention_dp: bool
    model: _Share  # of the model's 64 q heads, 8 kv heads, 256 experts, 8192 and 32768 units
    small: _Share  # of `_small_cfg`'s 24 q heads, 8 kv heads, 16 experts, 24 and 40 units
    lm_head_rows: int  # rows of `_small_cfg`'s 43-row LM head the shell builds on a rank

    def mapping(self, rank: int) -> Mapping:
        return Mapping(
            world_size=self.ranks,
            rank=rank,
            tp_size=self.ranks,
            moe_tp_size=1,
            moe_ep_size=self.ranks,
            enable_attention_dp=self.attention_dp,
        )

    def part(self, rank: int) -> int:
        """Which part of a dimension split over attention TP `rank` holds.

        Under attention DP nothing but the experts is split: every rank holds the only part.
        """
        return 0 if self.attention_dp else rank


# Under attention TP the LM head is vocab-parallel, 43 rows rounded up to 11 or 6 a rank.
# Under attention DP the shell builds it whole.
_TP4 = _Sharding("tp4", 4, False, _Share(16, 2, 64, 2048, 8192), _Share(6, 2, 4, 6, 10), 11)
_TP8 = _Sharding("tp8", 8, False, _Share(8, 1, 32, 1024, 4096), _Share(3, 1, 2, 3, 5), 6)
_DP4 = _Sharding("dp4", 4, True, _Share(64, 8, 64, 8192, 32768), _Share(24, 8, 4, 24, 40), 43)
_DP8 = _Sharding("dp8", 8, True, _Share(64, 8, 32, 8192, 32768), _Share(24, 8, 2, 24, 40), 43)
_DP16 = _Sharding("dp16", 16, True, _Share(64, 8, 16, 8192, 32768), _Share(24, 8, 1, 24, 40), 43)
SHARDINGS = (_TP4, _TP8, _DP4, _DP8, _DP16)

_each_sharding = pytest.mark.parametrize(
    "sharding", [pytest.param(sharding, id=sharding.name) for sharding in SHARDINGS]
)
# The first and the last rank of a sharding: the two ends of every window. The partition and
# sum tests below load every rank.
_end_ranks = pytest.mark.parametrize(
    "sharding, rank",
    [
        pytest.param(sharding, rank, id=f"{sharding.name}-rank{rank}")
        for sharding in SHARDINGS
        for rank in (0, sharding.ranks - 1)
    ],
)


@pytest.fixture(autouse=True)
def _on_cpu(monkeypatch):
    """Run `load` without CUDA, with the FlashInfer row shuffles replaced by the identity."""
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: None)
    monkeypatch.setattr(w, "kernel_weights", lambda packed: packed)
    monkeypatch.setattr(w, "kernel_scales", lambda scales: scales)


def _model_cfg() -> SimpleNamespace:
    """The fields of the checkpoint's config.json that `dims` reads."""
    return SimpleNamespace(
        num_hidden_layers=64,
        num_dense_blocks=1,
        hidden_size=8192,
        head_dim=128,
        num_attention_heads=64,
        num_key_value_heads=8,
        num_experts=256,
        num_experts_per_tok=8,
        moe_intermediate_size=4096,
        shared_intermediate_size=8192,
        first_dense_intermediate_size=32768,
        vocab_size=262144,
    )


def _small_cfg(**overrides) -> SimpleNamespace:
    """One dense layer and two MoE layers, small enough to load, every matrix non-square.

    24 q heads and 8 kv heads (8 wide each), 16 experts, 24 shared-expert units, 40 dense units
    and a 43-row vocabulary: every width but the vocabulary splits over 4 and 8 ranks, and the
    experts over 16. `SHARDINGS` lists a rank's share.
    """
    fields = dict(
        num_hidden_layers=3,
        num_dense_blocks=1,
        hidden_size=64,
        head_dim=8,
        num_attention_heads=24,
        num_key_value_heads=8,
        num_experts=16,
        num_experts_per_tok=2,
        moe_intermediate_size=96,
        shared_intermediate_size=24,
        first_dense_intermediate_size=40,
        vocab_size=43,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def checkpoint_layout(cfg) -> dict:
    """name -> (shape, dtype) of the checkpoint's tensors for the config `cfg`.

    GEMM weights are `[out, in]`, except the router kernel and the shared expert's two
    projections, which are `[in, out]`.
    """
    h, hd = cfg.hidden_size, cfg.head_dim
    q, kv = cfg.num_attention_heads * hd, cfg.num_key_value_heads * hd
    e, i = cfg.num_experts, cfg.moe_intermediate_size
    shared, dense = cfg.shared_intermediate_size, cfg.first_dense_intermediate_size
    out = {
        "tok_embeddings.weight": ((cfg.vocab_size, h), F32),
        "norm.weight": ((h,), F32),
        "output.weight": ((cfg.vocab_size, h), BF16),
    }
    for layer in range(cfg.num_hidden_layers):
        p = f"layers.{layer}"
        a, f = f"{p}.attention", f"{p}.feed_forward"
        out.update({
            f"{p}.attention_norm.weight": ((h,), F32),
            f"{a}.wqkv.weight": ((q + 2 * kv, h), BF16),
            f"{a}.q_norm.weight": ((hd,), F32),
            f"{a}.k_norm.weight": ((hd,), F32),
            f"{a}.wo.weight": ((h, q), BF16),
            f"{p}.post_attention_norm.weight": ((h,), F32),
            f"{p}.post_attention_residual.scale": ((h,), F32),
            f"{p}.ffn_norm.weight": ((h,), F32),
            f"{p}.post_ffn_norm.weight": ((h,), F32),
            f"{p}.post_ffn_residual.scale": ((h,), F32),
        })  # fmt: skip
        if layer < cfg.num_dense_blocks:
            out[f"{f}.up.weight"] = ((dense, h), BF16)
            out[f"{f}.down.weight"] = ((h, dense), BF16)
            continue
        out.update({
            f"{f}.gate_kernel": ((h, e), BF16),
            f"{f}.router_bias": ((e,), F32),
            f"{f}.up_proj": ((e, i, h // 2), U8),
            f"{f}.up_proj_scale": ((e, i, h // 32), U8),
            f"{f}.down_proj": ((e, h, i // 2), U8),
            f"{f}.down_proj_scale": ((e, h, i // 32), U8),
            f"{f}.expert_output_norm.scale": ((e, h), F32),
            f"{f}.shared_up_proj": ((h, shared), BF16),
            f"{f}.shared_down_proj": ((shared, h), BF16),
            f"{f}.shared_expert_output_norm.scale": ((h,), F32),
        })  # fmt: skip
    return out


def _core(cfg, sharding: _Sharding, rank: int, load_balancer=None) -> SimpleNamespace:
    """The configuration surface `dims` reads, on rank `rank` of `sharding`."""
    core = SimpleNamespace(
        model_config=SimpleNamespace(
            pretrained_config=cfg,
            mapping=sharding.mapping(rank),
            torch_dtype=BF16,
            moe_load_balancer=load_balancer,
        )
    )
    core.dims = TABLE.dims(core)
    return core


def _block(part: int, width: int) -> list[int]:
    """The indices of part `part` of a dimension split into contiguous parts `width` wide."""
    return list(range(part * width, (part + 1) * width))


def _channels(heads: list[int], head_dim: int) -> list[int]:
    """The rows of `wqkv`, or the columns of `wo`, of the given heads: `head_dim` a head."""
    return [head * head_dim + i for head in heads for i in range(head_dim)]


def test_the_shardings_are_those_of_the_layouts_the_route_admits():
    """A layout the route admits needs its sharding checked here.

    A layout is `(world_size, nodes, attention_dp, moe_tp, moe_ep)`. The node count does not
    change a rank's share.
    """
    admitted = {(world, dp, moe_tp, moe_ep) for world, _nodes, dp, moe_tp, moe_ep in _LAYOUTS}
    assert admitted == {(s.ranks, s.attention_dp, 1, s.ranks) for s in SHARDINGS}


@_end_ranks
def test_dims_split_the_model_evenly(sharding, rank):
    d = _core(_model_cfg(), sharding, rank).dims
    share = sharding.model
    q, kv = 128 * share.q_heads, 128 * share.kv_heads
    assert (d.num_layers, d.num_dense, d.hidden, d.vocab, d.top_k) == (64, 1, 8192, 262144, 8)
    assert (d.attn_tp, d.attn_tp_rank) == (
        (1, 0) if sharding.attention_dp else (sharding.ranks, rank)
    )
    assert (d.heads_q, d.heads_kv, d.q_width, d.kv_width) == (share.q_heads, share.kv_heads, q, kv)
    assert (d.local_experts, d.expert_offset, d.inter) == (
        share.experts,
        share.experts * rank,
        4096,
    )
    assert (d.shared_local, d.dense_local) == (share.shared, share.dense)
    shapes = {entry.name: entry.shape(d) for entry in TABLE.WEIGHTS}
    assert shapes["embed"] == (262144, 8192)
    assert shapes["qkv"] == (q + 2 * kv, 8192)
    assert shapes["o"] == (8192, q)
    assert (shapes["dense_up"], shapes["dense_down"]) == ((share.dense, 8192), (8192, share.dense))
    assert (shapes["router"], shapes["router_bias"]) == ((256, 8192), (256,))
    assert shapes["fc1_w"] == (share.experts, 4096, 4096)
    assert shapes["fc1_s"] == (share.experts, 4096, 256)
    assert shapes["fc2_w"] == (share.experts, 8192, 2048)
    assert shapes["fc2_s"] == (share.experts, 8192, 128)
    assert shapes["expert_norm"] == (share.experts, 8192)
    assert shapes["shared_up"] == (share.shared, 8192)
    assert shapes["shared_down"] == (8192, share.shared)


@pytest.mark.parametrize(
    "field, value",
    [
        ("num_attention_heads", 18),
        ("num_key_value_heads", 6),
        ("num_experts", 18),
        ("shared_intermediate_size", 26),
        ("first_dense_intermediate_size", 42),
    ],
)
def test_dims_refuses_a_width_that_does_not_split_over_four_ranks(field, value):
    with pytest.raises(AssertionError, match=f"{field} {value} does not split"):
        _core(_small_cfg(**{field: value}), _TP4, 0)


def test_under_attention_dp_only_the_experts_have_to_split():
    """Whole attention, dense and shared-expert weights need no even split."""
    odd = dict(
        num_attention_heads=18,
        num_key_value_heads=6,
        shared_intermediate_size=26,
        first_dense_intermediate_size=42,
    )
    d = _core(_small_cfg(**odd), _DP4, 3).dims
    assert (d.heads_q, d.heads_kv, d.shared_local, d.dense_local) == (18, 6, 26, 42)
    with pytest.raises(AssertionError, match="num_experts 18 does not split over MoE EP 4"):
        _core(_small_cfg(num_experts=18), _DP4, 0)


@_each_sharding
def test_every_entry_transforms_to_its_declared_share(sharding):
    """At the model's shape, on meta tensors: only shapes and dtypes, no memory.

    A share has the same shape on every rank; the last rank's windows end at the tensors' ends.
    """
    cfg = _model_cfg()
    core = _core(cfg, sharding, sharding.ranks - 1)
    d = core.dims
    layout = checkpoint_layout(cfg)
    # The checkpoint's index lists 1275 tensors.
    assert len(layout) == 1275
    used = set()
    for key, (ckpt_key, entry) in TABLE.manifest(core).items():
        assert ckpt_key in layout, f"{key}: {ckpt_key} is not a checkpoint tensor"
        assert ckpt_key not in used, f"{ckpt_key} is read twice"
        used.add(ckpt_key)
        shape, dtype = layout[ckpt_key]
        src = torch.empty(shape, dtype=dtype, device="meta")
        if entry.window is not None:
            src = src[entry.window(d)]
        if entry.transform is not None:
            src = entry.transform(src, core)
        assert tuple(src.shape) == tuple(entry.shape(d)), (key, tuple(src.shape), entry.shape(d))
        assert src.dtype == (entry.dtype or d.dtype), (key, src.dtype)
    # `load` reads the LM head itself, at the rows the shell built.
    used.add("output.weight")
    assert used == set(layout), sorted(set(layout) ^ used)[:8]


@_each_sharding
def test_declare_and_manifest_name_the_same_weights(sharding):
    core = _core(_small_cfg(), sharding, 0)
    d = core.dims
    declared = TABLE.declare(d)
    manifest = TABLE.manifest(core)
    assert set(declared.keys()) == set(manifest)
    # embed and final_norm; 10 weights on each of 3 layers; 2 dense weights; 10 on each MoE layer.
    assert len(declared) == 2 + 3 * 10 + 2 + 2 * 10
    for key, (ckpt_key, entry) in manifest.items():
        assert ckpt_key, key
        param = declared[key]
        assert tuple(param.shape) == tuple(entry.shape(d)), key
        assert param.dtype == (entry.dtype or BF16), key
        assert not param.requires_grad, key


class _RecordingCheckpoint:
    """The engine's lazy checkpoint view (`view[name][rows]` reads only those rows), recording."""

    def __init__(self, tensors):
        self.tensors = tensors
        self.reads = []

    def __contains__(self, name):
        return name in self.tensors

    def keys(self):
        return self.tensors.keys()

    def __getitem__(self, name):
        return _RecordedTensor(self, name)


class _RecordedTensor:
    def __init__(self, checkpoint: _RecordingCheckpoint, name: str):
        self.checkpoint, self.name = checkpoint, name

    def __getitem__(self, rows):
        self.checkpoint.reads.append((self.name, rows))
        return self.checkpoint.tensors[self.name][rows]


def _random_checkpoint(cfg, seed: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    out = {}
    for name, (shape, dtype) in checkpoint_layout(cfg).items():
        if dtype == U8:
            out[name] = torch.randint(0, 256, shape, generator=g, dtype=U8)
        else:
            out[name] = torch.randn(shape, generator=g).to(dtype)
    return out


def _load(
    cfg,
    sharding: _Sharding,
    rank: int,
    tensors: dict,
    lm_head_rows: int | None = None,
    *,
    load_balancer=None,
):
    """Load `tensors` into the share of rank `rank` of `sharding`, every value poisoned first.

    Returns the parts of the engine model `load` fills, and the recording checkpoint view.
    """
    core = _core(cfg, sharding, rank, load_balancer)
    core.w = TABLE.declare(core.dims)
    if lm_head_rows is None:
        lm_head_rows = sharding.lm_head_rows
    lm_head = torch.nn.Parameter(
        torch.empty(lm_head_rows, cfg.hidden_size, dtype=BF16), requires_grad=False
    )
    for param in [*core.w.values(), lm_head]:
        param.data.fill_(0x7F if param.dtype == U8 else float("nan"))
    model = SimpleNamespace(model=core, lm_head=SimpleNamespace(weight=lm_head))
    checkpoint = _RecordingCheckpoint(tensors)
    TABLE.load(model, checkpoint)
    return model, checkpoint


@_end_ranks
def test_load_reads_this_ranks_share_and_fills_every_weight(sharding, rank):
    cfg = _small_cfg()
    tensors = _random_checkpoint(cfg, seed=rank)
    model, checkpoint = _load(cfg, sharding, rank, tensors)
    core = model.model
    d = core.dims

    reads = dict(checkpoint.reads)
    assert len(reads) == len(checkpoint.reads), "a checkpoint tensor was read twice"
    assert set(reads) == set(tensors), "load must consume every checkpoint key"
    for key, (ckpt_key, entry) in TABLE.manifest(core).items():
        want = entry.window(d) if entry.window is not None else slice(None)
        assert reads[ckpt_key] == want, (ckpt_key, reads[ckpt_key], want)
        expected = tensors[ckpt_key][want]
        if entry.transform is not None:
            expected = entry.transform(expected, core)
        assert torch.equal(core.w[key].data, expected), key

    # An expert stack is read at this rank's experts only.
    local = sharding.small.experts
    experts = slice(local * rank, local * rank + local)
    for layer in (1, 2):
        for stack in (*_EXPERT_STACKS, "expert_output_norm.scale"):
            assert reads[f"layers.{layer}.feed_forward.{stack}"] == experts, (layer, stack)

    # A vocab-parallel LM head takes this rank's rows, and rows past the vocabulary are zero.
    # A whole one takes every row.
    rows = sharding.lm_head_rows
    start = 0 if sharding.attention_dp else rows * rank
    end = min(start + rows, 43)
    assert reads["output.weight"] == slice(start, end)
    head = model.lm_head.weight.data
    assert torch.equal(head[: end - start], tensors["output.weight"][start:end])
    assert not head[end - start :].any(), "rows past the vocabulary must be zero"


def test_an_unsplit_lm_head_takes_the_whole_vocabulary():
    cfg = _small_cfg()
    tensors = _random_checkpoint(cfg, seed=0)
    model, checkpoint = _load(cfg, _TP4, 2, tensors, lm_head_rows=cfg.vocab_size)
    assert dict(checkpoint.reads)["output.weight"] == slice(0, 43)
    assert torch.equal(model.lm_head.weight.data, tensors["output.weight"])


def test_load_refuses_an_lm_head_with_fewer_rows_than_the_vocabulary():
    """Only the rows past the vocabulary are zero. A 42-row `output.weight` would leave token
    42 of the 43 a zero row on the last rank."""
    cfg = _small_cfg()
    tensors = _random_checkpoint(cfg, seed=0)
    tensors["output.weight"] = tensors["output.weight"][:42]
    with pytest.raises(ValueError, match=r"output\.weight has .* fewer rows than .* 43"):
        _load(cfg, _TP4, _TP4.ranks - 1, tensors)


def test_the_q_and_k_norm_weights_come_from_their_own_checkpoint_keys():
    """Named here and not through the manifest: the two have one shape and one dtype, so a
    table that swapped their keys would load, and pass the manifest checks above."""
    cfg = _small_cfg()
    tensors = _random_checkpoint(cfg, seed=0)
    model, _ = _load(cfg, _TP4, 0, tensors)
    for layer in range(cfg.num_hidden_layers):
        q, k = (tensors[f"layers.{layer}.attention.{name}.weight"] for name in ("q_norm", "k_norm"))
        assert not torch.equal(q, k)
        assert torch.equal(model.model.w[f"l{layer}_q_norm"].data, q), layer
        assert torch.equal(model.model.w[f"l{layer}_k_norm"].data, k), layer


def test_load_refuses_a_checkpoint_key_the_table_does_not_name():
    cfg = _small_cfg()
    tensors = _random_checkpoint(cfg, seed=0)
    extra = "layers.0.attention.extra.weight"
    tensors[extra] = torch.zeros(2, 2)
    with pytest.raises(ValueError, match="unconsumed checkpoint keys.*" + re.escape(extra)):
        _load(cfg, _TP4, 0, tensors)


def test_load_refuses_a_checkpoint_without_a_named_key():
    cfg = _small_cfg()
    tensors = _random_checkpoint(cfg, seed=0)
    missing = "layers.1.feed_forward.router_bias"
    del tensors[missing]
    with pytest.raises(ValueError, match="checkpoint key missing: " + re.escape(missing)):
        _load(cfg, _TP4, 0, tensors)


@_each_sharding
def test_attention_shards_partition_the_heads(sharding):
    """Under attention TP each head is held by exactly one rank; under attention DP by all.

    `wqkv` stacks 24 q heads, then 8 k heads, then 8 v heads along its rows, 8 rows a head.
    `wo` has 8 input columns a q head. The heads a rank holds are written out from `SHARDINGS`,
    and its weights must be exactly their rows and columns of the checkpoint.
    """
    cfg = _small_cfg()
    tensors = _random_checkpoint(cfg, seed=0)
    wqkv = tensors["layers.1.attention.wqkv.weight"]
    wo = tensors["layers.1.attention.wo.weight"]
    assert (tuple(wqkv.shape), tuple(wo.shape)) == ((320, 64), (64, 192))
    share = sharding.small

    qkv, o = [], []
    for rank in range(sharding.ranks):
        weights = _load(cfg, sharding, rank, tensors)[0].model.w
        q = _block(sharding.part(rank), share.q_heads)
        kv = _block(sharding.part(rank), share.kv_heads)
        # In `wqkv` the k heads follow the 24 q heads, and the v heads the 8 k heads.
        stacked = q + [24 + head for head in kv] + [32 + head for head in kv]
        assert torch.equal(weights["l1_qkv"].data, wqkv[_channels(stacked, 8)]), rank
        # The output projection keeps the columns of the same q heads.
        assert torch.equal(weights["l1_o"].data, wo[:, _channels(q, 8)]), rank
        qkv.append(weights["l1_qkv"].data)
        o.append(weights["l1_o"].data)
    if sharding.attention_dp:
        assert all(torch.equal(rows, wqkv) for rows in qkv)
        assert all(torch.equal(cols, wo) for cols in o)
    else:
        # Put together in rank order, the ranks' q, k and v rows are `wqkv`, each row once.
        q_rows, kv_rows = 8 * share.q_heads, 8 * share.kv_heads
        q = [rows[:q_rows] for rows in qkv]
        k = [rows[q_rows : q_rows + kv_rows] for rows in qkv]
        v = [rows[q_rows + kv_rows :] for rows in qkv]
        assert torch.equal(torch.cat(q + k + v), wqkv)
        assert torch.equal(torch.cat(o, dim=1), wo)


@_each_sharding
def test_expert_windows_partition_the_experts(sharding):
    """Each expert's operands and its output-norm scale are held by exactly one rank."""
    cfg = _small_cfg()
    tensors = _random_checkpoint(cfg, seed=0)
    f = "layers.2.feed_forward"
    ids = torch.arange(16)
    for stack in _EXPERT_STACKS:
        tensors[f"{f}.{stack}"] = ids.to(U8)[:, None, None].expand_as(tensors[f"{f}.{stack}"])
    tensors[f"{f}.expert_output_norm.scale"] = ids.to(F32)[:, None].expand(16, 64)
    local = sharding.small.experts

    held = []
    for rank in range(sharding.ranks):
        weights = _load(cfg, sharding, rank, tensors)[0].model.w
        want = ids[local * rank : local * rank + local]
        for name in ("fc1_w", "fc1_s", "fc2_w", "fc2_s"):
            stack = weights[f"l2_{name}"].data
            assert stack.shape[0] == local, name
            assert (stack == want.to(U8)[:, None, None]).all(), (rank, name)
        norm = want.to(F32)[:, None].expand(local, 64)
        assert torch.equal(weights["l2_expert_norm"].data, norm)
        held += want.tolist()
    assert held == list(range(16))


def _relu2(x: torch.Tensor) -> torch.Tensor:
    return torch.relu(x).square()


@_each_sharding
def test_split_feed_forwards_sum_to_the_unsplit_product(sharding):
    """The ranks' `down(relu2(up(x)))` over their own intermediate units add up to the whole.

    The activation acts on each unit alone, so the sum over units splits into the ranks'
    partial sums; the model completes them with an all-reduce. Under attention DP nothing is
    summed: each rank's product is the whole one. Computed in fp64.
    """
    cfg = _small_cfg()
    tensors = _random_checkpoint(cfg, seed=7)
    x = torch.randn(5, cfg.hidden_size, dtype=F64, generator=torch.Generator().manual_seed(11))
    share = sharding.small

    # The dense block is stored [out, in]: up [40, 64], down [64, 40].
    up = tensors["layers.0.feed_forward.up.weight"].double()
    down = tensors["layers.0.feed_forward.down.weight"].double()
    dense = _relu2(x @ up.t()) @ down.t()
    # The shared expert is stored [in, out]: up [64, 24], down [24, 64].
    shared_up = tensors["layers.1.feed_forward.shared_up_proj"].double()
    shared_down = tensors["layers.1.feed_forward.shared_down_proj"].double()
    shared = _relu2(x @ shared_up) @ shared_down

    dense_parts, shared_parts = [], []
    for rank in range(sharding.ranks):
        weights = _load(cfg, sharding, rank, tensors)[0].model.w
        # Loaded weights are [out, in] at this rank's units.
        rank_up, rank_down = weights["l0_dense_up"].double(), weights["l0_dense_down"].double()
        assert (tuple(rank_up.shape), tuple(rank_down.shape)) == (
            (share.dense, 64),
            (64, share.dense),
        )
        dense_parts.append(_relu2(x @ rank_up.t()) @ rank_down.t())
        rank_up, rank_down = weights["l1_shared_up"].double(), weights["l1_shared_down"].double()
        assert (tuple(rank_up.shape), tuple(rank_down.shape)) == (
            (share.shared, 64),
            (64, share.shared),
        )
        shared_parts.append(_relu2(x @ rank_up.t()) @ rank_down.t())
    if not sharding.attention_dp:
        dense_parts, shared_parts = [sum(dense_parts)], [sum(shared_parts)]
    for total in dense_parts:
        torch.testing.assert_close(total, dense, rtol=1e-9, atol=1e-9)
    for total in shared_parts:
        torch.testing.assert_close(total, shared, rtol=1e-9, atol=1e-9)


@_each_sharding
def test_router_and_shared_expert_are_loaded_out_by_in(sharding):
    """The checkpoint stores these three `[in, out]`; the GEMM op reads `[out, in]`."""
    cfg = _small_cfg()
    tensors = _random_checkpoint(cfg, seed=3)
    f = "layers.2.feed_forward"
    gate = tensors[f"{f}.gate_kernel"]
    shared_up, shared_down = tensors[f"{f}.shared_up_proj"], tensors[f"{f}.shared_down_proj"]
    assert (tuple(gate.shape), tuple(shared_up.shape)) == ((64, 16), (64, 24))
    assert tuple(shared_down.shape) == (24, 64)
    up = tensors["layers.0.feed_forward.up.weight"]
    down = tensors["layers.0.feed_forward.down.weight"]
    share = sharding.small

    for rank in range(sharding.ranks):
        weights = _load(cfg, sharding, rank, tensors)[0].model.w
        # The router is replicated: all 16 experts' rows on every rank.
        assert torch.equal(weights["l2_router"].data, gate.t())
        # A rank's units of the shared expert: all 24 under attention DP.
        units = _block(sharding.part(rank), share.shared)
        assert torch.equal(weights["l2_shared_up"].data, shared_up[:, units].t())
        assert torch.equal(weights["l2_shared_down"].data, shared_down[units, :].t())
        # The dense block is already [out, in]: a rank's units are rows of up, columns of down.
        units = _block(sharding.part(rank), share.dense)
        assert torch.equal(weights["l0_dense_up"].data, up[units, :])
        assert torch.equal(weights["l0_dense_down"].data, down[:, units])


@pytest.mark.parametrize("rank", [0, 7])
def test_static_replica_load_reads_both_expert_windows_in_slot_order(rank):
    from tensorrt_llm.llmapi.llm_args import MoeLoadBalancerConfig

    cfg = _small_cfg()
    tensors = _random_checkpoint(cfg, 481)
    local = cfg.num_experts // 8
    slots = [
        block * local + n for r in range(8) for block in (r, (r - 1) % 8) for n in range(local)
    ]
    lb = MoeLoadBalancerConfig(
        num_slots=2 * cfg.num_experts,
        initial_global_assignments={i: slots for i in range(1, cfg.num_hidden_layers)},
    )
    model, checkpoint = _load(cfg, _TP8, rank, tensors, load_balancer=lb)
    for i in range(1, cfg.num_hidden_layers):
        for role, source in (
            ("fc1_w", "up_proj"),
            ("fc1_s", "up_proj_scale"),
            ("fc2_w", "down_proj"),
            ("fc2_s", "down_proj_scale"),
            ("expert_norm", "expert_output_norm.scale"),
        ):
            key = f"layers.{i}.feed_forward.{source}"
            intervals = [slice(r * local, (r + 1) * local) for r in (rank, (rank - 1) % 8)]
            assert [window for name, window in checkpoint.reads if name == key] == intervals
            assert torch.equal(
                model.model.w[f"l{i}_{role}"], torch.cat([tensors[key][sl] for sl in intervals])
            )
