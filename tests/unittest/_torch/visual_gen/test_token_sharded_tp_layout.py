# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU tests for token-sharded TP as a layout: the model's sharder and the converter.

No process group: the sharder uses a simulated helper whose plan is already cached, so
``shard`` runs no collective (``gather`` is covered by the gloo tests in
``multi_gpu/test_token_sharded_tp_collectives.py``).
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from token_sharded_tp_test_utils import padded_rows, simulated_helper

from tensorrt_llm._torch.distributed.ops import AllReduce
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modules import linear as linear_module
from tensorrt_llm._torch.modules.linear import Linear, TensorParallelMode
from tensorrt_llm._torch.modules.mlp import MLP
from tensorrt_llm._torch.visual_gen.attention.attention import Attention, QKVMode
from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping
from tensorrt_llm._torch.visual_gen.models.modeling import BaseDiffusionModel
from tensorrt_llm._torch.visual_gen.models.wan.transformer_wan import WanBlock
from tensorrt_llm._torch.visual_gen.modules.rms_norm import RMSNormTPAware
from tensorrt_llm._torch.visual_gen.parallel.token_sharded_modules import (
    TokenShardedAdapter,
    TokenShardedColumn,
    TokenShardedMLP,
    TokenShardedRow,
    classify,
    convert_to_token_sharded_tp,
)
from tensorrt_llm._torch.visual_gen.parallel.token_sharded_tp import (
    TokenShardedSequenceSharder,
    TokenShardedTP,
    TokenShardPlan,
)
from tensorrt_llm._torch.visual_gen.utils import SequenceSharder
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.visual_gen.args import AttentionConfig, ParallelConfig

pytestmark = pytest.mark.cpu_only

# (1, 5, 4): the last rank holds only padding.
_SHAPES = [(1, 6, 2), (1, 5, 2), (2, 8, 2), (2, 9, 4), (3, 7, 2), (2, 9, 3), (1, 5, 4)]


def _token_sharded(batch, seq, tp, rank):
    plan = TokenShardPlan.build(batch, seq, tp, rank)
    return TokenShardedSequenceSharder(simulated_helper(plan)), plan


def _sample_ids(batch, seq, dim=4):
    """[B, S, dim] whose every value is its sample index + 1 (pad rows stay 0)."""
    return (torch.arange(batch, dtype=torch.float32) + 1).view(batch, 1, 1).expand(batch, seq, dim)


# =============================================================================
# Stream and per-token tables: this rank's rows, as sample groups
# =============================================================================


@pytest.mark.parametrize("batch,seq,tp", _SHAPES)
def test_shard_gives_each_rank_its_rows_as_sample_groups(batch, seq, tp):
    x = torch.randn(batch, seq, 4)
    ids = _sample_ids(batch, seq)
    for rank in range(tp):
        sharder, plan = _token_sharded(batch, seq, tp, rank)
        rows = padded_rows(x, plan)[plan.row_start : plan.row_start + plan.local_rows]
        got = sharder.shard(x, dim=1)
        assert got.dim() == 3 and got.shape[-1] == 4
        assert got.shape[0] * got.shape[1] == plan.local_rows
        assert torch.equal(got.reshape(-1, 4), rows)
        # Each [g, D] group holds rows of one sample (or that sample's padding), so a
        # per-sample [n, 1, D] table broadcasts over the shard as over [B, S, D].
        for group in sharder.shard(ids, dim=1):
            assert len(set(group[group != 0].tolist())) <= 1


@pytest.mark.parametrize("batch,seq,tp", _SHAPES)
def test_shard_per_token_table(batch, seq, tp):
    temb = torch.randn(batch, seq, 6, 8)
    for rank in range(tp):
        sharder, plan = _token_sharded(batch, seq, tp, rank)
        x_loc = sharder.shard(torch.zeros(batch, seq, 8), dim=1)
        got = sharder.shard(temb, dim=1, expected_seq_len=seq)
        rows = padded_rows(temb, plan)[plan.row_start : plan.row_start + plan.local_rows]
        assert got.shape == (*x_loc.shape[:2], 6, 8)
        assert torch.equal(got.reshape(-1, 6, 8), rows)


@pytest.mark.parametrize("batch,seq,tp", _SHAPES)
def test_shard_per_sample_matches_each_group(batch, seq, tp):
    table = torch.randn(batch, 6, 8)
    ids = _sample_ids(batch, seq)
    for rank in range(tp):
        sharder, _ = _token_sharded(batch, seq, tp, rank)
        groups = sharder.shard(ids, dim=1)
        got = sharder.shard_per_sample(table)
        assert got.shape == (groups.shape[0], 6, 8)
        for j, group in enumerate(groups):
            sample = int(group.max().item()) - 1  # this group's sample (all rows non-pad: max)
            if sample >= 0:
                assert torch.equal(got[j], table[sample])


def test_rope_stays_whole():
    """RoPE tables stay whole: attention sees all tokens after the column all-gather."""
    sharder, _ = _token_sharded(2, 8, 2, 1)
    cos, sin = torch.randn(8, 16), torch.randn(8, 16)
    rope = sharder.shard_rope((cos, sin), seq_len=8, seq_dim=0)
    assert rope[0] is cos and rope[1] is sin


def test_sequence_parallel_state_stays_inactive():
    sharder, _ = _token_sharded(2, 8, 2, 0)
    assert sharder.token_sharded_tp is True
    # Ulysses-only code (padding to multiples of size, K/V sharding) keys on these.
    assert sharder.is_active is False
    assert sharder.size == 1


def test_token_sharded_sharder_shards_only_the_sequence_dim():
    sharder, _ = _token_sharded(2, 8, 2, 0)
    assert sharder.shard(None, dim=1) is None
    other = torch.randn(2, 5, 4)  # a field whose seq axis is not the stream's
    assert sharder.shard(other, dim=1, expected_seq_len=8) is other
    with pytest.raises(ValueError, match="dim=1"):
        sharder.shard(torch.randn(8, 3), dim=0)


def test_tables_follow_the_stream_plan():
    """Only the token stream (no expected_seq_len) selects the plan; a per-token table must
    match it rather than re-plan the forward."""
    sharder, _ = _token_sharded(2, 8, 2, 0)
    sharder.shard(torch.randn(2, 8, 4), dim=1)
    with pytest.raises(ValueError, match=r"expected a \[B=2, S=8"):
        sharder.shard(torch.randn(4, 8, 6, 4), dim=1, expected_seq_len=8)


# =============================================================================
# The base SequenceSharder (Ulysses / Ring / Attention2D, or inactive) is unchanged
# =============================================================================


def test_base_sharder_keeps_per_sample_tables():
    sharder = SequenceSharder(size=2, rank=1, group=None)
    table = torch.randn(2, 6, 8)
    assert sharder.shard_per_sample(table) is table
    assert sharder.token_sharded_tp is False


def test_inactive_sharder_passes_everything_through():
    sharder = SequenceSharder(size=1, rank=0, group=None)
    t = torch.randn(2, 4, 3)
    assert sharder.shard(t, dim=1) is t
    assert sharder.shard_per_sample(t) is t
    assert sharder.gather(t, dim=1) is t
    assert sharder.token_sharded_tp is False


# =============================================================================
# The converter: which TP modules become token-sharded adapters
# =============================================================================
#
# Real TP modules need a CUDA device mesh; these toy blocks use real TRT-LLM modules built
# at TP=1 and given the TP metadata they would have at tp_size=2 (the GPU tests convert real
# Wan blocks).

_TP = 2


def _all_reduce():
    """An AllReduce module without a communicator (only its type matters here)."""
    ar = AllReduce.__new__(AllReduce)
    nn.Module.__init__(ar)
    return ar


def _as_tp(linear, mode, reduce_output=False):
    linear.tp_size, linear.tp_mode, linear.reduce_output = _TP, mode, reduce_output
    linear.all_reduce = _all_reduce() if reduce_output else None
    return linear


def _attention(qkv_mode, self_attention=False):
    attn = Attention(
        hidden_size=64,
        num_attention_heads=4,
        qkv_mode=qkv_mode,
        config=DiffusionModelConfig(),
        separate_qkv_is_self_attention=self_attention,
    )
    for name in ("qkv_proj", "to_q", "to_k", "to_v"):
        if hasattr(attn, name):
            _as_tp(getattr(attn, name), TensorParallelMode.COLUMN)
    _as_tp(attn.to_out[0], TensorParallelMode.ROW, reduce_output=True)
    return attn


def _mlp():
    mlp = MLP(
        hidden_size=64, intermediate_size=128, bias=True, dtype=torch.bfloat16, config=ModelConfig()
    )
    # The up-projection keeps the dormant AllReduce a default-built COLUMN Linear has.
    _as_tp(mlp.up_proj, TensorParallelMode.COLUMN).all_reduce = _all_reduce()
    _as_tp(mlp.down_proj, TensorParallelMode.ROW, reduce_output=True)
    return mlp


def _tp_aware_norm():
    norm = RMSNormTPAware(hidden_size=64, eps=1e-6)
    norm.allreduce = _all_reduce()  # reduces over heads within each token: stays
    return norm


class _WanLikeBlock(nn.Module):
    """Self-attention (fused QKV), cross-attention, an FFN, a TP-aware QK norm and a column
    projection of the image embeddings (Wan I2V's add_k_proj)."""

    def __init__(self):
        super().__init__()
        self.attn1 = _attention(QKVMode.FUSE_QKV)
        self.attn1.norm_q = _tp_aware_norm()
        self.attn2 = _attention(QKVMode.SEPARATE_QKV)
        self.add_k_proj = _as_tp(Linear(64, 64, dtype=torch.bfloat16), TensorParallelMode.COLUMN)
        self.ffn = _mlp()


class _Model(nn.Module):
    def __init__(self, *blocks):
        super().__init__()
        self.blocks = nn.ModuleList(blocks or [_WanLikeBlock(), _WanLikeBlock()])


_WAN_LIKE = {
    "attn1.qkv_proj": "column",
    "attn1.to_out.0": "row",
    "attn2.to_q": "column",
    "attn2.to_out.0": "row",
    "ffn": "mlp",
}


def _helper():
    return simulated_helper(TokenShardPlan.build(1, 8, _TP, 0))


def test_rules_pick_the_boundary_modules():
    assert classify(_Model()) == {
        f"blocks.{i}.{name}": kind for i in range(2) for name, kind in _WAN_LIKE.items()
    }


def test_self_attention_with_separate_projections_gathers_q_k_v():
    block = nn.Module()
    block.attn = _attention(QKVMode.SEPARATE_QKV, self_attention=True)
    assert classify(_Model(block)) == {
        "blocks.0.attn.to_q": "column",
        "blocks.0.attn.to_k": "column",
        "blocks.0.attn.to_v": "column",
        "blocks.0.attn.to_out.0": "row",
    }


def test_convert_swaps_classes_in_place():
    model = _Model()
    keys = set(model.state_dict())
    ids = {name: id(m) for name, m in model.named_modules() if not name.endswith("all_reduce")}
    convert_to_token_sharded_tp(model, _helper())
    b0, b1 = model.blocks
    row = b0.attn1.to_out[0]
    assert isinstance(row, TokenShardedRow) and isinstance(row, Linear)
    assert (row.reduce_output, row.all_reduce, row.use_fused_gemm_allreduce) == (False, None, False)
    assert isinstance(b0.attn1.qkv_proj, TokenShardedColumn)
    assert isinstance(b0.attn2.to_q, TokenShardedColumn)
    assert not isinstance(b0.attn2.to_k, TokenShardedColumn)  # reads the encoder states
    assert not isinstance(b0.add_k_proj, TokenShardedColumn)
    assert isinstance(b0.ffn, TokenShardedMLP) and isinstance(b0.ffn, MLP)
    assert type(b0.ffn.down_proj) is Linear  # converted with its MLP
    assert (b0.ffn.down_proj.reduce_output, b0.ffn.down_proj.all_reduce) == (False, None)
    assert b0.attn1.norm_q.allreduce is not None
    # Same objects and state-dict keys; one adapter class per base class.
    assert set(model.state_dict()) == keys
    assert all(id(model.get_submodule(name)) == i for name, i in ids.items())
    assert type(b0.attn1.to_out[0]) is type(b1.attn1.to_out[0]) is type(b0.attn2.to_out[0])
    with pytest.raises(ValueError, match="already token-sharded"):
        convert_to_token_sharded_tp(model, _helper())


@pytest.mark.parametrize(
    ("layout", "visual_gen", "build_supported", "nvls_supported"),
    [
        (None, True, True, True),
        ("replicated", True, True, True),
        ("token_sharded", True, True, True),
        (None, False, True, True),
        (None, True, False, True),
        (None, True, True, False),
    ],
)
def test_wan_token_sharded_tp_disables_fusion_before_weight_creation(
    monkeypatch: pytest.MonkeyPatch,
    layout: str | None,
    visual_gen: bool,
    build_supported: bool,
    nvls_supported: bool,
) -> None:
    monkeypatch.setenv("TRTLLM_GEMM_ALLREDUCE_FUSION_ENABLED", "1")
    monkeypatch.setattr(linear_module, "mpi_disabled", lambda: True)
    monkeypatch.setattr(linear_module, "ENABLE_TORCH_DIST_NVLS", build_supported)
    monkeypatch.setattr(linear_module, "get_sm_version", lambda: 90)
    monkeypatch.setattr(linear_module, "ipc_nvls_supported", lambda: nvls_supported)
    monkeypatch.setattr(torch.classes, "trtllm", SimpleNamespace(GemmAllreduceRunner=object))
    if visual_gen:
        vg_mapping = VisualGenMapping(world_size=_TP, rank=0, tp_size=_TP)
        monkeypatch.setattr(VisualGenMapping, "tp_rank", property(lambda _: 0))
        mapping = vg_mapping.to_llm_mapping()
    else:
        mapping = Mapping(world_size=_TP, rank=0, tp_size=_TP)
    assert getattr(mapping, "_supports_torch_dist_gemm_allreduce", False) is visual_gen
    monkeypatch.setattr(type(mapping), "tp_rank", property(lambda self: self.rank))
    monkeypatch.setattr(type(mapping), "tp_group_pg", property(lambda _: object()))
    config = DiffusionModelConfig(
        pretrained_config=SimpleNamespace(
            hidden_size=256, num_attention_heads=4, attention_head_dim=64, ffn_dim=256
        ),
        mapping=mapping,
        parallel=ParallelConfig(tp_size=_TP, tp_layout=layout),
        attention=AttentionConfig(backend="VANILLA"),
        skip_create_weights_in_init=True,
    )
    block = WanBlock(config, _layer_idx=0)
    rows = (block.attn1.to_out[0], block.attn2.to_out[0], block.ffn.down_proj)
    token_sharded = layout == "token_sharded"
    for linear in rows:
        assert not linear._weights_created
        assert linear.reduce_output
        assert linear.all_reduce is not None
        assert linear._enable_gemm_allreduce_fusion is not token_sharded
    # Build and mapping capabilities are checked before weights exist. Local
    # NVLS support must not bypass the later collective preparation.
    eligible = build_supported and visual_gen and not token_sharded
    assert block.ffn.down_proj.use_fused_gemm_allreduce is eligible
    if token_sharded:
        assert all(not linear.use_fused_gemm_allreduce for linear in rows)
        convert_to_token_sharded_tp(_Model(block), _helper())
        assert isinstance(block.attn1.to_out[0], TokenShardedRow)
        assert isinstance(block.ffn, TokenShardedMLP)
        assert all(not linear.reduce_output and linear.all_reduce is None for linear in rows)
    elif visual_gen and build_supported:
        with pytest.raises(ValueError, match="was built for the fused GEMM"):
            convert_to_token_sharded_tp(_Model(block), _helper())


def test_unknown_all_reduce_is_rejected_unless_listed():
    block = _WanLikeBlock()
    block.custom = nn.Module()
    block.custom.allreduce = _all_reduce()
    with pytest.raises(ValueError, match=r"blocks\.0\.custom\.allreduce"):
        classify(_Model(block))
    assert classify(_Model(block), exceptions={"custom": "keep"}) == {
        f"blocks.0.{name}": kind for name, kind in _WAN_LIKE.items()
    }


def test_exceptions_override_the_rules():
    got = classify(
        _Model(_WanLikeBlock()), exceptions={"attn2.to_q": "keep", "add_k_proj": "column"}
    )
    want = dict(_WAN_LIKE, add_k_proj="column")
    del want["attn2.to_q"]
    assert got == {f"blocks.0.{name}": kind for name, kind in want.items()}


def test_blocks_of_a_container_must_convert_alike():
    odd = _WanLikeBlock()
    odd.attn2 = _attention(QKVMode.SEPARATE_QKV, self_attention=True)
    with pytest.raises(ValueError, match="convert differently"):
        classify(_Model(_WanLikeBlock(), odd))


def test_block_without_row_projections_is_rejected():
    block = nn.Module()
    block.proj = _as_tp(Linear(64, 64, dtype=torch.bfloat16), TensorParallelMode.COLUMN)
    with pytest.raises(ValueError, match="no all-reducing row-parallel"):
        classify(_Model(block))


def test_adapter_classes_convert_like_their_kind():
    """An exception naming an adapter class prepares the module as the kind does: a row
    stops all-reducing."""
    model = _Model(_WanLikeBlock())
    convert_to_token_sharded_tp(model, _helper(), exceptions={"attn1.to_out.0": TokenShardedRow})
    row = model.blocks[0].attn1.to_out[0]
    assert isinstance(row, TokenShardedRow)
    assert isinstance(row, Linear)
    assert (row.reduce_output, row.all_reduce) == (False, None)


class _JointProjection(nn.Module):
    """A custom module with its own all-reduce, as a model package might have."""

    def __init__(self):
        super().__init__()
        self.allreduce = _all_reduce()


class _TokenShardedJoint(TokenShardedAdapter):
    @classmethod
    def prepare(cls, module, tp, name):
        module.allreduce = None  # reduce-scatters in forward instead


def test_custom_adapters_prepare_their_module():
    block = _WanLikeBlock()
    block.joint = _JointProjection()
    model = _Model(block)
    convert_to_token_sharded_tp(model, _helper(), exceptions={"joint": _TokenShardedJoint})
    joint = model.blocks[0].joint
    assert isinstance(joint, _TokenShardedJoint) and isinstance(joint, _JointProjection)
    assert joint.allreduce is None


def _row_as_column(block):
    return {"attn1.to_out.0": "column"}


def _column_as_row(block):
    return {"add_k_proj": "row"}


def _down_proj_for_another_tp_size(block):
    block.ffn.down_proj.tp_size = 4
    return {}


def _row_built_for_fused_gemm_all_reduce(block):
    block.attn1.to_out[0].use_fused_gemm_allreduce = True
    return {}


@pytest.mark.parametrize(
    "misbuild,error",
    [
        (_row_as_column, "column-parallel Linear"),
        (_column_as_row, "row-parallel Linear"),
        (_down_proj_for_another_tp_size, "tp_size=4"),
        (_row_built_for_fused_gemm_all_reduce, "fused GEMM"),
    ],
)
def test_conversion_rejects_projections_built_for_another_layout(misbuild, error):
    block = _WanLikeBlock()
    exceptions = misbuild(block)
    with pytest.raises(ValueError, match=error):
        convert_to_token_sharded_tp(_Model(block), _helper(), exceptions=exceptions)


class _ToyDiT(BaseDiffusionModel):
    _supports_token_sharded_tp = True

    def __init__(self, model_config):
        super().__init__(model_config)
        self.sharder = SequenceSharder(size=1, rank=0, group=None)
        self.blocks = nn.ModuleList([_WanLikeBlock()])
        self._apply_tp_layout()


@pytest.mark.parametrize("layout", [None, "replicated"])
def test_plain_tp_model_is_left_unchanged(layout):
    model = _ToyDiT(DiffusionModelConfig(parallel=ParallelConfig(tp_size=_TP, tp_layout=layout)))
    assert model.sharder.token_sharded_tp is False
    assert not any(isinstance(m, TokenShardedAdapter) for m in model.modules())
    assert model.blocks[0].attn1.to_out[0].reduce_output is True


def test_token_sharded_model_gets_the_sharder_and_converted_blocks(monkeypatch):
    monkeypatch.setattr(TokenShardedTP, "from_model_config", staticmethod(lambda _: _helper()))
    config = DiffusionModelConfig(parallel=ParallelConfig(tp_size=_TP, tp_layout="token_sharded"))
    model = _ToyDiT(config)
    assert isinstance(model.sharder, TokenShardedSequenceSharder)
    assert isinstance(model.blocks[0].attn1.to_out[0], TokenShardedRow)
    # The sharder's begin() picks the plan the adapters read: one helper for both.
    assert model.sharder._tp is model.blocks[0].attn1.to_out[0]._token_sharded_tp
