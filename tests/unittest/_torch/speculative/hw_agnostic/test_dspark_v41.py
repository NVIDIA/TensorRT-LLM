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
"""V4.1 DSpark stage, checkpoint, and captured-context attention contracts."""

from types import MethodType, SimpleNamespace
from unittest.mock import Mock, call, sentinel

import pytest
import torch
import torch.nn.functional as F
from test_common.interface_checks import mock_target
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._torch import model_config as model_config_module
from tensorrt_llm._torch.model_config import ModelConfig, MoESelection
from tensorrt_llm._torch.models import modeling_dspark
from tensorrt_llm._torch.models.modeling_deepseekv41 import _v41_load_coverage
from tensorrt_llm._torch.models.modeling_dspark_v41 import (
    DSv41DSparkDraftModel,
    remap_dspark_v41_draft_keys,
)
from tensorrt_llm._torch.modules.mhc.hyper_connection import mHC
from tensorrt_llm._torch.moe.fused_moe.routing import DeepSeekV4MoeRoutingMethod
from tensorrt_llm._torch.speculative.dspark import DSv4DSparkWorker
from tensorrt_llm._torch.speculative.group_sharded_draft_head import GroupShardedDraftHead
from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode
from tensorrt_llm._torch.speculative.utils import _build_spec_metadata
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo


@pytest.mark.cpu_only
@pytest.mark.parametrize("availability", ["all", "none", "mixed", "error", "penalty", "rejection"])
def test_replica_vocab_sampler_agreement(monkeypatch, availability):
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.modules.embedding import LMHead
    from tensorrt_llm._torch.modules.linear import TensorParallelMode
    from tensorrt_llm._torch.speculative.sharded_sampling import VocabShardedSampler
    from tensorrt_llm.mapping import Mapping

    worker = DSv4DSparkWorker.__new__(DSv4DSparkWorker)
    worker.mapping = Mapping(world_size=24, tp_size=8, rank=19, moe_replica_size=3)
    worker._vocab_sharded_sampler = None
    worker.spec_config = SimpleNamespace(
        enable_penalty=availability == "penalty", use_rejection_sampling=availability == "rejection"
    )
    capture = Mock(return_value=False)
    monkeypatch.setattr(worker, "_can_capture_fused_target_gumbel", capture)
    head = Mock(
        spec=LMHead,
        mapping=worker.mapping,
        tp_mode=TensorParallelMode.COLUMN,
        gather_output=True,
        tp_size=8,
        out_features=128,
        num_embeddings=1024,
    )
    sampler = None if availability == "none" else sentinel.sampler
    create = Mock(return_value=sampler)
    monkeypatch.setattr(VocabShardedSampler, "create", create)
    choices = [sampler is not None] * 24
    if availability == "mixed":
        choices[8] = False
    dist = Mock()
    dist.allgather.side_effect = [[None] * 24, choices]
    monkeypatch.setattr(Distributed, "get", staticmethod(lambda mapping: dist))
    if availability in ("penalty", "rejection"):
        worker.prepare_vocab_sharded_sampling(head)
        create.assert_not_called()
        dist.allgather.assert_not_called()
        capture.assert_called_once_with(head)
        assert worker._vocab_sharded_sampler is None
        assert not worker.samples_from_vocab_shards
        return
    if availability == "error":
        create.side_effect = ValueError("allocation failed")
        dist.allgather.side_effect = lambda status: [None] * 19 + [status] + [None] * 4
        with pytest.raises(RuntimeError, match="Replica vocabulary sampler failed on rank 19"):
            worker.prepare_vocab_sharded_sampling(head)
        assert worker._vocab_sharded_sampler is None
        dist.allgather.assert_called_once_with("ValueError: allocation failed")
        return
    if availability == "mixed":
        with pytest.raises(RuntimeError, match="Inconsistent DSpark sampler"):
            worker.prepare_vocab_sharded_sampling(head)
        assert worker._vocab_sharded_sampler is None
    else:
        worker.prepare_vocab_sharded_sampling(head)
        assert worker._vocab_sharded_sampler is sampler
    assert dist.allgather.call_args_list == [call(None), call(sampler is not None)]


@pytest.mark.cpu_only
def test_replica_nonfinite_flags_include_other_tp_groups(monkeypatch):
    from tensorrt_llm._torch.distributed import ops
    from tensorrt_llm._torch.speculative.interface import _flag_nonfinite_rows
    from tensorrt_llm.mapping import Mapping

    mapping = Mapping(world_size=24, tp_size=8, rank=19, moe_replica_size=3)

    def gather_tp(flags, mapping, dim):
        assert dim == 0
        votes = flags.repeat(mapping.tp_size, 1)
        votes[0, 1] = True
        return votes.flatten()

    def gather_replicas(flags, sizes, ranks):
        assert ranks == [3, 11, 19] and sizes is None
        assert flags.flatten().tolist() == [True, True, False, False]
        votes = flags.repeat(3, 1)
        votes[2] = True
        return votes

    monkeypatch.setattr(ops, "allgather", gather_tp)
    monkeypatch.setattr(torch.ops.trtllm, "allgather", gather_replicas)
    rows = torch.tensor([[torch.nan], [0.0], [1.0], [2.0]])
    assert _flag_nonfinite_rows(rows, mapping).tolist() == [True, True, True, False]


@pytest.mark.cpu_only
def test_replica_forward_synchronizes_before_advancing(monkeypatch):
    from tensorrt_llm.mapping import Mapping

    worker = DSv4DSparkWorker.__new__(DSv4DSparkWorker)
    worker.mapping = Mapping(world_size=24, tp_size=8, rank=19, moe_replica_size=3)
    worker.spec_config = SimpleNamespace(max_draft_len=5)
    worker._output_verify_lens = None
    worker._lazy_init = Mock()
    worker._execute_guided_decoder_if_present = Mock()
    worker._all_rank_draft_tokens = Mock(return_value=None)
    worker._can_reuse_draft_tokens = Mock(return_value=True)
    worker._join_prep_fork = Mock()
    worker._rollback_guided_decoder_after_verify = Mock()
    worker.write_context_onehot_draft_probs = Mock()
    attn = SimpleNamespace(num_contexts=0, num_seqs=1)
    meta = SimpleNamespace(
        runtime_draft_len=5,
        verify_lens=None,
        enable_penalty=False,
        batch_indices_cuda=torch.arange(1),
        get_hidden_states=lambda n: torch.zeros(n, 1),
    )
    tokens = torch.arange(6, dtype=torch.int32).view(1, 6)
    length = torch.ones(1, dtype=torch.int32)
    proposals = tokens[:, 1:] + 10
    worker._fused_accept = Mock(return_value=(tokens, length, sentinel.local_state))
    worker._draft_gen_block_batched = Mock(return_value=proposals)
    worker._prepare_next_new_tokens = lambda ids, draft, *args: torch.cat((ids[:, 1:2], draft), 1)

    def gather(values, sizes, ranks):
        return [torch.cat((x + 1, x, x)) for x in values]

    monkeypatch.setattr(torch.ops.trtllm, "allgather_list", gather)
    ids = torch.arange(6)
    out = worker._forward_impl(ids, ids, None, torch.zeros(6, 20), attn, meta, None)
    assert worker._fused_accept.call_args.kwargs["prepare"] is None
    call_args = worker._draft_gen_block_batched.call_args
    assert call_args.kwargs["prepared"] is None and not call_args.kwargs["next_tokens"]
    assert torch.equal(call_args.args[3], tokens + 1)
    assert torch.equal(call_args.args[4], length + 1)
    assert torch.equal(out["next_new_tokens"][:, 1:], proposals + 1)

    meta.runtime_draft_len = 0
    worker.skip_drafting = Mock(
        return_value=dict(
            new_tokens=tokens[:, :1],
            new_tokens_lens=length,
            next_draft_tokens=tokens[:, :0],
            next_new_tokens=tokens[:, :1],
        )
    )
    worker._follow_target_step = Mock()
    out = worker._forward_impl(ids[:1], ids[:1], None, torch.zeros(1, 20), attn, meta, None)
    assert torch.equal(out["next_new_tokens"], tokens[:, :1] + 1)
    assert torch.equal(worker._follow_target_step.call_args.args[3], out["next_new_tokens"])


@pytest.mark.cpu_only
def test_replica_decisions_use_the_same_draft_and_accepted_length(monkeypatch):
    from tensorrt_llm.mapping import Mapping

    worker = DSv4DSparkWorker.__new__(DSv4DSparkWorker)
    worker.mapping = Mapping(world_size=24, tp_size=8, rank=19, moe_replica_size=3)

    def gather(values, sizes, ranks):
        assert sizes is None and ranks == [3, 11, 19]
        return [torch.cat((value + 2, value + 1, value)) for value in values]

    monkeypatch.setattr(torch.ops.trtllm, "allgather_list", gather)
    tokens = torch.tensor([[11, 12, 13], [21, 22, 23]], dtype=torch.int32)
    lengths = torch.tensor([1, 1], dtype=torch.int32)
    from tensorrt_llm._torch.speculative.interface import logit_edits, penalty_ops

    metadata = SimpleNamespace(
        enable_penalty=True, batch_slot_ids=torch.arange(2), logit_edit_state=object()
    )
    recorded = []

    def record(state, slots, accepted, counts):
        recorded.append((accepted.clone(), counts.clone()))

    monkeypatch.setattr(penalty_ops, "update_penalty_counts", record)
    monkeypatch.setattr(logit_edits, "advance_tails", record)
    accepted, counts = worker._commit_accepted_tokens((tokens, lengths), 2, metadata)
    assert len(recorded) == 2
    for history, committed in recorded:
        assert torch.equal(history, tokens + 2)
        assert torch.equal(committed, lengths + 2)
    (draft,) = worker._replica_decisions(tokens[:, 1:])
    assert torch.equal(accepted, tokens + 2)
    assert torch.equal(counts, lengths + 2)
    assert torch.equal(draft, accepted[:, 1:])

    # Without drafts, each rank commits one token and must also return it as the next input.
    def gather_one(values, sizes, ranks):
        token, count = values
        return [torch.cat((token + 2, token + 1, token)), count.repeat(3)]

    monkeypatch.setattr(torch.ops.trtllm, "allgather_list", gather_one)
    worker._execute_guided_decoder_if_present = lambda logits: None
    worker._edit_target_logits = lambda logits, *args: logits
    worker._sample_tokens_for_batch = lambda logits, *args: tokens[:, 0]
    attn = SimpleNamespace(num_contexts=0, num_seqs=2, kv_cache_manager=None)
    out = worker.skip_drafting(None, None, None, torch.zeros(2, 32), attn, metadata, None)
    assert torch.equal(out["new_tokens"], tokens[:, :1] + 2)
    assert torch.equal(out["next_new_tokens"], out["new_tokens"])
    assert len(recorded) == 4
    for history, committed in recorded[2:]:
        assert torch.equal(history, out["new_tokens"])
        assert torch.equal(committed, lengths)


@pytest.mark.parametrize("layer_ids", [None, []])
def test_embedded_dspark_metadata_requires_resolved_capture_layers(layer_ids):
    spec = SimpleNamespace(
        spec_dec_mode=SpeculativeDecodingMode.DSPARK,
        draft_is_embedded_in_target=True,
        target_layer_ids=layer_ids,
    )
    with pytest.raises(ValueError, match="requires nonempty target_layer_ids"):
        _build_spec_metadata(spec, SimpleNamespace(vocab_size=128), 2, 32)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "rows, counts, supported",
    [
        (2, [5, 10, 10], True),
        (2, [5, 10, 5], False),
        (2, None, False),
        (2, [5, 10], False),
        (3, [5, 15, 15], False),
    ],
)
def test_split_head_requires_agreed_group_counts_within_capacity(rows, counts, supported):
    group = GroupShardedDraftHead.__new__(GroupShardedDraftHead)
    group.first_dp_rank = 1
    group.group_size = 2
    group.max_rows = 10
    assert group.supports(rows, 5, counts) is supported


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "strategy, peer_access, table_option, batch_sizes, markov, expect_table",
    [
        ("NCCL", [True, True], "1", (1,), None, False),
        ("AUTO", [True, False], "1", (1,), None, False),
        ("AUTO", [True, True], None, (1,), None, False),
        ("AUTO", [True, True], "1", (2, 4), None, False),
        ("AUTO", [True, True], "1", (1,), object(), False),
        ("AUTO", [True, True], "True", (1,), None, True),
    ],
)
def test_stage0_table_allocation_requires_eligible_capture(
    monkeypatch, strategy, peer_access, table_option, batch_sizes, markov, expect_table
):
    from tensorrt_llm import _ipc_utils
    from tensorrt_llm._torch.distributed import ops
    from tensorrt_llm._torch.models import dspark_stage0_table, modeling_dspark_v41
    from tensorrt_llm._torch.modules import low_m_gemm
    from tensorrt_llm._torch.modules.mhc import mhc_lowm

    workspace = object()
    monkeypatch.setattr(mhc_lowm, "_device_supported", lambda: True)
    monkeypatch.setattr(mhc_lowm, "LamportAllReduce", lambda *args: workspace)
    monkeypatch.setattr(_ipc_utils, "can_access_peer", Mock(side_effect=peer_access))
    monkeypatch.setattr(ops, "get_allreduce_workspace", lambda mapping: workspace)
    monkeypatch.setattr(low_m_gemm, "lowm_fp8_supported", lambda: True)
    monkeypatch.setattr(low_m_gemm, "mxfp8_linear_scale", lambda linear: torch.ones(1))
    monkeypatch.setattr(modeling_dspark, "IS_CUTLASS_DSL_AVAILABLE", True)
    monkeypatch.setattr(modeling_dspark, "get_sm_version", lambda: 100)
    monkeypatch.setenv("FORCE_DETERMINISTIC", "0")
    if table_option is None:
        monkeypatch.delenv(modeling_dspark._STAGE0_TABLE_ENV, raising=False)
    else:
        monkeypatch.setenv(modeling_dspark._STAGE0_TABLE_ENV, table_option)
    table = object()
    allocate_table = Mock(return_value=table)
    monkeypatch.setattr(dspark_stage0_table, "Stage0Table", allocate_table)

    model = DSv41DSparkDraftModel.__new__(DSv41DSparkDraftModel)
    nn.Module.__init__(model)
    mapping = SimpleNamespace(
        enable_attention_dp=False, tp_size=4, tp_rank=0, is_multi_node=lambda: False
    )
    model.model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(model_type="deepseek_v41"),
        mapping=mapping,
        allreduce_strategy=getattr(ops.AllReduceStrategy, strategy),
        cuda_graph_batch_sizes=(),
    )
    model.config = SimpleNamespace(vocab_size=64, hidden_size=256)
    model._attn_params = dict(head_dim=512, rope_head_dim=64, window_size=128)
    model.block_size = 5
    model.hc_mult = 4
    model.embed_tokens = SimpleNamespace(tp_size=1)
    model._stage0_table = model._stage0_ready = None
    model._stage0_disabled_for_refit = False
    fp8 = torch.empty((1, 128, 128), dtype=torch.float8_e4m3fn)
    linear = SimpleNamespace(weight=fp8, all_reduce=workspace)
    attention = SimpleNamespace(
        _fused_qkv_weight=fp8,
        o_a_proj=fp8,
        o_a_proj_scale=torch.ones(1),
        _o_a_fp8_block128=True,
        wq_a=linear,
        wq_b=linear,
        wkv=linear,
        o_b_proj=linear,
        qk_head_dim=512,
        qk_rope_head_dim=64,
        num_heads_tp=16,
    )
    model.mtp_layers = []
    for _ in range(2):
        stage = SimpleNamespace(
            self_attn=attention,
            input_layernorm=SimpleNamespace(weight=torch.empty(1)),
            mapping=mapping,
            model_config=model.model_config,
            _mhc_coeff_stream=object(),
            _mhc_lamport_resolved=False,
            _mhc_split=lambda rows: True,
            markov_head=markov,
        )
        stage._mhc_fused_allreduce = MethodType(
            modeling_dspark_v41.DSv41DSparkBlock._mhc_fused_allreduce, stage
        )
        model.mtp_layers.append(stage)

    # The loader keeps the capture plan on the target config. Exercise the
    # builder's handoff before the draft prepares its stage-0 table.
    target = SimpleNamespace(
        use_cuda_graph=True,
        cuda_graph_batch_sizes=batch_sizes,
        moe_load_balancer=None,
        spec_config=SimpleNamespace(
            spec_dec_mode=SpeculativeDecodingMode.DSPARK,
            draft_is_embedded_in_target=True,
            speculative_model="unused-checkpoint",
            block_size=model.block_size,
        ),
    )
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
    monkeypatch.setattr(modeling_dspark, "count_dspark_stages", Mock(return_value=2))
    monkeypatch.setattr(modeling_dspark, "validate_dspark_eplb_layer_base", Mock())
    monkeypatch.setattr(modeling_dspark, "_draft_moe_selection", Mock(return_value=None))
    monkeypatch.setattr(
        modeling_dspark_v41,
        "DSv41DSparkForCausalLM",
        Mock(return_value=SimpleNamespace(dspark_model=model)),
    )
    wrapper = modeling_dspark._build_dspark_draft(
        target, model.model_config, None, SimpleNamespace()
    )
    assert model.model_config.cuda_graph_batch_sizes == ()
    wrapper.dspark_model._prepare_tp_attention()

    assert model._tp_attention_ready
    assert allocate_table.call_count == int(expect_table)
    if expect_table:
        model._stage0_ready = True
    assert model._stage0_table_for(1, model.block_size) is (table if expect_table else None)


@pytest.mark.cpu_only
def test_v41_draft_stage_opts_into_mx_cute_fc2(monkeypatch):
    from tensorrt_llm._torch.models.modeling_dspark_v41 import (
        DeepseekV41DecoderLayer,
        DSv41DSparkBlock,
        TrtllmTrtllmGenW4a8Mxfp4Mxfp8Impl,
    )

    backend = Mock(spec=TrtllmTrtllmGenW4a8Mxfp4Mxfp8Impl)
    backend.unfinalized_output_opt_in = False
    backend.cute_fc2_rows = 0

    def decoder_init(self, *_args, **_kwargs):
        nn.Module.__init__(self)
        self.mlp = SimpleNamespace(experts=SimpleNamespace(backend=backend))

    monkeypatch.setattr(DeepseekV41DecoderLayer, "__init__", decoder_init)
    config = SimpleNamespace(pretrained_config=SimpleNamespace(vocab_size=128, hc_mult=4))
    stage = DSv41DSparkBlock(config, 10, {}, stage_id=1, num_stages=3, num_capture_layers=0)
    assert stage.mlp.experts.backend is backend
    assert backend.unfinalized_output_opt_in is True
    assert backend.cute_fc2_rows == 16


@pytest.mark.cpu_only
@pytest.mark.parametrize("mode", [None, "bf16", "BF16"])
def test_v41_attention_dp_explicit_bf16_skips_mxfp8_weights(monkeypatch, mode):
    if mode is None:
        monkeypatch.delenv(modeling_dspark._DSPARK_LINEAR_BACKEND_ENV, raising=False)
    else:
        monkeypatch.setenv(modeling_dspark._DSPARK_LINEAR_BACKEND_ENV, mode)
    monkeypatch.setattr(modeling_dspark, "is_blackwell_datacenter", lambda: True)
    attention_operands, capture_operands = object(), object()
    monkeypatch.setattr(modeling_dspark, "dspark_mxfp8_projections", lambda *_: attention_operands)
    monkeypatch.setattr(modeling_dspark, "_mxfp8_weight", lambda *_: capture_operands)

    model = DSv41DSparkDraftModel.__new__(DSv41DSparkDraftModel)
    nn.Module.__init__(model)
    stage = SimpleNamespace(
        self_attn=SimpleNamespace(projection_quantization="mxfp8"),
        input_layernorm=SimpleNamespace(weight=torch.empty(1)),
        _dspark_attn_mxfp8=object(),
    )
    model.mtp_layers = [stage]
    model.model_config = SimpleNamespace(
        mapping=SimpleNamespace(enable_attention_dp=True), max_num_tokens=8
    )
    model._attn_params = dict(n_groups=1, o_lora_rank=32, rope_head_dim=64)
    model._main_proj_mxfp8 = object()
    weights = {}
    for path in ("mtp.0.attn.wo_a", "mtp.0.main_proj"):
        weights[path + ".weight"] = torch.empty((32, 32), dtype=torch.float8_e4m3fn)
        weights[path + ".scale"] = torch.ones((1, 1))

    model._cache_mxfp8_weights(weights)

    assert stage._dspark_attn_mxfp8 is (attention_operands if mode is None else None)
    assert model._main_proj_mxfp8 is (capture_operands if mode is None else None)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", ["sm_100", "sm_103", "sm_107"])
def test_paged_warmup_prepares_only_the_tp_pdl_variant(monkeypatch, arch):
    from contextlib import nullcontext

    from tensorrt_llm._torch.custom_ops import dspark_attention_custom_op as op

    cache = {}
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(op, "_get_dspark_arch_str", lambda: arch)
    monkeypatch.setattr(op, "_dspark_attention_kernel_cache", cache)
    monkeypatch.setattr(op, "_compile_dspark_attention", lambda *args: Mock())
    for name in (
        "_compile_dspark_paged_backfill",
        "_compile_dspark_rmsnorm_rope_page_write",
        "_compile_dspark_rmsnorm_rope_draft_block",
    ):
        monkeypatch.setattr(op, name, Mock())

    op.warmup_paged_dspark(torch.device("cuda", 0), 256, 1, 1e-6, 5, {16, 128}, tp_heads={16})

    expected = {(5, heads, 256, arch, False) for heads in (16, 128)}
    if arch != "sm_107":
        expected.add((5, 16, 256, arch, True))
    assert set(cache) == expected


def test_dspark_generation_never_silently_substitutes_missing_captures():
    worker = SimpleNamespace(max_draft_len=5)
    metadata = SimpleNamespace(get_hidden_states=Mock(return_value=None))
    accepted = torch.zeros(1, 6, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="requires captured target hidden states"):
        DSv4DSparkWorker._draft_gen_block_batched(
            (worker),
            Mock(),
            (metadata),
            Mock(),
            accepted,
            torch.ones(1, dtype=torch.int32),
            num_contexts=0,
            batch_size=1,
            total_target_tokens=6,
            position_ids=torch.arange(6),
        )


def test_v41_target_coverage_excludes_only_separately_loaded_draft_subtree():
    target = nn.Module()
    target.model = nn.Linear(2, 2, bias=False)
    target.draft_model = nn.Module()
    target.draft_model.stage = nn.Linear(2, 2, bias=False)
    # A similarly named target module must not accidentally escape the audit.
    target.draft_model_projection = nn.Linear(2, 2, bias=False)
    keys = {"model.weight", "draft_model_projection.weight"}
    assert _v41_load_coverage(target, keys, skip_modules=("draft_model",)) == ([], [])
    assert _v41_load_coverage(target, {"model.weight"}, skip_modules=("draft_model",)) == (
        [],
        ["draft_model_projection.weight"],
    )
    assert _v41_load_coverage(target.draft_model, ()) == ([], ["stage.weight"])
    assert _v41_load_coverage(target.draft_model, {"stage.weight"}) == ([], [])
    assert _v41_load_coverage(
        target, keys | {"draft_model.stage.weight"}, skip_modules=("draft_model",)
    ) == (["draft_model.stage.weight"], [])


def test_v41_remap_keeps_all_stages_and_maps_markov_factors():
    weights = {
        "mtp.0.main_proj.weight": torch.randn(8, 24),
        "mtp.0.main_norm.weight": torch.ones(8),
        "mtp.1.attn_norm.weight": torch.ones(8),
        "mtp.2.norm.weight": torch.ones(8),
        "mtp.2.markov_head.embed.weight": torch.randn(16, 4),
        "mtp.2.markov_head.head.weight": torch.randn(16, 4),
        "layers.0.attn_norm.weight": torch.ones(8),
    }
    remapped = remap_dspark_v41_draft_keys(weights, 3, 4)
    assert set(remapped) == {
        "mtp_layers.0.main_proj.weight",
        "mtp_layers.0.main_norm.weight",
        "mtp_layers.1.input_layernorm.weight",
        "mtp_layers.2.norm.weight",
        "mtp_layers.2.markov_head.markov_w1.weight",
        "mtp_layers.2.markov_head.markov_w2.weight",
    }
    assert (
        remapped["mtp_layers.2.markov_head.markov_w1.weight"]
        is weights["mtp.2.markov_head.embed.weight"]
    )


def test_v41_remap_rejects_missing_stage():
    with pytest.raises(ValueError, match=r"missing draft stages \[1\]"):
        remap_dspark_v41_draft_keys(
            {"mtp.0.norm.weight": torch.ones(4), "mtp.2.norm.weight": torch.ones(4)}, 3, 4
        )


@pytest.mark.parametrize(
    "tensor",
    [
        torch.ones(8, 8).to(torch.float8_e4m3fn),
        torch.ones(8, 8, dtype=torch.uint8),
        SimpleNamespace(get_dtype=lambda: "F8_E4M3"),
    ],
)
def test_v41_remap_rejects_quantized_draft_weight_without_scale(tensor):
    with pytest.raises(ValueError, match="incomplete quantized weight/scale pairs"):
        remap_dspark_v41_draft_keys({"mtp.0.main_proj.weight": tensor}, 1, 4)


def test_v41_remap_rejects_orphan_draft_scale():
    with pytest.raises(ValueError, match="incomplete quantized weight/scale pairs"):
        remap_dspark_v41_draft_keys({"mtp.0.main_proj.scale": torch.ones(1, 1)}, 1, 4)


@pytest.mark.parametrize("v41", [False, True])
def test_dspark_confidence_uses_prenorm_and_lm_head_uses_normalized_hidden_states(v41):
    cls = DSv41DSparkDraftModel if v41 else modeling_dspark.DSv4DSparkDraftModel
    model = cls.__new__(cls)
    nn.Module.__init__(model)
    model._compact_tp_argmax = modeling_dspark.CompactTPArgmax()
    model.block_size = 2
    collapsed = torch.tensor([[[2.0, 4.0], [6.0, 8.0]]])
    normalized = collapsed / 2
    confidence = Mock(return_value=torch.full((1, 2), 10.0))
    model.lm_head = nn.Identity()
    model.mtp_layers = [
        SimpleNamespace(
            hc_ffn=SimpleNamespace(collapse=Mock(return_value=collapsed)),
            hc_head=Mock(return_value=collapsed),
            norm=Mock(return_value=normalized),
            markov_head=None,
            confidence_head=confidence,
        )
    ]
    draft_tokens, confidence_scores, logits = model.forward_head(
        torch.empty(1, 2, 4, 2),
        torch.tensor([1]),
        pre_mix=torch.empty(1, 2, 4, 1),
        return_confidence=True,
        return_logits=True,
    )
    torch.testing.assert_close(logits, normalized)
    assert draft_tokens.shape == (1, 2)
    torch.testing.assert_close(confidence_scores, torch.full((1, 2), 10.0))
    assert confidence.call_args.args[0] is collapsed


def _draft_routing(bias, *, hashed=False, table=None, top_k=3):
    return DeepSeekV4MoeRoutingMethod(
        top_k=top_k,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=2.5,
        callable_e_score_correction_bias=lambda: bias,
        callable_tid2eid=lambda: table,
        is_hashed=hashed,
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (10, 0),
    reason="This test requires Blackwell or newer",
)
@pytest.mark.parametrize("num_tokens", [0, 1, 17])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_v41_draft_top3_routing_matches_reference(num_tokens, dtype, monkeypatch):
    torch.manual_seed(41)
    logits = torch.randn(num_tokens, 128, dtype=dtype, device="cuda")
    # The strong correction deliberately changes selection, not mixture weights.
    bias = torch.linspace(-10, 10, 128, device="cuda")
    fused = Mock(side_effect=AssertionError("top-3 must not call target-only gate_forward"))
    monkeypatch.setattr(torch.ops.trtllm, "gate_forward", fused)
    indices, weights = _draft_routing(bias).apply(logits)
    scores = torch.log1p(torch.exp(logits.float())).sqrt()
    expected_indices = torch.argsort(scores + bias, dim=-1, descending=True)[:, :3]
    expected_weights = torch.gather(scores, 1, expected_indices)
    expected_weights /= expected_weights.sum(-1, keepdim=True) + 1e-20
    torch.testing.assert_close(indices.long(), expected_indices)
    torch.testing.assert_close(weights, expected_weights * 2.5)
    assert indices.dtype == torch.int32
    assert weights.dtype == torch.float32
    fused.assert_not_called()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (10, 0),
    reason="This test requires Blackwell or newer",
)
def test_v41_draft_hashed_routing_does_not_read_bias():
    logits = torch.arange(256, dtype=torch.float32, device="cuda").reshape(2, 128) / 20
    table = torch.tensor(
        [[100, 50, 3], [4, 16, 127], [32, 41, 9]], dtype=torch.int32, device="cuda"
    )
    token_ids = torch.tensor([2, 0], device="cuda")
    indices, weights = _draft_routing(None, hashed=True, table=table).apply(logits, token_ids)
    expected = F.softplus(logits).sqrt().gather(1, table[token_ids].long())
    torch.testing.assert_close(indices, table[token_ids])
    torch.testing.assert_close(weights, expected / expected.sum(-1, keepdim=True) * 2.5)


@pytest.mark.parametrize("experts", [256, 384])
def test_v4_target_top6_routing_keeps_fused_kernel(experts, monkeypatch):
    fused = Mock()
    monkeypatch.setattr(torch.ops.trtllm, "gate_forward", fused)
    logits = torch.zeros(1, experts, dtype=torch.bfloat16)
    _draft_routing(torch.zeros(experts), top_k=6).apply(logits)
    fused.assert_called_once()
    assert fused.call_args.args[0].dtype == torch.float32
    assert fused.call_args.args[6:9] == (6, 2.5, False)
    # The target gate also accepts the optional vision bias and image mask.
    assert fused.call_args.args[9:] == (None, None)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (10, 0),
    reason="This test requires Blackwell or newer",
)
def test_v41_draft_top3_routing_cuda_graph_replay():
    logits = torch.randn(17, 128, dtype=torch.bfloat16, device="cuda")
    routing = _draft_routing(torch.linspace(-1, 1, 128, device="cuda"))
    routing.apply(logits)  # Compile the routing kernel before capture.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        indices, weights = routing.apply(logits)
    logits.add_(torch.randn_like(logits))
    graph.replay()
    expected_indices, expected_weights = routing.apply(logits)
    torch.testing.assert_close(indices, expected_indices)
    torch.testing.assert_close(weights, expected_weights)


def test_v41_block32_dequant_uses_each_tile_scale():
    weight = torch.ones(64, 64).to(torch.float8_e4m3fn)
    scales = torch.tensor([[1.0, 2.0], [4.0, 8.0]])
    actual = DSv41DSparkDraftModel._block_dequant(
        weight, scales, DSv41DSparkDraftModel.checkpoint_fp8_block_size
    )
    for row in range(2):
        for col in range(2):
            assert torch.all(
                actual[row * 32 : (row + 1) * 32, col * 32 : (col + 1) * 32] == scales[row, col]
            )


def test_v41_draft_rejects_fp8_attention_projections(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRTLLM_DSPARK_LINEAR_BACKEND", "fp8")
    assert DSv41DSparkDraftModel.supports_fp8_attn_projections is False
    mapping = SimpleNamespace(tp_size=1, enable_attention_dp=False)
    with pytest.raises(ValueError, match="not supported by this DSpark drafter"):
        modeling_dspark._use_dspark_bf16_linear(
            mapping, fp8_supported=DSv41DSparkDraftModel.supports_fp8_attn_projections
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "tactic, quant_algo, moe_backend",
    [
        # No draft selection: the stages run as the loaded config's literal picks.
        (None, QuantAlgo.W4A8_MXFP4_MXFP8, "TRTLLM"),
        # One family over the MXFP4 stages, CUTLASS and CuteDSL over the NVFP4 main experts.
        ("grouped_gemm", QuantAlgo.W4A8_MXFP4_MXFP8, "CUTLASS"),
        # The stages run as the MXFP4 format the tactic names, not the one the load picked.
        ("trtllm_gen.w4a8_mxfp4_fp8", QuantAlgo.W4A8_MXFP4_FP8, "TRTLLM"),
        ("mega_moe", QuantAlgo.W4A8_MXFP4_MXFP8, "MEGAMOE_DEEPGEMM"),
    ],
    ids=["no_tactic", "grouped_gemm", "w4a8_fp8", "mega_moe"],
)
@pytest.mark.parametrize(
    "learn_placement", [False, True], ids=["shared_placement", "draft_placement"]
)
def test_v41_draft_tactic_resolves_against_the_draft_stages_only(
    monkeypatch, tactic, quant_algo, moe_backend, learn_placement
):
    """The target checkpoint is loaded without the draft tactic, as the embedded draft's loader
    kwargs do, and the tactic is resolved against the MXFP4 draft stages alone."""
    # A 2-D I8 expert weight is how the checkpoint marks MXFP4 draft experts.
    monkeypatch.setattr(
        ModelConfig,
        "_get_safetensors_header_for_tensor",
        mock_target(
            "tensorrt_llm._torch.model_config:ModelConfig._get_safetensors_header_for_tensor"
        )(staticmethod(lambda checkpoint_dir, tensor_name: {"dtype": "I8", "shape": [8, 8]})),
    )
    monkeypatch.setattr(
        model_config_module,
        "get_sm_version",
        (lambda: 100),
    )
    monkeypatch.delenv("OVERRIDE_QUANT_ALGO", raising=False)
    main_experts = QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16)
    quant_config_dict = {f"model.layers.{i}.mlp.experts": main_experts for i in range(4)}
    # As ModelConfig.from_pretrained loads it for an AUTO draft selection on SM100.
    model_config = ModelConfig(
        pretrained_config=SimpleNamespace(
            _name_or_path="/unused", architectures=["DeepseekV41ForCausalLM"]
        ),
        sparse_attention_config=None,
        quant_config=QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES),
        quant_config_dict=dict(quant_config_dict),
        moe_backend="TRTLLM",
    )
    selection = None if tactic is None else MoESelection(tactic=tactic)

    draft_balancer = object() if learn_placement else None
    monkeypatch.setattr(
        DSv41DSparkDraftModel,
        "_draft_load_balancer_config",
        staticmethod(lambda config: draft_balancer),
    )
    draft_config = DSv41DSparkDraftModel._derive_draft_model_config(
        model_config, 4, 1, selection, block_size=5
    )
    assert draft_config.moe_load_balancer is draft_balancer
    assert draft_config.moe_row_space == ("draft" if learn_placement else "main")
    assert draft_config.moe_row_space_rows_per_request == (5 if learn_placement else None)
    assert model_config.moe_load_balancer is None
    assert model_config.moe_row_space == "main"

    stage_experts = draft_config.quant_config_dict["model.layers.4.mlp.experts"]
    assert stage_experts.quant_algo is quant_algo
    assert (draft_config.moe_backend, draft_config.moe_tactic) == (moe_backend, tactic)
    assert model_config.quant_config_dict == quant_config_dict
    if tactic in ("grouped_gemm", "mega_moe"):
        # Over the whole map, NVFP4 main experts included, the tactic spans two families.
        with pytest.raises(ValueError, match="several backend families"):
            ModelConfig.pinned_moe_backend(
                tactic,
                model_config.quant_config,
                draft_config.quant_config_dict,
                architecture="DeepseekV41ForCausalLM",
            )


@pytest.mark.cpu_only
def test_v41_context_draft_constructs_without_moe(monkeypatch):
    from tensorrt_llm._torch.models import modeling_dspark_v41
    from tensorrt_llm._torch.models.modeling_dspark_v41 import (
        DSv41DSparkForCausalLM,
        _DSv41DSparkContextDraftModel,
    )

    monkeypatch.setattr(
        modeling_dspark.DSv4DSparkDraftModel,
        "_derive_draft_model_config",
        classmethod(lambda cls, config, *args, **kwargs: config),
    )
    config = SimpleNamespace(
        n_routed_experts=2,
        num_experts_per_tok=1,
        dspark_n_routed_experts=2,
        dspark_num_experts_per_tok=1,
        dspark_target_layer_ids=[0],
        sliding_window=128,
        candidate_topk_blocks=1,
        num_hidden_layers=1,
        num_nextn_predict_layers=3,
        vocab_size=16,
        hidden_size=32,
        hc_mult=2,
        num_attention_heads=1,
        kv_lora_rank=448,
        qk_rope_head_dim=64,
        o_groups=1,
        o_lora_rank=512,
        rms_norm_eps=1e-6,
        torch_dtype=torch.bfloat16,
    )
    model = _DSv41DSparkContextDraftModel(
        SimpleNamespace(
            pretrained_config=config,
            skip_create_weights_in_init=True,
            max_seq_len=512,
            mapping=SimpleNamespace(tp_size=1, enable_attention_dp=False),
        ),
        {},
        num_stages=3,
        block_size=5,
    )
    assert len(model.mtp_layers) == 3
    assert all(not hasattr(stage, "mlp") for stage in model.mtp_layers)
    assert model.run_moe_lockstep_noop([1], torch.device("cpu")) is None
    from tensorrt_llm.runtime.kv_cache_manager_v2 import ReusePolicy

    supports_replay = DSv41DSparkForCausalLM.supports_final_window_context_replay
    policy = SimpleNamespace(reuse_policy=ReusePolicy.PRIVATE)
    manager = SimpleNamespace(draft_layer_ids=(20,), get_layer_cache_spec=lambda _: policy)
    assert supports_replay(SimpleNamespace(dspark_model=model), manager)
    assert supports_replay(SimpleNamespace(dspark_model=SimpleNamespace()), manager)
    policy.reuse_policy = ReusePolicy.REQUIRED
    assert not supports_replay(SimpleNamespace(dspark_model=model), manager)

    class ContextLoader:
        def __init__(self, model):
            self.model = model

        def load_weights(self, weights):
            assert set(weights) == {
                "mtp_layers.0.main_proj.weight",
                "mtp_layers.0.main_norm.weight",
            }
            for name, value in weights.items():
                module, parameter = name.rsplit(".", 1)
                setattr(self.model.get_submodule(module), parameter, nn.Parameter(value.clone()))

    monkeypatch.setattr(modeling_dspark_v41, "DeepseekV41WeightLoader", ContextLoader)
    monkeypatch.setattr(model.mtp_layers[0].main_proj, "transform_weights", Mock())
    monkeypatch.setattr(model, "_cache_fp8_prep_weights", Mock())
    wrapper = DSv41DSparkForCausalLM.__new__(DSv41DSparkForCausalLM)
    nn.Module.__init__(wrapper)
    wrapper.dspark_model, wrapper.config, wrapper.num_stages = model, config, 3
    wrapper._attn_params = model._attn_params
    assert wrapper.context_kv_only
    specs = wrapper.managed_context_layer_specs(20, 128)
    assert [spec.global_layer_id for spec in specs] == [20, 21, 22]
    assert all(spec.bytes_per_token() == 1024 and spec.sliding_window_size == 129 for spec in specs)
    weights = {
        "mtp.0.main_proj.weight": torch.arange(1024, dtype=torch.bfloat16).view(32, 32),
        "mtp.0.main_norm.weight": torch.ones(32, dtype=torch.bfloat16),
        "mtp.2.norm.weight": torch.full((32,), 99.0),
    }
    expected = []
    for stage in range(3):
        weights[f"mtp.{stage}.attn.wkv.weight"] = torch.full((512, 32), stage + 1.0).to(
            torch.float8_e4m3fn
        )
        weights[f"mtp.{stage}.attn.wkv.scale"] = torch.full((16, 1), stage + 2.0)
        weights[f"mtp.{stage}.attn.kv_norm.weight"] = torch.full((512,), stage + 3.0)
        expected.append(torch.full((512, 32), (stage + 1.0) * (stage + 2.0), dtype=torch.bfloat16))
    wrapper.load_weights(weights)
    torch.testing.assert_close(
        model.mtp_layers[0].main_proj.weight, weights["mtp.0.main_proj.weight"]
    )
    torch.testing.assert_close(model._backfill_wkv_weight, torch.cat(expected))
    torch.testing.assert_close(
        model._backfill_kv_norm_weight,
        torch.stack([torch.full((512,), stage + 3.0, dtype=torch.bfloat16) for stage in range(3)]),
    )
    for suffix in ("wkv.weight", "wkv.scale", "kv_norm.weight"):
        incomplete = dict(weights)
        incomplete.pop(f"mtp.2.attn.{suffix}")
        with pytest.raises(
            ValueError, match="V4.1 DSpark checkpoint is missing context KV weights"
        ):
            wrapper.load_weights(incomplete)


def test_v41_draft_uses_smaller_expert_bank_without_changing_target(monkeypatch):
    captured = {}

    def fake_init(
        self, model_config, aux_stream_dict, num_stages, block_size, *, draft_moe_selection
    ):
        nn.Module.__init__(self)
        captured["config"] = model_config.pretrained_config
        self._attn_params = {}

    monkeypatch.setattr(modeling_dspark.DSv4DSparkDraftModel, "__init__", fake_init)
    target = SimpleNamespace(
        n_routed_experts=384,
        num_experts_per_tok=6,
        dspark_n_routed_experts=128,
        dspark_num_experts_per_tok=3,
        dspark_target_layer_ids=[0, 20, 39],
        engram_layer_ids=[1, 14],
        engram_config=object(),
        sliding_window=128,
        candidate_source_layer_id=20,
        candidate_topk_blocks=2048,
    )
    model = DSv41DSparkDraftModel(SimpleNamespace(pretrained_config=target), {}, 3, 5)
    draft = captured["config"]
    assert (draft.n_routed_experts, draft.num_experts_per_tok) == (128, 3)
    assert (target.n_routed_experts, target.num_experts_per_tok) == (384, 6)
    assert target.engram_layer_ids == [1, 14]
    assert draft.engram_layer_ids == []
    assert draft.candidate_source_layer_id is None
    assert draft.compress_ratios == [0, 0, 0]
    assert draft.kv_source_layer_ids == draft.index_source_layer_ids == []
    assert draft.candidate_topk_blocks > 0
    assert not hasattr(target, "compress_ratios")
    assert model._attn_params["q_b_norm_enabled"] is False


@pytest.mark.parametrize("mode", ["scalar", "batched", "paged-scalar"])
def test_v41_three_stages_carry_lagged_pre_into_final_head(mode):
    model = DSv41DSparkDraftModel.__new__(DSv41DSparkDraftModel)
    nn.Module.__init__(model)
    model._compact_tp_argmax = modeling_dspark.CompactTPArgmax()
    model.hc_mult = 2
    model.block_size = 2
    model._attn_params = {"window_size": 4}
    model.model_config = SimpleNamespace(
        mapping=SimpleNamespace(enable_attention_dp=False, tp_size=1)
    )
    model.lm_head = nn.Identity()
    model.mtp_layers = [SimpleNamespace(_dspark_attn={}) for _ in range(3)]
    model.mtp_layers[-1].hc_ffn = SimpleNamespace(collapse=mHC.collapse)
    model.mtp_layers[-1].norm = nn.Identity()
    model.mtp_layers[-1].markov_head = None
    model.mtp_layers[-1].confidence_head = None
    initial = torch.arange(12, dtype=torch.float32).reshape(1, 2, 2, 3)
    mixes = [torch.full((1, 2, 2, 1), value) for value in (0.2, 0.3, 0.4)]
    seen = []

    def fake_stage(self, stage, hidden, *args, pre_mix, **kwargs):
        index = len(seen)
        if mode == "paged-scalar":
            torch.testing.assert_close(args[-1], torch.tensor([1]))
        seen.append(pre_mix.clone())
        return hidden + 1, mixes[index]

    model._forward_stage = MethodType(fake_stage, model)
    model.forward_embed = Mock(return_value=(initial, torch.zeros(1, 3), torch.zeros(1, 2)))
    model._dspark_freqs_table = Mock(return_value=torch.empty(8, 1, dtype=torch.complex64))
    batched = mode == "batched"
    call = model.forward_batched if batched else model.forward
    kwargs = {}
    if batched:
        kwargs = {"kv_windows": torch.zeros(1, 3, 4, 2), "slots": torch.zeros(1, dtype=torch.long)}
    elif mode == "paged-scalar":
        kwargs = {
            "kv_pages": tuple(torch.zeros(1, 1, 1, 4, 2) for _ in range(3)),
            "block_tables": torch.zeros(1, 1, dtype=torch.int32),
            "capacities": torch.tensor([4]),
        }
    _, _, logits = call(
        torch.zeros(1, 9),
        torch.ones(1, dtype=torch.long),
        torch.ones(1, dtype=torch.long) if batched else 1,
        return_logits=True,
        **kwargs,
    )
    torch.testing.assert_close(seen[0][..., 0, :], torch.ones(1, 2, 1))
    torch.testing.assert_close(seen[0][..., 1, :], torch.zeros(1, 2, 1))
    torch.testing.assert_close(seen[1], mixes[0])
    torch.testing.assert_close(seen[2], mixes[1])
    torch.testing.assert_close(logits, ((initial + 3) * mixes[-1]).sum(-2))
    if mode == "paged-scalar":
        with pytest.raises(AssertionError, match="start_pos > 0"):
            model.forward(torch.zeros(1, 9), torch.ones(1, dtype=torch.long), 0, **kwargs)


@pytest.mark.parametrize("batched", [False, True])
def test_v41_stage_collapses_with_previous_not_current_mix(monkeypatch, batched):
    hidden = torch.randn(1, 2, 2, 3)
    previous_pre, attention_pre, ffn_pre = [torch.randn(1, 2, 2, 1) for _ in range(3)]
    attention_output = torch.randn(1, 2, 3)
    mid_residual = torch.randn_like(hidden)
    final_residual = torch.randn_like(hidden)
    entry = attention_pre, None, None, hidden[:, :, 0], sentinel.attn
    attention_mixer = SimpleNamespace(pre_mapping_lagged=Mock(return_value=entry))
    ffn_mixer = Mock(
        fused_hc_lagged=Mock(
            return_value=(mid_residual, ffn_pre, None, None, mid_residual[:, :, 0], sentinel.ffn)
        ),
        post_mapping=Mock(return_value=final_residual),
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: ffn_mixer)
    stage = SimpleNamespace(
        hc_attn=attention_mixer,
        hc_ffn=ffn_mixer,
        input_layernorm=SimpleNamespace(weight=None, variance_epsilon=0.0),
        post_attention_layernorm=SimpleNamespace(weight=None, variance_epsilon=0.0),
        mlp=Mock(return_value=torch.zeros(2, 3)),
        _dspark_attn={},
        _mhc_coeff_stream=sentinel.coeff_stream,
        enable_fused_hc=True,
    )
    model = SimpleNamespace(
        _attn_params={"window_size": 4, "head_dim": 2},
        model_config=SimpleNamespace(mapping=SimpleNamespace(enable_attention_dp=False, tp_size=1)),
    )
    attention = Mock(return_value=attention_output)
    monkeypatch.setattr(
        modeling_dspark,
        "dspark_attention_forward_batched" if batched else "dspark_attention_forward",
        attention,
    )
    kwargs = {}
    rope_metadata = None
    if batched:
        rope_metadata = (
            torch.empty(1, 1, 1, dtype=torch.complex64),
            torch.empty(1, 2, 1, dtype=torch.complex64),
        )
        kwargs = {
            "stage_window": torch.zeros(1, 4, 2),
            "slots": torch.zeros(1, dtype=torch.long),
            "rope_metadata": rope_metadata,
        }
    result, next_pre = modeling_dspark.DSv4DSparkDraftModel._forward_stage(
        (model),
        (stage),
        hidden,
        torch.zeros(1, 3),
        torch.ones(1, dtype=torch.long) if batched else 1,
        torch.empty(0),
        torch.zeros(2),
        pre_mix=previous_pre,
        **kwargs,
    )
    if batched:
        assert attention.call_args.kwargs["rope_metadata"] is rope_metadata
    assert attention_mixer.pre_mapping_lagged.call_args.args[1] is previous_pre
    assert ffn_mixer.fused_hc_lagged.call_args.args[4] is attention_pre
    for boundary in (attention_mixer.pre_mapping_lagged, ffn_mixer.fused_hc_lagged):
        assert boundary.call_args.kwargs["sinkhorn_stream"] is sentinel.coeff_stream
    assert [event[0] for event in ffn_mixer.mock_calls] == [
        "wait_event",
        "fused_hc_lagged",
        "wait_event",
        "post_mapping",
    ]
    assert ffn_mixer.wait_event.call_args_list == [call(sentinel.attn), call(sentinel.ffn)]
    assert result is final_residual
    assert next_pre is ffn_pre


@pytest.mark.parametrize("sm,store_residual", [(100, True), (103, False)])
def test_v41_deferred_head_selects_residual_store_by_architecture(monkeypatch, sm, store_residual):
    model = DSv41DSparkDraftModel.__new__(DSv41DSparkDraftModel)
    nn.Module.__init__(model)
    model.block_size = 2
    model.lm_head = nn.Identity()
    model._compact_tp_argmax = modeling_dspark.CompactTPArgmax()
    model.mtp_layers = [
        SimpleNamespace(
            norm=SimpleNamespace(weight=torch.ones(3), variance_epsilon=1e-6),
            markov_head=None,
            confidence_head=None,
        )
    ]
    normalized = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
    boundary = Mock(return_value=(None, normalized))
    monkeypatch.setattr(modeling_dspark, "get_sm_version", lambda: sm)
    monkeypatch.setattr(modeling_dspark, "mhc_allreduce_post_collapse_norm", boundary)
    deferred = modeling_dspark.DSparkDeferredMoe(
        normalized, torch.zeros(2, 4), torch.zeros(2, 4, 4), None, object()
    )

    _, _, logits = model.forward_head(
        torch.zeros(1, 2, 4, 3, dtype=torch.bfloat16),
        torch.zeros(1, dtype=torch.long),
        pre_mix=torch.ones(1, 2, 4, 1),
        deferred=deferred,
        return_logits=True,
    )

    assert boundary.call_args.kwargs["store_residual"] is store_residual
    torch.testing.assert_close(logits, normalized.reshape(1, 2, 3))


def test_v41_attention_query_has_no_per_head_rmsnorm(monkeypatch):
    torch.manual_seed(24)
    hidden, heads, head_dim, q_rank, block = 8, 2, 4, 4, 3
    x = torch.randn(1, block, hidden)
    q_a = torch.randn(q_rank, hidden)
    q_b = torch.randn(heads * head_dim, q_rank) * 2
    norm_weight = torch.randn(q_rank)
    freqs = modeling_dspark.precompute_dspark_freqs_cis(2, 32)
    captured = {}

    def capture_attention(q, *args):
        captured["q"] = q
        return torch.zeros_like(q)

    monkeypatch.setattr(modeling_dspark, "dspark_sparse_attn", capture_attention)
    kwargs = dict(
        wq_a=q_a,
        wq_b=q_b,
        q_norm_w=norm_weight,
        wkv=torch.randn(head_dim, hidden),
        kv_norm_w=torch.ones(head_dim),
        wo_a=torch.randn(4, heads * head_dim),
        wo_b=torch.randn(hidden, 4),
        attn_sink=torch.ones(heads),
        n_heads=heads,
        head_dim=head_dim,
        rope_head_dim=2,
        n_groups=1,
        o_lora_rank=4,
        window_size=4,
        eps=1e-20,
        softmax_scale=0.5,
        freqs_cis=freqs,
        q_b_norm_enabled=False,
    )
    main_x, window = torch.randn(1, 1, hidden), torch.randn(1, 4, head_dim)
    modeling_dspark.dspark_attention_forward(x, main_x, 1, window, **kwargs)
    q = F.linear(x, q_a)
    q = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + 1e-20) * norm_weight
    q = F.linear(q, q_b).unflatten(-1, (heads, head_dim))
    # The non-RoPE lanes are an independent check: their scale must survive wq_b.
    torch.testing.assert_close(captured["q"][..., :2], q[..., :2])


@pytest.mark.cpu_only
def test_v41_mxfp8_load_preserves_scalar_ring_attention(monkeypatch):
    model = DSv41DSparkDraftModel.__new__(DSv41DSparkDraftModel)
    nn.Module.__init__(model)
    rng = torch.Generator().manual_seed(24)
    fp8_weights = {
        name: (torch.randn((32, 32), generator=rng) * 0.25).to(torch.float8_e4m3fn)
        for name in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b")
    }
    scale = torch.full((1, 1), 0.5)
    weights = {f"mtp.0.attn.{name}.weight": w for name, w in fp8_weights.items()}
    weights.update({f"mtp.0.attn.{name}.scale": scale for name in fp8_weights})
    weights["mtp.0.attn.q_norm.weight"] = torch.ones(32)
    weights["mtp.0.attn.kv_norm.weight"] = torch.ones(32)
    weights["mtp.0.attn.attn_sink"] = torch.ones(1)
    stage = SimpleNamespace(input_layernorm=SimpleNamespace(weight=torch.empty(32)))
    model.mtp_layers = [stage]
    mxfp8 = object()

    def bind_mxfp8(_weights):
        stage._dspark_attn_mxfp8 = mxfp8

    monkeypatch.setattr(model, "_cache_mxfp8_weights", bind_mxfp8)
    monkeypatch.setattr(model, "_cache_fp8_prep_weights", lambda _: None)
    model._bind_bf16_attn_projections(weights)

    params = dict(
        n_heads=1,
        head_dim=32,
        rope_head_dim=2,
        n_groups=1,
        o_lora_rank=32,
        window_size=4,
        eps=1e-6,
        softmax_scale=32**-0.5,
        freqs_cis=modeling_dspark.precompute_dspark_freqs_cis(2, 16),
        persist=True,
        q_b_norm_enabled=False,
    )
    x = torch.randn((1, 3, 32), generator=rng, dtype=torch.bfloat16)
    main_x = torch.randn((1, 1, 32), generator=rng, dtype=torch.bfloat16)
    window = torch.randn((1, 4, 32), generator=rng, dtype=torch.bfloat16)
    expected_window = window.clone()
    expected_projections = dict(stage._dspark_attn)
    expected_projections.update(
        {name: (weight.float() * scale).bfloat16() for name, weight in fp8_weights.items()}
    )
    reference = modeling_dspark.dspark_attention_forward(
        x, main_x, 5, expected_window, **expected_projections, **params
    )
    actual = modeling_dspark.dspark_attention_forward(
        x, main_x, 5, window, **stage._dspark_attn, **params
    )
    assert stage._dspark_attn_mxfp8 is mxfp8
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    torch.testing.assert_close(window, expected_window, rtol=0, atol=0)


def test_v41_draft_csa2_layout_has_no_target_cache_sources(monkeypatch):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Mode
    from tensorrt_llm.llmapi.llm_args import CSA2SparseAttentionConfig

    captured = {}

    def fake_init(
        self, model_config, aux_stream_dict, num_stages, block_size, *, draft_moe_selection
    ):
        nn.Module.__init__(self)
        captured["params"] = model_config.sparse_attention_config.to_sparse_params(
            pretrained_config=model_config.pretrained_config
        )
        self._attn_params = {}

    monkeypatch.setattr(modeling_dspark.DSv4DSparkDraftModel, "__init__", fake_init)
    target = PretrainedConfig(
        n_routed_experts=384,
        num_experts_per_tok=6,
        dspark_n_routed_experts=128,
        dspark_num_experts_per_tok=3,
        dspark_target_layer_ids=[0, 20, 39],
        engram_layer_ids=[1, 14],
        engram_config=None,
        sliding_window=128,
        compress_ratios=[1, 1],
        kv_source_layer_ids=[0],
        index_source_layer_ids=[0],
        candidate_source_layer_id=0,
        candidate_topk_blocks=2048,
        candidate_block_size=8,
        index_topk=512,
    )
    config = ModelConfig(
        pretrained_config=target, sparse_attention_config=CSA2SparseAttentionConfig()
    )
    DSv41DSparkDraftModel(config, {}, 3, 5)
    layout = captured["params"].layout
    assert [layout.layer(i).mode for i in range(3)] == [CSA2Mode.SWA] * 3
    assert target.compress_ratios == [1, 1] and target.kv_source_layer_ids == [0]
    assert DSv41DSparkDraftModel._draft_sparse_config(config, 40, 3) is None


@pytest.mark.parametrize("composite", [False, True])
@pytest.mark.parametrize("cached_descriptors", [False, True])
def test_v41_draft_real_config_keeps_outer_and_text_geometry_in_sync(
    monkeypatch, composite, cached_descriptors
):
    import copy

    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Mode
    from tensorrt_llm._torch.configs.deepseek_v41 import DeepseekV41Config, DeepseekV41TextConfig
    from tensorrt_llm.llmapi.llm_args import CSA2SparseAttentionConfig

    text = DeepseekV41TextConfig(
        num_hidden_layers=4,
        compress_ratios=[0, 0, 1, 1],
        kv_source_layer_ids=[2],
        index_source_layer_ids=[2],
        candidate_source_layer_id=2,
        engram_layer_ids=[],
        engram_num_embeddings=[],
        dspark_target_layer_ids=[0, 2, 3],
        dspark_n_routed_experts=128,
        dspark_num_experts_per_tok=3,
    )
    target = DeepseekV41Config(text_config=text) if composite else text
    if cached_descriptors:
        assert text.layer_descriptors[2].has_long_range
    before = copy.deepcopy(target.to_dict())
    captured = {}

    def fake_init(
        self, model_config, aux_stream_dict, num_stages, block_size, *, draft_moe_selection
    ):
        nn.Module.__init__(self)
        captured["config"] = model_config.pretrained_config
        captured["layout"] = model_config.sparse_attention_config.to_sparse_params(
            pretrained_config=model_config.pretrained_config
        ).layout
        self._attn_params = {}

    monkeypatch.setattr(modeling_dspark.DSv4DSparkDraftModel, "__init__", fake_init)
    DSv41DSparkDraftModel(
        SimpleNamespace(
            pretrained_config=target, sparse_attention_config=CSA2SparseAttentionConfig()
        ),
        {},
        3,
        5,
    )
    draft = captured["config"]
    inner = draft.text_config if composite else draft
    for value in (draft, inner):
        assert value.compress_ratios == [0, 0, 0]
        assert value.kv_source_layer_ids == value.index_source_layer_ids == []
        assert value.candidate_source_layer_id is None
        assert value.engram_layer_ids == [] and value.engram_config is None
        assert (value.n_routed_experts, value.num_experts_per_tok) == (128, 3)
    assert [captured["layout"].layer(i).mode for i in range(3)] == [CSA2Mode.SWA] * 3
    assert len(inner.layer_descriptors) == 3
    assert all(not row.has_long_range for row in inner.layer_descriptors)
    assert target.to_dict() == before
    assert text.compress_ratios == [0, 0, 1, 1] and text.kv_source_layer_ids == [2]
    if cached_descriptors:
        assert text.layer_descriptors[2].has_long_range


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (10, 0),
    reason="The compact draft proposal requires Blackwell or newer",
)
@pytest.mark.parametrize("num_gens", [16])
def test_v41_sampled_batch_keeps_the_heads_greedy_proposals(monkeypatch, num_gens):
    """A temperature-1 batch without rejection sampling keeps the head's greedy proposals, which
    equal the drafts the worker samples from the corrected logits it no longer builds."""
    from tensorrt_llm._torch.custom_ops import torch_custom_ops
    from tensorrt_llm._torch.models.modeling_speculative import VanillaMarkov
    from tensorrt_llm._torch.modules.embedding import LMHead
    from tensorrt_llm._torch.modules.rms_norm import RMSNorm
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
    from tensorrt_llm._torch.speculative.interface import SpecMetadata
    from tensorrt_llm.mapping import Mapping

    # The BF16 head: its compact proposals then argmax the logits the sampler reads.
    monkeypatch.setattr(torch_custom_ops, "IS_FLASHINFER_MXFP8_CUTE_DSL_AVAILABLE", False)
    vocab, hidden, block, hc_mult = 129280, 1024, 5, 4
    gen = torch.Generator(device="cuda").manual_seed(19)
    with torch.inference_mode():
        lm_head = LMHead(vocab, hidden, dtype=torch.bfloat16).cuda()
        lm_head.weight.copy_(torch.randn(vocab, hidden, generator=gen, device="cuda") / hidden**0.5)
        markov = VanillaMarkov(vocab_size=vocab, markov_rank=256).cuda()
        # Small integer weights give the same exact bias in the FP32 and the BF16 chain.
        w1, w2 = markov.markov_w1.weight, markov.markov_w2.weight
        w1.copy_(torch.randint(-1, 2, w1.shape, generator=gen, device="cuda"))
        w1.mul_(torch.rand(w1.shape, generator=gen, device="cuda") < 0.05)
        w2.copy_(torch.randint(-1, 2, w2.shape, generator=gen, device="cuda"))
        norm = RMSNorm(hidden_size=hidden, eps=1e-6, dtype=torch.bfloat16).cuda()
        norm.weight.copy_(torch.rand(hidden, generator=gen, device="cuda") + 0.5)
        model = DSv41DSparkDraftModel.__new__(DSv41DSparkDraftModel)
        nn.Module.__init__(model)
        model.block_size = block
        model.lm_head = lm_head
        model._compact_tp_argmax = modeling_dspark.CompactTPArgmax()
        model.mtp_layers = [
            SimpleNamespace(
                hc_ffn=SimpleNamespace(collapse=mHC.collapse),
                norm=norm,
                markov_head=markov,
                confidence_head=None,
            )
        ]
        wrapper = modeling_dspark.DSv4DSparkForCausalLM.__new__(
            modeling_dspark.DSv4DSparkForCausalLM
        )
        nn.Module.__init__(wrapper)
        wrapper.dspark_model = model

        metadata = SpecMetadata(
            max_num_requests=num_gens,
            max_draft_len=block,
            max_total_draft_tokens=block,
            spec_dec_mode=SpeculativeDecodingMode.DSPARK,
        )
        # What an OpenAI request without sampling fields resolves to.
        metadata.update_is_all_greedy_sample(
            [
                SimpleNamespace(
                    sampling_config=SimpleNamespace(
                        temperature=1.0, top_k=None, top_p=1.0, min_p=None, seed=None
                    ),
                    state=LlmRequestState.GENERATION_IN_PROGRESS,
                    py_seq_slot=slot,
                    py_request_id=slot,
                    py_spec_sampling_params=None,
                    py_logits_post_processors=None,
                )
                for slot in range(num_gens)
            ]
        )
        assert not metadata.is_all_greedy_sample
        worker = DSv4DSparkWorker(
            SimpleNamespace(max_draft_len=block, spec_dec_mode=SpeculativeDecodingMode.DSPARK),
            Mapping(),
        )
        assert worker._can_reuse_draft_tokens(wrapper, metadata)

        block_hidden = torch.randn(
            num_gens, block, hc_mult, hidden, generator=gen, device="cuda"
        ).bfloat16()
        pre_mix = torch.rand(num_gens, block, hc_mult, 1, generator=gen, device="cuda")
        bonus = torch.randint(0, vocab, (num_gens,), generator=gen, device="cuda")
        proposals, _ = model.forward_head(block_hidden, bonus, pre_mix=pre_mix)
        _, _, corrected = model.forward_head(
            block_hidden, bonus, pre_mix=pre_mix, return_logits=True
        )
        sampled = worker.sample_draft_tokens(corrected, metadata, num_gens, num_contexts=0)
    assert corrected.shape == (num_gens, block, vocab)
    assert torch.equal(proposals.to(torch.int32), sampled)


@pytest.mark.cpu_only
def test_v41_explicit_draft_backend_preserves_nvfp4_conversion(monkeypatch):
    monkeypatch.setattr(
        ModelConfig,
        "_get_safetensors_header_for_tensor",
        mock_target(
            "tensorrt_llm._torch.model_config:ModelConfig._get_safetensors_header_for_tensor"
        )(staticmethod(lambda checkpoint_dir, tensor_name: {"dtype": "I8", "shape": [8, 8]})),
    )
    monkeypatch.setattr(
        model_config_module,
        "get_sm_version",
        (lambda: 100),
    )
    model_config = ModelConfig(
        pretrained_config=SimpleNamespace(
            _name_or_path="/unused", architectures=["DeepseekV41ForCausalLM"]
        ),
        sparse_attention_config=None,
        quant_config=QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES),
        moe_backend="TRTLLM",
    )
    draft_config = DSv41DSparkDraftModel._derive_draft_model_config(
        model_config, 4, 1, MoESelection(backend="MEGAMOE_CUTEDSL")
    )
    experts = draft_config.quant_config_dict["model.layers.4.mlp.experts"]
    assert experts.quant_algo is QuantAlgo.NVFP4
    assert experts.group_size == 16
    assert (draft_config.moe_backend, draft_config.moe_tactic) == ("MEGAMOE_CUTEDSL", None)
    assert model_config.quant_config_dict is None


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "role,has_eplb", [("context", False), ("context", True), ("generation", False)]
)
def test_v41_context_draft_uses_target_spec_when_draft_config_clears_it(
    monkeypatch, role, has_eplb
):
    from tensorrt_llm._torch.models import modeling_dspark_v41

    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", role)
    monkeypatch.setattr(modeling_dspark, "count_dspark_stages", Mock(return_value=3))
    monkeypatch.setattr(modeling_dspark, "validate_dspark_eplb_layer_base", Mock())
    monkeypatch.setattr(modeling_dspark, "_draft_moe_selection", Mock(return_value=None))

    selected_draft = Mock()

    def init_draft(self, *args, draft_model_cls, **kwargs):
        nn.Module.__init__(self)
        self.dspark_model = SimpleNamespace(
            context_kv_only=getattr(draft_model_cls, "context_kv_only", False)
        )
        selected_draft(draft_model_cls)

    monkeypatch.setattr(modeling_dspark.DSv4DSparkForCausalLM, "__init__", init_draft)
    target = SimpleNamespace(
        use_cuda_graph=True,
        cuda_graph_batch_sizes=(1, 4),
        moe_load_balancer=None,
        spec_config=SimpleNamespace(
            spec_dec_mode=SpeculativeDecodingMode.DSPARK,
            draft_is_embedded_in_target=True,
            speculative_model="unused-checkpoint",
            block_size=3,
        ),
    )
    draft = SimpleNamespace(
        pretrained_config=SimpleNamespace(model_type="deepseek_v41"),
        spec_config=None,
        moe_load_balancer=object() if has_eplb else None,
    )
    wrapper = modeling_dspark._build_dspark_draft(target, draft, None, SimpleNamespace())
    slim = role == "context" and not has_eplb
    expected = modeling_dspark_v41._DSv41DSparkContextDraftModel if slim else DSv41DSparkDraftModel
    selected_draft.assert_called_once_with(expected)
    assert wrapper.is_dspark_context_worker is (role == "context")
    assert wrapper.context_kv_only is slim
    assert wrapper.dspark_model.captures_batch_one_graph is (role == "generation")
