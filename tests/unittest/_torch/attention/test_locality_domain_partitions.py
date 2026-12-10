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
"""CPU checks for the locality-domain partition helpers of the TRTLLM backend."""

import contextlib
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention.attention import Attention
from tensorrt_llm._torch.attention.backends import trtllm as trtllm_backend
from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
    PredefinedAttentionMask,
)
from tensorrt_llm._torch.speculative.interface import SpecWorkerBase

pytestmark = pytest.mark.cpu_only


class _Metadata:
    """Stand-in exposing the fields the partition helpers touch."""

    locality_domain_enabled: bool

    def __init__(self, num_ctx, num_gen, ctx_tokens=(), gen_tokens=(), use_spec_decoding=False):
        self._num_contexts = num_ctx
        self._num_generations = num_gen
        self._num_ctx_tokens = sum(ctx_tokens)
        self._num_tokens = sum(ctx_tokens) + sum(gen_tokens)
        n = num_ctx + num_gen
        self.kv_lens_cuda_runtime = torch.arange(n)
        self.kv_lens_runtime = torch.arange(n)
        self.prompt_lens_cuda_runtime = torch.arange(n)
        self.prompt_lens_cpu_runtime = torch.arange(n)
        self.host_request_types_runtime = torch.zeros(n, dtype=torch.int)
        self.host_total_kv_lens = torch.zeros(2, dtype=torch.int)
        self.kv_cache_block_offsets = torch.zeros(1, n, 2, 4, dtype=torch.int)
        self.block_ids_per_seq = torch.zeros(n, 4, dtype=torch.int)
        self.locality_domain_workspaces = None
        self.locality_domain_cuda_graph_workspaces = None
        self.locality_domain_spec_decoding_bl_tree_masks = None
        self.locality_domain_cute_dsl_mla_split_plans = None
        self._cute_dsl_mla_split_plan = None
        self._cute_dsl_mla_split_plan_key = None
        self.locality_domain_num_ctx_tokens = list(ctx_tokens)
        self.use_spec_decoding = use_spec_decoding
        self.spec_decoding_generation_lengths = None
        self.spec_decoding_packed_mask = None
        self.spec_decoding_bl_tree_mask_offset = None
        self.spec_bl_tree_first_sparse_mask_offset_kv = None
        self.spec_decoding_bl_tree_mask = None
        self.spec_decoding_position_offsets = None
        self.spec_decoding_position_offsets_cpp = None
        self.spec_decoding_position_offsets_for_cpp = None

    @property
    def num_contexts(self):
        return self._num_contexts

    @property
    def num_generations(self):
        return self._num_generations


def _slice(
    *,
    ctx_req=(0, 0),
    gen_req=(0, 0),
    ctx_tok=(0, 0),
    gen_tok=(0, 0),
    ctx_kv=None,
    n=1,
):
    ctx_kv = ctx_tok if ctx_kv is None else ctx_kv
    num_ctx_tokens = ctx_tok[1] - ctx_tok[0]
    num_gen_tokens = gen_tok[1] - gen_tok[0]
    return {
        "ctx_req_start": ctx_req[0],
        "ctx_req_end": ctx_req[1],
        "gen_req_start": gen_req[0],
        "gen_req_end": gen_req[1],
        "ctx_token_start": ctx_tok[0],
        "ctx_token_end": ctx_tok[1],
        "ctx_kv_token_start": ctx_kv[0],
        "ctx_kv_token_end": ctx_kv[1],
        "gen_token_start": gen_tok[0],
        "gen_token_end": gen_tok[1],
        "num_ctx_reqs": ctx_req[1] - ctx_req[0],
        "num_gen_reqs": gen_req[1] - gen_req[0],
        "num_ctx_tokens": num_ctx_tokens,
        "num_gen_tokens": num_gen_tokens,
        "num_tokens": num_ctx_tokens + num_gen_tokens,
        "num_seqs": (ctx_req[1] - ctx_req[0]) + (gen_req[1] - gen_req[0]),
        "sequence_lengths": torch.ones(n),
        "kv_lengths": torch.ones(n),
        "prompt_lengths_cuda": torch.ones(n),
        "prompt_lengths_cpu": torch.ones(n),
        "host_context_lengths": torch.ones(n),
        "request_types": torch.ones(n, dtype=torch.int),
        "host_total_kv_lengths": torch.ones(2, dtype=torch.int),
        "block_offsets": torch.ones(1, n, 2, 4, dtype=torch.int),
    }


def _prepared(*slices):
    return [{"ld_slice": s} for s in slices]


def _gate_metadata(enabled=True, num_domains=2, **extra):
    fields = dict(
        locality_domain_enabled=enabled,
        kv_cache_manager=SimpleNamespace(num_locality_domains=num_domains),
        locality_domain_gen_req_splits=[0, 1, 2],
        runtime_features=None,
        beam_width=1,
        is_cross=False,
        enable_helix=False,
    )
    fields.update(extra)
    return SimpleNamespace(**fields)


_ATTN = SimpleNamespace(is_mla_enable=False)


def test_gate_requires_metadata_opt_in():
    forward_args = AttentionForwardArgs(output=torch.empty(1))
    assert not trtllm_backend._locality_domain_attention_enabled(
        _ATTN, _gate_metadata(enabled=False), forward_args
    )
    assert trtllm_backend._locality_domain_attention_enabled(_ATTN, _gate_metadata(), forward_args)
    assert not trtllm_backend._locality_domain_attention_enabled(
        _ATTN, _gate_metadata(num_domains=1), forward_args
    )
    assert not trtllm_backend._locality_domain_attention_enabled(
        _ATTN, _gate_metadata(locality_domain_gen_req_splits=None), forward_args
    )


@pytest.mark.parametrize(
    "metadata_extra, args_extra",
    [
        ({"beam_width": 2}, {}),
        ({"is_cross": True}, {}),
        ({"enable_helix": True}, {}),
        ({}, {"attention_mask_data": torch.zeros(1)}),
        ({}, {"cross_kv": torch.zeros(1)}),
        (
            {},
            {
                "mrope_rotary_cos_sin": torch.zeros(1, 8),
                "attention_input_type": AttentionInputType.context_only,
            },
        ),
    ],
)
def test_gate_rejects_unsliced_side_inputs(metadata_extra, args_extra):
    forward_args = AttentionForwardArgs(output=torch.empty(1), **args_extra)
    with pytest.raises(NotImplementedError, match="does not support"):
        trtllm_backend._locality_domain_attention_enabled(
            _ATTN, _gate_metadata(**metadata_extra), forward_args
        )


def test_gate_rejects_sparse_indices():
    forward_args = AttentionForwardArgs(output=torch.empty(1))
    forward_args.sparse_runtime_params.sparse_attn_indices = torch.zeros(1, dtype=torch.int)
    with pytest.raises(NotImplementedError, match="sparse"):
        trtllm_backend._locality_domain_attention_enabled(_ATTN, _gate_metadata(), forward_args)


@pytest.mark.parametrize(
    "kind, ld_slice",
    [
        ("mixed", _slice(ctx_req=(0, 1), gen_req=(2, 4), ctx_tok=(0, 5), gen_tok=(9, 11), n=3)),
        ("ctx_only", _slice(ctx_req=(1, 2), ctx_tok=(5, 9), n=1)),
        ("gen_only", _slice(ctx_req=(2, 2), gen_req=(4, 6), gen_tok=(2, 4), n=2)),
    ],
)
def test_scoped_metadata_counts_follow_the_slice(kind, ld_slice):
    metadata = _Metadata(num_ctx=2, num_gen=4, ctx_tokens=(5, 4), gen_tokens=(2, 2))
    full = {
        name: getattr(metadata, name)
        for name in ("_num_contexts", "_num_generations", "_num_ctx_tokens", "_num_tokens")
    }
    with trtllm_backend._locality_domain_metadata(metadata, ld_slice, 1):
        assert metadata.num_contexts == ld_slice["num_ctx_reqs"]
        assert metadata.num_generations == ld_slice["num_gen_reqs"]
        assert metadata._num_ctx_tokens == ld_slice["num_ctx_tokens"]
        assert metadata._num_tokens == ld_slice["num_tokens"]
        assert metadata.kv_lens_runtime is ld_slice["kv_lengths"]
        assert metadata.block_ids_per_seq is None
    for name, value in full.items():
        assert getattr(metadata, name) == value
    assert metadata.block_ids_per_seq is not None


def test_scoped_metadata_restores_after_exception():
    metadata = _Metadata(num_ctx=1, num_gen=2, ctx_tokens=(3,), gen_tokens=(1, 1))
    ld_slice = _slice(ctx_req=(0, 1), gen_req=(1, 2), ctx_tok=(0, 3), gen_tok=(3, 4), n=2)
    saved = dict(vars(metadata))
    with pytest.raises(ValueError):
        with trtllm_backend._locality_domain_metadata(metadata, ld_slice, 0):
            raise ValueError("injected")
    for name, value in saved.items():
        assert getattr(metadata, name) is value or getattr(metadata, name) == value


def test_forward_closes_locality_partition_generator_before_except_handler():
    """On dispatch failure, metadata restoration and runtime.join() complete before except runs."""
    events: list[str] = []

    class _FakeRuntime:
        def fork(self) -> None:
            events.append("fork")

        def join(self) -> None:
            events.append("join")

        @contextlib.contextmanager
        def partition_context(self, _domain_id: int):
            events.append("enter_ctx")
            try:
                yield
            finally:
                events.append("exit_ctx")

    runtime = _FakeRuntime()
    metadata = trtllm_backend.TrtllmAttentionMetadata.__new__(
        trtllm_backend.TrtllmAttentionMetadata
    )
    metadata._num_contexts = 1
    metadata._num_generations = 1
    metadata._num_ctx_tokens = 2
    metadata._num_tokens = 3
    metadata.locality_domain_enabled = True
    metadata.max_context_q_len_override = None
    metadata.is_cuda_graph = False
    metadata.enable_ragged_verification = False
    metadata.ragged_verify_lens = None
    metadata.kv_lens_cuda_runtime = torch.tensor([2, 4], dtype=torch.int32)
    metadata.kv_lens_runtime = torch.tensor([2, 4], dtype=torch.int32)
    metadata.prompt_lens_cuda_runtime = torch.tensor([2, 1], dtype=torch.int32)
    metadata.prompt_lens_cpu_runtime = torch.tensor([2, 1], dtype=torch.int32)
    metadata.host_request_types_runtime = torch.tensor([0, 1], dtype=torch.int32)
    metadata.host_total_kv_lens = torch.tensor([2, 4], dtype=torch.int64)
    metadata.kv_cache_block_offsets = torch.zeros((1, 2, 2, 4), dtype=torch.int32)
    metadata.workspace = torch.empty(0, dtype=torch.int8)
    metadata.cuda_graph_workspace = None
    metadata.workspace_reclaimable = True
    metadata.enable_flash_mla = False
    metadata.enable_helix = False
    metadata.cross = None
    metadata.beam_width = 1
    metadata.use_spec_decoding = False
    metadata.kv_cache_manager = None
    metadata._max_seq_len_storage = 16

    attn = trtllm_backend.TrtllmAttention.__new__(trtllm_backend.TrtllmAttention)
    attn.layer_idx = 0
    attn.local_layer_idx = 0
    attn.num_heads = 2
    attn.num_kv_heads = 1
    attn.head_dim = 2
    attn.v_head_dim = 2
    attn.pos_embd_params = None
    attn.sinks = None
    attn.predicted_tokens_per_seq = 1
    attn.is_mla_enable = False
    attn.sparse_params = None
    attn.has_fp8_kv_cache = False
    attn.has_fp4_kv_cache = False
    attn.has_fp8_qdq = False
    attn.has_nvfp4 = False
    attn.q_scaling = 1.0
    attn.kv_scale_orig_quant = None
    attn.kv_scale_quant_orig = None
    attn.print_skip_softmax_stat = False
    attn._quantize_sage_inputs = lambda *a, **k: None
    attn._ensure_rope_table_size = lambda *a, **k: None

    def _fake_partitions(q, k, v, md, fwd):
        runtime.fork()
        try:
            saved_ctx = md._num_contexts
            md._num_contexts = 0
            try:
                with runtime.partition_context(0):
                    yield (q, k, v, fwd)
            finally:
                md._num_contexts = saved_ctx
        finally:
            runtime.join()

    attn._attention_partitions = _fake_partitions

    class _BoomFmha:
        supports_workspace_reclamation = True

        def forward(self, *args, **kwargs):
            raise RuntimeError("workspace OOM")

    attn._fmha_manager = SimpleNamespace(select=lambda *a, **k: _BoomFmha())
    q = torch.empty((3, 8))
    fwd = AttentionForwardArgs(
        output=torch.empty((3, 4)),
        attention_input_type=AttentionInputType.mixed,
    )

    caught = False
    try:
        attn.forward(q, None, None, metadata, forward_args=fwd)
    except RuntimeError as exc:
        caught = True
        assert "workspace OOM" in str(exc)
        # While exc (and its traceback) is still live, the partition generator must already be closed.
        assert metadata._num_contexts == 1
        assert events == ["fork", "enter_ctx", "exit_ctx", "join"]
    assert caught


def test_scoped_metadata_slices_generation_indexed_spec_inputs():
    num_ctx, num_gen = 1, 6
    metadata = _Metadata(
        num_ctx, num_gen, ctx_tokens=(2,), gen_tokens=(3,) * 6, use_spec_decoding=True
    )
    metadata.spec_decoding_generation_lengths = torch.arange(num_gen)
    metadata.spec_decoding_packed_mask = torch.arange(num_gen * 6).view(num_gen, 3, 2)
    metadata.spec_decoding_bl_tree_mask_offset = torch.arange(num_gen) * 10
    metadata.spec_bl_tree_first_sparse_mask_offset_kv = torch.arange(num_gen) * 100
    metadata.spec_decoding_bl_tree_mask = torch.zeros(16, dtype=torch.int)
    metadata.spec_decoding_position_offsets = torch.arange(num_gen * 3)
    metadata.spec_decoding_position_offsets_for_cpp = metadata.spec_decoding_position_offsets.view(
        num_gen, 3
    )
    domain1_mask = torch.ones(16, dtype=torch.int)
    metadata.locality_domain_spec_decoding_bl_tree_masks = [None, domain1_mask]
    # Domain 1 owns generation requests 2..5 (batch rows 3..6).
    ld_slice = _slice(ctx_req=(1, 1), gen_req=(3, 7), gen_tok=(6, 18), n=4)
    with trtllm_backend._locality_domain_metadata(metadata, ld_slice, 1):
        torch.testing.assert_close(metadata.spec_decoding_generation_lengths, torch.arange(2, 6))
        torch.testing.assert_close(
            metadata.spec_decoding_packed_mask, torch.arange(12, 36).view(4, 3, 2)
        )
        torch.testing.assert_close(
            metadata.spec_decoding_bl_tree_mask_offset, torch.arange(2, 6) * 10
        )
        torch.testing.assert_close(
            metadata.spec_bl_tree_first_sparse_mask_offset_kv, torch.arange(2, 6) * 100
        )
        torch.testing.assert_close(
            metadata.spec_decoding_position_offsets, torch.arange(6, 18).view(4, 3)
        )
        assert (
            metadata.spec_decoding_position_offsets_cpp is metadata.spec_decoding_position_offsets
        )
        assert metadata.spec_decoding_bl_tree_mask is domain1_mask
    assert metadata.spec_decoding_generation_lengths.numel() == num_gen
    assert metadata.spec_decoding_position_offsets.dim() == 1
    assert metadata.spec_decoding_bl_tree_mask is not domain1_mask


def test_trtllm_metadata_spec_offsets_for_cpp_and_token_major_gen_view(monkeypatch):
    """Real ``TrtllmAttentionMetadata`` exposes ``spec_decoding_position_offsets_for_cpp``,
    slices cleanly under ``_locality_domain_metadata`` without a pre-set ``_cpp`` attribute,
    and accepts ``token_sparse`` on ``token_major_gen_view``."""
    from tensorrt_llm._torch.attention.backends.fmha import phased as phased_mod

    num_ctx, num_gen = 1, 6
    max_num_requests = 10
    md = object.__new__(trtllm_backend.TrtllmAttentionMetadata)
    md.max_num_requests = max_num_requests
    md._num_contexts = num_ctx
    md._num_generations = num_gen
    md._num_ctx_tokens = 2
    md._num_tokens = 2 + num_gen * 3
    md._seq_lens = torch.tensor([2] + [3] * num_gen, dtype=torch.int32)
    md._seq_lens_cuda = md._seq_lens.clone()
    md.kv_lens_runtime = torch.tensor([2] + [8] * num_gen, dtype=torch.int32)
    md.kv_lens_cuda_runtime = md.kv_lens_runtime.clone()
    md.prompt_lens_cpu_runtime = torch.tensor([2] + [5] * num_gen, dtype=torch.int32)
    md.prompt_lens_cuda_runtime = md.prompt_lens_cpu_runtime.clone()
    md.host_request_types_runtime = torch.tensor([0] + [1] * num_gen, dtype=torch.int32)
    md.host_total_kv_lens = torch.tensor([2, 48], dtype=torch.int64)
    md.kv_cache_block_offsets = torch.arange(14).view(1, 7, 2)
    md.block_ids_per_seq = None
    md.is_spec_decoding_enabled = True
    md.use_spec_decoding = True
    md.is_spec_dec_dynamic_tree = True
    md.spec_decoding_query_len = 3
    md.spec_decoding_generation_lengths = torch.arange(num_gen)
    md.spec_decoding_packed_mask = torch.arange(num_gen * 6).view(num_gen, 3, 2)
    md.spec_decoding_bl_tree_mask_offset = torch.arange(num_gen) * 10
    md.spec_bl_tree_first_sparse_mask_offset_kv = torch.arange(num_gen) * 100
    md.spec_decoding_bl_tree_mask = torch.zeros(16, dtype=torch.int)
    # Allocate oversized 1-D dynamic-tree capacity (max_num_requests=10 > num_gen=6,
    # buf_dim=5 > query_len=3) with tail sentinels (-999) so reshaping by allocated
    # capacity would mis-index domain 1.
    buf_dim = 5
    raw_offsets = torch.full((max_num_requests * buf_dim,), -999, dtype=torch.int32)
    raw_offsets[: num_gen * 3] = torch.arange(num_gen * 3, dtype=torch.int32)
    md.spec_decoding_position_offsets = raw_offsets
    md.locality_domain_spec_decoding_bl_tree_masks = [None, torch.ones(16, dtype=torch.int)]
    md.locality_domain_workspaces = None
    md.locality_domain_cuda_graph_workspaces = None
    md.locality_domain_cute_dsl_mla_split_plans = None
    md.ragged_verify_lens = None
    md._attn_num_rows = 0

    monkeypatch.setattr(phased_mod, "get_sm_version", lambda: 107)
    assert not hasattr(md, "spec_decoding_position_offsets_cpp")
    offsets_2d = md.spec_decoding_position_offsets_for_cpp
    assert offsets_2d is not None and offsets_2d.shape == (max_num_requests, buf_dim)

    # token_major_gen_view accepts optional token_sparse kwarg cleanly on the base class.
    assert md.token_major_gen_view() is None
    assert md.token_major_gen_view(token_sparse=False) is None
    assert md.token_major_gen_view(token_sparse=True) is None

    # Domain 1 owns generation requests 2..5 (batch rows 3..6) and must read compact rows 6..17,
    # never striding by buf_dim=5 into the -999 tail.
    ld_slice = _slice(ctx_req=(1, 1), gen_req=(3, 7), gen_tok=(6, 18), n=4)
    with trtllm_backend._locality_domain_metadata(md, ld_slice, 1):
        torch.testing.assert_close(
            md.spec_decoding_position_offsets, torch.arange(6, 18, dtype=torch.int32).view(4, 3)
        )
        assert md.spec_decoding_position_offsets_cpp is md.spec_decoding_position_offsets
    assert md.spec_decoding_position_offsets.dim() == 1
    assert not hasattr(md, "spec_decoding_position_offsets_cpp")


def test_scoped_metadata_gives_each_domain_its_own_cute_dsl_mla_split_plan():
    metadata = _Metadata(num_ctx=0, num_gen=4, gen_tokens=(1,) * 4)
    full_plan = torch.zeros(4, dtype=torch.int32)
    metadata._cute_dsl_mla_split_plan = full_plan
    metadata._cute_dsl_mla_split_plan_key = ("full",)
    metadata.locality_domain_cute_dsl_mla_split_plans = [(None, None), (None, None)]
    slices = [
        _slice(ctx_req=(0, 0), gen_req=(0, 2), gen_tok=(0, 2), n=2),
        _slice(ctx_req=(0, 0), gen_req=(2, 4), gen_tok=(2, 4), n=2),
    ]
    written = []
    for domain, ld_slice in enumerate(slices):
        with trtllm_backend._locality_domain_metadata(metadata, ld_slice, domain):
            # Each domain starts from its own (empty) plan, never another domain's.
            assert metadata._cute_dsl_mla_split_plan is None
            assert metadata._cute_dsl_mla_split_plan_key is None
            plan = torch.full((2,), domain, dtype=torch.int32)
            metadata._cute_dsl_mla_split_plan = plan
            metadata._cute_dsl_mla_split_plan_key = (domain,)
            written.append(plan)
    assert metadata._cute_dsl_mla_split_plan is full_plan
    assert metadata._cute_dsl_mla_split_plan_key == ("full",)
    plans = metadata.locality_domain_cute_dsl_mla_split_plans
    assert [plan for plan, _ in plans] == written
    assert [key for _, key in plans] == [(0,), (1,)]
    # A later layer of the same step reuses its domain's plan.
    with trtllm_backend._locality_domain_metadata(metadata, slices[1], 1):
        assert metadata._cute_dsl_mla_split_plan is written[1]
        assert metadata._cute_dsl_mla_split_plan_key == (1,)

    metadata.locality_domain_enabled = False
    trtllm_backend.TrtllmAttentionMetadata._invalidate_mla_scheduler_buffers(metadata)
    assert metadata._cute_dsl_mla_split_plan_key is None
    assert [plan for plan, _ in plans] == written
    assert [key for _, key in plans] == [None, None]


def _coverage(prepared, kind, num_q_rows, metadata, num_kv_rows=None, dense_ctx_kv=False):
    trtllm_backend._validate_locality_domain_coverage(
        metadata, prepared, kind, num_q_rows, num_kv_rows, dense_ctx_kv
    )


def test_coverage_accepts_exact_tilings():
    metadata = _Metadata(num_ctx=2, num_gen=4, ctx_tokens=(5, 4), gen_tokens=(1,) * 4)
    mixed = _prepared(
        _slice(ctx_req=(0, 1), gen_req=(2, 4), ctx_tok=(0, 5), gen_tok=(9, 11)),
        _slice(ctx_req=(1, 2), gen_req=(4, 6), ctx_tok=(5, 9), gen_tok=(11, 13)),
    )
    _coverage(mixed, AttentionInputType.mixed, 13, metadata)
    ctx_only = _prepared(
        _slice(ctx_req=(0, 1), ctx_tok=(0, 5), ctx_kv=(0, 40)),
        _slice(ctx_req=(1, 2), ctx_tok=(5, 9), ctx_kv=(40, 70)),
    )
    _coverage(
        ctx_only, AttentionInputType.context_only, 9, metadata, num_kv_rows=70, dense_ctx_kv=True
    )
    gen_only = _prepared(
        _slice(ctx_req=(1, 1), gen_req=(2, 4), gen_tok=(0, 2)),
        _slice(ctx_req=(2, 2), gen_req=(4, 6), gen_tok=(2, 4)),
    )
    _coverage(gen_only, AttentionInputType.generation_only, 4, metadata)
    # One empty domain: the other must carry the whole batch.
    all_in_one = _prepared(_slice(ctx_req=(0, 2), gen_req=(2, 6), ctx_tok=(0, 9), gen_tok=(9, 13)))
    _coverage(all_in_one, AttentionInputType.mixed, 13, metadata)


@pytest.mark.parametrize(
    "prepared, kind, num_q_rows, match",
    [
        # Hole in the generation tokens: stale splits after a draft rewrite.
        (
            _prepared(
                _slice(ctx_req=(1, 1), gen_req=(2, 4), gen_tok=(0, 2)),
                _slice(ctx_req=(2, 2), gen_req=(4, 6), gen_tok=(2, 4)),
            ),
            AttentionInputType.generation_only,
            12,
            "generation tokens",
        ),
        # Overlapping context tokens.
        (
            _prepared(
                _slice(ctx_req=(0, 1), gen_req=(2, 4), ctx_tok=(0, 6), gen_tok=(9, 11)),
                _slice(ctx_req=(1, 2), gen_req=(4, 6), ctx_tok=(5, 9), gen_tok=(11, 13)),
            ),
            AttentionInputType.mixed,
            13,
            "context tokens",
        ),
        # Out of bounds request range.
        (
            _prepared(
                _slice(ctx_req=(0, 1), gen_req=(2, 4), ctx_tok=(0, 5), gen_tok=(9, 11)),
                _slice(ctx_req=(1, 2), gen_req=(4, 7), ctx_tok=(5, 9), gen_tok=(11, 13)),
            ),
            AttentionInputType.mixed,
            13,
            "generation requests",
        ),
        # Missing a domain entirely.
        (
            _prepared(_slice(ctx_req=(0, 1), gen_req=(2, 4), ctx_tok=(0, 5), gen_tok=(9, 11))),
            AttentionInputType.mixed,
            13,
            "do not tile",
        ),
        # Negative start.
        (
            _prepared(_slice(ctx_req=(0, 2), gen_req=(2, 6), ctx_tok=(0, 9), gen_tok=(-1, 13))),
            AttentionInputType.mixed,
            13,
            "generation tokens",
        ),
    ],
)
def test_coverage_rejects_partial_or_overlapping_slices(prepared, kind, num_q_rows, match):
    metadata = _Metadata(num_ctx=2, num_gen=4, ctx_tokens=(5, 4), gen_tokens=(1,) * 4)
    with pytest.raises(RuntimeError, match=match):
        _coverage(prepared, kind, num_q_rows, metadata)


def test_coverage_rejects_token_major_presentation():
    metadata = _Metadata(num_ctx=0, num_gen=2, gen_tokens=(3, 3))
    metadata.kv_lens_runtime = torch.arange(6)
    prepared = _prepared(
        _slice(gen_req=(0, 1), gen_tok=(0, 3)), _slice(gen_req=(1, 2), gen_tok=(3, 6))
    )
    with pytest.raises(RuntimeError, match="rows for"):
        _coverage(prepared, AttentionInputType.generation_only, 6, metadata)


def test_mrope_overrides_follow_kernel_indexing():
    num_ctx, num_q_rows, per_token = 2, 7, 4
    cos_sin = torch.arange(num_q_rows * per_token, dtype=torch.float).view(1, -1)
    deltas = torch.arange(5).view(5, 1)
    forward_args = AttentionForwardArgs(
        output=torch.empty(1), mrope_rotary_cos_sin=cos_sin, mrope_position_deltas=deltas
    )
    # Domain 1: context tokens [3, 7), generation requests 2..4 (rows 4..6).
    ld_slice = _slice(ctx_req=(1, 2), gen_req=(4, 7), ctx_tok=(3, 7), gen_tok=(7, 10))
    overrides = trtllm_backend._locality_domain_mrope_overrides(
        forward_args, ld_slice, num_ctx, num_q_rows
    )
    torch.testing.assert_close(
        overrides["mrope_rotary_cos_sin"],
        torch.arange(3 * per_token, 7 * per_token, dtype=torch.float).view(1, -1),
    )
    torch.testing.assert_close(overrides["mrope_position_deltas"], deltas[2:5])

    # A domain with only generation rows gets no cos/sin; one with only
    # context rows gets no deltas.
    gen_only = trtllm_backend._locality_domain_mrope_overrides(
        forward_args, _slice(gen_req=(2, 4), gen_tok=(0, 2)), num_ctx, num_q_rows
    )
    assert gen_only["mrope_rotary_cos_sin"] is None
    torch.testing.assert_close(gen_only["mrope_position_deltas"], deltas[0:2])
    ctx_only = trtllm_backend._locality_domain_mrope_overrides(
        forward_args, _slice(ctx_req=(0, 1), ctx_tok=(0, 3)), num_ctx, num_q_rows
    )
    assert ctx_only["mrope_position_deltas"] is None

    with pytest.raises(RuntimeError, match="cannot slice"):
        trtllm_backend._locality_domain_mrope_overrides(forward_args, ld_slice, num_ctx, 5)


@pytest.mark.parametrize(
    "num_live, ld_slice",
    [
        # Domain 1 holds context tokens [64, 127) of 127 live tokens.
        (127, _slice(ctx_req=(1, 2), ctx_tok=(64, 127))),
        # Domain 1 holds context tokens [32, 64) of 64 live tokens.
        (64, _slice(ctx_req=(1, 2), ctx_tok=(32, 64))),
    ],
)
def test_padded_mrope_table_slices_on_live_rows(num_live, ld_slice):
    """A padded prefill graph packs a cos/sin row for every bucket row; attention trims it with q."""
    bucket, row_width = 128, 128
    cos_sin = torch.arange(bucket * row_width, dtype=torch.float).view(1, -1)
    recorded = {}

    def backend_forward(q, k, v, metadata, forward_args):
        recorded["forward_args"] = forward_args
        return forward_args.output

    module = SimpleNamespace(
        attn=SimpleNamespace(forward=backend_forward, layer_idx=0),
        mapping=SimpleNamespace(has_cp_helix=lambda: False),
        offers_gated_fp8_out=False,
        _get_output_quant_flags=lambda: (False, False),
    )
    metadata = SimpleNamespace(
        num_tokens=num_live,
        mixed_precision_kv_staging=lambda layer_idx: contextlib.nullcontext(),
    )
    Attention._attn_impl(
        module,
        torch.zeros(bucket, 8),
        None,
        None,
        metadata,
        PredefinedAttentionMask.CAUSAL,
        cos_sin,
        None,
        None,
        None,
        output=torch.zeros(bucket, 8),
    )
    forward_args = recorded["forward_args"]
    # A view of the packed table, so a graph keeps reading it in place.
    assert forward_args.mrope_rotary_cos_sin.data_ptr() == cos_sin.data_ptr()
    assert forward_args.mrope_rotary_cos_sin.numel() == num_live * row_width

    overrides = trtllm_backend._locality_domain_mrope_overrides(forward_args, ld_slice, 2, num_live)
    start, end = ld_slice["ctx_token_start"], ld_slice["ctx_token_end"]
    torch.testing.assert_close(
        overrides["mrope_rotary_cos_sin"], cos_sin[:, start * row_width : end * row_width]
    )


def test_draft_context_without_manager_disables_partitioning():
    metadata = SimpleNamespace(locality_domain_enabled=True)
    with SpecWorkerBase.draft_kv_cache_context(None, metadata, None) as inner:
        assert inner is metadata
        assert metadata.locality_domain_enabled is False
    assert metadata.locality_domain_enabled is True

    with pytest.raises(RuntimeError):
        with SpecWorkerBase.draft_kv_cache_context(None, metadata, None):
            raise RuntimeError("injected")
    assert metadata.locality_domain_enabled is True

    with SpecWorkerBase.draft_kv_cache_context(
        None, metadata, None, enable_draft_locality_domain_forkjoin=True
    ):
        assert metadata.locality_domain_enabled is True


def test_mla_gen_state_slices_per_domain_and_zeroes_separate_counters(monkeypatch):
    ranges = {0: (0, 3), 1: (3, 5)}
    monkeypatch.setattr(
        trtllm_backend,
        "_build_locality_domain_slices",
        lambda metadata, ld, *args, **kwargs: _slice(gen_req=ranges[ld]),
    )
    metadata = SimpleNamespace(
        kv_cache_manager=SimpleNamespace(num_locality_domains=2),
        num_contexts=0,
        locality_domain_mla_gen_state=None,
    )
    cu_q = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int32)
    cu_kv = torch.tensor([0, 10, 20, 35, 40, 60], dtype=torch.int32)
    counter = torch.ones(1, dtype=torch.int32)

    trtllm_backend._prepare_locality_domain_mla_gen_state_from_full(
        metadata, cu_q, cu_kv, counter, None, None, total_gen_tokens=5
    )

    first, second = metadata.locality_domain_mla_gen_state
    assert first["cu_q_seqlens"].tolist() == [0, 1, 2, 3]
    assert first["cu_kv_seqlens"].tolist() == [0, 10, 20, 35]
    assert second["cu_q_seqlens"].tolist() == [0, 1, 2]
    assert second["cu_kv_seqlens"].tolist() == [0, 5, 25]
    # A slice from row 0 is a view; only the later domain needs a rebased copy.
    assert first["cu_q_seqlens"].data_ptr() == cu_q.data_ptr()
    assert second["cu_q_seqlens"].data_ptr() != cu_q.data_ptr()
    assert first["fmha_scheduler_counter"].tolist() == [0]
    assert second["fmha_scheduler_counter"].tolist() == [0]
    assert first["fmha_scheduler_counter"].data_ptr() != second["fmha_scheduler_counter"].data_ptr()
    assert counter.tolist() == [1]
