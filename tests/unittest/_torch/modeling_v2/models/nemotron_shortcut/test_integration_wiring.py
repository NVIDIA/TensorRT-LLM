# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for Nemotron Shortcut integration wiring."""

from __future__ import annotations

import contextlib
import sys
import threading
from functools import partial
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import decoder as shortcut_decoder
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import gdp as shortcut_gdp
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import indexer as shortcut_indexer
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import (
    DepDraftHead,
    DepShardedLmHead,
    ShortcutDecoder,
    ShortcutForCausalLM,
    bind_projection,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.gdp import (
    _recurrent_rows,
    prepare_gdp_step,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.indexer import IndexState
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_10x__default import (
    modeling as nvfp4_modeling,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_10x__default import (
    ops as nvfp4_ops,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_10x__default.ops import (
    Fp8Projection,
    Nvfp4Projection,
    fused_nvfp4_experts,
    grouped_quantized_experts,
    make_merged_fp8_outputs,
    quant_plan,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_topk_rows_fp16 import (
    index_topk_rows_fp16,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_topk_rows_unsorted import (
    index_topk_rows_unsorted,
)

pytestmark = pytest.mark.cpu_only


def test_quant_plan_produces_single_format_plan_without_tensor_mutation() -> None:
    scale_a = torch.tensor([0.25], dtype=torch.float32)
    scale_b = torch.tensor([0.25], dtype=torch.float32)
    scale_c = torch.tensor([0.5], dtype=torch.float32)
    p1 = bind_projection(
        Fp8Projection(torch.empty((16, 16), dtype=torch.float8_e4m3fn), scale_a, scale_a)
    )
    p2 = bind_projection(
        Fp8Projection(torch.empty((16, 16), dtype=torch.float8_e4m3fn), scale_b, scale_b)
    )
    p3 = bind_projection(
        Fp8Projection(torch.empty((16, 16), dtype=torch.float8_e4m3fn), scale_c, scale_c)
    )
    plan = quant_plan((p1, p2))
    assert plan is not None and plan.kind == "fp8"
    assert plan.wants(1)
    assert quant_plan((p1, p3)) is None

    m1, m2 = make_merged_fp8_outputs(
        [Fp8Projection(torch.empty((16, 16), dtype=torch.float8_e4m3fn), scale_a, scale_a)],
        [Fp8Projection(torch.empty((16, 16), dtype=torch.float8_e4m3fn), scale_b, scale_b)],
    )
    merged_plan = quant_plan((bind_projection(m1), bind_projection(m2)))
    assert merged_plan is not None and merged_plan.kind == "fp8"
    assert not merged_plan.wants(32)
    assert merged_plan.wants(33)

    nv = bind_projection(
        Nvfp4Projection(
            torch.empty((128, 32), dtype=torch.uint8),
            torch.empty((128 * 4,), dtype=torch.uint8),
            scale_a,
            scale_a,
            128,
            low_m=True,
        )
    )
    nv_plan = quant_plan((nv,))
    assert nv_plan is not None and nv_plan.kind == "nvfp4"
    assert not nv_plan.wants(8)
    assert nv_plan.wants(32)
    assert quant_plan((p1, nv)) is None


def test_dep_draft_head_requires_group_greedy_and_graph_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    head = SimpleNamespace(
        weight=torch.empty((16, 16), dtype=torch.float8_e4m3fn),
        input_scale=torch.tensor([1.0]),
        weight_scale=torch.tensor([1.0]),
        dtype=torch.bfloat16,
    )
    lam = SimpleNamespace(fits_rows=lambda rows, elem_b: rows <= 64)
    lm_head = SimpleNamespace(_lam=lam, _head=head)
    draft_head = DepDraftHead(lm_head)

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert draft_head.supports(8) is False

    draft_head.set_group_greedy_allowed(True)
    assert draft_head.supports(8) is True
    assert draft_head.supports(128) is False

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert draft_head.supports(8) is False

    dummy_model = SimpleNamespace(_dep_draft_head=None)
    assert ShortcutForCausalLM.samples_from_vocab_shards.fget(dummy_model) is False
    assert ShortcutForCausalLM.samples_greedy_from_vocab_shards.fget(dummy_model) is False
    dummy_model._dep_draft_head = draft_head
    assert ShortcutForCausalLM.samples_from_vocab_shards.fget(dummy_model) is False
    assert ShortcutForCausalLM.samples_greedy_from_vocab_shards.fget(dummy_model) is True


def test_prepare_gdp_step_allows_none_intermediate_state_indices_under_replay() -> None:
    meta = SimpleNamespace(
        state_indices=torch.tensor([3, 7], dtype=torch.int32),
        has_initial_states=torch.tensor([False, False]),
        query_start_loc=torch.tensor([0, 3, 6], dtype=torch.int32),
        query_start_loc_long=torch.tensor([0, 3, 6], dtype=torch.int64),
    )
    md = SimpleNamespace(
        num_contexts=0,
        num_ctx_tokens=0,
        seq_lens=torch.tensor([3, 3], dtype=torch.int32),
        mamba_metadata=meta,
        kv_cache_manager=SimpleNamespace(intermediate_state_indices=None),
    )
    step = prepare_gdp_step(md, n_rows=6)
    assert step.decodes == 2
    assert step.width == 3
    assert step.intermediate_rows is None

    md.kv_cache_manager.intermediate_state_indices = torch.tensor([10, 11, 12], dtype=torch.int32)
    step_non_replay = prepare_gdp_step(md, n_rows=6)
    assert torch.equal(step_non_replay.intermediate_rows, torch.tensor([10, 11], dtype=torch.int32))


def test_call_experts_and_fused_nvfp4_small_m_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, tuple[object, ...]]] = []
    out_sentinel = torch.zeros((4, 256), dtype=torch.float32)

    monkeypatch.setattr(nvfp4_ops, "small_m_supported", lambda *a: True)
    monkeypatch.setattr(
        nvfp4_ops,
        "small_m_nvfp4_preq_moe",
        lambda *a: (seen.append(("small_m_preq", a)), out_sentinel)[1],
    )
    monkeypatch.setattr(
        nvfp4_ops,
        "small_m_nvfp4_moe",
        lambda *a: (seen.append(("small_m", a)), out_sentinel)[1],
    )
    monkeypatch.setattr(
        nvfp4_ops,
        "nvfp4_fused_preq_moe",
        lambda *a: (seen.append(("fused_preq", a)), out_sentinel)[1],
    )

    up = Nvfp4Projection(
        torch.empty((4, 256, 128), dtype=torch.uint8),
        torch.empty((4, 256, 16), dtype=torch.uint8),
        torch.ones(4),
        torch.ones(4),
        256,
        uniform_input_scale=True,
    )
    down = Nvfp4Projection(
        torch.empty((4, 256, 128), dtype=torch.uint8),
        torch.empty((4, 256, 16), dtype=torch.uint8),
        torch.ones(4),
        torch.ones(4),
        256,
        uniform_input_scale=True,
    )
    dec = ShortcutDecoder.__new__(ShortcutDecoder)
    dec.moe_ep_rank = 0
    dec.clamp = 16.0
    p = {
        "placement": None,
        "experts_up": up,
        "experts_down": down,
        "expert_op": partial(fused_nvfp4_experts, num_slots=16, batch_invariant=False),
    }
    x = torch.zeros((4, 256), dtype=torch.bfloat16)
    ids = torch.zeros((4, 2), dtype=torch.int32)
    weights = torch.ones((4, 2), dtype=torch.float32)
    x_fp4 = (torch.zeros((4, 128), dtype=torch.uint8), torch.zeros((4, 16), dtype=torch.uint8))

    assert dec._call_experts(p, x, ids, weights, x_fp4=x_fp4) is out_sentinel
    assert seen[-1][0] == "small_m_preq"

    assert dec._call_experts(p, x, ids, weights) is out_sentinel
    assert seen[-1][0] == "small_m"

    p["expert_op"] = partial(fused_nvfp4_experts, num_slots=16, batch_invariant=True)
    assert dec._call_experts(p, x, ids, weights, x_fp4=x_fp4) is out_sentinel
    assert seen[-1][0] == "fused_preq"

    monkeypatch.setattr(nvfp4_modeling, "IS_CUTLASS_DSL_AVAILABLE", True)
    monkeypatch.setattr(nvfp4_modeling, "is_blackwell_datacenter", lambda: True)
    nv_dec = nvfp4_modeling.Nvfp4Decoder.__new__(nvfp4_modeling.Nvfp4Decoder)
    torch.nn.Module.__init__(nv_dec)
    nv_dec.moe_ep_size = 2
    nv_dec.batch_invariant = False
    nv_dec.model_config = SimpleNamespace(moe_disable_finalize_fusion=False)
    nv_dec.topk = 2
    nv_dec.clamp = 16.0
    online_views = {
        "experts_up": up,
        "experts_down": down,
        "expert_op": grouped_quantized_experts,
        "placement": SimpleNamespace(online=True),
        "use_nvfp4_ag": True,
    }
    monkeypatch.setattr(ShortcutDecoder, "_moe_views", lambda self, prefix: online_views.copy())
    resolved = nv_dec._moe_views("l0_")
    assert resolved["expert_op"] is grouped_quantized_experts
    assert resolved["use_nvfp4_ag"] is False


@pytest.mark.parametrize(
    ("enable_penalty", "watermark_ready", "group_greedy", "capturing", "expect_fast"),
    [
        (False, False, True, False, True),
        (False, False, None, True, False),
        (True, False, True, False, False),
        (False, True, True, False, False),
    ],
)
def test_dep_verify_argmax_gates_penalty_and_watermark(
    monkeypatch: pytest.MonkeyPatch,
    enable_penalty: bool,
    watermark_ready: bool,
    group_greedy: bool | None,
    capturing: bool,
    expect_fast: bool,
) -> None:
    calls: list[str] = []
    precomputed = torch.tensor([11, 22], dtype=torch.int32)
    full_logits = torch.ones((2, 16), dtype=torch.bfloat16)

    class _FakeDraftHead:
        def set_group_greedy_allowed(self, allowed: bool) -> None:
            self.allowed = allowed

        def supports(self, rows: int) -> bool:
            return rows > 0

        def sample(self, x: torch.Tensor) -> torch.Tensor:
            calls.append("dep_sample")
            return precomputed

    class _FakeSpecWorker:
        guided_decoder = None
        _dep_precomputed_tokens = None

        def _verifies_target_by_argmax(self) -> bool:
            return True

        def __call__(self, **kw: object) -> dict[str, object]:
            return {"logits": kw["logits"], "pre": self._dep_precomputed_tokens}

    class _FakeModel:
        is_last_pp = True
        mtp_enabled = True
        _bcg_state = None
        eplb = SimpleNamespace(forward_scope=contextlib.nullcontext)

        def __call__(self, *a: object, **kw: object) -> torch.Tensor:
            return torch.zeros((2, 8), dtype=torch.bfloat16)

    lm = ShortcutForCausalLM.__new__(ShortcutForCausalLM)
    torch.nn.Module.__init__(lm)
    lm.model = _FakeModel()
    lm.lm_head = object()
    lm.draft_model = object()
    lm.spec_worker = _FakeSpecWorker()
    lm._dep_draft_head = _FakeDraftHead()
    lm.logits_processor = lambda *a, **kw: (calls.append("logits_processor"), full_logits)[1]
    monkeypatch.setattr(shortcut_decoder, "is_in_breakable_cuda_graph", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)

    attn_md = SimpleNamespace(num_contexts=0, request_ids=[0, 1], padded_num_tokens=None)
    spec_md = SimpleNamespace(
        gather_ids=torch.tensor([0, 1]),
        is_all_greedy_sample=True,
        group_all_greedy_sample=group_greedy,
        return_generation_logits=False,
        enable_penalty=enable_penalty,
        watermark_ready=watermark_ready,
        runtime_draft_len=2,
    )
    out = lm.forward(
        attn_metadata=attn_md,
        input_ids=torch.tensor([1, 2]),
        position_ids=torch.tensor([0, 1]),
        spec_metadata=spec_md,
    )
    if expect_fast:
        assert calls == ["dep_sample"]
        assert out["pre"] is precomputed
        assert tuple(out["logits"].shape) == (0, 0)
    else:
        assert calls == ["logits_processor"]
        assert out["pre"] is None
        assert out["logits"] is full_logits


def test_bind_cache_layout_mnnvl_consensus_and_eager_dep_lmhead_lamport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.modeling_v2.catalog.comm import mnnvl_allreduce

    votes = [True, False]
    seen_ok: list[bool] = []
    monkeypatch.setattr(shortcut_decoder.archs, "is_sm100_or_sm103", lambda dev=None: True)
    monkeypatch.setattr(
        mnnvl_allreduce,
        "mnnvl_workspace_args",
        lambda mapping, **kw: {
            "comm_buffer": torch.zeros((3, 1024), dtype=torch.bfloat16),
            "buffer_flags": torch.zeros((4,), dtype=torch.int32),
            "world": 2,
        },
    )
    monkeypatch.setattr(
        Distributed,
        "get",
        classmethod(
            lambda cls, mapping: SimpleNamespace(
                tp_allgather=lambda ok: (seen_ok.append(ok), list(votes))[1]
            )
        ),
    )
    lam_calls: list[tuple[torch.device, int | None]] = []
    head_stub = SimpleNamespace(
        weight=torch.empty((8, 16), dtype=torch.float8_e4m3fn),
        dtype=torch.bfloat16,
    )
    dep_head = DepShardedLmHead(
        head_stub, dp_size=2, tp_group=[0, 1], process_group=None, vocab_size=16, mapping=object()
    )
    assert dep_head.vocab_size_padded == 16
    monkeypatch.setattr(
        dep_head,
        "init_lamport",
        lambda dev, max_rows=None: lam_calls.append((dev, max_rows)),
    )

    dec = ShortcutDecoder.__new__(ShortcutDecoder)
    torch.nn.Module.__init__(dec)
    dec.local_layer_ids = ()
    dec.kinds = ()
    dec.w = {"embed": torch.zeros((2, 16))}
    dec.index = None
    dec.attn_dp = True
    dec.batch_invariant = False
    dec.deterministic_allreduce = False
    dec.tp_size = 2
    dec.hidden = 16
    dec._mapping = object()
    dec._dep_lam = object()
    dec._on_bind_cache_layout = dep_head.init_lamport
    dec._moe_stream = None
    dec._mnnvl_ar = None
    dec._cache_bound = False

    md = SimpleNamespace(
        kv_cache_manager=SimpleNamespace(mamba_layer_cache=True, layer_offsets={}),
        host_kv_cache_pool_mapping=torch.zeros((0, 1), dtype=torch.int32),
    )
    assert list(dec.named_modules()) == [("", dec)]
    dec._bind_cache_layout(md)
    assert lam_calls == [(torch.device("cpu"), shortcut_decoder._DEP_LMHEAD_MAX_ROWS)]
    assert dec._mnnvl_ar is None
    assert seen_ok == [True]

    votes[:] = [True, True]
    dec._bind_cache_layout(md)
    assert dec._mnnvl_ar is not None
    assert seen_ok == [True, True]

    # Local MNNVL workspace failure must still participate in tp_allgather(False) and leave _mnnvl_ar None.
    dec._mnnvl_ar = None
    votes[:] = [False, True]

    def _raise_mnnvl(mapping, **kw):
        raise RuntimeError("multicast unavailable")

    monkeypatch.setattr(mnnvl_allreduce, "mnnvl_workspace_args", _raise_mnnvl)
    dec._bind_cache_layout(md)
    assert dec._mnnvl_ar is None
    assert seen_ok == [True, True, False]


def test_index_state_fp16_logits_requires_nvfp4_index_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.indexer.archs.is_sm100_or_sm103",
        lambda dev=None: True,
    )
    mapping = SimpleNamespace(enable_attention_dp=True, tp_size=4)
    state = IndexState(
        topk=64,
        layers=[0],
        num_sms=1,
        index_dim=64,
        batch_invariant=False,
        nvfp4_kv=True,
        mapping=mapping,
    )
    assert state.union is True
    assert state._use_fp16_logits(4096) is False
    assert state._use_fp16_logits(4096, nvfp4_index=False) is False
    assert state._use_fp16_logits(4096, nvfp4_index=True) is True
    assert state._use_fp16_logits(2048, nvfp4_index=True) is False

    # 16-bit self-sampling prefill requires index_topk >= 8; topk=4 stays in FP32.
    state_topk4 = IndexState(
        topk=4,
        layers=[0],
        num_sms=1,
        index_dim=64,
        batch_invariant=False,
        nvfp4_kv=True,
        mapping=mapping,
    )
    assert state_topk4._use_fp16_logits(4096, nvfp4_index=True) is False
    state_topk8 = IndexState(
        topk=8,
        layers=[0],
        num_sms=1,
        index_dim=64,
        batch_invariant=False,
        nvfp4_kv=True,
        mapping=mapping,
    )
    assert state_topk8._use_fp16_logits(4096, nvfp4_index=True) is True
    with pytest.raises(AssertionError):
        index_topk_rows_fp16.is_valid(
            torch.zeros((1, 16), dtype=torch.float16),
            torch.tensor([16], dtype=torch.int32),
            torch.zeros((1, 4), dtype=torch.int32),
        )

    # bind() propagates kv_cache_manager.nvfp4_index_key onto IndexState.
    md = SimpleNamespace(
        max_total_draft_tokens=0,
        max_num_sequences=2,
        max_seq_len=64,
        kv_cache_manager=SimpleNamespace(mixed_precision_max_seq_len=64, nvfp4_index_key=False),
    )
    state.bind(md, torch.device("cpu"))
    assert state._use_fp16_logits(4096) is False
    md.kv_cache_manager.nvfp4_index_key = True
    state.bind(md, torch.device("cpu"))
    assert state._use_fp16_logits(4096) is True


def test_index_state_decode_plan_splits_wide_requests_within_block_m(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Decode requests wider than _DECODE_ROWS split into tiles capped at work.block_m."""
    monkeypatch.setitem(
        sys.modules,
        "tensorrt_llm._torch.kernels.blackwell.top_k.gvr_topk_decode_self_sampling_host",
        SimpleNamespace(warmup_prefill=lambda *a, **kw: None),
    )

    class _KvMgr(SimpleNamespace):
        __hash__ = object.__hash__

    state = IndexState(topk=8, layers=[0], num_sms=1, index_dim=64, nvfp4_kv=False)
    kv_mgr = _KvMgr(mixed_precision_max_seq_len=32, nvfp4_index_key=False)
    md = SimpleNamespace(
        max_total_draft_tokens=19,
        max_num_sequences=2,
        max_seq_len=32,
        num_seqs=2,
        kv_lens_cuda_runtime=torch.tensor([24, 30], dtype=torch.int32),
        kv_cache_block_offsets=torch.zeros((1, 2, 2, 1), dtype=torch.int32),
        kv_cache_manager=kv_mgr,
    )
    state.bind(md, torch.device("cpu"))
    state._layouts[kv_mgr] = SimpleNamespace(pool=0, nvfp4_planes=None, bf16_planes=None)
    plan = state.decode_plan(md, n_rows=40)
    assert len(plan.passes) == 1
    work = plan.passes[0]
    assert work.block_m == 16
    assert work.tile_starts.tolist() == [0, 16, 20, 36]
    assert work.tile_sizes.tolist() == [16, 4, 16, 4]
    assert int(work.tile_sizes.max()) <= work.block_m


def test_index_topk_rows_references_use_local_frame_with_row_starts() -> None:
    """References match selfsampling_topk_run_prefill by returning local indices in [0, len - start)."""
    logits_f32 = torch.zeros((2, 16), dtype=torch.float32)
    # Row 0: window [4, 14) has 10 elements > topk=8; highest scores at cols 13, 12, ..., 6 -> local 9..2.
    logits_f32[0, 4:14] = torch.arange(10, dtype=torch.float32)
    # Row 1: window [5, 8) has 3 elements <= topk=8 -> local identity [0, 1, 2] padded with -1.
    logits_f32[1, 5:8] = torch.tensor([1.0, 2.0, 3.0])
    starts = torch.tensor([4, 5], dtype=torch.int32)
    lengths = torch.tensor([14, 8], dtype=torch.int32)
    out = torch.full((2, 8), -2, dtype=torch.int32)

    ref_fp16 = index_topk_rows_fp16.reference(
        logits_f32.to(torch.float16), lengths, out, row_starts=starts, sorting="ascending"
    )
    assert ref_fp16[0].tolist() == [2, 3, 4, 5, 6, 7, 8, 9]
    assert ref_fp16[1].tolist() == [0, 1, 2, -1, -1, -1, -1, -1]

    ref_unsorted = index_topk_rows_unsorted.reference(logits_f32, lengths, out, row_starts=starts)
    assert set(ref_unsorted[0].tolist()) == {2, 3, 4, 5, 6, 7, 8, 9}
    assert ref_unsorted[1].tolist() == [0, 1, 2, -1, -1, -1, -1, -1]


def test_gdp_prefill_reused_metadata_updates_length_distribution_and_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reusing one AttentionMetadata across steps with equal (contexts, ctx_tokens) refreshes boundaries."""
    seen_conv: list[int] = []
    seen_chunked: list[tuple[list[int], int, list[int]]] = []

    def _fake_conv(raw, w, st, off, slots, resumed, out, longest, conv_ring=None):
        seen_conv.append(longest)
        out.zero_()
        return True

    def _fake_chunked(
        qc,
        kc,
        vc,
        log_decay,
        beta,
        pool,
        pool_slots,
        resumed,
        offsets,
        use_initial_states,
        *,
        cu_seqlens_cpu,
        longest,
        skip_zero,
        slots_cpu,
        g_lin=None,
    ):
        seen_chunked.append((cu_seqlens_cpu.tolist(), longest, list(slots_cpu)))
        return torch.zeros((qc.shape[0], qc.shape[1], vc.shape[-1]), dtype=qc.dtype)

    monkeypatch.setattr(shortcut_gdp, "fast_causal_conv1d_fwd", _fake_conv)
    monkeypatch.setattr(shortcut_gdp, "supports_chunked_prefill", lambda *a: True)
    monkeypatch.setattr(shortcut_gdp, "gdp_chunked_prefill", _fake_chunked)
    monkeypatch.setattr(shortcut_gdp, "supports_gated_rmsnorm", lambda *a: False)

    core = SimpleNamespace(
        batch_invariant=False,
        gdp_v=4,
        gdp_conv=12,
        m=1,
        gdp_heads=2,
        gdp_dv=2,
        gdp_dk=2,
        gdp_g_clamp_value=20.0,
        gdp_eps=1e-6,
    )
    layer = {
        "gdp_conv": torch.zeros((12, 4)),
        "gdp_a_log": torch.zeros(2),
        "gdp_dt_bias": torch.zeros(2),
        "gdp_norm": torch.ones(4),
    }
    cache = SimpleNamespace(
        conv=torch.zeros((4, 12, 3)),
        temporal=torch.zeros((4, 2, 2, 2), dtype=torch.float32),
    )
    meta = SimpleNamespace(
        state_indices=torch.tensor([0, 1], dtype=torch.int32),
        has_initial_states=torch.tensor([False, False]),
        query_start_loc=torch.tensor([0, 64, 128], dtype=torch.int32),
        query_start_loc_long=torch.tensor([0, 64, 128], dtype=torch.int64),
        use_initial_states=False,
    )
    md = SimpleNamespace(
        num_contexts=2,
        num_ctx_tokens=128,
        seq_lens=torch.tensor([64, 64], dtype=torch.int32),
        mamba_metadata=meta,
        kv_cache_manager=SimpleNamespace(intermediate_state_indices=None),
    )
    proj = torch.zeros((128, 4 + 12 + 2 + 2), dtype=torch.float32)

    step1 = prepare_gdp_step(md, n_rows=128)
    _recurrent_rows(core, layer, proj, md, cache, 2, step=step1)
    _recurrent_rows(core, layer, proj, md, cache, 2, step=None)

    # Mutate the same metadata object to keep (contexts=2, ctx_tokens=128) but change lengths & slots.
    md.seq_lens = torch.tensor([32, 96], dtype=torch.int32)
    meta.state_indices = torch.tensor([2, -1], dtype=torch.int32)
    meta.query_start_loc = torch.tensor([0, 32, 128], dtype=torch.int32)
    meta.query_start_loc_long = torch.tensor([0, 32, 128], dtype=torch.int64)

    step2 = prepare_gdp_step(md, n_rows=128)
    _recurrent_rows(core, layer, proj, md, cache, 2, step=step2)
    _recurrent_rows(core, layer, proj, md, cache, 2, step=None)

    assert seen_conv == [64, 64, 96, 96]
    assert seen_chunked == [
        ([0, 64, 128], 64, [0, 1]),
        ([0, 64, 128], 64, [0, 1]),
        ([0, 32, 128], 96, [2, -1]),
        ([0, 32, 128], 96, [2, -1]),
    ]


def test_nvfp4_projection_deterministic_and_relu2_table_capture_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []
    out_tensor = torch.zeros((4, 16), dtype=torch.bfloat16)
    monkeypatch.setattr(
        nvfp4_ops,
        "fp4_quantize",
        lambda x, s, bs: (
            torch.zeros((x.shape[0], 8), dtype=torch.uint8),
            torch.zeros((16,), dtype=torch.uint8),
        ),
    )
    monkeypatch.setattr(
        nvfp4_ops, "nvfp4_fi_gemm", lambda *a, **kw: (seen.append("fi"), out_tensor)[1]
    )
    monkeypatch.setattr(
        nvfp4_ops, "nvfp4_gemm", lambda *a, **kw: (seen.append("det"), out_tensor)[1]
    )

    x = torch.zeros((4, 16), dtype=torch.bfloat16)
    proj_fast = Nvfp4Projection(
        torch.empty((16, 8), dtype=torch.uint8),
        torch.empty((16,), dtype=torch.uint8),
        torch.ones(1),
        torch.ones(1),
        16,
        deterministic=False,
    )
    proj_det = Nvfp4Projection(
        proj_fast.weight,
        proj_fast.block_scales,
        proj_fast.inverse_input_scale,
        proj_fast.alpha,
        16,
        deterministic=True,
    )
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    proj_fast.apply(x)
    monkeypatch.setenv("FORCE_DETERMINISTIC", "0")
    proj_det.apply(x)
    assert seen == ["fi", "det"]

    # Uncached table lookup during CUDA graph capture returns None instead of synchronizing.
    fake_cuda_dev = torch.device("cuda", 0)
    clamp = 123.456
    nvfp4_ops._NVFP4_ACT_TABLES.pop((clamp, fake_cuda_dev), None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert nvfp4_ops._cached_nvfp4_relu2_table(clamp, fake_cuda_dev) is None


def test_index_state_union_splits_capped_and_warmup_buffers_sized_for_long_tiles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cap union attention splits at MAX_SPLITS and size warmup buffers for n > 32."""
    monkeypatch.setattr(shortcut_indexer.archs, "is_sm100_or_sm103", lambda *a, **kw: True)
    state = IndexState(
        topk=8192,
        layers=[0],
        num_sms=148,
        index_dim=64,
        nvfp4_kv=True,
        heads_per_kv=16,
        kv_heads=1,
        head_dim=128,
    )
    row0 = torch.tensor([0], dtype=torch.int32)
    rows = torch.tensor([16], dtype=torch.int32)
    req = torch.tensor([0], dtype=torch.int32)
    tiles = state._union_tiles(row0, rows, req, max_rows=16)
    assert tiles.splits <= shortcut_indexer.MAX_SPLITS

    union_shapes: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = []

    def _fake_union(indices, lengths, t0, tr, bits, scratch, union, count, **kw):
        del indices, lengths, t0, tr, count, kw
        union_shapes.append((tuple(bits.shape), tuple(scratch.shape), tuple(union.shape)))

    monkeypatch.setattr(shortcut_indexer, "index_union", _fake_union)
    monkeypatch.setattr(shortcut_indexer, "union_sparse_attention_nvfp4", lambda *a, **kw: None)
    monkeypatch.setattr(shortcut_indexer, "decode_kv_nvfp4", lambda *a, **kw: torch.zeros(1))

    q = torch.zeros((48, 16, 128), dtype=torch.bfloat16)
    planes = (torch.zeros(1),) * 6
    shortcut_indexer._warm_union_kernels(q, planes, page_size=64, topk=16, height=40)
    assert union_shapes
    for bits_shape, scratch_shape, union_shape in union_shapes:
        assert bits_shape == (40, 2)
        assert scratch_shape == (1, 4)
        assert union_shape == (1, 64)


def test_index_state_decode_plan_bounds_passes_and_derives_split_maps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bound decode passes by score_rows and derive TP split maps without retaining per-batch tables."""
    monkeypatch.setattr(shortcut_indexer.archs, "is_sm100_or_sm103", lambda *a, **kw: True)
    monkeypatch.setitem(
        sys.modules,
        "tensorrt_llm._torch.kernels.blackwell.top_k.gvr_topk_decode_self_sampling_host",
        SimpleNamespace(warmup_prefill=lambda *a, **kw: None),
    )

    class _KvMgr(SimpleNamespace):
        __hash__ = object.__hash__

    # Exercise unit-row fallback across bounded passes when w > score_rows.
    monkeypatch.setattr(shortcut_indexer, "_DECODE_SCORE_BYTES", 4 * 8 * 32)
    state = IndexState(
        topk=8,
        layers=[0],
        num_sms=1,
        index_dim=64,
        nvfp4_kv=True,
        heads_per_kv=16,
        kv_heads=1,
        head_dim=128,
    )
    kv_mgr = _KvMgr(mixed_precision_max_seq_len=32, nvfp4_index_key=False)
    md = SimpleNamespace(
        max_total_draft_tokens=16,
        max_num_sequences=2,
        max_seq_len=32,
        num_seqs=2,
        kv_lens_cuda_runtime=torch.tensor([24, 30], dtype=torch.int32),
        kv_cache_block_offsets=torch.zeros((1, 2, 2, 1), dtype=torch.int32),
        kv_cache_manager=kv_mgr,
    )
    state.bind(md, torch.device("cpu"))
    assert state._buffers is not None and state._buffers.logits.shape[0] == 8
    dummy_planes = (
        torch.empty((1, 1, 1, 2), dtype=torch.uint8),
        torch.empty((1, 1, 1, 2), dtype=torch.uint8),
        torch.empty((1,), dtype=torch.uint8),
        torch.empty((1,), dtype=torch.uint8),
        torch.empty((1,), dtype=torch.float32),
        torch.zeros((2, 1), dtype=torch.int32),
    )
    state._layouts[kv_mgr] = SimpleNamespace(
        pool=0, slot_scale=1, nvfp4_planes={0: dummy_planes[:4]}, bf16_planes=None
    )
    plan = state.decode_plan(md, n_rows=34)
    assert [(p.start, p.end) for p in plan.passes] == [
        (0, 8),
        (8, 16),
        (16, 24),
        (24, 32),
        (32, 34),
    ]
    assert all(p.attn is shortcut_indexer._PER_ROW_TILES for p in plan.passes)
    assert all(p.tile_sizes.tolist() == [1] * (p.end - p.start) for p in plan.passes)

    # Exercise both bounded-pass consumers (select and _attend_union) with row-distinct outputs.
    def _stub_score_pass(
        layer, iq, reqs, lengths, tile_starts, tile_sizes, logits, splits, block_m, is_decode=False
    ):
        del layer, reqs, lengths, tile_starts, tile_sizes, splits, block_m, is_decode
        row_ids = iq[:, 0, 0].to(torch.int32)
        logits.zero_()
        for local_idx, rid in enumerate(row_ids.tolist()):
            logits[local_idx, rid % logits.shape[1]] = 100.0 + float(rid)

    def _stub_topk(logits, lengths, indices, row_starts=None):
        del lengths, row_starts
        top = logits.topk(8, dim=-1).indices.to(torch.int32)
        indices[: logits.shape[0]].copy_(top)

    monkeypatch.setattr(plan, "_score_pass", _stub_score_pass)
    monkeypatch.setattr(shortcut_indexer, "_run_sorted_topk", _stub_topk)
    monkeypatch.setattr(shortcut_indexer, "_run_unsorted_topk", _stub_topk)
    index_q = torch.arange(34, dtype=torch.float32).view(34, 1, 1).expand(34, 1, 64).contiguous()
    selected_all = plan.select(0, index_q)
    assert selected_all.shape == (34, 8)
    assert selected_all[:, 0].tolist() == [rid % 32 for rid in range(34)]

    monkeypatch.setattr(
        plan,
        "nvfp4_sparse_gqa",
        lambda q_slice, *args, **kwargs: torch.cat(
            [q_slice[..., :2], args[6][:, :2].unsqueeze(1).to(q_slice.dtype)], dim=-1
        ),
    )
    q_union = torch.arange(34, dtype=torch.bfloat16).view(34, 1, 1).expand(34, 1, 4).contiguous()
    union_out, fp8_out = plan._attend_union(0, q_union, index_q, dummy_planes, 16, 4)
    assert fp8_out is None
    assert union_out.shape == (34, 4)
    assert union_out[:, 0].tolist() == [float(rid) for rid in range(34)]
    assert union_out[:, 2].tolist() == [float(rid % 32) for rid in range(34)]

    # Verify derived TP2 split maps at widths 1 and 4 with two requests per rank.
    monkeypatch.setattr(shortcut_indexer, "_DECODE_SCORE_BYTES", 1400 * (1 << 20))
    monkeypatch.setattr(shortcut_indexer, "_INDEX_SPLIT_MIN_SEQ", 32)
    monkeypatch.setattr(shortcut_indexer, "selection_lamport_allgather", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **kw: None)

    for rank, expected_w1, expected_w4 in (
        (0, [0, 2], [0, 1, 2, 3, 8, 9, 10, 11]),
        (1, [1, 3], [4, 5, 6, 7, 12, 13, 14, 15]),
    ):
        mapping = SimpleNamespace(tp_size=2, tp_rank=rank, enable_attention_dp=False)
        monkeypatch.setattr(
            shortcut_indexer,
            "build_selection_lamport",
            lambda _m, _n, r=rank: SimpleNamespace(world=2, rank=r),
        )
        split_state = IndexState(
            topk=8,
            layers=[0],
            num_sms=1,
            index_dim=64,
            nvfp4_kv=True,
            heads_per_kv=16,
            kv_heads=1,
            head_dim=128,
            mapping=mapping,
        )
        assert not hasattr(split_state, "_split_maps")
        kv_mgr_tp = _KvMgr(mixed_precision_max_seq_len=64, nvfp4_index_key=False)
        # Do not warm or allocate Lamport state when fewer than tp_size sequences fit.
        md_small = SimpleNamespace(
            max_total_draft_tokens=3,
            max_num_sequences=1,
            max_seq_len=64,
            kv_cache_manager=kv_mgr_tp,
        )
        split_state.bind(md_small, torch.device("cpu"))
        assert split_state._lam is None

        md_tp = SimpleNamespace(
            max_total_draft_tokens=3,
            max_num_sequences=4,
            max_seq_len=64,
            num_seqs=4,
            kv_lens_cuda_runtime=torch.tensor([40, 44, 48, 52], dtype=torch.int32),
            kv_cache_block_offsets=torch.zeros((1, 4, 2, 1), dtype=torch.int32),
            kv_cache_manager=kv_mgr_tp,
        )
        split_state.bind(md_tp, torch.device("cpu"))
        assert split_state._lam is not None
        split_state._layouts[kv_mgr_tp] = SimpleNamespace(pool=0)

        plan_w1 = split_state.decode_plan(md_tp, n_rows=4)
        assert plan_w1.decode_split is not None
        assert plan_w1.decode_split.own_rows.tolist() == expected_w1
        assert plan_w1.decode_split.dst_rows.tolist() == [0, 2, 1, 3]

        plan_w4 = split_state.decode_plan(md_tp, n_rows=16)
        assert plan_w4.decode_split is not None
        assert plan_w4.decode_split.own_rows.tolist() == expected_w4
        assert plan_w4.decode_split.dst_rows.tolist() == [
            0,
            1,
            2,
            3,
            8,
            9,
            10,
            11,
            4,
            5,
            6,
            7,
            12,
            13,
            14,
            15,
        ]


def test_index_state_pdl_forwarding_and_dense_kv_crossover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Propagate resolved enable_pdl to context and per-row attention and skip wasteful dense KV."""
    warmed_pdl: list[bool] = []
    monkeypatch.setattr(shortcut_indexer.archs, "is_sm100_or_sm103", lambda *a, **kw: True)
    monkeypatch.setattr(shortcut_indexer, "_WARMED", {})
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        shortcut_indexer._context_kernel,
        "warm",
        lambda *a, use_pdl=True, **kw: warmed_pdl.append(use_pdl),
    )

    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "0")
    state_off = IndexState(
        topk=2048,
        layers=[0],
        num_sms=1,
        index_dim=64,
        nvfp4_kv=True,
        heads_per_kv=16,
        kv_heads=1,
        head_dim=128,
    )
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
    state_on = IndexState(
        topk=2048,
        layers=[0],
        num_sms=1,
        index_dim=64,
        nvfp4_kv=True,
        heads_per_kv=16,
        kv_heads=1,
        head_dim=128,
    )
    assert state_off._context_kernel_ready(torch.device("cpu")) is True
    assert state_on._context_kernel_ready(torch.device("cpu")) is True
    assert warmed_pdl == [False, True]

    # Single context row over 131072 cached tokens skips dense_kv unpack and keeps per-row marker.
    class _KvMgr(SimpleNamespace):
        __hash__ = object.__hash__

    kv_mgr = _KvMgr(mixed_precision_max_seq_len=131072, nvfp4_index_key=False)
    state_off._layouts[kv_mgr] = SimpleNamespace(
        pool=0, nvfp4_index=False, nvfp4_planes={0: ()}, bf16_planes=None, slot_scale=1
    )
    md_one_ctx = SimpleNamespace(
        num_contexts=1,
        num_ctx_tokens=1,
        num_seqs=1,
        seq_lens=torch.tensor([1], dtype=torch.int32),
        seq_lens_cuda=torch.tensor([1], dtype=torch.int32),
        kv_lens_cuda_runtime=torch.tensor([131072], dtype=torch.int32),
        kv_lens_runtime=torch.tensor([131072], dtype=torch.int32),
        kv_cache_block_offsets=torch.zeros((1, 1, 2, 1), dtype=torch.int32),
        kv_cache_manager=kv_mgr,
    )
    plan_one_ctx = state_off.prefill_plan(md_one_ctx, n_rows=1)
    assert plan_one_ctx.dense_kv is None
    assert len(plan_one_ctx.passes) == 1
    assert plan_one_ctx.passes[0].attn is shortcut_indexer._PER_ROW_TILES

    # Mixed batch (1 ctx @ 131073 + 32 verify x 8 rows @ 8192) keeps dense_kv (393217 <= 526336).
    seq_mixed = [1] + [8] * 32
    kv_mixed = [131073] + [8192] * 32
    md_mixed = SimpleNamespace(
        num_contexts=1,
        num_ctx_tokens=1,
        num_seqs=33,
        seq_lens=torch.tensor(seq_mixed, dtype=torch.int32),
        seq_lens_cuda=torch.tensor(seq_mixed, dtype=torch.int32),
        kv_lens_cuda_runtime=torch.tensor(kv_mixed, dtype=torch.int32),
        kv_lens_runtime=torch.tensor(kv_mixed, dtype=torch.int32),
        kv_cache_block_offsets=torch.zeros((1, 33, 2, 1), dtype=torch.int32),
        kv_cache_manager=kv_mgr,
    )
    plan_mixed = state_off.prefill_plan(md_mixed, n_rows=sum(seq_mixed))
    assert plan_mixed.dense_kv is not None
    assert plan_mixed.dense_kv.total == sum(kv_mixed)

    # Per-row NVFP4 attention call receives plan.enable_pdl (False) and skips unused out buffer.
    seen_pdl: list[bool] = []
    empty_shapes: list[tuple[int, ...]] = []
    orig_empty = torch.empty

    def _track_empty(*size, **kw):
        shape = size[0] if len(size) == 1 and isinstance(size[0], (tuple, list)) else size
        empty_shapes.append(tuple(shape))
        return orig_empty(*size, **kw)

    plan_one_ctx.nvfp4_sparse_gqa = lambda *a, enable_pdl=True, **kw: (
        seen_pdl.append(enable_pdl),
        torch.zeros((1, 16, 128), dtype=torch.bfloat16),
    )[1]
    monkeypatch.setattr(plan_one_ctx, "_score_pass", lambda *a, **kw: None)
    monkeypatch.setattr(shortcut_indexer, "_run_unsorted_topk", lambda *a, **kw: None)
    monkeypatch.setattr(torch, "empty", _track_empty)
    plan_one_ctx._attend_union(
        0,
        torch.zeros((1, 16, 128), dtype=torch.bfloat16),
        torch.zeros((1, 64), dtype=torch.bfloat16),
        (torch.zeros(1),) * 6,
        page_size=64,
        head_dim=128,
    )
    assert seen_pdl == [False]
    assert (1, 16, 128) not in empty_shapes


def test_dep_sharded_lm_head_exposes_full_vocab_size_padded() -> None:
    inner = SimpleNamespace(
        weight=torch.empty((32, 16), dtype=torch.float8_e4m3fn),
        dtype=torch.bfloat16,
        vocab_size_padded=32,
    )
    head = DepShardedLmHead(
        inner, dp_size=4, tp_group=[0, 1, 2, 3], process_group=None, vocab_size=128
    )
    assert head.vocab_size_padded == 128
    assert head.out_features == 128
    assert head.num_embeddings == 128


def test_bf16_add_rms_norm_and_pp_handoff_group_routed_plus_shared_first() -> None:
    # In BF16, (-256 + 256) + 1 == 1.0 whereas -256 + (256 + 1) == 0.0 (ULP at 256 is 2).
    x = torch.tensor([[-256.0]], dtype=torch.bfloat16)
    routed = torch.tensor([[256.0]], dtype=torch.bfloat16)
    shared = torch.tensor([[1.0]], dtype=torch.bfloat16)
    weight = torch.ones((1,), dtype=torch.bfloat16)
    summed, _ = shortcut_decoder.add_rms_norm(
        x, (routed, shared), weight, 1e-6, keep_sum=True, fused=False
    )
    assert summed is not None
    assert float(summed.item()) == 0.0

    # Non-last PP stage handoff must also cast (routed + shared) in BF16 before FP32 accumulation.
    core = ShortcutDecoder.__new__(ShortcutDecoder)
    torch.nn.Module.__init__(core)
    core.streams = 1
    core.is_first_pp = True
    core.is_last_pp = False
    core.dtype = torch.bfloat16
    core.num_layers = 1
    core.local_layer_ids = [0]
    core.kinds = [shortcut_decoder._ATTN_MOE]
    core._layers = [
        {
            "layer_idx": 0,
            "kind": shortcut_decoder._ATTN_MOE,
            "shortcut_read": torch.ones((1,), dtype=torch.float32),
            "shortcut_norm": weight,
            "mix_read": torch.ones((1,), dtype=torch.float32),
            "norm_in": weight,
            "mix_write": torch.ones((1,), dtype=torch.float32),
            "mix_retain": torch.ones((1,), dtype=torch.float32),
            "moe_read": torch.ones((1,), dtype=torch.float32),
            "pre_moe_norm": weight,
            "moe_write": torch.ones((1,), dtype=torch.float32),
            "moe_retain": torch.ones((1,), dtype=torch.float32),
        }
    ]
    core.w = {"embed": torch.tensor([[-256.0], [0.0]], dtype=torch.bfloat16)}
    core.eps = 1e-6
    core.index = None
    core.has_gdp = False
    core._kv_layer = {0: 0}
    core._moe_stream = None
    core._fork_evs = []
    core._join_evs = []
    core._ar1_evs = []
    core._ar2_evs = []
    core._identity_reduce = lambda t: t
    core._bind_cache_layout = lambda md: None
    core._norm_reads_q = lambda streams, pending, reads, read_streams, plans=None, keep=True: (
        streams,
        tuple(torch.zeros((1, 1), dtype=torch.bfloat16) for _ in reads),
        tuple(None for _ in reads),
    )
    core.attention = lambda *a, **kw: torch.zeros((1, 1), dtype=torch.bfloat16)
    core.moe = lambda *a, **kw: (routed, shared)
    sent: list[torch.Tensor] = []
    orig_send = shortcut_decoder.pp_send_tensors
    shortcut_decoder.pp_send_tensors = lambda tensors: sent.extend(tensors)
    try:
        md = SimpleNamespace(num_contexts=0, num_ctx_tokens=0)
        target = shortcut_decoder._DecoderTarget(core)
        target.decode = True
        prepared = shortcut_decoder._PreparedStep(
            md,
            None,
            None,
            None,
            lambda s, f, w: s[:, 0].to(torch.bfloat16),
            lambda t: t,
            False,
            None,
        )
        target.forward(torch.zeros((1,), dtype=torch.int64), None, prepared, None)
    finally:
        shortcut_decoder.pp_send_tensors = orig_send
    assert len(sent) == 1
    assert float(sent[0].item()) == 0.0


def test_agree_dep_nvfp4_ag_disables_on_cross_rank_scale_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.distributed.communicator import Distributed

    dec = ShortcutDecoder.__new__(ShortcutDecoder)
    dec.attn_dp = True
    dec.dp_size = 2
    dec._mapping = object()

    s2 = torch.tensor([2.0], dtype=torch.float32)
    s4 = torch.tensor([4.0], dtype=torch.float32)
    bits_s2 = int(s2.view(torch.int32).item())
    bits_s4 = int(s4.view(torch.int32).item())

    # All peers uniform with equal scale -> keep use_nvfp4_ag=True.
    views_ok = [{"use_nvfp4_ag": True, "up_inv_scale_1": s2}]
    monkeypatch.setattr(
        Distributed,
        "get",
        classmethod(
            lambda cls, mapping: SimpleNamespace(
                tp_allgather=lambda meta: [meta, [(True, bits_s2)]]
            )
        ),
    )
    dec._agree_dep_nvfp4_ag(views_ok)
    assert views_ok[0]["use_nvfp4_ag"] is True
    assert views_ok[0]["up_inv_scale_1"] is s2

    # Peer has different uniform scale -> disable use_nvfp4_ag.
    views_diff = [{"use_nvfp4_ag": True, "up_inv_scale_1": s2}]
    monkeypatch.setattr(
        Distributed,
        "get",
        classmethod(
            lambda cls, mapping: SimpleNamespace(
                tp_allgather=lambda meta: [meta, [(True, bits_s4)]]
            )
        ),
    )
    dec._agree_dep_nvfp4_ag(views_diff)
    assert views_diff[0]["use_nvfp4_ag"] is False
    assert views_diff[0]["up_inv_scale_1"] is None

    # Peer is non-uniform -> disable use_nvfp4_ag.
    views_mixed = [{"use_nvfp4_ag": True, "up_inv_scale_1": s2}]
    monkeypatch.setattr(
        Distributed,
        "get",
        classmethod(
            lambda cls, mapping: SimpleNamespace(tp_allgather=lambda meta: [meta, [(False, 0)]])
        ),
    )
    dec._agree_dep_nvfp4_ag(views_mixed)
    assert views_mixed[0]["use_nvfp4_ag"] is False
    assert views_mixed[0]["up_inv_scale_1"] is None


def test_bind_cache_layout_respects_allreduce_strategy_and_bounds_dep_lamport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.modeling_v2.catalog.comm import mnnvl_allreduce
    from tensorrt_llm.functional import AllReduceStrategy

    mnnvl_calls: list[dict] = []
    allgather_calls: list[bool] = []
    uniform_rows_seen: list[int] = []
    ragged_seen: list[tuple[int, int]] = []
    head_rows_seen: list[int] = []

    monkeypatch.setattr(shortcut_decoder.archs, "is_sm100_or_sm103", lambda dev=None: True)
    monkeypatch.setattr(
        mnnvl_allreduce,
        "mnnvl_workspace_args",
        lambda mapping, **kw: (
            mnnvl_calls.append(kw),
            {
                "comm_buffer": torch.zeros((4, 16), dtype=torch.bfloat16),
                "buffer_flags": torch.zeros((4,), dtype=torch.int32),
                "world": 2,
            },
        )[1],
    )
    monkeypatch.setattr(
        Distributed,
        "get",
        classmethod(
            lambda cls, mapping: SimpleNamespace(
                tp_allgather=lambda ok: (allgather_calls.append(ok), [ok, ok])[1]
            )
        ),
    )
    monkeypatch.setattr(
        shortcut_decoder,
        "build_dep_lamport",
        lambda mapping, latent, topk, *, max_rows, device: (
            uniform_rows_seen.append(max_rows),
            object(),
        )[1],
    )
    monkeypatch.setattr(
        shortcut_decoder,
        "build_dep_lamport_ragged",
        lambda mapping, latent, topk, *, max_rank_rows, max_total_rows, device: (
            ragged_seen.append((max_rank_rows, max_total_rows)),
            object(),
        )[1],
    )
    monkeypatch.setattr(
        shortcut_decoder,
        "build_dep_lmhead_lamport",
        lambda mapping, dim, shard, elem_b, *, max_rows, device: (
            head_rows_seen.append(max_rows),
            object(),
        )[1],
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def _run_bind(
        *, dp_size: int, max_tokens: int, max_batch: int, max_draft: int, strategy: int
    ) -> ShortcutDecoder:
        head_stub = SimpleNamespace(
            weight=torch.empty((8, 16), dtype=torch.float8_e4m3fn),
            dtype=torch.bfloat16,
        )
        dep_head = DepShardedLmHead(
            head_stub,
            dp_size=dp_size,
            tp_group=list(range(dp_size)),
            process_group=None,
            vocab_size=8 * dp_size,
            mapping=object(),
            hidden_size=16,
        )
        # Allow init_lamport to reach build_dep_lmhead_lamport on CPU stub device.
        monkeypatch.setattr(
            dep_head,
            "init_lamport",
            lambda dev, hidden=None, *, max_rows=None: shortcut_decoder.build_dep_lmhead_lamport(
                object(),
                16,
                8,
                2,
                max_rows=(
                    dep_head._max_rows
                    if max_rows is None
                    else min(dep_head._max_rows, int(max_rows))
                ),
                device=dev,
            ),
        )
        dec = ShortcutDecoder.__new__(ShortcutDecoder)
        torch.nn.Module.__init__(dec)
        dec.local_layer_ids = ()
        dec.kinds = ()
        dec.w = {"embed": torch.zeros((2, 16))}
        dec.index = None
        dec.attn_dp = True
        dec.dp_size = dp_size
        dec.tp_size = dp_size
        dec.latent = 16
        dec.topk = 8
        dec.hidden = 16
        dec.batch_invariant = False
        dec.deterministic_allreduce = False
        dec.allreduce_args = {"strategy": strategy}
        dec._mapping = object()
        dec._dep_lam = None
        dec._dep_lam_rag = None
        dec._on_bind_cache_layout = dep_head.init_lamport
        dec._moe_stream = None
        dec._mnnvl_ar = None
        dec._max_num_tokens = max_tokens
        dec._max_batch_size = max_batch
        dec._max_draft_len = max_draft
        md = SimpleNamespace(
            kv_cache_manager=SimpleNamespace(mamba_layer_cache=True, layer_offsets={}),
            host_kv_cache_pool_mapping=torch.zeros((0, 1), dtype=torch.int32),
            max_num_tokens=max_tokens,
            max_num_requests=max_batch,
        )
        dec._bind_cache_layout(md)
        return dec

    # Explicit NCCL strategy skips MNNVL workspace and tp_allgather; 512-row DEP4 bounds all rings.
    dec_nccl = _run_bind(
        dp_size=4,
        max_tokens=512,
        max_batch=128,
        max_draft=2,
        strategy=int(AllReduceStrategy.NCCL),
    )
    assert dec_nccl._mnnvl_ar is None
    assert mnnvl_calls == []
    assert allgather_calls == []
    assert uniform_rows_seen == [512]
    assert ragged_seen == [(512, 2048)]
    assert head_rows_seen == [512]

    # 8192-row DEP2 keeps uniform <= 640, head <= 768, ragged total <= 16384; AUTO enables MNNVL.
    dec_auto = _run_bind(
        dp_size=2,
        max_tokens=8192,
        max_batch=128,
        max_draft=2,
        strategy=int(AllReduceStrategy.AUTO),
    )
    assert dec_auto._mnnvl_ar is not None
    assert len(mnnvl_calls) == 1
    assert allgather_calls == [True]
    assert uniform_rows_seen[-1] == 640
    assert ragged_seen[-1] == (8192, 16384)
    assert head_rows_seen[-1] == 768

    # Verification row cap (max_batch * (1 + draft_len) = 768 > max_tokens = 256) sizes rings cleanly.
    _run_bind(
        dp_size=4,
        max_tokens=256,
        max_batch=256,
        max_draft=2,
        strategy=int(AllReduceStrategy.NCCL),
    )
    assert uniform_rows_seen[-1] == 640
    assert ragged_seen[-1] == (768, 3072)
    assert head_rows_seen[-1] == 768


def test_bcg_attn_break_suppresses_nvfp4_quantized_attention_output() -> None:
    seen_plan_o: list[object] = []

    class _FakePlan:
        def store(self, layer: int, ik: torch.Tensor) -> None:
            del layer, ik

        def attend_nvfp4(
            self,
            layer: int,
            qkv: torch.Tensor,
            iq: torch.Tensor | None,
            kv_scales: object,
            inv_kv_scales: object,
            *,
            plan_o: object = None,
            return_quantized: bool = False,
        ) -> tuple[torch.Tensor, object]:
            del layer, iq, kv_scales, inv_kv_scales, return_quantized
            seen_plan_o.append(plan_o)
            return torch.ones((qkv.shape[0], 4), dtype=qkv.dtype), ("q" if plan_o else None)

    sentinel_plan_o = object()
    p = {"kv_scales": None, "inv_kv_scales": None, "plan_o": sentinel_plan_o}
    qkv = torch.zeros((2, 12), dtype=torch.bfloat16)
    plan = _FakePlan()

    out_q, q_tok = ShortcutDecoder._attention_nvfp4(
        0, p, qkv, None, {}, None, plan, 0, return_quantized=True
    )
    assert seen_plan_o == [sentinel_plan_o]
    assert q_tok == "q"
    assert out_q.shape == (2, 4)

    out_bf16, q_none = ShortcutDecoder._attention_nvfp4(
        0, p, qkv, None, {}, None, plan, 0, return_quantized=False
    )
    assert seen_plan_o == [sentinel_plan_o, None]
    assert q_none is None
    assert out_bf16.shape == (2, 4)


def test_dep_draft_head_decouples_target_sampling_and_ignores_runner_context_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.multimodal import (
        ShortcutMultimodalModel,
    )
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.metadata import (
        samples_from_adp_head_shards,
        sync_group_all_greedy_sample,
    )
    from tensorrt_llm._torch.pyexecutor.model_engine import _samples_greedy_from_vocab_shards

    # 1. Multimodal wrapper propagates samples_greedy_from_vocab_shards while keeping
    #    samples_from_vocab_shards False (no wasted temperature_only CUDA graphs).
    llm_stub = SimpleNamespace(
        samples_from_vocab_shards=False, samples_greedy_from_vocab_shards=True
    )
    mm_stub = ShortcutMultimodalModel.__new__(ShortcutMultimodalModel)
    torch.nn.Module.__init__(mm_stub)
    mm_stub.llm = llm_stub
    assert mm_stub.samples_from_vocab_shards is False
    assert mm_stub.samples_greedy_from_vocab_shards is True
    assert _samples_greedy_from_vocab_shards(mm_stub) is True

    # 2. sync_group_all_greedy_sample runs for samples_greedy_from_vocab_shards=True
    #    without activating temperature-only graph state, and skips allgather when disabled.
    mapping_adp = SimpleNamespace(
        enable_attention_dp=True, tp_size=4, enable_lm_head_tp_in_adp=False
    )
    meta_active = SimpleNamespace(
        samples_from_vocab_shards=False,
        samples_greedy_from_vocab_shards=True,
        use_rejection_sampling=False,
        is_all_greedy_sample=True,
        local_all_temperature_only=False,
        group_all_greedy_sample=None,
        is_all_temperature_only=False,
        group_all_temperature_only=False,
        _group_all_greedy_override=None,
    )
    assert samples_from_adp_head_shards(meta_active, mapping_adp) is True
    import numpy as np

    # Single peer with logprobs=0 (mode=0) pulls group_all_greedy_sample to False on all ranks.
    dist_mixed = SimpleNamespace(
        tp_allgather_int64=lambda payload: np.array([[0], [3], [3], [3]], dtype=np.int64)
    )
    sync_group_all_greedy_sample(meta_active, mapping_adp, dist_mixed)
    assert meta_active.group_all_greedy_sample is False
    assert meta_active.is_all_greedy_sample is False
    assert meta_active.group_all_temperature_only is False
    assert meta_active.is_all_temperature_only is False

    meta_off = SimpleNamespace(
        samples_from_vocab_shards=False,
        samples_greedy_from_vocab_shards=False,
        use_rejection_sampling=False,
        is_all_greedy_sample=True,
        local_all_temperature_only=False,
        group_all_greedy_sample=None,
        _group_all_greedy_override=None,
    )
    assert samples_from_adp_head_shards(meta_off, mapping_adp) is False
    called_off: list[object] = []
    sync_group_all_greedy_sample(
        meta_off,
        mapping_adp,
        SimpleNamespace(tp_allgather_int64=lambda payload: called_off.append(payload)),
    )
    assert called_off == []

    # 3. Decode-only group-greedy step with return_context_logits=True (runner.py gather marker)
    #    uses DepDraftHead.sample; real score/logprob requests still materialize dense logits.
    sample_calls: list[int] = []
    lm_head_calls: list[int] = []

    class _FakeDepDraftHead:
        def __init__(self) -> None:
            self.allowed = False

        def set_group_greedy_allowed(self, allowed: bool) -> None:
            self.allowed = allowed

        def supports(self, rows: int) -> bool:
            return self.allowed and rows <= 64

        def sample(self, x: torch.Tensor) -> torch.Tensor:
            sample_calls.append(x.shape[0])
            return torch.tensor([1, 0], dtype=torch.int32)

    class _FakeSpecWorker:
        guided_decoder = None
        _dep_precomputed_tokens = None

        @staticmethod
        def _verifies_target_by_argmax() -> bool:
            return True

        def __call__(self, **kw):
            return {
                "logits": kw["logits"],
                "pre": self._dep_precomputed_tokens,
                "allowed": draft_head.allowed,
            }

    draft_head = _FakeDepDraftHead()
    worker = _FakeSpecWorker()
    model = ShortcutForCausalLM.__new__(ShortcutForCausalLM)
    torch.nn.Module.__init__(model)
    model.model = lambda *a, **kw: torch.ones((2, 4), dtype=torch.bfloat16)
    model.model.is_last_pp = True
    model.model.mtp_enabled = True
    model.model.decode_only_graph = False
    model.model.batch_invariant = False
    model.model.eplb = SimpleNamespace(forward_scope=contextlib.nullcontext)
    model.lm_head = lambda x, **kw: (
        lm_head_calls.append(x.shape[0]),
        torch.tensor([[5.0, 5.0], [1.0, 3.0]], dtype=torch.bfloat16),
    )[1]
    model.logits_processor = lambda hidden, lm_head, *a, **kw: lm_head(hidden)
    model.spec_worker = worker
    model.draft_model = None
    model._dep_draft_head = draft_head

    attn_md = SimpleNamespace(num_contexts=0, padded_num_tokens=None)
    spec_md = SimpleNamespace(
        gather_ids=torch.tensor([0, 1], dtype=torch.int64),
        is_all_greedy_sample=True,
        group_all_greedy_sample=True,
        use_rejection_sampling=False,
        return_generation_logits=False,
        enable_penalty=False,
        watermark_ready=False,
        runtime_draft_len=2,
        _logprob_state=None,
    )
    res_verify = ShortcutForCausalLM.forward(
        model,
        attn_metadata=attn_md,
        input_ids=torch.zeros((2,), dtype=torch.int64),
        position_ids=None,
        inputs_embeds=None,
        spec_metadata=spec_md,
        return_context_logits=True,
    )
    assert sample_calls == [2]
    assert lm_head_calls == []
    assert res_verify["logits"].numel() == 0
    assert res_verify["pre"].tolist() == [1, 0]

    # Real logprob request disables sharded verify argmax and materializes dense logits.
    spec_md._logprob_state = (None, (1.0,))
    worker._dep_precomputed_tokens = None
    ShortcutForCausalLM.forward(
        model,
        attn_metadata=attn_md,
        input_ids=torch.zeros((2,), dtype=torch.int64),
        position_ids=None,
        inputs_embeds=None,
        spec_metadata=spec_md,
        return_context_logits=True,
    )
    assert sample_calls == [2]
    assert lm_head_calls == [2]

    # Non-greedy group without rejection sampling keeps draft collectives enabled on advanced graph.
    spec_md._logprob_state = None
    spec_md.is_all_greedy_sample = False
    spec_md.group_all_greedy_sample = False
    res_adv = ShortcutForCausalLM.forward(
        model,
        attn_metadata=attn_md,
        input_ids=torch.zeros((2,), dtype=torch.int64),
        position_ids=None,
        inputs_embeds=None,
        spec_metadata=spec_md,
        return_context_logits=False,
    )
    assert res_adv["allowed"] is True
    assert draft_head.allowed is False
    assert lm_head_calls == [2, 2]

    # 4. Run the real ShortcutForCausalLM.__init__ for both fused FULL and non-fused
    #    NO_TOPK_NO_TOPP modes: only FULL installs DepDraftHead / wraps sampling, while both
    #    require ADP capture-key agreement for DepShardedLmHead.
    from tensorrt_llm._torch.pyexecutor.model_engine import _requires_adp_capture_key_agreement
    from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode
    from tensorrt_llm.mapping import Mapping

    assert ShortcutForCausalLM.requires_adp_capture_key_agreement.fget(model) is False
    mm_agree = object.__new__(ShortcutMultimodalModel)
    mm_agree.llm = SimpleNamespace(
        samples_from_vocab_shards=False,
        samples_greedy_from_vocab_shards=False,
        requires_adp_capture_key_agreement=True,
    )
    assert mm_agree.requires_adp_capture_key_agreement is True
    assert _requires_adp_capture_key_agreement(mm_agree) is True

    tied_logits = torch.tensor([[5.0, 5.0]], dtype=torch.bfloat16)
    drawn = torch.tensor([1], dtype=torch.int32)
    dep_mapping = Mapping(world_size=2, tp_size=2, rank=0, enable_attention_dp=True)

    class _FakeFp8Linear(torch.nn.Module):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.zeros((32, 32), dtype=torch.float8_e4m3fn), requires_grad=False
            )
            self.has_any_quant = True

    class _FakeDecoder(torch.nn.Module):
        def __init__(self, _mc: Any) -> None:
            super().__init__()
            self.is_last_pp = True
            self.attn_dp = True
            self.batch_invariant = False
            self.dp_size = 2
            self.tp_size = 2
            self.tp_group = [0, 1]
            self.process_group = None
            self._mapping = dep_mapping
            self.head_dim = 128
            self.mtp_enabled = True

        def _dep_lamport_row_cap(self, _max_rows: Any) -> int:
            return 16

    class _TestShortcutInit(ShortcutForCausalLM):
        decoder_cls = _FakeDecoder

    def _fake_base_init(self, decoder_model, config, hidden_size, vocab_size) -> None:
        torch.nn.Module.__init__(self)
        self.model = decoder_model
        self.model_config = config
        self.lm_head = _FakeFp8Linear()
        self.logits_processor = object()

    monkeypatch.setattr(shortcut_decoder.DecoderModelForCausalLM, "__init__", _fake_base_init)
    monkeypatch.setattr(shortcut_decoder.archs, "is_sm100_or_sm103", lambda *a, **kw: True)
    monkeypatch.setattr(shortcut_decoder.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(shortcut_decoder, "ShortcutLoraOwner", lambda **_kw: SimpleNamespace())
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import mtp as shortcut_mtp

    monkeypatch.setattr(shortcut_mtp, "DraftModel", lambda *_a, **_kw: SimpleNamespace())

    greedy_md = SimpleNamespace(
        is_all_greedy_sample=True,
        group_all_greedy_sample=True,
        runtime_draft_len=2,
        _logprob_state=None,
    )
    for adv_mode, expect_installed in (
        (AdvancedSamplingMode.FULL, True),
        (AdvancedSamplingMode.NO_TOPK_NO_TOPP, False),
    ):
        orig_draft_head = object()
        stock_calls: list[tuple[Any, ...]] = []

        def _stock_sample(logits, sm, nc, bs, _calls=stock_calls):
            _calls.append((logits, sm, nc, bs))
            assert logits is tied_logits
            return drawn

        fake_worker = SimpleNamespace(
            draft_head=orig_draft_head,
            is_mtp_eagle=False,
            set_draft_model=lambda _d: None,
            _sample_tokens_for_batch=_stock_sample,
        )
        from tensorrt_llm._torch import speculative as spec_pkg

        monkeypatch.setattr(spec_pkg, "get_spec_worker", lambda *_a, _w=fake_worker, **_kw: _w)
        monkeypatch.setattr(
            spec_pkg, "should_use_separate_draft_kv_cache", lambda *_a, **_kw: False
        )

        tiny_cfg = SimpleNamespace(
            hidden_size=32,
            vocab_size=64,
            torch_dtype=torch.bfloat16,
        )
        mc = SimpleNamespace(
            pretrained_config=tiny_cfg,
            mapping=dep_mapping,
            use_cuda_graph=True,
            lm_head_output_dtype=None,
            quant_config=None,
            quant_config_dict=None,
            spec_config=SimpleNamespace(advanced_sampling_mode=adv_mode),
        )
        built = _TestShortcutInit(mc)
        assert isinstance(built.lm_head, shortcut_decoder.DepShardedLmHead)
        assert built.requires_adp_capture_key_agreement is True
        assert built.samples_greedy_from_vocab_shards is expect_installed
        if expect_installed:
            assert isinstance(built.spec_worker.draft_head, DepDraftHead)
            assert built.spec_worker._sample_tokens_for_batch is not _stock_sample
            built.spec_worker._dep_precomputed_tokens = torch.tensor([1, 0], dtype=torch.int32)
            out_pre = built.spec_worker._sample_tokens_for_batch(
                torch.empty((0, 64), dtype=torch.bfloat16), greedy_md, 0, 2
            )
            assert out_pre.tolist() == [1, 0]
            assert built.spec_worker._dep_precomputed_tokens is None
            assert stock_calls == []
            out_stock = built.spec_worker._sample_tokens_for_batch(tied_logits, spec_md, 0, 1)
            assert out_stock.tolist() == [1]
            assert stock_calls == [(tied_logits, spec_md, 0, 1)]
        else:
            assert built.spec_worker.draft_head is orig_draft_head
            assert built.spec_worker._sample_tokens_for_batch is _stock_sample
            assert built.spec_worker._sample_tokens_for_batch(
                tied_logits, spec_md, 0, 1
            ).tolist() == [1]
            assert stock_calls == [(tied_logits, spec_md, 0, 1)]


def test_cuda_graph_runner_adp_key_tag_falls_back_on_bucket_or_missing_key() -> None:
    import numpy as np

    from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import (
        CUDAGraphRunner,
        KeyType,
        SampleType,
    )

    k_b8 = KeyType(batch_size=4, draft_len=2, is_all_greedy_sample=True, ragged_verify_bucket=8)
    k_b1024 = KeyType(
        batch_size=4, draft_len=2, is_all_greedy_sample=True, ragged_verify_bucket=1024
    )
    k_fast = KeyType(
        batch_size=4, draft_len=0, is_all_greedy_sample=True, sample_type=SampleType.FAST
    )
    k_full_twin = KeyType(
        batch_size=4, draft_len=0, is_all_greedy_sample=True, sample_type=SampleType.FULL
    )
    tag_b8 = CUDAGraphRunner._adp_collective_key_tag(k_b8)
    tag_b1024 = CUDAGraphRunner._adp_collective_key_tag(k_b1024)
    tag_fast = CUDAGraphRunner._adp_collective_key_tag(k_fast)
    assert tag_b8 != tag_b1024 and tag_b8 >= 0 and tag_b1024 >= 0 and tag_fast >= 0

    def _make_runner(
        peer_row: list[int],
        captured_keys: set[KeyType],
        *,
        agree_keys: bool = False,
        sample_type: SampleType = SampleType.FULL,
        graph_key: KeyType | None = k_b8,
    ) -> tuple[CUDAGraphRunner, list[list[int]]]:
        sent_payloads: list[list[int]] = []
        runner = CUDAGraphRunner.__new__(CUDAGraphRunner)
        runner.enabled = True
        runner._capture_allowed = False
        runner._agreement_carries_replay_key = False
        runner._adp_replay_key = None
        runner.graph_variants = ()
        runner.enable_encoder_decoder_mixed_cuda_graph = False
        runner.graph_metadata = {
            k: {"attn_metadata": object(), "spec_metadata": object()} for k in captured_keys
        }

        def _tp_allgather(payload: Any) -> np.ndarray:
            row = [int(v) for v in payload]
            sent_payloads.append(row)
            return np.array([row, peer_row], dtype=np.int64)

        runner.config = SimpleNamespace(
            enable_attention_dp=True,
            skip_adp_count_gather=False,
            agree_adp_capture_keys=agree_keys,
            sampling_variants=None,
            use_mrope=False,
            mapping=SimpleNamespace(tp_size=2),
            dist=SimpleNamespace(tp_allgather_int64=_tp_allgather),
        )
        runner._can_run_cuda_graph_batch = lambda batch: True
        runner._is_mixed_encoder_decoder_batch = lambda batch: False
        runner._get_seq_len_mode = lambda *a, **kw: False
        runner._resolve_sample_type = lambda batch, promoted: sample_type
        runner._graph_variants_for_batch = lambda *a, **kw: ()
        if graph_key is not None:
            runner.get_graph_key = lambda *a, **kw: graph_key
        runner.clear = lambda **kw: None
        return runner, sent_payloads

    batch = SimpleNamespace(
        batch_size=4,
        context_requests=[],
        generation_requests=[SimpleNamespace(py_draft_tokens=[0, 1])],
    )
    batch_fast = SimpleNamespace(
        batch_size=4,
        context_requests=[],
        generation_requests=[SimpleNamespace(py_draft_tokens=[]) for _ in range(4)],
    )
    spec_md = SimpleNamespace(samples_greedy_from_vocab_shards=True)

    # Disagreement in ragged_verify_bucket across ranks falls back to eager on all ranks.
    r_mismatch, mismatch_sent = _make_runner([1, 4, SampleType.FULL.value, tag_b1024], {k_b8})
    assert r_mismatch.maybe_get_cuda_graph(batch, True, None, spec_metadata=spec_md) == (
        None,
        None,
        None,
    )
    assert mismatch_sent == [[1, 4, SampleType.FULL.value, tag_b8]]

    # FAST capture voting through real CUDAGraphRunner.get_graph_key with spec_metadata=None:
    # registering only the FULL twin misses the FAST key and votes can_graph=False / tag=-1;
    # registering the FAST key votes positively and replays that FAST metadata.
    r_missing, missing_sent = _make_runner(
        [1, 4, SampleType.FAST.value, tag_fast],
        {k_full_twin},
        agree_keys=True,
        sample_type=SampleType.FAST,
        graph_key=None,
    )
    assert r_missing.maybe_get_cuda_graph(batch_fast, True, None, spec_metadata=None) == (
        None,
        None,
        None,
    )
    assert missing_sent == [[0, 4, SampleType.FAST.value, -1]]

    r_fast_ok, fast_sent = _make_runner(
        [1, 4, SampleType.FAST.value, tag_fast],
        {k_fast},
        agree_keys=True,
        sample_type=SampleType.FAST,
        graph_key=None,
    )
    attn_f, spec_f, key_f = r_fast_ok.maybe_get_cuda_graph(
        batch_fast, True, None, spec_metadata=None
    )
    assert fast_sent == [[1, 4, SampleType.FAST.value, tag_fast]]
    assert attn_f is r_fast_ok.graph_metadata[k_fast]["attn_metadata"]
    assert spec_f is r_fast_ok.graph_metadata[k_fast]["spec_metadata"]
    assert key_f == k_fast

    # Empty attention-DP rank skips get_graph_key, sends key_tag=-1, and falls back with its peer
    # even when sampling mode disables samples_greedy_from_vocab_shards.
    r_empty, empty_payloads = _make_runner(
        [1, 4, SampleType.FULL.value, tag_b8],
        {k_b8},
        agree_keys=True,
    )

    def _fail_on_empty_key(*_a, **_kw):
        raise ValueError("get_graph_key must not run on an empty generation batch")

    r_empty.get_graph_key = _fail_on_empty_key
    batch_empty = SimpleNamespace(batch_size=0, generation_requests=[])
    spec_non_fused = SimpleNamespace(samples_greedy_from_vocab_shards=False)
    assert r_empty.maybe_get_cuda_graph(batch_empty, True, None, spec_metadata=spec_non_fused) == (
        None,
        None,
        None,
    )
    assert empty_payloads == [[0, 0, SampleType.FULL.value, -1]]

    # All ranks agree on captured key -> replay proceeds and reuses local_key without rebuilding.
    key_calls = 0
    r_ok, ok_sent = _make_runner([1, 4, SampleType.FULL.value, tag_b8], {k_b8})

    def _counted_key(*_a, **_kw):
        nonlocal key_calls
        key_calls += 1
        return k_b8

    r_ok.get_graph_key = _counted_key
    attn_out, spec_out, key_out = r_ok.maybe_get_cuda_graph(
        batch, True, None, spec_metadata=spec_md
    )
    assert ok_sent == [[1, 4, SampleType.FULL.value, tag_b8]]
    assert attn_out is r_ok.graph_metadata[k_b8]["attn_metadata"]
    assert spec_out is r_ok.graph_metadata[k_b8]["spec_metadata"]
    assert key_out == k_b8
    assert key_calls == 1

    # DSparkCUDAGraphRunner._agree_graph_shape must also enforce key_tag equality and bypass
    # cached policy shape reuse when key_tag is active.
    from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import DSparkCUDAGraphRunner

    dspark_sent: list[list[int]] = []
    dspark_peer = [1, 4, 8, 2, SampleType.FULL.value, tag_b1024]

    def _dspark_allgather(payload: Any) -> np.ndarray:
        row = [int(v) for v in payload]
        dspark_sent.append(row)
        return np.array([row, dspark_peer], dtype=np.int64)

    dspark_batch = SimpleNamespace(
        batch_size=4,
        context_requests=[],
        generation_requests=[
            SimpleNamespace(py_draft_tokens=[0, 0], py_verify_len=2) for _ in range(4)
        ],
    )
    dspark = DSparkCUDAGraphRunner.__new__(DSparkCUDAGraphRunner)
    dspark.enabled = True
    dspark.enable_in_graph_sampling = False
    dspark.graph_variants = ()
    dspark.agreed_ragged_bucket = 8
    dspark._policy_iteration = 1
    dspark.adp_shape_agreement = SimpleNamespace(
        reuse_graph_shape=True,
        graph_batch_size=4,
        ragged_bucket=8,
        draft_len=2,
        matches=lambda *_a, **_kw: True,
    )
    dspark.config = SimpleNamespace(
        enable_attention_dp=True,
        mapping=SimpleNamespace(tp_size=2),
        dist=SimpleNamespace(tp_allgather_int64=_dspark_allgather),
    )
    dspark._resolve_sample_type = lambda *_a, **_kw: SampleType.FULL
    dspark._graph_variants_for_batch = lambda *_a, **_kw: ()
    assert dspark._agree_graph_shape(dspark_batch, True, frozenset(), key_tag=tag_b8) == (
        False,
        None,
        None,
    )
    assert dspark_sent == [[1, 4, 8, 2, SampleType.FULL.value, tag_b8]]
    dspark_peer = [1, 4, 8, 2, SampleType.FULL.value, tag_b8]
    assert dspark._agree_graph_shape(dspark_batch, True, frozenset(), key_tag=tag_b8) == (
        True,
        SampleType.FULL,
        (),
    )


def test_lamport_decode_split_row_map_and_batch_invariant_gdp_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify real IndexState.decode_plan 6-request TP2 scatter map and batch_invariant GDP step."""
    # Exercise real IndexState.decode_plan on 6 width=1 TP2 requests (non-involutive permutation
    # [0, 2, 4, 1, 3, 5], distinct from its inverse [0, 3, 1, 4, 2, 5]) across both TP ranks.
    monkeypatch.setattr(shortcut_indexer.archs, "is_sm100_or_sm103", lambda *a, **kw: True)
    monkeypatch.setitem(
        sys.modules,
        "tensorrt_llm._torch.kernels.blackwell.top_k.gvr_topk_decode_self_sampling_host",
        SimpleNamespace(warmup_prefill=lambda *a, **kw: None),
    )
    monkeypatch.setattr(shortcut_indexer, "_INDEX_SPLIT_MIN_SEQ", 64)
    monkeypatch.setattr(
        shortcut_indexer,
        "build_selection_lamport",
        lambda mapping, _n: SimpleNamespace(world=mapping.tp_size, rank=mapping.tp_rank),
    )
    monkeypatch.setattr(shortcut_indexer, "selection_lamport_allgather", lambda *_a, **_kw: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_a, **_kw: None)

    class _KvMgr(SimpleNamespace):
        __hash__ = object.__hash__

    kv_mgr = _KvMgr(
        mixed_precision_max_seq_len=64,
        nvfp4_index_key=False,
        tokens_per_block=32,
        is_mla=False,
        kv_factor=2,
        get_buffers=lambda *_a, **_kw: None,
    )
    for tp_rank, expected_own in ((0, [0, 2, 4]), (1, [1, 3, 5])):
        mapping = SimpleNamespace(
            tp_size=2,
            tp_rank=tp_rank,
            tp_group=[0, 1],
            enable_attention_dp=False,
        )
        state = shortcut_indexer.IndexState(
            topk=8,
            layers=[0],
            num_sms=16,
            index_dim=64,
            batch_invariant=False,
            nvfp4_kv=True,
            heads_per_kv=16,
            kv_heads=1,
            head_dim=128,
            mapping=mapping,
        )
        assert not hasattr(state, "_requests")
        md_tp6 = SimpleNamespace(
            max_total_draft_tokens=3,
            max_num_sequences=6,
            max_seq_len=64,
            num_seqs=6,
            kv_lens_cuda_runtime=torch.tensor([40, 44, 48, 52, 56, 60], dtype=torch.int32),
            kv_cache_block_offsets=torch.zeros((1, 6, 2, 1), dtype=torch.int32),
            kv_cache_manager=kv_mgr,
        )
        state.bind(md_tp6, torch.device("cpu"))
        assert state._lam is not None
        state._layouts[kv_mgr] = SimpleNamespace(pool=0)
        plan_6 = state.decode_plan(md_tp6, n_rows=6)
        assert plan_6.decode_split is not None
        assert plan_6.decode_split.dst_rows.tolist() == [0, 2, 4, 1, 3, 5]
        assert plan_6.decode_split.own_rows.tolist() == expected_own

    # P-10: batch_invariant=True skips host ctx_cu_cpu allocation while keeping longest and slots.
    md = SimpleNamespace(
        num_contexts=2,
        num_ctx_tokens=10,
        seq_lens=torch.tensor([4, 6], dtype=torch.int32),
        mamba_metadata=SimpleNamespace(
            state_indices=torch.tensor([0, 1], dtype=torch.int32),
            state_indices_cpu=[0, 1],
            has_initial_states=torch.tensor([False, True], dtype=torch.bool),
            query_start_loc=torch.tensor([0, 4, 10], dtype=torch.int32),
            query_start_loc_long=torch.tensor([0, 4, 10], dtype=torch.int64),
        ),
        kv_cache_manager=SimpleNamespace(intermediate_state_indices=None),
    )
    step_det = shortcut_gdp.prepare_gdp_step(md, 10, batch_invariant=True)
    assert step_det.ctx_cu_cpu is None
    assert step_det.ctx_longest == 6
    assert list(step_det.ctx_slots_cpu) == [0, 1]
    step_std = shortcut_gdp.prepare_gdp_step(md, 10, batch_invariant=False)
    assert step_std.ctx_cu_cpu is not None and step_std.ctx_cu_cpu.tolist() == [0, 4, 10]


def test_replicated_nvfp4_parts_use_shared_catalog_and_preserve_fan_in_index_key_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep replicated NVFP4 parts on shared catalog tuning in ordinary TP, not attention-DP."""
    from tensorrt_llm._torch.disaggregation.native.peer import PeerRegistrar
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.manifest import (
        WeightLayout,
        build_manifest,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_10x__default.weights import (
        projection_parts,
    )

    monkeypatch.delenv("TRTLLM_DISAGG_ROLE", raising=False)
    monkeypatch.setattr(nvfp4_modeling, "nvfp4_fi_gemm_device_supported", lambda _dev: True)

    def _build_decoder(
        *,
        tp_size: int,
        tp_rank: int,
        heads_kv_global: int,
        attn_dp: bool,
        algo: str = "NVFP4",
    ) -> tuple[Any, dict[str, Any]]:
        eff_tp = 1 if attn_dp else tp_size
        layout = WeightLayout(
            slices=dict(tp_rank=0 if attn_dp else tp_rank, moe_ep_rank=0, moe_tp_rank=0),
            tp_size=eff_tp,
            hidden=512,
            kinds=("shortcut_moe_attn",),
            heads_q=8 // eff_tp,
            heads_kv=max(1, heads_kv_global // eff_tp),
            heads_kv_global=heads_kv_global,
            head_dim=128,
            index_dim=128,
            index_topk=64,
            gdp_heads=4,
            gdp_v=256,
            gdp_conv_sections=(128, 128, 128),
            m=2,
            inter=512,
            shared_inter=512 // eff_tp,
            local_experts=2,
            expert_inter=256,
            num_experts=2,
            latent=256,
            mtp_enabled=True,
            expert_slot_ids={"l0_": (0, 1), "mtp_": (0, 1)},
            local_layer_ids=(0,),
            is_first_pp=True,
            is_last_pp=True,
        )
        manifest, shapes = build_manifest(layout), layout.matrix_shapes()
        rule_2d = SimpleNamespace(quant_algo=algo, group_size=16)
        rule_3d = SimpleNamespace(quant_algo="NVFP4", group_size=16)
        recipe = {
            e[0].rsplit(".", 1)[0]: (rule_2d if len(shapes[n]) == 2 else rule_3d)
            for n, es in manifest.items()
            if n in shapes and not n.endswith("_router")
            for e in es
        }
        projs = {
            n: projection_parts(n, s, manifest[n], recipe)
            for n, s in shapes.items()
            if not n.endswith("_router")
        }
        dec = nvfp4_modeling.Nvfp4Decoder.__new__(nvfp4_modeling.Nvfp4Decoder)
        torch.nn.Module.__init__(dec)
        dec.tp_size, dec.heads_kv_global = eff_tp, heads_kv_global
        dec.batch_invariant, dec.nvfp4_low_m, dec.enable_pdl = False, True, False
        dec.merge_fp8_inputs = eff_tp <= 1
        dec.logical_shapes, dec.projections, dec.w = shapes, projs, {}

        def _param(*dims: int, dtype: torch.dtype = torch.bfloat16) -> torch.nn.Parameter:
            return torch.nn.Parameter(torch.ones(dims, dtype=dtype), requires_grad=False)

        for parts in projs.values():
            for part in parts:
                part.declare(dec.w, _param)
        return dec, {n: dec._matrix_view(n) for n in projs}

    def _unwrap(bound: Any) -> list[Any]:
        kw = bound.keywords
        return [p.keywords["weight"] for p in kw["parts"]] if "parts" in kw else [kw["weight"]]

    # Ordinary TP4 with replicated KV vs sharded KV vs ragged attention-DP (DEP4).
    _, tp4 = _build_decoder(tp_size=4, tp_rank=0, heads_kv_global=1, attn_dp=False)
    q_p, k_p, v_p = _unwrap(tp4["l0_qkv"])
    assert (q_p.low_m, q_p.high_m_preq, q_p.deterministic, q_p.fixed_cutlass) == (
        True,
        True,
        False,
        False,
    )
    for part in (k_p, v_p):
        assert (part.low_m, part.high_m_preq, part.deterministic, part.fixed_cutlass) == (
            False,
            False,
            True,
            True,
        )
    for name in ("l0_idx", "mtp_idx", "l0_fc1_latent", "l0_fc2_latent", "mtp_eh"):
        assert all(
            (not p.low_m and not p.high_m_preq and p.deterministic and p.fixed_cutlass)
            for p in _unwrap(tp4[name])
        )
    for name, hi in (("l0_o", True), ("l0_shared_up", False), ("l0_shared_down", False)):
        (p,) = _unwrap(tp4[name])
        assert (p.low_m, p.high_m_preq, p.deterministic, p.fixed_cutlass) == (
            True,
            hi,
            False,
            False,
        )

    _, tp4_sharded = _build_decoder(tp_size=4, tp_rank=0, heads_kv_global=4, attn_dp=False)
    assert all(
        (p.low_m and p.high_m_preq and not p.deterministic and not p.fixed_cutlass)
        for p in _unwrap(tp4_sharded["l0_qkv"])
    )
    assert all(
        (not p.low_m and p.deterministic and p.fixed_cutlass)
        for p in _unwrap(tp4_sharded["l0_idx"])
    )

    _, dep4 = _build_decoder(tp_size=4, tp_rank=0, heads_kv_global=1, attn_dp=True)
    for name in ("l0_qkv", "l0_idx", "l0_fc1_latent", "l0_fc2_latent", "l0_shared_down", "mtp_eh"):
        assert all(
            (p.low_m and not p.deterministic and not p.fixed_cutlass) for p in _unwrap(dep4[name])
        )

    tp4_plan = quant_plan((tp4["l0_qkv"], tp4["l0_idx"]))
    assert tp4_plan is not None and tp4_plan.kind == "nvfp4" and tp4_plan.wants(1)
    tp4_sharded_plan = quant_plan((tp4_sharded["l0_qkv"], tp4_sharded["l0_idx"]))
    assert tp4_sharded_plan is not None and tp4_sharded_plan.wants(1)
    dep4_plan = quant_plan((dep4["l0_qkv"], dep4["l0_idx"]))
    assert dep4_plan is not None and not dep4_plan.wants(16) and dep4_plan.wants(17)

    # _norm_reads_q supports (FP8, NVFP4) read order by swapping into wide_residual_reads_nvfp4_fp8.
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import decoder as dec_mod

    fp8_plan = nvfp4_ops.QuantPlan("fp8", torch.tensor([0.5], dtype=torch.float32), 1)
    core = dec_mod.ShortcutDecoder.__new__(dec_mod.ShortcutDecoder)
    core.batch_invariant, core.eps = False, 1e-6
    r_fp8, r_nvfp4 = ("f_routed", "w_routed"), ("f_attn", "w_attn")
    seen_mixed: list[tuple[Any, ...]] = []

    def _fake_mixed(streams, pending, reads, eps, nvfp4_scale, fp8_scale, keep=True):
        seen_mixed.append((pending, reads, eps, nvfp4_scale, fp8_scale, keep))
        return ("out_s" if keep else None), ("y_nvfp4", "y_fp8"), "q_nvfp4", "q_fp8"

    with monkeypatch.context() as mp:
        mp.setattr(dec_mod, "supports_wide_residual_reads", lambda *_a, **_kw: True)
        mp.setattr(dec_mod, "wide_residual_reads_nvfp4_fp8", _fake_mixed)
        for m_rows, keep in ((1, True), (5, True), (16, False), (17, True)):
            out_s, outs, qs = core._norm_reads_q(
                SimpleNamespace(is_cuda=True, shape=(m_rows, 3, 512)),
                "pend",
                (r_fp8, r_nvfp4),
                core._read_streams,
                plans=(fp8_plan, tp4_plan),
                keep=keep,
            )
            assert out_s == ("out_s" if keep else None)
            assert outs == ["y_fp8", "y_nvfp4"] and qs == ["q_fp8", "q_nvfp4"]
    assert len(seen_mixed) == 4
    assert all(
        call[0] == "pend"
        and call[1] == (r_nvfp4, r_fp8)
        and call[3] is tp4_plan.scale
        and call[4] is fp8_plan.scale
        for call in seen_mixed
    )
    assert [call[5] for call in seen_mixed] == [True, True, False, True]

    owners = [
        [
            cr
            for cr in range(4)
            if PeerRegistrar._owns_tp_fan_in(
                SimpleNamespace(_ri=SimpleNamespace(tp_size_per_dp_group=4, tp_rank=cr, dp_rank=0)),
                SimpleNamespace(tp_size_per_dp_group=2, tp_rank=gr, dp_rank=0),
            )
        ]
        for gr in range(2)
    ]
    assert owners == [[0], [2]]

    # NVFP4: cross-replica and TP4->TP2 fan-in byte parity bypasses low-M, FI, and tunable catalog.
    counts, active_rank = {"low_m": 0, "fixed": 0, "fp8_det": 0}, 0

    def _divergent_low_m(*_a: Any, **_kw: Any) -> torch.Tensor:
        counts["low_m"] += 1
        word = 0x3880 if active_rank < 2 else 0x0000
        return torch.full((32, 128), word, dtype=torch.uint16).view(torch.bfloat16)

    def _fixed_cutlass(
        packed: torch.Tensor, weight: torch.Tensor, *_a: Any, **_kw: Any
    ) -> torch.Tensor:
        counts["fixed"] += 1
        return torch.full((packed.shape[0], weight.shape[0]), 0x3880, dtype=torch.uint16).view(
            torch.bfloat16
        )

    monkeypatch.setattr(nvfp4_ops, "nvfp4_low_m_gemm", _divergent_low_m)
    monkeypatch.setattr(nvfp4_ops, "nvfp4_preq_low_m_gemm", _divergent_low_m)
    monkeypatch.setattr(nvfp4_ops, "nvfp4_fi_gemm", lambda *_a, **_kw: pytest.fail("hit FI GEMM"))
    monkeypatch.setattr(
        nvfp4_ops, "nvfp4_gemm", lambda *_a, **_kw: pytest.fail("hit tunable catalog")
    )
    monkeypatch.setattr(nvfp4_ops, "nvfp4_fixed_cutlass_gemm", _fixed_cutlass)
    monkeypatch.setattr(
        nvfp4_ops,
        "fp4_quantize",
        lambda x, _s, _b: (
            torch.zeros((x.shape[0], x.shape[1] // 2), dtype=torch.uint8),
            torch.zeros((128 * (x.shape[1] // 16),), dtype=torch.uint8),
        ),
    )

    x_idx = torch.zeros((32, 512), dtype=torch.bfloat16)
    q_idx = (torch.zeros((32, 256), dtype=torch.uint8), torch.zeros((128 * 32,), dtype=torch.uint8))

    for quant in (None, q_idx):
        pages = {}
        for rank in range(4):
            active_rank = rank
            _, views = _build_decoder(tp_size=4, tp_rank=rank, heads_kv_global=1, attn_dp=False)
            out = _unwrap(views["l0_idx"])[1].apply(x_idx, quantized=quant)
            pages[rank] = out.contiguous().view(torch.uint16)
        assert all(torch.equal(pages[0], pages[r]) for r in range(1, 4))
        assert torch.equal(pages[owners[0][0]], pages[owners[1][0]])

    # Equal-scale FP8 QKV+index: ordinary TP4 skips independent merged GEMM, DEP4 still merges.
    def _det_fp8(x: torch.Tensor, weight: torch.Tensor, *_a: Any, **_kw: Any) -> torch.Tensor:
        counts["fp8_det"] += 1
        return torch.full((x.shape[0], weight.shape[0]), 0x3980, dtype=torch.uint16).view(
            torch.bfloat16
        )

    monkeypatch.setattr(nvfp4_ops, "fp8_projection", _det_fp8)
    monkeypatch.setattr(nvfp4_ops, "fp8_preq_projection", _det_fp8)
    monkeypatch.setattr(
        nvfp4_ops, "fp8_merged_gemm", lambda *_a, **_kw: pytest.fail("hit merged FP8 GEMM on TP")
    )

    x_fp8 = torch.zeros((32, 512), dtype=torch.float8_e4m3fn)
    for quant in (None, x_fp8):
        fp8_pages = {}
        for rank in range(4):
            dec, views = _build_decoder(
                tp_size=4, tp_rank=rank, heads_kv_global=1, attn_dp=False, algo="FP8"
            )
            dec.merge_fp8_inputs = True
            attn_views = {"qkv": views["l0_qkv"], "idx": views["l0_idx"]}
            dec._merge_input_projections(attn_views)
            assert not isinstance(attn_views["idx"].keywords.get("weight"), nvfp4_ops.MergedOutput)
            out = _unwrap(attn_views["idx"])[1].apply(x_idx, quantized=quant)
            fp8_pages[rank] = out.contiguous().view(torch.uint16)
        assert all(torch.equal(fp8_pages[0], fp8_pages[r]) for r in range(1, 4))
        assert torch.equal(fp8_pages[owners[0][0]], fp8_pages[owners[1][0]])

    dep_dec, dep_views = _build_decoder(
        tp_size=4, tp_rank=0, heads_kv_global=1, attn_dp=True, algo="FP8"
    )
    dep_attn = {"qkv": dep_views["l0_qkv"], "idx": dep_views["l0_idx"]}
    dep_dec._merge_input_projections(dep_attn)
    assert isinstance(dep_attn["qkv"].keywords["weight"], nvfp4_ops.MergedOutput)
    assert isinstance(dep_attn["idx"].keywords["weight"], nvfp4_ops.MergedOutput)

    assert counts == {"low_m": 0, "fixed": 8, "fp8_det": 8}


def test_shortcut_draft_model_kept_rows_and_worker_registration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify DraftModel exposes MTP capabilities, handles kept_rows, and registers on init."""
    from types import MethodType

    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import mtp as shortcut_mtp
    from tensorrt_llm._torch.speculative.kept_rows import DraftKeptRows
    from tensorrt_llm.mapping import Mapping

    monkeypatch.delenv("TLLM_SPEC_DISABLE_DRAFT_ROW_PICK", raising=False)
    core = SimpleNamespace(
        batch_invariant=False,
        attn_dp=False,
        dp_size=2,
        dp_rank=0,
        num_layers=2,
        index=None,
    )
    core._dp_sizes = MethodType(ShortcutDecoder._dp_sizes, core)
    dm = shortcut_mtp.DraftModel(core, lm_head=object(), logits_processor=object())
    assert dm.takes_kept_rows is True
    assert dm.promotes_target_state_beside is True

    # TLLM_SPEC_DISABLE_DRAFT_ROW_PICK=1 disables takes_kept_rows on DraftModel.
    monkeypatch.setenv("TLLM_SPEC_DISABLE_DRAFT_ROW_PICK", "1")
    assert dm.takes_kept_rows is False
    monkeypatch.setenv("TLLM_SPEC_DISABLE_DRAFT_ROW_PICK", "0")
    assert dm.takes_kept_rows is True

    core.batch_invariant = True
    assert dm.promotes_target_state_beside is False
    core.batch_invariant = False

    seen: list[tuple[Any, ...]] = []
    layer = dm.mtp_layers[0]
    monkeypatch.setattr(
        shortcut_mtp, "attention_step_args", lambda md, decode, n_rows: {"n": n_rows}
    )

    def _stub_forward(
        embed_tokens,
        input_ids,
        hidden_states,
        md,
        local_layer,
        step,
        plan,
        sizes,
        peer_active,
        *,
        pick_rows=None,
        all_rank_num_tokens=None,
    ):
        del embed_tokens, input_ids, md, local_layer, step, plan
        seen.append((pick_rows, sizes, peer_active, all_rank_num_tokens))
        if hidden_states.shape[0] == 0:
            return hidden_states
        return hidden_states[pick_rows] * 2.0 if pick_rows is not None else hidden_states * 2.0

    orig_forward = layer.forward
    monkeypatch.setattr(layer, "forward", _stub_forward)
    md = SimpleNamespace(
        num_contexts=0,
        kv_cache_manager=SimpleNamespace(layer_offsets={2: 0}),
    )
    hidden = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    ids = torch.arange(6, dtype=torch.int32)
    embed = torch.arange(32, dtype=torch.float32).reshape(8, 4) * 0.25

    # 1. TP compact kept_rows (attn_dp=False, all_rank_counts=None) returns only the kept rows.
    kept_compact = DraftKeptRows(
        ids=torch.tensor([1, 4], dtype=torch.int64), all_rank_counts=None, compact=True
    )
    out_compact = layer(
        embed_tokens=embed,
        all_rank_num_tokens=None,
        input_ids=ids,
        hidden_states=hidden,
        attn_metadata=md,
        kept_rows=kept_compact,
    )
    assert out_compact.shape == (2, 4)
    assert torch.equal(out_compact, hidden[[1, 4]] * 2.0)
    assert seen[-1][1:] == (None, False, None)

    # 2. ADP kept_rows exercises real ShortcutDecoder._dp_sizes for uniform, ragged, and idle ranks.
    core.attn_dp = True
    kept_uniform = DraftKeptRows(
        ids=torch.tensor([0, 5], dtype=torch.int64), all_rank_counts=[2, 2], compact=False
    )
    out_uniform = layer(
        embed_tokens=embed,
        all_rank_num_tokens=[6, 6],
        input_ids=ids,
        hidden_states=hidden,
        attn_metadata=md,
        kept_rows=kept_uniform,
    )
    assert out_uniform.shape == (6, 4)
    assert torch.equal(out_uniform[[0, 5]], hidden[[0, 5]] * 2.0)
    assert seen[-1][1:] == (None, True, [2, 2])

    kept_ragged = DraftKeptRows(
        ids=torch.tensor([0, 5], dtype=torch.int64), all_rank_counts=[2, 3], compact=False
    )
    out_ragged = layer(
        embed_tokens=embed,
        all_rank_num_tokens=[6, 9],
        input_ids=ids,
        hidden_states=hidden,
        attn_metadata=md,
        kept_rows=kept_ragged,
    )
    assert out_ragged.shape == (6, 4)
    assert torch.equal(out_ragged[[0, 5]], hidden[[0, 5]] * 2.0)
    assert seen[-1][1:] == ([2, 3], True, [2, 3])

    kept_empty = DraftKeptRows(
        ids=torch.empty((0,), dtype=torch.int64), all_rank_counts=[0, 2], compact=False
    )
    out_empty = layer(
        embed_tokens=embed,
        all_rank_num_tokens=[0, 6],
        input_ids=torch.empty((0,), dtype=torch.int32),
        hidden_states=torch.empty((0, 4), dtype=torch.float32),
        attn_metadata=md,
        kept_rows=kept_empty,
    )
    assert out_empty.shape == (0, 4)
    assert seen[-1][1:] == ([0, 2], True, [0, 2])

    # Real _dp_sizes rejects an ADP call whose per-rank counts do not match local kept rows.
    with pytest.raises(AssertionError, match="holds 2 rows"):
        layer(
            embed_tokens=embed,
            all_rank_num_tokens=[6, 6],
            input_ids=ids,
            hidden_states=hidden,
            attn_metadata=md,
            kept_rows=DraftKeptRows(
                ids=torch.tensor([0, 5], dtype=torch.int64),
                all_rank_counts=None,
                compact=False,
            ),
        )

    # 3. Real DraftLayer.forward: attention sees all rows while MoE runs on kept rows only.
    monkeypatch.setattr(layer, "forward", orig_forward)
    attn_rows_seen: list[int] = []
    moe_calls: list[tuple[int, list[int] | None]] = []
    w_one = torch.ones((4,), dtype=torch.float32)
    core.batch_invariant = True
    core.eps = 1e-6
    core._moe_stream = None
    core.tp_reduce = lambda t: t
    core.mtp = {
        "enorm": w_one,
        "hnorm": w_one,
        "eh": "eh",
        "norm_in": w_one,
        "pre_moe_norm": w_one,
        "final_norm": w_one,
    }
    core._norm = lambda x, w: x * w
    core._norm_rounded_q = lambda x, w, plan=None: (x * w, None)
    core.mm = lambda x, w, quantized=None: x[:, :4] + x[:, 4:]
    core.attention = lambda local_layer, weights, x, *a, **kw: (
        attn_rows_seen.append(x.shape[0]),
        x * 0.5,
    )[1]
    core.moe = lambda weights, r_in, s_in, sizes, reduce, **kw: (
        moe_calls.append((r_in.shape[0], sizes)),
        r_in * 3.0,
    )[1]

    core.attn_dp = False
    full_out = layer(
        embed_tokens=embed,
        all_rank_num_tokens=None,
        input_ids=ids,
        hidden_states=hidden,
        attn_metadata=md,
    )
    compact_out = layer(
        embed_tokens=embed,
        all_rank_num_tokens=None,
        input_ids=ids,
        hidden_states=hidden,
        attn_metadata=md,
        kept_rows=kept_compact,
    )
    assert torch.equal(compact_out, full_out[[1, 4]])
    assert attn_rows_seen == [6, 6]
    assert moe_calls == [(6, None), (2, None)]

    core.attn_dp = True
    scattered_out = layer(
        embed_tokens=embed,
        all_rank_num_tokens=[6, 9],
        input_ids=ids,
        hidden_states=hidden,
        attn_metadata=md,
        kept_rows=kept_ragged,
    )
    assert scattered_out.shape == (6, 4)
    assert torch.equal(scattered_out[[0, 5]], full_out[[0, 5]])
    assert attn_rows_seen[-1] == 6
    assert moe_calls[-1] == (2, [2, 3])

    # 4. ShortcutForCausalLM.__init__ runs through real metaclass hooks and registers DraftModel.
    registered: list[Any] = []

    class _FakeDecoder(torch.nn.Module):
        def __init__(self, _mc: Any) -> None:
            super().__init__()
            self.is_last_pp = True
            self.attn_dp = False
            self.batch_invariant = False
            self.tp_size = 1
            self.head_dim = 64
            self.mtp_enabled = True

    class _TestShortcut(ShortcutForCausalLM):
        decoder_cls = _FakeDecoder

    def _fake_base_init(self, decoder_model, config, hidden_size, vocab_size) -> None:
        torch.nn.Module.__init__(self)
        self.model = decoder_model
        self.model_config = config
        self.lm_head = object()
        self.logits_processor = object()

    from tensorrt_llm._torch import speculative as spec_pkg

    fake_worker = SimpleNamespace(set_draft_model=lambda d: registered.append(d))
    monkeypatch.setattr(shortcut_decoder.DecoderModelForCausalLM, "__init__", _fake_base_init)
    monkeypatch.setattr(shortcut_decoder, "ShortcutLoraOwner", lambda **_kw: SimpleNamespace())
    monkeypatch.setattr(spec_pkg, "get_spec_worker", lambda *_a, **_kw: fake_worker)
    monkeypatch.setattr(spec_pkg, "should_use_separate_draft_kv_cache", lambda *_a, **_kw: False)
    mc = SimpleNamespace(
        pretrained_config=SimpleNamespace(hidden_size=32, vocab_size=64),
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        quant_config=None,
        quant_config_dict=None,
        spec_config=SimpleNamespace(),
    )
    built = _TestShortcut(mc)
    assert registered == [built.draft_model]
    assert isinstance(built.draft_model, shortcut_mtp.DraftModel)


def test_zero_row_starts_canonical_device_threadsafe_and_capture_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify zero_row_starts canonicalizes CUDA devices, syncs before publish, and avoids capture pollution."""
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention import (
        index_topk_rows as topk_mod,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention import (
        index_topk_rows_sm90 as topk_sm90_mod,
    )

    saved_cache = dict(topk_mod._ZERO_STARTS)
    topk_mod._ZERO_STARTS.clear()
    try:
        cpu = torch.device("cpu")
        s1 = topk_mod.zero_row_starts(8, cpu)
        s2 = topk_mod.zero_row_starts(16, cpu)
        assert s1.dtype == torch.int32 and s1.is_contiguous()
        assert torch.equal(s1, torch.zeros(8, dtype=torch.int32))
        assert s2.data_ptr() == s1.data_ptr()
        assert cpu in topk_mod._ZERO_STARTS

        # Rows above _ZERO_STARTS_FIXED fall back cleanly without replacing the cached buffer.
        big_n = topk_mod._ZERO_STARTS_FIXED + 4
        s_big = topk_mod.zero_row_starts(big_n, cpu)
        assert s_big.shape == (big_n,) and s_big.data_ptr() != s1.data_ptr()
        assert topk_mod._ZERO_STARTS[cpu].numel() == topk_mod._ZERO_STARTS_FIXED

        # Canonical CUDA key normalizes indexless "cuda" and synchronizes before publication.
        orig_zeros = torch.zeros
        tls = threading.local()
        default_dev = [0]
        sync_log: list[str] = []
        alloc_devices: list[torch.device] = []
        capturing = [False]

        def _get_cur_dev() -> int:
            return getattr(tls, "dev", default_dev[0])

        @contextlib.contextmanager
        def _fake_cuda_device(dev: torch.device):
            prev = getattr(tls, "dev", None)
            tls.dev = dev.index
            try:
                yield
            finally:
                if prev is None:
                    del tls.dev
                else:
                    tls.dev = prev

        class _FakeEvent:
            def __init__(self) -> None:
                self.dev_idx = _get_cur_dev()

            def record(self, stream: Any) -> None:
                assert stream == f"s{self.dev_idx}"
                sync_log.append(f"record:{stream}")

            def synchronize(self) -> None:
                expected_dev = torch.device("cuda", self.dev_idx)
                assert expected_dev not in topk_mod._ZERO_STARTS
                sync_log.append(f"sync:{self.dev_idx}")

        monkeypatch.setattr(torch.cuda, "current_device", _get_cur_dev)
        monkeypatch.setattr(torch.cuda, "device", _fake_cuda_device)
        monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: f"s{dev.index}")
        monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing[0])
        monkeypatch.setattr(
            topk_mod.torch,
            "zeros",
            lambda *a, device=None, **kw: (
                alloc_devices.append(device),
                sync_log.append(f"zeros:{device}"),
                orig_zeros(*a, dtype=kw.get("dtype")),
            )[2],
        )

        # Capture-time allocation on an uncached CUDA device must not sync or populate _ZERO_STARTS.
        capturing[0] = True
        s_cap = topk_mod.zero_row_starts(4, torch.device("cuda", 0))
        assert s_cap.shape == (4,)
        assert torch.device("cuda", 0) not in topk_mod._ZERO_STARTS
        assert sync_log == ["zeros:cuda:0"]

        # Eager cold miss on indexless "cuda" publishes under cuda:0 after event sync; "cuda:0" hits.
        sync_log.clear()
        capturing[0] = False
        s_cuda_a = topk_mod.zero_row_starts(8, torch.device("cuda"))
        s_cuda_b = topk_mod.zero_row_starts(12, torch.device("cuda:0"))
        assert s_cuda_a.data_ptr() == s_cuda_b.data_ptr()
        assert torch.device("cuda", 0) in topk_mod._ZERO_STARTS
        assert torch.device("cuda") not in topk_mod._ZERO_STARTS
        assert sync_log == ["zeros:cuda:0", "record:s0", "sync:0"]

        # Explicit cuda:1 while current_device() is 0 activates cuda:1 for Event and sync.
        sync_log.clear()
        s_cuda1 = topk_mod.zero_row_starts(8, torch.device("cuda:1"))
        assert s_cuda1.data_ptr() != s_cuda_a.data_ptr()
        assert torch.device("cuda", 1) in topk_mod._ZERO_STARTS
        assert _get_cur_dev() == 0
        assert sync_log == ["zeros:cuda:1", "record:s1", "sync:1"]

        # Changing current_device() routes indexless "cuda" to cuda:1 and hits the cached buffer.
        default_dev[0] = 1
        sync_log.clear()
        s_cuda1_hit = topk_mod.zero_row_starts(12, torch.device("cuda"))
        assert s_cuda1_hit.data_ptr() == s_cuda1.data_ptr()
        assert sync_log == []

        # Concurrent cold misses allocate once and return views into the same published buffer.
        topk_mod._ZERO_STARTS.pop(torch.device("cuda", 2), None)
        default_dev[0] = 2
        sync_log.clear()
        start_barrier = threading.Barrier(2, timeout=5.0)
        ptrs: list[int] = []
        errors: list[BaseException] = []

        def _worker() -> None:
            try:
                start_barrier.wait()
                ptrs.append(topk_mod.zero_row_starts(10, torch.device("cuda", 2)).data_ptr())
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
            assert not t.is_alive()
        assert not errors
        assert len(ptrs) == 2 and ptrs[0] == ptrs[1]
        assert sync_log == ["zeros:cuda:2", "record:s2", "sync:2"]

        # Verify all top-k ops forward the preallocated zero starts tensor and preserve explicit starts.
        seen_starts: list[torch.Tensor] = []
        monkeypatch.setitem(
            sys.modules,
            "tensorrt_llm._torch.kernels.blackwell.top_k",
            SimpleNamespace(
                selfsampling_topk_run_prefill=lambda logits, starts, lengths, idx, **kw: (
                    seen_starts.append(starts)
                )
            ),
        )

        class _NoopKernel:
            def __getitem__(self, _grid: Any) -> Any:
                return lambda *a, **kw: None

        monkeypatch.setattr(topk_sm90_mod, "_sort_rows_kernel", _NoopKernel())
        logits_f32 = torch.zeros((4, 32), dtype=torch.float32)
        logits_f16 = torch.zeros((4, 32), dtype=torch.float16)
        lengths = torch.tensor([32, 32, 32, 32], dtype=torch.int32)
        out = torch.zeros((4, 32), dtype=torch.int32)

        topk_mod.index_topk_rows(logits_f32, lengths, out)
        topk_sm90_mod.index_topk_rows_sm90(logits_f32, lengths, out)
        index_topk_rows_fp16(logits_f16, lengths, out)
        index_topk_rows_unsorted(logits_f32, lengths, out)
        assert len(seen_starts) == 4
        assert all(t.data_ptr() == s1.data_ptr() and t.shape == (4,) for t in seen_starts)

        explicit_starts = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
        seen_starts.clear()
        index_topk_rows_fp16(logits_f16, lengths, out, row_starts=explicit_starts)
        index_topk_rows_unsorted(logits_f32, lengths, out, row_starts=explicit_starts)
        assert seen_starts == [explicit_starts, explicit_starts]
    finally:
        topk_mod._ZERO_STARTS.clear()
        topk_mod._ZERO_STARTS.update(saved_cache)


def test_bcg_shared_buffers_and_capture_record_stream_suppression(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify BCG shared buffers propagate real data, preserve stream sync, and skip capture record_stream."""

    class _TrackedEvent:
        def __init__(self, label: str, log: list[str]) -> None:
            self.label = label
            self.log = log
            self.recorded_on: str | None = None

        def record(self, stream: Any) -> None:
            self.recorded_on = stream.name
            self.log.append(f"rec:{self.label}@{stream.name}")

    class _TrackedStream:
        def __init__(self, name: str, log: list[str]) -> None:
            self.name = name
            self.log = log

        def wait_event(self, ev: _TrackedEvent) -> None:
            assert ev.recorded_on is not None, f"{self.name} waited on unrecorded {ev.label}"
            self.log.append(f"wait:{ev.label}({ev.recorded_on})@{self.name}")

        def wait_stream(self, other: _TrackedStream) -> None:
            self.log.append(f"wait_stream:{other.name}@{self.name}")

    def _make_layers() -> list[dict[str, Any]]:
        w = torch.ones((4,), dtype=torch.bfloat16)
        r = torch.ones((1,), dtype=torch.float32)
        base = {
            "shortcut_read": r,
            "shortcut_norm": w,
            "mix_read": r,
            "norm_in": w,
            "mix_write": r,
            "mix_retain": r,
            "moe_read": r,
            "pre_moe_norm": w,
            "moe_write": r,
            "moe_retain": r,
            "res_read": r,
            "res_write": r,
            "res_retain": r,
            "qkv": "qkv",
            "idx": "idx",
            "o": "o",
            "gdp_in": "gdp_in",
            "gdp_out": "gdp_out",
            "shared_up": "su",
            "shared_down": "sd",
            "fc2_norm": w,
            "fc2_latent": "fc2",
        }
        return [
            {**base, "layer_idx": 0, "kind": shortcut_decoder._GDP},
            {**base, "layer_idx": 1, "kind": shortcut_decoder._ATTN_MOE},
            {**base, "layer_idx": 2, "kind": shortcut_decoder._GDP_MOE},
            {**base, "layer_idx": 3, "kind": shortcut_decoder._ATTN_MOE},
        ]

    def _build_core(
        log: list[str],
        active_stream: list[_TrackedStream],
        *,
        attn_dp: bool,
        use_moe_stream: bool,
        backend: str = "nccl",
        fail_in_shared: bool = False,
    ) -> tuple[ShortcutDecoder, _TrackedStream, _TrackedStream]:
        main_s = _TrackedStream("main", log)
        moe_s = _TrackedStream("moe", log)
        active_stream[:] = [main_s]
        core = ShortcutDecoder.__new__(ShortcutDecoder)
        torch.nn.Module.__init__(core)
        core.streams = 1
        core.is_first_pp = True
        core.is_last_pp = True
        core.dtype = torch.bfloat16
        core.hidden = 4
        core.heads_q = 1
        core.head_dim = 4
        core.gdp_v = 4
        core.num_layers = 4
        core.attn_dp = attn_dp
        core.dp_size = 2 if attn_dp else 1
        core.batch_invariant = False
        core.eps = 1e-6
        core.index = None
        core.has_gdp = True
        core._kv_layer = {i: i for i in range(4)}
        core._dep_lam = (
            SimpleNamespace(fits_rows=lambda _n: True) if backend == "uniform_lamport" else None
        )
        core._dep_lam_rag = (
            SimpleNamespace(fits_sizes=lambda _s: True) if backend == "ragged_lamport" else None
        )
        core._layers = _make_layers()
        core._readout = torch.ones((1,), dtype=torch.float32)
        core.w = {
            "embed": torch.zeros((8, 4), dtype=torch.bfloat16),
            "final_norm": torch.ones((4,), dtype=torch.bfloat16),
        }
        core._moe_stream = moe_s if use_moe_stream else None
        core._fork_evs = [_TrackedEvent(f"fork{i}", log) for i in range(4)]
        core._join_evs = [_TrackedEvent(f"join{i}", log) for i in range(4)]
        core._ar1_evs = [_TrackedEvent(f"ar1_{i}", log) for i in range(4)]
        core._ar2_evs = [_TrackedEvent(f"ar2_{i}", log) for i in range(4)]
        core._identity_reduce = lambda t: t
        core._norm = lambda x, w: x
        core._norm_rounded_q = lambda x, w, plan=None: (x, None)

        def _mm(x: torch.Tensor, w: Any, quantized: Any = None) -> torch.Tensor:
            del quantized
            if w in ("o", "gdp_out"):
                log.append(f"mm:{w}@{active_stream[0].name}")
                return x * 2.0
            return x

        def _norm_reads_q(streams, pending, reads, read_streams, plans=None, keep=True):
            del read_streams, plans, keep
            if pending is not None:
                upd = pending[0]
                delta = (upd[0].float() + upd[1].float()) if isinstance(upd, tuple) else upd.float()
                streams = streams + delta[:, None, :]
            cur = streams[:, 0].to(torch.bfloat16)
            return (
                streams,
                tuple(cur.clone() for _ in reads),
                tuple(torch.zeros_like(cur) for _ in reads),
            )

        def _mlp(x: torch.Tensor, up: Any, down: Any, red: Any, *a: Any, **kw: Any) -> torch.Tensor:
            del up, down, a, kw
            log.append(f"shared_mlp@{active_stream[0].name}")
            if fail_in_shared:
                raise RuntimeError("injected shared mlp failure")
            return red(torch.full_like(x, 0.5))

        def _routed_lam(p: dict[str, Any], x: torch.Tensor, q: Any = None) -> torch.Tensor:
            del q
            log.append(f"dep_lam{p['layer_idx']}@{active_stream[0].name}")
            return torch.full_like(x, float(10 + p["layer_idx"]))

        def _routed_nccl(
            p: dict[str, Any], x: torch.Tensor, sizes: Any, rag: Any = None, q: Any = None
        ) -> torch.Tensor:
            del sizes, q
            tag = "dep_rag" if rag is not None else "dep_nccl"
            log.append(f"{tag}{p['layer_idx']}@{active_stream[0].name}")
            return torch.full_like(x, float(10 + p["layer_idx"]))

        def _moe_full(
            p: dict[str, Any],
            r_in: torch.Tensor,
            s_in: torch.Tensor,
            sizes: Any,
            red: Any,
            **kw: Any,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            del sizes, red, kw
            log.append(f"moe_full{p['layer_idx']}@{active_stream[0].name}")
            return torch.full_like(r_in, float(10 + p["layer_idx"])), torch.full_like(s_in, 0.5)

        core.mm = _mm
        core._norm_reads_q = _norm_reads_q
        core._mlp = _mlp
        core._moe_routed_dep_lamport = _routed_lam
        core._moe_routed_dep_nccl = _routed_nccl
        core.moe = _moe_full
        core._moe_routed_tp_local = lambda p, x, q=None: (
            log.append(f"tp_local{p['layer_idx']}@{active_stream[0].name}"),
            torch.full_like(x, float(10 + p["layer_idx"])),
        )[1]
        core.attention = lambda kv, p, x, *a, **kw: (
            log.append(f"attn{p['layer_idx']}@{active_stream[0].name}"),
            torch.full_like(x, float(p["layer_idx"] + 1) * 2.0),
        )[1]
        return core, main_s, moe_s

    # 1. Capture-time record_stream suppression on _record_quant_stream and _record_stream_if_eager.
    rec_calls: list[str] = []
    orig_record = torch.Tensor.record_stream
    monkeypatch.setattr(
        torch.Tensor, "record_stream", lambda self, s: rec_calls.append(getattr(s, "name", "s"))
    )
    try:
        t = torch.zeros((2, 4), dtype=torch.bfloat16)
        s_dummy = SimpleNamespace(name="moe")
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        ShortcutDecoder._record_quant_stream(t, (t, t), s_dummy)
        ShortcutDecoder._record_stream_if_eager(t, s_dummy)
        assert rec_calls == []

        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        ShortcutDecoder._record_quant_stream(t, (t, None), s_dummy)
        ShortcutDecoder._record_stream_if_eager(t, s_dummy)
        assert rec_calls == ["moe", "moe", "moe"]

        # Expected sum across layers 0..3:
        # layer 0 (_GDP): break writes 1.0 -> mm(gdp_out) doubles to 2.0
        # layer 1 (_ATTN_MOE): break writes 2.0 -> 4.0; routed 11.0 + shared 0.5 -> +15.5
        # layer 2 (_GDP_MOE): break writes 3.0 -> 6.0; routed 12.0 + shared 0.5 -> +18.5
        # layer 3 (_ATTN_MOE): break writes 4.0 -> 8.0; routed 13.0 + shared 0.5 -> +21.5
        expected_val = 2.0 + 15.5 + 18.5 + 21.5
        expected_tensor = torch.full((2, 4), expected_val, dtype=torch.bfloat16)

        # 2. BCG DEP overlap across uniform Lamport, ragged Lamport, and NCCL backends.
        monkeypatch.setattr(shortcut_decoder, "is_in_breakable_cuda_graph", lambda: True)
        for backend, expected_tag, capturing in (
            ("uniform_lamport", "dep_lam", True),
            ("ragged_lamport", "dep_rag", True),
            ("nccl", "dep_nccl", False),
        ):
            log_bcg: list[str] = []
            active_stream: list[_TrackedStream] = []
            attn_ptrs: list[int] = []
            gdp_ptrs: list[int] = []
            core_bcg, main_s, _ = _build_core(
                log_bcg, active_stream, attn_dp=True, use_moe_stream=True, backend=backend
            )

            @contextlib.contextmanager
            def _switch_stream(s: _TrackedStream, _active: list[_TrackedStream] = active_stream):
                prev = _active[0]
                _active[0] = s
                try:
                    yield
                finally:
                    _active[0] = prev

            def _attn_break(
                idx: int,
                qkv: torch.Tensor,
                iq: torch.Tensor,
                buf: torch.Tensor,
                _ptrs: list[int] = attn_ptrs,
                _log: list[str] = log_bcg,
                _active: list[_TrackedStream] = active_stream,
            ) -> None:
                del qkv, iq
                _ptrs.append(buf.data_ptr())
                _log.append(f"bcg_attn{idx}@{_active[0].name}")
                buf.fill_(float(idx + 1))

            def _gdp_break(
                idx: int,
                proj: torch.Tensor,
                buf: torch.Tensor,
                _ptrs: list[int] = gdp_ptrs,
                _log: list[str] = log_bcg,
                _active: list[_TrackedStream] = active_stream,
            ) -> None:
                del proj
                _ptrs.append(buf.data_ptr())
                _log.append(f"bcg_gdp{idx}@{_active[0].name}")
                buf.fill_(float(idx + 1))

            core_bcg._bcg_attn_break = _attn_break
            core_bcg._bcg_gdp_break = _gdp_break
            monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda _c=capturing: _c)
            monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None, _m=main_s: _m)
            monkeypatch.setattr(torch.cuda, "stream", _switch_stream)

            rec_calls.clear()
            md_bcg = SimpleNamespace(num_contexts=1, all_rank_num_tokens=[2, 2])
            target_bcg = shortcut_decoder._DecoderTarget(core_bcg)
            target_bcg.decode = False
            prepared_bcg = shortcut_decoder._PreparedStep(
                md_bcg,
                None,
                None,
                None,
                lambda s, f, w: s[:, 0].to(torch.bfloat16),
                lambda t: t,
                True,
                None,
            )
            out_bcg = target_bcg.forward(
                torch.zeros((2,), dtype=torch.int64), None, prepared_bcg, None
            )
            assert torch.equal(out_bcg, expected_tensor)
            assert len(attn_ptrs) == 2 and len(set(attn_ptrs)) == 1
            assert len(gdp_ptrs) == 2 and len(set(gdp_ptrs)) == 1
            if capturing:
                assert rec_calls == []
            else:
                # 3 MoE layers * (routed_in + routed_q on moe + routed on main) == 9 calls.
                assert rec_calls == ["moe", "moe", "main"] * 3

            # Verify both sides of fork/join event ordering and active-stream placement on layers 1-3.
            for layer_idx, break_name, out_proj in (
                (1, "bcg_attn1@main", "mm:o@main"),
                (2, "bcg_gdp2@main", "mm:gdp_out@main"),
                (3, "bcg_attn3@main", "mm:o@main"),
            ):
                i_brk = log_bcg.index(break_name)
                i_fork_rec = log_bcg.index(f"rec:fork{layer_idx}@main")
                i_fork_wait = log_bcg.index(f"wait:fork{layer_idx}(main)@moe")
                i_routed = log_bcg.index(f"{expected_tag}{layer_idx}@moe")
                i_join_rec = log_bcg.index(f"rec:join{layer_idx}@moe")
                i_join_wait = log_bcg.index(f"wait:join{layer_idx}(moe)@main")
                assert i_brk < i_fork_rec < i_fork_wait < i_routed < i_join_rec < i_join_wait
                # Output projection reads the shared buffer on main stream after break and before join.
                i_out_proj = log_bcg.index(out_proj, i_brk)
                assert i_brk < i_out_proj < i_join_wait

        # 3. Non-overlap TP BCG path shares bcg_attn_buf/bcg_gdp_buf without using side-stream overlap.
        log_tp_bcg: list[str] = []
        active_tp: list[_TrackedStream] = []
        tp_attn_ptrs: list[int] = []
        tp_gdp_ptrs: list[int] = []
        core_tp_bcg, main_tp, _ = _build_core(
            log_tp_bcg, active_tp, attn_dp=False, use_moe_stream=True
        )
        core_tp_bcg._bcg_attn_break = lambda idx, qkv, iq, buf: (
            tp_attn_ptrs.append(buf.data_ptr()),
            buf.fill_(float(idx + 1)),
        )
        core_tp_bcg._bcg_gdp_break = lambda idx, proj, buf: (
            tp_gdp_ptrs.append(buf.data_ptr()),
            buf.fill_(float(idx + 1)),
        )
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: main_tp)
        md_tp = SimpleNamespace(num_contexts=1, all_rank_num_tokens=None)
        target_tp = shortcut_decoder._DecoderTarget(core_tp_bcg)
        target_tp.decode = False
        prepared_tp = shortcut_decoder._PreparedStep(
            md_tp,
            None,
            None,
            None,
            lambda s, f, w: s[:, 0].to(torch.bfloat16),
            lambda t: t,
            False,
            None,
        )
        out_tp_bcg = target_tp.forward(
            torch.zeros((2,), dtype=torch.int64), None, prepared_tp, None
        )
        assert torch.equal(out_tp_bcg, expected_tensor)
        assert len(tp_attn_ptrs) == 2 and len(set(tp_attn_ptrs)) == 1
        assert len(tp_gdp_ptrs) == 2 and len(set(tp_gdp_ptrs)) == 1
        assert "moe_full1@main" in log_tp_bcg and "tp_local1@moe" not in log_tp_bcg

        # 4. Exception inside bcg_ovl synchronizes main_stream with moe_stream before re-raising.
        log_err: list[str] = []
        active_err: list[_TrackedStream] = []
        core_err, main_err, _ = _build_core(
            log_err, active_err, attn_dp=True, use_moe_stream=True, fail_in_shared=True
        )
        core_err._bcg_attn_break = lambda idx, qkv, iq, buf: buf.fill_(float(idx + 1))
        core_err._bcg_gdp_break = lambda idx, proj, buf: buf.fill_(float(idx + 1))
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: main_err)

        @contextlib.contextmanager
        def _switch_err(s: _TrackedStream):
            prev = active_err[0]
            active_err[0] = s
            try:
                yield
            finally:
                active_err[0] = prev

        monkeypatch.setattr(torch.cuda, "stream", _switch_err)
        target_err = shortcut_decoder._DecoderTarget(core_err)
        target_err.decode = False
        prepared_err = shortcut_decoder._PreparedStep(
            SimpleNamespace(num_contexts=1, all_rank_num_tokens=[2, 2]),
            None,
            None,
            None,
            lambda s, f, w: s[:, 0].to(torch.bfloat16),
            lambda t: t,
            True,
            None,
        )
        with pytest.raises(RuntimeError, match="injected shared mlp failure"):
            target_err.forward(torch.zeros((2,), dtype=torch.int64), None, prepared_err, None)
        assert "wait_stream:moe@main" in log_err

        # 5. Non-BCG dep_ovl keeps single-pass ordering and skips record_stream only under capture.
        monkeypatch.setattr(shortcut_decoder, "is_in_breakable_cuda_graph", lambda: False)
        for capturing in (True, False):
            log_dep: list[str] = []
            active_dep: list[_TrackedStream] = []
            core_dep, main_dep, _ = _build_core(
                log_dep, active_dep, attn_dp=True, use_moe_stream=True, backend="uniform_lamport"
            )
            core_dep._layers = [core_dep._layers[1]]

            @contextlib.contextmanager
            def _switch_dep(s: _TrackedStream, _active: list[_TrackedStream] = active_dep):
                prev = _active[0]
                _active[0] = s
                try:
                    yield
                finally:
                    _active[0] = prev

            monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda _c=capturing: _c)
            monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None, _m=main_dep: _m)
            monkeypatch.setattr(torch.cuda, "stream", _switch_dep)
            rec_calls.clear()
            target_dep = shortcut_decoder._DecoderTarget(core_dep)
            target_dep.decode = False
            prepared_dep = shortcut_decoder._PreparedStep(
                SimpleNamespace(num_contexts=1, all_rank_num_tokens=[2, 2]),
                None,
                None,
                None,
                lambda s, f, w: s[:, 0].to(torch.bfloat16),
                lambda t: t,
                True,
                None,
            )
            target_dep.forward(torch.zeros((2,), dtype=torch.int64), None, prepared_dep, None)
            assert log_dep.index("dep_lam1@moe") < log_dep.index("attn1@main")
            assert log_dep.index("rec:join1@moe") < log_dep.index("wait:join1(moe)@main")
            if capturing:
                assert rec_calls == []
            else:
                assert rec_calls == ["moe", "moe", "main"]
    finally:
        monkeypatch.setattr(torch.Tensor, "record_stream", orig_record)
