# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for Nemotron Shortcut integration wiring."""

from __future__ import annotations

import contextlib
import sys
from functools import partial
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import decoder as shortcut_decoder
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import gdp as shortcut_gdp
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
    dummy_model._dep_draft_head = draft_head
    assert ShortcutForCausalLM.samples_from_vocab_shards.fget(dummy_model) is True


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
        "is_nvfp4_experts": True,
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
    lam_calls: list[torch.device] = []
    head_stub = SimpleNamespace(
        weight=torch.empty((8, 16), dtype=torch.float8_e4m3fn),
        dtype=torch.bfloat16,
    )
    dep_head = DepShardedLmHead(
        head_stub, dp_size=2, tp_group=[0, 1], process_group=None, vocab_size=16, mapping=object()
    )
    monkeypatch.setattr(dep_head, "init_lamport", lambda dev: lam_calls.append(dev))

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
    assert lam_calls == [torch.device("cpu")]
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
        pass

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
    state._layouts[kv_mgr] = SimpleNamespace(pool=0)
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
        g_lin,
        skip_zero,
        slots_cpu,
    ):
        seen_chunked.append((cu_seqlens_cpu.tolist(), longest, list(slots_cpu)))
        return torch.zeros((qc.shape[0], qc.shape[1], vc.shape[-1]), dtype=qc.dtype)

    monkeypatch.setattr(shortcut_gdp, "fast_causal_conv1d_fwd", _fake_conv)
    monkeypatch.setattr(shortcut_gdp, "supports_chunked_prefill", lambda *a: True)
    monkeypatch.setattr(shortcut_gdp, "gdp_chunked_prefill", _fake_chunked)
    monkeypatch.setattr(shortcut_gdp, "gdp_gated_rmsnorm_fast", lambda *a, **kw: None)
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
    monkeypatch.setattr(nvfp4_ops, "nvfp4_fi_gemm", lambda *a: (seen.append("fi"), out_tensor)[1])
    monkeypatch.setattr(nvfp4_ops, "nvfp4_gemm", lambda *a: (seen.append("det"), out_tensor)[1])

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
