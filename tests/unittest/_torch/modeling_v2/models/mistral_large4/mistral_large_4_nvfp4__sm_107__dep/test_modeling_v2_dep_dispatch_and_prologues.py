# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU contract and SM107 GPU parity tests for SM107 DEP dispatch, GVR, Green Contexts, and prologues."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4 import common as common_mod
from tensorrt_llm._torch.modeling_v2.models.mistral_large4 import draft as draft_mod
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels import (
    _fp8_dg_prologue_kernels as dg_k,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels import (
    _gvr_ragged_topk_decode as gvr_k,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels import (
    _indexer_k_cache_gather_kernel as gather_k,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep import (  # noqa: E501
    modeling as M,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.activation import (  # noqa: E501
    silu_and_mul_fp8_quantize as silu_mod,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.activation import (  # noqa: E501
    triton_widen_softcap as widen_mod,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.comm import (  # noqa: E501
    _moe_workspace as ws_mod,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.comm import (  # noqa: E501
    lamport_moe_combine as lamport_combine_mod,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.comm import (  # noqa: E501
    lamport_moe_dispatch as disp_mod,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.comm import (  # noqa: E501
    moe_combine as combine_mod,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.comm import (  # noqa: E501
    moe_dispatch as unified_disp_mod,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.comm._moe_workspace import (  # noqa: E501
    MoeCommHandle,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.gemm import (  # noqa: E501
    layer_norm_fp8_block_scale_linear as ln_fp8_mod,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.gemm import (  # noqa: E501
    mla_v_up_fp8_block_scale_linear as vup_fp8_mod,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.moe.moe_finalize import (  # noqa: E501
    HIDDEN as FINALIZE_HIDDEN,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.moe.moe_finalize import (  # noqa: E501
    TOPK as FINALIZE_TOPK,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.moe.moe_finalize import (  # noqa: E501
    moe_finalize,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.norm import (  # noqa: E501
    fused_add_rmsnorm_quantize as norm_mod,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention import (
    cute_dsl_radix_topk_decode as radix_mod,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention import (
    dsa_indexer_topk_decode as topk_mod,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention import (
    indexer_k_cache_gather_op as gather_op_mod,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_gvr_topk_prefill import (  # noqa: E501
    gvr_workspace,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_radix_topk_decode import (  # noqa: E501
    TOP_K,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.dspark import (
    draft_ops as draft_ops_mod,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.low_m_cublas_mm import (
    low_m_cublas_mm,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.runtime_hooks import (
    build_dep_runtime_hooks,
    build_tep_runtime_hooks,
    build_tp_runtime_hooks,
)

_IS_SM107 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)
_requires_sm107 = pytest.mark.skipif(not _IS_SM107, reason="requires VR200/SM107")


class _FakeEvent:
    def __init__(self, name: str, log: list[str]) -> None:
        self.name = name
        self._log = log

    def record(self, stream=None) -> None:
        sname = getattr(stream, "name", "main") if stream is not None else "main"
        self._log.append(f"{self.name}.record({sname})")


class _FakeStream:
    def __init__(self, name: str, log: list[str]) -> None:
        self.name = name
        self._log = log

    def wait_event(self, ev: _FakeEvent) -> None:
        self._log.append(f"{self.name}.wait({ev.name})")

    def wait_stream(self, other: "_FakeStream") -> None:
        self._log.append(f"{self.name}.wait_stream({other.name})")


@pytest.mark.cpu_only
def test_sparse_lamport_dispatch_contracts_and_tiled_reference(monkeypatch) -> None:
    """Verify SM107 sparse Lamport world gating, sparse dispatch/combine references, and guards."""
    # World=4 and world=8 with <=32 rows stay on dense broadcast; world=8 >32 rows uses sparse.
    assert not disp_mod._use_sparse_cute((64,) * 4, SimpleNamespace(world=4), 32)
    assert not disp_mod._use_sparse_cute((16,) * 8, SimpleNamespace(world=8), 16)
    assert not disp_mod._use_sparse_cute((32,) * 8, SimpleNamespace(world=8), 16)
    assert disp_mod._use_sparse_cute((33,) * 8, SimpleNamespace(world=8), 16)
    assert disp_mod._use_sparse_cute((1025, 512, 64, 0, 1, 1, 1, 1), SimpleNamespace(world=8), 16)

    # Reference replaces sentinel 0x8000 with 0x0000 and masks non-hit rows' ids to -1 when sparse.
    hidden, topk, world, local_experts = 256, 4, 8, 16
    per_rank = []
    counts = (34,) * world
    for r in range(world):
        codes = torch.full((34, hidden // 2), r + 1, dtype=torch.uint8)
        codes.view(torch.int16)[0, 0] = -32768
        scales = torch.full((34 * hidden // 16,), r + 10, dtype=torch.uint8)
        scales.view(torch.int16)[0] = -32768
        ids = torch.zeros((34, topk), dtype=torch.int32)
        ids[0] = torch.tensor([16, 17, 18, 19], dtype=torch.int32)
        ids[1:] = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
        weights = torch.full((34, topk), 0.25, dtype=torch.bfloat16)
        weights.view(torch.int16)[0, 0] = -32768
        per_rank.append((codes, scales, ids, weights))

    fake_ws = SimpleNamespace(
        rank=1, world=world, max_rows=512, region_words=512 * hidden + 32, ack_off=512 * hidden
    )
    sparse_ref = disp_mod.lamport_moe_dispatch.reference(
        per_rank, counts, fake_ws, local_experts=local_experts
    )
    assert int((sparse_ref[0].view(torch.int16) == -32768).sum().item()) == 0
    assert int((sparse_ref[1].view(torch.int16) == -32768).sum().item()) == 0
    assert int((sparse_ref[3].view(torch.int16) == -32768).sum().item()) == 0
    assert torch.equal(sparse_ref[2][0], torch.tensor([16, 17, 18, 19], dtype=torch.int32))
    assert torch.equal(sparse_ref[2][1], torch.tensor([-1, -1, -1, -1], dtype=torch.int32))

    # Passing local_experts=0 keeps dense reference routing without masking.
    dense_ref = disp_mod.lamport_moe_dispatch.reference(per_rank, counts, fake_ws, local_experts=0)
    assert torch.equal(dense_ref[2][1], torch.tensor([0, 1, 2, 3], dtype=torch.int32))

    # LamportMoeCombine.reference accepts sparse_ids/local_experts and masks non-hit remote peers.
    comb_counts = (2, 2)
    comb_ws = SimpleNamespace(rank=0, world=2, hidden=16, max_rows=8)
    p0 = torch.ones((4, 16), dtype=torch.bfloat16) * 2.0
    p1 = torch.ones((4, 16), dtype=torch.bfloat16) * 3.0
    shared = torch.ones((2, 16), dtype=torch.bfloat16) * 1.0
    sparse_ids = torch.tensor(
        [
            [0, 1, 2, 3],  # rank-0 row 0 hits rank 0 only (not rank 1)
            [0, 16, 2, 3],  # rank-0 row 1 hits both rank 0 and rank 1
            [0, 1, 2, 3],
            [16, 17, 18, 19],
        ],
        dtype=torch.int32,
    )
    sparse_out, _ = lamport_combine_mod.lamport_moe_combine.reference(
        [p0, p1],
        shared,
        None,
        None,
        1e-5,
        comb_counts,
        comb_ws,
        sparse_ids=sparse_ids,
        local_experts=16,
    )
    assert torch.equal(sparse_out[0], torch.full((16,), 3.0, dtype=torch.bfloat16))
    assert torch.equal(sparse_out[1], torch.full((16,), 6.0, dtype=torch.bfloat16))
    lamport_combine_mod.lamport_moe_combine.is_valid(
        p0,
        shared,
        None,
        None,
        1e-5,
        comb_counts,
        comb_ws,
        sparse_ids=sparse_ids,
        local_experts=16,
    )
    with pytest.raises(AssertionError, match="sparse_ids"):
        lamport_combine_mod.lamport_moe_combine.is_valid(
            p0,
            shared,
            None,
            None,
            1e-5,
            comb_counts,
            comb_ws,
            sparse_ids=sparse_ids.to(torch.int64),
            local_experts=16,
        )
    with pytest.raises(AssertionError, match="sparse_ids"):
        lamport_combine_mod.lamport_moe_combine.is_valid(
            p0,
            shared,
            None,
            None,
            1e-5,
            comb_counts,
            comb_ws,
            sparse_ids=None,
            local_experts=16,
        )

    # build_moe_comm_handle populates local_experts and moe_dispatch forwards it.
    monkeypatch.setattr(
        ws_mod,
        "build_moe_comm_workspace",
        lambda h, r, rk, w: SimpleNamespace(
            hidden=h,
            max_rows=r,
            rank=rk,
            world=w,
            buffer=torch.empty(0),
            region_words=r * h + 32,
            ack_off=r * h,
        ),
    )
    fake_mapping = SimpleNamespace(tp_group=list(range(8)), tp_rank=2)
    handle = ws_mod.build_moe_comm_handle(
        fake_mapping,
        hidden=6144,
        num_experts=128,
        top_k=4,
        max_num_tokens=512,
        one_shot_max_rows=512,
        a2a_world=4,
        dp_pg=None,
    )
    assert handle.local_experts == 16
    seen: list[int] = []
    monkeypatch.setattr(
        unified_disp_mod,
        "lamport_moe_dispatch",
        lambda c, s, i, w, counts_arg, ws, *, local_experts=0: (
            seen.append(local_experts) or (c, s, i, w)
        ),
    )
    dummy = torch.empty((1, 1))
    unified_disp_mod.moe_dispatch(dummy, dummy, dummy, dummy, (64,) * 8, handle)
    assert seen == [16]


@pytest.mark.cpu_only
def test_decode_sparse_combine_preserves_own_ids_under_sparse_dispatch(monkeypatch) -> None:
    """DecodeTarget._moe restores local rank's unmasked routing ids into combine sparse_ids."""
    target = M.DecodeTarget.__new__(M.DecodeTarget)
    events: list[str] = []
    main_s = _FakeStream("main", events)
    side_s = _FakeStream("side", events)
    target._codes_ready = SimpleNamespace(record=lambda: None, wait=lambda: None)
    target.core = SimpleNamespace(
        dp_rank=1,
        local_experts=16,
        eps=1e-5,
        _use_pdl=False,
        _side_stream=side_s,
        moe_comm=SimpleNamespace(one_shot_max_rows=512, a2a=None, tiled_lamport=False),
    )
    target._dense = lambda o, L: torch.zeros_like(o)

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: main_s)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: nullcontext())
    monkeypatch.setattr(
        M,
        "_own_codes",
        lambda m, o: (
            torch.zeros((2, 4), dtype=torch.uint8),
            torch.zeros(2, dtype=torch.uint8),
        ),
    )
    own_ids = torch.tensor([[16, 17, 18, 19], [0, 1, 2, 3]], dtype=torch.int32)
    own_wts = torch.full((2, 4), 0.25, dtype=torch.bfloat16)
    monkeypatch.setattr(M, "_own_routing", lambda core, m, o: (own_ids, own_wts))

    dispatched_ids = torch.tensor(
        [
            [-1, -1, -1, -1],
            [16, 17, 18, 19],
            [16, 17, 18, 19],
            [-1, -1, -1, -1],
        ],
        dtype=torch.int32,
    )
    monkeypatch.setattr(
        M,
        "moe_dispatch",
        lambda c, s, i, w, counts, comm: (
            torch.zeros((4, 4), dtype=torch.uint8),
            torch.zeros(4, dtype=torch.uint8),
            dispatched_ids,
            torch.zeros((4, 4), dtype=torch.bfloat16),
        ),
    )
    monkeypatch.setattr(M, "moe_combine_payload", lambda counts, comm: None)
    monkeypatch.setattr(
        M, "_routed_experts", lambda *args, **kwargs: torch.zeros((4, 8), dtype=torch.bfloat16)
    )
    captured_sparse_ids: list[torch.Tensor] = []

    def _fake_combine(
        routed, shared, res, norm_w, eps, counts, comm, *, sparse_ids=None, local_experts=0
    ):
        captured_sparse_ids.append(sparse_ids)
        return shared

    monkeypatch.setattr(M, "moe_combine", _fake_combine)
    o = torch.zeros((2, 8), dtype=torch.bfloat16)
    res = torch.zeros((2, 8), dtype=torch.bfloat16)
    L = SimpleNamespace(moe=SimpleNamespace(), next_norm=torch.ones(8, dtype=torch.bfloat16))
    target._moe(o, L, res, (2, 2))
    assert len(captured_sparse_ids) == 1
    got_ids = captured_sparse_ids[0]
    assert got_ids is not None
    assert torch.equal(got_ids[2:4], own_ids)
    assert torch.equal(dispatched_ids[3], torch.tensor([-1, -1, -1, -1], dtype=torch.int32))


@pytest.mark.cpu_only
def test_gvr_ragged_sm107_cluster_ladder_and_selector_dispatch() -> None:
    """Verify SM107 B=1..64 cluster ladder and selector dispatch routing."""
    # SM107 verify rows span B=1..64 (rows=4..256) and retain C=8 on >=192-SM devices.
    assert M._TOPK_VERIFY_ROWS == tuple(range(4, 257, 4))
    assert radix_mod.select_cluster_size(4, 1_048_576, 212) == 32
    assert radix_mod.select_cluster_size(8, 1_048_576, 212) == 16
    assert radix_mod.select_cluster_size(16, 1_048_576, 212) == 8
    assert radix_mod.select_cluster_size(256, 1_048_576, 212) == 8

    sel = topk_mod.CompiledDecodeTopkSelector(
        top_k=TOP_K,
        verify_compiled=object(),
        verify_columns=(20480, 1048584),
        verify_rows=tuple(range(4, 257, 4)),
        gvr_ragged_compiled=gvr_k.CompiledGvrRaggedTopk(
            launcher=object(), next_n=4, top_k=TOP_K, use_pdl=True, grid_ctas=212
        ),
        gvr_workspace=torch.empty(1, dtype=torch.int32),
        gvr_max_ctx_len=1048584,
        gvr_min_rows=16,
        gvr_use_pdl=True,
    )
    f32_8 = SimpleNamespace(dtype=torch.float32, shape=(8, 32768))
    f32_16 = SimpleNamespace(dtype=torch.float32, shape=(16, 32768))
    f32_64 = SimpleNamespace(dtype=torch.float32, shape=(64, 32768))
    f32_128 = SimpleNamespace(dtype=torch.float32, shape=(128, 32768))
    f32_132 = SimpleNamespace(dtype=torch.float32, shape=(132, 32768))
    bf16_64 = SimpleNamespace(dtype=torch.bfloat16, shape=(64, 32768))

    assert not topk_mod._uses_gvr_ragged(f32_8, 4, sel)
    assert topk_mod._uses_cluster_verify(f32_8, 4, sel)
    for t in (f32_16, f32_64, f32_128):
        assert topk_mod._uses_gvr_ragged(t, 4, sel)
        assert not topk_mod._uses_gvr_varlen(t, 4, sel)
    assert not topk_mod._uses_gvr_ragged(f32_132, 4, sel)
    assert topk_mod._uses_gvr_varlen(f32_132, 4, sel)
    assert not topk_mod._uses_gvr_ragged(bf16_64, 4, sel)
    assert not topk_mod._uses_gvr_varlen(bf16_64, 4, sel)


@pytest.mark.cpu_only
def test_green_ctx_sm107_calibration_fallback_and_overlap_lifecycle(monkeypatch) -> None:
    """Verify SM107 176/36 SM calibration, fallback on narrow GPUs, and event ordering."""
    assert M._PREFILL_GREEN_SHARED_SMS == 176
    assert M._PREFILL_GREEN_COSCHEDULED_SMS == 8
    assert 212 - M._PREFILL_GREEN_SHARED_SMS == 36
    assert M._PREFILL_SKIP_EMPTY_MAX_ROWS == 8192

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda dev: SimpleNamespace(multi_processor_count=128),
    )
    assert M._build_green_streams(0, 176) is None

    events: list[str] = []
    main_s = _FakeStream("main", events)
    comm_s = _FakeStream("comm_green", events)
    shared_s = _FakeStream("shared_green", events)
    target = M.PrefillTarget.__new__(M.PrefillTarget)
    target.core = SimpleNamespace(
        dp_rank=0,
        hidden=8,
        eps=1e-5,
        _use_pdl=False,
        _side_stream=_FakeStream("side", events),
        moe_comm=SimpleNamespace(
            one_shot_max_rows=512,
            a2a=object(),
            tiled_lamport=False,
            dp_group=[0, 1, 2, 3],
        ),
    )
    target._moe_fork = _FakeEvent("fork", events)
    target._moe_join = _FakeEvent("join", events)
    target._shared_join = _FakeEvent("shared_join", events)
    target._moe_done = _FakeEvent("done", events)
    target._comm_stream = comm_s
    target._shared_green_stream = shared_s
    target._shared_green_sms = 176

    routed_flags: list[tuple[bool, bool]] = []
    dg_sms_log: list[int] = []
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: main_s)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: nullcontext())
    monkeypatch.setattr(M._deep_gemm, "get_num_sms", lambda: 212, raising=False)
    monkeypatch.setattr(
        M._deep_gemm, "set_num_sms", lambda n: dg_sms_log.append(int(n)), raising=False
    )
    monkeypatch.setattr(M, "_own_expert_inputs", lambda core, m, o: (o, o, o, o))
    monkeypatch.setattr(M, "moe_dispatch", lambda *args: args[:4])
    monkeypatch.setattr(M, "moe_combine_payload", lambda counts, comm: None)
    monkeypatch.setattr(
        M,
        "_routed_experts",
        lambda core, m, g, out, use_triton_finalize=False, *, skip_empty=False, **kw: (
            routed_flags.append((use_triton_finalize, skip_empty)),
            torch.zeros((4, 8), dtype=torch.bfloat16),
        )[1],
    )
    monkeypatch.setattr(
        M,
        "a2a_moe_combine",
        lambda routed_all, a2a: (
            events.append("a2a_combine"),
            torch.full((4, 8), 5.0, dtype=torch.bfloat16),
        )[1],
    )
    target._dense = lambda o, L: (
        events.append("dense"),
        torch.full((4, 8), 3.0, dtype=torch.bfloat16),
    )[1]

    out = target._moe(
        torch.zeros((4, 8), dtype=torch.bfloat16),
        SimpleNamespace(moe=SimpleNamespace()),
        (4096, 4096, 4096, 4096),
    )
    assert torch.equal(out, torch.full((4, 8), 8.0, dtype=torch.bfloat16))
    assert routed_flags == [(True, True)]
    assert dg_sms_log == [176, 212]
    assert events == [
        "fork.record(main)",
        "comm_green.wait(fork)",
        "shared_green.wait(fork)",
        "a2a_combine",
        "join.record(comm_green)",
        "dense",
        "shared_join.record(shared_green)",
        "main.wait(join)",
        "main.wait(shared_join)",
        "done.record(main)",
        "comm_green.wait(done)",
        "shared_green.wait(done)",
    ]

    events.clear()
    routed_flags.clear()
    dg_sms_log.clear()
    target._shared_green_stream = None
    out2 = target._moe(
        torch.zeros((4, 8), dtype=torch.bfloat16),
        SimpleNamespace(moe=SimpleNamespace()),
        (16384, 4, 4, 4),
    )
    assert torch.equal(out2, torch.full((4, 8), 8.0, dtype=torch.bfloat16))
    assert routed_flags == [(False, False)]
    assert dg_sms_log == []
    assert events == [
        "fork.record(main)",
        "comm_green.wait(fork)",
        "a2a_combine",
        "join.record(comm_green)",
        "dense",
        "main.wait(join)",
        "done.record(main)",
        "comm_green.wait(done)",
    ]


@pytest.mark.cpu_only
def test_eager_dep_ctx_prompts_to_owners_contract() -> None:
    """prompts_to_owners arms only on eager attention-DP workers when perf_hooks=True."""
    mapping_adp = SimpleNamespace(local_rank=0, enable_attention_dp=True)
    mapping_non_adp = SimpleNamespace(local_rank=0, enable_attention_dp=False)

    assert (
        build_dep_runtime_hooks(
            mapping_adp, use_cuda_graph=False, perf_hooks=True
        ).prompts_to_owners
        is True
    )
    assert (
        build_dep_runtime_hooks(mapping_adp, use_cuda_graph=True, perf_hooks=True).prompts_to_owners
        is False
    )
    assert (
        build_dep_runtime_hooks(
            mapping_non_adp, use_cuda_graph=False, perf_hooks=True
        ).prompts_to_owners
        is False
    )
    assert (
        build_tp_runtime_hooks(
            mapping_non_adp, use_cuda_graph=False, perf_hooks=True
        ).prompts_to_owners
        is False
    )
    assert (
        build_tep_runtime_hooks(
            mapping_non_adp, use_cuda_graph=False, perf_hooks=True
        ).prompts_to_owners
        is False
    )


@pytest.mark.cpu_only
def test_dep_prologues_contracts_and_r128c4_scale_word_bijection(monkeypatch) -> None:
    """Verify SM107 Arch tags, R128c4 reference math, scale-word bijection, and prologue dispatch."""
    assert M.cublas_mm is low_m_cublas_mm
    assert silu_mod.silu_and_mul_fp8_quantize.ARCHS == frozenset({silu_mod.Arch.SM_107})
    for op in (
        norm_mod.fused_add_rmsnorm_fp8_fp4_quantize,
        norm_mod.fused_add_rmsnorm_fp8_quantize,
        norm_mod.fused_add_rmsnorm_bf16_fp8_quantize,
        norm_mod.add2_rmsnorm_fp8_quantize,
        vup_fp8_mod.v_up_fp8_quantize_into,
    ):
        assert op.ARCHS == frozenset({norm_mod.Arch.SM_107})

    for num_blocks in (48, 64):
        padded = 256
        seen: set[int] = set()
        for row in range(padded):
            for kb in range(num_blocks):
                word = (
                    (row // 128) * num_blocks * 128 + kb * 128 + (row % 32) * 4 + (row % 128) // 32
                )
                assert 0 <= word < padded * num_blocks
                assert word not in seen
                seen.add(word)
        assert len(seen) == padded * num_blocks

    x = torch.randn(5, 512, dtype=torch.bfloat16)
    c_silu, s_silu = silu_mod.silu_and_mul_fp8_quantize.reference(x)
    assert c_silu.shape == (5, 256) and c_silu.dtype == torch.float8_e4m3fn
    assert s_silu.shape == (128 * 256 // 32,) and s_silu.dtype == torch.uint8

    with pytest.raises(ValueError, match="256"):
        silu_mod.silu_and_mul_fp8_quantize.is_valid(torch.zeros(4, 128, dtype=torch.bfloat16))
    rx = torch.randn(4, 256, dtype=torch.bfloat16)
    rw = torch.ones(256, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="distinct buffers"):
        norm_mod.fused_add_rmsnorm_fp8_quantize.is_valid(rx, rx, rw, 1e-5)

    assert gather_k.TRITON_MIN_TOKENS == 49152
    called_backends: list[str] = []
    monkeypatch.setattr(gather_op_mod, "can_use_triton_kcache_gather", lambda *a, **kw: True)
    monkeypatch.setattr(
        gather_op_mod,
        "triton_indexer_k_cache_gather",
        lambda *a, **kw: (called_backends.append("triton"), (None, None))[1],
    )
    gather_op_mod.indexer_k_cache_gather_op(None, None, None, 0, 65536, 128)
    assert called_backends == ["triton"]

    ln_backends: list[str] = []
    monkeypatch.setattr(
        ln_fp8_mod,
        "layer_norm_fp8_quantize_r128c4",
        lambda *a, **kw: (ln_backends.append("r128c4"), (None, None))[1],
    )
    monkeypatch.setattr(
        ln_fp8_mod,
        "layer_norm_fp8_quantize_kernel",
        {(256,): (lambda *a, **kw: ln_backends.append("single_pass"))},
    )
    x_ln_large = torch.empty((216, 6144), dtype=torch.bfloat16)
    x_ln_small = torch.empty((64, 6144), dtype=torch.bfloat16)
    w_ln = torch.empty(6144, dtype=torch.bfloat16)
    b_ln = torch.empty(6144, dtype=torch.bfloat16)
    ln_fp8_mod.layer_norm_fp8_quantize(x_ln_large, w_ln, b_ln, 1e-6)
    ln_fp8_mod.layer_norm_fp8_quantize(x_ln_small, w_ln, b_ln, 1e-6)
    assert ln_backends == ["r128c4", "single_pass"]


@pytest.mark.cpu_only
def test_prefill_single_stream_non_a2a_indexer_order_and_combine_inplace(monkeypatch) -> None:
    """Non-A2A PrefillTarget._moe runs single-stream, _indexer precedes q_buf, combine is inplace."""

    class _NoRecordStreamTensor(torch.Tensor):
        def record_stream(self, stream) -> None:
            raise AssertionError(f"record_stream must not be called: {stream}")

    class _NoSideStreamCore:
        eps = 1e-5
        _use_pdl = False
        moe_comm = SimpleNamespace(one_shot_max_rows=512, a2a=None, tiled_lamport=False)

        @property
        def _side_stream(self):
            raise AssertionError("non-A2A PrefillTarget._moe must not touch _side_stream")

    def _forbid(*args, **kwargs):
        raise AssertionError("non-A2A PrefillTarget._moe must not switch CUDA streams")

    monkeypatch.setattr(torch.cuda, "stream", _forbid)
    monkeypatch.setattr(torch.cuda, "current_stream", _forbid)

    calls: list[str] = []
    target = M.PrefillTarget.__new__(M.PrefillTarget)
    target.core = _NoSideStreamCore()

    o = torch.ones((4, 8), dtype=torch.bfloat16).as_subclass(_NoRecordStreamTensor)
    shared_out = torch.full((4, 8), 3.0, dtype=torch.bfloat16).as_subclass(_NoRecordStreamTensor)
    routed_out = torch.full((4, 8), 5.0, dtype=torch.bfloat16)

    target._dense = lambda inp, L: (calls.append("dense"), shared_out)[1]
    monkeypatch.setattr(
        M, "_own_expert_inputs", lambda core, m, inp: (calls.append("own"), (inp,))[1]
    )
    monkeypatch.setattr(M, "moe_dispatch", lambda *a: (calls.append("dispatch"), ("g",))[1])
    monkeypatch.setattr(M, "moe_combine_payload", lambda counts, comm: None)
    monkeypatch.setattr(
        M, "_routed_experts", lambda *a, **kw: (calls.append("routed"), routed_out)[1]
    )
    monkeypatch.setattr(
        M, "moe_combine", lambda r, sh, *a, **kw: (calls.append("combine"), r + sh)[1]
    )

    out = target._moe(o, SimpleNamespace(moe=object(), next_norm=object()), (4, 4, 4, 4))
    assert calls == ["dense", "own", "dispatch", "routed", "combine"]
    assert torch.equal(out, torch.full((4, 8), 8.0, dtype=torch.bfloat16))

    attn_events: list[str] = []
    attn_target = M.PrefillTarget.__new__(M.PrefillTarget)
    attn_target.core = SimpleNamespace(
        heads=64,
        qk_dim=128,
        nope=64,
        v_dim=128,
        kv_lora=512,
        lat_dim=576,
        ctx_workspace_rows=16,
    )
    rows = 2
    q_size = rows * M._FLASH_MLA_HEADS * 576
    ws_size = 16 * 576
    real_empty = torch.empty

    def spy_empty(*args, **kwargs):
        if args and args[0] == [q_size + ws_size]:
            attn_events.append("q_buf")
        return real_empty(*args, **kwargs)

    attn_target._indexer = lambda *a, **kw: attn_events.append("indexer")
    attn_target._linear_fp8 = lambda x, w, ws: torch.zeros(
        (x.shape[0], 64 * 128), dtype=torch.bfloat16
    )
    attn_target._attn_ctx = lambda *a, **kw: attn_events.append("attn_ctx")
    monkeypatch.setattr(torch, "empty", spy_empty)
    monkeypatch.setattr(M, "ssmax_scaling_fused_q", lambda *a, **kw: None)
    monkeypatch.setattr(M, "bmm_out", lambda *a, **kw: None)

    L_attn = SimpleNamespace(
        index=0,
        indexer=object(),
        wq=None,
        wq_s=None,
        ssmax_s=None,
        ssmax_b=None,
        rope=True,
        nope=64,
        k_b=None,
        owner=False,
        kv_source=0,
    )
    attn_out = attn_target._attention(
        {},
        L_attn,
        torch.zeros((rows, 8), dtype=torch.bfloat16),
        torch.arange(rows, dtype=torch.int32),
        torch.zeros(rows, dtype=torch.int32),
        torch.zeros((rows, 4), dtype=torch.int32),
        SimpleNamespace(nope_lat=None, sched=None),
        SimpleNamespace(groups=[]),
        tc=rows,
        skip_ctx=False,
        skip_gen=True,
    )
    assert attn_events == ["indexer", "q_buf", "attn_ctx"]
    assert attn_out.shape == (rows, 64 * 128)

    monkeypatch.setattr(combine_mod, "use_one_shot", lambda counts, comm: False)
    for use_a2a in (True, False):
        routed_src = torch.tensor([[1.0, -2.0], [3.5, 4.0]], dtype=torch.bfloat16)
        routed_copy = routed_src.clone()
        shared_in = torch.tensor([[0.5, 1.5], [-1.0, 2.0]], dtype=torch.bfloat16)
        expected = routed_src + shared_in
        if use_a2a:
            monkeypatch.setattr(combine_mod, "a2a_moe_combine", lambda partial, a2a: routed_copy)
        else:
            monkeypatch.setattr(
                combine_mod, "reducescatter", lambda partial, sizes, group, pg: routed_copy
            )
        comm = MoeCommHandle(
            lamport=None,
            a2a=object() if use_a2a else None,
            dp_group=[0, 1, 2, 3],
            dp_pg=None,
            hidden=2,
            one_shot_max_rows=1,
        )
        res = combine_mod.moe_combine(
            torch.zeros((8, 2), dtype=torch.bfloat16),
            shared_in,
            None,
            None,
            1e-5,
            (2, 2, 2, 2),
            comm,
        )
        assert res.data_ptr() == routed_copy.data_ptr()
        assert torch.equal(res, expected)


@pytest.mark.cpu_only
def test_rope_identity_reclaim_and_markov_softcap_contracts() -> None:
    """Verify 0/1-row identity rotary table reclaim, DraftModel softcap, and widen tile sizing."""
    cfg = SimpleNamespace(
        qk_rope_head_dim=64,
        rope_parameters={
            "rope_theta": 10000.0,
            "factor": 1.0,
            "original_max_position_embeddings": 4096,
        },
    )
    alpha = torch.zeros(32, dtype=torch.float32)
    t_zero = common_mod._rope_tables(
        cfg, alpha, 16, torch.bfloat16, torch.device("cpu"), identity_rows=0
    )
    assert t_zero.identity is None and t_zero.indexer.shape == (16, 64)
    t_one = common_mod._rope_tables(
        cfg, alpha, 16, torch.bfloat16, torch.device("cpu"), identity_rows=1
    )
    assert t_one.identity.shape == (1, 64)
    assert torch.equal(t_one.identity[0, :32], torch.ones(32))
    assert torch.equal(t_one.identity[0, 32:], torch.zeros(32))

    assert M.DraftModel._supports_raw_greedy_markov is True
    base_bf16 = torch.randn(2, 64, dtype=torch.bfloat16) * 8.0
    bias_bf16 = torch.randn(2, 64, dtype=torch.bfloat16)
    ref_out = torch.empty((2, 64), dtype=torch.float32)
    tok = draft_ops_mod.triton_markov_logits.reference(base_bf16, bias_bf16, ref_out, softcap=30.0)
    expected = torch.tanh(base_bf16.float() / 30.0) * 30.0 + bias_bf16
    assert torch.equal(ref_out, expected)
    assert torch.equal(tok, expected.argmax(dim=-1))
    with pytest.raises(ValueError, match="softcap"):
        draft_ops_mod.triton_markov_logits.is_valid(base_bf16, bias_bf16, None, softcap=0.0)

    draft_inst = object.__new__(draft_mod.DraftModel)
    draft_inst._runtime_position_ceiling = 16
    draft_inst._rope = None
    draft_inst._shell = SimpleNamespace(
        model=SimpleNamespace(
            rope_rows=16,
            rope_dim=64,
            model_config=SimpleNamespace(pretrained_config=cfg),
            w={"draft_final_norm": torch.empty(1, dtype=torch.bfloat16)},
        )
    )
    draft_inst._ensure_rope()
    assert draft_inst._rope.identity is None


@pytest.mark.cpu_only
def test_decode_warmup_flush_triggers_only_when_not_capturing_and_above_threshold(
    monkeypatch,
) -> None:
    """Eager warmup flush fires iff not capturing, offloaded, and reserved-alloc > 512 MiB."""
    empty_cache_calls: list[int] = []
    mem_state = {"reserved": 2 << 30, "allocated": 1 << 30, "capturing": False}

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: mem_state["capturing"])
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d=None: mem_state["reserved"])
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d=None: mem_state["allocated"])
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_cache_calls.append(1))
    monkeypatch.setattr(M, "get_mla_metadata", lambda: (None,))
    monkeypatch.setattr(M, "flashinfer_rmsnorm", lambda x, _w, _e: x)
    monkeypatch.setattr(M, "_rank_counts", lambda _c, _s, r: (r,))
    monkeypatch.setattr(M, "_selection_lengths", lambda kl, q, k: kl)

    class _FakeDev:
        type = "cuda"

    class _FakeTensor:
        shape = (4, 16)
        dtype = torch.bfloat16
        device = _FakeDev()

        def clone(self):
            return self

    core = SimpleNamespace(
        _offloaded_layers=frozenset({17}),
        _offload_max_group_size=3,
        _derived_for=SimpleNamespace(_ml4_verify_tokens=4),
        idx_topk=16,
        lat_dim=16,
        eps=1e-6,
    )
    dec = object.__new__(M.DecodeTarget)
    dec.core = core
    dec._contract_pending = False
    dec._layers = []
    dec._embed = None
    dec._norm0 = None
    dec.step_args = lambda _md: {
        "num_seqs": 1,
        "num_tokens": 4,
        "skip_gen": True,
        "req_idx_per_token": torch.zeros(4, dtype=torch.int32),
        "topk_indices_buffer": torch.zeros((4, 16), dtype=torch.int32),
        "kv_lens_cuda": torch.tensor([64], dtype=torch.int32),
    }

    real_zeros = torch.zeros
    real_ones = torch.ones
    monkeypatch.setattr(
        torch, "empty", lambda shape, **kw: real_zeros(shape, dtype=kw.get("dtype", torch.int32))
    )
    monkeypatch.setattr(
        torch,
        "full",
        lambda shape, val, **kw: real_zeros(shape, dtype=kw.get("dtype", torch.int32)),
    )
    monkeypatch.setattr(
        torch, "arange", lambda n, **kw: real_zeros(n, dtype=kw.get("dtype", torch.int32))
    )
    monkeypatch.setattr(
        torch, "zeros", lambda shape, **kw: real_ones(shape, dtype=kw.get("dtype", torch.bfloat16))
    )

    pos = torch.arange(4, dtype=torch.int32)
    h = _FakeTensor()

    dec.forward(SimpleNamespace(), inputs_embeds=h, position_ids=pos)
    assert len(empty_cache_calls) == 1

    mem_state["capturing"] = True
    dec.forward(SimpleNamespace(), inputs_embeds=h, position_ids=pos)
    assert len(empty_cache_calls) == 1

    mem_state["capturing"] = False
    mem_state["reserved"] = (1 << 30) + (256 << 20)
    dec.forward(SimpleNamespace(), inputs_embeds=h, position_ids=pos)
    assert len(empty_cache_calls) == 1


def _assert_fp32_topk_index_set_matches(
    logits: torch.Tensor, kv_lens: torch.Tensor, got: torch.Tensor, ref: torch.Tensor
) -> None:
    rows = logits.shape[0]
    for r in range(rows):
        n_r = max(0, int(kv_lens[r // 4].item()) - 3 + (r % 4))
        valid = min(TOP_K, n_r)
        got_row = got[r]
        ref_row = ref[r]
        if valid < TOP_K:
            assert bool((got_row[valid:] == -1).all()), f"row {r}: tail not -1"
        if valid > 0:
            got_ids = got_row[:valid]
            assert bool(((got_ids >= 0) & (got_ids < n_r)).all()), f"row {r}: index out of range"
            assert got_ids.unique().numel() == valid, f"row {r}: duplicate winner indices"
            got_scores = logits[r, got_ids.long()].sort(descending=True).values
            if n_r <= TOP_K:
                ref_scores = logits[r, :n_r].sort(descending=True).values
            else:
                ref_ids = ref_row[:valid]
                assert bool(((ref_ids >= 0) & (ref_ids < n_r)).all()), (
                    f"row {r}: ref index out of range"
                )
                ref_scores = logits[r, ref_ids.long()].sort(descending=True).values
            assert torch.equal(got_scores, ref_scores), f"row {r}: exact FP32 score set mismatch"


@_requires_sm107
def test_sm107_gpu_ragged_gvr_parity_and_ties() -> None:
    """SM107 GPU parity for ragged split-K GVR TopK across rows, stragglers, ties, and +/-inf."""
    dev = torch.cuda.current_device()
    sm_count = torch.cuda.get_device_properties(dev).multi_processor_count
    width = 131072
    stride = ((width + 255) // 256) * 256
    ws = gvr_workspace(torch.device("cuda", dev))
    verify_rows = tuple(range(4, 145, 4))
    sel_gvr = topk_mod.build_decode_topk_selector(
        dev,
        width,
        TOP_K,
        sm_count=sm_count,
        use_pdl=True,
        verify_columns=(20480, 1048584),
        verify_rows=verify_rows,
        gvr_workspace=ws,
    )
    sel_ref = topk_mod.build_decode_topk_selector(
        dev,
        width,
        TOP_K,
        sm_count=sm_count,
        use_pdl=True,
        verify_columns=(20480, 1048584),
        verify_rows=verify_rows,
        gvr_workspace=None,
    )
    assert sel_gvr.gvr_ragged_compiled is not None

    gen = torch.Generator(device="cuda").manual_seed(1078)
    aux_idx = torch.empty((144, 2048 * 16), dtype=torch.int32, device="cuda")
    aux_val = torch.empty((144, 2048 * 16), dtype=torch.float32, device="cuda")

    cases = (
        (16, [width, 4096, 2048, 3]),
        (32, [width, 98304] + [4096] * 5 + [3]),
        (64, [width] + [6144] * 14 + [2049]),
        (128, [width, 100000, 2049, 2048] + [8192] * 28),
        (136, [width, 6144, 6144, 1024] + [6144] * 30),
    )
    for rows, kv_list in cases:
        raw = torch.randn((rows, stride), dtype=torch.float32, device="cuda", generator=gen)
        logits = raw[:, :width]
        logits[0, :3000] = 1.5
        if rows >= 16:
            logits[4, :8] = float("-inf")
            logits[5, :8] = float("inf")
            logits[8, :8] = float("inf")
            logits[12, :16] = 1e-40
        kv_lens = torch.tensor(kv_list, dtype=torch.int32, device="cuda")
        out_gvr = torch.full((rows, TOP_K), -99, dtype=torch.int32, device="cuda")
        out_ref = torch.full((rows, TOP_K), -99, dtype=torch.int32, device="cuda")
        topk_mod.dsa_indexer_topk_decode(
            logits, kv_lens, out_ref, 4, aux_idx[:rows], aux_val[:rows], selector=sel_ref
        )
        topk_mod.dsa_indexer_topk_decode(
            logits, kv_lens, out_gvr, 4, aux_idx[:rows], aux_val[:rows], selector=sel_gvr
        )
        _assert_fp32_topk_index_set_matches(logits, kv_lens, out_gvr, out_ref)
        assert int(ws[:512].count_nonzero().item()) == 0


@_requires_sm107
def test_sm107_gpu_green_ctx_split_and_skip_empty_finalize() -> None:
    """SM107 GPU check for Green Context SM split (176/36) and skip_empty finalize parity."""
    dev = torch.cuda.current_device()
    sm_count = torch.cuda.get_device_properties(dev).multi_processor_count
    green = M._build_green_streams(dev, M._PREFILL_GREEN_SHARED_SMS)
    if green is not None:
        shared_s, comm_s, actual_shared, actual_comm, handles = green
        assert actual_shared >= 2 and actual_comm >= M._PREFILL_GREEN_MIN_COMM_SMS
        assert actual_shared + actual_comm == sm_count
        a = torch.ones((256, 256), dtype=torch.bfloat16, device="cuda")
        with torch.cuda.stream(shared_s):
            b = a + 1.0
        with torch.cuda.stream(comm_s):
            c = a + 2.0
        torch.cuda.synchronize()
        assert float(b[0, 0]) == 2.0 and float(c[0, 0]) == 3.0
        assert len(handles) == 2

    rows = 4096
    g = torch.Generator(device="cuda").manual_seed(8080)
    ids = torch.argsort(torch.rand(rows, 128, generator=g, device="cuda"), dim=1)[:, :FINALIZE_TOPK]
    ids[: rows // 2] = torch.arange(32, 32 + FINALIZE_TOPK, device="cuda")
    inside = ids < 16
    idx = torch.full((rows, FINALIZE_TOPK), -1, dtype=torch.int32, device="cuda")
    slots = int(inside.sum())
    idx[inside] = torch.randperm(slots, generator=g, device="cuda").to(torch.int32)
    permuted = (torch.randn(slots + 64, FINALIZE_HIDDEN, generator=g, device="cuda") * 2).to(
        torch.bfloat16
    )
    weights = torch.softmax(torch.randn(rows, FINALIZE_TOPK, generator=g, device="cuda"), dim=1).to(
        torch.bfloat16
    )
    sentinel_val = 77.0
    out = torch.full((rows, FINALIZE_HIDDEN), sentinel_val, dtype=torch.bfloat16, device="cuda")
    out_init = out.clone()
    moe_finalize(permuted, idx, weights, out, skip_empty=True)
    ref = moe_finalize.reference(permuted, idx, weights, out_init, skip_empty=True)
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
    empty = (idx < 0).all(dim=1)
    assert bool(empty.any()) and bool((out[empty] == sentinel_val).all())


@_requires_sm107
def test_sm107_gpu_prologues_and_markov_softcap_parity() -> None:
    """SM107 GPU parity for R128c4 LayerNorm/V-up prologues and Markov BF16 softcap."""
    gen = torch.Generator(device="cuda").manual_seed(82026)

    for rows in (64, 256):
        x = (torch.randn(rows, 6144, device="cuda", generator=gen) * 1.2).to(torch.bfloat16)
        w = (1.0 + 0.05 * torch.randn(6144, device="cuda", generator=gen)).to(torch.bfloat16)
        b = (0.03 * torch.randn(6144, device="cuda", generator=gen)).to(torch.bfloat16)
        c_got, s_got = dg_k.layer_norm_fp8_quantize_r128c4(x, w, b, 1e-6)
        ln_ref = torch.nn.functional.layer_norm(x.float(), (6144,), w.float(), b.float(), 1e-6).to(
            torch.bfloat16
        )
        c_ref, s_ref = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(
            ln_ref, use_r128c4_layout=True
        )
        assert c_got.shape == c_ref.shape and s_got.shape == s_ref.shape
        assert (c_got.view(torch.uint8) != c_ref.view(torch.uint8)).float().mean().item() < 1e-3

    rows, heads, kv, v_dim = 160, 64, 512, 128
    lat = (torch.randn(rows, heads, kv, device="cuda", generator=gen) * 0.5).to(torch.bfloat16)
    v_b_t = torch.transpose(
        (torch.randn(heads, v_dim, kv, device="cuda", generator=gen) * 0.05).to(torch.bfloat16),
        1,
        2,
    )
    padded = (rows + 127) // 128 * 128
    codes_split = torch.empty((rows, heads * v_dim), dtype=torch.float8_e4m3fn, device="cuda")
    scale_split = torch.empty((padded * heads * v_dim // 32,), dtype=torch.uint8, device="cuda")
    vup_fp8_mod.v_up_fp8_quantize_into(lat[:64], v_b_t, codes_split, scale_split, 0, 64)
    vup_fp8_mod.v_up_fp8_quantize_into(lat[64:], v_b_t, codes_split, scale_split, 64, padded)
    codes_whole, scale_whole = dg_k.v_up_fp8_quantize_r128c4(lat, v_b_t)
    assert torch.equal(codes_split.view(torch.uint8), codes_whole.view(torch.uint8))
    assert torch.equal(scale_split, scale_whole)

    base_bf16 = (torch.randn(4, 204800, device="cuda", generator=gen) * 8.0).to(torch.bfloat16)
    bias_bf16 = (torch.randn(4, 204800, device="cuda", generator=gen) * 0.5).to(torch.bfloat16)
    capped = widen_mod.triton_widen_softcap(base_bf16, 30.0)
    ref_out = torch.empty_like(capped)
    got_out = torch.empty_like(capped)
    ref_tok = draft_ops_mod.triton_markov_logits(capped, bias_bf16, ref_out)
    got_tok = draft_ops_mod.triton_markov_logits(base_bf16, bias_bf16, got_out, softcap=30.0)
    got_tok_greedy = draft_ops_mod.triton_markov_logits(base_bf16, bias_bf16, None, softcap=30.0)
    assert torch.equal(got_out, ref_out)
    assert torch.equal(got_tok, ref_tok) and torch.equal(got_tok_greedy, ref_tok)
