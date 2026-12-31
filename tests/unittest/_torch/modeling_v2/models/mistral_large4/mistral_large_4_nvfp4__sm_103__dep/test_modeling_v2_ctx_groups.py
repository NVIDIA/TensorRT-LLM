# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host and SM103 GPU tests for the sm_103 dep target's context request grouping (`_ctx_workspace`,
`_attn_ctx`, and group-wise V up-projection)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep import (  # noqa: E501
    modeling as M,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep.ops.comm._moe_workspace import (  # noqa: E501
    MoeCommHandle,
    use_one_shot,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep.ops.gemm.mla_v_up_fp8_block_scale_linear import (  # noqa: E501
    v_up_fp8_quantize,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.convert_req_index_to_global import (  # noqa: E501
    convert_req_index_to_global,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.flash_mla_sparse_decode import (  # noqa: E501
    flash_mla_sparse_decode,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.flash_mla_sparse_prefill import (  # noqa: E501
    flash_mla_sparse_prefill,
)
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.flash_mla import get_mla_metadata

_LAYERS, _TPB, _TOPK, _HEADS = 72, 32, 2048, 64
_LAT_DIM, _NOPE, _TILE, _ROW_BYTES = 576, 512, 128, 656
_SHARED = 35
_SOURCES = [_SHARED if i >= 39 and i % 4 == 3 else i for i in range(_LAYERS)]
_OWNERS = [i for i in range(_LAYERS) if _SOURCES[i] == i]
_WRITTEN = (1, 35, 36)
_RUN = (1, 35, 36, 39)
_SUB = M._CTX_DECODE_ROWS
_HELD, _BLOCKS, _TABLE, _SCALE, _SEED = 8192, 1200, (16, 1024), 128**-0.5, 1077
_AGREE, _FP32_BAND, _SAMPLED = 1e-3, 1e-2, 128


def _cumsum(lens, dev=None) -> torch.Tensor:
    return torch.tensor([0, *lens], dtype=torch.int64, device=dev).cumsum(0)


def _host_step(contexts) -> dict:
    new = [n for _, n in contexts]
    kv = [c + n for c, n in contexts]
    return dict(
        num_contexts=len(contexts),
        num_ctx_tokens=sum(new),
        num_tokens=sum(new),
        ctx_cached_tokens=sum(c for c, _ in contexts),
        cu_ctx_kv=_cumsum(kv),
        host_cu_ctx_new=_cumsum(new).tolist(),
        host_cu_ctx_kv=_cumsum(kv).tolist(),
        skip_ctx=False,
        latent_pool=None,
        latent_kv=None,
        block_table=None,
        tokens_per_block=_TPB,
    )


def _target(held: int):
    target = M.PrefillTarget.__new__(M.PrefillTarget)
    target._ws_profiled = True
    target.core = SimpleNamespace(
        heads=_HEADS,
        kv_lora=_NOPE,
        v_dim=128,
        lat_dim=_LAT_DIM,
        ctx_workspace_rows=held,
        softmax_scale=_SCALE,
        idx_topk=_TOPK,
        _stride_factor=len(_OWNERS) * _TPB,
        _pool_row=[_OWNERS.index(_SOURCES[i]) for i in range(_LAYERS)],
        _use_pdl=True,
    )
    return target


@pytest.mark.cpu_only
def test_groups_by_request_kv_and_workspace_rows(monkeypatch) -> None:
    """Host grouping into workspace/decode groups and workspace row sizing up to max_seq_len."""
    monkeypatch.setattr(M, "get_mla_metadata", lambda: (None, None))
    cases = [
        ([(7, 3), (0, 6)], [((0, 9), "workspace", 16)]),
        ([(20, 5), (10, 5)], [((0, 10), "workspace", 40)]),
        ([(31, 10)], [((0, 10), "decode", [(0, 10)])]),
        ([(10, 5), (10, 5), (10, 5)], [((0, 10), "workspace", 30), ((10, 15), "workspace", 15)]),
        (
            [(5, 5), (31, 10), (35, 6), (5, 5)],
            [
                ((0, 5), "workspace", 10),
                ((5, 21), "decode", [(0, 16)]),
                ((21, 26), "workspace", 10),
            ],
        ),
    ]
    for contexts, expected in cases:
        step = _host_step(contexts)
        ctx = _target(40)._ctx_workspace(step, step["num_ctx_tokens"], torch.device("cpu"))
        assert [g.rows for g in ctx.groups] == [rows for rows, _, _ in expected]
        for g, (_, kind, shape) in zip(ctx.groups, expected):
            if kind == "decode":
                assert g.n_kv is None and g.sub_batches == shape
            else:
                assert g.n_kv == shape

    for (cp, cr), tokens, reqs, max_seq, rows in (
        ((False, False), 32768, 16, 32768, 32768),
        ((True, True), 32768, 16, 32768, 1 << 19),
        ((True, True), 16384, 32, 600000, 600000),
        ((True, True), 16384, 32, 1048576, 1 << 20),
        ((True, False), 16384, 32, 2097152, 1 << 20),
    ):
        md = SimpleNamespace(
            runtime_features=SimpleNamespace(chunked_prefill=cp, cache_reuse=cr),
            max_num_tokens=tokens,
            max_num_requests=reqs,
            max_seq_len=max_seq,
        )
        assert M._ctx_workspace_rows(md) == rows


@pytest.mark.cpu_only
def test_small_ctx_bypass_shared_keep_ix_plan_and_one_shot_routing(monkeypatch) -> None:
    """Host checks for 64H DEP small-delta bypass, shared keep budget, un-capped tiles, and MoE routing."""
    monkeypatch.setattr(M, "get_mla_metadata", lambda: (None, None))
    assert M._small_ctx_decode_threshold(32768) == 0
    assert M._small_ctx_decode_threshold(65536) == 0
    assert M._small_ctx_decode_threshold(131072) == 0
    assert M._small_ctx_decode_threshold(200000) == 215
    assert M._small_ctx_decode_threshold(322000) == 596
    assert M._small_ctx_decode_threshold(330000) == 621
    assert M._small_ctx_decode_threshold(524288) == 1024
    assert M._small_ctx_decode_threshold(1048576) == 1024

    room = 1 << 20
    # Single small-delta 330K context -> decode bypass with zero workspace allocation.
    step_small = _host_step([(329740, 260)])
    ctx_small = _target(room)._ctx_workspace(step_small, 260, torch.device("cpu"))
    assert len(ctx_small.groups) == 1 and ctx_small.groups[0].n_kv is None
    assert ctx_small.ws_rows_needed == 0 and not ctx_small.can_keep_shared

    # Large-delta 330K context -> workspace group with layer-35 shared caching enabled.
    step_large = _host_step([(328076, 1924)])
    ctx_large = _target(room)._ctx_workspace(step_large, 1924, torch.device("cpu"))
    assert len(ctx_large.groups) == 1 and ctx_large.groups[0].n_kv == 330000
    assert ctx_large.ws_rows_needed == 330000 and ctx_large.can_keep_shared

    # Mixed large-delta + small-delta -> workspace for first, decode bypass for second.
    step_mix = _host_step([(100000, 500), (200000, 64)])
    ctx_mix = _target(room)._ctx_workspace(step_mix, 564, torch.device("cpu"))
    assert [(g.rows, g.n_kv is None) for g in ctx_mix.groups] == [
        ((0, 500), False),
        ((500, 564), True),
    ]
    assert ctx_mix.ws_rows_needed == 100500 and ctx_mix.can_keep_shared

    # >room//2 workspace KV disables layer-35 shared caching to keep peak HBM bounded.
    step_big = _host_step([(600000, 2000)])
    t_ws = _target(room)
    ctx_big = t_ws._ctx_workspace(step_big, 2000, torch.device("cpu"))
    assert (
        ctx_big.ws_rows_needed == 602000
        and ctx_big.ws_cap == 602000
        and not ctx_big.can_keep_shared
    )
    # KV cache estimation reserves the full ctx_workspace_rows even after _ws_profiled is True.
    ctx_est = t_ws._ctx_workspace(step_big, 2000, torch.device("cpu"), estimating=True)
    assert ctx_est.ws_rows_needed == 602000 and ctx_est.ws_cap == room

    # Prefill indexer tiling respects the 256 MiB ceiling (1 << 26).
    sched_calls = []
    monkeypatch.setattr(
        M,
        "mqa_logits_schedule",
        lambda ks, ke, n_k, heads: sched_calls.append((int(ks.numel()), n_k, heads)) or "sched",
    )
    t_ix = M.PrefillTarget.__new__(M.PrefillTarget)
    t_ix.core = SimpleNamespace(
        _max_ctx_len=1048576,
        prefill_logits_budget=M._prefill_logits_budget(16384, 1048576),
    )
    assert t_ix.core.prefill_logits_budget == 1 << 26
    tc = 1000
    ix_step = dict(
        indexer_prefill_chunks=None,
        num_ctx_kv_tokens=330000,
        cu_seqlen_ks=torch.zeros(tc, dtype=torch.int32),
        cu_seqlen_ke=torch.full((tc,), 330000, dtype=torch.int32),
        host_cu_ctx_new=[0, tc],
        host_cu_ctx_kv=[0, 330000],
    )
    plan = t_ix._ix_plan(ix_step, tc, 32)
    assert [(lo, hi) for lo, hi, *_ in plan[0].tiles] == [
        (0, 203),
        (203, 406),
        (406, 609),
        (609, 812),
        (812, 1000),
    ]
    assert sched_calls == [
        (203, 330000, 32),
        (203, 330000, 32),
        (203, 330000, 32),
        (203, 330000, 32),
        (188, 330000, 32),
    ]
    for n_k_big, max_tile, expected_tile in (
        (330000, 203, 152),
        (524288, 128, 128),
        (1048576, 64, 64),
    ):
        sched_calls.clear()
        big_tc = max_tile + 17
        big_step = dict(
            indexer_prefill_chunks=None,
            num_ctx_kv_tokens=n_k_big,
            cu_seqlen_ks=torch.zeros(big_tc, dtype=torch.int32),
            cu_seqlen_ke=torch.full((big_tc,), n_k_big, dtype=torch.int32),
            host_cu_ctx_new=[0, big_tc],
            host_cu_ctx_kv=[0, n_k_big],
        )
        big_plan = t_ix._ix_plan(big_step, big_tc, 32)
        assert [(lo, hi) for lo, hi, *_ in big_plan[0].tiles] == [
            (0, expected_tile),
            (expected_tile, big_tc),
        ]
        assert sched_calls == [(expected_tile, n_k_big, 32), (big_tc - expected_tile, n_k_big, 32)]

    # One-shot Lamport vs A2A / NCCL crossover.
    comm_dep4 = MoeCommHandle(
        lamport=None,
        a2a=object(),
        dp_group=[0, 1, 2, 3],
        dp_pg=None,
        hidden=6144,
        one_shot_max_rows=1024,
    )
    comm_dep8 = MoeCommHandle(
        lamport=None,
        a2a=None,
        dp_group=list(range(8)),
        dp_pg=None,
        hidden=6144,
        one_shot_max_rows=1024,
    )
    assert use_one_shot((1024, 36, 36, 36), comm_dep4)
    assert use_one_shot((768, 768, 768, 768), comm_dep4)
    assert not use_one_shot((1024, 1024, 1024, 1024), comm_dep4)
    assert not use_one_shot((1536, 36, 36, 36), comm_dep4)
    assert use_one_shot((1024,) * 8, comm_dep8)
    assert not use_one_shot((1025, 1, 1, 1, 1, 1, 1, 1), comm_dep8)

    # Tiled Lamport EP4 routes all step sizes through Lamport and keeps A2A lazy.
    comm_dep4_tiled = MoeCommHandle(
        lamport=None,
        a2a=None,
        dp_group=[0, 1, 2, 3],
        dp_pg=None,
        hidden=6144,
        one_shot_max_rows=2048,
        tiled_lamport=True,
    )
    assert use_one_shot((16384,) * 4, comm_dep4_tiled)
    assert use_one_shot((16384, 36, 36, 36), comm_dep4_tiled)
    assert use_one_shot((2049, 2048, 1024, 1), comm_dep4_tiled)
    assert M._EXPERT_CALL_TOKENS == {4: 131072, 8: 32768, 16: 32768}
    assert M._EXPERT_CALL_TOKENS_CHUNKED == {4: 32768, 8: 32768, 16: 32768}
    assert M._ULTRA_EXPERT_CALL_TOKENS == {4: 131072, 8: 65536, 16: 131072}
    assert M._ULTRA_EXPERT_CALL_TOKENS_CHUNKED == {4: 65536, 8: 65536, 16: 131072}
    assert M._ONE_SHOT_ROWS == {4: 1024, 8: 256, 16: 256}
    assert M._LAMPORT_TILE_ROWS == {4: 1024, 8: 1024, 16: 512}
    assert M._A2A_WORLDS == (4, 8, 16)


@pytest.mark.cpu_only
def test_sparse_lamport_dispatch_helpers_and_reference(monkeypatch) -> None:
    """Host checks for sparse Lamport dispatch layout, adaptive recv_batch, reference, and plumbing."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep.kernels.comm import (  # noqa: E501
        _moe_lamport_sparse_dispatch_cute as cute_k,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep.ops.comm import (  # noqa: E501
        _moe_workspace as ws_mod,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep.ops.comm import (  # noqa: E501
        lamport_moe_dispatch as disp_mod,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep.ops.comm import (  # noqa: E501
        moe_dispatch as unified_mod,
    )

    codes_v4, scales_v4, payload_v4 = cute_k.payload_v4_for(6144)
    assert (codes_v4, scales_v4, payload_v4) == (192, 24, 217)
    for max_rows in (1, 16, 512, 1024, 2048):
        pbase = cute_k.payload_base_bytes_for(max_rows)
        assert pbase % 128 == 0 and pbase >= max_rows * 16
        assert pbase + max_rows * payload_v4 * 16 <= max_rows * 6144 * 2

    # Adaptive recv_batch: W=8 caps at 4 (avoids wave tail); W=16 reaches 8 at M>=80 on 152 SMs.
    assert disp_mod._select_recv_batch(3, 16, 152) == 1
    assert disp_mod._select_recv_batch(7, 16, 152) == 1
    assert disp_mod._select_recv_batch(7, 32, 152) == 2
    assert disp_mod._select_recv_batch(7, 64, 152) == 4
    assert disp_mod._select_recv_batch(7, 96, 152) == 4
    assert disp_mod._select_recv_batch(7, 256, 152) == 4
    assert disp_mod._select_recv_batch(15, 16, 152) == 2
    assert disp_mod._select_recv_batch(15, 32, 152) == 4
    assert disp_mod._select_recv_batch(15, 64, 152) == 4
    assert disp_mod._select_recv_batch(15, 80, 152) == 8
    assert disp_mod._select_recv_batch(15, 96, 152) == 8

    # Sparse routing gate: W=4 and W=8 M<=32 stay on broadcast; W=8 M>=33 and all W=16 use sparse.
    assert not disp_mod._use_sparse_cute((64,) * 4, SimpleNamespace(world=4), 32)
    assert not disp_mod._use_sparse_cute((16,) * 8, SimpleNamespace(world=8), 16)
    assert not disp_mod._use_sparse_cute((32,) * 8, SimpleNamespace(world=8), 16)
    assert disp_mod._use_sparse_cute((33,) * 8, SimpleNamespace(world=8), 16)
    assert disp_mod._use_sparse_cute((64,) * 8, SimpleNamespace(world=8), 16)
    assert disp_mod._use_sparse_cute((1,) * 16, SimpleNamespace(world=16), 8)
    assert disp_mod._use_sparse_cute((16,) * 16, SimpleNamespace(world=16), 8)

    # Reference replaces 0x8000 sentinel with 0x0000 and marks non-hit rows' ids as -1 when sparse.
    hidden, topk, world, local_experts = 256, 4, 16, 8
    per_rank = []
    for r in range(world):
        codes = torch.full((2, hidden // 2), r + 1, dtype=torch.uint8)
        codes.view(torch.int16)[0, 0] = -32768
        scales = torch.full((2 * hidden // 16,), r + 10, dtype=torch.uint8)
        scales.view(torch.int16)[0] = -32768
        # Row 0 routes to rank 1 ([8, 16)); row 1 routes only to rank 0 ([0, 8)).
        ids = torch.tensor([[8, 9, 10, 11], [0, 1, 2, 3]], dtype=torch.int32)
        weights = torch.full((2, topk), 0.25, dtype=torch.bfloat16)
        weights.view(torch.int16)[0, 0] = -32768
        per_rank.append((codes, scales, ids, weights))

    fake_ws = SimpleNamespace(rank=1, world=world)
    bcast_ref = disp_mod.lamport_moe_dispatch.reference(per_rank, (2,) * world, fake_ws)
    sparse_ref = disp_mod.lamport_moe_dispatch.reference(
        per_rank, (2,) * world, fake_ws, local_experts=local_experts
    )
    assert int((sparse_ref[0].view(torch.int16) == -32768).sum().item()) == 0
    assert int((sparse_ref[1].view(torch.int16) == -32768).sum().item()) == 0
    assert int((sparse_ref[3].view(torch.int16) == -32768).sum().item()) == 0
    # Broadcast keeps row 1 ids [0,1,2,3]; sparse masks non-hit row 1 ids to -1 on rank 1.
    assert torch.equal(bcast_ref[2][1], torch.tensor([0, 1, 2, 3], dtype=torch.int32))
    assert torch.equal(sparse_ref[2][0], torch.tensor([8, 9, 10, 11], dtype=torch.int32))
    assert torch.equal(sparse_ref[2][1], torch.tensor([-1, -1, -1, -1], dtype=torch.int32))
    # W=8 M<=32 reference matches broadcast (keeps row 1 ids intact).
    w8_small_ref = disp_mod.lamport_moe_dispatch.reference(
        per_rank[:8], (2,) * 8, SimpleNamespace(rank=1, world=8), local_experts=16
    )
    assert torch.equal(w8_small_ref[2][1], torch.tensor([0, 1, 2, 3], dtype=torch.int32))

    # build_moe_comm_handle populates local_experts and moe_dispatch forwards it to lamport dispatch.
    monkeypatch.setattr(
        ws_mod,
        "build_moe_comm_workspace",
        lambda h, r, rk, w: SimpleNamespace(
            hidden=h, max_rows=r, rank=rk, world=w, buffer=torch.empty(0)
        ),
    )
    monkeypatch.setattr(ws_mod, "build_moe_alltoall", lambda *a: "a2a")
    fake_mapping = SimpleNamespace(tp_group=list(range(8)), tp_rank=2)
    handle = ws_mod.build_moe_comm_handle(
        fake_mapping,
        hidden=6144,
        num_experts=128,
        top_k=4,
        max_num_tokens=4096,
        one_shot_max_rows=256,
        a2a_world=(4, 8, 16),
        dp_pg=None,
        lamport_max_rows=1024,
    )
    assert handle.local_experts == 16
    assert handle.lamport.max_rows == 256
    assert handle.a2a == "a2a"
    seen: list[tuple[int, bool]] = []
    monkeypatch.setattr(
        unified_mod,
        "lamport_moe_dispatch",
        lambda c, s, i, w, counts, ws, *, local_experts=0, use_pdl=True: (
            seen.append((local_experts, use_pdl)) or (c, s, i, w)
        ),
    )
    dummy = torch.empty((1, 1))
    unified_mod.moe_dispatch(dummy, dummy, dummy, dummy, (16,) * 8, handle)
    assert seen == [(16, True)]


@pytest.mark.cpu_only
def test_prefill_moe_single_stream_attention_order_and_combine_inplace(monkeypatch) -> None:
    """PrefillTarget._moe runs zero-record_stream (single-stream or event-synced overlap),
    routes tiled Lamport steps to sparse combine, allocates A2A at load, _indexer precedes q_buf,
    and moe_combine large-step fallback accumulates shared in place onto routed."""
    from contextlib import nullcontext

    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep.ops.comm import (  # noqa: E501
        _moe_workspace as ws_mod,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep.ops.comm import (
        moe_combine as combine_mod,
    )

    class _NoRecordStreamTensor(torch.Tensor):
        def record_stream(self, stream) -> None:
            raise AssertionError(
                f"record_stream must not be called in PrefillTarget._moe: {stream}"
            )

    class _NoSideStreamCore:
        eps = 1e-5
        topk = 4
        local_experts = 32
        expert_call_tokens = 65536
        _use_pdl = True
        moe_comm = MoeCommHandle(
            lamport=None,
            a2a=None,
            dp_group=[0, 1, 2, 3],
            dp_pg=None,
            hidden=8,
            one_shot_max_rows=1,
            tiled_lamport=False,
        )

        @property
        def _side_stream(self):
            raise AssertionError(
                "PrefillTarget._moe must not access _side_stream when shared_buf=None"
            )

    def _forbid(*args, **kwargs):
        raise AssertionError("PrefillTarget._moe must not switch CUDA streams when shared_buf=None")

    monkeypatch.setattr(torch.cuda, "stream", _forbid)
    monkeypatch.setattr(torch.cuda, "current_stream", _forbid)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", _forbid)

    calls: list[str] = []
    target = M.PrefillTarget.__new__(M.PrefillTarget)
    target.core = _NoSideStreamCore()

    o = torch.ones((4, 8), dtype=torch.bfloat16).as_subclass(_NoRecordStreamTensor)
    o_fp8 = torch.ones((4, 8), dtype=torch.uint8).as_subclass(_NoRecordStreamTensor)
    o_fp8_s = torch.ones((4, 1), dtype=torch.int32).as_subclass(_NoRecordStreamTensor)
    fp4_c = torch.ones((4, 4), dtype=torch.uint8).as_subclass(_NoRecordStreamTensor)
    fp4_s = torch.ones((4,), dtype=torch.uint8).as_subclass(_NoRecordStreamTensor)
    residual = torch.full((4, 8), 2.0, dtype=torch.bfloat16)
    shared_out = torch.full((4, 8), 3.0, dtype=torch.bfloat16).as_subclass(_NoRecordStreamTensor)
    routed_out = torch.full((4, 8), 5.0, dtype=torch.bfloat16)

    def fake_dense_prequant(inp_c, inp_s, L, out=None):
        calls.append("dense_prequant")
        assert inp_c is o_fp8 and inp_s is o_fp8_s and out is None
        return shared_out

    def fake_routing(core, m, inp):
        calls.append("routing")
        assert inp is o
        return (inp, inp)

    def fake_dispatch(*args):
        calls.append("dispatch")
        assert args[0] is fp4_c and args[1] is fp4_s
        return ("g_codes", "g_scales", "g_ids", "g_weights")

    def fake_payload(counts, comm):
        calls.append("payload")
        return None

    routed_flags: list[tuple[bool, bool]] = []

    def fake_routed(core, m, gathered, out, finalize=False, *, skip_empty=False):
        calls.append("routed")
        routed_flags.append((finalize, skip_empty))
        assert gathered == ("g_codes", "g_scales", "g_ids", "g_weights")
        return routed_out

    def fake_combine(
        routed_all, shared, res, next_norm, eps, counts, comm, *, emit_fp8=False, use_pdl=True
    ):
        del use_pdl
        calls.append(f"combine(fp8={emit_fp8})")
        assert routed_all is routed_out and shared is shared_out and res is residual
        val = routed_all + shared + res
        return (val, "c_fp8", "s_fp8") if emit_fp8 else val

    target._dense_prequant = fake_dense_prequant
    target._routed_experts_fn = fake_routed
    monkeypatch.setattr(M, "_own_routing", fake_routing)
    monkeypatch.setattr(M, "moe_dispatch", fake_dispatch)
    monkeypatch.setattr(M, "moe_combine_payload", fake_payload)
    monkeypatch.setattr(M, "moe_combine", fake_combine)

    L_moe = SimpleNamespace(moe=object(), next_norm=object())
    o_pack = [o, o_fp8, o_fp8_s, fp4_c, fp4_s]
    out, out_fp8, out_res = target._moe(o_pack, L_moe, residual, (4, 4, 4, 4), emit_fp8=True)
    assert o_pack == []
    assert calls == [
        "dense_prequant",
        "routing",
        "dispatch",
        "payload",
        "routed",
        "combine(fp8=True)",
    ]
    assert out_res is residual and out_fp8 == ("c_fp8", "s_fp8")
    assert torch.equal(out, torch.full((4, 8), 10.0, dtype=torch.bfloat16))

    # Tiled sparse Lamport + zero-record_stream event-synced overlap path.
    ov_events: list[str] = []

    class _FakeStream:
        def __init__(self, name: str, log: list[str] = ov_events) -> None:
            self.name = name
            self.log = log

        def wait_event(self, ev) -> None:
            self.log.append(f"{self.name}.wait({ev.name})")

    class _FakeEvent:
        def __init__(self, name: str, log: list[str] = ov_events) -> None:
            self.name = name
            self.log = log

        def record(self, stream) -> None:
            self.log.append(f"{self.name}.record({stream.name})")

    main_s, side_s = _FakeStream("main"), _FakeStream("side")
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: main_s)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: nullcontext())
    ov_target = M.PrefillTarget.__new__(M.PrefillTarget)
    ov_target._moe_fork = _FakeEvent("fork")
    ov_target._moe_join = _FakeEvent("join")
    lamport_sentinel = object()
    ov_target.core = SimpleNamespace(
        eps=1e-5,
        topk=4,
        local_experts=32,
        expert_call_tokens=65536,
        _side_stream=side_s,
        moe_comm=MoeCommHandle(
            lamport=lamport_sentinel,
            a2a=None,
            dp_group=[0, 1, 2, 3],
            dp_pg=None,
            hidden=8,
            one_shot_max_rows=2048,
            tiled_lamport=True,
        ),
    )

    def fake_dense_into(inp_c, inp_s, L, out_buf):
        ov_events.append("dense_into")
        assert inp_c is o_fp8 and inp_s is o_fp8_s
        out_buf.fill_(3.0)

    def fake_routed_perm(core, m, gathered):
        ov_events.append("routed_perm")
        return ("perm", "idx", "g_weights")

    def fake_sparse_combine(
        perm, idx, gw, ids_own, sh, res, nn, eps, counts, le, ws, *, emit_fp8=False
    ):
        ov_events.append(f"sparse_combine(fp8={emit_fp8})")
        assert (perm, idx, gw, ids_own, le, ws) == (
            "perm",
            "idx",
            "g_weights",
            o,
            32,
            lamport_sentinel,
        )
        assert sh is shared_buf and res is residual
        val = sh + res
        return (val, "sc_fp8", "ss_fp8") if emit_fp8 else val

    ov_target._dense_into = fake_dense_into
    monkeypatch.setattr(M, "_routed_experts_permuted", fake_routed_perm)
    monkeypatch.setattr(M, "lamport_moe_combine_sparse", fake_sparse_combine)
    shared_buf = torch.zeros((4, 8), dtype=torch.bfloat16).as_subclass(_NoRecordStreamTensor)
    ov_pack = [o, o_fp8, o_fp8_s, fp4_c, fp4_s]
    ov_out, ov_fp8, ov_res = ov_target._moe(
        ov_pack, L_moe, residual, (4, 4, 4, 4), shared_buf=shared_buf, emit_fp8=True
    )
    assert ov_pack == []
    assert ov_events == [
        "fork.record(main)",
        "side.wait(fork)",
        "dense_into",
        "join.record(side)",
        "routed_perm",
        "main.wait(join)",
        "sparse_combine(fp8=True)",
    ]
    assert ov_res is residual and ov_fp8 == ("sc_fp8", "ss_fp8")
    assert torch.equal(ov_out, torch.full((4, 8), 5.0, dtype=torch.bfloat16))

    # A2A high-priority _comm_stream combine overlap (event-synced, zero record_stream)
    # and non-overlap rank ordering (a2a_combine before dense_prequant) for W=4 and W=8.
    a2a_events: list[str] = []
    main_a2a = _FakeStream("main", a2a_events)
    comm_s = _FakeStream("comm_hi", a2a_events)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: main_a2a)
    a2a_sentinel = object()
    a2a_target = M.PrefillTarget.__new__(M.PrefillTarget)
    a2a_target._moe_fork = _FakeEvent("fork", a2a_events)
    a2a_target._moe_join = _FakeEvent("join", a2a_events)
    a2a_target._moe_done = _FakeEvent("done", a2a_events)
    a2a_target._comm_stream = comm_s
    a2a_target.core = SimpleNamespace(
        eps=1e-5,
        topk=4,
        local_experts=16,
        expert_call_tokens=65536,
        _use_pdl=True,
        moe_comm=MoeCommHandle(
            lamport=lamport_sentinel,
            a2a=a2a_sentinel,
            dp_group=list(range(8)),
            dp_pg=None,
            hidden=8,
            one_shot_max_rows=1024,
            tiled_lamport=True,
        ),
    )

    class _FakeCudaNoRecordTensor(_NoRecordStreamTensor):
        @property
        def is_cuda(self) -> bool:
            return True

    def fake_a2a_combine(routed_all, a2a_ws):
        a2a_events.append("a2a_combine")
        assert routed_all is routed_out and a2a_ws is a2a_sentinel
        return routed_out.as_subclass(_NoRecordStreamTensor)

    def fake_a2a_dense(inp_c, inp_s, L, out=None):
        a2a_events.append("dense_prequant")
        assert out is None
        return shared_out

    def fake_a2a_epilogue(routed, shared, res, next_norm, eps, *, emit_fp8=False, use_pdl=True):
        del use_pdl
        a2a_events.append(f"epilogue(fp8={emit_fp8})")
        assert shared is shared_out and res is residual
        val = routed + shared + res
        return (val, "ac_fp8", "as_fp8") if emit_fp8 else val

    a2a_target._dense_prequant = fake_a2a_dense
    a2a_target._routed_experts_fn = fake_routed
    monkeypatch.setattr(M, "a2a_moe_combine", fake_a2a_combine)
    monkeypatch.setattr(M, "moe_combine_epilogue", fake_a2a_epilogue)
    o_fp8_hi = torch.ones((2049, 8), dtype=torch.uint8).as_subclass(_FakeCudaNoRecordTensor)
    o_fp8_s_hi = torch.ones((2049, 1), dtype=torch.int32).as_subclass(_FakeCudaNoRecordTensor)
    routed_flags.clear()
    a2a_pack = [o, o_fp8_hi, o_fp8_s_hi, fp4_c, fp4_s]
    a2a_out, a2a_fp8, a2a_res = a2a_target._moe(
        a2a_pack, L_moe, residual, (2049,) * 8, shared_buf=None, emit_fp8=True
    )
    assert a2a_pack == []
    assert routed_flags == [(True, True)]
    assert a2a_events == [
        "fork.record(main)",
        "comm_hi.wait(fork)",
        "a2a_combine",
        "join.record(comm_hi)",
        "dense_prequant",
        "main.wait(join)",
        "epilogue(fp8=True)",
        "done.record(main)",
        "comm_hi.wait(done)",
    ]
    assert a2a_res is residual and a2a_fp8 == ("ac_fp8", "as_fp8")
    assert torch.equal(a2a_out, torch.full((4, 8), 10.0, dtype=torch.bfloat16))

    # Green-Context disjoint-SM A2A overlap path: verifies event ordering and set_num_sms restore.
    a2a_events.clear()
    routed_flags.clear()
    shared_green_s = _FakeStream("shared_green", a2a_events)
    a2a_target._shared_green_stream = shared_green_s
    a2a_target._shared_green_sms = 120
    a2a_target._shared_join = _FakeEvent("shared_join", a2a_events)
    a2a_target.core.hidden = 8
    dg_sms_log: list[int] = []
    monkeypatch.setattr(M._deep_gemm, "get_num_sms", lambda: 152)
    monkeypatch.setattr(M._deep_gemm, "set_num_sms", lambda n: dg_sms_log.append(int(n)))

    def fake_a2a_dense_green(inp_c, inp_s, L, out=None):
        a2a_events.append("dense_prequant(out)")
        assert out is not None and out.shape == (2049, 8)
        out.fill_(3.0)
        return out

    a2a_target._dense_prequant = fake_a2a_dense_green
    green_res = torch.full((2049, 8), 2.0, dtype=torch.bfloat16)
    green_routed = torch.full((2049, 8), 5.0, dtype=torch.bfloat16)
    monkeypatch.setattr(
        M,
        "a2a_moe_combine",
        lambda routed_all, a2a_ws: (a2a_events.append("a2a_combine"), green_routed)[1],
    )
    monkeypatch.setattr(
        M,
        "moe_combine_epilogue",
        lambda routed, shared, res, next_norm, eps, *, emit_fp8=False, use_pdl=True: (
            a2a_events.append(f"epilogue(fp8={emit_fp8})"),
            (routed + shared + res, "gc_fp8", "gs_fp8") if emit_fp8 else (routed + shared + res),
        )[1],
    )
    green_pack = [o, o_fp8_hi, o_fp8_s_hi, fp4_c, fp4_s]
    green_out, green_fp8, _ = a2a_target._moe(
        green_pack, L_moe, green_res, (2049,) * 8, shared_buf=None, emit_fp8=True
    )
    assert green_pack == []
    assert routed_flags == [(True, True)]
    assert dg_sms_log == [120, 152]
    assert a2a_events == [
        "fork.record(main)",
        "comm_hi.wait(fork)",
        "shared_green.wait(fork)",
        "a2a_combine",
        "join.record(comm_hi)",
        "dense_prequant(out)",
        "shared_join.record(shared_green)",
        "main.wait(join)",
        "main.wait(shared_join)",
        "epilogue(fp8=True)",
        "done.record(main)",
        "comm_hi.wait(done)",
    ]
    assert green_fp8 == ("gc_fp8", "gs_fp8")
    assert torch.equal(green_out, torch.full((2049, 8), 10.0, dtype=torch.bfloat16))

    a2a_target._shared_green_stream = None
    a2a_target._dense_prequant = fake_a2a_dense
    monkeypatch.setattr(M, "a2a_moe_combine", fake_a2a_combine)
    monkeypatch.setattr(M, "moe_combine_epilogue", fake_a2a_epilogue)
    a2a_events.clear()
    routed_flags.clear()
    o_fp8_lo = torch.ones((36, 8), dtype=torch.uint8).as_subclass(_FakeCudaNoRecordTensor)
    o_fp8_s_lo = torch.ones((36, 1), dtype=torch.int32).as_subclass(_FakeCudaNoRecordTensor)
    a2a_lo_pack = [o, o_fp8_lo, o_fp8_s_lo, fp4_c, fp4_s]
    a2a_lo_out, a2a_lo_fp8, _ = a2a_target._moe(
        a2a_lo_pack,
        L_moe,
        residual,
        (16384, 16384, 16384, 16384, 16384, 36, 36, 36),
        shared_buf=None,
        emit_fp8=False,
    )
    assert a2a_lo_pack == []
    assert routed_flags == [(False, False)]
    assert a2a_events == ["a2a_combine", "dense_prequant", "epilogue(fp8=False)"]
    assert a2a_lo_fp8 is None
    assert torch.equal(a2a_lo_out, torch.full((4, 8), 10.0, dtype=torch.bfloat16))

    # DecodeTarget._moe on A2A and >expert_call_tokens fallback must pass finalize=False,
    # avoid record_stream, and call a2a_moe_combine before _dense on A2A steps.
    dec_events: list[str] = []
    dec_finalize_flags: list[bool] = []
    dec_target = M.DecodeTarget.__new__(M.DecodeTarget)
    dec_target.core = a2a_target.core
    dec_target._dense = lambda inp, L: dec_events.append("dec_dense") or shared_out

    def fake_dec_codes(m, inp):
        dec_events.append("dec_codes")
        return fp4_c, fp4_s

    def fake_dec_routed(core, m, gathered, out, finalize=False):
        dec_events.append(f"dec_routed(finalize={finalize})")
        dec_finalize_flags.append(finalize)
        return routed_out

    dec_target._routed_experts_fn = fake_dec_routed
    monkeypatch.setattr(M, "_own_codes", fake_dec_codes)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    a2a_events.clear()
    dec_out, dec_res = dec_target._moe(
        o, L_moe, residual, (16384, 16384, 16384, 16384, 16384, 36, 36, 36)
    )
    assert dec_finalize_flags == [False]
    assert dec_events == ["dec_codes", "dec_routed(finalize=False)", "dec_dense"]
    assert a2a_events == ["a2a_combine", "epilogue(fp8=False)"]
    assert dec_res is residual
    assert torch.equal(dec_out, torch.full((4, 8), 10.0, dtype=torch.bfloat16))

    # DecodeTarget._moe when one_shot=True but sum(counts) > expert_call_tokens also uses finalize=False.
    dec_events.clear()
    dec_finalize_flags.clear()
    dec_target.core = SimpleNamespace(
        eps=1e-5,
        topk=4,
        local_experts=16,
        expert_call_tokens=16000,
        _use_pdl=True,
        moe_comm=a2a_target.core.moe_comm,
    )
    dec_out2, _ = dec_target._moe(o, L_moe, residual, (16384, 36, 36, 36, 36, 36, 36, 36))
    assert dec_finalize_flags == [False]
    assert dec_events == ["dec_codes", "dec_routed(finalize=False)", "dec_dense"]
    assert torch.equal(dec_out2, torch.full((4, 8), 10.0, dtype=torch.bfloat16))

    # DecodeTarget._moe eager use_sparse=True avoids record_stream on ragged steps.
    dec_events.clear()
    dec_target.core = a2a_target.core
    monkeypatch.setattr(
        M,
        "lamport_moe_combine_sparse",
        lambda perm, idx, gw, ids_own, sh, res, nn, eps, counts, le, ws, *, emit_fp8=False: (
            dec_events.append(f"dec_sparse(le={le},fp8={emit_fp8})"),
            sh + res,
        )[1],
    )
    dec_out3, _ = dec_target._moe(o, L_moe, residual, (16384, 36, 36, 36, 36, 36, 36, 36))
    assert dec_events == ["dec_codes", "dec_dense", "dec_sparse(le=16,fp8=False)"]
    assert torch.equal(dec_out3, shared_out + residual)

    # Eager load-time MoeAlltoAllWorkspace allocation & hybrid tiled-Lamport vs A2A routing (W=4, 8, 16).
    a2a_builds: list[tuple] = []
    lamport_builds: list[tuple] = []
    monkeypatch.setattr(
        ws_mod,
        "build_moe_comm_workspace",
        lambda *a: (lamport_builds.append(a), "ws")[1],
    )
    monkeypatch.setattr(
        ws_mod,
        "build_moe_alltoall",
        lambda *a: (a2a_builds.append(a), "eager_a2a")[1],
    )
    fake_mapping4 = SimpleNamespace(tp_group=[0, 1, 2, 3], tp_rank=0)
    h4 = ws_mod.build_moe_comm_handle(
        fake_mapping4, 6144, 128, 4, 16384, 1024, M._A2A_WORLDS, None, lamport_max_rows=1024
    )
    assert h4.tiled_lamport is True and h4.a2a == "eager_a2a" and len(a2a_builds) == 1
    assert lamport_builds[-1] == (6144, 1024, 0, 4)
    assert ws_mod.use_one_shot((1024,) * 4, h4) is True
    assert ws_mod.use_one_shot((1536,) * 4, h4) is False
    assert ws_mod.use_one_shot((2048,) * 4, h4) is False
    assert ws_mod.use_one_shot((4096, 36, 36, 36), h4) is False
    assert ws_mod.use_one_shot((8192, 8192, 36, 36), h4) is False
    assert ws_mod.use_one_shot((16384, 36, 36, 36), h4) is False
    assert ws_mod.use_one_shot((16384, 16384, 36, 36), h4) is False
    assert ws_mod.use_one_shot((16384, 16384, 16384, 36), h4) is False
    assert ws_mod.use_one_shot((16384,) * 4, h4) is False
    assert ws_mod.use_one_shot((3072,) * 4, h4) is False
    assert ws_mod.get_a2a(h4) == "eager_a2a" and len(a2a_builds) == 1

    fake_mapping8 = SimpleNamespace(tp_group=list(range(8)), tp_rank=0)
    h8 = ws_mod.build_moe_comm_handle(
        fake_mapping8, 6144, 128, 4, 16384, 256, M._A2A_WORLDS, None, lamport_max_rows=1024
    )
    assert h8.tiled_lamport is True and h8.a2a == "eager_a2a" and len(a2a_builds) == 2
    assert lamport_builds[-1] == (6144, 1024, 0, 8)
    assert ws_mod.use_one_shot((256,) * 8, h8) is True
    assert ws_mod.use_one_shot((384,) * 8, h8) is False
    assert ws_mod.use_one_shot((512,) * 8, h8) is False
    assert ws_mod.use_one_shot((1024,) * 8, h8) is False
    assert ws_mod.use_one_shot((4096, 36, 36, 36, 36, 36, 36, 36), h8) is False
    assert ws_mod.use_one_shot((8192, 36, 36, 36, 36, 36, 36, 36), h8) is False
    assert ws_mod.use_one_shot((16384, 36, 36, 36, 36, 36, 36, 36), h8) is True
    assert ws_mod.use_one_shot((16384, 16384, 36, 36, 36, 36, 36, 36), h8) is True
    assert ws_mod.use_one_shot((16384, 16384, 16384, 36, 36, 36, 36, 36), h8) is False
    assert ws_mod.use_one_shot((16384, 16384, 16384, 16384, 36, 36, 36, 36), h8) is False
    assert ws_mod.use_one_shot((16384, 16384, 16384, 16384, 16384, 36, 36, 36), h8) is False
    assert ws_mod.use_one_shot((16384,) * 8, h8) is False
    assert ws_mod.use_one_shot((2048,) * 8, h8) is False
    assert ws_mod.get_a2a(h8) == "eager_a2a" and len(a2a_builds) == 2

    # Disagg DEP8 GEN (max_num_tokens=256 <= 256) keeps a2a=None (0 HBM) and 256-row ring.
    h8_gen = ws_mod.build_moe_comm_handle(
        fake_mapping8, 6144, 128, 4, 256, 256, M._A2A_WORLDS, None, lamport_max_rows=256
    )
    assert h8_gen.tiled_lamport is True and h8_gen.a2a is None
    assert lamport_builds[-1] == (6144, 256, 0, 8)
    assert ws_mod.get_a2a(h8_gen) is None and len(a2a_builds) == 2

    # max_num_tokens=8192 cannot reach tiled Lamport (>8192), so ring stays at one_shot_max_rows=128.
    fake_mapping16 = SimpleNamespace(tp_group=list(range(16)), tp_rank=0)
    h16 = ws_mod.build_moe_comm_handle(
        fake_mapping16, 6144, 128, 4, 8192, 128, (4, 8, 16), None, lamport_max_rows=512
    )
    assert h16.tiled_lamport is True and h16.a2a == "eager_a2a" and len(a2a_builds) == 3
    assert lamport_builds[-1] == (6144, 128, 0, 16)
    assert ws_mod.use_one_shot((128,) * 16, h16) is True
    assert ws_mod.use_one_shot((256,) * 16, h16) is False
    assert ws_mod.use_one_shot((8192,) + (36,) * 15, h16) is False
    assert ws_mod.use_one_shot((16384, 16384) + (36,) * 14, h16) is True
    assert ws_mod.use_one_shot((16384, 16384, 16384) + (36,) * 13, h16) is False
    assert M._PREFILL_OVERLAP_MIN_ROWS == 2049 and M._PREFILL_OVERLAP_MAX_ROWS == 16384

    # PrefillTarget._attention runs _indexer before allocating q_buf.
    attn_events: list[str] = []
    attn_target = _target(1024)
    attn_target.core.qk_dim = 128
    attn_target.core.nope = 64
    attn_target.core.shared_source = [False] * _LAYERS
    attn_target.core._use_pdl = False
    attn_target._ws_profiled = True
    rows = 2
    q_size = rows * M._FLASH_MLA_HEADS * _LAT_DIM
    real_empty = torch.empty

    def spy_empty(*args, **kwargs):
        if args and args[0] == [q_size]:
            attn_events.append("q_buf")
        return real_empty(*args, **kwargs)

    attn_target._indexer = lambda *args, **kwargs: attn_events.append("indexer")
    attn_target._linear_fp8 = lambda x, w, ws: torch.zeros(
        (x.shape[0], _HEADS * 128), dtype=torch.bfloat16
    )
    attn_target._attn_ctx = lambda *args, **kwargs: attn_events.append("attn_ctx")
    monkeypatch.setattr(torch, "empty", spy_empty)
    monkeypatch.setattr(M, "ssmax_scaling_fused_q", lambda *args, **kwargs: None)
    monkeypatch.setattr(M, "bmm_out", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        M,
        "fp8_prequantized_swap_ab_gemm",
        lambda codes, scales, w, ws, dtype, *args: torch.zeros(
            (codes.shape[0], _HEADS * 128), dtype=dtype
        ),
    )

    L_attn = SimpleNamespace(
        index=0,
        indexer=object(),
        wq=None,
        wq_s=None,
        wo=None,
        wo_s=None,
        ssmax_s=None,
        ssmax_b=None,
        rope=True,
        nope=64,
        k_b=None,
        owner=False,
        kv_source=0,
    )
    ctx_ns = SimpleNamespace(can_keep_shared=False, ws_rows_needed=0, ws_cap=0)
    attn_out = attn_target._attention(
        {},
        L_attn,
        torch.zeros((rows, 8), dtype=torch.bfloat16),
        torch.arange(rows, dtype=torch.int32),
        torch.zeros(rows, dtype=torch.int32),
        torch.zeros((rows, 4), dtype=torch.int32),
        SimpleNamespace(nope_lat=None, sched=None),
        ctx_ns,
        tc=rows,
        skip_ctx=False,
        skip_gen=True,
    )
    assert attn_events == ["indexer", "q_buf", "attn_ctx"]
    assert attn_out.shape == (rows, _HEADS * 128)

    # moe_combine large-step fallback updates routed in place on both A2A and NCCL paths.
    monkeypatch.setattr(combine_mod, "use_one_shot", lambda counts, comm: False)
    for use_a2a in (True, False):
        routed_src = torch.tensor([[1.0, -2.0], [3.5, 4.0]], dtype=torch.bfloat16)
        routed_copy = routed_src.clone()
        shared_in = torch.tensor([[0.5, 1.5], [-1.0, 2.0]], dtype=torch.bfloat16)
        shared_orig = shared_in.clone()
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
        result = combine_mod.moe_combine(
            torch.zeros((8, 2), dtype=torch.bfloat16),
            shared_in,
            None,
            None,
            1e-5,
            (2, 2, 2, 2),
            comm,
        )
        assert result.data_ptr() == routed_copy.data_ptr()
        assert torch.equal(result, expected)
        assert torch.equal(shared_in, shared_orig)


def _dev_rows(n: int, g: torch.Generator, nope: bool) -> torch.Tensor:
    dev = g.device
    codes = ((torch.rand(n, _NOPE, generator=g, device=dev) * 2 - 1) * 448).to(torch.float8_e4m3fn)
    scale = torch.exp2(torch.randint(-10, -3, (n, _NOPE // _TILE), generator=g, device=dev).float())
    rope = (
        torch.zeros(n, _LAT_DIM - _NOPE, device=dev)
        if nope
        else torch.randn(n, _LAT_DIM - _NOPE, generator=g, device=dev) * 0.5
    )
    return torch.cat(
        [
            codes.view(torch.uint8),
            scale.view(torch.uint8),
            rope.to(torch.bfloat16).view(torch.uint8),
        ],
        dim=1,
    )


def _dequant(rows: torch.Tensor) -> torch.Tensor:
    codes = rows[:, :_NOPE].contiguous().view(torch.float8_e4m3fn).float()
    scale = rows[:, _NOPE : _NOPE + 16].contiguous().view(torch.float32)
    nope = (codes.view(-1, _NOPE // _TILE, _TILE) * scale[..., None]).view(-1, _NOPE)
    rope = rows[:, _NOPE + 16 :].contiguous().view(torch.bfloat16)
    return torch.cat([nope.to(torch.bfloat16), rope], dim=1)


def _selections(pos: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    p = pos.long()[:, None]
    col = torch.arange(_TOPK, device=pos.device)[None]
    lo = col * (p + 1) // _TOPK
    hi = (col + 1) * (p + 1) // _TOPK
    draw = torch.minimum(
        lo + (torch.rand(pos.numel(), _TOPK, generator=g, device=pos.device) * (hi - lo)).long(),
        hi - 1,
    )
    draw[:, -1] = pos
    return torch.where(p < _TOPK, torch.where(col <= p, col, -1), draw).to(torch.int32)


@pytest.fixture(scope="module")
def env():
    if not torch.cuda.is_available() or get_sm_version() != 103:
        pytest.skip("sm_103 dep context paths require GB300/SM103")
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(_SEED)
    pool = torch.full(
        (_BLOCKS, len(_OWNERS), _TPB, _ROW_BYTES), 0xFF, dtype=torch.uint8, device=dev
    )
    rows = {layer: _OWNERS.index(layer) for layer in _WRITTEN}
    for layer, row in rows.items():
        pool[:, row] = _dev_rows(_BLOCKS * _TPB, g, nope=layer == _SHARED).view(
            _BLOCKS, _TPB, _ROW_BYTES
        )
    return SimpleNamespace(dev=dev, pool=pool, kv=pool.view(-1, _TPB, 1, _ROW_BYTES), rows=rows)


def _step(env, contexts, seed: int) -> SimpleNamespace:
    dev = env.dev
    g = torch.Generator(device=dev).manual_seed(_SEED + seed)
    kv_lens = [c + n for c, n in contexts]
    pages = [-(-k // _TPB) for k in kv_lens]
    order = torch.randperm(_BLOCKS, generator=g, device=dev).to(torch.int32)
    table = torch.zeros(_TABLE, dtype=torch.int32, device=dev)
    used = 0
    for r, n in enumerate(pages):
        table[r, :n] = order[used : used + n]
        used += n
    req_idx = torch.cat(
        [torch.full((n,), r, dtype=torch.int32, device=dev) for r, (_, n) in enumerate(contexts)]
    )
    pos = torch.cat([torch.arange(c, c + n, device=dev) for c, n in contexts])
    q = (torch.randn(pos.numel(), _HEADS, _LAT_DIM, generator=g, device=dev) * 0.1).to(
        torch.bfloat16
    )
    step = _host_step(contexts)
    step.update(
        cu_ctx_kv=step["cu_ctx_kv"].to(dev),
        block_table=table,
        latent_pool=env.pool,
        latent_kv=env.kv,
    )
    return SimpleNamespace(
        step=step,
        contexts=list(contexts),
        kv_lens=kv_lens,
        tc=pos.numel(),
        req_idx=req_idx,
        topk=_selections(pos, g),
        q=q,
        table=table,
    )


def _decode(env, s, layer: int, lo: int, hi: int, bounds) -> torch.Tensor:
    slots = convert_req_index_to_global(
        s.req_idx[lo:hi],
        s.table,
        s.topk[lo:hi],
        _TPB,
        _TOPK,
        len(_OWNERS) * _TPB,
        _OWNERS.index(layer),
    )
    out = torch.empty(hi - lo, _HEADS, _NOPE, dtype=torch.bfloat16, device=env.dev)
    for a, b in bounds:
        flash_mla_sparse_decode(
            s.q[lo + a : lo + b], env.kv, slots[a:b], get_mla_metadata()[0], _SCALE, out[a:b]
        )
    return out


@pytest.mark.parametrize(
    "contexts, expected_groups, seed",
    [
        ([(1000, 500), (500, 500)], [((0, 1000), "workspace")], 1),
        (
            [(3000, 1000), (2000, 500), (4000, 800)],
            [((0, 1500), "workspace"), ((1500, 2300), "workspace")],
            3,
        ),
        (
            [(1500, 500), (9000, 700), (2000, 300), (12000, 600), (500, 400)],
            [
                ((0, 500), "workspace"),
                ((500, 1200), "decode"),
                ((1200, 1500), "workspace"),
                ((1500, 2100), "decode"),
                ((2100, 2500), "workspace"),
            ],
            4,
        ),
        (
            [(2000, 1000), (9000, 9000)],
            [((0, 1000), "workspace"), ((1000, 10000), "decode")],
            5,
        ),
    ],
    ids=["small_group", "two_ws_groups", "alternating", "decode_two_sub_batches"],
)
def test_ctx_groups_gpu(env, contexts, expected_groups, seed) -> None:
    """Grouped context attention matches standalone prefill/decode bitwise and fp32 within 1e-2."""
    s = _step(env, contexts, seed)
    target = _target(_HELD)
    ctx = target._ctx_workspace(s.step, s.tc, env.dev)
    ws = torch.empty(_HELD, _LAT_DIM, dtype=torch.bfloat16, device=env.dev)
    scale_ld = (s.tc + 3) // 4 * 4
    codes = torch.empty((s.tc, _HEADS * 128), dtype=torch.float8_e4m3fn, device=env.dev)
    scale_buf = torch.empty((_HEADS // 4, scale_ld), dtype=torch.int32, device=env.dev)
    out = torch.empty(s.tc, _HEADS, _NOPE, dtype=torch.bfloat16, device=env.dev)

    def capture(L, lat, out_codes, out_scale, row_offset, scale_end):
        assert out_codes is codes and out_scale is scale_buf
        out[row_offset : row_offset + lat.shape[0]].copy_(lat)

    target._v_up_quantize_into = capture
    kinds = ["decode" if g.n_kv is None else "workspace" for g in ctx.groups]
    assert list(zip([g.rows for g in ctx.groups], kinds)) == expected_groups
    new_starts = _cumsum([n for _, n in contexts]).tolist()
    g_cpu = torch.Generator().manual_seed(_SEED + seed)
    rows = torch.randperm(s.tc, generator=g_cpu)[:_SAMPLED].to(env.dev)

    for layer in _RUN:
        src = _SOURCES[layer]
        out.fill_(float("nan"))
        ws.fill_(float("nan"))
        L = SimpleNamespace(kv_source=src, indexer=None if layer == 39 else object())
        target._attn_ctx(s.step, L, s.q, codes, scale_buf, s.req_idx, s.topk, ctx, ws, False)
        assert bool(torch.isfinite(out).all())
        for grp in ctx.groups:
            q0, q1 = grp.rows
            if grp.n_kv is None:
                ref = _decode(env, s, src, q0, q1, grp.sub_batches)
                assert torch.equal(out[q0:q1].view(torch.int16), ref.view(torch.int16))
            else:
                for r in range(len(contexts)):
                    a, b = new_starts[r], new_starts[r + 1]
                    if not q0 <= a < q1:
                        continue
                    p = torch.arange(s.kv_lens[r], device=env.dev)
                    req_kv = _dequant(
                        env.pool[s.table[r, p // _TPB].long(), env.rows[src], p % _TPB]
                    )
                    own = torch.empty(b - a, _HEADS, _NOPE, dtype=torch.bfloat16, device=env.dev)
                    flash_mla_sparse_prefill(s.q[a:b], req_kv, s.topk[a:b], _SCALE, own)
                    assert torch.equal(out[a:b].view(torch.int16), own.view(torch.int16))
        bounds = [(lo, min(lo + _SUB, s.tc)) for lo in range(0, s.tc, _SUB)]
        whole = _decode(env, s, src, 0, s.tc, bounds)
        assert float((out.float() - whole.float()).norm() / whole.float().norm()) <= _AGREE

        sel = s.topk[rows].long()
        req = s.req_idx[rows].long()
        key = sel.clamp_min(0)
        k = (
            _dequant(
                env.pool[s.table[req[:, None], key // _TPB].long(), env.rows[src], key % _TPB].view(
                    -1, _ROW_BYTES
                )
            )
            .float()
            .view(rows.numel(), _TOPK, _LAT_DIM)
        )
        with true_fp32_matmul():
            logits = (torch.matmul(s.q[rows].float(), k.transpose(1, 2)) * _SCALE).masked_fill(
                ~(sel >= 0)[:, None, :], float("-inf")
            )
            exact = torch.matmul(torch.softmax(logits, -1), k[..., :_NOPE])
        assert float((out[rows].float() - exact).norm() / exact.norm()) < _FP32_BAND


def test_v_projection_by_group_is_bitwise_equal(env) -> None:
    """Group-wise `_v_up_quantize_into` inside `_attn_ctx` matches whole-step `v_up_fp8_quantize` bitwise."""
    s = _step(env, [(1500, 500), (9000, 700), (2000, 300), (12000, 600), (500, 400)], seed=6)
    target = _target(_HELD)
    ctx = target._ctx_workspace(s.step, s.tc, env.dev)
    ws = torch.empty(_HELD, _LAT_DIM, dtype=torch.bfloat16, device=env.dev)
    scale_ld = (s.tc + 3) // 4 * 4
    codes = torch.empty((s.tc, _HEADS * 128), dtype=torch.float8_e4m3fn, device=env.dev)
    scale_buf = torch.full((_HEADS // 4, scale_ld), -1, dtype=torch.int32, device=env.dev)
    lat = torch.empty(s.tc, _HEADS, _NOPE, dtype=torch.bfloat16, device=env.dev)
    project = target._v_up_quantize_into

    def capture(L, group_lat, out_codes, out_scale, row_offset, scale_end):
        lat[row_offset : row_offset + group_lat.shape[0]].copy_(group_lat)
        project(L, group_lat, out_codes, out_scale, row_offset, scale_end)

    target._v_up_quantize_into = capture
    g = torch.Generator(device=env.dev).manual_seed(_SEED + 9)
    v_b_t = torch.transpose(
        (torch.randn(_HEADS, 128, _NOPE, generator=g, device=env.dev) * 0.05).to(torch.bfloat16),
        1,
        2,
    )
    for layer in _RUN:
        L = SimpleNamespace(
            kv_source=_SOURCES[layer], indexer=None if layer == 39 else object(), v_b_t=v_b_t
        )
        codes.view(torch.uint8).fill_(0xFF)
        scale_buf.fill_(-1)
        target._attn_ctx(s.step, L, s.q, codes, scale_buf, s.req_idx, s.topk, ctx, ws, False)
        whole_codes, whole_scale = v_up_fp8_quantize(lat, v_b_t)
        assert torch.equal(codes.view(torch.uint8), whole_codes.view(torch.uint8)), layer
        assert torch.equal(scale_buf[:, : s.tc].t(), whole_scale), layer
        assert not bool(scale_buf[:, s.tc :].any()), layer


def test_shared_nope_layer35_reuse_gpu(env, monkeypatch) -> None:
    """Layer-35 shared NoPE dequantized latent is gathered once and reused by sharers bitwise."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep.ops.attention import (  # noqa: E501
        flash_mla_sparse_ctx as ctx_mod,
    )

    s = _step(env, [(1000, 500), (500, 500)], seed=11)
    target = _target(_HELD)
    target.core.shared_source = [i == _SHARED for i in range(_LAYERS)]
    ctx = target._ctx_workspace(s.step, s.tc, env.dev)
    assert ctx.can_keep_shared

    gather_calls = []
    real_gather = ctx_mod.ds_mla_dequant_gather_tiled

    def spy_gather(*args, **kwargs):
        gather_calls.append(args[1])
        return real_gather(*args, **kwargs)

    monkeypatch.setattr(ctx_mod, "ds_mla_dequant_gather_tiled", spy_gather)

    out_l35 = torch.empty(s.tc, _HEADS, _NOPE, dtype=torch.bfloat16, device=env.dev)
    out_l39 = torch.empty(s.tc, _HEADS, _NOPE, dtype=torch.bfloat16, device=env.dev)
    scale_ld = (s.tc + 3) // 4 * 4
    codes = torch.empty((s.tc, _HEADS * 128), dtype=torch.float8_e4m3fn, device=env.dev)
    scale_buf = torch.empty((_HEADS // 4, scale_ld), dtype=torch.int32, device=env.dev)
    active_out = [out_l35]

    def capture(L, lat, out_codes, out_scale, row_offset, scale_end):
        assert out_codes is codes and out_scale is scale_buf
        active_out[0][row_offset : row_offset + lat.shape[0]].copy_(lat)

    target._v_up_quantize_into = capture
    L35 = SimpleNamespace(kv_source=_SHARED, indexer=object())
    L39 = SimpleNamespace(kv_source=_SHARED, indexer=None)
    target._attn_ctx(s.step, L35, s.q, codes, scale_buf, s.req_idx, s.topk, ctx, None, False)
    assert gather_calls == [target.core._pool_row[_SHARED]]

    active_out[0] = out_l39
    target._attn_ctx(s.step, L39, s.q, codes, scale_buf, s.req_idx, s.topk, ctx, None, False)
    assert gather_calls == [target.core._pool_row[_SHARED]]
    assert torch.equal(out_l35.view(torch.int16), out_l39.view(torch.int16))
