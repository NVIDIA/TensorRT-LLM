# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for SM103 TEP DecodeTarget/DraftModel parity and PrefillTarget HBM/fusion."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__tep import (  # noqa: E501
    modeling as M,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.comm import (
    cute_dsl_allreduce_add_rmsnorm as ar_mod,
)

pytestmark = pytest.mark.cpu_only


def _make_prefill_target(
    *,
    tp_rank: int = 0,
    tp_size: int = 4,
    ctx_workspace_rows: int = 1024,
    has_mla_decode: bool = True,
    num_layers: int = 4,
    heads: int = 4,
    hidden: int = 64,
    kv_lora: int = 32,
    nope: int = 16,
    rope_dim: int = 16,
    v_dim: int = 16,
) -> M.PrefillTarget:
    target = M.PrefillTarget.__new__(M.PrefillTarget)
    target.core = SimpleNamespace(
        tp_rank=tp_rank,
        tp_size=tp_size,
        ctx_workspace_rows=ctx_workspace_rows,
        num_layers=num_layers,
        hidden=hidden,
        eps=1e-5,
        heads=heads,
        nope=nope,
        rope_dim=rope_dim,
        qk_dim=nope + rope_dim,
        v_dim=v_dim,
        kv_lora=kv_lora,
        lat_dim=kv_lora + rope_dim,
        softmax_scale=(nope + rope_dim) ** -0.5,
        idx_heads=4,
        idx_dim=32,
        idx_topk=8,
        idx_eps=1e-5,
        idx_weight_scale=1.0,
        shared_source=[i == 1 for i in range(num_layers)],
        _pool_row=list(range(num_layers)),
        _stride_factor=16,
        _use_pdl=False,
        _mla_decode=object() if has_mla_decode else None,
        _lamport=object(),
        _rope=SimpleNamespace(indexer=torch.zeros((32, rope_dim), dtype=torch.bfloat16)),
        num_experts=8,
        topk=2,
        moe_inter=32,
        local_experts=2,
        expert_offset=0,
        max_num_tokens=4096,
    )
    target._ws_profiled = False
    target._shared_stream = None
    target._shared_fork = None
    target._shared_join = None
    target._contract_pending = False
    return target


def test_decode_parity_constants_and_wo_ar_push_gate() -> None:
    """TEP exposes 4..80 verify rows, 80-row logits gather, and TP4-only wo AR-push."""
    assert M._TOPK_VERIFY_ROWS == tuple(range(4, 81, 4))
    assert M._LOGITS_GATHER_ROWS == 80
    assert M._ML4_WQ_SSMAX_MAX_TOKENS == 24
    assert M._ML4_WO_AR_PUSH_MAX_TOKENS == 16

    fake_lamport = SimpleNamespace(
        buffer=torch.empty((3, 4, 64), dtype=torch.bfloat16),
        state=torch.zeros(6, dtype=torch.int32),
        multicast_base=0x10000,
        rank=0,
        world=4,
        max_rows=16,
        fused_skip_publish=object(),
        fused_quant_skip_publish=object(),
    )
    core_tp4 = SimpleNamespace(tp_size=4, _lamport=fake_lamport)
    ar_tuple = M._wo_ar_push_for_core(core_tp4)
    assert ar_tuple is not None
    assert ar_tuple[-2] == 2 and ar_tuple[-1] == 1

    core_tp8 = SimpleNamespace(tp_size=8, _lamport=fake_lamport)
    assert M._wo_ar_push_for_core(core_tp8) is None

    no_skip = SimpleNamespace(**{**vars(fake_lamport), "fused_quant_skip_publish": None})
    assert M._wo_ar_push_for_core(SimpleNamespace(tp_size=4, _lamport=no_skip)) is None


def test_draft_markov_joint_split_and_h_proj_handoff() -> None:
    """DraftModel splits draft_joint=[W_se|W_h] accurately and consumes pre-projected h_proj."""
    torch.manual_seed(0)
    w_joint = torch.randn((1536, 7168), dtype=torch.bfloat16)
    draft = M.DraftModel.__new__(M.DraftModel)
    torch.nn.Module.__init__(draft)
    object.__setattr__(
        draft,
        "_shell",
        SimpleNamespace(
            model=SimpleNamespace(
                w={
                    "draft_joint": w_joint,
                    "draft_joint_bias": torch.zeros(1536, dtype=torch.bfloat16),
                    "draft_markov_embedding": torch.zeros((64, 512), dtype=torch.bfloat16),
                    "draft_markov_output": torch.zeros((64, 512), dtype=torch.bfloat16),
                }
            )
        ),
    )
    draft._w_joint_se = None
    draft._w_joint_h_t = None
    draft._ensure_markov_joint_split()
    assert draft._w_joint_se is not None and tuple(draft._w_joint_se.shape) == (1536, 1024)
    assert draft._w_joint_h_t is not None and tuple(draft._w_joint_h_t.shape) == (6144, 1536)

    x_se = torch.randn((3, 1024), dtype=torch.float32)
    h = torch.randn((3, 6144), dtype=torch.float32)
    full = torch.cat((x_se, h), dim=-1) @ w_joint.float().t()
    split = x_se @ draft._w_joint_se.float().t() + h @ draft._w_joint_h_t.float()
    assert torch.allclose(split, full, atol=1e-3, rtol=1e-3)

    captured = {}
    pre_h = torch.randn((2, 3, 1536), dtype=torch.bfloat16)

    class _FakeVpHead:
        def consume_last_h_proj(self, hidden_states):
            captured["consumed_shape"] = tuple(hidden_states.shape)
            return pre_h.reshape(6, 1536)

        def rnn_markov_tokens(self, *args, **kwargs):
            captured["markov_joint_se"] = kwargs["markov_joint_se"]
            captured["h_proj"] = kwargs["h_proj"]
            return torch.zeros((2, 3), dtype=torch.int64)

    hidden_states = torch.randn((2, 3, 6144), dtype=torch.bfloat16)
    out = draft.vocab_parallel_markov_tokens(
        torch.zeros((2, 3, 16), dtype=torch.bfloat16),
        torch.zeros(2, dtype=torch.int64),
        hidden_states,
        _FakeVpHead(),
    )
    assert tuple(out.shape) == (2, 3)
    assert captured["consumed_shape"] == (2, 3, 6144)
    assert captured["markov_joint_se"] is draft._w_joint_se
    assert torch.equal(captured["h_proj"], pre_h)


def test_prefill_ctx_workspace_reclamation_and_indexer_before_q_buf(monkeypatch) -> None:
    """PrefillTarget pins no _ws_buf, runs _indexer before q_buf, frees ws_rows, and aliases q_buf."""
    dev = torch.device("cpu")
    target = _make_prefill_target(ctx_workspace_rows=1024, has_mla_decode=True, num_layers=4)
    assert not hasattr(target, "_ws_buf")

    # Small context -> direct decode path (use_ws=False).
    small_step = dict(
        num_contexts=1,
        ctx_cached_tokens=436,
        num_ctx_tokens=64,
        cu_ctx_kv=torch.tensor([0, 500], dtype=torch.int64),
    )
    ctx_small = target._ctx_workspace(small_step, 64, dev)
    assert ctx_small.use_ws is False and ctx_small.ws_buf is None

    # Medium context -> workspace path (use_ws=True), no buffer allocated yet.
    med_step = dict(
        num_contexts=1,
        ctx_cached_tokens=200,
        num_ctx_tokens=300,
        cu_ctx_kv=torch.tensor([0, 500], dtype=torch.int64),
    )
    ctx_med = target._ctx_workspace(med_step, 300, dev)
    assert ctx_med.use_ws is True
    assert ctx_med.ws_buf is None and ctx_med.kept is None
    assert ctx_med.n_kv == 500 and ctx_med.can_keep_shared is True

    # Verify execution ordering, per-step ws_rows lifecycle, and q_buf aliasing inside _attention.
    events: list[str] = []
    q_buf_ptrs: list[int] = []
    attn_out_ptrs: list[int] = []

    monkeypatch.setattr(
        target,
        "_indexer",
        lambda *a, **kw: events.append("indexer"),
    )

    def _fake_linear_fp8(x_in, w, w_s):
        if w == "wo":
            events.append("wo")
            attn_out_ptrs.append(x_in.data_ptr())
            return torch.zeros((x_in.shape[0], 64), dtype=x_in.dtype)
        events.append("wq")
        return torch.zeros((x_in.shape[0], 4 * 32), dtype=x_in.dtype)

    monkeypatch.setattr(target, "_linear_fp8", _fake_linear_fp8)

    def _fake_ssmax(q3, pos, s, b, out_q, out_pe, rope, *, use_pdl=True):
        q_buf_ptrs.append(out_pe.untyped_storage().data_ptr())
        events.append("ssmax")

    monkeypatch.setattr(M, "ssmax_scaling_fused_q", _fake_ssmax)
    monkeypatch.setattr(M, "bmm_out", lambda a, b, out: out.zero_())

    def _fake_attn_ctx(step, L, fq, lat_out, req_idx, topk_buf, ctx):
        events.append(f"attn_ctx_{L.index}")
        assert ctx.ws_buf is not None
        assert tuple(ctx.ws_buf.shape) == (500, 48)
        if L.kv_source == 1 and ctx.kept is not None:
            ctx.ws[1] = ctx.kept

    monkeypatch.setattr(target, "_attn_ctx", _fake_attn_ctx)

    x = torch.zeros((300, 64), dtype=torch.bfloat16)
    pos = torch.arange(300, dtype=torch.int32)
    req_idx = torch.zeros(300, dtype=torch.int32)
    topk_buf = torch.zeros((300, 8), dtype=torch.int32)
    nope_lat = torch.zeros((300, 48), dtype=torch.bfloat16)

    for idx, kv_src in ((0, 0), (1, 1), (3, 1)):
        L = SimpleNamespace(
            index=idx,
            kv_source=kv_src,
            owner=False,
            rope=False,
            nope=16,
            indexer=object() if idx == 0 else None,
            wq="wq",
            wq_s=None,
            ssmax_s=None,
            ssmax_b=None,
            k_b=None,
            v_b_t=None,
            wo="wo",
            wo_s=None,
        )
        partial = target._attention(
            {},
            L,
            x,
            pos,
            req_idx,
            topk_buf,
            nope_lat,
            ctx_med,
            300,
            False,
            True,
            pad_heads=True,
            fuse_vup_wo=False,
        )
        assert tuple(partial.shape) == (300, 64)
        # Transient ws_buf must be released before returning to _mlp.
        assert ctx_med.ws_buf is None
        if idx == 0:
            assert target._ws_profiled is True
        if idx == 1:
            assert 1 in ctx_med.ws and ctx_med.kept is not None
        if idx == 3:
            # Final layer clears shared-source cache before layer-end _mlp.
            assert ctx_med.ws == {} and ctx_med.kept is None

    assert events.index("indexer") < events.index("wq") < events.index("ssmax")
    assert len(q_buf_ptrs) == 3 and attn_out_ptrs == q_buf_ptrs

    # Once profiled, normal steps size ws_cap to n_kv while KV-cache estimation reserves room.
    assert target._ws_profiled is True
    ctx_normal = target._ctx_workspace(med_step, 300, dev, estimating=False)
    assert ctx_normal.ws_cap == 500
    ctx_est = target._ctx_workspace(med_step, 300, dev, estimating=True)
    assert ctx_est.ws_cap == 1024

    alloc_rows: list[int] = []

    def _capture_attn_ctx(step, L, fq, lat_out, req_idx, topk_buf, ctx):
        alloc_rows.append(ctx.ws_buf.untyped_storage().nbytes() // (48 * 2))

    monkeypatch.setattr(target, "_attn_ctx", _capture_attn_ctx)
    L0 = SimpleNamespace(
        index=0,
        kv_source=0,
        owner=False,
        rope=False,
        nope=16,
        indexer=None,
        wq="wq",
        wq_s=None,
        ssmax_s=None,
        ssmax_b=None,
        k_b=None,
        v_b_t=None,
        wo="wo",
        wo_s=None,
    )
    for ctx_case in (ctx_normal, ctx_est):
        target._attention(
            {},
            L0,
            x,
            pos,
            req_idx,
            topk_buf,
            nope_lat,
            ctx_case,
            300,
            False,
            True,
            pad_heads=True,
            fuse_vup_wo=False,
        )
    assert alloc_rows == [500, 1024]


def test_prefill_fused_lamport_quant_and_inplace_add_routing(monkeypatch) -> None:
    """PrefillTarget uses allreduce_add_rmsnorm_nvfp4, allreduce_add2_rmsnorm (<=3072), and in-place add (>3072)."""
    calls: list[tuple[str, int]] = []
    saved_routed: list[torch.Tensor] = []

    def _fake_ar_nvfp4(partial, residual, weight, gscale, ws, **kw):
        rows = partial.shape[0]
        calls.append(("ar_nvfp4", rows))
        return (
            partial + 1.0,
            torch.zeros((rows, 32), dtype=torch.uint8),
            torch.zeros((rows * 4,), dtype=torch.float8_e4m3fn),
        )

    def _fake_ar_add2(routed, shared, residual, weight, out, ws):
        calls.append(("ar_add2", routed.shape[0]))
        out.copy_(routed + shared)
        return out

    def _fake_ar_plain(partial, residual, weight, out, ws, **kw):
        calls.append(("ar_plain", partial.shape[0]))
        if saved_routed:
            assert partial.data_ptr() == saved_routed[-1].data_ptr()
        out.copy_(partial)
        return out

    monkeypatch.setattr(M, "allreduce_add_rmsnorm_nvfp4", _fake_ar_nvfp4)
    monkeypatch.setattr(M, "allreduce_add2_rmsnorm", _fake_ar_add2)
    monkeypatch.setattr(M, "cute_dsl_allreduce_add_rmsnorm", _fake_ar_plain)
    monkeypatch.setattr(M, "flashinfer_rmsnorm", lambda h, w, eps, *, use_pdl=None: h)

    for rows, expected_post_moe in ((16, "ar_add2"), (M._LAMPORT_ONE_SHOT_ROWS + 1, "ar_plain")):
        calls.clear()
        saved_routed.clear()
        target = _make_prefill_target(num_layers=1)
        target._embed = torch.zeros((4, 64), dtype=torch.bfloat16)
        target._norm0 = torch.ones(64, dtype=torch.bfloat16)
        target._layers = [
            SimpleNamespace(
                index=0,
                ffn_norm=torch.ones(64, dtype=torch.bfloat16),
                next_norm=torch.ones(64, dtype=torch.bfloat16),
                moe=SimpleNamespace(gscale=torch.ones(1, dtype=torch.float32)),
            )
        ]
        monkeypatch.setattr(
            target,
            "step_args",
            lambda _md, r=rows: dict(
                num_tokens=r,
                num_ctx_tokens=0,
                skip_ctx=True,
                skip_gen=True,
                req_idx_per_token=torch.zeros(r, dtype=torch.int32),
                topk_indices_buffer=torch.zeros((r, 8), dtype=torch.int32),
            ),
        )
        monkeypatch.setattr(
            target,
            "_attention",
            lambda *a, r=rows, **kw: torch.ones((r, 64), dtype=torch.bfloat16),
        )

        def _fake_mlp(o, L, xq, xs, *, shared_buf=None):
            routed = torch.full_like(o, 2.0)
            shared = torch.full_like(o, 3.0)
            saved_routed.append(routed)
            return routed, shared

        monkeypatch.setattr(target, "_mlp", _fake_mlp)
        h = torch.zeros((rows, 64), dtype=torch.bfloat16)
        out = target.forward(
            SimpleNamespace(),
            position_ids=torch.arange(rows, dtype=torch.int32),
            inputs_embeds=h,
        )
        assert calls == [("ar_nvfp4", rows), (expected_post_moe, rows)]
        assert torch.all(out == 5.0)


def test_allreduce_add_rmsnorm_nvfp4_uses_twoshot_quant_when_available(monkeypatch) -> None:
    """CuteDslAllreduceAddRmsnormNvfp4 dispatches >ONE_SHOT_ROWS to workspace.fused_twoshot_quant."""
    launched = []

    def _fake_twoshot_quant(partial, residual, weight, gscale, norm, codes, scales, res_out, *t):
        launched.append((partial.shape[0], codes.shape, scales.shape, res_out is residual))
        norm.fill_(1.0)
        codes.fill_(2)
        scales.fill_(3)

    monkeypatch.setattr(ar_mod, "tail", lambda ws, fused: [])
    ws = SimpleNamespace(
        hidden=64,
        max_rows=4096,
        fused_quant=None,
        fused_quant_skip_publish=None,
        fused_twoshot_quant=_fake_twoshot_quant,
    )
    rows = ar_mod.ONE_SHOT_ROWS + 4
    partial = torch.zeros((rows, 64), dtype=torch.bfloat16)
    residual = torch.zeros_like(partial)
    weight = torch.ones(64, dtype=torch.bfloat16)
    gscale = torch.ones(1, dtype=torch.float32)

    norm, codes, scales = ar_mod.allreduce_add_rmsnorm_nvfp4(partial, residual, weight, gscale, ws)
    assert launched == [(rows, (rows, 32), (rows, 4), True)]
    assert norm.dtype == torch.bfloat16 and codes.dtype == torch.uint8
    assert scales.dtype == torch.float8_e4m3fn and scales.shape == (rows * 4,)
