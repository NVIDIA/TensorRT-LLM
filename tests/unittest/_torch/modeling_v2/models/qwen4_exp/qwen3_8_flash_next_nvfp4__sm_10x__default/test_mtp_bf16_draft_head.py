# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused BF16 draft head (`_MtpBf16DraftHead`) wiring and `DraftModel` promotion-flag guards.

Stand-ins throughout; no GPU kernel runs.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default import (  # noqa: E501
    modeling as M,
)

pytestmark = pytest.mark.cpu_only


class _FakeBf16DraftHead:
    """Stand-in for `BF16DraftHead` recording `sample` arguments."""

    def __init__(self, lm_head, max_rows: int = 8) -> None:
        self.lm_head = lm_head
        self.max_rows = max_rows
        self.calls = []

    def supports(self, rows: int) -> bool:
        return 1 <= rows <= self.max_rows

    def serves(self, lm_head) -> bool:
        return lm_head is self.lm_head

    def sample(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        self.calls.append((x, out))
        tokens = torch.arange(x.shape[0], dtype=torch.int32)
        if out is None:
            return tokens
        out.copy_(tokens)
        return out


class _FakeLMHead:
    def __init__(self, tp_size: int = 4, padding_size: int = 0) -> None:
        self.tp_size = tp_size
        self.padding_size = padding_size
        self.weight = SimpleNamespace(data=torch.zeros(4, 8, dtype=torch.bfloat16), device="cpu")


def test_mtp_bf16_draft_head_supports_serves_and_sample(monkeypatch):
    core = SimpleNamespace(tag="core")
    lm_head = _FakeLMHead()
    other_head = _FakeLMHead()
    bf16_head = _FakeBf16DraftHead(lm_head, max_rows=8)
    head = M._MtpBf16DraftHead(core, bf16_head)

    assert head.max_rows == 8
    assert head.supports(1) and head.supports(8)
    assert not head.supports(0) and not head.supports(9)
    assert head.serves(lm_head)
    assert not head.serves(other_head)

    final_calls = []

    def fake_mtp_head_final(got_core, hidden_states):
        final_calls.append((got_core, hidden_states))
        return torch.ones((hidden_states.shape[0], 16), dtype=torch.bfloat16)

    monkeypatch.setattr(M, "_mtp_head_final", fake_mtp_head_final)

    hs = torch.zeros((4, 64), dtype=torch.bfloat16)
    tokens = head.sample(hs)
    assert tokens.dtype == torch.int32 and torch.equal(tokens, torch.arange(4, dtype=torch.int32))
    assert len(final_calls) == 1 and final_calls[0][0] is core and final_calls[0][1] is hs
    assert len(bf16_head.calls) == 1
    got_final, got_out = bf16_head.calls[0]
    assert got_final.shape == (4, 16) and got_final.dtype == torch.bfloat16 and got_out is None

    out_buf = torch.full((4,), -1, dtype=torch.int32)
    ret = head.sample(hs, out=out_buf)
    assert ret is out_buf
    assert torch.equal(out_buf, torch.arange(4, dtype=torch.int32))
    assert bf16_head.calls[1][1] is out_buf


@pytest.mark.parametrize(
    "case, tp_size, vocab_sharded, padding_size, build_returns, expect_built",
    [
        ("tp4-sharded", 4, True, 0, True, True),
        ("tp4-not-sharded", 4, False, 0, True, False),
        ("tp1-unsharded", 1, False, 0, True, True),
        ("tp1-padded", 1, False, 16, True, False),
        ("not-lm-head", 4, True, 0, True, False),
        ("builder-declines", 4, True, 0, False, False),
    ],
)
def test_build_mtp_bf16_draft_head_guards(
    monkeypatch, case, tp_size, vocab_sharded, padding_size, build_returns, expect_built
):
    import tensorrt_llm._torch.modules.bf16_draft_head as bdh
    import tensorrt_llm._torch.speculative.vocab_parallel as vp

    monkeypatch.setattr(M, "LMHead", _FakeLMHead)
    monkeypatch.setattr(vp, "is_vocab_sharded_lm_head", lambda head: vocab_sharded)

    built_args = []

    def fake_build(lm_head, key_exchange):
        built_args.append((lm_head, key_exchange))
        return _FakeBf16DraftHead(lm_head) if build_returns else None

    monkeypatch.setattr(bdh, "build_bf16_draft_head", fake_build)

    core = SimpleNamespace()
    lm_head = (
        object()
        if case == "not-lm-head"
        else _FakeLMHead(tp_size=tp_size, padding_size=padding_size)
    )
    exchange = object() if tp_size > 1 else None
    worker = SimpleNamespace(key_exchange=exchange)

    result = M._build_mtp_bf16_draft_head(core, lm_head, worker)
    if expect_built:
        assert isinstance(result, M._MtpBf16DraftHead)
        assert result.core is core
        assert built_args == [(lm_head, exchange)]
    else:
        assert result is None
        if case in ("tp4-not-sharded", "tp1-padded", "not-lm-head"):
            assert built_args == []


@pytest.mark.parametrize("mode", ["tep4-free", "dep4-shard-taken", "tp1-one-rank"])
def test_post_load_weights_wires_bf16_draft_head(monkeypatch, mode):
    cls = M.ModelingV2Qwen38FlashNextNvfp4Sm10xDefault
    shell = cls.__new__(cls)
    torch.nn.Module.__init__(shell)
    shell.model = SimpleNamespace(post_load_weights=lambda: None)
    shell.lm_head = _FakeLMHead(tp_size=1 if mode == "tp1-one-rank" else 4)
    shell.one_rank = mode == "tp1-one-rank"
    shell._dp_head_shard = None
    worker = SimpleNamespace(is_mtp_eagle=True, draft_head=None, key_exchange=object())
    shell.spec_worker = worker

    built_tp1 = []
    monkeypatch.setattr(
        M.DecoderModelForCausalLM, "post_load_weights", lambda self: None, raising=False
    )
    monkeypatch.setattr(shell, "_build_heads", lambda w: built_tp1.append(w))

    sentinel_dp = object()

    def fake_dp_shard(sh, dev):
        if mode == "dep4-shard-taken":
            sh.spec_worker.draft_head = sentinel_dp
            return object()
        return None

    bf16_calls = []

    def fake_mtp_bf16(core, lm_head, w):
        bf16_calls.append((core, lm_head, w))
        return M._MtpBf16DraftHead(core, _FakeBf16DraftHead(lm_head))

    monkeypatch.setattr(M, "_dp_head_shard_build", fake_dp_shard)
    monkeypatch.setattr(M, "_build_mtp_bf16_draft_head", fake_mtp_bf16)

    shell.post_load_weights()

    if mode == "tep4-free":
        assert isinstance(worker.draft_head, M._MtpBf16DraftHead)
        assert len(bf16_calls) == 1
        assert not built_tp1
    elif mode == "dep4-shard-taken":
        assert worker.draft_head is sentinel_dp
        assert bf16_calls == []
    else:
        assert len(built_tp1) == 1
        assert worker.draft_head is None
        assert bf16_calls == []


def test_draft_model_promotion_flags():
    pos_trunk = torch.zeros(4, dtype=torch.int32)
    pos_draft = torch.zeros(4, dtype=torch.int32)
    cm_trunk, cm_draft = object(), object()

    # Unbound -> False; single-DP (`dp_size <= 1`, e.g. TP1/TEP) enables beside promotion.
    core = SimpleNamespace(
        dp_size=1,
        _bound=None,
        _draft_bound=None,
        hot_compact_index=False,
        spec_rollback=SimpleNamespace(_compact=False),
    )
    draft = M.DraftModel(core, lm_head=None, logits_processor=None)
    assert draft.promotes_target_state_beside is True
    assert draft.promotes_beside_without_multi_stream is True
    assert draft.commits_auxiliary_state_beside is False

    # Attention-DP (`dp_size > 1`, e.g. DEP8) keeps inline target-state promotion.
    core.dp_size = 8
    assert draft.promotes_target_state_beside is False
    assert draft.promotes_beside_without_multi_stream is False
    core.dp_size = 1

    # Shared manager / position_cache -> False.
    core._bound = SimpleNamespace(cm=cm_trunk, pools=SimpleNamespace(position_cache=pos_trunk))
    core._draft_bound = SimpleNamespace(cm=cm_trunk, position_cache=pos_trunk)
    assert draft.commits_auxiliary_state_beside is False

    # Distinct manager + distinct position_cache, non-compact -> True.
    core._draft_bound = SimpleNamespace(cm=cm_draft, position_cache=pos_draft)
    assert draft.commits_auxiliary_state_beside is True

    # C1 compact mode (`hot_compact_index` or `spec_rollback._compact`) -> False.
    core.hot_compact_index = True
    assert draft.commits_auxiliary_state_beside is False
    core.hot_compact_index = False
    core.spec_rollback._compact = True
    assert draft.commits_auxiliary_state_beside is False


def test_speculative_rollback_commit_returns_keepalive(monkeypatch):
    """SpeculativeRollback.commit_speculative_states must clear _pending AND return the
    staged dict so Eagle3OneModelWorker keeps main-stream tensors alive past the draft loop
    until wait_event(_promotion_done) during CUDA graph capture."""
    rb = M.SpeculativeRollback()
    rb._planes = (torch.zeros(1, dtype=torch.int64), torch.zeros(1, dtype=torch.int64), 1)
    pending = {
        "n": 1,
        "p": 4,
        "num_contexts": 0,
        "fused": True,
        "staged_layers": 1,
        "pages": torch.zeros(4, dtype=torch.int64),
        "within": torch.zeros(4, dtype=torch.int64),
        "position": (torch.zeros(2, 4, 3), torch.zeros(4, 3)),
        "ngram_pool": torch.zeros(2, 2, dtype=torch.int64),
        "ngram_stream": torch.zeros(1, 6, dtype=torch.int64),
        "conv_pool": torch.zeros(2, 4, 2),
        "conv_prev": torch.zeros(1, 4, 2),
        "conv_x": torch.zeros(1, 4, 4),
        "index_all": torch.zeros(1, 4, 4),
    }
    rb._pending = pending
    called = []
    monkeypatch.setattr(M, "spec_rollback_commit", lambda *a, **kw: called.append(a))

    retained = rb.commit_speculative_states(
        torch.tensor([2], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        num_contexts=0,
    )
    assert rb._pending is None
    assert retained is pending
    assert len(called) == 1


def test_auxiliary_commit_retains_keepalive_when_manager_raises():
    """If kv_cache_manager.on_speculative_acceptance raises after handler commit,
    the caller-owned retained list still holds the staged dict until stream join."""
    from tensorrt_llm._torch.speculative.eagle3 import Eagle3OneModelWorker
    from tensorrt_llm._torch.speculative.interface import SpeculativeAcceptance

    worker = object.__new__(Eagle3OneModelWorker)
    staged = {"pages": torch.zeros(2, dtype=torch.int64)}
    handler = SimpleNamespace(commit_speculative_states=lambda *a: staged)
    worker._auxiliary_state_handlers = [handler]

    def fail_manager(*a):
        raise RuntimeError("aux manager failed")

    attn_md = SimpleNamespace(
        mamba_metadata=SimpleNamespace(state_indices=torch.zeros(2, dtype=torch.int32)),
        kv_cache_manager=SimpleNamespace(on_speculative_acceptance=fail_manager),
    )
    acc = SpeculativeAcceptance(
        attn_metadata=attn_md,
        num_accepted_tokens=torch.ones(1, dtype=torch.int32),
        num_contexts=0,
        num_gens=1,
    )
    retained: list[object] = []
    with pytest.raises(RuntimeError, match="aux manager failed"):
        worker._commit_accepted_auxiliary_state(acc, retained=retained)
    assert retained == [staged]


@pytest.mark.parametrize("layout", ["dep", "tep4"])
@pytest.mark.parametrize("enabled", [False, True])
def test_dep_and_tep_pack_spec_rng_uploads_follows_stepedge_full(monkeypatch, layout, enabled):
    """`TRTLLM_QWEN4_EXP_TEP_STEPEDGE_FULL=1` enables `pack_spec_rng_uploads` on both DEP and TEP
    ranks (while keeping TEP-only hooks off on DEP ranks), and stays off by default."""
    monkeypatch.delenv(M.CTX_COLDIDX_ENV, raising=False)
    monkeypatch.delenv(M.ONE_TIMING_EVENT_ENV, raising=False)
    if enabled:
        monkeypatch.setenv(M.TEP_STEPEDGE_FULL_ENV, "1")
    else:
        monkeypatch.delenv(M.TEP_STEPEDGE_FULL_ENV, raising=False)
    monkeypatch.setattr(M, "_dp_decode_rank", lambda core, device: layout == "dep")
    monkeypatch.setattr(M, "_tep4_layout", lambda core: layout == "tep4")
    monkeypatch.setattr(M, "_is_sm103", lambda device: True)

    core = SimpleNamespace()
    hooks = M._runtime_hooks(None, core)
    assert hooks.pack_spec_rng_uploads is enabled
    assert hooks.spec_small_h2d is (enabled and layout == "tep4")


def test_qsa_gated_compile_skips_unused_ungated_flavour(monkeypatch):
    """Neither `qsa_sparse_gqa_grouped_cute__decode` nor `qsa_paged_sparse_gqa_fp8_verify`
    precompiles an unused ungated flavour when compiling a gated call."""
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention import (
        qsa_paged_sparse_gqa_fp8_verify as fp8_verify,
    )
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention import (
        qsa_sparse_gqa_grouped_cute__decode as grouped_dec,
    )

    q = torch.empty((16, 6, 256), dtype=torch.bfloat16)
    k = torch.empty((8, 1, 32, 256), dtype=torch.float8_e4m3fn)
    v = torch.empty((8, 1, 32, 256), dtype=torch.float8_e4m3fn)
    bt = torch.zeros((4, 16), dtype=torch.int32)
    sel = torch.zeros((16, 2048), dtype=torch.int32)
    req = torch.arange(4, dtype=torch.int32).repeat_interleave(4)
    gate = torch.empty((16, 6 * 256), dtype=torch.bfloat16)

    fake_dl = lambda *_a, **_kw: SimpleNamespace(mark_layout_dynamic=lambda **_k: None)  # noqa: E731
    fake_ptr = lambda *_a, **_kw: None  # noqa: E731
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    verify_gated_flags: list[bool] = []
    monkeypatch.setattr(fp8_verify, "_PLANNED", set())
    monkeypatch.setattr(fp8_verify, "_num_sms", lambda _dev: 152)
    monkeypatch.setattr(fp8_verify, "get_env_enable_pdl", lambda: False)
    monkeypatch.setattr(fp8_verify, "from_dlpack", fake_dl)
    monkeypatch.setattr(fp8_verify, "_ptr", fake_ptr)
    monkeypatch.setattr(
        fp8_verify,
        "_compile_verify",
        lambda key, kw, args: (verify_gated_flags.append(bool(kw["gated"])), lambda *a: None)[1],
    )
    monkeypatch.setattr(fp8_verify, "_compile_merge", lambda *a, **kw: lambda *x: None)
    fp8_verify.fp8_sparse_gqa_verify_grouped(
        q,
        k,
        v,
        bt,
        sel,
        req,
        32,
        256**-0.5,
        4,
        output_gate=gate,
        union_checked=True,
    )
    assert verify_gated_flags and all(verify_gated_flags)

    grouped_gated_flags: list[bool] = []
    monkeypatch.setattr(grouped_dec, "_PLANNED", set())
    monkeypatch.setattr(grouped_dec, "_num_sms", lambda _dev: 152)
    monkeypatch.setattr(grouped_dec, "from_dlpack", fake_dl)
    monkeypatch.setattr(grouped_dec, "_ptr", fake_ptr)
    monkeypatch.setattr(
        grouped_dec,
        "_compile_grouped",
        lambda key, kw, args: (grouped_gated_flags.append(bool(kw["gated"])), lambda *a: None)[1],
    )
    monkeypatch.setattr(grouped_dec, "_compile_merge", lambda *a, **kw: lambda *x: None)
    monkeypatch.setattr(grouped_dec, "_compile_plan", lambda *a, **kw: lambda *x: None)
    grouped_dec.sparse_gqa_grouped(
        q, k, v, bt, sel, req, 32, 256**-0.5, 4, output_gate=gate, min_groups=4, compile_only=True
    )
    assert grouped_gated_flags and all(grouped_gated_flags)
