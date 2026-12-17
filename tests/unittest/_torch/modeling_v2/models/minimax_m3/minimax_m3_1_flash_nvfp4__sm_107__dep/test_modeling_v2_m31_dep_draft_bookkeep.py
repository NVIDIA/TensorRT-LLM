# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_DRAFT_BOOKKEEP on CPU stubs: install arms each item only where its op and preconditions are there; DEP_RNG_PAIR
is the in-tree per-request RNG expansion; DEP_PROLOGUE_ONE runs the rewind, refresh and fill in the inputs launch."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
    draft_bookkeep as dbk,
)

pytestmark = pytest.mark.cpu_only


class _Worker:
    def __init__(self, force=0.0, fused_store=True, fused_advance=True):
        self.force_num_accepted_tokens = force
        self._fused_ctx_store = object() if fused_store else None
        self._fused_ctx_advance = object() if fused_advance else None
        self.refresh = None
        self.int32 = None

    def enable_fused_ctx_len_refresh(self, refresh):
        self.refresh = refresh
        return refresh is not None

    def enable_int32_accept_counts(self, tag):
        self.int32 = tag if self._fused_ctx_store and self._fused_ctx_advance else None
        return self.int32 is not None

    def _apply_force_accepted_tokens(self, *a, **k):
        return "stock"

    def _ensure_force_accept_rng_state(self, device):
        self.ensured = device


def _patch(monkeypatch, available=True):
    monkeypatch.setattr(dbk._spec_bk, "available", lambda: available)
    folds = []
    monkeypatch.setattr(dbk, "fold_k_norm_weight", lambda on: folds.append(on) or on)
    monkeypatch.setattr(dbk, "fold_k_norm_in_store", lambda on: on)
    return folds


def test_items_arm_with_their_ops_and_preconditions(monkeypatch):
    folds = _patch(monkeypatch)
    w = _Worker(force=0.0)
    state = dbk.install(w, 3, torch.device("cpu"))
    assert state == {
        "CTXLEN_FUSE": True,
        "FORCEVEC_CUDA": False,
        "DEP_INT32_ACCEPT": True,
        "DEP_KNORM_FOLD": True,
        "DEP_OWN_NOISE": False,  # the test worker has no fused drafter inputs
        "DEP_KNORM_STORE": True,
        "KV_REWIND_APPLY": False,
        "DEP_RNG_PAIR": False,
        "DEP_PROLOGUE_ONE": False,  # the test worker has no rewind / inputs hooks
        "DEP_ADV_IDX": False,  # no draft model given
    }
    assert callable(w.refresh) and w.int32 and folds == [True]
    assert type(w) is _Worker  # no fractional forced count: the class stays
    _patch(monkeypatch, available=False)
    w = _Worker(fused_store=False)
    state = dbk.install(w, 0, torch.device("cpu"))
    assert (
        not state["CTXLEN_FUSE"] and not state["DEP_INT32_ACCEPT"] and not state["DEP_KNORM_FOLD"]
    )


class _SpecMeta:
    """The fields the per-request RNG expansion reads (accept slot 15, draft slot 8, as K = 7)."""

    def __init__(self, n, seed):
        g = torch.Generator().manual_seed(seed)
        self.request_seeds = torch.randint(0, 1 << 62, (n + 3,), generator=g)
        self.request_offsets = torch.randint(-(1 << 62), 1 << 62, (n + 3,), generator=g)
        self.rng_accept_slot = 15

    def rng_draft_slot(self, step):
        return 8 + step


class _RngWorker:
    """The in-tree expansion (SpecWorkerBase._rng_state_per_request) and a step that asks for the accept rows, then the
    draft block's rows."""

    from tensorrt_llm._torch.speculative.interface import SpecWorkerBase as _Base

    _rng_state_per_request = _Base._rng_state_per_request

    def _forward_impl(self, sm, start, end):
        accept = self._rng_state_per_request(sm, start, end, slot=sm.rng_accept_slot)
        draft = self._rng_state_per_request(sm, start, end, slot=sm.rng_draft_slot(0))
        block = self._rng_state_per_request(sm, start, end, repeat=7, slot=sm.rng_draft_slot(0))
        return accept, draft, block


def test_rng_pair_is_the_in_tree_expansion(monkeypatch):
    """DEP_RNG_PAIR: the accept and draft rows of a step equal the in-tree ones (int64 wrap included), the draft call
    reads the accept call's second row (no add of its own), and a draft call without this forward's accept falls
    back."""
    _patch(monkeypatch)
    stock, paired = _RngWorker(), _RngWorker()
    assert dbk._with_rng_pair(paired) and isinstance(paired, dbk.RngPairMixin)
    assert dbk._with_rng_pair(paired)  # idempotent
    for n, start in ((10, 0), (8, 0), (5, 2)):
        sm = _SpecMeta(n, n + start)
        want = stock._forward_impl(sm, start, start + n)
        got = paired._forward_impl(sm, start, start + n)
        for w, x in zip(want, got):
            assert torch.equal(w[0], x[0]) and torch.equal(w[1], x[1])
        assert paired._rngpair_kept is None
    sm = _SpecMeta(4, 1)
    adds = []
    real_add = torch.add
    monkeypatch.setattr(torch, "add", lambda *a, **k: adds.append(1) or real_add(*a, **k))
    paired._rngpair_kept = None
    accept = paired._rng_state_per_request(sm, 0, 4, slot=15)
    draft = paired._rng_state_per_request(sm, 0, 4, slot=8)
    assert len(adds) == 1 and draft[1].data_ptr() != accept[1].data_ptr()
    lone = paired._rng_state_per_request(sm, 0, 4, slot=8)  # nothing kept: the in-tree expansion
    assert torch.equal(lone[1], stock._rng_state_per_request(sm, 0, 4, slot=8)[1])


class _P1Attn:
    """Attention metadata whose spec-dec update is the host-only base hook."""

    from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata as _AM

    update_for_spec_dec = _AM.update_for_spec_dec
    num_contexts = 0

    def __init__(self, n):
        self.kv_lens_cuda = torch.zeros(n + 2, dtype=torch.int32)
        self._seq_lens_cuda = torch.zeros(n + 2, dtype=torch.int32)


class _P1Worker:
    """The DFlash worker's drafter-start call order (rewind hook, metadata update, refresh hook, inputs hook, the
    sequence-length fill) on CPU tensors."""

    def __init__(self, rewind, refresh, inputs):
        self._fused_kv_rewind = rewind
        self._fused_ctx_len_refresh = refresh
        self._fused_drafter_inputs = inputs
        self.fills = 0

    def enable_fused_ctx_len_refresh(self, refresh):
        return True  # keeps the recording refresh

    def _prepare_kv_for_draft_forward(self, attn_metadata, num_accepted, nc, bs):
        self.amount = self._fused_kv_rewind(num_accepted, attn_metadata.kv_lens_cuda, nc, bs)
        attn_metadata.update_for_spec_dec()

    def _gen_seq_lens_stored(self, attn_metadata, nc, ng, tpr):
        return False

    def prepare_1st_drafter_inputs(
        self, *, attn_metadata, num_accepted, slots, ctx_len, stored, pos
    ):
        n = num_accepted.shape[0]
        assert self._fused_ctx_len_refresh(ctx_len, stored, slots, pos, 0, 8, 100, n)
        out = self._fused_drafter_inputs(
            "embed", "acc", num_accepted, slots, ctx_len, 100, 5, None, 7, 8
        )
        if not self._gen_seq_lens_stored(attn_metadata, 0, n, 8):
            self.fills += 1
        return out


def _p1_setup(monkeypatch, fused_result="FUSED"):
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.dspark import (
        dspark_drafter_inputs as dsi,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.dspark import (
        dspark_glue_install as dsg,
    )

    _patch(monkeypatch)
    calls, fused = [], []
    sa = dsg._strict_accept
    monkeypatch.setattr(sa, "supports_kv_rewind", lambda *a: True)
    monkeypatch.setattr(sa, "is_compiled_kv_rewind", lambda *a: True)

    def spec_kv_rewind(num_accepted, kv_lens, buf, nc, n):
        calls.append(("rewind", nc, n))
        return buf[:n]

    monkeypatch.setattr(sa, "spec_kv_rewind", spec_kv_rewind)

    def inputs(*a):
        calls.append(("inputs",))
        return "STOCK_INPUTS"

    def refresh(*a):
        calls.append(("refresh",))
        return True

    monkeypatch.setattr(dsg, "replicated_embedding_inputs", inputs)
    monkeypatch.setattr(dsg, "replicated_embedding_rows", lambda *a: ("T", "M"))
    monkeypatch.setattr(dsi, "bookkeep_op", lambda: object())

    def bookkeep(*a, **k):
        fused.append((a, k))
        return fused_result

    monkeypatch.setattr(dsi, "drafter_inputs_bookkeep", bookkeep)
    rewind = object.__new__(dsg.KvRewind)
    rewind.buf = torch.zeros(16, dtype=torch.int32)
    w = _P1Worker(rewind, refresh, inputs)
    state = dbk.install(w, 0, torch.device("cpu"))
    return w, state, calls, fused, rewind.buf


def _p1_step(w, n=4, nc=0):
    attn = _P1Attn(n)
    nacc = torch.full((n,), 3, dtype=torch.int32)
    w._prepare_kv_for_draft_forward(attn, nacc, nc, n + nc)
    out = w.prepare_1st_drafter_inputs(
        attn_metadata=attn,
        num_accepted=nacc,
        slots=torch.arange(n),
        ctx_len=torch.zeros(8, dtype=torch.int64),
        stored=torch.ones(8, dtype=torch.bool),
        pos=torch.arange(64, dtype=torch.int32),
    )
    return attn, out


def test_prologue_one_runs_the_rewind_refresh_and_fill_in_the_inputs_launch(monkeypatch):
    w, state, calls, fused, buf = _p1_setup(monkeypatch)
    assert state["DEP_PROLOGUE_ONE"] and type(w).__name__.startswith("DepP1")
    attn, out = _p1_step(w)
    assert out == "FUSED" and calls == [] and w.fills == 0
    assert w.amount.data_ptr() == buf.data_ptr() and w.amount.shape == (4,)
    ((a, k),) = fused
    assert k["kv_lens"] is attn.kv_lens_cuda and k["rewind"] is buf
    assert k["seq_lens"] is attn._seq_lens_cuda and k["seq_value"] == 8
    assert a[9:14] == (a[9], a[10], 0, 8, 100) and a[5:7] == ("T", "M")
    assert w._p1_kv is None and w._p1_ref is None


def test_k_norm_weight_setting_turns_the_in_store_norm_off(monkeypatch):
    """Every target that uses the context store sets the weight fold when it loads, so a model loaded after DEP gets
    the stock k_norm unless it arms the in-store norm itself."""
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.dspark import (
        dspark_ctx_store as store,
    )

    monkeypatch.setattr(store, "_fold_w", [False])
    monkeypatch.setattr(store, "_norm_in_store", [True])
    assert store.fold_k_norm_weight(True)
    assert store._norm_in_store == [False]
