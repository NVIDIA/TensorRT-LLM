# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests of the rejection-sampling NaN guard (``speculative/rs_guard.py``).

* finite target rows are never written (bitwise), so the rejection sampler's outputs and acceptance are unchanged;
* a non-finite or all-zero row becomes a point mass on its position's draft token, and every emitted id is in range;
* emitted ids outside [0, vocab) are replaced by the draft token of their position, -1 padding is left alone;
* the device counters count rows, request-steps, distinct requests (slot latch, re-armed by ``note_slots``) and
  padding rows separately.

The CPU tests run the torch twins; the CUDA tests run the Triton kernels against them; the flashinfer tests run
``rejection_sampling_one_model`` (``chain_speculative_sampling``) with and without the guard.
"""

import types

import pytest
import torch

from tensorrt_llm._torch.speculative import rs_guard

K = 7
V = 3000  # not a multiple of the kernel's block: exercises the masked tail

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _probs(g, device, *, top_k=64, seed=0):
    """Top-k renormalized softmax rows [g, K + 1, V] (exact zeros outside the top-k), float32."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    logits = torch.randn(g, K + 1, V, generator=gen) * 3
    kth = logits.topk(top_k, dim=-1).values[..., -1:]
    logits = logits.masked_fill(logits < kth, float("-inf"))
    return torch.softmax(logits, dim=-1).to(device)


def _drafts(g, device, seed=1):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(0, V, (g, K), generator=gen, dtype=torch.int32).to(device)


@pytest.fixture
def fresh_state(monkeypatch):
    monkeypatch.setattr(rs_guard, "AUDIT_S", 0.0)
    monkeypatch.setattr(rs_guard, "_STATE", None)
    yield
    rs_guard._STATE = None


def _devices():
    return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", _devices())
def test_finite_rows_bitwise_untouched(device):
    probs = _probs(6, device)
    before = probs.clone()
    out, row_bad = rs_guard.sanitize_target_probs(probs, _drafts(6, device))
    assert out.data_ptr() == probs.data_ptr()
    assert torch.equal(out.view(torch.int32), before.view(torch.int32))
    assert int(row_bad.sum()) == 0


@pytest.mark.parametrize("device", _devices())
def test_degenerate_rows_become_point_mass(device):
    g = 4
    probs = _probs(g, device)
    drafts = _drafts(g, device)
    probs[0, 0] = float("nan")  # whole row NaN (what a NaN logits row gives)
    probs[1, 3, 17] = float("nan")  # one NaN entry
    probs[2, 5, 9] = float("inf")
    probs[3, K] = 0.0  # all-zero bonus row
    keep = probs.clone()
    out, row_bad = rs_guard.sanitize_target_probs(probs, drafts)
    bad = {(0, 0), (1, 3), (2, 5), (3, K)}
    assert row_bad.view(g, K + 1).nonzero().tolist() == sorted([list(b) for b in bad])
    for b in range(g):
        for p in range(K + 1):
            if (b, p) in bad:
                tok = int(drafts[b, min(p, K - 1)])
                expect = torch.zeros(V, device=device)
                expect[tok] = 1.0
                assert torch.equal(out[b, p], expect)
            else:
                assert torch.equal(out[b, p].view(torch.int32), keep[b, p].view(torch.int32))


@cuda
def test_kernel_matches_reference():
    g = 5
    probs = _probs(g, "cuda", seed=3)
    probs[1, 2] = float("nan")
    probs[3, 0, 5] = float("-inf")
    probs[4, 6] = 0.0
    drafts = _drafts(g, "cuda", seed=4)
    drafts[4, 6] = V + 10  # an out-of-range draft id falls back to token 0
    ref = probs.cpu().clone()
    ref_bad = torch.empty(g * (K + 1), dtype=torch.int8)
    rs_guard._sanitize_reference(ref, drafts.cpu(), ref_bad)
    out, row_bad = rs_guard.sanitize_target_probs(probs, drafts)
    torch.cuda.synchronize()
    assert torch.equal(row_bad.cpu(), ref_bad)
    assert torch.equal(out.cpu().view(torch.int32), ref.view(torch.int32))


@pytest.mark.parametrize("device", _devices())
def test_guard_replaces_only_out_of_range_emitted_ids(device):
    g = 3
    drafts = _drafts(g, device)
    acc = torch.full((g, K + 1), -1, dtype=torch.int32, device=device)
    acc[0, 0] = -123456  # the uninitialized fallback, rejected at position 0
    acc[1, :3] = drafts[1, :3]
    acc[1, 3] = 2**31 - 7  # rejected at position 3, positive garbage
    acc[2, :] = torch.cat([drafts[2], drafts[2, -1:]])  # all accepted + a bonus
    n = torch.tensor([1, 4, K + 1], dtype=torch.int32, device=device)
    row_bad = torch.zeros(g * (K + 1), dtype=torch.int8, device=device)
    before = acc.clone()
    rs_guard.guard_emitted_ids(acc, n, drafts, row_bad, None, 0, V)
    expect = before.clone()
    expect[0, 0] = drafts[0, 0]
    expect[1, 3] = drafts[1, 3]
    assert torch.equal(acc, expect)  # -1 padding past n untouched, in-range ids untouched
    # forced acceptance: positions 1..K count as emitted
    acc2 = before.clone()
    acc2[0, 1:] = drafts[0]
    acc2[0, 2] = V  # out of range
    rs_guard.guard_emitted_ids(acc2, n, drafts, row_bad, None, 0, V, forced=True)
    assert int(acc2[0, 2]) == int(drafts[0, 2])
    assert bool(((acc2[:, :1] >= 0) & (acc2[:, :1] < V)).all())


@pytest.mark.parametrize("device", _devices())
def test_counters_requests_and_latch(device, fresh_state):
    num_slots = 9  # 8 slots + the dummy row
    dummy = 8
    st = rs_guard.ensure_state(device, num_slots)
    assert st is not None
    g = 3
    drafts = _drafts(g, device)
    slots = torch.tensor([2, 5, dummy], dtype=torch.long, device=device)
    reqs = [types.SimpleNamespace(py_request_id=100 + i, py_client_id=i) for i in range(g)]
    rs_guard.note_slots(reqs, slots.tolist(), dummy)

    def step(bad_rows):
        probs = _probs(g, device)
        for b, p in bad_rows:
            probs[b, p] = float("nan")
        probs, row_bad = rs_guard.sanitize_target_probs(probs, drafts)
        acc = torch.cat([drafts, drafts[:, -1:]], dim=1).contiguous()
        n = torch.full((g,), K + 1, dtype=torch.int32, device=device)
        rs_guard.guard_emitted_ids(acc, n, drafts, row_bad, slots, dummy, V)
        if device == "cuda":
            torch.cuda.synchronize()
        return [int(x) for x in st.counts.cpu()]

    c = step([(0, 0), (0, 1), (2, 0)])  # request 0: 2 rows; the dummy: 1 padding row
    assert c[rs_guard.ROWS] == 2 and c[rs_guard.REQUEST_STEPS] == 1 and c[rs_guard.REQUESTS] == 1
    assert c[rs_guard.PAD_ROWS] == 1 and c[rs_guard.CALLS] == 1 and c[rs_guard.OOR_IDS] == 0
    c = step([(0, 3)])  # same request again: a request-step, not a new request
    assert c[rs_guard.REQUEST_STEPS] == 2 and c[rs_guard.REQUESTS] == 1
    # a new request takes slot 2: its latch is re-armed
    reqs[0] = types.SimpleNamespace(py_request_id=200, py_client_id=7)
    rs_guard.note_slots(reqs, slots.tolist(), dummy)
    c = step([(0, 0), (1, 1)])
    assert c[rs_guard.REQUESTS] == 3 and c[rs_guard.REQUEST_STEPS] == 4 and c[rs_guard.ROWS] == 5
    if device == "cuda":
        torch.cuda.synchronize()
    assert [int(x) for x in st.host_counts] == c  # the pinned mirror


def test_disabled_is_a_no_op(monkeypatch):
    monkeypatch.setattr(rs_guard, "ENABLED", False)
    probs = _probs(2, "cpu")
    probs[0, 0] = float("nan")
    before = probs.clone()
    out, row_bad = rs_guard.sanitize_target_probs(probs, _drafts(2, "cpu"))
    assert row_bad is None and out is probs
    assert torch.equal(out.view(torch.int32), before.view(torch.int32))


# ---- through flashinfer's chain_speculative_sampling -----------------------------------------------------------------


def _flashinfer_rs():
    try:
        from tensorrt_llm._torch.speculative.interface import rejection_sampling_one_model
    except Exception as e:  # pragma: no cover - environment dependent
        pytest.skip(f"rejection_sampling_one_model unavailable: {e}")
    return rejection_sampling_one_model


def _draft_probs(g, drafts):
    """Draft distributions over 16 candidates that include the draft token, never a point mass."""
    gen = torch.Generator(device="cpu").manual_seed(7)
    q = torch.zeros(g, K, V)
    for b in range(g):
        for p in range(K):
            cands = torch.randperm(V, generator=gen)[:16]
            cands[0] = int(drafts[b, p])
            q[b, p, cands] = torch.softmax(torch.randn(16, generator=gen), dim=0)
    return q.cuda()


@cuda
def test_rs_finite_inputs_bitwise_unchanged():
    rs = _flashinfer_rs()
    g = 16
    drafts = _drafts(g, "cuda")
    dp = _draft_probs(g, drafts)
    tp = _probs(g, "cuda", seed=11)
    plain_acc, plain_n = rs(dp, drafts, tp.clone(), deterministic=True, seed=1234, offset=0)
    tp2, row_bad = rs_guard.sanitize_target_probs(tp.clone(), drafts)
    acc, n = rs(dp, drafts, tp2, deterministic=True, seed=1234, offset=0)
    rs_guard.guard_emitted_ids(acc, n, drafts, row_bad, None, 0, V)
    torch.cuda.synchronize()
    assert torch.equal(acc, plain_acc) and torch.equal(n, plain_n)


@cuda
def test_rs_nan_rows_emit_in_range_ids():
    rs = _flashinfer_rs()
    g = 32
    drafts = _drafts(g, "cuda")
    dp = _draft_probs(g, drafts)
    tp = _probs(g, "cuda", seed=12)
    tp[::2] = float("nan")  # every other request: a NaN target forward (all K + 1 rows)
    tp2, row_bad = rs_guard.sanitize_target_probs(tp, drafts)
    acc, n = rs(dp, drafts, tp2, deterministic=True, seed=99, offset=0)
    rs_guard.guard_emitted_ids(acc, n, drafts, row_bad, None, 0, V)
    torch.cuda.synchronize()
    for b in range(g):
        emitted = acc[b, : int(n[b])]
        assert bool(((emitted >= 0) & (emitted < V)).all()), (b, acc[b].tolist(), int(n[b]))
        if b % 2 == 0:
            # point masses on the drafts (p < 1): every draft accepted, the bonus on the last draft token
            assert int(n[b]) == K + 1
            assert acc[b, :K].tolist() == drafts[b].tolist()


@pytest.mark.parametrize("device", _devices())
def test_dummy_request_in_a_real_slot_counts_as_padding(device, fresh_state):
    """Attention-DP pad / CUDA-graph dummies run with a real seq slot (py_request_id 0); their garbage rows are
    padding, not a request hit."""
    st = rs_guard.ensure_state(device, 9)
    g = 2
    drafts = _drafts(g, device)
    slots = torch.tensor([3, 4], dtype=torch.long, device=device)
    reqs = [
        types.SimpleNamespace(py_request_id=0, py_client_id=None, is_dummy=True),
        types.SimpleNamespace(py_request_id=11, py_client_id=5, is_dummy=False),
    ]
    rs_guard.note_slots(reqs, slots.tolist(), 8)
    probs = _probs(g, device)
    probs[0, 0] = float("nan")
    probs, row_bad = rs_guard.sanitize_target_probs(probs, drafts)
    acc = torch.cat([drafts, drafts[:, -1:]], dim=1).contiguous()
    rs_guard.guard_emitted_ids(
        acc, torch.full((g,), K + 1, dtype=torch.int32, device=device), drafts, row_bad, slots, 8, V
    )
    if device == "cuda":
        torch.cuda.synchronize()
    c = [int(x) for x in st.counts.cpu()]
    assert c[rs_guard.REQUESTS] == 0 and c[rs_guard.ROWS] == 0 and c[rs_guard.PAD_ROWS] == 1
    assert 3 not in st.owner
