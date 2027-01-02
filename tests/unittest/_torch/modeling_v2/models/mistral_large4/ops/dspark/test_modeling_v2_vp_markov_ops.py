# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU reference and guard tests for `ops/dspark/vp_markov_ops.py`."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.dspark.vp_markov_ops import (
    local_argmax_softcap,
    local_sample_softcap,
    rnn_markov_add_local_argmax,
    rnn_markov_reduce_input,
    symm_fused_markov_step,
    symm_pair_exchange_reduce,
)
from tensorrt_llm._torch.speculative import vocab_parallel as vp

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

_REQUIRES_SM103_OR_107 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 3), (10, 7)),
    reason="requires SM103 or SM107",
)

VOCAB = 204800
RANK = 512
HIDDEN = 6144


@_REQUIRES_SM103_OR_107
@pytest.mark.parametrize(
    "cell",
    local_argmax_softcap.CELLS,
    ids=[c.why[:48] for c in local_argmax_softcap.CELLS],
)
def test_local_argmax_softcap_cells(cell, certifying) -> None:  # noqa: F811
    certifying(local_argmax_softcap)
    spec = cell.spec
    rows, tp_size, rank = spec["rows"], spec["tp_size"], spec["rank"]
    shard = spec["vocab"] // tp_size
    col_base = rank * shard
    gen = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    local = (torch.randn(rows, shard, device="cuda", generator=gen) * 8.0).to(torch.bfloat16)
    if spec["softcap"] is not None:
        # Saturation tie within the first split: lowest index must win.
        local[0, :] = 0.0
        local[0, 17] = 300.0
        local[0, 129] = 400.0
    ex = vp._PairExchange(None, tp_size, rank)
    layout = ex.layout(rows, shard, local.device)
    ref = local_argmax_softcap.reference(local, col_base, layout, softcap=spec["softcap"])
    got = local_argmax_softcap(local, col_base, layout, softcap=spec["softcap"])
    assert torch.equal(got, ref)


@_REQUIRES_SM103_OR_107
@pytest.mark.parametrize(
    "cell",
    local_sample_softcap.CELLS,
    ids=[c.why[:48] for c in local_sample_softcap.CELLS],
)
def test_local_sample_softcap_cells(cell, certifying) -> None:  # noqa: F811
    certifying(local_sample_softcap)
    spec = cell.spec
    rows, tp_size, rank = spec["rows"], spec["tp_size"], spec["rank"]
    shard = spec["vocab"] // tp_size
    col_base = rank * shard
    gen = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    local = (torch.randn(rows, shard, device="cuda", generator=gen) * 4.0).to(torch.bfloat16)
    temps = torch.full((rows,), spec["temperature"], dtype=torch.float32, device="cuda")
    seeds = torch.full((rows,), 42, dtype=torch.int64, device="cuda")
    offsets = torch.arange(rows, dtype=torch.int64, device="cuda")
    ex = vp._PairExchange(None, tp_size, rank)
    layout = ex.layout(rows, shard, local.device)
    got = local_sample_softcap(
        local, col_base, layout, temps, seeds, offsets, 1e-6, softcap=spec["softcap"]
    )
    ref = local_sample_softcap.reference(
        local, col_base, layout, temps, seeds, offsets, 1e-6, softcap=spec["softcap"]
    )
    if spec["temperature"] <= 1e-6:
        assert torch.equal(got, ref)
    else:
        capped = (
            torch.tanh(local.float() / float(spec["softcap"])) * float(spec["softcap"])
            if spec["softcap"]
            else local.float()
        ).contiguous()
        ref_layout = ex.layout(rows, shard, local.device)
        vp._local_sample_kernel[(rows, ref_layout.splits)](
            capped,
            capped.stride(0),
            shard,
            col_base,
            ref_layout.chunk,
            temps,
            seeds,
            offsets,
            1e-6,
            ref_layout.buffer,
            ref_layout.buffer.stride(0),
            ref_layout.slot0,
            ref_layout.zero_lo,
            ref_layout.zero_hi,
            ZERO_WIDTH=ref_layout.zero_width,
            BLOCK_V=vp._LOCAL_BLOCK_V,
            num_warps=8,
            enable_fp_fusion=not bool(spec["softcap"]),
        )
        assert torch.equal(got, ref_layout.buffer)


@_REQUIRES_SM103_OR_107
@pytest.mark.parametrize(
    "cell",
    rnn_markov_reduce_input.CELLS,
    ids=[c.why[:48] for c in rnn_markov_reduce_input.CELLS],
)
def test_rnn_markov_reduce_input_cells(cell, certifying) -> None:  # noqa: F811
    certifying(rnn_markov_reduce_input)
    spec = cell.spec
    num_reqs = spec["num_reqs"]
    block_size = spec["block_size"]
    step = spec["step"]
    from_anchor = spec["from_anchor"]
    has_state = spec["has_state"]
    build_input = spec["build_input"]
    gen = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    n_slots = 8
    vals = torch.randn(num_reqs, n_slots, device="cuda", generator=gen)
    gidx = torch.randint(0, VOCAB, (num_reqs, n_slots), device="cuda", generator=gen).to(
        torch.float32
    )
    pairs = torch.stack((vals, gidx), dim=-1).reshape(num_reqs, n_slots * 2).contiguous()
    anchor = torch.randint(0, VOCAB, (num_reqs,), dtype=torch.int64, device="cuda", generator=gen)
    if num_reqs > 1:
        anchor[-1] = -1
    emb = (torch.randn(VOCAB, RANK, device="cuda", generator=gen) * 0.1).to(torch.bfloat16)
    state = (
        (torch.randn(num_reqs, RANK, device="cuda", generator=gen) * 0.1).to(torch.bfloat16)
        if has_state
        else None
    )
    step_hidden = (torch.randn(num_reqs, HIDDEN, device="cuda", generator=gen) * 0.1).to(
        torch.bfloat16
    )
    joint_in = torch.zeros(num_reqs, 2 * RANK + HIDDEN, dtype=torch.bfloat16, device="cuda")
    tokens = torch.full((num_reqs, block_size), -1, dtype=torch.int32, device="cuda")
    ref_joint, ref_tokens = rnn_markov_reduce_input.reference(
        pairs,
        n_slots,
        anchor,
        emb,
        state,
        step_hidden,
        joint_in,
        tokens,
        step,
        from_anchor=from_anchor,
        build_input=build_input,
    )
    rnn_markov_reduce_input(
        pairs,
        n_slots,
        anchor,
        emb,
        state,
        step_hidden,
        joint_in,
        tokens,
        step,
        from_anchor=from_anchor,
        build_input=build_input,
    )
    assert torch.equal(tokens, ref_tokens)
    if build_input:
        assert torch.equal(joint_in.view(torch.int16), ref_joint.view(torch.int16))


@_REQUIRES_SM103_OR_107
@pytest.mark.parametrize(
    "cell",
    rnn_markov_add_local_argmax.CELLS,
    ids=[c.why[:48] for c in rnn_markov_add_local_argmax.CELLS],
)
def test_rnn_markov_add_local_argmax_cells(cell, certifying) -> None:  # noqa: F811
    certifying(rnn_markov_add_local_argmax)
    spec = cell.spec
    num_reqs, tp_size, rank = spec["num_reqs"], spec["tp_size"], spec["rank"]
    shard = spec["vocab"] // tp_size
    col_base = rank * shard
    gen = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    dtype = torch.bfloat16 if spec["softcap"] is not None else torch.float32
    step_logits = (torch.randn(num_reqs, shard, device="cuda", generator=gen) * 3.0).to(dtype)
    local_bias = (torch.randn(num_reqs, shard, device="cuda", generator=gen) * 0.5).to(
        torch.bfloat16
    )
    biased_out = (
        torch.empty(num_reqs, shard, dtype=torch.float32, device="cuda")
        if spec["store_biased"]
        else None
    )
    ex = vp._PairExchange(None, tp_size, rank)
    layout = ex.layout(num_reqs, shard, step_logits.device)
    ref_pairs, ref_biased = rnn_markov_add_local_argmax.reference(
        step_logits,
        local_bias,
        col_base,
        layout,
        softcap=spec["softcap"],
        biased_out=biased_out,
    )
    got_pairs = rnn_markov_add_local_argmax(
        step_logits,
        local_bias,
        col_base,
        layout,
        softcap=spec["softcap"],
        biased_out=biased_out,
    )
    assert torch.equal(got_pairs, ref_pairs)
    if biased_out is not None:
        assert ref_biased is not None
        assert torch.equal(biased_out, ref_biased)


@_REQUIRES_SM103_OR_107
def test_vp_markov_ops_guards() -> None:
    ex = vp._PairExchange(None, 4, 0)
    layout = ex.layout(2, 64, torch.device("cuda"))
    with validating(local_argmax_softcap), pytest.raises(ValueError, match="unit last stride"):
        local_argmax_softcap(torch.zeros(64, 2, dtype=torch.bfloat16, device="cuda").t(), 0, layout)
    with validating(rnn_markov_reduce_input), pytest.raises(ValueError, match="step must be > 0"):
        rnn_markov_reduce_input(
            torch.zeros(2, 4, device="cuda"),
            2,
            torch.zeros(2, dtype=torch.int64, device="cuda"),
            torch.zeros(16, 8, dtype=torch.bfloat16, device="cuda"),
            None,
            torch.zeros(2, 16, dtype=torch.bfloat16, device="cuda"),
            torch.zeros(2, 32, dtype=torch.bfloat16, device="cuda"),
            torch.zeros(2, 3, dtype=torch.int32, device="cuda"),
            0,
            from_anchor=False,
            build_input=True,
        )


@pytest.mark.cpu_only
def test_symm_pair_exchange_reduce_reference_and_guards() -> None:
    """Numeric FP32 token IDs, multi-rank argmax tie-breaking, and guard checks."""
    # Two ranks, 3 rows, 2 splits:
    # - row 0: rank 1 wins with numeric FP32 token ID 7.0 (not bitcast 1088421888)
    # - row 1: cross-rank tie at 5.0 -> lower index 42 wins over 100
    # - row 2: non-canonical NaN payload 0x7FC00001 on rank 1 beats finite 99.0 and keeps payload bits
    non_canon_nan = torch.tensor(0x7FC00001, dtype=torch.int32).view(torch.float32).item()
    r0 = torch.tensor(
        [
            [1.0, 10.0, 2.0, 20.0],
            [5.0, 100.0, 1.0, 3.0],
            [99.0, 12.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    r1 = torch.tensor(
        [
            [8.5, 7.0, -1.0, 9.0],
            [5.0, 42.0, 4.0, 2.0],
            [non_canon_nan, 19.0, 3.0, 4.0],
        ],
        dtype=torch.float32,
    )
    for mode in (0, 1, 2):
        out_pairs = torch.full((3, 2), -1.0, dtype=torch.float32)
        out_tok = torch.full((3,), -1, dtype=torch.int64)
        tokens_i32 = torch.full((3, 4), -1, dtype=torch.int32)
        ref_pairs, ref_tok, ref_tok_i32 = symm_pair_exchange_reduce.reference(
            None, [r0, r1], 2, out_pairs, out_tok, tokens_i32, 2, mode
        )
        assert ref_pairs[0, 0].item() == pytest.approx(8.5)
        assert ref_pairs[0, 1].item() == pytest.approx(7.0)
        assert ref_pairs[1, 0].item() == pytest.approx(5.0)
        assert ref_pairs[1, 1].item() == pytest.approx(42.0)
        assert ref_pairs[2, 0].view(torch.int32).item() == 0x7FC00001
        assert ref_pairs[2, 1].item() == pytest.approx(19.0)
        if mode == 1:
            assert ref_tok.tolist() == [7, 42, 19]
        else:
            assert ref_tok.tolist() == [-1, -1, -1]
        if mode == 2:
            assert ref_tok_i32[:, 2].tolist() == [7, 42, 19]
            assert ref_tok_i32[:, 0].tolist() == [-1, -1, -1]
        else:
            assert torch.equal(ref_tok_i32, tokens_i32)

    # Sentinel NaN 0xFFFFFFFF is normalized to canonical 0x7FC00000 matching kernel publish.
    s_nan = torch.tensor(-1, dtype=torch.int32).view(torch.float32).item()
    sp, st, _ = symm_pair_exchange_reduce.reference(
        None,
        [torch.tensor([[5.0, 1.0]]), torch.tensor([[s_nan, 23.0]])],
        1,
        torch.empty(1, 2),
        torch.empty(1, dtype=torch.int64),
        torch.empty(1, 1, dtype=torch.int32),
        0,
        1,
    )
    assert sp[0, 0].view(torch.int32).item() == 0x7FC00000 and st.tolist() == [23]

    with pytest.raises(ValueError, match="mode must be 0, 1, or 2"):
        symm_pair_exchange_reduce.is_valid(
            None,
            r0,
            2,
            torch.empty(3, 2),
            torch.empty(3, dtype=torch.int64),
            torch.empty(3, 2, dtype=torch.int32),
            0,
            3,
        )
    with pytest.raises(ValueError, match="col=2 in bounds"):
        symm_pair_exchange_reduce.is_valid(
            None,
            r0,
            2,
            torch.empty(3, 2),
            torch.empty(3, dtype=torch.int64),
            torch.empty(3, 2, dtype=torch.int32),
            2,
            2,
        )


@pytest.mark.cpu_only
def test_symm_fused_markov_step_reference_width512_gate_tanh_and_token_write() -> None:
    """Verify compiled width=512, gate weights z*st + (1-z)*tanh(c), tanh(e), and token write."""
    assert all(c.spec["rank"] == RANK for c in symm_fused_markov_step.CELLS)
    rows, vocab, splits = 2, 32, 2
    gen = torch.Generator().manual_seed(17)
    emb_w = (torch.randn(vocab, RANK, generator=gen) * 0.2).to(torch.bfloat16)
    state_in = (torch.randn(rows, RANK, generator=gen) * 0.5).to(torch.bfloat16)
    w_se = torch.zeros(3 * RANK, 2 * RANK, dtype=torch.bfloat16)
    # Drive gate pre-activation high (+10 -> z_g ~= 1.0) so reversed gate weights would fail clearly,
    # and drive emitted pre-activation to +4.0 so missing tanh (4.0 vs ~0.9993) fails clearly.
    h_proj = torch.zeros(rows, 3 * RANK, dtype=torch.bfloat16)
    joint_bias = torch.cat(
        (
            torch.full((RANK,), 10.0, dtype=torch.bfloat16),
            torch.full((RANK,), -3.0, dtype=torch.bfloat16),
            torch.full((RANK,), 4.0, dtype=torch.bfloat16),
        )
    )
    r0 = torch.tensor([[1.0, 2.0, 0.5, 3.0], [2.0, 11.0, 0.0, 1.0]], dtype=torch.float32)
    r1 = torch.tensor([[9.0, 7.0, 0.0, 4.0], [1.5, 5.0, 0.0, 6.0]], dtype=torch.float32)
    anchor = torch.tensor([7, -1], dtype=torch.int64)
    tokens_out = torch.full((rows, 4), -9, dtype=torch.int32)
    state_out = torch.empty_like(state_in)
    emitted_out = torch.empty_like(state_in)

    ns, em, toks = symm_fused_markov_step.reference(
        None,
        do_exchange=True,
        local_pairs=[r0, r1],
        splits=splits,
        anchor_tok=anchor,
        tokens_out=tokens_out,
        write_col=1,
        emb_w=emb_w,
        state_in=state_in,
        w_se=w_se,
        h_proj=h_proj,
        joint_bias=joint_bias,
        state_out=state_out,
        emitted_out=emitted_out,
    )
    assert toks[:, 1].tolist() == [7, 11]
    assert toks[:, 0].tolist() == [-9, -9]
    # z_g = sigmoid(10) ~= 1 -> next_state stays close to state_in (not cand ~= -0.995).
    torch.testing.assert_close(ns.float(), state_in.float(), atol=2e-2, rtol=2e-2)
    # emitted = tanh(4.0) ~= 0.9993 (not raw 4.0).
    torch.testing.assert_close(
        em.float(),
        torch.full_like(em.float(), torch.tanh(torch.tensor(4.0)).item()),
        atol=2e-2,
        rtol=2e-2,
    )

    # Step 0 (do_exchange=False): zero initial state, OOV anchor -1 uses zero embedding, tokens_out untouched.
    ns0, em0, toks0 = symm_fused_markov_step.reference(
        None,
        do_exchange=False,
        local_pairs=r0,
        splits=splits,
        anchor_tok=anchor,
        tokens_out=tokens_out,
        write_col=1,
        emb_w=emb_w,
        state_in=state_in,
        w_se=w_se,
        h_proj=h_proj,
        joint_bias=joint_bias,
        state_out=state_out,
        emitted_out=emitted_out,
    )
    assert torch.equal(toks0, tokens_out)
    assert ns0.abs().max().item() < 1e-2
    torch.testing.assert_close(
        em0.float(),
        torch.full_like(em0.float(), torch.tanh(torch.tensor(4.0)).item()),
        atol=2e-2,
        rtol=2e-2,
    )

    fake_ex = SimpleNamespace(compiled_fused_step0=object(), compiled_fused_stepn=object())
    # Oversized local_pairs buffer (3 rows for 2 active state rows) is valid and slices to state rows.
    r0_pad = torch.cat((r0, torch.tensor([[99.0, 31.0, 0.0, 0.0]])), dim=0)
    r1_pad = torch.cat((r1, torch.tensor([[88.0, 30.0, 0.0, 0.0]])), dim=0)
    pad_kw = dict(
        do_exchange=True,
        splits=splits,
        anchor_tok=anchor,
        tokens_out=tokens_out,
        write_col=1,
        emb_w=emb_w,
        state_in=state_in,
        w_se=w_se,
        h_proj=h_proj,
        joint_bias=joint_bias,
        state_out=state_out,
        emitted_out=emitted_out,
    )
    symm_fused_markov_step.is_valid(fake_ex, local_pairs=r0_pad, **pad_kw)
    ns_pad, em_pad, toks_pad = symm_fused_markov_step.reference(
        None, local_pairs=[r0_pad, r1_pad], **pad_kw
    )
    assert torch.equal(ns_pad, ns) and torch.equal(em_pad, em) and torch.equal(toks_pad, toks)

    with pytest.raises(ValueError, match="512"):
        symm_fused_markov_step.is_valid(
            fake_ex,
            local_pairs=r0,
            **{**pad_kw, "emb_w": torch.zeros(vocab, 16, dtype=torch.bfloat16)},
        )


@pytest.mark.cpu_only
def test_symm_vp_markov_launchers_clean_up_on_popen_failure_and_interrupt(monkeypatch) -> None:
    """Verify worker cleanup on partial Popen failure and MPI job cleanup on KeyboardInterrupt."""
    import importlib.util
    import signal
    import subprocess
    from pathlib import Path

    here = Path(__file__).resolve().parent

    def _load(name: str, path: Path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    matrix = _load("_symm_vp_markov_op_matrix_cpu", here / "_symm_vp_markov_op_matrix.py")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    events: list[tuple] = []

    def _failing_popen(*_a, **_k):
        if events:
            raise OSError("boom")
        events.append(("spawn", 1001))
        return SimpleNamespace(
            pid=1001, wait=lambda timeout=None: events.append(("wait", 1001)) or 0
        )

    monkeypatch.setattr(matrix.subprocess, "Popen", _failing_popen)
    monkeypatch.setattr(matrix.os, "killpg", lambda pid, sig: events.append(("killpg", pid, sig)))
    with pytest.raises(OSError, match="boom"):
        matrix._spawn_ranks()
    assert events == [("spawn", 1001), ("killpg", 1001, signal.SIGKILL), ("wait", 1001)]

    monkeypatch.syspath_prepend(str(here.parents[3] / "comm"))
    entry = _load("_test_symm_vp_markov_ops_cpu", here / "test_modeling_v2_symm_vp_markov_ops.py")
    monkeypatch.setattr(entry, "_supported_devices", lambda: 4)
    monkeypatch.setenv(entry._LAUNCH_ENV, "mpirun -n 8")
    mpi_events: list[tuple] = []

    def _wait(timeout=None):
        mpi_events.append(("wait", timeout))
        if timeout == 60:
            raise subprocess.TimeoutExpired("mpi", timeout)
        if timeout is not None:
            raise KeyboardInterrupt()
        return 0

    monkeypatch.setattr(
        entry.subprocess, "Popen", lambda *a, **k: SimpleNamespace(pid=2002, wait=_wait)
    )
    monkeypatch.setattr(
        entry.os, "killpg", lambda pid, sig: mpi_events.append(("killpg", pid, sig))
    )
    with pytest.raises(KeyboardInterrupt):
        entry.test_symm_vp_markov_multinode_mpi_ranks()
    assert mpi_events[1:] == [
        ("killpg", 2002, signal.SIGTERM),
        ("wait", 60),
        ("killpg", 2002, signal.SIGKILL),
        ("wait", None),
    ]
