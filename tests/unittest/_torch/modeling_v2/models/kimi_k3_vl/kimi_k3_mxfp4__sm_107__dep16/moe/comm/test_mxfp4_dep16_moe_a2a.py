# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Four-rank GPU tests of the MoE token exchange (``ops/moe/ep_dispatch_combine.K3EpAllToAll``) on one tray. Four
ranks stand for DEP16: the kernels' per-row work does not depend on the group size, and the 896 experts split evenly
at both.

* The decode exchange over CFT counted writes on its cells: ``k3_cute_dispatch`` (every received row bit for bit
  against the reference, in each source's token order; the expert ids of the unused rows -1) and
  ``k3_cute_combine_norm`` (against the reference within its sum order, and the Lamport inbox combine of
  ``moe.recv_norm`` equal to the counted-write combine of the same step). BF16 and E4M3 wire.
* The prefill exchange (the one-sided all-to-all entries) on their cells: the workspace reset, the combine-payload
  view, the dispatch (the received rows of each source as a multiset, the expert ids of the other rows -1) and the
  combine against its reference within its sum order.

The MoE is emulated by a function of each received row and the receiving rank. Every rank regenerates every rank's
payload from the cell's seed. The pool hangs under srun: run under ``mpirun -n 1`` without the Slurm environment.
"""

import os
import pickle
import sys
from typing import Optional

import cloudpickle
import pytest
import torch
from mpi4py import MPI

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)

__extra_import_path__ = ["../../../../.."]

WORLD = 4
NUM_EXPERTS, TOP_K, HIDDEN, SF_COLS = 896, 16, 3584, 112
#: Tokens per rank of the decode exchange (the counted-write region and the Lamport inboxes).
DECODE_TOKENS = 128
#: Tokens per rank of the one-sided all-to-all region: the combine-payload view's largest cell.
PREFILL_TOKENS = 4096
EPS = 1e-6
_PKG = "tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16"
# tests/unittest/_torch/modeling_v2, where _validating lives (the workers import it by path).
_MV2_TESTS = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 5))

pytestmark = [
    pytest.mark.threadleak(enabled=False),
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (10, 7)
        or torch.cuda.device_count() < WORLD,
        reason=f"needs {WORLD} sm_107 GPUs on one MNNVL domain",
    ),
]


def _mapping(rank: int):
    from tensorrt_llm.mapping import Mapping

    return Mapping(
        world_size=WORLD,
        rank=rank,
        tp_size=WORLD,
        moe_ep_size=WORLD,
        moe_tp_size=1,
        enable_attention_dp=True,
        gpus_per_node=WORLD,
    )


def _payload(rank: int, rows: int, seed: int, real: Optional[int] = None):
    """Rank ``rank``'s dispatch payload: E4M3 bytes ``[rows, 3584]``, UE8M0 bytes ``[rows, 112]``, 16 distinct expert
    ids and BF16 routing weights that sum to one. With ``real`` < ``rows`` the last rows are the scheduler's padding:
    zero activation and scales, routed alike to the 16 experts of zero logits."""
    real = rows if real is None else real
    g = torch.Generator(device="cuda").manual_seed(seed * 1000 + rank)
    ids = torch.rand(real, NUM_EXPERTS, generator=g, device="cuda").topk(TOP_K, dim=1).indices
    x = torch.randint(0, 256, (real, HIDDEN), generator=g, device="cuda", dtype=torch.uint8)
    sf = torch.randint(0, 256, (real, SF_COLS), generator=g, device="cuda", dtype=torch.uint8)
    w = torch.rand(real, TOP_K, generator=g, device="cuda") + 0.5
    w = w / w.sum(1, keepdim=True)
    pad = rows - real
    if pad:
        pad_ids = (torch.arange(TOP_K, device="cuda") * 53) % NUM_EXPERTS
        ids = torch.cat([ids, pad_ids.expand(pad, TOP_K)])
        x = torch.cat([x, x.new_zeros(pad, HIDDEN)])
        sf = torch.cat([sf, sf.new_zeros(pad, SF_COLS)])
        w = torch.cat([w, w.new_full((pad, TOP_K), 1.0 / TOP_K)])
    return (
        x.view(torch.float8_e4m3fn),
        sf.contiguous(),
        ids.to(torch.int32).contiguous(),
        w.to(torch.bfloat16).contiguous(),
    )


def _moe(rank: int, x: torch.Tensor, ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Emulated MoE output on ``rank`` of each row: a function of the row alone (elementwise operations only, so a
    row gives the same bits in any batch)."""
    per_rank = NUM_EXPERTS // WORLD
    local = (ids >= 0) & (torch.div(ids, per_rank, rounding_mode="floor") == rank)
    weight = torch.zeros(ids.shape[0], 1, device=ids.device)
    for k in range(TOP_K):
        weight = weight + (w[:, k : k + 1].float() * local[:, k : k + 1])
    b = x.view(torch.uint8).to(torch.int32)
    e = ((b * 7 + rank) % 5 - 2).float()
    return ((b - 128).float() * weight * torch.exp2(e) / 64).to(torch.bfloat16)


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8).flatten(1)


def _rows_bytes(tensors) -> torch.Tensor:
    return torch.cat([_bits(t) for t in tensors], dim=1)


def _rank_cute() -> dict:
    """Every cell of ``k3_cute_combine_norm`` (each runs its dispatch cell first) on the BF16 and the E4M3 wire."""
    import importlib
    import zlib

    import tensorrt_llm

    sys.path.insert(0, _MV2_TESTS)
    from _validating import assert_within_ulp, validating

    exchange = importlib.import_module(f"{_PKG}.ops.moe.ep_dispatch_combine")
    ops = importlib.import_module(f"{_PKG}.ops.moe.k3_cute_a2a")

    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    mapping = _mapping(rank)
    exchanges = {
        lpc: exchange.K3EpAllToAll(
            mapping,
            NUM_EXPERTS,
            TOP_K,
            DECODE_TOKENS,
            HIDDEN,
            torch.bfloat16,
            lpc,
            cute_max_tokens=DECODE_TOKENS,
            lamport_rows=DECODE_TOKENS,
        )
        for lpc in (False, True)
    }
    g = torch.Generator(device="cuda").manual_seed(7)
    norm_weight = (torch.randn(HIDDEN, generator=g, device="cuda") * 0.1 + 1).to(torch.bfloat16)
    fails, combined = [], {}
    for cell in ops.k3_cute_combine_norm.CELLS:
        spec = cell.spec
        counts = list(spec["all_rank_num_tokens"])
        lpc = spec.get("lpc", False)
        a2a = exchanges[lpc].cute
        # The counted-write and the inbox cell of one step get the same payloads.
        seed = zlib.crc32(repr((counts, lpc)).encode())
        payloads = [_payload(r, counts[r], seed) for r in range(WORLD)]
        x, x_sf, ids, w = payloads[rank]
        with validating(ops.k3_cute_dispatch):
            recv = ops.k3_cute_dispatch(a2a, x, x_sf, ids, w, counts)
        t = max(counts)
        expected = ops.k3_cute_dispatch.reference(payloads, rank, WORLD, NUM_EXPERTS)
        for src, rows in enumerate(expected):
            n = rows[0].shape[0]
            got = [r[src * t : src * t + n] for r in recv]
            if not torch.equal(_rows_bytes(got), _rows_bytes(rows)):
                fails.append((cell.why, "dispatch rows of rank", src))
            if not bool((recv[2][src * t + n : (src + 1) * t] == -1).all()):
                fails.append((cell.why, "unused rows of rank", src))
        payload = a2a.combine_payload()
        payload.copy_(_moe(rank, recv[0], recv[2], recv[3]))
        out = torch.empty(counts[rank], HIDDEN, dtype=torch.bfloat16, device="cuda")
        with validating(ops.k3_cute_combine_norm):
            ops.k3_cute_combine_norm(a2a, payload, norm_weight, EPS, out, spec["inbox"])
        torch.cuda.synchronize()
        contributions = torch.stack([_moe(d, x, ids, w) for d in range(WORLD)])
        ref = ops.k3_cute_combine_norm.reference(
            contributions, ids, NUM_EXPERTS, norm_weight, EPS, lpc
        )
        if out.shape[0]:
            try:
                # The combine adds up to four rows in its own order before the BF16 rounding (one step at most),
                # and the RMSNorm reduces the row in its own order.
                assert_within_ulp(out, ref, element_ulp=2.0, rms_ulp=0.5)
            except AssertionError as err:
                fails.append((cell.why, "combine", str(err)[:200]))
        combined[(tuple(counts), lpc, spec["inbox"])] = out
    for (counts, lpc, inbox), out in combined.items():
        # The inbox push stores -0 as +0: compare values, which treat the two zeros alike.
        if inbox and not torch.equal(out, combined[(counts, lpc, False)]):
            fails.append(("inbox combine differs from the counted-write combine", counts, lpc))
    for a2a in exchanges.values():
        a2a.close()
    return dict(rank=rank, fails=fails)


def _rank_one_sided() -> dict:
    """The one-sided all-to-all entries on their cells, through the exchange object the prefill sequence uses."""
    import importlib
    import zlib

    import tensorrt_llm

    sys.path.insert(0, _MV2_TESTS)
    from _validating import assert_within_ulp, validating

    exchange = importlib.import_module(f"{_PKG}.ops.moe.ep_dispatch_combine")

    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    a2a = exchange.K3EpAllToAll(
        _mapping(rank),
        NUM_EXPERTS,
        TOP_K,
        PREFILL_TOKENS,
        HIDDEN,
        torch.bfloat16,
        False,
        cute_max_tokens=DECODE_TOKENS,
    )
    fails = []
    init = exchange.moe_a2a_initialize
    for cell in init.CELLS:
        assert cell.spec["world"] == WORLD and cell.spec["max_tokens"] == PREFILL_TOKENS
        args = (a2a.workspace, a2a.metainfo, rank, WORLD)
        with validating(init):
            init(*args)
        torch.cuda.synchronize()
        # The reference covers the layout before the sentinel regions (those hold the transport's armed words).
        size = int(a2a.metainfo[exchange._WORKSPACE_SIZE_INDEX])
        if a2a.sentinel_max_tokens:
            size = int(a2a.metainfo[exchange._layout_index("SENTINEL_STATE_OFFSET")])
        if not torch.equal(a2a.workspace[rank, :size], init.reference(*args)[:size]):
            fails.append(("initialize", cell.why))
    view = exchange.moe_a2a_get_combine_payload_tensor
    for cell in view.CELLS:
        args = (
            a2a.workspace,
            a2a.metainfo,
            rank,
            WORLD,
            cell.spec["runtime_max"],
            torch.bfloat16,
            HIDDEN,
        )
        with validating(view):
            got = view(*args)
        ref = view.reference(*args)
        if got.shape != ref.shape or got.data_ptr() != ref.data_ptr() or got.dtype != ref.dtype:
            fails.append(("combine payload view", cell.why))

    entries = (
        exchange.moe_a2a_dispatch,
        exchange.moe_a2a_sanitize_expert_ids,
        exchange.moe_a2a_get_combine_payload_tensor,
        exchange.moe_a2a_combine,
    )
    transports = set()
    for cell in exchange.moe_a2a_dispatch.CELLS:
        spec = cell.spec
        counts = list(spec["all_rank_num_tokens"])
        real = spec.get("real_num_tokens", counts)
        seed = zlib.crc32(cell.why.encode())
        payloads = [_payload(r, counts[r], seed, real[r]) for r in range(WORLD)]
        x, x_sf, ids, w = payloads[rank]
        with validating(*entries):
            # A peer that finished the combine may start the next cell and overwrite this workspace.
            recv = [r.clone() for r in a2a.dispatch(x, x_sf, ids, w, counts)]
            sentinel = a2a._pending[-1]
            payload = a2a.combine_payload(HIDDEN, torch.bfloat16)
            payload.copy_(_moe(rank, recv[0], recv[2], recv[3]))
            out = a2a.combine(payload, payload_in_workspace=True)
        torch.cuda.synchronize()
        t = max(counts)
        transports.add(sentinel)
        if sentinel != (t <= a2a.sentinel_max_tokens):
            fails.append((cell.why, "transport", sentinel, a2a.sentinel_max_tokens))
        expected = exchange.moe_a2a_dispatch.reference(payloads, rank, WORLD, NUM_EXPERTS)
        for src, rows in enumerate(expected):
            block = [r[src * t : (src + 1) * t] for r in recv]
            used = (block[2] >= 0).all(1)
            if not bool((used | (block[2] == -1).all(1)).all()):
                fails.append((cell.why, "mixed expert ids in the rows of rank", src))
            got = _rows_bytes([b[used] for b in block])
            want = _rows_bytes(rows)
            if want.shape[0] == 0:
                if got.shape[0]:
                    fails.append((cell.why, "rows from a rank that routed none here", src))
                continue
            # A fence step stores the rows in slot-claim order: compare the multisets of rows.
            got_rows, got_count = torch.unique(got, dim=0, return_counts=True)
            want_rows, want_count = torch.unique(want, dim=0, return_counts=True)
            if not (torch.equal(got_rows, want_rows) and torch.equal(got_count, want_count)):
                fails.append((cell.why, "dispatch rows of rank", src))
        contributions = torch.stack([_moe(d, x, ids, w) for d in range(WORLD)])
        ref = exchange.moe_a2a_combine.reference(contributions, ids, NUM_EXPERTS)
        try:
            # Up to four rows summed in the kernel's order before the BF16 rounding: one step at most.
            assert_within_ulp(out, ref, element_ulp=1.0, rms_ulp=0.5)
        except AssertionError as err:
            fails.append((cell.why, "combine", str(err)[:200]))
    if transports != {False, True}:
        fails.append(("the cells did not cover both transports", a2a.sentinel_max_tokens))
    a2a.close()
    return dict(rank=rank, fails=fails)


def _run(executor, fn) -> None:
    results = list(executor.starmap(fn, [()] * WORLD))
    assert sorted(r["rank"] for r in results) == list(range(WORLD)), (
        "the pool did not run one task per rank"
    )
    for r in results:
        assert not r["fails"], r


# A rank stuck in a sync kernel hangs the MPI pool; the thread method ends the session with a failure.
@pytest.mark.timeout(600, method="thread")
@pytest.mark.parametrize("mpi_pool_executor", [WORLD], indirect=True)
def test_cute_exchange_cells(mpi_pool_executor) -> None:
    _run(mpi_pool_executor, _rank_cute)


@pytest.mark.timeout(600, method="thread")
@pytest.mark.parametrize("mpi_pool_executor", [WORLD], indirect=True)
def test_one_sided_exchange_cells(mpi_pool_executor) -> None:
    _run(mpi_pool_executor, _rank_one_sided)
