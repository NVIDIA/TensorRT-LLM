# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The body of the tests of spec/m3_shard_accept (greedy verify from this rank's logits shard), for the ModelCores that
each own a copy of the entry: each test file passes its own entry, the entry module's exchange helpers and its
``_m3_spec_inputs`` module in a :class:`ShardAcceptKit`.

The op reduces BF16 logits without arithmetic, so every check is bit-exact against ``op.reference``.
"""

from dataclasses import dataclass
from types import ModuleType
from typing import Any, Callable

import pytest
import torch

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import validating  # noqa: E402 — needs the path declared above


@dataclass(frozen=True)
class ShardAcceptKit:
    """One ModelCore's m3_shard_accept and what its test builds the operands with.

    ``inputs``: the ModelCore's ``_m3_spec_inputs`` module (gen, randn, head_workspace, plant_peers, craft_drafts,
    num_sms, seed_of). ``shard_rows``, ``local_argmax``, ``make_keys``, ``exchange_tokens``: from the entry's module.
    ``single_rank_own_pick``: a world-1 cell takes this rank's own pick as the target tokens (no exchange).
    ``chunked_launches``: a call over more than ``shard_rows`` rows launches once per chunk, and the launch counter
    must show every launch (else exactly one).
    """

    op: Any
    inputs: ModuleType
    shard_rows: int
    local_argmax: Callable
    make_keys: Callable
    exchange_tokens: Callable
    single_rank_own_pick: bool = False
    chunked_launches: bool = False


def case(kit: ShardAcceptKit, spec, seed, edit_logits=None):
    """The op's argument tuple for a cell ``spec``; ``edit_logits`` may rewrite the logits before the peers are
    planted."""
    inp = kit.inputs
    g = inp.gen(seed)
    nreq, d, vs, world, rank = (
        spec["nreq"],
        spec["draft_len"],
        spec["vs"],
        spec["world"],
        spec["rank"],
    )
    m = nreq * (d + 1)
    if spec["strided"]:
        logits = inp.randn((m, vs + 72), g, 3.0)[:, :vs]
    else:
        logits = inp.randn((m, vs), g, 3.0)
    if edit_logits is not None:
        edit_logits(logits)
    uc, keys, counters = inp.head_workspace(world, slot_rows=kit.shard_rows)
    own = logits.float().max(dim=1).values
    inp.plant_peers(
        uc,
        counters,
        own,
        rank,
        world,
        vs,
        g,
        slot_rows=kit.shard_rows,
        ties=spec.get("ties", False),
    )
    offset = rank * vs
    best, idx = kit.local_argmax(logits.float(), offset)
    if kit.single_rank_own_pick and world == 1:
        tokens = idx.to(
            torch.int32
        )  # no peers: this rank's own pick (any row count, incl. W2's chunked calls)
    else:
        tokens = kit.exchange_tokens(
            kit.make_keys(best, idx), uc, counters, rank, world, kit.shard_rows
        )
    draft = inp.craft_drafts(tokens, nreq, d)
    batch_idx = torch.arange(nreq, dtype=torch.int32, device="cuda")
    acc = torch.full((nreq, d + 1), -7, dtype=torch.int32, device="cuda")
    num = torch.full((nreq,), -7, dtype=torch.int32, device="cuda")
    gather = torch.full((nreq,), -7, dtype=torch.int64, device="cuda")
    next_new = torch.full((nreq, d + 1), -7, dtype=torch.int32, device="cuda")
    force_total = 3 if spec["force"] == "total" else 0
    force_vec = (torch.randint(1, d + 2, (nreq,), generator=g, device="cuda", dtype=torch.int32)
                 if spec["force"] == "vec" else None)  # fmt: skip
    return (logits, offset, keys, counters, uc, uc.data_ptr(), rank, world, draft, batch_idx, acc, num, gather,
            force_total, next_new, inp.num_sms(), force_vec)  # fmt: skip


def _assert_outputs_equal(args, ref) -> None:
    # Tolerance: exact; the op does no floating point arithmetic: it takes the max of the BF16 logits it is given
    # (widened exactly to fp32, keyed by their ordered bits and the token index) and compares integer tokens. Its
    # scores are its inputs, so no near-tie can round differently: equal scores are exact ties, which both sides give
    # to the lowest global index.
    assert torch.equal(args[10], ref["accepted"])
    assert torch.equal(args[11], ref["num_accepted"])
    assert torch.equal(args[12], ref["gather_ids"])
    assert torch.equal(args[14], ref["next_new"])


def check_certified_cell(kit: ShardAcceptKit, cell, certifying) -> None:
    """Bit-exact on a certified cell; ``certifying``: the test's ``_validating.certifying`` fixture. The launch
    counter shows the calls and the keys are left cleared."""
    op = kit.op
    args = case(kit, cell.spec, kit.inputs.seed_of(cell.why))
    certifying(op)
    ref = op.reference(*args)
    op(*args)
    torch.cuda.synchronize()
    _assert_outputs_equal(args, ref)
    if kit.chunked_launches:
        # One call per launch: a chunked (W2, > 48-row) call launches once per 12-request chunk.
        launches = -(-args[0].shape[0] // kit.shard_rows)
        assert args[3].tolist() == [0, launches] and not bool(args[2].any())
    else:
        assert args[3].tolist() == [0, 1] and not bool(args[2].any())


def nan_logit(args: list) -> None:
    """A NaN logit: its key is above every finite one and wins its row silently."""
    args[0][1, 7] = float("nan")


def batch_index_past_the_requests(args: list) -> None:
    """A batch index past the requests: read with no bound, gather_ids point past the verified rows."""
    args[9] = args[9] + 1


def check_guard_refuses(kit: ShardAcceptKit, seed, corrupt, match) -> None:
    """``corrupt`` (:func:`nan_logit` or :func:`batch_index_past_the_requests`) applied to the first cell's operands
    is refused with an AssertionError matching ``match``."""
    op = kit.op
    args = list(case(kit, op.CELLS[0].spec, seed))
    corrupt(args)
    with pytest.raises(AssertionError, match=match):
        with validating(op):
            op(*args)


def _signed_zero_maxima(logits: torch.Tensor) -> None:
    """Every row's maximum is zero, reached as -0.0 at a lower index and +0.0 at a higher one."""
    logits.fill_(-1.0)
    logits[:, 3] = -0.0
    logits[:, 9] = 0.0


def check_signed_zero_maxima_take_the_lower_index(kit: ShardAcceptKit, ties: bool) -> None:
    """-0.0 and +0.0 compare equal, so the lower index wins as with torch.argmax (also across ranks: ``ties``)."""
    op = kit.op
    spec = dict(op.CELLS[1].spec, ties=ties)
    args = case(
        kit, spec, kit.inputs.seed_of(f"signed-zero-{ties}"), edit_logits=_signed_zero_maxima
    )
    ref = op.reference(*args)
    op(*args)
    torch.cuda.synchronize()
    _assert_outputs_equal(args, ref)
