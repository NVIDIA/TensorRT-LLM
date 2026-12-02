# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the m3_draft_step entry (one fused greedy draft pass: the BF16 draft head, streamed from its lossless
12-bit coding or as BF16 fragments, the cross-rank argmax and the draft loop's bookkeeping) against its reference
over the op's CELLS.

Each row's token is held to the in-tree head's (this rank's BF16 shard logits, their first maximum, against the
peers' keys) under the per-row rule below: equal, or the row is provably undecidable within the fp32
summation-order bound.
"""

import warnings
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_103__tp4.ops import (  # noqa: E501
    m3_draft_step as draft_step_kernels,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_103__tp4.ops.spec.m3_draft_step import (  # noqa: E501
    DRAFT_LEN,
    MAX_TOKENS,
    bf16_fragments,
    from_fragments,
    head_weight,
    shard_logits,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_103__tp4.ops.spec.m3_draft_step import (  # noqa: E501
    m3_draft_step as op,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.m3_target_head import (  # noqa: E501
    encode_chunked,
    round_trip_ok,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.spec.m3_shard_accept_sm103 import (  # noqa: E501
    exchange_tokens,
    local_argmax,
    make_keys,
)

__extra_import_path__ = ["../../../..", "."]
from _m3_spec_inputs import (  # noqa: E402 — needs the path declared above
    gen,
    head_workspace,
    num_sms,
    plant_peers,
    randn,
    seed_of,
)
from _validating import certifying, validating  # noqa: E402, F401

assert torch.cuda.is_available(), "m3_draft_step requires a CUDA device"

T = DRAFT_LEN + 1
_LOW32 = 0xFFFFFFFF

# ------------------------------------------------------------------ the per-row rule against the in-tree token
#
# The kernel and the in-tree head (a cuBLAS BF16 GEMM) both round an FP32 sum of the same exact BF16 products to BF16,
# in different summation orders. A row's token can differ from the in-tree one only where some candidate's FP32 sum
# can land on either side of a BF16 rounding midpoint. Each row is held to:
#
#   kernel token == in-tree token, or the row is provably undecidable: with the fp64 reference logit L_i (exact BF16
#   products, fp64 sum) and the FP32-order bound E_i = gamma_K * sum_k |w_ik * x_k|, the BF16 value of any FP32 sum of
#   candidate i lies in [lo_i, hi_i] = [bf16(L_i - E_i), bf16(L_i + E_i)]; the kernel's token must win for some
#   choice of values within those intervals (larger value, then the lower global id), and a BF16 rounding midpoint
#   must lie within E of the kernel's or the in-tree token's L.
#
# gamma_K = K * 2^-22 is la-xh2's bound (4x the round-to-nearest unit roundoff 2^-24 per addition: any summation
# order, and a truncating tensor-core accumulator); K counts the row's non-zero products (adding an exact zero does
# not round). lo / hi take one more FP32 step outward before the BF16 rounding, which covers rounding L -+ E to FP32.
# Each undecidable row is reported as a warning with its midpoint distances, and each test reports its row count; any
# other mismatch fails.
GAMMA_UNIT = 2.0**-22


def _bf16_outward(v: torch.Tensor, direction: float) -> torch.Tensor:
    f = v.float()
    f = torch.nextafter(f, torch.full_like(f, direction))
    b = f.to(torch.bfloat16).float()
    return torch.where(b == 0, torch.zeros_like(b), b)


def bounds(h: torch.Tensor, w: torch.Tensor):
    """(fp64 logits L, bound E, lo, hi) [rows, N] of the head input rows h against the head rows w."""
    cols = (h != 0).any(dim=0)  # zero columns add exact zeros
    hd, wd = h[:, cols].double(), w[:, cols].double()
    logits = hd @ wd.t()
    bound = (h != 0).sum(dim=1, keepdim=True).double() * GAMMA_UNIT * (hd.abs() @ wd.abs().t())
    del wd
    inf = float("inf")
    return logits, bound, _bf16_outward(logits - bound, -inf), _bf16_outward(logits + bound, inf)


def midpoint_distance(v: float) -> float:
    """Distance of v to the nearest BF16 rounding midpoint."""
    b = torch.tensor(v, dtype=torch.float64).float().to(torch.bfloat16).float()
    if float(b) == 0.0:
        return abs(v)
    ulp = 2.0 ** (int(torch.frexp(b).exponent) - 8)
    return min(abs(v - (float(b) + ulp / 2)), abs(v - (float(b) - ulp / 2)))


def _winnable(tok: int, ids: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> bool:
    """Whether candidate ``tok`` wins the row for some values within the candidates' [lo, hi]."""
    k = int((ids == tok).nonzero()[0, 0])
    others = ids != tok
    beat = (hi[k] > lo[others]) | ((hi[k] == lo[others]) & (tok < ids[others]))
    return bool(beat.all())


def check_row(name: str, kernel_tok: int, stock_tok: int, ids, logits, bound, lo, hi) -> bool:
    """The per-row rule for one row over the candidates ``ids`` [C] (logits / bound / lo / hi [C]); True when the
    row is undecidable (reported as a warning), False when the tokens match; a mismatch outside the bound fails."""
    if kernel_tok == stock_tok:
        return False
    assert _winnable(kernel_tok, ids, lo, hi), (
        f"{name}: token {kernel_tok} differs from the in-tree {stock_tok} outside the FP32-order bound"
    )
    ik = int((ids == kernel_tok).nonzero()[0, 0])
    i_stock = int((ids == stock_tok).nonzero()[0, 0])
    lk, ls, ek, es = (
        float(logits[ik]),
        float(logits[i_stock]),
        float(bound[ik]),
        float(bound[i_stock]),
    )
    dk, ds = midpoint_distance(lk), midpoint_distance(ls)
    assert dk <= ek or ds <= es, f"{name}: neither logit is within its bound of a BF16 midpoint"
    warnings.warn(
        f"[draft-step undecidable] {name}: kernel {kernel_tok} (L {lk:.9g}, midpoint distance {dk:.3e}, bound "
        f"{ek:.3e}) vs in-tree {stock_tok} (L {ls:.9g}, midpoint distance {ds:.3e}, bound {es:.3e})"
    )
    return True


def report(name: str, rows: int, undecidable: int) -> None:
    warnings.warn(f"[draft-step rows] {name}: {rows} rows, {undecidable} undecidable")


def key_value(keys: torch.Tensor) -> torch.Tensor:
    """The fp32 value a key orders by (the inverse of the kernel's order-preserving image)."""
    u = (keys >> 32) & _LOW32
    bits = torch.where(u >= 0x80000000, u - 0x80000000, _LOW32 - u)
    bits = torch.where(bits >= 2**31, bits - 2**32, bits)  # as a signed 32-bit pattern
    return bits.to(torch.int32).view(torch.float32)


def key_index(keys: torch.Tensor) -> torch.Tensor:
    return _LOW32 - (keys & _LOW32)


def _bookkeeping(nreq: int, step: int, n_x_rows: int, g: torch.Generator):
    num_acc = (
        torch.randint(1, T + 1, (nreq,), generator=g, device="cuda", dtype=torch.int32)
        if step == 0
        else None
    )
    seq_lens = torch.full((nreq,), T, dtype=torch.int32, device="cuda") if step == 0 else None
    next_new = torch.full((nreq, T), -5, dtype=torch.int32, device="cuda")
    pos_src = torch.randint(100, 3000, (n_x_rows,), generator=g, device="cuda", dtype=torch.int32)
    kv_lens = torch.randint(200, 3000, (nreq,), generator=g, device="cuda", dtype=torch.int32)
    ids_next = torch.full((nreq,), -9, dtype=torch.int32, device="cuda")
    pos_next = torch.full((nreq,), -9, dtype=torch.int32, device="cuda")
    return num_acc, seq_lens, next_new, pos_src, kv_lens, ids_next, pos_next


def _head(w: torch.Tensor, coded: bool):
    """(wf, (exc_off, exc_pos, exc_w, exp_base)) of a BF16 shard: its 12-bit coding (checked to round-trip) or its
    BF16 fragments."""
    if not coded:
        return bf16_fragments(w), (None, None, None, 0)
    packed, base, exc_off, exc_pos, exc_w = encode_chunked(w)
    assert round_trip_ok(packed, base, exc_off, exc_pos, exc_w, w)
    return packed, (exc_off, exc_pos, exc_w.view(-1), base)


def _args(
    x,
    x_rows,
    nreq,
    wf,
    rank,
    world,
    step,
    g,
    uc=None,
    keys=None,
    counters=None,
    num_acc=None,
    coded=(None, None, None, 0),
):
    """The op's argument tuple for one rank (fresh workspace and bookkeeping buffers unless given); ``coded`` = the
    coded head's (exc_off, exc_pos, exc_w, exp_base)."""
    acc, seq_lens, next_new, pos_src, kv_lens, ids_next, pos_next = _bookkeeping(
        nreq, step, x.shape[0], g
    )
    if num_acc is None:
        num_acc = acc
    if uc is None:
        uc, keys, counters = head_workspace(world, slot_rows=MAX_TOKENS)
    out_keys = torch.zeros(nreq, dtype=torch.int64, device="cuda")
    tiles = wf.shape[0] if coded[0] is None else coded[0].numel() - 1
    return (x, x_rows, nreq, wf, rank * tiles * 16, keys, counters, uc, uc.data_ptr(), rank, world,
            next_new[:, 1:], step, ids_next, pos_src, pos_next, kv_lens, num_acc, seq_lens, DRAFT_LEN, num_sms(),
            True, out_keys, *coded)  # fmt: skip


def _case(spec, seed):
    g = gen(seed)
    nreq, step, rank, world, vs, k = (
        spec["nreq"],
        spec["step"],
        spec["rank"],
        spec["world"],
        spec["vs"],
        spec["k"],
    )
    pass0 = step == 0
    x = randn((nreq * T if pass0 else nreq, k), g)
    wf, coded = _head(randn((vs, k), g, 0.02), spec["coded"])
    num_acc = (
        torch.randint(1, T + 1, (nreq,), generator=g, device="cuda", dtype=torch.int32)
        if pass0
        else None
    )
    x_rows = (torch.arange(nreq, device="cuda") * T + num_acc.long() - 1) if pass0 else None
    uc, keys, counters = head_workspace(world, slot_rows=MAX_TOKENS)
    h = x[x_rows] if pass0 else x
    own = shard_logits(h, wf, *coded).max(dim=1).values
    plant_peers(
        uc, counters, own, rank, world, vs, g, slot_rows=MAX_TOKENS, ties=spec.get("ties", False)
    )
    return _args(x, x_rows, nreq, wf, rank, world, step, g, uc, keys, counters, num_acc, coded)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    """The bookkeeping is exact on every row (next positions, KV and sequence lengths). Each row's token is the
    in-tree one (this rank's BF16 shard logits from the head's GEMM, their first maximum, against the peers' keys) or
    the row is provably undecidable (check_row); the winning key's index is the token, and its value lies in the
    token's [lo, hi] (or is the peer's pushed key when a peer wins)."""
    args = _case(cell.spec, seed_of(cell.why))
    x, x_rows, nreq, wf, offset, _, counters, uc = args[:8]
    rank, world = args[9], args[10]
    half = int(counters[1].item()) & 1
    pushed = (
        uc[half * MAX_TOKENS * world : (half * MAX_TOKENS + nreq) * world].view(nreq, world).clone()
    )
    h = x[x_rows] if x_rows is not None else x[:nreq]
    w = head_weight(wf, x.shape[1], *args[23:27])
    best, idx = local_argmax(torch.nn.functional.linear(h, w).float(), offset)
    stock = exchange_tokens(make_keys(best, idx), uc, counters, rank, world, MAX_TOKENS)
    certifying(op)
    ref = op.reference(*args)
    op(*args)
    torch.cuda.synchronize()
    assert args[6].tolist() == [0, 1] and not bool(args[5].any()), "counters / keys not re-armed"
    # Tolerance: exact; these outputs are integers the op copies or offsets (draft_out's other columns, the next
    # positions, KV and sequence lengths), no floating point.
    step = args[12]
    others = [c for c in range(args[11].shape[1]) if c != step]
    assert torch.equal(args[11][:, others], ref["draft_out"][:, others])
    assert torch.equal(args[11][:, step], args[13]), "draft_out and ids_next disagree"
    assert torch.equal(args[15], ref["pos_next"])
    assert torch.equal(args[16], ref["kv_lens"])
    if args[18] is not None:
        assert torch.equal(args[18], ref["seq_lens"])
    # Candidates per row: this rank's head rows (fp64 bounds) and each peer's pushed key (an exact value).
    logits, bound, lo, hi = bounds(h, w)
    own_ids = offset + torch.arange(w.shape[0], device="cuda")
    peers = [p for p in range(world) if p != rank]
    undecidable = 0
    for r in range(nreq):
        pv = key_value(pushed[r, peers]).double()
        ids = torch.cat([own_ids, key_index(pushed[r, peers])])
        undecidable += check_row(
            f"{cell.why[:40]} row {r}",
            int(args[13][r]),
            int(stock[r]),
            ids,
            torch.cat([logits[r], pv]),
            torch.cat([bound[r], torch.zeros_like(pv)]),
            torch.cat([lo[r], pv.float()]),
            torch.cat([hi[r], pv.float()]),
        )
    report(cell.why[:40], nreq, undecidable)
    out_keys = args[22]
    assert torch.equal(key_index(out_keys), args[13].long()), "the winning key's index is the token"
    got = key_value(out_keys)
    for r in range(nreq):
        c = int(args[13][r]) - offset
        if 0 <= c < w.shape[0]:
            assert float(lo[r, c]) <= float(got[r]) <= float(hi[r, c]), (
                f"row {r}: winning value outside [lo, hi]"
            )
        else:
            assert int(out_keys[r]) in pushed[r].tolist(), (
                f"row {r}: a peer won with a key it did not push"
            )


def test_fragments_round_trip() -> None:
    g = gen(seed_of("fragments"))
    w = randn((64, 96), g)
    wf = bf16_fragments(w)
    assert wf.shape == (4, 6, 256)
    # Tolerance: exact; bf16_fragments does no floating point arithmetic (it reorders the head's BF16 values into
    # mma fragment order).
    assert torch.equal(from_fragments(wf), w)
    prepared = draft_step_kernels.prepare_head(SimpleNamespace(weight=w, bias=None), 3, True)
    assert torch.equal(prepared.wf, wf) and prepared.vocab_offset == 3 * 64


def test_prepare_head_codes_the_shard_and_fails_closed(monkeypatch) -> None:
    """prepare_head keeps the coded shard when it decodes to the weight bit for bit; a coding that does not is
    dropped for the BF16 fragments."""
    g = gen(seed_of("prepare coded"))
    w = randn((4096, 1024), g, 0.02)
    head = SimpleNamespace(weight=w, bias=None)
    prepared = draft_step_kernels.prepare_head(head, 2, True)
    assert prepared.coded and prepared.vocab_offset == 2 * 4096 and prepared.weight is w
    assert torch.equal(head_weight(prepared.wf, 1024, prepared.exc_off, prepared.exc_pos, prepared.exc_w,
                                   prepared.exp_base), w)  # fmt: skip

    def corrupt(weight, *args, **kwargs):
        packed, base, exc_off, exc_pos, exc_w = encode_chunked(weight)
        packed = packed.clone()
        packed[11] ^= 0x10
        return packed, base, exc_off, exc_pos, exc_w

    monkeypatch.setattr(draft_step_kernels, "encode_chunked", corrupt)
    dropped = draft_step_kernels.prepare_head(head, 2, True)
    assert not dropped.coded and dropped.exc_off is None
    assert torch.equal(dropped.wf, bf16_fragments(w))


def _head_rows_past_x(args: list) -> None:
    args[1] = args[1] + 1000


def _too_few_ctas(args: list) -> None:
    args[20] = 8


@pytest.mark.parametrize(
    "cell,corrupt,match",
    [(0, _head_rows_past_x, "x_rows must index x"), (1, _too_few_ctas, "tiles per CTA")],
    ids=["head_rows_past_x", "too_few_ctas"],
)
def test_guard_refuses(cell, corrupt, match) -> None:
    """x_rows past x reads rows that are not the head input; more weight tiles per CTA than its shared-memory
    accumulators hold overrun them."""
    args = list(_case(op.CELLS[cell].spec, cell + 1))
    corrupt(args)
    with pytest.raises(AssertionError, match=match):
        with validating(op):
            op(*args)
