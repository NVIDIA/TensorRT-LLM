# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for mv2_minimax_m3::minimax_m3_sm107_tp2_sparse_decode_lc (LC2: one-launch long-context sparse decode, TP2)
as the MiniMax-M3.1 sm_107 tp2 target takes it (TP2WIDE_LC2), ported from the M3 sm_107 tp2 target's test.

Contracts, at the variant the target runs (log-domain recurrence, no pre-wait staging), on the entry's cells:
- the BF16 rows sit in the band of the entry's reference;
- the MXFP8 hand-off (q8, sf) is ``mxfp8_handoff_reference`` of the rows the kernel wrote: the UE8M0 scales exactly, the
  E4M3 codes within one code step.

The N1 id buffer (the layer's previous-step block ids, a prefetch hint carried across steps) holds this step's ids after
a launch (integer data, exact), and the rows stay in the reference's band whatever it held.
"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._native import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2.ops.attention.m3_sparse_decode_lc import (  # noqa: E501
        m3_sparse_decode_lc as op,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2.ops.attention.m3_sparse_decode_lc import (  # noqa: E501
        mxfp8_handoff_reference,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops

__extra_import_path__ = ["../../../..", "~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402
from _validating import (  # noqa: E402, F401 — needs the path declared above
    assert_within_ulp,
    certifying,
)

PAGE, DIM, TOPK, GROUP, KV_HEADS = 128, 128, 16, 16, 2
WIDTH = KV_HEADS * GROUP * DIM
SM_SCALE = DIM**-0.5
# Band, in BF16 ulps (2^-8) of each output row's largest magnitude, and of the relative RMS. Same as the sm_103 TP4
# kernel; on SM107 the stock Triton decode and this kernel both measure at most 1.03 ulps and 0.26 RMS.
_ELEMENT_ULP = 2.0
_RMS_ULP = 0.5

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)

_E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]


def _op():
    return family_ops().minimax_m3_sm107_tp2_sparse_decode_lc


def _e4m3_bytes(shape, gen, lo=0x28, hi=0x48):
    mag = torch.randint(lo, hi, shape, dtype=torch.int32, device="cuda", generator=gen)
    sign = torch.randint(0, 2, shape, dtype=torch.int32, device="cuda", generator=gen) << 7
    return (mag | sign).to(torch.uint8)


def _case(seq_lens, seed, dql=4, overlap=14, q_hi=0x48, tie=False):
    """A packed-NVFP4 paged cache, ascending top-16 tables with a -1 tail, and FP8 queries for TP2 geometry."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    reqs, total_q = len(seq_lens), len(seq_lens) * dql
    nblk = [(s + PAGE - 1) // PAGE for s in seq_lens]
    pages = sum(nblk) + 8
    k = torch.randint(
        0, 256, (pages, KV_HEADS, PAGE, DIM // 2), dtype=torch.uint8, device="cuda", generator=gen
    )
    v = torch.randint(
        0, 256, (pages, KV_HEADS, PAGE, DIM // 2), dtype=torch.uint8, device="cuda", generator=gen
    )
    if tie:
        k[:] = k[:1, :, :1, :]
    ksc = _e4m3_bytes((pages, KV_HEADS, PAGE, DIM // 16), gen)
    vsc = _e4m3_bytes((pages, KV_HEADS, PAGE, DIM // 16), gen)
    perm = torch.randperm(pages, device="cuda", generator=gen).int()
    bt = torch.full((reqs, max(nblk)), -1, dtype=torch.int32, device="cuda")
    start = 0
    for r, n in enumerate(nblk):
        bt[r, :n] = perm[start : start + n]
        start += n
    topk = torch.full((KV_HEADS, total_q, TOPK), -1, dtype=torch.int32, device="cuda")
    for r, s in enumerate(seq_lens):
        for h in range(KV_HEADS):
            last = (s + PAGE - 1) // PAGE
            base = torch.randperm(max(last - 1, 1), device="cuda", generator=gen)[
                : TOPK - 1
            ].tolist()
            for qo in range(dql):
                nb = (s - dql + qo + 1 + PAGE - 1) // PAGE
                sel = [b for b in base[:overlap] if b < nb - 1]
                for b in torch.randperm(max(nb - 1, 1), device="cuda", generator=gen).tolist():
                    if len(sel) >= min(TOPK, nb) - 1:
                        break
                    if b not in sel and b < nb - 1:
                        sel.append(b)
                sel = sorted(set(sel + [nb - 1]))[: min(TOPK, nb)]
                topk[h, r * dql + qo, : len(sel)] = torch.tensor(
                    sel, dtype=torch.int32, device="cuda"
                )
    q = _e4m3_bytes((total_q, KV_HEADS * GROUP, DIM), gen, lo=0x20, hi=q_hi).view(
        torch.float8_e4m3fn
    )
    return dict(
        q=q,
        k=k,
        v=v,
        ksc=ksc,
        vsc=vsc,
        kgs=torch.tensor([0.03], device="cuda"),
        vgs=torch.tensor([0.05], device="cuda"),
        topk=topk,
        bt=bt,
        seq=torch.tensor(seq_lens, dtype=torch.int32, device="cuda"),
        dql=dql,
    )


def _dequant(packed, sc, quad):
    lut = torch.tensor(_E2M1, dtype=torch.float64, device="cuda")
    vals = torch.stack([lut[(packed & 0xF).long()], lut[(packed >> 4).long()]], dim=-1).reshape(
        *packed.shape[:3], DIM
    )
    if (
        quad
    ):  # V scales: token t, column c at byte (t // 4) * 32 + t % 4 + 4 * c within the page/head
        t = torch.arange(PAGE, device="cuda")[:, None]
        idx = (t // 4) * 32 + t % 4 + 4 * torch.arange(8, device="cuda")[None, :]
        sc = sc.reshape(*sc.shape[:2], PAGE * 8)[:, :, idx]
    return vals * sc.contiguous().view(torch.float8_e4m3fn).to(torch.float64).repeat_interleave(
        16, dim=-1
    )


def _reference(c):
    q = c["q"].to(torch.float64)
    out = torch.zeros(q.shape, dtype=torch.float64, device="cuda")
    dql = c["dql"]
    for tok in range(q.shape[0]):
        r, qo = divmod(tok, dql)
        kv_len = max(int(c["seq"][r]) - dql + qo + 1, 0)
        for h in range(KV_HEADS):
            blks = [b for b in c["topk"][h, tok].tolist() if b >= 0][
                : min(TOPK, (kv_len + PAGE - 1) // PAGE)
            ]
            if not blks:
                continue
            pg = c["bt"][r, blks].long()
            kk = _dequant(c["k"][pg, h : h + 1], c["ksc"][pg, h : h + 1], False)[:, 0].reshape(
                -1, DIM
            )
            vv = _dequant(c["v"][pg, h : h + 1], c["vsc"][pg, h : h + 1], True)[:, 0].reshape(
                -1, DIM
            )
            pos = (
                torch.tensor(blks, device="cuda")[:, None] * PAGE
                + torch.arange(PAGE, device="cuda")
            ).reshape(-1)
            s = (q[tok, h * GROUP : (h + 1) * GROUP] @ kk.T) * (SM_SCALE * c["kgs"].item())
            s[:, pos >= kv_len] = float("-inf")
            out[tok, h * GROUP : (h + 1) * GROUP] = (torch.softmax(s, dim=-1) @ vv) * c[
                "vgs"
            ].item()
    return out.reshape(q.shape[0], WIDTH)


def _band(x, ref):
    x = x.to(torch.float64).reshape(-1, DIM)
    ref = ref.reshape(-1, DIM)
    rowmax = ref.abs().amax(dim=-1, keepdim=True)
    live = rowmax[:, 0] > 0
    # A row whose reference is all zero (a padding request, a query row with no key yet) must be written as zero:
    # the band below measures the live rows only.
    assert bool((x[~live] == 0).all()), "a row with an all-zero reference is not zero"
    unit = (rowmax * 2.0**-8).clamp_min(1e-300)
    err = ((x - ref).abs() / unit)[live]
    rms = (((x - ref) ** 2).mean(dim=-1).sqrt() / unit[:, 0])[live]
    return (float(err.max()) if err.numel() else 0.0), (float(rms.max()) if rms.numel() else 0.0)


def _run(c, linear=False, prewait=False, mxfp8=False, n1=None, use_pdl=False, out=None):
    total_q = c["q"].shape[0]
    if out is None:
        out = torch.empty(total_q, WIDTH, dtype=torch.bfloat16, device="cuda")
    q8 = torch.zeros(total_q, WIDTH, dtype=torch.uint8, device="cuda") if mxfp8 else None
    sf_bytes = 128 * (WIDTH // 32) * ((total_q + 127) // 128)
    sf = torch.zeros(sf_bytes, dtype=torch.uint8, device="cuda") if mxfp8 else None
    _op()(
        c["q"].view(torch.uint8),
        c["k"],
        c["v"],
        c["ksc"],
        c["vsc"],
        c["kgs"],
        c["vgs"],
        c["topk"],
        c["bt"],
        c["seq"],
        out,
        q8,
        sf,
        WIDTH // 128,
        c["dql"],
        SM_SCALE,
        linear,
        use_pdl,
        prewait,
        n1,
    )
    return out, q8, sf


# TP2WIDE_LC2 steps of the K7 (qlen 8) verify at 5 / 16 requests (40 / 128 rows), mixed lengths with 128-token edges
# inside the verify rows and a zero-length padding request.
_WIDE_CASES = {
    "k7-c5": dict(seq_lens=[165521, 20000, 1285, 129, 0], dql=8),
    "k7-c16": dict(
        seq_lens=[165521] + [(40000, 20000, 1285, 129, 2056, 136)[i % 6] for i in range(14)] + [0],
        dql=8,
    ),
}


def _check_handoff(out, q8, sf, total_q, alloc):
    """The MXFP8 hand-off the kernel wrote for its own rows ``out`` against ``mxfp8_handoff_reference``."""
    ref_q8, ref_sf = mxfp8_handoff_reference(out, alloc)
    # Tolerance: exact for the scales: each UE8M0 exponent is chosen from the exact amax of the kernel's own BF16 block
    # (a max, no rounding), so kernel and reference pick the same power of two.
    assert_close_to_reference(sf[: ref_sf.numel()], ref_sf, atol=0, rtol=0, what="sf")
    # Tolerance: one E4M3 code step (2^-3 relative, or the subnormal step 2^-9) in code units: under the same scale
    # each code is one rounding of an exactly scaled BF16 value, so an approximate reciprocal in the kernel can move it
    # at most one code. A wrong layout or block scale is many steps off.
    e4m3 = torch.float8_e4m3fn
    assert_close_to_reference(
        q8[:total_q].view(e4m3).float(),
        ref_q8.view(e4m3).float(),
        atol=2.0**-9,
        rtol=2.0**-3,
        what="q8",
    )


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    """The catalog entry's cells through its own __call__ (guarded by is_valid) and its own reference."""
    spec = cell.spec
    c = _case(
        list(spec["seq_lens"]),
        seed=zlib.crc32(cell.why.encode()) % 2**31,
        dql=spec["decode_query_len"],
    )
    total_q = c["q"].shape[0]
    # the hand-off buffers hold whole 128-row tiles (MergeMxfp8.MAX_ROWS)
    alloc = (total_q + 127) // 128 * 128
    out = torch.empty(total_q, WIDTH, dtype=torch.bfloat16, device="cuda")
    q8 = torch.zeros(alloc, WIDTH, dtype=torch.uint8, device="cuda") if spec["mxfp8"] else None
    sf = (
        torch.zeros(alloc * (WIDTH // 32), dtype=torch.uint8, device="cuda")
        if spec["mxfp8"]
        else None
    )
    args = (
        c["q"].view(torch.uint8),
        c["k"],
        c["v"],
        c["ksc"],
        c["vsc"],
        c["kgs"],
        c["vgs"],
        c["topk"],
        c["bt"],
        c["seq"],
        out,
        q8,
        sf,
        WIDTH // 128,
        c["dql"],
        SM_SCALE,
        spec["linear_softmax"],
        False,
        spec["prewait"],
    )
    certifying(op)
    op(*args)
    ref = op.reference(*args)
    assert_within_ulp(out, ref, element_ulp=_ELEMENT_ULP, rms_ulp=_RMS_ULP)
    assert torch.isfinite(out.float()).all()
    if spec["mxfp8"]:
        _check_handoff(out, q8, sf, total_q, alloc)


# N1 (n1_ids): the layer's previous-step block ids, prefetched into L2 before the grid wait and overwritten with this
# step's. A hint: the rows stay in the reference's band whatever the buffer holds; the ids it ends with are exact.


def _n1_expected(c, rows, before=None):
    """The buffer after a launch: row ``tok`` < T holds topk[h, tok, r] for r below the token's block count, else -1;
    rows at or past T keep what they held (``before``, default -1)."""
    total_q, dql = c["q"].shape[0], c["dql"]
    exp = (
        before.clone()
        if before is not None
        else torch.full((KV_HEADS, rows, TOPK), -1, dtype=torch.int32, device="cuda")
    )
    for tok in range(min(total_q, rows)):
        r, qo = divmod(tok, dql)
        kv_len = max(int(c["seq"][r]) - dql + qo + 1, 0)
        real = min(TOPK, (kv_len + PAGE - 1) // PAGE)
        exp[:, tok] = -1
        exp[:, tok, :real] = c["topk"][:, tok, :real]
    return exp


def _n1_garbage(rows, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    ids = torch.randint(
        -5, 1 << 20, (KV_HEADS, rows, TOPK), dtype=torch.int32, device="cuda", generator=gen
    )
    ids[0, :, 0] = 2**31 - 1
    ids[1, :, 0] = -(2**31)
    return ids


# In-model request counts (1, 2, 4, 5, 8 Eagle3 verify requests of 4 rows), a full 128-row step, a plain decode.
_N1_CASES = {
    "m1": dict(seq_lens=[165521]),
    "m2": dict(seq_lens=[165521, 98765]),
    "m4": dict(seq_lens=[165521, 120000, 700, 30000]),
    "m5": dict(seq_lens=[165521, 4, 130, 98765, 5000]),
    "m8": dict(seq_lens=[165521, 98765, 64000, 30000, 20000, 5000, 700, 130]),
    "m32": dict(seq_lens=[4096 * (i + 1) + 77 * i for i in range(32)]),
    "m2-dql1": dict(seq_lens=[165521, 5000], dql=1),
    "k7-c5": _WIDE_CASES["k7-c5"],
    "k7-c16": _WIDE_CASES["k7-c16"],
}


@pytest.mark.parametrize("name", list(_N1_CASES))
def test_n1_ids_recorded_and_rows_in_band(name) -> None:
    c = _case(seed=11, **_N1_CASES[name])
    total_q = c["q"].shape[0]
    alloc = (total_q + 127) // 128 * 128
    ref = _reference(c)
    for mxfp8 in (False, True):
        ids = torch.full((KV_HEADS, 128, TOPK), -1, dtype=torch.int32, device="cuda")
        # First step (all -1: no prefetch), second (last step's ids: prefetch), then stale garbage ids.
        for step, init in enumerate((None, None, _n1_garbage(128, 3))):
            if init is not None:
                ids.copy_(init)
            exp = _n1_expected(c, 128, ids)
            out, q8, sf = _run(c, mxfp8=mxfp8, n1=ids)
            torch.cuda.synchronize()
            # Tolerance: the band of test_certified_cells (_ELEMENT_ULP / _RMS_ULP of the float64 reference).
            elem, rms = _band(out, ref)
            assert elem <= _ELEMENT_ULP and rms <= _RMS_ULP, (mxfp8, step, elem, rms)
            if mxfp8:
                _check_handoff(out, q8, sf, total_q, alloc)
            # Tolerance: exact; the ids are copied from the selection (integer data, no arithmetic).
            assert torch.equal(ids, exp), (mxfp8, step)
    if total_q > 1:
        # A buffer with fewer rows than the step: those rows record, the rest skip both prefetch and record.
        rows = total_q // 2
        ids = torch.full((KV_HEADS, rows, TOPK), -1, dtype=torch.int32, device="cuda")
        out, _, _ = _run(c, n1=ids)
        torch.cuda.synchronize()
        elem, rms = _band(out, ref)
        assert elem <= _ELEMENT_ULP and rms <= _RMS_ULP, (elem, rms)
        assert torch.equal(ids, _n1_expected(c, rows))
