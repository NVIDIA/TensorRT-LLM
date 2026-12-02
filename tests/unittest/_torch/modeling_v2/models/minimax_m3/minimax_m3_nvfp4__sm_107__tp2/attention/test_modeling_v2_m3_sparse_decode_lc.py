# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for this target's m3_sparse_decode_lc entry (one-launch long-context sparse decode, TP2 geometry).

Every cell runs through the op (the family library's kernel the target calls) and is compared with the op's float64
reference: the BF16 rows within a band of row-scaled BF16 ulps, the MXFP8 o_proj hand-off (q8, sf) exactly against
``mxfp8_handoff_reference`` of the rows the kernel wrote. Each cell runs again with a stale N1 id buffer (the layer's
previous-step block ids, a prefetch hint): the rows stay within the band and the buffer ends holding this step's ids.
"""

import zlib

import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops.attention.m3_sparse_decode_lc import (  # noqa: E501
    m3_sparse_decode_lc as op,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops.attention.m3_sparse_decode_lc import (  # noqa: E501
    mxfp8_handoff_reference,
)

__extra_import_path__ = ["../../../..", "~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402
from _validating import (  # noqa: E402, F401 — needs the path declared above
    assert_within_ulp,
    certifying,
)

PAGE, DIM, TOPK, GROUP, KV_HEADS = 128, 128, 16, 16, 2
WIDTH = KV_HEADS * GROUP * DIM
SM_SCALE = DIM**-0.5
# Tolerance: element_ulp=2, rms_ulp=0.5, in BF16 ulps (2^-8) of each output row's (4096 wide) largest |reference|
# and of the relative RMS: K / V (E2M1 x E4M3) and q (E4M3) are exact in FP16, QK and PV accumulate in fp32 on the
# tensor cores, so the gap to the float64 reference is the kernel's single BF16 rounding (half an ulp of the element,
# at most half a row ulp), the FP16 rounding of the softmax probabilities before PV (2^-11 relative each, random signs
# over up to 2048 keys: well under one row ulp), ex2.approx and the fp32 split-K merge (2^-22 relative); 2 ulps covers
# their sum. The roundings are unbiased, so the RMS stays under half an ulp. A dropped block or a wrong page moves
# whole rows by many ulps.
_ELEMENT_ULP = 2.0
_RMS_ULP = 0.5

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)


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
    _check(out, q8, sf, ref, total_q, alloc, "out")

    # The same step with a stale N1 buffer (ids out of range included): the hint must not change a row, and the buffer
    # ends holding this step's ids for the next step (rows past T keep what they held).
    before = _n1_garbage(128, 3)
    ids = before.clone()
    out_n1 = torch.empty_like(out)
    q8_n1 = torch.zeros_like(q8) if q8 is not None else None
    sf_n1 = torch.zeros_like(sf) if sf is not None else None
    op(*args[:10], out_n1, q8_n1, sf_n1, *args[13:], ids)
    _check(out_n1, q8_n1, sf_n1, ref, total_q, alloc, "out with n1_ids")
    # Tolerance: exact; the recorded ids are a copy of the step's integer table.
    assert torch.equal(ids, _n1_expected(c, 128, before))


def _check(out, q8, sf, ref, total_q, alloc, what) -> None:
    assert torch.isfinite(out.float()).all(), what
    assert_within_ulp(out, ref, element_ulp=_ELEMENT_ULP, rms_ulp=_RMS_ULP)
    if q8 is None:
        return
    ref_q8, ref_sf = mxfp8_handoff_reference(out, alloc)
    # Tolerance: exact. The reference applies the kernel's hand-off arithmetic to the op's own BF16 rows: amax is
    # exact, the UE8M0 exponent comes from the bits of the one fp32 product amax * fp32(1/448) rounded up, the scale
    # is a power of two (x * 2^(127 - e) is exact), and the E4M3 round-to-nearest of an exact value (saturating) has
    # one answer; the scale bytes are integers placed in the 128x4 swizzle.
    assert_close_to_reference(q8[:total_q], ref_q8, atol=0, rtol=0, what=f"{what} q8")
    assert_close_to_reference(sf, ref_sf, atol=0, rtol=0, what=f"{what} sf")


# N1 (n1_ids): the layer's previous-step block ids, prefetched into L2 before the grid wait and overwritten with this
# step's.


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
