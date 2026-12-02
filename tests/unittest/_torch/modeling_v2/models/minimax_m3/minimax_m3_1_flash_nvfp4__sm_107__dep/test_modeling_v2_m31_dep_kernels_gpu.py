# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-M3.1 DEP target's kernels on an SM107 GPU (neither is an ``OpWrapper``: each test holds its reference).

TOPP_DET with keep_all_ge1 off renorms like FlashInfer's deterministic top_p_renorm_probs on every row, including rows
with top_p = 1 (greedy and CUDA-graph padding rows), at the DEP K7 draft and verify widths: the kept set is a top set
that differs from FlashInfer's only at the pivot, and the values are the kept probabilities over their exact sum. The
sparse decode's MXFP8 o_proj hand-off (OWN-T's where it is built and takes the call, and LC2's) is the MXFP8 quantize
(the catalog reference) of the decode's own BF16 output on each step's rows.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.quantization.mxfp8_quantize import Mxfp8Quantize
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
    lc2_decode,
    merge_mxfp8,
    topp_det,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402

_VOCAB = 200064


def _sm107() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)


pytestmark = pytest.mark.skipif(not _sm107(), reason="needs an SM107 GPU")


def _top_p(rows: int, mode: str) -> torch.Tensor:
    top_p = torch.full((rows,), 0.95, dtype=torch.float32, device="cuda")
    if mode == "mixed":
        top_p[1::2] = 1.0
    elif mode == "ones":
        top_p.fill_(1.0)
    elif mode == "low":
        top_p.fill_(0.5)
    return top_p


# Each fp32 sum the renorm takes (the pivot search's partial sums, the kept mass) is a blocked sum: a few adds per
# thread, a 1024-thread tree (10 levels), a running total over at most 49 tiles of 4096 and at most 16 CTAs per row,
# under 128 roundings deep, so it is within 128 * 2**-24 = 2**-17 of the exact sum of a row (mass <= 1), on the kernel
# and on FlashInfer alike.
_SUM_EPS = 2.0**-17


@pytest.mark.parametrize("mode", ["p095", "mixed", "ones", "low"])
@pytest.mark.parametrize("rows", [19, 448])
def test_topp_det_renorms_like_flashinfer_on_every_row(rows, mode):
    flashinfer = pytest.importorskip("flashinfer")
    assert topp_det.topp_det_op() is not None, (
        "the family library lacks minimax_m31_topp_renorm_det_v3"
    )
    gen = torch.Generator(device="cuda").manual_seed(rows * 31 + 1)
    logits = torch.randn(rows, _VOCAB, device="cuda", generator=gen)
    probs = torch.softmax(logits, dim=-1).contiguous()
    top_p = _top_p(rows, mode)
    expected = flashinfer.sampling.top_p_renorm_probs(probs, top_p, is_deterministic=True)
    out = topp_det.top_p_renorm_det(probs, top_p)
    assert out is not None
    torch.cuda.synchronize()
    p = probs.double()
    keep, want_keep = out > 0, expected > 0
    assert bool(keep.any(dim=-1).all()), "a row kept nothing"
    # Tolerance: exact; the kept set is a top set (every kept probability >= every dropped one in its row): comparisons
    # of the same input values, no arithmetic.
    lowest_kept = torch.where(keep, p, float("inf")).amin(dim=-1)
    highest_dropped = torch.where(keep, float("-inf"), p).amax(dim=-1)
    assert bool((lowest_kept >= highest_dropped).all()), "the kept set is not a top set"
    # Tolerance (kept set): each side keeps the smallest top set whose computed mass reaches top_p, so its exact mass is
    # within 2**-17 of top_p, plus its smallest kept probability; the two sets are nested and differ only at the pivot,
    # by a mass of at most 2 * 2**-17 plus the largest probability in the difference (a dropped or extra tile is ~2e-2).
    differ = keep ^ want_keep
    differ_mass = torch.where(differ, p, 0.0).sum(dim=-1)
    differ_max = torch.where(differ, p, 0.0).amax(dim=-1)
    assert bool((differ_mass <= 2 * _SUM_EPS + differ_max).all()), float(
        (differ_mass - differ_max).max()
    )
    # Tolerance: atol=0, rtol=2**-15: on its kept set the kernel returns p / S, S its fp32 kept mass, within 2**-17 of
    # the exact mass M >= 0.5 - 2**-17 (top_p >= 0.5 here), so relative 2**-17 / 0.49 < 2**-15.9, plus one fp32
    # division (2**-24); the reference is the exact p / M in float64 on the same set.
    want = torch.where(keep, p / torch.where(keep, p, 0.0).sum(dim=-1, keepdim=True), 0.0)
    assert_close_to_reference(out.double(), want, atol=0.0, rtol=2.0**-15, what="renormed probs")


def _lc2_step(rows: int, seed: int):
    """The sparse decode hook's arguments for one K7 verify step of rows // 8 requests at 4 KV heads: random
    packed-NVFP4 K / V over 3..9 pages per request, E4M3 block scales in [0.25, 2], and top-16 tables that select
    every causal block of a row (none has more than 9)."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    reqs = rows // 8
    lens = [128 * (3 + (r * 5) % 7) - 40 for r in range(reqs)]
    pages = [(n + 127) // 128 for n in lens]
    table = torch.zeros(reqs, max(pages), dtype=torch.int32)
    topk = torch.full((rows, 4, 16), -1, dtype=torch.int32)
    start = 0
    for r, n in enumerate(pages):
        table[r, :n] = torch.arange(start, start + n, dtype=torch.int32)
        start += n
        for t in range(8):
            blocks = (lens[r] - 7 + t + 127) // 128
            topk[r * 8 + t, :, :blocks] = torch.arange(blocks, dtype=torch.int32)
    cache = torch.randint(
        0, 256, (start, 2, 4, 128, 64), dtype=torch.uint8, device="cuda", generator=gen
    )
    scales = torch.rand((start, 2, 4, 128, 8), device="cuda", generator=gen) * 1.75 + 0.25
    scales = scales.to(torch.float8_e4m3fn).view(torch.uint8)
    q = (torch.randn((rows, 64, 128), device="cuda", generator=gen) * 2.0).to(torch.float8_e4m3fn)
    args = (
        q,
        cache[:, 0],
        cache[:, 1],
        topk.cuda().permute(1, 0, 2),
        table.cuda(),
        torch.tensor(lens).int().cuda(),
    )
    kwargs = dict(
        sm_scale=128**-0.5,
        output=torch.empty((rows, 64, 128), dtype=torch.bfloat16, device="cuda"),
        decode_query_len=8,
        k_block_scale=scales[:, 0],
        v_block_scale=scales[:, 1],
        k_global_scale=torch.full((4,), 0.05, device="cuda")[:1],
        v_global_scale=torch.full((4,), 0.03, device="cuda")[:1],
    )
    return args, kwargs


# "default": the decode the target runs (OWN-T where it is built and takes the call, else LC2); "lc2": LC2 forced, so
# its hand-off is also checked on a build that has OWN-T.
_DECODES = pytest.mark.parametrize("decode", ["default", "lc2"])


def _pick_decode(monkeypatch, decode: str) -> None:
    if decode == "lc2":
        monkeypatch.setattr(lc2_decode, "own_t_op", lambda: None)


def _swizzled_at(rows: int, groups: int) -> torch.Tensor:
    """Byte index of each (row, 32-column group) UE8M0 scale in the 128 x 4 swizzled tiles."""
    r = torch.arange(rows, device="cuda").view(-1, 1)
    k = torch.arange(groups, device="cuda").view(1, -1)
    tile = (groups + 3) // 4 * 512
    return (r // 128) * tile + (k // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + k % 4


@_DECODES
def test_merge_mxfp8_hand_off_is_the_quantize_of_the_decode_output(monkeypatch, decode):
    """From the widest step down, so each narrower step's scale tiles hold the previous step's rows past its own: the
    hand-off the decode publishes is the MXFP8 quantize (the catalog reference) of its own BF16 output, on the step's
    rows: E4M3 codes and every swizzled UE8M0 scale byte the o_proj GEMM reads."""
    assert lc2_decode.lc2_op() is not None, (
        "the family library lacks minimax_m3_sm107_tp2_sparse_decode_lc"
    )
    _pick_decode(monkeypatch, decode)
    monkeypatch.setattr(merge_mxfp8, "_BUFFERS", {})
    device = torch.device("cuda", torch.cuda.current_device())
    lc2_decode.reserve_workspace(device)
    merge_mxfp8.reserve(device)
    for rows in (448, 256, 192, 136, 88, 64, 40, 32, 16, 8):
        args, kwargs = _lc2_step(rows, seed=rows)
        lc2_decode.dep_lc2_decode(*args, **kwargs)
        out = kwargs["output"].view(rows, 8192)
        q8, sf = merge_mxfp8.SLOT.take(out)
        want_q, want_sf = Mxfp8Quantize().reference(out, True, 32)
        at = _swizzled_at(rows, 8192 // 32)
        # Tolerance: exact; each UE8M0 scale is chosen from the exact amax of its 32 BF16 values (a power of two, no
        # rounding).
        assert_close_to_reference(
            sf.view(torch.uint8).flatten()[at],
            want_sf.view(torch.uint8).flatten()[at],
            atol=0,
            rtol=0,
            what=f"{rows} rows: UE8M0 scales",
        )
        # Tolerance: one E4M3 code (rtol=2**-3, atol=2**-9 the subnormal step) on the codes, which share those scales:
        # x / 2^k is exact, so both sides round the same value to E4M3, and differ by at most one code if one of them
        # does not round to nearest even.
        assert_close_to_reference(
            q8.float(), want_q.float(), atol=2.0**-9, rtol=2.0**-3, what=f"{rows} rows: E4M3 codes"
        )
