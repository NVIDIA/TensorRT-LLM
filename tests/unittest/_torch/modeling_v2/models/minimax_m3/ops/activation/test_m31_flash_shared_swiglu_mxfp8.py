# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the activation/m3_shared_swiglu_mxfp8 entry (SWQ) of the MiniMax-M3.1-Flash sm_107 tp2 and tp8
targets, and for the native producer ``mv2_minimax_m3::minimax_m31_swiglu_oai_mxfp8_decode`` that those targets call
on SWQ's rows (tp2 17..32 at width 1536, tp8 9..16 at width 384).

SWQ is the shared expert's SwiGLU-OAI written directly as the down projection's MXFP8 activation; its reference is
``silu_and_mul`` + ``mxfp8_quantize(h, True)``. On a scale-code-0 block the stock pair publishes inf / NaN and SWQ
writes data quantized with the exact reciprocal 2^127. The tests compare the dequantized MXFP8 values with the
reference's within one E4M3 code (derived at ``_assert_mxfp8_close``).
"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.activation.m3_shared_swiglu_mxfp8 import (  # noqa: E501
    m3_shared_swiglu_mxfp8 as op,
)

__extra_import_path__ = ["../../../..", "~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402
from _validating import validating  # noqa: E402 — needs the path declared above

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
    pytest.skip("the sm_107 targets run on SM107 only", allow_module_level=True)

OAI = (7.0, 1.702, 1.0)
U8 = torch.uint8

# Every target's cells; a shape two targets share runs once.
CELLS = []
for _tp, _cells in op.CELLS_BY_TP.items():
    CELLS += [(_tp, c) for c in _cells if all(c.spec != s.spec for _, s in CELLS)]

# The native producer's shapes: the tp2 (1536) and tp8 (384) shared widths, at the rows the targets call it on and
# at the 128-row scale-tile edge.
NATIVE_SHAPES = [(rows, inter) for inter in (384, 1536) for rows in (1, 9, 16, 17, 32, 128, 129)]

# Rows with planted scale-code-0 blocks, at each target's width.
CODE0_SHAPES = [(9, 384), (32, 384), (17, 1536), (32, 1536)]


def _inputs(rows, inter, seed, scale, edges):
    """Random [rows, 2 * inter]; with ``edges``, a gate row past the clamp, an all-zero row and a -0.0 row."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, 2 * inter, generator=g, device="cuda") * scale
    if edges and rows >= 4:
        x[1, :inter] = x[1, :inter].abs() + OAI[0]
        x[2] = 0.0
        x[3] = -0.0
    return x.to(torch.bfloat16).contiguous()


def _native(x, finite_code0):
    rows, inter = x.shape[0], x.shape[1] // 2
    nb_pad = (inter // 32 + 3) // 4 * 4
    q = torch.full((rows, inter), 0x7F, dtype=U8, device="cuda").view(torch.float8_e4m3fn)
    sf = torch.full(((rows + 127) // 128 * 128 * nb_pad,), 0xAB, dtype=U8, device="cuda")
    family_ops().minimax_m31_swiglu_oai_mxfp8_decode(x, q, sf, finite_code0)
    return q, sf


def _stock_pair(x):
    h = torch.ops.trtllm.silu_and_mul(
        x, swiglu_limit=OAI[0], swiglu_alpha=OAI[1], swiglu_beta=OAI[2]
    )
    q, sf = torch.ops.trtllm.mxfp8_quantize(h, True)
    return q.view(h.shape), sf.view(-1), h


def _scale_index(m, nb, device):
    """Flat positions of the [m, nb] live blocks in the 128x4-swizzled scale layout."""
    nbp = (nb + 3) // 4 * 4
    r = torch.arange(m, device=device).view(-1, 1)
    c = torch.arange(nb, device=device).view(1, -1)
    return (
        (c % 4) + (c // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (r // 128) * (128 * nbp)
    )


def _scale_bytes(sf, m, nb):
    """Un-swizzle the 128x4 scale layout to [m, nb] bytes."""
    return sf.view(torch.uint8).view(-1)[_scale_index(m, nb, sf.device)]


def _assert_mxfp8_close(q, sf, rq, rsf, m, nb, what, blocks=None) -> None:
    """Hold an MXFP8 output (E4M3 ``q`` [m, nb * 32], 128x4-swizzled UE8M0 ``sf``) to the reference's.

    Both compute h = SwiGLU-OAI in fp32 and round it once to bf16; their sigmoid / exp may differ by a few fp32 ulps,
    which moves h by at most one bf16 ulp (2^-8 relative), far below one E4M3 code (2^-3 relative). So:
    - the scale code (UE8M0 of amax(h) / 448, rounded up) is the reference's or one higher / lower, when one bf16 ulp
      of the block's amax crosses a power of two: atol 1 on the code;
    - each value, in units of the reference's block scale, rounds h / scale to E4M3 on both sides, so the two land on
      the same or adjacent codes: rtol 2^-3 (one code step, relative to the value) and atol 2^-8 (one subnormal E4M3
      step, 2^-9, doubled for a kernel scale one code higher);
    - the scale bytes past the live [m, nb] blocks are a constant zero fill: exact.
    A wrong layout, a wrong scale exponent or a dropped term is many codes off. ``blocks`` limits the value check to
    a [m, nb] boolean mask."""
    e, re = _scale_bytes(sf, m, nb), _scale_bytes(rsf, m, nb)
    sel = torch.ones(m, nb, dtype=torch.bool, device=q.device) if blocks is None else blocks
    assert_close_to_reference(
        e.float()[sel], re.float()[sel], atol=1.0, rtol=0.0, what=f"{what}: scale code"
    )
    got = q.float().view(m, nb, 32) * torch.exp2(e.float() - re.float()).unsqueeze(-1)
    want = rq.float().view(m, nb, 32)
    assert_close_to_reference(
        got[sel], want[sel], atol=2**-8, rtol=2**-3, what=f"{what}: q at the reference scale"
    )
    live = torch.zeros(sf.numel(), dtype=torch.bool, device=sf.device)
    live[_scale_index(m, nb, sf.device)] = True
    pad = sf.view(torch.uint8).view(-1)[~live]
    # Tolerance: exact; the padding scale bytes are a constant zero fill (no arithmetic).
    assert_close_to_reference(pad, torch.zeros_like(pad), atol=0, rtol=0, what=f"{what}: padding")


@pytest.mark.parametrize("tp,cell", CELLS, ids=[f"tp{tp}-{c.why[:44]}" for tp, c in CELLS])
def test_certified_cells(tp, cell) -> None:
    """Every target's cells, on random inputs with a gate row past the clamp, a zero row and a -0.0 row."""
    m, inter = cell.spec["m"], cell.spec["inter"]
    x = _inputs(m, inter, zlib.crc32(cell.why.encode()) % 2**31, 4.0, edges=True)
    with validating(op):
        q, sf = op(x, *OAI)
    rq, rsf = op.reference(x, *OAI)
    assert q.dtype == torch.float8_e4m3fn
    # Tolerance: one E4M3 code at the reference's block scale, the scale code within one (derived at
    # _assert_mxfp8_close).
    _assert_mxfp8_close(q, sf, rq, rsf, m, inter // 32, f"tp{tp} {cell.why[:40]}")


@pytest.mark.parametrize("rows,inter", NATIVE_SHAPES)
def test_native_producer(rows, inter) -> None:
    """The native producer, in both modes, against SWQ's reference at the rows the targets call it on."""
    x = _inputs(rows, inter, rows * 131 + inter, 4.0, edges=True)
    rq, rsf = op.reference(x, *OAI)
    for finite_code0 in (True, False):
        q, sf = _native(x, finite_code0)
        # Tolerance: one E4M3 code at the reference's block scale, the scale code within one (derived at
        # _assert_mxfp8_close); these inputs reach no scale-code-0 block, where the two modes differ.
        _assert_mxfp8_close(
            q, sf, rq, rsf, rows, inter // 32, f"finite_code0={finite_code0} {rows}x{inter}"
        )


# MV2-EXCEPTION(unit-test): regression test; scale-code-0 blocks (amax / 448 <= 2^-127), which the stock
# silu_and_mul + mxfp8_quantize pair publishes as inf / NaN, are kept finite by SWQ and the native producer (#22261)
@pytest.mark.parametrize("m,inter", CODE0_SHAPES)
def test_scale_code0_blocks(m, inter) -> None:
    """Planted blocks at and around scale code 0: SWQ keeps the stock scale code, writes data quantized with the exact
    reciprocal 2^127 and is the stock pair on every other block; so is the native producer with finite_code0, and
    without it the stock pair (zero data on code 0)."""
    nb = inter // 32
    g = torch.Generator(device="cuda").manual_seed(151 + m)
    gate = torch.randn(m, inter, generator=g, device="cuda")
    up = torch.randn(m, inter, generator=g, device="cuda")
    pattern = torch.tensor([1.0, -0.75, 0.5, -0.25, 0.375, 0.0, -1.0, 0.625] * 4, device="cuda")
    for r in range(m):
        for j, c in enumerate([2.0**-130, 2.0**-127, 448 * 2.0**-128, 448 * 2.0**-127, 2.0**-118]):
            blk = (r * 5 + j * 2) % nb  # 5 distinct blocks per row at either width
            gate[r, blk * 32 : (blk + 1) * 32] = pattern * (2 * c)
            up[r, blk * 32 : (blk + 1) * 32] = pattern * (2 * c)
    x = torch.cat([gate, up], 1).to(torch.bfloat16)

    rq, rsf, h = _stock_pair(x)
    h = h.float()
    rbyte = _scale_bytes(rsf, m, nb)
    code0 = (rbyte == 0) & (h.view(m, nb, 32).abs().amax(-1) != 0)
    assert bool(code0.any()), "the planted blocks reach scale code 0"
    # On a code-0 block the expected data is RN-e4m3(h * 2^127), the exact reciprocal of the scale 2^-127.
    want = rq.float().view(m, nb, 32).clone()
    want[code0] = (h.view(m, nb, 32) * 2.0**127).to(torch.float8_e4m3fn).float()[code0]
    expected = want.to(torch.float8_e4m3fn).view(m, nb * 32)

    q, sf = op(x, *OAI)
    assert bool(torch.isfinite(q.float()).all()), "SWQ is finite everywhere"
    # Tolerance: one E4M3 code at the reference's block scale, the scale code within one (derived at
    # _assert_mxfp8_close); on the code-0 blocks the expected codes are RN-e4m3(h * 2^127) of the stock h.
    _assert_mxfp8_close(q, sf, expected, rsf, m, nb, "SWQ")

    # The native producer with finite_code0 is held to the same expectation; without it, to the stock pair on
    # every block but code 0, where it writes (signed) zero data.
    nq, nsf = _native(x, True)
    assert bool(torch.isfinite(nq.float()).all()), "native finite_code0 is finite everywhere"
    _assert_mxfp8_close(nq, nsf, expected, rsf, m, nb, "native finite_code0")
    q0, sf0 = _native(x, False)
    _assert_mxfp8_close(q0, sf0, rq, rsf, m, nb, "native stock mode", blocks=~code0)
    # Tolerance: exact; stock mode writes a constant (signed) zero on code-0 blocks.
    assert bool(((q0.view(U8).view(m, nb, 32)[code0] & 0x7F) == 0).all()), (
        "stock mode: code-0 data is (signed) zero"
    )
