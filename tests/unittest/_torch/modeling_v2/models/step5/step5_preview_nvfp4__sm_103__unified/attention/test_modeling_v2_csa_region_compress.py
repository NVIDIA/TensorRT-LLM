# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the csa_region_compress entry: the cells, the wrong variants
the band rejects, both guards and reused input buffers."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.step5.step5_preview_nvfp4__sm_103__unified.ops.attention.csa_region_compress import (  # noqa: E501
    PROXY_DIM,
    REGION_SIZE,
    RegionSummaryExpectation,
)
from tensorrt_llm._torch.modeling_v2.models.step5.step5_preview_nvfp4__sm_103__unified.ops.attention.csa_region_compress import (  # noqa: E501
    csa_region_compress as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401 — path above; fixture by name

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")

DEV = "cuda"

#: Relative bound on an fp32 evaluation's error, in units of `magnitude`.
#: With u = 2^-24: each weight is exp of an exact bf16 difference (CUDA expf,
#: <= 2 ulp = 4u), the product with k adds u and the 8-term sum (n - 1) u = 7u,
#: so the numerator is within 12u of the exact sum of |w k|; the denominator
#: within 4u + 7u = 11u; the divide u. 24u in all; 2^-18 = 64u leaves 2.7x.
REL_BOUND = 2.0**-18
#: Subnormal exponentials can flush to zero. After division by the floor
#: their contribution is below this bound for the tested key range.
ABS_BOUND = 2.0**-51

#: Checkpoint scale, measured on the indexer of sparse layers 3 and 7 over the
#: oracle's 6101-token gsm8k prompt: k (LayerNorm + RoPE) RMS 0.99..1.01, |k|
#: max 8.4; z RMS 1.3 (layer 7) .. 2.9 (layer 3), range -8.9..14.3; a channel's
#: best logit at most 15.3 nats below its region maximum.
K_RMS = 1.0
Z_NOISE = 2.0
Z_CHANNEL = 2.0


def _bracket(exp: RegionSummaryExpectation) -> tuple[torch.Tensor, torch.Tensor]:
    """Round both ends of the FP32 arithmetic error interval to BF16."""
    eps = REL_BOUND * exp.magnitude + ABS_BOUND
    return (exp.unrounded - eps).bfloat16().float(), (exp.unrounded + eps).bfloat16().float()


def _violations(out: torch.Tensor, exp: RegionSummaryExpectation) -> int:
    lo, hi = _bracket(exp)
    value = out.float()
    return int((~((value >= lo) & (value <= hi))).sum().item())


def _compare(out: torch.Tensor, exp: RegionSummaryExpectation) -> None:
    """Allow an adjacent BF16 code only if the FP32 error band crosses a rounding boundary."""
    assert out.dtype == torch.bfloat16
    assert out.shape == exp.summary.shape, (out.shape, exp.summary.shape)
    assert out.is_contiguous()
    lo, hi = _bracket(exp)
    bad = _violations(out, exp)
    ambiguous = int((lo != hi).sum().item())
    assert bad == 0, f"{bad} of {out.numel()} outside the band ({ambiguous} ambiguous codes)"


def _build(spec: dict, seed: int):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    regions = spec["regions"]
    shape = (regions, REGION_SIZE, PROXY_DIM)
    dist = spec.get("dist", "ckpt")
    if dist == "ckpt":
        k = torch.randn(shape, generator=gen, device=DEV) * K_RMS
        z = (
            torch.randn(shape, generator=gen, device=DEV) * Z_NOISE
            + torch.randn((1, 1, PROXY_DIM), generator=gen, device=DEV) * Z_CHANNEL
        )
    elif dist == "spread":
        # Channel d's logits sit ~d * 120/255 nats below the region's maximum:
        # unaffected below ~46, shrunk by the 1e-20 floor up to ~104, zero beyond.
        k = torch.randn(shape, generator=gen, device=DEV) * K_RMS
        gaps = torch.linspace(0.0, 120.0, PROXY_DIM, device=DEV)
        z = torch.randn(shape, generator=gen, device=DEV) - gaps
    elif dist == "midpoint":
        # The means of equal counts of adjacent BF16 values are exact ties.
        start = (torch.arange(PROXY_DIM, device=DEV) % 128) / 128 + 1
        k = start.expand(shape).clone()
        k[:, 4:] += 1 / 128
        z = torch.zeros_like(k)
    elif dist == "large":
        k = torch.full(shape, 1024.0, device=DEV)
        k[..., 1::2].neg_()
        z = torch.zeros_like(k)
    else:
        raise AssertionError(f"unknown dist {dist!r}")
    return (
        k.to(torch.bfloat16).contiguous(),
        z.to(torch.bfloat16).contiguous(),
    )


def _seed(why: str) -> int:
    return zlib.crc32(why.encode()) % 2**31


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying):  # noqa: F811
    certifying(op)
    k, z = _build(cell.spec, _seed(cell.why))
    k_before, z_before = k.clone(), z.clone()
    out = op(k, z)
    assert torch.equal(k, k_before) and torch.equal(z, z_before), "inputs were modified"
    _compare(out, op.reference(k, z))


def _cell(dist: str):
    return next(c for c in op.CELLS if c.spec.get("dist", "ckpt") == dist)


def test_cells_reach_their_regimes():
    """Check denominator flooring, ties to even and the dynamic range of the stored keys."""
    k, z = _build(_cell("spread").spec, _seed(_cell("spread").why))
    exp = op.reference(k, z)
    assert (exp.unrounded.abs() < 0.01 * k.float().abs().mean(1)).any()
    assert (op(k, z) == 0).any()
    k, z = _build(_cell("midpoint").spec, 1)
    actual = op(k, z)
    assert torch.equal(actual, op.reference(k, z).summary)
    assert torch.equal(actual[:, ::2], k[:, 0, ::2])
    assert torch.equal(actual[:, 1::2], k[:, 4, 1::2])
    k, z = _build(_cell("large").spec, 1)
    assert torch.equal(op(k, z), k[:, 0])


def test_wrong_variants_land_outside_the_band():
    """Plausible misreadings of the compressor, each run on the cell built to
    expose it; every one must leave the band somewhere."""

    found = {}
    k, z = _build(_cell("spread").spec, _seed(_cell("spread").why))
    w = torch.exp(z.float() - z.float().amax(dim=1, keepdim=True))
    found["per-channel shift"] = _violations(
        ((w * k.float()).sum(1) / w.sum(1)).bfloat16(), op.reference(k, z)
    )

    k, z = _build({"regions": 128}, 7)
    exp = op.reference(k, z)
    found["softmax over channels"] = _violations(
        (torch.softmax(z.float(), dim=2) * k.float()).sum(1).bfloat16(), exp
    )
    found["mean ignoring z"] = _violations(k.float().mean(1).bfloat16(), exp)
    found["softmax over tokens of k, weighting z"] = _violations(
        (torch.softmax(k.float(), dim=1) * z.float()).sum(1).bfloat16(), exp
    )

    inside = [name for name, bad in found.items() if bad == 0]
    assert not inside, f"variants inside the band: {inside}; counts {found}"


def test_guard_refuses_broadcast_logits():
    """A `z` of `[R, 8, 1]` (or `[1, 8, D]`) beside a full `k` is accepted and
    returns `[R, D]`, computed from logits that are not the region's."""
    k, z = _build({"regions": 32}, 11)
    narrow = z[:, :, :1].contiguous()
    out = op(k, narrow)
    assert out.shape == (32, PROXY_DIM)
    assert _violations(out, op.reference(k, z)) > 0, "the broadcast answer should be wrong"
    for bad in (narrow, z[:1].contiguous()):
        with pytest.raises(AssertionError, match="broadcasts silently"):
            with validating(op):
                op(k, bad)


def test_guard_refuses_incompatible_keys() -> None:
    k, z = _build({"regions": 1}, 12)
    with pytest.raises(AssertionError, match="K and Z must be BF16"):
        with validating(op):
            op(k.float(), z)


def test_empty_call_returns_empty():
    """No region completed this step: `[0, 8, 256]` in, `[0, 256]` out."""
    empty = torch.empty((0, REGION_SIZE, PROXY_DIM), dtype=torch.bfloat16, device=DEV)
    out = op(empty, empty)
    assert out.shape == (0, PROXY_DIM) and out.dtype == torch.bfloat16


def test_refill_region_inputs() -> None:
    """Compression reads updated keys and logits from reused decode buffers."""
    k, z = _build({"regions": 128}, 21)
    _compare(op(k, z), op.reference(k, z))
    k_new, z_new = _build({"regions": 128}, 22)
    k.copy_(k_new)
    z.copy_(z_new)
    out = op(k, z)
    assert torch.equal(out, op(k_new, z_new))
    _compare(out, op.reference(k_new, z_new))
