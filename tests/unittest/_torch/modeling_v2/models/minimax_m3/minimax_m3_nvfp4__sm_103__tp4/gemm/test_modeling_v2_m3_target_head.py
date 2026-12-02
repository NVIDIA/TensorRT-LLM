# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the gemm/m3_target_head entry: the target lm_head shard GEMV over the lossless 12-bit coding of its
BF16 weight, against its reference over the op's CELLS.

* The coding round-trips bit for bit (code values and exception lists); a corrupted coding fails the check and a
  head the kernel cannot reproduce keeps the in-tree GEMM.
* Every cell: the kernel's logits are the reference's within the fp32 summation-order bound and one BF16 ulp.
"""

import zlib
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.kernels import (
    m3_target_head as target_head_kernels,  # noqa: E501
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.m3_target_head import (  # noqa: E501
    CTA_WARPS,
    HIDDEN,
    TARGET_SHARD,
    decode,
    encode_chunked,
    round_trip_ok,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.m3_target_head import (  # noqa: E501
    m3_target_head as op,
)

__extra_import_path__ = ["../../../..", "~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402
from _validating import certifying, validating  # noqa: E402, F401 — needs the path declared above

assert torch.cuda.is_available(), "m3_target_head requires a CUDA device"


def _seed(why: str) -> int:
    return zlib.crc32(why.encode()) % 2**31


def _num_sms() -> int:
    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count


def _weight(n: int, k: int, seed: int, exceptions: bool = False) -> torch.Tensor:
    """A [n, k] head of trained-weight scale; with ``exceptions``, values on both sides of the exponent window, exact
    zeros and a large outlier in many tiles."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randn(n, k, device="cuda", generator=g) * 0.02
    if exceptions:
        w[::97, ::131] = 1e-9
        w[::89, 7] = 0.0
        w[3, 5] = 7.5
        w[n - 1, k - 1] = -3.0
    return w.to(torch.bfloat16)


_EncodedHead = tuple[torch.Tensor, int, torch.Tensor, torch.Tensor, torch.Tensor]

_CODED: dict = {}


def _coded(n: int, k: int, seed: int, exceptions: bool) -> tuple[torch.Tensor, _EncodedHead]:
    """(weight, encode_chunked(weight)), built once per shape."""
    key = (n, k, seed, exceptions)
    if key not in _CODED:
        _CODED.clear()
        w = _weight(n, k, seed, exceptions)
        _CODED[key] = (w, encode_chunked(w))
    return _CODED[key]


def _args(coded, x: torch.Tensor, n: int, grid: int):
    packed, base, exc_off, exc_pos, exc_w = coded
    out = torch.full((x.shape[0], n), float("nan"), dtype=torch.bfloat16, device="cuda")
    part = torch.zeros(grid * CTA_WARPS * 256, dtype=torch.float32, device="cuda")
    counter = torch.zeros((n + 15) // 16, dtype=torch.int32, device="cuda")
    return (packed, x, out, part, counter, exc_off, exc_pos, exc_w.view(-1), base, n, grid, True)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    """The kernel against its reference: each logit within the fp32 summation-order bound and one BF16 ulp; the
    kernel re-arms its split-tile counters."""
    spec = cell.spec
    m, n, k = spec["m"], spec["n"], spec["k"]
    exceptions = spec.get("exceptions", False)
    w, coded = _coded(n, k, 1, exceptions)
    if exceptions:
        assert coded[3].numel() > 0, "the cell must exercise the exception lists"
    g = torch.Generator(device="cuda").manual_seed(_seed(cell.why))
    x = torch.randn(m, k, device="cuda", generator=g).to(torch.bfloat16)
    args = _args(coded, x, n, _num_sms())
    certifying(op)
    ref = op.reference(*args)
    out = op(*args).clone()
    torch.cuda.synchronize()
    assert not bool(args[4].any()), "the split-tile counters are not re-armed"
    # Tolerance: atol = 2 * K * 2**-24 * max_n sum_k |x_k * w_nk|, rtol = 2**-7 (one BF16 ulp). A product of two BF16
    # values is exact in fp32 (8 x 8 significant bits), so the kernel's and the reference's fp32 logits are sums of
    # the same K exact products in two orders; each is within K * 2**-24 * sum |x * w| of the exact sum (the
    # recursive-summation bound, any order), so they differ by at most atol (about 0.06 at K = 6144 here: far below
    # a wrong layout or a dropped outlier, which move a logit by O(1)). Each side then rounds once to BF16: two fp32
    # values on either side of a rounding boundary land on adjacent BF16 values, one ulp <= 2**-7 * |logit| apart.
    terms = float((x.float().abs() @ w.float().abs().t()).max())
    assert_close_to_reference(out, ref, atol=2 * k * 2.0**-24 * terms, rtol=2.0**-7, what="logits")


@pytest.mark.parametrize("n,k", [(TARGET_SHARD, HIDDEN), (4004, 1024)])
def test_round_trip_is_bitwise(n, k) -> None:
    w, coded = _coded(n, k, 1, True)
    assert coded[3].numel() > 0
    assert round_trip_ok(*coded, w)
    # Tolerance: exact; the coding does no floating point arithmetic (it splits each BF16 weight's bits into a
    # sign/mantissa byte and a 4-bit exponent code, and stores the out-of-window weights as they are).
    assert torch.equal(
        decode(*coded, n, k).view(torch.int16),
        w.view(torch.int16),
    )


def _a_shard_of_partial_tiles(monkeypatch) -> None:
    """The kernel streams whole 16-row tiles: a shard whose rows are not a multiple of 16 is not taken (the fused
    verify keeps the in-tree GEMM)."""
    w = torch.zeros(4004, 1024, dtype=torch.bfloat16, device="cuda")
    assert target_head_kernels.head_supported(SimpleNamespace(weight=w[:4000], bias=None))
    assert not target_head_kernels.head_supported(SimpleNamespace(weight=w, bias=None))


def _a_corrupted_coding(monkeypatch) -> None:
    """A flipped sign/mantissa bit, a wrong exception value or a wrong base each fail the bitwise round trip."""
    w = _weight(4004, 1024, 2, exceptions=True)
    packed, base, exc_off, exc_pos, exc_w = encode_chunked(w)
    assert round_trip_ok(packed, base, exc_off, exc_pos, exc_w, w)
    bad = packed.clone()
    bad[100] ^= 1
    assert not round_trip_ok(bad, base, exc_off, exc_pos, exc_w, w)
    bad_w = exc_w.clone()
    bad_w[0, 0] += 1e-3
    assert not round_trip_ok(packed, base, exc_off, exc_pos, bad_w, w)
    assert not round_trip_ok(packed, base + 1, exc_off, exc_pos, exc_w, w)


def _a_coding_that_fails_its_round_trip(monkeypatch) -> None:
    """prepare_head drops a coding that does not round-trip: the in-tree GEMM stays the path."""
    w = _weight(4000, 1024, 3, exceptions=True)

    def corrupt(weight, *args, **kwargs):
        packed, base, exc_off, exc_pos, exc_w = encode_chunked(weight)
        packed = packed.clone()
        packed[7] ^= 0x40
        return packed, base, exc_off, exc_pos, exc_w

    monkeypatch.setattr(target_head_kernels, "encode_chunked", corrupt)
    dropped = target_head_kernels.prepare_head(SimpleNamespace(weight=w, bias=None))
    assert not dropped.coded and dropped.w is None


_NOT_CODED = (_a_shard_of_partial_tiles, _a_corrupted_coding, _a_coding_that_fails_its_round_trip)


@pytest.mark.parametrize("check", _NOT_CODED, ids=[c.__name__[1:] for c in _NOT_CODED])
def test_a_head_the_kernel_cannot_reproduce_keeps_the_bf16_gemm(check, monkeypatch) -> None:
    check(monkeypatch)


def test_guard_refuses_a_dirty_counter() -> None:
    """The split-tile counters must be re-armed (zero) before a call."""
    w, coded = _coded(4000, 1024, 1, True)
    args = list(_args(coded, torch.zeros(2, 1024, dtype=torch.bfloat16, device="cuda"), 4000, 8))
    args[4][3] = 1
    with pytest.raises(AssertionError, match="counter must be zero"):
        with validating(op):
            op(*args)
