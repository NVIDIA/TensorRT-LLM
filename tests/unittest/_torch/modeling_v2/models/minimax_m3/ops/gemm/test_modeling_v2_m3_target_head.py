# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the gemm/m3_target_head entry of the MiniMax-M3 sm_107 tp4 target: the target lm_head shard GEMV
over the lossless 12-bit coding of its BF16 weight, against its reference (the fp32 product with the decoded weight,
rounded once to BF16).

* The cells: the kernel within the tolerance derived at ``_assert_logits``, and the same result run to run.
* The coding round-trips exactly (code values and exception lists), and a corrupted coding fails closed (unchecked,
  the kernel would compute wrong logits silently).
"""

import zlib
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.kernels import (  # noqa: E501
    m3_target_head as target_head_kernels,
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

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
    pytest.skip("the sm_107 targets run on SM107 only", allow_module_level=True)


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


def _assert_logits(out: torch.Tensor, ref: torch.Tensor, what: str) -> None:
    # Tolerance: atol=2**-11, rtol=2**-7. Every product x_i * w_i is exact in fp32 (BF16 x BF16), so kernel and
    # reference differ only in how they sum K (<= 6144) of them in fp32 before one BF16 rounding each: the reference
    # rounds every addition (fp32 GEMM), the kernel's tensor-core MMA may truncate each of its K/16 <= 384
    # accumulation steps by up to 2**-23 of the running sum (|partial sum| < 8 for these inputs, logits ~ N(0, 1.6);
    # an exception's product is added exactly at its tile's flush), so the fp32 sums differ by less than
    # 384 * 2**-23 * 8 < 2**-11; the two BF16 roundings then add at most one BF16 ulp (2**-7 of the value). A dropped
    # product moves a logit by |x_i w_i| (about 0.013 on average, an exception's by up to ~20), a wrong tile or row by
    # the logit scale.
    assert_close_to_reference(out, ref, atol=2**-11, rtol=2**-7, what=what)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    """The kernel against its reference, and a second call gives the same result."""
    spec = cell.spec
    m, n, k = spec["m"], spec["n"], spec["k"]
    exceptions = spec.get("exceptions", False)
    _, coded = _coded(n, k, 1, exceptions)
    if exceptions:
        assert coded[3].numel() > 0, "the cell must exercise the exception lists"
    g = torch.Generator(device="cuda").manual_seed(_seed(cell.why))
    x = torch.randn(m, k, device="cuda", generator=g).to(torch.bfloat16)
    args = _args(coded, x, n, _num_sms())
    certifying(op)
    ref = op.reference(*args)
    out = op(*args).clone()
    again = op(*_args(coded, x, n, _num_sms())).clone()
    torch.cuda.synchronize()
    assert not bool(args[4].any()), "the split-tile counters are not re-armed"
    _assert_logits(out, ref, "logits")
    # Tolerance: exact; the op's note makes the result deterministic (split tiles are summed in warp order), so a
    # second call on the same inputs must give the same logits (a CUDA graph replay relies on it).
    assert torch.equal(out, again), "the split-tile reduction is not deterministic"


@pytest.mark.parametrize("n,k", [(TARGET_SHARD, HIDDEN), (4004, 1024)])
def test_the_coding_round_trips_and_fails_closed(n, k, monkeypatch) -> None:
    """The coding decodes to the weight exactly; a flipped code bit, a wrong exception value or a wrong base each
    fail the round trip, and prepare_head then drops the coded shard (the in-tree GEMM stays the path): a coding that
    does not round-trip would make the kernel compute wrong logits silently."""
    w, coded = _coded(n, k, 1, True)
    assert coded[3].numel() > 0
    assert round_trip_ok(*coded, w)
    # Tolerance: exact; the coding does no floating point arithmetic (it packs the BF16 weight's bits into 12-bit
    # codes under an exponent base plus exception lists, and decode unpacks them).
    assert torch.equal(decode(*coded, n, k).view(torch.int16), w.view(torch.int16))
    packed, base, exc_off, exc_pos, exc_w = coded
    bad = packed.clone()
    bad[100] ^= 1
    assert not round_trip_ok(bad, base, exc_off, exc_pos, exc_w, w)
    bad_w = exc_w.clone()
    bad_w[0, 0] += 1e-3
    assert not round_trip_ok(packed, base, exc_off, exc_pos, bad_w, w)
    assert not round_trip_ok(packed, base + 1, exc_off, exc_pos, exc_w, w)
    if n == TARGET_SHARD:
        return
    # prepare_head keeps the coded shard when it round-trips and runs it as the entry; a coding that does not
    # round-trip is dropped (the in-tree GEMM stays the path).
    w = _weight(4000, 1024, 3, exceptions=True)
    head = target_head_kernels.prepare_head(SimpleNamespace(weight=w, bias=None))
    assert head.coded and head.weight is w
    x = torch.randn(4, 1024, device="cuda").to(torch.bfloat16)
    out = target_head_kernels.logits(head, x)
    with true_fp32_matmul():
        ref = (x.float() @ w.float().t()).to(torch.bfloat16)
    _assert_logits(out, ref, "logits through prepare_head")

    def corrupt(weight, *args, **kwargs):
        p, b, eo, ep, ew = encode_chunked(weight)
        p = p.clone()
        p[7] ^= 0x40
        return p, b, eo, ep, ew

    monkeypatch.setattr(target_head_kernels, "encode_chunked", corrupt)
    dropped = target_head_kernels.prepare_head(SimpleNamespace(weight=w, bias=None))
    assert not dropped.coded and dropped.w is None


@pytest.mark.parametrize("case", ["partial 16-row tile", "dirty split-tile counter"])
def test_guard_refuses_what_the_kernel_computes_wrong(case) -> None:
    """The kernel streams whole 16-row tiles: a shard whose rows are not a multiple of 16 is not taken (the fused
    verify keeps the in-tree GEMM). The split-tile counters must start at zero or the reduction finishes early."""
    if case == "partial 16-row tile":
        w = torch.zeros(4004, 1024, dtype=torch.bfloat16, device="cuda")
        assert not target_head_kernels.head_supported(SimpleNamespace(weight=w, bias=None))
        assert target_head_kernels.head_supported(SimpleNamespace(weight=w[:4000], bias=None))
        return
    w, coded = _coded(4000, 1024, 1, True)
    args = list(_args(coded, torch.zeros(2, 1024, dtype=torch.bfloat16, device="cuda"), 4000, 8))
    args[4][3] = 1
    with pytest.raises(AssertionError, match="counter must be zero"):
        with validating(op):
            op(*args)
