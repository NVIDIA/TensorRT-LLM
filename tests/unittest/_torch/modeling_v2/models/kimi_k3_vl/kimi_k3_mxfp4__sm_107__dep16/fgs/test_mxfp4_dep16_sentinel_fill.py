# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests of the FGS sentinel fills: every cell of ``sentinel_fill``, ``sentinel_fill_spans`` and
``sentinel_fill_bounded`` against the op's byte reference, with guard bytes around each target (the fills only store,
so the comparison is exact)."""

import pytest
import torch

pytest.importorskip("cutlass")

from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.ops.fgs.sentinel_fill import (  # noqa: E501, E402
    BF16_WORD,
    sentinel_fill,
    sentinel_fill_bounded,
    sentinel_fill_spans,
)

__extra_import_path__ = ["../../../.."]
from _validating import validating  # noqa: E402

GUARD = 4096
JUNK = 0x5A


def _driven_here() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return f"sm_{major}{minor}" in {arch.value for arch in sentinel_fill.ARCHS}


pytestmark = pytest.mark.skipif(not _driven_here(), reason="sentinel_fill.ARCHS")


def _guarded(shape, dtype) -> tuple:
    """A target of ``shape`` / ``dtype`` inside a junk byte buffer with ``GUARD`` bytes on each side."""
    nbytes = torch.Size(shape).numel() * torch.empty((), dtype=dtype).element_size()
    buf = torch.full((2 * GUARD + nbytes,), JUNK, dtype=torch.uint8, device="cuda")
    return buf, buf[GUARD : GUARD + nbytes].view(dtype).view(shape)


@pytest.mark.parametrize("cell", sentinel_fill.CELLS, ids=[c.why for c in sentinel_fill.CELLS])
@torch.no_grad()
def test_fill_cells(cell) -> None:
    spec = cell.spec
    buf, target = _guarded(spec["shape"], spec["dtype"])
    expected = buf.clone()
    sentinel_fill.reference(expected[GUARD:-GUARD].view(spec["dtype"]), spec["word"])
    with validating(sentinel_fill):
        sentinel_fill(target, spec["word"], max_ctas=spec["max_ctas"])
    torch.cuda.synchronize()
    assert torch.equal(buf, expected)


@pytest.mark.parametrize(
    "cell", sentinel_fill_spans.CELLS, ids=[c.why for c in sentinel_fill_spans.CELLS]
)
@torch.no_grad()
def test_fill_spans_cells(cell) -> None:
    spec = cell.spec
    bufs, spans, expected = [], [], []
    for shape, word in spec["spans"]:
        buf, target = _guarded(shape, spec["dtype"])
        ref = buf.clone()
        sentinel_fill_spans.reference([(ref[GUARD:-GUARD].view(spec["dtype"]), word)])
        bufs.append(buf)
        spans.append((target, word))
        expected.append(ref)
    with validating(sentinel_fill_spans):
        sentinel_fill_spans(spans)
    torch.cuda.synchronize()
    for buf, ref in zip(bufs, expected):
        assert torch.equal(buf, ref)


@pytest.mark.parametrize(
    "cell", sentinel_fill_bounded.CELLS, ids=[c.why for c in sentinel_fill_bounded.CELLS]
)
@torch.no_grad()
def test_fill_bounded_cells(cell) -> None:
    spec = cell.spec
    element = torch.empty((), dtype=spec["dtype"]).element_size()
    row_bytes = spec["width"] * element
    # Slots padded by two rows: the fill must not write the padding.
    slot_bytes = (spec["rows"] + 2) * row_bytes
    cap_bytes = spec["rows"] * row_bytes
    buf, region = _guarded((spec["slots"] * slot_bytes,), torch.uint8)
    bounds = torch.tensor(spec["bounds"], dtype=torch.int32, device="cuda")
    expected = buf.clone()
    sentinel_fill_bounded.reference(
        expected[GUARD:-GUARD], bounds, slot_bytes, cap_bytes, row_bytes, spec["word"]
    )
    with validating(sentinel_fill_bounded):
        sentinel_fill_bounded(region, bounds, slot_bytes, cap_bytes, row_bytes, spec["word"])
    torch.cuda.synchronize()
    assert torch.equal(buf, expected)


def test_fill_rejects_word_that_is_not_lane_periodic() -> None:
    target = torch.empty(8, 8, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(AssertionError, match="repeat"):
        with validating(sentinel_fill):
            sentinel_fill(target, 0x12345678)
    sentinel_fill(target, BF16_WORD)
