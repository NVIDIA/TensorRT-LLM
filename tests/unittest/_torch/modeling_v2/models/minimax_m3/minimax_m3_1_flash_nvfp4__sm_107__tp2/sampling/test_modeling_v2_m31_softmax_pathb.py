# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the sampling/m31_softmax_pathb entry (SOFTMAX_PATHB, rows 129..448 of the 200064-wide vocabulary).

Every cell, run through the sampler override, is within fp32 rounding of FlashInfer's softmax (the entry's reference).
Inputs outside the kernel's layout are declined, and the native op refuses aliased outputs.
"""

from unittest import mock

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._native import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2.ops.sampling import (  # noqa: E501
        m31_softmax_mc as dispatch,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2.ops.sampling import (  # noqa: E501
        m31_softmax_pathb as entry,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402


def _gpu() -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    assert entry.softmax_pathb_op() is not None, "Path-B native library must be installed"


@pytest.mark.parametrize(
    "cell", entry.m31_softmax_pathb.CELLS, ids=lambda cell: str(cell.spec["rows"])
)
def test_every_integer_row(cell) -> None:
    """Each catalog cell runs through the actual sampler override and stock oracle."""
    _gpu()
    rows = cell.spec["rows"]
    g = torch.Generator(device="cuda").manual_seed(1700 + rows)
    logits = torch.randn(rows, cell.spec["d"], device="cuda", generator=g)
    temperature = torch.linspace(0.1, 2.0, rows, device="cuda")
    with mock.patch.object(dispatch, "m31_softmax_mc", side_effect=AssertionError("Path A called")):
        actual = dispatch.softmax_mc(logits, temperature)
    assert actual is not None
    assert torch.isfinite(actual).all()
    # Tolerance: rtol=2^-11, atol=2^-126 (fp32): each probability is exp(x / T - max) / sum. The scaled logits (|x / T|
    # < 64) may round differently (one fp32 ulp, 2^-18 absolute, so 2^-18 relative in the exp), the exponentials are
    # approximate (2^-21 relative), and the 200064-term sum runs in another order: a serial fp32 sum of up to 4096
    # terms per thread before the tree errs by at most 4096 * 2^-24 = 2^-12 relative (all terms positive); the sum of
    # these is below 2^-11. atol covers probabilities one side flushes to zero below the smallest normal.
    want = entry.m31_softmax_pathb.reference(logits, temperature)
    assert_close_to_reference(actual, want, atol=2.0**-126, rtol=2.0**-11, what="probs")


def test_invalid_inputs_and_native_alias_guards() -> None:
    """Declined (None, the caller keeps the stock softmax): fewer or more rows than the kernel takes, fp16, a strided
    or narrower vocabulary, a misaligned base, a temperature of the wrong kind, length, device or dtype. The native op
    refuses an output that overlaps the logits or the temperatures."""
    _gpu()
    x = torch.zeros(129, entry.VOCAB, device="cuda")
    op = entry.m31_softmax_pathb
    assert op(x[:128], None) is None
    assert op(torch.empty(449, entry.VOCAB, device="cuda"), None) is None
    assert op(x.half(), None) is None
    assert op(x[:, :-4], None) is None
    assert op(x[:, :-4].contiguous(), None) is None
    flat = torch.empty(x.numel() + 1, device="cuda")
    assert op(flat[1:].view_as(x), None) is None
    for temp in (
        True,
        "1.0",
        torch.ones(128, device="cuda"),
        torch.ones(129),
        torch.ones(129, device="cuda", dtype=torch.float64),
    ):
        assert op(x, temp) is None
    native = entry.softmax_pathb_op()
    with pytest.raises(RuntimeError, match="not overlap"):
        native(x, None, 1.0, x)
    out = torch.empty_like(x)
    with pytest.raises(RuntimeError, match="nonoverlapping"):
        native(x, out.view(-1)[:129], 0.0, out)
