# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU pin-table and SM103 GPU tests for the Kimi K3.1 pinned-tactic W4A8 routed-expert entry."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.moe.w4a8_moe_runner import (  # noqa: E501
    HIDDEN,
    k31_w4a8_moe_runner,
    pinned_tactic,
)

__extra_import_path__ = ["../../../..", ".", "../.."]
from _k31_utils import on_sm, sample_cells  # noqa: E402 — needs the path declared above
from _validating import validating  # noqa: E402 — needs the path declared above
from _w4a8_moe_inputs import (  # noqa: E402 — needs the path declared above
    runner_args,
    w4a8_operands,
)

op = k31_w4a8_moe_runner
_SM103_ONLY = on_sm(
    103,
    reason="the TRTLLM-Gen MXFP4 x MXFP8 runner is certified on SM 10.3, where the MXFP4 targets call it",
)

CELLS = sample_cells(op.CELLS, size_key="rows")[:2]
_TP_PREFILL_PIN_CELLS = tuple(c for c in op.CELLS if c.spec.get("local") == 896)
_ALL_CELLS = tuple({c.why: c for c in CELLS + _TP_PREFILL_PIN_CELLS}.values())


def _fill_padded_inter(a: dict, valid_inter: int) -> None:
    """Zero the padded intermediate slice ``[valid_inter, inter)`` of all four weight/scale tensors."""
    inter = a["gemm1_weights"].shape[1] // 2
    if valid_inter >= inter:
        return
    a["gemm1_weights"][:, 2 * valid_inter :, :].fill_(0)
    a["gemm1_weights_scale"][:, 2 * valid_inter :, :].fill_(0)
    a["gemm2_weights"][:, :, valid_inter // 2 :].fill_(0)
    local = a["gemm2_weights_scale"].shape[0]
    cols = inter // 32
    valid_cols = valid_inter // 32
    w2_sf = a["gemm2_weights_scale"].view(local, HIDDEN // 128, cols // 4, 32, 4, 4)
    for c in range(valid_cols, cols):
        w2_sf[:, :, c // 4, :, :, c % 4].fill_(0)


def _build(spec, seed):
    """The runner's arguments for one rank of ``spec`` (``w4a8_operands``), at the pin table's
    tactic for its rows with ``tactic="table"``."""
    rows, local, inter = spec["rows"], spec["local"], spec["inter"]
    valid_inter = spec.get("valid_inter")
    tactic = spec["tactic"]
    if tactic == "table":
        tactic = pinned_tactic(local, valid_inter or inter, rows)
        assert tactic is not None, f"no pin for {spec}"
    operands = w4a8_operands(rows, local, inter, seed)
    if valid_inter is not None and valid_inter < inter:
        _fill_padded_inter(operands, valid_inter)
    args = list(runner_args(operands, tactic))
    if valid_inter is not None:
        args[11] = valid_inter
    return tuple(args)


@pytest.mark.cpu_only
def test_tp_ep1_prefill_pin_table_coverage() -> None:
    """TP16xEP1 (896 x 192, padded 256) and TP8xEP1 (896 x 384) pin tables cover all prefill buckets."""
    assert pinned_tactic(896, 192, 127) is None
    assert pinned_tactic(896, 192, 128) == (16, 48)
    assert pinned_tactic(896, 192, 256) == (16, 48)
    assert pinned_tactic(896, 192, 512) == (16, 48)
    assert pinned_tactic(896, 192, 1024) == (32, 34)
    assert pinned_tactic(896, 192, 2048) == (64, 12)
    assert pinned_tactic(896, 192, 3072) == (64, 12)
    assert pinned_tactic(896, 192, 4096) == (128, 16)
    assert pinned_tactic(896, 192, 16384) == (128, 16)

    assert pinned_tactic(896, 384, 127) is None
    assert pinned_tactic(896, 384, 128) == (8, 136)
    assert pinned_tactic(896, 384, 256) == (16, 48)
    assert pinned_tactic(896, 384, 512) == (32, 50)
    assert pinned_tactic(896, 384, 2048) == (64, 11)
    assert pinned_tactic(896, 384, 4096) == (128, 16)

    # DEP16 pin table entries remain unchanged.
    assert pinned_tactic(56, 3072, 255) == (32, 18)
    assert pinned_tactic(56, 3072, 256) == (64, 11)
    assert pinned_tactic(56, 3072, 511) == (64, 11)
    assert pinned_tactic(56, 3072, 512) == (128, 18)


@_SM103_ONLY
@pytest.mark.parametrize(
    "cell",
    _ALL_CELLS,
    ids=[c.why[:44] for c in _ALL_CELLS],
)
def test_certified_cells(cell) -> None:
    args = _build(cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31)
    with validating(op):
        out = op(*args)
    ref = op.reference(*args)
    assert out.shape == (cell.spec["rows"], HIDDEN) and out.dtype is torch.bfloat16
    assert torch.isfinite(ref.float()).all()
    torch.testing.assert_close(out.float(), ref.float(), atol=5e-2, rtol=2e-2)
