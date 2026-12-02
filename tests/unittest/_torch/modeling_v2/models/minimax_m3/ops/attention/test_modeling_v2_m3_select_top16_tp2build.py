# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the family's TP2-build top-16 selection entry (ops/attention/m3_select_top16_tp2build, the M3 sm_107
TP2 and TP8 ModelCores): the built-in selector up to 128 KV blocks, the 384-thread long-row selector beyond (at each
cell's ``n_valid_prewait``), both against the exact integer ranking."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m3_select_top16_tp2build import (  # noqa: E501
    m3_select_top16_tp2build as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import validating  # noqa: E402 — needs the path declared above

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
    pytest.skip("this entry runs on SM107 only", allow_module_level=True)

# Valid-block counts across a row's cases: none (a CUDA-graph padding row), fewer than 16 (every block picked) and the
# long selector's key widths.
_MIXED_VALID = (0, 5, 16, 17, 100, 128, 129, 1294, 1000, 1, 300, 600, 64, 1293, 2, 900)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell) -> None:
    """The table the selector writes is the reference's exactly (block ids are integers)."""
    spec = cell.spec
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    nb, tq = spec["num_blocks"], spec["total_q"]
    scores = torch.randn(spec["num_kv_heads"], nb, tq, generator=g, device="cuda")
    if spec["valid"] == "mixed":
        # At most the row's blocks, as the decode metadata stages them (the score view spans the longest request).
        valid = [min(_MIXED_VALID[i % len(_MIXED_VALID)], nb) for i in range(tq)]
    else:
        valid = (nb - torch.randint(0, 12, (tq,), generator=g, device="cuda")).tolist()
        valid[0] = nb
    nvb = torch.tensor(valid, dtype=torch.int32, device="cuda")
    args = (
        scores,
        nvb,
        spec["init_blocks"],
        spec["local_blocks"],
        False,
        1,
        spec["n_valid_prewait"],
    )
    with validating(op):
        out = op(*args)
    assert out.shape == (tq, spec["num_kv_heads"], 16) and out.dtype == torch.int32
    # Tolerance: exact; the op does no floating point arithmetic (it ranks the given fp32 scores by comparison, ties to
    # the smaller block as the reference does, and writes integer block ids), so no near-tie depends on a rounding.
    torch.testing.assert_close(out, op.reference(*args), rtol=0, atol=0)
