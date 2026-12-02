# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for this target's top-16 selection entry (m3_select_top16): the built-in selector up to 128 KV blocks,
the 384-thread long-row selector beyond (released at the trigger phase its row count picks), both against the exact
integer ranking."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops.attention.m3_select_top16 import (  # noqa: E501
    m3_select_top16 as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import validating  # noqa: E402 — needs the path declared above

if not torch.cuda.is_available():
    pytest.skip("requires a CUDA device", allow_module_level=True)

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
    args = (scores, nvb, spec["init_blocks"], spec["local_blocks"], True)
    with validating(op):
        out = op(*args)
    assert out.shape == (tq, spec["num_kv_heads"], 16) and out.dtype == torch.int32
    # Tolerance: exact; the op computes no scores: it ranks the given fp32 scores (comparisons only, ties to the
    # smaller block) into integer block ids, as the reference does on the same values, so a near-tie needs no band.
    torch.testing.assert_close(out, op.reference(*args), rtol=0, atol=0)
