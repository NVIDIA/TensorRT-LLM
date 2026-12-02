# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for ops/attention/m3_select_top16_sm103, the top-16 selection of the MiniMax-M3 sm_103 tp4 and tp8 targets
(one KV head per rank at both, the same ``CELLS``): the built-in selector up to 128 KV blocks, the long-row selector
beyond, both against the exact integer ranking."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m3_select_top16_sm103 import (  # noqa: E501
    m3_select_top16 as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import validating  # noqa: E402 — needs the path declared above

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
    pytest.skip("the sm_103 targets run on SM103 only", allow_module_level=True)

# Valid-block counts across a row's cases: none (a CUDA-graph padding row), fewer than 16 (every block picked) and the
# long selector's 2-, 4- and 9-key widths.
_MIXED_VALID = (0, 5, 16, 17, 100, 128, 129, 2048, 2049, 4097, 8193, 9000, 1, 300, 6000, 3000)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell) -> None:
    """The table the selector writes is the reference's exactly (block ids are integers; no row of these cells has
    more than 1024 blocks tied at the 16th-largest score, where the two selectors may differ)."""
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
    args = (scores, nvb, spec["init_blocks"], spec["local_blocks"], False, False)
    with validating(op):
        out = op(*args)
    assert out.shape == (tq, spec["num_kv_heads"], 16) and out.dtype == torch.int32
    # Tolerance: exact. The op computes nothing on the scores (its input, compared as given), so no selection hinges on
    # a near-tie at some tolerance; the integer block ids are the reference's exact integer ranking.
    torch.testing.assert_close(out, op.reference(*args), rtol=0, atol=0)
