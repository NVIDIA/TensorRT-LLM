# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for this target's top-16 selection entry (m31_select_top16): the built-in selector up to 128 KV blocks,
FSEL up to 32 query rows beyond, the 384-thread long-row selector on wider steps, every cell against the exact integer
ranking."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._native import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2.ops.attention.m31_select_top16 import (  # noqa: E501
        m31_select_top16 as op,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2.ops.attention.m31_select_top16 import (  # noqa: E501
        select_path,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

__extra_import_path__ = ["../../../.."]
from _validating import validating  # noqa: E402 — needs the path declared above

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)

# Valid-block counts across a row's cases: none (a CUDA-graph padding row), fewer than 16 (every block picked) and the
# long selector's key widths.
_MIXED_VALID = (0, 5, 16, 17, 100, 128, 129, 1294, 1000, 1, 300, 600, 64, 1293, 2, 900, 4000, 8193)
_WORDS = {"builtin": "built-in", "fsel": "FSEL", "long_dsl": "384-thread"}


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell) -> None:
    """The table the selector writes is the reference's exactly (block ids are integers)."""
    spec = cell.spec
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    nb, tq, heads = spec["num_blocks"], spec["total_q"], spec["num_kv_heads"]
    path = select_path(heads, nb, tq, spec["init_blocks"], spec["local_blocks"], spec["fsel"])
    assert _WORDS[path] in cell.why
    scores = torch.randn(heads, nb, tq, generator=g, device="cuda")
    if spec["valid"] == "mixed":
        # At most the row's blocks, as the decode metadata stages them (the score view spans the longest request).
        valid = [min(_MIXED_VALID[i % len(_MIXED_VALID)], nb) for i in range(tq)]
    else:
        valid = (nb - torch.randint(0, 12, (tq,), generator=g, device="cuda")).tolist()
        valid[0] = nb
    nvb = torch.tensor(valid, dtype=torch.int32, device="cuda")
    args = (scores, nvb, spec["init_blocks"], spec["local_blocks"], False, spec["fsel"])
    with validating(op):
        out = op(*args)
    assert out.shape == (tq, heads, 16) and out.dtype == torch.int32
    # Tolerance: exact; the selector does no floating point arithmetic: it compares its fp32 input scores and writes
    # integer block ids. A tie at the 16th place would need two equal randn fp32 values among a row's largest ones,
    # whose spacing is far above fp32's.
    torch.testing.assert_close(out, op.reference(*args), rtol=0, atol=0)
