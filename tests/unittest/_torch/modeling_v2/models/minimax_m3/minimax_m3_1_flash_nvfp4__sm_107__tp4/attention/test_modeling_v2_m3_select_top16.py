# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for this target's top-16 selection entry (m3_select_top16): FSEL up to 8 query rows, the 384-thread DSL
select above, the built-in selector up to 128 blocks, every table against the exact integer ranking."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._native import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp4.ops.attention.m3_decode_index_score import (  # noqa: E501
        max_score_token_major,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp4.ops.attention.m3_select_top16 import (  # noqa: E501
        m3_select_top16 as op,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops import m3_fsel_topk as fsel
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

__extra_import_path__ = ["../../../.."]
from _validating import validating  # noqa: E402 — needs the path declared above

if not torch.cuda.is_available():
    pytest.skip("requires a CUDA device", allow_module_level=True)

# Valid-block counts across a step's rows: none (a CUDA-graph padding row), fewer than 16 (every block picked), the
# built-in / long-row edge and long rows (each clamped to the cell's blocks, as the metadata stages them).
_MIXED_VALID = (0, 5, 16, 17, 100, 128, 129, 1294, 1000, 1, 300, 600, 64, 1293, 2, 900)


def _scores(spec, g):
    """The scorer's [kv_heads, blocks, rows] buffer: block-major, or backed token-major as the target's store is."""
    heads, nb, tq = spec["num_kv_heads"], spec["num_blocks"], spec["total_q"]
    store = torch.empty(heads * nb * tq, device="cuda", dtype=torch.float32)
    view = store.view(heads, nb, tq)
    if spec["layout"] == "token":
        view = max_score_token_major(view)
    view.copy_(torch.randn(heads, nb, tq, generator=g, device="cuda"))
    return view


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell) -> None:
    """The table the selected kernel writes is the reference's exactly (block ids are integers)."""
    spec = cell.spec
    if spec["fsel"] and fsel.fsel_op() is None:
        pytest.skip("this build has no minimax_m3_sm107tp4_fsel_topk")
    if spec["fsel"]:
        fsel.prepare(torch.device("cuda"))  # the target prepares the identity table before warmup
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    nb, tq = spec["num_blocks"], spec["total_q"]
    scores = _scores(spec, g)
    if spec["valid"] == "mixed":
        valid = [min(_MIXED_VALID[i % len(_MIXED_VALID)], nb) for i in range(tq)]
    else:
        valid = (nb - torch.randint(0, 12, (tq,), generator=g, device="cuda")).tolist()
        valid[0] = nb
    nvb = torch.tensor(valid, dtype=torch.int32, device="cuda")
    args = (scores, nvb, spec["init_blocks"], spec["local_blocks"], False, spec["fsel"])
    with validating(op):
        out = op(*args)
    # The sparse decode reads the table [kv_heads, rows, 16] contiguous (every select writes it head-major).
    assert out.shape == (spec["num_kv_heads"], tq, 16) and out.dtype == torch.int32
    assert out.is_contiguous()
    # Tolerance: exact; the table holds block ids (integers) chosen by comparing the very fp32 scores the reference
    # compares, so no rounding separates the two. Only an exact tie at the 16th / 17th place could: for randn scores
    # the gap there is ~3e-2 against an fp32 ulp of ~2.4e-7, so a tie has probability below 1e-5 per row.
    torch.testing.assert_close(out, op.reference(*args), rtol=0, atol=0)
