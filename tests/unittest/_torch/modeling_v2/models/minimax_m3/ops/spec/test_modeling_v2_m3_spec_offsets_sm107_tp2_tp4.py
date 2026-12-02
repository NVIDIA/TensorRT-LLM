# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the family op spec/m3_spec_offsets (``RuntimeHooks.spec_offsets_op``, the tp2 and tp4 registrations
of the one kernel): the overlap scheduler's two speculative step corrections in one plain launch, on the op's
``CELLS`` and the shapes the MiniMax-M3 sm_107 tp2 and tp4 targets' tests also drove.

Tolerance: integer adds, so the result is bit for bit the two in-place ATen adds (int32 overflow wraps on both sides).
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.spec.m3_spec_offsets import (  # noqa: E501
    m3_spec_offsets as op,
)

__extra_import_path__ = ["."]
from _m3_spec_step_inputs import offsets_inputs  # noqa: E402

if not torch.cuda.is_available():
    pytest.skip("m3_spec_offsets requires a CUDA device", allow_module_level=True)

#: The op's cells, then the other shapes the target's test drove: one token, a 300-token step, no sequences, and the
#: runner's views (1-D slices at an offset into longer buffers).
SPECS = [c.spec for c in op.CELLS] + [
    dict(tokens=1, seqs=1),
    dict(tokens=300, seqs=75),
    dict(tokens=4, seqs=0),
    dict(tokens=32, seqs=8, views=True),
]
#: Context tokens / requests ahead of the generation ones in the runner's buffers.
CTX_TOKENS, CTX_REQS = 8, 2
#: The registrations this file drives: the MiniMax-M3 sm_107 tp2 and tp4 targets' calls (``tp=8``: the _tp8 file).
TPS = (2, 4)


def _runner_buffers(pos, kv):
    """position_ids [1, ctx + tokens] and kv_lens_cuda with context requests before and free rows after."""
    ctx = torch.arange(CTX_TOKENS, dtype=torch.int32, device="cuda")
    reqs = torch.arange(CTX_REQS, dtype=torch.int32, device="cuda")
    return torch.cat([ctx, pos]).view(1, -1), torch.cat([reqs, kv, reqs + 100])


def _op_views(pos_buf, kv_buf, views):
    """What the op is given: the runner passes position_ids[0, ctx:] and kv_lens_cuda[ctx_reqs:seqs]."""
    if not views:
        return pos_buf, kv_buf
    return pos_buf[0, CTX_TOKENS:], kv_buf[CTX_REQS:-CTX_REQS]


@pytest.mark.parametrize("tp", TPS, ids=[f"tp{tp}" for tp in TPS])
@pytest.mark.parametrize("spec", SPECS, ids=lambda s: "-".join(f"{k}{v}" for k, v in s.items()))
def test_certified_cells(spec, tp) -> None:
    """Bit for bit the in-place ATen adds on three draws; with the runner's views, the rest of the buffers
    untouched."""
    views = spec.get("views", False)
    for trial in range(3):
        pos, pos_off, kv, kv_off = offsets_inputs(
            spec["tokens"], spec["seqs"], 97 * trial + spec["tokens"], spec.get("wrap", False)
        )
        pos_buf, kv_buf = _runner_buffers(pos, kv) if views else (pos, kv)
        ref_pos_buf, ref_kv_buf = pos_buf.clone(), kv_buf.clone()
        ref_p, ref_k = _op_views(ref_pos_buf, ref_kv_buf, views)
        op.reference(ref_p, pos_off, ref_k, kv_off, tp=tp)
        p, k = _op_views(pos_buf, kv_buf, views)
        assert op(p, pos_off, k, kv_off, tp=tp) is True
        torch.cuda.synchronize()
        assert torch.equal(pos_buf, ref_pos_buf) and torch.equal(kv_buf, ref_kv_buf), (
            f"trial {trial}"
        )


@pytest.mark.parametrize("bad", ["int64", "strided", "length", "2d"])
def test_declines_other_layouts_without_writing(bad) -> None:
    """The kernel reads dense int32 rows of equal length per pair: any other layout is declined (the caller runs the
    ATen adds) with nothing written."""
    pos, pos_off, kv, kv_off = offsets_inputs(8, 2, 3)
    if bad == "int64":
        kv = kv.long()
    elif bad == "strided":
        pos = torch.zeros(16, dtype=torch.int32, device="cuda")[::2]
    elif bad == "length":
        pos_off = pos_off[:7]
    else:
        pos = pos.view(2, 4)
    before = (pos.clone(), kv.clone())
    assert op(pos, pos_off, kv, kv_off) is False
    torch.cuda.synchronize()
    assert torch.equal(pos, before[0]) and torch.equal(kv, before[1])
