# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the family op spec/m3_step_prologue (the decode graph's step-input prologue in one launch, the tp2
and tp4 registrations of the one kernel) on the op's ``CELLS``, the packs of the MiniMax-M3 sm_107 tp2 and tp4
targets.

Tolerance: byte copies, so the arena matches the reference (the default prologue's Triton launches and header fill on
the same window) byte for byte, and the epoch is bumped exactly once.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.spec.m3_step_prologue import (  # noqa: E501
    m3_step_prologue as op,
)

__extra_import_path__ = ["../../../..", "../..", "."]
from _m3_spec_step_inputs import (  # noqa: E402 — needs the path declared above
    MAX_DESC,
    pack_case,
    pack_step,
    prologue_arenas,
    prologue_layout,
    prologue_window,
)
from _m3_test_inputs import seed_of  # noqa: E402
from _validating import certifying  # noqa: E402, F401

if not torch.cuda.is_available():
    pytest.skip("m3_step_prologue requires a CUDA device", allow_module_level=True)

#: The registrations this file drives: the MiniMax-M3 sm_107 tp2 and tp4 targets' calls (``tp=8``: the _sm107 file).
TPS = (2, 4)


@pytest.mark.parametrize("tp", TPS, ids=[f"tp{tp}" for tp in TPS])
@pytest.mark.parametrize("with_epoch", [True, False], ids=["epoch", "no_epoch"])
@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, with_epoch, tp, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    """Byte for byte the default prologue's destinations, header clear and epoch."""
    seed = seed_of(cell.why)
    layout = prologue_layout(cell.spec, seed)
    arena, ref_arena = prologue_arenas(seed)
    window = prologue_window(layout, arena.data_ptr())
    ref_window = prologue_window(layout, ref_arena.data_ptr())
    epoch = torch.full((1,), 41, dtype=torch.int64, device="cuda") if with_epoch else None
    ref_epoch = epoch.clone() if with_epoch else None
    certifying(op)
    op(window, epoch, MAX_DESC, tp=tp)
    op.reference(ref_window, ref_epoch, MAX_DESC, tp=tp)
    torch.cuda.synchronize()
    assert torch.equal(arena, ref_arena)
    # Each window holds its own arena's addresses: past the consumed header, both are left as staged.
    for w, a in ((window, arena), (ref_window, ref_arena)):
        assert not w[:16].any(), "the header is consumed"
        assert torch.equal(w[16:], prologue_window(layout, a.data_ptr())[16:])
    if with_epoch:
        assert int(epoch.item()) == int(ref_epoch.item()) == 42


def test_pack_with_the_one_launch_prologue_matches_the_default() -> None:
    """The same pack steps through the default prologue and the one-launch one: the same outputs and epochs, including
    an overlapping host copy and a discarded step, which no cell drives."""
    packs = [pack_case(None), pack_case(op)]
    assert packs[0][0].prologue_op is None and packs[1][0].prologue_op is op
    for step in range(6):
        va = [step * 100 + i for i in range(16)]
        vb = [step * 1000 - i for i in range(16)]
        outs = []
        for pack, graph, dsts, out in packs:
            # A replay with a new pack, one with an eagerly issued pack, and one with nothing to scatter.
            pack_step(pack, graph, dsts, (va, vb), overlap=step == 2, flush=step != 3)
            torch.cuda.synchronize()
            outs.append((out.tolist(), int(pack.epoch.item())))
        assert outs[0] == outs[1], step
        assert outs[1][1] == step + 2, step  # one bump at warm-up, then one per replay
