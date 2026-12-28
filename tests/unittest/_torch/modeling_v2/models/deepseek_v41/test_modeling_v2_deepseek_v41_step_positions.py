# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The step's token positions of the dep / tep8 cores: a generation step reads the CSA2 metadata's live query positions
(`csa2_positions`, as stock's CSA2 layers), not the engine's `position_ids`, which differ for the warm-up's max-length
dummy request (position 0 at a cache length of max_seq_len - 1); steps with context rows keep `position_ids`. A context
step's per-request spans (`PrefillTarget.forward`) come from the host's cached lengths; with generation rows, from the
live positions."""

import importlib
from types import SimpleNamespace as NS

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="imports the target (CUDA build)"
)
TARGETS = ["dep", "tep8_moe_tp4_ep2"]


def _mod(target):
    return importlib.import_module(
        f"tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_103__{target}.modeling"
    )


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("rows", [1, 3])
def test_generation_step_reads_the_live_positions(target, rows):
    mod = _mod(target)
    live = torch.tensor(
        [996593] + [5 + r for r in range(1, rows)] + [0, 0], dtype=torch.int32
    )  # padded buffer
    ids = torch.zeros(1, rows, dtype=torch.long)  # the engine's position_ids of the dummy: 0
    got = mod._step_positions(NS(csa2_positions=live, num_contexts=0), ids, rows)
    assert got.dtype == torch.int32 and torch.equal(got, live[:rows])


@pytest.mark.parametrize("target", TARGETS)
def test_context_step_reads_position_ids(target):
    mod = _mod(target)
    ids = torch.arange(7).view(1, -1)
    live = torch.full(
        (7,), 9, dtype=torch.int32
    )  # possibly not prepared yet (stock defers it to its first layer)
    got = mod._step_positions(NS(csa2_positions=live, num_contexts=1), ids, 7)
    assert torch.equal(got, ids.view(-1).int())
    assert torch.equal(mod._step_positions(NS(num_contexts=0), ids, 7), ids.view(-1).int())


def _prefill_segs(mod, positions, bounds, md):
    """`PrefillTarget.forward`'s segments `(t0, t1, row, span)` around a stub core."""
    core = NS(
        _step_ctx=lambda step, md, segs, paged: segs,
        _run_layers=lambda step, ctx, md, ids, **kw: ctx,
        _recovery=None,  # no Encoder recovery in this step
    )
    return mod.PrefillTarget().forward(
        core, NS(capturing=False, bounds=bounds, positions=positions), md, None
    )


@pytest.mark.parametrize("target", TARGETS)
def test_context_step_spans(target):
    """Context requests only: each request's end from the host's cached lengths (positions are cached + offset), no
    device read before the layers (these positions cannot be read back at all). With generation rows the positions are
    the live ones the engine corrects on the device; a generation request's cached length may lag them."""
    mod = _mod(target)
    md = NS(num_contexts=2, kv_cache_params=NS(num_cached_tokens_per_seq=[5, 100]))
    positions = torch.empty(10, dtype=torch.int32, device="meta")
    assert _prefill_segs(mod, positions, [(0, 3), (3, 10)], md) == [(0, 3, 0, 8), (3, 10, 1, 107)]
    md = NS(num_contexts=1, kv_cache_params=NS(num_cached_tokens_per_seq=[5, 37]))
    positions = torch.tensor([5, 6, 7, 40, 41], dtype=torch.int32)
    assert _prefill_segs(mod, positions, [(0, 3), (3, 5)], md) == [(0, 3, 0, 8), (3, 5, 1, 42)]
