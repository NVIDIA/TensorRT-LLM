# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PAD_MASK on the MiniMax-M3.1 DEP target: a generation step's padding-request rows reach the MoE backend's
``set_pad_mask`` as a uint8 row mask, only for a launch of exactly those rows and only on layers whose backend takes
the mask. CPU only. The LC2 decode's zero KV lengths for the padding requests (real rows bitwise, padding rows zero,
the caller's lengths unchanged) are test_modeling_v2_m31_dep_lc2_pad_skip_gpu.py's."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
        pad_mask,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

pytestmark = pytest.mark.cpu_only

ROWS = 8
DUMMY = 9


class _Backend:
    def __init__(self, decline=None):
        self.masks = []
        self._decline = decline

    def set_pad_mask(self, mask):
        self.masks.append(mask)

    def pad_mask_decline_reason(self):
        return self._decline


class _Experts(torch.nn.Module):
    def __init__(self, backend):
        super().__init__()
        self.backend = backend

    def forward(self, hidden_states, router_logits, **kwargs):
        return hidden_states


def _layer(backend):
    return SimpleNamespace(block_sparse_moe=SimpleNamespace(experts=_Experts(backend)))


def _metadata(slots, dummy=DUMMY, num_contexts=0):
    spec = SimpleNamespace(
        batch_slot_ids=torch.tensor(slots), dummy_slot_row=dummy, is_ragged_verify=False
    )
    return SimpleNamespace(num_contexts=num_contexts, num_seqs=len(slots)), spec


@pytest.mark.parametrize(
    "case", ["generation", "context", "uneven", "unpublished", "no_spec", "no_attn"]
)
def test_the_mask_marks_the_padding_requests_rows_of_a_generation_step_only(case):
    """A uniform generation step marks exactly the padding requests' rows; a step with a context request, rows that do
    not split evenly, an unpublished dummy slot (0 is a live request's row) or no metadata gets no mask."""
    attn, spec = _metadata(
        [3, DUMMY, DUMMY, 1],
        dummy=0 if case == "unpublished" else DUMMY,
        num_contexts=1 if case == "context" else 0,
    )
    state = pad_mask.PadMask()
    state.begin(
        None if case == "no_attn" else attn,
        None if case == "no_spec" else spec,
        4 * ROWS + (1 if case == "uneven" else 0),
    )
    if case != "generation":
        assert state.mask is None
        return
    expected = torch.tensor([0, 1, 1, 0], dtype=torch.uint8).repeat_interleave(ROWS)
    assert state.mask.dtype == torch.uint8
    assert torch.equal(state.mask, expected)
    state.end()
    assert state.mask is None


def test_a_launch_of_the_mask_rows_takes_it_and_others_take_none():
    backend = _Backend()
    layer = _layer(backend)
    state = pad_mask.PadMask()
    assert pad_mask.install([layer], state) == (1, None)
    attn, spec = _metadata([DUMMY, 2])
    state.begin(attn, spec, 2 * ROWS)
    mask = state.mask
    experts = layer.block_sparse_moe.experts
    experts(torch.zeros(2 * ROWS, 4), None)
    experts(torch.zeros(2 * ROWS + 1, 4), None)
    state.end()
    experts(torch.zeros(2 * ROWS, 4), None)
    assert backend.masks[0] is mask
    assert backend.masks[1:] == [None, None]
