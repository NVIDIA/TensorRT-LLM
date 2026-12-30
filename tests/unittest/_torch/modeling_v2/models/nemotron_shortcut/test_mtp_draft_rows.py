# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draft step 0 on the verify rows that MTP rejection sampling pads with -1."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import archs
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import rms_norm
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.kernels.dense.mtp_eh_norm import (
    supports_mtp_embed_eh_norm,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mtp import (
    DraftLayer,
    DraftModel,
    _embed_eh_norm_q,
)

_VOCAB = 13
_WIDTH = 16
_DRAFT_LEN = 3
_DTYPE = torch.bfloat16


def _core() -> SimpleNamespace:
    """A prediction-layer core whose steps are row-local and carry the embedding to the output."""
    gen = torch.Generator().manual_seed(11)
    weights = {
        name: torch.randn(_WIDTH, generator=gen).to(_DTYPE)
        for name in ("enorm", "hnorm", "norm_in", "pre_moe_norm", "final_norm")
    }
    weights["eh"] = (torch.randn(_WIDTH, 2 * _WIDTH, generator=gen) / _WIDTH).to(_DTYPE)
    core = SimpleNamespace(
        mtp=weights,
        num_layers=1,
        eps=1e-6,
        # The unfused, row-local norms of the batch-invariant layer.
        batch_invariant=True,
        # One matrix-vector product per row: no output row depends on another input row.
        mm=lambda x, w, **_: torch.stack([w @ row for row in x]),
        _norm=lambda x, w: rms_norm(x, w, 1e-6),
        _norm_rounded_q=lambda x, w, plan=None: (rms_norm(x.to(w.dtype), w, 1e-6), None),
        attention=lambda _layer, _weights, normed, *_args, **_kwargs: normed * 0.5,
        # The routed plus shared expert output; the shared one is zero.
        moe=lambda _weights, moe_input, *_args, **_kwargs: moe_input * 0.25,
        tp_reduce=lambda x: x,
    )
    return core


def _step0_rows(accepted: list[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the token table, step-0 token IDs and hidden states for one verify batch.

    Each request has D + 1 verify rows. Like the rejection sampler's output, the rows from the
    request's accepted count on hold -1.
    """
    gen = torch.Generator().manual_seed(7)
    table = torch.randn(_VOCAB, _WIDTH, generator=gen).to(_DTYPE)
    ids = torch.randint(
        0, _VOCAB, (len(accepted), _DRAFT_LEN + 1), generator=gen, dtype=torch.int32
    )
    ids[torch.arange(_DRAFT_LEN + 1) >= torch.tensor(accepted).unsqueeze(1)] = -1
    hidden = torch.randn(ids.numel(), _WIDTH, generator=gen).to(_DTYPE)
    return table, ids.flatten(), hidden


def _forward(
    layer: DraftLayer, table: torch.Tensor, ids: torch.Tensor, hidden: torch.Tensor
) -> torch.Tensor:
    return layer.forward(table, ids, hidden, None, 0, None, None, None, False)


# Accepted counts per request: n = 1 leaves D padded rows, n = D + 1 leaves none.
_WITH_PADDING = pytest.mark.parametrize(
    "accepted", [[1], [1, _DRAFT_LEN + 1, 2]], ids=["all_rejected", "mixed"]
)


@pytest.mark.cpu_only
@_WITH_PADDING
def test_padded_rows_fault_without_sanitizing(accepted: list[int]) -> None:
    table, ids, hidden = _step0_rows(accepted)
    # The table has no row for the -1 padding.
    with pytest.raises(IndexError):
        _forward(DraftLayer(_core(), None), table, ids, hidden)


@pytest.mark.cpu_only
@_WITH_PADDING
def test_sanitized_padded_rows_embed_as_zeros(accepted: list[int]) -> None:
    table, ids, hidden = _step0_rows(accepted)
    padded = ids < 0
    assert padded.any() and not padded.all()
    core = _core()
    out = _forward(DraftLayer(core, None, sanitize_rejected_rows=True), table, ids, hidden)

    # A padded row computes as if its embedding were zero: point it at an appended zero row.
    with_zero_row = torch.cat((table, table.new_zeros(1, _WIDTH)))
    zeroed = _forward(
        DraftLayer(core, None), with_zero_row, ids.masked_fill(padded, _VOCAB), hidden
    )
    assert torch.equal(out, zeroed)

    # The other rows match the unsanitized layer given any valid ID in the padded rows.
    filled = _forward(DraftLayer(core, None), table, ids.masked_fill(padded, _VOCAB - 1), hidden)
    assert torch.equal(out[~padded], filled[~padded])
    assert not torch.equal(out[padded], filled[padded])


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "accepted", [[_DRAFT_LEN + 1], [_DRAFT_LEN + 1] * 3], ids=["one_request", "three_requests"]
)
def test_sanitizing_keeps_valid_rows_bit_identical(accepted: list[int]) -> None:
    table, ids, hidden = _step0_rows(accepted)
    # Include both ends of the table.
    ids[0], ids[-1] = 0, _VOCAB - 1
    assert (ids >= 0).all()
    core = _core()
    plain = _forward(DraftLayer(core, None), table, ids, hidden)
    sanitized = _forward(DraftLayer(core, None, sanitize_rejected_rows=True), table, ids, hidden)
    assert torch.equal(sanitized, plain)


@pytest.mark.cpu_only
def test_draft_model_passes_the_load_time_switch_to_its_layer() -> None:
    core = _core()
    assert DraftModel(core, None, None).mtp_layers[0].sanitize_rejected_rows is False
    sanitized = DraftModel(core, None, None, sanitize_rejected_rows=True)
    assert sanitized.mtp_layers[0].sanitize_rejected_rows is True


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != archs.SM_90,
    reason="The SM90 draft layer takes the fused lookup on Hopper.",
)
def test_fused_lookup_embeds_padded_rows_as_zeros() -> None:
    """The fused kernel zeros the embedding half of a -1 row itself, so the sanitized draft layer
    keeps it. Each padded row equals the same row pointed at a zero table row, bit for bit."""
    width, vocab = 5632, 64
    gen = torch.Generator(device="cuda").manual_seed(5)
    table = torch.randn(vocab, width, generator=gen, device="cuda").to(_DTYPE)
    enorm, hnorm = (
        (torch.randn(width, generator=gen, device="cuda") + 1).to(_DTYPE) for _ in range(2)
    )
    ids = torch.tensor([3, -1, -1, 7, -1, 0, vocab - 1, -1], dtype=torch.int32, device="cuda")
    hidden = torch.randn(ids.numel(), width, generator=gen, device="cuda").to(_DTYPE)
    core = SimpleNamespace(eps=1e-5)
    assert supports_mtp_embed_eh_norm(ids, table, hidden, enorm, hnorm)
    padded = ids < 0

    joined, quantized = _embed_eh_norm_q(
        core, ids, table, hidden, enorm, hnorm, None, True, sanitize=True
    )
    with_zero_row = torch.cat((table, table.new_zeros(1, width)))
    zeroed, _ = _embed_eh_norm_q(
        core, ids.masked_fill(padded, vocab), with_zero_row, hidden, enorm, hnorm, None, True
    )
    assert quantized is None
    assert torch.equal(joined, zeroed)
    assert not joined[padded, :width].any() and joined[~padded, :width].any()
