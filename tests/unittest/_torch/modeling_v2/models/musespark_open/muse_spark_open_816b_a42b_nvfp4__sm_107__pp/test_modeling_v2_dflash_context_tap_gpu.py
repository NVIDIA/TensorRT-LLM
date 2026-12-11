# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sm107 PP target's opt-in direct capture taps and packed capture gather on a GPU.

* ``tap.direct_capture`` against the built-in ``DFlashSpecMetadata.maybe_capture_hidden_states``
  (``.to(bfloat16)`` then ``inplace_slice_copy``'s 2-D device copy), on the served capture
  buffer (``[8192, 5 * 8192]`` BF16) and on a sending stage's carved group (``[rows, 2 * 8192]``
  views of the same storage): FP32 residuals of random bit patterns (NaN, infinities and
  subnormals included) at 1, 31, 512, 2,592 and 8,192 rows, every capture column. The whole
  buffer is compared bit for bit, so a write outside the column block shows too.
* ``torch.index_select(..., out=)`` into one layer of a packed carry tensor against the
  ``index_select`` of the group the unpacked carry sends, on a column block of a carved group.
"""

from __future__ import annotations

from importlib import import_module

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

_PP = (
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
    "muse_spark_open_816b_a42b_nvfp4__sm_107__pp"
)
HIDDEN = 8192
LAYERS = (1, 16, 30, 44, 59)
MAX_ROWS = 8192
ROWS = [1, 31, 512, 2592, 8192]


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def _residual(rows: int, generator: torch.Generator) -> torch.Tensor:
    bits = torch.randint(
        -(1 << 31),
        (1 << 31) - 1,
        (rows, HIDDEN),
        dtype=torch.int32,
        device="cuda",
        generator=generator,
    )
    return bits.view(torch.float32)


def _metadata(buffer: torch.Tensor, layers=LAYERS):
    from tensorrt_llm._torch.speculative.dflash import DFlashSpecMetadata

    meta = DFlashSpecMetadata.__new__(DFlashSpecMetadata)
    meta.captured_hidden_states = buffer
    meta.hidden_size = HIDDEN
    meta._layer_to_idx = {layer: i for i, layer in enumerate(layers)}
    meta._warned_capture_dtype = True
    return meta


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("carved", [False, True], ids=["capture-buffer", "carved-group"])
def test_direct_capture_stores_the_builtin_taps_bits(rows, carved):
    tap = import_module(f"{_PP}.kernels.dflash_context.tap")
    generator = torch.Generator(device="cuda").manual_seed(rows)
    fill = torch.randint(
        -(1 << 15),
        1 << 15,
        (MAX_ROWS * HIDDEN * len(LAYERS),),
        dtype=torch.int16,
        device="cuda",
        generator=generator,
    )
    if carved:
        # A sending stage's two-layer group (L16, L30), carved from capture index 1 on.
        def view(storage):
            start = MAX_ROWS * HIDDEN
            return storage.view(-1)[start : start + MAX_ROWS * 2 * HIDDEN].view(
                MAX_ROWS, 2 * HIDDEN
            )

        layers = (16, 30)
    else:

        def view(storage):
            return storage.view(MAX_ROWS, len(LAYERS) * HIDDEN)

        layers = LAYERS
    builtin_storage = fill.clone().view(torch.bfloat16)
    direct_storage = fill.clone().view(torch.bfloat16)
    builtin = _metadata(view(builtin_storage), layers)
    direct = _metadata(view(direct_storage), layers)
    for layer in layers:
        residual = _residual(rows, generator)
        type(builtin).maybe_capture_hidden_states(builtin, layer, residual, None)
        tap.direct_capture(direct, layer, residual)
    torch.cuda.synchronize()
    assert _same_bits(direct_storage, builtin_storage)


@pytest.mark.parametrize("rows", [31, 2592, 8192])
def test_packed_gather_is_the_group_gather(rows):
    generator = torch.Generator(device="cuda").manual_seed(rows + 1)
    group = torch.randint(
        -(1 << 15),
        1 << 15,
        (MAX_ROWS, 2 * HIDDEN),
        dtype=torch.int16,
        device="cuda",
        generator=generator,
    ).view(torch.bfloat16)[:rows]
    count = max(1, rows // 3)
    index = torch.sort(torch.randperm(rows, device="cuda", generator=generator)[:count]).values
    reference = group.index_select(0, index)
    packed = torch.empty((3, count, HIDDEN), dtype=torch.bfloat16, device="cuda")
    for layer in range(2):
        torch.index_select(
            group[:, layer * HIDDEN : (layer + 1) * HIDDEN], 0, index, out=packed[1 + layer]
        )
    torch.cuda.synchronize()
    for layer in range(2):
        assert _same_bits(packed[1 + layer], reference[:, layer * HIDDEN : (layer + 1) * HIDDEN])
