# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test of the fresh-row state reset: every cell of ``reset_state_rows.CELLS`` on a 96-head FP32 state pool,
bit for bit against the op's reference (the op only stores zeros), slot padding and the other rows untouched."""

import zlib

import pytest
import torch

pytest.importorskip("cutlass")

from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.ops.kda.reset_state_rows import (  # noqa: E501, E402
    reset_state_rows,
)

__extra_import_path__ = ["../../../.."]
from _validating import validating  # noqa: E402

H, D = 96, 128


def _driven_here() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return f"sm_{major}{minor}" in {arch.value for arch in reset_state_rows.ARCHS}


pytestmark = pytest.mark.skipif(not _driven_here(), reason="reset_state_rows.ARCHS")


@pytest.mark.parametrize(
    "cell", reset_state_rows.CELLS, ids=[c.why for c in reset_state_rows.CELLS]
)
@torch.no_grad()
def test_certified_cells(cell) -> None:
    spec = cell.spec
    gen = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    row = H * D * D
    storage = torch.randn(spec["pool_slots"], row + spec["pad"], device="cuda", generator=gen)
    pool = storage[:, :row].view(spec["pool_slots"], H, D, D)
    slots = torch.tensor(spec["slots"], dtype=torch.int32, device="cuda")
    has_init = torch.tensor([not fresh for fresh in spec["fresh"]], device="cuda")
    expected = storage.clone()
    reset_state_rows.reference(expected[:, :row].view(pool.shape), slots, has_init)
    with validating(reset_state_rows):
        reset_state_rows(pool, slots, has_init)
    assert torch.equal(storage, expected)
