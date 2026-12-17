# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-M3.1-Flash sm_103 tp8 ModelCore's `m3_swq` (the shared expert's SwiGLU-OAI written as the down
projection's MXFP8 activation) against its reference, `silu_and_mul` then `mxfp8_quantize`, bit for bit on every
certified cell: the E4M3 bytes and every scale byte the op writes, padding rows included."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__tp8.ops.activation.m3_swq import (  # noqa: E501
        m3_swq as op,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

__extra_import_path__ = ["../../../.."]
from _validating import validating  # noqa: E402 -- needs the path declared above

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="the ModelCore's kernels run on sm_103",
)

OAI = (7.0, 1.702, 1.0)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell) -> None:
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    # Gate and up spread past the clamp (|x| up to ~12) so both clamps engage.
    x = (torch.randn(cell.spec["m"], 2 * cell.spec["inter"], generator=g, device="cuda") * 4.0).to(
        torch.bfloat16
    )
    with validating(op):
        q, sf = op(x, *OAI)
    rq, rsf = op.reference(x, *OAI)
    assert q.shape == rq.shape == (cell.spec["m"], cell.spec["inter"])
    assert q.dtype == torch.float8_e4m3fn
    assert torch.equal(q.view(torch.uint8), rq.view(torch.uint8))
    assert sf.numel() <= rsf.numel() and torch.equal(sf, rsf.view(-1)[: sf.numel()])
