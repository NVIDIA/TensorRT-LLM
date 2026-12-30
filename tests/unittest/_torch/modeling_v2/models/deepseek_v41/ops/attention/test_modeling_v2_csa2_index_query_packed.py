# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test for `csa2_index_query_packed` (fused low-M index query projection, RoPE and E2M1/UE8M0 packing).

Gate: decoded E2M1 query rows within 5e-2 relative RMS of the fp32 reference product + RoPE + FP4 quantization
(matching `csa2_store_rows` index-query packing), and exact shape/dtype contract `(int8 [M, H, 64], uint8 [M, H, 4])`.
"""

import pytest
import torch
from _v41_util import DEV, gen_for

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_index_query_packed import (  # noqa: E501
    csa2_index_query_packed,
    csa2_index_query_packed_fits,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_mxfp8_linear import (  # noqa: E501
    mxfp8_row_scales,
    mxfp8_swizzled_scales,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_pack_rows import (
    csa2_unpack_rows,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_rope import (
    csa2_rope_table,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_store_rows import (
    csa2_stock_rope_table,
)
from tensorrt_llm._torch.modules.linear import flashinfer_mxfp8_decode_graph_capture

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="low-M packed index query kernel targets SM103 (GB300)",
)


def _rel(a, b):
    return (
        (a.float() - b.float()).square().mean().sqrt() / b.float().square().mean().sqrt()
    ).item()


def _decode(data: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    packed = torch.cat([data.view(torch.uint8), scales], dim=-1).reshape(-1, 68)
    return csa2_unpack_rows(packed, "index", torch.float32)


@pytest.mark.parametrize(
    "cell", csa2_index_query_packed.CELLS, ids=[c.why[:48] for c in csa2_index_query_packed.CELLS]
)
def test_certified_cells(cell, certifying):  # noqa: F811
    certifying(csa2_index_query_packed)
    s, gen = cell.spec, gen_for(cell)
    m, heads, k = s["m"], s["heads"], s["k"]
    n = heads * 128
    x = torch.randn(m, k, generator=gen, device=DEV).bfloat16()
    w = (torch.randn(n, k, generator=gen, device=DEV) * 0.5).to(torch.float8_e4m3fn)
    blocks = torch.randint(
        121, 127, ((n + 31) // 32, k // 32), generator=gen, device=DEV, dtype=torch.uint8
    )
    w_scale = mxfp8_row_scales(blocks, (n, k))
    w_sw = mxfp8_swizzled_scales(w_scale)
    pos = torch.randint(0, 4000, (m,), generator=gen, device=DEV, dtype=torch.int32)
    cos_sin = csa2_stock_rope_table(csa2_rope_table(64, 4096, 65536, 160000.0, 16.0, 32, 1, DEV))
    with flashinfer_mxfp8_decode_graph_capture():
        assert csa2_index_query_packed_fits(m, w, pos)
        got_d, got_s = csa2_index_query_packed(x, w, w_scale, w_sw, pos, cos_sin)
    ref_d, ref_s = csa2_index_query_packed.reference(x, w, w_scale, w_sw, pos, cos_sin)
    assert got_d.shape == ref_d.shape == (m, heads, 64) and got_d.dtype == torch.int8
    assert got_s.shape == ref_s.shape == (m, heads, 4) and got_s.dtype == torch.uint8
    got = _decode(got_d, got_s)
    ref = _decode(ref_d, ref_s)
    assert _rel(got, ref) < 5e-2, _rel(got, ref)
