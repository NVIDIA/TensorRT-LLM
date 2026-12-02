# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tp8 (Rubin, two trays) decode target's fast-path table (``modeling.py``: the row ranges and the selection
functions): every range's covered shapes against the catalog cells that certify them, and the activation format each
projection's linear path reads.

CPU only: nothing here launches a kernel.
"""

import pytest

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp8 import (  # noqa: E501
    modeling as dispatch,
)


@pytest.mark.parametrize("fast_path", dispatch.FAST_PATHS, ids=lambda r: r.path)
def test_every_covered_shape_is_a_certified_cell(fast_path) -> None:
    uncertified = fast_path.keys - fast_path.certified()
    assert not uncertified, (
        f"{fast_path.path} covers {sorted(uncertified, key=str)} but "
        f"{type(fast_path.entry).__name__}.CELLS certifies none of them: add a cell or narrow the range"
    )


# ------------------------------------------------------------------ the decode MXFP8 GEMVs

#: Every TP8 per-rank MXFP8 projection (N, K): sparse-layer QKV + index, dense QKV, o_proj, shared gate_up / down,
#: dense gate_up / down.
TP8_PROJECTIONS = (
    (1536, 6144),
    (1280, 6144),
    (6144, 1024),
    (768, 6144),
    (6144, 384),
    (3072, 6144),
    (6144, 1536),
)


@pytest.mark.parametrize("rows", [1, 8])
@pytest.mark.parametrize("nk", TP8_PROJECTIONS, ids=str)
def test_every_linear_path_reads_its_activation_format(nk, rows) -> None:
    """An MXFP8 activation (a producer quantized it) goes to a path that reads MXFP8 and a bf16 one to a path that
    reads bf16, at every projection and decode row; which of the two is performance."""
    assert dispatch.linear_path(*nk, rows, prequant=True, low_m_gemm=True) in (
        dispatch.MX_GEMV_PATH,
        dispatch.PREQUANT_GEMM_PATH,
    )
    assert dispatch.linear_path(*nk, rows, prequant=False, low_m_gemm=True) in (
        dispatch.MX_GEMV_BF16_PATH,
        dispatch.GENERIC_GEMM_PATH,
    )
