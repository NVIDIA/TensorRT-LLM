# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the family m3_msa_attention entry: one layer's MSA backend step against its float64 reference.

The check is the family's ``_m3_msa_attention_cases.check_certified_cell`` on the runtime's own objects at each per-rank
geometry the entry serves (``_m3_attn_runtime``): TP4 (the MiniMax-M3 sm_103 tp4 and the M3.1-Flash sm_107 tp4
targets) and TP8 (the MiniMax-M3 sm_103 tp8 target). The cells are the targets' calls (``_attention_core`` in
modeling.py): a dense layer with live bf16 K / V in a prefill chunk and live FP8 K / V in a decode step (the dense
layers sit in the hybrid cache's FP8 half), a sparse layer whose producer already wrote the caches (``k = v = None``) in
a prefill chunk beyond 16 blocks and in a mixed step, both with the NVFP4 scales the targets pass.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m3_msa_attention import (  # noqa: E501
    m3_msa_attention as op,
)

__extra_import_path__ = ["../../../..", "."]
from _m3_msa_attention_cases import (
    check_certified_cell,  # noqa: E402 — needs the path declared above
)
from _validating import certifying  # noqa: E402, F401

assert torch.cuda.is_available(), "m3_msa_attention requires a CUDA device"

#: Cached lengths of the dense decode cell's requests (one new token each).
_GENERATION_CACHED = (127, 128, 1000, 2500)
#: The per-rank geometries (tensor-parallel sizes) the targets that call the entry run it at.
_TPS = (4, 8)


@pytest.mark.parametrize(
    "tp,cell",
    [(tp, c) for tp in _TPS for c in op.CELLS],
    ids=[f"tp{tp}-{c.why[:44]}" for tp in _TPS for c in op.CELLS],
)
def test_certified_cells(tp, cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    check_certified_cell(op, cell, tp=tp, generation_cached=_GENERATION_CACHED, arm=certifying)
