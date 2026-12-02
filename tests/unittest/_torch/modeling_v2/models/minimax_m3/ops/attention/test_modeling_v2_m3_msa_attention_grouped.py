# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the m3_msa_attention_grouped entry: one layer's MSA backend step against its float64 reference.

The check is the family's ``_m3_msa_attention_cases.check_certified_cell`` on the runtime's own objects at the
per-rank geometry of each ModelCore that calls the entry (``_m3_attn_runtime``: the M3 sm_107 TP2 and TP8 ones). The
cells are the targets' calls (``_attention_core`` in modeling.py): a dense layer with live bf16 K / V in a prefill
chunk and live FP8 K / V in a decode step (the dense layers sit in the hybrid cache's FP8 half), a sparse layer whose
producer already wrote the caches (``k = v = None``) in a prefill chunk beyond 16 blocks and in a mixed step, both
with the NVFP4 scales the target passes.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m3_msa_attention_grouped import (  # noqa: E501
    m3_msa_attention_grouped as op,
)

__extra_import_path__ = ["../../../..", "../../ops/attention"]
from _m3_msa_attention_cases import (
    check_certified_cell,  # noqa: E402 — needs the path declared above
)
from _validating import certifying  # noqa: E402, F401

if not torch.cuda.is_available():
    pytest.skip("m3_msa_attention_grouped requires a CUDA device", allow_module_level=True)

#: Cached lengths of the dense decode cell's requests (one new token each).
_GENERATION_CACHED = (128, 2500)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
@pytest.mark.parametrize("tp", [2, 8], ids=["tp2", "tp8"])
def test_certified_cells(tp, cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    check_certified_cell(op, cell, tp=tp, generation_cached=_GENERATION_CACHED, arm=certifying)
