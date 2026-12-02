# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""This target's configuration of the family dense activation op (ops/activation/m3_dense_swiglu_oai, whose GPU test
drives every cell at TP2 and TP4 at family level): the target binds the TP4 width at load, and the family op certifies
cells at this target's dense shard (intermediate 3072 per rank)."""

import functools

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4 import modeling
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.activation.m3_dense_swiglu_oai import (  # noqa: E501
    m3_dense_swiglu_oai,
)


def test_target_binds_the_tp4_activation() -> None:
    bound = modeling.m3_dense_swiglu_oai
    assert isinstance(bound, functools.partial) and bound.func is m3_dense_swiglu_oai
    assert bound.args == () and bound.keywords == {"tp_size": 4}
    rows = {
        c.spec["rows"]
        for c in m3_dense_swiglu_oai.CELLS
        if c.spec["tp"] == 4 and c.spec["d"] == 3072
    }
    assert rows == {1, 8, 9, 32}
