# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every name ``minimax_m31_target_op_names`` lists for the sm_107 targets resolves once they are imported: an
unresolved name is skipped, dropping that op's torch.compile in-place mapping and piecewise boundary."""

import importlib

import pytest
import torch

from tensorrt_llm._torch.compilation.piecewise_optimizer import _piecewise_boundary_ops
from tensorrt_llm._torch.compilation.utils import (
    get_optional_trtllm_op,
    inplace_info,
    minimax_m31_target_op_names,
)
from tensorrt_llm._utils import get_sm_version

_TARGETS = ("tp2ctx", "dep2ctx")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 107, reason="SM107 (Rubin) only"
)


@pytest.mark.parametrize("op_suffix", ["attn_custom_op_inplace", "fused_sparse_qkv_producer"])
def test_every_listed_target_op_resolves(op_suffix):
    """Every listed op resolves and is mapped in place; the attention boundary ops are also piecewise boundaries."""
    for target in _TARGETS:
        importlib.import_module(
            f"tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__{target}.modeling"
        )
    ops = [get_optional_trtllm_op(name) for name in minimax_m31_target_op_names(op_suffix)]
    assert len(ops) == len(_TARGETS) and None not in ops
    assert all(op in inplace_info() for op in ops)
    if op_suffix == "attn_custom_op_inplace":
        assert all(op in _piecewise_boundary_ops() for op in ops)
