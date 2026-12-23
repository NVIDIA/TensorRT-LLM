# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-M3.1-Flash sm_103 tp4 decode ModelCore's MXFP8 GEMM dispatch (`MxMode`), resolved from the engine's
tuning state on the real `MXFP8LinearMethod` its projections share, CPU only."""

import pytest

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modules.linear import (
    MXFP8LinearMethod,
    flashinfer_mxfp8_decode_graph_capture,
)

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__tp4 import (  # noqa: E501
        modeling,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

pytestmark = pytest.mark.cpu_only


def test_mx_mode_reads_the_mxfp8_tuning_the_engine_sets():
    state = modeling._Mxfp8GemmState()
    method = state.quant_method
    assert type(method) is MXFP8LinearMethod
    assert not modeling._mx_mode(state).tuned_quantize_gemm
    # The engine's warmup opts every MXFP8 method into its backend tuning (tune_mxfp8_backends).
    method.tune_mxfp8_backends = True
    assert not modeling._mx_mode(state).tuned_quantize_gemm
    with flashinfer_mxfp8_decode_graph_capture():
        mode = modeling._mx_mode(state)
    assert mode.decode_graph and mode.tuned_quantize_gemm
    assert mode.native_tuning == method.needs_native_autotune
