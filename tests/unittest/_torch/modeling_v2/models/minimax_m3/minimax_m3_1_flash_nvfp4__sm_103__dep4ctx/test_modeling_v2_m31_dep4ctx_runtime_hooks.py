# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The engine features the MiniMax-M3.1-Flash sm_103 DEP4 context worker declares in its `RuntimeHooks`, CPU only."""

import pytest

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.pyexecutor.runtime_hooks import CtxSrptAging

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep4ctx import (  # noqa: E501
        modeling,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

pytestmark = pytest.mark.cpu_only


def test_the_context_worker_declares_its_engine_features():
    runtime_hooks = modeling.ModelingV2MiniMaxM31FlashNvfp4Sm103Dep4ctx.runtime_hooks
    assert runtime_hooks.kv_send_reap
    assert runtime_hooks.kv_estimation_without_host_tier
    assert runtime_hooks.kv_gpu_phys_piece_max_mib == 512
    # The aging threshold takes effect only with the aging itself on.
    assert runtime_hooks.ctx_srpt_aging == CtxSrptAging(max_wait_passes=128, from_progress=True)
