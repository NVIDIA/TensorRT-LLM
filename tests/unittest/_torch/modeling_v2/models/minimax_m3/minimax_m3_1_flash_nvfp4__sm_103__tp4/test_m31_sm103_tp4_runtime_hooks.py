# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The engine features the MiniMax-M3.1-Flash sm_103 tp4 decode worker declares in its `RuntimeHooks`, CPU only."""

import pytest

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__tp4 import (  # noqa: E501
        modeling,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

pytestmark = pytest.mark.cpu_only


def test_the_decode_worker_declares_its_engine_features():
    if not modeling._step_hooks.ops_available():
        pytest.skip("this build lacks the native step-input ops the hooks name")
    runtime_hooks = modeling._runtime_hooks(None)
    assert runtime_hooks.kv_send_reap
    assert runtime_hooks.draft_pool_fixes
    assert runtime_hooks.draft_kv_reserve_guard
    assert runtime_hooks.context_onehot_index_fill
    assert runtime_hooks.gpu_timestamps
    assert runtime_hooks.gen_first_emit_at_stream_interval
    # Of the disaggregated generation worker's features, the TP4 decode worker serves without these four: received KV
    # is scattered on the transfer agent's private copy streams, not between the forwards on the execution stream.
    assert runtime_hooks.disagg_gen_prefetch_requests == 0
    assert not runtime_hooks.postlaunch_admission
    assert not runtime_hooks.disagg_gen_completion_reservation
    assert not runtime_hooks.bounce_scatter_on_order_stream
