# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The engine features the MiniMax-M3.1-Flash sm_103 DEP generation worker declares in its `RuntimeHooks`, CPU
only."""

import pytest

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep import (  # noqa: E501
        hooks,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

pytestmark = pytest.mark.cpu_only


def test_the_generation_worker_declares_its_engine_features():
    runtime_hooks = hooks.dep_runtime_hooks()
    # The request path: the fetch after the forward launch, prompts to their owner ranks, the one-pass token-range
    # check and the slot-id upload only on change.
    assert runtime_hooks.adp_fetch_after_launch
    assert runtime_hooks.prompts_to_owners
    assert runtime_hooks.lean_request_admission
    assert runtime_hooks.spec_slot_ids_changed_only
    # The engine refuses the fetch after the launch with post-launch admission builds.
    assert not runtime_hooks.postlaunch_admission
    # Disaggregated generation: KV sends reaped, the completion reservation.
    assert runtime_hooks.kv_send_reap
    assert runtime_hooks.disagg_gen_completion_reservation
    assert runtime_hooks.adp_group_sampling_agreement
    # Streaming: a generation-only request's first response waits for stream_interval.
    assert runtime_hooks.gen_first_emit_at_stream_interval
