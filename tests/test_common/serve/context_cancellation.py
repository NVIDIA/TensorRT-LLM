# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Shared worker HTTP payloads and the qualification probe's file protocol."""

from typing import Any

from tensorrt_llm.disaggregated_params import DisaggScheduleStyle
from tensorrt_llm.serve.disagg_auth import (
    build_context_cancellation_headers,
    context_cancellation_submission_payload,
)
from tensorrt_llm.serve.openai_protocol import CompletionRequest

PROBE_DIR_ENV = "TLLM_CONTEXT_CANCELLATION_PROBE_DIR"
PROBE_ROLE_ENV = "TLLM_CONTEXT_CANCELLATION_PROBE_ROLE"
CAPTURE_FILE = "{role}-{rank}-{pid}.jsonl"
RANK_IDENTITY_FILE = "rank-{pid}.identity"
CHECKPOINT_FILE = "capture-checkpoint"
HANDOFF_GATE_FILE = "hold_handoff"
SUBMISSION_GATE = "native_submitted"
SUBMISSION_GATE_FILE = SUBMISSION_GATE + "-{pair_id}"
TRANSFER_TIMEOUT_SECONDS = 120
GATE_TIMEOUT_SECONDS = min(45.0, TRANSFER_TIMEOUT_SECONDS / 2)


def with_context_reservation(
    completion: dict[str, Any], *, pair_id: int, token: str
) -> dict[str, Any]:
    """Attach a context-first reservation in the worker's JSON wire format.

    Args:
        completion: Worker completion payload; its original fields are preserved.
        pair_id: Identity used when reserving the request.
        token: Admission token returned by that reservation.
    """
    return {
        **completion,
        "disaggregated_params": {
            "request_type": "context_only",
            "disagg_request_id": pair_id,
            "schedule_style": DisaggScheduleStyle.CONTEXT_FIRST.value,
            "context_cancellation_token": token,
        },
    }


def context_submit_headers(key: str, completion: dict[str, Any]) -> dict[str, str]:
    """Sign the same reservation identity that the worker will verify.

    Args:
        key: This cluster's internal coordinator/worker secret.
        completion: The worker-bound payload with its reservation attached.
    """
    identity = context_cancellation_submission_payload(CompletionRequest(**completion))
    assert identity is not None, "Expected a reserved context-first completion"
    return build_context_cancellation_headers(key, "submit", identity)
