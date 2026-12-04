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
"""Generation-first AUX messages carry token data without registered destinations."""

import struct
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.disaggregation.native.auxiliary import AuxBuffer
from tensorrt_llm._torch.disaggregation.native.transfer import Sender

pytestmark = pytest.mark.cpu_only


def _request(token, drafts, handoff=None):
    return SimpleNamespace(
        get_last_tokens=lambda: [token],
        py_draft_tokens=drafts,
        py_disagg_handoff=handoff,
        py_disaggregated_params=None,
        prompt_len=19,
        cached_tokens=8,
    )


@pytest.mark.parametrize("drafts", [[], [81, 82]])
@pytest.mark.parametrize("with_handoff", [False, True])
def test_result_payload_outlives_source_slot(drafts, with_handoff):
    handoff = (
        dict(
            version=1,
            transfer_id=2**45,
            prompt_len=19,
            draft={"draft_ctx_len": 17, "next_position": 18},
            identity="1234567890abcdef" * 2,
        )
        if with_handoff
        else None
    )
    src, dst = (AuxBuffer(1, 1, len(drafts), transfer_handoff_aux=with_handoff) for _ in range(2))
    src_id, dst_id = src.alloc_slot().id, dst.alloc_slot().id
    src.fill_slot(src_id, _request(71, drafts, handoff))
    message = src.encode_slot(src_id)
    src.free_slot(src_id)
    src.fill_slot(src.alloc_slot().id, _request(99, []))
    dst.install_payload(dst_id, message)
    assert dst.get_slot_data(dst_id) == ([71], drafts, (19, 8))
    assert dst.get_slot_handoff(dst_id) == handoff


@pytest.mark.parametrize(
    "data",
    [
        b"",
        struct.pack("<4i", -1, 0, 0, 0),
        struct.pack("<4i", 1, 5, 0, 0),
        bytes(17),
        struct.pack("<4i", 1, 0, 0, 0),
    ],
)
def test_invalid_result_leaves_slot_intact(data):
    buf = AuxBuffer(1, 1, 1)
    slot = buf.alloc_slot().id
    buf.fill_slot(slot, _request(71, [82]))
    with pytest.raises(ValueError):
        buf.install_payload(slot, data)
    assert buf.get_slot_data(slot) == ([71], [82], (19, 8))


@pytest.mark.parametrize("selected", [True, False])
def test_only_selected_writer_sends_payload_and_neither_needs_remote_pointers(selected):
    registrar = Mock()
    registrar.get_peer_rank_info.return_value = SimpleNamespace(
        dp_rank=0, instance_rank=1, self_endpoint="tcp://peer"
    )
    registrar.get_peer_overlap.return_value = SimpleNamespace(ranks=[0, 1])
    registrar.should_send_aux.return_value = selected
    task = SimpleNamespace(_perf_timer=None, _unique_rid=7, payload=b"snapshot")
    info = SimpleNamespace(
        instance_name="gen",
        instance_rank=1,
        kv_result_report_token=bytes(16),
        wants_no_submission_result=True,
    )
    meta = Sender._build_aux_write_meta(SimpleNamespace(_registrar=registrar), task, info)
    assert meta.aux_payload == (task.payload if selected else b"")
    assert meta.expected_transfers == 2
    assert meta.src_ptrs.size == meta.dst_ptrs.size == meta.sizes.size == 0
