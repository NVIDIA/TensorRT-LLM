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
"""The KV round trip messages a context Sender receives.

A Sender without KV round trip answers a generation rank's KV round trip READY / DROP / ABORT with FENCED, and a Sender
with KV round trip hands every KV round trip message to the KV round trip runtime instead.
"""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.disaggregation.native import transfer
from tensorrt_llm._torch.disaggregation.native.kv_round_trip import records

pytestmark = pytest.mark.cpu_only


class _Dealer:
    def __init__(self, endpoint, sent):
        self.endpoint = endpoint
        self.sent = sent

    def send(self, frames):
        self.sent.append((self.endpoint, frames))


def _sender(round_trip_listener=None):
    sender = object.__new__(transfer.Sender)
    sent, handlers = [], []
    sender._instance_rank = 2
    sender._round_trip_listener = round_trip_listener
    sender._prefix_pull_handler = None
    sender._get_or_connect_dealer = lambda endpoint: _Dealer(endpoint, sent)
    sender._messenger = SimpleNamespace(start_listener=handlers.append)
    transfer.Sender._start_listener(sender)
    return handlers[0], sent


@pytest.mark.parametrize(
    "msg_type,payload",
    [
        (records.MSG_READY, records.pack_ready(7, 0, 100, 4, 9, "gen", "tcp://gen:1")),
        (records.MSG_DROP, records.pack_drop(7, 0, "unverified", "gen", "tcp://gen:1")),
        (records.MSG_ABORT, records.pack_ranked(7, 0, "gen", "tcp://gen:1")),
    ],
)
def test_kv_round_trip_off_sender_answers_fenced(msg_type, payload):
    handle, sent = _sender()
    handle([b"sid", msg_type, payload])
    assert len(sent) == 1
    endpoint, (fenced_type, fenced) = sent[0]
    assert endpoint == "tcp://gen:1" and fenced_type == records.MSG_FENCED
    assert records.unpack_ranked(fenced)[:2] == (7, 2)


def test_kv_round_trip_off_sender_ignores_other_round_trip_messages_and_bad_payloads():
    handle, sent = _sender()
    handle([b"sid", records.MSG_FENCED, records.pack_ranked(7, 0)])
    handle([b"sid", records.MSG_DROP, b"\x09garbage"])
    assert sent == []


def test_kv_round_trip_sender_routes_to_the_runtime():
    got = []
    handle, sent = _sender(round_trip_listener=lambda t, p, sid: got.append((t, sid)))
    handle([b"sid", records.MSG_DROP, records.pack_drop(7, 0, "unverified", "gen", "tcp://gen:1")])
    assert got == [(records.MSG_DROP, b"sid")] and sent == []
