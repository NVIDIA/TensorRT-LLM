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
"""Slim request broadcast (pyexecutor/bcast_slim.py): routing headers, the payload delivery to the
owning rank and the startup agreement."""

import collections
import copy
import dataclasses
import pickle
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from tensorrt_llm._torch.pyexecutor import bcast_slim
from tensorrt_llm._torch.pyexecutor.bcast_slim import SlimPayloadExchange, SlimRequest, is_slim_item

pytestmark = pytest.mark.cpu_only

GEN, CTX = "generation_only", "context_only"


class _Request:
    def __init__(self, rid, isl, request_type=GEN):
        self.input_token_ids = list(range(rid, rid + isl))
        self.request_type = request_type
        self.priority = 0.5
        self.client_id = 1000 + rid
        self.py_conversation_params = None
        self.py_scheduling_params = SimpleNamespace(attention_dp_rank=1)

    @property
    def num_input_tokens(self):
        return len(self.input_token_ids)


@dataclasses.dataclass
class _Item:
    id: int
    request: Any
    child_req_ids: Optional[list] = None
    is_normal_request: bool = True


def _item(rid, isl=64, request_type=GEN, children=None):
    return _Item(rid, _Request(rid, isl, request_type), child_req_ids=children)


class _Comm:
    """Point-to-point messages of one (sender, receiver) pair, matched in posting order. A
    receive into a buffer of another size fails, as MPI truncation does."""

    def __init__(self, rank, queues):
        self.rank = rank
        self.queues = queues

    def Isend(self, payload, dest, tag):
        self.queues[(self.rank, dest, tag)].append(bytes(payload))
        return SimpleNamespace(Wait=lambda: None)

    def Irecv(self, buf, source, tag):
        def wait():
            payload = self.queues[(source, self.rank, tag)].popleft()
            if len(payload) != len(buf):
                raise RuntimeError("message truncated")
            buf[:] = payload

        return SimpleNamespace(Wait=wait)


def _pair():
    queues = collections.defaultdict(collections.deque)
    sender = SlimPayloadExchange(
        _Comm(0, queues), 0, lambda r: r, lambda items: None, lambda items, objs: None
    )
    owner = SlimPayloadExchange(
        _Comm(1, queues), 1, lambda r: r, lambda items: None, lambda items, objs: None
    )
    return sender, owner


def test_header_mirrors_routing_fields_and_pickles():
    header = SlimRequest.from_request(5, _Request(5, 100), 4321)
    assert (header.request_type, header.num_input_tokens, header.priority, header.client_id) == (
        GEN,
        100,
        0.5,
        1005,
    )
    assert header.py_scheduling_params.attention_dp_rank == 1
    back = pickle.loads(pickle.dumps(header, protocol=pickle.HIGHEST_PROTOCOL))
    assert isinstance(back, SlimRequest) and back.payload_nbytes == 4321
    assert isinstance(copy.deepcopy(header), SlimRequest)


@pytest.mark.parametrize("name", ["input_token_ids", "sampling_config"])
def test_header_refuses_full_request_fields(name):
    header = SlimRequest.from_request(1, _Request(1, 8), 10)
    with pytest.raises(RuntimeError, match="routing header"):
        getattr(header, name)
    # A default does not hide the read either.
    with pytest.raises(RuntimeError, match="routing header"):
        getattr(header, name, None)


def test_make_headers_slims_only_plain_generation_only_requests():
    sender, _ = _pair()
    items = [_item(1), _item(2, request_type=CTX), _item(3, children=[30]), _item(5, isl=1000)]
    out, _ = sender.make_headers(items, GEN)
    assert [is_slim_item(i) for i in out] == [True, False, False, True]
    assert out[1] is items[1] and out[2] is items[2]
    assert sender.num_outgoing == 2
    assert out[3].request.payload_nbytes == len(sender._outgoing[5])


def test_delivery_replaces_headers_in_place():
    sender, owner = _pair()
    items = [_item(1, isl=300), _item(2, request_type=CTX), _item(3, isl=7), _item(4)]
    headers, _ = sender.make_headers(items, GEN)
    # Every rank routes the same lists; item 4 stays on rank 0, which keeps its full request.
    sender.deliver({0: [headers[3]], 1: list(headers[:3])})
    routed_owner = {0: [headers[3]], 1: list(headers[:3])}
    owner.deliver(routed_owner)
    assert [i.id for i in routed_owner[1]] == [1, 2, 3]
    assert not any(is_slim_item(i) for i in routed_owner[1])
    assert routed_owner[1][0].request.input_token_ids[:2] == [1, 2]
    assert sender.num_outgoing == 0
    assert (sender.num_sent, owner.num_received) == (2, 2)


def test_payload_of_another_request_fails_loudly():
    sender, owner = _pair()
    headers, _ = sender.make_headers([_item(1, isl=500), _item(2, isl=5)], GEN)
    sender.deliver({0: [], 1: [headers[0]]})
    # The owner believes request 2 comes first, with a buffer of request 1's size.
    values = {name: getattr(headers[1].request, name) for name in SlimRequest.__slots__}
    values["payload_nbytes"] = headers[0].request.payload_nbytes
    swapped = dataclasses.replace(headers[1], request=SlimRequest(**values))
    with pytest.raises(RuntimeError, match="expected the payload of request 2, received request 1"):
        owner.deliver({0: [], 1: [swapped]})


def test_unrouted_payloads_of_canceled_headers_are_dropped():
    sender, _ = _pair()
    sender.make_headers([_item(1), _item(2)], GEN)
    sender.drop_unrouted(lambda: {2})
    assert set(sender._outgoing) == {2}


def _row(**overrides):
    fields = dict(
        requested=True,
        eligible=True,
        world_size=4,
        router="DefaultADPRouter",
        needs_prefix_matches=False,
        postlaunch_build=True,
        postlaunch_genprep=True,
        overlap_loop=True,
        postlaunch_min_tokens=0,
    )
    fields.update(overrides)
    return bcast_slim.agreement_row(**fields)


def test_agree_engages_only_on_equal_rows_that_ask():
    assert bcast_slim.agree([_row()] * 4) == (True, [])
    assert bcast_slim.agree([_row(requested=False)] * 4) == (False, [])
    assert bcast_slim.agree([_row(eligible=False)] * 4) == (False, [])
    assert bcast_slim.agree([]) == (False, [])
    engaged, differing = bcast_slim.agree(
        [_row(), _row(postlaunch_build=False), _row(postlaunch_min_tokens=1000), _row()]
    )
    assert not engaged and differing == ["postlaunch_build", "postlaunch_min_tokens"]
    with pytest.raises(ValueError, match="missing"):
        bcast_slim.agreement_row(requested=True)
