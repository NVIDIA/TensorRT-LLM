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
"""ConversationRouter balanced placement: spill, owner hint and size class."""

import pytest

from tensorrt_llm.llmapi.disagg_utils import ServerRole, extract_router_config
from tensorrt_llm.serve.disagg_auth import (
    PREFIX_SOURCE_AUTH_HEADER,
    PREFIX_SOURCE_HEADER,
    build_prefix_source_headers,
    validate_prefix_source,
)
from tensorrt_llm.serve.openai_protocol import (
    CompletionRequest,
    ConversationParams,
    DisaggregatedParams,
)
from tensorrt_llm.serve.router import ConversationRouter

pytestmark = pytest.mark.cpu_only

SERVERS = ["ctx0", "ctx1"]
RATE = 1000.0  # tokens per second, so 1 s of backlog = 1,000 tokens
SPILL = {"theta_s": 2.0, "min_dwell": 2, "hysteresis_s": 0.5, "ctx_tokens_per_s": RATE}


def _router(spill=None, size_class=None, servers=SERVERS):
    router = ConversationRouter(
        server_role=None, servers=list(servers), spill=spill, size_class=size_class
    )
    for server in servers:
        router._server_info[server] = {
            "disaggregated_params": {"ctx_info_endpoint": [f"tcp://{server}:5555"]}
        }
    return router


def _key(rid, weight, cid=None, anchor=None):
    return {"rid": rid, "cid": cid or rid, "w": weight, "a": anchor}


def _request(conversation_id, prompt):
    return CompletionRequest(
        model="m",
        prompt=[prompt],
        disaggregated_params=DisaggregatedParams(request_type="context_only"),
        conversation_params=ConversationParams(conversation_id=conversation_id),
    )


async def _place(router, key, req_id):
    server, info, _ = await router.get_next_server_by_key(key, req_id=req_id)
    return server, info


# ── configuration ──


def test_absent_sections_keep_the_conversation_id_key():
    router = _router()
    assert not router._balanced
    assert not router.emits_prefix_source
    assert router.routing_key(_request("c1", "hello " * 50)) == "c1"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"spill": {"theta": 2.0}},
        {"spill": {"theta_s": -1.0}},
        {"spill": {"ctx_tokens_per_s": 0.0}},
        {"size_class": {"warm_priority": 2.0}},
        {"size_class": {"theta_tokens": 0}},
        {"spill": "on"},
    ],
)
def test_invalid_sections_are_rejected(kwargs):
    with pytest.raises(ValueError):
        ConversationRouter(server_role=None, servers=SERVERS, **kwargs)


def test_sections_require_the_conversation_router():
    with pytest.raises(ValueError, match="conversation"):
        extract_router_config({"router": {"type": "load_balancing", "spill": {}}})
    config = extract_router_config(
        {"router": {"type": "conversation", "spill": {"theta_s": 3.0}, "size_class": {}}}
    )
    router = ConversationRouter(server_role=None, servers=SERVERS, **config.args)
    assert router._spill.theta_s == 3.0
    assert router._size_class is not None


# ── spill ──


@pytest.mark.asyncio
async def test_home_is_sticky_below_theta():
    router = _router(spill=SPILL)
    home, _ = await _place(router, _key("a", 100), 1)
    for req_id in range(2, 6):
        server, info = await _place(router, _key("a", 100 + req_id), req_id)
        assert server == home
        assert "prefix_source" not in info
        await router.finish_request_by_id(req_id)
    assert router._balanced_stats["spills"] == 0


async def _load_home(router):
    """Place unit "a" twice (dwell 2) and leave 3 s of other backlog on its home."""
    home, _ = await _place(router, _key("a", 500), 1)
    await router.finish_request_by_id(1)
    server, _ = await _place(router, _key("a", 600), 2)
    assert server == home
    await router.finish_request_by_id(2)
    # Another unit pinned to the same home keeps 3,000 tokens in flight there.
    router._update_session("b", home, [])
    router._unit_state["b"] = type(router._unit_state["a"])(dwell=1)
    server, _ = await _place(router, _key("b", 3000), 3)
    assert server == home
    return home


@pytest.mark.asyncio
async def test_spill_moves_a_unit_and_sets_the_prefix_source():
    router = _router(spill=SPILL)
    home = await _load_home(router)
    other = next(s for s in SERVERS if s != home)
    server, info = await _place(router, _key("a", 700), 4)
    assert server == other
    assert info["prefix_source"] == {
        "owner_ctx_endpoint": f"tcp://{home}:5555",
        "owner_dp_rank": None,
        "owner_ctx_request_id": 2,
        "num_tokens": 600,
    }
    assert router._balanced_stats["spills"] == 1
    # The moved turn is charged its new tokens only (prefix pulled).
    assert router._backlog_tokens[other] == 100
    # The unit's later turns stay on the new home without a hint.
    await router.finish_request_by_id(4)
    server, info = await _place(router, _key("a", 800), 5)
    assert server == other
    assert "prefix_source" not in info


@pytest.mark.asyncio
async def test_min_dwell_blocks_a_spill():
    router = _router(spill={**SPILL, "min_dwell": 5})
    home = await _load_home(router)
    server, info = await _place(router, _key("a", 700), 4)
    assert server == home
    assert "prefix_source" not in info


@pytest.mark.asyncio
async def test_hysteresis_blocks_a_move_that_would_not_help():
    router = _router(spill={**SPILL, "prefix_pull": False})
    home = await _load_home(router)
    # Without a prefix pull the moved turn costs its whole prompt (5 s), so the
    # target would end up behind the home: stay.
    server, _ = await _place(router, _key("a", 5000), 4)
    assert server == home


@pytest.mark.asyncio
async def test_one_move_in_flight_per_unit():
    router = _router(spill={**SPILL, "min_dwell": 0})
    home = await _load_home(router)
    other = next(s for s in SERVERS if s != home)
    server, _ = await _place(router, _key("a", 700), 4)
    assert server == other
    # Load the new home far beyond the old one while the move is in flight.
    router._backlog_tokens[other] += 10000
    server, _ = await _place(router, _key("a", 800), 5)
    assert server == other
    await router.finish_request_by_id(4)
    assert router._unit_state["a"].move_in_flight is None
    server, _ = await _place(router, _key("a", 900), 6)
    assert server == home


@pytest.mark.asyncio
async def test_finish_releases_backlog_and_reselect_is_idempotent():
    router = _router(spill=SPILL)
    server, _ = await _place(router, _key("a", 400), 7)
    assert router._backlog_tokens[server] == 400
    await router.finish_request_by_id(7)
    assert router._backlog_tokens[server] == 0
    assert not router._balanced_pending
    await _place(router, _key("a", 450), 8)
    await _place(router, _key("a", 450), 8)
    assert len(router._balanced_pending) == 1
    # Charged the 50 new tokens once, as the first placement of request 8 was.
    assert router._backlog_tokens[server] == 50
    assert router._server_content_load[server] == 1


@pytest.mark.asyncio
async def test_coordinator_replay_of_a_spill_repeats_the_decision():
    router = _router(spill=SPILL)
    await _load_home(router)
    first = await _place(router, _key("a", 700), 4)
    backlog = dict(router._backlog_tokens)
    # The coordinator re-places a repeated /select: unsuccessful finish, then
    # the same key and request id again.
    await router.finish_request_by_id(4, False)
    assert await _place(router, _key("a", 700), 4) == first
    assert router._backlog_tokens == backlog
    assert router._unit_state["a"].dwell == 1


@pytest.mark.asyncio
async def test_coordinator_replay_keeps_the_cold_label():
    router = _router(size_class=SIZE_CLASS)
    first = await _place(router, _key("n", 5000, anchor=21), 1)
    assert first[1]["ctx_priority"] == 0.0
    await router.finish_request_by_id(1, False)
    assert "n" not in router._owners and 21 not in router._anchor_refs
    assert await _place(router, _key("n", 5000, anchor=21), 1) == first


@pytest.mark.asyncio
async def test_failed_turn_restores_the_owner_only_if_still_current():
    router = _router(spill=SPILL, size_class=SIZE_CLASS)
    await _place(router, _key("a", 2000, anchor=31), 1)
    await router.finish_request_by_id(1)
    owner = router._owners["a"]
    await _place(router, _key("a", 2500, anchor=31), 2)
    await router.finish_request_by_id(2, False)
    assert router._owners["a"] is owner
    assert router._anchor_refs[31] == 1
    # A failure that lands after a later turn was placed leaves that turn's owner.
    await _place(router, _key("a", 2600, anchor=31), 3)
    await _place(router, _key("a", 2700, anchor=31), 4)
    await router.finish_request_by_id(3, False)
    assert router._owners["a"].ctx_request_id == 4
    # A successful finish keeps the turn as the owner.
    await router.finish_request_by_id(4)
    assert router._owners["a"].ctx_request_id == 4


@pytest.mark.asyncio
async def test_new_units_go_to_the_least_backlogged_server():
    router = _router(spill=SPILL)
    first, _ = await _place(router, _key("a", 5000), 1)
    second, _ = await _place(router, _key("b", 10), 2)
    assert second != first


@pytest.mark.asyncio
async def test_no_hint_without_a_known_endpoint():
    router = _router(spill=SPILL)
    home = await _load_home(router)
    router._server_info[home] = {}
    _, info = await _place(router, _key("a", 700), 4)
    assert "prefix_source" not in info
    assert router._balanced_stats["prefix_source_no_endpoint"] == 1


@pytest.mark.asyncio
async def test_subagent_conversations_keep_their_own_owner():
    router = _router(spill=SPILL)
    home = await _load_home(router)
    other = next(s for s in SERVERS if s != home)
    await _place(router, _key("a", 700, cid="a::sub1"), 4)
    _, info = await _place(router, _key("a", 900, cid="a::sub1"), 5)
    # sub1's first turn ran on the new home, so its second turn needs no hint.
    assert router._owners["a::sub1"].server == other
    assert "prefix_source" not in info


# ── size class ──

SIZE_CLASS = {"theta_tokens": 1000, "c_min_tokens": 64}


@pytest.mark.asyncio
async def test_size_class_labels_and_priorities():
    router = _router(size_class=SIZE_CLASS)
    _, info = await _place(router, _key("a", 2000, anchor=11), 1)
    assert info["ctx_priority"] == 0.0  # new, long, prefix unseen
    _, info = await _place(router, _key("a", 2500, anchor=11), 2)
    assert info["ctx_priority"] == 1.0  # 500 new tokens
    _, info = await _place(router, _key("a", 5000, anchor=11), 3)
    assert info["ctx_priority"] == 1.0  # long but its prefix is known
    _, info = await _place(router, _key("b", 5000, anchor=11), 4)
    assert info["ctx_priority"] == 1.0  # another conversation shares the prefix
    _, info = await _place(router, _key("c", 4000, anchor=12), 5)
    assert info["ctx_priority"] == 0.0
    _, info = await _place(router, _key("d", 4000, anchor=None), 6)
    assert info["ctx_priority"] == 1.0  # shorter than c_min: never cold
    assert router._balanced_stats["cold"] == 2


@pytest.mark.asyncio
async def test_size_class_alone_keeps_todays_placement():
    plain = _router()
    labelled = _router(size_class=SIZE_CLASS)
    keys = [("a", 10), ("b", 20), ("c", 30), ("a", 40), ("d", 50), ("b", 60)]
    for req_id, (rid, weight) in enumerate(keys, 1):
        plain_server, _, _ = await plain.get_next_server_by_key(rid, req_id=req_id)
        server, info = await _place(labelled, _key(rid, weight, anchor=req_id), req_id)
        assert server == plain_server
        assert "prefix_source" not in info
        if req_id % 2 == 0:
            await plain.finish_request_by_id(req_id - 1)
            await labelled.finish_request_by_id(req_id - 1)


def test_anchor_identifies_the_first_c_min_tokens():
    router = _router(size_class={"theta_tokens": 1000, "c_min_tokens": 16})
    tpb = router._tokens_per_block
    width = 16 * ConversationRouter.CHAR_PER_TOKEN
    need = -(-width // tpb) * tpb + 1
    base = "x" * need

    def anchor(text):
        request = _request("c", text)
        return router._size_class_anchor(request, router._extract_text(request))

    assert anchor(base) is not None
    assert anchor(base) == anchor(base + " more text")
    assert anchor(base) != anchor("y" + base[1:])
    assert anchor(base[:-1]) is None


@pytest.mark.asyncio
async def test_direct_path_places_and_releases():
    router = _router(spill=SPILL, size_class=SIZE_CLASS)
    request = _request("conv-1", "hello world " * 200)
    key = router.routing_key(request)
    assert key["rid"] == "conv-1" and key["cid"] == "conv-1"
    assert key["w"] == max(len(router._extract_text(request)) // 5, 1)
    server, info = await router.get_next_server(request, req_id=42)
    assert "ctx_priority" in info
    assert router._owners["conv-1"].ctx_request_id == 42
    assert router._backlog_tokens[server] > 0
    await router.finish_request(request)
    assert router._backlog_tokens[server] == 0
    # A failed in-process request does not become the conversation's owner.
    await router.get_next_server(request, req_id=43)
    await router.finish_request(request, success=False)
    assert router._owners["conv-1"].ctx_request_id == 42


# ── prefix-source header ──


def _ctx_request(prefix_source):
    request = _request("conv-1", "hi")
    request.disaggregated_params.disagg_request_id = 7
    request.disaggregated_params.prefix_source = prefix_source
    return request


HINT = {
    "owner_ctx_endpoint": "tcp://ctx0:5555",
    "owner_dp_rank": None,
    "owner_ctx_request_id": 3,
    "num_tokens": 600,
}


def test_prefix_source_header_round_trip():
    request = _ctx_request(HINT)
    headers = build_prefix_source_headers("key", request, ServerRole.CONTEXT)
    assert set(headers) == {PREFIX_SOURCE_HEADER, PREFIX_SOURCE_AUTH_HEADER}
    assert validate_prefix_source("key", request, ServerRole.CONTEXT, headers) == HINT
    # Role inferred from the request type.
    assert validate_prefix_source("key", request, None, headers) == HINT
    # The hint never reaches the request body.
    assert "prefix_source" not in request.disaggregated_params.model_dump()


def test_prefix_source_header_is_authenticated():
    request = _ctx_request(HINT)
    headers = build_prefix_source_headers("key", request, ServerRole.CONTEXT)
    with pytest.raises(ValueError):
        validate_prefix_source("other-key", request, ServerRole.CONTEXT, headers)
    forged = dict(headers)
    forged[PREFIX_SOURCE_HEADER] = forged[PREFIX_SOURCE_HEADER].replace("ctx0", "evil")
    with pytest.raises(ValueError):
        validate_prefix_source("key", request, ServerRole.CONTEXT, forged)
    request.disaggregated_params.disagg_request_id = 8  # a retry re-signs
    with pytest.raises(ValueError):
        validate_prefix_source("key", request, ServerRole.CONTEXT, headers)
    with pytest.raises(ValueError):
        build_prefix_source_headers(None, request, ServerRole.CONTEXT)


def test_prefix_source_header_absent_cases():
    request = _ctx_request(None)
    assert build_prefix_source_headers("key", request, ServerRole.CONTEXT) == {}
    assert build_prefix_source_headers("key", _ctx_request(HINT), ServerRole.GENERATION) == {}
    assert validate_prefix_source("key", request, ServerRole.CONTEXT, {}) is None
    assert validate_prefix_source("key", request, ServerRole.GENERATION, {"x": "y"}) is None


# ── plumbing ──


def test_coordinator_forwards_the_hints():
    from tensorrt_llm.serve.disagg_coordinator import DisaggCoordinatorService

    info = {"server_info": {"x": 1}, "ctx_priority": 0.0, "prefix_source": HINT}
    compact = DisaggCoordinatorService._compact_route_info(info)
    assert compact == {"ctx_priority": 0.0, "prefix_source": HINT}
    assert DisaggCoordinatorService._compact_route_info({"server_info": {}}) == {}


def test_service_applies_hints_to_the_context_leg_only():
    from tensorrt_llm.serve.openai_disagg_service import OpenAIDisaggregatedService

    request = _request("conv-1", "hi")
    ctx_req = request.model_copy(
        update={"disaggregated_params": DisaggregatedParams(request_type="context_only")}
    )
    OpenAIDisaggregatedService._apply_ctx_route_info(
        ctx_req, {"ctx_priority": 0.0, "prefix_source": HINT}
    )
    assert ctx_req.priority == 0.0
    assert ctx_req.disaggregated_params.prefix_source == HINT
    assert request.priority is None
    assert request.disaggregated_params.prefix_source is None
    OpenAIDisaggregatedService._apply_ctx_route_info(ctx_req, None)
    assert ctx_req.priority == 0.0


def test_scheduling_params_default_has_no_prefix_source():
    from tensorrt_llm.scheduling_params import SchedulingParams

    assert SchedulingParams().prefix_source is None
    assert SchedulingParams(prefix_source=HINT).prefix_source == HINT


@pytest.mark.asyncio
async def test_balanced_key_requires_a_request_id():
    router = _router(spill=SPILL)
    with pytest.raises(ValueError, match="request ID"):
        await router.get_next_server_by_key(_key("a", 10), req_id=None)
    with pytest.raises(ValueError, match="neither spill nor size_class"):
        await _router().get_next_server_by_key(_key("a", 10), req_id=1)
