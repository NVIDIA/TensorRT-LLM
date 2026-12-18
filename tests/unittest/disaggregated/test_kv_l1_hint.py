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
"""The frontend side of the cross-worker shared L1 (TRTLLM_KV_L1_GLOBAL).

Prompt block hashing, the rank-tagged index, donor hints, and how they travel (router, coordinator, disaggregated
service, ctx server, internal auth).

The index and hinting are pure Python; the router / service / auth tests import the serving stack and are skipped
where it is not installed.
"""

import asyncio
from types import SimpleNamespace

import pytest

from tensorrt_llm.serve.kv_l1_index import GlobalL1Index, KvL1Hinter, PromptBlocks, prompt_blocks

pytestmark = pytest.mark.cpu_only

EP = [
    "tcp://10.0.0.1:41001",
    "tcp://10.0.0.1:41002",
    "tcp://10.0.0.1:41003",
    "tcp://10.0.0.1:41004",
]


def chat(*contents, roles=None, tools=None, salt=None, model="m"):
    roles = roles or ["user" if i % 2 == 0 else "assistant" for i in range(len(contents))]
    return SimpleNamespace(
        model=model,
        cache_salt=salt,
        tools=tools,
        messages=[{"role": r, "content": c} for r, c in zip(roles, contents)],
        prompt_token_ids=None,
    )


def tokens_request(ids, salt=None):
    return SimpleNamespace(model="m", cache_salt=salt, prompt=list(ids), prompt_token_ids=None)


def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


# ---- hashing ----


def test_a_conversation_turn_extends_the_previous_turns_chain():
    turn1 = chat("x" * 1000, "y" * 700)
    turn2 = chat("x" * 1000, "y" * 700, "z" * 900)
    b1, b2 = prompt_blocks(turn1), prompt_blocks(turn2)
    assert b1.tokens_per_block == 32.0, "128-byte text blocks at 4 bytes per token"
    assert len(b1.hashes) >= 13 and common_prefix(b1.hashes, b2.hashes) == len(b1.hashes)
    other = prompt_blocks(chat("x" * 999 + "q", "y" * 700))
    assert common_prefix(b1.hashes, other.hashes) == 7, "diverges in the 8th 128-byte block"
    assert prompt_blocks(chat("x" * 1000, tools=[{"name": "t"}])).hashes[0] != b1.hashes[0]
    assert prompt_blocks(chat("x" * 1000, salt="s")).hashes[0] != b1.hashes[0]
    assert all(0 <= h < 1 << 63 for h in b2.hashes), "fits msgpack / JSON as a signed 64-bit int"


def test_token_prompts_hash_whole_blocks_without_the_last_token():
    ids = list(range(1000, 1000 + 4 * 32 + 1))
    blocks = prompt_blocks(tokens_request(ids), tokens_per_block=32)
    assert blocks.tokens_per_block == 32 and len(blocks.hashes) == 4
    assert len(prompt_blocks(tokens_request(ids[:-1])).hashes) == 3
    chat_ids = SimpleNamespace(
        model="m", cache_salt=None, prompt_token_ids=ids, messages=[{"content": "x"}]
    )
    assert prompt_blocks(chat_ids).hashes == blocks.hashes, "token ids win over the text"
    assert prompt_blocks(tokens_request(ids, salt="a")).hashes != blocks.hashes


# ---- the index ----


def test_index_finds_the_longest_other_worker_and_the_targets_own_prefix():
    index = GlobalL1Index(capacity_blocks=100)
    for worker in ("w0", "w1", "w2"):
        index.set_endpoints(worker, EP)
    chain = list(range(1, 21))
    index.record("w1", 2, chain[:15])
    index.record("w2", 0, chain[:8])
    index.record("w0", 1, chain[:5])
    assert index.match(chain, "w0") == (("w1", 2), 15, 5)
    assert index.match(chain, "w1") == (("w2", 0), 8, 15)
    assert index.match([99] + chain, "w0") == (None, 0, 0)
    assert index.endpoint("w1", 2) == EP[2] and index.endpoint("w1", 9) is None
    index.set_endpoints("w1", None)
    assert index.match(chain, "w0")[0] == ("w2", 0), "a worker without endpoints is never a donor"


def test_index_ages_out_by_lru_and_forgets_a_worker_that_left():
    index = GlobalL1Index(capacity_blocks=10)
    index.set_endpoints("w1", EP)
    index.set_endpoints("w2", EP)
    index.record("w1", 0, range(1, 11))
    index.record("w1", 0, [1, 2])  # touched: the most recent
    index.record("w1", 0, range(100, 105))  # evicts 3..7
    assert index.evicted == 5
    assert index.match([1, 2, 3], "w9") == (("w1", 0), 2, 0)
    index.record("w2", 3, [1, 2, 3])
    index.drop_worker("w1")
    assert index.match([1, 2, 3], "w9") == (("w2", 3), 3, 0)
    index.set_endpoints("w3", EP)
    index.record("w3", 1, [1])  # reuses the freed holder bit
    assert index.match([1], "w9")[1] == 1 and "3 workers" not in index.describe()


# ---- hints ----


def make_hinter(**kwargs):
    values = dict(capacity_tokens=1 << 20, min_tokens=64, report_s=0)
    values.update(kwargs)
    hinter = KvL1Hinter(**values)
    for worker in ("w0", "w1"):
        hinter.set_endpoints(worker, EP)
    return hinter


def test_hint_names_the_donor_after_its_placement_is_noted():
    hinter = make_hinter(min_tokens=128)
    turn1 = hinter.blocks(chat("a" * 2000))
    assert hinter.hint(7, "w1", turn1) is None, "nothing indexed yet"
    assert hinter.note(7, "w1", 3)
    turn2 = hinter.blocks(chat("a" * 2000, "b" * 300))
    hint = hinter.hint(8, "w0", turn2)
    assert hint == {"ep": EP[3], "t": 15 * 32, "w": "w1", "r": 3}
    assert hinter.hint(9, "w1", turn2) is None, (
        "only the chosen worker holds it: no donor elsewhere"
    )
    assert hinter.note(8, "w0", 0)
    assert hinter.hint(10, "w1", turn2) is None, (
        "w0 holds 3 blocks (96 tokens) more than w1: below the minimum"
    )
    line = hinter.stats.line(hinter.index)
    assert (
        "hinted 1" in line and "skipped [below_own 1, no_donor 2]" in line and "recorded 2" in line
    )


def test_no_hint_for_a_worker_that_does_not_publish_endpoints_and_donors_rotate():
    hinter = make_hinter()
    blocks = hinter.blocks(chat("a" * 3000))
    hinter.hint(1, "w1", blocks)
    hinter.note(1, "w1", 0)
    hinter.hint(2, "w0", blocks)
    hinter.note(2, "w0", 2)
    assert hinter.hint(3, "w9", blocks) is None, (
        "w9 never asked for hints: an older worker would reject one"
    )
    assert hinter.stats.counts["skip_target_off"] == 1
    hinter.set_endpoints("w2", EP)
    donors = {hinter.hint(i, "w2", blocks)["r"] for i in range(4, 8)}
    assert donors == {0, 2}, "equally deep holders take turns"


def test_hint_thresholds_and_pending_bounds():
    hinter = make_hinter(min_tokens=10_000, pending=2)
    blocks = hinter.blocks(chat("a" * 4000))
    hinter.hint(1, "w1", blocks)
    hinter.note(1, "w1", 0)
    assert hinter.hint(2, "w0", blocks) is None, "below the minimum gain"
    assert hinter.hint(3, "w0", PromptBlocks([], 32)) is None
    hinter.hint(4, "w0", blocks)
    hinter.hint(5, "w0", blocks)
    assert not hinter.note(2, "w0", 0), "only the newest `pending` placements wait for their rank"
    assert not hinter.note(5, "w0", None) and not hinter.note(5, "w0", 0), "no rank: dropped, once"
    assert hinter.note(4, "w0", 1)
    assert hinter.stats.counts["unknown"] == 2 and hinter.stats.counts["no_rank"] == 1
    raw = KvL1Hinter.to_key(blocks)
    assert KvL1Hinter.from_key(raw).hashes == blocks.hashes and KvL1Hinter.from_key("x") is None


# ---- how hints travel (serving stack) ----


def _serving_stack():
    pytest.importorskip("aiohttp")
    pytest.importorskip("fastapi")
    from tensorrt_llm.serve import router

    return router


def test_router_places_by_load_and_adds_the_hint():
    router = _serving_stack()
    from tensorrt_llm.llmapi.disagg_utils import RouterConfig, ServerRole
    from tensorrt_llm.serve.openai_protocol import CompletionRequest

    config = RouterConfig(
        type="load_balancing_kv_l1", args={"kv_l1_min_tokens": 32, "kv_l1_report_s": 0}
    )
    config.server_role = ServerRole.CONTEXT
    r = router.create_router(config, ["w0", "w1"])
    assert isinstance(r, router.KvL1HintLoadBalancingRouter)
    r._kv_l1.set_endpoints("w0", EP)
    r._kv_l1.set_endpoints("w1", EP)
    ids = list(range(1, 32 * 10 + 2))
    request = CompletionRequest(model="m", prompt=ids)

    async def run():
        key = r.routing_key(request)
        assert "num_tokens" in key and len(key["kv_l1"][0]) == 10
        server, info, _ = await r.get_next_server_by_key(key, req_id=11)
        assert "kv_l1_hint" not in info
        await r.note_ctx_placement(11, server, 2)
        other, info, _ = await r.get_next_server_by_key(key, req_id=12)
        assert other != server, "load balancing: the second request goes to the idle worker"
        assert info["kv_l1_hint"] == {"ep": EP[2], "t": 320, "w": server, "r": 2}
        await r.finish_request_by_id(11)
        await r.finish_request_by_id(12)

    asyncio.run(run())


def test_fleet_workers_report_the_rank_to_the_coordinator_only_for_a_hinting_router():
    router = _serving_stack()
    from tensorrt_llm.llmapi.disagg_utils import ServerRole

    posted = []

    async def run(local):
        delegating = router.CoordinatorDelegatingRouter("http://coordinator:1", local, "context")

        async def capture(payload):
            posted.append(payload)
            delegating._kv_l1_notes_in_flight -= 1

        delegating._post_kv_l1_note = capture
        await delegating.note_ctx_placement(41, "w0", 3)
        await asyncio.gather(*delegating._kv_l1_note_tasks)

    asyncio.run(run(router.KvL1HintLoadBalancingRouter(ServerRole.CONTEXT, ["w0"])))
    assert posted == [{"role": "context", "req_id": 41, "server": "w0", "rank": 3}]
    asyncio.run(run(router.LoadBalancingRouter(ServerRole.CONTEXT, ["w0"])))
    assert len(posted) == 1, "a plain load-balancing router keeps no index: nothing to report"


def test_coordinator_keeps_the_hint_in_the_compact_route_info():
    _serving_stack()
    from tensorrt_llm.serve.disagg_coordinator import DisaggCoordinatorService

    info = {"kv_l1_hint": {"ep": EP[0], "t": 64}, "server_info": {"x": 1}, "match_length": 0}
    compact = DisaggCoordinatorService._compact_route_info(info)
    assert compact["kv_l1_hint"] == info["kv_l1_hint"] and "server_info" not in compact


def test_service_attaches_the_hint_and_ctx_server_reads_it_only_for_context_only():
    _serving_stack()
    from tensorrt_llm.serve.openai_disagg_service import OpenAIDisaggregatedService
    from tensorrt_llm.serve.openai_protocol import CompletionRequest, DisaggregatedParams
    from tensorrt_llm.serve.openai_server import OpenAIServer

    ctx_req = CompletionRequest(
        model="m",
        prompt=[1, 2, 3],
        disaggregated_params=DisaggregatedParams(request_type="context_only"),
    )
    OpenAIDisaggregatedService._attach_kv_l1_hint(ctx_req, {"kv_l1_hint": {"ep": EP[1], "t": 64}})
    body = ctx_req.model_dump(mode="json", exclude_unset=True)
    assert body["disaggregated_params"]["kv_l1_hint"] == {"ep": EP[1], "t": 64}
    assert OpenAIServer._kv_l1_hint(ctx_req) == {"ep": EP[1], "t": 64}
    ctx_req.disaggregated_params.request_type = "generation_only"
    assert OpenAIServer._kv_l1_hint(ctx_req) is None
    OpenAIDisaggregatedService._attach_kv_l1_hint(ctx_req, {})  # no hint: nothing changes


def test_internal_auth_signs_the_hint_only_when_present():
    _serving_stack()
    from tensorrt_llm.serve import disagg_auth
    from tensorrt_llm.serve.openai_protocol import CompletionRequest, DisaggregatedParams

    plain = CompletionRequest(
        model="m",
        prompt=[1],
        disaggregated_params=DisaggregatedParams(
            request_type="context_only", ctx_info_endpoint="x"
        ),
    )
    before = disagg_auth._auth_payload(plain)
    hinted = plain.model_copy(deep=True)
    hinted.disaggregated_params.kv_l1_hint = {"ep": EP[0], "t": 64}
    assert disagg_auth._auth_payload(plain) == before, (
        "unchanged without a hint (mixed versions agree)"
    )
    assert disagg_auth._auth_payload(hinted) != before
    only_hint = CompletionRequest(
        model="m",
        prompt=[1],
        disaggregated_params=DisaggregatedParams(
            request_type="context_only", kv_l1_hint={"ep": EP[0], "t": 1}
        ),
    )
    assert disagg_auth.request_requires_internal_disagg_auth(only_hint)
    headers = disagg_auth.build_internal_disagg_auth_headers("key", only_hint)
    disagg_auth.validate_internal_disagg_request("key", only_hint, headers)
    only_hint.disaggregated_params.kv_l1_hint = {"ep": "tcp://evil:1", "t": 1}
    with pytest.raises(ValueError, match="Invalid internal"):
        disagg_auth.validate_internal_disagg_request("key", only_hint, headers)
