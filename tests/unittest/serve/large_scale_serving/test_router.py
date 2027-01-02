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
"""Tests for conversation routing in the gateway.

The routing decision has no network in it, so it is tested directly rather than
through a live proxy. Every payload here is shaped after traffic captured from
Codex and n3 against this deployment rather than invented -- the nested
`client_metadata.session_id` in particular is the reason a scan of top-level
body keys concludes that chat completions carries no conversation identity.
"""

import argparse
import asyncio
import json
import os
import shutil
import sys
import tempfile
import textwrap
import threading
import time
import types
import unittest
from unittest import mock

_PARENT = os.path.abspath(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        "..",
        "..",
        "..",
        "examples",
        "serve",
        "large_scale_serving",
    )
)
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

import gateway  # noqa: E402


def headers(**kwargs):
    return [(name.replace("_", "-"), value) for name, value in kwargs.items()]


def body(payload):
    return json.dumps(payload).encode()


def tally(values):
    counts = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


class ConversationKey(unittest.TestCase):
    def test_responses_uses_prompt_cache_key(self):
        key = gateway.conversation_key(
            headers(content_type="application/json"),
            body(
                {
                    "model": "glm",
                    "prompt_cache_key": "01a074ca-1d86-7870-ba89-416001960f00",
                    "input": "hello",
                }
            ),
        )
        self.assertEqual(key, "prompt_cache_key:01a074ca-1d86-7870-ba89-416001960f00")

    def test_chat_completions_uses_nested_session_id(self):
        key = gateway.conversation_key(
            headers(content_type="application/json"),
            body(
                {
                    "model": "glm",
                    "messages": [{"role": "user", "content": "hi"}],
                    "client_metadata": {
                        "session_id": "01a06b54-b709-70e1-9139-7b14562f9792",
                        "thread_id": "01a06b54-b709-70e1-9139-7b14562f9792",
                        "turn_id": "01a06b54-b8ee-7132-a476-d2a6e2000000",
                    },
                }
            ),
        )
        self.assertEqual(key, "client_metadata.session_id:01a06b54-b709-70e1-9139-7b14562f9792")

    def test_turn_id_is_never_the_key(self):
        """turn_id changes every turn; pinning on it would defeat the point."""
        payload = {
            "messages": [{"role": "user", "content": "hi"}],
            "client_metadata": {"session_id": "S", "turn_id": "T1"},
        }
        first = gateway.conversation_key(headers(), body(payload))
        payload["client_metadata"]["turn_id"] = "T2"
        payload["messages"].append({"role": "assistant", "content": "there"})
        self.assertEqual(first, gateway.conversation_key(headers(), body(payload)))

    def test_header_wins_over_body(self):
        key = gateway.conversation_key(
            headers(x_conversation_id="explicit"),
            body({"prompt_cache_key": "ignored"}),
        )
        self.assertEqual(key, "hdr:explicit")

    def test_prefix_hash_is_stable_as_the_conversation_grows(self):
        payload = {
            "messages": [
                {"role": "system", "content": "You are a kernel engineer."},
                {"role": "user", "content": "Optimise problem 90794."},
            ]
        }
        first = gateway.conversation_key(headers(), body(payload))
        self.assertTrue(first.startswith("prefix:"))
        for turn in range(5):
            payload["messages"].append({"role": "assistant", "content": "turn %d" % turn})
            payload["messages"].append({"role": "user", "content": "next %d" % turn})
            self.assertEqual(first, gateway.conversation_key(headers(), body(payload)))

    def test_prefix_hash_separates_different_openings(self):
        def key_for(opening):
            return gateway.conversation_key(
                headers(),
                body(
                    {
                        "messages": [
                            {"role": "system", "content": "same prompt"},
                            {"role": "user", "content": opening},
                        ]
                    }
                ),
            )

        self.assertNotEqual(key_for("problem 90794"), key_for("problem 90795"))

    def test_instructions_participate_in_the_prefix(self):
        """Responses puts the system prompt in `instructions`, not in the input."""

        def key_for(instructions):
            return gateway.conversation_key(
                headers(), body({"instructions": instructions, "input": "same opening"})
            )

        self.assertNotEqual(key_for("be terse"), key_for("be verbose"))

    def test_malformed_bodies_do_not_raise(self):
        for payload in (
            b"not json",
            b"",
            None,
            b"[1,2,3]",
            b'"a string"',
            body({"model": "glm"}),
            body({"messages": []}),
        ):
            self.assertIsNone(gateway.conversation_key(headers(), payload))

    def test_blank_header_falls_through_to_the_body(self):
        key = gateway.conversation_key(
            headers(x_conversation_id="   "), body({"prompt_cache_key": "real"})
        )
        self.assertEqual(key, "prompt_cache_key:real")


class LogRendering(unittest.TestCase):
    """The log line has to tell two conversations apart, which is the whole job."""

    def test_two_keys_from_one_client_do_not_render_identically(self):
        prefix = "client_metadata.session_id:"
        first = gateway.short_convo(prefix + "01a06b54-b709-70e1-9139-7b14562f9792")
        second = gateway.short_convo(prefix + "01a06b54-b709-70e1-9139-000000000000")
        self.assertNotEqual(first, second)

    def test_short_keys_are_left_alone(self):
        self.assertEqual("hdr:abc", gateway.short_convo("hdr:abc"))

    def test_none_renders_as_a_dash(self):
        self.assertEqual("-", gateway.short_convo(None))

    def test_the_source_survives_shortening(self):
        rendered = gateway.short_convo("client_metadata.session_id:" + "x" * 40)
        self.assertTrue(rendered.startswith("client_metadata."))


class Routing(unittest.TestCase):
    def setUp(self):
        self.router = gateway.Router(ttl=1800, capacity=100)

    def test_same_conversation_returns_to_the_same_backend(self):
        loads = {"a": (0, 0), "b": (0, 0)}
        first = self.router.route("convo:1", loads, {"a", "b"})
        for _ in range(10):
            self.assertEqual(first, self.router.route("convo:1", loads, {"a", "b"}))
        self.assertEqual(self.router.hits, 10)

    def test_new_conversations_spread_evenly(self):
        placed = []
        for index in range(6):
            counts = self.router.counts({"a": None, "b": None, "c": None})
            loads = {job: (counts[job], 0) for job in ("a", "b", "c")}
            placed.append(self.router.route("convo:%d" % index, loads, {"a", "b", "c"}))
        self.assertEqual(sorted(tally(placed).values()), [2, 2, 2])

    def test_a_dead_backend_rehomes_rather_than_failing(self):
        first = self.router.route("convo:1", {"a": (0, 0), "b": (0, 0)}, {"a", "b"})
        survivor = "b" if first == "a" else "a"
        self.assertEqual(survivor, self.router.route("convo:1", {survivor: (0, 0)}, {survivor}))
        self.assertEqual(self.router.rehomed, 1)

    def test_a_pin_survives_its_backend_leaving_the_accepting_set(self):
        """Draining must not evict conversations that are already running."""
        self.assertEqual("a", self.router.route("convo:1", {"a": (0, 0)}, {"a"}))
        # `a` now drains: still serving, no longer accepting.
        self.assertEqual("a", self.router.route("convo:1", {"b": (0, 0)}, {"a", "b"}))
        # A new conversation goes to the one that is accepting.
        self.assertEqual("b", self.router.route("convo:2", {"b": (0, 0)}, {"a", "b"}))

    def test_no_backend_returns_none(self):
        self.assertIsNone(self.router.route("convo:1", {}, set()))
        self.assertIsNone(self.router.route(None, {}, set()))

    def test_pinned_conversation_with_nothing_accepting_still_gets_its_backend(self):
        """Every backend draining: an in-flight conversation must not 503."""
        self.assertEqual("a", self.router.route("convo:1", {"a": (0, 0)}, {"a"}))
        self.assertEqual("a", self.router.route("convo:1", {}, {"a"}))

    def test_a_conversation_moves_off_a_backend_about_to_end(self):
        """Pins held a draining backend's conversations to the reclaim (observed hs0, 10-14).

        An agent session outlasts any drain, so the drain never emptied: 128
        requests in flight when it began, 115 cut off at the reclaim 26 minutes
        later.
        """
        self.assertEqual("a", self.router.route("convo:1", {"a": (0, 0)}, {"a", "b"}))
        # `a` is ending: still serving, no longer accepting, and too close to
        # its end to see another request through.
        self.assertEqual(
            "b", self.router.route("convo:1", {"b": (0, 0)}, {"a", "b"}, expiring={"a"})
        )
        self.assertEqual((1, 0), (self.router.relocated, self.router.rehomed))
        # The move is a pin like any other.
        self.assertEqual(
            "b", self.router.route("convo:1", {"b": (0, 0)}, {"a", "b"}, expiring={"a"})
        )
        self.assertEqual(1, self.router.relocated)

    def test_an_ending_backend_keeps_its_pins_when_nothing_else_can_take_them(self):
        """Moving needs somewhere to go; with nowhere, the backend it has is the best bet."""
        self.assertEqual("a", self.router.route("convo:1", {"a": (0, 0)}, {"a"}))
        self.assertEqual("a", self.router.route("convo:1", {}, {"a"}, expiring={"a"}))
        # The accepting set's last resort can offer the ending backend itself.
        self.assertEqual("a", self.router.route("convo:1", {"a": (0, 0)}, {"a"}, expiring={"a"}))
        self.assertEqual(0, self.router.relocated)

    def test_a_conversation_never_moves_onto_another_ending_backend(self):
        """That would buy a cold prefill and the same cut-off."""
        self.assertEqual("a", self.router.route("convo:1", {"a": (0, 0)}, {"a", "b"}))
        self.assertEqual(
            "a", self.router.route("convo:1", {"b": (0, 0)}, {"a", "b"}, expiring={"a", "b"})
        )
        self.assertEqual(0, self.router.relocated)

    def test_another_backend_ending_leaves_the_pin_alone(self):
        self.assertEqual("a", self.router.route("convo:1", {"a": (0, 0)}, {"a", "b"}))
        self.assertEqual(
            "a", self.router.route("convo:1", {"b": (0, 0)}, {"a", "b"}, expiring={"b"})
        )
        self.assertEqual(0, self.router.relocated)

    def test_unidentified_requests_balance_without_pinning(self):
        self.assertEqual("b", self.router.route(None, {"a": (0, 5), "b": (0, 0)}, {"a", "b"}))
        self.assertEqual(0, len(self.router.pins))

    def test_conversation_count_outranks_inflight(self):
        """An idle agent still occupies a backend, and must still count."""
        self.assertEqual("b", self.router.route("new", {"a": (5, 0), "b": (1, 9)}, {"a", "b"}))

    def test_pins_expire(self):
        self.router.route("convo:1", {"a": (0, 0)}, {"a"}, now=1000)
        self.router.route("convo:2", {"a": (0, 0)}, {"a"}, now=1000 + 1801)
        self.assertNotIn("convo:1", self.router.pins)

    def test_activity_postpones_expiry(self):
        self.router.route("convo:1", {"a": (0, 0)}, {"a"}, now=1000)
        for step in range(1, 6):
            self.router.route("convo:1", {"a": (0, 0)}, {"a"}, now=1000 + step * 1000)
        self.assertIn("convo:1", self.router.pins)

    def test_capacity_drops_the_least_recently_used(self):
        router = gateway.Router(ttl=1800, capacity=3)
        for index in range(5):
            router.route("convo:%d" % index, {"a": (0, 0)}, {"a"})
        self.assertEqual(3, len(router.pins))
        self.assertNotIn("convo:0", router.pins)
        self.assertIn("convo:4", router.pins)


class PacedHandover(unittest.TestCase):
    """--handover-move-rate: conversations leave a backend being replaced a few at a time.

    At --request-margin every conversation pinned to a relay predecessor moved
    in the same minute (observed 10-19 22:00Z: ~170 long-context sessions, p50 268k tokens),
    and each one's cold prefill queued on the successor: TTFT reached 15 min.
    """

    T0 = 1_000_000.0

    def setUp(self):
        # 6 per minute: one move per 10 s.
        self.router = gateway.Router(ttl=1e9, capacity=100, move_rate=6.0)

    def pin(self, key, job_id):
        self.router._set_pin(key, job_id, self.T0)

    def route(self, key, at, accepting=("b",), serving=("a", "b"), retiring=("a",), **kw):
        loads = {j: (0, 0) for j in accepting}
        return self.router.route(
            key, loads, set(serving), now=self.T0 + at, retiring=set(retiring), **kw
        )

    def test_a_conversation_leaves_a_retiring_backend_once_the_rate_allows(self):
        self.pin("convo:1", "a")
        # The bucket starts empty: the first move waits one interval.
        self.assertEqual("a", self.route("convo:1", 0))
        self.assertEqual("b", self.route("convo:1", 10))
        self.assertEqual((1, 0), (self.router.paced, self.router.relocated))
        # The move is a pin like any other.
        self.assertEqual("b", self.route("convo:1", 11))
        self.assertEqual(1, self.router.paced)

    def test_moves_are_spread_at_the_rate(self):
        for n in range(3):
            self.pin("convo:%d" % n, "a")
        self.route("convo:0", 0)  # starts the clock
        # One move per 10 s, to whichever conversation asks first.
        self.assertEqual(["b", "a", "a"], [self.route("convo:%d" % n, 10) for n in range(3)])
        self.assertEqual(["b", "a"], [self.route("convo:%d" % n, 20) for n in (1, 2)])
        self.assertEqual("b", self.route("convo:2", 30))
        self.assertEqual(3, self.router.paced)

    def test_no_move_is_spent_without_somewhere_to_go(self):
        self.pin("convo:1", "a")
        self.pin("convo:2", "a")
        self.route("convo:1", 0)
        # Nothing else accepting: it stays, and the move is not used up.
        self.assertEqual("a", self.route("convo:1", 10, accepting=()))
        self.assertEqual("b", self.route("convo:2", 10))
        self.assertEqual(1, self.router.paced)

    def test_never_onto_another_retiring_backend(self):
        self.pin("convo:1", "a")
        self.route("convo:1", 0)
        self.assertEqual("a", self.route("convo:1", 60, retiring=("a", "b")))
        self.assertEqual(0, self.router.paced)

    def test_never_onto_an_ending_backend(self):
        self.pin("convo:1", "a")
        self.route("convo:1", 0)
        self.assertEqual("a", self.route("convo:1", 60, expiring={"b"}))
        self.assertEqual(0, self.router.paced)

    def test_a_backend_not_being_replaced_keeps_its_pins(self):
        self.pin("convo:1", "a")
        self.route("convo:1", 0, retiring=())
        self.assertEqual("a", self.route("convo:1", 60, retiring=()))
        self.assertEqual(0, self.router.paced)

    def test_rate_zero_leaves_everything_to_the_margin(self):
        self.router.move_rate = 0.0
        self.pin("convo:1", "a")
        self.route("convo:1", 0)
        self.assertEqual("a", self.route("convo:1", 600))
        self.assertEqual(0, self.router.paced)
        # The margin still moves it, as before.
        self.assertEqual("b", self.route("convo:1", 601, expiring={"a"}))
        self.assertEqual((0, 1), (self.router.paced, self.router.relocated))

    def test_the_margin_moves_a_conversation_whatever_the_bucket_holds(self):
        self.pin("convo:1", "a")
        self.assertEqual("b", self.route("convo:1", 0, expiring={"a"}))
        self.assertEqual((0, 1), (self.router.paced, self.router.relocated))

    @staticmethod
    def route_control(payload, lead_time=3300):
        """One POST to /_gateway/route on a bare fleet; returns (code, reply, fleet)."""
        args = argparse.Namespace(
            new_conversation_margin=1800,
            sticky_ttl=1800,
            sticky_capacity=100,
            users="/nonexistent",
            fleet_dir=tempfile.mkdtemp(),
            stale_after=30,
            route_policy="least_conversations",
            router_state=None,
            key_sources=None,
            no_relay=True,
            route_by_conversation=True,
            lead_time=lead_time,
            handover_move_rate=6.0,
        )
        fleet = gateway.Fleet(args)
        body = json.dumps(payload).encode()
        headers = [("content-length", str(len(body)))]
        handler = types.SimpleNamespace(fleet=fleet)

        async def call():
            reader = asyncio.StreamReader()
            reader.feed_data(body)
            reader.feed_eof()
            return await gateway.Gateway.control(handler, "/_gateway/route", b"", reader, headers)

        code, reply = asyncio.run(call())
        return code, reply, fleet

    def test_move_rate_and_lead_time_change_live(self):
        code, reply, fleet = self.route_control({"move_rate": 8, "lead_time": 4500})
        self.assertEqual(200, code)
        self.assertEqual({"move_rate": 8.0, "lead_time": 4500}, reply["changed"])
        self.assertEqual(8.0, fleet.router.move_rate)
        self.assertEqual(4500, fleet.args.lead_time)

    def test_bad_values_are_refused(self):
        for payload in (
            {"move_rate": -1},
            {"move_rate": "fast"},
            {"lead_time": 60},
            {"lead_time": "x"},
        ):
            code, _, fleet = self.route_control(payload)
            self.assertEqual(400, code, payload)
            self.assertEqual(6.0, fleet.router.move_rate)
            self.assertEqual(3300, fleet.args.lead_time)

    def test_a_paced_move_stays_in_the_pool(self):
        pool_of = {"a": "k3", "b": "glm", "c": "k3"}
        self.pin("convo:1", "a")
        self.router._note_family("convo:1", "k3", self.T0)
        # Only another model is accepting: stay.
        self.assertEqual("a", self.route("convo:1", 0, pool_of=pool_of))
        self.assertEqual("a", self.route("convo:1", 10, pool_of=pool_of))
        both = dict(accepting=("b", "c"), serving=("a", "b", "c"), pool_of=pool_of)
        self.assertEqual("a", self.route("convo:1", 20, **both))  # starts the clock
        self.assertEqual("c", self.route("convo:1", 30, **both))
        self.assertEqual(1, self.router.paced)


class HoldForBackend(unittest.TestCase):
    """--hold-no-backend: a request that finds no backend waits for one before it is refused.

    batch clients pauses a whole endpoint after a few 502/503/504, so the 503s a
    relay gap used to produce cost the round in progress of ~100 campaigns
    (observed 10-20 09:42Z, a 2-4 min gap).
    """

    def setUp(self):
        self.poll = gateway.HOLD_POLL_INTERVAL
        gateway.HOLD_POLL_INTERVAL = 0.01

    def tearDown(self):
        gateway.HOLD_POLL_INTERVAL = self.poll

    @staticmethod
    def fleet(hold, healthy=False):
        args = argparse.Namespace(
            new_conversation_margin=1800,
            sticky_ttl=1800,
            sticky_capacity=100,
            users="/nonexistent",
            fleet_dir=tempfile.mkdtemp(),
            stale_after=30,
            route_policy="least_conversations",
            router_state=None,
            key_sources=None,
            no_relay=True,
            route_by_conversation=True,
            lead_time=3300,
            request_margin=900.0,
            hold_no_backend=hold,
        )
        fleet = gateway.Fleet(args)
        now = time.time()
        backend = gateway.Backend(
            {
                "job_id": "700",
                "url": "http://node-h:8400",
                "run_dir": "/run/700",
                "state": "running attempt 1",
                "end_time": now + 7200,
                "heartbeat": now,
            }
        )
        backend.healthy = healthy
        fleet.backends["700"] = backend
        return fleet

    def test_a_backend_that_turns_healthy_during_the_hold_gets_the_request(self):
        fleet = self.fleet(hold=5.0)
        gw = gateway.Gateway(fleet)

        async def run():
            async def heal():
                await asyncio.sleep(0.05)
                fleet.backends["700"].healthy = True

            healer = asyncio.ensure_future(heal())
            result = await gw.hold_for_backend("hdr:held")
            await healer
            return result

        job_id, backend, held = asyncio.run(run())
        self.assertEqual("700", job_id)
        self.assertIs(fleet.backends["700"], backend)
        self.assertGreater(held, 0.0)
        self.assertLess(held, 5.0)

    def test_no_backend_by_the_deadline_still_refuses(self):
        gw = gateway.Gateway(self.fleet(hold=0.1))
        job_id, backend, held = asyncio.run(gw.hold_for_backend("hdr:held"))
        self.assertIsNone(job_id)
        self.assertIsNone(backend)
        self.assertGreaterEqual(held, 0.1)

    def test_zero_answers_at_once(self):
        gw = gateway.Gateway(self.fleet(hold=0.0))
        self.assertEqual((None, None, 0.0), asyncio.run(gw.hold_for_backend("hdr:held")))

    def test_the_router_is_not_asked_while_nothing_serves(self):
        fleet = self.fleet(hold=0.1)
        gw = gateway.Gateway(fleet)
        asyncio.run(gw.hold_for_backend("hdr:held"))
        self.assertEqual(0, fleet.router.misses)

    def test_the_default_hold_is_ninety_seconds(self):
        args = gateway.parse_args(
            ["--users", "/nonexistent", "--fleet-dir", tempfile.mkdtemp(), "--no-relay"]
        )
        self.assertEqual(90.0, args.hold_no_backend)

    def test_hold_changes_live_and_stays_under_the_client_timeout(self):
        for payload, code in (
            ({"hold_no_backend": 60}, 200),
            ({"hold_no_backend": -1}, 400),
            ({"hold_no_backend": 200}, 400),
            ({"hold_no_backend": "x"}, 400),
        ):
            fleet = self.fleet(hold=90.0)
            body = json.dumps(payload).encode()
            headers = [("content-length", str(len(body)))]
            handler = types.SimpleNamespace(fleet=fleet)

            async def call():
                reader = asyncio.StreamReader()
                reader.feed_data(body)
                reader.feed_eof()
                return await gateway.Gateway.control(
                    handler, "/_gateway/route", b"", reader, headers
                )

            status, _ = asyncio.run(call())
            self.assertEqual(code, status, payload)
            self.assertEqual(60.0 if code == 200 else 90.0, fleet.args.hold_no_backend)


class ReclaimAfter(unittest.TestCase):
    """--reclaim-after: a drained predecessor stays up until its successor has proved itself.

    production: the paced handover drained 1138827 by 16:08Z and it was released at
    once; its successor crashed at 16:12Z and there was nothing to fail back to.
    """

    def fleet(self, *extra, stable=60.0):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        args = gateway.parse_args(
            ["--fleet-dir", tmp, "--users", "/nonexistent", "--no-relay", *extra]
        )
        fleet = gateway.Fleet(args)
        now = time.time()
        for job_id in ("800", "801"):
            backend = gateway.Backend(
                {
                    "job_id": job_id,
                    "url": "http://node-r:8400",
                    "run_dir": "/run/%s" % job_id,
                    "state": "running attempt 1",
                    "end_time": now + (3600 if job_id == "800" else 7200),
                    "heartbeat": now,
                }
            )
            backend.healthy = True
            fleet.backends[job_id] = backend
        fleet.active = "801"
        fleet.backends["801"].healthy_since = now - stable
        return fleet, now

    def test_the_default_is_twenty_minutes(self):
        fleet, _ = self.fleet()
        self.assertEqual(1200.0, fleet.args.reclaim_after)

    def test_a_drained_predecessor_waits_for_a_young_successor(self):
        fleet, now = self.fleet(stable=60.0)
        self.assertIsNone(gateway.reclaim_due(fleet, 0, now + 3000, now))

    def test_it_is_released_once_the_successor_has_held_up(self):
        fleet, now = self.fleet(stable=1300.0)
        self.assertEqual("drained", gateway.reclaim_due(fleet, 0, now + 3000, now))

    def test_an_unhealthy_successor_never_releases_the_fallback(self):
        fleet, now = self.fleet(stable=5000.0)
        fleet.backends["801"].healthy = False
        self.assertIsNone(gateway.reclaim_due(fleet, 0, now + 3000, now))

    def test_the_deadline_still_releases_it(self):
        fleet, now = self.fleet(stable=60.0)
        self.assertEqual("drained", gateway.reclaim_due(fleet, 0, now - 1, now))
        self.assertEqual("deadline", gateway.reclaim_due(fleet, 3, now - 1, now))

    def test_in_flight_work_is_waited_for_as_before(self):
        fleet, now = self.fleet(stable=5000.0)
        self.assertIsNone(gateway.reclaim_due(fleet, 2, now + 3000, now))
        self.assertIsNone(gateway.reclaim_due(fleet, 2, 0, now))

    def test_zero_restores_releasing_on_drain(self):
        fleet, now = self.fleet("--reclaim-after", "0", stable=10.0)
        self.assertEqual("drained", gateway.reclaim_due(fleet, 0, now + 3000, now))


class AcceptingSet(unittest.TestCase):
    """Fleet.accepting() is what replaces the single-active election."""

    def fleet(self, margin=1800, **backends):
        args = argparse.Namespace(
            new_conversation_margin=margin,
            sticky_ttl=1800,
            sticky_capacity=100,
            users="/nonexistent",
            fleet_dir="/nonexistent",
            route_policy="least_conversations",
            router_state=None,
            key_sources=None,
        )
        fleet = gateway.Fleet(args)
        now = time.time()
        for job_id, (healthy, remaining) in backends.items():
            backend = gateway.Backend(
                {
                    "job_id": job_id,
                    "url": "http://host:8000",
                    "end_time": now + remaining,
                    "heartbeat": now,
                }
            )
            backend.healthy = healthy
            fleet.backends[job_id] = backend
        return fleet

    def test_healthy_backends_all_accept(self):
        fleet = self.fleet(a=(True, 7200), b=(True, 7200))
        self.assertEqual({"a", "b"}, set(fleet.accepting()))
        self.assertEqual({"a", "b"}, fleet.serving())

    def test_unhealthy_backends_neither_serve_nor_accept(self):
        fleet = self.fleet(a=(True, 7200), b=(False, 7200))
        self.assertEqual({"a"}, set(fleet.accepting()))
        self.assertEqual({"a"}, fleet.serving())

    def test_a_backend_near_its_end_stops_taking_new_conversations(self):
        fleet = self.fleet(a=(True, 7200), b=(True, 600))
        self.assertEqual({"a"}, set(fleet.accepting()))
        # ...but it keeps serving the ones it already has.
        self.assertEqual({"a", "b"}, fleet.serving())

    def test_draining_is_excluded(self):
        fleet = self.fleet(a=(True, 7200), b=(True, 7200))
        fleet.draining["b"] = 0
        self.assertEqual({"a"}, set(fleet.accepting()))
        self.assertEqual({"a", "b"}, fleet.serving())

    def test_superseded_backends_still_accept(self):
        """Every instance but the longest-lived one is superseded by definition.

        Excluding them collapsed a fleet of N healthy instances into one
        accepting instance the moment a successor was elected -- so the routing
        was multi-instance in name only. Reproduced against a live gateway:
        `accepting` went from ['OLD'] to ['NEW'] the instant NEW won the
        election, with OLD still healthy and still serving.
        """
        fleet = self.fleet(old=(True, 7200), new=(True, 93600))
        fleet.superseded.add("old")
        self.assertEqual({"old", "new"}, set(fleet.accepting()))

    def test_a_whole_fleet_keeps_accepting_after_an_election(self):
        fleet = self.fleet(a=(True, 7200), b=(True, 7200), c=(True, 90000))
        # c has the longest life, so an election supersedes both others.
        fleet.superseded.update({"a", "b"})
        self.assertEqual({"a", "b", "c"}, set(fleet.accepting()))

    def test_all_backends_ageing_out_still_offers_the_longest_lived(self):
        """Refusing every new conversation would be worse than a short one."""
        fleet = self.fleet(a=(True, 300), b=(True, 900))
        self.assertEqual({"b"}, set(fleet.accepting()))

    def test_no_healthy_backend_accepts_nothing(self):
        fleet = self.fleet(a=(False, 7200))
        self.assertEqual({}, fleet.accepting())
        self.assertEqual(set(), fleet.serving())


class Policies(unittest.TestCase):
    """Placement policy is selectable, and each one means what it says."""

    @staticmethod
    def router(policy):
        return gateway.Router(ttl=1800, capacity=100, policy=policy)

    # (conversations, inflight, remaining_seconds)
    LOAD = {"a": (5, 0, 7200), "b": (1, 9, 600)}

    def test_least_conversations_ignores_inflight(self):
        self.assertEqual("b", self.router("least_conversations").route("k", self.LOAD, {"a", "b"}))

    def test_least_inflight_ignores_conversations(self):
        self.assertEqual("a", self.router("least_inflight").route("k", self.LOAD, {"a", "b"}))

    def test_longest_lived_picks_the_most_remaining_time(self):
        self.assertEqual("a", self.router("longest_lived").route("k", self.LOAD, {"a", "b"}))

    def test_round_robin_cycles(self):
        router = self.router("round_robin")
        placed = [
            router.route("k%d" % i, {"a": (0, 0, 0), "b": (0, 0, 0)}, {"a", "b"}) for i in range(4)
        ]
        self.assertEqual(["a", "b", "a", "b"], placed)

    def test_policy_can_change_between_calls(self):
        router = self.router("least_conversations")
        self.assertEqual("b", router.route("k1", self.LOAD, {"a", "b"}))
        router.policy = "least_inflight"
        self.assertEqual("a", router.route("k2", self.LOAD, {"a", "b"}))

    def test_two_tuple_loads_still_work(self):
        """Callers that do not supply a lifetime must not crash the policy."""
        router = self.router("longest_lived")
        self.assertIn(router.route("k", {"a": (0, 0), "b": (0, 0)}, {"a", "b"}), ("a", "b"))


class ManualControl(unittest.TestCase):
    def setUp(self):
        self.router = gateway.Router(ttl=1800, capacity=100)

    def test_a_manual_pin_overrides_the_load_picture(self):
        self.router.pin("convo:1", "a")
        for _ in range(5):
            self.assertEqual("a", self.router.route("convo:1", {"b": (0, 0, 0)}, {"a", "b"}))

    def test_a_manual_pin_does_not_expire(self):
        self.router.pin("convo:1", "a")
        self.assertEqual(
            "a", self.router.route("convo:1", {"b": (0, 0, 0)}, {"a", "b"}, now=time.time() + 99999)
        )

    def test_a_manual_pin_yields_to_a_backend_that_is_gone(self):
        """Being emphatic about a dead backend would just mean refusing to serve."""
        self.router.pin("convo:1", "a")
        self.assertEqual("b", self.router.route("convo:1", {"b": (0, 0, 0)}, {"b"}))

    def test_a_manual_pin_holds_on_an_ending_backend(self):
        """An instruction, not a placement: only a backend that is gone overrides it."""
        self.router.pin("convo:1", "a")
        self.assertEqual(
            "a", self.router.route("convo:1", {"b": (0, 0, 0)}, {"a", "b"}, expiring={"a"})
        )
        self.assertEqual(0, self.router.relocated)

    def test_unpin_restores_normal_placement(self):
        self.router.pin("convo:1", "a")
        self.assertEqual("a", self.router.unpin("convo:1"))
        self.assertEqual("b", self.router.route("convo:1", {"b": (0, 0, 0)}, {"a", "b"}))

    def test_unpinning_something_unpinned_is_harmless(self):
        self.assertIsNone(self.router.unpin("never-seen"))


class Persistence(unittest.TestCase):
    def setUp(self):
        self.path = tempfile.mktemp(suffix=".json")
        self.addCleanup(lambda: os.path.exists(self.path) and os.unlink(self.path))

    def make(self):
        return gateway.Router(ttl=1800, capacity=100, state_path=self.path)

    def test_pins_survive_a_restart(self):
        first = self.make()
        first.route("convo:1", {"a": (0, 0, 0)}, {"a"})
        first.pin("convo:2", "b")
        first.paused.add("c")
        first.policy = "round_robin"
        first.dirty = True
        first.save()

        second = self.make()
        second.load()
        self.assertEqual("a", second.route("convo:1", {"b": (0, 0, 0)}, {"a", "b"}))
        self.assertEqual({"convo:2": "b"}, second.manual)
        self.assertEqual({"c"}, second.paused)
        self.assertEqual("round_robin", second.policy)

    def test_expired_pins_are_not_restored(self):
        first = self.make()
        first.pins["old"] = ("a", time.time() - 9999)
        first.dirty = True
        first.save()
        second = self.make()
        second.load()
        self.assertNotIn("old", second.pins)

    def test_a_corrupt_state_file_is_ignored_not_fatal(self):
        with open(self.path, "w") as handle:
            handle.write("{ not json")
        router = self.make()
        router.load()  # must not raise
        self.assertEqual(0, len(router.pins))

    def test_a_state_file_that_is_not_an_object_is_ignored(self):
        with open(self.path, "w") as handle:
            handle.write("[1, 2, 3]")
        router = self.make()
        router.load()
        self.assertEqual(0, len(router.pins))

    def test_saving_is_skipped_when_nothing_changed(self):
        router = self.make()
        router.save()
        self.assertFalse(os.path.exists(self.path))


class KeySourceConfiguration(unittest.TestCase):
    def test_a_custom_chain_changes_precedence(self):
        payload = body({"prompt_cache_key": "P", "client_metadata": {"session_id": "S"}})
        default = gateway.conversation_key(headers(), payload)
        self.assertEqual("prompt_cache_key:P", default)
        reordered = gateway.conversation_key(
            headers(), payload, ["body:client_metadata.session_id", "body:prompt_cache_key"]
        )
        self.assertEqual("client_metadata.session_id:S", reordered)

    def test_a_chain_can_exclude_the_prefix_fallback(self):
        payload = body({"messages": [{"role": "user", "content": "hi"}]})
        self.assertIsNone(gateway.conversation_key(headers(), payload, ["body:prompt_cache_key"]))

    def test_dotted_paths_reach_arbitrary_depth(self):
        payload = body({"a": {"b": {"c": "deep"}}})
        self.assertEqual("a.b.c:deep", gateway.conversation_key(headers(), payload, ["body:a.b.c"]))

    def test_a_path_through_a_non_object_does_not_raise(self):
        payload = body({"a": "not an object"})
        self.assertIsNone(gateway.conversation_key(headers(), payload, ["body:a.b.c"]))


class StaleHeartbeats(unittest.TestCase):
    """A shared filesystem stall must not empty the fleet.

    Every serving job writes its registration to the same directory, so one
    stall there makes every heartbeat look stale in the same sweep. Under load
    all four backends went `gone: no heartbeat for 30s` together and came back
    five seconds later, having answered /health the whole time -- 43 requests
    got 503 from a fleet that was healthy.
    """

    def fleet(self, stale_after=30):
        args = argparse.Namespace(
            new_conversation_margin=1800,
            sticky_ttl=1800,
            sticky_capacity=100,
            users="/nonexistent",
            fleet_dir=tempfile.mkdtemp(),
            stale_after=stale_after,
            route_policy="least_conversations",
            router_state=None,
            key_sources=None,
        )
        return gateway.Fleet(args)

    def register(self, fleet, job_id, heartbeat_age, healthy):
        now = time.time()
        record = {
            "job_id": job_id,
            "url": "http://host:8000",
            "end_time": now + 7200,
            "heartbeat": now - heartbeat_age,
        }
        path = os.path.join(fleet.args.fleet_dir, "%s.json" % job_id)
        with open(path, "w") as handle:
            json.dump(record, handle)
        return path

    def test_a_healthy_backend_survives_a_stale_heartbeat(self):
        fleet = self.fleet()
        self.register(fleet, "a", 0, True)
        fleet.discover()
        fleet.backends["a"].healthy = True
        # The heartbeat now looks 300s old, as it would after a filesystem stall.
        self.register(fleet, "a", 300, True)
        fleet.discover()
        self.assertIn("a", fleet.backends)

    def test_an_unhealthy_backend_with_a_stale_heartbeat_is_retired(self):
        fleet = self.fleet()
        self.register(fleet, "a", 0, True)
        fleet.discover()
        fleet.backends["a"].healthy = False
        self.register(fleet, "a", 300, False)
        fleet.discover()
        self.assertNotIn("a", fleet.backends)

    def test_a_deregistered_backend_is_retired_even_while_healthy(self):
        """Removing the file is how a job says it is going away."""
        fleet = self.fleet()
        path = self.register(fleet, "a", 0, True)
        fleet.discover()
        fleet.backends["a"].healthy = True
        os.unlink(path)
        fleet.discover()
        self.assertNotIn("a", fleet.backends)

    def test_a_whole_fleet_survives_one_stalled_sweep(self):
        fleet = self.fleet()
        for job in ("a", "b", "c", "d"):
            self.register(fleet, job, 0, True)
        fleet.discover()
        for job in fleet.backends.values():
            job.healthy = True
        for job in ("a", "b", "c", "d"):
            self.register(fleet, job, 300, True)
        fleet.discover()
        self.assertEqual({"a", "b", "c", "d"}, set(fleet.backends))


class StartupDiscovery(unittest.TestCase):
    """A gateway that has just started must see the fleet its predecessor saw.

    It restores the predecessor's pins before it has seen a backend, and a pin
    to a backend it has not listed yet reads as lost: in production (10-14 14:05Z) two
    of 19 backends showed up 7 s and 27 s after a handover, and 296
    conversations re-homed onto cold caches in the meantime.
    """

    # The helpers only, not the tests: those already run under StaleHeartbeats.
    fleet = StaleHeartbeats.fleet
    register = StaleHeartbeats.register

    def test_a_stale_heartbeat_is_accepted_at_startup(self):
        """The predecessor kept it (healthy, stale file); this process must not drop it."""
        fleet = self.fleet()
        self.register(fleet, "a", 45, True)
        fleet.discover()
        self.assertNotIn("a", fleet.backends, "the steady-state sweep should still skip it")
        fleet.discover(stale_after=3 * fleet.args.stale_after)
        self.assertIn("a", fleet.backends)

    def test_listings_are_merged_newest_heartbeat_first(self):
        old = ("a.json", {"job_id": "a", "heartbeat": 10.0, "url": "http://h:1"}, "default")
        new = ("a.json", {"job_id": "a", "heartbeat": 20.0, "url": "http://h:2"}, "default")
        other = ("b.json", {"job_id": "b", "heartbeat": 5.0, "url": "http://h:3"}, "default")
        merged = gateway.newest_registrations([old, other, new, old])
        by_job = {record["job_id"]: record for _, record, _ in merged}
        self.assertEqual({"a", "b"}, set(by_job))
        self.assertEqual("http://h:2", by_job["a"]["url"])

    def test_a_backend_missing_from_one_listing_is_still_found(self):
        fleet = self.fleet()
        self.register(fleet, "a", 0, True)
        self.register(fleet, "b", 0, True)
        complete = fleet.read_registrations()
        listings = iter([[r for r in complete if r[1]["job_id"] != "b"], complete, complete])
        fleet.read_registrations = lambda: next(listings)

        async def no_wait(_seconds):
            return None

        original_sleep = gateway.asyncio.sleep
        gateway.asyncio.sleep = no_wait
        try:
            records = asyncio.run(gateway.startup_registrations(fleet))
        finally:
            gateway.asyncio.sleep = original_sleep
        fleet.discover(records)
        self.assertEqual({"a", "b"}, set(fleet.backends))


class ReviveDeadBackends(unittest.TestCase):
    """A deployment that exited but kept its allocation must be restarted.

    Twice in one night an in-service instance had its server killed, wrote
    "attempt 1 exited with status 143; allocation retained" and then sat dead
    for tens of minutes holding eight idle nodes. The gateway already knew how
    to restart such a job -- but only for a successor it had just submitted,
    never for one that had been serving for hours.
    """

    def fleet(
        self,
        state,
        healthy=False,
        heartbeat_age=0.0,
        revive_limit=3,
        revive_cooldown=180,
        no_relay=True,
    ):
        args = argparse.Namespace(
            new_conversation_margin=1800,
            sticky_ttl=1800,
            sticky_capacity=100,
            users="/nonexistent",
            fleet_dir=tempfile.mkdtemp(),
            stale_after=30,
            route_policy="least_conversations",
            router_state=None,
            key_sources=None,
            revive_limit=revive_limit,
            revive_cooldown=revive_cooldown,
            # Defaults to the deployed configuration: gateway.sbatch passes
            # --no-relay unconditionally.
            no_relay=no_relay,
        )
        fleet = gateway.Fleet(args)
        now = time.time()
        backend = gateway.Backend(
            {
                "job_id": "500",
                "url": "http://node-a:8400",
                "run_dir": "/run/500",
                "state": state,
                "end_time": now + 3600,
                "heartbeat": now - heartbeat_age,
            }
        )
        backend.healthy = healthy
        fleet.backends["500"] = backend
        return fleet

    def revive(self, fleet, scontrol=(1, "slurm_load_jobs error: Invalid job id specified")):
        """One supervision sweep, capturing what it asked serve.sh to do.

        `scontrol` is what `scontrol show job` answers. The default is the
        scheduler not knowing the job, which leaves revive to act as it would
        without asking.
        """
        calls = []

        async def fake_run(_fleet, *args):
            calls.append(args)
            return 0, ""

        async def fake_slurm(*command):
            self.assertEqual(("scontrol", "show", "job", "500"), command)
            return scontrol

        originals = gateway.run_serve_sh, gateway.run_slurm_command
        gateway.run_serve_sh, gateway.run_slurm_command = fake_run, fake_slurm
        gateway._PREEMPTION_NOTED.clear()
        try:
            asyncio.run(gateway.revive_dead_backends(fleet, time.time()))
        finally:
            gateway.run_serve_sh, gateway.run_slurm_command = originals
        return calls

    def test_an_exited_backend_is_restarted_in_place(self):
        state = "attempt 1 exited with status 143; allocation retained"
        fleet = self.fleet(state)
        self.assertEqual(
            [("restart", "/run/500", "--if-state", state, "--run-id", "--no-run-id")],
            self.revive(fleet),
        )

    def test_a_stopped_backend_is_restarted(self):
        state = "stopped; allocation retained"
        fleet = self.fleet(state)
        self.assertEqual(
            [("restart", "/run/500", "--if-state", state, "--run-id", "--no-run-id")],
            self.revive(fleet),
        )

    def test_a_serving_backend_is_left_alone(self):
        fleet = self.fleet("running attempt 1", healthy=True)
        self.assertEqual([], self.revive(fleet))

    def test_an_unhealthy_backend_that_did_not_exit_is_left_alone(self):
        """A failed probe can be a blip.

        Only the deployment's own state is evidence that its server is gone.
        """
        fleet = self.fleet("running attempt 1", healthy=False)
        self.assertEqual([], self.revive(fleet))

    def test_a_draining_backend_is_left_alone(self):
        """A roll is in flight -- restarting would fight fleetctl for the job."""
        fleet = self.fleet("attempt 1 exited with status 143; allocation retained")
        fleet.draining["500"] = time.time() + 600
        self.assertEqual([], self.revive(fleet))

    def test_a_superseded_backend_is_left_alone_while_relay_can_roll(self):
        """With relay on, superseded really does mean a roll may be in flight."""
        fleet = self.fleet("attempt 1 exited with status 143; allocation retained", no_relay=False)
        fleet.superseded.add("500")
        self.assertEqual([], self.revive(fleet))

    def test_a_superseded_backend_is_revived_under_no_relay(self):
        """Under --no-relay nothing ever leaves `superseded`, so it cannot gate revive.

        The promotion to `draining` that discards entries sits behind the
        --no-relay return in supervise(), so the set only grows: on the running
        fleet 10 of 14 healthy backends carried superseded=true, and three died
        holding eight nodes each with a fresh heartbeat before anyone noticed.
        """
        state = "attempt 1 exited with status 143; allocation retained"
        fleet = self.fleet(state)
        fleet.superseded.add("500")
        self.assertEqual(
            [("restart", "/run/500", "--if-state", state, "--run-id", "--no-run-id")],
            self.revive(fleet),
        )

    def test_a_stale_controller_is_not_asked(self):
        """Nobody is left to read the control file, so writing it is noise."""
        fleet = self.fleet(
            "attempt 1 exited with status 143; allocation retained", heartbeat_age=3600
        )
        self.assertEqual([], self.revive(fleet))

    def test_restarts_are_capped(self):
        fleet = self.fleet(
            "attempt 1 exited with status 143; allocation retained", revive_cooldown=0
        )
        attempts = 0
        for _ in range(fleet.args.revive_limit + 3):
            attempts += len(self.revive(fleet))
        self.assertEqual(fleet.args.revive_limit, attempts)

    def test_cooldown_spaces_attempts(self):
        fleet = self.fleet("attempt 1 exited with status 143; allocation retained")
        self.assertEqual(1, len(self.revive(fleet)))
        self.assertEqual([], self.revive(fleet), "second attempt inside the cooldown")

    def test_disabled_by_zero_limit(self):
        fleet = self.fleet("attempt 1 exited with status 143; allocation retained", revive_limit=0)
        self.assertEqual([], self.revive(fleet))

    def test_an_allocation_under_preemption_notice_is_not_revived(self):
        """Slurm's SIGTERM ended the attempt; the grace period ends the allocation.

        Reviving inside that window admitted about ten minutes of requests,
        all cut mid-stream together when Slurm killed the job.
        """
        fleet = self.fleet("attempt 1 exited with status 143; allocation retained")
        out = (
            "JobId=500 JobState=RUNNING StartTime=2026-10-04T14:00:00 "
            "PreemptEligibleTime=2026-10-04T18:05:00 PreemptTime=2026-10-04T21:44:23"
        )
        self.assertEqual([], self.revive(fleet, scontrol=(0, out)))
        self.assertNotIn("500", fleet.revived, "the revive budget is not spent on it")

    def test_a_notice_from_before_a_requeue_does_not_block_revive(self):
        """A requeued job's last run was preempted; this run was not."""
        state = "attempt 1 exited with status 143; allocation retained"
        fleet = self.fleet(state)
        out = "JobId=500 JobState=RUNNING StartTime=2026-10-05T01:00:00 PreemptTime=2026-10-04T21:44:23"
        self.assertEqual(
            [("restart", "/run/500", "--if-state", state, "--run-id", "--no-run-id")],
            self.revive(fleet, scontrol=(0, out)),
        )

    def test_no_preemption_notice_revives_as_before(self):
        state = "attempt 1 exited with status 143; allocation retained"
        fleet = self.fleet(state)
        out = "JobId=500 JobState=RUNNING StartTime=2026-10-04T14:00:00 PreemptTime=None"
        self.assertEqual(
            [("restart", "/run/500", "--if-state", state, "--run-id", "--no-run-id")],
            self.revive(fleet, scontrol=(0, out)),
        )

    def test_the_pending_successor_is_left_to_supervise_pending(self):
        """Two paths restarting one job would double its attempt budget."""
        fleet = self.fleet("attempt 1 exited with status 143; allocation retained")
        fleet.pending = ("500", time.time())
        self.assertEqual([], self.revive(fleet))


class RegistrationPath(unittest.TestCase):
    """The job id becomes a filename, so it decides where the gateway writes."""

    def path(self, job_id, root="/fleet"):
        return gateway.registration_path(root, job_id)

    def test_an_ordinary_job_id_lands_in_the_fleet_directory(self):
        self.assertEqual("/fleet/279495.json", self.path("279495"))
        self.assertEqual("/fleet/inst-a_2.json", self.path("inst-a_2"))

    def test_traversal_is_refused(self):
        for bad in ("../evil", "../../etc/passwd", "a/b", "..", ".", "/etc/passwd", "a\\b"):
            self.assertIsNone(self.path(bad), bad)

    def test_a_leading_dot_is_refused(self):
        """.gitignore.json is a file the directory owner did not ask for."""
        self.assertIsNone(self.path(".hidden"))

    def test_empty_absurd_and_non_string_ids_are_refused(self):
        for bad in ("", "x" * 65, None, 279495, [], {"job_id": "a"}):
            self.assertIsNone(self.path(bad), repr(bad))

    def test_a_long_but_legal_id_is_allowed(self):
        self.assertIsNotNone(self.path("j" * 64))


def _policy_dir(tmp, **files):
    for name, body in files.items():
        with open(os.path.join(tmp, name + ".py"), "w") as handle:
            handle.write(textwrap.dedent(body))
    registry = gateway.PolicyDir(tmp)
    registry.reload()
    return registry


GOOD = """
    def select(accepting):
        return sorted(accepting)[-1]
"""
RAISES = """
    def select(accepting):
        raise RuntimeError("nope")
"""
LIES = """
    def select(accepting):
        return "not-a-backend"
"""

POOL_AWARE = """
    def select(accepting, pools):
        return min(j for j in accepting if pools.get(j) == "model-a")
"""

ACCEPTING = {"a": (1, 1, 7200), "b": (5, 5, 7200)}
POOLS = {"a": "default", "b": "model-a"}


class PolicyLoading(unittest.TestCase):
    """Custom policies come from files, and a bad file costs only itself."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_a_policy_file_supplies_a_policy_named_after_it(self):
        registry = _policy_dir(self.tmp, pick_last=GOOD)
        self.assertEqual(("pick_last",), registry.names())
        self.assertEqual("b", registry.run("pick_last", ACCEPTING))

    def test_a_file_without_select_is_not_a_policy(self):
        registry = _policy_dir(self.tmp, empty="x = 1\n")
        self.assertEqual((), registry.names())

    def test_a_file_that_fails_to_import_costs_only_itself(self):
        registry = _policy_dir(self.tmp, broken="def select(  # unclosed\n", fine=GOOD)
        self.assertEqual(("fine",), registry.names())

    def test_a_policy_may_not_shadow_a_built_in(self):
        registry = _policy_dir(self.tmp, round_robin=GOOD)
        self.assertEqual((), registry.names())

    def test_underscore_files_are_helpers_not_policies(self):
        registry = _policy_dir(self.tmp, _shared=GOOD, real=GOOD)
        self.assertEqual(("real",), registry.names())

    def test_deleting_the_file_withdraws_the_policy(self):
        registry = _policy_dir(self.tmp, gone=GOOD)
        os.remove(os.path.join(self.tmp, "gone.py"))
        registry.reload()
        self.assertEqual((), registry.names())
        self.assertIsNone(registry.run("gone", ACCEPTING))

    def test_a_two_parameter_policy_is_handed_the_pools(self):
        registry = _policy_dir(self.tmp, by_pool=POOL_AWARE)
        self.assertIn("by_pool", registry.wants_pools)
        self.assertEqual("b", registry.run("by_pool", ACCEPTING, POOLS))

    def test_a_one_parameter_policy_runs_unchanged_when_pools_are_known(self):
        registry = _policy_dir(self.tmp, pick_last=GOOD)
        self.assertNotIn("pick_last", registry.wants_pools)
        self.assertEqual("b", registry.run("pick_last", ACCEPTING, POOLS))

    def test_a_pool_aware_policy_on_a_single_pool_gateway_gets_an_empty_map(self):
        """No pools means an empty mapping, so the policy decides, not a TypeError."""
        body = """
            def select(accepting, pools):
                return "a" if not pools else "b"
        """
        registry = _policy_dir(self.tmp, single=body)
        self.assertEqual("a", registry.run("single", ACCEPTING))


class TakesPools(unittest.TestCase):
    """Whether select() is handed the pools is read from its signature."""

    def test_signatures(self):
        def one(accepting):
            return accepting

        def two(accepting, pools):
            return accepting

        def defaulted(accepting, pools=None):
            return accepting

        def star(*args):
            return args

        def keyword_only(accepting, *, pools=None):
            return accepting

        self.assertFalse(gateway.takes_pools(one))
        self.assertTrue(gateway.takes_pools(two))
        self.assertTrue(gateway.takes_pools(defaulted))
        self.assertTrue(gateway.takes_pools(star))
        self.assertFalse(gateway.takes_pools(keyword_only))


class DefaultPolicyDir(unittest.TestCase):
    """policies/ beside the users file is found without a flag."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.users = os.path.join(self.tmp, "users.txt")

    def test_a_policies_directory_beside_the_users_file_is_used(self):
        os.mkdir(os.path.join(self.tmp, "policies"))
        self.assertEqual(os.path.join(self.tmp, "policies"), gateway.default_policy_dir(self.users))

    def test_no_directory_means_no_policy_dir(self):
        self.assertIsNone(gateway.default_policy_dir(self.users))

    def test_no_users_file_means_no_policy_dir(self):
        self.assertIsNone(gateway.default_policy_dir(None))


class PolicyFailure(unittest.TestCase):
    """A policy runs on the request path, so it is contained, not trusted."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_a_raising_policy_returns_none_rather_than_propagating(self):
        registry = _policy_dir(self.tmp, bad=RAISES)
        self.assertIsNone(registry.run("bad", ACCEPTING))

    def test_a_policy_naming_a_backend_that_is_not_on_offer_is_refused(self):
        registry = _policy_dir(self.tmp, liar=LIES)
        self.assertIsNone(registry.run("liar", ACCEPTING))

    def test_repeated_failure_disables_the_policy(self):
        registry = _policy_dir(self.tmp, bad=RAISES)
        for _ in range(gateway.PolicyDir.strikes):
            registry.run("bad", ACCEPTING)
        self.assertIn("bad", registry.disabled)
        self.assertEqual((), registry.names())

    def test_a_working_policy_is_never_struck(self):
        registry = _policy_dir(self.tmp, fine=GOOD)
        for _ in range(10):
            self.assertEqual("b", registry.run("fine", ACCEPTING))
        self.assertEqual(set(), registry.disabled)

    def test_editing_the_file_clears_the_strikes(self):
        """Fixing a policy is how you re-enable it; restarting is not."""
        registry = _policy_dir(self.tmp, bad=RAISES)
        for _ in range(gateway.PolicyDir.strikes):
            registry.run("bad", ACCEPTING)
        self.assertIn("bad", registry.disabled)
        path = os.path.join(self.tmp, "bad.py")
        with open(path, "w") as handle:
            handle.write(textwrap.dedent(GOOD))
        os.utime(path, (0, 0))  # any change, not a later one
        registry.reload()
        self.assertEqual(("bad",), registry.names())
        self.assertEqual("b", registry.run("bad", ACCEPTING))


class PolicyInRouter(unittest.TestCase):
    """Placement uses a custom policy, and survives one that misbehaves."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def router(self, policy, **files):
        router = gateway.Router(
            1800, 100, policy=policy, state_path=None, key_sources=list(gateway.DEFAULT_KEY_SOURCES)
        )
        router.policies = _policy_dir(self.tmp, **files)
        return router

    def test_a_custom_policy_places_the_conversation(self):
        router = self.router("pick_last", pick_last=GOOD)
        self.assertEqual("b", router.select(ACCEPTING))

    def test_known_policies_lists_built_ins_and_custom_together(self):
        router = self.router("pick_last", pick_last=GOOD)
        known = gateway.known_policies(router)
        self.assertIn("least_conversations", known)
        self.assertIn("pick_last", known)

    def test_a_failing_custom_policy_falls_back_to_the_default(self):
        """The conversation that arrives during a bad policy still gets placed."""
        router = self.router("bad", bad=RAISES)
        self.assertEqual("a", router.select(ACCEPTING))  # least_conversations

    def test_a_policy_that_is_not_loaded_falls_back_rather_than_raising(self):
        router = self.router("never_written")
        self.assertEqual("a", router.select(ACCEPTING))

    def test_built_ins_still_work_with_a_policy_dir_present(self):
        router = self.router("least_inflight", pick_last=GOOD)
        self.assertEqual("a", router.select(ACCEPTING))

    def test_route_hands_the_pools_to_a_policy_that_asks(self):
        router = self.router("by_pool", by_pool=POOL_AWARE)
        self.assertEqual("b", router.route("k", ACCEPTING, {"a", "b"}, pool_of=POOLS))

    def test_a_rehomed_conversation_is_placed_by_the_policy_within_its_pool(self):
        """Pool affinity filters the offer first; the policy sees only that pool."""
        body = """
            def select(accepting, pools):
                assert set(pools[j] for j in accepting) == {"model-a"}, accepting
                return sorted(accepting)[0]
        """
        router = self.router("same_pool", same_pool=body)
        loads = {"a": (0, 0, 0), "c": (2, 2, 0)}
        pools = {"a": "default", "b": "model-a", "c": "model-a"}
        self.assertEqual("b", router.route("k", {"b": (1, 1, 0)}, {"b"}, pool_of=pools))
        # b goes away: the conversation is re-homed inside model-a, never to a.
        self.assertEqual("c", router.route("k", loads, {"a", "c"}, pool_of=pools))


class PreemptionRecovery(unittest.TestCase):
    """Losing a node to the scheduler must be survivable without an operator.

    `revive_dead_backends` cannot cover this. It acts on the deployment's own
    "exited" state, which only a live controller writes -- and preemption takes
    the controller with it. These tests pin both halves: that every way a node
    disappears is recorded, and that recovery refuses to act while SLURM still
    owns the job, because PreemptMode here is REQUEUE and resubmitting on top
    of a requeue both duplicates the instance and burns the exemption already
    earned.
    """

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.users = os.path.join(self.tmp, "users.txt")
        with open(self.users, "w") as handle:
            handle.write("tester\n")
        self.config = os.path.join(self.tmp, "fleet.yaml")
        with open(self.config, "w") as handle:
            handle.write("instances: []\n")
        self.fleet_dir = os.path.join(self.tmp, "fleet")
        os.makedirs(self.fleet_dir)

    def args(self, *extra):
        # Built through parse_args rather than by hand: the defaults are half
        # the behaviour under test, and a hand-made Namespace silently invents
        # its own.
        return gateway.parse_args(
            [
                "--fleet-dir",
                self.fleet_dir,
                "--users",
                self.users,
                "--no-relay",
                *extra,
            ]
        )

    def register(self, job_id="500", state="running attempt 1", heartbeat_age=0.0, run_dir=None):
        record = {
            "job_id": job_id,
            "url": "http://node-a:8400",
            "run_dir": run_dir or "/runs/2026-09/11/tester_091100_%s_fleet_i07" % job_id,
            "state": state,
            "end_time": time.time() + 3600,
            "heartbeat": time.time() - heartbeat_age,
        }
        path = os.path.join(self.fleet_dir, "%s.json" % job_id)
        with open(path, "w") as handle:
            json.dump(record, handle)
        return path

    def sweep(self, fleet, squeue=None, fleetctl_rc=0, now=None):
        """One supervise() pass with the scheduler and launcher stubbed out."""
        calls = {"squeue": [], "fleetctl": [], "serve_sh": []}

        async def fake_status(job_id):
            calls["squeue"].append(job_id)
            return squeue

        async def fake_fleetctl(_fleet, *argv):
            calls["fleetctl"].append(argv)
            return fleetctl_rc, "brought up i07"

        async def fake_serve_sh(_fleet, *argv):
            calls["serve_sh"].append(argv)
            return 0, ""

        saved = (gateway.slurm_job_status, gateway.run_fleetctl, gateway.run_serve_sh)
        gateway.slurm_job_status = fake_status
        gateway.run_fleetctl = fake_fleetctl
        gateway.run_serve_sh = fake_serve_sh
        try:
            if now is None:
                asyncio.run(gateway.supervise(fleet))
            else:
                asyncio.run(gateway.recover_lost_backends(fleet, now))
        finally:
            (gateway.slurm_job_status, gateway.run_fleetctl, gateway.run_serve_sh) = saved
        return calls

    # -- every way a node goes away lands in `lost` ------------------------
    def test_sigterm_preemption_is_recorded(self):
        """serve.sh traps TERM and clear_fleet deletes the registration."""
        path = self.register()
        fleet = gateway.Fleet(self.args())
        fleet.discover()
        self.assertIn("500", fleet.backends)
        os.unlink(path)
        fleet.discover()
        self.assertNotIn("500", fleet.backends)
        self.assertIn("500", fleet.lost)

    def test_sigkill_preemption_is_recorded(self):
        """No trap runs, so the file survives and only the heartbeat stops."""
        self.register(heartbeat_age=0)
        fleet = gateway.Fleet(self.args())
        fleet.discover()
        self.register(heartbeat_age=120)  # rewrite it with a stale heartbeat
        fleet.backends["500"].healthy = False
        fleet.discover()
        self.assertNotIn("500", fleet.backends)
        self.assertIn("500", fleet.lost)

    def test_allocation_gone_is_recorded(self):
        """The controller notices its own allocation went and clears the file."""
        path = self.register(state="allocation gone; controller exiting")
        fleet = gateway.Fleet(self.args())
        fleet.discover()
        os.unlink(path)
        fleet.discover()
        self.assertIn("500", fleet.lost)

    def test_a_backend_that_comes_back_clears_lost(self):
        path = self.register()
        fleet = gateway.Fleet(self.args())
        fleet.discover()
        os.unlink(path)
        fleet.discover()
        self.assertIn("500", fleet.lost)
        self.register()  # SLURM requeued it and it re-registered
        fleet.discover()
        self.assertNotIn("500", fleet.lost)

    # -- recovery refuses to race the scheduler ---------------------------
    def lost_fleet(self, *extra):
        path = self.register()
        fleet = gateway.Fleet(self.args("--fleet-config", self.config, *extra))
        fleet.discover()
        os.unlink(path)
        fleet.discover()
        return fleet

    def test_a_requeued_job_is_not_resubmitted(self):
        """The whole point: REQUEUE keeps the job id, so squeue still has it."""
        fleet = self.lost_fleet()
        calls = self.sweep(fleet, squeue=("PENDING", "Resources"), now=time.time() + 3600)
        self.assertEqual(["500"], calls["squeue"])
        self.assertEqual([], calls["fleetctl"])
        self.assertIn("500", fleet.lost)

    def test_an_orphaned_job_reconciles_the_fleet(self):
        fleet = self.lost_fleet()
        calls = self.sweep(fleet, squeue=("GONE", ""), now=time.time() + 3600)
        self.assertEqual([("up",)], calls["fleetctl"])
        self.assertNotIn("500", fleet.lost)

    def test_recovery_waits_out_the_grace_period(self):
        fleet = self.lost_fleet()
        calls = self.sweep(fleet, squeue=("GONE", ""), now=time.time())
        self.assertEqual([], calls["squeue"])
        self.assertEqual([], calls["fleetctl"])

    def test_an_unanswerable_squeue_defers(self):
        """Never guess: a query that failed is not evidence the job is gone."""
        fleet = self.lost_fleet()
        calls = self.sweep(fleet, squeue=None, now=time.time() + 3600)
        self.assertEqual([], calls["fleetctl"])
        self.assertIn("500", fleet.lost)

    def test_recovery_is_off_without_a_fleet_config(self):
        path = self.register()
        fleet = gateway.Fleet(self.args())
        fleet.discover()
        os.unlink(path)
        fleet.discover()
        calls = self.sweep(fleet, squeue=("GONE", ""), now=time.time() + 3600)
        self.assertEqual([], calls["squeue"])
        self.assertEqual([], calls["fleetctl"])

    def test_the_cooldown_gates_a_second_reconciliation(self):
        fleet = self.lost_fleet()
        base = time.time() + 3600
        self.sweep(fleet, squeue=("GONE", ""), now=base)
        fleet.lost["501"] = ("/runs/501_fleet_i08", base)
        calls = self.sweep(fleet, squeue=("GONE", ""), now=base + 60)
        self.assertEqual([], calls["fleetctl"])

    def test_a_job_that_never_returns_is_given_up_on(self):
        fleet = self.lost_fleet("--recover-limit", "2", "--recover-cooldown", "0")
        base = time.time() + 3600
        for attempt in range(4):
            # A successful reconcile drops it; it stays missing, so the next
            # sweep sees it again. Retired well in the past so the grace period
            # is never what is being tested here.
            fleet.lost.setdefault("500", ("/runs/500_fleet_i07", base - 1000))
            self.sweep(fleet, squeue=("GONE", ""), now=base + attempt * 10)
        self.assertEqual(3, fleet.recovered["500"][0])  # 2 attempts, then muted

    def test_a_failed_fleetctl_keeps_the_job_for_retry(self):
        fleet = self.lost_fleet()
        calls = self.sweep(fleet, squeue=("GONE", ""), fleetctl_rc=1, now=time.time() + 3600)
        self.assertEqual([("up",)], calls["fleetctl"])
        self.assertIn("500", fleet.lost)

    # -- what --no-relay does and does not switch off ----------------------
    def test_no_relay_still_recovers(self):
        """Recovery runs ahead of the --no-relay return, unlike relay itself."""
        fleet = self.lost_fleet()
        fleet.lost["500"] = (fleet.lost["500"][0], time.time() - 3600)
        calls = self.sweep(fleet, squeue=("GONE", ""))
        self.assertEqual([("up",)], calls["fleetctl"])

    def test_no_relay_still_submits_nothing_itself(self):
        """Recovery goes through fleetctl; the gateway never submits directly."""
        fleet = self.lost_fleet()
        fleet.lost["500"] = (fleet.lost["500"][0], time.time() - 3600)
        fleet.ever_active = True
        calls = self.sweep(fleet, squeue=("GONE", ""))
        self.assertEqual([], [c for c in calls["serve_sh"] if c[:1] == ("submit",)])

    # -- fleetctl may not live on this host ---------------------------------
    def test_a_remote_fleet_config_is_accepted(self):
        """Fleetctl runs where the scheduler is, which need not be here.

        Then --fleet-config names a path on *that* host, and checking it
        locally refuses a correct configuration at startup.
        """
        args = self.args("--fleet-config", "/on/the/login/node/fleet.yaml")
        self.assertEqual("/on/the/login/node/fleet.yaml", args.fleet_config)

    def test_a_missing_fleetctl_is_still_refused(self):
        """This one *is* executed here, so its absence is knowable now."""
        with self.assertRaises(SystemExit):
            self.args("--fleet-config", self.config, "--fleetctl", "/no/such/fleetctl")

    def startup_check(self, fleetctl_rc, squeue_rc=0, recovery=True):
        """Run check_recovery with both of its probes stubbed.

        Returns (fleetctl calls, slurm calls) so a test can assert not just
        that the check passed but which halves of it were exercised.
        """
        extra = ("--fleet-config", self.config) if recovery else ()
        fleet = gateway.Fleet(self.args(*extra))
        fleetctl_calls, slurm_calls = [], []

        async def fake_fleetctl(_fleet, *argv):
            fleetctl_calls.append(argv)
            return fleetctl_rc, "squeue: command not found" if fleetctl_rc else ""

        async def fake_slurm(*argv):
            slurm_calls.append(argv)
            return squeue_rc, "squeue: command not found" if squeue_rc else ""

        originals = gateway.run_fleetctl, gateway.run_slurm_command
        gateway.run_fleetctl, gateway.run_slurm_command = fake_fleetctl, fake_slurm
        try:
            asyncio.run(gateway.check_recovery(fleet))
        finally:
            gateway.run_fleetctl, gateway.run_slurm_command = originals
        return fleetctl_calls, slurm_calls

    def test_startup_proves_recovery_could_run(self):
        fleetctl_calls, slurm_calls = self.startup_check(0)
        self.assertEqual([("status",)], fleetctl_calls)
        self.assertEqual(1, len(slurm_calls))

    def test_startup_warns_rather_than_refusing_to_serve(self):
        """A gateway that cannot recover should still route.

        The scheduler being unreachable is not a reason to stop answering, and
        recovery retries on its own. The point of the check is that the failure
        is visible at startup instead of at the first preemption hours later.
        """
        self.assertEqual([("status",)], self.startup_check(127)[0])

    def test_startup_also_proves_the_scheduler_can_be_asked(self):
        """The half that was missing, and the reason the check was misleading.

        Recovery is a query and an action travelling by different routes:
        `fleetctl up` submits, but nothing is submitted until squeue says the
        job is gone, and squeue was run directly rather than through fleetctl.
        A wrapper on only the action leaves the gateway announcing recovery is
        ready and then never recovering, because the query it gates on can
        never answer. So a working fleetctl must not be enough to pass.
        """
        fleetctl_calls, slurm_calls = self.startup_check(0, squeue_rc=127)
        self.assertEqual([("status",)], fleetctl_calls)
        self.assertEqual(1, len(slurm_calls), "squeue must be probed, not assumed")

    def test_the_scheduler_is_not_probed_when_fleetctl_already_failed(self):
        """No point asking; the second warning would only bury the first."""
        self.assertEqual([], self.startup_check(127)[1])

    def test_the_check_is_skipped_when_recovery_is_off(self):
        self.assertEqual(([], []), self.startup_check(0, recovery=False))

    def test_slurm_commands_go_through_the_wrapper_when_set(self):
        """Off-cluster, `squeue` is not a thing this host has.

        The bug this covers was silent: exec of a missing squeue returns
        "cannot tell", every caller correctly declines to act on an answer it
        did not get, and recovery does nothing forever without logging that it
        is doing nothing.
        """
        seen = []

        async def fake_exec(*command, **_kwargs):
            seen.append(command)
            raise OSError("no such file")

        original_exec = asyncio.create_subprocess_exec
        original_wrapper = gateway.SLURM_WRAPPER
        asyncio.create_subprocess_exec = fake_exec
        try:
            gateway.SLURM_WRAPPER = ""
            asyncio.run(gateway.run_slurm_command("squeue", "-j", "1"))
            gateway.SLURM_WRAPPER = "/srv/slurm-remote"
            asyncio.run(gateway.run_slurm_command("squeue", "-j", "1"))
        finally:
            asyncio.create_subprocess_exec = original_exec
            gateway.SLURM_WRAPPER = original_wrapper

        self.assertEqual(("squeue", "-j", "1"), seen[0])
        self.assertEqual(("/srv/slurm-remote", "squeue", "-j", "1"), seen[1])

    def test_a_missing_slurm_wrapper_is_refused(self):
        """Unlike --fleet-config, this one is executed here, so check it."""
        with self.assertRaises(SystemExit):
            self.args("--slurm-wrapper", "/no/such/wrapper")

    def test_a_label_is_recovered_from_the_run_directory(self):
        self.assertEqual(
            "i07", gateway.instance_label("/runs/2026-09/11/tester_091100_500_fleet_i07")
        )
        self.assertEqual("", gateway.instance_label(""))


class ProbeTarget(unittest.TestCase):
    """What the gateway asks a backend before believing in it.

    The regression this pins cost half an hour of a fleet answering 404s: a
    container registry on one of the GPU nodes' ports returns 200 OK to
    /health, so the gateway elected it as a backend while the real worker had
    already died on "Address already in use".
    """

    def request_line(self, status=b"HTTP/1.1 200 OK\r\n"):
        """Run one probe against a stubbed connection; return (line, result)."""
        sent = []

        class Writer:
            def write(self, data):
                sent.append(data)

            async def drain(self):
                pass

            def close(self):
                pass

            async def wait_closed(self):
                pass

        class Reader:
            async def readline(self):
                return status

        async def fake_open_connection(host, port):
            return Reader(), Writer()

        backend = gateway.Backend(
            {
                "job_id": "job",
                "url": "http://h:1",
                "end_time": 0.0,
                "heartbeat": 0.0,
            }
        )
        original = asyncio.open_connection
        asyncio.open_connection = fake_open_connection
        try:
            result = asyncio.run(gateway.probe(backend, 1.0))
        finally:
            asyncio.open_connection = original
        return b"".join(sent), result

    def test_it_asks_for_the_openai_route_not_health(self):
        """/health is answerable by anything; /v1/models is not.

        Any process at that address can return 200 to /health, and one on this
        cluster does. /v1/models is 404 until the OpenAI routes are mounted, so
        it proves both that something is listening and that it is ours.
        """
        line, _ = self.request_line()
        self.assertIn(b"GET /v1/models ", line)
        self.assertNotIn(b"GET /health ", line)

    def test_a_404_is_not_healthy(self):
        """The squatter's shape: listening, answering, unable to serve."""
        _, result = self.request_line(b"HTTP/1.1 404 Not Found\r\n")
        self.assertEqual("dead", result)

    def test_a_200_is_healthy(self):
        _, result = self.request_line()
        self.assertEqual("ok", result)


if __name__ == "__main__":
    unittest.main(verbosity=2)


class Mirroring(unittest.TestCase):
    """One backend's requests copied to several places at once.

    Mirroring began single-target: job id -> (host, port), a plain overwrite.
    Multi-target changes the meaning of three operations that used to be
    unambiguous -- POST (start vs add), stop (all vs one), and auto-disable
    (the whole job vs just the dead target) -- and each wrong reading is
    silent, so each is pinned here.
    """

    def fleet(self, healthy=True, max_misses=3, state_path=None):
        args = argparse.Namespace(
            new_conversation_margin=1800,
            sticky_ttl=1800,
            sticky_capacity=100,
            users="/nonexistent",
            fleet_dir=tempfile.mkdtemp(),
            stale_after=30,
            route_policy="least_conversations",
            router_state=state_path,
            key_sources=None,
            no_relay=True,
            probe_timeout=0.5,
            mirror_max_misses=max_misses,
        )
        fleet = gateway.Fleet(args)
        now = time.time()
        backend = gateway.Backend(
            {
                "job_id": "500",
                "url": "http://node-a:8400",
                "run_dir": "/run/500",
                "state": "running attempt 1",
                "end_time": now + 3600,
                "heartbeat": now,
            }
        )
        backend.healthy = healthy
        fleet.backends["500"] = backend
        return fleet

    def control(self, fleet, payload, probe="ok"):
        """One call to the mirror control endpoint, probe faked."""
        body = json.dumps(payload).encode()
        headers = [("content-length", str(len(body)))]
        handler = types.SimpleNamespace(fleet=fleet)

        async def fake_probe(_host, _port, _timeout):
            return probe

        async def call():
            # The reader is built inside the loop: StreamReader() outside one
            # raises on 3.12, and the endpoint reads the body through it.
            reader = asyncio.StreamReader()
            reader.feed_data(body)
            reader.feed_eof()
            return await gateway.Gateway.control(handler, "/_gateway/mirror", b"", reader, headers)

        original = gateway.probe_addr
        gateway.probe_addr = fake_probe
        try:
            return asyncio.run(call())
        finally:
            gateway.probe_addr = original

    def test_a_second_target_is_added_beside_the_first_not_in_place_of_it(self):
        fleet = self.fleet()
        self.control(fleet, {"job_id": "500", "target": "shadow-a:9000"})
        code, reply = self.control(fleet, {"job_id": "500", "target": "shadow-b:9001"})
        self.assertEqual(200, code)
        # The overwrite reading -- the single-target behaviour -- would leave
        # only shadow-b here, and would have ended the first experiment with a
        # 200 that looks exactly like success.
        self.assertEqual(["shadow-a:9000", "shadow-b:9001"], reply["mirroring"])
        self.assertEqual([("shadow-a", 9000), ("shadow-b", 9001)], fleet.mirrors["500"])

    def test_repeating_a_target_says_so_instead_of_doubling_the_copies(self):
        fleet = self.fleet()
        self.control(fleet, {"job_id": "500", "target": "shadow-a:9000"})
        code, reply = self.control(fleet, {"job_id": "500", "target": "shadow-a:9000"})
        self.assertEqual(200, code)
        self.assertTrue(reply["already"])
        # A duplicate entry would send two copies of every request to one
        # place, which reads on the far side as double the load it was sent.
        self.assertEqual([("shadow-a", 9000)], fleet.mirrors["500"])

    def test_stopping_one_target_leaves_the_other_running(self):
        fleet = self.fleet()
        self.control(fleet, {"job_id": "500", "target": "shadow-a:9000"})
        self.control(fleet, {"job_id": "500", "target": "shadow-b:9001"})
        code, reply = self.control(
            fleet, {"job_id": "500", "target": "shadow-a:9000", "stop": True}
        )
        self.assertEqual(200, code)
        self.assertEqual(["shadow-b:9001"], reply["mirroring"])
        self.assertEqual([("shadow-b", 9001)], fleet.mirrors["500"])

    def test_stopping_the_last_target_removes_the_job_entirely(self):
        fleet = self.fleet()
        self.control(fleet, {"job_id": "500", "target": "shadow-a:9000"})
        self.control(fleet, {"job_id": "500", "target": "shadow-a:9000", "stop": True})
        # An empty list left behind would read as "mirrored to nowhere" on
        # every fleet report from now on.
        self.assertNotIn("500", fleet.mirrors)

    def test_stopping_a_target_that_is_not_there_is_a_404_not_a_shrug(self):
        fleet = self.fleet()
        self.control(fleet, {"job_id": "500", "target": "shadow-a:9000"})
        code, reply = self.control(
            fleet, {"job_id": "500", "target": "shadow-x:9099", "stop": True}
        )
        self.assertEqual(404, code)
        self.assertEqual(["shadow-a:9000"], reply["mirroring"])
        self.assertEqual([("shadow-a", 9000)], fleet.mirrors["500"])

    def test_a_null_target_still_stops_everything(self):
        # The original stop, spoken by every existing caller. It has to keep
        # meaning "all of them" now that there can be more than one.
        fleet = self.fleet()
        self.control(fleet, {"job_id": "500", "target": "shadow-a:9000"})
        self.control(fleet, {"job_id": "500", "target": "shadow-b:9001"})
        code, reply = self.control(fleet, {"job_id": "500", "target": None})
        self.assertEqual(200, code)
        self.assertEqual([], reply["mirroring"])
        self.assertEqual(["shadow-a:9000", "shadow-b:9001"], reply["was"])
        self.assertNotIn("500", fleet.mirrors)

    def test_an_unreachable_target_is_refused_and_force_overrides(self):
        fleet = self.fleet()
        code, _ = self.control(fleet, {"job_id": "500", "target": "shadow-a:9000"}, probe="dead")
        self.assertEqual(502, code)
        self.assertNotIn("500", fleet.mirrors)
        code, _ = self.control(
            fleet,
            {"job_id": "500", "target": "shadow-a:9000", "force": True},
            probe="dead",
        )
        self.assertEqual(200, code)
        self.assertEqual([("shadow-a", 9000)], fleet.mirrors["500"])

    def test_auto_disable_removes_only_the_dead_target(self):
        fleet = self.fleet(max_misses=2)
        fleet.mirrors["500"] = [("shadow-a", 9000), ("shadow-b", 9001)]
        fleet.mirrors["501"] = [("shadow-a", 9000)]
        for _ in range(2):
            gateway._mirror_missed(fleet, ("shadow-a", 9000), "refused")
        # shadow-a is gone from both jobs; shadow-b keeps running -- the
        # healthy half of the experiment is the half still worth having. And
        # 501, whose only target died, is removed outright rather than left
        # as an empty entry.
        self.assertEqual([("shadow-b", 9001)], fleet.mirrors["500"])
        self.assertNotIn("501", fleet.mirrors)

    def test_a_success_on_one_target_does_not_reset_anothers_misses(self):
        fleet = self.fleet(max_misses=3)
        gateway._mirror_missed(fleet, ("shadow-a", 9000), "refused")
        gateway._mirror_missed(fleet, ("shadow-a", 9000), "refused")
        # What mirror_request does on a 2xx, for the other target.
        fleet.mirror_misses.pop(("shadow-b", 9001), None)
        self.assertEqual(2, fleet.mirror_misses[("shadow-a", 9000)])

    def test_per_target_counters_split_what_the_totals_blur(self):
        fleet = self.fleet()
        gateway._mirror_count(fleet, ("shadow-a", 9000), "sent")
        gateway._mirror_count(fleet, ("shadow-a", 9000), "sent")
        gateway._mirror_count(fleet, ("shadow-b", 9001), "failed")
        self.assertEqual(2, fleet.mirror_stats["sent"])
        self.assertEqual(1, fleet.mirror_stats["failed"])
        self.assertEqual(2, fleet.mirror_target_stats["shadow-a:9000"]["sent"])
        self.assertEqual(1, fleet.mirror_target_stats["shadow-b:9001"]["failed"])
        self.assertNotIn("failed", fleet.mirror_target_stats["shadow-a:9000"])

    def test_mirrors_survive_a_restart_in_either_format(self):
        path = tempfile.mktemp(suffix=".json")
        self.addCleanup(lambda: os.path.exists(path) and os.unlink(path))
        first = gateway.Router(ttl=1800, capacity=100, state_path=path)
        first.mirrors = {"500": [("shadow-a", 9000), ("shadow-b", 9001)]}
        first.dirty = True
        first.save()
        second = gateway.Router(ttl=1800, capacity=100, state_path=path)
        second.load()
        self.assertEqual({"500": [("shadow-a", 9000), ("shadow-b", 9001)]}, second.mirrors)

    def test_a_state_file_from_the_single_target_gateway_still_restores(self):
        # A live handover starts the successor on new code while the state was
        # written by old code, so the old shape arrives at every upgrade --
        # it is not a one-time migration.
        path = tempfile.mktemp(suffix=".json")
        self.addCleanup(lambda: os.path.exists(path) and os.unlink(path))
        state = {
            "version": 1,
            "saved_at": time.time(),
            "mirrors": {"500": ["shadow-a", 9000]},
            "pins": {},
        }
        with open(path, "w") as handle:
            json.dump(state, handle)
        router = gateway.Router(ttl=1800, capacity=100, state_path=path)
        router.load()
        self.assertEqual({"500": [("shadow-a", 9000)]}, router.mirrors)

    def test_a_garbled_mirror_entry_drops_that_target_not_the_restore(self):
        path = tempfile.mktemp(suffix=".json")
        self.addCleanup(lambda: os.path.exists(path) and os.unlink(path))
        state = {
            "version": 1,
            "mirrors": {
                "500": [["shadow-a", 9000], ["broken"], ["shadow-b", "no"]],
                "501": "nonsense",
            },
            "pins": {},
        }
        with open(path, "w") as handle:
            json.dump(state, handle)
        router = gateway.Router(ttl=1800, capacity=100, state_path=path)
        router.load()
        self.assertEqual({"500": [("shadow-a", 9000)]}, router.mirrors)

    def test_the_fleet_report_shape_is_a_list_per_job(self):
        fleet = self.fleet()
        fleet.mirrors["500"] = [("shadow-a", 9000)]
        self.assertEqual({"500": ["shadow-a:9000"]}, gateway.mirror_table(fleet.mirrors))


# ---------------------------------------------------------------------------
# Pools: more than one fleet directory
# ---------------------------------------------------------------------------
# A second model's fleet joins the gateway as an extra pool: a fleet directory
# of its own, supervised through a fleet config of its own. Routing is not
# per pool -- every backend from every directory is one routing pool -- so the
# properties below are two: routing treats every pool's backends alike, and
# lifecycle actions on a pool's jobs go through that pool's config alone.
K3 = "model-b"


class _CapturingWriter:
    """Enough of an asyncio StreamWriter for the introspection endpoints."""

    def __init__(self):
        self.data = b""

    def write(self, data):
        self.data += data

    async def drain(self):
        pass

    def close(self):
        pass

    async def wait_closed(self):
        pass

    def json(self):
        return json.loads(self.data.partition(b"\r\n\r\n")[2])

    def status(self):
        return int(self.data.split(b" ", 2)[1])


class PoolFixture(unittest.TestCase):
    """A default fleet directory and a model-b one, side by side."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        gw_dir = os.path.join(self.tmp, "gw")
        os.makedirs(gw_dir)
        self.users = os.path.join(gw_dir, "users.txt")
        with open(self.users, "w") as handle:
            handle.write("tester\n")
        self.pools_file = os.path.join(gw_dir, "pools.conf")
        self.fleet_dir = os.path.join(self.tmp, "var", "_fleet", "fleet_model-a")
        self.k3_dir = os.path.join(self.tmp, "var", "_fleet", "fleet_model-b")
        os.makedirs(self.fleet_dir)
        os.makedirs(self.k3_dir)
        self.glm_config = os.path.join(self.tmp, "fleet.yaml")
        self.k3_config = os.path.join(self.tmp, "fleet_k3.yaml")
        for path in (self.glm_config, self.k3_config):
            with open(path, "w") as handle:
                handle.write("defaults: {}\ninstances: []\n")

    def args(self, *extra, pool=True, k3_config=False):
        argv = ["--fleet-dir", self.fleet_dir, "--users", self.users]
        if "--yaml" not in extra:
            argv.append("--no-relay")
        if pool:
            spec = "%s=%s" % (K3, self.k3_dir)
            if k3_config:
                spec += "," + self.k3_config
            argv += ["--pool", spec]
        return gateway.parse_args(argv + list(extra))

    def fleet(self, *extra, **kwargs):
        args = self.args("--router-state", "", *extra, **kwargs)
        return gateway.Fleet(args)

    def backend(
        self,
        fleet,
        job_id,
        pool,
        label="i00",
        end_in=86400,
        healthy=True,
        state="running attempt 1",
    ):
        model = "model-a" if pool == gateway.DEFAULT_POOL else K3
        now = time.time()
        backend = gateway.Backend(
            {
                "job_id": job_id,
                "url": "http://127.0.0.1:%d" % (9000 + len(fleet.backends)),
                "run_dir": "/var/2026-10/06/tester_100612_%s_fleet_%s_%s" % (job_id, model, label),
                "state": state,
                "end_time": now + end_in,
                "heartbeat": now,
            },
            pool=pool,
        )
        backend.healthy = healthy
        backend.healthy_since = now - 3600 if healthy else 0.0
        fleet.backends[job_id] = backend
        fleet.inflight.setdefault(job_id, 0)
        return backend

    def register(
        self,
        directory,
        job_id,
        heartbeat_age=0.0,
        run_dir=None,
        end_time=None,
        run_id=None,
        state="running attempt 1",
        url=None,
        attempt=None,
    ):
        now = time.time()
        path = os.path.join(directory, "%s.json" % job_id)
        payload = {
            "job_id": job_id,
            "url": url if url is not None else "http://127.0.0.1:%d" % (9000 + int(job_id) % 1000),
            "run_dir": run_dir if run_dir is not None else "/var/runs/%s" % job_id,
            "state": state,
            "end_time": end_time if end_time is not None else now + 86400,
            "heartbeat": now - heartbeat_age,
        }
        if run_id is not None:
            payload["run_id"] = run_id
        if attempt is not None:
            payload["attempt"] = attempt
        with open(path, "w") as handle:
            json.dump(payload, handle)
        return path


class PoolConfiguration(PoolFixture):
    """--pool NAME=FLEET_DIR[,FLEET_CONFIG], or the same per line in a file."""

    def test_a_spec_names_a_directory_and_optionally_a_config(self):
        spec = gateway.parse_pool_spec("model-b=/var/_fleet/fleet_model-b,/d/fleet_k3.yaml")
        self.assertEqual(K3, spec.name)
        self.assertEqual("/var/_fleet/fleet_model-b", spec.fleet_dir)
        self.assertEqual("/d/fleet_k3.yaml", spec.fleet_config)
        bare = gateway.parse_pool_spec("model-b=/var/_fleet/fleet_model-b")
        self.assertEqual("", bare.fleet_config)

    def test_unusable_specs_are_refused(self):
        for bad in (
            "",
            "model-b",
            "=/d",
            "model-b=",
            "model b=/d",
            "default=/d",
            "_gateway=/d",
            "a/b=/d",
            "k3=/d,",
            "k3=/d,/c1,/c2",
        ):
            with self.assertRaises(ValueError, msg=repr(bad)):
                gateway.parse_pool_spec(bad)

    def test_flags_become_pools(self):
        args = self.args(k3_config=True)
        self.assertEqual([K3], [pool.name for pool in args.pools])
        self.assertEqual(self.k3_config, args.pools[0].fleet_config)

    def test_a_pool_may_not_share_a_fleet_directory(self):
        self.assertEqual([K3], [pool.name for pool in self.args().pools])
        with self.assertRaises(SystemExit):
            gateway.parse_args(
                ["--fleet-dir", self.fleet_dir, "--users", self.users, "--no-relay"]
                + ["--pool", "%s=%s" % (K3, self.fleet_dir)]
            )
        with self.assertRaises(SystemExit):
            self.args("--pool", "other=%s" % self.k3_dir)

    def test_a_name_defined_twice_must_say_the_same_thing(self):
        other = os.path.join(self.tmp, "other")
        accepted = self.args("--pool", "other=%s" % other)
        self.assertEqual([K3, "other"], [pool.name for pool in accepted.pools])
        self.assertEqual(
            [K3], [pool.name for pool in self.args("--pool", "%s=%s" % (K3, self.k3_dir)).pools]
        )
        with self.assertRaises(SystemExit):
            self.args("--pool", "%s=%s" % (K3, other))

    def test_the_pools_file_beside_the_users_file_is_read(self):
        with open(self.pools_file, "w") as handle:
            handle.write("# extra pools\n\n%s=%s,%s\n" % (K3, self.k3_dir, self.k3_config))
        args = self.args(pool=False)
        self.assertEqual([K3], [pool.name for pool in args.pools])
        self.assertEqual(self.k3_config, args.pools[0].fleet_config)

    def test_a_pool_in_both_the_file_and_a_flag_must_agree(self):
        with open(self.pools_file, "w") as handle:
            handle.write("%s=%s\n" % (K3, self.k3_dir))
        self.assertEqual([K3], [pool.name for pool in self.args().pools])
        with self.assertRaises(SystemExit):
            self.args(k3_config=True)

    def test_a_broken_pools_file_refuses_to_start(self):
        """A handover successor that refuses to start is aborted; one that guesses is not."""
        with open(self.pools_file, "w") as handle:
            handle.write("model-b\n")
        with self.assertRaises(SystemExit):
            self.args(pool=False)

    def test_the_pools_file_can_be_switched_off(self):
        with open(self.pools_file, "w") as handle:
            handle.write("%s=%s\n" % (K3, self.k3_dir))
        self.assertEqual([], self.args("--pools-file", "", pool=False).pools)

    def test_without_flags_or_a_file_there_are_no_pools(self):
        args = self.args(pool=False)
        self.assertEqual([], args.pools)
        self.assertEqual({}, gateway.Fleet(args).pools)

    def test_a_pool_config_needs_a_runnable_fleetctl(self):
        self.assertEqual(self.k3_config, self.args(k3_config=True).pools[0].fleet_config)
        with self.assertRaises(SystemExit):
            self.args("--fleetctl", "/no/such/fleetctl", k3_config=True)


class UnifiedRouting(PoolFixture):
    """New conversations are placed across every pool; see PoolAffinity for what follows."""

    def make(self):
        fleet = self.fleet()
        for job in ("101", "102"):
            self.backend(fleet, job, gateway.DEFAULT_POOL)
        for job in ("201", "202"):
            self.backend(fleet, job, K3)
        return fleet

    @staticmethod
    def route(fleet, key, exclude=()):
        return gateway.Gateway(fleet).route(key, exclude=exclude)

    def test_every_pools_backends_are_offered_alike(self):
        fleet = self.make()
        self.assertEqual({"101", "102", "201", "202"}, set(fleet.accepting()))
        self.assertEqual({"101", "102", "201", "202"}, fleet.serving())

    def test_new_conversations_spread_over_every_pool(self):
        fleet = self.make()
        placed = [self.route(fleet, "hdr:c%d" % n) for n in range(8)]
        self.assertEqual({"101": 2, "102": 2, "201": 2, "202": 2}, tally(placed))

    def test_a_pin_holds_whichever_pool_its_backend_is_in(self):
        fleet = self.make()
        homes = {key: self.route(fleet, key) for key in ("hdr:a", "hdr:b", "hdr:c", "hdr:d")}
        self.assertEqual({"101", "102", "201", "202"}, set(homes.values()))
        for _ in range(3):
            for key, home in homes.items():
                self.assertEqual(home, self.route(fleet, key))
        self.assertEqual(0, fleet.router.rehomed)
        fleet.router.pin("hdr:by-hand", "202")
        self.assertEqual("202", self.route(fleet, "hdr:by-hand"))

    def test_a_conversation_with_no_history_can_land_in_any_pool(self):
        """Neither a recorded pool nor a pin: nothing ties it to a model yet."""
        fleet = self.make()
        self.assertIn(self.route(fleet, "hdr:fresh", exclude=["201", "202"]), {"101", "102"})
        self.assertIsNone(self.route(fleet, "hdr:fresh2", exclude=["101", "102", "201", "202"]))

    def test_a_hand_pinned_conversation_is_retried_inside_its_pins_pool(self):
        fleet = self.make()
        fleet.router.pin("hdr:retry", "201")
        self.assertEqual("202", self.route(fleet, "hdr:retry", exclude=["201"]))
        self.assertIsNone(self.route(fleet, "hdr:retry", exclude=["201", "202"]))

    def test_one_pool_with_nothing_healthy_leaves_the_rest_serving(self):
        fleet = self.make()
        for job in ("101", "102"):
            fleet.backends[job].healthy = False
        self.assertIn(self.route(fleet, "hdr:x"), {"201", "202"})
        self.assertIn(self.route(fleet, None), {"201", "202"})

    def test_a_drain_in_one_pool_is_honoured_by_the_shared_router(self):
        """Each pool's supervisor keeps its own drain, and routing reads every one."""
        fleet = self.make()
        fleet.pools[K3].draining["201"] = time.time() + 600
        fleet.draining["101"] = time.time() + 600
        self.assertEqual({"102", "202"}, set(fleet.accepting()))
        self.assertEqual({"101", "102", "201", "202"}, fleet.serving())

    def test_the_overall_active_is_what_one_election_over_every_pool_picks(self):
        fleet = self.make()
        fleet.backends["202"].end_time += 5000
        fleet.elect()
        self.assertEqual("202", fleet.overall_active())
        for job in ("201", "202"):
            fleet.backends[job].healthy = False
        fleet.elect()
        self.assertIn(fleet.overall_active(), {"101", "102"})


class PoolAffinity(PoolFixture):
    """A conversation, once served, is re-placed only inside its pool.

    Pools are models here. A conversation that moves to another pool continues
    on a model that did not write its history: on 10-09, 40 model-b sessions
    carried large models tool-call markup that K3 then copied, every one of them
    moved over after its client abandoned a slow first event.
    """

    def make(self, *extra):
        fleet = self.fleet(*extra)
        for job in ("101", "102"):
            self.backend(fleet, job, gateway.DEFAULT_POOL)
        for job in ("201", "202"):
            self.backend(fleet, job, K3)
        return fleet

    @staticmethod
    def route(fleet, key, exclude=()):
        return gateway.Gateway(fleet).route(key, exclude=exclude)

    def serve_on_k3(self, fleet, key):
        """Place `key` on a K3 backend the way traffic would: GLM was busy then."""
        for job in ("101", "102"):
            fleet.backends[job].healthy = False
        home = self.route(fleet, key)
        for job in ("101", "102"):
            fleet.backends[job].healthy = True
        self.assertIn(home, {"201", "202"})
        return home

    def test_a_lost_backend_is_replaced_inside_the_pool(self):
        fleet = self.make()
        home = self.serve_on_k3(fleet, "hdr:a")
        fleet.backends[home].healthy = False
        other = ({"201", "202"} - {home}).pop()
        for _ in range(3):
            self.assertEqual(other, self.route(fleet, "hdr:a"))
        self.assertEqual(1, fleet.router.rehomed)

    def test_an_abandoned_conversation_comes_back_to_its_pool(self):
        """Unpinned after the client gave up on its first event, as the gateway does."""
        fleet = self.make()
        self.serve_on_k3(fleet, "hdr:b")
        # Load the K3 backends so that least_conversations would pick GLM.
        for n in range(4):
            fleet.router.pin("hdr:k3-load-%d" % n, "201" if n % 2 else "202")
        fleet.router.unpin("hdr:b")
        self.assertIn(self.route(fleet, "hdr:b"), {"201", "202"})

    def test_with_no_backend_of_its_pool_it_gets_none(self):
        fleet = self.make()
        self.serve_on_k3(fleet, "hdr:c")
        for job in ("201", "202"):
            fleet.backends[job].healthy = False
        self.assertIsNone(self.route(fleet, "hdr:c"))
        self.assertEqual(1, fleet.router.family_waits)
        # Its pool coming back is all it takes.
        fleet.backends["202"].healthy = True
        self.assertEqual("202", self.route(fleet, "hdr:c"))

    def test_a_retry_stays_in_the_pool(self):
        fleet = self.make()
        home = self.serve_on_k3(fleet, "hdr:d")
        other = ({"201", "202"} - {home}).pop()
        self.assertEqual(other, self.route(fleet, "hdr:d", exclude=[home]))
        self.assertIsNone(self.route(fleet, "hdr:d", exclude=["201", "202"]))

    def test_a_pin_from_before_pools_were_recorded_keeps_its_pool(self):
        """A pin restored from a predecessor has no recorded pool; its backend has one."""
        fleet = self.make()
        fleet.router._set_pin("hdr:old", "201", time.time())
        self.assertNotIn("hdr:old", fleet.router.families)
        fleet.backends["201"].healthy = False
        self.assertEqual("202", self.route(fleet, "hdr:old"))
        fleet.router._set_pin("hdr:older", "202", time.time())
        fleet.backends["202"].healthy = False
        self.assertIsNone(self.route(fleet, "hdr:older"))

    def test_new_conversations_still_go_to_every_pool(self):
        fleet = self.make()
        placed = [self.route(fleet, "hdr:new%d" % n) for n in range(8)]
        self.assertEqual({"101": 2, "102": 2, "201": 2, "202": 2}, tally(placed))

    def test_without_pool_affinity_a_conversation_can_change_pools(self):
        fleet = self.make("--no-pool-affinity")
        self.assertFalse(fleet.router.pool_affinity)
        self.serve_on_k3(fleet, "hdr:e")
        for job in ("201", "202"):
            fleet.backends[job].healthy = False
        self.assertIn(self.route(fleet, "hdr:e"), {"101", "102"})

    def test_conversation_pools_survive_a_restart(self):
        path = os.path.join(self.tmp, "router_state.json")
        router = gateway.Router(1800.0, 100, state_path=path)
        pools = {"101": gateway.DEFAULT_POOL, "201": K3}
        loads = {"101": (5, 0, 9e9), "201": (0, 0, 9e9)}
        self.assertEqual("201", router.route("hdr:f", loads, {"101", "201"}, pool_of=pools))
        router.save()
        restored = gateway.Router(1800.0, 100, state_path=path)
        restored.load()
        self.assertEqual(K3, restored.families["hdr:f"][0])
        restored.unpin("hdr:f")
        self.assertIsNone(restored.route("hdr:f", {"101": (0, 0, 9e9)}, {"101"}, pool_of=pools))

    def test_forget_pools_drops_only_pools_not_served(self):
        router = gateway.Router(1800.0, 100)
        now = time.time()
        router._note_family("hdr:k3", K3, now)
        router._note_family("hdr:glm", gateway.DEFAULT_POOL, now)
        router.dirty = False
        self.assertEqual({}, dict(router.forget_pools([gateway.DEFAULT_POOL, K3])))
        self.assertFalse(router.dirty)
        self.assertEqual({K3: 1}, dict(router.forget_pools([gateway.DEFAULT_POOL])))
        self.assertEqual(["hdr:glm"], list(router.families))
        self.assertTrue(router.dirty)

    def write_state(self, families):
        path = os.path.join(self.tmp, "router_state.json")
        now = time.time()
        with open(path, "w") as handle:
            json.dump(
                {"version": 1, "pins": {}, "families": {k: [p, now] for k, p in families.items()}},
                handle,
            )
        return path

    def test_a_retired_pool_is_forgotten_when_the_successor_starts(self):
        """A successor that no longer serves a pool places its conversations like new ones.

        After a drop_pools handover retired model-b, every bare "ping"
        probe -- its prefix key last placed on K3 -- was held for a pool that never
        got a backend again, then refused with 503.
        """
        path = self.write_state({"prefix:ping": K3, "hdr:glm": gateway.DEFAULT_POOL})
        fleet = gateway.Fleet(self.args("--router-state", path, pool=False))
        self.assertNotIn("prefix:ping", fleet.router.families)
        self.assertEqual(gateway.DEFAULT_POOL, fleet.router.families["hdr:glm"][0])
        self.backend(fleet, "101", gateway.DEFAULT_POOL)
        self.assertEqual("101", self.route(fleet, "prefix:ping"))
        self.assertEqual(0, fleet.router.family_waits)

    def test_a_pool_still_served_keeps_its_conversations(self):
        path = self.write_state({"prefix:ping": K3})
        fleet = gateway.Fleet(self.args("--router-state", path))
        self.assertEqual(K3, fleet.router.families["prefix:ping"][0])
        self.backend(fleet, "101", gateway.DEFAULT_POOL)
        # Its pool is only between jobs: held for it, not given to another model.
        self.assertIsNone(self.route(fleet, "prefix:ping"))
        self.assertEqual(1, fleet.router.family_waits)

    def test_a_state_file_from_before_pools_were_remembered_loads(self):
        path = os.path.join(self.tmp, "router_state.json")
        now = time.time()
        with open(path, "w") as handle:
            json.dump(
                {"version": 1, "pins": {"hdr:g": ["201", now]}, "policy": "least_inflight"}, handle
            )
        router = gateway.Router(1800.0, 100, state_path=path)
        router.load()
        self.assertEqual({}, dict(router.families))
        # The pin still holds, and its next request records the pool.
        pools = {"101": gateway.DEFAULT_POOL, "201": K3}
        loads = {"101": (0, 0, 9e9), "201": (0, 0, 9e9)}
        self.assertEqual("201", router.route("hdr:g", loads, {"101", "201"}, pool_of=pools))
        self.assertEqual(K3, router.families["hdr:g"][0])


class LastResort(PoolFixture):
    """A conversation whose pool is all near its end continues on the longest-lived backend.

    Short jobs that started together reach their new-conversation margin
    together, and their successors pass their probes tens of minutes later.
    Waiting for them loses the turn; a backend with minutes left keeps it.
    """

    make = PoolAffinity.make
    route = staticmethod(PoolAffinity.route)
    serve_on_k3 = PoolAffinity.serve_on_k3

    def ageing_k3(self, fleet, key, remaining=600):
        """Place `key` on K3, then lose its backend and age the other one."""
        home = self.serve_on_k3(fleet, key)
        other = ({"201", "202"} - {home}).pop()
        fleet.backends[home].healthy = False
        fleet.backends[other].end_time = time.time() + remaining
        return other

    def test_it_continues_on_the_ageing_backend_of_its_pool(self):
        fleet = self.make()
        other = self.ageing_k3(fleet, "hdr:g")
        # GLM still takes new conversations, so the fleet-wide fallback in
        # `accepting` stays off: only the pool is out.
        self.assertNotIn(other, fleet.accepting())
        self.assertEqual(other, self.route(fleet, "hdr:g"))
        self.assertEqual((1, 0), (fleet.router.last_resorts, fleet.router.family_waits))
        # Its next turn stays there, and new conversations keep away from it.
        self.assertEqual(other, self.route(fleet, "hdr:g"))
        for n in range(4):
            self.assertIn(self.route(fleet, "hdr:new-g%d" % n), {"101", "102"})

    def test_the_longest_lived_backend_of_the_pool_is_chosen(self):
        router = gateway.Router(1800.0, 100)
        pools = {"101": gateway.DEFAULT_POOL, "201": K3, "202": K3, "203": K3}
        self.assertEqual("201", router.route("hdr:k", {"201": (0, 0, 9e9)}, {"201"}, pool_of=pools))
        # 201 is gone; 202 and 203 are inside the margin, so only GLM accepts.
        last = {"101": (0, 0, 9e9), "202": (0, 0, 300.0), "203": (0, 5, 900.0)}
        self.assertEqual(
            "203",
            router.route(
                "hdr:k",
                {"101": (0, 0, 9e9)},
                {"101", "202", "203"},
                pool_of=pools,
                last_resort=last,
            ),
        )
        self.assertEqual(K3, router.families["hdr:k"][0])

    def test_leaving_an_ending_backend_onto_a_lasting_last_resort(self):
        # The pin's backend is ending (--request-margin) and nothing of its pool
        # accepts: a last-resort backend that is not ending itself takes it.
        router = gateway.Router(1800.0, 100)
        pools = {"101": gateway.DEFAULT_POOL, "201": K3, "202": K3, "203": K3}
        self.assertEqual("201", router.route("hdr:m", {"201": (0, 0, 9e9)}, {"201"}, pool_of=pools))
        serving = {"101", "201", "202", "203"}
        got = router.route(
            "hdr:m",
            {"101": (0, 0, 9e9)},
            serving,
            pool_of=pools,
            last_resort={"202": (0, 0, 1200.0), "203": (0, 0, 600.0)},
            expiring={"201", "203"},
        )
        self.assertEqual("202", got)
        self.assertEqual((1, 1), (router.relocated, router.last_resorts))
        # Only ending ones on offer: the pin stays where it is.
        router = gateway.Router(1800.0, 100)
        router.route("hdr:n", {"201": (0, 0, 9e9)}, {"201"}, pool_of=pools)
        got = router.route(
            "hdr:n",
            {"101": (0, 0, 9e9)},
            serving,
            pool_of=pools,
            last_resort={"203": (0, 0, 600.0)},
            expiring={"201", "203"},
        )
        self.assertEqual("201", got)
        self.assertEqual((0, 0), (router.relocated, router.last_resorts))

    def test_a_backend_about_to_end_is_no_last_resort(self):
        fleet = self.make()
        self.ageing_k3(fleet, "hdr:h", remaining=gateway.LAST_RESORT_MIN_REMAINING / 2)
        self.assertIsNone(self.route(fleet, "hdr:h"))
        self.assertEqual((0, 1), (fleet.router.last_resorts, fleet.router.family_waits))

    def test_a_paused_or_draining_backend_is_no_last_resort(self):
        fleet = self.make()
        other = self.ageing_k3(fleet, "hdr:i")
        fleet.router.paused.add(other)
        self.assertIsNone(self.route(fleet, "hdr:i"))
        fleet.router.paused.discard(other)
        fleet.pools[K3].draining[other] = time.time() + 600
        self.assertIsNone(self.route(fleet, "hdr:i"))
        del fleet.pools[K3].draining[other]
        self.assertEqual(other, self.route(fleet, "hdr:i"))

    def test_a_retry_does_not_return_to_the_last_resort_it_failed_on(self):
        fleet = self.make()
        other = self.ageing_k3(fleet, "hdr:j")
        self.assertIsNone(self.route(fleet, "hdr:j", exclude=[other]))
        self.assertEqual(other, self.route(fleet, "hdr:j"))

    def test_it_never_crosses_pools(self):
        fleet = self.make()
        self.serve_on_k3(fleet, "hdr:l")
        for job in ("201", "202"):
            fleet.backends[job].healthy = False
        fleet.backends["101"].end_time = time.time() + 600
        self.assertIsNone(self.route(fleet, "hdr:l"))

    def test_last_resort_offers_what_accepting_leaves_out_for_its_end_only(self):
        fleet = self.make()
        now = time.time()
        fleet.backends["201"].end_time = now + 600
        fleet.backends["202"].end_time = now + gateway.LAST_RESORT_MIN_REMAINING / 2
        fleet.backends["101"].healthy = False
        self.assertEqual({"102"}, set(fleet.accepting()))
        self.assertEqual({"102", "201"}, set(fleet.last_resort()))


class EndingBackends(PoolFixture):
    """--request-margin: a pin holds only while its backend can finish one more request.

    Driven through Gateway.route, so the fleet's own view of which backends are
    ending (Fleet.expiring) is what the router acts on.
    """

    def make(self, *extra):
        fleet = self.fleet(*extra)
        for job in ("101", "102"):
            self.backend(fleet, job, gateway.DEFAULT_POOL)
        for job in ("201", "202"):
            self.backend(fleet, job, K3)
        return fleet

    @staticmethod
    def route(fleet, key):
        return gateway.Gateway(fleet).route(key)

    @staticmethod
    def ends_in(fleet, job_id, seconds):
        fleet.backends[job_id].end_time = time.time() + seconds

    def test_the_default_margin_is_fifteen_minutes(self):
        self.assertEqual(900.0, self.make().args.request_margin)

    def test_a_pinned_conversation_moves_before_its_backend_ends(self):
        fleet = self.make()
        fleet.router._set_pin("hdr:a", "101", time.time())
        # Past --new-conversation-margin, so no longer accepting, but a pin
        # still holds.
        self.ends_in(fleet, "101", 1000)
        self.assertEqual("101", self.route(fleet, "hdr:a"))
        self.ends_in(fleet, "101", 600)
        self.assertEqual({"101"}, fleet.expiring())
        self.assertEqual("102", self.route(fleet, "hdr:a"))
        self.assertEqual(1, fleet.router.relocated)

    def test_a_drain_deadline_ends_a_backend_before_its_wall_clock(self):
        """The reclaim quits a drained backend at its deadline, whatever is running."""
        fleet = self.make()
        fleet.router._set_pin("hdr:b", "101", time.time())
        fleet.draining["101"] = time.time() + 300  # wall clock still a day away
        self.assertEqual({"101"}, fleet.expiring())
        self.assertEqual("102", self.route(fleet, "hdr:b"))

    def test_a_drain_without_a_deadline_bounds_nothing(self):
        fleet = self.make()
        fleet.draining["101"] = 0
        self.assertEqual(set(), fleet.expiring())

    def test_a_backend_with_no_end_time_never_ends(self):
        fleet = self.make()
        fleet.backends["101"].end_time = 0
        self.assertEqual(set(), fleet.expiring())

    def test_an_unhealthy_backend_is_not_ending_it_is_gone(self):
        fleet = self.make()
        self.ends_in(fleet, "101", 600)
        fleet.backends["101"].healthy = False
        self.assertEqual(set(), fleet.expiring())

    def test_the_move_stays_in_the_pool(self):
        """The other K3 backend is down: keep the ending one rather than switch models."""
        fleet = self.make()
        fleet.router._set_pin("hdr:c", "201", time.time())
        fleet.router._note_family("hdr:c", K3, time.time())
        self.ends_in(fleet, "201", 600)
        fleet.backends["202"].healthy = False
        self.assertEqual("201", self.route(fleet, "hdr:c"))
        self.assertEqual((0, 0), (fleet.router.relocated, fleet.router.family_waits))
        fleet.backends["202"].healthy = True
        self.assertEqual("202", self.route(fleet, "hdr:c"))

    def test_margin_zero_keeps_pins_until_the_backend_is_gone(self):
        fleet = self.make("--request-margin", "0")
        fleet.router._set_pin("hdr:d", "101", time.time())
        self.ends_in(fleet, "101", 60)
        self.assertEqual(set(), fleet.expiring())
        self.assertEqual("101", self.route(fleet, "hdr:d"))

    def test_the_default_handover_move_rate_is_six_per_minute(self):
        fleet = self.make()
        self.assertEqual(6.0, fleet.args.handover_move_rate)
        self.assertEqual(6.0, fleet.router.move_rate)

    def test_superseded_and_draining_backends_are_retiring(self):
        fleet = self.make()
        fleet.superseded.add("101")
        fleet.pools[K3].draining["201"] = time.time() + 3000
        self.assertEqual({"101", "201"}, fleet.retiring())
        fleet.backends["101"].healthy = False
        self.assertEqual({"201"}, fleet.retiring())

    def test_a_retiring_backend_hands_its_conversations_over_at_the_rate(self):
        fleet = self.make()
        now = time.time()
        fleet.router._set_pin("hdr:e", "101", now)
        fleet.router._set_pin("hdr:f", "101", now)
        fleet.superseded.add("101")
        # One move in the bucket; the next needs another 10 s.
        fleet.router._move_tokens, fleet.router._move_last = 1.0, now
        self.assertEqual("102", self.route(fleet, "hdr:e"))
        self.assertEqual("101", self.route(fleet, "hdr:f"))
        self.assertEqual((1, 0), (fleet.router.paced, fleet.router.relocated))

    def test_handover_move_rate_zero_disables_the_paced_move(self):
        fleet = self.make("--handover-move-rate", "0")
        now = time.time()
        fleet.router._set_pin("hdr:g", "101", now)
        fleet.superseded.add("101")
        fleet.router._move_tokens, fleet.router._move_last = 1.0, now
        self.assertEqual("101", self.route(fleet, "hdr:g"))
        self.assertEqual(0, fleet.router.paced)


class PoolDiscovery(PoolFixture):
    def test_backends_are_tagged_by_the_directory_they_registered_in(self):
        self.register(self.fleet_dir, "100")
        self.register(self.k3_dir, "200")
        fleet = self.fleet()
        fleet.discover()
        self.assertEqual(gateway.DEFAULT_POOL, fleet.backends["100"].pool)
        self.assertEqual(K3, fleet.backends["200"].pool)

    def test_a_job_id_registered_in_two_pools_stays_in_the_first(self):
        self.register(self.fleet_dir, "300")
        self.register(self.k3_dir, "300")
        fleet = self.fleet()
        with self.assertLogs(gateway.LOG, "WARNING"):
            fleet.discover()
        self.assertEqual(gateway.DEFAULT_POOL, fleet.backends["300"].pool)
        fleet.discover()  # and the sweep after that does not flap
        self.assertEqual(gateway.DEFAULT_POOL, fleet.backends["300"].pool)

    def test_a_lost_backend_is_remembered_by_its_own_pool(self):
        path = self.register(self.k3_dir, "200")
        fleet = self.fleet()
        fleet.discover()
        os.unlink(path)
        fleet.discover()
        self.assertIn("200", fleet.pools[K3].lost)
        self.assertNotIn("200", fleet.lost)

    def test_a_backend_registered_over_http_can_name_a_pool(self):
        fleet = self.fleet()

        def register(payload):
            body = json.dumps(payload).encode()

            async def call():
                reader = asyncio.StreamReader()
                reader.feed_data(body)
                reader.feed_eof()
                return await gateway.Gateway(fleet).control(
                    "/_gateway/backend", b"", reader, [("content-length", str(len(body)))]
                )

            return asyncio.run(call())

        code, reply = register(
            {"job_id": "250", "url": "http://127.0.0.1:9", "pool": K3, "probe": False}
        )
        self.assertEqual(200, code, reply)
        self.assertTrue(os.path.exists(os.path.join(self.k3_dir, "250.json")))
        self.assertFalse(os.path.exists(os.path.join(self.fleet_dir, "250.json")))
        self.assertEqual(K3, fleet.backends["250"].pool)
        code, reply = register(
            {"job_id": "251", "url": "http://127.0.0.1:9", "pool": "nope", "probe": False}
        )
        self.assertEqual(400, code, reply)


class PoolSupervision(PoolFixture):
    """Each pool is supervised against its own fleet config, or not at all."""

    def sweep(self, fleet, squeue=("GONE", "")):
        calls = {"fleetctl": [], "serve_sh": [], "squeue": []}

        async def fake_fleetctl(view, *argv):
            calls["fleetctl"].append((view.args.fleet_config,) + argv)
            return 0, ""

        async def fake_serve_sh(view, *argv):
            calls["serve_sh"].append(argv)
            return 0, ""

        async def fake_status(job_id):
            calls["squeue"].append(job_id)
            return squeue

        saved = (gateway.run_fleetctl, gateway.run_serve_sh, gateway.slurm_job_status)
        gateway.run_fleetctl, gateway.run_serve_sh = fake_fleetctl, fake_serve_sh
        gateway.slurm_job_status = fake_status
        try:
            asyncio.run(gateway.supervise(fleet))
        finally:
            (gateway.run_fleetctl, gateway.run_serve_sh, gateway.slurm_job_status) = saved
        return calls

    def relay_fleet(self, **kwargs):
        return self.fleet(
            "--yaml",
            self.glm_config,
            "--relay-per-instance",
            "--fleet-config",
            self.glm_config,
            "--lead-time",
            "3300",
            k3_config=True,
            **kwargs,
        )

    def test_a_long_lived_duplicate_drains_within_the_lead_time(self):
        """In production 10-16, a second h00 job superseded at 04:16Z kept serving for hours.

        Its reclaim deadline was its own end, a week away, and pinned
        conversations only move --request-margin before that deadline.
        """
        fleet = self.relay_fleet()
        week = 7 * 86400
        self.backend(fleet, "300", gateway.DEFAULT_POOL, label="h00", end_in=week - 300)
        self.backend(fleet, "301", gateway.DEFAULT_POOL, label="h00", end_in=week)
        # Still serving its pinned conversations, so it is not reclaimed yet.
        fleet.inflight["300"] = 6
        fleet.elect()
        for _ in range(2):
            self.sweep(fleet, squeue=("RUNNING", "None"))
        self.assertIn("300", fleet.draining)
        self.assertLessEqual(fleet.draining["300"], time.time() + 3300 + 5, fleet.draining)
        later = time.time() + 3300 - 899
        self.assertIn(
            "300", fleet.expiring(now=later), "pins must leave --request-margin before the deadline"
        )

    def test_a_relay_predecessor_keeps_its_own_end_as_its_deadline(self):
        fleet = self.relay_fleet()
        self.backend(fleet, "310", gateway.DEFAULT_POOL, label="h01", end_in=1800)
        self.backend(fleet, "311", gateway.DEFAULT_POOL, label="h01", end_in=7200)
        fleet.inflight["310"] = 6
        fleet.elect()
        for _ in range(2):
            self.sweep(fleet, squeue=("RUNNING", "None"))
        self.assertIn("310", fleet.draining)
        self.assertEqual(fleet.draining["310"], fleet.backends["310"].end_time - 60)

    def test_the_election_is_per_pool(self):
        """A K3 backend outliving every GLM one is not GLM's successor.

        The election is lifecycle state -- it decides what gets superseded,
        drained and quit -- so it stays per pool even though routing does not.
        """
        fleet = self.fleet(k3_config=True)
        self.backend(fleet, "100", gateway.DEFAULT_POOL, end_in=3600)
        self.backend(fleet, "200", K3, end_in=90000)
        fleet.elect()
        self.assertEqual("100", fleet.active)
        self.assertEqual("200", fleet.pools[K3].active)
        self.assertEqual(set(), fleet.superseded)
        self.assertEqual(set(), fleet.pools[K3].superseded)

    def test_a_shared_instance_label_is_not_a_replacement_across_pools(self):
        """GLM i00 and K3 i00 are two instances, and draining one for the other is fatal.

        Relay groups jobs by the label at the end of the run directory, so with
        one table the longer-lived K3 i00 would supersede GLM i00 -- which the
        drain then reclaims with `serve.sh quit`.
        """
        fleet = self.relay_fleet()
        self.backend(fleet, "100", gateway.DEFAULT_POOL, label="i00", end_in=600)
        self.backend(fleet, "200", K3, label="i00", end_in=90000)
        calls = self.sweep(fleet)
        self.assertNotIn("100", fleet.superseded)
        self.assertNotIn("100", fleet.draining)
        self.assertNotIn("100", fleet.pools[K3].superseded)
        self.assertEqual([], [c for c in calls["serve_sh"] if c[:1] == ("quit",)], calls)
        # GLM i00 is due, and is rolled through GLM's own fleet file.
        self.assertIn((self.glm_config, "up", "--only", "i00", "--force"), calls["fleetctl"])
        self.assertNotIn((self.k3_config, "up", "--only", "i00", "--force"), calls["fleetctl"])

    def test_walltime_relay_rolls_each_pool_against_its_own_config(self):
        fleet = self.relay_fleet()
        self.backend(fleet, "100", gateway.DEFAULT_POOL, label="i00", end_in=600)
        self.backend(fleet, "200", K3, label="k00", end_in=600)
        calls = self.sweep(fleet)
        self.assertEqual(
            sorted(
                [
                    (self.glm_config, "up", "--only", "i00", "--force"),
                    (self.k3_config, "up", "--only", "k00", "--force"),
                ]
            ),
            sorted(calls["fleetctl"]),
        )

    def test_a_lost_backend_is_recovered_through_its_own_pools_config(self):
        fleet = self.fleet("--fleet-config", self.glm_config, k3_config=True)
        long_ago = time.time() - 3600
        fleet.lost["100"] = ("/var/runs/tester_100612_100_fleet_model-a_i00", long_ago)
        fleet.pools[K3].lost["200"] = ("/var/runs/tester_100612_200_fleet_model-b_k00", long_ago)
        calls = self.sweep(fleet)
        self.assertEqual(
            sorted([(self.glm_config, "up"), (self.k3_config, "up")]), sorted(calls["fleetctl"])
        )

    def test_a_configured_pools_exited_backend_is_revived_in_place(self):
        fleet = self.fleet(k3_config=True)
        self.backend(fleet, "100", gateway.DEFAULT_POOL)
        state = "attempt 1 exited with status 1; allocation retained"
        dead = self.backend(
            fleet,
            "200",
            K3,
            healthy=False,
            state=state,
        )
        calls = self.sweep(fleet)
        self.assertEqual(
            [("restart", dead.run_dir, "--if-state", state, "--run-id", "--no-run-id")],
            calls["serve_sh"],
        )

    def test_an_unconfigured_pool_is_left_alone(self):
        fleet = self.fleet("--fleet-config", self.glm_config, k3_config=False)
        state = "stopped; allocation retained"
        glm_dead = self.backend(fleet, "100", gateway.DEFAULT_POOL, healthy=False, state=state)
        self.backend(fleet, "200", K3, healthy=False, state=state)
        fleet.pools[K3].lost["201"] = ("/var/runs/x_201_fleet_model-b_k01", time.time() - 3600)
        calls = self.sweep(fleet)
        self.assertEqual(
            [("restart", glm_dead.run_dir, "--if-state", state, "--run-id", "--no-run-id")],
            calls["serve_sh"],
        )
        self.assertEqual([], calls["fleetctl"])
        self.assertEqual([], calls["squeue"])

    def test_startup_checks_each_pools_recovery(self):
        fleet = self.fleet("--fleet-config", self.glm_config, k3_config=True)
        seen = []

        async def fake_fleetctl(view, *argv):
            seen.append((view.args.fleet_config,) + argv)
            return 0, ""

        async def fake_slurm(*argv):
            return 0, ""

        saved = gateway.run_fleetctl, gateway.run_slurm_command
        gateway.run_fleetctl, gateway.run_slurm_command = fake_fleetctl, fake_slurm
        try:
            asyncio.run(gateway.check_recovery(fleet))
        finally:
            gateway.run_fleetctl, gateway.run_slurm_command = saved
        self.assertEqual(
            sorted([(self.glm_config, "status"), (self.k3_config, "status")]), sorted(seen)
        )

    def test_stop_server_releases_only_the_default_pool(self):
        """The default pool's lifecycle endpoints must not stop jobs another pool's config owns."""
        fleet = self.fleet(k3_config=True)
        fleet.users = {"tester"}
        glm = self.backend(fleet, "100", gateway.DEFAULT_POOL)
        self.backend(fleet, "200", K3)
        self.assertTrue(fleet.supervisor_lock.acquire())
        self.addCleanup(fleet.supervisor_lock.release)
        quits = []

        async def fake_serve_sh(view, *argv):
            quits.append(argv)
            return 0, ""

        writer = _CapturingWriter()
        saved = gateway.run_serve_sh
        gateway.run_serve_sh = fake_serve_sh
        try:
            asyncio.run(
                gateway.Gateway(fleet).serve_introspection(
                    "POST",
                    "/_gateway/stop_server",
                    [("x-api-key", "tester")],
                    b"",
                    None,
                    writer,
                )
            )
        finally:
            gateway.run_serve_sh = saved
        self.assertEqual(200, writer.status(), writer.data)
        self.assertEqual([("quit", glm.run_dir)], quits)
        self.assertEqual(["100"], writer.json()["released"])


class DefaultOnlyBehaviour(PoolFixture):
    """With no extra pool configured, nothing a client or an operator reads may change.

    The production data-gen gateway is handed over to this code, so the shape
    of what it reports is pinned key for key, not just "still works".
    """

    FLEET_KEYS = {
        "active",
        "pending_successor",
        "mirroring",
        "mirror_stats",
        "mirror_targets",
        "backends",
        "routing",
    }
    BACKEND_KEYS = {
        "url",
        "healthy",
        "healthy_for_s",
        "probe_timeouts",
        "state",
        "ends_at",
        "ends_in_s",
        "last_beat_s",
        "inflight",
        "conversations",
        "accepting",
        "superseded",
        "revived",
        "draining",
        # Added with --request-margin, for every gateway alike: whether pinned
        # conversations are moving off this backend.
        "expiring",
    }
    ROUTING_KEYS = {
        "enabled",
        "policy",
        "key_sources",
        "manual_pins",
        "paused",
        "state_file",
        "pinned",
        "hits",
        "misses",
        "rehomed",
        "relocated",
        "paced",
        "move_rate",
        "hold_no_backend",
        "accepting",
        "serving",
        "expiring",
        "retiring",
    }
    HEALTH_KEYS = {"status", "deployment", "active", "pending", "uptime_s"}

    def plain_backend(self, fleet, job_id):
        now = time.time()
        backend = gateway.Backend(
            {
                "job_id": job_id,
                "url": "http://127.0.0.1:9100",
                "run_dir": "/var/runs/%s" % job_id,
                "state": "running attempt 1",
                "end_time": now + 86400,
                "heartbeat": now,
            }
        )
        backend.healthy = True
        backend.healthy_since = now - 60
        fleet.backends[job_id] = backend
        return backend

    def introspect(self, fleet, path):
        fleet.users = {"tester"}
        writer = _CapturingWriter()
        asyncio.run(
            gateway.Gateway(fleet).serve_introspection(
                "GET", path, [("x-api-key", "tester")], b"", None, writer
            )
        )
        return writer.json()

    def test_the_fleet_report_has_exactly_the_keys_it_always_had(self):
        fleet = gateway.Fleet(self.args("--router-state", "", pool=False))
        self.plain_backend(fleet, "100")
        payload = self.introspect(fleet, "/_gateway/fleet")
        self.assertEqual(self.FLEET_KEYS, set(payload))
        self.assertEqual(self.BACKEND_KEYS, set(payload["backends"]["100"]))
        self.assertEqual(self.ROUTING_KEYS, set(payload["routing"]))

    def test_health_has_exactly_the_keys_it_always_had(self):
        fleet = gateway.Fleet(self.args("--router-state", "", pool=False))
        self.plain_backend(fleet, "100")
        fleet.elect()
        payload = self.introspect(fleet, "/_gateway/health")
        self.assertEqual(self.HEALTH_KEYS, set(payload))
        self.assertEqual("ok", payload["status"])

    def test_every_backend_is_in_the_default_pool(self):
        self.register(self.fleet_dir, "100")
        self.register(self.k3_dir, "200")  # a directory nobody configured
        fleet = gateway.Fleet(self.args("--router-state", "", pool=False))
        fleet.discover()
        self.assertEqual(["100"], sorted(fleet.backends))
        self.assertEqual("default", getattr(fleet.backends["100"], "pool", "default"))


class ReviewHardeningTests(PoolFixture):
    """Regression tests for lifecycle auth, lock-gated saves, run_dir trust, head timeout, and fleetctl."""

    def _load_fleetctl(self):
        import importlib.machinery
        import importlib.util

        path = os.path.join(_PARENT, "slurm", "fleetctl")
        loader = importlib.machinery.SourceFileLoader("fleetctl_under_test", path)
        spec = importlib.util.spec_from_loader(loader.name, loader)
        module = importlib.util.module_from_spec(spec)
        loader.exec_module(module)
        return module

    def test_lifecycle_endpoints_require_authorized_caller_and_keep_lock_check(self):
        fleet = self.fleet()
        fleet.users = {"operator"}
        invoked = []

        async def fake_start(_view):
            invoked.append("start")
            return 200, {"action": "adopted"}

        async def fake_stop(_view):
            invoked.append("stop")
            return 200, {"action": "stopped"}

        saved = (gateway.start_server, gateway.stop_server)
        gateway.start_server, gateway.stop_server = fake_start, fake_stop
        try:
            gw = gateway.Gateway(fleet)
            for path in ("/_gateway/start_server", "/_gateway/stop_server"):
                for hdrs in ([], [("x-api-key", "intruder")]):
                    writer = _CapturingWriter()
                    asyncio.run(gw.serve_introspection("POST", path, hdrs, b"", None, writer))
                    self.assertEqual(401, writer.status(), (path, hdrs, writer.data))
            self.assertEqual([], invoked)

            # Authorized without holding the supervisor lock -> still refused with 409.
            writer = _CapturingWriter()
            asyncio.run(
                gw.serve_introspection(
                    "POST",
                    "/_gateway/stop_server",
                    [("x-api-key", "operator")],
                    b"",
                    None,
                    writer,
                )
            )
            self.assertEqual(409, writer.status(), writer.data)
            self.assertEqual([], invoked)

            # Authorized + lock held -> succeeds.
            self.assertTrue(fleet.supervisor_lock.acquire())
            self.addCleanup(fleet.supervisor_lock.release)
            writer = _CapturingWriter()
            asyncio.run(
                gw.serve_introspection(
                    "POST",
                    "/_gateway/start_server",
                    [("x-api-key", "operator")],
                    b"",
                    None,
                    writer,
                )
            )
            self.assertEqual(200, writer.status(), writer.data)
            self.assertEqual(["start"], invoked)
        finally:
            gateway.start_server, gateway.stop_server = saved

    def test_control_pin_saves_respect_supervisor_lock_and_use_worker_thread(self):
        state_path = os.path.join(self.tmp, "router_state.json")
        fleet = gateway.Fleet(self.args("--router-state", state_path))
        self.backend(fleet, "100", gateway.DEFAULT_POOL)
        thread_calls = []
        orig_in_thread = gateway.in_thread

        async def recording_in_thread(fn, *args, **kwargs):
            thread_calls.append(fn.__name__)
            return await orig_in_thread(fn, *args, **kwargs)

        gateway.in_thread = recording_in_thread
        try:
            # Lock not held: control mutation leaves file unwritten and keeps dirty=True.
            payload = json.dumps({"conversation": "c1", "backend": "100"}).encode()

            async def post_pin():
                reader = asyncio.StreamReader()
                reader.feed_data(payload)
                reader.feed_eof()
                return await gateway.Gateway(fleet).control(
                    "/_gateway/pin", b"", reader, [("content-length", str(len(payload)))]
                )

            code, _ = asyncio.run(post_pin())
            self.assertEqual(200, code)
            self.assertFalse(os.path.exists(state_path))
            self.assertTrue(fleet.router.dirty)
            self.assertEqual([], thread_calls)

            # Lock held: control mutation persists via in_thread.
            self.assertTrue(fleet.supervisor_lock.acquire())
            self.addCleanup(fleet.supervisor_lock.release)
            code, _ = asyncio.run(post_pin())
            self.assertEqual(200, code)
            self.assertTrue(os.path.exists(state_path))
            self.assertFalse(fleet.router.dirty)
            self.assertEqual(["write_snapshot"], thread_calls)
        finally:
            gateway.in_thread = orig_in_thread

    def test_http_backend_registration_cannot_supply_run_dir_or_overwrite_managed_backend(self):
        fleet = self.fleet()
        self.register(self.fleet_dir, "100")
        fleet.discover()
        self.assertFalse(fleet.backends["100"].manual)

        def post_backend(payload):
            raw = json.dumps(payload).encode()

            async def call():
                reader = asyncio.StreamReader()
                reader.feed_data(raw)
                reader.feed_eof()
                return await gateway.Gateway(fleet).control(
                    "/_gateway/backend", b"", reader, [("content-length", str(len(raw)))]
                )

            return asyncio.run(call())

        # Cannot overwrite a filesystem-managed backend over HTTP.
        code, reply = post_backend(
            {
                "job_id": "100",
                "url": "http://127.0.0.1:9999",
                "run_dir": "/victim/run",
                "probe": False,
            }
        )
        self.assertEqual(409, code, reply)

        # New HTTP registration strips run_dir and supervisor never calls serve.sh on it.
        code, reply = post_backend(
            {
                "job_id": "250",
                "url": "http://127.0.0.1:9998",
                "run_dir": "/victim/run",
                "state": "stopped; exited with status 1",
                "probe": False,
            }
        )
        self.assertEqual(200, code, reply)
        self.assertEqual("", fleet.backends["250"].run_dir)
        self.assertTrue(fleet.backends["250"].manual)
        self.assertEqual("", gateway.trusted_run_dir(fleet, fleet.backends["250"]))

        serve_calls = []

        async def fake_serve_sh(_view, *argv):
            serve_calls.append(argv)
            return 0, ""

        saved = gateway.run_serve_sh
        gateway.run_serve_sh = fake_serve_sh
        try:
            asyncio.run(gateway.revive_dead_backends(fleet, time.time()))
        finally:
            gateway.run_serve_sh = saved
        self.assertEqual([], serve_calls)

    def test_client_request_head_deadline_closes_stalled_socket(self):
        fleet = self.fleet("--client-head-timeout", "0.05")
        fleet.users = {"tester"}

        class _ClosingWriter(_CapturingWriter):
            def __init__(self):
                super().__init__()
                self.closed = False

            def get_extra_info(self, name, default=None):
                return ("127.0.0.1", 0) if name == "peername" else default

            def close(self):
                self.closed = True

            async def wait_closed(self):
                return None

        async def run():
            reader = asyncio.StreamReader()
            reader.feed_data(b"GET /v1/models HTTP/1.1\r\nHost: x\r\n")  # never terminated
            writer = _ClosingWriter()
            await asyncio.wait_for(gateway.Gateway(fleet)._handle(reader, writer), timeout=2.0)
            return writer

        writer = asyncio.run(run())
        self.assertTrue(writer.closed)
        self.assertEqual(b"", writer.data)

    def test_fleetctl_answers_uses_v1_models_probe_not_health(self):
        import http.server
        import threading

        fleetctl = self._load_fleetctl()
        self.assertEqual("/v1/models", fleetctl.PROBE_PATH)

        class _HealthOnly(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                code = 200 if self.path == "/health" else 404
                self.send_response(code)
                self.end_headers()

        class _ModelsReady(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                code = 200 if self.path == "/v1/models" else 404
                self.send_response(code)
                self.end_headers()

        redirect_hits = []

        class _ModelsRedirect(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                if self.path == "/v1/models":
                    self.send_response(302)
                    self.send_header("Location", "/ready")
                    self.end_headers()
                    return
                redirect_hits.append(self.path)
                self.send_response(200)
                self.end_headers()

        for handler, expected in (
            (_HealthOnly, False),
            (_ModelsRedirect, False),
            (_ModelsReady, True),
        ):
            srv = http.server.HTTPServer(("127.0.0.1", 0), handler)
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                url = "http://127.0.0.1:%d" % srv.server_address[1]
                self.assertEqual(expected, fleetctl.answers(url, timeout=2))
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=2)
        self.assertEqual([], redirect_hits)

    def test_fleetctl_roll_reports_scancel_failures_and_exits_nonzero(self):
        import subprocess
        from unittest import mock

        fleetctl = self._load_fleetctl()
        cfg = {"instances": [{"name": "a"}]}
        args = argparse.Namespace(config="fleet.yaml", names=["a"], dry_run=False, timeout=10)
        scancel_calls = []

        def fake_run(cmd, **kwargs):
            scancel_calls.append(cmd)
            if cmd == ["scancel", "101"]:
                return subprocess.CompletedProcess(cmd, 1, "", "Invalid job id specified")
            return subprocess.CompletedProcess(cmd, 0, "", "")

        with (
            mock.patch.object(fleetctl, "load", return_value=cfg),
            mock.patch.object(fleetctl, "squeue", return_value={"101": {}, "102": {}}),
            mock.patch.object(fleetctl, "instance_of", return_value="a"),
            mock.patch.object(fleetctl, "submit_chain", return_value="200"),
            mock.patch.object(fleetctl, "wait_serving", return_value=True),
            mock.patch.object(fleetctl.subprocess, "run", side_effect=fake_run),
        ):
            with self.assertRaises(fleetctl.FleetError) as ctx:
                fleetctl.cmd_roll(args)
        self.assertEqual([["scancel", "101"], ["scancel", "102"]], scancel_calls)
        self.assertIn("101", str(ctx.exception))
        self.assertIn("Invalid job id specified", str(ctx.exception))

    def test_http_registration_respects_undiscovered_and_concurrent_managed_files(self):
        fleet = self.fleet()
        # Managed file exists on disk BEFORE discover() runs -> still 409.
        self.register(self.fleet_dir, "300")

        def post_backend(payload):
            raw = json.dumps(payload).encode()

            async def call():
                reader = asyncio.StreamReader()
                reader.feed_data(raw)
                reader.feed_eof()
                return await gateway.Gateway(fleet).control(
                    "/_gateway/backend", b"", reader, [("content-length", str(len(raw)))]
                )

            return asyncio.run(call())

        code, reply = post_backend(
            {"job_id": "300", "url": "http://127.0.0.1:9997", "probe": False}
        )
        self.assertEqual(409, code, reply)

        # Managed file arrives DURING await probe() -> still 409 and file preserved.
        async def probe_while_managed_arrives(_candidate, _timeout):
            self.register(self.fleet_dir, "301")
            return "ok"

        saved_probe = gateway.probe
        gateway.probe = probe_while_managed_arrives
        try:
            code, reply = post_backend(
                {"job_id": "301", "url": "http://127.0.0.1:9996", "probe": True}
            )
        finally:
            gateway.probe = saved_probe
        self.assertEqual(409, code, reply)
        with open(os.path.join(self.fleet_dir, "301.json")) as handle:
            disk = json.load(handle)
        self.assertFalse(disk.get("manual"))
        self.assertEqual("/var/runs/301", disk["run_dir"])

        # Updating an existing manual registration serializes with controller
        # ownership via `<reg>.lock`: if the controller holds the lock and
        # publishes a managed file first, the HTTP update gets 409.
        import fcntl

        import gateway.proxy as proxy_mod

        code, reply = post_backend(
            {"job_id": "302", "url": "http://127.0.0.1:9994", "probe": False}
        )
        self.assertEqual(200, code, reply)
        reg_302 = os.path.join(self.fleet_dir, "302.json")
        lock_fd = os.open(reg_302 + ".lock", os.O_RDWR | os.O_CREAT, 0o644)
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        unlocked = False
        try:

            async def run_contended_update():
                nonlocal unlocked
                contending = threading.Event()
                lock_stat = os.fstat(lock_fd)
                orig_flock = fcntl.flock

                def observing_flock(fd, op):
                    if fd != lock_fd and op == fcntl.LOCK_EX:
                        st = os.fstat(fd)
                        if (st.st_dev, st.st_ino) == (lock_stat.st_dev, lock_stat.st_ino):
                            try:
                                orig_flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            except BlockingIOError:
                                contending.set()
                            else:
                                orig_flock(fd, fcntl.LOCK_UN)
                                raise AssertionError("expected flock contention on held lock")
                    return orig_flock(fd, op)

                raw = json.dumps(
                    {"job_id": "302", "url": "http://127.0.0.1:9993", "probe": False}
                ).encode()
                reader = asyncio.StreamReader()
                reader.feed_data(raw)
                reader.feed_eof()
                with mock.patch.object(proxy_mod.fcntl, "flock", side_effect=observing_flock):
                    task = asyncio.create_task(
                        gateway.Gateway(fleet).control(
                            "/_gateway/backend", b"", reader, [("content-length", str(len(raw)))]
                        )
                    )
                    try:
                        self.assertTrue(await asyncio.to_thread(contending.wait, 5.0))
                        self.assertFalse(task.done())
                        # Controller publishes managed file while holding `<reg>.lock`, then unlocks.
                        self.register(self.fleet_dir, "302")
                    finally:
                        if not unlocked:
                            orig_flock(lock_fd, fcntl.LOCK_UN)
                            unlocked = True
                    return await asyncio.wait_for(task, timeout=5.0)

            code, reply = asyncio.run(run_contended_update())
        finally:
            if not unlocked:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)
        self.assertEqual(409, code, reply)
        with open(reg_302) as handle:
            disk = json.load(handle)
        self.assertFalse(disk.get("manual"))
        self.assertEqual("/var/runs/302", disk["run_dir"])

    def test_http_backend_remove_refuses_managed_and_concurrent_takeover(self):
        import gateway.proxy as proxy_mod

        fleet = self.fleet()

        def post_control(path, payload):
            raw = json.dumps(payload).encode()

            async def call():
                reader = asyncio.StreamReader()
                reader.feed_data(raw)
                reader.feed_eof()
                return await gateway.Gateway(fleet).control(
                    path, b"", reader, [("content-length", str(len(raw)))]
                )

            return asyncio.run(call())

        # Already-managed backend cannot be removed over HTTP.
        self.register(self.fleet_dir, "303")
        fleet.discover()
        code, reply = post_control("/_gateway/backend/remove", {"job_id": "303", "force": True})
        self.assertEqual(409, code, reply)
        self.assertTrue(os.path.exists(os.path.join(self.fleet_dir, "303.json")))

        # Manual backend taken over by controller while remove awaits save_router_state:
        # remove must return 409, restore pause state, and leave the managed file intact.
        code, reply = post_control(
            "/_gateway/backend",
            {"job_id": "304", "url": "http://127.0.0.1:9992", "probe": False},
        )
        self.assertEqual(200, code, reply)
        reg_304 = os.path.join(self.fleet_dir, "304.json")

        async def run_takeover_during_remove():
            waiting = asyncio.Event()
            resume = asyncio.Event()
            calls = 0

            async def slow_save(_fleet):
                nonlocal calls
                calls += 1
                if calls == 1:
                    waiting.set()
                    await resume.wait()

            raw = json.dumps({"job_id": "304", "force": True}).encode()
            reader = asyncio.StreamReader()
            reader.feed_data(raw)
            reader.feed_eof()
            with mock.patch.object(proxy_mod, "save_router_state", side_effect=slow_save):
                task = asyncio.create_task(
                    gateway.Gateway(fleet).control(
                        "/_gateway/backend/remove",
                        b"",
                        reader,
                        [("content-length", str(len(raw)))],
                    )
                )
                await asyncio.wait_for(waiting.wait(), 2)
                self.register(self.fleet_dir, "304")
                fleet.discover()
                self.assertFalse(fleet.backends["304"].manual)
                resume.set()
                return await task

        code, reply = asyncio.run(run_takeover_during_remove())
        self.assertEqual(409, code, reply)
        self.assertTrue(os.path.exists(reg_304))
        self.assertNotIn("304", fleet.router.paused)
        with open(reg_304) as handle:
            disk = json.load(handle)
        self.assertFalse(disk.get("manual"))
        self.assertEqual("/var/runs/304", disk["run_dir"])

    def test_serve_sh_fleet_helpers_skip_mutation_and_stay_alive_when_flock_fails(self):
        import subprocess

        serve_sh = os.path.join(_PARENT, "slurm", "serve.sh")
        with open(serve_sh) as handle:
            text = handle.read()
        defs = "".join(
            text[text.index(name + "() {") :].split("\n}", 1)[0] + "\n}\n"
            for name in ("write_fleet", "clear_fleet")
        )
        for action in ("write_fleet", "clear_fleet"):
            reg = os.path.join(self.fleet_dir, "lockfail_%s.json" % action)
            with open(reg, "w") as handle:
                handle.write("sentinel")
            script = (
                "set -euo pipefail\n"
                + defs
                + 'FLEET_FILE="$1"\n'
                + 'CONTROL_DIR="$2" SLURM_JOB_ID=42 FLEET_URL=http://127.0.0.1:8000 RUN_DIR="$2" FLEET_END_TIME=0\n'
                + "flock() { return 73; }\n"
                + action
                + "\necho survived\n"
            )
            proc = subprocess.run(
                ["bash", "-c", script, "bash", reg, self.tmp],
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            )
            self.assertEqual(0, proc.returncode, f"{action}: {proc.stderr}")
            self.assertEqual("survived", proc.stdout.strip(), f"{action}: unexpected stdout")
            self.assertTrue(os.path.exists(reg), f"{action}: registration file removed")
            with open(reg) as handle:
                self.assertEqual("sentinel", handle.read(), f"{action}: registration modified")

    def test_stop_server_skips_manual_backends_for_quit_and_scancel(self):
        fleet = self.fleet()
        self.backend(fleet, "100", gateway.DEFAULT_POOL)
        manual_backend = gateway.Backend(
            {
                "job_id": "999999",
                "url": "http://127.0.0.1:9995",
                "run_dir": "",
                "state": "registered by hand",
                "end_time": 0,
                "heartbeat": time.time(),
                "manual": True,
            },
            pool=gateway.DEFAULT_POOL,
        )
        fleet.backends["999999"] = manual_backend
        serve_calls = []
        slurm_calls = []

        async def fake_serve_sh(_view, *argv):
            serve_calls.append(argv)
            return 0, ""

        async def fake_slurm(*argv):
            slurm_calls.append(argv)
            return 0, ""

        saved = (gateway.run_serve_sh, gateway.run_slurm_command)
        gateway.run_serve_sh, gateway.run_slurm_command = fake_serve_sh, fake_slurm
        try:
            code, reply = asyncio.run(gateway.stop_server(fleet.lifecycle_view()))
        finally:
            gateway.run_serve_sh, gateway.run_slurm_command = saved
        self.assertEqual(200, code, reply)
        self.assertEqual(["100"], reply["released"])
        self.assertEqual([("quit", fleet.backends["100"].run_dir)], serve_calls)
        self.assertEqual([], slurm_calls)

    def test_manual_backend_transitions_to_managed_on_controller_refresh(self):
        fleet = self.fleet()
        fleet.backends["400"] = gateway.Backend(
            {
                "job_id": "400",
                "url": "http://127.0.0.1:9400",
                "run_dir": "",
                "state": "registered by hand",
                "end_time": 0,
                "heartbeat": time.time(),
                "manual": True,
            },
            pool=gateway.DEFAULT_POOL,
        )
        fleet.backends["400"].healthy = True
        self.assertTrue(fleet.backends["400"].manual)
        self.assertEqual("", gateway.trusted_run_dir(fleet, fleet.backends["400"]))

        # Controller writes its normal filesystem record (which omits "manual").
        # Transitioning from manual -> managed MUST reset health so the managed
        # backend re-passes probes before serving traffic.
        self.register(self.fleet_dir, "400")
        fleet.discover()
        self.assertFalse(fleet.backends["400"].manual)
        self.assertFalse(fleet.backends["400"].healthy)
        self.assertEqual("/var/runs/400", gateway.trusted_run_dir(fleet, fleet.backends["400"]))

    def test_handover_release_lock_drains_inflight_router_state_writes(self):
        state_path = os.path.join(self.tmp, "router_state.json")
        fleet = gateway.Fleet(self.args("--router-state", state_path))
        self.assertTrue(fleet.supervisor_lock.acquire())
        self.addCleanup(fleet.supervisor_lock.release)
        handover = gateway.Handover(fleet)
        handover.successor_pid = 12345

        events = []
        write_started = asyncio.Event()
        wait_entered = asyncio.Event()
        allow_write_finish = asyncio.Event()
        orig_in_thread = gateway.in_thread
        orig_wait_pending = fleet.router.wait_pending_saves

        async def blocking_in_thread(fn, *args, **kwargs):
            write_started.set()
            await allow_write_finish.wait()
            res = await orig_in_thread(fn, *args, **kwargs)
            events.append("write_done")
            return res

        async def signalling_wait_pending(timeout=None):
            wait_entered.set()
            return await orig_wait_pending(timeout=timeout)

        orig_release = fleet.supervisor_lock.release

        def recording_release(*args, **kwargs):
            events.append("lock_released")
            return orig_release(*args, **kwargs)

        gateway.in_thread = blocking_in_thread
        fleet.router.wait_pending_saves = signalling_wait_pending
        fleet.supervisor_lock.release = recording_release
        try:

            async def run():
                try:
                    fleet.router.dirty = True
                    save_task = asyncio.create_task(gateway.save_router_state(fleet))
                    await asyncio.wait_for(write_started.wait(), timeout=2.0)
                    release_task = asyncio.create_task(handover._release_lock())
                    await asyncio.wait_for(wait_entered.wait(), timeout=2.0)
                    # Lock is retired so no new saves can start, and flock is NOT released yet.
                    self.assertFalse(gateway.may_save_router_state(fleet))
                    self.assertFalse(release_task.done())
                    self.assertEqual([], events)
                    # Once the in-flight write finishes, release completes strictly after it.
                    allow_write_finish.set()
                    await asyncio.wait_for(asyncio.gather(save_task, release_task), timeout=2.0)
                finally:
                    allow_write_finish.set()

            asyncio.run(run())
        finally:
            gateway.in_thread = orig_in_thread
            fleet.router.wait_pending_saves = orig_wait_pending
            fleet.supervisor_lock.release = orig_release
        self.assertEqual(["write_done", "lock_released"], events)

    def test_handover_release_lock_waits_for_worker_thread_even_if_caller_cancelled(self):
        state_path = os.path.join(self.tmp, "router_state_cancel.json")
        fleet = gateway.Fleet(self.args("--router-state", state_path))
        self.assertTrue(fleet.supervisor_lock.acquire())
        self.addCleanup(fleet.supervisor_lock.release)
        handover = gateway.Handover(fleet)
        handover.successor_pid = 12345

        events = []
        started = threading.Event()
        allow_finish = threading.Event()
        wait_entered = asyncio.Event()
        gate_timed_out = []
        orig_write = fleet.router.write_snapshot
        orig_wait_pending = fleet.router.wait_pending_saves

        def delayed_write(state, fsync=False):
            started.set()
            if not allow_finish.wait(5.0):
                gate_timed_out.append(True)
                raise TimeoutError("worker gate timed out")
            orig_write(state, fsync=fsync)
            events.append("write_done")

        async def signalling_wait_pending(timeout=None):
            wait_entered.set()
            return await orig_wait_pending(timeout=timeout)

        orig_release = fleet.supervisor_lock.release

        def recording_release(*args, **kwargs):
            events.append("lock_released")
            return orig_release(*args, **kwargs)

        fleet.router.write_snapshot = delayed_write
        fleet.router.wait_pending_saves = signalling_wait_pending
        fleet.supervisor_lock.release = recording_release
        try:

            async def run():
                try:
                    fleet.router.dirty = True
                    save_task = asyncio.create_task(gateway.save_router_state(fleet))
                    self.assertTrue(await asyncio.to_thread(started.wait, 2.0))
                    # Cancel the caller coroutine while the worker thread is still blocked.
                    save_task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await save_task
                    release_task = asyncio.create_task(handover._release_lock())
                    await asyncio.wait_for(wait_entered.wait(), timeout=2.0)
                    # Worker thread has not finished yet -> flock must still be held!
                    self.assertFalse(release_task.done())
                    self.assertTrue(fleet.supervisor_lock.held)
                    self.assertEqual([], events)
                    allow_finish.set()
                    await asyncio.wait_for(release_task, timeout=2.0)
                finally:
                    allow_finish.set()

            asyncio.run(run())
        finally:
            allow_finish.set()
            fleet.router.write_snapshot = orig_write
            fleet.router.wait_pending_saves = orig_wait_pending
            fleet.supervisor_lock.release = orig_release
        self.assertEqual([], gate_timed_out)
        self.assertEqual(["write_done", "lock_released"], events)

    def test_client_head_timeout_rejects_invalid_and_accepts_valid_values(self):
        for bad in ("nan", "inf", "-inf", "-1"):
            with self.assertRaises(SystemExit):
                self.args("--client-head-timeout", bad)
        self.assertEqual(0.0, self.args("--client-head-timeout", "0").client_head_timeout)
        self.assertEqual(5.5, self.args("--client-head-timeout", "5.5").client_head_timeout)

    def test_mirror_auto_disable_persistence_respects_supervisor_lock_and_releases_slot(self):
        import gateway.mirror as mirror_mod

        state_path = os.path.join(self.tmp, "mirror_state.json")
        fleet = gateway.Fleet(
            self.args(
                "--router-state",
                state_path,
                "--mirror-max-misses",
                "1",
                "--mirror-concurrency",
                "1",
            )
        )
        target = ("127.0.0.1", 19999)
        healthy_target = ("127.0.0.1", 19998)
        fleet.router.mirrors["100"] = [target]
        fleet.router.mirrors["200"] = [healthy_target]
        fleet.router.dirty = True
        fleet.router.save()
        with open(state_path, "rb") as handle:
            seeded_bytes = handle.read()

        class _FakeWriter:
            def __init__(self):
                self.closed = False

            def write(self, _data):
                pass

            async def drain(self):
                pass

            def close(self):
                self.closed = True

            async def wait_closed(self):
                pass

        async def run_one(expect_written):
            writer = _FakeWriter()
            reader = asyncio.StreamReader()
            reader.feed_data(b"HTTP/1.1 500 Internal Server Error\r\n\r\n")
            reader.feed_eof()
            save_checks = []
            orig_save = mirror_mod.save_router_state

            async def spy_save(fl):
                save_checks.append((writer.closed, fl.mirror_slots.locked()))
                return await orig_save(fl)

            async def fake_open(_h, _p):
                return reader, writer

            with (
                mock.patch.object(asyncio, "open_connection", side_effect=fake_open),
                mock.patch.object(mirror_mod, "save_router_state", side_effect=spy_save),
            ):
                await mirror_mod.mirror_request(fleet, target, "POST", "/v1/chat", [], b"{}", "u")
            self.assertEqual([(True, False)], save_checks)
            self.assertEqual({"200": [healthy_target]}, fleet.router.mirrors)
            if expect_written:
                reloaded = gateway.Fleet(self.args("--router-state", state_path)).router
                self.assertEqual({"200": [healthy_target]}, reloaded.mirrors)
            else:
                with open(state_path, "rb") as handle:
                    self.assertEqual(seeded_bytes, handle.read())

        # Unheld lock: dead target disabled in memory, writer closed & slot released before save,
        # pre-existing on-disk state left untouched.
        asyncio.run(run_one(expect_written=False))
        # Re-add target, acquire supervisor lock, verify persistence removes only the dead target.
        fleet.router.mirrors["100"] = [target]
        fleet.mirror_misses.clear()
        self.assertTrue(fleet.supervisor_lock.acquire())
        self.addCleanup(fleet.supervisor_lock.release)
        asyncio.run(run_one(expect_written=True))

    def test_handover_refuses_start_without_supervisor_lock(self):
        state_path = os.path.join(self.tmp, "handover_unheld.json")
        fleet = gateway.Fleet(self.args("--router-state", state_path))
        handover = gateway.Handover(fleet)
        code, body = asyncio.run(handover.start())
        self.assertEqual(409, code, body)
        self.assertEqual("not_supervisor", body["status"])
        self.assertFalse(os.path.exists(state_path))

    def test_handover_bounds_stalled_save_fences_late_commit_and_quiesces_supervisor(self):
        state_path = os.path.join(self.tmp, "stalled_state.json")
        fleet = gateway.Fleet(
            self.args("--router-state", state_path, "--handover-drain-deadline", "0.05")
        )
        self.assertTrue(fleet.supervisor_lock.acquire())
        self.addCleanup(fleet.supervisor_lock.release)
        handover = gateway.Handover(fleet)
        handover.successor_pid = 54321

        # Simulate a worker thread stalled inside json.dump BEFORE os.replace,
        # and a supervisor task suspended while trying to restart a backend.
        stalled = threading.Event()
        release_worker = threading.Event()
        orig_dump = gateway.router.json.dump if hasattr(gateway, "router") else json.dump
        import gateway.router as router_mod

        def slow_dump(obj, fp, *args, **kwargs):
            stalled.set()
            release_worker.wait(5.0)
            return orig_dump(obj, fp, *args, **kwargs)

        sup_cancelled = asyncio.Event()
        subproc_calls = []

        async def spy_subproc(*args, **kwargs):
            subproc_calls.append(args)
            raise AssertionError("subprocess must not be spawned after lock retirement")

        async def suspended_supervisor():
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                sup_cancelled.set()
                raise

        async def run():
            try:
                sup_task = asyncio.create_task(suspended_supervisor())
                handover.attach_supervisor(sup_task)
                fleet.router.dirty = True
                with mock.patch.object(router_mod.json, "dump", side_effect=slow_dump):
                    save_task = asyncio.create_task(gateway.save_router_state(fleet))
                    self.assertTrue(await asyncio.to_thread(stalled.wait, 2.0))
                    # Handover step 7 times out bounded wait, cancels supervisor, fences commits, releases lock.
                    await asyncio.wait_for(handover._release_lock(), timeout=2.0)
                    self.assertTrue(sup_cancelled.is_set())
                    self.assertFalse(fleet.supervisor_lock.held)
                    self.assertTrue(fleet.supervisor_lock.retired)
                    # Supervisor cannot run serve.sh or fall back to scancel after retirement.
                    with mock.patch.object(
                        asyncio, "create_subprocess_exec", side_effect=spy_subproc
                    ):
                        rc, msg = await gateway.run_serve_sh(fleet, "restart", "/tmp/x")
                        self.assertEqual(1, rc)
                        self.assertIn("retired", msg)
                        rc2, msg2 = await gateway.run_serve_sh(
                            fleet.lifecycle_view(), "quit", "/tmp/x"
                        )
                        self.assertEqual(1, rc2)
                        self.assertIn("retired", msg2)
                        self.assertFalse(
                            await gateway.release_job(fleet.lifecycle_view(), "777", "/tmp/x")
                        )
                    # Bounded commit fence returns False instead of blocking forever if _commit_lock is held.
                    with fleet.router._commit_lock:
                        self.assertFalse(await asyncio.to_thread(fleet.router.fence_commits, 0.02))
                    # Successor writes its own state file; releasing the stalled predecessor must not overwrite it.
                    with open(state_path, "w") as handle:
                        handle.write('{"successor": true}')
                    release_worker.set()
                    await asyncio.wait_for(save_task, timeout=2.0)
            finally:
                release_worker.set()

        asyncio.run(run())
        with open(state_path) as handle:
            self.assertEqual({"successor": True}, json.load(handle))
        self.assertEqual([], subproc_calls)

    def test_handover_run_reaches_os_exit_even_if_cancelled_during_lock_release(self):
        state_path = os.path.join(self.tmp, "cancel_step7.json")
        fleet = gateway.Fleet(self.args("--router-state", state_path))
        self.assertTrue(fleet.supervisor_lock.acquire())
        self.addCleanup(fleet.supervisor_lock.release)
        handover = gateway.Handover(fleet)
        handover.successor_pid = 99999
        handover.server = mock.MagicMock()

        exited = []
        entered_wait = asyncio.Event()
        release_wait = asyncio.Event()
        orig_wait = fleet.router.wait_pending_saves

        async def gated_wait(timeout=None):
            entered_wait.set()
            await release_wait.wait()
            return await orig_wait(timeout=timeout)

        async def fake_wait_ready():
            return True

        async def fake_drain():
            return 0

        import gateway.handover as handover_mod

        class _ExitSentinel(BaseException):
            pass

        def fake_exit(code):
            exited.append(code)
            raise _ExitSentinel()

        fleet.router.wait_pending_saves = gated_wait
        handover._wait_ready = fake_wait_ready
        handover._drain = fake_drain
        try:

            async def run():
                with mock.patch.object(handover_mod.os, "_exit", side_effect=fake_exit):
                    task = asyncio.create_task(handover._run())
                    await asyncio.wait_for(entered_wait.wait(), timeout=2.0)
                    # Cancel mid-_release_lock: _release_lock must finish waiting, release lock, and reach os._exit(0).
                    task.cancel()
                    await asyncio.sleep(0)
                    self.assertTrue(fleet.supervisor_lock.held)
                    release_wait.set()
                    with self.assertRaises(_ExitSentinel):
                        await asyncio.wait_for(task, timeout=2.0)

            asyncio.run(run())
        finally:
            release_wait.set()
            fleet.router.wait_pending_saves = orig_wait
        self.assertEqual([0], exited)
        self.assertFalse(fleet.supervisor_lock.held)

    def test_concurrent_cross_pool_registration_wrong_pool_remove_and_oserror_pause_rollback(self):
        import gateway.proxy as proxy_mod

        pool_b_dir = os.path.join(self.tmp, "fleet_b")
        os.makedirs(pool_b_dir, exist_ok=True)
        fleet = self.fleet("--pool", "pool_b=%s" % pool_b_dir)

        async def call_control(path, payload):
            raw = json.dumps(payload).encode()
            reader = asyncio.StreamReader()
            reader.feed_data(raw)
            reader.feed_eof()
            return await gateway.Gateway(fleet).control(
                path, b"", reader, [("content-length", str(len(raw)))]
            )

        # 1. Cross-pool registrations for the same job_id stay mutually exclusive even if the
        # first coroutine is cancelled while its worker thread is inside the cross-pool OS flock.
        async def race_register_with_cancel():
            import contextlib
            import fcntl

            entered_lock = threading.Event()
            release_first = threading.Event()
            second_contending = threading.Event()
            orig_reg_lock = proxy_mod._registration_lock
            orig_flock = fcntl.flock
            reg_default = os.path.join(self.fleet_dir, "500.json")
            cross_lock_path = os.path.join(self.fleet_dir, ".registration.lock")
            cross_lock_id = [None]

            @contextlib.contextmanager
            def gating_reg_lock(path):
                with orig_reg_lock(path):
                    if path == reg_default:
                        st = os.stat(cross_lock_path)
                        cross_lock_id[0] = (st.st_dev, st.st_ino)
                        entered_lock.set()
                        self.assertTrue(release_first.wait(5.0))
                    yield

            def observing_flock(fd, op):
                if entered_lock.is_set() and op == fcntl.LOCK_EX and cross_lock_id[0] is not None:
                    st = os.fstat(fd)
                    if (st.st_dev, st.st_ino) == cross_lock_id[0]:
                        try:
                            orig_flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            second_contending.set()
                        else:
                            orig_flock(fd, fcntl.LOCK_UN)
                            raise AssertionError("expected cross-pool flock contention")
                return orig_flock(fd, op)

            with (
                mock.patch.object(proxy_mod, "_registration_lock", side_effect=gating_reg_lock),
                mock.patch.object(proxy_mod.fcntl, "flock", side_effect=observing_flock),
            ):
                t1 = asyncio.create_task(
                    call_control(
                        "/_gateway/backend",
                        {
                            "job_id": "500",
                            "url": "http://127.0.0.1:9500",
                            "pool": "default",
                            "probe": False,
                        },
                    )
                )
                try:
                    self.assertTrue(await asyncio.to_thread(entered_lock.wait, 5.0))
                    # Cancel t1 while its worker thread still holds the cross-pool OS flock.
                    t1.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await t1
                    # Launch pool_b registration; prove its worker blocks on the held cross-pool
                    # OS flock and then sees default/500.json -> 409.
                    t2 = asyncio.create_task(
                        call_control(
                            "/_gateway/backend",
                            {
                                "job_id": "500",
                                "url": "http://127.0.0.1:9501",
                                "pool": "pool_b",
                                "probe": False,
                            },
                        )
                    )
                    self.assertTrue(await asyncio.to_thread(second_contending.wait, 5.0))
                    self.assertFalse(t2.done())
                finally:
                    release_first.set()
                res2 = await asyncio.wait_for(t2, timeout=5.0)
            fleet.discover()
            return res2

        code2, reply2 = asyncio.run(race_register_with_cancel())
        self.assertEqual(409, code2, reply2)
        self.assertTrue(os.path.exists(os.path.join(self.fleet_dir, "500.json")))
        self.assertFalse(os.path.exists(os.path.join(pool_b_dir, "500.json")))
        winner_pool = fleet.backends["500"].pool
        wrong_pool = "pool_b" if winner_pool == "default" else "default"

        # 2. Removing with the wrong pool returns 409 and does NOT unpause or remove the backend.
        fleet.router.paused.add("500")
        code, reply = asyncio.run(
            call_control(
                "/_gateway/backend/remove", {"job_id": "500", "pool": wrong_pool, "force": True}
            )
        )
        self.assertEqual(409, code, reply)
        self.assertIn("500", fleet.backends)
        self.assertIn("500", fleet.router.paused)

        # 3. OSError during _remove_manual_registration rolls back the pause this removal added.
        fleet.router.paused.discard("500")
        with mock.patch.object(
            proxy_mod, "_remove_manual_registration", side_effect=PermissionError("denied")
        ):
            code, reply = asyncio.run(
                call_control("/_gateway/backend/remove", {"job_id": "500", "force": True})
            )
        self.assertEqual(500, code, reply)
        self.assertNotIn("500", fleet.router.paused)

        # 4. If an explicit /drain took ownership of the pause mid-remove, OSError rollback preserves it.
        async def explicit_drain_overrides_rollback():
            waiting = asyncio.Event()
            resume = asyncio.Event()
            calls = 0

            async def slow_save(_fl):
                nonlocal calls
                calls += 1
                if calls == 1:
                    waiting.set()
                    await resume.wait()

            with (
                mock.patch.object(proxy_mod, "save_router_state", side_effect=slow_save),
                mock.patch.object(
                    proxy_mod, "_remove_manual_registration", side_effect=PermissionError("denied")
                ),
            ):
                task = asyncio.create_task(
                    call_control("/_gateway/backend/remove", {"job_id": "500", "force": True})
                )
                await asyncio.wait_for(waiting.wait(), timeout=2.0)
                # Explicit /drain claims pause ownership while remove is mid-flight.
                d_code, _ = await call_control(
                    "/_gateway/drain", {"job_id": "500", "accepting": False}
                )
                self.assertEqual(200, d_code)
                resume.set()
                return await asyncio.wait_for(task, timeout=2.0)

        code, reply = asyncio.run(explicit_drain_overrides_rollback())
        self.assertEqual(500, code, reply)
        self.assertIn("500", fleet.router.paused)

        # 5. Cancelling /backend/remove during initial save_router_state cleans up router.paused and _pause_tokens.
        fleet.router.paused.discard("500")

        async def cancel_remove_mid_save():
            waiting = asyncio.Event()

            async def blocking_save(_fl):
                waiting.set()
                await asyncio.Future()

            with mock.patch.object(proxy_mod, "save_router_state", side_effect=blocking_save):
                task = asyncio.create_task(
                    call_control("/_gateway/backend/remove", {"job_id": "500", "force": True})
                )
                await asyncio.wait_for(waiting.wait(), timeout=2.0)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task

        asyncio.run(cancel_remove_mid_save())
        self.assertNotIn("500", fleet.router.paused)
        self.assertNotIn("500", fleet.router._pause_tokens)

        # 6. If a concurrent remove confirms 202 draining while the first remove is cancelled,
        # the confirmed drain owns the pause and the cancelled request must NOT unpause it.
        async def concurrent_remove_202_beats_cancel():
            waiting = asyncio.Event()

            async def save_blocks_first(_fl):
                if not waiting.is_set():
                    waiting.set()
                    await asyncio.Future()

            with (
                mock.patch.object(proxy_mod, "save_router_state", side_effect=save_blocks_first),
                mock.patch.object(fleet.router, "counts", return_value={"500": 1}),
            ):
                t1 = asyncio.create_task(
                    call_control("/_gateway/backend/remove", {"job_id": "500"})
                )
                await asyncio.wait_for(waiting.wait(), timeout=2.0)
                code_b, _ = await call_control("/_gateway/backend/remove", {"job_id": "500"})
                self.assertEqual(202, code_b)
                t1.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await t1

        asyncio.run(concurrent_remove_202_beats_cancel())
        self.assertIn("500", fleet.router.paused)

        # 7. Reverse interleaving: A pauses, B enters save, A is cancelled while B is still
        # saving, then B finishes and returns 202 -> pause must stay intact and persisted on disk.
        fleet.router.paused.discard("500")
        fleet.router._pause_tokens.pop("500", None)
        reverse_state_path = os.path.join(self.tmp, "reverse_pause_state.json")
        orig_state_path = fleet.router.state_path
        fleet.router.state_path = reverse_state_path
        self.assertTrue(fleet.supervisor_lock.acquire())
        try:

            async def concurrent_remove_reverse_interleaving():
                first_waiting = asyncio.Event()
                second_waiting = asyncio.Event()
                resume_second = asyncio.Event()
                calls = [0]
                orig_save = proxy_mod.save_router_state

                async def save_staged(fl):
                    calls[0] += 1
                    if calls[0] == 1:
                        first_waiting.set()
                        await asyncio.Future()
                    elif calls[0] == 2:
                        second_waiting.set()
                        await resume_second.wait()
                    return await orig_save(fl)

                with (
                    mock.patch.object(proxy_mod, "save_router_state", side_effect=save_staged),
                    mock.patch.object(fleet.router, "counts", return_value={"500": 1}),
                ):
                    t1 = asyncio.create_task(
                        call_control("/_gateway/backend/remove", {"job_id": "500"})
                    )
                    await asyncio.wait_for(first_waiting.wait(), timeout=5.0)
                    t2 = asyncio.create_task(
                        call_control("/_gateway/backend/remove", {"job_id": "500"})
                    )
                    await asyncio.wait_for(second_waiting.wait(), timeout=5.0)
                    t1.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await t1
                    self.assertIn("500", fleet.router.paused)
                    resume_second.set()
                    code_b, _ = await asyncio.wait_for(t2, timeout=5.0)
                    self.assertEqual(202, code_b)

            asyncio.run(concurrent_remove_reverse_interleaving())
        finally:
            fleet.supervisor_lock.release()
            fleet.router.state_path = orig_state_path
        self.assertIn("500", fleet.router.paused)
        self.assertNotIn("500", fleet.router._pause_tokens)
        reloaded_reverse = gateway.Fleet(self.args("--router-state", reverse_state_path)).router
        self.assertIn("500", reloaded_reverse.paused)

        # 8. Concurrent force-remove clears registration & pause; a stale draining remove waking
        # up afterward must return 404 and MUST NOT re-pause the removed/re-registered job_id.
        fleet.router.paused.discard("500")
        fleet.router._pause_tokens.pop("500", None)
        fleet.router.pin("hdr:one", "500")

        async def stale_remove_after_force_remove():
            entered = asyncio.Event()
            resume = asyncio.Event()

            async def save_blocks_first(_fl):
                if not entered.is_set():
                    entered.set()
                    await resume.wait()

            with mock.patch.object(proxy_mod, "save_router_state", side_effect=save_blocks_first):
                t_stale = asyncio.create_task(
                    call_control("/_gateway/backend/remove", {"job_id": "500"})
                )
                await asyncio.wait_for(entered.wait(), timeout=2.0)
                code_force, _ = await call_control(
                    "/_gateway/backend/remove", {"job_id": "500", "force": True}
                )
                self.assertEqual(200, code_force)
                self.assertNotIn("500", fleet.router.paused)
                resume.set()
                code_stale, _ = await asyncio.wait_for(t_stale, timeout=2.0)
                self.assertEqual(404, code_stale)
                self.assertNotIn("500", fleet.router.paused)
                code_rereg, _ = await call_control(
                    "/_gateway/backend",
                    {"job_id": "500", "url": "http://127.0.0.1:9501", "probe": False},
                )
                self.assertEqual(200, code_rereg)

        asyncio.run(stale_remove_after_force_remove())
        self.assertNotIn("500", fleet.router.paused)
        self.assertIn("500", fleet.backends)

        # 9. If job_id is force-removed AND re-registered BEFORE a suspended remove wakes up,
        # the stale remove must return 409 and MUST NOT delete or pause the new registration.
        async def stale_remove_after_force_remove_and_reregister():
            entered = asyncio.Event()
            resume = asyncio.Event()

            async def save_blocks_first(_fl):
                if not entered.is_set():
                    entered.set()
                    await resume.wait()

            with mock.patch.object(proxy_mod, "save_router_state", side_effect=save_blocks_first):
                t_stale = asyncio.create_task(
                    call_control("/_gateway/backend/remove", {"job_id": "500"})
                )
                await asyncio.wait_for(entered.wait(), timeout=2.0)
                code_force, _ = await call_control(
                    "/_gateway/backend/remove", {"job_id": "500", "force": True}
                )
                self.assertEqual(200, code_force)
                code_rereg, _ = await call_control(
                    "/_gateway/backend",
                    {"job_id": "500", "url": "http://127.0.0.1:9502", "probe": False},
                )
                self.assertEqual(200, code_rereg)
                resume.set()
                code_stale, _ = await asyncio.wait_for(t_stale, timeout=2.0)
                self.assertEqual(409, code_stale)

        asyncio.run(stale_remove_after_force_remove_and_reregister())
        self.assertIn("500", fleet.backends)
        self.assertEqual("http://127.0.0.1:9502", fleet.backends["500"].url)
        self.assertTrue(os.path.exists(os.path.join(self.fleet_dir, "500.json")))
        self.assertNotIn("500", fleet.router.paused)

        # 10. Undiscovered on-disk registration AND in-place refresh (re-register without prior
        # remove) are both protected by the registration file version stamp checked under flock.
        async def stale_remove_undiscovered_and_inplace_refresh():
            for mode in ("disk", "refresh"):
                f_case = self.fleet()

                async def post(target_fleet, path, payload):
                    raw = json.dumps(payload).encode()
                    reader = asyncio.StreamReader()
                    reader.feed_data(raw)
                    reader.feed_eof()
                    return await gateway.Gateway(target_fleet).control(
                        path, b"", reader, [("content-length", str(len(raw)))]
                    )

                writer_fleet = self.fleet() if mode == "disk" else f_case
                code_init, _ = await post(
                    writer_fleet,
                    "/_gateway/backend",
                    {"job_id": "501", "url": "http://127.0.0.1:9511", "probe": False},
                )
                self.assertEqual(200, code_init)
                if mode == "disk":
                    self.assertNotIn("501", f_case.backends)

                entered = asyncio.Event()
                resume = asyncio.Event()

                async def save_blocks_first(_fl):
                    if not entered.is_set():
                        entered.set()
                        await resume.wait()

                with mock.patch.object(
                    proxy_mod, "save_router_state", side_effect=save_blocks_first
                ):
                    t_stale = asyncio.create_task(
                        post(f_case, "/_gateway/backend/remove", {"job_id": "501"})
                    )
                    await asyncio.wait_for(entered.wait(), timeout=2.0)
                    if mode == "disk":
                        code_f, _ = await post(
                            f_case,
                            "/_gateway/backend/remove",
                            {"job_id": "501", "force": True},
                        )
                        self.assertEqual(200, code_f)
                    code_new, _ = await post(
                        f_case,
                        "/_gateway/backend",
                        {"job_id": "501", "url": "http://127.0.0.1:9512", "probe": False},
                    )
                    self.assertEqual(200, code_new)
                    resume.set()
                    code_stale, _ = await asyncio.wait_for(t_stale, timeout=2.0)
                    self.assertEqual(409, code_stale, mode)
                self.assertIn("501", f_case.backends)
                self.assertEqual("http://127.0.0.1:9512", f_case.backends["501"].url)
                self.assertTrue(os.path.exists(os.path.join(self.fleet_dir, "501.json")))
                self.assertNotIn("501", f_case.router.paused)
                # Clean up 501.json before next iteration.
                os.remove(os.path.join(self.fleet_dir, "501.json"))

        asyncio.run(stale_remove_undiscovered_and_inplace_refresh())

        # 11. External deletion before remove (initial_stamp=None) + concurrent re-register -> 409
        # without deleting the new file; external deletion during remove -> 404 (not 409).
        async def stale_remove_absent_and_externally_deleted():
            for mode in ("absent", "deleted"):
                fa, fb = self.fleet(), self.fleet()

                async def post(target_fleet, path, payload):
                    raw = json.dumps(payload).encode()
                    reader = asyncio.StreamReader()
                    reader.feed_data(raw)
                    reader.feed_eof()
                    return await gateway.Gateway(target_fleet).control(
                        path, b"", reader, [("content-length", str(len(raw)))]
                    )

                reg_502 = os.path.join(self.fleet_dir, "502.json")
                code_init, _ = await post(
                    fa,
                    "/_gateway/backend",
                    {"job_id": "502", "url": "http://127.0.0.1:9521", "probe": False},
                )
                self.assertEqual(200, code_init)
                if mode == "absent":
                    code_b, _ = await post(
                        fb, "/_gateway/backend/remove", {"job_id": "502", "force": True}
                    )
                    self.assertEqual(200, code_b)
                    self.assertFalse(os.path.exists(reg_502))

                first = [True]

                async def save_hook(_fl):
                    if first[0]:
                        first[0] = False
                        if mode == "absent":
                            c, _ = await post(
                                fa,
                                "/_gateway/backend",
                                {"job_id": "502", "url": "http://127.0.0.1:9522", "probe": False},
                            )
                            self.assertEqual(200, c)
                        else:
                            c, _ = await post(
                                fb, "/_gateway/backend/remove", {"job_id": "502", "force": True}
                            )
                            self.assertEqual(200, c)

                with mock.patch.object(proxy_mod, "save_router_state", side_effect=save_hook):
                    code_stale, _ = await post(
                        fa, "/_gateway/backend/remove", {"job_id": "502", "force": True}
                    )
                if mode == "absent":
                    self.assertEqual(409, code_stale)
                    self.assertTrue(os.path.exists(reg_502))
                    self.assertEqual("http://127.0.0.1:9522", fa.backends["502"].url)
                    os.remove(reg_502)
                else:
                    self.assertEqual(404, code_stale)
                    self.assertFalse(os.path.exists(reg_502))
                self.assertNotIn("502", fa.router.paused)

        asyncio.run(stale_remove_absent_and_externally_deleted())

    def test_handover_holds_lock_when_os_replace_stalls_and_bounds_executor_wait(self):
        import concurrent.futures

        import gateway.router as router_mod

        state_path = os.path.join(self.tmp, "replace_stall.json")
        fleet = gateway.Fleet(
            self.args("--router-state", state_path, "--handover-drain-deadline", "0.05")
        )
        self.assertTrue(fleet.supervisor_lock.acquire())
        self.addCleanup(fleet.supervisor_lock.release)
        handover = gateway.Handover(fleet)
        handover.successor_pid = 88888

        entered_replace = threading.Event()
        allow_replace = threading.Event()
        orig_replace = os.replace

        def stalled_replace(src, dst):
            if dst == state_path:
                entered_replace.set()
                self.assertTrue(allow_replace.wait(5.0))
            return orig_replace(src, dst)

        async def run_replace_stall():
            try:
                fleet.router.dirty = True
                with mock.patch.object(router_mod.os, "replace", side_effect=stalled_replace):
                    save_task = asyncio.create_task(gateway.save_router_state(fleet))
                    self.assertTrue(await asyncio.to_thread(entered_replace.wait, 5.0))
                    # Fence returns while os.replace() is still blocked holding _commit_lock,
                    # and keeps supervisor_lock HELD until process exit.
                    await asyncio.wait_for(handover._release_lock(), timeout=5.0)
                    self.assertFalse(allow_replace.is_set())
                    self.assertTrue(fleet.supervisor_lock.held)
                    allow_replace.set()
                    await asyncio.wait_for(save_task, timeout=5.0)
            finally:
                allow_replace.set()

        asyncio.run(run_replace_stall())

        # Also verify saturated default executor returns before the blocker releases and keeps lock held.
        async def run_saturated_executor():
            f2 = gateway.Fleet(
                self.args("--router-state", state_path, "--handover-drain-deadline", "0.05")
            )
            f2.supervisor_lock = gateway.SupervisorLock(os.path.join(self.tmp, "sat.lock"))
            self.assertTrue(f2.supervisor_lock.acquire())
            self.addCleanup(f2.supervisor_lock.release)
            loop = asyncio.get_running_loop()
            pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            loop.set_default_executor(pool)
            worker_started = asyncio.Event()
            gate = threading.Event()

            def hold_worker():
                loop.call_soon_threadsafe(worker_started.set)
                gate.wait(10.0)

            busy = loop.run_in_executor(None, hold_worker)
            try:
                await asyncio.wait_for(worker_started.wait(), timeout=5.0)
                await asyncio.wait_for(gateway.Handover(f2)._release_lock(), timeout=5.0)
                self.assertFalse(gate.is_set())
                self.assertTrue(f2.supervisor_lock.held)
            finally:
                gate.set()
                await busy
                pool.shutdown(wait=True)

        asyncio.run(run_saturated_executor())

    def test_run_slurm_command_terminates_child_on_cancel_and_supervise_pending_respects_retired(
        self,
    ):
        import gateway.supervisor as sup_mod

        spawned = []
        orig_exec = asyncio.create_subprocess_exec

        async def capture_exec(*args, **kwargs):
            proc = await orig_exec(*args, **kwargs)
            spawned.append(proc)
            return proc

        async def run_cancel():
            with mock.patch.object(
                sup_mod.asyncio, "create_subprocess_exec", side_effect=capture_exec
            ):
                task = asyncio.create_task(
                    sup_mod.run_slurm_command(sys.executable, "-c", "import time; time.sleep(30)")
                )
                for _ in range(50):
                    if spawned:
                        break
                    await asyncio.sleep(0.01)
                self.assertEqual(1, len(spawned))
                self.assertIsNone(spawned[0].returncode)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task

        asyncio.run(run_cancel())
        self.assertIsNotNone(spawned[0].returncode)

        # supervise_pending must reach should_cancel (seen_running includes job_id) and skip
        # scancel when supervisor_lock becomes retired while awaiting slurm_job_status.
        fleet = self.fleet()
        fleet.pending = ("700", time.time() - 9999.0)
        fleet.seen_running.add("700")
        scancel_calls = []

        async def fake_status_retires(_job_id):
            fleet.supervisor_lock.retired = True
            return ("RUNNING", "")

        async def spy_slurm(*cmd):
            scancel_calls.append(cmd)
            return 0, ""

        with (
            mock.patch.object(sup_mod, "slurm_job_status", side_effect=fake_status_retires),
            mock.patch.object(sup_mod, "run_slurm_command", side_effect=spy_slurm),
        ):
            asyncio.run(sup_mod.supervise_pending(fleet, time.time()))
        self.assertEqual([], scancel_calls)

        # Control check: with retired=False on the same state, scancel IS invoked.
        fleet.supervisor_lock.retired = False

        async def fake_status_active(_job_id):
            return ("RUNNING", "")

        with (
            mock.patch.object(sup_mod, "slurm_job_status", side_effect=fake_status_active),
            mock.patch.object(sup_mod, "run_slurm_command", side_effect=spy_slurm),
        ):
            asyncio.run(sup_mod.supervise_pending(fleet, time.time()))
        self.assertEqual([("scancel", "700")], scancel_calls)

    def test_reclaim_keeps_draining_entry_with_backoff_until_quit_succeeds(self):
        import gateway.supervisor as sup_mod

        fleet = self.fleet()
        fleet.args.no_relay = False
        clock = [1000.0]
        self.register(self.fleet_dir, "600", end_time=clock[0] + 7200.0)
        self.register(self.fleet_dir, "601", end_time=0)
        fleet.discover()
        fleet.active = "601"
        fleet.draining["600"] = clock[0] - 10.0  # past deadline

        quit_calls = []

        async def fake_serve_sh(_view, *argv):
            quit_calls.append(argv)
            return (1, "busy") if len(quit_calls) == 1 else (0, "ok")

        saved = gateway.run_serve_sh
        gateway.run_serve_sh = fake_serve_sh
        try:
            with mock.patch.object(sup_mod.time, "time", side_effect=lambda: clock[0]):
                # Temporarily unreadable registration -> trusted_run_dir returns "", keeps drain entry.
                with mock.patch.object(sup_mod, "trusted_run_dir", return_value=""):
                    asyncio.run(gateway.supervise(fleet))
                self.assertIn("600", fleet.draining)
                self.assertEqual(0, len(quit_calls))
                # Inside backoff window -> no quit attempt yet.
                clock[0] += 5.0
                asyncio.run(gateway.supervise(fleet))
                self.assertEqual(0, len(quit_calls))
                # After first backoff (30s) -> quit runs, returns rc=1 -> drain entry kept, 60s backoff.
                clock[0] += 30.0
                asyncio.run(gateway.supervise(fleet))
                self.assertIn("600", fleet.draining)
                self.assertEqual(1, len(quit_calls))
                # Inside second backoff (60s) -> still no duplicate quit.
                clock[0] += 30.0
                asyncio.run(gateway.supervise(fleet))
                self.assertEqual(1, len(quit_calls))
                # After second backoff expires -> retries and succeeds rc=0.
                # `serve.sh quit` returns right after touching the marker, so the
                # draining entry stays in place (keeping the backend out of new
                # placement and marking it expiring) until discovery retires it.
                clock[0] += 35.0
                fleet.backends["600"].healthy = True
                fleet.backends["601"].healthy = True
                asyncio.run(gateway.supervise(fleet))
                self.assertEqual(2, len(quit_calls))
                self.assertIn("600", fleet.draining)
                self.assertIn("600", fleet.quitting)
                self.assertLessEqual(fleet.draining["600"], clock[0])
                # A subsequent election must not re-elect a quitting backend or
                # clear its draining state, even if it has a longer end_time.
                fleet.elect()
                self.assertEqual("601", fleet.active)
                self.assertIn("600", fleet.draining)
                self.assertNotIn("600", fleet.accepting())
                self.assertNotIn("600", fleet.last_resort())
                self.assertIn("600", fleet.expiring(now=clock[0]))
                # Inside post-quit backoff -> no duplicate quit while awaiting shutdown.
                clock[0] += 30.0
                asyncio.run(gateway.supervise(fleet))
                self.assertEqual(2, len(quit_calls))
                self.assertIn("600", fleet.draining)
                # Disappearing from discovery alone keeps quitting/draining until
                # Slurm confirms the job has stopped.
                os.unlink(os.path.join(self.fleet_dir, "600.json"))
                fleet.discover()
                self.assertIn("600", fleet.draining)
                self.assertIn("600", fleet.quitting)
                with mock.patch.object(
                    sup_mod,
                    "slurm_job_status",
                    side_effect=mock.AsyncMock(return_value=("GONE", "")),
                ):
                    asyncio.run(gateway.supervise(fleet))
                self.assertNotIn("600", fleet.draining)
                self.assertNotIn("600", fleet.quitting)
                self.assertNotIn("600", fleet.reclaim_retry)
        finally:
            gateway.run_serve_sh = saved

    def test_reclaim_early_drain_keeps_backend_out_of_placement_and_expiring_after_quit(self):
        import gateway.supervisor as sup_mod

        fleet = self.fleet()
        fleet.args.no_relay = False
        fleet.args.reclaim_after = 0.0
        clock = [2000.0]
        self.register(self.fleet_dir, "610", end_time=clock[0] + 7200.0)
        self.register(self.fleet_dir, "611", end_time=0)
        fleet.discover()
        fleet.active = "611"
        fleet.backends["610"].healthy = True
        fleet.backends["611"].healthy = True
        fleet.draining["610"] = clock[0] + 3000.0  # drained early, well before deadline

        quit_calls = []

        async def fake_serve_sh(_view, *argv):
            quit_calls.append(argv)
            # Simulate a concurrent health_loop election while `serve.sh quit` is in flight.
            fleet.elect()
            return 0, "ok"

        saved = gateway.run_serve_sh
        gateway.run_serve_sh = fake_serve_sh
        try:
            with mock.patch.object(sup_mod.time, "time", side_effect=lambda: clock[0]):
                asyncio.run(gateway.supervise(fleet))
                self.assertEqual(1, len(quit_calls))
                self.assertEqual("611", fleet.active)
                self.assertIn("610", fleet.draining)
                self.assertIn("610", fleet.quitting)
                self.assertLessEqual(fleet.draining["610"], clock[0])
                fleet.elect()
                self.assertEqual("611", fleet.active)
                self.assertIn("610", fleet.draining)
                self.assertNotIn("610", fleet.accepting())
                self.assertNotIn("610", fleet.last_resort())
                self.assertIn("610", fleet.expiring(now=clock[0]))
        finally:
            gateway.run_serve_sh = saved

    def test_reclaim_failed_quit_rolls_back_quitting_flag(self):
        import gateway.supervisor as sup_mod

        fleet = self.fleet()
        fleet.args.no_relay = False
        fleet.args.reclaim_after = 0.0
        clock = [3000.0]
        self.register(self.fleet_dir, "620", end_time=clock[0] + 7200.0)
        self.register(self.fleet_dir, "621", end_time=0)
        fleet.discover()
        fleet.active = "621"
        fleet.backends["620"].healthy = True
        fleet.backends["621"].healthy = True
        fleet.draining["620"] = clock[0] - 10.0

        async def failing_serve_sh(_view, *argv):
            # While quit is in flight, 620 must not be re-elected.
            fleet.elect()
            self.assertEqual("621", fleet.active)
            return 1, "busy"

        saved = gateway.run_serve_sh
        gateway.run_serve_sh = failing_serve_sh
        try:
            with mock.patch.object(sup_mod.time, "time", side_effect=lambda: clock[0]):
                asyncio.run(gateway.supervise(fleet))
                self.assertIn("620", fleet.draining)
                self.assertNotIn("620", fleet.quitting)
                # After failed quit rollback, fallback re-election works if 621 goes unhealthy.
                fleet.backends["621"].healthy = False
                fleet.elect()
                self.assertEqual("620", fleet.active)
                self.assertNotIn("620", fleet.draining)
        finally:
            gateway.run_serve_sh = saved

    def test_reclaim_quit_state_shared_across_hot_handover(self):
        import gateway.supervisor as sup_mod

        clock = [4000.0]
        outgoing = self.fleet()
        outgoing.args.no_relay = False
        outgoing.args.reclaim_after = 0.0
        self.register(self.fleet_dir, "630", end_time=clock[0] + 7200.0)
        self.register(self.fleet_dir, "631", end_time=clock[0] + 3600.0)
        outgoing.discover()
        outgoing.active = "631"
        outgoing.backends["630"].healthy = True
        outgoing.backends["631"].healthy = True
        outgoing.draining["630"] = clock[0] + 3000.0

        async def ok_serve_sh(_view, *argv):
            return 0, "ok"

        saved = gateway.run_serve_sh
        gateway.run_serve_sh = ok_serve_sh
        try:
            with mock.patch.object(sup_mod.time, "time", side_effect=lambda: clock[0]):
                asyncio.run(gateway.supervise(outgoing))
                self.assertIn("630", outgoing.quitting)
                relay_path = sup_mod.relay_jobs_path(outgoing.args)
                self.assertTrue(os.path.exists(relay_path))

                # Incoming gateway boots before 630 stops answering /health:
                # loading relay_jobs.json restores quitting + clamped draining
                # so 630 is never elected or given new, manual, or pinned traffic.
                incoming = self.fleet()
                incoming.args.request_margin = 0.0
                incoming.discover()
                incoming.backends["630"].healthy = True
                incoming.backends["631"].healthy = True
                incoming.backends["630"].end_time = clock[0] + 7200.0
                incoming.backends["631"].end_time = clock[0] + 3600.0
                sup_mod.load_relay_jobs(incoming, now=clock[0] + 1.0)
                incoming.elect()
                self.assertEqual("631", incoming.active)
                self.assertIn("630", incoming.quitting)
                self.assertIn("630", incoming.draining)
                self.assertLessEqual(incoming.draining["630"], clock[0])
                self.assertNotIn("630", incoming.serving())
                self.assertNotIn("630", incoming.accepting())
                self.assertNotIn("630", incoming.last_resort())
                # Actual Router.route() calls must not send pinned or manual
                # traffic to 630 even with --request-margin 0 or no fallback.
                incoming.router._set_pin("convo-pinned", "630", clock[0])
                incoming.router.manual["convo-manual"] = "630"
                pool_of = {j: b.pool for j, b in incoming.backends.items()}
                self.assertEqual(
                    "631",
                    incoming.router.route(
                        "convo-pinned",
                        incoming.accepting(),
                        incoming.serving(),
                        now=clock[0] + 1.0,
                        expiring=incoming.expiring(now=clock[0] + 1.0),
                        pool_of=pool_of,
                        last_resort=incoming.last_resort(),
                    ),
                )
                self.assertEqual(
                    "631",
                    incoming.router.route(
                        "convo-manual",
                        incoming.accepting(),
                        incoming.serving(),
                        now=clock[0] + 1.0,
                        expiring=incoming.expiring(now=clock[0] + 1.0),
                        pool_of=pool_of,
                        last_resort=incoming.last_resort(),
                    ),
                )
                incoming.backends["631"].healthy = False
                incoming.router._set_pin("convo-sole", "630", clock[0])
                self.assertIsNone(
                    incoming.router.route(
                        "convo-sole",
                        incoming.accepting(),
                        incoming.serving(),
                        now=clock[0] + 1.0,
                        expiring=incoming.expiring(now=clock[0] + 1.0),
                        pool_of=pool_of,
                        last_resort=incoming.last_resort(),
                    )
                )
                incoming.backends["631"].healthy = True

                # Once 630 disappears and Slurm confirms it has stopped, the
                # shared quitting entry is cleared and pruned from relay_jobs.json.
                os.unlink(os.path.join(self.fleet_dir, "630.json"))
                incoming.discover()
                self.assertIn("630", incoming.quitting)
                incoming.args.no_relay = False
                with mock.patch.object(
                    sup_mod,
                    "slurm_job_status",
                    side_effect=mock.AsyncMock(return_value=("GONE", "")),
                ):
                    asyncio.run(gateway.supervise(incoming))
                self.assertNotIn("630", incoming.quitting)
                on_disk = sup_mod.read_relay_jobs(relay_path)
                self.assertFalse((on_disk or {}).get("quitting"))
        finally:
            gateway.run_serve_sh = saved

    def test_inherited_quitting_persists_until_job_confirmed_stopped(self):
        import gateway.supervisor as sup_mod

        clock = [7000.0]
        outgoing = self.fleet()
        outgoing.args.no_relay = False
        outgoing.args.reclaim_after = 0.0
        self.register(self.fleet_dir, "670", end_time=clock[0] + 7200.0)
        self.register(self.fleet_dir, "671", end_time=clock[0] + 3600.0)
        outgoing.discover()
        outgoing.active = "671"
        outgoing.backends["670"].healthy = True
        outgoing.backends["671"].healthy = True
        outgoing.draining["670"] = clock[0] + 3000.0

        async def ok_serve_sh(_view, *argv):
            return 0, "ok"

        saved = gateway.run_serve_sh
        gateway.run_serve_sh = ok_serve_sh
        try:
            with mock.patch.object(sup_mod.time, "time", side_effect=lambda: clock[0]):
                asyncio.run(gateway.supervise(outgoing))
                self.assertIn("670", outgoing.quitting)
                relay_path = sup_mod.relay_jobs_path(outgoing.args)

                # Incoming boots while 670's registration is transiently missing
                # from startup discovery, then sweeps while Slurm still shows
                # 670 alive/completing or unreachable.
                reg_670 = os.path.join(self.fleet_dir, "670.json")
                with open(reg_670) as handle:
                    reg_670_payload = handle.read()
                os.unlink(reg_670)

                incoming = self.fleet()
                incoming.args.no_relay = False
                incoming.args.request_margin = 0.0
                incoming.discover()
                self.assertNotIn("670", incoming.backends)
                incoming.backends["671"].healthy = True
                incoming.backends["671"].end_time = clock[0] + 3600.0
                sup_mod.load_relay_jobs(incoming, now=clock[0] + 1.0)
                self.assertIn("670", incoming.quitting)

                for status in (("RUNNING", ""), ("COMPLETING", ""), None):
                    with mock.patch.object(
                        sup_mod,
                        "slurm_job_status",
                        side_effect=mock.AsyncMock(return_value=status),
                    ):
                        asyncio.run(gateway.supervise(incoming))
                    self.assertIn("670", incoming.quitting)
                    self.assertIn("670", incoming.draining)
                    on_disk = sup_mod.read_relay_jobs(relay_path)
                    self.assertIn("670", (on_disk or {}).get("quitting", {}).get("default", {}))

                # When 670's registration reappears while still shutting down,
                # it stays excluded from election and routing.
                with open(reg_670, "w") as handle:
                    handle.write(reg_670_payload)
                incoming.discover()
                incoming.backends["670"].healthy = True
                incoming.backends["670"].end_time = clock[0] + 7200.0
                incoming.elect()
                self.assertEqual("671", incoming.active)
                self.assertNotIn("670", incoming.serving())
                self.assertNotIn("670", incoming.accepting())
                self.assertNotIn("670", incoming.last_resort())
                incoming.router._set_pin("convo-reappeared", "670", clock[0])
                pool_of = {j: b.pool for j, b in incoming.backends.items()}
                self.assertEqual(
                    "671",
                    incoming.router.route(
                        "convo-reappeared",
                        incoming.accepting(),
                        incoming.serving(),
                        now=clock[0] + 2.0,
                        expiring=incoming.expiring(now=clock[0] + 2.0),
                        pool_of=pool_of,
                        last_resort=incoming.last_resort(),
                    ),
                )

                # Once 670 disappears again and Slurm confirms a terminal state,
                # the record clears in memory and in relay_jobs.json.
                os.unlink(reg_670)
                incoming.discover()
                self.assertIn("670", incoming.quitting)
                with mock.patch.object(
                    sup_mod,
                    "slurm_job_status",
                    side_effect=mock.AsyncMock(return_value=("COMPLETED", "")),
                ):
                    asyncio.run(gateway.supervise(incoming))
                self.assertNotIn("670", incoming.quitting)
                self.assertNotIn("670", incoming.draining)
                on_disk = sup_mod.read_relay_jobs(relay_path)
                self.assertFalse((on_disk or {}).get("quitting"))

                # Even when older than RELAY_JOB_MAX_AGE, quitting entries are
                # NOT cleared until Slurm confirms the run stopped (or a new run
                # replaces it), and they survive handover reload.
                incoming.quitting.add("672")
                incoming.quitting_at["672"] = clock[0] - sup_mod.RELAY_JOB_MAX_AGE - 100.0
                incoming.quitting_meta["672"] = ("", 0.0)
                incoming.draining["672"] = clock[0] - 10.0
                asyncio.run(sup_mod.save_relay_jobs(incoming))
                for status in (("RUNNING", ""), None):
                    with mock.patch.object(
                        sup_mod,
                        "slurm_job_status",
                        side_effect=mock.AsyncMock(return_value=status),
                    ) as mock_status:
                        asyncio.run(gateway.supervise(incoming))
                    mock_status.assert_awaited_once_with("672")
                    self.assertIn("672", incoming.quitting)
                    self.assertIn("672", incoming.draining)

                # Handover reload preserves the aged quitting entry.
                reloaded = self.fleet()
                reloaded.args.no_relay = False
                sup_mod.load_relay_jobs(reloaded, now=clock[0])
                self.assertIn("672", reloaded.quitting)

                # Once Slurm reports a stopped/requeued state (e.g. REQUEUED or
                # PENDING or GONE), the aged quitting record clears cleanly.
                with mock.patch.object(
                    sup_mod,
                    "slurm_job_status",
                    side_effect=mock.AsyncMock(return_value=("REQUEUED", "")),
                ):
                    asyncio.run(gateway.supervise(incoming))
                self.assertNotIn("672", incoming.quitting)
                self.assertNotIn("672", incoming.draining)
        finally:
            gateway.run_serve_sh = saved

    def test_requeued_same_job_id_clears_stale_quitting_without_sending_quit(self):
        import gateway.supervisor as sup_mod

        clock = [7500.0]
        old_run_dir = os.path.join(self.fleet_dir, "run_680_old")
        new_run_dir = os.path.join(self.fleet_dir, "run_680_new")
        os.makedirs(old_run_dir, exist_ok=True)
        os.makedirs(new_run_dir, exist_ok=True)

        outgoing = self.fleet()
        outgoing.args.no_relay = False
        outgoing.args.reclaim_after = 0.0
        self.register(self.fleet_dir, "680", run_dir=old_run_dir, end_time=clock[0] + 3600.0)
        self.register(self.fleet_dir, "681", end_time=clock[0] + 3600.0)
        outgoing.discover()
        outgoing.active = "681"
        outgoing.backends["680"].healthy = True
        outgoing.backends["681"].healthy = True
        outgoing.draining["680"] = clock[0] - 10.0

        quit_calls = []

        async def record_serve_sh(_view, *argv):
            quit_calls.append(argv)
            return 0, "ok"

        saved = gateway.run_serve_sh
        gateway.run_serve_sh = record_serve_sh
        try:
            with mock.patch.object(sup_mod.time, "time", side_effect=lambda: clock[0]):
                asyncio.run(gateway.supervise(outgoing))
                self.assertIn("680", outgoing.quitting)
                self.assertEqual([("quit", old_run_dir, "--no-run-id")], quit_calls)
                quit_calls.clear()

                # Slurm requeues job 680 into a brand-new run_dir with a later end_time.
                # Handover loads the stale quitting entry while 680 is transiently absent,
                # then discovers the requeued run under the same job_id.
                os.unlink(os.path.join(self.fleet_dir, "680.json"))
                incoming = self.fleet()
                incoming.args.no_relay = False
                incoming.args.reclaim_after = 0.0
                incoming.discover()
                incoming.backends["681"].healthy = True
                sup_mod.load_relay_jobs(incoming, now=clock[0] + 1.0)
                self.assertIn("680", incoming.quitting)

                self.register(
                    self.fleet_dir, "680", run_dir=new_run_dir, end_time=clock[0] + 7200.0
                )
                incoming.discover()
                self.assertNotIn("680", incoming.quitting)
                self.assertNotIn("680", incoming.draining)
                incoming.backends["680"].healthy = True
                incoming.elect()
                self.assertIn("680", incoming.serving())

                # Re-applying stale quitting data from disk must NOT re-mark the new run.
                relay_path = sup_mod.relay_jobs_path(incoming.args)
                status, data = sup_mod.read_relay_jobs_status(relay_path)
                self.assertEqual("ok", status)
                sup_mod._apply_relay_jobs(
                    incoming, data, now=clock[0] + 2.0, path=relay_path, sync_quitting_only=True
                )
                self.assertNotIn("680", incoming.quitting)

                asyncio.run(gateway.supervise(incoming))
                self.assertEqual([], quit_calls)
                self.assertNotIn("680", incoming.quitting)
                on_disk = sup_mod.read_relay_jobs(relay_path)
                self.assertFalse((on_disk or {}).get("quitting"))

                # Same-hour requeue (identical run_dir, end_time moved forward by even 1s)
                # also clears stale quitting state without issuing quit.
                self.register(
                    self.fleet_dir, "682", run_dir=old_run_dir, end_time=clock[0] + 3600.0
                )
                incoming.discover()
                incoming.backends["682"].healthy = True
                incoming.quitting.add("682")
                incoming.quitting_at["682"] = clock[0]
                incoming.quitting_meta["682"] = (old_run_dir, clock[0] + 3600.0)
                incoming.draining["682"] = clock[0] - 5.0
                self.register(
                    self.fleet_dir, "682", run_dir=old_run_dir, end_time=clock[0] + 3601.0
                )
                incoming.discover()
                self.assertNotIn("682", incoming.quitting)
                self.assertNotIn("682", incoming.draining)
                asyncio.run(gateway.supervise(incoming))
                self.assertEqual([], quit_calls)

                # Registration updated on disk ahead of discover() (new run_dir) must
                # clear stale quitting state rather than issuing quit to the new run_dir.
                self.register(
                    self.fleet_dir, "683", run_dir=old_run_dir, end_time=clock[0] + 3600.0
                )
                incoming.discover()
                incoming.backends["683"].healthy = True
                incoming.quitting.add("683")
                incoming.quitting_at["683"] = clock[0]
                incoming.quitting_meta["683"] = (old_run_dir, clock[0] + 3600.0)
                incoming.draining["683"] = clock[0] - 5.0
                self.register(
                    self.fleet_dir, "683", run_dir=new_run_dir, end_time=clock[0] + 7200.0
                )
                # Intentionally do NOT call incoming.discover() before supervise().
                asyncio.run(gateway.supervise(incoming))
                self.assertEqual([], quit_calls)
                self.assertNotIn("683", incoming.quitting)
                self.assertNotIn("683", incoming.draining)

                # Concurrent replacement during save_relay_jobs() (both same-dir later
                # end_time and different run_dir, without discover()) must skip quit AND
                # clear draining so the next sweep does not quit the new run either.
                for jid, rep_dir, rep_end in (
                    ("684", old_run_dir, clock[0] + 7200.0),
                    ("685", new_run_dir, clock[0] + 7200.0),
                ):
                    self.register(
                        self.fleet_dir, jid, run_dir=old_run_dir, end_time=clock[0] + 3600.0
                    )
                    incoming.discover()
                    incoming.backends[jid].healthy = True
                    incoming.draining[jid] = clock[0] - 5.0
                    orig_save = sup_mod.save_relay_jobs

                    async def save_and_replace(
                        fl, _jid=jid, _dir=rep_dir, _end=rep_end, _orig=orig_save
                    ):
                        ok = await _orig(fl)
                        self.register(self.fleet_dir, _jid, run_dir=_dir, end_time=_end)
                        return ok

                    with mock.patch.object(
                        sup_mod, "save_relay_jobs", side_effect=save_and_replace
                    ):
                        asyncio.run(gateway.supervise(incoming))
                    self.assertEqual([], quit_calls)
                    self.assertNotIn(jid, incoming.quitting)
                    self.assertNotIn(jid, incoming.draining)
                    incoming.discover()
                    asyncio.run(gateway.supervise(incoming))
                    self.assertEqual([], quit_calls)

                # Legacy 2-element handover record lacking run identity keeps routing
                # isolation but does NOT auto-issue serve.sh quit.
                self.register(
                    self.fleet_dir, "686", run_dir=new_run_dir, end_time=clock[0] + 7200.0
                )
                legacy = self.fleet()
                legacy.args.no_relay = False
                legacy.args.reclaim_after = 0.0
                legacy.discover()
                legacy.active = "681"
                legacy.backends["681"].healthy = True
                legacy.backends["686"].healthy = True
                sup_mod._apply_relay_jobs(
                    legacy,
                    {"pools": {}, "quitting": {"default": {"686": [clock[0] - 10.0, clock[0]]}}},
                    now=clock[0],
                )
                self.assertIn("686", legacy.quitting)
                self.assertNotIn("686", legacy.serving())
                asyncio.run(gateway.supervise(legacy))
                self.assertEqual([], quit_calls)
                self.assertIn("686", legacy.quitting)

                # First-time reclaim (draining, not yet quitting) whose registration
                # switched to a new run_dir before discover() must clear draining and
                # NOT issue quit to the new run_dir.
                self.register(
                    self.fleet_dir, "687", run_dir=old_run_dir, end_time=clock[0] + 3600.0
                )
                incoming.discover()
                incoming.backends["687"].healthy = True
                incoming.draining["687"] = clock[0] - 5.0
                self.register(
                    self.fleet_dir, "687", run_dir=new_run_dir, end_time=clock[0] + 7200.0
                )
                asyncio.run(gateway.supervise(incoming))
                self.assertEqual([], quit_calls)
                self.assertNotIn("687", incoming.draining)
                self.assertNotIn("687", incoming.quitting)

                # Concurrent replacement when save_relay_jobs() fails (returns False or
                # raises) must still clear draining/retry rather than restoring prev_deadline.
                for jid, fail_mode in (("688", "false"), ("689", "raise")):
                    self.register(
                        self.fleet_dir, jid, run_dir=old_run_dir, end_time=clock[0] + 3600.0
                    )
                    incoming.discover()
                    incoming.backends[jid].healthy = True
                    incoming.draining[jid] = clock[0] - 5.0

                    async def fail_and_replace(_fl, _jid=jid, _mode=fail_mode):
                        self.register(
                            self.fleet_dir, _jid, run_dir=new_run_dir, end_time=clock[0] + 7200.0
                        )
                        if _mode == "raise":
                            raise RuntimeError("disk fault")
                        return False

                    with mock.patch.object(
                        sup_mod, "save_relay_jobs", side_effect=fail_and_replace
                    ):
                        if fail_mode == "raise":
                            with self.assertRaises(RuntimeError):
                                asyncio.run(sup_mod._supervise_pool(incoming))
                        else:
                            asyncio.run(gateway.supervise(incoming))
                    self.assertEqual([], quit_calls)
                    self.assertNotIn(jid, incoming.quitting)
                    self.assertNotIn(jid, incoming.draining)
                    self.assertNotIn(jid, incoming.reclaim_retry)
                    incoming.discover()
                    asyncio.run(gateway.supervise(incoming))
                    self.assertEqual([], quit_calls)

                # Inherited quitting entry with saved_end_time=0 whose live_end_time
                # changes from 0 to >0 during save_relay_jobs() retains routing isolation
                # without auto-issuing quit.
                self.register(self.fleet_dir, "690", run_dir=old_run_dir, end_time=0.0)
                zero_end = self.fleet()
                zero_end.args.no_relay = False
                zero_end.args.reclaim_after = 0.0
                zero_end.discover()
                zero_end.active = "681"
                zero_end.backends["681"].healthy = True
                zero_end.backends["690"].healthy = True
                zero_end.quitting.add("690")
                zero_end.quitting_at["690"] = clock[0]
                zero_end.quitting_meta["690"] = (old_run_dir, 0.0)
                zero_end.draining["690"] = clock[0] + 100.0
                orig_save = sup_mod.save_relay_jobs

                async def save_and_fill_end(fl, _orig=orig_save):
                    ok = await _orig(fl)
                    self.register(
                        self.fleet_dir, "690", run_dir=old_run_dir, end_time=clock[0] + 7200.0
                    )
                    return ok

                with mock.patch.object(sup_mod, "save_relay_jobs", side_effect=save_and_fill_end):
                    asyncio.run(gateway.supervise(zero_end))
                self.assertEqual([], quit_calls)
                self.assertIn("690", zero_end.quitting)
                self.assertNotIn("690", zero_end.serving())

                # discover() refreshing an already-draining (not yet quitting) backend
                # into a new run_dir or later end_time clears draining/retry so supervise()
                # does NOT quit the new run.
                for jid, rep_dir, rep_end in (
                    ("691", new_run_dir, clock[0] + 7200.0),
                    ("692", old_run_dir, clock[0] + 7200.0),
                ):
                    self.register(
                        self.fleet_dir, jid, run_dir=old_run_dir, end_time=clock[0] + 3600.0
                    )
                    incoming.discover()
                    incoming.backends[jid].healthy = True
                    incoming.draining[jid] = clock[0] - 5.0
                    self.register(self.fleet_dir, jid, run_dir=rep_dir, end_time=rep_end)
                    incoming.discover()
                    self.assertNotIn(jid, incoming.draining)
                    self.assertNotIn(jid, incoming.quitting)
                    self.assertNotIn(jid, incoming.reclaim_retry)
                    asyncio.run(gateway.supervise(incoming))
                    self.assertEqual([], quit_calls)

                # Replacement occurring during rollback save_relay_jobs() after a failed
                # or raising run_serve_sh("quit") must clear draining/retry so a later
                # sweep after backoff does NOT quit the new run.
                for jid, fail_mode in (("693", "rc1"), ("694", "raise")):
                    self.register(
                        self.fleet_dir, jid, run_dir=old_run_dir, end_time=clock[0] + 3600.0
                    )
                    incoming.discover()
                    incoming.backends[jid].healthy = True
                    incoming.draining[jid] = clock[0] - 5.0
                    save_count = [0]
                    orig_save = sup_mod.save_relay_jobs

                    async def save_replace_on_rollback(
                        fl, _jid=jid, _cnt=save_count, _orig=orig_save
                    ):
                        _cnt[0] += 1
                        ok = await _orig(fl)
                        if _cnt[0] == 2:
                            self.register(
                                self.fleet_dir,
                                _jid,
                                run_dir=new_run_dir,
                                end_time=clock[0] + 7200.0,
                            )
                        return ok

                    async def failing_quit_once(_view, *argv, _mode=fail_mode):
                        quit_calls.append(argv)
                        if _mode == "raise":
                            raise RuntimeError("quit crashed")
                        return 1, "busy"

                    gateway.run_serve_sh = failing_quit_once
                    with mock.patch.object(
                        sup_mod, "save_relay_jobs", side_effect=save_replace_on_rollback
                    ):
                        if fail_mode == "raise":
                            with self.assertRaises(RuntimeError):
                                asyncio.run(sup_mod._supervise_pool(incoming))
                        else:
                            asyncio.run(gateway.supervise(incoming))
                    gateway.run_serve_sh = record_serve_sh
                    self.assertEqual([("quit", old_run_dir, "--no-run-id")], quit_calls)
                    quit_calls.clear()
                    self.assertNotIn(jid, incoming.quitting)
                    self.assertNotIn(jid, incoming.draining)
                    self.assertNotIn(jid, incoming.reclaim_retry)
                    clock[0] += 125.0
                    incoming.discover()
                    asyncio.run(gateway.supervise(incoming))
                    self.assertEqual([], quit_calls)

                # Transient disappearance + re-registration of the SAME run during
                # run_serve_sh("quit") recreates the Backend object, but must KEEP
                # quitting isolation intact (both in memory and on disk).
                self.register(
                    self.fleet_dir, "695", run_dir=old_run_dir, end_time=clock[0] + 3600.0
                )
                incoming.discover()
                incoming.backends["695"].healthy = True
                incoming.draining["695"] = clock[0] - 5.0

                async def quit_with_transient_bounce(_view, *argv):
                    quit_calls.append(argv)
                    reg_path = os.path.join(self.fleet_dir, "695.json")
                    os.unlink(reg_path)
                    incoming.discover()
                    self.assertNotIn("695", incoming.backends)
                    self.register(
                        self.fleet_dir, "695", run_dir=old_run_dir, end_time=clock[0] + 3600.0
                    )
                    incoming.discover()
                    incoming.backends["695"].healthy = True
                    return 0, "ok"

                gateway.run_serve_sh = quit_with_transient_bounce
                asyncio.run(gateway.supervise(incoming))
                gateway.run_serve_sh = record_serve_sh
                self.assertEqual([("quit", old_run_dir, "--no-run-id")], quit_calls)
                quit_calls.clear()
                self.assertIn("695", incoming.quitting)
                self.assertNotIn("695", incoming.serving())
                on_disk = sup_mod.read_relay_jobs(relay_path)
                self.assertIn("695", (on_disk or {}).get("quitting", {}).get("default", {}))
        finally:
            gateway.run_serve_sh = saved

    def test_per_run_id_distinguishes_same_dir_zero_end_time_requeue(self):
        import subprocess

        import gateway.supervisor as sup_mod

        clock = [8500.0]
        shared_dir = os.path.join(self.fleet_dir, "run_700_same_hour")
        os.makedirs(os.path.join(shared_dir, "control"), exist_ok=True)
        with open(os.path.join(shared_dir, "control", "job_id"), "w") as handle:
            handle.write("700\n")

        outgoing = self.fleet()
        outgoing.args.no_relay = False
        outgoing.args.reclaim_after = 0.0
        self.register(
            self.fleet_dir, "700", run_dir=shared_dir, end_time=0.0, run_id="run-old-uuid"
        )
        self.register(self.fleet_dir, "701", end_time=clock[0] + 3600.0, run_id="run-701")
        outgoing.discover()
        outgoing.active = "701"
        outgoing.backends["700"].healthy = True
        outgoing.backends["701"].healthy = True
        outgoing.draining["700"] = clock[0] - 10.0

        quit_calls = []

        async def record_serve_sh(_view, *argv):
            quit_calls.append(argv)
            return 0, "ok"

        saved = gateway.run_serve_sh
        gateway.run_serve_sh = record_serve_sh
        try:
            with mock.patch.object(sup_mod.time, "time", side_effect=lambda: clock[0]):
                asyncio.run(gateway.supervise(outgoing))
                self.assertIn("700", outgoing.quitting)
                self.assertEqual((shared_dir, 0.0, "run-old-uuid"), outgoing.quitting_meta["700"])
                self.assertEqual([("quit", shared_dir, "run-old-uuid")], quit_calls)
                quit_calls.clear()

                # Same-hour requeue: identical run_dir and end_time=0, supervisor missed
                # PENDING and discovers the replacement directly with a new run_id.
                self.register(
                    self.fleet_dir,
                    "700",
                    run_dir=shared_dir,
                    end_time=0.0,
                    run_id="run-new-uuid",
                )
                # Direct supervise() without discover() must detect the new run_id and
                # clear quitting/draining without sending quit to the replacement run.
                asyncio.run(gateway.supervise(outgoing))
                self.assertEqual([], quit_calls)
                self.assertNotIn("700", outgoing.quitting)
                self.assertNotIn("700", outgoing.draining)

                # Handover reload with stale quitting run_id against a replacement run
                # sharing run_dir and end_time=0 must NOT re-mark or quit the replacement.
                relay_path = sup_mod.relay_jobs_path(outgoing.args)
                with open(relay_path, "w") as handle:
                    json.dump(
                        {
                            "version": 1,
                            "pools": {"default": {}},
                            "quitting": {
                                "default": {
                                    "700": [
                                        clock[0] - 10.0,
                                        clock[0] - 5.0,
                                        shared_dir,
                                        0.0,
                                        "run-old-uuid",
                                    ]
                                }
                            },
                        },
                        handle,
                    )
                incoming = self.fleet()
                incoming.args.no_relay = False
                incoming.args.reclaim_after = 0.0
                incoming.discover()
                incoming.backends["700"].healthy = True
                incoming.backends["701"].healthy = True
                sup_mod.load_relay_jobs(incoming, now=clock[0] + 1.0)
                self.assertNotIn("700", incoming.quitting)
                self.assertNotIn("700", incoming.draining)
                asyncio.run(gateway.supervise(incoming))
                self.assertEqual([], quit_calls)
                self.assertFalse((sup_mod.read_relay_jobs(relay_path) or {}).get("quitting"))

                # Same-run handover retry with end_time=0 and matching run_id IS allowed
                # because run_id unambiguously identifies the quitting run.
                with open(relay_path, "w") as handle:
                    json.dump(
                        {
                            "version": 1,
                            "pools": {"default": {}},
                            "quitting": {
                                "default": {
                                    "700": [
                                        clock[0] - 10.0,
                                        clock[0] - 5.0,
                                        shared_dir,
                                        0.0,
                                        "run-old-uuid",
                                    ]
                                }
                            },
                        },
                        handle,
                    )
                self.register(
                    self.fleet_dir,
                    "700",
                    run_dir=shared_dir,
                    end_time=0.0,
                    run_id="run-old-uuid",
                )
                same_run = self.fleet()
                same_run.args.no_relay = False
                same_run.args.reclaim_after = 0.0
                same_run.discover()
                same_run.active = "701"
                same_run.backends["700"].healthy = True
                same_run.backends["701"].healthy = True
                sup_mod.load_relay_jobs(same_run, now=clock[0] + 2.0)
                self.assertIn("700", same_run.quitting)
                asyncio.run(gateway.supervise(same_run))
                self.assertEqual([("quit", shared_dir, "run-old-uuid")], quit_calls)
                quit_calls.clear()

                # Pre-upgrade handover record (4-element quitting entry lacking run_id)
                # against a live backend that publishes run_id keeps routing isolation
                # and skips auto-quit.
                with open(relay_path, "w") as handle:
                    json.dump(
                        {
                            "version": 1,
                            "pools": {"default": {}},
                            "quitting": {
                                "default": {
                                    "700": [clock[0] - 10.0, clock[0] - 5.0, shared_dir, 0.0]
                                }
                            },
                        },
                        handle,
                    )
                legacy_handover = self.fleet()
                legacy_handover.args.no_relay = False
                legacy_handover.args.reclaim_after = 0.0
                legacy_handover.discover()
                legacy_handover.active = "701"
                legacy_handover.backends["700"].healthy = True
                legacy_handover.backends["701"].healthy = True
                sup_mod.load_relay_jobs(legacy_handover, now=clock[0] + 3.0)
                self.assertIn("700", legacy_handover.quitting)
                self.assertNotIn("700", legacy_handover.serving())
                asyncio.run(gateway.supervise(legacy_handover))
                self.assertEqual([], quit_calls)

                # Backend.refresh resets end_time when run_id changes instead of carrying
                # over the previous run's end_time into a replacement that publishes 0.
                self.register(
                    self.fleet_dir,
                    "702",
                    run_dir=shared_dir,
                    end_time=clock[0] + 3600.0,
                    run_id="run-702-a",
                )
                incoming.discover()
                self.assertEqual(clock[0] + 3600.0, incoming.backends["702"].end_time)
                self.register(
                    self.fleet_dir,
                    "702",
                    run_dir=shared_dir,
                    end_time=0.0,
                    run_id="run-702-b",
                )
                incoming.discover()
                self.assertEqual("run-702-b", incoming.backends["702"].run_id)
                self.assertEqual(0.0, incoming.backends["702"].end_time)

                # serve.sh quit <run_dir> <run_id> refuses to touch control/quit when a
                # replacement run has already written a newer control/run_id.
                serve_sh = os.path.join(
                    os.path.dirname(os.path.dirname(gateway.__file__)), "slurm", "serve.sh"
                )
                with open(os.path.join(shared_dir, "control", "run_id"), "w") as handle:
                    handle.write("run-new-uuid\n")
                res = subprocess.run(
                    ["bash", serve_sh, "quit", shared_dir, "run-old-uuid"],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=30,
                )
                self.assertEqual(0, res.returncode, res.stderr)
                self.assertIn("ignoring stale quit", res.stdout)
                self.assertFalse(os.path.exists(os.path.join(shared_dir, "control", "quit")))

                res_ok = subprocess.run(
                    ["bash", serve_sh, "quit", shared_dir, "run-new-uuid"],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=30,
                )
                self.assertEqual(0, res_ok.returncode, res_ok.stderr)
                with open(os.path.join(shared_dir, "control", "quit")) as handle:
                    self.assertEqual("run-new-uuid", handle.read().strip())

                # Unconditional manual `serve.sh quit <run_dir>` replaces any stale
                # run-scoped quit marker with an empty file.
                res_manual = subprocess.run(
                    ["bash", serve_sh, "quit", shared_dir],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=30,
                )
                self.assertEqual(0, res_manual.returncode, res_manual.stderr)
                with open(os.path.join(shared_dir, "control", "quit")) as handle:
                    self.assertEqual("", handle.read())
                os.unlink(os.path.join(shared_dir, "control", "quit"))

                # Legacy auto-quit (`--no-run-id`) refuses to write control/quit once a
                # run_id-aware replacement controller has published control/run_id, and
                # writes `--no-run-id` (ignored by new controllers, honored by legacy)
                # when no control/run_id exists.
                res_legacy_blocked = subprocess.run(
                    ["bash", serve_sh, "quit", shared_dir, "--no-run-id"],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=30,
                )
                self.assertEqual(0, res_legacy_blocked.returncode, res_legacy_blocked.stderr)
                self.assertIn("ignoring stale legacy quit", res_legacy_blocked.stdout)
                self.assertFalse(os.path.exists(os.path.join(shared_dir, "control", "quit")))

                os.unlink(os.path.join(shared_dir, "control", "run_id"))
                res_legacy_ok = subprocess.run(
                    ["bash", serve_sh, "quit", shared_dir, "--no-run-id"],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=30,
                )
                self.assertEqual(0, res_legacy_ok.returncode, res_legacy_ok.stderr)
                with open(os.path.join(shared_dir, "control", "quit")) as handle:
                    self.assertEqual("--no-run-id", handle.read().strip())

                # Shared .quit.lock serializes run_id publication and quit writers so a
                # delayed stale --no-run-id quit cannot overwrite a valid new quit.
                import fcntl

                shim_dir = os.path.join(self.tmp, "flock_shim")
                os.makedirs(shim_dir, exist_ok=True)
                real_flock = shutil.which("flock")
                self.assertIsNotNone(real_flock)
                flock_shim = os.path.join(shim_dir, "flock")
                with open(flock_shim, "w") as handle:
                    handle.write(
                        "#!/bin/sh\n"
                        'if [ -n "${FLOCK_ENTERED_FILE:-}" ] && [ -n "${FLOCK_EXPECTED_PATH:-}" ]; then\n'
                        '    fd_target="$(readlink -f /proc/self/fd/9 2>/dev/null || true)"\n'
                        '    if [ "${fd_target}" = "${FLOCK_EXPECTED_PATH}" ]; then\n'
                        f'        if "{real_flock}" -n "$@"; then\n'
                        "            exit 0\n"
                        "        fi\n"
                        '        printf "1\\n" > "${FLOCK_ENTERED_FILE}"\n'
                        "    fi\n"
                        "fi\n"
                        f'exec "{real_flock}" "$@"\n'
                    )
                os.chmod(flock_shim, 0o755)

                entered_quit = os.path.join(shim_dir, "entered_quit")
                lock_path = os.path.join(shared_dir, "control", ".quit.lock")
                quit_env = dict(os.environ)
                quit_env["PATH"] = shim_dir + os.pathsep + quit_env.get("PATH", "")
                quit_env["FLOCK_ENTERED_FILE"] = entered_quit
                quit_env["FLOCK_EXPECTED_PATH"] = os.path.realpath(lock_path)
                with open(lock_path, "w") as lock_handle:
                    fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
                    stale_proc = subprocess.Popen(
                        ["bash", serve_sh, "quit", shared_dir, "--no-run-id"],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        env=quit_env,
                    )
                    deadline_wait = time.monotonic() + 5.0
                    while not os.path.exists(entered_quit) and time.monotonic() < deadline_wait:
                        time.sleep(0.01)
                    self.assertTrue(
                        os.path.exists(entered_quit),
                        "serve.sh quit did not acquire .quit.lock via flock",
                    )
                    self.assertIsNone(
                        stale_proc.poll(),
                        "serve.sh quit exited instead of blocking on .quit.lock",
                    )
                    with open(os.path.join(shared_dir, "control", "run_id"), "w") as handle:
                        handle.write("run-new-uuid\n")
                    with open(os.path.join(shared_dir, "control", "quit"), "w") as handle:
                        handle.write("run-new-uuid\n")
                    self.assertIsNone(stale_proc.poll())
                    fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
                stale_out, stale_err = stale_proc.communicate(timeout=10)
                self.assertEqual(0, stale_proc.returncode, stale_err)
                self.assertIn("ignoring stale legacy quit", stale_out)
                with open(os.path.join(shared_dir, "control", "quit")) as handle:
                    self.assertEqual("run-new-uuid", handle.read().strip())

                # Real `serve.sh run` startup cleanup + control/run_id publication also
                # blocks on the same .quit.lock before touching control/quit or run_id.
                tests_dir = os.path.dirname(os.path.abspath(__file__))
                if tests_dir not in sys.path:
                    sys.path.insert(0, tests_dir)
                import launcher_stubs

                run_root = os.path.join(self.tmp, "run_lock_test")
                os.makedirs(run_root, exist_ok=True)
                bin_dir, stub_log = launcher_stubs.make_stub_bin(run_root)
                date_stub = os.path.join(bin_dir, "date")
                with open(date_stub, "w") as handle:
                    handle.write(
                        "#!/usr/bin/env python3\n"
                        "import subprocess, sys\n"
                        'pinned = {"+%Y-%m": "2026-10", "+%d": "09", "+%m%d%H": "100908"}\n'
                        "if len(sys.argv) == 2 and sys.argv[1] in pinned:\n"
                        "    print(pinned[sys.argv[1]])\n"
                        "    sys.exit(0)\n"
                        'sys.exit(subprocess.call(["/bin/date"] + sys.argv[1:]))\n'
                    )
                os.chmod(date_stub, 0o755)
                deploy_yaml = launcher_stubs.write_deployment(run_root)
                run_dir_4242 = os.path.join(
                    run_root, "var", "2026-10", "09", "tester_100908_4242_fleet_model-a_i00"
                )
                ctrl_4242 = os.path.join(run_dir_4242, "control")
                os.makedirs(ctrl_4242, exist_ok=True)
                with open(os.path.join(ctrl_4242, "run_id"), "w") as handle:
                    handle.write("run-prev-startup\n")
                with open(os.path.join(ctrl_4242, "quit"), "w") as handle:
                    handle.write("run-prev-startup\n")

                entered_run = os.path.join(shim_dir, "entered_run")
                run_env = launcher_stubs.stub_env(
                    run_root,
                    bin_dir,
                    stub_log,
                    SLURM_JOB_NODELIST="node1",
                    STUB_SERVE_MARKER="",
                )
                run_lock_path = os.path.join(ctrl_4242, ".quit.lock")
                run_env["PATH"] = shim_dir + os.pathsep + run_env["PATH"]
                run_env["FLOCK_ENTERED_FILE"] = entered_run
                run_env["FLOCK_EXPECTED_PATH"] = os.path.realpath(run_lock_path)

                run_proc = None
                try:
                    with open(run_lock_path, "w") as run_lock:
                        fcntl.flock(run_lock.fileno(), fcntl.LOCK_EX)
                        run_proc = subprocess.Popen(
                            ["bash", serve_sh, "run", "--yaml", deploy_yaml, "--label", "i00"],
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            text=True,
                            env=run_env,
                        )
                        deadline_wait = time.monotonic() + 10.0
                        while not os.path.exists(entered_run) and time.monotonic() < deadline_wait:
                            time.sleep(0.02)
                        self.assertTrue(
                            os.path.exists(entered_run),
                            "serve.sh run did not acquire .quit.lock during startup",
                        )
                        self.assertIsNone(run_proc.poll())
                        # While locked, startup must NOT yet have wiped quit or run_id.
                        self.assertTrue(os.path.exists(os.path.join(ctrl_4242, "quit")))
                        with open(os.path.join(ctrl_4242, "run_id")) as handle:
                            self.assertEqual("run-prev-startup", handle.read().strip())
                        fcntl.flock(run_lock.fileno(), fcntl.LOCK_UN)

                    new_run_id = ""
                    deadline_wait = time.monotonic() + 10.0
                    while time.monotonic() < deadline_wait:
                        try:
                            with open(os.path.join(ctrl_4242, "run_id")) as handle:
                                candidate = handle.read().strip()
                        except OSError:
                            candidate = ""
                        if candidate and candidate != "run-prev-startup":
                            new_run_id = candidate
                            break
                        time.sleep(0.02)
                    self.assertTrue(new_run_id, "serve.sh run did not publish a new control/run_id")
                    self.assertFalse(os.path.exists(os.path.join(ctrl_4242, "quit")))

                    # Stale quit with the old run_id is ignored; quit with new_run_id exits cleanly.
                    res_run_stale = subprocess.run(
                        ["bash", serve_sh, "quit", run_dir_4242, "run-prev-startup"],
                        capture_output=True,
                        text=True,
                        check=False,
                        timeout=30,
                    )
                    self.assertEqual(0, res_run_stale.returncode, res_run_stale.stderr)
                    self.assertIn("ignoring stale quit", res_run_stale.stdout)
                    res_run_quit = subprocess.run(
                        ["bash", serve_sh, "quit", run_dir_4242, new_run_id],
                        capture_output=True,
                        text=True,
                        check=False,
                        timeout=30,
                    )
                    self.assertEqual(0, res_run_quit.returncode, res_run_quit.stderr)
                    run_out, run_err = run_proc.communicate(timeout=15)
                    self.assertEqual(0, run_proc.returncode, run_err + "\n" + run_out)
                finally:
                    if run_proc is not None and run_proc.poll() is None:
                        run_proc.kill()
                        run_proc.wait(timeout=5)

                # Legacy (no run_id, end_time>0) draining backend replaced by a new
                # run_id with end_time=0 resets end_time and clears draining without quit.
                self.register(self.fleet_dir, "703", run_dir=shared_dir, end_time=clock[0] + 500.0)
                incoming.discover()
                incoming.backends["703"].healthy = True
                incoming.draining["703"] = clock[0] - 10.0
                self.register(
                    self.fleet_dir, "703", run_dir=shared_dir, end_time=0.0, run_id="run-703-new"
                )
                incoming.discover()
                self.assertEqual(0.0, incoming.backends["703"].end_time)
                self.assertNotIn("703", incoming.draining)
                asyncio.run(gateway.supervise(incoming))
                self.assertEqual([], quit_calls)

                # Superseded state must NOT leak across a run_id change (neither via
                # discover() nor via direct supervise() before discover()).
                for jid, call_discover in (("704", True), ("705", False)):
                    self.register(
                        self.fleet_dir,
                        jid,
                        run_dir=shared_dir,
                        end_time=clock[0] + 500.0,
                        run_id="run-%s-old" % jid,
                    )
                    incoming.discover()
                    incoming.active = "701"
                    incoming.backends["701"].healthy = True
                    incoming.backends["701"].healthy_since = clock[0] - 86400.0
                    incoming.backends[jid].healthy = True
                    incoming.superseded.add(jid)
                    self.register(
                        self.fleet_dir,
                        jid,
                        run_dir=shared_dir,
                        end_time=0.0,
                        run_id="run-%s-new" % jid,
                    )
                    if call_discover:
                        incoming.discover()
                        self.assertNotIn(jid, incoming.superseded)
                    asyncio.run(gateway.supervise(incoming))
                    self.assertEqual([], quit_calls)
                    self.assertNotIn(jid, incoming.draining)
                    self.assertNotIn(jid, incoming.quitting)

                # Legacy handover quitting record (saved_end>0, no run_id) against a
                # legacy replacement publishing end_time=0 (no run_id) skips auto-quit.
                self.register(self.fleet_dir, "706", run_dir=shared_dir, end_time=0.0)
                legacy_zero = self.fleet()
                legacy_zero.args.no_relay = False
                legacy_zero.args.reclaim_after = 0.0
                legacy_zero.discover()
                legacy_zero.active = "701"
                legacy_zero.backends["701"].healthy = True
                legacy_zero.backends["706"].healthy = True
                sup_mod._apply_relay_jobs(
                    legacy_zero,
                    {
                        "version": 1,
                        "pools": {"default": {}},
                        "quitting": {
                            "default": {
                                "706": [
                                    clock[0] - 10.0,
                                    clock[0] - 5.0,
                                    shared_dir,
                                    clock[0] + 500.0,
                                ]
                            }
                        },
                    },
                    now=clock[0],
                )
                self.assertIn("706", legacy_zero.quitting)
                asyncio.run(gateway.supervise(legacy_zero))
                self.assertEqual([], quit_calls)

                # Concurrent run_id replacement during save_relay_jobs() skips quit and
                # clears draining/quitting cleanly.
                self.register(
                    self.fleet_dir,
                    "707",
                    run_dir=shared_dir,
                    end_time=0.0,
                    run_id="run-707-old",
                )
                incoming.discover()
                incoming.backends["707"].healthy = True
                incoming.draining["707"] = clock[0] - 5.0
                orig_save = sup_mod.save_relay_jobs

                async def save_and_swap_run_id(fl, _orig=orig_save):
                    ok = await _orig(fl)
                    self.register(
                        self.fleet_dir,
                        "707",
                        run_dir=shared_dir,
                        end_time=0.0,
                        run_id="run-707-new",
                    )
                    return ok

                with mock.patch.object(
                    sup_mod, "save_relay_jobs", side_effect=save_and_swap_run_id
                ):
                    asyncio.run(gateway.supervise(incoming))
                self.assertEqual([], quit_calls)
                self.assertNotIn("707", incoming.quitting)
                self.assertNotIn("707", incoming.draining)
                self.assertFalse(incoming.backends["707"].healthy)
                self.assertNotIn("707", incoming.serving())
        finally:
            gateway.run_serve_sh = saved

    def test_replacement_run_requires_fresh_health_probe_before_routing(self):
        import gateway.health as health_mod
        import gateway.supervisor as sup_mod

        clock = [9000.0]
        shared_dir = os.path.join(self.fleet_dir, "run_710_same_addr")
        os.makedirs(os.path.join(shared_dir, "control"), exist_ok=True)
        with open(os.path.join(shared_dir, "control", "job_id"), "w") as handle:
            handle.write("710\n")

        fleet = self.fleet()
        fleet.args.no_relay = False
        fleet.args.reclaim_after = 0.0
        self.register(self.fleet_dir, "710", run_dir=shared_dir, end_time=0.0, run_id="run-710-old")
        self.register(self.fleet_dir, "711", end_time=clock[0] + 3600.0, run_id="run-711")
        fleet.discover()
        fleet.active = "711"
        fleet.backends["710"].healthy = True
        fleet.backends["710"].healthy_since = clock[0] - 120.0
        fleet.backends["710"].timeouts = 2
        fleet.backends["710"].refusals = [clock[0] - 1.0]
        fleet.backends["711"].healthy = True
        fleet.quitting.add("710")
        fleet.quitting_at["710"] = clock[0] - 10.0
        fleet.quitting_meta["710"] = (shared_dir, 0.0, "run-710-old")
        fleet.draining["710"] = clock[0] - 10.0

        # Normal same-run refresh (late end_time resolution from 0.0 -> future AND
        # earlier preemption end_time) preserves healthy=True and health_epoch.
        self.register(
            self.fleet_dir, "712", run_dir=shared_dir, end_time=0.0, run_id="run-712-same"
        )
        fleet.discover()
        fleet.backends["712"].healthy = True
        fleet.backends["712"].healthy_since = clock[0] - 60.0
        epoch_712 = fleet.backends["712"].health_epoch
        self.register(
            self.fleet_dir,
            "712",
            run_dir=shared_dir,
            end_time=clock[0] + 3600.0,
            run_id="run-712-same",
        )
        fleet.discover()
        self.assertTrue(fleet.backends["712"].healthy)
        self.assertEqual(epoch_712, fleet.backends["712"].health_epoch)
        self.assertIn("712", fleet.serving())
        # Preemption notice moves end_time earlier on the same run: stays healthy.
        self.register(
            self.fleet_dir,
            "712",
            run_dir=shared_dir,
            end_time=clock[0] + 1800.0,
            run_id="run-712-same",
        )
        fleet.discover()
        self.assertTrue(fleet.backends["712"].healthy)
        self.assertEqual(epoch_712, fleet.backends["712"].health_epoch)

        # Extending end_time on the same explicit run_id also preserves healthy=True,
        # health_epoch, and active status.
        fleet.active = "712"
        self.register(
            self.fleet_dir,
            "712",
            run_dir=shared_dir,
            end_time=clock[0] + 5400.0,
            run_id="run-712-same",
        )
        fleet.discover()
        self.assertTrue(fleet.backends["712"].healthy)
        self.assertEqual(epoch_712, fleet.backends["712"].health_epoch)
        self.assertEqual("712", fleet.active)

        # Legacy registration (no run_id) with extended end_time still counts as
        # a replacement and resets health, and a late snapshot of the earlier
        # legacy run MUST NOT roll back end_time/state/port.
        self.register(self.fleet_dir, "713", run_dir=shared_dir, end_time=clock[0] + 3600.0)
        fleet.discover()
        stale_legacy_713 = fleet.read_registrations()
        fleet.backends["713"].healthy = True
        self.register(self.fleet_dir, "713", run_dir=shared_dir, end_time=clock[0] + 7200.0)
        fleet.discover()
        self.assertFalse(fleet.backends["713"].healthy)
        health_mod.apply_probe(fleet.backends["713"], "ok", fleet.args.unhealthy_after)
        fleet.discover(stale_legacy_713)
        self.assertEqual(clock[0] + 7200.0, fleet.backends["713"].end_time)
        self.assertTrue(fleet.backends["713"].healthy)

        # Legacy -> explicit run_id replacement: a late snapshot of the legacy run
        # MUST NOT roll back the replacement or retire the new explicit run_id.
        self.register(self.fleet_dir, "714", run_dir=shared_dir, end_time=clock[0] + 3600.0)
        fleet.discover()
        legacy_714_records = fleet.read_registrations()
        fleet.backends["714"].healthy = True
        self.register(
            self.fleet_dir, "714", run_dir=shared_dir, end_time=0.0, run_id="run-714-explicit"
        )
        fleet.discover()
        self.assertEqual("run-714-explicit", fleet.backends["714"].run_id)
        health_mod.apply_probe(fleet.backends["714"], "ok", fleet.args.unhealthy_after)
        self.assertTrue(fleet.backends["714"].healthy)
        fleet.discover(legacy_714_records)
        self.assertEqual("run-714-explicit", fleet.backends["714"].run_id)
        self.assertTrue(fleet.backends["714"].healthy)

        # Malformed late snapshots of a retired run (port=0 OR bad heartbeat) MUST
        # be dropped before validation so they never drop or block the live replacement.
        for patch in ({"url": "http://127.0.0.1:0"}, {"heartbeat": "bad"}):
            bad_retired_714 = [
                (
                    path,
                    dict(rec, **patch) if str(rec.get("job_id")) == "714" else rec,
                    pool,
                )
                for path, rec, pool in legacy_714_records
            ]
            fleet.discover(bad_retired_714)
            self.assertIn("714", fleet.backends)
            self.assertEqual("run-714-explicit", fleet.backends["714"].run_id)
            self.assertTrue(fleet.backends["714"].healthy)
            self.assertFalse(fleet.backends["714"].awaiting_rediscovery)

        # A real newer legacy run D (later end_time on disk) replacing explicit B
        # is accepted cleanly rather than blocked by earlier retired legacy A.
        self.register(self.fleet_dir, "714", run_dir=shared_dir, end_time=clock[0] + 9000.0)
        fleet.discover()
        self.assertEqual("", fleet.backends["714"].run_id)
        self.assertEqual(clock[0] + 9000.0, fleet.backends["714"].end_time)
        self.assertFalse(fleet.backends["714"].healthy)

        # Unseen intermediate snapshot B must NOT roll back C (even AFTER C has
        # been discovered and marked healthy!), AND bad heartbeat on stale A
        # while awaiting_rediscovery must NOT drop A and lose isolation, AND
        # revive_failed must NOT restart replacement B/C while awaiting_rediscovery.
        self.register(self.fleet_dir, "715", run_dir=shared_dir, end_time=0.0, run_id="run-715-A")
        fleet.discover()
        a_715_records = fleet.read_registrations()
        health_mod.apply_probe(fleet.backends["715"], "ok", fleet.args.unhealthy_after)
        fleet.backends["715"].state = "attempt 1 exited with status 143; allocation retained"
        fleet.quitting.add("715")
        fleet.quitting_at["715"] = clock[0] - 5.0
        fleet.quitting_meta["715"] = (shared_dir, 0.0, "run-715-A")
        fleet.draining["715"] = clock[0] - 5.0
        self.register(self.fleet_dir, "715", run_dir=shared_dir, end_time=0.0, run_id="run-715-B")
        intermediate_715_records = fleet.read_registrations()
        self.register(self.fleet_dir, "715", run_dir=shared_dir, end_time=0.0, run_id="run-715-C")
        late_c_715_records = fleet.read_registrations()
        with mock.patch.object(sup_mod.time, "time", side_effect=lambda: clock[0]):
            asyncio.run(gateway.supervise(fleet))
        self.assertTrue(fleet.backends["715"].awaiting_rediscovery)
        # revive_failed must skip awaiting_rediscovery so old A's failure state
        # never triggers a restart on new C's run_dir.
        revive_calls = []
        with (
            mock.patch.object(
                sup_mod, "slurm_preemption_notice", new=mock.AsyncMock(return_value=None)
            ),
            mock.patch.object(
                sup_mod,
                "run_serve_sh",
                side_effect=lambda *a, **kw: revive_calls.append(a),
            ),
        ):
            asyncio.run(sup_mod.revive_dead_backends(fleet, clock[0]))
        self.assertEqual([], revive_calls)
        # Bad heartbeat on stale A while awaiting_rediscovery preserves A's
        # awaiting_rediscovery isolation rather than deleting it.
        bad_hb_a = [
            (
                path,
                dict(rec, heartbeat="bad") if str(rec.get("job_id")) == "715" else rec,
                pool,
            )
            for path, rec, pool in a_715_records
        ]
        fleet.discover(bad_hb_a)
        self.assertIn("715", fleet.backends)
        self.assertTrue(fleet.backends["715"].awaiting_rediscovery)
        fleet.discover(intermediate_715_records)
        self.assertTrue(fleet.backends["715"].awaiting_rediscovery)
        self.assertEqual("run-715-A", fleet.backends["715"].run_id)
        self.register(self.fleet_dir, "715", run_dir=shared_dir, end_time=0.0, run_id="run-715-D")
        fleet.discover()
        self.assertFalse(fleet.backends["715"].awaiting_rediscovery)
        self.assertEqual("run-715-D", fleet.backends["715"].run_id)
        health_mod.apply_probe(fleet.backends["715"], "ok", fleet.args.unhealthy_after)
        # Both unseen intermediate B and late C arriving AFTER D is healthy are dropped.
        fleet.discover(intermediate_715_records)
        fleet.discover(late_c_715_records)
        self.assertEqual("run-715-D", fleet.backends["715"].run_id)
        self.assertTrue(fleet.backends["715"].healthy)

        # Same-dir legacy A(100) -> C(200) -> D(300): late C(200) with either
        # valid or bad heartbeat must NOT roll back or drop D(300).
        self.register(self.fleet_dir, "716", run_dir=shared_dir, end_time=clock[0] + 100.0)
        fleet.discover()
        health_mod.apply_probe(fleet.backends["716"], "ok", fleet.args.unhealthy_after)
        fleet.quitting.add("716")
        fleet.quitting_at["716"] = clock[0] - 5.0
        fleet.quitting_meta["716"] = (shared_dir, clock[0] + 100.0, "")
        fleet.draining["716"] = clock[0] - 5.0
        self.register(self.fleet_dir, "716", run_dir=shared_dir, end_time=clock[0] + 200.0)
        late_c_716 = fleet.read_registrations()
        with mock.patch.object(sup_mod.time, "time", side_effect=lambda: clock[0]):
            asyncio.run(gateway.supervise(fleet))
        self.register(self.fleet_dir, "716", run_dir=shared_dir, end_time=clock[0] + 300.0)
        fleet.discover()
        health_mod.apply_probe(fleet.backends["716"], "ok", fleet.args.unhealthy_after)
        fleet.discover(late_c_716)
        self.assertEqual(clock[0] + 300.0, fleet.backends["716"].end_time)
        self.assertTrue(fleet.backends["716"].healthy)
        bad_hb_c_716 = [
            (
                path,
                dict(rec, heartbeat="bad") if str(rec.get("job_id")) == "716" else rec,
                pool,
            )
            for path, rec, pool in late_c_716
        ]
        fleet.discover(bad_hb_c_716)
        self.assertIn("716", fleet.backends)
        self.assertEqual(clock[0] + 300.0, fleet.backends["716"].end_time)
        self.assertTrue(fleet.backends["716"].healthy)

        # Legacy A(200) -> supervisor observes explicit B -> disk moves to legacy
        # D(150) (earlier end_time than A): post-barrier snapshot clears
        # awaiting_rediscovery cleanly instead of getting stuck.
        self.register(self.fleet_dir, "718", run_dir=shared_dir, end_time=clock[0] + 200.0)
        fleet.discover()
        health_mod.apply_probe(fleet.backends["718"], "ok", fleet.args.unhealthy_after)
        fleet.quitting.add("718")
        fleet.quitting_at["718"] = clock[0] - 5.0
        fleet.quitting_meta["718"] = (shared_dir, clock[0] + 200.0, "")
        fleet.draining["718"] = clock[0] - 5.0
        self.register(self.fleet_dir, "718", run_dir=shared_dir, end_time=0.0, run_id="run-718-B")
        with mock.patch.object(sup_mod.time, "time", side_effect=lambda: clock[0]):
            asyncio.run(gateway.supervise(fleet))
        self.assertTrue(fleet.backends["718"].awaiting_rediscovery)
        self.register(self.fleet_dir, "718", run_dir=shared_dir, end_time=clock[0] + 150.0)
        fleet.discover()
        self.assertFalse(fleet.backends["718"].awaiting_rediscovery)
        self.assertEqual("", fleet.backends["718"].run_id)
        self.assertEqual(clock[0] + 150.0, fleet.backends["718"].end_time)
        self.assertFalse(fleet.backends["718"].healthy)

        # Health A -> snap_B -> disk=C -> discover(snap_B) immediately isolates A;
        # after discover() applies C and C passes probe, replaying snap_B is
        # dropped in O(1) without touching disk (even if disk is unreadable).
        self.register(self.fleet_dir, "719", run_dir=shared_dir, end_time=0.0, run_id="run-719-A")
        fleet.discover()
        health_mod.apply_probe(fleet.backends["719"], "ok", fleet.args.unhealthy_after)
        self.register(self.fleet_dir, "719", run_dir=shared_dir, end_time=0.0, run_id="run-719-B")
        snap_b_719 = fleet.read_registrations()
        self.register(self.fleet_dir, "719", run_dir=shared_dir, end_time=0.0, run_id="run-719-C")
        fleet.discover(snap_b_719)
        self.assertFalse(fleet.backends["719"].healthy)
        self.assertEqual("run-719-B", fleet.backends["719"].run_id)
        fleet.discover()
        self.assertEqual("run-719-C", fleet.backends["719"].run_id)
        health_mod.apply_probe(fleet.backends["719"], "ok", fleet.args.unhealthy_after)
        os.unlink(os.path.join(self.fleet_dir, "719.json"))
        fleet.discover(snap_b_719)
        self.assertEqual("run-719-C", fleet.backends["719"].run_id)
        self.assertTrue(fleet.backends["719"].healthy)
        # Re-register 719 so subsequent fleet.discover() calls do not retire it mid-test.
        self.register(
            self.fleet_dir,
            "719",
            run_dir=shared_dir,
            end_time=0.0,
            run_id="run-719-C",
            state="stopped; allocation retained",
        )

        # supervise_pending skips awaiting_rediscovery, and revive_dead_backends
        # re-verifies epoch/identity after awaiting slurm_preemption_notice().
        b719 = fleet.backends["719"]
        b719.state = "stopped; allocation retained"
        b719.reset_health(awaiting_rediscovery=True)
        fleet.pending = ("719", clock[0])
        pending_restarts = []
        with mock.patch.object(
            sup_mod, "run_serve_sh", side_effect=lambda *a, **kw: pending_restarts.append(a)
        ):
            asyncio.run(sup_mod.supervise_pending(fleet, clock[0]))
        self.assertEqual([], pending_restarts)
        fleet.pending = None
        b719.reset_health(awaiting_rediscovery=False)
        b719.state = "stopped; allocation retained"

        async def swap_during_preemption(*_args):
            self.register(
                self.fleet_dir, "719", run_dir=shared_dir, end_time=0.0, run_id="run-719-D"
            )
            fleet.discover()
            health_mod.apply_probe(fleet.backends["719"], "ok", fleet.args.unhealthy_after)
            return None

        revive_race_calls = []
        with (
            mock.patch.object(
                sup_mod, "slurm_preemption_notice", side_effect=swap_during_preemption
            ),
            mock.patch.object(
                sup_mod, "run_serve_sh", side_effect=lambda *a, **kw: revive_race_calls.append(a)
            ),
        ):
            asyncio.run(sup_mod.revive_dead_backends(fleet, clock[0]))
        self.assertEqual([], revive_race_calls)

        # Same-run refresh with invalid port, invalid hostname/IPv6, >63-char label,
        # trailing newline, empty string, or null URL must be atomic: preserves
        # health AND leaves heartbeat, end_time, state, and manual untouched.
        b712 = fleet.backends["712"]
        snap_712 = (b712.url, b712.heartbeat, b712.end_time, b712.state, b712.manual, b712.healthy)
        reg_712 = os.path.join(self.fleet_dir, "712.json")
        with open(reg_712) as handle:
            payload_712 = json.load(handle)
        for bad_same_url in (
            "http://127.0.0.1:65536",
            "http://bad host:80",
            "http://a..b:80",
            "http://" + ("a" * 64) + ".local:80",
            "http://[dead]:80",
            "http://127.0.0.1:80\n",
            "",
            None,
        ):
            with open(reg_712, "w") as handle:
                json.dump(
                    dict(
                        payload_712,
                        url=bad_same_url,
                        heartbeat=b712.heartbeat + 10.0,
                        end_time=b712.end_time + 100.0,
                        state="mutated",
                        manual=True,
                    ),
                    handle,
                )
            fleet.discover()
            self.assertEqual(
                snap_712,
                (b712.url, b712.heartbeat, b712.end_time, b712.state, b712.manual, b712.healthy),
            )
        # Valid IPv6 URL strips brackets from backend.host for open_connection()
        # while formatting RFC 9110 bracketed Host headers for HTTP requests.
        ipv6_backend = gateway.Backend(
            {
                "job_id": "717",
                "url": "http://[::1]:8123",
                "heartbeat": clock[0],
                "end_time": 0.0,
            }
        )
        self.assertEqual("::1", ipv6_backend.host)
        self.assertEqual(8123, ipv6_backend.port)
        proxy_server = gateway.Gateway(fleet)
        head_bytes = proxy_server.upstream_head(ipv6_backend, "GET", "/v1/models", [], "u")
        self.assertIn(b"Host: [::1]:8123\r\n", head_bytes)

        # In-flight proxy connect: even if replacement already passed probe
        # (healthy=True again) with a bumped health_epoch while awaiting
        # open_connection(), proxy() closes the upstream writer and raises
        # ConnectionError before writing any request bytes.
        written = []
        closed = []

        class FakeWriter:
            def write(self, data):
                written.append(data)

            def close(self):
                closed.append(True)

            async def drain(self):
                return None

        async def fake_open_connection(_host, _port):
            b712.reset_health(awaiting_rediscovery=False)
            health_mod.apply_probe(b712, "ok", fleet.args.unhealthy_after)
            return object(), FakeWriter()

        with mock.patch.object(asyncio, "open_connection", side_effect=fake_open_connection):
            with self.assertRaises(ConnectionError):
                asyncio.run(
                    proxy_server.proxy(
                        b712,
                        "GET",
                        "/health",
                        [],
                        b"",
                        b"",
                        object(),
                        FakeWriter(),
                        None,
                        types.SimpleNamespace(conversation=None),
                    )
                )
        self.assertEqual([], written)
        self.assertEqual([True], closed)
        self.assertTrue(b712.healthy)

        # Same run_id moving to a different address requires a fresh health probe
        # AND clears fleet.active so /_gateway/health cannot report ok with empty serving().
        fleet.active = "712"
        payload_712["url"] = "http://127.0.0.1:9912"
        with open(reg_712, "w") as handle:
            json.dump(payload_712, handle)
        fleet.discover()
        self.assertIsNone(fleet.active)
        self.assertFalse(fleet.backends["712"].healthy)

        # Malformed replacement sets min_rediscovery_seq so a subsequent valid
        # legacy run with an earlier end_time recovers instead of getting stuck,
        # and a null/stale heartbeat while awaiting_rediscovery keeps isolation.
        self.register(self.fleet_dir, "730", run_dir=shared_dir, end_time=clock[0] + 200.0)
        fleet.discover()
        health_mod.apply_probe(fleet.backends["730"], "ok", fleet.args.unhealthy_after)
        reg_730 = os.path.join(self.fleet_dir, "730.json")
        with open(reg_730) as handle:
            bad_730 = json.load(handle)
        with open(reg_730, "w") as handle:
            json.dump(dict(bad_730, run_id="run-730-bad", url="http://127.0.0.1:0"), handle)
        fleet.discover()
        self.assertTrue(fleet.backends["730"].awaiting_rediscovery)
        with open(reg_730, "w") as handle:
            json.dump(dict(bad_730, heartbeat=None), handle)
        fleet.discover()
        self.assertIn("730", fleet.backends)
        self.assertTrue(fleet.backends["730"].awaiting_rediscovery)
        self.register(self.fleet_dir, "730", run_dir=shared_dir, end_time=clock[0] + 150.0)
        fleet.discover()
        self.assertFalse(fleet.backends["730"].awaiting_rediscovery)
        self.assertEqual(clock[0] + 150.0, fleet.backends["730"].end_time)

        # revive_dead_backends must re-check disk identity after awaiting Slurm
        # (even if discover() has not run yet!), and supervise_pending must NOT
        # scancel a job replaced during restart.
        self.register(
            self.fleet_dir,
            "731",
            run_dir=shared_dir,
            end_time=0.0,
            run_id="run-731-A",
            state="stopped; allocation retained",
        )
        fleet.discover()
        b731 = fleet.backends["731"]

        async def disk_only_swap(*_args):
            self.register(
                self.fleet_dir,
                "731",
                run_dir=shared_dir,
                end_time=0.0,
                run_id="run-731-B",
                state="stopped; allocation retained",
            )
            return None

        disk_revive_calls = []
        with (
            mock.patch.object(sup_mod, "slurm_preemption_notice", side_effect=disk_only_swap),
            mock.patch.object(
                sup_mod, "run_serve_sh", side_effect=lambda *a, **kw: disk_revive_calls.append(a)
            ),
        ):
            asyncio.run(sup_mod.revive_dead_backends(fleet, clock[0]))
        self.assertEqual([], disk_revive_calls)
        self.assertTrue(b731.awaiting_rediscovery)

        fleet.discover()
        fleet.pending = ("731", clock[0])

        async def failed_restart_with_swap(*_args):
            self.register(
                self.fleet_dir, "731", run_dir=shared_dir, end_time=0.0, run_id="run-731-C"
            )
            fleet.discover()
            return 1, "old run exited"

        scancel_calls = []
        with (
            mock.patch.object(sup_mod, "run_serve_sh", side_effect=failed_restart_with_swap),
            mock.patch.object(
                sup_mod,
                "run_slurm_command",
                side_effect=lambda *a, **kw: scancel_calls.append(a) or (0, ""),
            ),
        ):
            asyncio.run(sup_mod.supervise_pending(fleet, clock[0]))
        self.assertEqual([], scancel_calls)
        fleet.pending = None

        # Transiently unreadable registration file during standby quitting sync
        # must keep quitting/draining intact instead of re-exposing healthy A.
        self.register(self.fleet_dir, "732", run_dir=shared_dir, end_time=0.0, run_id="run-732-A")
        fleet.discover()
        health_mod.apply_probe(fleet.backends["732"], "ok", fleet.args.unhealthy_after)
        fleet.quitting.add("732")
        fleet.quitting_at["732"] = clock[0] - 5.0
        fleet.quitting_meta["732"] = (shared_dir, 0.0, "run-732-A")
        fleet.draining["732"] = clock[0] - 5.0
        fleet._synced_quitting["732"] = None
        with open(os.path.join(self.fleet_dir, "732.json"), "w") as handle:
            handle.write("{corrupt")
        sup_mod._apply_relay_jobs(fleet, {}, now=clock[0], sync_quitting_only=True)
        self.assertIn("732", fleet.quitting)
        self.assertIn("732", fleet.draining)
        self.register(self.fleet_dir, "732", run_dir=shared_dir, end_time=0.0, run_id="run-732-A")

        self.assertEqual(9912, fleet.backends["712"].port)
        self.assertFalse(fleet.backends["712"].healthy)
        self.assertNotIn("712", fleet.serving())

        # Same-address requeue with a new run_id clears quitting/draining via discover()
        # AND resets health so the replacement is not routable until probed fresh.
        self.register(self.fleet_dir, "710", run_dir=shared_dir, end_time=0.0, run_id="run-710-new")
        fleet.discover()
        b710 = fleet.backends["710"]
        self.assertNotIn("710", fleet.quitting)
        self.assertNotIn("710", fleet.draining)
        self.assertFalse(b710.healthy)
        self.assertEqual(0.0, b710.healthy_since)
        self.assertEqual(0, b710.timeouts)
        self.assertEqual([], b710.refusals)
        self.assertNotIn("710", fleet.serving())
        self.assertNotIn("710", fleet.accepting())

        # Passing a fresh health probe makes the replacement routable again.
        health_mod.apply_probe(b710, "ok", fleet.args.unhealthy_after)
        self.assertTrue(b710.healthy)
        self.assertIn("710", fleet.serving())
        self.assertIn("710", fleet.accepting())

        # supervise() -> stale discover(old_records) -> probe -> fresh discover():
        # a discovery snapshot captured BEFORE disk updated MUST NOT clear
        # awaiting_rediscovery or re-enable probing the old port.
        old_port = b710.port
        fleet.quitting.add("710")
        fleet.quitting_at["710"] = clock[0]
        fleet.quitting_meta["710"] = (shared_dir, 0.0, "run-710-new")
        fleet.draining["710"] = clock[0] - 5.0
        stale_records = fleet.read_registrations()
        reg_710 = self.register(
            self.fleet_dir, "710", run_dir=shared_dir, end_time=0.0, run_id="run-710-third"
        )
        with open(reg_710) as handle:
            payload_710 = json.load(handle)
        payload_710["url"] = "http://127.0.0.1:9970"
        with open(reg_710, "w") as handle:
            json.dump(payload_710, handle)
        with mock.patch.object(sup_mod.time, "time", side_effect=lambda: clock[0]):
            asyncio.run(gateway.supervise(fleet))
        self.assertNotIn("710", fleet.quitting)
        self.assertNotIn("710", fleet.draining)
        self.assertFalse(b710.healthy)
        self.assertTrue(b710.awaiting_rediscovery)
        self.assertNotIn("710", fleet.serving())

        # Deliver the late snapshot from before the replacement (including a
        # variant with a different port on the same old run): must stay blocked.
        fleet.discover(stale_records)
        self.assertTrue(b710.awaiting_rediscovery)
        self.assertFalse(b710.healthy)
        stale_moved = [
            (
                path,
                dict(rec, url="http://127.0.0.1:9701") if str(rec.get("job_id")) == "710" else rec,
                pool,
            )
            for path, rec, pool in stale_records
        ]
        fleet.discover(stale_moved)
        self.assertTrue(b710.awaiting_rediscovery)
        self.assertEqual(old_port, b710.port)
        self.assertFalse(b710.healthy)

        probed_ports = []

        async def port_probe(backend, _timeout):
            probed_ports.append((backend.job_id, backend.port))
            return "ok" if backend.port == old_port else "dead"

        with mock.patch.object(health_mod, "probe", side_effect=port_probe):
            asyncio.run(health_mod.initial_health_pass(fleet))
        self.assertNotIn(("710", old_port), probed_ports)
        self.assertFalse(b710.healthy)
        self.assertNotIn("710", fleet.serving())

        # Once discover() refreshes the new run_id & port, probing targets the new port,
        # and an out-of-order late snapshot of the retired run MUST NOT revert to it.
        fleet.discover()
        self.assertEqual("run-710-third", b710.run_id)
        self.assertEqual(9970, b710.port)
        self.assertFalse(b710.awaiting_rediscovery)
        self.assertFalse(b710.healthy)
        fleet.discover(stale_records)
        self.assertEqual("run-710-third", b710.run_id)
        self.assertEqual(9970, b710.port)

        # Concurrent health_loop probe started for an earlier run_id must NOT mark a
        # replacement run healthy when it resolves after discover() observes the swap.
        health_mod.apply_probe(b710, "ok", fleet.args.unhealthy_after)
        self.assertTrue(b710.healthy)

        async def run_health_loop_stale_probe_race():
            swap_done = False

            async def racing_probe(backend, _timeout):
                nonlocal swap_done
                if backend.job_id == "710" and not swap_done:
                    swap_done = True
                    self.register(
                        self.fleet_dir,
                        "710",
                        run_dir=shared_dir,
                        end_time=0.0,
                        run_id="run-710-fourth",
                    )
                    fleet.discover()
                return "ok"

            class _StopLoop(BaseException):
                pass

            async def stop_after_one_pass(_interval):
                raise _StopLoop()

            with (
                mock.patch.object(health_mod, "probe", side_effect=racing_probe),
                mock.patch.object(health_mod.asyncio, "sleep", side_effect=stop_after_one_pass),
            ):
                try:
                    await health_mod.health_loop(fleet)
                except _StopLoop:
                    pass

        asyncio.run(run_health_loop_stale_probe_race())
        self.assertEqual("run-710-fourth", fleet.backends["710"].run_id)
        self.assertFalse(fleet.backends["710"].healthy)
        self.assertNotIn("710", fleet.serving())
        self.assertNotIn("710", fleet.accepting())

        # Subsequent probe started after the replacement succeeds and enables routing.
        async def run_fresh_probe():
            async def ok_probe(_backend, _timeout):
                return "ok"

            with mock.patch.object(health_mod, "probe", side_effect=ok_probe):
                await health_mod.initial_health_pass(fleet)

        asyncio.run(run_fresh_probe())
        self.assertTrue(fleet.backends["710"].healthy)
        self.assertIn("710", fleet.serving())
        self.assertIn("710", fleet.accepting())

        # Standby sync clearing quitting after primary replaced the run must reset health
        # and block routing/probing until standby discovers the replacement.
        sup_mod._apply_relay_jobs(
            fleet,
            {
                "pools": {},
                "quitting": {
                    "default": {
                        "710": [clock[0] - 5.0, clock[0] - 2.0, shared_dir, 0.0, "run-710-fourth"]
                    }
                },
            },
            now=clock[0],
            sync_quitting_only=True,
        )
        self.assertIn("710", fleet.quitting)
        self.register(
            self.fleet_dir, "710", run_dir=shared_dir, end_time=0.0, run_id="run-710-fifth"
        )
        sup_mod._apply_relay_jobs(
            fleet, {"pools": {}, "quitting": {}}, now=clock[0], sync_quitting_only=True
        )
        self.assertNotIn("710", fleet.quitting)
        self.assertFalse(fleet.backends["710"].healthy)
        self.assertTrue(fleet.backends["710"].awaiting_rediscovery)
        self.assertNotIn("710", fleet.serving())
        fleet.discover()
        self.assertFalse(fleet.backends["710"].awaiting_rediscovery)
        health_mod.apply_probe(fleet.backends["710"], "ok", fleet.args.unhealthy_after)

        # Standby sync clearing quitting while the backend was temporarily absent from
        # cache must NOT restore the old local drain deadline onto a replacement run.
        fleet.draining["710"] = clock[0] - 30.0
        sup_mod._apply_relay_jobs(
            fleet,
            {
                "pools": {},
                "quitting": {
                    "default": {
                        "710": [clock[0] - 5.0, clock[0] - 2.0, shared_dir, 0.0, "run-710-fifth"]
                    }
                },
            },
            now=clock[0],
            sync_quitting_only=True,
        )
        fleet.backends.pop("710", None)
        self.register(
            self.fleet_dir, "710", run_dir=shared_dir, end_time=0.0, run_id="run-710-absent-swap"
        )
        sup_mod._apply_relay_jobs(
            fleet, {"pools": {}, "quitting": {}}, now=clock[0], sync_quitting_only=True
        )
        self.assertNotIn("710", fleet.quitting)
        self.assertNotIn("710", fleet.draining)
        fleet.discover()
        self.assertEqual("run-710-absent-swap", fleet.backends["710"].run_id)
        self.assertNotIn("710", fleet.draining)
        health_mod.apply_probe(fleet.backends["710"], "ok", fleet.args.unhealthy_after)

        # Malformed same-run rewrite preserves healthy=True; malformed replacement record
        # (invalid end_time, OverflowError integer, empty/missing/slash-only/unusable url)
        # invalidates health and active state without inheriting the old port/run_id.
        with open(reg_710) as handle:
            good_710 = json.load(handle)
        bad_same = dict(good_710, end_time="not-a-number")
        with open(reg_710, "w") as handle:
            json.dump(bad_same, handle)
        fleet.discover()
        self.assertTrue(fleet.backends["710"].healthy)

        bad_overflow_same = dict(good_710, end_time=10**310)
        with open(reg_710, "w") as handle:
            json.dump(bad_overflow_same, handle)
        fleet.discover()
        self.assertTrue(fleet.backends["710"].healthy)

        fleet.active = "710"
        bad_overflow_replace = dict(good_710, run_id="run-710-overflow", end_time=10**310)
        with open(reg_710, "w") as handle:
            json.dump(bad_overflow_replace, handle)
        fleet.discover()
        self.assertFalse(fleet.backends["710"].healthy)
        self.assertTrue(fleet.backends["710"].awaiting_rediscovery)
        self.assertIsNone(fleet.active)
        self.assertNotIn("710", fleet.serving())
        # Supervisor and standby sync also survive OverflowError end_time cleanly.
        fleet.draining["710"] = clock[0] - 5.0
        sup_mod._apply_relay_jobs(
            fleet,
            {
                "pools": {},
                "quitting": {
                    "default": {
                        "710": [
                            clock[0] - 5.0,
                            clock[0] - 2.0,
                            shared_dir,
                            0.0,
                            "run-710-absent-swap",
                        ]
                    }
                },
            },
            now=clock[0],
            sync_quitting_only=True,
        )
        sup_mod._apply_relay_jobs(
            fleet, {"pools": {}, "quitting": {}}, now=clock[0], sync_quitting_only=True
        )
        self.assertNotIn("710", fleet.quitting)
        self.assertNotIn("710", fleet.draining)
        with mock.patch.object(sup_mod.time, "time", side_effect=lambda: clock[0]):
            asyncio.run(gateway.supervise(fleet))

        # Restore healthy state before testing empty/bad/out-of-range port URL replacement.
        with open(reg_710, "w") as handle:
            json.dump(dict(good_710, run_id="run-710-sixth"), handle)
        fleet.discover()
        health_mod.apply_probe(fleet.backends["710"], "ok", fleet.args.unhealthy_after)
        self.assertTrue(fleet.backends["710"].healthy)

        for bad_url in (
            "",
            None,
            "/",
            "not-a-valid-url",
            "http://127.0.0.1:0",
            "http://127.0.0.1:65536",
            "http://127.0.0.1:%d" % (fleet.backends["710"].port + 65536),
            "http://127.0.0.1:" + ("9" * 4500),
        ):
            bad_url_replace = dict(good_710, run_id="run-710-seventh", url=bad_url)
            with open(reg_710, "w") as handle:
                json.dump(bad_url_replace, handle)
            fleet.discover()
            self.assertEqual("run-710-sixth", fleet.backends["710"].run_id)
            self.assertFalse(fleet.backends["710"].healthy)
            self.assertTrue(fleet.backends["710"].awaiting_rediscovery)
            self.assertNotIn("710", fleet.serving())

        # Active replacement with end_time=0 on a true same-instance (--relay-per-instance)
        # extra pool clears active before election and is NOT marked superseded or quit
        # by elect() OR supervise().
        same_inst_dir = os.path.join(self.fleet_dir, "2026-12-16_720_i00")
        os.makedirs(same_inst_dir, exist_ok=True)
        other_inst_dir = os.path.join(self.fleet_dir, "2026-12-16_721_i00")
        os.makedirs(other_inst_dir, exist_ok=True)
        self.assertEqual("i00", gateway.instance_label(same_inst_dir))
        self.assertEqual("i00", gateway.instance_label(other_inst_dir))
        pool_dir = os.path.join(os.path.dirname(self.fleet_dir), "extra_pool")
        os.makedirs(pool_dir, exist_ok=True)
        cfg_path = os.path.join(os.path.dirname(self.fleet_dir), "fleet.yaml")
        with open(cfg_path, "w") as handle:
            handle.write("{}\n")
        ep_fleet = self.fleet(
            "--fleet-config",
            cfg_path,
            "--pool",
            f"extra={pool_dir},{cfg_path}",
            "--relay-per-instance",
            "--reclaim-after",
            "0",
        )
        ep_fleet.args.no_relay = False
        self.register(
            pool_dir, "720", run_dir=same_inst_dir, end_time=clock[0] + 7200.0, run_id="run-720-old"
        )
        self.register(
            pool_dir, "721", run_dir=other_inst_dir, end_time=clock[0] + 3600.0, run_id="run-721"
        )
        ep_fleet.discover()
        ep_fleet.backends["720"].healthy = True
        ep_fleet.backends["721"].healthy = True
        ep_fleet.elect()
        self.assertEqual("720", ep_fleet.pools["extra"].active)

        self.register(pool_dir, "720", run_dir=same_inst_dir, end_time=0.0, run_id="run-720-new")
        ep_fleet.discover()
        self.assertIsNone(ep_fleet.pools["extra"].active)
        self.assertFalse(ep_fleet.backends["720"].healthy)
        ep_fleet.elect()
        self.assertEqual("721", ep_fleet.pools["extra"].active)
        self.assertNotIn("720", ep_fleet.pools["extra"].superseded)

        ep_quits = []

        async def record_ep_quit(_view, *argv):
            ep_quits.append(argv)
            return 0, "ok"

        saved_run_serve = gateway.run_serve_sh
        gateway.run_serve_sh = record_ep_quit
        try:
            with mock.patch.object(sup_mod.time, "time", side_effect=lambda: clock[0]):
                asyncio.run(gateway.supervise(ep_fleet))
                self.assertNotIn("720", ep_fleet.pools["extra"].superseded)
                self.assertEqual([], ep_quits)

                # Reverse probe order: 720 (end_time=0) becomes healthy first and wins
                # active, then 721 (same i00 label, end_time > 0) recovers and wins
                # elect(). 720 must STILL not be marked superseded or quit.
                ep_fleet.backends["721"].healthy = False
                ep_fleet.backends["720"].healthy = True
                ep_fleet.elect()
                self.assertEqual("720", ep_fleet.pools["extra"].active)
                ep_fleet.backends["721"].healthy = True
                ep_fleet.backends["721"].healthy_since = clock[0] - 600.0
                ep_fleet.elect()
                self.assertEqual("721", ep_fleet.pools["extra"].active)
                self.assertNotIn("720", ep_fleet.pools["extra"].superseded)
                asyncio.run(gateway.supervise(ep_fleet))
        finally:
            gateway.run_serve_sh = saved_run_serve
        self.assertNotIn("720", ep_fleet.pools["extra"].superseded)
        self.assertEqual([], ep_quits)

    def test_supervise_pending_defers_scancel_on_unreadable_and_disk_registered_runs(self):
        import gateway.supervisor as sup_mod

        clock = [5000.0]
        fleet = self.fleet()
        run_dir = "/var/runs/pending_740"

        # 1. Failed restart when registration JSON becomes unreadable must defer
        # scancel rather than cancelling a potentially replaced job.
        self.register(
            self.fleet_dir,
            "740",
            run_dir=run_dir,
            end_time=clock[0] + 3600.0,
            run_id="run-740-A",
            state="stopped; allocation retained",
        )
        fleet.discover()
        fleet.pending = ("740", clock[0])

        restart_calls_740 = []

        async def fail_restart_and_corrupt(*args):
            restart_calls_740.append(args)
            with open(os.path.join(self.fleet_dir, "740.json"), "w") as handle:
                handle.write("{corrupt")
            return 1, "restart failed"

        scancel_calls = []
        with (
            mock.patch.object(sup_mod, "run_serve_sh", side_effect=fail_restart_and_corrupt),
            mock.patch.object(
                sup_mod,
                "run_slurm_command",
                side_effect=lambda *a, **kw: scancel_calls.append(a) or (0, ""),
            ),
        ):
            asyncio.run(sup_mod.supervise_pending(fleet, clock[0]))
        self.assertEqual(1, len(restart_calls_740))
        self.assertEqual([], scancel_calls)
        self.assertEqual(("740", clock[0]), fleet.pending)

        # 2. Unregistered pending job that writes its registration file on disk
        # while slurm_job_status awaits must NOT be scancelled before discovery sees it.
        fleet.pending = ("741", clock[0] - 600.0)
        fleet.seen_running.add("741")

        async def squeue_running_while_reg_appears(_jid):
            self.register(
                self.fleet_dir, "741", run_dir="/var/runs/pending_741", run_id="run-741-A"
            )
            return "RUNNING", ""

        with (
            mock.patch.object(
                sup_mod, "slurm_job_status", side_effect=squeue_running_while_reg_appears
            ),
            mock.patch.object(
                sup_mod,
                "run_slurm_command",
                side_effect=lambda *a, **kw: scancel_calls.append(a) or (0, ""),
            ),
        ):
            asyncio.run(sup_mod.supervise_pending(fleet, clock[0]))
        self.assertEqual([], scancel_calls)
        self.assertEqual(("741", clock[0] - 600.0), fleet.pending)

    def test_replacement_clears_inherited_failed_state_and_revive_budget(self):
        import gateway.supervisor as sup_mod

        clock = [5000.0]
        fleet = self.fleet()
        run_dir = "/var/runs/revive_742"
        self.register(
            self.fleet_dir, "742", run_dir=run_dir, end_time=clock[0] + 3600.0, run_id="run-742-A"
        )
        fleet.discover()
        fleet.backends["742"].state = "stopped; allocation retained"
        fleet.revived["742"] = (fleet.args.revive_limit, clock[0])

        # Same-run heartbeat refresh preserves the existing revive budget.
        self.register(
            self.fleet_dir, "742", run_dir=run_dir, end_time=clock[0] + 3600.0, run_id="run-742-A"
        )
        fleet.discover()
        self.assertEqual((fleet.args.revive_limit, clock[0]), fleet.revived.get("742"))

        # Replacement omitting "state" clears stale failed state AND clears revive budget.
        reg_path = os.path.join(self.fleet_dir, "742.json")
        with open(reg_path, "w") as handle:
            json.dump(
                {
                    "job_id": "742",
                    "url": "http://127.0.0.1:8742",
                    "run_dir": run_dir,
                    "run_id": "run-742-B",
                    "end_time": clock[0] + 3600.0,
                    "heartbeat": time.time(),
                },
                handle,
            )
        fleet.discover()
        self.assertEqual("", fleet.backends["742"].state)
        self.assertFalse(sup_mod.attempt_failed(fleet.backends["742"]))
        self.assertNotIn("742", fleet.revived)

        revive_calls = []
        with (
            mock.patch.object(sup_mod, "slurm_preemption_notice", return_value=None),
            mock.patch.object(
                sup_mod, "run_serve_sh", side_effect=lambda *a, **kw: revive_calls.append(a)
            ),
        ):
            asyncio.run(sup_mod.revive_dead_backends(fleet, clock[0]))
        self.assertEqual([], revive_calls)

    def test_legacy_earlier_end_time_preemption_preserves_health(self):
        import gateway.health as health_mod

        clock = [5000.0]
        fleet = self.fleet()
        run_dir = "/var/runs/legacy_743"
        self.register(self.fleet_dir, "743", run_dir=run_dir, end_time=clock[0] + 4000.0)
        fleet.discover()
        health_mod.apply_probe(fleet.backends["743"], "ok", fleet.args.unhealthy_after)
        fleet.elect()
        epoch_initial = fleet.backends["743"].health_epoch
        self.assertTrue(fleet.backends["743"].healthy)
        self.assertEqual("743", fleet.active)

        # Shortening end_time on a legacy registration (no run_id, same run_dir)
        # corresponds to a Slurm preemption grace notice: the running backend
        # must keep serving without resetting health or clearing active.
        self.register(self.fleet_dir, "743", run_dir=run_dir, end_time=clock[0] + 2000.0)
        fleet.discover()
        self.assertTrue(fleet.backends["743"].healthy)
        self.assertEqual(epoch_initial, fleet.backends["743"].health_epoch)
        self.assertEqual("743", fleet.active)
        self.assertEqual(clock[0] + 2000.0, fleet.backends["743"].end_time)

        # Moving end_time forward on a legacy registration indicates a same-dir
        # requeue replacement: it resets health, clears active, and rejects
        # stale snapshots of the retired end_time.
        self.register(self.fleet_dir, "743", run_dir=run_dir, end_time=clock[0] + 7200.0)
        fleet.discover()
        self.assertFalse(fleet.backends["743"].healthy)
        self.assertGreater(fleet.backends["743"].health_epoch, epoch_initial)
        self.assertIsNone(fleet.active)
        self.assertNotIn("743", fleet.serving())
        self.assertEqual(clock[0] + 7200.0, fleet.backends["743"].end_time)

        health_mod.apply_probe(fleet.backends["743"], "ok", fleet.args.unhealthy_after)
        epoch_b = fleet.backends["743"].health_epoch
        stale_2000 = {
            "job_id": "743",
            "url": fleet.backends["743"].url,
            "run_dir": run_dir,
            "end_time": clock[0] + 2000.0,
            "heartbeat": time.time(),
            "state": "serving",
        }
        fleet.discover(records=[(os.path.join(self.fleet_dir, "743.json"), stale_2000, "default")])
        self.assertEqual(clock[0] + 7200.0, fleet.backends["743"].end_time)
        self.assertEqual(epoch_b, fleet.backends["743"].health_epoch)
        self.assertTrue(fleet.backends["743"].healthy)

    def test_round9_cancel_race_quitting_sync_and_revive_budget_resets(self):
        import gateway.health as health_mod
        import gateway.supervisor as sup_mod

        clock = [6000.0]

        # 1. _registration_exists uses os.stat so OSError != FileNotFoundError
        # fails closed (returns True), while FileNotFoundError returns False.
        fleet_stat = self.fleet()
        with mock.patch.object(sup_mod.os, "stat", side_effect=PermissionError("EACCES")):
            self.assertTrue(sup_mod._registration_exists(fleet_stat, "750"))
        with mock.patch.object(sup_mod.os, "stat", side_effect=FileNotFoundError("ENOENT")):
            self.assertFalse(sup_mod._registration_exists(fleet_stat, "750"))

        # 2. supervise_pending skips scancel after failed restart if backend
        # recovered (state no longer failed) OR registration file on disk lacks
        # verifiable identity (e.g., empty JSON object `{}`).
        for case_id, mode in (("751", "recovered"), ("752", "empty_json")):
            fleet = self.fleet()
            run_dir = "/var/runs/pending_%s" % case_id
            self.register(
                self.fleet_dir,
                case_id,
                run_dir=run_dir,
                end_time=clock[0] + 3600.0,
                run_id="run-%s-A" % case_id,
                state="attempt 1 exited with status 1",
            )
            fleet.discover()
            fleet.pending = (case_id, clock[0] - 10.0)
            restart_calls = []
            scancel_calls = []

            async def fake_restart(
                _fleet, *argv, _mode=mode, _cid=case_id, _fl=fleet, _rc=restart_calls
            ):
                _rc.append(argv)
                if _mode == "recovered":
                    _fl.backends[_cid].state = "serving"
                else:
                    reg_path = os.path.join(self.fleet_dir, "%s.json" % _cid)
                    with open(reg_path, "w") as handle:
                        handle.write("{}")
                return 1, "restart failed"

            async def spy_scancel(*cmd):
                scancel_calls.append(cmd)
                return 0, ""

            with (
                mock.patch.object(sup_mod, "run_serve_sh", side_effect=fake_restart),
                mock.patch.object(sup_mod, "run_slurm_command", side_effect=spy_scancel),
            ):
                asyncio.run(sup_mod.supervise_pending(fleet, clock[0]))
            self.assertEqual(1, len(restart_calls), "restart not invoked in mode=%s" % mode)
            self.assertEqual([], scancel_calls, "unexpected scancel in mode=%s" % mode)
            reg_cleanup = os.path.join(self.fleet_dir, "%s.json" % case_id)
            if os.path.exists(reg_cleanup):
                os.unlink(reg_cleanup)

        # 3. Successful quit (rc=0) whose registration file disappears before
        # the post-quit identity check keeps quitting isolation instead of rolling back.
        fleet_q = self.fleet()
        fleet_q.args.no_relay = False
        run_dir_q = "/var/runs/quit_753"
        self.register(
            self.fleet_dir, "753", run_dir=run_dir_q, end_time=clock[0] + 3600.0, run_id="run-753"
        )
        self.register(
            self.fleet_dir, "754", run_dir="/var/runs/keep_754", end_time=clock[0] + 7200.0
        )
        fleet_q.discover()
        health_mod.apply_probe(fleet_q.backends["753"], "ok", fleet_q.args.unhealthy_after)
        health_mod.apply_probe(fleet_q.backends["754"], "ok", fleet_q.args.unhealthy_after)
        fleet_q.active = "754"
        fleet_q.draining["753"] = clock[0] - 5.0

        async def quit_and_unlink(_fleet, *argv):
            reg = os.path.join(self.fleet_dir, "753.json")
            if os.path.exists(reg):
                os.unlink(reg)
            return 0, "ok"

        with (
            mock.patch.object(sup_mod, "run_serve_sh", side_effect=quit_and_unlink),
            mock.patch.object(sup_mod.time, "time", return_value=clock[0]),
        ):
            asyncio.run(gateway.supervise(fleet_q))
        self.assertIn("753", fleet_q.quitting)
        self.assertNotIn("753", fleet_q.serving())

        # 4. Standby quitting sync preserves isolation when backend was dropped
        # from fleet.backends by discovery and disk registration is unreadable
        # (or missing while relay_jobs.json has no quitting map).
        fleet_s = self.fleet()
        fleet_s.quitting.add("755")
        fleet_s.quitting_at["755"] = clock[0] - 5.0
        fleet_s.quitting_meta["755"] = ("/var/runs/gone_755", clock[0] + 3600.0, "run-755-A")
        fleet_s.draining["755"] = clock[0] - 5.0
        fleet_s._synced_quitting["755"] = (
            clock[0] - 5.0,
            fleet_s.quitting_meta["755"],
        )
        reg_755 = os.path.join(self.fleet_dir, "755.json")
        with open(reg_755, "w") as handle:
            handle.write("{corrupt")
        sup_mod._apply_relay_jobs(fleet_s, {"quitting": {"default": {}}}, now=clock[0])
        self.assertIn("755", fleet_s.quitting)
        os.unlink(reg_755)
        sup_mod._apply_relay_jobs(fleet_s, {}, now=clock[0])
        self.assertIn("755", fleet_s.quitting)

        # 5. Disappeared backend reappearing with a NEW run_id clears stale revive
        # budget, whereas reappearing with the SAME run_id preserves revive budget.
        fleet_r = self.fleet()
        run_dir_r = "/var/runs/revive_756"
        self.register(
            self.fleet_dir, "756", run_dir=run_dir_r, end_time=clock[0] + 3600.0, run_id="run-756-A"
        )
        fleet_r.discover()
        fleet_r.revived["756"] = (fleet_r.args.revive_limit, clock[0] - 10.0)
        os.unlink(os.path.join(self.fleet_dir, "756.json"))
        fleet_r.discover()
        self.assertNotIn("756", fleet_r.backends)
        self.assertIn("756", fleet_r.revived)
        # Same run_id returns -> keeps revive budget
        self.register(
            self.fleet_dir, "756", run_dir=run_dir_r, end_time=clock[0] + 3600.0, run_id="run-756-A"
        )
        fleet_r.discover()
        self.assertIn("756", fleet_r.revived)
        # Disappears again, returns with NEW run_id -> clears revive budget
        os.unlink(os.path.join(self.fleet_dir, "756.json"))
        fleet_r.discover()
        self.register(
            self.fleet_dir, "756", run_dir=run_dir_r, end_time=clock[0] + 3600.0, run_id="run-756-B"
        )
        fleet_r.discover()
        self.assertNotIn("756", fleet_r.revived)
        self.assertNotIn("756", fleet_r.revived_meta)

        # 6. Legacy backend whose end_time shortened via USR1 before vanishing
        # clears its revive budget if a requeued run returns with an end_time
        # later than the USR1-shortened value (even if earlier than initial).
        fleet_leg = self.fleet()
        leg_dir = "/var/runs/revive_leg_757"
        self.register(self.fleet_dir, "757", run_dir=leg_dir, end_time=clock[0] + 3600.0)
        fleet_leg.discover()
        fleet_leg.revived["757"] = (fleet_leg.args.revive_limit, clock[0] - 10.0)
        fleet_leg.revived_meta["757"] = (leg_dir, clock[0] + 3600.0, "")
        self.register(self.fleet_dir, "757", run_dir=leg_dir, end_time=clock[0] + 600.0)
        fleet_leg.discover()
        os.unlink(os.path.join(self.fleet_dir, "757.json"))
        fleet_leg.discover()
        self.register(self.fleet_dir, "757", run_dir=leg_dir, end_time=clock[0] + 3200.0)
        fleet_leg.discover()
        self.assertNotIn("757", fleet_leg.revived)
        self.assertNotIn("757", fleet_leg.revived_meta)

        # 7. supervise_pending skips scancel if disk state recovered before
        # discovery refreshed memory, OR if legacy end_time moved forward
        # relative to the first disk read (even if still below cached end_time).
        fleet_d = self.fleet()
        d_dir = "/var/runs/pending_758"
        self.register(
            self.fleet_dir,
            "758",
            run_dir=d_dir,
            end_time=clock[0] + 3600.0,
            run_id="run-758",
            state="attempt 1 exited with status 1",
        )
        fleet_d.discover()
        fleet_d.pending = ("758", clock[0] - 10.0)
        restart_758 = []
        scancel_758 = []

        async def fail_restart_disk_recovered(_fl, *argv):
            restart_758.append(argv)
            reg = os.path.join(self.fleet_dir, "758.json")
            with open(reg) as handle:
                rec = json.load(handle)
            rec["state"] = "running attempt 2"
            with open(reg, "w") as handle:
                json.dump(rec, handle)
            return 1, "restart failed"

        with (
            mock.patch.object(sup_mod, "run_serve_sh", side_effect=fail_restart_disk_recovered),
            mock.patch.object(
                sup_mod,
                "run_slurm_command",
                side_effect=lambda *cmd: scancel_758.append(cmd) or (0, ""),
            ),
        ):
            asyncio.run(sup_mod.supervise_pending(fleet_d, clock[0]))
        self.assertEqual(1, len(restart_758))
        self.assertEqual([], scancel_758)

        fleet_l = self.fleet()
        l_dir = "/var/runs/pending_759"
        self.register(self.fleet_dir, "759", run_dir=l_dir, end_time=clock[0] + 3600.0)
        fleet_l.discover()
        fleet_l.backends["759"].state = "attempt 1 exited with status 1"
        fleet_l.pending = ("759", clock[0] - 10.0)
        # First disk read sees USR1-shortened end_time (+600s); during restart,
        # disk updates to +3200s (> +600s, still < cached +3600s).
        reg_759 = os.path.join(self.fleet_dir, "759.json")
        with open(reg_759) as handle:
            rec_759 = json.load(handle)
        rec_759["state"] = "attempt 1 exited with status 1"
        rec_759["end_time"] = clock[0] + 600.0
        with open(reg_759, "w") as handle:
            json.dump(rec_759, handle)
        restart_759 = []
        scancel_759 = []

        async def fail_restart_legacy_requeue(_fl, *argv):
            restart_759.append(argv)
            rec_759["end_time"] = clock[0] + 3200.0
            with open(reg_759, "w") as handle:
                json.dump(rec_759, handle)
            return 1, "restart failed"

        with (
            mock.patch.object(sup_mod, "run_serve_sh", side_effect=fail_restart_legacy_requeue),
            mock.patch.object(
                sup_mod,
                "run_slurm_command",
                side_effect=lambda *cmd: scancel_759.append(cmd) or (0, ""),
            ),
        ):
            asyncio.run(sup_mod.supervise_pending(fleet_l, clock[0]))
        self.assertEqual(1, len(restart_759))
        self.assertEqual([], scancel_759)

        # 8. Early reclaim aborts and rolls back newly-established quitting
        # state if the active successor is replaced/unhealthy during the
        # post-save identity check before quit is dispatched.
        early_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, early_dir, True)
        fleet_e = self.fleet()
        fleet_e.args.fleet_dir = early_dir
        fleet_e.args.no_relay = False
        self.register(early_dir, "760", end_time=clock[0] + 3600.0, run_id="run-760-A")
        self.register(early_dir, "761", end_time=clock[0] + 7200.0, run_id="run-761-A")
        fleet_e.discover()
        for b in fleet_e.backends.values():
            b.healthy = True
            b.healthy_since = clock[0] - 3600.0
        fleet_e.active = "761"
        fleet_e.draining["760"] = clock[0] + 1800.0
        orig_read = sup_mod._read_trusted_run_identity_async
        quit_760 = []

        async def swap_successor_after_save(*args):
            if fleet_e.active == "761" and "760" in fleet_e.quitting:
                self.register(early_dir, "761", end_time=clock[0] + 7300.0, run_id="run-761-B")
                fleet_e.discover()
                fleet_e.elect()
            return await orig_read(*args)

        async def spy_quit_760(_fl, *argv):
            quit_760.append(argv)
            return 0, "ok"

        with (
            mock.patch.object(
                sup_mod, "_read_trusted_run_identity_async", side_effect=swap_successor_after_save
            ),
            mock.patch.object(sup_mod, "run_serve_sh", side_effect=spy_quit_760),
            mock.patch.object(sup_mod.time, "time", return_value=clock[0]),
        ):
            asyncio.run(sup_mod._supervise_pool(fleet_e))
        self.assertEqual([], quit_760)
        self.assertNotIn("760", fleet_e.quitting)

    def test_standby_quitting_sync_keeps_isolation_when_reg_missing_and_offloads_disk_io(self):
        import gateway.health as health_mod
        import gateway.supervisor as sup_mod

        clock = [5000.0]
        fleet = self.fleet()
        run_dir = "/var/runs/missing_744"
        self.register(
            self.fleet_dir, "744", run_dir=run_dir, end_time=clock[0] + 3600.0, run_id="run-744-A"
        )
        fleet.discover()
        health_mod.apply_probe(fleet.backends["744"], "ok", fleet.args.unhealthy_after)
        fleet.quitting.add("744")
        fleet.quitting_at["744"] = clock[0] - 5.0
        fleet.quitting_meta["744"] = (run_dir, clock[0] + 3600.0, "run-744-A")
        fleet.draining["744"] = clock[0] - 5.0
        fleet._synced_quitting["744"] = None

        # Registration file transiently disappears from disk while backend is still tracked:
        # standby quitting sync must keep quitting/draining intact instead of re-exposing A.
        os.unlink(os.path.join(self.fleet_dir, "744.json"))
        targets = sup_mod._pending_quitting_identity_targets(fleet, {})
        self.assertEqual(1, len(targets))
        identities = sup_mod._probe_identities_batch(fleet, targets)
        self.assertEqual("missing", identities[("default", "744")][2])
        sup_mod._apply_relay_jobs(
            fleet, {}, now=clock[0], sync_quitting_only=True, identities=identities
        )
        self.assertIn("744", fleet.quitting)
        self.assertIn("744", fleet.draining)
        self.assertNotIn("744", fleet.serving())

        # Once the registration file reappears on disk with the same run, pre-probed
        # off-loop identities allow rollback to clear quitting cleanly unless epoch changed.
        self.register(
            self.fleet_dir, "744", run_dir=run_dir, end_time=clock[0] + 3600.0, run_id="run-744-A"
        )
        targets = sup_mod._pending_quitting_identity_targets(fleet, {})
        identities = sup_mod._probe_identities_batch(fleet, targets)
        self.assertEqual("disk", identities[("default", "744")][2])
        # Simulate concurrent epoch bump before applying on event loop -> defers cleanly.
        fleet.backends["744"].health_epoch += 1
        sup_mod._apply_relay_jobs(
            fleet, {}, now=clock[0], sync_quitting_only=True, identities=identities
        )
        self.assertIn("744", fleet.quitting)
        # Fresh probe matching current epoch applies cleanly.
        targets = sup_mod._pending_quitting_identity_targets(fleet, {})
        identities = sup_mod._probe_identities_batch(fleet, targets)
        sup_mod._apply_relay_jobs(
            fleet, {}, now=clock[0], sync_quitting_only=True, identities=identities
        )
        self.assertNotIn("744", fleet.quitting)
        self.assertNotIn("744", fleet.draining)

    def test_stamped_scan_rejects_retired_run_id_and_preserves_replacement_health(self):
        import gateway.fleet as fleet_mod
        import gateway.health as health_mod

        clock = [5000.0]
        fleet = self.fleet()
        run_dir = "/var/runs/stamped_770"

        # Register predecessor run-A at :9770 and discover it.
        self.register(
            self.fleet_dir,
            "770",
            run_dir=run_dir,
            end_time=clock[0] + 3600.0,
            run_id="run-770-A",
            url="http://127.0.0.1:9770",
        )
        fleet.discover()
        self.assertEqual("http://127.0.0.1:9770", fleet.backends["770"].url)

        # Simulate concurrent scans where scan_higher is assigned a higher
        # sequence number before reading, reads predecessor run-A first, and
        # arrives AFTER scan_lower read and applied replacement run-B at :9771.
        seq_lower = fleet.next_snapshot_seq()
        seq_higher = fleet.next_snapshot_seq()
        self.assertGreater(seq_higher, seq_lower)
        stale_records_higher = fleet.read_registrations()
        stale_a_rec = [r for _p, r, _pool in stale_records_higher if str(r.get("job_id")) == "770"][
            0
        ]

        # Replacement run-B writes registration at new endpoint :9771.
        self.register(
            self.fleet_dir,
            "770",
            run_dir=run_dir,
            end_time=clock[0] + 7200.0,
            run_id="run-770-B",
            url="http://127.0.0.1:9771",
        )
        fresh_records_lower = fleet.read_registrations()

        # Lower-numbered scan applies replacement run-B first; health probe succeeds.
        fleet.discover(fleet_mod._SnapshotRecords(fresh_records_lower, seq=seq_lower))
        b770 = fleet.backends["770"]
        self.assertEqual("run-770-B", b770.run_id)
        self.assertEqual("http://127.0.0.1:9771", b770.url)
        health_mod.apply_probe(b770, "ok", fleet.args.unhealthy_after)
        epoch_b = b770.health_epoch
        self.assertTrue(b770.healthy)

        # Higher-numbered scan carrying retired run-A must NOT restore the old
        # endpoint or discard run-B's health.
        fleet.discover(fleet_mod._SnapshotRecords(stale_records_higher, seq=seq_higher))
        self.assertEqual("run-770-B", b770.run_id)
        self.assertEqual("http://127.0.0.1:9771", b770.url)
        self.assertTrue(b770.healthy)
        self.assertEqual(epoch_b, b770.health_epoch)

        # Direct stamped refresh with retired run-A is also rejected.
        b770.refresh(stale_a_rec, snapshot_seq=fleet.next_snapshot_seq())
        self.assertEqual("run-770-B", b770.run_id)
        self.assertEqual("http://127.0.0.1:9771", b770.url)
        self.assertTrue(b770.healthy)
        self.assertEqual(epoch_b, b770.health_epoch)

        # A higher-numbered stamped scan with a stale heartbeat on retired run-A
        # must NOT retire an unhealthy replacement run-B either.
        b770.healthy = False
        stale_hb_records = [
            (p, dict(r, heartbeat=0.0) if str(r.get("job_id")) == "770" else r, pool)
            for p, r, pool in stale_records_higher
        ]
        fleet.discover(fleet_mod._SnapshotRecords(stale_hb_records, seq=fleet.next_snapshot_seq()))
        self.assertIn("770", fleet.backends)
        self.assertEqual("run-770-B", fleet.backends["770"].run_id)

        # A post-barrier stamped scan still carrying stale_identity's explicit
        # run_id must NOT clear awaiting_rediscovery.
        min_seq = fleet.next_snapshot_seq()
        b770.reset_health(
            awaiting_rediscovery=True,
            expected_identity=(run_dir, clock[0] + 9000.0, "run-770-C"),
            min_rediscovery_seq=min_seq,
        )
        fleet.discover(fleet_mod._SnapshotRecords(fresh_records_lower, seq=min_seq))
        self.assertTrue(b770.awaiting_rediscovery)
        self.assertEqual("run-770-B", b770.run_id)

    def test_supervise_pending_cancels_stale_or_invalid_unregistered_disk_file(self):
        import gateway.supervisor as sup_mod

        now = time.time()
        fleet = self.fleet()

        # 1. Stale heartbeat on disk is ignored by discovery and must NOT block
        # supervise_pending from cancelling a RUNNING unregistered successor.
        self.register(
            self.fleet_dir,
            "772",
            heartbeat_age=fleet.args.stale_after + 60.0,
            run_dir="/var/runs/stale_772",
            run_id="run-772-A",
        )
        fleet.discover()
        self.assertNotIn("772", fleet.backends)
        fleet.pending = ("772", now - 600.0)
        fleet.seen_running.add("772")

        scancel_772 = []
        with (
            mock.patch.object(
                sup_mod, "slurm_job_status", new=mock.AsyncMock(return_value=("RUNNING", ""))
            ),
            mock.patch.object(
                sup_mod,
                "run_slurm_command",
                side_effect=lambda *cmd: scancel_772.append(cmd) or (0, ""),
            ),
        ):
            asyncio.run(sup_mod.supervise_pending(fleet, now))
        self.assertEqual([("scancel", "772")], scancel_772)
        self.assertIsNone(fleet.pending)

        # 2. Malformed registration (missing valid url) with fresh heartbeat
        # cannot be discovered either and must NOT block cancellation.
        bad_path = os.path.join(self.fleet_dir, "773.json")
        with open(bad_path, "w") as handle:
            json.dump({"job_id": "773", "heartbeat": now, "end_time": now + 3600.0}, handle)
        fleet.discover()
        self.assertNotIn("773", fleet.backends)
        fleet.pending = ("773", now - 600.0)
        fleet.seen_running.add("773")

        scancel_773 = []
        with (
            mock.patch.object(
                sup_mod, "slurm_job_status", new=mock.AsyncMock(return_value=("RUNNING", ""))
            ),
            mock.patch.object(
                sup_mod,
                "run_slurm_command",
                side_effect=lambda *cmd: scancel_773.append(cmd) or (0, ""),
            ),
        ):
            asyncio.run(sup_mod.supervise_pending(fleet, now))
        self.assertEqual([("scancel", "773")], scancel_773)
        self.assertIsNone(fleet.pending)

        # 3. Fresh, discoverable registration on disk defers cancellation.
        self.register(
            self.fleet_dir,
            "774",
            heartbeat_age=0.0,
            run_dir="/var/runs/fresh_774",
            run_id="run-774-A",
        )
        fleet.pending = ("774", now - 600.0)
        fleet.seen_running.add("774")

        scancel_774 = []
        with (
            mock.patch.object(
                sup_mod, "slurm_job_status", new=mock.AsyncMock(return_value=("RUNNING", ""))
            ),
            mock.patch.object(
                sup_mod,
                "run_slurm_command",
                side_effect=lambda *cmd: scancel_774.append(cmd) or (0, ""),
            ),
        ):
            asyncio.run(sup_mod.supervise_pending(fleet, now))
        self.assertEqual([], scancel_774)
        self.assertEqual(("774", now - 600.0), fleet.pending)

        # 4. Truncated/partial JSON defers only while file mtime is fresh.
        trunc_path = os.path.join(self.fleet_dir, "775.json")
        with open(trunc_path, "w") as handle:
            handle.write("{partial")
        self.assertTrue(sup_mod._registration_exists(fleet, "775", now))
        old_mtime = time.time() - fleet.args.stale_after - 60.0
        os.utime(trunc_path, (old_mtime, old_mtime))
        self.assertFalse(sup_mod._registration_exists(fleet, "775", now))

        # 5. A pending job pinned in awaiting_rediscovery whose disk registration
        # is missing/stale must still proceed through Slurm cancellation and drop
        # the zombie placeholder rather than starving pending supervision forever.
        self.register(
            self.fleet_dir,
            "785",
            heartbeat_age=0.0,
            run_dir="/var/runs/awaiting_785",
            run_id="run-785-A",
        )
        fleet.discover()
        fleet.backends["785"].reset_health(
            awaiting_rediscovery=True,
            expected_identity=("/var/runs/awaiting_785", now + 7200.0, "run-785-B"),
        )
        fleet.pending = ("785", now - 600.0)
        fleet.seen_running.add("785")
        os.unlink(os.path.join(self.fleet_dir, "785.json"))
        scancel_785 = []
        with (
            mock.patch.object(
                sup_mod, "slurm_job_status", new=mock.AsyncMock(return_value=("RUNNING", ""))
            ),
            mock.patch.object(
                sup_mod,
                "run_slurm_command",
                side_effect=lambda *cmd: scancel_785.append(cmd) or (0, ""),
            ),
        ):
            asyncio.run(sup_mod.supervise_pending(fleet, now))
        self.assertEqual([("scancel", "785")], scancel_785)
        self.assertIsNone(fleet.pending)
        self.assertNotIn("785", fleet.backends)

    def test_automatic_restart_requires_same_failed_attempt_on_disk(self):
        import subprocess
        import uuid

        import gateway.supervisor as sup_mod

        clock = [5000.0]

        # 1. supervise_pending skips restart if the same run on disk has
        # already recovered OR moved on to a different attempt (including the
        # identical "stopped; allocation retained" state string at a newer attempt).
        for job_id, init_state, init_attempt, disk_state, disk_attempt in (
            (
                "776",
                "attempt 1 exited with status 1; allocation retained",
                1,
                "running attempt 2",
                2,
            ),
            (
                "777",
                "attempt 1 exited with status 1; allocation retained",
                1,
                "attempt 2 exited with status 1; allocation retained",
                2,
            ),
            ("786", "stopped; allocation retained", 1, "stopped; allocation retained", 2),
        ):
            fleet = self.fleet()
            run_dir = "/var/runs/same_run_%s" % job_id
            self.register(
                self.fleet_dir,
                job_id,
                run_dir=run_dir,
                end_time=clock[0] + 3600.0,
                run_id="run-%s-A" % job_id,
                state=init_state,
                attempt=init_attempt,
            )
            fleet.discover()
            fleet.pending = (job_id, clock[0] - 10.0)
            # Same run_id/run_dir/end_time on disk now reports a newer state/attempt.
            self.register(
                self.fleet_dir,
                job_id,
                run_dir=run_dir,
                end_time=clock[0] + 3600.0,
                run_id="run-%s-A" % job_id,
                state=disk_state,
                attempt=disk_attempt,
            )
            restarts = []
            scancels = []
            with (
                mock.patch.object(
                    sup_mod, "run_serve_sh", side_effect=lambda *a, **kw: restarts.append(a)
                ),
                mock.patch.object(
                    sup_mod, "run_slurm_command", side_effect=lambda *a, **kw: scancels.append(a)
                ),
            ):
                asyncio.run(sup_mod.supervise_pending(fleet, clock[0]))
            self.assertEqual([], restarts, "unexpected restart for disk_state=%r" % disk_state)
            self.assertEqual([], scancels, "unexpected scancel for disk_state=%r" % disk_state)
            os.unlink(os.path.join(self.fleet_dir, "%s.json" % job_id))

        # 2. revive_dead_backends skips restart if the same run recovered on
        # disk BEFORE the first check, OR recovered / advanced attempt DURING
        # await slurm_preemption_notice().
        fleet_pre = self.fleet()
        dir_pre = "/var/runs/revive_pre_778"
        self.register(
            self.fleet_dir,
            "778",
            run_dir=dir_pre,
            end_time=clock[0] + 3600.0,
            run_id="run-778-A",
            state="attempt 1 exited with status 143; allocation retained",
            attempt=1,
        )
        fleet_pre.discover()
        self.register(
            self.fleet_dir,
            "778",
            run_dir=dir_pre,
            end_time=clock[0] + 3600.0,
            run_id="run-778-A",
            state="running attempt 2",
            attempt=2,
        )
        preempt_calls = []
        revive_pre_calls = []
        with (
            mock.patch.object(
                sup_mod,
                "slurm_preemption_notice",
                side_effect=lambda jid: preempt_calls.append(jid) or None,
            ),
            mock.patch.object(
                sup_mod, "run_serve_sh", side_effect=lambda *a, **kw: revive_pre_calls.append(a)
            ),
        ):
            asyncio.run(sup_mod.revive_dead_backends(fleet_pre, clock[0]))
        self.assertEqual([], preempt_calls)
        self.assertEqual([], revive_pre_calls)
        self.assertNotIn("778", fleet_pre.revived)
        os.unlink(os.path.join(self.fleet_dir, "778.json"))

        for job_id, init_state, mid_state, mid_attempt in (
            (
                "779",
                "attempt 1 exited with status 143; allocation retained",
                "running attempt 2",
                2,
            ),
            (
                "780",
                "attempt 1 exited with status 143; allocation retained",
                "attempt 2 exited with status 143; allocation retained",
                2,
            ),
            ("787", "stopped; allocation retained", "stopped; allocation retained", 2),
        ):
            fleet_mid = self.fleet()
            dir_mid = "/var/runs/revive_mid_%s" % job_id
            self.register(
                self.fleet_dir,
                job_id,
                run_dir=dir_mid,
                end_time=clock[0] + 3600.0,
                run_id="run-%s-A" % job_id,
                state=init_state,
                attempt=1,
            )
            fleet_mid.discover()

            async def update_state_mid_preempt(
                _jid, _jid_val=job_id, _d=dir_mid, _st=mid_state, _att=mid_attempt
            ):
                self.register(
                    self.fleet_dir,
                    _jid_val,
                    run_dir=_d,
                    end_time=clock[0] + 3600.0,
                    run_id="run-%s-A" % _jid_val,
                    state=_st,
                    attempt=_att,
                )
                return None

            revive_mid_calls = []
            with (
                mock.patch.object(
                    sup_mod, "slurm_preemption_notice", side_effect=update_state_mid_preempt
                ),
                mock.patch.object(
                    sup_mod, "run_serve_sh", side_effect=lambda *a, **kw: revive_mid_calls.append(a)
                ),
            ):
                asyncio.run(sup_mod.revive_dead_backends(fleet_mid, clock[0]))
            self.assertEqual(
                [], revive_mid_calls, "unexpected restart for mid_state=%r" % mid_state
            )
            self.assertNotIn(job_id, fleet_mid.revived)
            os.unlink(os.path.join(self.fleet_dir, "%s.json" % job_id))

        # 3. When disk still reports the exact same failed attempt, both
        # supervise_pending and revive_dead_backends send conditional restart
        # flags (--if-state, --run-id, --attempt).
        fleet_ok = self.fleet()
        dir_ok = "/var/runs/revive_ok_781"
        ok_state = "attempt 1 exited with status 143; allocation retained"
        self.register(
            self.fleet_dir,
            "781",
            run_dir=dir_ok,
            end_time=clock[0] + 3600.0,
            run_id="run-781-A",
            state=ok_state,
            attempt=1,
        )
        fleet_ok.discover()
        fleet_ok.pending = ("781", clock[0] - 10.0)
        pending_ok_calls = []

        async def ok_restart(_fl, *argv):
            pending_ok_calls.append(argv)
            return 0, ""

        with mock.patch.object(sup_mod, "run_serve_sh", side_effect=ok_restart):
            asyncio.run(sup_mod.supervise_pending(fleet_ok, clock[0]))
        expected_restart = (
            "restart",
            dir_ok,
            "--if-state",
            ok_state,
            "--run-id",
            "run-781-A",
            "--attempt",
            "1",
        )
        self.assertEqual([expected_restart], pending_ok_calls)

        fleet_ok.pending = None
        revive_ok_calls = []

        async def ok_revive(_fl, *argv):
            revive_ok_calls.append(argv)
            return 0, ""

        with (
            mock.patch.object(
                sup_mod, "slurm_preemption_notice", new=mock.AsyncMock(return_value=None)
            ),
            mock.patch.object(sup_mod, "run_serve_sh", side_effect=ok_revive),
        ):
            asyncio.run(sup_mod.revive_dead_backends(fleet_ok, clock[0]))
        self.assertEqual([expected_restart], revive_ok_calls)
        self.assertEqual(1, fleet_ok.revived["781"][0])
        os.unlink(os.path.join(self.fleet_dir, "781.json"))

        # 4. When supervise_pending scancels a job after restart fails, it fails
        # closed if run_dir/control is unreachable, holds exclusive .quit.lock
        # across scancel, writes a fenced control/quit marker, and records the
        # run in cancelled_runs (persisting across transient discovery removal)
        # so revive_dead_backends will not restart it.
        import fcntl

        fleet_cancel = self.fleet()
        dir_cancel_missing = os.path.join(self.tmp, "missing_cancel_782")
        self.register(
            self.fleet_dir,
            "782",
            run_dir=dir_cancel_missing,
            end_time=clock[0] + 3600.0,
            run_id="run-782-A",
            state=ok_state,
            attempt=1,
        )
        fleet_cancel.discover()
        fleet_cancel.pending = ("782", clock[0] - 10.0)
        scancel_782 = []
        with (
            mock.patch.object(
                sup_mod, "run_serve_sh", new=mock.AsyncMock(return_value=(1, "restart failed"))
            ),
            mock.patch.object(
                sup_mod,
                "run_slurm_command",
                side_effect=lambda *cmd: scancel_782.append(cmd) or (0, ""),
            ),
        ):
            asyncio.run(sup_mod.supervise_pending(fleet_cancel, clock[0]))
        # Unreachable run_dir/control must fail closed (no scancel).
        self.assertEqual([], scancel_782)
        self.assertIsNotNone(fleet_cancel.pending)

        # Create real control dir matching failed attempt 1.
        ctrl_782 = os.path.join(dir_cancel_missing, "control")
        os.makedirs(ctrl_782, exist_ok=True)
        with open(os.path.join(ctrl_782, "run_id"), "w") as h:
            h.write("run-782-A\n")
        with open(os.path.join(ctrl_782, "attempt"), "w") as h:
            h.write("1\n")
        with open(os.path.join(ctrl_782, "state"), "w") as h:
            h.write(ok_state + "\n")

        # While another writer holds .quit.lock, scancel defers cleanly.
        held_fd = os.open(os.path.join(ctrl_782, ".quit.lock"), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(held_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with (
                mock.patch.object(
                    sup_mod, "run_serve_sh", new=mock.AsyncMock(return_value=(1, "restart failed"))
                ),
                mock.patch.object(
                    sup_mod,
                    "run_slurm_command",
                    side_effect=lambda *cmd: scancel_782.append(cmd) or (0, ""),
                ),
            ):
                asyncio.run(sup_mod.supervise_pending(fleet_cancel, clock[0]))
            self.assertEqual([], scancel_782)
        finally:
            fcntl.flock(held_fd, fcntl.LOCK_UN)
            os.close(held_fd)

        # Once unlocked, scancel executes while holding exclusive .quit.lock
        # and writes a fenced control/quit marker before releasing the lock.
        lock_held_during_scancel = []

        def verify_lock_and_scancel(*cmd):
            probe_fd = os.open(os.path.join(ctrl_782, ".quit.lock"), os.O_RDWR)
            try:
                try:
                    fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(probe_fd, fcntl.LOCK_UN)
                    lock_held_during_scancel.append(False)
                except BlockingIOError:
                    lock_held_during_scancel.append(True)
            finally:
                os.close(probe_fd)
            scancel_782.append(cmd)
            return 0, ""

        with (
            mock.patch.object(
                sup_mod, "run_serve_sh", new=mock.AsyncMock(return_value=(1, "restart failed"))
            ),
            mock.patch.object(sup_mod, "run_slurm_command", side_effect=verify_lock_and_scancel),
        ):
            asyncio.run(sup_mod.supervise_pending(fleet_cancel, clock[0]))
        self.assertEqual([("scancel", "782")], scancel_782)
        self.assertEqual([True], lock_held_during_scancel)
        self.assertIsNone(fleet_cancel.pending)
        self.assertIn("782", fleet_cancel.cancelled_runs)
        with open(os.path.join(ctrl_782, "quit")) as h:
            self.assertEqual("run-782-A\n", h.read())
        # Even after a transient discovery miss removes and re-adds the same
        # cancelled run, revive_dead_backends still skips restarting it.
        os.unlink(os.path.join(self.fleet_dir, "782.json"))
        fleet_cancel.discover()
        self.assertNotIn("782", fleet_cancel.backends)
        self.register(
            self.fleet_dir,
            "782",
            run_dir=dir_cancel_missing,
            end_time=clock[0] + 3600.0,
            run_id="run-782-A",
            state=ok_state,
            attempt=1,
        )
        fleet_cancel.discover()
        revive_after_cancel = []
        with (
            mock.patch.object(
                sup_mod, "slurm_preemption_notice", new=mock.AsyncMock(return_value=None)
            ),
            mock.patch.object(
                sup_mod,
                "run_serve_sh",
                side_effect=lambda *a, **kw: revive_after_cancel.append(a),
            ),
        ):
            asyncio.run(sup_mod.revive_dead_backends(fleet_cancel, clock[0]))
        self.assertEqual([], revive_after_cancel)
        os.unlink(os.path.join(self.fleet_dir, "782.json"))

        # 5. serve.sh restart honors --if-state / --run-id / --attempt guards:
        # stale conditions exit 0 without writing control/restart, matching
        # conditions write the 3-line fenced marker, and unconditional restart
        # writes an empty marker for manual operator restarts.
        serve_sh = os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "../../../../examples/serve/large_scale_serving/slurm/serve.sh",
            )
        )
        run_root = os.path.join(self.tmp, "serve_sh_restart_check")
        ctrl = os.path.join(run_root, "control")
        os.makedirs(ctrl, exist_ok=True)
        with open(os.path.join(ctrl, "job_id"), "w") as handle:
            handle.write("783\n")
        with open(os.path.join(ctrl, "run_id"), "w") as handle:
            handle.write("run-783-A\n")
        with open(os.path.join(ctrl, "attempt"), "w") as handle:
            handle.write("2\n")
        with open(os.path.join(ctrl, "state"), "w") as handle:
            handle.write("stopped; allocation retained\n")
        marker = os.path.join(ctrl, "restart")

        for extra in (
            [
                "--if-state",
                "stopped; allocation retained",
                "--run-id",
                "run-783-OLD",
                "--attempt",
                "2",
            ],
            [
                "--if-state",
                "stopped; allocation retained",
                "--run-id",
                "run-783-A",
                "--attempt",
                "1",
            ],
            [
                "--if-state",
                "attempt 2 exited with status 1; allocation retained",
                "--run-id",
                "run-783-A",
                "--attempt",
                "2",
            ],
            ["--if-state", "stopped; allocation retained", "--run-id", "--no-run-id"],
        ):
            proc = subprocess.run(
                ["bash", serve_sh, "restart", run_root, *extra],
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            self.assertEqual(0, proc.returncode, proc.stderr)
            self.assertFalse(os.path.exists(marker), "marker written for stale %r" % (extra,))

        proc_ok = subprocess.run(
            [
                "bash",
                serve_sh,
                "restart",
                run_root,
                "--if-state",
                "stopped; allocation retained",
                "--run-id",
                "run-783-A",
                "--attempt",
                "2",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        self.assertEqual(0, proc_ok.returncode, proc_ok.stderr)
        with open(marker) as handle:
            self.assertEqual(
                ["run-783-A", "2", "stopped; allocation retained"],
                handle.read().splitlines(),
            )
        os.unlink(marker)

        proc_plain = subprocess.run(
            ["bash", serve_sh, "restart", run_root],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        self.assertEqual(0, proc_plain.returncode, proc_plain.stderr)
        with open(marker) as handle:
            self.assertEqual("", handle.read())

        # 6. Controller-side process_start_restart_markers enforces fencing
        # guards, rejects malformed/truncated markers instead of falling back
        # to unconditional restart, and coalesces simultaneous start+restart.
        def run_controller_tick(
            *,
            run_id="run-783-A",
            attempt=2,
            server_pid="",
            live_state="stopped; allocation retained",
            create_start=False,
            restart_content=None,
        ):
            ctrl_dir = os.path.join(self.tmp, "tick_%s" % uuid.uuid4().hex[:8])
            os.makedirs(ctrl_dir, exist_ok=True)
            with open(os.path.join(ctrl_dir, "state"), "w") as h:
                h.write(live_state + "\n")
            if create_start:
                open(os.path.join(ctrl_dir, "start"), "w").close()
            if restart_content is not None:
                with open(os.path.join(ctrl_dir, "restart"), "wb") as h:
                    h.write(restart_content)
            driver = (
                "set -euo pipefail\n"
                'eval "$(awk \'/^process_start_restart_markers\\(\\)/{p=1} p{print} /^\\}$/ && p{exit}\' "$1")"\n'
                'CONTROL_DIR="$2"\n'
                'RUN_ID="$3"\n'
                'attempt="$4"\n'
                'server_pid="$5"\n'
                "starts=0\n"
                "start_attempt() {\n"
                "    starts=$((starts + 1))\n"
                "    attempt=$((attempt + 1))\n"
                '    server_pid="9999"\n'
                '    printf "%s\\n" "running attempt ${attempt}" > "${CONTROL_DIR}/state"\n'
                "}\n"
                "process_start_restart_markers\n"
                'printf "STARTS=%s\\n" "${starts}"\n'
            )
            res = subprocess.run(
                [
                    "bash",
                    "-c",
                    driver,
                    "driver",
                    serve_sh,
                    ctrl_dir,
                    run_id,
                    str(attempt),
                    server_pid,
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            self.assertEqual(0, res.returncode, res.stderr)
            match = [line for line in res.stdout.splitlines() if line.startswith("STARTS=")]
            self.assertEqual(1, len(match), res.stdout)
            return int(match[0].split("=", 1)[1]), ctrl_dir

        # Matching conditional marker starts exactly once when idle.
        starts, _ = run_controller_tick(
            restart_content=b"run-783-A\n2\nstopped; allocation retained\n"
        )
        self.assertEqual(1, starts)
        # Stale run_id / attempt / state / active server_pid are all ignored.
        for kw in (
            {"restart_content": b"run-783-OLD\n2\nstopped; allocation retained\n"},
            {"restart_content": b"run-783-A\n1\nstopped; allocation retained\n"},
            {
                "restart_content": b"run-783-A\n2\nattempt 2 exited with status 1; allocation retained\n"
            },
            {
                "restart_content": b"run-783-A\n2\nstopped; allocation retained\n",
                "server_pid": "1234",
            },
            {"restart_content": b"--no-run-id\n2\nstopped; allocation retained\n"},
            # Truncated / malformed non-empty markers (missing attempt, extra
            # trailing lines, non-numeric attempt, legacy sentinel on non-zero
            # attempt) must never degrade into an unconditional restart.
            {"restart_content": b"run-783-A\n"},
            {"restart_content": b"run-783-A\n\nstopped; allocation retained\n"},
            {"restart_content": b"run-783-A\n2\nstopped; allocation retained\nextra\n"},
            {"restart_content": b"run-783-A\nbad\nstopped; allocation retained\n"},
            {"restart_content": b"run-783-A\n--no-attempt\nstopped; allocation retained\n"},
            {"restart_content": b"\n\n\n"},
            {"restart_content": b"   \n"},
        ):
            starts, _ = run_controller_tick(**kw)
            self.assertEqual(0, starts, "unexpected start for %r" % (kw,))
        # Simultaneous start + unconditional (empty) restart starts only once.
        starts, _ = run_controller_tick(create_start=True, restart_content=b"")
        self.assertEqual(1, starts)
        # Simultaneous start + conditional restart starts only once.
        starts, _ = run_controller_tick(
            create_start=True,
            restart_content=b"run-783-A\n2\nstopped; allocation retained\n",
        )
        self.assertEqual(1, starts)

        # 7. Strict attempt matching (missing in-memory attempt vs numeric disk
        # attempt, and malformed disk attempt) plus live control-dir verification
        # before scancel when fleet JSON lags behind a restarted attempt.
        fleet_strict = self.fleet()
        dir_strict = os.path.join(self.tmp, "strict_run_787")
        ctrl_strict = os.path.join(dir_strict, "control")
        os.makedirs(ctrl_strict, exist_ok=True)
        # Memory lacks attempt (None), disk has attempt=2 -> must defer both
        # supervise_pending and revive_dead_backends until discovery syncs.
        self.register(
            self.fleet_dir,
            "787",
            run_dir=dir_strict,
            end_time=clock[0] + 3600.0,
            run_id="run-787-A",
            state="stopped; allocation retained",
            attempt=None,
        )
        fleet_strict.discover()
        self.register(
            self.fleet_dir,
            "787",
            run_dir=dir_strict,
            end_time=clock[0] + 3600.0,
            run_id="run-787-A",
            state="stopped; allocation retained",
            attempt=2,
        )
        fleet_strict.pending = ("787", clock[0] - 10.0)
        strict_restarts = []
        with (
            mock.patch.object(
                sup_mod, "run_serve_sh", side_effect=lambda *a, **kw: strict_restarts.append(a)
            ),
            mock.patch.object(
                sup_mod, "slurm_preemption_notice", new=mock.AsyncMock(return_value=None)
            ),
        ):
            asyncio.run(sup_mod.supervise_pending(fleet_strict, clock[0]))
            fleet_strict.pending = None
            asyncio.run(sup_mod.revive_dead_backends(fleet_strict, clock[0]))
        self.assertEqual([], strict_restarts)

        # Malformed disk attempt values ("bad" and explicit JSON null) are
        # treated as unreadable, never as a legacy wildcard.
        fleet_strict.discover()  # now memory has attempt=2
        for bad_attempt in ("bad", None):
            with open(os.path.join(self.fleet_dir, "787.json"), "w") as h:
                json.dump(
                    {
                        "job_id": "787",
                        "url": "http://127.0.0.1:8000",
                        "run_dir": dir_strict,
                        "run_id": "run-787-A",
                        "attempt": bad_attempt,
                        "state": "stopped; allocation retained",
                        "end_time": clock[0] + 3600.0,
                        "heartbeat": time.time(),
                    },
                    h,
                )
            fleet_strict.pending = ("787", clock[0] - 10.0)
            with mock.patch.object(
                sup_mod, "run_serve_sh", side_effect=lambda *a, **kw: strict_restarts.append(a)
            ):
                asyncio.run(sup_mod.supervise_pending(fleet_strict, clock[0]))
        self.assertEqual([], strict_restarts)

        # Fleet JSON still shows failed attempt 2, but serve.sh control dir
        # already advanced to running attempt 3 -> failed restart must NOT scancel!
        self.register(
            self.fleet_dir,
            "787",
            run_dir=dir_strict,
            end_time=clock[0] + 3600.0,
            run_id="run-787-A",
            state="stopped; allocation retained",
            attempt=2,
        )
        with open(os.path.join(ctrl_strict, "run_id"), "w") as h:
            h.write("run-787-A\n")
        with open(os.path.join(ctrl_strict, "attempt"), "w") as h:
            h.write("3\n")
        with open(os.path.join(ctrl_strict, "state"), "w") as h:
            h.write("running attempt 3\n")
        scancel_787 = []
        with (
            mock.patch.object(
                sup_mod, "run_serve_sh", new=mock.AsyncMock(return_value=(1, "restart failed"))
            ),
            mock.patch.object(
                sup_mod,
                "run_slurm_command",
                side_effect=lambda *cmd: scancel_787.append(cmd) or (0, ""),
            ),
        ):
            asyncio.run(sup_mod.supervise_pending(fleet_strict, clock[0]))
        self.assertEqual([], scancel_787)
        # Once control dir confirms same failed attempt 2 with no server_pid, scancel runs.
        with open(os.path.join(ctrl_strict, "attempt"), "w") as h:
            h.write("2\n")
        with open(os.path.join(ctrl_strict, "state"), "w") as h:
            h.write("stopped; allocation retained\n")
        with (
            mock.patch.object(
                sup_mod, "run_serve_sh", new=mock.AsyncMock(return_value=(1, "restart failed"))
            ),
            mock.patch.object(
                sup_mod,
                "run_slurm_command",
                side_effect=lambda *cmd: scancel_787.append(cmd) or (0, ""),
            ),
        ):
            asyncio.run(sup_mod.supervise_pending(fleet_strict, clock[0]))
        self.assertEqual([("scancel", "787")], scancel_787)
        os.unlink(os.path.join(self.fleet_dir, "787.json"))

    def test_retired_identity_persists_across_removal_stale_heartbeat_and_pending_awaiting(self):
        import gateway.health as health_mod
        import gateway.supervisor as sup_mod

        now = time.time()
        fleet = self.fleet()
        shared_dir = "/var/runs/retired_788"

        # 1. Stale heartbeat record belonging to a DIFFERENT run must neither
        # overwrite nor drop a healthy replacement backend.
        self.register(
            self.fleet_dir,
            "788",
            run_dir=shared_dir,
            end_time=now + 3600.0,
            run_id="run-788-NEW",
            heartbeat_age=0.0,
        )
        fleet.discover()
        health_mod.apply_probe(fleet.backends["788"], "ok", fleet.args.unhealthy_after)
        self.register(
            self.fleet_dir,
            "788",
            run_dir=shared_dir,
            end_time=now + 3600.0,
            run_id="run-788-OLD",
            heartbeat_age=fleet.args.stale_after + 60.0,
        )
        fleet.discover()
        self.assertIn("788", fleet.backends)
        self.assertEqual("run-788-NEW", fleet.backends["788"].run_id)
        self.assertTrue(fleet.backends["788"].healthy)

        # 2. Fleet retains retired identities across backend removal so a
        # late/reappearing record for a previously retired run is still ignored.
        self.register(
            self.fleet_dir,
            "789",
            run_dir=shared_dir,
            end_time=now + 3600.0,
            run_id="run-789-A",
            heartbeat_age=0.0,
        )
        fleet.discover()
        self.register(
            self.fleet_dir,
            "789",
            run_dir=shared_dir,
            end_time=now + 3600.0,
            run_id="run-789-B",
            heartbeat_age=0.0,
        )
        fleet.discover()
        self.assertEqual("run-789-B", fleet.backends["789"].run_id)
        # Remove 789 from disk so discover() deletes the Backend object.
        os.unlink(os.path.join(self.fleet_dir, "789.json"))
        fleet.discover()
        self.assertNotIn("789", fleet.backends)
        # Old run-789-A reappears on disk -> still rejected by Fleet-level retired set.
        self.register(
            self.fleet_dir,
            "789",
            run_dir=shared_dir,
            end_time=now + 3600.0,
            run_id="run-789-A",
            heartbeat_age=0.0,
        )
        fleet.discover()
        self.assertNotIn("789", fleet.backends)
        # Truly new run-789-C is accepted cleanly.
        self.register(
            self.fleet_dir,
            "789",
            run_dir=shared_dir,
            end_time=now + 3600.0,
            run_id="run-789-C",
            heartbeat_age=0.0,
        )
        fleet.discover()
        self.assertIn("789", fleet.backends)
        self.assertEqual("run-789-C", fleet.backends["789"].run_id)
        os.unlink(os.path.join(self.fleet_dir, "789.json"))

        # 3. _registration_exists returns False when a pending awaiting_rediscovery
        # backend would reject the stale/retired identity on disk, so supervise_pending
        # does not stay wedged forever waiting for a registration that discover() ignores.
        self.register(
            self.fleet_dir,
            "790",
            run_dir=shared_dir,
            end_time=now + 3600.0,
            run_id="run-790-A",
            heartbeat_age=0.0,
        )
        fleet.discover()
        fleet.backends["790"].reset_health(
            awaiting_rediscovery=True,
            expected_identity=(shared_dir, now + 7200.0, "run-790-B"),
        )
        # Disk still has rejected run-790-A with fresh heartbeat.
        self.assertFalse(sup_mod._registration_exists(fleet, "790", now))
        fleet.pending = ("790", now - 600.0)
        fleet.seen_running.add("790")
        scancel_790 = []
        with (
            mock.patch.object(
                sup_mod, "slurm_job_status", new=mock.AsyncMock(return_value=("RUNNING", ""))
            ),
            mock.patch.object(
                sup_mod,
                "run_slurm_command",
                side_effect=lambda *cmd: scancel_790.append(cmd) or (0, ""),
            ),
        ):
            asyncio.run(sup_mod.supervise_pending(fleet, now))
        self.assertEqual([("scancel", "790")], scancel_790)
        self.assertIsNone(fleet.pending)
        self.assertNotIn("790", fleet.backends)
        os.unlink(os.path.join(self.fleet_dir, "790.json"))

        # 4. A late/reappearing record for an already-retired predecessor must
        # NOT reverse-invalidate the current live replacement backend.
        self.register(
            self.fleet_dir,
            "791",
            run_dir=shared_dir,
            end_time=now + 3600.0,
            run_id="run-791-A",
            heartbeat_age=0.0,
        )
        fleet.discover()
        self.register(
            self.fleet_dir,
            "791",
            run_dir=shared_dir,
            end_time=now + 3600.0,
            run_id="run-791-B",
            heartbeat_age=0.0,
        )
        fleet.discover()
        health_mod.apply_probe(fleet.backends["791"], "ok", fleet.args.unhealthy_after)
        sup_mod._invalidate_replaced_backend(
            fleet, "791", fleet.backends["791"], shared_dir, now + 3600.0, "run-791-A"
        )
        self.assertFalse(fleet.backends["791"].awaiting_rediscovery)
        self.assertTrue(fleet.backends["791"].healthy)
        self.assertEqual("run-791-B", fleet.backends["791"].run_id)
        os.unlink(os.path.join(self.fleet_dir, "791.json"))

        # 5. _registration_exists agrees with discover() for:
        # (a) post-barrier legacy replacement with an earlier end_time, and
        # (b) non-default PoolView; and PoolView invalidation + _drop_awaiting_backend
        # preserves retired identity history on the root Fleet.
        self.register(
            self.fleet_dir,
            "792",
            run_dir=shared_dir,
            end_time=now + 7200.0,
            run_id="",
            heartbeat_age=0.0,
        )
        fleet.discover()
        sup_mod._invalidate_replaced_backend(
            fleet, "792", fleet.backends["792"], shared_dir, now + 3600.0, ""
        )
        self.register(
            self.fleet_dir,
            "792",
            run_dir=shared_dir,
            end_time=now + 3600.0,
            run_id="",
            heartbeat_age=0.0,
        )
        self.assertTrue(sup_mod._registration_exists(fleet, "792", now))
        fleet.discover()
        self.assertFalse(fleet.backends["792"].awaiting_rediscovery)
        self.assertEqual(now + 3600.0, fleet.backends["792"].end_time)
        os.unlink(os.path.join(self.fleet_dir, "792.json"))

        extra_dir = os.path.join(os.path.dirname(self.fleet_dir), "extra_pool_793")
        os.makedirs(extra_dir, exist_ok=True)
        cfg_793 = os.path.join(os.path.dirname(self.fleet_dir), "fleet_793.yaml")
        with open(cfg_793, "w") as h:
            h.write("{}\n")
        multi_fleet = self.fleet(
            "--fleet-config", cfg_793, "--pool", f"extra={extra_dir},{cfg_793}"
        )
        extra_view = multi_fleet.view("extra")
        self.register(
            extra_dir,
            "793",
            run_dir=shared_dir,
            end_time=now + 3600.0,
            run_id="run-793-A",
            heartbeat_age=0.0,
        )
        multi_fleet.discover()
        sup_mod._invalidate_replaced_backend(
            extra_view, "793", multi_fleet.backends["793"], shared_dir, now + 7200.0, "run-793-B"
        )
        self.register(
            extra_dir,
            "793",
            run_dir=shared_dir,
            end_time=now + 7200.0,
            run_id="run-793-B",
            heartbeat_age=0.0,
        )
        self.assertTrue(sup_mod._registration_exists(extra_view, "793", now))
        # Dropping the awaiting placeholder via PoolView retains run-793-A in
        # the root Fleet's retired_identities so reappearing run-793-A is rejected.
        sup_mod._drop_awaiting_backend(extra_view, "793")
        self.assertNotIn("793", multi_fleet.backends)
        self.register(
            extra_dir,
            "793",
            run_dir=shared_dir,
            end_time=now + 3600.0,
            run_id="run-793-A",
            heartbeat_age=0.0,
        )
        multi_fleet.discover()
        self.assertNotIn("793", multi_fleet.backends)

    def test_standby_gateway_syncs_mid_handover_quit_and_rollback(self):
        import gateway.supervisor as sup_mod

        clock = [5000.0]
        outgoing = self.fleet()
        outgoing.args.no_relay = False
        outgoing.args.reclaim_after = 0.0
        incoming = self.fleet()
        incoming_takeover = self.fleet()
        self.register(self.fleet_dir, "640", end_time=clock[0] + 7200.0)
        self.register(self.fleet_dir, "641", end_time=clock[0] + 3600.0)
        for fl in (outgoing, incoming, incoming_takeover):
            fl.discover()
            fl.backends["640"].healthy = True
            fl.backends["641"].healthy = True
        outgoing.active = "641"
        outgoing.draining["640"] = clock[0] + 2000.0
        incoming.elect()
        # Give incoming an existing local drain on 640 to verify rollback
        # restores the local deadline rather than wiping it.
        incoming.draining["640"] = clock[0] + 150.0
        self.assertEqual("640", incoming.active)

        path = sup_mod.relay_jobs_path(incoming.args)
        seen_during_quit = {}

        async def failing_quit(_view, *argv):
            # Outgoing persisted quitting before invoking serve.sh quit.
            # Standby gateway mirrors it; another gateway booting during quit
            # loads it via full load_relay_jobs().
            status, data = sup_mod.read_relay_jobs_status(path)
            self.assertEqual("ok", status)
            sup_mod._apply_relay_jobs(
                incoming, data, now=clock[0], path=path, sync_quitting_only=True
            )
            sup_mod.load_relay_jobs(incoming_takeover, now=clock[0])
            seen_during_quit["active"] = incoming.active
            seen_during_quit["serving"] = set(incoming.serving())
            seen_during_quit["quitting"] = set(incoming.quitting)
            seen_during_quit["takeover_quitting"] = set(incoming_takeover.quitting)
            return 1, "busy"

        saved = gateway.run_serve_sh
        gateway.run_serve_sh = failing_quit
        try:
            with mock.patch.object(sup_mod.time, "time", side_effect=lambda: clock[0]):
                asyncio.run(gateway.supervise(outgoing))
                self.assertEqual("641", seen_during_quit["active"])
                self.assertNotIn("640", seen_during_quit["serving"])
                self.assertIn("640", seen_during_quit["quitting"])
                self.assertIn("640", seen_during_quit["takeover_quitting"])
                # Outgoing rolled back after rc=1 and updated relay_jobs.json;
                # standby sync restores incoming's original local drain deadline,
                # and direct takeover (full load_relay_jobs) also clears 640.
                status, data = sup_mod.read_relay_jobs_status(path)
                self.assertEqual("ok", status)
                sup_mod._apply_relay_jobs(
                    incoming, data, now=clock[0], path=path, sync_quitting_only=True
                )
                self.assertNotIn("640", incoming.quitting)
                self.assertEqual(clock[0] + 150.0, incoming.draining.get("640"))

                sup_mod.load_relay_jobs(incoming_takeover, now=clock[0])
                self.assertNotIn("640", incoming_takeover.quitting)
                self.assertNotIn("640", incoming_takeover.draining)
                # Failed first quit also records exponential retry backoff so
                # the next immediate sweep does not re-attempt quit.
                self.assertIn("640", outgoing.reclaim_retry)
                attempts, next_retry = outgoing.reclaim_retry["640"]
                self.assertEqual(1, attempts)
                self.assertGreater(next_retry, clock[0])
        finally:
            gateway.run_serve_sh = saved

    def test_reclaim_persist_failure_defers_quit_and_keeps_snapshot_dirty(self):
        import gateway.supervisor as sup_mod

        clock = [6000.0]
        fleet = self.fleet()
        fleet.args.no_relay = False
        fleet.args.reclaim_after = 0.0
        self.register(self.fleet_dir, "650")
        self.register(self.fleet_dir, "651")
        fleet.discover()
        fleet.active = "651"
        fleet.backends["650"].healthy = True
        fleet.backends["651"].healthy = True
        fleet.draining["650"] = clock[0] + 1000.0
        quit_calls = []

        async def record_quit(_view, *argv):
            quit_calls.append(argv)
            return 0, "ok"

        saved = gateway.run_serve_sh
        gateway.run_serve_sh = record_quit
        try:
            with (
                mock.patch.object(sup_mod.time, "time", side_effect=lambda: clock[0]),
                mock.patch.object(sup_mod, "write_relay_jobs", side_effect=OSError("disk full")),
            ):
                asyncio.run(gateway.supervise(fleet))
                self.assertEqual([], quit_calls)
                self.assertNotIn("650", fleet.quitting)
                self.assertEqual(clock[0] + 1000.0, fleet.draining.get("650"))
                self.assertEqual({}, getattr(fleet, "_last_saved_quitting", {}))
            # Once disk writes recover and retry backoff elapses, reclaim proceeds.
            clock[0] += 35.0
            with mock.patch.object(sup_mod.time, "time", side_effect=lambda: clock[0]):
                asyncio.run(gateway.supervise(fleet))
                self.assertEqual(1, len(quit_calls))
                self.assertIn("650", fleet.quitting)
                self.assertIn("650", fleet._last_saved_quitting.get("default", {}))
        finally:
            gateway.run_serve_sh = saved

    def test_reclaim_gate_pauses_new_reclaims_and_waits_for_inflight(self):
        import gateway.supervisor as sup_mod

        clock = [7000.0]
        fleet = self.fleet()
        fleet.args.no_relay = False
        fleet.args.reclaim_after = 0.0
        self.register(self.fleet_dir, "660")
        self.register(self.fleet_dir, "661")
        self.register(self.fleet_dir, "662")
        fleet.discover()
        fleet.active = "662"
        for j in ("660", "661", "662"):
            fleet.backends[j].healthy = True
        fleet.draining["660"] = clock[0] + 1000.0
        fleet.draining["661"] = clock[0] + 1000.0
        quit_calls = []

        async def scenario():
            started = asyncio.Event()
            release = asyncio.Event()

            async def slow_quit(_view, *argv):
                quit_calls.append(argv)
                started.set()
                await release.wait()
                return 0, "ok"

            saved = gateway.run_serve_sh
            gateway.run_serve_sh = slow_quit
            try:
                sup_task = asyncio.create_task(gateway.supervise(fleet))
                await started.wait()
                pause_task = asyncio.create_task(sup_mod.pause_reclaims(fleet, timeout=5.0))
                await asyncio.sleep(0.02)
                self.assertFalse(pause_task.done())
                release.set()
                self.assertTrue(await pause_task)
                await sup_task
                # 660 finished its in-flight quit; 661 was paused and NOT quit.
                self.assertEqual(1, len(quit_calls))
                self.assertIn("660", fleet.quitting)
                self.assertNotIn("661", fleet.quitting)
                sup_mod.resume_reclaims(fleet)
                await gateway.supervise(fleet)
                self.assertEqual(2, len(quit_calls))
                self.assertIn("661", fleet.quitting)

                # If Handover.start() is cancelled during pre-spawn flush,
                # reclaim gate is resumed and handover resets to aborted.
                from gateway.handover import Handover

                handover = Handover(fleet)
                handover.attach(mock.Mock())
                self.assertTrue(fleet.supervisor_lock.acquire())
                try:
                    with mock.patch.object(
                        handover, "_flush_relay_jobs", side_effect=asyncio.CancelledError
                    ) as mock_flush:
                        with self.assertRaises(asyncio.CancelledError):
                            await handover.start()
                    mock_flush.assert_awaited_once()
                finally:
                    fleet.supervisor_lock.release()
                self.assertEqual("aborted", handover.phase)
                self.assertFalse(sup_mod._reclaim_gate(fleet).paused)
            finally:
                gateway.run_serve_sh = saved

        with mock.patch.object(sup_mod.time, "time", side_effect=lambda: clock[0]):
            asyncio.run(scenario())

    def test_accepting_fallback_excludes_draining_backends(self):
        fleet = self.fleet()
        self.register(self.fleet_dir, "801")
        fleet.discover()
        fleet.backends["801"].healthy = True
        fleet.backends["801"].end_time = time.time() + 10.0
        fleet.draining["801"] = time.time() + 60.0
        self.assertEqual({}, fleet.accepting())

    def test_handover_holds_lock_when_supervisor_or_relay_fence_stalls(self):
        import gateway.supervisor as sup_mod

        # 1. Supervisor task ignores cancellation past handover timeout -> flock stays held.
        fleet = gateway.Fleet(self.args("--handover-drain-deadline", "0.05"))
        self.assertTrue(fleet.supervisor_lock.acquire())
        self.addCleanup(fleet.supervisor_lock.release)
        handover = gateway.Handover(fleet)
        handover.successor_pid = 91001

        async def run_stalled_supervisor():
            release_sup = asyncio.Event()
            started = asyncio.Event()

            async def stubborn_supervisor():
                started.set()
                while not release_sup.is_set():
                    try:
                        await release_sup.wait()
                    except asyncio.CancelledError:
                        continue

            sup_task = asyncio.create_task(stubborn_supervisor())
            await asyncio.wait_for(started.wait(), timeout=5.0)
            handover.attach_supervisor(sup_task)
            try:
                await asyncio.wait_for(handover._release_lock(), timeout=5.0)
                self.assertFalse(sup_task.done())
                self.assertTrue(fleet.supervisor_lock.held)
            finally:
                release_sup.set()
                await asyncio.wait_for(sup_task, timeout=5.0)

        asyncio.run(run_stalled_supervisor())

        # 2. Stalled relay-ledger os.replace() holds relay fence -> flock stays held and
        # successor's relay_jobs.json is not overwritten once fenced.
        relay_path = sup_mod.relay_jobs_path(fleet.args)
        f2 = gateway.Fleet(self.args("--handover-drain-deadline", "0.05"))
        f2.supervisor_lock = gateway.SupervisorLock(os.path.join(self.tmp, "relay_stall.lock"))
        self.assertTrue(f2.supervisor_lock.acquire())
        self.addCleanup(f2.supervisor_lock.release)
        f2.relay_jobs["inst-a"] = ("900", 1234.0)
        h2 = gateway.Handover(f2)
        h2.successor_pid = 91002

        entered = threading.Event()
        allow = threading.Event()
        orig_replace = os.replace

        def stalled_relay_replace(src, dst):
            if dst == relay_path:
                entered.set()
                self.assertTrue(allow.wait(5.0))
            return orig_replace(src, dst)

        async def run_stalled_relay():
            try:
                with mock.patch.object(sup_mod.os, "replace", side_effect=stalled_relay_replace):
                    save_task = asyncio.create_task(sup_mod.save_relay_jobs(f2))
                    self.assertTrue(await asyncio.to_thread(entered.wait, 5.0))
                    await asyncio.wait_for(h2._release_lock(), timeout=5.0)
                    self.assertFalse(allow.is_set())
                    self.assertTrue(f2.supervisor_lock.held)
                    allow.set()
                    await asyncio.wait_for(save_task, timeout=5.0)
            finally:
                allow.set()

        asyncio.run(run_stalled_relay())
        # After fencing, any subsequent write_relay_jobs call with the fence must be skipped.
        with open(relay_path, "w") as handle:
            json.dump({"version": 1, "pools": {"default": {"successor": ["999", 1.0]}}}, handle)
        self.assertFalse(
            sup_mod.write_relay_jobs(
                relay_path,
                {"version": 1, "pools": {"default": {"stale": ["111", 0.0]}}},
                fence=sup_mod._relay_write_fence(f2),
            )
        )
        with open(relay_path) as handle:
            self.assertEqual({"successor": ["999", 1.0]}, json.load(handle)["pools"]["default"])

    def test_main_async_drains_on_signal_during_check_recovery(self):
        import gateway.cli as cli_mod

        async def run_signal_during_recovery():
            recovery_entered = asyncio.Event()
            recovery_cancelled = asyncio.Event()
            drain_calls = []

            def fake_install(_loop, event):
                # Trigger drain once check_recovery has started.
                nonlocal drain_event
                drain_event = event

            drain_event = None

            async def stalled_recovery(_fleet):
                recovery_entered.set()
                drain_event.set()
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    recovery_cancelled.set()
                    raise

            async def fake_drain(_server, deadline):
                drain_calls.append(deadline)
                _server.close()
                await _server.wait_closed()
                return 0

            async def fake_initial_health(_fleet):
                return None

            args = self.args("--host", "127.0.0.1", "--port", "0", "--handover-drain-deadline", "7")
            with (
                mock.patch.object(cli_mod, "install_drain_signals", side_effect=fake_install),
                mock.patch.object(cli_mod, "check_recovery", side_effect=stalled_recovery),
                mock.patch.object(cli_mod, "drain", side_effect=fake_drain),
                mock.patch.object(cli_mod, "initial_health_pass", side_effect=fake_initial_health),
                mock.patch.object(cli_mod, "write_pid_file"),
            ):
                abandoned = await asyncio.wait_for(cli_mod.main_async(args), timeout=5.0)
            self.assertEqual(0, abandoned)
            self.assertTrue(recovery_entered.is_set())
            self.assertTrue(recovery_cancelled.is_set())
            self.assertEqual([7.0], drain_calls)

        asyncio.run(run_signal_during_recovery())

    def test_remove_backend_stamp_oserror_concurrent_resume_and_cancelled_commit(self):
        import gateway.proxy as proxy_mod

        fleet = self.fleet()
        reg_path = self.register(self.fleet_dir, "850")
        with open(reg_path) as handle:
            record = json.load(handle)
        record["manual"] = True
        with open(reg_path, "w") as handle:
            json.dump(record, handle)
        fleet.discover()
        self.assertIn("850", fleet.backends)
        self.assertTrue(fleet.backends["850"].manual)

        async def call_control(path, payload):
            raw = json.dumps(payload).encode()
            reader = asyncio.StreamReader()
            reader.feed_data(raw)
            reader.feed_eof()
            return await gateway.Gateway(fleet).control(
                path, b"", reader, [("content-length", str(len(raw)))]
            )

        # 1. Real underlying open() PermissionError returns 500 (not 409 managed or 404).
        with mock.patch.object(proxy_mod, "open", side_effect=PermissionError("denied")):
            code, body = asyncio.run(
                call_control("/_gateway/backend/remove", {"job_id": "850", "drain": False})
            )
        self.assertEqual(500, code, body)
        self.assertTrue(os.path.exists(reg_path))
        self.assertIn("850", fleet.backends)

        # 2a. Concurrent real /_gateway/backend/drain resuming the backend during save with
        # 0 pinned conversations -> 409, file NOT deleted.
        async def race_real_resume():
            orig_save = proxy_mod.save_router_state
            resumed = [False]

            async def save_then_resume(fl):
                if not resumed[0] and "850" in fl.router.paused:
                    resumed[0] = True
                    r_code, r_body = await call_control(
                        "/_gateway/backend/drain", {"job_id": "850", "accepting": True}
                    )
                    self.assertEqual(200, r_code, r_body)
                return await orig_save(fl)

            with mock.patch.object(proxy_mod, "save_router_state", side_effect=save_then_resume):
                return await call_control("/_gateway/backend/remove", {"job_id": "850"})

        code, body = asyncio.run(race_real_resume())
        self.assertEqual(409, code, body)
        self.assertNotIn("850", fleet.router.paused)
        self.assertTrue(os.path.exists(reg_path))
        self.assertIn("850", fleet.backends)

        # 2b. Same real concurrent resume when conversations ARE pinned -> 409, not 202.
        fleet.router.pin("hdr:c1", "850")
        code, body = asyncio.run(race_real_resume())
        self.assertEqual(409, code, body)
        self.assertNotIn("850", fleet.router.paused)
        self.assertTrue(os.path.exists(reg_path))

        # 2c. Concurrent resume arriving while removal is already committing inside _fleet_reg_lock
        # serializes behind the removal and returns 404 once deletion completes (never 200).
        reg_851 = self.register(self.fleet_dir, "851")
        with open(reg_851) as handle:
            rec_851 = json.load(handle)
        rec_851["manual"] = True
        with open(reg_851, "w") as handle:
            json.dump(rec_851, handle)
        fleet.discover()
        self.assertIn("851", fleet.backends)

        async def race_resume_during_commit():
            entered = threading.Event()
            release = threading.Event()
            orig_remove = proxy_mod._remove_manual_registration

            def gated_remove(*args, **kwargs):
                entered.set()
                self.assertTrue(release.wait(5.0))
                return orig_remove(*args, **kwargs)

            with mock.patch.object(
                proxy_mod, "_remove_manual_registration", side_effect=gated_remove
            ):
                t_remove = asyncio.create_task(
                    call_control("/_gateway/backend/remove", {"job_id": "851"})
                )
                self.assertTrue(await asyncio.to_thread(entered.wait, 5.0))
                t_resume = asyncio.create_task(
                    call_control("/_gateway/backend/drain", {"job_id": "851", "accepting": True})
                )
                await asyncio.sleep(0)
                self.assertFalse(t_resume.done())
                release.set()
                rem_res = await asyncio.wait_for(t_remove, timeout=5.0)
                res_res = await asyncio.wait_for(t_resume, timeout=5.0)
            return rem_res, res_res

        (rem_code, rem_body), (res_code, res_body) = asyncio.run(race_resume_during_commit())
        self.assertEqual(200, rem_code, rem_body)
        self.assertEqual(404, res_code, res_body)
        self.assertFalse(os.path.exists(reg_851))
        self.assertNotIn("851", fleet.backends)

        # 3. Client disconnect / task cancellation mid-_remove_manual_registration still
        # reconciles fleet.discover() and clears router.paused once the worker finishes.
        self.assertIn("850", fleet.backends)

        async def cancel_mid_remove():
            entered = threading.Event()
            release = threading.Event()
            orig_remove = proxy_mod._remove_manual_registration

            def gated_remove(*args, **kwargs):
                entered.set()
                self.assertTrue(release.wait(5.0))
                return orig_remove(*args, **kwargs)

            with mock.patch.object(
                proxy_mod, "_remove_manual_registration", side_effect=gated_remove
            ):
                t = asyncio.create_task(
                    call_control("/_gateway/backend/remove", {"job_id": "850", "force": True})
                )
                self.assertTrue(await asyncio.to_thread(entered.wait, 5.0))
                t.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await t
                release.set()
                bg = list(getattr(fleet, "_removal_commit_tasks", ()))
                self.assertTrue(bg)
                await asyncio.wait_for(asyncio.gather(*bg), timeout=5.0)

        asyncio.run(cancel_mid_remove())
        self.assertFalse(os.path.exists(reg_path))
        self.assertNotIn("850", fleet.backends)
        self.assertNotIn("850", fleet.router.paused)

    def test_cancel_slurm_command_kills_entire_process_group_and_pending_reclaim_recheck(self):
        import signal

        import gateway.supervisor as sup_mod

        def _pid_running(pid):
            stat_path = f"/proc/{pid}/stat"
            if os.path.exists(stat_path):
                try:
                    with open(stat_path) as handle:
                        raw = handle.read()
                    # State character immediately follows the final ") ".
                    state = raw.rsplit(")", 1)[1].strip().split()[0]
                    return state != "Z"
                except (OSError, IndexError):
                    return False
            try:
                os.kill(pid, 0)
                return True
            except ProcessLookupError:
                return False

        async def assert_group_killed(label, parent_exits_early):
            pid_file = os.path.join(self.tmp, f"grandchild_{label}.pid")
            tmp_file = pid_file + ".tmp"
            my_pgid = os.getpgrp()
            # Publish PID file from the grandchild AFTER installing SIG_IGN for SIGTERM
            # so cancellation is guaranteed to require SIGKILL escalation to the PGID.
            child_code = (
                "import os, signal, time; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                f"open({tmp_file!r}, 'w').write(f'{{os.getpgrp()}} {{os.getpid()}}\\n'); "
                f"os.replace({tmp_file!r}, {pid_file!r}); "
                "time.sleep(30)"
            )
            parent_tail = "sys.exit(0)" if parent_exits_early else "time.sleep(30)"
            helper_code = (
                "import subprocess, sys, time; "
                f"subprocess.Popen([sys.executable, '-c', {child_code!r}]); "
                f"{parent_tail}"
            )
            pgid = None
            gpid = None
            try:
                with (
                    mock.patch.object(sup_mod, "_TERMINATE_GRACE", 0.1),
                    mock.patch.object(sup_mod, "_KILL_GRACE", 1.0),
                ):
                    task = asyncio.create_task(
                        sup_mod.run_slurm_command(sys.executable, "-c", helper_code)
                    )
                    deadline = time.monotonic() + 5.0
                    while not os.path.exists(pid_file) and time.monotonic() < deadline:
                        await asyncio.sleep(0.01)
                    self.assertTrue(os.path.exists(pid_file))
                    with open(pid_file) as handle:
                        parts = handle.read().strip().split()
                    pgid, gpid = int(parts[0]), int(parts[1])
                    self.assertNotEqual(my_pgid, pgid)
                    if parent_exits_early:
                        # Wait until parent leader has exited while grandchild still holds stdout.
                        leader_deadline = time.monotonic() + 5.0
                        while _pid_running(pgid) and time.monotonic() < leader_deadline:
                            await asyncio.sleep(0.01)
                        self.assertFalse(task.done())
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task
                    reap_deadline = time.monotonic() + 5.0
                    while _pid_running(gpid) and time.monotonic() < reap_deadline:
                        await asyncio.sleep(0.01)
                    self.assertFalse(
                        _pid_running(gpid),
                        f"{label}: grandchild process {gpid} survived cancellation",
                    )
            finally:
                if pgid is not None and pgid != my_pgid:
                    try:
                        os.killpg(pgid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError, OSError):
                        pass

        # 1a. Parent exits on SIGTERM while grandchild ignores SIGTERM -> SIGKILL kills group.
        asyncio.run(assert_group_killed("leader_sigterm", parent_exits_early=False))
        # 1b. Parent exits early (rc=0) while grandchild keeps stdout pipe open -> SIGKILL kills group.
        asyncio.run(assert_group_killed("leader_exited", parent_exits_early=True))

        # 1c. Supervisor takeover reloads relay_jobs.json written by predecessor right before handover.
        f_takeover = self.fleet()
        relay_path = sup_mod.relay_jobs_path(f_takeover.args)
        now_ts = time.time()
        with open(relay_path, "w") as handle:
            json.dump(
                {"version": 1, "pools": {"default": {"inst-late": ["955", now_ts]}}},
                handle,
            )

        async def verify_takeover_reload():
            swept = asyncio.Event()

            async def fake_supervise(fl):
                self.assertEqual(("955", now_ts), fl.relay_jobs.get("inst-late"))
                swept.set()
                raise asyncio.CancelledError

            with mock.patch.object(sup_mod, "supervise", side_effect=fake_supervise):
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(sup_mod.supervisor_loop(f_takeover), timeout=5.0)
            self.assertTrue(swept.is_set())

        try:
            asyncio.run(verify_takeover_reload())
        finally:
            f_takeover.supervisor_lock.release()

        # 2. supervise_pending skips scancel if job registers in fleet.backends while squeue awaits.
        fleet = self.fleet()
        fleet.pending = ("710", time.time() - 9999.0)
        fleet.seen_running.add("710")
        scancel_calls = []

        async def status_while_registering(_job_id):
            self.register(self.fleet_dir, "710")
            fleet.discover()
            return ("RUNNING", "")

        async def spy_slurm(*cmd):
            scancel_calls.append(cmd)
            return 0, ""

        with (
            mock.patch.object(sup_mod, "slurm_job_status", side_effect=status_while_registering),
            mock.patch.object(sup_mod, "run_slurm_command", side_effect=spy_slurm),
        ):
            asyncio.run(sup_mod.supervise_pending(fleet, time.time()))
        self.assertEqual([], scancel_calls)
        self.assertEqual("710", fleet.pending[0])

        # 3. Reclaim loop re-validates fleet.draining across awaits so a backend whose drain
        # was cancelled during an earlier quit is NOT reclaimed.
        f2 = self.fleet()
        f2.args.no_relay = False
        self.register(self.fleet_dir, "720")
        self.register(self.fleet_dir, "721")
        self.register(self.fleet_dir, "722")
        f2.discover()
        f2.active = "722"
        f2.backends["722"].end_time = 0
        now = 2000.0
        f2.draining["720"] = now - 10.0
        f2.draining["721"] = now - 10.0
        quit_targets = []

        async def fake_serve_sh(_view, *argv):
            quit_targets.append(argv)
            # First quit cancels drain of 721 concurrently.
            f2.draining.pop("721", None)
            return 0, "ok"

        saved = gateway.run_serve_sh
        gateway.run_serve_sh = fake_serve_sh
        try:
            with mock.patch.object(sup_mod.time, "time", return_value=now):
                asyncio.run(gateway.supervise(f2))
        finally:
            gateway.run_serve_sh = saved
        self.assertEqual(1, len(quit_targets))
        self.assertIn("720", quit_targets[0][1])

    def test_round3_cancel_fence_stale_retire_and_serve_sh_hardening(self):
        """Regression tests for Round 3 review fixes (P1-1..P1-3, P2-1..P2-4)."""
        import fcntl
        import subprocess
        from unittest import mock

        import gateway.supervisor as sup_mod

        now = time.time()

        # P1-1: Cross-run_dir replacement right before _acquire_cancel_fence must
        # NOT scancel the replacement run B.
        f1 = self.fleet()
        old_dir = os.path.join(self.tmp, "r3_old")
        new_dir = os.path.join(self.tmp, "r3_new")
        os.makedirs(os.path.join(old_dir, "control"), exist_ok=True)
        os.makedirs(os.path.join(new_dir, "control"), exist_ok=True)
        failed_state = "stopped; allocation retained"
        for fname, val in [("run_id", "run-A"), ("attempt", "1"), ("state", failed_state)]:
            with open(os.path.join(old_dir, "control", fname), "w") as handle:
                handle.write(f"{val}\n")
        self.register(
            self.fleet_dir,
            "810",
            run_dir=old_dir,
            run_id="run-A",
            state=failed_state,
            attempt=1,
            heartbeat_age=0.0,
        )
        f1.discover()
        f1.pending = ("810", now - 60.0)
        real_acquire = sup_mod._acquire_cancel_fence

        def swap_before_fence(*args, **kwargs):
            self.register(
                self.fleet_dir,
                "810",
                run_dir=new_dir,
                run_id="run-B",
                state="running attempt 1",
                attempt=1,
                heartbeat_age=0.0,
            )
            return real_acquire(*args, **kwargs)

        with (
            mock.patch.object(sup_mod, "_acquire_cancel_fence", side_effect=swap_before_fence),
            mock.patch.object(
                sup_mod, "run_serve_sh", new=mock.AsyncMock(return_value=(1, "failed"))
            ),
            mock.patch.object(
                sup_mod, "run_slurm_command", new=mock.AsyncMock(return_value=(0, ""))
            ) as mock_scancel,
        ):
            asyncio.run(sup_mod.supervise_pending(f1, now))
        self.assertEqual(0, mock_scancel.await_count)
        self.assertIsNotNone(f1.pending)

        # P1-2: A stale retired predecessor record on disk must NOT keep an
        # expired, unhealthy replacement backend pinned in fleet.backends forever.
        f2 = self.fleet()
        self.register(
            self.fleet_dir,
            "811",
            run_dir=old_dir,
            run_id="run-A",
            state="running attempt 1",
            attempt=1,
            heartbeat_age=0.0,
        )
        f2.discover()
        self.register(
            self.fleet_dir,
            "811",
            run_dir=new_dir,
            run_id="run-B",
            state="running attempt 1",
            attempt=1,
            heartbeat_age=0.0,
        )
        f2.discover()
        self.assertEqual("run-B", f2.backends["811"].run_id)
        f2.backends["811"].healthy = False
        f2.backends["811"].heartbeat = now - 999.0
        f2.pending = ("811", now - 999.0)
        # Re-write retired run-A on disk; discover() must drop expired unhealthy B.
        self.register(
            self.fleet_dir,
            "811",
            run_dir=old_dir,
            run_id="run-A",
            state="running attempt 1",
            attempt=1,
            heartbeat_age=0.0,
        )
        f2.discover()
        self.assertNotIn("811", f2.backends)
        with mock.patch.object(
            sup_mod, "slurm_job_status", new=mock.AsyncMock(return_value=("GONE", ""))
        ) as mock_status:
            asyncio.run(sup_mod.supervise_pending(f2, now))
        self.assertEqual(1, mock_status.await_count)
        self.assertIsNone(f2.pending)

        # P1-3 & P2-1: serve.sh start_attempt must fail closed when flock fails,
        # and process_start_restart_markers must reject a 4th line with no trailing newline.
        serve_sh = os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "..",
                "..",
                "..",
                "examples",
                "serve",
                "large_scale_serving",
                "slurm",
                "serve.sh",
            )
        )
        run_dir_sh = os.path.join(self.tmp, "r3_serve_sh")
        ctrl_sh = os.path.join(run_dir_sh, "control")
        os.makedirs(ctrl_sh, exist_ok=True)
        fake_bin = os.path.join(self.tmp, "r3_fake_bin")
        os.makedirs(fake_bin, exist_ok=True)
        flock_called = os.path.join(self.tmp, "r3_flock_called")
        fake_flock = os.path.join(fake_bin, "flock")
        with open(fake_flock, "w") as handle:
            handle.write(f"#!/usr/bin/env bash\ntouch {flock_called!r}\nexit 1\n")
        os.chmod(fake_flock, 0o755)
        launched_flag = os.path.join(self.tmp, "r3_launched")
        fake_script = os.path.join(self.tmp, "r3_fake_serve.sh")
        with open(fake_script, "w") as handle:
            handle.write(f"#!/usr/bin/env bash\ntouch {launched_flag!r}\n")
        os.chmod(fake_script, 0o755)
        cfg_server = os.path.join(self.tmp, "r3_server.yaml")
        with open(cfg_server, "w") as handle:
            handle.write("model: test\n")

        p13_cmd = (
            f"set -euo pipefail; "
            f'eval "$(sed -n \'/^start_attempt()/,/^}}/p\' "{serve_sh}")"; '
            f'RUN_DIR="{run_dir_sh}"; CONTROL_DIR="{ctrl_sh}"; '
            f'SCRIPT_PATH="{fake_script}"; ARG_YAML="/dev/null"; '
            f'CFG_DISAGG="0"; CFG_SERVER_CONFIG="{cfg_server}"; '
            f'CFG_REPO_DIR="{run_dir_sh}"; CFG_MODEL_PATH="{run_dir_sh}"; '
            f"attempt=0; server_pid=''; "
            f"stop_server() {{ :; }}; provenance() {{ :; }}; write_fleet() {{ :; }}; "
            f'PATH="{fake_bin}:$PATH" start_attempt'
        )
        res_p13 = subprocess.run(
            ["bash", "-c", p13_cmd], capture_output=True, text=True, timeout=30
        )
        self.assertNotEqual(0, res_p13.returncode)
        self.assertTrue(os.path.exists(flock_called))
        self.assertFalse(os.path.exists(launched_flag))
        self.assertFalse(os.path.exists(os.path.join(ctrl_sh, "attempt")))

        # P2-1: 4th line without trailing newline must be rejected.
        ctrl_m = os.path.join(self.tmp, "r3_marker_ctrl")
        os.makedirs(ctrl_m, exist_ok=True)
        with open(os.path.join(ctrl_m, "run_id"), "w") as handle:
            handle.write("run-A\n")
        with open(os.path.join(ctrl_m, "attempt"), "w") as handle:
            handle.write("2\n")
        with open(os.path.join(ctrl_m, "state"), "w") as handle:
            handle.write("stopped; allocation retained\n")
        with open(os.path.join(ctrl_m, "restart"), "w") as handle:
            handle.write("run-A\n2\nstopped; allocation retained\njunk")
        p21_cmd = (
            f"set -euo pipefail; "
            f'eval "$(sed -n \'/^process_start_restart_markers()/,/^}}/p\' "{serve_sh}")"; '
            f'CONTROL_DIR="{ctrl_m}"; RUN_ID="run-A"; '
            f"start_attempt() {{ echo STARTED; }}; "
            f"process_start_restart_markers"
        )
        res_p21 = subprocess.run(
            ["bash", "-c", p21_cmd], capture_output=True, text=True, timeout=30
        )
        self.assertEqual(0, res_p21.returncode, res_p21.stderr)
        self.assertNotIn("STARTED", res_p21.stdout)

        # P2-2: Coroutine cancellation while _acquire_cancel_fence is running in
        # a worker thread must NOT leak .quit.lock or .json.lock.
        f3 = self.fleet()
        d3 = os.path.join(self.tmp, "r3_cancel_coro")
        c3 = os.path.join(d3, "control")
        os.makedirs(c3, exist_ok=True)
        for fname, val in [("run_id", "run-C"), ("attempt", "1"), ("state", failed_state)]:
            with open(os.path.join(c3, fname), "w") as handle:
                handle.write(f"{val}\n")
        self.register(
            self.fleet_dir,
            "812",
            run_dir=d3,
            run_id="run-C",
            state=failed_state,
            attempt=1,
            heartbeat_age=0.0,
        )
        f3.discover()
        f3.pending = ("812", now - 60.0)
        entered = threading.Event()
        release_worker = threading.Event()

        def slow_acquire(*args, **kwargs):
            # Acquire real locks BEFORE waiting so cancellation + event-loop close
            # occur while the worker thread still holds the fence.
            res = real_acquire(*args, **kwargs)
            self.assertIsNotNone(res)
            entered.set()
            release_worker.wait(timeout=5.0)
            return res

        async def run_and_cancel():
            with (
                mock.patch.object(sup_mod, "_acquire_cancel_fence", side_effect=slow_acquire),
                mock.patch.object(
                    sup_mod, "run_serve_sh", new=mock.AsyncMock(return_value=(1, "failed"))
                ),
                mock.patch.object(
                    sup_mod, "run_slurm_command", new=mock.AsyncMock(return_value=(0, ""))
                ),
            ):
                task = asyncio.create_task(sup_mod.supervise_pending(f3, now))
                deadline = time.monotonic() + 5.0
                while not entered.is_set() and time.monotonic() < deadline:
                    await asyncio.sleep(0.005)
                self.assertTrue(entered.is_set())
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task

        # Explicitly close the event loop BEFORE releasing the worker thread
        # (unlike asyncio.run(), loop.close() does NOT wait for default executor).
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(run_and_cancel())
        finally:
            loop.close()
        release_worker.set()
        # Wait for worker thread to release both locks via handoff_lock.
        deadline = time.monotonic() + 5.0
        for lock_file in (
            os.path.join(c3, ".quit.lock"),
            os.path.join(self.fleet_dir, "812.json.lock"),
        ):
            acquired = False
            while time.monotonic() < deadline:
                fd = os.open(lock_file, os.O_CREAT | os.O_RDWR, 0o600)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(fd, fcntl.LOCK_UN)
                    acquired = True
                    break
                except BlockingIOError:
                    time.sleep(0.01)
                finally:
                    os.close(fd)
            self.assertTrue(acquired, f"lock leaked: {lock_file}")

        # P2-3 & P2-4: os.replace failure when writing fenced quit keeps pending
        # for retry without calling restart again; once quit succeeds and backend
        # disappears + Slurm reports GONE, _prune_stopped_quitting cleans cancelled_runs.
        f4 = self.fleet()
        d4 = os.path.join(self.tmp, "r3_quit_retry")
        c4 = os.path.join(d4, "control")
        os.makedirs(c4, exist_ok=True)
        for fname, val in [("run_id", "run-D"), ("attempt", "1"), ("state", failed_state)]:
            with open(os.path.join(c4, fname), "w") as handle:
                handle.write(f"{val}\n")
        self.register(
            self.fleet_dir,
            "813",
            run_dir=d4,
            run_id="run-D",
            state=failed_state,
            attempt=1,
            heartbeat_age=0.0,
        )
        f4.discover()
        f4.pending = ("813", now - 60.0)
        with (
            mock.patch.object(
                sup_mod, "run_serve_sh", new=mock.AsyncMock(return_value=(1, "failed"))
            ) as mock_restart,
            mock.patch.object(
                sup_mod, "run_slurm_command", new=mock.AsyncMock(return_value=(0, ""))
            ) as mock_scancel4,
            mock.patch.object(sup_mod.os, "replace", side_effect=OSError("EIO")),
        ):
            asyncio.run(sup_mod.supervise_pending(f4, now))
        self.assertEqual(1, mock_restart.await_count)
        self.assertEqual(1, mock_scancel4.await_count)
        self.assertIn("813", f4.cancelled_runs)
        self.assertIsNotNone(f4.pending)
        self.assertFalse(os.path.exists(os.path.join(c4, "quit")))

        # Next tick retries fenced quit WITHOUT calling restart or scancel again.
        with (
            mock.patch.object(
                sup_mod, "run_serve_sh", new=mock.AsyncMock(return_value=(1, "failed"))
            ) as mock_restart2,
            mock.patch.object(
                sup_mod, "run_slurm_command", new=mock.AsyncMock(return_value=(0, ""))
            ) as mock_scancel4b,
        ):
            asyncio.run(sup_mod.supervise_pending(f4, now))
        self.assertEqual(0, mock_restart2.await_count)
        self.assertEqual(0, mock_scancel4b.await_count)
        self.assertIsNone(f4.pending)
        self.assertTrue(os.path.exists(os.path.join(c4, "quit")))
        with open(os.path.join(c4, "quit")) as handle:
            self.assertEqual("run-D", handle.read().strip())

        # Backend disappears; _prune_stopped_quitting sees Slurm GONE and clears cancelled_runs.
        os.unlink(os.path.join(self.fleet_dir, "813.json"))
        f4.discover()
        self.assertNotIn("813", f4.backends)
        self.assertIn("813", f4.cancelled_runs)
        with mock.patch.object(
            sup_mod, "slurm_job_status", new=mock.AsyncMock(return_value=("GONE", ""))
        ):
            asyncio.run(sup_mod._prune_stopped_quitting(f4, now))
        self.assertNotIn("813", f4.cancelled_runs)

        # Round 4 P1: Unregistered scancel path acquires <reg_path>.lock; if
        # a writer currently holds it (publishing registration), scancel defers.
        f5 = self.fleet()
        f5.pending = ("814", now - 999.0)
        f5.seen_running.add("814")
        lock_814 = os.open(
            os.path.join(self.fleet_dir, "814.json.lock"), os.O_CREAT | os.O_RDWR, 0o600
        )
        try:
            fcntl.flock(lock_814, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with (
                mock.patch.object(
                    sup_mod, "slurm_job_status", new=mock.AsyncMock(return_value=("RUNNING", ""))
                ),
                mock.patch.object(
                    sup_mod, "run_slurm_command", new=mock.AsyncMock(return_value=(0, ""))
                ) as mock_scancel5,
            ):
                asyncio.run(sup_mod.supervise_pending(f5, now))
            self.assertEqual(0, mock_scancel5.await_count)
            self.assertEqual(("814", now - 999.0), f5.pending)
        finally:
            fcntl.flock(lock_814, fcntl.LOCK_UN)
            os.close(lock_814)

        # Round 4 P2: Even if discovery temporarily removed backend after a
        # failed quit write, next supervise_pending still retries fenced quit
        # instead of calling scancel again.
        f6 = self.fleet()
        d6 = os.path.join(self.tmp, "r4_absent_retry")
        c6 = os.path.join(d6, "control")
        os.makedirs(c6, exist_ok=True)
        with open(os.path.join(c6, "run_id"), "w") as handle:
            handle.write("run-E\n")
        f6.pending = ("815", now - 999.0)
        f6.seen_running.add("815")
        f6.cancelled_runs["815"] = (d6, now + 3600.0, "run-E")
        with (
            mock.patch.object(
                sup_mod, "slurm_job_status", new=mock.AsyncMock(return_value=("RUNNING", ""))
            ),
            mock.patch.object(
                sup_mod, "run_slurm_command", new=mock.AsyncMock(return_value=(0, ""))
            ) as mock_scancel6,
        ):
            asyncio.run(sup_mod.supervise_pending(f6, now))
        self.assertEqual(0, mock_scancel6.await_count)
        self.assertIsNone(f6.pending)
        self.assertTrue(os.path.exists(os.path.join(c6, "quit")))

        # Round 4 P2: recover_lost_backends must NOT pop a newer cancelled_runs
        # entry whose identity changed while slurm_job_status was awaiting.
        f7 = self.fleet("--fleet-config", self.glm_config)
        f7.args.recover_limit = 1
        f7.lost["816"] = ("/old", 0.0)
        f7.cancelled_runs["816"] = ("/old", 1.0, "run-old")
        f7.recovered["816"] = (2, 0.0)

        async def swap_cancelled_during_status(jid):
            f7.cancelled_runs[jid] = ("/new", 2.0, "run-new")
            return ("GONE", "")

        with mock.patch.object(
            sup_mod, "slurm_job_status", side_effect=swap_cancelled_during_status
        ):
            asyncio.run(sup_mod.recover_lost_backends(f7, now))
        self.assertEqual(("/new", 2.0, "run-new"), f7.cancelled_runs.get("816"))

        # Round 5 P1: Missing registration directory fails closed (defers scancel).
        f8 = self.fleet()
        missing_dir = os.path.join(self.tmp, "r5_missing_fleet_dir")
        f8.args.fleet_dir = missing_dir
        f8.pending = ("817", now - 999.0)
        f8.seen_running.add("817")
        with (
            mock.patch.object(
                sup_mod, "slurm_job_status", new=mock.AsyncMock(return_value=("RUNNING", ""))
            ),
            mock.patch.object(
                sup_mod, "run_slurm_command", new=mock.AsyncMock(return_value=(0, ""))
            ) as mock_scancel8,
        ):
            asyncio.run(sup_mod.supervise_pending(f8, now))
        self.assertEqual(0, mock_scancel8.await_count)
        self.assertEqual(("817", now - 999.0), f8.pending)

        # Round 5 P2: If replacement run arrives while _retry_fenced_cancel_quit
        # is in flight, supervise_pending must NOT clear the replacement's pending.
        f9 = self.fleet()
        d9_old = os.path.join(self.tmp, "r5_old")
        d9_new = os.path.join(self.tmp, "r5_new")
        os.makedirs(os.path.join(d9_old, "control"), exist_ok=True)
        os.makedirs(os.path.join(d9_new, "control"), exist_ok=True)
        f9.pending = ("818", now - 60.0)
        f9.cancelled_runs["818"] = (d9_old, now + 3600.0, "run-old")

        def replace_during_quit_retry(rdir, rid):
            self.register(
                self.fleet_dir,
                "818",
                run_dir=d9_new,
                run_id="run-new",
                state="running attempt 1",
                attempt=1,
                heartbeat_age=0.0,
            )
            f9.discover()
            return True

        with mock.patch.object(
            sup_mod, "_retry_fenced_cancel_quit", side_effect=replace_during_quit_retry
        ):
            asyncio.run(sup_mod.supervise_pending(f9, now))
        self.assertEqual(("818", now - 60.0), f9.pending)
        self.assertEqual("run-new", f9.backends["818"].run_id)

        # Round 6 coverage: Replacement arriving during the second await
        # (slurm_job_status when _retry_fenced_cancel_quit returns False) must
        # also NOT clear the replacement's pending.
        f9b = self.fleet()
        f9b.pending = ("819", now - 60.0)
        f9b.cancelled_runs["819"] = (d9_old, now + 3600.0, "run-old")

        async def replace_during_status(jid):
            f9b.cancelled_runs[jid] = (d9_new, now + 3600.0, "run-new")
            return ("GONE", "")

        with (
            mock.patch.object(sup_mod, "_retry_fenced_cancel_quit", return_value=False),
            mock.patch.object(sup_mod, "slurm_job_status", side_effect=replace_during_status),
        ):
            asyncio.run(sup_mod.supervise_pending(f9b, now))
        self.assertEqual(("819", now - 60.0), f9b.pending)
        self.assertEqual((d9_new, now + 3600.0, "run-new"), f9b.cancelled_runs.get("819"))

        # Round 6/7 P2: Non-ASCII Unicode digit attempt ("²") and overly long
        # ASCII digit strings (> Python int_max_str_digits) must return None
        # from _parse_attempt and never raise ValueError into supervisor sweeps.
        self.assertIsNone(sup_mod._parse_attempt("²"))
        self.assertIsNone(sup_mod._parse_attempt("١"))
        self.assertIsNone(sup_mod._parse_attempt("1" * 5000))
        f10 = self.fleet()
        self.register(
            self.fleet_dir,
            "820",
            run_dir="/run/820",
            run_id="run-820",
            state=failed_state,
            attempt=1,
            heartbeat_age=0.0,
        )
        f10.discover()
        # Overwrite on disk with non-ASCII digit attempt; supervise must not crash.
        self.register(
            self.fleet_dir,
            "820",
            run_dir="/run/820",
            run_id="run-820",
            state=failed_state,
            attempt="²",
            heartbeat_age=0.0,
        )
        f10.pending = ("820", now - 60.0)
        with (
            mock.patch.object(
                sup_mod, "run_serve_sh", new=mock.AsyncMock(return_value=(0, ""))
            ) as mock_restart10,
            mock.patch.object(
                sup_mod, "run_slurm_command", new=mock.AsyncMock(return_value=(0, ""))
            ) as mock_scancel10,
        ):
            asyncio.run(sup_mod.supervise_pending(f10, now))
        self.assertEqual(0, mock_restart10.await_count)
        self.assertEqual(0, mock_scancel10.await_count)

    def test_stopped_pool_skips_lost_backend_recovery(self):
        import gateway.supervisor as sup_mod

        now = time.time()

        # 1. stop_server followed by registration removal and supervise sweep must
        #    not invoke fleetctl up when the pool is explicitly stopped.
        f1 = self.fleet("--fleet-config", self.glm_config, "--recover-grace", "0")
        self.register(
            self.fleet_dir,
            "901",
            run_dir=os.path.join(self.tmp, "stopped_901_i00"),
            run_id="run-901",
            state="running attempt 1",
            attempt=1,
            heartbeat_age=0.0,
        )
        f1.discover()
        f1.elect()
        with mock.patch.object(sup_mod, "release_job", new=mock.AsyncMock(return_value=True)):
            code, _ = asyncio.run(sup_mod.stop_server(f1))
        self.assertEqual(200, code)
        self.assertTrue(f1.stopped)
        # Registration vanishes after stop_server releases the job.
        os.remove(os.path.join(self.fleet_dir, "901.json"))
        f1.discover()
        self.assertNotIn("901", f1.lost)
        # Even if a lost record was already present, _supervise_pool must skip recovery.
        f1.lost["901"] = (os.path.join(self.tmp, "stopped_901_i00"), now - 3600.0)
        with (
            mock.patch.object(
                sup_mod, "slurm_job_status", new=mock.AsyncMock(return_value=("GONE", ""))
            ) as mock_status,
            mock.patch.object(
                sup_mod, "run_fleetctl", new=mock.AsyncMock(return_value=(0, "submitted"))
            ) as mock_fleetctl,
        ):
            asyncio.run(sup_mod._supervise_pool(f1))
        self.assertEqual(0, mock_status.await_count)
        self.assertEqual(0, mock_fleetctl.await_count)

        # 2. If stop_server sets fleet.stopped while slurm_job_status is awaiting,
        #    recover_lost_backends must recheck stopped before running fleetctl up.
        f2 = self.fleet("--fleet-config", self.glm_config, "--recover-grace", "0")
        f2.lost["902"] = (os.path.join(self.tmp, "race_902_i00"), now - 3600.0)

        async def stop_during_query(_jid):
            f2.stopped = True
            return ("GONE", "")

        with (
            mock.patch.object(sup_mod, "slurm_job_status", side_effect=stop_during_query),
            mock.patch.object(
                sup_mod, "run_fleetctl", new=mock.AsyncMock(return_value=(0, "submitted"))
            ) as mock_fleetctl2,
        ):
            asyncio.run(sup_mod.recover_lost_backends(f2, now))
        self.assertEqual(0, mock_fleetctl2.await_count)
        self.assertNotIn("902", f2.recovered)

        # 3. Unexpected loss (stopped == False) still triggers recovery as before.
        f3 = self.fleet("--fleet-config", self.glm_config, "--recover-grace", "0")
        f3.lost["903"] = (os.path.join(self.tmp, "unexp_903_i00"), now - 3600.0)
        with (
            mock.patch.object(
                sup_mod, "slurm_job_status", new=mock.AsyncMock(return_value=("GONE", ""))
            ),
            mock.patch.object(
                sup_mod, "run_fleetctl", new=mock.AsyncMock(return_value=(0, "submitted"))
            ) as mock_fleetctl3,
        ):
            asyncio.run(sup_mod.recover_lost_backends(f3, now))
        self.assertEqual(1, mock_fleetctl3.await_count)
        self.assertNotIn("903", f3.lost)

        # 4. Concurrent stop_server while recover_lost_backends is inside a persistent
        #    supervisor loop must wait for the in-flight submit AND its scancel (including
        #    partial-success rc=1 output), return promptly without hanging on the loop,
        #    and propagate scancel failures as HTTP 502 while retaining the job for retry.
        f4 = self.fleet("--fleet-config", self.glm_config, "--recover-grace", "0")
        f4.lost["904"] = (os.path.join(self.tmp, "inflight_904_i00"), now - 3600.0)

        async def _run_concurrent_recovery_stop():
            entered = asyncio.Event()
            release = asyncio.Event()
            scancel_started = asyncio.Event()
            scancel_release = asyncio.Event()
            cancelled = []
            scancel_rc = [1, 0]

            async def slow_fleetctl(_fleet, *args):
                self.assertEqual(("up",), args)
                entered.set()
                await release.wait()
                # Partial success: non-zero exit code after submitting one job.
                return 1, "submitted job 9904\nfailed on second instance"

            async def fake_slurm(*cmd):
                if cmd[0] == "scancel":
                    cancelled.append(cmd[1])
                    scancel_started.set()
                    await scancel_release.wait()
                    rc = scancel_rc.pop(0) if scancel_rc else 0
                    return rc, "" if rc == 0 else "slurmctld temporarily unavailable"
                return 0, ""

            async def persistent_loop():
                await sup_mod.recover_lost_backends(f4, now)
                while True:
                    await asyncio.sleep(60)

            with (
                mock.patch.object(
                    sup_mod, "slurm_job_status", new=mock.AsyncMock(return_value=("GONE", ""))
                ),
                mock.patch.object(sup_mod, "run_fleetctl", side_effect=slow_fleetctl),
                mock.patch.object(sup_mod, "run_slurm_command", side_effect=fake_slurm),
            ):
                loop_task = asyncio.create_task(persistent_loop())
                try:
                    await asyncio.wait_for(entered.wait(), timeout=2.0)
                    stop_task = asyncio.create_task(sup_mod.stop_server(f4))
                    await asyncio.sleep(0)
                    self.assertTrue(f4.stopped)
                    self.assertFalse(stop_task.done())
                    release.set()
                    await asyncio.wait_for(scancel_started.wait(), timeout=2.0)
                    await asyncio.sleep(0)
                    # stop_server must NOT return before scancel finishes.
                    self.assertFalse(stop_task.done())
                    scancel_release.set()
                    # Must return promptly even though persistent_loop is still running.
                    code4, body4 = await asyncio.wait_for(stop_task, timeout=2.0)
                    self.assertEqual(502, code4)
                    self.assertEqual(["9904"], body4["failed"])
                    # Retry stop_server now that scancel succeeds -> HTTP 200 and cleans up.
                    code4b, body4b = await asyncio.wait_for(sup_mod.stop_server(f4), timeout=2.0)
                finally:
                    loop_task.cancel()
                    try:
                        await loop_task
                    except asyncio.CancelledError:
                        pass
            return code4b, body4b, cancelled

        code4b, body4b, cancelled4 = asyncio.run(_run_concurrent_recovery_stop())
        self.assertEqual(200, code4b)
        self.assertEqual(["9904"], body4b["released"])
        self.assertEqual(["9904", "9904"], cancelled4)

        # 4b. A recovery job that finished submitting before stop_server (not yet registered)
        #     must still be cancelled by stop_server, and a relay_jobs cancellation failure
        #     must remain persisted/tracked until a retry succeeds.
        f4r = self.fleet("--fleet-config", self.glm_config, "--recover-grace", "0")
        f4r.lost["9040"] = (os.path.join(self.tmp, "unreg_9040_i00"), now - 3600.0)
        f4r.relay_jobs["i01"] = ("9905", now)
        scancel_attempts = []
        fail_first = {"9905"}

        async def fake_slurm_retry(*cmd):
            if cmd[0] == "scancel":
                jid = cmd[1]
                scancel_attempts.append(jid)
                if jid in fail_first:
                    fail_first.remove(jid)
                    return 1, "transient slurm error"
                return 0, ""
            return 0, ""

        with (
            mock.patch.object(
                sup_mod, "slurm_job_status", new=mock.AsyncMock(return_value=("GONE", ""))
            ),
            mock.patch.object(
                sup_mod, "run_fleetctl", new=mock.AsyncMock(return_value=(0, "submitted job 99040"))
            ),
            mock.patch.object(sup_mod, "run_slurm_command", side_effect=fake_slurm_retry),
        ):
            asyncio.run(sup_mod.recover_lost_backends(f4r, now))
            self.assertIn("99040", f4r.recovery_jobs)
            c1, b1 = asyncio.run(sup_mod.stop_server(f4r))
            self.assertEqual(502, c1)
            self.assertIn("99040", b1["released"])
            self.assertEqual(["9905"], b1["failed"])
            self.assertIn("i01", f4r.relay_jobs)
            c2, b2 = asyncio.run(sup_mod.stop_server(f4r))
            self.assertEqual(200, c2)
            self.assertEqual(["9905"], b2["released"])
            self.assertNotIn("i01", f4r.relay_jobs)

        # 4c. Failed submit_successor during concurrent stop must NOT cancel an unrelated
        #     job returned by find_untracked_job().
        f4s = self.fleet("--yaml", self.glm_config)

        async def fail_submit_while_stopping(_fleet, *args):
            f4s.stopped = True
            return 1, "yaml parse error"

        with (
            mock.patch.object(sup_mod, "run_serve_sh", side_effect=fail_submit_while_stopping),
            mock.patch.object(
                sup_mod, "find_untracked_job", new=mock.AsyncMock(return_value="7777")
            ) as mock_untracked,
            mock.patch.object(
                sup_mod, "run_slurm_command", new=mock.AsyncMock(return_value=(0, ""))
            ) as mock_scancel_untracked,
        ):
            ok = asyncio.run(sup_mod.submit_successor(f4s, now, "relay"))
        self.assertFalse(ok)
        self.assertEqual(0, mock_untracked.await_count)
        self.assertEqual(0, mock_scancel_untracked.await_count)

        # 5. Stopped pool must not submit relay successors via relay_per_instance
        #    (neither on entry nor after stop_server flips mid-flight), and must
        #    skip single-lineage relay too.
        f5 = self.fleet(
            "--fleet-config",
            self.glm_config,
            "--relay-per-instance",
            "--lead-time",
            "600",
        )
        self.register(
            self.fleet_dir,
            "905",
            run_dir=os.path.join(self.tmp, "relay_905_i00"),
            run_id="run-905",
            state="running attempt 1",
            attempt=1,
            heartbeat_age=0.0,
        )
        f5.discover()
        f5.backends["905"].healthy = True
        f5.backends["905"].end_time = now + 60.0
        f5.stopped = True
        with (
            mock.patch.object(
                sup_mod, "slurm_preemption", new=mock.AsyncMock(return_value=None)
            ) as mock_preempt5,
            mock.patch.object(
                sup_mod, "run_fleetctl", new=mock.AsyncMock(return_value=(0, "submitted job 9905"))
            ) as mock_relay5,
        ):
            asyncio.run(sup_mod._supervise_pool(f5))
            asyncio.run(sup_mod.relay_per_instance(f5, now))
        self.assertEqual(0, mock_preempt5.await_count)
        self.assertEqual(0, mock_relay5.await_count)

        # Flip stopped while slurm_preemption is awaiting inside relay_per_instance.
        f5.stopped = False

        async def stop_during_preemption(_jid):
            f5.stopped = True
            return None

        with (
            mock.patch.object(sup_mod, "slurm_preemption", side_effect=stop_during_preemption),
            mock.patch.object(
                sup_mod, "run_fleetctl", new=mock.AsyncMock(return_value=(0, "submitted job 9906"))
            ) as mock_relay5b,
        ):
            asyncio.run(sup_mod.relay_per_instance(f5, now))
        self.assertEqual(0, mock_relay5b.await_count)

        # Single-lineage relay (explicit --yaml so no_relay is False) must also be skipped when stopped.
        f6 = self.fleet("--yaml", self.glm_config, "--lead-time", "600")
        self.assertFalse(f6.args.no_relay)
        self.register(
            self.fleet_dir,
            "906",
            run_dir=os.path.join(self.tmp, "single_906"),
            run_id="run-906",
            state="running attempt 1",
            attempt=1,
            heartbeat_age=0.0,
        )
        f6.discover()
        f6.backends["906"].healthy = True
        f6.backends["906"].end_time = now + 60.0
        f6.active = "906"
        f6.stopped = True
        with mock.patch.object(
            sup_mod, "submit_successor", new=mock.AsyncMock(return_value=True)
        ) as mock_submit6:
            asyncio.run(sup_mod._supervise_pool(f6))
        self.assertEqual(0, mock_submit6.await_count)

        # 6. Cross-pool protection, cleanup exception resilience, handover persistence
        #    of recovery_jobs, and save_relay_jobs failure retry.
        f7 = self.fleet("--fleet-config", self.glm_config, k3_config=True)
        self.backend(f7, "44", K3)
        f7.relay_jobs["i00"] = ("44", now)
        f7.recovery_jobs["44"] = now
        cancelled7 = []

        async def track_release(_fl, jid, _rd):
            cancelled7.append(jid)
            return True

        with mock.patch.object(sup_mod, "release_job", side_effect=track_release):
            c7, _ = asyncio.run(sup_mod.stop_server(f7.lifecycle_view()))
        self.assertEqual(200, c7)
        self.assertEqual([], cancelled7)
        self.assertNotIn("i00", f7.relay_jobs)
        self.assertNotIn("44", f7.recovery_jobs)

        # Exception on first race-submitted job must still attempt second job and return 502.
        f8 = self.fleet("--fleet-config", self.glm_config, "--recover-grace", "0")
        f8.lost["801"] = (os.path.join(self.tmp, "exc_801_i00"), now - 3600.0)
        rel8 = []

        async def flaky_release(_fl, jid, _rd):
            rel8.append(jid)
            if jid == "8801":
                raise OSError("boom")
            return True

        async def two_job_up(_fl, *args):
            f8.stopped = True
            return 0, "submitted job 8801\nsubmitted job 8802"

        with (
            mock.patch.object(
                sup_mod, "slurm_job_status", new=mock.AsyncMock(return_value=("GONE", ""))
            ),
            mock.patch.object(sup_mod, "run_fleetctl", side_effect=two_job_up),
            mock.patch.object(sup_mod, "release_job", side_effect=flaky_release),
        ):
            asyncio.run(sup_mod.recover_lost_backends(f8, now))
        self.assertEqual(["8801", "8802"], rel8)
        self.assertIn("8801", f8.recovery_jobs)
        self.assertNotIn("8802", f8.recovery_jobs)

        # Handover save/load preserves recovery_jobs; failed save_relay_jobs returns 502 and retries.
        f9 = self.fleet("--fleet-config", self.glm_config)
        f9.recovery_jobs["9911"] = now
        self.assertTrue(asyncio.run(sup_mod.save_relay_jobs(f9)))
        f9_next = self.fleet("--fleet-config", self.glm_config)
        sup_mod.load_relay_jobs(f9_next, now=now)
        self.assertIn("9911", f9_next.recovery_jobs)

        f9_next.relay_jobs["i00"] = ("9912", now)
        save_results = [False, True]
        orig_save = sup_mod.save_relay_jobs

        async def flaky_save(fl):
            if save_results and not save_results.pop(0):
                return False
            return await orig_save(fl)

        with (
            mock.patch.object(sup_mod, "release_job", new=mock.AsyncMock(return_value=True)),
            mock.patch.object(sup_mod, "save_relay_jobs", side_effect=flaky_save),
        ):
            c9a, _ = asyncio.run(sup_mod.stop_server(f9_next))
            self.assertEqual(502, c9a)
            c9b, _ = asyncio.run(sup_mod.stop_server(f9_next))
            self.assertEqual(200, c9b)

        # Concurrent start_server during stop_server must serialize via _lifecycle_lock
        # and never adopt a pending job that stop_server is actively cancelling.
        f10 = self.fleet("--fleet-config", self.glm_config)
        f10.pending = ("9920", now)

        async def run_start_stop_race():
            rel_entered = asyncio.Event()
            rel_go = asyncio.Event()

            async def slow_release(_fl, _jid, _rd):
                rel_entered.set()
                await rel_go.wait()
                return True

            async def fake_submit(fl, submit_now, _label):
                fl.pending = ("9921", submit_now)
                return True

            with (
                mock.patch.object(sup_mod, "release_job", side_effect=slow_release),
                mock.patch.object(sup_mod, "submit_successor", side_effect=fake_submit),
            ):
                stop_t = asyncio.create_task(sup_mod.stop_server(f10))
                await asyncio.wait_for(rel_entered.wait(), timeout=2.0)
                start_t = asyncio.create_task(sup_mod.start_server(f10))
                await asyncio.sleep(0)
                self.assertFalse(start_t.done())
                rel_go.set()
                sc, _ = await asyncio.wait_for(stop_t, timeout=2.0)
                ac, abody = await asyncio.wait_for(start_t, timeout=2.0)
                return sc, ac, abody

        sc10, ac10, abody10 = asyncio.run(run_start_stop_race())
        self.assertEqual(200, sc10)
        self.assertEqual(200, ac10)
        self.assertEqual("submitted", abody10["action"])
        self.assertEqual("9921", abody10["job_id"])

    def test_stop_server_round3_lifecycle_invariants(self):
        """Regression tests for stop/start/handover lifecycle invariants.

        Covers cross-pool dynamic recheck, per-stop release dedup, failed-release
        preservation across rediscovery, stopped handover persistence,
        discovery-deletion handover flush, partial relay tracking, start exclusion
        of just-released backends, and lifecycle_gen invalidation across stop+start.
        """
        import gateway.supervisor as sup_mod
        from gateway.handover import Handover

        now = time.time()

        # P1-1: Job becoming owned by another pool or manual mid-cleanup is skipped.
        for mode in ("cross-pool", "manual"):
            f = self.fleet("--fleet-config", self.glm_config, k3_config=True)
            f.stopped = True
            calls = []

            async def release_mid(_fl, jid, _rd):
                calls.append(jid)
                if jid == "1":
                    if mode == "cross-pool":
                        self.backend(f, "2", K3)
                    else:
                        self.backend(f, "2", gateway.DEFAULT_POOL).manual = True
                return True

            with mock.patch.object(sup_mod, "release_job", side_effect=release_mid):
                ok_ids, fail_ids = asyncio.run(
                    sup_mod._cancel_jobs_submitted_after_stop(
                        f.lifecycle_view(), "submitted job 1\nsubmitted job 2", mode
                    )
                )
            self.assertEqual(["1"], calls)
            self.assertEqual(["1"], ok_ids)
            self.assertEqual([], fail_ids)
            self.assertNotIn("2", f.recovery_jobs)

        # P1-2: Failed release cached within a single stop_server call (no contradictory
        #       released+failed, no double release) and supervise_pending skipped while stopped.
        f2 = self.fleet("--fleet-config", self.glm_config, "--recover-grace", "0")
        f2.lost["3"] = (os.path.join(self.tmp, "p1_2_3_i00"), now - 1000.0)

        async def run_dedup_fail():
            entered = asyncio.Event()
            resume = asyncio.Event()

            async def slow_up(_fl, *args):
                entered.set()
                await resume.wait()
                return 0, "submitted job 4"

            with (
                mock.patch.object(
                    sup_mod, "slurm_job_status", new=mock.AsyncMock(return_value=("GONE", ""))
                ),
                mock.patch.object(sup_mod, "run_fleetctl", side_effect=slow_up),
                mock.patch.object(sup_mod, "release_job", side_effect=[False, True]) as mock_rel,
            ):
                t = asyncio.create_task(sup_mod.recover_lost_backends(f2, now))
                await asyncio.wait_for(entered.wait(), timeout=2.0)
                f2.recovery_jobs["4"] = now
                stop_t = asyncio.create_task(sup_mod.stop_server(f2))
                await asyncio.sleep(0)
                resume.set()
                await t
                code, body = await asyncio.wait_for(stop_t, timeout=2.0)
                return code, body, mock_rel.await_count

        c2, b2, rel_calls2 = asyncio.run(run_dedup_fail())
        self.assertEqual(502, c2)
        self.assertEqual([], b2["released"])
        self.assertEqual(["4"], b2["failed"])
        self.assertEqual(1, rel_calls2)
        self.assertIn("4", f2.recovery_jobs)

        # P1-3: Failed release of registered backend survives rediscovery + heartbeat expiry.
        f3 = self.fleet("--fleet-config", self.glm_config)
        reg3 = self.register(self.fleet_dir, "500")
        f3.discover()
        with mock.patch.object(sup_mod, "release_job", new=mock.AsyncMock(return_value=False)):
            c3a, b3a = asyncio.run(sup_mod.stop_server(f3))
        self.assertEqual(502, c3a)
        self.assertEqual(["500"], b3a["failed"])
        os.unlink(reg3)
        f3.discover()
        reg3b = self.register(self.fleet_dir, "500")
        f3.discover()
        self.assertIn("500", f3.recovery_jobs)
        os.unlink(reg3b)
        f3.discover()
        with mock.patch.object(
            sup_mod, "release_job", new=mock.AsyncMock(return_value=True)
        ) as rel3b:
            c3b, b3b = asyncio.run(sup_mod.stop_server(f3))
        self.assertEqual(200, c3b)
        self.assertEqual(["500"], b3b["released"])
        self.assertEqual(1, rel3b.await_count)

        # P1-4: Stopped state persists across hot handover so successor does not auto-recover.
        f4 = self.fleet("--fleet-config", self.glm_config, "--recover-grace", "0")
        reg4 = self.register(self.fleet_dir, "601")
        f4.discover()
        with mock.patch.object(sup_mod, "release_job", new=mock.AsyncMock(return_value=True)):
            c4, _ = asyncio.run(sup_mod.stop_server(f4))
        self.assertEqual(200, c4)
        self.assertTrue(asyncio.run(Handover(f4)._flush_relay_jobs()))
        f4_next = self.fleet("--fleet-config", self.glm_config, "--recover-grace", "0")
        f4_next.discover()
        sup_mod.load_relay_jobs(f4_next, now=now)
        self.assertTrue(f4_next.stopped)
        os.unlink(reg4)
        f4_next.discover()
        with (
            mock.patch.object(
                sup_mod, "slurm_job_status", new=mock.AsyncMock(return_value=("GONE", ""))
            ),
            mock.patch.object(
                sup_mod, "run_fleetctl", new=mock.AsyncMock(return_value=(0, "submitted job 602"))
            ) as mock_up4,
        ):
            asyncio.run(sup_mod.supervise(f4_next))
        self.assertEqual(0, mock_up4.await_count)

        # P2-6: Unhealthy discovery retains recovery_jobs (so a heartbeat lapse before
        # health cannot lose it), and healthy elect() clears it + handover flush overwrites disk.
        f6 = self.fleet("--fleet-config", self.glm_config)
        f6.recovery_jobs["700"] = now
        self.assertTrue(asyncio.run(sup_mod.save_relay_jobs(f6)))
        reg6 = self.register(self.fleet_dir, "700")
        f6.discover()
        self.assertIn("700", f6.recovery_jobs)
        f6.backends["700"].healthy = True
        f6.elect()
        self.assertNotIn("700", f6.recovery_jobs)
        os.unlink(reg6)
        f6.discover()
        self.assertTrue(asyncio.run(Handover(f6)._flush_relay_jobs()))
        f6_next = self.fleet("--fleet-config", self.glm_config)
        sup_mod.load_relay_jobs(f6_next, now=now)
        self.assertNotIn("700", f6_next.recovery_jobs)

        # P2-7: Partial-success relay_per_instance (rc != 0 with job ID) populates relay_jobs[label].
        f7 = self.fleet(
            "--fleet-config", self.glm_config, "--relay-per-instance", "--min-submit-interval", "0"
        )
        b7 = self.backend(f7, "710", gateway.DEFAULT_POOL)
        b7.run_dir = os.path.join(self.tmp, "p2_7_710_i00")
        b7.healthy = True
        b7.end_time = now + 60.0
        with (
            mock.patch.object(sup_mod, "slurm_preemption", new=mock.AsyncMock(return_value=None)),
            mock.patch.object(
                sup_mod, "run_fleetctl", new=mock.AsyncMock(return_value=(1, "submitted job 711"))
            ) as mock_up7,
            mock.patch.object(
                sup_mod, "slurm_job_status", new=mock.AsyncMock(return_value=("PENDING", ""))
            ) as mock_st7,
        ):
            asyncio.run(sup_mod.relay_per_instance(f7, now))
            asyncio.run(sup_mod.relay_per_instance(f7, now + 10.0))
        self.assertEqual("711", f7.relay_jobs["i00"][0])
        self.assertEqual(1, mock_up7.await_count)
        self.assertEqual(1, mock_st7.await_count)

        # P2-8: start_server after stop_server does not adopt a just-released lingering backend.
        f8 = self.fleet("--fleet-config", self.glm_config)
        self.backend(f8, "804", gateway.DEFAULT_POOL)
        with (
            mock.patch.object(sup_mod, "release_job", new=mock.AsyncMock(return_value=True)),
            mock.patch.object(
                sup_mod,
                "run_serve_sh",
                new=mock.AsyncMock(return_value=(0, "Submitted batch job 805")),
            ),
        ):
            c8_stop, b8_stop = asyncio.run(sup_mod.stop_server(f8))
            c8_start, b8_start = asyncio.run(sup_mod.start_server(f8))
        self.assertEqual(200, c8_stop)
        self.assertEqual(["804"], b8_stop["released"])
        self.assertEqual(200, c8_start)
        self.assertEqual("submitted", b8_start["action"])
        self.assertEqual("805", b8_start["job_id"])

        # P2-9: stop + immediate start invalidates pre-stop recovery via _lifecycle_gen.
        f9 = self.fleet("--fleet-config", self.glm_config, "--recover-grace", "0")
        f9.lost["901"] = (os.path.join(self.tmp, "p2_9_901_i00"), now - 1000.0)

        async def run_gen_invalidation():
            status_entered = asyncio.Event()
            status_go = asyncio.Event()

            async def slow_status(_jid):
                status_entered.set()
                await status_go.wait()
                return ("GONE", "")

            with (
                mock.patch.object(sup_mod, "slurm_job_status", side_effect=slow_status),
                mock.patch.object(
                    sup_mod,
                    "run_fleetctl",
                    new=mock.AsyncMock(return_value=(0, "submitted job 902")),
                ) as mock_up9,
                mock.patch.object(
                    sup_mod,
                    "run_serve_sh",
                    new=mock.AsyncMock(return_value=(0, "Submitted batch job 903")),
                ),
            ):
                rec_t = asyncio.create_task(sup_mod.recover_lost_backends(f9, now))
                await asyncio.wait_for(status_entered.wait(), timeout=2.0)
                await sup_mod.stop_server(f9)
                c_start, b_start = await sup_mod.start_server(f9)
                status_go.set()
                await rec_t
                return c_start, b_start, mock_up9.await_count

        c9_start, b9_start, up9_calls = asyncio.run(run_gen_invalidation())
        self.assertEqual(200, c9_start)
        self.assertEqual("903", b9_start["job_id"])
        self.assertEqual(0, up9_calls)

    def test_stop_server_round4_isolation_and_persistence(self):
        """Regression tests for Round 4 isolation, concurrency, and persistence fixes."""
        import gateway.supervisor as sup_mod
        from gateway.handover import Handover

        now = time.time()

        # P1-1: relay_jobs.json stamped with fleet_dir is ignored by another deployment.
        f_a = self.fleet("--fleet-config", self.glm_config)
        f_a.stopped = True
        f_a.recovery_jobs["11"] = now
        self.assertTrue(asyncio.run(sup_mod.save_relay_jobs(f_a)))
        other_dir = os.path.join(self.tmp, "other_fleet")
        os.makedirs(other_dir, exist_ok=True)
        f_b = self.fleet("--fleet-dir", other_dir, "--fleet-config", self.glm_config)
        sup_mod.load_relay_jobs(f_b, now=now)
        self.assertFalse(f_b.stopped)
        self.assertEqual({}, f_b.recovery_jobs)

        # P1-2: release_job re-checks ownership before falling back from quit to scancel.
        f_q = self.fleet("--fleet-config", self.glm_config)
        b_q = self.backend(f_q, "21", gateway.DEFAULT_POOL)
        b_q.run_dir = os.path.join(self.tmp, "quit_21_i00")

        async def quit_fails_and_flips_manual(_fl, *_args):
            b_q.manual = True
            return 1, "quit failed"

        with (
            mock.patch.object(sup_mod, "run_serve_sh", side_effect=quit_fails_and_flips_manual),
            mock.patch.object(
                sup_mod, "run_slurm_command", new=mock.AsyncMock(return_value=(0, ""))
            ) as mock_sc,
        ):
            cq, bq = asyncio.run(sup_mod.stop_server(f_q))
        self.assertEqual(200, cq)
        self.assertEqual([], bq["released"])
        self.assertEqual(0, mock_sc.await_count)

        # P1-3 & P2-11: start_server blocks empty-fleet recovery while saving, and rolls back
        # stopped=True on save_relay_jobs failure.
        f_st = self.fleet("--yaml", self.glm_config, "--min-submit-interval", "0")
        f_st.ever_active = True
        f_st.stopped = True
        with mock.patch.object(sup_mod, "save_relay_jobs", new=mock.AsyncMock(return_value=False)):
            c_fail, b_fail = asyncio.run(sup_mod.start_server(f_st))
        self.assertEqual(503, c_fail)
        self.assertEqual("start_failed", b_fail["action"])
        self.assertTrue(f_st.stopped)

        # P1-4: Idempotent start_server must NOT cancel a normal in-flight successor submit.
        f_idem = self.fleet("--yaml", self.glm_config)
        self.backend(f_idem, "2", gateway.DEFAULT_POOL)

        async def run_idempotent_start():
            entered = asyncio.Event()
            go = asyncio.Event()

            async def slow_submit(_fl, *_args):
                entered.set()
                await go.wait()
                return 0, "Submitted batch job 3"

            with (
                mock.patch.object(sup_mod, "run_serve_sh", side_effect=slow_submit),
                mock.patch.object(
                    sup_mod, "run_slurm_command", new=mock.AsyncMock(return_value=(0, ""))
                ) as mock_scancel,
            ):
                t = asyncio.create_task(sup_mod.submit_successor(f_idem, now, "relay"))
                await asyncio.wait_for(entered.wait(), timeout=2.0)
                cs, bs = await sup_mod.start_server(f_idem)
                go.set()
                ok = await t
                return cs, bs, ok, mock_scancel.await_count

        cs, bs, ok_sub, sc_cnt = asyncio.run(run_idempotent_start())
        self.assertEqual(200, cs)
        self.assertEqual("adopted", bs["action"])
        self.assertTrue(ok_sub)
        self.assertEqual(0, sc_cnt)
        self.assertEqual("3", f_idem.pending[0])

        # P1-5: Stopped pool skips revive_dead_backends even when a backend failed release.
        f_rev = self.fleet("--fleet-config", self.glm_config, "--revive-limit", "3")
        b_rev = self.backend(f_rev, "31", gateway.DEFAULT_POOL)
        b_rev.healthy = False
        b_rev.state = "exited (allocation retained)"
        f_rev.stopped = True
        with mock.patch.object(
            sup_mod, "run_serve_sh", new=mock.AsyncMock(return_value=(0, ""))
        ) as mock_rev:
            asyncio.run(sup_mod._supervise_pool(f_rev))
        self.assertEqual(0, mock_rev.await_count)

        # P1-6, P2-8, P2-9, P2-10: pending, >6h failed_releases, full-load relay clear,
        # and _stop_released persist across handover.
        f_p = self.fleet("--yaml", self.glm_config)
        f_p.pending = ("120", now)
        f_p.relay_jobs["i00"] = ("121", now)
        self.assertTrue(asyncio.run(sup_mod.save_relay_jobs(f_p)))
        f_p2 = self.fleet("--yaml", self.glm_config)
        sup_mod.load_relay_jobs(f_p2, now=now)
        self.assertEqual("120", f_p2.pending[0])
        self.assertEqual("121", f_p2.relay_jobs["i00"][0])

        # Full load with cleared relay_jobs removes stale in-memory entry (P2-9).
        f_p.relay_jobs.clear()
        self.assertTrue(asyncio.run(sup_mod.save_relay_jobs(f_p)))
        sup_mod.load_relay_jobs(f_p2, now=now)
        self.assertEqual({}, f_p2.relay_jobs)

        # Failed release survives > 7h handover (P2-8), and _stop_released survives handover (P2-10).
        f_h = self.fleet("--fleet-config", self.glm_config)
        self.backend(f_h, "501", gateway.DEFAULT_POOL)
        self.backend(f_h, "502", gateway.DEFAULT_POOL)

        async def rel_mixed(_fl, jid, _rd):
            return jid == "501"

        with mock.patch.object(sup_mod, "release_job", side_effect=rel_mixed):
            ch, bh = asyncio.run(sup_mod.stop_server(f_h))
        self.assertEqual(502, ch)
        self.assertEqual(["501"], bh["released"])
        self.assertEqual(["502"], bh["failed"])
        self.assertTrue(asyncio.run(Handover(f_h)._flush_relay_jobs()))

        f_h_next = self.fleet("--fleet-config", self.glm_config)
        self.backend(f_h_next, "501", gateway.DEFAULT_POOL)
        sup_mod.load_relay_jobs(f_h_next, now=now + 7 * 3600.0)
        self.assertTrue(f_h_next.stopped)
        self.assertIn("502", f_h_next.recovery_jobs)
        # start_server on successor must not adopt lingering released backend 501
        # once failed-release job 502 is confirmed gone in Slurm.
        with (
            mock.patch.object(
                sup_mod, "slurm_job_status", new=mock.AsyncMock(return_value=("GONE", ""))
            ),
            mock.patch.object(
                sup_mod,
                "run_serve_sh",
                new=mock.AsyncMock(return_value=(0, "Submitted batch job 503")),
            ),
        ):
            cs_h, bs_h = asyncio.run(sup_mod.start_server(f_h_next))
        self.assertEqual(200, cs_h)
        self.assertEqual("submitted", bs_h["action"])
        self.assertEqual("503", bs_h["job_id"])

        # Round 5: legacy ledger without fleet_dir does not scancel unverified job IDs,
        # and two deployments sharing users.txt preserve independent entries.
        legacy_path = sup_mod.relay_jobs_path(f_h.args)
        with open(legacy_path, "w") as fh:
            json.dump({"version": 1, "pools": {"default": {"i00": ["78", now]}}}, fh)
        f_leg = self.fleet("--fleet-config", self.glm_config)
        sup_mod.load_relay_jobs(f_leg, now=now)
        with mock.patch.object(sup_mod, "release_job", new=mock.AsyncMock(return_value=True)) as rl:
            c_leg, b_leg = asyncio.run(sup_mod.stop_server(f_leg))
        self.assertEqual(200, c_leg)
        self.assertEqual([], b_leg["released"])
        self.assertEqual(0, rl.await_count)

        dir_a = os.path.join(self.tmp, "deploy_a")
        dir_b = os.path.join(self.tmp, "deploy_b")
        os.makedirs(dir_a, exist_ok=True)
        os.makedirs(dir_b, exist_ok=True)
        fa = self.fleet("--fleet-config", self.glm_config)
        fb = self.fleet("--fleet-config", self.glm_config)
        fa.args.fleet_dir = dir_a
        fb.args.fleet_dir = dir_b
        fa.pending = ("801", now)
        fb.pending = ("802", now)
        self.assertTrue(asyncio.run(sup_mod.save_relay_jobs(fa)))
        self.assertTrue(asyncio.run(sup_mod.save_relay_jobs(fb)))
        fa_reload = self.fleet("--fleet-config", self.glm_config)
        fa_reload.args.fleet_dir = dir_a
        sup_mod.load_relay_jobs(fa_reload, now=now)
        self.assertEqual("801", fa_reload.pending[0])

        # Round 5: ownership transfer clears _failed_releases across handover.
        f_xfer = self.fleet("--fleet-config", self.glm_config)
        b_xfer = self.backend(f_xfer, "810", gateway.DEFAULT_POOL)
        with mock.patch.object(sup_mod, "release_job", new=mock.AsyncMock(return_value=False)):
            c_xf1, _ = asyncio.run(sup_mod.stop_server(f_xfer))
        self.assertEqual(502, c_xf1)
        b_xfer.manual = True
        with mock.patch.object(sup_mod, "release_job", new=mock.AsyncMock(return_value=True)) as rx:
            c_xf2, _ = asyncio.run(sup_mod.stop_server(f_xfer))
        self.assertEqual(200, c_xf2)
        self.assertEqual(0, rx.await_count)
        f_xfer_next = self.fleet("--fleet-config", self.glm_config)
        sup_mod.load_relay_jobs(f_xfer_next, now=now)
        self.assertNotIn("810", f_xfer_next.recovery_jobs)
        self.assertNotIn("810", sup_mod._failed_releases(f_xfer_next))

        # Round 5: reverse concurrency (_supervise_pool submits first, start_server waits/adopts).
        f_rev2 = self.fleet("--yaml", self.glm_config, "--min-submit-interval", "0")
        f_rev2.ever_active = True

        async def run_reverse_start():
            sub_started = asyncio.Event()
            sub_go = asyncio.Event()
            calls = []

            async def fake_sub(_fl, *args):
                calls.append(args[-1])
                if len(calls) == 1:
                    sub_started.set()
                    await sub_go.wait()
                return 0, f"Submitted batch job {900 + len(calls)}"

            with mock.patch.object(sup_mod, "run_serve_sh", side_effect=fake_sub):
                t_sup = asyncio.create_task(sup_mod._supervise_pool(f_rev2))
                await asyncio.wait_for(sub_started.wait(), timeout=2.0)
                t_start = asyncio.create_task(sup_mod.start_server(f_rev2))
                await asyncio.sleep(0)
                sub_go.set()
                await t_sup
                return calls, await t_start

        rev_calls, (rev_code, rev_body) = asyncio.run(run_reverse_start())
        self.assertEqual(["recovery"], rev_calls)
        self.assertEqual(200, rev_code)
        self.assertEqual("adopted", rev_body["action"])
        self.assertEqual("901", rev_body["job_id"])

        # Round 5: 7h pending survives handover and is cancelled on stop_server.
        f_p7 = self.fleet("--yaml", self.glm_config)
        f_p7.pending = ("920", now - 7 * 3600.0)
        self.assertTrue(asyncio.run(sup_mod.save_relay_jobs(f_p7)))
        f_p7_next = self.fleet("--yaml", self.glm_config)
        sup_mod.load_relay_jobs(f_p7_next, now=now)
        self.assertIsNotNone(f_p7_next.pending)
        self.assertEqual("920", f_p7_next.pending[0])
        with mock.patch.object(sup_mod, "release_job", new=mock.AsyncMock(return_value=True)) as r7:
            c_p7, b_p7 = asyncio.run(sup_mod.stop_server(f_p7_next))
        self.assertEqual(200, c_p7)
        self.assertEqual(["920"], b_p7["released"])
        self.assertEqual(1, r7.await_count)

        # Round 5: find_untracked_job excludes _stop_released jobs, and handover
        # lifecycle_refusal blocks during _takeover_loading.
        f_u = self.fleet("--yaml", self.glm_config)
        sup_mod._stop_released(f_u).add("950")
        with mock.patch.object(
            sup_mod, "run_slurm_command", new=mock.AsyncMock(return_value=(0, "950\n"))
        ):
            self.assertIsNone(asyncio.run(sup_mod.find_untracked_job(f_u)))
        f_u.supervisor_lock = types.SimpleNamespace(held=True, path="/tmp/lock")
        f_u._takeover_loading = True
        self.assertIsNotNone(Handover(f_u).lifecycle_refusal())
        f_u._takeover_loading = False
        self.assertIsNone(Handover(f_u).lifecycle_refusal())

        # Round 5: start_server returns submitted job_id even if pending cleared during save.
        f_clr = self.fleet("--yaml", self.glm_config)

        async def clear_pending_on_save(_fl):
            f_clr.pending = None
            return True

        with (
            mock.patch.object(
                sup_mod,
                "run_serve_sh",
                new=mock.AsyncMock(return_value=(0, "Submitted batch job 960")),
            ),
            mock.patch.object(sup_mod, "save_relay_jobs", side_effect=clear_pending_on_save),
        ):
            c_clr, b_clr = asyncio.run(sup_mod.start_server(f_clr))
        self.assertEqual(200, c_clr)
        self.assertEqual("submitted", b_clr["action"])
        self.assertEqual("960", b_clr["job_id"])

        # Round 6: legacy relay_jobs remain unverified after handover flush so stop
        # still does not blindly scancel them; cross-pool pending is rejected;
        # start_server adopts live recovery_jobs; pause_reclaims blocks post-await recovery.
        with open(legacy_path, "w") as fh:
            json.dump({"version": 1, "pools": {"default": {"i00": ["978", now]}}}, fh)
        f_leg2 = self.fleet("--fleet-config", self.glm_config)
        sup_mod.load_relay_jobs(f_leg2, now=now)
        self.assertTrue(asyncio.run(Handover(f_leg2)._flush_relay_jobs()))
        f_leg2_next = self.fleet("--fleet-config", self.glm_config)
        sup_mod.load_relay_jobs(f_leg2_next, now=now)
        with mock.patch.object(
            sup_mod, "release_job", new=mock.AsyncMock(return_value=True)
        ) as rl2:
            c_l2, b_l2 = asyncio.run(sup_mod.stop_server(f_leg2_next))
        self.assertEqual(200, c_l2)
        self.assertEqual([], b_l2["released"])
        self.assertEqual(0, rl2.await_count)

        # start_server adopts a live recovery job (PENDING), preserves a fresh GONE
        # job during visibility grace, and prunes GONE once past visibility grace.
        f_rec_adopt = self.fleet("--yaml", self.glm_config)
        f_rec_adopt.recovery_jobs["980"] = now
        with (
            mock.patch.object(
                sup_mod, "slurm_job_status", new=mock.AsyncMock(return_value=("PENDING", ""))
            ),
            mock.patch.object(
                sup_mod,
                "run_serve_sh",
                new=mock.AsyncMock(return_value=(0, "Submitted batch job 981")),
            ) as m_dup,
        ):
            c_ra, b_ra = asyncio.run(sup_mod.start_server(f_rec_adopt))
        self.assertEqual(200, c_ra)
        self.assertEqual("adopted", b_ra["action"])
        self.assertEqual("980", b_ra["job_id"])
        self.assertEqual(0, m_dup.await_count)
        with (
            mock.patch.object(
                sup_mod, "slurm_job_status", new=mock.AsyncMock(return_value=("GONE", ""))
            ),
            mock.patch.object(
                sup_mod,
                "run_serve_sh",
                new=mock.AsyncMock(return_value=(0, "Submitted batch job 981")),
            ) as m_grace,
        ):
            c_gr, b_gr = asyncio.run(sup_mod.start_server(f_rec_adopt))
        self.assertEqual(200, c_gr)
        self.assertEqual("adopted", b_gr["action"])
        self.assertEqual("980", b_gr["job_id"])
        self.assertIn("980", f_rec_adopt.recovery_jobs)
        self.assertEqual(0, m_grace.await_count)
        f_rec_adopt.recovery_jobs["980"] = now - sup_mod.PENDING_VISIBILITY_GRACE - 10.0
        with (
            mock.patch.object(
                sup_mod, "slurm_job_status", new=mock.AsyncMock(return_value=("GONE", ""))
            ),
            mock.patch.object(
                sup_mod,
                "run_serve_sh",
                new=mock.AsyncMock(return_value=(0, "Submitted batch job 981")),
            ) as m_sub_gone,
        ):
            c_rg, b_rg = asyncio.run(sup_mod.start_server(f_rec_adopt))
        self.assertEqual(200, c_rg)
        self.assertEqual("submitted", b_rg["action"])
        self.assertEqual("981", b_rg["job_id"])
        self.assertNotIn("980", f_rec_adopt.recovery_jobs)
        self.assertEqual(1, m_sub_gone.await_count)

        # Round 7 & 8: 7h recovery job survives handover; both Handover.start() and
        # lifecycle_refusal() refuse while _takeover_pending alone is True.
        f_r7 = self.fleet("--fleet-config", self.glm_config)
        f_r7.recovery_jobs["990"] = now - 7 * 3600.0
        self.assertTrue(asyncio.run(sup_mod.save_relay_jobs(f_r7)))
        f_r7_next = self.fleet("--fleet-config", self.glm_config)
        sup_mod.load_relay_jobs(f_r7_next, now=now)
        self.assertIn("990", f_r7_next.recovery_jobs)
        f_r7_next.supervisor_lock = types.SimpleNamespace(
            held=True, retired=False, path="/tmp/lock"
        )
        f_r7_next._takeover_loading = False
        f_r7_next._takeover_pending = True
        self.assertIsNotNone(Handover(f_r7_next).lifecycle_refusal())
        c_ho, b_ho = asyncio.run(Handover(f_r7_next).start())
        self.assertEqual(409, c_ho)
        self.assertEqual("not_supervisor", b_ho["status"])

        # Round 8 (Finding 1): fresh recovery job submitted in _supervise_pool must NOT
        # be pruned when Slurm transiently returns GONE in the same tick, so stop_server
        # still cancels it.
        f_vis = self.fleet("--fleet-config", self.glm_config, "--recover-grace", "0")
        f_vis.lost["1100"] = (os.path.join(self.tmp, "r8_1100_i00"), now - 1000.0)
        with (
            mock.patch.object(
                sup_mod, "slurm_job_status", new=mock.AsyncMock(return_value=("GONE", ""))
            ),
            mock.patch.object(
                sup_mod, "run_fleetctl", new=mock.AsyncMock(return_value=(0, "submitted job 1101"))
            ),
        ):
            asyncio.run(sup_mod._supervise_pool(f_vis))
        self.assertIn("1101", f_vis.recovery_jobs)
        with mock.patch.object(
            sup_mod, "release_job", new=mock.AsyncMock(return_value=True)
        ) as r_vis:
            c_vis, b_vis = asyncio.run(sup_mod.stop_server(f_vis))
        self.assertEqual(200, c_vis)
        self.assertEqual(["1101"], b_vis["released"])
        self.assertEqual(1, r_vis.await_count)

        # Round 8, 9 & 10: structurally invalid JSON (valid syntax, bad schema,
        # nested bad entry, JSON null, flag-like job ID, or overflowing integer
        # timestamp) must fail closed without raising and preserve the on-disk file.
        for bad_schema in (
            '{"deployments": [{"fleet_dir": "/other", "pools": {}, "stopped": ["default"]}]}',
            '{"version": 1, "pools": {}, "pending": {"default": ["123"]}}',
            '{"version": 1, "pools": {}, "recovery_jobs": {"default": {"-invalid": 1.0}}}',
            '{"version": 1, "pools": {}, "recovery_jobs": {"default": {"123": %s}}}'
            % ("1" + "0" * 400),
            "null",
        ):
            with open(legacy_path, "w") as fh:
                fh.write(bad_schema)
            f_bad = self.fleet("--fleet-config", self.glm_config)
            self.assertEqual(("error", None), sup_mod.read_relay_jobs_status(legacy_path))
            self.assertFalse(asyncio.run(sup_mod.save_relay_jobs(f_bad)))
            with open(legacy_path) as fh:
                self.assertEqual(bad_schema, fh.read())

        # Round 10 (Finding 1): legacy ledger without fleet_dir must NOT restore
        # pending, recovery_jobs, or failed_releases as scancellable handles.
        with open(legacy_path, "w") as fh:
            json.dump(
                {
                    "version": 1,
                    "pools": {"default": {"i00": ["1401", now]}},
                    "pending": {"default": ["1402", now]},
                    "recovery_jobs": {"default": {"1403": now}},
                    "failed_releases": {"default": ["1404"]},
                },
                fh,
            )
        f_leg_nc = self.fleet("--fleet-config", self.glm_config)
        sup_mod.load_relay_jobs(f_leg_nc, now=now)
        self.assertIsNone(f_leg_nc.pending)
        self.assertEqual({}, f_leg_nc.recovery_jobs)
        self.assertEqual(set(), sup_mod._failed_releases(f_leg_nc))
        with mock.patch.object(
            sup_mod, "run_slurm_command", new=mock.AsyncMock(return_value=(0, ""))
        ) as m_sc_leg:
            c_lnc, b_lnc = asyncio.run(sup_mod.stop_server(f_leg_nc))
        self.assertEqual(200, c_lnc)
        self.assertEqual([], b_lnc["released"])
        self.assertEqual(0, m_sc_leg.await_count)

        # Round 8 (Finding 3): cross-pool/manual jobs in relay_jobs, recovery_jobs,
        # failed_releases, and stop_released are filtered on load, mark state dirty,
        # and are never cancelled even if the other pool's registration later vanishes.
        f_xp = self.fleet("--fleet-config", self.glm_config)
        f_xp.relay_jobs["i01"] = ("1201", now)
        f_xp.recovery_jobs["1201"] = now
        sup_mod._failed_releases(f_xp).add("1201")
        sup_mod._stop_released(f_xp).add("1201")
        os.unlink(legacy_path)
        self.assertTrue(asyncio.run(sup_mod.save_relay_jobs(f_xp)))
        f_xp_next = self.fleet("--fleet-config", self.glm_config)
        b_other = self.backend(f_xp_next, "1201", "other")
        sup_mod.load_relay_jobs(f_xp_next, now=now)
        self.assertEqual({}, f_xp_next.relay_jobs)
        self.assertEqual({}, f_xp_next.recovery_jobs)
        self.assertNotIn("1201", sup_mod._failed_releases(f_xp_next))
        self.assertNotIn("1201", sup_mod._stop_released(f_xp_next))
        self.assertTrue(getattr(f_xp_next, "_relay_save_dirty", False))
        f_xp_next.backends.pop("1201", None)
        with mock.patch.object(
            sup_mod, "release_job", new=mock.AsyncMock(return_value=True)
        ) as r_xp:
            c_xp, b_xp = asyncio.run(sup_mod.stop_server(f_xp_next))
        self.assertEqual(200, c_xp)
        self.assertEqual([], b_xp["released"])
        self.assertEqual(0, r_xp.await_count)
        self.assertIsNotNone(b_other)

        # Round 8 (Finding 4): supervisor_loop takeover with invalid JSON root ([])
        # or exception during identity probing keeps _takeover_pending & _takeover_loading
        # True and skips supervise().
        async def run_one_takeover_tick(fleet_obj, probe_side_effect=None):
            import contextlib

            sup_calls = []

            async def fake_sup(_fl):
                sup_calls.append(1)

            async def stop_after_one(_delay):
                raise asyncio.CancelledError

            patches = [
                mock.patch.object(sup_mod, "supervise", side_effect=fake_sup),
                mock.patch.object(asyncio, "sleep", side_effect=stop_after_one),
            ]
            if probe_side_effect is not None:
                patches.append(
                    mock.patch.object(
                        sup_mod, "_probe_identities_batch", side_effect=probe_side_effect
                    )
                )
            with contextlib.ExitStack() as stack:
                for p in patches:
                    stack.enter_context(p)
                try:
                    await sup_mod.supervisor_loop(fleet_obj)
                except asyncio.CancelledError:
                    pass
            return sup_calls

        class _OneShotLock:
            def __init__(self):
                self.held = False
                self.retired = False
                self.path = "/tmp/lock"

            def acquire(self):
                self.held = True
                return True

        with open(legacy_path, "w") as fh:
            fh.write("[]")
        f_tk1 = self.fleet("--fleet-config", self.glm_config)
        f_tk1.supervisor_lock = _OneShotLock()
        self.assertEqual([], asyncio.run(run_one_takeover_tick(f_tk1)))
        self.assertTrue(getattr(f_tk1, "_takeover_pending", False))
        self.assertTrue(getattr(f_tk1, "_takeover_loading", False))

        with open(legacy_path, "w") as fh:
            json.dump(
                {"version": 1, "pools": {}, "quitting": {"default": {"1210": [now, now]}}}, fh
            )
        f_tk2 = self.fleet("--fleet-config", self.glm_config)
        f_tk2.supervisor_lock = _OneShotLock()
        f_tk2.quitting.add("1211")
        f_tk2._synced_quitting["1211"] = now
        self.assertEqual(
            [],
            asyncio.run(run_one_takeover_tick(f_tk2, probe_side_effect=RuntimeError("probe boom"))),
        )
        self.assertTrue(getattr(f_tk2, "_takeover_pending", False))
        self.assertTrue(getattr(f_tk2, "_takeover_loading", False))

        # Round 8 (Finding 5): backend registering during start_server's slurm_job_status
        # await is adopted instead of submitting a duplicate job.
        os.unlink(legacy_path)
        f_st_race = self.fleet("--yaml", self.glm_config)
        f_st_race.recovery_jobs["1301"] = now - sup_mod.PENDING_VISIBILITY_GRACE - 10.0

        async def status_and_register(_jid):
            self.backend(f_st_race, "1302", gateway.DEFAULT_POOL)
            return ("GONE", "")

        with (
            mock.patch.object(sup_mod, "slurm_job_status", side_effect=status_and_register),
            mock.patch.object(
                sup_mod,
                "run_serve_sh",
                new=mock.AsyncMock(return_value=(0, "Submitted batch job 1303")),
            ) as m_dup5,
        ):
            c_sr, b_sr = asyncio.run(sup_mod.start_server(f_st_race))
        self.assertEqual(200, c_sr)
        self.assertEqual("adopted", b_sr["action"])
        self.assertEqual("1302", b_sr["job_id"])
        self.assertEqual(0, m_dup5.await_count)

        # Round 8 & 9 (Finding 6 / auto-recovery): start_server AND _supervise_pool
        # respect a live verified relay_jobs entry instead of submitting an extra job.
        f_st_rel = self.fleet("--yaml", self.glm_config, "--min-submit-interval", "0")
        f_st_rel.ever_active = True
        f_st_rel.relay_jobs["i00"] = ("1310", now)
        with (
            mock.patch.object(
                sup_mod, "slurm_job_status", new=mock.AsyncMock(return_value=("PENDING", ""))
            ),
            mock.patch.object(
                sup_mod,
                "run_serve_sh",
                new=mock.AsyncMock(return_value=(0, "Submitted batch job 1311")),
            ) as m_dup6,
        ):
            c_rel, b_rel = asyncio.run(sup_mod.start_server(f_st_rel))
            asyncio.run(sup_mod._supervise_pool(f_st_rel))
        self.assertEqual(200, c_rel)
        self.assertEqual("adopted", b_rel["action"])
        self.assertEqual("1310", b_rel["job_id"])
        self.assertEqual(0, m_dup6.await_count)

        # Round 9 & 10: relay_per_instance honors PENDING_VISIBILITY_GRACE even
        # when an earlier await inside the sweep took longer than the grace window.
        f_rel_vis = self.fleet(
            "--fleet-config", self.glm_config, "--relay-per-instance", "--lead-time", "1800"
        )
        b_rv = self.backend(f_rel_vis, "1315", gateway.DEFAULT_POOL)
        b_rv.run_dir = os.path.join(self.tmp, "rv_1315_i00")
        b_rv.end_time = now + 300.0
        clock_rv = [now]

        async def slow_submit(_fl, *_args):
            clock_rv[0] += sup_mod.PENDING_VISIBILITY_GRACE + 15.0
            return 0, "submitted job 1316"

        with (
            mock.patch.object(sup_mod.time, "time", side_effect=lambda: clock_rv[0]),
            mock.patch.object(sup_mod, "slurm_preemption", new=mock.AsyncMock(return_value=None)),
            mock.patch.object(sup_mod, "run_fleetctl", side_effect=slow_submit),
        ):
            asyncio.run(sup_mod.relay_per_instance(f_rel_vis, now))
        self.assertIn("i00", f_rel_vis.relay_jobs)
        self.assertGreaterEqual(
            f_rel_vis.relay_jobs["i00"][1], now + sup_mod.PENDING_VISIBILITY_GRACE
        )
        with (
            mock.patch.object(sup_mod.time, "time", side_effect=lambda: clock_rv[0] + 1.0),
            mock.patch.object(
                sup_mod, "slurm_job_status", new=mock.AsyncMock(return_value=("GONE", ""))
            ),
            mock.patch.object(
                sup_mod, "run_fleetctl", new=mock.AsyncMock(return_value=(0, "submitted job 1317"))
            ) as m_rv_dup,
        ):
            asyncio.run(sup_mod.relay_per_instance(f_rel_vis, clock_rv[0] + 1.0))
        self.assertEqual(0, m_rv_dup.await_count)
        self.assertEqual("1316", f_rel_vis.relay_jobs["i00"][0])

        # Round 8 (Finding 7): verified relay job >6h old expires from relay_jobs dedup
        # across handover while keeping its cancel handle in recovery_jobs for stop_server.
        f_old_rel = self.fleet("--fleet-config", self.glm_config)
        f_old_rel.relay_jobs["i00"] = ("1320", now - 7 * 3600.0)
        self.assertTrue(asyncio.run(sup_mod.save_relay_jobs(f_old_rel)))
        f_old_next = self.fleet("--fleet-config", self.glm_config)
        sup_mod.load_relay_jobs(f_old_next, now=now)
        self.assertEqual({}, f_old_next.relay_jobs)
        self.assertIn("1320", f_old_next.recovery_jobs)
        with mock.patch.object(
            sup_mod, "release_job", new=mock.AsyncMock(return_value=True)
        ) as r_old:
            c_old, b_old = asyncio.run(sup_mod.stop_server(f_old_next))
        self.assertEqual(200, c_old)
        self.assertEqual(["1320"], b_old["released"])
        self.assertEqual(1, r_old.await_count)

        # pause_reclaims called while recover_lost_backends awaits slurm_job_status
        # must prevent fleetctl up from running afterwards.
        f_pr = self.fleet("--fleet-config", self.glm_config, "--recover-grace", "0")
        f_pr.lost["985"] = (os.path.join(self.tmp, "r6_985_i00"), now - 1000.0)

        async def pause_during_status(_jid):
            self.assertTrue(await sup_mod.pause_reclaims(f_pr))
            return ("GONE", "")

        with (
            mock.patch.object(sup_mod, "slurm_job_status", side_effect=pause_during_status),
            mock.patch.object(
                sup_mod, "run_fleetctl", new=mock.AsyncMock(return_value=(0, "submitted job 986"))
            ) as m_up_pr,
        ):
            asyncio.run(sup_mod.recover_lost_backends(f_pr, now))
        self.assertEqual(0, m_up_pr.await_count)

        # Round 11 (Finding 1): _supervise_pool refreshes `now` after slow pruning
        # awaits before calling submit_successor so visibility grace starts at submit.
        f_slow_pr = self.fleet("--yaml", self.glm_config)
        f_slow_pr.ever_active = True
        clock_sp = [now]
        f_slow_pr.recovery_jobs["1401"] = now - 300.0

        async def slow_prune_status(jid):
            if jid == "1401":
                clock_sp[0] += 75.0
            return ("GONE", "")

        with (
            mock.patch.object(sup_mod.time, "time", lambda: clock_sp[0]),
            mock.patch.object(sup_mod, "slurm_job_status", side_effect=slow_prune_status),
            mock.patch.object(
                sup_mod,
                "run_serve_sh",
                side_effect=[(0, "Submitted batch job 1402"), (0, "Submitted batch job 1403")],
            ) as m_sp_sub,
        ):
            asyncio.run(sup_mod._supervise_pool(f_slow_pr))
            self.assertEqual("1402", f_slow_pr.pending[0])
            self.assertLess(clock_sp[0] - f_slow_pr.pending[1], 1.0)
            clock_sp[0] += 1.0
            asyncio.run(sup_mod._supervise_pool(f_slow_pr))
        self.assertEqual(1, m_sp_sub.await_count)
        self.assertEqual("1402", f_slow_pr.pending[0])

        # Round 11 (Finding 2): squeue stderr warning lines before STATE|REASON must
        # not cause slurm_job_status/_job_terminated_in_slurm to drop live jobs.
        f_warn = self.fleet("--yaml", self.glm_config)
        f_warn.recovery_jobs["1404"] = now - 300.0
        with (
            mock.patch.object(
                sup_mod,
                "run_slurm_command",
                new=mock.AsyncMock(
                    return_value=(0, "Warning: connection message\nPENDING|Resources")
                ),
            ),
            mock.patch.object(
                sup_mod,
                "run_serve_sh",
                new=mock.AsyncMock(return_value=(0, "Submitted batch job 1405")),
            ) as m_warn_sub,
        ):
            c_w, b_w = asyncio.run(sup_mod.start_server(f_warn))
        self.assertEqual(200, c_w)
        self.assertEqual("adopted", b_w["action"])
        self.assertEqual("1404", b_w["job_id"])
        self.assertIn("1404", f_warn.recovery_jobs)
        self.assertEqual(0, m_warn_sub.await_count)
        # Unparsable squeue output (warning only) returns None and never prunes.
        with mock.patch.object(
            sup_mod,
            "run_slurm_command",
            new=mock.AsyncMock(return_value=(0, "Warning: transient daemon issue\n")),
        ):
            self.assertIsNone(asyncio.run(sup_mod.slurm_job_status("1404")))
        self.assertFalse(
            sup_mod._job_terminated_in_slurm(("UNKNOWN_GARBAGE", ""), now - 300.0, now)
        )

        # Round 11 (Finding 3): find_untracked_job ignores warning lines and only
        # adopts valid numeric Slurm job IDs; ledger writes reject invalid schemas.
        f_ad = self.fleet("--yaml", self.glm_config)
        with (
            mock.patch.object(
                sup_mod,
                "run_slurm_command",
                new=mock.AsyncMock(return_value=(0, "Warning: connection message\n1406\n")),
            ),
            mock.patch.object(
                sup_mod, "run_serve_sh", new=mock.AsyncMock(return_value=(1, "failed"))
            ),
        ):
            c_ad, b_ad = asyncio.run(sup_mod.start_server(f_ad))
        self.assertEqual(200, c_ad)
        self.assertEqual("1406", b_ad["job_id"])
        self.assertEqual(
            "ok", sup_mod.read_relay_jobs_status(sup_mod.relay_jobs_path(f_ad.args))[0]
        )
        self.assertTrue(asyncio.run(sup_mod.save_relay_jobs(f_ad)))
        with self.assertRaises(OSError):
            sup_mod.write_relay_jobs(
                sup_mod.relay_jobs_path(f_ad.args),
                {
                    "version": 1,
                    "fleet_dir": f_ad.args.fleet_dir,
                    "pending": {"default": ["Warning:", 1.0]},
                },
            )

        # Round 12 (Finding 1): start_server checks visibility grace BEFORE querying
        # Slurm so a slow squeue call crossing the 60s boundary does not drop a fresh job.
        for kind in ("recovery", "relay"):
            f_gr2 = self.fleet("--yaml", self.glm_config)
            clk2 = [now]
            if kind == "relay":
                f_gr2.relay_jobs["i00"] = ("1410", clk2[0] - 59.0)
            else:
                f_gr2.recovery_jobs["1410"] = clk2[0] - 59.0

            async def slow_gone(_jid, _clk=clk2):
                _clk[0] += 2.0
                return ("GONE", "")

            with (
                mock.patch.object(sup_mod.time, "time", lambda _clk=clk2: _clk[0]),
                mock.patch.object(sup_mod, "slurm_job_status", side_effect=slow_gone) as m_sq2,
                mock.patch.object(
                    sup_mod,
                    "run_serve_sh",
                    new=mock.AsyncMock(return_value=(0, "Submitted batch job 1411")),
                ) as m_sub2,
            ):
                c_g2, b_g2 = asyncio.run(sup_mod.start_server(f_gr2))
            self.assertEqual(200, c_g2)
            self.assertEqual("adopted", b_g2["action"])
            self.assertEqual("1410", b_g2["job_id"])
            self.assertEqual(0, m_sq2.await_count)
            self.assertEqual(0, m_sub2.await_count)

        # Round 12 (Finding 2): a failed-release job still PENDING in Slurm is adopted
        # by start_server instead of submitting a duplicate GPU allocation.
        f_fr = self.fleet("--yaml", self.glm_config)
        f_fr.recovery_jobs["1412"] = now - 300.0
        with mock.patch.object(sup_mod, "release_job", new=mock.AsyncMock(return_value=False)):
            c_st_fr, _ = asyncio.run(sup_mod.stop_server(f_fr))
        self.assertEqual(502, c_st_fr)
        self.assertIn("1412", sup_mod._failed_releases(f_fr))
        with (
            mock.patch.object(
                sup_mod,
                "slurm_job_status",
                new=mock.AsyncMock(return_value=("PENDING", "Resources")),
            ) as m_sq_fr,
            mock.patch.object(
                sup_mod,
                "run_serve_sh",
                new=mock.AsyncMock(return_value=(0, "Submitted batch job 1413")),
            ) as m_sub_fr,
        ):
            c_sr_fr, b_sr_fr = asyncio.run(sup_mod.start_server(f_fr))
        self.assertEqual(200, c_sr_fr)
        self.assertEqual("adopted", b_sr_fr["action"])
        self.assertEqual("1412", b_sr_fr["job_id"])
        self.assertEqual(1, m_sq_fr.await_count)
        self.assertEqual(0, m_sub_fr.await_count)
        self.assertNotIn("1412", sup_mod._failed_releases(f_fr))

        # Round 13 (Finding 1): start_server verifies failed-release pending jobs against
        # Slurm instead of blindly adopting a GONE pending job.
        f_fp = self.fleet("--yaml", self.glm_config)
        f_fp.pending = ("1414", now - 300.0)
        with mock.patch.object(sup_mod, "release_job", new=mock.AsyncMock(return_value=False)):
            c_st_fp, _ = asyncio.run(sup_mod.stop_server(f_fp))
        self.assertEqual(502, c_st_fp)
        with (
            mock.patch.object(
                sup_mod, "slurm_job_status", new=mock.AsyncMock(return_value=("GONE", ""))
            ) as m_sq_fp,
            mock.patch.object(
                sup_mod,
                "run_serve_sh",
                new=mock.AsyncMock(return_value=(0, "Submitted batch job 1415")),
            ) as m_sub_fp,
        ):
            c_sr_fp, b_sr_fp = asyncio.run(sup_mod.start_server(f_fp))
        self.assertEqual(200, c_sr_fp)
        self.assertEqual("submitted", b_sr_fp["action"])
        self.assertEqual("1415", b_sr_fp["job_id"])
        self.assertEqual(1, m_sq_fp.await_count)
        self.assertEqual(1, m_sub_fp.await_count)
        self.assertNotIn("1414", sup_mod._failed_releases(f_fp))

        # Round 13 (Finding 2): _supervise_pool and fleet.elect clear _failed_releases
        # for secondary live/healthy jobs so handover does not resurrect them.
        f_fr2 = self.fleet("--yaml", self.glm_config)
        f_fr2.recovery_jobs.update({"1416": now - 300.0, "1417": now - 300.0})
        with (
            mock.patch.object(sup_mod, "release_job", new=mock.AsyncMock(return_value=False)),
            mock.patch.object(
                sup_mod, "slurm_job_status", new=mock.AsyncMock(return_value=("PENDING", ""))
            ),
        ):
            asyncio.run(sup_mod.stop_server(f_fr2))
            asyncio.run(sup_mod.start_server(f_fr2))
            asyncio.run(sup_mod.supervise(f_fr2))
        self.assertEqual(set(), sup_mod._failed_releases(f_fr2))
        f_fr2.backends["1417"] = self.backend(f_fr2, "1417", gateway.DEFAULT_POOL)
        f_fr2.elect()
        self.assertTrue(asyncio.run(sup_mod.save_relay_jobs(f_fr2)))
        f_fr2_next = self.fleet("--yaml", self.glm_config)
        sup_mod.load_relay_jobs(f_fr2_next, now=now)
        self.assertNotIn("1417", f_fr2_next.recovery_jobs)
        self.assertEqual(set(), sup_mod._failed_releases(f_fr2_next))

        # Round 14 (Finding 1 & 2): failed-release pending job adopted within grace keeps
        # its _failed_releases marker so a post-grace start_server verifies Slurm; and
        # stop_server clears already-GONE jobs past visibility grace instead of 502 looping.
        f_r14 = self.fleet("--yaml", self.glm_config)
        f_r14.pending = ("1418", now)
        with (
            mock.patch.object(
                sup_mod,
                "run_slurm_command",
                new=mock.AsyncMock(return_value=(1, "Invalid job id specified")),
            ),
            mock.patch.object(
                sup_mod, "slurm_job_status", new=mock.AsyncMock(return_value=("GONE", ""))
            ) as m_sq_r14,
            mock.patch.object(
                sup_mod,
                "run_serve_sh",
                new=mock.AsyncMock(return_value=(0, "Submitted batch job 1419")),
            ),
        ):
            with mock.patch.object(sup_mod.time, "time", return_value=now):
                c_s1, _ = asyncio.run(sup_mod.stop_server(f_r14))
                self.assertEqual(502, c_s1)
                c_a1, b_a1 = asyncio.run(sup_mod.start_server(f_r14))
                self.assertEqual(200, c_a1)
                self.assertEqual("adopted", b_a1["action"])
                # Marker preserved while still inside visibility grace.
                self.assertIn("1418", sup_mod._failed_releases(f_r14))
            with mock.patch.object(sup_mod.time, "time", return_value=now + 90.0):
                # Past grace: stop_server confirms GONE and returns 200 instead of 502 loop.
                c_s2, b_s2 = asyncio.run(sup_mod.stop_server(f_r14))
                self.assertEqual(200, c_s2)
                self.assertEqual([], b_s2["failed"])
                self.assertIsNone(f_r14.pending)
                self.assertEqual({}, f_r14.recovery_jobs)
                self.assertGreaterEqual(m_sq_r14.await_count, 1)
        # Also verify post-grace start_server queries Slurm and replaces GONE pending job.
        f_r14b = self.fleet("--yaml", self.glm_config)
        f_r14b.pending = ("1420", now)
        with (
            mock.patch.object(
                sup_mod,
                "run_slurm_command",
                new=mock.AsyncMock(return_value=(1, "Invalid job id specified")),
            ),
            mock.patch.object(
                sup_mod, "slurm_job_status", new=mock.AsyncMock(return_value=("GONE", ""))
            ) as m_sq_r14b,
            mock.patch.object(
                sup_mod,
                "run_serve_sh",
                new=mock.AsyncMock(return_value=(0, "Submitted batch job 1421")),
            ),
        ):
            with mock.patch.object(sup_mod.time, "time", return_value=now):
                asyncio.run(sup_mod.stop_server(f_r14b))
                asyncio.run(sup_mod.start_server(f_r14b))
            with mock.patch.object(sup_mod.time, "time", return_value=now + 90.0):
                c_sr2, b_sr2 = asyncio.run(sup_mod.start_server(f_r14b))
                self.assertEqual(200, c_sr2)
                self.assertEqual("submitted", b_sr2["action"])
                self.assertEqual("1421", b_sr2["job_id"])
                self.assertEqual(1, m_sq_r14b.await_count)

        # Round 15 (Finding 1 & 2): unhealthy backend does not clear _failed_releases,
        # and _supervise_pool clears matching fleet.pending when pruning a GONE job.
        f_r15a = self.fleet("--yaml", self.glm_config)
        f_r15a.pending = ("1422", now)
        f_r15a.backends["1422"] = self.backend(f_r15a, "1422", gateway.DEFAULT_POOL, healthy=False)
        with mock.patch.object(sup_mod, "release_job", new=mock.AsyncMock(return_value=False)):
            asyncio.run(sup_mod.stop_server(f_r15a))
        asyncio.run(sup_mod.start_server(f_r15a))
        self.assertIn("1422", sup_mod._failed_releases(f_r15a))

        f_r15b = self.fleet("--yaml", self.glm_config)
        f_r15b.pending = ("1423", now)
        with (
            mock.patch.object(sup_mod, "release_job", new=mock.AsyncMock(return_value=False)),
            mock.patch.object(
                sup_mod,
                "slurm_job_status",
                new=mock.AsyncMock(side_effect=[None, ("GONE", ""), ("GONE", "")]),
            ),
            mock.patch.object(
                sup_mod,
                "run_serve_sh",
                new=mock.AsyncMock(return_value=(0, "Submitted batch job 1424")),
            ),
        ):
            with mock.patch.object(sup_mod.time, "time", return_value=now):
                asyncio.run(sup_mod.stop_server(f_r15b))
                asyncio.run(sup_mod.start_server(f_r15b))
            with mock.patch.object(sup_mod.time, "time", return_value=now + 90.0):
                asyncio.run(sup_mod._supervise_pool(f_r15b))
                self.assertIsNone(f_r15b.pending)
                c_r15b, b_r15b = asyncio.run(sup_mod.start_server(f_r15b))
                self.assertEqual(200, c_r15b)
                self.assertEqual("submitted", b_r15b["action"])
                self.assertEqual("1424", b_r15b["job_id"])

        # Round 16: start_server drops a pending job whose ownership transferred to
        # another pool instead of adopting another pool's backend.
        f_r16 = self.fleet("--yaml", self.glm_config)
        v_r16 = f_r16.lifecycle_view()
        v_r16.pending = ("1425", now)
        with mock.patch.object(sup_mod, "release_job", new=mock.AsyncMock(return_value=False)):
            asyncio.run(sup_mod.stop_server(v_r16))
        f_r16.backends["1425"] = self.backend(f_r16, "1425", K3)
        with mock.patch.object(
            sup_mod,
            "run_serve_sh",
            new=mock.AsyncMock(return_value=(0, "Submitted batch job 1426")),
        ) as m_sub_r16:
            c_r16, b_r16 = asyncio.run(sup_mod.start_server(v_r16))
        self.assertEqual(200, c_r16)
        self.assertEqual("submitted", b_r16["action"])
        self.assertEqual("1426", b_r16["job_id"])
        self.assertEqual(1, m_sub_r16.await_count)
        self.assertNotIn("1425", sup_mod._failed_releases(v_r16))

        # Round 17: transfer during slurm_job_status await is not adopted, and
        # find_untracked_job excludes jobs owned by another pool.
        f_r17 = self.fleet("--yaml", self.glm_config)
        v_r17 = f_r17.lifecycle_view()
        v_r17.pending = ("1427", now - 300.0)
        with mock.patch.object(sup_mod, "release_job", new=mock.AsyncMock(return_value=False)):
            asyncio.run(sup_mod.stop_server(v_r17))

        async def transfer_during_query(jid):
            f_r17.backends[jid] = self.backend(f_r17, jid, K3)
            return ("RUNNING", "")

        with (
            mock.patch.object(sup_mod, "slurm_job_status", side_effect=transfer_during_query),
            mock.patch.object(
                sup_mod,
                "run_serve_sh",
                new=mock.AsyncMock(return_value=(1, "sbatch failed")),
            ),
            mock.patch.object(
                sup_mod,
                "run_slurm_command",
                new=mock.AsyncMock(return_value=(0, "1427\n")),
            ),
        ):
            c_r17, b_r17 = asyncio.run(sup_mod.start_server(v_r17))
        self.assertEqual(503, c_r17)
        self.assertEqual("submit_failed", b_r17["action"])
        self.assertIsNone(v_r17.pending)

        # Round 18: transferred recovery jobs are actively pruned (never left behind for
        # a later stop_server to scancel), and if a candidate transfers during
        # save_relay_jobs, start_server re-scans remaining candidates instead of submitting.
        for race in (False, True):
            f_r18 = self.fleet("--yaml", self.glm_config)
            v_r18 = f_r18.lifecycle_view()
            v_r18.recovery_jobs.update({"1428": now - 600.0, "1429": now - 600.0})
            if not race:
                self.backend(f_r18, "1428", K3)
            else:
                sup_mod._failed_releases(v_r18).add("1428")

            async def save_with_transfer(*_a, _race=race, _f=f_r18):
                if _race:
                    self.backend(_f, "1428", K3)
                return True

            with (
                mock.patch.object(sup_mod, "save_relay_jobs", side_effect=save_with_transfer),
                mock.patch.object(
                    sup_mod,
                    "slurm_job_status",
                    new=mock.AsyncMock(return_value=("PENDING", "")),
                ),
                mock.patch.object(
                    sup_mod,
                    "run_serve_sh",
                    new=mock.AsyncMock(return_value=(0, "Submitted batch job 1430")),
                ) as m_sub_r18,
                mock.patch.object(sup_mod, "release_job", new=mock.AsyncMock(return_value=True)),
            ):
                c_r18, b_r18 = asyncio.run(sup_mod.start_server(v_r18))
                self.assertEqual(200, c_r18)
                self.assertEqual("adopted", b_r18["action"])
                self.assertEqual("1429", b_r18["job_id"])
                self.assertEqual(0, m_sub_r18.await_count)
                self.assertNotIn("1428", v_r18.recovery_jobs)
                f_r18.backends.pop("1428", None)
                _, b_stop_r18 = asyncio.run(sup_mod.stop_server(v_r18))
                self.assertEqual(["1429"], b_stop_r18["released"])

        # Round 19: (a) stopped pool still prunes transferred jobs during _supervise_pool;
        # (b) unchosen recovery job transferring during slurm_job_status is pruned;
        # (c) pending transferring during save_relay_jobs re-scans remaining candidates.
        f_r19a = self.fleet("--yaml", self.glm_config)
        v_r19a = f_r19a.lifecycle_view()
        v_r19a.pending = ("1431", now)
        with mock.patch.object(
            sup_mod, "run_slurm_command", new=mock.AsyncMock(return_value=(1, "failed"))
        ):
            c_r19a, _ = asyncio.run(sup_mod.stop_server(v_r19a))
        self.assertEqual(502, c_r19a)
        self.backend(f_r19a, "1431", K3)
        asyncio.run(sup_mod._supervise_pool(v_r19a))
        self.assertIsNone(v_r19a.pending)
        self.assertNotIn("1431", v_r19a.recovery_jobs)
        f_r19a.backends.pop("1431", None)
        with mock.patch.object(
            sup_mod, "run_slurm_command", new=mock.AsyncMock(return_value=(0, ""))
        ) as m_sc_r19a:
            c_r19a2, b_r19a2 = asyncio.run(sup_mod.stop_server(v_r19a))
        self.assertEqual(200, c_r19a2)
        self.assertEqual([], b_r19a2["released"])
        self.assertEqual(0, m_sc_r19a.await_count)

        f_r19b = self.fleet("--yaml", self.glm_config)
        v_r19b = f_r19b.lifecycle_view()
        v_r19b.recovery_jobs.update({"1432": now - 600.0, "1433": now - 600.0})

        async def status_transfers_sibling(_jid):
            self.backend(f_r19b, "1433", K3)
            return ("RUNNING", "")

        with mock.patch.object(sup_mod, "slurm_job_status", side_effect=status_transfers_sibling):
            c_r19b, b_r19b = asyncio.run(sup_mod.start_server(v_r19b))
        self.assertEqual(200, c_r19b)
        self.assertEqual("1432", b_r19b["job_id"])
        self.assertNotIn("1433", v_r19b.recovery_jobs)
        f_r19b.backends.pop("1433", None)
        with mock.patch.object(
            sup_mod, "run_slurm_command", new=mock.AsyncMock(return_value=(0, ""))
        ):
            _, b_stop_r19b = asyncio.run(sup_mod.stop_server(v_r19b))
        self.assertEqual(["1432"], b_stop_r19b["released"])

        f_r19c = self.fleet("--yaml", self.glm_config)
        v_r19c = f_r19c.lifecycle_view()
        v_r19c.pending = ("1434", now)
        v_r19c.recovery_jobs.update({"1435": now, "1436": now})
        self.backend(f_r19c, "1435", K3)

        async def save_transfers_pending(*_a):
            self.backend(f_r19c, "1434", K3)
            return True

        with (
            mock.patch.object(sup_mod, "save_relay_jobs", side_effect=save_transfers_pending),
            mock.patch.object(
                sup_mod,
                "run_serve_sh",
                new=mock.AsyncMock(return_value=(0, "Submitted batch job 1437")),
            ) as m_sub_r19c,
        ):
            c_r19c, b_r19c = asyncio.run(sup_mod.start_server(v_r19c))
        self.assertEqual(200, c_r19c)
        self.assertEqual("adopted", b_r19c["action"])
        self.assertEqual("1436", b_r19c["job_id"])
        self.assertEqual(0, m_sub_r19c.await_count)

        # Round 20: (a) start_server persists transferred pending cleared during initial
        # snapshot so a restarted gateway never restores it; (b) sibling transferring
        # between consecutive slurm_job_status awaits in start_server is pruned before
        # its other-pool registration vanishes; (c) job transferring during stop_server's
        # failed-release slurm_job_status await is forgotten instead of retained.
        f_r20a = self.fleet("--yaml", self.glm_config)
        v_r20a = f_r20a.lifecycle_view()
        v_r20a.pending = ("1438", now)
        v_r20a.recovery_jobs["1439"] = now
        v_r20a.stopped = True
        self.backend(f_r20a, "1438", K3)
        c_r20a, b_r20a = asyncio.run(sup_mod.start_server(v_r20a))
        self.assertEqual(200, c_r20a)
        self.assertEqual("1439", b_r20a["job_id"])
        f_r20a_re = self.fleet("--yaml", self.glm_config)
        sup_mod.load_relay_jobs(f_r20a_re, now=now)
        self.assertIsNone(f_r20a_re.pending)

        f_r20b = self.fleet("--yaml", self.glm_config)
        v_r20b = f_r20b.lifecycle_view()
        v_r20b.recovery_jobs.update({"1440": now - 1000.0, "1441": now - 1000.0, "1442": now})

        async def status_transfers_then_vanishes(jid):
            if jid == "1440":
                self.backend(f_r20b, "1442", K3)
                return ("GONE", 0)
            f_r20b.backends.pop("1442", None)
            return ("RUNNING", 0)

        with mock.patch.object(
            sup_mod, "slurm_job_status", side_effect=status_transfers_then_vanishes
        ):
            c_r20b, b_r20b = asyncio.run(sup_mod.start_server(v_r20b))
        self.assertEqual(200, c_r20b)
        self.assertEqual("1441", b_r20b["job_id"])
        self.assertNotIn("1442", v_r20b.recovery_jobs)

        f_r20c = self.fleet("--yaml", self.glm_config)
        v_r20c = f_r20c.lifecycle_view()
        v_r20c.recovery_jobs["1443"] = now - 1000.0

        async def status_transfers_failed(jid):
            self.backend(f_r20c, jid, K3)
            return ("RUNNING", 0)

        with (
            mock.patch.object(sup_mod, "slurm_job_status", side_effect=status_transfers_failed),
            mock.patch.object(sup_mod, "release_job", new=mock.AsyncMock(return_value=False)),
        ):
            c_r20c, b_r20c = asyncio.run(sup_mod.stop_server(v_r20c))
        self.assertEqual(200, c_r20c)
        self.assertEqual([], b_r20c["failed"])
        self.assertNotIn("1443", v_r20c.recovery_jobs)
        f_r20c.backends.pop("1443", None)
        with mock.patch.object(
            sup_mod, "release_job", new=mock.AsyncMock(return_value=True)
        ) as m_rel_r20c:
            _, b_r20c2 = asyncio.run(sup_mod.stop_server(v_r20c))
        self.assertEqual([], b_r20c2["released"])
        self.assertEqual(0, m_rel_r20c.await_count)

        # Round 21: (a) start_server prunes transferred pending BEFORE its initial
        # save_relay_jobs when clearing was_stopped; (b) registered backend transferring
        # while querying a second failed backend is dropped from failed/recovery_jobs;
        # (c) concurrent _supervise_pool pruning shares _transferred_jobs with stop_server.
        f_r21a = self.fleet("--yaml", self.glm_config)
        v_r21a = f_r21a.lifecycle_view()
        v_r21a.stopped = True
        v_r21a.pending = ("1444", now)
        self.backend(f_r21a, "1444", K3)
        orig_save = sup_mod.save_relay_jobs

        async def save_then_drop_k3(view):
            res = await orig_save(view)
            f_r21a.backends.pop("1444", None)
            return res

        with (
            mock.patch.object(sup_mod, "save_relay_jobs", side_effect=save_then_drop_k3),
            mock.patch.object(sup_mod, "submit_successor", new=mock.AsyncMock(return_value=False)),
        ):
            c_r21a, b_r21a = asyncio.run(sup_mod.start_server(v_r21a))
        self.assertEqual(503, c_r21a)
        self.assertEqual("submit_failed", b_r21a["action"])
        self.assertIsNone(v_r21a.pending)
        f_r21a_re = self.fleet("--yaml", self.glm_config)
        sup_mod.load_relay_jobs(f_r21a_re, now=now)
        self.assertIsNone(f_r21a_re.pending)

        for mode in ("registered", "concurrent"):
            f_r21b = self.fleet("--yaml", self.glm_config)
            v_r21b = f_r21b.lifecycle_view()
            if mode == "registered":
                self.backend(f_r21b, "1445", gateway.DEFAULT_POOL)
                self.backend(f_r21b, "1446", gateway.DEFAULT_POOL)
            else:
                v_r21b.recovery_jobs["1445"] = now - 1000.0
                v_r21b.recovery_jobs["1446"] = now - 1000.0

            async def query_transfers_first(jid, _mode=mode, _f=f_r21b, _v=v_r21b):
                if jid == "1446":
                    self.backend(_f, "1445", K3)
                    if _mode == "concurrent":
                        await sup_mod._supervise_pool(_v)
                        _f.backends.pop("1445", None)
                return ("RUNNING", 0)

            with (
                mock.patch.object(sup_mod, "slurm_job_status", side_effect=query_transfers_first),
                mock.patch.object(sup_mod, "release_job", new=mock.AsyncMock(return_value=False)),
                mock.patch.object(sup_mod, "trusted_run_dir", return_value="/test"),
            ):
                _, b_r21b = asyncio.run(sup_mod.stop_server(v_r21b))
            self.assertEqual(["1446"], b_r21b["failed"])
            self.assertNotIn("1445", v_r21b.recovery_jobs)
            f_r21b.backends.pop("1445", None)
            with (
                mock.patch.object(
                    sup_mod, "run_slurm_command", new=mock.AsyncMock(return_value=(0, ""))
                ) as m_sc_r21b,
                mock.patch.object(sup_mod, "trusted_run_dir", return_value=""),
            ):
                asyncio.run(sup_mod.stop_server(v_r21b))
            self.assertEqual([mock.call("scancel", "1446")], m_sc_r21b.await_args_list)

        # Round 22: unified _job_owned_elsewhere tombstones + root.backends snapshotting
        # protect start_server adoption, stop_server failed registered backends, and
        # release_job quit->scancel fallback when a transfer occurs and vanishes mid-await.
        for mode in ("start", "stop", "quit"):
            f_r22 = self.fleet("--yaml", self.glm_config)
            v_r22 = f_r22.lifecycle_view()

            async def transfer_and_vanish(_f=f_r22, _v=v_r22):
                self.backend(_f, "1447", K3)
                await sup_mod._supervise_pool(_v)
                _f.backends.pop("1447", None)

            async def status_r22(jid, _mode=mode):
                if _mode == "start" or jid == "1448":
                    await transfer_and_vanish()
                return ("RUNNING", 0)

            async def quit_r22(*_a):
                await transfer_and_vanish()
                return (1, "failed")

            with (
                mock.patch.object(sup_mod, "slurm_job_status", side_effect=status_r22),
                mock.patch.object(
                    sup_mod, "run_slurm_command", new=mock.AsyncMock(return_value=(0, ""))
                ) as m_sc_r22,
                mock.patch.object(sup_mod, "run_serve_sh", side_effect=quit_r22),
                mock.patch.object(sup_mod, "trusted_run_dir", return_value="/test"),
                mock.patch.object(
                    sup_mod, "submit_successor", new=mock.AsyncMock(return_value=False)
                ),
            ):
                if mode == "start":
                    v_r22.recovery_jobs["1447"] = now - 1000.0
                    c_r22, b_r22 = asyncio.run(sup_mod.start_server(v_r22))
                    self.assertEqual(503, c_r22)
                    self.assertEqual("submit_failed", b_r22["action"])
                    self.assertEqual({}, v_r22.recovery_jobs)
                elif mode == "stop":
                    self.backend(f_r22, "1447", gateway.DEFAULT_POOL)
                    self.backend(f_r22, "1448", gateway.DEFAULT_POOL)
                    with mock.patch.object(
                        sup_mod, "release_job", new=mock.AsyncMock(return_value=False)
                    ):
                        _, b_r22 = asyncio.run(sup_mod.stop_server(v_r22))
                    self.assertEqual(["1448"], b_r22["failed"])
                    self.assertNotIn("1447", v_r22.recovery_jobs)
                    asyncio.run(sup_mod.stop_server(v_r22))
                    self.assertEqual([mock.call("scancel", "1448")], m_sc_r22.await_args_list)
                else:
                    self.backend(f_r22, "1447", gateway.DEFAULT_POOL)
                    v_r22.pending = ("1447", now)
                    c_r22, b_r22 = asyncio.run(sup_mod.stop_server(v_r22))
                    self.assertEqual(200, c_r22)
                    self.assertEqual([], b_r22["released"])
                    self.assertEqual(0, m_sc_r22.await_count)

        # Round 23: (a) Fleet.discover() immediately syncs _transferred_jobs across pools
        # so a registration that appears and vanishes between supervisor ticks cannot be
        # scancelled by another pool; (b) submit_successor() and relay_per_instance()
        # reject explicit job IDs owned elsewhere instead of persisting them.
        f_r23a = self.fleet("--yaml", self.glm_config)
        v_r23a = f_r23a.lifecycle_view()
        v_r23a.pending = ("1449", now)
        p_r23a = self.register(self.k3_dir, "1449")
        f_r23a.discover()
        os.unlink(p_r23a)
        f_r23a.discover()
        with mock.patch.object(
            sup_mod, "run_slurm_command", new=mock.AsyncMock(return_value=(0, ""))
        ) as m_sc_r23a:
            c_r23a, b_r23a = asyncio.run(sup_mod.stop_server(v_r23a))
        self.assertEqual(200, c_r23a)
        self.assertEqual([], b_r23a["released"])
        self.assertEqual(0, m_sc_r23a.await_count)

        f_r23b = self.fleet("--yaml", self.glm_config)
        v_r23b = f_r23b.lifecycle_view()
        self.backend(f_r23b, "1450", K3)
        sup_mod._prune_transferred_jobs(v_r23b)
        f_r23b.backends.clear()
        with mock.patch.object(
            sup_mod,
            "run_serve_sh",
            new=mock.AsyncMock(return_value=(0, "Submitted batch job 1450")),
        ):
            c_r23b, b_r23b = asyncio.run(sup_mod.start_server(v_r23b))
        self.assertEqual(503, c_r23b)
        self.assertEqual("submit_failed", b_r23b["action"])
        self.assertIsNone(v_r23b.pending)
        f_r23b_re = self.fleet("--yaml", self.glm_config)
        sup_mod.load_relay_jobs(f_r23b_re, now=now)
        self.assertIsNone(f_r23b_re.pending)

        # Round 24: handover flush (save_relay_jobs) prunes transferred jobs across all
        # pools before persisting so a new gateway process never restores or scancels them.
        f_r24 = self.fleet("--yaml", self.glm_config)
        v_r24 = f_r24.lifecycle_view()
        v_r24.pending = ("1451", now)
        p_r24 = self.register(self.k3_dir, "1451")
        f_r24.discover()
        os.unlink(p_r24)
        f_r24.discover()
        ho_r24 = Handover(f_r24)
        self.assertTrue(asyncio.run(ho_r24._flush_relay_jobs()))
        f_r24_next = self.fleet("--yaml", self.glm_config)
        sup_mod.load_relay_jobs(f_r24_next, now=now)
        self.assertIsNone(f_r24_next.pending)
        with mock.patch.object(
            sup_mod, "run_slurm_command", new=mock.AsyncMock(return_value=(0, ""))
        ) as m_sc_r24:
            c_r24, b_r24 = asyncio.run(sup_mod.stop_server(f_r24_next.lifecycle_view()))
        self.assertEqual(200, c_r24)
        self.assertEqual([], b_r24["released"])
        self.assertEqual(0, m_sc_r24.await_count)

        # Round 25: transfer discovered while save_relay_jobs is writing on the worker
        # thread keeps _relay_save_dirty set via _relay_state_snapshot and causes
        # Handover._flush_relay_jobs() to persist the pruned ledger before returning.
        f_r25 = self.fleet("--yaml", self.glm_config)
        v_r25 = f_r25.lifecycle_view()
        v_r25.pending = ("1452", now)
        orig_write = sup_mod.write_relay_jobs
        injected = [False]

        def write_with_mid_transfer(path, data, **kwargs):
            if not injected[0]:
                injected[0] = True
                p_r25 = self.register(self.k3_dir, "1452")
                f_r25.discover()
                os.unlink(p_r25)
                f_r25.discover()
            return orig_write(path, data, **kwargs)

        ho_r25 = Handover(f_r25)
        with mock.patch.object(sup_mod, "write_relay_jobs", side_effect=write_with_mid_transfer):
            self.assertTrue(asyncio.run(ho_r25._flush_relay_jobs()))
        self.assertIsNone(v_r25.pending)
        f_r25_next = self.fleet("--yaml", self.glm_config)
        sup_mod.load_relay_jobs(f_r25_next, now=now)
        self.assertIsNone(f_r25_next.pending)
        with mock.patch.object(
            sup_mod, "run_slurm_command", new=mock.AsyncMock(return_value=(0, ""))
        ) as m_sc_r25:
            c_r25, b_r25 = asyncio.run(sup_mod.stop_server(f_r25_next.lifecycle_view()))
        self.assertEqual(200, c_r25)
        self.assertEqual([], b_r25["released"])
        self.assertEqual(0, m_sc_r25.await_count)

        # Round 26: transfer discovered AFTER Handover._flush_relay_jobs() succeeds
        # and BEFORE Handover._release_lock() drops the supervisor lock must be
        # flushed to disk (and discovery quiesced) before fencing and releasing the lock.
        f_r26 = self.fleet("--yaml", self.glm_config)
        self.assertTrue(f_r26.supervisor_lock.acquire())
        v_r26 = f_r26.lifecycle_view()
        v_r26.pending = ("1453", now)

        async def _run_r26():
            ho_r26 = Handover(f_r26)
            disc_stopped = asyncio.Event()

            async def _fake_discovery():
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    disc_stopped.set()
                    raise

            disc_task = asyncio.create_task(_fake_discovery())
            ho_r26.attach_discovery(disc_task)
            self.assertTrue(await ho_r26._flush_relay_jobs())
            p_r26 = self.register(self.k3_dir, "1453")
            f_r26.discover()
            os.unlink(p_r26)
            f_r26.discover()
            self.assertTrue(ho_r26._relay_state_is_dirty())
            await ho_r26._release_lock()
            self.assertTrue(disc_stopped.is_set())
            self.assertFalse(f_r26.supervisor_lock.held)
            self.assertFalse(ho_r26._relay_state_is_dirty())

        asyncio.run(_run_r26())
        f_r26_next = self.fleet("--yaml", self.glm_config)
        sup_mod.load_relay_jobs(f_r26_next, now=now)
        self.assertIsNone(f_r26_next.pending)
        with mock.patch.object(
            sup_mod, "run_slurm_command", new=mock.AsyncMock(return_value=(0, ""))
        ) as m_sc_r26:
            c_r26, b_r26 = asyncio.run(sup_mod.stop_server(f_r26_next.lifecycle_view()))
        self.assertEqual(200, c_r26)
        self.assertEqual([], b_r26["released"])
        self.assertEqual(0, m_sc_r26.await_count)

        # Round 27a: if the final relay flush fails with OSError (even on a read-only FS)
        # during Handover._release_lock(), the supervisor lock is NOT released, the
        # per-deployment handover pending marker stays armed, shared relay_jobs.json
        # remains intact for other deployments, and deployment A's successor fail-closes
        # takeover (409, pending=None, 0 scancel).
        f_r27a = self.fleet("--yaml", self.glm_config)
        self.assertTrue(f_r27a.supervisor_lock.acquire())
        f_r27_other = self.fleet("--yaml", self.glm_config, "--fleet-dir", self.k3_dir, pool=False)
        try:
            f_r27a.lifecycle_view().pending = ("1454", now)
            ho_r27a = Handover(f_r27a)
            self.assertTrue(asyncio.run(ho_r27a._flush_relay_jobs()))
            f_r27_other.pending = ("3000", now)
            self.assertTrue(asyncio.run(sup_mod.save_relay_jobs(f_r27_other)))
            p_r27a = self.register(self.k3_dir, "1454")
            f_r27a.discover()
            os.unlink(p_r27a)
            f_r27a.discover()
            with mock.patch.object(
                sup_mod, "write_relay_jobs", side_effect=OSError("read-only fs")
            ):
                asyncio.run(ho_r27a._release_lock())
            self.assertTrue(f_r27a.supervisor_lock.held)
            status_r27a, data_r27a = sup_mod.read_relay_jobs_status(
                sup_mod.relay_jobs_path(f_r27a.args)
            )
            self.assertEqual("ok", status_r27a)
            self.assertEqual(2, len(data_r27a["deployments"]))
            # Other deployment sharing relay_jobs.json is unaffected.
            f_r27_other_next = self.fleet(
                "--yaml", self.glm_config, "--fleet-dir", self.k3_dir, pool=False
            )
            sup_mod.load_relay_jobs(f_r27_other_next, now=now)
            self.assertEqual("3000", f_r27_other_next.pending[0])
            # Deployment A's successor fail-closes takeover due to unconfirmed commit token.
            f_r27a.supervisor_lock.release()
            f_r27a_next = self.fleet("--yaml", self.glm_config)
            self.assertTrue(f_r27a_next.supervisor_lock.acquire())
            try:
                sup_mod.load_relay_jobs(f_r27a_next, now=now)
                self.assertTrue(getattr(f_r27a_next, "_takeover_pending", False))
                self.assertIsNone(f_r27a_next.pending)
                with mock.patch.object(
                    sup_mod, "run_slurm_command", new=mock.AsyncMock(return_value=(0, ""))
                ) as m_sc_r27a:
                    c_r27a, b_r27a = asyncio.run(sup_mod.stop_server(f_r27a_next.lifecycle_view()))
                self.assertEqual(409, c_r27a)
                self.assertEqual([], b_r27a["released"])
                self.assertEqual(0, m_sc_r27a.await_count)
            finally:
                f_r27a_next.supervisor_lock.release()
        finally:
            if f_r27a.supervisor_lock.held:
                f_r27a.supervisor_lock.release()
            sup_mod.clear_handover_pending(f_r27a.args)

        # Round 27b: a stalled write_relay_jobs() during Handover._release_lock() is
        # bounded by handover_drain_deadline, keeps supervisor_lock held, and even if
        # an earlier stale os.replace() overwrites relay_jobs.json late, the successor
        # detects the missing handover_commit token and fail-closes (409, 0 scancel).
        f_r27b = self.fleet("--yaml", self.glm_config)
        self.assertTrue(f_r27b.supervisor_lock.acquire())
        f_r27b.args.handover_drain_deadline = 0.05
        release_replace = threading.Event()
        replace_entered = threading.Event()
        try:
            f_r27b.lifecycle_view().pending = ("1455", now)
            ho_r27b = Handover(f_r27b)
            self.assertTrue(asyncio.run(ho_r27b._flush_relay_jobs()))
            orig_replace = os.replace
            stale_blocked = [False]
            relay_path_r27b = sup_mod.relay_jobs_path(f_r27b.args)

            def blocking_stale_replace(src, dst):
                if dst == relay_path_r27b and not stale_blocked[0]:
                    stale_blocked[0] = True
                    replace_entered.set()
                    release_replace.wait(timeout=2.0)
                return orig_replace(src, dst)

            async def _run_r27b():
                with mock.patch.object(os, "replace", side_effect=blocking_stale_replace):
                    stale_task = asyncio.create_task(sup_mod.save_relay_jobs(f_r27b))
                    while not replace_entered.is_set():
                        await asyncio.sleep(0.005)
                    p_r27b = self.register(self.k3_dir, "1455")
                    f_r27b.discover()
                    os.unlink(p_r27b)
                    f_r27b.discover()
                    t0 = time.monotonic()
                    await ho_r27b._release_lock()
                    elapsed = time.monotonic() - t0
                    self.assertLess(elapsed, 0.5)
                    self.assertTrue(f_r27b.supervisor_lock.held)
                    # Let the stale pre-transfer os.replace() finish late.
                    release_replace.set()
                    await stale_task
                    await sup_mod.wait_pending_relay_saves(f_r27b, timeout=2.0)

            asyncio.run(_run_r27b())
            f_r27b.supervisor_lock.release()
            f_r27b_next = self.fleet("--yaml", self.glm_config)
            self.assertTrue(f_r27b_next.supervisor_lock.acquire())
            try:
                sup_mod.load_relay_jobs(f_r27b_next, now=now)
                self.assertTrue(getattr(f_r27b_next, "_takeover_pending", False))
                self.assertIsNone(f_r27b_next.pending)
                with mock.patch.object(
                    sup_mod, "run_slurm_command", new=mock.AsyncMock(return_value=(0, ""))
                ) as m_sc_r27b:
                    c_r27b, b_r27b = asyncio.run(sup_mod.stop_server(f_r27b_next.lifecycle_view()))
                self.assertEqual(409, c_r27b)
                self.assertEqual([], b_r27b["released"])
                self.assertEqual(0, m_sc_r27b.await_count)
            finally:
                f_r27b_next.supervisor_lock.release()
        finally:
            release_replace.set()
            if f_r27b.supervisor_lock.held:
                f_r27b.supervisor_lock.release()
            sup_mod.clear_handover_pending(f_r27b.args)

        # Round 28: if supervisor_task fails to stop within handover_drain_deadline,
        # _release_lock() skips committing the handover token, keeps lock held, and
        # the successor fail-closes takeover (409, pending=None, 0 scancel).
        f_r28 = self.fleet("--yaml", self.glm_config)
        self.assertTrue(f_r28.supervisor_lock.acquire())
        f_r28.args.handover_drain_deadline = 0.03
        try:
            f_r28.lifecycle_view().pending = ("1456", now)
            ho_r28 = Handover(f_r28)
            self.assertTrue(asyncio.run(ho_r28._flush_relay_jobs()))
            p_r28 = self.register(self.k3_dir, "1456")
            f_r28.discover()
            os.unlink(p_r28)
            f_r28.discover()

            async def _run_r28():
                async def _slow_sup():
                    try:
                        await asyncio.sleep(3.0)
                    except asyncio.CancelledError:
                        await asyncio.sleep(0.15)

                sup_task = asyncio.create_task(_slow_sup())
                ho_r28.attach_supervisor(sup_task)
                await asyncio.sleep(0)
                await ho_r28._release_lock()
                self.assertTrue(f_r28.supervisor_lock.held)
                await sup_task

            asyncio.run(_run_r28())
            f_r28.supervisor_lock.release()
            f_r28_next = self.fleet("--yaml", self.glm_config)
            self.assertTrue(f_r28_next.supervisor_lock.acquire())
            try:
                sup_mod.load_relay_jobs(f_r28_next, now=now)
                self.assertTrue(getattr(f_r28_next, "_takeover_pending", False))
                self.assertIsNone(f_r28_next.pending)
                with mock.patch.object(
                    sup_mod, "run_slurm_command", new=mock.AsyncMock(return_value=(0, ""))
                ) as m_sc_r28:
                    c_r28, b_r28 = asyncio.run(sup_mod.stop_server(f_r28_next.lifecycle_view()))
                self.assertEqual(409, c_r28)
                self.assertEqual([], b_r28["released"])
                self.assertEqual(0, m_sc_r28.await_count)
            finally:
                f_r28_next.supervisor_lock.release()
        finally:
            if f_r28.supervisor_lock.held:
                f_r28.supervisor_lock.release()
            sup_mod.clear_handover_pending(f_r28.args)

        # Round 29a: if discovery_task fails to stop within handover_drain_deadline,
        # _release_lock() skips committing the handover token, keeps lock held, and
        # the successor fail-closes takeover (409, pending=None, 0 scancel).
        f_r29a = self.fleet("--yaml", self.glm_config)
        self.assertTrue(f_r29a.supervisor_lock.acquire())
        f_r29a.args.handover_drain_deadline = 0.03
        try:
            f_r29a.lifecycle_view().pending = ("1457", now)
            ho_r29a = Handover(f_r29a)
            self.assertTrue(asyncio.run(ho_r29a._flush_relay_jobs()))
            p_r29a = self.register(self.k3_dir, "1457")
            f_r29a.discover()
            os.unlink(p_r29a)
            f_r29a.discover()

            async def _run_r29a():
                async def _slow_disc():
                    try:
                        await asyncio.sleep(3.0)
                    except asyncio.CancelledError:
                        await asyncio.sleep(0.15)

                disc_task = asyncio.create_task(_slow_disc())
                ho_r29a.attach_discovery(disc_task)
                await asyncio.sleep(0)
                await ho_r29a._release_lock()
                self.assertFalse(disc_task.done())
                self.assertTrue(f_r29a.supervisor_lock.held)
                await disc_task

            asyncio.run(_run_r29a())
            f_r29a.supervisor_lock.release()
            f_r29a_next = self.fleet("--yaml", self.glm_config)
            self.assertTrue(f_r29a_next.supervisor_lock.acquire())
            try:
                sup_mod.load_relay_jobs(f_r29a_next, now=now)
                self.assertTrue(getattr(f_r29a_next, "_takeover_pending", False))
                self.assertIsNone(f_r29a_next.pending)
                with mock.patch.object(
                    sup_mod, "run_slurm_command", new=mock.AsyncMock(return_value=(0, ""))
                ) as m_sc_r29a:
                    c_r29a, b_r29a = asyncio.run(sup_mod.stop_server(f_r29a_next.lifecycle_view()))
                self.assertEqual(409, c_r29a)
                self.assertEqual([], b_r29a["released"])
                self.assertEqual(0, m_sc_r29a.await_count)
            finally:
                f_r29a_next.supervisor_lock.release()
        finally:
            if f_r29a.supervisor_lock.held:
                f_r29a.supervisor_lock.release()
            sup_mod.clear_handover_pending(f_r29a.args)

        # Round 29b: if arming the handover pending marker times out during step 2,
        # the background worker thread must NOT leave an orphan marker behind when it
        # later finishes, so the next boot/handover is unaffected.
        f_r29b = self.fleet("--yaml", self.glm_config)
        self.assertTrue(f_r29b.supervisor_lock.acquire())
        release_fsync = threading.Event()
        fsync_entered = threading.Event()
        try:
            f_r29b.lifecycle_view().pending = ("1458", now)
            ho_r29b = Handover(f_r29b)
            orig_fsync = os.fsync

            def slow_fsync(fd):
                fsync_entered.set()
                release_fsync.wait(timeout=2.0)
                return orig_fsync(fd)

            async def _run_r29b():
                with mock.patch.object(os, "fsync", side_effect=slow_fsync):
                    ok = await ho_r29b._flush_relay_jobs(timeout=0.05)
                self.assertFalse(ok)
                self.assertTrue(fsync_entered.is_set())
                release_fsync.set()
                await asyncio.sleep(0.05)

            asyncio.run(_run_r29b())
            self.assertFalse(os.path.exists(sup_mod.handover_pending_path(f_r29b.args)))
            f_r29b.supervisor_lock.release()
            f_r29b_next = self.fleet("--yaml", self.glm_config)
            self.assertTrue(f_r29b_next.supervisor_lock.acquire())
            try:
                sup_mod.load_relay_jobs(f_r29b_next, now=now)
                self.assertFalse(getattr(f_r29b_next, "_takeover_pending", False))
            finally:
                f_r29b_next.supervisor_lock.release()
        finally:
            release_fsync.set()
            if f_r29b.supervisor_lock.held:
                f_r29b.supervisor_lock.release()
            sup_mod.clear_handover_pending(f_r29b.args)

        # Round 29c: if deleting the handover pending marker fails transiently on
        # takeover, subsequent normal save_relay_jobs() retains the verified
        # handover_commit token until deletion succeeds, so a restart is not blocked.
        f_r29c = self.fleet("--yaml", self.glm_config)
        self.assertTrue(f_r29c.supervisor_lock.acquire())
        try:
            f_r29c.lifecycle_view().pending = ("1459", now)
            ho_r29c = Handover(f_r29c)
            self.assertTrue(asyncio.run(ho_r29c._flush_relay_jobs()))
            marker_r29c = sup_mod.handover_pending_path(f_r29c.args)
            orig_unlink_r29c = os.unlink

            def fail_marker_unlink(path):
                if path == marker_r29c:
                    raise OSError("transient unlink failure")
                return orig_unlink_r29c(path)

            with mock.patch.object(os, "unlink", side_effect=fail_marker_unlink):
                asyncio.run(ho_r29c._release_lock())
                self.assertFalse(f_r29c.supervisor_lock.held)
                self.assertTrue(os.path.exists(marker_r29c))
                f_r29c_next = self.fleet("--yaml", self.glm_config)
                self.assertTrue(f_r29c_next.supervisor_lock.acquire())
                sup_mod.load_relay_jobs(f_r29c_next, now=now)
                self.assertFalse(getattr(f_r29c_next, "_takeover_pending", False))
                self.assertEqual("1459", f_r29c_next.pending[0])
                # Normal save while marker still fails to unlink retains token.
                f_r29c_next.pending = None
                self.assertTrue(asyncio.run(sup_mod.save_relay_jobs(f_r29c_next)))
                f_r29c_restart = self.fleet("--yaml", self.glm_config)
                sup_mod.load_relay_jobs(f_r29c_restart, now=now)
                self.assertFalse(getattr(f_r29c_restart, "_takeover_pending", False))
                self.assertIsNone(f_r29c_restart.pending)
            # Once unlink recovers, a subsequent save clears the marker and retained token.
            try:
                self.assertTrue(asyncio.run(sup_mod.save_relay_jobs(f_r29c_next)))
                self.assertFalse(os.path.exists(marker_r29c))
            finally:
                f_r29c_next.supervisor_lock.release()
        finally:
            if f_r29c.supervisor_lock.held:
                f_r29c.supervisor_lock.release()
            sup_mod.clear_handover_pending(f_r29c.args)

        # Round 30a: if clear_handover_pending() times out during _release_lock(),
        # _release_lock() must keep supervisor_lock held until process exit so a
        # delayed os.unlink() thread cannot race with and delete a successor's marker.
        f_r30a = self.fleet("--yaml", self.glm_config)
        self.assertTrue(f_r30a.supervisor_lock.acquire())
        f_r30a.args.handover_drain_deadline = 0.05
        unlink_entered_r30a = threading.Event()
        unlink_release_r30a = threading.Event()
        unlink_done_r30a = threading.Event()
        try:
            f_r30a.lifecycle_view().pending = ("1460", now)
            ho_r30a = Handover(f_r30a)
            self.assertTrue(asyncio.run(ho_r30a._flush_relay_jobs()))
            marker_r30a = sup_mod.handover_pending_path(f_r30a.args)
            orig_unlink_r30a = os.unlink

            def slow_unlink_r30a(path):
                if path == marker_r30a:
                    unlink_entered_r30a.set()
                    unlink_release_r30a.wait(timeout=2.0)
                    try:
                        return orig_unlink_r30a(path)
                    finally:
                        unlink_done_r30a.set()
                return orig_unlink_r30a(path)

            with mock.patch.object(os, "unlink", side_effect=slow_unlink_r30a):
                asyncio.run(ho_r30a._release_lock())
                self.assertTrue(unlink_entered_r30a.is_set())
                self.assertTrue(f_r30a.supervisor_lock.held)
                unlink_release_r30a.set()
                self.assertTrue(unlink_done_r30a.wait(timeout=2.0))
        finally:
            unlink_release_r30a.set()
            if f_r30a.supervisor_lock.held:
                f_r30a.supervisor_lock.release()
            sup_mod.clear_handover_pending(f_r30a.args)

        # Round 30b: if an aborted handover fails transiently to delete its marker,
        # the next normal save_relay_jobs() retries deletion by token so restarting
        # afterwards is not blocked by a stale marker.
        f_r30b = self.fleet("--yaml", self.glm_config)
        self.assertTrue(f_r30b.supervisor_lock.acquire())
        try:
            f_r30b.lifecycle_view().pending = ("1461", now)
            ho_r30b = Handover(f_r30b)
            self.assertTrue(asyncio.run(ho_r30b._flush_relay_jobs()))
            marker_r30b = sup_mod.handover_pending_path(f_r30b.args)
            self.assertTrue(os.path.exists(marker_r30b))
            with mock.patch.object(os, "unlink", side_effect=OSError("transient abort unlink")):
                ho_r30b._clear_handover_pending()
            self.assertTrue(os.path.exists(marker_r30b))
            # Once unlink recovers, a normal save clears the stale aborted marker.
            self.assertTrue(asyncio.run(sup_mod.save_relay_jobs(f_r30b)))
            self.assertFalse(os.path.exists(marker_r30b))
            f_r30b.supervisor_lock.release()
            f_r30b_next = self.fleet("--yaml", self.glm_config)
            self.assertTrue(f_r30b_next.supervisor_lock.acquire())
            try:
                sup_mod.load_relay_jobs(f_r30b_next, now=now)
                self.assertFalse(getattr(f_r30b_next, "_takeover_pending", False))
                self.assertEqual("1461", f_r30b_next.pending[0])
            finally:
                f_r30b_next.supervisor_lock.release()
        finally:
            if f_r30b.supervisor_lock.held:
                f_r30b.supervisor_lock.release()
            sup_mod.clear_handover_pending(f_r30b.args)

        # Round 31a: a standby/booting process that does NOT hold supervisor_lock
        # must NEVER unlink a matching handover pending marker during load_relay_jobs().
        f_r31a = self.fleet("--yaml", self.glm_config)
        self.assertTrue(f_r31a.supervisor_lock.acquire())
        try:
            marker_r31a = sup_mod.handover_pending_path(f_r31a.args)
            self.assertTrue(sup_mod.write_handover_pending(f_r31a.args, "tok-r31a"))
            self.assertTrue(
                asyncio.run(sup_mod.save_relay_jobs(f_r31a, handover_commit="tok-r31a"))
            )
            f_r31a_standby = self.fleet("--yaml", self.glm_config)
            self.assertFalse(f_r31a_standby.supervisor_lock.held)
            sup_mod.load_relay_jobs(f_r31a_standby, now=now)
            self.assertFalse(getattr(f_r31a_standby, "_takeover_pending", False))
            self.assertTrue(os.path.exists(marker_r31a))
            # Neither drain nor direct save_relay_jobs on an unheld standby removes the marker.
            sup_mod.drain_stale_handover_markers(f_r31a_standby)
            self.assertTrue(os.path.exists(marker_r31a))
            asyncio.run(sup_mod.save_relay_jobs(f_r31a_standby))
            self.assertTrue(os.path.exists(marker_r31a))
            # Once the successor acquires supervisor_lock and loads, it clears the marker.
            f_r31a.supervisor_lock.release()
            self.assertTrue(f_r31a_standby.supervisor_lock.acquire())
            try:
                sup_mod.load_relay_jobs(f_r31a_standby, now=now)
                self.assertFalse(os.path.exists(marker_r31a))
            finally:
                f_r31a_standby.supervisor_lock.release()
        finally:
            if f_r31a.supervisor_lock.held:
                f_r31a.supervisor_lock.release()
            sup_mod.clear_handover_pending(f_r31a.args)

        # Round 31b: an idle supervise() sweep (with no dirty relay state and no
        # explicit save_relay_jobs call) retries deleting a stale aborted handover
        # marker so a subsequent restart is not blocked.
        f_r31b = self.fleet("--yaml", self.glm_config)
        self.assertTrue(f_r31b.supervisor_lock.acquire())
        try:
            f_r31b.lifecycle_view().stopped = True
            ho_r31b = Handover(f_r31b)
            self.assertTrue(asyncio.run(ho_r31b._flush_relay_jobs()))
            marker_r31b = sup_mod.handover_pending_path(f_r31b.args)
            self.assertTrue(os.path.exists(marker_r31b))
            with mock.patch.object(os, "unlink", side_effect=OSError("transient idle unlink")):
                ho_r31b._clear_handover_pending()
            self.assertTrue(os.path.exists(marker_r31b))
            asyncio.run(sup_mod.supervise(f_r31b))
            self.assertFalse(os.path.exists(marker_r31b))
            f_r31b.supervisor_lock.release()
            f_r31b_next = self.fleet("--yaml", self.glm_config)
            self.assertTrue(f_r31b_next.supervisor_lock.acquire())
            try:
                sup_mod.load_relay_jobs(f_r31b_next, now=now)
                self.assertFalse(getattr(f_r31b_next, "_takeover_pending", False))
            finally:
                f_r31b_next.supervisor_lock.release()
        finally:
            if f_r31b.supervisor_lock.held:
                f_r31b.supervisor_lock.release()
            sup_mod.clear_handover_pending(f_r31b.args)
