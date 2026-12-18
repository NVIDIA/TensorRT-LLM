# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Light attention-DP request broadcast (``TLLM_ADP_LIGHT_BROADCAST``).

The light path must change nothing but bytes on the wire: on every simulated rank of 4 and 8, for random new
requests (prompts of up to 4,096 tokens, scheduling / conversation / disaggregated params, priorities, Python
objects), through the real ``RequestBroadcaster``, waiting queue, ``get_from_waiting_queue``, router
(``DefaultADPRouter`` and ``ConversationAwareADPRouter`` with ``least_tokens``, two rounds so affinity binds)
and ``merge_requests``, the light broadcast gives the full broadcast's placement on every rank, the owner's
executor requests byte-identical (pickle), the same Python objects attached, and LlmRequests with the same
fields. The simulated MPI pickles every payload as the real one does (root keeps its own objects).

Also: ``LightExecutorRequest`` refuses any field it does not carry; ``safe_scatter`` on an in-process MPI
communicator returns each rank's object, ``None`` entries, and the chunked path (int32 limit lowered);
``PyExecutor._adp_light_broadcast_enabled`` is off unless the variable is set and the server shape allows it.
"""

from __future__ import annotations

import contextlib
import pickle
import random
from types import SimpleNamespace

import numpy as np
import pytest

from tensorrt_llm._torch.distributed import communicator
from tensorrt_llm._torch.pyexecutor.executor_request_queue import RequestQueueItem
from tensorrt_llm._torch.pyexecutor.request_utils import (
    LightExecutorRequest,
    RequestBroadcaster,
    attach_py_objects_to_requests,
    get_from_waiting_queue,
    light_request_queue_item,
    merge_requests,
)
from tensorrt_llm._torch.pyexecutor.scheduler import FCFSWaitingQueue
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import (
    ConversationAwareADPRouter,
    DefaultADPRouter,
    KVCacheAwareADPRouter,
    RankState,
)
from tensorrt_llm.bindings import executor as trtllm
from tensorrt_llm.conversation_params import ConversationParams
from tensorrt_llm.scheduling_params import SchedulingParams

pytestmark = pytest.mark.cpu_only

_PY_ATTRS = (
    "py_logits_post_processors",
    "py_multimodal_data",
    "py_scheduling_params",
    "py_num_logprobs",
    "py_disaggregated_params",
    "py_conversation_params",
    "py_lora_path",
)


class _HangDetector:
    def pause(self):
        return contextlib.nullcontext()


class _Bus:
    """What rank 0 sends, in order; every other rank reads it in the same order (root-first replay)."""

    def __init__(self):
        self.messages = []


class _SimDist:
    """One rank of an attention-DP group over a ``_Bus``: rank 0 runs first and only sends, the others replay.

    ``broadcast`` / ``tp_scatter`` pickle what crosses ranks, as mpi4py does; the root keeps its own objects.
    """

    has_pp = False
    cp_size = 1

    def __init__(self, bus, rank, size):
        self.bus, self.rank, self.tp_rank, self.tp_size, self.world_size = (
            bus,
            rank,
            rank,
            size,
            size,
        )
        self.cursor = 0
        self.calls = []

    def _send(self, kind, payload):
        self.bus.messages.append((kind, payload))

    def _recv(self, kind):
        got_kind, payload = self.bus.messages[self.cursor]
        self.cursor += 1
        assert got_kind == kind, f"rank {self.rank} entered {kind}, root sent {got_kind}"
        return payload

    def broadcast_int64(self, values, root=0):
        self.calls.append("broadcast_int64")
        if self.rank == root:
            arr = np.asarray(values, dtype=np.int64)
            self._send("int64", arr.copy())
            return arr
        return self._recv("int64").copy()

    def broadcast(self, obj, root=0):
        self.calls.append("broadcast")
        if self.rank == root:
            data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
            self._send("obj", data)
            self.bus.bytes = getattr(self.bus, "bytes", 0) + len(data)
            return obj
        return pickle.loads(self._recv("obj"))

    def tp_scatter(self, objs, root=0):
        self.calls.append("tp_scatter")
        if self.rank == root:
            data = [
                None
                if o is None or i == root
                else pickle.dumps(o, protocol=pickle.HIGHEST_PROTOCOL)
                for i, o in enumerate(objs)
            ]
            self._send("scatter", data)
            return objs[root]
        mine = self._recv("scatter")[self.rank]
        return None if mine is None else pickle.loads(mine)


def _request(rng, rid, *, conv=None, dp_rank=None, gen_only=False, priority=None):
    n = rng.randint(1, 4096)
    kwargs = dict(
        input_token_ids=[rng.randint(0, 200_000) for _ in range(n)], max_tokens=rng.randint(1, 64)
    )
    if gen_only:
        kwargs["type"] = trtllm.RequestType.REQUEST_TYPE_GENERATION_ONLY
        kwargs["context_phase_params"] = trtllm.ContextPhaseParams(
            [rng.randint(0, 9)], rid, None, None, None, None
        )
    if priority is not None:
        kwargs["priority"] = priority
    req = trtllm.Request(**kwargs)
    req.py_conversation_params = None if conv is None else ConversationParams(conversation_id=conv)
    if dp_rank is not None:
        req.py_scheduling_params = SchedulingParams(
            attention_dp_rank=dp_rank, attention_dp_relax=rng.random() < 0.5
        )
    if rng.random() < 0.3:
        req.py_num_logprobs = rng.randint(0, 3)
    return RequestQueueItem(rid, req)


def _batch(rng, start, count, convs, size):
    items = []
    for k in range(count):
        rid = start + k
        conv = rng.choice(convs) if convs and rng.random() < 0.8 else None
        dp_rank = rng.randrange(size) if rng.random() < 0.15 else None
        items.append(
            _request(
                rng,
                rid,
                conv=conv,
                dp_rank=dp_rank,
                gen_only=rng.random() < 0.3,
                priority=rng.choice([None, 0.5, 0.7]) if rng.random() < 0.2 else None,
            )
        )
    return items


def _router(kind, dist):
    if kind == "default":
        return DefaultADPRouter(dist)
    return ConversationAwareADPRouter(
        dist, new_conv_placement="least_tokens", fair_share_multiplier=2.0
    )


def _llm_view(req):
    view = {}
    for name in (
        "request_id",
        "py_request_id",
        "max_new_tokens",
        "is_context_only_request",
        "is_generation_only_request",
        "py_end_id",
        "py_orig_prompt_len",
    ):
        view[name] = getattr(req, name, "<missing>")
    view["tokens"] = list(req.get_tokens(0))
    for name in _PY_ATTRS:
        value = getattr(req, name, "<missing>")
        view[name] = pickle.dumps(value) if value is not None else None
    view["children"] = [c.request_id for c in getattr(req, "child_requests", [])]
    return view


def _run(mode_light, size, router_kind, make_batches, max_active):
    """Every rank's (placement per round, owner items' bytes, owner LlmRequest views); also the bus bytes.

    ``make_batches()`` builds fresh requests (the same ones for every call): rank 0 owns the originals, with
    their Python attributes, as the executor's request queue does."""
    batches = make_batches()
    bus = _Bus()
    ranks = [_SimDist(bus, r, size) for r in range(size)]
    brs = [RequestBroadcaster(d, _HangDetector(), light_broadcast=mode_light) for d in ranks]
    queues = [FCFSWaitingQueue() for _ in range(size)]
    routers = [_router(router_kind, d) for d in ranks]
    active = [
        [0] * size for _ in range(size)
    ]  # each rank's view of every rank's active count (identical)
    out = [dict(placement=[], owned=[], llm=[]) for _ in range(size)]
    for batch in batches:
        for r in range(size):  # rank 0 first: it only sends
            mine = list(batch) if r == 0 else []
            new, py_objs = brs[r].broadcast(mine)
            if py_objs and r > 0:
                attach_py_objects_to_requests(new, py_objs)
            queues[r].add_requests(new)
            states = [
                RankState(rank=k, num_active_requests=active[r][k], num_active_tokens=0)
                for k in range(size)
            ]
            popped = get_from_waiting_queue(
                queues[r],
                size * max_active - sum(active[r]),
                enable_attention_dp=True,
                max_num_active_requests=max_active,
                all_ranks_num_active_requests=list(active[r]),
            )
            placed, _expected = routers[r].route_requests(states, popped, max_active)
            if mode_light:
                brs[r].deliver_placed_requests(placed)
            out[r]["placement"].append({k: [i.id for i in v] for k, v in placed.items()})
            owned = placed[r]
            out[r]["owned"].append(
                [
                    (
                        i.id,
                        pickle.dumps(i.request),
                        {a: pickle.dumps(getattr(i.request, a, None)) for a in _PY_ATTRS},
                    )
                    for i in owned
                ]
            )
            llm = merge_requests(
                owned, cp_config={}, cp_rank=0, cp_size=1, exclude_last_generation_logits=False
            )
            out[r]["llm"].append([_llm_view(x) for x in llm])
            for k, v in placed.items():
                active[r][k] += len(v)
    return out, getattr(bus, "bytes", 0)


@pytest.mark.parametrize("size", [4, 8])
@pytest.mark.parametrize("router_kind", ["default", "conversation"])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_light_broadcast_is_the_full_broadcast_on_every_rank(size, router_kind, seed):
    convs = [f"c{k}" for k in range(6)]

    def make_batches():
        rng = random.Random(seed * 100 + size)
        return [_batch(rng, 1, 3 * size, convs, size), _batch(rng, 1000, 2 * size, convs, size)]

    full, full_bytes = _run(False, size, router_kind, make_batches, max_active=8)
    light, light_bytes = _run(True, size, router_kind, make_batches, max_active=8)
    for r in range(size):
        assert light[r]["placement"] == full[r]["placement"] == full[0]["placement"], (
            f"rank {r} placement"
        )
        assert light[r]["owned"] == full[r]["owned"], f"rank {r} owner requests"
        assert light[r]["llm"] == full[r]["llm"], f"rank {r} LlmRequests"
    assert sum(len(v) for round_ in full[0]["placement"] for v in round_.values()) > 0
    assert (
        light_bytes < full_bytes / 10
    )  # the views are small; the full payload carries every prompt


def test_light_view_carries_only_its_fields():
    item = _request(random.Random(0), 7, conv="c", dp_rank=1, gen_only=True)
    light = light_request_queue_item(item)
    assert light.id == 7 and isinstance(light.request, LightExecutorRequest)
    assert light.request.num_input_tokens == item.request.num_input_tokens
    assert light.request.priority == item.request.priority
    assert light.request.request_type == item.request.request_type
    assert light.request.py_conversation_params.conversation_id == "c"
    assert light.request.py_scheduling_params.attention_dp_rank == 1
    with pytest.raises(AttributeError):
        light.request.input_token_ids
    with pytest.raises(AttributeError):
        light.request.anything_else = 1
    assert light_request_queue_item(RequestQueueItem(3)).request is None


# ------------------------------------------------------------------------------------------------------ safe_scatter


class _FakeMPIComm:
    """An in-process communicator of ``size`` ranks for root-first replay of Bcast / Scatterv."""

    class Rank:
        def __init__(self, world, rank):
            self.world, self.rank = world, rank
            self.cursor = 0

        def Get_rank(self):
            return self.rank

        def Get_size(self):
            return self.world.size

        def Bcast(self, buf, root=0):
            arr = buf[0]
            if self.rank == root:
                self.world.log.append(("bcast", arr.copy()))
            else:
                kind, data = self.world.log[self.cursor]
                self.cursor += 1
                assert kind == "bcast"
                arr[...] = data

        def Scatterv(self, send, recv, root=0):
            from mpi4py import MPI

            if self.rank == root:
                buf, counts, displs, _ = send
                assert recv is MPI.IN_PLACE
                self.world.log.append(
                    ("scatterv", [bytes(buf[d : d + c]) for c, d in zip(counts, displs)])
                )
            else:
                kind, parts = self.world.log[self.cursor]
                self.cursor += 1
                assert kind == "scatterv"
                arr = recv[0]
                arr[...] = np.frombuffer(parts[self.rank], dtype=np.uint8)

    def __init__(self, size):
        self.size, self.log = size, []
        self.ranks = [self.Rank(self, r) for r in range(size)]


@pytest.mark.parametrize("limit, chunk", [(None, 4 * 1024 * 1024), (64, 7), (1, 1)])
def test_safe_scatter_delivers_each_rank_its_object(monkeypatch, limit, chunk):
    pytest.importorskip("mpi4py")
    if limit is not None:
        monkeypatch.setattr(communicator, "_SCATTERV_MAX_TOTAL_BYTES", limit)
    size = 5
    objs = [{"root": True}, None, list(range(300)), "x" * 1000, ("t", 4)]
    world = _FakeMPIComm(size)
    got = [
        communicator.safe_scatter(
            world.ranks[r], objs if r == 0 else None, root=0, chunk_size=chunk
        )
        for r in range(size)
    ]
    assert got[0] is objs[0]
    assert got[1:] == objs[1:]


def test_safe_scatter_refuses_a_wrong_object_count_on_every_rank():
    pytest.importorskip("mpi4py")
    world = _FakeMPIComm(3)
    with pytest.raises(RuntimeError, match="Serialization failed"):
        communicator.safe_scatter(world.ranks[0], [1, 2], root=0)
    with pytest.raises(RuntimeError, match="Root rank failed"):
        communicator.safe_scatter(world.ranks[1], None, root=0)


# ---------------------------------------------------------------------------------------------- the enable decision


def _shape(router, **overrides):
    dist = SimpleNamespace(world_size=8, has_pp=False, cp_size=1, rank=0)
    base = dict(enable_attention_dp=True, dist=dist, _disable_mpi=False, adp_router=router)
    for key, value in overrides.items():
        if key in ("world_size", "has_pp", "cp_size"):
            setattr(dist, key, value)
        else:
            base[key] = value
    return SimpleNamespace(**base)


def test_enable_decision(monkeypatch):
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    dist = SimpleNamespace(tp_rank=0, tp_size=8, has_cp_helix=False)
    default = DefaultADPRouter(dist)
    conv = ConversationAwareADPRouter(dist, new_conv_placement="least_tokens")
    kv = object.__new__(KVCacheAwareADPRouter)
    decide = PyExecutor._adp_light_broadcast_enabled
    monkeypatch.delenv("TLLM_ADP_LIGHT_BROADCAST", raising=False)
    assert decide(_shape(default)) is False  # default off
    monkeypatch.setenv("TLLM_ADP_LIGHT_BROADCAST", "1")
    assert decide(_shape(default)) is True
    assert decide(_shape(conv)) is True
    assert decide(_shape(kv)) is False
    conv_prefix = ConversationAwareADPRouter(dist, new_conv_placement="least_tokens")
    conv_prefix.needs_prefix_matches = True
    assert decide(_shape(conv_prefix)) is False
    assert decide(_shape(default, enable_attention_dp=False)) is False
    assert decide(_shape(default, world_size=1)) is False
    assert decide(_shape(default, has_pp=True)) is False
    assert decide(_shape(default, cp_size=2)) is False
    assert decide(_shape(default, _disable_mpi=True)) is False
    monkeypatch.setenv("TLLM_ADP_LIGHT_BROADCAST", "0")
    assert decide(_shape(default)) is False
