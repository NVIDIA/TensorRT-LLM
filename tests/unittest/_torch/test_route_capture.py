# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for Router Replay (R3) capture.

These cover the pure-logic core (no GPU / no engine): the output-assembly
contract, prefix-cache position keying + store/read-back round trip, fail-closed
backend gating, and the opt-in config flags.
"""

import pytest
import torch

from tensorrt_llm._torch.route_capture import (
    ROUTE_CAPTURE_ATTR,
    RouteCapture,
    assert_capturable,
    get_active_route_capture,
)
from tensorrt_llm.inputs.prompt_embeds import build_prompt_embeds

pytestmark = pytest.mark.cpu_only
_L, _K = 4, 2  # small MoE-layer count / top-k for tests


def _row(v: int) -> torch.Tensor:
    """A distinct [L, K] int16 route row."""
    return torch.full((_L, _K), v, dtype=torch.int16)


def test_assemble_contract_keeps_every_captured_position():
    rc = RouteCapture(rank=0)
    # positions {0, 1, 2} are all complete, real captures -> assemble keeps
    # all of them: [0, max_pos] inclusive == 3 rows.
    rc._store[7] = {0: _row(10), 1: _row(11), 2: _row(12)}
    out = rc.assemble(7)
    assert out.shape == (3, _L, _K)
    assert out.dtype == torch.int16
    assert torch.equal(out[0], _row(10))
    assert torch.equal(out[1], _row(11))
    assert torch.equal(out[2], _row(12))


def test_assemble_none_when_empty():
    rc = RouteCapture(rank=0)
    assert rc.assemble(123) is None
    rc._store[1] = {0: _row(1)}  # only one position -> keep == 0 -> None
    assert rc.assemble(1) is None


def test_assemble_fail_closed_on_internal_gap():
    rc = RouteCapture(rank=0)
    # position 1 missing but position 2 present -> a genuine internal gap.
    rc._store[9] = {0: _row(1), 2: _row(3)}
    with pytest.raises(ValueError):
        rc.assemble(9)


def test_attach_routes_propagates_errors_and_attaches_once():
    class _Result:
        def __init__(self):
            self._additional_generation_outputs = None
            self.appended = []

        def append_additional_generation_outputs(self, name, value):
            self.appended.append((name, value))

    class _Req:
        def __init__(self, rid):
            self.py_request_id = rid
            self.py_return_routed_experts = True
            self.py_result = _Result()

    rc = RouteCapture(rank=0)
    # Incomplete store (a single position): nothing to attach yet -> keep the
    # store for a later call, no error.
    rc._store[5] = {0: _row(1)}
    rc.attach_routes(_Req(5))
    assert 5 in rc._store and 5 not in rc._attached
    # Internal gap: fail closed -- the error surfaces instead of the request
    # silently completing without routed_experts.
    rc._store[6] = {0: _row(1), 2: _row(3)}
    with pytest.raises(ValueError):
        rc.attach_routes(_Req(6))
    # Complete store: attached exactly once, then every per-request record
    # (store and attach marker) is released; a repeat call is a no-op.
    rc._store[7] = {0: _row(1), 1: _row(2)}
    req = _Req(7)
    rc.attach_routes(req)
    assert [name for name, _ in req.py_result.appended] == ["routed_experts"]
    assert req.py_result.appended[0][1].shape == (2, _L, _K)
    assert 7 not in rc._store and 7 not in rc._attached
    rc.attach_routes(req)
    assert len(req.py_result.appended) == 1
    # A later request reusing the id is not suppressed by the stale marker.
    rc._store[7] = {0: _row(5), 1: _row(6)}
    req2 = _Req(7)
    rc.attach_routes(req2)
    assert len(req2.py_result.appended) == 1


def test_abort_forward_disarms_without_staging():
    rc = RouteCapture(rank=0)
    rc._layout = [(1, 0), (2, 0)]  # armed by prepare() for a step that then failed
    rc.abort_forward()
    assert rc._layout is None
    rc.finish_forward()  # nothing armed -> no-op, no error
    assert rc._layout is None


def test_prefix_hashes_deterministic_across_requests():
    rc = RouteCapture(rank=0)
    toks = list(range(100, 164))  # 64-token shared prefix
    h1 = rc._hashes_for(1, toks, len(toks))
    h2 = rc._hashes_for(2, list(toks), len(toks))
    assert h1 == h2  # same prefix content -> same cumulative keys
    assert len(h1) == len(toks)
    assert len(set(h1)) == len(h1)  # cumulative hashes are position-distinct here


def test_prefix_store_and_readback_roundtrip():
    rc = RouteCapture(rank=0)
    toks = list(range(200, 232))  # 32-token prompt
    # Owner (rid=1) captured every prompt position.
    rc._store[1] = {p: _row(p) for p in range(len(toks))}
    rc._req_plen[1] = len(toks)
    hashes_owner = rc._hashes_for(1, toks, len(toks))
    rc._store_positions(1, hashes_owner)

    # A sibling (rid=2) sharing the same prefix computes the same keys, so every
    # position resolves to the owner's stored row -> read-back is exact.
    hashes_sib = rc._hashes_for(2, list(toks), len(toks))
    assert hashes_sib == hashes_owner
    for p in range(len(toks)):
        assert hashes_sib[p] in rc._shared
        assert torch.equal(rc._shared[hashes_sib[p]], _row(p))


def test_create_gating_and_fail_closed():
    common = dict(rank=0, model_engine=None)
    # Feature off -> no capturer at all.
    assert RouteCapture.create(**common, enabled=False, pp_size=1, is_spec_decode=False) is None
    # Supported path -> a capturer instance.
    rc = RouteCapture.create(**common, enabled=True, pp_size=1, is_spec_decode=False)
    assert isinstance(rc, RouteCapture)
    # Unsupported paths fail closed instead of returning wrong routes.
    with pytest.raises(RuntimeError):
        RouteCapture.create(**common, enabled=True, pp_size=2, is_spec_decode=False)
    with pytest.raises(RuntimeError):
        RouteCapture.create(**common, enabled=True, pp_size=1, is_spec_decode=True)


def test_active_capturer_is_looked_up_per_engine_forward():
    from tensorrt_llm._torch.utils import model_extra_attrs

    rc = RouteCapture(rank=0)
    assert get_active_route_capture() is None  # outside any forward
    with model_extra_attrs({ROUTE_CAPTURE_ATTR: rc}):  # this engine's forward
        assert get_active_route_capture() is rc
    with model_extra_attrs({}):  # an engine without Router Replay
        assert get_active_route_capture() is None
    assert get_active_route_capture() is None


def test_assert_capturable_gates_on_separated_routing():
    class _Sep:
        def _supports_load_balancer(self):
            return True

    class _Fused:
        def _supports_load_balancer(self):
            return False

    assert_capturable(_Sep())  # separated routing -> OK
    with pytest.raises(RuntimeError):
        assert_capturable(_Fused())  # fused -> fail closed


def test_sampling_params_return_routed_experts_flag():
    from tensorrt_llm.sampling_params import SamplingParams

    assert SamplingParams().return_routed_experts is False
    assert SamplingParams(return_routed_experts=True).return_routed_experts is True


def test_llm_args_enable_flag_present_and_defaults_false():
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

    fields = TorchLlmArgs.model_fields
    assert "enable_return_routed_experts" in fields
    assert fields["enable_return_routed_experts"].default is False


def test_completion_output_routed_experts_property():
    from tensorrt_llm.llmapi.engine_client.result import CompletionOutput

    # None when not present.
    assert CompletionOutput(index=0).routed_experts is None
    # Surfaces the single whole-sequence tensor from the transport list.
    routes = torch.zeros((5, _L, _K), dtype=torch.int16)
    out = CompletionOutput(index=0, additional_generation_outputs={"routed_experts": [routes]})
    assert out.routed_experts is not None
    assert out.routed_experts.shape == (5, _L, _K)
    assert torch.equal(out.routed_experts, routes)


# ---- SharedRouteCache bound + per-request gating -------------------------------


class _FakeResult:
    def __init__(self):
        self._additional_generation_outputs = None
        self.appended = []

    def append_additional_generation_outputs(self, name, value):
        self.appended.append((name, value))


class _FakeReq:
    """A finished request as attach_routes sees it."""

    def __init__(self, rid, flag=True):
        self.py_request_id = rid
        self.py_return_routed_experts = flag
        self.py_result = _FakeResult()


class _CtxReq(_FakeReq):
    """A scheduled context request whose first ``prepop`` prompt tokens hit the
    KV prefix cache (so only [prepop, len) run through the model)."""

    def __init__(self, rid, toks, prepop=0, flag=True):
        super().__init__(rid, flag)
        self.is_dummy = False
        self._toks = list(toks)
        self.py_prompt_len = len(toks)
        self.prepopulated_prompt_len = prepop
        self.context_current_position = prepop
        self.context_chunk_size = len(toks) - prepop

    def get_tokens(self, beam):
        return list(self._toks)


class _Batch:
    def __init__(self, ctx=(), gen=()):
        self.context_requests = list(ctx)
        self.generation_requests = list(gen)


def _publish(rc, rid, toks):
    """Owner ``rid`` captured every prompt position and publishes them."""
    rc._store[rid] = {p: _row(p) for p in range(len(toks))}
    rc._req_toks[rid] = list(toks)
    rc._req_plen[rid] = len(toks)
    hashes = rc._hashes_for(rid, list(toks), len(toks))
    rc._store_positions(rid, hashes)
    return hashes


def test_shared_cache_bounded_with_lru_eviction():
    from tensorrt_llm._torch.route_capture import _DEFAULT_SHARED_CAPACITY

    rc = RouteCapture(rank=0)
    assert rc._shared_cap == _DEFAULT_SHARED_CAPACITY
    rc.prepare(_Batch(), 32, shared_capacity=4)
    toks = list(range(100, 108))
    hashes = _publish(rc, 1, toks)
    assert len(rc._shared) == 4 and list(rc._shared) == hashes[4:]
    assert rc._pfx_evicted == 4
    # A read-back hit refreshes the entry: the next insert evicts the oldest
    # untouched key (hashes[5]), not the touched one (hashes[4]).
    assert rc._shared_get(hashes[4]) is not None
    _publish(rc, 9, [1])
    assert hashes[4] in rc._shared and hashes[5] not in rc._shared
    assert rc._shared_get(12345) is None
    # prepare() without a capacity keeps the current one; shrinking evicts at
    # once; a negative capacity is a programming error.
    rc.prepare(_Batch(), 32)
    assert rc._shared_cap == 4
    rc.prepare(_Batch(), 32, shared_capacity=2)
    assert len(rc._shared) == 2
    with pytest.raises(ValueError):
        rc.prepare(_Batch(), 32, shared_capacity=-1)


def test_shared_cache_zero_capacity_publishes_nothing():
    rc = RouteCapture(rank=0)
    rc.prepare(_Batch(), 32, shared_capacity=0)  # block reuse off
    _publish(rc, 1, list(range(8)))
    assert len(rc._shared) == 0


def test_prefix_hit_after_eviction_fills_missing_with_sentinel_not_gap():
    rc = RouteCapture(rank=0)
    rc.prepare(_Batch(), 32, shared_capacity=4)
    toks = list(range(100, 108))
    _publish(rc, 1, toks)  # positions 0..3 evicted, 4..7 still cached
    sib = _CtxReq(2, toks, prepop=6)  # KV prefix hit on the first 6 tokens
    rc.prepare(_Batch(ctx=[sib]), 32)
    assert rc._req_reused[2] == 6
    assert set(rc._store[2]) == {4, 5} and 2 not in rc._readback_done
    rc._store[2][6] = _row(6)  # this request's own captured rows
    rc._store[2][7] = _row(7)
    rc.attach_routes(sib)
    ((_, routes),) = sib.py_result.appended
    assert routes.shape == (8, _L, _K)
    assert bool((routes[:4] == -1).all())  # evicted reused positions -> sentinel
    assert torch.equal(routes[4], _row(4)) and torch.equal(routes[7], _row(7))
    assert rc._pfx_misses == 4
    # The sentinel is never published under the evicted keys.
    assert all(v is not rc._missing_row for v in rc._shared.values())
    assert 2 not in rc._store and 2 not in rc._req_reused


def test_attach_final_readback_fills_late_owner_without_sentinel():
    rc = RouteCapture(rank=0)
    rc.prepare(_Batch(), 32, shared_capacity=64)
    toks = list(range(200, 206))
    sib = _CtxReq(2, toks, prepop=4)
    rc.prepare(_Batch(ctx=[sib]), 32)  # owner has not published yet -> misses
    assert 2 not in rc._readback_done and not rc._store.get(2)
    _publish(rc, 1, toks)  # owner publishes later
    rc._store[2][4] = _row(4)
    rc._store[2][5] = _row(5)
    rc.attach_routes(sib)
    ((_, routes),) = sib.py_result.appended
    assert routes.shape == (6, _L, _K) and int(routes.min()) >= 0
    assert rc._pfx_misses == 0


class _ScopedCtxReq(_CtxReq):
    """A context request whose KV reuse key covers more than its token ids."""

    def __init__(self, rid, toks, prepop=0, lora_task_id=None, image=None, image_start=0, **attrs):
        super().__init__(rid, toks, prepop)
        self.lora_task_id = lora_task_id
        self.multimodal_hashes = None if image is None else [[image] * 8]
        self.multimodal_positions = None if image is None else [image_start]
        self.multimodal_lengths = None if image is None else [8]
        self.__dict__.update(attrs)


def _two_image_runs(second_image):
    """Two items whose runs start at positions 2 and 4 (item 0) and 6 (item 1)."""
    return {
        "multimodal_hashes": [[1] * 8, [second_image] * 8],
        "multimodal_positions": [2, 6],
        "multimodal_lengths": [2, 2],
        "multimodal_item_run_cu_offsets": [0, 2, 3],
        "multimodal_run_positions": [2, 4, 6],
        "multimodal_run_lengths": [1, 1, 2],
    }


def _split_image(last_run_length, num_items=1):
    """Runs at positions 2 (2 tokens) and 5 (``last_run_length`` tokens) of equal media.

    With ``num_items=2``, each run is a separate item with the same hash.
    """
    if num_items == 1:
        return {
            "multimodal_hashes": [[1] * 8],
            "multimodal_positions": [2],
            "multimodal_lengths": [2 + last_run_length],
            "multimodal_item_run_cu_offsets": [0, 2],
            "multimodal_run_positions": [2, 5],
            "multimodal_run_lengths": [2, last_run_length],
        }
    return {
        "multimodal_hashes": [[1] * 8, [1] * 8],
        "multimodal_positions": [2, 5],
        "multimodal_lengths": [2, last_run_length],
        "multimodal_item_run_cu_offsets": [0, 1, 2],
        "multimodal_run_positions": [2, 5],
        "multimodal_run_lengths": [2, last_run_length],
    }


def _prompt_embeds(late_row):
    """Rows for positions 2..11; the rows from position 4 on hold ``late_row``."""
    rows = torch.zeros(10, 2)
    rows[2:] = late_row
    return {"py_prompt_embeds": build_prompt_embeds([0] * 12, rows, [False] * 2 + [True] * 10)[1]}


def _run_prefill(rc, req, route_base):
    """Capture ``req``'s own rows past its KV hit and publish them as finish_forward does."""
    rc.prepare(_Batch(ctx=[req]), 4)
    for p in range(req.prepopulated_prompt_len, req.py_prompt_len):
        rc._store.setdefault(req.py_request_id, {})[p] = _row(route_base + p)
    rc._incremental_populate()


@pytest.mark.parametrize(
    "scope, other_scope, shared_positions",
    [
        # One image after 4 text tokens: only the text before it keys alike.
        ({"image": 1, "image_start": 4}, {"image": 2, "image_start": 4}, 4),
        # A text-only prompt keys alike with the text before an image.
        ({}, {"image": 2, "image_start": 4}, 4),
        # Without all of hashes, positions and lengths, the image does not key any position.
        ({}, {"image": 2, "image_start": 4, "multimodal_hashes": None}, 8),
        ({}, {"image": 2, "image_start": 4, "multimodal_positions": None}, 8),
        ({}, {"image": 2, "image_start": 4, "multimodal_lengths": None}, 8),
        # A LoRA task keys the whole prompt.
        ({"lora_task_id": 1}, {"lora_task_id": 2}, 0),
        # So does a cache salt.
        ({"cache_salt": "a"}, {"cache_salt": "b"}, 0),
        # Items start at their first run, found through the cumulative run offsets.
        (_two_image_runs(1), _two_image_runs(2), 6),
        # A prompt-embedding row keys its position, not its row index.
        (_prompt_embeds(1.0), _prompt_embeds(2.0), 4),
        # Equal media with another UUID: no position keys alike.
        ({"image": 1, "multimodal_uuids": ["a"]}, {"image": 1, "multimodal_uuids": ["b"]}, 0),
        # Equal media whose last run ends one token later: keys differ from the earlier end.
        (_split_image(2), _split_image(3), 7),
        # The same runs as one item or as two equal items: the second run's item offset differs.
        (_split_image(2), _split_image(2, num_items=2), 5),
        # Equal media one token longer, without run metadata: keys differ from the earlier end.
        ({"image": 1, "multimodal_lengths": [4]}, {"image": 1, "multimodal_lengths": [5]}, 4),
    ],
)
def test_prefix_hit_reads_back_only_routes_of_the_same_kv_key(scope, other_scope, shared_positions):
    rc = RouteCapture(rank=0)
    rc.prepare(_Batch(), 4, shared_capacity=64)
    toks = [5, 6, 7, 8] + [99] * 8  # equal token ids for every request below
    _run_prefill(rc, _ScopedCtxReq(1, toks, **scope), route_base=100)
    # Different media or adapter: no KV hit, so this request computes every route.
    _run_prefill(rc, _ScopedCtxReq(2, toks, **other_scope), route_base=200)
    # A sibling of request 2 hits its KV for 8 tokens and reads those routes back.
    sibling = _ScopedCtxReq(3, toks, prepop=8, **other_scope)
    rc.prepare(_Batch(ctx=[sibling]), 4)
    assert 3 in rc._readback_done
    for p in range(8):
        owner_base = 100 if p < shared_positions else 200
        assert torch.equal(rc._store[3][p], _row(owner_base + p)), p


def test_reused_request_id_reads_back_routes_of_its_new_kv_key():
    rc = RouteCapture(rank=0)
    rc.prepare(_Batch(), 4, shared_capacity=64)
    toks = [5, 6, 7, 8] + [99] * 8
    _run_prefill(rc, _ScopedCtxReq(1, toks, lora_task_id=1), route_base=100)
    _run_prefill(rc, _ScopedCtxReq(2, toks, lora_task_id=2), route_base=200)
    rc.free(1)
    # Request id 1 returns under request 2's adapter and hits its KV for 8 tokens.
    rc.prepare(_Batch(ctx=[_ScopedCtxReq(1, toks, prepop=8, lora_task_id=2)]), 4)
    for p in range(8):
        assert torch.equal(rc._store[1][p], _row(200 + p)), p


def test_internal_gap_at_or_above_reused_prefix_still_raises():
    rc = RouteCapture(rank=0)
    rc._store[3] = {0: _row(1), 1: _row(2), 3: _row(4)}
    rc._req_reused[3] = 2  # positions >= 2 were scheduled for capture
    with pytest.raises(ValueError):
        rc.attach_routes(_FakeReq(3))


def test_evicted_entry_survives_for_in_flight_reader():
    rc = RouteCapture(rank=0)
    rc.prepare(_Batch(), 32, shared_capacity=4)
    toks = list(range(100, 108))
    _publish(rc, 1, toks)
    sib = _CtxReq(2, toks, prepop=6)
    rc.prepare(_Batch(ctx=[sib]), 32)  # reads back positions 4, 5 by reference
    _publish(rc, 5, list(range(500, 504)))  # evicts the owner's remaining keys
    assert torch.equal(rc._store[2][4], _row(4)) and torch.equal(rc._store[2][5], _row(5))


def test_clear_shared_resets_bounded_cache_but_keeps_capacity():
    rc = RouteCapture(rank=0)
    rc.prepare(_Batch(), 32, shared_capacity=4)
    _publish(rc, 1, list(range(8)))
    rc.clear_shared()
    assert len(rc._shared) == 0 and rc._shared_cap == 4 and rc._pfx_evicted == 4
    _publish(rc, 2, list(range(3)))
    assert len(rc._shared) == 3


def test_clear_shared_marks_open_requests_stale():
    rc = RouteCapture(rank=0)
    rc.prepare(_Batch(), 32, shared_capacity=64)
    toks = list(range(10, 14))
    # Request 1 holds pre-reset routes with an open KV cache; request 2 is open
    # only in KV cache (no forward yet); request 3 is a stale prefix-hit reader;
    # request 5 had its old KV cache closed before reset (e.g. for recompute).
    _publish(rc, 1, toks)
    rc._store[3] = {4: _row(30)}
    rc._req_toks[3] = list(toks) + [99]
    rc._req_plen[3] = 5
    rc._req_reused[3] = 4
    recompute_toks = list(range(70, 74))
    _publish(rc, 5, recompute_toks)
    rc.prepare_recompute(5)

    rc.clear_shared(open_request_ids=[1, 2, 3])
    assert not rc._shared
    assert rc._stale_rids == {1, 2, 3}

    # Stale held owner (1) and open-only request (2) never publish pre-reset routes.
    rc._incremental_populate()
    assert not rc._shared
    rc._store[2] = {p: _row(20 + p) for p in range(4)}
    rc._req_toks[2] = list(toks)
    rc._req_plen[2] = 4
    rc._incremental_populate()
    rc.attach_routes(_FakeReq(1, flag=False))
    rc.attach_routes(_FakeReq(2, flag=False))
    assert not rc._shared

    # Recomputed request (5) keeps its original pre-reset routes in _store while
    # publishing fresh post-reset replay routes to SharedRouteCache.
    replay_req = _CtxReq(5, recompute_toks + [74], prepop=0)
    rc.prepare(_Batch(ctx=[replay_req]), 32)
    rc.commit(
        torch.stack([_row(50 + p) for p in range(5)]).to(torch.int32),
        rc._layout,
    )
    rc._incremental_populate()
    recompute_hashes = rc._hashes_for(5, recompute_toks + [74], 5)
    assert all(h in rc._shared for h in recompute_hashes)
    hit_reader = _CtxReq(6, recompute_toks + [74, 88], prepop=5)
    rc._store[6] = {5: _row(60)}
    rc.prepare(_Batch(ctx=[hit_reader]), 32)
    rc.attach_routes(hit_reader)
    ((_, hit_routes),) = hit_reader.py_result.appended
    for p in range(5):
        assert torch.equal(hit_routes[p], _row(50 + p))
    rc.attach_routes(replay_req)
    ((_, replay_routes),) = replay_req.py_result.appended
    assert replay_routes.shape == (5, _L, _K)
    for p in range(4):
        assert torch.equal(replay_routes[p], _row(p))
    assert torch.equal(replay_routes[4], _row(54))

    # Post-reset owner (4) publishes fresh routes under the same prefix.
    hashes = _publish(rc, 4, toks)
    assert all(h in rc._shared for h in hashes)

    # Stale reader (3) must not read back post-reset owner's rows; missing
    # reused positions become -1 on attach.
    stale_reader = _CtxReq(3, toks + [99], prepop=4)
    rc.prepare(_Batch(ctx=[stale_reader]), 32)
    assert set(rc._store[3]) == {4}
    rc.attach_routes(stale_reader)
    ((_, routes),) = stale_reader.py_result.appended
    assert routes.shape == (5, _L, _K)
    assert torch.all(routes[:4] == -1)
    assert torch.equal(routes[4], _row(30))

    # Freed and reused request id (1) publishes normally after free().
    assert 1 not in rc._stale_rids
    new_toks = list(range(50, 54))
    new_hashes = _publish(rc, 1, new_toks)
    assert all(h in rc._shared for h in new_hashes)

    # Calling clear_shared() without open_request_ids keeps V1 behavior unchanged.
    rc.clear_shared()
    assert not rc._shared
    again_hashes = _publish(rc, 1, new_toks)
    assert all(h in rc._shared for h in again_hashes)


def test_free_suppresses_pending_copier_rows():
    from tensorrt_llm._torch.route_capture import RouteCopier

    rc = RouteCapture(rank=0)
    pending_layout = [(1, 0), (2, 0), (1, 1)]
    copier = RouteCopier.__new__(RouteCopier)
    copier._pending = [(0, pending_layout, 3)]
    rc._copier = copier
    rc._store[1] = {0: _row(1)}
    rc._stale_rids.add(1)

    rc.free(1)
    assert 1 not in rc._store and 1 not in rc._stale_rids
    assert pending_layout == [(None, -1), (2, 0), (None, -1)]
    rc.commit(torch.stack([_row(9), _row(8), _row(7)]).to(torch.int32), pending_layout)
    assert 1 not in rc._store
    assert torch.equal(rc._store[2][0], _row(8))


def test_prepare_recompute_drains_pending_resets_decode_and_handles_prefix_hit():
    class _FakeEvent:
        def query(self):
            return True

        def synchronize(self):
            pass

    from tensorrt_llm._torch.route_capture import RouteCopier

    rc = RouteCapture(rank=0)
    rc.prepare(_Batch(), 32, shared_capacity=64)
    prompt = [10, 11, 12, 13]

    # Initial prefill + one decode step under old weights (decode row pending in copier).
    req = _CtxReq(1, prompt, prepop=0)
    rc.prepare(_Batch(ctx=[req]), 32)
    rc.commit(torch.stack([_row(10 + p) for p in range(4)]).to(torch.int32), rc._layout)
    rc._incremental_populate()

    rc.prepare(_Batch(gen=[req]), 32)
    assert rc._layout == [(1, 4)] and rc._gen_count[1] == 1
    copier = RouteCopier.__new__(RouteCopier)
    copier._ring = [torch.stack([_row(14)]).to(torch.int32)]
    copier._d2h = [_FakeEvent()]
    copier._pending = [(0, list(rc._layout), 1)]
    copier._last_d2h = None
    rc._copier = copier

    # Recompute drains the pending decode row before clearing the shared cache.
    rc.prepare_recompute(1)
    assert not copier._pending
    assert torch.equal(rc._store[1][4], _row(14))
    assert 1 not in rc._gen_count
    rc.clear_shared(open_request_ids=[])

    # Another post-reset request populates the 4-token prompt prefix under new weights.
    post_owner = _CtxReq(2, prompt, prepop=0)
    rc.prepare(_Batch(ctx=[post_owner]), 32)
    rc.commit(torch.stack([_row(80 + p) for p in range(4)]).to(torch.int32), rc._layout)
    rc._incremental_populate()

    # Recomputed request replays [p0..p3, g0, g1] with a prefix hit on [0..4),
    # then runs one post-recompute decode step at position 6.
    replay = _CtxReq(1, prompt + [100, 101], prepop=4)
    rc.prepare(_Batch(ctx=[replay]), 32)
    assert rc._layout == [(1, 4), (1, 5)]
    rc.commit(torch.stack([_row(94), _row(95)]).to(torch.int32), rc._layout)
    rc._incremental_populate()

    # SharedRouteCache holds fresh routes for both the hit prefix and computed tail.
    hashes = rc._hashes_for(1, prompt + [100, 101], 6)
    for p in range(4):
        assert torch.equal(rc._shared[hashes[p]], _row(80 + p))
    assert torch.equal(rc._shared[hashes[4]], _row(94))
    assert torch.equal(rc._shared[hashes[5]], _row(95))

    # Decode counter restarted at 0 so the next decode lands at new_prompt_len (6).
    rc.prepare(_Batch(gen=[replay]), 32)
    assert rc._layout == [(1, 6)]
    rc.commit(torch.stack([_row(96)]).to(torch.int32), rc._layout)

    # Attached routes preserve original old-weight rows [0..4] and append new rows [5..6].
    rc.attach_routes(replay)
    ((_, routes),) = replay.py_result.appended
    assert routes.shape == (7, _L, _K)
    for p in range(5):
        assert torch.equal(routes[p], _row(10 + p))
    assert torch.equal(routes[5], _row(95))
    assert torch.equal(routes[6], _row(96))
    assert 1 not in rc._recompute_shared


def test_prepare_recompute_mid_chunked_prefill_and_multi_refit():
    rc = RouteCapture(rank=0)
    rc.prepare(_Batch(), 32, shared_capacity=64)
    prompt = [20, 21, 22, 23, 24, 25]

    # Mid-chunked-prefill recompute (only chunk [0..3) of 6-token prompt ran,
    # no token sampled yet): abandoned W0 chunk is dropped so W1 owns [0..6).
    chunk0 = _CtxReq(1, prompt, prepop=0)
    chunk0.context_current_position = 0
    chunk0.context_chunk_size = 3
    rc.prepare(_Batch(ctx=[chunk0]), 32)
    assert rc._layout == [(1, 0), (1, 1), (1, 2)]
    rc.commit(torch.stack([_row(10 + p) for p in range(3)]).to(torch.int32), rc._layout)
    rc._incremental_populate()

    rc.prepare_recompute(1)
    assert 1 not in rc._store and 1 not in rc._recompute_shared
    rc.clear_shared(open_request_ids=[])

    # Full prefill under W1 produces first generated token -> positions [0..6) locked in.
    w1_prefill = _CtxReq(1, prompt, prepop=0)
    rc.prepare(_Batch(ctx=[w1_prefill]), 32)
    rc.commit(torch.stack([_row(20 + p) for p in range(6)]).to(torch.int32), rc._layout)
    rc._incremental_populate()

    # Refit #2 + recompute -> W2 starts chunked replay of 7-token prompt [0..4),
    # then Refit #3 + recompute interrupts mid-replay before pos 6 runs!
    rc.prepare_recompute(1)
    rc.clear_shared(open_request_ids=[])
    w2_chunk0 = _CtxReq(1, prompt + [100], prepop=0)
    w2_chunk0.context_current_position = 0
    w2_chunk0.context_chunk_size = 4
    rc.prepare(_Batch(ctx=[w2_chunk0]), 32)
    rc.commit(torch.stack([_row(30 + p) for p in range(4)]).to(torch.int32), rc._layout)
    rc._incremental_populate()

    # Mid-replay recompute must keep original W1 routes [0..5] while dropping
    # the abandoned W2 replay chunk from _recompute_shared.
    rc.prepare_recompute(1)
    assert set(rc._store[1]) == set(range(6))
    assert rc._recompute_shared[1] == {}
    rc.clear_shared(open_request_ids=[])

    # W3 completes full replay [0..7) and decodes pos 7.
    w3_replay = _CtxReq(1, prompt + [100], prepop=0)
    rc.prepare(_Batch(ctx=[w3_replay]), 32)
    rc.commit(torch.stack([_row(40 + p) for p in range(7)]).to(torch.int32), rc._layout)
    rc._incremental_populate()

    hashes = rc._hashes_for(1, prompt + [100], 7)
    for p in range(7):
        assert torch.equal(rc._shared[hashes[p]], _row(40 + p))

    rc.prepare(_Batch(gen=[w3_replay]), 32)
    assert rc._layout == [(1, 7)]
    rc.commit(torch.stack([_row(47)]).to(torch.int32), rc._layout)

    rc.attach_routes(w3_replay)
    ((_, routes),) = w3_replay.py_result.appended
    assert routes.shape == (8, _L, _K)
    for p in range(6):
        assert torch.equal(routes[p], _row(20 + p))  # W1 routes (abandoned W0 & W2 dropped)
    assert torch.equal(routes[6], _row(46))  # W3 route for replay tail
    assert torch.equal(routes[7], _row(47))  # W3 route for decode


def test_attach_routes_opt_out_frees_store_and_feeds_shared_cache():
    rc = RouteCapture(rank=0)
    rc.prepare(_Batch(), 32, shared_capacity=64)
    toks = list(range(300, 304))
    rc._store[8] = {p: _row(p) for p in range(4)}
    rc._req_toks[8] = list(toks)
    rc._req_plen[8] = 4
    rc._gen_count[8] = 0
    req = _FakeReq(8, flag=False)
    rc.attach_routes(req)
    assert req.py_result.appended == []
    assert 8 not in rc._store and 8 not in rc._req_toks
    assert 8 not in rc._gen_count and 8 not in rc._attached
    hashes = rc._hashes_for(99, toks, 4)
    assert all(h in rc._shared for h in hashes)  # prompt rows published for reuse
    rc.attach_routes(req)  # revisit after the release is a no-op
    assert req.py_result.appended == []


def test_opt_out_owner_feeds_opt_in_prefix_hit():
    rc = RouteCapture(rank=0)
    rc.prepare(_Batch(), 32, shared_capacity=64)
    toks = list(range(300, 304))
    rc._store[8] = {p: _row(p) for p in range(4)}
    rc._req_toks[8] = list(toks)
    rc._req_plen[8] = 4
    rc.attach_routes(_FakeReq(8, flag=False))
    # An opted-in sibling reuses the whole prompt (+1 new token): every reused
    # position comes from the cache the opted-out owner filled.
    sib = _CtxReq(2, toks + [999], prepop=4)
    rc.prepare(_Batch(ctx=[sib]), 32)
    assert set(rc._store[2]) == {0, 1, 2, 3} and 2 in rc._readback_done
    rc._store[2][4] = _row(4)
    rc.attach_routes(sib)
    ((_, routes),) = sib.py_result.appended
    assert routes.shape == (5, _L, _K) and int(routes.min()) >= 0
    assert rc._pfx_misses == 0
