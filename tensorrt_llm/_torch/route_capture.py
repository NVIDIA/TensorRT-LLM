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
"""Router Replay (R3) capture — CUDA-graph-capable (device buffer + async D2H).

Captures, per request, the PRE-EPLB *logical* top-k expert ids that the MoE
router actually selected, so a trainer can replay exactly those routes and
eliminate the train/infer routing mismatch.

Method: Ma et al., "Stabilizing MoE Reinforcement Learning by Aligning Training
and Inference Routers" (arXiv:2510.11370) — Rollout Routing Replay (R3).

Design:

  1. RouteCapture — capture + per-request store + output.
     * ``capture(layer_id, topk_ids)`` is a one-line **device-buffer write**
       hooked in ``moe_scheduler.py`` right after ``routing_method.apply()``
       (pre-EPLB). It runs INSIDE the CUDA graph, so graphed decode steps are
       captured (a Python-side ``.cpu()`` hook would neither be capturable nor
       fire during graph replay). No sync on the forward path.
     * ``prepare(scheduled_batch)`` builds the row -> (req_id, abs_pos) layout
       from the scheduler's clean request/position layout each forward.
     * ``attach_routes(request)`` assembles [S-1, L, K] on finish.

  2. RouteCopier — one **non-blocking D2H per step** on a side stream into a
     pinned host ring, event-gated commit into the store. Because the in-graph
     write target address is fixed at capture time, there is a single device
     buffer; the next step's forward must not overwrite it until the prior D2H
     has read it -> a cross-stream ``wait_event`` (GPU-side, no host sync).

  3. SharedRouteCache — cross-request prefix reuse: on a prefix-cache hit the
     hit tokens are not recomputed (no MoE, no capture), so their routes are read
     back from a position-keyed cache; invalidated with the KV on
     ``reset_prefix_cache``. Bounded LRU sized to the KV pool's token capacity;
     a reused position whose route was evicted is emitted as -1 (the consumer
     sentinel below), never as an error.

Enable: ``LlmArgs.enable_return_routed_experts`` (engine: turns capture on) +
``SamplingParams.return_routed_experts`` (per request: attaches the routes to
that request's output; every request is still captured so the SharedRouteCache
stays complete for opted-in requests that prefix-hit other requests' KV blocks).
Correct with CUDA graphs,
prefix caching, and the overlap scheduler all ON. CUTLASS / DeepGemm separated
routing only; fused backends fail closed (``assert_capturable``).
"""

import hashlib
from collections import OrderedDict
from typing import Dict, Iterable, List, Optional, Set, Tuple

import torch

from tensorrt_llm._torch.host_completion import host_completion_event
from tensorrt_llm._torch.utils import get_model_extra_attrs
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger

# Consumer contract (trainer-side replay): -1 => genuinely missing route
# (fail-closed). Final/padding positions are filled by the consumer's own
# pad-and-align step; this module never emits a dummy expert id for them.
_MISSING = -1

# SharedRouteCache bound used only when the executor cannot report the KV pool
# token capacity (normal path: max_num_blocks * tokens_per_block via prepare()).
_DEFAULT_SHARED_CAPACITY = 1 << 18

# FNV-1a cumulative rolling hash for prefix-cache keys (position-granular): the
# key for position p is a hash of tokens[:p+1], computed incrementally in O(len).
# tuple/int hashing is not PYTHONHASHSEED-salted, and this is fully deterministic.
_FNV_OFF = 1469598103934665603
_FNV_PRIME = 1099511628211
_MASK64 = (1 << 64) - 1


def _fnv_mix(acc: int, value: int) -> int:
    return ((acc ^ (value & _MASK64)) * _FNV_PRIME) & _MASK64


def _digest_word(data: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")


_RUN_END = _digest_word(b"multimodal run end")


def _multimodal_runs(req) -> List[Tuple[list, Optional[str], int, int, int]]:
    """Return ``(item hash, item UUID, position, length, item-local offset)`` for each run.

    The KV cache keys multimodal tokens only when the hashes, positions and lengths are all
    set. It uses the run metadata when the request has it. Otherwise, each item is one run.
    """
    item_hashes = getattr(req, "multimodal_hashes", None)
    positions = getattr(req, "multimodal_positions", None)
    lengths = getattr(req, "multimodal_lengths", None)
    if item_hashes is None or positions is None or lengths is None:
        return []
    uuids = getattr(req, "multimodal_uuids", None)
    uuids = list(uuids) if uuids is not None else []
    run_offsets = getattr(req, "multimodal_item_run_cu_offsets", None)
    run_positions = getattr(req, "multimodal_run_positions", None)
    run_lengths = getattr(req, "multimodal_run_lengths", None)
    runs = []
    for item, item_hash in enumerate(item_hashes):
        uuid = uuids[item] if item < len(uuids) else None
        if run_offsets is None or run_positions is None or run_lengths is None:
            runs.append((item_hash, uuid, int(positions[item]), int(lengths[item]), 0))
            continue
        item_offset = 0
        for run in range(int(run_offsets[item]), int(run_offsets[item + 1])):
            run_length = int(run_lengths[run])
            runs.append((item_hash, uuid, int(run_positions[run]), run_length, item_offset))
            item_offset += run_length
    return runs


def _reuse_scope(req) -> Optional[Tuple[int, Dict[int, List[int]]]]:
    """Return what keys ``req``'s prompt KV for block reuse besides its token ids.

    Block reuse keys the whole prompt by its LoRA task and cache salt. It keys each
    multimodal run by its item digest, item UUID, item-local offset, position and length. It
    keys each prompt-embedding row by its digest at its position. Two prompts with equal token
    ids can thus reuse different KV, and so carry different routes.

    Returns:
        ``(seed, extras)``: the hash seed and the words to mix in after the token at each such
        position. None when the token ids alone key the prompt.
    """
    seed = _FNV_OFF
    lora_task_id = getattr(req, "lora_task_id", None)
    cache_salt = getattr(req, "cache_salt", None)
    if lora_task_id is not None or cache_salt is not None:
        seed = _fnv_mix(seed, _digest_word(repr((lora_task_id, cache_salt)).encode()))
    extras: Dict[int, List[int]] = {}
    for item_hash, uuid, start, length, item_offset in _multimodal_runs(req):
        digest = b"".join(int(c).to_bytes(4, "big", signed=True) for c in item_hash)
        run_key = digest + repr((uuid, item_offset)).encode()
        extras.setdefault(start, []).append(_digest_word(run_key))
        extras.setdefault(start + length, []).append(_RUN_END)
    prompt_embeds = getattr(req, "py_prompt_embeds", None)
    if prompt_embeds is not None:
        for row, position in enumerate(prompt_embeds.positions.tolist()):
            extras.setdefault(int(position), []).append(_digest_word(prompt_embeds.row_digest(row)))
    if seed == _FNV_OFF and not extras:
        return None
    return seed, extras


# Key under which the owning model engine registers its capturer in the
# per-forward model extra attrs (the same channel that carries ``moe_layers``),
# so the MoE routing hook reaches the capturer of the engine whose forward is
# running -- no process-wide state, so several engines/models can coexist.
ROUTE_CAPTURE_ATTR = "route_capture"


def get_active_route_capture() -> Optional["RouteCapture"]:
    """The capturer of the model engine whose forward is currently running.

    Reads the per-forward model extra attrs set by ``ModelEngine.forward``;
    ``None`` outside a forward or when Router Replay is disabled for that engine.
    """
    attrs = get_model_extra_attrs()
    if not attrs:
        return None
    return attrs.get(ROUTE_CAPTURE_ATTR)


class RouteCopier:
    """One non-blocking D2H per step (side stream) + event-gated commit.

    Single device buffer (its address is fixed at graph-capture time), pinned
    host ring of ``ring`` slots. ``stage`` copies the step's valid rows to a
    host slot without host sync; ``drain`` commits slots whose copy has landed;
    ``wait_before_overwrite`` makes the next forward wait on the last D2H so it
    cannot clobber the single device buffer mid-copy.
    """

    def __init__(self, device: torch.device, shape: Tuple[int, int, int], ring: int = 3) -> None:
        self._device = device
        self._stream = torch.cuda.Stream(device=device)
        self._ring = [
            torch.empty(shape, dtype=torch.int32, pin_memory=prefer_pinned()) for _ in range(ring)
        ]
        # Per-slot events, re-recorded each time the slot is used (no per-step
        # Event allocation on the hot path).
        self._fwd_done: List[torch.cuda.Event] = [torch.cuda.Event() for _ in range(ring)]
        self._d2h: List[torch.cuda.Event] = [host_completion_event("result") for _ in range(ring)]
        # (slot, layout, n): staged copies whose rows are not yet committed.
        self._pending: List[Tuple[int, list, int]] = []
        self._slot = 0
        self._last_d2h: Optional[torch.cuda.Event] = None

    def _slot_pending(self, slot: int) -> bool:
        return any(p[0] == slot for p in self._pending)

    def stage(self, buf: torch.Tensor, n: int, layout: list, commit_cb) -> None:
        """Copy this step's ``n`` valid rows of ``buf`` into the next host slot.

        A slot is never overwritten while a staged copy of it is still pending:
        landed copies are committed first (event-gated, no host sync), and the
        rare still-in-flight case is synchronized and committed before reuse.
        Otherwise a later ``drain`` would commit the new rows under the old
        layout.
        """
        if n <= 0:
            return
        self.drain(commit_cb)
        slot = self._slot
        if self._slot_pending(slot):  # ring wrapped onto an unfinished copy -- rare
            self._d2h[slot].synchronize()
            self.drain(commit_cb)
        fwd_done = self._fwd_done[slot]
        fwd_done.record(torch.cuda.current_stream(self._device))  # forward finished writing buf
        self._stream.wait_event(fwd_done)  # side stream waits for the forward
        d2h = self._d2h[slot]
        with torch.cuda.stream(self._stream):
            self._ring[slot][:n].copy_(buf[:n], non_blocking=True)
            d2h.record(self._stream)
        self._last_d2h = d2h
        self._pending.append((slot, list(layout), n))
        self._slot = (slot + 1) % len(self._ring)

    def wait_before_overwrite(self) -> None:
        # The single device buffer is about to be overwritten by the next
        # forward -- serialize AFTER the last D2H read it (GPU-side, no host sync).
        if self._last_d2h is not None:
            torch.cuda.current_stream(self._device).wait_event(self._last_d2h)

    def drop_request(self, req_id: int) -> None:
        """Suppress any staged (not yet committed) rows for ``req_id``."""
        for _, layout, _ in self._pending:
            for i, (rid, _) in enumerate(layout):
                if rid == req_id:
                    layout[i] = (None, -1)

    def drain(self, commit_cb, force: bool = False) -> None:
        still = []
        for slot, layout, n in self._pending:
            ev = self._d2h[slot]
            if force or ev.query():
                if force and not ev.query():
                    ev.synchronize()
                commit_cb(self._ring[slot][:n], layout)
            else:
                still.append((slot, layout, n))
        self._pending = still


class RouteCapture:
    """Per-request store of pre-EPLB logical top-k, keyed by absolute position.

    Write-once per (request, position): a re-prefill / recompute must never
    overwrite an already-committed position -- KV is a recomputable cache, the
    store is immutable history. Each committed position holds the full [L, K]
    (all MoE layers for that token, filled in one forward).

    One instance per ``ModelEngine`` (``model_engine.route_capture``),
    built by ``RouteCapture.create``; the engine exposes it to the MoE routing
    hook through its model extra attrs (see ``get_active_route_capture``).
    """

    @classmethod
    def create(
        cls,
        *,
        rank: int,
        model_engine,
        enabled: bool,
        pp_size: int,
        is_spec_decode: bool,
    ) -> Optional["RouteCapture"]:
        """Build the engine's capturer, or ``None`` when Router Replay is off.

        Fails closed on paths this capture cannot attribute correctly: pipeline
        parallelism (routes live on the last PP stage only) and speculative
        decoding / MTP (accepted-token remap not handled). All flags are passed
        explicitly so this does not depend on engine attribute initialization
        order.
        """
        if not enabled:
            return None
        if pp_size > 1 or is_spec_decode:
            raise RuntimeError(
                "[R3] enable_return_routed_experts is not supported with "
                f"pipeline parallelism (pp_size={pp_size}) or speculative decoding "
                f"(is_spec_decode={is_spec_decode}); disable one of them or the feature."
            )
        return cls(rank=rank, model_engine=model_engine)

    # ------------------------------------------------------------------ #
    #  Per-forward hooks -- the MoE forward and py_executor call these
    # ------------------------------------------------------------------ #
    def set_iter(self, iter_id: int) -> None:
        self._iter_id = iter_id

    def capture(
        self, layer_id: int, token_selected_experts: torch.Tensor, row_offset: int = 0
    ) -> None:
        """Hook from moe_scheduler after ``routing_method.apply()`` (separated,
        pre-EPLB). ``token_selected_experts`` is [num_rows, top_k] int32 in
        scheduler token order == the current-forward layout order; ``row_offset``
        is the first forward row of this MoE chunk (a multi-chunk MoE forward
        calls the hook once per chunk with chunk-local rows). Runs inside the
        CUDA graph -- a pure device write, no sync, no ``.cpu()``. ``layer_id``
        (``moe.layer_idx``) and ``row_offset`` are Python ints, constant at
        capture time, so the slice write is baked into the captured graph.

        NOT gated on ``_layout``: the buffer write must be *recorded into the
        CUDA graph during capture* (graph capture runs in model_engine warmup,
        where py_executor's ``prepare`` has not set ``_layout``). Gating the
        write on ``_layout`` would skip it at capture time -> the replayed graph
        would never write the buffer -> graphed decode routes lost. The write is
        layout-independent (it just dumps router output in forward row order);
        ``_layout`` only gates the later per-row commit."""
        self._capture(int(layer_id), token_selected_experts, int(row_offset))

    def prepare(
        self,
        scheduled_batch,
        tokens_per_block: int = 0,
        shared_capacity: Optional[int] = None,
    ) -> None:
        if tokens_per_block and tokens_per_block > 0:
            self._tpb = int(tokens_per_block)
        if shared_capacity is not None:
            self._set_shared_cap(int(shared_capacity))
        if not getattr(self, "_tpb_warned", False):
            self._tpb_warned = True
            logger.debug(f"[R3][pfx] prepare tpb={self._tpb} shared_cap={self._shared_cap}")
        # _prepare first (records per-request prompt tokens/hashes), then
        # readback (uses them to fill hit prefixes from the cache).
        self._prepare(scheduled_batch)
        self._readback_prefix(scheduled_batch)

    def clear_shared(self, open_request_ids: Optional[Iterable[int]] = None) -> None:
        """Hook from py_executor.reset_prefix_cache: route validity == KV
        validity, so when the KV reuse state is reset the cached routes must be
        dropped too (the capacity and the diagnostic counters persist).

        When ``open_request_ids`` is supplied (KV cache manager V2), only
        requests whose KV caches remain open across the reset are marked stale
        so they neither re-publish pre-reset routes nor read back rows computed
        after the reset. Requests whose old KV caches were closed (e.g. for
        recompute) stay eligible to publish fresh routes on their next prefill."""
        self._shared.clear()
        self._readback_done.clear()
        self._prefix_populated.clear()
        self._pop_cursor.clear()
        if open_request_ids is not None:
            self._stale_rids = set(open_request_ids)

    def reset_forward_hot_reload_state(self) -> None:
        """Drained hot-reload boundary reset: finish and discard outstanding async
        copies and retired/unfinished per-request rows so pre-reload routes can
        never repopulate ``SharedRouteCache``, while keeping the fixed-address
        capture buffer and copier intact for recaptured CUDA graphs."""
        if self._copier is not None:
            self._copier.drain(lambda _rows, _layout: None, force=True)
        if self._buf is not None:
            # Invalidate the fixed-address device buffer in place so an incomplete
            # candidate capture can never copy pre-reload expert IDs into _store.
            self._buf.fill_(_MISSING)
        self._layout = None
        self._had_context = False
        self._store.clear()
        self._gen_count.clear()
        self._req_toks.clear()
        self._req_plen.clear()
        self._req_hashes.clear()
        self._req_scope.clear()
        self._req_reused.clear()
        self._attached.clear()
        self._stale_rids.clear()
        self._recompute_shared.clear()
        self.clear_shared()

    def finish_forward(self) -> None:
        self._finish_forward()

    def abort_forward(self) -> None:
        """Error-path counterpart of ``finish_forward`` (py_executor calls it when
        the forward raises): nothing is staged, the armed layout is dropped so the
        next forward starts clean. Per-request bookkeeping is deliberately left
        as is -- this step's positions simply stay missing, and ``assemble`` fails
        closed on them instead of shifting later rows onto the wrong positions."""
        self._layout = None

    def attach_routes(self, request) -> None:
        """Called from py_executor._handle_responses when a request finishes:
        assemble its routes and append them so they surface on
        ``CompletionOutput.routed_experts`` (backed by
        ``additional_generation_outputs["routed_experts"]``).

        Force-drain the copier first so the finishing request's last decode
        step (whose D2H was just issued this step) is committed before assemble.

        attach_routes can fire MULTIPLE times for the same finished request
        (_handle_responses revisits it). Attach + free EXACTLY ONCE, and only
        once assemble succeeds: on an incomplete store (assemble None) do NOT
        free -- retry on a later call. Freeing eagerly corrupts the store.
        After ``free`` the store is empty, so a repeated call is a no-op
        (``assemble`` returns None); ``_attached`` only guards the window
        between attaching and freeing.

        KV-reused prompt positions (below ``prepopulated_prompt_len``) are never
        run through MoE here; whatever the SharedRouteCache cannot provide for
        them by now (evicted, or KV that this engine never routed) is emitted as
        the documented -1 sentinel. A missing position at or above that length
        was scheduled for capture and is still an internal gap (``assemble``
        raises).

        Requests with ``SamplingParams.return_routed_experts=False`` get nothing
        attached; their prompt rows are still published to the SharedRouteCache
        and their store is freed here.

        Errors are NOT swallowed here: an internal gap in the store (assemble
        raises ValueError) or a failed copy drain means the routes would be
        wrong, so the exception propagates to the executor instead of the
        request silently completing without ``routed_experts``."""
        if request.py_request_id in self._attached:
            return
        if self._copier is not None:
            self._copier.drain(self.commit, force=True)
        rid = request.py_request_id
        if not request.py_return_routed_experts:
            # Opted out (SamplingParams.return_routed_experts=False): nothing is
            # attached, but the captured prompt rows still feed the
            # SharedRouteCache (a later opted-in request may prefix-hit this
            # request's KV blocks) and the store is released. Revisits after the
            # release are no-ops.
            if rid not in self._store and rid not in self._req_toks:
                return
            self._populate_prefix(request, rid)
            self.free(rid)
            return
        pyr = getattr(request, "py_result", None)
        if pyr is None:
            return
        self._final_readback(rid)
        self._fill_prefix_misses(rid)
        routes = self.assemble(rid)
        if routes is None:
            return  # incomplete store: keep it and retry on a later call
        if pyr._additional_generation_outputs is None:
            pyr._additional_generation_outputs = {}
        pyr._additional_generation_outputs.setdefault("routed_experts", [])
        pyr.append_additional_generation_outputs("routed_experts", routes)
        self._attached.add(rid)
        self._populate_prefix(request, rid)  # store this req's blocks for reuse
        self.free(rid)  # bound memory once safely attached

    # ------------------------------------------------------------------ #
    def __init__(self, *, rank: int, model_engine=None) -> None:
        self.rank = rank
        self._me = model_engine
        self._iter_id: Optional[int] = None
        # store[req_id][abs_pos] -> int16 [L, K]  (write-once per (req, pos))
        self._store: Dict[int, Dict[int, torch.Tensor]] = {}
        self._gen_count: Dict[int, int] = {}  # decode-position fallback counter
        self._layout: Optional[List[Tuple[Optional[int], int]]] = None
        self._attached: set = set()

        # PR2 prefix-cache: SharedRouteCache — routes keyed by a self-computed
        # cumulative hash of the prefix token ids (one key per prompt position),
        # so a prefix-cache hit (whose tokens are NOT recomputed -> no capture)
        # can copy the routes back into its store. Lives on this capturer (which
        # persists across requests); cleared on reset_prefix_cache.
        # key = hash(tokens[:pos+1]) -> int16 [L, K] (reference to a store row).
        # Bounded LRU: capacity = KV pool token capacity (an entry beyond that can
        # never be read back, its KV is gone too); 0 = block reuse off, nothing is
        # published. Insertion appends, a read-back hit refreshes the entry.
        self._shared: "OrderedDict[int, torch.Tensor]" = OrderedDict()
        self._shared_cap: int = _DEFAULT_SHARED_CAPACITY
        self._tpb: int = 0  # tokens_per_block (from V2 kv mgr)
        self._readback_done: set = set()  # rids fully read back (once each)
        self._pfx_hits: int = 0  # diagnostics: positions filled from cache
        self._pfx_evicted: int = 0  # diagnostics: entries evicted by the bound
        self._pfx_misses: int = 0  # diagnostics: reused positions emitted as -1
        # rid -> prepopulated_prompt_len seen at read-back: positions below it
        # were never in a forward layout, so a miss there is a cache miss (-> -1
        # sentinel), not an internal gap.
        self._req_reused: Dict[int, int] = {}
        self._missing_row: Optional[torch.Tensor] = None  # shared -1 sentinel row
        # incremental populate: a request's prompt-region blocks are pushed to the
        # SharedRouteCache as soon as they land in the store (finish_forward,
        # after drain) — NOT at request finish, which is too late for concurrent
        # siblings that hit the same prompt before the owner finishes.
        self._req_toks: Dict[int, list] = {}  # rid -> prompt token list
        self._req_plen: Dict[int, int] = {}  # rid -> prompt_len
        self._req_hashes: Dict[int, list] = {}  # rid -> cumulative prefix hashes
        # rid -> (seed, extras) of a prompt whose KV reuse key is more than its token ids
        self._req_scope: Dict[int, Tuple[int, Dict[int, List[int]]]] = {}
        self._pop_cursor: Dict[int, int] = {}  # rid -> next prompt pos to store
        self._prefix_populated: set = set()  # rids whose prompt positions are all stored
        self._stale_rids: Set[int] = set()  # rids open across a V2 reset (no publish/readback)
        # Fresh prompt-region routes from recompute replays for SharedRouteCache.
        self._recompute_shared: Dict[int, Dict[int, torch.Tensor]] = {}
        self._had_context: bool = False  # this forward had prefill -> force-drain

        # device buffer + copier: allocated lazily on the first eager capture
        # (warmup runs an eager forward before graph capture — model is loaded
        # and we are NOT stream-capturing there, so allocation is legal).
        self._buf: Optional[torch.Tensor] = None
        self._copier: Optional[RouteCopier] = None
        self._layer_pos: Dict[int, int] = {}  # global layer_idx -> [0, L)
        self._L: int = 0
        self._K: int = 0

    # ---- lazy device-buffer allocation (see class docstring) ----
    def _ensure_buffer(self, tse: torch.Tensor) -> None:
        if self._buf is not None:
            return
        if torch.cuda.is_current_stream_capturing():
            # Cannot cudaMalloc during graph capture. Reaching here means the very
            # first MoE capture happened INSIDE a graph capture with no preceding
            # eager warmup forward: the write for this graph key would not be
            # recorded and its routes silently lost. TRT-LLM always runs an eager
            # warmup before graph capture, so fail loudly rather than degrade.
            raise RuntimeError(
                "[R3] first MoE capture happened during CUDA graph capture, before "
                "the route buffer was allocated by an eager warmup forward; routes "
                "for this graph would be missing."
            )
        # Read the MoE-layer registry via the CANONICAL context-local accessor
        # ``get_model_extra_attrs()`` — the exact source the MoE forward itself
        # uses (interface.py: extract_extra_attrs). It is set during forward, so
        # it is valid here (capture runs inside the MoE forward). This is far more
        # robust than reaching through ``me.model.model_config.extra_attrs``,
        # which is a different object and was empty at runtime (routes never
        # captured -> routed_experts missing).
        moe = None
        try:
            from tensorrt_llm._torch.utils import get_model_extra_attrs

            attrs = get_model_extra_attrs()
            if attrs is not None:
                moe = attrs.get("moe_layers")
        except Exception:
            moe = None
        if not moe:
            return  # not in a forward context yet / registry empty — retry next capture
        me = self._me
        max_tok = int(getattr(me, "max_num_tokens", 0)) if me is not None else 0
        if max_tok <= 0:
            max_tok = 8192  # safe fallback (recipe max_num_tokens)
        keys = sorted(int(k) for k in moe.keys())
        self._layer_pos = {lid: i for i, lid in enumerate(keys)}
        self._L = len(keys)
        self._K = int(tse.shape[1])
        # Allocate the persistent buffers as NORMAL tensors, not inference
        # tensors. _ensure_buffer runs inside the generation forward (under
        # torch.inference_mode), so a plain torch.empty here would yield inference
        # tensors; the later host copy_ in stage() runs OUTSIDE inference mode and
        # an inplace update to an inference tensor is disallowed. inference_mode
        # (False) makes them normal so the D2H copy is legal.
        with torch.inference_mode(False):
            self._buf = torch.empty(max_tok, self._L, self._K, dtype=torch.int32, device=tse.device)
            self._copier = RouteCopier(tse.device, (max_tok, self._L, self._K))
        logger.debug(
            f"[R3] route buffer allocated: L={self._L} K={self._K} max_num_tokens={max_tok}"
        )

    # ---- driven by py_executor, once per forward (via the hooks above) ----
    def _prepare(self, scheduled_batch) -> None:
        # Next forward is about to overwrite the single device buffer — make it
        # wait on the last D2H (GPU-side, no host sync).
        if self._copier is not None:
            self._copier.wait_before_overwrite()
        layout: List[Tuple[Optional[int], int]] = []
        self._had_context = False
        for req in scheduled_batch.context_requests:
            # A context request contributes ONLY this forward's chunk of prompt
            # tokens, mirroring DecoderInputPreparer.prepare_inputs:
            #   begin = req.context_current_position
            #   toks  = req.get_tokens(0)[begin : begin + req.context_chunk_size]
            # Using py_prompt_len (the full prompt) misattributes every row under
            # chunked prefill (the R3 KL blowup). With chunking off this reduces
            # to the full prompt (begin==0, chunk==prompt_len).
            toks = self._safe_tokens(req)
            try:
                begin = int(req.context_current_position)
                end = begin + int(req.context_chunk_size)
            except Exception:
                begin, end = 0, req.py_prompt_len
            n = len(toks[begin:end]) if toks is not None else max(end - begin, 0)
            if req.is_dummy:
                layout.extend((None, -1) for _ in range(n))
            else:
                rid = req.py_request_id
                layout.extend((rid, begin + off) for off in range(n))
                self._gen_count.setdefault(rid, 0)
                self._had_context = True
                # Record prompt tokens + prompt_len once, for incremental populate
                # (finish_forward can then push prompt blocks without the request).
                if rid not in self._req_toks and toks is not None:
                    try:
                        plen = int(req.py_prompt_len)
                    except Exception:
                        plen = len(toks)
                    self._req_toks[rid] = list(toks[:plen])
                    self._req_plen[rid] = plen
                    self._note_scope(rid, req)
                    self._hashes_for(rid, self._req_toks[rid], plen)  # cache prefix hashes
        for req in scheduled_batch.generation_requests:
            if req.is_dummy:
                layout.append((None, -1))
            else:
                rid = req.py_request_id
                # Decode position from OUR OWN per-request counter, NOT the host
                # request state. Under the OVERLAP scheduler the host state lags one
                # decode step at this hook (its ``_update_requests`` runs AFTER the
                # forward, py_executor overlap loop), so ``max_beam_num_tokens - 1``
                # is off by one and EVERY decode route mis-attributes -> KL blows up
                # (0.0007 -> ~1.0). ``gen_count`` increments exactly once per
                # processed decode token for this request (dummies excluded), so
                # ``py_prompt_len + gen_count`` is the true position and is
                # overlap-safe (and identical to max_beam_num_tokens-1 without
                # overlap, where 0.0007 was validated).
                abs_pos = int(getattr(req, "py_prompt_len", 0)) + self._gen_count.get(rid, 0)
                layout.append((rid, abs_pos))
                self._gen_count[rid] = self._gen_count.get(rid, 0) + 1
        self._layout = layout

    @staticmethod
    def _safe_tokens(req) -> Optional[list]:
        try:
            return list(req.get_tokens(0))
        except Exception:
            return None

    def _finish_forward(self) -> None:
        # After the forward: stage one D2H of this step's valid rows, then commit
        # whatever prior D2Hs have already landed. Never syncs the forward path.
        if self._copier is not None and self._buf is not None and self._layout is not None:
            try:
                self._copier.stage(self._buf, len(self._layout), self._layout, self.commit)
                # On a prefill step, force-drain so THIS step's prompt routes land
                # in the store now (prefill is not the graphed decode hot loop, so
                # the sync is cheap) -- then incremental populate can push them to
                # the SharedRouteCache this same step, ahead of a sibling's hit.
                self._copier.drain(self.commit, force=self._had_context)
                self._incremental_populate()
            finally:
                # Disarm between forwards (excludes stray/warmup calls) even if
                # staging raised; a failure here must surface, not be logged away.
                self._layout = None
        else:
            self._layout = None

    def _capture(self, layer_id: int, tse: torch.Tensor, row_offset: int = 0) -> None:
        # Device-buffer write, inside the CUDA graph. Allocate lazily on the
        # first eager capture (warmup), then reuse the fixed-address buffer.
        if self._buf is None:
            self._ensure_buffer(tse)
            if self._buf is None:
                return
        pos = self._layer_pos.get(layer_id)
        if pos is None:
            return
        # tse is [n, K] int32 (moe_scheduler cast it) holding forward rows
        # [row_offset, row_offset + n) of this MoE call; buf is [max_tok, L, K].
        begin = max(int(row_offset), 0)
        end = min(begin + tse.shape[0], self._buf.shape[0])
        if end <= begin:
            return
        self._buf[begin:end, pos, :] = tse[: end - begin]

    # ---- commit staged host rows into the per-request store (write-once) ----
    def commit(self, host_rows: torch.Tensor, layout: list) -> None:
        """host_rows: pinned int32 [n, L, K] for this step's valid rows."""
        rows = host_rows.to(torch.int16)
        for r in range(min(rows.shape[0], len(layout))):
            rid, pos = layout[r]
            if rid is None:  # dummy / padding row
                continue
            per_req = self._store.setdefault(rid, {})
            row = None
            if pos not in per_req:  # write-once per (req, pos)
                row = rows[r].clone()
                per_req[pos] = row
            shared_req = self._recompute_shared.get(rid)
            if shared_req is not None and self._shared_cap > 0:
                plen = self._req_plen.get(rid, 0)
                if pos < plen and pos not in shared_req:
                    shared_req[pos] = rows[r].clone() if row is None else row

    # ---- assemble on completion (production output path calls this) ----
    def assemble(self, req_id: int) -> Optional[torch.Tensor]:
        """This request's routes as [seq_len - 1, L, K] int16: every captured
        position 0..max(pos_map) inclusive, since each stored position is a
        complete routing decision (there is no forward for the very last
        generated token, so its own position is never captured -- that is the
        only "missing" row, and it is never present in ``pos_map`` to begin
        with). None if nothing meaningful captured. Fail-closed on an internal
        gap (a stored position below the max is missing)."""
        pos_map = self._store.get(req_id)
        if not pos_map:
            return None
        last = max(pos_map)
        if last <= 0:
            return None
        keep = last + 1  # inclusive: positions [0, last] -> `keep` rows
        sample = next(iter(pos_map.values()))
        L, K = int(sample.shape[0]), int(sample.shape[1])
        out = torch.full((keep, L, K), _MISSING, dtype=torch.int16)
        for pos in range(keep):
            row = pos_map.get(pos)
            if row is None:
                raise ValueError(
                    f"[R3] request {req_id} position {pos} missing (internal gap) -> fail-closed"
                )
            out[pos] = row
        return out

    def prepare_recompute(self, req_id: int) -> None:
        """Prepare a request for recompute while keeping captured route history.

        This method drains pending copies and keeps ``_store[req_id]`` for the
        request's ``routed_experts`` output. Replay prefill writes fresh prompt
        routes into ``_recompute_shared[req_id]`` to populate SharedRouteCache
        for the rebuilt KV blocks.
        """
        if self._copier is not None and any(
            rid == req_id for _, layout, _ in self._copier._pending for rid, _ in layout
        ):
            self._copier.drain(self.commit, force=True)
        self._final_readback(req_id)
        self._fill_prefix_misses(req_id)
        pos_map = self._store.get(req_id)
        plen = self._req_plen.get(req_id, 0)
        # Drop abandoned first-prefill chunks when no token was sampled yet:
        # replay rebuilds the entire prompt KV from scratch under current weights.
        if (
            req_id not in self._recompute_shared
            and pos_map is not None
            and plen > 0
            and (plen - 1) not in pos_map
        ):
            self.free(req_id)
            return
        self._gen_count.pop(req_id, None)
        self._req_toks.pop(req_id, None)
        self._req_plen.pop(req_id, None)
        self._req_hashes.pop(req_id, None)
        self._req_scope.pop(req_id, None)
        self._pop_cursor.pop(req_id, None)
        self._req_reused.pop(req_id, None)
        self._prefix_populated.discard(req_id)
        self._readback_done.discard(req_id)
        self._stale_rids.discard(req_id)
        if req_id in self._store:
            self._recompute_shared[req_id] = {}
        else:
            self._recompute_shared.pop(req_id, None)

    def free(self, req_id: int) -> None:
        if self._copier is not None:
            self._copier.drop_request(req_id)
        self._store.pop(req_id, None)
        self._recompute_shared.pop(req_id, None)
        self._gen_count.pop(req_id, None)
        self._req_toks.pop(req_id, None)
        self._req_plen.pop(req_id, None)
        self._req_hashes.pop(req_id, None)
        self._req_scope.pop(req_id, None)
        self._pop_cursor.pop(req_id, None)
        self._req_reused.pop(req_id, None)
        self._prefix_populated.discard(req_id)
        self._readback_done.discard(req_id)
        self._stale_rids.discard(req_id)
        # Release the attach marker too: request ids can be reused by a later
        # request, and once the store is gone a repeated attach_routes call for
        # this request finds nothing to attach anyway.
        self._attached.discard(req_id)

    # ---- PR2 prefix-cache: SharedRouteCache read-back / populate (position-granular) ----
    def _note_scope(self, rid: int, req) -> None:
        """Record what keys rid's prompt KV besides its token ids, before its hashes exist."""
        if rid in self._req_hashes or rid in self._req_scope:
            return
        scope = _reuse_scope(req)
        if scope is not None:
            self._req_scope[rid] = scope

    def _hashes_for(self, rid: int, toks: Optional[list], plen: int) -> Optional[list]:
        """Cumulative prefix hashes for rid's prompt, cached. out[p] = FNV-1a of
        tokens[:p+1] — two requests sharing a prefix get the same list over the
        shared region, so any hit length reads back exactly (no block alignment).
        A prompt whose KV reuse key covers more than its token ids (see
        ``_reuse_scope``) also hashes that, so it reads back only routes that KV
        with the same key was computed with."""
        h = self._req_hashes.get(rid)
        if h is not None:
            return h
        if toks is None:
            return None
        acc, extras = self._req_scope.get(rid, (_FNV_OFF, {}))
        out: List[int] = []
        n = min(plen, len(toks)) if plen else len(toks)
        for i in range(n):
            acc = ((acc ^ ((int(toks[i]) + 1) & _MASK64)) * _FNV_PRIME) & _MASK64
            for word in extras.get(i, ()):
                acc = _fnv_mix(acc, word)
            out.append(acc)
        self._req_hashes[rid] = out
        return out

    def _readback_prefix(self, scheduled_batch) -> None:
        """A prefix-cache hit does NOT recompute the first
        ``prepopulated_prompt_len`` tokens (no MoE -> no capture). Copy their
        routes back from the SharedRouteCache, POSITION by position (any hit
        length, aligned or not), so assemble has no gap. Retries each step until
        fully filled (the owner may populate slightly later)."""
        try:
            ctx = scheduled_batch.context_requests
        except Exception:
            return
        for req in ctx:
            try:
                if getattr(req, "is_dummy", False):
                    continue
                rid = req.py_request_id
                if rid in self._readback_done:
                    continue
                # prepopulated_prompt_len == reused (cached) token count.
                C = int(getattr(req, "prepopulated_prompt_len", 0) or 0)
                if C > 0 and not getattr(self, "_hit_warned", False):
                    self._hit_warned = True
                    logger.debug(
                        f"[R3][pfx] prefix HIT seen: prepopulated={C} "
                        f"cache_size={len(self._shared)}"
                    )
                if C <= 0:
                    # (KV manager v2 can rewind a reused prefix to 0: those
                    # positions are then recomputed and captured normally.)
                    self._req_reused.pop(rid, None)
                    self._readback_done.add(rid)
                    continue
                self._req_reused[rid] = C
                self._note_scope(rid, req)
                hashes = self._hashes_for(
                    rid,
                    self._req_toks.get(rid) or self._safe_tokens(req),
                    self._req_plen.get(rid) or int(getattr(req, "py_prompt_len", 0) or 0),
                )
                if not hashes:
                    continue
                if self._fill_from_shared(rid, C, hashes) == 0:
                    self._readback_done.add(rid)
            except Exception:
                continue

    def _fill_from_shared(self, rid: int, C: int, hashes: list) -> int:
        """Copy cached rows for rid's KV-reused prompt positions [0, C) that are
        not in its store yet (reference, no copy; a hit refreshes the LRU order).
        Returns how many of those positions are still missing."""
        if rid in self._stale_rids:
            return 0
        per_req = self._store.setdefault(rid, {})
        missing = 0
        for p in range(min(C, len(hashes))):
            if p in per_req:
                continue
            row = self._shared_get(hashes[p])
            if row is None:
                missing += 1  # not published (yet) -- retried while in context
                continue
            per_req[p] = row
            self._pfx_hits += 1
            if not getattr(self, "_pfx_warned", False):
                self._pfx_warned = True
                logger.debug(
                    "[R3] prefix-cache readback active: filled position from SharedRouteCache"
                )
        return missing

    def _final_readback(self, rid: int) -> None:
        """Last read-back at attach time, for a reader that left the context
        phase before its owner published: take whatever the cache has now."""
        C = self._req_reused.get(rid, 0)
        if C <= 0 or rid in self._readback_done:
            return
        hashes = self._req_hashes.get(rid)
        if hashes and self._fill_from_shared(rid, C, hashes) == 0:
            self._readback_done.add(rid)

    def _fill_prefix_misses(self, rid: int) -> int:
        """Emit the -1 sentinel for KV-reused prompt positions [0, C) that are
        still missing after the final read-back. Those positions were never in a
        forward layout (the KV hit skipped them), so this is a cache miss --
        evicted, or KV this engine never routed -- not an internal gap; positions
        at or above C stay subject to assemble()'s gap check."""
        C = self._req_reused.get(rid, 0)
        pos_map = self._store.get(rid)
        if C <= 0 or not pos_map:
            return 0
        filled = 0
        for p in range(C):
            if p in pos_map:
                continue
            if self._missing_row is None:
                self._missing_row = torch.full_like(next(iter(pos_map.values())), _MISSING)
            pos_map[p] = self._missing_row
            filled += 1
        if filled:
            self._pfx_misses += filled
            if not getattr(self, "_miss_warned", False):
                self._miss_warned = True
                logger.warning(
                    f"[R3] rank {self.rank}: request {rid}: {filled} KV-reused prompt "
                    f"position(s) had no cached route (SharedRouteCache eviction, "
                    f"cap={self._shared_cap}, evicted so far={self._pfx_evicted}; or KV "
                    "not routed by this engine); emitted as -1. Further misses are "
                    "counted only."
                )
        return filled

    def _set_shared_cap(self, cap: int) -> None:
        if cap < 0:
            raise ValueError(f"[R3] SharedRouteCache capacity must be >= 0, got {cap}")
        if cap != self._shared_cap:
            self._shared_cap = cap
            self._evict_shared()  # a shrink takes effect immediately

    def _evict_shared(self) -> None:
        while len(self._shared) > self._shared_cap:
            self._shared.popitem(last=False)  # oldest entry not refreshed by a hit
            self._pfx_evicted += 1
            if not getattr(self, "_evict_logged", False):
                self._evict_logged = True
                logger.debug(
                    f"[R3][pfx] SharedRouteCache reached its bound (cap={self._shared_cap}); "
                    "evicting least recently used entries"
                )

    def _shared_get(self, key: int) -> Optional[torch.Tensor]:
        row = self._shared.get(key)
        if row is not None:
            # LRU touch: hit positions are never recomputed, so a FIFO cap would
            # evict a hot shared prefix and never re-learn it.
            self._shared.move_to_end(key)
        return row

    def _store_positions(self, rid: int, hashes: list) -> None:
        """Store rid's captured PROMPT-region positions into the SharedRouteCache
        (write-once, keyed by cumulative prefix hash). Advances a per-rid cursor
        over newly-landed contiguous positions, so each is visited once; stores a
        reference to the store's [L,K] row (no copy). Only the prompt region is
        stored — reuse only ever reads back [0, prepopulated_prompt_len)."""
        if rid in self._stale_rids:
            return
        recompute_map = self._recompute_shared.get(rid)
        pos_map = recompute_map if recompute_map is not None else self._store.get(rid)
        if not pos_map:
            return
        if self._shared_cap <= 0:
            return  # block reuse is off: nothing could ever read these back
        cur = self._pop_cursor.get(rid, 0)
        reused = self._req_reused.get(rid, 0) if recompute_map is not None else 0
        n = len(hashes)
        while cur < n:
            row = pos_map.get(cur)
            if row is None:
                if cur < reused:
                    cur += 1  # replay hit cached KV prefix; publish only computed tail
                    continue
                break  # not captured yet — resume next step
            if row is self._missing_row or bool((row == _MISSING).any()):
                cur += 1  # never publish the sentinel or incomplete rows under a shared key
                continue
            key = hashes[cur]
            if key not in self._shared:  # write-once
                self._shared[key] = row
                self._evict_shared()
                if not getattr(self, "_pop_warned", False):
                    self._pop_warned = True
                    logger.debug(
                        f"[R3][pfx] populate: stored first position, cache_size={len(self._shared)}"
                    )
            cur += 1
        self._pop_cursor[rid] = cur
        if cur >= n:
            self._prefix_populated.add(rid)

    def _incremental_populate(self) -> None:
        """Each step (after drain), push any request's now-landed prompt-region
        positions to the SharedRouteCache — as early as the routes land, so a
        concurrent sibling that hits the same prompt finds them."""
        if not self._req_toks:
            return
        for rid in list(self._store.keys()):
            if rid in self._prefix_populated or rid in self._stale_rids:
                continue
            toks = self._req_toks.get(rid)
            plen = self._req_plen.get(rid)
            if toks is None or not plen:
                continue
            try:
                hashes = self._hashes_for(rid, toks, plen)
                if hashes:
                    self._store_positions(rid, hashes)
            except Exception:
                continue

    def _populate_prefix(self, request, rid: int) -> None:
        """Backstop at request finish: ensure this request's prompt positions are
        stored (in case incremental populate missed the tail)."""
        toks = self._req_toks.get(rid) or self._safe_tokens(request)
        plen = self._req_plen.get(rid) or int(getattr(request, "py_prompt_len", 0) or 0)
        if toks is None or not plen:
            return
        try:
            self._note_scope(rid, request)
            hashes = self._hashes_for(rid, toks, plen)
            if hashes:
                self._store_positions(rid, hashes)
        except Exception:
            return


def assert_capturable(moe_backend) -> None:
    """Fail closed unless the backend uses separated routing (top-k in Python).

    Fused backends (e.g. TRTLLMGen when not separated) compute top-k inside the
    kernel and never expose it at ``routing_method.apply()`` -> R3 cannot capture.
    The default CUTLASS backend returns True unconditionally.
    """
    if not moe_backend._supports_load_balancer():
        raise RuntimeError(
            f"[R3] router_replay requires separated routing, but MoE backend "
            f"{type(moe_backend).__name__} uses fused routing (top-k inside the "
            f"kernel). Use a separated-routing backend (CUTLASS is the default) or "
            f"disable router_replay."
        )
