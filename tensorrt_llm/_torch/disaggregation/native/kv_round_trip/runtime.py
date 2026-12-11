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
"""Wiring of the KV round trip cores into KVCacheManagerV2, the Python cache transceiver and the executor.

One ``KvRoundTripRuntime`` per executor process, built by ``create_round_trip_runtime`` only with
``TRTLLM_KV_ROUND_TRIP=1``. It owns both cores (a process may serve context and generation requests), the core wire and
the return transport, and exposes the hook methods the other modules call behind ``if <runtime> is not None``:

- KVCacheManagerV2: ``on_context_done`` (plan), ``on_ctx_closed`` (release), ``gen_park`` (instead of
  closing a tracked generation cache), ``gen_holds`` / ``gen_note_suspend`` (suspend), ``deficit_slots``
  (admission room), ``reset``, ``shutdown``.
- KvCacheTransceiverV2: ``ctx_send_completed`` (snapshot of the generation peers, before the send session
  is retired), ``gen_note_prompt`` / ``on_dispatch`` (track a receive), ``gen_receive_done`` (verified),
  ``gen_step``, ``shutdown``.
- The PP lagged consensus: ``pp_report`` / ``pp_accept_report`` / ``pp_decision`` / ``pp_apply``.
- The executor: ``ctx_step`` and ``admission`` once per iteration; with ``dup_keep``,
  ``bind_waiting_requests`` once at start-up (the waiting requests a release compares its chain with).

Every identifier is the request's unique rid (``get_unique_rid``), the key of the transceiver's sessions on
both sides.
"""

import threading
import time
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from .config import DeploymentFacts, KvRoundTripConfig, context_refusals, refusals
from .core import KvRoundTripCtxCore, KvRoundTripGenCore, _log, _log_error
from .dup_keep import DupKeep, waiting_first_chunk
from .family import family_key
from .inverse_map import return_coverage
from .records import AwayRecord, CtxPeer, GenPeer, ReturnMeta, table_digest
from .transport import ReturnTransport, create_transport

GPU_LEVEL = 0
# Seconds the wire stays open at shutdown after the context core fenced its records: its sockets close
# without linger, and a fence to a generation rank this process never sent to before waits for the connect.
EXIT_FENCE_FLUSH_S = 0.2


class KvRoundTripWire:
    """Core messages over ZMQ DEALER sockets, one per destination endpoint.

    Messages are sent from the executor thread and from the listener threads, so every send holds one lock;
    a socket is never used by two threads at once.
    """

    def __init__(self, connect: Callable[[str], Any]):
        self._connect = connect
        self._dealers: Dict[str, Any] = {}
        self._lock = threading.Lock()
        self._closed = False

    def _send(self, endpoint: Optional[str], msg_type: bytes, payload: bytes) -> None:
        if not endpoint:
            return
        with self._lock:
            if self._closed:
                return
            dealer = self._dealers.get(endpoint)
            if dealer is None:
                dealer = self._dealers[endpoint] = self._connect(endpoint)
            dealer.send([msg_type, payload])

    def gen_to_ctx(self, peer: CtxPeer, msg_type: bytes, payload: bytes) -> None:
        self._send(peer.endpoint, msg_type, payload)

    def ctx_to_gen(self, endpoint: str, msg_type: bytes, payload: bytes) -> None:
        self._send(endpoint, msg_type, payload)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            dealers, self._dealers = self._dealers, {}
        for dealer in dealers.values():
            try:
                dealer.stop()
            except (RuntimeError, OSError) as e:
                _log(f"[kv-round-trip] wire: closing a dealer failed: {e!r}")


def _zmq_dealer(endpoint: str) -> Any:
    from ..messenger import ZMQMessenger

    return ZMQMessenger(mode="DEALER", endpoint=endpoint)


class KvRoundTripKvAdapter:
    """The KVCacheManagerV2 surface the context core drives.

    The return slot reserve is created on the first plan, so a process that never serves a context-only
    request holds no reserve slots.
    """

    def __init__(
        self,
        manager: Any,
        config: KvRoundTripConfig,
        cache_level: Optional[Callable[[int], Any]] = None,
    ):
        self._m = manager
        self._config = config
        self._cache_level = cache_level
        self.tokens_per_block = int(manager.tokens_per_block)
        self._reserve: Any = None
        self._probed = False
        self.fa_life_cycle: Optional[int] = None
        self.fa_pool_group: Optional[int] = None
        self.slot_bytes = 0
        # Slots of the full-attention pool group on GPU: caps the KV round trip budgets
        # (``KvRoundTripConfig.budget_slots``).
        self.pool_slots = 0
        self.active = False
        self.plan_errors = 0

    def _probe(self) -> None:
        if self._probed:
            return
        self._probed = True
        # Zero target: the reserve holds no slot until activate() sets the target.
        reserve = self._m.impl.create_return_slot_reserve(0)
        if reserve is None:
            _log(
                "[kv-round-trip] KVCacheManagerV2 has no movable full-attention life cycle; KV round trip plans nothing"
            )
            return
        self.fa_life_cycle = int(reserve.life_cycle)
        self.fa_pool_group = int(self._m._stats_life_cycle_metadata()[self.fa_life_cycle][0])
        cache_level = self._cache_level
        if cache_level is None:
            from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel as cache_level
        stats = self._m._get_storage_statistics(cache_level(GPU_LEVEL))[self.fa_pool_group]
        self.slot_bytes = int(sum(int(s) for s in stats.slot_sizes))
        self.pool_slots = int(getattr(stats, "total", 0) or 0)
        self._reserve = reserve

    def life_cycle(self) -> Optional[int]:
        self._probe()
        return self.fa_life_cycle

    def activate(self) -> bool:
        """Context side: size the reserve (filled by the next ``ctx_step``)."""
        self._probe()
        if self._reserve is None:
            return False
        if not self.active:
            self.active = True
            self._reserve.target = int(self._config.reserve_slots(self.slot_bytes, self.pool_slots))
        return True

    @property
    def reserve(self) -> Any:
        return self._reserve if self.active else None

    def plan(self, kv_cache: Any, tag: int) -> Any:
        try:
            return kv_cache.plan_committed_chain_away(tag)
        except (RuntimeError, ValueError) as e:
            self.plan_errors += 1
            if self.plan_errors == 1:
                _log(f"[kv-round-trip] plan_committed_chain_away failed: {e!r}")
            return None

    def probe_away(self, req: Any) -> Tuple[int, int, int, int]:
        from tensorrt_llm.runtime.kv_cache_manager_v2 import ReuseScope

        m = self._m
        return tuple(
            m.impl.probe_away(
                ReuseScope(lora_id=req.lora_task_id, salt=m._derive_reuse_salt(req.cache_salt)),
                m._context_reuse_tokens(req),
            )
        )

    def has_room_for_context_tokens(self, num_tokens: int) -> bool:
        return bool(self._m.has_room_for_context_tokens(num_tokens))

    def has_fa_room_slots(self, num_slots: int) -> bool:
        """Whether the full-attention pool group has ``num_slots`` free or evictable GPU slots beyond what the
        admission room keeps for the KV round trip budgets (``fa_room_rung``): a return destination takes
        slots of that pool group only."""
        self._probe()
        if self.fa_pool_group is None:
            return False
        available = int(self._m.available_pages_per_level()[GPU_LEVEL][self.fa_pool_group])
        kv_round_trip = getattr(self._m, "_kv_round_trip", None)
        if kv_round_trip is not None:
            available -= int(kv_round_trip.deficit_slots(self.fa_pool_group))
        return available >= int(num_slots)

    def idle_drop_tracker(self) -> Any:
        """The manager's idle child-chain tracker (TLLM_KV_SUBAGENT_IDLE_DROP_S), or None."""
        return getattr(self._m, "_subagent_idle_drop", None)

    def release(self) -> None:
        """Destroy the reserve (its free slots go back to the pool)."""
        self._reserve = None
        self.active = False


def _close_cache(kv_cache: Any) -> None:
    kv_cache.close()


def _unique_rid(req: Any) -> Optional[int]:
    from tensorrt_llm._torch.disaggregation.base.transfer import get_unique_rid

    return get_unique_rid(req)


def fixed_length(req: Any) -> bool:
    """Whether the request can only finish at its token limit: no end id (``ignore_eos``) and no stop words."""
    end_id = getattr(req, "py_end_id", None)
    if end_id is None or int(end_id) >= 0:
        return False
    return not getattr(req, "py_stop_words_list", None)


def _num_tokens(req: Any) -> Optional[int]:
    """The request's current length (prompt plus generated tokens), or None when it cannot be read."""
    try:
        return int(req.prompt_len) + int(req.max_num_generated_tokens)
    except (AttributeError, TypeError, ValueError):
        return None


def _free_reason(req: Any) -> str:
    from tensorrt_llm.bindings import LlmRequestState

    if req.state == LlmRequestState.DISAGG_TRANS_ERROR:
        return "error"
    if getattr(req, "py_kv_transfer_timed_out", False):
        return "timeout"
    if getattr(req, "is_finished", False):
        return "finished"
    return "cancelled"


class KvRoundTripRuntime:
    def __init__(
        self,
        config: KvRoundTripConfig,
        *,
        kv_cache_manager: Any,
        transfer_worker: Any,
        instance_name: str,
        instance_rank: int,
        pp_rank: int,
        pp_size: int,
        tp_size: int,
        tp_allgather: Optional[Callable[[Any], List[Any]]],
        gen_allgather: Optional[Callable[[Any], List[Any]]],
        device_id: Optional[int] = None,
        connect: Callable[[str], Any] = _zmq_dealer,
        transport: Optional[ReturnTransport] = None,
        kv_adapter: Optional[KvRoundTripKvAdapter] = None,
        log: Callable[[str], None] = _log,
        pp_stage_agree: bool = False,
        log_error: Optional[Callable[[str], None]] = None,
    ):
        self.config = config
        self._kvm = kv_cache_manager
        self._worker = transfer_worker
        self._log = log
        # ERROR lines (a context role that does not come up); a caller's own ``log`` gets them too.
        self._log_error = log_error or (_log_error if log is _log else log)
        self._instance_name = instance_name
        self._instance_rank = instance_rank
        self._device_id = device_id
        self.wire = KvRoundTripWire(connect)
        self.kv = (
            kv_adapter if kv_adapter is not None else KvRoundTripKvAdapter(kv_cache_manager, config)
        )
        self.transport = transport or create_transport(
            config.return_path,
            config=config,
            kv_cache_manager=kv_cache_manager,
            transfer_worker=transfer_worker,
            wire=self.wire,
            instance_name=instance_name,
            instance_rank=instance_rank,
            device_id=device_id,
        )
        if config.verify_on:
            # The return path content check hashes the returned blocks in this rank's own pages.
            set_layout = getattr(self.transport, "set_content_layout", None)
            layout_of = getattr(
                getattr(transfer_worker, "round_trip_sender", None),
                "round_trip_fa_pool_layout",
                None,
            )
            if set_layout is not None and layout_of is not None:
                set_layout(lambda: self._own_fa_layout(layout_of))
        self.dup = DupKeep(self.kv.tokens_per_block) if config.dup_keep else None
        # A context role this server may not run stays inactive: it never plans, so nothing is released.
        self.ctx_refused = list(context_refusals(pp_size, tp_size, pp_stage_agree=pp_stage_agree))
        self._ctx_refusal_logged = False
        ctx_tp = 1 if self.ctx_refused else tp_size
        self.ctx = KvRoundTripCtxCore(
            config,
            self.kv,
            self.transport,
            self.wire,
            instance_name=instance_name,
            instance_rank=instance_rank,
            pp_rank=pp_rank,
            pp_size=pp_size,
            tp_size=ctx_tp,
            tp_allgather=tp_allgather if ctx_tp > 1 else None,
            meta_builder=self._build_return_meta,
            idle_drop_reattach=self._idle_drop_reattach if config.idle_drop_reattach_on else None,
            release_check=self._release_check,
            dup_keep=self._dup_keep if self.dup is not None else None,
            log=log,
        )
        # Return coverage per generation peer layout (sorted (instance, rank) pairs): "" when the return
        # rewrites every byte of the released slots, else the reason releases are refused.
        self._coverage: Dict[Tuple[Tuple[str, int], ...], str] = {}
        self._coverage_unavailable_logged = False
        self._coverage_errors_logged = 0
        self._gen_allgather = gen_allgather
        self.gen = KvRoundTripGenCore(
            config,
            self.transport,
            self.wire,
            instance_name=instance_name,
            instance_rank=instance_rank,
            reply_endpoint=transfer_worker.receiver_endpoint,
            tokens_per_block=self.kv.tokens_per_block,
            agree=self._gen_agree,
            close=_close_cache,
            log=log,
        )
        self._prompt_tokens: Dict[
            int, int
        ] = {}  # rid -> prompt tokens of a receive about to be dispatched
        self._gen_active = False
        # Executor iterations (ticked by ctx_step) and the iteration of the last generation step that advanced the
        # generation core's iteration counter: the step runs more than once in some iterations.
        self._exec_iter = 0
        self._gen_step_iter = -1
        self._ctx_activated = False
        self._shut = False
        transfer_worker.round_trip_attach(
            self._on_ctx_message, self._on_gen_message, self.on_dispatch
        )
        advertise = getattr(transfer_worker, "round_trip_advertise", None)
        if advertise is not None:
            # A generation server tracks a receive only from a context instance whose rank information names
            # the same return path (``on_dispatch``).
            advertise(None if self.ctx_refused else config.return_path)
        kv_cache_manager._kv_round_trip = self
        log(
            f"[kv-round-trip] on: return={config.return_path} transport={type(self.transport).__name__} "
            f"instance={instance_name} rank={instance_rank} pp={pp_rank}/{pp_size} tp={tp_size} "
            f"reserve_mb={config.reserve_mb} follower_gpu_mb={config.follower_gpu_mb} "
            f"hold_iters={config.hold_iters} gen_deadline_ms={config.gen_deadline_ms} verify={config.verify}"
            + (
                f" keep_away_tail={','.join(config.keep_away_tail)}"
                if config.keep_away_tail
                else ""
            )
            + (f" dest_wait_ms={config.dest_wait_ms}" if config.dest_wait_ms else "")
            + (" fa_room_rung=1" if config.fa_room_rung else "")
            + (" group_drop=1" if config.group_drop else "")
            + f" dup_keep={int(config.dup_keep)}"
        )

    # ---- listeners (listener threads) ----
    def _on_ctx_message(self, msg_type: bytes, payload: bytes, send_id: bytes) -> None:
        if self.ctx.on_message(msg_type, payload):
            return
        if not self.transport.handle_message(msg_type, payload, send_id):
            self._log(f"[kv-round-trip] context listener: unhandled message {msg_type!r}")

    def _on_gen_message(self, msg_type: bytes, payload: bytes, send_id: bytes) -> None:
        if self.gen.on_message(msg_type, payload):
            return
        if not self.transport.handle_message(msg_type, payload, send_id):
            self._log(f"[kv-round-trip] generation listener: unhandled message {msg_type!r}")

    # ---- KVCacheManagerV2 hooks (executor thread) ----
    def on_context_done(
        self,
        req: Any,
        kv_cache: Any,
        idle_drop_from_block: Optional[int] = None,
        idle_drop_key: Optional[str] = None,
    ) -> None:
        """A context-only request's prompt is committed and committing stopped: plan its chain.

        ``idle_drop_from_block`` / ``idle_drop_key``: the block and key the idle child-chain tracker planned this commit
        from, when it tracks the chain (``keep_away_tail`` ``idle_drop`` re-attaches it after the land).
        """
        if not getattr(req, "is_context_only_request", False) or req.is_dummy_request:
            return
        if self.ctx_refused:
            if not self._ctx_refusal_logged:
                self._ctx_refusal_logged = True
                self._log_error(
                    "[kv-round-trip] context role refused, it runs with KV round trip off: requires "
                    + ", ".join(self.ctx_refused)
                )
            self.ctx.stats["ctx_refused_plans"] += 1
            self.ctx.stats["ctx_role_failed"] = 1
            return
        rid = _unique_rid(req)
        if rid is None or not self.kv.activate():
            return
        if not self._ctx_activated:
            # The first context-only request: this server is a context server from now on.
            self._ctx_activated = True
            slot_bytes = int(getattr(self.kv, "slot_bytes", 0) or 0)
            pool_slots = int(getattr(self.kv, "pool_slots", 0) or 0)
            reserve, worker, follower = self.config.budget_slots(slot_bytes, pool_slots)
            self._log(
                f"[kv-round-trip] budgets: pool_slots={pool_slots} slot_bytes={slot_bytes} reserve={reserve} "
                f"worker={worker} follower={follower} (slots)"
            )
            activate = getattr(self.transport, "ctx_activate", None)
            if activate is not None and activate() is False:
                # The context core keeps every copy from now on (``no_return_path``).
                self.ctx.stats["ctx_role_failed"] = 1
                self._log_error(
                    f"[kv-round-trip] context return path {self.config.return_path} did not come up on rank "
                    f"{self.ctx.instance_rank}: this rank keeps every copy, nothing is released"
                )
        family, dup_keys = None, None
        if not self.ctx.is_pp_follower:
            # Only the rank that decides releases and admission needs the family: the admission prefilter
            # counts the live records per family. A follower releases from the first rank's ordinal.
            family = family_key(req)
            if self.dup is not None:
                # The duplicate keep (dup_keep) matches these keys against the waiting requests.
                dup_keys = self.dup.keys_for(getattr(req, "py_request_id", None), req)
                self._sync_dup_stats()
        self.ctx.ctx_plan(
            rid,
            kv_cache,
            int(req.prompt_len),
            idle_drop_from_block=idle_drop_from_block,
            idle_drop_key=idle_drop_key if idle_drop_from_block is not None else None,
            family=family,
            dup_keys=dup_keys,
        )

    # ---- keep_away_tail ----
    def _idle_drop_reattach(self, rec: AwayRecord) -> str:
        """``idle_drop``: plan the landed chain from its anchor and hand it to the idle child-chain tracker.

        From the anchor (the chain's first own block) or the stage's first released ordinal ``b0``, whichever
        is deeper: the release also covered the blocks earlier turns committed, whose references in the tracked
        handle died with the released pages, while the blocks below ``b0`` kept their pages and references.
        """
        tracker = self.kv.idle_drop_tracker()
        if tracker is None or rec.idle_drop_key is None:
            return "off"
        anchor = tracker.anchor(rec.idle_drop_key)
        start = int(anchor if anchor is not None else rec.idle_drop_from_block or 0)
        # The blocks below the first released ordinal never left: the tracked handle still references them.
        from_block = max(start, int(rec.b0))
        try:
            demote = rec.handle.plan_chain_demote(from_block)
        except (RuntimeError, ValueError):
            return "error"
        if demote is None:
            return "none"
        return tracker.reattach(rec.idle_drop_key, demote)

    # ---- duplicate-aware release (dup_keep) ----
    def bind_waiting_requests(self, waiting: Callable[[], Iterable[Tuple[int, Any]]]) -> None:
        """``waiting()`` yields ``(request id, request)`` of every request waiting at this server, not admitted."""
        if self.dup is not None:
            self.dup.bind(waiting)

    def _dup_keep(self, rec: AwayRecord) -> int:
        out = self.dup.match_depth(rec.dup_keys, self._exec_iter)
        self._sync_dup_stats()
        return out

    def _sync_dup_stats(self) -> None:
        for name, value in self.dup.stats.items():
            self.ctx.stats[f"dup_{name}"] = value
        self.ctx.stats["dup_key_us"] = int(self.dup.key_ms * 1e3)
        self.ctx.stats["dup_build_us"] = int(self.dup.build_ms * 1e3)

    def on_ctx_closed(self, req: Any) -> None:
        """The request's cache closed: release its chain (or cancel the plan)."""
        if not self.kv.active:
            return
        rid = _unique_rid(req)
        if rid is not None:
            self.ctx.ctx_release(rid)

    def gen_park(self, req: Any, kv_cache: Any) -> bool:
        """Instead of closing a tracked generation cache; False: not tracked, close as usual."""
        if not self._gen_active:
            return False
        rid = _unique_rid(req)
        if rid is None or not self.gen.is_tracked(rid):
            return False
        self._prompt_tokens.pop(rid, None)
        return self.gen.gen_free(
            rid, kv_cache, _free_reason(req), read_pages=lambda: self._gen_fa_pages(kv_cache)
        )

    def _own_fa_layout(self, layout_of: Callable[[int], Any]) -> Any:
        """This rank's full-attention pool layout (``Sender.round_trip_fa_pool_layout``), or None before the life
        cycle is known."""
        lc = self.kv.life_cycle()
        return None if lc is None else layout_of(int(lc))

    def _gen_fa_pages(self, kv_cache: Any) -> Optional[np.ndarray]:
        """The cache's current full-attention page indices by block ordinal (-1 for a block without a page),
        or None when they cannot be read."""
        lc = self.kv.life_cycle()
        if lc is None or kv_cache is None:
            return None
        try:
            return np.fromiter(
                kv_cache.get_aggregated_page_indices(lc, valid_only=False), dtype=np.int64
            )
        except (RuntimeError, ValueError, TypeError, AttributeError) as e:
            self.gen.stats["page_read_errors"] += 1
            if self.gen.stats["page_read_errors"] == 1:
                self._log(
                    f"[kv-round-trip] reading a generation cache's page indices failed: {e!r}"
                )
            return None

    def deficit_slots(self, pool_group_id: int) -> int:
        """GPU slots of ``pool_group_id`` the admission snapshot must keep free for the reserve."""
        if not self.kv.active or pool_group_id != self.kv.fa_pool_group:
            return 0
        return int(self.ctx.reserve_deficit_slots())

    def reset(self) -> None:
        if self.kv.active:
            self.ctx.reset()

    # ---- transceiver hooks ----
    def ctx_send_completed(self, rid: int) -> None:
        """The send completed in the consensus; called before the send session is retired."""
        rec = self.ctx.ledger.get(rid)
        if rec is None:
            return
        lc = self.kv.fa_life_cycle
        peers: Dict[int, GenPeer] = {}
        for info, endpoint in self._worker.round_trip_peer_snapshot(rid):
            tables = info.block_ids_per_layer_groups
            table = None
            attention_dp = False
            # The generation rank numbers its layer groups itself: take its group of this rank's FA group.
            peer_group = (
                self._peer_group(info.instance_name, int(info.instance_rank), lc)
                if lc is not None
                else None
            )
            if peer_group is not None:
                peer_lg, attention_dp = peer_group
                if peer_lg < len(tables):
                    table = np.asarray(tables[peer_lg], dtype=np.int64)[: rec.n_prompt_blocks]
            round_trip_return = info.round_trip_return if endpoint and table is not None else None
            peers[int(info.instance_rank)] = GenPeer(
                instance_name=info.instance_name,
                instance_rank=int(info.instance_rank),
                endpoint=endpoint or "",
                fa_table=table if table is not None else np.zeros(0, dtype=np.int64),
                fa_digest=table_digest(table),
                round_trip_return=round_trip_return,
                attention_dp=attention_dp,
            )
        self.ctx.ctx_snapshot(rid, peers)

    def _peer_group(self, instance: str, rank: int, lc: int) -> Optional[Tuple[int, bool]]:
        sender = getattr(self._worker, "round_trip_sender", None)
        finder = getattr(sender, "round_trip_peer_layer_group", None)
        if finder is None:
            return lc, False
        return finder(instance, rank, lc)

    def _release_check(self, rec: AwayRecord) -> Optional[str]:
        """Context core release check (executor thread): None when the return from this record's generation
        ranks writes every byte the full-attention layer group holds in each pool of its slot, else the reason
        this rank keeps its copy.

        The answer is computed once per generation peer layout from the forward pairs in reverse for one block
        (``Sender.round_trip_build_return_meta`` on page 0 of both sides: address arithmetic only), and logged once as
        a ``[kv-round-trip-coverage]`` line with the covered, needed and slot bytes of every pool.
        """
        key = tuple(sorted((p.instance_name, int(p.instance_rank)) for p in rec.gen_peers.values()))
        cached = self._coverage.get(key)
        if cached is not None:
            return cached or None
        sender = getattr(self._worker, "round_trip_sender", None)
        layout_of = getattr(sender, "round_trip_fa_pool_layout", None)
        lc = self.kv.fa_life_cycle
        if layout_of is None or lc is None:
            if not self._coverage_unavailable_logged:
                self._coverage_unavailable_logged = True
                self._log(
                    "[kv-round-trip-coverage] no return coverage check on this sender: releases are not checked"
                )
            return None
        page0 = np.zeros(1, dtype=np.int64)
        try:
            layout = layout_of(int(lc))
            dst_parts, size_parts = [], []
            for instance, rank in key:
                _, dst, sizes, _ = sender.round_trip_build_return_meta(
                    instance, rank, int(lc), page0, page0
                )
                dst_parts.append(np.asarray(dst, dtype=np.int64))
                size_parts.append(np.asarray(sizes, dtype=np.int64))
        except (KeyError, ValueError, IndexError, AttributeError, TypeError) as e:
            self._coverage_errors_logged += 1
            if self._coverage_errors_logged <= 3:
                self._log(
                    f"[kv-round-trip-coverage] rid={rec.rid} gen={list(key)}: check failed: {e!r}"
                )
            return "coverage_error"
        dst = np.concatenate(dst_parts) if dst_parts else np.zeros(0, np.int64)
        sizes = np.concatenate(size_parts) if size_parts else np.zeros(0, np.int64)
        ok, pools, stray = return_coverage(layout, dst, sizes)
        # Fragment geometry of one block (per generation rank): the descriptor count of a copy-engine return.
        frags = [int(a.size) for a in size_parts]
        geometry = (
            f"frags_per_block={'/'.join(str(n) for n in frags)} "
            f"frag_bytes={int(sizes.min()) if sizes.size else 0}..{int(sizes.max()) if sizes.size else 0}"
        )
        slot_sum = sum(int(p.slot) for p in pools)
        slot_match = slot_sum == int(self.kv.slot_bytes)
        ok = ok and slot_match
        self._coverage[key] = "" if ok else "coverage"
        self._log(
            f"[kv-round-trip-coverage] rank={self.ctx.instance_rank} pp={self.ctx.pp_rank}/{self.ctx.pp_size} "
            f"lc={lc} gen={[f'{i}:{r}' for i, r in key]} ok={int(ok)} "
            f"slot_bytes={self.kv.slot_bytes} layout_slot_bytes={slot_sum} stray_bytes={stray} {geometry} "
            + " ".join(
                f"pool{i}=covered:{p.covered}/need:{p.need}/slot:{p.slot}/missing:{p.missing}"
                for i, p in enumerate(pools)
            )
        )
        return None if ok else "coverage"

    def _build_return_meta(self, rec: AwayRecord, gen_rank: int, dest: Any) -> ReturnMeta:
        """Context core meta builder (transport thread): the copy of one generation rank's share into the
        destination, from the forward pairs in reverse (``Sender.round_trip_build_return_meta``)."""
        peer = rec.gen_peers.get(gen_rank)
        if peer is None:
            raise KeyError(f"rid={rec.rid}: no generation peer of rank {gen_rank}")
        ords = np.asarray(list(dest.ordinals), dtype=np.int64)
        ctx_pages = np.asarray(list(dest.base_page_indices), dtype=np.int64)
        table = np.asarray(peer.fa_table, dtype=np.int64)
        if ords.size and (ords.min() < 0 or ords.max() >= table.size):
            raise ValueError(
                f"rid={rec.rid}: a destination ordinal is outside the generation table"
            )
        gen_pages = table[ords]
        sender = self._worker.round_trip_sender
        src, dst, sizes, device_id = sender.round_trip_build_return_meta(
            peer.instance_name,
            peer.instance_rank,
            int(self.kv.fa_life_cycle),
            ctx_pages,
            gen_pages,
        )
        return ReturnMeta(
            rid=rec.rid,
            gen_rank=gen_rank,
            ordinals=ords,
            src_ptrs=src,
            dst_ptrs=dst,
            sizes=sizes,
            gen_device_id=device_id,
        )

    def gen_note_prompt(self, rid: int, req: Any) -> None:
        """Before a receive is fetched: the prompt length its dispatch tracks."""
        self._prompt_tokens[int(rid)] = int(req.prompt_len)

    def on_dispatch(
        self, task: Any, receiver_req: Any, peer_infos: Any, ranks: Sequence[int]
    ) -> Optional[str]:
        """Receiver.dispatch_task: track the receive; the return path its request info carries."""
        rid = int(receiver_req.unique_rid)
        n_prompt = self._prompt_tokens.pop(rid, None)
        if n_prompt is None or self.gen.is_tracked(rid):
            return None
        if getattr(peer_infos, "round_trip_return", None) != self.config.return_path:
            # The context instance does not release chains on this return path (KV round trip off there, another path,
            # or a context role it may not run): it keeps its copy, so the receive is not tracked and its
            # cache closes as usual.
            self.gen.stats["untracked_ctx_off"] += 1
            return None
        lc = self.kv.life_cycle()
        tables = receiver_req.block_ids_per_layer_groups
        if lc is None or lc >= len(tables):
            return None
        n_blocks = -(-n_prompt // self.kv.tokens_per_block)
        fa_table = np.asarray(tables[lc], dtype=np.int64)[:n_blocks]
        peers = [
            CtxPeer(
                instance_name=peer_infos.instance_name,
                instance_rank=int(rank),
                endpoint=peer_infos.sender_endpoints[rank],
            )
            for rank in ranks
        ]
        note_peers = getattr(self.transport, "gen_note_peers", None)
        if note_peers is not None:
            # A transport that connects to context ranks itself (return path) starts that here, long before the READY.
            note_peers(peers)
        peers_ready = getattr(self.transport, "gen_peers_ready", None)
        if peers_ready is not None and not peers_ready(peers):
            # This rank could not serve a READY to every context rank yet (their information is still being
            # fetched, or a context rank never answers): the receive is not tracked, so the context rank keeps
            # its copy instead of releasing a chain that would come back as a drop.
            self.gen.stats["untracked_peers_not_ready"] += 1
            return None
        self.gen.gen_track(rid, peers, n_prompt, fa_table)
        if not self._gen_active:
            self._gen_active = True
            self.gen.slot_bytes = int(self.kv.slot_bytes)
        return self.config.return_path

    def gen_early_ready(self, req: Any) -> None:
        """Executor: the generation request finishes at the next iteration (``GENERATION_TO_COMPLETE``)."""
        if not self._gen_active or not self.config.early_ready:
            return
        rid = _unique_rid(req)
        if rid is not None:
            cache_map = getattr(self._kvm, "kv_cache_map", None)
            kv_cache = cache_map.get(req.py_request_id) if cache_map is not None else None
            self.gen.gen_early_ready(
                rid, read_pages=lambda: self._gen_fa_pages(kv_cache), num_tokens=_num_tokens(req)
            )

    def gen_maybe_early_return(self, req: Any, tokens_per_iter: int) -> None:
        """Executor, every generation request that does not finish at the next iteration: with
        ``early_return_iters`` = n > 0, announce the return of a fixed-length request (no end id, no stop
        words) once it can finish within n + 1 iterations at ``tokens_per_iter`` tokens per iteration."""
        n = self.config.early_return_iters
        if n <= 0 or not self._gen_active or not self.config.early_ready:
            return
        if not fixed_length(req):
            return
        try:
            remaining = int(req.max_new_tokens) - int(req.max_num_generated_tokens)
        except (AttributeError, TypeError, ValueError):
            return
        if remaining > (n + 1) * max(1, int(tokens_per_iter)):
            return
        rid = _unique_rid(req)
        if rid is None or not self.gen.is_tracked(rid):
            return
        cache_map = getattr(self._kvm, "kv_cache_map", None)
        kv_cache = cache_map.get(req.py_request_id) if cache_map is not None else None
        if self.gen.gen_early_ready(
            rid, read_pages=lambda: self._gen_fa_pages(kv_cache), num_tokens=_num_tokens(req)
        ):
            self.gen.stats["ready_early_return"] += 1

    def gen_note_suspend(self, req: Any) -> bool:
        """KVCacheManagerV2.suspend_request, before the cache is suspended (its page indices change). False:
        a READY went out since ``gen_holds``; the cache is not suspended."""
        if not self._gen_active:
            return True
        rid = _unique_rid(req)
        if rid is None:
            return True
        return self.gen.gen_note_suspend(rid)

    def gen_holds(self, req: Any) -> bool:
        """Whether the request's pages must not be suspended or moved (a return is out)."""
        if not self._gen_active:
            return False
        rid = _unique_rid(req)
        if rid is None or not self.gen.gen_holds(rid):
            return False
        self.gen.stats["suspend_refused_held"] += 1
        return True

    def gen_receive_done(self, rid: int, verified: bool) -> None:
        if self._gen_active:
            self.gen.gen_mark_verified(rid, verified)

    def gen_step(self) -> None:
        """Every generation transfer status check, on every rank of the consensus group."""
        if self._gen_active:
            advance = self._gen_step_iter != self._exec_iter
            self._gen_step_iter = self._exec_iter
            self.gen.gen_step(advance=advance)

    def _gen_agree(self, resolved: List[int]) -> Set[int]:
        """Close what every rank resolved."""
        if self._gen_allgather is None:
            return set(resolved)
        views = self._gen_allgather(sorted(resolved))
        close = set(int(r) for r in views[0]) if views else set()
        for r in views[1:]:
            close &= set(int(x) for x in r)
        return close

    # ---- PP lagged consensus ----
    def pp_report(self) -> Optional[Dict[str, Any]]:
        if not self.ctx.is_pp_follower:
            return None
        return self.ctx.pp_report()

    def pp_accept_report(self, stage: int, report: Optional[Dict[str, Any]]) -> None:
        if report:
            self.ctx.pp_accept_report(stage, report)

    def pp_decision(self) -> Optional[Dict[str, Any]]:
        return self.ctx.pp_decision()

    def pp_apply(self, decision: Optional[Dict[str, Any]]) -> None:
        if decision and self.ctx.is_pp_follower:
            self.ctx.pp_apply(decision)

    # ---- executor ----
    def ctx_step(self) -> None:
        """Once per executor iteration on every rank (also ticks the iteration count of the generation core)."""
        self._exec_iter += 1
        if self.kv.active:
            self.ctx.ctx_step()

    def admission(
        self, waiting: Iterable[Any], agreed: Optional[Callable[[int], bool]] = None
    ) -> FrozenSet[int]:
        """Request ids held out of this iteration's reservations and scheduling.

        ``agreed(request_id)``: whether the PP stage agreement has proposed or confirmed a reuse depth for the
        request (``KvRoundTripCtxCore.admission``); None without the agreement.
        """
        if not self.kv.active or (len(self.ctx.ledger) == 0 and not self.ctx.has_holds()):
            return frozenset()
        return frozenset(self.ctx.admission(list(waiting), self.kv.probe_away, agreed))

    def shutdown(self) -> None:
        if self._shut:
            return
        self._shut = True
        # Generation drain (no READY any more, the READYs out aborted and waited for), context shutdown (exit
        # fences, the exit announced, the orphans waited for), then the transports (GONE, lingering sockets, the
        # copy stream waited for before the imports are unmapped), then the parked caches, the wire and the pages.
        try:
            self.gen.drain()
            if self.kv.active:
                self.ctx.shutdown()
            self.transport.shutdown()
        finally:
            self.gen.shutdown()
            if self.ctx.stats["exit_fences"]:
                time.sleep(EXIT_FENCE_FLUSH_S)
            self.wire.close()
            self.kv.release()


def deployment_facts(executor: Any) -> DeploymentFacts:
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    kvm = executor.kv_cache_manager
    mapping = executor.dist.mapping
    kv_cache_config = getattr(kvm, "kv_cache_config", None)
    return DeploymentFacts(
        kv_cache_manager_v2=isinstance(kvm, KVCacheManagerV2),
        python_transceiver=callable(
            getattr(executor.kv_cache_transceiver, "round_trip_attach", None)
        ),
        block_reuse=bool(getattr(kvm, "enable_block_reuse", False)),
        all_reusable=True,
        pp_size=int(mapping.pp_size),
        tp_size=int(mapping.tp_size),
        cp_size=int(mapping.cp_size),
        attention_dp=bool(mapping.enable_attention_dp),
        pp_lagged_consensus=getattr(executor, "_pp_disagg_lag", None) is not None,
        defer_close=bool(getattr(kvm, "_defer_close_enabled", False)),
        beam_width=int(getattr(executor, "max_beam_width", 1)),
        kv_connector=getattr(executor, "kv_connector_manager", None) is not None,
        pool_rebalance=bool(getattr(kv_cache_config, "enable_kv_pool_rebalance", False)),
        pp_stage_agree=getattr(executor, "_pp_stage_agree", None) is not None,
    )


def _waiting_requests(executor: Any) -> Iterable[Tuple[int, Any]]:
    """``(request id, request)`` of the executor's active context requests whose first chunk has not run,
    then of its queued executor requests."""
    for req in executor.active_requests:
        if waiting_first_chunk(req):
            yield req.py_request_id, req
    for item in executor.waiting_queue:
        request = getattr(item, "request", None)
        if request is not None:
            yield item.id, request


def create_round_trip_runtime(executor: Any) -> Optional[KvRoundTripRuntime]:
    """The executor's KV round trip runtime, or None with ``TRTLLM_KV_ROUND_TRIP`` off or without a cache transceiver.

    Raises:
        ValueError: KV round trip is on and this deployment misses one of its requirements, or the return path has no
            registered transport in this build.
    """
    config = KvRoundTripConfig.from_env()
    if config is None:
        return None
    transceiver = executor.kv_cache_transceiver
    if transceiver is None:
        _log(
            "[kv-round-trip] TRTLLM_KV_ROUND_TRIP=1 on a server without a cache transceiver: nothing to do"
        )
        return None
    facts = deployment_facts(executor)
    missing = refusals(facts)
    if missing:
        raise ValueError("TRTLLM_KV_ROUND_TRIP=1 requires " + ", ".join(missing) + ".")
    if getattr(getattr(executor, "kv_cache_manager", None), "is_estimating_kv_cache", False):
        # The KV-cache estimation executor only profiles memory and is torn down before serving. Its pools
        # are a small trial allocation (often one fabric chunk, which the return path cannot export), so it
        # runs without KV round trip; the serving executor built after it attaches KV round trip and runs the start-up
        # checks.
        _log(
            "[kv-round-trip] KV-cache estimation executor: KV round trip is attached to the serving executor only"
        )
        return None
    runtime = transceiver.round_trip_attach(config, pp_stage_agree=facts.pp_stage_agree)
    if runtime is not None and config.dup_keep:
        runtime.bind_waiting_requests(lambda: _waiting_requests(executor))
    lag = getattr(executor, "_pp_disagg_lag", None)
    if lag is not None:
        lag.kv_round_trip = runtime
    return runtime
