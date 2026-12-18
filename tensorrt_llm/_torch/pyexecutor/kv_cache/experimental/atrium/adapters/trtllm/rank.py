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
"""One GPU worker's side of atrium: admissions and landings (ctx), claims (gen), holds, moves, drops.

Two threads touch an ``AtriumRank``:

- the **executor thread** calls the ``exec_*`` methods and the engine's queries (``ctx_parked``,
  ``held_prompt_tokens``, ``reclaimable_pages``, ``holds_pages``, ``gen_init_wait``). They read a few slot ids, queue
  snapshot copies on the execution stream, record one CUDA event at most and queue a job: no message, no hashing. The
  manager is called on this thread only when a first chunk finds no reserved snapshot set (it borrows one) and when a
  rank frees offered pages itself (``exec_deficit`` / ``exec_round``, ``exec_ctx_deficit``; ``localreclaim.py``);
- the **pool thread** calls ``pump`` in a loop (``run``): it talks to the service, computes keys, allocates receive
  slots, issues copy-engine copies, polls their events, publishes landings, takes finished requests' caches over as
  holds and lets their pages go in bounded slices when the directory drops them.

The KV cache manager is reached only through a backend object (``backend.KvcmBackend`` on a GPU, a fake in the unit
tests), so the agent holds the whole protocol logic and is tested without a GPU.

This module holds the agent's state (``__init__``), the pool thread's loop, the messages and the stats line. Its other
parts are mixins, one module each: ``executor.py`` (the executor's hooks), ``staging.py`` (land at enqueue),
``ctxdemand.py`` (a ctx pool's demand, the landing budget and queue), ``landing.py``, ``takeover.py`` (prefill reports,
claims, a TP member's lockstep steps), ``holds.py``, ``orders.py`` (drops and moves), ``readpressure.py`` (a test),
``landadmit.py``, ``stores.py``, ``exportepoch.py``, ``prefixstream.py``; ``rankstate.py``: records and constants.

Life of a request here:

ctx  admit (keys -> service: lookup + acquire) -> PLAN -> receive slots, copies from each source (own GPU, a peer GPU,
     any host arena) -> landed (publish into the reuse tree; the request becomes schedulable) -> prefill end (FA slots
     and a window snapshot copied into lent pages -> PREFILL) -> request freed: its cache becomes a hold of FA [0, k)
     -> the directory drops what it does not keep here (after the gen claimed the chain, all of it).
gen  KV received -> CLAIM (FA main copy = this rank) -> request freed: its cache becomes a hold of the prompt FA
     -> GEN_DONE -> the service orders the spill to this node's host -> copies -> DONE -> the directory drops the GPU
     copy.
"""

import collections
import os
import threading
import time
from typing import Dict, List, Optional

from ... import metrics
from ...metrics import schema as MS
from ...metrics.gcpause import GcPauses
from ...mover.pacer import PacedJob
from ...service import protocol as P

from . import failover, landslots, tpctx, transfers
from .gather import GangReader
from .launchahead import LaunchAhead
from .rankstats import _Lat, _PoolProf
from .localreclaim import LocalReclaim
from .slotmaps import LentPages, PendingSlots, SlotHolds
from .rankstate import CtxReq, GenReq, Hold, RankConfig
from .stores import Stores
from .ctxdemand import CtxDemand
from .executor import ExecutorHooks
from .exportepoch import ExportEpochs
from .holds import Holds
from .landadmit import LandAdmit
from .landing import Landing
from .orders import Orders
from .prefixstream import PrefixStream
from .readpressure import ReadPressure
from .staging import Staging
from .takeover import Takeover

__all__ = ["AtriumRank", "RankConfig"]


class AtriumRank(ExecutorHooks, Staging, CtxDemand, LandAdmit, Landing, Takeover, Holds, Orders, ReadPressure, Stores,
                 ExportEpochs, PrefixStream):
    def __init__(self, backend, channel, cfg: RankConfig):
        self.be, self.ch = backend, channel
        self.cfg = cfg
        self.role = cfg.role
        self.tpb = backend.tokens_per_block
        self.fa_lg = backend.fa_lg
        self.win_lg = backend.win_lg
        self.win_blocks = backend.window_blocks
        self.loc: Optional[int] = None
        self.node: Optional[int] = None
        self.locs: Dict[int, dict] = {}
        self.host_locs: Dict[int, int] = {}
        self.arenas: Dict[int, dict] = {}
        self.own_arena: Optional[int] = None
        self.gen_nodes: set = set()
        self.ready = False
        #: why the directory refused this process's hello (REFUSED: another deployment's token); it says no hello again
        self.refused: Optional[str] = None
        self._hello_answer = threading.Event()  # (WELCOME or REFUSED came: wait_hello)
        self._stores_init()  # (the handles of other processes' memory and their owners' boots: stores.py)
        self._backlog: List[dict] = []
        # executor <-> pool thread
        self._cv = threading.Condition()
        #: the holds (and the release queue, the pending slots) are the pool thread's, except that a generation rank's
        #: executor thread frees offered pages itself (localreclaim.LocalReclaim): both take this lock for them
        self._hold_lock = threading.RLock()
        self._jobs = collections.deque()
        self._ctx: Dict[int, CtxReq] = {}
        self._ctx_by_ref: Dict[str, CtxReq] = {}
        self._gen: Dict[int, GenReq] = {}
        self._gen_by_ref: Dict[str, GenReq] = {}
        # pool thread only
        self._holds: Dict[int, Hold] = {}
        self._holds_by_ref: Dict[str, List[int]] = collections.defaultdict(list)
        self._slot_holds = SlotHolds()  # FA slot -> (hold id, ordinal) entries keeping it (in arrays)
        #: FA slot -> [(running request, ordinal)]: the pages a request named in its prefill report / claim until its
        #: hold exists (the reuse tree shares a page between concurrent requests with a common prefix: a slot may have
        #: several). A drop that comes first is remembered on each of them (``early_drops``, ordinals) and applied when
        #: the hold is made (``_apply_early``)
        self._pending_slots = PendingSlots()  # (in arrays)
        self._hid = 0
        self._to_release = collections.deque()  # (hid, ordinals)
        self._win_tags: Dict[int, list] = {}  # window slot in use -> its snapshot record (shared by its slots)
        #: snapshot records [tags, slots, event or None, slots in use or None] whose pages go back (or into the
        #: reserve) once the event is done
        self._snap_release = collections.deque()
        self._prefill_wait: list = []  # (request, FA slots, executor event): prefill reports waiting for the forward
        #: lent window page sets ready for the executor's snapshot copies (refilled by the pool thread)
        self._snap_reserve = collections.deque()
        #: window page sets borrowed by the pool thread whose copies have not started: first tag -> the event after the
        #: borrow (on the backend's borrow stream). A copy into the set on another stream (a landing's, the executor's)
        #: waits for it first: the borrow ordered only the borrow stream after the pages' previous users (often the
        #: executor's forward in flight, for window pages a receive cache let go at its prefill end)
        self._set_ev: Dict[int, object] = {}
        # snapshot page sets kept ready (each win_blocks window pages) for first chunks; at ctx saturation several
        # first chunks start in one pass: with 2, 33 of 240 prefills went without an end snapshot and the next turn
        # resumed one turn back. A first chunk that finds none borrows on the spot.
        self.snap_reserve_target = int(os.environ.get("TRTLLM_ATRIUM_SNAP_RESERVE", "4"))
        # without the service (failover.py): degraded after svc_timeout_s of silence (0: never), hello every rejoin_s
        self.degraded = False
        self.svc_timeout_s = float(os.environ.get("TRTLLM_ATRIUM_SERVICE_TIMEOUT_S", "60"))
        self.rejoin_s = 5.0
        self._t_svc = self._t_rejoin = time.monotonic()
        self.boot = f"{os.getpid()}-{time.time_ns()}"  # this process (a repeated hello of it is not a restart)
        self._landing: List[CtxReq] = []
        #: [id, event, t0, bytes, reason, NIC handles, NIC failures, (t_order, src, dst, kind, op, via NIC), lent pages]
        self._moves: List[list] = []
        transfers.init(self)  # (policy move_deadline_s, from READY: transfers in flight past it fail)
        self._held_blocks = 0
        #: page releases to the manager: [seconds in its calls, calls, pages, seconds closing holds] (a reclaim's slow
        #: log line splits its time with it)
        self._rel_acc = [0.0, 0, 0, 0.0]
        self._stop = False
        self._thread: Optional[threading.Thread] = None
        # stats
        self.counters = collections.Counter()
        #: a member of an attention-TP instance: its page changes wait for lockstep points (lockstep.py); of a context
        #: instance, its context side too (tpctx.py)
        self.lockstep = self.tpctx = None
        if cfg.instance:
            from .lockstep import MemberChannel

            self.ch = MemberChannel(self.ch, int(cfg.instance["member"]) == 0, self.counters)
        self.lat: Dict[str, _Lat] = collections.defaultdict(_Lat)
        self.exec_ms: Dict[str, _Lat] = collections.defaultdict(_Lat)
        #: the engine adapter times each whole hook call (hook_time) instead of the exec_* methods' own share
        self.hooks_timed = False
        #: ctx: how long the scheduler waits for unanswered lookups (s), and after how long an unanswered lookup is a
        #: miss
        # (measured: answers took 0.8 s at the median and up to 4.5 s under load, and every one past the old 2 s
        # recomputed its whole prompt; the timeout is for a lost service, not a slow one)
        self.admit_timeout_s = 10.0
        self._pressure: Optional[dict] = None  # operator read-pressure test (config "read_pressure")
        self._claim_bytes = 0  # gen: an admission claim waiting to be sent (bytes)
        #: ctx: claims on one pool other than the FA pool, waiting to be sent ({layer group: bytes}; the window-pool
        #: hold-and-wait breaker, _break_window_wedge)
        self._claim_pool: Dict[int, int] = {}
        # ctx VRAM pool: FA slot -> tag of a page lent for a pulled unit (changed under reclaim.lock)
        self._fa_lent = LentPages()
        self._landing_retry: list = []  # (request, plan, next try, deadline): landings waiting for a claim
        #: TRTLLM_ATRIUM_KEEP_LOG_HANDLERS (connector, default on): every log period, replace a closed TRT-LLM handler
        self.keep_log_handlers = False
        #: (connector) the node's processes by anonymous memory, logged every node_report_s by one process per node
        self.node_report = None
        self.node_report_s = 60.0
        self._t_node = 0.0
        self.copies = False  # secondary copies in the directory (the service says so at READY)
        # TRTLLM_ATRIUM_TRACE_KEYS=M: log ref, prompt length and chain keys at lookup, publish and claim for one
        # conversation in M (protocol.trace_pick: the same conversations in every process and the service)
        self.trace_keys = int(os.environ.get("TRTLLM_ATRIUM_TRACE_KEYS", "0") or 0)
        # ctx claims: what the requests waiting here need beyond their prompts, once in all (one chunk + the ADP dummy);
        # the connector sets it from the engine (connector._engine_chunk) unless the environment does
        self.ctx_claim_reserve_tokens = int(os.environ.get("TRTLLM_ATRIUM_CTX_CLAIM_RESERVE_TOKENS", "16384"))
        self.landing_claim_s = 1.0
        self.landing_retry_s = 0.02
        # landing admission (without it, requests landed their prefixes far ahead of their prefill and filled the
        # ctx's HBM; the scheduler could not start the requests at the front, everything stalled), on the FA pool
        # (the pool the scheduler's page budget reads):
        # - a landing starts only while its prefix + its prefill KV fit in capacity x (1 - land_margin), less what the
        #   requests already admitted here will still allocate (started: the rest of their prompt; landed: their
        #   prefill; fetched misses: their whole prompt) and less a slack for the scheduler's page budget, which counts
        #   a landed request's prompt whole although its prefix is already held (the largest landed prefix, plus one
        #   chunk)
        # - none starts while the pool is fuller than land_hw (free + evictable below 1 - land_hw of it)
        # - in the scheduler's order: the ones waiting longer than land_aged_s first, oldest first (one that does not
        #   fit holds back everything behind it), then the shortest prefill first (one that does not fit is passed over)
        # - land_queue_s: a landing that waits longer gives up (the request computes)
        # - the window pool too: KVCM v2 resumes (admits) no cache while any pool group is above its resume floor, and
        #   the free bytes are the room above it. A landing that leaves no room there for the window pages its request
        #   holds when it starts (``_land_win_bytes``) lands a prefix the engine cannot start: the engine gives it back
        #   and admits the request again (one request landed its 21 GiB prefix every half second for 25 minutes while
        #   snapshots held the window pool; with the window pool that short the directory is already below its low
        #   watermark there and demoting)
        # - readmit_s: a request whose landed prefix the engine gave back before it started (any refusal the budget did
        #   not foresee) lands again, once admitted again, only after readmit_s, twice as long after each such return
        #   (beyond land_queue_s it computes)
        self.land_margin = float(os.environ.get("TRTLLM_ATRIUM_LAND_MARGIN", "0.05"))
        self.land_hw = float(os.environ.get("TRTLLM_ATRIUM_LAND_HW", "0.90"))
        self.land_aged_s = float(os.environ.get("TRTLLM_ATRIUM_LAND_AGED_S", "2.0"))
        self.land_queue_s = float(os.environ.get("TRTLLM_ATRIUM_LAND_QUEUE_S", "60"))
        self._land_admit_init(cfg)  # (its switches and measurements: landadmit.py)
        self.readmit_s = float(os.environ.get("TRTLLM_ATRIUM_READMIT_S", "1.0"))
        self._returned: "collections.OrderedDict[int, int]" = collections.OrderedDict()  # request id -> its returns
        # hold-and-wait breaker: landed requests that have not started hold their prefixes' pages; when those are the
        # pages the engine needs to run any chunk (the pool above its resume floor) and no chunk ran for ctx_wedge_s,
        # the newest landings let their pages go -- as many as one chunk needs -- and compute their prompts
        # (_break_wedge). 0: off.
        self.ctx_wedge_s = float(os.environ.get("TRTLLM_ATRIUM_CTX_WEDGE_S", "2"))
        # starvation guard: a request schedulable here and not started for ctx_starve_s while the engine's page budget
        # refuses it (or no scheduler pass ran: the engine idles) is owed the pages atrium holds on this GPU (lent to
        # ctx-pool units, held at rest): the FREE report claims what it needs. 0: off.
        self.ctx_starve_s = float(os.environ.get("TRTLLM_ATRIUM_CTX_STARVE_S", "5"))
        # ctx: a request's cache lets its pages go on a hold stream that waits for the request's last forward, moved
        # there right after its last chunk is committed (exec_last_use; backend.last_use). Off: the move is made when
        # the request ends, and the wait covers every forward the executor queued by then. On, it engages while the
        # host runs ahead of the GPU (_releases_at_last_use): declared by the engine, or measured from the prefills
        self.release_at_last_use = (os.environ.get("TRTLLM_ATRIUM_RELEASE_AT_LAST_USE", "0") == "1"
                                    and (cfg.caps is None or cfg.caps.pool_thread_pages))
        self.launch = LaunchAhead()
        self._t_ctx_pass = time.monotonic()  # the engine's last scheduler pass (exec_ctx_pass)
        self._starve_max_s = 0.0  # the longest such wait seen
        self._t_ctx_chunk = time.monotonic()  # the last context chunk this rank ran (any request)
        self._t_wedge = 0.0  # the breaker's last action
        self._t_wedge_look = 0.0  # its last look at the pool (at most every 0.1 s)
        self._wedge_open = 0.0  # an action whose recovery (the next chunk) is not measured yet
        # the engine's page budget subtracts a landed prefix this rank holds (kv_hooks held_prompt_tokens): no slack
        # for its double count (set by the connector from the engine's kv_hooks.OPTIONAL_METHODS)
        self.engine_held_hook = False
        # the engine's page budget counts the pages atrium can give back here (lent to ctx-pool units, held at rest:
        # reclaimable_pages) as available, and a pass that could lack pages asks for them before it allocates
        # (exec_ctx_deficit) (set by the connector from kv_hooks.CAPABILITIES "ctx_page_budget_reclaimable"): the
        # FREE report then claims what the engine allocates within the claim horizon only (_ctx_demand)
        self.engine_ctx_reclaimable = False
        # the claim horizon (s; 0: two FREE report periods): a demotion is a C2C copy (~20 ms for 4 GB); what takes
        # time is the report period and its round trip
        self.ctx_demand_s = float(os.environ.get("TRTLLM_ATRIUM_CTX_DEMAND_S", "0") or 0)
        self._pass_dt = 0.25  # ctx: the engine's scheduler pass interval (EWMA, s)
        self._free_soon = False  # ctx: a pass refused a first chunk for pages: a FREE report goes out early
        # ctx: the head of the landing queue and the pages the pool held here at the queue's last look; a new head, or
        # fewer pages held while it waits, sends a FREE report at once (_pump_land_queue)
        self._land_head, self._free_now = None, False
        # ctx_hold: the pool thread's last look at the free pages against the demand; more to drop than one release
        # slice (the next pump goes on at once)
        self._t_hold = 0.0
        self._hold_more = False
        # ctx, since the last stats line: FA bytes the engine allocated here (context chunks, landings) and the
        # demand of each FREE report
        self._alloc: Dict[str, float] = collections.Counter()
        self._t_alloc = time.monotonic()
        self._demands: collections.deque = collections.deque(maxlen=4096)
        self._land_queue: list = []  # [(request, plan)] landings waiting for the budget
        self._land_new = False  # a plan joined the landing queue since its last look (looked at in this pump)
        self.land_poll_s = 0.02
        self._t_clock = self._t_land_poll = 0.0
        self._clock_best: Optional[tuple] = None  # (service clock - this clock, round trip) in seconds
        # the ctx's max_num_tokens: the connector sets it from the engine (connector._engine_chunk) unless the
        # environment does
        self.chunk_tokens = int(os.environ.get("TRTLLM_ATRIUM_CHUNK_TOKENS", "8192"))
        self.land_reserve = landslots.attach(backend, cfg.caps, self.role, lambda: self.chunk_tokens)  # (LAND_RESERVE)
        self._t_claim = 0.0
        # gen admission liveness: the engine claims room for a generation-init request only when
        # its headroom gate refuses it (another request holds KV here). One the gate lets through whose allocation
        # then fails (no live request here; or fewer pages than the allocator wants: rank 0 held 170.8 GiB at rest
        # and could not admit a 36k-token prompt with 7.2 GiB free, nor allocate the attention-DP pad dummy, so the
        # DEP16 group scheduled empty batches for an hour) waits in DISAGG_GENERATION_INIT with nothing claimed. A
        # request waiting there gen_init_stall_s claims its prompt bytes, twice that after another gen_init_stall_s,
        # and so on (at most what this rank holds at rest), until it is admitted. 0: off.
        self.gen_init_stall_s = float(os.environ.get("TRTLLM_ATRIUM_GEN_INIT_STALL_S", "0.5"))
        self._init_seen: Dict[int, float] = {}  # gen: request id -> when it was first seen waiting for admission
        self._t_init_claim = 0.0
        # metrics (ATRIUM_METRICS; None when off: every site is one `is not None` check)
        self._mx = metrics.get()
        if self._mx is not None:
            self._mx.proc = cfg.name
            self._mx_hook = MS.H["exec_hook_ctx_ns" if self.role == "ctx" else "exec_hook_gen_ns"]
            self._mx_lock = MS.H["kvcm_lock_wait_ns"]
            self._mx_slot = self._mx.hist_id("landing_slot_wait_ns", "ns")
            self._mx_err = self._mx.counter_id("rank_errors")
            self._mx_pump = MS.H["pool_pump_ns"]
            self._mx_digest = MS.H["pool_digest_ns"]
        self._dev: Dict[int, int] = {}  # location id -> metrics device id
        self._own_dev = -1
        self._mx_step_t = 0.0
        self._mx_steps = None  # metrics.engine.StepMeter (set by the connector: it needs the executor)
        self._t_free = self._t_refill = 0.0
        # NIC warm-up (ctx): one small read from each generation GPU over each rail before its first landing
        self.nic_warm_on = os.environ.get("TRTLLM_ATRIUM_NIC_WARM", "1") != "0"
        self._t_warm = 0.0
        self._warmed: set = set()
        self._warm_tries: Dict[int, int] = collections.Counter()
        self._warm_inflight = None  # (loc, handle, t0)
        self._t0 = time.monotonic()
        self._t_log = time.monotonic()
        self.prof = _PoolProf()
        self.gcp = GcPauses.get() if os.environ.get("TRTLLM_ATRIUM_GC_TIMING", "1") != "0" else None
        self._t_sweep = time.monotonic()
        # checksum mode: digests of sampled held pages taken when the hold was made, re-checked while held (a held
        # page whose bytes change = a page the engine reused under atrium)
        self._held_dg: Dict[int, int] = {}
        self._t_heldchk = time.monotonic()
        #: gen: pages the engine lacks come from atrium's holds at once (offered units, on the executor thread)
        self.reclaim = LocalReclaim(self)
        #: landings from an attention-TP instance's host domain (head slices): staged, then gathered (gather.py)
        self.gang = GangReader(self)
        # land at enqueue (opt-in; ctx): a request's lookup and landing start when the engine enqueues it (kv_hooks
        # on_enqueue), not when its executor takes it into its active set, within a staging budget: the bytes of the
        # landings of requests still queued (from their staging to their activation: the prompt's FA pages until the
        # plan says what lands, then what lands). In the queue's order: a request that does not fit holds back the
        # ones behind it (they are admitted at activation as without staging). Its pages never keep the scheduler
        # from a chunk: a refused chunk, a deficit or the hold-and-wait breaker take staged landings back (newest
        # first), and they land again later. TRTLLM_ATRIUM_STAGE_GIB (the budget; 0: off), _STAGE_TTL_S (a staged
        # request never activated: cancelled), _STAGE_BACKOFF_S.
        self.stage_budget = 0
        self.stage_ttl_s = float(os.environ.get("TRTLLM_ATRIUM_STAGE_TTL_S", "120"))
        self.stage_backoff_s = float(os.environ.get("TRTLLM_ATRIUM_STAGE_BACKOFF_S", "1"))
        self._stage_q: "collections.deque[tuple]" = collections.deque()  # (ref, tokens, prompt_len, scope, salt,
        # expect_gen, t_enqueue), in queue order
        self._staged: Dict[str, CtxReq] = {}  # ref -> its staged request (not active yet)
        self._stage_hold_until = 0.0  # no staging before (pressure took staged landings back)
        self._stage_ids = 0

    # ============================================================================== pool thread
    def start(self) -> None:
        self._thread = threading.Thread(target=self.run, name=f"atrium-{self.cfg.name}", daemon=True)
        self._thread.start()

    def stop(self, timeout_s: float = 5.0) -> None:
        self._epoch_close()  # (TRTLLM_ATRIUM_EXPORT_EPOCH: before the host arena and the pools close)
        self._stop = True
        self.ch.wake()
        if self._thread is not None:
            self._thread.join(timeout_s)

    def run(self) -> None:
        self.be.bind_thread()
        if self.lockstep is not None or self.cfg.instance:
            self.ch.pool_thread = threading.current_thread()
        pacer = getattr(self.be, "pacer", None)
        if pacer is not None and os.environ.get("TRTLLM_ATRIUM_PACER_WAKE", "1") != "0":
            pacer.on_done = self.ch.wake  # a move's end wakes the pool thread (no 2 ms polling while moves run)
        self.hello()
        while not self._stop:
            try:
                self.pump()
            except Exception as exc:  # noqa: BLE001 - the pool must not take the executor down; it logs and goes on
                self.counters["pump_error"] += 1
                self._error("pump", exc)
                time.sleep(0.05)
        if self.ready:
            self.ch.send({"t": P.BYE})  # (the service drops what this process held)

    def hello(self) -> None:
        if self.refused is not None:
            return
        be = self.be
        msg = {"t": P.HELLO, "name": self.cfg.name, "role": self.role, "host": self.cfg.host,
               "device": self.cfg.node_gpu, "rank": self.cfg.rank, "fingerprint": be.fingerprint(),
               "groups": be.groups_desc(), "pool_capacity": {str(k): v for k, v in be.capacity_bytes().items()},
               "export": be.export_pools() if self.role == "ctx" else None, "arena": be.arena_desc(),
               "nic": be.nic_desc(), "boot": self.boot,
               # (ctx: the engine asks for pages before it lacks them, the units offered here may be dropped then)
               "reclaim": self.role == "ctx" and self.engine_ctx_reclaimable,
               **({"platform": self.cfg.platform} if self.cfg.platform else {}), **self.cfg.hello_settings()}
        if self.cfg.token is not None:
            msg["token"] = self.cfg.token
        caps = self._ps_caps(msg)  # (the record, and prefix streaming's facts: prefixstream.py)
        if self.owner_boot:  # (TRTLLM_ATRIUM_OWNER_BOOT: every read checked against its owners' boots, stores.py)
            caps[P.CAP_OWNER_BOOT] = True
        if self.role == "ctx" and self.cfg.instance:  # (an attention-TP context member: tpctx.py)
            caps[P.CAP_PLAN_ID] = True
        self._land_caps(caps)  # (TRTLLM_ATRIUM_LAND_RECLAIMABLE: snap_offer, landadmit.py)
        self._epoch_hello(msg, caps)  # (TRTLLM_ATRIUM_EXPORT_EPOCH: export_epoch, read_epoch; exportepoch.py)
        if caps:
            msg["capabilities"] = caps
        if self.cfg.instance:
            msg["instance"] = dict(self.cfg.instance)
            msg["kv_logical"] = {str(k): int(v) for k, v in be.kv_logical().items()}
            if hasattr(be, "kv_buffers"):  # whole-head readers gather the members' slices with it
                from .gather import tp_layouts

                try:
                    lay = tp_layouts(be.kv_buffers(), int(self.cfg.instance["members"]))
                    msg["layout"] = {str(lg): x.to_doc() for lg, x in sorted(lay.items())}
                except Exception as exc:  # noqa: BLE001 - without it the instance's host domain is not read
                    self.counters["layout_unknown"] += 1
                    self._log("warning", f"no layout of this instance's blocks ({exc!r}): its host domain is not read")
        self.ch.send(self.cfg.said_hello(msg))  # (the first is logged with its node facts: rankstate.said_hello)

    def busy(self) -> bool:
        return bool(self._landing or self._moves or self._to_release or self._snap_release or self._jobs
                    or self._prefill_wait or self._gl_live)

    def _wait_s(self) -> float:
        """How long the pool thread may block for messages: it wakes for GPU work in flight and releases at a few ms,
        otherwise for a message, an executor job (wake pipe), messages held back by a wait for a peer's export (at once:
        stores._ask_peer) or the next free-bytes report. A wake-up takes the GIL from the executor: no spinning."""
        if self._jobs or self._backlog:
            return 0.0
        if self._landing or self._pressure is not None or self._landing_retry or self._prefill_wait or self._gl_live:
            self.counters["pump_wait_gpu"] += 1
            return 0.002
        if self._moves:
            if self._moves_wake_on_done():
                # every move in flight is a copy pacer job, whose end wakes this thread (polling every 2 ms
                # while demotions run took the interpreter lock from the executor 500 times a second)
                self.counters["pump_wait_paced"] += 1
                return 0.05
            self.counters["pump_wait_gpu"] += 1
            return 0.002
        if self._land_queue:
            return 0.01
        if self._hold_more:
            return 0.002  # (ctx_hold: more offered pages to drop for the demand, a release slice a pump)
        if self._to_release:
            self.counters["pump_wait_release"] += 1
            return 0.002
        if self._snap_release:
            return 0.02
        due = self._t_free + (0.1 if self._free_soon else self.cfg.free_report_s) - time.monotonic()
        return min(0.25, max(0.005, due))

    def _moves_wake_on_done(self) -> bool:
        """Every move in flight is a copy pacer job (not a NIC transfer, not a plain CUDA event) and the pacer wakes
        this thread when a job ends."""
        pacer = getattr(self.be, "pacer", None)
        if pacer is None or getattr(pacer, "on_done", None) is None:
            return False
        for ent in self._moves:
            ev, nic = ent[1], ent[5]
            if nic or not isinstance(ev, PacedJob):
                return False
        return True

    def pump(self, timeout_s: Optional[float] = None) -> None:
        if timeout_s is None:
            timeout_s = self._wait_s()
        self.counters["pumps"] += 1
        if self.cfg.instance:
            self.ch.flush()  # (what the lockstep point produced on the executor thread)
            timeout_s = timeout_s if self.lockstep is None else self.lockstep.liveness(timeout_s)  # (an idle engine)
            if self.lockstep is not None and self.lockstep.parts:
                with self._hold_lock:
                    self.lockstep.start_parts()  # (move parts whose pages a lockstep point marked)
        msgs = self._backlog + self.ch.poll(0 if self._jobs else timeout_s)
        t_pump = time.perf_counter()
        c_pump = time.thread_time()
        prof = self.prof
        prof.begin()
        self._backlog = []
        if msgs:
            self._t_svc = time.monotonic()
            self.counters["pump_msgs"] += 1
            for m in msgs:
                self.counters[f"msg_{m.get('t')}"] += 1
        elif self._jobs:
            self.counters["pump_jobs"] += 1
        if msgs:
            with self._hold_lock:
                for m in msgs:
                    t1 = time.perf_counter()
                    self._on_msg(m)
                    prof.stage(f"msg_{m.get('t')}", time.perf_counter() - t1)
        while True:
            with self._cv:
                if not self._jobs:
                    break
                job = self._jobs.popleft()
            st0 = job[1] if len(job) > 1 else None
            if isinstance(st0, CtxReq) and st0.deferred_jobs is not None:
                st0.deferred_jobs.append(job)  # behind its prefill report, which waits for the forward
                continue
            t1 = time.perf_counter()
            self._run_job(job)
            prof.stage(f"job_{job[0]}", time.perf_counter() - t1)
        if self._landing_retry:
            self._retry_landings()  # (landing.py)
        if self._prefill_wait:
            self._prefill_reports()  # (takeover.py)
        if self._stage_q or self._staged:
            self._pump_stage(time.monotonic())
        t1 = time.perf_counter()
        self._pump_land_queue(force=self._land_new)
        self._check_landings()
        t2 = time.perf_counter()
        prof.stage("landings", t2 - t1)
        self._check_moves()
        t3 = time.perf_counter()
        prof.stage("moves", t3 - t2)
        if self.role == "ctx" and self.ready and self.nic_warm_on and time.monotonic() >= self._t_warm:
            self._nic_warm(time.monotonic())
        if self._pressure is not None:
            self._pressure_pump()
        if self.role == "gen":
            t1 = time.perf_counter()
            if self.reclaim.pool_round(time.monotonic()):  # (the cap path: its pages join the release queue)
                prof.stage("cap", time.perf_counter() - t1)
        t1 = time.perf_counter()
        if self.lockstep is None:  # (a TP member releases at lockstep points only)
            self._release_some()
        prof.stage("release", time.perf_counter() - t1)
        now = time.monotonic()
        if (self.role == "ctx" and self.reclaim.ctx_hold and self.ready and self.lockstep is None
                and now - self._t_hold >= self.land_poll_s):
            self._t_hold = now
            self._ctx_hold_round()
        if (self.role == "ctx" and self.win_lg is not None and len(self._snap_reserve) < self.snap_reserve_target
                and now >= self._t_refill):
            while len(self._snap_reserve) < self.snap_reserve_target:
                if not self._refill_reserve():
                    self._t_refill = now + 0.1  # refused: the window pool is short; try again later, not every pump
                    break
        if self.land_reserve is not None and self.ready:
            self.land_reserve.pump(now)  # (TRTLLM_ATRIUM_LAND_RESERVE: every 20 ms at most)
        if self.ready and self._claim_bytes and now - self._t_claim >= 0.05:
            with self._cv:
                claim, self._claim_bytes = self._claim_bytes, 0
            self._t_claim = self._t_free = now
            self._send_free(claim, lack=True)
        if self.ready and self._claim_pool:
            with self._cv:
                pool_short, self._claim_pool = self._claim_pool, {}
            self._t_free = now
            self._send_free(pool_short=pool_short)
        if self.ready and now - self._t_clock >= (10.0 if self._clock_best is not None else 1.0):
            self._clock_ping(now)
        if self.ready and (self._free_now or (self._free_soon and now - self._t_free >= 0.1)):
            self._free_now = self._free_soon = False
            if self._send_free(early=True):
                self._t_free = now
                self.counters["early_reports"] += 1
        if self.ready and now - self._t_free >= self.cfg.free_report_s:
            self._t_free = now
            self._send_free()
        if now - self._t_log >= self.cfg.log_s:
            self._t_log = now
            if self.keep_log_handlers:
                self._reopen_log_handlers()
            gcl = (" | " + self.gcp.line()) if self.gcp is not None else ""
            self._log("info", self.stats_line() + " | " + prof.line(now) + gcl)
            prof.reset(now)
        if self.node_report is not None and self.node_report_s > 0 and now - self._t_node >= self.node_report_s:
            self._t_node = now
            try:
                self._log("info", f"[atrium] {self.cfg.name}: node processes by anonymous memory (label, pid, GiB): "
                                  f"{self.node_report()}")
            except Exception as exc:  # noqa: BLE001 - a report must not stop the pump
                self._log("warning", f"[atrium] {self.cfg.name}: node process report failed: {exc!r}")
        if self._held_dg and now - self._t_heldchk >= 5.0:
            self._t_heldchk = now
            self._check_held()
        if now - self._t_sweep >= 60.0:
            self._t_sweep = now
            self._sweep(now)
        failover.pump(self, now)
        if self.tpctx is not None:
            self.tpctx.pump(now)
        prof.pump(time.perf_counter() - t_pump, time.thread_time() - c_pump)
        if self._mx is not None:
            self._mx.hist(self._mx_pump, int((time.perf_counter() - t_pump) * 1e9))

    # ------------------------------------------------------------------------------ messages
    def _on_msg(self, m: dict) -> None:
        t = m.get("t")
        if self.lockstep is not None and self.lockstep.intercept(m):
            return
        if t == P.READY:
            self._on_ready(m)
            if self.degraded:
                failover.rejoined(self)
        elif t == P.RESET:
            failover.reset(self)
        elif t == P.PLAN:
            self._on_plan(m)
        elif t == P.ACK:
            self._on_ack(m)
        elif t == P.ORDERS:
            self._on_orders(m)
        elif t == P.CONFIG:
            self._on_config(m)
        elif t == P.CLOCK:
            self._on_clock(m)
        elif t == P.WELCOME:
            self._hello_answer.set()
        elif t == P.REFUSED:
            self._on_refused(m)
        elif t == P.PEER_EXPORT:
            # answered while waiting in _ask_peer: a late one (and any other _ask_peer queued meanwhile) is dropped
            self._backlog = [x for x in self._backlog if x.get("t") != P.PEER_EXPORT]
        elif not self._ps_on_msg(m):  # (prefix streaming's messages: prefixstream.py)
            self.counters[f"msg_unknown_{t}"] += 1

    def _on_refused(self, m: dict) -> None:
        """The directory refused this process's hello (its deployment token is not the directory's): it does not
        join that pool and says no hello again. At start (never ready) the pool thread ends and wait_hello reports it
        (the connector raises: the worker fails); a degraded rank stays degraded."""
        self.refused = str(m.get("why") or "refused")
        self.counters["hello_refused"] += 1
        self._log("error", f"the atrium directory refused this process: {self.refused}")
        if not self.ready and not self.degraded:
            self._stop = True
        self._hello_answer.set()

    def wait_hello(self, timeout_s: float) -> Optional[str]:
        """(after start) Waits at most ``timeout_s`` for the directory's answer to the first hello: why it refused
        it, or None (welcomed, or no answer yet)."""
        self._hello_answer.wait(timeout_s)
        return self.refused

    def _clock_ping(self, now: float) -> None:
        self._t_clock = now
        self.ch.send({"t": P.CLOCK, "c0": time.monotonic()})

    def _on_clock(self, m: dict) -> None:
        """The service's monotonic clock against this process's (an NTP-style sample, the one of least round trip
        kept): the metrics exporter puts every process on the service's clock (without it, stage times of the ranks
        and the service were ~24 s apart and the TTFT breakdown wrong)."""
        t1 = time.monotonic()
        c0, s = m.get("c0"), m.get("s")
        if c0 is None or s is None:
            return
        self.reclaim.on_clock(c0)
        rtt = t1 - float(c0)
        if self._mx is not None and rtt >= 0:
            self._mx.clock_sample(t1, float(s) - (float(c0) + t1) / 2, rtt)  # every sample: drift, error bound
        if rtt < 0 or (self._clock_best is not None and rtt >= self._clock_best[1]):
            return
        off = float(s) - (float(c0) + t1) / 2
        self._clock_best = (off, rtt)
        if self._mx is not None:
            self._mx.update_meta(svc_offset_s=off, svc_offset_rtt_s=rtt)

    def _on_config(self, m: dict) -> None:
        path = m.get("gen_host_path")
        if path in ("nic", "fabric"):
            self.cfg.gen_host_path = path
        if "read_pressure" in m and self.role == "ctx":
            try:
                self._pressure_start(m["read_pressure"])
            except Exception as exc:  # noqa: BLE001 - a test switch; the rank goes on
                self._log("error", f"read pressure not started: {exc!r}")
                self._pressure = None
        self.counters["config"] += 1
        self._log("info", f"config: {m}")

    def _on_ready(self, m: dict) -> None:
        # the slot maps' arrays at the pool's size now: growing one later (a copy) cost a lockstep point milliseconds
        nfa = max((int(g["num_slots"]) for g in self.be.groups_desc() if int(g["lg"]) == self.fa_lg), default=0)
        self._slot_holds._ensure(nfa)
        self._pending_slots._h._ensure(nfa)
        self.loc = int(m["loc"])
        self.node = int(m["node"])
        locs, arenas = {int(x["id"]): x for x in m["locs"]}, {int(a["idx"]): a for a in m["arenas"]}
        self._retire_replaced(locs, arenas)  # (an owner that is another process now: its old handles go)
        self.locs = locs
        self.host_locs = {int(x["id"]): int(x["node"]) for x in m["hosts"]}
        # (the service lists the generation nodes when its locations do not name them all: an attention-TP
        # instance's other members' nodes, and the nodes of host daemons, whose GPUs run without atrium; their hosts
        # are reached over the NIC like a named gen node's)
        self.gen_nodes = ({int(x) for x in m["gen_nodes"]} if "gen_nodes" in m
                          else {int(x["node"]) for x in m["locs"] if x.get("role") == "gen"})
        self.arenas = arenas
        self.gang.on_ready(arenas, m.get("instance_vram"))
        self.own_arena = m.get("own_arena")
        self.copies = bool(m.get("copies", False))
        self.reclaim.configure(m.get("gen_rest"))
        transfers.configure(self, m)
        self.reclaim.ctx_hold = self.role == "ctx" and bool(m.get("ctx_hold"))
        if self.role == "ctx":
            sgib = float(os.environ.get("TRTLLM_ATRIUM_STAGE_GIB", "0") or 0)
            # land at enqueue engages only where the request's GPU is known, or predicted by the engine, at enqueue
            # (caps.py)
            stages = self.lockstep is None and (self.cfg.caps is None or self.cfg.caps.stages_at_enqueue
                                                or self.cfg.caps.stages_predicted)
            self.stage_budget = int(sgib * 2**30) if sgib > 0 and stages else 0
            if self.stage_budget:
                self._log("info", f"land at enqueue: staging budget {self.stage_budget / 2**30:.1f} GiB")
            gib = float(os.environ.get("TRTLLM_ATRIUM_CTX_DEFICIT_BIG_GIB", "1"))
            self.reclaim.ctx_big_pages = int(gib * 2**30) // max(1, self.be.page_bytes(self.fa_lg))
        if m.get("instance"):
            from .lockstep import MemberLockstep

            if MemberLockstep.on_ready(self, m["instance"]):
                self.tpctx = tpctx.start(self) if self.role == "ctx" else None
            elif self.tpctx is not None:
                self.tpctx.on_ready()
        if int(m["tpb"]) != self.tpb or int(m["fa_lg"]) != self.fa_lg:
            raise RuntimeError(f"atrium: service layout (tokens per block / FA layer group) {m['tpb']}/{m['fa_lg']} "
                               f"differs from this rank's {self.tpb}/{self.fa_lg}")
        if int(m.get("win_blocks", self.win_blocks)) != self.win_blocks:
            self._log("warning", f"snapshot blocks: service {m.get('win_blocks')}, this rank {self.win_blocks}")
        self.ready = True
        if self._mx is not None:
            self._mx_register()
        self._log("info", f"ready: location {self.loc} on node {self.node}, {len(self.locs)} GPUs, "
                          f"{len(self.arenas)} host arenas")

    # ------------------------------------------------------------------------------ stats
    def stats_line(self) -> str:
        c = self.counters
        lat = self.lat
        ex = self.exec_ms

        def s(d, k):
            x = d[k].summary() if k in d else {"n": 0}
            return f"{x.get('p50', 0):.2f}/{x.get('p99', 0):.2f}/{x.get('max', 0):.2f}" if x["n"] else "-"

        paths = {k[len("load_bytes_"):]: v for k, v in c.items() if k.startswith("load_bytes_")}
        mem = self.be.host_mem_gib() if hasattr(self.be, "host_mem_gib") else {}
        lk = (self.lockstep.line(lambda k: s(ex, k)) + f" gen_done_after_end {s(lat, 'gen_done_after_end')}"
              if self.lockstep is not None else "")  # (a member: the point's duration p50/p99/max, its phases)
        return (f"[atrium] {self.cfg.name} {self.role}: numa {mem} {self.census_line()} admits {c['admits']} "
                f"hit {c['ready_hit']} miss "
                f"{c['ready_miss']} failed {c['ready_failed']} landed_tok {c['landed_tokens']} "
                f"load_ms {s(lat, 'load_ms')} GiB {({k: round(v / 2**30, 1) for k, v in paths.items()})} "
                f"exec_ms gate {s(ex, 'gate')} prefill {s(ex, 'prefill_end')} adopt {s(ex, 'adopt')} "
                f"recv {s(ex, 'received')} reclaim lock {s(ex, 'reclaim_lock')} floor {s(ex, 'reclaim_floor')} "
                f"deficit {s(ex, 'reclaim_deficit')} cap(pool) {s(lat, 'cap_pick')}{lk} | holds {len(self._holds)} "
                f"blocks {self._held_blocks} snaps "
                f"{len(self._win_tags) // max(1, self.win_blocks)} moves {c['moves_spill']}/{c['moves_demote']} "
                f"rel_call {s(lat, 'release_call')} {self._rel_us_per_page()} drops {c['drop_fa_blocks']} unknown "
                f"{c['drop_fa_unknown_slots']} checksum {c['checksum_fa_blocks']}/{c['checksum_bad']} "
                f"errors {c['errors']} pumps/s {c['pumps'] / max(1e-9, time.monotonic() - self._t0):.1f} | "
                f"rtt {s(lat, 'admit_rtt')} alloc {s(lat, 'receive_alloc')} issue {s(lat, 'landing_issue')} "
                f"publish {s(lat, 'receive_publish')} slot_wait {s(lat, 'slot_wait')} "
                f"copy {s(lat, 'copy_after_slots')} ready_hit {s(lat, 'admit_to_ready_hit')} ready_miss "
                f"{s(lat, 'admit_to_ready_miss')} chunk {s(ex, 'chunk')} borrow {s(lat, 'snap_borrow')} digest "
                f"{s(lat, 'digest')} land_queue {s(lat, 'land_queue_ms')} chunk_slots {s(lat, 'chunk_slots')} "
                f"chunk_copy {s(lat, 'chunk_copy')} slot_wait_by_prefree none {s(lat, 'slot_wait_prefree_none')} win "
                f"{s(lat, 'slot_wait_prefree_win')} fa {s(lat, 'slot_wait_prefree_fa')} both "
                f"{s(lat, 'slot_wait_prefree_win+fa')} nic_to_landed snap_pending "
                f"{s(lat, 'nic_to_landed_snap_pending')} c2c {s(lat, 'nic_to_landed_c2c')} plain "
                f"{s(lat, 'nic_to_landed_plain')} nic_warm {s(lat, 'nic_warm')} stripes "
                f"{getattr(self.be, 'nic_striped', 0)}/{getattr(self.be, 'nic_stripe_errors', 0)} connect_timeouts "
                f"{sum(getattr(getattr(self.be, x, None), 'connect_timeouts', 0) for x in ('nic', 'nic2'))} | "
                f"{self._reclaim_line()}{self._process_line()}{landslots.line(self.land_reserve, lambda k: s(lat, k))}"
                f"{self._ps_line(lambda k: s(lat, k))} | counters {dict(sorted((k, v) for k, v in c.items() if v))}")

    def _reclaim_line(self) -> str:
        """gen: the cap, what is offered, the tombstones, and how long the engine lacked pages (count, p50,
        p99, max ms) by kind."""
        rc = self.reclaim
        if not rc.on:
            return ""
        held = f" held {self._held_blocks}" if self.lockstep is not None else ""  # (a member: what it holds at rest)
        return (f"reclaim cap {rc.cap_pages()} offered {len(rc.offered)} tomb {len(rc.tomb)} short "
                f"{rc.wait_summary()}{held} | ")

    @staticmethod
    def _process_line() -> str:
        """The process's GC (automatic collection on or off, generation counts) and TRT-LLM log handlers (a closed
        asynchronous one writes on the calling thread): what explains gen host stalls."""
        import gc

        from ...mover.nic import log_handlers_state

        return f"gc {'on' if gc.isenabled() else 'off'} {gc.get_count()} log {log_handlers_state()}"

    def _log(self, level: str, msg: str) -> None:
        log = self.cfg.log
        if log is None:
            if level in ("error", "warning") or os.environ.get("TRTLLM_ATRIUM_DEBUG") == "1":
                print(f"[atrium] {self.cfg.name} {level}: {msg}", flush=True)
            return
        getattr(log, level)(f"[atrium] {self.cfg.name}: {msg}")
