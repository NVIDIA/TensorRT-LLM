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
"""The rank agent's records: its configuration (``RankConfig``), a request's state on a ctx rank (``CtxReq``) and on
a gen rank (``GenReq``), a hold (``Hold``), and the constants its parts share (the metrics paths of a transfer, the
lockstep piece sizes).
"""

import os
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from ...metrics import schema as MS



#: rank path names (``_path``) -> metrics paths (atrium/metrics/schema.PATHS), for a landing's transfer rows
_MX_PATH = {"self": "local", "host_own": "c2c_in", "host_node": "c2c_in", "nic_host_node": "nic_read",
            "nic_host_gen": "nic_read", "nic_gpu_gen": "nic_read", "nic_host_remote": "nic_read",
            "nic_gpu_remote": "nic_read", "host_gen_fabric": "fabric_read", "host_remote": "fabric_read"}
#: move reasons of the directory's orders -> metrics reasons (schema.REASONS)
_MX_REASON = {"spill": "spill", "demote": "demote"}

#: a TP member's lockstep point does its bookkeeping in pieces of at most this many slots:
#: a finished request's hold, a drop, the forgetting of a claim's pending slots; the rest goes to the next
#: points, every member alike
LOCKSTEP_CHUNK = int(os.environ.get("TRTLLM_ATRIUM_LOCKSTEP_CHUNK", "512"))
#: (the dedupe of a hold's pages shared with older holds runs one Python step per slot: smaller pieces)
LOCKSTEP_DEDUPE_CHUNK = 64


def _mx_path(name: str) -> int:
    return MS.PATHS.index(_MX_PATH.get(name, "nvl_read" if name.startswith("gpu_") else "other"))


@dataclass
class RankConfig:
    role: str  # "ctx" | "gen"
    name: str
    host: str
    device: int
    rank: int = 0
    #: sample 1 FA block in N for checksums (0: off)
    checksum: int = 0
    #: pages the holds let go per pool-thread pass (the release queue: drops, untracked and deduplicated pages)
    release_slice: int = 256
    #: commit slice of a landing (receive publish)
    publish_slice: int = 256
    free_report_s: float = 1.0
    log_s: float = 30.0
    #: a ctx request admitted here that waits unscheduled this long is abandoned by the sweep (TRTLLM_ATRIUM_ABANDON_S)
    abandon_s: float = 600.0
    trace: bool = False  # one line per landing / prefill report
    log: Optional[object] = None
    #: how this rank reads or writes the host memory of a generation node other than its own: "nic" (RDMA over the
    #: NICs; the gen node's GPUs are not crossed) or "fabric" (copy engines over NVLink: crosses the gen node's
    #: GPU NVLink ports; for A/B measurements only)
    gen_host_path: str = "nic"
    #: a member rank of an attention-TP instance (TEP / TP gen): {"name", "member", "members"}; see lockstep.py
    instance: Optional[dict] = None
    #: the deployment token its hello carries (None: none; atrium.service.client.TOKEN_ENV)
    token: Optional[str] = None
    #: this GPU as its node numbers it (connector.physical_gpu); None: ``device`` (a process that sees every GPU of
    #: its node). The service's location, the rails and the metrics follow it; CUDA calls use ``device``
    gpu: Optional[int] = None
    #: what this process may depend on about its server (caps.Capabilities): where behaviour forks by class; its
    #: record goes in the hello. None: not read (a rank built without the engine), every switch as its environment says
    caps: Optional[object] = None
    platform: Optional[dict] = None  # what it read of its node: its hello's "platform" (platform.topology.hello_facts)
    #: its hello reports the atrium settings in effect in this process (``settings``: envreport.py), which the service
    #: compares with its profile; set by the connector. Off: no such field (a rank built without the engine)
    report_settings: bool = False
    _settings: Optional[dict] = field(default=None, repr=False)  # (the snapshot, taken at the first hello)
    _said: bool = field(default=False, repr=False)  # (the first hello's node facts were logged: said_hello)

    @property
    def node_gpu(self) -> int:
        return self.device if self.gpu is None else int(self.gpu)

    def said_hello(self, msg: dict) -> dict:
        """The hello as sent (``msg``, unchanged): the first one is logged with what it says of the node
        (platform.topology.hello_facts_line), once per process; nothing is logged without a logger."""
        if not self._said and self.log is not None:
            from ...platform.topology import hello_facts_line

            self.log.info(f"[atrium] {self.name}: hello: {hello_facts_line(msg)}")
        self._said = True
        return msg

    def hello_settings(self) -> dict:
        """The hello's ``settings`` field, {} when not reported. The snapshot is taken once, at the first hello: the
        environment does not change after, and a re-hello reports what the first did. A snapshot that fails is logged
        and not reported (the service counts the rank as one without settings): a report never keeps a rank out."""
        if not self.report_settings:
            return {}
        if self._settings is None:
            from .envreport import snapshot

            try:
                self._settings = snapshot()
            except Exception as exc:  # noqa: BLE001 - observability only: the hello goes out without it
                self._settings = {}
                if self.log is not None:
                    self.log.warning(f"[atrium] {self.name}: no settings in the hello ({exc!r})")
        return {"settings": self._settings} if self._settings else {}


@dataclass
class CtxReq:
    rid: int
    ref: str
    tokens: np.ndarray
    prompt_len: int
    k: int
    scope: object
    salt: object  # the reuse identity besides the tokens: bytes, None or a protocol.Reuse (reuse.py)
    expect_gen: bool
    t0: float = 0.0
    state: str = "new"  # new | asked | queued | landing | ready | unland
    keys: Optional[bytes] = None
    q: int = 0  # blocks the plan resumes at
    landed: int = 0  # blocks of [0, q) that came from atrium (0 on a miss or failure)
    rs: object = None
    land_ev: object = None
    slots_ev: object = None  # recorded once the fresh receive slots are free of their previous users
    slot_wait_t: float = 0.0
    nic_done_t: float = 0.0  # its NIC reads were in (0: none, or not yet)
    snap_pending: bool = False  # the snapshot set its landing copied into was still waiting for its borrow then
    land_t: float = 0.0
    land_bytes: Dict[str, int] = field(default_factory=dict)
    land_check: Optional[tuple] = None
    land_fa: Optional[tuple] = None  # (first block, FA slots) the landing wrote, to see what the publish rebased
    land_dg: Optional[dict] = None  # checksum mode: the main copy's digests of the landed blocks {position: digest}
    prefill_sent: bool = False
    started: bool = False  # its first context chunk ran (its prompt pages are allocated)
    tracked: Optional[np.ndarray] = None
    snap: Optional[list] = None  # [tags, slots, event, slots in use]: the record its prefill report sent
    snap_ok: Optional[bool] = None
    # window snapshot assembly (executor thread, chunk by chunk, before each commit unlocks stale window pages)
    snap_set: Optional[tuple] = None  # (tags, slots) lent pages, one per snapshot block
    snap_lo: int = 0
    snap_done: Optional[np.ndarray] = None
    snap_failed: bool = False
    forks: Optional[list] = None  # [[q, lo, (tags, slots), done]] fork-point snapshots taken during the prefill
    fork_recs: Optional[list] = None  # [(q, record)] sent with the prefill report, kept if its ACK accepts them
    rs_win: Optional[tuple] = None  # (first block, slots) of the window pages the receive cache holds
    nic: Optional[list] = None  # NIC reads of the landing still in flight
    nic_plan: Optional[dict] = None  # NIC reads of the landing to start once its receive slots are free
    boots: Optional[dict] = None  # its plan's owners' boots, {owner name: boot} (stores.Stores._boot_refused)
    gang: Optional[object] = None  # the landing's head-slice share still to stage and gather (gather.GangLanding)
    land_src: Optional[dict] = None  # path -> source location id (metrics)
    local_blocks: int = 0  # blocks a landing took from this rank's own reuse tree (not from the directory's copy)
    nic_failed: bool = False
    planned: bool = False  # its lookup was answered (no admit timeout from then on: the landing has its own limits)
    queued_t: float = 0.0  # since when its landing waits for the landing budget (state "queued")
    land_need: int = 0  # FA bytes its landing allocates
    pos_done: int = 0  # prompt tokens whose KV pages are allocated (the end of its last context chunk)
    seen_t: float = 0.0  # the engine's scheduler last listed it among its active requests (exec_seen)
    refused_t: float = 0.0  # a scheduler pass last left its first chunk out for want of pages (exec_ctx_pass)
    unfit: bool = False  # a FREE report left its claim out: more than this GPU could free (claim_unfit_heads)
    land_after: float = 0.0  # its landing waits until then (the engine gave a landed prefix of it back: readmit_s)
    ready_t: float = 0.0  # when it became schedulable (landed, or a miss)
    deferred_jobs: Optional[list] = None  # its jobs held behind a prefill report waiting for the forward
    fa: Optional[np.ndarray] = None  # FA slots its prefill report named (what the directory may track here)
    land_bad: Optional[tuple] = None  # checksum mode: (first, last) position whose bytes mismatched
    max_tokens: int = 0  # the request's output limit (metrics: decode-end forecast)
    mx_stamped: int = 0  # metrics stages recorded (bit 0 batched, bit 1 first chunk)
    early_drops: Optional[set] = None
    hold: object = None
    freed: bool = False
    abandoned: bool = False  # its cache was not kept (abandon, failed adopt) before its prefill report's ACK came
    staged: bool = False  # land at enqueue: still queued in the executor (not active), its landing started early
    plan_id: Optional[int] = None  # its plan's id (protocol CAP_PLAN_ID: an attention-TP context member's reports)
    #: (TRTLLM_ATRIUM_EXPORT_EPOCH, exportepoch.py) the export epoch its prefill report carries, read with its pages
    read_epoch: Optional[dict] = None
    #: (TRTLLM_ATRIUM_EXPORT_EPOCH) its plan's granted epochs {owner: (source process, epoch)}, the copy plan's
    #: sources they are read from, and the word reads of its verdict once its data is in
    epochs: Optional[dict] = None
    ep_keys: Optional[list] = None
    ep_check: Optional[list] = None
    #: (prefix streaming, prefixstream.py) [0, ps_staged) held in the generation node's host by its last STAGED (0:
    #: none, or not ok); ps_k: the blocks its engine released at prefill end (the verdict's yes); ps_r: the leading
    #: blocks its cache no longer holds at its take-over (released at prefill end or at receive)
    ps_staged: int = 0
    ps_k: int = 0
    ps_r: int = 0
    #: (prefix streaming) the leading blocks the engine's on_prefix_released reported given back (PREFIX_RELEASED sent)
    ps_rel: int = 0
    #: (TRTLLM_ATRIUM_PREFIX_CTX_PUSH) the slots of its pages of [0, b) its STAGE named (a push reads them), and whether
    #: its engine gave any page of it back since (its release hook, or its cache freed at its end): a push of it in
    #: flight then fails (prefixstream.py)
    ps_slots: Optional[np.ndarray] = None
    ps_spoiled: bool = False
    #: (TRTLLM_ATRIUM_LAND_BACKFILL, landadmit.py) when its prefill ended (0: not measured); as the blocked aged head of
    #: the landing queue: its first forecast shadow time (0: none), the landings backfilled past it, and which of its
    #: one-time counts were made (bit 0 forecast, 1 past the bound, 2 no shadow, 3 window)
    pf_t: float = 0.0
    bf_t: float = 0.0
    bf_n: int = 0
    bf_seen: int = 0


@dataclass
class GenReq:
    rid: int
    ref: str
    k: int
    fa: np.ndarray
    tracked: Optional[np.ndarray] = None
    hold: object = None
    early_drops: Optional[set] = None
    # checksum mode: the prompt's tokens (chain keys pick the sampled blocks, as on the ctx) and the digests of the
    # claimed pages at claim time {position: digest}
    tokens: Optional[np.ndarray] = None
    salt: object = None  # (as CtxReq.salt)
    claim_dg: Optional[dict] = None
    t_end: float = 0.0  # when the engine released its cache (monotonic s; GEN_DONE follows once the hold is made)
    read_epoch: Optional[dict] = None  # (TRTLLM_ATRIUM_EXPORT_EPOCH) the export epoch its claim carries


@dataclass
class Hold:
    hid: int
    ref: str
    handle: object  # backend hold handle
    fa: np.ndarray  # FA slot of each ordinal [0, k)
    kept: np.ndarray  # bool per ordinal


class _NotHeld(ValueError):
    """A move's source block is no longer held by this rank (it dropped it while the order was on its way)."""
