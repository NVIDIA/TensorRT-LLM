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
"""What the service keeps per participant (``Participant``: a GPU worker process or a host daemon) and per request
(``SReq``), and the marker of a slot in a lost process's arena (``LOST_SLOT``)."""

from . import protocol as P


#: a destination slot of a move into the arena of a lost process: never freed (``_disown``)
LOST_SLOT = -2


def _core():
    from ..core import config as cc
    from ..core import directory as cd

    return cc, cd



def hostd_arena(arena: dict) -> tuple:
    """A host daemon's hello arena -> (arena, NIC description). One NIC agent per rail: readers are given one of them
    (Membership._arena_nic); the registration pieces of the arena are the same on every rail. A daemon that had no room
    for an arena (``atrium.hostd --allow-empty``) says hello with 0 bytes: (None, None), a member without capacity."""
    if int((arena or {}).get("size", 0)) <= 0:
        return None, None
    rails = arena["nic"]
    return arena, {"meta": rails[0]["meta"], "rails": rails, "dram_bounds": arena.get("dram_bounds") or []}


class Participant:
    __slots__ = ("name", "role", "host", "node", "device", "groups", "pool_capacity", "export", "arena", "loc", "loc_id",
                 "fingerprint", "nic", "lost", "boot", "reclaim", "instance", "kv_logical", "layout", "numa", "health",
                 "platform", "capabilities", "kv_bufs", "read_epoch", "epoch")

    def __init__(self, msg: dict):
        self.name = msg["name"]
        self.role = msg["role"]
        self.host = msg["host"]
        hostd = self.role == P.HOSTD  # (no GPU: its arena and its NIC agents only)
        self.device = -1 if hostd else int(msg["device"])
        self.groups = [] if hostd else msg["groups"]  # [{lg, window, page_bytes, num_slots, tpb, pools: [slot_bytes]}]
        #: lg -> bytes of the GPU pool
        self.pool_capacity = {} if hostd else {int(k): int(v) for k, v in msg["pool_capacity"].items()}
        self.export = msg.get("export")
        self.arena = msg.get("arena")
        self.nic = msg.get("nic")  # {"meta": NIXL metadata, ...} or None
        self.numa, self.platform = msg.get("numa"), msg.get("platform") or {}  # (platform: hello "platform")
        #: what it declares about its engine and its node (protocol CAP_*: ``declares``); other keys are informational
        self.capabilities = dict(msg.get("capabilities") or {})
        #: {buffer key: bytes per page}, in its order (an engine whose page is one slot in each of several buffers)
        self.kv_bufs = {str(k): int(v) for k, v in (msg.get("kv_bufs") or {}).items()}
        #: a host daemon's last heartbeat: its NUMA node's free bytes, its own resident bytes
        self.health = None
        if hostd:  # its NIC agents; an empty daemon (--allow-empty): no arena, no NIC
            self.arena, self.nic = hostd_arena(self.arena)
        self.fingerprint = None if hostd else msg["fingerprint"]
        self.node = -1
        self.loc = None
        self.loc_id = -1
        self.lost = False  # its process is gone (bye, silence, or a new process under its name): see _lose
        self.boot = msg.get("boot")  # its process (a repeated hello of the same one is not a restart)
        # a ctx whose engine asks for pages before it lacks them: the units offered there may be dropped then (core
        # ctx_hold)
        self.reclaim = bool(msg.get("reclaim"))
        #: a member of a group that holds each block in parts: {"name", "member", "members"} (atrium.service.instance:
        #: an attention-TP instance's rank, a pipeline stage of a ctx server); its `groups` page bytes are its part's,
        #: `kv_logical` the whole block's ({layer group: bytes})
        self.instance = msg.get("instance")
        self.kv_logical = {int(k): int(v) for k, v in (msg.get("kv_logical") or {}).items()}
        #: a member's physical layout of the instance's blocks ({layer group: atrium.blocks doc}): whole-head readers
        #: gather the members' slices with it; without it the instance's host domain is not read
        self.layout = msg.get("layout")
        #: its export epoch: the hello's "read_epoch" (relayed to its readers) and (source_process,
        #: export_epoch) as it last reported them; None for a participant that does not export with one
        self.read_epoch = msg.get("read_epoch") if self.declares(P.CAP_EXPORT_EPOCH) else None
        self.epoch = ((bytes(self.read_epoch["source_process"]), int(self.read_epoch["export_epoch"]))
                      if self.read_epoch else None)

    def declares(self, cap: str):
        """The value it declares for the engine fact ``cap`` (protocol CAP_*), None when its hello does not."""
        return self.capabilities.get(cap)


class SReq:
    """A request as the service tracks it."""

    __slots__ = ("ref", "keys", "ctx", "lease", "prefilled", "k", "claimed", "pending_claim", "ctx_freed",
                 "expect_gen", "finished", "claim_deadline", "deferred", "core_ref",
                 "digests_pending", "prefill_dg", "claim_dg", "q", "gen_done_pending", "securing", "secure_failed",
                 "landed_by", "landed_ok", "landed_why", "back_s", "res", "renew_until", "plan_id")

    def __init__(self, ref, keys, ctx):
        self.ref, self.keys, self.ctx = ref, keys, ctx
        self.core_ref = ref  # the request's id in the core (an orphan's differs)
        self.digests_pending = None  # checksum mode: digests of blocks it recomputed, applied once its copy is the main
        self.prefill_dg = None  # checksum mode: {position: digest} of the ctx's pages it reported (computed blocks)
        self.claim_dg = None  # checksum mode: ({position: digest} of the gen's claimed pages at claim, gen rank)
        self.q = 0  # blocks its plan resumed at
        self.gen_done_pending = None  # when (service s) the gen's GEN_DONE came while its claim waited for the prefill
        # report
        self.lease = None
        self.prefilled = False
        self.k = 0
        self.claimed = None
        self.pending_claim = None
        self.ctx_freed = False
        self.expect_gen = False
        self.finished = False
        self.claim_deadline = None
        self.deferred = None
        self.securing = set()  # local reclaim: ids of the questions to gen ranks its plan waits for
        self.secure_failed = False  # a gen rank had dropped offered pages its plan reads
        self.landed_by, self.landed_ok = None, True  # a group's landings: the members that reported, all landed
        self.landed_why = None  # (a member's failed check of an owner's export epoch: the group's landing counts it)
        self.back_s = None  # resident sessions: how long its conversation was away from its ctx when admitted
        self.res = None  # resident sessions: the resident hold its conversation counts on (in use while it runs)
        self.renew_until = None  # long queues: its lease is renewed until then (service s; 0: no more)
        self.plan_id = None  # CAP_PLAN_ID: the id of the plan answered to it, which its ctx's LANDED name
