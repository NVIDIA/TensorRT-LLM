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
"""Wire format between atrium ranks and the directory service, and the chain keys.

Standalone (numpy and msgpack only): the service imports it without ``tensorrt_llm``.

Messages are msgpack maps ``{"t": <type>, ...}``. Arrays travel as raw little-endian bytes (``pack``/``unpack``), so a
4,200-block slot list is one 34 KB binary field, not 4,200 msgpack integers. Per request the ctx sends its chain keys
once (``admit``); every later message names the request and block positions only.

Chain keys. A block's key identifies the whole token prefix up to the end of that block (prefix-chained), so the
directory can binary-search a request's keys for the longest resident prefix. The keys here are atrium's own (only
atrium participants compare them; the generation side never computes them): 128 bits, two independent 64-bit lanes,
each a polynomial hash over mixed per-block hashes, computed vectorised in numpy (~0.2 ms for 4,200 blocks; the KVCM's
SHA-256 chain costs a Python object per block). Accidental collision probability ~2^-128 per pair.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import msgpack
import numpy as np

__all__ = [
    "KEY_BYTES",
    "Reuse",
    "SlotList",
    "chain_keys",
    "decode",
    "encode",
    "pack",
    "split_global_slot",
    "global_slot",
    "unpack",
]

KEY_BYTES = 16
#: Host slot ids are global: (arena index << 32) | slot within the arena's layer group.
ARENA_SHIFT = 32
ARENA_MASK = (1 << ARENA_SHIFT) - 1

# message types, ranks -> service
HELLO = "hello"  # register a participant (GPU rank + its host arena; a host daemon: role HOSTD, its arena only);
# "groups": its KV pool's layer groups (window, page bytes, slots, tokens per block); "pool_capacity": the bytes of each
# layer group's GPU pool; "token": its deployment token, when it has one (client.TOKEN_ENV); "capabilities": the facts
# it declares about its engine and its node (the CAP_* names below; any other key is informational: a TensorRT-LLM
# rank sends its capability record, adapters/trtllm/caps.py); "kv_bufs": {buffer key: bytes per page} of an engine
# whose page is one slot in each of several KV buffers, compared by key (REFUSED); "instance": {"name", "member",
# "members"} of a member of a group whose processes each hold a part of every block (attention-TP ranks: head slices;
# the pipeline stages of a ctx server: their layers; atrium.service.instance), with "kv_logical": {layer group: the
# whole block's page bytes} (its "groups" give its part's); "platform": what it read of its node
# (atrium.platform.topology hello_facts): "fabric", the NVLink fabric domain of the node ("<cluster uuid>:<clique id>",
# "node:<host>" without a multi-node fabric), absent when unknown; "host_fabric": False where GPUs of other nodes cannot
# map the node's host memory (its EGM is off: its host location gets a domain of its own, service/domains.py), absent
# where they can or the participant cannot tell; "host_addrs" (prefix streaming, a rank that declares
# CAP_PREFIX_RELEASE or CAP_GEN_PREFIX_LANDING): the node's identities, by which another process may address it, as
# atrium.platform.topology host_addrs reads them (its names and every interface address, in host_key form): an address
# is matched against them, never compared with "host" as a string; "carrying" (a writer that declares
# CAP_MOVES_SURVIVE, saying hello as a new process): [[move id, boot of the process that received it], ...] for the moves
# of an earlier process of its name whose transfers it still runs: their destinations stay kept (its DONE of each,
# with that boot, gives it back); every other destination kept for an earlier process of its name goes back at once.
# Sent on every such hello, [] when it runs none (without the key the hello says nothing of them: they stay kept until
# their DONE or move_stale_s); "settings" (a rank its engine started: adapters/trtllm/envreport.py): {variable:
# [value, source]}, the atrium variables in effect in its process,
# each from the environment or the code's default. No engine fact and not in DECLARED: nothing decides on it; a
# service started with --profile compares it with the profile's rank values and reports each difference
# (service/ranksettings.py)
ADMIT = "admit"  # ctx: lookup + acquire for a request (keys sent once; max_tokens only from a rank recording metrics,
# for the service's metrics recorder alone: never a directory input; "staged": an engine's queued request (land at
# enqueue), no in-flight dedupe source until its ACTIVE). "publish_only": already-computed private heads members
# register a working copy without a lookup, PLAN or read lease; an ACK "publish_only" allows PREFILL and CTX_FREE.
ACTIVE = "active"  # ctx: a request admitted "staged" entered the engine's batch: it computes from now on
LANDED = "landed"  # ctx: loads of a request landed (or failed): release the lease. A group member (HELLO "instance")
# reports its own part, with "members": how many members report this plan's landing (default 1; at most the group's
# size); the lease is released once that many members reported, each counted once by the sender's record (its hello's
# member; a "member" field is not read), failed or not (a member reports once its own reads ended), even when the
# request ended before (its CTX_FREE): the other members still read its sources. "plan_id" (a rank that declares
# CAP_PLAN_ID): the PLAN's it reports on; the report is that plan's only, never another plan's of the request.
# From a gen that declares CAP_GEN_PREFIX_LANDING: the end of its landing of a request's prefix (GEN_PLAN), "rung":
# the rung of the ladder that served the request (1 the staged copy, 2 the main copy, 3 the router's retry through a
# ctx with k = 0; 4 nothing did: an error, counted and reported); without "rung", ok False: the landing failed and the
# request is left to the router's retry. The first report that names a rung, or any report of a request its ctx did
# not release early (nothing more will come), settles the request's gen-landing grant; a failed one of a released
# request keeps it open for the retry (its ctx may read the copies) until the retry's report or the grant's deadline
PREFILL = "prefill"  # ctx: prefill done: FA blocks + window snapshot are resident here
CTX_FREE = "ctx_free"  # ctx: the request's cache was handed to atrium (request ended on the ctx). "held": k, an
# engine whose cache is its own (core ctx_private_copies) keeps the request's first k blocks (a hold) until the service
# lets it go by name (ORDERS drops {"req", "from"}) or it cuts it itself (EVICTED); service/ctxholds.py. "released" (a
# ctx that declares CAP_PREFIX_RELEASE): packed slots of blocks [0, n) its engine released before the request ended
# (prefix streaming: at prefill end, or at receive), -1 where another holder there keeps the page: the directory's
# copies of those blocks at that ctx, at those slots, go (service/prefixstream.py)
#: prefix streaming (a ctx that declares CAP_PREFIX_RELEASE, whose engine tells it): {"req", "released"}: CTX_FREE's
#: "released", sent when its engine gave the pages back (at receive, or at prefill end), before the request ends; the
#: service handles it as that field (service/prefixstream.py), and the CTX_FREE names only what it did not
PREFIX_RELEASED = "prefix_released"
EVICTED = "evicted"  # ctx: {"req", "k"}: it cut the hold of that request to its first k blocks on its own (0: gone)
MARKED = "marked"  # ctx: {"req", "k"}: the mark on that request's hold (ORDERS "marks") is in force for its first k
# blocks (0: it has no such hold): only now may the hold become the pool's only copy of them
REPLANNED = "replanned"  # ctx: the answer to PLAN "replace" {"req", "n", "ok"}: ok, its plan reads the new copy (it had
# not started the read): its lease on the old copy ends; else on the new one
CLAIM = "claim"  # gen: the prompt KV of a request arrived here (FA main copy -> this gen)
GEN_DONE = "gen_done"  # gen: decode ended, the prompt FA is held here; without "req" (local reclaim): offered pages
# it dropped on its own ("lost"; a ctx that declares CAP_SNAP_OFFER: offered snapshots' window slots, "lost_win")
#: prefix streaming (service/prefixstream.py; a ctx that declares CAP_PREFIX_RELEASE): {"req", "gen_node", "a", "b",
#: "gen_server"?, "gen_rank"?}: stage blocks [a, b) of the request's prefix (its plan's landed whole blocks) into the
#: host memory of its bound generation node: the node of the generation rank "gen_server" (its server's id) and
#: "gen_rank" (its attention-DP rank) name, as the gens declare them in their hello's "platform" ("server", "adp_rank";
#: with "host" and "numa"), in the arena of that node's host daemon on the rank's NUMA node; where no gen declares them,
#: the node of the gens that declare "gen_server" where they are on one, else the node "gen_node" names (the host of the
#: server's address, an IP literal or a name, matched against each gen's hello "host" and platform "host_addrs"),
#: NUMA node 0 first; else the arena of a process there. One host -> host move per source location, from the main copies that rest on
#: hosts; blocks there already are not moved. Engaged only when every gen participant on that node declares
#: CAP_GEN_PREFIX_LANDING (and none is an attention-TP member), else answered STAGED ok False at once. "ctx_slots" (a
#: ctx that declares CAP_STAGE_CTX_PUSH): the packed slots of blocks [0, b) of the request's pages on its GPU, its
#: working copy, from which a piece no host main copy can be staged from is pushed (ORDERS move "op" "push")
STAGE = "stage"
#: prefix streaming (a ctx that declares CAP_PREFIX_RELEASE): {"req", "k"}: its engine's verdict at prefill end. k > 0:
#: it released blocks [0, k) of the request (release_verdicts_yes): the request's gen-landing grant opens (its lease over
#: both copies of [0, k), the staged copy and the main copy, until the gen's terminal LANDED or the policy's
#: gen_land_deadline_s), and its working copy of them on the ctx goes without an order (its engine holds those pages no
#: more). k = 0: the verdict was no, the request keeps its prefix (release at receive): counted only (release_verdicts_no)
RELEASE = "release"
#: prefix streaming (a gen that declares CAP_GEN_PREFIX_LANDING): {"req", "k", "retry_of"?, "released"?}: the gen admits
#: the request and lands blocks [0, k) of its prefix itself: answered GEN_PLAN. "released": True when the generation
#: request says its ctx released [0, k) at prefill end; the service takes it as the release (its RELEASE may come
#: later: the ctx's working copy of [0, k) goes now and at the gen's CLAIM, the grant is a released one). "retry_of" (the router's retry of a request whose
#: landing failed, the same request id; it asks k = 0): it attaches to that request's open grant, never opens another,
#: and is not answered (it lands nothing)
GEN_ADMIT = "gen_admit"
DONE = "done"  # a move finished (ok) or was given up; also the answer to ORDERS "unoffer" (its negative id). With
# the policy move_deadline_s (READY "move_deadline_s"): "hung" = given up while its transfers still run (its
# destination stays reserved), then "ended" = they ended (the destination is free). Both only from the process the
# move was ordered to (its name; "boot", when sent: that process's boot), else counted (done_foreign) and ignored
FREE = "free"  # free bytes per lifecycle of a GPU location; a host daemon's heartbeat (its NUMA node's free memory)
PEER = "peer"  # ask for a peer's GPU pool export
BYE = "bye"
CONFIG = "config"  # an operator's runtime switch (any sender): applied by the service, passed on to every rank
CLOCK = "clock"  # rank -> service {c0: rank monotonic s}; service -> rank {c0, s: service monotonic s}: the metrics
# exporter aligns the ranks' clocks to the service's (monotonic clocks differ per node; wall clocks may too). "joined":
# True from a rank that believes the directory knows it: a directory that does not (it restarted, or declared the
# rank lost) answers RESET, so the rank learns it from its ping, not only from its next request. "keep" (a degraded
# writer that declares CAP_MOVES_SURVIVE, from its degrade until its hello, a quarter of READY move_stale_s apart):
# [[move id, boot of the process that received it], ...] for the moves of an earlier process of its name whose
# transfers it still runs: each such destination kept since that process was lost stays kept for move_stale_s from
# this ping (hungmoves.renew), as its hello, which would list them in "carrying", has not come yet

#: the role of a host daemon (atrium.hostd): a generation node's host memory in the pool, registered with the NICs, no
#: GPU; it says hello and then sends FREE heartbeats only
HOSTD = "host"

# ------------------------------------------------------------------------------- engine facts (HELLO "capabilities")
# What a participant declares about its engine or its node. The service decides on these, never on an engine's name or
# on which hello fields are present; a name a hello does not declare takes its default, which is the behaviour of a
# participant that declares none of them (a TensorRT-LLM rank).
#: (bool, default False) its READY names the process it answers: "boot", its hello's. A rank that has become another
#: process since (it lost the service and let go of what it held) does not take a READY sent to the process it was for
#: the answer to its new hello
CAP_READY_BOOT = "ready_boot"
#: (bool, default False; a ctx) its GPU's copies are working copies of its own requests: no other process reads them
#: and it moves no bytes out of its GPU (an engine whose cache is its own). Lookups do not read its location (a request
#: on it uses what its cache still holds), its occupancy is its FREE report (core Location.uncounted), the core's
#: ctx_private_copies is on (its engine's reported copies, CTX_FREE "held", are private to it; no --set names it) and
#: the ctx GPUs have no demotion targets: what rests there is dropped, never moved. Every ctx of a deployment declares
#: it alike: a ctx that differs from the ctx ranks known is refused
CAP_PRIVATE_COPIES = "private_copies"
#: (bool, default False) it writes host memory only into its own host arena and into host daemons' arenas, one arena
#: per move: its GPU and its arena are a node of their own in the directory (its "host_same_node" target is its own
#: arena), and so is each host daemon's arena (a host location is room for one move); a move out of its GPU gets the
#: slots of one such arena, and no host -> host move runs (nobody reads into or writes out of its arena for another)
CAP_OWN_ARENA = "own_arena_only"
#: (bool, default False; a ctx) it handles PLAN {"void": True}: a plan answered earlier whose sources are gone (their
#: rank was lost, or reported those pages lost) is void, and its request computes unless its engine has started the
#: read. Sent only to a rank that declares it (another takes a second PLAN for a request as a stray answer)
CAP_PLAN_VOID = "plan_void"
#: (seconds > 0, default absent; a ctx) its requests may wait in its engine's queue longer than the lease time-out
#: (--lease-timeout-s), at most this long: the lease of every plan the service answered it is renewed on every tick
#: until the request's LANDED, its CTX_FREE, the rank's loss, or that long (then the time-out runs as for any lease).
#: Without it a lease no message ends runs out after the time-out (and its sources may go while a request still waits
#: to read them). Another value is refused
CAP_LONG_QUEUES = "long_queues"
#: (bool, default False; a ctx) every PLAN answered to it carries "plan_id", the service's id of that plan (an integer
#: that grows with every plan the service answers, so a request's later plan has a larger one), and it names that id
#: in every LANDED about the plan (a group member's parts too): the service charges a report to the plan it names, and
#: a report about an earlier plan of a request (its parts still in flight when the request was admitted again) never
#: ends a later plan's lease, nor the reverse. Without it a report names the request alone (a group's member report
#: goes to the oldest plan it has not reported yet). An attention-TP context member declares it
CAP_PLAN_ID = "plan_id"
#: (bool, default False; a ctx) it handles PLAN {"replace"}: blocks of a plan it has not started to read are read from
#: another copy (core move_leased: a gen GPU's copy that only queued plans lease was moved), and it answers REPLANNED.
#: Without it the plan reads the copy it was given, which its lease keeps until the request's LANDED
CAP_PLAN_REPLACE = "plan_replace"
#: (bool, default False; a gen) its engine may free a running request's pages on its own (it retracts a request it
#: decodes): what the core switches gen_reads_rest_only and lost_main_handover are for, which engage only with such a gen
CAP_RETRACTS = "retracts"
#: (bool, default False) it addresses a host arena as one region per KV buffer ("kv_bufs", in that order: a slot of a
#: buffer is at its region's address + slot x that buffer's bytes per page), not as slots per layer group. Its own
#: arena's hello carries its "regions" ({key: [address, bytes per page, slots]}), relayed in READY "arenas"; a host
#: daemon's arena is carved that way, by the buffers of a participant that declares it and holds whole blocks (READY
#: "regions" for the arena's readers, the daemon's own READY "carve" "regions")
CAP_ARENA_REGIONS = "arena_regions"
#: (bool, default False) it honours a host arena's mirror mapping within each KV buffer region, relayed in READY
#: beside regions; host daemon arenas are mirrored only when every engine rank declares this capability
CAP_HOST_MIRROR = "host_mirror"
#: (bool, default False; a host daemon) no GPU of its node serves the deployment: its node has no role in the directory,
#: which makes its host memory a "host_nogpu" demotion target (PolicyConfig.gen_demote_targets, the operator's). Without
#: it the node counts as a generation node whose GPUs run without atrium (its host is read over the NICs)
CAP_NO_GPUS = "no_gpus"
#: (str; a member of a ctx group: hello "instance" with role ctx) how the group's members split every block: "layers"
#: (pipeline stages, each holding its stage's layers: SLICES_LAYERS). Every member of a ctx group declares it, and the
#: same value; a member that does not is refused at its hello. A split this directory does not serve is refused too.
#: "heads" (SLICES_HEADS): the members of an attention-TP context server, each holding head slices of every block:
#: member m of another such group reads member m's slices, so lookups read the group's location; its
#: members' host arenas are its host domain (a gang: slot s on every member's arena), which takes its demotions; it does
#: not rejoin (its members' collectives tie them); a pool with one holds that head partition only. Gen instances
#: (attention-TP generation, head slices) keep their own handling and do not declare it
CAP_SLICES = "slices"
SLICES_LAYERS = "layers"
SLICES_HEADS = "heads"
#: (bool, default False) it reports the moves it runs across its own restart: a move in flight when its process lets go
#: of the service (it degrades and says hello as another process, another "boot") is answered, once its transfers
#: ended, by DONE {"id", "ended": True, "boot": the boot of the process that received the move}, after its new READY.
#: When such a process is lost, the destination of each move it ran stays reserved (its source is released at once)
#: until that "ended" (any DONE of it, with that boot), or, if no process of its name says hello again, for
#: move_stale_s; its next hello's "carrying" lists the moves it still runs (HELLO): the others' destinations go back
#: then; until that hello its pings' "keep" lists them (CLOCK), each restarting their move_stale_s. Without it the
#: destination is given back at the loss, as nobody will report the move
CAP_MOVES_SURVIVE = "moves_survive_degrade"
#: it exports with an export epoch word and checks every read granted under one before first use;
#: value: the protocol version (1). Its hello carries "read_epoch" (source_process,
#: epoch_address, epoch_registration, export_epoch: what a reader needs to read the word), and its FREE, PREFILL, CLAIM
#: and the DONE of a pull {"source_process", "export_epoch"}: an advance, or the value under which it reports bytes.
#: Served with the service's --validate-export-epoch; without it the service reads none of it
CAP_EXPORT_EPOCH = "export_epoch"
#: (bool, default False) it reads another process's memory only under the boot of that process (service/ownerboots.py):
#: READY names the owner's "boot" on each location, arena and readable instance member, PEER_EXPORT the exporter's
#: ("export_boot"), and every read granted to it (PLAN loads and replace parts, the moves it reads: pull, host read)
#: carries "boots", {owner name: boot} of every process whose bytes it reads. It refuses a read whose owner the grant
#: does not name, or that it would make through a handle (an import, a connection) of another boot than the grant's
CAP_OWNER_BOOT = "owner_boot"
#: (bool, default False; a ctx) prefix streaming: it stages a request's prefix into its bound generation node's host
#: (STAGE), answers its engine's release verdict at prefill end from the last STAGED, and reports the verdict (RELEASE);
#: its CTX_FREE names the blocks its engine released before the request ended ("released"). The service engages the
#: flow for a request only when its ctx declares this and the generation side declares CAP_GEN_PREFIX_LANDING; without
#: both nothing changes. A TensorRT-LLM context rank declares it with TRTLLM_ATRIUM_PREFIX_RELEASE where its engine
#: streams prefixes
CAP_PREFIX_RELEASE = "prefix_release"
#: (bool, default False; a gen) prefix streaming: it lands a request's prefix itself at admission (GEN_ADMIT, GEN_PLAN,
#: LANDED with its rung). A gen that does not declare it takes every request's whole prompt in the hand-off. A
#: TensorRT-LLM generation rank declares it with TRTLLM_ATRIUM_GEN_LANDING=1 where its engine waits for a lander
CAP_GEN_PREFIX_LANDING = "gen_prefix_landing"
#: (bool, default False; a ctx that declares CAP_PREFIX_RELEASE) prefix streaming, ctx push: its STAGE carries the
#: slots of the request's pages of [0, b) ("ctx_slots"), and a piece whose main copy no host -> host move can stage (on
#: a GPU, or on a passive host when the target is passive too) is staged from that working copy: an ORDERS move
#: {"op": "push", "req", "reason": "stage", "src_slots", "dst_slots"} its rank writes from its GPU into the target
#: arena (DONE as any move; not ok when its engine gave those pages back before the write ended). A TensorRT-LLM context
#: rank declares it with TRTLLM_ATRIUM_PREFIX_CTX_PUSH=1 where its engine tells it each release (on_prefix_released)
CAP_STAGE_CTX_PUSH = "stage_ctx_push"
#: (bool, default False; a ctx) its landing admission's reclaimable room (core/snapoffer.py): it takes the offer of its
#: superseded window snapshots nothing reads (ORDERS "snap_offer", sent when it changed, at its FREE reports), drops one
#: on its own when a landing it admits needs its pages and reports the drop (GEN_DONE without "req", "lost_win"); a read
#: of an offered snapshot asks it first (ORDERS "unoffer" "win"). A TensorRT-LLM context rank declares it with
#: TRTLLM_ATRIUM_LAND_RECLAIMABLE=1
CAP_SNAP_OFFER = "snap_offer"
#: (str; a host daemon) its arena is a memfd mapped shared (atrium.hostd --shared, TRTLLM_ATRIUM_HOSTD_SHARED=1), whose
#: read-only descriptor it hands out on the Unix socket named here ("@name": an abstract-namespace address; else a
#: path; atrium.platform.sharedmem): READY gives it, with the daemon's boot, to the GPU ranks of its node that declare
#: CAP_MAPS_HOSTD_SHARED (the arena's entry "shared": {"socket", "boot"}), and the core prices their reads of a node's
#: host location whose every arena is so served as C2C (core Location.shared). Writes into it stay NIC writes
CAP_HOSTD_SHARED = "hostd_shared"
#: (bool, default False; a GPU rank) it maps the arenas its node's host daemons declare CAP_HOSTD_SHARED for (read-only,
#: registered with CUDA) and reads them over C2C; an arena it could not map it reads over the NIC, as without it. A
#: TensorRT-LLM rank declares it with TRTLLM_ATRIUM_HOSTD_SHARED=1 where its pages hold whole KV heads
CAP_MAPS_HOSTD_SHARED = "maps_hostd_shared"
#: the splits of a ctx group the service serves
CTX_GROUP_SLICES = (SLICES_LAYERS, SLICES_HEADS)
#: everything a participant may declare or send that changes what the service does and that no TensorRT-LLM rank sends
#: (but owner_boot, which a TensorRT-LLM rank declares with TRTLLM_ATRIUM_OWNER_BOOT=1; export_epoch and read_epoch,
#: TRTLLM_ATRIUM_EXPORT_EPOCH=1; an attention-TP context member's CAP_SLICES "heads" and CAP_PLAN_ID,
#: TRTLLM_ATRIUM_TP_CTX=1; prefix_release, TRTLLM_ATRIUM_PREFIX_RELEASE; stage_ctx_push,
#: TRTLLM_ATRIUM_PREFIX_CTX_PUSH=1; gen_prefix_landing with the platform's server and adp_rank,
#: TRTLLM_ATRIUM_GEN_LANDING=1; either of the two with the platform's host_addrs; snap_offer,
#: TRTLLM_ATRIUM_LAND_RECLAIMABLE=1; maps_hostd_shared, TRTLLM_ATRIUM_HOSTD_SHARED=1), with where it comes: the hello's
#: facts above, and CLOCK "joined". Each has a NOT_REPLAYED reason and a
#: manifest entry, and no adapter's capability record uses its name
DECLARED = {CAP_READY_BOOT: "HELLO", CAP_PRIVATE_COPIES: "HELLO", CAP_OWN_ARENA: "HELLO", CAP_PLAN_VOID: "HELLO",
            CAP_LONG_QUEUES: "HELLO", CAP_PLAN_REPLACE: "HELLO", CAP_RETRACTS: "HELLO", CAP_ARENA_REGIONS: "HELLO",
            CAP_NO_GPUS: "HELLO", CAP_SLICES: "HELLO", CAP_HOST_MIRROR: "HELLO", CAP_MOVES_SURVIVE: "HELLO", "carrying": "HELLO",
            CAP_EXPORT_EPOCH: "HELLO", "read_epoch": "HELLO", CAP_OWNER_BOOT: "HELLO", CAP_PLAN_ID: "HELLO",
            CAP_PREFIX_RELEASE: "HELLO", CAP_GEN_PREFIX_LANDING: "HELLO", "server": "HELLO", "adp_rank": "HELLO",
            CAP_SNAP_OFFER: "HELLO", "host_addrs": "HELLO", CAP_HOSTD_SHARED: "HELLO", CAP_MAPS_HOSTD_SHARED: "HELLO",
            CAP_STAGE_CTX_PUSH: "HELLO", "joined": "CLOCK", "keep": "CLOCK"}

# service -> ranks
WELCOME = "welcome"
#: the answer to a HELLO the directory refuses ("why"): its deployment token is not the directory's, its KV layout
#: does not fit the deployment's (its fingerprint differs from a whole-head worker's; a buffer of "kv_bufs" has other
#: bytes per page than the same key elsewhere; a ctx's buffer is missing on a gen), or its declared facts do not
#: (service/facts.py _refuse_facts, and a ctx's private_copies against the ctx ranks known). The worker does not join
#: (and says no hello again): a worker of another deployment must not join this pool, and one whose pages are laid out
#: otherwise cannot read or be read. Facts that do not fit together, which no single hello shows, make the build refuse
#: the deployment: every participant is told REFUSED, and every later hello
REFUSED = "refused"
READY = "ready"  # the directory is built: locations, arenas (a host daemon's: its arena's carving); each location and
# arena with its NVLink fabric domain ("fabric") when every hello declared one (else no key: one domain); an arena
# addressed by KV buffer with its "regions" (CAP_ARENA_REGIONS); "boot": the hello's, for a participant that declares
# CAP_READY_BOOT; "move_stale_s": the policy's, for a participant that declares CAP_MOVES_SURVIVE (its "keep" pings
# come often enough to renew what the service keeps for it); for a participant that declares CAP_OWNER_BOOT, each
# location, arena and readable instance member with its owner's "boot"; for a ctx that declares CAP_PREFIX_RELEASE,
# each location of a gen that declares CAP_GEN_PREFIX_LANDING with "lands_prefix": True, its "host", its "host_addrs"
# and its "server" (its hello's platform "host_addrs" and "server", when it declared them; the ctx sets a request's k
# only toward such a server: adapters/trtllm/prefixstream.py); for a rank that declares CAP_MAPS_HOSTD_SHARED, each
# arena of its node whose host daemon declares CAP_HOSTD_SHARED with "shared": {"socket", "boot"} (where to ask for
# its descriptor, and the boot of the daemon a mapping of it is labelled with)
PLAN = "plan"  # answer to ADMIT. "local": its first "local" blocks are in the ctx's own cache (a hold, or its
# resident session's): no load names them. "replace" (only to a rank that declares CAP_PLAN_REPLACE): {"n", "parts": [{"src",
# "a", "b", "slots"}]}, blocks [a, b) of the plan answered earlier are read from location src at those slots instead;
# answered REPLANNED with its "n". "void": True (only to a rank that declares CAP_PLAN_VOID): the plan answered for
# this request earlier is void, its sources are gone. A load or replace part another process's bytes are read for
# carries "boots" ({owner name: boot}) to a rank that declares CAP_OWNER_BOOT, as the moves it reads do (ORDERS).
# "plan_id" (only to a rank that declares CAP_PLAN_ID): the plan's id, which its LANDED reports name
#: prefix streaming: the answer to STAGE, {"req", "ok", "k"}, once every staging move of the request ended and its
#: copies are recorded at their target with their slots, or at once when the flow does not engage. k: blocks [a, k)
#: are held in the bound generation node's host (staged, or there already) under the request's grant; ok: no staging
#: move failed and k > a. The ctx's engine answers its release verdict at prefill end from the last one (no RPC)
STAGED = "staged"
#: prefix streaming: the answer to GEN_ADMIT (but a retry's), {"req", "k", "sources"}: k, the blocks [0, k) the gen lands (0: none,
#: the whole prompt comes in the hand-off); "sources" in rung order, each {"rung", "loads"} covering [0, k): rung 1 the
#: copy in the host of the node the request was staged into (only to a gen on that node), rung 2 the main copies (left
#: out when they are rung 1's). Each load as a PLAN's ({"src", "kind", "a", "b", "slots"}), with "epochs" and "boots"
#: where those grants are on (a source whose read is not granted leaves its rung out). The reads stay leased under the
#: request's gen-landing grant until the gen's terminal LANDED or the grant's deadline
GEN_PLAN = "gen_plan"
ACK = "ack"  # answer to PREFILL and to CLAIM ("claim": True): which reported pages the directory recorded
ORDERS = "orders"  # moves to execute, drops to apply, release_req; offer / unoffer (local reclaim; snap_offer and an
# unoffer's "win": offered snapshots, CAP_SNAP_OFFER). A drop that names a
# request ({"req", "from"}) lets go of its hold from block "from" on (0: all of it); "marks": [{"req", "sole": 1 | 0}]
# asks the ctx to keep that hold as the pool's only copy (resident: let go for room only when no other hold is left;
# answered MARKED), or takes the mark back; a mark with "k" (after MARKED, not answered) says only the hold's first k
# blocks are the only copy: short of room the ctx lets the blocks past them go before any only copy
PEER_EXPORT = "peer_export"  # answer to PEER: a GPU location's export, NIC registration and owner's name; to a rank
# that declares CAP_OWNER_BOOT, with "export_boot": the boot of the process whose memory they map
#: the directory does not know this process (the service restarted, or it declared the rank lost): the rank lets go of
#: everything it holds for the pool and says hello again
RESET = "reset"


def encode(msg: dict) -> bytes:
    return msgpack.packb(msg, use_bin_type=True)


def decode(raw: bytes) -> dict:
    return msgpack.unpackb(raw, raw=False, strict_map_key=False)


def pack(arr, dtype=np.int64) -> bytes:
    """Little-endian raw bytes of an integer array."""
    return np.ascontiguousarray(np.asarray(arr, dtype=dtype)).astype(np.dtype(dtype).newbyteorder("<"),
                                                                       copy=False).tobytes()


def unpack(raw: Optional[bytes], dtype=np.int64) -> np.ndarray:
    if raw is None:
        return np.empty(0, dtype)
    return np.frombuffer(raw, dtype=np.dtype(dtype).newbyteorder("<")).astype(dtype, copy=False)


def global_slot(arena: int, slot) -> np.ndarray:
    return (np.int64(arena) << ARENA_SHIFT) | np.asarray(slot, np.int64)


def split_global_slot(g) -> tuple:
    g = np.asarray(g, np.int64)
    return g >> ARENA_SHIFT, g & ARENA_MASK


# --------------------------------------------------------------------------------------------- chain keys
_M64 = (1 << 64) - 1


def _inv64(a: int) -> int:
    """Inverse of an odd number modulo 2^64 (Newton)."""
    x = a
    for _ in range(6):
        x = (x * (2 - a * x)) & _M64
    assert (a * x) & _M64 == 1
    return x


def _mix(x: np.ndarray) -> np.ndarray:
    """splitmix64 finaliser: a bijection on uint64 with full avalanche."""
    x = x.copy()
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(31)
    return x


class _Lane:
    def __init__(self, seed: int, tpb: int):
        rng = np.random.Generator(np.random.PCG64(seed))
        self.m = (rng.integers(0, 2**63, size=tpb, dtype=np.uint64) << np.uint64(1)) | np.uint64(1)
        r = int(rng.integers(0, 2**62)) * 2 + 1
        self.r = np.uint64(r)
        self.rinv = np.uint64(_inv64(r))
        self.c = np.uint64(int(rng.integers(0, 2**63)) | 1)
        self._pow = np.empty(0, np.uint64)
        self._ipow = np.empty(0, np.uint64)

    def powers(self, n: int):
        if self._pow.size < n:
            m = max(n, 2 * self._pow.size, 1024)
            with np.errstate(over="ignore"):
                self._pow = np.cumprod(np.full(m, self.r, np.uint64)) * self.rinv  # r^0 .. r^(m-1)
                self._ipow = np.cumprod(np.full(m, self.rinv, np.uint64)) * self.r
        return self._pow[:n], self._ipow[:n]


_LANES: Dict[int, tuple] = {}


def _lanes(tpb: int):
    lanes = _LANES.get(tpb)
    if lanes is None:
        lanes = (_Lane(0xA7121A0 + tpb, tpb), _Lane(0x5EED0F1 + 7 * tpb, tpb))
        _LANES[tpb] = lanes
    return lanes


def _salt64(salt: Optional[bytes], lane: int) -> np.uint64:
    if not salt:
        return np.uint64(0x9E3779B97F4A7C15 + lane)
    import hashlib

    return np.uint64(int.from_bytes(hashlib.blake2b(salt, digest_size=8, person=b"atrium%d" % lane).digest(), "little"))


@dataclass(frozen=True)
class Reuse:
    """A request's reuse identity besides its token ids, where it has more than a salt: what an adapter passes as
    ``chain_keys``'s ``salt`` then. ``salt``: the reuse scope (LoRA id, cache salt), as a plain salt. ``extra``: the
    engine's extra keys, the prompt's spans whose token ids do not say what they hold (multimodal placeholders), each
    ``(start, length, digest, offset)``: prompt tokens [start, start + length) stand for tokens [offset, offset +
    length) of the item whose content hash is ``digest`` (bytes). An item split by text is several spans."""
    salt: Optional[bytes] = None
    extra: tuple = ()


_EXTRA_TAG = np.uint64(1 << 63)  # (set on every extra-key token: a token id never has it)


def _with_extra(flat: np.ndarray, extra) -> None:
    """Each token of ``flat`` (uint64 token ids) inside a span of ``extra`` becomes an identity of (the item's digest,
    its position in the item), tagged so that it equals no token id."""
    import hashlib

    with np.errstate(over="ignore"):
        for start, length, digest, offset in extra:
            a, b = max(0, int(start)), min(flat.size, int(start) + int(length))
            if a >= b:
                continue
            d = int.from_bytes(hashlib.blake2b(bytes(digest), digest_size=8, person=b"atrium-xk").digest(), "little")
            pos = np.arange(int(offset) + a - int(start), int(offset) + b - int(start), dtype=np.uint64)
            flat[a:b] = _mix(pos * np.uint64(0x9E3779B97F4A7C15) ^ np.uint64(d)) | _EXTRA_TAG


def chain_keys(tokens: Sequence[int], tokens_per_block: int, num_blocks: int, salt=None) -> bytes:
    """Keys of blocks [0, num_blocks) of ``tokens`` as one bytes blob of ``num_blocks * KEY_BYTES``.

    Key i depends on exactly tokens [0, (i + 1) * tokens_per_block) and ``salt`` (reuse scope: LoRA id, cache salt).
    ``salt`` may be a ``Reuse``: its extra keys replace the identity of the tokens their spans cover, so two prompts
    whose token ids are equal but whose items differ part at the first block an item touches (the blocks before it
    stay shared). Without extra keys the keys are those of the token ids alone.
    """
    extra = ()
    if isinstance(salt, Reuse):
        salt, extra = salt.salt, salt.extra
    tpb = int(tokens_per_block)
    n = int(num_blocks)
    if n <= 0:
        return b""
    t = np.asarray(tokens[: n * tpb], dtype=np.int64)
    if t.size < n * tpb:
        raise ValueError(f"{t.size} tokens cannot make {n} blocks of {tpb}")
    blocks = t.reshape(n, tpb).astype(np.uint64)
    if extra:
        _with_extra(blocks.reshape(-1), extra)
    out = np.empty((n, 2), np.uint64)
    pos = np.arange(n, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for li, lane in enumerate(_lanes(tpb)):
            g = _mix((blocks * lane.m[None, :]).sum(axis=1, dtype=np.uint64) ^ (lane.c * np.uint64(li + 1)))
            pw, ipw = lane.powers(n)
            # P_i = salt * r^(i+1) + sum_{j<=i} g_j r^(i-j)  (mod 2^64), as r^i * cumsum(g_j r^-j)
            acc = np.cumsum(g * ipw, dtype=np.uint64) * pw + _salt64(salt, li) * pw * lane.r
            out[:, li] = _mix(acc ^ (pos * lane.c))
    return out.astype("<u8", copy=False).tobytes()


def key_list(blob: bytes) -> list:
    """The keys of a blob as a list of bytes objects (the directory's dict keys). numpy's fixed-width bytes drop
    trailing NUL bytes, which keeps distinct keys distinct (all keys have the same width); every key of the
    deployment goes through this function, so the form is the same everywhere."""
    return np.frombuffer(blob, dtype=f"S{KEY_BYTES}").tolist()


class SlotList:
    """A per-block slot list backed by an int64 array: what the directory keeps on a copy. The core only slices and
    concatenates slot lists (``slots[i:j]``, ``x + y``), so an array-backed list keeps every call O(1) in Python
    operations instead of O(blocks); -1 marks a block whose page is not known yet.

    ``e``: per block, the service's label of the export epoch its bytes were reported under (``service.epochs``; -1:
    none), or None (no block has one: validated reads off, or an owner that does not export with an epoch). It
    follows the slots through every slice and concatenation; equality compares the slots only."""

    __slots__ = ("a", "e")

    def __init__(self, a, e=None):
        self.a = np.asarray(a, np.int64)
        self.e = None if e is None else np.asarray(e, np.int64)

    def __getitem__(self, k):
        r = self.a[k]
        if isinstance(k, slice):
            return SlotList(r, None if self.e is None else self.e[k])
        return int(r)

    def __add__(self, other):
        o = other.a if isinstance(other, SlotList) else np.asarray(other, np.int64)
        oe = other.e if isinstance(other, SlotList) else None
        if self.e is None and oe is None:
            return SlotList(np.concatenate([self.a, o]))
        return SlotList(np.concatenate([self.a, o]),
                        np.concatenate([self.e if self.e is not None else np.full(self.a.size, -1, np.int64),
                                        oe if oe is not None else np.full(o.size, -1, np.int64)]))

    def __len__(self):
        return int(self.a.size)

    def __iter__(self):
        return iter(self.a.tolist())

    def __array__(self, dtype=None, copy=None):
        return self.a if dtype is None else self.a.astype(dtype)

    def __eq__(self, other):
        return np.array_equal(self.a, np.asarray(other, np.int64))

    def __hash__(self):
        return id(self)

    def __repr__(self):
        return f"SlotList({self.a.tolist()[:8]}{'...' if self.a.size > 8 else ''})"


def trace_pick(keys: bytes, every: int) -> bool:
    """Key tracing (TRTLLM_ATRIUM_TRACE_KEYS on the ranks, ATRIUM_TRACE_KEYS on the service): one conversation in
    ``every``, picked by the key of block min(n - 1, 64) (past a shared system prompt, stable across the conversation's
    turns), the same choice in every process."""
    n = len(keys) // KEY_BYTES
    if not every or n <= 0:
        return False
    j = min(n - 1, 64)
    return keys[j * KEY_BYTES] % int(every) == 0


def trace_keys(keys: bytes) -> str:
    """First 4 block keys and the pick key, short hex (key tracing)."""
    n = len(keys) // KEY_BYTES
    head = " ".join(keys[i * KEY_BYTES:(i * KEY_BYTES) + 4].hex() for i in range(min(4, n)))
    j = min(n - 1, 64)
    return f"k {n} [{head}] k{j} {keys[j * KEY_BYTES:j * KEY_BYTES + 4].hex() if n else '-'}"
