# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fast path ``shared_ep`` (default off): the decode MoE of ``d`` TEP attention groups on one expert-parallel group.

Knob: ``MUSESPARK_OPEN_TEP8_SHARED_EP_GROUPS=d`` (2, 4 or 8; unset, 0 or 1: off, and nothing here is imported). Each
of the ``d`` groups is its own TEP``G`` server (one MPI world of ``G`` ranks, ``G`` = its tensor-parallel size: 4, 8
or 16; ``G * d`` = 16 or 32); ``MUSESPARK_OPEN_TEP8_SHARED_EP_GROUP`` is this
server's index and ``MUSESPARK_OPEN_TEP8_SHARED_EP_DIR`` a directory every rank of every group sees, fresh per
deployment (``ops/comm/shared_ep_domain``'s rendezvous). ``MUSESPARK_OPEN_TEP8_SHARED_EP_GROUP_ROWS`` is the most rows
a decode step of one group carries (the requests of its largest CUDA graph times the verify width; default 128).
``MUSESPARK_OPEN_TEP8_SHARED_EP_DOMAINS=D`` (default 1) runs ``D`` independent domains of ``d`` servers in one
deployment, each with its own rendezvous ``<DIR>/d<domain>`` (see ``_group_index``).
``MUSESPARK_OPEN_TEP8_SHARED_EP_DROP_OWNER=1`` (default off; generation servers only): after warmup, the first shared
decode call outside a CUDA graph capture frees the layer's EP``G`` NVFP4 expert tensors (the stack holds what decode
needs: ~109 GB per rank at TEP4); any later call that does not take the shared path then raises.

Installed after the expert paths (``install_loaded_features``), collective over the domain:

* **Experts.** Domain rank ``R = G g + r`` runs the experts of block ``R`` and of its ring predecessor's block
  (``BLOCK = 256 / (G d)`` each): a ``[2 * BLOCK]`` stack per NVFP4 layer, gathered from the EP``G`` owners in its
  own group (every group holds every expert), bitwise their processed tensors. The EP``G`` parameters stay for the
  calls that do not take this path (context steps, the two BF16 layers).
* **MoE.** Every NVFP4 MoE layer is re-classed with ``SharedEpMoE`` in front: a decode step (no context rows) runs
  the router push and routing of every group's rows (``shared_ep_router``), the pool slice into the domain's pool
  transport (``shared_ep_pool``) and its NVFP4 quantization of every group's rows, the placement
  (``shared_ep_assign``), the prerouted NVFP4 expert call over the stack, and the sparse-source finalize
  (``shared_ep_finalize``), which returns the group's own rows; the unpool and everything after are the layer's own.
  Every other call is the class behind it.

Every group must run the same sequence of decode steps' MoE calls (lockstep): a step of one group waits in each layer
for every other group's step. The executors therefore step together (an idle group runs a dummy decode step).
"""

from __future__ import annotations

import os
from typing import Dict, Optional

import torch

from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger

GROUPS_ENV = "MUSESPARK_OPEN_TEP8_SHARED_EP_GROUPS"
GROUP_ENV = "MUSESPARK_OPEN_TEP8_SHARED_EP_GROUP"
DIR_ENV = "MUSESPARK_OPEN_TEP8_SHARED_EP_DIR"
ROWS_ENV = "MUSESPARK_OPEN_TEP8_SHARED_EP_GROUP_ROWS"
DROP_ENV = "MUSESPARK_OPEN_TEP8_SHARED_EP_DROP_OWNER"
DOMAINS_ENV = "MUSESPARK_OPEN_TEP8_SHARED_EP_DOMAINS"
NODE0_ENV = "MUSESPARK_OPEN_TEP8_SHARED_EP_NODE0"
NODES_PER_GROUP_ENV = "MUSESPARK_OPEN_TEP8_SHARED_EP_NODES_PER_GROUP"
#: Attention group sizes (the group's tensor-parallel size) and domain sizes this path serves.
GROUP_SIZES = (4, 8, 16)
DOMAIN_SIZES = (16, 32)
EXPERTS = 256
TOP_K = 8
HIDDEN = 4096
_GATHER_CHUNK = 4
#: ``MUSESPARK_OPEN_TEP8_SHARED_EP_POOL_PUBLISH=1`` (default off): the pool slice of a 33..group_rows-row step
#: publishes from TEP8's certified split-K producer straight into the shared pool transport (no cuBLAS split-K +
#: reduce + copy; the producer's bits, which are TEP8's projection_publish bits for the same rows), launched as a
#: programmatic dependent of the post-attention hop when capturing (TEP8's MUSESPARK_OPEN_TEP8_POOL_PROGRAMMATIC_FORK
#: edge: the GEMM stages its weight before its dependency wait); the padded rows' zeros from a side launch beside it.
POOL_PUBLISH_ENV = "MUSESPARK_OPEN_TEP8_SHARED_EP_POOL_PUBLISH"
#: ``MUSESPARK_OPEN_TEP8_SHARED_EP_FINALIZE=oneshot`` (default ``twoshot``): ``shared_ep_finalize``'s sparse one-shot
#: over group-bound multicast objects (bitwise the two-shot's result).
FINALIZE_ENV = "MUSESPARK_OPEN_TEP8_SHARED_EP_FINALIZE"
FINALIZE_PDL_ENV = "MUSESPARK_OPEN_TEP8_SHARED_EP_FINALIZE_PDL"
#: ``MUSESPARK_OPEN_TEP8_SHARED_EP_VALID_ROWS=1`` (default off): before each forward the executor's pre-forward hook
#: (``pyexecutor/pre_forward_hooks``) writes this step's real rows (non-dummy generation requests x tokens per request)
#: into a device scalar the router push reads after its dependency wait; the rest of the step's rows (CUDA graph
#: padding, an idle group's always-step dummy) are routed as padding (-1) on every rank, so no expert runs them and
#: no rank waits on them. Real rows: the same routing, placement inputs and arithmetic as a call with that row count.
VALID_ROWS_ENV = "MUSESPARK_OPEN_TEP8_SHARED_EP_VALID_ROWS"
#: ``=2``: as ``1``, but the count reaches the device as a fill kernel's argument (stream-ordered by value) instead of
#: an asynchronous copy from a 4-slot pinned host ring (whose slot the host may rewrite before a lagging GPU copies it).
#: While the file ``MUSESPARK_OPEN_TEP8_SHARED_EP_VALID_ROWS_OFF_FILE`` names exists (checked every 256 steps), the
#: hook writes the group's full row count (every row real: the knob-off routing), so one deployment can run both.
VALID_ROWS_OFF_FILE_ENV = "MUSESPARK_OPEN_TEP8_SHARED_EP_VALID_ROWS_OFF_FILE"
#: ``MUSESPARK_OPEN_TEP8_SHARED_EP_POOL_PUBLISH_SMALL=1`` (default off): steps below the split-K producer's 33 rows
#: publish the pool slice from the pool site's dense-GEMM kernel straight into the slot rows (its publish slot, as
#: TEP8's 8-row routed pool), as a programmatic dependent of the hop with the padding beside it: no copy kernel
#: (payload bitwise).
POOL_SMALL_ENV = "MUSESPARK_OPEN_TEP8_SHARED_EP_POOL_PUBLISH_SMALL"
#: ``MUSESPARK_OPEN_TEP8_SHARED_EP_POOL_CONSUMER_PDL=1`` (default off): the pool consumer launches as its producer's
#: programmatic dependent (resident from the producer's trigger, waiting on it before any read), not behind the
#: routing's CTAs for SMs (shared_ep_route_rows runs beside the pool GEMM). Launch only: bitwise.
POOL_CONSUMER_PDL = (
    os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_POOL_CONSUMER_PDL", "").strip() == "1"
)
#: ``MUSESPARK_OPEN_TEP8_SHARED_EP_POOL_AFTER_PUSH=1`` (default off): the pool consumer waits (an event) for this
#: layer's router push and routing before it launches, so no pool-stream spinner is resident while a rank's push still
#: needs SMs (cross-stream spinners can otherwise hold each other's SMs during a capture pass). Bitwise.
#: ``=2`` (default off): the pool consumer waits only for this layer's router push (an event recorded between the push
#: and the routing grid, which stays the push's programmatic dependent), not for the routing. Progress argument: the
#: push waits on nothing but the attention hop, so it can only be held back by SMs that this rank's spinners occupy;
#: the routing grid becomes resident only after every push CTA has started (it is the push's programmatic dependent),
#: and with ``=2`` the consumer only after the push has finished. So every rank's push completes, every rank's routing
#: then completes (it waits only on pushes), and the pool producers, which wait on nothing remote, get the SMs the
#: routing releases. ``=1`` also orders the consumer after the routing, which removes the pool/routing overlap.
#: Scheduling only: bitwise.
_POOL_AFTER_PUSH_RAW = os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_POOL_AFTER_PUSH", "").strip()
POOL_AFTER_PUSH = _POOL_AFTER_PUSH_RAW == "1"
POOL_AFTER_PUSH_ONLY = _POOL_AFTER_PUSH_RAW == "2"
#: ``MUSESPARK_OPEN_TEP8_SHARED_EP_POOL_PRIORITY=1`` (default off): the pool stream (pool GEMM, consumer) at the highest
#: stream priority, so its CTAs are dispatched before the routing's when both wait for SMs (otherwise the pool GEMM can
#: start behind the push's CTAs). Scheduling only: bitwise.
POOL_PRIORITY = os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_POOL_PRIORITY", "").strip() == "1"
#: ``MUSESPARK_OPEN_TEP8_SHARED_EP_POOL_PRIORITY_MIN_ROWS=<rows per group>`` (default 0 = every step, POOL_PRIORITY's
#: behaviour): with POOL_PRIORITY=1, only steps of at least that many rows per group take the high-priority pool stream
#: (a second stream); smaller steps keep the default-priority pool stream exactly as with POOL_PRIORITY off (the
#: priority helps the larger steps and costs the smaller ones). Each captured graph keeps its step's stream priority.
#: Scheduling only: bitwise.
_PP_MIN_RAW = os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_POOL_PRIORITY_MIN_ROWS", "").strip()
POOL_PRIORITY_MIN_ROWS = int(_PP_MIN_RAW) if _PP_MIN_RAW else 0
if POOL_PRIORITY_MIN_ROWS < 0:
    raise ValueError(
        f"MUSESPARK_OPEN_TEP8_SHARED_EP_POOL_PRIORITY_MIN_ROWS must be >= 0, got {_PP_MIN_RAW!r}"
    )
#: ``MUSESPARK_OPEN_TEP8_SHARED_EP_FC1_PDL=1`` (default off; with the CuteDSL expert call): the placement triggers its
#: programmatic dependent (the expert call's FC1) right after its own dependency wait, and a pool consumer launched
#: without PDL triggers at entry, so FC1 is resident before the placement ends; FC1 still waits
#: (griddepcontrol.wait) for its producers' completion. Launch only: bitwise.
_FC1_PDL_RAW = os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_FC1_PDL", "").strip()
if _FC1_PDL_RAW not in ("", "0", "1"):
    raise ValueError(f"MUSESPARK_OPEN_TEP8_SHARED_EP_FC1_PDL must be 0 or 1, got {_FC1_PDL_RAW!r}")
FC1_PDL = _FC1_PDL_RAW == "1"
#: The expert call's config where the build lists it for the tile: among the fastest of the first 12 valid configs of
#: tiles 8 / 16 / 32 for 48..256 call rows on 16 ranks (placement + call, max over ranks), ahead of the stock default
#: config there.
PREFERRED_CONFIG = 4
#: ``MUSESPARK_OPEN_TEP8_SHARED_EP_EXPERT_CONFIG=<tile>:<config>[,<tile>:<config>...]`` (default off): the expert call's
#: config for that tile instead of ``PREFERRED_CONFIG``, where the build lists it as valid for the call (else the
#: default rule). The config only reschedules the same tiles (routed output rows bitwise equal to config 4's on served
#: routing, 16 ranks emulated, 256 and 512 call rows).
EXPERT_CONFIG_ENV = "MUSESPARK_OPEN_TEP8_SHARED_EP_EXPERT_CONFIG"
#: ``MUSESPARK_OPEN_TEP8_SHARED_EP_PREFERRED_CONFIG`` (default unset = ``PREFERRED_CONFIG``): the expert call's config
#: for the tiles ``EXPERT_CONFIG`` does not name. ``default``: the op's default config at the call's tile
#: (``fp4_block_scale_moe_default_config``);
#: ``<int>``: that config where the build lists it for the tile, else the op default. The config only
#: reschedules the same tiles (bitwise).
PREFERRED_CONFIG_ENV = "MUSESPARK_OPEN_TEP8_SHARED_EP_PREFERRED_CONFIG"


def preferred_config() -> Optional[int]:
    """``PREFERRED_CONFIG`` (knob unset), None (``default``: the op default) or the knob's config index."""
    raw = os.environ.get(PREFERRED_CONFIG_ENV, "").strip().lower()
    if not raw:
        return PREFERRED_CONFIG
    if raw == "default":
        return None
    try:
        value = int(raw)
    except ValueError:
        value = -1
    if value < 0:
        raise ValueError(
            f"{PREFERRED_CONFIG_ENV} must be 'default' or a config index >= 0, got {raw!r}"
        )
    return value


def _expert_configs() -> dict:
    raw = os.environ.get(EXPERT_CONFIG_ENV, "").strip()
    out = {}
    for item in filter(None, (v.strip() for v in raw.split(","))):
        tile, config = (int(v) for v in item.split(":"))
        out[tile] = config
    return out


EXPERT_CONFIGS = _expert_configs()
#: The sm103 target's multi-request QKV prefetch after the expert launch (MUSESPARK_OPEN_TEP8_MK_QKV_PREFETCH_ROWS)
#: has no sm107 counterpart: the hook is never called here.
_MK_QKV_ROWS = frozenset()


def groups() -> int:
    """``d`` from the knob; 0 when off."""
    raw = os.environ.get(GROUPS_ENV, "").strip()
    d = int(raw) if raw else 0
    return d if d >= 2 else 0


#: ``MUSESPARK_OPEN_TEP8_SHARED_EP_TILE32_ROWS=<n>`` (default 256): the call rows from which the expert call takes
#: 32-token tiles. Under real routing the domain's hot experts carry many tokens (on 32 ranks up to about half of the
#: call's rows), so the slowest rank's tile count, not its expert count, sets the call: 128 suits 32 domain ranks, 256
#: suits 16.
TILE32_ROWS_ENV = "MUSESPARK_OPEN_TEP8_SHARED_EP_TILE32_ROWS"
TILE32_ROWS = int(os.environ.get(TILE32_ROWS_ENV, "").strip() or 256)
#: ``MUSESPARK_OPEN_TEP8_SHARED_EP_TILE_MIN=<8|16|32>`` (default 8): the smallest tile. The call runs at the cap layout
#: (d x group rows), whose static grid grows as the tile shrinks: 32 suits 32 domain ranks (4 groups), 16 suits 16
#: (2 groups).
TILE_MIN_ENV = "MUSESPARK_OPEN_TEP8_SHARED_EP_TILE_MIN"
TILE_MIN = int(os.environ.get(TILE_MIN_ENV, "").strip() or 8)


def call_tile(rows: int) -> int:
    """The prerouted expert call's token tile for ``rows`` call rows (about the busiest expert's tokens; chosen for
    16 and 32 ranks): 8 below 64 rows, 16 below ``TILE32_ROWS`` (256), 32 above; at least ``TILE_MIN``."""
    return max(TILE_MIN, 8 if rows < 64 else 16 if rows < TILE32_ROWS else 32)


class SharedEpState:
    """The domain and the transports every shared layer uses (one per rank)."""

    def __init__(
        self,
        domain,
        group_comm,
        group_rows: int,
        act_type: int,
        intermediate: int,
        group_size: int = 8,
    ):
        from ...ops.comm.shared_ep_pool import SharedEpPoolTransport
        from ...ops.moe.shared_ep_finalize import SharedEpFinalizeWorkspace
        from ...ops.moe.shared_ep_router import SharedEpRouterPush

        self.domain = domain
        self.n = domain.Get_size()
        self.rank = domain.Get_rank()
        self.group_size = int(group_size)
        assert self.group_size in GROUP_SIZES and self.n % self.group_size == 0
        self.d = self.n // self.group_size
        self.gr = self.rank % self.group_size
        self.block = EXPERTS // self.n
        from . import eplb as _eplb

        # EPLB: as many spare stack rows as held ones (any table change fits one flip); one warp scans the window
        # (two passes of it with EPLB_WIN64=1: windows up to 64 rows, i.e. EPLB on 16 domain ranks; ASSIGN=cuda only)
        self.window = 2 * self.block * (2 if _eplb.enabled() else 1)
        win_max = 64 if _eplb.WIN64 else 32
        if self.window > win_max:
            raise ValueError(
                f"[musespark_open] shared_ep: {_eplb.EPLB_ENV}=1 needs 32 domain ranks (window "
                f"{self.window} > {win_max}; {_eplb.EPLB_ENV}_WIN64=1 allows 16)"
            )
        if self.window > 32:
            from ...ops.moe import shared_ep_assign as _assign_w

            if os.environ.get(_assign_w.ASSIGN_ENV, "triton").strip().lower() != "cuda":
                raise ValueError(
                    f"[musespark_open] shared_ep: window {self.window} > 32 needs the CUDA placement "
                    f"({_assign_w.ASSIGN_ENV}=cuda)"
                )
            logger.info(
                f"[musespark_open] shared_ep eplb: WIN64 window {self.window} rows on {self.n} ranks "
                f"(two-pass tile scan)"
            )
        self.eplb = None
        self.group_rows = int(group_rows)
        self.call_rows = self.d * self.group_rows
        from ...ops.moe import shared_ep_router_wide as _mk_wide

        if _mk_wide.MK_PUSH_WIDE:
            self.router = _mk_wide.SharedEpRouterPushWide(
                domain, self.group_rows, group_size=self.group_size
            )
            logger.info(
                f"[musespark_open] MK push_wide: clusters of {_mk_wide.WIDE_CLUSTER} from "
                f"{self.router.wide_min_rows} rows per group"
                f"{f' to {_mk_wide.WIDE_MAX_ROWS}' if _mk_wide.WIDE_MAX_ROWS else ''} (clusters of 8: at most "
                f"{self.router.max_clusters} at once)"
            )
        else:
            self.router = SharedEpRouterPush(domain, self.group_rows, group_size=self.group_size)
        self.pool = SharedEpPoolTransport(domain, self.group_rows, group_size=self.group_size)
        self.finalize_mode = os.environ.get(FINALIZE_ENV, "twoshot").strip().lower() or "twoshot"
        if self.finalize_mode not in ("twoshot", "oneshot"):
            raise ValueError(
                f"{FINALIZE_ENV} must be twoshot or oneshot, got {self.finalize_mode!r}"
            )
        if self.finalize_mode == "oneshot":
            from ...ops.moe.shared_ep_finalize import SharedEpFinalizeOneShot

            # PDL entry trigger: opt-in (MUSESPARK_OPEN_TEP8_SHARED_EP_FINALIZE_PDL=1); its 512-thread CTAs, resident
            # early, can take SMs from the expert call's FC2 (128 registers x 512 threads per CTA)
            pdl = os.environ.get(FINALIZE_PDL_ENV, "0").strip() == "1"
            self.finalize = SharedEpFinalizeOneShot(
                domain, group_comm, max_tokens=self.group_rows, pdl=pdl
            )
        else:
            self.finalize = SharedEpFinalizeWorkspace(
                domain, group_comm, max_tokens=self.group_rows
            )
        self.pool_publish = os.environ.get(POOL_PUBLISH_ENV, "").strip() == "1"
        self.pool_small = os.environ.get(POOL_SMALL_ENV, "").strip() == "1"
        from ...ops.moe import shared_ep_assign as _assign

        mode = os.environ.get(_assign.ASSIGN_ENV, "triton").strip().lower() or "triton"
        if mode not in ("triton", "cuda"):
            raise ValueError(f"{_assign.ASSIGN_ENV} must be triton or cuda, got {mode!r}")
        self.assign = _assign.shared_ep_assign_cuda if mode == "cuda" else _assign.shared_ep_assign
        dev = torch.device("cuda", torch.cuda.current_device())
        self.logits = torch.empty((self.call_rows, EXPERTS), dtype=torch.float32, device=dev)
        self.selected = torch.empty((self.call_rows, TOP_K), dtype=torch.int32, device=dev)
        self.weights = torch.empty((self.call_rows, TOP_K), dtype=torch.float32, device=dev)
        self.expert_indexes = torch.zeros(self.call_rows * TOP_K, dtype=torch.int32, device=dev)
        # the pool branch (slice GEMM, publication, NVFP4 quantization of every group's rows) runs beside the
        # routing branch (push, routing, placement), as the built-in MoE overlaps its pool with its router
        gated = POOL_PRIORITY and POOL_PRIORITY_MIN_ROWS > 0
        self.pool_stream = torch.cuda.Stream(
            device=dev, priority=-1 if (POOL_PRIORITY and not gated) else 0
        )
        # POOL_PRIORITY_MIN_ROWS: the high-priority pool stream for steps of >= POOL_PRIORITY_MIN_ROWS rows per group
        self.pool_stream_hi = torch.cuda.Stream(device=dev, priority=-1) if gated else None
        if gated and self.rank == 0:
            logger.info(
                f"[musespark_open] shared_ep POOL_PRIORITY gate on: steps of >= {POOL_PRIORITY_MIN_ROWS} rows per "
                f"group on the priority {self.pool_stream_hi.priority} pool stream, smaller steps on priority "
                f"{self.pool_stream.priority}"
            )
        self.pad_stream = torch.cuda.Stream(device=dev)
        self.act_type = int(act_type)
        self.intermediate = int(intermediate)
        # MUSESPARK_OPEN_TEP8_SHARED_EP_EXPERT_READONCE=<rows>: steps of >= rows rows run the CuteDSL expert call
        from ...ops.moe import shared_ep_cute_experts as _cute_experts

        self.cute_rows = _cute_experts.min_rows()
        self.cute = None
        self.cute_tile = _cute_experts.TILE
        if self.cute_rows:
            if self.assign is not _assign.shared_ep_assign_cuda:
                raise ValueError(
                    f"{_cute_experts.READONCE_ENV} needs {_assign.ASSIGN_ENV}=cuda (the split's cost tile)"
                )
            self.cute = _cute_experts.make(self.window, self.intermediate, self.call_rows, dev)
        self._configs = {}
        # the expert call's config for tiles EXPERT_CONFIG does not name (PREFERRED_CONFIG_ENV; unset: config 4)
        self._preferred = preferred_config()
        self.stats = bool(os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_STATS", "").strip())
        self.valid_rows = None
        self.valid_rows_mode = os.environ.get(VALID_ROWS_ENV, "").strip()
        if self.valid_rows_mode in ("1", "2"):
            # device scalar read by every layer's router push; until the first hook call: every row is real
            self.valid_rows = torch.full((1,), self.group_rows, dtype=torch.int32, device=dev)
            self._valid_rows_host = torch.empty((4,), dtype=torch.int32, pin_memory=prefer_pinned())
            self._valid_rows_slot = 0
            self._valid_rows_off_file = os.environ.get(VALID_ROWS_OFF_FILE_ENV, "").strip() or None
            self._valid_rows_off = False
            self._valid_rows_calls = 0
        self.replay = None
        if os.environ.get("MUSESPARK_OPEN_ROUTE_REPLAY", "").strip():
            from .replay import ReplaySite

            self.replay = ReplaySite(dev)
        for rows in range(1, self.group_rows + 1):
            self.tile_config(rows)

    def set_valid_rows(self, scheduled_requests, tokens_per_request: int) -> None:
        """Pre-forward hook: this step's real rows into ``valid_rows`` (stream-ordered before the forward; a 4-slot
        pinned ring, so a slot is not rewritten before its copy ran)."""
        reqs = getattr(scheduled_requests, "generation_requests", None) or ()
        # a request's rows: the step's tokens per generation request, or more if its draft tokens say so (an
        # overcount only routes some padding; an undercount would drop real rows)
        tok = max(int(tokens_per_request), 1)
        n = sum(max(tok, 1 + len(r.py_draft_tokens or ())) for r in reqs if not r.is_dummy)
        if self._valid_rows_off_file is not None:
            if self._valid_rows_calls % 256 == 0:
                self._valid_rows_off = os.path.exists(self._valid_rows_off_file)
            self._valid_rows_calls += 1
            if self._valid_rows_off:
                n = self.group_rows
        self.valid_rows_last = min(n, self.group_rows)
        if self.valid_rows_mode == "2":
            self.valid_rows.fill_(self.valid_rows_last)
            return
        slot = self._valid_rows_slot
        self._valid_rows_host[slot] = min(n, self.group_rows)
        self.valid_rows.copy_(self._valid_rows_host[slot : slot + 1], non_blocking=True)
        self._valid_rows_slot = (slot + 1) % self._valid_rows_host.numel()

    def tile_config(self, rows: int):
        """The expert call's (tile, config) for a step of ``rows`` rows in this group: the tile for ``d`` groups of
        that many rows (the call's slots; a rank-local choice, each group's graph may take another), the stock
        config of that tile at the call's row count."""
        tile = call_tile(self.d * rows)
        if tile not in self._configs:
            valid = [
                int(c)
                for c in torch.ops.trtllm.fp4_block_scale_moe_valid_configs_for_tile(
                    tile,
                    TOP_K,
                    HIDDEN,
                    self.intermediate,
                    self.window,
                    self.call_rows,
                    self.act_type,
                )
            ]
            config = EXPERT_CONFIGS.get(tile, self._preferred)
            if config is not None and config not in valid and config != self._preferred:
                logger.warning(
                    f"[musespark_open] shared_ep: {EXPERT_CONFIG_ENV} config {config} is not valid for tile "
                    f"{tile} at {self.call_rows} call rows; using "
                    f"{'the op default' if self._preferred is None else f'config {self._preferred}'}"
                )
                config = self._preferred
            if config is None or config not in valid:
                config = int(
                    torch.ops.trtllm.fp4_block_scale_moe_default_config(
                        tile,
                        TOP_K,
                        HIDDEN,
                        self.intermediate,
                        self.window,
                        self.call_rows,
                        self.act_type,
                    )
                )
            self._configs[tile] = config
            if tile in EXPERT_CONFIGS or self._preferred != PREFERRED_CONFIG:
                logger.info(
                    f"[musespark_open] shared_ep: expert call tile {tile} config {config} ({EXPERT_CONFIG_ENV}, "
                    f"{PREFERRED_CONFIG_ENV})"
                )
        return tile, self._configs[tile]

    def experts_of_rank(self):
        """Global expert ids of this rank's stack: its block, then its ring predecessor's."""
        b = self.block
        own = [b * self.rank + i for i in range(b)]
        pred = [(b * (self.rank - 1) + i) % EXPERTS for i in range(b)]
        return own + pred


class SharedEpMoE:
    """Mixin re-classed in front of an NVFP4 MoE layer's class: decode steps on the shared expert-parallel group."""

    _shared_ep: Optional[SharedEpState] = None
    _shared_ep_stack: Optional[Dict[str, torch.Tensor]] = None
    _shared_ep_buffer: int = 0
    _shared_ep_gain: Optional[torch.Tensor] = None
    _shared_ep_next_qkv = None
    _shared_ep_scale: Optional[torch.Tensor] = None
    #: DROP_ENV: 1 = drop pending (first eligible shared call), 2 = dropped
    _shared_ep_drop: int = 0
    #: EXPERT_LOADS / EPLB: this layer's row of the expert-load accumulator, and whether it is the last NVFP4 layer
    _shared_ep_loads: Optional[torch.Tensor] = None
    _shared_ep_loads_last: bool = False
    #: EPLB: this layer's index in the online placement's tables
    _shared_ep_eplb_layer: int = 0

    def _shared_ep_serves(self, hidden_states: torch.Tensor, attn_metadata) -> bool:
        st = self._shared_ep
        if (
            st is None
            or torch.compiler.is_compiling()
            or attn_metadata is None
            or getattr(attn_metadata, "num_contexts", 1) != 0
            or hidden_states.dim() != 2
            or hidden_states.dtype != torch.bfloat16
        ):
            return False
        rows = hidden_states.shape[0]
        if not 0 < rows <= st.group_rows:
            # Every group must take this path on every decode step: refuse loudly rather than step alone.
            raise RuntimeError(
                f"[musespark_open] shared_ep: a decode step of {rows} rows exceeds {ROWS_ENV}={st.group_rows}"
            )
        return True

    def forward(self, hidden_states, attn_metadata, *, sp_num_tokens=None, **kwargs):
        if sp_num_tokens is not None or not self._shared_ep_serves(hidden_states, attn_metadata):
            if self._shared_ep_drop == 2:
                raise RuntimeError(
                    f"[musespark_open] shared_ep: {DROP_ENV}=1 freed the EP experts; this call "
                    "(a context step or a step outside the shared path) needs them"
                )
            return super().forward(
                hidden_states, attn_metadata, sp_num_tokens=sp_num_tokens, **kwargs
            )
        if self._shared_ep_drop == 1 and not torch.cuda.is_current_stream_capturing():
            self._shared_ep_free_owner()
        if self._shared_ep_eplb_layer == 0:
            logger.info_once(
                f"[musespark_open] shared_ep: decode steps served on the shared domain "
                f"(first at {hidden_states.shape[0]} rows)",
                key="musespark_open_shared_ep_served",
            )
        # (a router input handed in FP32 is the BF16 input's exact widening: the push reads the BF16 rows)
        return self._shared_ep_forward(hidden_states.contiguous())

    def _shared_ep_free_owner(self) -> None:
        """Free this layer's EP``G`` NVFP4 expert tensors (``DROP_ENV``)."""
        from ..replicated_experts.ring_buddy import STACKED, _backend

        backend = _backend(self)
        torch.cuda.synchronize()
        for name in STACKED["nvfp4"]:
            t = getattr(backend, name)
            t.data = torch.empty((0,), dtype=t.dtype, device=t.device)
        self._shared_ep_drop = 2

    def _shared_ep_forward(self, x: torch.Tensor) -> torch.Tensor:
        from tensorrt_llm._torch.modules.low_m_gemm import apply_low_m_gemm

        from ...ops.comm.pool_publish_fp4quant import pool_publish_rmsnorm_fp4quant

        st = self._shared_ep
        rows = x.shape[0]
        gr = st.gr
        main = torch.cuda.current_stream()
        side = st.pool_stream
        if st.pool_stream_hi is not None and rows >= POOL_PRIORITY_MIN_ROWS:
            side = st.pool_stream_hi
        side.wait_stream(main)
        cute = st.cute is not None and rows >= st.cute_rows
        if cute and st.cute.early_alphas:
            # the call's per-expert scales for this layer, gathered on the expert call's own stream forked here
            # (after the step's EPLB row copies), beside the push and the routing; the call joins it before FC1
            st.cute.alphas(self._shared_ep_stack)
        with torch.cuda.stream(side):
            # The pool projection's column slice of this rank into its slot of the domain's pool transport, then the
            # pre-expert norm and NVFP4 quantization of every group's rows.
            cols = self.pooler.weight.shape[0] // st.group_size
            weight = self.pooler.weight[gr * cols : (gr + 1) * cols]
            buf = self._shared_ep_buffer
            projected = None
            small = self.pooler if st.pool_small else None
            if not (
                (st.pool_publish or st.pool_small)
                and _publish_pool(st, x, weight, buf, rows, small)
            ):
                projected = apply_low_m_gemm(self.pooler, x, weight, None, force_active=True)
                if projected is None:
                    projected = torch.nn.functional.linear(x, weight)
                st.pool.publish(projected, buf, rows)
            if not (POOL_AFTER_PUSH or POOL_AFTER_PUSH_ONLY):
                fp4, scale = pool_publish_rmsnorm_fp4quant(
                    st.pool,
                    buf,
                    st.call_rows,
                    self._shared_ep_gain,
                    self._shared_ep_scale,
                    self.pre_expert_norm.variance_epsilon,
                    enable_pdl=POOL_CONSUMER_PDL,
                    entry_trigger=FC1_PDL,
                )
        # Router logits and routing of every group's rows; the placement waits for them (PDL).
        routing = self.experts.routing_method
        after_push = None
        pushed = {}
        if POOL_AFTER_PUSH_ONLY:
            # POOL_AFTER_PUSH=2: the consumer behind this layer's push only (event between push and routing)
            logger.info_once(
                "[musespark_open] shared_ep: POOL_AFTER_PUSH=2 engaged (pool consumer after the push)",
                key="musespark_open_shared_ep_pool_after_push_only",
            )
            ev_push = getattr(self, "_shared_ep_push_only_done", None)
            if ev_push is None:
                ev_push = self._shared_ep_push_only_done = torch.cuda.Event()

            def after_push():
                ev_push.record(main)
                side.wait_event(ev_push)
                with torch.cuda.stream(side):
                    pushed["fp4_scale"] = pool_publish_rmsnorm_fp4quant(
                        st.pool,
                        buf,
                        st.call_rows,
                        self._shared_ep_gain,
                        self._shared_ep_scale,
                        self.pre_expert_norm.variance_epsilon,
                        enable_pdl=False,
                        entry_trigger=FC1_PDL,
                    )

        st.router(
            x,
            self.router.weight,
            self.metap_multiplier,
            routing.e_score_correction_bias,
            float(routing.renorm_eps),
            rows,
            out=st.logits,
            sel=st.selected,
            wts=st.weights,
            rows_dev=st.valid_rows,
            after_push=after_push,
        )
        if POOL_AFTER_PUSH_ONLY:
            fp4, scale = pushed["fp4_scale"]
        if POOL_AFTER_PUSH:
            # POOL_AFTER_PUSH: the consumer behind this layer's push + routing (main-stream event)
            ev = getattr(self, "_shared_ep_push_done", None)
            if ev is None:
                ev = self._shared_ep_push_done = torch.cuda.Event()
            ev.record(main)
            side.wait_event(ev)
            with torch.cuda.stream(side):
                fp4, scale = pool_publish_rmsnorm_fp4quant(
                    st.pool,
                    buf,
                    st.call_rows,
                    self._shared_ep_gain,
                    self._shared_ep_scale,
                    self.pre_expert_norm.variance_epsilon,
                    enable_pdl=False,
                    entry_trigger=FC1_PDL,
                )
        if st.replay is not None:
            st.replay(st.selected, st.group_rows, inplace=True)
        tile, config = st.tile_config(rows)
        kw = {} if st.eplb is None else {"eplb": st.eplb.args(self._shared_ep_eplb_layer)}
        if cute:
            kw["cost_tile"] = tile
            if FC1_PDL:
                kw["trigger"] = True
                logger.info_once(
                    f"[musespark_open] shared_ep FC1_PDL on: the placement triggers the expert call's FC1 after "
                    f"its wait (first at {rows} rows)",
                    key="musespark_open_shared_ep_fc1_pdl",
                )
        local_ids, weights_bf16, placed, meta = st.assign(
            st.selected,
            st.weights,
            st.rank,
            st.n,
            meta_tile=st.cute_tile if cute else tile,
            pdl=True,
            loads=self._shared_ep_loads,
            **kw,
        )
        if cute and not st.cute.early_alphas:
            st.cute.alphas(self._shared_ep_stack)
        if self._shared_ep_loads_last:
            from . import stats as _stats

            _stats.loads_copy()
        if st.stats:
            from . import stats as _stats

            _stats.record(placed, st.rank, st.n, rows)
        main.wait_stream(side)
        if not torch.cuda.is_current_stream_capturing():
            x.record_stream(side)
            for t in (projected, fp4, scale):
                if t is not None:
                    t.record_stream(main)
        s = self._shared_ep_stack
        if cute:
            out = (st.cute(fp4, scale, s, meta, step_rows=rows),)
        else:
            out = torch.ops.trtllm.fp4_block_scale_moe_prerouted(
                fp4,
                scale.reshape(-1).view(torch.float8_e4m3fn),
                s["w3_w1_weight"],
                s["w3_w1_weight_scale"].view(torch.float8_e4m3fn),
                s["w2_weight"],
                s["w2_weight_scale"].view(torch.float8_e4m3fn),
                s["fc31_scale_c"],
                s["fc31_alpha"],
                s["fc2_alpha"],
                local_ids,
                weights_bf16,
                meta["e2p"],
                meta["p2t"],
                meta["c2b"],
                meta["c2m"],
                meta["nnc"],
                meta["tnp"],
                st.expert_indexes,
                EXPERTS,
                TOP_K,
                st.intermediate,
                0,
                st.window,
                tile,
                config,
                st.act_type,
            )
        # MUSESPARK_OPEN_TEP8_MK_QKV_PREFETCH_ROWS: next_qkv_prefetch's hook, as TEP8's ExpertsForward calls it: the
        # next layer's QKV weight asked of the L2 after the expert launch, beside the finalize. Off: nothing called.
        after = getattr(self, "_qkv_prefetch_after_experts", None) if _MK_QKV_ROWS else None
        if after is not None:
            after(rows)
        # FINALIZE_PREFETCH_ROWS: the next layer's QKV weight asked of the L2 by the one-shot finalize during its peer
        # poll; off unless the env lists this row count
        kw = {}
        if self._shared_ep_next_qkv is not None and rows in getattr(
            st.finalize, "prefetch_rows", ()
        ):
            kw["prefetch"] = self._shared_ep_next_qkv()
        combined = st.finalize.finalize(
            out[0],
            meta["e2p"],
            st.weights,
            self.post_expert_norm_weight,
            self.post_expert_norm_eps,
            meta["srcmask"],
            **kw,
        )[:rows]
        return self._replicated_projection(self.unpooler, combined, self._unpool_gather_workspace)


def _publish_pool(
    st: SharedEpState, x: torch.Tensor, weight: torch.Tensor, buf: int, rows: int, pooler=None
) -> bool:
    """``POOL_PUBLISH``: on the pool stream (current), the split-K producer's publication of this rank's slice rows
    (a programmatic dependent of the stream fork's source kernel while capturing, as TEP8's pool GEMM), the padded rows'
    zeros on ``st.pad_stream`` beside it, joined before the consumer. False (nothing launched) when the producer does
    not take the call. ``pooler`` (``POOL_PUBLISH_SMALL``, rows below the producer's): the pool site's dense-GEMM
    dispatcher with the slot rows as its publish slot instead, where its kernel for the rows stores into a slot itself
    (the copy path's kernel and bits, no copy kernel), same edge and padding."""
    from ...ops.comm import projection_publish as _pp

    if st.pool.slice_columns != st.pool.columns:  # (a TEP8 group's slice: one slot)
        return False
    side = torch.cuda.current_stream()
    slot = st.pool.slot_rows(buf, rows)
    dispatcher = None
    if rows < _pp.SPLITK_MIN_ROWS:
        dispatcher = getattr(pooler, "_low_m_gemm_dispatcher", None) if pooler is not None else None
        if not _stores_into_slot(dispatcher, x, weight, rows):
            return False
    elif not st.pool_publish:
        return False
    elif rows <= _pp.SPLITK_MAX_ROWS and _pp._splitk_tactic(x, weight, slot) is None:
        return False
    elif (
        rows > _pp.SPLITK_MAX_ROWS
        and _pp._splitk_tactic(x[: _pp.SPLITK_MAX_ROWS], weight, slot[: _pp.SPLITK_MAX_ROWS])
        is None
    ):
        return False
    sources = None
    # Above the split-K rows TEP8's one-launch wide producer serves the slice: one launch that waits on its
    # prerequisite grid before reading, as at <= 64 rows.
    if torch.cuda.is_current_stream_capturing():
        deps = _pp.capture_dependencies(side)
        if deps is not None and _pp.single_kernel_node(deps[0]):
            sources = deps[0]
    pad = st.pad_stream
    if rows < st.group_rows:
        pad.wait_stream(side)
        with torch.cuda.stream(pad):
            st.pool.publish_padding(buf, rows)
    if sources is not None:
        try:
            _pp.programmatic_from(side, sources)
        except RuntimeError as error:
            logger.warning_once(
                f"{error}; the shared pool GEMM keeps the full fork edge",
                key="musespark_open.shared_ep.pool_programmatic",
            )
    if dispatcher is not None:
        dispatcher.publish = slot
        try:
            dispatcher.apply(pooler, x, weight, None, force_active=True)
        finally:
            dispatcher.publish = None
    elif not st.pool.publish_gemm(x, weight, buf, rows):
        raise RuntimeError(
            f"[musespark_open] shared_ep: the split-K producer refused a {rows}-row pool slice"
        )
    if rows < st.group_rows:
        side.wait_stream(pad)
    return True


def _stores_into_slot(dispatcher, x: torch.Tensor, weight: torch.Tensor, rows: int) -> bool:
    """Whether the pool site's dense-GEMM dispatcher serves ``rows`` rows with a kernel that stores into a publish slot
    itself (a family the site's policy names: one store per element after its dependency wait) and launches with PDL
    (so a programmatic edge into it is safe)."""
    from ..dense_gemms.dispatcher import parse_kernel

    policy = getattr(dispatcher, "publish_policy", None)
    site = getattr(dispatcher, "site", None)
    if policy is None or site is None or not bool(site.plan.enable_pdl):
        return False
    kernel = site.plan.kernel_for(site.role, rows)
    return (
        kernel is not None
        and dispatcher.fits(x, weight, None)
        and parse_kernel(kernel)[0] in policy.direct
    )


def _shared_stack(
    moe, mapping, st: SharedEpState, outs: Optional[Dict[str, torch.Tensor]] = None
) -> Dict[str, torch.Tensor]:
    """This rank's ``[2 * BLOCK]`` stack of each per-expert tensor, gathered from the EP``G`` owners of its group
    (into the first rows of ``outs[name]`` when given: EPLB's stacks, with spare rows after them)."""
    from tensorrt_llm._torch.distributed import allgather

    from ..replicated_experts.ring_buddy import STACKED, _backend

    backend = _backend(moe)
    backend.quant_method.transform_weights(backend)
    need = st.experts_of_rank()
    stacks = {}
    for name in STACKED["nvfp4"]:
        own = getattr(backend, name).data
        ep8 = own.shape[0]  # the group's EP``G`` shard
        assert ep8 * st.group_size == EXPERTS, (
            f"{name}: the EP{st.group_size} shard has {ep8} experts"
        )
        flat = own.detach().contiguous().reshape(ep8, -1).view(torch.uint8)
        if outs is not None:
            out = outs[name].reshape(outs[name].shape[0], -1).view(torch.uint8)[: len(need)]
            assert out.shape[1] == flat.shape[1], f"{name}: EPLB stack rows of {out.shape[1]} bytes"
        else:
            out = torch.empty((len(need), flat.shape[1]), dtype=torch.uint8, device=flat.device)
        for begin in range(0, ep8, _GATHER_CHUNK):
            part = flat[begin : begin + _GATHER_CHUNK].contiguous()
            k = part.shape[0]
            gathered = allgather(part, mapping, dim=0)
            for j, e in enumerate(need):
                q, li = divmod(e, ep8)
                if begin <= li < begin + k:
                    out[j].copy_(gathered[q * k + (li - begin)])
            del gathered
        stacks[name] = (
            outs[name]
            if outs is not None
            else out.view(own.dtype).reshape((len(need), *own.shape[1:]))
        )
    return stacks


def _group_index(directory: str, d: int, mapping):
    """This server's group index and its domain's rendezvous directory (collective over the server's MPI world).

    ``DOMAINS_ENV=D`` (default 1): the deployment runs ``D`` independent domains of ``d`` servers. Slot ``k`` in
    ``0 .. D*d - 1`` gives group ``k % d`` of domain ``k // d``; with ``D > 1`` the domain's rendezvous is
    ``<directory>/d<domain>`` (with ``D = 1``, ``directory`` itself). ``GROUP_ENV``:

    * a number (``D = 1`` only): that group;
    * unset or ``auto``: the first free slot of ``directory``, claimed by the server's TP rank 0 (an exclusive create
      of ``group_claim.<k>``; the directory is fresh per deployment) and broadcast;
    * ``nodelist``: the slot from TP rank 0's host position ``p`` in ``SLURM_JOB_NODELIST``: ``i = p - NODE0_ENV``
      (the context nodes placed first), ``k = i // NODES_PER_GROUP_ENV`` (default 2: one TEP8 server per two
      4-GPU nodes), so group ``i // npg % d`` of domain ``i // (npg * d)``; broadcast.
    """
    raw = os.environ.get(GROUP_ENV, "").strip().lower()
    domains = int(os.environ.get(DOMAINS_ENV, "").strip() or 1)
    if domains < 1:
        raise ValueError(f"[musespark_open] shared_ep: {DOMAINS_ENV}={domains} must be >= 1")
    slots = domains * d
    if raw not in ("", "auto", "nodelist"):
        group = int(raw)
        if domains != 1:
            raise ValueError(
                f"[musespark_open] shared_ep: {GROUP_ENV}={group} needs {DOMAINS_ENV}=1 (use auto or nodelist)"
            )
        if not 0 <= group < d:
            raise ValueError(f"[musespark_open] shared_ep: {GROUP_ENV}={group} outside 0..{d - 1}")
        return group, directory
    import socket

    from tensorrt_llm._utils import mpi_comm

    slot = None
    if mapping.tp_rank == 0:
        os.makedirs(directory, exist_ok=True)
        if raw == "nodelist":
            from tensorrt_llm._torch.pyexecutor.kv_cache.remote_host_tier import _expand_nodelist

            nodes = _expand_nodelist(os.environ.get("SLURM_JOB_NODELIST", ""))
            me = (os.environ.get("SLURMD_NODENAME") or socket.gethostname()).split(".")[0]
            if me not in nodes:
                raise ValueError(
                    f"[musespark_open] shared_ep: {GROUP_ENV}=nodelist: host {me} not in {nodes}"
                )
            i = nodes.index(me) - int(os.environ.get(NODE0_ENV, "").strip() or 0)
            npg = int(os.environ.get(NODES_PER_GROUP_ENV, "").strip() or 2)
            if not 0 <= i < npg * slots:
                raise ValueError(
                    f"[musespark_open] shared_ep: {GROUP_ENV}=nodelist: host {me} is decode node {i}, outside "
                    f"0..{npg * slots - 1} ({NODE0_ENV}, {NODES_PER_GROUP_ENV}={npg}, {slots} servers)"
                )
            slot = i // npg
        else:
            for k in range(slots):
                try:
                    fd = os.open(
                        os.path.join(directory, f"group_claim.{k}"),
                        os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                    )
                except FileExistsError:
                    continue
                os.write(fd, f"{socket.gethostname()} {os.getpid()}\n".encode())
                os.close(fd)
                slot = k
                break
            if slot is None:
                raise RuntimeError(
                    f"[musespark_open] shared_ep: all {slots} group indexes of {directory} are claimed "
                    f"(the directory must be fresh per deployment)"
                )
    slot = mpi_comm().bcast(slot, root=0)
    group, dom = slot % d, slot // d
    if domains > 1:
        directory = os.path.join(directory, f"d{dom}")
        os.makedirs(directory, exist_ok=True)
    logger.info(
        f"[musespark_open] shared_ep: server claimed group {group} of {d}, domain {dom} of {domains} "
        f"({raw or 'auto'}), rendezvous {directory}"
    )
    return group, directory


def install(text_model, mapping) -> SharedEpState:
    """Build the domain, its transports and every NVFP4 layer's stack; re-class those layers (collective)."""
    from tensorrt_llm._utils import mpi_comm

    from ...ops.comm.shared_ep_domain import SharedEpDomain
    from ..replicated_experts.ring_buddy import _act_type, _backend, expert_format

    d = groups()
    gs = int(mapping.tp_size)
    if (
        gs not in GROUP_SIZES
        or gs * d not in DOMAIN_SIZES
        or mapping.enable_attention_dp
        or mapping.pp_size != 1
    ):
        raise ValueError(
            f"[musespark_open] shared_ep: written for one TEP4 / TEP8 / TEP16 group per server and {DOMAIN_SIZES} "
            f"domain ranks, not {mapping} with {d} groups"
        )
    # "@JOB@" in the directory: this job's id, so one launch configuration gives every deployment a fresh directory
    directory = (
        os.environ.get(DIR_ENV, "").strip().replace("@JOB@", os.environ.get("SLURM_JOB_ID", "0"))
    )
    if not directory:
        raise ValueError(f"[musespark_open] shared_ep: set {DIR_ENV} with {GROUPS_ENV}={d}")
    group, directory = _group_index(directory, d, mapping)
    group_rows = int(os.environ.get(ROWS_ENV, "128"))
    domain = SharedEpDomain(
        directory=directory, groups=d, group=group, group_rank=mapping.tp_rank, group_size=gs
    )
    layers = [
        layer.feed_forward
        for layer in text_model.layers
        if expert_format(layer.feed_forward) == "nvfp4"
    ]
    if not layers:
        raise ValueError("[musespark_open] shared_ep: no NVFP4 MoE layer")
    first = _backend(layers[0])
    st = SharedEpState(
        domain,
        mpi_comm(),
        group_rows,
        _act_type(first),
        first.w3_w1_weight.shape[-2] // 2,
        group_size=gs,
    )
    from . import eplb as _eplb
    from . import stats as _stats

    loads = None
    if _stats.loads_prefix() or _eplb.enabled():
        loads = _stats.loads_accumulator(
            torch.device("cuda", torch.cuda.current_device()), len(layers), st.rank
        )
    arena = layout = None
    if _eplb.enabled():
        from ..replicated_experts.ring_buddy import STACKED

        shapes, dtypes = _eplb.stack_shapes(layers, STACKED["nvfp4"])
        layout = _eplb.StackLayout(shapes, dtypes, st.window)
        if st.rank == 0:
            logger.info(
                f"[musespark_open] shared_ep eplb: stacks of {st.window} rows ({2 * st.block} spare) in fabric "
                f"memory, {layout.nbytes / 2**30:.1f} GiB per rank, mapped by every domain rank"
            )
        arena = _eplb.FabricArena(domain, layout.nbytes)
    from ...ops.moe import shared_ep_finalize as _fin

    decoder = list(text_model.layers)
    next_attn = {
        id(decoder[k].feed_forward): getattr(decoder[k + 1], "self_attn", None)
        for k in range(len(decoder) - 1)
    }
    for i, moe in enumerate(layers):
        backend = _backend(moe)
        outs = None
        if arena is not None:
            outs = layout.views(arena, i)
            for t in outs.values():
                t[2 * st.block :].zero_()
            moe._shared_ep_eplb_layer = i
        moe._shared_ep_stack = _shared_stack(moe, mapping, st, outs)
        moe._shared_ep_gain = (
            (moe.pre_expert_norm.weight.float() + 1).to(torch.bfloat16).contiguous()
        )
        moe._shared_ep_scale = backend.fc31_input_scale.reshape(1).to(torch.float32).contiguous()
        # Consecutive calls never share a pool buffer, the last layer of a step and the first of the next included.
        moe._shared_ep_buffer = 2 if (len(layers) % 2 == 1 and i == len(layers) - 1) else i % 2
        moe._shared_ep = st
        moe._shared_ep_drop = 1 if os.environ.get(DROP_ENV, "").strip() == "1" else 0
        if loads is not None:
            moe._shared_ep_loads = loads[i]
            moe._shared_ep_loads_last = i == len(layers) - 1
        if (
            getattr(_fin, "PREFETCH_ROWS", None)
            and st.finalize_mode == "oneshot"
            and next_attn.get(id(moe)) is not None
        ):
            moe._shared_ep_next_qkv = lambda a=next_attn[id(moe)]: a.qkv_proj.weight
        cls = type(moe)
        moe.__class__ = type(f"SharedEp{cls.__name__}", (SharedEpMoE, cls), {})
    if st.cute is not None:
        from ..replicated_experts.ring_buddy import _is_plain_swiglu

        if not _is_plain_swiglu(first):
            raise ValueError(
                "[musespark_open] shared_ep: the CuteDSL expert call computes plain SwiGLU only"
            )
        st.cute.prepare(layers[0]._shared_ep_stack, st.call_rows)
    if st.valid_rows is not None:
        from tensorrt_llm._torch.pyexecutor import pre_forward_hooks

        pre_forward_hooks.register(st.set_valid_rows)
    if arena is not None:
        from tensorrt_llm._torch.pyexecutor import pre_forward_hooks

        st.eplb = _eplb.OnlineEplb(st, layers, arena, layout, _stats.loads_host())
        pre_forward_hooks.register(st.eplb.hook)
    domain.Barrier()
    mib = sum(t.numel() * t.element_size() for t in layers[0]._shared_ep_stack.values()) / 2**20
    logger.info(
        f"[musespark_open] shared_ep: group {group} of {d}, domain rank {st.rank} of {st.n}: {len(layers)} NVFP4 "
        f"layers on experts {st.experts_of_rank()[0]}..+{st.block} and {st.experts_of_rank()[st.block]}..+{st.block} "
        f"({mib:.0f} MiB per layer), {group_rows} rows per group, call tiles {sorted(st._configs.items())}"
    )
    return st
