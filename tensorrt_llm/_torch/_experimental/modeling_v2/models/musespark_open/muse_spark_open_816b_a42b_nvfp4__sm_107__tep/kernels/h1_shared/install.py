# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501, E741
"""Fast path ``h1_shared`` (default off): H1 / EP32, the decode MoE of ``d`` TEP8 attention groups on one EP``8d``
domain (``d`` = ``MUSESPARK_OPEN_H1_GROUPS``: 2 = H1, DP2 x TP8 attention + EP16 MoE; 4 = DP4 x TP8 attention + EP32
MoE).

Knob: ``MUSESPARK_OPEN_H1_GROUP=<0..d-1>`` (unset: off, nothing here is imported) with ``MUSESPARK_OPEN_H1_DIR`` (a
directory every rank of every group sees, fresh per deployment: the domain rendezvous),
``MUSESPARK_OPEN_H1_GROUP_ROWS`` (the most rows a decode step of one group carries: its largest CUDA graph's requests
times the verify width; default 96) and ``MUSESPARK_OPEN_H1_GROUPS`` (2 or 4; default 2). Each group is its own TEP8
server (one MPI world of 8 ranks); domain rank ``R = 8 g + r``. The executors must step in lockstep
(``TRTLLM_ALWAYS_STEP=1``: an idle group runs a dummy decode step), and the pre-forward hook (``pyexecutor/pre_forward_hooks``) writes each step's real rows into a device word every
layer's router push and receive read.

Every NVFP4 MoE layer is re-classed with ``H1Moe`` in front. A decode step (no context rows) of at most
``GROUP_ROWS`` rows runs the TEP16 stage-2 chain on the domain, in the call layout of ``d x GROUP_ROWS`` rows
(group-major; a group's rows past its valid count are padding, routed ``-1``):

* MoE input exchange: the pool slice (this rank's 512 columns of its group's pooled rows, TEP8's split-K producer)
  published into the domain pool transport (``ops/comm/shared_ep_pool``), and the pre-expert norm + NVFP4 quantization
  of every group's rows (``pool_publish_rmsnorm_fp4quant``, TEP8's consumer at d x GROUP_ROWS rows);
* router: each rank's 32-expert logits of its group's rows pushed to every domain rank, and the routing of every row
  (``ops/moe/shared_ep_router``: TEP8's push K tree, ``_full_routing_kernel``'s per-row selection);
* placement: the 16-rank ring-buddy tables (``ring_buddy_cuda16.rb16_tables``; padded slots run nowhere);
* experts + MoE-out: one persistent pex launch over this rank's 2 x (256 / 8d)-expert stack (its block and its ring
  predecessor's,
  gathered from its group's EP8 owners) whose FC2 epilogue stores each slot row once into its token's group multicast
  object (pex ``gscat 2``), and whose receive finalizes this group's valid tokens (P-A'1K q2, ``rxdev``).

The result is this group's ``[rows, 4096]`` MoE output, as TEP8's P-A'1K returns it; the unpool and everything after
are the layer's own. Every other call (context steps, the BF16 edge layers 0 / 61, steps above GROUP_ROWS) is the
class behind it: the group's own TEP8 MoE.
"""

from __future__ import annotations

import os
from typing import Dict, Optional

import torch

from tensorrt_llm.logger import logger

GROUP_ENV = "MUSESPARK_OPEN_H1_GROUP"
DIR_ENV = "MUSESPARK_OPEN_H1_DIR"
ROWS_ENV = "MUSESPARK_OPEN_H1_GROUP_ROWS"
GROUPS_ENV = "MUSESPARK_OPEN_H1_GROUPS"
GROUPS = int(os.environ.get(GROUPS_ENV, "2").strip() or 2)
#: the largest call layout per domain width: the S2 chain's 256 rows at 16 ranks; at 32 ranks rb32_tables' 3072 slots
#: Up to 512 call rows (groups of <= 256 rows) with MUSESPARK_OPEN_H1_PLACEFREE=2 (the routing
#: grid's tables, 4 slots per thread past 256 rows); above 256 the rb16 CUDA tables (2048 slots) cannot serve, so install
#: refuses > 256 without PLACEFREE 2. A group still receives at most one token per pex CTA (checked below).
MAX_CALL_ROWS = {2: 512}
RB16_CALL_ROWS = 256
#: ``MUSESPARK_OPEN_H1_PLACEFREE`` (0 = off, default) the routing grid builds this rank's ring-buddy tables (the router's
#: PLACEFREE build: census + row masks per row CTA, the placement in its ``pf_tables`` CTA), so ``rb16_tables`` is not
#: launched:
#:   1: the launch order otherwise unchanged (pool consumer on the pool stream, event join before pex);
#:   2: + the chain order (consumer on main as the routing grid's PDL dependent, ``chain=1``; pex the consumer's PDL
#:      dependent; one pool-stream join after the last H1 layer).
#: The router reads ``MUSESPARK_OPEN_H1_PLACEFREE`` itself (its build define); install refuses a mismatch.
PLACEFREE = int(os.environ.get("MUSESPARK_OPEN_H1_PLACEFREE", "0") or 0)
#: Dual only, off in this build: the H1 layers read the shared-EP chain's expert stack
#: (the same experts of block R and R - 1, the same processed tensors) instead of gathering their own copy.
SHARE_STACK = False
GROUP_SIZE = 8
EXPERTS = 256
TOP_K = 8
HIDDEN = 4096
TILE = 16
_GATHER_CHUNK = 4


def enabled() -> bool:
    return os.environ.get(GROUP_ENV, "").strip() != ""


class H1State:
    """The domain and the transports every H1 layer shares (one per rank)."""

    def __init__(self, domain, group_rows: int):
        from ...ops.comm.h1_ep_domain import GroupMcastArea
        from ...ops.comm.h1_ep_pool import SharedEpPoolTransport
        from ...ops.moe import pex_kernel as PK
        from ...ops.moe.h1_ep_router import SharedEpRouterPush

        self.domain = domain
        self.n = domain.Get_size()
        self.rank = domain.Get_rank()
        assert self.n == GROUPS * GROUP_SIZE
        self.g, self.gr = divmod(self.rank, GROUP_SIZE)
        self.block = EXPERTS // self.n
        self.group_rows = int(group_rows)
        self.call_rows = GROUPS * self.group_rows
        top = MAX_CALL_ROWS[GROUPS]
        if not 65 <= self.call_rows <= top or self.group_rows > PK.STREAM_MAX_TOKENS:
            raise ValueError(
                f"[musespark_open] h1_shared: {ROWS_ENV}={group_rows} x {GROUPS} groups: the call layout "
                f"must hold 65..{top} rows and a group at most the receive area's {PK.STREAM_MAX_TOKENS} "
                "tokens"
            )
        dev = torch.device("cuda", torch.cuda.current_device())
        self.device = dev
        self.router = SharedEpRouterPush(domain, self.group_rows, group_size=GROUP_SIZE)
        self.pool = SharedEpPoolTransport(domain, self.group_rows, group_size=GROUP_SIZE)
        self.gm = GroupMcastArea(domain, PK.STREAM_BYTES)
        self.gm.area_words(PK.STREAM_BYTES // 4).fill_(int(PK.STREAM_SENTINEL) - (1 << 32))
        # the receive area's control workspace (pex sx_ctl) + the step's valid-row word at PA1K_CTL_WORDS
        self.ctl = torch.zeros(PK.PA1K_CTL_WORDS + 4, dtype=torch.int32, device=dev)
        self.valid = self.ctl[PK.PA1K_CTL_WORDS : PK.PA1K_CTL_WORDS + 1]
        self.valid.fill_(self.group_rows)
        from tensorrt_llm._utils import prefer_pinned

        self._valid_host = torch.empty((4,), dtype=torch.int32, pin_memory=prefer_pinned())
        self._valid_slot = 0
        own = self.call_rows
        self.logits = torch.empty((own, EXPERTS), dtype=torch.float32, device=dev)
        self.selected = torch.empty((own, TOP_K), dtype=torch.int32, device=dev)
        self.weights = torch.empty((own, TOP_K), dtype=torch.float32, device=dev)
        self.pool_stream = torch.cuda.Stream(device=dev)
        self.pad_stream = torch.cuda.Stream(device=dev)
        self.pex = None  # (state) built at install, after the stacks (die-local or not)
        self.die = False
        self.calls = 0
        self.dual = None  # (dual mode) the per-step chain choice, dual.DualMode

    def set_valid_rows(self, scheduled_requests, tokens_per_request: int) -> None:
        """Pre-forward hook: this step's real rows into ``valid`` (stream-ordered before the forward; a 4-slot pinned
        ring, so a slot is not rewritten before its copy ran)."""
        reqs = getattr(scheduled_requests, "generation_requests", None) or ()
        if getattr(scheduled_requests, "context_requests", None):
            return  # a step with context rows runs the group's own TEP8 MoE
        tok = max(int(tokens_per_request), 1)
        n = 0
        for r in reqs:
            if (
                getattr(r, "is_attention_dp_dummy", False)
                or getattr(r, "is_cuda_graph_dummy", False)
                or getattr(r, "is_dummy", False)
            ):
                continue
            n += max(tok, 1 + len(getattr(r, "py_draft_tokens", None) or ()))
        slot = self._valid_slot
        self._valid_host[slot] = min(n, self.group_rows)
        self.valid.copy_(self._valid_host[slot : slot + 1], non_blocking=True)
        self._valid_slot = (slot + 1) % self._valid_host.numel()


class H1Moe:
    """Mixin re-classed in front of an NVFP4 MoE layer's class: decode steps on the H1 domain."""

    _h1: Optional[H1State] = None
    _h1_stack: Optional[Dict[str, torch.Tensor]] = None
    _h1_buffer: int = 0
    _h1_gain: Optional[torch.Tensor] = None
    _h1_scale: Optional[torch.Tensor] = None
    _h1_y: Optional[torch.Tensor] = None
    _h1_last: bool = False  # (PLACEFREE 2) the last H1 layer closes the step's pool-stream fork

    def _h1_serves(self, hidden_states: torch.Tensor, attn_metadata) -> bool:
        st = self._h1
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
        dual = st.dual
        if dual is not None and not dual.serves_h1(rows):
            return False  # this step runs the shared-EP chain behind this class (dual.py)
        if not 0 < rows <= st.group_rows:
            raise RuntimeError(
                f"[musespark_open] h1_shared: a decode step of {rows} rows exceeds "
                f"{ROWS_ENV}={st.group_rows}; every group must take the domain path on every decode step"
            )
        return True

    def forward(self, hidden_states, attn_metadata, *args, sp_num_tokens=None, **kwargs):
        dual = self._h1.dual if self._h1 is not None else None
        if dual is not None and dual.local_step():
            # (dual) a step with context rows on some group: no domain chain on any group (dual.py), so this call
            # skips the shared-EP class too and runs the group's own TEP8 MoE behind both
            from ..shared_ep.install import SharedEpMoE

            if getattr(self, "_shared_ep_drop", 0) == 2:
                raise RuntimeError(
                    "[musespark_open] h1 dual: a local step needs the group's EP experts, which the "
                    "shared-EP chain freed"
                )
            return super(SharedEpMoE, self).forward(
                hidden_states, attn_metadata, *args, sp_num_tokens=sp_num_tokens, **kwargs
            )
        if sp_num_tokens is not None or not self._h1_serves(hidden_states, attn_metadata):
            return super().forward(
                hidden_states, attn_metadata, *args, sp_num_tokens=sp_num_tokens, **kwargs
            )
        self.ctx_router_input = None
        combined = self._h1_forward(hidden_states.contiguous())
        return self._replicated_projection(self.unpooler, combined, self._unpool_gather_workspace)

    def _h1_forward(self, x: torch.Tensor) -> torch.Tensor:
        from tensorrt_llm._torch.modules.low_m_gemm import apply_low_m_gemm

        from ...ops.comm import projection_publish as _pp  # noqa: F401
        from ...ops.comm.pool_publish_fp4quant import pool_publish_rmsnorm_fp4quant
        from ...ops.moe import pex_experts as PX
        from ...ops.moe.ring_buddy_assign import ring_buddy_assign

        st = self._h1
        rows = x.shape[0]
        main = torch.cuda.current_stream()
        side = st.pool_stream
        side.wait_stream(main)
        buf = self._h1_buffer
        with torch.cuda.stream(side):
            # this rank's 512-column slice of its group's pooled rows into the domain pool transport (TEP8's split-K
            # producer: the same bits as TEP8's published pool slice), the padded rows' zeros beside it
            cols = self.pooler.weight.shape[0] // GROUP_SIZE
            weight = self.pooler.weight[st.gr * cols : (st.gr + 1) * cols]
            if not _publish_pool(st, x, weight, buf, rows):
                projected = apply_low_m_gemm(self.pooler, x, weight, None, force_active=True)
                if projected is None:
                    projected = torch.nn.functional.linear(x, weight)
                st.pool.publish(projected, buf, rows)
                if not torch.cuda.is_current_stream_capturing():
                    projected.record_stream(side)
            if PLACEFREE != 2:
                fp4, scale = pool_publish_rmsnorm_fp4quant(
                    st.pool,
                    buf,
                    st.pool.max_rows,
                    self._h1_gain,
                    self._h1_scale,
                    self.pre_expert_norm.variance_epsilon,
                )
        routing = self.experts.routing_method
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
            rows_dev=st.valid,
        )
        sel, wts = st.selected, st.weights
        if PLACEFREE == 2:
            meta = st.pf_meta  # written by the routing grid's pf_tables CTA
            fp4, scale = pool_publish_rmsnorm_fp4quant(
                st.pool,
                buf,
                st.pool.max_rows,
                self._h1_gain,
                self._h1_scale,
                self.pre_expert_norm.variance_epsilon,
                enable_pdl=True,
                chain=1,
            )
            if not torch.cuda.is_current_stream_capturing():
                x.record_stream(side)
        else:
            if PLACEFREE == 1:
                meta = st.pf_meta
            else:
                _, _, _, meta = ring_buddy_assign(sel, wts, st.rank, ranks=st.n, meta_tile=TILE)
            main.wait_stream(side)
            if not torch.cuda.is_current_stream_capturing():
                x.record_stream(side)
                fp4.record_stream(main)
                scale.record_stream(main)
        stk = self._h1_stack
        y = self._h1_y
        pex = st.pex
        x_sf = scale.reshape(-1).view(torch.float8_e4m3fn)
        addrs = (
            fp4.data_ptr(),
            x_sf.data_ptr(),
            meta["p2t"].data_ptr(),
            stk["fc31_scale_c"].data_ptr(),
            stk["fc31_alpha"].data_ptr(),
            stk["fc2_alpha"].data_ptr(),
            y.data_ptr(),
            meta["c2b"].data_ptr(),
            pex["epoch"].data_ptr(),
            pex["flags"].data_ptr(),
            pex["images"].data_ptr(),
            pex["trace"].data_ptr(),
            meta["c2m"].data_ptr(),
            meta["nnc"].data_ptr(),
        )
        rw = wts.data_ptr() + st.g * st.group_rows * TOP_K * 4
        sx = (
            st.gm.uc_va,
            st.gm.tab.data_ptr(),
            meta["e2p"].data_ptr(),
            rw,
            self.post_expert_norm_weight.data_ptr(),
            y.data_ptr(),
            st.group_rows,
            float(self.post_expert_norm_eps),
            st.ctl.data_ptr(),
            rows,
        )
        PX._launch(pex, stk, addrs, st.call_rows, st.device, sx)
        if PLACEFREE == 2 and self._h1_last:
            main.wait_stream(side)  # the one pool-stream join of the step (chain order)
        st.calls += 1
        return y[:rows]


def _publish_pool(st: H1State, x: torch.Tensor, weight: torch.Tensor, buf: int, rows: int) -> bool:
    """On the pool stream (current): TEP8's split-K producer publishes this rank's slice rows straight into the
    domain pool transport (a programmatic dependent of the fork's source kernel while capturing, as TEP8's pool GEMM),
    the padded rows' zeros on ``st.pad_stream`` beside it. False (nothing launched) when the producer does not take
    the call."""
    from ...ops.comm import projection_publish as _pp

    if rows < _pp.SPLITK_MIN_ROWS:
        return False
    slot = st.pool.slot_rows(buf, rows)
    if _pp._splitk_tactic(x, weight, slot) is None:
        return False
    side = torch.cuda.current_stream()
    sources = None
    if torch.cuda.is_current_stream_capturing() and rows <= _pp.SPLITK_WIDE_LIMIT:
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
                f"{error}; the H1 pool GEMM keeps the full fork edge",
                key="musespark_open.h1_shared.pool_programmatic",
            )
    if not st.pool.publish_gemm(x, weight, buf, rows):
        raise RuntimeError(
            f"[musespark_open] h1_shared: the split-K producer refused a {rows}-row pool slice"
        )
    if rows < st.group_rows:
        side.wait_stream(pad)
    return True


def _h1_stack(moe, mapping, st: H1State, shared=None) -> Dict[str, torch.Tensor]:
    """This rank's ``[2 * BLOCK]`` stack of each per-expert tensor (its block, then its ring predecessor's), gathered
    from the EP8 owners of its group (every group holds every expert), bitwise their processed tensors. ``shared`` (dual,
    ``SHARE_STACK``): the shared-EP chain's stack of the same experts in the same order, used as
    is (no copy; refused when the shared-EP stack is EPLB-placed)."""
    if shared is not None:
        if os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_EPLB", "").strip() not in ("", "0"):
            raise ValueError(
                "[musespark_open] h1_shared: DUAL_SHARE_STACK with the shared-EP EPLB (its stack moves)"
            )
        return dict(shared)
    from tensorrt_llm._torch.distributed import allgather

    from ..replicated_experts.ring_buddy import STACKED, _backend, _stack_empty

    backend = _backend(moe)
    backend.quant_method.transform_weights(backend)
    b = st.block
    need = [b * st.rank + i for i in range(b)] + [
        (b * (st.rank - 1) + i) % EXPERTS for i in range(b)
    ]
    stacks = {}
    for name in STACKED["nvfp4"]:
        own = getattr(backend, name).data
        ep8 = own.shape[0]
        assert ep8 * GROUP_SIZE == EXPERTS, f"{name}: the EP8 shard has {ep8} experts"
        flat = own.detach().contiguous().reshape(ep8, -1).view(torch.uint8)
        out_t = _stack_empty(name, (len(need), *own.shape[1:]), own)
        out = out_t.reshape(len(need), -1).view(torch.uint8)
        for begin in range(0, ep8, _GATHER_CHUNK):
            part = flat[begin : begin + _GATHER_CHUNK].contiguous()
            k = part.shape[0]
            gathered = allgather(part, mapping, dim=0)
            for j, e in enumerate(need):
                q, li = divmod(e, ep8)
                if begin <= li < begin + k:
                    out[j].copy_(gathered[q * k + (li - begin)])
            del gathered
        stacks[name] = out_t
    return stacks


def _auto_group(directory: str, mapping):
    """``MUSESPARK_OPEN_H1_GROUP=auto`` (plain disaggregated renders: every decode worker is an ordinary TEP8 server with
    the same env): this server's group and its instance's rendezvous directory. Each server's key is the smallest
    hostname of its ranks; its rank 0 publishes the key under ``<dir>/keys``; once ``GROUPS x INSTANCES`` keys exist
    (``MUSESPARK_OPEN_H1_INSTANCES``, default 1), the sorted key order gives index ``k``: group ``k % GROUPS`` of
    instance ``k // GROUPS``, rendezvous ``<dir>/i<instance>``. The servers of one instance must share one NVLink
    domain (the render places each instance's ``GROUPS`` decode workers on consecutive nodes of one segment)."""
    import socket
    import time

    from tensorrt_llm._utils import mpi_allgather

    insts = int(os.environ.get("MUSESPARK_OPEN_H1_INSTANCES", "1") or 1)
    key = min(mpi_allgather(socket.gethostname()))
    kdir = os.path.join(directory, "keys")
    os.makedirs(kdir, exist_ok=True)
    if mapping.tp_rank == 0:
        tmp = os.path.join(kdir, f".{key}.{os.getpid()}")
        with open(tmp, "w") as f:
            f.write(f"{key}\n")
        os.replace(tmp, os.path.join(kdir, key))
    want = GROUPS * insts
    deadline = time.monotonic() + 1800.0
    while True:
        keys = sorted(k for k in os.listdir(kdir) if not k.startswith("."))
        if len(keys) >= want:
            break
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"[musespark_open] h1_shared: {GROUP_ENV}=auto: {len(keys)} of {want} servers in {kdir}"
            )
        time.sleep(0.5)
    if len(keys) != want or key not in keys:
        raise RuntimeError(
            f"[musespark_open] h1_shared: {GROUP_ENV}=auto: keys {keys} (want {want}, this {key})"
        )
    k = keys.index(key)
    group, inst = k % GROUPS, k // GROUPS
    logger.info(
        f"[musespark_open] h1_shared: auto group {group} of instance {inst} (key {key}, servers {keys})"
    )
    return group, os.path.join(directory, f"i{inst}")


def install(text_model, mapping) -> H1State:
    """Build the domain, its transports and every NVFP4 layer's stack; re-class those layers (collective over the
    domain and, for the stacks, over this group)."""
    from ...kernels.projection_publish.publish import _pool_args
    from ...ops.comm.h1_ep_domain import SharedEpDomain
    from ...ops.moe import pex_experts as PX
    from ...ops.moe import ring_buddy_assign as _rba
    from ..replicated_experts.ring_buddy import expert_format

    if GROUPS not in MAX_CALL_ROWS:
        raise ValueError(f"[musespark_open] h1_shared: {GROUPS_ENV}={GROUPS}: 2 groups (EP16)")
    if int(mapping.tp_size) != GROUP_SIZE or mapping.enable_attention_dp or mapping.pp_size != 1:
        raise ValueError(
            f"[musespark_open] h1_shared: written for one TEP8 group per server, not {mapping}"
        )
    directory = os.environ.get(DIR_ENV, "").strip()
    if not directory:
        raise ValueError(f"[musespark_open] h1_shared: set {DIR_ENV} with {GROUP_ENV}")
    if not (PX.MODE and PX.CLAIM and PX.PA1K):
        raise ValueError(
            "[musespark_open] h1_shared: needs MUSESPARK_OPEN_TEP8_PEX_EXPERTS=1, __CLAIM=1 and __PA1K=1"
        )
    t0 = __import__("time").monotonic()
    from . import dual as _dual

    shared = None
    if _dual.enabled():
        # Dual chain: the shared-EP chain is installed first (install_loaded_features); this group and this domain's
        # rendezvous follow its own (group = domain rank // group size; <H1_DIR>/sep_<its TCP store host>_<port>, the
        # same on every rank of that domain and fresh per deployment). Reads the shared-EP state only.
        shared = next(
            (
                getattr(l.feed_forward, "_shared_ep", None)
                for l in text_model.layers
                if getattr(l.feed_forward, "_shared_ep", None) is not None
            ),
            None,
        )
        store = getattr(getattr(shared, "domain", None), "_store", None)
        if shared is None or store is None:
            raise ValueError(
                "[musespark_open] h1_shared: dual mode needs the shared-EP chain installed "
                "(MUSESPARK_OPEN_TEP8_SHARED_EP_GROUPS, rendezvous domain) before this one"
            )
        if shared.n != GROUPS * GROUP_SIZE or shared.group_size != GROUP_SIZE:
            raise ValueError(
                f"[musespark_open] h1_shared: dual needs the shared-EP domain of {GROUPS} TEP8 groups"
            )
        group = int(shared.rank) // int(shared.group_size)
        key = "".join(c if c.isalnum() or c in "-." else "_" for c in f"{store.host}_{store.port}")
        directory = os.path.join(directory, f"sep_{key}")
        os.makedirs(directory, exist_ok=True)
    else:
        raw = os.environ[GROUP_ENV].strip()
        if raw == "auto":
            group, directory = _auto_group(directory, mapping)
        else:
            group = int(raw)
    group_rows = int(os.environ.get(ROWS_ENV, "96"))
    if shared is not None and group_rows > shared.group_rows:
        raise ValueError(
            f"[musespark_open] h1_shared: dual: {ROWS_ENV}={group_rows} above the shared-EP chain's "
            f"{shared.group_rows}"
        )
    domain = SharedEpDomain(
        directory=directory,
        groups=GROUPS,
        group=group,
        group_rank=mapping.tp_rank,
        group_size=GROUP_SIZE,
    )
    layers = [
        layer.feed_forward
        for layer in text_model.layers
        if expert_format(layer.feed_forward) == "nvfp4"
    ]
    if not layers:
        raise ValueError("[musespark_open] h1_shared: no NVFP4 MoE layer")
    st = H1State(domain, group_rows)
    for i, moe in enumerate(layers):
        args = _pool_args(moe)
        if args is None:
            raise ValueError(
                f"[musespark_open] h1_shared: layer {moe.layer_idx}'s pre-expert quantization is not the "
                "fused rmsnorm_fp4quant"
            )
        norm = getattr(moe, "post_expert_norm_weight", None)
        if (
            norm is None
            or norm.dtype != torch.bfloat16
            or norm.numel() != HIDDEN
            or not norm.is_contiguous()
        ):
            raise ValueError(
                f"[musespark_open] h1_shared: layer {moe.layer_idx}'s post-expert norm weight"
            )
        moe._h1_gain, moe._h1_scale = args
        moe._h1_stack = _h1_stack(
            moe, mapping, st, getattr(moe, "_shared_ep_stack", None) if SHARE_STACK else None
        )
        moe._h1_buffer = 2 if (len(layers) % 2 == 1 and i == len(layers) - 1) else i % 2
        moe._h1_y = torch.zeros((group_rows, HIDDEN), dtype=torch.bfloat16, device=st.device)
        moe._h1_last = i == len(layers) - 1
        moe._h1 = st
        cls = type(moe)
        moe.__class__ = type(f"H1{cls.__name__}", (H1Moe, cls), {})
    # the kernels every decode call runs, built eagerly (never under capture)
    st.die = PX.DIE and PX._die_stacks(layers[0]._h1_stack)
    st.pex = PX._state(
        st.device,
        st.die,
        TILE,
        True,
        PX.STAGES16,
        64,
        pa1k=True,
        gscat=2,
        rxdev=True,
        ngroups=GROUPS,
    )
    bound = 2 * st.block + (st.call_rows * TOP_K - 2 * st.block) // TILE
    if st.pex["ms"] < bound:
        raise ValueError(
            f"[musespark_open] h1_shared: {st.call_rows} call rows need up to {bound} table tiles; the pex "
            f"slot table holds {st.pex['ms']} (MUSESPARK_OPEN_PEX_ROWS_SLOTS)"
        )
    if st.group_rows > st.pex["grid"]:
        raise ValueError("[musespark_open] h1_shared: a group's receive tokens above the pex grid")
    _rba.configure_cuda16(True)
    if st.call_rows > RB16_CALL_ROWS and PLACEFREE != 2:
        raise ValueError(
            f"[musespark_open] h1_shared: {st.call_rows} call rows exceed rb16_tables' {RB16_CALL_ROWS}; "
            "they need MUSESPARK_OPEN_H1_PLACEFREE=2 (the routing grid's tables)"
        )
    # the rb16 build probe (its kernels must build: PLACEFREE's placement is checked bitwise against them) at <= 256 rows
    prows = min(st.call_rows, RB16_CALL_ROWS)
    probe = torch.arange(prows * TOP_K, dtype=torch.int32, device=st.device).remainder_(EXPERTS)
    probe = probe.view(prows, TOP_K).contiguous()
    pw = torch.full((prows, TOP_K), 1.0 / TOP_K, dtype=torch.float32, device=st.device)
    from ...ops.moe import ring_buddy_cuda16 as _rbc

    _rba.ring_buddy_assign(probe, pw, st.rank, ranks=st.n, meta_tile=TILE)
    torch.cuda.synchronize()
    if not _rbc._KERNELS:
        raise RuntimeError(
            f"[musespark_open] h1_shared: rb{st.n}_tables did not build ({_rbc._FAILED})"
        )
    if PLACEFREE:
        from ...ops.comm import pool_publish_fp4quant as _ppq

        if not getattr(st.router, "placefree", False):
            raise RuntimeError(
                f"[musespark_open] h1_shared: MUSESPARK_OPEN_H1_PLACEFREE={PLACEFREE} needs the router's "
                "PLACEFREE build"
            )
        mode = _rbc.SPLIT
        if _rbc.MODE_WORD is not None or mode not in (1, 2, 3):
            raise ValueError(
                f"[musespark_open] h1_shared: PLACEFREE serves the split placement modes 1..3 (RB_SPLIT), "
                f"not {mode} / a device mode word"
            )
        sizes = _rba.meta_sizes(st.call_rows, 2 * st.block, TILE)
        # p2t starts at token 0 (a pad row of a last tile is never stored; rb16's tables are fresh torch.empty)
        st.pf_meta = {
            k: torch.full((n,), 0 if k == "p2t" else -1, dtype=torch.int32, device=st.device)
            for k, n in sizes.items()
        }
        st.pf_meta["e2p"] = st.pf_meta["e2p"].view(st.call_rows, TOP_K)
        st.router.placefree_tables(st.pf_meta, st.rank, mode, _rba._TILE_COST)
        if (
            PLACEFREE == 2
            and "chain" not in _ppq.PoolPublishRmsnormFp4Quant.__call__.__code__.co_varnames
        ):
            raise RuntimeError(
                "[musespark_open] h1_shared: MUSESPARK_OPEN_H1_PLACEFREE=2 needs the chained "
                "pool_publish_fp4quant"
            )
        logger.info(
            f"[musespark_open] h1_shared: PLACEFREE {PLACEFREE} on: the routing grid writes rank {st.rank}'s "
            f"tables (mode {mode}, cost {_rba._TILE_COST}, tile {TILE}); rb16_tables not launched"
            + ("; chain order" if PLACEFREE == 2 else "")
        )
    elif getattr(st.router, "placefree", False):
        raise RuntimeError(
            "[musespark_open] h1_shared: the router is a PLACEFREE build but MUSESPARK_OPEN_H1_PLACEFREE=0"
        )
    from tensorrt_llm._torch.pyexecutor import pre_forward_hooks

    pre_forward_hooks.register(st.set_valid_rows)
    if shared is not None:
        st.dual = _dual.DualMode(shared, st.group_rows)
        _dual.STATE = st.dual
        pre_forward_hooks.register(st.dual.agree)
    domain.Barrier()
    mib = sum(t.numel() * t.element_size() for t in layers[0]._h1_stack.values()) / 2**20
    logger.info(
        f"[musespark_open] h1_shared: group {group} of {GROUPS}, domain rank {st.rank} of {st.n}: {len(layers)} NVFP4 "
        f"layers on experts {st.block * st.rank}..+{st.block} and {(st.block * (st.rank - 1)) % EXPERTS}..+{st.block} "
        f"({mib:.0f} MiB per layer, die-local {st.die}), {group_rows} rows per group ({st.call_rows} call rows, tile "
        f"{TILE}, pex slot table {st.pex['ms']}, slot bound {bound}), GM objects {st.gm.objects} binds "
        f"{getattr(st.gm, 'binds', -1)}, install {__import__('time').monotonic() - t0:.1f} s"
    )
    return st
