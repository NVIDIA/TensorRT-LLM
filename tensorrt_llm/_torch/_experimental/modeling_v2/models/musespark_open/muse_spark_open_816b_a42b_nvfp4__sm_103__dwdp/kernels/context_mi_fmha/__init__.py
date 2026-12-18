# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``context_mi_fmha`` (ctx lever): the multi-instance paged context FMHA as a kernel choice of the global
layers' context route, on its certified domain, where its cost model predicts a gain over what the route runs otherwise.

The kernel (``cute_kernel``, ``plan``): vendored from an earlier development branch (provenance in
each file's header). A CTA runs four query heads of one KV group as independent 128-row softmax streams over shared K /
V tiles (four softmax warps per SMSP keep the MUFU pipe fed), and the call's work is cut stream-K across the grid's CTAs
with an fp32 merge of the cut items (one BF16 rounding). FP32 softmax and accumulation; P rounded to e4m3 on the stock P
scale (2^(s - m + log2 448), the original 2^(s - m + 8) left 0.81 octave less range at the bottom, a lower
intermediate precision than the built-in's), so the output is NOT bitwise the built-in's or FUSE's (other
tiles, running-max points and stream-K pieces).

Precision (never below the built-in's): certified by paired accuracy censuses against the built-in context
kernel, both vs fp64, on the same e4m3 queries (``CERTIFICATION``): on every shape whose every chunk has at least
``MIN_CHUNK`` tokens, the paired mean log-ratio of the per-(token, head) row errors is at most +2 se (MI better on all
but one, where it is neutral), the rel-L2 ratio at most 1.005, the p99 row-error ratio at most 1.01, all outputs finite;
MI's own arithmetic error is 4-17 % below the built-in's. A 16-token chunk on a 4 k prefix failed the p99 line in both
censuses, so a call with any chunk below ``MIN_CHUNK`` never runs MI (it stays on FUSE / the built-in, the two kernels
of equal accuracy).

Choice (per call, cached per length tuple, shared by the 16 global layers): every chunk >= ``MIN_CHUNK`` and the MI term
``tile_us * makespan + merge_us * [any cut] + call_us`` (``makespan`` = the planner's cost of the busiest CTA, in 64-key
tiles with the planner's per-item / per-piece overheads) at most ``1 - MARGIN`` of the route's own choice's term
(``route.served_us``: FUSE's where the route takes FUSE, the built-in estimate otherwise). Fitted on 130 calls,
held out on 69 calls: 0.78171 us per tile, 11.12 us with a merge, 18.91 us per call;
within -6.6 / +24 % on the fit (the extreme is a fresh 8 x 900 call, decided by far), -5.2 / +4.2 % held out. ``MARGIN``
0.015 = the smallest with no measured call where the route's kernel is more than 1 % faster sent to MI; held out: none
wrong, none given up. Served samples (pair-weighted rank-steps of two served workloads): 0.890 / 0.880 x the refit
route's global-layer FA time.

With the ``ctx_head_split`` ctx lever: a rank's split owner call stays on FUSE (``route.split_owner_call``: the owner
pushes from inside its FUSE call) and a helper's received shares run on FUSE (``head_split.runtime.helper_run``); every
other global-layer call of every rank may run MI. The head-split sink prices a call MI would take unsplit against MI
(FUSE's term over MI's), so the plan charges a split owner the FUSE it must run instead of MI. With the
``mi_head_split`` ctx lever as well (A+, the section at the end of this module): such an owner call runs MI on its
kept-head plan when its kept count is a certified form (``OWNER_KEPT``), and the helpers' shares run MI's (16, 2) build;
the sink charges the plan's owner the kernel it will run, keyed by the candidate's kept count
(``head_split.call_kept_ratio``: 1.0 for ``OWNER_KEPT``, the FUSE ratio for K = 14).

The plan (``plan.plan_context_fmha``) is built once per length tuple on the host and copied with the call's ``cu_q`` /
``kv_lens`` from pinned memory without a sync; the partial-result workspace is reserved at install for any plan over the
grid (``plan.max_slots``). A call inside a CUDA-graph capture never reaches the route (``eligible``).

Engagement: the route's engagement line counts MI's steps (``mi``; A+ owner calls ``mi_owner``) and prints the MI-routed
share; A+ logs its first MI call per path and its per-path counters with the fallback reasons every 60 s; the first MI
call on a rank logs one INFO line; the installer's line names the certification."""

from __future__ import annotations

import collections
import dataclasses
import time
from typing import Any, Callable, Optional, Tuple

import numpy as np
import torch

from tensorrt_llm._utils import maybe_pin_memory
from tensorrt_llm.logger import logger

from ...dispatch import TAG
from ..context_gen_fmha.library import Prepared, engine_context_preprocess
from . import plan as _plan

#: The accuracy certification and the domain rule the lever runs under (printed by the installer).
CERTIFICATION = (
    "P scale log2 448 (recertified for this build); the 2^8 build's paired accuracy "
    "censuses vs the built-in context kernel, both vs fp64 on the same e4m3 queries: "
    "two censuses (40 shapes; 27 shapes, 4 seeds); certified "
    "domain: every chunk >= 32 "
    "tokens (pre-registered rule: all four lines on every shape at or above the threshold)"
)
#: The certified domain: a call runs MI only if every chunk has at least this many new tokens.
MIN_CHUNK = 32
#: The GPUs the kernel is built and certified for.
SERVED_SMS = (103,)
#: Query / KV heads and head width per rank the kernel serves here.
HEADS, KV_HEADS, HEAD_DIM = 128, 16, 64


@dataclasses.dataclass(frozen=True)
class Constants:
    """MI's call time (us) from its plan: ``tile_us * makespan + merge_us * [any cut] + call_us``, and the margin."""

    tile_us: float
    merge_us: float
    call_us: float
    margin: float


CONSTANTS = {103: Constants(tile_us=0.78171, merge_us=11.12, call_us=18.91, margin=0.015)}
#: Length tuples whose decision (and plan) are kept.
CACHE_ENTRIES = 8
#: The warm-up's split calls, (new tokens, keys), tried in order until one plans stream-K pieces: that call compiles and
#: runs the Triton merge kernel (``plan._merge_kernel``) at install. Served, the first split call came at the first
#: prefixed chunk (8,192 @ 16,384 keys: 248 pieces), where the ctx workers of a run without this warm-up lost
#: every rank within ~2 s; a call of 128 new tokens on 4,096 keys plans 64 pieces over a full-device grid (any grid
#: of >= 62).
MERGE_WARM_UP_CALLS = ((128, 4096), (128, 16384), (1024, 65536))


def in_domain(q_lens) -> bool:
    """Whether every chunk of the call has at least ``MIN_CHUNK`` new tokens (the certified domain)."""
    return bool(q_lens) and min(int(n) for n in q_lens) >= MIN_CHUNK


def mi_us(plan: Any, sm: int) -> float:
    """MI's predicted time (us) of a call with this plan on GPU ``sm``."""
    c = CONSTANTS[sm]
    return c.tile_us * float(plan.makespan) + (c.merge_us if plan.num_slots else 0.0) + c.call_us


@dataclasses.dataclass
class MiPrepared:
    """What ``BoundMi.prepare`` hands ``attend``: the engine preprocess's operands, its e4m3 queries and scale words."""

    base: Prepared
    q: torch.Tensor
    bmm1: torch.Tensor


class BoundMi:
    """MI for one call's lengths (the kernel choice the context route arms): the plan and the call's ``cu_q`` /
    ``kv_lens`` on the device."""

    name = "mi"

    def __init__(
        self, kernel: "MiKernel", tokens: int, plan: Any, lengths: torch.Tensor, batch: int
    ) -> None:
        self.kernel = kernel
        self.tokens = tokens
        self.plan = plan
        self.cu_q = lengths[: batch + 1]
        self.kv_lens = lengths[batch + 1 : 2 * batch + 1]

    def prepare(self, lib: Any, params: Any) -> MiPrepared:
        base = engine_context_preprocess(lib, params)
        if (
            not base.fp8_context_fmha
            or base.bmm1_scale is None
            or base.bmm2_scale is None
            or base.window_left != -1
        ):
            raise RuntimeError(
                f"{TAG} dep8 context_mi_fmha: MI takes FP8 context attention without a window "
                f"(fp8 {base.fp8_context_fmha}, window_left {base.window_left})"
            )
        if params.num_tokens != self.tokens:
            raise RuntimeError(
                f"{TAG} dep8 context_mi_fmha: the call has {params.num_tokens} "
                f"tokens, its lengths {self.tokens}"
            )
        q, words = base.q, base.bmm1_scale
        if (
            q.dtype != torch.float8_e4m3fn
            or tuple(q.shape) != (self.tokens, HEADS, HEAD_DIM)
            or not q.is_contiguous()
            or words.dtype != torch.float32
            or words.numel() < 2
            or not words.is_contiguous()
        ):
            raise RuntimeError(
                f"{TAG} dep8 context_mi_fmha: the preprocess's queries {q.dtype} {tuple(q.shape)} / scale words "
                f"{words.dtype} {tuple(words.shape)} are not the e4m3 [tokens, 128, 64] / fp32 [2] MI reads"
            )
        return MiPrepared(base=base, q=q, bmm1=words)

    def attend(self, lib: Any, params: Any, prepared: MiPrepared) -> None:
        from ..context_fuse_fmha.kernel import operand_layout_refusal

        base = prepared.base
        out = params.output
        rows = out.view(out.shape[0], -1)
        refusal = operand_layout_refusal(base.kv_pool, base.block_tables, rows)
        if refusal is not None:
            raise RuntimeError(f"{TAG} dep8 context_mi_fmha: {refusal}")
        if not rows.is_contiguous():
            raise RuntimeError(f"{TAG} dep8 context_mi_fmha: the output rows are not contiguous")
        table = (
            base.block_tables
            if base.block_tables.is_contiguous()
            else base.block_tables.contiguous()
        )
        if self.plan.num_slots and not self.kernel.split_logged:
            self.kernel.split_logged = True
            logger.info(
                f"{TAG} dep8 context_mi_fmha first split call: {self.plan.num_slots} stream-K pieces over "
                f"{self.plan.num_ctas} CTAs, merged by the merge kernel warmed at install "
                f"({self.kernel.merge_warmed} pieces); "
                f"merge compiles after the warm-up so far: {_plan.MERGE_COMPILES_AFTER_WARM}"
            )
        _plan.paged_context_fmha_multi_instance(
            prepared.q,
            base.kv_pool,
            table,
            self.cu_q,
            self.kv_lens,
            self.plan,
            prepared.bmm1.reshape(-1)[1:2],
            base.bmm2_scale.reshape(-1)[0:1],
            rows.view(self.tokens, HEADS, HEAD_DIM),
            self.kernel.workspace,
        )


class MiKernel:
    """The MI kernel choice of every global layer of a rank: the SM count and number, the reserved workspace and the
    per-length-tuple decision cache."""

    def __init__(self, sms: int, sm: int, device: torch.device) -> None:
        self.sms = sms
        self.sm = sm
        self.device = device
        self.workspace = _plan.MultiInstanceWorkspace()
        from torch.utils._python_dispatch import _disable_current_modes

        # The engine constructs the model under MetaInitMode (torch.empty -> a meta tensor with a null data_ptr). The
        # kernel's stream-K pieces and the merge address this workspace through raw pointers, so it must be device
        # memory: reserved with the dispatch modes off (as FUSE's warm_up and the A' runtime do). Reserved under the
        # mode it was a null pointer: the first served call with pieces wrote through it (an illegal address on every
        # ctx rank at the first split step), and a split
        # warm-up hit the same at install.
        with _disable_current_modes():
            self.workspace.reserve(_plan.max_slots(sms), _plan.NUM_INST, device)
        for t in (self.workspace.part_o, self.workspace.part_ml):
            if t is None or t.is_meta or t.device.type != "cuda" or t.data_ptr() == 0:
                raise RuntimeError(
                    f"{TAG} dep8 context_mi_fmha: the partial-result workspace is not device memory"
                )
        self._cache: "collections.OrderedDict[Tuple, Optional[BoundMi]]" = collections.OrderedDict()
        #: The pieces of the warm-up's split call (``warm_up``: > 0 once the merge kernel is compiled and has run).
        self.merge_warmed = 0
        #: Whether the first served split call was logged (``BoundMi.attend``: one INFO line, then a flag test only).
        self.split_logged = False
        #: A+ (ctx lever ``mi_head_split``): MI also runs a ``ctx_head_split`` owner's kept-head call and the
        #: helpers' 2-KV-head shares (``install_head_split``); counts per path and fallback reason, reported every
        #: ``APLUS_REPORT_S`` seconds.
        self.aplus = False
        self.aplus_counts: "collections.Counter[str]" = collections.Counter()
        self._aplus_first: set = set()
        self._aplus_next = 0.0
        self._kept_cache: "collections.OrderedDict[Tuple, Optional[BoundMi]]" = (
            collections.OrderedDict()
        )
        self._helper_cache: "collections.OrderedDict[Tuple, Any]" = collections.OrderedDict()

    def decide(
        self,
        q_lens: Tuple[int, ...],
        kv_lens: Tuple[int, ...],
        tokens: int,
        route_us: Callable[[], float],
    ) -> Optional[BoundMi]:
        """The bound choice for a call with these lengths, or None: outside the certified domain, or the cost model
        does not predict MI at least ``margin`` faster than ``route_us()`` (the route's own choice's term)."""
        key = (q_lens, kv_lens)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        bound = None
        if (
            in_domain(q_lens)
            and sum(q_lens) == tokens
            and all(int(kv) >= int(q) for q, kv in zip(q_lens, kv_lens))
        ):
            plan = _plan.plan_context_fmha(
                q_lens,
                kv_lens,
                num_ctas=self.sms,
                num_heads=HEADS,
                num_kv_heads=KV_HEADS,
                device=self.device,
            )
            if mi_us(plan, self.sm) <= (1.0 - CONSTANTS[self.sm].margin) * route_us():
                batch = len(q_lens)
                host = np.zeros(2 * batch + 1, dtype=np.int32)
                host[1 : batch + 1] = np.cumsum(np.asarray(q_lens, dtype=np.int64))
                host[batch + 1 :] = np.asarray(kv_lens, dtype=np.int64)
                lengths = maybe_pin_memory(torch.from_numpy(host)).to(
                    self.device, non_blocking=True
                )
                bound = BoundMi(self, tokens, plan, lengths, batch)
        self._cache[key] = bound
        while len(self._cache) > CACHE_ENTRIES:
            self._cache.popitem(last=False)
        return bound


def refusal(sm: int) -> Optional[str]:
    """Why MI cannot serve on GPU ``sm`` (None: it can)."""
    if sm not in SERVED_SMS or sm not in CONSTANTS:
        return f"the kernel is built and certified for sm{SERVED_SMS}, not sm{sm}"
    return None


def _warm_up_call(kernel: MiKernel, tokens: int, kv: int, plan: Any) -> None:
    """One MI call of ``tokens`` new rows on ``kv`` keys of zeros (K pages on even, V pages on odd pool blocks) on
    ``plan``; synchronizes the device and checks that every output row is finite."""
    device = kernel.device
    pages = -(-kv // 32)
    q = torch.zeros(tokens, HEADS, HEAD_DIM, dtype=torch.float8_e4m3fn, device=device)
    pool = torch.zeros(2 * pages, KV_HEADS, 32, HEAD_DIM, dtype=torch.float8_e4m3fn, device=device)
    blocks = torch.arange(2 * pages, dtype=torch.int32, device=device)
    table = torch.stack([blocks[0::2], blocks[1::2]]).unsqueeze(0).contiguous()
    cu_q = torch.tensor([0, tokens], dtype=torch.int32, device=device)
    kv_lens = torch.tensor([kv], dtype=torch.int32, device=device)
    words = torch.tensor([0.125, 0.125 * 1.4426950408889634], dtype=torch.float32, device=device)
    out = torch.full((tokens, HEADS, HEAD_DIM), float("nan"), dtype=torch.bfloat16, device=device)
    _plan.paged_context_fmha_multi_instance(
        q,
        pool,
        table,
        cu_q,
        kv_lens,
        plan,
        words[1:2],
        torch.ones(1, dtype=torch.float32, device=device),
        out,
        kernel.workspace,
    )
    torch.cuda.synchronize(device)
    if not bool(torch.isfinite(out).all()):
        raise RuntimeError(
            f"{TAG} dep8 context_mi_fmha: the warm-up call {tokens} @ {kv} left non-finite rows"
        )


def warm_up(kernel: MiKernel) -> None:
    """Compile and run every kernel a served MI call can launch before the first served call: one merge-free call (one
    request of 64 new tokens on 128 keys: the CuTe DSL kernel, its module load) and one split call (the first of
    ``MERGE_WARM_UP_CALLS`` whose plan has stream-K pieces: the Triton merge kernel). Sets ``kernel.merge_warmed`` to
    that call's pieces; raises when no listed call plans pieces on this grid (the merge kernel would stay cold). Runs
    with the current torch dispatch modes disabled (the engine's meta-init mode, as FUSE's warm-up)."""
    from torch.utils._python_dispatch import _disable_current_modes

    with _disable_current_modes():
        plan = _plan.plan_context_fmha(
            [64],
            [128],
            num_ctas=kernel.sms,
            num_heads=HEADS,
            num_kv_heads=KV_HEADS,
            device=kernel.device,
        )
        _warm_up_call(kernel, 64, 128, plan)
        for tokens, kv in MERGE_WARM_UP_CALLS:
            plan = _plan.plan_context_fmha(
                [tokens],
                [kv],
                num_ctas=kernel.sms,
                num_heads=HEADS,
                num_kv_heads=KV_HEADS,
                device=kernel.device,
            )
            if plan.num_slots > 0 and plan.merge_meta is not None:
                _warm_up_call(kernel, tokens, kv, plan)
                kernel.merge_warmed = plan.num_slots
                _plan.mark_merge_warm()
                return
        raise RuntimeError(
            f"{TAG} dep8 context_mi_fmha: none of the warm-up calls {MERGE_WARM_UP_CALLS} plans stream-K pieces on "
            f"{kernel.sms} CTAs: the merge kernel would first compile inside a served step"
        )


def install(attentions: list, sm: int) -> str:
    """Attach one ``MiKernel`` to every global layer's (FUSE-re-classed) context route after compiling and warming the
    kernel; returns the description the installer logs."""
    why = refusal(sm)
    if why is not None:
        raise ValueError(f"{TAG} dep8 ctx lever context_mi_fmha: {why}")
    from ..context_fuse_fmha import route as _fuse_route

    routes = [getattr(a, "_d8_ctx_fmha", None) for a in attentions]
    missing = [
        a.layer_idx
        for a, r in zip(attentions, routes)
        if not isinstance(r, _fuse_route.LayerContextFmhaFuse)
    ]
    if not attentions or missing:
        raise ValueError(
            f"{TAG} dep8 ctx lever context_mi_fmha: global layers without the FUSE "
            f"context route: {missing}"
        )
    device = torch.device("cuda", torch.cuda.current_device())
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    kernel = MiKernel(sms, sm, device)
    warm_up(kernel)
    for route in routes:
        route.mi = kernel
    logger.info_once(
        f"{TAG} dep8 context_mi_fmha armed ({len(routes)} global layers, {sms} SMs)",
        key="musespark_open.dep8.context_mi_fmha.armed",
    )
    c = CONSTANTS[sm]
    return (
        f"{len(routes)} global layers, {sms} SMs, workspace {kernel.workspace.nbytes >> 20} "
        f"MiB, merge kernel warmed "
        f"({kernel.merge_warmed} pieces); certification: "
        f"{CERTIFICATION}; MI term {c.tile_us} us/tile + {c.merge_us} us merge + {c.call_us} us, margin {c.margin}"
    )


# ------------------------------------------------------------------------------------------------ A+ (mi_head_split)
# MI on A' v1's existing call forms, with no change to A''s
# algorithm (the owner / helper split, plan and push are the sink's and runtime's, unchanged):
#   * owner: the split request keeps KV heads 0 .. K - 1 of the full 16-head pool (``Role.kept_heads``; A' v1 emits K in
#     {2, 4, ..., 14}, A+ takes the certified ``OWNER_KEPT``); MI's served build runs it with a plan
#     restricted to that request's head groups 0 .. 2K - 1 (``plan_context_fmha(kept_groups=...)``): no new compile, no
#     copy, the same workspace;
#   * helper: every received share is its own 2-KV-head compact pool ``[2 pages, 2, 32, 64]`` + ``[n, 16, 64]`` queries
#     (``head_split.runtime.helper_run``); MI runs it with the (16, 2) build, compiled and warmed at install.
# Any other form (a chunk below MIN_CHUNK, a kept K or share width outside the served set) runs FUSE as before, counted
# with its reason. Precision: class C like MI (the forms 16 / 14 / 10 / 6 / 2 are certified).

#: The owner kept-head counts A+ runs on MI: the forms certified class C (12, 10, 8, 6, 4,
#: 2). A' v1 also emits K = 14 (one share); its form failed a synthetic accuracy check, so such an
#: owner runs FUSE (counted ``owner_fuse:kept_14``) and the sink charges it the FUSE ratio
#: (``head_split.call_kept_ratio``).
OWNER_KEPT = (2, 4, 6, 8, 10, 12)
HELPER_KV_HEADS = 2


def owner_kept_mask() -> int:
    """``OWNER_KEPT`` as the plan's kept-count mask (bit K // 2; head_split_plan.owner_ratio)."""
    return sum(1 << (k // 2) for k in OWNER_KEPT)


#: Seconds between A+ engagement lines.
APLUS_REPORT_S = 60.0


def _aplus_note(kernel: MiKernel, path: str, ran_mi: bool, reason: str = "") -> None:
    """Count one A+ call (``path`` owner / helper; MI or the FUSE fallback with ``reason``) and log the first MI call of
    a path once and the counters every ``APLUS_REPORT_S`` seconds."""
    kernel.aplus_counts[f"{path}_mi" if ran_mi else f"{path}_fuse:{reason}"] += 1
    if ran_mi and path not in kernel._aplus_first:
        kernel._aplus_first.add(path)
        logger.info(f"{TAG} dep8 mi_head_split first {path} call on MI")
    now = time.monotonic()
    if now >= kernel._aplus_next:
        kernel._aplus_next = now + APLUS_REPORT_S
        c = kernel.aplus_counts
        logger.info(
            f"{TAG} dep8 mi_head_split counters: owner MI {c['owner_mi']} / FUSE "
            f"{sum(v for k, v in c.items() if k.startswith('owner_fuse'))}, helper MI {c['helper_mi']} / FUSE "
            f"{sum(v for k, v in c.items() if k.startswith('helper_fuse'))}; fallbacks "
            f"{dict((k, v) for k, v in c.items() if '_fuse:' in k)} (cumulative)"
        )


class BoundMiOwner(BoundMi):
    """MI on a ``ctx_head_split`` owner's call: the owner's push (unchanged: ``HeadSplitRuntime.owner_push``), MI on the
    kept-head plan, the helpers' O collected (``owner_collect``), the sequence FUSE's ``BoundFuse.attend`` runs."""

    name = "mi_owner"

    def __init__(
        self,
        kernel: MiKernel,
        tokens: int,
        plan: Any,
        lengths: torch.Tensor,
        batch: int,
        mma_k: int,
    ) -> None:
        super().__init__(kernel, tokens, plan, lengths, batch)
        self.mma_k = mma_k

    def attend(self, lib: Any, params: Any, prepared: MiPrepared) -> None:
        from ..head_split import runtime as _hs

        hs = _hs.ACTIVE
        call = hs.owner_call() if hs is not None else None
        if call is None:
            raise RuntimeError(
                f"{TAG} dep8 mi_head_split: an owner binding ran outside its split owner call"
            )
        role = hs.sink.role
        base = prepared.base
        table = (
            base.block_tables
            if base.block_tables.is_contiguous()
            else base.block_tables.contiguous()
        )
        hs.owner_push(
            role, call, base.kv_pool, table, prepared.q, prepared.bmm1, base.bmm2_scale, self.mma_k
        )
        super().attend(lib, params, prepared)
        out = params.output
        hs.owner_collect(role, call, out.view(out.shape[0], -1))
        _aplus_note(self.kernel, "owner", True)


def decide_owner(
    kernel: MiKernel,
    q_lens: Tuple[int, ...],
    kv_lens: Tuple[int, ...],
    tokens: int,
    index: int,
    kept: int,
    mma_k: int,
    route_us: Callable[[], float],
) -> Optional[BoundMi]:
    """A+ owner binding: MI on the kept-head plan (request ``index`` keeps KV heads 0 .. ``kept`` - 1) where MI takes
    the call unsplit (``MiKernel.decide``, cached per length tuple: the decision ``head_split.call_fuse_ratio`` priced
    the plan with), or None (FUSE then, counted with the reason)."""
    reason = ""
    if not kernel.aplus:
        return None
    if not in_domain(q_lens):
        reason = "chunk_below_min"
    elif int(kept) not in OWNER_KEPT:
        reason = f"kept_{int(kept)}"
    elif kernel.decide(q_lens, kv_lens, tokens, route_us) is None:
        reason = "cost_model"
    if reason:
        _aplus_note(kernel, "owner", False, reason)
        return None
    key = (q_lens, kv_lens, int(index), int(kept))
    bound = kernel._kept_cache.get(key)
    if bound is None:
        groups = HEADS // _plan.NUM_INST
        kept_groups = [2 * int(kept) if i == int(index) else groups for i in range(len(q_lens))]
        plan = _plan.plan_context_fmha(
            q_lens,
            kv_lens,
            num_ctas=kernel.sms,
            num_heads=HEADS,
            num_kv_heads=KV_HEADS,
            device=kernel.device,
            kept_groups=kept_groups,
        )
        batch = len(q_lens)
        host = np.zeros(2 * batch + 1, dtype=np.int32)
        host[1 : batch + 1] = np.cumsum(np.asarray(q_lens, dtype=np.int64))
        host[batch + 1 :] = np.asarray(kv_lens, dtype=np.int64)
        lengths = maybe_pin_memory(torch.from_numpy(host)).to(kernel.device, non_blocking=True)
        bound = BoundMiOwner(kernel, tokens, plan, lengths, batch, mma_k)
        kernel._kept_cache[key] = bound
        while len(kernel._kept_cache) > CACHE_ENTRIES:
            kernel._kept_cache.popitem(last=False)
    else:
        kernel._kept_cache.move_to_end(key)
    return bound


def _helper_operands(
    kernel: MiKernel, n: int, d: int
) -> Tuple[Any, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(plan, page table [1, 2, pages] (K sub-pages even, V odd, as ``helper_run``'s compact pool), cu_q, kv_lens) of a
    share of ``n`` new tokens on ``d`` cached ones, cached per (n, d)."""
    key = (int(n), int(d))
    got = kernel._helper_cache.get(key)
    if got is None:
        pages = -(-(d + n) // 32)
        plan = _plan.plan_context_fmha(
            [n],
            [d + n],
            num_ctas=kernel.sms,
            num_heads=8 * HELPER_KV_HEADS,
            num_kv_heads=HELPER_KV_HEADS,
            device=kernel.device,
        )
        bt = torch.zeros(1, 2, pages, dtype=torch.int32)
        k = torch.arange(0, 2 * pages, 2, dtype=torch.int32)
        bt[0, 0], bt[0, 1] = k, k + 1
        host = (
            bt,
            torch.tensor([0, n], dtype=torch.int32),
            torch.tensor([d + n], dtype=torch.int32),
        )
        got = (plan,) + tuple(
            maybe_pin_memory(t).to(kernel.device, non_blocking=True) for t in host
        )
        kernel._helper_cache[key] = got
        while len(kernel._helper_cache) > 4 * CACHE_ENTRIES:
            kernel._helper_cache.popitem(last=False)
    else:
        kernel._helper_cache.move_to_end(key)
    return got


def run_helper(
    kernel: MiKernel,
    q: torch.Tensor,
    pool: torch.Tensor,
    n: int,
    d: int,
    words: torch.Tensor,
    out: torch.Tensor,
) -> bool:
    """A+ helper: MI on one received 2-KV-head share (``q`` e4m3 [n, 16, 64], ``pool`` e4m3 [2 pages, 2, 32, 64],
    ``words`` fp32 {s, c, bmm2}, ``out`` BF16 [n, 1024]); False (and nothing launched) when the share is not a form A+
    serves: ``helper_run`` then runs FUSE as before."""
    reason = ""
    if not kernel.aplus:
        return False
    if n < MIN_CHUNK:
        reason = "chunk_below_min"
    elif pool.dim() != 4 or pool.shape[1] != HELPER_KV_HEADS or q.shape[1] != 8 * HELPER_KV_HEADS:
        reason = f"width_{pool.shape[1] if pool.dim() == 4 else 'x'}"
    if reason:
        _aplus_note(kernel, "helper", False, reason)
        return False
    _helper_launch(kernel, q, pool, n, d, words, out)
    _aplus_note(kernel, "helper", True)
    return True


def _helper_launch(
    kernel: MiKernel,
    q: torch.Tensor,
    pool: torch.Tensor,
    n: int,
    d: int,
    words: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """The helper-form launch ``run_helper`` and the install warm-up share."""
    plan, bt, cu_q, kv = _helper_operands(kernel, n, d)
    _plan.paged_context_fmha_multi_instance(
        q,
        pool,
        bt,
        cu_q,
        kv,
        plan,
        words[1:2],
        words[2:3],
        out.view(n, 8 * HELPER_KV_HEADS, HEAD_DIM),
        kernel.workspace,
    )


#: The warm-up's helper-form calls (new tokens, keys), the first whose plan has stream-K pieces is used: it compiles the
#: (16, 2) kernel and its Triton merge specialization (H = 16) at install.
HELPER_WARM_UP_CALLS = ((128, 4096), (256, 8192), (1024, 65536))


def warm_up_helper(kernel: MiKernel) -> dict:
    """Compile and run the A+ helper form (16 query / 2 KV heads) once, merge included, with the dispatch modes off;
    returns the compile seconds and the device bytes the compile / load took (``torch.cuda.mem_get_info``)."""
    from torch.utils._python_dispatch import _disable_current_modes

    with _disable_current_modes():
        dev = kernel.device
        torch.cuda.synchronize(dev)
        free0 = torch.cuda.mem_get_info(dev)[0]
        t0 = time.perf_counter()
        for tokens, kv in HELPER_WARM_UP_CALLS:
            plan = _plan.plan_context_fmha(
                [tokens],
                [kv],
                num_ctas=kernel.sms,
                num_heads=8 * HELPER_KV_HEADS,
                num_kv_heads=HELPER_KV_HEADS,
                device=dev,
            )
            if plan.num_slots > 0 and plan.merge_meta is not None:
                break
        else:
            raise RuntimeError(
                f"{TAG} dep8 mi_head_split: no helper warm-up call plans stream-K "
                f"pieces on {kernel.sms} CTAs"
            )
        pages = -(-kv // 32)
        q = torch.zeros(
            tokens, 8 * HELPER_KV_HEADS, HEAD_DIM, dtype=torch.float8_e4m3fn, device=dev
        )
        pool = torch.zeros(
            2 * pages, HELPER_KV_HEADS, 32, HEAD_DIM, dtype=torch.float8_e4m3fn, device=dev
        )
        words = torch.tensor(
            [0.125, 0.125 * 1.4426950408889634, 1.0], dtype=torch.float32, device=dev
        )
        out = torch.full(
            (tokens, 8 * HELPER_KV_HEADS * HEAD_DIM), float("nan"), dtype=torch.bfloat16, device=dev
        )
        # the H = 16 merge key is recorded as a warm-up key, not a served JIT
        warm, _plan._MERGE_WARM = _plan._MERGE_WARM, False
        try:
            # the served launch, not counted as a served call
            _helper_launch(kernel, q, pool, tokens, kv - tokens, words, out)
        finally:
            _plan._MERGE_WARM = warm
        torch.cuda.synchronize(dev)
        secs = time.perf_counter() - t0
        used = free0 - torch.cuda.mem_get_info(dev)[0]
        if not bool(torch.isfinite(out).all()):
            raise RuntimeError(
                f"{TAG} dep8 mi_head_split: the helper warm-up call left non-finite rows"
            )
    return {"compile_s": round(secs, 2), "device_bytes": int(used), "pieces": int(plan.num_slots)}


def install_head_split(kernel: MiKernel, runtime: Any) -> str:
    """Arm A+ on an installed MI kernel and the ``ctx_head_split`` runtime: warm the helper form, route the helpers'
    shares through ``run_helper`` (``HeadSplitRuntime.mi_helper``) and the owners' calls through ``decide_owner``
    (``LayerContextFmhaFuse.choose``). Returns the installer's description."""
    info = warm_up_helper(kernel)
    kernel.aplus = True
    runtime.mi_helper = lambda q, pool, n, d, words, out: run_helper(
        kernel, q, pool, n, d, words, out
    )
    return (
        f"A+ forms: owner = the served (128, 16) build on a kept-head plan, kept K in "
        f"{list(OWNER_KEPT)} (no compile); "
        f"helper = the ({8 * HELPER_KV_HEADS}, {HELPER_KV_HEADS}) build, compiled and warmed with its merge "
        f"({info['pieces']} pieces) in {info['compile_s']} s, {info['device_bytes'] >> 20} MiB "
        f"of device memory; other "
        f"forms run FUSE (counted with the reason)"
    )
