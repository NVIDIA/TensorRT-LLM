# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Online expert-parallel load balancing for the flat MoE chain (opt-in: ``MUSESPARK_OPEN_DEP8_ONLINE_EPLB=1``).

Static EPLB (a placement fitted offline and frozen) is not used; placement is updated online: the
placement must change during the run from that run's own routing statistics. This module starts from the built-in
order (checkpoint expert ``e`` in slot ``e``, rank ``e // E_local``), reads nothing from disk, and moves experts
between ranks while the server runs. Every decision uses routing counts of steps that already ran.

Pieces, per NVFP4 MoE layer that runs the flat chain (the two BF16-expert layers keep the built-in call):

* **Counts and remap, one kernel.** Right after the top-8, ``_remap_count`` rewrites each routed id (a checkpoint
  expert) into the slot that holds it (``table[e]``) and adds one to ``counts[e]``. Both tensors have fixed
  addresses, so the kernel is captured in CUDA graphs and every replay reads the current table. In the
  ``router_pool_overlap`` steps it runs on the router's side stream, off the critical path.
* **Update, between steps.** ``PyTorchModelEngine.forward`` calls ``Controller.before_forward`` on every rank
  before each forward. Under attention DP every rank runs every forward (empty ranks run a padding request), so
  "the n-th forward" is the same point on every rank. Every ``period`` forwards: copy the counts to the host,
  all-reduce them (MPI, one int64 array), decay the window, plan, move, and write the new table.
* **Plan.** Deterministic, the same on every rank from the same all-reduced counts: per layer, up to ``swaps``
  pairwise swaps, each between the most and the least loaded rank, picking the pair whose load difference is
  closest to half the gap. A swap is taken only if it cuts the busier rank's load by at least ``tau`` of the mean.
  Load = routed rows (prefill is compute-bound in rows; at decode the hot experts' extra 128-row tiles follow rows).
* **Move.** A swap exchanges every per-expert tensor of the two slots (weights, block scales, alphas): pack into a
  staging buffer, NCCL send / receive between the two ranks (the lower rank sends first, so a total order of swaps
  is deadlock-free), unpack in place. Every tensor keeps its address; CuTe paths that copy the alphas are told to
  refresh them. Expert math is unchanged: only which rank runs an expert changes, which regroups the combine's
  per-rank BF16 partial sums (the same numerics class as any placement).

Self-check (``MUSESPARK_OPEN_DEP8_ONLINE_EPLB_CHECK=1``): every rank's table must be equal after each update, and
every slot's per-tensor checksums must equal the checksums its expert had at load (agreed at install).

Knobs: ``MUSESPARK_OPEN_DEP8_ONLINE_EPLB_CONF`` = comma-separated ``field=value`` of ``Config``.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger

from . import dispatch as _dispatch

ENV = "MUSESPARK_OPEN_DEP8_ONLINE_EPLB"
CONF_ENV = "MUSESPARK_OPEN_DEP8_ONLINE_EPLB_CONF"
CHECK_ENV = "MUSESPARK_OPEN_DEP8_ONLINE_EPLB_CHECK"
ROLE_ENV = "MUSESPARK_OPEN_DEP8_SERVER_ROLE"
NUM_EXPERTS = 256


@dataclasses.dataclass(frozen=True)
class Config:
    period: int  # forwards between two updates
    first: int  # serving forwards before the first update
    swaps: int  # most swaps per layer per update
    cap: int  # most swaps per update over all layers
    decay: float  # the window keeps this share of its counts at each update
    tau: float  # a swap must cut the busier rank's load by this share of the mean rank load
    min_rows: float  # a layer is planned once its window holds this many routed rows
    objective: str = (
        "rows"  # rows (prefill: grouped GEMMs bound by rows) | tiles (decode: see expert_cost)
    )


DEFAULTS: Dict[str, Config] = {
    # A context step is ~0.1-0.3 s: plan every ~2-5 s.
    "ctx": Config(period=16, first=16, swaps=4, cap=240, decay=0.5, tau=0.005, min_rows=2.0e4),
    # A generation step is ~15-30 ms: plan every ~4-8 s.
    "gen": Config(
        period=256,
        first=128,
        swaps=4,
        cap=240,
        decay=0.5,
        tau=0.005,
        min_rows=2.0e4,
        objective="tiles",
    ),
}


def enabled(environ=os.environ) -> bool:
    return (environ.get(ENV) or "").strip() == "1"


def config(environ=os.environ) -> Tuple[str, Config]:
    role = (environ.get(ROLE_ENV) or "gen").strip().lower()
    base = DEFAULTS["ctx" if role == "ctx" else "gen"]
    text = (environ.get(CONF_ENV) or "").strip()
    if not text:
        return role, base
    fields = {f.name: f.type for f in dataclasses.fields(Config)}
    changes = {}
    for item in text.split(","):
        key, _, value = item.partition("=")
        key = key.strip()
        if key not in fields:
            raise ValueError(
                f"{_dispatch.TAG} dep8 online_eplb: {CONF_ENV} names {key!r}, not one of {sorted(fields)}"
            )
        kind = fields[key]
        changes[key] = (
            value.strip()
            if kind in (str, "str")
            else (int if kind in (int, "int") else float)(value)
        )
    return role, dataclasses.replace(base, **changes)


# --------------------------------------------------------------------------------------------
# the in-step kernel: remap the routed ids in place and count them
# --------------------------------------------------------------------------------------------

_KERNEL = None


def _kernel():
    global _KERNEL
    if _KERNEL is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _remap_count(
            ids_ptr, out_ptr, table_ptr, counts_ptr, n, num_experts, BLOCK: tl.constexpr
        ):
            offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = offs < n
            e = tl.load(ids_ptr + offs, mask=mask, other=0)
            ok = mask & (e >= 0) & (e < num_experts)
            slot = tl.load(table_ptr + e, mask=ok, other=0)
            tl.store(out_ptr + offs, tl.where(ok, slot, e), mask=mask)
            tl.atomic_add(counts_ptr + e, 1, mask=ok)

        _KERNEL = (_remap_count, triton)
    return _KERNEL


class LayerEplb:
    """One layer's view of the tables: ``table`` (checkpoint expert -> slot) and ``counts`` (routed rows per
    checkpoint expert since the last update), both rows of the controller's device tensors."""

    BLOCK = 1024

    def __init__(self, layer: int, table: torch.Tensor, counts: torch.Tensor) -> None:
        self.layer = int(layer)
        self.table = table
        self.counts = counts

    def ids(self, ids: torch.Tensor) -> torch.Tensor:
        """The routed ids rewritten into slots, counted. Out of place: the routing method may still hold ``ids`` in
        its memo (``_routing_memo``), which must keep the checkpoint ids."""
        if ids.dtype == torch.int32 and ids.is_contiguous() and ids.is_cuda:
            out = torch.empty_like(ids)
            n = ids.numel()
            if n:
                kernel, triton = _kernel()
                kernel[(triton.cdiv(n, self.BLOCK),)](
                    ids, out, self.table, self.counts, n, NUM_EXPERTS, BLOCK=self.BLOCK
                )
            return out
        return self._torch_ids(ids)

    def _torch_ids(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1).long()
        self.counts.index_add_(0, flat, torch.ones_like(flat, dtype=self.counts.dtype))
        return self.table.index_select(0, flat).view(ids.shape).to(ids.dtype)

    @contextlib.contextmanager
    def builtin_routing(self, routing: Any):
        """A step the chain declines to the built-in forward routes through ``routing.apply``: remap there."""
        original = routing.apply

        def apply(logits, *args, **kwargs):
            ids, scales = original(logits, *args, **kwargs)
            return self._torch_ids(ids), scales

        routing.apply = apply
        try:
            yield
        finally:
            del routing.apply


# --------------------------------------------------------------------------------------------
# the plan (host, deterministic: every rank computes it from the same all-reduced counts)
# --------------------------------------------------------------------------------------------


def plan_layer(
    load: np.ndarray, slot_of: np.ndarray, local: int, ranks: int, swaps: int, tau: float
) -> List[Tuple[int, int]]:
    """Up to ``swaps`` ``(expert on the busier rank, expert on the idler rank)`` swaps for one layer.

    ``load[e]``: the window's routed rows of checkpoint expert ``e``; ``slot_of[e]``: its slot now (updated in place
    as the swaps are chosen). Each swap pairs the busiest and the idlest rank and picks the two experts whose load
    difference is closest to half the gap; it is taken when it moves at least ``tau`` x the mean rank load.
    """
    owner = slot_of // local
    rank_load = np.bincount(owner, weights=load, minlength=ranks).astype(np.float64)
    mean = float(rank_load.mean())
    chosen: List[Tuple[int, int]] = []
    if mean <= 0:
        return chosen
    for _ in range(swaps):
        hot, cold = int(np.argmax(rank_load)), int(np.argmin(rank_load))
        gap = rank_load[hot] - rank_load[cold]
        if gap <= tau * mean:
            break
        a = np.flatnonzero(owner == hot)
        b = np.flatnonzero(owner == cold)
        diff = load[a][:, None] - load[b][None, :]
        valid = (diff >= tau * mean) & (diff < gap)
        if not valid.any():
            break
        score = np.where(valid, np.abs(diff - gap / 2.0), np.inf)
        i, j = np.unravel_index(int(np.argmin(score)), score.shape)
        ea, eb = int(a[i]), int(b[j])
        d = float(diff[i, j])
        slot_of[ea], slot_of[eb] = slot_of[eb], slot_of[ea]
        owner[ea], owner[eb] = cold, hot
        rank_load[hot] -= d
        rank_load[cold] += d
        chosen.append((ea, eb))
    return chosen


def expert_cost(rows: np.ndarray, steps: float, objective: str) -> np.ndarray:
    """What a rank pays per expert. ``rows``: the window's routed rows. ``tiles`` (decode): the expected 128-row passes
    over the expert's weights per step, ~ P(touched) + mean rows / 128 with a Poisson touch count (lambda = mean rows
    per step). On real DEP16 decode routing it beats the rows objective at low and middle load
    and ties at high load."""
    if objective != "tiles" or steps <= 0:
        return rows
    lam = rows / steps
    return (1.0 - np.exp(-lam)) + lam / 128.0


def imbalance(load: np.ndarray, slot_of: np.ndarray, local: int, ranks: int) -> float:
    """max / mean of the per-rank load (1.0 = balanced)."""
    rank_load = np.bincount(slot_of // local, weights=load, minlength=ranks)
    mean = float(rank_load.mean())
    return float(rank_load.max()) / mean if mean > 0 else 1.0


# --------------------------------------------------------------------------------------------
# the controller
# --------------------------------------------------------------------------------------------


def _per_expert_tensors(backend: Any, local: int) -> List[Tuple[str, torch.Tensor]]:
    """Every tensor of the expert leaf whose first axis is the rank's experts, in a fixed order (by name)."""
    found: Dict[str, torch.Tensor] = {}
    for name, value in (
        list(vars(backend).items())
        + list(backend.named_parameters(recurse=False))
        + list(backend.named_buffers(recurse=False))
    ):
        if (
            isinstance(value, torch.Tensor)
            and value.is_cuda
            and value.dim() >= 1
            and value.shape[0] == local
        ):
            found[name] = value
    for name in ("_parameters", "_buffers"):
        for key, value in getattr(backend, name, {}).items():
            if (
                isinstance(value, torch.Tensor)
                and value.is_cuda
                and value.dim() >= 1
                and value.shape[0] == local
            ):
                found[key] = value
    seen, out = set(), []
    for name in sorted(found):
        t = found[name]
        key = (t.data_ptr(), tuple(t.shape))
        if key in seen:
            continue
        seen.add(key)
        if not t.is_contiguous():
            raise ValueError(
                f"{_dispatch.TAG} dep8 online_eplb: {name} {tuple(t.shape)} is not contiguous"
            )
        out.append((name, t))
    return out


def _global_expert_tensors(backend: Any) -> List[str]:
    """Tensors whose first axis is the 256 experts (a global per-expert table would need permuting)."""
    names = []
    for name, value in list(vars(backend).items()) + list(backend.named_parameters(recurse=False)):
        if isinstance(value, torch.Tensor) and value.dim() >= 1 and value.shape[0] == NUM_EXPERTS:
            names.append(name)
    return sorted(set(names))


class Controller:
    """The model's online EPLB: device tables, the per-forward counter, planning and moving."""

    def __init__(
        self, shell: Any, moes: Sequence[Tuple[int, Any]], role: str, conf: Config, check: bool
    ) -> None:
        from tensorrt_llm._utils import mpi_comm

        mapping = moes[0][1].experts.mapping
        backend0 = moes[0][1].experts.backend
        self.shell = shell
        self.role = role
        self.conf = conf
        self.check = check
        self.rank = int(mapping.tp_rank)
        self.ranks = int(moes[0][1].experts.comm.ep_size)
        self.local = int(backend0.expert_size_per_partition)
        self.layers = [int(i) for i, _ in moes]
        self.moes = [m for _, m in moes]
        self.comm = mpi_comm()
        if self.comm.Get_size() != self.ranks or int(mapping.rank) != self.rank:
            raise ValueError(
                f"{_dispatch.TAG} dep8 online_eplb: MPI world {self.comm.Get_size()} / rank "
                f"{mapping.rank} is not the EP group ({self.ranks} ranks, EP rank {self.rank})"
            )
        if int(mapping.world_size) != self.ranks:
            raise ValueError(
                f"{_dispatch.TAG} dep8 online_eplb: world {mapping.world_size} != EP {self.ranks}"
            )
        self.device = backend0.w3_w1_weight.device
        n = len(self.moes)
        self.table = (
            torch.arange(NUM_EXPERTS, dtype=torch.int32, device=self.device)
            .repeat(n, 1)
            .contiguous()
        )
        self.counts = torch.zeros((n, NUM_EXPERTS), dtype=torch.int32, device=self.device)
        self.slot_of = np.tile(np.arange(NUM_EXPERTS, dtype=np.int64), (n, 1))
        self.window = np.zeros((n, NUM_EXPERTS), dtype=np.float64)
        self.window_steps = 0.0
        self.last_forwards = 0
        # The counts reach the host asynchronously: an update copies its window into pinned memory and plans on the copy
        # the previous update made (one period older, long complete), so no update waits for the step in flight. The
        # new table goes to the device from pinned memory for the same reason.
        self.host_counts = torch.zeros(
            (n, NUM_EXPERTS), dtype=torch.int32, pin_memory=prefer_pinned()
        )
        self.host_table = torch.zeros(
            (n, NUM_EXPERTS), dtype=torch.int32, pin_memory=prefer_pinned()
        )
        self.counts_event: Optional[torch.cuda.Event] = None
        self.table_event: Optional[torch.cuda.Event] = None
        self.pending_steps = 0
        # The moves ride the TP group's NCCL communicator (all EP ranks under attention DP) through TRT-LLM's
        # all-gather: a private communicator with every pair connected cost 7.9 GiB per GPU outside torch on a DEP16 gen
        # (10.86 against 2.95 GiB after load), which the KV pool then lacked (warm-up OOM at fraction
        # 0.98).
        self.mapping = mapping
        self._warm_allgather()
        for li, moe in enumerate(self.moes):
            moe._d8_eplb = LayerEplb(self.layers[li], self.table[li], self.counts[li])
        self.tensors: List[List[Tuple[str, torch.Tensor]]] = []
        self.offsets: List[int] = []
        self.expert_bytes = 0
        self.stage_out = self.stage_in = None
        self.reference = None
        self.forwards = 0
        self.serving = False
        self.next_update = conf.first
        self.updates = 0
        self.moved = 0
        logger.info(
            f"{_dispatch.TAG} dep8 online_eplb ({role}): {n} NVFP4 MoE layers ({self.layers[0]}..{self.layers[-1]}), "
            f"EP {self.ranks} x {self.local} experts, start = the built-in order (nothing read from disk); {conf}; "
            f"self-check {'on' if check else 'off'}"
        )

    def _warm_allgather(self) -> None:
        """One all-gather of a move's chunk size over the TP group now: NCCL creates the group's communicator and the
        all-gather's connections at their first use (~2 s in the GPU unit test), which would otherwise be the first
        update, after the KV cache was sized; done here, the memory profile that sizes the KV pool sees them."""
        from tensorrt_llm._torch.distributed.ops import allgather

        start = time.perf_counter()
        probe = torch.zeros(self.CHUNK, dtype=torch.uint8, device=self.device)
        got = allgather(probe, self.mapping, dim=0)
        torch.cuda.synchronize(self.device)
        del got, probe
        logger.info(
            f"{_dispatch.TAG} dep8 online_eplb: TP-group all-gather warmed ({self.ranks} ranks, "
            f"{self.CHUNK >> 20} MiB a rank) in {time.perf_counter() - start:.2f} s"
        )

    def _bind(self) -> bool:
        """Find every layer's per-expert tensors (at the first serving forward, when the load and every post-load
        step are done; again whenever a tensor moved). Returns whether anything changed."""
        tensors = [_per_expert_tensors(m.experts.backend, self.local) for m in self.moes]
        key = [[(name, t.data_ptr()) for name, t in ts] for ts in tensors]
        if self.tensors and key == [
            [(name, t.data_ptr()) for name, t in ts] for ts in self.tensors
        ]:
            return False
        names0 = [name for name, _ in tensors[0]]
        if any([name for name, _ in t] != names0 for t in tensors):
            raise ValueError(
                f"{_dispatch.TAG} dep8 online_eplb: the layers' per-expert tensors differ"
            )
        nbytes = [[t[0].numel() * t.element_size() for _, t in ts] for ts in tensors]
        if any(nb != nbytes[0] for nb in nbytes):
            raise ValueError(
                f"{_dispatch.TAG} dep8 online_eplb: the layers' per-expert sizes differ"
            )
        offsets, total = [], 0
        for name_bytes in nbytes[0]:
            offsets.append(total)
            total += (name_bytes + 255) // 256 * 256
        self.tensors, self.offsets = tensors, offsets
        if total != self.expert_bytes:
            self.expert_bytes = total
            self.stage_out = torch.empty(total, dtype=torch.uint8, device=self.device)
            self.stage_in = torch.empty(total, dtype=torch.uint8, device=self.device)
        logger.info(
            f"{_dispatch.TAG} dep8 online_eplb: per expert {total / 2**20:.2f} MiB over {len(names0)} tensors "
            + ", ".join(
                f"{name} {tuple(t.shape[1:])} {str(t.dtype).replace('torch.', '')}"
                for name, t in tensors[0]
            )
        )
        return True

    # ---------------------------------------------------------------- per forward

    def before_forward(self, engine: Any) -> None:
        if getattr(engine, "is_warmup", False):
            return
        if not self.serving:
            # Warm-up and capture forwards ran on dummy rows: their counts are discarded. The weights are final now.
            self.serving = True
            self.counts.zero_()
            self._bind()
            if self.check:
                self.reference = self._checksums_all()
            logger.info(f"{_dispatch.TAG} dep8 online_eplb: first serving forward; counting starts")
            return
        self.forwards += 1
        if self.forwards >= self.next_update:
            self.next_update = self.forwards + self.conf.period
            self.update()

    # ---------------------------------------------------------------- update

    def update(self) -> None:
        start = time.perf_counter()
        local = None
        if self.counts_event is not None:
            self.counts_event.synchronize()  # recorded one period ago: complete
            local = self.host_counts.numpy().astype(np.int64)
            steps = self.pending_steps
        self.host_counts.copy_(self.counts, non_blocking=True)
        self.counts.zero_()
        self.counts_event = torch.cuda.Event()
        self.counts_event.record()
        self.pending_steps = self.forwards - self.last_forwards
        self.last_forwards = self.forwards
        if local is None:  # the first update only starts the pipeline (every rank alike)
            return
        total = np.empty_like(local)
        from mpi4py import MPI

        self.comm.Allreduce(local, total, op=MPI.SUM)
        self.window = self.window * self.conf.decay + total
        self.window_steps = self.window_steps * self.conf.decay + steps
        swaps: List[Tuple[int, int, int]] = []
        before, after = [], []
        for li in range(len(self.moes)):
            if self.window[li].sum() < self.conf.min_rows:
                continue
            load = expert_cost(self.window[li], self.window_steps, self.conf.objective)
            before.append(imbalance(load, self.slot_of[li], self.local, self.ranks))
            room = self.conf.cap - len(swaps)
            if room > 0:
                trial = self.slot_of[li].copy()
                chosen = plan_layer(
                    load, trial, self.local, self.ranks, min(self.conf.swaps, room), self.conf.tau
                )
                swaps.extend((li, a, b) for a, b in chosen)
            after.append(imbalance(load, self._after(li, swaps), self.local, self.ranks))
        planned = time.perf_counter()
        if swaps:
            if self._bind() and self.check:
                raise RuntimeError(
                    f"{_dispatch.TAG} dep8 online_eplb: the expert tensors moved after serving began"
                )
            self._move(swaps)
            if self.table_event is not None:
                self.table_event.synchronize()  # the previous upload (an update ago) no longer reads host_table
            self.host_table.copy_(torch.from_numpy(self.slot_of.astype(np.int32)))
            self.table.copy_(self.host_table, non_blocking=True)
            self.table_event = torch.cuda.Event()
            self.table_event.record()
            self._refresh_caches({li for li, _, _ in swaps})
        self.updates += 1
        self.moved += len(swaps)
        if self.check:
            self._self_check()
        if self.rank == 0:
            b = np.array(before) if before else np.ones(1)
            a = np.array(after) if after else np.ones(1)
            logger.info(
                f"{_dispatch.TAG} dep8 online_eplb ({self.role}) update {self.updates} at forward {self.forwards}: "
                f"{int(total.sum())} routed rows since the last, {len(before)} layers planned, {len(swaps)} swaps in "
                f"{getattr(self, 'rounds', 0) if swaps else 0} rounds "
                f"({len(swaps) * 2 * self.expert_bytes / 2**30:.2f} GiB moved over all ranks; {self.moved} so far); "
                f"max/mean rank {self.conf.objective} mean {b.mean():.3f} -> {a.mean():.3f}, worst "
                f"{b.max():.3f} -> {a.max():.3f}; "
                f"plan {1e3 * (planned - start):.1f} ms, total {1e3 * (time.perf_counter() - start):.1f} ms"
            )

    def _after(self, li: int, swaps: Sequence[Tuple[int, int, int]]) -> np.ndarray:
        slot_of = self.slot_of[li].copy()
        for lj, a, b in swaps:
            if lj == li:
                slot_of[a], slot_of[b] = slot_of[b], slot_of[a]
        return slot_of

    #: bytes a rank contributes to one all-gather of a round (the gathered buffer is ranks x this)
    CHUNK = 4 << 20

    def _move(self, swaps: Sequence[Tuple[int, int, int]]) -> None:
        """Every swap, the same on every rank. Swaps go in rounds where a rank takes part in at most one swap; a swap's
        round is after every earlier swap of either of its ranks (so a slot's swaps keep their order). In a round every
        rank packs the expert it gives away, the round's chunked all-gathers over the TP group carry every packed expert
        to every rank, and each rank unpacks its peer's part into the slot it gave away."""
        from tensorrt_llm._torch.distributed.ops import allgather

        last = [-1] * self.ranks
        rounds: List[List[Tuple[int, int, int]]] = []
        for li, a, b in swaps:
            ra, rb = int(self.slot_of[li][a]) // self.local, int(self.slot_of[li][b]) // self.local
            r = max(last[ra], last[rb]) + 1
            last[ra] = last[rb] = r
            while len(rounds) <= r:
                rounds.append([])
            rounds[r].append((li, a, b))
            # the plan's slots after this swap (the rounds read the slots in swap order below)
            self.slot_of[li][a], self.slot_of[li][b] = self.slot_of[li][b], self.slot_of[li][a]
        # undo, then replay round by round (a swap's slots are read when its round runs)
        for li, a, b in reversed(swaps):
            self.slot_of[li][a], self.slot_of[li][b] = self.slot_of[li][b], self.slot_of[li][a]
        for items in rounds:
            mine = None
            for li, a, b in items:
                sa, sb = int(self.slot_of[li][a]), int(self.slot_of[li][b])
                ra, rb = sa // self.local, sb // self.local
                if self.rank in (ra, rb):
                    mine = (li, sa if self.rank == ra else sb, rb if self.rank == ra else ra)
            if mine is not None:
                self._pack(mine[0], mine[1] - self.rank * self.local)
            for start in range(0, self.expert_bytes, self.CHUNK):
                end = min(start + self.CHUNK, self.expert_bytes)
                got = allgather(self.stage_out[start:end], self.mapping, dim=0)
                if mine is not None:
                    peer = mine[2]
                    self.stage_in[start:end].copy_(
                        got[peer * (end - start) : (peer + 1) * (end - start)]
                    )
            if mine is not None:
                self._unpack(mine[0], mine[1] - self.rank * self.local)
            for li, a, b in items:
                self.slot_of[li][a], self.slot_of[li][b] = self.slot_of[li][b], self.slot_of[li][a]
        self.rounds = len(rounds)

    def _views(self, stage: torch.Tensor, li: int, index: int):
        for (name, t), off in zip(self.tensors[li], self.offsets):
            row = t[index]
            nb = row.numel() * row.element_size()
            yield row, stage[off : off + nb].view(row.dtype).view(row.shape)

    def _pack(self, li: int, index: int) -> None:
        for row, staged in self._views(self.stage_out, li, index):
            staged.copy_(row)

    def _unpack(self, li: int, index: int) -> None:
        for row, staged in self._views(self.stage_in, li, index):
            row.copy_(staged)

    def _refresh_caches(self, layers: set) -> None:
        """CuTe expert paths keep fp32 copies of the alphas, refreshed on a host check that an in-place copy of an
        inference tensor does not trip: drop their keys so the next eager call copies again (a captured copy
        already re-reads the alphas at every replay)."""
        for li in layers:
            moe = self.moes[li]
            holders = [getattr(moe, "_d8_cute", None)]
            for proto in getattr(getattr(moe.experts, "comm", None), "_d8_protocols", ()) or ():
                holders.append(getattr(proto, "cute_fc1", None))
            for holder in holders:
                if holder is None:
                    continue
                if hasattr(holder, "_key"):
                    holder._key = None
                for item in holder if isinstance(holder, (list, tuple)) else ():
                    if hasattr(item, "_key"):
                        item._key = None
                per_layer = getattr(holder, "layers", None)
                if (
                    isinstance(per_layer, dict)
                    and self.layers[li] in per_layer
                    and hasattr(per_layer[self.layers[li]], "_key")
                ):
                    per_layer[self.layers[li]]._key = None

    # ---------------------------------------------------------------- self-check

    def _checksums_local(self) -> np.ndarray:
        """[layers, local experts, tensors] int64 sums of each slot's tensors read as int32 words."""
        out = np.zeros((len(self.moes), self.local, len(self.tensors[0])), dtype=np.int64)
        for li, ts in enumerate(self.tensors):
            for k, (_, t) in enumerate(ts):
                words = t.reshape(self.local, -1).view(torch.uint8)
                if words.shape[1] % 4 == 0:
                    words = words.view(torch.int32)
                out[li, :, k] = words.sum(dim=1, dtype=torch.int64).cpu().numpy()
        return out

    def _checksums_all(self) -> np.ndarray:
        """[layers, 256, tensors]: slot order, gathered from every rank."""
        parts = self.comm.allgather(self._checksums_local())
        return np.concatenate(parts, axis=1)

    def _self_check(self) -> None:
        tables = self.comm.allgather(self.slot_of.tobytes())
        if any(t != tables[0] for t in tables):
            raise RuntimeError(
                f"{_dispatch.TAG} dep8 online_eplb self-check: the ranks' tables differ"
            )
        device = self.table.cpu().numpy().astype(np.int64)
        if not np.array_equal(device, self.slot_of):
            raise RuntimeError(
                f"{_dispatch.TAG} dep8 online_eplb self-check: the device table is stale"
            )
        now = self._checksums_all()
        expected = np.empty_like(now)
        for li in range(len(self.moes)):
            # slot s now holds the expert e with slot_of[e] == s, whose reference sums are at slot e (built-in order).
            expected[li, self.slot_of[li]] = self.reference[li]
        bad = np.argwhere((now != expected).any(axis=2))
        if bad.size:
            raise RuntimeError(
                f"{_dispatch.TAG} dep8 online_eplb self-check: {len(bad)} slots hold other bytes "
                f"than their expert's, e.g. (layer row, slot) {bad[:4].tolist()}"
            )
        if self.rank == 0:
            logger.info(
                f"{_dispatch.TAG} dep8 online_eplb self-check PASS after update {self.updates}: tables equal "
                f"on {self.ranks} ranks, every slot of {len(self.moes)} layers holds its expert's bytes"
            )


# --------------------------------------------------------------------------------------------
# install
# --------------------------------------------------------------------------------------------


def _controller_of(model: Any) -> Optional[Controller]:
    """The controller of the engine's model (also through a compile / module wrapper); the drafter engine has none."""
    for _ in range(3):
        if model is None:
            return None
        ctrl = getattr(model, "_d8_oeplb_ctrl", None)
        if ctrl is not None:
            return ctrl
        model = getattr(model, "_orig_mod", None) or getattr(model, "module", None)
    return None


def _install_engine_hook() -> None:
    from tensorrt_llm._torch.pyexecutor import model_engine as _me

    cls = _me.PyTorchModelEngine
    if getattr(cls.forward, "_d8_online_eplb", False):
        return
    original = cls.forward

    def forward(self, *args, **kwargs):
        ctrl = _controller_of(getattr(self, "model", None))
        if ctrl is not None:
            ctrl.before_forward(self)
        return original(self, *args, **kwargs)

    forward._d8_online_eplb = True
    forward._d8_original = original
    cls.forward = forward


def install(shell: Any) -> Optional[Controller]:
    """Install online EPLB on a shell whose weights are final (idempotent; off unless ``ENV`` is 1).

    Raises:
        ValueError: agreed over the TP group, when the shell loaded a static placement, no layer runs the flat chain,
            or the expert leaf has a per-expert table over all 256 experts (it would need permuting).
    """
    if not enabled():
        return None
    existing = getattr(shell, "_d8_oeplb_ctrl", None)
    if existing is not None:
        return existing
    from .layers import _flat_moes
    from .weights import _mapping

    role, conf = config()
    mapping = _mapping(shell)

    def check():
        if getattr(shell, "_d8_placement_applied", None) is not None:
            raise ValueError(
                "online EPLB starts from the built-in order; this shell loaded a static placement"
            )
        moes = _flat_moes(shell.llm.model, "online_eplb")
        for index, moe in moes:
            be = moe.experts.backend
            if int(be.num_slots) != NUM_EXPERTS:
                raise ValueError(
                    f"layer {index}: {be.num_slots} slots (EPLB repeats), not {NUM_EXPERTS}"
                )
            if int(be.slot_start) != int(moe.experts.mapping.tp_rank) * int(
                be.expert_size_per_partition
            ):
                raise ValueError(f"layer {index}: slot window starts at {be.slot_start}")
            glob = _global_expert_tensors(be)
            if glob:
                raise ValueError(
                    f"layer {index}: per-expert tensors over all {NUM_EXPERTS} experts {glob}"
                )
        return moes

    moes = _dispatch.agreed_install(mapping, check)
    ctrl = Controller(
        shell, moes, role, conf, check=(os.environ.get(CHECK_ENV) or "").strip() == "1"
    )
    shell._d8_oeplb_ctrl = ctrl
    _install_engine_hook()
    return ctrl
