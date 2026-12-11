# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SPEC_BOOKKEEP (MiniMax-M3.1 decode tail, family op): two pieces of the speculative worker's per-step integer
bookkeeping as one CUDA C++ launch each, bit for bit the in-tree lines.

Ops (``csrc/m31/specBookkeepOp.cpp``; kernels
``csrc/m31/specBookkeepSm107.cu``):

* ``minimax_m31_force_vec``: the fractional forced acceptance (``TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS``, the
  benchmark knob) of ``SpecWorkerBase._apply_force_accepted_tokens``: one counter bump, then every generation
  request's count from the fixed-seed pool (the in-tree draw's ~11 launches; the targets' Triton TAIL_FORCEVEC
  kernel, which the no-Triton-served rule keeps off, as CUDA C++).
* ``minimax_m31_ctx_len_refresh``: ``DFlashWorker.prepare_1st_drafter_inputs``' stored-context length refresh
  (``ctx_len[slots] = where(stored[slots], position_ids[first_input].long().clamp(max=max_ctx), ctx_len[slots])``,
  9 launches).
* ``minimax_m31_kv_rewind_apply`` (KV_REWIND_APPLY): ``DFlashWorker._apply_kv_rewind_after_draft``'s deferred
  KV-length rewind (``kv_lens[nc:bs] -= amount`` then ``clamp_(min=0)``, 2 launches). Optional: a build without it
  keeps the stock lines (``make_kv_rewind_apply`` returns None).

Each op is an ``OpWrapper`` (``M31ForceVec``, ``M31CtxLenRefresh``, ``M31KvRewindApply``) with ``CELLS`` and a runnable
``reference``; :func:`build` decides at load which of them this installation's family library carries (a frozen
handle). Nothing here prints except the one availability line.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm.logger import logger


@dataclass(frozen=True)
class SpecBookkeepHandle:
    """What this installation's family library carries, decided once at load (:func:`build`)."""

    force_vec: bool
    ctx_len_refresh: bool
    kv_rewind_apply: bool
    why: str


@functools.lru_cache(maxsize=None)
def build() -> SpecBookkeepHandle:
    """Load-time check of the family library's bookkeeping ops (one line logged); the result never changes."""
    try:
        lib = family_ops()
        have = {
            name: hasattr(lib, f"minimax_m31_{name}")
            for name in ("force_vec", "ctx_len_refresh", "kv_rewind_apply")
        }
        why = "family library"
    except (ValueError, RuntimeError, OSError) as err:  # no family library: the in-tree lines run
        have = dict(force_vec=False, ctx_len_refresh=False, kv_rewind_apply=False)
        why = f"{type(err).__name__}: {err}"
    handle = SpecBookkeepHandle(why=why, **have)
    logger.info(f"[M3.1] SPEC_BOOKKEEP ops {handle}")
    return handle


def available() -> bool:
    """Whether the force-vec and context-length ops are both built (the handle decided at load)."""
    h = build()
    return h.force_vec and h.ctx_len_refresh


def why() -> str:
    return build().why


class M31ForceVec(OpWrapper):
    """Bump ``counter[0]`` by one, then for each of the ``batch`` requests ``b`` write ``min(base_total + (pool[(c *
    counter_stride + b * slot_stride) & pool_mask] < frac), max_total)`` into ``out[b]`` (int32), ``c`` the bumped
    counter (wrapping int64 arithmetic): the fractional forced acceptance of
    ``SpecWorkerBase._apply_force_accepted_tokens`` in one launch. Returns ``out``. ``use_pdl`` only sets the launch
    attribute."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="one request (the c1 decode)",
            spec=dict(batch=1, base=2, max_total=4, frac=0.5, counter=7),
        ),
        Cell(
            why="64 requests, the DEP decode cap per rank",
            spec=dict(batch=64, base=1, max_total=4, frac=0.3, counter=0),
        ),
        Cell(
            why="base at the maximum (every count clamps) and a counter near 2^63 (the index wraps)",
            spec=dict(batch=33, base=4, max_total=4, frac=0.9, counter=(1 << 63) - 2),
        ),
    )

    def __call__(
        self,
        pool,
        counter,
        out,
        batch,
        base_total,
        max_total,
        frac,
        counter_stride,
        slot_stride,
        pool_mask,
        use_pdl,
    ):
        family_ops().minimax_m31_force_vec(
            pool,
            counter,
            out,
            int(batch),
            int(base_total),
            int(max_total),
            float(frac),
            int(counter_stride),
            int(slot_stride),
            int(pool_mask),
            bool(use_pdl),
        )
        return out

    def reference(
        self,
        pool,
        counter,
        out,
        batch,
        base_total,
        max_total,
        frac,
        counter_stride,
        slot_stride,
        pool_mask,
        use_pdl,
    ):
        """(the bumped counter, the ``batch`` counts) as new tensors; ``out`` and ``counter`` are not written."""
        mask = (1 << 64) - 1
        c = (int(counter[0]) + 1) & mask
        idx = [
            ((c * counter_stride + b * slot_stride) & mask) & pool_mask for b in range(int(batch))
        ]
        r = pool.cpu()[torch.tensor(idx, dtype=torch.int64)]
        counts = torch.clamp(base_total + (r < frac).to(torch.int32), max=max_total).to(torch.int32)
        bumped = torch.tensor([c - (1 << 64) if c >= (1 << 63) else c], dtype=torch.int64)
        return bumped, counts


class M31CtxLenRefresh(OpWrapper):
    """``ctx_len[slots] = where(stored[slots], position_ids[first].long().clamp(max=max_ctx), ctx_len[slots])`` in
    place, ``first = num_ctx_tokens + tokens_per_req * arange(num_gens)`` (``DFlashWorker.prepare_1st_drafter_inputs``'
    stored-context length refresh, 9 launches in-tree). A negative slot counts from the end, a slot outside
    ``[-S, S)`` is skipped, and of several requests naming one slot the last one wins (the in-tree loop order).
    ``slots`` / ``position_ids`` are int32 or int64; ``ctx_len`` int64, ``stored`` bool. Returns ``ctx_len``."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="one request, int32 slots and positions",
            spec=dict(n=1, dup=False, slots=torch.int32, pos=torch.int32),
        ),
        Cell(
            why="33 requests on unique slots, int64 / int64 (the served dtypes)",
            spec=dict(n=33, dup=False, slots=torch.int64, pos=torch.int64),
        ),
        Cell(
            why="300 requests with duplicated, negative and out-of-range slots: last request wins, skipped slots",
            spec=dict(n=300, dup=True, slots=torch.int32, pos=torch.int64),
        ),
    )

    def __call__(
        self,
        ctx_len,
        stored,
        slots,
        position_ids,
        num_gens,
        num_ctx_tokens,
        tokens_per_req,
        max_ctx,
        use_pdl,
    ):
        family_ops().minimax_m31_ctx_len_refresh(
            ctx_len,
            stored,
            slots,
            position_ids,
            int(num_gens),
            int(num_ctx_tokens),
            int(tokens_per_req),
            int(max_ctx),
            bool(use_pdl),
        )
        return ctx_len

    def reference(
        self,
        ctx_len,
        stored,
        slots,
        position_ids,
        num_gens,
        num_ctx_tokens,
        tokens_per_req,
        max_ctx,
        use_pdl,
    ):
        """The refreshed lengths as a new CPU tensor (``ctx_len`` is not written): the in-tree lines, a request
        loop."""
        out = ctx_len.cpu().clone()
        st, sl, pos = stored.cpu(), slots.cpu(), position_ids.cpu()
        num_slots = out.numel()
        for g in range(int(num_gens)):
            s = int(sl[g])
            s = s + num_slots if s < 0 else s
            if 0 <= s < num_slots and bool(st[s]):
                out[s] = min(int(pos[num_ctx_tokens + tokens_per_req * g]), max_ctx)
        return out


class M31KvRewindApply(OpWrapper):
    """``kv_lens -= amount`` then ``kv_lens.clamp_(min=0)`` in place (``DFlashWorker._apply_kv_rewind_after_draft``'s
    deferred KV-length rewind, 2 launches in-tree): int32 / int64 lengths and amounts, 1..1024 rows, the subtraction
    wrapping in the lengths' type. Returns ``kv_lens``."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(why="one row, int32 / int32", spec=dict(n=1, kv=torch.int32, amount=torch.int32)),
        Cell(
            why="10 rows, int64 lengths and int32 amounts (the served form)",
            spec=dict(n=10, kv=torch.int64, amount=torch.int32),
        ),
        Cell(
            why="int32 lengths, int64 amounts at the type limits: the sub wraps, then clamps",
            spec=dict(n=12, kv=torch.int32, amount=torch.int64),
        ),
    )

    def __call__(self, kv_lens, amount, use_pdl):
        family_ops().minimax_m31_kv_rewind_apply(kv_lens, amount, bool(use_pdl))
        return kv_lens

    def reference(self, kv_lens, amount, use_pdl):
        """The rewound lengths as a new tensor: the stock lines on a copy."""
        out = kv_lens.clone()
        out -= amount
        return out.clamp_(min=0)


m31_force_vec = M31ForceVec()
m31_ctx_len_refresh = M31CtxLenRefresh()
m31_kv_rewind_apply = M31KvRewindApply()


def force_vec(
    pool,
    counter,
    out,
    batch,
    base_total,
    max_total,
    frac,
    counter_stride,
    slot_stride,
    pool_mask,
    use_pdl,
) -> torch.Tensor:
    """:class:`M31ForceVec` (kept name for the worker adapter below)."""
    return m31_force_vec(
        pool,
        counter,
        out,
        batch,
        base_total,
        max_total,
        frac,
        counter_stride,
        slot_stride,
        pool_mask,
        use_pdl,
    )


def ctx_len_refresh(
    ctx_len, stored, slots, position_ids, num_gens, num_ctx_tokens, tokens_per_req, max_ctx, use_pdl
) -> None:
    """:class:`M31CtxLenRefresh` (kept name for the drafter-inputs op and the worker adapter below)."""
    m31_ctx_len_refresh(
        ctx_len,
        stored,
        slots,
        position_ids,
        num_gens,
        num_ctx_tokens,
        tokens_per_req,
        max_ctx,
        use_pdl,
    )


# MV2-EXCEPTION(op): the rest of this module adapts the verified ops above to the speculative worker's hook interface
# (DFlashWorker.enable_fused_ctx_len_refresh / enable_kv_rewind_apply / _apply_force_accepted_tokens). The worker, not a
# Target, owns these call sites, so the operand check that picks the op or the worker's stock lines lives here; the
# computation is the verified op.


def ctx_len_refresh_takes(
    ctx_len, ctx_stored, slots, position_ids, num_ctx_tokens, tokens_per_req, num_gens
) -> bool:
    """Whether the one-launch refresh takes these operands (contiguous int64 lengths, bool flags, 1-D int32 / int64
    slots and positions covering every first input)."""
    num_gens = int(num_gens)
    return (
        num_gens >= 1
        and isinstance(position_ids, torch.Tensor)
        and position_ids.dim() == 1
        and position_ids.is_contiguous()
        and position_ids.dtype in (torch.int32, torch.int64)
        and position_ids.numel() > int(num_ctx_tokens) + int(tokens_per_req) * (num_gens - 1)
        and slots.dim() == 1
        and slots.is_contiguous()
        and slots.dtype in (torch.int32, torch.int64)
        and slots.numel() >= num_gens
        and ctx_len.dtype == torch.int64
        and ctx_len.is_contiguous()
        and ctx_stored.dtype == torch.bool
        and ctx_stored.is_contiguous()
        and ctx_stored.numel() == ctx_len.numel()
    )


def make_ctx_len_refresh(tag: str, rank: int, use_pdl: bool):
    """The ``DFlashWorker.enable_fused_ctx_len_refresh`` hook: the one-launch refresh for the operands it takes
    (contiguous int64 lengths, bool flags, 1-D int32 / int64 slots and positions), else False (the stock lines run).
    Shapes and dtypes decide, so every TP rank agrees."""
    logged = []

    def refresh(
        ctx_len, ctx_stored, slots, position_ids, num_ctx_tokens, tokens_per_req, max_ctx, num_gens
    ) -> bool:
        num_gens = int(num_gens)
        if not ctx_len_refresh_takes(
            ctx_len, ctx_stored, slots, position_ids, num_ctx_tokens, tokens_per_req, num_gens
        ):
            return False
        ctx_len_refresh(
            ctx_len,
            ctx_stored,
            slots,
            position_ids,
            num_gens,
            int(num_ctx_tokens),
            int(tokens_per_req),
            int(max_ctx),
            use_pdl,
        )
        if not logged:
            logged.append(True)
            logger.info(
                f"[M3 dispatch] {tag} CTXLEN_FUSE taken: stored-context length refresh in one launch on rank {rank}"
            )
        return True

    return refresh


def make_kv_rewind_apply(tag: str, rank: int, use_pdl: bool):
    """The ``DFlashWorker.enable_kv_rewind_apply`` hook (KV_REWIND_APPLY): ``apply(kv_lens, amount)`` runs
    ``kv_lens -= amount; kv_lens.clamp_(min=0)`` as one ``minimax_m31_kv_rewind_apply`` launch and returns True for the
    operands it takes (a unit-stride int32 / int64 view, a contiguous int32 / int64 amount of the same length, 1..1024
    rows), else False (the stock lines run); None when the build lacks the op. Shapes and dtypes decide."""
    if not build().kv_rewind_apply:
        return None
    logged = []
    ints = (torch.int32, torch.int64)

    def apply(kv_lens: torch.Tensor, amount: torch.Tensor) -> bool:
        if not (
            isinstance(amount, torch.Tensor)
            and kv_lens.dim() == 1
            and amount.dim() == 1
            and kv_lens.dtype in ints
            and amount.dtype in ints
            and (kv_lens.stride(0) == 1 or kv_lens.numel() == 1)
            and amount.is_contiguous()
            and 1 <= amount.numel() == kv_lens.numel() <= 1024
            and amount.device == kv_lens.device
        ):
            return False
        m31_kv_rewind_apply(
            kv_lens if kv_lens.stride(0) == 1 else kv_lens.as_strided((1,), (1,)),
            amount,
            use_pdl,
        )
        if not logged:
            logged.append(True)
            logger.info(
                f"[M3 dispatch] {tag} KV_REWIND_APPLY taken: post-draft KV-length rewind in one launch on rank {rank}"
            )
        return True

    return apply


class ForceVecCudaMixin:
    """FORCEVEC_CUDA for a DSpark worker without its own forced-acceptance override: the in-tree fractional forced
    acceptance (``SpecWorkerBase._apply_force_accepted_tokens``) as one ``minimax_m31_force_vec`` launch where it
    reproduces the in-tree draw path (fractional part > 0, base count below the maximum, a decode step, not the
    warmup), else the in-tree lines. The target arms it once outside capture (``arm_force_vec_cuda``)."""

    _fvc_armed = False
    _fvc_tag = "?"
    _fvc_logged_mixin = False

    def arm_force_vec_cuda(self, device, enabled: bool, tag: str) -> bool:
        force = getattr(self, "force_num_accepted_tokens", 0.0)
        self._fvc_tag = tag
        self._fvc_armed = bool(enabled and force - int(force) > 0.0 and available())
        if self._fvc_armed:
            self._ensure_force_accept_rng_state(device)
        return self._fvc_armed

    def _apply_force_accepted_tokens(
        self, num_accepted_tokens, num_contexts, runtime_draft_len: int, spec_metadata=None
    ):
        if self._fvc_armed and self.force_num_accepted_tokens != 0.0:
            done = self._fvc_mixin_draw(
                num_accepted_tokens, num_contexts, runtime_draft_len, spec_metadata
            )
            if done is not None:
                return done
        return super()._apply_force_accepted_tokens(
            num_accepted_tokens, num_contexts, runtime_draft_len, spec_metadata=spec_metadata
        )

    def _fvc_mixin_draw(
        self, num_accepted_tokens, num_contexts, runtime_draft_len: int, spec_metadata
    ):
        from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
        from tensorrt_llm._torch.speculative.interface import (
            _FORCE_ACCEPT_RNG_COUNTER_STRIDE,
            _FORCE_ACCEPT_RNG_POOL_SIZE,
            _FORCE_ACCEPT_RNG_SLOT_STRIDE,
        )

        if spec_metadata is not None and (
            spec_metadata.is_cuda_graph and not torch.cuda.is_current_stream_capturing()
        ):
            return None  # the warmup: the in-tree method returns unchanged counts
        force = self.force_num_accepted_tokens
        int_part = int(force)
        frac = force - int_part
        max_total = runtime_draft_len + 1
        base_total = min(int_part + 1, max_total)
        if not (frac > 0.0 and base_total < max_total):
            return None
        pool = getattr(self, "_force_accept_rng_pool", None)
        counter = getattr(self, "_force_accept_rng_counter", None)
        if (
            pool is None
            or counter is None
            or pool.dtype != torch.float32
            or counter.dtype != torch.int64
        ):
            return None
        num_gens = num_accepted_tokens.shape[0] - num_contexts
        if (
            num_accepted_tokens.dim() != 1
            or num_accepted_tokens.dtype != torch.int32
            or not num_accepted_tokens.is_contiguous()
            or not 1 <= num_gens <= 64
        ):
            return None
        force_vec(
            pool,
            counter,
            num_accepted_tokens[num_contexts:],
            num_gens,
            base_total,
            max_total,
            float(frac),
            _FORCE_ACCEPT_RNG_COUNTER_STRIDE,
            _FORCE_ACCEPT_RNG_SLOT_STRIDE,
            _FORCE_ACCEPT_RNG_POOL_SIZE - 1,
            get_env_enable_pdl(),
        )
        if not self._fvc_logged_mixin:
            self._fvc_logged_mixin = True
            logger.info(
                f"[M3 dispatch] {self._fvc_tag} FORCEVEC_CUDA taken: forced accepted counts in one CUDA launch "
                f"({num_gens} requests) on rank {getattr(getattr(self, 'mapping', None), 'tp_rank', None)}"
            )
        return num_accepted_tokens
