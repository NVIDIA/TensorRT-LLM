# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decoder-tail batching across the context passes of an attention-DP context server.

With bounded decoder replay, the layers from the replay boundary run only on the final window of
each prompt that ends in a pass, and every attention-DP rank runs them at the largest rank's rows.
They stream every local expert's weights once per pass whatever the rows, and a pass in which no
rank has final-window rows skips them. While every rank has at least one token budget of context
work queued beyond the pass, a pass whose final windows all fit the policy's ``max_rows``
(``CtxDecoderHoldPolicy``, which the model may declare in its ``RuntimeHooks``) holds them to the
next pass: each finishing chunk is cut back to the start of its final window (in chunk units), or
its request is held whole; the freed budget goes to the next requests, no rank has decoder rows,
and the held windows run with the next pass's own. A request is held at most ``max_times`` passes,
and requests that need every context row are never held. Every rank plans its batch without
allocating, and one small all-gather per pass gives all ranks the same decision. Scheduling only:
no output length is read.

Under forced chunking (branch snapshots), a hold the policy allows cuts in chunk units and moves no
expected snapshot point to a later pass: snapshot points end the same chunks as without holds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Sequence

from tensorrt_llm.logger import logger

from ..ced_replay import requires_full_decoder_prefill
from ..runtime_hooks import CtxDecoderHoldPolicy, runtime_hooks_of

if TYPE_CHECKING:
    from .scheduler_v2 import KVCacheV2Scheduler

# The engine's bounds, for a model that declares none.
DEFAULT_POLICY = CtxDecoderHoldPolicy()


def window_rows(pos: int, chunk: int, prompt_len: int, window: int) -> int:
    """Decoder rows of the chunk ``[pos, pos + chunk)``: its overlap with the final ``window``
    prompt positions."""
    return max(0, pos + chunk - max(pos, prompt_len - window))


def hold_chunk(pos: int, chunk: int, prompt_len: int, window: int, unit: int) -> int:
    """The chunk that keeps this pass out of the final window: cut back to the window start in
    chunk units, or 0 (hold the request whole) when less than a unit is left before it."""
    if window_rows(pos, chunk, prompt_len, window) == 0:
        return chunk
    room = prompt_len - window - pos
    cut = room // unit * unit if room > 0 else 0
    return min(cut, chunk) if cut >= unit else 0


def holdable(req, max_times: int = 1) -> bool:
    """A request is held at most ``max_times`` passes, and never one that needs every context row or
    a remote tail."""
    return (
        req.py_ctx_decoder_holds < max_times
        and not requires_full_decoder_prefill(req)
        and req.py_csa2_remote_tail_mode is None
    )


def forced_hold_keeps_snapshots(req, pos: int, chunk: int, window: int, unit: int) -> bool:
    """Under forced chunking, whether holding the chunk ``[pos, pos + chunk)`` keeps every expected
    snapshot point a chunk end (none inside ``[cut, prompt end)``, no in-step snapshot)."""
    if isinstance(getattr(req, "py_midchunk_snapshot_alignment", None), int):
        return False
    prompt_len = int(req.prompt_len)
    cut = pos + hold_chunk(pos, chunk, prompt_len, window, unit)
    return not any(cut < int(point) < prompt_len for point in (req.expect_snapshot_points or ()))


@dataclass
class ContextPassPlan:
    """This rank's context phase: its final-window rows, those it may hold, and the context tokens
    queued beyond the pass."""

    rows: int = 0
    holdable_rows: int = 0
    backlog: int = 0


def hold_pass(
    gathered: Sequence[Sequence[int]],
    min_backlog: int,
    max_rows: int = DEFAULT_POLICY.max_rows,
) -> bool:
    """Every rank's decision from the gathered ``(active, rows, holdable rows, backlog, ...)``."""
    rows = [int(row[1]) for row in gathered]
    return (
        all(int(row[0]) == 1 for row in gathered)
        and 0 < max(rows) <= max_rows
        and all(int(row[2]) == int(row[1]) for row in gathered)
        and all(int(row[3]) >= min_backlog for row in gathered)
    )


class CtxDecoderBatcher:
    """Per-executor state, used on the executor thread around ``schedule_request``. It serves a
    context server: the first pass in which a rank holds a request that is not context-only, or
    cannot hold at all, retires it on every rank."""

    def __init__(
        self,
        executor,
        scheduler: "KVCacheV2Scheduler",
        window: int,
        policy: CtxDecoderHoldPolicy = DEFAULT_POLICY,
    ):
        self.executor = executor
        self.scheduler = scheduler
        self.window = window
        self.policy = policy
        self.retired = False
        scheduler.set_ctx_decoder_policy(policy)

    def before_schedule(self, active_requests, inflight_ids) -> None:
        if self.retired:
            return
        # Holds empty a pass only when no chunk keeps decoder rows outside its final window.
        active = self.executor.model_engine.replays_final_windows_only()
        plan = (
            self.scheduler.plan_context_pass(active_requests, inflight_ids, self.window)
            if active
            else ContextPassPlan()
        )
        context_only = all(
            req.is_context_only_request for req in active_requests if not req.is_dummy
        )
        gathered = self.executor.dist.tp_allgather_int64(
            [int(active), plan.rows, plan.holdable_rows, plan.backlog, int(context_only)]
        ).tolist()
        if not all(int(row[4]) for row in gathered):
            self.retired = True
            logger.info("Context decoder-tail batching off: this server runs generation requests")
            return
        if not all(int(row[0]) for row in gathered):
            # The captured prefill graphs stay until the executor releases its resources.
            self.retired = True
            logger.info(
                "Context decoder-tail batching off: a prefill CUDA graph replays every chunk's "
                "decoder rows"
            )
            return
        hold = hold_pass(gathered, self.scheduler.max_num_tokens or 0, self.policy.max_rows)
        self.scheduler.set_ctx_decoder_hold(self.window if hold else 0)

    def after_schedule(self) -> None:
        self.scheduler.set_ctx_decoder_hold(0)


def install_ctx_decoder_batch(executor) -> Optional[CtxDecoderBatcher]:
    """Attach a batcher to a disaggregated attention-DP executor whose model replays its decoder
    over final windows and whose scheduler chunks context requests."""
    from ..engine.runners.common import get_speculative_model
    from ..model_engine import ModelEngine
    from .scheduler import get_llm_scheduler
    from .scheduler_v2 import ContextChunkingPolicy, KVCacheV2Scheduler

    scheduler, engine = get_llm_scheduler(executor.scheduler), executor.model_engine
    if not (
        isinstance(engine, ModelEngine)
        and isinstance(scheduler, KVCacheV2Scheduler)
        and executor.enable_attention_dp is True
        and executor.kv_cache_transceiver is not None
    ):
        return None
    speculative_model = get_speculative_model(engine.model)
    model = getattr(speculative_model, "model", None)
    window = getattr(model, "decoder_replay_window", 0)
    draft = getattr(speculative_model, "draft_model", None)
    supports_final_window = getattr(draft, "supports_final_window_context_replay", None)
    final_window_draft = callable(supports_final_window) and supports_final_window(
        scheduler.kv_cache_manager
    )
    policy = runtime_hooks_of(engine.model).ctx_decoder_hold or DEFAULT_POLICY
    forced = scheduler.chunking_policy == ContextChunkingPolicy.FORCE_CHUNK
    speculative = engine.spec_config is not None
    if not (
        executor.dist.tp_size > 1
        and executor.dist.pp_size == 1
        and scheduler.chunking_enabled
        and (not forced or policy.forced_chunking)
        and getattr(model, "decoder_replay_split", None) is not None
        and isinstance(window, int)
        and window > 0
        and (not speculative or final_window_draft)
    ):
        return None
    mode = ", with speculative decoding" if speculative else ""
    if forced:
        mode += ", forced chunking (holds keep snapshot points)"
    times = f", up to {policy.max_times} times per request" if policy.max_times > 1 else ""
    logger.info(
        f"Context decoder-tail batching: holds up to {policy.max_rows} rows, window {window}"
        f"{mode}{times}"
    )
    return CtxDecoderBatcher(executor, scheduler, window, policy)
