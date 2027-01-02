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
"""Cross-rank prefill cadence and Phase 2 budget balancing for attention-DP.

Both controls are opt-in and off by default. Set environment variables to enable them:
- ``TLLM_ADP_PREFILL_CADENCE``: release context admission every N steps (0/unset off; >= 2 on).
- ``TLLM_ADP_PREFILL_CADENCE_MIN_GEN_REQUESTS``: minimum decodes per rank for cadence (default 16).
- ``TLLM_ADP_PREFILL_ZERO_GEN_CADENCE``: release context admission every N steps when
  ``min_gen`` falls below the cadence floor (0/unset off; >= 2 on).
- ``TLLM_ADP_PREFILL_ZERO_GEN_MIN_TOTAL_GEN``: minimum total decodes across ranks for
  zero-gen cadence (default 4).
- ``TLLM_ADP_PREFILL_ZERO_GEN_MAX_TOTAL_GEN``: maximum total decodes across ranks for
  zero-gen cadence (0 disables the upper bound; default 0).
- ``TLLM_ADP_PREFILL_BALANCE_MODE``: Phase 2 context cap mode (``mean`` or ``median``; unset off).
- ``TLLM_ADP_PREFILL_BALANCE_MIN_TOKENS``: minimum Phase 2 context cap floor (default 2048).
- ``TLLM_ADP_PREFILL_BALANCE_MIN_GEN_REQUESTS``: minimum decodes per rank for cap (default 8).

All attention-DP ranks must set identical ``TLLM_ADP_PREFILL_*`` values.
"""

from __future__ import annotations

import os
from collections.abc import Collection, Mapping, Sequence
from typing import TYPE_CHECKING, Literal

from tensorrt_llm.logger import logger
from tensorrt_llm.math_utils import pad_up

from ..llm_request import LlmRequest, LlmRequestState

if TYPE_CHECKING:
    from ..py_executor import PyExecutor
    from .scheduler_v2 import KVCacheV2Scheduler

PrefillBalanceMode = Literal["mean", "median"]
_CONTEXT_INIT_STATE_VALUE = LlmRequestState.CONTEXT_INIT.value
_GEN_IN_PROGRESS_STATE_VALUE = LlmRequestState.GENERATION_IN_PROGRESS.value

ENV_PREFILL_CADENCE = "TLLM_ADP_PREFILL_CADENCE"
ENV_PREFILL_CADENCE_MIN_GEN_REQUESTS = "TLLM_ADP_PREFILL_CADENCE_MIN_GEN_REQUESTS"
ENV_PREFILL_ZERO_GEN_CADENCE = "TLLM_ADP_PREFILL_ZERO_GEN_CADENCE"
ENV_PREFILL_ZERO_GEN_MIN_TOTAL_GEN = "TLLM_ADP_PREFILL_ZERO_GEN_MIN_TOTAL_GEN"
ENV_PREFILL_ZERO_GEN_MAX_TOTAL_GEN = "TLLM_ADP_PREFILL_ZERO_GEN_MAX_TOTAL_GEN"
ENV_PREFILL_BALANCE_MODE = "TLLM_ADP_PREFILL_BALANCE_MODE"
ENV_PREFILL_BALANCE_MIN_TOKENS = "TLLM_ADP_PREFILL_BALANCE_MIN_TOKENS"
ENV_PREFILL_BALANCE_MIN_GEN_REQUESTS = "TLLM_ADP_PREFILL_BALANCE_MIN_GEN_REQUESTS"

DEFAULT_CADENCE_MIN_GEN_REQUESTS = 16
DEFAULT_ZERO_GEN_MIN_TOTAL_GEN = 4
DEFAULT_ZERO_GEN_MAX_TOTAL_GEN = 0
DEFAULT_BALANCE_MIN_TOKENS = 2048
DEFAULT_BALANCE_MIN_GEN_REQUESTS = 8


class AdpPrefillSyncController:
    """Synchronize attention-DP prefill cadence and Phase 2 context budgets.

    Runs on the executor thread around ``scheduler.schedule_request``.
    One small all-gather per pass keeps every attention-DP rank on the same decision.
    """

    def __init__(
        self,
        executor: PyExecutor,
        scheduler: KVCacheV2Scheduler,
        *,
        cadence: int | None,
        cadence_min_gen_requests: int,
        balance_mode: PrefillBalanceMode | None,
        balance_min_tokens: int,
        balance_min_gen_requests: int,
        zero_gen_cadence: int | None = None,
        zero_gen_min_total_gen: int = DEFAULT_ZERO_GEN_MIN_TOTAL_GEN,
        zero_gen_max_total_gen: int = DEFAULT_ZERO_GEN_MAX_TOTAL_GEN,
    ) -> None:
        self.executor = executor
        self.scheduler = scheduler
        self._cadence = cadence
        self._cadence_min_gen_requests = cadence_min_gen_requests
        self._zero_gen_cadence = zero_gen_cadence
        self._zero_gen_min_total_gen = zero_gen_min_total_gen
        self._zero_gen_max_total_gen = zero_gen_max_total_gen
        self._balance_mode = balance_mode
        self._balance_min_tokens = balance_min_tokens
        self._balance_min_gen_requests = balance_min_gen_requests
        self._cadence_step = 0
        self._last_min_gen: int | None = None
        self._held = False
        self._capped = False

    def before_schedule(
        self,
        active_requests: Sequence[LlmRequest],
        inflight_ids: Collection[int],
    ) -> bool:
        """Apply per-pass cadence hold or Phase 2 context cap before scheduling.

        Returns True when cadence owns the balance decision for this pass.
        """
        has_inflight = bool(inflight_ids)
        ctx_requests: list[LlmRequest] = []
        real_gen_count = 0
        for req in active_requests:
            if has_inflight and req.py_request_id in inflight_ids:
                continue
            state_value = req.state_value
            if state_value == _CONTEXT_INIT_STATE_VALUE:
                ctx_requests.append(req)
            elif state_value == _GEN_IN_PROGRESS_STATE_VALUE and not req.is_attention_dp_dummy:
                real_gen_count += 1

        cadence = self._cadence
        bal_mode = self._balance_mode
        zgc = (
            self._zero_gen_cadence
            if cadence is not None
            and self._zero_gen_cadence is not None
            and self._zero_gen_cadence > 1
            else None
        )
        is_release_step = (
            cadence is None
            or ((self._cadence_step + 1) % cadence) == 0
            or (zgc is not None and ((self._cadence_step + 1) % zgc) == 0)
        )
        # On non-release steps, probe only when cadence may not hold on this pass.
        cadence_may_fall_through = (
            self._cadence_min_gen_requests > self._balance_min_gen_requests
            and (
                real_gen_count < self._cadence_min_gen_requests
                or (
                    self._last_min_gen is not None
                    and self._last_min_gen < self._cadence_min_gen_requests
                )
            )
        )
        can_balance_this_pass = (
            bal_mode is not None
            and real_gen_count >= self._balance_min_gen_requests
            and (is_release_step or cadence_may_fall_through)
        )
        should_probe = can_balance_this_pass and bool(ctx_requests)
        pending_prefill = 0
        for req in ctx_requests:
            remaining = int(req.context_remaining_length)
            if should_probe and remaining > 0:
                pending_prefill += max(1, self.scheduler.probe_uncached_prefill_tokens(req))
            else:
                pending_prefill += remaining

        dp_stats = self.executor.dist.tp_allgather_int64([pending_prefill, real_gen_count]).tolist()
        all_pending = [int(row[0]) for row in dp_stats]
        if zgc is not None:
            all_gen = [int(row[1]) for row in dp_stats]
            min_gen = min(all_gen)
            total_gen = sum(all_gen)
        else:
            min_gen = min(int(row[1]) for row in dp_stats)
            total_gen = 0
        self._last_min_gen = min_gen
        any_pending = any(p > 0 for p in all_pending)

        cadence_held = False
        zero_gen_active = False
        if cadence is not None:
            self._cadence_step += 1
            if min_gen >= self._cadence_min_gen_requests:
                if any_pending and (self._cadence_step % cadence) != 0:
                    self.scheduler.set_adp_prefill_hold(True)
                    self._held = True
                    cadence_held = True
            elif (
                zgc is not None
                and total_gen >= self._zero_gen_min_total_gen
                and (self._zero_gen_max_total_gen <= 0 or total_gen <= self._zero_gen_max_total_gen)
            ):
                zero_gen_active = True
                if any_pending and (self._cadence_step % zgc) != 0:
                    self.scheduler.set_adp_prefill_hold(True)
                    self._held = True
                    cadence_held = True

        if (
            not cadence_held
            and bal_mode is not None
            and pending_prefill > 0
            and min_gen >= self._balance_min_gen_requests
        ):
            if bal_mode == "median":
                sp = sorted(all_pending)
                mid = len(sp) // 2
                target = (sp[mid - 1] + sp[mid]) // 2 if len(sp) % 2 == 0 else sp[mid]
            else:
                target = sum(all_pending) // len(all_pending)
            unit = max(self.scheduler.chunk_unit_size, self.scheduler.tokens_per_block, 32)
            prefill_cap = pad_up(max(self._balance_min_tokens, target), unit)
            max_num_tokens = self.scheduler.max_num_tokens
            if max_num_tokens is not None and prefill_cap < max_num_tokens:
                self.scheduler.set_adp_prefill_cap(prefill_cap)
                self._capped = True

        return cadence is not None and (
            min_gen >= self._cadence_min_gen_requests or zero_gen_active
        )

    def after_schedule(self) -> None:
        """Clear any per-pass hold or Phase 2 context cap set by ``before_schedule``."""
        if self._held:
            self.scheduler.set_adp_prefill_hold(False)
            self._held = False
        if self._capped:
            self.scheduler.set_adp_prefill_cap(None)
            self._capped = False


def _parse_int_env(env: Mapping[str, str], name: str, default: int, *, min_value: int) -> int:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer >= {min_value}, got {raw!r}") from exc
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return value


def _parse_cadence_env(env: Mapping[str, str], name: str = ENV_PREFILL_CADENCE) -> int | None:
    raw = env.get(name, "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be 0 or an integer >= 2, got {raw!r}") from exc
    if value == 0:
        return None
    if value < 2:
        raise ValueError(f"{name} must be 0 or an integer >= 2, got {value}")
    return value


def _parse_balance_mode_env(env: Mapping[str, str]) -> PrefillBalanceMode | None:
    raw = env.get(ENV_PREFILL_BALANCE_MODE, "").strip().lower()
    if not raw:
        return None
    if raw == "mean":
        return "mean"
    if raw == "median":
        return "median"
    raise ValueError(f"{ENV_PREFILL_BALANCE_MODE} must be 'mean' or 'median', got {raw!r}")


def install_adp_prefill_sync(
    executor: PyExecutor,
    environ: Mapping[str, str] | None = None,
) -> AdpPrefillSyncController | None:
    """Attach an ``AdpPrefillSyncController`` when env opt-ins and runtime support it.

    Logs one warning and returns None when an env opt-in is set on an
    unsupported setup.
    """
    from .scheduler import MultimodalScheduler
    from .scheduler_v2 import KVCacheV2Scheduler

    env = os.environ if environ is None else environ
    cadence = _parse_cadence_env(env)
    zero_gen_cadence = _parse_cadence_env(env, ENV_PREFILL_ZERO_GEN_CADENCE)
    balance_mode = _parse_balance_mode_env(env)
    if cadence is None and zero_gen_cadence is not None:
        logger.warning(
            f"{ENV_PREFILL_ZERO_GEN_CADENCE} requires {ENV_PREFILL_CADENCE} >= 2; "
            f"disabling {ENV_PREFILL_ZERO_GEN_CADENCE}."
        )
        zero_gen_cadence = None
    if cadence is None and balance_mode is None:
        return None

    cadence_min_gen = (
        _parse_int_env(
            env,
            ENV_PREFILL_CADENCE_MIN_GEN_REQUESTS,
            DEFAULT_CADENCE_MIN_GEN_REQUESTS,
            min_value=0,
        )
        if cadence is not None
        else DEFAULT_CADENCE_MIN_GEN_REQUESTS
    )
    zero_gen_min_total_gen = (
        _parse_int_env(
            env,
            ENV_PREFILL_ZERO_GEN_MIN_TOTAL_GEN,
            DEFAULT_ZERO_GEN_MIN_TOTAL_GEN,
            min_value=0,
        )
        if zero_gen_cadence is not None
        else DEFAULT_ZERO_GEN_MIN_TOTAL_GEN
    )
    zero_gen_max_total_gen = (
        _parse_int_env(
            env,
            ENV_PREFILL_ZERO_GEN_MAX_TOTAL_GEN,
            DEFAULT_ZERO_GEN_MAX_TOTAL_GEN,
            min_value=0,
        )
        if zero_gen_cadence is not None
        else DEFAULT_ZERO_GEN_MAX_TOTAL_GEN
    )
    if (
        zero_gen_cadence is not None
        and zero_gen_max_total_gen > 0
        and zero_gen_max_total_gen < zero_gen_min_total_gen
    ):
        raise ValueError(
            f"{ENV_PREFILL_ZERO_GEN_MAX_TOTAL_GEN} ({zero_gen_max_total_gen}) must be 0 or >= "
            f"{ENV_PREFILL_ZERO_GEN_MIN_TOTAL_GEN} ({zero_gen_min_total_gen})"
        )
    balance_min_tokens = (
        _parse_int_env(
            env,
            ENV_PREFILL_BALANCE_MIN_TOKENS,
            DEFAULT_BALANCE_MIN_TOKENS,
            min_value=1,
        )
        if balance_mode is not None
        else DEFAULT_BALANCE_MIN_TOKENS
    )
    balance_min_gen = (
        _parse_int_env(
            env,
            ENV_PREFILL_BALANCE_MIN_GEN_REQUESTS,
            DEFAULT_BALANCE_MIN_GEN_REQUESTS,
            min_value=0,
        )
        if balance_mode is not None
        else DEFAULT_BALANCE_MIN_GEN_REQUESTS
    )

    if not executor.enable_attention_dp:
        logger.warning(
            f"{ENV_PREFILL_CADENCE} and {ENV_PREFILL_BALANCE_MODE} require "
            "enable_attention_dp=True; disabling both."
        )
        return None
    if executor.dist.pp_size > 1:
        logger.warning(
            f"{ENV_PREFILL_CADENCE} and {ENV_PREFILL_BALANCE_MODE} require "
            f"pp_size == 1; disabling both for pp_size={executor.dist.pp_size}."
        )
        return None
    if executor.kv_cache_transceiver is not None:
        logger.warning(
            f"{ENV_PREFILL_CADENCE} and {ENV_PREFILL_BALANCE_MODE} require "
            "aggregated serving; disabling both for disaggregated serving."
        )
        return None

    scheduler = executor.scheduler
    if isinstance(scheduler, MultimodalScheduler):
        scheduler = scheduler.scheduler
    if not isinstance(scheduler, KVCacheV2Scheduler) or not scheduler.chunking_enabled:
        logger.warning(
            f"{ENV_PREFILL_CADENCE} and {ENV_PREFILL_BALANCE_MODE} require "
            "KVCacheV2Scheduler with chunked prefill; disabling both."
        )
        return None
    missing_bound = scheduler.missing_context_wait_bound
    if missing_bound is not None:
        logger.warning(
            f"{ENV_PREFILL_CADENCE} and {ENV_PREFILL_BALANCE_MODE} need a bound on how long "
            f"shorter context requests can delay a longer one: set {missing_bound}; disabling both."
        )
        return None

    if cadence is not None and cadence_min_gen > executor.max_batch_size:
        hold_label = "primary cadence hold" if zero_gen_cadence is not None else "cadence hold"
        logger.warning(
            f"{ENV_PREFILL_CADENCE_MIN_GEN_REQUESTS} ({cadence_min_gen}) exceeds "
            f"max_batch_size ({executor.max_batch_size}); {hold_label} will not engage."
        )
    if zero_gen_cadence is not None and cadence_min_gen == 0:
        logger.warning(
            f"{ENV_PREFILL_CADENCE_MIN_GEN_REQUESTS} is 0; "
            f"{ENV_PREFILL_ZERO_GEN_CADENCE} will not engage."
        )
    if balance_mode is not None and balance_min_gen > executor.max_batch_size:
        logger.warning(
            f"{ENV_PREFILL_BALANCE_MIN_GEN_REQUESTS} ({balance_min_gen}) exceeds "
            f"max_batch_size ({executor.max_batch_size}); prefill balance cap will not engage."
        )

    if zero_gen_cadence is not None:
        logger.info(
            f"Attention-DP prefill sync enabled: cadence={cadence} "
            f"(min_gen={cadence_min_gen}), zero_gen_cadence={zero_gen_cadence} "
            f"(min_total_gen={zero_gen_min_total_gen}, max_total_gen={zero_gen_max_total_gen}), "
            f"balance_mode={balance_mode} "
            f"(min_tokens={balance_min_tokens}, min_gen={balance_min_gen})"
        )
    else:
        logger.info(
            f"Attention-DP prefill sync enabled: cadence={cadence} "
            f"(min_gen={cadence_min_gen}), balance_mode={balance_mode} "
            f"(min_tokens={balance_min_tokens}, min_gen={balance_min_gen})"
        )
    return AdpPrefillSyncController(
        executor,
        scheduler,
        cadence=cadence,
        cadence_min_gen_requests=cadence_min_gen,
        balance_mode=balance_mode,
        balance_min_tokens=balance_min_tokens,
        balance_min_gen_requests=balance_min_gen,
        zero_gen_cadence=zero_gen_cadence,
        zero_gen_min_total_gen=zero_gen_min_total_gen,
        zero_gen_max_total_gen=zero_gen_max_total_gen,
    )
