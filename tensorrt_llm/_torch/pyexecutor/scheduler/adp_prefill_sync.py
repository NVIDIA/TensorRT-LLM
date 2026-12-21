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
"""Cross-rank prefill cadence and Phase 2 budget balancing for attention-DP."""

from __future__ import annotations

from collections.abc import Collection, Sequence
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
    ) -> None:
        self.executor = executor
        self.scheduler = scheduler
        self._cadence = cadence
        self._cadence_min_gen_requests = cadence_min_gen_requests
        self._balance_mode = balance_mode
        self._balance_min_tokens = balance_min_tokens
        self._balance_min_gen_requests = balance_min_gen_requests
        self._cadence_step = 0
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
        is_release_step = cadence is None or ((self._cadence_step + 1) % cadence) == 0
        can_balance_this_pass = (
            bal_mode is not None
            and real_gen_count >= self._balance_min_gen_requests
            and (is_release_step or self._cadence_min_gen_requests > self._balance_min_gen_requests)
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
        min_gen = min(int(row[1]) for row in dp_stats)
        any_pending = any(p > 0 for p in all_pending)

        cadence_held = False
        if cadence is not None:
            self._cadence_step += 1
            if (
                any_pending
                and min_gen >= self._cadence_min_gen_requests
                and (self._cadence_step % cadence) != 0
            ):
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
            not any_pending or min_gen >= self._cadence_min_gen_requests
        )

    def after_schedule(self) -> None:
        """Clear any per-pass hold or Phase 2 context cap set by ``before_schedule``."""
        if self._held:
            self.scheduler.set_adp_prefill_hold(False)
            self._held = False
        if self._capped:
            self.scheduler.set_adp_prefill_cap(None)
            self._capped = False


def install_adp_prefill_sync(executor: PyExecutor) -> AdpPrefillSyncController | None:
    """Attach an ``AdpPrefillSyncController`` when config and runtime support it.

    Logs one warning and returns None when an opt-in is configured on an
    unsupported setup.
    """
    from .scheduler import MultimodalScheduler
    from .scheduler_v2 import KVCacheV2Scheduler

    llm_args = executor.llm_args
    adp_cfg = llm_args.attention_dp_config if llm_args is not None else None
    if adp_cfg is None or (
        adp_cfg.prefill_cadence is None and adp_cfg.prefill_balance_mode is None
    ):
        return None
    if not adp_cfg.enable_balance:
        return None
    if not executor.enable_attention_dp:
        logger.warning(
            "attention_dp_config.prefill_cadence and prefill_balance_mode require "
            "enable_attention_dp=True; disabling both."
        )
        return None
    if executor.dist.pp_size > 1:
        logger.warning(
            "attention_dp_config.prefill_cadence and prefill_balance_mode require "
            f"pp_size == 1; disabling both for pp_size={executor.dist.pp_size}."
        )
        return None
    if executor.kv_cache_transceiver is not None:
        logger.warning(
            "attention_dp_config.prefill_cadence and prefill_balance_mode require "
            "aggregated serving; disabling both for disaggregated serving."
        )
        return None

    scheduler = executor.scheduler
    if isinstance(scheduler, MultimodalScheduler):
        scheduler = scheduler.scheduler
    if not isinstance(scheduler, KVCacheV2Scheduler) or not scheduler.chunking_enabled:
        logger.warning(
            "attention_dp_config.prefill_cadence and prefill_balance_mode require "
            "KVCacheV2Scheduler with chunked prefill; disabling both."
        )
        return None

    if (
        adp_cfg.prefill_cadence is not None
        and adp_cfg.prefill_cadence_min_gen_requests > executor.max_batch_size
    ):
        logger.warning(
            "attention_dp_config.prefill_cadence_min_gen_requests "
            f"({adp_cfg.prefill_cadence_min_gen_requests}) exceeds max_batch_size "
            f"({executor.max_batch_size}); cadence hold will not engage."
        )
    if (
        adp_cfg.prefill_balance_mode is not None
        and adp_cfg.prefill_balance_min_gen_requests > executor.max_batch_size
    ):
        logger.warning(
            "attention_dp_config.prefill_balance_min_gen_requests "
            f"({adp_cfg.prefill_balance_min_gen_requests}) exceeds max_batch_size "
            f"({executor.max_batch_size}); prefill balance cap will not engage."
        )

    return AdpPrefillSyncController(
        executor,
        scheduler,
        cadence=adp_cfg.prefill_cadence,
        cadence_min_gen_requests=adp_cfg.prefill_cadence_min_gen_requests,
        balance_mode=adp_cfg.prefill_balance_mode,
        balance_min_tokens=adp_cfg.prefill_balance_min_tokens,
        balance_min_gen_requests=adp_cfg.prefill_balance_min_gen_requests,
    )
