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
"""Generation-worker KV prefetch for disaggregated serving.

A disaggregated generation worker normally admits at most ``max_batch_size``
requests. Set ``TRTLLM_DISAGG_GEN_PREFETCH_REQUESTS=N`` to admit up to ``N``
additional generation-only requests while the current batch decodes. Zero
disables prefetch. If unset, the worker uses the model default from
``RuntimeHooks.disagg_gen_prefetch_requests``.

With ``disagg_gen_overlap_prefetch``, the worker uses existing overlap slots.
The model declares the default TEP configuration. An explicit count can enable
other configurations. Running decodes keep priority over completed receives.
The executor limits prefetch to four requests and charges retiring requests
against this limit. Attention DP also reserves one slot for a padding dummy.
The engine and KV cache manager add no slots for this policy.

Other models widen three capacities by ``N``:

* the request admission cap (``PyExecutor._get_request_admission_capacity``);
* the sequence-slot pool (``model_engine.max_num_seq_slots``). A prefetched
  request is scheduled in the iteration where the request it replaces is
  ``GENERATION_TO_COMPLETE`` and still owns its slot;
* the KV-cache index pool (``KVCacheManagerV2.max_admissible_sequences``) and
  the standalone draft pool's per-request mirrors sized from the same count.

``N = 0`` leaves every pool and the admission cap unchanged.
With ``N > 0`` and ``RuntimeHooks.landed_generation_last`` set by the model, the scheduler
orders a request whose KV has landed after the running decodes, so a late landing waits
for a free slot. ``TLLM_DISAGG_GEN_PRIORITIZE_FIRST_TOKEN=1`` takes precedence over that order.

Prefetch is turned off when ``TLLM_DISAGG_GEN_PRIORITIZE_FIRST_TOKEN=1``.
That scheduler option orders generation-only requests that have not emitted
their first token ahead of running decodes, so a prefetched request whose KV
has landed would take a running request's place in the forward batch.
"""

import os

from tensorrt_llm._utils import env_switch
from tensorrt_llm.logger import logger

MAX_OVERLAP_PREFETCH_REQUESTS = 4

DISAGG_GEN_PREFETCH_REQUESTS_ENV = "TRTLLM_DISAGG_GEN_PREFETCH_REQUESTS"
# Off unless requested. One request is the useful setting for a small decode
# batch: a generation worker of one to three requests then has the next
# request's KV arriving while its batch decodes.
DEFAULT_DISAGG_GEN_PREFETCH_REQUESTS = 0
# Older spelling of a kill switch: set to 1, it turns prefetch off.
DISABLE_ENV = "TRTLLM_M31_DISABLE_KVPREFETCH_N1"
# The loaded model's opt-in (RuntimeHooks.disagg_gen_prefetch_requests), set by the
# engine before any pool is sized; used when the variable is unset.
_model_default = DEFAULT_DISAGG_GEN_PREFETCH_REQUESTS
_use_overlap_headroom = False
# Read with the same rule as ``scheduler_v2`` so both agree on whether it is on.
PRIORITIZE_FIRST_TOKEN_ENV = "TLLM_DISAGG_GEN_PRIORITIZE_FIRST_TOKEN"  # nosec B105 - env var name


def _prioritize_first_token_enabled() -> bool:
    return os.environ.get(PRIORITIZE_FIRST_TOKEN_ENV, "0") == "1"


def _explicitly_requested() -> bool:
    return os.environ.get(DISAGG_GEN_PREFETCH_REQUESTS_ENV, "").strip() != ""


# MV2-EXCEPTION(modelcore): engine scheduler - disagg_gen_prefetch.set_model_default: the engine applies
# RuntimeHooks.disagg_gen_prefetch_requests here before any pool is sized (see that field); no model calls it.
def set_model_default(requests: int, *, use_overlap_headroom: bool = False) -> None:
    """Use ``requests`` (a model's opt-in) when the variable is unset; call before any pool is sized."""
    global _model_default, _use_overlap_headroom
    if requests < 0:
        raise ValueError(f"disagg_gen_prefetch_requests must be non-negative, got {requests}")
    _model_default = int(requests)
    _use_overlap_headroom = use_overlap_headroom


def get_disagg_gen_prefetch_requests() -> int:
    """Return the requested number of prefetch requests (the model's default when unset, 0 when killed)."""
    if env_switch(DISABLE_ENV) is True:
        return 0
    raw = os.environ.get(DISAGG_GEN_PREFETCH_REQUESTS_ENV, "").strip()
    if not raw:
        return _model_default
    try:
        value = int(raw)
    except ValueError as e:
        raise ValueError(
            f"{DISAGG_GEN_PREFETCH_REQUESTS_ENV} must be a non-negative integer, got {raw!r}"
        ) from e
    if value < 0:
        raise ValueError(
            f"{DISAGG_GEN_PREFETCH_REQUESTS_ENV} must be a non-negative integer, got {value}"
        )
    return value


def overlap_prefetch_slots(
    max_batch_size: int,
    enable_attention_dp: bool,
    *,
    default_enabled: bool,
    disabled_reason: str | None,
    warn: bool,
) -> int:
    """Resolve the admission limit after the executor knows the transfer and cache configuration."""
    requested = get_disagg_gen_prefetch_requests()
    explicit = _explicitly_requested()
    if not requested or not (explicit or default_enabled):
        return 0
    available = max_batch_size - int(enable_attention_dp)
    slots = (
        0 if disabled_reason else max(0, min(requested, MAX_OVERLAP_PREFETCH_REQUESTS, available))
    )
    if warn and explicit and slots < requested:
        reason = disabled_reason or (
            f"at most {MAX_OVERLAP_PREFETCH_REQUESTS} overlap slots, "
            f"{available} available after padding"
        )
        logger.warning_once(
            f"{DISAGG_GEN_PREFETCH_REQUESTS_ENV}={requested} reduced to {slots} ({reason}).",
            key="disagg_gen_overlap_prefetch_reduced",
        )
    return slots


def resolve_disagg_gen_prefetch_requests(
    *,
    is_disagg: bool,
    enable_attention_dp: bool,
    has_pp: bool,
    is_hybrid: bool = False,
    has_mrope_delta_cache: bool = False,
    kv_cache_manager_is_v2: bool = True,
    warn: bool = True,
) -> int:
    """Return the additional pool capacity for prefetch.

    Overlap prefetch never widens pools. The executor resolves its slots and warnings.
    Dedicated prefetch applies only where widening the sequence-slot pool is known
    to be safe: a disaggregated executor with KV cache manager V2, no
    attention DP, no pipeline parallelism, no pool that is sized from
    ``max_batch_size`` instead of the sequence-slot pool (hybrid linear
    attention, MRoPE delta cache), and a scheduler that never lets a request
    that has not started decoding go ahead of a running one
    (``TLLM_DISAGG_GEN_PRIORITIZE_FIRST_TOKEN`` unset). Elsewhere it returns 0
    and warns only when the setting was given explicitly. Every pool that
    prefetch widens is sized from this function, so they agree on the value.
    """
    requested = get_disagg_gen_prefetch_requests()
    if _use_overlap_headroom or requested == 0:
        return 0
    reasons = []
    if not is_disagg:
        reasons.append("no KV cache transceiver")
    if enable_attention_dp:
        reasons.append("attention DP")
    if has_pp:
        reasons.append("pipeline parallelism")
    if is_hybrid:
        reasons.append("hybrid linear attention")
    if has_mrope_delta_cache:
        reasons.append("MRoPE delta cache")
    if not kv_cache_manager_is_v2:
        reasons.append("KV cache manager V1")
    if _prioritize_first_token_enabled():
        reasons.append(f"{PRIORITIZE_FIRST_TOKEN_ENV}=1")
    if reasons:
        if warn and _explicitly_requested():
            logger.warning_once(
                f"{DISAGG_GEN_PREFETCH_REQUESTS_ENV}={requested} is ignored "
                f"({', '.join(reasons)}).",
                key="disagg_gen_prefetch_ignored",
            )
        return 0
    return requested


def disagg_gen_prefetch_leases(*, is_disagg: bool, mapping) -> int:
    """KV leases to add for prefetch in a KV cache manager or a pool sized per resident request.

    The model-type gates (hybrid linear attention, MRoPE delta cache) are not
    known there; on those models the engine adds no seats, so the extra leases
    are unused headroom.
    """
    return resolve_disagg_gen_prefetch_requests(
        is_disagg=is_disagg,
        enable_attention_dp=mapping.enable_attention_dp,
        has_pp=mapping.has_pp(),
        warn=False,
    )
