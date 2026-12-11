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
requests, so the next request's KV transfer only starts after a running
request finishes. With ``TRTLLM_DISAGG_GEN_PREFETCH_REQUESTS=N`` (default
``DEFAULT_DISAGG_GEN_PREFETCH_REQUESTS``, 1) the worker admits up to ``N`` more
generation-only requests. They receive their KV
while the running batch decodes; the forward batch is still capped at
``max_batch_size`` by the scheduler budget.

The extra requests need room in three pools, all widened by ``N``:

* the request admission cap (``PyExecutor._get_request_admission_capacity``);
* the sequence-slot pool (``model_engine.max_num_seq_slots``). A prefetched
  request is scheduled in the iteration where the request it replaces is
  ``GENERATION_TO_COMPLETE`` and still owns its slot;
* the KV-cache index pool (``KVCacheManagerV2.max_admissible_sequences``).

``N = 0`` leaves every pool and the admission cap unchanged.

Under attention DP the setting is ignored unless ``TLLM_DISAGG_GEN_PREFETCH_ADP=1``.
With it, ``N`` is per attention-DP rank: each pool above is per rank already,
and the executor lets the ADP router place up to ``N`` generation-only requests
on a rank beyond its ``max_num_active_requests`` while the scheduler still caps
that rank's forward batch at ``max_batch_size``.

Prefetch is turned off when ``TLLM_DISAGG_GEN_PRIORITIZE_FIRST_TOKEN=1``.
That scheduler option orders generation-only requests that have not emitted
their first token ahead of running decodes, so a prefetched request whose KV
has landed would take a running request's place in the forward batch, and with
it that request's speculative-decoding state, for an iteration.
"""

import os

from tensorrt_llm.logger import logger

DISAGG_GEN_PREFETCH_REQUESTS_ENV = "TRTLLM_DISAGG_GEN_PREFETCH_REQUESTS"
# Prefetch one request's KV by default: a generation worker of one to three requests then has
# the next request's KV arriving while its batch decodes (pair it with the gen router's
# max_inflight_per_server at max_batch_size + 1). Where prefetch does not apply (aggregated
# serving, attention DP, PP, KV cache manager V1, ...) ``resolve_disagg_gen_prefetch_requests``
# returns 0 without a warning.
DEFAULT_DISAGG_GEN_PREFETCH_REQUESTS = 1
# Read with the same rule as ``scheduler_v2`` so both agree on whether it is on.
PRIORITIZE_FIRST_TOKEN_ENV = "TLLM_DISAGG_GEN_PRIORITIZE_FIRST_TOKEN"  # nosec B105 - env var name, not a password
# Opt-in: honour the prefetch seats under attention DP (per rank).
PREFETCH_ADP_ENV = "TLLM_DISAGG_GEN_PREFETCH_ADP"


def _prioritize_first_token_enabled() -> bool:
    return os.environ.get(PRIORITIZE_FIRST_TOKEN_ENV, "0") == "1"


def _prefetch_adp_enabled() -> bool:
    return os.environ.get(PREFETCH_ADP_ENV, "0") == "1"


def _explicitly_requested() -> bool:
    return os.environ.get(DISAGG_GEN_PREFETCH_REQUESTS_ENV, "").strip() != ""


def get_disagg_gen_prefetch_requests() -> int:
    """Return the requested number of prefetch requests (the default when unset)."""
    raw = os.environ.get(DISAGG_GEN_PREFETCH_REQUESTS_ENV, "").strip()
    if not raw:
        return DEFAULT_DISAGG_GEN_PREFETCH_REQUESTS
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
    """Return the effective number of prefetch requests for this executor.

    Prefetch is applied only where widening the sequence-slot pool is known
    to be safe: a disaggregated executor with KV cache manager V2, no
    attention DP (unless ``TLLM_DISAGG_GEN_PREFETCH_ADP=1``), no pipeline parallelism, no pool that is sized from
    ``max_batch_size`` instead of the sequence-slot pool (hybrid linear
    attention, MRoPE delta cache), and a scheduler that never lets a request
    that has not started decoding go ahead of a running one
    (``TLLM_DISAGG_GEN_PRIORITIZE_FIRST_TOKEN`` unset). Elsewhere the setting
    is ignored. Every pool that prefetch widens is sized from this function,
    so they agree on the value.
    """
    requested = get_disagg_gen_prefetch_requests()
    if requested == 0:
        return 0
    reasons = []
    if not is_disagg:
        reasons.append("no KV cache transceiver")
    if enable_attention_dp and not _prefetch_adp_enabled():
        reasons.append(f"attention DP without {PREFETCH_ADP_ENV}=1")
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
