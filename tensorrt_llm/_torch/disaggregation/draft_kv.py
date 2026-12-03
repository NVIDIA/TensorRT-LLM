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
"""Whether the disagg transceiver ships the standalone drafter's context window.

A DFlash / DSpark drafter with a separate draft KV pool keeps the prompt's drafter K/V in that pool
(the context window its block decode attends to). Without this transfer a generation worker starts
every request from an empty window. The window travels as a second block set in the same session
and write as the target's KV.

The draft set ships only when all of these hold:

* the target model opts in through ``RuntimeHooks.disagg_draft_kv`` (off for every model by default);
* a separate draft KV cache manager exists on both peers (if only one side engages, registration
  still succeeds: only the target KV moves and the generation worker drafts from an empty
  window);
* ``TRTLLM_DISABLE_DISAGG_DRAFT_KV`` is unset or false.

This module reads no model or manager state at import, so the environment contract is testable alone.
"""

from typing import List, Optional, Tuple

from tensorrt_llm._utils import env_switch
from tensorrt_llm.logger import logger

DISABLE_DISAGG_DRAFT_KV_ENV = "TRTLLM_DISABLE_DISAGG_DRAFT_KV"


def disagg_draft_kv_disabled() -> bool:
    """Whether ``TRTLLM_DISABLE_DISAGG_DRAFT_KV`` turns the draft-window transfer off."""
    return env_switch(DISABLE_DISAGG_DRAFT_KV_ENV) is True


def select_disagg_draft_kv_cache_manager(model: object, draft_kv_cache_manager: Optional[object]):
    """The draft KV cache manager the transceiver should ship, or None for the target-only path.

    ``model`` is the engine's model, whose ``runtime_hooks`` carry the opt-in. A model that opts in
    must run a drafter whose context lives in the managed pool, unpaired with the target's block
    reuse; anything else keeps the target-only transfer (a draft pool paired with block reuse is
    logged once).
    """
    if draft_kv_cache_manager is None:
        return None
    # Imported lazily: the hook module is light, but this module stays importable on its own.
    from tensorrt_llm._torch.pyexecutor.runtime_hooks import runtime_hooks_of

    if not runtime_hooks_of(model).disagg_draft_kv:
        return None
    if disagg_draft_kv_disabled():
        return None
    worker = getattr(model, "spec_worker", None)
    if worker is None or not hasattr(worker, "engage_disagg_draft_kv"):
        # A separate draft pool behind a worker without a paged drafter context (e.g. a one-model
        # Eagle3 layer): there is no context window to ship.
        return None
    if getattr(draft_kv_cache_manager, "enable_joint_kv_cache_reuse", False):
        logger.warning_once(
            "The drafter-window transfer is off on this worker: its draft pool is paired with block "
            "reuse (enable_joint_kv_cache_reuse=True), so it serves the target-only transfer. Turning "
            "block reuse off on this worker, or keeping TRTLLM_DISAGG_SHARED_DRAFT_KV unset (auto), "
            "restores the window transfer.",
            key="disagg_draft_kv_paired_pool",
        )
        return None
    return draft_kv_cache_manager


# ---------------------------------------------------------------------------------------------
# Per-request draft-window state and the fallback to an empty drafter window
# ---------------------------------------------------------------------------------------------

# Why a request's window is not shipped. The request itself never fails: it runs as if the
# transfer did not exist (the generation side's drafter starts from an empty window).
FALLBACK_NO_STORE_EVENT = "no_store_event"  # no drafter context store was recorded for it
FALLBACK_CTX_LEN_MISMATCH = "ctx_len_mismatch"  # the drafter did not store the whole prompt
FALLBACK_REUSE_BASE = "reuse_base"  # ctx_base outside the prompt's pages
FALLBACK_PAGE_MISMATCH = "page_mismatch"  # the context side lacks a window page
FALLBACK_NO_STATE = "no_ctx_state"  # generation side: no state arrived for the request
# The context TP ranks disagreed about a request (one shipped its slice, another did not), seen
# by the generation ranks as a short draft write or an unusable state on some rank; every
# generation rank then falls back together.
FALLBACK_CTX_RANK_DIVERGENCE = "ctx_rank_divergence"
FALLBACK_UNVERIFIED_WRITE = "unverified_write"  # the receive's byte attestation did not cover it
FALLBACK_PEER_NOT_ENGAGED = "peer_not_engaged"  # only one peer engages the drafter window
FALLBACK_PEER_DRAFT_GEOMETRY = "peer_draft_geometry"  # the draft views do not pair with the peer's
# The generation side receives synchronously (TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP=1) with TP
# ranks that share requests: that path has no cross-rank agreement on a window's usability, so it
# receives none (target only) rather than let its ranks draft from different windows.
FALLBACK_SYNC_PATH_TP = "sync_path_tp"


def draft_receive_disabled_reason(mapping, synchronous_receive: bool) -> Optional[str]:
    """Why this rank must take no drafter window, or None.

    The synchronous receive decides a window's usability per rank with no consensus; TP ranks
    that share every request (TP > 1 without attention DP) could then seed different windows.
    """
    if synchronous_receive and mapping.tp_size > 1 and not mapping.enable_attention_dp:
        return FALLBACK_SYNC_PATH_TP
    return None


def encode_draft_ctx_state(ctx_len: int, ctx_base: int, valid: bool) -> List[int]:
    """The context side's drafter state for a context-first response's ``draft_ctx_state``.

    It rides its own DisaggregatedParams field, never ``opaque_state``: that one becomes the C++
    ContextPhaseParams' serialized DataTransceiverState, which parses and re-serializes the bytes.
    """
    return [int(ctx_len), int(ctx_base), 1 if valid else 0]


def decode_draft_ctx_state(state) -> Optional[Tuple[int, int, bool]]:
    """``(ctx_len, ctx_base, valid)`` from ``encode_draft_ctx_state``, or None for anything else."""
    if state is None or isinstance(state, (bytes, bytearray, str)):
        return None
    try:
        ctx_len, ctx_base, valid = (int(x) for x in state)
    except (TypeError, ValueError):
        return None
    if ctx_len < 0 or ctx_base < 0 or valid not in (0, 1):
        return None
    return ctx_len, ctx_base, bool(valid)


def draft_ctx_state_in_bounds(
    ctx_len: int, ctx_base: int, prompt_len: int, tokens_per_block: int
) -> bool:
    """Whether a drafter ``(ctx_len, ctx_base)`` covers exactly the request's prompt.

    The drafter stores the whole prompt and ``ctx_base`` names a page within the prompt's pages;
    both sides apply this rule, so a state that fails it is never seeded.
    """
    return ctx_len == prompt_len and 0 <= ctx_base <= -(-int(prompt_len) // int(tokens_per_block))
