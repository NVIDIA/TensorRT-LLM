# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``prefix_trace``: an opt-in, per-request diagnostic line for ctx prefix reuse under attention DP.

Off unless ``MUSESPARK_OPEN_DEP8_PREFIX_TRACE=1`` is set when the executor builds its hooks and managers; off, nothing
is installed (``runtime.make_runtime_hooks`` is unchanged) and the mixin, where ``kv_slot_colocate`` composes it, only
forwards ``prepare_context_cache`` (one attribute check).

On, the manager class carries ``PrefixTraceMixin``: through ``kv_slot_colocate``'s class when that fast path is engaged,
else through ``optin.OptInClass``, the opt-in mixins' ``RuntimeHooks.kv_cache_manager_class`` (deployments that do not
mount the E1/E2 libraries). Each target manager logs once that the trace is on, then ONE INFO line per first-chunk reuse
claim:

    [musespark_open] dep8 prefix_trace rid=<id> rank=<attention-DP rank> conv=<10-hex sha1 of the conversation id or
    '-'> prompt=<prompt tokens> lim=<claim limit or '-'> reused=<tokens claimed> raw=<content match before SWA pruning
    or -1>

The hook is ``prepare_context_cache``, which every first chunk passes through: ``prepare_context`` calls it, and the
scheduler's paired target/draft path (DFlash) calls it directly with the draft's claim as ``lim``. That path re-claims
only when the two pools disagree, so a request can log a second line (its fallback claim); readers keep the first.
``reused`` is the claim this call returns; ``raw`` is the radix-tree match depth before the window pruning
(``_get_num_reusable_tokens_before_pruning`` of the sequence), so ``raw >> reused`` marks a prefix whose global pages
survive but whose sliding-window pages do not, and ``lim < raw`` a claim the draft pool cut. Nothing the manager
computes or allocates changes: the line reads values after the image's call returns. Dummy requests, draft managers and
the KV-budget estimation manager never log.
"""

from __future__ import annotations

import hashlib
import os
from typing import Any

from tensorrt_llm.logger import logger

from ...dispatch import TAG

ENV = "MUSESPARK_OPEN_DEP8_PREFIX_TRACE"


def trace_enabled() -> bool:
    """Whether the environment asks for the per-request prefix line."""
    return os.environ.get(ENV, "") == "1"


def conversation_digest(request: Any) -> str:
    """10-hex digest of the request's conversation id, or '-' without one (ids themselves are not logged)."""
    params = getattr(request, "py_conversation_params", None)
    conv_id = getattr(params, "conversation_id", None) if params is not None else None
    if not conv_id:
        return "-"
    return hashlib.sha1(str(conv_id).encode(), usedforsecurity=False).hexdigest()[:10]


def _rank(manager: Any) -> int:
    mapping = getattr(manager, "mapping", None)
    return getattr(mapping, "tp_rank", -1) if mapping is not None else -1


class PrefixTraceMixin:
    """``prepare_context_cache`` passthrough that logs one prefix-reuse line per first-chunk claim when enabled."""

    def __init__(self, *args, **kwargs):
        self._ptrace = trace_enabled()
        super().__init__(*args, **kwargs)
        if self._ptrace and (
            getattr(self, "is_draft", False) or getattr(self, "is_estimating_kv_cache", False)
        ):
            self._ptrace = False
        if self._ptrace:
            logger.info(f"{TAG} dep8 prefix_trace on: {type(self).__name__} rank={_rank(self)}")

    def prepare_context_cache(self, req, reuse_limit=None):
        if not self._ptrace:
            return super().prepare_context_cache(req, reuse_limit)
        first = bool(getattr(req, "is_first_context_chunk", False)) and not (
            getattr(req, "is_dummy_request", False) or getattr(req, "is_dummy", False)
        )
        reused = super().prepare_context_cache(req, reuse_limit)
        if first and reused is not None:
            self._ptrace_line(req, reuse_limit, reused)
        return reused

    def _ptrace_line(self, req, reuse_limit, reused) -> None:
        rid = getattr(req, "py_request_id", -1)
        raw = -1
        kv_cache = getattr(self, "kv_cache_map", {}).get(rid)
        probe = getattr(kv_cache, "_get_num_reusable_tokens_before_pruning", None)
        if probe is not None:
            try:
                raw = int(probe())
            except Exception:  # a diagnostic must never fail admission
                raw = -1
        lim = "-" if reuse_limit is None else int(reuse_limit)
        logger.info(
            f"{TAG} dep8 prefix_trace rid={rid} rank={_rank(self)} conv={conversation_digest(req)} "
            f"prompt={getattr(req, 'prompt_len', -1)} lim={lim} reused={int(reused)} raw={raw}"
        )
