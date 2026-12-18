# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep8 target's opt-in KV-cache-manager mixins as one ``RuntimeHooks.kv_cache_manager_class``.

The mixins, each a passthrough unless its environment variable is set when the manager is built:
  ``prefix_trace.PrefixTraceMixin``        one diagnostic line per first-chunk reuse claim
                                           (``MUSESPARK_OPEN_DEP8_PREFIX_TRACE``);
  ``refusal_backoff.RefusalBackoffMixin``  no re-claim of a page-refused first chunk until a release
                                           (``MUSESPARK_OPEN_DEP8_CTX_REFUSAL_BACKOFF``);
  ``async_onboard.AsyncOnboardMixin``      context-admission resume on a side stream
                                           (``MUSESPARK_OPEN_DEP8_CTX_ASYNC_ONBOARD``).

``OptInClass`` is the hook ``runtime.make_runtime_hooks`` installs when at least one of them is enabled and no fast path
sets ``kv_cache_manager_class`` (deployments that do not mount the E1/E2 libraries); ``kv_slot_colocate``'s class
(``manager.colocated_class``) carries the same mixins. Off, nothing is installed.
"""

from __future__ import annotations

from typing import Any, Dict

from tensorrt_llm.logger import logger

from ...dispatch import TAG
from .async_onboard import AsyncOnboardMixin, async_onboard_enabled
from .prefix_trace import PrefixTraceMixin, trace_enabled
from .refusal_backoff import RefusalBackoffMixin, refusal_backoff_enabled

#: Outermost first; each forwards what it does not change. The trace sits outside the backoff, so a skipped claim logs
#: no line (the line marks a claim the image actually made).
MIXINS = (PrefixTraceMixin, RefusalBackoffMixin, AsyncOnboardMixin)


def any_enabled() -> bool:
    """Whether any opt-in mixin is enabled in this environment."""
    return trace_enabled() or refusal_backoff_enabled() or async_onboard_enabled()


_CLASSES: Dict[type, type] = {}


def optin_class(resolved: type) -> type:
    """``MIXINS`` over ``resolved`` (one class per resolved class, so the estimation and serving managers match)."""
    cls = _CLASSES.get(resolved)
    if cls is None:
        cls = type(f"Dep8OptIn{resolved.__name__}", (*MIXINS, resolved), {"__module__": __name__})
        _CLASSES[resolved] = cls
    return cls


class OptInClass:
    """``RuntimeHooks.kv_cache_manager_class``: ``MIXINS`` over the executor's ``KVCacheManagerV2``; any other class is
    kept (logged once)."""

    def __call__(self, resolved: type, kv_cache_config: Any) -> type:
        from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

        if not (isinstance(resolved, type) and issubclass(resolved, KVCacheManagerV2)):
            logger.warning_once(
                f"{TAG} dep8 opt-in manager mixins: the executor resolved {getattr(resolved, '__name__', resolved)}, "
                "not KVCacheManagerV2; none installed",
                key="musespark_open.dep8.optin.declined",
            )
            return resolved
        return optin_class(resolved)
