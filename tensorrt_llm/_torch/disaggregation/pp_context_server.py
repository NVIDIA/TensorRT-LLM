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
"""Which pipeline-parallel context-server paths run: the one decision every reader uses.

A disaggregated server at ``pipeline_parallel_size > 1`` runs its PP context-server
paths in one of two modes:

* **Automatic** (no knob of ``PP_CONTEXT_SERVER_KNOBS`` set): every path a
  disaggregated PP server supports is on, with the values of ``auto_settings``:
  the micro-batch ring of ``max(pp_size, AUTO_RING_DEPTH)`` slots, the compact
  spec relay, the buffered P2P transport with ``AUTO_P2P_BUFFERED_SLOT_MB`` MiB
  slots, the lagged send agreement, the per-stage host tier balance of a DFlash
  context server, the per-stage counters with guard timing, and, on the layout the
  stage agreement covers (tensor and context parallel size 1, no attention DP), the
  stage agreement with its shortest-uncached-first reservation order, the adoption
  of the first rank's schedule in its admission order, the followers' early release
  and the all-sliding-window stage quota. A path whose other requirements a server
  does not meet is skipped (logged), never refused.
* **Explicit** (any knob of ``PP_CONTEXT_SERVER_KNOBS`` set, to any value): every
  path follows its own knob, default off, and a knob set on a configuration it does
  not cover raises.

Readers keep their per-knob functions and read them from
``pp_context_server_environ``: the process environment in explicit mode, on a
non-disaggregated or ``pipeline_parallel_size == 1`` server, and the process
environment plus ``auto_settings`` in automatic mode.

``TRTLLM_KV_BOUNCE_PP_UNEVEN_FANIN`` (read on the generation side, which does not
know the context server's environment) follows its own value when set and the
automatic rule otherwise (``pp_uneven_fanin_setting``).

This module imports nothing from the package, so any of them can import it.
"""

import os
from typing import Dict, Mapping, Optional

#: Knobs of the explicit mode. Setting any of them, to any value, selects it.
PP_CONTEXT_SERVER_KNOBS = (
    "TLLM_PP_STAGE_AGREE",
    "TLLM_PP_STAGE_AGREE_MAX_RESERVED",
    "TLLM_PP_STAGE_AGREE_SPF_ORDER",
    "TLLM_PP_STAGE_AGREE_SPF_MAX_WAIT_ITERS",
    "TLLM_PP_STAGE_AGREE_SPF_AGED_SLOTS",
    "TLLM_PP_ADOPT_LEADER_SCHEDULE",
    "TLLM_PP_ADOPT_IN_ADMISSION_ORDER",
    "TLLM_PP_FOLLOWER_EARLY_RELEASE",
    "TLLM_PP_SWA_STAGE_KEEP_QUOTA",
    "TLLM_PP_COMPACT_SPEC_RELAY",
    "TLLM_PP_RING_DEPTH",
    "TLLM_PP_DISAGG_LAGGED_CONSENSUS",
    "TLLM_PP_P2P_BUFFERED",
    "TLLM_PP_P2P_BUFFERED_SLOTS",
    "TLLM_PP_P2P_BUFFERED_SLOT_MB",
    "TRTLLM_PP_DFLASH_CONTEXT",
    "TRTLLM_PP_STAGE_HOST_BALANCE",
    "TRTLLM_PP_STAGE_KV_BALANCE",
    "TRTLLM_PP_CTX_DIAG",
    "TRTLLM_PP_CTX_DIAG_GUARD",
    "TRTLLM_PP_CTX_DIAG_INTERVAL_S",
    "TRTLLM_PP_CTX_DIAG_GAP_ITERS",
    "TRTLLM_PP_CTX_DIAG_DEEP_TOKENS",
)

#: Minimum micro-batch ring depth of the automatic mode (``pp_ring.py``).
AUTO_RING_DEPTH = 8
#: Slot size of the buffered P2P transport in the automatic mode (``pp_buffered.py``).
AUTO_P2P_BUFFERED_SLOT_MB = 896
#: Iterations before a waiting first chunk is aged in the automatic mode (``pp_stage_agree.py``).
AUTO_SPF_MAX_WAIT_ITERS = 512

PP_DFLASH_CONTEXT_ENV = "TRTLLM_PP_DFLASH_CONTEXT"
KV_BOUNCE_PP_UNEVEN_FANIN_ENV = "TRTLLM_KV_BOUNCE_PP_UNEVEN_FANIN"


def _environ(environ: Optional[Mapping[str, str]]) -> Mapping[str, str]:
    return os.environ if environ is None else environ


def pp_context_server_explicit(environ: Optional[Mapping[str, str]] = None) -> bool:
    """Whether any knob of ``PP_CONTEXT_SERVER_KNOBS`` is set (non-empty after stripping)."""
    env = _environ(environ)
    return any(env.get(name, "").strip() for name in PP_CONTEXT_SERVER_KNOBS)


def pp_context_server_auto(
    *, pp_size: int, disaggregated: bool, environ: Optional[Mapping[str, str]] = None
) -> bool:
    """Whether a server runs its PP context-server paths in the automatic mode.

    True on a disaggregated server at ``pipeline_parallel_size > 1`` that sets no knob
    of ``PP_CONTEXT_SERVER_KNOBS``.
    """
    return pp_size > 1 and bool(disaggregated) and not pp_context_server_explicit(environ)


def auto_settings(
    *, pp_size: int, tp_size: int, cp_size: int, enable_attention_dp: bool
) -> Dict[str, str]:
    """The knob values the automatic mode stands for on a server of this layout."""
    settings = {
        "TLLM_PP_COMPACT_SPEC_RELAY": "1",
        "TLLM_PP_RING_DEPTH": str(max(pp_size, AUTO_RING_DEPTH)),
        "TLLM_PP_DISAGG_LAGGED_CONSENSUS": "1",
        "TLLM_PP_P2P_BUFFERED": "1",
        "TLLM_PP_P2P_BUFFERED_SLOT_MB": str(AUTO_P2P_BUFFERED_SLOT_MB),
        "TRTLLM_PP_STAGE_HOST_BALANCE": "1",
        "TRTLLM_PP_CTX_DIAG": "1",
        "TRTLLM_PP_CTX_DIAG_GUARD": "1",
    }
    if tp_size == 1 and cp_size == 1 and not enable_attention_dp:
        settings.update(
            {
                "TLLM_PP_STAGE_AGREE": "1",
                "TLLM_PP_STAGE_AGREE_SPF_ORDER": "1",
                "TLLM_PP_STAGE_AGREE_SPF_MAX_WAIT_ITERS": str(AUTO_SPF_MAX_WAIT_ITERS),
                "TLLM_PP_ADOPT_LEADER_SCHEDULE": "1",
                "TLLM_PP_ADOPT_IN_ADMISSION_ORDER": "1",
                "TLLM_PP_FOLLOWER_EARLY_RELEASE": "1",
                "TLLM_PP_SWA_STAGE_KEEP_QUOTA": "1",
            }
        )
    return settings


def pp_context_server_environ(
    *,
    pp_size: int,
    disaggregated: bool,
    tp_size: int,
    cp_size: int,
    enable_attention_dp: bool,
    environ: Optional[Mapping[str, str]] = None,
) -> Mapping[str, str]:
    """The environment the PP context-server knob readers of this server read.

    The process environment (``environ``, default ``os.environ``), plus
    ``auto_settings`` in the automatic mode (``pp_context_server_auto``).
    """
    env = _environ(environ)
    if not pp_context_server_auto(pp_size=pp_size, disaggregated=disaggregated, environ=env):
        return env
    merged = dict(env)
    merged.update(
        auto_settings(
            pp_size=pp_size,
            tp_size=tp_size,
            cp_size=cp_size,
            enable_attention_dp=enable_attention_dp,
        )
    )
    return merged


def pp_dflash_context_allowed(environ: Optional[Mapping[str, str]] = None) -> bool:
    """Whether a pipeline stage may serve DFlash as part of a context server.

    In the explicit mode only with ``TRTLLM_PP_DFLASH_CONTEXT=1``; otherwise the
    model construction decides from the configuration alone.
    """
    env = _environ(environ)
    if not pp_context_server_explicit(env):
        return True
    return env.get(PP_DFLASH_CONTEXT_ENV, "0").strip() == "1"


def pp_uneven_fanin_setting(environ: Optional[Mapping[str, str]] = None) -> Optional[bool]:
    """``TRTLLM_KV_BOUNCE_PP_UNEVEN_FANIN`` as set, or None (the automatic rule) when unset.

    Set to ``1``: every PP fan-in the exact layout covers uses it. Set to anything
    else: none does. Unset: a PP fan-in uses it only where the equal split is refused.
    """
    raw = _environ(environ).get(KV_BOUNCE_PP_UNEVEN_FANIN_ENV, "").strip()
    if not raw:
        return None
    return raw == "1"
