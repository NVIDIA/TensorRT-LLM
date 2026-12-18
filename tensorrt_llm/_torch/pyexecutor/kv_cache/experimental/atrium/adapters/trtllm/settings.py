# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""atrium's configuration on a TensorRT-LLM rank: the engine's ``kv_hooks_config`` (an LLM API option).

    kv_hooks_config:
      hooks: atrium                # selects atrium (as TRTLLM_ATRIUM=1 / TRTLLM_KV_HOOKS=atrium do)
      settings:                    # one key per variable atrium reads (atrium/settings.py): stage_gib is
        role: ctx                  #   TRTLLM_ATRIUM_STAGE_GIB, metrics is ATRIUM_METRICS
        service: /logs/atrium.addr
        stage_gib: '16.5'

``make_hooks`` applies them before it imports any other atrium module, so every reader sees them where it always read
them. Precedence: the process environment (an explicit variable overrides; one exported empty counts as unset), then
``settings``, then the role's ``GB300_ROLE_DEFAULTS`` below, then the code's default where the variable is read. The
engine switch TRTLLM_ATRIUM=1 is set as well, as an environment-started rank has it (its hello reports it).

``GB300_ROLE_DEFAULTS`` are the GB300 Muse Spark setups' settings (timings, budgets and switches every setup of the
role shares, hand-set on GB300 runs). They apply only to a rank configured through ``kv_hooks_config``, never to one started from the
environment alone, which keeps the code's defaults. ``role_defaults: none`` in ``settings`` opts out (another
deployment states its own values); ``role_defaults: gb300`` (the default) names them.

The settings of the GB300 Muse Spark setups (the values: their launch configurations):

=============================  ===================  ===================================================================
key                            variable             what
=============================  ===================  ===================================================================
role                           ..._ROLE             ``ctx`` or ``gen`` (required)
service                        ..._SERVICE          the directory's address, or the file it writes it to
stage_gib                      ..._STAGE_GIB        ctx: the land-at-enqueue staging budget (GiB)
host_numa_reserve_gib          ..._HOST_NUMA_...    host memory kept free per NUMA node (GiB, one value or one per node)
host_numa_reserve_gib_worker   ..._WORKER           the same on a node that runs only GPU workers
cgroup_margin_gib              ..._CGROUP_...       ctx: the job cgroup's margin the arenas leave (GiB)
host_win_frac                  ..._HOST_WIN_FRAC    the unified host arena's share for window snapshots
node_procs                     ..._NODE_PROCS       ctx: atrium processes per node (one per GPU server)
client_node                    ..._CLIENT_NODE      gen: ``none`` = the client does not run on the last gen node
nic_gid_index                  ..._NIC_GID_INDEX    the RoCE GID index of the NIC agents (default: the port's)
drop_cache_paths               ..._DROP_CACHE_...   paths whose page cache is dropped to make host room
metrics, metrics_dir           ATRIUM_METRICS[_DIR] the metrics level and run directory
=============================  ===================  ===================================================================

(``...`` = TRTLLM_ATRIUM.) Every other variable atrium reads is a key too (``manifest.json`` ``env_reads``: its readers
and their defaults).
"""

import os
from typing import Dict, MutableMapping, Optional, Tuple

from ...settings import apply as apply_settings
from ...settings import env_name, text

__all__ = ["GB300_ROLE_DEFAULTS", "ROLE_DEFAULTS_KEY", "apply", "config"]

#: the GB300 Muse Spark setups' defaults, by role: what a rank configured through kv_hooks_config takes
#: unless its settings or the environment name it (``role_defaults: none`` opts out): the values every setup of the
#: role shares that do not depend on the hardware's size or the layout (those stay settings); CHECKSUM /
#: REWIND_TOKENS / KEEP_LOG_HANDLERS are the code's own defaults, named so a rank's hello reports what it reported
#: when the launch configurations set them
GB300_ROLE_DEFAULTS = {
    "ctx": {
        "checksum": "0",
        "chunk_tokens": "16384",
        "ctx_claim_reserve_tokens": "65536",
        "ctx_wedge_s": "6",
        "host_unboost": "1",
        "host_unboost_at_end": "1",
        "host_unboost_grow": "0",
        "host_unboost_late": "1",
        "host_unified": "1",
        "keep_log_handlers": "1",
        "land_hw": "0.85",
        "land_queue_s": "30",
        "land_reserve": "1",
        "own_streams": "1",
        "release_at_last_use": "1",
        "rewind_tokens": "1024",
    },
    "gen": {
        "checksum": "0",
        "host_unboost": "1",
        "host_unboost_at_end": "1",
        "host_unboost_grow": "0",
        "host_unboost_late": "1",
        "host_unified": "1",
        "keep_log_handlers": "1",
        "rewind_tokens": "1024",
    },
}

ROLE = "TRTLLM_ATRIUM_ROLE"
#: the settings key that selects the role defaults: ``gb300`` (default) or ``none``; it names no variable
ROLE_DEFAULTS_KEY = "role_defaults"
#: the engine's switch for atrium: set too (kv_hooks_config selected atrium), as an environment-started rank has it,
#: so the rank's hello reports the same settings (envreport)
ENGINE = "TRTLLM_ATRIUM"


def config(executor) -> Optional[dict]:
    """The engine's ``kv_hooks_config.settings`` ({} when it has none), or None without a ``kv_hooks_config``."""
    cfg = getattr(getattr(executor, "llm_args", None), "kv_hooks_config", None)
    return None if cfg is None else dict(getattr(cfg, "settings", None) or {})


def apply(executor, environ: Optional[MutableMapping] = None) -> Optional[Dict[str, Tuple[str, str]]]:
    """Put the engine's atrium settings and its role's defaults into ``environ`` (default: this process's): {variable:
    (value, "env" | "config" | "default")}, None without a ``kv_hooks_config`` (nothing is applied)."""
    settings = config(executor)
    if settings is None:
        return None
    environ = os.environ if environ is None else environ
    choice = text(settings.pop(ROLE_DEFAULTS_KEY, "gb300")).strip().lower()
    if choice not in ("gb300", "none"):
        raise ValueError(f"atrium setting {ROLE_DEFAULTS_KEY}={choice!r}: expected gb300 or none")
    given = {env_name(k): v for k, v in settings.items()}
    role = (environ.get(ROLE) or text(given.get(ROLE, ""))).strip()
    defaults = GB300_ROLE_DEFAULTS.get(role) if choice == "gb300" else None
    return apply_settings(dict(settings, **{ENGINE: "1"}), defaults, environ)
