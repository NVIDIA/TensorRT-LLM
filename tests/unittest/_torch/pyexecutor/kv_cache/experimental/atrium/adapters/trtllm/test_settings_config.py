# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""atrium's settings as configuration (atrium/settings.py, adapters/trtllm/settings.py): the engine's
kv_hooks_config gives a rank the environment its recipe's TRTLLM_ATRIUM_* / ATRIUM_* lines gave it, before any reader
runs."""
import json
import os
import subprocess
import sys
import types

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium import settings as S
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import settings as TS

#: A reference deployment's ctx and gen ranks as its recipe sets them
PB1A_CTX_ENV = {
    "TRTLLM_ATRIUM": "1", "ATRIUM_METRICS": "2", "ATRIUM_METRICS_DIR": "/logs/atrium_metrics", "TRTLLM_ATRIUM_CGROUP_MARGIN_GIB": "16",
    "TRTLLM_ATRIUM_CHECKSUM": "0", "TRTLLM_ATRIUM_CHUNK_TOKENS": "16384", "TRTLLM_ATRIUM_CTX_CLAIM_RESERVE_TOKENS": "65536",
    "TRTLLM_ATRIUM_CTX_WEDGE_S": "6", "TRTLLM_ATRIUM_DROP_CACHE_PATHS": "/model",
    "TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB": "73,71", "TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB_WORKER": "73,71",
    "TRTLLM_ATRIUM_HOST_UNBOOST": "1", "TRTLLM_ATRIUM_HOST_UNBOOST_AT_END": "1", "TRTLLM_ATRIUM_HOST_UNBOOST_GROW": "0",
    "TRTLLM_ATRIUM_HOST_UNBOOST_LATE": "1", "TRTLLM_ATRIUM_HOST_UNIFIED": "1", "TRTLLM_ATRIUM_HOST_WIN_FRAC": "0.20",
    "TRTLLM_ATRIUM_KEEP_LOG_HANDLERS": "1", "TRTLLM_ATRIUM_LAND_HW": "0.85", "TRTLLM_ATRIUM_LAND_QUEUE_S": "30",
    "TRTLLM_ATRIUM_LAND_RESERVE": "1", "TRTLLM_ATRIUM_NIC_GID_INDEX": "3", "TRTLLM_ATRIUM_NODE_PROCS": "4",
    "TRTLLM_ATRIUM_OWN_STREAMS": "1", "TRTLLM_ATRIUM_RELEASE_AT_LAST_USE": "1", "TRTLLM_ATRIUM_REWIND_TOKENS": "1024",
    "TRTLLM_ATRIUM_ROLE": "ctx", "TRTLLM_ATRIUM_SERVICE": "/logs/atrium.addr", "TRTLLM_ATRIUM_STAGE_GIB": "16.5"}
PB1A_CTX_CONFIG = {"role": "ctx", "service": "/logs/atrium.addr", "stage_gib": "16.5", "host_numa_reserve_gib": "73,71",
                   "host_numa_reserve_gib_worker": "73,71", "cgroup_margin_gib": "16", "host_win_frac": "0.20",
                   "node_procs": "4", "nic_gid_index": "3", "drop_cache_paths": "/model", "metrics": "2",
                   "metrics_dir": "/logs/atrium_metrics"}
PB1A_GEN_ENV = {
    "TRTLLM_ATRIUM": "1", "ATRIUM_METRICS": "2", "ATRIUM_METRICS_DIR": "/logs/atrium_metrics", "TRTLLM_ATRIUM_CHECKSUM": "0",
    "TRTLLM_ATRIUM_CLIENT_NODE": "none", "TRTLLM_ATRIUM_DROP_CACHE_PATHS": "/model",
    "TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB": "144,152", "TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB_WORKER": "40,48",
    "TRTLLM_ATRIUM_HOST_UNBOOST": "1", "TRTLLM_ATRIUM_HOST_UNBOOST_AT_END": "1", "TRTLLM_ATRIUM_HOST_UNBOOST_GROW": "0",
    "TRTLLM_ATRIUM_HOST_UNBOOST_LATE": "1", "TRTLLM_ATRIUM_HOST_UNIFIED": "1", "TRTLLM_ATRIUM_HOST_WIN_FRAC": "0.05",
    "TRTLLM_ATRIUM_KEEP_LOG_HANDLERS": "1", "TRTLLM_ATRIUM_NIC_GID_INDEX": "3", "TRTLLM_ATRIUM_REWIND_TOKENS": "1024",
    "TRTLLM_ATRIUM_ROLE": "gen", "TRTLLM_ATRIUM_SERVICE": "/logs/atrium.addr"}
PB1A_GEN_CONFIG = {"role": "gen", "service": "/logs/atrium.addr", "host_numa_reserve_gib": "144,152",
                   "host_numa_reserve_gib_worker": "40,48", "host_win_frac": "0.05", "client_node": "none",
                   "nic_gid_index": "3", "drop_cache_paths": "/model", "metrics": "2",
                   "metrics_dir": "/logs/atrium_metrics"}


def _engine(settings):
    cfg = types.SimpleNamespace(hooks="atrium", settings=dict(settings))
    return types.SimpleNamespace(llm_args=types.SimpleNamespace(kv_hooks_config=cfg))


def test_a_key_names_the_variable_atrium_reads():
    assert S.env_name("stage_gib") == "TRTLLM_ATRIUM_STAGE_GIB"
    assert S.env_name("metrics") == "ATRIUM_METRICS" and S.env_name("metrics_dir") == "ATRIUM_METRICS_DIR"
    assert S.env_name("TRTLLM_ATRIUM_LAND_HW") == "TRTLLM_ATRIUM_LAND_HW"  # (a variable's own name)
    assert S.env_name("trace_keys") == "TRTLLM_ATRIUM_TRACE_KEYS"  # (both prefixes exist: TRTLLM_ATRIUM_ first)
    with pytest.raises(ValueError, match="stage_gb"):
        S.env_name("stage_gb")
    with pytest.raises(ValueError, match="both name TRTLLM_ATRIUM_STAGE_GIB"):
        S.apply({"stage_gib": "1", "TRTLLM_ATRIUM_STAGE_GIB": "2"}, environ={})
    assert S.parse_set("drop_cache_paths=/model:/dflash2") == ("drop_cache_paths", "/model:/dflash2")
    with pytest.raises(ValueError):
        S.parse_set("stage_gib")


def test_values_are_written_as_the_environment_holds_them():
    env = {}
    S.apply({"host_unified": True, "own_streams": False, "chunk_tokens": 16384, "land_hw": 0.85,
             "host_numa_reserve_gib": [73, 71], "host_win_frac": "0.20"}, environ=env)
    assert env == {"TRTLLM_ATRIUM_HOST_UNIFIED": "1", "TRTLLM_ATRIUM_OWN_STREAMS": "0",
                   "TRTLLM_ATRIUM_CHUNK_TOKENS": "16384", "TRTLLM_ATRIUM_LAND_HW": "0.85",
                   "TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB": "73,71", "TRTLLM_ATRIUM_HOST_WIN_FRAC": "0.20"}


def test_the_environment_then_the_settings_then_the_defaults():
    env = {"TRTLLM_ATRIUM_LAND_HW": "0.5", "UNRELATED": "x"}
    got = S.apply({"land_hw": "0.85", "stage_gib": "16.5"}, {"stage_gib": "9", "ctx_wedge_s": "6"}, environ=env)
    assert got == {"TRTLLM_ATRIUM_LAND_HW": ("0.5", "env"), "TRTLLM_ATRIUM_STAGE_GIB": ("16.5", "config"),
                   "TRTLLM_ATRIUM_CTX_WEDGE_S": ("6", "default")}
    assert env == {"TRTLLM_ATRIUM_LAND_HW": "0.5", "UNRELATED": "x", "TRTLLM_ATRIUM_STAGE_GIB": "16.5",
                   "TRTLLM_ATRIUM_CTX_WEDGE_S": "6"}


@pytest.mark.parametrize("settings, want", [(PB1A_CTX_CONFIG, PB1A_CTX_ENV), (PB1A_GEN_CONFIG, PB1A_GEN_ENV)],
                         ids=["ctx", "gen"])
def test_a_ranks_config_gives_the_environment_its_recipe_set(settings, want):
    env = {"UNRELATED": "x"}
    got = TS.apply(_engine(settings), environ=env)
    assert {k: v for k, v in env.items() if k != "UNRELATED"} == want
    assert {n for n, (_, src) in got.items() if src == "default"} == {S.env_name(k)
                                                                      for k in TS.GB300_ROLE_DEFAULTS[settings["role"]]}


def test_role_defaults_only_through_the_config():
    env = {}
    assert TS.apply(types.SimpleNamespace(llm_args=types.SimpleNamespace(kv_hooks_config=None)), environ=env) is None
    assert TS.apply(object(), environ=env) is None and env == {}
    env = {"TRTLLM_ATRIUM_ROLE": "gen"}  # (the environment's role picks the role's defaults)
    TS.apply(_engine({"role": "ctx"}), environ=env)
    assert env["TRTLLM_ATRIUM_ROLE"] == "gen" and "TRTLLM_ATRIUM_CHUNK_TOKENS" not in env
    with pytest.raises(ValueError, match="stage_gb"):
        TS.apply(_engine({"role": "ctx", "stage_gb": "1"}), environ={})



def test_an_empty_variable_counts_as_unset():
    env = {"TRTLLM_ATRIUM_STAGE_GIB": "", "TRTLLM_ATRIUM_LAND_HW": "0.5"}
    got = S.apply({"stage_gib": "16.5", "land_hw": "0.85"}, environ=env)
    assert got == {"TRTLLM_ATRIUM_STAGE_GIB": ("16.5", "config"), "TRTLLM_ATRIUM_LAND_HW": ("0.5", "env")}
    assert env["TRTLLM_ATRIUM_STAGE_GIB"] == "16.5"


def test_role_defaults_none_opts_out_of_the_gb300_defaults():
    env = {}
    got = TS.apply(_engine({"role": "ctx", "role_defaults": "none", "stage_gib": "16.5"}), environ=env)
    assert env == {"TRTLLM_ATRIUM": "1", "TRTLLM_ATRIUM_ROLE": "ctx", "TRTLLM_ATRIUM_STAGE_GIB": "16.5"}
    assert {src for _, src in got.values()} == {"config"}
    env = {}
    TS.apply(_engine({"role": "ctx", "role_defaults": "gb300"}), environ=env)
    assert env["TRTLLM_ATRIUM_CHUNK_TOKENS"] == "16384"
    with pytest.raises(ValueError, match="role_defaults"):
        TS.apply(_engine({"role": "ctx", "role_defaults": "vr"}), environ={})

ORDER = r'''
import json, os, sys, types
reads, at = [], {}
class Rec(type(os.environ)):
    def __getitem__(self, key):
        if isinstance(key, str) and key.startswith(("TRTLLM_ATRIUM", "ATRIUM_")):
            reads.append(key)
        return super().__getitem__(key)
os.environ.__class__ = Rec
from tensorrt_llm._torch.pyexecutor import kv_hooks
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import settings as TS
apply = TS.apply
def marked(executor, environ=None):
    at["reads"] = len(reads)
    at["loaded"] = sorted(m for m in sys.modules if ".experimental.atrium" in m)
    return apply(executor, environ)
TS.apply = marked
cfg = types.SimpleNamespace(hooks="atrium", settings={"role": "ctx", "stage_gib": "16.5"})
ex = types.SimpleNamespace(llm_args=types.SimpleNamespace(kv_hooks_config=cfg), kv_cache_manager=None)
try:
    kv_hooks.load(ex)
    err = None
except ValueError as e:
    err = str(e)
print(json.dumps({"reads": reads, "at": at, "err": err, "stage": os.environ.get("TRTLLM_ATRIUM_STAGE_GIB")}))
'''


def test_no_reader_runs_before_make_hooks_applies_the_config():
    """In a fresh process (TensorRT-LLM imported, then the hooks loaded from kv_hooks_config): until the adapter applies
    the settings, no TRTLLM_ATRIUM_* / ATRIUM_* variable is read (kv_hooks's own TRTLLM_ATRIUM switch aside) and no
    atrium module but the packages on the way and the settings modules is loaded; after it, the connector reads them
    (it stops at the fake executor's missing KV cache manager)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TRTLLM_ATRIUM", "ATRIUM_", "TRTLLM_KV_HOOKS"))}
    r = subprocess.run([sys.executable, "-c", ORDER], env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    early = out["reads"][:out["at"]["reads"]]
    assert set(early) <= {"TRTLLM_ATRIUM"}, early
    pkg = "tensorrt_llm._torch.pyexecutor.kv_cache.experimental"
    assert set(out["at"]["loaded"]) <= {pkg, f"{pkg}.atrium", f"{pkg}.atrium.adapters", f"{pkg}.atrium.adapters.trtllm",
                                        f"{pkg}.atrium.adapters.trtllm.settings", f"{pkg}.atrium.settings"}, out["at"]
    assert "TRTLLM_ATRIUM_ROLE" in out["reads"][out["at"]["reads"]:] and "KV cache manager v2" in out["err"]
    assert out["stage"] == "16.5"
