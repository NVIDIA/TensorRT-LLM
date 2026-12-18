# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The host daemon's settings as flags (hostd/daemon.py ``--set``): in the environment before its flags' defaults and
its platform code read them, an explicit variable winning; the directory's address of ``--service`` in the
environment too (the platform code tells the directory's node by it)."""
import os

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.hostd import daemon

#: a TEP deployment's host daemon environment, as --set flags
SETS = ["cgroup_margin_gib=16", "drop_cache_paths=/model:/dflash2", "hostd_allow_empty=1", "hostd_drop_cache=1",
        "host_numa_reserve_gib=80", "host_numa_reserve_gib_worker=40", "nic_gid_index=3"]
ENV = {"TRTLLM_ATRIUM_CGROUP_MARGIN_GIB": "16", "TRTLLM_ATRIUM_DROP_CACHE_PATHS": "/model:/dflash2",
       "TRTLLM_ATRIUM_HOSTD_ALLOW_EMPTY": "1", "TRTLLM_ATRIUM_HOSTD_DROP_CACHE": "1",
       "TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB": "80", "TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB_WORKER": "40",
       "TRTLLM_ATRIUM_NIC_GID_INDEX": "3", "TRTLLM_ATRIUM_SERVICE": "/logs/atrium.addr"}


class _Stop(Exception):
    pass


@pytest.fixture
def clean_env(monkeypatch):
    for k in [k for k in os.environ if k.startswith(("TRTLLM_ATRIUM", "ATRIUM_"))]:
        monkeypatch.delenv(k)
    yield
    for k in [k for k in os.environ if k.startswith(("TRTLLM_ATRIUM", "ATRIUM_"))]:
        os.environ.pop(k)  # (what main set; monkeypatch then restores what the process had)


def test_the_flags_give_the_environment_the_recipe_set(clean_env, monkeypatch):
    def stop():
        raise _Stop

    monkeypatch.setattr(daemon.topology, "host_name", stop)  # (main stops right after its flags)
    argv = ["--numa", "0", "--service", "/logs/atrium.addr"] + [x for kv in SETS for x in ("--set", kv)]
    with pytest.raises(_Stop):
        daemon.main(argv)
    assert {k: v for k, v in os.environ.items() if k.startswith(("TRTLLM_ATRIUM", "ATRIUM_"))} == ENV


def test_an_explicit_variable_wins_and_an_unknown_key_is_refused(clean_env, monkeypatch, capfd):
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB", "64")
    got = daemon.apply_set(["--numa", "0", "--set", "host_numa_reserve_gib=80", "--set", "hostd_allow_empty=1"])
    assert got == {"TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB": ("64", "env"),
                   "TRTLLM_ATRIUM_HOSTD_ALLOW_EMPTY": ("1", "config")}
    assert ("[atrium-hostd] settings from --set: 1 given, 1 kept from the environment "
            "['TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB']") in capfd.readouterr().out
    with pytest.raises(ValueError, match="host_numa_reserve"):
        daemon.apply_set(["--set", "host_numa_reserve=80"])
