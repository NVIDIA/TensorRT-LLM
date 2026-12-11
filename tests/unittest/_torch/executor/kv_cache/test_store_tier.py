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
"""Bring-up of the Mooncake store KV tier (``store_tier``) without GPU, SDK or KVCMv2.

Pins the knob parsing, every refusal, the provider ready files and the NUMA node's segment, the
capacity check over the ranks' allgather (also when one rank fails), the key stem, and the
runtime's attach, stats line and close order over the store level IO on the fake SDK; and with
striping, the stripe grammar, the quota split, the capacity check over shared providers and the
claim files that extend it across servers.
"""

from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache import store_tier

pytestmark = pytest.mark.cpu_only

GIB = 1 << 30
SEGMENTS = ("10.0.0.1:15001", "10.0.0.2:15002")


def write_store_config(path, protocol: str = "rdma", key_prefix: str = "trtllm-kv") -> str:
    path.write_text(
        "mooncake:\n"
        "  master_server_address: 10.0.0.1:50051\n"
        f"  protocol: {protocol}\n"
        "  device_name: mlx5_0\n"
        "blob:\n"
        f"  key_prefix: {key_prefix}\n"
    )
    return str(path)


def write_ready(path, segment_name: str, segment_bytes: int) -> str:
    path.write_text(
        json.dumps(
            {"segment_name": segment_name, "segment_ids": ["s"], "segment_bytes": segment_bytes}
        )
        + "\n"
    )
    return str(path)


@pytest.fixture
def env(tmp_path):
    ready = [
        write_ready(tmp_path / f"provider_s{i}.ready", name, 364 * GIB)
        for i, name in enumerate(SEGMENTS)
    ]
    return {
        store_tier.TIER_ENV: "mooncake",
        store_tier.CONFIG_ENV: write_store_config(tmp_path / "store.yaml"),
        store_tier.PROVIDERS_ENV: ",".join(ready),
        store_tier.GIB_ENV: "180",
        store_tier.WAIT_S_ENV: "5",
        "SLURM_JOB_ID": "12345",
    }


@pytest.fixture
def planning(monkeypatch):
    """No GPU, no torch and no collective: NUMA node 1, a recorded tier config, and an allgather
    that adds the other ranks' asks (``others``) and counts its calls."""
    state = SimpleNamespace(numa=1, others=[], gathers=[])
    monkeypatch.setattr(store_tier, "_gpu_numa_node", lambda: state.numa)
    monkeypatch.setattr(
        store_tier,
        "_make_tier_config",
        lambda quota, staging: SimpleNamespace(quota=quota, staging=staging, store="mooncake"),
    )

    def allgather(mapping, item):
        state.gathers.append(item)
        return [item, *state.others]

    monkeypatch.setattr(store_tier, "_allgather", allgather)
    monkeypatch.setattr(store_tier.socket, "gethostname", lambda: "host07.cluster.local")
    return state


MAPPING = SimpleNamespace(rank=2, world_size=4)


def plan(env, **overrides):
    arguments = dict(
        mapping=MAPPING,
        is_draft=False,
        is_estimating=False,
        local_host_quota=279 * GIB,
        codec_configured=False,
        has_disk_tier=False,
        has_remote_host_tier=False,
        env=env,
    )
    arguments.update(overrides)
    return store_tier.plan_tier(**arguments)


# ---- knobs and refusals -------------------------------------------------------------------------


@pytest.mark.parametrize("value, on", [("", False), ("0", False), (" ", False), ("mooncake", True)])
def test_tier_requested(value, on):
    assert store_tier.tier_requested({store_tier.TIER_ENV: value}) is on
    assert store_tier.tier_requested({}) is False


@pytest.mark.parametrize("value", ["1", "rdma", "Mooncake"])
def test_other_tier_values_are_refused(value):
    with pytest.raises(ValueError, match="TLLM_KV_STORE_TIER"):
        store_tier.tier_requested({store_tier.TIER_ENV: value})


def llm_args(**overrides):
    args = dict(
        kv_connector_config=None,
        kv_cache_config=SimpleNamespace(enable_kv_pool_rebalance=False),
    )
    args.update(overrides)
    return SimpleNamespace(**args)


def test_refuse_conflicts_is_silent_when_the_tier_is_off():
    store_tier.refuse_conflicts(
        llm_args(kv_connector_config=object()), {"TLLM_KV_REMOTE_HOST_TIER": "1"}
    )


def test_refuse_conflicts_passes_a_clean_configuration():
    store_tier.refuse_conflicts(llm_args(), {store_tier.TIER_ENV: "mooncake"})


@pytest.mark.parametrize(
    "extra_env, args, named",
    [
        ({"TLLM_KV_REMOTE_HOST_TIER": "1"}, {}, "TLLM_KV_REMOTE_HOST_TIER"),
        ({"TLLM_KV_REMOTE_HOST_LEND_GIB": "180"}, {}, "TLLM_KV_REMOTE_HOST_LEND_GIB"),
        ({}, {"kv_connector_config": object()}, "kv_connector_config"),
        (
            {},
            {"kv_cache_config": SimpleNamespace(enable_kv_pool_rebalance=True)},
            "enable_kv_pool_rebalance",
        ),
    ],
)
def test_refuse_conflicts(extra_env, args, named):
    with pytest.raises(ValueError, match=named):
        store_tier.refuse_conflicts(
            llm_args(**args), {store_tier.TIER_ENV: "mooncake", **extra_env}
        )


def test_refuse_conflicts_names_every_conflict():
    with pytest.raises(ValueError) as raised:
        store_tier.refuse_conflicts(
            llm_args(kv_connector_config=object()),
            {store_tier.TIER_ENV: "mooncake", "TLLM_KV_REMOTE_HOST_TIER": "1"},
        )
    message = str(raised.value)
    assert "TLLM_KV_REMOTE_HOST_TIER" in message
    assert "kv_connector_config" in message


def test_plan_is_none_when_off(planning):
    assert plan({}) is None
    assert planning.gathers == []


@pytest.mark.parametrize("which", ["is_draft", "is_estimating"])
def test_no_store_tier_on_the_draft_or_estimation_manager(env, planning, which):
    assert plan(env, **{which: True}) is None
    assert planning.gathers == []


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"codec_configured": True}, "cold-page codec"),
        ({"local_host_quota": 0}, "local host tier"),
        ({"has_disk_tier": True}, "disk tier"),
        ({"has_remote_host_tier": True}, "remote host tier"),
    ],
)
def test_plan_refusals(env, planning, overrides, match):
    with pytest.raises(ValueError, match=match):
        plan(env, **overrides)
    assert planning.gathers == [None]  # it still joined the allgather


@pytest.mark.parametrize(
    "change, match",
    [
        ({store_tier.CONFIG_ENV: ""}, "TLLM_KV_STORE_TIER_CONFIG"),
        ({store_tier.PROVIDERS_ENV: ""}, "TLLM_KV_STORE_TIER_PROVIDERS"),
        ({store_tier.PROVIDERS_ENV: "a.ready,,b.ready"}, "TLLM_KV_STORE_TIER_PROVIDERS"),
        ({store_tier.GIB_ENV: ""}, "TLLM_KV_STORE_TIER_GIB"),
        ({store_tier.GIB_ENV: "lots"}, "TLLM_KV_STORE_TIER_GIB"),
        ({store_tier.GIB_ENV: "0"}, "TLLM_KV_STORE_TIER_GIB"),
        ({store_tier.GIB_ENV: "0.001"}, "less than 2 MiB"),
        ({store_tier.RESERVE_GIB_ENV: "-1"}, "TLLM_KV_STORE_TIER_RESERVE_GIB"),
        ({store_tier.WAIT_S_ENV: "0"}, "TLLM_KV_STORE_TIER_WAIT_S"),
        ({store_tier.SLACK_ENV: "nan"}, "TLLM_KV_STORE_TIER_SLACK"),
        ({store_tier.PREALLOCATE_ENV: "yes"}, "TLLM_KV_STORE_TIER_PREALLOCATE"),
    ],
)
def test_bad_knobs_are_refused(env, planning, change, match):
    with pytest.raises(ValueError, match=match):
        plan({**env, **change})


@pytest.mark.parametrize(
    "name, text, match",
    [
        (store_tier.PUT_THREADS_ENV, "0", "between 1 and 32"),
        (store_tier.PUT_THREADS_ENV, "33", "between 1 and 32"),
        (store_tier.PUT_THREADS_ENV, "2.5", "not an integer"),
        (store_tier.PUT_THREADS_ENV, "many", "not an integer"),
        (store_tier.GET_THREADS_ENV, "0", "between 1 and 32"),
        (store_tier.GET_THREADS_ENV, "-1", "between 1 and 32"),
        (store_tier.ROWS_PER_CALL_ENV, "0", "between 1 and 4096"),
        (store_tier.ROWS_PER_CALL_ENV, "4097", "between 1 and 4096"),
        (store_tier.ROWS_PER_CALL_ENV, "1e3", "not an integer"),
        (store_tier.STAGING_GIB_ENV, "0", "must be positive"),
        (store_tier.STAGING_GIB_ENV, "-1", "must be positive"),
        (store_tier.STAGING_GIB_ENV, "nan", "must be positive"),
        (store_tier.STAGING_GIB_ENV, "big", "not a number"),
        (store_tier.STAGING_GIB_ENV, "0.001", "less than 2 MiB"),
        (store_tier.STAGING_GIB_ENV, "16.5", "exceeds 16 GiB"),
        (store_tier.RETRY_BUDGET_S_ENV, "-1", "must be >= 0"),
        (store_tier.RETRY_BUDGET_S_ENV, "nan", "must be >= 0"),
        (store_tier.RETRY_BUDGET_S_ENV, "inf", "must be finite"),
        (store_tier.RETRY_BUDGET_S_ENV, "soon", "not a number"),
        (store_tier.FAULT_MODE_ENV, "record", "must be one of abort, degrade"),
        (store_tier.FAULT_MODE_ENV, "DEGRADE", "must be one of abort, degrade"),
        (store_tier.BREAKER_S_ENV, "-0.5", "must be >= 0"),
    ],
)
def test_bad_io_knobs_are_refused(env, planning, name, text, match):
    with pytest.raises(ValueError, match=match) as raised:
        plan({**env, name: text})
    assert name in str(raised.value)
    assert planning.gathers == [None]  # it still joined the allgather


def test_tcp_is_for_tests_only(env, planning, tmp_path):
    env[store_tier.CONFIG_ENV] = write_store_config(tmp_path / "tcp.yaml", protocol="tcp")
    with pytest.raises(ValueError, match="TLLM_KV_STORE_TIER_ALLOW_TCP"):
        plan(env)
    env[store_tier.ALLOW_TCP_ENV] = "1"
    assert plan(env) is not None


# ---- the plan ------------------------------------------------------------------------------------


def test_a_plan(env, planning, monkeypatch):
    monkeypatch.setattr(store_tier.os, "getpid", lambda: 4242)
    result = plan({**env, store_tier.RESERVE_GIB_ENV: "1.5", store_tier.PREALLOCATE_ENV: "0"})
    assert result.quota_bytes == 180 * GIB
    assert result.tier_config.quota == 180 * GIB
    assert result.reserve_bytes == int(1.5 * GIB)
    assert result.key_stem == "trtllm-kv/kvl/v1/12345.host07.4242/r2"
    assert result.numa_node == 1 and result.preferred_segment == SEGMENTS[1]
    assert result.store_config_path == env[store_tier.CONFIG_ENV]
    assert result.preallocate is False
    assert planning.gathers == [(SEGMENTS[1], 180 * GIB)]


def test_defaults(env, planning):
    result = plan(env)
    assert result.reserve_bytes == 2 * GIB
    assert result.preallocate is True
    assert (result.put_threads, result.get_threads, result.rows_per_call) == (3, 2, 256)
    assert result.staging_bytes == 0 and result.tier_config.staging == 0
    assert (result.fault_mode, result.retry_budget_s, result.breaker_s) == ("abort", 5.0, 30.0)


def test_fault_knobs(env, planning):
    result = plan(
        {
            **env,
            store_tier.FAULT_MODE_ENV: " degrade ",
            store_tier.RETRY_BUDGET_S_ENV: "20",
            store_tier.BREAKER_S_ENV: "0",
        }
    )
    assert (result.fault_mode, result.retry_budget_s, result.breaker_s) == ("degrade", 20.0, 0.0)
    result = plan({**env, store_tier.FAULT_MODE_ENV: "abort", store_tier.RETRY_BUDGET_S_ENV: " "})
    assert (result.fault_mode, result.retry_budget_s) == ("abort", 5.0)


def test_a_breaker_without_degrade_is_warned_about(env, planning, monkeypatch):
    warnings = []
    monkeypatch.setattr(store_tier.logger, "warning", warnings.append)
    assert plan({**env, store_tier.BREAKER_S_ENV: "10"}).fault_mode == "abort"
    assert any("TLLM_KV_STORE_TIER_BREAKER_S has no effect" in line for line in warnings)


def test_empty_io_knobs_keep_the_defaults(env, planning):
    names = (
        store_tier.PUT_THREADS_ENV,
        store_tier.GET_THREADS_ENV,
        store_tier.ROWS_PER_CALL_ENV,
        store_tier.STAGING_GIB_ENV,
    )
    result = plan({**env, **{name: " " for name in names}})
    assert (result.put_threads, result.get_threads, result.rows_per_call) == (3, 2, 256)
    assert result.staging_bytes == 0


def test_io_knobs(env, planning):
    result = plan(
        {
            **env,
            store_tier.PUT_THREADS_ENV: "8",
            store_tier.GET_THREADS_ENV: " 4 ",
            store_tier.ROWS_PER_CALL_ENV: "4096",
            store_tier.STAGING_GIB_ENV: "1.5",
        }
    )
    assert (result.put_threads, result.get_threads, result.rows_per_call) == (8, 4, 4096)
    assert result.staging_bytes == 1536 << 20
    assert result.tier_config.staging == 1536 << 20


def test_the_staging_ring_is_whole_2_mib_granules(env, planning):
    result = plan({**env, store_tier.STAGING_GIB_ENV: "0.0625001"})
    assert result.staging_bytes == 64 << 20


def test_the_tier_config_carries_the_staging_bytes():
    pytest.importorskip("tensorrt_llm.runtime.kv_cache_manager_v2")
    config = store_tier._make_tier_config(GIB, 256 << 20)
    assert config.quota == GIB and config.path == ""
    assert config.store.label == "mooncake" and config.store.staging_bytes == 256 << 20
    assert store_tier._make_tier_config(GIB, 0).store.staging_bytes == 0


def test_the_quota_is_whole_2_mib_granules(env, planning):
    result = plan({**env, store_tier.GIB_ENV: "1.0001"})
    assert result.quota_bytes == GIB


@pytest.mark.parametrize(
    "extra, expected",
    [
        ({}, 0),
        ({"TLLM_KV_STORE_TIER": "mooncake"}, 0),
        ({"TLLM_KV_STORE_TIER": "mooncake", "TLLM_KV_STORE_TIER_GIB": "1.0001"}, GIB),
        ({"TLLM_KV_STORE_TIER": "mooncake", "TLLM_KV_STORE_TIER_GIB": "600"}, 600 * GIB),
        ({"TLLM_KV_STORE_TIER": "mooncake", "TLLM_KV_STORE_TIER_GIB": "lots"}, 0),
        ({"TLLM_KV_STORE_TIER": "rdma", "TLLM_KV_STORE_TIER_GIB": "600"}, 0),
        ({"TLLM_KV_STORE_TIER_GIB": "600"}, 0),
    ],
)
def test_planned_quota_bytes(extra, expected):
    """The quota the plan will have, before planning; 0 when off or unparsable."""
    assert store_tier.planned_quota_bytes(extra) == expected


def test_key_stem_without_a_slurm_job(monkeypatch):
    monkeypatch.setattr(store_tier.socket, "gethostname", lambda: "host_a.b")
    monkeypatch.setattr(store_tier.os, "getpid", lambda: 7)
    assert store_tier.key_stem("kp", 0, {}) == "kp/kvl/v1/local.host_a.7/r0"
    assert store_tier.key_stem("kp", 3, {"SLURM_JOB_ID": "9 9"}) == "kp/kvl/v1/9-9.host_a.7/r3"


@pytest.mark.parametrize("numa, expected", [(0, SEGMENTS[0]), (1, SEGMENTS[1])])
def test_the_segment_follows_the_gpu_numa_node(env, planning, numa, expected):
    planning.numa = numa
    result = plan(env)
    assert result.numa_node == numa and result.preferred_segment == expected


@pytest.mark.parametrize("numa", [2, None])
def test_a_rank_without_a_provider_on_its_numa_node_is_refused(env, planning, numa):
    planning.numa = numa
    with pytest.raises(ValueError, match="TLLM_KV_STORE_TIER_SEGMENT"):
        plan(env)
    # Joined the allgather all the same, so no other rank waits for it.
    assert planning.gathers == [None]


def test_the_segment_override_wins_and_must_name_a_provider(env, planning):
    planning.numa = None
    env[store_tier.SEGMENT_ENV] = SEGMENTS[1]
    assert plan(env).preferred_segment == SEGMENTS[1]
    env[store_tier.SEGMENT_ENV] = "10.0.0.9:15001"
    with pytest.raises(ValueError, match="none of the providers"):
        plan(env)


def test_one_provider_and_an_unknown_numa_node_lets_the_master_place(env, planning, tmp_path):
    planning.numa = None
    env[store_tier.PROVIDERS_ENV] = write_ready(tmp_path / "only.ready", SEGMENTS[0], 728 * GIB)
    assert plan(env).preferred_segment is None


@pytest.mark.parametrize(
    "line, match",
    [
        ("  global_segment_size: 1073741824\n", "global_segment_size"),
        ("  local_buffer_size: 1073741824\n", "local_buffer_size"),
    ],
)
def test_ctx_store_configs_that_pin_memory_are_refused(env, planning, tmp_path, line, match):
    path = tmp_path / "pinning.yaml"
    write_store_config(path)
    path.write_text(path.read_text().replace("  protocol: rdma\n", "  protocol: rdma\n" + line))
    env[store_tier.CONFIG_ENV] = str(path)
    with pytest.raises(ValueError, match=match):
        plan(env)


def test_glog_v_is_warned_about(env, planning, monkeypatch):
    warnings = []
    monkeypatch.setattr(store_tier.logger, "warning", warnings.append)
    env["GLOG_v"] = "1"
    assert plan(env) is not None
    assert any("GLOG_v=1" in line for line in warnings)


def test_missing_ready_files_time_out(env, planning, monkeypatch, tmp_path):
    monkeypatch.setattr(store_tier, "_POLL_S", 0.001)
    env[store_tier.PROVIDERS_ENV] += f",{tmp_path / 'absent.ready'}"
    env[store_tier.WAIT_S_ENV] = "0.05"
    with pytest.raises(TimeoutError, match="absent.ready"):
        plan(env)
    assert planning.gathers == [None]


def test_a_malformed_ready_file_is_refused(env, planning, tmp_path):
    bad = tmp_path / "bad.ready"
    bad.write_text('{"segment_name": "", "segment_bytes": 1}')
    env[store_tier.PROVIDERS_ENV] = str(bad)
    with pytest.raises(ValueError, match="segment_name"):
        plan(env)


def test_ready_files_that_appear_later_are_waited_for(env, planning, monkeypatch, tmp_path):
    late = tmp_path / "late.ready"
    env[store_tier.PROVIDERS_ENV] = f"{env[store_tier.PROVIDERS_ENV].split(',')[0]},{late}"
    polls = []

    def sleep(seconds):
        polls.append(seconds)
        if len(polls) == 3:
            write_ready(late, SEGMENTS[1], 364 * GIB)

    monkeypatch.setattr(store_tier.time, "sleep", sleep)
    result = plan(env)
    assert len(polls) == 3 and result.preferred_segment == SEGMENTS[1]


# ---- capacity -------------------------------------------------------------------------------------


def test_two_ranks_of_180_gib_fit_a_364_gib_provider_at_one_percent_slack(env, planning):
    planning.others = [(SEGMENTS[1], 180 * GIB), (SEGMENTS[0], 180 * GIB), (SEGMENTS[0], 180 * GIB)]
    assert plan(env) is not None


def test_two_ranks_of_180_gib_overcommit_a_360_gib_provider(env, planning, tmp_path):
    ready = [
        write_ready(tmp_path / f"small_s{i}.ready", name, 360 * GIB)
        for i, name in enumerate(SEGMENTS)
    ]
    env[store_tier.PROVIDERS_ENV] = ",".join(ready)
    planning.others = [(SEGMENTS[1], 180 * GIB)]
    with pytest.raises(ValueError, match=f"segment {SEGMENTS[1]}"):
        plan(env)
    env[store_tier.GIB_ENV] = "178"
    planning.others = [(SEGMENTS[1], 178 * GIB)]
    assert plan(env) is not None


def test_ranks_without_a_segment_count_against_the_total(env, planning, tmp_path):
    planning.numa = None  # admitted with a single provider only
    env[store_tier.PROVIDERS_ENV] = write_ready(tmp_path / "only.ready", SEGMENTS[0], 728 * GIB)
    planning.others = [(None, 180 * GIB)] * 3
    assert plan(env) is not None  # 4 x 180 GiB x 1.01 fit 728 GiB
    planning.others = [(None, 180 * GIB)] * 4
    with pytest.raises(ValueError, match="in all"):
        plan(env)


def test_a_failure_on_another_rank_raises_here(env, planning):
    planning.others = [None]
    with pytest.raises(RuntimeError, match="another rank"):
        plan(env)


def test_check_capacity_refuses_an_unknown_segment():
    with pytest.raises(ValueError, match="no provider lists it"):
        store_tier.check_capacity([("x:1", GIB)], {"y:2": 4 * GIB}, 0.0)


# ---- striping (TLLM_KV_STORE_TIER_STRIPE) ------------------------------------------------------------

# Two providers per NUMA node: entry i of the list is the stripe of NUMA node i.
STRIPES = (("10.0.0.1:15001", "10.0.0.3:15001"), ("10.0.0.2:15002", "10.0.0.4:15002"))


@pytest.fixture
def stripe_env(env, tmp_path):
    groups = [
        "|".join(
            write_ready(tmp_path / f"stripe_s{numa}_{i}.ready", name, 364 * GIB)
            for i, name in enumerate(names)
        )
        for numa, names in enumerate(STRIPES)
    ]
    return {**env, store_tier.PROVIDERS_ENV: ",".join(groups), store_tier.STRIPE_ENV: "1"}


def test_a_plan_without_striping_has_no_stripe(env, planning):
    result = plan(env)
    assert (result.stripe_segments, result.stripe_weights, result.stripe_bytes) == ((), (), ())


def test_a_striped_plan_splits_the_quota_over_the_numa_nodes_stripe(stripe_env, planning):
    result = plan(stripe_env)
    assert result.preferred_segment is None
    assert result.stripe_segments == STRIPES[1]
    assert result.stripe_weights == (364 * GIB, 364 * GIB)
    assert result.stripe_bytes == (90 * GIB, 90 * GIB)
    assert result.quota_bytes == 180 * GIB
    assert planning.gathers == [[(STRIPES[1][0], 90 * GIB), (STRIPES[1][1], 90 * GIB)]]


def test_a_striped_plan_keeps_the_fault_knobs(stripe_env, planning, monkeypatch):
    # Striping and the degrade fault mode are independent knobs: the striped plan carries the
    # fault mode too, and logs the degrade line like an unstriped plan.
    lines = []
    monkeypatch.setattr(store_tier.logger, "info", lines.append)
    result = plan(
        {
            **stripe_env,
            store_tier.FAULT_MODE_ENV: "degrade",
            store_tier.RETRY_BUDGET_S_ENV: "20",
            store_tier.BREAKER_S_ENV: "12",
        }
    )
    assert result.stripe_segments == STRIPES[1]
    assert (result.fault_mode, result.retry_budget_s, result.breaker_s) == ("degrade", 20.0, 12.0)
    assert sum("fault mode degrade" in line for line in lines) == 1
    lines.clear()
    assert plan(stripe_env).fault_mode == "abort"
    assert not any("fault mode" in line for line in lines)


def test_the_stripe_follows_the_provider_bytes(stripe_env, planning, tmp_path):
    big = write_ready(tmp_path / "big.ready", "10.0.0.5:1", 300 * GIB)
    small = write_ready(tmp_path / "small.ready", "10.0.0.6:1", 100 * GIB)
    stripe_env[store_tier.PROVIDERS_ENV] = f"{big}|{small}"
    planning.numa = None  # one stripe listed: every rank takes it
    result = plan(stripe_env)
    assert result.stripe_segments == ("10.0.0.5:1", "10.0.0.6:1")
    assert result.stripe_bytes == (135 * GIB, 45 * GIB)


def test_split_quota_sums_to_the_quota():
    assert store_tier._split_quota(10, (1, 1, 1)) == (4, 3, 3)
    assert store_tier._split_quota(7, (2, 1)) == (5, 2)
    assert sum(store_tier._split_quota(180 * GIB + 1, (391, 477, 300))) == 180 * GIB + 1


def test_striped_ranks_share_the_capacity_check(stripe_env, planning):
    mine = [(STRIPES[1][0], 90 * GIB), (STRIPES[1][1], 90 * GIB)]
    planning.others = [mine] * 3  # four ranks of 90 GiB on each NUMA node 1 provider
    assert plan(stripe_env) is not None
    planning.others = [mine] * 4
    with pytest.raises(ValueError, match=f"segment {STRIPES[1][0]}"):
        plan(stripe_env)


def test_a_stripe_needs_a_stripe_for_its_numa_node_among_several(stripe_env, planning):
    planning.numa = None
    with pytest.raises(ValueError, match="no stripe for NUMA node None among 2"):
        plan(stripe_env)
    assert planning.gathers == [None]


def test_the_stripe_override_names_providers(stripe_env, planning):
    stripe_env[store_tier.SEGMENT_ENV] = f"{STRIPES[0][1]}|{STRIPES[1][0]}"
    assert plan(stripe_env).stripe_segments == (STRIPES[0][1], STRIPES[1][0])
    stripe_env[store_tier.SEGMENT_ENV] = f"{STRIPES[0][1]}|10.9.9.9:1"
    with pytest.raises(ValueError, match="none of the providers"):
        plan(stripe_env)


def test_a_stripe_naming_a_segment_twice_is_refused(stripe_env, planning, tmp_path):
    ready = write_ready(tmp_path / "one.ready", "10.0.0.7:1", 364 * GIB)
    stripe_env[store_tier.PROVIDERS_ENV] = f"{ready}|{ready}"
    with pytest.raises(ValueError, match="names a segment twice"):
        plan(stripe_env)


def test_a_provider_in_two_stripes_counts_once(stripe_env, planning, tmp_path):
    shared = write_ready(tmp_path / "shared.ready", "10.0.0.7:1", 364 * GIB)
    stripe_env[store_tier.PROVIDERS_ENV] = f"{shared},{shared}"
    planning.others = [[("10.0.0.7:1", 180 * GIB)]]  # the rank on the other NUMA node
    assert plan(stripe_env) is not None  # 2 x 180 GiB x 1.01 fit 364 GiB
    planning.others = [[("10.0.0.7:1", 180 * GIB)]] * 2
    with pytest.raises(ValueError, match="segment 10.0.0.7:1"):
        plan(stripe_env)


def test_two_ready_files_disagreeing_on_a_segment_are_refused(stripe_env, planning, tmp_path):
    first = write_ready(tmp_path / "a.ready", "10.0.0.7:1", 364 * GIB)
    second = write_ready(tmp_path / "b.ready", "10.0.0.7:1", 200 * GIB)
    stripe_env[store_tier.PROVIDERS_ENV] = f"{first},{second}"
    with pytest.raises(ValueError, match="another ready file"):
        plan(stripe_env)


@pytest.mark.parametrize(
    "name, text, match",
    [
        (store_tier.STRIPE_ENV, "2", "must be 0 or 1"),
        (store_tier.STRIPE_SERVERS_ENV, "0", "between 1 and 1024"),
        (store_tier.STRIPE_SERVERS_ENV, "two", "not an integer"),
        (store_tier.PROVIDERS_ENV, "a.ready|", "stripe"),
        (store_tier.PROVIDERS_ENV, "a.ready,", "stripe"),
    ],
)
def test_bad_stripe_knobs_are_refused(stripe_env, planning, name, text, match):
    with pytest.raises(ValueError, match=match):
        plan({**stripe_env, name: text})
    assert planning.gathers == [None]  # it still joined the allgather


@pytest.mark.parametrize(
    "name, text", [(store_tier.STRIPE_SERVERS_ENV, "4"), (store_tier.STRIPE_CLAIMS_DIR_ENV, "/x")]
)
def test_striping_knobs_without_the_stripe_are_refused(env, planning, name, text):
    with pytest.raises(ValueError, match=f"{name} apply only with {store_tier.STRIPE_ENV}=1"):
        plan({**env, name: text})
    assert planning.gathers == [None]  # it still joined the allgather
    with pytest.raises(ValueError, match="apply only with"):
        plan({**env, name: text, store_tier.STRIPE_ENV: "0"})


def test_the_asks_are_told_apart_by_shape():
    gathered = [
        ("a:1", 1),
        [("b:2", 2), ("c:3", 3)],
        ["a:1", 4],  # an unstriped ask a transport turned into a list
        (None, 5),
        [["d:4", 6]],
    ]
    assert store_tier._asks_of(gathered) == [
        ("a:1", 1),
        ("b:2", 2),
        ("c:3", 3),
        ("a:1", 4),
        (None, 5),
        ("d:4", 6),
    ]


# ---- striping across servers (TLLM_KV_STORE_TIER_STRIPE_SERVERS) ------------------------------------

RANK0 = SimpleNamespace(rank=0, world_size=1)


def write_claim(directory, server: str, asks: dict) -> None:
    directory.mkdir(exist_ok=True)
    (directory / f"{server}.json").write_text(json.dumps({"server": server, "asks": asks}))


@pytest.fixture
def claims_env(stripe_env, tmp_path, monkeypatch):
    monkeypatch.setattr(store_tier, "_POLL_S", 0.01)
    monkeypatch.setattr(store_tier.os, "getpid", lambda: 4242)
    return {
        **stripe_env,
        store_tier.STRIPE_SERVERS_ENV: "2",
        store_tier.STRIPE_CLAIMS_DIR_ENV: str(tmp_path / "claims"),
    }


def test_rank_0_publishes_its_servers_claim_and_counts_the_others(claims_env, planning, tmp_path):
    write_claim(tmp_path / "claims", "12345.host09.77", {STRIPES[1][0]: 180 * GIB})
    write_claim(tmp_path / "claims", "99999.host01.1", {STRIPES[1][0]: 999 * GIB})  # another job
    assert plan(claims_env, mapping=RANK0) is not None
    mine = json.loads((tmp_path / "claims" / "12345.host07.4242.json").read_text())
    assert mine == {
        "server": "12345.host07.4242",
        "asks": {STRIPES[1][0]: 90 * GIB, STRIPES[1][1]: 90 * GIB},
    }
    assert planning.gathers[1] is None  # every rank joins the verdict
    assert not [p for p in (tmp_path / "claims").iterdir() if p.name.endswith(".tmp")]


def test_the_claims_of_all_servers_must_fit(claims_env, planning, tmp_path):
    write_claim(tmp_path / "claims", "12345.host09.77", {STRIPES[1][0]: 300 * GIB})
    with pytest.raises(ValueError, match=f"segment {STRIPES[1][0]}"):
        plan(claims_env, mapping=RANK0)
    assert planning.gathers[1].startswith("ValueError(")


def test_other_ranks_only_read_the_claims(claims_env, planning, tmp_path):
    write_claim(tmp_path / "claims", "12345.host07.4242", {STRIPES[1][0]: 90 * GIB})
    write_claim(tmp_path / "claims", "12345.host09.77", {STRIPES[1][0]: 90 * GIB})
    assert plan(claims_env) is not None  # rank 2
    assert sorted(p.name for p in (tmp_path / "claims").iterdir()) == [
        "12345.host07.4242.json",
        "12345.host09.77.json",
    ]


def test_more_claims_than_servers_all_count(claims_env, planning, tmp_path):
    # e.g. a server that ended without a clean shutdown: its objects still hold provider memory
    for host in ("host09", "host10"):
        write_claim(tmp_path / "claims", f"12345.{host}.77", {STRIPES[1][0]: 140 * GIB})
    # Any two claims fit (90 + 140 GiB); all three (90 + 280 GiB) do not.
    with pytest.raises(ValueError, match=f"segment {STRIPES[1][0]}"):
        plan(claims_env, mapping=RANK0)


def test_missing_claims_time_out_on_every_rank(claims_env, planning):
    claims_env[store_tier.WAIT_S_ENV] = "0.05"
    with pytest.raises(TimeoutError, match="1 of 2 servers' claims"):
        plan(claims_env, mapping=RANK0)
    assert planning.gathers[1].startswith("TimeoutError(")


def test_a_malformed_claim_is_refused(claims_env, planning, tmp_path):
    (tmp_path / "claims").mkdir()
    (tmp_path / "claims" / "12345.host09.77.json").write_text('{"asks": {"x": -1}}')
    with pytest.raises(ValueError, match="no asks of segment name to bytes"):
        plan(claims_env, mapping=RANK0)


def test_a_failed_claims_check_on_another_rank_raises_here(
    claims_env, planning, tmp_path, monkeypatch
):
    write_claim(tmp_path / "claims", "12345.host09.77", {STRIPES[1][0]: 90 * GIB})
    calls = []

    def allgather(mapping, item):
        calls.append(item)
        return [item] if len(calls) == 1 else [item, "TimeoutError('late')"]

    monkeypatch.setattr(store_tier, "_allgather", allgather)
    with pytest.raises(RuntimeError, match="failed on another rank: TimeoutError"):
        plan(claims_env, mapping=RANK0)


def test_the_claims_go_next_to_the_first_ready_file_by_default(claims_env, planning, tmp_path):
    del claims_env[store_tier.STRIPE_CLAIMS_DIR_ENV]
    claims = tmp_path / store_tier.CLAIMS_DIR_NAME
    write_claim(claims, "12345.host09.77", {STRIPES[1][0]: 90 * GIB})
    assert plan(claims_env, mapping=RANK0) is not None
    assert (claims / "12345.host07.4242.json").exists()


def test_one_server_needs_no_claims(stripe_env, planning, tmp_path):
    stripe_env[store_tier.STRIPE_CLAIMS_DIR_ENV] = str(tmp_path / "claims")
    assert plan(stripe_env, mapping=RANK0) is not None
    assert not (tmp_path / "claims").exists()
    assert len(planning.gathers) == 1


# ---- the runtime -----------------------------------------------------------------------------------

store_worker = None
try:  # the attach tests need the store worker module built with the store level IO
    import tensorrt_llm.mooncake_store_worker as store_worker
except ImportError:
    pass
needs_worker = pytest.mark.skipif(
    store_worker is None or not hasattr(store_worker, "StoreLevelIo"),
    reason="the store worker module with StoreLevelIo is not built",
)


class FakeClientStore:
    """Stands in for the opened ``MooncakeDistributedStore``."""

    def __init__(self, log):
        self.log = log

    def _get_pyclient_capsule(self):
        return "capsule"

    def close(self):
        self.log.append("store.close")


class FakeImpl:
    """KVCMv2's side of the attach: registers a host range and configures two pool groups."""

    def __init__(self, holder, log, fail: bool = False):
        self.holder, self.log, self.fail = holder, log, fail
        self.level_stats = {
            "level": 2,
            "demoted_bytes": 0,
            "promoted_bytes": 0,
            "promoted_to_gpu_pages": 0,
            "prefetched_pages": 0,
            "reserve_evicted_slots": 0,
        }
        from _torch.executor.kv_cache.store_level_fakes import HostBuffer

        self.host = HostBuffer(1 << 16)

    def attach_store_level_io(self, table, owner):
        io = self.holder.io
        assert table == io.table_address()
        assert owner is io  # the manager keeps the table's owner alive
        assert io._test_register(self.host.address, self.host.nbytes) == 0
        assert io._test_configure([256, 704], [8, 2]) == 0
        if self.fail:  # as a step after the objects were created would
            raise RuntimeError("store level: configure failed with -200")
        self.log.append("attach")

    def get_store_level_stats(self):
        return dict(self.level_stats)

    def detach_store_level_io(self, timeout_s):
        self.log.append("detach")
        self.level_stats["io_attached"] = 0


@pytest.fixture
def runtime_parts(monkeypatch):
    from _torch.executor.kv_cache.store_level_fakes import FakeStoreLevelSdk

    log, holder, sdk = [], SimpleNamespace(io=None), FakeStoreLevelSdk()

    def make_io(capsule, key_stem, preferred_segments, **options):
        assert capsule == "capsule"
        holder.io = store_worker.StoreLevelIo.over_sdk_object(
            sdk, key_stem, preferred_segments, **options
        )
        holder.options = options
        return holder.io

    module = SimpleNamespace(StoreLevelIo=make_io)
    monkeypatch.setattr(store_tier, "_require_store_worker", lambda: module)
    monkeypatch.setattr(store_tier, "_open_sdk", lambda path: FakeClientStore(log))
    the_plan = store_tier.StorePlan(
        tier_config=None,
        quota_bytes=GIB,
        reserve_bytes=2 * GIB,
        key_stem="trtllm-kv/kvl/v1/1.h.2/r0",
        numa_node=0,
        preferred_segment=SEGMENTS[0],
        store_config_path="unused.yaml",
        preallocate=True,
    )
    return SimpleNamespace(log=log, holder=holder, sdk=sdk, plan=the_plan)


@needs_worker
def test_attach_registers_preallocates_and_logs(runtime_parts, monkeypatch):
    lines = []
    monkeypatch.setattr(store_tier.logger, "info", lines.append)
    impl = FakeImpl(runtime_parts.holder, runtime_parts.log)
    runtime = store_tier.StoreTierRuntime.attach(runtime_parts.plan, impl, MAPPING)
    assert runtime_parts.log == ["attach"]
    assert runtime_parts.holder.options == {
        "preallocate": True,
        "put_threads": 3,
        "get_threads": 2,
        "rows_per_call": 256,
    }
    assert len(runtime_parts.sdk.objects) == 10
    assert all(o.preferred_segments == (SEGMENTS[0],) for o in runtime_parts.sdk.objects.values())
    (line,) = lines
    assert line.startswith("[store_tier] rank=2 numa=0 segment=10.0.0.1:15001 quota=1.00 GiB")
    assert "slots=8/2" in line and "key_stem=trtllm-kv/kvl/v1/1.h.2/r0" in line
    assert "put_threads=3 get_threads=2 rows_per_call=256 staging=default" in line
    runtime.close()


@needs_worker
def test_attach_passes_the_io_knobs_and_logs_them(runtime_parts, monkeypatch):
    lines = []
    monkeypatch.setattr(store_tier.logger, "info", lines.append)
    the_plan = dataclasses.replace(
        runtime_parts.plan, put_threads=6, get_threads=1, rows_per_call=64, staging_bytes=GIB
    )
    impl = FakeImpl(runtime_parts.holder, runtime_parts.log)
    runtime = store_tier.StoreTierRuntime.attach(the_plan, impl, MAPPING)
    assert runtime_parts.holder.options == {
        "preallocate": True,
        "put_threads": 6,
        "get_threads": 1,
        "rows_per_call": 64,
    }
    assert len(runtime_parts.sdk.objects) == 10
    (line,) = lines
    assert "put_threads=6 get_threads=1 rows_per_call=64 staging=1024 MiB" in line
    runtime.close()


@needs_worker
def test_attach_in_degrade_mode_passes_the_fault_knobs(runtime_parts):
    the_plan = dataclasses.replace(
        runtime_parts.plan, fault_mode="degrade", breaker_s=12.0, retry_budget_s=20.0
    )
    impl = FakeImpl(runtime_parts.holder, runtime_parts.log)
    impl.level_stats["fault_degrade"] = 1
    runtime = store_tier.StoreTierRuntime.attach(the_plan, impl, MAPPING)
    assert runtime_parts.holder.options == {
        "preallocate": True,
        "put_threads": 3,
        "get_threads": 2,
        "rows_per_call": 256,
        "retry_budget_s": 20.0,
        "fatal_mode": "degrade",
        "breaker_s": 12.0,
    }
    runtime.close()


@needs_worker
def test_attach_in_degrade_mode_refuses_a_manager_that_does_not_degrade(runtime_parts):
    the_plan = dataclasses.replace(runtime_parts.plan, fault_mode="degrade")
    impl = FakeImpl(runtime_parts.holder, runtime_parts.log)  # reports no fault_degrade
    impl.level_stats["io_attached"] = 1
    with pytest.raises(RuntimeError, match="does not"):
        store_tier.StoreTierRuntime.attach(the_plan, impl, MAPPING)
    assert runtime_parts.log == ["attach", "detach", "store.close"]  # abandoned in order
    assert runtime_parts.sdk.objects == {}


@needs_worker
def test_the_stats_line_carries_the_degrade_counters(runtime_parts, monkeypatch):
    from _torch.executor.kv_cache.store_level_fakes import NO_AVAILABLE_HANDLE, DoneWords

    the_plan = dataclasses.replace(runtime_parts.plan, fault_mode="degrade", breaker_s=0.0)
    impl = FakeImpl(runtime_parts.holder, runtime_parts.log)
    impl.level_stats.update(fault_degrade=1, failed_put_ops=1, unreadable_matches=7)
    runtime = store_tier.StoreTierRuntime.attach(the_plan, impl, MAPPING)
    io, words = runtime_parts.holder.io, DoneWords()
    runtime_parts.sdk.script("batch_upsert_from", [NO_AVAILABLE_HANDLE])
    io._test_submit(1, [(0, 3, impl.host.address)], words.address(0), 1, 1)
    assert words.wait(0, 1 | 0x40000000)  # TLLM_KV_STORE_DONE_FAILED
    lines, warnings = [], []
    monkeypatch.setattr(store_tier.logger, "info", lines.append)
    monkeypatch.setattr(store_tier.logger, "warning", warnings.append)
    runtime.maybe_log(0.0, force=True)
    (line,) = lines
    assert "degrade_events=1 lost_slots=1 put_rows_lost=1 get_rows_failed=0" in line
    assert "failed_put_ops=1 failed_get_ops=0 unreadable_matches=7" in line
    (warning,) = warnings
    assert "1 new store degrade event(s)" in warning
    runtime.maybe_log(1.0, force=True)
    assert len(warnings) == 1  # nothing new
    runtime.close()


@needs_worker
def test_the_default_stats_line_has_no_degrade_counters(runtime_parts, monkeypatch):
    impl = FakeImpl(runtime_parts.holder, runtime_parts.log)
    runtime = store_tier.StoreTierRuntime.attach(runtime_parts.plan, impl, MAPPING)
    lines = []
    monkeypatch.setattr(store_tier.logger, "info", lines.append)
    runtime.maybe_log(0.0, force=True)
    (line,) = lines
    assert "degrade_events" not in line and line.endswith("parked_streams=0")
    runtime.close()


@needs_worker
def test_attach_stripes_the_objects_and_logs_the_shares(runtime_parts, monkeypatch):
    lines = []
    monkeypatch.setattr(store_tier.logger, "info", lines.append)
    the_plan = dataclasses.replace(
        runtime_parts.plan,
        preferred_segment=None,
        stripe_segments=SEGMENTS,
        stripe_weights=(364 * GIB, 364 * GIB),
        stripe_bytes=(GIB // 2, GIB // 2),
    )
    impl = FakeImpl(runtime_parts.holder, runtime_parts.log)
    runtime = store_tier.StoreTierRuntime.attach(the_plan, impl, MAPPING)
    assert runtime_parts.holder.options == {
        "preallocate": True,
        "put_threads": 3,
        "get_threads": 2,
        "rows_per_call": 256,
        "stripe_segments": list(SEGMENTS),
        "stripe_weights": [364 * GIB, 364 * GIB],
    }
    objects = runtime_parts.sdk.objects
    assert len(objects) == 10
    for name, obj in objects.items():
        slot = int(name.rsplit("/", 1)[1], 16)
        assert obj.preferred_segments == (SEGMENTS[slot % 2],)  # equal weights alternate
    (line,) = lines
    assert f"segment=stripe({SEGMENTS[0]}=5/{SEGMENTS[1]}=5) quota=1.00 GiB" in line
    runtime.close()


@needs_worker
def test_attach_stripes_in_degrade_mode_passes_both_option_sets(runtime_parts):
    the_plan = dataclasses.replace(
        runtime_parts.plan,
        preferred_segment=None,
        stripe_segments=SEGMENTS,
        stripe_weights=(364 * GIB, 364 * GIB),
        stripe_bytes=(GIB // 2, GIB // 2),
        fault_mode="degrade",
        breaker_s=12.0,
    )
    impl = FakeImpl(runtime_parts.holder, runtime_parts.log)
    impl.level_stats["fault_degrade"] = 1
    runtime = store_tier.StoreTierRuntime.attach(the_plan, impl, MAPPING)
    assert runtime_parts.holder.options == {
        "preallocate": True,
        "put_threads": 3,
        "get_threads": 2,
        "rows_per_call": 256,
        "fatal_mode": "degrade",
        "breaker_s": 12.0,
        "stripe_segments": list(SEGMENTS),
        "stripe_weights": [364 * GIB, 364 * GIB],
    }
    assert len(runtime_parts.sdk.objects) == 10
    runtime.close()


@needs_worker
def test_close_removes_the_objects_then_closes_the_io_and_the_client(runtime_parts):
    impl = FakeImpl(runtime_parts.holder, runtime_parts.log)
    runtime = store_tier.StoreTierRuntime.attach(runtime_parts.plan, impl, MAPPING)
    other = "trtllm-kv/kvl/v1/1.h.3/r0/g0/0"
    runtime_parts.sdk.objects[other] = next(iter(runtime_parts.sdk.objects.values()))
    runtime.close()
    assert list(runtime_parts.sdk.objects) == [other]
    methods = [c.method for c in runtime_parts.sdk.calls]
    assert methods[-2:] == ["batch_remove", "batch_remove"]  # one call per pool group
    assert runtime_parts.log == ["attach", "store.close"]
    runtime.close()  # idempotent
    assert runtime_parts.log == ["attach", "store.close"]


@needs_worker
def test_a_failed_attach_releases_the_io_and_the_client(runtime_parts):
    impl = FakeImpl(runtime_parts.holder, runtime_parts.log, fail=True)
    with pytest.raises(RuntimeError, match="configure failed"):
        store_tier.StoreTierRuntime.attach(runtime_parts.plan, impl, MAPPING)
    assert runtime_parts.log == ["store.close"]
    assert runtime_parts.sdk.calls_of("batch_remove") and runtime_parts.sdk.objects == {}


@needs_worker
def test_abandon_detaches_then_releases_everything(runtime_parts):
    impl = FakeImpl(runtime_parts.holder, runtime_parts.log)
    runtime = store_tier.StoreTierRuntime.attach(runtime_parts.plan, impl, MAPPING)
    impl.level_stats["io_attached"] = 1
    runtime.abandon()
    assert runtime_parts.log == ["attach", "detach", "store.close"]
    assert runtime_parts.sdk.objects == {}


@needs_worker
def test_close_keeps_an_io_the_manager_still_has_attached(runtime_parts, monkeypatch):
    errors = []
    monkeypatch.setattr(store_tier.logger, "error", errors.append)
    impl = FakeImpl(runtime_parts.holder, runtime_parts.log)
    runtime = store_tier.StoreTierRuntime.attach(runtime_parts.plan, impl, MAPPING)
    impl.level_stats["io_attached"] = 1  # the manager's shutdown failed before the detach
    runtime.close()
    assert runtime_parts.log == ["attach"]
    assert len(runtime_parts.sdk.objects) == 10 and not runtime_parts.sdk.calls_of("batch_remove")
    assert errors and "still attached" in errors[0]
    impl.level_stats["io_attached"] = 0
    runtime.close()  # closed already: nothing more
    assert runtime_parts.log == ["attach"]
    runtime_parts.holder.io.close(1.0)


@needs_worker
def test_maybe_log_every_interval(runtime_parts, monkeypatch):
    impl = FakeImpl(runtime_parts.holder, runtime_parts.log)
    runtime = store_tier.StoreTierRuntime.attach(runtime_parts.plan, impl, MAPPING)
    lines = []
    monkeypatch.setattr(store_tier.logger, "info", lines.append)
    runtime.maybe_log(100.0)  # the first call only starts the clock
    impl.level_stats.update(demoted_bytes=120 * GIB, promoted_bytes=30 * GIB, prefetched_pages=5)
    runtime.maybe_log(130.0)
    assert lines == []
    runtime.maybe_log(160.0)
    (line,) = lines
    assert line.startswith("[store_tier] rank=2 used=0/10 demote=2.00 GiB/s promote=0.50 GiB/s")
    assert "prefetched=5" in line and "queued=0" in line and "reserve=0" in line
    runtime.maybe_log(161.0, force=True)
    assert len(lines) == 2
    runtime.close()


@needs_worker
def test_close_runs_every_step_and_raises_the_first_failure(runtime_parts):
    impl = FakeImpl(runtime_parts.holder, runtime_parts.log)
    runtime = store_tier.StoreTierRuntime.attach(runtime_parts.plan, impl, MAPPING)
    runtime_parts.sdk.script("batch_remove", [-900] + [None] * 7)
    with pytest.raises(RuntimeError, match="-900"):
        runtime.close()
    assert runtime_parts.log == ["attach", "store.close"]


@needs_worker
def test_a_stale_store_worker_is_refused(monkeypatch):
    from tensorrt_llm._torch.disaggregation.blob import mooncake_setup

    monkeypatch.setattr(store_worker, "API_VERSION", mooncake_setup.STORE_WORKER_API_VERSION - 1)
    with pytest.raises(RuntimeError, match="API version"):
        store_tier._require_store_worker()


def _waiting(request_id: int, first_chunk: bool = True, depth=None):
    return SimpleNamespace(
        py_request_id=request_id, is_first_context_chunk=first_chunk, depth=depth
    )


def _depth(req):
    return req.depth


def test_store_prefetch_takes_fresh_first_chunks_once_up_to_the_limit():
    requests = [_waiting(1), _waiting(2, first_chunk=False), _waiting(3), _waiting(4)]
    prefetched = {}
    fresh, held = store_tier.select_store_prefetch(requests, {}, prefetched, 2, _depth)
    assert [req.py_request_id for req in fresh] == [1, 3] and held == []
    fresh, held = store_tier.select_store_prefetch(requests, {}, prefetched, 2, _depth)
    assert [req.py_request_id for req in fresh] == [4] and held == []
    assert prefetched == {1: None, 3: None, 4: None}


def test_store_prefetch_takes_a_held_reservation_once_per_cache():
    reserved, active = _waiting(7, depth=96), _waiting(8)
    cache, other = object(), object()
    prefetched = {7: None}  # prefetched as a fresh request before its reservation
    kv_cache_map = {7: cache, 8: other}
    fresh, held = store_tier.select_store_prefetch(
        [reserved, active], kv_cache_map, prefetched, 16, _depth
    )
    assert fresh == [] and held == [(reserved, cache)]
    # Same reservation: nothing. A cache in the map without a reservation is never prefetched.
    assert store_tier.select_store_prefetch(
        [reserved, active], kv_cache_map, prefetched, 16, _depth
    ) == ([], [])
    # The reservation was dropped and made again: a new cache, prefetched again.
    kv_cache_map[7] = remade = object()
    assert store_tier.select_store_prefetch([reserved], kv_cache_map, prefetched, 16, _depth) == (
        [],
        [(reserved, remade)],
    )


def test_store_prefetch_counts_held_reservations_against_the_limit():
    requests = [_waiting(1, depth=32), _waiting(2), _waiting(3)]
    fresh, held = store_tier.select_store_prefetch(requests, {1: object()}, {}, 2, _depth)
    assert [req.py_request_id for req, _ in held] == [1]
    assert [req.py_request_id for req in fresh] == [2]
