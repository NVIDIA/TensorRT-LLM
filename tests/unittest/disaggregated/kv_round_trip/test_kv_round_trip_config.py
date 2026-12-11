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
"""The KV round trip configuration surface: two variables, default constants, start-up refusals (CPU only).

- The package names only ``TRTLLM_KV_ROUND_TRIP`` and ``TRTLLM_KV_ROUND_TRIP_VERIFY``; both parse strictly; any other
  ``TRTLLM_KV_ROUND_TRIP_*`` variable raises with KV round trip on; ``VERIFY`` maps to the content check's block count.
- A pipeline-parallel deployment without the stage agreement, an engine library that does not load and
  cache pools that cannot be exported all raise at executor start (the library checks themselves are in
  ``test_kv_round_trip_engine_load.py``).
- The ``KvRoundTripConfig`` and ``ReturnPathConfig`` defaults are the tuned values, and the KV round trip budgets keep
  them on a large pool while shrinking on a small one.
"""

import dataclasses
import os
import re
from types import SimpleNamespace

import pytest
import return_path_fakes as P
import round_trip_fakes as F

config = F.config
runtime = F.round_trip_module("runtime")
transport_return_path = P.transport_return_path

ON = {"TRTLLM_KV_ROUND_TRIP": "1"}
MIB = 1 << 20
SLOT = 256 << 10  # a full-attention slot (one block of 32 tokens on a PP4 stage)


# ---- the variables ----------------------------------------------------------------------------------


def test_the_package_names_only_the_two_variables():
    root = os.path.dirname(os.path.abspath(config.__file__))
    names = set()
    for dirpath, _dirs, files in os.walk(root):
        for f in files:
            if f.endswith((".py", ".cpp", ".h", ".cu")):
                with open(os.path.join(dirpath, f), encoding="utf-8") as fh:
                    text = fh.read()
                names.update(re.findall(r"TRTLLM_KV_ROUND_TRIP(?:_[A-Z0-9_]+)?", text))
                assert "getenv" not in text or not f.endswith((".cpp", ".h", ".cu")), f
    assert names == {"TRTLLM_KV_ROUND_TRIP", "TRTLLM_KV_ROUND_TRIP_VERIFY"}
    assert config.ENV_NAMES == ("TRTLLM_KV_ROUND_TRIP", "TRTLLM_KV_ROUND_TRIP_VERIFY")


@pytest.mark.parametrize("raw, on", [(None, False), ("", False), ("0", False), (" 1 ", True)])
def test_kv_round_trip_switch(raw, on):
    env = {} if raw is None else {"TRTLLM_KV_ROUND_TRIP": raw}
    assert config.round_trip_enabled(env) is on
    assert (config.KvRoundTripConfig.from_env(env) is not None) is on


@pytest.mark.parametrize("raw", ["2", "yes", "on", "true", "-1"])
def test_kv_round_trip_switch_is_strict(raw):
    with pytest.raises(ValueError, match="TRTLLM_KV_ROUND_TRIP"):
        config.KvRoundTripConfig.from_env({"TRTLLM_KV_ROUND_TRIP": raw})


@pytest.mark.parametrize(
    "raw, mode, blocks",
    [
        (None, "off", 0),
        ("", "off", 0),
        ("off", "off", 0),
        ("0", "off", 0),
        ("sample", "sample", 4),
        ("1", "sample", 4),
        ("all", "all", -1),
        (" ALL ", "all", -1),
    ],
)
def test_verify_modes_and_aliases(raw, mode, blocks):
    env = dict(ON) if raw is None else {**ON, "TRTLLM_KV_ROUND_TRIP_VERIFY": raw}
    c = config.KvRoundTripConfig.from_env(env)
    assert c.verify == mode and c.verify_blocks == blocks and c.verify_on is (mode != "off")


@pytest.mark.parametrize("raw", ["2", "-1", "yes", "every", "sampled"])
def test_verify_is_strict(raw):
    with pytest.raises(ValueError, match="TRTLLM_KV_ROUND_TRIP_VERIFY"):
        config.KvRoundTripConfig.from_env({**ON, "TRTLLM_KV_ROUND_TRIP_VERIFY": raw})
    with pytest.raises(ValueError):
        config.KvRoundTripConfig(verify=raw)


def test_variables_are_not_read_with_round_trip_off():
    env = {"TRTLLM_KV_ROUND_TRIP_VERIFY": "bogus", "TRTLLM_KV_ROUND_TRIP_FOO": "1500"}
    assert config.KvRoundTripConfig.from_env(env) is None
    assert config.KvRoundTripConfig.from_env({**env, "TRTLLM_KV_ROUND_TRIP": "0"}) is None


def test_an_unknown_variable_raises_with_round_trip_on():
    with pytest.raises(ValueError, match="TRTLLM_KV_ROUND_TRIP_FOO.*not KV round trip settings"):
        config.KvRoundTripConfig.from_env({**ON, "TRTLLM_KV_ROUND_TRIP_FOO": "1"})
    # An empty one is unset, and other prefixes are not KV round trip's.
    assert config.KvRoundTripConfig.from_env({**ON, "TRTLLM_KV_ROUND_TRIP_FOO": " "}) is not None
    assert config.KvRoundTripConfig.from_env(
        {**ON, "TRTLLM_KV_ROUND_TRIPX": "1", "TRTLLM_KV_BOUNCE_DIRECT_STORE": "1"}
    )


# ---- default constants ----------------------------------------------------------------------------------


def test_defaults_are_the_tuned_values():
    """The KV round trip settings are constants; the 2 knobs at their defaults."""
    c = config.KvRoundTripConfig.from_env(ON)
    assert c == config.KvRoundTripConfig()
    defaults = dict(
        return_path="return_path",
        reserve_mb=2048,
        reserve_feed=True,
        follower_gpu_mb=0,
        worker_alloc=True,
        worker_alloc_mb=8192,
        dest_wait_ms=1500,
        fa_room_rung=True,
        group_drop=True,
        release_cap=2,
        return_hold_gain_tokens=4096,
        hold_iters=16,
        probe_head=16,
        probe_prefilter=False,
        probe_budget_us=2000,
        dup_keep=True,
        keep_away_tail=("idle_drop", "touch"),
        early_ready=True,
        early_return_iters=2,
        gen_deadline_ms=4000,
        copy_bound_s=30.0,
        reuse_margin_s=86.0,
        away_ttl_s=900,
        land_budget_pages=16384,
        relax_partial_leaves=True,
        log_s=30,
        verify="off",
    )
    assert {f.name for f in dataclasses.fields(c)} == set(defaults)
    assert dataclasses.asdict(c) == defaults
    # The destination wait ends before the READY deadline, with room for the copy.
    assert c.dest_wait_ms + config.DEST_WAIT_COPY_MARGIN_MS < c.gen_deadline_ms
    # A destination goes back W + C + M = 4 + 30 + 86 = 120 s after the last READY lookup that handed it out.
    assert c.reuse_after_s == 120.0


def test_the_default_prefilter_is_on_at_tp1_only():
    """The defaults turn the prefilter on through the probe budget, on a TP 1 context."""
    cfg = dataclasses.replace(config.KvRoundTripConfig(), return_path="loopback", log_s=0)
    one = F.core.KvRoundTripCtxCore(
        cfg, F.FakeKv(), F.transport.LoopbackTransport().view(0), F.Wire()
    )
    assert one.probe_prefilter_on is True


def test_return_path_defaults_are_the_tuned_values():
    c = transport_return_path.ReturnPathConfig()
    # stream_priority 1: the GEN copies run at the lowest priority.
    assert (c.ce_batch, c.stream_priority, c.poll_us, c.stats_s) == (256, 1, 100, 30.0)
    assert (c.write_window_s, c.copy_bound_s, c.reuse_after_s) == (4.0, 30.0, 120.0)
    assert (c.heartbeat_s, c.peer_dead_s, c.info_attempt_s, c.info_deadline_s) == (
        1.0,
        10.0,
        5.0,
        300.0,
    )
    # The return path bounds follow the KV round trip ones.
    k = transport_return_path.ReturnPathConfig.from_kv_round_trip(config.KvRoundTripConfig())
    assert (k.write_window_s, k.copy_bound_s, k.reuse_after_s) == (4.0, 30.0, 120.0)
    # The bind host follows this host's name.
    assert c.bind_host == ""


def test_dataclass_replace_is_the_test_seam():
    c = dataclasses.replace(config.KvRoundTripConfig(), dest_wait_ms=0, verify="all")
    assert c.dest_wait_ms == 0 and c.verify_blocks == -1
    with pytest.raises(ValueError):
        dataclasses.replace(config.KvRoundTripConfig(), keep_away_tail=("diag",))


# ---- budgets on the pool --------------------------------------------------------------------


def test_budgets_keep_the_default_sizes_on_a_large_pool():
    """A large full-attention GPU pool of a PP4 context stage: 375,040 slots of 256 KiB."""
    c = config.KvRoundTripConfig()
    unscaled = (8192, 32768, 0)  # 2048 MiB and 8192 MiB in 256 KiB slots
    assert c.budget_slots(SLOT) == unscaled
    for pool in (375_040, 411_136, 412_160):
        assert c.budget_slots(SLOT, pool) == unscaled
        assert c.reserve_slots(SLOT, pool) == 8192 and c.worker_alloc_slots(SLOT, pool) == 32768
    # The share the budgets take there, and the pool size below which they start to shrink.
    assert sum(unscaled) / 375_040 < config.BUDGET_POOL_FRACTION
    assert sum(unscaled) / config.BUDGET_POOL_FRACTION == 327_680  # 80 GiB of 256 KiB slots


def test_budgets_shrink_in_proportion_on_a_small_pool():
    c = config.KvRoundTripConfig(follower_gpu_mb=1024)
    pool = 16_384  # 4 GiB of 256 KiB slots
    reserve, worker, follower = c.budget_slots(SLOT, pool)
    cap = int(config.BUDGET_POOL_FRACTION * pool)
    assert reserve + worker + follower <= cap
    assert (reserve, worker, follower) == (
        8192 * cap // 45056,
        32768 * cap // 45056,
        4096 * cap // 45056,
    )
    assert (
        c.release_cap_slots(SLOT, pp_follower=False, worker_alloc=True, pool_slots=pool) == worker
    )
    assert c.release_cap_slots(SLOT, pp_follower=False, worker_alloc=True) == 32768
    off = config.KvRoundTripConfig(worker_alloc=False)
    assert (
        off.budget_slots(SLOT, pool)[1] == 0
        and off.budget_slots(SLOT, pool)[0] == 8192 * cap // 8192
    )


def test_the_reserve_target_and_the_admission_room_follow_the_pool():
    kv = F.FakeKv()
    kv.slot_bytes, kv.pool_slots = MIB, 4096
    c = F.cfg(return_path="loopback", reserve_mb=1024, worker_alloc=True, worker_alloc_mb=1024)
    core = F.core.KvRoundTripCtxCore(c, kv, F.transport.LoopbackTransport().view(0), F.Wire())
    cap = int(config.BUDGET_POOL_FRACTION * 4096)  # 512 of the 2048 requested slots
    assert core._worker_budget() == 1024 * cap // 2048
    assert core.release_cap_slots() == 1024 * cap // 2048


def test_the_adapter_reads_the_pool_size():
    stats = SimpleNamespace(slot_sizes=[SLOT], total=375_040)

    class _Impl:
        def create_return_slot_reserve(self, target):
            return SimpleNamespace(life_cycle=0, target=target)

    manager = SimpleNamespace(
        tokens_per_block=32,
        impl=_Impl(),
        _stats_life_cycle_metadata=lambda: {0: (0,)},
        _get_storage_statistics=lambda level: [stats],
    )
    adapter = runtime.KvRoundTripKvAdapter(
        manager, config.KvRoundTripConfig(), cache_level=lambda level: level
    )
    assert adapter.activate()
    assert adapter.pool_slots == 375_040 and adapter.slot_bytes == SLOT
    assert adapter.reserve.target == 8192  # the default 2048 MiB, not scaled on this pool


# ---- start-up refusals ------------------------------------------------------------------------------


def _facts(**kw):
    base = dict(
        kv_cache_manager_v2=True,
        python_transceiver=True,
        block_reuse=True,
        all_reusable=True,
        pp_size=4,
        tp_size=1,
        cp_size=1,
        attention_dp=False,
        pp_lagged_consensus=True,
        defer_close=False,
        beam_width=1,
        kv_connector=False,
        pool_rebalance=False,
        pp_stage_agree=True,
    )
    base.update(kw)
    return config.DeploymentFacts(**base)


@pytest.mark.parametrize(
    "pp_size, agree, refused", [(4, False, True), (4, True, False), (1, False, False)]
)
def test_pipeline_without_the_stage_agreement_raises_at_start(monkeypatch, pp_size, agree, refused):
    monkeypatch.setattr(runtime.KvRoundTripConfig, "from_env", classmethod(lambda cls: F.cfg()))
    monkeypatch.setattr(
        runtime, "deployment_facts", lambda exe: _facts(pp_size=pp_size, pp_stage_agree=agree)
    )
    attached = []
    exe = SimpleNamespace(
        kv_cache_transceiver=SimpleNamespace(
            round_trip_attach=lambda config, **kw: attached.append(kw)
        ),
        _pp_disagg_lag=None,
    )
    if refused:
        with pytest.raises(ValueError, match="TLLM_PP_STAGE_AGREE=1 with pipeline parallelism"):
            runtime.create_round_trip_runtime(exe)
        assert attached == []
    else:
        runtime.create_round_trip_runtime(exe)
        assert attached == [{"pp_stage_agree": agree}]


def test_an_unknown_variable_raises_at_executor_start(monkeypatch):
    monkeypatch.setenv("TRTLLM_KV_ROUND_TRIP", "1")
    monkeypatch.setenv("TRTLLM_KV_ROUND_TRIP_FOO", "direct")
    with pytest.raises(ValueError, match="TRTLLM_KV_ROUND_TRIP_FOO.*not KV round trip settings"):
        runtime.create_round_trip_runtime(SimpleNamespace(kv_cache_transceiver=None))


def test_an_engine_library_that_does_not_load_raises_at_start(monkeypatch):
    def broken(cuda=True):
        raise P.return_path_native.ReturnPathLoadError("no engine")

    monkeypatch.setattr(transport_return_path, "load", broken)
    with pytest.raises(P.return_path_native.ReturnPathLoadError):
        transport_return_path.ReturnPathProcessTransport(
            instance_name="i", instance_rank=0, device_id=0, cuda=False
        )


def test_cache_pools_that_cannot_be_exported_raise_at_start():
    sender = SimpleNamespace(round_trip_pool_ranges=lambda: [(1 << 40, 1 << 30)])
    exported = []
    transport_return_path.check_pools_exportable(
        sender, export_fn=lambda r: exported.append(r) or b""
    )
    assert exported == [[(1 << 40, 1 << 30)]]

    def refuse(ranges):
        raise RuntimeError("CUDA_ERROR_NOT_SUPPORTED: not a fabric allocation")

    with pytest.raises(RuntimeError, match="exportable over the NVLink fabric"):
        transport_return_path.check_pools_exportable(sender, export_fn=refuse)
    with pytest.raises(RuntimeError, match="cache pool ranges"):
        transport_return_path.check_pools_exportable(
            SimpleNamespace(round_trip_pool_ranges=lambda: []), export_fn=refuse
        )
    with pytest.raises(RuntimeError, match="cache pool ranges"):
        transport_return_path.check_pools_exportable(None, export_fn=refuse)


def test_the_verify_mode_reaches_both_return_path_roles():
    made = []

    def factory(role, **kw):
        made.append((role, kw["verify_blocks"]))
        return SimpleNamespace(
            bind=lambda ctx, gen: None,
            _pool_ranges=kw.get("pool_ranges", []),
            native_ctx=SimpleNamespace(endpoint="tcp://x:1"),
        )

    proc = transport_return_path.ReturnPathProcessTransport(
        instance_name="i",
        instance_rank=0,
        device_id=0,
        sender=SimpleNamespace(round_trip_pool_ranges=lambda: [(1 << 40, 1 << 30)]),
        return_path_config=P.cfg(),
        cuda=False,
        role_factory=factory,
        verify_blocks=config.KvRoundTripConfig(verify="all").verify_blocks,
    )
    proc._ctx_role()
    proc._gen_role()
    assert made == [("ctx", -1), ("gen", -1)]


def _return_path_factory(monkeypatch, verify, export_fn):
    """``create_return_path_transport`` as the executor calls it, with the engine load and the fabric export stubbed."""
    loaded = []
    monkeypatch.setattr(transport_return_path, "load", lambda cuda=True: loaded.append(cuda))
    real_check = transport_return_path.check_pools_exportable
    monkeypatch.setattr(
        transport_return_path,
        "check_pools_exportable",
        lambda sender: real_check(sender, export_fn=export_fn),
    )
    sender = SimpleNamespace(round_trip_pool_ranges=lambda: [(1 << 40, 1 << 30)])
    proc = transport_return_path.create_return_path_transport(
        config=config.KvRoundTripConfig(verify=verify),
        transfer_worker=SimpleNamespace(round_trip_sender=sender),
        device_id=0,
        instance_name="i",
    )
    return proc, loaded


@pytest.mark.parametrize("verify, blocks", [("off", 0), ("sample", 4), ("all", -1)])
def test_the_return_path_factory_checks_the_export_and_passes_the_verify_mode(
    monkeypatch, verify, blocks
):
    exported = []
    proc, loaded = _return_path_factory(monkeypatch, verify, lambda r: exported.append(r) or b"")
    assert exported == [[(1 << 40, 1 << 30)]] and loaded == [True]
    made = []

    def factory(role, **kw):
        made.append((role, kw["verify_blocks"]))
        return SimpleNamespace(
            bind=lambda ctx, gen: None,
            _pool_ranges=kw.get("pool_ranges", []),
            native_ctx=SimpleNamespace(endpoint="tcp://x:1"),
        )

    proc._role_factory = factory
    proc._ctx_role()
    proc._gen_role()
    assert made == [("ctx", blocks), ("gen", blocks)]


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("CUDA_ERROR_NOT_SUPPORTED: not a fabric allocation"),
        ValueError("range spans 1 allocation(s); at least 3 are needed"),
    ],
)
def test_the_return_path_factory_keeps_the_generation_role_when_the_pools_cannot_be_exported(
    monkeypatch, error
):
    def refuse(ranges):
        raise error

    errors = []
    monkeypatch.setattr(transport_return_path, "_log_error", errors.append)
    proc, _ = _return_path_factory(monkeypatch, "off", refuse)
    made = []

    def factory(role, **kw):
        made.append(role)
        return SimpleNamespace(bind=lambda ctx, gen: None)

    proc._role_factory = factory
    assert proc.ctx_available() is False
    assert proc.ctx_activate() is False
    assert proc._gen_role() is not None
    assert made == ["gen"]
    assert len(errors) == 1 and "exportable over the NVLink fabric" in errors[0]


def test_a_generation_role_that_does_not_come_up_logs_at_error(monkeypatch):
    errors = []
    monkeypatch.setattr(transport_return_path, "_log_error", errors.append)

    def boom(role, **kw):
        raise OSError("engine gone")

    proc = transport_return_path.ReturnPathProcessTransport(
        instance_name="i",
        instance_rank=0,
        device_id=0,
        sender=SimpleNamespace(round_trip_pool_ranges=lambda: [(1 << 40, 1 << 30)]),
        return_path_config=P.cfg(),
        cuda=False,
        role_factory=boom,
    )
    assert proc._gen_role() is None and proc._gen_role() is None
    assert len(errors) == 1 and "generation role of rank 0 not available" in errors[0]


def test_a_context_role_that_does_not_come_up_logs_at_error(monkeypatch):
    """The one refusal left to the first context request is loud (ERROR) and counted."""
    errors = []
    monkeypatch.setattr(transport_return_path, "_log_error", errors.append)

    def boom(role, **kw):
        raise RuntimeError("no fabric export")

    proc = transport_return_path.ReturnPathProcessTransport(
        instance_name="i",
        instance_rank=0,
        device_id=0,
        sender=SimpleNamespace(round_trip_pool_ranges=lambda: [(1 << 40, 1 << 30)]),
        return_path_config=P.cfg(),
        cuda=False,
        role_factory=boom,
    )
    assert proc.ctx_activate() is False
    assert len(errors) == 1 and "context role of rank 0 not available" in errors[0]
