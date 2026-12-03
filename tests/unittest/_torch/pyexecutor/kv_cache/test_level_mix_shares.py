# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix: the default level shares are each method's own.

What the user writes in ``kv_cache_config.level_mix`` (``gpu_lo_fraction``, ``host_lo_fraction``,
``disk_lo_fraction``) pins a share, as an explicit ``pool_ratio`` pins main's pool split. A share that is left
out is the METHOD's default: ``default_lo_fraction`` of the method object (hardware name -> low-precision
share). The start-up log prints per level the share, "given" or "default of <method>", and the longest request
that results (a request must fit gpu.hi by itself, so a larger gpu.lo means a shorter longest request).
"""

from types import SimpleNamespace

import pytest
import torch
from test_level_mix_capacity import _dsa_manager
from test_level_mix_config import _kv

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_record_codec as codec
from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_methods import (
    FirstLastNPolicy,
    KvLevelPolicy,
    register_level_policy,
    unregister_level_policy,
)
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix as lm
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_switch
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_wiring as wiring
from tensorrt_llm._utils import is_sm_100f

needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(), reason="a CUDA GPU of the SM100 family is required"
)
ENV = level_mix_switch.LEVEL_MIX_ENV
GPU, HOST, DISK = lm.Hardware.GPU, lm.Hardware.HOST, lm.Hardware.DISK
MODEL = lm.ModelDeclaration("M", (lm.LowFormat("records", frozenset({"convert"})),))


@pytest.fixture(autouse=True)
def clean_switch(monkeypatch):
    for name in (ENV, wiring.LOW_FRACTION_ENV, wiring.TRACE_ENV, wiring.SHORT_SEQ_MHA_ENV, wiring.CHECK_ENV):
        monkeypatch.delenv(name, raising=False)
    level_mix_switch.apply_level_mix_config(None, reset=True)
    yield
    level_mix_switch.apply_level_mix_config(None, reset=True)


# ---- the rule (no GPU) -------------------------------------------------------------------------------------------


def test_a_given_share_is_pinned_and_a_missing_one_is_the_methods_default():
    # Nothing given, a method that states nothing: the mode's preset, named after the method (the mode).
    resolved = lm.resolve_settings(lm.LevelMixSettings(mode="first_last_n"))
    assert resolved.lo_fraction == {GPU: 0.7, HOST: 0.7, DISK: 0.7}
    assert resolved.lo_source == {
        GPU: "default of first_last_n",
        HOST: "default of first_last_n: the share of gpu",
        DISK: "default of first_last_n: the share of host",
    }
    # The method's own defaults replace the preset where the method decides a hardware.
    own = {"gpu": 0.25, "host": 0.5, "disk": None}
    resolved = lm.resolve_settings(lm.LevelMixSettings(mode="first_last_n", default_lo_fraction=own, method="mine"))
    assert resolved.lo_fraction == {GPU: 0.25, HOST: 0.5, DISK: 0.5}
    assert resolved.lo_source == {
        GPU: "default of mine",
        HOST: "default of mine",
        DISK: "default of mine: the share of host",
    }
    # What the user writes pins that share; the others stay the method's.
    given = {"gpu": 0.6, "host": None, "disk": None}
    settings = lm.LevelMixSettings(mode="first_last_n", lo_fraction=given, default_lo_fraction=own, method="mine")
    resolved = lm.resolve_settings(settings)
    assert resolved.lo_fraction == {GPU: 0.6, HOST: 0.5, DISK: 0.5}
    assert resolved.lo_source[GPU] == "given" and resolved.lo_source[HOST] == "default of mine"
    # A default that is out of range names the method, not a configuration field the user never wrote.
    with pytest.raises(ValueError, match=r"default_lo_fraction\['gpu'\]=1 of the method 'mine' is out of range"):
        lm.resolve_settings(lm.LevelMixSettings(mode="first_last_n", default_lo_fraction={"gpu": 1.0}, method="mine"))
    with pytest.raises(ValueError, match=r"kv_cache_config.level_mix.gpu_lo_fraction=1 is out of range"):
        lm.resolve_settings(lm.LevelMixSettings(mode="first_last_n", lo_fraction={"gpu": 1.0}))

    # The plan carries the shares of the built hardware, and one row per level.
    plan = lm.build_level_plan(settings, group_quota={"gpu": 1 << 30, "host": 2 << 30}, model=MODEL)
    assert plan.shares == (("gpu", 0.6, "given"), ("host", 0.5, "default of mine"))
    rows = {row["level"]: (row["share"], row["source"], row["bytes"]) for row in plan.share_rows()}
    assert rows["gpu.hi"][:2] == (0.4, "given") and rows["gpu.lo"][:2] == (0.6, "given")
    assert rows["host.hi"][:2] == (0.5, "default of mine") and rows["host.lo"][:2] == (0.5, "default of mine")
    assert rows["gpu.lo"][2] == round(0.6 * (1 << 30)) and rows["host.lo"][2] == 1 << 30
    lines = plan.describe_shares()
    assert lines[1] == "gpu.lo 0.60 of the gpu KV budget (0.60 GiB): given"
    assert lines[3] == "host.lo 0.50 of the host KV budget (1.00 GiB): default of mine"
    # The cold-page modes have no class yet: their rows are the mode's preset (roadmap step 7 moves them).
    resolved = lm.resolve_settings(lm.LevelMixSettings(mode="no_requant_cold_page"))
    assert resolved.lo_fraction[GPU] == 0.7 and resolved.lo_source[GPU] == "default of no_requant_cold_page"


# ---- real managers -----------------------------------------------------------------------------------------------


class Quarter(KvLevelPolicy):
    """A method with its own default shares: a quarter of the GPU KV budget for gpu.lo, half of the host."""

    requires_levels = ("gpu.lo",)
    requires_transfers = (("gpu.hi", "gpu.lo"),)
    default_lo_fraction = {"gpu": 0.25, "host": 0.5}

    def __init__(self, config, *, selection_source=None, **kwargs):
        super().__init__(config, **kwargs)


@pytest.fixture
def quarter():
    register_level_policy("sd_quarter", Quarter)
    yield {"mode": "policy", "policy": {"name": "registered", "key": "sd_quarter"}}
    unregister_level_policy("sd_quarter")


@pytest.fixture
def log_lines(monkeypatch):
    lines = []
    monkeypatch.setattr(wiring.logger, "info", lambda message, *args, **kwargs: lines.append(str(message)))
    return lines


def _built(level_mix):
    return _dsa_manager(
        kv_cache_config=_kv(level_mix, max_tokens=4096, host_bytes=64 << 20),
        cold_page_codec_provider=codec.LevelMixRecordCodecProvider(),
    )


def _shares_of(manager):
    plan = manager._level_plan
    quota = {spec.name: int(spec.quota) for spec in plan.levels}
    return plan, quota


@needs_gpu
def test_the_methods_default_shares_build_the_levels_and_the_log_says_so(quarter, log_lines):
    manager = _built(dict(quarter))  # no share written
    try:
        plan, quota = _shares_of(manager)
        assert plan.names == ("gpu.hi", "gpu.lo", "host.hi", "host.lo")
        assert plan.shares == (("gpu", 0.25, "default of sd_quarter"), ("host", 0.5, "default of sd_quarter"))
        assert manager._level_mix.low_fraction == 0.25
        gpu = quota["gpu.hi"] + quota["gpu.lo"]
        assert abs(quota["gpu.lo"] / gpu - 0.25) < 0.01 and quota["host.hi"] == quota["host.lo"]
        default_longest = manager.level_mix_request_limit()
        assert default_longest == manager._level_mix_mover.longest_request(int(manager.max_seq_len)) > 0
        assert [(row["level"], row["share"], row["source"]) for row in manager._level_mix_rules["shares"]] == [
            ("gpu.hi", 0.75, "default of sd_quarter"),
            ("gpu.lo", 0.25, "default of sd_quarter"),
            ("host.hi", 0.5, "default of sd_quarter"),
            ("host.lo", 0.5, "default of sd_quarter"),
        ]
        shares = [line for line in log_lines if line.startswith("Level-mix share: ")]
        assert len(shares) == 4 and all("default of sd_quarter" in line for line in shares), shares
        assert shares[1].startswith("Level-mix share: gpu.lo 0.25 of the gpu KV budget (")
        (longest,) = [line for line in log_lines if line.startswith("Level-mix shares: the longest request")]
        assert f"is {default_longest} tokens: it must fit gpu.hi by itself" in longest
        assert f"together hold {manager._level_mix_capacity.gpu_tokens} tokens" in longest
    finally:
        manager.shutdown()
    level_mix_switch.apply_level_mix_config(None, reset=True)
    log_lines.clear()

    # The user pins the GPU share: it wins; the host keeps the method's default. More gpu.lo, a shorter
    # longest request.
    manager = _built({**quarter, "gpu_lo_fraction": 0.6})
    try:
        plan, quota = _shares_of(manager)
        assert plan.shares == (("gpu", 0.6, "given"), ("host", 0.5, "default of sd_quarter"))
        assert manager._level_mix.low_fraction == 0.6
        assert abs(quota["gpu.lo"] / (quota["gpu.hi"] + quota["gpu.lo"]) - 0.6) < 0.01
        assert manager.level_mix_request_limit() < default_longest
        (longest,) = [line for line in log_lines if line.startswith("Level-mix shares: the longest request")]
        assert f"is {manager.level_mix_request_limit()} tokens" in longest
        shares = [line for line in log_lines if line.startswith("Level-mix share: ")]
        assert shares[0].endswith(": given") and shares[1].endswith(": given"), shares
        assert shares[2].endswith(": default of sd_quarter") and shares[3].endswith(": default of sd_quarter")
    finally:
        manager.shutdown()


@needs_gpu
def test_todays_spelling_without_a_declared_default_takes_the_modes_row(log_lines):
    """first N / last N by ``level_mix.mode`` alone: its class states its own default for the GPU (0.7 of the
    GPU budget, the number the mode's row had), named as the method's default; a host share that is left out
    follows the GPU's."""
    assert FirstLastNPolicy.default_lo_fraction == {"gpu": 0.7}
    manager = _built({"mode": "first_last_n"})
    try:
        plan, _ = _shares_of(manager)
        assert plan.shares == (
            ("gpu", 0.7, "default of first_last_n"),
            ("host", 0.7, "default of first_last_n: the share of gpu"),
        )
        shares = [line for line in log_lines if line.startswith("Level-mix share: ")]
        assert len(shares) == 4 and shares[1].startswith("Level-mix share: gpu.lo 0.70 of the gpu KV budget")
    finally:
        manager.shutdown()


@needs_gpu
def test_a_level_method_of_mains_factory_states_its_own_default(monkeypatch, log_lines):
    """The method named in ``kv_cache_compression_config`` and handed over by the executor: its default
    shares are asked of the object the manager was built with (``default_shares(manager)``; for first N /
    last N a rule of the configuration: the longest request first, and the class's ``default_lo_fraction``
    only for a manager that does not know its budget). No ``level_mix`` is written."""
    from tensorrt_llm._torch.pyexecutor._util import create_kv_cache_compression_manager
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig, TorchLlmArgs

    monkeypatch.setattr(FirstLastNPolicy, "default_lo_fraction", {"gpu": 0.4}, raising=False)
    args = TorchLlmArgs(
        model="/tmp/dummy_model",
        kv_cache_config=KvCacheConfig(max_tokens=4096, host_cache_size=0, enable_block_reuse=True),
        kv_cache_compression_config={"algorithm": "first_last_n", "first_n": 64, "last_n": 64},
    )
    kv_cache_config = args.kv_cache_config
    assert kv_cache_config.level_mix is None  # naming a method writes nothing into the user's configuration
    level_mix_switch.apply_level_mix_config(kv_cache_config, reset=True)
    engine = SimpleNamespace(
        mapping=SimpleNamespace(has_cp_helix=lambda: False),
        spec_config=None,
        model=SimpleNamespace(model_config=SimpleNamespace(pretrained_config=None, quant_config=None)),
    )
    method = create_kv_cache_compression_manager(
        args.kv_cache_compression_config, model_engine=engine, kv_cache_config=kv_cache_config
    )
    method.codec_provider = codec.LevelMixRecordCodecProvider()
    manager = _dsa_manager(kv_cache_config=kv_cache_config, cold_page_codec_provider=method)
    try:
        assert manager._level_method is method
        plan, quota = _shares_of(manager)
        # The object's rule, not the class's value (0.4 here): this manager serves requests of up to 2048
        # tokens out of a budget of 4096; gpu.hi is planned with those tokens and their slack (two percent,
        # whole blocks, and two blocks more): 2176. The built share of gpu.lo is at most that plan: where the
        # pools of gpu.hi lost pages to their allocation units the manager gave gpu.hi more, until it holds
        # the 2048 tokens.
        own = 1 - 2176 / 4096
        assert plan.names == ("gpu.hi", "gpu.lo")
        ((hardware, share, source),) = plan.shares
        assert (hardware, source) == ("gpu", "default of first_last_n") and 0.1 <= share <= own + 1e-6
        assert manager._level_mix.low_fraction == pytest.approx(share, abs=1e-9)
        assert abs(quota["gpu.lo"] / (quota["gpu.hi"] + quota["gpu.lo"]) - share) < 0.01
        assert manager.level_mix_request_limit() == 2048
        shares = [line for line in log_lines if line.startswith("Level-mix share: ")]
        assert shares == [line for line in shares if line.endswith(": default of first_last_n")] and len(shares) == 2
    finally:
        manager.shutdown()
