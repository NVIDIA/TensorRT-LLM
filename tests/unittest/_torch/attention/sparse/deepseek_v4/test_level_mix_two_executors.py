# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix: two DeepSeek-V4 executors in ONE process, one configured with a low GPU level and one with nothing.

"With nothing configured every model behaves exactly as on main": also when another executor of the same process
configured a level method. What an executor decides about reading a low GPU level is on its own managers (the
reader) and on the attention layers of its own model (the announcement), never in the process, so:

- the model with nothing configured runs its real forward (``DeepseekV4CacheManager``, the real attention module,
  ``compress_ratios = [1, 4, 128]``, the layer under test compresses by 4) while the process-wide variables say
  what the configured executor exported (a low GPU level; and, for good measure, a read variable that raises
  when anybody asks it): its generation is served by PrimTS, as on main, and its output equals the reference;
- the configured manager reads its two GPU levels through the connection its reader was attached with, byte
  for byte, before and after that forward.

Both orders: the configured manager is built before the other model's manager, or after it (while the other
model already exists and before its first generation forward).

The module forward is the one of ``test_prims_ts_sparse_mla_fmha.py`` / ``test_sparse_mla_forward.py`` (its
reference check included); the configured world is the one of ``test_level_mix_reader_interface.py``.
"""

import os
import sys
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention.backends.fmha import prims_ts_sparse_mla as library
from tensorrt_llm._torch.attention.backends.fmha.prims_ts_sparse_mla import (
    PrimsTSSparseMlaFmha,
    get_prims_ts_toolchain_unsupported_reason,
)
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_read, level_mix_switch
from tensorrt_llm._utils import get_sm_version

from .. import test_sparse_mla_forward as unified
from ..test_sparse_mla_forward import HAS_FLASH_MLA

# The harness of the three readers lives beside the KV cache manager's tests (a directory, not a package).
_KV_TESTS = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "pyexecutor", "kv_cache"))
if _KV_TESTS not in sys.path:
    sys.path.insert(0, _KV_TESTS)
import test_level_mix_reader_interface as readers  # noqa: E402

ENV = level_mix_switch.LEVEL_MIX_ENV
READ = level_mix_read.LEVEL_MIX_READ_ENV

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required"),
    pytest.mark.skipif(not HAS_FLASH_MLA, reason="FlashMLA not available"),
    pytest.mark.skipif(
        torch.cuda.is_available()
        and (get_sm_version() != 100 or get_prims_ts_toolchain_unsupported_reason() is not None),
        reason="PrimTS sparse MLA serves SM100 with the CuTe DSL task scheduler",
    ),
]


@pytest.fixture(autouse=True)
def clean_switch(monkeypatch):
    """Every test starts without the variables and gives back what a configuration exported."""
    readers.forget_variables(
        monkeypatch,
        (
            ENV,
            READ,
            readers.CHECK,
            readers.POOL,
            readers.RECORDS,
            readers.wiring.LOW_FRACTION_ENV,
            readers.wiring.TRACE_ENV,
            readers.wiring.SHORT_SEQ_MHA_ENV,
        ),
    )
    level_mix_switch.apply_level_mix_config(None, reset=True)
    yield
    level_mix_switch.apply_level_mix_config(None, reset=True)


def _configured(monkeypatch, read):
    """The configured executor's manager: a real ``DeepseekV4CacheManager`` with gpu.hi + gpu.lo, its reader
    attached with ``read`` (None: the default connection), one request with blocks in both levels."""
    world = readers._Dsv4(monkeypatch, seed=41, read=read)
    assert world.reader is not None and world.manager.impl.read_in_place_level == 1
    assert world.reader.read_mode == (read or "convert")
    return world


def _what_the_configured_executor_leaves(monkeypatch):
    """The process-wide variables while the OTHER model runs: the configured executor's switch (a low GPU
    level), and a read variable that raises when anybody asks it."""
    readers._put(monkeypatch, **{ENV: "first_last_n:128:128", READ: "ask-the-layer"})
    assert level_mix_switch.low_gpu_level_requested()
    with pytest.raises(ValueError, match=READ):
        level_mix_read.level_mix_read_mode()


@pytest.mark.parametrize("read", [None, "direct"], ids=["convert", "direct"])
@pytest.mark.parametrize("order", ["configured-first", "plain-first"])
def test_a_plain_deepseek_v4_model_beside_a_configured_one_is_served_as_on_main(monkeypatch, order, read):
    served = {"prims_ts": 0, "asked": [], "plain_manager": None, "announced": set()}
    worlds = []
    original_forward = PrimsTSSparseMlaFmha.forward
    generation = unified.forward_generation_deepseek_v4_mla

    def counting_forward(self, q, k, v, metadata, forward_args):
        # The library that serves the plain model's generation: PrimTS, on a metadata without a read state.
        assert getattr(metadata, "level_mix", None) is None
        served["prims_ts"] += 1
        served["announced"].add(level_mix_read.announced_level_mix_read(self.attn))
        return original_forward(self, q, k, v, metadata, forward_args)

    def generation_beside_the_configured_executor(mla, *, attn_metadata, **kwargs):
        # The plain model and its manager exist. Its manager was built with nothing configured: one GPU level.
        manager = attn_metadata.kv_cache_manager
        served["plain_manager"] = type(manager).__name__
        assert manager.impl.read_in_place_level is None and manager._level_mix_mover is None
        assert level_mix_read.get_level_mix_reader(manager) is None
        assert getattr(attn_metadata, "level_mix", None) is None
        assert int(mla.mqa.compress_ratio) == 4  # a compressing layer: the one PrimTS would decline
        if order == "plain-first":
            # The configured executor is built NOW, in the same process, and reads its two levels.
            worlds.append(_configured(monkeypatch, read))
            assert all(rows > 0 for rows in worlds[0].read())
        _what_the_configured_executor_leaves(monkeypatch)
        try:
            return generation(mla, attn_metadata=attn_metadata, **kwargs)
        finally:
            readers._put(monkeypatch, **{ENV: None, READ: None})

    monkeypatch.setattr(PrimsTSSparseMlaFmha, "forward", counting_forward)
    monkeypatch.setattr(unified, "forward_generation_deepseek_v4_mla", generation_beside_the_configured_executor)
    monkeypatch.delenv("TLLM_FMHA_LIBS", raising=False)
    try:
        if order == "configured-first":
            worlds.append(_configured(monkeypatch, read))
            assert all(rows > 0 for rows in worlds[0].read())
            # A new executor without level-mix takes the exported switch away, as KvCacheCreator does.
            readers._put(monkeypatch, **{ENV: None, READ: None})
            level_mix_switch.apply_level_mix_config(None, reset=True)
        # The plain model: the module test's own forward and its reference check (it raises when the
        # output differs), on the default library set.
        unified.test_forward_sparse_mla_unified("single_decode", "fp8", "deepseek_v4")
        assert served["plain_manager"] == "DeepseekV4CacheManager"
        assert served["prims_ts"] > 0, "PrimTS did not serve the generation of the model with nothing configured"
        assert served["announced"] == {None}  # nothing was announced on its layers
        # The configured manager afterwards: its own rows, through its reader's connection, while the
        # process says off and holds a read variable nobody can ask.
        world = worlds[0]
        readers._nobody_may_ask_the_process(monkeypatch)
        before = dict(world.reader.read_counts())
        level0_rows, level1_rows = world.read()
        assert level0_rows > 0 and level1_rows > 0
        assert world.reader.read_mode == (read or "convert")
        assert world.reader.read_counts()["level1_rows"] > before["level1_rows"]
        # What PrimTS is told on a layer of the configured executor's model: its two-level metadata by the
        # reader's decision; a one-level metadata (its estimation build) by what was announced on the layer.
        mode = world.reader.read_mode
        layer = SimpleNamespace(compress_ratio=4, **{level_mix_read.ANNOUNCED_ATTRIBUTE: mode})
        two_levels = SimpleNamespace(level_mix=SimpleNamespace(mode=mode, reader=world.reader))
        assert library._level_mix_read_mode(two_levels, layer) == mode
        assert library._level_mix_read_mode(SimpleNamespace(level_mix=None), layer) == mode
    finally:
        readers._put(monkeypatch, **{ENV: None, READ: None})
        for world in worlds:
            world.close(monkeypatch)
