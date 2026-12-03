# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``age_out``: the smallest complete level method, written only against the documented Python API.

Its whole footprint is a config class in main's compression union, one branch of main's factory and
``kv_cache_compression/age_out/``. These tests build it the way the executor does (configuration -> main's
factory -> the object is the manager's codec provider and the executor's compression manager) on the real
manager classes of GLM-5.2 (``DSACacheManagerV2``) and DeepSeek-V4 (``DeepseekV4CacheManager``), and play the
executor's resource cycle by hand.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

# The real-manager helpers of the level-mix tests.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pyexecutor" / "kv_cache"))

from test_level_mix_capacity import (  # noqa: E402
    BLOCK,
    _context_batch,
    _dsa_manager,
    _generation_batch,
    _Pages,
    _prefill_chunk,
    _request,
    _start_generation,
)

import tensorrt_llm  # noqa: E402,F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.kv_cache_compression import level_mix_record_codec as codec  # noqa: E402
from tensorrt_llm._torch.kv_cache_compression.age_out.age_out import AgeOutPolicy  # noqa: E402
from tensorrt_llm._torch.kv_cache_compression.level_method import ManagerEvents, StepInfo, method_cells  # noqa: E402
from tensorrt_llm._torch.kv_cache_compression.level_policy import KvLevelPolicy, ManagerLevelApi  # noqa: E402
from tensorrt_llm._torch.kv_cache_compression.level_policy.level_api import TransferResult  # noqa: E402
from tensorrt_llm._torch.pyexecutor._util import create_kv_cache_compression_manager  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_switch  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_wiring as wiring  # noqa: E402
from tensorrt_llm._utils import is_sm_100f  # noqa: E402
from tensorrt_llm.llmapi.llm_args import AgeOutLevelConfig, KvCacheConfig, TorchLlmArgs  # noqa: E402

needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(), reason="a CUDA GPU of the SM100 family is required"
)
# The general transfer and the page information of the level API (``LevelApi.transfer`` / ``blocks``).
needs_general_api = pytest.mark.skipif(
    not hasattr(ManagerLevelApi, "transfer") or not hasattr(ManagerLevelApi, "blocks"),
    reason="the level API of this tree has no general transfer / page information yet",
)
ENV = level_mix_switch.LEVEL_MIX_ENV
# What a user writes in kv_cache_config.level_mix next to the method: the shares. Half of the GPU budget is gpu.lo.
STORAGE = {"gpu_lo_fraction": 0.5}


@pytest.fixture(autouse=True)
def clean_switch(monkeypatch):
    for name in (ENV, wiring.LOW_FRACTION_ENV, wiring.TRACE_ENV, wiring.SHORT_SEQ_MHA_ENV, wiring.CHECK_ENV):
        monkeypatch.delenv(name, raising=False)
    level_mix_switch.apply_level_mix_config(None, reset=True)
    yield
    level_mix_switch.apply_level_mix_config(None, reset=True)


def _engine():
    return SimpleNamespace(
        mapping=SimpleNamespace(has_cp_helix=lambda: False),
        spec_config=None,
        model=SimpleNamespace(model_config=SimpleNamespace(pretrained_config=None, quant_config=None)),
    )


def _method(max_age_steps, max_tokens=16384, **kv_fields):
    """Configuration -> the validated arguments -> main's factory, as the executor's builder does it."""
    kv_fields.setdefault("enable_block_reuse", True)
    args = TorchLlmArgs(
        model="/tmp/dummy_model",
        kv_cache_config=KvCacheConfig(max_tokens=max_tokens, host_cache_size=0, level_mix=dict(STORAGE), **kv_fields),
        kv_cache_compression_config={"algorithm": "age_out", "max_age_steps": max_age_steps},
    )
    kv_cache_config = args.kv_cache_config
    method = create_kv_cache_compression_manager(
        args.kv_cache_compression_config, model_engine=_engine(), kv_cache_config=kv_cache_config
    )
    # KvCacheCreator.__init__: the layout is derived from the method's class and the shares, and exported.
    level_mix_switch.apply_level_mix_config(kv_cache_config, reset=True, method=method)
    method.codec_provider = codec.LevelMixRecordCodecProvider()
    return kv_cache_config, method


# ---- the class against a stand-in of the documented API (no GPU, no manager) -----------------------------------


class _Api:
    """The members of ``LevelApi`` the algorithm uses, over plain lists."""

    tokens_per_block = 4
    rewind_tail_tokens = 0

    def __init__(self):
        self.committed = {}  # request id -> committed tokens
        self.level = {}  # request id -> level index per block
        self.busy = set()  # (request id, block) another request holds
        self.asked = []

    def is_running(self, request):
        return request.py_request_id in self.committed

    def num_committed_tokens(self, request):
        return self.committed[request.py_request_id]

    def num_committed_blocks(self, request):
        return -(-self.committed[request.py_request_id] // self.tokens_per_block)

    def blocks(self, request, layer_group=None):
        count = self.num_committed_blocks(request)
        levels = self.level.setdefault(request.py_request_id, [])
        levels.extend([0] * (count - len(levels)))
        return SimpleNamespace(level=list(levels))

    def transfer(self, blocks, level, *, layer_groups=None, evict=True):
        assert level == "gpu.lo"
        answers = {}
        for request, wanted in blocks.items():
            rid = request if isinstance(request, int) else request.py_request_id  # a request, or its id
            self.asked.append((rid, list(wanted)))
            answers[rid] = []
            for block in wanted:
                if (rid, block) in self.busy:
                    answers[rid].append(TransferResult.BUSY)
                else:
                    self.level[rid][block] = 1
                    answers[rid].append(TransferResult.MOVED)
        return answers


def _batch(requests):
    return SimpleNamespace(
        all_requests=lambda: list(requests),
        context_requests=[],
        context_requests_last_chunk=[],
        generation_requests=list(requests),
    )


def test_age_out_declares_one_cell_and_moves_old_blocks():
    assert issubclass(AgeOutPolicy, KvLevelPolicy)
    assert AgeOutPolicy.requires_levels == ("gpu.lo",) and AgeOutPolicy.kernel_reads == ("gpu.hi", "gpu.lo")
    assert method_cells(AgeOutPolicy) == {("gpu.hi", "gpu.lo"): "algorithm"}  # the one cell it defines

    policy = AgeOutPolicy(AgeOutLevelConfig(max_age_steps=2))
    api = _Api()
    policy.kv = api  # the documented API, bound
    request = SimpleNamespace(py_request_id=7, is_dummy_request=False, is_first_context_chunk=False)
    batch = _batch([request])
    api.committed[7] = 6 * 4  # six full blocks, committed at pass 1
    policy.update_resources(batch)  # the executor's cycle
    assert policy.executor_driven and policy._born[7] == [1] * 6 and api.asked == []
    policy.update_resources(batch)
    policy.update_resources(batch)
    assert api.asked == []  # two passes old: not older than max_age_steps
    api.busy.add((7, 2))
    policy.update_resources(batch)  # pass 4: three passes old
    # Never the first block, never the newest one; a block that could not move stays and is asked again.
    assert api.asked == [(7, [1, 2, 3, 4])] and api.level[7] == [0, 1, 0, 1, 1, 0]
    assert policy.stats() == {"age_out_blocks_moved": 3, "age_out_transfers": 1}
    api.busy.clear()
    api.committed[7] = 8 * 4  # two more blocks, committed at pass 5
    policy.update_resources(batch)
    # Block 2 is asked again; block 5 is old by now and no longer the newest.
    assert api.asked[-1] == (7, [2, 5]) and api.level[7] == [0, 1, 1, 1, 1, 1, 0, 0]
    for _ in range(3):
        policy.update_resources(batch)
    assert api.level[7] == [0, 1, 1, 1, 1, 1, 1, 0] and policy.blocks_moved == 6
    # The tail speculative decoding may rewrite stays too.
    api.rewind_tail_tokens = 5
    api.committed[7] = 12 * 4
    for _ in range(4):
        policy.update_resources(batch)
    assert api.level[7] == [0] + [1] * 8 + [0] * 3
    # The request ends: main's free_resources (on_request_finish) first; then the KV cache manager closes its
    # KV cache and tells the method to forget it, once.
    policy.free_resources(request)
    assert 7 in policy._born
    policy.forget_request(7)
    assert 7 not in policy._born and not policy._reported_blocks
    step = StepInfo(1, batch)
    assert step.scheduled_batch is batch


def test_the_executor_decides_the_levels_of_age_out_before_a_manager_exists():
    """``KvCacheCreator.__init__``: the mode the model family runs is decided from the configuration alone. A
    level method in ``kv_cache_compression_config`` is not a cold-page codec the levels cannot take."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2
    from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix import LevelMixFacts
    from tensorrt_llm.bindings import DataType

    kv_cache_config, method = _method(max_age_steps=3)
    # The user wrote the shares; nothing was added to them.
    assert kv_cache_config.level_mix.model_dump(exclude_unset=True) == STORAGE
    facts = LevelMixFacts(
        kv_cache_config=kv_cache_config, kv_dtype=DataType.FP8, attn_backend="TRTLLM", compression_config=method.config
    )
    effective = wiring.export_effective_level_mix(kv_cache_config, DSACacheManagerV2, facts, method=method)
    assert effective.mode == "policy" and effective.low_format == "fp8rope" and not effective.changed
    assert level_mix_switch.low_gpu_level_requested()


# ---- the real manager classes -----------------------------------------------------------------------------------


@needs_gpu
@needs_general_api
def test_age_out_on_the_dsa_manager():
    kv_cache_config, method = _method(max_age_steps=3)
    manager = _dsa_manager(kv_cache_config=kv_cache_config, cold_page_codec_provider=method)
    try:
        mover = manager._level_mix_mover
        assert manager._level_method is method and mover.policy is None and mover.reader is not None
        method.bind_kv_cache_managers(manager)  # main's bind
        assert method.executor_driven and isinstance(mover.policy, ManagerEvents)
        api = method.kv
        assert api.transfer_allowed("gpu.hi", "gpu.lo")  # the cell the class declares is in the manager's matrix
        assert api.transition("gpu.hi", "gpu.lo")[0] == "algorithm"
        pages = _Pages(manager, 20261241)
        request = _request(1, list(range(1000, 1000 + 12 * BLOCK)))
        _prefill_chunk(manager, request, 12 * BLOCK)
        batch = _context_batch([request])
        method.prepare_resources(batch)
        pages.write_new_blocks(1)
        request.move_to_next_context_chunk()
        manager.update_context_resources(batch)
        method.update_resources(batch)  # pass 1: the twelve blocks are committed, none is old
        torch.cuda.synchronize()
        assert api.block_levels(request) == ["gpu.hi"] * 12 and method._born[1] == [1] * 12
        _start_generation(request)
        assert manager.try_allocate_generation(request)
        for step in range(3):  # passes 2 to 4
            batch = _generation_batch([request])
            method.prepare_resources(batch)
            assert manager.try_allocate_generation(request)
            request.add_new_token(9, 0)
            pages.write_new_blocks(1)
            manager.update_resources(batch, SimpleNamespace())
            method.update_resources(batch, SimpleNamespace())
            torch.cuda.synchronize()
            # A block moves when it is OLDER than three passes: at pass 5.
            assert api.block_levels(request)[:12] == ["gpu.hi"] * 12, step
        batch = _generation_batch([request])
        method.prepare_resources(batch)
        assert manager.try_allocate_generation(request)
        request.add_new_token(9, 0)
        pages.write_new_blocks(1)
        manager.update_resources(batch, SimpleNamespace())
        method.update_resources(batch, SimpleNamespace())  # pass 5
        torch.cuda.synchronize()
        # Every block but the first and the newest full one.
        assert api.block_levels(request)[:12] == ["gpu.hi"] + ["gpu.lo"] * 10 + ["gpu.hi"]
        pages.check([1], 12)  # the level-0 pages hold what was written, the level-1 pages its records
        state = mover.state()
        assert state["policy"] == "age_out" and state["policy_driver"] == "executor"
        assert state["pages_moved"] == 10 and state["age_out_blocks_moved"] == 10 and state["age_out_transfers"] == 1
        assert state["migration_op_pages"]["ENCODE_LOW"] == 10 and state["migration_op_pages"]["DECODE_LOW"] == 0
        method.free_resources(request)
        manager.free_resources(request)
        assert not method._born
    finally:
        manager.shutdown()


@needs_gpu
@needs_general_api
def test_age_out_on_the_deepseek_v4_manager():
    from test_level_mix_config import _dsv4_manager
    from test_level_mix_modes import TOKENS, _dsv4_finish_context_step, _dsv4_prefill, _dsv4_request

    kv_cache_config, method = _method(max_age_steps=2, max_tokens=8192, event_buffer_max_size=0)
    manager = _dsv4_manager(kv_cache_config, method)
    try:
        mover = manager._level_mix_mover
        assert manager._level_method is method and mover.policy is None and mover.reader is not None
        method.bind_kv_cache_managers(manager)
        api = method.kv
        length = 6 * TOKENS
        request = _dsv4_request(1, [1000 + token for token in range(length)])
        _dsv4_prefill(manager, request)
        batch = _context_batch([request])
        method.prepare_resources(batch)
        _dsv4_finish_context_step(manager, request, length)
        method.update_resources(batch)  # pass 1
        torch.cuda.synchronize()
        committed = api.num_committed_blocks(request)
        assert committed >= 5 and all(level == "gpu.hi" for level in api.block_levels(request)[:committed])
        for _ in range(3):  # passes 2 to 4: the blocks of pass 1 are older than two passes at pass 4
            method.update_resources(batch)
            torch.cuda.synchronize()
        levels = api.block_levels(request)
        full = min(committed, api.num_committed_tokens(request) // TOKENS)
        moved = [block for block, level in enumerate(levels) if level == "gpu.lo"]
        assert moved == list(range(1, full - 1)) and len(moved) >= 3, (levels, full)
        assert levels[0] == "gpu.hi" and levels[full - 1] == "gpu.hi"
        state = mover.state()
        assert state["policy"] == "age_out" and state["pages_moved"] == len(moved)
        assert state["age_out_blocks_moved"] == len(moved)
        # The sliding-window layer groups of DeepSeek-V4 are not read in the low GPU level and hold nothing there.
        assert state["migration_op_pages"]["ENCODE_LOW"] == len(moved)
        method.free_resources(request)
        manager.free_resources(request)
        assert not method._born
    finally:
        manager.shutdown()
