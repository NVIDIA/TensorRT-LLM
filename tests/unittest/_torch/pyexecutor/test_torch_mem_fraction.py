# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The PyTorch memory cap leaves up to 1 GiB, or the model's declared margin, to the driver."""

from collections.abc import Callable

import pytest

from tensorrt_llm._torch.pyexecutor import _util
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks, runtime_hooks_of

pytestmark = pytest.mark.cpu_only

GiB = 1024**3
MiB = 1024**2


def _torch_cap(monkeypatch, *, mem_free, mem_reserved, mem_total=80 * GiB, margin=None):
    fractions = []
    monkeypatch.setattr(_util.torch.cuda, "set_per_process_memory_fraction", fractions.append)
    monkeypatch.setattr(_util.torch.cuda, "get_allocator_backend", lambda: "native")
    monkeypatch.setattr(_util.torch.cuda, "memory_reserved", lambda: mem_reserved)
    monkeypatch.setattr(_util.torch.cuda, "mem_get_info", lambda: (mem_free, mem_total))
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:True")

    returned = _util._adjust_torch_mem_fraction(margin)

    assert fractions[0] == 1.0
    assert returned == pytest.approx(fractions[-1])
    return fractions[-1] * mem_total


@pytest.mark.parametrize("mem_reserved", [0, 3 * GiB])
def test_torch_cap_leaves_one_gib_outside(monkeypatch, mem_reserved):
    cap = _torch_cap(monkeypatch, mem_free=20 * GiB, mem_reserved=mem_reserved)

    assert cap == pytest.approx(20 * GiB + mem_reserved - GiB)


@pytest.mark.parametrize("mem_free", [512 * MiB, 0])
@pytest.mark.parametrize("mem_reserved", [0, 3 * GiB])
def test_torch_cap_never_drops_below_reserved_memory(monkeypatch, mem_free, mem_reserved):
    # Less than 1 GiB is left after the final KV cache and CUDA graphs: the
    # margin takes what is free, and the cap stays at what PyTorch holds.
    cap = _torch_cap(monkeypatch, mem_free=mem_free, mem_reserved=mem_reserved)

    assert cap == pytest.approx(mem_reserved)


class _DeclaresMargin:
    runtime_hooks = RuntimeHooks(torch_mem_safety_margin=4 * GiB)


class _DeclaresNothing:
    pass


def test_model_declares_its_margin_on_the_class():
    # The executor creator reads the margin from the model it holds.
    assert runtime_hooks_of(_DeclaresMargin()).torch_mem_safety_margin == 4 * GiB
    assert runtime_hooks_of(_DeclaresNothing()).torch_mem_safety_margin is None


@pytest.mark.parametrize("mem_reserved", [0, 3 * GiB])
def test_declared_margin_replaces_the_default(monkeypatch, mem_reserved):
    cap = _torch_cap(monkeypatch, mem_free=20 * GiB, mem_reserved=mem_reserved, margin=4 * GiB)

    assert cap == pytest.approx(20 * GiB + mem_reserved - 4 * GiB)


@pytest.mark.parametrize("mem_free", [3 * GiB, 0])
def test_declared_margin_is_clamped_to_free_memory(monkeypatch, mem_free):
    cap = _torch_cap(monkeypatch, mem_free=mem_free, mem_reserved=2 * GiB, margin=4 * GiB)

    assert cap == pytest.approx(2 * GiB)


def _make_shutdown_executor(py_executor_mod, *, device_id: int, own_fraction: float | None):
    from unittest.mock import MagicMock

    executor = object.__new__(py_executor_mod.PyExecutor)
    executor._closed = False
    executor._resources_released = True
    executor._terminal_model_engines = ()
    executor.device_id = device_id
    executor.model_engine = MagicMock()
    executor.draft_model_engine = None
    executor.register_torch_mem_fraction(own_fraction)
    return executor


@pytest.mark.parametrize(
    ("is_available", "is_initialized", "own_fraction", "current_fraction", "expected"),
    [
        (True, True, 0.75, 0.75, [(1.0, 2)]),
        (True, True, 0.75, 0.60, []),
        (True, True, None, 0.75, []),
        (False, False, 0.75, 0.75, []),
        (True, False, 0.75, 0.75, []),
    ],
)
def test_py_executor_shutdown_restores_torch_memory_fraction(
    monkeypatch, is_available, is_initialized, own_fraction, current_fraction, expected
):
    """PyExecutor.shutdown restores the cap on its device only when its own cap is still active."""
    from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_mod

    monkeypatch.setattr(py_executor_mod, "_ACTIVE_TORCH_MEM_FRACTIONS", {})
    calls = []
    queried_devices = []
    monkeypatch.setattr(py_executor_mod.torch.cuda, "is_available", lambda: is_available)
    monkeypatch.setattr(py_executor_mod.torch.cuda, "is_initialized", lambda: is_initialized)
    monkeypatch.setattr(py_executor_mod.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(py_executor_mod.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(
        py_executor_mod.torch.cuda,
        "get_per_process_memory_fraction",
        lambda device=None: (queried_devices.append(device), current_fraction)[1],
    )
    monkeypatch.setattr(
        py_executor_mod.torch.cuda,
        "set_per_process_memory_fraction",
        lambda fraction, device=None: calls.append((fraction, device)),
    )

    executor = _make_shutdown_executor(py_executor_mod, device_id=2, own_fraction=own_fraction)
    executor.shutdown()

    assert executor._closed is True
    assert calls == expected
    if is_available and is_initialized and own_fraction is not None:
        assert queried_devices == [2]
    else:
        assert queried_devices == []
    assert py_executor_mod._ACTIVE_TORCH_MEM_FRACTIONS == {}


@pytest.mark.parametrize(
    ("cap_a", "cap_b", "shutdown_order", "expected_after_first"),
    [
        (0.75, 0.60, ("a", "b"), 0.60),
        (0.75, 0.60, ("b", "a"), 0.75),
        (0.75, 0.75, ("a", "b"), 0.75),
        (0.75, 0.75, ("b", "a"), 0.75),
    ],
)
def test_py_executor_shutdown_tracks_multiple_live_owners_per_device(
    monkeypatch, cap_a, cap_b, shutdown_order, expected_after_first
):
    """Shared-device executors preserve remaining owners' caps and reset to 1.0 only after the last."""
    from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_mod

    monkeypatch.setattr(py_executor_mod, "_ACTIVE_TORCH_MEM_FRACTIONS", {})
    device_caps = {2: 1.0}
    monkeypatch.setattr(py_executor_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(py_executor_mod.torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(py_executor_mod.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(
        py_executor_mod.torch.cuda,
        "get_per_process_memory_fraction",
        lambda device=None: device_caps[device],
    )

    def _set_cap(fraction, device=None):
        device_caps[device] = fraction

    monkeypatch.setattr(py_executor_mod.torch.cuda, "set_per_process_memory_fraction", _set_cap)

    device_caps[2] = cap_a
    exec_a = _make_shutdown_executor(py_executor_mod, device_id=2, own_fraction=cap_a)
    device_caps[2] = cap_b
    exec_b = _make_shutdown_executor(py_executor_mod, device_id=2, own_fraction=cap_b)
    executors = {"a": exec_a, "b": exec_b}

    executors[shutdown_order[0]].shutdown()
    assert device_caps[2] == pytest.approx(expected_after_first)

    executors[shutdown_order[1]].shutdown()
    assert device_caps[2] == pytest.approx(1.0)
    assert py_executor_mod._ACTIVE_TORCH_MEM_FRACTIONS == {}


def test_py_executor_shutdown_selects_tightest_remaining_cap_among_three_owners(monkeypatch):
    """With three live owners on a device, shutdown restores the minimum remaining cap."""
    from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_mod

    monkeypatch.setattr(py_executor_mod, "_ACTIVE_TORCH_MEM_FRACTIONS", {})
    device_caps = {2: 1.0}
    monkeypatch.setattr(py_executor_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(py_executor_mod.torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(py_executor_mod.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(
        py_executor_mod.torch.cuda,
        "get_per_process_memory_fraction",
        lambda device=None: device_caps[device],
    )
    monkeypatch.setattr(
        py_executor_mod.torch.cuda,
        "set_per_process_memory_fraction",
        lambda fraction, device=None: device_caps.__setitem__(device, fraction),
    )

    device_caps[2] = 0.75
    exec_a = _make_shutdown_executor(py_executor_mod, device_id=2, own_fraction=0.75)
    device_caps[2] = 0.60
    exec_b = _make_shutdown_executor(py_executor_mod, device_id=2, own_fraction=0.60)
    device_caps[2] = 0.70
    exec_c = _make_shutdown_executor(py_executor_mod, device_id=2, own_fraction=0.70)

    exec_c.shutdown()
    assert device_caps[2] == pytest.approx(0.60)

    exec_a.shutdown()
    assert device_caps[2] == pytest.approx(0.60)

    exec_b.shutdown()
    assert device_caps[2] == pytest.approx(1.0)
    assert py_executor_mod._ACTIVE_TORCH_MEM_FRACTIONS == {}


def test_py_executor_shutdown_continues_if_memory_fraction_query_fails(monkeypatch):
    """A CUDA error while resetting the memory cap must not block shutdown completion."""
    from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_mod

    monkeypatch.setattr(py_executor_mod, "_ACTIVE_TORCH_MEM_FRACTIONS", {})
    monkeypatch.setattr(py_executor_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(py_executor_mod.torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(py_executor_mod.torch.cuda, "synchronize", lambda: None)

    def _raise_cuda_error(_device=None):
        raise RuntimeError("CUDA context lost")

    monkeypatch.setattr(
        py_executor_mod.torch.cuda, "get_per_process_memory_fraction", _raise_cuda_error
    )

    executor = _make_shutdown_executor(py_executor_mod, device_id=0, own_fraction=0.75)
    executor.shutdown()

    assert executor._closed is True
    assert not hasattr(executor, "model_engine")
    assert py_executor_mod._ACTIVE_TORCH_MEM_FRACTIONS == {}


# --- Creator-side driver safety margin KV-sizing reserve ---------------------


class _RankDist:
    """Per-rank view onto ``_BarrierDistributed`` with collective-op verification."""

    def __init__(self, parent: "_BarrierDistributed", rank: int) -> None:
        self._parent = parent
        self._rank = rank

    def allreduce(self, value: object, op: object) -> object:
        from tensorrt_llm._torch.distributed.communicator import ReduceOp

        snapshot = self._parent._exchange(self._rank, ("allreduce", op), value)
        if op == ReduceOp.MAX:
            return max(snapshot)
        raise ValueError(f"Unsupported ReduceOp: {op}")

    def allgather(self, value: object) -> list[object]:
        return self._parent._exchange(self._rank, ("allgather", None), value)


class _BarrierDistributed:
    """Two-rank in-process collective coordinator for CPU tests (timeout guards hangs)."""

    def __init__(self, world_size: int = 2, timeout: float = 5.0) -> None:
        import threading

        self._barrier = threading.Barrier(world_size, timeout=timeout)
        self._tags: list[tuple[str, object] | None] = [None] * world_size
        self._values: list[object] = [None] * world_size

    def _exchange(self, rank: int, tag: tuple[str, object], value: object) -> list[object]:
        self._tags[rank] = tag
        self._values[rank] = value
        self._barrier.wait()
        tags = list(self._tags)
        snapshot = list(self._values)
        self._barrier.wait()
        assert len(set(tags)) == 1, f"Mismatched collectives across ranks: {tags}"
        return snapshot

    def for_rank(self, rank: int) -> _RankDist:
        return _RankDist(self, rank)


def _run_two_ranks(
    worker_fn: "Callable[[int, _RankDist], object]",
) -> list[tuple[object, BaseException | None]]:
    """Run ``worker_fn(rank, dist)`` concurrently on 2 threads and return per-rank (result, exc)."""
    import threading

    coord = _BarrierDistributed(world_size=2)
    outcomes: list[tuple[object, BaseException | None]] = [(None, None), (None, None)]

    def _worker(rank: int) -> None:
        try:
            outcomes[rank] = (worker_fn(rank, coord.for_rank(rank)), None)
        except BaseException as exc:
            outcomes[rank] = (None, exc)

    threads = [threading.Thread(target=_worker, args=(rank,)) for rank in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10.0)
        assert not thread.is_alive(), "Rank thread hung waiting on a collective"
    return outcomes


def test_negative_safety_margin_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="non-negative"):
        _torch_cap(monkeypatch, mem_free=10 * GiB, mem_reserved=0, margin=-1)


def _make_simple_model_config(
    *,
    num_layers: int = 2,
    num_kv_heads: int = 2,
    head_dim: int = 128,
    layer_types: list[str] | None = None,
    sliding_window: int | None = None,
    kv_lora_rank: int | None = None,
    qk_rope_head_dim: int | None = None,
    quant_config: object = None,
) -> object:
    import torch
    from transformers import PretrainedConfig

    from tensorrt_llm._torch.model_config import ModelConfig

    num_heads = max(num_kv_heads, 2)
    extra: dict[str, object] = {}
    if layer_types is not None:
        extra["layer_types"] = layer_types
    if sliding_window is not None:
        extra["sliding_window"] = sliding_window
    if kv_lora_rank is not None:
        extra["kv_lora_rank"] = kv_lora_rank
        extra["qk_rope_head_dim"] = qk_rope_head_dim or 64
    pretrained = PretrainedConfig(
        vocab_size=1024,
        hidden_size=num_heads * head_dim,
        intermediate_size=num_heads * head_dim * 2,
        architectures=["LlamaForCausalLM"],
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        torch_dtype=torch.bfloat16,
        max_position_embeddings=32768,
        is_encoder_decoder=False,
        **extra,
    )
    return ModelConfig(
        pretrained_config=pretrained, quant_config=quant_config, attn_backend="TRTLLM"
    )


def _make_creator_for_sizing(
    *,
    kv_cache_config: object,
    margin: int | None = None,
    mapping: object = None,
    manager_cls: type | None = None,
    max_seq_len: int = 4096,
    tokens_per_block: int = 64,
    is_disagg: bool = False,
    skip_est: bool = False,
    draft_config: object = None,
    speculative_config: object = None,
) -> object:
    from types import SimpleNamespace
    from unittest.mock import patch

    from tensorrt_llm._torch.attention.backends.interface import AttentionRuntimeFeatures
    from tensorrt_llm._torch.pyexecutor._util import KvCacheCreator
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
    from tensorrt_llm.mapping import Mapping

    if mapping is None:
        mapping = Mapping(world_size=1, rank=0, tp_size=1)
    if manager_cls is None:
        manager_cls = KVCacheManagerV2
    model_config = _make_simple_model_config()
    model = SimpleNamespace(
        model_config=model_config,
        config=model_config.pretrained_config,
        runtime_hooks=RuntimeHooks(torch_mem_safety_margin=margin),
    )
    model_engine = SimpleNamespace(
        model=model,
        attn_runtime_features=AttentionRuntimeFeatures(),
        mm_encoder_output_budget_bytes=None,
        mm_encoder_cache=None,
        cuda_graph_batch_sizes=[],
        cuda_graph_padding_enabled=False,
    )
    llm_args = TorchLlmArgs(
        model="dummy",
        checkpoint_format="HF",
        kv_cache_config=kv_cache_config,
        enable_chunked_prefill=False,
    )
    with patch.object(KvCacheCreator, "_get_model_kv_cache_manager_cls", return_value=manager_cls):
        return KvCacheCreator(
            model_engine=model_engine,
            mapping=mapping,
            net_max_seq_len=max_seq_len,
            kv_connector_manager=None,
            max_num_tokens=2048,
            max_beam_width=1,
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
            max_batch_size=8,
            kv_cache_config=kv_cache_config,
            llm_args=llm_args,
            speculative_config=speculative_config,
            sparse_attention_config=None,
            profiling_stage_data=None,
            is_disagg=is_disagg,
            draft_config=draft_config,
            skip_est=skip_est,
        )


def _run_configure_kv_capacity(
    monkeypatch: pytest.MonkeyPatch,
    *,
    margin: int | None,
    total_bytes: int = 80 * GiB,
    free_bytes: int = 25 * GiB,
    torch_current: int = 50 * GiB,
    torch_peak: int = 55 * GiB,
    temp_kv_bytes: int = 2 * GiB,
    fraction: float = 0.9,
    use_v2: bool = True,
    max_seq_len: int = 4096,
    profiling_max_seq_len: int | None = None,
    draft_config: object = None,
    speculative_config: object = None,
) -> object:
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import Mock

    import torch

    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager, ResourceManagerType
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig

    kv_cfg = KvCacheConfig(free_gpu_memory_fraction=fraction, use_kv_cache_manager_v2=use_v2)
    creator = _make_creator_for_sizing(
        kv_cache_config=kv_cfg,
        margin=margin,
        manager_cls=KVCacheManagerV2 if use_v2 else KVCacheManager,
        max_seq_len=max_seq_len,
        draft_config=draft_config,
        speculative_config=speculative_config,
    )
    if profiling_max_seq_len is not None:
        creator._max_seq_len = profiling_max_seq_len
    kv_mgr = SimpleNamespace(
        get_kv_cache_stats=lambda: SimpleNamespace(allocated_bytes=temp_kv_bytes)
    )
    resources_map = {
        ResourceManagerType.KV_CACHE_MANAGER: kv_mgr,
        ResourceManagerType.DRAFT_KV_CACHE_MANAGER: None,
    }
    py_executor = SimpleNamespace(
        sampler=None,
        enable_iter_perf_stats=False,
        dist=SimpleNamespace(mapping=creator._mapping, broadcast=lambda value, root: value),
        resource_manager=SimpleNamespace(resource_managers=resources_map),
        set_gather_responses=Mock(),
        enqueue_requests=Mock(return_value=[1]),
        warmup_scope=nullcontext,
        start_worker=Mock(),
        await_responses=Mock(return_value=[]),
        release_resources=Mock(),
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (free_bytes, total_bytes))
    monkeypatch.setattr(
        torch.cuda,
        "memory_stats",
        lambda: {
            "allocated_bytes.all.current": torch_current,
            "allocated_bytes.all.peak": torch_peak,
        },
    )
    monkeypatch.setattr(_util, "get_attention_workspace_fixed_bytes", lambda *args, **kwargs: 0)
    monkeypatch.setattr(_util, "get_attention_workspace_bytes_per_token", lambda *args, **kwargs: 0)
    creator.configure_kv_cache_capacity(py_executor)
    return creator._kv_cache_config


@pytest.mark.parametrize(
    ("margin", "expected_reserve"),
    [
        (None, GiB),
        (0, 0),
        (512 * MiB, 512 * MiB),
        (4 * GiB, GiB),
    ],
)
def test_configure_kv_cache_capacity_reserves_driver_margin(
    monkeypatch: pytest.MonkeyPatch, margin: int | None, expected_reserve: int
) -> None:
    """Automatic profiling sizing reserves min(effective_margin, 1 GiB) before applying fraction."""
    total = 80 * GiB
    free = 25 * GiB
    torch_current = 50 * GiB
    torch_peak = 55 * GiB
    temp_kv = 2 * GiB
    fraction = 0.9
    extra_cost = (total - free) - torch_current
    expected_before = total - (torch_peak + extra_cost + expected_reserve) + temp_kv
    expected_budget = int(expected_before * fraction)

    cfg = _run_configure_kv_capacity(
        monkeypatch,
        margin=margin,
        total_bytes=total,
        free_bytes=free,
        torch_current=torch_current,
        torch_peak=torch_peak,
        temp_kv_bytes=temp_kv,
        fraction=fraction,
    )
    assert cfg.max_gpu_total_bytes == expected_budget


def test_configure_kv_cache_capacity_exhaustion_coordinated_across_ranks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When one rank's KV budget exhausts after reserving the 1 GiB margin, all ranks fail together."""
    import threading
    from types import SimpleNamespace

    import torch

    from tensorrt_llm._errors import ResourceError
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    rank_free = {0: 400 * MiB, 1: 10 * GiB}
    rank_dists: dict[int, _RankDist] = {}
    tls = threading.local()
    monkeypatch.setattr(Distributed, "get", staticmethod(lambda mapping: rank_dists[mapping.rank]))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(_util, "get_attention_workspace_fixed_bytes", lambda *args, **kwargs: 0)
    monkeypatch.setattr(_util, "get_attention_workspace_bytes_per_token", lambda *args, **kwargs: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (rank_free[tls.rank], 80 * GiB))
    monkeypatch.setattr(
        torch.cuda,
        "memory_stats",
        lambda: {"allocated_bytes.all.current": 70 * GiB, "allocated_bytes.all.peak": 70 * GiB},
    )

    creators = [
        _make_creator_for_sizing(
            kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.9),
            margin=None,
            mapping=Mapping(world_size=2, rank=rank, tp_size=2),
            skip_est=True,
        )
        for rank in range(2)
    ]

    def _worker(rank: int, dist: _RankDist) -> None:
        tls.rank = rank
        rank_dists[rank] = dist
        creators[rank].configure_kv_cache_capacity(None)

    outcomes = _run_two_ranks(_worker)
    assert isinstance(outcomes[0][1], ResourceError)
    assert isinstance(outcomes[1][1], ResourceError)
    assert "safety margin" in str(outcomes[0][1])
    assert "another rank" not in str(outcomes[0][1])
    assert "free_gpu_memory_fraction" not in str(outcomes[0][1])
    assert "another rank" in str(outcomes[1][1])

    # Asymmetric DeepSeek-V4 indexer workspace exhaustion after the reserve also coordinates.
    rank_free.update({0: 2 * GiB, 1: 10 * GiB})
    monkeypatch.setattr(
        _util, "get_indexer_mqa_logits_workspace_bytes", lambda *args, **kwargs: 1500 * MiB
    )
    indexer_creators = [
        _make_creator_for_sizing(
            kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.9),
            margin=None,
            mapping=Mapping(world_size=2, rank=rank, tp_size=2),
            skip_est=True,
        )
        for rank in range(2)
    ]
    for creator in indexer_creators:
        creator._sparse_attention_config = SimpleNamespace(algorithm="deepseek_v4")

    def _indexer_worker(rank: int, dist: _RankDist) -> None:
        tls.rank = rank
        rank_dists[rank] = dist
        indexer_creators[rank].configure_kv_cache_capacity(None)

    indexer_outcomes = _run_two_ranks(_indexer_worker)
    assert isinstance(indexer_outcomes[0][1], ResourceError)
    assert isinstance(indexer_outcomes[1][1], ResourceError)
    assert "Indexer MQA-logits" in str(indexer_outcomes[0][1])
    assert "another rank" not in str(indexer_outcomes[0][1])
    assert "another rank" in str(indexer_outcomes[1][1])


def test_v1_vswa_skips_driver_margin_reserve_and_avoids_collective_hang(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """V1 VSWA skips the creator-side reserve so both ranks preserve windows and finish allgather."""
    import threading
    from types import SimpleNamespace

    import torch

    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.pyexecutor import resource_manager as rm_mod
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    rank_free = {0: GiB + 128 * 1024, 1: 2 * GiB}
    rank_dists: dict[int, _RankDist] = {}
    tls = threading.local()

    monkeypatch.setenv("TRTLLM_WINDOW_SIZE_SHARES", "0.4,0.6")
    monkeypatch.setattr(Distributed, "get", staticmethod(lambda mapping: rank_dists[mapping.rank]))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(_util, "get_attention_workspace_fixed_bytes", lambda *args, **kwargs: 0)
    monkeypatch.setattr(_util, "get_attention_workspace_bytes_per_token", lambda *args, **kwargs: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (rank_free[tls.rank], 80 * GiB))
    monkeypatch.setattr(
        torch.cuda,
        "memory_stats",
        lambda: {"allocated_bytes.all.current": 70 * GiB, "allocated_bytes.all.peak": 70 * GiB},
    )
    monkeypatch.setattr(
        rm_mod,
        "KVCacheManagerCpp",
        lambda **kwargs: SimpleNamespace(
            allocate_pools=lambda *args, **kw: None,
            get_block_pool_pointers=lambda: torch.empty(0),
            get_layer_to_pool_mapping=lambda: torch.empty(0),
            get_block_scale_pool_pointers=lambda: torch.empty(0),
            num_pools=len(kwargs["blocks_per_window"]),
            max_blocks_per_seq=32,
            **kwargs,
        ),
    )

    mappings = [Mapping(world_size=2, rank=rank, tp_size=2) for rank in range(2)]
    configs = [
        KvCacheConfig(
            free_gpu_memory_fraction=0.5,
            max_attention_window=[128, 2048],
            use_kv_cache_manager_v2=False,
        )
        for _ in range(2)
    ]
    creators = [
        _make_creator_for_sizing(
            kv_cache_config=configs[rank],
            margin=None,
            mapping=mappings[rank],
            manager_cls=rm_mod.KVCacheManager,
            max_seq_len=2048,
            tokens_per_block=64,
            skip_est=True,
        )
        for rank in range(2)
    ]

    def _worker(rank: int, dist: _RankDist) -> tuple[int, list[int]]:
        tls.rank = rank
        rank_dists[rank] = dist
        creators[rank].configure_kv_cache_capacity(None)
        manager = rm_mod.KVCacheManager(
            kv_cache_config=configs[rank],
            kv_cache_type=rm_mod.CacheTypeCpp.SELF,
            num_layers=2,
            num_kv_heads=2,
            head_dim=128,
            tokens_per_block=64,
            max_seq_len=2048,
            max_batch_size=8,
            mapping=mappings[rank],
            dtype=DataType.BF16,
            execution_stream=SimpleNamespace(cuda_stream=0),
        )
        return (configs[rank].max_gpu_total_bytes, list(manager.max_attention_window_vec))

    outcomes = _run_two_ranks(_worker)
    assert outcomes[0][1] is None, f"Rank 0 failed: {outcomes[0][1]}"
    assert outcomes[1][1] is None, f"Rank 1 failed: {outcomes[1][1]}"
    assert outcomes[0][0] == (int(rank_free[0] * 0.5), [128, 2048])
    assert outcomes[1][0] == (int(rank_free[1] * 0.5), [128, 2048])


def test_profiled_separate_v1_vswa_draft_skips_driver_margin_reserve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Profiled sizing checks a separate V1 draft at serving length so its VSWA windows skip the reserve."""
    from tensorrt_llm.llmapi.llm_args import DSparkDecodingConfig

    total = 80 * GiB
    free = 25 * GiB
    torch_current = 50 * GiB
    torch_peak = 55 * GiB
    temp_kv = 2 * GiB
    fraction = 0.5
    draft_model_config = _make_simple_model_config(
        num_layers=2,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=4096,
    )
    # Simulate estimation temporarily shrinking _max_seq_len to the sliding window (4096)
    # while serving length (_unification_max_seq_len) remains 16384 -> draft windows [4096, 16384].
    cfg = _run_configure_kv_capacity(
        monkeypatch,
        margin=None,
        total_bytes=total,
        free_bytes=free,
        torch_current=torch_current,
        torch_peak=torch_peak,
        temp_kv_bytes=temp_kv,
        fraction=fraction,
        use_v2=False,
        max_seq_len=16384,
        profiling_max_seq_len=4096,
        draft_config=draft_model_config,
        speculative_config=DSparkDecodingConfig(max_draft_len=4),
    )
    extra_cost = (total - free) - torch_current
    expected_before = total - (torch_peak + extra_cost) + temp_kv
    assert cfg.max_gpu_total_bytes == int(expected_before * fraction)


def test_separate_v1_mla_draft_with_inherited_nvfp4_uses_neutralized_draft_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A standalone V1 MLA drafter carrying target NVFP4 KV quant sizes via its BF16 draft config."""
    from tensorrt_llm.llmapi.llm_args import DSparkDecodingConfig
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    total = 80 * GiB
    free = 25 * GiB
    torch_current = 50 * GiB
    torch_peak = 55 * GiB
    temp_kv = 2 * GiB
    fraction = 0.5
    inherited_quant = QuantConfig(kv_cache_quant_algo=QuantAlgo.NVFP4)
    draft_model_config = _make_simple_model_config(
        num_layers=2,
        num_kv_heads=1,
        head_dim=128,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=4096,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        quant_config=inherited_quant,
    )
    cfg = _run_configure_kv_capacity(
        monkeypatch,
        margin=None,
        total_bytes=total,
        free_bytes=free,
        torch_current=torch_current,
        torch_peak=torch_peak,
        temp_kv_bytes=temp_kv,
        fraction=fraction,
        use_v2=False,
        max_seq_len=16384,
        draft_config=draft_model_config,
        speculative_config=DSparkDecodingConfig(max_draft_len=4),
    )
    extra_cost = (total - free) - torch_current
    expected_before = total - (torch_peak + extra_cost) + temp_kv
    assert cfg.max_gpu_total_bytes == int(expected_before * fraction)
    assert draft_model_config.quant_config is inherited_quant
    assert inherited_quant.quant_mode.has_fp4_kv_cache()


def test_helix_sizing_reserves_driver_margin_and_preserves_explicit_quota(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Helix unprofiled fraction sizing deducts the driver safety margin without altering explicit quotas."""
    import torch

    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import CpType, Mapping

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (11 * GiB, 80 * GiB))
    helix_mapping = Mapping(world_size=1, cp_size=1, cp_config={"cp_type": CpType.HELIX})

    auto_cfg = KvCacheConfig(free_gpu_memory_fraction=0.9)
    auto_creator = _make_creator_for_sizing(
        kv_cache_config=auto_cfg, margin=None, mapping=helix_mapping, is_disagg=True
    )
    auto_creator._configure_helix_kv_cache_capacity()
    assert auto_cfg.max_gpu_total_bytes == int((11 * GiB - GiB) * 0.9)

    explicit_cfg = KvCacheConfig(free_gpu_memory_fraction=0.9, max_gpu_total_bytes=4 * GiB)
    explicit_creator = _make_creator_for_sizing(
        kv_cache_config=explicit_cfg, margin=None, mapping=helix_mapping, is_disagg=True
    )
    explicit_creator._configure_helix_kv_cache_capacity()
    assert explicit_cfg.max_gpu_total_bytes == 4 * GiB


def test_helix_sizing_exhaustion_coordinated_across_ranks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Asymmetric Helix exhaustion fails both ranks cleanly without hanging."""
    import threading

    import torch

    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import CpType, Mapping

    rank_free = {0: 512 * MiB, 1: 10 * GiB}
    rank_dists: dict[int, _RankDist] = {}
    tls = threading.local()
    monkeypatch.setattr(Distributed, "get", staticmethod(lambda mapping: rank_dists[mapping.rank]))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (rank_free[tls.rank], 80 * GiB))

    helix_creators = [
        _make_creator_for_sizing(
            kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.9),
            margin=None,
            mapping=Mapping(
                world_size=2, rank=rank, cp_size=2, cp_config={"cp_type": CpType.HELIX}
            ),
            is_disagg=True,
        )
        for rank in range(2)
    ]

    def _worker(rank: int, dist: _RankDist) -> None:
        tls.rank = rank
        rank_dists[rank] = dist
        helix_creators[rank]._configure_helix_kv_cache_capacity()

    outcomes = _run_two_ranks(_worker)
    assert isinstance(outcomes[0][1], ValueError)
    assert isinstance(outcomes[1][1], ValueError)
    assert "safety margin" in str(outcomes[0][1]) and "another rank" not in str(outcomes[0][1])
    assert "another rank" in str(outcomes[1][1])


@pytest.mark.parametrize(
    ("total_budget", "rank1_intercept", "rank1_draft_floor", "draft_cap_env"),
    [
        pytest.param(1 * GiB, 2 * GiB, None, None, id="fixed_cost_exceeds_budget"),
        pytest.param(68 * MiB, 0, 68 * MiB, None, id="exact_draft_floor_leaves_zero_target"),
        pytest.param(1 * GiB, 0, None, "5e-10", id="tiny_draft_cap_rounds_to_zero"),
    ],
)
def test_build_managers_gpu_draft_split_failure_coordinated_across_ranks(
    monkeypatch: pytest.MonkeyPatch,
    total_budget: int,
    rank1_intercept: int,
    rank1_draft_floor: int | None,
    draft_cap_env: str | None,
) -> None:
    """If only the last PP rank exhausts the target/draft GPU budget split, all ranks fail together."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    from tensorrt_llm._errors import ResourceError
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.pyexecutor._util import CacheCost
    from tensorrt_llm.llmapi.llm_args import DSparkDecodingConfig, KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    if draft_cap_env is not None:
        monkeypatch.setenv("TLLM_DRAFT_KV_GPU_BUDGET_GIB", draft_cap_env)
    else:
        monkeypatch.delenv("TLLM_DRAFT_KV_GPU_BUDGET_GIB", raising=False)

    rank_dists: dict[int, _RankDist] = {}
    monkeypatch.setattr(Distributed, "get", staticmethod(lambda mapping: rank_dists[mapping.rank]))

    creators = []
    for rank in range(2):
        mapping = Mapping(world_size=2, rank=rank, pp_size=2)
        creator = _make_creator_for_sizing(
            kv_cache_config=KvCacheConfig(
                free_gpu_memory_fraction=0.9,
                max_gpu_total_bytes=total_budget,
                use_kv_cache_manager_v2=True,
            ),
            margin=None,
            mapping=mapping,
            draft_config=_make_simple_model_config(),
            speculative_config=DSparkDecodingConfig(max_draft_len=4),
        )
        # Only rank 1 (last PP rank) exhausts the split (fixed cost > budget, exact draft
        # floor leaving zero target bytes, or a tiny env cap rounding the draft share to 0).
        if rank == 1:
            target_cost = CacheCost(slope=100, intercept=rank1_intercept, bytes_per_request=900)
            draft_cost = CacheCost(
                slope=20,
                intercept=rank1_intercept,
                bytes_per_request=100,
                quota_per_request=rank1_draft_floor,
            )
            creator._get_target_and_draft_cache_costs = Mock(return_value=(target_cost, draft_cost))
        else:
            creator._get_target_and_draft_cache_costs = Mock(return_value=None)

        def _create_manager(
            *_args: object,
            kv_cache_config_override: object = None,
            _mapping: object = mapping,
            _default_cfg: object = creator._kv_cache_config,
            **_kwargs: object,
        ) -> object:
            cfg = kv_cache_config_override if kv_cache_config_override is not None else _default_cfg
            # Mirror KVCacheManagerV2's pre-collective quota check (kv_cache_manager_v2.py:3445).
            if (cfg.max_gpu_total_bytes or 0) <= 0 and cfg.max_tokens is None:
                raise AssertionError("Quota not set")
            _util._any_rank_failed(False, _mapping)
            return SimpleNamespace(shutdown=lambda: None)

        creator._create_kv_cache_manager = Mock(side_effect=_create_manager)
        creator._create_one_model_draft_kv_cache_manager = Mock(side_effect=_create_manager)
        creators.append(creator)

    def _worker(rank: int, dist: _RankDist) -> None:
        rank_dists[rank] = dist
        creators[rank].build_managers({}, estimating_kv_cache=False)

    outcomes = _run_two_ranks(_worker)
    assert isinstance(outcomes[0][1], ResourceError)
    assert isinstance(outcomes[1][1], ResourceError)
    assert "another rank" in str(outcomes[0][1])
    assert "another rank" not in str(outcomes[1][1])


def test_draft_split_preserves_offload_zero_share_and_capped_gpu_feasibility(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
) -> None:
    """Offload tiers keep zero target shares and TLLM_DRAFT_KV_GPU_BUDGET_GIB can make GPU splits feasible."""
    from unittest.mock import Mock

    from tensorrt_llm._torch.pyexecutor._util import CacheCost
    from tensorrt_llm.llmapi.llm_args import DSparkDecodingConfig, KvCacheConfig

    creator = _make_creator_for_sizing(
        kv_cache_config=KvCacheConfig(
            max_gpu_total_bytes=1 * GiB,
            host_cache_size=1 * GiB,
            disk_cache_size=2 * GiB,
            disk_cache_path=str(tmp_path),
            use_kv_cache_manager_v2=True,
        ),
        margin=0,
        draft_config=_make_simple_model_config(),
        speculative_config=DSparkDecodingConfig(max_draft_len=4),
    )
    # Zero target slope (windowed target) + full-attention draft: host and disk go entirely to draft.
    creator._get_target_and_draft_cache_costs = Mock(
        return_value=(CacheCost(slope=0, intercept=100), CacheCost(slope=20, intercept=0))
    )
    host_target, host_draft = creator._split_kv_cache_budget_for_draft("host_cache_size")
    assert host_target.host_cache_size == 0
    assert host_draft.host_cache_size == 1 * GiB
    disk_target, disk_draft = creator._split_kv_cache_budget_for_draft("disk_cache_size")
    assert disk_target.disk_cache_size == 0
    assert disk_draft.disk_cache_size == 2 * GiB

    # Zero target weight with TLLM_DRAFT_KV_GPU_BUDGET_GIB=0.25 leaves 768 MiB target / 256 MiB draft.
    monkeypatch.setenv("TLLM_DRAFT_KV_GPU_BUDGET_GIB", "0.25")
    creator._get_target_and_draft_cache_costs = Mock(
        return_value=(
            CacheCost(slope=80, bytes_per_request=0),
            CacheCost(slope=20, bytes_per_request=256 * MiB),
        )
    )
    gpu_target, gpu_draft = creator._split_kv_cache_budget_for_draft("max_gpu_total_bytes")
    assert gpu_draft.max_gpu_total_bytes == 256 * MiB
    assert gpu_target.max_gpu_total_bytes == 768 * MiB
