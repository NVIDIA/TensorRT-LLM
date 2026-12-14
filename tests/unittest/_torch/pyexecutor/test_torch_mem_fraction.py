# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The PyTorch memory cap leaves up to 1 GiB, or the model's declared margin, to the driver."""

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


# --- Driver safety margin KV-sizing reserve & V1/V2 budget coordination -------


class _BarrierDistributed:
    """Two-rank in-process collective coordinator for CPU tests (timeout guards hangs)."""

    def __init__(self, world_size: int = 2, timeout: float = 5.0) -> None:
        import threading

        self._world_size = world_size
        self._timeout = timeout
        self._lock = threading.Lock()
        self._barrier = threading.Barrier(world_size, timeout=timeout)
        self._values: list[object] = [None] * world_size

    def for_rank(self, rank: int):
        parent = self

        class _RankDist:
            def allreduce(self, value, op):
                from tensorrt_llm._torch.distributed.communicator import ReduceOp

                parent._values[rank] = value
                parent._barrier.wait()
                snapshot = list(parent._values)
                parent._barrier.wait()
                if op == ReduceOp.MAX:
                    return max(snapshot)
                if op == ReduceOp.MIN:
                    return min(snapshot)
                raise ValueError(f"Unsupported ReduceOp: {op}")

            def allgather(self, value):
                parent._values[rank] = value
                parent._barrier.wait()
                snapshot = list(parent._values)
                parent._barrier.wait()
                return snapshot

        return _RankDist()


def _run_two_ranks(fn):
    """Run ``fn(rank, dist)`` concurrently on 2 threads and return per-rank (result, exc)."""
    import threading

    coord = _BarrierDistributed(world_size=2)
    outcomes: list[tuple[object, BaseException | None]] = [(None, None), (None, None)]

    def _worker(rank: int) -> None:
        try:
            outcomes[rank] = (fn(rank, coord.for_rank(rank)), None)
        except BaseException as exc:
            outcomes[rank] = (None, exc)

    threads = [threading.Thread(target=_worker, args=(rank,)) for rank in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10.0)
        assert not thread.is_alive(), "Rank thread hung waiting on a collective"
    return outcomes


def test_negative_safety_margin_rejected(monkeypatch):
    with pytest.raises(ValueError, match="non-negative"):
        _torch_cap(monkeypatch, mem_free=10 * GiB, mem_reserved=0, margin=-1)


def _make_simple_model_config(
    *,
    num_layers: int = 2,
    num_kv_heads: int | list[int] = 2,
    head_dim: int = 128,
    dtype=None,
    attn_backend: str = "TRTLLM",
    layer_types: list[str] | None = None,
    sliding_window: int | None = None,
    kv_lora_rank: int | None = None,
    qk_rope_head_dim: int | None = None,
    kv_cache_quant_algo=None,
):
    import torch
    from transformers import PretrainedConfig

    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.models.modeling_utils import QuantConfig

    if dtype is None:
        dtype = torch.bfloat16
    num_heads = num_kv_heads if isinstance(num_kv_heads, int) else max(num_kv_heads)
    num_heads = max(num_heads, 2)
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
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        torch_dtype=dtype,
        max_position_embeddings=32768,
        **extra,
    )
    quant_config = (
        QuantConfig(kv_cache_quant_algo=kv_cache_quant_algo)
        if kv_cache_quant_algo is not None
        else None
    )
    return ModelConfig(
        pretrained_config=pretrained,
        quant_config=quant_config,
        attn_backend=attn_backend,
    )


def _make_creator_for_sizing(
    *,
    kv_cache_config,
    margin: int | None = None,
    mapping=None,
    manager_cls=None,
    target_model_config=None,
    draft_config=None,
    speculative_config=None,
    max_seq_len: int = 4096,
    max_num_tokens: int = 2048,
    max_batch_size: int = 8,
    tokens_per_block: int = 64,
    is_disagg: bool = False,
    kv_cache_compression_config=None,
    skip_est: bool = False,
    enable_chunked_prefill: bool = False,
    use_real_selector: bool = False,
):
    from types import SimpleNamespace
    from unittest.mock import patch

    from tensorrt_llm._torch.attention.backends.interface import AttentionRuntimeFeatures
    from tensorrt_llm._torch.pyexecutor._util import KvCacheCreator
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm.mapping import Mapping

    if mapping is None:
        mapping = Mapping()
    if target_model_config is None:
        target_model_config = _make_simple_model_config()
    if manager_cls is None:
        manager_cls = KVCacheManagerV2
    model = SimpleNamespace(
        model_config=target_model_config,
        config=target_model_config.pretrained_config,
        runtime_hooks=RuntimeHooks(torch_mem_safety_margin=margin),
    )
    model_engine = SimpleNamespace(
        model=model,
        mapping=mapping,
        input_processor=None,
        cuda_graph_batch_sizes=[],
        cuda_graph_padding_enabled=False,
        max_cuda_graph_batch_size=max_batch_size,
        attn_runtime_features=AttentionRuntimeFeatures(chunked_prefill=enable_chunked_prefill),
        mm_encoder_output_budget_bytes=None,
        mm_encoder_cache=None,
    )
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

    llm_args = TorchLlmArgs(
        model="dummy",
        checkpoint_format="HF",
        kv_cache_config=kv_cache_config,
        enable_chunked_prefill=enable_chunked_prefill,
        kv_cache_compression_config=kv_cache_compression_config,
    )
    from contextlib import nullcontext

    selector_ctx = (
        nullcontext()
        if use_real_selector
        else patch.object(
            KvCacheCreator, "_get_model_kv_cache_manager_cls", return_value=manager_cls
        )
    )
    with selector_ctx:
        return KvCacheCreator(
            model_engine=model_engine,
            mapping=mapping,
            net_max_seq_len=max_seq_len,
            kv_connector_manager=None,
            max_num_tokens=max_num_tokens,
            max_beam_width=1,
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
            max_batch_size=max_batch_size,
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
    monkeypatch,
    *,
    margin: int | None,
    total_bytes: int = 80 * GiB,
    free_bytes: int = 25 * GiB,
    torch_current: int = 50 * GiB,
    torch_peak: int = 55 * GiB,
    temp_kv_bytes: int = 2 * GiB,
    fraction: float = 0.9,
    max_gpu_total_bytes: int | None = None,
    use_v2: bool = True,
    mapping=None,
):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import Mock

    import torch

    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager, ResourceManagerType
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig

    kv_cfg = KvCacheConfig(
        free_gpu_memory_fraction=fraction,
        max_gpu_total_bytes=max_gpu_total_bytes or 0,
        use_kv_cache_manager_v2=use_v2,
    )
    creator = _make_creator_for_sizing(
        kv_cache_config=kv_cfg,
        margin=margin,
        mapping=mapping,
        manager_cls=KVCacheManagerV2 if use_v2 else KVCacheManager,
    )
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
        dist=SimpleNamespace(
            mapping=creator._mapping,
            broadcast=lambda value, root: value,
        ),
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
    monkeypatch.setattr(_util, "get_attention_workspace_fixed_bytes", lambda *a, **kw: 0)
    monkeypatch.setattr(_util, "get_attention_workspace_bytes_per_token", lambda *a, **kw: 0)
    creator.configure_kv_cache_capacity(py_executor)
    return creator._kv_cache_config


@pytest.mark.parametrize(
    ("margin", "expected_reserve"),
    [
        (None, GiB),
        (GiB, GiB),
        (0, 0),
        (512 * MiB, 512 * MiB),
        (4 * GiB, GiB),
    ],
)
def test_configure_kv_cache_capacity_reserves_driver_margin(monkeypatch, margin, expected_reserve):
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


def test_configure_kv_cache_capacity_v1_applies_byte_cap_before_max_tokens(monkeypatch):
    """A binding max_gpu_total_bytes limit constrains V1 derived max_tokens."""
    cap_bytes = 2 * GiB
    cfg = _run_configure_kv_capacity(
        monkeypatch,
        margin=GiB,
        max_gpu_total_bytes=cap_bytes,
        use_v2=False,
    )
    assert cfg.max_gpu_total_bytes == cap_bytes
    # 2 layers * 2 (K/V) * 2 heads * 128 head_dim * 2 bytes = 2048 B/token.
    assert cfg.max_tokens == cap_bytes // 2048


def test_configure_kv_cache_capacity_exhaustion_coordinated_across_ranks(monkeypatch):
    """When one rank's KV budget exhausts after reserving the 1 GiB margin, all ranks fail together."""
    import torch

    from tensorrt_llm._errors import ResourceError
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm.mapping import Mapping

    rank_free = {0: 400 * MiB, 1: 10 * GiB}
    rank_dists: dict[int, object] = {}
    monkeypatch.setattr(Distributed, "get", staticmethod(lambda m: rank_dists[m.rank]))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(_util, "get_attention_workspace_fixed_bytes", lambda *a, **kw: 0)
    monkeypatch.setattr(_util, "get_attention_workspace_bytes_per_token", lambda *a, **kw: 0)

    import threading

    tls = threading.local()
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (rank_free[tls.rank], 80 * GiB))
    monkeypatch.setattr(
        torch.cuda,
        "memory_stats",
        lambda: {"allocated_bytes.all.current": 70 * GiB, "allocated_bytes.all.peak": 70 * GiB},
    )

    def _worker(rank: int, dist) -> None:
        from tensorrt_llm.llmapi.llm_args import KvCacheConfig

        tls.rank = rank
        rank_dists[rank] = dist
        mapping = Mapping(world_size=2, rank=rank, tp_size=2)
        creator = _make_creator_for_sizing(
            kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.9),
            margin=None,
            mapping=mapping,
            skip_est=True,
        )
        creator.configure_kv_cache_capacity(None)

    outcomes = _run_two_ranks(_worker)
    assert isinstance(outcomes[0][1], ResourceError)
    assert isinstance(outcomes[1][1], ResourceError)


def test_helix_sizing_reserves_driver_margin_and_preserves_explicit_quota(monkeypatch):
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


def test_helix_sizing_exhaustion_coordinated_across_ranks(monkeypatch):
    """Asymmetric Helix exhaustion fails both ranks cleanly without hanging."""
    import threading

    import torch

    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import CpType, Mapping

    rank_free = {0: 512 * MiB, 1: 10 * GiB}
    rank_dists: dict[int, object] = {}
    tls = threading.local()
    monkeypatch.setattr(Distributed, "get", staticmethod(lambda m: rank_dists[m.rank]))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (rank_free[tls.rank], 80 * GiB))

    def _worker(rank: int, dist) -> None:
        tls.rank = rank
        rank_dists[rank] = dist
        mapping = Mapping(world_size=2, rank=rank, cp_size=2, cp_config={"cp_type": CpType.HELIX})
        creator = _make_creator_for_sizing(
            kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.9),
            margin=None,
            mapping=mapping,
            is_disagg=True,
        )
        creator._configure_helix_kv_cache_capacity()

    outcomes = _run_two_ranks(_worker)
    assert isinstance(outcomes[0][1], ValueError)
    assert isinstance(outcomes[1][1], ValueError)


def test_v1_get_cache_size_per_token_replicates_kv_head_under_tp():
    """V1 cost estimate uses ceiling KV-head replication matching KVCacheManager.__init__."""
    from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
    from tensorrt_llm.mapping import Mapping

    model_cfg = _make_simple_model_config(num_layers=2, num_kv_heads=1, head_dim=128)
    tp2 = Mapping(world_size=2, rank=0, tp_size=2)
    # 2 layers * 2 (K/V) * ceil(1/2)=1 head * 128 dim * 2 bytes (BF16) = 1024 B/token.
    assert KVCacheManager.get_cache_size_per_token(model_cfg, tp2) == 1024


def test_v1_direct_sizing_reserves_driver_margin_and_honors_byte_share(monkeypatch):
    """Direct V1 calculate_max_num_blocks deducts free_gpu_memory_reserve and enforces max_gpu_total_bytes."""
    import torch

    from tensorrt_llm._errors import ResourceError
    from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    mgr = object.__new__(KVCacheManager)
    mgr.kv_factor = 2
    mgr.num_kv_heads_per_layer = [1, 1]
    mgr.total_num_kv_heads_per_layer = [1, 1]
    mgr.head_dim = 128
    mgr.dtype = DataType.BF16
    # 2 layers * 2 * 1 * 128 * 2 = 1024 B/token; 64 tokens/block = 64 KiB/block.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (5 * GiB, 80 * GiB))

    blocks_reserved, _ = mgr.calculate_max_num_blocks(
        KvCacheConfig(free_gpu_memory_fraction=0.5),
        head_dim=128,
        tokens_per_block=64,
        mapping=Mapping(),
        dtype=DataType.BF16,
        synchronize_across_ranks=False,
        free_gpu_memory_reserve=GiB,
    )
    # Usable = 4 GiB, fraction 0.5 -> 2 GiB -> 2 GiB / 64 KiB = 32768 blocks.
    assert blocks_reserved == (2 * GiB) // (64 * 1024)

    # Byte share enforced when smaller than live fraction limit.
    blocks_capped, _ = mgr.calculate_max_num_blocks(
        KvCacheConfig(free_gpu_memory_fraction=0.5, max_gpu_total_bytes=512 * MiB),
        head_dim=128,
        tokens_per_block=64,
        mapping=Mapping(),
        dtype=DataType.BF16,
        synchronize_across_ranks=False,
        free_gpu_memory_reserve=GiB,
    )
    assert blocks_capped == (512 * MiB) // (64 * 1024)

    # Live free-memory limit still binds when smaller than max_gpu_total_bytes / max_tokens.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (4 * GiB, 80 * GiB))
    blocks_live_clamped, _ = mgr.calculate_max_num_blocks(
        KvCacheConfig(
            free_gpu_memory_fraction=0.5,
            max_gpu_total_bytes=8 * GiB,
            max_tokens=(8 * GiB) // 1024,
        ),
        head_dim=128,
        tokens_per_block=64,
        mapping=Mapping(),
        dtype=DataType.BF16,
        synchronize_across_ranks=False,
        free_gpu_memory_reserve=0,
    )
    assert blocks_live_clamped == (2 * GiB) // (64 * 1024)

    # Purely explicit byte limit (fraction=None) skips fraction clamping.
    explicit_byte_cfg = KvCacheConfig(max_gpu_total_bytes=8 * GiB)
    explicit_byte_cfg.free_gpu_memory_fraction = None
    blocks_explicit_only, _ = mgr.calculate_max_num_blocks(
        explicit_byte_cfg,
        head_dim=128,
        tokens_per_block=64,
        mapping=Mapping(),
        dtype=DataType.BF16,
        synchronize_across_ranks=False,
        free_gpu_memory_reserve=GiB,
    )
    assert blocks_explicit_only == (8 * GiB) // (64 * 1024)

    # Real two-window VSWA sizing (512 B/token/layer, 64 tokens/block = 32 KiB/block per window).
    vswa_mgr = object.__new__(KVCacheManager)
    vswa_mgr.kv_factor = 2
    vswa_mgr.num_local_layers = 2
    vswa_mgr.num_kv_heads_per_layer = [1, 1]
    vswa_mgr.total_num_kv_heads_per_layer = [1, 1]
    vswa_mgr.head_dim = 128
    vswa_mgr.dtype = DataType.BF16
    vswa_mgr.tokens_per_block = 64
    vswa_mgr.is_linear_attention = False
    vswa_mgr.is_vswa = True
    vswa_mgr.pool_configurations = None
    vswa_mgr.max_attention_window_vec = [128, 2048]

    blocks_vswa_clamped = vswa_mgr.calculate_max_num_blocks_for_vswa(
        KvCacheConfig(free_gpu_memory_fraction=0.5, max_gpu_total_bytes=8 * GiB),
        free_gpu_memory_reserve=0,
    )
    assert blocks_vswa_clamped == {
        128: (GiB // (32 * 1024), 0),
        2048: (GiB // (32 * 1024), 0),
    }

    # Explicit fraction=0 must not fall back to 0.9; it enforces zero primary blocks.
    vswa_mgr.max_attention_window_vec = [128, 2048]
    blocks_vswa_zero = vswa_mgr.calculate_max_num_blocks_for_vswa(
        KvCacheConfig(free_gpu_memory_fraction=0.0, max_gpu_total_bytes=8 * GiB),
        free_gpu_memory_reserve=0,
    )
    assert all(primary == 0 for primary, _ in blocks_vswa_zero.values())

    # Reserve applies before fraction in VSWA.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (5 * GiB, 80 * GiB))
    vswa_mgr.max_attention_window_vec = [128, 2048]
    blocks_vswa_reserved = vswa_mgr.calculate_max_num_blocks_for_vswa(
        KvCacheConfig(free_gpu_memory_fraction=0.5),
        free_gpu_memory_reserve=GiB,
    )
    assert blocks_vswa_reserved == {
        128: (GiB // (32 * 1024), 0),
        2048: (GiB // (32 * 1024), 0),
    }

    # Purely explicit byte cap (fraction=None) skips fraction clamping in VSWA.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (4 * GiB, 80 * GiB))
    vswa_mgr.max_attention_window_vec = [128, 2048]
    blocks_vswa_explicit = vswa_mgr.calculate_max_num_blocks_for_vswa(
        explicit_byte_cfg,
        free_gpu_memory_reserve=GiB,
    )
    assert blocks_vswa_explicit == {
        128: ((4 * GiB) // (32 * 1024), 0),
        2048: ((4 * GiB) // (32 * 1024), 0),
    }

    # Linear-attention sizing with zero computed primary pool (fraction=0 or tiny fraction rounding to 0)
    # raises ResourceError before division rather than ZeroDivisionError.
    vswa_mgr.is_linear_attention = True
    for zero_frac in (0.0, 1e-15):
        with pytest.raises(ResourceError, match="non-positive"):
            vswa_mgr.calculate_max_num_blocks_for_vswa(
                KvCacheConfig(free_gpu_memory_fraction=zero_frac, max_gpu_total_bytes=8 * GiB),
                free_gpu_memory_reserve=GiB,
            )
    vswa_mgr.is_linear_attention = False

    # Exhausted free memory raises ResourceError.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (512 * MiB, 80 * GiB))
    with pytest.raises(ResourceError, match="safety margin"):
        mgr.calculate_max_num_blocks(
            KvCacheConfig(free_gpu_memory_fraction=0.5),
            head_dim=128,
            tokens_per_block=64,
            mapping=Mapping(),
            dtype=DataType.BF16,
            synchronize_across_ranks=False,
            free_gpu_memory_reserve=GiB,
        )


def test_v1_direct_separate_draft_shared_reserve_and_mixed_layout_and_caps(monkeypatch):
    """Real V1 builders preserve reserve on direct separate-draft and configured live free-memory rechecks."""
    from unittest.mock import MagicMock

    import torch

    from tensorrt_llm._torch.pyexecutor import resource_manager as rm_mod
    from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager, ResourceManagerType
    from tensorrt_llm.llmapi.llm_args import Eagle3DecodingConfig, KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    class _MockStream:
        cuda_stream = 0

    def _make_mock_cpp(*args, **kwargs):
        mock_impl = MagicMock()
        mock_impl.get_block_pool_pointers.return_value = torch.empty(0)
        mock_impl.get_block_scale_pool_pointers.return_value = torch.empty(0)
        mock_impl.get_layer_to_pool_mapping.return_value = [0]
        mock_impl.num_pools = 1
        mock_impl.max_blocks_per_seq = 1
        return mock_impl

    monkeypatch.setattr(rm_mod, "KVCacheManagerCpp", _make_mock_cpp)
    monkeypatch.setattr(torch.cuda, "Stream", _MockStream)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **kw: None)
    monkeypatch.setattr(_util, "_register_kv_cache_monitor_providers", lambda *a, **kw: None)

    # 1 target layer + 1 Eagle3 draft layer: equal 512 B/token (32 KiB/block) each.
    target_cfg = _make_simple_model_config(
        num_layers=1, num_kv_heads=1, head_dim=128, attn_backend="VANILLA"
    )
    draft_cfg = _make_simple_model_config(
        num_layers=1, num_kv_heads=1, head_dim=128, attn_backend="VANILLA"
    )
    spec_cfg = Eagle3DecodingConfig(max_draft_len=1, speculative_model="draft-model")
    block_bytes = 32 * 1024

    def _run_real_build(
        kv_cfg: KvCacheConfig,
        free_readings: list[int],
        *,
        with_draft: bool = True,
        capacity_configured: bool = False,
    ) -> dict[str, int]:
        readings = iter(free_readings)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (next(readings), 80 * GiB))
        creator = _make_creator_for_sizing(
            kv_cache_config=kv_cfg,
            margin=None,
            mapping=Mapping(),
            manager_cls=KVCacheManager,
            target_model_config=target_cfg,
            draft_config=draft_cfg if with_draft else None,
            speculative_config=spec_cfg if with_draft else None,
            max_seq_len=2048,
        )
        if capacity_configured:
            creator._capacity_configured = True
        resources: dict = {}
        creator.build_managers(resources, estimating_kv_cache=False)
        target_mgr = resources[ResourceManagerType.KV_CACHE_MANAGER]
        draft_mgr = resources[ResourceManagerType.DRAFT_KV_CACHE_MANAGER]
        out = {"target": target_mgr.blocks_in_primary_pool}
        if draft_mgr is not None:
            out["draft"] = draft_mgr.blocks_in_primary_pool
            draft_mgr.shutdown()
        target_mgr.shutdown()
        return out

    # Case 1: direct V1 separate target+draft with steady free memory (8 GiB at split and target,
    # 4.85 GiB after target takes 3.15 GiB). Neither manager double-deducts the 1 GiB reserve.
    expected_half_share = int(7 * GiB * 0.9) // 2
    steady_cfg = KvCacheConfig(
        free_gpu_memory_fraction=0.9, max_tokens=10_000_000, use_kv_cache_manager_v2=False
    )
    steady_blocks = _run_real_build(steady_cfg, [8 * GiB, 8 * GiB, 8 * GiB - expected_half_share])
    assert steady_blocks["target"] == expected_half_share // block_bytes
    assert steady_blocks["draft"] == expected_half_share // block_bytes
    assert steady_cfg.max_gpu_total_bytes == 0

    # Case 2: direct V1 separate target+draft when free memory falls to 2 GiB before construction.
    # Both explicit 0.9 and unset (None -> 0.9) recheck live free memory WITH the 1 GiB reserve -> 0.90 GiB.
    expected_dropped_blocks = int(0.9 * (2 * GiB - GiB)) // block_bytes
    for unset_fraction in (False, True):
        drop_cfg = KvCacheConfig(
            free_gpu_memory_fraction=0.9,
            max_tokens=None,
            max_gpu_total_bytes=0,
            use_kv_cache_manager_v2=False,
        )
        if unset_fraction:
            drop_cfg.free_gpu_memory_fraction = None
        dropped_blocks = _run_real_build(drop_cfg, [8 * GiB, 2 * GiB, 2 * GiB])
        assert dropped_blocks["target"] == expected_dropped_blocks
        assert dropped_blocks["draft"] == expected_dropped_blocks

    # Case 3: binding max_tokens=1024 caps joint budget (1024 * 1024 B = 1 MiB -> 16 blocks each).
    kv_cfg_bound = KvCacheConfig(
        free_gpu_memory_fraction=0.875,
        max_tokens=1024,
        use_kv_cache_manager_v2=False,
    )
    bound_blocks = _run_real_build(kv_cfg_bound, [8 * GiB, 8 * GiB, 8 * GiB])
    assert bound_blocks["target"] == 16
    assert bound_blocks["draft"] == 16

    # Case 4: configured V1 build (after configure_kv_cache_capacity) keeps the full configured
    # 6.30 GiB budget when 8 GiB remains free, and clamps to 0.90 GiB (respecting the 1 GiB reserve)
    # if free memory falls to 2 GiB before final pool construction.
    configured_bytes = int(7 * GiB * 0.9)
    cfg_steady = KvCacheConfig(
        free_gpu_memory_fraction=0.9,
        max_gpu_total_bytes=configured_bytes,
        use_kv_cache_manager_v2=False,
    )
    assert (
        _run_real_build(cfg_steady, [8 * GiB], with_draft=False, capacity_configured=True)["target"]
        == configured_bytes // block_bytes
    )
    cfg_drop = KvCacheConfig(
        free_gpu_memory_fraction=0.9,
        max_gpu_total_bytes=configured_bytes,
        use_kv_cache_manager_v2=False,
    )
    assert (
        _run_real_build(cfg_drop, [2 * GiB], with_draft=False, capacity_configured=True)["target"]
        == expected_dropped_blocks
    )

    # Case 5: variable per-layer target geometry selects KVCacheManagerV2 even with
    # use_kv_cache_manager_v2=False, while the uniform dense draft independently selects V1
    # KVCacheManager. The V2 target must not suppress the 1 GiB reserve for its V1 draft,
    # and must not receive free_gpu_memory_reserve itself.
    from tensorrt_llm._torch.model_config import KVCacheLayerSpec
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    var_target_cfg = _make_simple_model_config(
        num_layers=2, num_kv_heads=1, head_dim=128, attn_backend="VANILLA"
    )
    var_target_cfg.set_kv_cache_layer_specs(
        (
            KVCacheLayerSpec(head_dim=64, num_kv_heads=1, num_q_heads=2),
            KVCacheLayerSpec(head_dim=128, num_kv_heads=1, num_q_heads=2),
        )
    )
    v2_target_kwargs: list[dict[str, object]] = []

    def _fake_v2_init(self, *args, **kwargs):
        v2_target_kwargs.append(dict(kwargs))
        self.max_seq_len = kwargs["max_seq_len"]

    monkeypatch.setattr(KVCacheManagerV2, "__init__", _fake_v2_init)
    monkeypatch.setattr(KVCacheManagerV2, "shutdown", lambda self: None)

    def _run_v2_target_v1_draft(free_mem_bytes: int) -> int:
        v2_target_kwargs.clear()
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (free_mem_bytes, 80 * GiB))
        # 5 GiB joint budget splits 3 GiB target (768 B/tok) / 2 GiB draft (512 B/tok).
        mixed_cfg = KvCacheConfig(
            free_gpu_memory_fraction=0.9,
            max_gpu_total_bytes=5 * GiB,
            enable_block_reuse=False,
            use_kv_cache_manager_v2=False,
        )
        creator = _make_creator_for_sizing(
            kv_cache_config=mixed_cfg,
            margin=None,
            mapping=Mapping(),
            target_model_config=var_target_cfg,
            draft_config=draft_cfg,
            speculative_config=spec_cfg,
            max_seq_len=2048,
            max_batch_size=4096,
            use_real_selector=True,
        )
        assert creator._kv_cache_manager_cls is KVCacheManagerV2
        assert creator._is_kv_cache_manager_v2 is True
        creator._capacity_configured = True
        resources: dict = {}
        creator.build_managers(resources, estimating_kv_cache=False)
        target_mgr = resources[ResourceManagerType.KV_CACHE_MANAGER]
        draft_mgr = resources[ResourceManagerType.DRAFT_KV_CACHE_MANAGER]
        assert isinstance(target_mgr, KVCacheManagerV2)
        assert type(draft_mgr) is KVCacheManager
        assert len(v2_target_kwargs) == 1
        assert "free_gpu_memory_reserve" not in v2_target_kwargs[0]
        draft_blocks = draft_mgr.blocks_in_primary_pool
        draft_mgr.shutdown()
        target_mgr.shutdown()
        return draft_blocks

    assert _run_v2_target_v1_draft(2 * GiB) == expected_dropped_blocks
    assert _run_v2_target_v1_draft(8 * GiB) == (2 * GiB) // block_bytes


def test_v1_direct_separate_draft_zero_margin_asymmetric_exhaustion_coordinates(monkeypatch):
    """Even with explicit margin=0, an exhausted rank coordinates with peers before raising."""
    import threading

    import torch

    from tensorrt_llm._errors import ResourceError
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
    from tensorrt_llm.llmapi.llm_args import Eagle3DecodingConfig, KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    rank_free = {0: 0, 1: 8 * GiB}
    rank_dists: dict[int, object] = {}
    tls = threading.local()
    monkeypatch.setattr(Distributed, "get", staticmethod(lambda m: rank_dists[m.rank]))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (rank_free[tls.rank], 80 * GiB))

    target_cfg = _make_simple_model_config(
        num_layers=2, num_kv_heads=2, head_dim=128, attn_backend="VANILLA"
    )
    draft_cfg = _make_simple_model_config(
        num_layers=1, num_kv_heads=2, head_dim=128, attn_backend="VANILLA"
    )
    spec_cfg = Eagle3DecodingConfig(max_draft_len=1, speculative_model="draft-model")

    def _worker(rank: int, dist) -> None:
        tls.rank = rank
        rank_dists[rank] = dist
        creator = _make_creator_for_sizing(
            kv_cache_config=KvCacheConfig(
                free_gpu_memory_fraction=0.9, use_kv_cache_manager_v2=False
            ),
            margin=0,
            mapping=Mapping(world_size=2, rank=rank, tp_size=2),
            manager_cls=KVCacheManager,
            target_model_config=target_cfg,
            draft_config=draft_cfg,
            speculative_config=spec_cfg,
        )
        creator.build_managers({}, estimating_kv_cache=False)

    outcomes = _run_two_ranks(_worker)
    assert isinstance(outcomes[0][1], ResourceError)
    assert isinstance(outcomes[1][1], ResourceError)


def test_mixed_mamba_hybrid_cache_manager_accepts_free_gpu_memory_reserve(monkeypatch):
    """MixedMambaHybridCacheManager accepts and forwards free_gpu_memory_reserve to KVCacheManager."""
    import torch

    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.legacy import (
        MambaCacheManager,
        MixedMambaHybridCacheManager,
    )
    from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
    from tensorrt_llm.bindings.internal.batch_manager import CacheType as CacheTypeCpp
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    forwarded: dict[str, object] = {}
    monkeypatch.setattr(MambaCacheManager, "__init__", lambda self, *a, **kw: None)

    def _fake_kv_init(self, *args, **kwargs):
        forwarded.update(kwargs)

    monkeypatch.setattr(KVCacheManager, "__init__", _fake_kv_init)
    MixedMambaHybridCacheManager(
        mamba_d_state=16,
        mamba_d_conv=4,
        mamba_num_heads=4,
        mamba_n_groups=1,
        mamba_head_dim=16,
        mamba_num_layers=1,
        mamba_layer_mask=[True, False],
        mamba_cache_dtype=torch.bfloat16,
        mamba_ssm_cache_dtype=torch.float32,
        kv_cache_config=KvCacheConfig(enable_block_reuse=False),
        kv_cache_type=CacheTypeCpp.SELF,
        num_layers=1,
        layer_mask=[False, True],
        num_kv_heads=2,
        head_dim=64,
        tokens_per_block=32,
        max_seq_len=512,
        max_batch_size=4,
        mapping=Mapping(),
        free_gpu_memory_reserve=GiB,
    )
    assert forwarded["free_gpu_memory_reserve"] == GiB
