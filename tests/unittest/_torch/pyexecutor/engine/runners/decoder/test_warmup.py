# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import contextlib
import gc
import os
import sys
import unittest
import weakref
from collections.abc import Iterator
from dataclasses import replace
from functools import partial
from queue import Queue
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING
from unittest import mock
from unittest.mock import Mock, call, patch

import pytest
import torch
from _torch.pyexecutor.engine.runners.decoder.utils import (
    cpu_decoder_runner,
    decoder_config,
    decoder_graphs,
    decoder_warmup,
)
from _torch.pyexecutor.engine_test_utils import (
    DummyModel,
    _agreement,
    _capture_tllm_logs,
    _create_request,
    kv_cache_manager,
)
from test_common.interface_checks import mock_target

import tensorrt_llm._torch.moe.fused_moe.per_layer_dynamic_eplb.manager as eplb_manager_module
import tensorrt_llm._torch.pyexecutor.engine.model_call as model_call_module
import tensorrt_llm._torch.pyexecutor.engine.runners.decoder.graphs as graphs_module
import tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup as decoder_warmup_module
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.attention.backends.vanilla import VanillaAttention
from tensorrt_llm._torch.custom_ops.torch_custom_ops import MXFP8GemmRunner
from tensorrt_llm._torch.models.modeling_utils import DecoderModelForCausalLM, remove_weights
from tensorrt_llm._torch.modules.fla.gdn_metadata import GDNMambaMetadata
from tensorrt_llm._torch.modules.kimi_kda.kimi_k3_mamba_metadata import KimiK3MambaMetadata
from tensorrt_llm._torch.modules.linear import MXFP8LinearMethod
from tensorrt_llm._torch.moe.fused_moe.per_layer_dynamic_eplb import PerLayerDynamicMoeLoadBalancer
from tensorrt_llm._torch.pyexecutor.config_utils import is_decode_only
from tensorrt_llm._torch.pyexecutor.engine.cuda_graph import filter_prefill_capture_num_tokens
from tensorrt_llm._torch.pyexecutor.engine.model_call import ModelCaller
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import warmup as warmup_module
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.graphs import DecoderCudaGraphs
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.metadata import DecoderMetadata
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup import (
    AutotunerWarmupMode,
    DecoderWarmup,
)
from tensorrt_llm._torch.pyexecutor.engine.runners.interface import ScheduledInputs
from tensorrt_llm._torch.pyexecutor.guided_decoder import CapturableGuidedDecoder
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManager, ResourceManagerType
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.pyexecutor.warmup_timer import _WarmupTimer
from tensorrt_llm._torch.utils import is_torch_compiling, torch_compiling
from tensorrt_llm.llmapi.llm_args import (
    BaseSparseAttentionConfig,
    DecodingBaseConfig,
    DeepSeekSparseAttentionConfig,
    DeepSeekV4SparseAttentionConfig,
    DraftTargetDecodingConfig,
    MTPDecodingConfig,
    NGramDecodingConfig,
    PARDDecodingConfig,
    PrefillCudaGraphBackend,
    SparseKvCacheOffloadConfig,
)
from tensorrt_llm.mapping import Mapping

if TYPE_CHECKING:
    from collections.abc import Callable

    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import DecoderRunner
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.config import DecoderRunnerConfig


@contextlib.contextmanager
def _warmup_and_resources() -> Iterator[tuple[DecoderWarmup, ResourceManager]]:
    config = decoder_config()
    model = DummyModel(torch.half)
    backend = Mock(enabled=True, is_warmup_only=False)
    backend.allow_capture.side_effect = contextlib.nullcontext
    graphs = decoder_graphs(config, model=model, cuda_graph_runner=backend)
    warmup = decoder_warmup(config, model=model, graphs=graphs)
    with kv_cache_manager(model=model, max_num_tokens=config.max_num_tokens) as manager:
        yield warmup, ResourceManager({ResourceManagerType.KV_CACHE_MANAGER: manager})


class _Tracker:
    """Records method-call order (and each call's arguments) via mock side_effects."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.call_args: dict[str, list[tuple[tuple[object, ...], dict[str, object]]]] = {}

    def __call__(self, name: str) -> Callable[..., None]:
        def _wrapped(*args: object, **kwargs: object) -> None:
            self.calls.append(name)
            self.call_args.setdefault(name, []).append((args, kwargs))

        return _wrapped


def _run_warmup_tracked(
    model_engine: DecoderWarmup,
    resource_manager: ResourceManager,
    *,
    force_helix_cp: bool = False,
    capture_logs: bool = False,
    tracker: _Tracker | None = None,
) -> tuple[list[str], list[str] | None]:
    """Patch warmup stages and cleanup operations, then run warmup.

    Optionally force helix CP and capture logs. Pass ``tracker`` to inspect the
    recorded call arguments. Returns (call_order_list, log_records_or_None).
    """
    if tracker is None:
        tracker = _Tracker()
    # Engines left by earlier tests are cyclic; finalize them before tracking.
    gc.collect()
    # Observe this module's explicit cleanup without counting unrelated
    # destructors triggered by gc.collect() or lazy imports.
    tracked_cuda = SimpleNamespace(**vars(torch.cuda))
    tracked_cuda.empty_cache = tracker("empty_cache")
    tracked_torch = SimpleNamespace(**vars(torch))
    tracked_torch.cuda = tracked_cuda
    helix_ctx = (
        patch.object(model_engine.mapping, "has_cp_helix", return_value=True)
        if force_helix_cp
        else contextlib.nullcontext()
    )

    with (
        helix_ctx,
        patch.object(model_engine, "_general_warmup", side_effect=tracker("general_warmup")),
        patch.object(model_engine, "_run_autotuner_warmup", side_effect=tracker("autotuner")),
        patch.object(
            model_engine,
            "_prewarm_lowm_mma_row_buckets",
            side_effect=tracker("lowm_mma_row_buckets"),
        ),
        patch.object(
            model_engine._graphs,
            "_capture_generation_cuda_graphs",
            side_effect=tracker("generation_cuda_graph"),
        ),
        patch.object(
            model_engine._graphs,
            "_capture_additional_cuda_graphs",
            side_effect=tracker("additional_cuda_graph"),
        ),
        patch.object(
            model_engine._graphs,
            "_capture_prefill_cuda_graphs",
            side_effect=tracker("prefill_cuda_graph"),
        ),
        patch(
            "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup.warmup_sampling_module",
            side_effect=tracker("sampling_warmup"),
        ),
        patch.object(decoder_warmup_module, "torch", tracked_torch),
        patch(
            "tensorrt_llm._torch.custom_ops.torch_custom_ops.MoERunner.clear_all_workspaces",
            side_effect=tracker("moe_clear"),
        ),
    ):
        if capture_logs:
            with _capture_tllm_logs() as logs:
                model_engine.run(resource_manager)
            return tracker.calls, logs
        model_engine.run(resource_manager)
        return tracker.calls, None


def _indexer_q_prewarm_owner(
    modules: list[torch.nn.Module | SimpleNamespace | Mock], tp_size: int
) -> SimpleNamespace:
    return SimpleNamespace(
        model=SimpleNamespace(modules=lambda: iter(modules)),
        mapping=SimpleNamespace(tp_size=tp_size),
        dist=Mock(),
    )


def _deepseek_v4_indexer(
    q_lora_rank: int = 256, with_wq_b: bool = True, fused_enabled: bool = True
) -> Mock:
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4 import DeepseekV4Indexer

    indexer = Mock(spec=DeepseekV4Indexer)
    indexer.wq_b = (
        SimpleNamespace(weight=torch.empty((64, q_lora_rank), dtype=torch.bfloat16))
        if with_wq_b
        else None
    )
    indexer._is_fused_project_mxfp4_enabled.return_value = fused_enabled
    return indexer


def _other_pp_stage_indexer() -> Mock:
    """Layers owned by another pipeline stage keep wq_b but lose its weight."""
    indexer = _deepseek_v4_indexer()
    indexer.wq_b = torch.nn.Linear(256, 64, bias=False)
    remove_weights(indexer.wq_b)
    return indexer


class _StandInMambaCacheManager:
    """Stand-in for a cache manager that keeps recurrent state."""

    is_context_only_cache = False
    keeps_recurrent_state = True

    def __init__(self, available_tokens: int = 8) -> None:
        self._available_tokens = available_tokens

    def get_num_available_tokens(self, **_kwargs: object) -> int:
        return self._available_tokens


@pytest.mark.cpu_only
@pytest.mark.parametrize("context_only", [False, True])
def test_general_and_memory_pool_warmups_leave_out_generation_shapes_on_context_only_cache(
    context_only: bool,
) -> None:
    """A context-only cache that is not a Mamba hybrid one runs the general and memory-pool phases.

    Both take their shapes from these lists, so the lists must hold context shapes only.
    """
    warmup = decoder_warmup(decoder_config(), agreement=_agreement(world_size=4, dwdp_size=4))
    resources = _context_only_cache_resources("fp4_mla_context_only_cache", context_only)

    max_shapes = warmup._get_max_shape_warmup_requests(resources)
    general_shapes = warmup._get_full_general_warmup_requests(resources)

    for shapes in (max_shapes, general_shapes):
        has_generation = any(num_gen > 0 for _, num_gen in shapes)
        assert has_generation is not context_only, shapes
    assert ((1, 1) in general_shapes) is not context_only


def _engine(
    *, world_size: int = 1, dwdp_size: int = 0, config: DecoderRunnerConfig | None = None
) -> DecoderWarmup:
    agreement = _agreement(world_size=world_size, dwdp_size=dwdp_size)
    engine = decoder_warmup(
        config or decoder_config(), agreement=agreement, mapping=agreement.mapping
    )
    engine._reset_moe_alltoall_state = mock.Mock()
    return engine


@contextlib.contextmanager
def _released_batch(batch: object) -> Iterator[object]:
    yield batch


@contextlib.contextmanager
def _no_cuda_side_effects() -> Iterator[tuple[mock.Mock, mock.Mock]]:
    with (
        mock.patch.object(torch.cuda, "empty_cache") as empty_cache,
        mock.patch.object(torch.cuda, "synchronize") as synchronize,
    ):
        yield empty_cache, synchronize


def _general_warmup_engine(*, world_size: int, dwdp_size: int) -> DecoderWarmup:
    engine = _engine(world_size=world_size, dwdp_size=dwdp_size)
    engine._warmup_timer = _WarmupTimer(rank=engine.dist.rank)
    batch = object()
    engine._dummy_requests = SimpleNamespace(
        create_warmup_request=mock.Mock(return_value=batch),
        release_batch_context=lambda *_a, **_kw: _released_batch(batch),
    )
    return engine


_KV_ALLOC_ERROR = "Can't allocate new blocks for window size 8"


def _mamba_engine(
    *, world_size: int = 1, dwdp_size: int = 0, budget: int = 8, draft_len: int = 0
) -> tuple[DecoderWarmup, object]:
    engine = _engine(
        world_size=world_size,
        dwdp_size=dwdp_size,
        config=decoder_config(
            max_num_tokens=8192,
            max_batch_size=32,
            max_seq_len=512,
            max_total_draft_tokens=draft_len,
            enable_autotuner=False,
        ),
    )
    engine._graphs = SimpleNamespace(no_cuda_graph=contextlib.nullcontext)
    # The warmup resolves its chunk-alignment variant off the model's Mamba
    # metadata class; a model declaring none takes the ``Mamba2Metadata``
    # default, i.e. no alignment rewrite.
    engine.model = SimpleNamespace()
    batch = object()
    engine._dummy_requests = SimpleNamespace(
        release_batch_context=lambda *_a, **_kw: _released_batch(batch)
    )

    cache_manager = _StandInMambaCacheManager(available_tokens=budget)
    resource_manager = SimpleNamespace(
        get_resource_manager=lambda key: (
            cache_manager if key == ResourceManagerType.KV_CACHE_MANAGER else None
        )
    )
    return engine, resource_manager


def _run_mamba_warmup(engine: DecoderWarmup, resource_manager: object) -> None:
    with mock.patch.object(warmup_module, "clear_memory_buffers"):
        engine._run_mamba_hybrid_warmup(resource_manager)


class DecoderDsaWarmupTestCase(unittest.TestCase):
    def test_warmup_builds_dsa_attn_metadata_when_no_forward_ran(self) -> None:
        """The DSA top-K pre-compile hooks read attn_metadata; when every
        warmup forward was skipped it is built on demand so the engines still
        compile before serving."""
        from tensorrt_llm._torch.attention.backends.sparse.dsa import (
            DSATrtllmAttention,
            DSAtrtllmAttentionMetadata,
        )

        engine = decoder_warmup(
            decoder_config(
                attention_backend=DSATrtllmAttention,
                original_max_draft_len=2,
                cuda_graph_batch_sizes=[8],
            )
        )
        engine._metadata = DecoderMetadata(
            config=engine._config,
            mapping=None,
            model=None,
            buffers=None,
            attention_runtime_features=None,
        )
        metadata = Mock(spec=DSAtrtllmAttentionMetadata)

        def build(
            kv_cache_manager: KVCacheManagerV2, draft_kv_cache_manager: KVCacheManagerV2 | None
        ) -> Mock:
            engine._metadata.attn_metadata = metadata
            return metadata

        engine._metadata.setup_attention = Mock(side_effect=build)
        kv_cache_manager = Mock()
        resource_manager = Mock()
        resource_manager.get_resource_manager.return_value = kv_cache_manager

        engine._ensure_dsa_attn_metadata_for_warmup((resource_manager))
        engine._warmup_cute_dsl_radix_topk()

        engine._metadata.setup_attention.assert_called_once_with(kv_cache_manager, None)
        metadata.warmup_cute_dsl_radix_topk.assert_called_once_with(3)
        metadata.warmup_selfsampling_topk.assert_called_once_with(3, batch_sizes=[8])

    def test_warmup_does_not_build_metadata_for_non_dsa_backend(self) -> None:
        engine = decoder_warmup(decoder_config())
        engine._metadata = DecoderMetadata(
            config=engine._config,
            mapping=None,
            model=None,
            buffers=None,
            attention_runtime_features=None,
        )
        engine._metadata.setup_attention = Mock()
        with patch.object(engine._config.attention_backend, "Metadata", TrtllmAttentionMetadata):
            engine._ensure_dsa_attn_metadata_for_warmup(Mock())
            engine._warmup_cute_dsl_radix_topk()

        engine._metadata.setup_attention.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("compile_mode", ["eager", "all_batches", "prefill_only"])
@pytest.mark.parametrize("backend", [None, "auto", "flashinfer", "trtllm"])
def test_compiled_mxfp8_warmup_backend_selection(
    monkeypatch: pytest.MonkeyPatch,
    compile_mode: str,
    backend: str | None,
) -> None:
    """Tune only backends reached by real dispatch, preserving explicit choices."""
    import tensorrt_llm._torch.modules.linear as linear_module

    compile_enabled = compile_mode != "eager"
    prefill_only = compile_mode == "prefill_only"
    inputs = torch.zeros(2, 4)
    output = torch.zeros(2, 3)
    layer = SimpleNamespace(
        weight=torch.zeros(3, 4),
        weight_scale=torch.ones(4),
        _mxfp8_alpha=torch.ones(1, dtype=torch.float32),
        dtype=torch.float32,
    )
    native_gemm = Mock(return_value=output)
    flashinfer_gemm = Mock(return_value=output)
    monkeypatch.delenv("TRTLLM_MXFP8_GEMM_BACKEND", raising=False)
    monkeypatch.delenv("TLLM_AUTOTUNER_CACHE_PATH", raising=False)
    if backend is not None:
        monkeypatch.setenv("TRTLLM_MXFP8_GEMM_BACKEND", backend)

    def _mock_cutlass_available() -> bool:
        return True

    monkeypatch.setattr(linear_module, "_mxfp8_cutlass_op_available", _mock_cutlass_available)
    # Without CuTeDSL MXFP8 the warmup keeps the FlashInfer path these call counts expect.
    monkeypatch.setattr(
        "tensorrt_llm._torch.custom_ops.torch_custom_ops.IS_FLASHINFER_MXFP8_CUTE_DSL_AVAILABLE",
        False,
    )
    monkeypatch.setattr(torch.ops.trtllm, "flashinfer_mm_mxfp8", flashinfer_gemm, raising=False)
    monkeypatch.setattr(
        torch.ops.trtllm, "mxfp8_quantize", Mock(return_value=(inputs, inputs)), raising=False
    )
    for name in ("mxfp8_mxfp8_gemm", "mxfp8_mxfp8_gemm_autotuned"):
        monkeypatch.setattr(torch.ops.trtllm, name, native_gemm, raising=False)
    flashinfer_tune = Mock(return_value=contextlib.nullcontext())
    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(autotune=flashinfer_tune))
    method = MXFP8LinearMethod()
    forward_warmup = Mock()
    engine = decoder_warmup(
        decoder_config(
            torch_compile_enabled=compile_enabled,
            torch_compile_prefill_only=prefill_only,
            max_num_tokens=16,
            max_batch_size=16,
            max_seq_len=2,
        ),
        forward_warmup=forward_warmup,
        model=SimpleNamespace(
            modules=lambda: [
                SimpleNamespace(_use_flashinfer_mxfp8_decode_graph_default=True),
                SimpleNamespace(quant_method=method),
            ],
            model_config=SimpleNamespace(extra_attrs={}),
            forward=lambda **kwargs: method.apply(layer, inputs, None),
        ),
        agreement=SimpleNamespace(
            dist=object(),
            agree_flag=lambda flag: flag,
            should_run_warmup_batch=Mock(return_value=True),
        ),
        dummy_requests=SimpleNamespace(
            create_warmup_request=lambda resources, num_tokens, num_gen_requests: Mock(
                num_gen_requests=num_gen_requests
            ),
            release_batch_context=lambda batch, resources: contextlib.nullcontext(batch),
        ),
        graphs=SimpleNamespace(no_cuda_graph=lambda: contextlib.nullcontext(), enabled=True),
    )
    engine._release_megamoe_profiling_scratch = Mock()
    model_caller = ModelCaller(engine.model, prefill_compile_only=prefill_only)
    cache = SimpleNamespace(
        is_context_only_cache=False, get_num_available_tokens=lambda **kwargs: 16
    )
    resources = SimpleNamespace(
        get_resource_manager=lambda key: (
            cache if key == ResourceManagerType.KV_CACHE_MANAGER else None
        )
    )
    tuner = Mock(profiling_cache={})
    monkeypatch.setattr(decoder_warmup_module.AutoTuner, "get", lambda: tuner)
    monkeypatch.setattr(
        decoder_warmup_module, "autotune", lambda **kwargs: contextlib.nullcontext()
    )
    monkeypatch.setattr(MXFP8GemmRunner, "sync_all_tactic_caches", Mock())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(decoder_warmup_module, "clear_memory_buffers", lambda: None)
    monkeypatch.setattr(model_call_module, "get_model_extra_attrs", lambda: {})
    monkeypatch.setattr(model_call_module, "is_trace_enabled", lambda name: False)

    def forward(batch: Mock, *args: object, **kwargs: object) -> torch.Tensor:
        # Stand in for input preparation, but use the real model-call compile scope
        # and linear dispatch for each prefill/generation warmup batch.
        monkeypatch.setattr(
            model_call_module,
            "get_per_request_prefill_cuda_graph_flag",
            lambda: batch.num_gen_requests == 0,
        )
        return model_caller(attn_metadata=batch)

    forward_warmup.side_effect = forward
    with torch_compiling(compile_enabled):
        engine._run_autotuner_warmup(resources)
        assert is_torch_compiling() is compile_enabled

    expected_backend = backend or ("trtllm" if compile_mode == "all_batches" else "auto")
    flashinfer_expected = expected_backend == "flashinfer" or (
        expected_backend == "auto" and compile_mode != "all_batches"
    )
    assert method.backend == expected_backend
    assert method._native_autotuned
    assert method._flashinfer_autotuned == flashinfer_expected
    assert flashinfer_tune.call_count == int(flashinfer_expected)
    assert forward_warmup.call_count == (4 if flashinfer_expected else 2)
    assert forward_warmup.call_args.kwargs == {
        "enable_spec_decode": False,
        "runtime_draft_len": 0,
    }
    expected_flashinfer_calls = (
        (4 if expected_backend == "flashinfer" else (1 if prefill_only else 2))
        if flashinfer_expected
        else 0
    )
    assert flashinfer_gemm.call_count == expected_flashinfer_calls
    assert native_gemm.call_count == (forward_warmup.call_count - expected_flashinfer_calls)
    assert os.environ.get("TRTLLM_MXFP8_GEMM_BACKEND") == backend


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("completed_num_tokens", "peers_skip", "expect_skip"),
    [
        (16, True, True),
        # A peer whose free KV capacity gives another token shape still runs
        # the warmup, so this rank must run it too.
        (16, False, False),
        (8, True, False),
        (None, True, False),
    ],
)
def test_autotuner_warmup_skips_only_completed_token_shape(
    monkeypatch: pytest.MonkeyPatch,
    completed_num_tokens: int | None,
    peers_skip: bool,
    expect_skip: bool,
) -> None:
    """A repeated warmup with an already tuned token shape must not re-run tuning."""
    forward_warmup = Mock()
    engine = decoder_warmup(
        decoder_config(max_num_tokens=16, max_batch_size=16, max_seq_len=2),
        forward_warmup=forward_warmup,
        model=SimpleNamespace(modules=lambda: []),
        agreement=SimpleNamespace(
            dist=object(),
            agree_flag=Mock(side_effect=lambda flag: flag and peers_skip),
            should_run_warmup_batch=Mock(return_value=True),
        ),
        dummy_requests=SimpleNamespace(
            create_warmup_request=Mock(return_value=object()),
            release_batch_context=lambda batch, resources: contextlib.nullcontext(batch),
        ),
        graphs=SimpleNamespace(no_cuda_graph=lambda: contextlib.nullcontext(), enabled=False),
    )
    engine._release_megamoe_profiling_scratch = Mock()
    engine._completed_autotuner_warmup_num_tokens = completed_num_tokens
    cache = SimpleNamespace(
        is_context_only_cache=False, get_num_available_tokens=lambda **kwargs: 16
    )
    resources = SimpleNamespace(
        get_resource_manager=lambda key: (
            cache if key == ResourceManagerType.KV_CACHE_MANAGER else None
        )
    )
    tuner = Mock(profiling_cache={})
    get_tuner = Mock(return_value=tuner)
    monkeypatch.delenv("TLLM_AUTOTUNER_CACHE_PATH", raising=False)
    monkeypatch.setattr(
        decoder_warmup_module.AutoTuner,
        "get",
        (get_tuner),
    )
    monkeypatch.setattr(
        decoder_warmup_module, "autotune", lambda **kwargs: contextlib.nullcontext()
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    clear_buffers = Mock()
    monkeypatch.setattr(
        decoder_warmup_module,
        "clear_memory_buffers",
        (clear_buffers),
    )

    engine._run_autotuner_warmup(resources)

    # Every rank votes with its local decision, skip or not.
    engine._agreement.agree_flag.assert_called_once_with(completed_num_tokens == 16)
    if expect_skip:
        get_tuner.assert_not_called()
        engine._dummy_requests.create_warmup_request.assert_not_called()
        forward_warmup.assert_not_called()
    else:
        assert forward_warmup.call_count == 2
    # Buffers cached by earlier warmup phases are released on both paths.
    clear_buffers.assert_called_once_with()
    assert engine._completed_autotuner_warmup_num_tokens == 16


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "spec_config,guided,total_draft_tokens,runtime_draft_len",
    [
        (None, False, 0, 0),
        (DraftTargetDecodingConfig(max_draft_len=3, speculative_model="dummy"), False, 3, 3),
        (DraftTargetDecodingConfig(max_draft_len=3, speculative_model="dummy"), True, 3, 3),
        (PARDDecodingConfig(max_draft_len=3, speculative_model="dummy"), False, 5, 3),
    ],
    ids=["decode", "draft-target", "guided-draft-target", "pard"],
)
@pytest.mark.parametrize("general_warmup", [False, True])
@pytest.mark.parametrize("trtllm_backend", [False, True], ids=["vanilla", "trtllm"])
@pytest.mark.parametrize("cache_flag", [None, "kda_context_only", "fp4_mla_context_only_cache"])
def test_attention_warmup_covers_enabled_request_phases(
    monkeypatch: pytest.MonkeyPatch,
    spec_config: DecodingBaseConfig | None,
    guided: bool,
    total_draft_tokens: int,
    runtime_draft_len: int,
    general_warmup: bool,
    trtllm_backend: bool,
    cache_flag: str | None,
) -> None:
    """Each enabled phase forwards without CUDA graphs, sets the JIT flag and releases its batch."""
    resources = (
        _context_only_cache_resources(cache_flag, True)
        if cache_flag is not None
        else ResourceManager({})
    )
    config = decoder_config(spec_config=spec_config)
    if not trtllm_backend:
        config = replace(config, attention_backend=VanillaAttention)
    assert config.max_total_draft_tokens == total_draft_tokens
    agreement = _agreement(world_size=4, dwdp_size=4)
    requested: list[tuple[int, int]] = []
    forwarded: list[tuple[int, int]] = []
    released: list[tuple[int, int]] = []
    batch_shapes: dict[int, tuple[int, int]] = {}

    def create_request(
        resource_manager: ResourceManager,
        *,
        num_tokens: int,
        num_gen_requests: int,
        draft_len: int | None = None,
    ) -> ScheduledRequests | None:
        assert resource_manager is resources
        assert draft_len == runtime_draft_len
        shape = (num_tokens, num_gen_requests)
        requested.append(shape)
        if cache_flag is not None and num_gen_requests:
            return None
        batch = ScheduledRequests()
        batch_shapes[id(batch)] = shape
        return batch

    @contextlib.contextmanager
    def release_batch(
        batch: ScheduledRequests | None, resource_manager: ResourceManager
    ) -> Iterator[ScheduledRequests | None]:
        assert resource_manager is resources
        try:
            yield batch
        finally:
            if batch is not None:
                released.append(batch_shapes[id(batch)])

    # Keep the production graph and JIT-flag scopes; only allocation and the
    # model forward are external boundaries of this host orchestration test.
    graphs = decoder_graphs(config, cuda_graph_runner=Mock(enabled=True, is_warmup_only=False))
    runner, _ = cpu_decoder_runner(decoder_config())

    @mock_target(
        "tensorrt_llm._torch.pyexecutor.engine.runners.decoder:DecoderRunner.forward", bound=True
    )
    def forward(
        inputs: ScheduledInputs, *, resource_manager: ResourceManager, is_dummy: bool = False
    ) -> None:
        assert resource_manager is resources
        assert is_dummy
        assert not graphs.cuda_graph_runner.enabled, "JIT warmup must run outside graph capture"
        assert runner._trtllm_gen_jit_warmup, "Every attention warmup phase must request JIT"
        assert inputs.enable_spec_decode is (spec_config is not None)
        assert inputs.runtime_draft_len == runtime_draft_len
        forwarded.append(batch_shapes[id(inputs.batch)])

    monkeypatch.setattr(runner, "forward", forward)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    warmup = decoder_warmup(
        config,
        agreement=agreement,
        dummy_requests=SimpleNamespace(
            create_warmup_request=create_request, release_batch_context=release_batch
        ),
        graphs=graphs,
        guided_decoder=Mock() if guided else None,
        forward_warmup=runner._forward_warmup,
    )

    # As the warmup decides: a capturable guided decoder rules out the general warmup, and with
    # it the mixed shape, while the generation-only and context shapes still compile.
    can_run_general_warmup = general_warmup and not guided
    can_run_context_warmup = general_warmup
    warmup._run_attention_warmup(
        resources,
        can_run_general_warmup=can_run_general_warmup,
        can_run_context_warmup=can_run_context_warmup,
    )

    expected_shapes = []
    if trtllm_backend:
        if cache_flag is None:
            expected_shapes.append((total_draft_tokens + 1, 1))
        if can_run_context_warmup:
            expected_shapes.append((1, 0))
        if can_run_general_warmup and cache_flag is None:
            expected_shapes.append((total_draft_tokens + 2, 1))
    expected_shapes.sort()
    assert sorted(requested) == expected_shapes, "Warmup must cover every enabled request phase"
    assert sorted(forwarded) == expected_shapes, "Every warmup shape must reach execution"
    assert sorted(released) == expected_shapes
    assert graphs.cuda_graph_runner.enabled
    assert not runner._trtllm_gen_jit_warmup


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "spec_config,expected",
    [
        # Static draft length: one generation shape, as before.
        (DraftTargetDecodingConfig(max_draft_len=3, speculative_model="dummy"), [(3, True)]),
        # One-engine draft-target runs a schedule's draft lengths, and zero past its largest batch
        # size (13 > 4), with speculation still on.
        (
            DraftTargetDecodingConfig(
                max_draft_len=3, speculative_model="dummy", draft_len_schedule={2: 3, 4: 1}
            ),
            [(3, True), (1, True), (0, True)],
        ),
        # A schedule that covers max_batch_size (13) reaches neither zero nor the draft lengths of
        # larger batch sizes.
        (
            DraftTargetDecodingConfig(
                max_draft_len=3,
                speculative_model="dummy",
                draft_len_schedule={4: 3, 13: 2, 32: 1},
            ),
            [(3, True), (2, True)],
        ),
        # One-engine MTP translates max_concurrency to a schedule.
        (MTPDecodingConfig(max_draft_len=3, max_concurrency=2), [(3, True), (0, True)]),
        # The acceptance-rate gate drops the draft length to zero for good.
        (
            DraftTargetDecodingConfig(
                max_draft_len=3,
                speculative_model="dummy",
                acceptance_rate_window_size=8,
                acceptance_rate_threshold=0.5,
            ),
            [(3, True), (0, True)],
        ),
        # A drafter pads its drafts back to the static length...
        (NGramDecodingConfig(max_draft_len=3, draft_len_schedule={1: 3, 4: 1}), [(3, True)]),
        # ...and runs without speculation where its schedule gives zero,
        (
            NGramDecodingConfig(max_draft_len=3, draft_len_schedule={1: 3, 4: 0}),
            [(3, True), (0, False)],
        ),
        # below its smallest batch size,
        (
            NGramDecodingConfig(max_draft_len=3, draft_len_schedule={2: 3, 4: 1}),
            [(3, True), (0, False)],
        ),
        # above its max_concurrency,
        (NGramDecodingConfig(max_draft_len=3, max_concurrency=2), [(3, True), (0, False)]),
        # or once the acceptance-rate gate closes.
        (
            NGramDecodingConfig(
                max_draft_len=3, acceptance_rate_window_size=8, acceptance_rate_threshold=0.5
            ),
            [(3, True), (0, False)],
        ),
    ],
    ids=[
        "static",
        "schedule",
        "schedule-covers-batch",
        "mtp-max-concurrency",
        "acceptance",
        "drafter-schedule",
        "drafter-schedule-zero",
        "drafter-schedule-below-smallest",
        "drafter-max-concurrency",
        "drafter-acceptance",
    ],
)
def test_attention_warmup_runs_each_generation_draft_len(
    spec_config: DecodingBaseConfig, expected: list[tuple[int, bool]]
) -> None:
    """The generation kernels a JIT warmup forward compiles follow its query width, so a
    generation request runs at every draft length a step can take."""
    config = decoder_config(spec_config=spec_config)
    batch = ScheduledRequests()
    forward_warmup = Mock()
    requests = Mock()
    requests.create_warmup_request.return_value = batch
    requests.release_batch_context.side_effect = lambda request, resources: contextlib.nullcontext(
        request
    )
    warmup = decoder_warmup(config, dummy_requests=requests, forward_warmup=forward_warmup)
    kv_cache_manager = Mock(is_context_only_cache=False)
    kv_cache_manager.get_num_available_tokens.return_value = 8
    resource_manager = Mock()
    resource_manager.get_resource_manager.return_value = kv_cache_manager

    with patch.object(torch.cuda, "synchronize"):
        warmup._run_attention_warmup(resource_manager, can_run_general_warmup=False)

    num_tokens = 1 + config.max_total_draft_tokens
    assert requests.create_warmup_request.call_args_list == [
        call(resource_manager, num_tokens=num_tokens, num_gen_requests=1, draft_len=draft_len)
        for draft_len, _ in expected
    ]
    assert forward_warmup.call_args_list == [
        call(
            batch,
            resource_manager,
            enable_spec_decode=enable_spec_decode,
            runtime_draft_len=draft_len,
            trtllm_gen_jit_warmup=True,
        )
        for draft_len, enable_spec_decode in expected
    ]


def _context_only_warmup_requests(context_only: bool) -> Mock:
    """Dummy requests that, like the real factory, build no generation rows on a context-only cache."""
    requests = Mock()

    def create_warmup_request(_resources, num_tokens, num_gen_requests):
        return None if context_only and num_gen_requests else ScheduledRequests()

    requests.create_warmup_request.side_effect = create_warmup_request
    requests.release_batch_context.side_effect = lambda request, _resources: (
        contextlib.nullcontext(request)
    )
    return requests


def _context_only_cache_resources(cache_flag: str, context_only: bool) -> SimpleNamespace:
    from tensorrt_llm._torch.attention.backends.fp4_mla.cache_layout import Fp4MlaCacheLayout
    from tensorrt_llm._torch.attention.backends.fp4_mla.cache_manager import Fp4MlaKVCacheManagerV2
    from tensorrt_llm._torch.modules.kimi_kda.cache_manager import KimiK3HybridCacheManager

    if cache_flag == "kda_context_only":
        cache = object.__new__(KimiK3HybridCacheManager)
        cache.kda_context_only = context_only
    else:
        # The FP4 MLA flag belongs to the layout the manager holds.
        cache = object.__new__(Fp4MlaKVCacheManagerV2)
        cache.fp4_mla_layout = Fp4MlaCacheLayout(cache)
        cache.fp4_mla_layout.fp4_mla_context_only_cache = context_only
    cache.get_num_available_tokens = lambda **_: 16
    return SimpleNamespace(
        get_resource_manager=lambda key: (
            cache if key == ResourceManagerType.KV_CACHE_MANAGER else None
        )
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("cache_flag", ["kda_context_only", "fp4_mla_context_only_cache"])
@pytest.mark.parametrize("context_only", [False, True])
def test_autotuner_warmup_leaves_out_generation_shape_on_context_only_cache(
    monkeypatch: pytest.MonkeyPatch, cache_flag: str, context_only: bool
) -> None:
    """The autotuner tunes only the context batch on a context-only cache, also under DWDP."""
    requests = _context_only_warmup_requests(context_only)
    forward_warmup = Mock()
    engine = decoder_warmup(
        decoder_config(max_num_tokens=16, max_batch_size=16, max_seq_len=2),
        forward_warmup=forward_warmup,
        model=SimpleNamespace(modules=lambda: []),
        agreement=_agreement(world_size=4, dwdp_size=4),
        dummy_requests=requests,
        graphs=SimpleNamespace(no_cuda_graph=lambda: contextlib.nullcontext(), enabled=False),
    )
    engine._release_megamoe_profiling_scratch = Mock()
    resources = _context_only_cache_resources(cache_flag, context_only)
    monkeypatch.delenv("TLLM_AUTOTUNER_CACHE_PATH", raising=False)
    monkeypatch.setattr(
        decoder_warmup_module.AutoTuner, "get", Mock(return_value=Mock(profiling_cache={}))
    )
    monkeypatch.setattr(
        decoder_warmup_module, "autotune", lambda **kwargs: contextlib.nullcontext()
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(decoder_warmup_module, "clear_memory_buffers", Mock())

    engine._run_autotuner_warmup(resources)

    shapes = [args[1:] for args, _ in requests.create_warmup_request.call_args_list]
    assert shapes == ([(16, 0)] if context_only else [(16, 0), (1, 1)])
    assert forward_warmup.call_count == len(shapes)


def _dynamic_eplb_moe_block() -> torch.nn.Module:
    """Stand in for a DeepSeek-V4 MoE block, which runs its shared expert until that is fused."""
    block = torch.nn.Module()
    block._per_layer_dynamic_eplb_enabled = True
    block.shared_experts = torch.nn.Identity()
    return block


def _dynamic_eplb_breakable_runner(
    monkeypatch: pytest.MonkeyPatch,
    moe_block: torch.nn.Module,
    *,
    prefill_cuda_graph_num_tokens: list[int],
    moe_max_num_tokens: int,
) -> DecoderRunner:
    """A decoder runner on SM100 whose decoder has one per-layer dynamic EPLB MoE block."""
    model = object.__new__(DecoderModelForCausalLM)
    torch.nn.Module.__init__(model)
    model.model = torch.nn.Sequential(moe_block)
    model.model_config = SimpleNamespace(moe_max_num_tokens=moe_max_num_tokens)
    runner, _ = cpu_decoder_runner(decoder_config())
    runner._model = model
    balancer = Mock(spec=PerLayerDynamicMoeLoadBalancer)
    balancer.validate_breakable_prefill_graph = partial(
        PerLayerDynamicMoeLoadBalancer.validate_breakable_prefill_graph, balancer
    )
    runner._moe_load_balancer = balancer
    runner._config = decoder_config(
        prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE,
        prefill_cuda_graph_num_tokens=prefill_cuda_graph_num_tokens,
    )
    monkeypatch.setattr(eplb_manager_module, "get_sm_version", lambda: 100)
    return runner


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("max_num_tokens", "max_batch_size", "moe_max_num_tokens", "error"),
    [
        (8192, 16, 8192, None),
        # The engine drops a bucket above max_num_tokens ...
        (4096, 16, 8192, r"engine captures num_tokens=\[\]"),
        # ... and clamps one above max_batch_size * (max_seq_len - 1).
        (8192, 1, 8192, r"engine captures num_tokens=\[8191\]"),
        # MoE chunking would route the bucket as two 4096-row chunks.
        (8192, 16, 4096, "splits it at 4096 tokens"),
    ],
)
def test_dynamic_eplb_breakable_runner_requires_the_whole_capture_bucket(
    monkeypatch: pytest.MonkeyPatch,
    max_num_tokens: int,
    max_batch_size: int,
    moe_max_num_tokens: int,
    error: str | None,
) -> None:
    """A bucket that the engine or the MoE cannot run whole is rejected before warmup."""
    captured, _ = filter_prefill_capture_num_tokens(
        [8192], max_num_tokens=max_num_tokens, max_batch_size=max_batch_size, max_seq_len=8192
    )
    runner = _dynamic_eplb_breakable_runner(
        monkeypatch,
        _dynamic_eplb_moe_block(),
        prefill_cuda_graph_num_tokens=captured,
        moe_max_num_tokens=moe_max_num_tokens,
    )

    if error is None:
        assert runner._initialize_breakable_cuda_graph_runner().uses_parent_moe_graph
    else:
        with pytest.raises(ValueError, match=error):
            runner._initialize_breakable_cuda_graph_runner()


@pytest.mark.cpu_only
@pytest.mark.parametrize("fuses_shared_expert", [False, True])
def test_dynamic_eplb_breakable_runner_rejects_a_fused_shared_expert(
    monkeypatch: pytest.MonkeyPatch, fuses_shared_expert: bool
) -> None:
    """A block whose shared expert was fused routes outside its ``load_balancer_overlap`` scope."""
    from tensorrt_llm._torch.models.modeling_deepseekv4 import fuse_megamoe_shared_experts
    from tensorrt_llm._torch.moe.fused_moe.mega_moe import MegaMoECuteDsl

    block = _dynamic_eplb_moe_block()
    backend = Mock(spec=MegaMoECuteDsl)
    backend.can_fuse_shared_expert.return_value = True
    block.experts = SimpleNamespace(
        backend=backend,
        num_fused_shared_expert=int(fuses_shared_expert),
        layer_idx=0,
        fuse_shared_expert=Mock(),
    )
    fuse_megamoe_shared_experts([SimpleNamespace(mlp=block)])
    assert (block.shared_experts is None) == fuses_shared_expert
    runner = _dynamic_eplb_breakable_runner(
        monkeypatch, block, prefill_cuda_graph_num_tokens=[8192], moe_max_num_tokens=8192
    )

    if fuses_shared_expert:
        with pytest.raises(ValueError, match="megamoe_fuse_shared_expert"):
            runner._initialize_breakable_cuda_graph_runner()
    else:
        assert runner._initialize_breakable_cuda_graph_runner().uses_parent_moe_graph


@pytest.mark.cpu_only
def test_autotuner_warmup_hands_pp_cache_off_before_waiting_on_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A PP rank exchanges its tuning cache before it waits for the forward's GPU work.

    That work ends with the activation send to the next PP rank, which may wait
    for this rank's cache in a tuning op before it posts the receive.
    """
    from tensorrt_llm._torch.moe.custom_ops.cute_dsl_megamoe_custom_op import (
        MEGAMOE_TUNING_OP_PREFIX,
    )
    from tensorrt_llm._torch.moe.fused_moe.mega_moe import mega_moe_cute_dsl as mm

    monkeypatch.setattr(mm, "tune_megamoe_adaptive_buckets", Mock(side_effect=AssertionError))
    events: list[str] = []
    monkeypatch.delenv("MEGAMOE_TACTIC_AUTOTUNE", raising=False)
    tuner = SimpleNamespace(
        post_tune_merge_tactics=lambda *, custom_op_prefix: events.append(custom_op_prefix),
        profiling_cache={},
        setup_distributed_state=lambda mapping, dist: None,
        print_profiling_cache=lambda: None,
        cache_pp_recv=lambda: events.append("cache_pp_recv"),
        cache_pp_send=lambda: events.append("cache_pp_send"),
        clean_pp_flag=lambda: events.append("clean_pp_flag"),
    )
    requests = Mock()
    requests.create_warmup_request.return_value = ScheduledRequests()
    requests.release_batch_context.side_effect = lambda request, _resources: (
        contextlib.nullcontext(request)
    )
    # The first rank of a two-stage pipeline; the other rank agrees with every
    # warmup decision this rank reports.
    mapping = Mapping(world_size=2, rank=0, pp_size=2)
    peer_dist = SimpleNamespace(
        world_size=2,
        rank=0,
        allgather=lambda value: [value, value],
        pp_allgather=lambda value: [value, value],
    )
    warmup = decoder_warmup(
        decoder_config(),
        mapping=mapping,
        agreement=decoder_warmup_module.WarmupAgreement(peer_dist, mapping),
        dummy_requests=requests,
        forward_warmup=Mock(side_effect=lambda *args, **kwargs: events.append("forward")),
    )
    cache = SimpleNamespace(get_num_available_tokens=lambda **_: 16)
    resources = SimpleNamespace(
        get_resource_manager=lambda key: (
            cache if key == ResourceManagerType.KV_CACHE_MANAGER else None
        )
    )
    monkeypatch.delenv("TLLM_AUTOTUNER_CACHE_PATH", raising=False)
    monkeypatch.setattr(decoder_warmup_module.AutoTuner, "get", Mock(return_value=tuner))
    monkeypatch.setattr(
        decoder_warmup_module, "autotune", lambda **kwargs: contextlib.nullcontext()
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append("synchronize"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(decoder_warmup_module, "clear_memory_buffers", Mock())

    warmup._run_autotuner_warmup(resources)

    assert events == [
        MEGAMOE_TUNING_OP_PREFIX,
        "forward",
        "cache_pp_recv",
        "cache_pp_send",
        "clean_pp_flag",
        "synchronize",
    ]


@pytest.mark.parametrize("phase", ["general", "attention", "mamba", "prefill"])
def test_warmup_phases_pass_configured_speculation_state(phase: str) -> None:
    spec = DraftTargetDecodingConfig(max_draft_len=3, speculative_model="dummy")
    config = decoder_config(
        spec_config=spec,
        enable_autotuner=phase != "mamba",
        prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE
        if phase == "prefill"
        else PrefillCudaGraphBackend.DISABLED,
        prefill_cuda_graph_num_tokens=[4] if phase == "prefill" else [],
    )
    batch = ScheduledRequests()
    forward_warmup = Mock()
    requests = Mock()
    requests.create_warmup_request.return_value = batch
    requests.release_batch_context.side_effect = lambda request, resources: contextlib.nullcontext(
        request
    )
    warmup = decoder_warmup(config, dummy_requests=requests, forward_warmup=forward_warmup)
    kv_cache_manager = Mock()
    kv_cache_manager.get_num_available_tokens.return_value = 8
    kv_cache_manager.keeps_recurrent_state = phase == "mamba"
    resource_manager = Mock()
    resource_manager.get_resource_manager.return_value = kv_cache_manager
    if phase == "general":
        warmup._general_warmup_impl(resource_manager, [(4, 0)])
    elif phase == "attention":
        warmup._run_attention_warmup(resource_manager)
    elif phase == "mamba":
        warmup._run_mamba_hybrid_warmup(resource_manager)
    else:
        warmup._graphs._capture_prefill_cuda_graphs(resource_manager)
    jit_warmup = {"trtllm_gen_jit_warmup": True} if phase == "attention" else {}
    assert forward_warmup.call_count > 0
    assert (
        forward_warmup.call_args_list
        == [
            call(
                batch, resource_manager, enable_spec_decode=True, runtime_draft_len=3, **jit_warmup
            )
        ]
        * forward_warmup.call_count
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("draft_len", "budget", "mixed", "extra", "budget_votes", "peer_votes"),
    [
        (
            0,
            32,
            [(32, 16)],
            [(17, 1), (28, 1), (18, 2), (27, 16), (2, 1), (3, 2), (17, 16)],
            [1] * 8,
            [],
        ),
        # The peer's 32 tokens rule out the 16-request batches that fit locally.
        (
            3,
            96,
            [],
            [(84, 1), (95, 1), (88, 2), (5, 1), (9, 2)],
            [1, 1, 1, 1, 0, 1, 1, 1],
            [0, 1, 1, 1, 0, 1, 1, 0],
        ),
        (7, 32, [], [(24, 1), (9, 1), (25, 3)], [0, 1, 0, 0, 0, 1, 1, 0], []),
        # Both sides of a 144/128 split must agree on the same passes.
        (
            7,
            144,
            [],
            [(136, 1), (9, 1), (25, 3)],
            [1, 1, 0, 0, 0, 1, 1, 1],
            [0, 1, 0, 0, 0, 1, 1, 0],
        ),
        (
            7,
            128,
            [],
            [(120, 1), (9, 1), (25, 3)],
            [0, 1, 0, 0, 0, 1, 1, 0],
            [1, 1, 0, 0, 0, 1, 1, 1],
        ),
    ],
)
def test_gdn_warmup_proposes_shapes_in_order_across_ranks(
    draft_len: int,
    budget: int,
    mixed: list[tuple[int, int]],
    extra: list[tuple[int, int]],
    budget_votes: list[int],
    peer_votes: list[int],
) -> None:
    """A pipeline stage with no local state still participates in the model's warmup."""
    engine, resources = _mamba_engine(world_size=2, budget=budget, draft_len=draft_len)
    engine.model = SimpleNamespace(mamba_metadata_cls=GDNMambaMetadata)
    cache = resources.get_resource_manager(ResourceManagerType.KV_CACHE_MANAGER)
    cache.local_num_mamba_layers = 0
    create = engine._dummy_requests.create_warmup_request = Mock()
    initial_states = []
    engine._forward_warmup = lambda *a, **kw: initial_states.append(
        GDNMambaMetadata._warmup_force_initial_states
    )
    peer = iter([1, 1, *peer_votes])
    gather = engine.dist.allgather = Mock(side_effect=lambda value: [value, next(peer, value)])
    with _no_cuda_side_effects():
        _run_mamba_warmup(engine, resources)

    shapes = [(budget, 0)] * 2 + [(budget - 4, 0), *mixed, (budget - 4, 2), (1, 0), *extra]
    assert [c.args[1:] for c in create.call_args_list] == shapes
    assert initial_states == [False, True] + [False] * (len(shapes) - 2)
    assert [c.args[0] for c in gather.call_args_list] == [1, 1, *budget_votes] + [1] * len(shapes)


@pytest.mark.cpu_only
@pytest.mark.parametrize(("budget", "prefill_tokens"), [(129, 1), (144, 16)])
def test_gdn_warmup_builds_mixed_batch_with_seven_drafts(budget: int, prefill_tokens: int) -> None:
    engine, resources = _mamba_engine(budget=budget, draft_len=7)
    engine.model = SimpleNamespace(mamba_metadata_cls=GDNMambaMetadata)
    create = engine._dummy_requests.create_warmup_request = Mock()
    engine._forward_warmup = Mock()
    with _no_cuda_side_effects():
        _run_mamba_warmup(engine, resources)
    mixed = [c.args[1] for c in create.call_args_list if c.args[2] == 16]
    # The (1, 16) cross term also fits, even when the two candidates coincide.
    assert mixed == [budget, 129]

    config = decoder_config(
        max_batch_size=32, max_num_tokens=budget, spec_config=MTPDecodingConfig(max_draft_len=7)
    )
    factory = decoder_warmup(config)._dummy_requests
    cache = SimpleNamespace(
        is_context_only_cache=False,
        tokens_per_block=16,
        get_num_available_tokens=lambda **_: config.max_num_tokens,
        get_num_free_blocks=lambda: config.max_batch_size,
        add_dummy_requests=lambda ids, token_nums, **_: [
            _create_request(n, i) for i, n in zip(ids, token_nums, strict=True)
        ],
    )
    resources = ResourceManager({ResourceManagerType.KV_CACHE_MANAGER: cache})
    batch = factory.create_warmup_request(resources, mixed[0], 16, least_requests=False)

    assert batch is not None
    assert len(batch.generation_requests) == 16
    assert all(len(req.py_draft_tokens) == 7 for req in batch.generation_requests)
    assert sum(req.py_prompt_len for req in batch.context_requests) == prefill_tokens


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("metadata_cls", "budget", "alignment"),
    [
        (None, 4097, None),
        (KimiK3MambaMetadata, 32, 16),
        (GDNMambaMetadata, 31, None),
        (GDNMambaMetadata, 4, None),
        (GDNMambaMetadata, 3, None),
    ],
)
def test_mamba_warmup_without_extra_shapes(
    metadata_cls: type | None, budget: int, alignment: int | None
) -> None:
    """Sharing a GDN manager does not opt a target into the GDN mixer's prefill kernels."""
    engine, resources = _mamba_engine(budget=budget)
    engine.model = SimpleNamespace(mamba_metadata_cls=metadata_cls)
    cache = resources.get_resource_manager(ResourceManagerType.KV_CACHE_MANAGER)
    cache.mamba_metadata_cls = GDNMambaMetadata
    create = engine._dummy_requests.create_warmup_request = Mock()
    with _no_cuda_side_effects():
        _run_mamba_warmup(engine, resources)

    if budget == 3:
        create.assert_not_called()
        return
    assert [c.args[1:] for c in create.call_args_list] == [(min(budget, 4096), 0)] * 2
    assert [c.kwargs["chunk_alignment"] for c in create.call_args_list] == [alignment] * 2
    assert [c.kwargs["chunk_aligned"] for c in create.call_args_list] == [False, True]


@pytest.mark.cpu_only
@pytest.mark.parametrize("enabled", [False, True])
def test_gdn_warmup_respects_switch_and_peer_budget(
    monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    monkeypatch.setenv("TLLM_MAMBA_MULTISEQ_WARMUP", "1" if enabled else "0")
    engine, resources = _mamba_engine(world_size=2, budget=4096)
    engine.model = SimpleNamespace(mamba_metadata_cls=GDNMambaMetadata)
    create = engine._dummy_requests.create_warmup_request = Mock()
    # The peer has space for the two base passes only.
    gather = engine.dist.allgather = Mock(side_effect=[[1, 1], [1, 0], [1, 1], [1, 1]])
    with _no_cuda_side_effects():
        _run_mamba_warmup(engine, resources)

    assert gather.call_count == (4 if enabled else 0)
    assert [c.args[1:] for c in create.call_args_list] == ([(4096, 0)] * 2 if enabled else [])


@pytest.mark.cpu_only
def test_mamba_hybrid_warmup_returns_early_without_recurrent_state() -> None:
    """A cache manager that declares no recurrent state exits ``_run_mamba_hybrid_warmup`` early."""
    requests = Mock()
    forward_warmup = Mock()
    warmup = decoder_warmup(
        decoder_config(), dummy_requests=requests, forward_warmup=forward_warmup
    )
    kv_cache_manager = Mock()
    kv_cache_manager.keeps_recurrent_state = False
    resource_manager = Mock()
    resource_manager.get_resource_manager.return_value = kv_cache_manager

    warmup._run_mamba_hybrid_warmup(resource_manager)

    kv_cache_manager.get_num_available_tokens.assert_not_called()
    requests.create_warmup_request.assert_not_called()
    forward_warmup.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("tp_size", [1, 2])
def test_indexer_q_prewarm_runs_every_fallback_tactic(tp_size: int) -> None:
    indexer = _deepseek_v4_indexer(q_lora_rank=256)
    owner = _indexer_q_prewarm_owner([torch.nn.Linear(2, 2), indexer], tp_size)
    events = []
    indexer._project_and_quantize_q.side_effect = lambda *args: events.append("compile")
    owner.dist.tp_allgather.side_effect = lambda *args: events.append("barrier")

    with patch.object(torch.cuda, "synchronize", side_effect=lambda: events.append("synchronize")):
        DecoderWarmup._prewarm_cute_dsl_indexer_q(owner)

    calls = indexer._project_and_quantize_q.call_args_list
    assert [c.args[0].shape for c in calls] == [(4, 256), (8, 256), (16, 256)]
    assert [c.args[1].shape for c in calls] == [(4,), (8,), (16,)]
    # The fused path only accepts bf16 activations.
    assert all(c.args[0].dtype == torch.bfloat16 for c in calls)
    assert all(c.args[1].dtype == torch.int32 for c in calls)
    indexer._is_fused_project_mxfp4_enabled.assert_called_once_with(torch.bfloat16)
    # The barrier is only useful once every compile on this rank has finished.
    expected_barrier = ["barrier"] if tp_size > 1 else []
    assert events == ["compile"] * 3 + ["synchronize"] + expected_barrier
    if tp_size > 1:
        owner.dist.tp_allgather.assert_called_once_with(1)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "case", ["no_indexer", "indexer_without_wq_b", "indexer_of_other_pp_stage"]
)
def test_indexer_q_prewarm_is_noop_without_local_dsv4_indexer(case: str) -> None:
    if case == "indexer_of_other_pp_stage":
        indexer = _other_pp_stage_indexer()
    else:
        indexer = _deepseek_v4_indexer(with_wq_b=False)
    model_modules = [torch.nn.Linear(2, 2)]
    if case != "no_indexer":
        model_modules.append(indexer)
    owner = _indexer_q_prewarm_owner(model_modules, tp_size=2)

    with patch.object(torch.cuda, "synchronize") as synchronize:
        DecoderWarmup._prewarm_cute_dsl_indexer_q(owner)

    indexer._project_and_quantize_q.assert_not_called()
    synchronize.assert_not_called()
    owner.dist.tp_allgather.assert_not_called()


@pytest.mark.cpu_only
def test_indexer_q_prewarm_without_fused_path_compiles_nothing_but_reaches_barrier() -> None:
    """The fused-path check is rank-local, so it must not decide the TP barrier."""
    indexer = _deepseek_v4_indexer(fused_enabled=False)
    owner = _indexer_q_prewarm_owner([indexer], tp_size=2)

    with (
        patch.object(torch.cuda, "synchronize") as synchronize,
        patch.object(decoder_warmup_module.logger, "info") as info,
    ):
        DecoderWarmup._prewarm_cute_dsl_indexer_q(owner)

    indexer._project_and_quantize_q.assert_not_called()
    synchronize.assert_not_called()
    info.assert_not_called()
    owner.dist.tp_allgather.assert_called_once_with(1)


@pytest.mark.cpu_only
def test_indexer_q_prewarm_compiles_first_fused_indexer() -> None:
    unfused_indexer = _deepseek_v4_indexer(fused_enabled=False)
    fused_indexer = _deepseek_v4_indexer()
    later_fused_indexer = _deepseek_v4_indexer()
    owner = _indexer_q_prewarm_owner(
        [unfused_indexer, fused_indexer, later_fused_indexer], tp_size=2
    )

    with patch.object(torch.cuda, "synchronize"):
        DecoderWarmup._prewarm_cute_dsl_indexer_q(owner)

    unfused_indexer._project_and_quantize_q.assert_not_called()
    assert fused_indexer._project_and_quantize_q.call_count == 3
    later_fused_indexer._project_and_quantize_q.assert_not_called()
    owner.dist.tp_allgather.assert_called_once_with(1)


@pytest.mark.cpu_only
def test_indexer_q_prewarm_failure_still_reaches_barrier() -> None:
    """A per-shape failure must not skip the TP barrier the other ranks wait on."""
    indexer = _deepseek_v4_indexer()
    indexer._project_and_quantize_q.side_effect = [RuntimeError("compile"), None, None]
    owner = _indexer_q_prewarm_owner([indexer], tp_size=2)

    with (
        patch.object(torch.cuda, "synchronize"),
        patch.object(decoder_warmup_module.logger, "warning") as warning,
    ):
        DecoderWarmup._prewarm_cute_dsl_indexer_q(owner)

    assert indexer._project_and_quantize_q.call_count == 3
    warning.assert_called_once()
    owner.dist.tp_allgather.assert_called_once_with(1)


@pytest.mark.cpu_only
def test_indexer_q_prewarm_does_not_report_completion_when_every_compile_fails() -> None:
    indexer = _deepseek_v4_indexer()
    indexer._project_and_quantize_q.side_effect = RuntimeError("compile")
    owner = _indexer_q_prewarm_owner([indexer], tp_size=2)

    with (
        patch.object(torch.cuda, "synchronize"),
        patch.object(decoder_warmup_module.logger, "warning") as warning,
        patch.object(decoder_warmup_module.logger, "info") as info,
    ):
        DecoderWarmup._prewarm_cute_dsl_indexer_q(owner)

    assert warning.call_count == 3
    info.assert_not_called()
    owner.dist.tp_allgather.assert_called_once_with(1)


@pytest.mark.cpu_only
def test_indexer_q_prewarm_skips_indexers_of_other_pp_stages() -> None:
    remote_indexer = _other_pp_stage_indexer()
    local_indexer = _deepseek_v4_indexer()
    owner = _indexer_q_prewarm_owner([remote_indexer, local_indexer], tp_size=2)

    with patch.object(torch.cuda, "synchronize"):
        DecoderWarmup._prewarm_cute_dsl_indexer_q(owner)

    remote_indexer._project_and_quantize_q.assert_not_called()
    assert local_indexer._project_and_quantize_q.call_count == 3
    owner.dist.tp_allgather.assert_called_once_with(1)


def _decode_prewarm_owner(
    modules: list[torch.nn.Module | Mock], tp_size: int, cp_size: int = 1, spec_config=None
) -> SimpleNamespace:
    return SimpleNamespace(
        model=SimpleNamespace(modules=lambda: iter(modules)),
        mapping=SimpleNamespace(tp_size=tp_size, cp_size=cp_size),
        dist=Mock(),
        _config=SimpleNamespace(max_num_tokens=96, spec_config=spec_config),
    )


def _kimi_linear_model(compiled: int = 7) -> Mock:
    from tensorrt_llm._torch.models.modeling_kimi_linear import KimiLinearModel

    # spec= keeps the test tied to the real class defining the hook.
    model = Mock(spec=KimiLinearModel)
    model.prewarm_decode_kernels.return_value = compiled
    return model


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "tp_size, cp_size, barrier", [(1, 1, None), (4, 1, "tp_allgather"), (4, 2, "tp_cp_allgather")]
)
@pytest.mark.parametrize("speculative", [False, True])
def test_decode_prewarm_compiles_then_barriers(
    tp_size: int, cp_size: int, barrier: str | None, speculative: bool
) -> None:
    """Every module with a ``prewarm_decode_kernels`` hook (here Kimi-K3's model) precompiles
    for the runner's token budget (verify-batch kernels where speculative decoding runs), then the
    TP (x CP) group meets once every compile on the rank has finished."""
    model = _kimi_linear_model()
    owner = _decode_prewarm_owner(
        [torch.nn.Linear(2, 2), model], tp_size, cp_size, object() if speculative else None
    )
    events = []
    model.prewarm_decode_kernels.side_effect = lambda *args: events.append("compile") or 7
    for name in ("tp_allgather", "tp_cp_allgather"):
        getattr(owner.dist, name).side_effect = lambda *args, name=name: events.append(name)

    with patch.object(torch.cuda, "synchronize", side_effect=lambda: events.append("synchronize")):
        DecoderWarmup._prewarm_model_decode_kernels(owner, None)

    model.prewarm_decode_kernels.assert_called_once_with(96, speculative)
    assert events == ["compile", "synchronize"] + ([barrier] if barrier else [])


@pytest.mark.cpu_only
def test_decode_prewarm_calls_any_module_with_the_hook() -> None:
    """The hook is found by name, not by model class: every module defining it is called."""

    class _OtherModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = []

        def prewarm_decode_kernels(self, max_num_tokens: int, verify_batches: bool) -> int:
            self.calls.append((max_num_tokens, verify_batches))
            return 2

    other, kimi = _OtherModel(), _kimi_linear_model()
    owner = _decode_prewarm_owner([other, torch.nn.Linear(2, 2), kimi], tp_size=1)
    with patch.object(torch.cuda, "synchronize"):
        DecoderWarmup._prewarm_model_decode_kernels(owner, None)
    assert other.calls == [(96, False)]
    kimi.prewarm_decode_kernels.assert_called_once_with(96, False)


@pytest.mark.cpu_only
def test_decode_prewarm_skips_verify_kernels_on_context_only_cache() -> None:
    """A context-only worker never runs a verify batch, even with speculative decoding on."""
    model = _kimi_linear_model()
    owner = _decode_prewarm_owner([model], tp_size=1, spec_config=object())
    with patch.object(torch.cuda, "synchronize"):
        DecoderWarmup._prewarm_model_decode_kernels(
            owner, SimpleNamespace(is_context_only_cache=True)
        )
    model.prewarm_decode_kernels.assert_called_once_with(96, False)


@pytest.mark.cpu_only
def test_decode_prewarm_is_noop_without_hooks() -> None:
    """For a model without the hook nothing is imported, compiled or synchronized."""
    owner = _decode_prewarm_owner([torch.nn.Linear(2, 2)], tp_size=4)
    with (
        patch.dict(sys.modules, {"tensorrt_llm._torch.models.modeling_kimi_linear": None}),
        patch.object(torch.cuda, "synchronize") as synchronize,
    ):
        DecoderWarmup._prewarm_model_decode_kernels(owner, None)
    synchronize.assert_not_called()
    owner.dist.tp_allgather.assert_not_called()


@pytest.mark.cpu_only
def test_decode_prewarm_failure_still_reaches_barrier() -> None:
    """A failed compile only defers it to the first forward; the rank still meets its peers."""
    model = _kimi_linear_model()
    model.prewarm_decode_kernels.side_effect = RuntimeError("no compiler")
    owner = _decode_prewarm_owner([model], tp_size=2)
    with (
        patch.object(torch.cuda, "synchronize"),
        patch.object(decoder_warmup_module.logger, "warning") as warning,
    ):
        DecoderWarmup._prewarm_model_decode_kernels(owner, None)
    warning.assert_called_once()
    owner.dist.tp_allgather.assert_called_once_with(None)


@pytest.mark.cpu_only
@pytest.mark.parametrize("cp_size,tp_size", [(1, 4), (2, 1)])
def test_prims_ts_prewarm_prepares_metadata_and_barriers(cp_size: int, tp_size: int) -> None:
    from tensorrt_llm._torch.attention.backends.fmha import prims_ts_sparse_mla
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.metadata import (
        DeepseekV4TrtllmAttentionMetadata,
    )

    events = []
    metadata = SimpleNamespace()

    def build_metadata(*args: object) -> SimpleNamespace:
        events.append("metadata")
        metadata.cu_seq_lens = torch.zeros(1, dtype=torch.int32)
        return metadata

    dist = Mock()
    owner = SimpleNamespace(
        _config=SimpleNamespace(
            attention_backend=SimpleNamespace(Metadata=DeepseekV4TrtllmAttentionMetadata),
            spec_config=MTPDecodingConfig(max_draft_len=5),
        ),
        _metadata=SimpleNamespace(setup_attention=Mock(side_effect=build_metadata)),
        model=object(),
        mapping=SimpleNamespace(cp_size=cp_size, tp_size=tp_size),
        dist=dist,
    )
    gather = dist.tp_cp_allgather if cp_size > 1 else dist.tp_allgather
    gather.side_effect = lambda status: events.append("gather") or [status, None]
    manager, draft_manager = Mock(spec=KVCacheManagerV2), Mock(spec=KVCacheManagerV2)
    resources = ResourceManager({ResourceManagerType.DRAFT_KV_CACHE_MANAGER: draft_manager})
    with (
        patch.object(
            prims_ts_sparse_mla,
            "warmup_prims_ts_sparse_mla",
            side_effect=lambda *args, **kwargs: events.append("kernels"),
        ) as warm,
        patch.object(torch.cuda, "synchronize", side_effect=lambda: events.append("sync")),
    ):
        DecoderWarmup._prewarm_prims_ts_sparse_mla(owner, resources, manager)
        assert events == ["metadata", "kernels", "sync", "gather"]
        gather.assert_called_once_with(None)
        assert metadata.cu_seq_lens.is_inference()
        warm.assert_called_once_with(owner.model, metadata)
        owner._metadata.setup_attention.assert_called_once_with(manager, draft_manager)

        if cp_size > 1:
            local_error = FileNotFoundError("missing kernel")
            warm.side_effect = local_error
            with pytest.raises(FileNotFoundError) as failed:
                DecoderWarmup._prewarm_prims_ts_sparse_mla(owner, resources, manager)
            assert failed.value is local_error
            gather.assert_called_with("FileNotFoundError: missing kernel")
        else:
            gather.side_effect = None
            gather.return_value = [None, "FileNotFoundError: missing kernel"]
            with pytest.raises(RuntimeError, match="on a peer: FileNotFoundError: missing kernel"):
                DecoderWarmup._prewarm_prims_ts_sparse_mla(owner, resources, manager)

        events.clear()
        dist.reset_mock()
        owner._config.attention_backend.Metadata = TrtllmAttentionMetadata
        DecoderWarmup._prewarm_prims_ts_sparse_mla(owner, resources, manager)
        assert events == [] and not dist.mock_calls


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "cp_size,gather,attention_dp,spec_mode,max_rows",
    [
        (1, "tp_allgather", False, None, 8),
        (2, "tp_cp_allgather", True, None, 16),
        (1, "tp_allgather", False, "DSPARK", None),
        (1, "tp_allgather", False, "NGRAM", 8),
        (1, "tp_allgather", False, "USER_PROVIDED", None),
    ],
)
@pytest.mark.parametrize("fails", [False, True])
def test_lowm_row_bucket_prewarm_always_meets_its_peers(
    cp_size: int,
    gather: str,
    attention_dp: bool,
    spec_mode: str | None,
    max_rows: int | None,
    fails: bool,
) -> None:
    """Without speculation, or with NGram's prefix-lookup drafts, a rank prewarms the buckets up to
    a step's most rows (its tokens, gathered over the TP group under attention DP). With any other
    drafter, a user-provided one included, every bucket, since it can run more rows than its target
    verifies. The rank meets its TP (TP x CP) peers whether its prewarm compiled nothing or failed;
    a failure is a warning, since it only defers the compiles to their first calls."""
    from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode

    spec_config = (
        None
        if spec_mode is None
        else SimpleNamespace(spec_dec_mode=SpeculativeDecodingMode[spec_mode])
    )
    owner = SimpleNamespace(
        _config=SimpleNamespace(
            max_num_tokens=8, spec_config=spec_config, is_spec_decode=spec_config is not None
        ),
        mapping=SimpleNamespace(cp_size=cp_size, tp_size=2, enable_attention_dp=attention_dp),
        dist=Mock(),
    )
    prewarm = Mock(side_effect=RuntimeError("no compiler")) if fails else Mock(return_value=(0, 0))
    with (
        patch("tensorrt_llm._torch.modules.low_m_gemm.prewarm_mma_row_buckets", prewarm),
        patch.object(decoder_warmup_module.logger, "warning") as warning,
    ):
        DecoderWarmup._prewarm_lowm_mma_row_buckets(owner)
    prewarm.assert_called_once_with(max_rows)
    getattr(owner.dist, gather).assert_called_once_with(1)
    assert warning.call_count == int(fails)


class TestWarmupCleanup(unittest.TestCase):
    def test_lowm_row_bucket_prewarm_runs_between_the_autotuner_and_capture(self) -> None:
        """The low-M MMA row-bucket prewarm runs exactly once, after the eager warmup forwards (the
        autotuner's are the last) and before any CUDA graph is captured."""
        model_engine, resource_manager = self.enterContext(_warmup_and_resources())
        calls, _ = _run_warmup_tracked(model_engine, resource_manager)

        self.assertEqual(calls.count("lowm_mma_row_buckets"), 1, calls)
        prewarm = calls.index("lowm_mma_row_buckets")
        self.assertLess(calls.index("autotuner"), prewarm, calls)
        self.assertLess(prewarm, calls.index("generation_cuda_graph"), calls)
        captures = ("generation_cuda_graph", "additional_cuda_graph", "prefill_cuda_graph")
        for i, name in enumerate(calls):
            if name in captures:
                self.assertLess(prewarm, i, calls)

    def test_warmup_frees_the_low_m_staging_buffers_of_its_thread(self) -> None:
        """Serving stages padded low-M GEMM rows in buffers of its own thread, so the warmup frees
        the ones its thread holds once it is done, whether or not a phase raises."""
        from tensorrt_llm._torch.modules import low_m_gemm

        model_engine, resource_manager = self.enterContext(_warmup_and_resources())
        low_m_gemm._staging_buffers()[("warmup",)] = torch.zeros(1)
        _run_warmup_tracked(model_engine, resource_manager)
        self.assertEqual(low_m_gemm._staging_buffers(), {})
        low_m_gemm._staging_buffers()[("warmup",)] = torch.zeros(1)
        with (
            patch.object(model_engine, "_warmup_scheduled", side_effect=RuntimeError("phase")),
            self.assertRaises(RuntimeError),
        ):
            model_engine.run(resource_manager)
        self.assertEqual(low_m_gemm._staging_buffers(), {})

    def test_empty_cache_fires_immediately_after_autotuner(self) -> None:
        """Change 1 placement: empty_cache must be the call right after
        _run_autotuner_warmup."""
        model_engine, resource_manager = self.enterContext(_warmup_and_resources())
        calls, _ = _run_warmup_tracked(model_engine, resource_manager)

        self.assertIn("autotuner", calls)
        autotuner_idx = calls.index("autotuner")
        self.assertLess(
            autotuner_idx + 1,
            len(calls),
            f"Expected something after autotuner; got {calls}",
        )
        self.assertEqual(
            calls[autotuner_idx + 1],
            "empty_cache",
            f"Expected empty_cache right after autotuner; got {calls}",
        )

    def test_empty_cache_count_under_default(self) -> None:
        """Default warmup should call empty_cache exactly twice:
        once at the end of step (a) (pre-existing) and once after step (b)
        (Change 1)."""
        model_engine, resource_manager = self.enterContext(_warmup_and_resources())
        calls, _ = _run_warmup_tracked(model_engine, resource_manager)
        self.assertEqual(
            calls.count("empty_cache"),
            2,
            f"Expected exactly 2 empty_cache calls; got order={calls}",
        )

    def test_guided_decoder_runs_the_context_warmup_before_the_autotuner(self) -> None:
        """A capturable guided decoder rules out the general warmup's
        generation requests, not its context requests: those still run, then
        the release of the MoE workspaces and the cache, then the autotuner."""
        model_engine, resource_manager = self.enterContext(_warmup_and_resources())
        model_engine._inputs.guided_decoder = Mock()
        tracker = _Tracker()
        calls, _ = _run_warmup_tracked(model_engine, resource_manager, tracker=tracker)
        (((_, configs), _),) = tracker.call_args["general_warmup"]
        self.assertTrue(configs, "Expected context warmup requests")
        self.assertTrue(
            all(num_gen_tokens == 0 for _, num_gen_tokens in configs),
            f"Expected context requests only; got {configs}",
        )
        self.assertIn((model_engine._config.max_num_tokens, 0), configs)
        general_idx = calls.index("general_warmup")
        self.assertEqual(
            calls[general_idx : general_idx + 5],
            ["general_warmup", "moe_clear", "empty_cache", "autotuner", "empty_cache"],
            f"Expected the context warmup and its release before the autotuner; got {calls}",
        )

    def test_disagg_helix_runs_only_the_generation_autotuner_warmup(self) -> None:
        """With disaggregated Helix CP, can_run_general_warmup is False and the
        context warmups (general, Mamba hybrid) are skipped; the autotuner
        warmup still runs, on generation requests, followed by one empty_cache."""
        model_engine, resource_manager = self.enterContext(_warmup_and_resources())
        model_engine._config = replace(model_engine._config, is_disagg=True)
        tracker = _Tracker()
        calls, _ = _run_warmup_tracked(
            model_engine, resource_manager, force_helix_cp=True, tracker=tracker
        )
        self.assertEqual(
            tracker.call_args["autotuner"],
            [((resource_manager,), {"mode": AutotunerWarmupMode.GENERATION_ONLY})],
            "Helix CP must tune on generation requests only",
        )
        self.assertNotIn("general_warmup", calls, f"Helix CP should skip general; got {calls}")
        self.assertIn("autotuner", calls, f"Helix CP should run the autotuner; got {calls}")
        self.assertEqual(
            calls.count("empty_cache"),
            1,
            f"Helix CP should clean up once, after the autotuner; got {calls}",
        )
        self.assertEqual(calls[calls.index("autotuner") + 1], "empty_cache")

    def test_agg_helix_runs_context_autotuner_and_hybrid_warmup(self) -> None:
        """With aggregated Helix CP the same ranks also prefill, so the
        autotuner tunes the context batch plus a max generation batch and the
        Mamba hybrid warmup runs; general warmup stays off."""
        model_engine, resource_manager = self.enterContext(_warmup_and_resources())
        model_engine._config = replace(model_engine._config, is_disagg=False)
        tracker = _Tracker()
        with patch.object(
            model_engine,
            "_run_mamba_hybrid_warmup",
            side_effect=tracker("mamba_hybrid"),
        ):
            calls, _ = _run_warmup_tracked(
                model_engine, resource_manager, force_helix_cp=True, tracker=tracker
            )
        self.assertEqual(
            tracker.call_args["autotuner"],
            [((resource_manager,), {"mode": AutotunerWarmupMode.CONTEXT_AND_FULL_GENERATION})],
        )
        self.assertIn("mamba_hybrid", calls)
        self.assertNotIn("general_warmup", calls)

    def test_cache_keeping_recurrent_state_skips_general_and_context_warmup(self) -> None:
        """A cache manager that declares recurrent state runs neither the general warmup (the
        memory-pool prepopulation included) nor the attention warmup's context shapes."""
        with _warmup_and_resources() as (model_engine, resource_manager):
            manager = resource_manager.get_resource_manager(ResourceManagerType.KV_CACHE_MANAGER)
            assert manager is not None
            manager.keeps_recurrent_state = True
            tracker = _Tracker()
            with (
                patch.object(
                    model_engine, "_run_attention_warmup", side_effect=tracker("attention")
                ),
                patch.object(
                    model_engine, "_run_mamba_hybrid_warmup", side_effect=tracker("mamba_hybrid")
                ),
            ):
                calls, _ = _run_warmup_tracked(model_engine, resource_manager, tracker=tracker)
        self.assertNotIn("general_warmup", calls, calls)
        self.assertEqual(tracker.call_args["attention"], [((resource_manager, False, False), {})])
        self.assertEqual(calls.count("mamba_hybrid"), 1, calls)

    def _run_stubbed_autotuner_warmup(
        self, forward_warmup: Mock, **kwargs: AutotunerWarmupMode
    ) -> tuple[DecoderWarmup, SimpleNamespace, Mock]:
        """Run the autotuner warmup with stubbed dependencies (max_num_tokens=100,
        max_batch_size=32, 3 draft tokens, 64 free KV tokens).

        Returns (engine, resource_manager, get_num_available_tokens).
        """
        tuner = SimpleNamespace(
            post_tune_merge_tactics=Mock(),
            setup_distributed_state=Mock(),
            cache_pp_recv=Mock(),
            cache_pp_send=Mock(),
            clean_pp_flag=Mock(),
            profiling_cache={},
            print_profiling_cache=Mock(),
        )
        get_num_available_tokens = Mock(return_value=64)
        engine = decoder_warmup(
            decoder_config(
                max_num_tokens=100,
                max_batch_size=32,
                max_seq_len=1024,
                original_max_draft_len=3,
                max_total_draft_tokens=3,
                is_spec_decode=True,
                max_draft_len=3,
            ),
            forward_warmup=forward_warmup,
            model=SimpleNamespace(modules=lambda: []),
            agreement=SimpleNamespace(
                dist=object(),
                agree_flag=lambda flag: flag,
                should_run_warmup_batch=Mock(return_value=True),
            ),
            dummy_requests=SimpleNamespace(
                create_warmup_request=Mock(return_value=object()),
                release_batch_context=Mock(return_value=contextlib.nullcontext(object())),
            ),
            graphs=SimpleNamespace(no_cuda_graph=lambda: contextlib.nullcontext(), enabled=False),
        )
        engine._release_megamoe_profiling_scratch = Mock()
        kv_cache_manager = SimpleNamespace(
            is_context_only_cache=False, get_num_available_tokens=get_num_available_tokens
        )
        resource_manager = SimpleNamespace(
            get_resource_manager=lambda key: (
                kv_cache_manager if key == ResourceManagerType.KV_CACHE_MANAGER else None
            )
        )

        with (
            patch.object(decoder_warmup_module.AutoTuner, "get", return_value=tuner),
            patch.object(decoder_warmup_module, "autotune", return_value=contextlib.nullcontext()),
            patch("torch.cuda.synchronize"),
            patch("torch.cuda.empty_cache"),
            patch.object(decoder_warmup_module, "clear_memory_buffers"),
        ):
            engine._run_autotuner_warmup(resource_manager, **kwargs)
        return engine, resource_manager, get_num_available_tokens

    @pytest.mark.cpu_only
    def test_generation_only_autotuner_warmup_tunes_one_full_generation_batch(self) -> None:
        """Disaggregated Helix CP tunes on max_batch_size generation requests
        (bounded by max_num_tokens), without the context batch."""
        forward_warmup = Mock()
        engine, resource_manager, get_num_available_tokens = self._run_stubbed_autotuner_warmup(
            forward_warmup, mode=AutotunerWarmupMode.GENERATION_ONLY
        )

        # 100 tokens fit 25 requests of 1 + 3 tokens, below max_batch_size.
        engine._dummy_requests.create_warmup_request.assert_called_once_with(
            resource_manager, 100, 25
        )
        forward_warmup.assert_called_once()
        get_num_available_tokens.assert_not_called()
        self.assertEqual(engine._completed_autotuner_warmup_num_tokens, 100)

    @pytest.mark.cpu_only
    def test_full_generation_autotuner_warmup_tunes_context_and_max_generation_batch(
        self,
    ) -> None:
        """Aggregated Helix CP tunes the KV-sized context batch, then the same
        max_batch_size generation batch as disaggregated Helix CP."""
        forward_warmup = Mock()
        engine, resource_manager, get_num_available_tokens = self._run_stubbed_autotuner_warmup(
            forward_warmup, mode=AutotunerWarmupMode.CONTEXT_AND_FULL_GENERATION
        )

        self.assertEqual(
            [c.args for c in engine._dummy_requests.create_warmup_request.call_args_list],
            [(resource_manager, 64, 0), (resource_manager, 100, 25)],
        )
        self.assertEqual(forward_warmup.call_count, 2)
        get_num_available_tokens.assert_called_once()
        # The duplicate-warmup skip stays keyed on the context batch.
        self.assertEqual(engine._completed_autotuner_warmup_num_tokens, 64)

    @pytest.mark.cpu_only
    def test_flashinfer_mxfp8_respects_disabled_global_autotuner(self) -> None:
        """The global autotuner switch also disables automatic FlashInfer tuning."""
        calls = []

        @contextlib.contextmanager
        def flashinfer_autotune(**kwargs) -> Iterator[None]:
            assert kwargs == {"skip_ops": {"trtllm_batch_decode_mla"}}
            calls.append("flashinfer_autotune_enter")
            yield
            calls.append("flashinfer_autotune_exit")

        flashinfer_module = ModuleType("flashinfer")
        flashinfer_module.mm_mxfp8 = Mock()
        flashinfer_module.autotune = Mock(side_effect=flashinfer_autotune)

        with (
            patch.dict(
                sys.modules,
                {
                    "flashinfer": flashinfer_module,
                },
            ),
            (
                patch(
                    "tensorrt_llm._torch.modules.linear._mxfp8_cutlass_op_available",
                    return_value=True,
                )
            ),
            patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("TRTLLM_MXFP8_GEMM_BACKEND", None)
            os.environ.pop("TLLM_AUTOTUNER_CACHE_PATH", None)
            method = MXFP8LinearMethod()
            self.assertEqual(method.backend, "trtllm")

            config = decoder_config(enable_autotuner=False)
            model = SimpleNamespace(
                modules=lambda: [
                    SimpleNamespace(_use_flashinfer_mxfp8_decode_graph_default=True),
                    SimpleNamespace(quant_method=method),
                ]
            )
            engine = decoder_warmup(
                config,
                model=model,
                graphs=decoder_graphs(
                    config, model=model, cuda_graph_runner=Mock(enabled=True, is_warmup_only=False)
                ),
            )
            engine._run_autotuner_warmup(Mock())

        self.assertEqual(calls, [])
        self.assertEqual(method.backend, "trtllm")
        self.assertFalse(method.use_native_autotuner)
        self.assertFalse(method._flashinfer_autotuned)
        flashinfer_module.autotune.assert_not_called()

    @pytest.mark.cpu_only
    def test_mxfp8_native_and_flashinfer_use_separate_warmup_passes(self) -> None:
        """Native and FlashInfer backends each receive an isolated tuning forward."""
        calls = []

        @contextlib.contextmanager
        def trtllm_autotune(**kwargs: object) -> Iterator[None]:
            self.assertIsNone(kwargs["cache_path"])
            calls.append("trtllm_autotune_enter")
            yield
            calls.append("trtllm_autotune_exit")

        @contextlib.contextmanager
        def flashinfer_autotune(**kwargs) -> Iterator[None]:
            assert kwargs == {"skip_ops": {"trtllm_batch_decode_mla"}}
            calls.append("flashinfer_autotune_enter")
            yield
            calls.append("flashinfer_autotune_exit")

        flashinfer_module = ModuleType("flashinfer")
        flashinfer_module.mm_mxfp8 = Mock()
        flashinfer_module.autotune = Mock(side_effect=flashinfer_autotune)

        tuner = SimpleNamespace(
            post_tune_merge_tactics=Mock(),
            setup_distributed_state=Mock(),
            cache_pp_recv=Mock(),
            cache_pp_send=Mock(),
            clean_pp_flag=Mock(),
            profiling_cache={},
            print_profiling_cache=Mock(),
        )

        with (
            patch.dict(sys.modules, {"flashinfer": flashinfer_module}),
            (
                patch(
                    "tensorrt_llm._torch.modules.linear._mxfp8_cutlass_op_available",
                    return_value=True,
                )
            ),
            patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("TRTLLM_MXFP8_GEMM_BACKEND", None)
            os.environ.pop("TLLM_AUTOTUNER_CACHE_PATH", None)
            method = MXFP8LinearMethod()
            self.assertFalse(method.needs_native_autotune)

            engine = decoder_warmup(
                decoder_config(max_num_tokens=16, max_batch_size=16, max_seq_len=2),
                model=SimpleNamespace(
                    modules=lambda: [
                        SimpleNamespace(_use_flashinfer_mxfp8_decode_graph_default=True),
                        SimpleNamespace(quant_method=method),
                    ]
                ),
                agreement=SimpleNamespace(
                    dist=object(),
                    agree_flag=lambda flag: flag,
                    should_run_warmup_batch=Mock(return_value=True),
                ),
                dummy_requests=SimpleNamespace(
                    create_warmup_request=Mock(return_value=object()),
                    release_batch_context=Mock(
                        side_effect=[
                            contextlib.nullcontext(object()),
                            contextlib.nullcontext(object()),
                            contextlib.nullcontext(object()),
                            contextlib.nullcontext(object()),
                        ]
                    ),
                ),
                graphs=SimpleNamespace(
                    no_cuda_graph=lambda: contextlib.nullcontext(), enabled=True
                ),
                forward_warmup=Mock(side_effect=lambda *args, **kwargs: calls.append("forward")),
            )
            engine._release_megamoe_profiling_scratch = Mock()
            kv_cache_manager = SimpleNamespace(
                is_context_only_cache=False, get_num_available_tokens=lambda **kwargs: 16
            )
            resource_manager = SimpleNamespace(
                get_resource_manager=lambda key: (
                    kv_cache_manager if key == ResourceManagerType.KV_CACHE_MANAGER else None
                )
            )

            with (
                (
                    patch(
                        "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup.AutoTuner.get",
                        return_value=tuner,
                    )
                ),
                patch(
                    "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup.autotune",
                    side_effect=trtllm_autotune,
                ),
                patch.object(MXFP8GemmRunner, "sync_all_tactic_caches") as sync_tactics,
                patch("torch.cuda.synchronize"),
                patch("torch.cuda.empty_cache"),
                (
                    patch(
                        "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup.clear_memory_buffers"
                    )
                ),
            ):
                engine._run_autotuner_warmup(resource_manager)

        self.assertEqual(
            calls,
            [
                "trtllm_autotune_enter",
                "forward",
                "forward",
                "trtllm_autotune_exit",
                "flashinfer_autotune_enter",
                "forward",
                "forward",
                "flashinfer_autotune_exit",
            ],
        )
        self.assertTrue(method._native_autotuned)
        self.assertFalse(method.needs_native_autotune)
        self.assertEqual(method.backend, "auto")
        self.assertTrue(method._flashinfer_autotuned)
        sync_tactics.assert_called_once_with(tuner)
        self.assertEqual(tuner.setup_distributed_state.call_count, 1)
        tuner.setup_distributed_state.assert_called_with(engine.mapping, engine.dist)

    @pytest.mark.cpu_only
    def test_native_mxfp8_falls_back_after_missing_warmup_batch(self) -> None:
        """A missing startup batch latches native MXFP8 to the default tactic."""
        calls = []

        @contextlib.contextmanager
        def trtllm_autotune(**kwargs: object) -> Iterator[None]:
            self.assertIsNone(kwargs["cache_path"])
            calls.append("autotune_enter")
            yield
            calls.append("autotune_exit")

        @contextlib.contextmanager
        def flashinfer_autotune(**kwargs) -> Iterator[None]:
            assert kwargs == {"skip_ops": {"trtllm_batch_decode_mla"}}
            calls.append("flashinfer_autotune_enter")
            yield
            calls.append("flashinfer_autotune_exit")

        flashinfer_module = ModuleType("flashinfer")
        flashinfer_module.mm_mxfp8 = Mock()
        flashinfer_module.autotune = Mock(side_effect=flashinfer_autotune)

        tuner = SimpleNamespace(
            post_tune_merge_tactics=Mock(),
            setup_distributed_state=Mock(),
            profiling_cache={},
            print_profiling_cache=Mock(),
        )

        with (
            patch.dict(sys.modules, {"flashinfer": flashinfer_module}),
            (
                patch(
                    "tensorrt_llm._torch.modules.linear._mxfp8_cutlass_op_available",
                    return_value=True,
                )
            ),
            patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("TRTLLM_MXFP8_GEMM_BACKEND", None)
            os.environ.pop("TLLM_AUTOTUNER_CACHE_PATH", None)
            method = MXFP8LinearMethod()
            forward_warmup = Mock()
            engine = decoder_warmup(
                decoder_config(max_num_tokens=16, max_batch_size=16, max_seq_len=2),
                forward_warmup=forward_warmup,
                model=SimpleNamespace(
                    modules=lambda: [
                        SimpleNamespace(_use_flashinfer_mxfp8_decode_graph_default=True),
                        SimpleNamespace(quant_method=method),
                    ]
                ),
                agreement=SimpleNamespace(
                    dist=object(),
                    agree_flag=lambda flag: flag,
                    should_run_warmup_batch=Mock(return_value=False),
                ),
                dummy_requests=SimpleNamespace(
                    create_warmup_request=Mock(return_value=object()),
                    release_batch_context=Mock(
                        side_effect=[
                            contextlib.nullcontext(None),
                            contextlib.nullcontext(None),
                            contextlib.nullcontext(None),
                            contextlib.nullcontext(None),
                        ]
                    ),
                ),
                graphs=SimpleNamespace(
                    no_cuda_graph=lambda: contextlib.nullcontext(), enabled=True
                ),
            )
            engine._release_megamoe_profiling_scratch = Mock()
            kv_cache_manager = SimpleNamespace(
                is_context_only_cache=False, get_num_available_tokens=lambda **kwargs: 16
            )
            resource_manager = SimpleNamespace(
                get_resource_manager=lambda key: (
                    kv_cache_manager if key == ResourceManagerType.KV_CACHE_MANAGER else None
                )
            )

            with (
                (
                    patch(
                        "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup.AutoTuner.get",
                        return_value=tuner,
                    )
                ),
                patch(
                    "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup.autotune",
                    side_effect=trtllm_autotune,
                ),
                patch.object(MXFP8GemmRunner, "sync_all_tactic_caches") as sync_tactics,
                patch("torch.cuda.empty_cache"),
                (
                    patch(
                        "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup.clear_memory_buffers"
                    )
                ),
            ):
                engine._run_autotuner_warmup(resource_manager)

        self.assertEqual(
            calls,
            [
                "autotune_enter",
                "autotune_exit",
                "flashinfer_autotune_enter",
                "flashinfer_autotune_exit",
            ],
        )
        self.assertFalse(method._native_autotuned)
        self.assertFalse(method.use_native_autotuner)
        self.assertFalse(method.needs_native_autotune)
        self.assertEqual(method.backend, "trtllm")
        self.assertFalse(method._flashinfer_autotuned)
        sync_tactics.assert_not_called()
        forward_warmup.assert_not_called()

    @pytest.mark.cpu_only
    def test_flashinfer_mxfp8_rank_mismatch_falls_back_before_warmup(self) -> None:
        """TP and PP ranks agree on fallback before the tuning forward."""
        flashinfer_module = ModuleType("flashinfer")
        flashinfer_module.mm_mxfp8 = Mock()
        flashinfer_module.autotune = Mock(return_value=contextlib.nullcontext())
        tuner = SimpleNamespace(
            post_tune_merge_tactics=Mock(),
            setup_distributed_state=Mock(),
            cache_pp_recv=Mock(),
            cache_pp_send=Mock(),
            clean_pp_flag=Mock(),
            profiling_cache={},
            print_profiling_cache=Mock(),
        )
        dist = SimpleNamespace(
            tp_allgather=Mock(return_value=[1, 1]),
            pp_allgather=Mock(return_value=[[1, 1], [1, 0]]),
        )

        with (
            patch.dict(sys.modules, {"flashinfer": flashinfer_module}),
            (
                patch(
                    "tensorrt_llm._torch.modules.linear._mxfp8_cutlass_op_available",
                    return_value=True,
                )
            ),
            patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("TRTLLM_MXFP8_GEMM_BACKEND", None)
            method = MXFP8LinearMethod()
            forward_warmup = Mock()
            engine = decoder_warmup(
                decoder_config(max_num_tokens=16, max_batch_size=16, max_seq_len=2),
                mapping=Mapping(world_size=4, tp_size=2, pp_size=2),
                forward_warmup=forward_warmup,
                model=SimpleNamespace(
                    modules=lambda: [
                        SimpleNamespace(_use_flashinfer_mxfp8_decode_graph_default=True),
                        SimpleNamespace(quant_method=method),
                    ]
                ),
                agreement=SimpleNamespace(
                    dist=dist,
                    agree_flag=lambda flag: flag,
                    should_run_warmup_batch=Mock(return_value=True),
                ),
                dummy_requests=SimpleNamespace(
                    create_warmup_request=Mock(return_value=object()),
                    release_batch_context=Mock(return_value=contextlib.nullcontext(object())),
                ),
                graphs=SimpleNamespace(
                    no_cuda_graph=lambda: contextlib.nullcontext(), enabled=True
                ),
            )
            engine._release_megamoe_profiling_scratch = Mock()
            kv_cache_manager = SimpleNamespace(
                is_context_only_cache=False, get_num_available_tokens=lambda **kwargs: 16
            )
            resource_manager = SimpleNamespace(
                get_resource_manager=lambda key: (
                    kv_cache_manager if key == ResourceManagerType.KV_CACHE_MANAGER else None
                )
            )

            with (
                (
                    patch(
                        "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup.AutoTuner.get",
                        return_value=tuner,
                    )
                ),
                (
                    patch(
                        "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup.autotune",
                        return_value=contextlib.nullcontext(),
                    )
                ),
                patch.object(MXFP8GemmRunner, "sync_all_tactic_caches") as sync_tactics,
                patch("torch.cuda.synchronize"),
                patch("torch.cuda.empty_cache"),
                (
                    patch(
                        "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup.clear_memory_buffers"
                    )
                ),
            ):
                engine._run_autotuner_warmup(resource_manager)

        dist.tp_allgather.assert_called_once_with(1)
        dist.pp_allgather.assert_called_once_with([1, 1])
        self.assertEqual(method.backend, "trtllm")
        self.assertTrue(method._native_autotuned)
        self.assertFalse(method._flashinfer_autotuned)
        sync_tactics.assert_called_once_with(tuner)
        flashinfer_module.autotune.assert_not_called()
        self.assertEqual(forward_warmup.call_count, 1)

    @pytest.mark.cpu_only
    def test_native_mxfp8_respects_disabled_global_autotuner(self) -> None:
        """Avoid native MXFP8 warmup when the global autotuner is disabled."""
        with (
            (
                patch(
                    "tensorrt_llm._torch.modules.linear._mxfp8_cutlass_op_available",
                    return_value=True,
                )
            ),
            patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("TRTLLM_MXFP8_GEMM_BACKEND", None)
            method = MXFP8LinearMethod()
            engine = decoder_warmup(
                decoder_config(enable_autotuner=False),
                model=SimpleNamespace(modules=lambda: [SimpleNamespace(quant_method=method)]),
            )

            engine._run_autotuner_warmup(Mock())

        self.assertFalse(method.use_native_autotuner)
        self.assertFalse(method.needs_native_autotune)


@pytest.mark.cpu_only
@pytest.mark.parametrize("has_guided_decoder", [False, True])
@pytest.mark.parametrize(
    "world_size,dwdp_size,is_fatal",
    [(1, 0, False), (2, 0, True), (1, 4, True)],
)
def test_general_warmup_oom_policy(
    world_size: int, dwdp_size: int, is_fatal: bool, has_guided_decoder: bool
) -> None:
    engine = _general_warmup_engine(world_size=world_size, dwdp_size=dwdp_size)
    guided_decoder = Mock() if has_guided_decoder else None
    engine._inputs.guided_decoder = guided_decoder
    error = torch.OutOfMemoryError("asymmetric OOM")
    engine._forward_warmup = mock.Mock(side_effect=error if is_fatal else [error, None])

    with _no_cuda_side_effects() as (empty_cache, _synchronize):
        if is_fatal:
            with pytest.raises(torch.OutOfMemoryError) as excinfo:
                engine._general_warmup_impl(object(), [(128, 0), (64, 0)])
            assert excinfo.value is error
        else:
            engine._general_warmup_impl(object(), [(128, 0), (64, 0)])

    if is_fatal:
        # The remaining shape is never attempted: this rank's peers are
        # already stuck in the failed forward's collectives.
        engine._forward_warmup.assert_called_once()
        if guided_decoder is not None:
            guided_decoder.reset_warmup_state.assert_not_called()
    else:
        assert engine._forward_warmup.call_count == 2
        # A retry after an OOM between dispatch() and combine() has to start
        # from a clean MoE all-to-all state.
        engine._reset_moe_alltoall_state.assert_called_once_with()
        empty_cache.assert_called_once_with()
        if guided_decoder is not None:
            guided_decoder.reset_warmup_state.assert_called_once_with()


@pytest.mark.cpu_only
@pytest.mark.parametrize("callback_pending", [False, True])
def test_general_warmup_oom_restores_guided_batch_queue(callback_pending: bool) -> None:
    """A failed warmup must not shift the next request's grammar snapshot."""
    engine = _general_warmup_engine(world_size=1, dwdp_size=0)
    decoder = object.__new__(CapturableGuidedDecoder)
    decoder.queue = Queue()
    decoder._num_added_batches = 0
    decoder.requests = None
    decoder.requests_hostfunc = None
    decoder.max_num_draft_tokens = 1
    engine._inputs.guided_decoder = decoder
    pending_callbacks: list[Callable[[], None]] = []
    consumed: list[int] = []

    def enqueue_callback(fn: Callable[..., None], *args: object, **kwargs: object) -> None:
        pending_callbacks.append(lambda: fn(*args, **kwargs))

    def synchronize() -> None:
        while pending_callbacks:
            pending_callbacks.pop(0)()
            consumed.append(decoder.requests_hostfunc.requests[0].request_id)

    decoder.stream = Mock(synchronize=Mock(side_effect=synchronize))

    def batch(request_id: int, *, guided: bool = False) -> SimpleNamespace:
        request = SimpleNamespace(
            py_request_id=request_id,
            py_guided_decoding_params=object() if guided else None,
            py_seq_slot=0,
            py_batch_idx=None,
            is_context_init_state=True,
            is_last_context_chunk=True,
            is_generation_in_progress_state=False,
            llm_request_type=None,
            py_decoding_iter=0,
            get_last_tokens=lambda _: 1,
            py_draft_tokens=[],
            py_num_accepted_draft_tokens=0,
            py_end_id=None,
            py_stop_words_list=None,
        )
        return SimpleNamespace(
            all_requests=lambda: [request], num_context_requests=1, num_generation_requests=0
        )

    engine._dummy_requests = SimpleNamespace(
        create_warmup_request=lambda _resources, tokens, _gen: batch(tokens, guided=True),
        release_batch_context=lambda requests, _resources: _released_batch(requests),
    )

    def forward(requests: SimpleNamespace, *_args: object, **_kwargs: object) -> None:
        assert not pending_callbacks
        assert decoder.queue.empty()
        assert decoder.requests is None
        assert decoder.requests_hostfunc is None
        decoder.add_batch(requests)
        if decoder.requests.requests[0].request_id == 128:
            if callback_pending:
                # OOM after submitting fetch_batch, before recording the
                # completion event: recovery must drain the stream itself.
                decoder.fetch_batch()
            raise torch.OutOfMemoryError("warmup forward failed after enqueue")
        decoder.fetch_batch()
        decoder.stream.synchronize()

    engine._forward_warmup = forward
    with (
        _no_cuda_side_effects(),
        patch("tensorrt_llm._torch.hostfunc.launch_hostfunc", side_effect=enqueue_callback),
    ):
        engine._general_warmup_impl(object(), [(128, 0), (64, 0)])
        assert decoder.queue.empty()
        assert consumed == ([128, 64] if callback_pending else [64])

        decoder.add_batch(batch(1000, guided=True))
        decoder.fetch_batch()
        decoder.stream.synchronize()

    assert consumed[-1] == 1000
    (guided_request,) = decoder.requests_hostfunc.valid_requests()
    assert guided_request.require_matcher_init()
    # The host functions hold the batch the host thread numbered last, so a
    # build failure is reported under the real request's batch.
    assert decoder.requests_hostfunc.batch_id == decoder.last_added_batch_id
    assert decoder.queue.empty()


@pytest.mark.cpu_only
def test_general_warmup_aborts_if_guided_state_cannot_be_reset() -> None:
    engine = _general_warmup_engine(world_size=1, dwdp_size=0)
    engine._inputs.guided_decoder = Mock()
    engine._inputs.guided_decoder.reset_warmup_state.side_effect = RuntimeError("drain failed")
    engine._forward_warmup = Mock(side_effect=torch.OutOfMemoryError("warmup OOM"))

    with _no_cuda_side_effects(), pytest.raises(RuntimeError, match="drain failed"):
        engine._general_warmup_impl(object(), [(128, 0), (64, 0)])

    engine._forward_warmup.assert_called_once()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "error,recoverable",
    [
        (torch.OutOfMemoryError("OOM"), True),
        (RuntimeError(_KV_ALLOC_ERROR), True),
        (RuntimeError("unexpected"), False),
    ],
)
def test_mamba_preforward_error_policy_when_alone(error: Exception, recoverable: bool) -> None:
    engine, resource_manager = _mamba_engine()
    engine._dummy_requests.create_warmup_request = mock.Mock(side_effect=error)
    engine._forward_warmup = mock.Mock()

    with _no_cuda_side_effects():
        if recoverable:
            _run_mamba_warmup(engine, resource_manager)
        else:
            with pytest.raises(RuntimeError, match="unexpected"):
                _run_mamba_warmup(engine, resource_manager)

    engine._forward_warmup.assert_not_called()
    # The failure predates dispatch(), so there is no half-finished MoE
    # all-to-all exchange to unwind.
    engine._reset_moe_alltoall_state.assert_not_called()


@pytest.mark.cpu_only
def test_mamba_midforward_runtime_error_recovers_when_alone() -> None:
    engine, resource_manager = _mamba_engine()
    engine._dummy_requests.create_warmup_request = mock.Mock(return_value=object())
    engine._forward_warmup = mock.Mock(side_effect=RuntimeError("mid-forward failure"))

    with _no_cuda_side_effects():
        _run_mamba_warmup(engine, resource_manager)

    # Every shape is attempted, and each failed forward has to leave the MoE
    # all-to-all state clean for the shape that follows it.
    attempted = engine._dummy_requests.create_warmup_request.call_count
    assert attempted == 2
    assert engine._forward_warmup.call_count == attempted
    assert engine._reset_moe_alltoall_state.call_count == attempted


@pytest.mark.cpu_only
@pytest.mark.parametrize("phase", ["pre-forward", "mid-forward"])
def test_mamba_error_is_fatal_when_distributed(phase: str) -> None:
    engine, resource_manager = _mamba_engine(world_size=2)
    error = RuntimeError(_KV_ALLOC_ERROR)
    if phase == "pre-forward":
        engine._dummy_requests.create_warmup_request = mock.Mock(side_effect=error)
        engine._forward_warmup = mock.Mock()
    else:
        engine._dummy_requests.create_warmup_request = mock.Mock(return_value=object())
        engine._forward_warmup = mock.Mock(side_effect=error)

    with _no_cuda_side_effects():
        with pytest.raises(RuntimeError) as excinfo:
            _run_mamba_warmup(engine, resource_manager)

    assert excinfo.value is error
    # The remaining shape is never attempted: recovering locally would leave
    # peers waiting in a forward this rank has abandoned.
    engine._dummy_requests.create_warmup_request.assert_called_once()


@pytest.mark.cpu_only
class TestSamplingWarmup(unittest.TestCase):
    def test_sampling_and_phase_metrics_without_kv_cache(self) -> None:
        """Verify sampling warmup coverage and KV-cache cleanup timing within total warmup."""
        config = decoder_config(cuda_graph_batch_sizes=[1, 4])
        runner, _ = cpu_decoder_runner(config)
        warmup = runner._warmup = decoder_warmup(
            config,
            model=SimpleNamespace(config=SimpleNamespace(vocab_size=128)),
        )
        resource_manager = Mock()
        resource_manager.get_resource_manager.return_value = None
        events = []
        phase = warmup._warmup_timer.phase

        @contextlib.contextmanager
        def record_metric_scope(
            name: str, *, metrics: dict[str, float], metric_name: str
        ) -> Iterator[None]:
            events.append(("enter", metric_name))
            with phase(name, metrics=metrics, metric_name=metric_name):
                yield
            events.append(("exit", metric_name))

        with (
            patch.object(
                warmup._warmup_timer,
                "phase",
                side_effect=record_metric_scope,
            ),
            patch(
                "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup.warmup_sampling_module",
                side_effect=lambda: events.append("sampling"),
            ) as warmup_sampling,
            _capture_tllm_logs() as logs,
        ):
            for enabled in (False, True):
                with self.subTest(enable_in_graph_sampling=enabled):
                    events.clear()
                    warmup_sampling.reset_mock()
                    warmup._config = replace(warmup._config, enable_in_graph_sampling=enabled)
                    runner._eager_workspace_reclaimer = object()
                    runner.warmup((resource_manager))
                    self.assertEqual(
                        events,
                        [
                            ("enter", "sampling_warmup_seconds"),
                            "sampling",
                            ("exit", "sampling_warmup_seconds"),
                        ],
                    )
                    self.assertIsNone(runner._eager_workspace_reclaimer)
                    warmup_sampling.assert_called_once_with()

        self.assertTrue(
            any("Skipping warm up as no KV Cache manager allocated." in log for log in logs)
        )
        self.assertGreaterEqual(warmup._metrics["sampling_warmup_seconds"], 0)


class _OffloadingSparseAttentionConfig(BaseSparseAttentionConfig):
    """Any sparse attention algorithm that offloads KV history to host memory."""

    algorithm: str = "offloading"

    def get_kv_cache_offload_config(self) -> SparseKvCacheOffloadConfig:
        return SparseKvCacheOffloadConfig()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (None, False),
        (DeepSeekSparseAttentionConfig(), False),
        (DeepSeekV4SparseAttentionConfig(), False),
        (DeepSeekV4SparseAttentionConfig(enable_kv_cache_offload=True), True),
        (_OffloadingSparseAttentionConfig(), True),
    ],
    ids=["none", "dsa", "dsv4", "dsv4_offload", "any_offload"],
)
def test_only_kv_cache_offload_makes_a_worker_decode_only(config, expected: bool) -> None:
    assert is_decode_only(config) is expected


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("max_total_draft_tokens", "expected"),
    [(0, [(1, 1), (13, 13)]), (2, [(3, 1), (39, 13)])],
)
def test_generation_warmup_shapes_drop_context_tokens(
    max_total_draft_tokens: int, expected: list[tuple[int, int]]
) -> None:
    warmup = decoder_warmup(decoder_config(max_total_draft_tokens=max_total_draft_tokens))
    configs = [(1, 0), (1, 1), (3, 1), (258, 0), (13, 13), (39, 13), (2, 0), (2, 1)]

    assert warmup._generation_warmup_shapes(configs) == expected


@pytest.mark.cpu_only
def test_generation_warmup_shapes_keep_generation_batches_stated_without_draft_tokens() -> None:
    """The general and max-shape warmups state a generation batch as one token per
    request whatever the draft length; it is still a pure-generation batch."""
    warmup = decoder_warmup(decoder_config(max_total_draft_tokens=2))
    configs = [(1, 0), (1, 1), (258, 0), (13, 13), (2, 0)]

    assert warmup._generation_warmup_shapes(configs) == [(3, 1), (39, 13)]


@pytest.mark.cpu_only
def test_decode_only_skips_prefill_cuda_graph_capture() -> None:
    """A decode-only worker never runs a context batch, so prefill graphs are dead weight."""
    graphs = SimpleNamespace(
        _config=SimpleNamespace(
            prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE,
            torch_compile_enabled=True,
            prefill_cuda_graph_num_tokens=[16],
        ),
        sparse_attention_config=_OffloadingSparseAttentionConfig(),
        _dummy_requests=SimpleNamespace(create_warmup_request=Mock()),
    )

    DecoderCudaGraphs._capture_prefill_cuda_graphs(graphs, Mock())

    graphs._dummy_requests.create_warmup_request.assert_not_called()


@pytest.mark.parametrize("decode_only", [False, True], ids=["default", "decode_only"])
def test_decode_only_warmup_requests_generation_shapes_only(decode_only: bool) -> None:
    """Every warmup phase of a decode-only worker builds pure-generation batches."""
    with _warmup_and_resources() as (warmup, resource_manager):
        shapes: list[tuple[int, int]] = []

        def record(resources, num_tokens, num_gen_requests, **kwargs):
            shapes.append((num_tokens, num_gen_requests))
            return None  # No batch, so each phase skips its forward.

        with (
            patch.object(decoder_warmup_module, "is_decode_only", return_value=decode_only),
            patch.object(graphs_module, "is_decode_only", return_value=decode_only),
            patch.object(warmup._dummy_requests, "create_warmup_request", side_effect=record),
            patch.object(warmup._graphs, "_capture_generation_cuda_graphs"),
        ):
            warmup.run(resource_manager)

        assert shapes
        context_shapes = [shape for shape in shapes if shape[0] != shape[1]]
        if decode_only:
            assert context_shapes == [], shapes
        else:
            assert context_shapes, shapes


def _fmha_prewarm_owner(modules: list, pp_size: int, tp_size: int = 1) -> SimpleNamespace:
    return SimpleNamespace(
        model=torch.nn.ModuleList(modules),
        mapping=SimpleNamespace(pp_size=pp_size, tp_size=tp_size, has_cp_helix=lambda: False),
        dist=Mock(),
        _config=SimpleNamespace(dtype=torch.bfloat16),
        sparse_attention_config=None,
    )


def _fmha_prewarm_cache() -> SimpleNamespace:
    from tensorrt_llm.bindings import DataType

    return SimpleNamespace(dtype=DataType.BF16, tokens_per_block=32, is_context_only_cache=False)


def _attention_layer(
    uses_flashinfer_fmha: bool = True, trtllm_backend: bool = True, other_pp_stage: bool = False
) -> torch.nn.Module:
    from tensorrt_llm._torch.attention.backends.fmha import FlashInferTrtllmGenFmha
    from tensorrt_llm._torch.attention.backends.fmha.manager import FmhaManager
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention

    layer = torch.nn.Linear(2, 2)
    layer.attn = object.__new__(TrtllmAttention) if trtllm_backend else object()
    if trtllm_backend:
        layer.attn.is_mla_enable = False
        layer.attn.head_dim = 128
        fmha = FlashInferTrtllmGenFmha(layer.attn)
        fmha.can_prewarm = Mock(return_value=True)
        layer.attn._fmha_manager = object.__new__(FmhaManager)
        layer.attn._fmha_manager.fmha_libs = [fmha] if uses_flashinfer_fmha else []
    if other_pp_stage:
        remove_weights(layer)
    return layer


@pytest.mark.cpu_only
@pytest.mark.parametrize("backend_name", ["attn", "mqa", "mha", "custom_backend"])
def test_fmha_prewarm_builds_once_for_local_backends(backend_name: str) -> None:
    remote_layer = _attention_layer(other_pp_stage=True)
    local_layers = [_attention_layer(), _attention_layer()]
    for layer in local_layers:
        backend = layer.attn
        del layer.attn
        setattr(layer, backend_name, backend)
    owner = _fmha_prewarm_owner([remote_layer, *local_layers], pp_size=4)

    with mock_target("tensorrt_llm._torch.attention.backends.fmha:FlashInferTrtllmGenFmha.prewarm")(
        patch(
            "tensorrt_llm._torch.attention.backends.fmha.FlashInferTrtllmGenFmha.prewarm",
            autospec=True,
        )
    ) as prewarm:
        DecoderWarmup._prewarm_fmha_libraries(owner, _fmha_prewarm_cache())

    prewarm.assert_called_once_with()
    remote_layer.attn._fmha_manager.fmha_libs[0].can_prewarm.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "case",
    [
        "no_pipeline_parallelism",
        "layers_of_other_pp_stage",
        "no_flashinfer_fmha",
        "other_backend",
        "no_weights_without_marker",
    ],
)
def test_fmha_prewarm_is_noop(case: str) -> None:
    layer = _attention_layer(
        uses_flashinfer_fmha=case != "no_flashinfer_fmha",
        trtllm_backend=case != "other_backend",
        other_pp_stage=case == "layers_of_other_pp_stage",
    )
    if case == "no_weights_without_marker":
        layer._parameters.clear()
        assert not hasattr(layer, "_weights_removed")
    owner = _fmha_prewarm_owner([layer], pp_size=1 if case == "no_pipeline_parallelism" else 2)

    with mock_target("tensorrt_llm._torch.attention.backends.fmha:FlashInferTrtllmGenFmha.prewarm")(
        patch(
            "tensorrt_llm._torch.attention.backends.fmha.FlashInferTrtllmGenFmha.prewarm",
            autospec=True,
        )
    ) as prewarm:
        DecoderWarmup._prewarm_fmha_libraries(owner, _fmha_prewarm_cache())

    prewarm.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("manager_state", ["absent", "none"])
def test_fmha_prewarm_skips_uninitialized_manager(manager_state: str) -> None:
    layer = _attention_layer()
    if manager_state == "absent":
        del layer.attn._fmha_manager
    else:
        layer.attn._fmha_manager = None
    owner = _fmha_prewarm_owner([layer], pp_size=4, tp_size=2)

    DecoderWarmup._prewarm_fmha_libraries(owner, _fmha_prewarm_cache())

    owner.dist.tp_allgather.assert_called_once_with(1)


@pytest.mark.cpu_only
def test_fmha_prewarm_checks_later_layers_after_ineligible_layer() -> None:
    from tensorrt_llm._torch.attention.backends.fmha import FallbackFmha

    first, second = _attention_layer(), _attention_layer()
    first.attn._fmha_manager.fmha_libs[0].can_prewarm.return_value = False
    first.attn._fmha_manager.fmha_libs.insert(0, object.__new__(FallbackFmha))
    owner = _fmha_prewarm_owner([first, second], pp_size=4)
    with (
        mock_target("tensorrt_llm._torch.attention.backends.fmha:FlashInferTrtllmGenFmha.prewarm")(
            patch(
                "tensorrt_llm._torch.attention.backends.fmha.FlashInferTrtllmGenFmha.prewarm",
                autospec=True,
            )
        ) as prewarm,
        patch.object(FallbackFmha, "prewarm") as fallback_prewarm,
    ):
        DecoderWarmup._prewarm_fmha_libraries(owner, _fmha_prewarm_cache())
    prewarm.assert_called_once_with()
    fallback_prewarm.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("eligible", [False, True])
@pytest.mark.parametrize("build_fails", [False, True])
def test_fmha_prewarm_meets_tp_peers_after_build(eligible: bool, build_fails: bool) -> None:
    from tensorrt_llm._torch.attention.backends.fmha import FlashInferTrtllmGenFmha

    layer = _attention_layer()
    layer.attn._fmha_manager.fmha_libs[0].can_prewarm.return_value = eligible
    owner = _fmha_prewarm_owner([layer, _attention_layer(uses_flashinfer_fmha=False)], 4, 2)
    events = []

    def build() -> None:
        events.append("build")
        if build_fails:
            raise RuntimeError("JIT module unavailable")

    owner.dist.tp_allgather.side_effect = lambda _: events.append("barrier")
    with (
        patch.object(FlashInferTrtllmGenFmha, "prewarm", side_effect=build),
        patch.object(decoder_warmup_module.logger, "warning") as warning,
    ):
        DecoderWarmup._prewarm_fmha_libraries(owner, _fmha_prewarm_cache())

    assert events == (["build"] if eligible else []) + ["barrier"]
    owner.dist.tp_allgather.assert_called_once_with(1)
    assert warning.call_count == int(eligible and build_fails)


@pytest.mark.cpu_only
@pytest.mark.parametrize("fails", [False, True])
def test_fmha_prewarm_uses_generic_library_hook_once(fails: bool) -> None:
    from tensorrt_llm._torch.attention.backends.fmha import FlashInferTrtllmGenFmha

    class OtherFmha(FlashInferTrtllmGenFmha):
        pass

    layers = [_attention_layer(), _attention_layer()]
    for layer in layers:
        other = object.__new__(OtherFmha)
        other.can_prewarm = Mock(return_value=True)
        layer.attn._fmha_manager.fmha_libs.append(other)
    owner = _fmha_prewarm_owner(layers, pp_size=4)
    with (
        patch.object(
            FlashInferTrtllmGenFmha, "prewarm", side_effect=RuntimeError() if fails else None
        ) as first,
        patch.object(OtherFmha, "prewarm") as second,
        patch.object(decoder_warmup_module.logger, "warning"),
    ):
        DecoderWarmup._prewarm_fmha_libraries(owner, _fmha_prewarm_cache())
    first.assert_called_once_with()
    second.assert_called_once_with()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "case, expected",
    [
        ("dense", True),
        ("head72", False),
        ("head80", False),
        ("head96", False),
        ("dtype_mismatch", False),
        ("unsupported_input", False),
        ("page128", False),
        ("extra_page128", True),
        ("sparse", False),
        ("alibi", False),
        ("helix", False),
        ("extra_page_sizes_only", False),
        ("mla_page16", True),
        ("mla_page32", False),
        ("mla_page64", True),
        ("mla_context_only", False),
        ("fp8_cache", True),
    ],
)
def test_flashinfer_fmha_static_prewarm_eligibility(case: str, expected: bool) -> None:
    from tensorrt_llm._torch.attention.backends.fmha import FlashInferTrtllmGenFmha
    from tensorrt_llm._torch.attention.backends.fmha.interface import FmhaPrewarmConfig
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention
    from tensorrt_llm.bindings import DataType

    class PrewarmAttention(SimpleNamespace):
        """Attention fixture that supports the FMHA owner's weak reference."""

        out_head_size = TrtllmAttention.out_head_size

    attn = PrewarmAttention(
        head_dim=int(case[4:]) if case.startswith("head") else 128,
        sparse_params=object() if case == "sparse" else None,
        position_embedding_type=4 if case == "alibi" else 0,
        is_mla_enable=case.startswith("mla"),
        num_heads=128,
        num_kv_heads=8,
        get_quantize_output_dtype=lambda _: None,
    )
    if attn.is_mla_enable:
        attn.head_dim = 576
        attn.kv_lora_rank = 512
        attn.qk_rope_head_dim = 64
        attn.v_head_dim = 128
        attn.rope_append = True
    kv_dtype = {
        "dtype_mismatch": DataType.HALF,
        "fp8_cache": DataType.FP8,
    }.get(case, DataType.BF16)
    page_size = 32
    if case.startswith("mla_page"):
        page_size = int(case[8:])
    elif "page128" in case:
        page_size = 128
    elif case == "mla_context_only":
        page_size = 16
    config = FmhaPrewarmConfig(
        dtype=torch.float32 if case == "unsupported_input" else torch.bfloat16,
        kv_cache_dtype=kv_dtype,
        tokens_per_block=page_size,
        extra_tokens_per_block=frozenset({128}) if case == "extra_page128" else frozenset(),
        generation=case != "mla_context_only",
        helix=case == "helix",
    )
    fmha = FlashInferTrtllmGenFmha(attn)
    with mock_target(
        "tensorrt_llm._torch.attention.backends.fmha:FlashInferTrtllmGenFmha.serves_only_extra_page_sizes"
    )(
        patch(
            "tensorrt_llm._torch.attention.backends.fmha.FlashInferTrtllmGenFmha.serves_only_extra_page_sizes",
            autospec=True,
            return_value=case == "extra_page_sizes_only",
        )
    ):
        assert fmha.can_prewarm(config) is expected


@pytest.mark.cpu_only
def test_flashinfer_fmha_prewarm_builds_shared_decode_prefill_mla_module_once() -> None:
    from tensorrt_llm._torch.attention.backends.fmha import flashinfer_trtllm_gen

    decode, prefill, mla = Mock(), Mock(), Mock()
    flashinfer = SimpleNamespace(
        decode=SimpleNamespace(get_trtllm_gen_fmha_module=decode),
        prefill=SimpleNamespace(get_trtllm_gen_fmha_module=prefill),
        mla=SimpleNamespace(_core=SimpleNamespace(get_trtllm_gen_fmha_module=mla)),
    )
    with patch.object(flashinfer_trtllm_gen, "flashinfer", flashinfer, create=True):
        flashinfer_trtllm_gen.FlashInferTrtllmGenFmha.prewarm()

    decode.assert_called_once_with()
    prefill.assert_not_called()
    mla.assert_not_called()


class _TrackableBuffer(bytearray):
    """Byte buffer supporting weak references to observe c10::StorageImpl release."""


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("mode", "expect_released", "expect_serving_reclaimer"),
    [
        ("eligible_default", True, True),
        ("eligible_unwarmed_breakable_prefill", True, False),
        ("ineligible_non_reclaimable_primts", False, False),
        ("ineligible_already_captured_breakable", False, False),
        ("ineligible_already_captured_decode", False, True),
        ("ineligible_locality_domain", False, True),
    ],
)
def test_warmup_releases_split_segment_only_for_eligible_eager_workspace(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    expect_released: bool,
    expect_serving_reclaimer: bool,
) -> None:
    """Free split eager-scratch storage before empty_cache() only when safe and uncaptured."""
    monkeypatch.setenv("TRTLLM_RECLAIM_WORKSPACE", "1")
    config = decoder_config()
    model = DummyModel(torch.half)
    backend = Mock(
        enabled=True,
        is_warmup_only=False,
        graphs={"decode": object()} if mode == "ineligible_already_captured_decode" else {},
    )
    backend.allow_capture.side_effect = contextlib.nullcontext
    graphs = decoder_graphs(config, model=model, cuda_graph_runner=backend)
    if mode == "eligible_unwarmed_breakable_prefill":
        graphs.breakable_cuda_graph_runner = SimpleNamespace(captured_num_tokens=[])
    elif mode == "ineligible_already_captured_breakable":
        graphs.breakable_cuda_graph_runner = SimpleNamespace(captured_num_tokens=[128])
    engine = decoder_warmup(config, model=model, graphs=graphs)
    engine._eager_workspace_reclaimable = True

    with patch.object(TrtllmAttentionMetadata, "_post_init_with_buffers", lambda self, _b: None):
        metadata = TrtllmAttentionMetadata(
            seq_lens=None,
            num_contexts=0,
            max_num_requests=4,
            max_num_tokens=16,
            max_seq_len=16,
            workspace=None,
            locality_domain_enabled=(mode == "ineligible_locality_domain"),
        )
    engine._metadata.attn_metadata = metadata

    storage_refs: list[weakref.ReferenceType[_TrackableBuffer]] = []
    plan_view: torch.Tensor | None = None
    mamba_done = False

    def _mamba_warmup(*_args, **_kwargs) -> None:
        nonlocal mamba_done, plan_view
        backing = _TrackableBuffer(48)
        storage_refs.append(weakref.ref(backing))
        metadata.workspace = torch.frombuffer(backing, dtype=torch.int8)
        del backing
        if mode == "ineligible_non_reclaimable_primts":
            metadata.workspace_reclaimable = False
            plan_view = metadata.workspace[:16]
        mamba_done = True

    cache_manager = _StandInMambaCacheManager(available_tokens=64)
    resource_manager = ResourceManager({ResourceManagerType.KV_CACHE_MANAGER: cache_manager})

    events: list[str] = []
    flush_observations: list[tuple[bool, bool, bool]] = []
    in_guard = False
    orig_torch_empty = torch.empty

    def _tracking_empty(*args, **kwargs):
        out = orig_torch_empty(*args, **kwargs)
        if mamba_done:
            events.append("alloc_replacement")
        return out

    @contextlib.contextmanager
    def _fake_release_guard():
        nonlocal in_guard
        events.append("guard_enter")
        in_guard = True
        try:
            yield
        finally:
            in_guard = False
            if metadata.workspace is None:
                events.append("guard_exit_dropped")

    def _empty_cache() -> None:
        if in_guard:
            raise AssertionError("empty_cache() must run after release_guard() exits")
        gc.collect()
        events.append("empty_cache")
        flush_observations.append(
            (
                metadata.workspace is None,
                bool(storage_refs) and storage_refs[0]() is None,
                "alloc_replacement" not in events,
            )
        )

    # Finalize cyclic objects from earlier tests before patching empty_cache().
    gc.collect()
    for attr in (
        "_prewarm_fmha_libraries",
        "_prewarm_cute_dsl_indexer_q",
        "_prewarm_throwaway_topk",
        "_prewarm_model_decode_kernels",
        "_prewarm_prims_ts_sparse_mla",
        "_run_attention_warmup",
        "_run_autotuner_warmup",
        "_prewarm_lowm_mma_row_buckets",
        "_prewarm_fp8_low_m_gemms",
        "_warmup_dg_paged_mqa_logits_metadata",
        "_warmup_cute_dsl_radix_topk",
    ):
        monkeypatch.setattr(engine, attr, Mock())
    monkeypatch.setattr(decoder_warmup_module, "warmup_sampling_module", Mock())
    monkeypatch.setattr(decoder_warmup_module, "log_mem_snapshot", Mock())
    monkeypatch.setattr(decoder_warmup_module.AutoTuner, "get", Mock())
    monkeypatch.setattr(engine, "_run_mamba_hybrid_warmup", _mamba_warmup)
    monkeypatch.setattr(graphs, "warmup_and_capture", Mock())
    monkeypatch.setattr(engine._prims_ts_dense_mla_warmup, "run", Mock())
    monkeypatch.setattr(graphs, "preallocate_padding_dummies", Mock())
    monkeypatch.setattr(decoder_warmup_module, "release_guard", _fake_release_guard, raising=False)
    monkeypatch.setattr(torch, "empty", _tracking_empty)
    monkeypatch.setattr(torch.cuda, "empty_cache", _empty_cache)
    reclaimer = engine._warmup_scheduled(resource_manager, cache_manager)

    assert len(storage_refs) == 1
    assert flush_observations and flush_observations[0] == (expect_released, expect_released, True)
    if expect_released:
        assert events[:4] == [
            "guard_enter",
            "guard_exit_dropped",
            "empty_cache",
            "alloc_replacement",
        ]
        assert events.count("alloc_replacement") == 1
    else:
        assert "guard_enter" not in events
        assert "alloc_replacement" not in events
    assert metadata.workspace is not None
    assert metadata.workspace.numel() == 48
    assert metadata.workspace.untyped_storage().nbytes() == 48
    assert (reclaimer is not None) is expect_serving_reclaimer
    if reclaimer is not None:
        assert reclaimer.policy.floor_bytes == 48
    if plan_view is not None:
        assert plan_view.data_ptr() == metadata.workspace.data_ptr()
