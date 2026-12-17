# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import gc
import os
import unittest
import weakref
from ast import literal_eval
from contextlib import nullcontext
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock, call, patch

import pytest
import torch
from _torch.pyexecutor.engine_test_utils import (
    DummyModel,
    DummyModelEngine,
    _clone_tensors,
    _create_request,
    _create_request_with_tokens,
    _model_engine_with_runner,
    create_model_engine_and_kvcache,
)

import tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner as decoder_runner_module
import tensorrt_llm._torch.pyexecutor.model_engine as model_engine_module
from tensorrt_llm._torch.custom_ops.torch_custom_ops import AllReduceRunner
from tensorrt_llm._torch.distributed import ops as distributed_ops
from tensorrt_llm._torch.models.modeling_multimodal_mixin import MultimodalModelMixin
from tensorrt_llm._torch.models.modeling_multimodal_utils import _is_mm_disagg
from tensorrt_llm._torch.models.modeling_utils import DecoderModelForCausalLM
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import KeyType
from tensorrt_llm._torch.pyexecutor.engine import model_setup
from tensorrt_llm._torch.pyexecutor.engine.model_call import ModelCaller
from tensorrt_llm._torch.pyexecutor.engine.model_setup import apply_torch_compile
from tensorrt_llm._torch.pyexecutor.engine.multimodal import is_multimodal
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import DecoderRunner
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.graphs import DecoderCudaGraphs
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs import (
    DecoderInputBuffers,
    DecoderInputPreparer,
)
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner import PrefillCompiledModel
from tensorrt_llm._torch.pyexecutor.engine.runners.encoder_decoder import EncoderDecoderRunner
from tensorrt_llm._torch.pyexecutor.engine.runners.mm_encoder import MultimodalEncoderRunner
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
from tensorrt_llm._torch.pyexecutor.model_engine import ModelEngine
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManager, ResourceManagerType
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.utils import torch_compiling
from tensorrt_llm.inputs.registry import BaseMultimodalInputProcessor
from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig
from tensorrt_llm.llmapi.llm_args import MultimodalConfig, PrefillCudaGraphBackend, TorchLlmArgs
from tensorrt_llm.mapping import Mapping

if TYPE_CHECKING:
    from typing import Any

    from tensorrt_llm._torch.pyexecutor.sampler import SampleStateTensors


class DummyLegacyMultimodalIndexModel(MultimodalModelMixin, torch.nn.Module):
    class Config:
        vocab_size = 100

    config = Config()

    @property
    def mm_token_ids(self) -> torch.Tensor:
        return torch.tensor([90, 91], dtype=torch.int32)


def _prepare_kv_cache_resources(manager: KVCacheManagerV2, batch: ScheduledRequests) -> None:
    # These model-engine tests bypass the scheduler, which owns V2 allocation.
    for request in batch.context_requests:
        assert manager.prepare_context(request)
        assert manager.resize_context(
            request, request.prompt_len - request.context_current_position
        )
    for request in batch.generation_requests:
        assert manager.try_allocate_generation(request)
    manager.prepare_resources(batch)


def _install_graph_runner_stub(runner: DecoderRunner, key: KeyType | None = None) -> Mock:
    """Replace the runner's CUDA graph runner with one that never pads.

    Every lookup hits `stub.key`, or misses while it is None. A hit replays by
    recording a copy of the prepared inputs.
    """
    stub = Mock()
    stub.enabled = True
    stub.is_warmup_only = False
    stub.key = key
    stub.pad_batch.side_effect = lambda batch, *_args: nullcontext(batch)
    stub.get_graph_pool.return_value = None
    stub.needs_capture.return_value = False
    stub.maybe_get_cuda_graph.side_effect = lambda batch, **kwargs: (
        (kwargs["attn_metadata"], kwargs["spec_metadata"], stub.key)
        if stub.key is not None
        else (None, None, None)
    )
    stub.replayed_inputs = []

    def replay(
        key: KeyType,
        inputs: dict[str, Any],
        position_id_offsets: torch.Tensor | None = None,
        static_inputs_staged: int = 0,
        pre_replay_staged: bool = False,
    ) -> dict[str, torch.Tensor]:
        stub.replayed_inputs.append(_clone_tensors(inputs))
        return {"logits": torch.zeros((inputs["input_ids"].shape[0], 10), device="cuda")}

    stub.replay.side_effect = replay
    runner._graphs.cuda_graph_runner = stub
    return stub


@pytest.mark.cpu_only
@pytest.mark.parametrize("enabled", [False, True])
def test_init_from_args_forwards_vision_gpu_normalize(
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool,
) -> None:
    llm_args = SimpleNamespace(
        encode_only=False,
        mm_encoder_only=False,
        get_runtime_sizes=lambda: (1, 16, 64, 4),
        encoder_max_batch_size=None,
        encoder_max_num_tokens=None,
        multimodal_config=MultimodalConfig(vision_gpu_normalize=enabled),
        checkpoint_format="HF",
        trust_remote_code=False,
    )
    create_input_processor = Mock()
    monkeypatch.setattr(model_setup, "_configure_deep_gemm_pdl", Mock())
    monkeypatch.setattr(model_engine_module, "create_input_processor", create_input_processor)
    engine = SimpleNamespace()

    ModelEngine._init_from_args(
        engine,
        model_path="dummy",
        llm_args=llm_args,
        mapping=Mapping(),
        attn_runtime_features=None,
        dist=None,
        spec_config=None,
    )

    create_input_processor.assert_called_once_with(
        "dummy",
        tokenizer=None,
        checkpoint_format="HF",
        trust_remote_code=False,
        **({"vision_gpu_normalize": True} if enabled else {}),
    )
    assert engine.input_processor is create_input_processor.return_value


@pytest.mark.cpu_only
@pytest.mark.parametrize("failure_stage", [None, "loader", "graphs", "gc"])
def test_cleanup_releases_runner_model_before_release_gc(
    monkeypatch: pytest.MonkeyPatch,
    failure_stage: str | None,
) -> None:
    engine = object.__new__(ModelEngine)
    model = torch.nn.Linear(1, 1)
    model_ref = weakref.ref(model)
    error = RuntimeError("release failed")
    loader = Mock()
    if failure_stage == "loader":
        loader.cleanup.side_effect = [error, None]
    release_graphs = Mock(side_effect=[error, None] if failure_stage == "graphs" else None)
    engine._cleanup_done = False
    engine.model_loader = loader
    engine._runner = SimpleNamespace(_model=model, release_graphs=release_graphs)
    engine._torch_compile_backend = None
    engine._model_caller = ModelCaller(model)
    engine._mm_item_scheduler = None
    engine._lora_model = model
    engine._lora_owner = None
    engine.model = model
    engine.input_processor = None
    del model

    def collect() -> None:
        assert model_ref() is None
        if failure_stage == "gc" and release_gc.call_count == 1:
            raise error

    release_gc = Mock(side_effect=collect)
    monkeypatch.setattr(model_engine_module, "release_gc", release_gc)
    if failure_stage is not None:
        with pytest.raises(RuntimeError, match="release failed"):
            engine.cleanup()
        assert not engine._cleanup_done
        if failure_stage != "gc":
            assert model_ref() is not None
        assert engine.model_loader is (loader if failure_stage == "loader" else None)
    engine.cleanup()
    engine.cleanup()
    assert engine._cleanup_done
    assert model_ref() is None
    assert loader.cleanup.call_count == (2 if failure_stage == "loader" else 1)
    assert release_graphs.call_count == (2 if failure_stage == "graphs" else 1)
    release_graphs.assert_called_with(release_nccl_window_owners=False)
    assert release_gc.call_count == (2 if failure_stage == "gc" else 1)


class GraphOwnerTeardownTestCase(unittest.TestCase):
    def test_engine_graph_ownership_is_split(self) -> None:
        clear_blocks_graph = Mock()
        model = Mock()
        model.modules.return_value = [SimpleNamespace(clear_blocks_cuda_graph=clear_blocks_graph)]
        backend = Mock()
        cuda_runner = Mock()
        breakable_runner = Mock()
        decoder_runner = object.__new__(DecoderRunner)
        decoder_runner._host_uploader = None
        decoder_runner._graphs = object.__new__(DecoderCudaGraphs)
        decoder_runner._graphs.cuda_graph_runner = cuda_runner
        decoder_runner._graphs.breakable_cuda_graph_runner = breakable_runner
        engine = SimpleNamespace(
            model=model,
            _torch_compile_backend=backend,
            _runner=decoder_runner,
        )

        ModelEngine._release_cuda_graphs(engine, release_nccl_window_owners=False)

        clear_blocks_graph.assert_not_called()
        backend.clear_piecewise_cuda_graphs.assert_called_once_with(
            release_nccl_window_owners=False
        )
        for runner in (cuda_runner, breakable_runner):
            runner.clear.assert_called_once_with(release_nccl_window_owners=False)

        ModelEngine._release_model_owned_cuda_graphs(engine, release_nccl_window_owners=False)

        clear_blocks_graph.assert_called_once_with(release_nccl_window_owners=False)

    def test_executor_release_clears_model_owned_graphs_first(self) -> None:
        for release_model_owned_graphs in (True, False):
            with self.subTest(release_model_owned_graphs=release_model_owned_graphs):
                engine = Mock()

                ModelEngine.release_executor_resources(
                    engine, release_model_owned_graphs=release_model_owned_graphs
                )

                expected = [call._release_cuda_graphs()]
                if release_model_owned_graphs:
                    expected.insert(0, call._release_model_owned_cuda_graphs())
                self.assertEqual(engine.method_calls, expected)

    @pytest.mark.cpu_only
    def test_teardown_releases_dflash_dsv41_peft_and_preserves_reusable_spec_managers(self) -> None:
        from tensorrt_llm._torch.models.deepseekv41_decoder_graph import PassGraphPool, _PassGraph
        from tensorrt_llm._torch.models.modeling_deepseekv41 import DeepseekV41Model
        from tensorrt_llm._torch.pyexecutor.resource_manager import PeftCacheManager
        from tensorrt_llm._torch.speculative.dflash import DFlashWorker
        from tensorrt_llm._torch.speculative.eagle3 import (
            Eagle3OneModelDynamicTreeResourceManager,
            Eagle3ResourceManager,
        )
        from tensorrt_llm._torch.speculative.mtp import MTPHiddenStatesManager

        # 1. DFlashWorker.release_ctx_buffers clears both paged and dense arenas and resets init flag.
        worker = object.__new__(DFlashWorker)
        worker._ctx_buf_inited = True
        worker._ctx_kv_manager = object()
        worker._ctx_kv_buf = torch.empty(8)
        worker._ctx_k_buf = torch.empty(8)
        worker._ctx_v_buf = torch.empty(8)
        worker._ctx_kv_ptrs = torch.empty(2)
        worker._ctx_page_table = torch.empty(2)
        worker._ctx_kv_indptr = torch.empty(2)
        worker._ctx_kv_last_page_len = torch.empty(2)
        worker._ctx_block_tables = torch.empty(2)
        worker._ctx_block_tables_read = torch.empty(2)
        worker._ctx_block_counts = torch.empty(2)
        worker.release_ctx_buffers()
        self.assertFalse(worker._ctx_buf_inited)
        for attr in (
            "_ctx_kv_manager",
            "_ctx_kv_buf",
            "_ctx_k_buf",
            "_ctx_v_buf",
            "_ctx_kv_ptrs",
            "_ctx_page_table",
            "_ctx_kv_indptr",
            "_ctx_kv_last_page_len",
            "_ctx_block_tables",
            "_ctx_block_tables_read",
            "_ctx_block_counts",
        ):
            self.assertIsNone(getattr(worker, attr))

        # 2. DeepseekV41Model.clear_blocks_cuda_graph resets encoder/decoder pass graphs and releases pool.
        released_owners: list[object] = []
        abandoned_owners: list[object] = []
        pool = PassGraphPool()
        pool._handle = (9, 1)
        pool._holders = 2
        enc_graph = object.__new__(_PassGraph)
        dec_graph = object.__new__(_PassGraph)
        for g in (enc_graph, dec_graph):
            g._pool_source = pool
            g._pool = (9, 1)
            g._graphs = {64: SimpleNamespace(graph=Mock())}
            g._inputs = (torch.empty(2),)
            g._row_ids = torch.empty(2)
            g._live_rows = torch.empty(1)
        dsv41 = object.__new__(DeepseekV41Model)
        dsv41._encoder_pass_graph = enc_graph
        dsv41._decoder_pass_graph = dec_graph
        with patch(
            "tensorrt_llm._torch.nccl_window_graph.release_nccl_window_graph_owner",
            side_effect=released_owners.append,
        ):
            dsv41.clear_blocks_cuda_graph(release_nccl_window_owners=True)
        self.assertEqual(released_owners, [(9, 1)])
        self.assertIsNone(pool._handle)
        self.assertEqual(pool._holders, 0)
        for g in (enc_graph, dec_graph):
            self.assertEqual(g._graphs, {})
            self.assertIsNone(g._inputs)
            self.assertIsNone(g._pool)

        # Sticky abandonment: if one holder abandons while another still holds the pool,
        # the final normal release must abandon rather than collectively release the owner.
        from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_103__dep2.prefill_graphs import (
            PassGraphPool as Dep2PassGraphPool,
        )

        for pool_cls, handle in ((PassGraphPool, (9, 2)), (Dep2PassGraphPool, (9, 3))):
            released_owners.clear()
            abandoned_owners.clear()
            shared_pool = pool_cls()
            shared_pool._handle = handle
            shared_pool._holders = 2
            with (
                patch(
                    "tensorrt_llm._torch.nccl_window_graph.release_nccl_window_graph_owner",
                    side_effect=released_owners.append,
                ),
                patch(
                    "tensorrt_llm._torch.nccl_window_graph.abandon_nccl_window_graph_owner",
                    side_effect=abandoned_owners.append,
                ),
            ):
                shared_pool.release(
                    release_nccl_window_owners=False, abandon_nccl_window_owners=True
                )
                self.assertEqual(released_owners, [])
                self.assertEqual(abandoned_owners, [])
                shared_pool.release(release_nccl_window_owners=True)
            self.assertEqual(released_owners, [])
            self.assertEqual(abandoned_owners, [handle])
            self.assertFalse(shared_pool._abandoned)

        # 3. PeftCacheManager drops C++ handles on shutdown; cross-phase spec managers stay reusable.
        peft = object.__new__(PeftCacheManager)
        peft.impl = object()
        peft._batch_peft_table = {1: []}
        lora_mgr = SimpleNamespace(_cpp_peft_cache_manager=peft.impl)
        peft._lora_manager = lora_mgr
        peft.shutdown()
        self.assertIsNone(peft.impl)
        self.assertIsNone(peft._lora_manager)
        self.assertIsNone(peft._batch_peft_table)
        self.assertIsNone(lora_mgr._cpp_peft_cache_manager)

        e3_hidden = torch.empty(4)
        e3_indices = torch.empty(4)
        e3 = object.__new__(Eagle3ResourceManager)
        e3.sa_manager = Mock()
        e3.hidden_states = e3_hidden
        e3.batch_indices_cuda = e3_indices
        e3.shutdown()
        e3.sa_manager.shutdown.assert_called_once_with()
        self.assertIs(e3.hidden_states, e3_hidden)
        self.assertIs(e3.batch_indices_cuda, e3_indices)

        e3_tree_hidden = torch.empty(4)
        e3_tree_indices = torch.empty(4)
        e3_tree_mgr = object()
        e3_tree = object.__new__(Eagle3OneModelDynamicTreeResourceManager)
        e3_tree.hidden_states = e3_tree_hidden
        e3_tree.batch_indices_cuda = e3_tree_indices
        e3_tree.spec_tree_manager = e3_tree_mgr
        e3_tree.shutdown()
        self.assertIs(e3_tree.hidden_states, e3_tree_hidden)
        self.assertIs(e3_tree.batch_indices_cuda, e3_tree_indices)
        self.assertIs(e3_tree.spec_tree_manager, e3_tree_mgr)

        mtp_pool = torch.empty(4)
        mtp = object.__new__(MTPHiddenStatesManager)
        mtp.slot_manager = Mock()
        mtp.sa_manager = Mock()
        mtp.mtp_past_hidden_states_pool = mtp_pool
        mtp.shutdown()
        mtp.slot_manager.shutdown.assert_called_once_with()
        mtp.sa_manager.shutdown.assert_called_once_with()
        self.assertIs(mtp.mtp_past_hidden_states_pool, mtp_pool)


class DecoderForwardTestCase(unittest.TestCase):
    def _make_engine(
        self,
        model: DummyModel | None = None,
    ) -> tuple[ModelEngine, KVCacheManagerV2, ResourceManager, Mock]:
        (engine, kv_cache_manager) = self.enterContext(create_model_engine_and_kvcache(model=model))
        resource_manager = ResourceManager({ResourceManagerType.KV_CACHE_MANAGER: kv_cache_manager})
        graph_runner = _install_graph_runner_stub(engine._runner)
        return engine, kv_cache_manager, resource_manager, graph_runner

    @staticmethod
    def _forward(
        engine: ModelEngine,
        kv_cache_manager: KVCacheManagerV2,
        resource_manager: ResourceManager,
        batch: ScheduledRequests,
        new_tensors_device: SampleStateTensors | None = None,
    ) -> dict[str, torch.Tensor | int]:
        _prepare_kv_cache_resources(kv_cache_manager, batch)
        return engine.forward(batch, resource_manager, new_tensors_device)

    @staticmethod
    def _request(tokens: list[int], req_id: int, seq_slot: int) -> LlmRequest:
        request = _create_request_with_tokens(tokens, req_id)
        request.py_seq_slot = seq_slot
        return request

    def _prefill(
        self,
        engine: ModelEngine,
        kv_cache_manager: KVCacheManagerV2,
        resource_manager: ResourceManager,
        *requests: LlmRequest,
    ) -> None:
        batch = ScheduledRequests()
        batch.context_requests_last_chunk = list(requests)
        self._forward(engine, kv_cache_manager, resource_manager, batch)

    def _prefill_all_but_last_token(
        self,
        engine: ModelEngine,
        kv_cache_manager: KVCacheManagerV2,
        resource_manager: ResourceManager,
        request: LlmRequest,
    ) -> None:
        """Leave `request` with a final one-token context chunk."""
        batch = ScheduledRequests()
        batch.context_requests_chunking = [request]
        _prepare_kv_cache_resources(kv_cache_manager, batch)
        # Like the scheduler, narrow the chunk after V2 spans it to the prompt end.
        request.context_chunk_size = request.py_prompt_len - 1
        engine.forward(batch, resource_manager)
        request.move_to_next_context_chunk()
        request.context_chunk_size = 1

    def _final_context_and_generation(
        self,
        engine: ModelEngine,
        kv_cache_manager: KVCacheManagerV2,
        resource_manager: ResourceManager,
    ) -> tuple[LlmRequest, LlmRequest, ScheduledRequests]:
        context = self._request([11, 22, 33, 44], 1, seq_slot=0)
        generation = self._request([50, 51, 52, 53, 54], 2, seq_slot=1)
        self._prefill_all_but_last_token(engine, kv_cache_manager, resource_manager, context)
        self._prefill(engine, kv_cache_manager, resource_manager, generation)
        generation.add_new_token(60, 0)
        batch = ScheduledRequests()
        batch.context_requests_last_chunk = [context]
        batch.generation_requests = [generation]
        return context, generation, batch

    def test_forward_commits_candidate_only_on_graph_hit(self) -> None:
        engine, kv_cache_manager, resource_manager, graph_runner = self._make_engine()
        context, generation, batch = self._final_context_and_generation(
            engine, kv_cache_manager, resource_manager
        )
        num_model_calls = len(engine.model.recorded_kwargs)
        graph_runner.key = KeyType(batch_size=2, draft_len=0)

        outputs = self._forward(engine, kv_cache_manager, resource_manager, batch)

        lookup = graph_runner.maybe_get_cuda_graph.call_args
        self.assertIsNot(lookup.args[0], batch)
        self.assertEqual(lookup.args[0].generation_requests, [context, generation])
        self.assertEqual(
            lookup.kwargs["promoted_context_request_ids"], frozenset({context.py_request_id})
        )
        graph_runner.replay.assert_called_once()
        self.assertEqual(graph_runner.replay.call_args.args[0], graph_runner.key)
        replayed = graph_runner.replayed_inputs[0]
        self.assertEqual(replayed["input_ids"].tolist(), [44, 60])
        self.assertEqual(replayed["position_ids"].flatten().tolist(), [3, 5])
        self.assertEqual(len(engine.model.recorded_kwargs), num_model_calls)
        self.assertEqual(set(outputs), {"logits", "runtime_draft_len"})
        self.assertEqual(engine.attn_metadata.num_contexts, 0)
        self.assertEqual(engine.iter_states["num_ctx_requests"], 1)
        self.assertEqual(engine.iter_states["num_ctx_tokens"], 1)
        self.assertEqual(engine.iter_states["num_generation_tokens"], 1)

    def test_forward_graph_miss_uses_semantic_eager_batch(self) -> None:
        engine, kv_cache_manager, resource_manager, graph_runner = self._make_engine()
        context, generation, batch = self._final_context_and_generation(
            engine, kv_cache_manager, resource_manager
        )

        self._forward(engine, kv_cache_manager, resource_manager, batch)

        lookup = graph_runner.maybe_get_cuda_graph.call_args
        self.assertEqual(lookup.args[0].generation_requests, [context, generation])
        graph_runner.replay.assert_not_called()
        model_kwargs = engine.model.recorded_kwargs[-1]
        self.assertEqual(model_kwargs["input_ids"].tolist(), [44, 60])
        self.assertEqual(model_kwargs["position_ids"].flatten().tolist(), [3, 5])
        self.assertEqual(engine.attn_metadata.num_contexts, 1)

    def test_forward_allows_guided_context_logits_on_graph_hit(self) -> None:
        engine, kv_cache_manager, resource_manager, graph_runner = self._make_engine()
        assert isinstance(engine._runner, DecoderRunner)
        engine._runner.guided_decoder = Mock()
        context = self._request([11, 22, 33, 44], 1, seq_slot=0)
        self._prefill_all_but_last_token(engine, kv_cache_manager, resource_manager, context)
        context.py_return_context_logits = True
        batch = ScheduledRequests()
        batch.context_requests_last_chunk = [context]
        graph_runner.key = KeyType(batch_size=1, draft_len=0)

        self._forward(engine, kv_cache_manager, resource_manager, batch)

        lookup = graph_runner.maybe_get_cuda_graph.call_args
        self.assertEqual(lookup.args[0].generation_requests, [context])
        self.assertEqual(
            lookup.kwargs["promoted_context_request_ids"], frozenset({context.py_request_id})
        )
        graph_runner.replay.assert_called_once()
        self.assertEqual(graph_runner.replayed_inputs[0]["input_ids"].tolist(), [44])

    def test_promoted_context_uses_prompt_token_during_overlap(self) -> None:
        engine, kv_cache_manager, resource_manager, graph_runner = self._make_engine()
        context = self._request([11, 22, 33, 44], 1, seq_slot=0)
        generation = self._request([50, 51, 52, 53, 54], 2, seq_slot=1)
        self._prefill_all_but_last_token(engine, kv_cache_manager, resource_manager, context)
        self._prefill(engine, kv_cache_manager, resource_manager, generation)
        # The chunked prefill stands in for a reused prefix, so the promoted
        # row is the context's first forward and latches its cached tokens.
        context._cached_tokens_set = False
        # A promoted context row must ignore any stale overlap slot.
        context.py_batch_idx = 3
        context.py_num_compressed_tokens = 1
        generation.py_batch_idx = 1
        new_tokens = torch.zeros((1, 4, 1), dtype=torch.int32, device="cuda")
        new_tokens[0, 0, 0] = 999
        new_tokens[0, 1, 0] = 777
        batch = ScheduledRequests()
        batch.context_requests_last_chunk = [context]
        batch.generation_requests = [generation]
        graph_runner.key = KeyType(batch_size=2, draft_len=0)

        self._forward(
            engine,
            kv_cache_manager,
            resource_manager,
            batch,
            SimpleNamespace(new_tokens=new_tokens),
        )

        replayed = graph_runner.replayed_inputs[0]
        self.assertEqual(replayed["input_ids"].tolist(), [44, 777])
        self.assertEqual(replayed["position_ids"].flatten().tolist(), [3, 5])
        attn_metadata = engine.attn_metadata
        self.assertEqual(attn_metadata.num_contexts, 0)
        self.assertEqual(attn_metadata.kv_cache_params.num_cached_tokens_per_seq, [2, 5])
        self.assertEqual(context.cached_tokens, 3)

    def test_steady_overlap_generation_advances_positions(self) -> None:
        engine, kv_cache_manager, resource_manager, _ = self._make_engine()
        requests = [
            self._request([10, 11, 12, 13], 1, seq_slot=0),
            self._request([20, 21, 22, 23, 24, 25], 2, seq_slot=1),
        ]
        self._prefill(engine, kv_cache_manager, resource_manager, *requests)
        for batch_idx, request in enumerate(requests):
            request.py_batch_idx = batch_idx
        batch = ScheduledRequests()
        batch.generation_requests = requests
        steps = ((100, 200), (101, 201), (102, 202))

        for step, tokens in enumerate(steps):
            new_tokens = torch.tensor(tokens, dtype=torch.int32, device="cuda").view(1, 2, 1)
            self._forward(
                engine,
                kv_cache_manager,
                resource_manager,
                batch,
                SimpleNamespace(new_tokens=new_tokens),
            )
            model_kwargs = engine.model.recorded_kwargs[-1]
            with self.subTest(step=step):
                self.assertEqual(model_kwargs["input_ids"].tolist(), list(tokens))
                self.assertEqual(
                    model_kwargs["position_ids"].flatten().tolist(), [4 + step, 6 + step]
                )
            # The sampler appends the previous step's token after the next
            # step has been scheduled.
            for request, token in zip(requests, tokens):
                request.add_new_token(token, 0)

    def test_forward_callback_observes_eager_and_replay_execution(self) -> None:
        for graph_hit in (False, True):
            with self.subTest(graph_hit=graph_hit):
                engine, manager, resources, graphs = self._make_engine()
                request = self._request([11, 22, 33], 1, 0)
                self._prefill(engine, manager, resources, request)
                request.add_new_token(44, 0)
                batch = ScheduledRequests()
                batch.generation_requests = [request]
                graphs.key = KeyType(batch_size=1, draft_len=0) if graph_hit else None
                observed = []

                def after_forward() -> None:
                    inputs = (
                        graphs.replayed_inputs[-1]
                        if graph_hit
                        else engine.model.recorded_kwargs[-1]
                    )
                    observed.append(inputs["input_ids"].tolist())

                engine.register_forward_pass_callable(after_forward)
                self._forward(engine, manager, resources, batch)
                self.assertEqual(observed, [[44]])
                self.assertEqual(graphs.replay.call_count, int(graph_hit))

    def _make_mrope_engine(self) -> tuple[ModelEngine, KVCacheManagerV2, ResourceManager, Mock]:
        return self._make_engine(DummyModel(torch.half, rope_scaling={"type": "mrope"}))

    def _mrope_generation(
        self,
        engine: ModelEngine,
        kv_cache_manager: KVCacheManagerV2,
        resource_manager: ResourceManager,
        num_tokens: int,
        req_id: int,
        seq_slot: int,
        delta: int | None,
    ) -> LlmRequest:
        """A generation request at position `num_tokens - 1`.

        It carries an MRoPE delta when `delta` is not None, and no
        multimodal data at all otherwise (a text-only prompt).
        """
        request = self._request(list(range(1, num_tokens)), req_id, seq_slot)
        self._prefill(engine, kv_cache_manager, resource_manager, request)
        request.add_new_token(num_tokens, 0)
        if delta is None:
            request.py_multimodal_data = {}
        else:
            request.py_multimodal_data = {
                "mrope_config": {
                    "mrope_position_deltas": torch.tensor([[delta]], dtype=torch.int32)
                },
            }
        return request

    def _forward_generation(
        self,
        engine: ModelEngine,
        kv_cache_manager: KVCacheManagerV2,
        resource_manager: ResourceManager,
        requests: list[LlmRequest],
    ) -> dict[str, Any]:
        batch = ScheduledRequests()
        batch.generation_requests = requests
        self._forward(engine, kv_cache_manager, resource_manager, batch)
        return engine.model.recorded_kwargs[-1]

    def test_mrope_generation_with_partial_segments(self) -> None:
        """A real multimodal span next to a padding dummy without MRoPE data."""
        engine, kv_cache_manager, resource_manager, _ = self._make_mrope_engine()
        multimodal = self._mrope_generation(engine, kv_cache_manager, resource_manager, 4, 1, 0, 10)
        multimodal.py_multimodal_data["multimodal_embedding"] = torch.ones(
            (1, 1), dtype=torch.float16
        )
        # A generation-only admission has no batch slot yet, which is when
        # the context-phase payload is stripped.
        multimodal.py_batch_idx = None
        dummy = self._mrope_generation(engine, kv_cache_manager, resource_manager, 6, 2, 1, None)
        dummy.is_cuda_graph_dummy = True

        model_kwargs = self._forward_generation(
            engine, kv_cache_manager, resource_manager, [multimodal, dummy]
        )

        expected = torch.tensor([[[13, 5]]] * 3, dtype=torch.int32, device="cuda")
        torch.testing.assert_close(model_kwargs["position_ids"], expected, atol=0, rtol=0)
        # The model has no delta cache, so seeding only marks the slot.
        self.assertEqual(multimodal.py_mrope_delta_cache_slot, 0)
        self.assertNotIn("mrope_delta_write_seq_slots", model_kwargs)
        # Read slots are dense w.r.t. the generation batch: the padded dummy
        # has no MRoPE metadata, so it resolves to the reserved zero slot
        # (max_num_tokens * pp_size) rather than being dropped, which would
        # shift every later request onto another request's delta.
        self.assertEqual(
            model_kwargs["mrope_delta_read_seq_slots"].cpu().tolist(), [0, engine.max_num_tokens]
        )
        self.assertNotIn("multimodal_embedding", multimodal.py_multimodal_data)

    def test_mrope_mixed_text_only_keeps_deltas_dense(self) -> None:
        """A text-only request between two multimodal ones must not compact the
        MRoPE delta read slots.

        The attention kernel indexes `mrope_position_deltas` by generation batch
        index, so a list that skips the text-only request would hand request 2's
        delta to the text-only request and read out of bounds for request 2.
        """
        engine, kv_cache_manager, resource_manager, _ = self._make_mrope_engine()
        # (num_tokens, req_id, seq_slot, delta); the middle one is text-only.
        requests = [
            self._mrope_generation(engine, kv_cache_manager, resource_manager, *args)
            for args in ((4, 1, 0, 10), (5, 2, 1, None), (6, 3, 2, 20))
        ]

        model_kwargs = self._forward_generation(
            engine, kv_cache_manager, resource_manager, requests
        )

        # One entry per generation request, in batch order; the reserved zero
        # slot stands in for the text-only request's zero delta.
        self.assertEqual(
            model_kwargs["mrope_delta_read_seq_slots"].cpu().tolist(), [0, engine.max_num_tokens, 2]
        )
        # Only the two multimodal requests are seeded, which only marks their slots.
        self.assertEqual(
            [getattr(request, "py_mrope_delta_cache_slot", None) for request in requests],
            [0, None, 2],
        )
        self.assertNotIn("mrope_delta_write_seq_slots", model_kwargs)
        # The position is num_tokens - 1, offset by the request's delta; the
        # text-only request keeps the plain scalar position on all 3 axes.
        expected = torch.tensor([[[13, 4, 25]]] * 3, dtype=torch.int32, device="cuda")
        torch.testing.assert_close(model_kwargs["position_ids"], expected, atol=0, rtol=0)

    def test_mrope_all_text_only_drops_deltas(self) -> None:
        """A generation batch with no MRoPE metadata at all emits no delta
        tensors, so the steady-state generation fast path stays reachable."""
        engine, kv_cache_manager, resource_manager, _ = self._make_mrope_engine()
        requests = [
            self._mrope_generation(engine, kv_cache_manager, resource_manager, 4, 1, 0, None),
            self._mrope_generation(engine, kv_cache_manager, resource_manager, 6, 2, 1, None),
        ]

        model_kwargs = self._forward_generation(
            engine, kv_cache_manager, resource_manager, requests
        )

        # An all-zero delta vector is identical to passing no deltas at all.
        self.assertNotIn("mrope_delta_read_seq_slots", model_kwargs)
        self.assertNotIn("mrope_delta_write_seq_slots", model_kwargs)
        # MRoPE models keep the (3,1,N) layout even with no mrope work.
        expected = torch.tensor([[[3, 5]]] * 3, dtype=torch.int32, device="cuda")
        torch.testing.assert_close(model_kwargs["position_ids"], expected, atol=0, rtol=0)

    def test_promoted_mrope_context_uses_decode_state_contract(self) -> None:
        engine, kv_cache_manager, resource_manager, graph_runner = self._make_mrope_engine()
        engine.model.config.vocab_size = 100
        context = self._request([11, 22, 33, 44], 1, seq_slot=0)
        self._prefill_all_but_last_token(engine, kv_cache_manager, resource_manager, context)
        mrope_delta = torch.tensor([[10]], dtype=torch.int32)
        context.py_mrope_position_delta = mrope_delta
        context.py_mrope_delta_cache_slot = context.py_seq_slot
        context.py_multimodal_data = {
            "mrope_config": {
                "mrope_position_deltas": mrope_delta,
            },
            "multimodal_embedding": torch.ones((1, 1), dtype=torch.float16),
        }
        batch = ScheduledRequests()
        batch.context_requests_last_chunk = [context]
        graph_runner.key = KeyType(batch_size=1, draft_len=0)

        self._forward(engine, kv_cache_manager, resource_manager, batch)

        self.assertEqual(
            graph_runner.maybe_get_cuda_graph.call_args.kwargs["promoted_context_request_ids"],
            frozenset({context.py_request_id}),
        )
        replayed = graph_runner.replayed_inputs[0]
        self.assertEqual(replayed["input_ids"].tolist(), [44])
        expected_positions = torch.full((3, 1, 1), 13, dtype=torch.int32, device="cuda")
        torch.testing.assert_close(replayed["position_ids"], expected_positions, atol=0, rtol=0)
        self.assertEqual(replayed["mrope_delta_read_seq_slots"].cpu().tolist(), [0])
        self.assertNotIn("mrope_delta_write_seq_slots", replayed)
        attn_metadata = engine.attn_metadata
        self.assertEqual(attn_metadata.kv_cache_params.num_cached_tokens_per_seq, [3])
        self.assertEqual(attn_metadata.num_contexts, 0)


@pytest.mark.cpu_only
def test_model_engine_rejects_encode_only() -> None:
    with pytest.raises(ValueError, match="EncoderExecutor"):
        ModelEngine(
            model_path="dummy",
            llm_args=SimpleNamespace(encode_only=True),
            mapping=Mapping(),
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize("backend", ["piecewise", "breakable"])
def test_model_engine_resolves_multimodal_prefill_graphs_before_validation(
    monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    model = DummyLegacyMultimodalIndexModel()
    model.model_config = SimpleNamespace(is_generation=True, extra_attrs={})
    llm_args = TorchLlmArgs(model="dummy", prefill_cuda_graph_backend=backend)
    monkeypatch.setattr(model_setup, "_configure_deep_gemm_pdl", Mock())
    monkeypatch.setattr(
        model_engine_module,
        "create_input_processor",
        Mock(return_value=Mock(spec=BaseMultimodalInputProcessor)),
    )
    monkeypatch.setattr(
        ModelEngine,
        "_init_from_model",
        Mock(side_effect=RuntimeError("model configuration resolved")),
    )
    monkeypatch.setattr(ModelEngine, "__del__", lambda self: None)
    engine = ModelEngine.__new__(ModelEngine)
    rejects_breakable = backend == "breakable"
    expected_error = ValueError if rejects_breakable else RuntimeError
    message = "multimodal models" if rejects_breakable else "model configuration resolved"
    with pytest.raises(expected_error, match=message):
        ModelEngine.__init__(
            engine, model_path="dummy", llm_args=llm_args, mapping=Mapping(), model=model
        )

    assert engine.llm_args.prefill_cuda_graph_backend == PrefillCudaGraphBackend(backend)


class _BreakableTextDecoder(DecoderModelForCausalLM):
    def prepare_breakable_cuda_graph_replay(self, inputs: dict) -> None:
        pass


class _BreakableMultimodalOwner(MultimodalModelMixin, torch.nn.Module):
    """A wrapper that exposes its decoder through ``language_model`` only."""

    def __init__(self, decoder: DecoderModelForCausalLM, disable_mm_encoder: bool) -> None:
        torch.nn.Module.__init__(self)
        self.model_config = SimpleNamespace(disable_mm_encoder=disable_mm_encoder, extra_attrs={})
        # The encoder rule of the models that honor the flag (e.g. Qwen3-VL).
        self.mm_encoder = None if _is_mm_disagg() or disable_mm_encoder else torch.nn.Identity()
        self._decoder = decoder

    @property
    def language_model(self) -> DecoderModelForCausalLM:
        return self._decoder


class _VerifiedBreakableMultimodalOwner(_BreakableMultimodalOwner):
    supports_multimodal_breakable_cuda_graph = True


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("deployment", "verified", "pp_size", "expected"),
    [
        # A local encoder or an E/P embedding handoff stages the fused embeddings.
        ("encoder", True, 1, "staged"),
        ("encoder", False, 1, "_BreakableMultimodalOwner"),
        ("encoder", True, 2, "single pipeline stage"),
        ("handoff", True, 1, "staged"),
        ("handoff", False, 1, "_BreakableMultimodalOwner"),
        # disable_mm_encoder without an encoder keeps the text body, with or without E/P.
        ("text_only", False, 1, "text"),
        ("text_only", False, 2, "text"),
        ("text_only_handoff", False, 1, "text"),
        ("text_only_rotary", False, 1, "text"),
        ("text_only_v2", False, 1, "text"),
        # A text-only V2 target sets the flag on its own config; the arguments keep the user's.
        ("text_only_v2_built", False, 1, "text"),
        ("text_only_with_projection", True, 1, "staged"),
        # Without an `llm` decoder that path does not apply; the opted-in wrapper stages.
        ("text_only_language_model", True, 1, "staged"),
    ],
)
def test_breakable_multimodal_gate_and_runner_agree(
    monkeypatch: pytest.MonkeyPatch, deployment: str, verified: bool, pp_size: int, expected: str
) -> None:
    monkeypatch.setenv(
        "TLLM_MULTIMODAL_DISAGGREGATED", "1" if deployment.endswith("handoff") else "0"
    )
    decoder = object.__new__(_BreakableTextDecoder)
    torch.nn.Module.__init__(decoder)
    decoder.model = torch.nn.Identity()
    disable_mm_encoder = deployment.startswith("text_only")
    owner_cls = _VerifiedBreakableMultimodalOwner if verified else _BreakableMultimodalOwner
    owner = owner_cls(decoder, disable_mm_encoder)
    assert (owner.mm_encoder is None) == (deployment != "encoder")
    if disable_mm_encoder and deployment != "text_only_language_model":
        owner.llm = decoder
    if deployment == "text_only_rotary":
        from tensorrt_llm._torch.attention.rotary_embedding import MRotaryEmbedding

        owner.rotary_emb = MRotaryEmbedding.__new__(MRotaryEmbedding)
        torch.nn.Module.__init__(owner.rotary_emb)
    elif deployment.startswith("text_only_v2"):
        owner.model_config.modeling_v2_target = type(owner)
        owner.mm_encoders = torch.nn.ModuleDict()
    elif deployment == "text_only_with_projection":
        owner.embed_vision = torch.nn.Linear(1, 1)
    engine = object.__new__(ModelEngine)
    engine.model = owner
    engine.input_processor = Mock(spec=BaseMultimodalInputProcessor)
    engine.mapping = SimpleNamespace(pp_size=pp_size)
    engine.llm_args = SimpleNamespace(
        prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE,
        disable_mm_encoder=disable_mm_encoder and deployment != "text_only_v2_built",
    )
    if expected not in ("staged", "text"):
        with pytest.raises(ValueError, match=expected):
            engine._validate_breakable_cuda_graph_compatibility()
        return
    engine._validate_breakable_cuda_graph_compatibility()

    monkeypatch.setattr(
        decoder_runner_module, "BreakableCUDAGraphRunner", lambda *args: SimpleNamespace(args=args)
    )
    from _torch.helpers import make_breakable_prefill_runner

    layer_model, prepare_replay, prepare_inputs, agree_replay, input_buffers = (
        make_breakable_prefill_runner(owner, 4).args
    )
    assert layer_model is decoder.model
    assert prepare_replay == decoder.prepare_breakable_cuda_graph_replay
    assert agree_replay is None
    if expected == "staged":
        assert prepare_inputs == owner.prepare_breakable_cuda_graph_inputs
        assert input_buffers == owner.breakable_cuda_graph_input_buffers
    else:
        assert prepare_inputs is None and input_buffers is None


@pytest.mark.cpu_only
@pytest.mark.parametrize("registry", [None, "attn_layers", "mamba2_layers"])
def test_breakable_multimodal_rejects_encoder_layers_in_the_registry(registry: str | None) -> None:
    """Breakable prefill graphs run every registered layer with the decoder's metadata, so an
    encoder layer in any layer registry must fail at startup, and the error names it."""
    from _torch.helpers import check_breakable_prefill_startup

    from tensorrt_llm._torch.attention.attention import Attention
    from tensorrt_llm._torch.model_config import ModelConfig

    config = ModelConfig(skip_create_weights_in_init=True)

    def attention(**kwargs) -> Attention:
        return Attention(
            hidden_size=8,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=8,
            bias=False,
            layer_idx=0,
            dtype=torch.bfloat16,
            config=config,
            **kwargs,
        )

    decoder = object.__new__(_BreakableTextDecoder)
    torch.nn.Module.__init__(decoder)
    backend = Mock(**{"support_fused_qkv.return_value": True})
    with patch("tensorrt_llm._torch.attention.attention.create_attention", return_value=backend):
        decoder.model = attention()
        # The "attn_layers" case is an encoder tower that forgot register_to_config=False.
        encoder = attention(register_to_config=registry == "attn_layers")
    if registry == "mamba2_layers":
        config.extra_attrs[registry] = {"0": weakref.ref(encoder)}
    owner = _VerifiedBreakableMultimodalOwner(decoder, disable_mm_encoder=False)
    owner.mm_encoder = encoder
    owner.model_config = config

    if registry is None:
        check_breakable_prefill_startup(owner)
        return
    key = "0_0" if registry == "attn_layers" else "0"
    with pytest.raises(
        ValueError, match=rf"extra_attrs\['{registry}'\].*'{key}' \(mm_encoder, Attention\)"
    ):
        check_breakable_prefill_startup(owner)


class ModelEngineTestCase(unittest.TestCase):
    def test_breakable_allows_text_decoder_with_multimodal_processor(self) -> None:
        engine = object.__new__(ModelEngine)
        engine.model = Mock(spec=DecoderModelForCausalLM)
        engine.input_processor = Mock(spec=BaseMultimodalInputProcessor)
        engine.llm_args = SimpleNamespace(
            prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE, disable_mm_encoder=False
        )

        self.assertTrue(is_multimodal(engine.model, engine.input_processor))
        engine._validate_breakable_cuda_graph_compatibility()

    def test_breakable_allows_multimodal_wrapper_in_text_only_mode(self) -> None:
        engine = object.__new__(ModelEngine)
        engine.model = DummyLegacyMultimodalIndexModel()
        engine.model.llm = Mock(spec=DecoderModelForCausalLM)
        engine.model.mm_encoder = None
        # The model loader copies the setting into the model's config, which the check reads.
        engine.model.model_config = SimpleNamespace(disable_mm_encoder=True, extra_attrs={})
        engine.input_processor = Mock(spec=BaseMultimodalInputProcessor)
        engine.llm_args = SimpleNamespace(
            prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE, disable_mm_encoder=True
        )

        self.assertTrue(is_multimodal(engine.model, engine.input_processor))
        engine._validate_breakable_cuda_graph_compatibility()

    def test_breakable_with_local_image_encoder_requires_wrapper_opt_in(self) -> None:
        engine = object.__new__(ModelEngine)
        engine.model = torch.nn.Module()
        engine.model.llm = Mock(spec=DecoderModelForCausalLM)
        engine.model.mm_encoder = torch.nn.Identity()
        engine.input_processor = Mock(spec=BaseMultimodalInputProcessor)
        engine.llm_args = SimpleNamespace(
            prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE, disable_mm_encoder=False
        )

        with self.assertRaisesRegex(ValueError, "multimodal models"):
            engine._validate_breakable_cuda_graph_compatibility()
        engine.model.supports_prefill_cuda_graph = True
        engine._validate_breakable_cuda_graph_compatibility()

    def test_restore_after_refit_never_touches_the_kv_cache(self) -> None:
        """The re-wrap hook must not run the warm-up KV-cache cleanup.

        ``warmup_with_kv_cache_cleanup`` ends with
        ``check_invalid_values_in_kv_cache(fill_with_zero=True)``, which
        zero-fills every attention KV pool whether or not it found a NaN. That
        is right after a capture warm-up that ran forwards on placeholder
        inputs; restore never runs a forward, and under an in-flight weight
        update the zero-fill would wipe the KV of the requests kept across the
        refit. So the fully decorated hook must never even look up the KV cache
        manager -- with torch.compile on or off.
        """
        # Finalize earlier engines before observing this hook's GC calls.
        gc.collect()
        for compile_enabled in (True, False):
            with self.subTest(compile_enabled=compile_enabled):
                resource_manager = Mock()
                model = Mock()
                model_engine = SimpleNamespace(
                    model=model,
                    warmup_scope=nullcontext,
                    _torch_compile_backend=Mock() if compile_enabled else None,
                    llm_args=SimpleNamespace(
                        torch_compile_config=SimpleNamespace(enable_fullgraph=False)
                    ),
                )
                with (
                    patch("gc.collect") as collect,
                    patch("torch.compiler.reset") as reset,
                    patch(
                        "tensorrt_llm._torch.pyexecutor.model_engine.apply_torch_compile",
                        return_value=(model, False),
                    ) as apply_compile,
                ):
                    ModelEngine.restore_compiled_model_after_refit(model_engine, resource_manager)
                resource_manager.get_resource_manager.assert_not_called()
                collect.assert_not_called()
                reset.assert_not_called()
                self.assertEqual(apply_compile.call_count, 1 if compile_enabled else 0)

    def test_decoder_buffers_are_allocated_only_for_decoder_runner(self) -> None:
        llm_args = TorchLlmArgs(
            model="dummy",
            max_batch_size=4,
            max_num_tokens=64,
            max_beam_width=2,
            cuda_graph_config=CudaGraphConfig(batch_sizes=[1, 2, 4]),
        )
        engine = DummyModelEngine(llm_args, torch.half)

        runner = engine._runner
        self.assertIsInstance(runner, DecoderRunner)
        self.assertIsInstance(runner._buffers, DecoderInputBuffers)
        self.assertIsNotNone(engine.cuda_graph_runner)
        self.assertEqual(tuple(runner._buffers.cache_indirection.shape), (4, 2, engine.max_seq_len))

    def test_model_engine_rejects_non_generation_models(self) -> None:
        llm_args = TorchLlmArgs(model="dummy", max_batch_size=4, max_num_tokens=64)
        with self.assertRaisesRegex(ValueError, "ScheduledEncoderExecutor"):
            DummyModelEngine(llm_args, torch.half, is_generation=False)

    @pytest.mark.cpu_only
    def test_runner_engine_shared_entries_skip_decoder_state(self) -> None:
        runner = Mock(spec=MultimodalEncoderRunner)
        engine = object.__new__(ModelEngine)
        engine._runner = runner
        engine._torch_compile_backend = None

        engine.wait_for_input_copy()
        engine.release_executor_resources(release_model_owned_graphs=False)
        engine.init_cuda_graph_lora_manager(Mock())

        runner.wait_for_input_copy.assert_called_once_with()
        runner.release_graphs.assert_called_once_with(release_nccl_window_owners=True)

    def test_decoder_engine_shared_entries_use_decoder_state(self) -> None:
        engine = object.__new__(ModelEngine)
        decoder = object.__new__(DecoderRunner)
        decoder._host_uploader = None
        engine._runner = decoder
        engine._torch_compile_backend = None
        decoder._inputs = object.__new__(DecoderInputPreparer)
        decoder._inputs._prepare_inputs_event = Mock()
        decoder._graphs = DecoderCudaGraphs(
            cuda_graph_runner=Mock(),
            breakable_cuda_graph_runner=Mock(),
            config=None,
            mapping=Mapping(),
            model=None,
            sparse_attention_config=None,
            metrics={},
            dummy_requests=None,
            agreement=None,
            metadata=None,
            get_runtime_tokens_per_gen_step=None,
            dynamic_draft_len_mapping=None,
            lora=None,
            forward_warmup=None,
            torch_compile_bypass=nullcontext,
            context_promotion_supported=True,
        )
        spec_metadata = Mock()
        decoder._metadata = SimpleNamespace(attn_metadata=Mock(), spec_metadata=spec_metadata)
        from tensorrt_llm._torch.speculative.dflash import DFlashWorker

        h2d_cache = Mock()
        host_uploader = Mock()
        spec_worker = Mock(spec=DFlashWorker)
        decoder._h2d_cache = h2d_cache
        decoder._host_uploader = host_uploader
        decoder._model = SimpleNamespace(spec_worker=spec_worker)
        engine.model = SimpleNamespace(modules=lambda: ())

        engine.wait_for_input_copy()
        engine.release_executor_resources(release_model_owned_graphs=False)

        decoder._inputs._prepare_inputs_event.synchronize.assert_called_once_with()
        decoder.cuda_graph_runner.clear.assert_called_once_with(release_nccl_window_owners=True)
        decoder._graphs.breakable_cuda_graph_runner.clear.assert_called_once_with(
            release_nccl_window_owners=True
        )
        host_uploader.clear.assert_called_once_with()
        h2d_cache.clear.assert_called_once_with()
        self.assertIsNone(decoder.attn_metadata)
        self.assertIs(decoder.spec_metadata, spec_metadata)
        spec_worker.release_ctx_buffers.assert_not_called()

        # Terminal release (release_model_owned_graphs=True) also clears spec_metadata and spec worker ctx buffers.
        engine.release_executor_resources(release_model_owned_graphs=True)
        self.assertIsNone(decoder.spec_metadata)
        spec_worker.release_ctx_buffers.assert_called_once_with()

    def test_position_id_preparation(self) -> None:
        (model_engine, kv_cache_manager) = self.enterContext(create_model_engine_and_kvcache())
        resource_manager = ResourceManager({ResourceManagerType.KV_CACHE_MANAGER: kv_cache_manager})

        prompt_len = 256
        requests = [_create_request(prompt_len, 0)]

        # Prefill run
        batch = ScheduledRequests()
        batch.context_requests_last_chunk = requests
        _prepare_kv_cache_resources(kv_cache_manager, batch)
        model_engine.forward(batch, resource_manager)

        expected_prefill_pos_ids = torch.arange(
            0, prompt_len, dtype=torch.int32, device="cuda"
        ).unsqueeze(0)
        torch.testing.assert_close(
            model_engine.model.recorded_position_ids, expected_prefill_pos_ids, atol=0, rtol=0
        )

        # Simulate decoding one token after prefill
        requests[-1].add_new_token(42, 0)

        # Generation run
        batch = ScheduledRequests()
        batch.generation_requests = requests
        _prepare_kv_cache_resources(kv_cache_manager, batch)

        model_engine.forward(batch, resource_manager)
        expected_gen_pos_id = torch.tensor(
            [prompt_len], dtype=torch.int32, device="cuda"
        ).unsqueeze(0)
        torch.testing.assert_close(
            model_engine.model.recorded_position_ids, expected_gen_pos_id, atol=0, rtol=0
        )

    def test_warmup(self) -> None:
        (model_engine, kv_cache_manager) = self.enterContext(create_model_engine_and_kvcache())
        resource_manager = ResourceManager({ResourceManagerType.KV_CACHE_MANAGER: kv_cache_manager})

        # Test with a huge batch size. The warmup run should bail out of
        # warmup instead of crashing (there's not enough KV cache space for this).
        runner = model_engine._runner
        assert isinstance(runner, DecoderRunner)
        runner._config.cuda_graph_batch_sizes.append(1000000000)

        num_free_before = kv_cache_manager.get_num_free_blocks()
        model_engine.warmup(resource_manager)

        # Warmup pre-allocates the CUDA graph padding dummy for each captured
        # draft length (only draft_len 0 here, no speculation), which
        # intentionally keeps holding its KV blocks so padding cannot fall
        # back to eager once the cache saturates.
        padding_dummies = model_engine.cuda_graph_runner.padding_dummy_requests
        self.assertEqual([0], sorted(padding_dummies.keys()))

        # Make sure we don't leak any blocks beyond that dummy: freeing it
        # must restore the exact pre-warmup free-block count.
        kv_cache_manager.free_resources(padding_dummies[0])
        self.assertEqual(num_free_before, kv_cache_manager.get_num_free_blocks())

    def test_warmup_skips_padding_dummy_when_padding_impossible(self) -> None:
        # With max_batch_size=1 and a graph for batch size 1, every batch
        # already matches a graph size, so no padded batch can ever occur and
        # warmup must not retain a padding dummy (it would permanently hold
        # KV blocks and spec/hybrid resources that are never used).
        llm_args = TorchLlmArgs(
            model="dummy",
            max_batch_size=1,
            max_num_tokens=258,
            cuda_graph_config=CudaGraphConfig(enable_padding=True, batch_sizes=[1, 2, 4]),
        )
        (model_engine, kv_cache_manager) = self.enterContext(
            create_model_engine_and_kvcache(llm_args)
        )
        resource_manager = ResourceManager({ResourceManagerType.KV_CACHE_MANAGER: kv_cache_manager})

        num_free_before = kv_cache_manager.get_num_free_blocks()
        model_engine.warmup(resource_manager)

        self.assertEqual({}, model_engine.cuda_graph_runner.padding_dummy_requests)
        self.assertEqual(num_free_before, kv_cache_manager.get_num_free_blocks())

    def test_warmup_skips_padding_dummy_during_estimation(self) -> None:
        # The estimation-phase KV cache is sized with no headroom for retained
        # dummies; holding blocks there can leave the estimation requests
        # unschedulable. Warmup must skip the preallocation for managers
        # created for KV cache capacity estimation.
        (model_engine, kv_cache_manager) = self.enterContext(create_model_engine_and_kvcache())
        kv_cache_manager.is_estimating_kv_cache = True
        resource_manager = ResourceManager({ResourceManagerType.KV_CACHE_MANAGER: kv_cache_manager})

        num_free_before = kv_cache_manager.get_num_free_blocks()
        model_engine.warmup(resource_manager)

        self.assertEqual({}, model_engine.cuda_graph_runner.padding_dummy_requests)
        self.assertEqual(num_free_before, kv_cache_manager.get_num_free_blocks())

    def test_cuda_graph_padding_filters_huge_batch_size(self) -> None:
        llm_args = TorchLlmArgs(
            model="dummy",
            cuda_graph_config=CudaGraphConfig(
                enable_padding=True, batch_sizes=[1, 2, 3, 1000000000000000000000000]
            ),
        )
        model_engine = DummyModelEngine(llm_args, torch.half)

        self.assertEqual(model_engine.cuda_graph_batch_sizes, [1, 2, 3, model_engine.max_seq_len])
        self.assertTrue(model_engine.cuda_graph_padding_enabled)

    def test_kv_cache_manager_with_execution_stream(self) -> None:
        """Test that KVCacheManagerV2 uses the provided execution_stream."""
        # Create a dedicated execution stream
        execution_stream = torch.cuda.Stream()

        (model_engine, kv_cache_manager) = self.enterContext(
            create_model_engine_and_kvcache(execution_stream=execution_stream)
        )

        # Verify the KVCacheManagerV2 uses the provided execution stream
        self.assertEqual(
            kv_cache_manager._stream.cuda_stream,
            execution_stream.cuda_stream,
            "KVCacheManagerV2 should use the provided execution_stream",
        )

        resource_manager = ResourceManager({ResourceManagerType.KV_CACHE_MANAGER: kv_cache_manager})

        prompt_len = 32
        requests = [_create_request(prompt_len, 0)]

        batch = ScheduledRequests()
        batch.context_requests_last_chunk = requests
        _prepare_kv_cache_resources(kv_cache_manager, batch)
        with torch.cuda.stream(execution_stream):
            model_engine.forward(batch, resource_manager)

        # Verify the stream is still the same after forward pass
        self.assertEqual(
            kv_cache_manager._stream.cuda_stream,
            execution_stream.cuda_stream,
            "KVCacheManagerV2 should still use the provided execution_stream after forward",
        )


@pytest.mark.cpu_only
def test_spec_decode_fast_paths_follow_the_models_flag() -> None:
    """A model that builds its own speculative branch, such as a Modeling V2
    target, opts into the one-engine speculative fast paths by setting
    `spec_decode_fast_paths`; a model that does not set it stays off."""
    model = torch.nn.Module()
    assert not model_engine_module._spec_decode_fast_paths(model)
    model.spec_decode_fast_paths = True
    assert model_engine_module._spec_decode_fast_paths(model)


@pytest.mark.cpu_only
@pytest.mark.parametrize("model_kind", ["default", "m3", "m3_vl", "gdn", "mamba"])
@pytest.mark.parametrize("compile_enabled,piecewise", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("compile_only_piecewise_graphs", [False, True])
def test_pcg_fx_fallback_policy_is_model_specific(
    monkeypatch: pytest.MonkeyPatch,
    model_kind: str,
    compile_enabled: bool,
    piecewise: bool,
    compile_only_piecewise_graphs: bool,
) -> None:
    """Exercise the real constructor's routing gate without loading weights or CUDA."""
    from tensorrt_llm._torch.models.modeling_minimaxm3 import (
        MiniMaxM3ForCausalLM,
        MiniMaxM3VLForConditionalGeneration,
    )
    from tensorrt_llm._torch.models.modeling_nemotron_h import NemotronHForCausalLM
    from tensorrt_llm._torch.models.modeling_qwen3_next import Qwen3NextForCausalLM
    from tensorrt_llm._torch.pyexecutor import _util

    model_cls = {
        "default": DecoderModelForCausalLM,
        "m3": MiniMaxM3ForCausalLM,
        "m3_vl": MiniMaxM3VLForConditionalGeneration,
        "gdn": Qwen3NextForCausalLM,
        "mamba": NemotronHForCausalLM,
    }[model_kind]
    assert model_cls.use_fx_for_pcg_fallback is (model_kind not in ("m3", "m3_vl"))
    model = model_cls.__new__(model_cls)
    torch.nn.Module.__init__(model)
    mapping = Mapping()
    model.model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(torch_dtype=torch.float32, hidden_size=4),
        mapping=mapping,
        sparse_attention_config=None,
        is_generation=True,
    )
    eager = torch.nn.Linear(4, 4)
    model.model = eager
    compile_config = SimpleNamespace(
        enable_fullgraph=True,
        compile_only_piecewise_graphs=compile_only_piecewise_graphs,
        enable_inductor=False,
        enable_userbuffers=False,
        max_num_streams=1,
    )
    llm_args = SimpleNamespace(
        encode_only=False,
        mm_encoder_only=False,
        get_runtime_sizes=lambda: (1, 16, 64, 4),
        encoder_max_batch_size=None,
        encoder_max_num_tokens=None,
        enable_in_graph_sampling=False,
        enable_return_routed_experts=False,
        multimodal_config=MultimodalConfig(),
        checkpoint_format="HF",
        trust_remote_code=False,
        disable_overlap_scheduler=True,
        kv_cache_config=KvCacheConfig(),
        sleep_config=None,
        enable_layerwise_nvtx_marker=False,
        cuda_graph_config=None,
        torch_compile_config=compile_config if compile_enabled else None,
        prefill_cuda_graph_backend=PrefillCudaGraphBackend.PIECEWISE if piecewise else None,
        prefill_capture_num_tokens=[4],
        allreduce_strategy="AUTO",
        attn_backend="TRTLLM",
        sparse_attention_config=None,
    )
    for name in (
        "should_enable_overlap_headroom",
        "resolved_kv_cache_manager_is_v2",
    ):
        monkeypatch.setattr(_util, name, Mock(return_value=False))
    monkeypatch.setattr(_util, "compute_max_num_sequences", Mock(return_value=4))
    monkeypatch.setattr(model_setup, "_configure_deep_gemm_pdl", Mock())
    for name in (
        "create_input_processor",
        "setup_mm_encoder_attn_metadata",
    ):
        monkeypatch.setattr(model_engine_module, name, Mock())
    monkeypatch.setattr(
        model_engine_module, "resolve_mrope_position_deltas_cache", lambda model: None
    )
    monkeypatch.setattr(
        model_engine_module,
        "declares_recurrent_state",
        lambda config: model_kind in ("gdn", "mamba"),
    )
    monkeypatch.setattr(
        model_engine_module.MultimodalItemScheduler, "maybe_create", Mock(return_value=None)
    )
    monkeypatch.setattr(ModelEngine, "_validate_breakable_cuda_graph_compatibility", Mock())
    monkeypatch.setattr(ModelEngine, "_init_model_capacity", Mock())
    monkeypatch.setattr(ModelEngine, "__del__", lambda self: None)
    backend_factory = Mock()
    backend_factory.Streams = list
    monkeypatch.setattr(model_setup, "Backend", backend_factory)
    compiled = torch.nn.Identity()
    compile_model = Mock(return_value=compiled)
    monkeypatch.setattr(torch, "compile", compile_model)
    monkeypatch.setattr(torch._dynamo.config, "cache_size_limit", 16)
    # Stop after the complete compilation block, before runtime cache allocation.
    monkeypatch.setattr(
        model_setup,
        "get_attention_backend",
        Mock(side_effect=RuntimeError("compile setup complete")),
    )
    engine = ModelEngine.__new__(ModelEngine)
    with torch_compiling(False), pytest.raises(RuntimeError, match="compile setup complete"):
        ModelEngine.__init__(
            engine,
            model_path="dummy",
            mapping=mapping,
            model=model,
            llm_args=llm_args,
            checkpoint_loader=Mock(),
        )

    expected_prefill_only = (
        compile_enabled
        and piecewise
        and (compile_only_piecewise_graphs or model_kind in ("m3", "m3_vl"))
    )
    assert engine._torch_compile_prefill_only is expected_prefill_only
    if not compile_enabled:
        compile_model.assert_not_called()
        assert model.model is eager
    else:
        compile_model.assert_called_once_with(
            eager, backend=engine._torch_compile_backend, fullgraph=True
        )
        assert backend_factory.call_args.args[0] is False  # Inductor stays disabled.
        if expected_prefill_only:
            assert isinstance(model.model, PrefillCompiledModel)
            assert model.model.eager_model is eager
            assert model.model.compiled_model is compiled
        else:
            assert model.model is compiled


@pytest.mark.cpu_only
@pytest.mark.parametrize("declares_state", [False, True])
def test_init_from_model_overlap_headroom_reads_target_recurrent_declaration(
    monkeypatch: pytest.MonkeyPatch,
    declares_state: bool,
) -> None:
    """Overlap headroom must honor a modeling_v2_target's recurrent-state declaration."""
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.recurrent_state_spec import (
        LayerKind,
        LayerStateSpec,
        RecurrentStateSpec,
    )

    spec = (
        RecurrentStateSpec(layers=(LayerStateSpec(kind=LayerKind.RECURRENT),))
        if declares_state
        else None
    )
    target = type(
        "Target",
        (),
        {"get_recurrent_state_spec": staticmethod(lambda cfg, *, quant_config=None: spec)},
    )
    model_config = ModelConfig(
        pretrained_config=SimpleNamespace(
            architectures=["UnregisteredDummyForCausalLM"],
            num_hidden_layers=1,
            torch_dtype=torch.bfloat16,
        ),
        modeling_v2_target=target,
    )
    engine = object.__new__(ModelEngine)
    engine.enable_in_graph_sampling = False
    engine.mapping = Mapping()
    engine.batch_size = 4
    engine.max_beam_width = 1
    engine.llm_args = SimpleNamespace(
        disable_overlap_scheduler=False,
        kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=True),
        scheduler_config=SimpleNamespace(gen_preemption=None),
    )
    engine.model = SimpleNamespace(model_config=model_config)
    monkeypatch.setattr(
        model_engine_module, "resolve_mrope_position_deltas_cache", lambda model: None
    )
    monkeypatch.setattr(
        model_engine_module,
        "prepare_loaded_model",
        Mock(side_effect=RuntimeError("headroom checked")),
    )

    with pytest.raises(RuntimeError, match="headroom checked"):
        engine._init_from_model()

    assert engine.enable_overlap_headroom is (not declares_state)
    assert engine.max_num_seq_slots == (4 if declares_state else 8)


class TestWarmupCleanup(unittest.TestCase):
    @pytest.mark.cpu_only
    def test_allreduce_tuning_uses_resolved_token_budget(self) -> None:
        """Use the post-clamp budget, independently of the encoder configuration."""
        engine = object.__new__(ModelEngine)
        engine.llm_args = SimpleNamespace(enable_autotuner=True)
        engine.max_seq_len = 2048
        engine.batch_size = 2
        engine.encoder_max_num_tokens = 65536
        engine.model = SimpleNamespace(model_config=SimpleNamespace(is_encoder_decoder=True))
        for configured, expected in (
            (40000, 4096),
            (None, 4096),
            (3000, 3000),
        ):
            with (
                self.subTest(configured=configured),
                patch.object(AllReduceRunner, "configure_tuning_buckets") as configure,
                patch.object(model_engine_module, "resolve_max_seq_len", return_value=2048),
            ):
                engine.max_num_tokens = configured
                engine._init_model_capacity()
                engine._configure_allreduce_tuning()
                configure.assert_called_once_with(expected)
        engine.llm_args.enable_autotuner = False
        with patch.object(AllReduceRunner, "configure_tuning_buckets") as configure:
            engine._configure_allreduce_tuning()
            configure.assert_not_called()

    @pytest.mark.cpu_only
    def test_allreduce_configuration_precedes_runner_warmup(self) -> None:
        engine = object.__new__(ModelEngine)
        engine._runner = Mock(spec=model_engine_module.ScheduledModelRunner)
        events = []
        engine._runner.warmup.side_effect = lambda *args: events.append("warmup")
        with patch.object(
            engine,
            "_configure_allreduce_tuning",
            side_effect=lambda: events.append("configure"),
        ):
            engine._warmup_impl(Mock(spec=ResourceManager))
        self.assertEqual(events, ["configure", "warmup"])

    @pytest.mark.cpu_only
    def test_allreduce_forward_routes_tuning_and_inference(self) -> None:
        """Select Python profiling or native dispatch without executing a collective."""
        layer = object.__new__(distributed_ops.AllReduce)
        torch.nn.Module.__init__(layer)
        layer.mapping = SimpleNamespace(tp_size=2, tp_group=[0, 1])
        layer.strategy = distributed_ops.AllReduceStrategy.AUTO
        layer.symm_mem_allreduce = None
        layer.mnnvl_allreduce = None
        layer._disable_mpi = False
        layer.workspace = None
        inputs = torch.ones(2, 4)
        output = torch.zeros_like(inputs)
        with (
            patch.dict(os.environ, {"TLLM_DISABLE_ALLREDUCE_AUTOTUNE": "0"}),
            patch.object(distributed_ops, "_ALLREDUCE_AUTOTUNER_TUNING_MODE", False),
            patch.object(torch.ops.trtllm, "tunable_allreduce", return_value=[output]) as tunable,
            patch.object(torch.ops.trtllm, "autotuned_allreduce", return_value=[output]) as native,
        ):
            for tuning in (True, False):
                for exclude_nccl_symmetric in (True, False):
                    with self.subTest(tuning=tuning, exclude_nccl_symmetric=exclude_nccl_symmetric):
                        layer._exclude_nccl_symmetric = exclude_nccl_symmetric
                        tunable.reset_mock()
                        native.reset_mock()
                        distributed_ops.set_allreduce_autotuner_tuning_mode(tuning)
                        self.assertIs(layer.forward(inputs), output)
                        use_python = tuning or exclude_nccl_symmetric
                        selected, unused = (tunable, native) if use_python else (native, tunable)
                        selected.assert_called_once()
                        self.assertIs(selected.call_args.kwargs["input"], inputs)
                        if use_python:
                            self.assertEqual(
                                selected.call_args.kwargs["exclude_nccl_symmetric"],
                                exclude_nccl_symmetric,
                            )
                        unused.assert_not_called()

    @pytest.mark.cpu_only
    def test_allreduce_size_heuristic_routes_auto_to_the_native_selector(self) -> None:
        """With the size heuristic (RuntimeHooks.allreduce_size_heuristic) AUTO takes the regular op, except where
        NCCL_SYMMETRIC is excluded: the Python selection that honours the exclusion keeps it."""
        layer = object.__new__(distributed_ops.AllReduce)
        torch.nn.Module.__init__(layer)
        layer.mapping = SimpleNamespace(tp_size=2, tp_group=[0, 1])
        layer.strategy = distributed_ops.AllReduceStrategy.AUTO
        layer.symm_mem_allreduce = None
        layer.mnnvl_allreduce = None
        layer._disable_mpi = False
        layer.workspace = None
        inputs = torch.ones(2, 4)
        output = torch.zeros_like(inputs)
        regular = Mock(return_value=[output])
        layer.all_reduce_op = regular
        with (
            patch.dict(os.environ, {"TLLM_DISABLE_ALLREDUCE_AUTOTUNE": "0"}),
            patch.object(distributed_ops, "_ALLREDUCE_AUTOTUNER_TUNING_MODE", False),
            patch.object(distributed_ops, "_ALLREDUCE_SIZE_HEURISTIC", True),
            patch.object(torch.ops.trtllm, "tunable_allreduce", return_value=[output]) as tunable,
            patch.object(torch.ops.trtllm, "autotuned_allreduce", return_value=[output]) as native,
        ):
            for exclude_nccl_symmetric in (False, True):
                with self.subTest(exclude_nccl_symmetric=exclude_nccl_symmetric):
                    layer._exclude_nccl_symmetric = exclude_nccl_symmetric
                    for op in (regular, tunable, native):
                        op.reset_mock()
                    self.assertIs(layer.forward(inputs), output)
                    native.assert_not_called()
                    if exclude_nccl_symmetric:
                        tunable.assert_called_once()
                        self.assertTrue(tunable.call_args.kwargs["exclude_nccl_symmetric"])
                        regular.assert_not_called()
                    else:
                        regular.assert_called_once()
                        self.assertEqual(
                            regular.call_args.kwargs["strategy"],
                            distributed_ops.AllReduceStrategy.AUTO,
                        )
                        tunable.assert_not_called()

    @pytest.mark.cpu_only
    def test_warmup_total_timing_and_kv_cache_cleanup(self) -> None:
        model_engine = object.__new__(ModelEngine)
        model_engine._metrics = {}
        model_engine._warmup_depth = 0
        model_engine.moe_load_balancer = None
        model_engine._runner = Mock(spec=DecoderRunner)
        kv_cache_manager = Mock()
        kv_cache_manager.check_invalid_values_in_kv_cache.return_value = False
        resource_manager = Mock()
        resource_manager.get_resource_manager.return_value = kv_cache_manager
        with (
            patch.object(model_engine, "_warmup_impl") as warmup_impl,
            patch("time.perf_counter", side_effect=[0.0, 2.0, 5.0, 7.0]),
        ):
            model_engine.warmup(resource_manager)
        warmup_impl.assert_called_once_with(resource_manager)
        resource_manager.get_resource_manager.assert_called_once_with(
            ResourceManagerType.KV_CACHE_MANAGER
        )
        kv_cache_manager.check_invalid_values_in_kv_cache.assert_called_once_with(
            fill_with_zero=True
        )
        self.assertEqual(
            model_engine.metrics, {"kv_cache_cleanup_seconds": 3.0, "total_warmup_seconds": 7.0}
        )

    def test_encoder_decoder_encoder_warmup_delegates_runner_lifecycle(self) -> None:
        model_engine = object.__new__(ModelEngine)
        model_engine.model = SimpleNamespace(model_config=SimpleNamespace(is_encoder_decoder=True))
        model_engine.moe_load_balancer = None
        model_engine._warmup_depth = 0
        model_engine._runner = Mock(spec=EncoderDecoderRunner)
        warmup_depths = []
        model_engine._runner.warmup_encoder.side_effect = lambda _: warmup_depths.append(
            model_engine._warmup_depth
        )
        resource_manager = object()

        model_engine.warmup_encoder(resource_manager)

        self.assertEqual(
            model_engine._runner.method_calls,
            [call.warmup_encoder(resource_manager)],
        )
        self.assertEqual(warmup_depths, [1])
        self.assertEqual(model_engine._warmup_depth, 0)


@pytest.mark.cpu_only
def test_model_engine_forward_encoder_delegates_scheduled_encoder_batch() -> None:
    runner = Mock(spec=EncoderDecoderRunner)
    hidden_states = object()
    runner.forward_encoder.return_value = {
        "encoder_hidden_states": hidden_states,
        "encoder_seq_lens": [2, 3],
    }
    engine = object.__new__(ModelEngine)
    engine._model_caller = Mock()
    engine.model = SimpleNamespace(
        model_config=SimpleNamespace(is_encoder_decoder=True),
    )
    engine._runner = runner
    engine._warmup_depth = 0
    requests = [object(), object()]
    resource_manager = object()

    outputs = engine.forward_encoder(requests, resource_manager)

    assert outputs == (hidden_states, [2, 3])
    inputs = runner.forward_encoder.call_args.args[0]
    assert inputs.batch.encoder_requests == requests
    runner.forward_encoder.assert_called_once_with(
        inputs,
        resource_manager=resource_manager,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("enable_spec_decode", [False, True])
@pytest.mark.parametrize("effective_length", [None, 0, 3])
@pytest.mark.parametrize("is_dummy", [False, True])
def test_engine_passes_call_state_and_returns_length_update(
    effective_length: int | None,
    is_dummy: bool,
    enable_spec_decode: bool,
) -> None:
    runner = Mock(spec=MultimodalEncoderRunner)
    outputs = {"logits": object()}
    if effective_length is not None:
        outputs["runtime_draft_len"] = effective_length
    runner.forward.return_value = outputs
    engine, resources = _model_engine_with_runner(runner, kv_cache_manager=None)
    engine._warmup_depth = int(is_dummy)
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = [SimpleNamespace(py_return_context_logits=True)]
    new_tokens = SimpleNamespace(new_tokens=torch.tensor([17]))
    cache_indirection = torch.tensor([0], dtype=torch.int32)
    runtime_draft_len = 2 if enable_spec_decode else 0
    assert (
        engine.forward(
            batch,
            resources,
            new_tokens,
            cache_indirection,
            enable_spec_decode=enable_spec_decode,
            runtime_draft_len=runtime_draft_len,
        )
        is outputs
    )
    inputs = runner.forward.call_args.args[0]
    assert inputs.batch is batch
    assert inputs.new_tensors_device is new_tokens
    assert inputs.cache_indirection_buffer is cache_indirection
    assert inputs.gather_context_logits
    assert inputs.enable_spec_decode is enable_spec_decode
    assert inputs.runtime_draft_len == runtime_draft_len
    assert runner.forward.call_args.kwargs["is_dummy"] is is_dummy
    assert outputs.get("runtime_draft_len") == effective_length


@pytest.mark.cpu_only
@pytest.mark.parametrize("raw_output", [torch.tensor([1.0]), None], ids=["tensor", "none"])
@pytest.mark.parametrize("is_dummy", [False, True])
def test_engine_forward_preserves_raw_decoder_outputs(
    raw_output: torch.Tensor | None, is_dummy: bool
) -> None:
    engine, resources = _model_engine_with_runner(None, kv_cache_manager=object())
    engine._warmup_depth = int(is_dummy)
    assert isinstance(engine._runner, DecoderRunner)
    forward_decoder = Mock(return_value=raw_output)
    engine._runner._forward_decoder = forward_decoder

    assert engine.forward(ScheduledRequests(), resources, runtime_draft_len=2) is raw_output
    assert forward_decoder.call_args.args[0].runtime_draft_len == 2
    assert forward_decoder.call_args.kwargs == {"is_dummy": is_dummy}


@pytest.mark.cpu_only
@pytest.mark.parametrize("compile_enabled", [False, True])
@pytest.mark.parametrize("prefill_only", [False, True])
def test_refit_updates_compiled_weights_without_invalidating_graphs(
    compile_enabled: bool,
    prefill_only: bool,
) -> None:
    model = DecoderModelForCausalLM.__new__(DecoderModelForCausalLM)
    torch.nn.Module.__init__(model)
    eager = model.model = torch.nn.Linear(2, 2, bias=False)
    storage = eager.weight.data_ptr()
    engine = object.__new__(ModelEngine)
    engine._cleanup_done = True
    engine.model = model
    engine._torch_compile_backend = "eager" if compile_enabled else None
    engine._warmup_depth = 0
    engine.moe_load_balancer = None
    engine.llm_args = SimpleNamespace(
        prefill_cuda_graph_backend=PrefillCudaGraphBackend.PIECEWISE
        if prefill_only
        else PrefillCudaGraphBackend.DISABLED,
        torch_compile_config=SimpleNamespace(
            compile_only_piecewise_graphs=prefill_only, enable_fullgraph=False
        ),
    )
    graphs = {KeyType(batch_size=1, draft_len=0): object()}
    padding = {0: object()}
    engine._runner = Mock(spec=DecoderRunner)
    engine._runner.cuda_graph_runner = SimpleNamespace(
        graphs=graphs.copy(), padding_dummy_requests=padding.copy()
    )
    resources = Mock()
    inputs = torch.tensor([[1.0, 2.0]])
    with (
        patch("torch.cuda.synchronize") as synchronize,
        patch(
            "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner.get_per_request_prefill_cuda_graph_flag",
            return_value=True,
        ),
    ):
        if compile_enabled:
            engine.model, engine._torch_compile_prefill_only = apply_torch_compile(
                engine.model, "eager", llm_args=engine.llm_args, fullgraph=False
            )
        for value, unwrap, restore in (
            (
                2.0,
                engine.unwrap_compiled_model_for_refit,
                engine.restore_compiled_model_after_refit,
            ),
            (
                3.0,
                engine.release_piecewise_cuda_graphs_for_refit,
                engine.recapture_piecewise_cuda_graphs_after_refit,
            ),
        ):
            synchronize.reset_mock()
            unwrap()
            if compile_enabled:
                synchronize.assert_called_once_with()
            else:
                synchronize.assert_not_called()
            replacement = torch.full_like(eager.weight, value)
            model.load_state_dict({"model.weight": replacement})
            restore(resources)
            torch.testing.assert_close(model.model(inputs), inputs @ replacement.t())
            assert eager.weight.data_ptr() == storage
            assert engine.cuda_graph_runner.graphs == graphs
            assert engine.cuda_graph_runner.padding_dummy_requests == padding
    resources.get_resource_manager.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("architectures", [None, ["Decoder", "Wrapper"]])
def test_layerwise_nvtx_flag_controls_real_forward_markers(
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool,
    architectures: list[str] | None,
) -> None:
    from tensorrt_llm._torch.pyexecutor import _util

    model = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False), torch.nn.ReLU())
    model.model_config = DummyModel(torch.float32).model_config
    model.config = model.model_config.pretrained_config
    model.config.architectures = architectures
    with torch.no_grad():
        model[0].weight.fill_(1)
    engine = object.__new__(ModelEngine)
    engine._cleanup_done = True
    engine.model = model
    engine.mapping = Mapping()
    engine.dist = None
    engine.enable_in_graph_sampling = False
    engine.max_beam_width = 1
    engine.batch_size = 4
    engine.encoder_batch_size = engine.batch_size
    engine.is_spec_decode = False
    engine.input_processor = None
    engine.encoder_max_num_tokens = 16
    engine.llm_args = TorchLlmArgs(
        model="dummy", disable_overlap_scheduler=True, enable_layerwise_nvtx_marker=enabled
    )
    engine._init_model_capacity = Mock()
    monkeypatch.setattr(_util, "should_enable_overlap_headroom", Mock(return_value=False))
    monkeypatch.setattr(_util, "resolved_kv_cache_manager_is_v2", Mock(return_value=False))
    monkeypatch.setattr(_util, "compute_max_num_sequences", Mock(return_value=4))
    events = []
    monkeypatch.setattr(
        torch.cuda.nvtx,
        "range_push",
        lambda label: events.append(("push", literal_eval(label)["Module"])),
    )
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda: events.append(("pop", None)))
    engine._init_from_model()
    torch.testing.assert_close(model(torch.tensor([[1.0, 2.0]])), torch.tensor([[3.0, 3.0]]))
    prefix = "|".join(architectures) if architectures else "Model"
    assert events == (
        [
            ("push", prefix),
            ("push", prefix + ".0"),
            ("pop", None),
            ("push", prefix + ".1"),
            ("pop", None),
            ("pop", None),
        ]
        if enabled
        else []
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("fails", [False, True])
def test_warmup_restores_serving_state_after_success_or_failure(fails: bool) -> None:
    runner = Mock(spec=MultimodalEncoderRunner)
    engine, resources = _model_engine_with_runner(runner, kv_cache_manager=None)
    engine._metrics = {}
    balancer = engine.moe_load_balancer = Mock()
    batch = ScheduledRequests()

    def warmup(resource_manager: ResourceManager) -> None:
        assert resource_manager is resources
        engine.forward(batch, resources)
        if fails:
            raise RuntimeError("warmup failed")

    runner.warmup.side_effect = warmup
    with patch.object(model_engine_module, "set_moe_comm_warmup") as communication_mode:
        with engine.warmup_scope():
            if fails:
                with pytest.raises(RuntimeError, match="warmup failed"):
                    engine.warmup(resources)
            else:
                engine.warmup(resources)
            engine.forward(batch, resources)
            assert balancer.set_iter_info.call_args_list == [
                call(enable_statistic=False, enable_update_weights=False)
            ]
        engine.forward(batch, resources)
    assert [entry.kwargs["is_dummy"] for entry in runner.forward.call_args_list] == [
        True,
        True,
        False,
    ]
    assert balancer.set_iter_info.call_args_list == [
        call(enable_statistic=False, enable_update_weights=False),
        call(enable_statistic=True, enable_update_weights=True),
    ]
    assert communication_mode.call_args_list == [call(True), call(False)]
