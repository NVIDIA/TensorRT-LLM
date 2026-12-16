# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import unittest
import weakref
from contextlib import ExitStack
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.modules.multi_stream_utils import with_multi_stream
from tensorrt_llm._torch.pyexecutor.engine.model_call import ModelCaller
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import DecoderRunner
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup import DecoderWarmup
from tensorrt_llm._torch.pyexecutor.workspace import EagerWorkspaceReclaimer, WorkspaceShrinkPolicy

_RUNNER_MODULE = "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner"
_WARMUP_MODULE = "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup"
pytestmark = pytest.mark.cpu_only


@dataclass
class _ScratchMetadata:
    workspace: torch.Tensor
    is_cuda_graph: bool = False
    workspace_reclaimable: bool = True
    cuda_graph_workspace: torch.Tensor | None = None


class TestWorkspaceShrinkPolicy(unittest.TestCase):
    def test_third_forward_uses_window_maximum_and_warmup_floor(self) -> None:
        policy = WorkspaceShrinkPolicy(64)
        self.assertIsNone(policy.finish_forward(1024, 1024, grew=True))
        self.assertIsNone(policy.finish_forward(32, 1024, grew=False))
        self.assertEqual(policy.remaining, 2)
        self.assertIsNone(policy.finish_forward(16, 1024, grew=False))
        self.assertEqual(policy.remaining, 1)
        self.assertEqual(policy.finish_forward(8, 1024, grew=False), 64)
        self.assertEqual(policy.remaining, 3)
        for _ in range(8):
            self.assertIsNone(policy.finish_forward(8, 64, grew=False))

        policy.finish_forward(256, 1024, grew=False)
        policy.finish_forward(128, 1024, grew=False)
        self.assertEqual(policy.finish_forward(32, 1024, grew=False), 256)

    def test_equal_and_growth_reset_counter(self) -> None:
        for required, capacity, grew in [(1024, 1024, False), (1536, 2048, True)]:
            with self.subTest(required=required):
                policy = WorkspaceShrinkPolicy(64)
                policy.finish_forward(32, 1024, grew=False)
                policy.finish_forward(32, 1024, grew=False)
                self.assertIsNone(policy.finish_forward(required, capacity, grew=grew))
                self.assertEqual(policy.remaining, 3)
                self.assertIsNone(policy.finish_forward(32, capacity, grew=False))

    def test_no_report_does_not_advance(self) -> None:
        policy = WorkspaceShrinkPolicy(64)
        policy.finish_forward(32, 1024, grew=False)
        self.assertIsNone(policy.finish_forward(0, 1024, grew=False))
        self.assertEqual(policy.remaining, 2)


class TestEagerWorkspaceReclaimer(unittest.TestCase):
    def setUp(self) -> None:
        # Test ownership with real CPU storage and mocked CUDA interfaces.
        self.metadata = _ScratchMetadata(torch.empty(4096, dtype=torch.int8))
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch("torch.cuda.is_current_stream_capturing", return_value=False))
        self.current_device = stack.enter_context(
            patch("torch.cuda.current_device", return_value=0)
        )
        self.current_stream = stack.enter_context(
            patch("torch.cuda.current_stream", return_value=object())
        )
        stack.enter_context(patch.object(torch.Tensor, "record_stream"))
        self.reclaimer = EagerWorkspaceReclaimer(self.metadata)

    def report_forward(self, required: int) -> None:
        with self.reclaimer.forward(self.metadata):
            self.size_layer(required)

    def size_layer(self, required: int) -> None:
        if self.metadata.workspace.numel() < required:
            self.metadata.workspace.resize_(required)

    def test_layers_count_once_and_storage_is_replaced(self) -> None:
        with self.reclaimer.forward(self.metadata):
            self.assertEqual(self.metadata.workspace.numel(), 4096)
            self.metadata.workspace.resize_(16384)
        self.assertEqual(self.reclaimer.policy.remaining, 3)
        self.current_stream.assert_called_once_with(0)
        previous = weakref.ref(self.metadata.workspace)
        pointer = self.metadata.workspace.data_ptr()
        real_empty = torch.empty
        alloc_observations: list[bool] = []

        def checked_empty(*args: object, **kwargs: object) -> torch.Tensor:
            alloc_observations.append(previous() is None)
            return real_empty(*args, **kwargs)

        with patch("torch.empty", side_effect=checked_empty):
            for remaining in (2, 1, 3):
                with self.reclaimer.forward(self.metadata):
                    self.assertEqual(self.metadata.workspace.numel(), 0)
                    for required in (8192, 4096):
                        self.size_layer(required)
                    self.assertEqual(self.metadata.workspace.numel(), 8192)
                    self.assertEqual(self.metadata.workspace.data_ptr(), pointer)
                    self.assertEqual(self.metadata.workspace.untyped_storage().nbytes(), 16384)
                self.assertEqual(self.reclaimer.policy.remaining, remaining)
        self.assertEqual(alloc_observations, [True])
        self.assertIsNone(previous())
        self.assertEqual(self.metadata.workspace.dtype, torch.int8)
        self.assertEqual(self.metadata.workspace.untyped_storage().nbytes(), 8192)
        for _ in range(3):
            self.report_forward(2048)
        self.assertEqual(self.metadata.workspace.untyped_storage().nbytes(), 4096)

    def test_cuda_graph_metadata_does_not_retain_eager_workspace(self) -> None:
        """Cached v1 and v2 graphs must let the reclaimer release eager storage."""
        from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
        from tensorrt_llm._torch.attention.metadata.base import build_metadata
        from tensorrt_llm._torch.attention.metadata.batch_inputs import MetadataConfig
        from tensorrt_llm._torch.attention.metadata.core import TrtllmCoreMetadata

        orig_empty = torch.empty

        def _cpu_empty(*args, **kwargs):
            kwargs["device"] = "cpu"
            return orig_empty(*args, **kwargs)

        with (
            patch.object(
                AttentionMetadata,
                "get_empty",
                side_effect=lambda _b, shape, **kw: orig_empty(
                    shape, dtype=kw.get("dtype", torch.int32)
                ),
            ),
            patch.object(
                TrtllmAttentionMetadata,
                "get_empty_like",
                side_effect=lambda _b, t, **kw: torch.empty_like(t),
            ),
            patch("torch.empty", side_effect=_cpu_empty),
            patch.object(torch.Tensor, "cuda", lambda tensor, **_kw: tensor),
            patch(
                "tensorrt_llm._torch.attention.backends.trtllm.prefer_pinned", return_value=False
            ),
            patch("tensorrt_llm._torch.attention.metadata.core.prefer_pinned", return_value=False),
            patch(
                "tensorrt_llm._torch.attention.backends.interface.maybe_pin_memory",
                side_effect=lambda tensor: tensor,
            ),
        ):
            eager_md = TrtllmAttentionMetadata(
                seq_lens=None,
                num_contexts=0,
                seq_lens_kv=None,
                max_num_requests=4,
                max_num_tokens=64,
                workspace=orig_empty(16384, dtype=torch.int8),
                cuda_graph_workspace=orig_empty(4096, dtype=torch.int8),
                locality_domain_enabled=True,
                locality_domain_workspaces=[
                    orig_empty(8192, dtype=torch.int8),
                    orig_empty(8192, dtype=torch.int8),
                ],
                locality_domain_cuda_graph_workspaces=[
                    orig_empty(4096, dtype=torch.int8),
                    orig_empty(4096, dtype=torch.int8),
                ],
            )

            graph_ws = eager_md.cuda_graph_workspace
            graph_ld_ws = eager_md.locality_domain_cuda_graph_workspaces
            reclaimer = EagerWorkspaceReclaimer(eager_md)
            eager_md.workspace.resize_(32768)

            graph_md = eager_md.create_cuda_graph_metadata(max_batch_size=2)

            config = MetadataConfig(
                max_num_requests=2,
                max_num_tokens=2,
                max_num_sequences=2,
                kv_cache_manager=SimpleNamespace(
                    num_pools=1, max_blocks_per_seq=1, host_kv_cache_block_offsets=None
                ),
            )
            core = build_metadata([TrtllmCoreMetadata], config)
            assert isinstance(core, TrtllmCoreMetadata)
            core.workspace = orig_empty(16384, dtype=torch.int8)
            graph_core = core.create_cuda_graph_metadata(max_batch_size=2)

        self.assertIsNone(graph_core.workspace)
        self.assertIs(graph_core.cuda_graph_workspace, core.cuda_graph_workspace)
        self.assertIs(graph_core.effective_workspace, core.cuda_graph_workspace)
        old_core_ws = weakref.ref(core.workspace)
        core.workspace = torch.empty(4096, dtype=torch.int8)
        self.assertIsNone(old_core_ws())

        self.assertIsNone(graph_md.workspace)
        self.assertIsNone(graph_md.locality_domain_workspaces)
        self.assertIs(graph_md.cuda_graph_workspace, graph_ws)
        self.assertIs(graph_md.effective_workspace, graph_ws)
        self.assertIs(graph_md.locality_domain_cuda_graph_workspaces, graph_ld_ws)

        old_eager_ws = weakref.ref(eager_md.workspace)
        old_eager_ld_ws = [weakref.ref(t) for t in eager_md.locality_domain_workspaces]
        eager_md.locality_domain_workspaces = None
        for _ in range(3):
            with reclaimer.forward(eager_md):
                eager_md.workspace.resize_(8192)
        self.assertIsNone(old_eager_ws())
        self.assertTrue(all(ref() is None for ref in old_eager_ld_ws))
        self.assertIs(graph_md.cuda_graph_workspace, graph_ws)

    def test_failed_and_overlapping_forwards(self) -> None:
        self.metadata.workspace.resize_(16384)
        self.report_forward(4096)
        with self.reclaimer.forward(self.metadata):
            pass
        self.assertEqual(self.reclaimer.policy.remaining, 2)
        with self.assertRaisesRegex(RuntimeError, "model failure"):
            with self.reclaimer.forward(self.metadata):
                raise RuntimeError("model failure")
        self.assertEqual(self.reclaimer.policy.remaining, 3)
        self.assertEqual(self.metadata.workspace.untyped_storage().nbytes(), 16384)
        with self.reclaimer.forward(self.metadata):
            with self.assertRaisesRegex(RuntimeError, "Overlapping forwards"):
                with self.reclaimer.forward(self.metadata):
                    self.fail("Nested workspace ownership must not be accepted")

    def test_unsafe_paths_do_not_reclaim(self) -> None:
        self.metadata.workspace.resize_(16384)
        self.report_forward(4096)
        self.metadata.is_cuda_graph = True
        self.metadata.cuda_graph_workspace = torch.empty(4096, dtype=torch.int8)
        graph_tensor = self.metadata.cuda_graph_workspace
        with self.reclaimer.forward(self.metadata):
            self.assertEqual(self.metadata.workspace.numel(), 4096)
        self.metadata.is_cuda_graph = False
        with patch("torch.cuda.is_current_stream_capturing", return_value=True):
            with self.reclaimer.forward(self.metadata):
                self.assertEqual(self.metadata.workspace.numel(), 4096)
        self.assertEqual(self.reclaimer.policy.remaining, 2)
        self.assertEqual(self.metadata.workspace.untyped_storage().nbytes(), 16384)
        self.assertIs(self.metadata.cuda_graph_workspace, graph_tensor)
        self.report_forward(4096)
        with self.reclaimer.forward(self.metadata):
            self.size_layer(4096)
            self.metadata.workspace_reclaimable = False
        self.assertEqual(self.metadata.workspace.untyped_storage().nbytes(), 16384)
        self.assertEqual(self.reclaimer.policy.remaining, 3)

        for multi_stream in (True, False):
            with self.subTest(multi_stream=multi_stream):
                self.metadata.workspace_reclaimable = True
                self.reclaimer = EagerWorkspaceReclaimer(self.metadata)
                with self.reclaimer.forward(self.metadata):
                    self.assertEqual(self.metadata.workspace.numel(), 4096)
                if not multi_stream:
                    self.current_device.return_value = 1
                    self.current_stream.return_value = object()
                with with_multi_stream(multi_stream), self.reclaimer.forward(self.metadata):
                    self.assertEqual(self.metadata.workspace.numel(), 4096)
                self.current_stream.assert_called_with(self.current_device.return_value)
                with self.reclaimer.forward(self.metadata):
                    self.assertEqual(self.metadata.workspace.numel(), 4096)


class TestEagerWorkspaceEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.warmup = object.__new__(DecoderWarmup)
        self.warmup._eager_workspace_reclaimable = True
        self.warmup._config = SimpleNamespace(is_spec_decode=False, torch_compile_enabled=False)
        self.warmup.mapping = SimpleNamespace(cp_size=1)
        self.warmup.sparse_attention_config = None
        self.warmup._graphs = SimpleNamespace(breakable_cuda_graph_runner=None)
        self.metadata = object.__new__(TrtllmAttentionMetadata)
        self.metadata._num_tokens = 128
        self.metadata.workspace = torch.empty(4096, dtype=torch.int8)
        self.warmup._metadata = SimpleNamespace(attn_metadata=self.metadata)
        self.engine = object.__new__(DecoderRunner)
        self.engine._warmup = SimpleNamespace(
            run=lambda _resource_manager: self.warmup._freeze_eager_workspace_floor()
        )
        self.engine._eager_workspace_reclaimer = None
        self.engine._moe_workspace_reclaimer = None
        self.engine._inputs = SimpleNamespace(moe_graph_padding=None)
        self.engine._config = SimpleNamespace(is_spec_decode=False, torch_compile_enabled=False)
        self.engine._mapping = SimpleNamespace(cp_size=1)
        self.engine._graphs = self.warmup._graphs
        self.engine._model = SimpleNamespace(
            model_config=SimpleNamespace(extra_attrs={}), forward=Mock(return_value=42)
        )
        self.engine._model_caller = ModelCaller(self.engine._model)
        reclaimer_patch = patch(f"{_WARMUP_MODULE}.EagerWorkspaceReclaimer", autospec=True)
        self.reclaimer_class = reclaimer_patch.start()
        self.addCleanup(reclaimer_patch.stop)

    def freeze(self) -> None:
        self.engine.warmup(resource_manager=None)

    def call(self, *, is_dummy: bool = False) -> int:
        with (
            patch(
                "tensorrt_llm._torch.pyexecutor.engine.model_call.get_model_extra_attrs",
                return_value={},
            ),
            patch(
                "tensorrt_llm._torch.pyexecutor.engine.model_call.is_trace_enabled",
                return_value=False,
            ),
        ):
            return self.engine._model_forward(is_dummy=is_dummy, attn_metadata=self.metadata)

    def test_forward_scope_and_warmup_bypass(self) -> None:
        with patch.dict(os.environ, {"TRTLLM_RECLAIM_WORKSPACE": "0"}):
            self.freeze()
            self.assertIsNone(self.engine._eager_workspace_reclaimer)
            self.reclaimer_class.assert_not_called()
        with patch.dict(os.environ, {"TRTLLM_RECLAIM_WORKSPACE": "1"}):
            self.freeze()
        self.reclaimer_class.assert_called_once_with(self.metadata)
        self.assertIs(self.engine._eager_workspace_reclaimer, self.reclaimer_class.return_value)
        scope = self.reclaimer_class.return_value.forward
        self.assertEqual(self.call(is_dummy=True), 42)
        scope.assert_not_called()

        def forward(**kwargs: object) -> int:
            scope.return_value.__enter__.assert_called_once()
            return 42

        self.engine._model.forward.side_effect = forward
        self.assertEqual(self.call(), 42)
        scope.assert_called_once_with(self.metadata)
        scope.return_value.__exit__.assert_called_once_with(None, None, None)

    def test_runner_warmup_preserves_moe_owner_on_success_and_failure(self) -> None:
        with (
            patch(f"{_RUNNER_MODULE}.CutlassWorkspaceReclaimer") as factory,
            patch.dict(os.environ, {"TRTLLM_RECLAIM_WORKSPACE": "1"}),
        ):
            factory.side_effect = Mock
            self.engine._initialize_moe_workspace_reclaimer()
            owner = self.engine._moe_workspace_reclaimer
            for fail in (False, False, True):
                with self.subTest(fail=fail):
                    self.engine._warmup = SimpleNamespace(
                        run=Mock(side_effect=RuntimeError("warmup failed") if fail else None)
                    )
                    if fail:
                        with self.assertRaisesRegex(RuntimeError, "warmup failed"):
                            self.engine.warmup(resource_manager=None)
                    else:
                        self.engine.warmup(resource_manager=None)
                    self.assertIs(self.engine._moe_workspace_reclaimer, owner)
            factory.assert_called_once()

    def test_moe_scope_tracks_warmup_profiling_and_serving(self) -> None:
        reclaimer = Mock()
        reclaimer.forward.side_effect = lambda **kwargs: ExitStack()
        self.engine._moe_workspace_reclaimer = reclaimer
        # Dummy forwards include the KV-capacity profiling pass between warmups.
        for is_dummy in (True, True, True, False):
            with self.subTest(is_dummy=is_dummy):
                self.assertEqual(self.call(is_dummy=is_dummy), 42)
                reclaimer.forward.assert_called_once_with(warmup=is_dummy, num_tokens=128)
                reclaimer.reset_mock()

    def test_moe_reclamation_eligibility_and_escape_hatch(self) -> None:
        with (
            patch.object(self.engine, "_eager_workspace_reclaim_supported", True),
            patch(f"{_RUNNER_MODULE}.CutlassWorkspaceReclaimer") as factory,
        ):
            for flag, expected in [("0", False), ("1", True)]:
                with patch.dict(os.environ, {"TRTLLM_RECLAIM_WORKSPACE": flag}):
                    self.engine._initialize_moe_workspace_reclaimer()
                    self.assertEqual(self.engine._moe_workspace_reclaimer is not None, expected)
                    self.freeze()
                    self.assertEqual(self.engine._eager_workspace_reclaimer is not None, expected)
                    if not expected:
                        for warmup in (True, False):
                            self.assertEqual(self.call(is_dummy=warmup), 42)
                        factory.assert_not_called()
                        self.reclaimer_class.assert_not_called()
            factory.assert_called_once()
            for target, name, value in [
                (self.engine._config, "is_spec_decode", True),
                (self.engine._mapping, "cp_size", 2),
                (self.engine, "_eager_workspace_reclaim_supported", False),
                (self.engine._config, "torch_compile_enabled", True),
                (self.engine._graphs, "breakable_cuda_graph_runner", object()),
            ]:
                with patch.object(target, name, value):
                    self.engine._initialize_moe_workspace_reclaimer()
                    self.assertIsNone(self.engine._moe_workspace_reclaimer)
            factory.assert_called_once()

    def test_ineligible_modes_and_workspaces_do_not_create_reclaimer(self) -> None:
        with patch.object(self.warmup, "_eager_workspace_reclaimable", False):
            self.freeze()
        self.assertIsNone(self.engine._eager_workspace_reclaimer)
        self.reclaimer_class.assert_not_called()
        for target, name, value in [
            (self.warmup._config, "is_spec_decode", True),
            (self.warmup._config, "torch_compile_enabled", True),
            (self.warmup._graphs, "breakable_cuda_graph_runner", object()),
            (self.warmup, "sparse_attention_config", object()),
        ]:
            with self.subTest(mode=name), patch.object(target, name, value):
                self.freeze()
                self.assertIsNone(self.engine._eager_workspace_reclaimer)
        with patch.object(self.warmup.mapping, "cp_size", 2):
            self.freeze()
            self.assertIsNone(self.engine._eager_workspace_reclaimer)
        self.metadata.workspace_reclaimable = False
        self.freeze()
        self.assertIsNone(self.engine._eager_workspace_reclaimer)
        self.metadata.workspace_reclaimable = True
        self.metadata.workspace = torch.empty(0, dtype=torch.int8)
        self.freeze()
        self.assertIsNone(self.engine._eager_workspace_reclaimer)

    def test_core_metadata_reclamation_eligibility_and_workspace_replacement(self) -> None:
        from tensorrt_llm._torch.attention.metadata.base import _Registry
        from tensorrt_llm._torch.attention.metadata.core import TrtllmCoreMetadata
        from tensorrt_llm._torch.attention.metadata.draft.base import DraftMetadata

        def _make_core(*, with_draft: bool) -> TrtllmCoreMetadata:
            core = object.__new__(TrtllmCoreMetadata)
            object.__setattr__(core, "_registry", _Registry())
            core.workspace = torch.empty(4096, dtype=torch.int8)
            core.workspace_reclaimable = True
            core.is_cuda_graph = False
            core.context_plan = None
            object.__setattr__(
                core,
                "get_metadata",
                lambda cls: object() if (with_draft and cls is DraftMetadata) else None,
            )
            return core

        core_without_draft = _make_core(with_draft=False)
        self.warmup._metadata.attn_metadata = core_without_draft
        with patch.dict(os.environ, {"TRTLLM_RECLAIM_WORKSPACE": "1"}):
            self.freeze()
        self.reclaimer_class.assert_called_once_with(core_without_draft)
        self.assertIs(self.engine._eager_workspace_reclaimer, self.reclaimer_class.return_value)

        core_with_draft = _make_core(with_draft=True)
        self.warmup._metadata.attn_metadata = core_with_draft
        with patch.dict(os.environ, {"TRTLLM_RECLAIM_WORKSPACE": "1"}):
            self.freeze()
        self.assertIsNone(self.engine._eager_workspace_reclaimer)

        with (
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
            patch("torch.cuda.current_device", return_value=0),
            patch("torch.cuda.current_stream", return_value=object()),
            patch.object(torch.Tensor, "record_stream"),
        ):
            reclaimer = EagerWorkspaceReclaimer(core_without_draft)
            with reclaimer.forward(core_without_draft):
                core_without_draft.workspace.resize_(16384)
            old_workspace = core_without_draft.workspace
            for _ in range(3):
                with reclaimer.forward(core_without_draft):
                    core_without_draft.workspace.resize_(8192)
            self.assertIsNot(core_without_draft.workspace, old_workspace)
            self.assertEqual(core_without_draft.workspace.untyped_storage().nbytes(), 8192)


if __name__ == "__main__":
    unittest.main()
