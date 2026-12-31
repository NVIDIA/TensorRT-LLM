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

import base64
import pickle
import sys
import types
from collections.abc import Iterator
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest
import torch
from torch import nn
from torch.multiprocessing.reductions import rebuild_cuda_tensor, shared_cache

from tensorrt_llm._torch.models.modeling_multimodal_encoder import MultimodalEncoderMixin
from tensorrt_llm.llmapi import rlhf_utils
from tensorrt_llm.llmapi.rlhf_utils import WorkerExtension

pytestmark = pytest.mark.cpu_only


@torch.no_grad()
def test_begin_weight_update_releases_capture_and_prepares_modules() -> None:
    model = nn.Module()
    model.layer = nn.Module()
    model.layer.pre_reload_weights = MagicMock()
    model_engine = SimpleNamespace(
        model=model,
        model_loader=MagicMock(),
        unwrap_compiled_model_for_refit=MagicMock(),
    )
    extension = WorkerExtension.__new__(WorkerExtension)
    extension.engine = SimpleNamespace(model_engine=model_engine)

    extension.begin_weight_update()

    model_engine.unwrap_compiled_model_for_refit.assert_called_once_with()
    model_engine.model_loader.begin_update_weights.assert_called_once_with()
    model.layer.pre_reload_weights.assert_called_once_with()


@pytest.mark.parametrize("table_ready", [None, False, True])
@torch.no_grad()
def test_begin_weight_update_retires_dspark_stage0_graphs(table_ready, monkeypatch) -> None:
    from tensorrt_llm._torch.models.modeling_dspark import DSv4DSparkDraftModel
    from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import (
        CUDAGraphRunner,
        CUDAGraphRunnerConfig,
        KeyType,
    )
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import DecoderRunner
    from tensorrt_llm._torch.pyexecutor.model_engine import ModelEngine
    from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
    from tensorrt_llm.mapping import Mapping

    model = nn.Module()
    model.embedding = nn.Embedding(1, 2)
    model.embedding.weight.fill_(1)
    model.draft_model = nn.Module()
    draft = DSv4DSparkDraftModel.__new__(DSv4DSparkDraftModel)
    nn.Module.__init__(draft)
    draft._stage0_table = model.embedding.weight.detach().clone() if table_ready else None
    draft._stage0_ready = table_ready
    draft._stage0_disabled_for_refit = False
    model.draft_model.dspark_model = draft
    model_engine = ModelEngine.__new__(ModelEngine)
    model_engine._cleanup_done = True
    model_engine.model = model
    model_engine.model_loader = MagicMock()
    model_engine._torch_compile_backend = None
    runner = CUDAGraphRunner(
        CUDAGraphRunnerConfig(
            use_cuda_graph=False,
            cuda_graph_padding_enabled=True,
            cuda_graph_batch_sizes=[1, 2, 4, 8],
            max_cuda_graph_batch_size=8,
            max_beam_width=1,
            max_num_tokens=16,
            num_seq_slots=8,
            spec_config=None,
            use_mrope=False,
            original_max_total_draft_tokens=1,
            enable_attention_dp=False,
            is_encoder_decoder=False,
            batch_size=8,
            mapping=Mapping(),
            dist=None,
        )
    )
    runner.enabled = True
    monkeypatch.setattr(runner, "_can_run_cuda_graph_batch", lambda batch: True)
    draft_key, plain_key = KeyType(1, 1), KeyType(1, 0)
    mixed_key = KeyType(2, 1, num_contexts=1)
    batch_four_key = KeyType(4, 1)
    captures = {key: MagicMock() for key in (draft_key, plain_key, mixed_key, batch_four_key)}
    runner.graphs.update(captures)
    runner.graph_metadata.update(
        {key: {"attn_metadata": object(), "spec_metadata": None} for key in captures}
    )
    runner.graph_outputs.update({key: MagicMock() for key in captures})
    dummy = SimpleNamespace(py_draft_tokens=[0])
    runner.padding_dummy_requests[1] = dummy
    model_engine._runner = MagicMock(spec=DecoderRunner)
    model_engine._runner.cuda_graph_runner = runner
    model_engine._runner.release_graphs.side_effect = runner.clear
    synchronize = MagicMock()
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    extension = WorkerExtension.__new__(WorkerExtension)
    monkeypatch.setattr(
        extension, "engine", SimpleNamespace(model_engine=model_engine), raising=False
    )

    if table_ready:
        table = draft._stage0_table
        reset = captures[draft_key].reset
        reset.side_effect = RuntimeError("could not release graphs")
        with pytest.raises(RuntimeError, match="could not release graphs"):
            extension.begin_weight_update()
        assert draft._stage0_table is table
        assert draft._stage0_ready is True
        assert not draft._stage0_disabled_for_refit
        model_engine.model_loader.begin_update_weights.assert_not_called()
        assert runner.graphs == captures
        reset.side_effect = None
        reset.reset_mock()
        synchronize.reset_mock()

    extension.begin_weight_update()

    assert draft._stage0_table is None
    assert draft._stage0_disabled_for_refit is (table_ready is not None)
    if table_ready is None:
        synchronize.assert_not_called()
        assert runner.graphs == captures
        return
    synchronize.assert_called_once_with()
    assert draft._stage0_ready is False
    captures[draft_key].reset.assert_called_once_with()
    captures[mixed_key].reset.assert_called_once_with()
    assert runner.graphs == {key: captures[key] for key in (plain_key, batch_four_key)}
    assert runner.graph_metadata.keys() == runner.graph_outputs.keys() == runner.graphs.keys()
    captures[batch_four_key].reset.assert_not_called()
    model.embedding.weight.fill_(2)
    model_engine._runner.release_graphs.assert_not_called()

    def run(batch_size):
        batch = ScheduledRequests()
        batch.generation_requests = [
            SimpleNamespace(py_draft_tokens=[0]) for _ in range(batch_size)
        ]
        with runner.pad_batch(batch, resources, runtime_draft_len=1):
            _, _, key = runner.maybe_get_cuda_graph(batch, True, None)
            if key is None:
                return model.embedding(torch.zeros(batch_size, dtype=torch.long))
            assert key == batch_four_key
            if batch_size == 3:
                assert batch.generation_requests[-1] is dummy
            return runner.graphs[key].replay()

    resources = MagicMock()
    captures[batch_four_key].replay.side_effect = lambda: model.embedding(
        torch.zeros(4, dtype=torch.long)
    )
    torch.testing.assert_close(run(1), torch.full((1, 2), 2.0))
    assert captures[batch_four_key].replay.call_count == 0
    torch.testing.assert_close(run(4), torch.full((4, 2), 2.0))
    torch.testing.assert_close(run(3), torch.full((4, 2), 2.0))
    assert captures[batch_four_key].replay.call_count == 2
    resources.get_resource_manager.assert_not_called()


def test_finish_weight_update_invalidates_cache_and_recaptures() -> None:
    resource_manager = object()
    model_engine = SimpleNamespace(
        restore_compiled_model_after_refit=MagicMock(),
    )
    engine = SimpleNamespace(
        model_engine=model_engine,
        resource_manager=resource_manager,
        reset_prefix_cache=MagicMock(),
    )
    extension = WorkerExtension.__new__(WorkerExtension)
    extension.engine = engine

    with patch("torch.cuda.synchronize") as synchronize:
        extension.finish_weight_update()

    engine.reset_prefix_cache.assert_called_once_with()
    synchronize.assert_called_once_with()
    model_engine.restore_compiled_model_after_refit.assert_called_once_with(resource_manager)


def _set_votes(executor: SimpleNamespace, votes: list[tuple[bool, bool]] | None) -> None:
    executor.dist = SimpleNamespace(
        world_size=len(votes or [()]), mapping=None, allgather=MagicMock(return_value=votes)
    )


def _refresh_graphs_after_refit(
    executor: SimpleNamespace,
    votes: list[tuple[bool, bool]] | None = None,
    failed: bool = False,
) -> None:
    from tensorrt_llm._torch.pyexecutor import py_executor

    _set_votes(executor, votes)
    with (
        patch("torch.cuda.current_stream"),
        patch("torch.cuda.stream", return_value=nullcontext()),
        patch.object(py_executor, "distributed_warmup_guard", return_value=nullcontext()),
    ):
        py_executor.PyExecutor.refresh_cuda_graphs_after_refit(executor, failed=failed)


def _make_refit_executor(moved: bool, kv_owner: str | None = None) -> SimpleNamespace:
    """Build an executor stub.

    ``kv_owner`` names the owner of its KV pages. ``"parked"`` parks runtime memory instead.
    """
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    model_engine = MagicMock()
    model_engine.take_cuda_graph_state_moved.return_value = moved
    executor = SimpleNamespace(
        model_engine=model_engine,
        resource_manager=MagicMock(),
        active_requests=[object()] if kv_owner == "request" else [],
        _transfer_held_failures={1: object()} if kv_owner == "failed_transfer" else {},
        disagg=SimpleNamespace(has_retiring_gen_receives=kv_owner == "receive"),
        _num_inflight_kv_transfers=lambda: int(kv_owner == "send"),
        _has_pending_connector_transfers=lambda: kv_owner == "connector",
        _sleeping_memory_tags={"model"} if kv_owner == "parked" else set(),
        cuda_graph_recapture_pending=False,
        _cuda_graph_release_pending=False,
        _enable_remote_tail_adp=False,
        _initialize_remote_tail_adp=MagicMock(),
        _reset_adp_packed_sync_for_warmup=MagicMock(),
        execution_stream=MagicMock(),
        warmup_scope=nullcontext,
    )
    executor._kv_pages_in_use = lambda: PyExecutor._kv_pages_in_use(executor)
    executor._zero_kv_cache_after_failed_recapture = partial(
        PyExecutor._zero_kv_cache_after_failed_recapture, executor
    )
    return executor


@pytest.mark.parametrize(
    "moved,kv_owner,recaptures",
    [
        (True, None, 1),
        (False, None, 0),
        (True, "request", 0),
        (True, "send", 0),
        (True, "failed_transfer", 0),
        (True, "receive", 0),
        (True, "connector", 0),
        (True, "parked", 0),
    ],
)
def test_refit_that_moves_graph_state_releases_and_recaptures(
    moved: bool, kv_owner: str | None, recaptures: int
) -> None:
    """The executor releases stale graphs. It captures only when no KV page is in use."""
    executor = _make_refit_executor(moved, kv_owner)

    _refresh_graphs_after_refit(executor)

    engine = executor.model_engine
    assert engine.release_cuda_graphs_for_refit.call_count == int(moved)
    assert engine.recapture_cuda_graphs_after_refit.call_count == recaptures


@pytest.mark.parametrize(
    "ranks,recaptures",
    [
        ([(False, None), (True, None)], 1),
        ([(True, None), (True, "request")], 0),
        ([(True, None), (False, "failed_refit")], 0),
    ],
    ids=["one_rank_moved", "one_rank_busy", "one_rank_failed"],
)
def test_ranks_agree_on_graph_release_and_recapture(
    ranks: list[tuple[bool, str | None]], recaptures: int
) -> None:
    """Every rank acts on the votes of all ranks, not only on its own state."""
    votes = [(moved, kv_owner is None) for moved, kv_owner in ranks]
    for (moved, kv_owner), vote in zip(ranks, votes, strict=True):
        executor = _make_refit_executor(moved, kv_owner)

        _refresh_graphs_after_refit(executor, votes, failed=kv_owner == "failed_refit")

        executor.dist.allgather.assert_called_once_with(vote)
        engine = executor.model_engine
        assert engine.release_cuda_graphs_for_refit.call_count == 1
        assert engine.recapture_cuda_graphs_after_refit.call_count == recaptures


def test_idle_refit_recaptures_graphs_that_a_busy_refit_released() -> None:
    """A later idle refit captures the graphs, also when it moves no memory."""
    executor = _make_refit_executor(moved=True, kv_owner="request")
    executor._enable_remote_tail_adp = True
    engine = executor.model_engine

    _refresh_graphs_after_refit(executor)
    engine.recapture_cuda_graphs_after_refit.assert_not_called()
    # Queueing needs the reserved idle row while batches run eagerly.
    executor._initialize_remote_tail_adp.assert_called_once_with()

    executor.active_requests = []
    engine.take_cuda_graph_state_moved.return_value = False
    for _ in range(2):
        _refresh_graphs_after_refit(executor)
    engine.release_cuda_graphs_for_refit.assert_called_once_with(executor.resource_manager)
    engine.recapture_cuda_graphs_after_refit.assert_called_once_with(executor.resource_manager)


def test_failed_graph_release_runs_again_at_the_next_refresh() -> None:
    """The next refresh repeats the release, although no module sets its mark again."""
    executor = _make_refit_executor(moved=True)
    engine = executor.model_engine
    engine.release_cuda_graphs_for_refit.side_effect = [RuntimeError("release failed"), True]

    with pytest.raises(RuntimeError, match="release failed"):
        _refresh_graphs_after_refit(executor)
    engine.recapture_cuda_graphs_after_refit.assert_not_called()
    # WorkerExtension.reset_prefix_cache reads this flag.
    assert executor.cuda_graph_recapture_pending

    engine.take_cuda_graph_state_moved.return_value = False
    for _ in range(2):
        _refresh_graphs_after_refit(executor)
    assert engine.release_cuda_graphs_for_refit.call_count == 2
    engine.recapture_cuda_graphs_after_refit.assert_called_once_with(executor.resource_manager)


@pytest.mark.parametrize("zero_error", [None, RuntimeError("zero-fill failed")])
def test_failed_recapture_zeroes_the_kv_cache(zero_error: Exception | None) -> None:
    """The caller gets the capture error, also if the zero-fill fails."""
    executor = _make_refit_executor(moved=True)
    recapture = executor.model_engine.recapture_cuda_graphs_after_refit
    recapture.side_effect = RuntimeError("capture failed")
    kv_cache_manager = executor.resource_manager.get_resource_manager.return_value
    zero_fill = kv_cache_manager.check_invalid_values_in_kv_cache
    zero_fill.side_effect = zero_error

    with pytest.raises(RuntimeError, match="capture failed"):
        _refresh_graphs_after_refit(executor)

    zero_fill.assert_called_once_with(fill_with_zero=True, scan=False)
    assert executor.cuda_graph_recapture_pending

    # The next refresh releases the partial set of graphs before the capture.
    recapture.side_effect = None
    executor.model_engine.take_cuda_graph_state_moved.return_value = False
    _refresh_graphs_after_refit(executor)
    assert executor.model_engine.release_cuda_graphs_for_refit.call_count == 2
    assert not executor.cuda_graph_recapture_pending


def test_busy_refit_restores_no_idle_row_in_parked_memory() -> None:
    executor = _make_refit_executor(moved=True, kv_owner="parked")
    executor._enable_remote_tail_adp = True

    _refresh_graphs_after_refit(executor)

    executor._initialize_remote_tail_adp.assert_not_called()


@pytest.mark.parametrize(
    "parked,moves,votes,rejected",
    [
        (True, True, None, True),
        (True, False, None, False),
        (False, True, None, False),
        # One rank has parked memory, and a different rank has the B12x layers.
        (True, False, [(True, False), (False, True)], True),
    ],
)
def test_finalize_is_rejected_on_parked_memory(
    parked: bool, moves: bool, votes: list[tuple[bool, bool]] | None, rejected: bool
) -> None:
    """Only a model that must capture its graphs again rejects parked memory."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    executor = _make_refit_executor(moved=False, kv_owner="parked" if parked else None)
    executor.model_engine.refit_moves_cuda_graph_state.return_value = moves
    _set_votes(executor, votes)

    with pytest.raises(RuntimeError, match="Resume all") if rejected else nullcontext():
        PyExecutor.check_memory_for_refit_finalize(executor)

    if votes is not None:
        executor.dist.allgather.assert_called_once_with((parked, moves))


class _Encoder(MultimodalEncoderMixin, nn.Module):
    def __init__(self) -> None:
        nn.Module.__init__(self)
        self._blocks_graph_runner = MagicMock()


def test_model_engine_replaces_graphs_without_full_warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    """The engine frees the dummies before each step and captures only what it released.

    It keeps the encoder graphs, because only the engine setup captures them.
    """
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import DecoderRunner
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.graphs import DecoderCudaGraphs
    from tensorrt_llm._torch.pyexecutor.model_engine import ModelEngine
    from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend

    calls = MagicMock()
    monkeypatch.setattr(torch.cuda, "synchronize", calls.synchronize)
    graph_runner = calls.graph_runner
    # Prefill graphs can exist without decode graphs.
    graph_runner.graphs = {}
    graph_runner.enabled = False
    runner = DecoderRunner.__new__(DecoderRunner)
    runner._config = SimpleNamespace(prefill_cuda_graph_backend=PrefillCudaGraphBackend.DISABLED)
    runner._graphs = calls.graphs
    runner._graphs.cuda_graph_runner = graph_runner
    runner._graphs.skip_capture_warmup_requested = True
    runner._graphs.capture_as_configured = partial(
        DecoderCudaGraphs.capture_as_configured, runner._graphs
    )
    runner._warmup = calls.warmup
    runner._host_uploader = runner._h2d_cache = None
    engine = ModelEngine.__new__(ModelEngine)
    engine._cleanup_done = True
    engine._runner = runner
    engine._torch_compile_backend = None
    engine._metrics = {}
    engine.warmup_scope = nullcontext
    encoder = _Encoder()
    encoder_graphs = encoder._blocks_graph_runner
    engine.model = nn.Sequential(nn.Identity(), nn.Identity(), encoder)
    assert not engine.refit_moves_cuda_graph_state()
    engine.model[0].clear_blocks_cuda_graph = MagicMock()
    engine.model[1].refit_moves_cuda_graph_state = True
    engine.model[1].cuda_graph_state_moved = True
    # Without decode and prefill graphs, a move is of no interest.
    assert not engine.refit_moves_cuda_graph_state()
    assert not engine.take_cuda_graph_state_moved()
    runner._config.prefill_cuda_graph_backend = PrefillCudaGraphBackend.BREAKABLE
    engine.model[1].cuda_graph_state_moved = True
    resources = MagicMock()
    resources.get_resource_manager.return_value.is_estimating_kv_cache = False

    assert engine.refit_moves_cuda_graph_state()
    assert engine.take_cuda_graph_state_moved()
    assert not engine.take_cuda_graph_state_moved()

    assert engine.release_cuda_graphs_for_refit(resources)
    assert calls.mock_calls == [
        call.synchronize(),
        call.graph_runner.release_padding_dummies(resources),
        call.graphs.release(release_nccl_window_owners=True),
    ]
    engine.model[0].clear_blocks_cuda_graph.assert_called_once()
    assert encoder._blocks_graph_runner is encoder_graphs
    encoder_graphs.clear.assert_not_called()

    calls.reset_mock()
    engine.recapture_cuda_graphs_after_refit(resources)
    assert calls.mock_calls == [
        call.graph_runner.release_padding_dummies(resources),
        call.graphs.warmup_and_capture(
            resources, allow_single_pass=True, warm_up_before_capture=False
        ),
        call.graph_runner.preallocate_padding_dummies(resources),
    ]

    engine._runner = None
    assert not engine.release_cuda_graphs_for_refit(resources)


@torch.no_grad()
def test_finalize_weight_update_refreshes_post_load_state() -> None:
    model = nn.Module()
    model.norm = nn.Module()
    model.norm._fused_norm_weight = torch.tensor([0.5, 1.0], dtype=torch.bfloat16)

    def post_load_weights() -> None:
        model.norm._fused_norm_weight = torch.tensor([1.5, 2.0], dtype=torch.bfloat16)

    model.norm.post_load_weights = post_load_weights
    model_loader = MagicMock()
    extension = WorkerExtension.__new__(WorkerExtension)
    extension.engine = SimpleNamespace(
        model_engine=SimpleNamespace(model=model, model_loader=model_loader)
    )

    extension.finalize_weight_update()

    model_loader.finalize_update_weights.assert_called_once_with()

    torch.testing.assert_close(
        model.norm._fused_norm_weight,
        torch.tensor([1.5, 2.0], dtype=torch.bfloat16),
        atol=0.0,
        rtol=0.0,
    )


def _make_worker_extension(device_id: int = 0) -> tuple[WorkerExtension, nn.Module, MagicMock]:
    model = nn.Module()
    model_loader = MagicMock()
    model_engine = SimpleNamespace(
        model=model,
        model_loader=model_loader,
        unwrap_compiled_model_for_refit=MagicMock(),
        restore_compiled_model_after_refit=MagicMock(),
    )
    extension = WorkerExtension()
    extension.device_id = device_id
    extension.engine = SimpleNamespace(
        model_engine=model_engine,
        control_action=lambda drain=True: nullcontext(),
        invalidate_multimodal_encoder_cache=MagicMock(),
        reset_prefix_cache=MagicMock(),
        check_memory_for_refit_finalize=MagicMock(),
        refresh_cuda_graphs_after_refit=MagicMock(),
        cuda_graph_recapture_pending=False,
        resource_manager=object(),
    )
    return extension, model, model_loader


def _refit_with_nonfinite_check_off(extension: WorkerExtension) -> None:
    extension.engine.sampler = SimpleNamespace(fail_nonfinite_logits=False)
    with (
        patch("torch.cuda.synchronize"),
        patch("torch.cuda.ipc_collect"),
        patch("torch.cuda.empty_cache"),
    ):
        extension.update_weights(None)


def test_a_finalized_refit_turns_the_nonfinite_logits_check_on() -> None:
    extension, _, _ = _make_worker_extension()

    _refit_with_nonfinite_check_off(extension)

    assert extension.engine.sampler.fail_nonfinite_logits
    extension.engine.refresh_cuda_graphs_after_refit.assert_called_once_with(failed=False)


@pytest.mark.parametrize("failing_step", ["begin", "finalize", "restore"])
def test_a_failed_refit_joins_the_graph_refresh_and_leaves_the_nonfinite_logits_check_off(
    failing_step: str,
) -> None:
    extension, _, model_loader = _make_worker_extension()
    model_engine = extension.engine.model_engine
    failing = {
        "begin": model_engine.unwrap_compiled_model_for_refit,
        "finalize": model_loader.finalize_update_weights,
        "restore": model_engine.restore_compiled_model_after_refit,
    }[failing_step]
    failing.side_effect = RuntimeError("refit failed")

    with pytest.raises(RuntimeError, match="refit failed"):
        _refit_with_nonfinite_check_off(extension)

    assert not extension.engine.sampler.fail_nonfinite_logits
    # The refresh is collective, so a failed rank must join it.
    extension.engine.refresh_cuda_graphs_after_refit.assert_called_once_with(failed=True)


def test_a_refit_rejected_on_parked_memory_can_finish_later() -> None:
    extension, model, model_loader = _make_worker_extension()
    model.first_pre_reload_weights = True
    extension.engine.check_memory_for_refit_finalize.side_effect = [RuntimeError("parked"), None]

    with pytest.raises(RuntimeError, match="parked"):
        _refit_with_nonfinite_check_off(extension)
    model_loader.abort_update_weights.assert_not_called()

    _refit_with_nonfinite_check_off(extension)
    model_loader.finalize_update_weights.assert_called_once_with()
    # The second call continues the session and does not start a new one.
    model_loader.begin_update_weights.assert_not_called()


@pytest.mark.parametrize("pending", [False, True])
def test_prefix_cache_reset_captures_graphs_that_a_busy_refit_released(pending: bool) -> None:
    extension, _, _ = _make_worker_extension()
    extension.engine.cuda_graph_recapture_pending = pending

    extension.reset_prefix_cache()

    extension.engine.reset_prefix_cache.assert_called_once_with()
    assert extension.engine.refresh_cuda_graphs_after_refit.call_count == int(pending)


def _make_cuda_handle_args(
    *,
    tensor_cls: object = torch.Tensor,
    tensor_size: object = None,
    tensor_stride: object = (2, 1),
    tensor_offset: int = 0,
    storage_cls: object = torch.storage.TypedStorage,
    dtype: object = torch.bfloat16,
    storage_device: int = 99,
    storage_handle: bytes | None = b"\x01" * 64,
    storage_size_bytes: int = 16,
    requires_grad: bool = False,
    ref_counter_handle: bytes | None = b"\xee" * 64,
    ref_counter_offset: int = 0,
    event_handle: bytes | None = b"\xdd" * 64,
) -> tuple:
    has_storage = storage_handle is not None and storage_size_bytes > 0
    return (
        tensor_cls,
        torch.Size([2, 2]) if tensor_size is None else tensor_size,
        tensor_stride,
        tensor_offset,
        storage_cls,
        dtype,
        storage_device,
        storage_handle,
        storage_size_bytes if has_storage else 0,
        0,
        requires_grad,
        ref_counter_handle if has_storage else None,
        ref_counter_offset,
        event_handle if has_storage else None,
        False if has_storage else None,
    )


def _assert_update_weights_rejected(
    payload_obj: object = None,
    *,
    payload_bytes: bytes | None = None,
    protocol: int = 4,
    match: str | None = None,
) -> None:
    extension, model, model_loader = _make_worker_extension()
    device_uuid = "GPU-test-uuid"
    raw = pickle.dumps(payload_obj, protocol=protocol) if payload_bytes is None else payload_bytes
    serialized = base64.b64encode(raw).decode("ascii")

    with (
        patch("tensorrt_llm.llmapi.rlhf_utils.get_device_uuid", return_value=device_uuid),
        patch("torch.cuda._lazy_init") as mock_cuda_init,
        patch.object(torch.storage.TypedStorage, "_new_shared_cuda") as mock_open,
        patch.object(torch.storage.TypedStorage, "__init__") as mock_storage_init,
        pytest.raises(ValueError, match=match),
    ):
        extension.update_weights({device_uuid: serialized})

    mock_cuda_init.assert_not_called()
    mock_open.assert_not_called()
    mock_storage_init.assert_not_called()
    model_loader.abort_update_weights.assert_called_once_with()
    model_loader.reload.assert_not_called()
    assert not hasattr(model, "first_pre_reload_weights")


class _EagerRebuildHandle:
    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        return (rebuild_cuda_tensor, _make_cuda_handle_args(storage_handle=b"\x77" * 64))


class _EagerStorageAllocation:
    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        return (torch.storage.TypedStorage, (4,))


@pytest.fixture
def cpu_ipc_reconstruction() -> Iterator[SimpleNamespace]:
    device_uuid = "GPU-test-uuid"
    seen_devices: list[int] = []
    seen_handles: list[tuple[bytes, bytes, bytes]] = []

    def fake_new_shared_cuda(
        device: int,
        storage_handle: bytes,
        _storage_size_bytes: int,
        _storage_offset_bytes: int,
        ref_counter_handle: bytes,
        _ref_counter_offset: int,
        event_handle: bytes,
        _event_sync_required: bool,
    ) -> torch.UntypedStorage:
        seen_devices.append(device)
        seen_handles.append((storage_handle, ref_counter_handle, event_handle))
        return torch.UntypedStorage(32)

    with (
        patch.dict(shared_cache, clear=True),
        patch("tensorrt_llm.llmapi.rlhf_utils.get_device_uuid", return_value=device_uuid),
        patch("torch.cuda._lazy_init"),
        patch("torch.cuda.ipc_collect"),
        patch.object(
            torch.storage.TypedStorage,
            "_new_shared_cuda",
            side_effect=fake_new_shared_cuda,
        ),
        patch.object(torch.storage.TypedStorage, "_release_ipc_counter"),
    ):
        yield SimpleNamespace(
            device_uuid=device_uuid,
            seen_devices=seen_devices,
            seen_handles=seen_handles,
        )


@pytest.mark.parametrize("protocol", [3, 4, 5])
@pytest.mark.parametrize("tensor_cls", [torch.Tensor, nn.Parameter])
def test_update_weights_accepts_serialized_cuda_ipc_handles(
    protocol: int,
    tensor_cls: type,
    cpu_ipc_reconstruction: SimpleNamespace,
) -> None:
    extension, model, model_loader = _make_worker_extension(device_id=3)
    dtypes = [
        torch.bfloat16,
        torch.float16,
        torch.float32,
        torch.float8_e4m3fn,
        torch.uint8,
        torch.int8,
    ]
    shapes_and_strides = [
        (torch.Size([]), ()),
        (torch.Size([4]), (1,)),
        (torch.Size([2, 2]), (1, 2)),
        (torch.Size([1, 2, 2]), (4, 2, 1)),
        (torch.Size([1, 1, 2, 2]), (4, 4, 2, 1)),
        (torch.Size([0, 2]), (2, 1)),
    ]
    handles = []
    expected_handles = []
    for index, dtype in enumerate(dtypes):
        storage_handle = bytes([index + 1]) * 64
        ref_counter_handle = bytes([0x80 + index]) * 64
        event_handle = bytes([0xC0 + index]) * 64
        expected_handles.append((storage_handle, ref_counter_handle, event_handle))
        shape, stride = shapes_and_strides[index]
        tensor_offset = 1 if index == 2 else 0
        requires_grad = index == 2
        args = _make_cuda_handle_args(
            tensor_cls=tensor_cls,
            tensor_size=shape,
            tensor_stride=stride,
            tensor_offset=tensor_offset,
            dtype=dtype,
            storage_device=-1 if index == 0 else 99,
            storage_handle=storage_handle,
            storage_size_bytes=2**31 if index == 0 else 32,
            requires_grad=requires_grad,
            ref_counter_handle=ref_counter_handle,
            ref_counter_offset=1000 if index == 0 else 0,
            event_handle=event_handle,
        )
        handles.append((f"layer.{index}.weight", (rebuild_cuda_tensor, args)))

    serialized = base64.b64encode(pickle.dumps(handles, protocol=protocol)).decode("ascii")
    extension.update_weights({cpu_ipc_reconstruction.device_uuid: serialized})

    model_loader.begin_update_weights.assert_called_once_with()
    model_loader.reload.assert_called_once()
    model_loader.abort_update_weights.assert_not_called()
    assert hasattr(model, "first_pre_reload_weights")
    assert cpu_ipc_reconstruction.seen_devices == [3] * len(dtypes)
    assert cpu_ipc_reconstruction.seen_handles == expected_handles
    reloaded_weights = model_loader.reload.call_args.args[1]
    assert len(reloaded_weights) == len(dtypes)
    for index, dtype in enumerate(dtypes):
        tensor = reloaded_weights[f"layer.{index}.weight"]
        assert isinstance(tensor, tensor_cls)
        assert tensor.dtype == dtype
        assert tensor.shape == shapes_and_strides[index][0]
        assert tensor.stride() == shapes_and_strides[index][1]
        assert tensor.storage_offset() == (1 if index == 2 else 0)
        assert tensor.requires_grad is (index == 2)


@pytest.mark.parametrize("protocol", [0, 1, 4])
def test_update_weights_accepts_empty_and_zero_size_handles_across_protocols(
    protocol: int,
) -> None:
    device_uuid = "GPU-test-uuid"
    handles = [
        (
            "layer.0.empty",
            (
                rebuild_cuda_tensor,
                _make_cuda_handle_args(
                    tensor_size=torch.Size([0]),
                    tensor_stride=(1,),
                    storage_handle=None,
                ),
            ),
        ),
        (
            "layer.1.empty_param",
            (
                rebuild_cuda_tensor,
                _make_cuda_handle_args(
                    tensor_cls=nn.Parameter,
                    tensor_size=torch.Size([0, 2]),
                    tensor_stride=(2, 1),
                    dtype=torch.float16,
                    storage_handle=None,
                    requires_grad=True,
                ),
            ),
        ),
    ]
    orig_typed_storage_init = torch.storage.TypedStorage.__init__
    seen_devices = []

    def fake_typed_storage_init(
        self: torch.storage.TypedStorage,
        *args: object,
        device: object = None,
        **kwargs: object,
    ) -> None:
        if device is not None:
            seen_devices.append(device)
            device = "cpu"
        orig_typed_storage_init(self, *args, device=device, **kwargs)

    extension, _model, model_loader = _make_worker_extension(device_id=3)
    with (
        patch("tensorrt_llm.llmapi.rlhf_utils.get_device_uuid", return_value=device_uuid),
        patch("torch.cuda.ipc_collect"),
        patch.object(torch.storage.TypedStorage, "__init__", fake_typed_storage_init),
    ):
        for payload in ([], handles):
            serialized = base64.b64encode(pickle.dumps(payload, protocol=protocol)).decode("ascii")
            extension.update_weights({device_uuid: serialized})

    assert model_loader.reload.call_count == 2
    assert model_loader.reload.call_args_list[0].args[1] == {}
    reloaded = model_loader.reload.call_args_list[1].args[1]
    assert seen_devices == [3, 3]
    for name, expected in (
        ("layer.0.empty", (torch.Tensor, torch.Size([0]), torch.bfloat16, False)),
        ("layer.1.empty_param", (nn.Parameter, torch.Size([0, 2]), torch.float16, True)),
    ):
        tensor = reloaded[name]
        assert (type(tensor), tensor.shape, tensor.dtype, tensor.requires_grad) == expected
    model_loader.abort_update_weights.assert_not_called()


@pytest.mark.parametrize("protocol", [2, 4])
def test_update_weights_rejects_unlisted_torch_module_without_resolving(
    monkeypatch: pytest.MonkeyPatch,
    protocol: int,
) -> None:
    module_name = "torch_neutral_probe_mod"
    seed_module = types.ModuleType(module_name)

    class _SampleSymbol:
        pass

    _SampleSymbol.__module__ = module_name
    _SampleSymbol.__qualname__ = "_SampleSymbol"
    seed_module._SampleSymbol = _SampleSymbol
    monkeypatch.setitem(sys.modules, module_name, seed_module)
    payload_bytes = pickle.dumps([_SampleSymbol], protocol=protocol)

    lookups: list[str] = []
    probe_module = types.ModuleType(module_name)
    probe_module.__getattr__ = lambda attr: (lookups.append(attr), object())[1]
    monkeypatch.setitem(sys.modules, module_name, probe_module)

    _assert_update_weights_rejected(
        payload_bytes=payload_bytes,
        match=r"Import torch_neutral_probe_mod \| _SampleSymbol is not allowed",
    )

    assert lookups == []


@pytest.mark.parametrize(
    "payload_obj",
    [
        pytest.param([_EagerRebuildHandle()], id="eager_rebuild_cuda_tensor"),
        pytest.param([_EagerStorageAllocation()], id="eager_typed_storage"),
    ],
)
def test_update_weights_blocks_reconstruction_during_deserialization(
    payload_obj: list[object],
) -> None:
    _assert_update_weights_rejected(payload_obj, match="Unsupported REDUCE")


@pytest.mark.parametrize(
    ("payload_obj", "match"),
    [
        pytest.param(
            [(123, (rebuild_cuda_tensor, _make_cuda_handle_args()))],
            "must be a str",
            id="non_str_name",
        ),
        pytest.param(
            [("weight", (torch.Tensor, (0,) * 15))],
            "disallowed callable",
            id="disallowed_callable",
        ),
        pytest.param(
            [("weight", (rebuild_cuda_tensor, (torch.Tensor,) * 7))],
            "invalid args length",
            id="wrong_args_length",
        ),
        pytest.param(
            [
                (
                    "weight",
                    (
                        rebuild_cuda_tensor,
                        _make_cuda_handle_args(tensor_cls=torch.storage.TypedStorage),
                    ),
                )
            ],
            "disallowed tensor class",
            id="disallowed_tensor_cls",
        ),
        pytest.param(
            [("weight", (rebuild_cuda_tensor, _make_cuda_handle_args(storage_cls=torch.Tensor)))],
            "disallowed storage class",
            id="disallowed_storage_cls",
        ),
        pytest.param(
            [("weight", (rebuild_cuda_tensor, _make_cuda_handle_args(dtype="invalid")))],
            "invalid metadata",
            id="invalid_dtype",
        ),
        pytest.param(
            [
                (
                    "valid_first",
                    (rebuild_cuda_tensor, _make_cuda_handle_args(storage_handle=b"\x55" * 64)),
                ),
                ("invalid_second", (torch.Tensor, (0,) * 15)),
            ],
            "disallowed callable",
            id="valid_entry_before_invalid_entry",
        ),
        pytest.param(
            [
                (
                    "valid_first",
                    (rebuild_cuda_tensor, _make_cuda_handle_args(storage_handle=b"\x56" * 64)),
                ),
                (
                    "rank_mismatch_second",
                    (
                        rebuild_cuda_tensor,
                        _make_cuda_handle_args(
                            tensor_size=torch.Size([2, 2]),
                            tensor_stride=(2,),
                            storage_handle=b"\x57" * 64,
                        ),
                    ),
                ),
            ],
            "invalid metadata",
            id="valid_entry_before_rank_mismatch_entry",
        ),
        pytest.param(
            [("weight", (rebuild_cuda_tensor, _make_cuda_handle_args(tensor_cls=[])))],
            "disallowed tensor class",
            id="unhashable_tensor_cls",
        ),
        pytest.param(
            [
                (
                    "weight",
                    (
                        rebuild_cuda_tensor,
                        _make_cuda_handle_args(
                            tensor_size=torch.Size([2, 2]),
                            tensor_stride=(2, 1),
                            storage_handle=None,
                        ),
                    ),
                )
            ],
            "invalid metadata",
            id="nonempty_shape_without_storage",
        ),
        *[
            pytest.param(
                [
                    (
                        "valid_first",
                        (rebuild_cuda_tensor, _make_cuda_handle_args(storage_handle=b"\x58" * 64)),
                    ),
                    (
                        f"missing_{field}",
                        (
                            rebuild_cuda_tensor,
                            _make_cuda_handle_args(storage_handle=b"\x59" * 64, **{field: None}),
                        ),
                    ),
                ],
                "invalid metadata",
                id=f"valid_entry_before_missing_{field}",
            )
            for field in ("ref_counter_handle", "event_handle")
        ],
        pytest.param(
            [("weight", (rebuild_cuda_tensor, _make_cuda_handle_args(tensor_size=(True, 2))))],
            "invalid metadata",
            id="bool_tensor_size",
        ),
        pytest.param(
            [("weight", (rebuild_cuda_tensor, _make_cuda_handle_args(tensor_offset=-1)))],
            "invalid metadata",
            id="negative_tensor_offset",
        ),
        pytest.param(
            [("weight", (rebuild_cuda_tensor, _make_cuda_handle_args(requires_grad=1)))],
            "invalid metadata",
            id="non_bool_requires_grad",
        ),
        pytest.param(
            [("weight", (rebuild_cuda_tensor, _make_cuda_handle_args(storage_handle="x")))],
            "invalid metadata",
            id="non_bytes_storage_handle",
        ),
        pytest.param(
            [("weight", (rebuild_cuda_tensor, _make_cuda_handle_args(ref_counter_offset=-1)))],
            "invalid metadata",
            id="negative_ref_counter_offset",
        ),
        pytest.param(
            [
                (
                    "weight",
                    (
                        rebuild_cuda_tensor,
                        _make_cuda_handle_args(
                            tensor_size=(sys.maxsize + 1,),
                            tensor_stride=(1,),
                        ),
                    ),
                )
            ],
            "invalid metadata",
            id="overflow_tensor_size",
        ),
        pytest.param(
            [
                (
                    "weight",
                    (
                        rebuild_cuda_tensor,
                        _make_cuda_handle_args(
                            tensor_size=(1,),
                            tensor_stride=(sys.maxsize + 1,),
                        ),
                    ),
                )
            ],
            "invalid metadata",
            id="overflow_tensor_stride",
        ),
    ],
)
def test_update_weights_rejects_invalid_handle_metadata_before_reconstruction(
    payload_obj: list[object],
    match: str,
) -> None:
    _assert_update_weights_rejected(payload_obj, match=match)


@pytest.mark.parametrize(
    ("payload_bytes", "match"),
    [
        pytest.param(
            pickle.dumps({}, protocol=4), "unsupported pickle opcode", id="unsupported_opcode"
        ),
        pytest.param(b"\x80\x04h\x00.", "pickle is malformed", id="missing_memo"),
        pytest.param(b"\x80\x04a.", "pickle is malformed", id="append_underflow"),
        pytest.param(
            b"\x80\x04\x95\xff\x00\x00\x00\x00\x00\x00\x00].",
            "pickle is malformed",
            id="oversized_frame",
        ),
        pytest.param(
            b"\x80\x04\x95\x01\x00\x00\x00\x00\x00\x00\x00K\x01.",
            "pickle is malformed",
            id="frame_crossing",
        ),
        pytest.param(
            pickle.dumps([], protocol=4) + b"\x00",
            "pickle is malformed",
            id="trailing_bytes_after_stop",
        ),
        pytest.param(
            b"\x80\x04\x8c\x05torch\x8c\x04Size\x93J\xff\xff\xff\xff\x85\x85R.",
            "Unsupported REDUCE",
            id="negative_size_reduce",
        ),
        pytest.param(
            b"ctorch extra\nTensor\n.",
            "pickle is malformed",
            id="global_module_with_space",
        ),
        pytest.param(
            b"\x80\x04]((K\x01ee.",
            "pickle is malformed",
            id="appends_across_enclosing_mark",
        ),
        pytest.param(
            b"\x80\x04\x8c\x05torch\x8c\x04Size\x93\x8a\x09\x00\x00\x00\x00\x00\x00\x00\x80\x00\x85\x85R.",
            "Unsupported REDUCE",
            id="overflow_size_reduce",
        ),
    ],
)
def test_update_weights_rejects_malformed_pickle_streams(
    payload_bytes: bytes,
    match: str,
) -> None:
    _assert_update_weights_rejected(payload_bytes=payload_bytes, match=match)


class _SizeRef:
    def __init__(self, dims: object) -> None:
        self._dims = dims

    def __reduce__(self) -> tuple[object, tuple[object]]:
        return (torch.Size, (self._dims,))


def test_update_weights_accepts_high_rank_and_deduplicates_shared_dimensions(
    cpu_ipc_reconstruction: SimpleNamespace,
) -> None:
    extension, _model, model_loader = _make_worker_extension(device_id=3)
    high_rank_dims = (1,) * 65
    high_rank_handles = [
        (
            "layer.0.weight",
            (
                rebuild_cuda_tensor,
                _make_cuda_handle_args(
                    tensor_cls=nn.Parameter,
                    tensor_size=torch.Size(high_rank_dims),
                    tensor_stride=high_rank_dims,
                    storage_handle=b"\x01" * 64,
                ),
            ),
        )
    ]
    serialized = base64.b64encode(pickle.dumps(high_rank_handles, protocol=4)).decode("ascii")
    extension.update_weights({cpu_ipc_reconstruction.device_uuid: serialized})

    model_loader.reload.assert_called_once()
    tensor = model_loader.reload.call_args.args[1]["layer.0.weight"]
    assert isinstance(tensor, nn.Parameter)
    assert tensor.shape == torch.Size(high_rank_dims)
    assert tensor.stride() == high_rank_dims

    shared_dims = (1, 2, 2)
    shared_stride = (4, 2, 1)
    first_size = _SizeRef(shared_dims)
    size_refs = (first_size, _SizeRef(shared_dims), _SizeRef(first_size))
    small_handles = [
        (
            f"layer.{index}.weight",
            (
                rebuild_cuda_tensor,
                _make_cuda_handle_args(
                    tensor_size=size_ref,
                    tensor_stride=shared_stride,
                    storage_handle=bytes([index + 10]) * 64,
                ),
            ),
        )
        for index, size_ref in enumerate(size_refs)
    ]
    small_serialized = base64.b64encode(pickle.dumps(small_handles, protocol=4)).decode("ascii")

    decoded = rlhf_utils._deserialize_ipc_weight_handles(small_serialized)
    first_decoded_size = decoded[0][1][1][1]
    assert first_decoded_size == torch.Size(shared_dims)
    assert all(entry[1][1][1] is first_decoded_size for entry in decoded)
    assert all(entry[1][1][2] == shared_stride for entry in decoded)

    orig_scan = rlhf_utils._scan_nonneg_int_tuple
    scanned_elements = 0

    def count_scanned_elements(value: tuple[object, ...]) -> tuple[bool, bool]:
        nonlocal scanned_elements
        scanned_elements += len(value)
        return orig_scan(value)

    with patch.object(
        rlhf_utils,
        "_scan_nonneg_int_tuple",
        side_effect=count_scanned_elements,
    ):
        rlhf_utils._deserialize_ipc_weight_handles(small_serialized)

    assert scanned_elements == 2 * len(shared_dims) + len(shared_stride)
