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
"""Multi-rank CSA2 and DeepSeek-V4.1 tensor-parallel unit tests.

Run directly under pytest to spawn an owned two-rank ``mpirun`` worker group
with bounded timeouts and process-group cleanup, or under ``mpirun -n 2``
(or ``mpirun -n 4`` for the multi-rank indexer candidate test) to reuse the
external MPI communicator.
"""

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Callable, Iterator
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from utils.util import skip_pre_blackwell

from tensorrt_llm._utils import mpi_comm, mpi_rank, mpi_world_size

_NATIVE_CSA2_CAPABILITIES = ((10, 0), (10, 3), (10, 7))
_STARTUP_TIMEOUT_SECONDS = 120.0
_WORKER_TIMEOUT_SECONDS = 300.0
_SHUTDOWN_TIMEOUT_SECONDS = 30.0
_LOG_TAIL_CHARS = 4000
_SLURM_STEP_VARS = frozenset(
    {
        "SLURM_PROCID",
        "SLURM_NTASKS",
        "SLURM_LOCALID",
        "SLURM_NODEID",
        "SLURM_STEP_ID",
        "SLURM_TASK_PID",
        "SLURM_STEP_NUM_TASKS",
    }
)


def _worker_env() -> dict[str, str]:
    """Build a clean environment for a local nested mpirun worker group."""
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in _SLURM_STEP_VARS
        and not key.startswith(("OMPI_COMM_", "PMIX_", "PMI_"))
        and key != "TLLM_DISABLE_MPI"
    }
    test_file = Path(__file__).resolve()
    unittest_root = str(test_file.parents[2])
    tests_root = str(test_file.parents[3])
    existing = [entry for entry in env.get("PYTHONPATH", "").split(os.pathsep) if entry]
    for path in (unittest_root, tests_root):
        if path not in existing:
            existing.append(path)
    env["PYTHONPATH"] = os.pathsep.join(existing)
    return env


class _MpiWorkerGroup:
    """Owned mpirun worker group that reuses one launch and kills the group on failure or timeout."""

    def __init__(self, num_workers: int, launcher_cmd: Callable[[int], list[str]]) -> None:
        self.num_workers = num_workers
        self._launcher_cmd = launcher_cmd
        self._process: subprocess.Popen[bytes] | None = None
        self._conn: socket.socket | None = None
        self._reader = None
        self._log_file = None

    def _read_log_tail(self) -> str:
        if self._log_file is None:
            return ""
        self._log_file.flush()
        self._log_file.seek(0)
        text = self._log_file.read().decode("utf-8", errors="replace")
        return text[-_LOG_TAIL_CHARS:]

    def _terminate(self) -> None:
        if self._reader is not None:
            self._reader.close()
            self._reader = None
        if self._conn is not None:
            self._conn.close()
            self._conn = None
        if self._process is not None:
            if self._process.poll() is None:
                try:
                    os.killpg(self._process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            self._process.wait()
            self._process = None
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None

    def _ensure_started(self) -> None:
        if self._process is not None and self._process.poll() is None and self._conn is not None:
            return
        self._terminate()
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
            server.bind(("127.0.0.1", 0))
            server.listen(1)
            port = server.getsockname()[1]
            self._log_file = tempfile.TemporaryFile()
            self._process = subprocess.Popen(
                self._launcher_cmd(port),
                env=_worker_env(),
                stdout=self._log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            deadline = time.monotonic() + _STARTUP_TIMEOUT_SECONDS
            server.settimeout(0.5)
            while True:
                try:
                    conn, _ = server.accept()
                    break
                except socket.timeout:
                    if self._process.poll() is not None:
                        code = self._process.returncode
                        log_tail = self._read_log_tail()
                        self._terminate()
                        raise RuntimeError(
                            f"MPI worker group exited {code} before connecting\n{log_tail}"
                        ) from None
                    if time.monotonic() >= deadline:
                        log_tail = self._read_log_tail()
                        self._terminate()
                        raise TimeoutError(
                            f"MPI worker group did not connect within "
                            f"{_STARTUP_TIMEOUT_SECONDS:.0f}s\n{log_tail}"
                        ) from None
        self._conn = conn
        self._reader = conn.makefile("r", encoding="utf-8")

    def run(self, case_name: str, *args: object) -> None:
        self._ensure_started()
        assert self._conn is not None and self._reader is not None and self._process is not None
        payload = json.dumps({"case": case_name, "args": list(args)}) + "\n"
        try:
            self._conn.settimeout(_WORKER_TIMEOUT_SECONDS)
            self._conn.sendall(payload.encode("utf-8"))
            response_line = self._reader.readline()
        except (TimeoutError, socket.timeout):
            log_tail = self._read_log_tail()
            self._terminate()
            raise TimeoutError(
                f"MPI workers did not complete {case_name} within "
                f"{_WORKER_TIMEOUT_SECONDS:.0f}s\n{log_tail}"
            ) from None
        except OSError as exc:
            log_tail = self._read_log_tail()
            self._terminate()
            raise RuntimeError(
                f"MPI worker communication failed during {case_name}: {exc}\n{log_tail}"
            ) from None

        if not response_line:
            try:
                self._process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass
            log_tail = self._read_log_tail()
            self._terminate()
            raise AssertionError(
                f"MPI worker group exited unexpectedly during {case_name}\n{log_tail}"
            )
        response = json.loads(response_line)
        if not response.get("ok"):
            error = response.get("error") or self._read_log_tail()
            self._terminate()
            raise AssertionError(error)

    def shutdown(self) -> None:
        if self._process is None:
            self._terminate()
            return
        try:
            if self._conn is not None and self._process.poll() is None:
                self._conn.settimeout(_SHUTDOWN_TIMEOUT_SECONDS)
                self._conn.sendall(b"null\n")
            if self._reader is not None:
                self._reader.close()
                self._reader = None
            if self._conn is not None:
                self._conn.close()
                self._conn = None
            self._process.wait(timeout=_SHUTDOWN_TIMEOUT_SECONDS)
        except (OSError, subprocess.TimeoutExpired):
            pass
        finally:
            self._terminate()


@pytest.fixture(scope="module")
def csa2_tp_executor() -> Iterator[_MpiWorkerGroup | None]:
    if mpi_world_size() > 1:
        world_size = mpi_world_size()
        if world_size not in (2, 4):
            pytest.skip(f"Requires two or four MPI ranks, got {world_size}")
        reason = None
        if not torch.cuda.is_available():
            reason = "CUDA required"
        elif torch.cuda.device_count() < world_size:
            reason = f"Requires at least {world_size} CUDA GPUs, got {torch.cuda.device_count()}"
        _skip_if_any_rank(None, reason)
        torch.cuda.set_device(mpi_rank())
        yield None
        return
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if torch.cuda.device_count() < 2:
        pytest.skip(f"Requires at least 2 CUDA GPUs, got {torch.cuda.device_count()}")
    mpirun = shutil.which("mpirun")
    if mpirun is None:
        pytest.skip("mpirun required")
    script = str(Path(__file__).resolve())
    group = _MpiWorkerGroup(
        num_workers=2,
        launcher_cmd=lambda port: [
            mpirun,
            "--allow-run-as-root",
            "--oversubscribe",
            "-n",
            "2",
            sys.executable,
            script,
            "--worker",
            str(port),
        ],
    )
    try:
        yield group
    finally:
        group.shutdown()


def _run_case_local(case_name: str, *args: object) -> None:
    torch.cuda.set_device(mpi_rank())
    mpi_comm().Barrier()
    try:
        _CASES[case_name](*args)
    except Exception:
        traceback.print_exc()
        raise


def _run_on_ranks(
    group: _MpiWorkerGroup | None,
    case_name: str,
    *args: object,
) -> None:
    if group is None:
        _run_case_local(case_name, *args)
        return
    group.run(case_name, *args)


def _skip_if_any_rank(group: _MpiWorkerGroup | None, reason: str | None) -> None:
    """Agree on skip-or-run across all ranks before entering any collective."""
    if group is None:
        reasons = [item for item in mpi_comm().allgather(reason) if item is not None]
        if reasons:
            pytest.skip(reasons[0])
    elif reason is not None:
        pytest.skip(reason)


def _all_assigned_devices_match(
    group: _MpiWorkerGroup | None,
    predicate: Callable[[tuple[int, int]], bool],
) -> bool:
    if group is None:
        return predicate(torch.cuda.get_device_capability(mpi_rank()))
    return all(predicate(torch.cuda.get_device_capability(dev)) for dev in range(group.num_workers))


def _require_two_ranks(group: _MpiWorkerGroup | None) -> None:
    if group is None and mpi_world_size() != 2:
        pytest.skip(f"Requires exactly two MPI ranks, got {mpi_world_size()}")


def _require_native_csa2_sm(group: _MpiWorkerGroup | None) -> None:
    supported = _all_assigned_devices_match(group, lambda cap: cap in _NATIVE_CSA2_CAPABILITIES)
    _skip_if_any_rank(
        group,
        None if supported else "Native MXFP8 projections require SM100/SM103/SM107",
    )


@torch.inference_mode()
def _run_two_rank_module_projection_parity(quantization: str) -> None:
    from _torch.attention.sparse.csa2.test_module import _native_model

    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheManager
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Layout
    from tensorrt_llm._torch.metadata import KVCacheParams
    from tensorrt_llm._torch.nccl_window_tensor_scope import nccl_window_tensor_scope
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm.bindings import DataType, SamplingConfig
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    torch.manual_seed(951)
    layout = CSA2Layout((1,), (0,), (0,), index_topk=32, window_size=4)
    tp_mapping = Mapping(world_size=2, rank=mpi_rank(), tp_size=2)
    model, checkpoint = _native_model(
        layout=layout,
        attention_heads=16,
        num_groups=4,
        mapping=tp_mapping,
        projection_quantization=quantization,
    )
    reference, _ = _native_model(
        layout=layout,
        attention_heads=16,
        num_groups=4,
        mapping=Mapping(),
        projection_quantization=quantization,
    )
    reference.load_hf_weights(checkpoint)
    assert model.wq_b.out_features * 2 == reference.wq_b.out_features
    assert model.o_b_proj.in_features * 2 == reference.o_b_proj.in_features
    assert model.o_b_proj.all_reduce is not None
    reductions: list[torch.Size] = []
    native_reduce = model.o_b_proj.all_reduce.forward

    def observe_reduction(*args, **kwargs):
        reductions.append(args[0].shape)
        return native_reduce(*args, **kwargs)

    generator = torch.Generator(device="cuda").manual_seed(952)
    hidden = torch.randn(3, 128, device="cuda", dtype=torch.bfloat16, generator=generator)
    resources = []

    def fresh_metadata(mapping: Mapping) -> CSA2TrtllmMetadata:
        manager = CSA2CacheManager(
            KvCacheConfig(
                enable_block_reuse=False,
                max_gpu_total_bytes=128 << 20,
                enable_swa_scratch_reuse=True,
                dtype="fp8",
            ),
            CacheType.SELFKONLY,
            num_layers=1,
            tokens_per_block=128,
            max_seq_len=128,
            max_batch_size=1,
            max_input_len=3,
            max_num_tokens=3,
            mapping=mapping,
            dtype=DataType.BF16,
            vocab_size=128,
            layout=layout,
        )
        assert not manager._encoder_replay_enabled
        request = LlmRequest(
            request_id=953,
            max_new_tokens=1,
            input_tokens=[1, 2, 3],
            sampling_config=SamplingConfig(),
            is_streaming=False,
        )
        resources.append((manager, request))
        assert manager.prepare_context(request)
        assert manager.resize_context(request, request.context_chunk_size)
        manager._stream.synchronize()
        metadata = CSA2TrtllmMetadata(
            max_num_requests=1, max_num_tokens=3, kv_cache_manager=manager
        )
        metadata.request_ids = [request.py_request_id]
        metadata.seq_lens = torch.tensor([3], dtype=torch.int32, device="cpu")
        metadata.num_contexts = 1
        metadata.prompt_lens = [3]
        metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0])
        metadata.prepare()
        return metadata

    try:
        tp_metadata = fresh_metadata(tp_mapping)
        reference_metadata = fresh_metadata(Mapping())
        # The eager TP=2 O-B all-reduce may return an NCCL window tensor, whose
        # lease must end at a scope rather than at its tensor destructor.
        with (
            patch.object(model.o_b_proj.all_reduce, "forward", observe_reduction),
            nccl_window_tensor_scope(hidden),
        ):
            # Both ranks execute both calls, including any shared startup/tuning
            # collectives. The reference has replicated heads and no TP reduction.
            actual = model(hidden, tp_metadata.csa2_positions, tp_metadata)
            expected = reference(hidden, reference_metadata.csa2_positions, reference_metadata)
            torch.cuda.synchronize()
            assert reductions == [torch.Size([3, 128])]
            # Each TP shard rounds its O-B accumulation to BF16 before summation;
            # the reference rounds once after a full-width accumulation.
            torch.testing.assert_close(actual, expected, atol=0.04, rtol=0.04)
    finally:
        for manager, request in resources:
            manager.free_resources(request)
            manager.shutdown()


def _run_tp_output_projection_uses_requested_allreduce_strategy(strategy: str | None) -> None:
    from _torch.attention.sparse.csa2.test_module import _native_model

    from tensorrt_llm._torch.distributed import AllReduceStrategy
    from tensorrt_llm.mapping import Mapping

    requested = None if strategy is None else AllReduceStrategy.NCCL
    model, _ = _native_model(
        fused=False,
        projection_quantization="bf16",
        mapping=Mapping(world_size=2, rank=mpi_rank(), tp_size=2),
        allreduce_strategy=requested,
    )
    assert model.o_b_proj.all_reduce is not None
    assert model.o_b_proj.all_reduce.strategy == (
        AllReduceStrategy.AUTO if requested is None else requested
    )
    assert not model.o_b_proj.use_fused_gemm_allreduce


@torch.inference_mode()
def _run_multi_rank_candidate_publication_and_reindex(
    count: int, chunk_size: int, mixed: bool
) -> None:
    from _torch.attention.sparse.csa2._utils import _plan_indexer
    from _torch.attention.sparse.csa2.test_indexer import _canonical, _projected, _StridedOwner

    from tensorrt_llm._torch.attention.backends.sparse.csa2.indexer import CSA2Indexer
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import (
        CSA2ForwardState,
        CSA2Layout,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2.quantization import pack_rows
    from tensorrt_llm.mapping import Mapping

    world_size = mpi_world_size()
    for budget in (8, 32):
        torch.manual_seed(4303)
        layout = CSA2Layout(
            (1, 1),
            (0,),
            (0, 1),
            0,
            candidate_topk_blocks=budget,
            candidate_block_size=8,
            index_topk=32,
        )
        keys = pack_rows(torch.randn(128, 128, device="cuda", dtype=torch.bfloat16), "index")
        manager = _StridedOwner(layout, keys)
        total = count + int(mixed)
        q, _, weights = _projected(total)
        metadata = CSA2TrtllmMetadata(max_num_requests=1 + int(mixed), max_num_tokens=total)
        metadata.kv_cache_manager = manager
        metadata.mapping = Mapping(world_size=world_size, rank=mpi_rank(), tp_size=world_size)
        metadata.csa2_kv_sources = {0: 0, 1: 0}
        metadata.csa2_num_context_requests = 1
        metadata.csa2_request_query_ranges = [(0, count)]
        metadata.csa2_request_start_positions = [59]
        metadata.csa2_request_lengths = [count]
        metadata.csa2_global_max_positions = {0: 128}
        metadata.csa2_global_page_sizes = {0: 128}
        metadata.csa2_global_page_tables = {0: torch.zeros(1, 1, device="cuda", dtype=torch.int32)}
        visible = torch.arange(60, 60 + count, device="cuda", dtype=torch.int32)
        metadata.csa2_visible_lengths = {0: visible, 1: visible}
        metadata.csa2_token_requests = torch.zeros(count, device="cuda", dtype=torch.int64)
        if mixed:
            metadata.csa2_request_query_ranges.append((count, total))
            metadata.csa2_request_start_positions.append(42)
            metadata.csa2_request_lengths.append(1)
            metadata.csa2_global_page_tables[0] = torch.zeros(
                2, 1, device="cuda", dtype=torch.int32
            )
            visible = torch.cat((visible, torch.tensor([43], device="cuda", dtype=torch.int32)))
            metadata.csa2_visible_lengths = {0: visible, 1: visible}
            metadata.csa2_token_requests = torch.cat(
                (metadata.csa2_token_requests, torch.ones(1, device="cuda", dtype=torch.int64))
            )
            # Generation row -> generation request, as metadata prepare maps it.
            metadata.csa2_decode_row_requests = torch.zeros(1, device="cuda", dtype=torch.int32)
        metadata.csa2_indices = {}
        metadata.csa2_candidates = {}
        metadata.csa2_candidate_blocks = {}
        metadata.csa2_candidate_counts = {}
        metadata.indexer_max_chunk_size = chunk_size
        metadata.indexer_q_split_threshold = 0
        _plan_indexer(metadata)
        state = CSA2ForwardState(
            metadata=metadata,
            swa_kv=torch.zeros(total, 512, device="cuda", dtype=torch.bfloat16),
            index_q=q,
            index_weights=weights,
        )
        source = CSA2Indexer(layout, 0, 32, 128)
        source_result = source(state, 0, total).clone()
        # Decode rows publish on the CSA2 side stream; read them as a consumer layer does.
        metadata.wait_candidates(0)
        gathered_candidates = metadata.csa2_candidates[0].clone()
        gathered_blocks = metadata.csa2_candidate_blocks[0].clone()
        gathered_counts = metadata.csa2_candidate_counts[0].clone()
        consumer = CSA2Indexer(layout, 1, 32, 128)
        state.index_q = -q
        shared_calls: list[bool] = []
        original_logits = consumer._sparse_candidate_logits

        def record_shared(*args, **kwargs):
            if kwargs.get("keys") is not None:
                shared_calls.append(True)
            return original_logits(*args, **kwargs)

        with patch.object(consumer, "_sparse_candidate_logits", record_shared):
            consumer_result = consumer(state, 0, total).clone()
        local_count = (mpi_rank() + 1) * count // world_size - mpi_rank() * count // world_size
        # Sparse prefill consumers score the shared prefix once per rank.
        assert len(shared_calls) == int(local_count > 0)
        # Execute the same requests without query splitting, including the rank
        # with zero local Q.
        metadata.mapping = Mapping()
        _plan_indexer(metadata)
        metadata.csa2_indices = {}
        metadata.csa2_candidates = {}
        metadata.csa2_candidate_blocks = {}
        metadata.csa2_candidate_counts = {}
        state.index_q = q
        expected_source = source(state, 0, total).clone()
        metadata.wait_candidates(0)
        expected_candidates = metadata.csa2_candidates[0].clone()
        expected_blocks = metadata.csa2_candidate_blocks[0].clone()
        expected_counts = metadata.csa2_candidate_counts[0].clone()
        state.index_q = -q
        expected_consumer = consumer(state, 0, total).clone()
        torch.testing.assert_close(
            _canonical(source_result), _canonical(expected_source), atol=0, rtol=0
        )
        torch.testing.assert_close(gathered_candidates, expected_candidates, atol=0, rtol=0)
        torch.testing.assert_close(gathered_blocks, expected_blocks, atol=0, rtol=0)
        torch.testing.assert_close(gathered_counts, expected_counts, atol=0, rtol=0)
        torch.testing.assert_close(
            _canonical(consumer_result), _canonical(expected_consumer), atol=0, rtol=0
        )
        assert bool((gathered_candidates >= 0).any(1).all())


def _run_attention_adapter_preserves_model_allreduce_strategy(strategy: str) -> None:
    from _torch.modeling.test_modeling_deepseekv41 import _tiny_v41_model_config

    from tensorrt_llm._torch.distributed import AllReduceStrategy
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_deepseekv41 import DeepseekV41Attention
    from tensorrt_llm.mapping import Mapping

    original, sparse = _tiny_v41_model_config()
    requested = AllReduceStrategy.AUTO if strategy == "AUTO" else AllReduceStrategy.NCCL
    config = ModelConfig(
        pretrained_config=original.pretrained_config,
        sparse_attention_config=sparse,
        mapping=Mapping(world_size=2, rank=mpi_rank(), tp_size=2),
        attn_backend="TRTLLM",
        quant_config=original.quant_config,
        allreduce_strategy=requested,
    )
    attention = DeepseekV41Attention(config, layer_idx=0)
    assert attention.o_b_proj.all_reduce is not None
    assert attention.o_b_proj.all_reduce.strategy == requested
    assert not attention.o_b_proj.use_fused_gemm_allreduce


_CASES: dict[str, Callable[..., None]] = {
    "module_projection_parity": _run_two_rank_module_projection_parity,
    "tp_output_projection_strategy": _run_tp_output_projection_uses_requested_allreduce_strategy,
    "candidate_publication_and_reindex": _run_multi_rank_candidate_publication_and_reindex,
    "attention_adapter_strategy": _run_attention_adapter_preserves_model_allreduce_strategy,
}


@skip_pre_blackwell
@pytest.mark.parametrize("quantization", ["bf16", "mxfp8"])
def test_two_rank_module_projection_parity(
    csa2_tp_executor: _MpiWorkerGroup | None, quantization: str
) -> None:
    _require_two_ranks(csa2_tp_executor)
    _require_native_csa2_sm(csa2_tp_executor)
    _run_on_ranks(csa2_tp_executor, "module_projection_parity", quantization)


@skip_pre_blackwell
@pytest.mark.parametrize("strategy", [None, "NCCL"], ids=["default-auto", "explicit-nccl"])
def test_tp_output_projection_uses_requested_allreduce_strategy(
    csa2_tp_executor: _MpiWorkerGroup | None, strategy: str | None
) -> None:
    _require_two_ranks(csa2_tp_executor)
    _require_native_csa2_sm(csa2_tp_executor)
    _run_on_ranks(csa2_tp_executor, "tp_output_projection_strategy", strategy)


@skip_pre_blackwell
@pytest.mark.parametrize("count", [5, 1])
# chunk_size 2 makes the source and consumer layers split queries across ranks differently.
@pytest.mark.parametrize("chunk_size", [16, 2])
@pytest.mark.parametrize("mixed", [False, True])
def test_multi_rank_candidate_publication_and_reindex(
    csa2_tp_executor: _MpiWorkerGroup | None,
    count: int,
    chunk_size: int,
    mixed: bool,
) -> None:
    from tensorrt_llm._torch.attention.backends.sparse.csa2.indexer import _HAS_SPARSE_MQA_LOGITS

    sm100_family = _all_assigned_devices_match(csa2_tp_executor, lambda cap: cap[0] == 10)
    _skip_if_any_rank(
        csa2_tp_executor,
        None if sm100_family else "DeepGEMM sparse MQA logits require SM100 family",
    )
    assert _HAS_SPARSE_MQA_LOGITS, "DeepGEMM sparse MQA logits required on SM100 family"
    _run_on_ranks(
        csa2_tp_executor,
        "candidate_publication_and_reindex",
        count,
        chunk_size,
        mixed,
    )


@skip_pre_blackwell
@pytest.mark.parametrize("strategy", ["AUTO", "NCCL"])
def test_attention_adapter_preserves_model_allreduce_strategy(
    csa2_tp_executor: _MpiWorkerGroup | None, strategy: str
) -> None:
    _require_two_ranks(csa2_tp_executor)
    _run_on_ranks(csa2_tp_executor, "attention_adapter_strategy", strategy)


def _worker_main(port: int) -> None:
    # Resolve __extra_import_path__ imports, such as test_modeling_deepseekv41's, as pytest does.
    import test_common.magic_import  # noqa: F401

    comm = mpi_comm()
    rank = mpi_rank()
    torch.cuda.set_device(rank)

    conn = None
    reader = None
    if rank == 0:
        conn = socket.create_connection(("127.0.0.1", port), timeout=_STARTUP_TIMEOUT_SECONDS)
        conn.settimeout(None)
        reader = conn.makefile("r", encoding="utf-8")

    try:
        while True:
            request = None
            if rank == 0:
                assert reader is not None
                line = reader.readline()
                request = json.loads(line) if line else None
            request = comm.bcast(request, root=0)
            if request is None:
                break
            try:
                _CASES[request["case"]](*request["args"])
                comm.Barrier()
            except BaseException:
                error = f"MPI rank {rank} failed in {request['case']}:\n{traceback.format_exc()}"
                print(error, file=sys.stderr, flush=True)
                if rank == 0 and conn is not None:
                    try:
                        conn.sendall((json.dumps({"ok": False, "error": error}) + "\n").encode())
                    except OSError:
                        pass
                # Abort the worker communicator so a peer blocked in a collective exits promptly.
                comm.Abort(1)
                return
            if rank == 0 and conn is not None:
                conn.sendall(b'{"ok": true}\n')
    finally:
        if reader is not None:
            reader.close()
        if conn is not None:
            conn.close()


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--worker":
        raise SystemExit("usage: test_csa2_tensor_parallel.py --worker <port>")
    _worker_main(int(sys.argv[2]))
