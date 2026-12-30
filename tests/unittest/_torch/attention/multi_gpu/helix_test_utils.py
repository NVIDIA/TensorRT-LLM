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
"""Shared utilities for Helix context-parallelism unit tests (MHA & MLA)."""

import gc
import os
import sys
import tempfile
import traceback
import warnings
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace
from typing import Protocol, TypeVar

import torch

import tensorrt_llm
from tensorrt_llm._local_cache import strip_managed_env
from tensorrt_llm._torch.attention.backends.interface import KVCacheParams
from tensorrt_llm._torch.attention.backends.utils import get_attention_backend
from tensorrt_llm._torch.nccl_window_tensor_scope import discard_nccl_window_tensor_outputs
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._utils import str_dtype_to_binding, torch_dtype_to_str
from tensorrt_llm.executor.mpi_session import (
    MpiPoolSession,
    _process_start_time,
    create_mpi_pool_executor,
)
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping

# Convenient aliases for the two KV-cache types used by MHA and MLA tests.
CACHE_TYPE_SELF = tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF
CACHE_TYPE_SELFKONLY = tensorrt_llm.bindings.internal.batch_manager.CacheType.SELFKONLY

_REUSABLE_WORLD_SIZES = frozenset((2, 4))
# Pytest and CBTS update these for every case. They do not configure Helix, and
# including them in the signature would force a worker restart before every case.
_CASE_SCOPED_ENVIRONMENT_KEYS = frozenset(("CBTS_TEST_ID", "PYTEST_CURRENT_TEST"))
_JIT_SHARE_INSTALLATION_ENVIRONMENT_KEYS = frozenset(
    (
        "DG_JIT_CACHE_DIR",
        "DG_JIT_NVCC_COMPILER",
        "TLLM_JIT_SHARE_DEFAULT",
        "TLLM_JIT_SHARE_DIR",
        "TLLM_JIT_SHARE_NVCC",
        "TLLM_JIT_SHARE_PROCESS",
        "TLLM_JIT_SHARE_SALT",
    )
)
_FLASHINFER_WORKSPACE_ENVIRONMENT_KEYS = frozenset(
    ("FLASHINFER_WORKSPACE_BASE", "TRTLLM_FLASHINFER_WORKSPACE_MANAGED")
)
_ResultT = TypeVar("_ResultT")


@dataclass(frozen=True)
class _PoolProcessState:
    """Parent process state that must be established before a worker runs tasks."""

    python_path: tuple[str, ...]
    environment: tuple[tuple[str, str], ...]
    working_directory: str
    temporary_directory: str | None


_PoolProcessSignature = tuple[
    tuple[str, ...],
    tuple[tuple[str, str], ...],
    str,
    str | None,
]


class _Executor(Protocol):
    def map(
        self,
        fn: Callable[..., _ResultT],
        *iterables: Iterable[object],
    ) -> Iterator[_ResultT]: ...

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None: ...


class _ReusableExecutor(_Executor, Protocol):
    def initialize(self) -> None: ...


def _capture_pool_process_state() -> _PoolProcessState:
    """Capture the complete parent state needed to initialize fresh workers."""
    return _PoolProcessState(
        python_path=tuple(sys.path),
        environment=tuple(sorted(os.environ.items())),
        working_directory=os.getcwd(),
        temporary_directory=tempfile.tempdir,
    )


def _pool_process_signature(state: _PoolProcessState) -> _PoolProcessSignature:
    """Return state whose changes require replacing the cached worker pool."""
    environment = tuple(
        item for item in state.environment if item[0] not in _CASE_SCOPED_ENVIRONMENT_KEYS
    )
    return (
        state.python_path,
        environment,
        state.working_directory,
        state.temporary_directory,
    )


def _capture_worker_local_environment() -> dict[str, str]:
    """Keep environment handles backed by resources owned by this worker."""
    unmanaged_environment = os.environ.copy()
    strip_managed_env(unmanaged_environment)
    keys = os.environ.keys() - unmanaged_environment.keys()
    if "TLLM_JIT_SHARE_PROCESS" in os.environ:
        keys.update(_JIT_SHARE_INSTALLATION_ENVIRONMENT_KEYS)
    if os.environ.get("TRTLLM_FLASHINFER_WORKSPACE_MANAGED") == "1":
        keys.update(_FLASHINFER_WORKSPACE_ENVIRONMENT_KEYS)
    return {key: os.environ[key] for key in keys if key in os.environ}


def _initialize_mpi_worker(
    python_path: tuple[str, ...],
    environment: tuple[tuple[str, str], ...],
    working_directory: str,
    temporary_directory: str | None,
) -> None:
    """Replace MPI-launch state with the parent state captured for this pool."""
    worker_local_environment = _capture_worker_local_environment()
    sys.path[:] = python_path
    os.environ.clear()
    os.environ.update(environment)
    os.environ.update(worker_local_environment)
    os.chdir(working_directory)
    tempfile.tempdir = temporary_directory


class _WaitableMPIPoolExecutor:
    """Expose the executor API while waiting for worker process exit on shutdown."""

    def __init__(self, world_size: int, process_state: _PoolProcessState) -> None:
        self._session = MpiPoolSession(
            n_workers=world_size,
            wait_shutdown=True,
        )
        self._process_state = process_state

    def initialize(self) -> None:
        """Set worker state after the group takes ownership of cleanup."""
        process_state = self._process_state
        self._session.submit_sync(
            _initialize_mpi_worker,
            process_state.python_path,
            process_state.environment,
            process_state.working_directory,
            process_state.temporary_directory,
        )

    def map(
        self,
        fn: Callable[..., _ResultT],
        *iterables: Iterable[object],
    ) -> Iterator[_ResultT]:
        pool = self._session.mpi_pool
        if pool is None:
            raise RuntimeError("The Helix MPI pool has already been shut down.")
        return pool.map(fn, *iterables)

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        # MpiPoolSession owns worker teardown and waits for process exit. It
        # does not expose pending-future cancellation separately.
        del cancel_futures
        self._session.shutdown(wait=wait)
        # The session logs a warning if its exit deadline expires.
        for pid, start in self._session._worker_identities:
            if start is not None and _process_start_time(pid) == start:
                raise TimeoutError(f"Helix MPI worker {pid} is still alive after shutdown.")


class _MPIPoolGroup:
    """Own at most one idle worker pool and discard it after a failed case."""

    def __init__(
        self,
        executor_factory: Callable[
            [int, _PoolProcessState], _ReusableExecutor
        ] = _WaitableMPIPoolExecutor,
        process_state_factory: Callable[[], _PoolProcessState] = _capture_pool_process_state,
    ) -> None:
        self._executor_factory = executor_factory
        self._process_state_factory = process_state_factory
        self._executor: tuple[int, _PoolProcessSignature, _ReusableExecutor] | None = None
        self._in_use_world_size: int | None = None
        self._shutdown_pending = False

    def _shutdown_cached(self, *, suppress_errors: bool) -> None:
        entry = self._executor
        if entry is None:
            return
        # Keep a failed shutdown available for another exit check, never for reuse.
        self._shutdown_pending = True
        try:
            entry[2].shutdown(wait=True, cancel_futures=True)
            self._executor = None
            self._shutdown_pending = False
        except Exception as error:
            if not suppress_errors:
                raise
            warnings.warn(
                f"Failed to shut down the invalid {entry[0]}-rank MPI pool: {error}",
                RuntimeWarning,
                stacklevel=2,
            )

    def _get_executor(self, world_size: int) -> _Executor:
        process_state = self._process_state_factory()
        signature = _pool_process_signature(process_state)
        entry = self._executor
        if entry is not None and (
            self._shutdown_pending or entry[0] != world_size or entry[1] != signature
        ):
            self._shutdown_cached(suppress_errors=False)
            entry = None
        if entry is None:
            executor = self._executor_factory(world_size, process_state)
            entry = (world_size, signature, executor)
            self._executor = entry
            try:
                executor.initialize()
            except BaseException:
                self._shutdown_cached(suppress_errors=True)
                raise
        return entry[2]

    @contextmanager
    def executor(self, world_size: int) -> Iterator[_Executor]:
        if world_size not in _REUSABLE_WORLD_SIZES:
            raise ValueError(
                f"Reusable Helix MPI pools support world sizes 2 and 4, got {world_size}."
            )
        if self._in_use_world_size is not None:
            raise RuntimeError(
                f"The {self._in_use_world_size}-rank Helix MPI pool is already in use."
            )

        executor = self._get_executor(world_size)
        self._in_use_world_size = world_size
        try:
            yield executor
        except BaseException:
            self._in_use_world_size = None
            self._shutdown_cached(suppress_errors=True)
            raise
        else:
            self._in_use_world_size = None

    def shutdown(self) -> None:
        """Close the idle pool while keeping this group available for later tests."""
        if self._in_use_world_size is not None:
            raise RuntimeError(
                f"Cannot shut down the active {self._in_use_world_size}-rank Helix MPI pool."
            )
        self._shutdown_cached(suppress_errors=False)


_active_mpi_pool_group: _MPIPoolGroup | None = None


@contextmanager
def reusable_mpi_pool_session() -> Iterator[None]:
    """Enable module-bounded pool reuse and guarantee final session cleanup."""
    global _active_mpi_pool_group
    if _active_mpi_pool_group is not None:
        raise RuntimeError("A reusable Helix MPI pool session is already active.")

    group = _MPIPoolGroup()
    _active_mpi_pool_group = group
    try:
        yield
    finally:
        _active_mpi_pool_group = None
        group.shutdown()


def shutdown_reusable_mpi_pools() -> None:
    """End the current test module's pools without ending the pytest session."""
    if _active_mpi_pool_group is not None:
        _active_mpi_pool_group.shutdown()


@contextmanager
def mpi_pool_executor(world_size: int) -> Iterator[_Executor]:
    """Yield a reusable 2/4-rank executor, or an isolated executor for other sizes."""
    if _active_mpi_pool_group is None or world_size not in _REUSABLE_WORLD_SIZES:
        shutdown_reusable_mpi_pools()
        with create_mpi_pool_executor(max_workers=world_size, path=sys.path) as executor:
            yield executor
        return

    if os.environ.get("PYTEST_XDIST_WORKER") is not None:
        raise RuntimeError("Reusable Helix MPI pools require pytest's no_xdist serial phase.")

    with _active_mpi_pool_group.executor(world_size) as executor:
        yield executor


@contextmanager
def _isolated_worker_process_state(cuda_device: int | None) -> Iterator[None]:
    """Restore mutable process state and release per-case CUDA allocations."""
    environment = os.environ.copy()
    python_path = list(sys.path)
    working_directory = os.getcwd()
    temporary_directory = tempfile.tempdir
    completed = False
    try:
        yield
        completed = True
    finally:
        try:
            if completed and cuda_device is not None:
                torch.cuda.set_device(cuda_device)
                torch.cuda.synchronize()
                gc.collect()
                torch.cuda.empty_cache()
        finally:
            os.environ.clear()
            os.environ.update(environment)
            sys.path[:] = python_path
            os.chdir(working_directory)
            tempfile.tempdir = temporary_directory


# ---------------------------------------------------------------------------
# Weight helpers
# ---------------------------------------------------------------------------


def _v_up_projector(num_heads: int, kv_lora_rank: int, v_head_dim: int, v_full: torch.Tensor):
    """The fields of an MLA module that ``MLA._helix_project_v_partials`` reads."""
    from tensorrt_llm._torch.attention.mla import MLA

    module = SimpleNamespace(
        num_heads_tp=num_heads,
        kv_lora_rank=kv_lora_rank,
        v_head_dim=v_head_dim,
        helix_v_b_proj_full=v_full,
        use_cute_dsl_bf16_bmm=False,
    )
    module._bmm_bf16_out = partial(MLA._bmm_bf16_out, module)
    return module


def copy_weights_for_cp(weights, param_name, dim, rank, world_size):
    """Slice a weight tensor along *dim* for context-parallel rank."""
    w_dim_per_rank = weights[param_name].shape[dim] // world_size
    w_dim_start = rank * w_dim_per_rank
    w_dim_end = w_dim_start + w_dim_per_rank
    slices = [slice(None)] * weights[param_name].ndim
    slices[dim] = slice(w_dim_start, w_dim_end)
    weights[param_name] = weights[param_name][slices]


# ---------------------------------------------------------------------------
# Input splitting
# ---------------------------------------------------------------------------


def split_inputs_for_rank(input_ctx, position_ids_ctx, scenario, rank, world_size):
    """Split context inputs into per-rank chunks for CP.

    Returns ``(input_ctx_rank, position_ids_ctx_rank)``.
    """
    ctx_len_per_gpu = scenario.ctx_len // world_size
    input_ctx_bs = input_ctx.view(scenario.batch, scenario.ctx_len, scenario.hidden_size)
    input_ctx_rank = input_ctx_bs[:, rank * ctx_len_per_gpu : (rank + 1) * ctx_len_per_gpu, :]
    input_ctx_rank = input_ctx_rank.reshape(
        scenario.batch * ctx_len_per_gpu, scenario.hidden_size
    ).contiguous()
    position_ids_ctx_bs = position_ids_ctx.view(scenario.batch, scenario.ctx_len)
    position_ids_ctx_rank = position_ids_ctx_bs[
        :, rank * ctx_len_per_gpu : (rank + 1) * ctx_len_per_gpu
    ]
    position_ids_ctx_rank = position_ids_ctx_rank.reshape(
        scenario.batch * ctx_len_per_gpu
    ).contiguous()
    return input_ctx_rank, position_ids_ctx_rank


# ---------------------------------------------------------------------------
# Helix metadata helpers
# ---------------------------------------------------------------------------


def activate_all_ranks_for_context(attn_metadata, position_ids):
    """Override helix metadata so all ranks participate in the context step."""
    attn_metadata.helix_position_offsets = position_ids
    if (
        hasattr(attn_metadata, "helix_is_inactive_rank")
        and attn_metadata.helix_is_inactive_rank is not None
    ):
        attn_metadata.helix_is_inactive_rank.fill_(False)
    if (
        hasattr(attn_metadata, "helix_is_inactive_rank_cpu")
        and attn_metadata.helix_is_inactive_rank_cpu is not None
    ):
        attn_metadata.helix_is_inactive_rank_cpu.fill_(False)


def create_helix_gen_metadata(
    batch,
    ctx_len_per_gpu,
    kv_cache_manager,
    helix_is_inactive_rank,
    position_ids_gen,
    *,
    enable_context_mla_with_cached_kv=False,
    attn_backend: str = "TRTLLM",
):
    """Create generation-phase attention metadata with Helix fields.

    The KV cache is assumed to hold *ctx_len_per_gpu* tokens per request (one
    generation step after the context phase).
    """
    kwargs = {}
    if enable_context_mla_with_cached_kv:
        kwargs["enable_context_mla_with_cached_kv"] = True
    if attn_backend == "FLASHINFER":
        kwargs["mapping"] = kv_cache_manager.mapping
    attn_metadata = get_attention_backend(attn_backend).Metadata(
        seq_lens=torch.tensor([1] * batch, dtype=torch.int),
        request_ids=list(range(batch)),
        max_num_requests=batch,
        num_contexts=0,
        prompt_lens=[ctx_len_per_gpu] * batch,
        max_num_tokens=batch,
        kv_cache_manager=kv_cache_manager,
        kv_cache_params=KVCacheParams(
            use_cache=True,
            num_cached_tokens_per_seq=[ctx_len_per_gpu] * batch,
        ),
        **kwargs,
    )
    if attn_backend == "FLASHINFER":
        attn_metadata.update_helix_param(position_ids_gen.tolist(), helix_is_inactive_rank)
        attn_metadata.prepare()
        return attn_metadata
    attn_metadata.enable_helix = True
    attn_metadata.helix_is_inactive_rank = torch.tensor(
        helix_is_inactive_rank, dtype=torch.bool, device="cuda"
    )
    attn_metadata.helix_is_inactive_rank_cpu = attn_metadata.helix_is_inactive_rank.to(
        device="cpu"
    ).pin_memory()
    attn_metadata.helix_position_offsets = torch.tensor(
        position_ids_gen, dtype=torch.int, device="cuda"
    )
    attn_metadata.helix_position_offsets_cpu = attn_metadata.helix_position_offsets.to(
        device="cpu"
    ).pin_memory()
    attn_metadata.prepare()
    return attn_metadata


# ---------------------------------------------------------------------------
# KV-cache / metadata setup
# ---------------------------------------------------------------------------


def setup_kv_cache(
    scenario,
    mapping: Mapping,
    *,
    cache_type,
    num_kv_heads: int,
    head_dim: int,
) -> KVCacheManagerV2:
    """Allocate a :class:`KVCacheManagerV2` and context-plus-generation requests.

    The caller supplies the KV-cache geometry that differs between MHA and MLA:
    *cache_type*, *num_kv_heads*, and *head_dim*.  Everything else is read from
    *scenario* (which must expose ``ctx_len``, ``batch``,
    ``kv_cache_tokens_per_block``, ``num_layers``, and ``kv_cache_dtype``).

    The KV cache is sized for one generation step after the context phase.
    """
    n_gpu = mapping.world_size
    assert scenario.ctx_len % n_gpu == 0
    ctx_len_per_gpu = scenario.ctx_len // n_gpu
    max_tokens = (
        (ctx_len_per_gpu + 1 + scenario.kv_cache_tokens_per_block - 1)
        // scenario.kv_cache_tokens_per_block
        * scenario.kv_cache_tokens_per_block
        * scenario.batch
    )
    # HELIX's V2 ledger measures global tokens; the kernels below consume
    # rank-local lengths and need one generation slot on every rank.
    cache_token_scale = mapping.cp_size if mapping.has_cp_helix() else 1
    cache_seq_len = (ctx_len_per_gpu + 1) * cache_token_scale
    kv_cache_manager = KVCacheManagerV2(
        KvCacheConfig(
            max_tokens=max_tokens * cache_token_scale,
            enable_block_reuse=False,
            host_cache_size=0,
        ),
        cache_type,
        num_layers=scenario.num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        tokens_per_block=scenario.kv_cache_tokens_per_block,
        max_seq_len=cache_seq_len,
        max_batch_size=scenario.batch,
        mapping=mapping,
        dtype=str_dtype_to_binding(torch_dtype_to_str(scenario.kv_cache_dtype)),
    )
    # The attention test bypasses scheduling and uses rank-local dummy caches.
    # Reserve the context plus the generation token written by this test.
    requests = kv_cache_manager.add_dummy_requests(
        list(range(scenario.batch)), [cache_seq_len] * scenario.batch
    )
    assert requests is not None
    for req in requests:
        req.state = LlmRequestState.GENERATION_IN_PROGRESS
        req.prompt_len = ctx_len_per_gpu
        req.py_prompt_len = req.prompt_len
    return kv_cache_manager


def setup_kv_and_metadata(
    scenario,
    mapping: Mapping,
    *,
    cache_type,
    num_kv_heads: int,
    head_dim: int,
    attn_backend: str = "TRTLLM",
):
    """Create a KV cache and prepared context-phase attention metadata."""
    kv_cache_manager = setup_kv_cache(
        scenario,
        mapping,
        cache_type=cache_type,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    )
    ctx_len_per_gpu = scenario.ctx_len // mapping.world_size
    attn_metadata = get_attention_backend(attn_backend).Metadata(
        seq_lens=torch.tensor([ctx_len_per_gpu] * scenario.batch, dtype=torch.int),
        request_ids=list(range(scenario.batch)),
        max_num_requests=scenario.batch,
        num_contexts=scenario.batch,
        prompt_lens=[ctx_len_per_gpu] * scenario.batch,
        max_num_tokens=ctx_len_per_gpu * scenario.batch,
        kv_cache_manager=kv_cache_manager,
        kv_cache_params=KVCacheParams(
            use_cache=True,
            num_cached_tokens_per_seq=[0 for _ in range(scenario.batch)],
        ),
        mapping=mapping,
    )
    attn_metadata.prepare()
    return kv_cache_manager, attn_metadata


# ---------------------------------------------------------------------------
# Error reporting / comparison
# ---------------------------------------------------------------------------


def error_report(output, ref_output, atol, rtol, prefix):
    """Print per-element error stats and return the number of mismatches."""
    err = torch.abs(output - ref_output)
    ref_abs = torch.abs(ref_output)
    ref_abs[ref_abs == 0] = torch.finfo(ref_abs.dtype).smallest_normal
    rel_err = err / ref_abs
    max_err_idx = torch.unravel_index(torch.argmax(err - atol - rtol * ref_abs), err.shape)
    values_err = (output[max_err_idx].item(), ref_output[max_err_idx].item())
    max_abs_err_idx = torch.unravel_index(torch.argmax(err), err.shape)
    values_abs = (output[max_abs_err_idx].item(), ref_output[max_abs_err_idx].item())
    max_rel_err_idx = torch.unravel_index(torch.argmax(rel_err), rel_err.shape)
    values_rel = (output[max_rel_err_idx].item(), ref_output[max_rel_err_idx].item())
    max_abs_err = err[max_abs_err_idx].item()
    max_rel_err = rel_err[max_rel_err_idx].item()
    max_err_idx = [x.item() for x in max_err_idx]
    max_abs_err_idx = [x.item() for x in max_abs_err_idx]
    max_rel_err_idx = [x.item() for x in max_rel_err_idx]
    isclose = err < atol + rtol * ref_abs
    n_error = (~isclose).sum().item()
    print(
        f"{prefix}: {n_error} errors, max error index: {max_err_idx} "
        f"(test/ref values: {values_err}), max abs error index: "
        f"{max_abs_err_idx} "
        f"(test/ref values: {values_abs}, err: {max_abs_err}), max rel error "
        f"index: {max_rel_err_idx} "
        f"(test/ref values: {values_rel}, err: {max_rel_err}), atol: {atol}, "
        f"rtol: {rtol}"
    )
    return n_error


def compute_mismatch_ratio(output, ref_output, atol, rtol, rank, world_size):
    """Compare *output* vs *ref_output* per batch element, return mismatch ratio."""
    mismatch_count = 0
    for b in range(output.shape[0]):
        mismatch_count += error_report(
            output[b],
            ref_output[b],
            atol,
            rtol,
            f"Rank {rank} {world_size}-GPU batch {b}",
        )
    ratio_mismatch = mismatch_count / output.numel()
    print(
        f"Rank {rank} {world_size}-GPU: "
        f"{mismatch_count}/{output.numel()} mismatches: {ratio_mismatch}"
    )
    return ratio_mismatch


# ---------------------------------------------------------------------------
# MPI orchestration
# ---------------------------------------------------------------------------


def run_single_rank(func, *args, **kwargs):
    """Worker entry-point: set the CUDA device for *rank* and call *func*."""
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    print(f"rank {rank} starting")
    try:
        with _isolated_worker_process_state(rank):
            ret = func(rank, *args, **kwargs)
        print(f"rank {rank} done")
        return ret
    except Exception:
        traceback.print_exc()
        tb = traceback.format_exc()
        raise Exception(f"\n\nError occurred. Original traceback is\n{tb}\n")


def run_in_nccl_window_tensor_scope(rank, func, *args, **kwargs):
    """Call ``func(rank, ...)`` inside an NCCL window-tensor scope.

    The NCCL collectives may return NCCL-window tensors, whose leases must end in
    a tensor scope (the model engine opens one around every forward). The scope
    only becomes active with a CUDA tensor among its inputs.
    """
    with discard_nccl_window_tensor_outputs(torch.empty(1, device="cuda")):
        return func(rank, *args, **kwargs)


def parse_comms_medium(comms_medium: str):
    """Return ``(use_nccl_for_alltoall, fifo_version)`` for *comms_medium*."""
    if comms_medium == "nccl":
        return True, 2
    elif comms_medium == "fifo_v1":
        return False, 1
    elif comms_medium == "fifo_v2":
        return False, 2
    else:
        raise ValueError(f"Unknown comms_medium: {comms_medium}")


def run_helix_test(
    full_test_func,
    scenario,
    comms_medium: str,
    world_size: int = 2,
    max_mismatch_ratio: float = 0.02,
):
    """Parse *comms_medium*, launch MPI workers, and assert mismatch ratio."""
    use_nccl_for_alltoall, fifo_version = parse_comms_medium(comms_medium)
    print(f"Testing with comms_medium={comms_medium}.")
    with mpi_pool_executor(world_size) as executor:
        results = executor.map(
            run_single_rank,
            *zip(
                *[
                    (
                        run_in_nccl_window_tensor_scope,
                        full_test_func,
                        world_size,
                        scenario,
                        use_nccl_for_alltoall,
                        fifo_version,
                    )
                ]
                * world_size
            ),
        )
        for ratio_mismatch in results:
            assert ratio_mismatch <= max_mismatch_ratio
