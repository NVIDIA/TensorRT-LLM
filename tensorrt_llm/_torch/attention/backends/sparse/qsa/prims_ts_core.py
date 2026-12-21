# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PrimTS QToken-KvBlock-Sparse core attention for QSA."""

import bisect
import functools
import re
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import torch

from tensorrt_llm.logger import logger

from .params import QSASparseParams

_PREFILL_GROUP_SIZE = 4
# Prefill plans are capacity plans over a route count: the route offsets are
# padded with trailing empty routes to a multiple of this, so the request
# composition of a chunk does not create a plan (the wrapper requires
# routes <= rows, so chunks shorter than the bucket plan per row count).
_PREFILL_ROUTE_BUCKET = 256
# Cache padded host route offsets by row count and chunk-relative boundaries.
# Evict the oldest insertion first. Cache hits do not refresh that order.
_PREFILL_ROUTE_CACHE_SIZE = 256
# The wrapper re-prepares its launch, with a host readback of the route
# offsets, whenever the q/out shape changes. Full chunks share one shape;
# tail chunks are padded to this many rows so each padded shape keeps its
# own prepared plan instead of re-preparing on every tail. Decode rows are
# never padded.
_PREFILL_ROW_BUCKET = 64
# Query rows (requests x query tokens per request, so MTP counts draft tokens)
# below which Triton is faster under CUDA graphs (Rubin SM107 and B300, 32K
# context, TP2): the core ties at one row, the indexer until ~32 rows. On
# Rubin the Triton decode scorer runs at the K-bar streaming rate and the
# PrimTS scorer ties it at 32-64 rows and trails by 5-11% from 256 rows, so
# decode batches stay on Triton there.
_MIN_DECODE_ROWS = 2
_MIN_INDEXER_DECODE_ROWS = 32
_INDEXER_DECODE_PRIMTS_CAPABILITIES = ((10, 0), (10, 3))
_KV_BLOCK_SIZE = 4
_SUPPORTED_CAPABILITIES = ((10, 0), (10, 3), (10, 7))
_SUPPORTED_Q_DTYPES = (torch.float16, torch.bfloat16)
_SUPPORTED_KV_DTYPES = (torch.float16, torch.bfloat16, torch.float8_e4m3fn)
# Positional arguments the vendored metadata plan passes to run_fixed. A
# flashinfer wheel whose metadata csrc is older or newer than the vendored
# tree fails the TVM-FFI arity check at the first run instead of launching.
_METADATA_RUN_FIXED_ARGS = 15

PrimsTSGraphResources = dict[int, torch.Tensor]
_graph_resources: ContextVar[PrimsTSGraphResources | None] = ContextVar(
    "qsa_prims_ts_graph_resources", default=None
)


@contextmanager
def capture_prims_ts_graph_resources(resources: PrimsTSGraphResources) -> Iterator[None]:
    """Give the graph runner ownership of storage used by captured PrimTS launches."""
    token = _graph_resources.set(resources)
    try:
        yield
    finally:
        _graph_resources.reset(token)


@functools.cache
def _prims_ts_api():
    try:
        from ...prims_ts import (
            QTokenKvBlockSparsePagedTSWrapper,
            get_q_token_kv_block_sparse_max_workspace_size,
            get_q_token_kv_block_sparse_workspace_size,
            make_q_token_kv_block_sparse_qo_indptr,
        )
    except ImportError:
        return None
    return (
        QTokenKvBlockSparsePagedTSWrapper,
        get_q_token_kv_block_sparse_workspace_size,
        get_q_token_kv_block_sparse_max_workspace_size,
        make_q_token_kv_block_sparse_qo_indptr,
    )


def prims_ts_available() -> bool:
    return _prims_ts_api() is not None


@functools.cache
def _metadata_module_reason() -> str | None:
    from ...prims_ts.variants.q_token_kv_block_sparse_metadata import metadata

    try:
        module = metadata.get_metadata_module()
    except Exception as error:
        return f"the metadata module is unavailable: {error}"
    try:
        # Zero arguments never launch; TVM-FFI reports the bound arity.
        module.run_fixed()
    except (TypeError, RuntimeError) as error:
        arity = re.search(r"Expected (\d+) but got", str(error))
        if arity is None:
            return f"the metadata module is unavailable: {error}"
        if int(arity.group(1)) != _METADATA_RUN_FIXED_ARGS:
            return f"the flashinfer metadata module does not match the vendored tree: {error}"
    return None


def _unsupported_reason(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_size: int,
) -> str | None:
    if not q.is_cuda:
        return "requires CUDA tensors"
    if torch.cuda.get_device_capability(q.device) not in _SUPPORTED_CAPABILITIES:
        return "requires an SM100, SM103 or SM107 GPU"
    if not prims_ts_available():
        return "the vendored PrimTS package is not importable"
    if q.dtype not in _SUPPORTED_Q_DTYPES or k_cache.dtype not in _SUPPORTED_KV_DTYPES:
        return f"unsupported dtypes q={q.dtype} kv={k_cache.dtype}"
    if k_cache.dtype != q.dtype and k_cache.dtype != torch.float8_e4m3fn:
        return f"mismatched dtypes q={q.dtype} kv={k_cache.dtype}"
    if page_size % 4 != 0:
        return f"page size {page_size} is not a multiple of the sparse block size 4"
    if q.shape[-1] not in (64, 128, 256):
        return f"unsupported head_dim {q.shape[-1]}"
    return _metadata_module_reason()


@functools.cache
def _prims_ts_indexer_available() -> bool:
    try:
        from . import prims_ts_indexer  # noqa: F401
    except ImportError:
        return False
    return True


def use_prims_ts_indexer(
    params: QSASparseParams,
    q: torch.Tensor,
    *,
    tokens_per_block: int | None = None,
    is_decode: bool = False,
) -> bool:
    """Whether the indexer scoring runs on the PrimTS kernel instead of Triton.

    Follows ``sparse_core_backend`` unless ``indexer_backend`` is set:
    ``triton`` never, ``prims_ts`` always (raising if unsupported), ``auto``
    when the device and inputs qualify and decode batches are large enough on
    a part where the PrimTS scorer wins them.
    """
    backend = params.indexer_backend
    if backend == "follow":
        backend = params.sparse_core_backend
    if backend == "triton":
        return False
    if backend == "auto" and is_decode:
        if q.shape[0] < _MIN_INDEXER_DECODE_ROWS:
            return False
        if (
            q.is_cuda
            and torch.cuda.get_device_capability(q.device)
            not in _INDEXER_DECODE_PRIMTS_CAPABILITIES
        ):
            return False
    reason = None
    if not q.is_cuda:
        reason = "requires CUDA tensors"
    elif torch.cuda.get_device_capability(q.device) not in _SUPPORTED_CAPABILITIES:
        reason = "requires an SM100, SM103 or SM107 GPU"
    elif q.dtype != torch.bfloat16:
        reason = f"requires BF16 index queries, got {q.dtype}"
    elif tokens_per_block is not None and (
        tokens_per_block % params.compress_ratio != 0
        or 128 % (tokens_per_block // params.compress_ratio) != 0
    ):
        reason = f"unsupported page size {tokens_per_block}"
    elif not _prims_ts_indexer_available():
        reason = "the CUTLASS task-scheduling DSL is not importable"
    if reason is None:
        return True
    if backend == "prims_ts":
        raise RuntimeError(f"QSA PrimTS indexer {reason}")
    logger.warning_once(
        f"QSA PrimTS indexer unavailable ({reason}); using the Triton scorer",
        key="qsa_prims_ts_indexer_fallback",
    )
    return False


def resolve_sparse_core_backend(
    params: QSASparseParams,
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_size: int,
    is_decode: bool,
    num_rows: int,
) -> str:
    backend = params.sparse_core_backend
    if backend == "triton":
        return "triton"
    reason = _unsupported_reason(q, k_cache, page_size)
    if backend == "prims_ts":
        if reason is not None:
            raise RuntimeError(f"QSA sparse_core_backend=prims_ts {reason}")
        return "prims_ts"
    if reason is not None:
        logger.warning_once(
            f"QSA PrimTS sparse core unavailable ({reason}); using Triton",
            key="qsa_prims_ts_unavailable",
        )
        return "triton"
    # Small decode batches are launch-bound; PrimTS pays warp-specialization
    # barrier costs there and Triton stays faster.
    if is_decode and num_rows < _MIN_DECODE_ROWS:
        return "triton"
    return "prims_ts"


def _request_boundaries(request_indices: torch.Tensor) -> tuple[int, ...]:
    req = request_indices.to(torch.int64).cpu()
    change = torch.nonzero(req[1:] != req[:-1]).flatten() + 1
    return (0, *change.tolist(), req.numel())


def _pad_rows(t: torch.Tensor, rows: int, fill: float) -> torch.Tensor:
    padded = t.new_full((rows, *t.shape[1:]), fill)
    padded[: t.shape[0]] = t
    return padded


def slice_request_boundaries(cu_seq_lens: list[int], start: int, end: int) -> tuple[int, ...]:
    """Request boundaries of packed rows ``[start, end)`` from host cumulative lengths."""
    inner = cu_seq_lens[
        bisect.bisect_right(cu_seq_lens, start) : bisect.bisect_left(cu_seq_lens, end)
    ]
    return (0, *(offset - start for offset in inner), end - start)


def _run_abi(run_args) -> tuple:
    return tuple(
        (name, tuple(t.shape), tuple(t.stride()), t.dtype, t.device, t.data_ptr() % 16)
        for name, t in run_args
    )


class _Plan:
    __slots__ = ("wrapper", "abi")

    def __init__(self, wrapper) -> None:
        self.wrapper = wrapper
        # Run ABI of the last validated launch; None until one succeeds.
        self.abi: tuple | None = None


class _PrimsTSSparseCore:
    def __init__(self) -> None:
        self._plans: dict[tuple, _Plan] = {}
        self._workspace: torch.Tensor | None = None
        self._reserved_workspaces: set[tuple] = set()
        # Captures outside the graph runner have no teardown hook for these references.
        self._unmanaged_graph_resources: PrimsTSGraphResources = {}
        self._qo_indptr: dict[tuple, torch.Tensor] = {}
        self._qo_indptr_key: tuple | None = None
        self._qo_indptr_buffer_key: tuple | None = None
        self._host_route_offsets: dict[tuple[int, tuple[int, ...]], torch.Tensor] = {}
        self._lock = threading.Lock()
        # Workspace replacements that dropped prepared plans (see plan_drops()).
        self.plan_drops = 0

    def clear(self, device_index: int | None = None) -> None:
        """Release cached PrimTS plans, shared workspace, and route buffers.

        Args:
            device_index: CUDA device index to clear, or ``None`` to clear all devices.
        """
        with self._lock:
            from tensorrt_llm._torch.memory_buffer_utils import release_guard

            with release_guard():
                ws = self._workspace
                if ws is not None and (device_index is None or ws.device.index == device_index):
                    self._workspace = None
                if device_index is None:
                    if self._plans:
                        self.plan_drops += 1
                    self._plans.clear()
                    self._qo_indptr.clear()
                    self._qo_indptr_key = None
                    self._qo_indptr_buffer_key = None
                    self._host_route_offsets.clear()
                    self._unmanaged_graph_resources.clear()
                else:
                    dropped_keys = [k for k in self._plans if k[0] == device_index]
                    if dropped_keys:
                        self.plan_drops += 1
                    for key in dropped_keys:
                        del self._plans[key]
                    for key in [k for k in self._qo_indptr if k[0] == device_index]:
                        del self._qo_indptr[key]
                    if self._qo_indptr_key is not None and self._qo_indptr_key[0] == device_index:
                        self._qo_indptr_key = None
                        self._qo_indptr_buffer_key = None
                    for key, (_, res_ws) in list(self._unmanaged_graph_resources.items()):
                        if res_ws.device.index == device_index:
                            del self._unmanaged_graph_resources[key]

    def _workspace_for(self, nbytes: int, device: torch.device) -> torch.Tensor:
        ws = self._workspace
        if ws is None or ws.device != device or ws.numel() < nbytes:
            if ws is not None:
                # PrimTS launches use one ordered lane. Protect eager uses still
                # queued on that lane when tensors were allocated on another stream.
                ws.record_stream(torch.cuda.current_stream(ws.device))
                if ws.device != device:
                    self._reserved_workspaces.clear()
            ws = torch.zeros(nbytes, dtype=torch.uint8, device=device)
            if self._plans:
                self.plan_drops += 1
            self._plans.clear()
            self._workspace = ws
        return ws

    def reserve_workspace(
        self,
        *,
        max_num_tokens: int,
        max_prefill_tokens: int,
        max_num_requests: int,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        block_topk: int,
        max_seq_len_kv: int,
        device: torch.device,
        q_dtype: torch.dtype,
        kv_dtype: torch.dtype,
        out_dtype: torch.dtype,
    ) -> None:
        if device.type != "cuda":
            return
        max_num_tokens = max(max_num_tokens, 1)
        max_prefill_tokens = max(max_prefill_tokens, 1)
        max_num_requests = max(max_num_requests, 1)
        effective_q_dtype = torch.float8_e4m3fn if kv_dtype == torch.float8_e4m3fn else q_dtype
        padded_prefill_tokens = -(-max_prefill_tokens // _PREFILL_ROW_BUCKET) * _PREFILL_ROW_BUCKET
        segments = min(max_num_requests + 1, padded_prefill_tokens)
        raw_routes = segments + (padded_prefill_tokens - segments) // _PREFILL_GROUP_SIZE
        max_prefill_routes = min(
            padded_prefill_tokens,
            -(-raw_routes // _PREFILL_ROUTE_BUCKET) * _PREFILL_ROUTE_BUCKET,
        )
        reserve_key = (
            device.index,
            max_num_tokens,
            padded_prefill_tokens,
            max_num_requests,
            max_prefill_routes,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            page_size,
            block_topk,
            max_seq_len_kv,
            effective_q_dtype,
            kv_dtype,
            out_dtype,
        )
        with self._lock:
            if reserve_key in self._reserved_workspaces:
                return
            if torch.cuda.is_current_stream_capturing():
                return
            _, _, max_workspace_size, _ = _prims_ts_api()
            common = dict(
                block_topk=block_topk,
                max_seq_len_kv=max_seq_len_kv,
                device=device,
                q_dtype=effective_q_dtype,
                kv_dtype=kv_dtype,
                out_dtype=out_dtype,
                kv_block_size=_KV_BLOCK_SIZE,
            )
            decode_bytes = max_workspace_size(
                max_num_tokens,
                max_num_requests,
                num_qo_heads,
                num_kv_heads,
                head_dim,
                page_size,
                group_sizes=(1,),
                packed_query=False,
                split_kv=True,
                **common,
            )
            prefill_bytes = max_workspace_size(
                padded_prefill_tokens,
                max_num_requests,
                num_qo_heads,
                num_kv_heads,
                head_dim,
                page_size,
                group_sizes=(_PREFILL_GROUP_SIZE,),
                max_num_routes=max_prefill_routes,
                packed_query=True,
                split_kv=False,
                **common,
            )
            self._workspace_for(max(decode_bytes, prefill_bytes), device)
            self._reserved_workspaces.add(reserve_key)

    def _route_offsets(
        self,
        make_qo_indptr,
        request_boundaries: tuple[int, ...],
        rows: int,
        device: torch.device,
    ) -> torch.Tensor:
        # The FlashInfer wrapper re-prepares, with host readbacks, whenever the
        # qo_indptr storage changes, so offsets live in one persistent buffer
        # per route count. The buffer is rewritten, stream-ordered, when the
        # layout differs from the previous call: once per chunk per layer with
        # several prefill chunks, never within a chunk's layers.
        layout = (device.index, rows, request_boundaries)
        if layout == self._qo_indptr_key:
            return self._qo_indptr[self._qo_indptr_buffer_key]
        host_key = (rows, request_boundaries)
        host = self._host_route_offsets.get(host_key)
        if host is None:
            host = make_qo_indptr(
                torch.tensor(request_boundaries, dtype=torch.int32, device="cpu"),
                rows,
                group_size=_PREFILL_GROUP_SIZE,
                device="cpu",
            )
            route_count = host.numel() - 1
            routes = min(rows, -(-route_count // _PREFILL_ROUTE_BUCKET) * _PREFILL_ROUTE_BUCKET)
            host = torch.cat([host, host[-1:].expand(routes - route_count)])
            if len(self._host_route_offsets) == _PREFILL_ROUTE_CACHE_SIZE:
                del self._host_route_offsets[next(iter(self._host_route_offsets))]
            self._host_route_offsets[host_key] = host
        buffer_key = (device.index, host.numel())
        buffer = self._qo_indptr.get(buffer_key)
        if buffer is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("QSA PrimTS route offsets must be allocated before capture")
            buffer = torch.empty(host.numel(), dtype=torch.int32, device=device)
            self._qo_indptr[buffer_key] = buffer
        buffer.copy_(host, non_blocking=True)
        self._qo_indptr_key = layout
        self._qo_indptr_buffer_key = buffer_key
        return buffer

    def run(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_table: torch.Tensor,
        block_ids: torch.Tensor,
        request_indices: torch.Tensor | None = None,
        query_positions: torch.Tensor | None = None,
        *,
        page_size: int,
        max_seq_len_kv: int,
        softmax_scale: float,
        is_decode: bool,
        seq_lens: torch.Tensor | None = None,
        request_boundaries: tuple[int, ...] | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        wrapper_cls, workspace_size, _, make_qo_indptr = _prims_ts_api()
        rows, num_qo_heads, head_dim = q.shape
        num_kv_heads = k_cache.shape[1]
        block_topk = block_ids.shape[-1]
        out_dtype = q.dtype

        if k_cache.dtype == torch.float8_e4m3fn and q.dtype != torch.float8_e4m3fn:
            # The sparse route has no BF16-Q/FP8-KV kernel, so Q is cast to FP8
            # with unit scale: the normed Q of this model sits well inside the
            # E4M3 range, and a per-call scale would need a host readback that
            # CUDA-graph capture forbids. This differs numerically from the
            # Triton sparse core, which upcasts K/V.
            from .kernels import triton_qsa_clamp_cast_fp8

            q = triton_qsa_clamp_cast_fp8(q)

        q = q.contiguous()
        if is_decode:
            if seq_lens is None:
                raise ValueError("QSA PrimTS decode needs per-request seq_lens")
            if request_indices is not None or query_positions is not None:
                raise ValueError("QSA PrimTS decode derives request metadata from seq_lens")
            num_requests = seq_lens.numel()
            if rows % num_requests:
                raise ValueError(
                    f"{rows} decode rows are not request-aligned over {num_requests} requests"
                )
            padded_rows = rows
            # The kernel derives request IDs and positions from seq_lens.
            route_q = q.view(num_requests, rows // num_requests, 1, num_qo_heads, head_dim)
            qo_indptr = None
            group_size = 1
            num_routes = rows
            split_kv = True
            metadata_args = (("seq_lens", seq_lens),)
        else:
            if request_indices is None or query_positions is None:
                raise ValueError("QSA PrimTS prefill needs request_indices and query_positions")
            if seq_lens is not None:
                raise ValueError("QSA PrimTS prefill takes per-row metadata, not seq_lens")
            request_indices = request_indices.to(torch.int32).contiguous()
            padded_rows = -(-rows // _PREFILL_ROW_BUCKET) * _PREFILL_ROW_BUCKET
            if padded_rows != rows:
                # Padding rows select no blocks and are sliced off the output.
                q = _pad_rows(q, padded_rows, 0)
                block_ids = _pad_rows(block_ids, padded_rows, -1)
                request_indices = _pad_rows(request_indices, padded_rows, 0)
                query_positions = _pad_rows(query_positions, padded_rows, 0)
            route_q = q
            metadata_args = (
                ("request_indices", request_indices),
                ("query_positions", query_positions),
            )
            if request_boundaries is None:
                # Host readback; callers with host sequence lengths pass the
                # boundaries to keep the stream running.
                request_boundaries = _request_boundaries(request_indices)
            with self._lock:
                qo_indptr = self._route_offsets(
                    make_qo_indptr, request_boundaries, padded_rows, q.device
                )
            group_size = _PREFILL_GROUP_SIZE
            num_routes = qo_indptr.numel() - 1
            split_kv = False

        # K/V caches are launch arguments, so one planned wrapper serves every
        # QSA layer with the same geometry and dtypes.
        key = (
            q.device.index,
            tuple(route_q.shape[:-2]),
            num_routes,
            group_size,
            is_decode,
            max_seq_len_kv,
            q.dtype,
            k_cache.dtype,
            out_dtype,
            split_kv,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            page_size,
            block_topk,
        )
        result = out
        if out is None or padded_rows != rows:
            out = torch.empty(
                (padded_rows, num_qo_heads, head_dim), dtype=out_dtype, device=q.device
            )
        with self._lock:
            plan = self._plans.get(key)
            if plan is None:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("QSA PrimTS plan must be prepared before CUDA-graph capture")
                nbytes = workspace_size(
                    num_routes,
                    num_qo_heads,
                    num_kv_heads,
                    head_dim,
                    page_size,
                    block_topk=block_topk,
                    max_seq_len_kv=max_seq_len_kv,
                    device=q.device,
                    q_dtype=q.dtype,
                    kv_dtype=k_cache.dtype,
                    out_dtype=out_dtype,
                    packed_query=not is_decode,
                    group_size=group_size,
                    kv_block_size=_KV_BLOCK_SIZE,
                    split_kv=split_kv,
                )
                workspace = self._workspace_for(nbytes, q.device)
                wrapper = wrapper_cls()
                wrapper.plan(
                    num_routes,
                    num_qo_heads,
                    num_kv_heads,
                    head_dim,
                    _KV_BLOCK_SIZE,
                    page_size,
                    block_topk,
                    max_seq_len_kv,
                    device=q.device,
                    workspace_buffer=workspace,
                    group_size=group_size,
                    packed_query=not is_decode,
                    split_kv=split_kv,
                    q_dtype=q.dtype,
                    kv_dtype=k_cache.dtype,
                    out_dtype=out_dtype,
                )
                plan = self._plans[key] = _Plan(wrapper)
            resources = _graph_resources.get()
            if resources is not None or torch.cuda.is_current_stream_capturing():
                # Captured graphs read only the caller-owned workspace (fixed-Q
                # offsets and placeholders live in immutable process-lifetime
                # caches), so only the workspace must outlive the graph.
                workspace = self._workspace
                assert workspace is not None
                if resources is None:
                    resources = self._unmanaged_graph_resources
                resources[id(workspace)] = workspace
            wrapper = plan.wrapper
            run_out = out.view_as(route_q) if is_decode else out
            run_args = (
                ("q", route_q),
                ("k_cache", k_cache),
                ("v_cache", v_cache),
                ("block_table", block_table),
                ("block_ids", block_ids),
                *metadata_args,
                *((("qo_indptr", qo_indptr),) if qo_indptr is not None else ()),
                ("out", run_out),
            )
            abi = _run_abi(run_args)
            try:
                # The wrapper's per-call validation costs host time. It covers
                # the same tensors as abi, so a repeat of the ABI this wrapper
                # last validated can skip it.
                wrapper.run(
                    route_q,
                    (k_cache, v_cache),
                    block_table,
                    block_ids,
                    request_indices,
                    query_positions,
                    seq_lens=seq_lens,
                    qo_indptr=qo_indptr,
                    sm_scale=softmax_scale,
                    out=run_out,
                    validate=plan.abi != abi,
                )
            except RuntimeError as error:
                previous, plan.abi = plan.abi, None
                if previous is None:
                    detail = "no validated run for this plan"
                elif previous == abi:
                    detail = "validation skipped for an unchanged ABI"
                else:
                    changed = [(a, b) for a, b in zip(previous, abi) if a != b]
                    detail = f"ABI changes vs the last validated run: {changed}"
                raise RuntimeError(f"{error}; {detail}") from error
            plan.abi = abi
        if result is None:
            return out[:rows]
        if result is not out:
            result.copy_(out[:rows])
        return result


_CORE = _PrimsTSSparseCore()


def clear_prims_ts_core(device_index: int | None = None) -> None:
    """Release cached plans, workspace, and route buffers held by the process-wide QSA PrimTS core.

    Call only after every CUDA graph that may replay a PrimTS launch is reset
    and device work is synchronized. KV-cache sleep keeps its graphs; do not
    call this function there or while another executor on the same device is live.

    Args:
        device_index: CUDA device index to clear, or ``None`` to clear all devices.
    """
    _CORE.clear(device_index=device_index)


def plan_drops() -> int:
    """How many times workspace growth or ``clear()`` dropped prepared plans of the process-wide core.

    The next eager run of each dropped shape prepares it again. A CUDA graph capture of that shape
    with no eager run first cannot, so a capture pass skips its eager forwards only when no plan
    was dropped since the warmup-only pass prepared them.
    """
    return _CORE.plan_drops


def prims_ts_sparse_gqa(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    block_ids: torch.Tensor,
    request_indices: torch.Tensor | None = None,
    query_positions: torch.Tensor | None = None,
    *,
    page_size: int,
    max_seq_len_kv: int,
    softmax_scale: float,
    is_decode: bool,
    seq_lens: torch.Tensor | None = None,
    request_boundaries: tuple[int, ...] | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sparse GQA over HND paged K/V from compact indexer block IDs.

    ``block_ids`` is the ``[rows, block_topk]`` Int32 Top-K output; the causal
    tail is added by the kernel. Decode rows are request-aligned: every request
    contributes the same number of consecutive rows ending at its KV length,
    ``seq_lens`` holds those lengths and ``block_table`` has one row per
    request, so the fixed ``[requests, rows_per_request, 1, Hq, D]`` layout
    with split-KV needs no per-row metadata. Prefill packs rows into
    request-safe groups of four from ``request_indices`` and
    ``query_positions``, using host ``request_boundaries`` (row offsets of
    request starts plus the row count) when given. ``out``, when given,
    receives the result in place.
    """
    return _CORE.run(
        q,
        k_cache,
        v_cache,
        block_table,
        block_ids,
        request_indices,
        query_positions,
        page_size=page_size,
        max_seq_len_kv=max_seq_len_kv,
        softmax_scale=softmax_scale,
        is_decode=is_decode,
        seq_lens=seq_lens,
        request_boundaries=request_boundaries,
        out=out,
    )


def reserve_prims_ts_workspace(
    *,
    max_num_tokens: int,
    max_prefill_tokens: int,
    max_num_requests: int,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    block_topk: int,
    max_seq_len_kv: int,
    device: torch.device,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    out_dtype: torch.dtype,
) -> None:
    """Size the shared QSA PrimTS workspace once to cover decode and prefill capacities."""
    _CORE.reserve_workspace(
        max_num_tokens=max_num_tokens,
        max_prefill_tokens=max_prefill_tokens,
        max_num_requests=max_num_requests,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        block_topk=block_topk,
        max_seq_len_kv=max_seq_len_kv,
        device=device,
        q_dtype=q_dtype,
        kv_dtype=kv_dtype,
        out_dtype=out_dtype,
    )


__all__ = [
    "PrimsTSGraphResources",
    "capture_prims_ts_graph_resources",
    "clear_prims_ts_core",
    "plan_drops",
    "prims_ts_available",
    "prims_ts_sparse_gqa",
    "reserve_prims_ts_workspace",
    "resolve_sparse_core_backend",
    "slice_request_boundaries",
]
