# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Stream-local MXFP4 prefill for single-request CSA2 groups."""

import os
import threading
from collections import OrderedDict
from math import prod

import torch

from tensorrt_llm._torch.kernels.blackwell.top_k import selfsampling_topk_run_prefill
from tensorrt_llm._torch.kernels.blackwell.top_k.gvr_topk_decode_self_sampling_host import (
    workspace_bytes,
)
from tensorrt_llm._torch.modules.multi_stream_utils import private_stream

from ._kernels.api import ThrowawayTopK
from .compact import compile_compaction
from .filter import make as make_filter
from .guard import compile_guards

_TOP_K = 512
_HEADS = 32
_MAX_ROWS = 65536
_MAX_KEYS = 524288
_HEADER = 8
_DEFAULT_CAPACITY = 9216
_WIDE_CAPACITY = 16384
_WIDE_THRESHOLD = 393216
_GRAPH_OPTION = os.environ.get("TLLM_GVR_V2_FUSED_GRAPH", "1")
_MAX_PLANS = int(os.environ.get("TLLM_GVR_V2_FUSED_PLANS", "640"))
if _GRAPH_OPTION not in ("0", "1") or not 1 <= _MAX_PLANS <= 1024:
    raise ValueError("Expected a graph switch of 0 or 1 and between 1 and 1024 plans")
_USE_GRAPH = _GRAPH_OPTION == "1"
_MAX_STREAMS = 4
_LOCAL = threading.local()
_CACHE_LOCK = threading.Lock()
_CAPTURE_LOCK = threading.Lock()
_MODES = ("warm", "capture", "replay", "external", "eager")


def _token() -> object:
    # A worker token avoids thread ID reuse and never holds a reference to its Thread.
    if not hasattr(_LOCAL, "token"):
        _LOCAL.token = object()
    return _LOCAL.token


class _Workspace:
    """Share storage across layer calls and plans with the same row capacity."""

    def __init__(self, device: torch.device, capacity: int, wide: bool) -> None:
        self.device = device
        self.capacity = capacity

        def empty(*dims: int, dtype: torch.dtype = torch.int32) -> torch.Tensor:
            return torch.empty(dims, device=device, dtype=dtype)

        self.inputs = (
            empty(capacity, _HEADS, 64, dtype=torch.int8),
            empty(capacity, _HEADS),
            empty(capacity, _HEADS, dtype=torch.float32),
            empty(_MAX_KEYS, 64, dtype=torch.int8),
            empty(_MAX_KEYS),
            empty(capacity),
        )
        self.starts = torch.zeros(capacity, device=device, dtype=torch.int32)
        self.bad_key = empty(1)
        columns = _WIDE_CAPACITY if wide else _DEFAULT_CAPACITY
        self.scores = empty(capacity * columns, dtype=torch.float32)
        self.positions = empty(capacity * columns)
        self.local_ids = empty(capacity, _TOP_K)
        self.lengths = empty(capacity)
        self.wide_banks = empty(capacity, columns + _HEADER, dtype=torch.int64) if wide else None

        # ThrowawayTopK requests output, counts, threshold metadata, candidate arena and samples.
        # The arena must also hold one recovery tile for the largest prefix.
        self.buffers = (
            empty(capacity * _TOP_K),
            empty(capacity),
            empty(capacity * (_HEADS + 1) + _MAX_KEYS + 64, dtype=torch.float32),
            empty(
                max(
                    capacity * (_DEFAULT_CAPACITY + _HEADER),
                    4 * (_MAX_KEYS // 2 + _WIDE_CAPACITY + _HEADER),
                ),
                dtype=torch.int64,
            ),
            empty(capacity * 288, dtype=torch.float32),
        )
        self.cursor = 0

    def allocate(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        if self.cursor >= len(self.buffers):
            raise RuntimeError("Unexpected prefill workspace request")
        buf = self.buffers[self.cursor]
        self.cursor += 1
        size = prod(shape)
        if buf.dtype != dtype or size > buf.numel():
            raise RuntimeError(f"Incompatible prefill workspace request for {shape} {dtype}")
        return buf[:size].view(shape)


class _Staging:
    """Keep only workspace views for the most recent unpadded shape."""

    def __init__(self, inputs: tuple[torch.Tensor, ...], ids: torch.Tensor, rows: int, keys: int):
        self.shape = (rows, keys)
        limits = (rows, rows, rows, keys, keys, rows)
        self.main = tuple(buf[:n] for buf, n in zip(inputs, limits))
        self.tails = tuple(
            (i, buf[n:]) for i, (buf, n) in enumerate(zip(inputs, limits)) if len(buf) > n
        )
        self.ids = ids[:rows]

    def copy(self, inputs: tuple[torch.Tensor, ...]) -> None:
        for dst, src in zip(self.main, inputs):
            dst.copy_(src, non_blocking=True)
        # Broadcast the last valid row over the padding, including padded keys.
        for i, dst in self.tails:
            dst.copy_(inputs[i][-1:], non_blocking=True)


class _Pipeline:
    """Bind the sample, filter, select and recovery stages to one padded shape."""

    def __init__(self, pool: _Workspace, rows: int, keys: int, gvr_scratch: torch.Tensor) -> None:
        self.staging: _Staging | None = None
        self.gvr_scratch = gvr_scratch
        self.graph: torch.cuda.CUDAGraph | None = None
        self.warm = False
        self.inputs = tuple(
            buf[: keys if i in (3, 4) else rows] for i, buf in enumerate(pool.inputs)
        )
        q, q_scale, weights, k, k_scale, self.ends = self.inputs
        self.starts = pool.starts[:rows]
        self.engine = engine = ThrowawayTopK(
            q,
            k,
            weights,
            self.starts,
            self.ends,
            k_scale=k_scale,
            q_scale=q_scale,
            top_k=_TOP_K,
            logits_dtype=torch.float32,
            pdl=True,
            math_mode="relu_strict",
            compression_ratio=2,
            _filter_config={"buffers": pool.allocate},
        )
        self.ids = engine.output
        self.queue = engine.recovery_queue
        self.counts = engine.counts
        self.sample, short_filter, _, self.repair = (stage.run for _, stage in engine.stages)
        self.banks = engine.candidates
        if (
            len(self.banks) != rows
            or self.banks.dtype != torch.int64
            or engine.recovery_qtile != 4
            or engine.glm_kv_parts != 1
        ):
            raise RuntimeError("Incompatible MXFP4 candidate layout")

        if keys < 32768 or self.banks.shape[1] != _DEFAULT_CAPACITY + _HEADER:
            # Match the native H32 K512 filter's two-way KV schedule.
            dual = keys >= 32768 or (rows >= 8192 and keys >= 16384)
            bank_count = 8 if dual else 4
            self.route = "short"
            self.filter = short_filter
        else:
            self.route = "dual"
            if pool.wide_banks is not None:
                self.route = "wide"
                self.banks = pool.wide_banks[:rows]
            self.filter = make_filter(
                q,
                q_scale,
                weights,
                k,
                k_scale,
                self.ends,
                keys,
                engine.thresholds,
                self.banks,
                self.counts,
                engine=engine,
            )
            bank_count = self.filter.banks_per_row
            self.check_keys, self.check_rows = compile_guards(torch.cuda.current_device())
            self.bad_key = pool.bad_key
            self.weight_bits = weights.view(torch.int32)

        self.pack, self.remap = compile_compaction(bank_count, torch.cuda.current_device())
        width = self.banks.shape[1] - _HEADER
        self.scores = pool.scores[: rows * width].view(rows, width)
        self.positions = pool.positions[: rows * width].view(rows, width)
        self.lengths = pool.lengths[:rows]
        self.local_ids = pool.local_ids[:rows]
        if self.scores.dtype != torch.float32 or not self.scores.is_contiguous():
            raise RuntimeError("The cutoff remap requires compact FP32 scores")

    def run(self) -> None:
        self.sample()
        self.filter()
        if self.route != "short":
            # Validate the staged inputs on every replay, including external graphs.
            self.bad_key.zero_()
            self.check_keys(self.inputs[4], self.bad_key)
            self.check_rows(self.inputs[1], self.weight_bits, self.bad_key, self.counts)
        self.pack(
            self.banks,
            self.ends,
            self.counts,
            self.queue,
            self.scores,
            self.positions,
            self.lengths,
        )
        selfsampling_topk_run_prefill(
            self.scores, self.starts, self.lengths, self.local_ids, workspace=self.gvr_scratch
        )
        self.remap(self.scores, self.local_ids, self.positions, self.lengths, self.ends, self.ids)
        self.repair()


class _Execution:
    """Shared launch state. No references to the request, plan cache or workspaces."""

    def __init__(self, stream: torch.cuda.Stream):
        self.stream = stream
        self.calls = dict.fromkeys(_MODES, 0)
        self.last_mode = "none"

    def launch(self, plan: _Pipeline, capturing: bool) -> str:
        if capturing:
            # An outer graph must record the kernels, never a nested private capture.
            plan.run()
            mode = "external"
        elif not plan.warm:
            # Serialize the first calls into the upstream JIT launcher cache.
            with _CAPTURE_LOCK:
                plan.run()
            plan.warm = True
            mode = "warm" if _USE_GRAPH else "eager"
        elif not _USE_GRAPH:
            plan.run()
            mode = "eager"
        else:
            mode = "replay"
            if plan.graph is None:
                with _CAPTURE_LOCK:
                    plan.graph = self._record(plan)
                mode = "capture"
            plan.graph.replay()
        self.calls[mode] += 1
        self.last_mode = mode
        return mode

    def _record(self, plan: _Pipeline) -> torch.cuda.CUDAGraph:
        # Recording directly on the caller's stream could capture another host
        # thread's work. TensorRT-LLM reserves this unpooled stream per device.
        # _CAPTURE_LOCK serializes recording. Only replay enqueues GPU execution.
        stream = private_stream(self.stream.device.index, "gvr_v2_fused_capture")
        with torch.cuda.stream(stream):
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                plan.run()
            finally:
                graph.capture_end()
        return graph


class _Cache:
    """Two growable arenas, for ordinary and wide prefixes, and a bounded shape LRU."""

    def __init__(self, stream: torch.cuda.Stream):
        self.device = stream.device
        self.execution = _Execution(stream)
        self.plans: OrderedDict[tuple[int, int], _Pipeline] = OrderedDict()
        self.pools: dict[bool, _Workspace] = {}
        self.evictions = 0
        self.hits = 0
        # Explicit per-stream scratch avoids racing TensorRT-LLM's device-wide slab.
        self.gvr_scratch = torch.zeros(
            workspace_bytes() // 4, device=self.device, dtype=torch.int32
        )

    def plan(self, rows: int, keys: int) -> _Pipeline:
        key = (rows, keys)
        plan = self.plans.get(key)
        if plan is not None:
            self.hits += 1
            self.plans.move_to_end(key)
            return plan
        wide = keys > _WIDE_THRESHOLD
        pool = self.pools.get(wide)
        if pool is None or rows > pool.capacity:
            if pool is not None:
                # Outstanding make() handles still own all tensors their graphs access.
                for old in list(self.plans):
                    if (old[1] > _WIDE_THRESHOLD) == wide:
                        del self.plans[old]
                        self.evictions += 1
                del self.pools[wide], pool
            capacity = max(512, 1 << (rows - 1).bit_length())
            # A later eager call may run outside the warm-up inference context.
            with torch.inference_mode(False):
                self.pools[wide] = pool = _Workspace(self.device, capacity, wide)
        if len(self.plans) >= _MAX_PLANS:
            self.plans.popitem(last=False)
            self.evictions += 1
        pool.cursor = 0
        with _CAPTURE_LOCK:
            plan = _Pipeline(pool, rows, keys, self.gvr_scratch)
        if pool.cursor != len(pool.buffers):
            raise RuntimeError("Missing prefill workspace request")
        self.plans[key] = plan
        return plan


_CACHES: OrderedDict[tuple[object, torch.device, int], _Cache] = OrderedDict()


def _cache(stream: torch.cuda.Stream) -> _Cache:
    key = (_token(), stream.device, stream.cuda_stream)
    with _CACHE_LOCK:
        cache = _CACHES.get(key)
        if cache is not None:
            _CACHES.move_to_end(key)
            return cache
        if len(_CACHES) >= _MAX_STREAMS:
            _CACHES.popitem(last=False)
    # Only this thread owns this key. Never hold the registry lock during CUDA allocation.
    cache = _Cache(stream)
    with _CACHE_LOCK:
        if len(_CACHES) >= _MAX_STREAMS:
            _CACHES.popitem(last=False)
        _CACHES[key] = cache
    return cache


def clear_cache() -> None:
    """Drop this thread's current stream cache. Explicit make() handles remain valid."""
    stream = torch.cuda.current_stream()
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Release plans outside graph capture")
    with _CACHE_LOCK:
        old = _CACHES.pop((_token(), stream.device, stream.cuda_stream), None)
    del old


def graph_stats() -> dict[str, int | str]:
    """Report this thread and stream's host counters without synchronizing the device."""
    stream = torch.cuda.current_stream()
    with _CACHE_LOCK:
        cache = _CACHES.get((_token(), stream.device, stream.cuda_stream))
    data = dict.fromkeys(_MODES, 0) if cache is None else dict(cache.execution.calls)
    return dict(
        **data,
        last_mode=cache.execution.last_mode if cache else "none",
        plans=len(cache.plans) if cache else 0,
        hits=cache.hits if cache else 0,
        evictions=cache.evictions if cache else 0,
        captures=data["capture"],
        replays=data["replay"] + data["capture"],
        graphs=sum(p.graph is not None for p in cache.plans.values()) if cache else 0,
    )


class _Invocation:
    """Bind the original tensors to a reusable stream-local plan before capture."""

    def __init__(self, tensors: tuple[torch.Tensor, ...], rows: int, keys: int) -> None:
        self.inputs = tensors
        self.device = tensors[0].device
        stream = torch.cuda.current_stream()
        self.stream = stream.cuda_stream
        self.owner = _token()
        self.last_mode = "none"
        padded_rows = (rows + 7) // 8 * 8
        padded_keys = (keys + 255) // 256 * 256
        cache = _cache(stream)
        self.execution = cache.execution
        self.pipeline = plan = cache.plan(padded_rows, padded_keys)
        staging = plan.staging
        if staging is None or staging.shape != (rows, keys):
            # A retained make() handle must keep its own unpadded binding.
            with torch.inference_mode(False):
                plan.staging = staging = _Staging(plan.inputs, plan.ids, rows, keys)
        self.staging = staging
        self.ids = staging.ids
        self.route = plan.route
        self.recovery_queue = plan.queue

    def __call__(self) -> torch.Tensor:
        if (
            _token() is not self.owner
            or torch.cuda.current_device() != self.device.index
            or torch.cuda.current_stream().cuda_stream != self.stream
        ):
            raise RuntimeError(
                "Use the originating host thread, CUDA device and stream for this plan"
            )
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing and not self.pipeline.warm:
            raise RuntimeError("Warm up the plan before capturing it")
        return self._launch(capturing)

    def _launch(self, capturing: bool) -> torch.Tensor:
        self.staging.copy(self.inputs)
        self.last_mode = self.execution.launch(self.pipeline, capturing)
        return self.ids


def make(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    ends: torch.Tensor,
    width: int | None = None,
) -> _Invocation:
    """Bind prefill_topk inputs on the current stream. Keep the plan alive during graph replay.

    Use width to check that the caller's logical score width covers all keys.
    Warm up the plan before capture.
    """
    if q.ndim != 3 or k.ndim != 2:
        raise ValueError("Expected q [M, 32, 64] and k [N, 64]")
    rows, keys = len(q), len(k)
    if not (1 <= rows <= _MAX_ROWS and 8192 <= keys <= _MAX_KEYS) or (
        width is not None and width < keys
    ):
        raise ValueError(f"Unsupported prefill shape ({rows}, {keys})")
    if (
        not q.is_cuda
        or torch.cuda.current_device() != q.device.index
        or torch.cuda.get_device_capability(q.device) != (10, 0)
    ):
        raise ValueError("GVR_V2_Fused requires inputs on the current SM100 GPU")
    specs = (
        (q, (rows, _HEADS, 64), torch.int8),
        (q_scale, (rows, _HEADS), torch.int32),
        (weights, (rows, _HEADS), torch.float32),
        (k, (keys, 64), torch.int8),
        (k_scale, (keys,), torch.int32),
        (ends, (rows,), torch.int32),
    )
    for tensor, shape, dtype in specs:
        if tensor.device != q.device or tensor.shape != shape or tensor.dtype != dtype:
            raise ValueError(
                f"Expected {shape} {dtype} on {q.device}, received "
                f"{tensor.shape} {tensor.dtype} on {tensor.device}"
            )
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Create and warm a make() handle before external graph capture")
    # Never attach a CopyBackwards graph to cached FP32 input staging.
    if weights.requires_grad:
        weights = weights.detach()
    return _Invocation((q, q_scale, weights, k, k_scale, ends), rows, keys)


def prefill_topk(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    ends: torch.Tensor,
) -> torch.Tensor:
    """Return a borrowed int32 view [M, 512] of logical key indices. Missing keys use -1.

    Supply dense shared keys and zero-based causal prefixes on the current SM100 GPU.
    Consume the result before the next call on this stream. Use serial calls on each stream.

    Args:
        q: Packed MXFP4 query bytes, int8 [M, 32, 64].
        q_scale: Four query scale exponents per int32, [M, 32].
        weights: Float32 head weights [M, 32].
        k: Packed MXFP4 key bytes, int8 [N, 64].
        k_scale: Four key scale exponents per int32, [N].
        ends: Nondecreasing int32 exclusive bounds [M]. The caller guarantees values in [0, N].
    """
    # make() already checked this thread's stream and rejected external capture.
    return make(q, q_scale, weights, k, k_scale, ends)._launch(False)
