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

"""Stream-local native GVR V2 MXFP4 prefill Top-512 for single-request CSA2 groups.

Standalone calls share up to four (worker, stream) caches across all GPUs and workers.
Each holds one arena and staged plans. Live make() handles can retain an evicted arena.
"""

from __future__ import annotations

import functools
import os
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch

from tensorrt_llm._torch.modules.multi_stream_utils import private_stream
from tensorrt_llm._torch.nccl_window_graph import defer_capture_gc

from .exact_fallback import GvrV2ExactStreamFallback
from .primitives import BANK_HEADER
from .self_sample_ladder import GvrV2SelfSampleAndLadder
from .stage_check import GvrV2ZeroCopyCheck
from .stream_filter import GvrV2FusedStream7Q
from .verify_refine import GvrV2VerifyAndRefine

__all__ = ["clear_cache", "graph_stats", "make", "prefill_topk"]

_TOP_K = 512
_HEADS = 32
_MAX_ROWS = 65536
_MIN_KEYS = 8192
_MAX_KEYS = 524288
_BANK_CAPACITY = 16384
_ROW_WORDS = BANK_HEADER + _BANK_CAPACITY
_NUM_SAMPLE_TILES = 16
_LADDER_AIM = 896
_KIDS_CAP = 1536
_GRAPH_OPTION = os.environ.get("TLLM_GVR_V2_FUSED_GRAPH", "1")
_MAX_PLANS = int(os.environ.get("TLLM_GVR_V2_FUSED_PLANS", "640"))
if _GRAPH_OPTION not in ("0", "1") or not 1 <= _MAX_PLANS <= 1024:
    raise ValueError("Expected a graph switch of 0 or 1 and between 1 and 1024 plans")
_USE_GRAPH = _GRAPH_OPTION == "1"
_MAX_STREAMS = 4
_LOCAL = threading.local()
_CACHE_LOCK = threading.Lock()
_CAPTURE_LOCK = threading.Lock()
_COMPILE_LOCK = threading.Lock()
_COMPILE_CACHE: dict[tuple, Callable] = {}
_MODES = ("warm", "capture", "replay", "external", "eager")


def _token() -> object:
    # A worker token avoids thread ID reuse and never holds a reference to its Thread.
    if not hasattr(_LOCAL, "token"):
        _LOCAL.token = object()
    return _LOCAL.token


def _as_cute(tensor: torch.Tensor) -> cute.Tensor:
    return cute.runtime.from_dlpack(tensor, assumed_align=16)


def _is_aligned_contig(tensor: torch.Tensor) -> bool:
    return not tensor.is_neg() and tensor.is_contiguous() and tensor.data_ptr() % 16 == 0


def _get_compiled(key: tuple, factory: Callable[[], Callable]) -> Callable:
    fn = _COMPILE_CACHE.get(key)
    if fn is not None:
        return fn
    with _COMPILE_LOCK:
        fn = _COMPILE_CACHE.get(key)
        if fn is None:
            fn = factory()
            _COMPILE_CACHE[key] = fn
        return fn


def _choose_kv_splits(rows: int, num_sms: int) -> int:
    qb = (rows + 6) // 7
    if qb >= (num_sms * 3) // 4:
        return 1
    for splits in (1, 2, 4):
        if qb * splits >= num_sms:
            return splits
    return 4


class _Workspace:
    """Share staging and intermediate storage across plans with the same row capacity."""

    def __init__(
        self,
        device: torch.device,
        capacity: int,
        *,
        max_keys: int = _MAX_KEYS,
        packed: bool = False,
    ) -> None:
        self.device = device
        self.capacity = capacity
        self.packed = packed
        # Only the fixed model arena records graphs. Their addresses and geometry stay
        # valid across plan eviction, so keep them until the arena itself is released.
        self.graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] | None = (
            {} if packed and _USE_GRAPH else None
        )
        max_qb = max((capacity + 6) // 7, 2)
        p_cap = max_qb * 7
        key_capacity = (max_keys + 255) // 256 * 256

        def empty(*dims: int, dtype: torch.dtype = torch.int32) -> torch.Tensor:
            return torch.empty(dims, device=device, dtype=dtype)

        def zeros(*dims: int, dtype: torch.dtype = torch.int32) -> torch.Tensor:
            return torch.zeros(dims, device=device, dtype=dtype)

        self.inputs = (
            empty(capacity, _HEADS, 64, dtype=torch.int8),
            empty(capacity, _HEADS),
            empty(capacity, _HEADS, dtype=torch.float32),
            empty(key_capacity, 64, dtype=torch.int8),
            empty(key_capacity),
            empty(capacity),
        )
        self.ks_utccp = empty(key_capacity)
        self.bad_key = zeros(512)
        self.miss_q = zeros(capacity + 64)
        self.w_meta = zeros(max_qb, 128)
        self.ladder_meta = zeros(p_cap, 4, dtype=torch.float32)
        self.q_max_end = zeros(max_qb)
        self.row_bad = zeros(p_cap)
        # The filter writes all active counts and their bounded payloads before verification.
        self.cand_banks = empty(p_cap, _ROW_WORDS)
        self.output = empty(capacity, _TOP_K)

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        """Keep all buffers alive until the forward stream finishes its work."""
        for tensor in (
            *self.inputs,
            self.ks_utccp,
            self.bad_key,
            self.miss_q,
            self.w_meta,
            self.ladder_meta,
            self.q_max_end,
            self.row_bad,
            self.cand_banks,
            self.output,
        ):
            tensor.record_stream(stream)


class _Staging:
    """Keep only workspace views for the most recent unpadded shape."""

    def __init__(
        self,
        inputs: tuple[torch.Tensor, ...],
        ids: torch.Tensor,
        rows: int,
        keys: int,
    ) -> None:
        self.shape = (rows, keys)
        limits = (rows, rows, rows, keys, keys, rows)
        self.main = tuple(buf[:n] for buf, n in zip(inputs, limits))
        self.row_tails = tuple(
            (i, buf[n:])
            for i, (buf, n) in enumerate(zip(inputs, limits))
            if i not in (3, 4) and len(buf) > n
        )
        self.key_tails = tuple(
            buf[n:]
            for i, (buf, n) in enumerate(zip(inputs, limits))
            if i in (3, 4) and len(buf) > n
        )
        self.ids = ids[:rows]

    def copy(self, inputs: tuple[torch.Tensor, ...]) -> None:
        for i, (dst, src) in enumerate(zip(self.main, inputs)):
            # A single packed tile may have gathered directly into the logical key views.
            if i in (3, 4) and not src.is_neg() and dst.is_set_to(src):
                continue
            dst.copy_(src, non_blocking=True)
        # Keep valid query data but give dummy rows an empty prefix to skip recovery.
        for i, dst in self.row_tails:
            if i == 5:
                dst.zero_()
            else:
                dst.copy_(inputs[i][-1:], non_blocking=True)
        # Zero padded key slots so k_scale padding never raises max UE8M0 scale.
        for dst in self.key_tails:
            dst.zero_()


class _Pipeline:
    """Bind the five native GVR V2 CuTe DSL stages to one fixed geometry."""

    def __init__(
        self,
        pool: _Workspace,
        rows: int,
        keys: int,
        bound_inputs: tuple[torch.Tensor, ...] | None = None,
    ) -> None:
        self.pool = pool
        self.device = pool.device
        self.dev_idx = self.device.index
        self.rows = rows
        self.keys = keys
        self.route = "dual"
        self.staging: _Staging | None = None
        self.warm = False
        self.num_sms = torch.cuda.get_device_properties(self.dev_idx).multi_processor_count

        stage_copies: list[tuple[torch.Tensor, torch.Tensor]] = []
        if bound_inputs is None:
            self.inputs = tuple(
                buf[: keys if i in (3, 4) else rows] for i, buf in enumerate(pool.inputs)
            )
        else:
            bound: list[torch.Tensor] = []
            for i, tensor in enumerate(bound_inputs):
                if _is_aligned_contig(tensor):
                    bound.append(tensor)
                else:
                    dst = pool.inputs[i][: len(tensor)]
                    stage_copies.append((dst, tensor))
                    bound.append(dst)
            self.inputs = tuple(bound)
        self._stage_copies = tuple(stage_copies)
        q, q_scale, weights, k, k_scale, ends = self.inputs

        qb_alloc = max((rows + 6) // 7, 2)
        p_rows = qb_alloc * 7
        self.kv_splits = _choose_kv_splits(rows, self.num_sms)
        self.num_banks = 4 * self.kv_splits
        self.row_words = _ROW_WORDS
        self.span = (_ROW_WORDS - BANK_HEADER) // self.num_banks

        self.ks_utccp = pool.ks_utccp[: ((keys + 127) // 128) * 128]
        self.bad_key = pool.bad_key
        self.miss_q = pool.miss_q[: rows + 8]
        self.queue = self.miss_q
        self.w_meta = pool.w_meta[:qb_alloc]
        self.w_meta_f32_t = self.w_meta.view(torch.float32).permute(1, 0)
        self.ladder_meta = pool.ladder_meta[:p_rows]
        self.q_max_end = pool.q_max_end[:qb_alloc]
        self.row_bad = pool.row_bad[:p_rows]
        self.cand_banks = pool.cand_banks[:p_rows]
        self.ids = pool.output[:rows]

        # Pre-create CuTe descriptors bound to stable addresses.
        self._k_u8_2d = k.view(torch.uint8)
        self._k_u8_1d = self._k_u8_2d.reshape(-1)
        self._q_u8_2d = q.view(torch.uint8).reshape(rows * _HEADS, 64)
        self._q_u8_1d = self._q_u8_2d.reshape(-1)
        self._qs_1d = q_scale.reshape(-1)

        self._a_ks = _as_cute(k_scale)
        self._a_ks_ut = _as_cute(self.ks_utccp)
        self._a_bk = _as_cute(self.bad_key)
        self._a_mq = _as_cute(self.miss_q)
        self._a_ku1 = _as_cute(self._k_u8_1d)
        self._a_ku2 = _as_cute(self._k_u8_2d)
        self._a_qu1 = _as_cute(self._q_u8_1d)
        self._a_qu2 = _as_cute(self._q_u8_2d)
        self._a_qs = _as_cute(q_scale)
        self._a_qs1 = _as_cute(self._qs_1d)
        self._a_w = _as_cute(weights)
        self._a_en = _as_cute(ends)
        self._a_wm = _as_cute(self.w_meta)
        self._a_wmv = _as_cute(self.w_meta_f32_t)
        self._a_lm = _as_cute(self.ladder_meta)
        self._a_qme = _as_cute(self.q_max_end)
        self._a_rb = _as_cute(self.row_bad)
        self._a_cb = _as_cute(self.cand_banks)
        self._a_out = _as_cute(self.ids)

        self._m_i32 = cutlass.Int32(rows)
        self._n_i32 = cutlass.Int32(keys)
        self._rw_i32 = cutlass.Int32(self.row_words)
        self._span_i32 = cutlass.Int32(self.span)

        self._compile()

    def _compile(self) -> None:
        stream = torch.cuda.current_stream(self.device)
        cs = cuda.CUstream(stream.cuda_stream)
        d = self.dev_idx
        m1 = self.rows == 1
        packed = self.pool.packed

        self._c_check = _get_compiled(
            (d, "check_utccp"),
            lambda: cute.compile(
                GvrV2ZeroCopyCheck(),
                self._a_ks,
                self._a_ks_ut,
                self._a_bk,
                self._a_mq,
                self._n_i32,
                cs,
            ),
        )
        self._c_samp = _get_compiled(
            (d, "samp", _NUM_SAMPLE_TILES, _LADDER_AIM, m1, packed),
            lambda: cute.compile(
                GvrV2SelfSampleAndLadder(
                    num_sample_tiles=_NUM_SAMPLE_TILES, aim=_LADDER_AIM, packed=packed
                ),
                self._a_ku1,
                self._a_ks,
                self._a_qu1,
                self._a_qs,
                self._a_w,
                self._a_en,
                self._a_bk,
                self._a_wm,
                self._a_lm,
                self._a_qme,
                self._a_rb,
                self._m_i32,
                self._n_i32,
                cs,
            ),
        )
        self._c_stream = _get_compiled(
            (d, "stream7q_nout", self.num_sms, self.row_words, self.kv_splits),
            lambda: cute.compile(
                GvrV2FusedStream7Q(
                    num_sms=self.num_sms,
                    row_words=self.row_words,
                    kv_splits=self.kv_splits,
                ),
                self._a_ku2,
                self._a_ks_ut,
                self._a_qu2,
                self._a_qs1,
                self._a_wmv,
                self._a_cb,
                self._a_qme,
                self._m_i32,
                self._n_i32,
                cs,
            ),
        )
        self._c_verify = _get_compiled(
            (d, "verify", self.num_banks, _KIDS_CAP, m1),
            lambda: cute.compile(
                GvrV2VerifyAndRefine(num_banks=self.num_banks, kids_cap=_KIDS_CAP),
                self._a_ku1,
                self._a_ks,
                self._a_qu1,
                self._a_qs,
                self._a_w,
                self._a_en,
                self._a_lm,
                self._a_cb,
                self._a_bk,
                self._a_rb,
                self._a_mq,
                self._a_out,
                self._m_i32,
                self._rw_i32,
                self._span_i32,
                cs,
            ),
        )
        self._c_fallback = _get_compiled(
            (d, "fallback_q", self.num_sms, m1, packed),
            lambda: cute.compile(
                GvrV2ExactStreamFallback(use_queue=True, num_sms=self.num_sms, packed=packed),
                self._a_ku1,
                self._a_ks,
                self._a_qu1,
                self._a_qs,
                self._a_w,
                self._a_en,
                self._a_mq,
                self._a_out,
                self._m_i32,
                self._n_i32,
                cs,
            ),
        )

    def check(self, cs: cuda.CUstream) -> None:
        self._c_check(self._a_ks, self._a_ks_ut, self._a_bk, self._a_mq, self._n_i32, cs)

    def sample(self, cs: cuda.CUstream) -> None:
        self._c_samp(
            self._a_ku1,
            self._a_ks,
            self._a_qu1,
            self._a_qs,
            self._a_w,
            self._a_en,
            self._a_bk,
            self._a_wm,
            self._a_lm,
            self._a_qme,
            self._a_rb,
            self._m_i32,
            self._n_i32,
            cs,
        )

    def stream_filter(self, cs: cuda.CUstream) -> None:
        self._c_stream(
            self._a_ku2,
            self._a_ks_ut,
            self._a_qu2,
            self._a_qs1,
            self._a_wmv,
            self._a_cb,
            self._a_qme,
            self._m_i32,
            self._n_i32,
            cs,
        )

    def verify(self, cs: cuda.CUstream) -> None:
        self._c_verify(
            self._a_ku1,
            self._a_ks,
            self._a_qu1,
            self._a_qs,
            self._a_w,
            self._a_en,
            self._a_lm,
            self._a_cb,
            self._a_bk,
            self._a_rb,
            self._a_mq,
            self._a_out,
            self._m_i32,
            self._rw_i32,
            self._span_i32,
            cs,
        )

    def fallback(self, cs: cuda.CUstream) -> None:
        self._c_fallback(
            self._a_ku1,
            self._a_ks,
            self._a_qu1,
            self._a_qs,
            self._a_w,
            self._a_en,
            self._a_mq,
            self._a_out,
            self._m_i32,
            self._n_i32,
            cs,
        )

    def run(self) -> None:
        for dst, src in self._stage_copies:
            dst.copy_(src, non_blocking=True)
        cs = cuda.CUstream(torch.cuda.current_stream(self.device).cuda_stream)
        self.check(cs)
        self.sample(cs)
        self.stream_filter(cs)
        self.verify(cs)
        self.fallback(cs)


class _Execution:
    """Shared launch state. No references to the request, plan cache or workspaces."""

    def __init__(self, stream: torch.cuda.Stream) -> None:
        self.stream = stream
        self.calls = dict.fromkeys(_MODES, 0)
        self.last_mode = "none"

    def launch(self, plan: _Pipeline, capturing: bool) -> str:
        graphs = plan.pool.graphs
        key = (plan.rows, plan.keys)
        if capturing:
            # A caller-owned graph records the five launches from a warmed make() handle.
            plan.run()
            mode = "external"
        elif graphs is not None and key in graphs:
            graphs[key].replay()
            mode = "replay"
        elif not plan.warm:
            # Serialize first calls into the JIT launcher cache.
            with _CAPTURE_LOCK:
                plan.run()
            plan.warm = True
            mode = "warm" if graphs is not None and len(graphs) < _MAX_PLANS else "eager"
        elif graphs is None or len(graphs) >= _MAX_PLANS:
            # Never destroy a graph on the forward path. Another thread may be capturing.
            plan.run()
            mode = "eager"
        else:
            with _CAPTURE_LOCK:
                graphs[key] = self._record(plan)
            graphs[key].replay()
            mode = "capture"
        self.calls[mode] += 1
        self.last_mode = mode
        return mode

    def _record(self, plan: _Pipeline) -> torch.cuda.CUDAGraph:
        # Recording directly on the caller's stream could capture another host
        # thread's work. Use a private capture stream per device.
        # _CAPTURE_LOCK serializes recording. Only replay enqueues GPU execution.
        # Pause cyclic GC while capturing so unrelated CUDAGraph finalizers
        # cannot invoke cudaGraphExecDestroy during stream capture.
        stream = private_stream(self.stream.device.index, "gvr_v2_fused_capture")
        with defer_capture_gc(), torch.cuda.stream(stream):
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                plan.run()
            finally:
                graph.capture_end()
        return graph


class _Cache:
    """One growable arena and a bounded LRU of compiled plans per stream."""

    def __init__(self, stream: torch.cuda.Stream) -> None:
        self.device = stream.device
        self.execution = _Execution(stream)
        self.plans: OrderedDict[tuple, _Pipeline] = OrderedDict()
        self.pool: _Workspace | None = None
        self.evictions = 0
        self.hits = 0

    def _ensure_pool(self, rows: int) -> _Workspace:
        pool = self.pool
        if pool is None or rows > pool.capacity:
            if pool is not None:
                # Outstanding make() handles retain their own workspace views.
                self.evictions += len(self.plans)
                self.plans.clear()
                self.pool = None
                del pool
            capacity = max(512, 1 << (rows - 1).bit_length())
            # A later eager call may run outside the warm-up inference context.
            with torch.inference_mode(False):
                self.pool = pool = _Workspace(self.device, capacity)
        return pool

    def _insert_plan(self, key: tuple, plan: _Pipeline) -> None:
        if len(self.plans) >= _MAX_PLANS:
            self.plans.popitem(last=False)
            self.evictions += 1
        self.plans[key] = plan

    def plan_staged(self, rows: int, keys: int) -> _Pipeline:
        key = ("staged", rows, keys)
        plan = self.plans.get(key)
        if plan is not None:
            self.hits += 1
            self.plans.move_to_end(key)
            return plan
        pool = self._ensure_pool(rows)
        with torch.inference_mode(False), _CAPTURE_LOCK:
            plan = _Pipeline(pool, rows, keys)
        self._insert_plan(key, plan)
        return plan

    def plan_bound(
        self,
        rows: int,
        keys: int,
        tensors: tuple[torch.Tensor, ...],
    ) -> _Pipeline:
        padded_rows = (rows + 7) // 8 * 8
        pool = self._ensure_pool(padded_rows)
        # A bound plan references user storage. Only the handle may retain it.
        with torch.inference_mode(False), _CAPTURE_LOCK:
            return _Pipeline(pool, rows, keys, bound_inputs=tensors)


_CACHES: OrderedDict[tuple[object, torch.device, int], _Cache] = OrderedDict()


class _WorkerLifetime:
    """Thread-local sentinel independent of ownership tokens retained by live handles."""


def _release_worker_caches(token: object) -> None:
    with _CACHE_LOCK:
        retired = [_CACHES.pop(k) for k in tuple(_CACHES) if k[0] is token]
    # Release CUDA storage outside the registry lock.
    retired.clear()


def _cache(stream: torch.cuda.Stream) -> _Cache:
    token = _token()
    if not hasattr(_LOCAL, "lifetime"):
        _LOCAL.lifetime = _WorkerLifetime()
        weakref.finalize(_LOCAL.lifetime, _release_worker_caches, token).atexit = False
    key = (token, stream.device, stream.cuda_stream)
    with _CACHE_LOCK:
        cache = _CACHES.get(key)
        if cache is not None:
            _CACHES.move_to_end(key)
            return cache
        # The cache allocates CUDA storage lazily outside the registry lock.
        cache = _Cache(stream)
        old = _CACHES.popitem(last=False) if len(_CACHES) >= _MAX_STREAMS else None
        _CACHES[key] = cache
    del old
    return cache


def clear_cache() -> None:
    """Drop this worker's current stream cache. Live make() handles retain their storage.

    Leave capture before clearing each device and stream, including after failed launches.
    Worker exit releases any remaining standalone cache entries.
    """
    stream = torch.cuda.current_stream()
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Release plans outside graph capture")
    with _CACHE_LOCK:
        old = _CACHES.pop((_token(), stream.device, stream.cuda_stream), None)
    del old


def graph_stats() -> dict[str, int | str]:
    """Report the current worker and stream's resident standalone cache entry.

    Launch counts include prefill_topk() and make() handles from this entry. Handles
    from an evicted or cleared entry keep their old counters. Residency, hits and
    evictions cover staged plans only.
    """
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
        graphs=0,  # Standalone calls never own private graphs.
    )


@functools.cache
def _device_capability(device: torch.device) -> tuple[int, int]:
    return torch.cuda.get_device_capability(device)


def supports_device(device: torch.device) -> bool:
    """Return whether the SM103 CEP2 model can select this kernel on the device."""
    if device.type != "cuda":
        return False
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return _device_capability(device) == (10, 3)


def _validate(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    ends: torch.Tensor,
    width: int | None,
) -> tuple[tuple[torch.Tensor, ...], int, int]:
    if q.ndim != 3 or k.ndim != 2:
        raise ValueError("Expected q [M, 32, 64] and k [N, 64]")
    rows, keys = len(q), len(k)
    if not (1 <= rows <= _MAX_ROWS and _MIN_KEYS <= keys <= _MAX_KEYS) or (
        width is not None and width < keys
    ):
        raise ValueError(f"Unsupported prefill shape ({rows}, {keys})")
    if (
        not q.is_cuda
        or torch.cuda.current_device() != q.device.index
        or _device_capability(q.device) not in ((10, 0), (10, 3))
    ):
        raise ValueError("GVR_V2_Fused requires inputs on the current SM100 or SM103 GPU")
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
    return (q, q_scale, weights, k, k_scale, ends), rows, keys


class _Invocation:
    """Bind the original tensors zero-copy to a reusable stream-local plan before capture."""

    def __init__(self, tensors: tuple[torch.Tensor, ...], rows: int, keys: int) -> None:
        # Snapshot sizes, strides and lazy negation while sharing live storage.
        self.inputs = tuple(t.detach() for t in tensors)
        self.device = tensors[0].device
        stream = torch.cuda.current_stream()
        self.stream = stream.cuda_stream
        self.owner = _token()
        self.last_mode = "none"
        cache = _cache(stream)
        self.execution = cache.execution
        self.pipeline = plan = cache.plan_bound(rows, keys, self.inputs)
        self.ids = plan.ids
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
    """Bind prefill_topk inputs on the current stream and warm the handle before capture.

    Ordinary 16-byte-aligned contiguous inputs bind directly. Other views copy on each launch.
    Keep the handle alive and input storage stable through completion of the last ordered replay.
    Serialize calls and replays on the originating thread, device and stream. Results borrow
    workspace storage. Copy them before the next call or replay, even across handles.
    Use width to check that the caller's logical score width covers all keys.
    """
    tensors, rows, keys = _validate(q, q_scale, weights, k, k_scale, ends, width)
    return _Invocation(tensors, rows, keys)


def prefill_topk(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    ends: torch.Tensor,
) -> torch.Tensor:
    """Return a borrowed int32 view [M, 512] of logical key indices. Missing keys use -1.

    Supply dense shared keys and zero-based causal prefixes on the current SM100 or SM103 GPU.
    Consume the result before the next call on this stream. Use serial calls on each stream.

    Args:
        q: Packed MXFP4 query bytes, int8 [M, 32, 64].
        q_scale: Four query scale exponents per int32, [M, 32].
        weights: Float32 head weights [M, 32].
        k: Packed MXFP4 key bytes, int8 [N, 64].
        k_scale: Four key scale exponents per int32, [N].
        ends: Nondecreasing int32 exclusive bounds [M]. The caller guarantees values in [0, N].
    """
    tensors, rows, keys = _validate(q, q_scale, weights, k, k_scale, ends, None)
    return _run_staged(_cache(torch.cuda.current_stream()), tensors, rows, keys)


class PrefillWorkspace:
    """Reserve one fixed arena per model before the engine sizes the KV cache.

    Release the arena at model teardown, after replay finishes and outside CUDA capture.
    """

    def __init__(self, device: torch.device, max_rows: int, max_keys: int = _MAX_KEYS) -> None:
        if not 1 <= max_rows <= _MAX_ROWS:
            raise ValueError(f"Unsupported prefill capacity {max_rows}")
        if not 1 <= max_keys <= _MAX_KEYS:
            raise ValueError(f"Unsupported prefill key capacity {max_keys}")
        self.max_keys: int = max_keys
        self._init_stream = torch.cuda.current_stream(device)
        with torch.inference_mode(False):
            self.pool = _Workspace(
                self._init_stream.device,
                (max_rows + 7) // 8 * 8,
                max_keys=max_keys,
                packed=True,
            )
        self._lock = threading.Lock()
        self._owner: object | None = None
        self._cache: _Cache | None = None

    def _can_stage(self, rows: int, keys: int) -> bool:
        return (
            1 <= rows <= self.pool.capacity
            and _MIN_KEYS <= keys <= self.max_keys
            and not torch.compiler.is_compiling()
            and not torch.cuda.is_current_stream_capturing()
        )

    def _claim(self) -> _Cache | None:
        stream = torch.cuda.current_stream()
        if stream.device != self.pool.device:
            return None
        with self._lock:
            cache = self._cache
            if cache is None:
                if stream != self._init_stream:
                    stream.wait_stream(self._init_stream)
                    self.pool.record_stream(stream)
                self._owner = _token()
                self._cache = cache = _Cache(stream)
                cache.pool = self.pool
            elif self._owner is not _token() or cache.execution.stream != stream:
                return None
        return cache

    def try_key_buffers(self, rows: int, keys: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Borrow logical-width key views on the forward stream for an admitted gather.

        Consume shared prefixes in decreasing width order. Staging clears each padded tail.
        """
        if not self._can_stage(rows, keys) or self._claim() is None:
            return None
        return self.pool.inputs[3][:keys], self.pool.inputs[4][:keys]

    def try_topk(
        self,
        q: torch.Tensor,
        q_scale: torch.Tensor,
        weights: torch.Tensor,
        k: torch.Tensor,
        k_scale: torch.Tensor,
        ends: torch.Tensor,
    ) -> torch.Tensor | None:
        """Use the first forward worker and stream. Other callers keep the dense selector."""
        if not self._can_stage(len(q), len(k)):
            return None
        tensors, rows, keys = _validate(q, q_scale, weights, k, k_scale, ends, None)
        cache = self._claim()
        if cache is None:
            return None
        return _run_staged(cache, tensors, rows, keys)


def _run_staged(
    cache: _Cache, tensors: tuple[torch.Tensor, ...], rows: int, keys: int
) -> torch.Tensor:
    padded_rows = (rows + 7) // 8 * 8
    padded_keys = (keys + 255) // 256 * 256
    plan = cache.plan_staged(padded_rows, padded_keys)
    staging = plan.staging
    if staging is None or staging.shape != (rows, keys):
        with torch.inference_mode(False):
            plan.staging = staging = _Staging(plan.inputs, plan.ids, rows, keys)
    staging.copy(tensors)
    cache.execution.launch(plan, False)
    return staging.ids
