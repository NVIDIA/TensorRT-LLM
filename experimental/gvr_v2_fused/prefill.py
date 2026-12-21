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

from collections import OrderedDict
from functools import lru_cache
from math import prod

import torch

from tensorrt_llm._torch.kernels.blackwell.top_k import selfsampling_topk_run_prefill

from ._kernels.api import ThrowawayTopK
from .compact import compile_compaction
from .filter import make as make_filter

_TOP_K = 512
_HEADS = 32
_MAX_ROWS = 65536
_MAX_KEYS = 524288
_HEADER = 8
_DEFAULT_CAPACITY = 9216
_WIDE_CAPACITY = 16384
_WIDE_THRESHOLD = 393216
_MAX_PLANS = 64


class _Workspace:
    """Share storage across layer calls and plans with the same row capacity."""

    def __init__(self, device: torch.device, capacity: int, wide: bool) -> None:
        self.device = device
        self.capacity = capacity
        self.plans: OrderedDict[tuple[int, int], _Pipeline] = OrderedDict()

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

    def plan(self, rows: int, keys: int) -> "_Pipeline":
        key = (rows, keys)
        if key in self.plans:
            self.plans.move_to_end(key)
            return self.plans[key]
        self.cursor = 0
        plan = _Pipeline(self, rows, keys)
        if self.cursor != len(self.buffers):
            raise RuntimeError("Missing prefill workspace request")
        if len(self.plans) >= _MAX_PLANS:
            self.plans.popitem(last=False)
        self.plans[key] = plan
        return plan


class _Pipeline:
    """Bind the sample, filter, select and recovery stages to one padded shape."""

    def __init__(self, pool: _Workspace, rows: int, keys: int) -> None:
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

        self.pack, self.remap = compile_compaction(bank_count, torch.cuda.current_device())
        width = self.banks.shape[1] - _HEADER
        self.scores = pool.scores[: rows * width].view(rows, width)
        self.positions = pool.positions[: rows * width].view(rows, width)
        self.lengths = pool.lengths[:rows]
        self.local_ids = pool.local_ids[:rows]

    def run(self) -> None:
        self.sample()
        self.filter()
        self.pack(
            self.banks,
            self.ends,
            self.counts,
            self.queue,
            self.scores,
            self.positions,
            self.lengths,
        )
        selfsampling_topk_run_prefill(self.scores, self.starts, self.lengths, self.local_ids)
        self.remap(self.local_ids, self.positions, self.lengths, self.ends, self.ids)
        self.repair()


@lru_cache(maxsize=8)
def _workspace(device: torch.device, stream: int, capacity: int, wide: bool) -> _Workspace:
    return _Workspace(device, capacity, wide)


class _Invocation:
    """Bind the original tensors to a reusable stream-local plan before capture."""

    def __init__(self, tensors: tuple[torch.Tensor, ...], rows: int, keys: int) -> None:
        self.inputs = tensors
        self.device = tensors[0].device
        self.stream = torch.cuda.current_stream().cuda_stream
        padded_rows = (rows + 7) // 8 * 8
        padded_keys = (keys + 255) // 256 * 256
        capacity = max(512, 1 << (rows - 1).bit_length())
        pool = _workspace(self.device, self.stream, capacity, padded_keys > _WIDE_THRESHOLD)
        self.pipeline = plan = pool.plan(padded_rows, padded_keys)
        self.copies: list[tuple[torch.Tensor, torch.Tensor]] = []
        for dst, src in zip(plan.inputs, tensors):
            self.copies.append((dst[: len(src)], src))
            if len(dst) > len(src):
                # Replicate the last valid row. The causal upper bound excludes padded keys.
                tail = dst[len(src) :]
                self.copies.append((tail, src[-1:].expand_as(tail)))
        self.ids = plan.ids[:rows]
        self.route = plan.route
        self.recovery_queue = plan.queue

    def __call__(self) -> torch.Tensor:
        if (
            torch.cuda.current_device() != self.device.index
            or torch.cuda.current_stream().cuda_stream != self.stream
        ):
            raise RuntimeError("Run the prefill plan on the CUDA stream that created it")
        for dst, src in self.copies:
            dst.copy_(src, non_blocking=True)
        self.pipeline.run()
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
    return make(q, q_scale, weights, k, k_scale, ends)()
