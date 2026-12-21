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

"""Compile and bind the SM100 shared-key MXFP4 filter before graph capture."""

from collections.abc import Callable
from functools import lru_cache

import cutlass
import cutlass.cute as cute
import torch

from ._kernels.api import ThrowawayTopK
from .filter_kernel import GvrV2FusedFilter


@lru_cache(maxsize=48)
def _compile(device: int, sms: int, row_words: int) -> Callable:
    # Include the CUDA device in the cache key to isolate compiled modules.
    kernel = GvrV2FusedFilter(sms, row_words)
    sym = cute.sym_int

    def compact(dtype, dims, order):
        return cute.runtime.make_fake_compact_tensor(
            dtype, dims, stride_order=order, assumed_align=16
        )

    u8, i32, f32 = cutlass.Uint8, cutlass.Int32, cutlass.Float32
    return cute.compile(
        kernel,
        compact(u8, (sym(), 64), (1, 0)),
        compact(i32, (sym(),), (0,)),
        compact(u8, (128, 64, sym()), (1, 0, 2)),
        compact(i32, (128, sym()), (0, 1)),
        compact(f32, (128, sym()), (0, 1)),
        compact(f32, (sym(),), (0,)),
        compact(cutlass.Int64, (sym(), row_words), (1, 0)),
        compact(i32, (sym(),), (0,)),
        compact(i32, (sym(),), (0,)),
        i32(1),
        i32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


class Plan:
    """Hold the compiled filter and all views needed for repeated launches."""

    banks_per_row = 8

    def __init__(self, fn: Callable, args: tuple, banks: torch.Tensor) -> None:
        self.fn = fn
        self.args = args
        self.banks = banks

    def __call__(self) -> torch.Tensor:
        self.fn(*self.args)
        return self.banks


def make(
    q: torch.Tensor,
    qs: torch.Tensor,
    w: torch.Tensor,
    k: torch.Tensor,
    ks: torch.Tensor,
    ends: torch.Tensor,
    width: int,
    tau: torch.Tensor,
    banks: torch.Tensor,
    counts: torch.Tensor,
    *,
    engine: ThrowawayTopK,
) -> Plan:
    """Bind the filter to the sampler's thresholds, counters and transposed K scales.

    Run the sampler before every filter launch on the same stream. All rows
    must start at zero and end in the inclusive range [0, width].
    """
    m, n = q.shape[0], k.shape[0]
    if not (0 < m <= 65536 and m % 8 == 0 and 32768 <= n <= 524288 and n % 256 == 0 and width == n):
        raise ValueError("Expected 8-aligned queries, 256-aligned keys and width equal to N")
    if banks.ndim != 2 or banks.shape[1] not in (9224, 16392):
        raise ValueError("Expected eight candidate banks with 1152 or 2048 entries each")
    row_words = banks.shape[1]
    if engine.qkv_dtype != "mxfp4" or engine.top_k != 512:
        raise ValueError("Expected an MXFP4 Top-512 sampler")
    if (
        tau.data_ptr() != engine.thresholds.data_ptr()
        or counts.data_ptr() != engine.counts.data_ptr()
    ):
        raise ValueError("The sampler and filter must share thresholds and counters")

    # The sampler reserves aligned thresholds, padded weights, then K scales.
    offset = ((m + 31) // 32) * 32 + m * 32
    storage = engine._threshold_storage
    if (
        storage.dtype != torch.float32
        or not storage.is_contiguous()
        or storage.numel() != offset + n
    ):
        raise ValueError("Sampler workspace does not contain transposed K scales")
    scales = storage[offset:].view(torch.int32)
    for t, shape, dtype in (
        (q, (m, 32, 64), torch.int8),
        (qs, (m, 32), torch.int32),
        (w, (m, 32), torch.float32),
        (k, (n, 64), torch.int8),
        (scales, (n,), torch.int32),
        (ends, (m,), torch.int32),
        (tau, (m,), torch.float32),
        (banks, (m, row_words), torch.int64),
        (counts, (m,), torch.int32),
    ):
        if (
            t.shape != shape
            or t.dtype != dtype
            or not t.is_contiguous()
            or t.device != q.device
            or t.data_ptr() % 16
        ):
            raise ValueError((t.shape, t.dtype, t.device, t.stride(), shape, dtype))
    if not q.is_cuda or torch.cuda.get_device_capability(q.device) != (10, 0):
        raise ValueError("The MXFP4 filter requires SM100")
    with torch.cuda.device(q.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Call make() before capture")
        sms = torch.cuda.get_device_properties(q.device).multi_processor_count
        fn = _compile(q.device.index, sms, row_words)
    args = (
        k.view(torch.uint8),
        scales,
        q.view(torch.uint8).view(-1, 128, 64).permute(1, 2, 0),
        qs.view(-1, 128).t(),
        w.view(-1, 128).t(),
        tau,
        banks,
        counts,
        ends,
        m,
        n,
    )
    return Plan(fn, args, banks)
