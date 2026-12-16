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
"""FP8 PLPA attention on raw BF16 Q, K and V: launcher of two CuTe DSL kernels.

short  E4M3 queries and keys with a 16-channel rotation, 96-key tiles. The cheaper preparation.
long   E2M3 (6-bit) queries and keys with a 128-channel rotation, FP16 scores, 160-key tiles,
       K/V tiles shared by clusters of four CTAs that work on one K/V head. A dearer
       preparation and less work per score.

Both quantize the operands inside the call: statistics of K and V, packing of Q on the caller's
stream and of K and V on a second stream, then the attention kernel and, when the last wave of
work tiles is split among the CTAs, the merge of its partial rows.

A call that names no kernel runs the short one below a work (query heads x queries x keys of a
batch entry) that depends on the GPU architecture, and the long one from there on.
"""

from dataclasses import dataclass
from types import ModuleType

import torch

from tensorrt_llm._torch.visual_gen.attention.backends.cute_dsl.fmha import (
    _check_cute_runtime_available,
    _cute_dsl_import_error,
    _get_gpu_arch,
)
from tensorrt_llm.logger import logger

if _cute_dsl_import_error is None:
    import cutlass
    from cuda.bindings.driver import CUstream
    from cutlass import cute
    from cutlass.cute.runtime import from_dlpack

    from .kernels import fp8_long, fp8_long_prepare, fp8_short, fp8_short_prepare

HEAD_DIM = 128
# Query heads x queries x keys of one batch entry from which the long kernel is the faster of
# the two: on SM103_ARCH, and on the other architectures.
SM103_ARCH = "sm_103a"
LONG_MIN_WORK_SM103 = 4.0e9
LONG_MIN_WORK = 1.65e10


@dataclass(frozen=True)
class _Kernel:
    """One of the two kernels: its modules and how its launches differ from the other's."""

    attention: ModuleType
    prepare: ModuleType
    # The kernels take a center per K/V head and channel: one for the keys, one for the values.
    key_center: bool
    value_center: bool
    # The K/V statistics run on the second stream, next to the query packing.
    statistics_on_side_stream: bool
    # Clusters of CTAs share K/V tiles when the work tiles of a K/V head fill whole clusters.
    shares_kv_tiles: bool
    kv_stages: int


_COMPILED: dict[tuple, tuple] = {}
_SIDE_STREAMS: dict[torch.device, torch.cuda.Stream] = {}
_LONG_MIN_WORK: dict[torch.device, float] = {}


def _kernel(long: bool) -> "_Kernel":
    if long:
        return _Kernel(fp8_long, fp8_long_prepare, True, True, True, True, 4)
    return _Kernel(fp8_short, fp8_short_prepare, True, False, False, False, 6)


def _long_min_work(device: torch.device) -> float:
    """Query heads x queries x keys of one batch entry from which the long kernel runs on
    `device`; its GPU architecture is read once."""
    work = _LONG_MIN_WORK.get(device)
    if work is None:
        work = LONG_MIN_WORK_SM103 if _get_gpu_arch(device) == SM103_ARCH else LONG_MIN_WORK
        _LONG_MIN_WORK[device] = work
    return work


def _view(tensor: torch.Tensor, dtype=None):
    """A flat CuTe view of `tensor`, of element type `dtype` when given (one byte each)."""
    flat = tensor.view(-1)
    if dtype is not None:
        flat = flat.view(torch.int8)
    # The kernels address these tensors from their base with 64-bit offsets and never read the
    # length, which the DSL keeps in 32 bits: describe at most 2**31 - 16 elements.
    flat = flat[: min(flat.numel(), 2**31 - 16)]
    result = from_dlpack(flat, assumed_align=16).mark_layout_dynamic(leading_dim=0)
    if dtype is not None:
        result.element_type = dtype
    return result


def _run(kernel: "_Kernel", q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor):
    """One batch entry: q, out [S_q, H, 128]; k, v [S_k, H_kv, 128]."""
    attention, prepare = kernel.attention, kernel.prepare
    queries, heads = q.shape[:2]
    keys, kv_heads = k.shape[:2]
    tile = prepare.TILE
    k_tiles = (keys + attention.KEY_TILE - 1) // attention.KEY_TILE
    q_tiles = (queries + 2 * tile - 1) // (2 * tile)
    device = q.device
    main = torch.cuda.current_stream(device)
    side = _SIDE_STREAMS.get(device)
    if side is None:
        side = torch.cuda.Stream(device)
        _SIDE_STREAMS[device] = side
    main_stream = CUstream(main.cuda_stream)
    side_stream = CUstream(side.cuda_stream)
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    tail = attention.tail_config(sms, 1, q_tiles, heads, kv_heads, k_tiles, False)

    k_center = v_center = None
    if kernel.key_center:
        k_center = torch.empty((kv_heads, HEAD_DIM), dtype=torch.float32, device=device)
    if kernel.value_center:
        v_center = torch.empty((kv_heads, HEAD_DIM), dtype=torch.float32, device=device)
    k_extent = torch.empty((max(kv_heads, 4),), dtype=torch.float32, device=device)
    v_extent = torch.empty((max(kv_heads, 4),), dtype=torch.float32, device=device)
    repair_heads = torch.empty((max(2 * kv_heads, 4),), dtype=torch.int32, device=device)
    rotated_query = torch.empty((queries * heads * HEAD_DIM,), dtype=torch.int8, device=device)
    q_scale = torch.empty((queries, heads), dtype=torch.float32, device=device)
    packed_kv = torch.empty(
        (kv_heads * k_tiles * attention.PACKED_KV_SLOT,), dtype=torch.int8, device=device
    )
    # Without a split last wave the kernel gets a view it never reads or writes.
    partials = (
        q
        if tail is None
        else torch.empty(
            (tail[7] * 2 * tile * attention.PARTIAL_ROW_PITCH,),
            dtype=torch.bfloat16,
            device=device,
        )
    )

    qv, kv, vv, ov = (_view(t) for t in (q, k, v, out))
    key_center = () if k_center is None else (_view(k_center),)
    value_center = () if v_center is None else (_view(v_center),)
    k_extent_v, v_extent_v = _view(k_extent), _view(v_extent)
    q_codes = _view(rotated_query.view(torch.int32))
    kv_codes = _view(packed_kv.view(torch.int32))
    q_scale_v = _view(q_scale)
    q_fp8 = _view(rotated_query, cutlass.Float8E4M3FN)
    repairs = _view(repair_heads)

    statistics = (kv, vv, *key_center, *value_center, k_extent_v, v_extent_v, repairs, keys)
    pack_q = (qv, q_codes, q_scale_v, queries, main_stream)
    pack_kv = (kv, vv, kv_codes, *key_center, *value_center, k_extent_v, v_extent_v, repairs, keys)
    forward = (
        q_fp8,
        q_scale_v,
        k_extent_v,
        v_extent_v,
        *value_center,
        _view(packed_kv),
        _view(partials),
        ov,
        main_stream,
    )
    merge = None
    if tail is not None:
        merge = (_view(partials), v_extent_v, *value_center, ov, queries, main_stream)

    key = (kernel, device, queries, keys, heads, kv_heads)
    compiled = _COMPILED.get(key)
    if compiled is None:
        logger.info(f"Compiling the CuTe DSL FP8 PLPA kernels for {key[2:]} ...")
        shares = (
            kernel.shares_kv_tiles and (q_tiles * (heads // kv_heads)) % attention.MC_CLUSTER == 0
        )
        launcher = attention.BlackwellRotatedFp8Attention(
            queries,
            keys,
            heads,
            kv_heads,
            tail=tail,
            multicast=shares,
            kv_stages=kernel.kv_stages,
        )
        launch_statistics = prepare.launch_centers if kernel.key_center else prepare.launch_extents
        compiled = (
            cute.compile(launch_statistics, *statistics, main_stream, kv_heads),
            cute.compile(prepare.launch_query, *pack_q, heads),
            cute.compile(prepare.launch_key_value, *pack_kv, side_stream, kv_heads),
            cute.compile(launcher, *forward),
            cute.compile(
                attention.launch_merge_tail,
                *merge,
                q_tiles,
                heads,
                kv_heads,
                *tail[1:7],
                False,
                # The long kernel's merge adds the value centers.
                *((True,) if kernel.value_center else ()),
            )
            if merge is not None
            else None,
        )
        _COMPILED[key] = compiled
    k_v_statistics, query, key_value, attend, merge_tail = compiled
    if kernel.statistics_on_side_stream:
        side.wait_stream(main)
        k_v_statistics(*statistics, side_stream)
    else:
        k_v_statistics(*statistics, main_stream)
        side.wait_stream(main)
    key_value(*pack_kv, side_stream)
    query(*pack_q)
    main.wait_stream(side)
    attend(*forward)
    if merge is not None:
        merge_tail(*merge)


@torch.compiler.disable
def cute_dsl_fmha_plpa_fp8_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    long: bool | None = None,
) -> None:
    """Full attention of q [B, S_q, H, 128] over k, v [B, S_k, H_kv, 128] into out (the shape of
    q), all contiguous BF16 on one CUDA device; query head h reads K/V head h // (H / H_kv).
    `long` names the kernel: True the long one, False the short one. None runs the long kernel
    when H x S_q x S_k reaches the work from which it is the faster one on the GPU of `q`, and
    the short kernel below that."""
    _check_cute_runtime_available()
    if q.dim() != 4 or k.dim() != 4 or v.shape != k.shape or out.shape != q.shape:
        raise ValueError(
            f"Expected q, out [B, S_q, H, D] and k, v [B, S_k, H_kv, D], got {tuple(q.shape)}, "
            f"{tuple(out.shape)}, {tuple(k.shape)}, {tuple(v.shape)}."
        )
    if q.shape[0] != k.shape[0] or q.shape[3] != HEAD_DIM or k.shape[3] != HEAD_DIM:
        raise ValueError(
            f"Expected one batch size and head dimension {HEAD_DIM}, got q {tuple(q.shape)} and "
            f"k {tuple(k.shape)}."
        )
    if q.shape[2] % k.shape[2]:
        raise ValueError(f"{q.shape[2]} query heads do not divide into {k.shape[2]} K/V heads.")
    for name, tensor in (("q", q), ("k", k), ("v", v), ("out", out)):
        if tensor.dtype != torch.bfloat16 or not tensor.is_contiguous():
            raise ValueError(f"{name} must be a contiguous BF16 tensor, got {tensor.dtype}.")
    if long is None:
        long = q.shape[2] * q.shape[1] * k.shape[1] >= _long_min_work(q.device)
    kernel = _kernel(long)
    for b in range(q.shape[0]):
        _run(kernel, q[b], k[b], v[b], out[b])
