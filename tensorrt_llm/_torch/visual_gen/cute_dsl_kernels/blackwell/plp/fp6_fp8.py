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
"""FP6 and FP8 PLP attention on raw BF16 Q, K and V: launchers of two CuTe DSL kernels.

fp6  E2M3 queries and keys with a 128-channel rotation, FP16 scores, 160-key tiles, K/V tiles
     shared by clusters of four CTAs that work on one K/V head. The dearer preparation and
     less work per score.
fp8  E4M3 queries and keys with a 16-channel rotation, 96-key tiles. The cheaper preparation.

Both quantize the operands inside the call: statistics of K and V, packing of Q on the caller's
stream and of K and V on a second stream, then the attention kernel and, when the last wave of
work tiles is split among the CTAs, the merge of its partial rows.
"""

from dataclasses import dataclass
from functools import cache
from types import ModuleType

import torch

from tensorrt_llm._torch.visual_gen.attention.backends.cute_dsl.fmha import (
    _check_cute_runtime_available,
    _cute_dsl_import_error,
)
from tensorrt_llm.logger import logger

from . import HEAD_DIM, plp_gpu_arch

if _cute_dsl_import_error is None:
    import cutlass
    from cuda.bindings.driver import CUstream
    from cutlass import cute
    from cutlass.cute.runtime import from_dlpack

    from .kernels import fp6_prepare, fp8_prepare
    from .kernels.common import PARTIAL_ROW_PITCH
    from .kernels.kernel_plp_fp6_fp8 import (
        BlackwellRotatedFp6Attention,
        BlackwellRotatedFp8Attention,
    )
    from .kernels.tail_merge import launch_merge_tail
    from .kernels.tail_plan import tail_config


@dataclass(frozen=True)
class _Kernel:
    """One of the two kernels: its class, the module of the kernels that prepare its operands,
    and how its launches differ from the other's."""

    qk_dtype: str
    prepare: ModuleType
    # The CuTe DSL class of the attention kernel.
    forward: type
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


@cache
def _kernel(qk_dtype: str) -> "_Kernel":
    """The kernel that stores Q and K as `qk_dtype`."""
    match qk_dtype:
        case "fp6":
            return _Kernel(
                qk_dtype,
                fp6_prepare,
                BlackwellRotatedFp6Attention,
                key_center=True,
                value_center=True,
                statistics_on_side_stream=True,
                shares_kv_tiles=True,
                kv_stages=4,
            )
        case "fp8":
            return _Kernel(
                qk_dtype,
                fp8_prepare,
                BlackwellRotatedFp8Attention,
                key_center=True,
                value_center=False,
                statistics_on_side_stream=False,
                shares_kv_tiles=False,
                kv_stages=6,
            )
    raise ValueError(f"No PLP kernel stores Q and K as {qk_dtype!r} here.")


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
    attention, prepare = kernel.forward, kernel.prepare
    queries, heads = q.shape[:2]
    keys, kv_heads = k.shape[:2]
    tile = prepare.TILE
    k_tiles = (keys + attention.key_tile - 1) // attention.key_tile
    q_tiles = (queries + 2 * tile - 1) // (2 * tile)
    device = q.device
    main = torch.cuda.current_stream(device)
    side = _SIDE_STREAMS.get(device)
    if side is None:
        # The first launch on this device: raises for a GPU the kernels do not run on.
        plp_gpu_arch(device)
        side = torch.cuda.Stream(device)
        _SIDE_STREAMS[device] = side
    main_stream = CUstream(main.cuda_stream)
    side_stream = CUstream(side.cuda_stream)
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    tail = tail_config(attention.tail_limits, sms, 1, q_tiles, heads, kv_heads, k_tiles, False)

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
        (kv_heads * k_tiles * attention.packed_kv_slot,), dtype=torch.int8, device=device
    )
    # Without a split last wave the kernel gets a view it never reads or writes.
    partials = (
        q
        if tail is None
        else torch.empty(
            (tail.partial_tiles * 2 * tile * PARTIAL_ROW_PITCH,),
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
        value_center[0] if value_center else None,
        _view(packed_kv),
        _view(partials),
        ov,
        main_stream,
    )
    merge = None
    if tail is not None:
        merge = (
            _view(partials),
            v_extent_v,
            value_center[0] if value_center else None,
            ov,
            queries,
            main_stream,
        )

    key = (kernel, device, queries, keys, heads, kv_heads)
    compiled = _COMPILED.get(key)
    if compiled is None:
        logger.info(f"Compiling the CuTe DSL {kernel.qk_dtype} PLP kernels for {key[2:]} ...")
        shares = (
            kernel.shares_kv_tiles and (q_tiles * (heads // kv_heads)) % attention.cluster_ctas == 0
        )
        launcher = kernel.forward(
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
                launch_merge_tail,
                *merge,
                q_tiles,
                heads,
                kv_heads,
                tail.full_ctas,
                tail.tail_ctas,
                tail.splits,
                False,
                False,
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


def _attend(
    kernel: "_Kernel", q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor
) -> None:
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
    for b in range(q.shape[0]):
        _run(kernel, q[b], k[b], v[b], out[b])


@torch.compiler.disable
def cute_dsl_fmha_plp_fp6_fwd(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor
) -> None:
    """Full attention of q [B, S_q, H, 128] over k, v [B, S_k, H_kv, 128] into out (the shape of
    q), all contiguous BF16 on one CUDA device, with Q and K stored as E2M3 and V as E4M3; query
    head h reads K/V head h // (H / H_kv)."""
    _attend(_kernel("fp6"), q, k, v, out)


@torch.compiler.disable
def cute_dsl_fmha_plp_fp8_fwd(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor
) -> None:
    """Full attention of q [B, S_q, H, 128] over k, v [B, S_k, H_kv, 128] into out (the shape of
    q), all contiguous BF16 on one CUDA device, with Q, K and V stored as E4M3; query head h
    reads K/V head h // (H / H_kv)."""
    _attend(_kernel("fp8"), q, k, v, out)
