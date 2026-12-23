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
"""PLP attention on NVFP4 queries and keys: producer and launcher of the CuTe DSL kernels.

`plp_prepare` turns BF16 (B, S, H, D) queries, keys and values into the operands of the
attention kernel with GPU kernels, and `cute_dsl_fmha_plp_fwd` compiles the attention kernel
once per problem and launches it; `cute_dsl_fmha_plp_nvfp4_fwd` does both.

Every operand of the score product is two NVFP4 blocks side by side along the contracted
dimension, and one product of twice the width computes x0 * y0 + x1 * y1:

    queries:  x0 = NVFP4(3/4 x),  x1 = NVFP4(x - x0)
    keys:     y0 = NVFP4(y),      y1 = NVFP4(y + g (y - y0))    with g = 2.75

The probabilities and the values are E4M3, and the bias of the keys is folded into the values.
"""

import math
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

import torch

from tensorrt_llm._torch.visual_gen.attention.backends.cute_dsl.fmha import (
    _check_cute_runtime_available,
    _cute_dsl_import_error,
)
from tensorrt_llm.logger import logger

from . import plp_gpu_arch
from .constants import (
    HEAD_DIM,
    NVFP4_SF_VEC,
    PACKED_KV_SLOT,
    PACKED_QUERY_ROWS_PER_HEAD,
    PARTIAL_ROW_PITCH,
    SEED_WIDTH,
    SF_UNIT,
    TILE,
    V8_SCALE,
)

if _cute_dsl_import_error is None:
    import cutlass
    from cuda.bindings import driver as cuda_driver
    from cutlass import cute
    from cutlass.cute import typing as cute_typing
    from cutlass.cute.runtime import from_dlpack

    from .kernels import kernel_plp_nvfp4_prepare as nvfp4_prepare
    from .kernels.kernel_plp_nvfp4 import (
        TAIL_LIMITS,
        BlackwellPlpAttentionForward,
        launch_pack_query_tail,
    )
    from .kernels.tail_merge import launch_merge_tail
    from .kernels.tail_plan import tail_config

# Paired operands: the keys' second block is y + gain * (y - y0), with y0 the first block.
# With the gain PAIR_FIRST_SHARE / (1 - PAIR_FIRST_SHARE) the product x0 * y0 + x1 * y1 holds
# none of the first block's rounding error at first order. Below it a little of that error
# stays in the score, and the second block spans a smaller range, so its own rounding error is
# smaller; the error of the attention output is lowest near this value.
PAIR_KEY_GAIN = 2.75
# Key bias in the values: the queries are centered with this share of the mean query of their
# KV head's group of query heads.
GROUP_CENTER_SHARE = 0.75
# Key bias in the values: the share shrinks per KV head until the bias of its keys spans at most
# this much, so that the first E4M3 digit of V8_SCALE times every key's weight factor is a
# normal number.
KEY_BIAS_SPAN = math.log(V8_SCALE / 2.0**-6)
# Key bias in the values: every 16-element block of a key codeword takes the stored scale, out
# of its largest magnitude times these factors, that rounds the block with the least squared
# error.
KEY_SCALE_FITS = (1.0, 0.875, 0.9375, 1.0625, 1.125)
# Balanced operands: the query statistics (center and largest magnitude) come from every
# ceil(S_q / QUERY_SAMPLES)-th query.
QUERY_SAMPLES = 512
# Tiles of 128 query rows per CTA from which the queries are packed with the rotation on the
# tensor cores (PlpPrepareQueriesMMA).
QUERY_PACK_MIN_TILES = 16
# On sm_103: query heads x queries x keys (per batch element) from which the kernel with the
# 96-channel score product is the faster one (measured on B300).
WIDE_QK_ARCH = "sm_103a"
WIDE_QK_MIN_WORK = 1.5e9


@dataclass(frozen=True)
class PlpInputs:
    """Kernel operands in their physical layout (S_kp = S_k rounded up to 128).

    q4:  (B, S_q, H_q, D) bytes, element 2i of a row's 2 D codes in the low nibble of byte i
    q_sf: E4M3 bytes in the tcgen05 block layout
        (B, H_q, 128-row atoms, 64-element atoms, row % 32, row // 32, 4 scales),
        rows = queries, elements = the 2 D codes of a row
    q_mult: (B, S_q, H_q) FP32, the integer row multiplier: the tensor-core score times it is
        the score in steps of 1 / SCORE_STEPS of a factor of two of the probability
    q:   (B, S_q, H_q, D) BF16 originals; H_q = H_k * h_r, query head h reads KV head h // h_r
    v_scale: (B, H_k, D) FP32;  scale: softmax scale of the original scores

    The kernel takes the other fields as launch arguments and does not read them: v_sf (a
    one-byte placeholder), the original rows k and v_unit ((B, S_k, H_k, D) BF16), q_shift,
    k_bias ((B, H_q, S_kp) FP32) and the operands of a bias product, q_seed and k_bias16
    ((SEED_WIDTH) BF16). The launcher takes the numbers of keys and of KV heads from the shape
    of k.

    packed_kv and kv_bound (from `plp_prepare`): per (batch, KV head, 128-key tile) a slot of
    PACKED_KV_SLOT bytes with that tile's K codes, K scales and value rows, and the key bound
    word of the slot (int32). The slots of a KV head hold its keys in
    groups of decreasing weight factor (group edges KEY_GROUP_OCTAVES of the preparation
    kernels), each group in key order: the kernel takes the keys with the largest weight
    factors first. It reads K and V from the slots only: k4, k_sf and v4 are one-byte
    placeholders. `wide_qk` says the K codes of the slots are 128-byte swizzled rows, which the
    kernel built with wide_qk reads, instead of 32-byte swizzled panels. packed_q4 and
    packed_qsf hold the packed query tail (`_pack_query_tail`), or None.
    """

    q: torch.Tensor
    k: torch.Tensor
    v_unit: torch.Tensor
    q4: torch.Tensor
    q_sf: torch.Tensor
    k4: torch.Tensor
    k_sf: torch.Tensor
    v4: torch.Tensor
    v_sf: torch.Tensor
    q_mult: torch.Tensor
    q_shift: torch.Tensor
    k_bias: torch.Tensor
    q_seed: torch.Tensor
    k_bias16: torch.Tensor
    v_scale: torch.Tensor
    scale: float
    packed_kv: torch.Tensor | None = None
    kv_bound: torch.Tensor | None = None
    packed_q4: torch.Tensor | None = None
    packed_qsf: torch.Tensor | None = None
    wide_qk: bool = False


class _CacheKey(NamedTuple):
    kv_multicast: bool
    is_persistent: bool
    out_dtype: torch.dtype
    gpu_arch_str: str
    # The kernel is compiled for its problem: (batch, queries, keys, heads, KV heads, SMs), and
    # whether the query tail is packed.
    problem: tuple
    packed_tail: bool
    wide_qk: bool


_COMPILE_CACHE: dict = {}
_SF_TABLES: dict = {}
_PARTIAL_ROWS: dict = {}


def _partial_rows(device: torch.device, size: int) -> torch.Tensor:
    """Scratch rows of the last wave of work tiles (BF16, `size` elements), kept per device
    and size: they must outlive the launch, also when it is replayed from a CUDA graph.
    Launches on one device run one at a time."""
    rows = _PARTIAL_ROWS.get((device, size))
    if rows is None:
        rows = torch.empty(size, dtype=torch.bfloat16, device=device)
        _PARTIAL_ROWS[(device, size)] = rows
    return rows


def _sf_table(device: torch.device) -> torch.Tensor:
    """Per non-negative E4M3 byte with value s: log2(SF_UNIT / s), s / SF_UNIT, SF_UNIT / s
    and an unused column."""
    table = _SF_TABLES.get(device)
    if table is None:
        values = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).double()
        usable = torch.isfinite(values) & (values > 0)
        values = torch.where(usable, values, torch.ones_like(values))
        table = torch.stack(
            (
                (SF_UNIT / values).log2(),
                values / SF_UNIT,
                SF_UNIT / values,
                torch.zeros_like(values),
            ),
            dim=1,
        )
        table = (table * usable[:, None]).float().to(device).contiguous()
        _SF_TABLES[device] = table
    return table


_MAX_VIEW_ELEMENTS = 2**31 - 16


def _cute_view(tensor: torch.Tensor, element_type: Any = None):
    """Flat CuTe view of a contiguous, 16-byte aligned tensor; the kernel uses its base pointer."""
    if not tensor.is_contiguous():
        raise ValueError("Kernel operands must be contiguous.")
    if tensor.data_ptr() % 16 != 0:
        raise ValueError("Kernel operands must be 16-byte aligned.")
    flat = tensor.view(-1)
    if element_type is not None:
        flat = flat.view(torch.int8)
    # The kernels address the tensor from its base with 64-bit offsets and never read the length,
    # which the DSL keeps in 32 bits.
    flat = flat[: min(flat.numel(), _MAX_VIEW_ELEMENTS)]
    view = from_dlpack(flat, assumed_align=16).mark_layout_dynamic(leading_dim=0)
    if element_type is not None:
        view.element_type = element_type
    return view


class _Views:
    """CuTe views of the tensors of one call: a tensor handed to several launches is wrapped once."""

    def __init__(self) -> None:
        self._made: dict = {}

    def __call__(self, tensor: torch.Tensor, element_type: Any = None):
        key = (tensor.data_ptr(), tensor.dtype, element_type, tensor.numel())
        view = self._made.get(key)
        if view is None:
            view = self._made[key] = _cute_view(tensor, element_type)
        return view


@torch.compiler.disable
def cute_dsl_fmha_plp_fwd(
    inputs: PlpInputs,
    o: torch.Tensor,
    *,
    is_persistent: bool = True,
) -> None:
    """Full attention on `inputs`, written to `o` ((B, S_q, H_q, D), BF16 or FP32).

    `inputs` come from `plp_prepare`. With `is_persistent` one
    CTA per SM walks the work tiles, instead of one CTA per tile. `o` must not alias any input.
    """
    _check_cute_runtime_available()
    view = _Views()
    batch, num_queries, heads_q, head_dim = inputs.q.shape
    _, num_keys, heads_k, _ = inputs.k.shape
    queries_padded = num_queries + -num_queries % TILE
    if inputs.packed_kv is None:
        raise ValueError("The kernel takes inputs from `plp_prepare` only.")
    tiles = -(-num_keys // TILE)
    for name, tensor, dtype, size in (
        ("packed_kv", inputs.packed_kv, torch.uint8, batch * heads_k * tiles * PACKED_KV_SLOT),
        ("kv_bound", inputs.kv_bound, torch.int32, batch * heads_k * tiles),
    ):
        if tensor.dtype != dtype or tensor.numel() != size or tensor.device != o.device:
            raise ValueError(f"{name}: expected {dtype} of {size} elements on the output device.")
    # The operands the kernel reads besides the packed slots.
    expected = {
        "q": (inputs.q, torch.bfloat16, (batch, num_queries, heads_q, HEAD_DIM)),
        "q4": (inputs.q4, torch.uint8, (batch, num_queries, heads_q, HEAD_DIM)),
        "q_sf": (
            inputs.q_sf,
            torch.uint8,
            (batch, heads_q, queries_padded * 2 * HEAD_DIM // NVFP4_SF_VEC),
        ),
        "q_mult": (inputs.q_mult, torch.float32, (batch, num_queries, heads_q)),
        "v_scale": (inputs.v_scale, torch.float32, (batch, heads_k, HEAD_DIM)),
    }
    for name, (tensor, dtype, shape) in expected.items():
        if (
            tensor.dtype != dtype
            or tensor.dim() < len(shape)
            or tuple(tensor.flatten(len(shape) - 1).shape) != shape
        ):
            raise ValueError(
                f"{name}: expected {dtype} {shape}, got {tensor.dtype} {tuple(tensor.shape)}."
            )
        if tensor.device != o.device:
            raise ValueError(f"{name} must be on the output device.")
    if head_dim != HEAD_DIM or heads_q % heads_k != 0 or num_queries == 0 or num_keys == 0:
        raise ValueError(f"Unsupported problem: q {inputs.q.shape}, k {inputs.k.shape}.")
    if tuple(o.shape) != tuple(inputs.q.shape) or o.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"Output must be BF16 or FP32 {tuple(inputs.q.shape)}.")

    fp4 = cutlass.Float4E2M1FN
    e4m3 = cutlass.Float8E4M3FN
    operands = (
        view(inputs.q4, fp4),
        view(inputs.k4, fp4),
        view(inputs.q_sf, e4m3),
        view(inputs.k_sf, e4m3),
        view(inputs.v4, e4m3),
        view(inputs.v_sf, e4m3),
        view(inputs.q),
        view(inputs.k),
        view(inputs.v_unit),
        view(inputs.q_mult),
        view(inputs.q_shift),
        view(inputs.k_bias),
        view(inputs.q_seed),
        view(inputs.k_bias16),
        view(inputs.v_scale),
        view(_sf_table(o.device)),
        view(o),
    )
    scale = cute_typing.Float32(inputs.scale)
    stream = cuda_driver.CUstream(torch.cuda.current_stream(o.device).cuda_stream)
    tail = None
    merge_args = None
    packed_tail = inputs.packed_q4 is not None
    # The last wave of work tiles splits its keys among the CTAs (BF16 output only) and a
    # second kernel merges the partial rows.
    sms = torch.cuda.get_device_properties(o.device).multi_processor_count
    full_tiles, extra_rows = divmod(num_queries, 2 * TILE)
    query_tiles = full_tiles + int(extra_rows > 0 and not packed_tail)
    if o.dtype == torch.bfloat16 and is_persistent:
        tail = tail_config(
            TAIL_LIMITS,
            sms,
            batch,
            query_tiles,
            heads_q,
            heads_k,
            -(-num_keys // TILE),
            packed_tail,
        )
    partials = inputs.q_seed
    if tail is not None:
        partials = _partial_rows(o.device, tail.partial_tiles * 2 * TILE * PARTIAL_ROW_PITCH)
        merge_args = (
            view(partials),
            view(inputs.v_scale),
            None,
            view(o),
            cute_typing.Int32(num_queries),
            stream,
            query_tiles,
            heads_q,
            heads_k,
            tail.full_ctas,
            tail.tail_ctas,
            tail.splits,
            packed_tail,
            True,
        )
    packed_q4 = inputs.packed_q4 if packed_tail else inputs.v_sf
    packed_qsf = inputs.packed_qsf if packed_tail else inputs.v_sf
    launch_args = (
        *operands,
        view(inputs.packed_kv),
        view(inputs.kv_bound),
        view(partials),
        view(packed_q4, fp4),
        view(packed_qsf, e4m3),
        scale,
        stream,
    )
    # The two CTAs of a cluster share each K/V tile when every pair of consecutive work tiles
    # has the same KV head.
    kv_multicast = -(-num_queries // (2 * TILE)) * (heads_q // heads_k) % 2 == 0
    key = _CacheKey(
        kv_multicast,
        is_persistent,
        o.dtype,
        plp_gpu_arch(o.device),
        (batch, num_queries, num_keys, heads_q, heads_k, sms),
        packed_tail,
        inputs.wide_qk,
    )
    compiled = _COMPILE_CACHE.get(key)
    if compiled is None:
        logger.info(f"Compiling CuTe DSL PLP attention kernel for {key} ...")
        # Paired operands with FP8 P and V, no exact keys, the bias of the keys in the values.
        kernel = BlackwellPlpAttentionForward(
            exact_keys=0,
            is_persistent=is_persistent,
            pair=True,
            pv_fp8=True,
            tc_bias=True,
            exact_score_only=False,
            bias_in_values=True,
            kv_multicast=kv_multicast,
            tail_config=tail,
            pack_query_tail=packed_tail,
            wide_qk=inputs.wide_qk,
            problem_size=(batch, num_queries, num_keys, heads_q, heads_k),
        )
        compiled = (
            cute.compile(kernel, *launch_args),
            cute.compile(launch_merge_tail, *merge_args) if merge_args is not None else None,
        )
        _COMPILE_CACHE[key] = compiled
    compiled[0](*launch_args)
    if merge_args is not None:
        # The layout of the last wave is compiled in.
        compiled[1](*merge_args[:6])


_PREPARE_CACHE: dict = {}
_PACK_CACHE: dict = {}


def _wide_qk(device: torch.device, heads_q: int, num_queries: int, num_keys: int) -> bool:
    """Whether the kernel runs with the 96-channel score product for this problem."""
    return (
        plp_gpu_arch(device) == WIDE_QK_ARCH
        and heads_q * num_queries * num_keys >= WIDE_QK_MIN_WORK
    )


def _packed_kv_buffers(
    batch: int, num_keys: int, heads_k: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """The packed K and V slots and the key bound word of every (batch, KV head, tile)."""
    tiles = -(-num_keys // TILE)
    packed_kv = torch.empty(
        batch * heads_k * tiles * PACKED_KV_SLOT, dtype=torch.uint8, device=device
    )
    kv_bound = torch.empty(batch * heads_k * tiles, dtype=torch.int32, device=device)
    return packed_kv, kv_bound


def _pack_query_tail(
    q4: torch.Tensor, q_sf: torch.Tensor, heads_k: int, stream: torch.cuda.Stream
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """The query rows behind the last full 256-row tile, packed for the kernel (the rows of
    the 8 query heads of a KV head side by side in one tile), when there are at most
    PACKED_QUERY_ROWS_PER_HEAD of them: one batch, 8 KV heads of 8 query heads. Otherwise
    (None, None): those rows take a query tile per head."""
    batch, num_queries, heads_q, _ = q4.shape
    full_tiles, extra_rows = divmod(num_queries, 2 * TILE)
    if not (
        batch == 1
        and heads_k == 8
        and heads_q == 8 * heads_k
        and full_tiles > 0
        and 0 < extra_rows <= PACKED_QUERY_ROWS_PER_HEAD
    ):
        return None, None
    device = q4.device
    packed_q4 = torch.empty(2 * TILE * heads_k * TILE, dtype=torch.uint8, device=device)
    packed_qsf = torch.empty(2 * TILE * heads_k * 16, dtype=torch.uint8, device=device)
    args = (
        _cute_view(q4),
        _cute_view(q_sf),
        _cute_view(packed_q4),
        _cute_view(packed_qsf),
        cute_typing.Int32(num_queries),
        cute_typing.Int32(heads_q),
    )
    cu_stream = cuda_driver.CUstream(stream.cuda_stream)
    key = (plp_gpu_arch(device), "query_tail", heads_k)
    compiled = _PACK_CACHE.get(key)
    if compiled is None:
        compiled = cute.compile(launch_pack_query_tail, *args, heads_k, cu_stream)
        _PACK_CACHE[key] = compiled
    compiled(*args, cu_stream)
    return packed_q4, packed_qsf


_SIDE_STREAMS: dict[torch.device, torch.cuda.Stream] = {}
_ARRIVAL_COUNTERS: dict[tuple[torch.device, int], torch.Tensor] = {}


def _arrival_counters(device: torch.device, size: int) -> torch.Tensor:
    """Int32 counters of `device` that are zero between launches (the kernels that count on
    them return them to zero). Launches on one device share them, as they share the second
    stream: they run one at a time."""
    counters = _ARRIVAL_COUNTERS.get((device, size))
    if counters is None:
        counters = torch.zeros(size, dtype=torch.int32, device=device)
        _ARRIVAL_COUNTERS[(device, size)] = counters
    return counters


def _side_stream(device: torch.device) -> torch.cuda.Stream:
    """A second stream of `device` for preparation work that does not depend on the queries,
    at the highest priority: its kernels form the longer branch, and the queries' grid would
    otherwise hold every SM until it drains."""
    stream = _SIDE_STREAMS.get(device)
    if stream is None:
        stream = torch.cuda.Stream(device, priority=torch.cuda.Stream.priority_range()[1])
        _SIDE_STREAMS[device] = stream
    return stream


@torch.compiler.disable
def plp_prepare(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> PlpInputs:
    """Operands of the kernel from (B, S, H, D) BF16 queries, keys and values, produced by GPU
    kernels.

    `q`, `k` and `v` are kept by reference in the fields of the result for the original rows;
    the attention kernel does not read those of `k` and `v`. K and V are written straight into
    the slots the kernel reads (`packed_kv`, `kv_bound`), and `k4`, `k_sf` and `v4` are
    one-byte placeholders.

    A batch of more than one entry needs S_q x H_q to be a multiple of 4; another batch raises
    NotImplementedError.
    """
    _check_cute_runtime_available()
    view = _Views()
    if not (q.dim() == k.dim() == v.dim() == 4):
        raise ValueError("Expected (B, S, H, D) queries, keys and values.")
    batch, num_queries, heads_q, head_dim = q.shape
    _, num_keys, heads_k, _ = k.shape
    if head_dim != HEAD_DIM or k.shape[3] != HEAD_DIM or k.shape != v.shape:
        raise ValueError(f"Incompatible shapes: q {q.shape}, k {k.shape}, v {v.shape}.")
    if k.shape[0] != batch or heads_q % heads_k != 0 or num_queries == 0 or num_keys == 0:
        raise ValueError(f"Incompatible shapes: q {q.shape}, k {k.shape}, v {v.shape}.")
    for name, tensor in (("q", q), ("k", k), ("v", v)):
        if tensor.dtype != torch.bfloat16 or not tensor.is_contiguous():
            raise ValueError(f"{name} must be a contiguous BF16 tensor.")
    # The kernels take the multipliers of one batch entry, one FP32 per query and head, at a
    # 16-byte aligned address.
    if batch > 1 and num_queries * heads_q % 4 != 0:
        raise NotImplementedError(
            f"NVFP4 PLP attention with a batch of {batch} needs queries x query heads to be a "
            f"multiple of 4, got {num_queries} x {heads_q}."
        )
    group = heads_q // heads_k
    device = q.device
    keys_padded = num_keys + -num_keys % TILE
    queries_padded = num_queries + -num_queries % TILE

    def empty(shape, dtype):
        return torch.empty(shape, dtype=dtype, device=device)

    q4 = empty((batch, num_queries, heads_q, HEAD_DIM), torch.uint8)
    q_sf = empty((batch, heads_q, queries_padded * 2 * HEAD_DIM // NVFP4_SF_VEC), torch.uint8)
    q_mult = empty((batch, num_queries, heads_q), torch.float32)
    # The kernel reads K and V from the packed slots.
    k4 = k_sf = v4 = empty((1,), torch.uint8)
    v_scale = empty((batch, heads_k, HEAD_DIM), torch.float32)
    q_row_max = empty((heads_q,), torch.float32)
    k_row_max = empty((heads_k,), torch.float32)
    stream = cuda_driver.CUstream(torch.cuda.current_stream(device).cuda_stream)
    scale = cute_typing.Float32(HEAD_DIM**-0.5)

    def words(tensor):
        return view(tensor.view(torch.int32))

    q_mean = empty((heads_q, HEAD_DIM), torch.float32)
    k_mean = empty((heads_k, HEAD_DIM), torch.float32)
    # The key statistics reset it; no kernel reads it.
    bias_max = empty((heads_k,), torch.float32)
    unused_rows = empty((SEED_WIDTH,), torch.bfloat16)
    # The query statistics read every `step`-th query.
    step = -(-num_queries // QUERY_SAMPLES)
    sampled = -(-num_queries // step)
    q_head_stats = empty((heads_q, 3, HEAD_DIM), torch.float32)
    basis = empty((heads_k, 4, HEAD_DIM), torch.float32)
    pair_moments = empty((heads_k, group + 1, 3, HEAD_DIM // 2), torch.float32)
    # The queries are packed with the rotation on the tensor cores when every CTA of that
    # kernel (one per SM, shared by the KV heads) gets enough tiles: with fewer it only
    # keeps the SMs from the kernels of the second stream (measured break-even on GB200).
    query_pack_ctas = max(
        1, torch.cuda.get_device_properties(device).multi_processor_count // heads_k
    )
    query_tiles_per_cta = group * -(-num_queries // TILE) // query_pack_ctas
    queries_on_tensor_cores = query_tiles_per_cta >= QUERY_PACK_MIN_TILES
    wide_qk = _wide_qk(device, heads_q, num_queries, num_keys)
    key = (group, plp_gpu_arch(device), queries_on_tensor_cores, wide_qk)
    kernels = _PREPARE_CACHE.get(key)
    # Once the centers are known, the keys and the values depend on nothing the queries
    # produce: they run on a second stream, joined before returning.
    main_stream = torch.cuda.current_stream(device)
    side = _side_stream(device)
    side_stream = cuda_driver.CUstream(side.cuda_stream)
    # Arrivals of the CTAs of the pair moments (per KV head), of the query statistics (per
    # query head) and of the key statistics (per KV head): the last CTA of each takes the
    # next step. Each range of counters starts 16 bytes aligned.
    query_counters = heads_k + -heads_k % 4
    key_counters = query_counters + heads_q + -heads_q % 4
    counters = _arrival_counters(device, key_counters + heads_k)
    # The statistics kernels: CTAs per head, each with its own statistics to combine, at most
    # one per SM over all heads.
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    tile_rows = nvfp4_prepare.MMA_ROWS
    query_ctas = max(1, min(sms // heads_q, -(-sampled // tile_rows)))
    key_ctas = max(1, min(sms // heads_k, -(-num_keys // tile_rows)))
    q_stats = empty((heads_q, query_ctas, 3, HEAD_DIM), torch.float32)
    k_stats = empty((heads_k, key_ctas, 3, HEAD_DIM), torch.float32)
    bias_ends = empty(
        (((heads_k * (2 * key_ctas + num_keys) + 3) // 4) * 4 + heads_k * num_keys,),
        torch.float32,
    )
    order = empty((heads_k, num_keys), torch.int32)
    block_counts = empty((heads_k, -(-num_keys // nvfp4_prepare.PARTITION_ROWS)), torch.int32)
    local_ranks = empty((heads_k, num_keys), torch.int32)
    # The weight factor of every key, (keys, KV heads): the tail of `bias_ends`.
    key_bias = bias_ends[((heads_k * (2 * key_ctas + num_keys) + 3) // 4) * 4 :].view(
        num_keys, heads_k
    )
    packed_kv, kv_bound = _packed_kv_buffers(batch, num_keys, heads_k, device)
    # Per (KV head, tile), what the key packing knows of the tile's key bound.
    key_partials = empty((heads_k, keys_padded // TILE, nvfp4_prepare.KEY_PARTIALS), torch.int32)
    for b in range(batch):
        q_size, k_size = (num_queries, heads_q), (num_keys, heads_k)
        sampled_size = (sampled, heads_q)
        maxima = (view(q_row_max), view(k_row_max))
        bias = (view(key_bias), view(bias_max))
        launches = (
            (
                "pair_moments",
                lambda: nvfp4_prepare.PlpPreparePairMoments(group),
                (
                    view(q[b]),
                    view(k[b]),
                    view(pair_moments),
                    view(basis),
                    view(counters[:heads_k]),
                    (num_queries, heads_q, num_keys, heads_k),
                    stream,
                ),
            ),
            (
                "statistics",
                lambda: nvfp4_prepare.PlpPrepareQueryStatistics(group),
                (
                    view(q[b]),
                    view(q_stats),
                    view(basis),
                    view(q_head_stats),
                    view(counters[query_counters : query_counters + heads_q]),
                    sampled_size,
                    step,
                    query_ctas,
                    stream,
                ),
            ),
            (
                "key_statistics",
                lambda: nvfp4_prepare.PlpPrepareKeyCenters(
                    group, GROUP_CENTER_SHARE, KEY_BIAS_SPAN, zero_bound=True
                ),
                (
                    view(k[b]),
                    view(k_stats),
                    view(bias_ends),
                    view(q_head_stats),
                    view(basis),
                    view(counters[key_counters : key_counters + heads_k]),
                    view(q_mean),
                    view(k_mean),
                    *maxima,
                    view(bias_max),
                    view(v_scale[b]),
                    view(order),
                    (sampled, heads_q, num_keys, heads_k),
                    scale,
                    0,
                    key_ctas,
                    stream,
                ),
            ),
            (
                "partition_counts",
                lambda: nvfp4_prepare.PlpPartitionCounts(),
                (
                    view(bias_ends),
                    view(block_counts.view(-1)),
                    view(local_ranks.view(-1)),
                    view(key_bias.view(-1)),
                    num_keys,
                    heads_k,
                    key_ctas,
                    -(-num_keys // nvfp4_prepare.PARTITION_ROWS),
                    scale,
                    side_stream,
                ),
            ),
            (
                "partition_order",
                lambda: nvfp4_prepare.PlpPartitionOrder(),
                (
                    view(block_counts.view(-1)),
                    view(local_ranks.view(-1)),
                    view(order.view(-1)),
                    num_keys,
                    heads_k,
                    -(-num_keys // nvfp4_prepare.PARTITION_ROWS),
                    side_stream,
                ),
            ),
            (
                "keys",
                lambda: nvfp4_prepare.PlpPrepareBalancedKeys(
                    group, PAIR_KEY_GAIN, KEY_SCALE_FITS, wide_qk=wide_qk
                ),
                (
                    view(k[b]),
                    # The keys go straight to the slots of this batch element.
                    words(packed_kv.view(batch, -1)[b]),
                    view(key_partials),
                    view(order),
                    *bias,
                    view(k_mean),
                    view(q_mean),
                    *maxima,
                    view(basis),
                    k_size,
                    scale,
                    side_stream,
                ),
            ),
            (
                "largest",
                lambda: nvfp4_prepare.PlpPrepareWeightedLargest(True),
                (view(v[b]), *bias, view(v_scale[b]), k_size, side_stream),
            ),
            (
                "values",
                lambda: nvfp4_prepare.PlpPreparePackedValueTiles(),
                (
                    view(v[b]),
                    words(packed_kv.view(batch, -1)[b]),
                    view(key_partials),
                    view(order),
                    view(kv_bound),
                    *bias,
                    view(v_scale[b]),
                    k_size,
                    cute_typing.Int32(b * heads_k * (keys_padded // TILE)),
                    side_stream,
                ),
            ),
            (
                "queries",
                (lambda: nvfp4_prepare.PlpPrepareQueriesMMA(group))
                if queries_on_tensor_cores
                else (lambda: nvfp4_prepare.PlpPrepareBalancedQueries(group)),
                (
                    view(q[b]),
                    words(q4[b]),
                    words(q_sf[b]),
                    view(q_mult[b]),
                    view(q_mean),
                    *maxima,
                    view(basis),
                    q_size,
                    query_pack_ctas,
                    stream,
                )
                if queries_on_tensor_cores
                else (
                    view(q[b]),
                    words(q4[b]),
                    words(q_sf[b]),
                    view(q_mult[b]),
                    words(unused_rows),
                    view(q_mean),
                    *maxima,
                    view(basis),
                    q_size,
                    stream,
                ),
            ),
        )
        if kernels is None:
            logger.info(f"Compiling the CuTe DSL PLP prepare kernels for {key} ...")
            kernels = {name: cute.compile(make(), *args) for name, make, args in launches}
            _PREPARE_CACHE[key] = kernels
        if b > 0:
            # This batch's statistics overwrite buffers the previous batch's keys read.
            main_stream.wait_stream(side)
        for name, make, args in launches:
            if name == "partition_counts":
                # Fork after the centers, the last launch both branches depend on. The
                # second stream's kernels go first: the queries' grid would take every SM.
                side.wait_stream(main_stream)
            kernels[name](*args)
    unused_bias = empty((batch, heads_q, keys_padded), torch.float32)
    prepared = PlpInputs(
        q=q,
        k=k,
        v_unit=v,
        q4=q4,
        q_sf=q_sf,
        k4=k4,
        k_sf=k_sf,
        v4=v4,
        v_sf=empty((1,), torch.uint8),
        q_mult=q_mult,
        q_shift=q_mult,
        k_bias=unused_bias,
        q_seed=unused_rows,
        k_bias16=unused_rows,
        v_scale=v_scale,
        scale=HEAD_DIM**-0.5,
    )
    # The query tail is packed on the stream of the queries.
    packed_q4, packed_qsf = _pack_query_tail(q4, q_sf, heads_k, main_stream)
    prepared = replace(
        prepared,
        packed_kv=packed_kv,
        kv_bound=kv_bound,
        packed_q4=packed_q4,
        packed_qsf=packed_qsf,
        wide_qk=wide_qk,
    )
    main_stream.wait_stream(side)
    return prepared


@torch.compiler.disable
def cute_dsl_fmha_plp_nvfp4_fwd(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor
) -> None:
    """Full attention of q [B, S_q, H, 128] over k, v [B, S_k, H_kv, 128] into out (the shape of
    q), all contiguous BF16 on one CUDA device, with Q and K stored as pairs of NVFP4 blocks and
    V as E4M3; query head h reads K/V head h // (H / H_kv). With B > 1, S_q x H is a multiple
    of 4; another batch raises NotImplementedError."""
    cute_dsl_fmha_plp_fwd(plp_prepare(q, k, v), out)
