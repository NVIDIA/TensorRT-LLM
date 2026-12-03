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
"""Fused MQA indexer + exact Top-K ("throwaway Top-K") for DSA prefill chunks.

The kernels never materialize the [Q, K] logits matrix, so a prefill chunk is
handled by one wrapper call per query tile instead of ``fp8_mqa_logits`` followed by a
separate Top-K. The wrapper supports one request per call, so only chunks that
hold a single request (``IndexerPrefillChunkMetadata.kv_prefix_len`` is set)
are eligible; everything else keeps using the existing path.
"""

from __future__ import annotations

import array
import os
import weakref
from typing import Optional

import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.host_staging import copy_host_to_device
from tensorrt_llm._utils import maybe_pin_memory
from tensorrt_llm.logger import logger
from tensorrt_llm.math_utils import pad_up

THROWAWAY_TOPK_ENV = "TRTLLM_THROWAWAY_TOPK"
THROWAWAY_MAX_CHUNK_ENV = "TRTLLM_THROWAWAY_TOPK_MAX_CHUNK"
THROWAWAY_LOGITS_DTYPE_ENV = "TRTLLM_THROWAWAY_TOPK_LOGITS_DTYPE"
THROWAWAY_MIN_CONTEXT_ENV = "TRTLLM_THROWAWAY_TOPK_MIN_CONTEXT"

_HEAD_DIM = 128
# (heads, index_topk, compress_ratio) of the indexers the kernels are validated for: DS-V3.2,
# GLM-5.x, DSV4-Flash and DSV4-Pro. Other geometries select kernel variants that are not tested;
# the H4 kernels are validated only under Qwen3.8-Flash-Next's fixed-weight contract
# (``model_config``), which the DSA indexer does not use.
_VALIDATED_GEOMETRIES = frozenset({(64, 2048, 1), (32, 2048, 1), (64, 512, 4), (64, 1024, 4)})
VALIDATED_NUM_HEADS = tuple(sorted({heads for heads, _, _ in _VALIDATED_GEOMETRIES}))
_DEFAULT_MAX_CHUNK = 8192
# Below this many context tokens (history + chunk rows) the unfused DeepGEMM logits + GVR Top-K
# is as fast or faster; from 64K on the fused path wins for every supported indexer geometry
# (DS-V3.2, GLM-5.x, DSV4-Flash/Pro; FP32 and BF16 logits; 4K and 8K query rows).
_DEFAULT_MIN_CONTEXT = 65536
# Query rows of the synthetic chunk ``ThrowawayPrefillTopK.warmup`` runs.
_WARMUP_QUERY_ROWS = 128
_FP8_KEY_ALIGNMENT = 128
_MXFP4_KEY_ALIGNMENT = 256
_LOGITS_DTYPES = {
    "fp32": torch.float32,
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
}

# Plan tensors per (kv_prefix_len, tile_begin, tile_end); owned by the chunk metadata so
# they are built once per step and reused by every layer.
PlanCache = dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]]

_BatchSubplan = tuple[
    torch.Tensor,
    int,
    int,
    int,
    Optional[torch.Tensor],
    int,
    bool,
    Optional[tuple[int, int]],
    int,
]


def throwaway_topk_requested() -> bool:
    """Returns True when the user opted in through ``TRTLLM_THROWAWAY_TOPK=1``."""
    return os.environ.get(THROWAWAY_TOPK_ENV, "0") == "1"


def throwaway_topk_min_context() -> int:
    """Returns the smallest chunk context (in tokens) that takes the fused path.

    ``TRTLLM_THROWAWAY_TOPK_MIN_CONTEXT`` overrides the default; 0 sends every eligible chunk
    to the fused path.
    """
    value = os.environ.get(THROWAWAY_MIN_CONTEXT_ENV, str(_DEFAULT_MIN_CONTEXT))
    try:
        min_context = int(value)
    except ValueError:
        min_context = -1
    if min_context < 0:
        raise ValueError(
            f"{THROWAWAY_MIN_CONTEXT_ENV} must be a non-negative integer, got {value!r}"
        )
    return min_context


def throwaway_topk_max_chunk() -> int:
    """Returns the most query rows one kernel launch handles.

    ``TRTLLM_THROWAWAY_TOPK_MAX_CHUNK`` overrides the default; larger chunks run in tiles.
    """
    value = os.environ.get(THROWAWAY_MAX_CHUNK_ENV, str(_DEFAULT_MAX_CHUNK))
    try:
        max_chunk = int(value)
    except ValueError:
        max_chunk = 0
    if max_chunk <= 0:
        raise ValueError(f"{THROWAWAY_MAX_CHUNK_ENV} must be a positive integer, got {value!r}")
    return max_chunk


def throwaway_topk_logits_dtype() -> torch.dtype:
    """Returns the score dtype from ``TRTLLM_THROWAWAY_TOPK_LOGITS_DTYPE`` (default fp32)."""
    name = os.environ.get(THROWAWAY_LOGITS_DTYPE_ENV, "fp32")
    if name not in _LOGITS_DTYPES:
        raise ValueError(
            f"{THROWAWAY_LOGITS_DTYPE_ENV} must be one of {sorted(_LOGITS_DTYPES)}, got {name!r}"
        )
    return _LOGITS_DTYPES[name]


def validate_throwaway_topk_env() -> None:
    """Parses the tuning variables up front so an invalid value fails at model construction
    instead of falling back to the unfused path at the first long chunk.

    Raises:
        ValueError: If a tuning variable holds an invalid value.
    """
    throwaway_topk_min_context()
    throwaway_topk_max_chunk()
    throwaway_topk_logits_dtype()


def throwaway_topk_supported(n_heads: int, head_dim: int) -> bool:
    """Returns True when the DSA indexer may use the fused kernels for this head layout.

    The head counts come from ``_VALIDATED_GEOMETRIES`` so this gate agrees with the one
    ``get_throwaway_prefill_topk`` applies when it builds the runner.
    """
    return IS_CUTLASS_DSL_AVAILABLE and head_dim == _HEAD_DIM and n_heads in VALIDATED_NUM_HEADS


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return True if two contiguous tensors overlap in device memory."""
    if a.numel() == 0 or b.numel() == 0:
        return False
    a_lo = a.data_ptr()
    a_hi = a_lo + a.numel() * a.element_size()
    b_lo = b.data_ptr()
    b_hi = b_lo + b.numel() * b.element_size()
    return a_lo < b_hi and b_lo < a_hi


def _as_i32_flat(t: torch.Tensor) -> torch.Tensor:
    """Return a contiguous 1-D int32 view of packed scale bytes, cloning only if unaligned."""
    t = t if t.is_contiguous() else t.contiguous()
    if t.dtype == torch.int32:
        return t.reshape(-1)
    if t.data_ptr() & 3:
        t = t.clone()
    return t.reshape(-1).view(torch.int32)


class ThrowawayPrefillTopK:
    """Runs the fused indexer + Top-K for single-request prefill chunks.

    One instance is shared by all layers of a model. The kernel binds K by device
    pointer, so gathered keys are copied into one persistent staging buffer and a single
    binding serves every layer and chunk.
    """

    def __init__(
        self,
        *,
        n_heads: int,
        index_topk: int,
        compress_ratio: int,
        max_context_length: int,
        device: torch.device,
        logits_dtype: Optional[torch.dtype] = None,
        qkv_dtype: str = "fp8",
        model_config: Optional[str] = None,
        num_keys: Optional[int] = None,
    ):
        """Builds the wrapper and the K staging buffers.

        Args:
            n_heads: Number of indexer heads (4, 32 or 64).
            index_topk: Number of selected keys per query row.
            compress_ratio: KV compression ratio of the indexer K cache.
            max_context_length: Longest sequence in original (uncompressed) tokens,
                including the query rows.
            device: CUDA device that owns the buffers.
            logits_dtype: Storage dtype of the scores the kernels select over (float32,
                bfloat16 or float16). None reads ``TRTLLM_THROWAWAY_TOPK_LOGITS_DTYPE``
                (``fp32``, ``bf16`` or ``fp16``; default fp32).
            qkv_dtype: ``"fp8"`` for token-scaled FP8 E4M3 queries/keys, or ``"mxfp4"`` for
                packed E2M1 values with UE8M0 scales per 32 channels (the DSA FP4 indexer).
            model_config: Optional kernel model name. ``"Qwen3.8-Flash-Next"`` selects the fixed
                weight contract: every head weight must equal ``128 ** -0.5`` and token-scaled FP8
                key scales must be 1. The kernel policy is otherwise inferred from the geometry,
                and a 4-head geometry alone does not imply the Qwen contract.
            num_keys: Optional lower bound on compressed key staging capacity (rounded up to a
                whole tile multiple, up to ``MAX_KEYS``). When larger than the capacity derived
                from ``max_context_length``, the wrapper's ``max_context_length`` is expanded
                accordingly so chunks up to ``self.num_keys`` keys remain valid.

        Raises:
            ValueError: If the kernels do not support this configuration or ``num_keys`` is out
                of ``1..MAX_KEYS``.
        """
        if qkv_dtype not in ("fp8", "mxfp4"):
            raise ValueError(f"qkv_dtype must be 'fp8' or 'mxfp4', got {qkv_dtype!r}")
        self._mxfp4 = qkv_dtype == "mxfp4"
        from tensorrt_llm._torch.attention.kernels.blackwell.throwaway_topk.interface import (
            FP8MQATopKWrapper,
        )
        from tensorrt_llm._torch.attention.kernels.blackwell.throwaway_topk.prefill.api import (
            MAX_KEYS,
        )

        self.max_chunk_size = throwaway_topk_max_chunk()
        if logits_dtype is None:
            logits_dtype = throwaway_topk_logits_dtype()
        elif logits_dtype not in _LOGITS_DTYPES.values():
            raise ValueError(
                f"logits_dtype must be float32, bfloat16 or float16, got {logits_dtype}"
            )
        self.logits_dtype = logits_dtype
        # The K storage holds whole key tiles (FP8: 128 rows; block-scaled MXFP4: 256 rows);
        # plan() bounds the live part.
        alignment = _MXFP4_KEY_ALIGNMENT if self._mxfp4 else _FP8_KEY_ALIGNMENT
        self.num_keys = pad_up(max_context_length // compress_ratio, alignment)
        if num_keys is not None:
            if type(num_keys) is not int or not 1 <= num_keys <= MAX_KEYS:
                raise ValueError(f"num_keys must be an int in 1..{MAX_KEYS}, got {num_keys!r}")
            aligned_cap = pad_up(num_keys, alignment)
            if aligned_cap > MAX_KEYS:
                raise ValueError(
                    f"tile-aligned num_keys ({aligned_cap}) exceeds maximum {MAX_KEYS}"
                )
            self.num_keys = max(self.num_keys, aligned_cap)
        wrapper_max_context = max(max_context_length, self.num_keys * compress_ratio)
        self._wrapper = FP8MQATopKWrapper(
            max_context_length=wrapper_max_context,
            max_chunk_size=self.max_chunk_size,
            max_batch_size=1,
            device=device,
            num_heads=n_heads,
            head_dim=_HEAD_DIM,
            top_k=index_topk,
            math_mode="relu_fast",
            compression_ratio=compress_ratio,
            num_keys=self.num_keys,
            qkv_dtype=qkv_dtype,
            logits_dtype=logits_dtype,
            weights_dtype=torch.float32,
            model_config=model_config,
        )
        if self._mxfp4:
            # Packed E2M1 bytes [N, D/2] and four UE8M0 scale bytes per key [N, 4].
            # Zero-initialize scales for clean initial staging state before the first write.
            self._k_stage = torch.empty(
                (self.num_keys, _HEAD_DIM // 2), dtype=torch.uint8, device=device
            )
            self._k_scale_stage = torch.zeros((self.num_keys, 4), dtype=torch.uint8, device=device)
        else:
            self._k_stage = torch.empty(
                (self.num_keys, _HEAD_DIM), dtype=torch.float8_e4m3fn, device=device
            )
            self._k_scale_stage = torch.empty(self.num_keys, dtype=torch.float32, device=device)
        self._device = device
        self._n_heads = n_heads
        self._index_topk = index_topk
        self._compress_ratio = compress_ratio
        self._pool_prepared = False
        self._failed = False
        # (kv_prefix_len, rows) of the plan the wrapper currently holds, or None.
        self._planned_key: Optional[tuple[int, int]] = None
        # Bounded on-demand pinned host-to-device staging store for batched metadata uploads.
        self._meta_staging: dict = {}

    @property
    def compress_ratio(self) -> int:
        """KV compression ratio the kernels were built for."""
        return self._compress_ratio

    def can_run(self, num_k_rows: int) -> bool:
        """Returns True when ``num_k_rows`` compressed keys fit the staging buffer."""
        return 0 < num_k_rows <= self.num_keys

    def _plan_tensors(
        self, cache: PlanCache, kv_prefix_len: int, num_q: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns device prefixes ``[0, num_q]`` and ``[0, kv_prefix_len + num_q]``."""
        key = (kv_prefix_len, num_q)
        plan = cache.get(key)
        if plan is None:
            qo_indptr = torch.tensor([0, num_q], dtype=torch.int32)
            kv_indptr = torch.tensor([0, kv_prefix_len + num_q], dtype=torch.int32)
            plan = (
                maybe_pin_memory(qo_indptr).to(self._device, non_blocking=True),
                maybe_pin_memory(kv_indptr).to(self._device, non_blocking=True),
            )
            cache[key] = plan
        return plan

    def run_chunk(
        self,
        q: torch.Tensor,
        weights: torch.Tensor,
        k: torch.Tensor,
        k_scale: torch.Tensor,
        out: torch.Tensor,
        *,
        kv_prefix_len: int,
        plan_cache: PlanCache,
        q_scale: Optional[torch.Tensor] = None,
    ) -> bool:
        """Selects Top-K indices for consecutive query rows of one request.

        Query row ``i`` attends to keys ``[0, (kv_prefix_len + i + 1) // compress_ratio)``,
        the same causal window the unfused path derives from ``cu_seqlen_ke``.

        Args:
            q: Queries, ``[num_q, n_heads, 128]`` float8_e4m3fn for FP8, or the packed E2M1
                bytes ``[num_q, n_heads, 64]`` (any one-byte dtype) for MXFP4.
            weights: Per-head weights, ``[num_q, n_heads]``, FP32 (BF16 is converted).
            k: Gathered compressed keys of the request, ``[num_k, 128]`` float8_e4m3fn for FP8
                or packed bytes ``[num_k, 64]`` for MXFP4.
            k_scale: FP8: per-key FP32 scales, ``[num_k]`` (any shape with ``num_k`` elements).
                MXFP4: four UE8M0 bytes per key (any dtype/shape with ``4 * num_k`` bytes).
            out: INT32 destination, ``[num_q, index_topk]``; receives request-local indices
                with ``-1`` padding.
            kv_prefix_len: Original tokens of the request preceding ``q[0]``.
            plan_cache: Cache of device prefix tensors shared across layers.
            q_scale: MXFP4 only: four UE8M0 bytes per query row and head (int32 ``[num_q,
                n_heads]``, or any dtype/shape with ``4 * num_q * n_heads`` bytes).

        Returns:
            True if ``out`` was written; False if the kernel workspace could not be allocated, in
            which case this runner is disabled and the caller must use the unfused path.
        """
        if self._failed:
            return False
        num_q = q.shape[0]
        num_k = k.shape[0]
        if weights.dtype != torch.float32:
            weights = weights.float()
        if self._mxfp4:
            if q_scale is None:
                raise ValueError("MXFP4 queries require q_scale")
            q = q.view(torch.uint8)
            q_scale = q_scale.contiguous().view(torch.int32).reshape(num_q, q.shape[1])
            k_src = k.view(torch.uint8)
            if k_src.data_ptr() != self._k_stage.data_ptr():
                if _tensors_overlap(k_src, self._k_stage):
                    k_src = k_src.clone()
                self._k_stage[:num_k].copy_(k_src)
            ksc_src = k_scale.contiguous().view(torch.uint8).reshape(-1, 4)
            if ksc_src.data_ptr() != self._k_scale_stage.data_ptr():
                if _tensors_overlap(ksc_src, self._k_scale_stage):
                    ksc_src = ksc_src.clone()
                self._k_scale_stage[:num_k].copy_(ksc_src)
        else:
            if q_scale is not None:
                raise ValueError("q_scale is only used with MXFP4")
            if k.data_ptr() != self._k_stage.data_ptr():
                k_src = k.clone() if _tensors_overlap(k, self._k_stage) else k
                self._k_stage[:num_k].copy_(k_src)
            ksc_src = k_scale.reshape(-1)
            if ksc_src.data_ptr() != self._k_scale_stage.data_ptr():
                if _tensors_overlap(ksc_src, self._k_scale_stage):
                    ksc_src = ksc_src.clone()
                self._k_scale_stage[:num_k].copy_(ksc_src)

        for begin in range(0, num_q, self.max_chunk_size):
            end = min(begin + self.max_chunk_size, num_q)
            chunk_q = end - begin
            # The plan depends only on the two prefixes, not on K, Q or the layer, and one plan
            # serves every layer that runs after it. Layers of a step repeat the same plan, so
            # only a change of (prefix, rows) -- another chunk or tile -- needs a new one.
            plan_key = (kv_prefix_len + begin, chunk_q)
            if plan_key != self._planned_key:
                if self._pool_prepared:
                    self._wrapper.plan_single_fast(chunk_q, kv_prefix_len + end)
                else:
                    qo_indptr, kv_indptr = self._plan_tensors(plan_cache, *plan_key)
                    self._wrapper.plan(qo_indptr, kv_indptr, num_query_rows=chunk_q)
                self._planned_key = plan_key
            if not self._pool_prepared:
                # The first call builds the kernels and their workspace, after the KV cache has
                # taken the memory it was sized for.
                try:
                    self._wrapper.prepare_pool(self._k_stage, k_scale=self._k_scale_stage)
                except torch.OutOfMemoryError as error:
                    self._disable(error)
                    return False
                self._pool_prepared = True
            self._wrapper.run_fast(
                q[begin:end],
                weights[begin:end],
                self._k_stage,
                k_scale=self._k_scale_stage,
                out=out[begin:end],
                q_scale=None if q_scale is None else q_scale[begin:end],
                num_k=num_k,
            )
        return True

    def _stage_meta_to_device(
        self,
        key: str,
        flat_vals: array.array,
        num_rows: int,
        cols: int,
    ) -> torch.Tensor:
        arr = torch.frombuffer(flat_vals, dtype=torch.int32).view(num_rows, cols)
        gpu_buf = torch.empty((num_rows, cols), dtype=torch.int32, device=self._device)
        copy_host_to_device(self._meta_staging, key, gpu_buf, arr)
        return gpu_buf

    def _build_batch_subplans(
        self,
        pieces_with_koff: list[tuple[int, int, int, int]],
        *,
        k_prealigned: bool,
        lpt_sort: bool,
    ) -> list[_BatchSubplan]:
        """Partition requests into sub-batches fitting ``(max_chunk_size, num_keys)`` and
        stage GPU ``qb_meta`` / ``kb_meta`` tables."""
        cr = self._compress_ratio
        max_q = (self.max_chunk_size // 8) * 8
        max_k = self.num_keys

        # Expand each piece into <= max_q slices with original q_src offset.
        items = []
        q_src = 0
        for qs, pr, pw, k_off in pieces_with_koff:
            if pr == 0:
                continue
            if pr <= max_q:
                items.append((q_src, qs, pr, pw, k_off))
            else:
                off = 0
                while off < pr:
                    take = min(max_q, pr - off)
                    items.append((q_src + off, qs + off, take, pw, k_off))
                    off += take
            q_src += pr

        ordered = sorted(items, key=lambda x: -x[3]) if lpt_sort else items
        sub_batches = []
        if k_prealigned:
            cur = []
            cur_q = 0
            for it in ordered:
                pad_pr = pad_up(it[2], 8)
                if cur and cur_q + pad_pr > max_q:
                    sub_batches.append(cur)
                    cur = []
                    cur_q = 0
                cur.append(it)
                cur_q += pad_pr
            if cur:
                sub_batches.append(cur)
        else:
            cur = []
            cur_q = 0
            cur_k = 0
            seen_k: set[tuple[int, int]] = set()
            for it in ordered:
                pad_pr = pad_up(it[2], 8)
                k_key = (it[4], it[3])
                add_k = 0 if k_key in seen_k else max(256, pad_up(it[3], 256))
                if cur and (cur_q + pad_pr > max_q or cur_k + add_k > max_k):
                    sub_batches.append(cur)
                    cur = []
                    cur_q = 0
                    cur_k = 0
                    seen_k = set()
                    add_k = max(256, pad_up(it[3], 256))
                cur.append(it)
                cur_q += pad_pr
                if k_key not in seen_k:
                    seen_k.add(k_key)
                    cur_k += add_k
            if cur:
                sub_batches.append(cur)

        plans: list[_BatchSubplan] = []
        total_q = q_src
        for batch in sub_batches:
            qb_flat = array.array("i")
            kb_flat = array.array("i")
            num_qblocks = 0
            direct_ok = len(sub_batches) == 1
            k_val_range: Optional[tuple[int, int]] = None
            max_k_range_len = 0
            if k_prealigned:
                max_k_end = 0
                raw_ranges: list[tuple[int, int]] = []
                for q_s, qs, pr, pw, k_off in batch:
                    pad_pw = max(256, pad_up(pw, 256))
                    if k_off + pad_pw > max_k_end:
                        max_k_end = k_off + pad_pw
                    if pw > 0:
                        raw_ranges.append((k_off, k_off + pw))
                    n_qb = (pr + 7) // 8
                    for b in range(n_qb):
                        vr = min(8, pr - b * 8)
                        row_src = q_s + b * 8
                        vis_last = min(pw, (qs + b * 8 + vr) // cr)
                        if direct_ok and (row_src != num_qblocks * 8 or vr != 8 or k_off != 0):
                            direct_ok = False
                        qb_flat.extend((row_src, vr, qs + b * 8, pw, k_off, vis_last))
                        num_qblocks += 1
                n_pad = min(max_k, max_k_end)
                # Merge overlapping/adjacent live key intervals so prealigned scale
                # validation skips gaps/padding with minimal metadata (zero H2D when
                # all live pieces form a single contiguous range).
                if raw_ranges:
                    if len(raw_ranges) > 1:
                        raw_ranges.sort()
                    merged: list[tuple[int, int]] = [raw_ranges[0]]
                    for lo, hi in raw_ranges[1:]:
                        prev_lo, prev_hi = merged[-1]
                        if lo <= prev_hi:
                            if hi > prev_hi:
                                merged[-1] = (prev_lo, hi)
                        else:
                            merged.append((lo, hi))
                    if len(merged) == 1:
                        lo, hi = merged[0]
                        k_val_range = (lo, hi - lo)
                        kb_meta = None
                        num_kblocks = 0
                    else:
                        for lo, hi in merged:
                            r_len = hi - lo
                            if r_len > max_k_range_len:
                                max_k_range_len = r_len
                            kb_flat.extend((lo, r_len))
                        num_kblocks = len(merged)
                        kb_meta = self._stage_meta_to_device("kb_meta", kb_flat, num_kblocks, 2)
                else:
                    kb_meta = None
                    num_kblocks = 0
            else:
                k_map: dict[tuple[int, int], int] = {}
                k_dst_cur = 0
                num_kblocks = 0
                for q_s, qs, pr, pw, k_off in batch:
                    k_key = (k_off, pw)
                    k_dst = k_map.get(k_key)
                    if k_dst is None:
                        k_dst = k_dst_cur
                        k_map[k_key] = k_dst
                        pad_pw = max(256, pad_up(pw, 256))
                        n_kb = pad_pw // 256
                        for kb in range(n_kb):
                            vk = min(256, max(0, pw - kb * 256))
                            kb_flat.extend((k_off + kb * 256, vk))
                        num_kblocks += n_kb
                        k_dst_cur += pad_pw
                    n_qb = (pr + 7) // 8
                    for b in range(n_qb):
                        vr = min(8, pr - b * 8)
                        row_src = q_s + b * 8
                        vis_last = min(pw, (qs + b * 8 + vr) // cr)
                        if direct_ok and (row_src != num_qblocks * 8 or vr != 8 or k_dst != 0):
                            direct_ok = False
                        qb_flat.extend((row_src, vr, qs + b * 8, pw, k_dst, vis_last))
                        num_qblocks += 1
                n_pad = k_dst_cur
                kb_meta = self._stage_meta_to_device("kb_meta", kb_flat, num_kblocks, 2)

            m_pad = num_qblocks * 8
            qb_meta = self._stage_meta_to_device("qb_meta", qb_flat, num_qblocks, 6)
            # Direct copy to caller out is valid only when rows are contiguous,
            # unpadded, and use k_dst == 0 (so global indices equal request-local indices).
            direct_out = direct_ok and m_pad == total_q
            plans.append(
                (
                    qb_meta,
                    num_qblocks,
                    m_pad,
                    n_pad,
                    kb_meta,
                    num_kblocks,
                    direct_out,
                    k_val_range,
                    max_k_range_len,
                )
            )
        return plans

    def run_batch(
        self,
        q: torch.Tensor,
        weights: torch.Tensor,
        k: torch.Tensor,
        k_scale: torch.Tensor,
        out: torch.Tensor,
        *,
        pieces_with_koff: list[tuple[int, int, int, int]],
        plan_cache: Optional[dict] = None,
        q_scale: Optional[torch.Tensor] = None,
        lpt_sort: bool = True,
    ) -> bool:
        """Select Top-K indices for a multi-request batch across one or more dynamic sub-batches.

        Args:
            q: Packed MXFP4 queries, ``[total_q, n_heads, 64]`` one-byte dtype.
            weights: Per-head weights, ``[total_q, n_heads]`` FP32 or BF16.
            k: Packed MXFP4 keys, ``[N, 64]`` one-byte dtype (either packed across requests or
                already 256-key aligned inside ``self._k_stage``).
            k_scale: Packed UE8M0 key scales with 4 bytes per key (e.g. ``[N, 4]`` uint8,
                ``[N, 2, 2]`` uint8, or ``[N]`` int32).
            out: Contiguous INT32 output buffer, ``[sum(pr), index_topk]``; must not overlap
                input tensors or wrapper-owned staging/workspace storage.
            pieces_with_koff: Per-request descriptors ``(qs, pr, pw, k_off)`` where ``qs`` is
                the starting original-token offset, ``pr`` is the query row count, ``pw`` is the
                compressed key count, and ``k_off`` is the starting row offset in ``k``.
            plan_cache: Optional step-scoped dict shared across layers to reuse GPU metadata.
            q_scale: Packed UE8M0 query scales, 4 bytes per ``(row, head)``.
            lpt_sort: Sort sub-batch items by descending ``pw`` (longest processing time first).

        Returns:
            True if the batch was executed; False if the runner is disabled, non-MXFP4, has
            ``max_chunk_size < 8``, or any piece exceeds ``self.num_keys``.

        Note:
            Fail-closed numerical validation (UE8M0 scale byte > 159, or NaN/Inf/subnormal
            weights) operates per sub-batch: any violation empties every row of every sub-batch
            it touches (all ``-1``) while ``run_batch`` still returns ``True``. Bit 16 of
            ``self._wrapper.repair_error`` is the sole failure signal; it is cleared once at the
            start of each ``run_batch`` call and accumulates across sub-batches, so callers must
            inspect it after ``run_batch`` if recovery (re-gathering and re-running all requests
            in the batch) is required.
        """
        if (
            self._failed
            or not self._mxfp4
            or self._n_heads not in (32, 64)
            or self.max_chunk_size < 8
        ):
            return False
        if not pieces_with_koff:
            return True
        if k.element_size() != 1:
            raise ValueError("k must have one-byte elements")
        if k.ndim != 2 or k.shape[1] != _HEAD_DIM // 2:
            raise ValueError("k shape does not match MXFP4 runner geometry")
        k_rows = k.shape[0]
        k_scale_bytes = k_scale.numel() * k_scale.element_size()
        if k_scale_bytes & 3:
            raise ValueError("k_scale byte length must be a multiple of 4")
        k_scale_rows = k_scale_bytes >> 2
        num_keys = self.num_keys
        total_rows = 0
        exceeds_cap = False
        all_prealigned = True
        for qs, pr, pw, k_off in pieces_with_koff:
            if qs < 0 or pr < 0 or pw < 0 or k_off < 0:
                raise ValueError("pieces_with_koff entries must be nonnegative")
            total_rows += pr
            if k_off + pw > k_rows or k_off + pw > k_scale_rows:
                raise ValueError("pieces_with_koff key ranges exceed k/k_scale rows")
            pad_pw = max(256, pad_up(pw, 256))
            if pad_pw > num_keys:
                exceeds_cap = True
            if (k_off & 255) or k_off + pad_pw > num_keys:
                all_prealigned = False
        if out.shape != (total_rows, self._index_topk) or out.dtype != torch.int32:
            raise ValueError("out must be int32 [sum(pr), index_topk]")
        if not out.is_contiguous():
            raise ValueError("out must be contiguous")
        if total_rows == 0:
            return True
        if q_scale is None:
            raise ValueError("MXFP4 queries require q_scale")
        num_q = q.shape[0]
        if total_rows > num_q or weights.shape[0] < total_rows:
            raise ValueError("pieces_with_koff rows exceed q/weights rows")
        if q.element_size() != 1:
            raise ValueError("q must have one-byte elements")
        if q.ndim != 3 or q.shape[1] != self._n_heads or q.shape[2] != _HEAD_DIM // 2:
            raise ValueError("q shape does not match MXFP4 runner geometry")
        if weights.ndim != 2 or weights.shape[1] != self._n_heads:
            raise ValueError("weights shape does not match runner geometry")
        if q_scale.numel() * q_scale.element_size() != num_q * self._n_heads * 4:
            raise ValueError("q_scale size does not match q rows and heads")
        if exceeds_cap:
            return False
        if not self._pool_prepared:
            # Prepare pool directly without overwriting caller-staged K/k_scale buffers.
            qo_indptr = torch.tensor([0, 1], dtype=torch.int32, device=self._device)
            kv_indptr = torch.tensor(
                [0, self._compress_ratio], dtype=torch.int32, device=self._device
            )
            self._wrapper.plan(qo_indptr, kv_indptr, num_query_rows=1)
            try:
                self._wrapper.prepare_pool(self._k_stage, k_scale=self._k_scale_stage)
            except torch.OutOfMemoryError as error:
                self._disable(error)
                return False
            self._pool_prepared = True
            self._planned_key = None
        if weights.dtype != torch.float32:
            weights = weights.float()
        if not weights.is_contiguous():
            weights = weights.contiguous()
        q_u8 = (q if q.is_contiguous() else q.contiguous()).view(torch.uint8)
        q_sf = _as_i32_flat(q_scale).reshape(num_q, self._n_heads)

        k_prealigned = (
            all_prealigned
            and k.data_ptr() == self._k_stage.data_ptr()
            and k_scale.data_ptr() == self._k_scale_stage.data_ptr()
            and k.is_contiguous()
            and k_scale.is_contiguous()
        )
        if not k_prealigned:
            k_u8 = (k if k.is_contiguous() else k.contiguous()).view(torch.uint8)
            if _tensors_overlap(k_u8, self._k_stage):
                k_u8 = k_u8.clone()
            ksf_i32 = _as_i32_flat(k_scale)
            if _tensors_overlap(ksf_i32, self._k_scale_stage):
                ksf_i32 = ksf_i32.clone()
        else:
            k_u8 = None
            ksf_i32 = None

        if (
            self._wrapper.overlaps_protected(q_u8)
            or self._wrapper.overlaps_protected(weights)
            or self._wrapper.overlaps_protected(q_sf)
            or self._wrapper.overlaps_protected(out)
            or _tensors_overlap(out, q_u8)
            or _tensors_overlap(out, weights)
            or _tensors_overlap(out, q_sf)
            or _tensors_overlap(out, self._k_stage)
            or _tensors_overlap(out, self._k_scale_stage)
            or (k_u8 is not None and _tensors_overlap(out, k_u8))
            or (ksf_i32 is not None and _tensors_overlap(out, ksf_i32))
        ):
            raise ValueError("inputs and output must not overlap wrapper-owned staging buffers")

        ckey = (
            "batched",
            self._device,
            self.max_chunk_size,
            num_keys,
            self._compress_ratio,
            tuple(pieces_with_koff),
            k_prealigned,
            lpt_sort,
        )
        plans = plan_cache.get(ckey) if plan_cache is not None else None
        if plans is None:
            plans = self._build_batch_subplans(
                pieces_with_koff, k_prealigned=k_prealigned, lpt_sort=lpt_sort
            )
            if plan_cache is not None:
                plan_cache[ckey] = plans

        # Invalidate single-request planned key before dispatch so partial failures still replan.
        self._planned_key = None
        for sub_idx, (
            qb_meta,
            num_qblocks,
            m_pad,
            n_pad,
            kb_meta,
            num_kblocks,
            direct_out,
            k_val_range,
            max_k_range_len,
        ) in enumerate(plans):
            self._wrapper.run_batch_fast(
                q_u8,
                weights,
                q_sf,
                self._k_stage,
                self._k_scale_stage,
                out,
                qb_meta=qb_meta,
                num_qblocks=num_qblocks,
                m_pad=m_pad,
                n_pad=n_pad,
                kb_meta=kb_meta,
                num_kblocks=num_kblocks,
                k_src=k_u8,
                ksf_src=ksf_i32,
                direct_out=direct_out,
                reset_status=(sub_idx == 0),
                k_val_range=k_val_range,
                max_k_range_len=max_k_range_len,
            )
        return True

    def warmup(self) -> bool:
        """Compiles the kernels and allocates their workspace with one synthetic chunk.

        Otherwise the first chunk that reaches the min-context gate pays for both inside a live
        request. The chunk holds all-zero inputs with more keys than ``index_topk``, so it takes
        the full selection path.

        Returns:
            True if the kernels are built; False if this runner is disabled (e.g. the workspace
            did not fit).
        """
        if self._failed:
            return False
        if self._pool_prepared:
            return True
        num_k = min(self.num_keys, 4 * self._index_topk)
        num_q = min(_WARMUP_QUERY_ROWS, num_k * self._compress_ratio)
        kv_prefix_len = num_k * self._compress_ratio - num_q
        device = self._device
        if self._mxfp4:
            q = torch.zeros(
                (num_q, self._n_heads, _HEAD_DIM // 2), dtype=torch.uint8, device=device
            )
            q_scale = torch.zeros((num_q, self._n_heads), dtype=torch.int32, device=device)
            k = torch.zeros((num_k, _HEAD_DIM // 2), dtype=torch.uint8, device=device)
            k_scale = torch.zeros((num_k, 4), dtype=torch.uint8, device=device)
        else:
            q = torch.zeros(
                (num_q, self._n_heads, _HEAD_DIM), dtype=torch.float8_e4m3fn, device=device
            )
            q_scale = None
            k = torch.zeros((num_k, _HEAD_DIM), dtype=torch.float8_e4m3fn, device=device)
            k_scale = torch.ones(num_k, dtype=torch.float32, device=device)
        weights = torch.zeros((num_q, self._n_heads), dtype=torch.float32, device=device)
        out = torch.empty((num_q, self._index_topk), dtype=torch.int32, device=device)
        ran = self.run_chunk(
            q,
            weights,
            k,
            k_scale,
            out,
            kv_prefix_len=kv_prefix_len,
            plan_cache={},
            q_scale=q_scale,
        )
        # The plan tensors lived in the local cache above; make the next chunk plan again.
        self._planned_key = None
        return ran

    def _disable(self, error: torch.OutOfMemoryError) -> None:
        """Releases this runner's buffers so the unfused path gets the memory back."""
        logger.warning(
            f"The fused throwaway Top-K could not allocate its workspace ({error}); "
            "using the unfused indexer + Top-K path"
        )
        self._failed = True
        self._wrapper = self._k_stage = self._k_scale_stage = None
        self._meta_staging.clear()
        torch.cuda.empty_cache()


# One runner per (geometry, max length, device), shared by every layer of a model. The runner owns
# the K staging buffers, the selected-index buffer and the kernel workspace; keeping one per layer
# would multiply that memory by the number of indexer layers. The layers' indexers hold the
# runner, so it is referenced weakly here and released with the model. Configurations that failed
# to build are remembered by key so the fallback warning is logged once.
_RunnerKey = tuple[int, int, int, int, str, str]
_RUNNERS: "weakref.WeakValueDictionary[_RunnerKey, ThrowawayPrefillTopK]" = (
    weakref.WeakValueDictionary()
)
_FAILED: set[_RunnerKey] = set()


def get_throwaway_prefill_topk(
    *,
    n_heads: int,
    index_topk: int,
    compress_ratio: int,
    max_context_length: int,
    device: torch.device,
    qkv_dtype: str = "fp8",
) -> Optional[ThrowawayPrefillTopK]:
    """Returns the runner shared by the live layers for this configuration, building it on
    first use.

    Returns None (after one warning) if the kernels do not support the configuration.
    """
    key = (n_heads, index_topk, compress_ratio, max_context_length, str(device), qkv_dtype)
    if key in _FAILED:
        return None
    runner = _RUNNERS.get(key)
    if runner is not None:
        return runner
    if (n_heads, index_topk, compress_ratio) not in _VALIDATED_GEOMETRIES:
        logger.warning(
            f"{THROWAWAY_TOPK_ENV}=1 but the fused throwaway Top-K is not validated for "
            f"heads={n_heads}, top_k={index_topk}, compress_ratio={compress_ratio}; "
            "using the unfused indexer + Top-K path"
        )
        _FAILED.add(key)
        return None
    try:
        runner = ThrowawayPrefillTopK(
            n_heads=n_heads,
            index_topk=index_topk,
            compress_ratio=compress_ratio,
            max_context_length=max_context_length,
            device=device,
            qkv_dtype=qkv_dtype,
        )
    except (ValueError, ImportError) as error:
        logger.warning(
            f"{THROWAWAY_TOPK_ENV}=1 but the fused throwaway Top-K is unavailable for "
            f"heads={n_heads}, top_k={index_topk}, compress_ratio={compress_ratio}, "
            f"qkv_dtype={qkv_dtype}: {error}; "
            "using the unfused indexer + Top-K path"
        )
        _FAILED.add(key)
        return None
    _RUNNERS[key] = runner
    return runner
