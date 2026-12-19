# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Key-sharded DSA decode Top-K of the attention-TP perf target: every TP rank scores 1/TP of the index keys.

Without attention DP every TP rank holds the whole index-K cache, and the replicated decode indexer has every
rank score every key of every sequence. On a key-sharded step rank ``r`` of ``W`` scores only the 64-token cache
blocks ``b % W == r`` (a compacted block table), takes each row's exact local Top-``L``, and the ranks exchange
and merge them into the global Top-K over NVLink: exact, with a certificate and a re-selection from every rank's
local scores for the rare row a local Top-``L`` cannot certify. The selected set is the global Top-K of the full
row -- ties at the K-th score go to the smaller token index, the deterministic GVR's rule -- and the per-key
logits are the same kernel's, so after the order + pool remap the rows are bit for bit the replicated path's.

Two exchanges, by layout (``KeyShardLayout.pruned``):

* TP 8 / 16 / 32: the pruned exchange (``kernels/attention/dsa_key_shard_prune``): for batches with
  ``rows <= ONESHOT_MAX_ROWS`` and ``pool_remap``, :class:`OneShotKeyShardMergeRemapKernel` collapses the
  exchange, exact merge, ascending order, and KV-pool remap into one PDL multicast launch; larger batches use
  the three CuTe DSL pruned-exchange launches (ladder, push, merge) where ranks share ladders of their sorted
  local keys, derive a common lower bound of the K-th key and send only their keys above it, then select the K
  largest received keys.
* All-keys fallback (``pruned=False``): every rank sends all ``L`` local keys and each rank merges ``W * L``
  (``kernels/attention/dsa_key_shard``, Triton).

``KeyShardDecode`` holds a metadata's per-step views (compacted block table, local context and row lengths, the
logits schedule over the local lengths) and the TP group's merge workspace; ``prepare`` builds the views for a
generation step and ``topk`` runs a layer's decode Top-K.

The split is on. Its limits are per TP size (``LAYOUTS``). A
step takes the split on uniform verify rows, at least ``min_seqs`` sequences and
at most ``max_rows`` rows; smaller batches keep the replicated path, which is faster there in the model (the
exchange and merge add a near-constant ~10-20 us per layer, and some rows need the merge's exact re-selection).
The decision is a host function of the batch shape, the same on every TP rank, so each CUDA graph captures one
path.

Kernels: the local Top-``L`` is the deterministic GVR decode Top-K on Blackwell (with the CuTe DSL radix as fallback).
Exchange + merge, GB300, 5 verify rows, 120k-token contexts, us per layer (pruned vs all-keys): TP16 55 / 80 / 100
rows 17.4 / 19.8 / 20.8 vs 25.5 / 28.7 / 30.9; TP32 40 / 55 / 80 rows 19.7 / 20.4 / 21.3 vs 23.9 / 26.2 / 34.0;
TP8 35 / 80 rows 15.1 / 17.5 vs 14.9 / 18.0.
"""

from __future__ import annotations

import functools
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Optional

import torch

from tensorrt_llm._torch.attention.kernels.blackwell.paged_mqa_logits.mqa_logits_util import (
    MAX_NEXT_N,
    is_uneven_split,
    legal_atoms,
    validate_atom_split,
)
from tensorrt_llm._torch.custom_ops import cute_dsl_custom_ops as _dsl_ops
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.dsa_key_shard import (
    KEY_SHARD_TOKENS_PER_BLOCK,
    KeyShardTopKMerge,
    get_key_shard_merge,
    key_shard_local_count,
    key_shard_prepare_rows,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.dsa_key_shard_prune import (  # noqa: E501
    _ONESHOT_MAX_ROWS_DEFAULT,
    _ONESHOT_REG_KEY_CAP,
    ENV_KEY_SHARD_EPILOGUE_PUSH,
    ENV_KEY_SHARD_ONESHOT,
    ENV_KEY_SHARD_ONESHOT_MAX_ROWS,
    ENV_KEY_SHARD_ONESHOT_ORDERED,
    ONESHOT_MAX_ROWS,
    KeyShardPrunedExchange,
    get_key_shard_pruned_exchange,
    key_shard_epilogue_push_enabled,
    key_shard_oneshot_enabled,
    key_shard_oneshot_ordered,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.dsa_topk_order_remap import (  # noqa: E501
    dsa_topk_order_remap_into,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.fp4_paged_mqa_logits import (  # noqa: E501
    fp4_fast_topk_enabled as _fp4_fast_topk_enabled,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.fp4_paged_mqa_logits import (
    k31_fp4_paged_mqa_logits_into as _k31_fp4_paged_mqa_logits_into,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.fp4_paged_mqa_logits import (
    supports_fp4_1pass as _supports_fp4_1pass,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.gvr_topk_decode_host import (  # noqa: E501
    BLKC as _GVR_REGCLUS_BLK,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.gvr_topk_decode_host import (
    route as gvr_topk_route,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.gvr_topk_decode_host import (
    run_varlen as gvr_topk_run_varlen,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.cute_dsl_fp8_paged_mqa_logits import (  # noqa: E501
    cute_dsl_fp8_paged_mqa_logits_pdl,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_indexer_plan import (
    _atom_ctx_offsets,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.paged_mqa_schedule import (
    paged_mqa_schedule,
)
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.interface import GraphVariant

#: Compute tile width of the CuTe DSL paged MQA logits kernels.
_COMPUTE_BLOCK_KV = 128
#: Widest MMA N tile (``atom * num_heads``) for FP4 on Blackwell and FP8 on SM100+.
_FP4_BLACKWELL_MAX_N_TILE = 224
_FP8_MAX_N_TILE = 256
#: Device capabilities supported by the GVR local Top-K kernel.
_GVR_LOCAL_TOPK_CAPS = frozenset({(10, 0), (10, 3), (10, 7)})


@functools.lru_cache(maxsize=None)
def _gvr_local_topk_device(device_index: Optional[int]) -> bool:
    return torch.cuda.get_device_capability(device_index) in _GVR_LOCAL_TOPK_CAPS


@functools.lru_cache(maxsize=None)
def _gvr_device_profile(device_index: Optional[int]) -> tuple[int, int]:
    props = torch.cuda.get_device_properties(device_index)
    return int(props.multi_processor_count), int(props.major * 10 + props.minor)


def _regclus_push_tpl(
    rows: int,
    npad: int,
    local_k: int,
    max_local_len: int,
    ks_world: int,
    num_sms: int = 148,
    sm_version: int = 103,
) -> Optional[tuple[int, int, int, int]]:
    """Return ``(BLK, VPT, CS, K)`` when fused epilogue push serves this local Top-L shape."""
    if (
        rows <= 0
        or max_local_len <= 0
        or npad <= 0
        or local_k not in (256, 512, 1024)
        or ks_world < 4
        or ks_world > 32
        or (ks_world & (ks_world - 1)) != 0
        or ks_world * local_k > _ONESHOT_REG_KEY_CAP
    ):
        return None
    n_env = min(max(int(max_local_len), 1), int(npad))
    plan = gvr_topk_route(rows, n_env, npad, local_k, num_sms=num_sms, sm_version=sm_version)
    if plan.get("kernel") != "reg_clus":
        return None
    tpl = tuple(plan["tpl"])
    if (
        len(tpl) != 4
        or tpl[0] != _GVR_REGCLUS_BLK
        or tpl[1] not in (1, 2, 4)
        or tpl[2] not in (2, 4, 8)
    ):
        return None
    return tpl


def _can_use_regclus_push(
    logits: torch.Tensor,
    row_lens: torch.Tensor,
    local_topk: torch.Tensor,
    max_local_len: int,
    merge: Any,
    kv_lens: Optional[torch.Tensor],
) -> Optional[tuple[int, int, int, int]]:
    """Whether ``GvrRegClusPushKernel`` can push local Top-L straight into ``merge``'s slots."""
    if (
        not key_shard_epilogue_push_enabled()
        or not isinstance(merge, KeyShardPrunedExchange)
        or kv_lens is None
        or not (kv_lens.is_cuda and kv_lens.dtype == torch.int32 and kv_lens.is_contiguous())
        or not _can_use_gvr_local_topk(logits, row_lens, local_topk, merge.local_k, max_local_len)
    ):
        return None
    world = getattr(merge, "world", 0)
    if world * merge.local_k > _ONESHOT_REG_KEY_CAP:
        return None
    rows = row_lens.shape[0]
    npad = logits.stride(0) if rows > 1 else logits.shape[1]
    num_sms, sm_version = _gvr_device_profile(logits.device.index)
    return _regclus_push_tpl(
        rows,
        npad,
        merge.local_k,
        max_local_len,
        world,
        num_sms=num_sms,
        sm_version=sm_version,
    )


def _run_regclus_push(
    tpl: tuple[int, int, int, int],
    logits: torch.Tensor,
    row_lens: torch.Tensor,
    max_local_len: int,
    merge: KeyShardPrunedExchange,
    kv_lens: torch.Tensor,
    next_n: int,
    order_stripes: bool = False,
    adaptive: bool = False,
) -> None:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.gvr_topk_decode import (  # noqa: E501
        run_regclus_push,
    )

    run_regclus_push(
        tpl,
        logits,
        row_lens,
        max_local_len,
        merge,
        kv_lens,
        next_n,
        order_stripes=order_stripes,
        adaptive=adaptive,
    )


def _can_use_gvr_local_topk(
    logits: torch.Tensor,
    row_lens: torch.Tensor,
    local_topk: torch.Tensor,
    local_k: int,
    max_local_len: int,
) -> bool:
    """Whether ``gvr_topk_run_varlen`` serves this local Top-L call directly."""
    rows = row_lens.shape[0]
    if rows <= 0 or max_local_len <= 0 or local_k < 4 or (local_k & 3):
        return False
    if not (
        logits.is_cuda
        and logits.dtype == torch.float32
        and logits.dim() == 2
        and logits.stride(1) == 1
        and (logits.data_ptr() & 15) == 0
        and row_lens.is_cuda
        and row_lens.dtype == torch.int32
        and row_lens.is_contiguous()
        and row_lens.shape == (rows,)
        and local_topk.is_cuda
        and local_topk.dtype == torch.int32
        and local_topk.is_contiguous()
        and local_topk.shape == (rows, local_k)
        and (local_topk.data_ptr() & 15) == 0
    ):
        return False
    npad = logits.stride(0) if rows > 1 else logits.shape[1]
    if npad & 3:
        return False
    return _gvr_local_topk_device(logits.device.index)


#: Kimi K3.1 DSA indexer head count.
_K31_INDEX_N_HEADS = 32
#: FP4 E2M1 codebook (indices 0..15) for reference dequantization.
_E2M1_TABLE = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _fp4_max_n_tile() -> int:
    """Maximum MMA N tile (``atom * num_heads``) for the CuTe DSL FP4 paged MQA logits kernel."""
    if not torch.cuda.is_available():
        return _FP4_BLACKWELL_MAX_N_TILE
    fn = getattr(_dsl_ops, "_fp4_max_n_tile", None)
    if fn is None:
        return _FP4_BLACKWELL_MAX_N_TILE
    try:
        return int(fn())
    except RuntimeError:
        return _FP4_BLACKWELL_MAX_N_TILE


def _dequant_mxfp4(packed: torch.Tensor, scales_i32: torch.Tensor) -> torch.Tensor:
    """Dequantize packed MXFP4 E2M1 bytes ``[..., D//2]`` with packed UE8M0 int32 scales ``[...]``."""
    u8 = packed.view(torch.uint8)
    table = torch.tensor(_E2M1_TABLE, dtype=torch.float32, device=packed.device)
    lo = table[(u8 & 0x0F).long()]
    hi = table[((u8 >> 4) & 0x0F).long()]
    vals = torch.stack((lo, hi), dim=-1).flatten(-2)
    exp = scales_i32.contiguous().view(torch.uint8).reshape(*scales_i32.shape, 4).to(torch.int32)
    sf = torch.pow(2.0, (exp - 127).float())
    return vals * sf.repeat_interleave(32, dim=-1)


def _fp4_paged_mqa_logits_into(
    q: torch.Tensor,
    sf_q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    schedule_meta: torch.Tensor,
    max_context_len: int,
    num_next_n_atoms: int,
    atom: Optional[int],
    out: torch.Tensor,
) -> torch.Tensor:
    """Launch CuTe DSL FP4 paged MQA logits directly into caller-owned ``out`` (zero-copy).

    Reuses ``CuteDSLFP4PagedMQALogitsRunner.kernel_cache`` so compiled kernels are shared with
    ``torch.ops.trtllm.cute_dsl_fp4_paged_mqa_logits`` while writing straight into ``out``
    (e.g., ``merge.local_logits`` in the symmetric key-shard workspace).
    """
    runner = _dsl_ops.CuteDSLFP4PagedMQALogitsRunner
    batch, next_n, num_heads, half_dim = q.shape
    head_dim = half_dim * 2
    atom = validate_atom_split(
        next_n,
        num_heads,
        num_next_n_atoms,
        atom,
        legal_atoms(num_heads, _fp4_max_n_tile(), 8),
    )
    atom_rows = batch * num_next_n_atoms
    q_u8 = q.view(torch.uint8)
    if is_uneven_split(next_n, num_next_n_atoms, atom):
        rows = batch * next_n * num_heads
        q_3d = q_u8.reshape(-1).as_strided((rows, half_dim, 1), (half_dim, 1, rows * half_dim))
        sf_q_2d = sf_q.reshape(-1)
        w_2d = weights.reshape(-1)
    else:
        n_tile = atom * num_heads
        q_3d = q_u8.reshape(-1).as_strided(
            (n_tile, half_dim, atom_rows), (half_dim, 1, n_tile * half_dim)
        )
        sf_q_2d = sf_q.reshape(-1).as_strided((n_tile, atom_rows), (1, n_tile))
        w_2d = weights.reshape(-1).as_strided((n_tile, atom_rows), (1, n_tile))
    num_pages, page = kv_cache.shape[0], kv_cache.shape[1]
    num_sms = _dsl_ops._get_num_sms()
    f32 = torch.float32
    key = (
        _COMPUTE_BLOCK_KV,
        page,
        num_heads,
        head_dim,
        next_n,
        num_sms,
        1,
        f32,
        f32,
        False,
        False,
        True,
        False,
        False,
        False,
        0,
        False,
        8192,
        num_next_n_atoms,
        atom,
        0,
        False,
        None,  # Default tactic used by _compile below.
    )
    if key not in runner.kernel_cache:
        runner._compile(
            _COMPUTE_BLOCK_KV,
            page,
            num_heads,
            head_dim,
            next_n,
            num_sms,
            1,
            f32,
            f32,
            cand_cap=0,
            num_next_n_atoms=num_next_n_atoms,
            atom=atom,
        )
    runner.kernel_cache[key](
        kv_cache.reshape(num_pages, -1),
        q_3d,
        sf_q_2d,
        w_2d,
        out,
        block_table,
        context_lens,
        schedule_meta,
        num_pages,
        atom_rows,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    return out


@dataclass(frozen=True)
class KeyShardLayout:
    """Per TP size: ``local_k`` keys of each rank's local Top-L (bounds the exchange; any value selects the same
    rows), the fewest decode sequences of a split step, its most decode rows, and whether it takes the pruned
    exchange (else every rank sends all ``local_k`` keys)."""

    local_k: int
    min_seqs: int
    max_rows: int
    pruned: bool = False


#: Most decode rows a split step can serve (the workspace keeps every row's local scores).
MAX_ROWS = 512
#: Served context length from which TP8 / TP16 lower ``min_seqs`` (host-static at init, CUDA-graph safe).
LONG_CONTEXT_THRESHOLD = 131072
LONG_CONTEXT_MIN_SEQS = {
    8: 3,
    16: 2,
}
#: Long-context ``min_seqs`` when ``TRTLLM_K31_KEY_SHARD_ONESHOT=0`` (3-launch pruned exchange only).
LONG_CONTEXT_MIN_SEQS_NO_ONESHOT = {
    8: 4,
    16: 5,
}
#: Environment variable gating the TP8 / TP16 / TP32 per-KV-length 2-variant decode CUDA graph split (default on).
ENV_KEY_SHARD_KV_VARIANT = "TRTLLM_K31_KEY_SHARD_KV_VARIANT"
#: CUDA graph variant for replicated and key-sharded Top-K, with optional sequence-length bounds.
KEY_SHARD_GRAPH_VARIANT = "k31_key_shard"
#: Per-batch-size KV-length thresholds (tokens) on TP8 / TP16 / TP32 where 1-shot key-sharded decode
#: Top-K outperforms the replicated path. Below the threshold a step replays variant 0
#: (replicated); at or above it, variant 1 (key-sharded).
TP8_KEY_SHARD_KV_THRESHOLDS = {
    1: 458_752,  # 448K tokens (2-tray 8xGB300 crossover; W=8, L=512 = 4096 keys)
    2: 262_144,  # 256K tokens
    3: 196_608,  # 192K tokens
    4: 131_072,  # 128K tokens
}
TP16_KEY_SHARD_KV_THRESHOLDS = {
    1: 196_608,  # 192K tokens (4-tray 16xGB300 crossover; W=16, L=256 = 4096 keys)
    2: 131_072,  # 128K tokens
    3: 131_072,  # 128K tokens
    4: 131_072,  # 128K tokens
}
#: TP16 FP8, one request and eight verify rows with a 1M-token logits arena.
_TP16_FP8_VERIFY8_KV_THRESHOLD = 163_840
TP32_KEY_SHARD_KV_THRESHOLDS = {
    1: 262_144,  # 256K tokens (8-tray 32xGB300 crossover; W=32, L=256 = 8192 keys)
    2: 196_608,  # 192K tokens
    3: 131_072,  # 128K tokens
    4: 131_072,  # 128K tokens
}
KEY_SHARD_KV_THRESHOLDS_BY_TP = {
    8: TP8_KEY_SHARD_KV_THRESHOLDS,
    16: TP16_KEY_SHARD_KV_THRESHOLDS,
    32: TP32_KEY_SHARD_KV_THRESHOLDS,
}
_MIN_KEY_SHARD_KV_THRESHOLD = min(
    t for table in KEY_SHARD_KV_THRESHOLDS_BY_TP.values() for t in table.values()
)
#: The layouts the split serves (attention TP 8 / 16 / 32, no attention DP), with the limits the deployed TEP
#: configurations run. ``local_k`` bounds the exchange (any value selects the same rows; a larger one needs the exact
#: re-selection on fewer rows). ``min_seqs`` is 6 / 7 / 11 for TP8 / TP16 / TP32 (and 3 / 2 for TP8 / TP16 when
#: ``max_seq_len >= LONG_CONTEXT_THRESHOLD`` with 1-shot enabled, or 4 / 5 with ``TRTLLM_K31_KEY_SHARD_ONESHOT=0``;
#: the TP8 / TP16 / TP32 decode ``GraphVariant`` additionally selects per-KV-length replicated vs 1-shot key-sharded
#: graphs for ``B = 1..4``). ``max_rows`` is ``MAX_ROWS`` on every layout, covering large verify batches up to
#: ``B=64, next_n=8`` (512 rows).
LAYOUTS = {
    8: KeyShardLayout(local_k=512, min_seqs=6, max_rows=MAX_ROWS, pruned=True),
    16: KeyShardLayout(local_k=256, min_seqs=7, max_rows=MAX_ROWS, pruned=True),
    32: KeyShardLayout(local_k=256, min_seqs=11, max_rows=MAX_ROWS, pruned=True),
}


def key_shard_kv_variant_enabled() -> bool:
    """Whether ``TRTLLM_K31_KEY_SHARD_KV_VARIANT`` enables the TP8 / TP16 / TP32 per-KV-length
    2-variant decode CUDA graph split."""
    val = os.environ.get(ENV_KEY_SHARD_KV_VARIANT, "1").strip().lower()
    return val in ("1", "true", "yes", "on")


_FP8_TP16_ORDERED_SHARD_MIN = 98_304
_FP8_TP16_LOCAL_THREE_VECTOR_LIMIT = 3 * 32_768
_FP8_TP16_LOCAL_TOPK_LIMIT = 131072
_FP8_TP16_SHARD_TOPK_LIMIT = 262144
_FP8_TP16_ONE_VECTOR_LIMIT = 32768 * 16


def _replayable_key_shard_variant(value: int, captured: Sequence[int]) -> int:
    """Fallback variant when the step's own variant was not captured.

    Variants 0 and 1 support every KV length. Variants 2 and 3 bound replicated and sharded FP8 selection respectively.
    A missing bounded graph can replay either full-length implementation.
    """
    if not captured or value in captured:
        return value
    if value == 5 and 2 in captured:
        return 2
    return next((variant for variant in (0, 1) if variant in captured), value)


def _key_shard_capture_passes(
    warmup_lengths: Sequence[int], values: tuple[int, ...]
) -> list[tuple[int, int]]:
    """Capture passes ``(warmup_length, variant)`` for the key-shard graph variant.

    Single-value shapes keep every warm-up length. Two-value shapes ``(0, 1)`` omit the
    key-sharded pass on short warm-up lengths below ``_MIN_KEY_SHARD_KV_THRESHOLD`` (such as the
    short-sequence sparse pass at ``index_topk``), where runtime selection always picks ``0``.
    """
    if len(values) == 1:
        only = int(values[0])
        return [(int(length), only) for length in warmup_lengths]
    passes: list[tuple[int, int]] = []
    for length in warmup_lengths:
        length_i = int(length)
        if length_i < _MIN_KEY_SHARD_KV_THRESHOLD:
            passes.append((length_i, 0 if 0 in values else int(values[0])))
        else:
            for value in values:
                extent = length_i
                if value == 5:
                    extent = min(extent, _FP8_TP16_LOCAL_THREE_VECTOR_LIMIT)
                elif value == 2:
                    extent = min(extent, _FP8_TP16_LOCAL_TOPK_LIMIT)
                elif value == 3:
                    extent = min(extent, _FP8_TP16_SHARD_TOPK_LIMIT)
                elif value == 4:
                    extent = min(extent, _FP8_TP16_ONE_VECTOR_LIMIT)
                passes.append((extent, int(value)))
    return passes


def _kv_cache_max_seq_len(kv_cache_manager: Any) -> int:
    max_seq_len = getattr(kv_cache_manager, "max_seq_len", None)
    if max_seq_len is None:
        max_seq_len = (
            getattr(kv_cache_manager, "max_blocks_per_seq", 0) * KEY_SHARD_TOKENS_PER_BLOCK
        )
    return int(max_seq_len or 0)


def _fp8_verify8_shard_threshold(cache_capacity: int) -> int:
    """Upper end of the replicated FP8 selector's token-ordered range for one TP16 request."""
    if cache_capacity == 1_048_576:
        return _TP16_FP8_VERIFY8_KV_THRESHOLD
    return TP16_KEY_SHARD_KV_THRESHOLDS[1]


def supports_bounded_fp8_verify_graphs(manager: Any) -> bool:
    """Whether the configured cache reaches the 1M-token class after rounding to whole pages."""
    page_size = getattr(manager, "tokens_per_block", 0)
    return (
        page_size == KEY_SHARD_TOKENS_PER_BLOCK
        and _kv_cache_max_seq_len(manager) > 1_048_576 - page_size
    )


def resolve_key_shard_graph_variant(
    *,
    kv_cache_manager: Any,
    mapping: Any,
    sm_count_fn: Optional[Callable[[], int]] = None,
    allow_capture_passes: bool = True,
    separate_full_index_band: bool = False,
) -> Optional["GraphVariant"]:
    """Decode ``GraphVariant`` splitting TP8 / TP16 / TP32 ``B = 1..4`` graphs by KV length
    (0 = local, 1 = sharded, 2 = bounded local, 3 and 4 = bounded sharded, 5 = 96 Ki-token local).

    Supports FP4 and FP8 index-K caches. Under Attention-TP (``enable_attention_dp=False``,
    ``cp_size=1``), every TP rank schedules the identical batch and KV lengths, so every rank selects the
    same variant deterministically with zero extra host synchronization.
    """
    if not (key_shard_kv_variant_enabled() and key_shard_oneshot_enabled()):
        return None
    if (
        mapping is None
        or kv_cache_manager is None
        or getattr(mapping, "enable_attention_dp", False)
        or getattr(mapping, "cp_size", 1) != 1
        or getattr(mapping, "tp_size", 1) not in KEY_SHARD_KV_THRESHOLDS_BY_TP
        or getattr(kv_cache_manager, "tokens_per_block", None) != KEY_SHARD_TOKENS_PER_BLOCK
    ):
        return None
    kv_thresholds = KEY_SHARD_KV_THRESHOLDS_BY_TP[mapping.tp_size]
    max_seq_len = _kv_cache_max_seq_len(kv_cache_manager)
    if max_seq_len < LONG_CONTEXT_THRESHOLD:
        return None
    layout = key_shard_layout(mapping.tp_size, max_seq_len)
    if layout is None:
        return None

    use_fp4 = bool(getattr(kv_cache_manager, "use_fp4", False))
    max_next_n = MAX_NEXT_N if use_fp4 else _FP8_MAX_N_TILE // _K31_INDEX_N_HEADS
    tp16_fp8 = (
        not use_fp4
        and mapping.tp_size == 16
        and max_seq_len >= 1_048_576
        and ONESHOT_MAX_ROWS >= 8
        and not key_shard_oneshot_ordered()
        and key_shard_epilogue_push_enabled()
    )

    bounded_local = (
        not use_fp4
        and mapping.tp_size == 16
        and supports_bounded_fp8_verify_graphs(kv_cache_manager)
        and not key_shard_oneshot_ordered()
        and key_shard_epilogue_push_enabled()
    )

    # Scheduling can pad the cache past the configured model length. Use the actual
    # local producer geometry to select graphs that share its four-vector output order.
    bounded_shard = False
    if bounded_local:
        max_blocks = getattr(kv_cache_manager, "max_blocks_per_seq", 0) or -(
            -max_seq_len // KEY_SHARD_TOKENS_PER_BLOCK
        )
        local_blocks = -(-max_blocks // mapping.tp_size)
        local_width = -(-local_blocks // 4) * 4 * KEY_SHARD_TOKENS_PER_BLOCK
        bounded_shard = _regclus_push_tpl(8, local_width, 256, local_width, 16, 152, 103) == (
            _GVR_REGCLUS_BLK,
            4,
            8,
            256,
        )

    # The token-ordered merge requires the 152-SM producer geometry.
    ordered_crossover = (
        bounded_shard and ONESHOT_MAX_ROWS >= 8 and sm_count_fn is not None and sm_count_fn() == 152
    )

    three_vector_local = ordered_crossover and separate_full_index_band

    def _threshold(batch_size: int, draft_len: int) -> Optional[int]:
        if tp16_fp8 and batch_size == 1 and draft_len == 7:
            return _fp8_verify8_shard_threshold(max_seq_len)
        return kv_thresholds.get(batch_size)

    def _shape_supported(batch_size: int, draft_len: int) -> bool:
        next_n = int(draft_len) + 1
        return (
            batch_size > 0 and 0 < next_n <= max_next_n and batch_size * next_n <= layout.max_rows
        )

    def values(batch_size: int, draft_len: int) -> tuple[int, ...]:
        bs = int(batch_size)
        if not _shape_supported(bs, draft_len):
            return (0,)
        threshold = _threshold(bs, draft_len)
        if threshold is not None:
            if bounded_local and bs == 1 and draft_len == 7:
                if three_vector_local and threshold >= _TP16_FP8_VERIFY8_KV_THRESHOLD:
                    return (0, 1, 5, 3, 4)
                return (
                    (0, 1, 2, 3, 4)
                    if separate_full_index_band and bounded_shard
                    else (0, 1, 2, 3)
                    if bounded_shard
                    else (0, 1, 2)
                )
            return (0, 1) if max_seq_len >= threshold else (0,)
        return (1,) if bs >= layout.min_seqs else (0,)

    def of_step(batch_size: int, draft_len: int, kv_lens: list[int]) -> int:
        bs = int(batch_size)
        if not _shape_supported(bs, draft_len):
            return 0
        threshold = _threshold(bs, draft_len)
        if threshold is not None:
            if max_seq_len < threshold:
                return 0
            overlap_headroom = draft_len + 1
            # The same bounded sharded graph emits the local selector's ascending token order
            # below the original dispatch threshold. Keep a full verify window on each side of
            # the device switch so host/device overlap cannot change the order of a replay.
            three_vector_step = (
                three_vector_local
                and bs == 1
                and draft_len == 7
                and threshold >= _TP16_FP8_VERIFY8_KV_THRESHOLD
            )
            local_limit = (
                _FP8_TP16_LOCAL_THREE_VECTOR_LIMIT
                if three_vector_step
                else _FP8_TP16_LOCAL_TOPK_LIMIT
            )
            first_ordered = (
                local_limit - overlap_headroom + 1
                if three_vector_step
                else _FP8_TP16_ORDERED_SHARD_MIN
            )
            if (
                ordered_crossover
                and threshold >= _TP16_FP8_VERIFY8_KV_THRESHOLD
                and bs == 1
                and draft_len == 7
                and first_ordered <= max(kv_lens, default=0) < threshold - 2 * overlap_headroom
            ):
                return 3
            if (
                bounded_local
                and bs == 1
                and draft_len == 7
                # Leave room for full acceptance of the in-flight verify window.
                and 2048 < max(kv_lens, default=0) <= local_limit - overlap_headroom
            ):
                return 5 if three_vector_step else 2
            if (
                bounded_shard
                and bs == 1
                and draft_len == 7
                # Reserve worst-case overlap headroom (draft_len + 1) so full acceptance from an
                # in-flight predecessor cannot push rank 0 past its 16,384-key bounded shard clamp.
                and threshold
                <= max(kv_lens, default=0)
                <= _FP8_TP16_SHARD_TOPK_LIMIT - overlap_headroom
            ):
                return 3
            if (
                separate_full_index_band
                and bounded_shard
                and bs == 1
                and draft_len == 7
                and _FP8_TP16_SHARD_TOPK_LIMIT - overlap_headroom
                < max(kv_lens, default=0)
                <= _FP8_TP16_ONE_VECTOR_LIMIT - overlap_headroom
            ):
                return 4
            return 1 if max(kv_lens, default=0) >= threshold else 0
        return 1 if bs >= layout.min_seqs else 0

    from tensorrt_llm._torch.attention.backends.interface import GraphVariant

    return GraphVariant(
        name=KEY_SHARD_GRAPH_VARIANT,
        values=values,
        of_step=of_step,
        replayable=_replayable_key_shard_variant,
        capture_passes=_key_shard_capture_passes if allow_capture_passes else None,
    )


def _decode_graph_variant(metadata: Any) -> Optional[int]:
    fn = getattr(metadata, "decode_graph_variant", None)
    return None if fn is None else fn(KEY_SHARD_GRAPH_VARIANT)


def key_shard_layout(tp_size: int, max_seq_len: int = 0) -> Optional[KeyShardLayout]:
    """The split's layout at ``tp_size`` (``LAYOUTS``), or None for a TP size it does not serve.

    For long served contexts (``max_seq_len >= LONG_CONTEXT_THRESHOLD``), TP8 / TP16 lower
    ``min_seqs`` to ``LONG_CONTEXT_MIN_SEQS`` (or ``LONG_CONTEXT_MIN_SEQS_NO_ONESHOT`` when
    ``TRTLLM_K31_KEY_SHARD_ONESHOT=0``; host-static at init, CUDA-graph safe).
    """
    layout = LAYOUTS.get(tp_size)
    if layout is None:
        return None
    min_seqs_map = (
        LONG_CONTEXT_MIN_SEQS if key_shard_oneshot_enabled() else LONG_CONTEXT_MIN_SEQS_NO_ONESHOT
    )
    if max_seq_len >= LONG_CONTEXT_THRESHOLD and tp_size in min_seqs_map:
        return replace(layout, min_seqs=min_seqs_map[tp_size])
    return layout


def _merge_remaps(
    merge: KeyShardTopKMerge | KeyShardPrunedExchange,
    pool_remap: Optional[tuple],
    rows: int,
    next_n: int,
    fp4: bool,
) -> bool:
    """Can the exchange write the final KV pool rows for this decode graph?"""
    if (
        pool_remap is None
        or not isinstance(merge, KeyShardPrunedExchange)
        or not key_shard_oneshot_enabled()
    ):
        return False
    return rows <= ONESHOT_MAX_ROWS or (
        fp4
        and next_n == 6
        and 96 <= rows <= 288
        and merge.world == 32
        and merge.local_k == 256
        and bool(merge.mc)
    )


class KeyShardDecode:
    """One metadata's key-shard state: per-step views and the TP group's merge workspace.

    ``next_n`` is the step's verify width when the step is split, else 0 (``prepare``).
    """

    def __init__(self, metadata, mapping, layout: KeyShardLayout):
        world = mapping.tp_size
        self.world = world
        self.rank = mapping.tp_rank
        self.layout = layout
        self.top_k = metadata.num_sparse_topk
        self.use_fp4 = bool(getattr(metadata.kv_cache_manager, "use_fp4", False))
        self._index_n_heads = _K31_INDEX_N_HEADS
        max_seqs = metadata.max_num_sequences
        local_blocks = -(-metadata.kv_cache_manager.max_blocks_per_seq // world)
        local_blocks = -(-local_blocks // 4) * 4  # whole 256-key splits of the logits kernel
        self.max_local_len = local_blocks * KEY_SHARD_TOKENS_PER_BLOCK
        capture = metadata.is_cuda_graph
        buffers = metadata.cuda_graph_buffers

        def empty(shape, name):
            return metadata.get_empty(
                buffers, shape, cache_name=name, dtype=torch.int32, capture_graph=capture
            )

        self.block_table = empty([max_seqs, local_blocks], "k31_key_shard_block_table")
        self.ctx_lens = empty((max_seqs,), "k31_key_shard_ctx_lens")
        self.row_lens = empty((MAX_ROWS,), "k31_key_shard_row_lens")
        self.sched = empty((metadata.num_sms + 1, 2), "k31_key_shard_sched")
        self.local_topk = empty((MAX_ROWS, layout.local_k), "k31_key_shard_local_topk")
        # FP4 on Blackwell caps atom * num_heads <= 224 (atom <= 7 for 32 heads); wider verify
        # windows (e.g. next_n = 8) split in-kernel over staggered per-atom local lengths.
        self.atom_lens = empty((MAX_ROWS,), "k31_key_shard_atom_lens") if self.use_fp4 else None
        # The pruned exchange reads each sequence's key count on the device.
        self.kv_lens = empty((max_seqs,), "k31_key_shard_kv_lens") if layout.pruned else None
        if layout.pruned:
            self.merge = get_key_shard_pruned_exchange(
                mapping, MAX_ROWS, self.top_k, self.max_local_len, layout.local_k
            )
        else:
            self.merge = get_key_shard_merge(
                mapping, MAX_ROWS, self.top_k, self.max_local_len, layout.local_k
            )
        self.num_sms = metadata.num_sms
        self.bounded_selection = False
        self.ordered_threshold = _fp8_verify8_shard_threshold(
            _kv_cache_max_seq_len(metadata.kv_cache_manager)
        )
        self.next_n = 0
        self.num_next_n_atoms = 1
        self.atom: Optional[int] = None
        logger.info_once(
            f"Kimi K3.1 DSA indexer: key-sharded decode Top-K on (tp {world}, "
            f"{'fp4' if self.use_fp4 else 'fp8'} keys, local top-{layout.local_k}, "
            f">= {layout.min_seqs} sequences, <= {layout.max_rows} rows, "
            f"{'pruned' if layout.pruned else 'all-keys'} exchange)",
            key="k31_dsa_key_shard_on",
        )

    @staticmethod
    def create(metadata) -> Optional["KeyShardDecode"]:
        """The state for a perf-target metadata whose layout the split serves when it is on, else None."""
        mapping = getattr(metadata, "mapping", None)
        kv_cache_manager = getattr(metadata, "kv_cache_manager", None)
        if (
            mapping is None
            or kv_cache_manager is None
            or getattr(metadata, "is_cross", False)
            or mapping.enable_attention_dp
            or mapping.cp_size != 1
            or mapping.tp_size not in LAYOUTS
            or getattr(metadata, "_indexer_compress_ratio", 1) != 1
            or getattr(metadata, "_tokens_per_block", None) != KEY_SHARD_TOKENS_PER_BLOCK
        ):
            return None
        max_seq_len = _kv_cache_max_seq_len(kv_cache_manager)
        layout = key_shard_layout(mapping.tp_size, max_seq_len)
        if layout is None:
            return None
        return KeyShardDecode(metadata, mapping, layout)

    def should_use_key_shard(self, metadata) -> bool:
        """Whether this step takes the key-sharded decode Top-K path (host-only decision).

        When a decode ``GraphVariant`` pins ``k31_key_shard`` (0 = replicated, 1 = key-sharded),
        that value governs the choice (unlocking ``B = 1`` at long KV while keeping ``B = 1..4``
        replicated below their KV thresholds). Otherwise falls back to ``num_generations >= layout.min_seqs``.
        """
        num_gen = metadata.num_generations
        num_gen_tokens = metadata.num_tokens - metadata.num_ctx_tokens
        if (
            num_gen <= 0
            or metadata.num_contexts != 0
            or getattr(metadata, "is_ragged_verify", False)
            or num_gen_tokens <= 0
            or num_gen_tokens % num_gen
            or num_gen_tokens > self.layout.max_rows
        ):
            return False
        next_n = num_gen_tokens // num_gen
        if self.use_fp4:
            if next_n > MAX_NEXT_N:
                return False
        elif next_n * self._index_n_heads > _FP8_MAX_N_TILE:
            return False
        variant = _decode_graph_variant(metadata)
        if variant is not None:
            return variant in (1, 3, 4)
        return num_gen >= self.layout.min_seqs

    def prepare(
        self, metadata, gen_indexer_kv_lens: Optional[torch.Tensor], *, rows_ready: bool = False
    ) -> None:
        """The per-step local views for the generation rows (``gen_indexer_kv_lens``, None without any;
        graph-capturable); ``next_n`` = 0 when the step keeps the replicated path. Mixed context + generation steps
        keep it too."""
        self.next_n = 0
        self.num_next_n_atoms = 1
        self.atom = None
        self.bounded_selection = _decode_graph_variant(metadata) == 3
        if gen_indexer_kv_lens is None or not self.should_use_key_shard(metadata):
            return
        num_gen = metadata.num_generations
        num_gen_tokens = metadata.num_tokens - metadata.num_ctx_tokens
        next_n = num_gen_tokens // num_gen
        if not rows_ready:
            key_shard_prepare_rows(
                gen_indexer_kv_lens,
                metadata.indexer_k_cache_block_offsets[metadata.num_contexts : metadata.num_seqs],
                self.block_table,
                self.ctx_lens,
                self.row_lens,
                self.rank,
                self.world,
                next_n,
                self.kv_lens,
            )
        num_atoms = 1
        atom: Optional[int] = None
        if self.use_fp4:
            max_atom = _fp4_max_n_tile() // self._index_n_heads
            use_1pass = _fp4_fast_topk_enabled() and _supports_fp4_1pass(
                self._index_n_heads, 128, next_n, KEY_SHARD_TOKENS_PER_BLOCK
            )
            if next_n > max_atom and not use_1pass:
                num_atoms = -(-next_n // max_atom)
                atom = -(-next_n // num_atoms)
                offsets = _atom_ctx_offsets(next_n, num_atoms)
                num_atom_rows = num_gen * num_atoms
                atom_2d = self.atom_lens[:num_atom_rows].view(num_gen, num_atoms)
                ctx = self.ctx_lens[:num_gen]
                for i, off in enumerate(offsets):
                    if off:
                        torch.sub(ctx, off, out=atom_2d[:, i]).clamp_min_(0)
                    else:
                        atom_2d[:, i].copy_(ctx)
                paged_mqa_schedule(
                    self.atom_lens[:num_atom_rows].view(-1, 1), 64, self.num_sms, self.sched
                )
        if num_atoms == 1 and not rows_ready:
            paged_mqa_schedule(self.ctx_lens[:num_gen].view(-1, 1), 64, self.num_sms, self.sched)
        self.num_next_n_atoms = num_atoms
        self.atom = atom
        self.next_n = next_n

    def topk(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        weights: torch.Tensor,
        rows_out: torch.Tensor,
        num_generations: int,
        next_n: int,
        pool_remap: Optional[tuple],
        q_scale: Optional[torch.Tensor] = None,
    ) -> bool:
        """A layer's decode Top-K on a split step into ``rows_out`` [rows, K]: KV-pool rows (ordered) with
        ``pool_remap`` ``(block_table, block_size, stride_factor, layer_id)``, else the token indices (unordered).
        Returns False (nothing written) when this step keeps the replicated path."""
        if (
            self.next_n == 0
            or next_n != self.next_n
            or rows_out.shape[1] != self.top_k
            # FP8: 128B keys + 4B fp32 scale = 132B; FP4: 64B packed keys + 4B UE8M0 scale = 68B.
            or k_cache.shape[-1] != q.shape[-1] + 4
        ):
            return False
        if self.use_fp4:
            if (
                q_scale is None
                or q.shape[-1] != 64
                or q_scale.dtype != torch.int32
                or q_scale.shape != (num_generations, next_n, q.shape[-2])
                or not q_scale.is_contiguous()
            ):
                return False
            atom_width = self.atom or (next_n // self.num_next_n_atoms)
            use_1pass = (
                self.num_next_n_atoms == 1
                and _fp4_fast_topk_enabled()
                and _supports_fp4_1pass(q.shape[-2], q.shape[-1] * 2, next_n, k_cache.shape[1])
            )
            if atom_width * q.shape[-2] > _fp4_max_n_tile() and not use_1pass:
                return False
        elif q_scale is not None:
            return False
        rows = num_generations * next_n
        remap_in_merge = _merge_remaps(self.merge, pool_remap, rows, next_n, self.use_fp4)
        if remap_in_merge and rows > _ONESHOT_MAX_ROWS_DEFAULT and rows <= ONESHOT_MAX_ROWS:
            logger.info_once(
                f"Kimi K3.1 DSA key-shard: 1-shot merge + remap above {_ONESHOT_MAX_ROWS_DEFAULT} rows "
                f"(first: {rows} rows, bound {ONESHOT_MAX_ROWS}, {ENV_KEY_SHARD_ONESHOT_MAX_ROWS})",
                key="k31_key_shard_oneshot_rows",
            )
        k31_key_shard_topk(
            q.view(num_generations, next_n, *q.shape[-2:]),
            k_cache,
            weights,
            self.ctx_lens[:num_generations],
            self.block_table[:num_generations],
            self.sched,
            self.row_lens[:rows],
            self.local_topk[:rows],
            self.max_local_len,
            self.merge,
            rows_out,
            None if self.kv_lens is None else self.kv_lens[:num_generations],
            q_scale=q_scale,
            num_next_n_atoms=self.num_next_n_atoms,
            atom=self.atom,
            **({"pool_remap": pool_remap} if remap_in_merge else {}),
            **(
                {"bounded_selection": True, "ordered_threshold": self.ordered_threshold}
                if self.bounded_selection
                else {}
            ),
        )
        if pool_remap is not None and not remap_in_merge:
            dsa_topk_order_remap_into(rows_out, rows_out, None, *pool_remap, rows_per_req=next_n)
        return True


def _spec(batch, next_n, context_lens, world, **overrides) -> dict:
    spec = dict(
        batch=batch,
        next_n=next_n,
        context_lens=context_lens,
        world=world,
        local_k=LAYOUTS.get(world, LAYOUTS[16]).local_k,
        pruned=LAYOUTS.get(world, LAYOUTS[16]).pruned,
        topk=2048,
        data="real",
    )
    spec.update(overrides)
    return spec


class K31KeyShardTopk(OpWrapper):
    """One TP rank's key-sharded decode Top-K of the ``B * n`` verify rows (``n`` = ``q.shape[1]``).

    Scores the rank's index keys (``block_table`` = its compacted blocks, ``context_lens`` its local key counts,
    ``schedule_meta`` the logits schedule over them) into ``merge.local_logits``, takes each row's exact local
    Top-``merge.local_k`` over its ``row_lens`` local keys into ``local_topk`` and exchanges them with every rank:
    ``out`` [rows, K] gets row ``r``'s global Top-K token indices (largest score; ties at the K-th score to the
    smaller token index; all ``n_r`` tokens and then ``-1`` when ``n_r <= K``), in rank-major order from a
    ``KeyShardTopKMerge`` (every rank sends all its keys) and in no particular order from a
    ``KeyShardPrunedExchange``, which also needs ``kv_lens`` [B] (each sequence's key count). A collective: every
    rank of ``merge``'s group makes the same call.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="M2 TEP16: 12 sequences x 5 verify rows at 130-170k",
            spec=_spec(12, 5, (130_000, 170_000), 16),
        ),
        Cell(why="M2 TEP16: 24 sequences x 5 rows", spec=_spec(24, 5, (130_000, 170_000), 16)),
        Cell(
            why="TEP32: 6 sequences x 8 rows at 150-190k", spec=_spec(6, 8, (150_000, 190_000), 32)
        ),
        Cell(why="TEP8: 8 sequences x 5 rows", spec=_spec(8, 5, (100_000, 140_000), 8)),
        Cell(
            why="short sequences mixed in: rows with n_r <= K take every token",
            spec=_spec(12, 5, (500, 40_000), 16),
        ),
        Cell(
            why="threshold ties: integer-valued scores, the smaller token indices win the ties",
            spec=_spec(12, 5, (60_000, 80_000), 16, data="ties"),
        ),
        Cell(
            why="one rank holds most of the Top-K: the certificate fails and the row is re-selected exactly",
            spec=_spec(12, 5, (100_000, 120_000), 16, data="skewed"),
        ),
        Cell(
            why="c48 TEP16: 20 sequences x 5 rows at 110-130k (pruned exchange)",
            spec=_spec(20, 5, (110_000, 130_000), 16),
        ),
        Cell(
            why="TEP32: 16 sequences x 5 rows at 110-130k (pruned exchange)",
            spec=_spec(16, 5, (110_000, 130_000), 32),
        ),
        Cell(
            why="every score +-0 (zero queries): all keys tie, the smallest token indices win",
            spec=_spec(12, 5, (60_000, 80_000), 16, data="zeros"),
        ),
        Cell(
            why="every row at most K keys: [0, n) and -1 without an exchange",
            spec=_spec(12, 5, (500, 2_000), 16),
        ),
        Cell(
            why="TEP16 with the all-keys exchange (the TP8 path)",
            spec=_spec(12, 5, (100_000, 140_000), 16, pruned=False),
        ),
    )
    note = """
    ARCHS lists what was driven: sm_103 (GB300; the cells emulate the ranks on one GPU with plain buffers,
    ``pruned`` picks the exchange; the pruned exchange also ran on 4 to 32 real ranks over MNNVL) and
    sm_107 (VR200, the emulated cells).
    The attention-TP perf target calls it (``KeyShardDecode.topk``) in the DSA indexer's decode branch in
    place of the replicated logits + GVR Top-K on split steps, then orders and remaps the rows
    (``dsa_topk_order_remap``): bitwise the replicated path's rows, since the per-key logits come from the
    same kernel and the exchange selects the same set (exact). Every rank must make the same sequence of calls
    (call counters on the device pick the receive slots); the local scores live in the symmetric workspace and
    are overwritten by the next call, which the TP all-reduces between DSA layers order after every peer's merge.
    """

    def __call__(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        weights: torch.Tensor,
        context_lens: torch.Tensor,
        block_table: torch.Tensor,
        schedule_meta: torch.Tensor,
        row_lens: torch.Tensor,
        local_topk: torch.Tensor,
        max_local_len: int,
        merge: KeyShardTopKMerge | KeyShardPrunedExchange,
        out: torch.Tensor,
        kv_lens: Optional[torch.Tensor] = None,
        q_scale: Optional[torch.Tensor] = None,
        num_next_n_atoms: int = 1,
        atom: Optional[int] = None,
        pool_remap: Optional[tuple] = None,
        bounded_selection: bool = False,
        ordered_threshold: int = _TP16_FP8_VERIFY8_KV_THRESHOLD,
    ) -> torch.Tensor:
        rows = row_lens.shape[0]
        logits = merge.local_logits[:rows, :max_local_len]
        remap_in_merge = _merge_remaps(merge, pool_remap, rows, q.shape[1], q_scale is not None)
        # The compact rank-major receiver stages one independent row per CTA.
        # Only the eight-row verify can shorten the producer's key stripes.
        stage_fp8 = (
            q_scale is None
            and q.shape[2:] == (32, 128)
            and (
                (merge.world == 8 and q.shape[1] == 6 and q.shape[0] in (3, 4, 5))
                or (
                    merge.world == 16
                    and (q.shape[:2] == (1, 8) or (q.shape[1] == 6 and 5 <= q.shape[0] <= 8))
                )
            )
        )
        stage_winners = (
            remap_in_merge
            and k_cache.shape[1] == 64
            and logits.is_cuda
            and merge.world in (8, 16)
            and (
                (
                    q_scale is not None
                    and q.shape[2:] == (32, 64)
                    and (
                        (q.shape[1] == 6 and 6 <= rows <= 54 and (merge.world, rows) != (16, 36))
                        or (q.shape[1] == 8 and merge.world == 16 and rows in (8, 16, 24))
                    )
                )
                or stage_fp8
            )
            and merge.world * merge.local_k == 4096
            and bool(merge.mc)
            and not key_shard_oneshot_ordered()
            and _gvr_device_profile(logits.device.index) == (152, 103)
        )
        rank_tile = stage_winners and stage_fp8 and merge.world == 8 and rows in (24, 30)
        if q_scale is not None:
            if (
                num_next_n_atoms == 1
                and _fp4_fast_topk_enabled()
                and (
                    q.shape[1] * q.shape[2] > _fp4_max_n_tile()
                    or (
                        stage_winners
                        and q.shape[1] == 6
                        and 12 <= rows <= 30
                        and get_env_enable_pdl()
                    )
                )
                and _supports_fp4_1pass(q.shape[2], q.shape[3] * 2, q.shape[1], k_cache.shape[1])
            ):
                _k31_fp4_paged_mqa_logits_into(
                    q,
                    q_scale,
                    k_cache,
                    weights,
                    context_lens,
                    block_table,
                    schedule_meta,
                    max_local_len,
                    logits,
                    pdl=True,
                )
            else:
                _fp4_paged_mqa_logits_into(
                    q,
                    q_scale,
                    k_cache,
                    weights,
                    context_lens,
                    block_table,
                    schedule_meta,
                    max_local_len,
                    num_next_n_atoms,
                    atom,
                    logits,
                )
        else:
            cute_dsl_fp8_paged_mqa_logits_pdl(
                q,
                k_cache,
                weights,
                context_lens,
                block_table,
                schedule_meta,
                max_local_len,
                1,
                None,
                logits,
                release_for_key_shard=stage_winners,
                two_stage_kv=rank_tile,
            )
        separate_publish = remap_in_merge and rows > ONESHOT_MAX_ROWS
        regclus_tpl = (
            _can_use_regclus_push(logits, row_lens, local_topk, max_local_len, merge, kv_lens)
            if remap_in_merge and not separate_publish
            else None
        )
        order_stripes = (
            bounded_selection
            and regclus_tpl == (_GVR_REGCLUS_BLK, 4, 8, 256)
            and stage_winners
            and q_scale is None
            and merge.world == 16
            and merge.local_k == 256
            and q.shape == (1, 8, 32, 128)
        )
        if order_stripes:
            # A block-striped TP16 shard holds at most 16,384 keys at the upper edge of this graph.
            max_local_len = min(max_local_len, _FP8_TP16_SHARD_TOPK_LIMIT // 16)
            regclus_tpl = (_GVR_REGCLUS_BLK, 1, 4, merge.local_k)
        if regclus_tpl is not None:
            _run_regclus_push(
                regclus_tpl,
                logits,
                row_lens,
                max_local_len,
                merge,
                kv_lens,
                q.shape[1],
                order_stripes=order_stripes,
                adaptive=(
                    stage_winners
                    and q_scale is None
                    and q.shape == (1, 8, 32, 128)
                    and merge.world == 16
                    and regclus_tpl == (_GVR_REGCLUS_BLK, 4, 8, 256)
                ),
            )
            remap_bt, remap_block_size, remap_stride_factor, remap_layer_id = pool_remap
            merge.exchange_oneshot_remap(
                None,
                logits,
                kv_lens,
                q.shape[1],
                out,
                remap_bt,
                remap_block_size,
                remap_layer_id,
                remap_stride_factor,
                pre_pushed=True,
                ordered_before=ordered_threshold - q.shape[1] if order_stripes else 0,
                vote_on_arrival=order_stripes,
                rank_tile=stage_winners and stage_fp8 and merge.world == 16,
                stage_winners=stage_winners,
            )
            return out
        if _can_use_gvr_local_topk(logits, row_lens, local_topk, merge.local_k, max_local_len):
            gvr_topk_run_varlen(
                logits,
                row_lens,
                local_topk,
                next_n=1,
                compress_ratio=1,
                max_seq_len=max_local_len,
                score_pdl=rank_tile and get_env_enable_pdl(),
            )
        else:
            torch.ops.trtllm.cute_dsl_indexer_topk_decode(
                logits, row_lens, local_topk, merge.local_k, 1
            )
        if isinstance(merge, KeyShardPrunedExchange):
            if remap_in_merge:
                remap_bt, remap_block_size, remap_stride_factor, remap_layer_id = pool_remap
                if separate_publish:
                    merge.publish(local_topk, kv_lens, q.shape[1])
                merge.exchange_oneshot_remap(
                    None if separate_publish else local_topk,
                    logits,
                    kv_lens,
                    q.shape[1],
                    out,
                    remap_bt,
                    remap_block_size,
                    remap_layer_id,
                    remap_stride_factor,
                    stage_winners=stage_winners,
                    rank_tile=rank_tile,
                    **({"pre_pushed": True, "ordered": True} if separate_publish else {}),
                )
            else:
                merge.exchange(local_topk, kv_lens, q.shape[1], out)
        else:
            merge.pack(local_topk, row_lens)
            merge.merge(out)
        return out

    def reference(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        weights: torch.Tensor,
        context_lens: torch.Tensor,
        block_table: torch.Tensor,
        schedule_meta: torch.Tensor,
        row_lens: torch.Tensor,
        local_topk: torch.Tensor,
        max_local_len: int,
        merge: KeyShardTopKMerge | KeyShardPrunedExchange,
        out: torch.Tensor,
        kv_lens: Optional[torch.Tensor] = None,
        q_scale: Optional[torch.Tensor] = None,
        num_next_n_atoms: int = 1,
        atom: Optional[int] = None,
        pool_remap: Optional[tuple] = None,
        bounded_selection: bool = False,
        ordered_threshold: int = _TP16_FP8_VERIFY8_KV_THRESHOLD,
    ) -> torch.Tensor:
        """The collective exception: ``q`` .. ``schedule_meta`` / ``block_table`` are the GROUP's full-row inputs
        (``block_table`` the full table, ``context_lens`` the full key counts); ``row_lens``, ``local_topk``,
        ``max_local_len``, ``merge`` and ``kv_lens`` are ignored. Each row's stable descending sort of its causal
        prefix, first K token indices, ``-1`` padded (sorted ascending, and pool-remapped when ``pool_remap`` is
        given)."""
        batch, next_n, heads, dim = q.shape
        k = out.shape[1]
        page = k_cache.shape[1]
        rows = batch * next_n
        out.fill_(-1)
        kv = k_cache.reshape(k_cache.shape[0], -1)
        for b in range(batch):
            n = int(context_lens[b])
            pages = block_table[b, : -(-n // page)].long()
            blob = kv[pages]
            if q_scale is not None:
                keys_raw = blob[:, : page * dim].reshape(-1, dim)[:n]
                scales_raw = blob[:, page * dim :].contiguous().view(torch.int32).reshape(-1)[:n]
                keys = _dequant_mxfp4(keys_raw, scales_raw)
                scales = None
            else:
                keys = blob[:, : page * dim].reshape(-1, dim)[:n].view(torch.float8_e4m3fn).float()
                scales = blob[:, page * dim :].contiguous().view(torch.float32).reshape(-1)[:n]
            for t in range(next_n):
                r = b * next_n + t
                if q_scale is not None:
                    qt = _dequant_mxfp4(q[b, t], q_scale[b, t])
                    s = (torch.relu(qt @ keys.T) * weights[r].float()[:, None]).sum(0)
                else:
                    qt = q[b, t].float()
                    s = (torch.relu(qt @ keys.T) * weights[r].float()[:, None]).sum(0) * scales
                valid = n - next_n + t + 1
                if valid <= k:
                    out[r, :valid] = torch.arange(valid, dtype=torch.int32, device=out.device)
                    continue
                order = torch.sort(s[:valid], descending=True, stable=True).indices[:k]
                out[r] = order.sort().values.int()
        if pool_remap is not None:
            remap_bt, remap_bs, remap_stride, remap_layer = pool_remap
            tok = out[:rows].long()
            page_idx = tok.clamp_min(0) // remap_bs
            req = (torch.arange(rows, device=out.device) // next_n)[:, None].expand_as(tok)
            valid_page = page_idx < remap_bt.shape[1]
            base = remap_bt[req, page_idx.clamp(max=remap_bt.shape[1] - 1)].long()
            mapped = base * remap_stride + tok.clamp_min(0) % remap_bs + remap_layer * remap_bs
            valid = (tok >= 0) & valid_page & (base >= 0)
            out[:rows].copy_(torch.where(valid, mapped, torch.full_like(mapped, -1)).int())
        return out[:rows]

    def is_valid(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        weights: torch.Tensor,
        context_lens: torch.Tensor,
        block_table: torch.Tensor,
        schedule_meta: torch.Tensor,
        row_lens: torch.Tensor,
        local_topk: torch.Tensor,
        max_local_len: int,
        merge: KeyShardTopKMerge | KeyShardPrunedExchange,
        out: torch.Tensor,
        kv_lens: Optional[torch.Tensor] = None,
        q_scale: Optional[torch.Tensor] = None,
        num_next_n_atoms: int = 1,
        atom: Optional[int] = None,
        pool_remap: Optional[tuple] = None,
        bounded_selection: bool = False,
        ordered_threshold: int = _TP16_FP8_VERIFY8_KV_THRESHOLD,
    ) -> None:
        rows = q.shape[0] * q.shape[1]
        assert row_lens.shape[0] == rows and out.shape[0] == rows and local_topk.shape[0] == rows
        assert local_topk.shape[1] == merge.local_k and local_topk.is_contiguous()
        assert out.shape[1] == merge.top_k and out.stride(1) == 1
        assert rows <= merge.rows_max and max_local_len <= merge.local_width
        assert k_cache.shape[1] == KEY_SHARD_TOKENS_PER_BLOCK, "64-token index-key pages"
        assert k_cache.shape[-1] == q.shape[-1] + 4, "index-key page width must match q + 4B scale"
        if q_scale is not None:
            assert q.shape[-1] == 64, "FP4 packed index keys have 64 bytes per 128-dim head"
            assert q_scale.shape == q.shape[:3] and q_scale.dtype == torch.int32
            assert q_scale.is_contiguous()
        if isinstance(merge, KeyShardPrunedExchange):
            assert kv_lens is not None and kv_lens.dtype == torch.int32
            assert kv_lens.shape[0] == q.shape[0], "one key count per sequence"
        if pool_remap is not None:
            remap_bt, remap_bs, _, _ = pool_remap
            assert remap_bt.dtype == torch.int32 and remap_bt.dim() == 2 and remap_bt.stride(1) == 1
            assert remap_bt.shape[0] >= q.shape[0]
            assert remap_bs > 0 and (remap_bs & (remap_bs - 1)) == 0


k31_key_shard_topk = K31KeyShardTopk()

__all__ = [
    "ENV_KEY_SHARD_EPILOGUE_PUSH",
    "ENV_KEY_SHARD_KV_VARIANT",
    "ENV_KEY_SHARD_ONESHOT",
    "ENV_KEY_SHARD_ONESHOT_ORDERED",
    "KEY_SHARD_GRAPH_VARIANT",
    "KEY_SHARD_KV_THRESHOLDS_BY_TP",
    "KeyShardDecode",
    "KeyShardLayout",
    "K31KeyShardTopk",
    "KeyShardPrunedExchange",
    "LAYOUTS",
    "LONG_CONTEXT_MIN_SEQS",
    "LONG_CONTEXT_MIN_SEQS_NO_ONESHOT",
    "LONG_CONTEXT_THRESHOLD",
    "MAX_ROWS",
    "ONESHOT_MAX_ROWS",
    "TP8_KEY_SHARD_KV_THRESHOLDS",
    "TP16_KEY_SHARD_KV_THRESHOLDS",
    "TP32_KEY_SHARD_KV_THRESHOLDS",
    "k31_key_shard_topk",
    "key_shard_epilogue_push_enabled",
    "key_shard_kv_variant_enabled",
    "key_shard_layout",
    "key_shard_local_count",
    "key_shard_oneshot_enabled",
    "key_shard_oneshot_ordered",
    "resolve_key_shard_graph_variant",
]
