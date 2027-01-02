# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in FP8 decode for DeepSeek Sparse Attention on SM100 and SM103.

The scan maps short rows directly. For longer rows it estimates a gate from
sampled scores and emits global KV pool indices and counts. Sparse MLA consumes
these lists without sorting or remapping. Shared layers reuse their selector's
lists with a layer-specific offset into the same KV pool.
"""

from __future__ import annotations

import dataclasses
import functools
import os
import weakref
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import torch

from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.mla import MLA
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDAGraphRunner

    from .backend import DSATrtllmAttention
    from .cache_manager import DSACacheManager, DSACacheManagerV2
    from .indexer import Indexer
    from .metadata import DSAtrtllmAttentionMetadata

FLOODGATE_ENV = "TRTLLM_FLOODGATE"

DEFAULT_STRIDE = 8
DEFAULT_Z = 0.5
WIDE_SCAN_TOKENS_32 = 400_000
WIDE_SCAN_TOKENS_64 = 200_000
OVERLAP_Q4_MIN_ROWS = 128
EXTERNAL_Q4_MIN_ROWS = 256


@dataclasses.dataclass
class _ScratchRing:
    lists: torch.Tensor
    states: torch.Tensor
    rows: int
    next_index: int = 0


@dataclasses.dataclass(eq=False)
class _LayerStack:
    eager: dict[tuple, _Workspace] = dataclasses.field(default_factory=dict)
    graph: weakref.WeakKeyDictionary[object, _Workspace] = dataclasses.field(
        default_factory=weakref.WeakKeyDictionary
    )
    last_layer: int = -1
    selectors: int = 0
    followers: dict[int, list[MLA]] = dataclasses.field(default_factory=dict)
    buffers: dict[tuple, _ScratchRing] = dataclasses.field(default_factory=dict)


# The MLAs own the stack. A new model or draft stack can reuse the same mapping.
_stacks: weakref.WeakValueDictionary[int, _LayerStack] = weakref.WeakValueDictionary()


def _step_state(md: DSAtrtllmAttentionMetadata) -> SimpleNamespace:
    st = getattr(md, "_floodgate_step", None)
    if st is None:
        st = SimpleNamespace(row_lens=None, scan_plan_cache={}, selection=None, total_keys=None)
        md._floodgate_step = st
    return st


@dataclasses.dataclass
class FloodgateSelection:
    """Global row IDs and state shared by the FP8 scan and sparse MLA.

    Column zero of the INT32 state counts reservations, including clipped IDs.
    Readers clamp to the list capacity. Paired rows share a flagged union
    across two contiguous rows and store the reservation count on the even row.
    """

    topk_indices_global: torch.Tensor
    k_cap: int
    states: torch.Tensor
    rows: int
    rows_per_request: int
    pair_rows: bool
    att_scan_rows: int
    topk: int
    block_scale: int
    block_offset: int
    kv_lens: torch.Tensor
    attends: int = 0


def _backend(mla: MLA) -> DSATrtllmAttention:
    return cast("DSATrtllmAttention", mla.mqa)


def _manager(md: DSAtrtllmAttentionMetadata) -> DSACacheManager | DSACacheManagerV2:
    return cast("DSACacheManager | DSACacheManagerV2", md.kv_cache_manager)


def enabled() -> bool:
    """Return whether the process opted into Floodgate decode."""
    return os.environ.get(FLOODGATE_ENV, "0") == "1"


@dataclasses.dataclass
class _Workspace:
    scores: torch.Tensor | None = None
    reader: torch.Tensor | None = None

    def missing_bytes(self, scores: int, reader: int) -> int:
        return sum(
            size
            for buf, size in ((self.scores, scores), (self.reader, reader))
            if buf is None or buf.nbytes < size
        )

    def allocate(self, scores: int, reader: int, device: torch.device) -> None:
        # CUDA allocations meet both the 16-byte score and 32-byte reader alignments.
        if scores and (self.scores is None or self.scores.nbytes < scores):
            self.scores = torch.empty(scores // 2, device=device, dtype=torch.float16)
        if reader and (self.reader is None or self.reader.nbytes < reader):
            self.reader = torch.empty(reader, device=device, dtype=torch.uint8)


def _workspace(mla: MLA, md: DSAtrtllmAttentionMetadata, device: torch.device) -> _Workspace | None:
    owner = getattr(mla, "_floodgate_owner", None)
    stack = owner() if owner is not None else None
    if stack is None or device.type != "cuda":
        return None
    if getattr(md, "is_cuda_graph", False):
        # Only a runner's serial graphs share an owner. Independent captures use local storage.
        pool = getattr(md, "forward_scratch_buffers", None)
        return stack.graph.get(pool) if pool is not None else None
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            return None
        return stack.eager.get((device, torch.cuda.current_stream(device).cuda_stream))


def _eligible_groups(model_config: ModelConfig) -> dict[_LayerStack, list[MLA]]:
    groups: dict[_LayerStack, list[MLA]] = {}
    for ref in getattr(model_config, "extra_attrs", {}).get("mla_layers", {}).values():
        mla = ref()
        if mla is None or not hasattr(mla, "_floodgate_selector"):
            continue
        stack, index = mla._floodgate_selector
        indexer = _backend(mla).indexer
        if indexer is None or not _indexer_supported(indexer):
            continue
        weight = getattr(mla, "k_b_proj_trans", None)
        if weight is None or not _target_applies(weight.device):
            continue
        if all(
            layer.num_heads_tp_cp == mla.num_heads_tp_cp and _layer_applies(layer, weight.device)
            for layer in (mla, *stack.followers.get(index, ()))
        ):
            groups.setdefault(stack, []).append(mla)
    return groups


def _graph_shapes(runner: CUDAGraphRunner, width: int, max_batch: int) -> set[tuple[int, int]]:
    """Return padded request counts and verification widths for uniform decode keys."""
    shapes = set()
    for batch in runner.supported_batch_sizes:
        if batch > max_batch:
            continue
        if runner.dynamic_draft_len_mapping is not None:
            shapes.add((batch, runner.dynamic_draft_len_mapping[batch] + 1))
        else:
            shapes.add((batch, width))
            if width > 1 and getattr(runner.spec_config, "max_concurrency", None) is not None:
                shapes.add((batch, 1))
    return shapes


def workspace_bytes(
    model_config: ModelConfig,
    *,
    max_batch_size: int,
    max_num_tokens: int,
    max_seq_len: int,
    enable_cuda_graph: bool,
    tokens_per_block: int = 64,
    enable_kv_cache_offload: bool = False,
    execution_stream: torch.cuda.Stream | None = None,
    graph_runner: CUDAGraphRunner | None = None,
    allocate: bool = False,
    final_max_seq_len: int | None = None,
) -> int:
    """Allocate persistent slabs before profiling or price storage outside the KV baseline."""
    if (
        tokens_per_block not in (32, 64)
        or enable_kv_cache_offload
        or min(max_batch_size, max_num_tokens) <= 0
    ):
        return 0
    groups = _eligible_groups(model_config)
    if not groups:
        return 0

    from tensorrt_llm._torch.attention.kernels.blackwell.floodgate.scan_fp8 import (
        PLAN_WORDS,
        SCORE_ROW_PADDING,
        STATE_WORDS,
        FloodgateScanRunner,
        _direct_limit,
    )
    from tensorrt_llm._torch.attention.kernels.blackwell.sparse_mla.varlen_decode_fp8 import (
        VarlenSparseMlaDecodeRunner,
    )
    from tensorrt_llm._torch.modules.multi_stream_utils import do_multi_stream

    spec = model_config.spec_config
    width = spec.tokens_per_gen_step if spec is not None else 1
    rows = min(max_num_tokens, max_batch_size * width)
    q4 = min(max_batch_size, max_num_tokens // 4) if width >= 4 else 0
    schedule = getattr(spec, "draft_len_schedule", None)
    if schedule and spec is not None and spec.spec_dec_mode.support_dynamic_draft_len():
        from tensorrt_llm._torch.speculative.utils import get_draft_len_for_batch_size

        q4 = max(
            (
                b
                for b in range(1, q4 + 1)
                if get_draft_len_for_batch_size(schedule, b, width - 1) == 3
            ),
            default=0,
        )
    length = max(max_seq_len, model_config.max_seq_len or 0)
    alignment = 4 * tokens_per_block
    columns = (length + 2 * width + alignment - 1) // alignment * alignment
    sliced = (length + tokens_per_block - 1) // tokens_per_block * tokens_per_block
    score_stride = (columns + SCORE_ROW_PADDING) * 2
    graph_shapes = set()
    if enable_cuda_graph and graph_runner is not None:
        graph_shapes = _graph_shapes(graph_runner, width, max_batch_size)
    graph_rows = rows
    if spec is None and len(graph_shapes) == 1:
        graph_rows = next(iter(graph_shapes))[0]
    dedicated = os.environ.get("TRTLLM_GEMM_ALLREDUCE_FUSION_ENABLED", "0") == "1"
    capture_stream = getattr(graph_runner, "_capture_stream", None)
    graph_pool = getattr(graph_runner, "forward_scratch_buffers", None)
    reserve = 0
    plans = set()
    graph_lists = max_clusters = 0
    eager_external = graph_external = 0
    for stack, layers in groups.items():
        device = layers[0].k_b_proj_trans.device
        stream = (
            execution_stream if execution_stream is not None else torch.cuda.current_stream(device)
        )
        serve = stream.cuda_stream
        warmup = getattr(capture_stream, "cuda_stream", None) if dedicated else serve
        clusters = FloodgateScanRunner.cta_pairs(device)
        max_clusters = max(max_clusters, clusters)
        rings = set()
        reader = scores = 0

        def price_ring(live: int, owner: int | None, cap: int, inline: bool) -> None:
            nonlocal reserve
            bucket = 1 << (live - 1).bit_length()
            rotate = inline and stack.selectors > 1
            key = (device, owner, bucket, cap, rotate)
            if key in rings or (owner is not None and key in stack.buffers):
                return
            rings.add(key)
            slots = 2 + stack.selectors % 2 if rotate else 1
            reserve += bucket * (cap + slots * STATE_WORDS) * 4

        for mla in layers:
            indexer = _backend(mla).indexer
            assert indexer is not None
            heads, ih, topk = mla.num_heads_tp_cp, indexer.n_heads, indexer.index_topk
            cap = _list_capacity(length, topk)
            final_cap = _list_capacity(final_max_seq_len or length, topk)
            plans.add((topk, ih))
            reader = max(
                reader,
                VarlenSparseMlaDecodeRunner.workspace_bound(
                    rows, width, heads, cap, topk, clusters
                ),
            )
            graph_lists = max(graph_lists, rows * cap * 4)
            if (
                enable_cuda_graph
                or spec is not None
                or not length
                or sliced > _direct_limit(topk, DEFAULT_STRIDE, DEFAULT_Z, final_cap, False)
            ):
                scores = rows * score_stride
            for power in range((rows - 1).bit_length() + 1):
                price_ring(1 << power, serve, final_cap, True)

            # Q4 rescaling tests the live rows before rounding the ring capacity.
            aux = getattr(mla, "aux_stream", None) is not None
            if ih in (32, 64):
                history = WIDE_SCAN_TOKENS_32 if ih == 32 else WIDE_SCAN_TOKENS_64
                minimum = (
                    OVERLAP_Q4_MIN_ROWS
                    if ih == 64 and aux and do_multi_stream()
                    else EXTERNAL_Q4_MIN_ROWS
                )
                if q4 * length >= history and q4 * 4 >= minimum:
                    eager_external = max(eager_external, _external_bytes(q4 * 4, ih, heads))
                    for power in range((minimum - 1).bit_length(), (4 * q4 - 1).bit_length() + 1):
                        live = min(4 * q4, 1 << power)
                        if live // 4 * length >= history:
                            price_ring(live, serve, final_cap, False)
            for batch, n in graph_shapes:
                live = batch * n
                external = n == 4 and ih in (32, 64)
                # At the overlap threshold, noncontiguous inputs can still use inline rescaling.
                if not external or live < EXTERNAL_Q4_MIN_ROWS:
                    price_ring(live, warmup, final_cap, True)
                minimum = OVERLAP_Q4_MIN_ROWS if ih == 64 and aux else EXTERNAL_Q4_MIN_ROWS
                if external and live >= minimum:
                    price_ring(live, warmup, final_cap, False)
                    graph_external = max(graph_external, _external_bytes(live, ih, heads))

        eager = (
            stack.eager.setdefault((device, serve), _Workspace())
            if allocate
            else stack.eager.get((device, serve), _Workspace())
        )
        if allocate:
            eager.allocate(scores, reader, device)
        reserve += eager.missing_bytes(scores, reader)
        if enable_cuda_graph:
            graph = _Workspace()
            if graph_pool is not None:
                graph = (
                    stack.graph.setdefault(graph_pool, graph)
                    if allocate
                    else stack.graph.get(graph_pool, graph)
                )
            if allocate and graph_pool is not None:
                graph.allocate(graph_rows * score_stride, reader, device)
            reserve += graph.missing_bytes(graph_rows * score_stride, reader)

    # Cached plans and the last two selections can survive until the next selector publishes.
    transient = max_clusters * PLAN_WORDS * 4 * len(plans) + (rows * 4 if width > 1 else 0) + 16
    reserve += transient + max(eager_external, graph_external)
    if enable_cuda_graph:
        selections = min(2, sum(map(len, groups.values())))
        reserve += transient + graph_external + selections * (graph_lists + rows * STATE_WORDS * 4)
    return reserve


def _external_bytes(rows: int, index_heads: int, heads: int) -> int:
    """Include the serial PDL query only when non-overlap rescaling can run."""
    fused = rows * heads * 576 * 2 if rows >= EXTERNAL_Q4_MIN_ROWS else 0
    return rows * index_heads * (128 + 2) + fused


def _layer_index(mla: MLA) -> int | None:
    layer = getattr(mla, "layer_idx", None)
    if layer is None:
        layer = getattr(getattr(mla.mqa, "indexer", None), "layer_idx", None)
    return layer


def _is_mtp_draft_layer(mla: MLA) -> bool:
    target_layers = getattr(mla, "num_hidden_layers", None)
    layer = _layer_index(mla)
    return target_layers is not None and layer is not None and layer >= target_layers


def register_layer(mla: MLA) -> None:
    """Group target selectors and their shared layers in model construction order."""
    if not enabled():
        return
    if (
        getattr(mla, "mqa", None) is None
        or hasattr(mla, "_floodgate_selector")
        or _is_mtp_draft_layer(mla)
    ):
        return
    layer = _layer_index(mla)
    key = id(getattr(mla, "pp_mapping", None))
    stack = _stacks.get(key)
    if getattr(mla.mqa, "indexer", None) is None:
        if stack is not None and layer is not None and layer > stack.last_layer:
            stack.followers.setdefault(stack.selectors - 1, []).append(mla)
            mla._floodgate_owner = weakref.ref(stack)
            mla._floodgate_enabled = True
            stack.last_layer = layer
        return
    if stack is None or (layer is not None and layer <= stack.last_layer):
        stack = _LayerStack()
        _stacks[key] = stack
    if layer is not None:
        stack.last_layer = layer
    mla._floodgate_enabled = True
    mla._floodgate_owner = weakref.ref(stack)
    mla._floodgate_selector = (stack, stack.selectors)
    stack.selectors += 1


def _list_cap(manager: DSACacheManager | DSACacheManagerV2, topk: int) -> int:
    return _list_capacity(manager.max_seq_len, topk)


def _list_capacity(length: int, topk: int) -> int:
    cap = min(max(4 * topk, 8192), length)
    return (cap + 127) // 128 * 128


def _pdl() -> bool:
    return os.environ.get("TRTLLM_ENABLE_PDL", "1") == "1"


def _wide_scan(md: DSAtrtllmAttentionMetadata, rows_per_request: int, index_heads: int) -> bool:
    if rows_per_request != 4 or 4 * index_heads > 256:
        return False
    if getattr(md, "is_cuda_graph", False):
        return md.num_generations >= (16 if index_heads <= 32 else 8)
    thresh = WIDE_SCAN_TOKENS_32 if index_heads <= 32 else WIDE_SCAN_TOKENS_64
    lens = getattr(md, "kv_lens_runtime", None)
    if lens is None or lens.device.type != "cpu":
        return False
    st = _step_state(md)
    if st.total_keys is None:
        st.total_keys = int(lens[md.num_contexts : md.num_seqs].sum())
    return st.total_keys >= thresh


_SKIP_STEP_FLAGS = (
    "in_mtp_draft_loop",
    "has_mixed_precision_high_rows",
    "is_spec_dec_tree",
    "is_spec_dec_dynamic_tree",
    "is_ragged_verify",
    "skip_indexer_for_gen_reqs",
    "sparse_offload_state",
)


@functools.cache
def _kernel_target() -> str:
    from cutlass.cutlass_dsl import BaseDSL

    return BaseDSL._get_dsl().get_arch_enum().name


def _projection_applies(mla: MLA, device: torch.device) -> bool:
    from tensorrt_llm._utils import get_sm_version, is_sm_100f

    for name in ("k_b_proj_trans", "v_b_proj"):
        weight = getattr(mla, name, None)
        if weight is None or weight.device != device:
            return False
        if weight.dtype == torch.bfloat16:
            specialized = mla.use_cute_dsl_bf16_bmm and is_sm_100f(get_sm_version())
        elif weight.dtype == torch.float8_e4m3fn and is_sm_100f(get_sm_version()):
            specialized = mla.use_cute_dsl_blockscaling_bmm
            operand = getattr(mla, name + ("_scale" if specialized else "_dequant"), None)
            dtype = torch.float32 if specialized else torch.bfloat16
            if operand is None or operand.device != device or operand.dtype != dtype:
                return False
        else:
            return False
        if specialized:
            # MLA dispatches the projection by ordinal zero, independently of K1 and K2.
            from tensorrt_llm._torch.cute_dsl_utils import cute_dsl_target_matches

            if get_sm_version() not in (100, 103) or not cute_dsl_target_matches(
                torch.cuda.get_device_capability(device)
            ):
                return False
    return True


def _layer_applies(mla: MLA, device: torch.device) -> bool:
    mqa = _backend(mla)
    manager = getattr(mqa, "_fmha_manager", None)
    if (
        _is_mtp_draft_layer(mla)
        or not getattr(mqa, "has_fp8_kv_cache", False)
        or mla.kv_cache_dtype == "fp8_ds_mla"
        or getattr(mla, "apply_rotary_emb", False)
        or getattr(getattr(mla, "mapping", None), "cp_size", 1) != 1
        or (manager is not None and manager.has_absolute_fmha_pin)
    ):
        return False
    if mla.num_heads_tp_cp not in range(16, 129, 16) or (
        mla.kv_lora_rank,
        mla.qk_rope_head_dim,
    ) != (512, 64):
        return False
    return _projection_applies(mla, device)


def _step_applies(mla: MLA, md: DSAtrtllmAttentionMetadata, q: torch.Tensor) -> bool:
    if not _layer_applies(mla, q.device):
        return False
    rows = q.shape[0]
    maximum = getattr(md, "max_gen_seq_len", None)
    return (
        md.num_generations > 0
        and rows > 0
        and rows % md.num_generations == 0
        and (maximum is None or rows == md.num_generations * maximum)
        and _manager(md).tokens_per_block in (32, 64)
        and not any(getattr(md, flag, False) for flag in _SKIP_STEP_FLAGS)
    )


def _device_applies(q: torch.Tensor) -> bool:
    return q.is_cuda and q.dtype == torch.bfloat16 and _target_applies(q.device)


def _target_applies(device: torch.device) -> bool:
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

    if not IS_CUTLASS_DSL_AVAILABLE or device.type != "cuda":
        return False
    major, minor = torch.cuda.get_device_capability(device)
    return (major, minor) in ((10, 0), (10, 3)) and _kernel_target() in (
        f"sm_{major}{minor}a",
        f"sm_{major}{minor}f",
    )


def _indexer_supported(indexer: Indexer) -> bool:
    from tensorrt_llm._torch.modules.top_k import TopKImplementation

    top_k = indexer.top_k
    heads = indexer.n_heads
    return (
        not indexer.use_fp4
        and indexer.compress_ratio == 1
        and indexer.head_dim == 128
        and 4 <= heads <= 128
        and not heads & (heads - 1)
        and not top_k.needs_gvr_prior
        and not (
            top_k.decode_implementation == TopKImplementation.CUTE_DSL_GVR
            and top_k.gvr_self_sampling
            and top_k.gvr_deterministic
        )
    )


def _indexer_applies(indexer: Indexer, md: DSAtrtllmAttentionMetadata, n: int) -> bool:
    if (
        os.environ.get("FORCE_DETERMINISTIC") == "1"
        or os.environ.get("FORCE_ATTENTION_KERNEL_DETERMINISTIC") == "1"
        or not _indexer_supported(indexer)
    ):
        return False
    heads = indexer.n_heads
    from tensorrt_llm._torch.attention.kernels.blackwell.floodgate.scan_fp8 import (
        FloodgateScanRunner,
    )

    scan_rows = n if _wide_scan(md, n, heads) else 0
    group = FloodgateScanRunner.scan_query_rows(n, scan_rows, DEFAULT_STRIDE)
    cols = group * heads
    return group <= 32 and cols <= 256 and cols % 16 == 0


def _followers_apply(mla: MLA, md: DSAtrtllmAttentionMetadata, q: torch.Tensor) -> bool:
    # A shared layer cannot fall back to stock top-k after its selector has skipped it.
    stack, index = mla._floodgate_selector
    manager = _manager(md)
    params = manager.get_primary_pool_page_index_params(_backend(mla).get_local_layer_idx(md))
    if params is None:
        return False
    scale, offset = params
    for follower in stack.followers.get(index, ()):
        if follower.num_heads_tp_cp != mla.num_heads_tp_cp or not _step_applies(follower, md, q):
            return False
        other = manager.get_primary_pool_page_index_params(
            _backend(follower).get_local_layer_idx(md)
        )
        if other is None or other[0] != scale or other[1] < offset:
            return False
    return True


def applies(
    mla: MLA,
    attn_metadata: DSAtrtllmAttentionMetadata,
    q: torch.Tensor,
    indexer_intermediates: list[torch.Tensor] | None = None,
) -> bool:
    """Whether ``mla`` runs this decode step via Floodgate."""
    if not getattr(mla, "_floodgate_enabled", False):
        return False
    md = attn_metadata
    indexer = getattr(mla.mqa, "indexer", None)
    st = getattr(md, "_floodgate_step", None)
    if _is_mtp_draft_layer(mla) or getattr(md, "in_mtp_draft_loop", False):
        if indexer is not None and st is not None:
            st.selection = None
        return False
    if indexer is None:
        return st is not None and st.selection is not None and _step_applies(mla, md, q)
    ok = (
        indexer_intermediates is not None
        and md.kv_cache_manager is not None
        and _device_applies(q)
        and _step_applies(mla, md, q)
        and _indexer_applies(indexer, md, q.shape[0] // md.num_generations)
        and _followers_apply(mla, md, q)
    )
    if not ok:
        if st is not None:
            st.selection = None
        logger.debug(
            "Using stock DSA. Floodgate requires compatible projections, cache, selector and uniform rows."
        )
    return ok


def _state_slot(index: int, count: int) -> int:
    """Break the alternating pattern at the last selector of an odd-length cycle."""
    return 2 if count % 2 and index == count - 1 else index % 2


def _scratch_ring(
    mla: MLA, rows: int, device: torch.device, cap: int, *, inline_rescale: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, _ScratchRing | None]:
    """Return static list, active and retired state pointers for eager and graph execution."""
    from tensorrt_llm._torch.attention.kernels.blackwell.floodgate.scan_fp8 import STATE_WORDS

    selector = getattr(mla, "_floodgate_selector", None)
    if selector is None:
        # A direct runner call without model registration has no guaranteed successor.
        selector = (_LayerStack(selectors=1), 0)
        mla._floodgate_selector = selector
    stack, index = selector
    count = stack.selectors
    assert 0 <= index < count
    rotate = inline_rescale and count > 1
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        # A graph may replay after an interrupted eager step. Its initial state
        # must be cleared by a graph node, independent of Python ring rotation.
        lists = torch.empty((rows, cap), dtype=torch.int32, device=device)
        return lists, lists.new_empty((rows, STATE_WORDS)), None, None

    stream = torch.cuda.current_stream(device).cuda_stream if device.type == "cuda" else None
    capacity = 1 << (rows - 1).bit_length()
    key = (device, stream, capacity, cap, rotate)
    ring = stack.buffers.get(key)
    if ring is None:
        lists = torch.empty((capacity, cap), dtype=torch.int32, device=device)
        states = lists.new_empty((2 + count % 2 if rotate else 1, capacity, STATE_WORDS))
        if rotate:
            states.zero_()
        ring = _ScratchRing(lists, states, rows)
        stack.buffers[key] = ring
    lists = ring.lists[:rows]
    if not rotate:
        return lists, ring.states[0, :rows], None, None
    if index != ring.next_index or rows != ring.rows:
        # Recover after a partial forward or a change within the capacity bucket.
        ring.states.zero_()
        ring.rows = rows
    # A failed submission leaves the ring invalid until the next acquisition clears it.
    ring.next_index = -1
    active = _state_slot(index, count)
    retired = _state_slot((index - 1) % count, count)
    return lists, ring.states[active, :rows], ring.states[retired, :rows], ring


def _scan_plan_cache(md: DSAtrtllmAttentionMetadata) -> dict:
    return _step_state(md).scan_plan_cache


def _index_block_table(md: DSAtrtllmAttentionMetadata) -> torch.Tensor:
    return md.indexer_k_cache_block_offsets[md.num_contexts : md.num_contexts + md.num_generations]


def run_scan_only(
    mla: MLA,
    md: DSAtrtllmAttentionMetadata,
    q: torch.Tensor,
    pool: torch.Tensor,
    idx_q: torch.Tensor,
    idx_w: torch.Tensor,
    idx_kv: torch.Tensor,
    idx_bt: torch.Tensor,
    kv_lens: torch.Tensor,
    out: torch.Tensor,
    lists: torch.Tensor,
    states: torch.Tensor,
    *,
    rows: int,
    n: int,
    topk: int,
    stride: int,
    z: float,
    scan_rows: int,
    pair_rows: bool,
    scan_plan_cache: dict | None,
    block_scale: int,
    block_offset: int,
    max_len: int,
    inline_rescale: bool = False,
    clear_states: torch.Tensor | None = None,
    request_lens: torch.Tensor | None = None,
) -> FloodgateSelection:
    """Score keys, estimate the sampled threshold and emit global KV pool indices."""
    from tensorrt_llm._torch.attention.kernels.blackwell.floodgate.scan_fp8 import (
        FloodgateScanRunner,
    )

    # A paired union spans two physical rows. Ties can admit the whole prefix.
    pair_rows = pair_rows and max_len <= 2 * lists.shape[1]
    logger.info_once(
        f"Floodgate decode: scan + varlen_sparse_mla (1/{stride}, z={z:g}), {rows} rows",
        key=f"floodgate_decode_{rows}_{scan_rows}_{pair_rows}",
    )
    workspace = _workspace(mla, md, q.device)
    FloodgateScanRunner.run(
        q,
        pool,
        md._cached_block_table_gen,
        idx_q,
        idx_w,
        None,
        idx_kv,
        idx_bt,
        kv_lens,
        out,
        mla.softmax_scale,
        lists.shape[1],
        lists=lists,
        states=states,
        score_workspace=workspace.scores if workspace is not None else None,
        sample_stride=stride,
        topk=topk,
        mla_block_scale=block_scale,
        mla_block_offset=block_offset,
        rows_per_request=n,
        states_cleared=not inline_rescale or clear_states is not None,
        inline_rescale=inline_rescale,
        clear_states=clear_states,
        request_lens=request_lens,
        pdl=_pdl(),
        sample_z=z,
        pair_rows=pair_rows,
        scan_rows=scan_rows,
        scan_plan_cache=scan_plan_cache,
        max_row_len=max_len,
    )
    att_scan_rows = FloodgateScanRunner.scan_query_rows(n, scan_rows, stride)
    return FloodgateSelection(
        topk_indices_global=lists,
        k_cap=lists.shape[1],
        states=states,
        rows=rows,
        rows_per_request=n,
        pair_rows=pair_rows,
        att_scan_rows=att_scan_rows,
        topk=topk,
        block_scale=block_scale,
        block_offset=block_offset,
        kv_lens=kv_lens,
    )


def run_attend_only(
    mla: MLA,
    md: DSAtrtllmAttentionMetadata,
    q: torch.Tensor,
    pool: torch.Tensor,
    out: torch.Tensor,
    selection: FloodgateSelection,
    *,
    attend_epoch: int = 0,
) -> None:
    """Run FP8 sparse MLA over the selected rows for this layer."""
    from tensorrt_llm._torch.attention.kernels.blackwell.sparse_mla.varlen_decode_fp8 import (
        VarlenSparseMlaDecodeRunner,
    )

    workspace = _workspace(mla, md, q.device)
    VarlenSparseMlaDecodeRunner.run(
        q,
        pool,
        selection.kv_lens,
        out,
        mla.softmax_scale,
        selection.k_cap,
        workspace=workspace.reader if workspace is not None else None,
        lists=selection.topk_indices_global,
        states=selection.states,
        topk=selection.topk,
        rows_per_request=selection.rows_per_request,
        attend_only=True,
        fresh_counters=True,
        attend_q_early=attend_epoch == 0,
        pdl=_pdl(),
        pair_rows=selection.pair_rows,
        scan_rows=selection.att_scan_rows,
        attend_epoch=attend_epoch,
        umma_ptx=True,
    )


_PreparedIndexer = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def _prefer_external_q4(
    md: DSAtrtllmAttentionMetadata,
    rows: int,
    n: int,
    heads: int,
    min_rows: int = EXTERNAL_Q4_MIN_ROWS,
) -> bool:
    """Large 4-row MTP3 scans outpace inline multi-row Q4 rescaling with a Triton pass."""
    return rows >= min_rows and n == 4 and heads in (32, 64) and _wide_scan(md, 4, heads)


def _overlap_rescale(
    mla: MLA,
    md: DSAtrtllmAttentionMetadata,
    rows: int,
    indexer_intermediates: list[torch.Tensor] | None,
) -> bool:
    """Overlap rescaling with Q absorption for large, contiguous 4-row scans.

    Other shapes use the inline producer. The explicit 0 and 1 overrides keep
    the serial and inline schedules independent of CUDA graph capture.
    """
    indexer = _backend(mla).indexer
    if (
        indexer is None
        or indexer_intermediates is None
        or rows != 4 * md.num_generations
        or not _prefer_external_q4(
            md,
            rows,
            4,
            indexer.n_heads,
            OVERLAP_Q4_MIN_ROWS if indexer.n_heads == 64 else EXTERNAL_Q4_MIN_ROWS,
        )
        or getattr(mla, "aux_stream", None) is None
        or not indexer_intermediates[0].is_contiguous()
        or not indexer_intermediates[3].is_contiguous()
    ):
        return False
    from tensorrt_llm._torch.modules.multi_stream_utils import do_multi_stream

    return do_multi_stream()


def _rescale_indexer(
    md: DSAtrtllmAttentionMetadata,
    indexer_intermediates: list[torch.Tensor],
    lists: torch.Tensor,
    states: torch.Tensor,
    *,
    topk: int,
    overlap: bool,
    destinations: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> _PreparedIndexer:
    from tensorrt_llm._torch.attention.kernels.blackwell.floodgate.fp8_shift import (
        rescale_fp8_tokens,
    )

    start = md.num_ctx_tokens
    end = start + lists.shape[0]
    lengths = None
    if overlap:
        from tensorrt_llm._torch.attention.kernels.blackwell.floodgate.scan_fp8 import _direct_limit

        topk = _direct_limit(topk, DEFAULT_STRIDE, DEFAULT_Z, lists.shape[1], False)
        lengths = md.kv_lens_cuda[md.num_contexts : md.num_contexts + md.num_generations]
    q_fp8, _, _, weights, _ = indexer_intermediates
    idx_q, idx_w = rescale_fp8_tokens(
        q_fp8[start:end].contiguous(),
        weights[start:end],
        w_dtype=torch.float16,
        destinations=destinations,
        clear=states,
        pdl=not overlap and _pdl(),
        request_lens=lengths,
        topk=topk,
    )
    return idx_q, idx_w, lists, states


def _host_length_bounds_step(md: DSAtrtllmAttentionMetadata, width: int) -> bool:
    """A full linear MTP target can accept at most the width already in the host length."""
    if md.is_cuda_graph or getattr(md, "device_windows_mode", False):
        return False
    if not md._generation_block_offsets_need_capacity():
        return True
    manager = _manager(md)
    return (
        getattr(manager, "is_mtp_target", False)
        and width == 1 + manager.max_draft_len
        and width == 1 + md._draft_alloc_cap
        and not md.in_mtp_draft_loop
        and not manager.is_draft
        and not md.is_ragged_verify
        and not md.is_spec_dec_tree
        and not md.is_spec_dec_dynamic_tree
        and not md.kv_cache_params.use_full_generation_page_table
    )


def run(
    mla: MLA,
    attn_metadata: DSAtrtllmAttentionMetadata,
    indexer_intermediates: list[torch.Tensor] | None,
    quant_q_buffer: torch.Tensor,
    *,
    prepared: _PreparedIndexer | None = None,
) -> torch.Tensor:
    """Execute Floodgate decode for a selecting or shared DSA MLA layer."""
    from tensorrt_llm._torch.attention.kernels.blackwell.floodgate.scan_fp8 import (
        FloodgateScanRunner,
    )

    md = attn_metadata
    st = _step_state(md)
    mqa = _backend(mla)
    manager = _manager(md)
    md._ensure_pool_view_cached()
    params = manager.get_primary_pool_page_index_params(mqa.get_local_layer_idx(md))
    assert params is not None
    block_scale, block_offset = params
    cached_pool = cast("torch.Tensor | None", md._cached_pool_view)
    assert cached_pool is not None
    pool = cached_pool.view(-1, mla.kv_lora_rank + mla.qk_rope_head_dim)
    rows = quant_q_buffer.shape[0]
    q = quant_q_buffer.view(torch.float8_e4m3fn).view(
        rows, mla.num_heads_tp, mla.kv_lora_rank + mla.qk_rope_head_dim
    )
    out = torch.empty(
        (rows, mla.num_heads_tp, mla.kv_lora_rank), dtype=torch.bfloat16, device=q.device
    )
    n = rows // md.num_generations

    if mqa.indexer is None:
        sel: FloodgateSelection = st.selection
        assert sel is not None and sel.rows == rows and sel.block_scale == block_scale
        shift = (block_offset - sel.block_offset) * manager.tokens_per_block
        assert shift >= 0, "shared layer must follow its selecting layer in the KV pool"
        run_attend_only(mla, md, q, pool[shift:], out, sel, attend_epoch=sel.attends + 1)
        sel.attends += 1
        return out.view(rows, mla.num_heads_tp * mla.kv_lora_rank)

    indexer = mqa.indexer
    stride, z = DEFAULT_STRIDE, DEFAULT_Z
    topk = indexer.index_topk
    inline_rescale = prepared is None and not _prefer_external_q4(md, rows, n, indexer.n_heads)
    ring = None
    if prepared is None:
        assert indexer_intermediates is not None
        lists, states, clear_states, ring = _scratch_ring(
            mla, rows, q.device, _list_cap(manager, topk), inline_rescale=inline_rescale
        )
        if inline_rescale:
            start = md.num_ctx_tokens
            q_fp8, _, _, weights, _ = indexer_intermediates
            idx_q, idx_w = q_fp8[start : start + rows], weights[start : start + rows]
        else:
            idx_q, idx_w, _, _ = _rescale_indexer(
                md,
                indexer_intermediates,
                lists,
                states,
                topk=topk,
                overlap=False,
            )
    else:
        idx_q, idx_w, lists, states = prepared
        clear_states = None
    idx_kv = manager.get_indexer_k_cache_buffers(indexer.layer_idx)
    idx_bt = _index_block_table(md)
    request_lens = None
    kv_lens = st.row_lens
    if kv_lens is None:
        request_lens = md.kv_lens_cuda[md.num_contexts : md.num_contexts + md.num_generations]
        kv_lens = request_lens if n == 1 else request_lens.new_empty(rows)
    scan_rows = n if _wide_scan(md, n, indexer.n_heads) else 0
    pair_rows = FloodgateScanRunner.default_pair_rows(mla.num_heads_tp, n, scan_rows, stride, rows)
    page = idx_kv.shape[1]
    if _host_length_bounds_step(md, n):
        with torch.cuda.device_of(q):
            if not q.is_cuda or not torch.cuda.is_current_stream_capturing():
                columns = (max(1, md.generation_max_kv_len()) + page - 1) // page
                idx_bt = idx_bt[:, :columns]
    max_len = idx_bt.shape[1] * page
    sel = run_scan_only(
        mla,
        md,
        q,
        pool,
        idx_q,
        idx_w,
        idx_kv,
        idx_bt,
        kv_lens,
        out,
        lists,
        states,
        rows=rows,
        n=n,
        topk=topk,
        stride=stride,
        z=z,
        scan_rows=scan_rows,
        pair_rows=pair_rows,
        scan_plan_cache=_scan_plan_cache(md),
        block_scale=block_scale,
        block_offset=block_offset,
        max_len=max_len,
        inline_rescale=inline_rescale,
        clear_states=clear_states,
        request_lens=request_lens,
    )
    if ring is not None:
        stack, index = mla._floodgate_selector
        ring.next_index = (index + 1) % stack.selectors
    st.row_lens = kv_lens
    st.selection = sel
    run_attend_only(mla, md, q, pool, out, sel, attend_epoch=0)
    return out.view(rows, mla.num_heads_tp * mla.kv_lora_rank)


def forward_generation(
    mla: MLA,
    q: torch.Tensor,
    attn_metadata: DSAtrtllmAttentionMetadata,
    output: torch.Tensor,
    latent_cache: torch.Tensor | None,
    indexer_intermediates: list[torch.Tensor] | None,
) -> torch.Tensor:
    """Decode generation rows with MLA Q absorption, RoPE, selection and V projection.

    Args:
        mla: DSA module for the current layer.
        q: Query tensor with shape [tokens, heads, qk_head_dim] or its flattened view.
        attn_metadata: Request lengths, cache tables and per-step selector state.
        output: Destination for the projected attention results.
        latent_cache: Latent values for the MLA RoPE and KV append operation.
        indexer_intermediates: Indexer operands for selectors, or None on shared layers.
    """
    from tensorrt_llm._torch.attention.mla import fp8_block_scaling_bmm_out

    num_tokens = q.shape[0]
    q_nope, q_pe = q.view([-1, mla.num_heads_tp, mla.qk_head_dim]).split(
        [mla.qk_nope_head_dim, mla.qk_rope_head_dim], dim=-1
    )
    quant_q_buffer = torch.empty(
        num_tokens,
        mla.num_heads_tp,
        mla.kv_lora_rank + mla.qk_rope_head_dim,
        dtype=torch.uint8,
        device=q.device,
    )
    fused_q = torch.empty(
        [num_tokens, mla.num_heads_tp, mla.kv_lora_rank + mla.qk_rope_head_dim],
        dtype=q.dtype,
        device=q.device,
    )

    def absorb_q() -> None:
        q_nope_out = fused_q[..., : mla.kv_lora_rank].transpose(0, 1)
        if mla.k_b_proj_trans.dtype == torch.bfloat16:
            mla._bmm_bf16_out(
                q_nope.transpose(0, 1),
                mla.k_b_proj_trans,
                mla.k_b_proj_trans.transpose(1, 2),
                q_nope_out,
                mla._locality_domain_k_b_proj_trans_shards,
            )
        else:
            fp8_block_scaling_bmm_out(
                q_nope,
                mla.k_b_proj_trans,
                mla.k_b_proj_trans_scale,
                q_nope_out,
                mla.k_b_proj_trans_dequant,
                mla.use_cute_dsl_blockscaling_bmm,
            )

    prepared = None
    if _overlap_rescale(mla, attn_metadata, num_tokens, indexer_intermediates):
        from tensorrt_llm._torch.modules.multi_stream_utils import maybe_execute_in_parallel

        assert indexer_intermediates is not None
        indexer = _backend(mla).indexer
        assert indexer is not None
        topk = indexer.index_topk
        cap = _list_cap(_manager(attn_metadata), topk)
        lists, states, _, _ = _scratch_ring(mla, num_tokens, q.device, cap, inline_rescale=False)
        # Allocate on the scan stream. The fork joins the auxiliary writer before K1 reads.
        destinations = (
            indexer_intermediates[0].new_empty((num_tokens, indexer.n_heads, 128)),
            q.new_empty((num_tokens, indexer.n_heads), dtype=torch.float16),
        )

        def prepare_indexer() -> _PreparedIndexer:
            return _rescale_indexer(
                attn_metadata,
                indexer_intermediates,
                lists,
                states,
                topk=topk,
                overlap=True,
                destinations=destinations,
            )

        _, prepared = maybe_execute_in_parallel(
            absorb_q, prepare_indexer, mla.ln_events[0], mla.ln_events[1], mla.aux_stream
        )
    else:
        absorb_q()

    # RoPE reads live KV lengths with both precomputed flags. Stock FMHA owns prefix validity.
    end = attn_metadata.num_generations + 1
    cu_q = attn_metadata.mla_cu_q_rows[:end]
    cu_kv = attn_metadata.mla_cu_kv_seqlens[:end]
    scalars = getattr(attn_metadata, "_floodgate_scalars", None)
    if scalars is None:
        scalars = torch.empty(4, dtype=torch.float32, device=q.device)
        attn_metadata._floodgate_scalars = scalars
    _backend(mla).mla_rope_generation(
        fused_q,
        q_pe,
        latent_cache,
        attn_metadata,
        cu_q,
        cu_kv,
        scalars[:1].view(torch.uint32),
        scalars[1:3],
        scalars[3:],
        quant_q_buffer,
        precomputed_cu_seqlens=True,
        precomputed_fmha_scheduler=True,
    )
    # A serial PDL rescaler can write its outputs before RoPE completes.
    selector = _backend(mla).indexer
    if (
        prepared is not None
        or selector is None
        or not _pdl()
        or not _prefer_external_q4(
            attn_metadata, num_tokens, num_tokens // attn_metadata.num_generations, selector.n_heads
        )
    ):
        fused_q = None

    attn_out_latent = run(
        mla, attn_metadata, indexer_intermediates, quant_q_buffer, prepared=prepared
    )
    fused_q = None
    attn_out_latent = attn_out_latent.view([-1, mla.num_heads_tp_cp, mla.kv_lora_rank])
    attn_output = output.view([num_tokens, mla.num_heads_tp_cp, mla.v_head_dim])

    if mla.v_b_proj.dtype == torch.bfloat16:
        mla._bmm_bf16_out(
            attn_out_latent.transpose(0, 1),
            mla.v_b_proj,
            mla.v_b_proj.transpose(1, 2),
            attn_output.transpose(0, 1),
            mla._locality_domain_v_b_proj_shards,
        )
    else:
        fp8_block_scaling_bmm_out(
            attn_out_latent,
            mla.v_b_proj,
            mla.v_b_proj_scale,
            attn_output.transpose(0, 1),
            mla.v_b_proj_dequant,
            mla.use_cute_dsl_blockscaling_bmm,
        )
    return output


__all__ = [
    "FLOODGATE_ENV",
    "FloodgateSelection",
    "applies",
    "enabled",
    "forward_generation",
    "register_layer",
    "run",
    "run_attend_only",
    "run_scan_only",
    "workspace_bytes",
]
