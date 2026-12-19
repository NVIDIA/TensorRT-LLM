# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Modified by TensorRT-LLM (see 3rdparty/vendor_patches/flashinfer-prims-ts.patch).
# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Task-scheduled block-sparse attention with a plan/run lifecycle.

``plan()`` fixes geometry, allocates uniform prepared-route capacity, chooses a
Q8/Q16/Q32 SWAPAB or Q64/Q128 KeepsAB specialization, and atomically publishes
an immutable revision. ``run()`` validates compact BSHD Q/K/V and caller-owned
routing tensors, then enqueues route preparation followed by attention in one
compiled adapter on the caller's CUDA stream; a Sage plan's run first gathers
its scales into the plan-owned prepared buffer. The one-shot entry point
retains synchronous canonical-BSR inspection to derive its temporary plan
capacity. A dense plan (``use_block_sparse=False``) keeps the tile selection
but attends over the whole K/V sequence without route preparation.

``BlockSparsePagedTSWrapper`` shares the same scheduling policy and decode
kernel, but plans only fixed Q geometry and maximum K/V capacity. Page spans,
physical page IDs, sequence lengths, sparse routes, and token bits are all live
run inputs. Reusable runs validate their tensor ABI but trust their values,
while the paged one-shot API synchronously validates both before creating its
temporary plan.
"""

import threading
from typing import Literal

import torch

from flashinfer.api_logging import flashinfer_api as flashinfer_experimental_api

from ...common.hardware import resolve_enable_pdl
from ...common.scales import GlobalScale
from .common import (
    num_sparse_pattern_heads,
    validate_contiguous_route_mode,
    validate_dense_contiguous_plan_inputs,
)
from .config import (
    CAPACITY_UNSET,
    resolve_block_sparse_launch_spec,
    validate_block_sparse_static_profile,
)
from .inspection import inspect_block_sparse_bsr, inspect_paged_block_sparse_metadata
from .plan import (
    BlockSparsePlanState,
    block_sparse_route_capacity,
    build_block_sparse_plan_state,
    resolve_block_sparse_workspace_sections,
    serialize_plan,
    wait_and_record_block_sparse_plan,
)
from .prepared import BlockSparseRouteLayout
from .launch import (
    BlockSparseRunArgs,
    ContiguousKVStorage,
    PagedKVStorage,
    launch_block_sparse,
    prepare_block_sparse_run_unchecked,
    record_block_sparse_run_args,
    validate_block_sparse_metadata,
    validate_block_sparse_run,
    validate_paged_kv_storage,
)
from ...common.paged_kv import PagedKVCache
from ...common.tensors import resolve_cuda_device, validate_runtime_device
from ...common.attention_args import resolve_kv_dtypes
from ..decode.kernel.device.constants import SOFTMAX_RESCALE_THRESHOLD_LOG2
from ..sage.config import SageAttentionConfig, SageAttentionParams


class BlockSparseWrapperBase:
    """Shared published-state and launch-lifetime mechanics for wrappers."""

    def __init__(self) -> None:
        self.plan_state: BlockSparsePlanState | None = None
        self.plan_lock = threading.Lock()
        self.capture_pin_lock = threading.Lock()
        self.captured_plan_states: dict[int, BlockSparsePlanState] = {}

    @property
    def policy(self) -> tuple[tuple[str, object], ...]:
        return self.published_state().policy

    def launch_validated_run(
        self,
        state: BlockSparsePlanState,
        run_args: BlockSparseRunArgs,
        run_stream: torch.cuda.Stream,
    ) -> torch.Tensor:
        with torch.cuda.device(state.device), torch.cuda.stream(run_stream):
            if state.owns_workspace and torch.cuda.is_current_stream_capturing():
                with self.capture_pin_lock:
                    self.captured_plan_states.setdefault(id(state), state)
            wait_and_record_block_sparse_plan(state, run_stream)
            record_block_sparse_run_args(run_args, run_stream)
            return launch_block_sparse(run_args, state=state)

    def release_captured_plans(self) -> None:
        """Drop plan states pinned for previously captured CUDA graphs.

        Call only after every CUDA graph captured against wrapper-owned
        workspaces has been destroyed. Plans using caller-owned
        ``workspace_buffer`` are never pinned here.
        """
        with self.capture_pin_lock:
            self.captured_plan_states.clear()

    def published_state(self) -> BlockSparsePlanState:
        state = self.plan_state
        if state is None:
            raise AttributeError("plan() has not published a state")
        return state

    def require_run_state(self) -> BlockSparsePlanState:
        state = self.plan_state
        if state is None:
            raise RuntimeError("plan() must be called before run()")
        return state


class BlockSparsePagedTSWrapper(BlockSparseWrapperBase):
    """Plan fixed capacity and run with entirely live request metadata."""

    @serialize_plan
    def plan(
        self,
        batch_size: int,
        seq_len_q: int,
        max_seq_len_kv: int,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        q_block_size: int,
        kv_block_size: int,
        page_size: int,
        *,
        device: torch.device | str | int,
        max_blocks_per_row: int,
        use_kv_valid_bits: bool,
        mask_type: Literal["dense", "causal"] = "dense",
        share_pattern_across_kv_heads: bool = False,
        q_data_type: torch.dtype = torch.float16,
        kv_data_type: torch.dtype | None = None,
        o_data_type: torch.dtype | None = None,
        softmax_rescale_threshold_log2: float = SOFTMAX_RESCALE_THRESHOLD_LOG2,
        sm_scale: GlobalScale | None = None,
        output_scale: GlobalScale = 1.0,
        enable_pdl: bool | None = None,
        workspace_buffer: torch.Tensor | None = None,
    ) -> None:
        """Plan fixed-Q geometry and a maximum variable-K capacity.

        Each global scale independently accepts a host float or a contiguous
        one-element CUDA FP32 tensor on the planned device. ``sm_scale`` defaults
        to ``1 / sqrt(D)`` and ``output_scale`` to 1. Their types select the compiled
        signature; :meth:`run` may replace values with the same types. Tensor
        contents must be finite and positive and remain live until GPU execution
        finishes. Updating their contents is supported during CUDA graph replay.

        ``share_pattern_across_kv_heads=True`` accepts a singleton pattern-head
        axis and prepares each BSR row once for all KV heads. False (default)
        retains separate patterns. Cache head count and Q layout do not change.

        The plan stores no request metadata. Every run supplies a live fixed 2D
        page table of physical page IDs, per-request K/V lengths, sparse routes,
        and optional token bits. ``max_seq_len_kv`` fixes compilation and mask
        capacity. Attention consumes caller-owned live lengths directly, without
        a plan-owned copy or device-to-host validation.

        ``q_block_size`` may be any positive signed-Int32 value satisfying
        ``q_block_size * (Hq / Hkv) % 8 == 0``. This row-purity condition keeps
        every physical Q tile within exactly one logical BSR row.
        ``kv_block_size`` remains restricted to 8, 16, 32, or a positive
        multiple of 64.

        ``softmax_rescale_threshold_log2`` (0 to 8, default 8) is the number of
        binades a row maximum may rise on the Q64/KV256 and Q128/KV128
        profiles before the output is rescaled; see
        :meth:`BlockSparseTSWrapper.plan`.

        ``enable_pdl`` launches the route prepare and attention with
        programmatic dependent launch (PDL); each kernel waits in-kernel for
        the preceding grid before it reads its inputs. ``None`` (default)
        enables it on devices that support PDL. ``True`` or ``None`` is
        honoured where the selected attention launch supports PDL; split
        launches with fused or cluster reduction use plain stream ordering.
        """

        static = validate_block_sparse_static_profile(
            batch_size=batch_size,
            seq_len_q=seq_len_q,
            seq_len_kv=max_seq_len_kv,
            num_qo_heads=num_qo_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            q_block_size=q_block_size,
            kv_block_size=kv_block_size,
            page_size=page_size,
            use_kv_valid_bits=use_kv_valid_bits,
            share_pattern_across_kv_heads=share_pattern_across_kv_heads,
            mask_type=mask_type,
            q_dtype=q_data_type,
            kv_dtype=kv_data_type,
            output_dtype=o_data_type,
            max_blocks_per_row=max_blocks_per_row,
            softmax_rescale_threshold_log2=softmax_rescale_threshold_log2,
        )
        assert static.page_size is not None
        device, device_index = resolve_cuda_device(device)
        validate_runtime_device(device)
        plan_stream = torch.cuda.current_stream(device)
        with torch.cuda.device(device_index), torch.cuda.stream(plan_stream):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "paged block-sparse planning is unsupported during CUDA Graph capture"
                )
            candidate = build_block_sparse_plan_state(
                static,
                device=device,
                device_index=device_index,
                plan_stream=plan_stream,
                sm_scale=sm_scale,
                output_scale=output_scale,
                enable_pdl=resolve_enable_pdl(enable_pdl, device),
                workspace_buffer=workspace_buffer,
            )
        self.plan_state = candidate

    @flashinfer_experimental_api
    def run(
        self,
        q: torch.Tensor,
        paged_kv_cache: PagedKVCache,
        block_tables: torch.Tensor,
        seq_lens_kv: torch.Tensor,
        block_indptr: torch.Tensor,
        block_indices: torch.Tensor,
        *,
        kv_valid_bits: torch.Tensor | None = None,
        sm_scale: GlobalScale | None = None,
        output_scale: GlobalScale | None = None,
        out: torch.Tensor | None = None,
        validate: bool = True,
    ) -> torch.Tensor:
        """Launch with live lengths, page tables, and sparse routes.

        Q and O are compact ``[B, Sq, Hq, D]`` tensors, including ``Sq=1``.
        The cache is either combined ``[P, 2, Hkv, page, D]`` or a ``(K, V)``
        tuple whose members are ``[P, Hkv, page, D]`` with compact inner HND
        strides and arbitrary non-overlapping outer page strides.

        ``validate=True`` performs structural and plan-geometry validation
        without reading tensor values; it is the safe public default.
        ``validate=False`` treats every run argument as a trusted binding and
        skips Q/K/V and routing validation. Global scale metadata and kinds are
        still checked. K/V view selection, scale
        forwarding, and optional output allocation are unavoidable in both
        modes.

        ``block_tables`` is Int32 ``[B, C]``, contiguous within each row but
        permitted to use a padded outer row stride; ``seq_lens_kv`` is compact
        Int32 ``[B]``. All values are read on device. The caller must keep
        every dense length in ``[1, max_seq_len_kv]`` and every causal length
        in ``[Sq, max_seq_len_kv]``. Every page-table row must contain at least
        ``ceil(seq_lens_kv[b] / page_size)`` live entries. Every page ID in its
        live prefix must lie in ``[0, P)``. Each BSR row must contain strictly
        increasing, unique block IDs whose final block starts before that
        request's live K/V length, and its width must not exceed the planned
        ``max_blocks_per_row``. Reusable runs trust all of these device-side
        values; assertion-enabled CuTe DSL builds diagnose violations
        encountered while preparing selected routes, while default builds
        leave invalid values undefined and may access out of bounds. No runtime
        value validation synchronizes or copies metadata to the host.

        In eager execution, ``record_stream`` extends the allocator lifetime of
        every launch tensor (Q, normalized K/V, O, BSR metadata, token bits,
        and page metadata) through the asynchronous run. It does not make
        concurrent mutation safe. During CUDA Graph capture and replay, the
        caller must keep Q, the cache, O, and all runtime metadata alive and
        unmodified until replay completes; do not release or overwrite them
        while a replay is outstanding. The wrapper and its captured plan state
        must also outlive the graph. One plan revision owns mutable route
        scratch; unordered concurrent runs require separate wrapper instances.

        Parameters
        ----------
        q : torch.Tensor
            Compact query tensor ``[B, Sq, Hq, D]`` matching the plan.
        paged_kv_cache : PagedKVCache
            Either a combined cache ``[P, 2, Hkv, page_size, D]`` or a
            ``(K, V)`` tuple whose tensors are
            ``[P, Hkv, page_size, D]``.
        block_tables : torch.Tensor
            Live Int32 physical page IDs with shape ``[B, C]``. Entries are
            contiguous within each row; padded, non-overlapping row strides are
            supported and inactive tail entries are ignored.
        seq_lens_kv : torch.Tensor
            Contiguous Int32 live logical K/V lengths with shape ``[B]``.
            Values must satisfy the dense or causal bounds above.
        block_indptr : torch.Tensor
            Contiguous Int32 BSR row offsets with shape
            ``[B, Hpattern, ceil(Sq / q_block_size) + 1]``. Hpattern is one for
            shared patterns and Hkv otherwise.
        block_indices : torch.Tensor
            Contiguous Int32 logical KV-block IDs referenced by
            ``block_indptr``.
        kv_valid_bits : torch.Tensor, optional
            Contiguous UInt32 logical-token validity bitmap
            ``[B, ceil(max_seq_len_kv / 32)]``. Supply it exactly when the plan
            enabled token validity bits.
        sm_scale : float or torch.Tensor, optional
            Global softmax multiplier in natural exponential units. Omitted values
            inherit the planned default (``1 / sqrt(D)`` unless overridden).
        output_scale : float or torch.Tensor, optional
            Global output multiplier, including restored Sage V means. Omitted
            values inherit the planned default (1 unless overridden).
        out : torch.Tensor, optional
            Caller-owned compact output buffer ``[B, Sq, Hq, D]`` with the
            planned output dtype. Must not overlap any live input or plan-owned
            buffer; storage overlap is not checked.
        validate : bool
            Whether to validate tensor structure and plan geometry before
            launching. Defaults to ``True``.

        Returns
        -------
        torch.Tensor
            The compact output tensor; identical to ``out`` when provided.
        """

        state = self.require_run_state()
        if not isinstance(validate, bool):
            raise TypeError("validate must be a bool")
        run_stream = torch.cuda.current_stream(state.device)
        prepare_run = (
            validate_block_sparse_run
            if validate
            else prepare_block_sparse_run_unchecked
        )
        run_args = prepare_run(
            q,
            PagedKVStorage(
                paged_kv_cache=paged_kv_cache,
                block_tables=block_tables,
                seq_lens_kv=seq_lens_kv,
            ),
            state=state,
            block_indptr=block_indptr,
            block_indices=block_indices,
            kv_valid_bits=kv_valid_bits,
            sm_scale=sm_scale,
            output_scale=output_scale,
            out=out,
        )
        return self.launch_validated_run(state, run_args, run_stream)


class BlockSparseTSWrapper(BlockSparseWrapperBase):
    """Plan and reuse compact-BSHD block-sparse attention launches.

    Q is ``[B, Sq, Hq, D]`` and K/V are ``[B, Skv, Hkv, D]``. Sparse rows are
    owned per batch, pattern head, and query block, so every Q head in one
    grouped KV head consumes the same sparse row. A block-sparse plan fixes
    geometry and a per-row capacity; every run supplies either BSR or a packed
    exact-block bitmask. Proxy-enabled plans additionally consume caller-owned
    K/V summaries, while an optional token mask applies only to exact routes.
    A dense plan's run takes Q/K/V alone, and a Sage plan's run of either kind
    adds its scale tensors. Callers must keep those tensors alive and immutable
    until the queued run or captured graph finishes using them. CUDA Graph
    capture pins plan-owned state only, so captured routing storage remains the
    caller's responsibility.

    One block-sparse plan revision owns one mutable route workspace, and one
    Sage plan revision owns its mutable prepared scales. Its runs must be
    ordered on one stream or externally synchronized; unordered concurrent runs
    require distinct wrappers.
    """

    @serialize_plan
    def plan(
        self,
        batch_size: int,
        seq_len_q: int,
        seq_len_kv: int,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        q_block_size: int | None = None,
        kv_block_size: int | None = None,
        *,
        device: torch.device | str | int,
        use_block_sparse: bool = True,
        max_blocks_per_row: int | None = None,
        use_kv_valid_bits: bool = False,
        sparse_format: Literal["bsr", "bitmask"] = "bsr",
        use_proxy_routes: bool = False,
        mask_type: Literal["dense", "causal"] = "dense",
        share_pattern_across_kv_heads: bool = False,
        q_data_type: torch.dtype = torch.float16,
        k_data_type: torch.dtype | None = None,
        v_data_type: torch.dtype | None = None,
        kv_data_type: torch.dtype | None = None,
        o_data_type: torch.dtype | None = None,
        sage_config: SageAttentionConfig | None = None,
        softmax_rescale_threshold_log2: float = SOFTMAX_RESCALE_THRESHOLD_LOG2,
        sm_scale: GlobalScale | None = None,
        output_scale: GlobalScale = 1.0,
        enable_pdl: bool | None = None,
        workspace_buffer: torch.Tensor | None = None,
    ) -> None:
        """Choose a legal profile and allocate reusable routing capacity.

        Each global scale independently accepts a host float or a contiguous
        one-element CUDA FP32 tensor on the planned device. ``sm_scale`` defaults
        to ``1 / sqrt(D)`` and ``output_scale`` to 1. Their types select the compiled
        signature; :meth:`run` may replace values with the same types. Tensor
        contents must be finite and positive and remain live until GPU execution
        finishes. Updating their contents is supported during CUDA graph replay.

        The plan owns immutable geometry and a uniform route workspace, not a
        sparse pattern. ``max_blocks_per_row`` bounds each runtime sparse row in
        semantic ``kv_block_size`` blocks. ``sparse_format="bsr"`` consumes
        canonical CSR-style rows, while ``"bitmask"`` consumes packed exact-
        block bits. Enabling proxy routes represents unselected blocks through
        caller-provided K/V summaries (per-block means) and requires
        ``mask_type="dense"``. Exact-only plans continue to support causal
        masking. ``use_kv_valid_bits`` selects whether every :meth:`run` must
        supply the shared batch token mask. Callers may pass different routing
        tensor identities and index extents to each run as long as they fit
        this declared capacity.

        ``use_block_sparse=False`` plans dense attention over the whole K/V
        sequence with the same Q-tile selection. Its route arguments must keep
        their defaults, and :meth:`run` takes Q/K/V only, plus the scales of a
        Sage plan. A dense plan may omit ``q_block_size`` and
        ``kv_block_size``; each then defaults to 128, which selects the
        Q128/KV128 Keeps tile. A block-sparse plan requires both.

        ``share_pattern_across_kv_heads=False`` retains independent per-KV-head
        patterns. True uses a singleton head axis in BSR/bitmask inputs and
        prepares each pattern once. K/V values still have every physical head.

        MHA, GQA, and MQA are supported with ``Hq / Hkv`` a power of two no
        greater than 32 and ``D=128``. Without Sage attention, Q, K, V, and O
        use one matching ``torch.float16`` or ``torch.bfloat16`` dtype.
        Runtime tensor shapes are documented by :meth:`run`.

        ``q_block_size`` may be any positive signed-Int32 value for which a
        physical Q tile stays within one BSR row. Equivalently,
        ``q_block_size * (Hq / Hkv)`` must be divisible by 8; therefore Q block
        sizes 1, 2, and 4 require GQA ratios of at least 8, 4, and 2,
        respectively. ``kv_block_size`` may be 8, 16, 32, or a positive
        multiple of 64. The Q tile groups complete Q-head groups and as many Q
        tokens as fit without crossing a semantic Q-block row, up to Q128;
        fine KV blocks cap this at a SWAPAB Q32 tile. Proxy routes reuse the
        same Q-tile, KV-route, MMA geometry, and scheduler selection as exact
        routes. Every run prepares its selected BSR or bitmask into
        compact, profile-selected fixed-width route metadata, and the attention
        core consumes only that metadata. This remains true when every KV block
        is selected;
        callers that know a pattern is dense should plan the dense mode.

        Planning does not inspect routing values and does not synchronize the
        host. Reusable runs trust those values; assertion-enabled CuTe DSL
        builds diagnose contract violations on device. The one-shot
        :func:`block_sparse_attention` entry point retains synchronous
        canonical-BSR inspection so it can derive the smallest semantic row
        bound for that call.

        Concurrent plans are serialized; run keeps using the published state.
        One revision has one mutable route workspace, so its runs must be
        ordered on one stream or externally synchronized. Unordered concurrent
        runs require distinct wrappers.

        ``k_data_type`` defaults to ``q_data_type`` and ``v_data_type`` to
        ``k_data_type``. ``kv_data_type`` is a compatibility alias that sets
        both K and V; explicit K/V dtypes must agree with it.

        ``sage_config`` enables Sage attention on the Q64/KV256 and Q128/KV128
        Keeps profiles: Q and K share ``torch.float8_e4m3fn`` or
        ``torch.int8``, V is ``torch.float8_e4m3fn`` (so INT8 plans set
        ``v_data_type``), and the output is ``torch.bfloat16`` (default) or
        ``torch.float16``. Every :meth:`run` then supplies the scale tensors as
        :class:`SageAttentionParams`.

        ``softmax_rescale_threshold_log2`` (0 to 8, default 8) applies to the
        Q64/KV256 and Q128/KV128 profiles of dense and block-sparse plans: a
        row keeps its softmax exponent anchor while a tile raises the row
        maximum by at most this many binades, which skips the rescale of the
        accumulated output. Probabilities then reach ``2**threshold``, so Sage
        FP8 P is quantized at ``448 * 2**-threshold`` and probabilities far
        below the anchor lose E4M3 precision; rows whose largest scores come
        first, such as attention sinks in the first blocks, are the most
        exposed. 0 rescales on every new row maximum and quantizes FP8 P at
        448.

        ``enable_pdl`` launches a Sage plan's scale prepare, a block-sparse
        plan's route prepare and attention with programmatic dependent launch
        (PDL); each kernel waits in-kernel for the preceding grid before it
        reads its inputs. ``None`` (default) enables it on devices that
        support PDL. ``True`` or ``None`` is honoured where the selected
        attention launch supports PDL; split launches with fused or cluster
        reduction use plain stream ordering.
        """

        if use_block_sparse:
            if max_blocks_per_row is None:
                raise ValueError(
                    "max_blocks_per_row is required by a block-sparse plan"
                )
            validate_contiguous_route_mode(sparse_format, use_proxy_routes)
        else:
            validate_dense_contiguous_plan_inputs(
                (
                    ("max_blocks_per_row", max_blocks_per_row, None),
                    ("use_kv_valid_bits", use_kv_valid_bits, False),
                    ("sparse_format", sparse_format, "bsr"),
                    ("use_proxy_routes", use_proxy_routes, False),
                    (
                        "share_pattern_across_kv_heads",
                        share_pattern_across_kv_heads,
                        False,
                    ),
                )
            )
        k_data_type, v_data_type = resolve_kv_dtypes(
            q_data_type, k_data_type, v_data_type, kv_data_type
        )
        static = validate_block_sparse_static_profile(
            batch_size=batch_size,
            seq_len_q=seq_len_q,
            seq_len_kv=seq_len_kv,
            num_qo_heads=num_qo_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            q_block_size=q_block_size,
            kv_block_size=kv_block_size,
            use_kv_valid_bits=use_kv_valid_bits,
            share_pattern_across_kv_heads=share_pattern_across_kv_heads,
            mask_type=mask_type,
            q_dtype=q_data_type,
            kv_dtype=k_data_type,
            v_dtype=v_data_type,
            output_dtype=o_data_type,
            max_blocks_per_row=(
                max_blocks_per_row if use_block_sparse else CAPACITY_UNSET
            ),
            sage=sage_config,
            use_block_sparse=use_block_sparse,
            softmax_rescale_threshold_log2=softmax_rescale_threshold_log2,
        )
        if use_proxy_routes and static.mask_type != "dense":
            raise ValueError("block-sparse proxy routes require mask_type='dense'")
        device, device_index = resolve_cuda_device(device)
        validate_runtime_device(device)
        plan_stream = torch.cuda.current_stream(device)
        with torch.cuda.device(device_index), torch.cuda.stream(plan_stream):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "block-sparse planning is unsupported during CUDA Graph capture"
                )
            candidate = build_block_sparse_plan_state(
                static,
                device=device,
                device_index=device_index,
                plan_stream=plan_stream,
                sm_scale=sm_scale,
                output_scale=output_scale,
                sparse_format=sparse_format,
                use_proxy_routes=use_proxy_routes,
                enable_pdl=resolve_enable_pdl(enable_pdl, device),
                workspace_buffer=workspace_buffer,
            )
        # This is the only wrapper mutation. Every failure above leaves the
        # previously published revision intact and runnable.
        self.plan_state = candidate

    @flashinfer_experimental_api
    def run(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        block_indptr: torch.Tensor | None = None,
        block_indices: torch.Tensor | None = None,
        *,
        exact_block_bits: torch.Tensor | None = None,
        k_summary: torch.Tensor | None = None,
        v_summary: torch.Tensor | None = None,
        kv_valid_bits: torch.Tensor | None = None,
        sm_scale: GlobalScale | None = None,
        output_scale: GlobalScale | None = None,
        out: torch.Tensor | None = None,
        validate: bool = True,
        sage: SageAttentionParams | None = None,
    ) -> torch.Tensor:
        """Launch the current plan on the caller's current CUDA stream.

        ``q`` and ``out`` use compact ``[B, Sq, Hq, D]`` while ``k`` and ``v``
        use compact ``[B, Skv, Hkv, D]``, with shapes and dtypes fixed by
        ``plan()``. If supplied, ``out`` must match Q's shape and the planned
        output dtype. The returned tensor is exactly ``out`` when one was
        supplied; otherwise it is a newly allocated compact BSHD tensor.
        Only O is returned; this PrimTS API does not return LSE. The launch is
        enqueued asynchronously on the caller's current CUDA stream.

        A dense plan rejects every routing argument below.

        ``validate=True`` performs structural and plan-geometry validation
        without reading tensor values; it is the safe public default.
        ``validate=False`` treats every run argument as a trusted binding and
        skips Q/K/V and routing validation. Global scale metadata and kinds are
        still checked. K/V view selection, scale
        forwarding, and optional output allocation are unavoidable in both
        modes.

        A BSR plan consumes compact Int32 ``block_indptr`` with shape
        ``[B, Hkv, ceil(Sq / q_block_size) + 1]`` and compact Int32
        ``block_indices``. A bitmask plan instead requires both BSR arguments
        to be ``None`` and consumes packed UInt32 ``exact_block_bits`` with
        shape ``[B, Hkv, ceil(Sq / q_block_size), ceil(num_kv_blocks / 32)]``.
        Bit ``r`` of word ``w`` selects block ``32 * w + r``; final-word
        padding bits are ignored. A proxy plan additionally consumes compact
        ``k_summary`` and ``v_summary`` with shape
        ``[B, num_kv_blocks, Hkv, D]``. K and V summaries are block means; the
        final partial block covers only its structural tokens. With Sage
        attention, K summaries use the K dtype and ``k_summary_scale``, and V
        summaries are E4M3 and share ``v_scale``.

        Every row must fit the planned semantic-block capacity. Reusable runs
        trust routing values. CuTe DSL assertions can diagnose violations when
        enabled before compilation; otherwise invalid values have undefined
        behavior and may access out of bounds. A masked plan requires
        ``kv_valid_bits`` with shape
        ``[B, ceil(Skv / 32)]`` and dtype UInt32; an unmasked plan requires
        ``None``. The mask applies only to raw exact routes; proxy summaries and
        their represented-token mass remain caller-defined. Routing tensors may
        have different identities on every run.

        Keep this wrapper alive until every captured CUDA Graph is destroyed.

        Parameters
        ----------
        q : torch.Tensor
            Compact query tensor ``[B, Sq, Hq, D]`` matching the plan.
        k : torch.Tensor
            Compact key tensor ``[B, Skv, Hkv, D]`` matching the plan.
        v : torch.Tensor
            Compact value tensor with the same shape and strides as ``k`` and
            the planned V dtype.
        block_indptr : torch.Tensor, optional
            Contiguous Int32 BSR row offsets with shape
            ``[B, Hpattern, ceil(Sq / q_block_size) + 1]``, where Hpattern is one
            when the plan shares patterns and Hkv otherwise. Required by BSR plans.
        block_indices : torch.Tensor, optional
            Contiguous Int32 semantic KV-block IDs referenced by
            ``block_indptr``. Required by BSR plans.
        exact_block_bits : torch.Tensor, optional
            Compact packed UInt32 exact-block bitmap required by bitmask plans.
        k_summary : torch.Tensor, optional
            Per-block mean K tensor required by proxy plans.
        v_summary : torch.Tensor, optional
            Per-block mean V tensor required by proxy plans.
        kv_valid_bits : torch.Tensor, optional
            Contiguous UInt32 token-validity bitmap ``[B, ceil(Skv / 32)]``.
            Supply it exactly when the plan enabled token validity bits.
        sm_scale : float or torch.Tensor, optional
            Global softmax multiplier in natural exponential units. Omitted values
            inherit the planned default (``1 / sqrt(D)`` unless overridden).
        output_scale : float or torch.Tensor, optional
            Global output multiplier, including restored Sage V means. Omitted
            values inherit the planned default (1 unless overridden).
        out : torch.Tensor, optional
            Caller-owned compact output buffer ``[B, Sq, Hq, D]`` with the
            planned output dtype. Must not overlap any live input or plan-owned
            buffer; storage overlap is not checked.
        validate : bool
            Whether to validate tensor structure and plan geometry before
            launching. Defaults to ``True``.
        sage : SageAttentionParams, optional
            Scale tensors of this run. Required by a Sage plan and rejected
            otherwise.

        Returns
        -------
        torch.Tensor
            The compact output tensor; identical to ``out`` when provided.
        """

        state = self.require_run_state()
        if not isinstance(validate, bool):
            raise TypeError("validate must be a bool")
        prepare_run = (
            validate_block_sparse_run
            if validate
            else prepare_block_sparse_run_unchecked
        )
        run_args = prepare_run(
            q,
            ContiguousKVStorage(k=k, v=v),
            state=state,
            block_indptr=block_indptr,
            block_indices=block_indices,
            exact_block_bits=exact_block_bits,
            k_summary=k_summary,
            v_summary=v_summary,
            kv_valid_bits=kv_valid_bits,
            sm_scale=sm_scale,
            output_scale=output_scale,
            out=out,
            sage=sage,
        )
        run_stream = torch.cuda.current_stream(state.device)
        return self.launch_validated_run(state, run_args, run_stream)


@flashinfer_experimental_api
def block_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_indptr: torch.Tensor | None,
    block_indices: torch.Tensor | None,
    q_block_size: int | None = None,
    kv_block_size: int | None = None,
    *,
    exact_block_bits: torch.Tensor | None = None,
    k_summary: torch.Tensor | None = None,
    v_summary: torch.Tensor | None = None,
    kv_valid_bits: torch.Tensor | None = None,
    use_block_sparse: bool = True,
    sparse_format: Literal["bsr", "bitmask"] = "bsr",
    use_proxy_routes: bool = False,
    mask_type: Literal["dense", "causal"] = "dense",
    share_pattern_across_kv_heads: bool = False,
    sm_scale: GlobalScale | None = None,
    output_scale: GlobalScale = 1.0,
    out: torch.Tensor | None = None,
    sage: SageAttentionParams | None = None,
    sage_config: SageAttentionConfig | None = None,
    softmax_rescale_threshold_log2: float = SOFTMAX_RESCALE_THRESHOLD_LOG2,
    enable_pdl: bool | None = None,
) -> torch.Tensor:
    """Plan and run one compact-BSHD block-sparse or dense attention launch.

    This one-shot form creates a capacity-only plan and passes the original
    routing tensors to :meth:`BlockSparseTSWrapper.run`. BSR inputs are
    synchronously inspected to validate canonical rows and derive their maximum
    width. Bitmask inputs use the structural KV-block count as a conservative
    capacity bound. It therefore cannot be invoked inside CUDA Graph capture;
    plan a wrapper outside capture and capture only ``run()`` instead.

    Parameters
    ----------
    q : torch.Tensor
        Compact query tensor ``[B, Sq, Hq, D]``.
    k : torch.Tensor
        Compact key tensor ``[B, Skv, Hkv, D]``.
    v : torch.Tensor
        Compact value tensor with the same shape and strides as ``k``; its
        dtype matches ``k`` except for the INT8 Sage recipe's E4M3 V.
    block_indptr : torch.Tensor, optional
        Contiguous Int32 BSR row offsets with shape
        ``[B, Hpattern, ceil(Sq / q_block_size) + 1]``. Hpattern is one for
        shared patterns and Hkv otherwise. Required in BSR mode.
    block_indices : torch.Tensor, optional
        Contiguous Int32 semantic KV-block IDs referenced by ``block_indptr``.
        Required in BSR mode.
    q_block_size : int, optional
        Positive number of logical query tokens represented by one BSR row.
        The product with ``Hq / Hkv`` must be divisible by 8 so a physical Q
        tile does not cross row boundaries. Required by a block-sparse call;
        a dense call defaults it to 128.
    kv_block_size : int, optional
        Number of logical KV tokens represented by one BSR block ID; it must
        be 8, 16, 32, or a positive multiple of 64. Required by a block-sparse
        call; a dense call defaults it to 128.
    exact_block_bits : torch.Tensor, optional
        Compact UInt32 exact-block bitmap required in bitmask mode.
    k_summary : torch.Tensor, optional
        Per-block mean K tensor required when proxy routes are enabled.
    v_summary : torch.Tensor, optional
        Per-block mean V tensor required when proxy routes are enabled.
    kv_valid_bits : torch.Tensor, optional
        Contiguous UInt32 token-validity bitmap ``[B, ceil(Skv / 32)]``.
    use_block_sparse : bool, optional
        ``False`` runs dense attention over the whole K/V sequence; routing
        arguments must then be ``None`` and route options keep their defaults.
    sparse_format : {"bsr", "bitmask"}, optional
        Runtime sparse representation. Defaults to ``"bsr"``.
    use_proxy_routes : bool, optional
        Represent unselected blocks through K/V summaries. Proxy routes
        currently require dense masking.
    mask_type : {"dense", "causal"}, optional
        Attention mask applied inside each selected sparse block.
    sm_scale : float or torch.Tensor, optional
        Global softmax multiplier in natural exponential units, default ``1 / sqrt(D)``.
    output_scale : float or torch.Tensor, optional
        Global output multiplier, including restored Sage V means, default 1.
    out : torch.Tensor, optional
        Caller-owned compact output buffer ``[B, Sq, Hq, D]``.
        Must not overlap any live input; storage overlap is not checked.
        Without ``out`` the output takes the Q dtype, or bfloat16 with
        ``sage``.
    sage : SageAttentionParams, optional
        Scale tensors of a Sage launch; see :meth:`BlockSparseTSWrapper.run`.
    sage_config : SageAttentionConfig, optional
        The Sage recipe to plan. Defaults to :class:`SageAttentionConfig` with
        ``v_mean`` set when ``sage.v_mean`` is present.
    softmax_rescale_threshold_log2 : float, optional
        Binades a row maximum may rise before the output is rescaled, 0 to 8
        (default 8); see :meth:`BlockSparseTSWrapper.plan`.

    share_pattern_across_kv_heads : bool
        False (default) uses one pattern per KV head. True requires a singleton
        pattern-head axis and reuses those rows across all physical KV heads.
    enable_pdl : bool, optional
        Launch with programmatic dependent launch (PDL). ``None`` (default)
        enables it on devices that support PDL; see
        :meth:`BlockSparseTSWrapper.plan`. The synchronous inspection of BSR
        inputs is a plain stream-ordered launch.

    Returns
    -------
    torch.Tensor
        The compact output tensor; identical to ``out`` when provided.
    """

    if sage_config is not None and sage is None:
        raise ValueError("sage_config requires the sage scale tensors of this call")
    if sage is not None and sage_config is None:
        sage_config = SageAttentionConfig(v_mean=sage.v_mean is not None)
    for tensor, name in ((q, "q"), (k, "k"), (v, "v")):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if tensor.ndim != 4:
            raise ValueError(f"{name} must be rank 4 compact BSHD")
    if out is not None and not isinstance(out, torch.Tensor):
        raise TypeError("out must be a torch.Tensor")
    batch_size, seq_len_q, num_qo_heads, head_dim = map(int, q.shape)
    kv_batch_size, seq_len_kv, num_kv_heads, kv_head_dim = map(int, k.shape)
    if kv_batch_size != batch_size or kv_head_dim != head_dim:
        raise ValueError("Q and K batch/head dimensions must agree")
    if tuple(v.shape) != tuple(k.shape):
        raise ValueError("K and V must have identical shapes")

    use_kv_valid_bits = kv_valid_bits is not None
    validate_contiguous_route_mode(sparse_format, use_proxy_routes)
    static = validate_block_sparse_static_profile(
        batch_size=batch_size,
        seq_len_q=seq_len_q,
        seq_len_kv=seq_len_kv,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        q_block_size=q_block_size,
        kv_block_size=kv_block_size,
        use_kv_valid_bits=use_kv_valid_bits,
        share_pattern_across_kv_heads=share_pattern_across_kv_heads,
        mask_type=mask_type,
        q_dtype=q.dtype,
        kv_dtype=k.dtype,
        v_dtype=v.dtype,
        output_dtype=None if out is None else out.dtype,
        sage=sage_config,
        use_block_sparse=use_block_sparse,
    )
    if use_proxy_routes and static.mask_type != "dense":
        raise ValueError("block-sparse proxy routes require mask_type='dense'")
    device, _ = resolve_cuda_device(q.device)
    validate_runtime_device(device)
    # A dense plan has no route capacity; its run rejects routing tensors.
    max_blocks_per_row = None
    if use_block_sparse:
        validate_block_sparse_metadata(
            sparse_format=sparse_format,
            block_indptr=block_indptr,
            block_indices=block_indices,
            exact_block_bits=exact_block_bits,
            kv_valid_bits=kv_valid_bits,
            device=device,
            batch_size=static.batch_size,
            seq_len_q=static.seq_len_q,
            seq_len_kv=static.seq_len_kv,
            num_pattern_heads=num_sparse_pattern_heads(
                static.num_kv_heads, static.share_pattern_across_kv_heads
            ),
            q_block_size=static.q_block_size,
            kv_block_size=static.kv_block_size,
            use_kv_valid_bits=static.use_kv_valid_bits,
        )
        if sparse_format == "bsr":
            max_blocks_per_row = inspect_block_sparse_bsr(
                block_indptr,
                block_indices,
                static=static,
                stream=torch.cuda.current_stream(device),
            )
        elif sparse_format == "bitmask":
            max_blocks_per_row = (
                static.seq_len_kv + static.kv_block_size - 1
            ) // static.kv_block_size
        else:
            raise AssertionError(f"unsupported sparse format {sparse_format!r}")

    wrapper = BlockSparseTSWrapper()
    wrapper.plan(
        static.batch_size,
        static.seq_len_q,
        static.seq_len_kv,
        static.num_qo_heads,
        static.num_kv_heads,
        static.head_dim,
        static.q_block_size,
        static.kv_block_size,
        device=device,
        use_block_sparse=use_block_sparse,
        max_blocks_per_row=max_blocks_per_row,
        use_kv_valid_bits=static.use_kv_valid_bits,
        sparse_format=sparse_format,
        use_proxy_routes=use_proxy_routes,
        mask_type=static.mask_type,
        q_data_type=static.q_dtype,
        k_data_type=static.kv_dtype,
        v_data_type=static.v_dtype,
        o_data_type=static.output_dtype,
        share_pattern_across_kv_heads=static.share_pattern_across_kv_heads,
        sage_config=sage_config,
        softmax_rescale_threshold_log2=softmax_rescale_threshold_log2,
        sm_scale=sm_scale,
        output_scale=output_scale,
        enable_pdl=enable_pdl,
    )
    return wrapper.run(
        q,
        k,
        v,
        block_indptr,
        block_indices,
        exact_block_bits=exact_block_bits,
        k_summary=k_summary,
        v_summary=v_summary,
        kv_valid_bits=kv_valid_bits,
        sm_scale=sm_scale,
        output_scale=output_scale,
        out=out,
        sage=sage,
    )


@flashinfer_experimental_api
def block_sparse_attention_with_paged_kv_cache(
    q: torch.Tensor,
    paged_kv_cache: PagedKVCache,
    block_tables: torch.Tensor,
    seq_lens_kv: torch.Tensor,
    block_indptr: torch.Tensor,
    block_indices: torch.Tensor,
    q_block_size: int,
    kv_block_size: int,
    *,
    max_seq_len_kv: int,
    kv_valid_bits: torch.Tensor | None = None,
    mask_type: Literal["dense", "causal"] = "dense",
    share_pattern_across_kv_heads: bool = False,
    sm_scale: GlobalScale | None = None,
    output_scale: GlobalScale = 1.0,
    out: torch.Tensor | None = None,
    softmax_rescale_threshold_log2: float = SOFTMAX_RESCALE_THRESHOLD_LOG2,
    enable_pdl: bool | None = None,
) -> torch.Tensor:
    """Plan and run one fixed-Q paged block-sparse attention launch.

    This convenience entry point synchronously validates the live page tables,
    K/V lengths, and sparse metadata, creates a capacity-only temporary plan,
    then forwards the inspected tensors through the trusted live run API. It
    cannot run during CUDA Graph capture; plan a wrapper outside capture and
    capture only :meth:`BlockSparsePagedTSWrapper.run` instead.

    Parameters
    ----------
    q : torch.Tensor
        Compact query tensor ``[B, Sq, Hq, D]``.
    paged_kv_cache : PagedKVCache
        Either a combined cache ``[P, 2, Hkv, page_size, D]`` or a ``(K, V)``
        tuple whose tensors are ``[P, Hkv, page_size, D]``.
    block_tables : torch.Tensor
        Int32 physical page IDs ``[B, C]``, contiguous within each row and free
        to use a padded outer row stride. ``C * page_size`` must cover
        ``max_seq_len_kv``; only the first ``ceil(seq_lens_kv[b] / page_size)``
        entries of each row are read.
    seq_lens_kv : torch.Tensor
        Contiguous Int32 per-request logical KV lengths with shape ``[B]``.
    block_indptr : torch.Tensor
        Contiguous Int32 BSR row offsets with shape
        ``[B, Hpattern, ceil(Sq / q_block_size) + 1]``. Hpattern is one for
        shared patterns and Hkv otherwise.
    block_indices : torch.Tensor
        Contiguous Int32 logical KV-block IDs referenced by ``block_indptr``.
    q_block_size : int
        Positive number of logical query tokens represented by one BSR row.
        The product with ``Hq / Hkv`` must be divisible by 8 so a physical Q
        tile does not cross row boundaries.
    kv_block_size : int
        Number of logical KV tokens represented by one BSR block ID; it must
        be 8, 16, 32, or a positive multiple of 64.
    max_seq_len_kv : int
        Static maximum logical K/V length used for planning.
    kv_valid_bits : torch.Tensor, optional
        Contiguous UInt32 logical-token validity bitmap
        ``[B, ceil(max_seq_len_kv / 32)]``.
    mask_type : {"dense", "causal"}, optional
        Attention mask applied inside each selected sparse block.
    sm_scale : float or torch.Tensor, optional
        Global softmax multiplier in natural exponential units, default ``1 / sqrt(D)``.
    output_scale : float or torch.Tensor, optional
        Global output multiplier, including restored Sage V means, default 1.
    out : torch.Tensor, optional
        Caller-owned compact output buffer ``[B, Sq, Hq, D]``.
        Must not overlap any live input; storage overlap is not checked.
    softmax_rescale_threshold_log2 : float, optional
        Binades a row maximum may rise before the output is rescaled, 0 to 8
        (default 8); see :meth:`BlockSparseTSWrapper.plan`.

    share_pattern_across_kv_heads : bool
        False (default) uses one pattern per KV head. True requires a singleton
        pattern-head axis and reuses those rows across all physical KV heads.
    enable_pdl : bool, optional
        Launch with programmatic dependent launch (PDL). ``None`` (default)
        enables it on devices that support PDL; see
        :meth:`BlockSparsePagedTSWrapper.plan`. The synchronous inspection of
        the live metadata is a plain stream-ordered launch.

    Returns
    -------
    torch.Tensor
        The compact output tensor; identical to ``out`` when provided.
    """

    if not isinstance(q, torch.Tensor):
        raise TypeError("q must be a torch.Tensor")
    if q.ndim != 4:
        raise ValueError("q must be rank 4 compact BSHD")
    if out is not None and not isinstance(out, torch.Tensor):
        raise TypeError("out must be a torch.Tensor")

    batch_size, seq_len_q, num_qo_heads, head_dim = map(int, q.shape)
    metadata_device, _ = resolve_cuda_device(q.device)
    validate_runtime_device(metadata_device)
    paged = validate_paged_kv_storage(
        PagedKVStorage(
            paged_kv_cache=paged_kv_cache,
            block_tables=block_tables,
            seq_lens_kv=seq_lens_kv,
        ),
        expected_device=q.device,
        expected_batch_size=batch_size,
        seq_len_kv=max_seq_len_kv,
    )
    if paged.head_dim != head_dim:
        raise ValueError(
            "Q and paged K/V head dimensions must agree: "
            f"expected {head_dim}, got {paged.head_dim}"
        )

    use_kv_valid_bits = kv_valid_bits is not None
    static = validate_block_sparse_static_profile(
        batch_size=batch_size,
        seq_len_q=seq_len_q,
        seq_len_kv=max_seq_len_kv,
        num_qo_heads=num_qo_heads,
        num_kv_heads=paged.num_kv_heads,
        head_dim=head_dim,
        q_block_size=q_block_size,
        kv_block_size=kv_block_size,
        page_size=paged.page_size,
        use_kv_valid_bits=use_kv_valid_bits,
        share_pattern_across_kv_heads=share_pattern_across_kv_heads,
        mask_type=mask_type,
        q_dtype=q.dtype,
        kv_dtype=paged.k.dtype,
        output_dtype=q.dtype if out is None else out.dtype,
    )
    validate_block_sparse_metadata(
        sparse_format="bsr",
        block_indptr=block_indptr,
        block_indices=block_indices,
        exact_block_bits=None,
        kv_valid_bits=kv_valid_bits,
        device=metadata_device,
        batch_size=static.batch_size,
        seq_len_q=static.seq_len_q,
        seq_len_kv=static.seq_len_kv,
        num_pattern_heads=num_sparse_pattern_heads(
            static.num_kv_heads, static.share_pattern_across_kv_heads
        ),
        q_block_size=static.q_block_size,
        kv_block_size=static.kv_block_size,
        use_kv_valid_bits=static.use_kv_valid_bits,
    )
    max_blocks_per_row = inspect_paged_block_sparse_metadata(
        block_indptr,
        block_indices,
        block_tables,
        seq_lens_kv,
        static=static,
        num_physical_kv_pages=paged.payload.num_physical_kv_pages,
        stream=torch.cuda.current_stream(metadata_device),
    )

    wrapper = BlockSparsePagedTSWrapper()
    assert static.page_size is not None
    wrapper.plan(
        static.batch_size,
        static.seq_len_q,
        static.seq_len_kv,
        static.num_qo_heads,
        static.num_kv_heads,
        static.head_dim,
        static.q_block_size,
        static.kv_block_size,
        static.page_size,
        device=metadata_device,
        max_blocks_per_row=max_blocks_per_row,
        use_kv_valid_bits=static.use_kv_valid_bits,
        mask_type=static.mask_type,
        q_data_type=static.q_dtype,
        kv_data_type=static.kv_dtype,
        o_data_type=static.output_dtype,
        share_pattern_across_kv_heads=static.share_pattern_across_kv_heads,
        softmax_rescale_threshold_log2=softmax_rescale_threshold_log2,
        sm_scale=sm_scale,
        output_scale=output_scale,
        enable_pdl=enable_pdl,
    )
    return wrapper.run(
        q,
        paged_kv_cache,
        block_tables,
        seq_lens_kv,
        block_indptr,
        block_indices,
        kv_valid_bits=kv_valid_bits,
        sm_scale=sm_scale,
        output_scale=output_scale,
        out=out,
    )


@flashinfer_experimental_api
def get_prims_ts_block_sparse_workspace_size(
    batch_size: int,
    seq_len_q: int,
    seq_len_kv: int,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    q_block_size: int | None = None,
    kv_block_size: int | None = None,
    *,
    device: torch.device | str | int | None = None,
    page_size: int | None = None,
    max_blocks_per_row: int | None = None,
    use_kv_valid_bits: bool = False,
    sparse_format: Literal["bsr", "bitmask"] = "bsr",
    use_proxy_routes: bool = False,
    use_block_sparse: bool = True,
    share_pattern_across_kv_heads: bool = False,
    mask_type: Literal["dense", "causal"] = "dense",
    q_data_type: torch.dtype = torch.float16,
    k_data_type: torch.dtype | None = None,
    v_data_type: torch.dtype | None = None,
    kv_data_type: torch.dtype | None = None,
    o_data_type: torch.dtype | None = None,
    sage_config: SageAttentionConfig | None = None,
    softmax_rescale_threshold_log2: float = SOFTMAX_RESCALE_THRESHOLD_LOG2,
) -> int:
    """Return mutable caller-workspace bytes for a contiguous or paged block-sparse plan.

    Covers per-run route scratch and Sage prepared scales (0 bytes for a dense,
    non-Sage plan). Read-only ABI placeholders and uniform route offsets use
    process-lifetime immutable caches, so passing a caller-owned
    ``workspace_buffer`` of at least this size to ``plan()`` leaves no
    plan-owned GPU buffers pinned by captured CUDA graphs. Workspace bytes are
    monotonic in ``batch_size``, ``seq_len_q``, ``seq_len_kv``, and
    ``max_blocks_per_row``, so sizing at maximum capacities bounds all smaller
    plans sharing one buffer on one stream.
    """
    if page_size is not None:
        if not use_block_sparse or sparse_format != "bsr" or use_proxy_routes:
            raise ValueError(
                "paged block-sparse plans require use_block_sparse=True, "
                "sparse_format='bsr', and use_proxy_routes=False"
            )
        if sage_config is not None:
            raise ValueError("paged block-sparse plans do not accept sage_config")
        if max_blocks_per_row is None:
            raise ValueError("max_blocks_per_row is required by a block-sparse plan")
        k_data_type, v_data_type = resolve_kv_dtypes(
            q_data_type, k_data_type, v_data_type, kv_data_type
        )
        static = validate_block_sparse_static_profile(
            batch_size=batch_size,
            seq_len_q=seq_len_q,
            seq_len_kv=seq_len_kv,
            num_qo_heads=num_qo_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            q_block_size=q_block_size,
            kv_block_size=kv_block_size,
            page_size=page_size,
            use_kv_valid_bits=use_kv_valid_bits,
            share_pattern_across_kv_heads=share_pattern_across_kv_heads,
            mask_type=mask_type,
            q_dtype=q_data_type,
            kv_dtype=k_data_type,
            v_dtype=v_data_type,
            output_dtype=o_data_type,
            max_blocks_per_row=max_blocks_per_row,
            softmax_rescale_threshold_log2=softmax_rescale_threshold_log2,
        )
    else:
        if use_block_sparse:
            if max_blocks_per_row is None:
                raise ValueError(
                    "max_blocks_per_row is required by a block-sparse plan"
                )
            validate_contiguous_route_mode(sparse_format, use_proxy_routes)
        else:
            validate_dense_contiguous_plan_inputs(
                (
                    ("max_blocks_per_row", max_blocks_per_row, None),
                    ("use_kv_valid_bits", use_kv_valid_bits, False),
                    ("sparse_format", sparse_format, "bsr"),
                    ("use_proxy_routes", use_proxy_routes, False),
                    (
                        "share_pattern_across_kv_heads",
                        share_pattern_across_kv_heads,
                        False,
                    ),
                )
            )
        k_data_type, v_data_type = resolve_kv_dtypes(
            q_data_type, k_data_type, v_data_type, kv_data_type
        )
        static = validate_block_sparse_static_profile(
            batch_size=batch_size,
            seq_len_q=seq_len_q,
            seq_len_kv=seq_len_kv,
            num_qo_heads=num_qo_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            q_block_size=q_block_size,
            kv_block_size=kv_block_size,
            use_kv_valid_bits=use_kv_valid_bits,
            share_pattern_across_kv_heads=share_pattern_across_kv_heads,
            mask_type=mask_type,
            q_dtype=q_data_type,
            kv_dtype=k_data_type,
            v_dtype=v_data_type,
            output_dtype=o_data_type,
            max_blocks_per_row=(
                max_blocks_per_row if use_block_sparse else CAPACITY_UNSET
            ),
            sage=sage_config,
            use_block_sparse=use_block_sparse,
            softmax_rescale_threshold_log2=softmax_rescale_threshold_log2,
        )
        if use_proxy_routes and static.mask_type != "dense":
            raise ValueError("block-sparse proxy routes require mask_type='dense'")

    resolved_device, device_index = resolve_cuda_device(device)
    validate_runtime_device(resolved_device)
    num_rows, max_row_route_capacity = block_sparse_route_capacity(
        static, use_proxy_routes=use_proxy_routes
    )
    with torch.cuda.device(device_index):
        spec = resolve_block_sparse_launch_spec(
            device_index=device_index,
            batch_size=static.batch_size,
            seq_len_q=static.seq_len_q,
            seq_len_kv=static.seq_len_kv,
            num_qo_heads=static.num_qo_heads,
            num_kv_heads=static.num_kv_heads,
            share_pattern_across_kv_heads=static.share_pattern_across_kv_heads,
            head_dim=static.head_dim,
            q_block_size=static.q_block_size,
            kv_block_size=static.kv_block_size,
            kv_route_size=static.kv_route_size,
            page_size=static.page_size,
            dtype_key=static.dtype_key,
            mask_type=static.mask_type,
            use_kv_valid_bits=static.use_kv_valid_bits,
            max_row_route_capacity=max_row_route_capacity,
            sparse_format=sparse_format,
            use_proxy_routes=use_proxy_routes,
            use_block_sparse=static.use_block_sparse,
            out_dtype_key=static.out_dtype_key,
            v_dtype_key=static.v_dtype_key,
            sage=static.sage,
            scale_types=(False, False),
            softmax_rescale_threshold_log2=static.softmax_rescale_threshold_log2,
            enable_pdl=False,
        )
    route_words = (
        BlockSparseRouteLayout.create(
            kv_route_size=static.kv_route_size,
            kv_block_size=static.kv_block_size,
            page_size=static.page_size,
            has_token_bits=spec.prepares_score_words,
            route_metadata_capacity=num_rows * max_row_route_capacity,
            num_rows=num_rows,
        ).workspace_size_words
        if static.use_block_sparse
        else 0
    )
    sage_words = (
        spec.sage_scales.total_words(static.batch_size * static.num_kv_heads)
        if spec.sage_scales is not None
        else 0
    )
    _, _, total_bytes = resolve_block_sparse_workspace_sections(
        route_words=route_words,
        sage_words=sage_words,
    )
    del resolved_device
    return total_bytes


__all__ = [
    "BlockSparsePagedTSWrapper",
    "BlockSparseTSWrapper",
    "block_sparse_attention",
    "block_sparse_attention_with_paged_kv_cache",
    "get_prims_ts_block_sparse_workspace_size",
]
