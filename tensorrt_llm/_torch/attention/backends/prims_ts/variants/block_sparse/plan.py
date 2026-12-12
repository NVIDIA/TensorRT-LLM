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

"""Atomic wrapper plan state and CUDA-stream lifetime management."""

from collections.abc import Callable
from dataclasses import dataclass
import functools
import math
import _thread
from typing import Concatenate, Literal, ParamSpec, Protocol, TypeVar, cast

import torch

from flashinfer.utils import ceil_div

from ...common.scales import GlobalScale, normalize_scale, scale_types
from ...common.workspace import (
    WorkspaceSection,
    align_up,
    append_workspace_section,
    get_cached_constant_tensor,
    get_cached_strided_offsets,
    validate_workspace_buffer,
    workspace_section_view,
)
from ..sage.config import (
    SageAttentionConfig,
    sage_scale_shapes,
    validate_int8_qk_device,
)
from .common import (
    SIGNED_INT32_MAX,
    block_sparse_proxy_summary_geometry,
    num_sparse_pattern_heads,
)
from .compile import get_compiled_block_sparse
from .config import BlockSparseStaticProfile, resolve_block_sparse_launch_spec
from ..sage.layout import SageScaleLayout
from .prepared import BlockSparseRouteLayout

P = ParamSpec("P")
R = TypeVar("R")


@dataclass(frozen=True)
class BlockSparsePlanState:
    """One complete launch state published by a block-sparse wrapper.

    Every block-sparse state executes one ``prepare -> prepared-route
    attention`` adapter, including a pattern whose rows select every KV block;
    a dense state skips route preparation. A Sage state of either kind
    prepares its scales first. Caller BSR and token mask tensors belong to
    individual runs and are never retained here.

    Runtime geometry, dtypes, the compiled launch, and the readiness event are
    published together. ``run()`` therefore sees either the complete old state
    or the complete new one, never a mix. Plan-owned row offsets describe
    uniform capacity slices. Mutable route scratch, the optional unmasked-ABI
    dummy mask, a Sage state's mutable prepared scales, and the event are also
    state-owned. Policy is immutable after publication; the cached compiled
    adapter is shared read-only.

    One revision owns one mutable route workspace and, for a Sage state, one
    mutable prepared-scale buffer that every run rewrites. Ordered runs on one
    stream, or externally synchronized cross-stream runs, are valid. Unordered
    concurrent runs of the same revision are unsupported because their prepare
    launches would race. Different wrappers and published revisions own
    independent workspaces.

    Caller routing storage must outlive its queued run or captured graph.
    ``record_stream()`` extends allocator lifetime for eager runs only; it
    cannot prevent in-place modification or replace graph ownership.
    """

    use_block_sparse: bool
    sparse_format: Literal["bsr", "bitmask"]
    use_proxy_routes: bool
    device: torch.device
    batch_size: int
    seq_len_q: int
    seq_len_kv: int
    num_qo_heads: int
    num_kv_heads: int
    head_dim: int
    q_block_size: int
    kv_block_size: int
    q_dtype: torch.dtype
    kv_dtype: torch.dtype
    v_dtype: torch.dtype
    output_dtype: torch.dtype
    use_kv_valid_bits: bool
    page_size: int | None
    sage: SageAttentionConfig | None
    # Expected shape of every Sage scale tensor, by field name.
    sage_scale_shapes: dict[str, tuple[int, ...]] | None

    # Only an unmasked specialization needs a shape-correct ABI placeholder;
    # dense plans own neither it nor route storage.
    dummy_kv_valid_bits: torch.Tensor | None

    # Immutable row capacities and mutable per-run route payload.
    row_route_offsets: torch.Tensor | None
    route_workspace: torch.Tensor | None
    # Mutable per-run prepared scales of a Sage plan, in the layout the plan
    # compiled.
    sage_scales: torch.Tensor | None
    sage_scales_layout: SageScaleLayout | None
    # Semantic row bound; unlike route capacity, this distinguishes
    # multiple semantic blocks packed into one prepared route.
    max_blocks_per_row: int | None

    policy: tuple[tuple[str, object], ...]
    compiled: Callable[..., object]

    # All plan-stream work happens-before run after waiting on this event.
    # Caller-workspace plans issue no plan-stream GPU work (cached constants
    # synchronize on first creation), so ready_event is None and cross-stream
    # CUDA graphs never capture an external event owned by the plan.
    ready_event: torch.cuda.Event | None
    ready_stream_handle: int
    share_pattern_across_kv_heads: bool = False
    sm_scale: GlobalScale = 1.0
    output_scale: GlobalScale = 1.0
    owns_workspace: bool = True


class PlanLockOwner(Protocol):
    """Structural type required by the plan-serialization decorator."""

    plan_lock: _thread.LockType


S = TypeVar("S", bound=PlanLockOwner)


def allocate_dummy_kv_valid_bits(
    *,
    batch_size: int,
    seq_len_kv: int,
    device: torch.device,
) -> torch.Tensor:
    """Return a read-only cached zero placeholder matching the prepare ABI."""

    words = (seq_len_kv + 31) // 32
    return get_cached_constant_tensor(
        device,
        numel=batch_size * words,
        dtype=torch.uint32,
        fill_value=0,
    ).view(batch_size, words)


def allocate_route_storage(
    *,
    device: torch.device,
    route_layout: BlockSparseRouteLayout,
    uniform_row_route_capacity: int,
    route_workspace: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return read-only uniform route offsets and mutable route scratch."""

    expected_capacity = route_layout.num_rows * uniform_row_route_capacity
    if expected_capacity != route_layout.route_metadata_capacity:
        raise RuntimeError("uniform row capacity does not match route layout")
    if expected_capacity > SIGNED_INT32_MAX:
        raise OverflowError(
            "block-sparse route capacity must fit in signed int32: "
            f"got {expected_capacity}"
        )
    row_route_offsets = get_cached_strided_offsets(
        device,
        count=route_layout.num_rows + 1,
        stride=int(uniform_row_route_capacity),
    )
    if route_workspace is None:
        route_workspace = torch.empty(
            route_layout.workspace_size_words,
            dtype=torch.int32,
            device=device,
        )
    return row_route_offsets, route_workspace


def resolve_block_sparse_workspace_sections(
    *,
    route_words: int,
    sage_words: int,
) -> tuple[WorkspaceSection | None, WorkspaceSection | None, int]:
    """Lay out mutable block-sparse route and Sage scale scratch sections."""

    byte_end = 0
    route_section: WorkspaceSection | None = None
    sage_section: WorkspaceSection | None = None
    if route_words > 0:
        route_section, byte_end = append_workspace_section(
            byte_end, (route_words,), torch.int32
        )
    if sage_words > 0:
        sage_section, byte_end = append_workspace_section(
            byte_end, (sage_words,), torch.float32
        )
    return route_section, sage_section, align_up(byte_end) if byte_end > 0 else 0


def block_sparse_route_capacity(
    static: BlockSparseStaticProfile, *, use_proxy_routes: bool
) -> tuple[int, int]:
    """Return ``(prepared rows, route capacity per row)`` of one plan.

    A dense plan has none; a proxy plan adds its summary routes to every row.
    """

    if not static.use_block_sparse:
        return 0, 0
    assert static.max_blocks_per_row is not None
    num_rows = (
        static.batch_size
        * num_sparse_pattern_heads(
            static.num_kv_heads, static.share_pattern_across_kv_heads
        )
        * ceil_div(static.seq_len_q, static.q_block_size)
    )
    if num_rows > SIGNED_INT32_MAX:
        raise OverflowError("row_count must fit in signed int32")
    max_row_route_capacity = ceil_div(
        static.max_blocks_per_row * static.kv_block_size,
        static.kv_route_size,
    )
    if use_proxy_routes:
        num_summaries, _ = block_sparse_proxy_summary_geometry(
            static.seq_len_kv,
            static.kv_block_size,
        )
        max_row_route_capacity += ceil_div(num_summaries, static.kv_route_size)
    return num_rows, max_row_route_capacity


def build_block_sparse_plan_state(
    static: BlockSparseStaticProfile,
    *,
    device: torch.device,
    device_index: int,
    plan_stream: torch.cuda.Stream,
    sparse_format: Literal["bsr", "bitmask"] = "bsr",
    use_proxy_routes: bool = False,
    sm_scale: GlobalScale | None = None,
    output_scale: GlobalScale = 1.0,
    enable_pdl: bool = False,
    workspace_buffer: torch.Tensor | None = None,
) -> BlockSparsePlanState:
    """Build one format- and route-specialized plan atomically."""

    sm_scale = normalize_scale(
        1.0 / math.sqrt(static.head_dim) if sm_scale is None else sm_scale,
        "sm_scale",
        device,
    )
    output_scale = normalize_scale(output_scale, "output_scale", device)
    if static.page_size is not None:
        assert sparse_format == "bsr" and not use_proxy_routes
    validate_int8_qk_device(static.q_dtype, device_index)
    num_rows, max_row_route_capacity = block_sparse_route_capacity(
        static, use_proxy_routes=use_proxy_routes
    )
    scale_shapes = None
    if static.sage is not None:
        scale_shapes = sage_scale_shapes(
            static.sage,
            batch_size=static.batch_size,
            seq_len_q=static.seq_len_q,
            seq_len_kv=static.seq_len_kv,
            num_qo_heads=static.num_qo_heads,
            num_kv_heads=static.num_kv_heads,
            head_dim=static.head_dim,
            summary_seq_len=(
                ceil_div(static.seq_len_kv, static.kv_block_size)
                if use_proxy_routes
                else None
            ),
        )
    with torch.cuda.device(device_index), torch.cuda.stream(plan_stream):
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
            scale_types=scale_types(sm_scale, output_scale),
            softmax_rescale_threshold_log2=static.softmax_rescale_threshold_log2,
            enable_pdl=enable_pdl,
        )
        policy = (
            *spec.policy,
            ("max_blocks_per_row", static.max_blocks_per_row),
        )
        compiled = get_compiled_block_sparse(spec.compile_key)
        dummy_kv_valid_bits = None
        row_route_offsets = None
        route_workspace = None
        sage_scales = None
        route_layout = (
            BlockSparseRouteLayout.create(
                kv_route_size=static.kv_route_size,
                kv_block_size=static.kv_block_size,
                page_size=static.page_size,
                has_token_bits=spec.prepares_score_words,
                route_metadata_capacity=num_rows * max_row_route_capacity,
                num_rows=num_rows,
            )
            if static.use_block_sparse
            else None
        )
        route_words = (
            route_layout.workspace_size_words if route_layout is not None else 0
        )
        sage_words = (
            spec.sage_scales.total_words(static.batch_size * static.num_kv_heads)
            if spec.sage_scales is not None
            else 0
        )
        route_section, sage_section, total_workspace_bytes = (
            resolve_block_sparse_workspace_sections(
                route_words=route_words,
                sage_words=sage_words,
            )
        )
        owns_workspace = False
        if total_workspace_bytes > 0:
            if workspace_buffer is not None:
                validate_workspace_buffer(
                    workspace_buffer,
                    device=device,
                    required_bytes=total_workspace_bytes,
                )
                if route_section is not None:
                    route_workspace = workspace_section_view(
                        workspace_buffer, route_section
                    )
                if sage_section is not None:
                    sage_scales = workspace_section_view(workspace_buffer, sage_section)
            else:
                owns_workspace = True
                if sage_words > 0:
                    sage_scales = torch.empty(
                        sage_words,
                        dtype=torch.float32,
                        device=device,
                    )
        if static.use_block_sparse:
            assert route_layout is not None
            if not static.use_kv_valid_bits:
                dummy_kv_valid_bits = allocate_dummy_kv_valid_bits(
                    batch_size=static.batch_size,
                    seq_len_kv=static.seq_len_kv,
                    device=device,
                )
            row_route_offsets, route_workspace = allocate_route_storage(
                device=device,
                route_layout=route_layout,
                uniform_row_route_capacity=max_row_route_capacity,
                route_workspace=route_workspace,
            )
        ready_event = (
            record_block_sparse_plan_ready_event(plan_stream)
            if owns_workspace
            else None
        )

    return BlockSparsePlanState(
        use_block_sparse=static.use_block_sparse,
        sparse_format=sparse_format,
        use_proxy_routes=use_proxy_routes,
        device=device,
        batch_size=static.batch_size,
        seq_len_q=static.seq_len_q,
        seq_len_kv=static.seq_len_kv,
        num_qo_heads=static.num_qo_heads,
        num_kv_heads=static.num_kv_heads,
        head_dim=static.head_dim,
        q_block_size=static.q_block_size,
        kv_block_size=static.kv_block_size,
        q_dtype=static.q_dtype,
        kv_dtype=static.kv_dtype,
        v_dtype=static.v_dtype,
        output_dtype=static.output_dtype,
        use_kv_valid_bits=static.use_kv_valid_bits,
        page_size=static.page_size,
        sage=static.sage,
        sm_scale=sm_scale,
        output_scale=output_scale,
        sage_scale_shapes=scale_shapes,
        dummy_kv_valid_bits=dummy_kv_valid_bits,
        row_route_offsets=row_route_offsets,
        route_workspace=route_workspace,
        sage_scales=sage_scales,
        sage_scales_layout=spec.sage_scales,
        max_blocks_per_row=static.max_blocks_per_row,
        policy=policy,
        compiled=compiled,
        ready_event=ready_event,
        ready_stream_handle=plan_stream.cuda_stream,
        share_pattern_across_kv_heads=static.share_pattern_across_kv_heads,
        owns_workspace=owns_workspace,
    )


def record_block_sparse_plan_ready_event(
    stream: torch.cuda.Stream,
) -> torch.cuda.Event:
    """Record the event that closes every plan-owned GPU operation."""

    # External events remain legal wait dependencies inside CUDA Graph capture.
    event = torch.cuda.Event(external=True)
    event.record(stream)
    return event


def serialize_plan(
    method: Callable[Concatenate[S, P], R],
) -> Callable[Concatenate[S, P], R]:
    """Serialize plan calls without making run wait for a replan."""

    @functools.wraps(method)
    def serialized(self: S, /, *args: P.args, **kwargs: P.kwargs) -> R:
        with self.plan_lock:
            return method(self, *args, **kwargs)

    return cast(Callable[Concatenate[S, P], R], serialized)


def wait_and_record_block_sparse_plan(
    state: BlockSparsePlanState,
    stream: torch.cuda.Stream,
) -> None:
    """Acquire one state on ``stream`` and retain all plan-owned launch storage."""

    if stream.device != state.device:
        raise ValueError("run stream must share the planned CUDA device")
    if (
        state.ready_event is not None
        and stream.cuda_stream != state.ready_stream_handle
    ):
        stream.wait_event(state.ready_event)

    if state.route_workspace is not None:
        state.route_workspace.record_stream(stream)
    if state.sage_scales is not None:
        state.sage_scales.record_stream(stream)


__all__ = [
    "BlockSparsePlanState",
    "allocate_dummy_kv_valid_bits",
    "allocate_route_storage",
    "block_sparse_route_capacity",
    "build_block_sparse_plan_state",
    "record_block_sparse_plan_ready_event",
    "resolve_block_sparse_workspace_sections",
    "serialize_plan",
    "wait_and_record_block_sparse_plan",
]
