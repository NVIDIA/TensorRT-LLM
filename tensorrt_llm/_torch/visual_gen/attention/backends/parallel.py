# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""
Parallelism Wrappers

Wraps any attention backend with a parallelism strategy. Not a standalone
backend — compose around a real backend (VANILLA/TRTLLM/FA4/CUTEDSL).

"""

from itertools import count
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Dict, Optional, Protocol
from weakref import WeakValueDictionary

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
import torch.nn.functional as F

if TYPE_CHECKING:
    from ...mapping import VisualGenMapping

from tensorrt_llm._torch.cute_dsl_utils import install_cutlass_dsl_compatibility
from tensorrt_llm._torch.distributed import all_to_all_4d, all_to_all_5d

from ....attention.backends.interface import PredefinedAttentionMask
from ...cuda_graph_runner import in_cuda_graph_runner_scope
from ...parallel.ulysses_ce_exchange import ulysses_ce_exchange
from ...parallel.ulysses_head_plan import plan_head_groups, resolve_ulysses_head_plan
from ...ulysses_ce_context import HeadChunkedUlysses, log_ulysses_ce_fallback
from ...utils import Modality, modality_tags
from .cudnn import CuDNNAttention
from .cute_dsl import CuTeDSLAttention
from .dense_fp8 import is_per_tensor_fp8
from .interface import AttentionBackend, AttentionTensorLayout
from .trtllm import TrtllmAttention
from .vanilla import VanillaAttention

_flash_attn_combine_import_error = None
try:
    install_cutlass_dsl_compatibility()
    from flash_attn.cute.interface import flash_attn_combine as _flash_attn_combine
except (AttributeError, ImportError, OSError) as e:
    _flash_attn_combine = None
    _flash_attn_combine_import_error = e


_REPLICATED_KV_KWARGS = (
    "replicated_k",
    "replicated_v",
    "replicated_k_lengths",
    "global_generated_seq_len",
)
_CE_QUERY_TILE_ROWS = 256
_STATIC_QKV_SCALE_KWARGS = ("static_q_scale", "static_k_scale", "static_v_scale")
# On measured B300 H3 Q/K/V, BF16 SDPA groups below four change reduction kernels
# and rounding. Apply the conservative floor to grouped Vanilla calls.
_SDPA_MIN_GROUP_HEADS = 4


class _UlyssesCEContext(Protocol):
    def get_exchange(self, group: dist.ProcessGroup, plan: str) -> HeadChunkedUlysses: ...


def _gather_token_tags(
    tags: torch.Tensor, group: dist.ProcessGroup, group_size: int, device: torch.device
) -> torch.Tensor:
    """All-gather 1-D rank-local modality tags along ``group``."""
    tags = tags.to(device=device, dtype=torch.int32)
    if group_size == 1:
        return tags
    recv = tags.new_empty(group_size, tags.shape[0])
    dist.all_gather_into_tensor(recv.view(-1), tags.contiguous().view(-1), group=group)
    return recv.reshape(-1)


def _replicated_kv_tags(
    base_tags: object,
    fallback_q_tags: object,
    gen_k_len: int,
    context_len: int,
    valid_gen_len: int,
    device: torch.device,
) -> Modality | torch.Tensor | None:
    """Return kv_token_tags for ``[replicated text | generated K/V[:valid_gen_len]]``."""
    src = base_tags if base_tags is not None else fallback_q_tags
    if src is None:
        return None
    if isinstance(src, Modality):
        if src is Modality.NONE:
            return src
        if context_len == 0:
            return src
        if valid_gen_len == 0 or src is Modality.TEXT:
            return Modality.TEXT
        return modality_tags((Modality.TEXT, context_len), (src, valid_gen_len), device=device)
    if isinstance(src, torch.Tensor) and src.ndim == 1 and src.shape[0] == gen_k_len:
        gen_tags = src[:valid_gen_len].to(device=device, dtype=torch.int32)
        if context_len == 0:
            return gen_tags.contiguous()
        ctx_tags = torch.full((context_len,), int(Modality.TEXT), dtype=torch.int32, device=device)
        return torch.cat([ctx_tags, gen_tags], dim=0)
    return base_tags


def _pop_replicated_kv(kwargs):
    replicated_k, replicated_v, replicated_k_lengths, global_generated_seq_len = (
        kwargs.pop(key, None) for key in _REPLICATED_KV_KWARGS
    )
    required_values = (replicated_k, replicated_v, global_generated_seq_len)
    if any(value is not None for value in required_values) and not all(
        value is not None for value in required_values
    ):
        raise ValueError(
            "Replicated K/V requires replicated_k, replicated_v, and global_generated_seq_len."
        )
    if replicated_k_lengths is not None and replicated_k is None:
        raise ValueError("Replicated K/V lengths require replicated K/V tensors.")
    # None means every sample uses the complete, already-trimmed replicated cache.
    return replicated_k, replicated_v, replicated_k_lengths, global_generated_seq_len


@torch.compiler.disable
def _run_attention_with_replicated_kv(
    inner_backend: AttentionBackend,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    replicated_k: torch.Tensor,
    replicated_v: torch.Tensor,
    replicated_k_lengths: torch.Tensor,
    valid_generated_seq_len: int,
    kwargs: dict[str, object],
    *,
    context_start: int = 0,
    context_end: Optional[int] = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run attention with exact generated and replicated K/V prefixes.

    Replicated text precedes generated K/V, matching unsharded Cosmos3 attention.
    Unequal prefixes are evaluated per sample so backends never receive padded
    keys or a dense padding mask. The helper is outside ``torch.compile`` so
    prompt-length values do not specialize generator-block graphs.
    """
    if k.ndim != 4 or replicated_k.ndim != 4:
        raise ValueError("Generated and replicated K/V must use [B, S, H, D] layout.")
    if k.shape != v.shape:
        raise ValueError(f"Generated k and v shapes must match, got {k.shape} and {v.shape}.")
    if replicated_k.shape != replicated_v.shape:
        raise ValueError(
            "Replicated k and v shapes must match, got "
            f"{replicated_k.shape} and {replicated_v.shape}."
        )
    if k.shape[0] != replicated_k.shape[0] or k.shape[2:] != replicated_k.shape[2:]:
        raise ValueError(
            "Generated and replicated K/V batch, head, and head-dim shapes must match, got "
            f"{k.shape} and {replicated_k.shape}."
        )
    if k.device != replicated_k.device or k.dtype != replicated_k.dtype:
        raise ValueError("Generated and replicated K/V must have the same device and dtype.")
    if replicated_k_lengths.device.type != "cpu":
        raise ValueError("Replicated K/V lengths must be cached on the CPU.")
    if replicated_k_lengths.ndim != 1 or replicated_k_lengths.shape[0] != k.shape[0]:
        raise ValueError(
            f"Expected {k.shape[0]} replicated K/V lengths, got "
            f"shape {tuple(replicated_k_lengths.shape)}."
        )
    if not 0 <= valid_generated_seq_len <= k.shape[1]:
        raise ValueError(
            "valid_generated_seq_len must be within the generated K/V sequence, got "
            f"{valid_generated_seq_len} for length {k.shape[1]}."
        )

    total_context_len = replicated_k.shape[1]
    context_end = total_context_len if context_end is None else context_end
    if not 0 <= context_start <= context_end <= total_context_len:
        raise ValueError(
            f"Invalid replicated K/V slice [{context_start}, {context_end}) for "
            f"length {total_context_len}."
        )
    replicated_k_lengths_host = replicated_k_lengths.tolist()
    if any(not 0 <= int(length) <= total_context_len for length in replicated_k_lengths_host):
        raise ValueError(
            f"Replicated K/V lengths must be in [0, {total_context_len}], got "
            f"{replicated_k_lengths_host}."
        )
    context_slice_len = context_end - context_start
    valid_context_lens = [
        min(max(int(length) - context_start, 0), context_slice_len)
        for length in replicated_k_lengths_host
    ]

    if kwargs.get("key_padding_mask") is not None:
        raise ValueError("Replicated K/V cannot be combined with an existing key_padding_mask.")
    base_kwargs = dict(kwargs)
    base_kwargs.pop("key_padding_mask", None)
    runner = inner_backend.forward_with_lse if return_lse else inner_backend.forward
    inner_layout = inner_backend.preferred_layout

    def _to_inner_layout(
        q_batch: torch.Tensor,
        k_batch: torch.Tensor,
        v_batch: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if inner_layout == AttentionTensorLayout.HND:
            return (
                q_batch.transpose(1, 2),
                k_batch.transpose(1, 2),
                v_batch.transpose(1, 2),
            )
        return q_batch, k_batch, v_batch

    def _call(
        q_batch: torch.Tensor,
        k_batch: torch.Tensor,
        v_batch: torch.Tensor,
        call_kwargs: dict[str, object],
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        q_batch, k_batch, v_batch = _to_inner_layout(q_batch, k_batch, v_batch)
        call_kwargs.update(
            {
                "batch_size": q_batch.shape[0],
                "seq_len": q.shape[1],
                "seq_len_kv": k_batch.shape[2]
                if inner_layout == AttentionTensorLayout.HND
                else k_batch.shape[1],
            }
        )
        return runner(q=q_batch, k=k_batch, v=v_batch, **call_kwargs)

    if all(length == valid_context_lens[0] for length in valid_context_lens):
        context_len = valid_context_lens[0]
        k_all = torch.cat(
            [
                replicated_k[:, context_start : context_start + context_len],
                k[:, :valid_generated_seq_len],
            ],
            dim=1,
        )
        v_all = torch.cat(
            [
                replicated_v[:, context_start : context_start + context_len],
                v[:, :valid_generated_seq_len],
            ],
            dim=1,
        )
        kv_tags = _replicated_kv_tags(
            base_kwargs.get("kv_token_tags"),
            base_kwargs.get("token_tags"),
            k.shape[1],
            context_len,
            valid_generated_seq_len,
            k.device,
        )
        if kv_tags is not None:
            base_kwargs["kv_token_tags"] = kv_tags
        return _call(q, k_all, v_all, base_kwargs)

    outputs: list[torch.Tensor] = []
    lses: list[torch.Tensor] = []
    batch_size = q.shape[0]
    for batch_idx, context_len in enumerate(valid_context_lens):
        k_all = torch.cat(
            [
                replicated_k[
                    batch_idx : batch_idx + 1,
                    context_start : context_start + context_len,
                ],
                k[batch_idx : batch_idx + 1, :valid_generated_seq_len],
            ],
            dim=1,
        )
        v_all = torch.cat(
            [
                replicated_v[
                    batch_idx : batch_idx + 1,
                    context_start : context_start + context_len,
                ],
                v[batch_idx : batch_idx + 1, :valid_generated_seq_len],
            ],
            dim=1,
        )
        call_kwargs = {
            key: value[batch_idx : batch_idx + 1]
            if key not in ("token_tags", "kv_token_tags")
            and torch.is_tensor(value)
            and value.ndim > 0
            and value.shape[0] == batch_size
            else value
            for key, value in base_kwargs.items()
        }
        kv_tags = _replicated_kv_tags(
            call_kwargs.get("kv_token_tags"),
            call_kwargs.get("token_tags"),
            k.shape[1],
            context_len,
            valid_generated_seq_len,
            k.device,
        )
        if kv_tags is not None:
            call_kwargs["kv_token_tags"] = kv_tags
        result = _call(
            q[batch_idx : batch_idx + 1],
            k_all,
            v_all,
            call_kwargs,
        )
        if return_lse:
            output, lse = result
            outputs.append(output)
            lses.append(lse)
        else:
            outputs.append(result)

    output = torch.cat(outputs, dim=0)
    if return_lse:
        return output, torch.cat(lses, dim=0)
    return output


_replicated_kv_backend_ids = count()
_replicated_kv_backends: WeakValueDictionary[int, AttentionBackend] = WeakValueDictionary()


@torch.library.custom_op(
    "trtllm::visual_gen_replicated_kv_attention",
    mutates_args=(),
    schema=(
        "(Tensor q, Tensor k, Tensor v, Tensor replicated_k, Tensor replicated_v, "
        "Tensor replicated_k_lengths, int valid_generated_seq_len, int backend_id, "
        "bool is_hnd, str[] tensor_kwarg_names, Tensor[] tensor_kwarg_values, "
        "Dict(str, Any) scalar_kwargs) -> Tensor"
    ),
)
def _compiled_attention_with_replicated_kv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    replicated_k: torch.Tensor,
    replicated_v: torch.Tensor,
    replicated_k_lengths: torch.Tensor,
    valid_generated_seq_len: int,
    backend_id: int,
    is_hnd: bool,
    tensor_kwarg_names: list[str],
    tensor_kwarg_values: list[torch.Tensor],
    scalar_kwargs: dict[str, object],
) -> torch.Tensor:
    """Keep exact-prefix attention opaque without introducing a graph break.

    The owning Ulysses wrapper keeps the selected backend alive. Weak references
    avoid retaining unloaded models, and monotonic IDs cannot alias a new backend.
    Tensor kwargs are explicit operator inputs so functionalization sees them.
    """
    kwargs = dict(scalar_kwargs)
    for tag_key in ("token_tags", "kv_token_tags"):
        if isinstance(kwargs.get(tag_key), int):
            kwargs[tag_key] = Modality(kwargs[tag_key])
    kwargs.update(zip(tensor_kwarg_names, tensor_kwarg_values))
    output = _run_attention_with_replicated_kv(
        _replicated_kv_backends[backend_id],
        q,
        k,
        v,
        replicated_k,
        replicated_v,
        replicated_k_lengths,
        valid_generated_seq_len,
        kwargs,
    )
    # Hoist the existing _output_a2a normalization into the operator so its
    # output strides do not depend on whether runtime text lengths are equal.
    if is_hnd:
        output = output.transpose(1, 2)
    elif output.ndim == 3:
        output = output.view(q.shape)
    return output.contiguous()


@_compiled_attention_with_replicated_kv.register_fake
def _compiled_attention_with_replicated_kv_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    replicated_k: torch.Tensor,
    replicated_v: torch.Tensor,
    replicated_k_lengths: torch.Tensor,
    valid_generated_seq_len: int,
    backend_id: int,
    is_hnd: bool,
    tensor_kwarg_names: list[str],
    tensor_kwarg_values: list[torch.Tensor],
    scalar_kwargs: dict[str, object],
) -> torch.Tensor:
    return q.new_empty(q.shape)


def post_permute_5d_to_4d(out_5d, P):
    """5D [P, B, Sp, H/P, D] → 4D [B, P*Sp, H/P, D] (block-by-rank gather).
    .contiguous() copies slot data out (layout-normalize for SDPA, decoupling
    from IPC slot lifetime). Inductor fuses permute+contig with downstream
    SDPA input prep."""
    _P, Bt, Spt, HpP, Dt = out_5d.shape
    return out_5d.permute(1, 0, 2, 3, 4).contiguous().view(Bt, _P * Spt, HpP, Dt)


def _ulysses_post_unscatter(q_5d, k_5d, v_5d, *, is_hnd):
    """One-launch fused replacement for the post-A2A 5D -> 4D chain.

    is_hnd=True  -> output [B, H, P*Sp, D] (VANILLA / torch SDPA)
    is_hnd=False -> output [B, P*Sp, H, D] (TRTLLM / FA4)
    """
    layout = 0 if is_hnd else 1
    return torch.ops.trtllm.ulysses_post_unscatter_qkv(q_5d, k_5d, v_5d, layout)


def _all_to_all_5d_raw(
    input: torch.Tensor,
    process_group: Optional[torch.distributed.ProcessGroup] = None,
) -> torch.Tensor:
    """Packed QKV A2A without the final Python unscatter.

    Input is [B, S/P, 3, H, D]. Output is the raw receive buffer
    [P, B, S/P, 3, H/P, D], ready for the native packed post-unscatter op.
    """
    world_size = torch.distributed.get_world_size(group=process_group)
    if world_size == 1:
        return input.unsqueeze(0)

    batch, seq, qkv_count, heads, head_dim = input.shape
    sharded_heads = heads // world_size
    inp = input.reshape(batch, seq, qkv_count, world_size, sharded_heads, head_dim)
    inp = inp.permute(3, 0, 1, 2, 4, 5).contiguous()

    out_flat = torch.empty_like(inp.flatten())
    torch.distributed.all_to_all_single(out_flat, inp.flatten(), group=process_group)
    return out_flat.view_as(inp)


def release_async_ulysses_op(pg_boxed: Optional[torch.ScriptObject]) -> None:
    """Release C++ AsyncUlyssesOp cached and retired slots for a boxed ProcessGroup.

    Call this on every rank in the group only after resetting CUDA graphs and
    draining streams that referenced the group's slots. The release clears the
    process-wide op cache entry keyed by group name.

    Args:
        pg_boxed: Boxed ``c10d::ProcessGroup`` ``ScriptObject``, or ``None``.
    """
    if pg_boxed is None:
        return
    torch.ops.trtllm.ulysses_a2a_async_release(pg_boxed)


class UlyssesAttention(AttentionBackend):
    """
    Ulysses Sequence Parallelism wrapper.

    Wraps any attention backend with sequence parallelism via all-to-all.
    Not a standalone backend -- compose around a real backend (VANILLA/TRTLLM).
    Backend-specific kwargs are forwarded to the inner backend. Sequence
    lengths are updated after all-to-all, and VSA gates are redistributed with
    the same sequence/head mapping as Q before they are forwarded. A ``kv`` plan
    (a forward over a K/V cache) is passed through untouched: its token count is
    the real tokens of all ranks, and rows past it after the exchange are padding.

    Architecture:
        Input:  [B, S/P, H, D] (sequence sharded across P processes)
        Step 1: All-to-All → [B, S, H/P, D] (gather sequence, shard heads)
        Step 2: Compute attention with wrapped backend (VANILLA or TRTLLM)
        Step 3: All-to-All → [B, S/P, H, D] (restore sequence sharding)
        Output: [B, S/P, H, D] (sequence sharded)

    Exchange modes:
    - Head-chunked: on a supported single-node CUDA group, overlap the input and output
      exchanges of neighboring head groups with dense attention. The copy engines exchange
      BF16 Q/K/V. Eligible backends then run BF16 or per-tensor FP8 attention.
      Both eager execution and warmed VisualGen-managed CUDA graphs are supported.
      Layers share one scratch slot. Eager calls transfer slot ownership on stream changes.
    - Unfused: 3 separate all-to-all for Q/K/V + 1 for output (4 collectives).
    - Inner-backend fused QKV: selected via ``inner_backend.support_fused_qkv()``.
      Stacks Q/K/V into [B, S/P, 3, H, D], uses 1 fused 5D all-to-all, then
      calls the inner backend with packed QKV.
    - Packed self-attention: selected after fused QKV is unavailable when Q/K/V
      have the same BF16 CUDA shape and the post-unscatter kernel constraints
      are satisfied. It uses 1 fused 5D all-to-all, then a native post-unscatter
      layout conversion before calling the inner backend with separate Q/K/V.
    Grouped-query attention and the K/V cache path always use the unfused mode.
    """

    # One side stream shared across all UlyssesAttention instances on the
    # same device. Per-layer streams inflate the stream count and break
    # cuda_graph capture.
    _side_stream_by_device: ClassVar[Dict[int, "torch.cuda.Stream"]] = {}

    def __init__(
        self,
        inner_backend: AttentionBackend,
        process_group: torch.distributed.ProcessGroup,
        async_ulysses: bool = False,
        ulysses_head_plan: Optional[str] = None,
        ulysses_ce_context: Optional[_UlyssesCEContext] = None,
        head_group_fullgraph: bool = False,
    ) -> None:
        self.inner_backend = inner_backend
        self.process_group = process_group
        self._preferred_layout = AttentionTensorLayout.NHD
        self._replicated_kv_backend_id = next(_replicated_kv_backend_ids)
        _replicated_kv_backends[self._replicated_kv_backend_id] = inner_backend

        self.head_dim = inner_backend.head_dim
        self.sharded_num_heads = inner_backend.num_heads
        self.sharded_num_kv_heads = getattr(inner_backend, "num_kv_heads", self.sharded_num_heads)
        self._head_group_backend_reason = self._head_group_backend_ineligibility_reason()
        self._head_group_backend_supported = self._head_group_backend_reason is None
        self._whole_group_fp8 = (
            type(inner_backend) is CuDNNAttention and inner_backend.quant_dtype == "fp8"
        ) or (
            type(inner_backend) is TrtllmAttention
            and is_per_tensor_fp8(inner_backend.quant_attention_config)
        )
        self._min_group_heads = (
            _SDPA_MIN_GROUP_HEADS if type(inner_backend) is VanillaAttention else 1
        )
        if async_ulysses and ulysses_head_plan is not None:
            raise ValueError("ulysses_head_plan requires async_ulysses=false")
        self._ce_exchange: HeadChunkedUlysses | None = None
        self._ce_warmed_shapes: set[tuple[torch.Size, bool]] = set()
        if ulysses_head_plan is not None:
            if self._head_group_backend_supported and ulysses_head_plan != "auto":
                groups = resolve_ulysses_head_plan(
                    ulysses_head_plan,
                    self.sharded_num_heads,
                    min_group_heads=self._min_group_heads,
                )
                if self._whole_group_fp8 and len(groups) != 1:
                    raise ValueError(
                        f"{type(inner_backend).__name__} per-tensor FP8 needs "
                        "ulysses_head_plan 'whole' for CE"
                    )
            if not self._head_group_backend_supported:
                assert self._head_group_backend_reason is not None
                log_ulysses_ce_fallback(
                    ulysses_head_plan,
                    process_group,
                    self._head_group_backend_reason,
                )
            elif ulysses_head_plan == "auto" and self._whole_group_fp8:
                log_ulysses_ce_fallback(
                    ulysses_head_plan,
                    process_group,
                    "dynamic per-tensor FP8 needs explicit ulysses_head_plan 'whole' for CE",
                )
            elif ulysses_head_plan == "auto" and type(inner_backend) is TrtllmAttention:
                log_ulysses_ce_fallback(
                    ulysses_head_plan,
                    process_group,
                    "TRTLLM BF16 requires 'whole', 'per_head', or an explicit split for CE",
                )
            elif ulysses_head_plan == "auto" and self.sharded_num_heads < 2 * self._min_group_heads:
                log_ulysses_ce_fallback(
                    ulysses_head_plan, process_group, "fewer than two legal head groups"
                )
            elif head_group_fullgraph:
                if ulysses_head_plan != "auto":
                    raise RuntimeError(
                        f"Ulysses CE head plan {ulysses_head_plan!r} cannot run with "
                        "torch.compile fullgraph"
                    )
                log_ulysses_ce_fallback(
                    ulysses_head_plan,
                    process_group,
                    "torch.compile fullgraph is enabled",
                )
            elif ulysses_ce_context is None:
                if ulysses_head_plan != "auto":
                    raise RuntimeError(
                        "An explicit Ulysses CE head plan requires a pipeline CE context"
                    )
                log_ulysses_ce_fallback(
                    ulysses_head_plan,
                    process_group,
                    "the pipeline CE context is unavailable",
                )
            else:
                self._ce_exchange = ulysses_ce_context.get_exchange(
                    process_group, ulysses_head_plan
                )
        self.world_size = torch.distributed.get_world_size(group=process_group)
        self._ulysses_rank = torch.distributed.get_rank(group=process_group)

        self.num_heads = self.sharded_num_heads * self.world_size
        self.num_kv_heads = self.sharded_num_kv_heads * self.world_size

        # Async pipeline state. Eagerly populated when async_ulysses=True;
        # forward_async assumes these are set. Non-async path doesn't touch
        # them.
        self._pg_boxed = None
        self._async_side_stream: Optional[torch.cuda.Stream] = None
        # Count of deferred pushes since the last `_join_async`. `_join_async`
        # drains exactly this many `ulysses_a2a_async_barrier` calls on the
        # side stream so V/Q/K pushes FIFO together without intermediate
        # barrier kernels.
        self._pending_barriers: int = 0
        # Symm-mem barrier timeout (ms) passed to ulysses_a2a_async_barrier.
        # 60 s covers the one-time first-touch warmup stall on large multi-node runs.
        self._barrier_timeout_ms = 60000
        if async_ulysses:
            device = torch.cuda.current_device()
            if device not in UlyssesAttention._side_stream_by_device:
                UlyssesAttention._side_stream_by_device[device] = torch.cuda.Stream(device=device)
            self._async_side_stream = UlyssesAttention._side_stream_by_device[device]
            if process_group is not None:
                self._pg_boxed = process_group.boxed()

    @property
    def local_kv_heads(self) -> slice:
        """The K/V heads this rank holds after the all-to-all, as a slice of the heads
        before it. K/V that every rank computes whole (a prompt's, read from a cache or
        passed replicated) are cut to this slice."""
        start = self._ulysses_rank * self.sharded_num_kv_heads
        return slice(start, start + self.sharded_num_kv_heads)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """
        Forward pass with Ulysses sequence parallelism.

        q/k/v: [B, S/P, H, D] each.  All other arguments are forwarded
        transparently to the inner backend via ``**kwargs``.
        """
        # Catches upstream floor-division bugs (e.g. num_heads // ulysses_size when
        # num_heads % ulysses_size != 0) before they corrupt the all-to-all.
        if q.shape[2] % self.world_size != 0:
            raise ValueError(
                f"UlyssesAttention: q num_heads ({q.shape[2]}) must be divisible "
                f"by world_size ({self.world_size})."
            )
        if k.shape[2] % self.world_size != 0:
            raise ValueError(
                f"UlyssesAttention: k num_kv_heads ({k.shape[2]}) must be divisible "
                f"by world_size ({self.world_size})."
            )

        if kwargs.get("kv") is not None:
            # The plan counts the real tokens of the whole sequence and rows past it are
            # padding. Only the upper bound can be checked here: a heavily padded short
            # chunk is indistinguishable from a shard length.
            rows = q.shape[1] * self.world_size
            num_tokens = kwargs["kv"].num_tokens
            if not 0 < num_tokens <= rows:
                raise ValueError(
                    f"the plan's {num_tokens} tokens must count the real tokens of the whole "
                    f"sequence: at least 1, at most the {rows} rows after the exchange"
                )
        # The fused modes stack q/k/v on one axis, which needs equal head counts;
        # grouped-query models take the per-tensor path, and so does the K/V cache
        # path, whose backends take q, k, v separately.
        kv = kwargs.get("kv")
        if self._ce_exchange is not None and (
            self._ce_exchange.sm_count or self._ce_exchange.plan != "auto"
        ):
            output = self._try_head_groups(q, k, v, kwargs)
            if output is not None:
                return output
        if self.inner_backend.support_fused_qkv() and q.shape[2] == k.shape[2] and kv is None:
            out = self._forward_fused(q, k, v, **kwargs)
        elif kv is None and self._supports_packed_self_attention(q, k, v, kwargs):
            out = self._forward_packed_self_attention(q, k, v, **kwargs)
        else:
            out = self._forward_unfused(q, k, v, **kwargs)
        return out

    def _ce_unavailable(self, reason: str) -> None:
        exchange = self._ce_exchange
        assert exchange is not None
        if exchange.plan != "auto":
            raise RuntimeError(f"Ulysses CE head plan {exchange.plan!r} cannot run: {reason}")
        log_ulysses_ce_fallback(exchange.plan, self.process_group, reason)

    def _ce_input_ineligibility_reason(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        kwargs: dict[str, Any],
    ) -> str | None:
        exchange = self._ce_exchange
        assert exchange is not None
        if (
            not q.is_cuda
            or torch.is_grad_enabled()
            or q.ndim != 4
            or q.shape != k.shape
            or q.shape != v.shape
            or min(q.shape) < 1
            or q.shape[2] % exchange.size
            or any(t.dtype != torch.bfloat16 or t.device != q.device for t in (q, k, v))
        ):
            return "this Q/K/V shape, dtype, or execution mode is ineligible"
        mask = kwargs.get("key_padding_mask")
        if mask is not None and (
            mask.shape != (q.shape[0], q.shape[1] * exchange.size)
            or mask.device != q.device
            or mask.dtype != torch.bool
        ):
            return "the key-padding mask is ineligible"
        return None

    @torch.compiler.disable
    def _try_head_groups(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        kwargs: dict[str, Any],
    ) -> torch.Tensor | None:
        exchange = self._ce_exchange
        assert exchange is not None
        if type(self.inner_backend) in (CuDNNAttention, TrtllmAttention) and any(
            kwargs.get(name) is not None for name in _STATIC_QKV_SCALE_KWARGS
        ):
            raise ValueError(
                f"{type(self.inner_backend).__name__} does not consume static Q/K/V scales"
            )
        if reason := self._head_group_ineligibility_reason(q, k, v, kwargs):
            self._ce_unavailable(reason)
            return None
        if not exchange.sm_count:
            self._ce_unavailable(
                exchange.unavailable_reason or "the CE transport was not prepared or is unavailable"
            )
            return None
        if reason := self._ce_input_ineligibility_reason(q, k, v, kwargs):
            self._ce_unavailable(reason)
            return None
        if q.device != exchange.device:
            self._ce_unavailable("Q/K/V device differs from the prepared CE transport")
            return None
        groups = plan_head_groups(
            self.sharded_num_heads,
            q.shape[1] * self.world_size,
            q.shape[0],
            exchange.sm_count,
            exchange.plan,
            query_tile_rows=_CE_QUERY_TILE_ROWS,
            min_group_heads=self._min_group_heads,
        )
        if self._whole_group_fp8 and len(groups) != 1:
            # Both kernels derive Q/K/V scales from the full tensor. Splitting
            # heads changes those scales.
            self._ce_unavailable("per-tensor FP8 requires one whole head group")
            return None
        if exchange.plan == "auto" and len(groups) == 1:
            self._ce_unavailable("the planner selected one head group")
            return None
        if reason := self._fp8_head_group_ineligibility_reason(q, kwargs, groups):
            self._ce_unavailable(reason)
            return None
        capturing = torch.cuda.is_current_stream_capturing()
        signature = (q.shape, kwargs.get("key_padding_mask") is not None)
        # An unmanaged graph may replay concurrently with another user of the scratch pool.
        if capturing and (
            signature not in self._ce_warmed_shapes or not in_cuda_graph_runner_scope()
        ):
            self._ce_unavailable("CUDA graph capture requires a warmed VisualGen runner")
            return None
        if type(self.inner_backend) is TrtllmAttention:
            self.inner_backend.prepare_head_groups(
                groups, q.shape[0], q.shape[1] * self.world_size, capturing=capturing
            )
        transport = exchange.acquire(q, groups, capturing=capturing)
        if transport is None:
            self._ce_unavailable(
                exchange.unavailable_reason or "the CE exchange declined before communication"
            )
            return None
        # Eligible dense head-group backends ignore modality tags.
        ce_kwargs = {
            key: value
            for key, value in kwargs.items()
            if key not in ("token_tags", "kv_token_tags")
        }
        output = ulysses_ce_exchange(
            transport,
            q,
            k,
            v,
            groups,
            self.inner_backend.forward_head_group,
            heads_first=self.inner_backend.preferred_layout == AttentionTensorLayout.HND,
            **ce_kwargs,
        )
        exchange.finish(capturing=capturing)
        if not capturing:
            self._ce_warmed_shapes.add(signature)
        return output

    def _head_group_backend_ineligibility_reason(self) -> str | None:
        """Describe constructor-time constraints for the CE head-group path."""
        if self.sharded_num_heads != self.sharded_num_kv_heads:
            return "Q and K/V head counts differ"
        backend = self.inner_backend
        if type(backend) is VanillaAttention:
            return None
        if type(backend) is CuDNNAttention:
            if backend.quant_dtype in (None, "fp8") and backend.dtype == torch.bfloat16:
                return None
            return "cuDNN CE head groups need dense BF16 or per-tensor FP8 attention"
        if type(backend) is TrtllmAttention:
            if (
                (
                    backend.quant_attention_config is None
                    or is_per_tensor_fp8(backend.quant_attention_config)
                )
                and backend.sparse_params is None
                and backend._dtype == torch.bfloat16
            ):
                return None
            return (
                "TRTLLM CE head groups need dense BF16 or per-tensor FP8 (qk_dtype=v_dtype='fp8')"
            )
        if type(backend) is not CuTeDSLAttention or backend.sparse_params is not None:
            return f"{type(backend).__name__} has no dense CE head-group adapter"
        if backend.skip_softmax_threshold_scale is not None:
            return "CuTe skip-softmax attention has no CE head-group adapter"
        quant = backend.quant_attention_config
        if quant is None or quant.qk_dtype == quant.v_dtype == "fp8":
            return None
        return "CuTe CE head groups need BF16 or per-tensor FP8 (qk_dtype=v_dtype='fp8')"

    def _head_group_ineligibility_reason(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        kwargs: dict[str, Any],
    ) -> str | None:
        # forward_async sends each projection as it finishes, while head groups schedule both
        # exchanges after Q, K and V are ready.
        if self._async_side_stream is not None:
            return "async Ulysses is enabled"
        if not self._head_group_backend_supported:
            return self._head_group_backend_reason
        if q.shape[2:] != (self.num_heads, self.head_dim):
            return "the Q head shape does not match the configured Ulysses heads"
        # Gates, cached/replicated KV and per-head metadata need their own redistribution.
        allowed = (
            "batch_size",
            "seq_len",
            "seq_len_kv",
            "attention_mask",
            "timestep",
            "token_tags",
            "kv_token_tags",
            # Only VC-Attention reads this; VC-Attention has no CE head-group adapter.
            "grouped_tokens",
            *_STATIC_QKV_SCALE_KWARGS,
        )
        backend = self.inner_backend
        if type(backend) is VanillaAttention:
            # Vanilla broadcasts the global [batch, sequence] key mask across head groups.
            allowed += ("key_padding_mask", "valid_seq_len", "discard_padded_queries")
        unsupported = next(
            (key for key, value in kwargs.items() if key not in allowed and value is not None),
            None,
        )
        if unsupported is not None:
            return f"attention argument {unsupported!r} is unsupported by CE head groups"
        attention_mask = kwargs.get("attention_mask", PredefinedAttentionMask.FULL)
        if attention_mask != PredefinedAttentionMask.FULL and not (
            type(backend) is VanillaAttention and attention_mask is None
        ):
            return f"attention mask {attention_mask!r} is not FULL"
        return None

    def _fp8_head_group_ineligibility_reason(
        self,
        q: torch.Tensor,
        kwargs: dict[str, Any],
        groups: tuple[int, ...],
    ) -> str | None:
        backend = self.inner_backend
        if type(backend) is not CuTeDSLAttention:
            return None
        quant = backend.quant_attention_config
        # With one group, CuTe sees exactly the same per-rank tensor (and dynamic amax)
        # as the NCCL path. Splitting heads requires fixed per-tensor Q/K/V scales.
        single_group = len(groups) == 1
        if quant is None or all(
            (single_group and scale is None)
            or (
                isinstance(scale, torch.Tensor)
                and scale.numel() == 1
                and scale.device == q.device
                and scale.dtype == torch.float32
            )
            for scale in (kwargs.get(s) for s in _STATIC_QKV_SCALE_KWARGS)
        ):
            return None
        return "CuTe FP8 head groups need FP32 scalar Q/K/V scales, except for one group"

    def _supports_packed_self_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        kwargs: Dict,
    ) -> bool:
        # self.world_size is the Ulysses process-group size here, not the
        # global distributed world size.
        if self.world_size <= 1:
            return False
        if self.inner_backend.preferred_layout not in (
            AttentionTensorLayout.HND,
            AttentionTensorLayout.NHD,
        ):
            return False
        if q.shape != k.shape or q.shape != v.shape:
            return False
        if not q.is_cuda or q.dtype != torch.bfloat16 or q.shape[-1] % 8 != 0:
            return False
        if q.shape[2] % self.world_size != 0:
            return False
        # ulysses_packed_qkv_post_unscatter launches one block of
        # H_local * (D / 8) threads.
        if (q.shape[2] // self.world_size) * (q.shape[-1] // 8) > 1024:
            return False
        return kwargs.get("gate_compress") is None and kwargs.get("gate_fine") is None

    def _forward_fused(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        if any(kwargs.get(key) is not None for key in _REPLICATED_KV_KWARGS):
            raise ValueError("Replicated K/V is only supported by unfused Ulysses attention.")
        gate_compress = kwargs.pop("gate_compress", None)
        gate_fine = kwargs.pop("gate_fine", None)

        batch_size = q.shape[0]
        qkv = torch.stack([q, k, v], dim=2)
        qkv = all_to_all_5d(qkv, scatter_dim=3, gather_dim=1, process_group=self.process_group)

        B, seq_len, _, Hp, D = qkv.shape

        if gate_compress is not None:
            gate_compress = all_to_all_4d(
                gate_compress,
                scatter_dim=2,
                gather_dim=1,
                process_group=self.process_group,
            )
        if gate_fine is not None:
            gate_fine = all_to_all_4d(
                gate_fine, scatter_dim=2, gather_dim=1, process_group=self.process_group
            )

        # Caller passed pre-A2A (sharded) seq_len; the inner backend
        # reshapes by it, so hand it the post-A2A length instead.
        kwargs["batch_size"] = batch_size
        kwargs["seq_len"] = seq_len
        kwargs["seq_len_kv"] = seq_len
        if gate_compress is not None:
            kwargs["gate_compress"] = gate_compress
        if gate_fine is not None:
            kwargs["gate_fine"] = gate_fine

        output = self.inner_backend.forward(q=qkv, k=None, v=None, **kwargs)

        return self._output_a2a(output, batch_size, seq_len)

    def _forward_packed_self_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        batch_size = q.shape[0]
        qkv = torch.stack([q, k, v], dim=2)
        qkv_5d = _all_to_all_5d_raw(qkv, self.process_group)
        is_hnd = self.inner_backend.preferred_layout == AttentionTensorLayout.HND
        q, k, v = torch.ops.trtllm.ulysses_packed_qkv_post_unscatter(qkv_5d, 0 if is_hnd else 1)

        seq_len = q.shape[2] if is_hnd else q.shape[1]
        kwargs["batch_size"] = batch_size
        kwargs["seq_len"] = seq_len
        kwargs["seq_len_kv"] = seq_len

        output = self.inner_backend.forward(q=q, k=k, v=v, **kwargs)

        return self._output_a2a(output, batch_size, seq_len)

    def _forward_unfused(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        # gate_compress / gate_fine (VSA) must follow the same all-to-all as
        # Q/K/V so they arrive at the inner backend in the same (full-S, sharded-H) layout.
        gate_compress = kwargs.pop("gate_compress", None)
        gate_fine = kwargs.pop("gate_fine", None)
        replicated_k, replicated_v, replicated_k_lengths, global_generated_seq_len = (
            _pop_replicated_kv(kwargs)
        )

        batch_size = q.shape[0]
        q = all_to_all_4d(q, scatter_dim=2, gather_dim=1, process_group=self.process_group)
        k = all_to_all_4d(k, scatter_dim=2, gather_dim=1, process_group=self.process_group)
        v = all_to_all_4d(v, scatter_dim=2, gather_dim=1, process_group=self.process_group)
        if gate_compress is not None:
            gate_compress = all_to_all_4d(
                gate_compress,
                scatter_dim=2,
                gather_dim=1,
                process_group=self.process_group,
            )
        if gate_fine is not None:
            gate_fine = all_to_all_4d(
                gate_fine, scatter_dim=2, gather_dim=1, process_group=self.process_group
            )

        seq_len_full = q.shape[1]
        kv_seq_len_full = k.shape[1]

        if replicated_k is not None:
            heads = self.local_kv_heads
            if replicated_k.shape[2] != self.num_kv_heads:
                raise ValueError(
                    "Replicated K/V head count must match the pre-Ulysses head count, got "
                    f"{replicated_k.shape[2]} and {self.num_kv_heads}."
                )
            replicated_k = replicated_k[:, :, heads]
            replicated_v = replicated_v[:, :, heads]

            if isinstance(self.inner_backend, Attention2DAttention):
                kwargs.update(
                    {
                        "replicated_k": replicated_k,
                        "replicated_v": replicated_v,
                        "replicated_k_lengths": replicated_k_lengths,
                        "global_generated_seq_len": global_generated_seq_len,
                    }
                )
            elif replicated_k_lengths is None:
                if not 0 <= global_generated_seq_len <= k.shape[1]:
                    raise ValueError(
                        "global_generated_seq_len must be within the generated K/V "
                        f"sequence, got {global_generated_seq_len} for length {k.shape[1]}."
                    )
                gen_k_len = k.shape[1]
                k = torch.cat(
                    [replicated_k, k[:, :global_generated_seq_len]],
                    dim=1,
                )
                v = torch.cat(
                    [replicated_v, v[:, :global_generated_seq_len]],
                    dim=1,
                )
                kv_tags = _replicated_kv_tags(
                    kwargs.get("kv_token_tags"),
                    kwargs.get("token_tags"),
                    gen_k_len,
                    replicated_k.shape[1],
                    global_generated_seq_len,
                    k.device,
                )
                if kv_tags is not None:
                    kwargs["kv_token_tags"] = kv_tags
                kv_seq_len_full = k.shape[1]
            elif torch.compiler.is_compiling():
                tensor_kwargs = {
                    key: value for key, value in kwargs.items() if torch.is_tensor(value)
                }
                scalar_kwargs = {
                    key: value.value
                    if isinstance(value, (PredefinedAttentionMask, Modality))
                    else value
                    for key, value in kwargs.items()
                    if not torch.is_tensor(value)
                }
                output = _compiled_attention_with_replicated_kv(
                    q,
                    k,
                    v,
                    replicated_k,
                    replicated_v,
                    replicated_k_lengths,
                    global_generated_seq_len,
                    self._replicated_kv_backend_id,
                    self.inner_backend.preferred_layout == AttentionTensorLayout.HND,
                    list(tensor_kwargs),
                    list(tensor_kwargs.values()),
                    scalar_kwargs,
                )
                return all_to_all_4d(
                    output,
                    scatter_dim=1,
                    gather_dim=2,
                    process_group=self.process_group,
                )
            else:
                output = _run_attention_with_replicated_kv(
                    self.inner_backend,
                    q,
                    k,
                    v,
                    replicated_k,
                    replicated_v,
                    replicated_k_lengths,
                    global_generated_seq_len,
                    kwargs,
                )
                return self._output_a2a(output, batch_size, seq_len_full)

        if self.inner_backend.preferred_layout == AttentionTensorLayout.HND:
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            if gate_compress is not None:
                gate_compress = gate_compress.transpose(1, 2)
            if gate_fine is not None:
                gate_fine = gate_fine.transpose(1, 2)

        # Caller passed pre-A2A (sharded) seq_lens; hand the inner
        # backend the post-A2A lengths instead.
        kwargs["batch_size"] = batch_size
        kwargs["seq_len"] = seq_len_full
        kwargs["seq_len_kv"] = kv_seq_len_full
        if gate_compress is not None:
            kwargs["gate_compress"] = gate_compress
        if gate_fine is not None:
            kwargs["gate_fine"] = gate_fine

        output = self.inner_backend.forward(q=q, k=k, v=v, **kwargs)

        return self._output_a2a(output, batch_size, seq_len_full)

    # ------------------------------------------------------------------
    # Split-QKV async A2A pipeline. `_issue_async` and `_join_async` are
    # the only stream-switch boundaries and are @torch.compiler.disable'd;
    # the caller's compiled forward fuses each compute_{q,k,v} closure.
    # ------------------------------------------------------------------

    @torch.compiler.disable(recursive=False)
    def _issue_async(self, perm_4d: torch.Tensor) -> torch.Tensor:
        """Issue one V/Q/K async a2a (CE push only; barrier deferred to join).
        Phase 1 (acquire slot + CUDA C permute+scatter) runs on the CURRENT
        (default) stream. Phase 2a (cudaMemcpyBatchAsync peer push) is queued
        on the comm side stream, gated by an event so it waits for Phase 1.
        Phase 2b (symm-mem barrier) is NOT issued here — `_join_async` drains
        all pending barriers in one shot so V/Q/K pushes FIFO through CE
        without intermediate barrier kernels splitting them up. Returns the
        5D recv-buf view.

        Comm-stream FIFO serializes consecutive V/Q/K pushes in caller order;
        no explicit chain event is needed between them. The default stream
        is free to immediately begin the next V/Q/K compute — that's where
        the V_push ∥ Q_compute ∥ K_compute overlap comes from."""
        recv, send_h = torch.ops.trtllm.ulysses_a2a_async_prepare(perm_4d, self._pg_boxed)
        ev = torch.cuda.Event()
        ev.record()
        with torch.cuda.stream(self._async_side_stream):
            ev.wait()
            torch.ops.trtllm.ulysses_a2a_async_push(send_h, self._pg_boxed)
        self._pending_barriers += 1
        return recv

    @torch.compiler.disable(recursive=False)
    def _join_async(self) -> None:
        """Drain pending symm-mem barriers (one per deferred push) on the
        side stream, then have the default stream wait on the tail event.
        Comm-stream FIFO preserves [push V, push Q, push K, barrier, barrier,
        barrier] order; all N barriers fire on channel=0 with identical
        semantics, so the default stream sees a fully-synced recv buffer."""
        with torch.cuda.stream(self._async_side_stream):
            for _ in range(self._pending_barriers):
                torch.ops.trtllm.ulysses_a2a_async_barrier(self._pg_boxed, self._barrier_timeout_ms)
            ev_done = torch.cuda.Event()
            ev_done.record()
        self._pending_barriers = 0
        torch.cuda.current_stream().wait_event(ev_done)

    def forward_async(
        self,
        compute_q: Callable[[], torch.Tensor],
        compute_k: Callable[[], torch.Tensor],
        compute_v: Callable[[], torch.Tensor],
        issue_order: tuple = ("v", "q", "k"),
        **attn_kwargs,
    ) -> torch.Tensor:
        """Run the async ulysses attention path (Q/K/V rolling A2A).

        Args:
            compute_q / compute_k / compute_v : caller-provided closures that
                each return a 4D tensor `[B, S_local, H, D]`. The closure
                typically does `GEMM → (RMSNorm) → (RoPE) → view(4D)`; closures
                live in the caller's compiled forward so inductor fuses each
                into a single Triton kernel.
            issue_order : order in which the three closures are computed +
                issued. Default `("v", "q", "k")` (self-attn). Cross-attn passes
                `("q", "k", "v")` to issue the small audio-Q first. Order is
                correctness-neutral (`_join_async` syncs all recv bufs).
            **attn_kwargs : forwarded to the wrapped inner attention backend
                (mask, scale, etc.).

        Returns:
            output tensor in the caller's sharded layout `[B, S/P, H, D]`.

        Pipeline: the three closures run on the default stream in `issue_order`;
        each compute's output is fed to `_issue_async` which queues push+barrier
        on the comm side stream. Default stream proceeds to the next compute
        immediately, so each push overlaps with the next compute. `_join_async`
        makes default wait on the last push.
        Post-attention permute / SDPA / reverse A2A run in the caller's outer
        compile region for additional inductor fusion."""
        if attn_kwargs.get("kv") is not None:
            raise NotImplementedError("The async Ulysses path does not support a K/V cache.")
        P = self.world_size

        # Issue the closures in issue_order. Order is correctness-neutral (_join_async
        # syncs all recv bufs); it only tunes which push overlaps which compute.
        computes = {"q": compute_q, "k": compute_k, "v": compute_v}
        recv = {}
        for name in issue_order:
            recv[name] = self._issue_async(computes[name]())
        self._join_async()
        q_5d, k_5d, v_5d = recv["q"], recv["k"], recv["v"]

        gate_compress = attn_kwargs.pop("gate_compress", None)
        gate_fine = attn_kwargs.pop("gate_fine", None)
        if gate_compress is not None:
            gate_compress = all_to_all_4d(
                gate_compress,
                scatter_dim=2,
                gather_dim=1,
                process_group=self.process_group,
            )
        if gate_fine is not None:
            gate_fine = all_to_all_4d(
                gate_fine,
                scatter_dim=2,
                gather_dim=1,
                process_group=self.process_group,
            )

        # Fast path: one fused kernel replaces the eager post-A2A chain
        # (6 ops for HND target: permute+reshape+contig + transpose+contig
        # per Q/K/V; 3 ops for NHD target). bf16-only because the kernel is
        # only instantiated for __nv_bfloat16.
        _, B_q, Sp_q, HpP_q, D_q = q_5d.shape
        is_hnd = self.inner_backend.preferred_layout == AttentionTensorLayout.HND
        use_fused_post_unscatter = self.world_size > 1 and q_5d.dtype == torch.bfloat16
        if use_fused_post_unscatter:
            q_out, k_out, v_out = _ulysses_post_unscatter(q_5d, k_5d, v_5d, is_hnd=is_hnd)
            B = B_q
            seq_len_full = P * Sp_q
            seq_len_kv_full = P * k_5d.shape[2]  # cross-attn: K/V seq (Sp_k) differs from Q
        else:
            v_out = post_permute_5d_to_4d(v_5d, P)
            q_out = post_permute_5d_to_4d(q_5d, P)
            k_out = post_permute_5d_to_4d(k_5d, P)

            B = q_out.shape[0]
            seq_len_full = q_out.shape[1]
            seq_len_kv_full = k_out.shape[1]  # cross-attn: K/V seq differs from Q
            if is_hnd:
                q_out = q_out.transpose(1, 2).contiguous()
                k_out = k_out.transpose(1, 2).contiguous()
                v_out = v_out.transpose(1, 2).contiguous()

        if is_hnd:
            if gate_compress is not None:
                gate_compress = gate_compress.transpose(1, 2)
            if gate_fine is not None:
                gate_fine = gate_fine.transpose(1, 2)

        attn_kwargs["batch_size"] = B
        attn_kwargs["seq_len"] = seq_len_full
        attn_kwargs["seq_len_kv"] = seq_len_kv_full
        if gate_compress is not None:
            attn_kwargs["gate_compress"] = gate_compress
        if gate_fine is not None:
            attn_kwargs["gate_fine"] = gate_fine
        output = self.inner_backend.forward(q=q_out, k=k_out, v=v_out, **attn_kwargs)
        return self._output_a2a(output, B, seq_len_full)

    def _output_a2a(
        self,
        output: torch.Tensor,
        batch_size: int,
        seq_len_full: int,
    ) -> torch.Tensor:
        """Reverse all-to-all: [B, S, H/P, D] → [B, S/P, H, D]"""
        inner_layout = self.inner_backend.preferred_layout

        if inner_layout == AttentionTensorLayout.HND:
            output = output.transpose(1, 2).contiguous()
        else:
            if output.dim() == 3:
                output = output.view(
                    batch_size, seq_len_full, self.sharded_num_heads, self.head_dim
                )
            output = output.contiguous()

        output = all_to_all_4d(
            output, scatter_dim=1, gather_dim=2, process_group=self.process_group
        )
        return output

    @property
    def preferred_layout(self) -> AttentionTensorLayout:
        """Preferred tensor layout: [B, S, H, D]"""
        return self._preferred_layout

    @classmethod
    def support_fused_qkv(cls) -> bool:
        return True

    def support_kv_cache(self) -> bool:
        return self.inner_backend.support_kv_cache()

    def support_kv_cache_page_size(
        self, tokens_per_page: int, dtype: Optional[torch.dtype] = None
    ) -> bool:
        return self.inner_backend.support_kv_cache_page_size(tokens_per_page, dtype)

    def accepts_fp8_qkv(self, fp8_output: bool = False) -> bool:
        """FP8 Q/K/V pass through when the inner backend takes them and no side stream is used."""
        return self._async_side_stream is None and self.inner_backend.accepts_fp8_qkv(fp8_output)

    def fp8_v_amax(self, qkv: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
        """|V| maximum over the Ulysses group, so every rank quantizes V with one scale."""
        local_amax = torch.ops.trtllm.dit_v_amax(qkv, num_heads, head_dim)
        return funcol.all_reduce(local_amax, "max", self.process_group)

    def _fp8_all_to_all(self, t: torch.Tensor, scatter_dim: int, gather_dim: int) -> torch.Tensor:
        # FP8 payloads move as int64 words (or bytes when the head dim is not a multiple of 8).
        """All-to-all of an e4m3 tensor across the Ulysses group."""
        word = torch.int64 if t.shape[-1] % 8 == 0 else torch.uint8
        out = all_to_all_4d(
            t.contiguous().view(word),
            scatter_dim=scatter_dim,
            gather_dim=gather_dim,
            process_group=self.process_group,
        )
        return out.view(t.dtype)

    def forward_fp8(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        v_descale: torch.Tensor,
        batch_size: int,
        seq_len: int,
        out_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """[B, S/P, H, D] e4m3 Q/K/V to [B, S/P, H, D]; scales are equal on every rank."""
        q, k, v = (self._fp8_all_to_all(t, scatter_dim=2, gather_dim=1) for t in (q, k, v))
        seq_len_full = q.shape[1]
        out = self.inner_backend.forward_fp8(
            q, k, v, v_descale, batch_size, seq_len_full, out_scale=out_scale
        )
        if out.dtype == torch.float8_e4m3fn:
            return self._fp8_all_to_all(out, scatter_dim=1, gather_dim=2)
        return all_to_all_4d(
            out.contiguous(),
            scatter_dim=1,
            gather_dim=2,
            process_group=self.process_group,
        )


class Attention2DAttention(AttentionBackend):
    """
    Attention2D Context Parallelism wrapper for video-generation inference.

    Based on:
        "Attention2D: Communication Efficient Distributed Self-Attention Mechanism"
        https://arxiv.org/pdf/2503.15758

    The original paper targets LLM training with causal attention.  This is a
    simplified adaptation for video generation inference with full (non-causal)
    attention.

    Motivation vs. Ulysses and Ring attention
    -----------------------------------------
    *vs. Ulysses*: Ulysses (head-sharding) requires the parallelism degree to divide
    the model's head count (e.g. for WAN: degree ≤ 12 and must divide 12).
    Attention2D removes this constraint entirely — any ``row_size × col_size`` mesh
    is valid regardless of head count.  Attention2D can also be composed with Ulysses
    (head-sharding across a separate process group) to combine both parallelism axes.

    *vs. Ring attention*: Ring attention is the closest algorithmic alternative — both
    distribute sequence across GPUs without a head-count constraint.  Attention2D
    scales better: for a symmetric mesh (``row_size ≈ col_size ≈ √P``), communication
    volume scales as ``O(N / √P)`` where ``N`` is the sequence length and ``P`` is the
    total number of GPUs, compared to ``O(N)`` for ring attention.

    Mesh layout
    -----------
    Ranks are arranged in a 2-D logical mesh of shape ``[row_size, col_size]``
    (total parallelism degree = ``P = row_size * col_size``).  Each rank holds a
    ``[B, S_q/P, H_q, D]`` shard of Q and ``[B, S_kv/P, H_kv, D]`` shards of K and V.
    For self-attention ``S_q = S_kv`` and ``H_q = H_kv``; for GQA ``H_kv < H_q``; for
    cross-attention ``S_kv`` may differ from ``S_q``.  K/V must be sequence-sharded
    across the same mesh as Q (not replicated on every rank).

    Example for ``row_size=2, col_size=3`` (6 ranks total)::

                   col group (K/V all-gather)
                     ↓        ↓        ↓
                   col 0    col 1    col 2
        row 0  [  rank 0 | rank 1 | rank 2  ]  ← row group (Q all-gather)
        row 1  [  rank 3 | rank 4 | rank 5  ]  ← row group (Q all-gather)

    Ranks in the same **row** share a ``row_process_group`` and all-gather Q.
    Ranks in the same **column** share a ``col_process_group`` and all-gather K/V.

    Architecture:
        Input:   Q [B, S_q/P, H_q, D], K/V [B, S_kv/P, H_kv, D]
                 (sequence sharded across P = row_size × col_size ranks)
        Step 1:  Q all-gather within row group:
                   [B, S_q/P, H_q, D] → [B, S_q/row_size, H_q, D]
        Step 2:  K/V fused all-gather within col group:
                   [B, S_kv/P, H_kv, D] → [B, S_kv/col_size, H_kv, D]
                   (K and V packed into [2, B, S_kv/P, H_kv, D] before the gather,
                    halving NCCL launch overhead vs. two separate collectives)
        Step 3:  Local attention with inner backend:
                   Q [B, S_q/row_size, H_q, D] × K,V [B, S_kv/col_size, H_kv, D]
                   → output [B, S_q/row_size, H_q, D] + LSE [B, H_q, S_q/row_size]
        Step 4:  Reduce-scatter output within row group, split into:
                   all_to_all_single to exchange partial outputs and LSEs, then
                   LSE-weighted combine via flash_attn_combine
                   → [B, S_q/P, H_q, D]  (fully reduced, matching input Q layout)
        Output:  [B, S_q/P, H_q, D]

    Supported inner backends
    ------------------------
    The inner backend must support LSE output (``support_lse() -> True``) — required
    for the reduce-scatter combine step.  Currently the FA4 and CUTEDSL
    backends meet this requirement.

    Note: ``AttentionTensorLayout.NHD`` and ``AttentionTensorLayout.HND`` are both
    handled transparently; transposition is applied before the inner forward and
    reversed afterward.

    Note: ``support_fused_qkv()`` is *not* required — fused QKV would not reduce
    communication costs because Q and K/V are gathered over different process
    groups and cannot be merged into a single collective.

    Constraints
    -----------
    * Only ``PredefinedAttentionMask.FULL`` (or ``None``) is supported.
    * Global ``S_q`` and ``S_kv`` must each be divisible by ``P = row_size × col_size``
      so every rank holds an equal local shard.
    * Cross-attention requires K/V to be sequence-sharded across the mesh (same as Q),
      not replicated on every rank.
    * ``flash_attn_combine`` (JIT CUDA kernel) must be importable at
      construction time; the constructor raises ``ImportError`` otherwise.
    * The ``_combine`` step is wrapped in ``@torch.compiler.disable`` because
      the JIT kernel accesses raw data pointers that are incompatible with
      ``FakeTensor`` tracing during ``torch.compile``.
    """

    def __init__(
        self,
        inner_backend: AttentionBackend,
        row_process_group: torch.distributed.ProcessGroup,
        col_process_group: torch.distributed.ProcessGroup,
    ):
        self.inner_backend = inner_backend
        self.row_process_group = row_process_group
        self.col_process_group = col_process_group

        self.row_group_size = torch.distributed.get_world_size(group=row_process_group)
        self.col_group_size = torch.distributed.get_world_size(group=col_process_group)
        self._column_rank = torch.distributed.get_rank(group=row_process_group)
        self._row_rank = torch.distributed.get_rank(group=col_process_group)
        # Always NHD: all-gather kernels operate on [B, S/P, H, D]. Any HND conversion
        # needed by the inner backend is handled internally in forward.
        self._preferred_layout = AttentionTensorLayout.NHD

        if _flash_attn_combine is None:
            raise ImportError(
                "flash_attn_combine is not available. Attention2DAttention requires "
                "the Flash Attention JIT kernels to be built. "
                f"Import error: {_flash_attn_combine_import_error}"
            ) from _flash_attn_combine_import_error

        if not inner_backend.support_lse():
            raise RuntimeError(
                f"{type(inner_backend).__name__} does not support LSE output "
                "(support_lse() returned False). Attention2DAttention requires "
                "the inner backend to support LSE."
            )

        for attr in ("head_dim", "num_heads"):
            if not hasattr(inner_backend, attr):
                raise RuntimeError(
                    f"{type(inner_backend).__name__} is missing required attribute '{attr}'. "
                    "Attention2DAttention requires the inner backend to expose 'head_dim' and "
                    "'num_heads' as instance attributes."
                )
        self.head_dim = inner_backend.head_dim
        self.num_heads = inner_backend.num_heads
        self.num_kv_heads = getattr(inner_backend, "num_kv_heads", self.num_heads)
        self._inner_layout = inner_backend.preferred_layout
        if self._inner_layout not in (
            AttentionTensorLayout.NHD,
            AttentionTensorLayout.HND,
        ):
            raise NotImplementedError(
                f"{type(inner_backend).__name__} uses unsupported layout: {self._inner_layout}"
            )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """
        Forward pass with Attention2D sequence parallelism.

        q: [B, S_q/P, H_q, D].  k/v: [B, S_kv/P, H_kv, D].
        Supports FULL attention mask only; key_padding_mask is not supported.
        """
        B, shard_seq_q, H_q, D = q.shape
        _, shard_seq_kv, H_kv, D_kv = k.shape
        attention_mask = kwargs.get("attention_mask", None)
        replicated_k, replicated_v, replicated_k_lengths, global_generated_seq_len = (
            _pop_replicated_kv(kwargs)
        )

        if D_kv != D:
            raise ValueError(
                f"Attention2DAttention: q head_dim ({D}) must match k head_dim ({D_kv})."
            )
        if v.shape != k.shape:
            raise ValueError(
                f"Attention2DAttention: k and v shapes must match, got k={k.shape}, v={v.shape}."
            )
        if H_q != self.num_heads:
            raise ValueError(
                f"Attention2DAttention: q num_heads ({H_q}) must match "
                f"inner backend num_heads ({self.num_heads})."
            )
        if H_kv != self.num_kv_heads:
            raise ValueError(
                f"Attention2DAttention: k num_kv_heads ({H_kv}) must match "
                f"inner backend num_kv_heads ({self.num_kv_heads})."
            )

        if attention_mask is not None and attention_mask != PredefinedAttentionMask.FULL:
            raise ValueError(
                f"Attention2DAttention only supports FULL attention mask, got {attention_mask}."
            )
        if kwargs.get("key_padding_mask") is not None:
            raise ValueError("Attention2DAttention does not support key_padding_mask.")

        if self.row_group_size > 1:
            # All-gather q within row_process_group using a single flat buffer.
            # [B, S_q/P, H_q, D] → [row_group_size, B, S_q/P, H_q, D]
            # → [B, S_q/row_size, H_q, D]
            q_recv = q.new_empty(self.row_group_size, B, shard_seq_q, H_q, D)
            torch.distributed.all_gather_into_tensor(
                q_recv.view(-1), q.contiguous().view(-1), group=self.row_process_group
            )
            q = q_recv.permute(1, 0, 2, 3, 4).reshape(B, self.row_group_size * shard_seq_q, H_q, D)

        if self.col_group_size > 1:
            # Fuse K and V into a single all-gather to reduce NCCL launch overhead.
            # [2, B, S_kv/P, H_kv, D] → [col_group_size, 2, B, S_kv/P, H_kv, D]
            # → [B, S_kv/col_size, H_kv, D]
            kv_send = k.new_empty(2, B, shard_seq_kv, H_kv, D)
            kv_send[0].copy_(k)
            kv_send[1].copy_(v)
            kv_recv = k.new_empty(self.col_group_size, 2, B, shard_seq_kv, H_kv, D)
            torch.distributed.all_gather_into_tensor(
                kv_recv.view(-1), kv_send.view(-1), group=self.col_process_group
            )
            k = (
                kv_recv[:, 0]
                .permute(1, 0, 2, 3, 4)
                .reshape(B, self.col_group_size * shard_seq_kv, H_kv, D)
            )
            v = (
                kv_recv[:, 1]
                .permute(1, 0, 2, 3, 4)
                .reshape(B, self.col_group_size * shard_seq_kv, H_kv, D)
            )

        raw_q_tags = kwargs.get("token_tags")
        raw_kv_tags = kwargs.get("kv_token_tags")
        mesh_size = self.row_group_size * self.col_group_size
        q_tags = raw_q_tags
        kv_tags = raw_kv_tags
        if isinstance(raw_q_tags, torch.Tensor) and raw_q_tags.ndim == 1:
            if raw_q_tags.shape[0] == shard_seq_q:
                q_tags = _gather_token_tags(
                    raw_q_tags, self.row_process_group, self.row_group_size, q.device
                )
                if (
                    raw_kv_tags is None
                    and shard_seq_q == shard_seq_kv
                    and (self.row_group_size > 1 or self.col_group_size > 1)
                ):
                    kv_tags = _gather_token_tags(
                        raw_q_tags, self.col_process_group, self.col_group_size, k.device
                    )
            elif raw_q_tags.shape[0] == mesh_size * shard_seq_q:
                tags_2d = raw_q_tags.to(device=q.device, dtype=torch.int32).reshape(
                    self.col_group_size, self.row_group_size, shard_seq_q
                )
                q_tags = tags_2d[self._row_rank].reshape(-1).contiguous()
                if (
                    raw_kv_tags is None
                    and shard_seq_q == shard_seq_kv
                    and (self.row_group_size > 1 or self.col_group_size > 1)
                ):
                    kv_tags = tags_2d[:, self._column_rank].reshape(-1).contiguous()
        if isinstance(raw_kv_tags, torch.Tensor) and raw_kv_tags.ndim == 1:
            if raw_kv_tags.shape[0] == shard_seq_kv:
                kv_tags = _gather_token_tags(
                    raw_kv_tags, self.col_process_group, self.col_group_size, k.device
                )
            elif raw_kv_tags.shape[0] == mesh_size * shard_seq_kv:
                kv_tags = (
                    raw_kv_tags.to(device=k.device, dtype=torch.int32)
                    .reshape(self.col_group_size, self.row_group_size, shard_seq_kv)[
                        :, self._column_rank
                    ]
                    .reshape(-1)
                    .contiguous()
                )
        if q_tags is not raw_q_tags:
            kwargs["token_tags"] = q_tags
        if kv_tags is not raw_kv_tags:
            kwargs["kv_token_tags"] = kv_tags

        seq_len = q.shape[1]
        if replicated_k is not None:
            # Each Attention2D column owns one disjoint text slice. The row
            # reduction combines those partial attentions, so every text key
            # participates exactly once without sequence-sharding the cache.
            context_len = replicated_k.shape[1]
            context_start = context_len * self._column_rank // self.row_group_size
            context_end = context_len * (self._column_rank + 1) // self.row_group_size

            # K/V were gathered over rows at fixed column. Their generated
            # chunks correspond to CP ranks r * num_columns + column_rank.
            valid_generated_seq_len = 0
            for row_rank in range(self.col_group_size):
                cp_rank = row_rank * self.row_group_size + self._column_rank
                shard_start = cp_rank * shard_seq_kv
                valid_generated_seq_len += min(
                    max(global_generated_seq_len - shard_start, 0), shard_seq_kv
                )

            if replicated_k_lengths is None:
                gen_k_len = k.shape[1]
                k = torch.cat(
                    [
                        replicated_k[:, context_start:context_end],
                        k[:, :valid_generated_seq_len],
                    ],
                    dim=1,
                )
                v = torch.cat(
                    [
                        replicated_v[:, context_start:context_end],
                        v[:, :valid_generated_seq_len],
                    ],
                    dim=1,
                )
                rep_kv_tags = _replicated_kv_tags(
                    kwargs.get("kv_token_tags"),
                    kwargs.get("token_tags"),
                    gen_k_len,
                    context_end - context_start,
                    valid_generated_seq_len,
                    k.device,
                )
                if rep_kv_tags is not None:
                    kwargs["kv_token_tags"] = rep_kv_tags
                kv_seq_len = k.shape[1]
                if self._inner_layout == AttentionTensorLayout.HND:
                    q = q.transpose(1, 2)
                    k = k.transpose(1, 2)
                    v = v.transpose(1, 2)
                kwargs.update(
                    {
                        "batch_size": B,
                        "seq_len": seq_len,
                        "seq_len_kv": kv_seq_len,
                    }
                )
                output, lse = self.inner_backend.forward_with_lse(q=q, k=k, v=v, **kwargs)
            else:
                output, lse = _run_attention_with_replicated_kv(
                    self.inner_backend,
                    q,
                    k,
                    v,
                    replicated_k,
                    replicated_v,
                    replicated_k_lengths,
                    valid_generated_seq_len,
                    kwargs,
                    context_start=context_start,
                    context_end=context_end,
                    return_lse=True,
                )
        else:
            if self._inner_layout == AttentionTensorLayout.HND:
                q = q.transpose(1, 2)
                k = k.transpose(1, 2)
                v = v.transpose(1, 2)

            output, lse = self.inner_backend.forward_with_lse(q=q, k=k, v=v, **kwargs)

        if self._inner_layout == AttentionTensorLayout.HND:
            output = output.transpose(1, 2).contiguous()
        else:
            if output.dim() == 3:
                output = output.view(B, seq_len, self.num_heads, self.head_dim)
            output = output.contiguous()

        if self.row_group_size > 1:
            # Reduce-scatter output+lse along sequence within row_process_group,
            # implemented as all_to_all_single + local LSE-based reduce.
            N = self.row_group_size
            B, seq_row, H, D = output.shape  # seq_row = S/col_group_size = N * (S/P)
            shard_seq = seq_row // N

            # output: [B, seq_row, H, D] → [N, B, shard_seq, H, D] (grouped by dest rank)
            o_send = output.view(B, N, shard_seq, H, D).permute(1, 0, 2, 3, 4).contiguous()
            o_recv = torch.empty_like(o_send)
            torch.distributed.all_to_all_single(o_recv, o_send, group=self.row_process_group)
            # o_recv: [N, B, shard_seq, H, D] — already stacked by source rank

            # lse: [B, H, seq_row] → [N, B, H, shard_seq] (grouped by dest rank)
            assert lse.shape == (B, H, seq_row), (
                f"forward_with_lse must return LSE as [B, H, S] = {(B, H, seq_row)}, "
                f"got {tuple(lse.shape)}"
            )
            lse_send = lse.view(B, H, N, shard_seq).permute(2, 0, 1, 3).contiguous()
            lse_recv = torch.empty_like(lse_send)
            torch.distributed.all_to_all_single(lse_recv, lse_send, group=self.row_process_group)
            # lse_recv: [N, B, H, shard_seq] — already stacked by source rank

            # flash_attn_combine expects lse as [N, B, S/P, H] with stride(-2)==1;
            # do not call .contiguous() after permute as it would reset the strides.
            lse_recv = lse_recv.permute(0, 1, 3, 2)  # [N, B, shard_seq, H]
            output, _ = self._combine(o_recv, lse_recv, output.dtype)

        return output

    @torch.compiler.disable
    def _combine(
        self,
        o_partial: torch.Tensor,
        lse_partial: torch.Tensor,
        out_dtype: torch.dtype,
    ):
        """Combine partial attention outputs via LSE reduction.

        Isolated under @torch.compiler.disable because _flash_attn_combine is a
        JIT CUDA kernel that accesses raw data pointers, incompatible with
        FakeTensor tracing during torch.compile.
        """
        return _flash_attn_combine(
            o_partial.float().contiguous(),
            lse_partial,
            out_dtype=out_dtype,
            return_lse=False,
        )

    @property
    def preferred_layout(self) -> AttentionTensorLayout:
        return self._preferred_layout

    @classmethod
    def support_fused_qkv(cls) -> bool:
        # FlashAttn4 (the only backend currently supporting the required LSE output)
        # does not support fused QKV. Even if it did, fused QKV would not reduce
        # communication costs in Attention2D since Q and K/V are gathered over
        # different process groups and cannot be fused into a single collective.
        # If a future backend supports both LSE and fused QKV with a faster kernel,
        # add fused QKV support.
        return False

    @classmethod
    def support_lse(cls) -> bool:
        return False


class RingAttention(AttentionBackend):
    """Ring sequence parallelism around an LSE-capable attention backend."""

    def __init__(
        self,
        inner_backend: AttentionBackend,
        process_group: dist.ProcessGroup,
    ):
        # Invariant: only instantiated when ring_size > 1 (see attention.py),
        # so distributed must be initialized and the group must be non-trivial.
        if not type(inner_backend).support_lse():
            raise ValueError(
                f"RingAttention requires an LSE-capable inner backend (FA4); "
                f"got {type(inner_backend).__name__}"
            )

        # Required attributes for buffer allocation in _ensure_buffers.
        for attr in ("head_dim", "num_heads"):
            if not hasattr(inner_backend, attr):
                raise RuntimeError(
                    f"{type(inner_backend).__name__} is missing required attribute "
                    f"'{attr}'. RingAttention needs the inner backend to expose "
                    "'head_dim' and 'num_heads' as instance attributes."
                )

        # Ring's _ensure_buffers / _update_out_and_lse assume NHD ([B, S, H, D]).
        # No transpose is applied around the inner forward, so an HND backend would
        # silently produce wrong results.
        if inner_backend.preferred_layout != AttentionTensorLayout.NHD:
            raise NotImplementedError(
                f"RingAttention requires an NHD inner backend; "
                f"{type(inner_backend).__name__} prefers {inner_backend.preferred_layout}."
            )

        self.inner = inner_backend
        self.pg = process_group
        self.world_size = dist.get_world_size(group=process_group)
        self.num_heads = inner_backend.num_heads
        self.num_kv_heads = getattr(inner_backend, "num_kv_heads", self.num_heads)
        self.head_dim = inner_backend.head_dim
        self._preferred_layout = AttentionTensorLayout.NHD

        # P2P ring topology cached at construction time (avoids per-step lookups).
        ring_rank = dist.get_rank(group=process_group)
        self._ring_rank = ring_rank
        self._send_rank = dist.get_global_rank(process_group, (ring_rank + 1) % self.world_size)
        self._recv_rank = dist.get_global_rank(process_group, (ring_rank - 1) % self.world_size)
        self._send_first = ring_rank % 2 == 0
        self._p2p_reqs: list = []

        self._buf_key = None
        self._kv_bufs = None
        self._out_buf = None
        self._lse_buf = None

    def _ring_send_recv(self, send: torch.Tensor, recv: torch.Tensor) -> None:
        """Post a non-blocking neighbor exchange. Even ranks send-then-recv to
        avoid deadlock against odd ranks doing recv-then-send."""
        if self._send_first:
            ops = [
                dist.P2POp(dist.isend, send, self._send_rank, group=self.pg),
                dist.P2POp(dist.irecv, recv, self._recv_rank, group=self.pg),
            ]
        else:
            ops = [
                dist.P2POp(dist.irecv, recv, self._recv_rank, group=self.pg),
                dist.P2POp(dist.isend, send, self._send_rank, group=self.pg),
            ]
        self._p2p_reqs = dist.batch_isend_irecv(ops)

    def _ring_wait(self) -> None:
        for r in self._p2p_reqs:
            r.wait()
        self._p2p_reqs.clear()

    def _ensure_buffers(self, q: torch.Tensor, k: torch.Tensor) -> None:
        B, S, H, D = q.shape
        H_kv = k.shape[2]
        key = (B, S, H, H_kv, D, q.device, q.dtype, k.dtype)
        if key == self._buf_key:
            return
        self._kv_bufs = k.new_empty(2, 2, B, S, H_kv, D)
        # Accumulate ring blocks in fp32 to avoid repeated bf16<->fp32 rounding
        # across online-softmax merges
        self._out_buf = q.new_empty(B, S, H, D, dtype=torch.float32)
        self._lse_buf = q.new_empty(B, S, H, dtype=torch.float32)
        self._buf_key = key

    def _update_out_and_lse(
        self,
        out: torch.Tensor,
        lse: torch.Tensor,
        block_out: torch.Tensor,
        block_lse: torch.Tensor,
    ) -> None:
        """Online-softmax merge of (out, lse) with (block_out, block_lse). In-place on out/lse."""
        c = torch.sigmoid(block_lse.unsqueeze(-1) - lse.unsqueeze(-1))
        out.sub_(c * (out - block_out))
        lse.sub_(F.logsigmoid(lse - block_lse))

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        attention_mask: PredefinedAttentionMask = PredefinedAttentionMask.FULL,
        **kwargs,
    ) -> torch.Tensor:
        # Bypass ring for cross-attention (Q/KV seq lengths differ).
        if k.shape[1] != q.shape[1]:
            return self.inner.forward(q=q, k=k, v=v, attention_mask=attention_mask, **kwargs)
        if attention_mask != PredefinedAttentionMask.FULL:
            raise NotImplementedError(
                f"RingAttention only supports FULL attention mask, got {attention_mask}."
            )
        # Remote rotating K/V shards cannot share a rank-local key_padding_mask.
        if kwargs.get("key_padding_mask") is not None:
            raise NotImplementedError("RingAttention does not support key_padding_mask.")

        inner_kw = {kk: vv for kk, vv in kwargs.items() if kk != "attention_mask"}

        def _all_ring_tags(tags: object, shard_len: int) -> torch.Tensor | None:
            if not (isinstance(tags, torch.Tensor) and tags.ndim == 1):
                return None
            if tags.shape[0] == shard_len:
                return _gather_token_tags(tags, self.pg, self.world_size, q.device).view(
                    self.world_size, shard_len
                )
            if tags.shape[0] == self.world_size * shard_len:
                return (
                    tags.to(device=q.device, dtype=torch.int32)
                    .reshape(self.world_size, shard_len)
                    .contiguous()
                )
            return None

        raw_q_tags = inner_kw.get("token_tags")
        raw_kv_tags = inner_kw.get("kv_token_tags")
        all_q_tags = _all_ring_tags(raw_q_tags, q.shape[1])
        all_kv_tags = (
            _all_ring_tags(raw_kv_tags, k.shape[1]) if raw_kv_tags is not None else all_q_tags
        )
        if all_q_tags is not None:
            inner_kw["token_tags"] = all_q_tags[self._ring_rank]

        self._ensure_buffers(q, k)
        kv_bufs = self._kv_bufs
        out = self._out_buf
        lse = self._lse_buf

        kv_bufs[0, 0].copy_(k)
        kv_bufs[0, 1].copy_(v)
        output_dtype = q.dtype
        for step in range(self.world_size):
            cur, nxt = step % 2, 1 - step % 2
            if step < self.world_size - 1:
                self._ring_send_recv(kv_bufs[cur], kv_bufs[nxt])
            step_kw = inner_kw
            if all_kv_tags is not None:
                src_rank = (self._ring_rank - step) % self.world_size
                step_kw = dict(inner_kw)
                if step == 0 and raw_kv_tags is None:
                    step_kw.pop("kv_token_tags", None)
                else:
                    step_kw["kv_token_tags"] = all_kv_tags[src_rank]
            block_out, block_lse_bh = self.inner.forward_with_lse(
                q=q,
                k=kv_bufs[cur, 0],
                v=kv_bufs[cur, 1],
                attention_mask=PredefinedAttentionMask.FULL,
                **step_kw,
            )
            output_dtype = block_out.dtype
            # Inner backend returns LSE as [B, H, S]; merge uses [B, S, H] with out [B, S, H, D].
            expected = (block_out.shape[0], block_out.shape[2], block_out.shape[1])
            assert block_lse_bh.shape == expected, (
                f"forward_with_lse must return LSE as [B, H, S] = {expected}, "
                f"got {tuple(block_lse_bh.shape)}"
            )
            block_lse = block_lse_bh.transpose(1, 2).contiguous()
            if step == 0:
                out.copy_(block_out)
                lse.copy_(block_lse)
            else:
                self._update_out_and_lse(out, lse, block_out, block_lse)
            if step < self.world_size - 1:
                self._ring_wait()
        if out.dtype != output_dtype:
            return out.to(dtype=output_dtype)
        return out

    @property
    def preferred_layout(self) -> AttentionTensorLayout:
        return self._preferred_layout

    @classmethod
    def support_fused_qkv(cls) -> bool:
        return False

    @classmethod
    def support_lse(cls) -> bool:
        return False


def wrap_parallel_attention(
    attn: AttentionBackend,
    *,
    visual_gen_mapping: Optional["VisualGenMapping"] = None,
    enable_sequence_parallel: bool = True,
    use_ulysses: bool = True,
    async_ulysses: bool = False,
    ulysses_head_plan: Optional[str] = None,
    ulysses_ce_context: Optional[_UlyssesCEContext] = None,
    head_group_fullgraph: bool = False,
    ulysses_group: Optional[dist.ProcessGroup] = None,
) -> AttentionBackend:
    """Wrap a compute backend with the configured parallelism strategy.

    Nesting order (inner → outer):
    - Attention2D + Ulysses: Attention2DAttention → UlyssesAttention
    - Ring + Ulysses: RingAttention → UlyssesAttention

    When ``enable_sequence_parallel`` is False, no wrappers are applied (callers
    use this for cross-attention paths that cannot use Ulysses/Ring/Attention2D).

    ``use_ulysses`` gates the Ulysses head-sharding wrap independently of
    ``ulysses_size``: pass False to skip it even when ``ulysses_size > 1`` (e.g. a
    SEPARATE_QKV cross-attn that falls back to all-gather and built its inner
    backend with the full, un-sharded head count). This keeps the wrap consistent
    with the caller's inner head-count decision.
    """
    if not enable_sequence_parallel or visual_gen_mapping is None:
        return attn

    vgm = visual_gen_mapping
    ring_size = vgm.ring_size
    ulysses_size = vgm.ulysses_size
    attn2d_size = vgm.attn2d_row_size * vgm.attn2d_col_size

    if attn2d_size > 1:
        attn = Attention2DAttention(
            inner_backend=attn,
            row_process_group=vgm.attn2d_row_group,
            col_process_group=vgm.attn2d_col_group,
        )
    elif ring_size > 1:
        attn = RingAttention(attn, process_group=vgm.ring_group)

    if ulysses_group is not None:
        # Explicit group override: wrap if the override group is non-trivial,
        # independent of vgm.ulysses_size (the caller's group may be wider or
        # narrower than the mapping's).
        if use_ulysses and dist.get_world_size(group=ulysses_group) > 1:
            attn = UlyssesAttention(
                attn,
                process_group=ulysses_group,
                async_ulysses=async_ulysses,
                ulysses_head_plan=ulysses_head_plan,
                ulysses_ce_context=ulysses_ce_context,
                head_group_fullgraph=head_group_fullgraph,
            )
    elif ulysses_size > 1 and use_ulysses:
        attn = UlyssesAttention(
            attn,
            process_group=vgm.ulysses_group,
            async_ulysses=async_ulysses,
            ulysses_head_plan=ulysses_head_plan,
            ulysses_ce_context=ulysses_ce_context,
            head_group_fullgraph=head_group_fullgraph,
        )
    return attn
