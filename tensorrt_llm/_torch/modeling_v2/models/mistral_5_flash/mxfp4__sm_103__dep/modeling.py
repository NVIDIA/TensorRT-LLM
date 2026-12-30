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
"""Dedicated GB300 / SM103 attention-DP + EP (DEP) Modeling V2 target for Mistral 5 Flash."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import torch

from tensorrt_llm._torch.modeling_v2._features import PrefillCudaGraph
from tensorrt_llm._torch.modeling_v2.catalog.comm.allgather import allgather
from tensorrt_llm._torch.modeling_v2.catalog.comm.allreduce import allreduce_group_args
from tensorrt_llm._torch.modeling_v2.catalog.comm.reducescatter import reducescatter
from tensorrt_llm._torch.modules.multi_stream_utils import do_multi_stream
from tensorrt_llm.functional import AllReduceStrategy

from ..attention_metadata import attention_step_args
from ..ops.moe.mxfp4_clamped_relu2 import clamped_relu2
from ..sm103_common import layer_views as _sm103_layer_views

try:
    from ..sm103_common.dep_fast_step_prep import (
        _CUDA_GRAPH_DUMMY_REQUEST_ID,
        DepFastStepPrepCache,
        fast_max_kv_len_host,
        sm103_dep_fast_step_prep_enabled,
    )
except ImportError:  # pragma: no cover - standalone CPU stub-package unit tests
    _CUDA_GRAPH_DUMMY_REQUEST_ID = (1 << 64) - 1

    class DepFastStepPrepCache:  # type: ignore[no-redef]
        def __init__(self, *, dp_rank: int = 0, world_size: int = 1) -> None:
            del dp_rank, world_size

        def reset(self) -> None:
            return None

    def sm103_dep_fast_step_prep_enabled(*, default: bool = True) -> bool:
        del default
        return False

    def fast_max_kv_len_host(kv_host: Any, num_seqs: int, fallback: int) -> int:
        return (
            int(kv_host[:num_seqs].max().item())
            if kv_host is not None and num_seqs > 0
            else int(fallback)
        )


try:
    from ..sm103_common.ctx_eager_opt import prepare_sm103_ctx_step_cache
except (
    ImportError
):  # pragma: no cover - standalone CPU unit-test harnesses without full package tree

    def prepare_sm103_ctx_step_cache(*_args: Any, **_kwargs: Any) -> Any:
        return None


from ..sm103_common.kernels.moe.runner import sm103_moe_prefill_min_tokens
from ..sm103_common.kernels.wide_residual import (
    fast_rmsnorm,
    fused_wide_init_and_read_rmsnorm,  # noqa: F401
    fused_wide_read_rmsnorm,
    fused_wide_write_and_read_rmsnorm,  # noqa: F401
    fused_wide_write_and_read_rmsnorm_2add,
)

try:
    from ..sm103_common.kernels.wide_residual_v2_cutedsl import (
        sm103_ctx_wideres_v2_enabled as _dep_ctx_wideres_v2_enabled,
    )
    from ..sm103_common.kernels.wide_residual_v2_cutedsl import (
        sm103_dep_wideres_decode_v2_enabled as _dep_wideres_decode_v2_enabled,
    )
    from ..sm103_common.kernels.wide_residual_v2_cutedsl import (
        warmup_sm103_wideres_decode_v2 as _warmup_sm103_wideres_decode_v2,
    )
    from ..sm103_common.kernels.wide_residual_v2_cutedsl import (
        warmup_sm103_wideres_v2 as _warmup_sm103_wideres_v2,
    )
except ImportError:  # pragma: no cover - standalone CPU harnesses without CuTe-DSL

    def _dep_ctx_wideres_v2_enabled(*, default: bool = True) -> bool:
        del default
        return False

    def _dep_wideres_decode_v2_enabled(*, default: bool = True) -> bool:
        del default
        return False

    def _warmup_sm103_wideres_decode_v2(*_args: Any, **_kwargs: Any) -> int:
        return 0

    def _warmup_sm103_wideres_v2(*_args: Any, **_kwargs: Any) -> int:
        return 0


from ..sm103_common.layer_views import (
    BlockKind,
    MoeLayerView,
    Sm103BaseDecoder,
    Sm103BaseForCausalLM,
    Sm103GdpStep,
    linear_bf16_or_ref,
    prepare_sm103_gdp_step,
    run_packed_router_fc1_shared_up,
    sigmoid_logit_bias_routing,
)
from ..sm103_common.mtp import Sm103MTPEagleWorker
from .kernels.decode_fusions import (
    DEP_ROUTER_QUANT_MAX_ROWS,  # noqa: F401
    dep_decode_fusions_enabled,
    dep_fused_clamped_relu2,
    dep_fused_router_and_latent_mxfp8,  # noqa: F401
    dep_fused_router_top10,
)
from .ops.adp_vocab_head import DEFAULT_MAX_ROWS as _ADP_HEAD_DEFAULT_MAX_ROWS
from .ops.adp_vocab_head import MODE_SHARD_ARGMAX as _MODE_SHARD_ARGMAX
from .ops.adp_vocab_head import MODE_SHARD_FP32 as _MODE_SHARD_FP32
from .ops.adp_vocab_head import (
    Ml5AdpDraftHead,
    Ml5AdpExchangeWorkspace,
    adp_exchange_supported,
    adp_vocab_argmax_tokens,
    adp_vocab_fp32_logits,
    dep_adp_head_enabled,
    get_adp_head_workspace,
    reserve_adp_head_workspace,
    select_adp_head_mode,
)
from .ops.ep_moe_fused import (
    Ml5EpMoeFused,
    dep_ep_a2a_v2_enabled,  # noqa: F401
    dep_push_a2a_enabled,
)
from .ops.prefill_mnnvl_a2a import (
    Ml5DepPrefillMnnvlA2A,
    dep_prefill_mnnvl_a2a_enabled,  # noqa: F401
)
from .weights import load_checkpoint as _load_dep_checkpoint
from .weights import load_weights as _load_dep_weights

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends import AttentionMetadata


def dep_shortcut_overlap_enabled() -> bool:
    """Return True (2-stream DEP shortcut-MoE side-stream overlap is enabled for MNNVL Push-A2A)."""
    return True


def dep_ctx_prefill_overlap_enabled() -> bool:
    """Return False (CTX prefill uses single-stream MNNVL Gather + ReduceScatter)."""
    return False


def _pad_rows_uniform(
    tensor: torch.Tensor,
    target_rows: int,
    *,
    fill_value: int | float = 0,
) -> torch.Tensor:
    """Zero/constant-pad dim 0 of ``tensor`` from ``rows`` to ``target_rows`` (contiguous)."""
    rows = int(tensor.shape[0])
    if rows == target_rows:
        return tensor.contiguous()
    assert rows < target_rows, f"Cannot pad rows={rows} to smaller target_rows={target_rows}"
    out = tensor.new_full((target_rows, *tensor.shape[1:]), fill_value)
    if rows > 0:
        out[:rows].copy_(tensor)
    return out


def _repack_uniform_for_reducescatter(
    real_out: torch.Tensor,
    dp_sizes: Sequence[int],
    tmax: int,
) -> torch.Tensor:
    """Scatter compact ``[sum(dp_sizes), L]`` expert outputs back into zero-padded ``[W * tmax, L]``.

    Padded tail slots ``[r * tmax + dp_sizes[r] : (r + 1) * tmax]`` are strictly zero on EVERY rank,
    so symmetric ``reducescatter(..., sizes=None)`` sums real rows identically to ragged
    ``reducescatter`` and each rank takes ``[:local_rows]`` with zero contamination.
    """
    world = len(dp_sizes)
    padded = real_out.new_zeros((world * tmax, *real_out.shape[1:]))
    cursor = 0
    for r, sz_raw in enumerate(dp_sizes):
        sz = int(sz_raw)
        if sz > 0:
            padded[r * tmax : r * tmax + sz].copy_(real_out[cursor : cursor + sz])
            cursor += sz
    return padded


def _pack_routing_for_allgather(
    selected_experts: torch.Tensor,
    final_scales: torch.Tensor,
) -> torch.Tensor:
    """Pack ``int32`` ``selected_experts`` + ``float32`` ``final_scales`` into one ``[T, 2*K]`` int32.

    Allows coalescing the two metadata ``allgather`` calls into a SINGLE symmetric collective when
    both tensors share the exact 4-byte element width (``int32`` / ``float32``) and shape ``[T, K]``.
    """
    exp_i32 = selected_experts.to(torch.int32).contiguous()
    sc_i32 = final_scales.to(torch.float32).contiguous().view(torch.int32)
    return torch.cat((exp_i32, sc_i32), dim=-1).contiguous()


def _unpack_routing_from_allgather(
    packed: torch.Tensor,
    topk: int,
    *,
    experts_dtype: torch.dtype,
    scales_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invert :func:`_pack_routing_for_allgather` back to ``(selected_experts, final_scales)``."""
    exp = packed[:, :topk].contiguous()
    sc = packed[:, topk : 2 * topk].contiguous().view(torch.float32)
    if exp.dtype != experts_dtype:
        exp = exp.to(experts_dtype)
    if sc.dtype != scales_dtype:
        sc = sc.to(scales_dtype)
    return exp, sc


def _record_stream_safe(tensor: torch.Tensor, stream: torch.cuda.Stream) -> None:
    """Call ``tensor.record_stream(stream)`` safely outside capture (ignoring non-PyTorch buffers)."""
    if not tensor.is_cuda:
        return
    try:
        tensor.record_stream(stream)
    except RuntimeError as exc:
        if (
            torch.cuda.memory.get_allocator_backend() != "cudaMallocAsync"
            or "ptr not found in ptr_info" not in str(exc)
        ):
            raise


@PrefillCudaGraph.supported(when=lambda _: False, warning_if_not_support=True)
class PrefillTarget:
    """SM103 DEP step target for context and mixed prefill+decode steps."""

    def __init__(self, core: Mistral5FlashSm103DepDecoder) -> None:
        self.core = core

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        del position_ids
        core = self.core
        if inputs_embeds is not None:
            hidden = inputs_embeds
        else:
            if input_ids is None:
                raise ValueError("Either input_ids or inputs_embeds must be provided.")
            hidden = core.embed_tokens(input_ids)
        all_rank_num_tokens = kwargs.get("all_rank_num_tokens")
        if all_rank_num_tokens is None:
            all_rank_num_tokens = getattr(attn_metadata, "all_rank_num_tokens", None)
        return core._run_blocks(
            hidden,
            attn_metadata,
            is_decode=False,
            all_rank_num_tokens=all_rank_num_tokens,
        )


@PrefillCudaGraph.supported(when=lambda _: False, warning_if_not_support=True)
class DecodeTarget:
    """SM103 DEP step target for pure decode and MTP verify steps (CUDA-graph capturable)."""

    def __init__(self, core: Mistral5FlashSm103DepDecoder) -> None:
        self.core = core

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        del position_ids
        core = self.core
        if inputs_embeds is not None:
            hidden = inputs_embeds
        else:
            if input_ids is None:
                raise ValueError("Either input_ids or inputs_embeds must be provided.")
            hidden = core.embed_tokens(input_ids)
        all_rank_num_tokens = kwargs.get("all_rank_num_tokens")
        if all_rank_num_tokens is None:
            all_rank_num_tokens = getattr(attn_metadata, "all_rank_num_tokens", None)
        return core._run_blocks(
            hidden,
            attn_metadata,
            is_decode=True,
            all_rank_num_tokens=all_rank_num_tokens,
        )


class Mistral5FlashSm103DepDecoder(Sm103BaseDecoder):
    """SM103 attention-DP + EP decoder owning DEP2/DEP4/DEP8/DEP16 layouts.

    SM103 + SM103 + Prefill Comm additions (owned strictly inside ``mxfp4__sm_103__dep/``):
      - One-sided NVLink/MNNVL MXFP8 A2A + zero-SMEM FC2-epilogue push combine via
        :class:`Ml5EpMoeFused` (``sm103_dep``, default ON), extended to
        arbitrary prefill lengths via chunked MNNVL Push-A2A
        (``sm103_dep``, default ON; eliminates NCCL RING_LL on prefill).
      - Uniform-padded symmetric ``sizes=None`` NCCL AllGather (coalesced routing) + ReduceScatter
        fallback (``sm103_dep``, default ON) whenever MNNVL is
        unavailable or disabled, eliminating ``allgatherOp.cpp`` / ``reducescatterOp.cpp``
        serialized ``ncclBroadcast`` / ``ncclReduce`` RING_LL loops on ragged ``dp_sizes``.
      - Position-1 shortcut-MoE ``_side_stream`` overlap across all 36 MoE blocks
        (``sm103_dep``, default ON ONLY when single-chunk SM103
        one-sided A2A is active, ``do_multi_stream()`` is True, and ``rows > 0`` — NEVER launches
        NCCL on ``_side_stream``, preserves ``record_stream`` outside capture, and keeps MTP layer
        56 strictly serial).
    """

    prefill_target_cls = PrefillTarget
    decode_target_cls = DecodeTarget

    def __init__(self, model_config: Any) -> None:
        super().__init__(model_config, expected_attn_dp=True)
        mapping = model_config.mapping
        self._allreduce_strategy = AllReduceStrategy.NCCL
        if mapping.tp_size > 1:
            self._allreduce_args = allreduce_group_args(
                mapping, strategy=int(AllReduceStrategy.NCCL)
            )
        else:
            self._allreduce_args = {}
        self._process_group = self._allreduce_args.get("process_group")
        max_num_tokens = getattr(model_config, "max_num_tokens", None)
        self._ep_moe_fused: Ml5EpMoeFused | None = (
            Ml5EpMoeFused(
                mapping,
                hidden=self.latent,
                num_experts=self.num_experts,
                top_k_actual=self.topk,
                max_num_tokens=max_num_tokens,
            )
            if mapping.tp_size > 1
            else None
        )
        # SM103: One-sided MNNVL Direct-P2P DEP CTX Prefill Gather & ReduceScatter
        # (replaces 111x AllGatherV_RING_LL + 37x ReduceScatter while keeping prefill_group_gemm
        # 100% intact; gated strictly on group-synchronized invariants with max(dp_sizes) > 1024
        # so decode/CUDA-graph steps and asymmetric ADP ranks never diverge!).
        self._prefill_mnnvl_a2a: Ml5DepPrefillMnnvlA2A | None = (
            Ml5DepPrefillMnnvlA2A(
                mapping,
                hidden=self.latent,
                top_k=self.topk,
            )
            if mapping.tp_size > 1
            else None
        )
        # Active step's real_rows device word (published by Sm103DepMTPEagleWorker before
        # target forward, scoped strictly to that step and cleared in forward()'s finally outside
        # CUDA-graph capture, and disabled during MTP draft steps where rows != target).
        self._step_real_rows: torch.Tensor | None = None
        self._real_rows_published: bool = False
        # SM103 Component B: per-graph-key zero-allocation step metadata & dispatch cache.
        self._fast_step_prep_cache: DepFastStepPrepCache = DepFastStepPrepCache(
            dp_rank=int(getattr(mapping, "tp_rank", 0)),
            world_size=max(1, int(getattr(mapping, "tp_size", 1))),
        )
        self._first_moe_prefix: str | None = None
        # SM103: idempotent per-device warmup guard for Wide-Res v2 decode/CTX CuTe-DSL kernels.
        self._wideres_v2_warmed_key: tuple[int, int, bool, bool] | None = None

    def _warmup_wideres_v2_kernels(
        self,
        device: torch.device,
        *,
        decode_only: bool = False,
    ) -> int:
        """Pre-compile SM103 Wide-Res v2 CuTe-DSL variants strictly outside CUDA-graph capture."""
        if (
            device.type != "cuda"
            or not torch.cuda.is_available()
            or torch.cuda.is_current_stream_capturing()
        ):
            return 0
        h = int(self.hidden)
        if h <= 0 or (h % 256) != 0:
            return 0
        ctx_on = (not decode_only) and _dep_ctx_wideres_v2_enabled() and (h % 512 == 0)
        dec_on = _dep_wideres_decode_v2_enabled()
        if not ctx_on and not dec_on:
            return 0
        dev_id = torch.cuda.current_device() if device.index is None else int(device.index)
        prev = self._wideres_v2_warmed_key
        if prev is not None and prev[0] == dev_id and prev[1] == h:
            need_ctx = ctx_on and not prev[2]
            need_dec = dec_on and not prev[3]
            if not need_ctx and not need_dec:
                return 0
            eff_ctx_flag = prev[2] or ctx_on
            eff_dec_flag = prev[3] or dec_on
        else:
            need_ctx = ctx_on
            need_dec = dec_on
            eff_ctx_flag = ctx_on
            eff_dec_flag = dec_on
        if need_ctx:
            compiled = int(_warmup_sm103_wideres_v2(device, hidden=h, include_decode=need_dec))
        else:
            compiled = int(_warmup_sm103_wideres_decode_v2(device, hidden=h))
        if compiled > 0:
            self._wideres_v2_warmed_key = (dev_id, h, eff_ctx_flag, eff_dec_flag)
        return compiled

    def post_load_weights(self) -> None:
        super().post_load_weights()
        self._first_moe_prefix = next(
            (v.moe.prefix for v in self.layer_views if v.moe is not None),
            None,
        )
        self._fast_step_prep_cache.reset()
        self._wideres_v2_warmed_key = None
        if (
            self._derived_device is not None
            and self._derived_device.type == "cuda"
            and torch.cuda.is_available()
        ):
            if self._moe_stream is None or self._moe_stream.device != self._derived_device:
                dev_idx = (
                    self._derived_device.index
                    if self._derived_device.index is not None
                    else torch.cuda.current_device()
                )
                try:
                    from tensorrt_llm._torch.modules.multi_stream_utils import private_stream

                    self._moe_stream = private_stream(dev_idx, "ml5_dep_ctx_moe")
                except Exception:
                    self._moe_stream = torch.cuda.Stream(device=self._derived_device)
            if not torch.cuda.is_current_stream_capturing():
                self._warmup_wideres_v2_kernels(self._derived_device)
        else:
            self._moe_stream = None
        if self._ep_moe_fused is not None and self._derived_device is not None:
            self._ep_moe_fused.ensure_workspace(self._derived_device)
        if self._prefill_mnnvl_a2a is not None and self._derived_device is not None:
            self._prefill_mnnvl_a2a.ensure_workspace(self._derived_device)

    def _reduce_mixer(self, tensor: torch.Tensor) -> torch.Tensor:
        # Attention, GDP, and dense MLP are replicated across ADP ranks (zero mixer collectives).
        return tensor

    def _reduce_shared(self, tensor: torch.Tensor) -> torch.Tensor:
        # Shared expert is replicated across ADP ranks (zero shared-expert collectives).
        return tensor

    def _can_use_push_a2a(
        self,
        prefix: str,
        dp_sizes: list[int] | None,
        device: torch.device,
    ) -> bool:
        """Group-synchronized check for whether SM103 one-sided push A2A serves this MoE step."""
        if (
            self._ep_moe_fused is None
            or dp_sizes is None
            or len(self._tp_group) <= 1
            or not dep_push_a2a_enabled()
        ):
            return False
        packed = self.packed_experts.get(prefix)
        if packed is None:
            return False
        return self._ep_moe_fused.can_serve_step(dp_sizes, packed, device)

    def _can_use_shortcut_overlap(
        self,
        moe_prefix: str,
        dp_sizes: list[int] | None,
        rows: int,
        device: torch.device,
    ) -> bool:
        """Enable Position-1 shortcut-MoE ``_side_stream`` overlap ONLY under all safety guards.

        NEVER runs NCCL collectives on ``_side_stream``: requires SM103 one-sided push A2A to be
        active for this step (zero NCCL communicators on the routed MoE branch), ``rows > 0``,
        ``do_multi_stream()`` True, ``_side_stream`` + events initialized, and
        ``sm103_dep != 0``.

        Also disables ``_side_stream`` overlap on multi-chunk prefill steps
        (``max(dp_sizes) > ws.max_tokens`` or ``W * max(dp_sizes) > max_dispatch_rows``) so
        heavy prefill 2-CTA FC1/FC2 + cross-rank MNNVL barriers never contend with ``main_stream``
        prefill Attention/GDP on 152 SMs, while keeping single-chunk decode/verify overlap
        100% identical to SM103.
        """
        if not (
            dep_shortcut_overlap_enabled()
            and rows > 0
            and device.type == "cuda"
            and self._side_stream is not None
            and self._shortcut_ready_ev is not None
            and self._shortcut_done_ev is not None
            and do_multi_stream()
            and self._can_use_push_a2a(moe_prefix, dp_sizes, device)
        ):
            return False
        fused = getattr(self, "_ep_moe_fused", None)
        ws = fused.workspace if fused is not None else None
        if ws is not None and dp_sizes is not None:
            tmax = max(int(s) for s in dp_sizes)
            if tmax > ws.max_tokens or len(dp_sizes) * tmax > fused.max_dispatch_rows:
                return False
        return True

    def _can_use_prefill_mnnvl_a2a(
        self,
        prefix: str,
        latent_in: torch.Tensor,
        dp_sizes: list[int] | None,
        *,
        topk: int,
    ) -> tuple[bool, bool, Any]:
        """Group-synchronized check for SM103 MNNVL Direct-P2P DEP CTX prefill A2A.

        CRITICAL ADP COLLECTIVE-AGREEMENT INVARIANT:
        NEVER passes rank-local ``is_decode`` / ``attn_metadata.num_contexts`` into
        ``Ml5DepPrefillMnnvlA2A.can_serve_step()``! On asymmetric ADP steps (e.g.
        ``dp_sizes=[8192, 0, 0, 0]`` or ``[8192, 4, 0, 1]``), active prefill rank(s) have
        ``num_contexts > 0`` while idle/decode peers have ``num_contexts == 0``. Gating strictly on
        group-synchronized invariants (``dp_sizes`` with ``max(dp_sizes) > 1024``, ``packed``,
        ``dtype``, env toggle, ``not is_current_stream_capturing()``, and MNNVL readiness) ensures
        ALL ``ep_size`` ranks enter MNNVL Gather or fall back to NCCL in exact lockstep.
        """
        op = getattr(self, "_prefill_mnnvl_a2a", None)
        if op is None or dp_sizes is None or len(self._tp_group) <= 1:
            return False, False, None
        packed = self.packed_experts.get(prefix)
        return op.can_serve_step(
            dp_sizes,
            packed,
            latent_in,
            top_k=topk,
        )

    def _run_moe_routed(
        self,
        moe: MoeLayerView,
        latent_in: torch.Tensor,
        selected_experts: torch.Tensor,
        final_scales: torch.Tensor,
        dp_sizes: list[int] | None,
        *,
        output: torch.Tensor | None = None,
        max_ctas: int | None = None,
    ) -> torch.Tensor:
        if dp_sizes is not None and len(self._tp_group) > 1:
            if self._can_use_push_a2a(moe.prefix, dp_sizes, latent_in.device):
                assert self._ep_moe_fused is not None
                packed = self.packed_experts[moe.prefix]
                return self._ep_moe_fused.run(
                    latent_in,
                    packed,
                    dp_sizes,
                    selected_experts=selected_experts,
                    final_scales=final_scales,
                    clamp_value=self.activation_clamp_value,
                    real_rows=self._step_real_rows,
                )
            topk = int(selected_experts.shape[1])
            use_mnnvl_prefill, use_mnnvl_mxfp8, mnnvl_mxfp8_q = self._can_use_prefill_mnnvl_a2a(
                moe.prefix, latent_in, dp_sizes, topk=topk
            )
            if use_mnnvl_prefill:
                prefill_op = self._prefill_mnnvl_a2a
                assert prefill_op is not None

                def _local_moe_cb(
                    lat: torch.Tensor,
                    exp: torch.Tensor,
                    sc: torch.Tensor,
                    *,
                    prequant_x_fp8: torch.Tensor | None = None,
                    prequant_x_sf: torch.Tensor | None = None,
                    output: torch.Tensor | None = None,
                ) -> torch.Tensor:
                    out = self._run_local_mxfp4_moe(
                        moe.prefix,
                        lat,
                        exp,
                        sc,
                        prequant_x_fp8=prequant_x_fp8,
                        prequant_x_sf=prequant_x_sf,
                        output=output,
                    )
                    assert out is not None
                    return out

                run_kwargs: dict[str, Any] = dict(
                    local_moe_fn=_local_moe_cb,
                    use_mxfp8_gather=use_mnnvl_mxfp8,
                    mxfp8_quantize_fn=mnnvl_mxfp8_q,
                )
                if output is not None:
                    run_kwargs["output"] = output
                if max_ctas is not None:
                    run_kwargs["max_ctas"] = max_ctas
                return prefill_op.run(
                    latent_in,
                    selected_experts,
                    final_scales,
                    dp_sizes,
                    **run_kwargs,
                )
            sizes = None if len(set(dp_sizes)) == 1 else dp_sizes

            global_latent = allgather(
                latent_in.contiguous(), sizes, self._tp_group, self._process_group
            )
            global_experts = allgather(
                selected_experts.contiguous(), sizes, self._tp_group, self._process_group
            )
            global_scales = allgather(
                final_scales.contiguous(), sizes, self._tp_group, self._process_group
            )
            global_out = self._run_local_mxfp4_moe(
                moe.prefix, global_latent, global_experts, global_scales
            )
            return reducescatter(
                global_out.contiguous(), sizes, self._tp_group, self._process_group
            )
        return self._run_local_mxfp4_moe(moe.prefix, latent_in, selected_experts, final_scales)

    def _route_dep_moe(
        self,
        moe: MoeLayerView,
        router_logits: torch.Tensor,
        latent_in: torch.Tensor,
        *,
        pad_to_12: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select top-k experts using the 1-launch fused DEP Triton router when eligible.

        CRITICAL DEP WIDTH CONTRACT:
        - Passes ``pad_to_12=True`` ONLY when the immediate consumer strictly accepts 16B-aligned
          ``[M, 12]`` with ``-1`` / ``0.0`` sentinels in slots 10..11 (SM103 ``Ml5EpMoeFused`` or
          single-rank CuTe-DSL ``RunnerSort512`` decode).
        - Passes ``pad_to_12=False`` for NCCL AllGather, baseline ``run_mxfp4_clamped_relu2_moe``,
          and prefill ``prefill_group_gemm`` so ``[M, 12]`` with ``-1`` sentinels is NEVER fed to
          any consumer expecting exact ``top_k = 10``.
        - Handles ``M == 0`` (idle DP rank) cleanly without launching any 0-grid GPU kernel.
        - Controlled by ``sm103_dep`` (default ON; ``=0`` reverts to
          eager ``sigmoid_logit_bias_routing``).
        """
        topk = int(getattr(self, "topk", 10))
        if int(router_logits.shape[0]) == 0:
            out_k = 12 if (pad_to_12 and topk <= 12) else topk
            return (
                torch.empty((0, out_k), dtype=torch.int32, device=router_logits.device),
                torch.empty((0, out_k), dtype=torch.float32, device=router_logits.device),
            )
        if dep_decode_fusions_enabled() and router_logits.is_cuda:
            return dep_fused_router_top10(
                router_logits,
                moe.router_bias,
                topk=topk,
                routed_scale=self.routed_scale,
                bias_space=self.router_bias_space,
                pad_to_12=pad_to_12,
            )
        norm_space = "score" if self.router_bias_space == "sigmoid" else self.router_bias_space
        ids, scales = sigmoid_logit_bias_routing(
            router_logits,
            moe.router_bias,
            topk,
            self.routed_scale,
            bias_space=norm_space,
        )
        # Challenger M3: guard ids.shape[1] < 12 cleanly on rollback/fallback paths.
        if pad_to_12 and ids.shape[1] < 12:
            rows = int(ids.shape[0])
            ids_pad = torch.full((rows, 12), -1, dtype=torch.int32, device=ids.device)
            scales_pad = torch.zeros((rows, 12), dtype=torch.float32, device=scales.device)
            if rows > 0:
                ids_pad[:, : ids.shape[1]].copy_(ids)
                scales_pad[:, : scales.shape[1]].copy_(scales)
            return ids_pad, scales_pad
        return ids, scales

    def _can_pad_router_to_12_local(
        self,
        moe: MoeLayerView,
        latent_in: torch.Tensor,
        dp_sizes: list[int] | None,
    ) -> bool:
        """True iff the non-push-A2A local MoE consumer strictly accepts ``[M, 12]`` padded IDs.

        Never returns True when NCCL AllGather runs across multiple ranks (saves 20% AllGather
        metadata bytes and keeps ``prefill_group_gemm`` / baseline MoE strictly ``[M, 10]``) or
        when ``latent_in.shape[0] > 1024`` or ``>= sm103_moe_prefill_min_tokens()`` (Challenger M2:
        keeps prefill slabs entering ``prefill_group_gemm`` strictly at exact ``top_k == 10``).
        """
        if dp_sizes is not None and len(self._tp_group) > 1:
            return False
        if not latent_in.is_cuda or moe.prefix not in self.packed_experts:
            return False
        rows = int(latent_in.shape[0])
        if rows > 1024 or rows >= sm103_moe_prefill_min_tokens():
            return False
        packed = self.packed_experts[moe.prefix]
        return (
            _sm103_layer_views.sm103_moe_backend() != "baseline"
            and self.num_experts == 512
            and self.topk == 10
            and packed.num_local_experts * self.moe_ep_size <= 512
            and _sm103_layer_views.is_sm103_cutedsl_moe_available(latent_in.device, packed)
        )

    def _run_routed_branch_push_a2a(
        self,
        moe: MoeLayerView,
        shortcut_input: torch.Tensor,
        dp_sizes: list[int],
        *,
        on_side_stream: bool = False,
        precomputed_router_latent: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Full routed MoE branch using SM103 + SM103 one-sided A2A (zero NCCL!).

        When ``on_side_stream=True`` (SM103 shortcut-MoE overlap concurrent with ``main_stream``
        Attention/GDP), forces ``use_streamk=False`` on 1-CTA FC1 so inter-CTA Stream-K
        spin-waits cannot deadlock when ``main_stream`` holds SMs on GB300.

        SM103:
          - Threads ``fc1_latent_mxfp8`` (and optional pre-quantized ``routed_input_mxfp8``)
            cleanly through ``_run_router_and_fc1_latent``.
          - When ``fc2_latent_mxfp8`` is active with ``bf16_fallback is None`` and fused combine
            epilogue is enabled, fuses ``Combine + fc2_norm + 128x4 MXFP8 quant`` directly inside
            ``Ml5EpCombineReduceKernel`` (0 intermediate BF16 HBM round-trips, -78 launches/step!)
            and feeds ``(rn_fp8, rn_sf)`` straight into ``fc2_latent_mxfp8``.
        """
        assert self._ep_moe_fused is not None
        packed = self.packed_experts[moe.prefix]
        rows = int(shortcut_input.shape[0])
        _v2_fn = globals().get("dep_ep_a2a_v2_enabled")
        _rq_fn = globals().get("dep_fused_router_and_latent_mxfp8")
        _rq_max = int(globals().get("DEP_ROUTER_QUANT_MAX_ROWS", 512))
        _ep_sz = len(dp_sizes) if dp_sizes else int(getattr(self, "moe_ep_size", 1))
        try:
            _v2_on = bool(_v2_fn(ep_size=_ep_sz)) if _v2_fn is not None else False
        except TypeError:
            _v2_on = bool(_v2_fn()) if _v2_fn is not None else False
        fuse_router_quant = (
            _v2_on
            and _rq_fn is not None
            and dep_decode_fusions_enabled()
            and shortcut_input.is_cuda
            and shortcut_input.dtype == torch.bfloat16
            and 0 < rows <= _rq_max
            and int(getattr(self, "latent", 0)) == 1536
            and int(getattr(self, "num_experts", 0)) == 512
            and int(getattr(self, "topk", 0)) == 10
        )
        if precomputed_router_latent is not None:
            router_logits, latent_in = precomputed_router_latent
            if not fuse_router_quant and not latent_in.is_contiguous():
                latent_in = latent_in.contiguous()
        elif hasattr(self, "_run_router_and_fc1_latent"):
            router_logits, latent_in = self._run_router_and_fc1_latent(
                moe,
                shortcut_input,
                contiguous_latent=not fuse_router_quant,
            )
        else:
            router_logits = linear_bf16_or_ref(shortcut_input, moe.router, weight_t=moe.router_t)
            latent_in = linear_bf16_or_ref(
                shortcut_input, moe.fc1_latent, weight_t=moe.fc1_latent_t
            )

        prequant_x_fp8: torch.Tensor | None = None
        prequant_x_sf: torch.Tensor | None = None
        if fuse_router_quant:
            assert _rq_fn is not None
            selected_experts, final_scales, prequant_x_fp8, prequant_x_sf = _rq_fn(
                router_logits,
                latent_in,
                moe.router_bias,
                topk=int(self.topk),
                routed_scale=self.routed_scale,
                bias_space=self.router_bias_space,
                pad_to_12=True,
            )
        else:
            selected_experts, final_scales = self._route_dep_moe(
                moe, router_logits, latent_in, pad_to_12=True
            )
        extra_kw_bf16: dict[str, Any] = {}
        if prequant_x_fp8 is not None and prequant_x_sf is not None:
            extra_kw_bf16["prequant_x_fp8"] = prequant_x_fp8
            extra_kw_bf16["prequant_x_sf"] = prequant_x_sf
        routed_latent = self._ep_moe_fused.run(
            latent_in,
            packed,
            dp_sizes,
            selected_experts=selected_experts,
            final_scales=final_scales,
            clamp_value=self.activation_clamp_value,
            real_rows=self._step_real_rows,
            use_streamk=(False if on_side_stream else None),
            **extra_kw_bf16,
        )
        routed_normed = fast_rmsnorm(routed_latent, moe.fc2_norm, self.eps)
        return linear_bf16_or_ref(routed_normed, moe.fc2_latent, weight_t=moe.fc2_latent_t)

    def _run_shared_branch(
        self,
        moe: MoeLayerView,
        shared_input: torch.Tensor,
        *,
        shared_up_raw: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Replicated shared expert branch (zero collectives in DEP).

        NOTE (SM103): Deliberately does NOT forward ``out`` into ``linear_bf16_or_ref``
        (``cublas_mm`` ignores ``out`` and falls back to ``out.copy_(res)``, adding 44 MiB D2D
        copies per block @ 8K as proven in live GB300 Run ``bd749655``). Retained as an optional
        kwarg for signature backwards compatibility.
        """
        del out
        if shared_up_raw is None:
            shared_up_raw = linear_bf16_or_ref(
                shared_input,
                moe.shared_up,
                weight_t=moe.shared_up_t,
            )
        shared_up = (
            dep_fused_clamped_relu2(shared_up_raw, clamp_value=self.activation_clamp_value)
            if dep_decode_fusions_enabled()
            else clamped_relu2(shared_up_raw, clamp_value=self.activation_clamp_value)
        )
        return self._reduce_shared(
            linear_bf16_or_ref(
                shared_up,
                moe.shared_down,
                weight_t=moe.shared_down_t,
            )
        )

    def _run_moe_tail(
        self,
        moe: MoeLayerView,
        routed_latent: torch.Tensor,
        shared_input: torch.Tensor,
        *,
        shared_up_raw: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Finish DEP MoE from reduced ``routed_latent [T, L]`` and ``shared_input [T, H]``."""
        routed_normed = fast_rmsnorm(routed_latent, moe.fc2_norm, self.eps)
        routed_out = linear_bf16_or_ref(routed_normed, moe.fc2_latent, weight_t=moe.fc2_latent_t)
        shared_out = self._run_shared_branch(
            moe,
            shared_input,
            shared_up_raw=shared_up_raw,
        )
        return routed_out + shared_out

    def _run_moe_view(
        self,
        moe: MoeLayerView,
        routed_input: torch.Tensor,
        shared_input: torch.Tensor,
        dp_sizes: list[int] | None,
    ) -> torch.Tensor:
        """Run latent MoE using fused router + SM103 one-sided push A2A when eligible.

        Uses the 1-launch fused DEP Triton router across BOTH SM103 push-A2A (``pad_to_12=True``)
        and NCCL/single-rank fallback paths (``pad_to_12=False`` for NCCL/baseline/prefill,
        preserving exact ``M == 0`` empty-rank DP participation, MTP layer 56 serial execution,
        and ``b4-mxfp8-v2`` ``shared_input_mxfp8`` forwarding).
        """
        local_rows = routed_input.shape[0]
        if (
            dp_sizes is not None
            and len(self._tp_group) > 1
            and self._can_use_push_a2a(moe.prefix, dp_sizes, routed_input.device)
        ):
            assert self._ep_moe_fused is not None
            packed = self.packed_experts[moe.prefix]
            if local_rows == 0:
                empty_latent = routed_input.new_empty((0, self.latent))
                empty_logits = routed_input.new_empty((0, self.num_experts))
                empty_ids, empty_scales = self._route_dep_moe(
                    moe, empty_logits, empty_latent, pad_to_12=True
                )
                self._ep_moe_fused.run(
                    empty_latent,
                    packed,
                    dp_sizes,
                    selected_experts=empty_ids,
                    final_scales=empty_scales,
                    clamp_value=self.activation_clamp_value,
                    real_rows=self._step_real_rows,
                )
                return routed_input
            precomputed_rl: tuple[torch.Tensor, torch.Tensor] | None = None
            precomputed_sh: torch.Tensor | None = None
            if self._can_use_packed_router_fc1_shared_up(moe, routed_input, shared_input):
                packed3 = moe.router_fc1_shared_up_packed
                assert packed3 is not None
                r_log, l_in, precomputed_sh = run_packed_router_fc1_shared_up(
                    routed_input,
                    packed3,
                    contiguous_router=False,
                    contiguous_latent=False,
                    contiguous_shared_up=False,
                    linear_fn=linear_bf16_or_ref,
                )
                precomputed_rl = (r_log, l_in)
            routed_out = self._run_routed_branch_push_a2a(
                moe,
                routed_input,
                dp_sizes,
                precomputed_router_latent=precomputed_rl,
            )
            shared_out = self._run_shared_branch(
                moe,
                shared_input,
                shared_up_raw=precomputed_sh,
            )
            return routed_out + shared_out

        if not dep_decode_fusions_enabled() or not routed_input.is_cuda:
            return super()._run_moe_view(
                moe,
                routed_input,
                shared_input,
                dp_sizes,
            )

        precomputed_sh_local: torch.Tensor | None = None
        if local_rows == 0:
            router_logits = routed_input.new_empty((0, self.num_experts))
            latent_in = routed_input.new_empty((0, self.latent))
        elif self._can_use_packed_router_fc1_shared_up(moe, routed_input, shared_input):
            packed3 = moe.router_fc1_shared_up_packed
            assert packed3 is not None
            router_logits, latent_in, precomputed_sh_local = run_packed_router_fc1_shared_up(
                routed_input,
                packed3,
                contiguous_router=False,
                contiguous_latent=True,
                contiguous_shared_up=False,
                linear_fn=linear_bf16_or_ref,
            )
        elif hasattr(self, "_run_router_and_fc1_latent"):
            router_logits, latent_in = self._run_router_and_fc1_latent(moe, routed_input)
        else:
            router_logits = linear_bf16_or_ref(routed_input, moe.router, weight_t=moe.router_t)
            latent_in = linear_bf16_or_ref(routed_input, moe.fc1_latent, weight_t=moe.fc1_latent_t)
        pad_local = self._can_pad_router_to_12_local(moe, latent_in, dp_sizes)
        selected_experts, final_scales = self._route_dep_moe(
            moe, router_logits, latent_in, pad_to_12=pad_local
        )
        routed_latent = self._run_moe_routed(
            moe, latent_in, selected_experts, final_scales, dp_sizes
        )
        if local_rows == 0:
            return routed_input
        return self._run_moe_tail(
            moe,
            routed_latent,
            shared_input,
            shared_up_raw=precomputed_sh_local,
        )

    def _run_blocks(
        self,
        hidden: torch.Tensor,
        attn_metadata: AttentionMetadata,
        *,
        is_decode: bool,
        all_rank_num_tokens: Sequence[int] | None,
    ) -> torch.Tensor:
        """Execute DEP decoder blocks with SM103 push-A2A or SM103 CTX 2-stream overlap.

        Overlap modes:
          1. **SM103 decode/single-chunk push-A2A overlap** (``use_push_overlap=True``): forks
             collective-free MNNVL Push-A2A routed MoE onto ``_side_stream`` while ``main_stream``
             runs Attn/GDP + shared_expert.
          2. **SM103 MNNVL CTX 2-stream overlap** (``ctx_overlap_mode == "mnnvl_side"``,
             **default OFF ``"0"``** in ``SM103 default`` per KEF C11/C03/C08 ablation ``8795d5a8``;
             explicit opt-in via ``sm103_dep``): forks zero-NCCL
             SM103 MNNVL Direct-P2P A2A + MoE Group GEMM + ``fc2_latent`` onto dedicated
             ``_moe_stream`` while ``main_stream`` concurrently runs Mixer (GDP / Sparse MQA /
             Indexer) + ``mix_conn`` wide-res + ``shared_expert`` across all 36 shortcut-MoE
             blocks (works in eager CTX prefill without ``do_multi_stream()`` and safely handles
             asymmetric 0-token ADP ranks!).
          3. **NCCL-safe CTX 2-stream overlap** (``ctx_overlap_mode == "nccl_main"``): opt-in
             fallback when MNNVL prefill A2A is unavailable/disabled; keeps ALL NCCL collectives
             strictly on ``main_stream`` while forking rank-local collective-free Mixer +
             ``mix_conn`` + ``shared_expert`` onto ``_side_stream``.
          4. Otherwise delegates directly to ``Sm103BaseDecoder._run_blocks``.
        """
        rows = hidden.shape[0]
        fast_prep_on = sm103_dep_fast_step_prep_enabled()
        prep_cache = self._fast_step_prep_cache if fast_prep_on else None
        if self.attn_dp:
            dp_sizes = (
                prep_cache.resolve_dp_sizes(
                    all_rank_num_tokens,
                    rows,
                    tp_group_size=len(self._tp_group),
                    tp_rank=int(self.mapping.tp_rank),
                )
                if prep_cache is not None
                else self._dp_sizes(all_rank_num_tokens, rows)
            )
        else:
            dp_sizes = None
        views = self.layer_views
        first_moe_prefix = (
            getattr(self, "_first_moe_prefix", None)
            if getattr(self, "_first_moe_prefix", None) is not None
            else next((v.moe.prefix for v in views if v.moe is not None), None)
        )
        use_push_overlap = first_moe_prefix is not None and self._can_use_shortcut_overlap(
            first_moe_prefix, dp_sizes, rows, hidden.device
        )
        if not use_push_overlap:
            return super()._run_blocks(
                hidden,
                attn_metadata,
                is_decode=is_decode,
                all_rank_num_tokens=all_rank_num_tokens,
            )

        assert dp_sizes is not None
        assert self._shortcut_ready_ev is not None
        assert self._shortcut_done_ev is not None
        assert self._side_stream is not None

        if self._validate_step_contract:
            self.validate_attention_metadata(attn_metadata, rows)

        self._derive_first_step(attn_metadata, hidden.device)
        out_dtype = hidden.dtype
        num_blocks = len(views)
        assert self.readout_w is not None
        final_norm_w = self.w["final_norm"]

        main_stream = torch.cuda.current_stream(hidden.device)
        side_stream = self._side_stream
        ready_ev = self._shortcut_ready_ev
        done_ev = self._shortcut_done_ev
        capturing = torch.cuda.is_current_stream_capturing()
        if not capturing and self._wideres_v2_warmed_key is None:
            self._warmup_wideres_v2_kernels(hidden.device, decode_only=is_decode)

        if prep_cache is not None:
            step_args = prep_cache.prepare_attention_step_args(
                attn_metadata, decode=is_decode, n_rows=rows
            )
            if (
                is_decode
                and int(getattr(attn_metadata, "num_contexts", 0) or 0) == 0
                and prepare_sm103_gdp_step is _sm103_layer_views._DEFAULT_PREPARE_SM103_GDP_STEP
            ):
                gdp_step = prep_cache.prepare_pure_decode_gdp_step(
                    attn_metadata, rows, Sm103GdpStep
                )
            else:
                gdp_step = (
                    prepare_sm103_gdp_step(attn_metadata, rows)
                    if self._can_run_gdp_chunk_prefill_for_step(hidden)
                    else prepare_sm103_gdp_step(attn_metadata, rows, allow_midchunk_plan=False)
                )
        else:
            step_args = attention_step_args(attn_metadata, decode=is_decode, n_rows=rows)
            gdp_step = (
                prepare_sm103_gdp_step(attn_metadata, rows)
                if self._can_run_gdp_chunk_prefill_for_step(hidden)
                else prepare_sm103_gdp_step(attn_metadata, rows, allow_midchunk_plan=False)
            )
        ctx_step_cache = (
            None
            if is_decode
            else prepare_sm103_ctx_step_cache(attn_metadata, rows, step_args, hidden.device)
        )
        indexer_step_plan = self._prepare_indexer_step_plan(
            attn_metadata, rows, step_args, hidden.device
        )
        mqa_step_plan = self._prepare_sparse_mqa_step_plan(
            attn_metadata, rows, step_args, hidden.device
        )
        if ctx_step_cache is not None:
            requests, max_kv_len = ctx_step_cache.req_ids_i32, ctx_step_cache.max_kv_len
        elif mqa_step_plan is not None:
            num_seqs = int(getattr(attn_metadata, "num_seqs", 0) or 0)
            kv_host = getattr(attn_metadata, "kv_lens_runtime", None)
            max_kv_len = (
                fast_max_kv_len_host(kv_host, num_seqs, rows)
                if fast_prep_on
                else (
                    int(kv_host[:num_seqs].max().item())
                    if kv_host is not None and num_seqs > 0
                    else rows
                )
            )
            requests = mqa_step_plan.req_ids
        else:
            requests, max_kv_len = self._prepare_attention_requests(
                attn_metadata, rows, hidden.device
            )
        last_topk_indices: torch.Tensor | None = None

        if num_blocks == 0:
            streams = hidden.float().unsqueeze(1).expand(-1, self.streams, -1).contiguous()
            out_final, _ = fused_wide_read_rmsnorm(
                streams, self.readout_w, final_norm_w, self.eps, out_dtype=out_dtype
            )
            return out_final

        # Block 0 entry: fuse streams init + block 0 read + RMSNorm (+ MXFP8 quant when active).
        r0, n0, sr0, sn0, raw0 = self._block_entry_spec(views[0])
        streams, x_norm, x_raw, shortcut_input = self._wide_init_entry(
            hidden,
            r0,
            n0,
            short_read_w=sr0,
            short_norm_w=sn0,
            return_raw=raw0,
        )

        final_out: torch.Tensor | None = None
        for idx, layer in enumerate(views):
            kind = layer.kind
            is_last = idx + 1 == num_blocks
            if is_last:
                next_r, next_n, next_sr, next_sn, next_raw = (
                    self.readout_w,
                    final_norm_w,
                    None,
                    None,
                    False,
                )
            else:
                next_r, next_n, next_sr, next_sn, next_raw = self._block_entry_spec(views[idx + 1])

            if kind == BlockKind.GDP:
                assert layer.res_conn is not None and layer.gdp is not None
                update = self._run_gdp_view(
                    layer.index,
                    layer.gdp,
                    x_norm,
                    gdp_step,
                    attn_metadata,
                )
                streams, x_norm, x_raw, shortcut_input = self._wide_write_read_entry(
                    streams,
                    update,
                    layer.res_conn.write_w,
                    layer.res_conn.retain_w,
                    next_r,
                    next_n,
                    short_read_w=next_sr,
                    short_norm_w=next_sn,
                    return_raw=next_raw,
                    write_streams=not is_last,
                )
                if is_last:
                    final_out = x_norm
            elif kind == BlockKind.MLP:
                assert layer.res_conn is not None
                assert layer.mlp_up is not None and layer.mlp_down is not None
                up_raw = linear_bf16_or_ref(
                    x_norm,
                    layer.mlp_up,
                    weight_t=layer.mlp_up_t,
                )
                up = (
                    dep_fused_clamped_relu2(up_raw, clamp_value=self.activation_clamp_value)
                    if dep_decode_fusions_enabled()
                    else clamped_relu2(up_raw, clamp_value=self.activation_clamp_value)
                )
                update = self._reduce_mixer(
                    linear_bf16_or_ref(
                        up,
                        layer.mlp_down,
                        weight_t=layer.mlp_down_t,
                    )
                )
                streams, x_norm, x_raw, shortcut_input = self._wide_write_read_entry(
                    streams,
                    update,
                    layer.res_conn.write_w,
                    layer.res_conn.retain_w,
                    next_r,
                    next_n,
                    short_read_w=next_sr,
                    short_norm_w=next_sn,
                    return_raw=next_raw,
                    write_streams=not is_last,
                )
                if is_last:
                    final_out = x_norm
            elif kind in (BlockKind.ATTN_MOE, BlockKind.GDP_MOE):
                assert layer.mix_conn is not None and layer.moe_conn is not None
                assert layer.moe is not None
                assert shortcut_input is not None
                moe = layer.moe

                # Position-1 shortcut independence: shortcut_input is materialized from pre-mixer
                # streams (100% data-independent of parallel Attn/GDP + mix_conn + shared_expert!):
                #   - SM103 MNNVL CTX mode (ctx_overlap_mode == "mnnvl_side"): zero-NCCL
                #     MNNVL A2A + MoE Group GEMM + fc2_latent on _moe_stream; Mixer + Shared on
                #     main_stream (uncapped 152 CTAs by default per live GB300 validation).
                #   - Opt-in NCCL-safe CTX mode (ctx_overlap_mode == "nccl_main"): rank-local
                #     Mixer+Shared (zero NCCL) on _side_stream; routed MoE (NCCL AG/RS + W4A8 MoE)
                #     on main_stream.
                #   - SM103 decode push-A2A mode: zero-NCCL Push-A2A routed MoE on _side_stream;
                #     Mixer+Shared on main_stream (DECODE_QKV_IDX_OVERLAP gated OFF inside DEP
                #     SM103 per live GB300 validation!).
                # NOTE (SM103): CTX_SCRATCH_ARENA defaults OFF ('0'); when opted in, ONLY
                # zero-copy MNNVL ReduceScatter uses arena_routed_latent (linear_bf16_or_ref NEVER
                # receives out=arena so cublas_mm + out.copy_ D2D copies can never recur).
                ready_ev.record(main_stream)
                assert side_stream is not None
                if not capturing:
                    _record_stream_safe(shortcut_input, side_stream)
                with torch.cuda.stream(side_stream):
                    side_stream.wait_event(ready_ev)
                    try:
                        routed_out = self._run_routed_branch_push_a2a(
                            moe, shortcut_input, dp_sizes, on_side_stream=True
                        )
                    finally:
                        done_ev.record(side_stream)

                try:
                    if kind == BlockKind.ATTN_MOE:
                        assert layer.attn is not None and x_raw is not None
                        shared_idx = last_topk_indices if layer.attn.shares_previous_index else None
                        mix_out, last_topk_indices = self._run_attention_view(
                            layer.index,
                            layer.attn,
                            x_norm,
                            x_raw,
                            step_args,
                            attn_metadata,
                            requests=requests,
                            max_kv_len=max_kv_len,
                            shared_topk_indices=shared_idx,
                            indexer_step_plan=indexer_step_plan,
                            mqa_step_plan=mqa_step_plan,
                            ctx_step_cache=ctx_step_cache,
                            allow_qkv_idx_overlap=False,
                        )
                    else:
                        assert layer.gdp is not None
                        mix_out = self._run_gdp_view(
                            layer.index,
                            layer.gdp,
                            x_norm,
                            gdp_step,
                            attn_metadata,
                        )
                    streams, shared_input, _, _ = self._wide_write_read_entry(
                        streams,
                        mix_out,
                        layer.mix_conn.write_w,
                        layer.mix_conn.retain_w,
                        layer.moe_conn.read_w,
                        moe.pre_moe_norm,
                    )
                    shared_out = self._run_shared_branch(moe, shared_input)
                finally:
                    main_stream.wait_event(done_ev)

                if not capturing:
                    _record_stream_safe(routed_out, main_stream)

                streams, x_norm, x_raw, shortcut_input = fused_wide_write_and_read_rmsnorm_2add(
                    streams,
                    routed_out,
                    shared_out,
                    layer.moe_conn.write_w,
                    layer.moe_conn.retain_w,
                    next_r,
                    next_n,
                    self.eps,
                    short_read_w=next_sr,
                    short_norm_w=next_sn,
                    return_raw=next_raw,
                    write_streams=not is_last,
                )
                if is_last:
                    final_out = x_norm
            else:
                raise ValueError(f"Unsupported block kind {kind!r} at block {layer.index}.")

        assert final_out is not None
        return final_out


class Sm103DepMTPEagleWorker(Sm103MTPEagleWorker):
    """DEP-specialized MTP Eagle worker adding SM103 ADP vocab-parallel FP32 LM head.

    Owned strictly inside ``mxfp4__sm_103__dep/`` (zero edits to ``eagle3.py``). Routes:
      - 3x greedy MTP draft steps (``padded <= 192``) via :class:`Ml5AdpDraftHead` (ADP gather ->
        zero-copy shard FP32 ``torch.mm`` -> 16 B/row argmax return, zero full logits materialized).
      - Target verify greedy steps (``padded <= 256``, group-synchronized greedy) via ADP gather ->
        shard FP32 ``torch.mm`` -> 16 B/row argmax return. Precomputed tokens are staged privately
        on the worker while ``target_logits`` returns a genuine 2D ``(rows, 0)`` float32
        ``torch.Tensor`` placeholder compatible with ``make_weak_ref`` and idle ADP slicing.
      - Target verify full-FP32 steps ONLY when ``padded <= 128`` (DEP4) / ``padded <= 96`` (DEP8)
        via ADP gather -> shard FP32 ``torch.mm`` -> raw FP32 return; above the ridge, falls back
        to local replicated ``torch.mm(..., out_dtype=torch.float32)``.
    """

    def __init__(
        self,
        spec_config: Any,
        model_config: Any = None,
        use_separate_draft_kv_cache: bool = False,
        *,
        mapping: Any = None,
        key_exchange: Any = None,
        spec_decode_fast_paths: bool = False,
    ) -> None:
        super().__init__(
            spec_config,
            model_config=model_config,
            use_separate_draft_kv_cache=use_separate_draft_kv_cache,
            mapping=mapping,
            key_exchange=key_exchange,
            spec_decode_fast_paths=spec_decode_fast_paths,
        )
        self._adp_head_workspace: Ml5AdpExchangeWorkspace | None = None
        self._adp_draft_head: Ml5AdpDraftHead | None = None
        self._adp_head_reserved: bool = False
        self._pending_target_tokens: torch.Tensor | None = None
        self._pending_target_placeholder: torch.Tensor | None = None
        # SM103: pre-zeroed int64 keys workspace for fused BF16 target verify shard argmax
        # (``bf16_head_argmax_keys`` on ``[W * padded, V // W]``).
        self._adp_verify_bf16_keys: torch.Tensor | None = None
        self._retired_adp_verify_keys: list[torch.Tensor] = []

    @property
    def samples_from_vocab_shards(self) -> bool:
        """Whether DEP ADP target verify samples greedy tokens from vocabulary shards.

        Advertising this enables ``sync_group_all_greedy_sample`` in ``DecoderRunner`` so
        ``spec_metadata.group_all_greedy_sample`` is synchronized across ADP ranks before
        graph-key selection (preventing mixed-rank draft/verify deadlocks and unlocking
        ``MODE_SHARD_ARGMAX`` on live DEP4/DEP8).
        """
        mapping = self.mapping
        if (
            not dep_adp_head_enabled()
            or mapping is None
            or not getattr(mapping, "enable_attention_dp", False)
            or getattr(mapping, "tp_size", 1) <= 1
            or getattr(mapping, "enable_lm_head_tp_in_adp", False)
            or mapping.has_pp()
            or getattr(mapping, "cp_size", 1) != 1
        ):
            return False
        return (self._adp_head_workspace or get_adp_head_workspace(mapping)) is not None

    def _adp_head_eligible(self, lm_head: Any) -> bool:
        mapping = self.mapping
        weight = getattr(lm_head, "weight", None)
        return (
            dep_adp_head_enabled()
            and mapping is not None
            and getattr(mapping, "enable_attention_dp", False)
            and getattr(mapping, "tp_size", 1) > 1
            and not getattr(mapping, "enable_lm_head_tp_in_adp", False)
            and not mapping.has_pp()
            and getattr(mapping, "cp_size", 1) == 1
            and weight is not None
            and weight.ndim == 2
        )

    def _ensure_adp_verify_bf16_keys(
        self, total_rows: int, device: torch.device | None
    ) -> torch.Tensor | None:
        if device is None or (device.type == "cuda" and not torch.cuda.is_available()):
            return None
        buf = getattr(self, "_adp_verify_bf16_keys", None)
        if buf is None or buf.device != device or buf.numel() < total_rows:
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                return None
            prev = buf.numel() if (buf is not None and buf.device == device) else 0
            cap = max(total_rows, prev * 2, 512)
            retired = getattr(self, "_retired_adp_verify_keys", None)
            if retired is None:
                retired = []
                self._retired_adp_verify_keys = retired
            if buf is not None:
                retired.append(buf)
            buf = torch.zeros((cap,), dtype=torch.int64, device=device)
            self._adp_verify_bf16_keys = buf
        return buf

    def ensure_adp_head_workspace(self, lm_head: Any) -> Ml5AdpExchangeWorkspace | None:
        """Collectively reserve the MNNVL ADP LM-head workspace once weights are loaded on CUDA."""
        if not self._adp_head_eligible(lm_head):
            return None
        weight = lm_head.weight
        hidden = int(weight.shape[1])
        vocab = int(weight.shape[0])
        if self._adp_head_workspace is not None:
            self._bind_adp_draft_head(lm_head, self._adp_head_workspace)
            return self._adp_head_workspace
        existing = get_adp_head_workspace(self.mapping)
        if existing is not None and (existing.hidden, existing.vocab) == (hidden, vocab):
            self._adp_head_workspace = existing
            self._bind_adp_draft_head(lm_head, existing)
            return existing
        if not weight.is_cuda or self._adp_head_reserved:
            return None
        self._adp_head_reserved = True
        if adp_exchange_supported(self.mapping, hidden=hidden, vocab=vocab):
            ws = reserve_adp_head_workspace(
                self.mapping,
                max_rows=_ADP_HEAD_DEFAULT_MAX_ROWS,
                hidden=hidden,
                vocab=vocab,
            )
            self._adp_head_workspace = ws
            self._bind_adp_draft_head(lm_head, ws)
            return ws
        return None

    def _bind_adp_draft_head(
        self,
        lm_head: Any,
        workspace: Ml5AdpExchangeWorkspace | None,
    ) -> None:
        if self._adp_draft_head is None:
            self._adp_draft_head = Ml5AdpDraftHead(lm_head, self.mapping, workspace)
        else:
            self._adp_draft_head.set_workspace(workspace)
        self._adp_draft_head.prepare_mxfp8_shard(lm_head)
        weight = getattr(lm_head, "weight", None)
        if (
            workspace is not None
            and weight is not None
            and weight.is_cuda
            and torch.cuda.is_available()
            and not torch.cuda.is_current_stream_capturing()
        ):
            self._ensure_adp_verify_bf16_keys(
                int(workspace.world) * int(workspace.max_rows), weight.device
            )
        if self.draft_head is None or isinstance(self.draft_head, Ml5AdpDraftHead):
            self.draft_head = self._adp_draft_head

    def prewarm_fused_heads(
        self,
        lm_head: Any,
        max_rows: int,
        max_requests: int | None = None,
    ) -> int:
        """Pre-compile DEP Blackwell ``bf16_head_argmax_keys`` buckets for ADP target verify."""
        compiled = 0
        from ..sm103_common.logits import (
            sm103_fused_target_argmax_enabled,
            sm103_fused_target_argmax_min_rows,
        )

        if not sm103_fused_target_argmax_enabled() or max_rows <= 0:
            return compiled
        ws = self._adp_head_workspace or get_adp_head_workspace(self.mapping)
        weight = getattr(lm_head, "weight", None)
        if (
            ws is None
            or weight is None
            or not weight.is_cuda
            or weight.dtype != torch.bfloat16
            or not torch.cuda.is_available()
            or torch.cuda.is_current_stream_capturing()
        ):
            return compiled
        world = int(ws.world)
        rank = int(ws.rank)
        vocab = int(weight.shape[0])
        hidden = int(weight.shape[1])
        if vocab % world != 0:
            return compiled
        local_vocab = vocab // world
        col_base = rank * local_vocab
        shard_weight = weight[col_base : col_base + local_vocab]
        max_total = world * min(int(max_rows), int(ws.max_rows))
        if max_total < sm103_fused_target_argmax_min_rows() or max_total <= 0:
            return compiled
        try:
            from tensorrt_llm._torch.kernels.blackwell.argmax_epilogue import (
                bf16_argmax_bucket_rows,
                bf16_head_argmax_keys,
                is_bf16_argmax_ready,
                supports_blackwell_fused_argmax,
            )
        except Exception:
            return compiled
        if not supports_blackwell_fused_argmax(weight.device):
            return compiled
        keys = self._ensure_adp_verify_bf16_keys(max_total, weight.device)
        if keys is None:
            return compiled
        with torch.cuda.device(weight.device):
            for rep_m in bf16_argmax_bucket_rows(max_total, local_vocab):
                if is_bf16_argmax_ready(rep_m, local_vocab, weight.device):
                    continue
                x_zero = torch.zeros((rep_m, hidden), dtype=torch.bfloat16, device=weight.device)
                bf16_head_argmax_keys(
                    x_zero,
                    shard_weight,
                    keys,
                    valid_n=local_vocab,
                    vocab_offset=col_base,
                )
                keys[:rep_m].zero_()
                compiled += 1
        return compiled

    @staticmethod
    def _verify_rows_per_rank(
        spec_metadata: Any,
        attn_metadata: Any,
        mapping: Any,
        local_rows: int,
    ) -> list[int] | None:
        """Resolve per-rank gathered verify row counts iff provably group-identical across ADP ranks.

        Strict collective-entry invariant (mirrors ``kimi_k31`` DEP ADP head):
        every rank MUST independently reach the exact same True/False decision using only
        group-allgathered fields:
          1. Not ragged verify (``not spec_metadata.is_ragged_verify``).
          2. Pure generation across ALL ranks (``all_rank_num_gens == all_rank_num_seqs``).
          3. Uniform ``runtime_draft_len`` across ALL ranks
             (``all_rank_draft_lens == [draft_len] * world``).
          4. Exact token-count agreement across ALL ranks
             (``all_rank_num_tokens == [g * (draft_len + 1) for g in all_rank_num_gens]``).
        No unsafe ``all_rank_num_tokens`` fallback is permitted: mixed context/gen or
        mismatched draft-len steps fail closed uniformly on every rank.
        """
        world = int(getattr(mapping, "tp_size", 1))
        rank = int(getattr(mapping, "tp_rank", 0))
        if world <= 1 or not (0 <= rank < world):
            return None
        if getattr(spec_metadata, "is_ragged_verify", False):
            return None

        raw_seqs = getattr(spec_metadata, "all_rank_num_seqs", None)
        raw_gens = getattr(spec_metadata, "all_rank_num_gens", None)
        raw_dlens = getattr(spec_metadata, "all_rank_draft_lens", None)
        raw_toks = getattr(spec_metadata, "all_rank_num_tokens", None)
        if raw_toks is None and attn_metadata is not None:
            raw_toks = getattr(attn_metadata, "all_rank_num_tokens", None)
        if raw_seqs is None or raw_gens is None or raw_dlens is None or raw_toks is None:
            return None
        if (
            len(raw_seqs) != world
            or len(raw_gens) != world
            or len(raw_dlens) != world
            or len(raw_toks) != world
        ):
            return None

        seqs = [int(s) for s in raw_seqs]
        gens = [int(g) for g in raw_gens]
        dlens = [int(d) for d in raw_dlens]
        toks = [int(t) for t in raw_toks]
        draft_len = int(getattr(spec_metadata, "runtime_draft_len", 0) or 0)
        if draft_len < 0 or gens != seqs or dlens != [draft_len] * world:
            return None
        counts = [g * (draft_len + 1) for g in gens]
        if any(c < 0 for c in counts) or toks != counts:
            return None
        if counts[rank] != int(local_rows):
            return None
        return counts

    def _clear_pending_target_tokens(self) -> None:
        self._pending_target_tokens = None
        self._pending_target_placeholder = None

    def target_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head: Any,
        logits_processor: Any,
        attn_metadata: Any,
        spec_metadata: Any,
        draft_model: Any,
    ) -> torch.Tensor:
        """Compute DEP target verify logits (or stage precomputed greedy tokens + empty Tensor)."""
        del draft_model
        self._clear_pending_target_tokens()
        weight = getattr(lm_head, "weight", None)
        if (
            spec_metadata is not None
            and self._adp_head_eligible(lm_head)
            and weight is not None
            and hidden_states.is_cuda
            and weight.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
        ):
            ws = self._adp_head_workspace or get_adp_head_workspace(self.mapping)
            rows_per_rank = self._verify_rows_per_rank(
                spec_metadata, attn_metadata, self.mapping, int(hidden_states.shape[0])
            )
            if ws is not None and rows_per_rank is not None:
                world = int(self.mapping.tp_size)
                padded = max(rows_per_rank)
                hidden_dim = int(weight.shape[1])
                vocab = int(weight.shape[0])
                has_penalties = bool(getattr(spec_metadata, "enable_penalty", False))
                has_guided = self.guided_decoder is not None
                # Target verify greedy argmax requires strictly group-identical conditions across
                # all ADP ranks:
                #   - group_all_greedy_sample is True (synced via sync_group_all_greedy_sample,
                #     which already excludes logprob requests via one_model_sampling_mode /
                #     _scan_one_model_sampling).
                #   - NEVER branch on rank-local has_logprob_request; instead guard on group-identical
                #     (request_logprob_divisors is None or not can_hold_logprob_request).
                group_greedy = getattr(spec_metadata, "group_all_greedy_sample", None) is True
                logprob_divisors = getattr(spec_metadata, "request_logprob_divisors", None)
                can_hold_logprob = bool(getattr(spec_metadata, "can_hold_logprob_request", False))
                logprob_safe = (logprob_divisors is None) or (not can_hold_logprob)
                has_watermark = bool(getattr(spec_metadata, "watermark_ready", False))
                can_verify_argmax = (
                    group_greedy
                    and logprob_safe
                    and not has_watermark
                    and self._verifies_target_by_argmax()
                    and ws.serves_argmax(padded, hidden_dim, vocab)
                )
                mode = select_adp_head_mode(
                    stage="verify",
                    world=world,
                    padded=padded,
                    hidden=hidden_dim,
                    vocab=vocab,
                    is_greedy=group_greedy,
                    group_greedy_safe=can_verify_argmax,
                    has_penalties=has_penalties,
                    has_guided_decoder=has_guided,
                    has_workspace=True,
                )
                if mode == _MODE_SHARD_ARGMAX:
                    verify_keys = self._ensure_adp_verify_bf16_keys(
                        world * padded, getattr(hidden_states, "device", None)
                    )
                    tokens = adp_vocab_argmax_tokens(
                        hidden_states,
                        weight,
                        self.mapping,
                        rows_per_rank,
                        stage="verify",
                        group_greedy_safe=True,
                        has_penalties=has_penalties,
                        has_guided_decoder=has_guided,
                        workspace=ws,
                        fused_bf16_keys=verify_keys,
                    )
                    # Return a genuine 2D float32 Tensor placeholder of shape (rows, 0) so
                    # outputs['logits'] is ALWAYS a torch.Tensor (passes CUDAGraphRunner
                    # make_weak_ref() and DecoderRunner._restore_attention_dp_semantic_outputs
                    # outputs['logits'][:0] cleanly).
                    placeholder = tokens.new_empty((int(tokens.shape[0]), 0), dtype=torch.float32)
                    self._pending_target_tokens = tokens
                    self._pending_target_placeholder = placeholder
                    return placeholder
                if mode == _MODE_SHARD_FP32 and ws.serves_fp32_return(padded, hidden_dim, vocab):
                    return adp_vocab_fp32_logits(
                        hidden_states,
                        weight,
                        self.mapping,
                        rows_per_rank,
                        has_guided_decoder=has_guided,
                        workspace=ws,
                    )
        # Replicated greedy verify fallback (e.g. padded > 256 or non-MNNVL): bypass [rows, V] FP32
        # logits via ``bf16_head_argmax`` when eligible and no logprob/penalty/guided/watermark active.
        if (
            spec_metadata is not None
            and weight is not None
            and hidden_states.ndim == 2
            and weight.ndim == 2
            and hidden_states.shape[0] > 0
            and hidden_states.is_cuda
            and weight.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and bool(getattr(spec_metadata, "is_all_greedy_sample", False))
            and not bool(getattr(spec_metadata, "enable_penalty", False))
            and not bool(getattr(spec_metadata, "has_logprob_request", False))
            and not bool(getattr(spec_metadata, "watermark_ready", False))
            and not bool(getattr(spec_metadata, "_requires_all_context_logits", False))
            and self.guided_decoder is None
            and self._verifies_target_by_argmax()
        ):
            from ..sm103_common.logits import (
                sm103_fused_target_argmax_enabled,
                sm103_fused_target_argmax_min_rows,
            )

            rows = int(hidden_states.shape[0])
            if sm103_fused_target_argmax_enabled() and rows >= sm103_fused_target_argmax_min_rows():
                vocab = int(weight.shape[0])
                hidden_dim = int(weight.shape[1])
                try:
                    from tensorrt_llm._torch.kernels.blackwell.argmax_epilogue import (
                        bf16_head_argmax,
                        is_bf16_argmax_ready,
                        supports_bf16_argmax_head,
                    )

                    capturing = torch.cuda.is_current_stream_capturing()
                    keys = self._ensure_adp_verify_bf16_keys(
                        rows, getattr(hidden_states, "device", None)
                    )
                    if (
                        keys is not None
                        and supports_bf16_argmax_head(
                            rows, vocab, hidden_dim, hidden_states, weight, vocab_offset=0
                        )
                        and (
                            not capturing or is_bf16_argmax_ready(rows, vocab, hidden_states.device)
                        )
                    ):
                        tokens = bf16_head_argmax(
                            hidden_states, weight, valid_n=vocab, vocab_offset=0, keys=keys
                        ).to(torch.int32)
                        placeholder = tokens.new_empty(
                            (int(tokens.shape[0]), 0), dtype=torch.float32
                        )
                        self._pending_target_tokens = tokens
                        self._pending_target_placeholder = placeholder
                        return placeholder
                except Exception:
                    pass
        return logits_processor(hidden_states, lm_head, attn_metadata, True)

    def _sample_tokens_for_batch(
        self,
        logits: Any,
        spec_metadata: Any,
        num_contexts: int,
        batch_size: int,
    ) -> torch.Tensor:
        if (
            self._pending_target_tokens is not None
            and self._pending_target_placeholder is not None
            and logits is self._pending_target_placeholder
        ):
            tokens = self._pending_target_tokens
            self._clear_pending_target_tokens()
            return tokens
        return super()._sample_tokens_for_batch(logits, spec_metadata, num_contexts, batch_size)

    def prepare_managed_draft_cache(
        self,
        draft_model: Any,
        spec_metadata: Any,
        attn_metadata: Any,
        resource_manager: Any,
    ) -> None:
        """Before eager execution, capture, or graph replay: publish target step real_rows."""
        core = getattr(draft_model, "core", None)
        fused = getattr(core, "_ep_moe_fused", None)
        if fused is not None and spec_metadata is not None and attn_metadata is not None:
            num_tokens = int(getattr(attn_metadata, "num_tokens", 0) or 0)
            num_generations = int(getattr(attn_metadata, "num_generations", 0) or 0)
            num_ctx_tokens = int(getattr(attn_metadata, "num_ctx_tokens", 0) or 0)
            request_ids = getattr(spec_metadata, "request_ids", None)
            max_draft_len = int(getattr(spec_metadata, "max_draft_len", 0) or 0)
            dummy_floor = _CUDA_GRAPH_DUMMY_REQUEST_ID - 2 * (max_draft_len + 1)
            fused.publish_real_rows(
                num_tokens,
                num_generations,
                num_ctx_tokens,
                request_ids,
                dummy_floor,
            )
            core._step_real_rows = fused.real_rows_word
            core._real_rows_published = True
        super().prepare_managed_draft_cache(
            draft_model, spec_metadata, attn_metadata, resource_manager
        )

    def _forward_impl(
        self,
        input_ids: Any,
        position_ids: Any,
        hidden_states: Any,
        logits: Any,
        attn_metadata: Any,
        spec_metadata: Any,
        draft_model: Any,
        resource_manager: Any = None,
    ) -> Any:
        draft_rows = getattr(spec_metadata, "subseq_all_rank_num_tokens", None)
        if draft_rows is None:
            draft_rows = getattr(spec_metadata, "all_rank_num_seqs", None)
        # Guard against mixed-rank greedy/sampling deadlock in Eagle3OneModelWorker draft loop
        # (eagle3.py:1130-1153): when use_rejection_sampling=True, every rank only agrees on
        # wants_advanced_draft_sampling when group_all_greedy_sample was synchronized across ADP.
        use_rejection = bool(
            getattr(spec_metadata, "use_rejection_sampling", False)
            or getattr(getattr(self, "spec_config", None), "use_rejection_sampling", False)
        )
        group_greedy_synced = getattr(spec_metadata, "group_all_greedy_sample", None) is not None
        # Also verify uniform draft_len across ranks so no rank takes skip_drafting while peers draft.
        world = int(getattr(self.mapping, "tp_size", 1)) if self.mapping is not None else 1
        raw_dlens = getattr(spec_metadata, "all_rank_draft_lens", None)
        draft_len = int(getattr(spec_metadata, "runtime_draft_len", 0) or 0)
        dlens_uniform = raw_dlens is None or (
            len(raw_dlens) == world and [int(d) for d in raw_dlens] == [draft_len] * world
        )
        draft_group_safe = (not use_rejection or group_greedy_synced) and dlens_uniform
        if self._adp_draft_head is not None:
            self._adp_draft_head.set_step_rows_per_rank(draft_rows, group_safe=draft_group_safe)
        # MTP draft steps run on B (1 token/req) rather than verify (4 tokens/req); disable the
        # target-verify real_rows word during draft_model execution so draft tokens are never
        # capped by the verify token count, then restore afterward.
        core = getattr(draft_model, "core", None)
        prev_real_rows = getattr(core, "_step_real_rows", None) if core is not None else None
        if core is not None:
            core._step_real_rows = None
        try:
            return super()._forward_impl(
                input_ids,
                position_ids,
                hidden_states,
                logits,
                attn_metadata,
                spec_metadata,
                draft_model,
                resource_manager=resource_manager,
            )
        finally:
            self._clear_pending_target_tokens()
            if core is not None:
                core._step_real_rows = prev_real_rows
            if self._adp_draft_head is not None:
                self._adp_draft_head.set_step_rows_per_rank(None)


class Mistral5FlashMxfp4Sm103DepForCausalLM(Sm103BaseForCausalLM):
    """Dedicated GB300 / SM103 attention-DP + EP (DEP) CausalLM target for Mistral 5 Flash."""

    decoder_cls = Mistral5FlashSm103DepDecoder
    spec_worker_cls = Sm103DepMTPEagleWorker
    step_targets = (PrefillTarget, DecodeTarget)
    weight_loader = staticmethod(_load_dep_weights)
    moe_impls_honored: frozenset[str] = frozenset()
    draft_moe_impls_honored: frozenset[str] = frozenset()

    @property
    def samples_from_vocab_shards(self) -> bool:
        """Advertise DEP ADP vocab-sharded target argmax so DecoderRunner syncs group greedy."""
        worker = getattr(self, "spec_worker", None)
        if isinstance(worker, Sm103DepMTPEagleWorker):
            return worker.samples_from_vocab_shards
        return False

    @classmethod
    def get_preferred_transceiver_runtime(cls, pretrained_config: Any = None) -> Literal["PYTHON"]:
        """Require the Python NIXL transceiver for hybrid KV + GDP disaggregated serving."""
        del pretrained_config
        return "PYTHON"

    def prewarm_decode_kernels(self, max_num_tokens: int, verify_batches: bool) -> int:
        """Eager pre-capture warmup for SM103 DEP heads, low-M BF16 GEMMs, and decode Wide-Res v2."""
        compiled = super().prewarm_decode_kernels(max_num_tokens, verify_batches)
        if torch.cuda.is_available() and not torch.cuda.is_current_stream_capturing():
            dev = self.model.w["embed"].device
            if dev.type == "cuda":
                compiled += int(self.model._warmup_low_m_bf16_gemms(dev))
                compiled += int(self.model._warmup_wideres_v2_kernels(dev, decode_only=True))
        return compiled

    def post_load_weights(self) -> None:
        super().post_load_weights()
        if isinstance(self.spec_worker, Sm103DepMTPEagleWorker):
            self.spec_worker.ensure_adp_head_workspace(self.lm_head)
            if torch.cuda.is_available() and not torch.cuda.is_current_stream_capturing():
                self._prewarm_mxfp8_and_fused_heads()

    def cache_derived_state(self) -> None:
        super().cache_derived_state()
        if self.model._ep_moe_fused is not None and self.model._derived_device is not None:
            self.model._ep_moe_fused.ensure_workspace(self.model._derived_device)
        if self.model._prefill_mnnvl_a2a is not None and self.model._derived_device is not None:
            self.model._prefill_mnnvl_a2a.ensure_workspace(self.model._derived_device)
        if isinstance(self.spec_worker, Sm103DepMTPEagleWorker):
            self.spec_worker.ensure_adp_head_workspace(self.lm_head)

    def load_weights(self, weights: Mapping[str, Any], *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        self.weight_loader(self, weights)

    def load_checkpoint(self, checkpoint_dir: str) -> None:
        _load_dep_checkpoint(self, checkpoint_dir)

    def forward(
        self,
        attn_metadata: Any,
        input_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        return_context_logits: bool = False,
        spec_metadata: Any = None,
        lora_params: Any = None,
        raw_input_ids: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Any:
        core = self.model
        capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        # Scope core._step_real_rows strictly to steps where prepare_managed_draft_cache ran.
        # If this step did not publish real_rows (e.g. non-MTP / Disagg CTX / direct call),
        # clear any stale pointer before running the decoder. During CUDA-graph capture with
        # spec_metadata present, bind fused.real_rows_word even if an eager warmup pass inside
        # capture(skip_capture_warmup=False) just cleared it, because DecoderRunner always calls
        # prepare_managed_draft_cache() before every graph replay.
        if capturing:
            if core._step_real_rows is None and spec_metadata is not None:
                fused = getattr(core, "_ep_moe_fused", None)
                if fused is not None and fused.real_rows_word is not None:
                    core._step_real_rows = fused.real_rows_word
        elif not core._real_rows_published:
            core._step_real_rows = None
        try:
            if self.spec_worker is None or not isinstance(self.spec_worker, Sm103DepMTPEagleWorker):
                return super().forward(
                    attn_metadata=attn_metadata,
                    input_ids=input_ids,
                    position_ids=position_ids,
                    inputs_embeds=inputs_embeds,
                    return_context_logits=return_context_logits,
                    spec_metadata=spec_metadata,
                    lora_params=lora_params,
                    raw_input_ids=raw_input_ids,
                    **kwargs,
                )
            if spec_metadata is None:
                raise ValueError("MTP requires speculative decoding metadata.")
            hidden = self.model(
                attn_metadata=attn_metadata,
                input_ids=input_ids,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                **kwargs,
            )
            gathered_hidden = self._gather_verify_hidden(hidden, attn_metadata, spec_metadata)
            logits = self.spec_worker.target_logits(
                gathered_hidden,
                self.lm_head,
                self.logits_processor,
                attn_metadata,
                spec_metadata,
                self.draft_model,
            )
            return self.spec_worker(
                input_ids=input_ids if input_ids is not None else raw_input_ids,
                position_ids=position_ids,
                hidden_states=hidden,
                logits=logits,
                attn_metadata=attn_metadata,
                spec_metadata=spec_metadata,
                draft_model=self.draft_model,
                resource_manager=kwargs.get("resource_manager"),
            )
        finally:
            if not capturing:
                core._real_rows_published = False
                core._step_real_rows = None


# Backward-compatible alias matching the SM103 spec naming.
Mistral5FlashSm103DepForCausalLM = Mistral5FlashMxfp4Sm103DepForCausalLM
