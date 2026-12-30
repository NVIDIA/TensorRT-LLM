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
"""Dedicated GB300 / SM103 attention-TP (TEP/TP) Modeling V2 target for Mistral 5 Flash."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import torch

from tensorrt_llm._torch.modeling_v2._features import PrefillCudaGraph
from tensorrt_llm._torch.modeling_v2.catalog.comm.allreduce import allreduce, allreduce_group_args
from tensorrt_llm._torch.modules.multi_stream_utils import do_multi_stream
from tensorrt_llm.functional import AllReduceFusionOp, AllReduceStrategy

from ..attention_metadata import attention_step_args
from ..sm103_common import layer_views as _sm103_layer_views
from ..sm103_common.kernels.attention import Sm103IndexerStepPlan, Sm103SparseMqaStepPlan
from ..sm103_common.kernels.moe.moe_finalize import (
    tep_fused_moe_tail_push_enabled,
    warmup_moe_finalize_lamport_tail_push,
)
from ..sm103_common.layer_views import (
    AttentionLayerView,
    BlockKind,
    GdpLayerView,
    LayerView,
    MoeLayerView,
    Sm103BaseDecoder,
    Sm103BaseForCausalLM,
    Sm103GdpStep,
    _record_stream_safe,
    clamped_relu2,
    linear_bf16_or_ref,
    sigmoid_logit_bias_routing,
)
from ..sm103_common.ops.dense_gemm import run_packed_router_fc1_shared_up
from .kernels.comm import (
    FUSED_ONE_SHOT_MAX_ROWS,  # noqa: F401
    build_lamport_tail_push_spec,
    fused_one_shot_max_rows,
    lamport_fused_enabled,
    ml5_lamport_push_mm,
    prescale_ml5_lamport_workspace,
    run_lamport_tail_push,
    tep_arpush_uneven_splitk_enabled,  # noqa: F401
    tep_decode_fusions_enabled,
)
from .kernels.comm import MAX_M as LAMPORT_MAX_M
from .kernels.comm import ML5_HIDDEN_SIZE as LAMPORT_HIDDEN_SIZE
from .kernels.comm import ML5_LATENT_SIZE as LAMPORT_LATENT_SIZE
from .kernels.comm import ML5_PACKED_WIDTH as LAMPORT_PACKED_WIDTH
from .kernels.comm import can_push as can_lamport_push
from .kernels.comm import one_shot_for as lamport_one_shot_for
from .kernels.decode_fusions import (
    TEP_ROUTER_QUANT_MAX_ROWS,
    tep_fused_clamped_relu2,
    tep_fused_router_and_latent_mxfp8,
    tep_fused_router_top10_pad12,
)
from .kernels.moe_down_pack import (
    clamped_relu2_into_prefix,
    fused_shared_act_and_routed_norm_shard,
    pack_fused_ar_buffer,
)
from .kernels.norm import ml5_lamport_wide_res_finish
from .weights import build_tep_moe_down_concat, can_shard_fc2_concat, tep_sharded_fc2_concat_enabled
from .weights import load_checkpoint as _load_tep_checkpoint
from .weights import load_weights as _load_tep_weights

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends import AttentionMetadata

#: Supported TP world sizes for SM103 MNNVL Lamport Push-GEMM + Wide-Res Finish.
_LAMPORT_SUPPORTED_WORLDS: frozenset[int] = frozenset({2, 4, 8})


def tep_fused_ar_enabled() -> bool:
    """Return True (fused 7168-wide shortcut-MoE AllReduce is enabled on SM103 TEP)."""
    return True


def tep_shortcut_overlap_enabled() -> bool:
    """Return True (2-stream TEP shortcut-MoE side-stream overlap is enabled)."""
    return True


def prefill_end_barrier_enabled() -> bool:
    """Return False (post-prefill barrier runs after spec_worker in Sm103BaseForCausalLM)."""
    return False


def tep_main_packed_moe_in_enabled() -> bool:
    """Return True (3-way [router; fc1_latent; shared_up] packing enabled for co-input MoE layers)."""
    return True


def _is_cuda_stream_capturing() -> bool:
    """Return True iff CUDA is available and the current stream is capturing a CUDA graph."""
    return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())


def _is_eager_prefill_step(attn_metadata: Any) -> bool:
    """Return True iff ``attn_metadata`` describes a prefill/mixed step with context tokens."""
    if attn_metadata is None:
        return False
    num_ctx = getattr(attn_metadata, "num_contexts", None)
    if num_ctx is not None and int(num_ctx) > 0:
        return True
    num_ctx_tok = getattr(attn_metadata, "num_ctx_tokens", None)
    if num_ctx_tok is not None and int(num_ctx_tok) > 0:
        return True
    return False


def _extract_cpu_pg_barrier(pg: Any) -> Any:
    """Return a zero-GPU-sync host barrier callable for ``pg`` iff it has a CPU (gloo/mpi) backend."""
    if pg is None:
        return None
    try:
        if int(pg.size()) <= 1:
            return None
    except Exception:
        return None
    get_backend = getattr(pg, "_get_backend", None)
    if callable(get_backend):
        try:
            cpu_backend = get_backend(torch.device("cpu"))
        except Exception:
            cpu_backend = None
        if cpu_backend is not None and callable(getattr(cpu_backend, "barrier", None)):
            # Verify the returned backend is strictly CPU-side (gloo/mpi), never NCCL/GPU.
            be_name = ""
            for attr in ("name", "_get_backend_name"):
                fn = getattr(cpu_backend, attr, None)
                if callable(fn):
                    try:
                        be_name = str(fn()).lower()
                        break
                    except Exception:
                        pass
            if be_name in ("", "gloo", "mpi") or "gloo" in be_name or "mpi" in be_name:

                def _gloo_barrier(_be: Any = cpu_backend) -> None:
                    _be.barrier().wait()

                return _gloo_barrier
    try:
        pg_be = str(torch.distributed.get_backend(pg)).lower()
    except Exception:
        pg_be = ""
    if pg_be in ("gloo", "mpi"):

        def _dist_pg_barrier(_pg: Any = pg) -> None:
            torch.distributed.barrier(group=_pg)

        return _dist_pg_barrier
    return None


def _run_tp_host_barrier(core: Any) -> bool:
    """Align all TP ranks' host threads via a pure CPU barrier without syncing GPU streams.

    Returns ``True`` iff an active multi-rank host barrier executed; returns ``False`` safely
    without raising or deadlocking on single-rank / dummy unit-test harnesses where neither
    ``torch.distributed`` nor multi-rank MPI is initialized.
    """
    tp_size = int(getattr(core, "tp_size", 1))
    if tp_size <= 1:
        return False

    mapping = getattr(core, "mapping", None)
    # Optional direct hook on core for unit testing or custom transport injection.
    hook = getattr(core, "_prefill_end_barrier_fn", None)
    if callable(hook):
        hook()
        return True

    # Cached barrier callable resolved lazily on first multi-rank eager prefill.
    cached = getattr(core, "_prefill_end_barrier_cached", None)
    if cached is not None:
        if cached is False:
            return False
        cached()
        return True

    barrier_fn: Any = None
    mpi_is_disabled = False
    try:
        from tensorrt_llm._utils import mpi_disabled

        mpi_is_disabled = bool(mpi_disabled())
    except Exception:
        mpi_is_disabled = False

    # Path 1: torch.distributed CPU (Gloo) backend on the TP ProcessGroup (zero GPU stream sync!).
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        tp_pg = None
        if mapping is not None:
            try:
                tp_pg = getattr(mapping, "tp_group_pg", None)
            except Exception:
                tp_pg = None
        barrier_fn = _extract_cpu_pg_barrier(tp_pg)

    # Path 2: MPI TP communicator (MPIDist / mpi4py) when MPI is active and world > 1.
    if barrier_fn is None and not mpi_is_disabled:
        try:
            from tensorrt_llm._utils import mpi_comm

            world_comm = mpi_comm()
            if world_comm is not None and int(world_comm.Get_size()) >= tp_size > 1:
                tp_comm = None
                if mapping is not None and getattr(mapping, "tp_group", None):
                    tp_ranks = list(mapping.tp_group)
                    if len(tp_ranks) == tp_size:
                        if tp_ranks == list(range(int(world_comm.Get_size()))):
                            tp_comm = world_comm
                        else:
                            sub_grp = world_comm.group.Incl(tp_ranks)
                            tp_comm = world_comm.Create_group(sub_grp)
                elif int(world_comm.Get_size()) == tp_size:
                    tp_comm = world_comm
                if tp_comm is not None:

                    def _mpi_tp_barrier(_c: Any = tp_comm) -> None:
                        _c.Barrier()

                    barrier_fn = _mpi_tp_barrier
        except Exception:
            barrier_fn = None

    # Path 3: torch.distributed WORLD CPU backend fallback when WORLD == tp_size (e.g. non-MPI
    # single-PP/CP TP4/TP8 where mapping lacked tp_group_pg or DeviceMesh used a CUDA-only sub-PG).
    if (
        barrier_fn is None
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
    ):
        try:
            if int(torch.distributed.get_world_size()) == tp_size:
                barrier_fn = _extract_cpu_pg_barrier(torch.distributed.group.WORLD)
        except Exception:
            barrier_fn = None

    if barrier_fn is None:
        # Never permanently cache False if distributed hasn't been initialized yet; return safely.
        return False

    try:
        core._prefill_end_barrier_cached = barrier_fn
    except Exception:
        pass
    barrier_fn()
    return True


def _resolve_tep_allreduce_strategy(
    raw_strategy: Any,
    mapping: Any,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[AllReduceStrategy, bool]:
    """Resolve SM103 TP AllReduce strategy and whether to dispatch via ``MNNVLAllReduce``."""
    raw = AllReduceStrategy.AUTO if raw_strategy is None else raw_strategy
    strategy = (
        AllReduceStrategy[raw.upper()] if isinstance(raw, str) else AllReduceStrategy(int(raw))
    )
    tp_spans_nodes = any(mapping.get_node_rank(r) != mapping.node_rank for r in mapping.tp_group)
    if tp_spans_nodes:
        if strategy in (AllReduceStrategy.AUTO, AllReduceStrategy.MNNVL):
            from tensorrt_llm._torch.distributed.ops import MNNVLAllReduce

            if MNNVLAllReduce.is_mnnvl(mapping, dtype):
                return AllReduceStrategy.MNNVL, True
            return AllReduceStrategy.NCCL, False
        if strategy == AllReduceStrategy.NCCL_SYMMETRIC:
            return AllReduceStrategy.NCCL_SYMMETRIC, False
        return AllReduceStrategy.NCCL, False

    if (
        strategy == AllReduceStrategy.AUTO
        and lamport_fused_enabled()
        and int(mapping.tp_size) in _LAMPORT_SUPPORTED_WORLDS
    ):
        from tensorrt_llm._torch.distributed.ops import MNNVLAllReduce

        if MNNVLAllReduce.is_mnnvl(mapping, dtype, explicitly_requested=True):
            return AllReduceStrategy.MNNVL, True
    if strategy == AllReduceStrategy.MNNVL:
        from tensorrt_llm._torch.distributed.ops import MNNVLAllReduce

        if MNNVLAllReduce.is_mnnvl(mapping, dtype, explicitly_requested=True):
            return AllReduceStrategy.MNNVL, True
        return AllReduceStrategy.AUTO, False
    if strategy == AllReduceStrategy.SYMM_MEM:
        return AllReduceStrategy.AUTO, False
    return strategy, False


@PrefillCudaGraph.supported(when=lambda _: False, warning_if_not_support=True)
class PrefillTarget:
    """SM103 TEP step target for context and mixed prefill+decode steps."""

    def __init__(self, core: Mistral5FlashSm103TepDecoder) -> None:
        self.core = core

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        del position_ids, kwargs
        core = self.core
        if inputs_embeds is not None:
            hidden = inputs_embeds
        else:
            if input_ids is None:
                raise ValueError("Either input_ids or inputs_embeds must be provided.")
            hidden = core.embed_tokens(input_ids)
        out = core._run_blocks(
            hidden,
            attn_metadata,
            is_decode=False,
            all_rank_num_tokens=None,
        )
        # Fix 1A (lhr-b02-v10b-ttst-rootcause-report): align all TP ranks' host threads at the end
        # of eager PrefillTarget.forward so cross-rank eager prefill CPU skew (4-12 ms) cannot leak
        # across async Root RequestBroadcaster into first-decode (`d1`) CUDA-graph launch skew and
        # Layer-0 Lamport spin (+4.01 ms B02 / +2.72 ms B01 TTST p50 spike). Strictly skipped on
        # tp_size <= 1, CUDA-graph capture, pure decode, or sm103_tep.
        if (
            int(getattr(core, "tp_size", 1)) > 1
            and prefill_end_barrier_enabled()
            and _is_eager_prefill_step(attn_metadata)
            and not _is_cuda_stream_capturing()
        ):
            _run_tp_host_barrier(core)
        return out


@PrefillCudaGraph.supported(when=lambda _: False, warning_if_not_support=True)
class DecodeTarget:
    """SM103 TEP step target for pure decode and MTP verify steps (CUDA-graph capturable)."""

    def __init__(self, core: Mistral5FlashSm103TepDecoder) -> None:
        self.core = core

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        del position_ids, kwargs
        core = self.core
        if inputs_embeds is not None:
            hidden = inputs_embeds
        else:
            if input_ids is None:
                raise ValueError("Either input_ids or inputs_embeds must be provided.")
            hidden = core.embed_tokens(input_ids)
        return core._run_blocks(
            hidden,
            attn_metadata,
            is_decode=True,
            all_rank_num_tokens=None,
        )


class Mistral5FlashSm103TepDecoder(Sm103BaseDecoder):
    """SM103 attention-TP decoder owning TEP4/TP4/TEP8/TP8/TEP2 layouts."""

    prefill_target_cls = PrefillTarget
    decode_target_cls = DecodeTarget

    def __init__(self, model_config: Any) -> None:
        super().__init__(model_config, expected_attn_dp=False)
        mapping = model_config.mapping
        dt = model_config.torch_dtype or torch.bfloat16

        self._allreduce_strategy = AllReduceStrategy.AUTO
        self._mnnvl_allreduce: Any = None
        if self.tp_size > 1:
            raw_strategy = getattr(model_config, "allreduce_strategy", AllReduceStrategy.AUTO)
            strategy, use_mnnvl = _resolve_tep_allreduce_strategy(raw_strategy, mapping, dtype=dt)
            self._allreduce_strategy = strategy
            if use_mnnvl:
                from tensorrt_llm._torch.distributed.ops import MNNVLAllReduce

                self._mnnvl_allreduce = MNNVLAllReduce(mapping, dt)
                tp_spans_nodes = any(
                    mapping.get_node_rank(r) != mapping.node_rank for r in mapping.tp_group
                )
                ar_strategy = int(
                    AllReduceStrategy.NCCL if tp_spans_nodes else AllReduceStrategy.AUTO
                )
            else:
                ar_strategy = int(strategy)
            self._allreduce_args = allreduce_group_args(mapping, strategy=ar_strategy)
        else:
            self._allreduce_args = {}
        self._process_group = self._allreduce_args.get("process_group")
        # SM103 Part 2: per-MoE-prefix concatenated [shared_down, fc2_latent_shard] weights
        # shaped [H, (shared_inter_full + latent) // tp_size] and pre-transposed column-major views.
        self._tep_moe_down_concat: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        # SM103: tracks (device_index, tp_size) after prescale_ml5_lamport_workspace runs outside capture.
        self._lamport_prescaled_key: tuple[int, int] | None = None
        # Fix 1A: lazily cached pure-CPU TP barrier callable for eager PrefillTarget.forward.
        self._prefill_end_barrier_cached: Any = None

    def invalidate_derived_views(self) -> None:
        super().invalidate_derived_views()
        self._tep_moe_down_concat.clear()
        self._lamport_prescaled_key = None

    def _prescale_lamport_workspace(self, device: torch.device) -> None:
        """Pre-scale and cache the shared MNNVL Lamport workspace strictly outside CUDA-graph capture."""
        if (
            self._mnnvl_allreduce is None
            or not lamport_fused_enabled()
            or self.tp_size not in _LAMPORT_SUPPORTED_WORLDS
            or self.hidden != LAMPORT_HIDDEN_SIZE
            or self.streams != 3
            or device.type != "cuda"
            or not torch.cuda.is_available()
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        dev_idx = 0 if device.index is None else int(device.index)
        key = (dev_idx, int(self.tp_size))
        if self._lamport_prescaled_key != key:
            max_width = (
                LAMPORT_PACKED_WIDTH if self.latent == LAMPORT_LATENT_SIZE else LAMPORT_HIDDEN_SIZE
            )
            prescale_ml5_lamport_workspace(
                self.mapping,
                max_rows=LAMPORT_MAX_M,
                max_width=max_width,
                dtype=self.w["embed"].dtype,
            )
            if self.latent == LAMPORT_LATENT_SIZE and tep_fused_moe_tail_push_enabled():
                try:
                    warmup_moe_finalize_lamport_tail_push(
                        self.tp_size,
                        device,
                        hidden=LAMPORT_LATENT_SIZE,
                        col_offset=LAMPORT_HIDDEN_SIZE,
                        row_stride=LAMPORT_PACKED_WIDTH,
                        use_pdl=True,
                    )
                except (ImportError, RuntimeError):
                    pass
            self._lamport_prescaled_key = key

    def _can_use_lamport_fused(self, rows: int, *, wide_7168: bool = False) -> bool:
        """Whether SM103 Lamport Push-GEMM + Wide-Res Finish is eligible for ``rows`` decode tokens."""
        if (
            not lamport_fused_enabled()
            or self._mnnvl_allreduce is None
            or self.tp_size not in _LAMPORT_SUPPORTED_WORLDS
            or self.hidden != LAMPORT_HIDDEN_SIZE
            or self.streams != 3
        ):
            return False
        if wide_7168 and self.latent != LAMPORT_LATENT_SIZE:
            return False
        max_rows = fused_one_shot_max_rows(self.tp_size)
        return 0 < int(rows) <= max_rows

    def _derive_first_step(self, attn_metadata: Any, device: torch.device) -> None:
        super()._derive_first_step(attn_metadata, device)
        self._prescale_lamport_workspace(device)

    def prepare_tep_moe_down_concat(
        self, *, drop_unsharded_fc2_latent: bool = False
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Populate per-MoE-layer concatenated ``[shared_down, fc2_latent_shard]`` weight views."""
        if not can_shard_fc2_concat(self):
            self._tep_moe_down_concat = {}
            return self._tep_moe_down_concat
        self._tep_moe_down_concat = build_tep_moe_down_concat(
            self,
            drop_unsharded_fc2_latent=drop_unsharded_fc2_latent,
        )
        return self._tep_moe_down_concat

    def _has_sharded_fc2_weights(self) -> bool:
        """Whether any MoE layer already holds K-sharded ``fc2_latent`` (``K == L // tp``)."""
        if not can_shard_fc2_concat(self):
            return False
        if self._tep_moe_down_concat_mxfp8:
            return True
        latent_shard = self.latent // self.tp_size
        prefixes = [
            f"l{i}_"
            for i, kind in enumerate(self.kinds)
            if kind in (BlockKind.ATTN_MOE, BlockKind.GDP_MOE)
        ]
        if self.mtp_enabled:
            prefixes.append("mtp_")
        return any(
            f"{p}fc2_latent" in self.w
            and self.w[f"{p}fc2_latent"].ndim == 2
            and self.w[f"{p}fc2_latent"].shape[1] == latent_shard
            for p in prefixes
        )

    def post_load_weights(self) -> None:
        dev = self.w["embed"].device
        was_ready = self._derived_ready and self._derived_device == dev
        already_sharded = self._has_sharded_fc2_weights()
        if (
            can_shard_fc2_concat(self)
            and (tep_sharded_fc2_concat_enabled() or already_sharded)
            and (not was_ready or not self._tep_moe_down_concat)
        ):
            self.prepare_tep_moe_down_concat(drop_unsharded_fc2_latent=already_sharded)
        super().post_load_weights()
        self._prescale_lamport_workspace(dev)

    def _use_tep_fused_ar(self) -> bool:
        """Whether this TEP decoder should fuse mixer + routed-latent AR into one 7168-wide AR."""
        return self.tp_size > 1 and tep_fused_ar_enabled()

    def _use_tep_sharded_fc2_concat(self, moe: MoeLayerView) -> bool:
        """Whether this MoE layer should run the single concatenated [shared_down, fc2_latent_shard] GEMM."""
        if not can_shard_fc2_concat(self):
            return False
        if not tep_sharded_fc2_concat_enabled():
            # If weights were already sharded in HBM at load time (fc2_latent.shape[1] == L // tp),
            # we must keep using the K-sharded math so outputs stay exact.
            if moe.fc2_latent.ndim == 2 and moe.fc2_latent.shape[1] == self.latent:
                return False
        if moe.prefix not in self._tep_moe_down_concat:
            self.prepare_tep_moe_down_concat(drop_unsharded_fc2_latent=False)
        return moe.prefix in self._tep_moe_down_concat

    def tp_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
        """All-reduce across attention TP ranks."""
        if self.tp_size <= 1:
            return tensor
        x = tensor.contiguous()
        if self._mnnvl_allreduce is not None:
            from tensorrt_llm._torch.distributed.ops import AllReduceParams

            mnnvl_out = self._mnnvl_allreduce(
                x,
                AllReduceParams(
                    fusion_op=AllReduceFusionOp.NONE,
                    trigger_completion_at_end=False,
                ),
            )
            if mnnvl_out is not None:
                return mnnvl_out
        return allreduce(
            x,
            residual=None,
            norm_weight=None,
            scale=None,
            bias=None,
            op=int(AllReduceFusionOp.NONE),
            eps=0.0,
            trigger_completion_at_end=False,
            **self._allreduce_args,
        )

    def _reduce_mixer(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.tp_reduce(tensor)

    def _reduce_shared(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.tp_reduce(tensor)

    def _can_use_cutedsl_moe_for_tep(self, moe: MoeLayerView, device: torch.device) -> bool:
        """Probe CuTe-DSL eligibility verbatim against ``_should_use_sm103_cutedsl_moe``."""
        if moe.prefix not in self.packed_experts:
            return False
        packed = self.packed_experts[moe.prefix]
        return (
            _sm103_layer_views.sm103_moe_backend() != "baseline"
            and self.num_experts == 512
            and self.topk == 10
            and packed.num_local_experts * self.moe_ep_size <= 512
            and _sm103_layer_views.is_sm103_cutedsl_moe_available(device, packed)
        )

    def _route_tep_moe(
        self,
        moe: MoeLayerView,
        router_logits: torch.Tensor,
        latent_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select top-k experts using 1-launch fused TEP router (padded [M, 12] for CuTe-DSL MoE)."""
        if (
            tep_decode_fusions_enabled()
            and router_logits.is_cuda
            and moe.prefix in self.packed_experts
        ):
            packed = self.packed_experts[moe.prefix]
            # Probe CuTe-DSL eligibility verbatim against `_should_use_sm103_cutedsl_moe`
            # (including `packed.num_local_experts * self.moe_ep_size <= 512`) and Challenger [L2]
            # (`T < sm103_moe_prefill_min_tokens()`) so `pad_to_12=True` can never feed `[M, 12]`
            # with `-1` sentinels into baseline MoE or FlashInfer `prefill_group_gemm`/`cutedsl`!
            prefill_min_fn = getattr(_sm103_layer_views, "sm103_moe_prefill_min_tokens", None)
            below_prefill_min = (
                int(latent_in.shape[0]) < int(prefill_min_fn())
                if prefill_min_fn is not None
                else True
            )
            use_cutedsl = (
                _sm103_layer_views.sm103_moe_backend() != "baseline"
                and self.num_experts == 512
                and self.topk == 10
                and packed.num_local_experts * self.moe_ep_size <= 512
                and below_prefill_min
                and _sm103_layer_views.is_sm103_cutedsl_moe_available(latent_in.device, packed)
            )
            return tep_fused_router_top10_pad12(
                router_logits,
                moe.router_bias,
                topk=self.topk,
                routed_scale=self.routed_scale,
                bias_space=self.router_bias_space,
                pad_to_12=use_cutedsl,
            )
        return sigmoid_logit_bias_routing(
            router_logits,
            moe.router_bias,
            self.topk,
            self.routed_scale,
            bias_space=self.router_bias_space,
        )

    def _run_tep_router_and_latent(
        self,
        moe: MoeLayerView,
        routed_input: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Compute ``(latent_in, selected_experts, final_scales, x_fp8, x_sf)`` for TEP MoE.

        On low-M CUDA decode (``rows <= TEP_ROUTER_QUANT_MAX_ROWS``) with CuTe-DSL MoE eligible
        and ``sm103_tep``, requests a zero-copy strided ``latent_in``
        slice from ``_run_router_and_fc1_latent(..., contiguous_latent=False)`` and fuses BOTH
        the 512->top-10 padded router AND strided latent MXFP8 UE8M0 quantization into ONE launch
        (eliminating 78 micro-launches/step across 39 MoE sites!).
        """
        rows = int(routed_input.shape[0])
        fuse_quant = (
            tep_decode_fusions_enabled()
            and routed_input.is_cuda
            and routed_input.dtype == torch.bfloat16
            and 0 < rows <= TEP_ROUTER_QUANT_MAX_ROWS
            and self.latent == 1536
            and self._can_use_cutedsl_moe_for_tep(moe, routed_input.device)
        )
        if hasattr(self, "_run_router_and_fc1_latent"):
            router_logits, latent_in = self._run_router_and_fc1_latent(
                moe,
                routed_input,
                contiguous_latent=not fuse_quant,
            )
        else:
            router_logits = linear_bf16_or_ref(routed_input, moe.router, weight_t=moe.router_t)
            latent_in = linear_bf16_or_ref(routed_input, moe.fc1_latent, weight_t=moe.fc1_latent_t)

        if fuse_quant:
            selected_experts, final_scales, x_fp8, x_sf = tep_fused_router_and_latent_mxfp8(
                router_logits,
                latent_in,
                moe.router_bias,
                topk=self.topk,
                routed_scale=self.routed_scale,
                bias_space=self.router_bias_space,
                pad_to_12=True,
            )
            return latent_in, selected_experts, final_scales, x_fp8, x_sf

        selected_experts, final_scales = self._route_tep_moe(moe, router_logits, latent_in)
        return latent_in, selected_experts, final_scales, None, None

    def _can_fuse_moe_tail_push(
        self,
        moe: MoeLayerView,
        latent_in: torch.Tensor,
        selected_experts: torch.Tensor,
    ) -> bool:
        """Whether SM103 fused ``MoeFinalizeFp32 + LamportTailPush`` is eligible."""
        if not tep_fused_moe_tail_push_enabled():
            return False
        rows = int(latent_in.shape[0])
        if rows <= 0 or rows > LAMPORT_MAX_M:
            return False
        if not (
            latent_in.is_cuda
            and latent_in.dtype == torch.bfloat16
            and int(latent_in.shape[1]) == LAMPORT_LATENT_SIZE
        ):
            return False
        packed = self.packed_experts.get(moe.prefix)
        if packed is None:
            return False
        use_cutedsl, force_cutedsl = self._should_use_sm103_cutedsl_moe(
            packed, latent_in, selected_experts
        )
        if not use_cutedsl:
            return False
        if force_cutedsl:
            # Verify actual hardware/geometry eligibility so backend="cutedsl" on an ineligible
            # shape falls back cleanly to unfused tail push instead of raising mid-step.
            from ..sm103_common.kernels.moe.router_and_sort import NUM_EXPERTS, TOP_K_PAD
            from ..sm103_common.kernels.moe.runner import is_sm103_cutedsl_moe_available

            top_k = selected_experts.shape[1] if selected_experts.ndim == 2 else 0
            return (
                1 <= top_k <= TOP_K_PAD
                and packed.num_local_experts * self.moe_ep_size <= NUM_EXPERTS
                and is_sm103_cutedsl_moe_available(latent_in.device, packed)
            )
        return True

    def _can_use_tep_shortcut_overlap(
        self,
        rows: int,
        device: torch.device,
    ) -> bool:
        """Enable SM103 TEP 2-stream shortcut-MoE ``_side_stream`` overlap under all safety guards.

        NEVER runs ANY collective (Lamport Push/Finish, NCCL AllReduce, MNNVL) on ``_side_stream``:
        ``_side_stream`` executes ONLY collective-free rank-local routed MoE (router + fc1_latent +
        local W4A8 FC1/clamped_relu2/FC2 + MoeFinalizeFp32 with ``use_streamk=False`` so no
        inter-CTA Stream-K or 152-CTA grid barrier can spin-deadlock against ``main_stream``).
        All TP Lamport pushes / finishes / NCCL collectives remain strictly ordered on ``main_stream``.
        Gated strictly to decode/low-M batches (``rows < sm103_moe_prefill_min_tokens()``, default
        2048) so large-M eager prefill keeps its 2-SM FlashInfer grouped-GEMM backend at full SOL.
        """
        prefill_min_fn = getattr(_sm103_layer_views, "sm103_moe_prefill_min_tokens", None)
        prefill_min = int(prefill_min_fn()) if prefill_min_fn is not None else 2048
        return (
            tep_shortcut_overlap_enabled()
            and 0 < int(rows) < prefill_min
            and device.type == "cuda"
            and self._side_stream is not None
            and self._shortcut_ready_ev is not None
            and self._shortcut_done_ev is not None
            and do_multi_stream()
        )

    def _run_moe_routed_partial(
        self,
        moe: MoeLayerView,
        routed_input: torch.Tensor,
        *,
        lamport_tail_push: dict[str, Any] | None = None,
        on_side_stream: bool = False,
    ) -> torch.Tensor | None:
        """Compute unreduced rank-local routed latent ``[T, L]`` without calling ``tp_reduce``.

        When ``on_side_stream=True`` (SM103 TEP 2-stream shortcut-MoE overlap concurrent with
        ``main_stream`` Attention/GDP), forces ``use_streamk=False`` so 1-CTA Stream-K and 152-CTA
        persistent fused FC1+FC2 grid barriers cannot spin-deadlock while ``main_stream`` holds SMs.
        """
        latent_in, selected_experts, final_scales, x_fp8, x_sf = self._run_tep_router_and_latent(
            moe, routed_input
        )
        streamk_arg: bool | None = False if on_side_stream else None
        if lamport_tail_push is not None:
            if x_fp8 is not None and x_sf is not None:
                return self._run_local_mxfp4_moe(
                    moe.prefix,
                    latent_in,
                    selected_experts,
                    final_scales,
                    prequant_x_fp8=x_fp8,
                    prequant_x_sf=x_sf,
                    lamport_tail_push=lamport_tail_push,
                    use_streamk=streamk_arg,
                )
            return self._run_local_mxfp4_moe(
                moe.prefix,
                latent_in,
                selected_experts,
                final_scales,
                lamport_tail_push=lamport_tail_push,
                use_streamk=streamk_arg,
            )
        if x_fp8 is not None and x_sf is not None:
            return self._run_local_mxfp4_moe(
                moe.prefix,
                latent_in,
                selected_experts,
                final_scales,
                prequant_x_fp8=x_fp8,
                prequant_x_sf=x_sf,
                use_streamk=streamk_arg,
            )
        return self._run_local_mxfp4_moe(
            moe.prefix,
            latent_in,
            selected_experts,
            final_scales,
            use_streamk=streamk_arg,
        )

    def _run_tep_packed_router_latent_and_shared_up(
        self,
        moe: MoeLayerView,
        moe_input: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
    ]:
        """Compute ``(latent_in, experts, scales, x_fp8, x_sf, shared_up_raw)`` via ONE 3-way BF16 GEMM."""
        rows = int(moe_input.shape[0])
        fuse_quant = (
            tep_decode_fusions_enabled()
            and moe_input.is_cuda
            and moe_input.dtype == torch.bfloat16
            and 0 < rows <= TEP_ROUTER_QUANT_MAX_ROWS
            and self.latent == 1536
            and self._can_use_cutedsl_moe_for_tep(moe, moe_input.device)
        )
        packed3 = moe.router_fc1_shared_up_packed
        assert packed3 is not None
        router_logits, latent_in, shared_up_raw = run_packed_router_fc1_shared_up(
            moe_input,
            packed3,
            contiguous_router=False,
            contiguous_latent=not fuse_quant,
            contiguous_shared_up=False,
            linear_fn=linear_bf16_or_ref,
        )
        if fuse_quant:
            selected_experts, final_scales, x_fp8, x_sf = tep_fused_router_and_latent_mxfp8(
                router_logits,
                latent_in,
                moe.router_bias,
                topk=self.topk,
                routed_scale=self.routed_scale,
                bias_space=self.router_bias_space,
                pad_to_12=True,
            )
            return latent_in, selected_experts, final_scales, x_fp8, x_sf, shared_up_raw

        selected_experts, final_scales = self._route_tep_moe(moe, router_logits, latent_in)
        return latent_in, selected_experts, final_scales, None, None, shared_up_raw

    def _run_moe_view(
        self,
        moe: MoeLayerView,
        routed_input: torch.Tensor,
        shared_input: torch.Tensor,
        dp_sizes: list[int] | None,
    ) -> torch.Tensor:
        """Run latent MoE (incl. 3x MTP draft steps & non-fused fallback) with fused TEP router."""
        local_rows = routed_input.shape[0]
        precomputed_shared_up: torch.Tensor | None = None
        if (
            local_rows > 0
            and tep_main_packed_moe_in_enabled()
            and self._can_use_packed_router_fc1_shared_up(moe, routed_input, shared_input)
        ):
            (
                latent_in,
                selected_experts,
                final_scales,
                x_fp8,
                x_sf,
                precomputed_shared_up,
            ) = self._run_tep_packed_router_latent_and_shared_up(moe, routed_input)
        else:
            latent_in, selected_experts, final_scales, x_fp8, x_sf = (
                self._run_tep_router_and_latent(moe, routed_input)
            )
        routed_latent = self._run_moe_routed(
            moe,
            latent_in,
            selected_experts,
            final_scales,
            dp_sizes,
            prequant_x_fp8=x_fp8,
            prequant_x_sf=x_sf,
        )
        if local_rows == 0:
            return routed_input
        return self._run_moe_tail(
            moe,
            routed_latent,
            shared_input,
            shared_up_raw=precomputed_shared_up,
        )

    def _run_moe_routed(
        self,
        moe: MoeLayerView,
        latent_in: torch.Tensor,
        selected_experts: torch.Tensor,
        final_scales: torch.Tensor,
        dp_sizes: list[int] | None,
        *,
        prequant_x_fp8: torch.Tensor | None = None,
        prequant_x_sf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del dp_sizes
        if prequant_x_fp8 is not None and prequant_x_sf is not None:
            local_out = self._run_local_mxfp4_moe(
                moe.prefix,
                latent_in,
                selected_experts,
                final_scales,
                prequant_x_fp8=prequant_x_fp8,
                prequant_x_sf=prequant_x_sf,
            )
        else:
            local_out = self._run_local_mxfp4_moe(
                moe.prefix, latent_in, selected_experts, final_scales
            )
        return self.tp_reduce(local_out)

    def _run_moe_tail(
        self,
        moe: MoeLayerView,
        routed_latent: torch.Tensor,
        shared_input: torch.Tensor,
        *,
        allow_lamport: bool = True,
        shared_up_raw: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """SM103 Part 2 (+ SM103 v2 MXFP8 M<=8 / SM103 BF16 M>=9 push-GEMM): single GEMM + AR over ``[shared_down,
        fc2_latent_shard]``.
        """
        if self._use_tep_sharded_fc2_concat(moe):
            concat_pair = self._tep_moe_down_concat.get(moe.prefix)
            concat_w = concat_pair[0] if concat_pair is not None else moe.shared_down
            concat_w_t = concat_pair[1] if concat_pair is not None else moe.shared_down_t
            if shared_up_raw is None:
                shared_up_raw = linear_bf16_or_ref(
                    shared_input, moe.shared_up, weight_t=moe.shared_up_t
                )
            moe_down_in = fused_shared_act_and_routed_norm_shard(
                shared_up_raw,
                routed_latent,
                moe.fc2_norm,
                eps=self.eps,
                clamp_value=self.activation_clamp_value,
                tp_rank=self.tp_rank,
                tp_size=self.tp_size,
            )
            rows = int(moe_down_in.shape[0])
            bf16_concat_ready = concat_w.ndim == 2 and concat_w.numel() > 0
            if (
                bf16_concat_ready
                and allow_lamport
                and self._lamport_tensor_cuda_eligible(moe_down_in)
                and self._can_use_lamport_fused(rows)
                and can_lamport_push(moe_down_in, concat_w)
            ):
                reduced, _, _ = ml5_lamport_push_mm(
                    moe_down_in,
                    concat_w,
                    mapping=self.mapping,
                    mnnvl_allreduce=self._mnnvl_allreduce,
                    tp_reduce_fn=self._reduce_shared,
                    weight_t=concat_w_t,
                    finish=True,
                )
                assert reduced is not None
                return reduced
            moe_partial = linear_bf16_or_ref(moe_down_in, concat_w, weight_t=concat_w_t)
            return self._reduce_shared(moe_partial)
        return super()._run_moe_tail(
            moe,
            routed_latent,
            shared_input,
            shared_up_raw=shared_up_raw,
        )

    def _lamport_tensor_cuda_eligible(self, tensor: torch.Tensor) -> bool:
        """Whether ``tensor`` resides on CUDA for Lamport kernel dispatch."""
        return bool(tensor.is_cuda)

    def _run_lamport_push_and_wide_res_finish(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_t: torch.Tensor,
        streams: torch.Tensor,
        write_w: torch.Tensor,
        retain_w: torch.Tensor,
        next_r: torch.Tensor,
        next_n: torch.Tensor,
        *,
        short_read_w: torch.Tensor | None = None,
        short_norm_w: torch.Tensor | None = None,
        return_raw: bool = False,
        write_streams: bool = True,
        reduce_fn: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Run 5632-wide BF16 Lamport Push-GEMM + fused 3-stream Wide-Res Finish."""
        rows = int(x.shape[0])
        streams_ok = (
            self._lamport_tensor_cuda_eligible(streams)
            and streams.dtype == torch.float32
            and streams.dim() == 3
            and streams.shape[1] == 3
            and streams.shape[2] == LAMPORT_HIDDEN_SIZE
            and streams.stride(2) == 1
        )
        bf16_weight_ready = weight.ndim == 2 and weight.numel() > 0
        if (
            bf16_weight_ready
            and streams_ok
            and self._can_use_lamport_fused(rows)
            and can_lamport_push(x, weight)
        ):
            cpp_one_shot = lamport_one_shot_for(rows, LAMPORT_HIDDEN_SIZE, self.tp_size)
            partial_or_none, ws, used_one_shot = ml5_lamport_push_mm(
                x,
                weight,
                mapping=self.mapping,
                mnnvl_allreduce=self._mnnvl_allreduce,
                weight_t=weight_t,
                finish=False,
            )
            if ws is not None:
                streams, x_norm, x_raw, x_short, _ = ml5_lamport_wide_res_finish(
                    ws,
                    streams,
                    write_w,
                    retain_w,
                    next_r,
                    next_n,
                    self.eps,
                    one_shot=used_one_shot,
                    cpp_one_shot=cpp_one_shot,
                    short_read_w=short_read_w,
                    short_norm_w=short_norm_w,
                    return_raw=return_raw,
                    write_streams=write_streams,
                )
                return streams, x_norm, x_raw, x_short
            partial = (
                partial_or_none
                if partial_or_none is not None
                else linear_bf16_or_ref(x, weight, weight_t=weight_t)
            )
        else:
            partial = linear_bf16_or_ref(x, weight, weight_t=weight_t)

        reducer = self._reduce_mixer if reduce_fn is None else reduce_fn
        update = reducer(partial)
        return self._wide_write_read_entry(
            streams,
            update,
            write_w,
            retain_w,
            next_r,
            next_n,
            short_read_w=short_read_w,
            short_norm_w=short_norm_w,
            return_raw=return_raw,
            write_streams=write_streams,
        )

    def _run_attention_pre_o(
        self,
        layer_idx: int,
        attn: AttentionLayerView,
        x_norm: torch.Tensor,
        raw_hidden: torch.Tensor,
        step_args: dict[str, Any],
        attn_metadata: AttentionMetadata,
        *,
        requests: torch.Tensor | None = None,
        max_kv_len: int = 0,
        shared_topk_indices: torch.Tensor | None = None,
        indexer_step_plan: Sm103IndexerStepPlan | None = None,
        mqa_step_plan: Sm103SparseMqaStepPlan | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute attention output ``[T, heads_q * head_dim]`` prior to ``attn.o`` projection."""
        verify_width = int(step_args.get("predicted_tokens_per_seq", 1))
        is_pure_decode = int(step_args.get("num_ctx_tokens", 0)) == 0
        kv_mgr = attn_metadata.kv_cache_manager
        fp8_kv_buffer = (
            kv_mgr.get_sparse_mqa_fp8_kv_buffer(layer_idx)
            if getattr(kv_mgr, "use_fp8_sparse_mqa", False)
            and hasattr(kv_mgr, "get_sparse_mqa_fp8_kv_buffer")
            else None
        )
        needs_bf16_paged_ctx_sparse = (
            fp8_kv_buffer is None
            and not is_pure_decode
            and bool(step_args.get("use_paged_context_fmha", False))
        )
        use_sparse_attn = self.index_topk is not None and (
            max_kv_len > self.index_topk
            or verify_width > 1
            or (is_pure_decode and int(attn_metadata.max_seq_len) > self.index_topk)
            or needs_bf16_paged_ctx_sparse
        )
        topk_indices = shared_topk_indices
        has_indexer = self.index_topk is not None and attn.indexer_weights is not None
        kv_already_appended = False
        pre_resolved_decode: (
            tuple[torch.Tensor, torch.Tensor, int, Sm103SparseMqaStepPlan | None] | None
        ) = None

        def _qkv_fn():
            return linear_bf16_or_ref(
                x_norm,
                attn.qkv,
                weight_t=attn.qkv_t,
            )

        if self._can_overlap_decode_qkv_and_indexer(
            is_pure_decode=is_pure_decode,
            num_tokens=int(x_norm.shape[0]),
            has_indexer=has_indexer,
            fp8_kv_buffer=fp8_kv_buffer,
            device=x_norm.device,
        ):
            assert fp8_kv_buffer is not None
            qkv, topk_indices, pre_resolved_decode = self._run_decode_qkv_and_indexer_overlapped(
                layer_idx=layer_idx,
                attn=attn,
                x_norm=x_norm,
                raw_hidden=raw_hidden,
                fp8_kv_buffer=fp8_kv_buffer,
                step_args=step_args,
                attn_metadata=attn_metadata,
                use_sparse_attn=use_sparse_attn,
                indexer_step_plan=indexer_step_plan,
                mqa_step_plan=mqa_step_plan,
                qkv_fn=_qkv_fn,
            )
            kv_already_appended = True
        else:
            if has_indexer:
                topk_indices = self._run_indexer_for_layer(
                    layer_idx=layer_idx,
                    attn=attn,
                    raw_hidden=raw_hidden,
                    kv_mgr=kv_mgr,
                    attn_metadata=attn_metadata,
                    use_sparse_attn=use_sparse_attn,
                    indexer_step_plan=indexer_step_plan,
                )

            qkv = _qkv_fn()
        if fp8_kv_buffer is not None:
            out = self._run_fp8_sparse_mqa_attention(
                layer_idx=layer_idx,
                qkv=qkv,
                fp8_kv_buffer=fp8_kv_buffer,
                step_args=step_args,
                attn_metadata=attn_metadata,
                topk_indices=topk_indices,
                use_sparse_attn=use_sparse_attn,
                max_kv_len=max_kv_len,
                mqa_step_plan=mqa_step_plan,
                kv_already_appended=kv_already_appended,
                pre_resolved_decode=pre_resolved_decode,
            )
            return out, topk_indices

        out = torch.empty(
            (x_norm.shape[0], self.heads_q * self.head_dim),
            dtype=x_norm.dtype,
            device=x_norm.device,
        )
        local_layer = kv_mgr.layer_offsets[layer_idx]
        args = {
            **_sm103_layer_views._ATTENTION_CALL_CONSTANTS,
            **step_args,
            "local_layer_idx": local_layer,
            "num_heads": self.heads_q,
            "num_kv_heads": self.heads_kv,
            "head_size": self.head_dim,
            "attention_window_size": attn_metadata.max_seq_len,
        }
        if use_sparse_attn and topk_indices is not None:
            from ..ops.attention.index_pool_rows import index_pool_rows

            pool, layer_in_pool = attn_metadata.host_kv_cache_pool_mapping[local_layer].tolist()
            if requests is None:
                requests, _ = self._prepare_attention_requests(
                    attn_metadata, x_norm.shape[0], x_norm.device
                )
            pool_rows = index_pool_rows(
                topk_indices.contiguous(),
                requests,
                attn_metadata.kv_cache_block_offsets[int(pool)],
                int(layer_in_pool),
                int(step_args["tokens_per_block"]),
            )
            n_ctx = int(step_args["num_ctx_tokens"])
            qkv = qkv.contiguous()
            sparse = dict(
                args,
                use_paged_context_fmha=True,
                sparse_attn_indices_block_size=1,
                num_sparse_topk=self.index_topk,
            )
            if n_ctx:
                _sm103_layer_views.thop_attention(
                    q=qkv[:n_ctx],
                    output=out[:n_ctx],
                    **dict(
                        sparse,
                        attention_input_type=1,
                        sparse_attn_indices=pool_rows[:, :n_ctx],
                    ),
                )
            if n_ctx < qkv.shape[0]:
                _sm103_layer_views.thop_attention(
                    q=qkv[n_ctx:],
                    output=out[n_ctx:],
                    **dict(
                        sparse,
                        attention_input_type=2,
                        sparse_attn_indices=pool_rows[:, n_ctx:],
                    ),
                )
        else:
            _sm103_layer_views.thop_attention(q=qkv, output=out, **args)
        return out, topk_indices

    def _run_gdp_decode_pre_out(
        self,
        layer_idx: int,
        gdp: GdpLayerView,
        x_norm: torch.Tensor,
        gdp_step: Sm103GdpStep,
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor | None:
        """Compute pure-decode GDP ``mixed [T, gdp_v]`` prior to ``gdp_out``, or ``None`` if ineligible."""
        if gdp_step.contexts or not gdp_step.decodes or x_norm.shape[0] == 0:
            return None
        from ..sm103_common.kernels.ssm.gdp_decode_fused import (
            can_use_fused_gdp_decode,
            fused_gdp_decode_step,
        )

        projection = linear_bf16_or_ref(
            x_norm,
            gdp.gdp_in,
            weight_t=gdp.gdp_in_t,
        )
        cache = attn_metadata.kv_cache_manager.mamba_layer_cache(layer_idx)
        use_compact_verify_fallback = (
            gdp_step.width > 1
            and bool(getattr(cache, "uses_compact_verify", False))
            and getattr(cache, "compact_verify_k", None) is not None
        )
        if not (
            can_use_fused_gdp_decode(
                projection, dk=self.gdp_dk, dv=self.gdp_dv, kernel_w=self.gdp_kernel
            )
            or use_compact_verify_fallback
        ):
            return None
        return fused_gdp_decode_step(
            projection,
            gdp.gdp_conv,
            gdp.neg_exp_a_log,
            gdp.gdp_dt_bias,
            gdp.gdp_norm,
            cache,
            gdp_step.slots,
            width=gdp_step.width,
            heads=self.gdp_heads,
            m=self.m,
            dv=self.gdp_dv,
            dk=self.gdp_dk,
            g_clamp_value=self.gdp_g_clamp_value,
            gdp_eps=self.gdp_eps,
            intermediate_rows=gdp_step.intermediate_rows,
        )

    def _run_shortcut_moe_block_lamport(
        self,
        layer: LayerView,
        streams: torch.Tensor,
        x_norm: torch.Tensor,
        x_raw: torch.Tensor | None,
        shortcut_input: torch.Tensor,
        step_args: dict[str, Any],
        gdp_step: Sm103GdpStep,
        attn_metadata: AttentionMetadata,
        *,
        requests: torch.Tensor,
        max_kv_len: int,
        last_topk_indices: torch.Tensor | None,
        indexer_step_plan: Sm103IndexerStepPlan | None,
        mqa_step_plan: Sm103SparseMqaStepPlan | None = None,
        next_r: torch.Tensor,
        next_n: torch.Tensor,
        next_sr: torch.Tensor | None,
        next_sn: torch.Tensor | None,
        next_raw: bool,
        is_last: bool,
    ) -> (
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
        ]
        | None
    ):
        """SM103 7168-wide shortcut-MoE mixer + 5632-wide MoE-tail Lamport push + finish chain.

        Threads pre-quantized ``x_norm_mxfp8`` into ``qkv`` / ``gdp_in`` and fuses MXFP8 quant into
        both the 7168-wide finish epilogue (feeding ``shared_up``) and the MoE-tail 5632-wide finish
        epilogue (feeding the next block's entry projection via ``self._last_next_x_norm_mxfp8``).
        Returns ``None`` when any prerequisite is not met (falls back to SM103 ``b3-tep-v1`` path).
        """
        assert layer.mix_conn is not None and layer.moe_conn is not None
        assert layer.moe is not None
        moe = layer.moe
        rows = int(x_norm.shape[0])
        if not self._can_use_lamport_fused(rows, wide_7168=True):
            return None
        if not self._use_tep_sharded_fc2_concat(moe):
            return None
        if (
            not self._lamport_tensor_cuda_eligible(streams)
            or streams.dtype != torch.float32
            or streams.dim() != 3
            or streams.shape[1] != 3
            or streams.shape[2] != LAMPORT_HIDDEN_SIZE
            or streams.stride(2) != 1
        ):
            return None
        if self.shared_inter % 8 != 0 or (LAMPORT_LATENT_SIZE // self.tp_size) % 8 != 0:
            return None

        # Pre-check mixer input / output-projection eligibility BEFORE running any kernel that
        # mutates KV/SSM caches so returning None is always side-effect free.
        if layer.kind == BlockKind.ATTN_MOE:
            assert layer.attn is not None and x_raw is not None
            mixer_w = layer.attn.o
            mixer_w_t = layer.attn.o_t
        else:
            assert layer.gdp is not None
            if gdp_step.contexts or not gdp_step.decodes:
                return None
            mixer_w = layer.gdp.gdp_out
            mixer_w_t = layer.gdp.gdp_out_t

        bf16_mixer_ready = mixer_w.ndim == 2 and mixer_w.numel() > 0
        if not bf16_mixer_ready:
            return None

        # 1. Compute mixer pre-out activation (touches KV/GDP caches once) and verify push alignment.
        #    SM103 Component 3 (sm103_tep): because routed MoE
        #    consumes pre-mixer `shortcut_input` with ZERO collectives (rank-local router +
        #    fc1_latent + W4A8 FC1/clamped_relu2/FC2 + MoeFinalizeFp32), fork routed MoE onto
        #    `_side_stream` concurrently with the mixer on `main_stream`!
        #    Strict invariants:
        #      - ZERO collectives (no Lamport Push/Finish, no NCCL) on `_side_stream`!
        #      - Producer 1 (mixer push GEMM) starts on `main_stream` as soon as the mixer
        #        finishes (overlapping with any remaining routed MoE tail on `_side_stream`!),
        #        then `main_stream.wait_event(done_ev)` strictly precedes Producer 2 (tail push)
        #        and Consumer (7168-wide finish) on `main_stream`.
        #      - `on_side_stream=True` passes `use_streamk=False` so no inter-CTA Stream-K / 152-CTA
        #        grid barrier can spin-deadlock against `main_stream`.
        use_shortcut_overlap = self._can_use_tep_shortcut_overlap(rows, shortcut_input.device)
        routed_latent_partial: torch.Tensor | None = None
        side_join_pending = False
        side_main_stream: torch.cuda.Stream | None = None
        side_done_ev: torch.cuda.Event | None = None
        side_capturing = False
        if use_shortcut_overlap:
            side_main_stream = torch.cuda.current_stream(shortcut_input.device)
            side_stream = self._side_stream
            ready_ev = self._shortcut_ready_ev
            side_done_ev = self._shortcut_done_ev
            assert side_stream is not None and ready_ev is not None and side_done_ev is not None
            side_capturing = torch.cuda.is_current_stream_capturing()

            ready_ev.record(side_main_stream)
            if not side_capturing:
                _record_stream_safe(shortcut_input, side_stream)
            with torch.cuda.stream(side_stream):
                side_stream.wait_event(ready_ev)
                try:
                    routed_latent_partial = self._run_moe_routed_partial(
                        moe, shortcut_input, on_side_stream=True
                    )
                finally:
                    side_done_ev.record(side_stream)
            side_join_pending = True

            try:
                if layer.kind == BlockKind.ATTN_MOE:
                    assert layer.attn is not None and x_raw is not None
                    shared_idx = last_topk_indices if layer.attn.shares_previous_index else None
                    mixer_pre_out, last_topk_indices = self._run_attention_pre_o(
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
                    )
                else:
                    assert layer.gdp is not None
                    mixer_pre_out = self._run_gdp_decode_pre_out(
                        layer.index,
                        layer.gdp,
                        x_norm,
                        gdp_step,
                        attn_metadata,
                    )
            except BaseException:
                side_main_stream.wait_event(side_done_ev)
                side_join_pending = False
                raise

            if mixer_pre_out is None:
                # Fallback after GDP projection did not use fused decode (rare shape mismatch):
                # join side_stream cleanly on main_stream before returning None.
                side_main_stream.wait_event(side_done_ev)
                side_join_pending = False
                if routed_latent_partial is not None and not side_capturing:
                    _record_stream_safe(routed_latent_partial, side_main_stream)
                return None
        elif layer.kind == BlockKind.ATTN_MOE:
            assert layer.attn is not None and x_raw is not None
            shared_idx = last_topk_indices if layer.attn.shares_previous_index else None
            mixer_pre_out, last_topk_indices = self._run_attention_pre_o(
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
            )
        else:
            assert layer.gdp is not None
            mixer_pre_out = self._run_gdp_decode_pre_out(
                layer.index,
                layer.gdp,
                x_norm,
                gdp_step,
                attn_metadata,
            )
            if mixer_pre_out is None:
                # Fallback after GDP projection did not use fused decode (rare shape mismatch):
                # run standard _run_gdp_view on the fallback path cleanly.
                return None

        # 2. Compute routing + latent input (when not already computed concurrently on _side_stream)
        #    and decide whether to fuse MoeFinalizeFp32 + LamportTailPush (SM103).
        try:
            mixer_can_push = bf16_mixer_ready and can_lamport_push(mixer_pre_out, mixer_w)
            fused_tail_spec: dict[str, Any] | None = None
            latent_in_f: torch.Tensor | None = None
            sel_exp_f: torch.Tensor | None = None
            fin_scales_f: torch.Tensor | None = None
            x_fp8_f: torch.Tensor | None = None
            x_sf_f: torch.Tensor | None = None
            can_fuse_tail = False
            if (
                routed_latent_partial is None
                and mixer_can_push
                and tep_fused_moe_tail_push_enabled()
            ):
                latent_in_f, sel_exp_f, fin_scales_f, x_fp8_f, x_sf_f = (
                    self._run_tep_router_and_latent(moe, shortcut_input)
                )
                can_fuse_tail = self._can_fuse_moe_tail_push(moe, latent_in_f, sel_exp_f)

            if can_fuse_tail:
                assert (
                    latent_in_f is not None and sel_exp_f is not None and fin_scales_f is not None
                )
                routed_latent_partial = None
                tail_can_push = True
            else:
                if routed_latent_partial is None:
                    if (
                        latent_in_f is not None
                        and sel_exp_f is not None
                        and fin_scales_f is not None
                    ):
                        if x_fp8_f is not None and x_sf_f is not None:
                            routed_latent_partial = self._run_local_mxfp4_moe(
                                moe.prefix,
                                latent_in_f,
                                sel_exp_f,
                                fin_scales_f,
                                prequant_x_fp8=x_fp8_f,
                                prequant_x_sf=x_sf_f,
                            )
                        else:
                            routed_latent_partial = self._run_local_mxfp4_moe(
                                moe.prefix, latent_in_f, sel_exp_f, fin_scales_f
                            )
                    else:
                        routed_latent_partial = self._run_moe_routed_partial(moe, shortcut_input)
                assert routed_latent_partial is not None
                # Ensure contiguous / aligned inputs for push GEMM + tail push; if unexpectedly unsupported
                # on this tensor (e.g. non-SM100/103 GPU), fall back cleanly WITHOUT re-running mixer/MoE!
                if not routed_latent_partial.is_contiguous():
                    if side_join_pending:
                        assert side_main_stream is not None and side_done_ev is not None
                        side_main_stream.wait_event(side_done_ev)
                        side_join_pending = False
                        if not side_capturing:
                            _record_stream_safe(routed_latent_partial, side_main_stream)
                    routed_latent_partial = routed_latent_partial.contiguous()
                tail_can_push = (
                    routed_latent_partial.dim() == 2
                    and self._lamport_tensor_cuda_eligible(routed_latent_partial)
                    and routed_latent_partial.dtype == torch.bfloat16
                    and routed_latent_partial.shape == (rows, LAMPORT_LATENT_SIZE)
                    and routed_latent_partial.stride(1) == 1
                    and (routed_latent_partial.data_ptr() % 16) == 0
                    and (rows <= 1 or (routed_latent_partial.stride(0) * 2) % 16 == 0)
                )
        except BaseException:
            if side_join_pending:
                assert side_main_stream is not None and side_done_ev is not None
                side_main_stream.wait_event(side_done_ev)
                side_join_pending = False
            raise

        if not (mixer_can_push and tail_can_push):
            assert routed_latent_partial is not None
            try:
                mix_partial = linear_bf16_or_ref(mixer_pre_out, mixer_w, weight_t=mixer_w_t)
            finally:
                if side_join_pending:
                    assert side_main_stream is not None and side_done_ev is not None
                    side_main_stream.wait_event(side_done_ev)
                    side_join_pending = False
                    if not side_capturing:
                        _record_stream_safe(routed_latent_partial, side_main_stream)
            packed = pack_fused_ar_buffer(mix_partial, routed_latent_partial)
            packed_reduced = self.tp_reduce(packed)
            h_dim = self.hidden
            mix_out = packed_reduced[:, :h_dim]
            routed_latent = packed_reduced[:, h_dim:]
            streams, shared_input, _, _ = self._wide_write_read_entry(
                streams,
                mix_out,
                layer.mix_conn.write_w,
                layer.mix_conn.retain_w,
                layer.moe_conn.read_w,
                moe.pre_moe_norm,
            )
            moe_out = self._run_moe_tail(moe, routed_latent, shared_input)
            streams, next_x_norm, next_x_raw, next_shortcut = self._wide_write_read_entry(
                streams,
                moe_out,
                layer.moe_conn.write_w,
                layer.moe_conn.retain_w,
                next_r,
                next_n,
                short_read_w=next_sr,
                short_norm_w=next_sn,
                return_raw=next_raw,
                write_streams=not is_last,
            )
            return streams, next_x_norm, next_x_raw, next_shortcut, last_topk_indices

        # 3. Dual-producer 7168-wide Lamport Push:
        #    Producer 1 (Ml5Mxfp8ArPushGemm for 1<=M<=8 or Ml5Bf16ArPushGemm for M>=9,
        #       col_offset=0, row_stride=7168, use_pdl=False) — starts immediately on main_stream
        #       to overlap with any remaining routed MoE tail on _side_stream!
        #    -> main_stream.wait_event(side_done_ev) joins _side_stream BEFORE Producer 2!
        #    -> Producer 2 (Fused MoeFinalizeFp32LamportTailPushKernel OR standalone
        #       Ml5LamportTailPushKernel, col_offset=5632, row_stride=7168, use_pdl=True)
        #    -> Consumer (Ml5LamportWideResFinishKernel, wide_7168=True, use_pdl=True).
        cpp_one_shot_7168 = lamport_one_shot_for(rows, LAMPORT_PACKED_WIDTH, self.tp_size)
        try:
            _, ws_7168, used_one_shot_7168 = ml5_lamport_push_mm(
                mixer_pre_out,
                mixer_w,
                mapping=self.mapping,
                mnnvl_allreduce=self._mnnvl_allreduce,
                weight_t=mixer_w_t,
                use_pdl=False,
                col_offset=0,
                row_stride=LAMPORT_PACKED_WIDTH,
                finish=False,
            )
        finally:
            if side_join_pending:
                assert side_main_stream is not None and side_done_ev is not None
                side_main_stream.wait_event(side_done_ev)
                side_join_pending = False
                if routed_latent_partial is not None and not side_capturing:
                    _record_stream_safe(routed_latent_partial, side_main_stream)
        assert ws_7168 is not None
        if can_fuse_tail:
            assert latent_in_f is not None and sel_exp_f is not None and fin_scales_f is not None
            fused_tail_spec = build_lamport_tail_push_spec(
                ws_7168,
                used_one_shot_7168,
                col_offset=LAMPORT_HIDDEN_SIZE,
                row_stride=LAMPORT_PACKED_WIDTH,
                use_pdl=True,
            )
            if x_fp8_f is not None and x_sf_f is not None:
                self._run_local_mxfp4_moe(
                    moe.prefix,
                    latent_in_f,
                    sel_exp_f,
                    fin_scales_f,
                    prequant_x_fp8=x_fp8_f,
                    prequant_x_sf=x_sf_f,
                    lamport_tail_push=fused_tail_spec,
                )
            else:
                self._run_local_mxfp4_moe(
                    moe.prefix,
                    latent_in_f,
                    sel_exp_f,
                    fin_scales_f,
                    lamport_tail_push=fused_tail_spec,
                )
        else:
            assert routed_latent_partial is not None
            run_lamport_tail_push(
                routed_latent_partial,
                ws_7168,
                used_one_shot_7168,
                col_offset=LAMPORT_HIDDEN_SIZE,
                row_stride=LAMPORT_PACKED_WIDTH,
                use_pdl=True,
            )

        # Preallocate moe_down_in [T, K_shared + L_shard] so the 7168-wide finish kernel writes
        # routed_normed_shard directly into moe_down_in[:, K_shared:] with zero copy!
        concat_pair = self._tep_moe_down_concat.get(moe.prefix)
        concat_w = concat_pair[0] if concat_pair is not None else moe.shared_down
        concat_w_t = concat_pair[1] if concat_pair is not None else moe.shared_down_t
        k_shared = int(self.shared_inter)
        l_shard = LAMPORT_LATENT_SIZE // self.tp_size
        moe_down_in = torch.empty(
            (rows, k_shared + l_shard), dtype=x_norm.dtype, device=x_norm.device
        )
        streams, shared_input, _, _, _ = ml5_lamport_wide_res_finish(
            ws_7168,
            streams,
            layer.mix_conn.write_w,
            layer.mix_conn.retain_w,
            layer.moe_conn.read_w,
            moe.pre_moe_norm,
            self.eps,
            one_shot=used_one_shot_7168,
            cpp_one_shot=cpp_one_shot_7168,
            fc2_norm_w=moe.fc2_norm,
            routed_normed_shard_out=moe_down_in[:, k_shared:],
            use_pdl=True,
        )

        # 4. Shared up-projection (+ pre-quantized MXFP8 activation or optional W8A16 narrow-up)
        #    + clamped_relu2 into moe_down_in[:, :K_shared].
        shared_up_raw = linear_bf16_or_ref(shared_input, moe.shared_up, weight_t=moe.shared_up_t)
        clamped_relu2_into_prefix(
            shared_up_raw,
            moe_down_in,
            clamp_value=self.activation_clamp_value,
        )

        # 5. MoE-tail 5632-wide Lamport Push-GEMM (MXFP8 tcgen05 for 1<=M<=8, BF16 for M>=9).
        streams, next_x_norm, next_x_raw, next_shortcut = (
            self._run_lamport_push_and_wide_res_finish(
                moe_down_in,
                concat_w,
                concat_w_t,
                streams,
                layer.moe_conn.write_w,
                layer.moe_conn.retain_w,
                next_r,
                next_n,
                short_read_w=next_sr,
                short_norm_w=next_sn,
                return_raw=next_raw,
                write_streams=not is_last,
                reduce_fn=self._reduce_shared,
            )
        )
        return streams, next_x_norm, next_x_raw, next_shortcut, last_topk_indices

    def _run_shortcut_moe_block(
        self,
        layer: LayerView,
        streams: torch.Tensor,
        x_norm: torch.Tensor,
        x_raw: torch.Tensor | None,
        shortcut_input: torch.Tensor,
        step_args: dict[str, Any],
        gdp_step: Sm103GdpStep,
        attn_metadata: AttentionMetadata,
        *,
        requests: torch.Tensor,
        max_kv_len: int,
        last_topk_indices: torch.Tensor | None,
        indexer_step_plan: Sm103IndexerStepPlan | None = None,
        mqa_step_plan: Sm103SparseMqaStepPlan | None = None,
        ctx_step_cache: Any | None = None,
        dp_sizes: list[int] | None,
        next_r: torch.Tensor,
        next_n: torch.Tensor,
        next_sr: torch.Tensor | None,
        next_sn: torch.Tensor | None,
        next_raw: bool,
        is_last: bool,
        next_mxfp8_weight: Any = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """SM103/2B: fuse mixer + routed AR via 7168-wide Lamport push+finish (decode) or SM103 AR."""
        if not self._use_tep_fused_ar():
            return super()._run_shortcut_moe_block(
                layer,
                streams,
                x_norm,
                x_raw,
                shortcut_input,
                step_args,
                gdp_step,
                attn_metadata,
                requests=requests,
                max_kv_len=max_kv_len,
                last_topk_indices=last_topk_indices,
                indexer_step_plan=indexer_step_plan,
                mqa_step_plan=mqa_step_plan,
                ctx_step_cache=ctx_step_cache,
                dp_sizes=dp_sizes,
                next_r=next_r,
                next_n=next_n,
                next_sr=next_sr,
                next_sn=next_sn,
                next_raw=next_raw,
                is_last=is_last,
            )

        if int(step_args.get("num_ctx_tokens", 0)) == 0:
            lamport_out = self._run_shortcut_moe_block_lamport(
                layer,
                streams,
                x_norm,
                x_raw,
                shortcut_input,
                step_args,
                gdp_step,
                attn_metadata,
                requests=requests,
                max_kv_len=max_kv_len,
                last_topk_indices=last_topk_indices,
                indexer_step_plan=indexer_step_plan,
                mqa_step_plan=mqa_step_plan,
                next_r=next_r,
                next_n=next_n,
                next_sr=next_sr,
                next_sn=next_sn,
                next_raw=next_raw,
                is_last=is_last,
            )
            if lamport_out is not None:
                return lamport_out

        assert layer.mix_conn is not None and layer.moe_conn is not None
        assert layer.moe is not None
        moe = layer.moe

        # 1 & 2. Compute unreduced mixer partial [T, H] and independent routed-latent partial [T, L].
        #        When SM103 TEP shortcut-MoE overlap is active on CUDA multi-stream, overlap
        #        collective-free local routed MoE on `_side_stream` with the mixer on `main_stream`
        #        (ZERO collectives on `_side_stream`!).
        rows = int(x_norm.shape[0])
        if self._can_use_tep_shortcut_overlap(rows, shortcut_input.device):
            main_stream = torch.cuda.current_stream(shortcut_input.device)
            side_stream = self._side_stream
            ready_ev = self._shortcut_ready_ev
            done_ev = self._shortcut_done_ev
            assert side_stream is not None and ready_ev is not None and done_ev is not None
            capturing = torch.cuda.is_current_stream_capturing()

            ready_ev.record(main_stream)
            if not capturing:
                _record_stream_safe(shortcut_input, side_stream)
            routed_latent_partial: torch.Tensor | None = None
            with torch.cuda.stream(side_stream):
                side_stream.wait_event(ready_ev)
                try:
                    routed_latent_partial = self._run_moe_routed_partial(
                        moe, shortcut_input, on_side_stream=True
                    )
                finally:
                    done_ev.record(side_stream)

            try:
                if layer.kind == BlockKind.ATTN_MOE:
                    assert layer.attn is not None and x_raw is not None
                    shared_idx = last_topk_indices if layer.attn.shares_previous_index else None
                    mix_partial, last_topk_indices = self._run_attention_view(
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
                        reduce_output=False,
                        ctx_step_cache=ctx_step_cache,
                    )
                else:
                    assert layer.gdp is not None
                    mix_partial = self._run_gdp_view(
                        layer.index,
                        layer.gdp,
                        x_norm,
                        gdp_step,
                        attn_metadata,
                        reduce_output=False,
                    )
            finally:
                main_stream.wait_event(done_ev)

            assert routed_latent_partial is not None
            if not capturing:
                _record_stream_safe(routed_latent_partial, main_stream)
        else:
            # 1. Compute unreduced mixer partial [T, H] (skipping _reduce_mixer).
            if layer.kind == BlockKind.ATTN_MOE:
                assert layer.attn is not None and x_raw is not None
                shared_idx = last_topk_indices if layer.attn.shares_previous_index else None
                mix_partial, last_topk_indices = self._run_attention_view(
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
                    reduce_output=False,
                    ctx_step_cache=ctx_step_cache,
                )
            else:
                assert layer.gdp is not None
                mix_partial = self._run_gdp_view(
                    layer.index,
                    layer.gdp,
                    x_norm,
                    gdp_step,
                    attn_metadata,
                    reduce_output=False,
                )

            # 2. Compute unreduced routed-latent partial [T, L] from independent Position-1 shortcut_input.
            routed_latent_partial = self._run_moe_routed_partial(moe, shortcut_input)
            assert routed_latent_partial is not None

        # 3. Pack into single [T, H + L] ([T, 7168] for full ML5) buffer and run ONE tp_reduce.
        packed = pack_fused_ar_buffer(mix_partial, routed_latent_partial)
        packed_reduced = self.tp_reduce(packed)
        h_dim = self.hidden
        mix_out = packed_reduced[:, :h_dim]
        routed_latent = packed_reduced[:, h_dim:]

        # 4. Fuse mix_conn.write + moe_conn.read + pre_moe_norm (+ MXFP8 quant for shared_up).
        streams, shared_input, _, _ = self._wide_write_read_entry(
            streams,
            mix_out,
            layer.mix_conn.write_w,
            layer.mix_conn.retain_w,
            layer.moe_conn.read_w,
            moe.pre_moe_norm,
        )

        # 5. Finish MoE tail (Part 2 K-sharded concat GEMM + single tp_reduce, or clean fallback).
        moe_out = self._run_moe_tail(
            moe,
            routed_latent,
            shared_input,
            allow_lamport=(int(step_args.get("num_ctx_tokens", 0)) == 0),
        )

        # 6. Fuse moe_conn.write + next block's entry read + RMSNorm (+ MXFP8 quant when active).
        streams, next_x_norm, next_x_raw, next_shortcut = self._wide_write_read_entry(
            streams,
            moe_out,
            layer.moe_conn.write_w,
            layer.moe_conn.retain_w,
            next_r,
            next_n,
            short_read_w=next_sr,
            short_norm_w=next_sn,
            return_raw=next_raw,
            write_streams=not is_last,
        )
        return streams, next_x_norm, next_x_raw, next_shortcut, last_topk_indices

    def _run_blocks(
        self,
        hidden: torch.Tensor,
        attn_metadata: AttentionMetadata,
        *,
        is_decode: bool,
        all_rank_num_tokens: Sequence[int] | None,
    ) -> torch.Tensor:
        """Execute folded TEP blocks, using SM103 Lamport Push-GEMM + Wide-Res Finish on decode.

        Threads pre-quantized ``(x_norm, x_norm_mxfp8)`` from Block-0
        ``fused_wide_init_read_rmsnorm_mxfp8_quant`` and every ``Ml5LamportWideResFinishKernel``
        boundary into TEP up-projections (``gdp_in``, ``qkv``, ``mlp_up``, ``shared_up``) while
        keeping all row-parallel Lamport Push-GEMMs (``o``, ``gdp_out``, ``mlp_down``,
        ``shared_down``) and router/latent projections strictly in BF16.
        """
        rows = int(hidden.shape[0])
        if not (is_decode and self._can_use_lamport_fused(rows)):
            return super()._run_blocks(
                hidden,
                attn_metadata,
                is_decode=is_decode,
                all_rank_num_tokens=all_rank_num_tokens,
            )

        from ..sm103_common.kernels.wide_residual import fused_wide_read_rmsnorm

        if self._validate_step_contract:
            self.validate_attention_metadata(attn_metadata, rows)

        self._derive_first_step(attn_metadata, hidden.device)
        out_dtype = hidden.dtype
        views = self.layer_views
        num_blocks = len(views)
        assert self.readout_w is not None
        final_norm_w = self.w["final_norm"]

        step_args = attention_step_args(attn_metadata, decode=True, n_rows=rows)
        prep_fn = _sm103_layer_views.prepare_sm103_gdp_step
        gdp_step = (
            prep_fn(attn_metadata, rows)
            if self._can_run_gdp_chunk_prefill_for_step(hidden)
            else (
                prep_fn(attn_metadata, rows, allow_midchunk_plan=False)
                if prep_fn is _sm103_layer_views._DEFAULT_PREPARE_SM103_GDP_STEP
                else prep_fn(attn_metadata, rows)
            )
        )
        indexer_step_plan = self._prepare_indexer_step_plan(
            attn_metadata, rows, step_args, hidden.device
        )
        mqa_step_plan = self._prepare_sparse_mqa_step_plan(
            attn_metadata, rows, step_args, hidden.device
        )
        if mqa_step_plan is not None:
            num_seqs = int(getattr(attn_metadata, "num_seqs", 0) or 0)
            kv_host = getattr(attn_metadata, "kv_lens_runtime", None)
            max_kv_len = (
                int(kv_host[:num_seqs].max().item())
                if kv_host is not None and num_seqs > 0
                else rows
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
                mixed = self._run_gdp_decode_pre_out(
                    layer.index,
                    layer.gdp,
                    x_norm,
                    gdp_step,
                    attn_metadata,
                )
                if mixed is not None:
                    streams, x_norm, x_raw, shortcut_input = (
                        self._run_lamport_push_and_wide_res_finish(
                            mixed,
                            layer.gdp.gdp_out,
                            layer.gdp.gdp_out_t,
                            streams,
                            layer.res_conn.write_w,
                            layer.res_conn.retain_w,
                            next_r,
                            next_n,
                            short_read_w=next_sr,
                            short_norm_w=next_sn,
                            return_raw=next_raw,
                            write_streams=not is_last,
                        )
                    )
                else:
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
                    tep_fused_clamped_relu2(
                        up_raw,
                        clamp_value=self.activation_clamp_value,
                    )
                    if tep_decode_fusions_enabled()
                    else clamped_relu2(
                        up_raw,
                        clamp_value=self.activation_clamp_value,
                    )
                )
                streams, x_norm, x_raw, shortcut_input = self._run_lamport_push_and_wide_res_finish(
                    up,
                    layer.mlp_down,
                    layer.mlp_down_t,
                    streams,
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
                assert shortcut_input is not None
                streams, x_norm, x_raw, shortcut_input, last_topk_indices = (
                    self._run_shortcut_moe_block(
                        layer,
                        streams,
                        x_norm,
                        x_raw,
                        shortcut_input,
                        step_args,
                        gdp_step,
                        attn_metadata,
                        requests=requests,
                        max_kv_len=max_kv_len,
                        last_topk_indices=last_topk_indices,
                        indexer_step_plan=indexer_step_plan,
                        mqa_step_plan=mqa_step_plan,
                        dp_sizes=None,
                        next_r=next_r,
                        next_n=next_n,
                        next_sr=next_sr,
                        next_sn=next_sn,
                        next_raw=next_raw,
                        is_last=is_last,
                    )
                )
                if is_last:
                    final_out = x_norm
            else:
                raise ValueError(f"Unsupported block kind {kind!r} at block {layer.index}.")

        assert final_out is not None
        return final_out


class Mistral5FlashMxfp4Sm103TepForCausalLM(Sm103BaseForCausalLM):
    """Dedicated GB300 / SM103 attention-TP (TEP/TP) CausalLM target for Mistral 5 Flash."""

    decoder_cls = Mistral5FlashSm103TepDecoder
    step_targets = (PrefillTarget, DecodeTarget)
    weight_loader = staticmethod(_load_tep_weights)
    moe_impls_honored: frozenset[str] = frozenset()
    draft_moe_impls_honored: frozenset[str] = frozenset()

    @classmethod
    def get_preferred_transceiver_runtime(cls, pretrained_config: Any = None) -> Literal["PYTHON"]:
        """Require the Python NIXL transceiver for hybrid KV + GDP disaggregated serving."""
        del pretrained_config
        return "PYTHON"

    def prewarm_decode_kernels(self, max_num_tokens: int, verify_batches: bool) -> int:
        """Eager pre-capture warmup for SM103 TEP heads + low-M lossless BF16 GEMMs (incl. transposed shapes)."""
        compiled = super().prewarm_decode_kernels(max_num_tokens, verify_batches)
        if torch.cuda.is_available() and not torch.cuda.is_current_stream_capturing():
            dev = self.model.w["embed"].device
            if dev.type == "cuda":
                compiled += int(self.model._warmup_low_m_bf16_gemms(dev))
        return compiled

    def load_weights(self, weights: Mapping[str, Any], *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        self.weight_loader(self, weights)

    def load_checkpoint(self, checkpoint_dir: str) -> None:
        _load_tep_checkpoint(self, checkpoint_dir)
