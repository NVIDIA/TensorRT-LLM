# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3's routed experts of one MoE layer on this rank (SM107 targets), as a chain of kernels.

:class:`K3RoutedExperts` runs one forward on its NVFP4 weights (:class:`K3Nvfp4Experts`, the
``backend`` attribute DWDP binds) with one of two CuTe DSL kernel sets:

``CUTEDSL`` (the context target)::

    routing (the caller's ``route``)
    fp4_quantize                                     [after the routing, on this stream]
    moe_sort                                         [unless the routing wrote the tables]
    moe_output_memset_inplace                        [aux stream]
    cute_dsl_nvfp4_gather_grouped_gemm_act_fusion_{rubin,blackwell}   FC1 + SiTU + FP4 requant
    cute_dsl_nvfp4_grouped_gemm_finalize_inplace_{rubin,blackwell}    FC2 + weighted scatter-add

``CUTEDSL_FC12`` (the helix generation targets, SM107), at every token count::

    routing, fp4_quantize, moe_sort (as above)
    [counter fill + moe_output_memset_inplace]       unless zeroed ahead (``zeroed_output``)
    fused FC12 kernel                                FC1 + SiTU + FC2 + scatter-add

The forward routes first (the routing reads only the router logits), then joins the stream that
wrote ``x`` (``input_ready_event``), then quantizes ``x``: the routing overlaps the producer of
``x``. The output is this rank's partial sum (its experts, its slice of the intermediate dim); the
caller reduces it.

FC12 options, fixed by the target that builds the layer:

* ``sm_reserve``: SMs the FC12 grid leaves to the kernels another stream runs beside it.
* ``die_major``: on a two-die GPU, ``post_load_weights`` re-homes ``w3_w1_weight`` and
  ``w2_weight`` into die-alternating memory (2 MiB chunks alternating between the dies; same
  bytes and layout). ``die_sched_min_tokens``: from that many tokens per call the kernel's CTAs
  claim the tiles whose weight rows sit on their own die first.
* Pre-zeroed output: the caller allocates :meth:`K3RoutedExperts.new_zeroed_output` before it
  forks a side stream, zeroes it there (:func:`zero_on_side_stream`) and passes it to the forward,
  so the kernel directly follows the routing on this stream.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Union

import torch
from torch import nn

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_RUBIN_AVAILABLE
from tensorrt_llm._torch.modeling_v2.catalog.moe.moe_sort import moe_sort
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.cutedsl import (
    CUTEDSL_FUSED_FC12_NVFP4_ID,
    CUTEDSL_GROUPED_GEMM_NVFP4_ID,
    CuteDslNvfp4WeightLayout,
    build_cutedsl_nvfp4_weight_layout,
)
from tensorrt_llm._torch.moe.core.cutedsl.experts.fused_fc12.nvfp4 import FC12_TILE_SIZES
from tensorrt_llm._torch.moe.core.cutedsl.routing import MoeSortOutputs
from tensorrt_llm._torch.moe.core.cutedsl.routing import MoESortTables as SortTables
from tensorrt_llm._torch.moe.core.cutedsl.weights import NvFp4WeightView
from tensorrt_llm._torch.utils import ActivationType, Fp4QuantizedTensor
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.mapping import Mapping

from ...common.weights import SF_VEC_SIZE, K3CuteDslNvfp4WeightsSpec, K3Nvfp4Experts
from ...engine_settings import cutedsl_nvfp4_inter_part
from ...kernels.k3r_moe.fc12 import fc12_counter_words
from .cute_dsl_nvfp4_experts import cute_dsl_grouped_gemm_nvfp4_experts
from .k3_fc12_experts import k3_fc12_experts


@dataclass(frozen=True)
class SortedRouting:
    """The routing of one forward: the top-k ids and weights, with this rank's ``moe_sort`` tables
    where the routing kernel wrote them (``None``: the experts run ``moe_sort``)."""

    token_selected_experts: torch.Tensor  # int32 [num_tokens, top_k]
    token_final_scales: torch.Tensor  # fp32 [num_tokens, top_k]
    sort_tables: Optional[SortTables]


@dataclass
class Fc12ZeroedOutput:
    """Output and FC12 counters of one forward, zeroed ahead of it.

    ``buffer`` (int32) holds the BF16 ``output`` ``[num_tokens, hidden_size]``, then, from a
    128-byte boundary, ``counters`` (enough words for every tile count the routing can produce).
    The caller zeroes ``buffer`` on a stream ordered after its allocation and records ``ready``
    there (:func:`zero_on_side_stream`).
    """

    buffer: torch.Tensor
    output: torch.Tensor
    counters: torch.Tensor
    ready: torch.cuda.Event


#: A route: ``route(router_logits, local_expert_offset, local_num_experts)``.
Route = Callable[[torch.Tensor, int, int], SortedRouting]

#: The kernel sets :class:`K3RoutedExperts` runs, by ``moe_config.backend``.
KERNEL_SETS = ("CUTEDSL", "CUTEDSL_FC12")
#: AutoTuner keys of the routing tile of the two kernel sets.
TILE_TUNER_KEYS = {
    "CUTEDSL": "CuteDslFusedMoE::run_moe_nvfp4",
    "CUTEDSL_FC12": "CuteDslFc12FusedMoE::run_moe_nvfp4",
}


def k3_expert_weight_layout(
    kernels: str, hidden_size: int, intermediate_size: int, tp_size: int, launch_sm: int
) -> CuteDslNvfp4WeightLayout:
    """Derive the selected kernel's expected weight layout independently of the loader."""
    if kernels == "CUTEDSL_FC12":
        impl_id = CUTEDSL_FUSED_FC12_NVFP4_ID
    elif kernels == "CUTEDSL":
        impl_id = CUTEDSL_GROUPED_GEMM_NVFP4_ID
    else:
        raise ValueError(f"Unknown Kimi NVFP4 expert kernels: {kernels!r}")
    padded_inter_part = cutedsl_nvfp4_inter_part(
        hidden_size, intermediate_size, tp_size, sm=launch_sm, fc12=kernels == "CUTEDSL_FC12"
    )
    return build_cutedsl_nvfp4_weight_layout(
        hidden_size, padded_inter_part, sm=launch_sm, impl_id=impl_id
    )


# ----------------------------------------------------------------------
# Routing-tile autotuning: the tuned tactic of a forward is its routing tile.
# ----------------------------------------------------------------------
_TILE_RUNNERS: Dict[str, type] = {}


def _tile_runner_class(kernels: str) -> type:
    """The AutoTuner runner whose tactics are ``kernels``' routing tiles (built on first use: it
    needs the CuTe DSL)."""
    runner_cls = _TILE_RUNNERS.get(kernels)
    if runner_cls is not None:
        return runner_cls
    from tensorrt_llm._torch.moe.core.cutedsl.autotune.runners.nvfp4 import (
        CuteDslFc12FusedMoENvfp4Runner,
        CuteDslFusedMoENvfp4Runner,
    )

    # The concrete class name is part of the on-disk AutoTuner cache key.
    class _TileRunner(CuteDslFusedMoENvfp4Runner):
        pass

    class _Fc12TileRunner(CuteDslFc12FusedMoENvfp4Runner):
        pass

    _TILE_RUNNERS.update({"CUTEDSL": _TileRunner, "CUTEDSL_FC12": _Fc12TileRunner})
    return _TILE_RUNNERS[kernels]


# The FC12 pre-zeroing streams, by device index; every MoE layer uses the same one.
_FC12_PREZERO_STREAMS: Dict[int, torch.cuda.Stream] = {}


def fc12_prezero_stream() -> torch.cuda.Stream:
    """The FC12 pre-zeroing stream of the current device."""
    device = torch.cuda.current_device()
    stream = _FC12_PREZERO_STREAMS.get(device)
    if stream is None:
        stream = torch.cuda.Stream()
        _FC12_PREZERO_STREAMS[device] = stream
    return stream


def zero_on_side_stream(zeroed: Fc12ZeroedOutput, fork_event: torch.cuda.Event) -> None:
    """Zero ``zeroed`` on the pre-zeroing stream once ``fork_event`` (recorded on the stream that
    allocated it, after the allocation) completes, and record ``zeroed.ready`` there."""
    with torch.cuda.stream(fc12_prezero_stream()):
        fork_event.wait()
        zeroed.buffer.zero_()
        zeroed.ready.record()


def _wait(event: Optional[torch.cuda.Event]) -> None:
    if event is not None:
        event.wait()


class K3RoutedExperts(nn.Module):
    """One MoE layer's routed experts on this rank (see the module docstring).

    ``mapping``: the routed experts' mapping (``moe_tp_size`` x ``moe_ep_size`` over the TP
    group). ``aux_stream``: the stream the CUTEDSL output memset forks to. ``max_chunk_tokens``:
    rows per launch chain (``moe_max_num_tokens``). ``sm_reserve``, ``die_major``,
    ``die_sched_min_tokens``: FC12 constants of the target (see the module docstring).
    """

    def __init__(
        self,
        *,
        kernels: str,
        num_experts: int,
        top_k: int,
        make_weights_spec: Callable[..., K3CuteDslNvfp4WeightsSpec],
        hidden_size: int,
        intermediate_size: int,
        launch_sm: int,
        mapping: Mapping,
        layer_idx: int,
        situ_beta: float,
        situ_linear_beta: float,
        aux_stream: Optional[torch.cuda.Stream],
        max_chunk_tokens: int,
        sm_reserve: int = 0,
        die_major: bool = False,
        die_sched_min_tokens: Optional[int] = None,
    ) -> None:
        super().__init__()
        if kernels not in KERNEL_SETS:
            raise ValueError(f"Kimi K3 routed experts run {KERNEL_SETS}, not {kernels!r}")
        fc12 = kernels == "CUTEDSL_FC12"
        if fc12 and (launch_sm != 107 or get_sm_version() != 107):
            raise ValueError("CUTEDSL_FC12 runs on SM107 only")
        if launch_sm == 107 and not IS_CUTLASS_DSL_RUBIN_AVAILABLE:
            raise ValueError(f"{kernels} on SM107 requires the Rubin CuTe DSL helpers")
        if not fc12 and (sm_reserve or die_major or die_sched_min_tokens is not None):
            raise ValueError("the SM reserve and die-major options apply to CUTEDSL_FC12 only")
        if die_sched_min_tokens is not None and not die_major:
            raise ValueError("die-local tile claiming needs die-major expert weights")
        if sm_reserve < 0:
            raise ValueError(f"sm_reserve must be non-negative, got {sm_reserve}")
        if mapping.enable_attention_dp and mapping.tp_size > 1:
            raise NotImplementedError(
                "Kimi K3 CuTe DSL routed experts take the tokens of their own rank only "
                "(no attention-DP dispatch)"
            )
        self.kernels = kernels
        self._use_rubin = launch_sm == 107
        self.layer_idx = layer_idx
        self.top_k = top_k
        self.hidden_size = hidden_size
        self.situ_beta, self.situ_linear_beta = float(situ_beta), float(situ_linear_beta)
        self.moe_ep_size = mapping.moe_ep_size
        self.max_chunk_tokens = max(1, int(max_chunk_tokens))
        self.sm_reserve = int(sm_reserve)
        self.die_major = bool(die_major)
        self.die_sched_min_tokens = die_sched_min_tokens
        self.backend = K3Nvfp4Experts(
            num_experts=num_experts,
            weights_spec=make_weights_spec(
                hidden_size, intermediate_size, tp_size=mapping.moe_tp_size
            ),
            expected_layout=k3_expert_weight_layout(
                kernels, hidden_size, intermediate_size, mapping.moe_tp_size, launch_sm
            ),
            tp_size=mapping.moe_tp_size,
            tp_rank=mapping.moe_tp_rank,
            ep_size=mapping.moe_ep_size,
            ep_rank=mapping.moe_ep_rank,
        )
        self.dwdp_manager = None
        self.enable_dwdp = False
        self._decide_dwdp()
        if self.enable_dwdp and self.die_major:
            raise NotImplementedError(
                "die-major expert weights do not combine with DWDP, which rebinds the weights"
            )
        self.backend.create_weights()
        self._aux_stream = aux_stream
        self._main_event = torch.cuda.Event()
        self._memset_event = torch.cuda.Event()
        # Signals that a pre-zeroed output of this layer is zero.
        self.zeroed_ready_event = torch.cuda.Event() if fc12 else None

    def _decide_dwdp(self) -> None:
        """Under a DWDP manager, store only this rank's range of its expert partition and register
        the layer; DWDP widens the range to all experts once it is set up."""
        from tensorrt_llm._torch.pyexecutor.dwdp import get_global_dwdp_manager

        manager = get_global_dwdp_manager()
        if manager is None:
            return
        start, end = manager.expert_partition(self.backend.num_experts).range_of(manager.dwdp_rank)
        self.backend.set_expert_range(start, end)
        self.dwdp_manager = manager
        self.enable_dwdp = True
        manager.add_layer(layer_idx=self.layer_idx)

    @property
    def consumes_sort_tables(self) -> bool:
        """Whether the kernels can run on tables a routing kernel wrote (no slot remap)."""
        return self.backend.num_slots == self.backend.num_experts

    def post_load_weights(self) -> None:
        """Re-home the expert weights die-major where the target asks for it (and measure the
        SM -> die table for die-local claiming), ahead of CUDA graph capture."""
        if self.die_major:
            self.backend.place_die_alternating(
                measure_sm_dies=self.die_sched_min_tokens is not None
            )

        self.cache_derived_state()

    def cache_derived_state(self) -> None:
        # DWDP may still own zero-sized placeholders until the next wait_and_bind.
        if self.enable_dwdp:
            self.backend._invalidate_binding()
        else:
            self.backend.bind_weights()

    # ------------------------------------------------------------------
    # Output and FC12 counters zeroed ahead of a forward.
    # ------------------------------------------------------------------
    def new_zeroed_output(self, num_tokens: int, device: torch.device) -> Fc12ZeroedOutput:
        """Allocate, on the current stream, the output and FC12 counters of a forward of
        ``num_tokens`` tokens (not zeroed yet; see :func:`zero_on_side_stream`)."""
        if self.zeroed_ready_event is None:
            raise RuntimeError("a pre-zeroed output serves the CUTEDSL_FC12 kernels only")
        counter_words = fc12_counter_words(
            self.backend.expert_size_per_partition,
            num_tokens,
            self.top_k,
            die_sched=self.die_sched_min_tokens is not None,
        )
        out_elems = num_tokens * self.hidden_size
        # BF16 pairs per int32 word; the counters start on a 128-byte line.
        out_words = -(-(-(-out_elems // 2)) // 32) * 32
        buffer = torch.empty(out_words + counter_words, dtype=torch.int32, device=device)
        output = (
            buffer[:out_words].view(torch.bfloat16)[:out_elems].view(num_tokens, self.hidden_size)
        )
        return Fc12ZeroedOutput(buffer, output, buffer[out_words:], self.zeroed_ready_event)

    # ------------------------------------------------------------------
    # Input quantization.
    # ------------------------------------------------------------------
    def quantize_input(self, x: Union[torch.Tensor, Fp4QuantizedTensor]):
        """``(x, x_sf)``: packed E2M1 ``[M, H / 2]`` and linear E4M3 block scales ``[M, H / 16]``
        of ``x`` (BF16, quantized against ``fc31_input_scale``; or an unswizzled
        ``Fp4QuantizedTensor`` produced upstream with the same scale)."""
        rows = x.shape[0]
        if isinstance(x, Fp4QuantizedTensor):
            assert not x.is_sf_swizzled, "the routed experts take linear (unswizzled) block scales"
            x, x_sf = x.fp4_tensor, x.scaling_factor
        else:
            x, x_sf = fp4_quantize(x, self.backend.fc31_input_scale, SF_VEC_SIZE, False, False)
        return x, x_sf.view(rows, -(-self.hidden_size // SF_VEC_SIZE))

    def _aux(self) -> torch.cuda.Stream:
        if self._aux_stream is None:
            self._aux_stream = torch.cuda.Stream()
        return self._aux_stream

    # ------------------------------------------------------------------
    # Forward.
    # ------------------------------------------------------------------
    def forward(
        self,
        x: Union[torch.Tensor, Fp4QuantizedTensor],
        router_logits: torch.Tensor,
        *,
        route: Route,
        routing: Optional[SortedRouting] = None,
        input_ready_event: Optional[torch.cuda.Event] = None,
        zeroed_output: Optional[Fc12ZeroedOutput] = None,
        all_rank_num_tokens: Optional[List[int]] = None,
    ) -> torch.Tensor:
        """This rank's routed output ``[M, hidden]`` (BF16) of ``x`` (``[M, hidden]`` BF16 or
        NVFP4), routed by ``routing`` or else by ``route`` on ``router_logits``.

        ``input_ready_event``: ``x`` is written on another stream, joined after the routing and
        before the first read of ``x``. ``zeroed_output``: the FC12 output and counters zeroed
        ahead of this forward (:meth:`new_zeroed_output`); joined before the kernels and used
        where the forward is one FC12 launch of its shape, otherwise dropped.
        """
        if (
            routing is not None
            and routing.sort_tables is not None
            and not self.consumes_sort_tables
        ):
            raise ValueError("sort tables of a routing need experts without a slot remap")
        if self.enable_dwdp:
            self.dwdp_manager.wait_and_bind(self.backend, self.layer_idx)
        try:
            if self.enable_dwdp:
                self.backend.bind_dwdp_weights()
            return self._forward_chunked(
                x,
                router_logits,
                route,
                routing,
                input_ready_event,
                zeroed_output,
                all_rank_num_tokens,
            )
        finally:
            if self.enable_dwdp:
                self.dwdp_manager.finish_layer(self.layer_idx)

    def _forward_chunked(
        self, x, router_logits, route, routing, input_ready_event, zeroed, all_rank_num_tokens
    ):
        num_tokens = router_logits.shape[0]
        rows = max(all_rank_num_tokens) if self.enable_dwdp and all_rank_num_tokens else num_tokens
        num_chunks = max(1, -(-rows // self.max_chunk_tokens))
        if num_chunks == 1:
            return self._forward_chunk(x, router_logits, route, routing, input_ready_event, zeroed)
        if routing is not None:
            raise RuntimeError("a caller routing covers one launch chain, not several")
        _wait(input_ready_event)
        if zeroed is not None:
            zeroed.ready.wait()
        base, extra = divmod(num_tokens, num_chunks)
        sizes = [base + 1] * extra + [base] * (num_chunks - extra)
        if isinstance(x, Fp4QuantizedTensor):
            x_chunks = [
                Fp4QuantizedTensor(codes, scales, is_sf_swizzled=False)
                for codes, scales in zip(
                    x.fp4_tensor.split(sizes), x.scaling_factor.view(num_tokens, -1).split(sizes)
                )
            ]
        else:
            x_chunks = x.split(sizes)
        outs = [
            self._forward_chunk(xc, lc, route, None, None, None)
            for xc, lc in zip(x_chunks, router_logits.split(sizes))
        ]
        return torch.cat(outs)

    def _forward_chunk(self, x, router_logits, route, routing, input_ready_event, zeroed):
        """Route (reads only the router logits), join ``x``'s stream, quantize, run."""
        if routing is None:
            routing = route(
                router_logits, self.backend.slot_start, self.backend.expert_size_per_partition
            )
        _wait(input_ready_event)
        x_q, x_sf = self.quantize_input(x)
        return self._run_tuned(
            x_q,
            x_sf,
            routing.token_selected_experts,
            routing.token_final_scales,
            routing.sort_tables,
            zeroed,
        )

    def _take_zeroed(self, zeroed: Optional[Fc12ZeroedOutput], num_tokens: int):
        """``(output, counters)`` of ``zeroed`` where it serves this forward's FC12 launch (it is
        joined either way), else ``(None, None)``."""
        if zeroed is None:
            return None, None
        zeroed.ready.wait()
        if self.kernels != "CUTEDSL_FC12" or tuple(zeroed.output.shape) != (
            num_tokens,
            self.hidden_size,
        ):
            return None, None
        return zeroed.output, zeroed.counters

    def _run_tuned(self, x, x_sf, ids, scales, tables: Optional[SortTables], zeroed):
        """The AutoTuner's routing tile for this shape, then the kernel chain at it (on ``tables``
        where they are at that tile). The AutoTuner's profiling launches run on their own
        tensors; only the final launch takes the pre-zeroed counters."""
        b = self.backend
        num_tokens = scales.size(0)
        moe_output, counters = self._take_zeroed(zeroed, num_tokens)
        if moe_output is None:
            moe_output = torch.empty(
                (num_tokens, self.hidden_size), dtype=torch.bfloat16, device=x.device
            )
        if ids.size(0) == 0:
            return moe_output
        inputs = [x, ids, scales, x_sf, moe_output, b.bound_weights]
        fc12 = self.kernels == "CUTEDSL_FC12"
        from tensorrt_llm._torch.autotuner import AutoTuner

        runner = _tile_runner_class(self.kernels)(
            forward_impl=self._run,
            num_experts=b.num_slots,
            top_k=ids.size(-1),
            num_local_experts=b.expert_size_per_partition,
            local_expert_offset=b.slot_start,
            workload_identity=(
                (int(ActivationType.SiTu), self.situ_beta, self.situ_linear_beta) if fc12 else None
            ),
        )
        _, tactic = AutoTuner.get().choose_one(
            TILE_TUNER_KEYS[self.kernels], [runner], runner.get_tuning_config(), inputs
        )
        tile_size = runner.tile_size_of(tactic)
        # K3 builds a fresh runner per call. Its inner tactics already match these routing tables.
        runner.executed_tile = tile_size
        if tables is not None and tile_size == tables.tile_size:
            return self._run(
                *inputs, tile_size=tile_size, sort_tables=tables, zeroed_counters=counters
            )
        return self._run(*inputs, tile_size=tile_size, zeroed_counters=counters)

    def _run(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        scales: torch.Tensor,
        x_sf: torch.Tensor,
        moe_output: torch.Tensor,
        weights: NvFp4WeightView,
        enable_alltoall: bool = False,
        tile_size: int = 128,
        sort_tables: Optional[SortTables] = None,
        zeroed_counters: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """The kernel chain at ``tile_size`` (on ``sort_tables`` if given, else ``moe_sort``)."""
        del enable_alltoall
        top_k = ids.size(1)
        offset, num_local = weights.slot_start, weights.expert_size_per_partition
        if sort_tables is not None:
            assert sort_tables.tile_size == tile_size
            outs = sort_tables.outputs
        else:
            outs = MoeSortOutputs(
                *moe_sort(
                    token_selected_experts=ids,
                    token_final_scales=scales,
                    num_experts=self.backend.num_slots,
                    top_k=top_k,
                    local_expert_offset=offset,
                    local_num_experts=num_local,
                    tile_tokens_dim=tile_size,
                )
            )
        if self.kernels == "CUTEDSL_FC12":
            return k3_fc12_experts(
                x,
                x_sf,
                weights,
                self.backend.fc2_input_scale,
                outs,
                scales,
                moe_output,
                num_experts=self.backend.num_slots,
                tile_size=tile_size,
                ep_size=self.moe_ep_size,
                situ_beta=self.situ_beta,
                situ_linear_beta=self.situ_linear_beta,
                reserved_sms=self.sm_reserve,
                die_sched_min_tokens=self.die_sched_min_tokens,
                zeroed_counters=zeroed_counters,
            )
        return cute_dsl_grouped_gemm_nvfp4_experts(
            x,
            x_sf,
            weights,
            self.backend.fc2_input_scale,
            outs,
            scales,
            moe_output,
            num_experts=self.backend.num_slots,
            tile_size=tile_size,
            ep_size=self.moe_ep_size,
            situ_beta=self.situ_beta,
            situ_linear_beta=self.situ_linear_beta,
            use_rubin=self._use_rubin,
            memset_stream=self._aux(),
            main_event=self._main_event,
            memset_event=self._memset_event,
        )


__all__ = [
    "FC12_TILE_SIZES",
    "Fc12ZeroedOutput",
    "K3Nvfp4Experts",
    "K3RoutedExperts",
    "KERNEL_SETS",
    "SortTables",
    "SortedRouting",
    "fc12_prezero_stream",
    "zero_on_side_stream",
]
