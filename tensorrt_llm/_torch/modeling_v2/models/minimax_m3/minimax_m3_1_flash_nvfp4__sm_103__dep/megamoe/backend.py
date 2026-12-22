# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MegaMoE CuTe DSL backend of this ModelCore: its launch buckets, its expert placement, and the decode inputs and
outputs the layer's kernels write and read in place.

`DepMegaMoe` is the stock `TrtllmCutedslMegaMoeNvfp4Impl` (its class swapped at install, before the MoE layers
create their weights) with:

* Buckets: the adaptive `max_tokens_per_rank` ladder of `plan.megamoe_rungs`, so a decode step pads to the next
  multiple of 16 rows instead of to the stock 256-row rung. The ladder depends only on rank-identical limits, so every
  EP rank builds the same one.
* Expert placement: at 16 ranks each MoE layer's slots hold the experts `plan.expert_placement` names, loaded in that
  order (`initial_local_expert_ids`); the launch maps routed experts to their slots (the stock static-placement path,
  `maps_expert_slots`), and the routing kernels below write slot ids. The 32-rank deployment keeps the contiguous
  placement.
* NVFP4 activation in place (`solopt_direct_activation_dest`, `solopt_offer_nvfp4_input`): the layer's pre-MoE
  add + RMSNorm writes this rank's NVFP4 rows straight into the staging of the bucket the next launch selects and
  offers them; `quantize_input` returns them for the very activation they were written for, and the launch copies
  nothing. Any other activation is quantized as stock.
* Routes in place (`m31_route_stage`, `m31_router_chain_stage`): the layer's routing kernels
  (`layers.kernels.m31_gen_fuse.route_stage`, `layers.kernels.m31_router_chain.stage`) write the bucket's slot ids
  and weights (the padded tail and the dropped padding rows as -1 / 0) into its staging; the scheduler passes the
  handed-out view on unconverted (`routes_handed_out`), and the launch takes the routes as handed out even where the
  scheduler replaced them. `routing.DepRoutingMethod` calls `m31_route_stage` where the scheduler routes, and the
  decoder layer calls `m31_router_chain_stage` before the MoE.
* Deferred top-k reduce (`m31_request_deferred_topk_reduce`, `m31_take_deferred_topk_reduce`): a single-chunk BF16
  launch leaves its top-k reduce to the layer, which reduces the pre-reduced plane together with the shared-expert add
  and the next boundary norm. The plane comes with the launch's epoch arrival words: the reader waits for them
  (`comm.wait_epoch_arrivals`) before it reads the plane, and reduces it before this rank writes the next launch's
  inputs.

Every hook keeps the stock behaviour for what it does not serve, so a hook that declines costs a copy or a launch,
never a value.
"""

from __future__ import annotations

import dataclasses
from typing import List, Optional, Tuple

import torch

from tensorrt_llm._torch.autotuner import AutoTuner
from tensorrt_llm._torch.moe import live_rows
from tensorrt_llm._torch.moe.custom_ops.cute_dsl_megamoe_custom_op import (
    megamoe_activation_sf_bytes_per_row,
)
from tensorrt_llm._torch.moe.fused_moe.mega_moe.mega_moe_cute_dsl import (
    TrtllmCutedslMegaMoeNvfp4Impl,
    _is_staging_view,
    _QuantizedRows,
    _slot_table,
)

from .kernel import epoch_arrival_offset_of


def _take_nvfp4_offer(
    offered: Tuple[torch.Tensor, torch.Tensor, torch.Tensor], x: torch.Tensor
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """The offered (values, scales) rows for `x` when `x` is the offered activation or a row prefix of it (same
    address, row pitch and width), else None. The offer is single use: the next `quantize_input` of the layer pops
    it, so it can only pair with the activation of the same layer call."""
    source, x_fp4, x_sf = offered
    n = int(x.shape[0])
    if not (
        x.dim() == 2
        and source.dim() == 2
        and x.dtype == source.dtype
        and x.shape[1] == source.shape[1]
        and x_fp4.shape[-1] == x.shape[1] // 2
        and x_sf.shape[-1] == megamoe_activation_sf_bytes_per_row(int(x.shape[1]))
        and 0 < n <= min(int(source.shape[0]), int(x_fp4.shape[0]), int(x_sf.shape[0]))
        and x.data_ptr() == source.data_ptr()
        and x.stride() == source.stride()
    ):
        return None
    return x_fp4[:n], x_sf[:n]


class DepMegaMoe(TrtllmCutedslMegaMoeNvfp4Impl):
    """`TrtllmCutedslMegaMoeNvfp4Impl` with this ModelCore's buckets, placement and in-place decode inputs and
    outputs (module docstring). Built by class swap (`adopt_backend`)."""

    def adopt(self, rungs: Tuple[int, ...], slot_expert_order: Optional[Tuple[int, ...]]) -> None:
        """Take this ModelCore's ladder and placement; before `create_weights` (the symmetric providers are sized
        per bucket and the weights load per slot)."""
        if self._weights_created:
            raise RuntimeError(
                f"MoE layer {self.layer_idx}: the MegaMoE backend created its weights before this ModelCore set its "
                "launch buckets and expert placement"
            )
        if self.combine_format != "bf16":
            raise ValueError(
                f"MoE layer {self.layer_idx}: this ModelCore's MegaMoE kernel ends with the epoch tail, which takes "
                f"the BF16 combine only; the backend's combine format is {self.combine_format!r}"
            )
        self._maxt_buckets = list(rungs)
        self._dep_slot_expert_order = slot_expert_order
        self._dep_slot_table: Optional[torch.Tensor] = None
        self._dep_nvfp4_offer: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
        self._dep_defer_rows: Optional[int] = None
        self._dep_last_launch: Optional[Tuple[torch.Tensor, int]] = None
        self._dep_chain_staged: Optional[Tuple[torch.Tensor, int, int, int]] = None
        if slot_expert_order is not None:
            order = list(slot_expert_order)
            if self.num_experts % self.ep_size or sorted(order) != list(range(self.num_experts)):
                raise ValueError(
                    f"MoE layer {self.layer_idx}: the expert placement is not a permutation of the "
                    f"{self.num_experts} experts over {self.ep_size} ranks"
                )
            self.initial_global_assignments = order
            self.initial_local_expert_ids = order[self.slot_start : self.slot_end]

    # --- Expert placement ---

    def m31_slot_of_expert(self) -> Optional[torch.Tensor]:
        """The int32 expert -> slot table [E] of this layer's placement (one copy per expert), the one the launch and
        the routing kernels use; None for the contiguous placement. A normal (not inference) tensor at a fixed address,
        built once."""
        if self._dep_slot_expert_order is None:
            return None
        if self._dep_slot_table is None:
            with torch.inference_mode(False):
                self._dep_slot_table = _slot_table(list(self._dep_slot_expert_order)).to(
                    torch.device("cuda", torch.cuda.current_device())
                )
        return self._dep_slot_table

    def _make_slot_table(self) -> Optional[torch.Tensor]:
        self._replicated = False
        return self.m31_slot_of_expert()

    def _check_route_operands(
        self,
        launch_max_T: int,
        device,
        live_word: Optional[torch.Tensor],
        slot_of_expert: Optional[torch.Tensor],
        expert_counts: Optional[torch.Tensor],
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """The (live-row word, slot table) the staged routes are written with: the bucket's padding drop and this
        layer's placement, which is what the launch reads them as. A caller's operands must be those very tensors."""
        word = self.m31_live_row_word(launch_max_T, device)
        table = self.m31_slot_of_expert()
        if live_word is not None and (word is None or live_word.data_ptr() != word.data_ptr()):
            raise ValueError("the MegaMoE route staging reads the bucket's own live-row word")
        if slot_of_expert is not None and slot_of_expert is not table:
            raise ValueError(
                "the MegaMoE route staging writes the slots of this layer's own placement"
            )
        if expert_counts is not None:
            raise ValueError("the MegaMoE route staging counts no routes")
        return word, table

    # --- NVFP4 activation in place ---

    def _next_launch_bucket(
        self, rows: int, all_rank_num_tokens: Optional[List[int]], moe_max_num_tokens: int
    ) -> Optional[Tuple[int, int]]:
        """(this rank's tokens, the bucket) of the next single-chunk launch over `rows` input rows, from the same
        rank-identical counts the fused-communication scheduler hands `set_adaptive_launch_tokens`; None when that
        launch is not a predictable single chunk."""
        if self.tactic_autotune and AutoTuner.get().is_tuning_mode:
            return None
        if self.ep_size > 1 and self._symm_provider is None:
            return None
        if all_rank_num_tokens is not None:
            counts = [int(v) for v in all_rank_num_tokens]
            if not counts or not 0 <= self.ep_rank < len(counts):
                return None
            num_tokens, chunk_max = counts[self.ep_rank], max(counts)
        else:
            num_tokens, chunk_max = int(rows), None
        # The scheduler runs one chunk iff max(all_rank_num_tokens) (or rows) <= moe_max_num_tokens.
        if not 0 < num_tokens <= rows or max(chunk_max or 0, num_tokens) > int(moe_max_num_tokens):
            return None
        try:
            bucket = self._select_launch_max_tokens(chunk_max)
        except RuntimeError:
            return None
        if num_tokens > bucket or self._may_read_inputs_in_place(num_tokens, bucket):
            return None
        return num_tokens, bucket

    def solopt_direct_activation_dest(
        self,
        *,
        rows: int,
        all_rank_num_tokens: Optional[List[int]],
        moe_max_num_tokens: int,
        device,
        output_dtype: torch.dtype,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Rows [0, n) of the staging `activation` / `activation_sf` buffers the next single-chunk `run_moe` on
        `rows` input rows stages into (n = this rank's token count), or None when that run is not predictable here.
        `run_moe` still selects the bucket itself and launches the rows only as `quantize_input` handed them over,
        so a wrong prediction costs a copy, never bytes. A producer writing here does so after this rank's previous
        MegaMoE launch in stream order, as the stock staging copy does."""
        launch = self._next_launch_bucket(rows, all_rank_num_tokens, moe_max_num_tokens)
        if launch is None:
            return None
        num_tokens, bucket = launch
        bufs = self._acquire_buffers(
            top_k=int(self.routing_method.experts_per_token),
            hidden=self.hidden_size,
            device=device,
            output_dtype=output_dtype,
            launch_max_T=bucket,
        )
        return bufs.activation[:num_tokens], bufs.activation_sf[:num_tokens]

    def solopt_offer_nvfp4_input(
        self, source: torch.Tensor, x_fp4: torch.Tensor, x_sf: torch.Tensor
    ) -> None:
        """Hand the next `quantize_input` the NVFP4 quantization of `source` from upstream (bitwise
        `fp4_quantize`'s: uint8 values [n, hidden / 2], linear E4M3 scales [n, hidden / 16]). Taken only for
        `source` or a row prefix of it; anything else quantizes as stock. The strong reference keeps `source`'s
        memory from being reused while the offer is pending."""
        self._dep_nvfp4_offer = (source, x_fp4, x_sf)

    def quantize_input(self, x, *, post_quant_comm: bool = False, reserved_sms: int = 0, **kwargs):
        offered, self._dep_nvfp4_offer = self._dep_nvfp4_offer, None
        if offered is not None and isinstance(x, torch.Tensor) and x.shape[0] > 0:
            taken = _take_nvfp4_offer(offered, x)
            if taken is not None:
                x_fp4, x_sf = taken
                rows = int(x.shape[0])
                bucket = self._select_launch_max_tokens(self._active_launch_max_tokens)
                output_dtype = self._active_launch_output_dtype or self.dtype or torch.bfloat16
                if rows <= bucket:
                    bufs = self._acquire_buffers(
                        top_k=int(self.routing_method.experts_per_token),
                        hidden=self.hidden_size,
                        device=x.device,
                        output_dtype=output_dtype,
                        launch_max_T=bucket,
                    )
                    if _is_staging_view(x_fp4, bufs.activation, rows) and _is_staging_view(
                        x_sf, bufs.activation_sf, rows
                    ):
                        # The launch finds its activation staged and copies nothing.
                        self._quantized_into = _QuantizedRows(x_fp4, x_sf, bufs.activation, rows)
                return x_fp4, x_sf
        return TrtllmCutedslMegaMoeNvfp4Impl.quantize_input(
            self, x, post_quant_comm=post_quant_comm, reserved_sms=reserved_sms, **kwargs
        )

    # --- Routes in place ---

    def _m31_route_buffers(
        self,
        rows: int,
        top_k: int,
        chunk_max_tokens: Optional[int],
        output_dtype: Optional[torch.dtype],
        device,
    ) -> Optional[Tuple[int, torch.Tensor, torch.Tensor]]:
        """(bucket max_T, int64 slot ids [max_T, k], fp32 weights [max_T, k]) staging of the bucket the next
        `run_moe` launches for `rows` rows (the same `_select_launch_max_tokens(chunk_max_tokens)` pick), or None
        when the route staging cannot be used."""
        if self.ep_size <= 1 or not self._weights_created:
            return None
        if self.tactic_autotune and AutoTuner.get().is_tuning_mode:
            return None
        if top_k != self.routing_method.experts_per_token:
            return None
        try:
            launch_max_T = self._select_launch_max_tokens(chunk_max_tokens)
        except RuntimeError:
            return None
        if rows <= 0 or rows > launch_max_T or self._may_read_inputs_in_place(rows, launch_max_T):
            return None
        if output_dtype is None:
            output_dtype = self.dtype or torch.bfloat16
        bufs = self._acquire_buffers(
            top_k=top_k,
            hidden=self.hidden_size,
            device=device,
            output_dtype=output_dtype,
            launch_max_T=launch_max_T,
        )
        idx_buf, w_buf = bufs.topk_idx_local, bufs.topk_weights
        if not (
            idx_buf.dtype == torch.int64
            and tuple(idx_buf.shape) == (launch_max_T, top_k)
            and idx_buf.is_contiguous()
            and w_buf.dtype == torch.float32
            and tuple(w_buf.shape) == (launch_max_T, top_k)
            and w_buf.is_contiguous()
        ):
            return None
        return launch_max_T, idx_buf, w_buf

    def m31_live_row_word(self, launch_max_T: int, device) -> Optional[torch.Tensor]:
        """The forward's live-row word when the bucket's kernel drops the rows of padding requests (their routes are
        staged as -1 / 0), else None (every row is live)."""
        if launch_max_T not in self._padding_drop_buckets:
            return None
        return live_rows.current_word(device)

    def _hand_out_routes(
        self, launch_max_T: int, rows: int, idx_buf: torch.Tensor, w_buf: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Hand the routes staged in the bucket's buffers to the next `run_moe`; returns the (slot ids [rows, k],
        weights [rows, k]) views to pass as its routes."""
        if idx_buf.shape[0] != launch_max_T or not 0 < rows <= launch_max_T:
            raise ValueError(f"routes of {rows} rows staged in a {idx_buf.shape[0]}-row bucket")
        ids = idx_buf[:rows]
        self._handed_out_route_staging = (ids, idx_buf)
        return ids, w_buf[:rows]

    def m31_router_chain_stage(
        self,
        x: torch.Tensor,
        split_weight: torch.Tensor,
        bias: torch.Tensor,
        top_k: int,
        routed_scaling_factor: float,
        chunk_max_tokens: Optional[int],
        output_dtype: Optional[torch.dtype],
        live_word: Optional[torch.Tensor] = None,
        slot_of_expert: Optional[torch.Tensor] = None,
        expert_counts: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Compute the router logits of `x` [T, hidden] (bf16) with the gate's BF16 split weight and, in the same
        launch, route them into the staging `m31_route_stage` would write (`layers.kernels.m31_router_chain`:
        bitwise cuBLAS's logits and the route stage's ids and weights). Returns the fp32 logits [T, E], with which the
        next `m31_route_stage` launches nothing, or None (nothing launched)."""
        from ..layers.kernels import m31_router_chain

        self._dep_chain_staged = None
        rows = int(x.shape[0])
        staging = self._m31_route_buffers(rows, top_k, chunk_max_tokens, output_dtype, x.device)
        if staging is None:
            return None
        launch_max_T, idx_buf, w_buf = staging
        word, table = self._check_route_operands(
            launch_max_T, x.device, live_word, slot_of_expert, expert_counts
        )
        logits = m31_router_chain.stage(
            x,
            split_weight,
            bias,
            top_k,
            routed_scaling_factor,
            idx_buf,
            w_buf,
            live_word=word,
            slot_of_expert=table,
        )
        if logits is None:
            return None
        # Holding the logits keeps their memory from being handed to another tensor, so an address match in
        # m31_route_stage can only be them.
        self._dep_chain_staged = (logits, launch_max_T, rows, idx_buf.data_ptr())
        return logits

    def m31_route_stage(
        self,
        router_logits: torch.Tensor,
        bias: torch.Tensor,
        top_k: int,
        routed_scaling_factor: float,
        chunk_max_tokens: Optional[int],
        output_dtype: Optional[torch.dtype],
        live_word: Optional[torch.Tensor] = None,
        slot_of_expert: Optional[torch.Tensor] = None,
        expert_counts: Optional[torch.Tensor] = None,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Route `router_logits` [T, E] (the MiniMax-M3 routing, bitwise `noaux_tc`) straight into the staging of
        the bucket the next `run_moe` launches (the same `_select_launch_max_tokens(chunk_max_tokens)` pick),
        padded tail and dropped padding rows included, unless the router chain already did for these very logits.
        Returns the (int64 slot ids [T, k], fp32 weights [T, k]) views the launch takes as handed out, or None (the
        stock routing)."""
        from ..layers.kernels import m31_gen_fuse

        chained, self._dep_chain_staged = self._dep_chain_staged, None
        rows = int(router_logits.shape[0])
        staging = self._m31_route_buffers(
            rows, top_k, chunk_max_tokens, output_dtype, router_logits.device
        )
        if staging is None:
            return None
        launch_max_T, idx_buf, w_buf = staging
        word, table = self._check_route_operands(
            launch_max_T, router_logits.device, live_word, slot_of_expert, expert_counts
        )
        if not (
            chained is not None
            and chained[0].data_ptr() == router_logits.data_ptr()
            and tuple(chained[0].shape) == tuple(router_logits.shape)
            and chained[1:] == (launch_max_T, rows, idx_buf.data_ptr())
        ):
            m31_gen_fuse.route_stage(
                router_logits,
                bias,
                top_k,
                routed_scaling_factor,
                idx_buf,
                w_buf,
                rows,
                live_word=word,
                slot_of_expert=table,
            )
        return self._hand_out_routes(launch_max_T, rows, idx_buf, w_buf)

    def run_moe(self, ctx, *, workspace=None) -> torch.Tensor:
        # The scheduler passes the int64 slot ids the routing method handed out on unconverted (`routes_handed_out`);
        # where it replaced them, the launch takes the handed-out staging itself.
        handed_out = self._handed_out_route_staging
        routes = ctx.token_selected_experts
        if (
            handed_out is not None
            and routes is not None
            and tuple(routes.shape) == tuple(handed_out[0].shape)
        ):
            changes = {}
            if routes is not handed_out[0]:
                changes["token_selected_experts"] = handed_out[0]
            if ctx.x_sf is None:
                # The handed-out routes are slot ids already in the bucket's staging. The stock BF16 preparation
                # would map them as expert ids and stage them again, so the activation is quantized here
                # (`quantize_input`: the offered NVFP4 rows, else the stock quantization into the staging) and
                # the launch takes the routes as handed out.
                self._active_launch_output_dtype = ctx.output_dtype or self.dtype or torch.bfloat16
                changes["x"], changes["x_sf"] = self.quantize_input(ctx.x)
            if changes:
                ctx = dataclasses.replace(ctx, **changes)
        return TrtllmCutedslMegaMoeNvfp4Impl.run_moe(self, ctx, workspace=workspace)

    # --- Deferred top-k reduce ---

    def m31_request_deferred_topk_reduce(self, rows: int) -> bool:
        """Ask the next single-chunk launch of exactly `rows` rows to leave its top-k reduce to the caller, who takes
        the plane with `m31_take_deferred_topk_reduce` and reduces it before this rank writes the next launch's
        inputs. Returns whether the request stands; a launch over part of a chunked forward still runs its reduce, and
        then the take returns None."""
        self._dep_defer_rows = None
        self._pending_unreduced_slot = None
        if not (
            self.combine_format == "bf16"
            and not self.apply_topk_in_fc1
            and not self.tactic_autotune
            and rows > 0
            and self.supports_deferred_bf16_topk_reduce(rows)
        ):
            return False
        self._dep_defer_rows = int(rows)
        self._pending_unreduced_slot = [None]
        return True

    def m31_clear_deferred_topk_reduce(self) -> None:
        """Drop the request and whatever the launch recorded for it, without reducing; for a forward that failed under
        stream capture, whose launch never ran."""
        self._pending_unreduced_slot = None
        self._dep_defer_rows = None
        self._dep_last_launch = None

    def m31_take_deferred_topk_reduce(self):
        """The `layers.kernels.m31_moe_tail.DeferredTopkReduce` of the launch the last request deferred (its plane,
        the scores the reduce applies, and the launch's epoch arrival words), or None; clears the request."""
        from ..layers.kernels.m31_moe_tail import DeferredTopkReduce

        slot, self._pending_unreduced_slot = self._pending_unreduced_slot, None
        rows, self._dep_defer_rows = self._dep_defer_rows, None
        last, self._dep_last_launch = self._dep_last_launch, None
        unreduced = None if slot is None else slot[0]
        if unreduced is None or rows is None or last is None:
            return None
        if unreduced.topk_score is None or unreduced.combine_plane.shape[0] != rows:
            raise RuntimeError(
                f"MoE layer {self.layer_idx}: the deferred MegaMoE plane holds "
                f"{unreduced.combine_plane.shape[0]} rows, the request was {rows} rows with the scores applied in "
                "the reduce"
            )
        shared_workspace, launch_max_T = last
        offset = epoch_arrival_offset_of(
            world_size=self.ep_size,
            max_tokens_per_rank=launch_max_T,
            local_experts=self.compute_slot_count,
            hidden_size=self.hidden_size,
            topk=int(self.routing_method.experts_per_token),
        )
        if offset is None:
            raise RuntimeError(
                f"MoE layer {self.layer_idx}: no MegaMoE kernel of bucket {launch_max_T} recorded its epoch arrival "
                "words"
            )
        arrival = shared_workspace.view(torch.uint8)[offset : offset + 8].view(torch.int32)
        return DeferredTopkReduce(unreduced.combine_plane, unreduced.topk_score, arrival)

    def _launch_megamoe_kernel(self, **kwargs) -> torch.Tensor:
        # The deferred plane's arrival words are in this launch's shared workspace.
        self._dep_last_launch = (kwargs["shared_workspace"], int(kwargs["launch_max_T"]))
        return TrtllmCutedslMegaMoeNvfp4Impl._launch_megamoe_kernel(self, **kwargs)


def adopt_backend(
    backend: TrtllmCutedslMegaMoeNvfp4Impl,
    rungs: Tuple[int, ...],
    slot_expert_order: Optional[Tuple[int, ...]],
) -> DepMegaMoe:
    """Run `backend` as `DepMegaMoe` (the same object, its class swapped) with this ModelCore's ladder and
    placement."""
    if type(backend) is not TrtllmCutedslMegaMoeNvfp4Impl:
        raise RuntimeError(
            f"expected the stock MegaMoE CuTe DSL backend, got {type(backend).__name__}"
        )
    backend.__class__ = DepMegaMoe
    backend.adopt(rungs, slot_expert_order)
    return backend
