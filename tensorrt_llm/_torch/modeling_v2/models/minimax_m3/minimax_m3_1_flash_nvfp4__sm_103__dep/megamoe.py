# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MegaMoE CuteDSL backend of the sm_103 DEP target: its launch buckets, and its decode inputs written in place.

* Buckets (``apply_rungs``): each MoE layer's adaptive ``max_tokens_per_rank`` ladder is ``limits.megamoe_rungs`` of
  its per-rank cap, so a decode step pads to the next multiple of 16 rows (up to 160) instead of to the cap. The
  ladder is a function of rank-identical limits, so every EP rank builds the same one.
* Inputs (``DepMegaMoe``): at a single-chunk decode step the pre-MoE add + RMSNorm writes the routed experts' NVFP4
  activation straight into the rows of the launch bucket's staging (``staging_rows``, ``offer``), and the backend's
  one-launch route hook (``try_fused_route_quant``) routes the router logits into the bucket's expert ids and weights
  with the padded tail (``minimax_m31_dep_route_stage``: the MiniMax-M3 noaux_tc routing, bit for bit). The launch then
  finds both staged and copies nothing. Anything the hook does not serve (another tensor than the offered one, a
  multi-chunk or tuning launch, a static expert placement, a fused shared expert) leaves the stock routing and
  quantize, which write the same bytes.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Tuple

import torch

from tensorrt_llm._torch.moe import live_rows
from tensorrt_llm._torch.moe.fused_moe.impl_contract import MoEFusedRouteQuant
from tensorrt_llm._torch.moe.fused_moe.mega_moe import mega_moe_cute_dsl as _mega
from tensorrt_llm._torch.moe.fused_moe.mega_moe.mega_moe_cute_dsl import (
    TrtllmCutedslMegaMoeNvfp4Impl,
)
from tensorrt_llm._torch.moe.fused_moe.routing import MiniMaxM3MoeRoutingMethod
from tensorrt_llm.logger import logger

from .limits import DepLimits, megamoe_rungs

ROUTE_STAGE_OP = "minimax_m31_dep_route_stage"
# The routing kernel's bounds (csrc/routeStage.h).
ROUTE_MAX_EXPERTS = 128
ROUTE_MAX_TOPK = 32

_LOGGED: set = set()


def _log_once(key: str, message: str) -> None:
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(f"[M3.1 sm103 DEP] {message}")


def _backend(layer) -> Optional[TrtllmCutedslMegaMoeNvfp4Impl]:
    experts = getattr(getattr(layer, "block_sparse_moe", None), "experts", None)
    backend = getattr(experts, "backend", experts)
    return backend if isinstance(backend, TrtllmCutedslMegaMoeNvfp4Impl) else None


def route_stage_op():
    """The target's routing op when this build carries it, else None."""
    from . import native_ops

    return getattr(native_ops, ROUTE_STAGE_OP, None)


def install_kernel_class() -> None:
    """Make the MegaMoE op build this target's Blackwell kernel (``megamoe_kernel.DepBlackwellMegaMoeKernel``: the
    one-handshake routing exchange and the fc1 L2 prefetch) for the process. Call in the model's constructor before
    the base model builds its MoE layers, so every symmetric workspace is sized for that kernel on every rank."""
    from .megamoe_kernel import install_kernel_class as _install

    _install()


def apply_rungs(layers: Iterable[torch.nn.Module], limits: DepLimits) -> int:
    """Give each MegaMoE layer the ladder ``megamoe_rungs`` of its per-rank cap; returns how many layers took it. Run
    right after the model is built, on every rank in the same order: a layer whose symmetric buffers already exist
    rebuilds them for the new buckets (a collective rendezvous, cached across layers). Raises unless
    ``install_kernel_class`` ran first."""
    from .megamoe_kernel import kernel_class_installed

    if not kernel_class_installed():
        raise RuntimeError(
            "the sm_103 DEP target must install its MegaMoE kernel (megamoe.install_kernel_class) before the "
            "base model builds its MoE layers"
        )
    count = 0
    for layer in layers:
        backend = _backend(layer)
        if backend is None:
            continue
        cap = int(backend._maxt_buckets[-1])
        rungs = list(megamoe_rungs(cap))
        if cap != limits.megamoe_per_rank_cap:
            _log_once(
                f"cap {cap}",
                f"MegaMoE per-rank cap {cap} differs from the engine limits' "
                f"{limits.megamoe_per_rank_cap}; the ladder follows the backend's cap",
            )
        if list(backend._maxt_buckets) != rungs:
            backend._maxt_buckets = rungs
            if backend._weights_created and backend.ep_size > 1 and backend._symm_providers:
                backend._alloc_symm_provider()
        count += 1
    if count:
        _log_once("rungs", f"MegaMoE launch buckets {rungs} on {count} MoE layers")
    return count


def _row_prefix_of(x: torch.Tensor, source: torch.Tensor, rows: int) -> bool:
    """Whether ``x`` is rows [0, rows) of ``source`` (same address, width and row pitch)."""
    return (
        x.dim() == 2
        and source.dim() == 2
        and x.dtype == source.dtype
        and x.shape[1] == source.shape[1]
        and 0 < rows == x.shape[0] <= source.shape[0]
        and x.data_ptr() == source.data_ptr()
        and x.stride() == source.stride()
    )


class DepMegaMoe(TrtllmCutedslMegaMoeNvfp4Impl):
    """``TrtllmCutedslMegaMoeNvfp4Impl`` whose decode inputs are written in place (module docstring)."""

    def staging_rows(
        self,
        rows: int,
        all_rank_num_tokens: Optional[List[int]],
        moe_max_num_tokens: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """The (values, scales) rows of the launch bucket's staging the next ``run_moe`` on ``rows`` input rows reads
        its NVFP4 activation from, or None when that launch is not a predictable single chunk.

        The bucket is chosen from the same rank-identical counts the fused-comm scheduler hands
        ``set_adaptive_launch_tokens`` (max(all_rank_num_tokens), None for the full bucket), through the same
        ``_select_launch_max_tokens``, so the rows written here are the ones that launch reads."""
        if self.tactic_autotune or not self._weights_created:
            return None
        if self._shared_expert is not None or self._slot_of_expert is not None:
            return None
        if self.ep_size > 1 and self._symm_provider is None:
            return None
        hidden = self.hidden_size
        if _mega.megamoe_activation_sf_bytes_per_row(hidden) != hidden // 16:
            return None
        if all_rank_num_tokens:
            counts = [int(v) for v in all_rank_num_tokens]
            if not 0 <= self.ep_rank < len(counts):
                return None
            num_tokens, chunk_max = counts[self.ep_rank], max(counts)
        else:
            num_tokens, chunk_max = int(rows), None
        if not 0 < num_tokens <= rows or max(chunk_max or 0, num_tokens) > int(moe_max_num_tokens):
            return None
        bucket = self._select_launch_max_tokens(chunk_max)
        if num_tokens > bucket or bucket in self._genphase_direct_input_buckets:
            return None
        bufs = self._acquire_buffers(
            top_k=int(self.routing_method.experts_per_token),
            hidden=hidden,
            device=device,
            output_dtype=dtype,
            launch_max_T=bucket,
        )
        return bufs.activation[:num_tokens], bufs.activation_sf[:num_tokens]

    def offer(self, source: torch.Tensor, x_fp4: torch.Tensor, x_sf: torch.Tensor) -> None:
        """Hand the next route hook the NVFP4 rows ``x_fp4`` / ``x_sf`` an upstream kernel wrote for ``source`` into
        the staging (``staging_rows``)."""
        self.__dict__["_dep_offer"] = (source, x_fp4, x_sf)

    def clear_offer(self) -> None:
        self.__dict__.pop("_dep_offer", None)

    def _route_stage_decline(self, router_logits, route_counters) -> Optional[str]:
        if route_counters is not None:
            return "the warmup placement counts routes"
        if not isinstance(self.routing_method, MiniMaxM3MoeRoutingMethod):
            return f"routing {type(self.routing_method).__name__}"
        if not (
            isinstance(router_logits, torch.Tensor)
            and router_logits.dtype == torch.float32
            and router_logits.dim() == 2
            and router_logits.is_contiguous()
            and router_logits.shape[1] <= ROUTE_MAX_EXPERTS
        ):
            return "router logits are not contiguous float32 rows of at most 128 experts"
        if not 1 <= int(self.routing_method.experts_per_token) <= ROUTE_MAX_TOPK:
            return "top-k outside 1..32"
        return None

    def try_fused_route_quant(
        self, x, router_logits, route_counters=None
    ) -> Optional[MoEFusedRouteQuant]:
        """The scheduler's one-launch route hook: with the pre-MoE norm's NVFP4 rows offered for ``x``, route
        ``router_logits`` straight into the launch bucket and return the routes with those rows; otherwise the stock
        hook."""
        offered = self.__dict__.pop("_dep_offer", None)
        stock = (
            super().try_fused_route_quant(x, router_logits)
            if route_counters is None
            else super().try_fused_route_quant(x, router_logits, route_counters=route_counters)
        )
        if offered is None or stock is not None:
            return stock
        reason = self._route_stage_decline(router_logits, route_counters)
        op = route_stage_op()
        if reason is None and op is None:
            reason = f"this build does not carry {ROUTE_STAGE_OP}"
        source, x_fp4, x_sf = offered
        rows = int(x.shape[0]) if isinstance(x, torch.Tensor) else 0
        if reason is None and not (
            _row_prefix_of(x, source, rows)
            and x_fp4.shape[0] == rows
            and router_logits.shape[0] == rows
        ):
            reason = "the input is not the offered activation"
        top_k = int(self.routing_method.experts_per_token)
        bucket = None
        if reason is None:
            bucket = self._route_quant_bucket(rows, top_k, x.device, x.dtype)
            if bucket is None or bucket[2][:rows].data_ptr() != x_fp4.data_ptr():
                reason = "the offered rows are not the launch bucket's staging"
        bias = self.routing_method.e_score_correction_bias if reason is None else None
        if reason is None and not (
            bias.dtype == torch.float32
            and bias.dim() == 1
            and bias.is_contiguous()
            and bias.numel() == router_logits.shape[1]
            and bias.device == router_logits.device
        ):
            reason = "the correction bias is not contiguous float32 [E]"
        if reason is not None:
            _log_once(
                f"decline {reason}", f"MegaMoE route staging not taken: {reason}; stock routing"
            )
            return None
        ids, weights, activation, _ = bucket
        word = (
            live_rows.current_word(x.device) if ids.shape[0] in self._padding_drop_buckets else None
        )
        routed = torch.empty((rows, top_k), dtype=torch.int32, device=x.device)
        from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

        op(
            router_logits,
            bias,
            ids,
            weights,
            routed,
            word,
            rows,
            top_k,
            float(self.routing_method.routed_scaling_factor),
            bool(get_env_enable_pdl()),
        )
        staged_weights = weights[:rows]
        self._prestaged = (ids, routed, staged_weights, x_fp4, x_sf)
        self._quantized_into = _mega._QuantizedRows(x_fp4, x_sf, activation, rows)
        _log_once(
            f"taken {rows}",
            f"MegaMoE routes and NVFP4 activation staged in place ({rows} rows, bucket {ids.shape[0]})",
        )
        return MoEFusedRouteQuant(routed, staged_weights, x_fp4, x_sf)


def install(layers: Iterable[torch.nn.Module], limits: DepLimits) -> int:
    """Run ``DepMegaMoe`` on every MegaMoE layer when this build carries the routing op; returns how many run it."""
    del limits  # The adapter's row bounds come from the backend's own buckets.
    if route_stage_op() is None:
        _log_once(
            "no op",
            f"MegaMoE in-place decode inputs not installed: no {ROUTE_STAGE_OP} in this build",
        )
        return 0
    count = 0
    for layer in layers:
        backend = _backend(layer)
        if backend is None:
            continue
        if type(backend) is TrtllmCutedslMegaMoeNvfp4Impl:
            backend.__class__ = DepMegaMoe
        if type(backend) is DepMegaMoe:
            count += 1
    return count


def is_installed(layer) -> bool:
    """Whether ``layer``'s MoE runs ``DepMegaMoe``."""
    return isinstance(_backend(layer), DepMegaMoe)


def backend_of(layer) -> Optional[DepMegaMoe]:
    backend = _backend(layer)
    return backend if isinstance(backend, DepMegaMoe) else None
