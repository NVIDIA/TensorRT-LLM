# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The routed experts' MegaMoE backend of the MiniMax-M3.1 sm_103 DEP4 context worker.

`Dep4ctxMegaMoe` is the shared MegaMoE CuTe DSL NVFP4 backend with:

* the pre-MoE norm's NVFP4 input: the decoder layer's fused add + RMSNorm writes the quantized input, ideally
  straight into the launch's staging rows, and offers it, so the launch does not quantize again. The offer is
  bitwise what the backend's own quantization writes; a wrong staging guess costs one row copy, never correctness.
* the deferred top-k reduce: a requested launch skips its top-k reduce and hands the unreduced plane to the
  boundary norm.
* workspaces allocated at load and kept across the engine's post-autotune scratch release, so they exist before
  warmup and the memory profile.

`adopt` switches stock backends to this class before weight loading; it adds no constructor state.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch

from tensorrt_llm._torch.autotuner import AutoTuner
from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as _megamoe_op
from tensorrt_llm._torch.moe.fused_moe.mega_moe.mega_moe_cute_dsl import (
    TrtllmCutedslMegaMoeNvfp4Impl,
    _is_staging_view,
    _QuantizedRows,
)
from tensorrt_llm._torch.utils import ActivationType

from ..kernels.moe_tail import DeferredTopkReduce

__all__ = ["Dep4ctxMegaMoe", "adopt", "keep_primed_workspaces", "primed_workspace_bytes"]

# Workspace cache key -> workspace, held for the process; the op's cache is process-global and shared by all layers.
_PRIMED_WORKSPACES: Dict[Tuple, torch.Tensor] = {}


def primed_workspace_bytes() -> int:
    """Bytes of the local workspaces held for the process."""
    return sum(int(workspace.numel()) for workspace in _PRIMED_WORKSPACES.values())


_SHARED_RELEASE = None


def _release_profiling_scratch() -> None:
    """Run the shared scratch release, then put every held workspace back into the cache."""
    _SHARED_RELEASE()
    cache = _megamoe_op._MEGAMOE_LOCAL_WORKSPACE_CACHE
    for key, workspace in _PRIMED_WORKSPACES.items():
        if cache.get(key) is not workspace:
            cache[key] = workspace


def keep_primed_workspaces() -> None:
    """Make the shared op's scratch release keep the workspaces `prime_workspaces` holds. Idempotent."""
    global _SHARED_RELEASE
    if _megamoe_op.release_megamoe_profiling_scratch is _release_profiling_scratch:
        return
    # MV2-EXCEPTION(kernel): wraps the shared op's scratch release for the process so workspaces held from load stay
    # cached; only this ModelCore runs MegaMoE layers in the process.
    _SHARED_RELEASE = _megamoe_op.release_megamoe_profiling_scratch
    _megamoe_op.release_megamoe_profiling_scratch = _release_profiling_scratch


def _offered_rows(offered: Tuple, x: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """The offered (values, scales) rows if `x` is the offered activation or a row prefix of it, else None."""
    source, version, x_fp4, x_sf = offered
    n = int(x.shape[0])
    # Inference tensors have no version counter; for them the offer relies on layout checks and single use.
    if version is not None and (x.is_inference() or x._version != version):
        return None
    if not (
        x.dim() == 2
        and source.dim() == 2
        and x.dtype == source.dtype
        and x.shape[1] == source.shape[1]
        and x_fp4.dim() == 2
        and x_sf.dim() == 2
        and x_fp4.shape[1] == x.shape[1] // 2
        and x_sf.shape[1] == _megamoe_op.megamoe_activation_sf_bytes_per_row(int(x.shape[1]))
        and 0 < n <= min(int(source.shape[0]), int(x_fp4.shape[0]), int(x_sf.shape[0]))
        and x.data_ptr() == source.data_ptr()
        and x.stride() == source.stride()
    ):
        return None
    return x_fp4[:n], x_sf[:n]


class Dep4ctxMegaMoe(TrtllmCutedslMegaMoeNvfp4Impl):
    """See the module docstring."""

    # (source, version, values, scales) of the pending NVFP4 offer.
    _nvfp4_offer: Optional[Tuple] = None
    # Row count of the next launch that defers its top-k reduce, and that launch's unreduced output.
    _defer_rows: Optional[int] = None
    _deferred: Optional[DeferredTopkReduce] = None

    # ------------------------------------------------------------------
    # Pre-MoE norm NVFP4 input
    # ------------------------------------------------------------------
    def solopt_direct_activation_dest(
        self,
        *,
        rows: int,
        all_rank_num_tokens: List[int],
        moe_max_num_tokens: int,
        device: torch.device,
        output_dtype: torch.dtype,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """This rank's rows of the staging activation and scale buffers the next single-chunk launch uses, else None.

        This is a prediction; the launch picks its bucket itself and only skips the copy if the rows are its staging.
        """
        counts = [int(v) for v in all_rank_num_tokens]
        num_tokens, chunk_max = counts[self.ep_rank], max(counts)
        if not 0 < num_tokens <= rows or chunk_max > int(moe_max_num_tokens):
            return None
        bufs = self._acquire_buffers(
            top_k=int(self.routing_method.experts_per_token),
            hidden=self.hidden_size,
            device=device,
            output_dtype=output_dtype,
            launch_max_T=self._select_launch_max_tokens(chunk_max),
        )
        return bufs.activation[:num_tokens], bufs.activation_sf[:num_tokens]

    def solopt_offer_nvfp4_input(
        self, source: torch.Tensor, x_fp4: torch.Tensor, x_sf: torch.Tensor
    ) -> None:
        """Offer the NVFP4 quantization of `source` to this layer's next launch. Holding `source` keeps its memory
        from being reused while the offer is pending."""
        version = None if source.is_inference() else source._version
        self._nvfp4_offer = (source, version, x_fp4, x_sf)

    def _stage_bf16_inputs(
        self,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        route: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        offered, self._nvfp4_offer = self._nvfp4_offer, None
        taken = None if offered is None else _offered_rows(offered, x)
        if taken is None:
            return super()._stage_bf16_inputs(x, topk_idx, topk_weights, route)
        # Already quantized: copy the rows only if they are not the bucket's staging.
        x_fp4, x_sf = taken
        rows = int(x.shape[0])
        staged = self._staging_of_next_run(rows, x.device)
        if (
            staged is not None
            and _is_staging_view(x_fp4, staged.activation, rows)
            and _is_staging_view(x_sf, staged.activation_sf, rows)
        ):
            self._quantized_into = _QuantizedRows(x_fp4, x_sf, staged.activation, rows)
        return x_fp4, x_sf, topk_idx

    # ------------------------------------------------------------------
    # Deferred top-k reduce
    # ------------------------------------------------------------------
    def m31_request_deferred_topk_reduce(self, rows: int) -> bool:
        """Ask the next launch of exactly `rows` rows to defer its top-k reduce; return whether accepted.

        The caller must reduce the plane on the launch's stream before this rank's next MegaMoE launch. Declined
        while the autotuner is tuning.
        """
        self._deferred = None
        if AutoTuner.get().is_tuning_mode:
            self._defer_rows = None
            return False
        self._defer_rows = int(rows)
        return True

    def m31_take_deferred_topk_reduce(self) -> Optional[DeferredTopkReduce]:
        """The deferred launch's unreduced output, or None if it reduced itself; clears the request."""
        deferred, self._deferred = self._deferred, None
        self._defer_rows = None
        return deferred

    def _run_moe(self, *, num_tokens: int, **kwargs: Any) -> torch.Tensor:
        rows, self._defer_rows = self._defer_rows, None
        if rows != num_tokens:
            return super()._run_moe(num_tokens=num_tokens, **kwargs)
        with self.defer_bf16_topk_reduce() as slot:
            routed = super()._run_moe(num_tokens=num_tokens, **kwargs)
        unreduced = slot[0]
        if unreduced is not None:
            # The returned rows were not written; the caller's reduce produces them.
            self._deferred = DeferredTopkReduce(unreduced.combine_plane, unreduced.topk_score)
        return routed

    # ------------------------------------------------------------------
    # Workspaces kept from load
    # ------------------------------------------------------------------
    def prime_workspaces(self) -> None:
        """Allocate and hold every launch bucket's local workspace and this layer's staging. Rank-local; kernels
        still compile at their first launch."""
        device = torch.device("cuda", torch.cuda.current_device())
        top_k = int(self.routing_method.experts_per_token)
        output_dtype = self.dtype or torch.bfloat16
        swiglu = self.activation_type is ActivationType.SwigluBias
        situ = self.activation_type is ActivationType.SiTu
        for bucket in self._maxt_buckets:
            runner = _megamoe_op._megamoe_get_runner(
                self.ep_size,
                self.ep_rank,
                top_k,
                int(self.compute_slot_count),
                self.hidden_size,
                int(self.intermediate_size_per_partition),
                int(self.expand_intermediate_size_per_partition),
                int(bucket),
                output_dtype,
                bool(self.apply_topk_in_fc1),
                self.act_alpha if swiglu else None,
                self.act_beta if swiglu else None,
                self.act_clamp,
                self.act_alpha if situ else None,
                self.act_beta if situ else None,
                self._use_in_kernel_fc2_reduce(int(bucket)),
                self.combine_format,
                bool(self.tactic_autotune),
                0,
                ugpu_weight_layout=self._ugpu_weight_layout,
            )
            kernel, tactic = runner._resolve_kernel_descriptor(
                runner._default_tactic(int(bucket)), allow_fallback=True
            )
            key = runner._tactic_cache_key(tactic)
            workspace = _megamoe_op._get_or_alloc_local_workspace(
                kernel, cache_key=key, device=device, latch_in_tuning_mode=False
            )
            _PRIMED_WORKSPACES.setdefault(key, workspace)
            self._acquire_buffers(
                top_k=top_k,
                hidden=self.hidden_size,
                device=device,
                output_dtype=output_dtype,
                launch_max_T=int(bucket),
            )
        # The workspace counters were zeroed on this stream; finish before another stream launches.
        torch.cuda.current_stream().synchronize()


def adopt(backend: TrtllmCutedslMegaMoeNvfp4Impl) -> Dep4ctxMegaMoe:
    """Switch a stock MegaMoE backend to `Dep4ctxMegaMoe` and return it; raises on unsupported options."""
    if isinstance(backend, Dep4ctxMegaMoe):
        return backend
    if type(backend) is not TrtllmCutedslMegaMoeNvfp4Impl:
        raise TypeError(
            f"MoE layer {backend.layer_idx}: the routed experts run {type(backend).__name__}, not the MegaMoE CuTe "
            "DSL backend"
        )
    refused = []
    if backend.combine_format != "bf16":
        refused.append(f"combine format {backend.combine_format}, not bf16")
    if backend.tactic_autotune:
        refused.append("tactic autotuning on")
    if backend.num_fused_shared_expert:
        refused.append("the shared expert fused into the MegaMoE launch")
    if refused:
        raise ValueError(
            f"MoE layer {backend.layer_idx}: the MegaMoE backend was built with {'; '.join(refused)}"
        )
    backend.__class__ = Dep4ctxMegaMoe
    return backend
