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
"""The dep4ctx target's routed experts: main's MegaMoE CuTe DSL NVFP4 backend with the target's choices.

`configure` adapts each MoE layer's backend right after `create_moe`, before its weights are created:

* The combine wire format is `COMBINE_FORMAT` (FP8 E4M3 data with UE8M0 scales per 32 elements). It sizes the
  symmetric workspace, so it is the same on every EP rank and is fixed before `create_weights`.
* Local workspaces are primed: once the weights exist, every adaptive bucket's local workspace (the one the bucket's
  first default-tactic launch would allocate) and staging set are allocated, so they are part of the engine's memory
  profile, and they are kept for the process. The engine's post-autotune scratch release evicts the local workspace
  cache before the first graph capture; the next launch puts the kept tensors back under their keys (same memory,
  same pointers; the barrier fence runs again as for a new allocation, on every rank alike).
* The pre-MoE NVFP4 norm hand-off (<= 256-row eager steps; the model decides): `solopt_direct_activation_dest`
  names the staging rows the next single-chunk launch stages into, the fused add + RMSNorm writes the NVFP4 input
  there (or anywhere), and `solopt_offer_nvfp4_input` hands it to the next quantize. The routed experts then skip
  their own quantize; any mismatch quantizes as stock, and a wrong staging prediction costs one copy, never bytes.

The int32 top-k ids need nothing here: main's route staging widens them into the kernel's index buffer in its own
copy, and its fused prepare quantizes the activation straight into the launch bucket's staging.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import torch

from tensorrt_llm._torch.moe.fused_moe.mega_moe import mega_moe_cute_dsl as _mm
from tensorrt_llm._torch.moe.fused_moe.mega_moe.mega_moe_cute_dsl import (
    TrtllmCutedslMegaMoeNvfp4Impl,
)
from tensorrt_llm._torch.utils import ActivationType
from tensorrt_llm.logger import logger
from tensorrt_llm.math_utils import ceil_div

__all__ = ["COMBINE_FORMAT", "Dep4ctxMegaMoe", "configure", "megamoe_backend"]

# The combine wire format of every MoE layer of this target.
COMBINE_FORMAT = "32e4m3xe8m0"

# Primed local workspaces (cache key -> tensor), shared by every layer: the workspace cache is process-global.
_KEPT_WORKSPACES: Dict[Any, torch.Tensor] = {}


def megamoe_backend(moe: Any) -> Optional[TrtllmCutedslMegaMoeNvfp4Impl]:
    """The MegaMoE backend of a MoE module built by `create_moe` (the module itself or its `backend`), or None."""
    backend = getattr(moe, "backend", moe)
    return backend if isinstance(backend, TrtllmCutedslMegaMoeNvfp4Impl) else None


def configure(moe: Any) -> Optional["Dep4ctxMegaMoe"]:
    """Make the MegaMoE backend of `moe` (as `create_moe` returned it) the target's; None when it has none.

    Call it right after `create_moe`, before the layer's weights are created: the combine format sizes the
    symmetric buffers `create_weights` allocates. Raises if they already exist.
    """
    backend = megamoe_backend(moe)
    if backend is None:
        return None
    if backend.combine_format != COMBINE_FORMAT:
        if backend._symm_providers:
            raise RuntimeError(
                "the dep4ctx MegaMoE combine format must be set before create_weights, but this layer's "
                f"symmetric buffers already exist with combine format {backend.combine_format!r}"
            )
        backend.combine_format = COMBINE_FORMAT
    if not isinstance(backend, Dep4ctxMegaMoe):
        backend.__class__ = Dep4ctxMegaMoe
    return backend


def _offered_rows(offered, x: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """The offered (values, scales) rows for `x` when `x` is the offered activation or a row prefix of it (same
    address, row pitch and width, and outside inference mode no in-place write since the offer), else None."""
    source, version, x_fp4, x_sf = offered
    n = int(x.shape[0])
    # Inference tensors carry no version counter: the guard there is address, dtype, width and pitch plus single use
    # (the next quantize of this layer pops the offer).
    if version is not None and (x.is_inference() or x._version != version):
        return None
    if not (
        x.dim() == 2
        and source.dim() == 2
        and x.dtype == source.dtype
        and x.shape[1] == source.shape[1]
        and x_fp4.dim() == 2
        and x_sf.dim() == 2
        and x_fp4.shape[-1] == x.shape[1] // 2
        and x_sf.shape[-1] == _mm.megamoe_activation_sf_bytes_per_row(int(x.shape[1]))
        and 0 < n <= min(int(source.shape[0]), int(x_fp4.shape[0]), int(x_sf.shape[0]))
        and x.data_ptr() == source.data_ptr()
        and x.stride() == source.stride()
    ):
        return None
    return x_fp4[:n], x_sf[:n]


class Dep4ctxMegaMoe(TrtllmCutedslMegaMoeNvfp4Impl):
    """The MegaMoE backend with the target's workspace priming and NVFP4 norm hand-off. Instances are main's backend
    switched to this class by :func:`configure`; it adds no constructor state."""

    # ------------------------------------------------------------------
    # Local workspaces
    # ------------------------------------------------------------------
    def cache_derived_state(self) -> None:
        super().cache_derived_state()
        self._prime_local_workspaces()

    def _prime_local_workspaces(self) -> None:
        """Allocate every bucket's local workspace and this layer's staging (rank-local, no collective; kernels
        still compile at their first launch). Skipped for the tactic sweep, single rank and meta construction."""
        if self.tactic_autotune or self.ep_size <= 1 or not self._symm_providers:
            return
        if (
            getattr(self, "_ugpu_weight_layout", "none") != "none"
            or self._shared_expert is not None
        ):
            return
        device = torch.device("cuda", torch.cuda.current_device())
        if torch.empty(0, device=device).is_meta:
            return
        from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

        top_k = int(self.routing_method.experts_per_token)
        output_dtype = self.dtype or torch.bfloat16
        swiglu = self.activation_type is ActivationType.SwigluBias
        situ = self.activation_type is ActivationType.SiTu
        t0 = time.perf_counter()
        total = 0
        for max_t in self._maxt_buckets:
            runner = op.Sm100MegaMoENvfp4Runner(
                world_size=self.ep_size,
                local_rank=self.ep_rank,
                num_topk=top_k,
                num_experts_per_rank=int(self.compute_slot_count),
                hidden_size=self.hidden_size,
                intermediate_size_per_partition=int(self.intermediate_size_per_partition),
                expand_intermediate_size_per_partition=int(
                    self.expand_intermediate_size_per_partition
                ),
                max_tokens_per_rank=int(max_t),
                output_dtype=torch.bfloat16,
                apply_topk_in_fc1=bool(self.apply_topk_in_fc1),
                swiglu_alpha=self.act_alpha if swiglu else None,
                swiglu_beta=self.act_beta if swiglu else None,
                gate_up_clamp=self.act_clamp,
                situ_beta=self.act_alpha if situ else None,
                situ_linear_beta=self.act_beta if situ else None,
                in_kernel_fc2_reduce=self._use_in_kernel_fc2_reduce(int(max_t)),
                combine_format=self.combine_format,
                tactic_autotune=False,
            )
            # The launch's activation has the bucket's rows, so its default tactic is the bucket's.
            tactic = runner._default_tactic(int(max_t))
            kernel, tactic = runner._resolve_kernel_descriptor(tactic, allow_fallback=True)
            key = runner._tactic_cache_key(tactic)
            workspace = op._get_or_alloc_local_workspace(
                kernel, cache_key=key, device=device, latch_in_tuning_mode=False
            )
            _KEPT_WORKSPACES.setdefault(key, workspace)
            total += int(workspace.numel())
            self._ensure_local_staging(
                top_k=top_k,
                hidden=self.hidden_size,
                device=device,
                output_dtype=output_dtype,
                max_T=int(max_t),
            )
        # The counter zeroing ran on the current stream; finish it before any launch on another stream.
        torch.cuda.current_stream().synchronize()
        logger.info_once(
            f"[M3.1 dep4ctx] MegaMoE local workspaces of buckets {list(self._maxt_buckets)} allocated before the "
            f"warmup and kept ({total / 2**30:.3f} GiB per rank; {time.perf_counter() - t0:.2f}s)",
            key="dep4ctx_megamoe_prime_ws",
        )

    @staticmethod
    def _restore_kept_workspaces() -> None:
        """Put the primed workspaces back under their keys after a cache eviction (the engine's scratch release)."""
        if not _KEPT_WORKSPACES:
            return
        from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

        cache = op._MEGAMOE_LOCAL_WORKSPACE_CACHE
        for key, workspace in list(_KEPT_WORKSPACES.items()):
            held = cache.get(key)
            if held is None:
                cache[key] = workspace
            elif held is not workspace:
                # Another tensor serves the key: keep that one and let this copy go.
                _KEPT_WORKSPACES[key] = held

    def run_moe(self, ctx, *, workspace: Optional[dict] = None) -> torch.Tensor:
        self._restore_kept_workspaces()
        return super().run_moe(ctx, workspace=workspace)

    # ------------------------------------------------------------------
    # Pre-MoE NVFP4 norm hand-off
    # ------------------------------------------------------------------
    def solopt_offer_nvfp4_input(
        self, source: torch.Tensor, x_fp4: torch.Tensor, x_sf: torch.Tensor
    ) -> None:
        """Hand the next quantize of this layer the NVFP4 quantization of `source` (bitwise the backend's: uint8
        values [n, hidden / 2], linear E4M3 scales [n, hidden / 16], no global-scale change). It is used only for
        `source` or a row prefix of it; anything else quantizes as stock. The reference keeps `source`'s memory
        from being reused while the offer is pending."""
        version = None if source.is_inference() else source._version
        self._dep4ctx_nvfp4_offer = (source, version, x_fp4, x_sf)

    def _take_offer(self, x: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        offered = self.__dict__.pop("_dep4ctx_nvfp4_offer", None)
        if (
            offered is None
            or x.shape[0] == 0
            or self._shared_expert is not None
            or getattr(self, "fc31_act_scale", None) is not None
        ):
            return None
        return _offered_rows(offered, x)

    def _mark_staged(self, x_fp4: torch.Tensor, x_sf: torch.Tensor, rows: int) -> None:
        """Record rows the norm wrote into the next launch's staging, so the launch neither copies nor refuses them."""
        if _mm.megamoe_activation_sf_bytes_per_row(self.hidden_size) != ceil_div(
            self.hidden_size, 16
        ):
            return
        staged = self._staging_of_next_run(rows, x_fp4.device)
        if (
            staged is not None
            and _mm._is_staging_view(x_fp4, staged.activation, rows)
            and _mm._is_staging_view(x_sf, staged.activation_sf, rows)
        ):
            self._quantized_into = _mm._QuantizedRows(x_fp4, x_sf, staged.activation, rows)

    def quantize_input(self, x, *, post_quant_comm: bool = False, reserved_sms: int = 0, **kwargs):
        if isinstance(x, torch.Tensor):
            taken = self._take_offer(x)
            if taken is not None:
                self._mark_staged(taken[0], taken[1], int(x.shape[0]))
                return taken
        return super().quantize_input(
            x, post_quant_comm=post_quant_comm, reserved_sms=reserved_sms, **kwargs
        )

    def _stage_bf16_inputs(
        self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        taken = self._take_offer(x)
        if taken is None:
            return super()._stage_bf16_inputs(x, topk_idx, topk_weights)
        # The activation is quantized already: the launch stages the routes (and copies rows not in its staging).
        self._mark_staged(taken[0], taken[1], int(x.shape[0]))
        return taken[0], taken[1], topk_idx

    def solopt_direct_activation_dest(
        self,
        *,
        rows: int,
        all_rank_num_tokens: Optional[List[int]],
        moe_max_num_tokens: int,
        device,
        output_dtype: torch.dtype,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Rows [0, n) of the staging activation / scale buffers the next single-chunk launch on `rows` input rows
        stages into (n is this rank's token count), or None when that launch is multi-chunk, autotuned, reads its
        inputs in place or has no staging yet.

        The bucket is predicted from the rank-identical hint the scheduler sets (max(all_rank_num_tokens), None for
        the full bucket) through the backend's own bucket choice. The launch still picks its bucket itself and only
        skips the copy for rows that are its staging, so a wrong prediction costs a copy, never bytes."""
        if self.tactic_autotune or not self._weights_created:
            return None
        if self.ep_size > 1 and getattr(self, "_symm_provider", None) is None:
            return None
        if all_rank_num_tokens is not None:
            counts = [int(v) for v in all_rank_num_tokens]
            if not counts or not 0 <= self.ep_rank < len(counts):
                return None
            num_tokens, chunk_max = counts[self.ep_rank], max(counts)
        else:
            num_tokens, chunk_max = int(rows), None
        # The fused-comm scheduler runs one chunk iff the step's largest rank fits moe_max_num_tokens.
        if not 0 < num_tokens <= rows or max(chunk_max or 0, num_tokens) > int(moe_max_num_tokens):
            return None
        try:
            bucket = self._select_launch_max_tokens(chunk_max)
            if num_tokens > bucket or self._may_read_inputs_in_place(num_tokens, bucket):
                return None
            bufs = self._acquire_buffers(
                top_k=int(self.routing_method.experts_per_token),
                hidden=self.hidden_size,
                device=device,
                output_dtype=output_dtype,
                launch_max_T=bucket,
            )
        except (RuntimeError, KeyError, ValueError):
            return None
        return bufs.activation[:num_tokens], bufs.activation_sf[:num_tokens]
