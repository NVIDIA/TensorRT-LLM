# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DWDP target's MoE block: the built-in block's forward for one TP1 instance, with the finalize as a
target-owned op.

A DWDP context instance is TP1 with all 256 experts after DWDP's pull: no communication strategy, no TP or
sequence-parallel reduction, no fused finalize all-reduce. ``DwdpMoE`` re-classes the built-in
``MuseSparkOpenMoE`` (``dwdp_moe``) and writes out the built-in forward for such a call -- the router and
pool (``prepare_moe_inputs``), the experts (the built-in ``ConfigurableMoE`` call that carries DWDP's
per-layer ``wait_and_bind`` / ``record_compute_and_prefetch_next``), the routing weights from the routing
memo, the finalize, the cast and the unpooler, in the same order and NVTX ranges -- with the finalize on
``ops/fusions/finalize.dwdp_finalize`` instead of the built-in ``MUSESPARK_OPEN_FINALIZE_BF16_OUT`` /
``LARGE_FINALIZE_SPARSE`` / ``CTX_FUSIONS`` switches. Any other call (a communication strategy, TP or
sequence-parallel rows, a finalize all-reduce workspace) runs the built-in forward.

Numerics: bitwise the built-in block with those switches on.
"""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenMoE
from tensorrt_llm.logger import logger

from .dispatch import TAG
from .ops.fusions.finalize import SPARSE_MIN_TOKENS, dwdp_finalize

#: The most rows whose router runs beside the pool projection on the block's prepare stream (the built-in block
#: overlaps up to 128 rows, and up to 512 under ``MUSESPARK_OPEN_LARGE_PREPARE_OVERLAP``; placement only, the same
#: kernels on two streams, so bitwise).
PREPARE_OVERLAP_MAX_TOKENS = 512
#: Devices whose routers this process has warmed (``DwdpMoE._dwdp_warm_router_once``).
_ROUTER_WARMED: set = set()


class DwdpMoE(MuseSparkOpenMoE):
    """The built-in MoE block whose TP1 forward runs the target's finalize. Never constructed: re-classed in place."""

    def _dwdp_call(self, sp_num_tokens) -> bool:
        return (
            sp_num_tokens is None
            and getattr(self.experts, "comm", None) is None
            and getattr(self, "_finalize_ar_workspace", None) is None
            and not self.mapping.has_tp()
            and self.mapping.moe_tp_size == 1
        )

    def _dwdp_warm_router_once(self, weight: torch.Tensor) -> None:
        """The first eager router call of this process on this device (the executor's start-up warm-up) calls the
        router once for every row count it serves with Triton kernels, on a zeroed scratch input, so no
        specialization is compiled or loaded while serving: 1..128, or 1..max_num_tokens with the BF16x3 router
        (above 128 rows the FP32 fallback is cuBLAS). Never inside a CUDA-graph capture or torch.compile, never
        twice per device; outputs are discarded and no state changes (the built-in ``TLLM_MUSESPARK_ROUTER_WARMUP``
        warm-up, owned here)."""
        if (
            not weight.is_cuda
            or weight.device.index in _ROUTER_WARMED
            or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        _ROUTER_WARMED.add(weight.device.index)
        rows = int(getattr(self, "_router_warmup_rows", 0) or 8192)
        if not getattr(self, "_bf16x3_router_enabled", False):
            rows = min(rows, 128)
        import time

        hidden = torch.zeros((rows, 8192), device=weight.device, dtype=torch.bfloat16)
        start = time.monotonic()
        for n in range(1, rows + 1):
            self.router_logits(hidden[:n])
        logger.info(
            f"{TAG} dwdp dwdp_moe: the router warmed for every row count 1..{rows} in "
            f"{time.monotonic() - start:.2f} s on cuda:{weight.device.index}"
        )

    def router_logits(
        self, hidden_states: torch.Tensor, router_input_f32: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        weight = getattr(self.router, "weight", None)
        if weight is not None:
            self._dwdp_warm_router_once(weight)
        return super().router_logits(hidden_states, router_input_f32)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attn_metadata,
        *,
        sp_num_tokens: Optional[int] = None,
        router_input_f32: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not self._dwdp_call(sp_num_tokens):
            return super().forward(
                hidden_states,
                attn_metadata,
                sp_num_tokens=sp_num_tokens,
                router_input_f32=router_input_f32,
            )
        num_tokens = hidden_states.shape[0]
        routing_method = self.experts.routing_method
        if router_input_f32 is None:
            router_logits, pooled = self.prepare_moe_inputs(hidden_states)
        else:
            router_logits, pooled = self.prepare_moe_inputs(hidden_states, router_input_f32)
        with self.nvtx("experts"):
            outputs = self.experts(
                pooled,
                router_logits,
                do_finalize=False,
                output_dtype=hidden_states.dtype,
                all_rank_num_tokens=attn_metadata.all_rank_num_tokens
                if attn_metadata is not None
                else None,
                use_dp_padding=False,
            )
        if not isinstance(outputs, (list, tuple)) or len(outputs) != 3:
            raise RuntimeError(
                "MuseSparkOpen MoE expects the unfinalized (gemm2_output, expert_weights, "
                f"expanded_idx_to_permuted_idx) triple from the selected backend, got {type(outputs).__name__} "
                f"{getattr(outputs, 'shape', '')}. The chosen MoE backend finalizes internally, which would "
                "apply the per-expert norm after the combine."
            )
        gemm2_output, _kernel_weights, expanded_idx_to_permuted_idx = outputs
        # The backend's expert_weights are uninitialized when routing weights are supplied: recover them from
        # the routing memo (the same tensors the backend routed with), then drop the memo.
        with self.nvtx("router"):
            _, token_final_scales = routing_method.apply(router_logits)
        routing_method.clear_routing_memo()
        with self.nvtx("finalize"):
            combined = dwdp_finalize(
                gemm2_output,
                expanded_idx_to_permuted_idx,
                token_final_scales,
                self.post_expert_norm_weight,
                self.post_expert_norm_eps,
                num_tokens=num_tokens,
                top_k=self.top_k,
                hidden_size=self.expert_hidden_size,
                out_dtype=torch.bfloat16
                if hidden_states.dtype == torch.bfloat16
                else torch.float32,
            )
        combined = combined.to(hidden_states.dtype)
        with self.nvtx("unpool"):
            return self._replicated_projection(
                self.unpooler, combined, self._unpool_gather_workspace
            )


def install_dwdp_moe(model, plan, compute_capability=None) -> int:
    """``dwdp_moe``: every decoder layer's MoE block runs ``DwdpMoE.forward``. Returns the count.

    Raises:
        TypeError: if a layer's MoE block is not exactly the built-in ``MuseSparkOpenMoE``.
    """
    moes = [layer.feed_forward for layer in model.layers]
    for moe in moes:
        if type(moe) is not MuseSparkOpenMoE:
            raise TypeError(
                f"{TAG} dwdp_moe adopts the built-in MuseSparkOpenMoE, got {type(moe).__name__}"
            )
    for moe in moes:
        moe.__class__ = DwdpMoE
        # Read by the built-in prepare_moe_inputs: the router beside the pool projection up to 512 rows.
        moe._prepare_overlap_max_tokens = PREPARE_OVERLAP_MAX_TOKENS
        # The router warm-up is the block's own (``_dwdp_warm_router_once``), not the built-in switch's.
        moe._router_warmup = False
    logger.info(
        f"{TAG} dwdp dwdp_moe installed on {len(moes)} MoE blocks: the finalize runs ops/fusions/finalize "
        f"(the tile kernel below {SPARSE_MIN_TOKENS} tokens, the sparse-slot kernel with the per-slot gain reload "
        f"from {SPARSE_MIN_TOKENS}, the activation dtype at the store); the router runs beside the pool projection "
        f"up to {PREPARE_OVERLAP_MAX_TOKENS} rows; the router is warmed for every row count before serving"
    )
    return len(moes)
