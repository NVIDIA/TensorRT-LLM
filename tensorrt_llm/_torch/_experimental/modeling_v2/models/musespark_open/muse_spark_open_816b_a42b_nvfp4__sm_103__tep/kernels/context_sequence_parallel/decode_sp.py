# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A decode step's per-row work on a quarter of its rows (``MUSESPARK_OPEN_DECODE_SEQUENCE_PARALLEL``).

What it replaces. On a decode-only step of 513..1024 rows (65 to 128 requests at K = 7) every rank of the TP4 group computes
every row of the layer's per-row work: the attention-side residual join and its norm, the router GEMM and the routing, the pool and
unpool projections, the NVFP4 quantization of the pooled rows, the post-FFN join and the next pre-QKV norm, and the final norm. Only the
attention heads and the experts are divided between the ranks. That work is identical on the four ranks.

What runs instead. The built-in decoder layer's sequence-parallel arm (``sp_num_tokens``), the one a context step runs
(``forward.ContextSequenceParallel``), with decode-shaped collectives (``musespark_open_decode_collectives``) in place of NCCL:
rank ``r`` owns rows ``[r * m, (r + 1) * m)``, ``m = rows / 4``, keeps the FP32 residual stream of those rows only, and per layer

* all-gathers the pre-QKV norm output (``[m, 8192]`` bf16) in front of the QKV projection;
* reduce-scatters the output projection's partial sums in place of their all-reduce, and runs the attention-side join on the shard
  with the cluster boundary kernel the 8-row hop and ``post_attn_hop_wide`` compute it with (same arithmetic as the replicated join);
* routes and pools the shard (the router GEMM with the split-K count of the replicated call, the routing kernel at the replicated call's
  launch parameters, the MXFP8 pool GEMM and the NVFP4 quantizer), and all-gathers the NVFP4 rows, their scales and the top-8 ids
  and weights; the experts run over every row as before;
* reduce-scatters the experts' partial sums (the finalize's BF16 output) and runs the unpool GEMM, the post-FFN join and the next
  pre-QKV norm on the shard.

After the last layer the final norm runs on the shard and the rows are gathered; the DFlash capture buffer is swapped for a shard-height
one for the forward and gathered into the step's buffer after it, so the drafter reads what it reads after a replicated forward.

Numerics. Every per-row kernel is the replicated step's kernel on the same row: the router GEMM and its split-K reduction use the
replicated call's split count, the routing kernel its launch parameters, the pool and unpool GEMMs ``_scaled_mm`` over a quarter of the
rows (the library's tactic at that row count: checked against the full-row GEMM by the unit gate), the attention-side join the cluster boundary
kernel, the post-FFN join the Triton kernel (per row). The reduce-scatters sum the four ranks' BF16 partial rows in rank order in FP32 from +0
and round once, which is what the MNNVL all-reduces of the replicated step compute. Outputs are expected bit-identical to the replicated
step; the gates check it.

Default off, and only for decode-only steps (no context rows) of 513..1024 rows with a multiple of four rows on a TP4 / EP4 model whose
layers run the sequence-parallel MoE of ``moe.py``; every other step is the replicated step. The state is entered once per step: the
built-in layer reads ``modeling_musespark_open._decode_sp_active``.
"""

from __future__ import annotations

import contextlib
import os
from typing import Any, Dict, Optional

import torch
import triton

from tensorrt_llm._torch.models import modeling_musespark_open as _builtin
from tensorrt_llm._torch.models import musespark_open_boundary as _boundary
from tensorrt_llm._torch.models.musespark_open_decode_collectives import (
    HIDDEN,
    MAX_ROWS,
    MAX_SHARD,
    WORLD,
    DecodeCollectives,
)
from tensorrt_llm._torch.speculative.dflash import DFlashSpecMetadata
from tensorrt_llm._torch.utils import Fp4QuantizedTensor
from tensorrt_llm.logger import logger

from . import moe as _sp_moe

ENV = "MUSESPARK_OPEN_DECODE_SEQUENCE_PARALLEL"
#: The experts of the router.
EXPERTS = 256
#: Steps of more than this many rows (and at most ``MAX_ROWS``) run row-sharded.
MIN_ROWS_EXCLUSIVE = 512

#: The shard row counts the staged router GEMM (``ops/moe/router_gemm_staged``) takes: two 128-row tiles (a shard of 129..256 rows
#: is a decode step of 516..1024 rows). The partials are the built-in kernel's bits; only the path of the finished tile to global
#: memory ("bulk" epilogue) and the weight preload before the dependency wait differ.
ROUTER_STAGED_MIN_ROWS = 129
ROUTER_STAGED_MAX_ROWS = 256


def enabled() -> bool:
    return os.environ.get(ENV, "0").strip().lower() not in ("", "0", "false", "no", "off")


def refusal(model) -> Optional[str]:
    """Why this model's decode steps cannot run row-sharded, or None."""
    from . import forward as _context_sp

    reason = _context_sp.refusal(model)
    if reason is not None:
        return reason
    for layer in model.layers:
        moe = layer.feed_forward
        if not isinstance(moe, _builtin.MuseSparkOpenMoE):
            return f"layer {layer.layer_idx} has no built-in MoE"
        if not getattr(moe, "_bf16x3_router_enabled", False):
            return "the router is not the BF16x3 GEMM (MUSESPARK_OPEN_BF16X3_ROUTER)"
        if not getattr(moe.experts.routing_method, "_full_routing_all_batches", False):
            return "the routing kernel does not serve every batch (MUSESPARK_OPEN_FULL_ROUTING_ALL_BATCHES)"
    return None


def router_split_k(rows: int, device, min_split_k: int = 4) -> int:
    """The split-K count ``bf16x3_router_gemm(min_split_k=4)`` picks for a call of ``rows`` rows."""
    num_sms = torch.cuda.get_device_properties(device).multi_processor_count
    block_n = min(max(triton.next_power_of_2(rows), 8), 128)
    grid_m = triton.cdiv(EXPERTS, 128)
    grid_n = triton.cdiv(rows, block_n)
    k_tiles = triton.cdiv(HIDDEN, 64)
    return min(k_tiles, max(min_split_k, num_sms // (grid_m * grid_n)))


def router_logits(moe, hidden_states: torch.Tensor, rows: int) -> torch.Tensor:
    """``bf16x3_router_gemm(x, weight, min_split_k=4) * multiplier`` of the shard, with the split-K count of the ``rows``-row call."""
    from tensorrt_llm._torch.cute_dsl_kernels.blackwell.bf16x3_router_gemm import (
        Sm100BF16x3RouterGemm,
        splitk_reduce_triton,
    )

    shard = hidden_states.shape[0]
    weight = moe.router.weight
    split_k = router_split_k(rows, hidden_states.device)
    block_n = min(max(triton.next_power_of_2(shard), 8), 128)
    partials = hidden_states.new_empty(split_k, shard, EXPERTS, dtype=torch.float32)
    if ROUTER_STAGED_MIN_ROWS <= shard <= ROUTER_STAGED_MAX_ROWS:
        from ...ops.moe.router_gemm_staged import Sm100BF16x3RouterGemmStaged

        Sm100BF16x3RouterGemmStaged.compile(block_n, HIDDEN, "bulk", True)(
            hidden_states, weight, partials, split_k
        )
    else:
        Sm100BF16x3RouterGemm.compile(block_n, HIDDEN)(hidden_states, weight, partials, split_k)
    out = torch.empty((shard, EXPERTS), dtype=torch.float32, device=hidden_states.device)
    if split_k == 1:
        out.copy_(partials.squeeze(0))
    else:
        splitk_reduce_triton(partials, out)
    return out * moe.metap_multiplier


def project(module, x: torch.Tensor) -> torch.Tensor:
    """``module(x)`` of a dense projection of the shard: the MXFP8 GEMM when the module carries MXFP8 weights, else the module."""
    if getattr(module, "_mxfp8_weight", None) is None or not hasattr(
        _builtin, "_mxfp8_quantize_triton"
    ):
        return module(x)
    return mxfp8_project(module, x)


def mxfp8_project(module, x: torch.Tensor) -> torch.Tensor:
    """``module(x)`` of an MXFP8 dense projection (``MuseSparkOpenMxfp8DenseLinearMethod.apply`` without its row threshold)."""
    weight = module._mxfp8_weight
    act, act_scale = _builtin._mxfp8_quantize_triton(x)
    out = torch.empty((x.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=x.device)
    torch.ops.aten._scaled_mm.out(
        act,
        weight.t(),
        act_scale.view(torch.float8_e8m0fnu),
        module._mxfp8_weight_scale,
        None,
        None,
        torch.bfloat16,
        False,
        out=out,
    )
    return out


class DecodeSequenceParallel:
    """The row-sharded decode step of one model: which steps take it, its state and the hooks the layer reads."""

    def __init__(self, model) -> None:
        self.model = model
        self.mapping = model._sp_mapping
        self.rank = self.mapping.tp_rank
        self.coll: Optional[DecodeCollectives] = None
        self.refused: Optional[str] = None
        self.rows = 0
        self.shard = 0

    # -- which steps ------------------------------------------------------------------------------------------------------------
    def takes(self, rows: int, attn_metadata: Any, kwargs: Dict[str, Any]) -> bool:
        """Host-side facts only (the same on every rank of the group)."""
        if self.refused is not None:
            return False
        spec_metadata = kwargs.get("spec_metadata")
        if not (
            MIN_ROWS_EXCLUSIVE < rows <= MAX_ROWS
            and rows % WORLD == 0
            and attn_metadata.num_contexts == 0
            and not torch.compiler.is_compiling()
            and kwargs.get("lora_params") is None
            and kwargs.get("all_reduce_params") is None
            and (spec_metadata is None or isinstance(spec_metadata, DFlashSpecMetadata))
        ):
            return False
        captured = None if spec_metadata is None else spec_metadata.captured_hidden_states
        columns = 0 if captured is None else int(captured.shape[1])
        if self.coll is None:
            if torch.cuda.is_current_stream_capturing():
                return False
            self.coll = DecodeCollectives(self.mapping, capture_columns=columns or 5 * HIDDEN)
            self.coll.build()
            if not self.coll.ready:
                self.refused = f"the collectives were refused: {self.coll.refused}"
                logger.warning(f"[musespark_open] decode sequence parallel: {self.refused}")
                return False
        if columns and columns != self.coll.capture_columns:
            return False
        return self.coll.accepts_rows(rows)

    # -- the step ---------------------------------------------------------------------------------------------------------------
    def begin(
        self, hidden_states: torch.Tensor, first_attn_input: Optional[torch.Tensor], spec_metadata
    ):
        """Enter a step: the shard of the residual stream (and of the first attention input), the shard-height capture buffer."""
        rows = int(hidden_states.shape[0])
        shard = rows // WORLD
        self.rows, self.shard = rows, shard
        mine = hidden_states.narrow(0, self.rank * shard, shard)
        first = (
            None
            if first_attn_input is None
            else first_attn_input.narrow(0, self.rank * shard, shard)
        )
        step_capture = None if spec_metadata is None else spec_metadata.captured_hidden_states
        local = None
        if step_capture is not None:
            local = step_capture.new_empty((shard, step_capture.shape[1]))
            spec_metadata.captured_hidden_states = local
        _builtin._decode_sp_active = self
        return mine, first, (spec_metadata, step_capture, local)

    def finish(self, core, hidden_states: torch.Tensor, state) -> torch.Tensor:
        """The step's final hidden states, every row: the final norm on the shard, then the gather; the capture gathered."""
        spec_metadata, step_capture, local = state
        output = core.norm(hidden_states.to(core.dtype))
        full = self.coll.output_gather(output).clone()
        if local is not None:
            step_capture[: self.rows].copy_(self.coll.capture_gather(local))
        return full

    def reset(self, state) -> None:
        spec_metadata, step_capture, _ = state
        _builtin._decode_sp_active = None
        if step_capture is not None:
            spec_metadata.captured_hidden_states = step_capture

    # -- hooks of the layer -----------------------------------------------------------------------------------------------------
    def attn_input_gather(self, attn_input: torch.Tensor) -> torch.Tensor:
        return self.coll.attn_gather(attn_input)

    def attn_reduce_scatter(self, partial: torch.Tensor) -> torch.Tensor:
        return self.coll.attn_scatter(partial)

    def attn_join(
        self, add_attn, residual: torch.Tensor, branch: torch.Tensor, eps: float, next_norm
    ):
        """The attention-side join and the pre-FFN norm of the shard, on the cluster boundary kernel (the replicated hop's join)."""
        alpha, beta = add_attn.coefficients()
        return _boundary.cluster_boundary(
            residual,
            branch,
            None,
            alpha,
            beta,
            next_norm.weight,
            eps,
            next_norm.variance_epsilon,
            norm_fp32_residual=add_attn._preqkv_norm_fp32,
            max_rows=MAX_SHARD,
        )

    def moe_forward(
        self, moe, hidden_states: torch.Tensor, attn_metadata, rows: int
    ) -> torch.Tensor:
        """The layer's MoE on the shard: route and pool the shard, gather, experts over every row, reduce-scatter, unpool the shard."""
        experts = moe.experts
        routing = experts.routing_method
        main = torch.cuda.current_stream()
        prepare = getattr(moe, "_prepare_stream", None)
        overlap = (
            prepare is not None and hidden_states.is_cuda and not torch.compiler.is_compiling()
        )
        if overlap:
            prepare.wait_stream(main)
        with moe.nvtx("router"):
            logits = router_logits(moe, hidden_states, rows)
            routed = _sp_moe.shard_routing(routing, logits, rows)
        if routed is None:
            raise RuntimeError(
                "decode sequence parallel: the shard routing kernel declined (see moe.shard_routing)"
            )
        with torch.cuda.stream(prepare) if overlap else contextlib.nullcontext(), moe.nvtx("pool"):
            prepared = moe.prepare_expert_input(project(moe.pooler, hidden_states))
        if overlap:
            main.wait_stream(prepare)
            if not torch.cuda.is_current_stream_capturing():
                hidden_states.record_stream(prepare)
                for tensor in (prepared.fp4_tensor, prepared.scaling_factor):
                    tensor.record_stream(main)
        if (
            not isinstance(prepared, Fp4QuantizedTensor)
            or prepared.is_sf_swizzled
            or prepared.fp4_tensor.shape[0] != hidden_states.shape[0]
            or prepared.scaling_factor.numel() % hidden_states.shape[0]
        ):
            raise RuntimeError(
                "decode sequence parallel: the pre-expert quantization is not per-row NVFP4"
            )
        fp4, scale = prepared.fp4_tensor, prepared.scaling_factor
        g_fp4, g_scale, g_selected, g_weights = self.coll.moe_gather(
            fp4, scale, routed[0], routed[1]
        )
        scale_tail = tuple(scale.shape[1:]) if scale.dim() > 1 else ()
        pooled = Fp4QuantizedTensor(
            g_fp4[:rows].reshape((rows, *fp4.shape[1:])),
            g_scale[:rows].reshape((rows, *scale_tail) if scale_tail else (-1,)),
            is_sf_swizzled=False,
        )
        router_logits_stand_in = _sp_moe.routed_placeholder(
            routing, g_selected[:rows], g_weights[:rows], rows
        )
        with moe.nvtx("experts"):
            outputs = experts(
                pooled,
                router_logits_stand_in,
                do_finalize=False,
                output_dtype=hidden_states.dtype,
                all_rank_num_tokens=attn_metadata.all_rank_num_tokens
                if attn_metadata is not None
                else None,
                use_dp_padding=False,
            )
        if not isinstance(outputs, (list, tuple)) or len(outputs) != 3:
            raise RuntimeError(
                f"decode sequence parallel: the experts returned {type(outputs).__name__}, not the unfinalized triple"
            )
        gemm2_output, _, expanded_idx_to_permuted_idx = outputs
        with moe.nvtx("router"):
            _, token_final_scales = routing.apply(router_logits_stand_in)
        routing.clear_routing_memo()
        with moe.nvtx("finalize"):
            combined = _sp_moe.finalize_to(
                moe,
                gemm2_output,
                expanded_idx_to_permuted_idx,
                token_final_scales,
                rows,
                hidden_states.dtype,
            )
        with moe.nvtx("all_reduce"):
            combined = self.coll.moe_scatter(combined)
        with moe.nvtx("unpool"):
            return project(moe.unpooler, combined)


def create(model) -> Optional[DecodeSequenceParallel]:
    """The model's row-sharded decode path, or None (switched off, or refused: logged once)."""
    if not enabled():
        return None
    reason = refusal(model)
    if reason is not None:
        logger.warning(f"[musespark_open] decode sequence parallel: not installed: {reason}")
        return None
    return DecodeSequenceParallel(model)
