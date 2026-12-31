# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused mixture-of-experts layer: expert permutation + grouped FC1/FC2 GEMMs
with a gated activation between them + routing-weighted combine, in one call.

Everything a target author needs is below and all of it is checked: what the
op computes (`reference`), what it refuses (`is_valid`), how close the two
must be and why (the test's `_compare`), and the range CI drives (`CELLS`).
"""

from __future__ import annotations

from typing import List, Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.cutlass import (
    assert_cutlass_unquantized_weights_match_layout,
    build_cutlass_unquantized_launch_layout,
)
from tensorrt_llm._torch.moe.core.cutlass.unquantized import (
    CutlassUnquantizedMoEWeights,
    validate_cutlass_unquantized_packed_layout,
)


def _r1(experts_local: int, inter: int, ep_size: int, tp_size: int, **rest) -> dict:
    """One rank's share of the R1-0528 MTP layer's MoE (hidden 7168, top-8 over 256
    experts): `experts_local` of them at `inter` of the 2048-wide intermediate. Spelled
    out in every cell so a cell prints as a complete configuration rather than a delta."""
    return dict(
        hidden=7168,
        topk=8,
        experts_local=experts_local,
        inter=inter,
        ep_size=ep_size,
        tp_size=tp_size,
        **rest,
    )


class FusedMoe(OpWrapper):
    """One MoE layer over pre-routed tokens; returns a fresh `[T, hidden]`.

    Fusion boundary: permutation, both GEMMs, the gated activation between
    them, and the routing-weighted combine. Routing itself happens before the
    call (`noaux_tc_op`), and the op\'s own `n_group`/`topk_group` stay inert.

    Of this op\'s ~50 parameters the shipped call sets fourteen. The rest --
    biases, the quantized paths, LoRA, alltoall, min-latency, the swiglu
    alpha/beta/limit triple -- are left at their defaults and are not
    certified here. `activation_type=5` is Swiglu in *this* op\'s enum, which
    is not the trtllm-gen runner\'s enum of the same name.

    `tp_size` / `tp_rank` change nothing on the certified path: the op reads
    the intermediate width off the FC2 weight, and the TP rank only decides
    which rank adds the FC2 bias, which is absent. A moe_tp split is therefore
    a narrower intermediate in the weights, which is what the I=512 and I=1024
    cells certify.
    """

    #: What CI drives: the MTP layer's MoE at each share the default target
    #: admits MTP at -- (experts on the rank, intermediate on the rank) --
    #: and, at the dep4 share, how many tokens arrive in a chunk and which
    #: expert window this rank owns.
    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode: a single token, the shape that dominates serving",
            spec=_r1(64, 2048, ep_size=4, tp_size=1, num_tokens=1, ep_rank=0, tp_rank=0),
        ),
        Cell(
            why="a mid-sized batch between the decode and chunk-bound extremes",
            spec=_r1(64, 2048, ep_size=4, tp_size=1, num_tokens=256, ep_rank=0, tp_rank=0),
        ),
        Cell(
            why="the chunk bound itself: the target splits the gathered token "
            "set at 8192 because that is where this op stops being certified",
            spec=_r1(64, 2048, ep_size=4, tp_size=1, num_tokens=8192, ep_rank=0, tp_rank=0),
        ),
        Cell(
            why="a non-zero expert window -- rank 3 owns global ids [192, 256), "
            "so an off-by-one in the window lands on the wrong experts",
            spec=_r1(64, 2048, ep_size=4, tp_size=1, num_tokens=256, ep_rank=3, tp_rank=0),
        ),
        Cell(
            why="token count not a multiple of anything: the tail path",
            spec=_r1(64, 2048, ep_size=4, tp_size=1, num_tokens=37, ep_rank=1, tp_rank=0),
        ),
        Cell(
            why="moe_tp4 (tp4, dep4 with moe tp4): every expert, a quarter of the "
            "intermediate each, I=512",
            spec=_r1(256, 512, ep_size=1, tp_size=4, num_tokens=256, ep_rank=0, tp_rank=1),
        ),
        Cell(
            why="moe tp2 x ep4 (tp8): 64 experts at half the intermediate, I=1024",
            spec=_r1(64, 1024, ep_size=4, tp_size=2, num_tokens=256, ep_rank=2, tp_rank=1),
        ),
        Cell(
            why="ep8 (dep8): 32 experts per rank, the narrowest window, rank 5 "
            "owns global ids [160, 192)",
            spec=_r1(32, 2048, ep_size=8, tp_size=1, num_tokens=256, ep_rank=5, tp_rank=0),
        ),
    )

    note = """
    Tokens whose expert id falls outside this rank\'s window contribute
    nothing; a token routed entirely outside it comes back as zeros. That is
    the mechanism expert parallelism rests on, not an error, and the
    reference reproduces it.

    Repeated ids in one token\'s top-k are summed, not deduplicated.

    The autotuner\'s hot path is exercised by test_r1_mtp_autotuned_tactics
    rather than by a cell: what a tuning pass leaves in its cache is the
    tuner\'s behaviour, and `misc/test_autotuner.py` owns it.
    """

    def __call__(
        self,
        input: torch.Tensor,
        token_selected_experts: torch.Tensor,
        token_final_scales: Optional[torch.Tensor],
        fc1_expert_weights: Optional[torch.Tensor],
        fc1_expert_biases: Optional[torch.Tensor],
        fc2_expert_weights: Optional[torch.Tensor],
        fc2_expert_biases: Optional[torch.Tensor],
        output_dtype: torch.dtype,
        quant_scales: List[torch.Tensor],
        input_sf: Optional[torch.Tensor] = None,
        swizzled_input_sf: bool = True,
        swiglu_alpha: Optional[torch.Tensor] = None,
        swiglu_beta: Optional[torch.Tensor] = None,
        swiglu_limit: Optional[torch.Tensor] = None,
        tp_size: int = 1,
        tp_rank: int = 0,
        ep_size: int = 1,
        ep_rank: int = 0,
        cluster_size: int = 1,
        cluster_rank: int = 0,
        enable_alltoall: bool = False,
        use_deepseek_fp8_block_scale: bool = False,
        use_w4_group_scaling: bool = False,
        use_int8_woq_per_channel: bool = False,
        use_mxfp8_act_scaling: bool = False,
        min_latency_mode: bool = False,
        use_fused_finalize: bool = True,
        tune_max_num_tokens: int = 8192,
        tuner_num_tokens: Optional[int] = None,
        tuner_top_k: Optional[int] = None,
        activation_type: int = 5,  # ActivationType.Swiglu
        unpadded_hidden_size: Optional[int] = None,
        out_tensor: Optional[torch.Tensor] = None,
        use_dynamic_fc2_scale: bool = False,
        use_mxfp8_weight_scaling: bool = False,
        fc1_lora_ranks: Optional[torch.Tensor] = None,
        fc1_lora_weight_ptrs: Optional[torch.Tensor] = None,
        fc2_lora_ranks: Optional[torch.Tensor] = None,
        fc2_lora_weight_ptrs: Optional[torch.Tensor] = None,
        gated_lora_ranks: Optional[torch.Tensor] = None,
        gated_lora_weight_ptrs: Optional[torch.Tensor] = None,
        host_request_types: Optional[torch.Tensor] = None,
        host_context_lengths: Optional[torch.Tensor] = None,
        lora_max_low_rank: int = 0,
        fc1_slot_lora_ranks: Optional[torch.Tensor] = None,
        fc1_slot_lora_weight_ptrs: Optional[torch.Tensor] = None,
        fc2_slot_lora_ranks: Optional[torch.Tensor] = None,
        fc2_slot_lora_weight_ptrs: Optional[torch.Tensor] = None,
        gated_slot_lora_ranks: Optional[torch.Tensor] = None,
        gated_slot_lora_weight_ptrs: Optional[torch.Tensor] = None,
        token_to_slot: Optional[torch.Tensor] = None,
        *,
        weights: Optional[CutlassUnquantizedMoEWeights] = None,
    ) -> List[torch.Tensor]:
        """Run one MoE layer over pre-routed tokens.

        Returns `[out]` with `out` a fresh `[num_tokens, hidden_size]` tensor in
        `output_dtype`, or `[]` when `out_tensor` is given (written in place).
        """
        if weights is not None:
            fc1_expert_weights = weights.fc1_weight
            fc1_expert_biases = weights.fc1_bias
            fc2_expert_weights = weights.fc2_weight
            fc2_expert_biases = weights.fc2_bias
        assert fc1_expert_weights is not None and fc2_expert_weights is not None, (
            "fc1_expert_weights and fc2_expert_weights (or weights bundle) are required"
        )
        return torch.ops.trtllm.fused_moe(
            input,
            token_selected_experts,
            token_final_scales,
            fc1_expert_weights,
            fc1_expert_biases,
            fc2_expert_weights,
            fc2_expert_biases,
            output_dtype,
            quant_scales,
            input_sf=input_sf,
            swizzled_input_sf=swizzled_input_sf,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            swiglu_limit=swiglu_limit,
            tp_size=tp_size,
            tp_rank=tp_rank,
            ep_size=ep_size,
            ep_rank=ep_rank,
            cluster_size=cluster_size,
            cluster_rank=cluster_rank,
            enable_alltoall=enable_alltoall,
            use_deepseek_fp8_block_scale=use_deepseek_fp8_block_scale,
            use_w4_group_scaling=use_w4_group_scaling,
            use_int8_woq_per_channel=use_int8_woq_per_channel,
            use_mxfp8_act_scaling=use_mxfp8_act_scaling,
            min_latency_mode=min_latency_mode,
            use_fused_finalize=use_fused_finalize,
            tune_max_num_tokens=tune_max_num_tokens,
            tuner_num_tokens=tuner_num_tokens,
            tuner_top_k=tuner_top_k,
            activation_type=activation_type,
            unpadded_hidden_size=unpadded_hidden_size,
            out_tensor=out_tensor,
            use_dynamic_fc2_scale=use_dynamic_fc2_scale,
            use_mxfp8_weight_scaling=use_mxfp8_weight_scaling,
            fc1_lora_ranks=fc1_lora_ranks,
            fc1_lora_weight_ptrs=fc1_lora_weight_ptrs,
            fc2_lora_ranks=fc2_lora_ranks,
            fc2_lora_weight_ptrs=fc2_lora_weight_ptrs,
            gated_lora_ranks=gated_lora_ranks,
            gated_lora_weight_ptrs=gated_lora_weight_ptrs,
            host_request_types=host_request_types,
            host_context_lengths=host_context_lengths,
            lora_max_low_rank=lora_max_low_rank,
            fc1_slot_lora_ranks=fc1_slot_lora_ranks,
            fc1_slot_lora_weight_ptrs=fc1_slot_lora_weight_ptrs,
            fc2_slot_lora_ranks=fc2_slot_lora_ranks,
            fc2_slot_lora_weight_ptrs=fc2_slot_lora_weight_ptrs,
            gated_slot_lora_ranks=gated_slot_lora_ranks,
            gated_slot_lora_weight_ptrs=gated_slot_lora_weight_ptrs,
            token_to_slot=token_to_slot,
        )

    def is_valid(
        self,
        input: torch.Tensor,
        token_selected_experts: torch.Tensor,
        token_final_scales: Optional[torch.Tensor],
        fc1_expert_weights: Optional[torch.Tensor],
        fc1_expert_biases: Optional[torch.Tensor],
        fc2_expert_weights: Optional[torch.Tensor],
        fc2_expert_biases: Optional[torch.Tensor],
        output_dtype: torch.dtype,
        quant_scales: List[torch.Tensor],
        input_sf: Optional[torch.Tensor] = None,
        swizzled_input_sf: bool = True,
        swiglu_alpha: Optional[torch.Tensor] = None,
        swiglu_beta: Optional[torch.Tensor] = None,
        swiglu_limit: Optional[torch.Tensor] = None,
        tp_size: int = 1,
        tp_rank: int = 0,
        ep_size: int = 1,
        ep_rank: int = 0,
        cluster_size: int = 1,
        cluster_rank: int = 0,
        enable_alltoall: bool = False,
        use_deepseek_fp8_block_scale: bool = False,
        use_w4_group_scaling: bool = False,
        use_int8_woq_per_channel: bool = False,
        use_mxfp8_act_scaling: bool = False,
        min_latency_mode: bool = False,
        use_fused_finalize: bool = True,
        tune_max_num_tokens: int = 8192,
        tuner_num_tokens: Optional[int] = None,
        tuner_top_k: Optional[int] = None,
        activation_type: int = 5,
        *unused_args: object,
        weights: Optional[CutlassUnquantizedMoEWeights] = None,
        **unused_kwargs: object,
    ) -> None:
        """The one input the op takes and answers wrongly.

        On the unquantized high-precision path the store is done in the
        activation dtype while the output buffer is allocated with
        output_dtype, so a mismatch reinterprets the written bits. Observed to
        return plausible-looking wrong values, never to raise -- which is why
        this is a guard and not a comment.
        """
        if weights is not None:
            is_gated = activation_type == 5
            validate_cutlass_unquantized_packed_layout(weights, is_gated=is_gated)
            expected_layout = build_cutlass_unquantized_launch_layout(
                act_dtype=weights.dtype,
                is_gated=is_gated,
                with_bias=weights.fc1_bias is not None,
            )
            assert_cutlass_unquantized_weights_match_layout(weights, expected_layout)
            assert weights.dtype == input.dtype, (
                f"weights.dtype ({weights.dtype}) must equal input.dtype ({input.dtype})"
            )
            assert input.shape[-1] == weights.hidden_size, (
                f"input.shape[-1] ({input.shape[-1]}) must equal weights.hidden_size "
                f"({weights.hidden_size})"
            )
            fc1_expert_weights = weights.fc1_weight

        unquantized = input.dtype in (torch.bfloat16, torch.float16)
        if (
            unquantized
            and fc1_expert_weights is not None
            and fc1_expert_weights.dtype == input.dtype
        ):
            assert output_dtype == input.dtype, (
                f"output_dtype ({output_dtype}) must equal input.dtype ({input.dtype}) "
                "on the unquantized path; a mismatch is written as raw activation-dtype "
                "bits into an output_dtype buffer and silently gives wrong values"
            )

    def reference(
        self,
        input: torch.Tensor,
        token_selected_experts: torch.Tensor,
        token_final_scales: Optional[torch.Tensor],
        fc1_expert_weights: Optional[torch.Tensor] = None,
        fc1_expert_biases: Optional[torch.Tensor] = None,
        fc2_expert_weights: Optional[torch.Tensor] = None,
        fc2_expert_biases: Optional[torch.Tensor] = None,
        output_dtype: torch.dtype = torch.bfloat16,
        quant_scales: Optional[List[torch.Tensor]] = None,
        *unused_args: object,
        ep_size: int = 1,
        ep_rank: int = 0,
        weights: Optional[CutlassUnquantizedMoEWeights] = None,
        **unused_kwargs: object,
    ) -> torch.Tensor:
        """What the op computes, in plain torch, fp32 through both GEMMs.

        Takes the arguments that change the result rather than mirroring
        `__call__`. The other ~40 are inert on the certified path -- a
        reference that accepted them would have to ignore them, which reads
        as coverage it does not have.

        `fc1_expert_weights[e]` is `[up | gate]` stacked on dim 0. Ids are
        global; this rank owns `[ep_rank * E_local, (ep_rank + 1) * E_local)`
        and everything outside contributes nothing, which is how expert
        parallelism tiles the routing space.
        """
        if weights is not None:
            fc1_expert_weights = weights.fc1_weight
            fc2_expert_weights = weights.fc2_weight
        assert fc1_expert_weights is not None and fc2_expert_weights is not None, (
            "fc1_expert_weights and fc2_expert_weights (or weights bundle) are required"
        )
        num_tokens, hidden = input.shape
        num_local = fc1_expert_weights.shape[0]
        out = torch.zeros(num_tokens, hidden, dtype=torch.float32, device=input.device)
        xf = input.float()
        for local_e in range(num_local):
            mask = token_selected_experts == ep_rank * num_local + local_e
            tok, slot = mask.nonzero(as_tuple=True)
            if tok.numel() == 0:
                continue
            w_up, w_gate = fc1_expert_weights[local_e].float().chunk(2, dim=0)
            h_up = xf[tok] @ w_up.t()
            h_gate = xf[tok] @ w_gate.t()
            gated = h_gate * torch.sigmoid(h_gate)
            # the kernel materializes the FC1 activation in the input dtype
            inter = (gated * h_up).to(input.dtype).float()
            y = inter @ fc2_expert_weights[local_e].float().t()
            weight = (
                torch.ones(tok.numel(), device=input.device)
                if token_final_scales is None
                else token_final_scales[tok, slot].float()
            )
            out.index_add_(0, tok, y * weight.unsqueeze(1))
        return out.to(input.dtype)


fused_moe = FusedMoe()
