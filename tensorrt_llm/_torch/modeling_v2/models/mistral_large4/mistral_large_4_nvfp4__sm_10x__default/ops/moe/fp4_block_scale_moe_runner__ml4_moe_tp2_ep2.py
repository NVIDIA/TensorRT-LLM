# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVFP4-weight / NVFP4-activation mixture-of-experts layer: caller-supplied
top-k + grouped FC1 GEMM + gated activation + NVFP4 requantization + grouped
FC2 GEMM + routing-weighted combine, in one trtllm-gen call.

Target-local variant for `mistral_large_4_nvfp4__sm_10x__default` certifying
the 4-rank layouts on sm_103, in particular fallback (b) MoE TP2 x EP2
(`hidden=6144`, `intermediate=3072`, `num_experts=128`, `top_k=4`,
`local_num_experts=64`, `local_expert_offset` in `{0, 64}`) alongside the
default target's `tp4` (`I=1536`, `E_local=128`), `tep4` (`I=6144`,
`E_local=32`), and `dep4` (`I=6144`, `E_local=32`, gathered up to 131072)
geometries. Derived from `catalog/moe/fp4_block_scale_moe_runner.py`.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: NVFP4 block size: one e4m3 scale per 16 elements along K.
SF_VEC_SIZE = 16

#: Largest e2m1 magnitude, and the largest finite e4m3 magnitude. Their product
#: is the global scale a checkpoint's `input_scale` encodes.
E2M1_MAX = 6.0
E4M3_MAX = 448.0

#: `act_type` for SwiGlu, the only activation this entry certifies.
ACT_TYPE_SWIGLU = 0

#: Top of the certified single-rank token column for Mistral Large 4's
#: attention-TP layouts (`tp4`, `tep4`, and `tp4` + MoE TP2 x EP2); `dep4`
#: gathers four ranks up to 131072 tokens.
MAX_CERTIFIED_TOKENS = 32768

#: The 16 e2m1 code points in code order: sign bit 3, exponent bits 2:1,
#: mantissa bit 0.
_E2M1_VALUES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)

#: One expert stack's `(codes, block scales)`, unshuffled and unswizzled.
Operand = Tuple[torch.Tensor, torch.Tensor]

#: Mistral Large 4 routed-expert base dimensions.
_ML4_BASE = dict(hidden=6144, num_experts=128, top_k=4, routing="renormalized")


def _e2m1_rne(a: torch.Tensor) -> torch.Tensor:
    """Round to nearest even on the e2m1 grid, saturating at +-6.

    The grid step is 0.5 below 2, 1 below 4 and 2 above -- the binade step of
    e2m1's three exponents, the subnormal binade sharing the first normal one's.
    `torch.round` is banker's rounding, which is the format's ties-to-even-code
    rule: 0.25 -> 0, 0.75 -> 1, 1.25 -> 1, 1.75 -> 2, 2.5 -> 2, 3.5 -> 4,
    5.0 -> 4.
    """
    step = torch.where(a.abs() < 2.0, 0.5, torch.where(a.abs() < 4.0, 1.0, 2.0))
    return torch.sign(a) * torch.clamp(torch.round(a.abs() / step) * step, max=E2M1_MAX)


def quantize_nvfp4(x: torch.Tensor, global_scale: float) -> torch.Tensor:
    """NVFP4 quantize-dequantize of `x` under `global_scale`.

    Per 16 consecutive columns: `sf = e4m3(g * blockmax / 6)` and
    `data = e2m1(x * g / sf)`, returning `data * sf` -- the value a downstream
    block-scaled MMA multiplies, which is `g` times the reconstruction of `x`.
    This models the FC1 epilogue, which the entry's test pins bit-exactly.
    """
    rows, cols = x.shape
    blocks = x.reshape(rows, cols // SF_VEC_SIZE, SF_VEC_SIZE)
    sf = (
        (global_scale * blocks.abs().amax(dim=-1, keepdim=True) / E2M1_MAX)
        .clamp(max=E4M3_MAX)
        .to(torch.float8_e4m3fn)
        .float()
    )
    out_scale = torch.where(sf == 0, torch.zeros_like(sf), global_scale / sf)
    return (_e2m1_rne(blocks * out_scale) * sf).reshape(rows, cols)


def dequantize_nvfp4(codes: torch.Tensor, block_scales: torch.Tensor) -> torch.Tensor:
    """One expert's `[N, K]` fp32 weight from its codes and e4m3 block scales."""
    table = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=codes.device)
    return table[codes.long()] * block_scales.float().repeat_interleave(SF_VEC_SIZE, dim=1)


class Fp4BlockScaleMoeRunner(OpWrapper):
    """One NVFP4-weight MoE layer over NVFP4 (e2m1 + e4m3 block-scale)
    activations, entered pre-routed (`torch.ops.trtllm.fp4_block_scale_moe_runner`,
    compiled-in trtllm-gen C++/cubin kernel registered in
    `tensorrt_llm/_torch/custom_ops/trtllm_gen_custom_ops.py`).

    The caller owns top-k: `topk_ids` carries global expert ids and
    `topk_weights` the combine weights, neither renormalized here. This rank
    answers for `[local_expert_offset, local_expert_offset + local_num_experts)`
    and contributes zero for every other id. Under `mistral_large_4_nvfp4__sm_10x__default`:
    - `tep4` / `dep4`: 32-wide expert windows at full intermediate 6144;
    - `tp4`: all 128 experts local at offset 0, intermediate sliced to 1536;
    - `tp4` + MoE TP2 x EP2: 64-wide expert windows (`offset` in `{0, 64}`)
      at half intermediate 3072, where the four ranks' `(ep_rank, moe_tp_rank)`
      partials sum to the full 128-expert, whole-width (6144) layer output.

    With `do_finalize=True` the result is a one-element list holding the
    combined `[T, H]` bf16 rows, or an empty tensor when `output` was given.
    With `do_finalize=False` it is three tensors: per-slot expert rows, an
    unwritten scale buffer, and the expanded-index -> permuted-row map.
    """

    ARCHS = frozenset({Arch.SM_103})

    ML4_TP2_EP2 = dict(_ML4_BASE, intermediate=3072, local_num_experts=64)
    ML4_TP4 = dict(_ML4_BASE, intermediate=1536, local_expert_offset=0, local_num_experts=128)
    ML4_EP4 = dict(_ML4_BASE, intermediate=6144, local_num_experts=32)

    CELLS: tuple[Cell, ...] = (
        # Fallback (b): MoE TP2 x EP2 (E_local=64, I=3072) across decode graphs,
        # routing/finalize/GEMM-tile kernel-switch edges, offsets 0 and 64, and
        # max_num_tokens=32768.
        Cell(
            why="ML4 MoE TP2xEP2 decode graph batch 1, offset 0 (static-block perm, tile 8)",
            spec=dict(tokens=1, local_expert_offset=0, **ML4_TP2_EP2),
        ),
        Cell(
            why="ML4 MoE TP2xEP2 decode graph batch 2, offset 0",
            spec=dict(tokens=2, local_expert_offset=0, **ML4_TP2_EP2),
        ),
        Cell(
            why="ML4 MoE TP2xEP2 decode graph batch 4, offset 0 (static-block perm upper edge)",
            spec=dict(tokens=4, local_expert_offset=0, **ML4_TP2_EP2),
        ),
        Cell(
            why="ML4 MoE TP2xEP2 5 tokens, offset 0 (dynamic-block perm lower edge)",
            spec=dict(tokens=5, local_expert_offset=0, **ML4_TP2_EP2),
        ),
        Cell(
            why="ML4 MoE TP2xEP2 decode graph batch 8, offset 0",
            spec=dict(tokens=8, local_expert_offset=0, **ML4_TP2_EP2),
        ),
        Cell(
            why="ML4 MoE TP2xEP2 13 tokens, offset 0 (single-cluster perm lower edge)",
            spec=dict(tokens=13, local_expert_offset=0, **ML4_TP2_EP2),
        ),
        Cell(
            why="ML4 MoE TP2xEP2 decode graph batch 16, offset 0",
            spec=dict(tokens=16, local_expert_offset=0, **ML4_TP2_EP2),
        ),
        Cell(
            why="ML4 MoE TP2xEP2 decode graph batch 16, offset 64 (upper expert window)",
            spec=dict(tokens=16, local_expert_offset=64, **ML4_TP2_EP2),
        ),
        Cell(
            why="ML4 MoE TP2xEP2 50 tokens, offset 64 (vector-load finalize lower edge)",
            spec=dict(tokens=50, local_expert_offset=64, **ML4_TP2_EP2),
        ),
        Cell(
            why="ML4 MoE TP2xEP2 256 tokens, offset 0 (tile 16 regime)",
            spec=dict(tokens=256, local_expert_offset=0, **ML4_TP2_EP2),
        ),
        Cell(
            why="ML4 MoE TP2xEP2 1024 tokens, offset 64 (tile 64 regime)",
            spec=dict(tokens=1024, local_expert_offset=64, **ML4_TP2_EP2),
        ),
        Cell(
            why="ML4 MoE TP2xEP2 4096 tokens, offset 0 (tile 256 regime)",
            spec=dict(tokens=4096, local_expert_offset=0, **ML4_TP2_EP2),
        ),
        Cell(
            why="ML4 MoE TP2xEP2 8192 tokens, offset 0 (single-cluster perm upper edge)",
            spec=dict(tokens=8192, local_expert_offset=0, **ML4_TP2_EP2),
        ),
        Cell(
            why="ML4 MoE TP2xEP2 8193 tokens, offset 64 (cooperative perm lower edge)",
            spec=dict(tokens=8193, local_expert_offset=64, **ML4_TP2_EP2),
        ),
        Cell(
            why="ML4 MoE TP2xEP2 32768 tokens, offset 0 (max_num_tokens prefill envelope)",
            spec=dict(tokens=32768, local_expert_offset=0, **ML4_TP2_EP2),
        ),
        Cell(
            why="ML4 MoE TP2xEP2 32768 tokens, offset 64 (max_num_tokens upper window)",
            spec=dict(tokens=32768, local_expert_offset=64, **ML4_TP2_EP2),
        ),
        # Anchor cells for tp4 (I=1536, E_local=128), tep4 (I=6144, E_local=32),
        # and dep4 (I=6144, E_local=32, gathered up to 131072).
        Cell(
            why="ML4 tp4 anchor: 16 tokens, I=1536, all 128 experts local",
            spec=dict(tokens=16, **ML4_TP4),
        ),
        Cell(
            why="ML4 tp4 anchor: 32768 tokens, I=1536, all 128 experts local",
            spec=dict(tokens=32768, **ML4_TP4),
        ),
        Cell(
            why="ML4 tep4 anchor: 16 tokens, I=6144, last 32-wide window (offset 96)",
            spec=dict(tokens=16, local_expert_offset=96, **ML4_EP4),
        ),
        Cell(
            why="ML4 tep4 anchor: 32768 tokens, I=6144, last 32-wide window (offset 96)",
            spec=dict(tokens=32768, local_expert_offset=96, **ML4_EP4),
        ),
        Cell(
            why="ML4 dep4 anchor: 64 gathered tokens (4x16 decode graph), I=6144, offset 0",
            spec=dict(tokens=64, local_expert_offset=0, **ML4_EP4),
        ),
        Cell(
            why="ML4 dep4 anchor: 131072 gathered tokens (4x32768 prefill envelope), I=6144, offset 0",
            spec=dict(tokens=131072, local_expert_offset=0, **ML4_EP4),
        ),
    )

    note = """
    Compiled-in trtllm-gen C++/cubin kernel (`torch.ops.trtllm.fp4_block_scale_moe_runner`,
    registered in `tensorrt_llm/_torch/custom_ops/trtllm_gen_custom_ops.py` over
    `cpp/tensorrt_llm/thop/moe/trtllmGen/fp4BlockScaleMoe.cpp`; SM100f cubins).

    Certified pre-routed only (`routing_logits=None`, `act_type=0` SwiGlu,
    `gemm1_bias`/`gemm1_alpha`/`gemm1_beta`/`gemm1_clamp_limit`/`gemm2_bias` all `None`,
    `TLLM_USE_FINE_GRAINED_SYNC` unset). `hidden_states_scale` is the linear
    (unswizzled) e4m3 block-scale layout (`fp4_quantize(x, g1, 16, False, False)`).

    Mistral Large 4 MoE TP2 x EP2 (`H=6144`, `I=3072`, `num_experts=128`, `top_k=4`,
    `local_num_experts=64`, `local_expert_offset` in `{0, 64}`):
    - Kernel switches by token count: permutation takes static-block for `1..4`,
      dynamic-block for `5..12`, single-cluster for `13..8192`, and expert-count
      init + cooperative from `8193..32768`; finalize takes scalar for `1..49` and
      vector loads from `50` (`numBlocksX=24`, `24*50=1200 >= 1184`); cold fallback
      GEMM token tile is `nextPowerOfTwo(T * 4 / 64) = nextPowerOfTwo(T / 16)`
      clamped to `8..256` (8 up to 128, 16 for 129..256, 32 for 257..512, 64 for
      513..1024, 128 for 1025..2048, 256 from 2049).
    - Operand layout at `I=3072` (slice cut before layout): `gemm1_weights`
      `[64, 6144, 3072]` uint8, `gemm1_weights_scale` `[64, 6144, 384]` e4m3,
      `gemm2_weights` `[64, 6144, 1536]` uint8, `gemm2_weights_scale`
      `[64, 6144, 192]` e4m3. `6144 % 128 == 0`, `384 % 4 == 0`, `192 % 4 == 0`,
      so `shuffle_matrix` and `block_scale_interleave` add zero padding.
    - 4-rank partial sum: each rank owns one `(ep_rank, moe_tp_rank)` quadrant
      of `{0..63, 64..127} x {0..3072, 3072..6144}`. Because FC1-output NVFP4
      requantization runs in 16-element blocks under one layer-wide global scale
      and `3072 = 192 * 16`, no block straddles the width split; summing all four
      partials matches the whole-width (I=6144), 128-expert reference.
    - Measurements on sm_103 (NVIDIA GB300):
      * All 22 cells in `CELLS`: worst element deviation 6.10 ulp (at T=4096,
        I=3072), p99.9 <= 1.35 ulp, relative RMS 0.68-0.74 ulp, cosine similarity
        >= 0.999996 across all cells; out-of-window rows bitwise zero.
      * 4-rank quadrant partial sum (`{0..63, 64..127} x {0..3072, 3072..6144}`)
        at T in `{1, 16, 256, 4096}` against whole-width (I=6144), 128-expert
        `reference`: single quadrant worst 1.98 elt / 0.70 rms ulp; 4-rank fp32
        sum worst 2.91 elt / 0.84 rms ulp; 4-rank bf16 running sum worst
        3.32 elt / 1.00 rms ulp. Negative controls: dropping any quadrant
        >= 127.4 rms ulp, duplicating quadrant 0 >= 180.8 rms ulp, wrong offset
        (0 vs 64) 360.6 rms ulp, no scale swizzle 264.0 rms ulp, no row shuffle
        362.4 rms ulp, gate/up swapped 243.4 rms ulp.
      * CUDA graph capture and replay: bitwise identical to eager across fresh
        inputs and routing at batches `{1, 2, 4, 8, 16}` for MoE TP2xEP2
        (offsets 0 and 64), `tp4` (I=1536, E_local=128), and `tep4` (I=6144,
        E_local=32, offset 96), and at gathered batches `{4, 8, 16, 32, 64}` for
        `dep4` (I=6144, E_local=32, offset 0).
      * Cold fallback batch invariance: bitwise identical to the leading T rows
        of one 8193-token call across every routing/finalize/GEMM-tile edge.
      * Autotuner warm-up at `tune_max_num_tokens=32768`: 15 cache entries,
        12 distinct non-fallback tactics, shared across offsets 0 and 64 with
        zero re-profiling; warm outputs bitwise identical to cold at all 8 tested
        counts `1..32768` at both offsets.

    Hard limits (sm_103, Mistral Large 4 MoE TP2 x EP2, 32768 tokens):
      gemm1_weights  local expert e starts at e2m1 element e * 2I * H
                     (37,748,736 per expert at I=3072); experts 57..63 start past
                     2^31 elements and expert 56 straddles 2^31 (tensor holds
                     2,415,919,104 elements, 1,207,959,552 bytes). Probed via
                     top-experts routing onto experts 60..63 (offset 0) and
                     124..127 (offset 64).
      permuted rows  allocated `(64 + (4T - 64) // 256) * 256 = 147,200` at
                     T=32768, tile 256; bf16 gemm2 output is 904,396,800 elements
                     (1,808,793,600 bytes), below 2^31 byte offset (row 174,763).
      gemm1 output   147,200 x 1536 bytes = 226,099,200 bytes -- below 2^31.
      dep4 anchor    at T=131072, I=6144, E_local=32, permuted rows reach 532,224
                     (bf16 FC2 output 3,269,984,256 elements / 6.54 GB, past 2^31
                     in both bytes and elements).
      fp32 indices   no index passes through fp32 (avg_tokens_per_expert max is
                     2048 at MoE TP2xEP2 32768 tokens and 16384 at dep4 131072).

    Not certified here:
    - `do_finalize=False` and caller-provided `output=` as serving modes
      (only used in contract unit checks);
    - in-kernel routing (`routing_logits != None`);
    - `TLLM_USE_FINE_GRAINED_SYNC=1`;
    - token counts > 32768 for `tp4`, `tep4`, and MoE TP2 x EP2, or > 131072 for
      `dep4`;
    - CUDA graph batch sizes outside `{1, 2, 4, 8, 16}` (and `{4, 8, 16, 32, 64}`
      gathered for `dep4`), or graphs captured on a warm autotuned tactic;
    - architectures other than `sm_103` (`sm_100`, `sm_107`, `sm_120`);
    - 8-rank layouts (`tp8`, `tep8`, `dep8`) and intermediate widths other than
      `{1536, 3072, 6144}`;
    - multi-process execution of the 4-rank partial sum (the op holds no
      cross-rank state; the four quadrants are summed in one process here, while
      the inter-rank sum belongs to the comm ops).
    """

    def __call__(
        self,
        routing_logits: Optional[torch.Tensor],
        routing_bias: Optional[torch.Tensor],
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm1_weights_scale: torch.Tensor,
        gemm1_bias: Optional[torch.Tensor],
        gemm1_alpha: Optional[torch.Tensor],
        gemm1_beta: Optional[torch.Tensor],
        gemm1_clamp_limit: Optional[torch.Tensor],
        gemm2_weights: torch.Tensor,
        gemm2_weights_scale: torch.Tensor,
        gemm2_bias: Optional[torch.Tensor],
        output1_scale_scalar: torch.Tensor,
        output1_scale_gate_scalar: torch.Tensor,
        output2_scale_scalar: torch.Tensor,
        num_experts: int,
        top_k: int,
        n_group: Optional[int],
        topk_group: Optional[int],
        intermediate_size: int,
        local_expert_offset: int,
        local_num_experts: int,
        routed_scaling_factor: Optional[float],
        routing_method_type: int,
        do_finalize: bool,
        act_type: int = 0,
        topk_weights: Optional[torch.Tensor] = None,
        topk_ids: Optional[torch.Tensor] = None,
        output: Optional[torch.Tensor] = None,
        tune_max_num_tokens: int = 8192,
        use_dp: bool = False,
    ) -> list[torch.Tensor]:
        return torch.ops.trtllm.fp4_block_scale_moe_runner(
            routing_logits,
            routing_bias,
            hidden_states,
            hidden_states_scale,
            gemm1_weights,
            gemm1_weights_scale,
            gemm1_bias,
            gemm1_alpha,
            gemm1_beta,
            gemm1_clamp_limit,
            gemm2_weights,
            gemm2_weights_scale,
            gemm2_bias,
            output1_scale_scalar,
            output1_scale_gate_scalar,
            output2_scale_scalar,
            num_experts,
            top_k,
            n_group,
            topk_group,
            intermediate_size,
            local_expert_offset,
            local_num_experts,
            routed_scaling_factor,
            routing_method_type,
            do_finalize,
            act_type,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=output,
            tune_max_num_tokens=tune_max_num_tokens,
            use_dp=use_dp,
        )

    def reference(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        up: Operand,
        gate: Operand,
        down: Operand,
        fc2_global_scale: float,
        local_expert_offset: int = 0,
        local_num_experts: Optional[int] = None,
    ) -> torch.Tensor:
        """The layer, in plain torch over dequantized weights, fp32 throughout.

        The documented exception to mirroring: `__call__` takes the *prepared*
        operands -- packed e2m1 codes, shuffled rows, swizzled scales -- and a
        reference given those would be re-deriving the layout rather than the
        computation. So this takes the per-expert `(codes, scales)` pairs the
        layout was built from, which is where a target's checkpoint starts too,
        plus the routing this call was entered with.

        `up`, `gate` and `down` are each `(codes[E, M, K], scales[E, M, K/16])`
        in their unshuffled, unswizzled form, one e2m1 code (0..15) per weight
        element. `topk_ids` carries *global* ids; this rank contributes only for
        the ids its window owns, and every other slot contributes zero.

        The FC1 activation is requantized to NVFP4 under `fc2_global_scale`
        before FC2, matching the kernel's FC1 epilogue.
        """
        num_tokens, hidden = hidden_states.shape
        up_c, up_s = up
        gt_c, gt_s = gate
        dn_c, dn_s = down
        local_num_experts = up_c.shape[0] if local_num_experts is None else local_num_experts
        out = torch.zeros(num_tokens, hidden, dtype=torch.float32, device=hidden_states.device)
        for local_e in range(local_num_experts):
            tok, slot = (topk_ids == local_expert_offset + local_e).nonzero(as_tuple=True)
            if tok.numel() == 0:
                continue
            xe = hidden_states[tok]
            u = xe @ dequantize_nvfp4(up_c[local_e], up_s[local_e]).t()
            g = xe @ dequantize_nvfp4(gt_c[local_e], gt_s[local_e]).t()
            act = u * g * torch.sigmoid(g)
            act = quantize_nvfp4(act, fc2_global_scale) / fc2_global_scale
            y = act @ dequantize_nvfp4(dn_c[local_e], dn_s[local_e]).t()
            out.index_add_(0, tok, y * topk_weights[tok, slot].float().unsqueeze(1))
        return out

    def is_valid(
        self,
        routing_logits: Optional[torch.Tensor],
        routing_bias: Optional[torch.Tensor],
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm1_weights_scale: torch.Tensor,
        gemm1_bias: Optional[torch.Tensor],
        gemm1_alpha: Optional[torch.Tensor],
        gemm1_beta: Optional[torch.Tensor],
        gemm1_clamp_limit: Optional[torch.Tensor],
        gemm2_weights: torch.Tensor,
        gemm2_weights_scale: torch.Tensor,
        gemm2_bias: Optional[torch.Tensor],
        output1_scale_scalar: torch.Tensor,
        output1_scale_gate_scalar: torch.Tensor,
        output2_scale_scalar: torch.Tensor,
        num_experts: int,
        top_k: int,
        n_group: Optional[int],
        topk_group: Optional[int],
        intermediate_size: int,
        local_expert_offset: int,
        local_num_experts: int,
        routed_scaling_factor: Optional[float],
        routing_method_type: int,
        do_finalize: bool,
        act_type: int = 0,
        topk_weights: Optional[torch.Tensor] = None,
        topk_ids: Optional[torch.Tensor] = None,
        output: Optional[torch.Tensor] = None,
        tune_max_num_tokens: int = 8192,
        use_dp: bool = False,
    ) -> None:
        """The two ways this op takes an input and answers it wrongly.

        Everything else a caller can get wrong here the op rejects loudly.
        """
        for name, tensor in (
            ("routing_logits", routing_logits),
            ("routing_bias", routing_bias),
            ("hidden_states", hidden_states),
            ("hidden_states_scale", hidden_states_scale),
            ("gemm1_weights", gemm1_weights),
            ("gemm1_weights_scale", gemm1_weights_scale),
            ("gemm1_bias", gemm1_bias),
            ("gemm1_alpha", gemm1_alpha),
            ("gemm1_beta", gemm1_beta),
            ("gemm1_clamp_limit", gemm1_clamp_limit),
            ("gemm2_weights", gemm2_weights),
            ("gemm2_weights_scale", gemm2_weights_scale),
            ("gemm2_bias", gemm2_bias),
            ("output1_scale_scalar", output1_scale_scalar),
            ("output1_scale_gate_scalar", output1_scale_gate_scalar),
            ("output2_scale_scalar", output2_scale_scalar),
            ("topk_weights", topk_weights),
            ("topk_ids", topk_ids),
            ("output", output),
        ):
            if tensor is not None:
                assert tensor.is_contiguous(), (
                    f"{name} must be contiguous; a strided view is read as if dense "
                    "and silently produces wrong results"
                )

        assert gemm1_weights.shape[-1] * 2 % 256 == 0, (
            "hidden size (gemm1_weights.shape[-1] * 2) must be a multiple of 256; "
            "the prepared block-scale layout is silently misread otherwise"
        )


fp4_block_scale_moe_runner = Fp4BlockScaleMoeRunner()
