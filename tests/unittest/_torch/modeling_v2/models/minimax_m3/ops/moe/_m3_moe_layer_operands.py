# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One rank's MiniMax-M3 MoE layer operands for the decode-engine entries' tests, at the rank's per-rank intermediate
sizes; each ModelCore's ``_m3_moe_operands`` binds a :class:`MoeLayerOperands` to its sizes and its own ``moe_route``.

The routed experts are random checkpoint-format NVFP4 tensors ([w3 (up); w1 (gate)] rows, e4m3 block scales) put
through TRT-LLM's own TRTLLM-Gen NVFP4 loader shuffle (``NVFP4TRTLLMGenFusedMoEMethod._shuffle_all_experts``), which
writes the buffers the engines read in place. The per-expert scalars follow the loader's conventions (act_beta and
act_clamp divided by fc31_alpha, fc31_scale_c = fc2_input_scale x fc31_alpha) and are sized so the FC1 sums land
around the SwiGLU-OAI clamp and the outputs near unit scale. The shared expert's MXFP8 weights come from
mxfp8_quantize with the swizzled scale layout, as the MXFP8 linear method stores them.
"""

import functools
from types import SimpleNamespace

import torch

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import assert_within_ulp  # noqa: E402 — needs the path declared above

H, NUM_EXPERTS, TOP_K = 6144, 128, 4
SWIGLU_ALPHA, SWIGLU_LIMIT = 1.702, 7.0
ROUTED_SCALING = 2.0
MINIMAX2_ROUTING = 5  # RoutingMethodType.MiniMax2
# NVFP4 global scales: 448 x 6 over the amax each side is sized for.
FC31_INPUT_SCALE = 448.0 * 6.0 / 8.0
FC2_INPUT_SCALE = 448.0 * 6.0 / 24.0

# Routing cases: random (up to 4 M distinct experts), and every token on the same four experts (the bias outweighs
# any sigmoid difference), which leaves later slot groups empty.
CONCENTRATED = (5, 40, 77, 126)


def _rand_e4m3_scales(shape, gen) -> torch.Tensor:
    """E4M3 block scales in [0.5, 2): biased exponents 6 and 7, any mantissa."""
    return torch.randint(0x30, 0x40, shape, dtype=torch.uint8, device="cuda", generator=gen).view(
        torch.float8_e4m3fn
    )


def hidden_states(m: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(m, H, device="cuda", generator=gen).to(torch.bfloat16)


class MoeLayerOperands:
    """The operands of one rank whose routed experts have ``i_tp`` intermediate rows per rank (every expert on every
    rank) and whose shared expert has ``shared_i``. ``moe_route``: the ModelCore's reference routing
    (``ops/moe/m3_moe_engine.moe_route``), called as ``moe_route(hidden_fp32, router_weight, bias)``."""

    def __init__(self, *, i_tp: int, shared_i: int, moe_route) -> None:
        self.i_tp = i_tp
        self.shared_i = shared_i
        self._moe_route = moe_route
        self.experts = functools.lru_cache(maxsize=None)(self._experts)

    def _experts(self, seed: int = 20261013):
        """The routed experts and the router of one MoE layer, in the layout and conventions of the TRTLLM-Gen loader.

        Returns a SimpleNamespace: ``tensors`` (the ten expert operands in ``M3MoeState.layer``'s order), ``bias``,
        ``router_weight``, ``fc31_input_scale`` and ``shared`` (gate_up, its scales, down, its scales).
        """
        from tensorrt_llm._torch.moe.fused_moe.quantization import NVFP4TRTLLMGenFusedMoEMethod

        i_tp, shared_i = self.i_tp, self.shared_i
        gen = torch.Generator(device="cuda").manual_seed(seed)
        e = NUM_EXPERTS
        w31 = torch.randint(
            0, 256, (e, 2 * i_tp, H // 2), dtype=torch.uint8, device="cuda", generator=gen
        )
        w2 = torch.randint(
            0, 256, (e, H, i_tp // 2), dtype=torch.uint8, device="cuda", generator=gen
        )
        w31s = _rand_e4m3_scales((e, 2 * i_tp, H // 16), gen)
        w2s = _rand_e4m3_scales((e, H, i_tp // 16), gen)
        module = SimpleNamespace(
            w3_w1_weight=w31,
            w2_weight=w2,
            w3_w1_weight_scale=w31s,
            w2_weight_scale=w2s,
            is_gated_activation=True,
            bias=False,
        )
        NVFP4TRTLLMGenFusedMoEMethod()._shuffle_all_experts(module)
        torch.cuda.synchronize()

        # Raw FC1 sums: rms(x) x FC31_INPUT_SCALE x rms(E2M1 value) x rms(block scale) x sqrt(H) ~ 1.0e5 at
        # rms(x) = 1; fc31_alpha brings them to ~1.5 in the dequantized domain, the FC2 alpha the outputs to ~1.
        base = 1.5 / (FC31_INPUT_SCALE * 2.93 * 1.3 * H**0.5)
        fc31_alpha = base * (0.8 + 0.4 * torch.rand(e, device="cuda", generator=gen))
        fc2_alpha = (0.8 + 0.4 * torch.rand(e, device="cuda", generator=gen)) / (
            FC2_INPUT_SCALE * 2.93 * 1.3 * i_tp**0.5
        )
        tensors = (
            w31,
            w31s,
            w2,
            w2s,
            fc31_alpha,
            FC2_INPUT_SCALE * fc31_alpha,  # fc31_scale_c
            torch.full((e,), SWIGLU_ALPHA, device="cuda"),  # act_alpha
            1.0 / fc31_alpha,  # act_beta: the (up + 1) offset over fc31_alpha
            SWIGLU_LIMIT / fc31_alpha,  # act_clamp over fc31_alpha
            fc2_alpha,
        )
        bias = (0.02 * torch.randn(e, device="cuda", generator=gen)).float()
        router_weight = (
            (torch.randn(e, H, device="cuda", generator=gen) / H**0.5).float().contiguous()
        )
        fc31_input_scale = torch.tensor([FC31_INPUT_SCALE], dtype=torch.float32, device="cuda")

        gu = (0.02 * torch.randn(2 * shared_i, H, device="cuda", generator=gen)).to(torch.bfloat16)
        dn = (0.05 * torch.randn(H, shared_i, device="cuda", generator=gen)).to(torch.bfloat16)
        gu_q, gu_sf = torch.ops.trtllm.mxfp8_quantize(gu, True)
        dn_q, dn_sf = torch.ops.trtllm.mxfp8_quantize(dn, True)
        shared = (gu_q.view(2 * shared_i, H), gu_sf, dn_q.view(H, shared_i), dn_sf)
        return SimpleNamespace(
            tensors=tensors,
            bias=bias,
            router_weight=router_weight,
            fc31_input_scale=fc31_input_scale,
            shared=shared,
        )

    def layer_for(self, state, case: str, shared: bool = True):
        """One layer on ``state`` over :meth:`experts` for a routing case. ``shared=False``: the shared expert's
        weights are zero, so the engine returns the routed part alone (bf16(0 + bf16(routed)))."""
        ops = self.experts()
        bias = ops.bias.clone()
        if case == "concentrated":
            bias[list(CONCENTRATED)] += 1.0
        shared_weights = ops.shared
        if not shared:
            gu, gu_sf, dn, dn_sf = ops.shared
            shared_weights = (torch.zeros_like(gu), gu_sf, torch.zeros_like(dn), dn_sf)
        return state.layer(
            *ops.tensors,
            bias,
            router_weight=ops.router_weight,
            fc31_input_scale=ops.fc31_input_scale,
            shared_weights=shared_weights,
        )

    def stock_routed(
        self, hidden: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor
    ) -> torch.Tensor:
        """The stock TRTLLM-Gen NVFP4 MoE (fp4_quantize, then fp4_block_scale_moe_runner with SwiGLU-OAI) on the given
        routing, over :meth:`experts`: what the built-in MiniMaxM3MoE computes for the routed part."""
        import tensorrt_llm._torch.custom_ops  # noqa: F401 -- registers the stock ops

        ops = self.experts()
        w31, w31s, w2, w2s, fc31_alpha, scale_c, act_alpha, act_beta, act_clamp, fc2_alpha = (
            ops.tensors
        )
        xq, xsf = torch.ops.trtllm.fp4_quantize(hidden, ops.fc31_input_scale, 16, False, False)
        out = torch.ops.trtllm.fp4_block_scale_moe_runner(
            None, None, xq, xsf.view(torch.float8_e4m3fn).flatten(),
            w31, w31s, None, act_alpha, act_beta, act_clamp, w2, w2s, None,
            scale_c, fc31_alpha, fc2_alpha,
            NUM_EXPERTS, TOP_K, None, None, self.i_tp, 0, NUM_EXPERTS, ROUTED_SCALING, MINIMAX2_ROUTING, True, 0,
            topk_weights=topk_weights.to(torch.bfloat16), topk_ids=topk_ids.to(torch.int32),
        )  # fmt: skip
        return out[0] if isinstance(out, (list, tuple)) else out

    def check_routed_part(self, op, state, m: int, seed: int) -> None:
        """The engine's routed part (the shared expert's weights zero) against the engine's ``reference``.

        Tolerance: ``assert_within_ulp`` with element 4 and RMS 0.5 bf16 ulps of each row's scale, the family band of
        the m3_moe engine tests (``compare`` in the ModelCore ``test_modeling_v2_m3_moe_engine.py``). Both sides
        quantize the same operands with the same recipes (the activation's and the intermediate's NVFP4 codes and
        block scales); they differ in summation order (tensor-core fp32 against fp64) and in the PTX approximations
        (rcp / ex2 / tanh). That moves the output only where a value crosses a rounding boundary: one bf16 ulp of a
        slot output or of the sum, or rarely one intermediate NVFP4 code, which reaches the output as one weight
        column's share. Measured on GB300 over every cell, both routing cases and 3 seeds: at most 1.48 ulp element,
        0.18 ulp RMS; a misread recipe measured 12 ulp element, 7 ulp RMS, and a wrong routing moves whole expert
        contributions. The routing itself is covered through the output (the reference routes on its own), so it is
        not compared bit for bit here."""
        layer = self.layer_for(state, "random", shared=False)
        hidden = hidden_states(m, seed=seed)
        out = op(hidden, layer)
        assert_within_ulp(out, op.reference(hidden, layer), element_ulp=4.0, rms_ulp=0.5)
