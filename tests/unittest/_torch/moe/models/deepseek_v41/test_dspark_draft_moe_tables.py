# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DSpark draft MoE (TRTLLM-Gen MXFP4 x MXFP8) on the draft route kernel's routing tables gives the
self-routing run's output bit for bit, finalized or not, eagerly and in a CUDA graph (SM107: on the
FC2 cubin, which ``moe_lowm_fc2`` does not stand in for there)."""

import dataclasses
from contextlib import ExitStack

import pytest
import torch
from _torch.moe.quantize_utils import MXFP4MXFP8QuantizeUtil
from transformers import PretrainedConfig

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_deepseekv4 import DeepseekV4Gate
from tensorrt_llm._torch.modules.mhc.mhc_lowm import MoeUnfinalized
from tensorrt_llm._torch.moe.fused_moe import SwigluActivation, create_moe
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_sm_version() not in (100, 103, 107)
    or not IS_CUTLASS_DSL_AVAILABLE,
    reason="SM100/SM103/SM107 TRTLLM-Gen MXFP4 x MXFP8 cubins and CuTe DSL required",
)
_SM107 = torch.cuda.is_available() and get_sm_version() == 107

_EXPERTS, _TOP_K, _SCALE, _HIDDEN, _INTER, _CLAMP = 128, 3, 2.5, 1024, 512, 10.0


def _combined(parts, rows):
    """The un-finalized rows summed over top-k in FP32 and rounded once."""
    fc2, scales, perm = parts
    shared = torch.zeros(rows, fc2.shape[-1], dtype=torch.bfloat16, device="cuda")
    return MoeUnfinalized(shared, fc2, scales.view(rows, -1), perm.view(rows, -1)).finalize()


@torch.inference_mode()
def test_draft_moe_on_route_kernel_tables(monkeypatch):
    from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import MxE4m3MxE2m1BlockScaleMoERunner
    from tensorrt_llm._torch.models.modeling_deepseekv41 import _MOE_CUTE_FC2_ROWS
    from tensorrt_llm._torch.models.modeling_dspark_v41 import _enable_dspark_draft_moe
    from tensorrt_llm._torch.moe.fused_moe.trtllm_gen import decode_moe

    other = torch.nn.Identity()
    _enable_dspark_draft_moe(other)
    assert not getattr(other, "sm103_draft_moe", False)

    on_tables = []
    cute_calls = []
    run_cute_fc2 = decode_moe.run_cute_fc2
    forward = MxE4m3MxE2m1BlockScaleMoERunner.forward
    selected_tactic = None

    def recording(self, inputs, tactic=[-1, -1], routing_tables=None, **kw):  # noqa: B006
        if selected_tactic is not None:
            tactic = selected_tactic
        on_tables.append(
            (
                self.do_finalize,
                self.sm103_draft_moe,
                routing_tables is not None and tactic[0] in kw.get("routing_tiles", ()),
            )
        )
        return forward(self, inputs, tactic=tactic, routing_tables=routing_tables, **kw)

    def recording_fc2(*args, **kwargs):
        cute_calls.append(kwargs["mx"])
        return run_cute_fc2(*args, **kwargs)

    monkeypatch.setattr(MxE4m3MxE2m1BlockScaleMoERunner, "forward", recording)
    monkeypatch.setattr(decode_moe, "run_cute_fc2", recording_fc2)
    monkeypatch.setenv("ENABLE_PERFECT_ROUTER", "0")
    monkeypatch.setenv("TLLM_USE_FINE_GRAINED_SYNC", "0")
    quant_config = QuantConfig(quant_algo=QuantAlgo.W4A8_MXFP4_MXFP8)
    model_config = ModelConfig(
        pretrained_config=PretrainedConfig(
            hidden_size=_HIDDEN,
            intermediate_size=_INTER,
            num_experts=_EXPERTS,
            torch_dtype=torch.bfloat16,
        ),
        mapping=Mapping(world_size=1, rank=0, tp_size=1),
        quant_config=quant_config,
        moe_backend="TRTLLM",
        max_num_tokens=256,
    )
    from tensorrt_llm._torch.autotuner import autotune

    with torch.device("cuda"), ExitStack() as stack:
        torch.manual_seed(1703)
        gate = DeepseekV4Gate(
            _HIDDEN,
            _EXPERTS,
            top_k=_TOP_K,
            n_group=1,
            topk_group=1,
            routed_scaling_factor=_SCALE,
            is_hashed=False,
            dtype=torch.bfloat16,
        )
        gate.weight.copy_(torch.randn_like(gate.weight) / _HIDDEN**0.5)
        assert gate.e_score_correction_bias is not None
        gate.e_score_correction_bias.copy_(torch.randn(_EXPERTS, dtype=torch.float32) * 0.05)
        weights = MXFP4MXFP8QuantizeUtil(
            num_experts=_EXPERTS,
            dtype=torch.bfloat16,
            intermediate_size=_INTER,
            hidden_size=_HIDDEN,
            quant_config=quant_config,
            swiglu_alpha=1.0,
            swiglu_beta=0.0,
            swiglu_limit=_CLAMP,
        ).create_weights(input_hidden_alignment=128)
        modules = {}
        for opt_in in (False, True):
            moe = stack.enter_context(
                create_moe(
                    routing_method=gate.routing_method,
                    model_config=model_config,
                    reduce_results=False,
                    activation=SwigluActivation(clamp=_CLAMP),
                )
            )
            if opt_in:
                _enable_dspark_draft_moe(moe)
            assert moe.backend.sm103_draft_moe is opt_in
            if opt_in:
                assert moe.backend.cute_fc2_rows == _MOE_CUTE_FC2_ROWS
            moe.load_weights([weights])
            moe.post_load_weights()
            modules[opt_in] = moe
        plain, tabled = modules[False], modules[True]

        for m in (1, 5, 8):
            selected_tactic = None
            x = torch.randn(m, _HIDDEN, dtype=torch.bfloat16)
            logits = gate(x)

            def run(moe, finalize=True):
                return moe(x, logits, all_rank_num_tokens=[m], do_finalize=finalize)

            # The tables replace the routing of tuned tactics whose tile they cover.
            with autotune():
                run(plain), run(plain, False)
            if m == 5 and not _SM107:
                native = MxE4m3MxE2m1BlockScaleMoERunner(
                    _EXPERTS, _TOP_K, 1, 1, _INTER, _HIDDEN, _INTER, 0, _EXPERTS, _SCALE, 2, 0
                )
                kernel = native.get_runner()
                selected_tactic = next(
                    list(tactic)
                    for tactic in kernel.get_valid_configs(
                        _TOP_K, _HIDDEN, _INTER, _EXPERTS, m, _HIDDEN, _INTER
                    )
                    if tactic[0] == 8
                    and decode_moe.fc2_cubin_tile_k(kernel, native.act_type, list(tactic), mx=True)
                    is not None
                )
            on_tables.clear()
            expected = run(plain)
            expected_rows = _combined(run(plain, False), m)
            assert on_tables == [(True, False, False), (False, False, False)]
            on_tables.clear()
            cute_calls.clear()
            assert torch.equal(run(tabled).view(torch.int16), expected.view(torch.int16))
            # Un-finalized, the runner reports the tile it ran so later calls lay out only its table.
            got_rows = _combined(run(tabled, False), m)
            assert torch.equal(got_rows.view(torch.int16), expected_rows.view(torch.int16))
            assert on_tables == [(True, True, True), (False, True, True)]
            if m == 5:
                assert cute_calls == ([] if _SM107 else [True])

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                run(tabled), run(tabled, False)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            on_tables.clear()
            with torch.cuda.graph(graph):
                captured = run(tabled)
                captured_parts = run(tabled, False)
            assert on_tables == [(True, True, True), (False, True, True)]
            for _ in range(2):
                x.copy_(torch.randn_like(x))
                logits.copy_(gate(x))
                graph.replay()
                expected = run(plain)
                assert torch.equal(captured.view(torch.int16), expected.view(torch.int16))
                assert torch.equal(
                    _combined(captured_parts, m).view(torch.int16),
                    _combined(run(plain, False), m).view(torch.int16),
                )


_CUTE_HIDDEN, _CUTE_INTER = 5120, 512


@pytest.mark.skipif(not _SM107, reason="the SM107 fused draft router and CuTe MXFP8 x MXFP4 pair")
@torch.inference_mode()
def test_draft_moe_cute_pair_matches_a_cubin_tactic(monkeypatch):
    """SM107, at most 8 rows: the fused router and the CuTe MXFP8 x MXFP4 pair give the draft route kernel's routing
    and a tile-8 cubin tactic's bits, eager and replayed, also into a Lamport FC2 buffer and on the TEP16 schedule."""
    from tensorrt_llm._torch.attention.kernels.blackwell.dspark.draft_routing import (
        dspark_draft_route_mxfp8,
    )
    from tensorrt_llm._torch.attention.kernels.blackwell.dspark.fused_draft_router_sm107 import (
        fused_draft_router_route_mxfp8_tables,
    )
    from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import MxE4m3MxE2m1BlockScaleMoERunner
    from tensorrt_llm._torch.models.modeling_dspark_v41 import _enable_dspark_draft_moe
    from tensorrt_llm._torch.modules.low_m_gemm import bf16_lowm_linear
    from tensorrt_llm._torch.moe.fused_moe.trtllm_gen.draft_cute_mx import (
        draft_cute_plan,
        draft_cute_run,
        draft_lamport_buffer,
    )

    forward = MxE4m3MxE2m1BlockScaleMoERunner.forward
    forced = {"tactic": None}

    def forcing(self, inputs, tactic=[-1, -1], routing_tables=None, **kw):  # noqa: B006
        return forward(
            self, inputs, tactic=forced["tactic"] or tactic, routing_tables=routing_tables, **kw
        )

    monkeypatch.setattr(MxE4m3MxE2m1BlockScaleMoERunner, "forward", forcing)
    monkeypatch.setenv("ENABLE_PERFECT_ROUTER", "0")
    monkeypatch.setenv("TLLM_USE_FINE_GRAINED_SYNC", "0")
    quant_config = QuantConfig(quant_algo=QuantAlgo.W4A8_MXFP4_MXFP8)
    model_config = ModelConfig(
        pretrained_config=PretrainedConfig(
            hidden_size=_CUTE_HIDDEN,
            intermediate_size=_CUTE_INTER,
            num_experts=_EXPERTS,
            torch_dtype=torch.bfloat16,
        ),
        mapping=Mapping(world_size=1, rank=0, tp_size=1),
        quant_config=quant_config,
        moe_backend="TRTLLM",
        max_num_tokens=256,
    )
    with torch.device("cuda"), ExitStack() as stack:
        torch.manual_seed(1707)
        gate = DeepseekV4Gate(
            _CUTE_HIDDEN,
            _EXPERTS,
            top_k=_TOP_K,
            n_group=1,
            topk_group=1,
            routed_scaling_factor=_SCALE,
            is_hashed=False,
            dtype=torch.bfloat16,
        )
        gate.weight.copy_(torch.randn_like(gate.weight) / _CUTE_HIDDEN**0.5)
        gate.e_score_correction_bias.copy_(torch.randn(_EXPERTS, dtype=torch.float32) * 0.05)
        weights = MXFP4MXFP8QuantizeUtil(
            num_experts=_EXPERTS,
            dtype=torch.bfloat16,
            intermediate_size=_CUTE_INTER,
            hidden_size=_CUTE_HIDDEN,
            quant_config=quant_config,
            swiglu_alpha=1.0,
            swiglu_beta=0.0,
            swiglu_limit=_CLAMP,
        ).create_weights(input_hidden_alignment=128)
        moe = stack.enter_context(
            create_moe(
                routing_method=gate.routing_method,
                model_config=model_config,
                reduce_results=False,
                activation=SwigluActivation(clamp=_CLAMP),
            )
        )
        _enable_dspark_draft_moe(moe)
        moe.load_weights([weights])
        moe.post_load_weights()
        leaf = moe.backend
        native = MxE4m3MxE2m1BlockScaleMoERunner(
            _EXPERTS,
            _TOP_K,
            1,
            1,
            _CUTE_INTER,
            _CUTE_HIDDEN,
            _CUTE_INTER,
            0,
            _EXPERTS,
            _SCALE,
            2,
            0,
        )
        kernel = native.get_runner()
        matched = {}
        for m in (1, 5, 8):
            x = torch.randn(m, _CUTE_HIDDEN, dtype=torch.bfloat16)
            plan = draft_cute_plan(leaf, x, gate)
            assert plan is not None, f"{m} rows: the CuTe pair declines"
            logits = bf16_lowm_linear(x, gate.weight)
            bias = gate.routing_method.callable_e_score_correction_bias()
            fused = fused_draft_router_route_mxfp8_tables(
                x, gate.weight, bias, _TOP_K, _SCALE, plan.weights_dtype, 0, _EXPERTS, 8
            )
            assert fused is not None
            ref = dspark_draft_route_mxfp8(
                logits,
                bias,
                x,
                _TOP_K,
                _SCALE,
                plan.weights_dtype,
                local_experts=(0, _EXPERTS),
                routing_tiles=(8,),
            )
            for got, want in zip(fused[:4], ref[:4]):
                assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))
            # every (token, k) lands in a padded row of a CTA of its own expert
            e2p, p2t, cta_expert = fused[4][0], fused[4][1], fused[4][2]
            for i, perm in enumerate(e2p[: m * _TOP_K].tolist()):
                assert p2t[perm].item() == i // _TOP_K
                assert cta_expert[perm // 8].item() == fused[0].view(-1)[i].item()
            cute = _combined(draft_cute_run(plan, x), m)
            tep16 = dataclasses.replace(plan, tep16=True)
            assert torch.equal(
                _combined(draft_cute_run(tep16, x), m).view(torch.int16), cute.view(torch.int16)
            )
            for p in (plan, tep16):
                buf = draft_lamport_buffer(leaf, x.device)
                polled = draft_cute_run(p, x, buf)
                assert polled[0].data_ptr() == buf.data_ptr()
                assert torch.equal(_combined(polled, m).view(torch.int16), cute.view(torch.int16))
                named = torch.zeros(buf.shape[0], dtype=torch.bool)
                named[polled[2][polled[2] >= 0].long()] = True
                assert bool((buf.view(torch.int16)[~named] == -1).all()), (
                    "a word no pick names was written"
                )
            # the cubins at every tile-8 tactic of the call: the pair is one of them bit for bit
            hits = []
            for tactic in kernel.get_valid_configs(
                _TOP_K, _CUTE_HIDDEN, _CUTE_INTER, _EXPERTS, m, _CUTE_HIDDEN, _CUTE_INTER
            ):
                if tactic[0] != 8:
                    continue
                forced["tactic"] = list(tactic)
                rows = _combined(moe(x, logits, all_rank_num_tokens=[m], do_finalize=False), m)
                if torch.equal(rows.view(torch.int16), cute.view(torch.int16)):
                    hits.append(list(tactic))
            forced["tactic"] = None
            assert hits, f"{m} rows: no tile-8 cubin tactic gives the CuTe pair's bits"
            matched[m] = hits
            # CUDA-graph replay of the planned call on new rows == the eager call
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                draft_cute_run(plan, x)
            torch.cuda.current_stream().wait_stream(s)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = draft_cute_run(plan, x)
            for _ in range(2):
                x.copy_(torch.randn_like(x))
                graph.replay()
                assert torch.equal(
                    _combined(captured, m).view(torch.int16),
                    _combined(draft_cute_run(plan, x), m).view(torch.int16),
                )
        print(f"CuTe pair == cubin tactics: {matched}")
