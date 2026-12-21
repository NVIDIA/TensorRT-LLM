# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test of the family's routed-expert module layer (``ops/moe/k3r_experts.py``).

One MoE layer of random checkpoint-format NVFP4 experts (E2M1 codes and power-of-two E4M3 block
scales drawn directly, weight global scales 1, so every weight is exact in FP32) is loaded through
``K3Nvfp4Experts.load_expert`` / ``finalize`` and run through ``K3RoutedExperts.forward``.

``CUTEDSL`` (SM103 / SM107):

* against an FP32 reference on the same NVFP4 input (the module's own quantization) with the
  FC1 output requantized to NVFP4 as the kernel does;
* with ``x`` written on another stream and joined through ``input_ready_event``, and chunked
  (``max_chunk_tokens`` below the token count): the plain call's output up to the order of the
  finalize's BF16 scatter-add (:data:`ORDER_ULP`).

``CUTEDSL_FC12`` (SM107 only; skipped elsewhere): the output with a pre-zeroed output and counters
(``new_zeroed_output`` + ``zero_on_side_stream``) is the plain call's up to the scatter-add order,
and the same with die-major weights and die-local claiming from 24 tokens where the GPU has two
dies.

    pytest -s test_modeling_v2_k3r_experts.py
"""

from functools import partial
from unittest.mock import create_autospec

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import (
    IS_CUTLASS_DSL_AVAILABLE,
    IS_CUTLASS_DSL_RUBIN_AVAILABLE,
)
from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.common.weights import (
    K3CuteDslNvfp4WeightsSpec,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.ops.moe.cute_dsl_nvfp4_experts import (
    cute_dsl_grouped_gemm_nvfp4_experts,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.ops.moe.k3_fc12_experts import (
    k3_fc12_experts,
)
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.cutedsl import (
    CUTEDSL_FUSED_FC12_NVFP4_ID,
    CUTEDSL_GROUPED_GEMM_NVFP4_ID,
    build_cutedsl_nvfp4_weight_layout,
)
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.mapping import Mapping

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, validating  # noqa: E402

from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.ops.moe import (  # noqa: E402
    k3r_experts as kx,
)

pytestmark = pytest.mark.skipif(
    not IS_CUTLASS_DSL_AVAILABLE
    or not torch.cuda.is_available()
    or get_sm_version() not in (103, 107)
    or (get_sm_version() == 107 and not IS_CUTLASS_DSL_RUBIN_AVAILABLE),
    reason="the K3 CuTe DSL routed experts run on SM103 / SM107",
)

DEV = "cuda"
NUM_EXPERTS, TOP_K, HIDDEN, INTER = 64, 8, 1024, 512
SITU_BETA, SITU_LINEAR_BETA = 4.0, 4.0
SV = 16
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
FP4_RANGE = 448.0 * 6.0
needs_fc12 = pytest.mark.skipif(
    get_sm_version() != 107 or not IS_CUTLASS_DSL_RUBIN_AVAILABLE,
    reason="CUTEDSL_FC12 runs on SM107 with the Rubin CuTe DSL",
)


def _rand_nvfp4(n: int, k: int, gen: torch.Generator):
    """``(packed uint8 [n, k / 2], scales e4m3 [n, k / 16], fp32 value [n, k])``."""
    codes = torch.randint(0, 16, (n, k), dtype=torch.uint8, device=DEV, generator=gen)
    exps = torch.randint(-2, 1, (n, k // SV), device=DEV, generator=gen).float()
    sf = torch.exp2(exps).to(torch.float8_e4m3fn)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    value = torch.tensor(E2M1, device=DEV)[codes.long()] * sf.float().repeat_interleave(SV, 1)
    return packed, sf, value


def _situ(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    situ = SITU_BETA * torch.tanh(gate / SITU_BETA) * torch.sigmoid(gate)
    return situ * (SITU_LINEAR_BETA * torch.tanh(up / SITU_LINEAR_BETA))


class _Layer:
    """Random experts, a routing and an input, with the global scales calibrated on them."""

    def __init__(self, num_tokens: int, seed: int) -> None:
        gen = torch.Generator(device=DEV).manual_seed(seed)
        self.experts = []
        for _ in range(NUM_EXPERTS):
            w1 = _rand_nvfp4(INTER, HIDDEN, gen)  # gate
            w3 = _rand_nvfp4(INTER, HIDDEN, gen)  # up
            w2 = _rand_nvfp4(HIDDEN, INTER, gen)
            self.experts.append((w1, w3, w2))
        self.x = (torch.randn(num_tokens, HIDDEN, device=DEV, generator=gen) * 0.5).to(
            torch.bfloat16
        )
        scores = torch.rand(num_tokens, NUM_EXPERTS, device=DEV, generator=gen)
        self.ids = scores.topk(TOP_K, dim=1).indices.to(torch.int32)
        self.weights = torch.rand(num_tokens, TOP_K, device=DEV, generator=gen)
        self.g1 = FP4_RANGE / self.x.float().abs().max().item()
        amax = 0.0
        with torch.no_grad():
            for e, (w1, w3, _) in enumerate(self.experts):
                tok = (self.ids == e).any(dim=1).nonzero().flatten()
                if tok.numel():
                    xe = self.x.float()[tok]
                    act = _situ(xe @ w1[2].t(), xe @ w3[2].t())
                    amax = max(amax, act.abs().max().item())
        self.g2 = FP4_RANGE / amax

    def load(self, module: torch.nn.Module) -> None:
        b = module.backend
        b.prepare_streaming_load()
        one = torch.ones((), dtype=torch.float32, device=DEV)
        for slot, e in enumerate(range(b.slot_start, b.slot_end)):
            w1, w3, w2 = self.experts[e]
            b.load_expert(
                global_expert_id=e,
                local_slot_id=slot,
                w1_weight=w1[0],
                w1_weight_scale=w1[1],
                w1_weight_scale_2=one,
                w1_input_scale=one / self.g1,
                w2_weight=w2[0],
                w2_weight_scale=w2[1],
                w2_weight_scale_2=one,
                w2_input_scale=one / self.g2,
                w3_weight=w3[0],
                w3_weight_scale=w3[1],
                w3_weight_scale_2=one,
                w3_input_scale=one / self.g1,
            )
        b.finalize()
        torch.cuda.synchronize()

    def route(self, logits, offset, num_local):
        """The fixed top-k of the tokens whose index :func:`_token_logits` wrote in column 0 (the
        module routes each chunk on its slice of the logits)."""
        del offset, num_local
        rows = logits[:, 0].long()
        return kx.SortedRouting(self.ids[rows], self.weights[rows], None)

    def reference(self, module, op) -> torch.Tensor:
        """FP32 MoE on the module's own NVFP4 input, the FC1 output requantized to NVFP4."""
        x_q, x_sf = module.quantize_input(self.x)
        x_q, x_sf = x_q.view(torch.uint8), x_sf.view(torch.uint8)
        codes = torch.stack([x_q & 0x0F, x_q >> 4], dim=-1).reshape(x_q.shape[0], HIDDEN).long()
        scale = x_sf.view(torch.float8_e4m3fn).float().repeat_interleave(SV, 1)
        x = torch.tensor(E2M1, device=DEV)[codes] * scale / self.g1
        return op.reference(
            x,
            self.ids,
            self.weights,
            ((g[2], u[2], d[2]) for g, u, d in self.experts),
            self.g2,
            SITU_BETA,
            SITU_LINEAR_BETA,
        )


def _family(kernels: str = "CUTEDSL", max_chunk_tokens: int = 8192, **fc12) -> torch.nn.Module:
    return kx.K3RoutedExperts(
        kernels=kernels,
        hidden_size=HIDDEN,
        intermediate_size=INTER,
        launch_sm=get_sm_version(),
        make_weights_spec=partial(
            K3CuteDslNvfp4WeightsSpec,
            sm=get_sm_version(),
            impl_id=(
                CUTEDSL_FUSED_FC12_NVFP4_ID
                if kernels == "CUTEDSL_FC12"
                else CUTEDSL_GROUPED_GEMM_NVFP4_ID
            ),
        ),
        num_experts=NUM_EXPERTS,
        top_k=TOP_K,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        layer_idx=0,
        situ_beta=SITU_BETA,
        situ_linear_beta=SITU_LINEAR_BETA,
        aux_stream=torch.cuda.Stream(),
        max_chunk_tokens=max_chunk_tokens,
        **fc12,
    ).to(DEV)


def _token_logits(num_tokens: int) -> torch.Tensor:
    """Router logits that carry each token's index in column 0, for :meth:`_Layer.route`."""
    logits = torch.zeros(num_tokens, NUM_EXPERTS, device=DEV)
    logits[:, 0] = torch.arange(num_tokens, device=DEV)
    return logits


def _forward(module, layer, **kwargs) -> torch.Tensor:
    logits = _token_logits(layer.x.shape[0])
    with torch.inference_mode():
        out = module(layer.x, logits, route=layer.route, **kwargs)
    torch.cuda.synchronize()
    return out


@pytest.mark.parametrize(
    "num_tokens", [c.spec["tokens"] for c in cute_dsl_grouped_gemm_nvfp4_experts.CELLS]
)
def test_cutedsl_against_fp32_reference(num_tokens):
    """The kernel and the reference read the same NVFP4 operands; they differ in accumulation
    order, the kernel's SiTU approximations and the FC1 outputs whose E2M1 code that flips. The
    shared FP4 suite measures that at up to ~16 bf16 ulp of the row's largest per element and
    ~1 ulp relative RMS (``_fp4_moe_test_utils._assert_moe_close``); the gates are 32 / 4."""
    layer = _Layer(num_tokens, seed=num_tokens)
    module = _family()
    layer.load(module)
    op = cute_dsl_grouped_gemm_nvfp4_experts
    with validating(op):
        got = _forward(module, layer)
    want = layer.reference(module, op)
    assert_within_ulp(got, want, 32, 4)


#: The finalize GEMM scatter-adds each token's ``TOP_K`` weighted expert rows into the BF16
#: output with atomics, in an order that varies run to run; each add rounds at the scale of its
#: partial sum. Two runs of one input differ by that alone: on GB300, five runs of 24 / 200 tokens
#: (top-8) differ in a third to a half of the elements, by up to 3.5 bf16 ulp of the row's largest
#: and 0.97 ulp in relative RMS. Gates: 8 element / 2 RMS.
ORDER_ULP, ORDER_RMS_ULP = 8, 2


def test_cutedsl_first_forward_after_restore_and_dwdp_rebind() -> None:
    """Each change to the live weights must be visible on the very next grouped launch."""
    from tensorrt_llm._torch.modules.dwdp.weight_manager import DWDPWeightManager

    layer = _Layer(1, seed=7)
    source = _family()
    layer.load(source)
    state = source.state_dict()
    reference = layer.reference(source, cute_dsl_grouped_gemm_nvfp4_experts)
    module = _family()
    module.load_state_dict(state)
    assert_within_ulp(_forward(module, layer), reference, 32, 4)

    # A stale binding would read the cleared copy after assign=True replaces the Parameters.
    for parameter in module.parameters():
        parameter.zero_()
    module.load_state_dict(state, assign=True)
    plain = _forward(module, layer)
    assert_within_ulp(plain, reference, 32, 4)
    assert plain.count_nonzero() > 0

    backend = module.backend
    # The setup collective installs new alpha Parameters. wait_and_bind keeps each
    # large Parameter and repoints its storage to the current full expert bank.
    backend.fc2_alpha = torch.nn.Parameter(-backend.fc2_alpha, requires_grad=False)
    banks = iter((backend.w2_weight.detach(), torch.zeros_like(backend.w2_weight)))

    def wait_and_bind(backend_module, layer_idx):
        backend_module.w2_weight.data = next(banks)

    manager = create_autospec(DWDPWeightManager, instance=True)
    manager.wait_and_bind.side_effect = wait_and_bind
    module.dwdp_manager = manager
    module.enable_dwdp = True
    assert_within_ulp(_forward(module, layer), -plain, ORDER_ULP, ORDER_RMS_ULP)
    assert _forward(module, layer).count_nonzero() == 0
    assert manager.finish_layer.call_count == 2


def test_cutedsl_joins_input_stream_and_chunks():
    layer = _Layer(96, seed=7)
    module = _family()
    layer.load(module)
    plain = _forward(module, layer)

    # x written on a side stream after a delay; the forward routes, then joins it.
    side = torch.cuda.Stream()
    ready = torch.cuda.Event()
    x_src = layer.x.clone()
    layer.x = torch.empty_like(x_src)
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        torch.cuda._sleep(50_000_000)
        layer.x.copy_(x_src)
        ready.record()
    late = _forward(module, layer, input_ready_event=ready)
    assert_within_ulp(late, plain, ORDER_ULP, ORDER_RMS_ULP)

    chunked = _family(max_chunk_tokens=40)
    layer.load(chunked)
    out = _forward(chunked, layer)
    assert out.shape == plain.shape
    assert_within_ulp(out, plain, ORDER_ULP, ORDER_RMS_ULP)


def test_construction_refuses_fc12_options_on_cutedsl():
    for kwargs in ({"sm_reserve": 16}, {"die_major": True}, {"die_sched_min_tokens": 24}):
        with pytest.raises(ValueError):
            _family(**kwargs)
    with pytest.raises(ValueError):
        _family(kernels="TRTLLM")


@needs_fc12
@pytest.mark.parametrize(
    "num_tokens", [c.spec["tokens"] for c in k3_fc12_experts.CELLS if "ep" not in c.spec]
)
def test_fc12_prezeroed_output(num_tokens):
    layer = _Layer(num_tokens, seed=300 + num_tokens)
    module = _family("CUTEDSL_FC12", sm_reserve=16)
    layer.load(module)
    op = k3_fc12_experts
    with validating(op):
        plain = _forward(module, layer)
    assert_within_ulp(plain, layer.reference(module, op), 32, 4)

    with torch.inference_mode():
        zeroed = module.new_zeroed_output(num_tokens, torch.device(DEV))
        zeroed.buffer.fill_(-1)  # garbage the side stream must clear
        fork = torch.cuda.Event()
        fork.record()
        kx.zero_on_side_stream(zeroed, fork)
        logits = _token_logits(num_tokens)
        out = module(layer.x, logits, route=layer.route, zeroed_output=zeroed)
    torch.cuda.synchronize()
    assert out.data_ptr() == zeroed.output.data_ptr()
    assert_within_ulp(out, plain, ORDER_ULP, ORDER_RMS_ULP)


@needs_fc12
@torch.inference_mode()
def test_fc12_prezero_cuda_graph_replay() -> None:
    """Replay Helix8's prezero and routed path with new rows at the captured addresses."""
    tokens = 8
    layer = _Layer(tokens, seed=512)
    module = _family("CUTEDSL_FC12", sm_reserve=16)
    layer.load(module)
    logits = _token_logits(tokens)
    x = layer.x.clone()
    batches = (layer.x, layer.x.flip(0))
    expected = [module(batch, logits, route=layer.route).clone() for batch in batches]
    assert not torch.equal(expected[0], expected[1])

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        zeroed = module.new_zeroed_output(tokens, x.device)
        fork = torch.cuda.Event()

        def forward() -> torch.Tensor:
            fork.record()
            kx.zero_on_side_stream(zeroed, fork)
            return module(x, logits, route=layer.route, zeroed_output=zeroed)

        forward()  # Initialize stream events and compile before capture.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = forward()
        assert output.data_ptr() == zeroed.output.data_ptr()
        for batch, reference in zip(batches, expected, strict=True):
            x.copy_(batch)
            zeroed.buffer.fill_(-1)
            graph.replay()
            assert_within_ulp(output, reference, ORDER_ULP, ORDER_RMS_ULP)


@needs_fc12
@torch.inference_mode()
def test_fc12_capture_replays_experts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two chunks tune different routing tiles; a standalone launch keeps its own tile."""
    from itertools import product

    from tensorrt_llm._torch.autotuner import AutoTuner

    tiles = (256, 128)
    num_tokens = len(tiles) + 1
    layer = _Layer(num_tokens, seed=150)
    module = _family("CUTEDSL_FC12", max_chunk_tokens=1)
    layer.load(module)
    expected = layer.reference(module, k3_fc12_experts)
    x, sf = module.quantize_input(layer.x)
    logits = _token_logits(len(tiles))
    chunk_input = kx.Fp4QuantizedTensor(x[:-1], sf[:-1], is_sf_swizzled=False)
    ids, scales = layer.ids[-1:], layer.weights[-1:]
    tables = kx.MoeSortOutputs(*kx.moe_sort(ids, scales, NUM_EXPERTS, TOP_K, 0, NUM_EXPERTS, 256))

    def run() -> torch.Tensor:
        chunks = module(chunk_input, logits, route=layer.route)
        standalone = k3_fc12_experts(
            x[-1:],
            sf[-1:],
            module.backend.bound_weights,
            module.backend.fc2_input_scale,
            tables,
            scales,
            torch.empty_like(chunks[:1]),
            num_experts=NUM_EXPERTS,
            tile_size=256,
            ep_size=1,
            situ_beta=SITU_BETA,
            situ_linear_beta=SITU_LINEAR_BETA,
            reserved_sms=0,
            die_sched_min_tokens=None,
            zeroed_counters=None,
        )
        return torch.cat((chunks, standalone))

    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "get", staticmethod(lambda: tuner))
    cached = iter(tiles)
    lookup = tuner.profiling_cache.search_cache

    def choose_chunk_tile(op, *args, **kwargs):
        if op == kx.TILE_TUNER_KEYS["CUTEDSL_FC12"]:
            return True, 0, next(cached), 0.0
        return lookup(op, *args, **kwargs)

    monkeypatch.setattr(tuner.profiling_cache, "search_cache", choose_chunk_tile)
    with tuner.capture() as capture:
        got = run()
    assert_within_ulp(got, expected, 32, 4)
    # Check all legal combinations, then exercise both MMA widths at every position.
    by_width = {}
    for combination in capture:
        (_, tile_a), (_, a), (_, tile_b), (_, b), (_, standalone) = combination
        assert (tile_a, tile_b) == tiles
        assert (a[0][0], b[0][0], standalone[0][0]) == (*tiles, 256)
        widths = (a[0][1], b[0][1], standalone[0][1])
        assert widths not in by_width
        by_width[widths] = combination
    assert set(by_width) == set(product((128, 256), repeat=num_tokens))
    for widths in ((128, 256, 128), (256, 128, 256)):
        with tuner.replay(by_width[widths]):
            got = run()
        for row, want in zip(got, expected, strict=True):
            assert_within_ulp(row.view(1, -1), want.view(1, -1), 32, 4)


@needs_fc12
@pytest.mark.parametrize("num_tokens", [8, 24, 128])
def test_fc12_die_major(num_tokens):
    layer = _Layer(num_tokens, seed=400 + num_tokens)
    flat = _family("CUTEDSL_FC12", sm_reserve=16)
    layer.load(flat)
    want = _forward(flat, layer)
    module = _family("CUTEDSL_FC12", sm_reserve=16, die_major=True, die_sched_min_tokens=24)
    layer.load(module)
    module.post_load_weights()
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kernels.k3r_moe import die_locality

    if not die_locality.is_die_alternating(module.backend.w3_w1_weight.data):
        pytest.skip("the GPU has no die-alternating memory")
    for name in ("w3_w1_weight", "w2_weight"):
        assert torch.equal(getattr(module.backend, name), getattr(flat.backend, name)), name
    got = _forward(module, layer)
    assert_within_ulp(got, want, ORDER_ULP, ORDER_RMS_ULP)


@needs_fc12
@pytest.mark.parametrize("cell", [c for c in k3_fc12_experts.CELLS if "ep" in c.spec])
def test_fc12_helix8_expert_window(cell: Cell) -> None:
    """Exercise one rank's real expert operand sizes; only one local expert receives rows."""
    spec = cell.spec
    m, h, inter = spec["tokens"], spec["hidden"], spec["intermediate"]
    experts, top_k, ep = spec["experts"], spec["top_k"], spec["ep"]
    local, offset = experts // ep, experts - experts // ep
    gen = torch.Generator(device=DEV).manual_seed(cell.seed_base())
    gate, up = (_rand_nvfp4(inter, h, gen) for _ in range(2))
    down = _rand_nvfp4(h, inter, gen)
    op = k3_fc12_experts
    layout = build_cutedsl_nvfp4_weight_layout(
        h, inter, sm=107, impl_id=CUTEDSL_FUSED_FC12_NVFP4_ID
    )
    fc1, sf1, _ = layout.apply_fc1(torch.cat((up[0], gate[0])), torch.cat((up[1], gate[1])))
    fc2, sf2, _ = layout.apply_fc2(down[0], down[1])

    def bank(operand: torch.Tensor) -> torch.Tensor:
        # Other slots are unreachable. Keep the actual contiguous expert stride the kernel uses.
        value = operand.new_empty((local, *operand.shape))
        value[-1].copy_(operand)
        return value

    # Exact NVFP4 inputs are used in place of a second quantization of the reference.
    x, x_sf, x_float = _rand_nvfp4(m, h, gen)
    ids = torch.arange(top_k, device=DEV, dtype=torch.int32).repeat(m, 1)
    ids[:, -1] = experts - 1
    scales = torch.rand((m, top_k), device=DEV, generator=gen)
    tables = kx.MoeSortOutputs(
        *kx.moe_sort(ids, scales, experts, top_k, offset, local, spec["tile"])
    )
    # The last local slot is the only active expert. A wrong offset must change both alphas.
    distance = torch.arange(local - 1, -1, -1, device=DEV, dtype=torch.float32)
    fc1_alpha = 0.5 + distance / 512
    down_scale = 2.0 + distance / 128
    g2 = 8.0
    view = kx.NvFp4WeightView(
        bank(fc1),
        bank(sf1),
        fc1_alpha,
        bank(fc2),
        bank(sf2),
        down_scale / g2,
        local,
        offset,
        layout=layout,
    )
    out = torch.empty((m, h), device=DEV, dtype=torch.bfloat16)
    with validating(op):
        got = op(
            x,
            x_sf,
            view,
            torch.tensor(g2, device=DEV),
            tables,
            scales,
            out,
            num_experts=experts,
            tile_size=spec["tile"],
            ep_size=ep,
            situ_beta=4.0,
            situ_linear_beta=25.0,
            reserved_sms=16,
            die_sched_min_tokens=None,
            zeroed_counters=None,
        )
    want = op.reference(
        x_float,
        ids,
        scales,
        [(gate[2] * 0.5, up[2] * 0.5, down[2] * 2.0)],
        g2,
        4.0,
        25.0,
        experts - 1,
    )
    assert_within_ulp(got, want, 32, 4)
