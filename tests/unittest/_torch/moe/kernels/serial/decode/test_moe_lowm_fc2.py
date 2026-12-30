# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decode-sized CuTe DSL FC2 (decode_moe CUTE_FC2) after the FC1-only trtllm-gen runner vs the runner's own FC2
cubin: bit-identical un-finalized outputs (gemm2 rows, expert weights, expanded -> permuted index), for the NVFP4 and
the MXFP4 x MXFP8 runners, on the runner's routing or a route kernel's tables, eager and replayed in a CUDA graph."""

from types import SimpleNamespace
from typing import NamedTuple

import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._utils import get_sm_version, is_blackwell_datacenter

_SM107 = get_sm_version() == 107
pytestmark = pytest.mark.skipif(
    not (is_blackwell_datacenter() or _SM107), reason="FC2 requires SM100, SM103 or SM107"
)
_datacenter_fc2 = pytest.mark.skipif(_SM107, reason="requires the SM100/SM103 K64 FC2 cubins")

_TILE = 8


class _Shape(NamedTuple):
    """An MoE layer as one rank runs it: ``local_picks`` of a token's ``top_k`` experts are among the rank's
    ``local`` experts (ids 0 .. local - 1), the others are another rank's (ids >= local, ignored)."""

    num_experts: int
    local: int
    hidden: int
    inter: int
    top_k: int
    local_picks: int


_ALL_LOCAL = _Shape(384, 384, 5120, 576, 6, 6)
# An expert-parallel rank of a 512-expert top-10 layer (128 local experts), with all or some picks local.
_EP_LOCAL = _Shape(128, 128, 4096, 512, 10, 10)
_EP_REMOTE = _Shape(512, 128, 4096, 512, 10, 3)


def _runner():
    return torch.classes.trtllm.FP4BlockScaleMoERunner(0)


def _inputs(m, shape, kind):
    torch.manual_seed(11 + m)
    dev = "cuda"
    e, hidden, inter, top_k = shape.local, shape.hidden, shape.inter, shape.top_k
    x = torch.randn(m, hidden, device=dev, dtype=torch.bfloat16)
    gs = (448.0 * 6.0 / x.float().abs().amax()).reshape(1).float()
    xq, xsf = torch.ops.trtllm.fp4_quantize(x, gs, 16, False, False)
    ids = []
    for _ in range(m):
        loc = torch.randperm(e, device=dev)[: shape.local_picks]
        rest = e + torch.randperm(shape.num_experts - e, device=dev)[: top_k - shape.local_picks]
        ids.append(torch.cat([loc, rest])[torch.randperm(top_k, device=dev)])
    ids = torch.stack(ids).int()
    w = torch.softmax(torch.randn(m, top_k, device=dev), -1).to(torch.bfloat16)

    def u8(*s):
        b = torch.randint(0, 256, s, dtype=torch.uint8, device=dev)
        return b & 0x88 if kind == "signed_zeros" else b

    def sf(lo, hi, *s):
        return torch.randint(lo, hi, s, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)

    lo, hi = (0x00, 0x7F) if kind == "full_sf" else (0x28, 0x41)
    w13, w13s = u8(e, 2 * inter, hidden // 2), sf(0x28, 0x41, e, 2 * inter, hidden // 16)
    w2, w2s = u8(e, hidden, inter // 2), sf(lo, hi, e, hidden, inter // 16)
    one = torch.full((e,), 1e-4, device=dev)
    alpha2 = torch.rand(e, device=dev) * 1e-3 + 1e-4
    clamp = torch.full((e,), 1e5, device=dev)
    return (
        ids,
        w,
        (xq, xsf.flatten().view(torch.float8_e4m3fn), w13, w13s, clamp, w2, w2s, one, alpha2),
    )


def _common(shape, ins, ids, w, tactic):
    xq, xsf, w13, w13s, clamp, w2, w2s, one, alpha2 = ins
    return (
        None,
        None,
        xq,
        xsf,
        w13,
        w13s,
        None,
        None,
        None,
        clamp,
        w2,
        w2s,
        None,
        one,
        one,
        alpha2,
        shape.num_experts,
        shape.top_k,
        None,
        None,
        shape.inter,
        0,
        shape.local,
        None,
        1,
        False,
        tactic,
        w,
        ids,
        None,
    )


def _assert_same_expert_rows(got, ref):
    """Same expert row per (token, k), each gathered through its own run's permutation (the routing kernel's
    permuted order may differ between runs). The returned expert weights are the runner's scratch when topk_weights
    are passed in, so they are not compared."""
    pg, pr = got[2].flatten(), ref[2].flatten()
    assert torch.equal(pg >= 0, pr >= 0)
    valid = pr >= 0
    assert int(valid.sum()) > 0
    assert torch.equal(
        got[0][pg[valid].long()].view(torch.int16), ref[0][pr[valid].long()].view(torch.int16)
    )


def _bitwise_tactics(runner, m, shape):
    from tensorrt_llm._torch.moe.fused_moe.trtllm_gen.decode_moe import fc2_cubin_tile_k

    cfg = runner.get_valid_configs(shape.top_k, shape.hidden, shape.inter, shape.local, m)
    tactics = [t for t in cfg if t[0] == _TILE and fc2_cubin_tile_k(runner, 0, list(t)) is not None]
    assert tactics, "no tile-8 tactic whose FC2 cubin the CuTe FC2 reproduces"
    return tactics


def test_fc2_cubin_selection_is_structural():
    """The CuTe FC2 takes the tile-8 FC2 cubins with M128 N8 K64 MMAs on one CTA per tile, whatever their tile K,
    stages, unrolling or scheduler, and no split-K or other MMA shape or dtype; decided from the cubin's options as
    the C++ runner reports them, not from its name."""
    from tensorrt_llm._torch.moe.fused_moe.trtllm_gen.decode_moe import cute_fc2_reproduces

    def options(**over):
        base = dict(
            dtypeA="E2m1",
            dtypeB="E2m1",
            dtypeC="Bfloat16",
            dtypeAcc="Fp32",
            tileM="128",
            tileN="8",
            tileK="256",
            mmaM="128",
            mmaN="8",
            mmaK="64",
            clusterDimX="1",
            clusterDimY="1",
            clusterDimZ="1",
            numSlicesForSplitK="1",
        )
        return {**base, **over}

    assert cute_fc2_reproduces(options())
    assert cute_fc2_reproduces(options(tileK="512"))
    assert not cute_fc2_reproduces(options(clusterDimZ="2", numSlicesForSplitK="2"))
    assert not cute_fc2_reproduces(options(numSlicesForSplitK="2"))
    assert not cute_fc2_reproduces(options(mmaK="128"))
    assert not cute_fc2_reproduces(options(tileN="16", mmaN="16"))
    assert not cute_fc2_reproduces(options(dtypeA="E4m3"))
    assert not cute_fc2_reproduces({})


@_datacenter_fc2
def test_fc2_cubin_options_match_the_cubin_names():
    """Every FC2 cubin the runner offers reports the options its name encodes (tile, MMA shape, cluster, split-K,
    dtypes), so the options-based selection takes exactly the tile-8 M128 N8 K64 single-CTA cubins."""
    import re

    from tensorrt_llm._torch.moe.fused_moe.trtllm_gen.decode_moe import cute_fc2_reproduces
    from tensorrt_llm._torch.utils import ActType_TrtllmGen

    old_name = re.compile(
        r"^bmm_(?P<out>[A-Za-z0-9]+)_(?P<ab>[A-Za-z0-9]+)_(?P<acc>[A-Za-z0-9]+)_Ab\d+_Bb\d+"
        r"_t(?P<tile>\d+x\d+)x\d+(?:u2)?_s\d+_et\d+x\d+_m(?P<mma>\d+x\d+x\d+)_c(?P<cluster>\d+x\d+x\d+)"
        r"_r[MN]_(?P<split>splitK\d+_)?TN_transOut_"
    )
    runner = torch.classes.trtllm.FP4BlockScaleMoERunner(int(ActType_TrtllmGen.SwiGlu))
    picked = 0
    # (local experts, intermediate): this file's EP shape and Qwen3.5-397B's TEP8 / TEP16 experts (hidden 4096, top-10).
    for local, inter in ((_EP_LOCAL.local, _EP_LOCAL.inter), (64, 1024), (32, 1024)):
        for m in (1, 8, 32, 128):
            configs = runner.get_valid_configs(_EP_LOCAL.top_k, _EP_LOCAL.hidden, inter, local, m)
            for tile, config in configs:
                opts = runner.get_gemm2_kernel_options(tile, config)
                name = runner.get_gemm2_kernel_name(tile, config)
                assert f"_t{opts['tileM']}x{opts['tileN']}x{opts['tileK']}" in name, (name, opts)
                assert f"_m{opts['mmaM']}x{opts['mmaN']}x{opts['mmaK']}_" in name, (name, opts)
                cluster = f"_c{opts['clusterDimX']}x{opts['clusterDimY']}x{opts['clusterDimZ']}_"
                assert cluster in name, (name, opts)
                split = re.search(r"_splitK(\d+)_", name)
                assert opts["numSlicesForSplitK"] == (split.group(1) if split else "1"), (
                    name,
                    opts,
                )
                assert name.startswith(
                    f"bmm_{opts['dtypeC']}_{opts['dtypeA']}{opts['dtypeB']}_{opts['dtypeAcc']}_"
                )
                picked += cute_fc2_reproduces(opts)
                # The name-parsing selection this replaced (d7b87c20fc) picks the same cubins.
                m_old = old_name.match(name)
                by_name = (
                    m_old is not None
                    and (m_old["out"], m_old["ab"], m_old["acc"])
                    == ("Bfloat16", "E2m1E2m1", "Fp32")
                    and m_old["tile"] == "128x8"
                    and m_old["mma"] == "128x8x64"
                    and m_old["cluster"] == "1x1x1"
                    and m_old["split"] is None
                )
                assert cute_fc2_reproduces(opts) == by_name, (name, opts)
    assert picked


@_datacenter_fc2
@pytest.mark.parametrize("kind", ["random", "signed_zeros", "full_sf"])
@pytest.mark.parametrize(
    "m,shape",
    [(m, _ALL_LOCAL) for m in (1, 6, 8, 16)]
    + [(m, _ALL_LOCAL._replace(num_experts=192, local=192)) for m in (1, 6, 8, 16)]
    # 768 columns: the 512-column K tiles of some FC2 cubins end in a zero-filled tail the kernel re-applies.
    + [(6, _ALL_LOCAL._replace(inter=768))]
    + [(m, s) for s in (_EP_LOCAL, _EP_REMOTE) for m in (56, 77, 112, 126)],
)
def test_fc1_only_then_cute_fc2_is_bitwise(m, shape, kind):
    from tensorrt_llm._torch.moe.fused_moe.trtllm_gen.decode_moe import (
        fc1_only_args,
        fc2_cubin_tile_k,
        run_cute_fc2,
    )

    runner = _runner()
    ids, w, ins = _inputs(m, shape, kind)
    fc2_args = SimpleNamespace(
        gemm2_weights=ins[5], gemm2_weights_scale=ins[6], output2_scale_scalar=ins[8]
    )
    for tactic in _bitwise_tactics(runner, m, shape):
        common = _common(shape, ins, ids, w, list(tactic))
        ref = runner.run_moe(*common)
        got = run_cute_fc2(
            runner.run_moe_fc1(*fc1_only_args(common)),
            fc2_args,
            None,
            cubin_tile_k=fc2_cubin_tile_k(runner, 0, tactic),
        )
        torch.cuda.synchronize()
        _assert_same_expert_rows(got, ref)


# MV2-EXCEPTION(unit-test): regression test; on SM107 the CuTe FC2 stood in for the K128 FC2 cubin with the K64 MMA
# (a different block-scaled accumulation, 1-2 bf16 ulp on full-range scales).
_TEP8_WINDOW = _ALL_LOCAL._replace(local=192, local_picks=3)


@pytest.mark.skipif(not _SM107, reason="SM107: the K128 FC2 cubin the CuTe FC2 stands in for")
@pytest.mark.parametrize("kind", ["random", "signed_zeros", "full_sf"])
@pytest.mark.parametrize("m", [1, 2, 6, 8, 12, 16])
def test_sm107_cute_fc2_every_k128_tactic_is_bitwise(m, kind):
    """Every tile-8 tactic of the SM107 FC2 cubin at the tep8 operand: the runner's FC1-only run then the CuTe FC2 gives
    the full run's expert rows bit for bit."""
    from tensorrt_llm._torch.moe.fused_moe.trtllm_gen import decode_moe

    runner = _runner()
    shape = _TEP8_WINDOW
    ids, w, ins = _inputs(m, shape, kind)
    fc2_args = SimpleNamespace(
        gemm2_weights=ins[5], gemm2_weights_scale=ins[6], output2_scale_scalar=ins[8]
    )
    configs = runner.get_valid_configs(shape.top_k, shape.hidden, shape.inter, shape.local, m)
    tactics = [
        [tile, config]
        for tile, config in configs
        if tile == _TILE
        and runner.get_gemm2_kernel_name(tile, config) == decode_moe._SM107_FC2_CUBIN
    ]
    assert tactics, "the qualified SM107 FC2 cubin must be available"
    for tactic in tactics:
        common = _common(shape, ins, ids, w, tactic)
        ref = runner.run_moe(*common)
        got = decode_moe.run_cute_fc2(
            runner.run_moe_fc1(*decode_moe.fc1_only_args(common)),
            fc2_args,
            None,
            cubin_tile_k=decode_moe.fc2_cubin_tile_k(runner, 0, tactic),
        )
        torch.cuda.synchronize()
        _assert_same_expert_rows(got, ref)


@_datacenter_fc2
def test_fc1_only_requires_unfinalized():
    from tensorrt_llm._torch.moe.fused_moe.trtllm_gen.decode_moe import fc1_only_args

    runner = _runner()
    ids, w, ins = _inputs(6, _ALL_LOCAL, "random")
    tactic = _bitwise_tactics(runner, 6, _ALL_LOCAL)[0]
    common = list(_common(_ALL_LOCAL, ins, ids, w, tactic))
    assert len(fc1_only_args(common)) == len(common) - 3
    common[25] = True  # do_finalize
    with pytest.raises(ValueError):
        fc1_only_args(common)


@pytest.mark.parametrize(
    "m,decode_tuning", [(16, True), (17, True)] if _SM107 else [(6, True), (6, False)]
)
def test_runner_forward_dispatch(m, decode_tuning, monkeypatch):
    """FP4BlockScaleMoERunner.forward with a tile-8 tactic: the CuTe FC2 where the model declares its decode kernels,
    the cubin otherwise; same bits either way."""
    from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import FP4BlockScaleMoERunner
    from tensorrt_llm._torch.moe.fused_moe.trtllm_gen import decode_moe

    monkeypatch.setenv("TLLM_USE_FINE_GRAINED_SYNC", "0")
    runner = _runner()
    shape = _ALL_LOCAL._replace(local=192, local_picks=3) if _SM107 else _ALL_LOCAL
    ids, w, (xq, xsf, w13, w13s, clamp, w2, w2s, one, alpha2) = _inputs(m, shape, "random")
    if _SM107:
        configs = runner.get_valid_configs(shape.top_k, shape.hidden, shape.inter, shape.local, m)
        tactics = [
            [tile, config]
            for tile, config in configs
            if tile == _TILE
            and runner.get_gemm2_kernel_name(tile, config) == decode_moe._SM107_FC2_CUBIN
        ]
        assert tactics, "the qualified SM107 FC2 cubin must be available"
        tactic = tactics[0]
    else:
        tactic = list(_bitwise_tactics(runner, m, shape)[0])
    args = (
        shape.num_experts,
        shape.top_k,
        None,
        None,
        shape.inter,
        0,
        shape.local,
        None,
        1,
        False,
        0,
    )
    inputs = [
        None,
        None,
        xq,
        xsf,
        w13,
        w13s,
        None,
        None,
        None,
        clamp,
        w2,
        w2s,
        None,
        one,
        one,
        alpha2,
        w,
        ids,
    ]
    ref = FP4BlockScaleMoERunner(*args).forward(inputs, tactic=tactic)
    called = []
    orig = decode_moe.run_cute_fc2
    monkeypatch.setattr(
        decode_moe, "run_cute_fc2", lambda *a, **kw: called.append(1) or orig(*a, **kw)
    )
    settings = {"cute_fc2_rows": 16} if _SM107 else {"decode_tuning": decode_tuning}
    got = FP4BlockScaleMoERunner(*args, **settings).forward(inputs, tactic=tactic)
    torch.cuda.synchronize()
    assert bool(called) == (decode_tuning and (not _SM107 or m <= 16))
    _assert_same_expert_rows(got, ref)


def test_sm107_fc2_selector_rejects_incompatible_operands_and_cubin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.moe.fused_moe.trtllm_gen import decode_moe

    monkeypatch.setattr(decode_moe, "get_sm_version", lambda: 107)

    def cubin_name(tile, config):
        return decode_moe._SM107_FC2_CUBIN if config == 0 else "other_cubin"

    runner = SimpleNamespace(
        get_gemm2_kernel_name=cubin_name,
        get_gemm2_kernel_options=lambda tile, config: {"tileK": "256"},
        uses_fine_grained_sync=lambda *args: False,
    )
    weights = torch.empty((192, 5120, 288), device="meta", dtype=torch.uint8)
    args = dict(
        hidden_states=torch.empty((16, 2560), device="meta", dtype=torch.uint8),
        gemm2_weights=weights,
        gemm2_weights_scale=torch.empty((192, 5120, 36), device="meta", dtype=torch.uint8),
        gemm2_bias=None,
        output2_scale_scalar=torch.empty(192, device="meta"),
    )
    monkeypatch.setattr(decode_moe, "_FC2_REPRODUCED", {})

    def select(config=0, **overrides):
        return decode_moe.cute_fc2_opt_in(
            runner,
            0,
            [_TILE, config],
            SimpleNamespace(**(args | overrides)),
            top_k=6,
            rows=16,
            use_dp=False,
            do_finalize=False,
            output=None,
            intermediate_size=576,
        )

    assert select() == 256
    assert select(gemm2_weights=weights[:-1]) is None
    assert select(output2_scale_scalar=None) is None
    assert select(config=1) is None


@pytest.mark.parametrize("prerouted", [False, True])
def test_fc1_only_args_drop_exactly_the_fc2_arguments(prerouted):
    """The FC1-only entries take run_moe's / run_moe_prerouted's arguments without gemm2_bias, do_finalize and
    output; the pre-routed tables and tile that follow output stay in order."""
    from tensorrt_llm._torch.moe.fused_moe.trtllm_gen.decode_moe import (
        DO_FINALIZE_ARG,
        GEMM2_BIAS_ARG,
        OUTPUT_ARG,
        fc1_only_args,
    )

    # run_moe: 30 arguments; run_moe_prerouted adds 6 routing tables and the routing tile.
    run_args = [f"arg{i}" for i in range(30 + (7 if prerouted else 0))]
    run_args[GEMM2_BIAS_ARG], run_args[DO_FINALIZE_ARG], run_args[OUTPUT_ARG] = None, False, None
    dropped = {GEMM2_BIAS_ARG, DO_FINALIZE_ARG, OUTPUT_ARG}
    assert fc1_only_args(run_args) == tuple(a for i, a in enumerate(run_args) if i not in dropped)
    for i, value in ((GEMM2_BIAS_ARG, "bias"), (DO_FINALIZE_ARG, True), (OUTPUT_ARG, "out")):
        bad = list(run_args)
        bad[i] = value
        with pytest.raises(ValueError):
            fc1_only_args(bad)


def test_fp4_moe_fake_refuses_the_lamport_output():
    """Reject runtime-dependent FC2 layouts before tracing either NVFP4 op."""
    import inspect

    from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import _fp4_block_scale_moe_fake
    from tensorrt_llm._torch.moe.fused_moe.configurable_moe import ConfigurableMoE
    from tensorrt_llm._torch.moe.fused_moe.impl_contract import MoERunContext
    from tensorrt_llm._torch.moe.fused_moe.trtllm_gen.trtllm_nvfp4 import TrtllmTrtllmGenNvfp4Impl
    from tensorrt_llm._torch.utils import Fp4QuantizedTensor, torch_compiling

    packed = torch.empty((4, 64), dtype=torch.uint8, device="meta")
    scales = torch.empty((4, 8), dtype=torch.uint8, device="meta")
    logits = torch.empty((4, 8), device="meta")
    backend = TrtllmTrtllmGenNvfp4Impl.__new__(TrtllmTrtllmGenNvfp4Impl)
    layer = ConfigurableMoE.__new__(ConfigurableMoE)
    torch.nn.Module.__init__(layer)
    layer.backend = backend
    layer.register_to_config = True
    layer._enable_perfect_router = False
    ctx = MoERunContext(
        token_selected_experts=None,
        token_final_scales=None,
        x=packed,
        x_sf=scales,
        do_finalize=False,
    )
    with torch_compiling(False):
        assert backend.supports_unfinalized_output()
    with torch_compiling(True):
        assert not backend.supports_unfinalized_output()
        with pytest.raises(NotImplementedError, match="runtime tactic"):
            backend.run_moe(ctx)
        with pytest.raises(NotImplementedError, match="runtime tactic"):
            layer(Fp4QuantizedTensor(packed, scales, False), logits, do_finalize=False)

    params = inspect.signature(_fp4_block_scale_moe_fake).parameters
    kwargs = {name: None for name, p in params.items() if p.default is inspect.Parameter.empty}
    kwargs.update(
        hidden_states=packed,
        num_experts=8,
        top_k=2,
        do_finalize=False,
        lamport_fc2_out=torch.empty((16, 128), dtype=torch.bfloat16, device="meta"),
    )
    with pytest.raises(NotImplementedError, match="Lamport FC2"):
        _fp4_block_scale_moe_fake(**kwargs)
    kwargs["lamport_fc2_out"] = None
    with pytest.raises(NotImplementedError, match="packed NVFP4"):
        _fp4_block_scale_moe_fake(**kwargs)
    kwargs["do_finalize"] = True
    (output,) = _fp4_block_scale_moe_fake(**kwargs)
    assert output.shape == (4, 128)


def test_both_fp4_ops_trace_through_the_one_fake():
    """The plain and the decode FP4 MoE ops register the one fake, which takes each op's own arguments (the decode
    op's state arguments included) and shapes the finalized output from the hidden states."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    from tensorrt_llm._torch.custom_ops import trtllm_gen_custom_ops as G

    decode_only = {"decode_spare_sms": 8, "decode_early_release_rows": 4, "decode_tuning": True}
    for op, extra in (
        (torch.ops.trtllm.fp4_block_scale_moe_runner, {}),
        (torch.ops.trtllm.fp4_block_scale_moe_decode_runner, decode_only),
    ):
        with FakeTensorMode():
            kwargs = {}
            for arg in op.default._schema.arguments:
                text = str(arg.type)
                if text == "Tensor":
                    kwargs[arg.name] = torch.empty((1,), dtype=torch.uint8, device="cuda")
                elif text in ("int", "bool"):
                    kwargs[arg.name] = 1 if text == "int" else False
                elif arg.has_default_value():
                    continue
                else:
                    kwargs[arg.name] = None
            kwargs.update(
                hidden_states=torch.empty((4, 64), dtype=torch.uint8, device="cuda"),
                do_finalize=True,
                **extra,
            )
            (out,) = op(**kwargs)
        assert out.shape == (4, 128) and out.dtype == torch.bfloat16, op
    assert G.fp4_block_scale_moe_runner._abstract_fn is G._fp4_block_scale_moe_fake
    assert G.fp4_block_scale_moe_decode_runner._abstract_fn is G._fp4_block_scale_moe_fake


# DeepSeek-V4.1-Flash with EP2: 384 experts (192 per EP rank), top-6, hidden 5120, routed scale 2.5; 576 (TP4) or
# 1152 (TP2) intermediate columns per rank.
_DSV41_EP_RANK = _Shape(384, 192, 5120, 576, 6, 6)
_DSV41_ROUTED_SCALE = 2.5


def _dsv41_inputs(num_tokens, shape, local_offset, seed):
    """FP4BlockScaleMoERunner inputs of a DeepSeek-V4.1 EP rank, routed as DeepSeek-V4.1 routes, and its tables."""
    from tensorrt_llm._torch.moe.kernels.blackwell.dsv4_route_quant import (
        ROUTING_TABLE_TILES,
        can_build_routing_tables,
        dsv4_route_nvfp4_quant,
    )

    generator = torch.Generator(device="cuda").manual_seed(seed)
    e, inter, hidden = shape.local, shape.inter, shape.hidden

    def randn(*size, scale=1.0):
        return torch.randn(*size, device="cuda", generator=generator) * scale

    def packed(*size):
        return torch.randint(0, 256, size, dtype=torch.uint8, device="cuda", generator=generator)

    def scales(*size):  # E4M3 in [0.25, 2]
        codes = torch.randint(
            0x28, 0x41, size, dtype=torch.uint8, device="cuda", generator=generator
        )
        return codes.view(torch.float8_e4m3fn)

    logits, bias, x = (
        randn(num_tokens, shape.num_experts, scale=4),
        randn(shape.num_experts, scale=0.5),
        randn(num_tokens, hidden),
    )
    global_scale = torch.tensor([448.0 * 6.0 / 20.0], device="cuda")
    with_tables = can_build_routing_tables(num_tokens, e, shape.num_experts)
    ids, weights, x_fp4, x_sf, tables = dsv4_route_nvfp4_quant(
        logits,
        bias,
        x.bfloat16(),
        global_scale,
        shape.top_k,
        _DSV41_ROUTED_SCALE,
        torch.bfloat16,
        with_routing_tables=with_tables,
        local_experts=(local_offset, e) if with_tables else None,
        one_cluster=True,
    )
    alpha2 = torch.rand(e, device="cuda", generator=generator) * 1e-3 + 1e-4
    one = torch.full((e,), 1e-4, device="cuda")
    inputs = [
        None, None, x_fp4, x_sf.flatten().view(torch.float8_e4m3fn),
        packed(e, 2 * inter, hidden // 2), scales(e, 2 * inter, hidden // 16),
        None, None, None, torch.full((e,), 1e5, device="cuda"),
        packed(e, hidden, inter // 2), scales(e, hidden, inter // 16),
        None, one, one, alpha2, weights, ids,
    ]  # fmt: skip
    table_kwargs = (
        dict(routing_tables=tables, routing_tiles=ROUTING_TABLE_TILES) if with_tables else {}
    )
    return inputs, table_kwargs


def _assert_same_table_rows(got, ref, table_kwargs, num_tokens, top_k):
    """Same expert row per (token, k), each through its run's permutation: row 0 of the routing table its tile ran on
    (an empty [0, tile] placeholder names it), else the one it returns; routes to the other EP rank have none."""

    def rows(outputs):
        permutation = outputs[2]
        if permutation.numel() == 0:
            tiles = table_kwargs["routing_tiles"]
            permutation = table_kwargs["routing_tables"][tiles.index(permutation.shape[1]), 0]
        permutation = permutation.flatten()[: num_tokens * top_k]
        valid = permutation >= 0
        return valid, outputs[0][permutation[valid].long()]

    valid, got_rows = rows(got)
    want_valid, want_rows = rows(ref)
    assert torch.equal(valid, want_valid) and int(valid.sum()) > 0
    assert torch.equal(got_rows.view(torch.int16), want_rows.view(torch.int16))


@pytest.mark.parametrize("num_tokens,inter,local_offset", [(6, 576, 0)])
@torch.inference_mode()
def test_cute_fc2_opt_in_matches_the_fc2_cubin(num_tokens, inter, local_offset, monkeypatch):
    """A model that declares ``MoEDecodeOptions.cute_fc2_rows`` (DeepSeek-V4.1): FP4BlockScaleMoERunner calls on the
    one-cluster route kernel's tables run the CuTe FC2 after the FC1-only entry, bit for bit the FC2 cubin, eager and
    replayed in a CUDA graph on new activations and routes written into the captured inputs."""
    from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import FP4BlockScaleMoERunner
    from tensorrt_llm._torch.models.modeling_deepseekv41 import _MOE_CUTE_FC2_ROWS
    from tensorrt_llm._torch.moe.fused_moe.trtllm_gen import decode_moe

    monkeypatch.setenv("TLLM_USE_FINE_GRAINED_SYNC", "0")
    shape = _DSV41_EP_RANK._replace(inter=inter)
    inputs, table_kwargs = _dsv41_inputs(
        num_tokens, shape, local_offset, seed=num_tokens + local_offset
    )
    assert table_kwargs

    def runner(cute_fc2_rows):
        return FP4BlockScaleMoERunner(
            shape.num_experts, shape.top_k, None, None, inter, local_offset, shape.local,
            _DSV41_ROUTED_SCALE, 1, False, 0, cute_fc2_rows=cute_fc2_rows,
        )  # fmt: skip

    cute, cubin = runner(_MOE_CUTE_FC2_ROWS), runner(0)
    calls = []
    run_cute_fc2 = decode_moe.run_cute_fc2
    monkeypatch.setattr(
        decode_moe, "run_cute_fc2", lambda *a, **kw: calls.append(1) or run_cute_fc2(*a, **kw)
    )
    for tactic in _bitwise_tactics(cute.get_runner(), num_tokens, shape)[:3]:
        tactic = list(tactic)
        expected = cubin.forward(inputs, tactic=tactic, **table_kwargs)
        assert not calls
        got = cute.forward(inputs, tactic=tactic, **table_kwargs)
        assert len(calls) == 1
        _assert_same_table_rows(got, expected, table_kwargs, num_tokens, shape.top_k)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = cute.forward(inputs, tactic=tactic, **table_kwargs)
        assert len(calls) == 2
        new_inputs, new_tables = _dsv41_inputs(
            num_tokens, shape, local_offset, seed=100 + num_tokens
        )
        for dst, src in zip(inputs, new_inputs):
            if dst is not None and dst.data_ptr() != src.data_ptr():
                dst.copy_(src)
        if table_kwargs:
            table_kwargs["routing_tables"].copy_(new_tables["routing_tables"])
        graph.replay()
        expected = cubin.forward(inputs, tactic=tactic, **table_kwargs)
        _assert_same_table_rows(captured, expected, table_kwargs, num_tokens, shape.top_k)
        calls.clear()


# An MXFP4 x MXFP8 MoE (the DSpark draft MoE's format), all experts local: 768 intermediate columns take more K tiles
# than the kernel's five K stages; the FC2 cubins' 256 / 512-column K tiles leave a zero-filled tail.
_MX = _Shape(32, 32, 1024, 768, 4, 4)


def _mx_inputs(m, shape):
    """MxE4m3MxE2m1BlockScaleMoERunner inputs: MXFP8 activations, MXFP4 experts, and the top-k routes."""
    torch.manual_seed(29 + shape.inter)
    dev = "cuda"
    e, hidden, inter = shape.local, shape.hidden, shape.inter

    def ue8m0(*size):  # 2^-9 .. 2^8
        return torch.randint(118, 136, size, dtype=torch.uint8, device=dev)

    def packed(*size):
        return torch.randint(0, 256, size, dtype=torch.uint8, device=dev)

    x = torch.randn(m, hidden, device=dev).to(torch.float8_e4m3fn)
    ids = torch.stack([torch.randperm(e, device=dev)[: shape.top_k] for _ in range(m)]).int()
    w = torch.softmax(torch.randn(m, shape.top_k, device=dev), -1).to(torch.bfloat16)
    return [
        None, None, x, ue8m0(m * hidden // 32),
        packed(e, 2 * inter, hidden // 2), ue8m0(e, 2 * inter, hidden // 32),
        None, None, None, torch.full((e,), 10.0, device=dev),
        packed(e, hidden, inter // 2), ue8m0(e, hidden, inter // 32), None,
        w, ids,
    ]  # fmt: skip


@_datacenter_fc2
@pytest.mark.parametrize("inter,valid_inter", [(640, 640), (768, 768), (768, 736)])
@torch.inference_mode()
def test_mx_cute_fc2_matches_the_fc2_cubin(inter, valid_inter, monkeypatch):
    """The MXFP4 x MXFP8 runner's un-finalized calls (``mxe4m3_mxe2m1_block_scale_moe_runner_ext``) with
    ``cute_fc2_rows``: the CuTe FC2 in ``mx`` mode after the FC1-only ``run_moe_ext``, bit for bit the FC2 cubin."""
    from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import MxE4m3MxE2m1BlockScaleMoERunner
    from tensorrt_llm._torch.moe.fused_moe.trtllm_gen import decode_moe

    monkeypatch.setenv("TLLM_USE_FINE_GRAINED_SYNC", "0")
    m, shape = 6, _MX._replace(inter=inter)
    inputs = _mx_inputs(m, shape)
    if valid_inter < inter:
        # Keep the invalid FC2 weights nonzero to expose a missing K-tail mask.
        inputs[10][..., valid_inter // 2 :].fill_(0x77)

    def runner(cute_fc2_rows):
        return MxE4m3MxE2m1BlockScaleMoERunner(
            shape.num_experts, shape.top_k, None, None, inter, None, valid_inter, 0, shape.local, None, 1, 0,
            do_finalize=False, cute_fc2_rows=cute_fc2_rows,
        )  # fmt: skip

    cute, cubin = runner(16), runner(0)
    kernel_runner = cute.get_runner()
    tactics = [
        list(t)
        for t in kernel_runner.get_valid_configs(
            shape.top_k, shape.hidden, inter, shape.local, m, shape.hidden, valid_inter
        )
        if t[0] == _TILE
        and decode_moe.cute_fc2_reproduces(kernel_runner.get_gemm2_kernel_options(*t), mx=True)
    ]
    assert tactics, "no tile-8 tactic whose MXFP4 x MXFP8 FC2 cubin the CuTe FC2 reproduces"
    calls = []
    run_cute_fc2 = decode_moe.run_cute_fc2
    monkeypatch.setattr(
        decode_moe, "run_cute_fc2", lambda *a, **kw: calls.append(1) or run_cute_fc2(*a, **kw)
    )
    for tactic in tactics:
        ref = cubin.forward(inputs, tactic=tactic)
        assert not calls
        got = cute.forward(inputs, tactic=tactic)
        assert len(calls) == 1
        calls.clear()
        torch.cuda.synchronize()
        _assert_same_expert_rows(got, ref)


@_datacenter_fc2
@pytest.mark.parametrize("local_experts", [2, 3, 16])
@torch.no_grad()
def test_mx_moe_ext_schema_and_offset_routing_tables(monkeypatch, local_experts):
    from tensorrt_llm._torch.attention.kernels.blackwell.dspark.draft_routing import (
        dspark_draft_route_mxfp8,
    )
    from tensorrt_llm._torch.autotuner import AutoTuner
    from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import (
        mxe4m3_mxe2m1_block_scale_moe_runner_ext as op,
    )
    from tensorrt_llm._torch.moe.kernels.blackwell.dsv4_route_quant import ROUTING_TABLE_TILES

    monkeypatch.setenv("TLLM_USE_FINE_GRAINED_SYNC", "0")
    m, offset = 5, 16
    shape = _MX._replace(num_experts=128, local=local_experts, inter=512, top_k=3)
    inputs = _mx_inputs(m, shape)
    logits = torch.full((m, shape.num_experts), -12.0, device="cuda", dtype=torch.float32)
    # Deliberately route position 0 to a remote expert for every token.
    logits[:, [0, offset, offset + 1]] = torch.tensor([9.0, 5.0, 3.0], device="cuda")
    bias = torch.zeros(shape.num_experts, device="cuda", dtype=torch.float32)
    hidden_states = torch.randn(m, shape.hidden, device="cuda", dtype=torch.bfloat16)

    def route(tiles):
        return dspark_draft_route_mxfp8(
            logits,
            bias,
            hidden_states,
            shape.top_k,
            _DSV41_ROUTED_SCALE,
            torch.bfloat16,
            local_experts=(offset, shape.local),
            routing_tiles=tiles,
        )

    ids, weights, x, scale, tables = route((_TILE,))
    assert tables is not None
    inputs[2:4] = [x, scale.flatten()]
    inputs[-2:] = [weights, ids]
    args = (
        *inputs[:13], shape.num_experts, shape.top_k, 1, 1, shape.inter, None, None,
        offset, shape.local, _DSV41_ROUTED_SCALE, 2, 0,
    )  # fmt: skip

    def choose_tile(name, runners, tuning_config, input_tensors):
        (runner,) = runners
        tactic = next(t for t in runner.get_valid_tactics(input_tensors, None) if t[0] == _TILE)
        return runner, list(tactic)

    monkeypatch.setattr(AutoTuner.get(), "choose_one", choose_tile)
    routes = dict(topk_weights=weights, topk_ids=ids)
    table_kwargs = dict(routing_tables=tables, routing_tiles=(_TILE,))
    input_weights = weights.clone()
    native = op(*args, False, **routes)
    tabled = op(*args, False, **routes, **table_kwargs)
    expected_local = (ids >= offset) & (ids < offset + shape.local)
    assert expected_local.any() and not expected_local.all()
    assert torch.equal(native[2] >= 0, expected_local)
    if local_experts <= shape.top_k:
        assert torch.equal(tabled[2], native[2])
    else:
        assert tabled[2].shape == (0, _TILE)
    _assert_same_table_rows(tabled, native, table_kwargs, m, shape.top_k)
    for result in (native, tabled):
        assert result[1].shape == (0, shape.top_k)
    torch.testing.assert_close(weights, input_weights, rtol=0, atol=0)
    for kwargs in ({}, table_kwargs):
        torch.library.opcheck(op, (*args, False), routes | kwargs, test_utils=("test_faketensor",))

    (expected,) = op(*args, True, **routes)
    if local_experts <= shape.top_k:
        (fallback,) = op(*args, True, **routes, **table_kwargs)
        torch.testing.assert_close(fallback, expected, rtol=0, atol=0)
    output = torch.full_like(expected, float("nan"))
    buffered = routes | dict(output=output)
    # SchemaCheckMode uses allclose to detect mutations, but CUDA allclose
    # cannot compare the FP8 activations. Only cast the comparison operands.
    allclose = torch.allclose

    def allclose_with_float8(actual, expected, *compare_args, **compare_kwargs):
        if actual.dtype == expected.dtype == torch.float8_e4m3fn:
            actual, expected = actual.float(), expected.float()
        return allclose(actual, expected, *compare_args, **compare_kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "allclose", allclose_with_float8)
        torch.library.opcheck(op, (*args, True), buffered, test_utils=("test_schema",))
    (placeholder,) = op(*args, True, **buffered)
    assert placeholder.numel() == 0
    torch.testing.assert_close(output, expected, rtol=0, atol=0)

    if local_experts == 16:
        route(ROUTING_TABLE_TILES)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            *_graph_outputs, graph_tables = route(ROUTING_TABLE_TILES)
        assert graph_tables is not None
        graph_tables.fill_(7)
        graph.replay()
        for table, tile in zip(graph_tables, ROUTING_TABLE_TILES):
            num_ctas = int(table[4, 0].item())
            assert num_ctas > 0
            observed_padding = False
            for cta_idx in range(num_ctas):
                padding_begin = int(table[3, cta_idx].item())
                padding = table[1, padding_begin : (cta_idx + 1) * tile]
                observed_padding |= padding.numel() > 0
                assert torch.all(padding == -1), (tile, cta_idx, padding)
            assert observed_padding


@pytest.mark.parametrize("num_tokens", [1, 2, 6, 48])
@torch.inference_mode()
def test_sm103_lowm_moe_fc1_fc2_frontiers_and_cuda_graph(num_tokens, monkeypatch):
    """SM103 Low-M tcgen05 FC1 (compact M<=2 & 5-stage K512) + both FC2 variants (3-CTA/SM &
    2-CTA/SM) match the TRTLLM-Gen cubin bit for bit, replay in CUDA graphs without collectives,
    preserve Lamport sentinels, cover clamp=None / full_sf / local_offset / inter=1152 handoff,
    and fail closed on non-SM103."""
    import contextlib

    from tensorrt_llm._torch.autotuner import AutoTuner, autotune
    from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import (
        FP4BlockScaleMoEInputs,
        FP4BlockScaleMoERunner,
    )
    from tensorrt_llm._torch.kernels.blackwell import moe_lowm_fc2 as cute_fc2_mod
    from tensorrt_llm._torch.moe.fused_moe.trtllm_gen import decode_moe
    from tensorrt_llm._torch.moe.fused_moe.trtllm_gen.decode_front import (
        prerouted_table_sizes,
        prerouted_table_views,
    )
    from tensorrt_llm._utils import get_sm_version

    if get_sm_version() != 103 or not decode_moe.sm103_lowm_moe_supported():
        pytest.skip("Requires SM103 (GB300) GPU with native low-M MoE kernels built")

    monkeypatch.setenv("TLLM_USE_FINE_GRAINED_SYNC", "0")
    shape = _DSV41_EP_RANK
    inputs, table_kwargs = _dsv41_inputs(num_tokens, shape, local_offset=0, seed=500 + num_tokens)
    # Use distinct per-expert FC1 scales and a binding clamp so swaps or clamp bugs fail.
    g_scale = torch.Generator(device="cuda").manual_seed(1000 + num_tokens)
    inputs[13] = torch.rand(shape.local, device="cuda", generator=g_scale) * 2e-3 + 2e-4
    inputs[14] = torch.rand(shape.local, device="cuda", generator=g_scale) * 2e-3 + 2e-4
    inputs[9] = torch.full((shape.local,), 0.5, device="cuda")
    if num_tokens == 2:
        # Force both tokens onto local experts 0..top_k-1 so compact M<=2 exercises its 2nd-row store.
        inputs[-1] = (
            torch.arange(shape.top_k, dtype=torch.int32, device="cuda")
            .unsqueeze(0)
            .expand(num_tokens, -1)
            .contiguous()
        )
        table_kwargs = {}

    tactic = list(_bitwise_tactics(_runner(), num_tokens, shape)[0])
    cubin = FP4BlockScaleMoERunner(
        shape.num_experts, shape.top_k, None, None, shape.inter, 0, shape.local,
        _DSV41_ROUTED_SCALE, 1, False, 0, cute_fc2_rows=0,
    )  # fmt: skip
    expected = cubin.forward(inputs, tactic=tactic, **table_kwargs)
    args = FP4BlockScaleMoEInputs(*inputs)
    tile_k = decode_moe.fc2_cubin_tile_k(cubin.get_runner(), 0, tactic)

    # Verify both FC2 variants with SM103 FC1 (compact M<=2 / 5-stage K512) and Lamport sentinels.
    lamport_rows = decode_moe.lamport_buffer_rows(
        cubin.get_runner(), num_tokens, shape.hidden, shape.inter, shape.top_k, shape.local
    )
    for variant in (decode_moe.SM103_FC2_COMPACT_3CTA, decode_moe.SM103_FC2_PIPELINED_2CTA):
        lamport_buf = torch.full(
            (lamport_rows, shape.hidden), -1, dtype=torch.int16, device="cuda"
        ).view(torch.bfloat16)
        fc1_out = decode_moe.run_sm103_lowm_fc1(
            args,
            top_k=shape.top_k,
            local_expert_offset=0,
            local_num_experts=shape.local,
            routing_tables=table_kwargs.get("routing_tables"),
            routing_tiles=table_kwargs.get("routing_tiles", ()),
            routing_max_ctas=0,
            prerouted=None,
            lamport_out=lamport_buf,
        )
        assert fc1_out[3].shape == (num_tokens, shape.top_k)
        got = decode_moe.run_sm103_lowm_fc2(
            fc1_out, args, lamport_buf, cubin_tile_k=tile_k, variant_override=variant
        )
        _assert_same_table_rows(got, expected, table_kwargs, num_tokens, shape.top_k)
        if not table_kwargs:
            perm = got[2].flatten()[: num_tokens * shape.top_k]
            routed_rows = set(perm[perm >= 0].tolist())
            unrouted = [r for r in range(got[0].shape[0]) if r not in routed_rows]
            if unrouted:
                assert torch.all(got[0][unrouted].view(torch.int16) == -1)

    if num_tokens == 48:
        # DeepSeek-V4.1 declares cute_fc2_rows=16, sm103_lowm_moe_rows=48: m=48 runs native SM103.
        v41_runner = FP4BlockScaleMoERunner(
            shape.num_experts, shape.top_k, None, None, shape.inter, 0, shape.local,
            _DSV41_ROUTED_SCALE, 1, False, 0, cute_fc2_rows=16, sm103_lowm_moe_rows=48,
        )  # fmt: skip
        orig_fc1_48 = torch.ops.trtllm.sm103_lowm_moe_fc1
        orig_fc2_48 = torch.ops.trtllm.sm103_lowm_moe_fc2
        seen_48 = [0, 0]

        def _spy_fc1_48(*a, **kw):
            seen_48[0] += 1
            return orig_fc1_48(*a, **kw)

        def _spy_fc2_48(*a, **kw):
            seen_48[1] += 1
            return orig_fc2_48(*a, **kw)

        with monkeypatch.context() as mp:
            mp.setattr(torch.ops.trtllm, "sm103_lowm_moe_fc1", _spy_fc1_48)
            mp.setattr(torch.ops.trtllm, "sm103_lowm_moe_fc2", _spy_fc2_48)
            got_48 = v41_runner.forward(inputs, tactic=tactic, **table_kwargs)
        assert seen_48 == [1, 1]
        _assert_same_table_rows(got_48, expected, table_kwargs, num_tokens, shape.top_k)

    if num_tokens == 6:
        from tensorrt_llm._torch.moe.fused_moe.impl_contract import MoEDecodeOptions

        # Default MoEDecodeOptions keeps every SM103 native path off.
        stock_opts = MoEDecodeOptions()
        assert stock_opts.sm103_lowm_moe_rows == 0
        assert not stock_opts.sm103_lowm_route_quant
        assert not stock_opts.sm103_fast_shared_fc1
        assert not stock_opts.sm103_fast_shared_fc2

        # Without sm103_lowm_moe_rows, cute_fc2_rows=16 stays strictly on stock CuTe FC2.
        stock_cute_runner = FP4BlockScaleMoERunner(
            shape.num_experts, shape.top_k, None, None, shape.inter, 0, shape.local,
            _DSV41_ROUTED_SCALE, 1, False, 0, cute_fc2_rows=16,
        )  # fmt: skip
        orig_fc1_op = torch.ops.trtllm.sm103_lowm_moe_fc1
        orig_fc2_op = torch.ops.trtllm.sm103_lowm_moe_fc2
        orig_cute_fc2 = cute_fc2_mod.moe_lowm_fc2
        stock_native_calls = [0, 0, 0]

        def _spy_stock_fc1(*a, **kw):
            stock_native_calls[0] += 1
            return orig_fc1_op(*a, **kw)

        def _spy_stock_fc2(*a, **kw):
            stock_native_calls[1] += 1
            return orig_fc2_op(*a, **kw)

        def _spy_stock_cute_fc2(*a, **kw):
            stock_native_calls[2] += 1
            return orig_cute_fc2(*a, **kw)

        with monkeypatch.context() as mp:
            mp.setattr(torch.ops.trtllm, "sm103_lowm_moe_fc1", _spy_stock_fc1)
            mp.setattr(torch.ops.trtllm, "sm103_lowm_moe_fc2", _spy_stock_fc2)
            mp.setattr(cute_fc2_mod, "moe_lowm_fc2", _spy_stock_cute_fc2)
            stock_out = stock_cute_runner.forward(inputs, tactic=tactic, **table_kwargs)
        assert stock_native_calls == [0, 0, 1]
        _assert_same_table_rows(stock_out, expected, table_kwargs, num_tokens, shape.top_k)

        sm103_runner = FP4BlockScaleMoERunner(
            shape.num_experts, shape.top_k, None, None, shape.inter, 0, shape.local,
            _DSV41_ROUTED_SCALE, 1, False, 0, cute_fc2_rows=16, sm103_lowm_moe_rows=48,
        )  # fmt: skip

        # Verify collective-free deterministic FC2 dispatch under eager, autotune(), and capture
        # with a fake 2-rank distributed state whose collectives raise.
        from tensorrt_llm.mapping import Mapping

        class _FakeRaisingDist:
            def tp_cp_allgather(self, *_a, **_kw):
                raise AssertionError("SM103 FC2 must not run tp_cp_allgather")

            def tp_cp_broadcast(self, *_a, **_kw):
                raise AssertionError("SM103 FC2 must not run tp_cp_broadcast")

        fc2_variants = []

        def _spy_fc2(*op_args, **op_kwargs):
            fc2_variants.append(int(op_args[10]))
            return orig_fc2_op(*op_args, **op_kwargs)

        tuner = AutoTuner.get()
        prev_mapping, prev_dist = tuner.mapping, tuner._dist
        try:
            tuner.setup_distributed_state(
                Mapping(world_size=2, rank=0, tp_size=2), _FakeRaisingDist()
            )
            with monkeypatch.context() as mp:
                mp.setattr(torch.ops.trtllm, "sm103_lowm_moe_fc2", _spy_fc2)
                eager_out = sm103_runner.forward(inputs, tactic=tactic, **table_kwargs)
                with autotune(True, quiet=True):
                    tuned_out = sm103_runner.forward(inputs, tactic=tactic, **table_kwargs)
        finally:
            tuner.setup_distributed_state(prev_mapping, prev_dist)
        _assert_same_table_rows(eager_out, expected, table_kwargs, num_tokens, shape.top_k)
        _assert_same_table_rows(tuned_out, expected, table_kwargs, num_tokens, shape.top_k)
        assert len(fc2_variants) == 2 and fc2_variants[0] == fc2_variants[1]
        expected_variant = fc2_variants[0]
        # Verify signed-zero parity against the FC2 cubin at inter=576 (zero-filled K-tail)
        # and inter=768 (both tile_k=256 exact and tile_k=512 zero-tail) for both FC2 variants.
        sz_runner = _runner()
        for sz_inter in (shape.inter, 768):
            sz_shape = shape._replace(inter=sz_inter)
            sz_ids, sz_w, sz_ins = _inputs(num_tokens, sz_shape, "signed_zeros")
            sz_fc2_args = SimpleNamespace(
                gemm2_weights=sz_ins[5],
                gemm2_weights_scale=sz_ins[6],
                output2_scale_scalar=sz_ins[8],
            )
            seen_tile_ks = set()
            for sz_tactic in _bitwise_tactics(sz_runner, num_tokens, sz_shape):
                sz_tk = decode_moe.fc2_cubin_tile_k(sz_runner, 0, list(sz_tactic))
                if sz_tk in seen_tile_ks:
                    continue
                seen_tile_ks.add(sz_tk)
                sz_common = _common(sz_shape, sz_ins, sz_ids, sz_w, list(sz_tactic))
                sz_ref = sz_runner.run_moe(*sz_common)
                sz_fc1 = sz_runner.run_moe_fc1(*decode_moe.fc1_only_args(sz_common))
                for variant in (
                    decode_moe.SM103_FC2_COMPACT_3CTA,
                    decode_moe.SM103_FC2_PIPELINED_2CTA,
                ):
                    sz_got = decode_moe.run_sm103_lowm_fc2(
                        sz_fc1,
                        sz_fc2_args,
                        None,
                        cubin_tile_k=sz_tk,
                        variant_override=variant,
                    )
                    _assert_same_expert_rows(sz_got, sz_ref)
            assert seen_tile_ks

        # Verify default FC2 variant selector cutoff at max_ctas=16 vs 17.
        assert (
            decode_moe._sm103_fc2_default_variant(16) == decode_moe.SM103_FC2_COMPACT_3CTA
            and decode_moe._sm103_fc2_default_variant(17) == decode_moe.SM103_FC2_PIPELINED_2CTA
        )
        # Verify nonzero routing_max_ctas bound strictly sizes workspace and preserves parity.
        if table_kwargs:
            ti8 = list(table_kwargs["routing_tiles"]).index(decode_moe.TILE_N)
            active_ctas = max(1, int(table_kwargs["routing_tables"][ti8, 4, 0].item()))
            bounded_fc1 = decode_moe.run_sm103_lowm_fc1(
                args,
                top_k=shape.top_k,
                local_expert_offset=0,
                local_num_experts=shape.local,
                routing_tables=table_kwargs["routing_tables"],
                routing_tiles=table_kwargs["routing_tiles"],
                routing_max_ctas=active_ctas,
                prerouted=None,
                lamport_out=None,
            )
            assert bounded_fc1[0].shape[0] == active_ctas * decode_moe.TILE_N
            bounded_out = decode_moe.run_sm103_lowm_fc2(
                bounded_fc1, args, None, cubin_tile_k=tile_k
            )
            _assert_same_table_rows(bounded_out, expected, table_kwargs, num_tokens, shape.top_k)

        # Capture with sentinel-filled Lamport buffer: verify deterministic variant, precedes(), and replay.
        lamport_buf = torch.full(
            (lamport_rows, shape.hidden), -1, dtype=torch.int16, device="cuda"
        ).view(torch.bfloat16)
        capture_variants = []

        def _spy_capture_fc2(*op_args, **op_kwargs):
            capture_variants.append(int(op_args[10]))
            return orig_fc2_op(*op_args, **op_kwargs)

        graph = torch.cuda.CUDAGraph()
        with monkeypatch.context() as mp:
            mp.setattr(torch.ops.trtllm, "sm103_lowm_moe_fc2", _spy_capture_fc2)
            with torch.cuda.graph(graph):
                captured = sm103_runner.forward(
                    inputs, tactic=tactic, lamport_out=lamport_buf, **table_kwargs
                )
                ok_precedes, reason = decode_moe.precedes(captured[0])
        assert capture_variants == [expected_variant]
        assert ok_precedes, reason
        assert decode_moe.rows_in_lamport(captured[0], lamport_buf)

        new_inputs, new_tables = _dsv41_inputs(num_tokens, shape, local_offset=0, seed=900)
        new_inputs[13] = inputs[13]
        new_inputs[14] = inputs[14]
        new_inputs[9] = inputs[9]
        for dst, src in zip(inputs, new_inputs):
            if dst is not None and dst.data_ptr() != src.data_ptr():
                dst.copy_(src)
        if table_kwargs:
            table_kwargs["routing_tables"].copy_(new_tables["routing_tables"])
        lamport_buf.view(torch.int16).fill_(-1)
        graph.replay()
        expected2 = cubin.forward(inputs, tactic=tactic, **table_kwargs)
        _assert_same_table_rows(captured, expected2, table_kwargs, num_tokens, shape.top_k)

        # Cover clamp=None (unclamped kHasClamp=false), full_sf w13 scales, and local_offset > 0.
        unclamped_inputs = list(inputs)
        unclamped_inputs[9] = None
        g_full = torch.Generator(device="cuda").manual_seed(1777)
        unclamped_inputs[5] = torch.randint(
            0x00, 0x7F, inputs[5].shape, dtype=torch.uint8, device="cuda", generator=g_full
        ).view(torch.float8_e4m3fn)
        got_unclamped = sm103_runner.forward(unclamped_inputs, tactic=tactic, **table_kwargs)
        ref_unclamped = cubin.forward(unclamped_inputs, tactic=tactic, **table_kwargs)
        _assert_same_table_rows(got_unclamped, ref_unclamped, table_kwargs, num_tokens, shape.top_k)

        off_inputs, off_tables = _dsv41_inputs(
            num_tokens, shape, local_offset=shape.local, seed=612
        )
        off_cubin = FP4BlockScaleMoERunner(
            shape.num_experts, shape.top_k, None, None, shape.inter, shape.local, shape.local,
            _DSV41_ROUTED_SCALE, 1, False, 0, cute_fc2_rows=0,
        )  # fmt: skip
        off_sm103 = FP4BlockScaleMoERunner(
            shape.num_experts, shape.top_k, None, None, shape.inter, shape.local, shape.local,
            _DSV41_ROUTED_SCALE, 1, False, 0, cute_fc2_rows=16, sm103_lowm_moe_rows=48,
        )  # fmt: skip
        _assert_same_table_rows(
            off_sm103.forward(off_inputs, tactic=tactic, **off_tables),
            off_cubin.forward(off_inputs, tactic=tactic, **off_tables),
            off_tables,
            num_tokens,
            shape.top_k,
        )

        # Cover inter=1152 (SM103 FC1 -> CuTe moe_lowm_fc2 handoff, since 1152 % 256 == 128).
        shape_1152 = shape._replace(inter=1152)
        in_1152, tb_1152 = _dsv41_inputs(num_tokens, shape_1152, local_offset=0, seed=715)
        tactic_1152 = list(_bitwise_tactics(_runner(), num_tokens, shape_1152)[0])
        cubin_1152 = FP4BlockScaleMoERunner(
            shape_1152.num_experts, shape_1152.top_k, None, None, shape_1152.inter, 0,
            shape_1152.local, _DSV41_ROUTED_SCALE, 1, False, 0, cute_fc2_rows=0,
        )  # fmt: skip
        handoff_runner = FP4BlockScaleMoERunner(
            shape_1152.num_experts, shape_1152.top_k, None, None, shape_1152.inter, 0,
            shape_1152.local, _DSV41_ROUTED_SCALE, 1, False, 0, cute_fc2_rows=16,
            sm103_lowm_moe_rows=48,
        )  # fmt: skip
        orig_cute_fc2 = cute_fc2_mod.moe_lowm_fc2
        handoff_counts = {"fc1": 0, "sm103_fc2": 0, "cute_fc2": 0}

        def _count_fc1(*a, **kw):
            handoff_counts["fc1"] += 1
            return orig_fc1_op(*a, **kw)

        def _count_sm103_fc2(*a, **kw):
            handoff_counts["sm103_fc2"] += 1
            return orig_fc2_op(*a, **kw)

        def _count_cute_fc2(*a, **kw):
            handoff_counts["cute_fc2"] += 1
            return orig_cute_fc2(*a, **kw)

        with monkeypatch.context() as mp:
            mp.setattr(torch.ops.trtllm, "sm103_lowm_moe_fc1", _count_fc1)
            mp.setattr(torch.ops.trtllm, "sm103_lowm_moe_fc2", _count_sm103_fc2)
            mp.setattr(cute_fc2_mod, "moe_lowm_fc2", _count_cute_fc2)
            got_1152 = handoff_runner.forward(in_1152, tactic=tactic_1152, **tb_1152)
        assert handoff_counts == {"fc1": 1, "sm103_fc2": 0, "cute_fc2": 1}
        ref_1152 = cubin_1152.forward(in_1152, tactic=tactic_1152, **tb_1152)
        _assert_same_table_rows(got_1152, ref_1152, tb_1152, num_tokens, shape_1152.top_k)

        # Above cute_fc2_rows=16, inter=1152 (native FC2 ineligible) stays on stock cubins.
        in_1152_24, tb_1152_24 = _dsv41_inputs(24, shape_1152, local_offset=0, seed=724)
        tactic_1152_24 = list(_bitwise_tactics(_runner(), 24, shape_1152)[0])
        handoff_counts.update({"fc1": 0, "sm103_fc2": 0, "cute_fc2": 0})
        with monkeypatch.context() as mp:
            mp.setattr(torch.ops.trtllm, "sm103_lowm_moe_fc1", _count_fc1)
            mp.setattr(torch.ops.trtllm, "sm103_lowm_moe_fc2", _count_sm103_fc2)
            mp.setattr(cute_fc2_mod, "moe_lowm_fc2", _count_cute_fc2)
            got_1152_24 = handoff_runner.forward(in_1152_24, tactic=tactic_1152_24, **tb_1152_24)
        assert handoff_counts == {"fc1": 0, "sm103_fc2": 0, "cute_fc2": 0}
        ref_1152_24 = cubin_1152.forward(in_1152_24, tactic=tactic_1152_24, **tb_1152_24)
        _assert_same_table_rows(got_1152_24, ref_1152_24, tb_1152_24, 24, shape_1152.top_k)

        # Misaligned 1-byte offset views of w31_sf / w2_sf must be rejected before bulk TMA launch.
        bad_w31_sf = torch.empty(
            args.gemm1_weights_scale.numel() + 16, dtype=torch.uint8, device="cuda"
        )[1 : args.gemm1_weights_scale.numel() + 1].view(args.gemm1_weights_scale.shape)
        bad_w2_sf = torch.empty(
            args.gemm2_weights_scale.numel() + 16, dtype=torch.uint8, device="cuda"
        )[1 : args.gemm2_weights_scale.numel() + 1].view(args.gemm2_weights_scale.shape)
        with pytest.raises(RuntimeError, match="16-byte aligned"):
            torch.ops.trtllm.sm103_lowm_moe_fc1(
                args.hidden_states.view(torch.uint8),
                args.hidden_states_scale.view(torch.uint8).reshape(num_tokens, -1).contiguous(),
                torch.zeros((8,), dtype=torch.int32, device="cuda"),
                torch.zeros((1,), dtype=torch.int32, device="cuda"),
                torch.zeros((1,), dtype=torch.int32, device="cuda"),
                torch.zeros((1,), dtype=torch.int32, device="cuda"),
                1,
                args.gemm1_weights.view(torch.uint8),
                bad_w31_sf,
                args.output1_scale_scalar.contiguous(),
                args.output1_scale_gate_scalar.contiguous(),
                None,
                torch.zeros((8, shape.inter // 2), dtype=torch.uint8, device="cuda"),
                torch.zeros(((shape.inter // 64) * 32,), dtype=torch.uint8, device="cuda"),
                False,
                1,
                3,
                True,
                -1,
            )
        with pytest.raises(RuntimeError, match="16-byte aligned"):
            torch.ops.trtllm.sm103_lowm_moe_fc2(
                torch.zeros((8, shape.inter // 2), dtype=torch.uint8, device="cuda"),
                torch.zeros(((shape.inter // 64) * 32,), dtype=torch.uint8, device="cuda"),
                args.gemm2_weights.view(torch.uint8),
                bad_w2_sf,
                args.output2_scale_scalar.contiguous(),
                torch.zeros((1,), dtype=torch.int32, device="cuda"),
                torch.zeros((1,), dtype=torch.int32, device="cuda"),
                torch.zeros((1,), dtype=torch.int32, device="cuda"),
                1,
                torch.zeros((8, shape.hidden), dtype=torch.bfloat16, device="cuda"),
                0,
                1,
                True,
                0,
                False,
            )
        # Misaligned offset views of h_ws (1B off) and FC2 out (2B off) must be rejected before launch.
        bad_h_ws = torch.empty(8 * (shape.inter // 2) + 8, dtype=torch.uint8, device="cuda")[
            1 : 8 * (shape.inter // 2) + 1
        ].view(8, shape.inter // 2)
        with pytest.raises(RuntimeError, match="8-byte aligned"):
            torch.ops.trtllm.sm103_lowm_moe_fc1(
                args.hidden_states.view(torch.uint8),
                args.hidden_states_scale.view(torch.uint8).reshape(num_tokens, -1).contiguous(),
                torch.zeros((8,), dtype=torch.int32, device="cuda"),
                torch.zeros((1,), dtype=torch.int32, device="cuda"),
                torch.zeros((1,), dtype=torch.int32, device="cuda"),
                torch.zeros((1,), dtype=torch.int32, device="cuda"),
                1,
                args.gemm1_weights.view(torch.uint8),
                args.gemm1_weights_scale.view(torch.uint8),
                args.output1_scale_scalar.contiguous(),
                args.output1_scale_gate_scalar.contiguous(),
                None,
                bad_h_ws,
                torch.zeros(((shape.inter // 64) * 32,), dtype=torch.uint8, device="cuda"),
                False,
                1,
                3,
                True,
                -1,
            )
        bad_fc2_out = torch.empty(8 * shape.hidden + 4, dtype=torch.bfloat16, device="cuda")[
            1 : 8 * shape.hidden + 1
        ].view(8, shape.hidden)
        with pytest.raises(RuntimeError, match="8-byte aligned"):
            torch.ops.trtllm.sm103_lowm_moe_fc2(
                torch.zeros((8, shape.inter // 2), dtype=torch.uint8, device="cuda"),
                torch.zeros(((shape.inter // 64) * 32,), dtype=torch.uint8, device="cuda"),
                args.gemm2_weights.view(torch.uint8),
                args.gemm2_weights_scale.view(torch.uint8),
                args.output2_scale_scalar.contiguous(),
                torch.zeros((1,), dtype=torch.int32, device="cuda"),
                torch.zeros((1,), dtype=torch.int32, device="cuda"),
                torch.zeros((1,), dtype=torch.int32, device="cuda"),
                1,
                bad_fc2_out,
                0,
                1,
                True,
                0,
                False,
            )

        # Negative boundary: m = SM103_LOWM_FC1_MAX_TOKENS + 1 (49) must decline SM103 FC1.
        in_49, tb_49 = _dsv41_inputs(
            decode_moe.SM103_LOWM_FC1_MAX_TOKENS + 1, shape, local_offset=0, seed=849
        )
        tactic_49 = list(_bitwise_tactics(_runner(), 49, shape)[0])
        fc1_49_calls = 0

        def _spy_fc1_49(*a, **kw):
            nonlocal fc1_49_calls
            fc1_49_calls += 1
            return orig_fc1_op(*a, **kw)

        with monkeypatch.context() as mp:
            mp.setattr(torch.ops.trtllm, "sm103_lowm_moe_fc1", _spy_fc1_49)
            sm103_runner.forward(in_49, tactic=tactic_49, **tb_49)
        assert fc1_49_calls == 0

        # Cover caller-owned tile-8 prerouted path in _forward_decode against pure cubin FC1 + CuTe FC2.
        pr_sizes = prerouted_table_sizes(num_tokens, shape.top_k, shape.local, decode_moe.TILE_N)
        pr_flat = torch.zeros(sum(pr_sizes), dtype=torch.int32, device="cuda")
        pr_views = prerouted_table_views(
            pr_flat, num_tokens, shape.top_k, shape.local, decode_moe.TILE_N
        )
        e2p_pr, p2t_pr, cb_pr, cl_pr, nc_pr, padded_pr = pr_views
        torch.ops.trtllm.sm103_build_tile8_tables(
            inputs[-1].contiguous(), 0, shape.local, e2p_pr, p2t_pr, cb_pr, cl_pr, nc_pr, True
        )
        padded_pr.copy_(nc_pr * decode_moe.TILE_N)
        prerouted_runner = FP4BlockScaleMoERunner(
            shape.num_experts, shape.top_k, None, None, shape.inter, 0, shape.local,
            _DSV41_ROUTED_SCALE, 1, False, 0, decode_tuning=True, sm103_lowm_moe_rows=48,
        )  # fmt: skip
        prerouted_ref_runner = FP4BlockScaleMoERunner(
            shape.num_experts, shape.top_k, None, None, shape.inter, 0, shape.local,
            _DSV41_ROUTED_SCALE, 1, False, 0, decode_tuning=True,
        )  # fmt: skip
        pr_args = (pr_views, inputs[-1], inputs[-2])
        pr_fc1_calls = 0

        def _spy_pr_fc1(*op_args, **op_kwargs):
            nonlocal pr_fc1_calls
            pr_fc1_calls += 1
            return orig_fc1_op(*op_args, **op_kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(torch.ops.trtllm, "sm103_lowm_moe_fc1", _spy_pr_fc1)
            pr_got = prerouted_runner.forward(inputs, tactic=tactic, prerouted=pr_args)
            pr_ref = prerouted_ref_runner.forward(inputs, tactic=tactic, prerouted=pr_args)
        assert pr_fc1_calls == 1
        valid_pr = e2p_pr >= 0
        assert int(valid_pr.sum()) > 0
        assert torch.equal(
            pr_got[0][e2p_pr[valid_pr].long()].view(torch.int16),
            pr_ref[0][e2p_pr[valid_pr].long()].view(torch.int16),
        )

        # Boundary: all routes map to remote experts (num_ctas == 0) must keep every Lamport sentinel.
        remote_ids = torch.full(
            (num_tokens, shape.top_k), shape.local, dtype=torch.int32, device="cuda"
        )
        remote_inputs = list(inputs)
        remote_inputs[-1] = remote_ids
        remote_args = FP4BlockScaleMoEInputs(*remote_inputs)
        remote_lamport = torch.full(
            (lamport_rows, shape.hidden), -1, dtype=torch.int16, device="cuda"
        ).view(torch.bfloat16)
        empty_fc1 = decode_moe.run_sm103_lowm_fc1(
            remote_args,
            top_k=shape.top_k,
            local_expert_offset=0,
            local_num_experts=shape.local,
            routing_tables=None,
            routing_tiles=(),
            routing_max_ctas=0,
            prerouted=None,
            lamport_out=remote_lamport,
        )
        assert int(empty_fc1[7].item()) == 0
        empty_out = decode_moe.run_sm103_lowm_fc2(
            empty_fc1, remote_args, remote_lamport, cubin_tile_k=tile_k
        )
        assert torch.all(empty_out[0].view(torch.int16) == -1)

        # Non-SM103 fail-closed & mixed-device / non-CUDA device probing check.
        assert not decode_moe.sm103_lowm_moe_supported(torch.device("cpu"))
        active_dev = [-1]

        @contextlib.contextmanager
        def _track_device(idx):
            prev = active_dev[0]
            active_dev[0] = idx
            try:
                yield
            finally:
                active_dev[0] = prev

        try:
            with monkeypatch.context() as mp:
                decode_moe._sm103_lowm_moe_supported_for_device.cache_clear()
                caps = {0: (10, 0), 1: (10, 3)}
                mp.setattr(torch.cuda, "get_device_capability", lambda idx: caps[idx])
                mp.setattr(torch.cuda, "device", _track_device)
                mp.setattr(torch.ops.trtllm, "sm103_lowm_moe_supported", lambda: active_dev[0] == 1)
                assert not decode_moe.sm103_lowm_moe_supported(torch.device("cuda:0"))
                assert decode_moe.sm103_lowm_moe_supported(torch.device("cuda:1"))
                assert not decode_moe.sm103_lowm_fc1_applies(
                    args,
                    0,
                    top_k=shape.top_k,
                    local_num_experts=shape.local,
                    routing_tables=None,
                    routing_tiles=(),
                    prerouted=None,
                    use_dp=False,
                    do_finalize=False,
                    output=None,
                )
        finally:
            decode_moe._sm103_lowm_moe_supported_for_device.cache_clear()
