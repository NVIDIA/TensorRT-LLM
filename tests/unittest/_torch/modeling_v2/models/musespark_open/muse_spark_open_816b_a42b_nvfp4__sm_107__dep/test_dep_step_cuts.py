# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``dep_finalize_skip_pad`` (``finalize_pad.py``) and ``dep_router_feed`` (``router_feed.py``).

Host part (the two modules loaded from their files; no built package): the feed installer
re-classes only the built-in post-attention residual join, keeps it out of the MoE's module
tree, refuses another class and changes nothing then; ``router_logits`` uses a feed only for
the input it was written for, once, and only where the built-in router takes its FP32 path;
the skip-pad launcher refuses a top-k its slot vector cannot hold.

Device part (CUDA with the built package; skipped elsewhere):
* the skip-pad finalize stores the built-in sparse-slot kernel's bits on every row with a local
  slot and leaves every padding row unwritten, at a DEP16 decode step's 2,816 / 3,072 / 3,328
  dispatched rows, eagerly and under CUDA-graph replay;
* the feed residual join returns the built-in join's residual stream and next input bit for
  bit, its feed is the next input widened, at 136..256 rows, both next-norm orderings, eagerly
  and under CUDA-graph replay;
* the router logits from the feed are the built-in ``router_logits`` bits;
* ``moe.route_beside_pool`` with the feed, captured with the residual join in one CUDA graph and
  replayed over fresh inputs with allocator churn between replays, gives the eager built-in
  route (no feed) bit for bit: logits, slots, weights, NVFP4 values and block scales. The router
  is delayed on its side stream and the pool allocates and writes blocks of the feed's size on
  the layer's stream, so a feed block handed back before the side stream joins would be
  overwritten before the router reads it.
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib
import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[7]
_DEP_DIR = (
    _ROOT / "tensorrt_llm/_torch/_experimental/modeling_v2/models/musespark_open"
    "/muse_spark_open_816b_a42b_nvfp4__sm_107__dep"
)


def _load(name):
    spec = importlib.util.spec_from_file_location(
        f"_dep_{name}_under_test", _DEP_DIR / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PAD = _load("finalize_pad")
FEED = _load("router_feed")


def _load_package_modules():
    """``moe.py`` and the ``router_feed.py`` its relative imports resolve to, under a package
    alias over the target directory (no built package needed to import them)."""
    alias = "_musespark_open_dep_step_cuts_under_test"
    if alias not in sys.modules:
        package = types.ModuleType(alias)
        package.__path__ = [str(_DEP_DIR)]
        sys.modules[alias] = package
    return importlib.import_module(f"{alias}.moe"), importlib.import_module(f"{alias}.router_feed")


MOE, PFEED = _load_package_modules()


class MuseSparkOpenGatedResidual(torch.nn.Module):
    """A host stand-in with the built-in join's name, a parameter and the method the mixin wraps."""

    def __init__(self):
        super().__init__()
        self.gate = torch.nn.Parameter(torch.zeros(4), requires_grad=False)
        self.calls = 0

    def _add_after_rmsnorm_and_norm(self, residual, branch, eps, next_norm, gain=None):
        self.calls += 1
        return residual, branch


def _model(join_cls=MuseSparkOpenGatedResidual, layers=3):
    out = []
    for idx in range(layers):
        layer = torch.nn.Module()
        layer.layer_idx = idx
        layer.add_attn = join_cls()
        layer.feed_forward = torch.nn.Module()
        out.append(layer)
    return types.SimpleNamespace(layers=out)


def test_the_feed_installer_reclasses_every_join_and_keeps_it_out_of_the_moe_tree():
    model = _model()
    assert FEED.install(model) == [0, 1, 2]
    for layer in model.layers:
        assert isinstance(layer.add_attn, FEED.DepFeedResidual)
        assert isinstance(layer.add_attn, MuseSparkOpenGatedResidual)
        assert layer.feed_forward._dep_feed_from is layer.add_attn
        assert "_dep_feed_from" not in layer.feed_forward._modules
        assert not list(layer.feed_forward.parameters())
    cls = type(model.layers[0].add_attn)
    FEED.install(model)
    assert type(model.layers[0].add_attn) is cls


def test_the_feed_installer_refuses_another_join_and_changes_nothing():
    class Other(torch.nn.Module):
        pass

    model = _model()
    model.layers[1].add_attn = Other()
    with pytest.raises(ValueError, match=r"layers \[1\]"):
        FEED.install(model)
    assert type(model.layers[0].add_attn) is MuseSparkOpenGatedResidual
    assert not hasattr(model.layers[0].feed_forward, "_dep_feed_from")


def test_a_join_the_feed_does_not_take_is_the_builtin_call():
    model = _model(layers=1)
    FEED.install(model)
    join = model.layers[0].add_attn
    join._fused_enabled = True
    residual = torch.zeros(200, FEED.HIDDEN)
    branch = torch.zeros(200, FEED.HIDDEN, dtype=torch.bfloat16)
    assert not FEED.takes(join, residual, branch, None, None)  # host tensors
    out = join._add_after_rmsnorm_and_norm(residual, branch, 1e-6, None)
    assert out == (residual, branch) and join.calls == 1 and join._dep_feed is None


def _feed_moe(rows, bf16x3=False):
    router = torch.nn.Linear(8, 4, bias=False)
    join = types.SimpleNamespace(_dep_feed=None)
    moe = types.SimpleNamespace(
        router=router, metap_multiplier=0.25, _bf16x3_router_enabled=bf16x3, _dep_feed_from=join
    )
    hidden = torch.randn(rows, 8).to(torch.bfloat16)
    feed = hidden.to(torch.float32)
    join._dep_feed = (hidden, feed)
    return moe, join, hidden, feed


def test_the_router_reads_the_feed_once_for_its_own_input():
    moe, join, hidden, feed = _feed_moe(FEED.ROUTER_FP32_MIN_ROWS)
    want = moe.router(hidden.to(torch.float32)) * moe.metap_multiplier
    got = FEED.router_logits(moe, hidden)
    assert torch.equal(got, want) and join._dep_feed is None
    assert FEED.router_logits(moe, hidden) is None


def test_pending_names_the_feed_of_its_own_input_without_using_it():
    moe, join, hidden, feed = _feed_moe(FEED.ROUTER_FP32_MIN_ROWS)
    assert FEED.pending(moe, hidden) is feed
    assert join._dep_feed is not None
    assert FEED.pending(moe, hidden.clone()) is None
    join._dep_feed = None
    assert FEED.pending(moe, hidden) is None


@pytest.mark.parametrize(
    "case",
    ["another_input", "few_rows", "bf16x3", "no_feed", "no_source"],
)
def test_the_router_falls_back_to_the_builtin_call(case):
    rows = FEED.ROUTER_FP32_MIN_ROWS - 1 if case == "few_rows" else FEED.ROUTER_FP32_MIN_ROWS
    moe, join, hidden, _ = _feed_moe(rows, bf16x3=case == "bf16x3")
    if case == "another_input":
        hidden = hidden.clone()
    if case == "no_feed":
        join._dep_feed = None
    if case == "no_source":
        del moe._dep_feed_from
    assert FEED.router_logits(moe, hidden) is None


@pytest.mark.parametrize("top_k", [0, 3, 6])
def test_the_skip_pad_launch_refuses_a_top_k_that_is_not_a_power_of_two(top_k):
    with pytest.raises(ValueError, match="power of two"):
        PAD.launch(
            None, None, None, None, None, None, 1e-6, num_tokens=1, top_k=top_k, hidden_size=8
        )


# ---------------------------------------------------------------- device ----------------------


def _builtin():
    if not torch.cuda.is_available():
        return None
    try:
        from tensorrt_llm._torch.models import modeling_musespark_open as builtin
    except ImportError:
        return None
    return builtin


BUILTIN = _builtin()
needs_device = pytest.mark.skipif(BUILTIN is None, reason="needs a CUDA device and the package")


def _finalize_inputs(rows, top_k=8, hidden=4096, local_experts=16, seed=0):
    """A decode MoE call's finalize operands: ``rows`` dispatched rows of 16 source ranks, the
    first ~38 % of each rank's block valid (1-4 local slots each), the rest padding (-1)."""
    gen = torch.Generator().manual_seed(seed)
    per_rank = rows // 16
    valid = torch.zeros(rows, dtype=torch.bool)
    for rank in range(16):
        count = int(per_rank * (0.30 + 0.16 * torch.rand(1, generator=gen).item()))
        valid[rank * per_rank : rank * per_rank + count] = True
    index = torch.full((rows, top_k), -1, dtype=torch.int32)
    permuted = 0
    for row in torch.nonzero(valid).flatten().tolist():
        slots = torch.randperm(top_k, generator=gen)[
            : 1 + int(torch.randint(0, 4, (1,), generator=gen))
        ]
        for slot in slots.tolist():
            index[row, slot] = permuted
            permuted += 1
    scale = 10.0 ** torch.randint(-3, 3, (permuted, 1), generator=gen).float()
    gemm2 = (torch.randn(permuted, hidden, generator=gen) * scale).to(torch.bfloat16).cuda()
    weights = torch.rand(rows, top_k, generator=gen).cuda()
    norm = (torch.randn(hidden, generator=gen) * 0.1).to(torch.bfloat16).cuda()
    return gemm2, index.cuda(), weights, norm, valid.cuda()


def _builtin_finalize(out, gemm2, index, weights, norm, rows, top_k, hidden):
    import triton

    BUILTIN._post_expert_norm_combine_sparse_kernel[(rows,)](
        out,
        gemm2,
        index.reshape(-1),
        weights.reshape(-1),
        norm,
        gemm2.stride(0),
        gemm2.shape[0],
        1e-6,
        TOP_K=top_k,
        HIDDEN=hidden,
        BLOCK_H=triton.next_power_of_2(hidden),
        num_warps=BUILTIN._SPARSE_FINALIZE_NUM_WARPS,
    )


@needs_device
@pytest.mark.parametrize("rows", [2816, 3072, 3328])
@pytest.mark.parametrize("graph", [False, True], ids=["eager", "graph"])
def test_device_skip_pad_is_the_builtin_finalize_on_every_row_a_reader_reads(rows, graph):
    top_k, hidden = 8, 4096
    gemm2, index, weights, norm, valid = _finalize_inputs(rows, seed=rows)
    want = torch.zeros(rows, hidden, dtype=torch.bfloat16, device="cuda")
    _builtin_finalize(want, gemm2, index, weights, norm, rows, top_k, hidden)
    # A NaN payload no store produces; written through an int16 view, since a NaN that passes
    # through a Python float comes back as the canonical 0x7FC0.
    sentinel = 0x7FC1
    got_bits = torch.full((rows, hidden), sentinel, dtype=torch.int16, device="cuda")
    got = got_bits.view(torch.bfloat16)

    def run():
        PAD.launch(
            BUILTIN,
            got,
            gemm2,
            index,
            weights,
            norm,
            1e-6,
            num_tokens=rows,
            top_k=top_k,
            hidden_size=hidden,
        )

    if graph:
        run()  # compile outside the capture
        got_bits.fill_(sentinel)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run()
        got_bits.fill_(sentinel)
        g.replay()
    else:
        run()
    torch.cuda.synchronize()
    assert torch.equal(got[valid].view(torch.int16), want[valid].view(torch.int16))
    pad = got[~valid].view(torch.int16)
    assert bool((pad == sentinel).all()), "a padding row was written"
    assert bool((want[~valid] == 0).all())


def _join(rows, fp32_order, seed):
    gen = torch.Generator().manual_seed(seed)
    join = BUILTIN.MuseSparkOpenGatedResidual(FEED.HIDDEN, torch.bfloat16).cuda()
    with torch.no_grad():
        join.gate.copy_((torch.randn(FEED.HIDDEN, generator=gen) * 2).to(torch.bfloat16))
    join._fused_enabled = True
    join._preqkv_norm_fp32 = fp32_order
    norm = BUILTIN.RMSNorm(
        hidden_size=FEED.HIDDEN, eps=1e-6, dtype=torch.bfloat16, use_gemma=True
    ).cuda()
    with torch.no_grad():
        norm.weight.copy_((torch.randn(FEED.HIDDEN, generator=gen) * 0.2).to(torch.bfloat16))
    scale = 10.0 ** torch.randint(-2, 3, (rows, 1), generator=gen).float()
    residual = (torch.randn(rows, FEED.HIDDEN, generator=gen) * scale).cuda()
    branch = (torch.randn(rows, FEED.HIDDEN, generator=gen) * scale).to(torch.bfloat16).cuda()
    return join, norm, residual, branch


@needs_device
@pytest.mark.parametrize("rows", [136, 176, 192, 208, 256])
@pytest.mark.parametrize("fp32_order", [False, True], ids=["bf16_next", "fp32_next"])
@pytest.mark.parametrize("graph", [False, True], ids=["eager", "graph"])
def test_device_the_feed_join_is_the_builtin_join_and_its_feed_the_widened_input(
    rows, fp32_order, graph
):
    join, norm, residual, branch = _join(rows, fp32_order, rows)
    want_updated, want_next = join._add_after_rmsnorm_and_norm(residual, branch, 1e-6, norm)
    join.__class__ = FEED._with_mixin(type(join))
    assert FEED.takes(join, residual, branch, norm, None)
    holder = {}

    def run():
        holder["out"] = join._add_after_rmsnorm_and_norm(residual, branch, 1e-6, norm)
        holder["feed"] = join._dep_feed

    run()
    if graph:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run()
        g.replay()
    torch.cuda.synchronize()
    updated, next_input = holder["out"]
    pair = holder["feed"]
    assert pair is not None and pair[0] is next_input
    assert torch.equal(updated.view(torch.int32), want_updated.view(torch.int32))
    assert torch.equal(next_input.view(torch.int16), want_next.view(torch.int16))
    assert torch.equal(pair[1].view(torch.int32), next_input.to(torch.float32).view(torch.int32))


@needs_device
@pytest.mark.parametrize("rows", [176, 208])
def test_device_the_router_logits_from_the_feed_are_the_builtin_bits(rows):
    join, norm, residual, branch = _join(rows, False, 7 * rows)
    join.__class__ = FEED._with_mixin(type(join))
    _, next_input = join._add_after_rmsnorm_and_norm(residual, branch, 1e-6, norm)
    gen = torch.Generator().manual_seed(rows)
    router = torch.nn.Linear(FEED.HIDDEN, 256, bias=False, dtype=torch.float32).cuda()
    with torch.no_grad():
        router.weight.copy_(torch.randn(256, FEED.HIDDEN, generator=gen) * 0.02)
    moe = types.SimpleNamespace(
        router=router, metap_multiplier=0.7, _bf16x3_router_enabled=False, _dep_feed_from=join
    )
    want = BUILTIN.MuseSparkOpenMoE.router_logits(moe, next_input)
    got = FEED.router_logits(moe, next_input)
    torch.cuda.synchronize()
    assert got is not None and join._dep_feed is None
    assert torch.equal(got.view(torch.int32), want.view(torch.int32))


class _SlowRouter(torch.nn.Module):
    """The FP32 router GEMM after a device-side delay on the stream it runs on, so its read of
    the feed lands well after the layer stream's next launches."""

    def __init__(self, weight: torch.Tensor, cycles: int = 1_000_000):
        super().__init__()
        self.weight = weight
        self.cycles = cycles

    def forward(self, x):
        torch.cuda._sleep(self.cycles)
        return torch.nn.functional.linear(x, self.weight)


class _Routing:
    """A routing method stand-in that keeps a copy of the logits it was given."""

    def __init__(self, rows: int):
        self.logits = torch.empty(rows, 256, device="cuda")

    def apply(self, logits):
        self.logits.copy_(logits)
        weights, ids = torch.topk(torch.sigmoid(logits), 8, dim=-1)
        return ids.to(torch.int32), weights

    def clear_routing_memo(self):
        pass


def _route_moe(rows, join, seed):
    gen = torch.Generator().manual_seed(seed)
    weight = (torch.randn(256, FEED.HIDDEN, generator=gen) * 0.02).cuda()
    pool_weight = (torch.randn(4096, FEED.HIDDEN, generator=gen) * 0.02).to(torch.bfloat16).cuda()

    def pooler(hidden):
        # Layer-stream allocations of the feed's shape, written at once: a feed block handed
        # back while the router still has to read it would hold these values.
        for _ in range(2):
            torch.empty(hidden.shape, dtype=torch.float32, device=hidden.device).fill_(-3.0e38)
        return torch.nn.functional.linear(hidden, pool_weight)

    def quantize_input(x):
        scales = x.float().abs().reshape(x.shape[0], -1, 16).amax(-1).to(torch.bfloat16)
        return x.view(torch.uint8), scales.view(torch.uint8)

    experts = types.SimpleNamespace(routing_method=_Routing(rows), quantize_input=quantize_input)
    moe = types.SimpleNamespace(
        router=_SlowRouter(weight),
        metap_multiplier=0.7,
        _bf16x3_router_enabled=False,
        _dep_feed_from=join,
        experts=experts,
        pooler=pooler,
        pre_expert_norm=lambda x: x,
        nvtx=lambda name: contextlib.nullcontext(),
    )
    moe.router_logits = lambda hidden: BUILTIN.MuseSparkOpenMoE.router_logits(moe, hidden)
    return moe


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int32) if t.dtype == torch.float32 else t


@needs_device
@pytest.mark.parametrize("rows", [176, 256])
def test_device_route_beside_pool_with_the_feed_replays_the_eager_builtin_bits(rows):
    join, norm, residual, branch = _join(rows, False, 11 * rows)
    join.__class__ = PFEED._with_mixin(type(join))
    moe = _route_moe(rows, join, rows)
    on = MOE.DepMoeConfig(expert_quant=False, router_stream=torch.cuda.Stream(), router_feed=True)
    off = dataclasses.replace(on, router_feed=False)
    with torch.inference_mode():

        def step(config):
            moe._dep = config
            _, next_input = join._add_after_rmsnorm_and_norm(residual, branch, 1e-6, norm)
            return MOE.route_beside_pool(moe, next_input, config)

        def eager_builtin():
            out = step(off)
            torch.cuda.synchronize()
            return [t.clone() for t in out] + [moe.experts.routing_method.logits.clone()]

        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            for _ in range(2):
                step(on)
        torch.cuda.current_stream().wait_stream(warm)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            held = step(on)
        gen = torch.Generator().manual_seed(rows)
        for replay in range(4):
            scale = 10.0 ** torch.randint(-2, 3, (rows, 1), generator=gen).float()
            residual.copy_(torch.randn(rows, FEED.HIDDEN, generator=gen) * scale)
            branch.copy_((torch.randn(rows, FEED.HIDDEN, generator=gen) * scale).to(torch.bfloat16))
            churn = [
                torch.empty(
                    int(torch.randint(1, 64, (1,), generator=gen)) << 20,
                    device="cuda",
                    dtype=torch.uint8,
                ).fill_(0xFF)
                for _ in range(3)
            ]
            graph.replay()
            torch.cuda.synchronize()
            got = [t.clone() for t in held] + [moe.experts.routing_method.logits.clone()]
            want = eager_builtin()
            del churn
            names = ("slots", "weights", "fp4", "block scales", "logits")
            for name, a, b in zip(names, got, want):
                assert torch.equal(_bits(a), _bits(b)), f"replay {replay}: {name} differ"
