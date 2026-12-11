# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``dep_cute_experts`` (``cute_experts.py``): a DEP rank's decode expert call on the CuTe DSL GEMMs.

Host part (``moe.py`` loaded from its file; no built package):
* ``moe.run_experts`` calls a layer's op only when the config's switch is on and the layer holds
  one (the knob off installs nothing, so every layer takes the built-in call); the op gets the
  FP32 routing weights, the built-in call its routing-scale dtype.

Package part (the built package, no device):
* the lever tables: knob-only, bitwise, built on ``dep_decode_moe``, installed after the load,
  on at every DEP composition under ``MUSESPARK_OPEN_DEP_FAST_PATHS``;
* refusals: another architecture before any layer is read; a BF16 layer, a leaf that is not the
  native TRTLLM-gen NVFP4 one, padded tensors, extras, a dynamic placement keep the built-in call;
  a model without an eligible layer raises.

Device part (sm107 with the built package; skipped elsewhere), a 16-slot window of 256 slots at
rank offsets 0 and 240 built through the built-in quant method (``[w3; w1]`` packing, the
TRTLLM-gen row shuffles and 128x4 interleave, gate and up quantized with different global
scales, so ``fc31_scale_c`` is not ``fc2_input_scale * fc31_alpha``):
* at 1 / 8 / 64 / 3,328 / 4,096 received rows, skewed routing (one window slot in about 75 % of
  the rows, over 2,000 rows from 3,328 up), rows with no window slot and the dispatch's ``-1``
  padding rows, ``moe.run_experts`` on the op gives the built-in expert call's permuted-row
  validity and its rows bitwise, and the built-in finalize (tile and sparse-slot kernels, and
  ``moe.finalize_into`` into a payload) of the two gives the same bits;
* a CUDA graph of ``run_experts`` on the op plus ``finalize_into``, replayed over fresh inputs,
  gives the eager built-in bits; capturing and replaying compiles no kernel;
* a captured call whose scales no eager call built raises;
* ``dep_cute_pdl`` (FC1 early trigger, FC2 PDL + weight L2 prefetch) and ``dep_cute_handoff``
  (per-M-tile FC1 -> FC2 hand-off on top) give the same rows through
  ``expanded_idx_to_permuted_idx`` and the same finalize bits as the built-in call, eager and in
  graph replay; the hand-off counters are zero after every call.
"""

from __future__ import annotations

import functools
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
_DEP_PKG = (
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open"
    ".muse_spark_open_816b_a42b_nvfp4__sm_107__dep"
)

EXPERTS, LOCAL, TOP_K = 256, 16, 8
HIDDEN, INTER = 4096, 4096
EPS = 1e-6


def _host_moe():
    """``moe.py`` under a package alias over the target directory (no built package)."""
    alias = "_musespark_open_dep_cute_under_test"
    if alias not in sys.modules:
        package = types.ModuleType(alias)
        package.__path__ = [str(_DEP_DIR)]
        sys.modules[alias] = package
    return importlib.import_module(f"{alias}.moe")


HOST_MOE = _host_moe()


class _Op:
    def __init__(self):
        self.calls = []

    def __call__(self, x, x_sf, slots, weights):
        self.calls.append(weights.dtype)
        return "cute-rows", "cute-index"


def _host_stand_in(cute_experts: bool, op=None):
    calls = []

    class _Backend:
        input_requirement = types.SimpleNamespace(routing_scales_dtype=torch.bfloat16)

        def run_moe(self, ctx, workspace=None):
            calls.append(ctx.token_final_scales.dtype)
            return ["builtin-rows", "weights", "builtin-index"]

    scheduler = types.SimpleNamespace(_build_run_context=lambda **kw: types.SimpleNamespace(**kw))
    moe = types.SimpleNamespace(
        experts=types.SimpleNamespace(backend=_Backend(), scheduler=scheduler),
        _dep=HOST_MOE.DepMoeConfig(cute_experts=cute_experts),
    )
    if op is not None:
        moe._dep_cute_experts = op
    return moe, calls


@pytest.mark.parametrize(
    "cute_experts, has_op, want",
    [
        (False, False, "builtin"),
        (False, True, "builtin"),
        (True, False, "builtin"),
        (True, True, "cute"),
    ],
    ids=["knob_off", "knob_off_with_op", "bf16_layer", "on"],
)
def test_run_experts_takes_the_op_only_when_switched_on_and_held(cute_experts, has_op, want):
    op = _Op() if has_op else None
    moe, builtin_calls = _host_stand_in(cute_experts, op)
    call = HOST_MOE.DepMoeCall((2, 2), 4)
    weights = torch.rand(4, TOP_K)
    rows, index = HOST_MOE.run_experts(moe, call, None, None, None, weights)
    assert (rows, index) == ((f"{want}-rows", f"{want}-index"))
    if want == "cute":
        assert op.calls == [torch.float32] and builtin_calls == []
    else:
        assert builtin_calls == [torch.bfloat16]
        assert op is None or op.calls == []


def test_the_config_switch_is_off_by_default():
    assert HOST_MOE.DepMoeConfig().cute_experts is False


# ---------------------------------------------------------------- package ---------------------


def _package():
    try:
        dispatch = importlib.import_module(f"{_DEP_PKG}.dispatch")
        cute = importlib.import_module(f"{_DEP_PKG}.cute_experts")
        moe = importlib.import_module(f"{_DEP_PKG}.moe")
    except (ImportError, OSError, RuntimeError):  # no built package (or its libraries) here
        return None
    return types.SimpleNamespace(dispatch=dispatch, cute=cute, moe=moe)


PKG = _package()
needs_package = pytest.mark.skipif(PKG is None, reason="needs the built package")


@needs_package
def test_the_lever_is_knob_only_bitwise_built_on_the_sequence_and_installed_after_the_load():
    dispatch = PKG.dispatch
    name = "dep_cute_experts"
    assert name in dispatch.FAST_PATH_NAMES
    assert dispatch.DEPENDS_ON[name] == ("dep_decode_moe",)
    assert name in dispatch.BITWISE_PATHS
    assert dispatch.KNOB_ONLY[name].startswith("bit-identical")
    assert {p.name: p.hook for p in dispatch.FAST_PATHS}[name] == "load"
    assert dispatch._levers.knob_name(name) == "MUSESPARK_OPEN_LEVER_DEP_CUTE_EXPERTS"
    paths = {(107, 16): dispatch.TargetPaths(dispatch.FAST_PATH_NAMES, dispatch.FOUR_NODE_DEP16)}
    knob = dispatch._levers.knob_name

    def table(**values):
        knobs = {knob(k): v for k, v in values.items()}
        return dispatch.table_for(paths, 107, 16, (128, 16), 32, "gen", knobs, 256)

    assert name not in table().paths()
    assert name not in table(dep_decode_moe="on").paths()
    assert set(table(dep_decode_moe="on", dep_cute_experts="on").paths()) == {
        "dep_decode_moe",
        name,
    }
    with pytest.raises(ValueError, match="builds on dep_decode_moe"):
        table(dep_cute_experts="on")
    modeling = importlib.import_module(f"{_DEP_PKG}.modeling")
    assert name in modeling.LOAD_PATHS and name not in modeling.CONSTRUCT_PATHS
    for key, served in modeling.TARGET_PATHS.items():
        assert name in served.served, key


def _refusal_leaf(**overrides):
    from tensorrt_llm._torch.moe.fused_moe.moe_op_backend import TRTLLMOpBackend
    from tensorrt_llm._torch.utils import ActivationType

    leaf = types.SimpleNamespace(
        has_nvfp4=True,
        op_backend=object.__new__(TRTLLMOpBackend),
        num_slots=EXPERTS,
        slot_start=240,
        expert_size_per_partition=LOCAL,
        hidden_size=HIDDEN,
        bias=False,
        act_alpha=None,
        act_beta=None,
        act_clamp=None,
        fc31_act_scale=None,
        activation_type=ActivationType.Swiglu,
        fc31_alpha=torch.ones(LOCAL),
        fc31_scale_c=torch.ones(LOCAL),
        fc2_alpha=torch.ones(LOCAL),
        fc2_input_scale=torch.ones(1),
        w3_w1_weight=torch.empty(LOCAL, 2 * INTER, HIDDEN // 2, dtype=torch.uint8, device="meta"),
        w2_weight=torch.empty(LOCAL, HIDDEN, INTER // 2, dtype=torch.uint8, device="meta"),
    )
    for key, value in overrides.items():
        setattr(leaf, key, value)
    return leaf


def _refusal_moe(balancer=None, **overrides):
    experts = types.SimpleNamespace(
        backend=_refusal_leaf(**overrides), layer_load_balancer=balancer
    )
    return types.SimpleNamespace(experts=experts, top_k=TOP_K)


_LAUNCH_LEVER_BASE = {
    "dep_cute_pdl": ("dep_cute_experts",),
    "dep_cute_handoff": ("dep_cute_experts", "dep_cute_pdl"),
}


@needs_package
@pytest.mark.parametrize("name", ["dep_cute_pdl", "dep_cute_handoff"])
def test_the_cute_launch_levers_are_knob_only_bitwise_on_the_cute_experts_and_load_time(name):
    dispatch = PKG.dispatch
    assert name in dispatch.FAST_PATH_NAMES
    assert dispatch.DEPENDS_ON[name] == _LAUNCH_LEVER_BASE[name][-1:]
    assert name in dispatch.BITWISE_PATHS
    assert dispatch.KNOB_ONLY[name].startswith("bit-identical")
    assert {p.name: p.hook for p in dispatch.FAST_PATHS}[name] == "load"
    assert dispatch._levers.knob_name(name) == "MUSESPARK_OPEN_LEVER_" + name.upper()
    paths = {(107, 16): dispatch.TargetPaths(dispatch.FAST_PATH_NAMES, dispatch.FOUR_NODE_DEP16)}
    knob = dispatch._levers.knob_name

    def table(**values):
        knobs = {knob(k): v for k, v in values.items()}
        return dispatch.table_for(paths, 107, 16, (128, 16), 32, "gen", knobs, 256)

    base = dict(dep_decode_moe="on", **{k: "on" for k in _LAUNCH_LEVER_BASE[name]})
    assert name not in table(**base).paths()
    assert set(table(**base, **{name: "on"}).paths()) == {
        "dep_decode_moe",
        *_LAUNCH_LEVER_BASE[name],
        name,
    }
    below = dict(base)
    below.pop(_LAUNCH_LEVER_BASE[name][-1])
    with pytest.raises(ValueError, match=f"builds on {_LAUNCH_LEVER_BASE[name][-1]}"):
        table(**below, **{name: "on"})
    modeling = importlib.import_module(f"{_DEP_PKG}.modeling")
    assert name in modeling.LOAD_PATHS and name not in modeling.CONSTRUCT_PATHS
    for key, served in modeling.TARGET_PATHS.items():
        assert name in served.served, key


@needs_package
def test_the_native_nvfp4_window_is_eligible():
    assert PKG.cute.refusal(_refusal_moe()) is None


@needs_package
@pytest.mark.parametrize(
    "overrides, reason",
    [
        (dict(has_nvfp4=False), "not NVFP4"),
        (dict(op_backend=object()), "native TRTLLM-gen"),
        (dict(bias=True), "biases"),
        (dict(act_clamp=torch.ones(LOCAL)), "act_clamp"),
        (dict(activation_type=0), "SwiGLU"),
        (dict(fc31_scale_c=None), "fc31_scale_c"),
        (dict(expert_size_per_partition=32), "slot window"),
        (dict(hidden_size=HIDDEN + 128), "padded"),
        (
            dict(
                w2_weight=torch.empty(
                    LOCAL, HIDDEN, INTER // 2 + 64, dtype=torch.uint8, device="meta"
                )
            ),
            "padded",
        ),
    ],
    ids=["bf16", "other_leaf", "bias", "clamp", "activation", "scale", "window", "hidden", "inter"],
)
def test_a_layer_the_op_cannot_serve_keeps_the_builtin_call(overrides, reason):
    from tensorrt_llm._torch.utils import ActivationType

    if overrides.get("activation_type") == 0:
        overrides["activation_type"] = next(a for a in ActivationType if a != ActivationType.Swiglu)
    assert reason in PKG.cute.refusal(_refusal_moe(**overrides))


@needs_package
def test_a_dynamic_placement_keeps_the_builtin_call():
    balancer = types.SimpleNamespace(is_static_routing=lambda: False)
    assert "not static" in PKG.cute.refusal(_refusal_moe(balancer))


@needs_package
@pytest.mark.parametrize("capability", [(10, 3), (10, 0), None])
def test_another_architecture_is_refused_before_any_layer_is_read(capability):
    class _Untouchable:
        @property
        def layers(self):
            raise AssertionError("read the layers on another architecture")

    with pytest.raises(ValueError, match="written for sm107"):
        PKG.cute.build(_Untouchable(), capability)


@needs_package
def test_a_model_of_bf16_layers_only_is_refused():
    layers = [
        types.SimpleNamespace(layer_idx=i, feed_forward=_refusal_moe(has_nvfp4=False))
        for i in (0, 61)
    ]
    with pytest.raises(ValueError, match="no eligible NVFP4 layer"):
        PKG.cute.build(types.SimpleNamespace(layers=layers), (10, 7))


# ---------------------------------------------------------------- device ----------------------

ON_SM107 = (
    PKG is not None
    and torch.cuda.is_available()
    and tuple(torch.cuda.get_device_capability()) == (10, 7)
)
needs_sm107 = pytest.mark.skipif(not ON_SM107, reason="the op is written for sm_107")


def _quantize(w: torch.Tensor, global_scale: torch.Tensor):
    """NVFP4 codes ``[N, K / 2]`` uint8 and linear e4m3 block scales ``[N, K / 16]``."""
    fp4, sf = torch.ops.trtllm.fp4_quantize(w, global_scale, 16, False, False)
    rows = w.shape[0]
    return fp4.view(torch.uint8).reshape(rows, -1), sf.view(torch.uint8).reshape(rows, -1)


def _global_scale(w: torch.Tensor) -> torch.Tensor:
    return (448.0 * 6.0 / w.float().abs().amax()).reshape(1)


class _Leaf:
    """A TRTLLM-gen NVFP4 leaf over slots ``[offset, offset + 16)`` of 256, built through the
    built-in quant method's helpers; ``run_moe`` is the leaf's call of the native op backend."""

    def __init__(self, offset: int, seed: int):
        from tensorrt_llm._torch.moe.fused_moe.moe_op_backend import TRTLLMOpBackend
        from tensorrt_llm._torch.moe.fused_moe.quantization import NVFP4TRTLLMGenFusedMoEBaseMethod
        from tensorrt_llm._torch.utils import ActivationType

        method = NVFP4TRTLLMGenFusedMoEBaseMethod()
        gen = torch.Generator(device="cuda").manual_seed(seed)
        dev = "cuda"
        # Activations: RMS ~1 rows; the layer-level input scales of the built-in formulas.
        self.fc31_input_scale = torch.tensor([448.0 * 6.0 / 8.0], device=dev)
        self.fc2_input_scale = torch.tensor([448.0 * 6.0 / 16.0], device=dev)
        w31 = torch.empty(LOCAL, 2 * INTER, HIDDEN // 2, dtype=torch.uint8, device=dev)
        s31 = torch.empty(LOCAL, 2 * INTER, HIDDEN // 16, dtype=torch.uint8, device=dev)
        w2 = torch.empty(LOCAL, HIDDEN, INTER // 2, dtype=torch.uint8, device=dev)
        s2 = torch.empty(LOCAL, HIDDEN, INTER // 16, dtype=torch.uint8, device=dev)
        ws2 = torch.empty(3, LOCAL, device=dev)  # gate, up, down weight_scale_2
        for e in range(LOCAL):
            gate = (torch.randn(INTER, HIDDEN, generator=gen, device=dev) * 0.02).bfloat16()
            up = (torch.randn(INTER, HIDDEN, generator=gen, device=dev) * 0.03).bfloat16()
            down = (torch.randn(HIDDEN, INTER, generator=gen, device=dev) * 0.02).bfloat16()
            for k, (w, codes, scales, rows) in enumerate(
                ((gate, w31, s31, slice(INTER, None)), (up, w31, s31, slice(0, INTER)))
            ):
                g = _global_scale(w)
                q, s = _quantize(w, g)
                codes[e, rows], scales[e, rows] = q, s
                ws2[k, e] = 1.0 / g
            g = _global_scale(down)
            w2[e], s2[e] = _quantize(down, g)
            ws2[2, e] = 1.0 / g
        s31 = s31.view(torch.float8_e4m3fn)
        s2 = s2.view(torch.float8_e4m3fn)
        for e in range(LOCAL):
            method._shuffle_w3_w1_weight(None, w31[e])
            method._shuffle_w2_weight(w2[e])
            method._shuffle_and_interleave_w3_w1_weight_scale(s31[e], num_elts_per_sf=16)
            method._shuffle_and_interleave_w2_weight_scale(s2[e], num_elts_per_sf=16)
        torch.cuda.synchronize()
        self.w3_w1_weight, self.w3_w1_weight_scale = w31, s31
        self.w2_weight, self.w2_weight_scale = w2, s2
        self.fc31_alpha = (ws2[0] / self.fc31_input_scale).contiguous()
        self.fc31_scale_c = (self.fc2_input_scale * ws2[1] / self.fc31_input_scale).contiguous()
        self.fc2_alpha = (ws2[2] / self.fc2_input_scale).contiguous()
        assert not torch.equal(ws2[0], ws2[1])
        self.has_nvfp4 = True
        self.op_backend = TRTLLMOpBackend()
        self.num_slots, self.slot_start, self.expert_size_per_partition = EXPERTS, offset, LOCAL
        self.hidden_size = HIDDEN
        self.bias = False
        self.act_alpha = self.act_beta = self.act_clamp = self.fc31_act_scale = None
        self.activation_type = ActivationType.Swiglu
        self.input_requirement = types.SimpleNamespace(routing_scales_dtype=torch.bfloat16)

    def run_moe(self, ctx, workspace=None):
        from tensorrt_llm._torch.moe.fused_moe.routing import RoutingMethodType
        from tensorrt_llm._torch.moe.fused_moe.trtllm_gen.kernel_inputs import (
            to_trtllm_gen_act_type,
        )

        return self.op_backend.run_fp4_block_scale_moe(
            None, None, ctx.x, ctx.x_sf,
            self.w3_w1_weight, self.w3_w1_weight_scale, None, None, None, None,
            self.w2_weight, self.w2_weight_scale, None,
            self.fc31_scale_c, self.fc31_alpha, self.fc2_alpha,
            self.num_slots, ctx.token_selected_slots.shape[-1], None, None, INTER,
            self.slot_start, self.expert_size_per_partition, None,
            int(RoutingMethodType.MiniMax2),
            do_finalize=ctx.do_finalize,
            topk_weights=ctx.token_final_scales,
            topk_ids=ctx.token_selected_slots,
            valid_hidden_size=HIDDEN,
            valid_intermediate_size=None,
            gated_act_type=to_trtllm_gen_act_type(self.activation_type),
            output=None,
            use_dp=True,
        )  # fmt: skip


@functools.lru_cache(maxsize=None)
def _layer(offset: int):
    """A stand-in MoE layer (the attributes ``run_experts`` / ``finalize`` / ``refusal`` read)
    over a ``_Leaf`` at ``offset``, with its norm weight, and its op."""
    return _layer_with(offset, "plain")


@functools.lru_cache(maxsize=None)
def _layer_with(offset: int, variant: str):
    """``_layer`` with the op built as ``variant``: plain, ``pdl`` (``dep_cute_pdl``) or
    ``handoff`` (``dep_cute_pdl`` + ``dep_cute_handoff``)."""
    from tensorrt_llm._torch.models import modeling_musespark_open as builtin

    leaf = _Leaf(offset, seed=11 + offset)
    gen = torch.Generator(device="cuda").manual_seed(5 + offset)
    scheduler = types.SimpleNamespace(_build_run_context=lambda **kw: types.SimpleNamespace(**kw))
    moe = types.SimpleNamespace(
        experts=types.SimpleNamespace(backend=leaf, scheduler=scheduler, layer_load_balancer=None),
        top_k=TOP_K,
        mapping=types.SimpleNamespace(moe_tp_size=1),
        post_expert_norm_weight=(
            torch.randn(HIDDEN, generator=gen, device="cuda") * 0.1
        ).bfloat16(),
        post_expert_norm_eps=EPS,
        expert_hidden_size=HIDDEN,
        _large_finalize_sparse=True,
        _dep=PKG.moe.DepMoeConfig(),
    )
    moe.finalize = functools.partial(builtin.MuseSparkOpenMoE.finalize, moe)
    assert PKG.cute.refusal(moe) is None
    op = PKG.cute.DepCuteExperts(
        leaf, TOP_K, pdl=variant in ("pdl", "handoff"), handoff=variant == "handoff"
    )
    op.prepare()
    return moe, op


def _inputs(moe, rows: int, seed: int, skew: bool = True):
    """Received rows of a DEP16 decode call: NVFP4 rows + linear block scales, global slots
    (skewed into the window, one hot window slot), FP32 weights, and the local-pair mask."""
    leaf = moe.experts.backend
    offset = leaf.slot_start
    gen = torch.Generator(device="cuda").manual_seed(seed)
    scale = torch.where(torch.rand(rows, 1, generator=gen, device="cuda") < 0.1, 4.0, 1.0)
    y = (torch.randn(rows, HIDDEN, generator=gen, device="cuda") * scale).bfloat16()
    x, sf = _quantize(y, leaf.fc31_input_scale)
    score = torch.rand(rows, EXPERTS, generator=gen, device="cuda")
    if skew:
        score[:, offset : offset + LOCAL] += 0.35
        hot = torch.rand(rows, generator=gen, device="cuda") < 0.75
        score[hot, offset + 5] += 2.0
    if rows >= 8:
        score[rows // 2, offset : offset + LOCAL] = -1.0  # a row with no window slot
    slots = score.topk(TOP_K, dim=1).indices
    order = torch.rand(rows, TOP_K, generator=gen, device="cuda").argsort(dim=1)
    slots = slots.gather(1, order).to(torch.int32)
    if rows >= 64:
        slots[rows - rows // 16 :] = -1  # the dispatch's padding rows
    weights = torch.rand(rows, TOP_K, generator=gen, device="cuda") + 0.05
    weights = (weights / weights.sum(dim=1, keepdim=True)).float()
    local = (slots >= offset) & (slots < offset + LOCAL)
    return x, sf, slots.contiguous(), weights.contiguous(), local


def _run(moe, op, cute: bool, x, sf, slots, weights):
    rows = x.shape[0]
    moe._dep.cute_experts = cute
    moe._dep_cute_experts = op
    call = PKG.moe.DepMoeCall((rows,), rows)
    return PKG.moe.run_experts(moe, call, x, sf, slots, weights)


def _valid(out, index):
    flat = index.reshape(-1).long()
    return (flat >= 0) & (flat < out.shape[0]), flat


def _finalized(moe, out, index, weights, rows, sparse: bool):
    moe._large_finalize_sparse = sparse
    return moe.finalize(out, index, weights, rows, out_dtype=torch.bfloat16)


def _bits(t):
    return t.contiguous().view(torch.int16)


_VARIANTS = ["plain", "pdl", "handoff"]
_VARIANT_IDS = _VARIANTS


def _counters_clean(op) -> bool:
    """The hand-off counters are all zero (true for an op without them)."""
    counters = op.op._handoff_counters
    return counters is None or int(counters.count_nonzero()) == 0


@needs_sm107
@pytest.mark.parametrize("variant", _VARIANTS, ids=_VARIANT_IDS)
@pytest.mark.parametrize("offset", [0, 240], ids=["rank0", "rank15"])
@pytest.mark.parametrize("rows", [1, 8, 64, 3328, 4096])
def test_device_the_op_gives_the_builtin_expert_rows_and_finalize_bits(offset, rows, variant):
    moe, op = _layer_with(offset, variant)
    x, sf, slots, weights, local = _inputs(moe, rows, seed=rows + offset)
    if rows >= 3328:
        assert int((slots == offset + 5).sum()) >= 2000
    want = _run(moe, op, False, x, sf, slots, weights)
    got = _run(moe, op, True, x, sf, slots, weights)
    torch.cuda.synchronize()
    assert _counters_clean(op)
    want_valid, want_index = _valid(*want)
    got_valid, got_index = _valid(*got)
    assert torch.equal(want_valid, local.reshape(-1))
    assert torch.equal(got_valid, want_valid)
    if bool(want_valid.any()):
        a = want[0][want_index[want_valid]]
        b = got[0][got_index[got_valid]]
        assert not bool(torch.isnan(a.float()).any())
        assert float(a.float().pow(2).mean()) > 0.0
        assert torch.equal(_bits(b), _bits(a))
    for sparse in (False, True):
        fa = _finalized(moe, *want, weights, rows, sparse)
        fb = _finalized(moe, *got, weights, rows, sparse)
        assert torch.equal(_bits(fb), _bits(fa)), f"finalize sparse={sparse}"
    pa = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device="cuda")
    pb = torch.empty_like(pa)
    PKG.moe.finalize_into(moe, *want, weights, rows, pa)
    PKG.moe.finalize_into(moe, *got, weights, rows, pb)
    assert torch.equal(_bits(pb), _bits(pa))


def _cache_sizes():
    from tensorrt_llm._torch.custom_ops import cute_dsl_custom_ops as ops

    return (
        len(ops.Sm107BlockScaledContiguousGatherGroupedGemmActFusionRunner.kernel_cache),
        len(ops.Sm107BlockScaledContiguousGroupedGemmFinalizeFusionRunner.kernel_cache),
    )


@needs_sm107
@pytest.mark.parametrize("variant", _VARIANTS, ids=_VARIANT_IDS)
@pytest.mark.parametrize("rows", [64, 3328])
def test_device_graph_replay_is_the_eager_builtin_bits_and_compiles_nothing(rows, variant):
    moe, op = _layer_with(240, variant)
    x, sf, slots, weights, _ = _inputs(moe, rows, seed=900 + rows)
    payload = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device="cuda")

    def step():
        out, index = _run(moe, op, True, x, sf, slots, weights)
        PKG.moe.finalize_into(moe, out, index, weights, rows, payload)

    step()  # the engine's eager warm-up call: builds the scales, compiles the finalize
    torch.cuda.synchronize()
    before = _cache_sizes()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    for seed in (1, 2):
        nx, nsf, nslots, nweights, _ = _inputs(moe, rows, seed=seed * 1000 + rows)
        x.copy_(nx), sf.copy_(nsf), slots.copy_(nslots), weights.copy_(nweights)
        payload.fill_(0)
        graph.replay()
        torch.cuda.synchronize()
        out, index = _run(moe, op, False, nx, nsf, nslots, nweights)
        want = torch.empty_like(payload)
        PKG.moe.finalize_into(moe, out, index, nweights, rows, want)
        torch.cuda.synchronize()
        assert torch.equal(_bits(payload), _bits(want)), f"replay {seed}"
        assert _counters_clean(op), f"replay {seed}"
    assert _cache_sizes() == before


@needs_sm107
def test_device_a_capture_before_any_eager_call_raises(monkeypatch):
    moe, _ = _layer(0)
    op = PKG.cute.DepCuteExperts(moe.experts.backend, TOP_K)
    op.prepare()
    assert not op.op.scales_current()
    x, sf, slots, weights, _ = _inputs(moe, 8, seed=3)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="before an eager call built the expert scales"):
        op(x, sf, slots, weights)
    monkeypatch.undo()
    op(x, sf, slots, weights)
    assert op.op.scales_current()


@needs_sm107
def test_device_build_gives_every_nvfp4_layer_an_op_and_skips_the_bf16_layers():
    moe, _ = _layer(0)
    bf16 = _refusal_moe(has_nvfp4=False)
    layers = [
        types.SimpleNamespace(layer_idx=0, feed_forward=bf16),
        types.SimpleNamespace(layer_idx=1, feed_forward=moe),
        types.SimpleNamespace(layer_idx=61, feed_forward=bf16),
    ]
    ops, skipped = PKG.cute.build(types.SimpleNamespace(layers=layers), (10, 7))
    assert [(idx, m) for idx, m, _ in ops] == [(1, moe)]
    assert set(skipped) == {0, 61} and all("not NVFP4" in r for r in skipped.values())
    assert PKG.cute.install(ops) == [1]
    assert moe._dep_cute_experts is ops[0][2]
    assert not hasattr(bf16, "_dep_cute_experts")
