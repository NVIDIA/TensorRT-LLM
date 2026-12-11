# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Op-level GPU parity of the FLUX.3-klein NVFP4 sm_107 target against V1 on the klein
checkpoint.

V1 (``Flux3DistilledPipeline``) and the target (``Flux3KleinNvfp4Sm107Tp1Pipeline``) are each
built through ``PipelineLoader`` from the CI klein checkpoint with V1's 1-GPU NVFP4 example
config (``variant: nvfp4``, VANILLA attention, compiled blocks, no CUDA graphs): V1 with
``TLLM_VISUALGEN_MODELING2_FLUX3`` unset, the target with it set to ``require``. Warmup is
skipped, so both run the GEMM tactics their ops pick without tuning. Then:

* every projection the target loaded holds the bytes of V1's Linear (E2M1 weights, swizzled
  block scales, activation scales, alphas, BF16 weights, QK-norm scales);
* each block makes V1's load-time decisions (fused QKV for the BF16 blocks, the Prims-TS NVFP4
  QKV and the shared quantize for the NVFP4 ones, no per-token adaLN), and the Prims-TS NVFP4
  QKV runs wherever V1's eligibility rules allow it;
* every block, run eagerly on the same inputs, returns V1's output bitwise, once with the QKV
  path each side loaded and once with both on the three-GEMM NVFP4 QKV fallback, with the
  RoPE pair and with the request's prebuilt Prims-TS table. The target's gate_up runs its stock
  pair here (V1's GEMM tactic is the autotuner's, untuned) and its NVFP4 blocks the unfused
  LayerNorm, modulate and quantize (the fused kernel is not bitwise V1); its BF16 blocks (1024
  rows) run the Triton QK-norm + RoPE op, and every block the single-sample attention output;
* every block, run eagerly on two packed samples with one modulation row each (Klein Base
  mode's conditional and unconditional rows), returns V1's output bitwise, for two samples of
  one length (one batched SDPA on both sides) and of two lengths (per-sample attention);
* every NVFP4 block prepares the fused gate_up + SwiGLU + NVFP4 quantize kernel, and returns
  bitwise the same output with it as with its stock pair when that pair's GEMM runs the fused
  kernel's CuTe DSL tactic;
* every NVFP4 block that shares one quantize prepares the fused LayerNorm + adaLN modulate +
  NVFP4 quantize kernel, calls it on its own inputs, and returns bitwise the output of the
  unfused block whose shared quantize returns the kernel's codes and scales (the kernel's
  values against a reference are ``test_flux3_klein_sm107_adaln_nvfp4.py``'s);
* a whole transformer step is bitwise the same with and without the text-mode stream overlap
  and the prebuilt RoPE tables;
* Klein Base mode's DiT (``Flux3KleinBaseTransformer``, swapped onto the klein weights) and
  V1's DiT with ``flow_map=False`` (V1 ``Flux3Pipeline``'s) give bitwise the same text and
  reference streams ``prepare_static_inputs`` computes once per request and the same image
  velocity of one step on two packed samples (T2I and edit; text windows of one length and of
  two), all blocks eager, with the target's stock gate_up and unfused AdaLN;
* the target takes its default levers (``TLLM_FLUX3_SM107_LEVERS`` unset): its text encoder's
  RMSNorms run the ``text_rms_norm`` op, and its prompt context is V1's bitwise at both warmup
  text windows, eagerly and replayed from the CUDA graph its warmup captures per window; a
  replayed context held across another replay (Klein Base's prompt and negative prompt) keeps
  its bytes.

Whole generations are compared in separate processes by the target's LPIPS gate
(``tests/integration/defs/visual_gen/modeling_v2/flux3/flux3_klein_nvfp4__sm_107__tp1``).

SM107 only (skipped elsewhere).
"""

import contextlib
from pathlib import Path

import pytest
import torch
from utils.llm_data import get_checkpoint

from tensorrt_llm._torch.visual_gen import prims_ts
from tensorrt_llm._torch.visual_gen.modeling_v2.models.flux3 import routing
from tensorrt_llm._torch.visual_gen.modeling_v2.models.flux3.flux3_klein_nvfp4__sm_107__tp1 import (  # noqa: E501
    levers,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.flux3.flux3_klein_nvfp4__sm_107__tp1 import (  # noqa: E501
    text_encoder as text_encoder_sm107,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.flux3.flux3_klein_nvfp4__sm_107__tp1 import (  # noqa: E501
    transformer as transformer_sm107,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.flux3.flux3_klein_nvfp4__sm_107__tp1.ops import (  # noqa: E501
    adaln_nvfp4,
    gate_up_swiglu_nvfp4,
)
from tensorrt_llm._torch.visual_gen.models.flux3 import fused_gemm_common
from tensorrt_llm._torch.visual_gen.models.flux3.packed import pack
from tensorrt_llm._torch.visual_gen.models.flux3.pipeline_flux3 import (
    WARMUP_TEXT_WINDOWS,
    _prepare_image_ids,
    _prepare_text_ids,
    _transformer_inputs,
)
from tensorrt_llm._torch.visual_gen.models.flux3.transformer_flux3 import _expand_rows

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="The FLUX.3-klein NVFP4 sm_107 Modeling V2 target runs on sm_107",
)

KLEIN = "flux-3-image-klein"
_ROOT = Path(__file__).resolve().parents[8]
_V1_CONFIG = _ROOT / "examples" / "visual_gen" / "configs" / "flux3-fp4-1gpu.yaml"
_STACKS = (
    "image_mode_blocks",
    "image_cond_mode_blocks",
    "txt_mode_blocks",
    "single_transformer_blocks",
)
SIZE = 512
#: The CuTe DSL tactic of the fused gate_up kernel (``gate_up_swiglu_nvfp4._TACTIC``).
FUSED_TACTIC = (
    "base",
    (256, 256, 256),
    (256, 256, 128),
    (2, 1),
    False,
    False,
    "clc_dynamic",
    "m",
    1,
)


def test_fused_tactic_is_the_ops() -> None:
    """``FUSED_TACTIC`` names the fused gate_up op's own tile constants. Fields [4:] are literals
    of the op's ``_compiled_kernel``; the CPU test ``test_gpu_tests_pin_the_fused_kernels_tactic``
    checks them and this tuple pre-merge."""
    assert FUSED_TACTIC[0] == "base"
    assert FUSED_TACTIC[1] == gate_up_swiglu_nvfp4._MMA_TILER
    assert FUSED_TACTIC[2] == gate_up_swiglu_nvfp4._MMA_INST_SHAPE
    assert FUSED_TACTIC[3] == gate_up_swiglu_nvfp4._CLUSTER_SHAPE_MN


def _load(v2: bool):
    from tensorrt_llm._torch.visual_gen.pipeline_loader import PipelineLoader
    from tensorrt_llm.visual_gen.args import VisualGenArgs

    args = VisualGenArgs.from_yaml(_V1_CONFIG, model=get_checkpoint(KLEIN))
    with pytest.MonkeyPatch.context() as patch:
        # The target takes its default levers (levers.DEFAULT) whatever the environment sets.
        patch.delenv(levers.ENV_VAR, raising=False)
        if v2:
            patch.setenv(routing.ENV_VAR, "require")
        else:
            patch.delenv(routing.ENV_VAR, raising=False)
        return PipelineLoader(args).load(skip_warmup=True)


@pytest.fixture(scope="module")
def pipelines():
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.flux3.flux3_klein_nvfp4__sm_107__tp1.pipeline import (  # noqa: E501
        Flux3KleinNvfp4Sm107Tp1Pipeline,
    )
    from tensorrt_llm._torch.visual_gen.models.flux3.pipeline_flux3 import Flux3DistilledPipeline

    v1 = _load(v2=False)
    v2 = _load(v2=True)
    assert type(v1) is Flux3DistilledPipeline
    assert type(v2) is Flux3KleinNvfp4Sm107Tp1Pipeline
    yield v1, v2
    del v1, v2
    torch.cuda.empty_cache()


def _blocks(pipeline, stack: str) -> list:
    return [getattr(block, "_orig_mod", block) for block in getattr(pipeline.transformer, stack)]


def _block_pairs(v1, v2):
    for stack in _STACKS:
        one, two = _blocks(v1, stack), _blocks(v2, stack)
        assert len(one) == len(two), stack
        for index, pair in enumerate(zip(one, two)):
            yield f"{stack}.{index}", pair


def _bytes(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().contiguous().reshape(-1).view(torch.uint8)


def _assert_same_bytes(expected: torch.Tensor, actual: torch.Tensor, what: str) -> None:
    assert torch.equal(_bytes(expected), _bytes(actual)), f"{what} differs from V1"


_NVFP4_FIELDS = ("weight", "weight_scale", "input_scale", "alpha")


def _nvfp4_fields(linear) -> dict:
    return {name: getattr(linear, name) for name in _NVFP4_FIELDS}


def test_loaded_projections_are_v1s_bytes(pipelines) -> None:
    v1, v2 = pipelines
    for name, (one, two) in _block_pairs(v1, v2):
        _assert_same_bytes(one.attn.norm_q.weight, two.norm_q, f"{name} norm_q")
        _assert_same_bytes(one.attn.norm_k.weight, two.norm_k, f"{name} norm_k")
        if not two.nvfp4:
            _assert_same_bytes(one.attn.qkv_proj.weight, two.qkv_weight, f"{name} qkv")
            _assert_same_bytes(one.attn.to_out[0].weight, two.out_weight, f"{name} out")
            _assert_same_bytes(one.ff.gate_up_proj.weight, two.gate_up_weight, f"{name} gate_up")
            _assert_same_bytes(one.ff.down_proj.weight, two.down_weight, f"{name} down")
            continue
        rows, nbytes = two.hidden, two.qkv_scale_bytes
        for plane, linear in enumerate((one.attn.to_q, one.attn.to_k, one.attn.to_v)):
            packed = {
                "weight": two.qkv_weight[plane * rows : (plane + 1) * rows],
                "weight_scale": two.qkv_weight_scale[plane * nbytes : (plane + 1) * nbytes],
                "input_scale": two.qkv_input_scale[plane : plane + 1],
                "alpha": two.qkv_alpha[plane : plane + 1],
            }
            for field, value in _nvfp4_fields(linear).items():
                _assert_same_bytes(value, packed[field], f"{name} qkv[{plane}] {field}")
        for label, mine, theirs in (
            ("out", two.out, one.attn.to_out[0]),
            ("gate_up", two.gate_up, one.ff.gate_up_proj),
            ("down", two.down, one.ff.down_proj),
        ):
            for field, value in _nvfp4_fields(theirs).items():
                _assert_same_bytes(value, getattr(mine, field), f"{name} {label} {field}")


def test_load_time_decisions_are_v1s(pipelines) -> None:
    v1, v2 = pipelines
    nvfp4 = 0
    for name, (one, two) in _block_pairs(v1, v2):
        assert not one.fused_adaln, f"{name}: V1 runs per-token adaLN on this GPU"
        assert one.prims_ts_fp8 is None and one.sm120_nvfp4 is None, name
        assert one.attn.fuse_qk_norm_rope == (not two.nvfp4), name
        assert (one.attn.prims_ts_qkv is not None) == two.prims_ts, name
        assert one.share_nvfp4_quant == two.share_quant, name
        nvfp4 += two.nvfp4
    assert nvfp4 == 33


def test_nvfp4_blocks_run_the_prims_ts_qkv(pipelines) -> None:
    """Every NVFP4 block whose q, k and v share one activation scale runs the Prims-TS NVFP4
    QKV, as V1 does on this GPU, and shares gate_up's quantize where that scale is gate_up's
    too; the block test then runs the target's Prims-TS custom op."""
    v1, v2 = pipelines
    assert fused_gemm_common.FUSED_GEMMS, "fused_gemm_common.FUSED_GEMMS is off in this process"
    assert prims_ts.device_supported(torch.device("cuda")), "Prims-TS does not target this GPU"
    if not prims_ts.nvfp4_qkv_available():
        pytest.fail(
            "flashinfer.prims_ts.gemm.prepare_fp4_qkv_qknorm_rope is missing: V1 and the target "
            "both run the three-GEMM NVFP4 QKV, so the Prims-TS QKV path is not compared"
        )
    prims_ts_blocks = 0
    for name, (_, two) in _block_pairs(v1, v2):
        if not two.nvfp4:
            continue
        scale = two.qkv_input_scale
        eligible = bool(torch.equal(scale, scale[0:1].expand(3)))
        assert two.prims_ts == eligible, name
        if eligible:
            shared = bool(torch.equal(scale[0:1], two.gate_up.input_scale))
            assert two.share_quant == shared, name
        prims_ts_blocks += two.prims_ts
    assert prims_ts_blocks, "no NVFP4 block of the klein checkpoint runs the Prims-TS QKV"


@contextlib.contextmanager
def _three_gemm_qkv(v1, v2):
    """Both sides' NVFP4 blocks on the three-GEMM NVFP4 QKV: no Prims-TS QKV, no shared
    quantize. V1's q, k and v Linears keep their views of the packed q|k|v buffers, which their
    own forward reads as before."""
    saved = [
        (one, two, one.attn.prims_ts_qkv, one.share_nvfp4_quant, two.prims_ts, two.share_quant)
        for _, (one, two) in _block_pairs(v1, v2)
        if two.nvfp4
    ]
    try:
        for one, two, *_ in saved:
            one.attn.prims_ts_qkv = None
            one.share_nvfp4_quant = False
            two.prims_ts = False
            two.share_quant = False
        yield
    finally:
        for one, two, qkv, one_shares, two_prims_ts, two_shares in saved:
            one.attn.prims_ts_qkv = qkv
            one.share_nvfp4_quant = one_shares
            two.prims_ts = two_prims_ts
            two.share_quant = two_shares


@contextlib.contextmanager
def _stock_gate_up(v2):
    """The target's NVFP4 blocks on gate_up's stock pair (V1's GEMM + swiglu_nvfp4_quantize)."""
    saved = [(two, two.fused_gate_up) for _, two in _target_blocks(v2) if two.nvfp4]
    try:
        for two, _ in saved:
            two.fused_gate_up = False
        yield
    finally:
        for two, fused in saved:
            two.fused_gate_up = fused


@contextlib.contextmanager
def _stock_adaln(v2):
    """The target's NVFP4 blocks on the unfused LayerNorm, modulate and NVFP4 quantize (V1's
    steps) instead of the fused LayerNorm + adaLN modulate + NVFP4 quantize kernel."""
    saved = [(two, two.fused_adaln) for _, two in _target_blocks(v2) if two.nvfp4]
    try:
        for two, _ in saved:
            two.fused_adaln = False
        yield
    finally:
        for two, fused in saved:
            two.fused_adaln = fused


def _target_blocks(v2):
    for stack in _STACKS:
        for index, block in enumerate(_blocks(v2, stack)):
            yield f"{stack}.{index}", block


def _block_inputs(v2, seed: int = 0):
    """One image sample of SIZE x SIZE tokens: x, (cos, sin), the modulation rows, bounds."""
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(seed)
    hidden = v2.transformer.norm_out.linear.weight.shape[1]
    side = SIZE // 16
    tokens = side * side
    cos, sin = v2.transformer.pos_embed(_prepare_image_ids(side, side, device))
    x = torch.randn(1, tokens, hidden, generator=generator, device=device).to(torch.bfloat16)
    mod = tuple(
        _expand_rows(
            (0.1 * torch.randn(1, hidden, generator=generator, device=device)).to(torch.bfloat16),
            [tokens],
        )
        for _ in range(3)
    )
    return x, (cos, sin), mod, ((0, tokens),)


@pytest.mark.parametrize("rope", ["pair", "prebuilt_table"])
@pytest.mark.parametrize("qkv", ["as_loaded", "three_gemm"])
@torch.inference_mode()
def test_every_block_is_bitwise_v1_eager(pipelines, qkv, rope) -> None:
    """``as_loaded``: each side's NVFP4 QKV as loaded (the Prims-TS QKV where it runs).
    ``three_gemm``: both on the three-GEMM fallback, which the target computes from slices of
    its packed q|k|v weights, block scales, activation scales and alphas. ``prebuilt_table``:
    the target's blocks also take the request's Prims-TS RoPE table (``prepare_static_inputs``)
    instead of building it."""
    v1, v2 = pipelines
    device = torch.device("cuda")
    x, (cos, sin), mod, sample_bounds = _block_inputs(v2)
    target_rope = (cos, sin)
    if rope == "prebuilt_table":
        target_rope = (cos, sin, transformer_sm107._static_rope_table(cos, sin))
    qkv_path = _three_gemm_qkv(v1, v2) if qkv == "three_gemm" else contextlib.nullcontext()
    with qkv_path, _stock_gate_up(v2), _stock_adaln(v2), prims_ts.autotune_context(device):
        for name, (one, two) in _block_pairs(v1, v2):
            expected = one(x, (cos, sin), mod, sample_bounds)
            actual = two(x, target_rope, mod, sample_bounds)
            assert actual.dtype == expected.dtype and actual.shape == expected.shape, name
            _assert_same_bytes(expected, actual, f"{name} ({qkv}, {rope})")


# -- the fused gate_up + SwiGLU + NVFP4 quantize kernel ------------------------------------


def test_nvfp4_blocks_prepare_the_fused_gate_up(pipelines) -> None:
    """With CuTe DSL's Rubin kernels, every NVFP4 block runs gate_up fused, on a row-paired
    copy of its stock weight and scales (the stock tensors stay for the fallback)."""
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_RUBIN_AVAILABLE

    _, v2 = pipelines
    if not IS_CUTLASS_DSL_RUBIN_AVAILABLE:
        pytest.fail("IS_CUTLASS_DSL_RUBIN_AVAILABLE is False: the fused gate_up never runs")
    for name, two in _target_blocks(v2):
        if not two.nvfp4:
            assert not hasattr(two, "gate_up_paired_weight"), name
            continue
        assert two.fused_gate_up, name
        weight, scale = gate_up_swiglu_nvfp4.pair_gate_up_rows(
            two.gate_up.weight.detach(), two.gate_up.weight_scale.detach()
        )
        _assert_same_bytes(weight, two.gate_up_paired_weight, f"{name} paired weight")
        _assert_same_bytes(scale, two.gate_up_paired_weight_scale, f"{name} paired scales")


def _pinned_gemm(linear):
    """``linear.gemm`` on the SM107 CuTe DSL NVFP4 runner at the fused kernel's tactic."""
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import CuteDSLNVFP4RubinLinear

    runner = CuteDSLNVFP4RubinLinear(torch.bfloat16)

    def gemm(data, scales):
        operands = [
            data.view(torch.uint8),
            linear.weight.detach(),
            scales.view(torch.uint8).reshape(-1),
            linear.weight_scale.detach(),
            linear.alpha.detach(),
        ]
        return runner.forward(operands, tactic=FUSED_TACTIC)

    return gemm


@torch.inference_mode()
def test_fused_gate_up_blocks_are_bitwise_the_pinned_pair(pipelines, monkeypatch) -> None:
    """Each NVFP4 block with the fused kernel returns the bytes it returns on its stock pair
    with the pair's GEMM pinned to the fused kernel's tactic (both runs share the same gate_up
    input: the fused AdaLN kernel's, the quantize shared with the Prims-TS QKV, or gate_up's
    own)."""
    _, v2 = pipelines
    device = torch.device("cuda")
    x, rope, mod, sample_bounds = _block_inputs(v2, seed=1)
    fused = [(name, two) for name, two in _target_blocks(v2) if two.nvfp4 and two.fused_gate_up]
    assert fused, "no NVFP4 block runs the fused gate_up"
    with prims_ts.autotune_context(device):
        for name, two in fused:
            actual = two(x, rope, mod, sample_bounds)
            with monkeypatch.context() as patch:
                patch.setattr(two, "fused_gate_up", False)
                patch.setattr(two.gate_up, "gemm", _pinned_gemm(two.gate_up))
                expected = two(x, rope, mod, sample_bounds)
            assert actual.dtype == expected.dtype and actual.shape == expected.shape, name
            _assert_same_bytes(expected, actual, f"{name} (fused gate_up)")
    assert gate_up_swiglu_nvfp4._STATE["disabled"] is None, gate_up_swiglu_nvfp4._STATE


# -- the fused LayerNorm + adaLN modulate + NVFP4 quantize kernel --------------------------


def test_nvfp4_blocks_prepare_the_fused_adaln(pipelines) -> None:
    """Every NVFP4 block that shares one quantize between the Prims-TS QKV and gate_up, and
    whose LayerNorm is the identity affine at hidden 3072, runs the fused AdaLN kernel."""
    if not adaln_nvfp4.env_enabled():
        pytest.skip(f"{adaln_nvfp4.ENV_VAR} switches the fused AdaLN kernel off")
    _, v2 = pipelines
    assert adaln_nvfp4._STATE["disabled"] is None, adaln_nvfp4._STATE
    fused = 0
    for name, two in _target_blocks(v2):
        if not two.nvfp4:
            assert not two.fused_adaln, name
            continue
        supported = adaln_nvfp4.block_supported(two.hidden, two.norm)
        assert supported, f"{name}: the block's LayerNorm is not the kernel's"
        assert two.fused_adaln == two.share_quant, name
        fused += two.fused_adaln
    assert fused, "no NVFP4 block of the klein checkpoint runs the fused AdaLN quantize"


@torch.inference_mode()
def test_fused_adaln_blocks_are_the_unfused_block_on_the_op_s_quantize(
    pipelines, monkeypatch
) -> None:
    """Each block with the fused AdaLN kernel calls the op once on its own input rows, shift,
    scale, shared activation scale and LayerNorm eps, and returns the bytes the unfused block
    returns when its shared quantize returns the op's codes and scales: they feed the Prims-TS
    QKV and gate_up GEMMs where that quantize's output did, and nothing reads the BF16
    modulated rows (``x`` only carries the shape)."""
    if not adaln_nvfp4.env_enabled():
        pytest.skip(f"{adaln_nvfp4.ENV_VAR} switches the fused AdaLN kernel off")
    _, v2 = pipelines
    device = torch.device("cuda")
    x, rope, mod, sample_bounds = _block_inputs(v2, seed=3)
    shift, scale, _ = mod
    fused = [(name, two) for name, two in _target_blocks(v2) if two.nvfp4 and two.fused_adaln]
    assert fused, "no NVFP4 block runs the fused AdaLN quantize"
    original = adaln_nvfp4.adaln_nvfp4_quantize
    with prims_ts.autotune_context(device):
        for name, two in fused:
            captured = []

            def spy(*args):
                captured.append(original(*args))
                return captured[-1]

            with monkeypatch.context() as patch:
                patch.setattr(adaln_nvfp4, "adaln_nvfp4_quantize", spy)
                actual = two(x, rope, mod, sample_bounds)
            assert len(captured) == 1, f"{name}: {len(captured)} fused AdaLN calls"
            direct = original(x, scale, shift, two.qkv_input_scale[0:1], two.norm.variance_epsilon)
            for got, want, what in zip(captured[0], direct, ("codes", "scales")):
                _assert_same_bytes(want, got, f"{name} fused AdaLN {what} (block arguments)")
            shared = []

            def shared_quantize(rows):
                shared.append(rows.shape)
                return captured[0]

            with monkeypatch.context() as patch:
                patch.setattr(two, "fused_adaln", False)
                patch.setattr(two, "_quantize_qkv_input", shared_quantize)
                expected = two(x, rope, mod, sample_bounds)
            assert shared == [x.shape], f"{name}: the unfused block did not share one quantize"
            assert actual.dtype == expected.dtype and actual.shape == expected.shape, name
            _assert_same_bytes(expected, actual, f"{name} (fused AdaLN)")
    assert adaln_nvfp4._STATE["disabled"] is None, adaln_nvfp4._STATE


# -- a whole step: the text-mode overlap and the prebuilt RoPE tables ----------------------


@contextlib.contextmanager
def _eager_blocks(pipeline):
    """The transformer's block stacks hold the uncompiled blocks for the duration."""
    saved = []
    for stack in _STACKS:
        blocks = getattr(pipeline.transformer, stack)
        for index, block in enumerate(blocks):
            saved.append((blocks, index, block))
            blocks[index] = getattr(block, "_orig_mod", block)
    try:
        yield
    finally:
        for blocks, index, block in saved:
            blocks[index] = block


def _step_call(v2, text_tokens: int = 80) -> dict:
    """``_denoise``'s transformer call for one SIZE x SIZE text-to-image step."""
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(2)
    model = v2.transformer
    side = SIZE // 16
    channels = model.packed_channels
    latents = torch.randn(side * side, channels["image"], generator=generator, device=device)
    context = torch.randn(text_tokens, channels["text"], generator=generator, device=device)
    sample = {
        "image": (latents.to(torch.bfloat16), _prepare_image_ids(side, side, device)),
        "text": (context.to(torch.bfloat16), _prepare_text_ids(text_tokens, device)),
    }
    inputs = pack([sample], channels).kwargs()
    call = {"layout": inputs["layout"], **model.prepare_static_inputs(**inputs)}
    for name, lengths in inputs["layout"]:
        if any(lengths):
            call[f"x_{name}"] = inputs[f"x_{name}"]
    call["timestep"] = torch.tensor(750.0, device=device) / 1000
    call["target_timestep"] = torch.tensor([0.5], device=device)
    return call


@torch.inference_mode()
def test_step_is_bitwise_without_the_overlap_and_the_prebuilt_tables(pipelines, monkeypatch):
    _, v2 = pipelines
    device = torch.device("cuda")
    model = v2.transformer
    cls = type(model)
    if not transformer_sm107.forks_now(True):
        pytest.skip("TRT-LLM eager stream forks are off in this process: no overlap to compare")
    call = _step_call(v2)
    suffix = "_" + transformer_sm107.ROPE_TABLE_KEY
    assert any(key.endswith(suffix) for key in call), "prepare_static_inputs built no table"
    overlapped = []
    original = cls._overlapped_mode_stream

    def spy(self, *args, **kwargs):
        overlapped.append(True)
        return original(self, *args, **kwargs)

    with _eager_blocks(v2), prims_ts.autotune_context(device):
        with monkeypatch.context() as patch:
            patch.setattr(cls, "_overlapped_mode_stream", spy)
            actual = model(**call)["x_image"]
        assert overlapped, "the text-mode stream did not run on the side stream"
        with monkeypatch.context() as patch:
            patch.setattr(cls, "_text_side_stream", staticmethod(lambda layout, inputs: None))
            serial = {key: value for key, value in call.items() if not key.endswith(suffix)}
            expected = model(**serial)["x_image"]
    torch.cuda.synchronize()
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    _assert_same_bytes(expected, actual, "transformer step (overlap, prebuilt tables)")


# -- Klein Base mode: two packed samples ----------------------------------------------------------


def _two_sample_block_inputs(v2, second: int, seed: int = 1):
    """Two packed image samples (Klein Base's conditional and unconditional rows): SIZE x SIZE
    tokens, then the first ``second`` of them; one modulation row per sample; per-sample
    bounds."""
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(seed)
    hidden = v2.transformer.norm_out.linear.weight.shape[1]
    side = SIZE // 16
    tokens = side * side
    ids = _prepare_image_ids(side, side, device)
    cos, sin = v2.transformer.pos_embed(torch.cat([ids, ids[:second]]))
    lengths = [tokens, second]
    x = torch.randn(1, sum(lengths), hidden, generator=generator, device=device)
    mod = tuple(
        _expand_rows(
            (0.1 * torch.randn(2, hidden, generator=generator, device=device)).to(torch.bfloat16),
            lengths,
        )
        for _ in range(3)
    )
    return x.to(torch.bfloat16), (cos, sin), mod, ((0, tokens), (tokens, tokens + second))


@pytest.mark.parametrize(
    "second", [SIZE * SIZE // 256, SIZE * SIZE // 256 - 64], ids=["equal", "unequal"]
)
@torch.inference_mode()
def test_every_block_is_bitwise_v1_eager_on_two_samples(pipelines, second) -> None:
    """Klein Base mode packs the conditional and unconditional samples into one call: every
    block, on two packed samples with one modulation row each, returns V1's output bitwise
    (each side's QKV as loaded, the target with the request's prebuilt RoPE table). Two samples
    of one length attend as one batched SDPA on both sides (V1's equal-segment path), unequal
    ones per sample. The blocks are the klein checkpoint's: Klein Base mode runs the same block
    classes on its own weights."""
    v1, v2 = pipelines
    device = torch.device("cuda")
    x, (cos, sin), mod, sample_bounds = _two_sample_block_inputs(v2, second)
    target_rope = (cos, sin, transformer_sm107._static_rope_table(cos, sin))
    with _stock_gate_up(v2), _stock_adaln(v2), prims_ts.autotune_context(device):
        for name, (one, two) in _block_pairs(v1, v2):
            expected = one(x, (cos, sin), mod, sample_bounds)
            actual = two(x, target_rope, mod, sample_bounds)
            assert actual.dtype == expected.dtype and actual.shape == expected.shape, name
            _assert_same_bytes(expected, actual, f"{name} (two samples, {sample_bounds})")


# -- Klein Base mode: the whole DiT against V1 without a flow map --------------------------------


@contextlib.contextmanager
def _klein_base_dits(v1, v2):
    """Both DiTs as Klein Base runs them, on the klein checkpoint's weights (Klein Base has
    klein's DiT and precision layout; only the flow map differs): V1's
    ``Flux3Transformer2DModel`` with ``flow_map=False`` (V1 ``Flux3Pipeline``'s DiT) and the
    target's DiT as ``Flux3KleinBaseTransformer`` with its levers (Klein Base mode takes the
    pipeline's levers as they are). Both run their blocks eagerly."""
    one, two = v1.transformer, v2.transformer
    assert type(two) is transformer_sm107.Flux3KleinTransformer
    saved = one.flow_map
    try:
        one.flow_map = False
        two.__class__ = transformer_sm107.Flux3KleinBaseTransformer
        with _eager_blocks(v1), _eager_blocks(v2):
            yield one, two
    finally:
        two.__class__ = transformer_sm107.Flux3KleinTransformer
        one.flow_map = saved


def _base_samples(v2, text_lengths, edit: bool, seed: int = 3) -> list:
    """The packed samples of one guided SIZE x SIZE Klein Base request, as its ``_denoise``
    builds them: one text context per sample (the prompt's, then the negative prompt's), the
    same noise in every sample and, for an edit, the same reference."""
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(seed)
    channels = v2.transformer.packed_channels
    image_key, cond_key, text_key = (
        transformer_sm107.IMAGE,
        transformer_sm107.IMAGE_COND,
        transformer_sm107.TEXT,
    )
    side = SIZE // 16
    latents = torch.randn(side * side, channels[image_key], generator=generator, device=device)
    image = (latents.to(torch.bfloat16), _prepare_image_ids(side, side, device))
    reference = None
    if edit:
        ref_side = side // 2
        tokens = torch.randn(
            ref_side * ref_side, channels[cond_key], generator=generator, device=device
        )
        ids = _prepare_image_ids(ref_side, ref_side, device, l_coord=-1)
        reference = (tokens.to(torch.bfloat16), ids)
    samples = []
    for length in text_lengths:
        context = torch.randn(length, channels[text_key], generator=generator, device=device)
        sample = {
            image_key: image,
            text_key: (context.to(torch.bfloat16), _prepare_text_ids(length, device)),
        }
        if reference is not None:
            sample[cond_key] = reference
        samples.append(sample)
    return samples


@pytest.mark.parametrize("text_lengths", [(80, 80), (160, 80)], ids=["equal", "unequal"])
@pytest.mark.parametrize("edit", [False, True], ids=["t2i", "edit"])
@torch.inference_mode()
def test_klein_base_dit_is_bitwise_v1_without_flow_map(pipelines, edit, text_lengths) -> None:
    """Klein Base mode's DiT (``Flux3KleinBaseTransformer``) against V1's DiT with
    ``flow_map=False`` on two packed samples (prompt, then negative prompt; text windows of
    one length or two), eager, each side's QKV as loaded, the target's gate_up on its stock
    pair and its NVFP4 blocks on the unfused LayerNorm, modulate and quantize:

    * the text and reference streams ``prepare_static_inputs`` computes once per request (at
      timestep 0, one modulation row per sample, no target term) are V1's bitwise;
    * one step's image velocity (the image stream at the step's timestep, the joint blocks on
      the chunks in V1's order, one output-norm row per sample) is V1's bitwise, each side's
      call built as its pipeline builds it (V1 ``_transformer_inputs``, the target's
      ``_base_transformer_inputs``)."""
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.flux3.flux3_klein_nvfp4__sm_107__tp1.pipeline import (  # noqa: E501
        _base_transformer_inputs,
    )

    v1, v2 = pipelines
    device = torch.device("cuda")
    samples = _base_samples(v2, text_lengths, edit)
    timestep = torch.tensor(750.0, device=device) / 1000
    streams = [transformer_sm107.TEXT] + ([transformer_sm107.IMAGE_COND] if edit else [])
    case = f"{'edit' if edit else 't2i'}, text {text_lengths}"
    with (
        _klein_base_dits(v1, v2) as (one, two),
        _stock_gate_up(v2),
        _stock_adaln(v2),
        prims_ts.autotune_context(device),
    ):
        assert one.packed_channels == two.packed_channels
        inputs = pack(samples, two.packed_channels).kwargs()
        # V1 Flux3Pipeline passes the first step's timestep, which only sparse attention reads.
        expected_prepared = one.prepare_static_inputs(**inputs, timestep=timestep)
        actual_prepared = two.prepare_static_inputs(**inputs)
        for name in streams:
            for field in transformer_sm107.STATIC_STREAM_FIELDS:
                key = f"_flux3_{name}_{field}"
                assert key in expected_prepared and key in actual_prepared, key
                _assert_same_bytes(expected_prepared[key], actual_prepared[key], f"{key} ({case})")
        expected_call = _transformer_inputs(inputs, expected_prepared)
        actual_call = _base_transformer_inputs(inputs, actual_prepared)
        for call in (expected_call, actual_call):
            call["timestep"] = timestep
            call["x_image"] = inputs["x_image"]
        expected = one(**expected_call)["x_image"]
        actual = two(**actual_call)["x_image"]
    torch.cuda.synchronize()
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    _assert_same_bytes(expected, actual, f"Klein Base step ({case})")


# -- the default levers: the text encoder against V1's ------------------------------------------

#: Prompts of the first warmup text window (80 tokens), with padding.
_TEXT_PROMPTS = (
    "a red fox in fresh snow, morning light",
    "macro photo of a dew drop on a leaf",
)


@torch.inference_mode()
def test_default_text_encoder_is_bitwise_v1s(pipelines, monkeypatch) -> None:
    """``text_rms_norm`` is a default lever (``levers.DEFAULT``): the target's text encoder runs
    the ``text_rms_norm`` op (the FLUX.3 family op, declared for SM_120 only) in every RMSNorm
    of its language model, and its prompt context is V1's (Transformers' Qwen3-VL RMSNorm,
    eager) bitwise at both warmup text windows: eagerly (warmup was skipped, so no window has a
    graph yet), then replayed from the CUDA graph of each window, captured by the pipeline's
    warmup step (``_capture_text_encoder``). A replayed context held across the next replay of
    its window keeps its bytes (Klein Base encodes the prompt, then the negative prompt)."""
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRMSNorm

    v1, v2 = pipelines
    assert "text_rms_norm" in levers.DEFAULT and "text_rms_norm" in v2.levers
    modules = list(v2.text_encoder.model.language_model.modules())
    assert any(isinstance(module, text_encoder_sm107._TextRMSNorm) for module in modules)
    assert not any(isinstance(module, Qwen3VLTextRMSNorm) for module in modules)
    graphs = v2._text_graphs
    assert graphs is not None

    warmup_prompts = [v2._warmup_prompt(window) for window in WARMUP_TEXT_WINDOWS]
    prompts = [*_TEXT_PROMPTS, *warmup_prompts]
    expected = {prompt: v1._encode_prompt(*v1._tokenize(prompt)) for prompt in prompts}

    def check(prompt: str, how: str) -> None:
        ids, mask = v2._tokenize(prompt)
        assert ids.shape[1] in WARMUP_TEXT_WINDOWS and not bool(mask.all()), prompt
        actual = v2._encode_prompt(ids, mask)
        assert actual.dtype == expected[prompt].dtype, prompt
        assert actual.shape == expected[prompt].shape, prompt
        _assert_same_bytes(expected[prompt], actual, f"{how} context of {prompt!r}")

    for prompt in prompts:
        check(prompt, "eager")

    v2._capture_text_encoder(warmup_prompts)
    for prompt in warmup_prompts:
        # A window warmup kept reports itself captured; one it left eager would not.
        captured, note = graphs.capture(*v2._tokenize(prompt))
        assert captured, note
    eager_calls = []
    encode_prompt = text_encoder_sm107.encode_prompt

    def counted_encode_prompt(*args, **kwargs):
        eager_calls.append(args)
        return encode_prompt(*args, **kwargs)

    monkeypatch.setattr(text_encoder_sm107, "encode_prompt", counted_encode_prompt)
    for prompt in prompts:
        check(prompt, "replayed")
    # Klein Base mode keeps the prompt's context while the negative prompt replays the same
    # window: a replayed context is a copy that the next replay does not overwrite.
    held = v2._encode_prompt(*v2._tokenize(_TEXT_PROMPTS[0]))
    v2._encode_prompt(*v2._tokenize(_TEXT_PROMPTS[1]))
    _assert_same_bytes(
        expected[_TEXT_PROMPTS[0]], held, f"held context of {_TEXT_PROMPTS[0]!r} after a replay"
    )
    assert not eager_calls, "a prompt of a captured window ran the eager encoder"
