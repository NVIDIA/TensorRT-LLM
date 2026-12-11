# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the FLUX.3-klein NVFP4 sm_107 target's fast paths (no GPU, no weights).

* The request's prebuilt Prims-TS RoPE table is bitwise ``fused_gemm_common.rope_table``, and a
  block takes it only when it fits the call (otherwise it builds the table itself).
* The single-sample attention shortcut returns the per-sample path's values; other sample
  bounds take the per-sample path.
* The text-mode overlap declines CPU inputs and layouts without image and trailing text.
* The fused gate_up op's load-time row pairing is a permutation of whole 128-row blocks, for
  the E2M1 rows and the 128x4-swizzled block scales alike.
* The fused kernel's TMA / MMA / scheduler warps are its parent's (a drift guard on the copied
  source), and its kernel signatures extend the parent's.
* The fused LayerNorm + adaLN modulate + NVFP4 quantize op's load-time check (hidden 3072 and
  the identity affine only, off once disabled or with ``TLLM_FLUX3_SM107_FUSED_ADALN=0``), the
  switch's values, its input checks (CPU declined), its modulation row views and its fake's
  sizes (the stock quantize's).
* The routing predicate of the Triton QK-norm + RoPE op, the text encoder graph's replay
  predicate, the lever groups, and the CUDA-graph step-invariant inputs.
* The levers' default (``levers.DEFAULT``: ``text_rms_norm``, lossless) when
  ``TLLM_FLUX3_SM107_LEVERS`` names none, ``none``, explicit lists, the default's bf16-only
  lever on another dtype, and the levers and log line of a pipeline built from the variable.

The kernels themselves are checked on an SM107 GPU by ``flux3_klein_nvfp4__sm_107__tp1/``
``test_flux3_klein_sm107_*.py``.
"""

import ast
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modules.layer_norm import LayerNorm
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.quantization import nvfp4_reference as nv
from tensorrt_llm._torch.visual_gen.modeling_v2.models.flux3.flux3_klein_nvfp4__sm_107__tp1 import (  # noqa: E501
    levers,
    pipeline,
    text_encoder,
    transformer,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.flux3.flux3_klein_nvfp4__sm_107__tp1.ops import (  # noqa: E501
    adaln_nvfp4,
    gate_up_swiglu_nvfp4,
    qk_norm_rope_bf16,
)
from tensorrt_llm._torch.visual_gen.models.flux3 import fused_gemm_common
from tensorrt_llm.quantization.utils.fp4_utils import get_fp4_shape

pytestmark = pytest.mark.cpu_only

_ROOT = Path(__file__).resolve().parents[7]
_TARGET = _ROOT / "tensorrt_llm/_torch/visual_gen/modeling_v2/models/flux3"
_TARGET = _TARGET / "flux3_klein_nvfp4__sm_107__tp1"
_PARENT_KERNEL = _ROOT / "tensorrt_llm/_torch/kernels/rubin/dense_blockscaled_gemm_persistent.py"
_FUSED_KERNEL = _TARGET / "ops/_gate_up_swiglu_nvfp4_kernel.py"


def _cos_sin(rows: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    cos = torch.randn(1, rows, 1, 128, generator=g)
    sin = torch.randn(1, rows, 1, 128, generator=g)
    return cos, sin


# -- the prebuilt RoPE table ----------------------------------------------------------------


@pytest.mark.parametrize("rows", [1, 80, 1024, 4176])
def test_static_rope_table_is_rope_table(rows) -> None:
    cos, sin = _cos_sin(rows, seed=rows)
    table = transformer._static_rope_table(cos, sin)
    expected = fused_gemm_common.rope_table(torch.empty(1, rows, 128), cos, sin)
    assert table.dtype == torch.float32 and table.shape == (rows, 128)
    assert table.is_contiguous()
    assert torch.equal(table, expected)


def test_hoisted_rope_table_takes_only_a_fitting_table() -> None:
    rows = 96
    x = torch.zeros(1, rows, 256, dtype=torch.bfloat16)
    cos, sin = _cos_sin(rows, seed=1)
    table = transformer._static_rope_table(cos, sin)
    assert transformer._hoisted_rope_table(x, (cos, sin, table)) is table
    declined = {
        "no table": (cos, sin),
        "not a tensor": (cos, sin, None),
        "bf16": (cos, sin, table.to(torch.bfloat16)),
        "rows": (cos, sin, table[:-1]),
        "width": (cos, sin, torch.zeros(rows, 64)),
        "3D": (cos, sin, table.unsqueeze(0)),
        "strided": (cos, sin, torch.zeros(128, rows).t()),
    }
    for what, rotary_emb in declined.items():
        assert transformer._hoisted_rope_table(x, rotary_emb) is None, what


def test_rotary_emb_passes_the_table_when_prepared() -> None:
    cos, sin = _cos_sin(8, seed=2)
    table = transformer._static_rope_table(cos, sin)
    prefix = "_flux3_joint_"
    inputs = {prefix + "cos": cos, prefix + "sin": sin}
    assert transformer._rotary_emb(inputs, prefix) == (cos, sin)
    inputs[prefix + transformer.ROPE_TABLE_KEY] = table
    emb = transformer._rotary_emb(inputs, prefix)
    assert len(emb) == 3 and emb[2] is table


# -- the single-sample attention shortcut ---------------------------------------------------


def _bf16_block(hidden: int = 256, heads: int = 2) -> transformer._Block:
    return transformer._Block(hidden, heads, 2 * hidden, 1e-6, nvfp4=False)


def _per_sample(block, q, k, v, sample_bounds):
    """``_attend_projected``'s per-sample path, spelled out."""
    output = torch.zeros_like(q)
    for start, end in sample_bounds:
        if end > start:
            output[:, start:end] = block._sdpa(q[:, start:end], k[:, start:end], v[:, start:end])
    return output


@pytest.mark.parametrize(
    "sample_bounds",
    [((0, 48),), ((0, 20), (20, 48)), ((0, 47),), ((0, 48), (48, 48)), ((0, 0), (0, 48))],
    ids=["one-sample", "two-samples", "short-sample", "trailing-empty", "leading-empty"],
)
def test_attend_projected_is_the_per_sample_path(sample_bounds) -> None:
    block = _bf16_block()
    g = torch.Generator().manual_seed(5)
    q, k, v = (torch.randn(1, 48, 256, generator=g) for _ in range(3))
    actual = block._attend_projected(q, k, v, sample_bounds)
    expected = _per_sample(block, q, k, v, sample_bounds)
    assert actual.shape == expected.shape == q.shape and actual.dtype == q.dtype
    assert torch.equal(actual, expected)


# -- the text-mode overlap ------------------------------------------------------------------


class _CudaLooking(torch.Tensor):
    """A CPU tensor that reports ``is_cuda``, so a decline can only come from the layout."""

    @property
    def is_cuda(self) -> bool:
        return True


@pytest.mark.parametrize(
    "layout",
    [
        (("image", (64,)), ("text", (80,))),
        (("image", (64,)), ("image_cond", (24,)), ("text", (80,))),
    ],
    ids=["t2i", "edit"],
)
def test_text_side_stream_declines_cpu_inputs(layout) -> None:
    inputs = {"x_text": torch.zeros(80, 64, dtype=torch.bfloat16)}
    assert transformer.Flux3KleinTransformer._text_side_stream(layout, inputs) is None


@pytest.mark.parametrize(
    "layout",
    [
        (("text", (80,)),),
        (("image", (64,)),),
        (("image", (64,)), ("text", (0,))),
    ],
    ids=["text-only", "image-only", "empty-text"],
)
def test_text_side_stream_declines_other_layouts(layout) -> None:
    tokens = torch.zeros(80, 64, dtype=torch.bfloat16).as_subclass(_CudaLooking)
    assert tokens.is_cuda
    inputs = {"x_text": tokens}
    assert transformer.Flux3KleinTransformer._text_side_stream(layout, inputs) is None


# -- the fused gate_up op: load-time pairing -------------------------------------------------


def _gate_up_operands(n: int, k: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    weight = torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.uint8)
    linear_sf = torch.randint(0, 256, (n, k // nv.SF_VEC), generator=g, dtype=torch.uint8)
    return weight, linear_sf, nv.swizzle_sf(linear_sf)


@pytest.mark.parametrize("n,k", [(512, 512), (1024, 768), (18432, 3072)])
def test_pair_gate_up_rows_permutes_128_row_blocks(n, k) -> None:
    weight, linear_sf, weight_scale = _gate_up_operands(n, k, seed=n + k)
    stock = weight.clone(), weight_scale.clone()
    paired, paired_scale = gate_up_swiglu_nvfp4.pair_gate_up_rows(weight, weight_scale)
    assert paired.shape == weight.shape and paired.dtype == torch.uint8 and paired.is_contiguous()
    assert paired_scale.shape == weight_scale.shape and paired_scale.is_contiguous()
    # The stock tensors are left as they are (the op's fallback reads them).
    assert torch.equal(weight, stock[0]) and torch.equal(weight_scale, stock[1])
    half = n // 2
    order = []
    for j in range(half // 128):
        order += list(range(j * 128, (j + 1) * 128))  # gate block j
        order += list(range(half + j * 128, half + (j + 1) * 128))  # up block j
    order = torch.tensor(order)
    assert torch.equal(paired, weight[order])
    assert torch.equal(nv.unswizzle_sf(paired_scale, n, k // nv.SF_VEC), linear_sf[order])


def test_pair_gate_up_rows_refuses_unpaired_blocks() -> None:
    weight, _, weight_scale = _gate_up_operands(384, 512, seed=3)
    with pytest.raises(ValueError, match="does not pair"):
        gate_up_swiglu_nvfp4.pair_gate_up_rows(weight, weight_scale)


def test_fused_gate_up_declines_cpu_weights() -> None:
    weight, _, weight_scale = _gate_up_operands(512, 512, seed=4)
    assert not gate_up_swiglu_nvfp4.block_supported(weight, weight_scale)


# -- the fused kernel: drift guard on the copied warps ---------------------------------------


def _methods(path: Path, cls: str) -> dict:
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.ClassDef) and node.name == cls:
            return {item.name: item for item in node.body if isinstance(item, ast.FunctionDef)}
    raise AssertionError(f"{cls} not found in {path}")


def _source(path: Path, function: ast.FunctionDef) -> list:
    return path.read_text().splitlines()[function.lineno - 1 : function.end_lineno]


def _copied_regions(lines: list) -> tuple:
    """Code lines (stripped, comments and blank lines dropped) before the epilogue warps and from
    the scheduler warp on: the parts the fused kernel copies verbatim (but for the deviations in
    ``_FUSED_LINE_AS_PARENT``)."""
    norm = [line.strip() for line in lines]
    start = next(i for i, line in enumerate(norm) if line.startswith("alpha_value = alpha[0]"))
    epilogue = next(i for i, line in enumerate(norm) if line.startswith("# Specialized epilogue"))
    scheduler = next(i for i, line in enumerate(norm) if line.startswith("# Specialized scheduler"))

    def code(segment):
        return [line for line in segment if line and not line.startswith("#")]

    return code(norm[start:epilogue]), code(norm[scheduler:])


#: The copied warps' one documented deviation, as fused line -> the parent's line it stands for
#: (applied to the fused side before comparing; any other difference still fails). The fused
#: epilogue never reads the C staging buffer (it writes the codes straight to global memory), so
#: the fused kernel names that unused handle ``_sC`` (ruff F841) where the parent has ``sC``. The
#: call is the parent's; the rename changes neither the shared-memory layout nor the traced
#: program.
_C_SMEM = "storage.sC.get_tensor(c_smem_layout_staged.outer, swizzle=c_smem_layout_staged.inner)"
_FUSED_LINE_AS_PARENT = {f"_sC = {_C_SMEM}": f"sC = {_C_SMEM}"}


def test_fused_kernel_copies_the_parent_warps_verbatim() -> None:
    parent = _methods(_PARENT_KERNEL, "Sm107BlockScaledPersistentDenseGemmKernel")
    fused = _methods(_FUSED_KERNEL, "Sm107GateUpSwigluNvfp4Kernel")
    # The parent's __call__ (TMA atoms, tiled MMA, scheduler, shared storage) runs unchanged.
    assert "__call__" not in fused and "__init__" not in fused
    expected = _copied_regions(_source(_PARENT_KERNEL, parent["kernel_impl"]))
    actual = _copied_regions(_source(_FUSED_KERNEL, fused["swiglu_nvfp4_kernel_impl"]))
    # Each documented deviation is in the copied warps exactly once (none is stale).
    copied = [line for region in actual for line in region]
    for line in _FUSED_LINE_AS_PARENT:
        assert copied.count(line) == 1, f"documented deviation not found once: {line!r}"
    actual = tuple([_FUSED_LINE_AS_PARENT.get(line, line) for line in region] for region in actual)
    for name, want, got in zip(("mainloop warps", "scheduler warp"), expected, actual):
        assert want, f"{name}: no parent code found"
        assert got == want, f"{name} differ from the parent's kernel_impl"
    # The fused kernels take the parent's arguments, then the codes, scales and gs operands.
    for parent_name, fused_name in (
        ("kernel", "kernel_swiglu_nvfp4_gateup"),
        ("kernel_impl", "swiglu_nvfp4_kernel_impl"),
    ):
        want = [arg.arg for arg in parent[parent_name].args.args]
        got = [arg.arg for arg in fused[fused_name].args.args]
        assert got == want + ["mCodes", "mSF", "gs"], fused_name


# -- the fused kernel: the tactic the sm_107 GPU tests pin -----------------------------------

_FUSED_OP = _TARGET / "ops/gate_up_swiglu_nvfp4.py"
_GPU_TESTS = Path(__file__).resolve().parent / "flux3_klein_nvfp4__sm_107__tp1"


def _module_tuple(path: Path, name: str) -> tuple:
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and [ast.unparse(t) for t in node.targets] == [name]:
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found in {path}")


def _fused_kernel_call() -> ast.Call:
    for node in ast.walk(ast.parse(_FUSED_OP.read_text())):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "Sm107GateUpSwigluNvfp4Kernel"
        ):
            return node
    raise AssertionError(f"Sm107GateUpSwigluNvfp4Kernel(...) not found in {_FUSED_OP}")


@pytest.mark.parametrize(
    "test_file,name",
    [
        ("test_flux3_klein_sm107_gate_up_swiglu_nvfp4.py", "TACTIC"),
        ("test_flux3_klein_sm107_v1_parity.py", "FUSED_TACTIC"),
    ],
)
def test_gpu_tests_pin_the_fused_kernels_tactic(test_file, name) -> None:
    """The stock-runner tactic the sm_107 GPU tests (post-merge only) pin for their bitwise
    comparisons is the one the fused kernel runs: the op's tile constants, and the literals its
    ``_compiled_kernel`` passes (no TMA prefetch, CLC dynamic scheduler, raster m, split_k 1)."""
    tactic = _module_tuple(_GPU_TESTS / test_file, name)
    assert tactic[0] == "base"
    assert tactic[1:4] == (
        gate_up_swiglu_nvfp4._MMA_TILER,
        gate_up_swiglu_nvfp4._MMA_INST_SHAPE,
        gate_up_swiglu_nvfp4._CLUSTER_SHAPE_MN,
    )
    swap_ab, prefetch, scheduler, raster, split_k = tactic[4:]
    call = _fused_kernel_call()
    keywords = {keyword.arg: keyword.value for keyword in call.keywords}
    assert swap_ab is False  # the fused kernel has no swapped-operand variant
    assert prefetch is False and ast.literal_eval(call.args[4]) == 0
    assert scheduler == "clc_dynamic"
    assert ast.unparse(keywords["scheduler_type"]).endswith(".ClcDynamicPersistentTileScheduler")
    assert ast.literal_eval(keywords["raster_order"]) == raster
    assert ast.literal_eval(keywords["split_k"]) == split_k


# -- the fused LayerNorm + adaLN modulate + NVFP4 quantize op --------------------------------


def _layer_norm(hidden: int = 3072, **kwargs) -> LayerNorm:
    return LayerNorm(hidden_size=hidden, eps=1e-6, dtype=torch.bfloat16, **kwargs)


def test_adaln_block_supported_takes_the_identity_layer_norm_only(monkeypatch) -> None:
    monkeypatch.delenv(adaln_nvfp4.ENV_VAR, raising=False)
    monkeypatch.setitem(adaln_nvfp4._STATE, "disabled", None)
    # The blocks' LayerNorm (ones / zeros buffers), and affine parameters at the identity.
    assert adaln_nvfp4.block_supported(3072, _layer_norm(has_weights=False, has_bias=False))
    assert adaln_nvfp4.block_supported(3072, _layer_norm())
    weight, bias = _layer_norm(), _layer_norm()
    with torch.no_grad():
        weight.weight[7] = 2.0
        bias.bias[7] = 0.5
    declined = {
        "weight": (3072, weight),
        "bias": (3072, bias),
        "hidden 2048": (2048, _layer_norm(2048, has_weights=False, has_bias=False)),
        "block hidden 2048": (2048, _layer_norm(has_weights=False, has_bias=False)),
        "no affine tensors": (3072, torch.nn.Identity()),
    }
    for what, (hidden, norm) in declined.items():
        assert not adaln_nvfp4.block_supported(hidden, norm), what
    # Disabled before the model loads: every block keeps the unfused steps.
    monkeypatch.setitem(adaln_nvfp4._STATE, "disabled", "set by the test")
    assert not adaln_nvfp4.block_supported(3072, _layer_norm(has_weights=False, has_bias=False))


def test_adaln_env_switch(monkeypatch) -> None:
    """``TLLM_FLUX3_SM107_FUSED_ADALN``: unset / 1 / on / true take the kernel, 0 / off / false
    keep every block unfused (bitwise V1), anything else fails at load."""
    monkeypatch.setitem(adaln_nvfp4._STATE, "disabled", None)
    monkeypatch.setitem(adaln_nvfp4._STATE, "env_off_logged", False)
    norm = _layer_norm(has_weights=False, has_bias=False)
    monkeypatch.delenv(adaln_nvfp4.ENV_VAR, raising=False)
    assert adaln_nvfp4.env_enabled() and adaln_nvfp4.block_supported(3072, norm)
    for value in ("", "1", "on", " TRUE "):
        monkeypatch.setenv(adaln_nvfp4.ENV_VAR, value)
        assert adaln_nvfp4.env_enabled(), value
        assert adaln_nvfp4.block_supported(3072, norm), value
    for value in ("0", "off", "False"):
        monkeypatch.setenv(adaln_nvfp4.ENV_VAR, value)
        assert not adaln_nvfp4.env_enabled(), value
        assert not adaln_nvfp4.block_supported(3072, norm), value
    for value in ("2", "yes", "unfused"):
        monkeypatch.setenv(adaln_nvfp4.ENV_VAR, value)
        with pytest.raises(ValueError, match=adaln_nvfp4.ENV_VAR):
            adaln_nvfp4.block_supported(3072, norm)


def test_adaln_declines_cpu_inputs() -> None:
    x = torch.zeros(1, 8, 3072, dtype=torch.bfloat16)
    row = torch.zeros(1, 1, 3072, dtype=torch.bfloat16)
    assert not adaln_nvfp4.can_run(x, row, row)
    assert not adaln_nvfp4._kernel_ok(x, row, row, torch.ones(1))


def test_adaln_modulation_rows_broadcast_with_a_unit_column_stride() -> None:
    d = 3072
    x = torch.zeros(1, 6, d, dtype=torch.bfloat16)
    g = torch.Generator().manual_seed(6)
    per_token = torch.randn(1, 6, d, generator=g).to(torch.bfloat16)
    row = torch.randn(1, 1, d, generator=g).to(torch.bfloat16)
    strided = torch.randn(1, 6, 2 * d, generator=g).to(torch.bfloat16)[..., ::2]
    for what, t in (("per-token", per_token), ("row", row), ("column-strided", strided)):
        assert adaln_nvfp4._broadcasts_to(t, x), what
        rows = adaln_nvfp4._rows(t, x, 6, d)
        assert rows.shape == (6, d) and rows.stride(1) == 1, what
        assert torch.equal(rows, t.expand(x.shape).reshape(6, d)), what
    # Views where possible: the per-token rows as they are, one row with a stride-0 row axis.
    assert adaln_nvfp4._rows(per_token, x, 6, d).data_ptr() == per_token.data_ptr()
    assert adaln_nvfp4._rows(row, x, 6, d).stride(0) == 0
    for what, t in (
        ("rank", torch.zeros(6, d)),
        ("rows", torch.zeros(1, 2, d)),
        ("hidden", torch.zeros(1, 6, 2048)),
    ):
        assert not adaln_nvfp4._broadcasts_to(t, x), what


@pytest.mark.parametrize("rows", [16464, 16384, 4176, 4096, 129, 1, 0])
def test_adaln_fake_has_the_stock_quantize_sizes(rows) -> None:
    x = torch.empty(1, rows, 3072, dtype=torch.bfloat16, device="meta")
    row = torch.empty(1, 1, 3072, dtype=torch.bfloat16, device="meta")
    gs = torch.empty(1, dtype=torch.float32, device="meta")
    codes, scales = adaln_nvfp4._adaln_nvfp4_quantize_fake(x, row, row, gs, 1e-6)
    codes_shape, scales_numel = get_fp4_shape([rows, 3072], nv.SF_VEC, True)
    assert codes.dtype == scales.dtype == torch.uint8
    assert list(codes.shape) == codes_shape and codes.shape == (rows, 1536)
    assert scales.dim() == 1 and scales.numel() == scales_numel == (rows + 127) // 128 * 128 * 192


# -- small predicates -----------------------------------------------------------------------


def test_qk_norm_rope_routes_on_head_dim_and_eps_only() -> None:
    assert qk_norm_rope_bf16.can_route(128, 1e-6)
    assert qk_norm_rope_bf16.can_route(128, 1)
    for head_dim, eps in ((64, 1e-6), (128, 0.0), (128, -1e-6), (128, math.nan), (128, True)):
        assert not qk_norm_rope_bf16.can_route(head_dim, eps), (head_dim, eps)
    assert not qk_norm_rope_bf16.can_route(128, torch.tensor(1e-6))


def test_text_encoder_graph_replays_padded_prompts_of_its_window() -> None:
    ids = torch.zeros(1, 64, dtype=torch.int64)
    mask = torch.ones(1, 64, dtype=torch.int64)
    mask[:, 40:] = 0
    entry = (None, ids.clone(), mask.clone(), None)
    assert text_encoder._replays(entry, ids, mask)
    # A prompt that fills its window runs eagerly (eager Transformers drops the mask).
    assert not text_encoder._replays(entry, ids, torch.ones_like(mask))
    assert not text_encoder._replays(entry, ids[:, :32], mask[:, :32])
    assert not text_encoder._replays(entry, ids.to(torch.int32), mask)


def test_lever_groups() -> None:
    assert levers.KNOWN == frozenset(levers.LOSSLESS)
    assert levers.parse("lossless") == frozenset(levers.LOSSLESS)
    assert levers.parse(" edit_cuda_graph, copy_removals ,") == frozenset(
        {"edit_cuda_graph", "copy_removals"}
    )
    with pytest.raises(ValueError, match="unknown lever"):
        levers.parse("lossless,fp8_everything")


# -- the default levers -------------------------------------------------------------------------


def test_default_levers_are_lossless() -> None:
    assert levers.DEFAULT == ("text_rms_norm",)
    assert set(levers.DEFAULT) <= set(levers.LOSSLESS)
    assert levers.GROUPS["default"] == levers.DEFAULT
    assert levers.BF16_ONLY == frozenset({"text_rms_norm"})


@pytest.mark.parametrize("value", [None, "", "   ", ",", " , ,"])
def test_a_value_naming_no_lever_takes_the_default(value) -> None:
    assert levers.parse(value) == frozenset(levers.DEFAULT)


def test_named_levers_replace_the_default() -> None:
    assert levers.parse("default") == frozenset(levers.DEFAULT)
    assert levers.parse("copy_removals") == frozenset({"copy_removals"})
    assert levers.parse("default,graph_copy_skip") == frozenset(
        {"text_rms_norm", "graph_copy_skip"}
    )


def test_none_turns_every_lever_off() -> None:
    assert levers.parse("none") == levers.parse(" none ,") == frozenset()
    for value in ("none,text_rms_norm", "default,none", "none,lossless"):
        with pytest.raises(ValueError, match="turns every lever off"):
            levers.parse(value)
    with pytest.raises(ValueError, match="unknown lever 'None'"):
        levers.parse("None")


@pytest.mark.parametrize(
    "value,bf16,expected,source",
    [
        (None, True, {"text_rms_norm"}, "default"),
        ("", True, {"text_rms_norm"}, "default"),
        (
            None,
            False,
            set(),
            "default; text_rms_norm not taken: the pipeline dtype is not bfloat16",
        ),
        ("none", True, set(), f"{levers.ENV_VAR}=none"),
        ("none", False, set(), f"{levers.ENV_VAR}=none"),
        # Named explicitly, a bf16-only lever stays (text_encoder.load then raises).
        ("text_rms_norm", False, {"text_rms_norm"}, f"{levers.ENV_VAR}=text_rms_norm"),
        (" lossless ", True, set(levers.LOSSLESS), f"{levers.ENV_VAR}=lossless"),
        (
            " default, graph_copy_skip ,",
            False,
            {"text_rms_norm", "graph_copy_skip"},
            f"{levers.ENV_VAR}=default,graph_copy_skip",
        ),
    ],
)
def test_resolve_takes_the_default_unless_the_variable_names_levers(
    value, bf16, expected, source
) -> None:
    assert levers.resolve(value, bf16=bf16) == (frozenset(expected), source)


def test_an_explicit_text_rms_norm_still_refuses_another_dtype() -> None:
    # Raised before anything loads.
    with pytest.raises(ValueError, match="takes a bf16 text encoder"):
        text_encoder.load(
            "unused", torch.float16, torch.device("cpu"), levers.parse("text_rms_norm")
        )


@pytest.mark.parametrize(
    "value,dtype,expected,source",
    [
        (None, torch.bfloat16, {"text_rms_norm"}, "default"),
        (
            None,
            torch.float16,
            set(),
            "default; text_rms_norm not taken: the pipeline dtype is not bfloat16",
        ),
        ("none", torch.bfloat16, set(), "TLLM_FLUX3_SM107_LEVERS=none"),
        ("lossless", torch.bfloat16, set(levers.LOSSLESS), "TLLM_FLUX3_SM107_LEVERS=lossless"),
    ],
)
def test_pipeline_takes_its_levers_before_building_the_transformer(
    value, dtype, expected, source, monkeypatch
) -> None:
    """The pipeline resolves its levers from the variable and its dtype before
    ``BasePipeline.__init__`` (which builds the transformer with them), and logs them with
    their source."""
    seen = {}

    def base_init(self, pipeline_config) -> None:
        seen["levers"] = self.levers
        self._device = torch.device("cpu")

    if value is None:
        monkeypatch.delenv(levers.ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(levers.ENV_VAR, value)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (10, 7))
    monkeypatch.setattr(pipeline.BasePipeline, "__init__", base_init)
    monkeypatch.setattr(pipeline, "check_vae_mode", lambda mode, device: None)
    infos = []
    monkeypatch.setattr(pipeline.logger, "info", lambda message: infos.append(message))
    config = SimpleNamespace(torch_dtype=dtype, extra_attrs={})
    target = pipeline.Flux3KleinNvfp4Sm107Tp1Pipeline(config)
    assert target.levers == seen["levers"] == frozenset(expected)
    names = ", ".join(sorted(expected)) or "none"
    assert infos == [f"FLUX.3 sm_107 target levers: {names} ({source})"]


def test_graph_copy_skip_covers_the_prebuilt_rope_tables() -> None:
    assert transformer.ROPE_TABLE_KEY == "ropetab"
    assert {"_flux3_image_ropetab", "_flux3_text_ropetab", "_flux3_joint_ropetab"} <= (
        pipeline._GRAPH_REUSABLE_INPUTS
    )
    for stream in (transformer.IMAGE, transformer.IMAGE_COND, transformer.TEXT, "joint"):
        for table in ("cos", "sin", transformer.ROPE_TABLE_KEY):
            assert f"_flux3_{stream}_{table}" in pipeline._GRAPH_REUSABLE_INPUTS
