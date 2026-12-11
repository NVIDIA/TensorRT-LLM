# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the cublas_mm catalog entry."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm as op

__extra_import_path__ = [".."]
from _cells import certified_cells  # noqa: E402 — needs the path declared above
from _validating import (  # noqa: E402 — needs the path declared above
    ULP,
    assert_within_ulp,
    validating,
)

assert torch.cuda.is_available(), "cublas_mm requires a CUDA device"


def _compare(out: torch.Tensor, ref: torch.Tensor) -> None:
    """One GEMM's worth of accumulation-order difference.

    Kernel and reference consume bit-identical operands and differ only in
    the order cuBLAS and torch sum over K. Over random operands a few
    outputs land near zero, where that reordering shows up as a relative
    difference of 10 on an absolute difference of 1.5e-4 -- which is what
    torch's default band rejects, and what no bf16 result could represent
    anyway: one ulp at these rows' scale is about 6e-1.

    So: 4 ulp element-wise against the row scale, 2 ulp of relative RMS.
    Measured worst case across this entry's cells is 1.5e-4 absolute, or
    roughly 3e-4 ulp -- four orders of margin, and a band that a genuinely
    wrong product would miss by orders rather than squeak past.
    """
    # Scored in bf16 ulp even when the output is fp32: every cell's
    # operands are bf16, so the fp32 out_dtype the router asks for is a
    # wider container for a bf16-limited product, not a more precise one.
    # Against fp32's own ulp the same 2.4e-6 difference reads as 5x over.
    assert_within_ulp(out, ref, element_ulp=4.0, rms_ulp=2.0, ulp=ULP[torch.bfloat16])


def _build(spec, seed):
    """Materialize one cell.

    `mat_b` is built as [N, K] and transposed, because that is the one thing a
    spec cannot say: the op reads it column-major, and a stored weight's `.t()`
    already is that, which is why no transpose kernel runs in a target. With
    `rows`, the weight is `[rows, K]` and `mat_b` the first N columns of its
    `.t()` (column stride still K); rows from `live` on are zero.
    """
    g = torch.Generator(device="cuda").manual_seed(seed)
    m, k, n, dt = spec["m"], spec["k"], spec["n"], spec["dtype"]
    mat_a = torch.randn(m, k, generator=g, device="cuda").to(dt)
    w = torch.randn(spec.get("rows", n), k, generator=g, device="cuda").to(dt)
    if "live" in spec:
        w[spec["live"] :] = 0
    mat_b = w.t()[:, :n]
    out_dtype = spec["out_dtype"]
    bias = None
    if spec["bias"]:
        bias = torch.randn(n, generator=g, device="cuda").to(out_dtype or dt)
    return mat_a, mat_b, bias, out_dtype


# The shapes each shipped target calls this entry with, by target directory
# under `models/`. The entry's own `CELLS` are the op's whoever calls it.
def _ultra_bf16_dep_cells(layout: str) -> tuple[Cell, ...]:
    """Nemotron-3 Ultra BF16 under attention DP (dep16, dep32): every dense projection unsharded,
    at one row, the decode CUDA-graph ceiling of 32 rows a rank and a 4096-token prefill step."""
    return tuple(
        Cell(
            why=f"nemotron_h BF16 {layout} {what}, T={m}",
            spec=dict(m=m, k=k, n=n, dtype=torch.bfloat16, bias=False, out_dtype=out_dtype),
        )
        for what, k, n, out_dtype in (
            ("mamba in_proj: 8192 -> 2 x 16384 + 2 x 1024 + 256", 8192, 35072, None),
            ("mamba out_proj: 16384 -> 8192", 16384, 8192, None),
            ("qkv: 8192 -> (64 + 2 + 2) x 128", 8192, 8704, None),
            ("o_proj: 8192 -> 8192", 8192, 8192, None),
            ("shared up: 8192 -> 10240", 8192, 10240, None),
            ("shared down: 10240 -> 8192", 10240, 8192, None),
            ("fc1_latent: 8192 -> 2048", 8192, 2048, None),
            ("fc2_latent: 2048 -> 8192", 2048, 8192, None),
            ("router: bf16 in, fp32 logits over 512 experts", 8192, 512, torch.float32),
        )
        for m in (1, 32, 4096)
    )


TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "deepseek_v3/r1_0528_nvfp4__sm_10x__default": (
        Cell(
            why="deepseek q_a, no bias: hidden 7168 -> q_lora 1536",
            spec=dict(m=16, k=7168, n=1536, dtype=torch.bfloat16, bias=False, out_dtype=None),
        ),
        Cell(
            why="deepseek router: bf16 in, fp32 logits out, 256 experts",
            spec=dict(
                m=16, k=7168, n=256, dtype=torch.bfloat16, bias=False, out_dtype=torch.float32
            ),
        ),
        Cell(
            why="deepseek default q_b at attention TP4: q_lora 1536 -> 32 heads x 192",
            spec=dict(m=16, k=1536, n=6144, dtype=torch.bfloat16, bias=False, out_dtype=None),
        ),
        Cell(
            why="deepseek default kv_b at attention TP8: kv_lora 512 -> 16 heads x 256",
            spec=dict(m=64, k=512, n=4096, dtype=torch.bfloat16, bias=False, out_dtype=None),
        ),
        Cell(
            why="deepseek default o_proj at attention TP8: 16 heads x 128 -> hidden 7168",
            spec=dict(m=16, k=2048, n=7168, dtype=torch.bfloat16, bias=False, out_dtype=None),
        ),
        # The MTP layer's own GEMMs. Its eh_proj is replicated on every rank; its
        # shared expert is bf16 (the NVFP4 export skips layer 61), so it runs
        # through cublas_mm rather than nvfp4_gemm, split over attention TP like
        # the trunk's.
        Cell(
            why="deepseek MTP eh_proj: [enorm(e) | hnorm(h)] 2 x 7168 -> hidden 7168",
            spec=dict(m=16, k=14336, n=7168, dtype=torch.bfloat16, bias=False, out_dtype=None),
        ),
        Cell(
            why="deepseek MTP shared expert gate_up, whole under attention DP: 7168 -> 2 x 2048",
            spec=dict(m=16, k=7168, n=4096, dtype=torch.bfloat16, bias=False, out_dtype=None),
        ),
        Cell(
            why="deepseek MTP shared expert gate_up at attention TP8: 7168 -> 2 x 256",
            spec=dict(m=16, k=7168, n=512, dtype=torch.bfloat16, bias=False, out_dtype=None),
        ),
        Cell(
            why="deepseek MTP shared expert down at attention TP8: 256 -> hidden 7168",
            spec=dict(m=16, k=256, n=7168, dtype=torch.bfloat16, bias=False, out_dtype=None),
        ),
    ),
    "gpt_oss/gpt_oss_120b__sm_10x__default": (
        Cell(
            why="gpt-oss qkv with fused bias: hidden 2880 -> (64 + 8 + 8) * 64",
            spec=dict(m=16, k=2880, n=5120, dtype=torch.bfloat16, bias=True, out_dtype=None),
        ),
    ),
    "qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default": (
        Cell(
            why="qwen fp8 attn in-proj tp2 7424 wide, the largest captured decode batch 128",
            spec=dict(m=128, k=2560, n=7424, dtype=torch.bfloat16, bias=False, out_dtype=None),
        ),
        Cell(
            why="qwen fp8 o_proj / GDN out_proj tp1, K 6144 -> hidden 2560, 128 rows",
            spec=dict(m=128, k=6144, n=2560, dtype=torch.bfloat16, bias=False, out_dtype=None),
        ),
        Cell(
            why="qwen fp8 GDN in_proj tp4 4120 wide, MTP-7 verify of 128 requests: 1024 rows",
            spec=dict(m=1024, k=2560, n=4120, dtype=torch.bfloat16, bias=False, out_dtype=None),
        ),
        Cell(
            why="qwen fp8 attn in-proj tp2 7424 wide, a max_num_tokens prefill chunk: 8192 rows",
            spec=dict(m=8192, k=2560, n=7424, dtype=torch.bfloat16, bias=False, out_dtype=None),
        ),
        Cell(
            why="qwen fp8 draft fc_h over 4 streams of an 8192-row chunk: 32768 rows",
            spec=dict(m=32768, k=2560, n=2560, dtype=torch.bfloat16, bias=False, out_dtype=None),
        ),
        Cell(
            why="qwen fp8 HC first fp32 logits: 352 columns of a padded [384, 10240] weight",
            spec=dict(
                m=128,
                k=10240,
                n=352,
                dtype=torch.bfloat16,
                bias=False,
                out_dtype=torch.float32,
                rows=384,
                live=324,
            ),
        ),
        Cell(
            why="qwen fp8 vision qkv 1152 -> 3456 with bias, 5580 patches",
            spec=dict(m=5580, k=1152, n=3456, dtype=torch.bfloat16, bias=True, out_dtype=None),
        ),
    ),
    "mistral_large4/mistral_large_4_nvfp4__sm_103__tep": (
        Cell(
            why="ML4 router: bf16 in, fp32 logits out, 128 experts",
            spec=dict(
                m=16, k=6144, n=128, dtype=torch.bfloat16, bias=False, out_dtype=torch.float32
            ),
        ),
        Cell(
            why="ML4 wkv_a: hidden 6144 -> kv_lora 512 + rope 64",
            spec=dict(m=16, k=6144, n=576, dtype=torch.bfloat16, bias=False, out_dtype=None),
        ),
    ),
    # qwen3_5 (Qwen3.8-27B) runs its Gated-DeltaNet in_proj_ba here above the
    # small-N GEMV's 16 rows: hidden 5120 -> [b | a], 2 x 48 value heads.
    "qwen3_5/qwen3_8_27b_nvfp4__sm_120__tp1": (
        Cell(
            why="qwen3.8-27b in_proj_ba, 17 rows: hidden 5120 -> 96",
            spec=dict(m=17, k=5120, n=96, dtype=torch.bfloat16, bias=False, out_dtype=None),
        ),
        Cell(
            why="qwen3.8-27b in_proj_ba, a prefill step of 8192 rows: hidden 5120 -> 96",
            spec=dict(m=8192, k=5120, n=96, dtype=torch.bfloat16, bias=False, out_dtype=None),
        ),
    ),
    # Nemotron-3 Ultra BF16 at tp8: every dense projection a rank runs, at one row, the
    # decode CUDA-graph ceilings (32 and 256 rows) and a max_num_tokens prefill step. The
    # tp8ep2 target runs the same shapes (its experts differ, not its dense layers).
    "nemotron_h/nemotron3_ultra_bf16__sm_10x__tep8": tuple(
        Cell(
            why=f"nemotron_h BF16 tp8 {what}, T={m}",
            spec=dict(m=m, k=k, n=n, dtype=torch.bfloat16, bias=False, out_dtype=out_dtype),
        )
        for what, k, n, out_dtype in (
            ("mamba in_proj: 8192 -> 2 x 2048 + 2 x 128 + 32", 8192, 4384, None),
            ("qkv: 8192 -> (8 + 1 + 1) x 128", 8192, 1280, None),
            ("o_proj: 1024 -> 8192, a row-parallel partial", 1024, 8192, None),
            ("shared up: 8192 -> 10240 / 8", 8192, 1280, None),
            ("shared down: 1280 -> 8192, a row-parallel partial", 1280, 8192, None),
            ("fc1_latent: 8192 -> 2048", 8192, 2048, None),
            ("fc2_latent / mamba out_proj: 2048 -> 8192", 2048, 8192, None),
            ("router: bf16 in, fp32 logits over 512 experts", 8192, 512, torch.float32),
        )
        for m in (1, 32, 256, 8192)
    ),
    # Nemotron-3 Ultra NVFP4 at tep4: its bf16 projections (attention, the latent pair and
    # the fp32-out router; the mamba and shared-expert projections are FP8) at one row, the
    # decode CUDA-graph ceiling and a max_num_tokens prefill step.
    "nemotron_h/nemotron3_ultra_nvfp4__sm_107__tep4": tuple(
        Cell(
            why=f"nemotron_h NVFP4 tep4 {what}, T={m}",
            spec=dict(m=m, k=k, n=n, dtype=torch.bfloat16, bias=False, out_dtype=out_dtype),
        )
        for what, k, n, out_dtype in (
            ("qkv: 8192 -> (16 + 1 + 1) x 128", 8192, 2304, None),
            ("o_proj: 2048 -> 8192, a row-parallel partial", 2048, 8192, None),
            ("fc1_latent: 8192 -> 2048", 8192, 2048, None),
            ("router: bf16 in, fp32 logits over 512 experts", 8192, 512, torch.float32),
        )
        for m in (1, 32, 8192)
    ),
    # ... and at dep4, where attention is replicated: a rank runs the unsharded qkv and
    # o_proj over its own tokens.
    "nemotron_h/nemotron3_ultra_nvfp4__sm_107__dep4": tuple(
        Cell(
            why=f"nemotron_h NVFP4 dep4 {what}, T={m}",
            spec=dict(m=m, k=k, n=n, dtype=torch.bfloat16, bias=False, out_dtype=out_dtype),
        )
        for what, k, n, out_dtype in (
            ("qkv: 8192 -> (64 + 2 + 2) x 128", 8192, 8704, None),
            ("o_proj: 8192 -> 8192", 8192, 8192, None),
            ("fc1_latent: 8192 -> 2048", 8192, 2048, None),
            ("router: bf16 in, fp32 logits over 512 experts", 8192, 512, torch.float32),
        )
        for m in (1, 32, 8192)
    ),
    # Nemotron-3 Ultra BF16 at dep16 (attention DP over 16 ranks): every dense projection
    # unsharded, at one row, the decode CUDA-graph ceiling of 32 rows a rank and a 4096-token
    # prefill step (the disaggregated context tier's per-rank chunk).
    "nemotron_h/nemotron3_ultra_bf16__sm_10x__dep16": _ultra_bf16_dep_cells("dep16"),
    # ... and at dep32 (attention DP over 32 ranks): only the expert window differs, so every
    # dense projection is dep16's and the cells are the same specs (run once).
    "nemotron_h/nemotron3_ultra_bf16__sm_10x__dep32": _ultra_bf16_dep_cells("dep32"),
}

CELLS = certified_cells(op, TARGET_CELLS)


@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:44] for c in CELLS])
def test_certified_cells(cell) -> None:
    mat_a, mat_b, bias, out_dtype = _build(cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31)
    with validating(op):
        out = op(mat_a, mat_b, bias, out_dtype)
    assert out.shape == (mat_a.shape[0], mat_b.shape[1])
    assert out.dtype is (out_dtype or mat_a.dtype)
    _compare(out, op.reference(mat_a, mat_b, bias, out_dtype))


def _ok(dtype=torch.bfloat16):
    a = torch.randn(8, 64, dtype=dtype, device="cuda")
    b = torch.randn(32, 64, dtype=dtype, device="cuda").t()
    return a, b


def test_guard_refuses_a_row_major_mat_b() -> None:
    """Read column-major regardless; a row-major b is a different product."""
    a, _ = _ok()
    b = torch.randn(64, 32, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(AssertionError, match="column-major"):
        with validating(op):
            op(a, b)


def test_guard_refuses_a_strided_mat_a() -> None:
    a = torch.randn(8, 128, dtype=torch.bfloat16, device="cuda")[:, :64]
    _, b = _ok()
    with pytest.raises(AssertionError, match="row-major"):
        with validating(op):
            op(a, b)


def test_guard_refuses_a_bias_in_the_wrong_dtype() -> None:
    """Accepted by the op, and the result is silently wrong."""
    a, b = _ok()
    bias = torch.randn(32, dtype=torch.float32, device="cuda")
    with pytest.raises(AssertionError, match="bias dtype"):
        with validating(op):
            op(a, b, bias)


def test_guard_refuses_a_bias_on_fp32_inputs() -> None:
    """The op takes it and never adds it."""
    a, b = _ok(torch.float32)
    bias = torch.randn(32, dtype=torch.float32, device="cuda")
    with pytest.raises(AssertionError, match="silently ignored"):
        with validating(op):
            op(a, b, bias)
