# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""General matmul with optional fused bias via the trtllm cuBLASLt gemm op.

This target's variant of `catalog/gemm/cublas_mm`, copied as it stands: `__call__`, `reference`
and `is_valid` are the shared entry's. What it adds are the projections qwen4_35b_a3b_bf16 makes
at hidden 2048, which no cell of the shared entry holds (its qwen4_exp cells are all at hidden
2560), up to the rows of the gates' envelope and of the release deployment (max_num_tokens 32768
with chunked prefill off, encoder_max_num_tokens 65536).
"""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul


def _cell(why: str, m: int, n: int, k: int, **extra) -> Cell:
    """A bf16 [m, k] x [k, n] cell; `extra` sets bias, out_dtype and a padded weight's rows."""
    spec = dict(m=m, k=k, n=n, dtype=torch.bfloat16, bias=False, out_dtype=None)
    spec.update(extra)
    return Cell(why=why, spec=spec)


#: Row counts of this target's steps: decode 1 and the 64-request batch, the mtp3 verify of
#: 64 requests x 4 rows, the gates' max_num_tokens prefill chunk, and the release deployment's
#: unchunked prefill of max_num_tokens 32768.
_ROWS = {"decode": 1, "batch": 64, "verify": 256, "prefill": 8192, "release prefill": 32768}


class CublasMm(OpWrapper):
    """`mat_a @ mat_b (+ bias)`, fp32-accumulated, one cublas_mm call.

    `mat_b` is read column-major, which is what a stored weight's `.t()` already
    is -- the targets pass `weight.t()` and no transpose kernel runs.
    """

    ARCHS = frozenset({Arch.SM_103})

    # The shared entry's own cell, then this target's projections by site. Rows: decode 1, the
    # 64-request batch, mtp3 verify 256 (64 x 4), the gates' prefill chunk of max_num_tokens
    # 8192, the release deployment's unchunked prefill of max_num_tokens 32768 (MTP fc_hidden
    # four streams of it). Vision: an encoder step of the release encoder_max_num_tokens 65536,
    # which the engine counts in pre-merger patches, so 16384 merged rows at the merger.
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode-shaped: one token, the shape every projection sees per step",
            spec=dict(m=1, k=7168, n=1536, dtype=torch.bfloat16, bias=False, out_dtype=None),
        ),
        *(
            _cell(f"GDN in_proj 2048 -> qkv|z|a|b 12352, {step} {m} rows", m, 12352, 2048)
            for step, m in _ROWS.items()
        ),
        *(
            _cell(f"GDN out_proj / attention o 4096 -> 2048, {step} {m} rows", m, 2048, 4096)
            for step, m in _ROWS.items()
        ),
        *(
            _cell(
                f"attention in_proj 2048 -> q|gate|k|v|index 9984, {step} {m} rows", m, 9984, 2048
            )
            for step, m in _ROWS.items()
        ),
        *(
            _cell(f"router 2048 -> 256 experts, bf16 logits, {m} rows", m, 256, 2048)
            for m in (1, 256, 8192, 32768)
        ),
        *(
            _cell(f"shared expert gate|up|gate logit 2048 -> 1032, {m} rows", m, 1032, 2048)
            for m in (1, 256, 8192, 32768)
        ),
        *(
            _cell(f"shared expert down 512 -> 2048, {m} rows", m, 2048, 512)
            for m in (1, 256, 8192, 32768)
        ),
        *(_cell(f"PLE key 2048 -> 8192, {m} rows", m, 8192, 2048) for m in (1, 8192, 32768)),
        _cell("PLE value / MTP fc_embedding 2048 -> 2048, decode 1 row", 1, 2048, 2048),
        _cell("PLE value / MTP fc_embedding 2048 -> 2048, verify 256 rows", 256, 2048, 2048),
        _cell("MTP fc_hidden over 4 streams of an 8192-row chunk: 32768 rows", 32768, 2048, 2048),
        _cell(
            "MTP fc_hidden over 4 streams of a 32768-row release prefill: 131072 rows",
            131072,
            2048,
            2048,
        ),
        *(
            _cell(
                f"LM head 2048 -> vocab 248320 (trunk and MTP shared_head), {m} rows",
                m,
                248320,
                2048,
            )
            for m in (1, 64, 256)
        ),
        *(
            _cell(
                f"HC first 8192 -> 260 fp32 logits of a padded [320, 8192] weight, {step} {m} rows",
                m,
                260,
                8192,
                out_dtype=torch.float32,
                rows=320,
                live=260,
            )
            for step, m in _ROWS.items()
        ),
        _cell(
            "HC first, its 256 low-rank columns alone of the padded weight, 64 rows",
            64,
            256,
            8192,
            out_dtype=torch.float32,
            rows=320,
            live=256,
        ),
        _cell(
            "vision qkv 1152 -> 3456 with bias, smallest 4x8 image 32 patches",
            32,
            3456,
            1152,
            bias=True,
        ),
        _cell(
            "vision qkv 1152 -> 3456 with bias, a 65536-patch release encoder step",
            65536,
            3456,
            1152,
            bias=True,
        ),
        _cell("vision attn proj 1152 -> 1152 with bias, 5580 patches", 5580, 1152, 1152, bias=True),
        _cell("vision fc1 1152 -> 4304 with bias, 5580 patches", 5580, 4304, 1152, bias=True),
        _cell("vision fc2 4304 -> 1152 with bias, 5580 patches", 5580, 1152, 4304, bias=True),
        _cell("vision merger fc1 4608 -> 4608 with bias, 1395 merged", 1395, 4608, 4608, bias=True),
        _cell("vision merger fc2 4608 -> 2048 with bias, 1395 merged", 1395, 2048, 4608, bias=True),
        _cell(
            "vision fc1 with bias at the envelope's largest row: 8192 merged tokens x 4 patches",
            32768,
            4304,
            1152,
            bias=True,
        ),
        _cell(
            "vision attn proj 1152 -> 1152 with bias, a 65536-patch release encoder step",
            65536,
            1152,
            1152,
            bias=True,
        ),
        _cell(
            "vision fc1 1152 -> 4304 with bias, a 65536-patch release encoder step",
            65536,
            4304,
            1152,
            bias=True,
        ),
        _cell(
            "vision fc2 4304 -> 1152 with bias, a 65536-patch release encoder step",
            65536,
            1152,
            4304,
            bias=True,
        ),
        _cell(
            "vision merger fc1 4608 -> 4608 with bias, 16384 merged of a 65536-patch step",
            16384,
            4608,
            4608,
            bias=True,
        ),
        _cell(
            "vision merger fc2 4608 -> 2048 with bias, 16384 merged of a 65536-patch step",
            16384,
            2048,
            4608,
            bias=True,
        ),
    )

    note = """
    `output_buffer_kind` and `group` are the op's multi-stream and collective
    arguments. The covered targets leave them at their defaults, so neither is
    a cell axis and neither is certified here.

    The kernel is cuBLASLt, compiled into the wheel (`cublas_gemm_caller` in
    `cpp/tensorrt_llm/thop/cublasScaledMM.cpp`); it passes lda = ldb = K and
    ldc = N whatever the strides, which is why `is_valid` pins both operand
    layouts. The HC first projection reads N of a padded weight's `.t()`: its
    column stride is still K, so that view is dense column-major.

    Certified on sm_103 at the cells within 4 bf16 ulp element-wise of each row's
    scale and 2 bf16 ulp of relative RMS. Measured across the cells: worst element
    1.98 ulp (one bf16 output rounding near a row's maximum), worst relative RMS
    0.045 ulp; fp32-out cells at most 2.3e-3 ulp. A sum short of its last 16
    products of K measures 11-22 ulp of RMS, a dropped bias 5.8. The
    shared entry's own cell is also certified on sm_100 by the catalog test.

    MTP fc_hidden (`_mtp_front`) passes the draft layer's gemma-normed
    `[T, hc_count x 2048]` residual reshaped to `[hc_count x T, 2048]`, a
    contiguous view, against `fc_hidden.weight.t()`, with no bias and a bf16
    output: the form of the cells. `_mtp_front` asserts T <= max_num_tokens, so
    the release deployment's prefill-time draft (max_num_tokens 32768, chunked
    prefill off) reaches 4 x 32768 = 131072 rows, the largest cell of this site;
    268435456 elements per operand and output, under 2^31.

    The vision rows are patches: the engine budgets `encoder_max_num_tokens` in
    pre-merger encoder attention tokens (`resolve_mm_encoder_output_budget`,
    `Qwen2VLInputProcessorBase._num_vision_tokens`) and divides by the merge unit
    4 for merged rows. It raises the budget to the largest single item; this
    checkpoint's processor caps an image at 16777216 pixels (65536 patches of
    16 x 16) and a video at 25165824 (49152 patches of 2 x 16 x 16), so a
    65536 budget stays 65536 patches, 16384 merged.

    The largest operand any cell passes is 32768 x 12352 = 404750336 elements,
    under 2^31; no row count of the gates' or the release deployment's reaches a
    32-bit element-index boundary. Not certified here: row counts between the
    cells' (text 1, 64, 256, 8192, 32768, 131072; vision 32, 1395, 5580, 16384,
    32768, 65536 -- vision qkv 1152 -> 3456 with bias is certified here at 32
    and 65536, and at 5580 in the shared catalog entry's test), which run the
    same op on other cuBLASLt heuristics, and sm_100 / sm_107 (ARCHS stays
    SM_103).
    """

    def __call__(
        self,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        bias: torch.Tensor | None = None,
        out_dtype: torch.dtype | None = None,
        output_buffer_kind: int = 0,
        group: list[int] | None = None,
    ) -> torch.Tensor:
        return torch.ops.trtllm.cublas_mm(mat_a, mat_b, bias, out_dtype, output_buffer_kind, group)

    def reference(
        self,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        bias: torch.Tensor | None = None,
        out_dtype: torch.dtype | None = None,
        output_buffer_kind: int = 0,
        group: list[int] | None = None,
    ) -> torch.Tensor:
        """fp32-accumulated, TF32 off -- see `true_fp32_matmul`."""
        with true_fp32_matmul():
            ref = mat_a.float() @ mat_b.float()
        if bias is not None:
            ref = ref + bias.float()
        return ref.to(out_dtype if out_dtype is not None else mat_a.dtype)

    def is_valid(
        self,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        bias: torch.Tensor | None = None,
        out_dtype: torch.dtype | None = None,
        output_buffer_kind: int = 0,
        group: list[int] | None = None,
    ) -> None:
        # The kernel reads mat_a as dense row-major and mat_b as dense
        # column-major; other layouts produce silently wrong results.
        assert mat_a.is_contiguous(), "mat_a must be dense row-major [M, K]"
        assert mat_b.stride(0) == 1 and mat_b.stride(1) == mat_b.shape[0], (
            "mat_b must be dense column-major [K, N] (e.g. weight.t())"
        )
        if bias is not None:
            out_dt = out_dtype if out_dtype is not None else mat_a.dtype
            # A bias in the wrong dtype or shape is accepted by the op and
            # produces silently wrong results; with fp32 inputs the bias is
            # accepted but silently ignored.
            assert mat_a.dtype != torch.float32, "bias is silently ignored for fp32 inputs"
            assert bias.dtype == out_dt, "bias dtype must equal the output dtype"
            assert bias.shape == (mat_b.shape[1],) and bias.is_contiguous(), (
                "bias must be a contiguous [N] tensor"
            )


cublas_mm = CublasMm()
