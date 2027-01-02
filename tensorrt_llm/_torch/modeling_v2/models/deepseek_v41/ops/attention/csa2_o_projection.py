# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CSA2 output projection: inverse RoPE, the grouped O-A GEMM and O-B, with the activation quantized once.

`att` is the attention output `[M, G * D]` bf16 (every 512-channel head carries its interleaved RoPE tail rotated
forward). The engine's decode path (`csa2/projection.py`) is reproduced here:

* at most 16 rows of a decode-graph step (`flashinfer_mxfp8_decode_graph_capture`, the engine's `_lowm_o_a` gate),
  given O-B's per-row scales (`wo_b_scale`) and weights the low-M kernel streams well (a target with one or two groups
  per rank), run two low-M warp-MMA launches: the grouped O-A rotating the tails back as it loads
  (`fp8_grouped_lowm`, bf16 latent) and O-B (`mxfp8_lowm_linear`); exact FP8 weights, no quantized latent. On SM107
  both take `csa2_lowm_launch`'s form, the O-A with its rows' inverse-RoPE table staged in shared memory;
* other small steps use the low-M O-A with K32 codes or the block-128 Triton kernel.
  Both paths quantize the latent to MXFP8 for O-B;
* more rows quantize the rotated output to MXFP8 in one launch (`inverse_rope_mxfp8`) and run the grouped CuTe-DSL MXFP8
  GEMM (`grouped_output_mxfp8`), again with an MXFP8 latent;
* O-B is the autotuned / dense MXFP8 GEMM of `csa2_mxfp8_linear` over the already quantized latent.
  `native_eager` (tep8): outside decode graphs O-B is stock's native autotuned projection GEMM at every row count
  (`native_mxfp8_gemm`), as `csa2_mxfp8_linear(native_eager=True)`.

SM107 and the tep8 target on SM103 use the checkpoint's E4M3 bytes and K32 codes; other SM103 targets use
block-128 scales.
"""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 -- registers torch.ops.trtllm.*
from tensorrt_llm._torch.autotuner import (
    AutoTuner,
    OptimizationProfile,
    TunableRunner,
    TuningConfig,
)
from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_RUBIN_AVAILABLE
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm.quantization.utils.fp8_block_scales import ue8m0_codes

from .csa2_mxfp8_linear import (
    SMALL_M_ROWS,
    _dequant,
    _lowm_fits,
    _quantized_gemm,
    _sm107,
    csa2_lowm_launch,
    mxfp8_swizzled_scales,
)
from .csa2_rope import csa2_rope_tail

if IS_CUTLASS_DSL_RUBIN_AVAILABLE:
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.kernels.grouped_oa_native_n256 import (
        grouped_output_native_mxfp8,
    )

_BLOCK = 128
_HEAD_DIM = 512
# K chunks of each warp's O-A weights that `early_oa` converts before the dependency wait
_EARLY_OA_CHUNKS = 4
_NAN_ROWS = {}


def _nan_row(device: torch.device, columns: int) -> torch.Tensor:
    """One bf16 NaN row per (device, width), made once (the first call is an eager step, before any graph capture)."""
    key = (device.index, columns)
    row = _NAN_ROWS.get(key)
    if row is None:
        row = _NAN_ROWS[key] = torch.full(
            (1, columns), float("nan"), dtype=torch.bfloat16, device=device
        )
    return row


def csa2_o_a_mxfp8_scales(block_scale: torch.Tensor) -> torch.Tensor:
    """Swizzle K32 row codes or exact block-128 multipliers to UE8M0 [G, R*D/32]."""
    groups, rows, blocks = block_scale.shape
    codes = block_scale.flatten(0, 1)
    if codes.dtype == torch.float32:
        codes = ue8m0_codes(codes).repeat_interleave(_BLOCK, 0).repeat_interleave(4, 1)
    elif codes.dtype != torch.uint8 or rows % 128 or blocks % 4:
        raise ValueError("Each O-A group must fill complete 128x4 UE8M0 scale tiles")
    return mxfp8_swizzled_scales(codes).view(groups, -1)


def _dequant_o_a(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    if scale.dtype == torch.uint8:
        return _dequant(weight.flatten(0, 1), scale.flatten(0, 1)).view_as(weight)
    return weight.float() * scale.repeat_interleave(_BLOCK, 1).repeat_interleave(_BLOCK, 2)


def _check_o_a_scales(
    weight: torch.Tensor, scale: torch.Tensor, swizzled: torch.Tensor | None
) -> None:
    groups, rank, depth = weight.shape
    if scale.dtype == torch.uint8:
        assert scale.shape == (groups, rank, depth // 32)
        assert swizzled is not None
    else:
        assert scale.dtype == torch.float32 and scale.shape == (
            groups,
            rank // _BLOCK,
            depth // _BLOCK,
        )
    assert scale.is_contiguous() and scale.device == weight.device
    if swizzled is not None:
        assert swizzled.dtype == torch.uint8 and swizzled.shape == (groups, rank * depth // 32)
        assert swizzled.is_contiguous() and swizzled.device == weight.device


def requantize_block128(weight: torch.Tensor):
    """bf16 `[R, C]` -> (E4M3 `[R, C]`, fp32 `[R/128, C/128]` power-of-two multipliers), `w ~= q * s` (a setup helper;
    the engine loader's requantization of the grouped `wo_a`)."""
    r, c = weight.shape
    tr, tc = -(-r // _BLOCK), -(-c // _BLOCK)
    w = torch.nn.functional.pad(weight.float(), (0, tc * _BLOCK - c, 0, tr * _BLOCK - r))
    amax = w.reshape(tr, _BLOCK, tc, _BLOCK).abs().amax(dim=(1, 3))
    ratio = amax / 448.0
    scale = torch.where(
        ratio > 0, torch.exp2(torch.ceil(torch.log2(ratio))), torch.ones_like(ratio)
    )
    expanded = scale.repeat_interleave(_BLOCK, 0).repeat_interleave(_BLOCK, 1)
    return (w / expanded)[:r, :c].to(torch.float8_e4m3fn).contiguous(), scale.contiguous()


class _LowMProjectionRunner(TunableRunner):
    """Time the low-M pair together so the O-A schedule accounts for PDL overlap with O-B."""

    primes_cached_tactics = True
    tuning_config = TuningConfig(cold_l2_flush_bytes=256 << 20)

    def get_valid_tactics(
        self, inputs: list[torch.Tensor], profile: OptimizationProfile | None, **kwargs
    ) -> list[int]:
        return [1, 2]

    def forward(self, inputs: list[torch.Tensor], *, tactic: int = -1, **kwargs) -> torch.Tensor:
        from tensorrt_llm._torch.modules.low_m_gemm import fp8_grouped_lowm, mxfp8_lowm_linear

        att, pos, cos_sin, wo_a, wo_a_scale, wo_b, wo_b_scale = inputs
        g, r, d = wo_a.shape
        latent = fp8_grouped_lowm(
            att,
            wo_a.view(g * r, d),
            wo_a_scale.view(g * r // _BLOCK, d // _BLOCK),
            r,
            inverse_rope=(pos, cos_sin.view(-1, 2, 32), _HEAD_DIM),
            n_tiles=2 if tactic == 2 else 1,
        )
        return mxfp8_lowm_linear(latent, wo_b, wo_b_scale)


_LOW_M_PAIR = _LowMProjectionRunner()
_PAIR_OP = "trtllm::dsv41_sm103_o_projection"


def _tune_decode_pair(
    pos: torch.Tensor,
    cos_sin: torch.Tensor,
    wo_a: torch.Tensor,
    wo_a_scale: torch.Tensor,
    wo_b: torch.Tensor,
    wo_b_scale: torch.Tensor,
) -> None:
    """Profile the registered decode shape during the engine's separate eager tuning pass."""
    from tensorrt_llm._torch.modules.linear import flashinfer_mxfp8_decode_graph_capture
    from tensorrt_llm._torch.modules.low_m_gemm import sm103_o_a_tiles_tunable

    from .csa2_mxfp8_linear import _tune_rows

    if (
        6 not in _tune_rows
        or wo_b.shape != (5120, 1024)
        or wo_a_scale.dtype != torch.float32
        or not sm103_o_a_tiles_tunable(6, wo_a)
        or torch.cuda.is_current_stream_capturing()
    ):
        return
    # Prefill can have fewer than six rows. Use valid RoPE indices for all synthetic rows.
    att = wo_a.new_zeros((6, 4096), dtype=torch.bfloat16)
    inputs = [att, pos.new_zeros((6,)), cos_sin, wo_a, wo_a_scale, wo_b, wo_b_scale]
    # Profile exactly six rows without registering decode-only GEMMs for eager row-bucket prewarm.
    with flashinfer_mxfp8_decode_graph_capture():
        AutoTuner.get().choose_one(_PAIR_OP, [_LOW_M_PAIR], _LOW_M_PAIR.tuning_config, inputs)


def csa2_o_lowm_pair(m: int, wo_a: torch.Tensor, wo_b: torch.Tensor, wo_b_scale) -> bool:
    """Whether `csa2_o_projection` of `m` rows runs the low-M pair (a decode-graph step of at most 16 rows, O-B's
    per-row scales given): the step whose O-A `csa2_o_a_lowm` runs alone. A setup-free predicate."""
    g, r, d = wo_a.shape
    return (
        wo_b_scale is not None
        and _lowm_fits(m, g * r, d, wo_a)
        and _lowm_fits(m, wo_b.shape[0], g * r, wo_b)
    )


def _o_a_lowm(
    att,
    pos,
    cos_sin,
    wo_a,
    wo_a_scale,
    pair: bool,
    rotated_back: bool = False,
    sm107_ll: bool = False,
    early_oa: bool = False,
    oa_default_occupancy: bool = False,
    sm103_ll: bool = False,
) -> torch.Tensor:
    """Grouped low-M O-A (`fp8_grouped_lowm`, inverse RoPE on load) -> bf16 latent `[M, G * R]`; `pair`: in
    `csa2_lowm_launch`'s form (SM107, and SM103 up to 8 rows with `sm103_ll`); `rotated_back`: `att` already carries
    the inverse RoPE, so on SM107 one K32 group runs as the plain low-M GEMM; `early_oa` / `oa_default_occupancy`: the
    SM103 grouped launch's forms of that step (`fp8_grouped_lowm`)."""
    from tensorrt_llm._torch.modules.low_m_gemm import fp8_grouped_lowm, mxfp8_lowm_linear

    g, r, d = wo_a.shape
    m = att.shape[0]
    att = att if att.is_contiguous() else att.contiguous()
    a_tiles, a_options = (
        csa2_lowm_launch(m, g * r, wo_a.device, group_n=r, sm103_ll=sm103_ll or early_oa)
        if pair
        else (1, None)
    )
    if rotated_back and g == 1 and wo_a_scale.dtype == torch.uint8 and _sm107(wo_a.device.index):
        return mxfp8_lowm_linear(
            att,
            wo_a.view(r, d),
            wo_a_scale.view(r, d // 32),
            n_tiles=a_tiles,
            mma_options=a_options,
            sm107_ll=sm107_ll,
        )
    return fp8_grouped_lowm(
        att, wo_a.view(g * r, d),
        wo_a_scale.flatten(0, 1), r,
        inverse_rope=None if rotated_back else (pos, cos_sin.view(-1, 2, 32), _HEAD_DIM),
        n_tiles=a_tiles, mma_options=a_options, rope_smem=a_options is not None,
        prefix_chunks=_EARLY_OA_CHUNKS if early_oa else 0, default_occupancy=oa_default_occupancy,
    )  # fmt: skip


def _o_a_reference(att, pos, cos_sin, wo_a, wo_a_scale, rotated_back: bool = False) -> torch.Tensor:
    """fp32 product of the inverse-rotated output (`att` itself when `rotated_back`) with the dequantized grouped O-A:
    the latent `[M, G * R]`."""
    g, r, d = wo_a.shape
    m = att.shape[0]
    table = torch.stack([cos_sin[:, :32], cos_sin[:, 32:]], dim=-1)
    x = att.view(m, g * d // _HEAD_DIM, _HEAD_DIM)
    if not rotated_back:
        x = csa2_rope_tail.reference(x, table, pos, 64, True)
    x = x.reshape(m, g, d).float()
    w = _dequant_o_a(wo_a, wo_a_scale)
    with true_fp32_matmul():
        return torch.einsum("mgd,grd->mgr", x, w).reshape(m, g * r)


class Csa2OProjection(OpWrapper):
    """Apply inverse RoPE and grouped E4M3 O-A, then O-B. Return BF16 [M,N].
    O-A takes K32 codes [G,R,D/32] or FP32 blocks [G,R/128,D/128] and their swizzled UE8M0 form."""

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS = (
        Cell(
            why="K32 TP decode with a BF16 latent",
            spec=dict(m=6, g=1, r=1024, d=4096, n=5120, k32=True, lowm=True, graph=True),
        ),
        Cell(
            why="K32 small step with a quantized latent",
            spec=dict(m=16, g=8, r=1024, d=4096, n=5120, k32=True),
        ),
        Cell(
            why="K32 grouped decode with a partial tile",
            spec=dict(m=255, g=8, r=1024, d=4096, n=5120, k32=True),
        ),
        Cell(
            why="K32 decode with a rotated MXFP8 input",
            spec=dict(m=1020, g=8, r=1024, d=4096, n=5120, k32=True, prequantized=True),
        ),
        Cell(
            why="dep8 decode, six rows: the small-M O-A launch",
            spec=dict(m=6, g=8, r=1024, d=4096, n=5120),
        ),
        Cell(
            why="dep8 decode, 16 rows: the largest small-M step",
            spec=dict(m=16, g=8, r=1024, d=4096, n=5120),
        ),
        Cell(
            why="dep8 step of 160 rows: grouped MXFP8 GEMM, 128x64 tiles",
            spec=dict(m=160, g=8, r=1024, d=4096, n=5120),
        ),
        Cell(
            why="dep8 step of 300 rows: grouped MXFP8 GEMM, 2-CTA tiles",
            spec=dict(m=300, g=8, r=1024, d=4096, n=5120),
        ),
        Cell(why="tep8 decode, one group, six rows", spec=dict(m=6, g=1, r=1024, d=4096, n=5120)),
        Cell(why="tep8 verify, one group, 24 rows", spec=dict(m=24, g=1, r=1024, d=4096, n=5120)),
        Cell(
            why="tep8 decode, one group, six rows: the low-M pair",
            spec=dict(m=6, g=1, r=1024, d=4096, n=5120, lowm=True, graph=True),
        ),
        Cell(
            why="tep8 decode, one row: the low-M pair",
            spec=dict(m=1, g=1, r=1024, d=4096, n=5120, lowm=True, graph=True),
        ),
        Cell(
            why="tep8, 16 rows: the low-M pair at its edge",
            spec=dict(m=16, g=1, r=1024, d=4096, n=5120, lowm=True, graph=True),
        ),
        Cell(
            why=(
                "tep8 eager step, one group, six rows, O-B scales given: "
                "the small-M launch (low-M only in a decode graph)"
            ),
            spec=dict(m=6, g=1, r=1024, d=4096, n=5120, lowm=True),
        ),
        Cell(
            why="tep8 eager verify, 24 rows (`native_eager`): O-B on stock's native autotuned projection GEMM",
            spec=dict(m=24, g=1, r=1024, d=4096, n=5120, native=True),
        ),
        Cell(
            why="tep8 context chunk of 2048 rows (`native_eager`): O-B on stock's native autotuned projection GEMM",
            spec=dict(m=2048, g=1, r=1024, d=4096, n=5120, native=True),
        ),
        Cell(
            why="dep2 context chunk of 4096 rows: grouped MXFP8 GEMM",
            spec=dict(m=4096, g=8, r=1024, d=4096, n=5120),
        ),
        Cell(why="dep2 context step of 9500 rows", spec=dict(m=9500, g=8, r=1024, d=4096, n=5120)),
    )
    note = """
    The latent between O-A and O-B is quantized to MXFP8 (a 3-bit mantissa) and the activation of the large steps too,
    so the gate is a relative RMS error of 3% (5% above 16 rows, where the activation is quantized as well) against the
    unquantized product with the same weights. The low-M pair keeps
    a bf16 latent (exact FP8 weights, fp32 accumulation): its gate is 1%.
    """

    def __call__(
        self,
        att: torch.Tensor,
        pos: torch.Tensor,
        cos_sin: torch.Tensor,
        wo_a: torch.Tensor,
        wo_a_scale: torch.Tensor,
        wo_a_mx: torch.Tensor,
        wo_b: torch.Tensor,
        wo_b_sw: torch.Tensor,
        alpha: torch.Tensor,
        wo_b_scale: torch.Tensor = None,
        att_mxfp8: tuple = None,
        out: torch.Tensor = None,
        native_eager: bool = False,
        early_release: bool = False,
    ) -> torch.Tensor:
        """`att_mxfp8`: the sparse decode's MXFP8 O-A input (`att` unread); `out`: bf16 `[M, N]` for the result;
        `early_release`: the grouped GEMM's `early_release` (its reader, the O-B GEMM, waits for it first)."""
        from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import (
            grouped_output_mxfp8,
            inverse_rope_block128_small_m,
        )

        g, r, d = wo_a.shape
        if (
            wo_b_scale is not None
            and not torch.compiler.is_compiling()
            and AutoTuner.get().is_tuning_mode
        ):
            _tune_decode_pair(pos, cos_sin, wo_a, wo_a_scale, wo_b, wo_b_scale)
        if att_mxfp8 is not None:
            m = att_mxfp8[0].shape[1]
            if att is None:  # nothing reads it: one cached NaN row broadcast, as the engine passes
                att = _nan_row(wo_a.device, g * d).expand(m, g * d)
            got = grouped_output_mxfp8(
                att,
                pos,
                cos_sin,
                wo_a,
                wo_a_mx,
                alpha,
                quantize_output=True,
                prequantized=att_mxfp8,
                early_release=early_release,
            )
            if got is None:
                raise RuntimeError(
                    "the grouped MXFP8 O-A GEMM must be compiled by an eager step before a graph capture"
                )
            return _quantized_gemm(
                got[0], got[1], wo_b, wo_b_sw, alpha, out, native_eager=native_eager
            )
        m = att.shape[0]
        lowm_pair = csa2_o_lowm_pair(m, wo_a, wo_b, wo_b_scale)
        if lowm_pair or (wo_a_scale.dtype == torch.uint8 and m <= SMALL_M_ROWS):
            from tensorrt_llm._torch.modules.low_m_gemm import (
                mxfp8_lowm_linear,
                sm103_o_a_tiles_tunable,
            )

            # The tuned pair reads block-128 scales; K32 codes take the grouped low-M form below.
            if (
                lowm_pair
                and wo_b.shape == (5120, 1024)
                and wo_a_scale.dtype == torch.float32
                and sm103_o_a_tiles_tunable(m, wo_a)
            ):
                inputs = [att.contiguous(), pos, cos_sin, wo_a, wo_a_scale, wo_b, wo_b_scale]
                _, tactic = AutoTuner.get().choose_one(
                    _PAIR_OP,
                    [_LOW_M_PAIR],
                    _LOW_M_PAIR.tuning_config,
                    inputs,
                    lookup_only=torch.cuda.is_current_stream_capturing(),
                )
                y = _LOW_M_PAIR(inputs, tactic=tactic)
                return y if out is None else out.copy_(y)
            latent = _o_a_lowm(att, pos, cos_sin, wo_a, wo_a_scale, lowm_pair)
            if lowm_pair:
                b_tiles, b_options = csa2_lowm_launch(m, wo_b.shape[0], wo_b.device)
                y = mxfp8_lowm_linear(
                    latent, wo_b, wo_b_scale, n_tiles=b_tiles, mma_options=b_options
                )
                return y if out is None else out.copy_(y)
            data, scales = torch.ops.trtllm.mxfp8_quantize(latent, True)
        elif m <= SMALL_M_ROWS:
            data, scales = inverse_rope_block128_small_m(
                att, pos, cos_sin, wo_a, wo_a_scale, name="csa2_o_a", quantize_output=True
            )
        else:
            got = grouped_output_mxfp8(
                att,
                pos,
                cos_sin,
                wo_a,
                wo_a_mx,
                alpha,
                quantize_output=True,
                early_release=early_release,
            )
            if got is None:
                raise RuntimeError(
                    "the grouped MXFP8 O-A GEMM must be compiled by an eager step before a graph capture"
                )
            data, scales = got
        return _quantized_gemm(data, scales, wo_b, wo_b_sw, alpha, out, native_eager=native_eager)

    def reference(
        self,
        att,
        pos,
        cos_sin,
        wo_a,
        wo_a_scale,
        wo_a_mx,
        wo_b,
        wo_b_sw,
        alpha,
        wo_b_scale=None,
        att_mxfp8=None,
        out=None,
        native_eager=False,
        early_release=False,
    ) -> torch.Tensor:
        """fp32 product of the inverse-rotated output with the dequantized O-A (block scales) and O-B weights
        (`wo_b_scale` the per-row 1x32 UE8M0 scales of `wo_b`; the test passes them)."""
        g, r, d = wo_a.shape
        if att_mxfp8 is None:
            m = att.shape[0]
            table = torch.stack([cos_sin[:, :32], cos_sin[:, 32:]], dim=-1)
            x = att.view(m, g * d // _HEAD_DIM, _HEAD_DIM)
            x = csa2_rope_tail.reference(x, table, pos, 64, True).reshape(m, g, d).float()
        else:
            data, scales = att_mxfp8
            m = data.shape[1]
            # Each group has its own 128-row padding. The decode epilogue already applied RoPE.
            tiles = scales.view(g, -1, d // 128, 32, 4, 4)
            codes = tiles.permute(0, 1, 4, 3, 2, 5).reshape(g, -1, d // 32)[:, :m]
            x = _dequant(data.flatten(0, 1), codes.flatten(0, 1)).view(g, m, d).transpose(0, 1)
        w = _dequant_o_a(wo_a, wo_a_scale)
        with true_fp32_matmul():
            latent = torch.einsum("mgd,grd->mgr", x, w).reshape(m, g * r)
            return (latent @ _dequant(wo_b, wo_b_scale).t()).to(torch.bfloat16)

    def is_valid(
        self,
        att,
        pos,
        cos_sin,
        wo_a,
        wo_a_scale,
        wo_a_mx,
        wo_b,
        wo_b_sw,
        alpha,
        wo_b_scale=None,
        att_mxfp8=None,
        out=None,
        native_eager=False,
        early_release=False,
    ) -> None:
        g, r, d = wo_a.shape
        if (
            att_mxfp8 is not None
        ):  # the O-A input as the sparse decode wrote it: `att` is not read (may be None)
            data, scales = att_mxfp8
            assert (
                data.dtype == torch.float8_e4m3fn
                and data.dim() == 3
                and data.shape[0] == g
                and data.shape[2] == d
            )
            assert scales.dtype == torch.uint8 and scales.numel() == g * (
                -(-data.shape[1] // 128) * 128
            ) * (d // 32), (
                "att_mxfp8 scales are the per-group swizzled UE8M0 tiles of csa2_sparse_decode(mxfp8_out=...)"
            )
            m = data.shape[1]
        else:
            assert att.dtype == torch.bfloat16 and att.stride(-1) == 1 and att.shape[1] == g * d
            m = att.shape[0]
        assert m > 0 and d % _HEAD_DIM == 0
        assert pos.dtype == torch.int32 and pos.shape == (m,) and pos.is_contiguous()
        assert cos_sin.dtype == torch.float32 and cos_sin.is_contiguous() and cos_sin.shape[1] == 64
        assert (
            wo_a.dtype == torch.float8_e4m3fn
            and wo_a.is_contiguous()
            and r % _BLOCK == 0
            and d % _BLOCK == 0
        )
        _check_o_a_scales(wo_a, wo_a_scale, wo_a_mx)
        assert (
            wo_b.dtype == torch.float8_e4m3fn
            and wo_b.shape[1] == g * r
            and alpha.dtype == torch.float32
        )


class Csa2OALowm(OpWrapper):
    """`(att, pos, cos_sin, wo_a, wo_a_scale) -> latent [M, G * R]` bf16: the low-M pair's grouped O-A launch alone;
    `rotated_back`: `att` carries the inverse RoPE; `sm107_ll` (load-time): one group of 5-6 rows runs on NVRTC;
    `sm103_ll` (SM103, fixed at load): the tep8 one-request decode, up to 8 rows in `csa2_lowm_launch`'s swapped
    two-tile form; `early_oa` (SM103, fixed at load, with `rotated_back`): six rows of one group, in that swapped form,
    convert their first weight chunks before the dependency wait; `oa_default_occupancy` (with it): the compiler picks
    the register allocation. These three give the plain launch's bits."""

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS = (
        Cell(
            why="tep8 TP16 decode (the LL lane), one group, six rows, K32 codes",
            spec=dict(m=6, g=1, r=1024, d=4096, k32=True),
        ),
        Cell(why="tep8 decode, one row, K32 codes", spec=dict(m=1, g=1, r=1024, d=4096, k32=True)),
        Cell(
            why="16 rows, K32 codes: the deferred O-B's last row count",
            spec=dict(m=16, g=1, r=1024, d=4096, k32=True),
        ),
        Cell(
            why="tep8 decode, one group, six rows, block-128 scales",
            spec=dict(m=6, g=1, r=1024, d=4096),
        ),
        Cell(
            why="tep8 TP16 decode (the LL lane), six rows, K32 codes, the decode's output rotated back (`o_rope`)",
            spec=dict(m=6, g=1, r=1024, d=4096, k32=True, rotated_back=True),
        ),
        Cell(
            why="tep8 SM103 TP16 LL decode: six rows rotated back, K32 codes, weights converted early (`early_oa`)",
            spec=dict(
                m=6,
                g=1,
                r=1024,
                d=4096,
                k32=True,
                rotated_back=True,
                early_oa=True,
                sm103_ll=True,
                arch=Arch.SM_103,
            ),
        ),
        Cell(
            why="tep8 SM103 TP16 LL decode: the early O-A at the compiler's occupancy (`oa_default_occupancy`)",
            spec=dict(
                m=6,
                g=1,
                r=1024,
                d=4096,
                k32=True,
                rotated_back=True,
                early_oa=True,
                oa_default_occupancy=True,
                arch=Arch.SM_103,
            ),
        ),
        Cell(
            why="tep8 LL decode on SM107 (`sm107_ll`), six rows, rotated back: the LL O-A kernel",
            spec=dict(m=6, g=1, r=1024, d=4096, k32=True, rotated_back=True, ll=True),
        ),
        Cell(
            why="the DSpark draft's five rows on SM107 (`sm107_ll`), rotated back: the LL O-A kernel",
            spec=dict(m=5, g=1, r=1024, d=4096, k32=True, rotated_back=True, ll=True),
        ),
        Cell(
            why="tep8 decode of two requests on SM107 (`sm107_ll`), 12 rows, rotated back: the plain low-M GEMM",
            spec=dict(m=12, g=1, r=1024, d=4096, k32=True, rotated_back=True, ll=True),
        ),
    )
    note = "A bf16 latent from exact FP8 weights, fp32 accumulation: the gate is 1% relative RMS (the low-M pair's)."

    def __call__(
        self,
        att,
        pos,
        cos_sin,
        wo_a,
        wo_a_scale,
        rotated_back: bool = False,
        sm107_ll: bool = False,
        early_oa: bool = False,
        oa_default_occupancy: bool = False,
        sm103_ll: bool = False,
    ) -> torch.Tensor:
        return _o_a_lowm(
            att, pos, cos_sin, wo_a, wo_a_scale, True, rotated_back, sm107_ll, early_oa,
            oa_default_occupancy, sm103_ll,
        )  # fmt: skip

    def reference(
        self, att, pos, cos_sin, wo_a, wo_a_scale, rotated_back=False, sm107_ll=False,
        early_oa=False, oa_default_occupancy=False, sm103_ll=False,
    ) -> torch.Tensor:  # fmt: skip
        """`sm107_ll`, `sm103_ll`, `early_oa` and `oa_default_occupancy` pick a kernel form: ignored here."""
        return _o_a_reference(att, pos, cos_sin, wo_a, wo_a_scale, rotated_back).to(torch.bfloat16)

    def is_valid(
        self, att, pos, cos_sin, wo_a, wo_a_scale, rotated_back=False, sm107_ll=False,
        early_oa=False, oa_default_occupancy=False, sm103_ll=False,
    ) -> None:  # fmt: skip
        assert not early_oa or rotated_back, "the early O-A reads an input already rotated back"
        g, r, d = wo_a.shape
        assert att.dtype == torch.bfloat16 and att.stride(-1) == 1 and att.shape[1] == g * d
        m = att.shape[0]
        assert 0 < m <= SMALL_M_ROWS and d % _HEAD_DIM == 0
        assert pos.dtype == torch.int32 and pos.shape == (m,) and pos.is_contiguous()
        assert cos_sin.dtype == torch.float32 and cos_sin.is_contiguous() and cos_sin.shape[1] == 64
        assert wo_a.dtype == torch.float8_e4m3fn and wo_a.is_contiguous() and r % _BLOCK == 0
        if wo_a_scale.dtype == torch.uint8:
            assert wo_a_scale.shape == (g, r, d // 32)
        else:
            assert wo_a_scale.dtype == torch.float32
            assert wo_a_scale.shape == (g, r // _BLOCK, d // _BLOCK)
        assert wo_a_scale.is_contiguous() and wo_a_scale.device == wo_a.device


class Csa2OProjectionFp8In(OpWrapper):
    """Project rotated E4M3 [G,M,D] with FP32 1x128 input scales and an MXFP8 latent.
    O-A uses swizzled K32 codes on SM107 and block-128 multipliers on SM103."""

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS = (
        Cell(
            why="K32 context with padded FP32 scale rows",
            spec=dict(m=129, g=8, r=1024, d=4096, n=5120, k32=True),
        ),
        Cell(
            why="K32 context with token-major scales",
            spec=dict(m=1023, g=8, r=1024, d=4096, n=5120, k32=True, token_major=True),
        ),
        Cell(why="dep2 context step of 300 rows", spec=dict(m=300, g=8, r=1024, d=4096, n=5120)),
        Cell(
            why="dep2 context chunk of 4097 rows (scale rows padded)",
            spec=dict(m=4097, g=8, r=1024, d=4096, n=5120),
        ),
    )
    note = (
        "The latent is MXFP8 between O-A and O-B: gate 3% relative "
        "RMS against the fp32 product of the dequantized input."
    )

    def __call__(
        self, data, scale, wo_a, wo_a_scale, wo_b, wo_b_sw, alpha, out=None, *, wo_a_mx=None
    ) -> torch.Tensor:
        """`out`: a contiguous bf16 `[M, N]` that receives the result (returned), as stock's `out` of the O-B GEMM."""
        from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import (
            grouped_output_block128_mxfp8,
        )

        if wo_a_scale.dtype == torch.uint8:
            if not IS_CUTLASS_DSL_RUBIN_AVAILABLE or wo_a_mx is None:
                raise ValueError("K32 O-A needs the Rubin CuTe DSL and swizzled weight scales")
            latent, latent_scale = grouped_output_native_mxfp8(data, scale, wo_a, wo_a_mx)
        else:
            latent, latent_scale = grouped_output_block128_mxfp8(data, scale, wo_a, wo_a_scale)
        return _quantized_gemm(latent, latent_scale, wo_b, wo_b_sw, alpha, out)

    def reference(
        self,
        data,
        scale,
        wo_a,
        wo_a_scale,
        wo_b,
        wo_b_sw,
        alpha,
        out=None,
        *,
        wo_a_mx=None,
        wo_b_scale=None,
    ) -> torch.Tensor:
        """Compute both projections in FP32 from the unswizzled weight scales."""
        g, m, d = data.shape
        x = data.float() * scale[:, :, :m].permute(0, 2, 1).repeat_interleave(_BLOCK, 2)
        w = _dequant_o_a(wo_a, wo_a_scale)
        with true_fp32_matmul():
            latent = torch.einsum("gmd,grd->mgr", x, w).reshape(m, -1)
            return (latent @ _dequant(wo_b, wo_b_scale).t()).to(torch.bfloat16)

    def is_valid(
        self, data, scale, wo_a, wo_a_scale, wo_b, wo_b_sw, alpha, out=None, *, wo_a_mx=None
    ) -> None:
        g, m, d = data.shape
        r = wo_a.shape[1]
        assert data.dtype == torch.float8_e4m3fn and data.is_contiguous() and m > 0
        scale_rows = (m + 3) // 4 * 4
        assert scale.dtype == torch.float32 and scale.shape == (g, d // _BLOCK, scale_rows)
        assert scale.is_contiguous() or (
            wo_a_scale.dtype == torch.uint8
            and d % 512 == 0
            and scale.stride() == (scale_rows * (d // _BLOCK), 1, d // _BLOCK)
        )
        assert (
            wo_a.dtype == torch.float8_e4m3fn and wo_a.shape == (g, r, d) and wo_a.is_contiguous()
        )
        _check_o_a_scales(wo_a, wo_a_scale, wo_a_mx)
        assert r % (256 if wo_a_scale.dtype == torch.uint8 else _BLOCK) == 0 and d % _BLOCK == 0
        assert (
            wo_b.dtype == torch.float8_e4m3fn
            and wo_b.shape[1] == g * r
            and alpha.dtype == torch.float32
        )


csa2_o_projection = Csa2OProjection()
csa2_o_a_lowm = Csa2OALowm()
csa2_o_projection_fp8_in = Csa2OProjectionFp8In()


class Csa2OAMxfp8(OpWrapper):
    """Inverse RoPE and the grouped MXFP8 O-A of `csa2_o_projection` without its O-B: the MXFP8 latent the O-B GEMM
    would read, for a fused O-B consumer (`ob_mhc_kplane`); grouped steps only (more than `SMALL_M_ROWS` rows)."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = (
        Cell(
            why="dep16 SM107 decode of 48 rows: a bf16 attention output",
            spec=dict(m=48, g=8, r=1024, d=4096, n=5120, k32=True),
        ),
        Cell(
            why="dep16 SM107 MID decode of 255 rows: the sparse decode's MXFP8 O-A input",
            spec=dict(m=255, g=8, r=1024, d=4096, n=5120, k32=True, prequantized=True),
        ),
        Cell(
            why="dep16 SM107 decode of 276 rows: a bf16 attention output",
            spec=dict(m=276, g=8, r=1024, d=4096, n=5120, k32=True),
        ),
    )
    note = "The O-A half of `csa2_o_projection` (same kernels and latent quantization); the latent is MXFP8."

    def __call__(
        self,
        att: torch.Tensor,
        pos: torch.Tensor,
        cos_sin: torch.Tensor,
        wo_a: torch.Tensor,
        wo_a_scale: torch.Tensor,
        wo_a_mx: torch.Tensor,
        alpha: torch.Tensor,
        att_mxfp8: tuple = None,
        early_release: bool = False,
    ) -> tuple:
        """`att_mxfp8`: the sparse decode's MXFP8 O-A input (`att` unread, may be None); `early_release`: the
        grouped GEMM's `early_release` (every reader of the latent waits for it first)."""
        from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import (
            grouped_output_mxfp8,
        )

        g, _, d = wo_a.shape
        if att_mxfp8 is not None:
            m = att_mxfp8[0].shape[1]
            if att is None:  # nothing reads it: one cached NaN row broadcast, as the engine passes
                att = _nan_row(wo_a.device, g * d).expand(m, g * d)
            got = grouped_output_mxfp8(
                att,
                pos,
                cos_sin,
                wo_a,
                wo_a_mx,
                alpha,
                quantize_output=True,
                prequantized=att_mxfp8,
                early_release=early_release,
            )
        else:
            got = grouped_output_mxfp8(
                att,
                pos,
                cos_sin,
                wo_a,
                wo_a_mx,
                alpha,
                quantize_output=True,
                early_release=early_release,
            )
        if got is None:
            raise RuntimeError(
                "the grouped MXFP8 O-A GEMM must be compiled by an eager step before a graph capture"
            )
        return got

    def reference(
        self,
        att,
        pos,
        cos_sin,
        wo_a,
        wo_a_scale,
        wo_a_mx,
        alpha,
        att_mxfp8=None,
        early_release=False,
    ) -> torch.Tensor:
        """The fp32 latent `[M, G * R]` of the inverse-rotated output with the dequantized O-A (unquantized)."""
        g, r, d = wo_a.shape
        if att_mxfp8 is None:
            m = att.shape[0]
            table = torch.stack([cos_sin[:, :32], cos_sin[:, 32:]], dim=-1)
            x = att.view(m, g * d // _HEAD_DIM, _HEAD_DIM)
            x = csa2_rope_tail.reference(x, table, pos, 64, True).reshape(m, g, d).float()
        else:
            data, scales = att_mxfp8
            m = data.shape[1]
            tiles = scales.view(g, -1, d // 128, 32, 4, 4)
            codes = tiles.permute(0, 1, 4, 3, 2, 5).reshape(g, -1, d // 32)[:, :m]
            x = _dequant(data.flatten(0, 1), codes.flatten(0, 1)).view(g, m, d).transpose(0, 1)
        w = _dequant_o_a(wo_a, wo_a_scale)
        with true_fp32_matmul():
            return torch.einsum("mgd,grd->mgr", x, w).reshape(m, g * r)

    def is_valid(
        self,
        att,
        pos,
        cos_sin,
        wo_a,
        wo_a_scale,
        wo_a_mx,
        alpha,
        att_mxfp8=None,
        early_release=False,
    ) -> None:
        g, r, d = wo_a.shape
        if att_mxfp8 is not None:
            data, scales = att_mxfp8
            assert (
                data.dtype == torch.float8_e4m3fn
                and data.dim() == 3
                and data.shape[0] == g
                and data.shape[2] == d
            )
            assert scales.dtype == torch.uint8 and scales.numel() == g * (
                -(-data.shape[1] // 128) * 128
            ) * (d // 32)
            m = data.shape[1]
        else:
            assert att.dtype == torch.bfloat16 and att.stride(-1) == 1 and att.shape[1] == g * d
            m = att.shape[0]
        assert m > SMALL_M_ROWS and d % _HEAD_DIM == 0
        assert pos.dtype == torch.int32 and pos.shape == (m,) and pos.is_contiguous()
        assert cos_sin.dtype == torch.float32 and cos_sin.is_contiguous() and cos_sin.shape[1] == 64
        assert (
            wo_a.dtype == torch.float8_e4m3fn
            and wo_a.is_contiguous()
            and r % _BLOCK == 0
            and d % _BLOCK == 0
        )
        _check_o_a_scales(wo_a, wo_a_scale, wo_a_mx)
        assert alpha.dtype == torch.float32


csa2_o_a_mxfp8 = Csa2OAMxfp8()
