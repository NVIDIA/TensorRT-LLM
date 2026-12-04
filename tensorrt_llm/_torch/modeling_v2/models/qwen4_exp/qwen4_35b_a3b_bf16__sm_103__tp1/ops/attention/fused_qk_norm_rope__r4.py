# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-head QK RMS norm followed by RoPE, in place on a packed qkv buffer.

qwen4_35b_a3b_bf16's local variant of `catalog/attention/fused_qk_norm_rope`: the same op and
contract, with this target's cells in its test
(`.../qwen4_35b_a3b_bf16__sm_103__tp1/ops/attention/test_modeling_v2_fused_qk_norm_rope__r4.py`).
"""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper


class FusedQkNormRope(OpWrapper):
    """In place on `qkv`: RMS-norm the q and k heads, then rotate them.
    Returns `qkv` -- the same buffer, mutated and handed back so a call site
    can show what it touched without allocating.

    The v heads are not touched. `qkv` is one `[num_tokens, (Hq + Hk + Hv) *
    head_dim]` buffer, which is the layout the fused projection already
    produces, so nothing is split or copied. The norm is `rmsnorm(x) * w`, or
    the Gemma form `rmsnorm(x) * (1 + w)` with `use_gemma`; it covers the whole
    head, the rotation only its first `rotary_dim` dims. With `use_mrope`,
    `position_ids` is `[3, T]` and rotary pair `j` takes its position from row 1
    when `j % 3 == 1 and j < 3 * mrope_section1`, from row 2 when
    `j % 3 == 2 and j < 3 * mrope_section2`, from row 0 otherwise -- the
    interleaved mRoPE layout. The caller owns the QKV projection before the
    call and the KV-cache append and attention after it.
    """

    ARCHS = frozenset({Arch.SM_103})

    #: Positions the rotation is certified below; `is_valid` refuses the rest (see `note`).
    MAX_POSITION = 32768

    # gpt-oss-120b's default target asks for the RoPE half only:
    # `is_qk_norm=False`, neox pairing, and YaRN-blended frequencies. 64 query
    # heads, 8 key and 8 value, head_dim 64, all of which the cells carry
    # because the op reads them as scalars rather than deriving them. Under
    # attention TP each rank sees its own share of the heads.
    GPT_OSS = dict(
        num_heads_q=64,
        num_heads_k=8,
        num_heads_v=8,
        head_dim=64,
        rotary_dim=64,
        base=150000.0,
        is_neox=True,
        is_qk_norm=False,
        # The checkpoint's YaRN correction range, from beta_fast=32 /
        # beta_slow=1 over its original 4096-token context.
        factor=32.0,
        low=8.0,
        high=18.0,
        attention_factor=1.0,
    )

    CELLS: tuple[Cell, ...] = (
        Cell(why="decode: one token", spec=dict(tokens=1, **GPT_OSS)),
        Cell(why="prefill-shaped batch", spec=dict(tokens=2048, **GPT_OSS)),
        Cell(
            why="a token count that is not a multiple of any tile",
            spec=dict(tokens=37, **GPT_OSS),
        ),
    )

    note = """
    Source: `torch.ops.trtllm.fused_qk_norm_rope`, registered from C++
    (`cpp/tensorrt_llm/thop/fusedQKNormRopeOp.cpp`); a compiled-in kernel of the
    engine's wheel, no JIT.

    Certified on sm_103 for qwen4_35b_a3b_bf16 (the test's `TARGET_CELLS`): the
    main attention rope, `is_qk_norm=True, use_gemma=True`, eps 1e-6, norm
    weights over the checkpoint's range (w in [-1.016, 2.0]), rotary_dim 64 of
    head_dim 256, base 1e7, `is_neox`, unscaled, interleaved mRoPE sections
    11 / 11 with three distinct position rows, 16 q / 2 k heads, on the
    9984-wide fused input-projection row (the 21 heads after k passed as v
    only set the row stride) at 1, 64, 256 and 8192 tokens below position 5124
    and 32768 tokens below 32768, and on the MTP layer's compact q|k|v
    (16/2/2) at 1, 256 and 8192 tokens below 5124 and 32768 tokens below
    32768. Measured over 16 seeds (6 at 8192 tokens): at most one output
    rounding step, 0.0625 at the 8-16 magnitudes `1 + w` up to 3 gives, 1.97
    ulp of the row scale and 0.072 ulp relative RMS. The entry's own gpt-oss
    cells (`is_qk_norm=False`, YaRN) are re-driven here on sm_103 as well.

    Positions at or above `MAX_POSITION` (32768) are refused by `is_valid`:
    the kernel evaluates each angle `position * freq` with the fast
    `__sincosf` intrinsic and derives `freq` from `__log2f` / `exp2f`, and its
    phase drifts linearly with the angle. Over 4096 tokens per range (16/2/2
    heads, text rows; three distinct image rows land within 0.4 ulp of these),
    on the q/k heads' rotated dims, worst element against the token row's
    scale / relative RMS, in bf16 ulp, against `reference`: [0, 5124) 1.88 /
    0.08, [5124, 32768) 1.91 / 0.22, [32768, 131072) 4.67 / 0.65, [131072,
    262144) 8.86 / 1.41, [262144, 524288) 17.9 / 2.8, [524288, 1048576) 34.0 /
    5.5; the phase error reaches 0.14 rad on rotary pair 0, whose frequency is
    exactly 1 so that both sides rotate by the integer position itself -- the
    error is the sin/cos evaluation. The built-in Qwen4Exp attention does not
    call this op for its main rope: `fused_qkv_gemma_rmsnorm_rope_gate` reads
    its fp32 `MRotaryEmbedding` cos|sin table, and at the same inputs stays at
    2.00 ulp of `reference` in every range (0.71 RMS). Against an fp64
    rotation the table is 8.7 ulp out at [524288, 1048576) (0.036 rad, the
    fp32 rounding of `position * inv_freq` that `reference` and transformers
    share) and this kernel 34 ulp (0.14 rad). The release deployment leaves
    max_seq_len unset (1048576), so decode reaches those positions; a target
    serving them needs a table-reading rope or a fixed kernel. The test's
    `test_guard_refuses_positions_past_the_certified_range` re-records the
    kernel and the built-in by range on every run.

    Not certified on this variant: positions at or above 32768 (above); the
    QSA index plane's rope (4 / 1 / 1 heads of 128), certified on the catalog
    entry's test; `is_qk_norm=True` with `use_gemma=False`, `is_neox=False`,
    YaRN together with the norm or with mRoPE. A target that wants one adds
    the cell rather than assuming the path works because the argument exists.

    mRoPE preconditions. `position_ids` is a contiguous int32 `[3, T]`; the op
    rejects a strided view loudly, so an engine's `[3, 1, max_num_tokens]`
    position buffer has to be copied, not only reshaped. A HuggingFace
    `mrope_section` `[s0, s1, s2]` summing to `rotary_dim / 2` is passed as
    `mrope_section1 = s1`, `mrope_section2 = s2`; `s0` is implied. Only the
    interleaved layout exists here -- the contiguous-section variant is a
    different operator, measured ~500x out when wired in its place. Sections
    saturate: at 32 pairs `mrope_section2` 10, 11 and 12 are bit-identical (the
    largest `j % 3 == 2` below 32 is 29), while `mrope_section1` 10 moves pair
    31 back to row 0. Three equal rows reduce bitwise to the plain
    `use_mrope=False` call on that row, so a text batch cannot see a wrong
    split; an image span is where one shows.

    Metadata consumed: none.
    """

    def __call__(
        self,
        qkv: torch.Tensor,
        num_heads_q: int,
        num_heads_k: int,
        num_heads_v: int,
        head_dim: int,
        rotary_dim: int,
        eps: float,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        base: float,
        is_neox: bool,
        position_ids: torch.Tensor,
        factor: float = 1.0,
        low: float = 0.0,
        high: float = 0.0,
        attention_factor: float = 1.0,
        is_qk_norm: bool = True,
        use_gemma: bool = False,
        use_mrope: bool = False,
        mrope_section1: int = 0,
        mrope_section2: int = 0,
    ) -> torch.Tensor:
        """Writes `qkv` in place and returns it -- the op destroys the q/k
        heads' prior contents, so a caller that wants them has to have kept
        its own copy beforehand."""
        torch.ops.trtllm.fused_qk_norm_rope(
            qkv,
            num_heads_q,
            num_heads_k,
            num_heads_v,
            head_dim,
            rotary_dim,
            eps,
            q_weight,
            k_weight,
            base,
            is_neox,
            position_ids,
            factor,
            low,
            high,
            attention_factor,
            is_qk_norm,
            use_gemma,
            use_mrope,
            mrope_section1,
            mrope_section2,
        )
        return qkv

    def reference(
        self,
        qkv: torch.Tensor,
        num_heads_q: int,
        num_heads_k: int,
        num_heads_v: int,
        head_dim: int,
        rotary_dim: int,
        eps: float,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        base: float,
        is_neox: bool,
        position_ids: torch.Tensor,
        factor: float = 1.0,
        low: float = 0.0,
        high: float = 0.0,
        attention_factor: float = 1.0,
        is_qk_norm: bool = True,
        use_gemma: bool = False,
        use_mrope: bool = False,
        mrope_section1: int = 0,
        mrope_section2: int = 0,
    ) -> torch.Tensor:
        """The buffer the op writes back, fp32 throughout.

        Returns rather than mutates so a cell can drive both sides from the
        same input; the in-place write is what `__call__` does.
        """
        num_heads = num_heads_q + num_heads_k + num_heads_v
        x = qkv.float().view(-1, num_heads, head_dim).clone()
        half = rotary_dim // 2
        inv_freq = self._inv_freq(rotary_dim, base, factor, low, high, qkv.device)

        if use_mrope:
            angle = position_ids.float()[:, :, None] * inv_freq  # [3, T, half]
            cos, sin = angle.cos(), angle.sin()

            def pick(c: torch.Tensor) -> torch.Tensor:
                out = c[0].clone()
                out[:, 1 : mrope_section1 * 3 : 3] = c[1][:, 1 : mrope_section1 * 3 : 3]
                out[:, 2 : mrope_section2 * 3 : 3] = c[2][:, 2 : mrope_section2 * 3 : 3]
                return out

            cos, sin = pick(cos), pick(sin)
        else:
            angle = position_ids.float()[:, None] * inv_freq  # [T, half]
            cos, sin = angle.cos(), angle.sin()
        cos = cos[:, None, :] * attention_factor
        sin = sin[:, None, :] * attention_factor

        for start, count, weight in (
            (0, num_heads_q, q_weight.float()),
            (num_heads_q, num_heads_k, k_weight.float()),
        ):
            h = x[:, start : start + count, :]
            if is_qk_norm:
                h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
                h = h * ((1.0 + weight) if use_gemma else weight)
            r = h[..., :rotary_dim]
            if is_neox:
                x1, x2 = r[..., :half], r[..., half:]
                rotated = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
            else:
                x1, x2 = r[..., ::2], r[..., 1::2]
                rotated = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(
                    -2
                )
            x[:, start : start + count, :] = torch.cat([rotated, h[..., rotary_dim:]], -1)
        return x.view(qkv.shape[0], -1).to(qkv.dtype)

    @staticmethod
    def _inv_freq(
        rotary_dim: int, base: float, factor: float, low: float, high: float, device
    ) -> torch.Tensor:
        """YaRN-blended inverse frequencies; plain RoPE when factor == 1."""
        j = torch.arange(rotary_dim // 2, dtype=torch.float32, device=device)
        pos_freqs = base ** (2.0 * j / rotary_dim)
        inv_extrapolation = 1.0 / pos_freqs
        inv_interpolation = 1.0 / (factor * pos_freqs)
        if high == low:
            high = high + 0.001  # the kernel guards the ramp singularity the same way
        ramp = ((j - low) / (high - low)).clamp(0.0, 1.0)
        extrapolation = 1.0 - ramp
        return inv_interpolation * (1.0 - extrapolation) + inv_extrapolation * extrapolation

    def is_valid(
        self,
        qkv: torch.Tensor,
        num_heads_q: int,
        num_heads_k: int,
        num_heads_v: int,
        head_dim: int,
        rotary_dim: int,
        eps: float,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        base: float,
        is_neox: bool,
        position_ids: torch.Tensor,
        *unused_args: object,
        **unused_kwargs: object,
    ) -> None:
        # `eps`, `q_weight`, `k_weight`, `base` and `is_neox` are named though
        # nothing here reads them: they mirror `__call__`, and gpt-oss passes
        # them by keyword.
        #
        # The op reads the head counts as scalars and addresses qkv from
        # data_ptr(); a width that disagrees with them is read as whatever the
        # counts say and the heads silently come out shifted.
        expected = (num_heads_q + num_heads_k + num_heads_v) * head_dim
        assert qkv.shape[-1] == expected, (
            f"qkv's last dim must be (Hq + Hk + Hv) * head_dim = {expected}; got "
            f"{qkv.shape[-1]}. The op trusts the counts and reads the buffer flat"
        )
        assert qkv.is_contiguous(), "qkv must be contiguous; the op writes it through data_ptr()"
        assert rotary_dim <= head_dim, (
            f"rotary_dim ({rotary_dim}) exceeds head_dim ({head_dim}); the rotation "
            "would read past the end of each head"
        )
        assert rotary_dim % 2 == 0, f"rotary_dim must be even to pair; got {rotary_dim}"
        assert position_ids.shape[-1] == qkv.shape[0], (
            f"one position per token: {position_ids.shape[-1]} ids for {qkv.shape[0]} tokens"
        )
        # The fast sincos's phase drifts with the angle: 34 ulp of the row scale off
        # `reference` toward position 1048576, where an fp32 cos|sin table stays at 2.
        top = int(position_ids.max()) if position_ids.numel() else 0
        assert top < self.MAX_POSITION, (
            f"position {top} is past the certified {self.MAX_POSITION}: the kernel's fast "
            "sincos drifts off the rotation there (see the entry's note)"
        )


fused_qk_norm_rope = FusedQkNormRope()
