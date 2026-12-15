# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MLA context attention (``kernels/mla/mla_context_fmha``, the CuTe DSL FMHA vendored from FlashInfer)."""

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ...kernels.mla.mla_context_fmha import mla_context_fmha as _mla_context_fmha
from ...kernels.mla.mla_context_fmha import supported


class MlaContextFmha(OpWrapper):
    """Write ``o[t, h] = softmax(q[t, h] . k[s, h]^T * softmax_scale) v[s, h]`` over the tokens ``s <= t`` of the
    same sequence (``cu_seqlens``, shared by q and kv); in place, returns None.

    ``q``, ``k`` [T, H, 192], ``v``, ``o`` [T, H, 128], all contiguous bf16; ``cu_seqlens`` int32 [B + 1] on the
    device, ``max_seqlen`` the host maximum of the lengths.
    """

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(why="one-token prompt", spec=dict(lens=(1,), contrast=None)),
        Cell(
            why="ragged prefill of six prompts",
            spec=dict(lens=(100, 1000, 3000, 64, 1, 4097), contrast=None),
        ),
        Cell(why="prompts across tile edges", spec=dict(lens=(63, 65, 128), contrast=None)),
        Cell(why="8K prompt (ISL 8K)", spec=dict(lens=(8192,), contrast=None)),
        *(
            Cell(
                why=f"8K prompt, peaked attention: a k_pe ramp of {ramp} rescales O on almost every KV tile",
                spec=dict(lens=(8192,), contrast=ramp),
            )
            for ramp in (4.0, 16.0)
        ),
    )
    note = """
    The kernel is FlashInfer's Blackwell CuTe DSL FMHA (``kernels/mla/context_fmha``) with the st.global epilogue
    and SM107 tuning: four K/V stages, softmax / correction register split 200 / 80, and ``rescale_threshold`` 0 so
    O is rescaled whenever a row maximum grows. Causal mask, no cached prefix: q and kv share ``cu_seqlens``. ``o``
    needs a 32-byte aligned pointer, the inputs 16-byte aligned pointers.
    """

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        o: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        softmax_scale: float,
    ) -> None:
        _mla_context_fmha(q, k, v, o, cu_seqlens, max_seqlen, softmax_scale)

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        o: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        softmax_scale: float,
    ) -> torch.Tensor:
        """fp32 causal attention per sequence, rounded once to bf16 (``o`` and ``max_seqlen`` are not read)."""
        out = torch.empty(v.shape, dtype=torch.float32, device=v.device)
        cu = cu_seqlens.tolist()
        heads = q.shape[1]
        chunk = 8
        with true_fp32_matmul():
            for s0, s1 in zip(cu[:-1], cu[1:]):
                n = s1 - s0
                mask = torch.ones(n, n, dtype=torch.bool, device=q.device).triu(1)
                for h0 in range(0, heads, chunk):
                    qh = q[s0:s1, h0 : h0 + chunk].float().transpose(0, 1)
                    kh = k[s0:s1, h0 : h0 + chunk].float().transpose(0, 1)
                    vh = v[s0:s1, h0 : h0 + chunk].float().transpose(0, 1)
                    s = torch.matmul(qh, kh.transpose(1, 2)) * softmax_scale
                    s.masked_fill_(mask, float("-inf"))
                    out[s0:s1, h0 : h0 + chunk] = torch.matmul(torch.softmax(s, -1), vh).transpose(
                        0, 1
                    )
        return out.to(v.dtype)

    def is_valid(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        o: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        softmax_scale: float,
    ) -> None:
        assert supported(q, k, v, o), (
            "contiguous bf16 q / k [T, H, 192], v / o [T, H, 128], o 32-byte and the inputs 16-byte aligned"
        )
        lengths = cu_seqlens[1:] - cu_seqlens[:-1]
        assert int(lengths.max()) <= max_seqlen, (
            "max_seqlen sizes the grid; longer rows stay unwritten"
        )


mla_context_fmha = MlaContextFmha()
