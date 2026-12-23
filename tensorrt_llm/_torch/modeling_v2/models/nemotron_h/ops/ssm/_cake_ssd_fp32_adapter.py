# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit Cake SSD runners for Ultra BF16 I/O and FP32 carried/final state."""

import torch
from flashinfer.mamba import SSDCombined

HEADS, HEAD_DIM, GROUPS, STATE_DIM = 256, 64, 8, 128
TEP4_HEADS, TEP4_GROUPS = 64, 2
CHUNK_SIZE, MAX_TOKENS = 128, 16384


class CakeSsdRunners:
    """Own one engine's FlashInfer workspaces until that engine releases its graphs."""

    def __init__(self) -> None:
        self._plans: dict[tuple[int, int, bool, int], SSDCombined] = {}

    def get(
        self, device_index: int, stream: int, has_initial_states: bool, heads: int = HEADS
    ) -> SSDCombined:
        key = (device_index, stream, has_initial_states, heads)
        if key not in self._plans:
            self._plans[key] = _make_runner(device_index, has_initial_states, heads)
        return self._plans[key]


def _make_runner(device_index: int, has_initial_states: bool, heads: int) -> SSDCombined:
    with torch.cuda.device(device_index):
        return SSDCombined(
            chunk_size=CHUNK_SIZE,
            nheads=heads,
            headdim=HEAD_DIM,
            dstate=STATE_DIM,
            ngroups=TEP4_GROUPS if heads == TEP4_HEADS else GROUPS,
            io_dtype=torch.bfloat16,
            state_dtype=torch.float32,
            has_d=True,
            d_has_hdim=False,
            has_initial_states=has_initial_states,
            has_varlen=True,
            has_z=False,
            seq_idx_dtype=torch.int32,
            backend="cake",
        )


def launch_cake_ssd_fp32(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_states: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
    out: torch.Tensor,
    runners: CakeSsdRunners,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the public SSDCombined Cake backend with no state or D conversion."""
    tokens = x.shape[1] if x.ndim == 4 else 0
    heads = x.shape[2] if x.ndim == 4 else 0
    if (
        heads not in (TEP4_HEADS, HEADS)
        or x.shape != (1, tokens, heads, HEAD_DIM)
        or not 1 <= tokens <= MAX_TOKENS
    ):
        raise ValueError(f"x must have shape [1, T, 64 or 256, 64], 1 <= T <= {MAX_TOKENS}")
    groups = TEP4_GROUPS if heads == TEP4_HEADS else GROUPS
    bf16 = (x, B, C, D, out)
    if any(tensor.dtype != torch.bfloat16 for tensor in bf16):
        raise ValueError("x/B/C/D/out must be BF16; FP32 D is not silently converted")
    if B.shape != (1, tokens, groups, STATE_DIM) or C.shape != B.shape:
        raise ValueError(f"B/C must have shape [1, T, {groups}, 128]")
    if dt.shape != (1, tokens, heads) or dt.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"dt must be BF16 or FP32 with shape [1, T, {heads}]")
    if A.shape != (heads,) or A.dtype != torch.float32:
        raise ValueError(f"A must be FP32 [{heads}]")
    if D.shape != (heads,):
        raise ValueError(f"D must be BF16 [{heads}]")
    if dt_bias.shape != (heads,) or dt_bias.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"dt_bias must be BF16 or FP32 [{heads}]")
    if (
        cu_seqlens.ndim != 1
        or cu_seqlens.numel() < 2
        or cu_seqlens.dtype != torch.int32
        or not cu_seqlens.is_contiguous()
    ):
        raise ValueError("cu_seqlens must be contiguous INT32 [num_sequences + 1]")
    sequences = cu_seqlens.numel() - 1
    if initial_states is not None and (
        initial_states.shape != (sequences, heads, HEAD_DIM, STATE_DIM)
        or initial_states.dtype != torch.float32
        or not initial_states.is_contiguous()
    ):
        raise ValueError(
            f"initial_states must be contiguous FP32 [num_sequences, {heads}, 64, 128]"
        )
    if out.shape != x.shape or not out.is_contiguous():
        raise ValueError("out must be contiguous BF16 with x's token-major shape")
    tensors = (x, dt, A, B, C, D, dt_bias, cu_seqlens, out)
    if initial_states is not None:
        tensors += (initial_states,)
    if not x.is_cuda or any(tensor.device != x.device for tensor in tensors):
        raise ValueError("all tensors must be on x's CUDA device")
    device_index = x.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    stream = int(torch.cuda.current_stream(x.device).cuda_stream)
    runner = runners.get(device_index, stream, initial_states is not None, heads)
    output, final = runner.run(
        x,
        dt,
        A,
        B,
        C,
        D=D,
        dt_bias=dt_bias,
        dt_softplus=True,
        dt_limit=(0.0, float("inf")),
        initial_states=initial_states,
        cu_seqlens=cu_seqlens,
        out=out,
        return_final_states=True,
    )
    if final is None or final.dtype != torch.float32:
        raise RuntimeError("Cake SSD did not return the requested FP32 final state")
    return output, final
