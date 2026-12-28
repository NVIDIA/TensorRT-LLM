# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-token causal depthwise conv1d for MTP verify rows, with per-step conv windows saved.

A verify step carries ``T = draft_len + 1`` rows per request. This op convolves them in one launch against
the request's committed window (``conv_state``) and writes the window after every row into
``intermediate_conv_window``. ``conv_state`` itself is advanced past all ``T`` rows (as if every draft were
accepted); the cache manager's ``update_mamba_states`` then restores the window of the last accepted row from
``intermediate_conv_window``.

Per-rank (TP4) shape: q|k|v = 2560 channels, width 4, ``conv_state`` ``[slots, 2560, 3]``,
``intermediate_conv_window`` ``[rows, T, 2560, 3]`` (the layer cache's buffer).

Call signature::

    causal_conv1d_verify(x, conv_state, weight, conv_state_indices, intermediate_conv_window,
                         intermediate_state_indices) -> y

``x`` ``[N, 2560, T]`` (``transpose(1, 2)`` of the token-major rows is fine; read only), ``weight``
``[2560, 4]``, both ``conv_state_indices`` and ``intermediate_state_indices`` int32 ``[N]``. Returns
``y`` ``[N, 2560, T]``, SiLU applied.
"""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ._causal_conv1d_triton import causal_conv1d_update as _conv_update

CONV_DIM, WIDTH = 2560, 4


def _cell(why: str, n: int, t: int) -> Cell:
    return Cell(why=why, spec=dict(n=n, t=t))


class CausalConv1dVerify(OpWrapper):
    ARCHS = frozenset({Arch.SM_120})

    CELLS: tuple[Cell, ...] = (
        _cell("one request, MTP-3 verify (T=4)", 1, 4),
        _cell("four requests, MTP-3 verify", 4, 4),
        _cell("eight requests, MTP-3 verify", 8, 4),
        _cell("two requests, T=2", 2, 2),
        _cell("two requests, DFlash-7 verify (T=8)", 2, 8),
    )

    note = """
    Metadata consumed: `conv_state_indices` (the requests' state slots), `intermediate_state_indices` (their rows in
    the layer cache's intermediate window buffer: arange(N) for the manager's batch-scoped buffer).
    Preconditions: width 4, distinct live slots, `intermediate_conv_window` ``[>= N, T, dim, 3]``.
    Numerics: bf16 output within the default band of the fp64 sequential reference; the saved windows are exact
    (they hold inputs); `conv_state` ends at the window after the last row.
    """

    def __call__(
        self,
        x: torch.Tensor,
        conv_state: torch.Tensor,
        weight: torch.Tensor,
        conv_state_indices: torch.Tensor,
        intermediate_conv_window: torch.Tensor,
        intermediate_state_indices: torch.Tensor,
        **launch_kwargs,
    ) -> torch.Tensor:
        return _conv_update(
            x,
            conv_state,
            weight,
            None,
            True,
            conv_state_indices=conv_state_indices,
            intermediate_conv_window=intermediate_conv_window,
            intermediate_state_indices=intermediate_state_indices,
            hoist_x=True,
            **launch_kwargs,
        )

    def reference(
        self,
        x: torch.Tensor,
        conv_state: torch.Tensor,
        weight: torch.Tensor,
        conv_state_indices: torch.Tensor,
        intermediate_conv_window: torch.Tensor,
        intermediate_state_indices: torch.Tensor,
        **launch_kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`(y, windows)`: fp64 sequential taps (one rounding) and the window ``[N, T, dim, 3]`` after each row."""
        n, dim, t = x.shape
        dt = torch.float64
        y = torch.empty_like(x)
        windows = torch.empty(n, t, dim, weight.shape[1] - 1, dtype=x.dtype, device=x.device)
        for r, slot in enumerate(conv_state_indices.tolist()):
            hist = torch.cat([conv_state[slot], x[r]], dim=1)  # [dim, 3 + T]
            for j in range(t):
                win = hist[:, j : j + weight.shape[1]].to(dt)
                acc = (weight.to(dt) * win).sum(-1)
                acc = acc * torch.sigmoid(acc)
                y[r, :, j] = acc.to(x.dtype)
                windows[r, j] = hist[:, j + 1 : j + weight.shape[1]]
        return y, windows

    def is_valid(
        self,
        x,
        conv_state,
        weight,
        conv_state_indices,
        intermediate_conv_window,
        intermediate_state_indices,
        **kw,
    ) -> None:
        assert weight.shape[1] == WIDTH, "width 4"
        live = conv_state_indices.tolist()
        assert len(set(live)) == len(live), "two rows naming one slot race on its window"
        assert intermediate_conv_window.shape[1] >= x.shape[2], (
            "window buffer shorter than the step"
        )


causal_conv1d_verify = CausalConv1dVerify()
