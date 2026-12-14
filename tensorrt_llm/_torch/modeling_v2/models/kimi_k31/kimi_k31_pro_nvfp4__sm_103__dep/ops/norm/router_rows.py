# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Post-attention residual, normalized BF16 input and its exact FP32 router input."""

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ....kernels.norm.attn_res import run_attn_res
from ....ops.norm.attn_res_add_rmsnorm import k31_attn_res_add_rmsnorm
from ....ops.norm.attn_res_rmsnorm import k31_attn_res_rmsnorm
from ....ops.norm.rubin_attn_res_add_rmsnorm_persistent_x import AttnResX


class Dep24RouterRows(OpWrapper):
    ARCHS = frozenset({Arch.SM_103})
    CELLS = tuple(
        Cell(why=f"Verify router rows at {m}", spec=dict(rows=m, hidden=7168))
        for m in (*range(6, 97, 6), *range(126, 192, 6))
    )
    note = "The router reads the exact FP32 widening of the stored BF16 result."

    def is_valid(self, prefix, addend, bank, rw, nw, ow, eps, oe):
        rows, hidden = prefix.shape
        assert (
            (rows in range(6, 97, 6) or rows in range(126, 192, 6))
            and hidden == 7168
            and prefix.dtype == torch.bfloat16
        )
        assert 1 <= bank.shape[0] <= 8 and bank.shape[1:] == prefix.shape
        assert all(
            t.device == prefix.device
            and t.is_contiguous()
            and t.dtype == prefix.dtype
            and t.data_ptr() % 16 == 0
            for t in (prefix, bank, rw, nw, ow)
        )
        assert prefix.is_cuda and all(t.numel() == hidden for t in (rw, nw, ow))
        assert addend is None or (
            addend.shape == prefix.shape
            and addend.device == prefix.device
            and addend.dtype == prefix.dtype
            and addend.is_contiguous()
            and addend.data_ptr() % 16 == 0
        )

    def __call__(self, prefix, addend, bank, rw, nw, ow, eps, oe):
        y = torch.empty_like(prefix)
        yf = torch.empty_like(prefix, dtype=torch.float32)
        updated = torch.empty_like(prefix) if addend is not None else prefix
        run_attn_res(
            prefix,
            (addend,) if addend is not None else (),
            bank,
            rw,
            nw,
            ow,
            eps,
            oe,
            y,
            updated if addend is not None else None,
            wide_out=yf,
        )
        return AttnResX(updated, y, yf, None, None)

    def reference(self, prefix, addend, bank, rw, nw, ow, eps, oe):
        if addend is None:
            updated = prefix
            y = k31_attn_res_rmsnorm.reference(prefix, bank, rw, nw, ow, eps, oe)
        else:
            updated, y = k31_attn_res_add_rmsnorm.reference(
                prefix, addend, bank, rw, nw, ow, eps, oe
            )
        return AttnResX(updated, y, y.float(), None, None)


dep24_router_rows = Dep24RouterRows()
