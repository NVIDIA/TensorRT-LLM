# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU invariant and SM103 GPU tests for the Kimi K3.1 CuTe DSL W4A8 routed-expert entry."""

import zlib
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

if not IS_CUTLASS_DSL_AVAILABLE:
    pytest.skip("the W4A8 CuTe DSL MoE requires the CuTe DSL", allow_module_level=True)

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe import (  # noqa: E402, E501
    w4a8_moe_gemm as gemm_mod,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe.moe_finalize import (  # noqa: E402, E501
    run_moe_finalize,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.moe.w4a8_moe_cute import (  # noqa: E402, E501
    k31_w4a8_moe_cute,
    max_tiles_for,
    moe_workspace_bytes,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.moe.w4a8_moe_runner import (  # noqa: E402, E501
    HIDDEN,
    k31_w4a8_moe_runner,
)

__extra_import_path__ = ["../../../..", ".", "../.."]
from _k31_utils import on_sm, sample_cells  # noqa: E402 — needs the path declared above
from _validating import validating  # noqa: E402 — needs the path declared above
from _w4a8_moe_inputs import (  # noqa: E402 — needs the path declared above
    runner_args,
    w4a8_operands,
)

op = k31_w4a8_moe_cute
_SM103_ONLY = on_sm(
    103,
    reason="the W4A8 CuTe DSL MoE is certified on SM 10.3, where the MXFP4 targets call it",
)

CELLS = sample_cells(op.CELLS, size_key="rows")[:2]
LEAN_CELLS = tuple(c for c in op.CELLS if c.spec.get("valid_inter") is not None)


def _fill_padded_inter(a: dict, valid_inter: int, value: int) -> None:
    """Fill the padded intermediate slice ``[valid_inter, inter)`` of all four weight/scale tensors."""
    inter = a["gemm1_weights"].shape[1] // 2
    if valid_inter >= inter:
        return
    a["gemm1_weights"][:, 2 * valid_inter :, :].fill_(value)
    a["gemm1_weights_scale"][:, 2 * valid_inter :, :].fill_(value)
    a["gemm2_weights"][:, :, valid_inter // 2 :].fill_(value)
    local = a["gemm2_weights_scale"].shape[0]
    cols = inter // 32
    valid_cols = valid_inter // 32
    # 128x4 interleaved layout: [local, hidden // 128, cols // 4, 32, 4, 4]
    w2_sf = a["gemm2_weights_scale"].view(local, HIDDEN // 128, cols // 4, 32, 4, 4)
    for c in range(valid_cols, cols):
        w2_sf[:, :, c // 4, :, :, c % 4].fill_(value)


def _build(spec, seed):
    """``k31_w4a8_moe_cute``'s arguments for one rank of ``spec``: ``w4a8_operands`` with the rank
    owning local experts [0, local), and a zeroed workspace."""
    rows, local, inter, n_tile = spec["rows"], spec["local"], spec["inter"], spec["n_tile"]
    valid_inter = spec.get("valid_inter")
    ws = torch.zeros(
        moe_workspace_bytes(
            max_tiles_for(rows, local, n_tile), inter, n_tile, valid_inter=valid_inter
        ),
        dtype=torch.uint8,
        device="cuda",
    )
    operands = w4a8_operands(rows, local, inter, seed)
    if valid_inter is not None and valid_inter < inter:
        _fill_padded_inter(operands, valid_inter, 0)
    return dict(
        operands,
        local_expert_offset=0,
        local_num_experts=local,
        n_tile=n_tile,
        workspace=ws,
        finalize=bool(spec.get("finalize", True)),
        pair=bool(spec.get("pair", False)),
        valid_inter=valid_inter,
    )


def _finalize(out, a: dict, rows: int) -> torch.Tensor:
    if a["finalize"]:
        return out
    y, w, e2p = out
    final = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=y.device)
    run_moe_finalize(y, e2p, w, final)
    return final


def _runner(a):
    """The TRTLLM-Gen runner on the same ids, weights and MXFP8 input."""
    args = list(runner_args(a, None))
    if a.get("valid_inter") is not None:
        args[11] = a["valid_inter"]
    return k31_w4a8_moe_runner(*args)


@_SM103_ONLY
@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:44] for c in CELLS])
def test_certified_cells(cell) -> None:
    a = _build(cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31)
    with validating(op):
        out = _finalize(op(**a), a, cell.spec["rows"])
    # the same arithmetic as the runner (K order, SiTU, requant, finalize order): bitwise
    assert out.shape == (cell.spec["rows"], HIDDEN) and out.dtype is torch.bfloat16
    torch.testing.assert_close(out.float(), _runner(a).float(), atol=5e-2, rtol=2e-2)


@_SM103_ONLY
@pytest.mark.parametrize("cell", LEAN_CELLS, ids=[c.why[:44] for c in LEAN_CELLS])
def test_lean_inter_bitwise(cell) -> None:
    """Lean ``valid_inter < inter`` matches padded ``valid_inter=inter`` and the runner bitwise,
    and produces identical bits when the padded weight/scale tail holds non-zero poison values."""
    rows, inter = cell.spec["rows"], cell.spec["inter"]
    valid_inter = cell.spec["valid_inter"]
    a = _build(cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31)
    with validating(op):
        out_lean = _finalize(op(**a), a, rows)
    a_pad = dict(a, valid_inter=inter)
    a_pad["workspace"] = torch.zeros(
        moe_workspace_bytes(
            max_tiles_for(rows, cell.spec["local"], cell.spec["n_tile"]), inter, cell.spec["n_tile"]
        ),
        dtype=torch.uint8,
        device="cuda",
    )
    out_pad = _finalize(op(**a_pad), a_pad, rows)
    assert out_lean.shape == (rows, HIDDEN) and out_lean.dtype is torch.bfloat16
    torch.testing.assert_close(out_lean.float(), out_pad.float(), atol=5e-2, rtol=2e-2)
    torch.testing.assert_close(out_lean.float(), _runner(a).float(), atol=5e-2, rtol=2e-2)
    # Poison the padded tail: the lean kernel must never read those weight/scale bytes.
    _fill_padded_inter(a, valid_inter, 123)
    out_poisoned = _finalize(op(**a), a, rows)
    torch.testing.assert_close(out_poisoned.float(), out_lean.float(), atol=5e-2, rtol=2e-2)
    # Dense Tier 1B w2 [E, hidden, valid_inter // 2] matches padded inter and the runner.
    if gemm_mod.w4a8_packed_tma_enabled() and valid_inter == 192:
        a_dense = dict(a, gemm2_weights=a["gemm2_weights"][:, :, : valid_inter // 2].contiguous())
        out_dense = _finalize(op(**a_dense), a_dense, rows)
        torch.testing.assert_close(out_dense.float(), out_lean.float(), atol=5e-2, rtol=2e-2)


@_SM103_ONLY
def test_fc2_l2_prefetch_bitwise() -> None:
    """In-kernel FC2 L2 prefetch with a non-null CUDA tensor is bitwise identical to no-prefetch
    and the runner across both dual-TMA dense FC2 and standard contiguous FC2, and rejects invalid
    prefetch pointers/lengths."""
    lean_cell = LEAN_CELLS[0]
    rows = lean_cell.spec["rows"]
    valid_inter = lean_cell.spec["valid_inter"]
    a = _build(lean_cell.spec, seed=12345)
    a_dense = dict(a, gemm2_weights=a["gemm2_weights"][:, :, : valid_inter // 2].contiguous())

    # 12 MiB contiguous CUDA BF16 tensor standing in for the next layer's attention weight.
    prefetch_tensor = torch.randn(1024, 6144, dtype=torch.bfloat16, device="cuda")
    pf_ptr = int(prefetch_tensor.data_ptr())
    pf_cap = gemm_mod.w4a8_l2_prefetch_bytes() or (10 * 1024 * 1024)
    pf_bytes = min(pf_cap, prefetch_tensor.numel() * prefetch_tensor.element_size()) & ~15
    assert pf_ptr != 0 and (pf_ptr & 15) == 0 and pf_bytes > 0

    # Validation checks on invalid prefetch arguments.
    with validating(op):
        with pytest.raises(ValueError, match="non-negative"):
            op(**dict(a_dense, prefetch_ptr=pf_ptr, prefetch_bytes=-16))
        with pytest.raises(ValueError, match="non-null and 16-byte aligned"):
            op(**dict(a_dense, prefetch_ptr=0, prefetch_bytes=16384))
        with pytest.raises(ValueError, match="non-null and 16-byte aligned"):
            op(**dict(a_dense, prefetch_ptr=pf_ptr + 4, prefetch_bytes=16384))

    ref = _runner(a)
    for label, case in (("dual_tma_dense", a_dense), ("contiguous_padded", a)):
        with validating(op):
            out_base = _finalize(op(**dict(case, prefetch_ptr=0, prefetch_bytes=0)), case, rows)
            out_pf = _finalize(
                op(**dict(case, prefetch_ptr=pf_ptr, prefetch_bytes=pf_bytes)), case, rows
            )
            # Non-16KB-multiple tail length exercises partial-chunk clamping.
            out_tail = _finalize(
                op(**dict(case, prefetch_ptr=pf_ptr, prefetch_bytes=16384 + 256)), case, rows
            )
        torch.testing.assert_close(out_pf.float(), out_base.float(), atol=5e-2, rtol=2e-2)
        torch.testing.assert_close(out_tail.float(), out_base.float(), atol=5e-2, rtol=2e-2)
        torch.testing.assert_close(out_pf.float(), ref.float(), atol=5e-2, rtol=2e-2)

    # Verify K31TextModel.cache_derived_state wires K31MoE layers on real CUDA tensors (KDA + MLA)
    # and clears the last layer / non-contiguous tensors.
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__tep import (  # noqa: E501
        modeling as tep_modeling,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_packed_proj import (  # noqa: E501
        PACKED_HIDDEN_WEIGHT,
    )

    mla_weight = torch.randn(512, 1024, dtype=torch.bfloat16, device="cuda")
    non_contig = mla_weight.t()
    assert not non_contig.is_contiguous()

    moe0 = tep_modeling.K31MoE.__new__(tep_modeling.K31MoE)
    moe1 = tep_modeling.K31MoE.__new__(tep_modeling.K31MoE)
    moe2 = tep_modeling.K31MoE.__new__(tep_modeling.K31MoE)
    mla_mixer = SimpleNamespace()
    setattr(mla_mixer, PACKED_HIDDEN_WEIGHT, mla_weight)
    text_stub = tep_modeling.K31TextModel.__new__(tep_modeling.K31TextModel)
    text_stub.layers = [
        SimpleNamespace(is_moe=True, is_kda=True, block_sparse_moe=moe0),
        SimpleNamespace(
            is_moe=True,
            is_kda=True,
            linear_attn=SimpleNamespace(_qkvg_proj_weight=prefetch_tensor),
            block_sparse_moe=moe1,
        ),
        SimpleNamespace(
            is_moe=True,
            is_kda=False,
            self_attn=mla_mixer,
            block_sparse_moe=moe2,
        ),
    ]
    tep_modeling.K31TextModel.cache_derived_state(text_stub)
    assert moe0._next_attn_prefetch_ptr == pf_ptr
    assert (
        moe0._next_attn_prefetch_nbytes == prefetch_tensor.numel() * prefetch_tensor.element_size()
    )
    assert moe1._next_attn_prefetch_ptr == int(mla_weight.data_ptr())
    assert moe1._next_attn_prefetch_nbytes == mla_weight.numel() * mla_weight.element_size()
    assert moe2._next_attn_prefetch_ptr == 0 and moe2._next_attn_prefetch_nbytes == 0

    # Non-contiguous CUDA weight safely disables prefetch.
    tep_modeling.K31MoE.set_next_attention_weight(moe0, non_contig)
    assert moe0._next_attn_prefetch_ptr == 0 and moe0._next_attn_prefetch_nbytes == 0
