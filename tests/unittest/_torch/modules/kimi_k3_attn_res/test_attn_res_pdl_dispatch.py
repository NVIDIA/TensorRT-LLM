# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model-side dispatch of the PDL attn_res kernel (``_K3_ATTN_RES_PDL`` in ``modeling_kimi_linear``).

With the switch on, the decode-sized fused attention-residual calls go to the CuTe DSL kernel
(``trtllm::k3_attn_res_*``) and must return exactly what the C++ path returns with it off; the
deferred MoE residual update (mode 2) must give the same prefix and normalized mix as
materializing it first.
"""

from unittest import mock

import pytest
import torch
from torch import nn

from tensorrt_llm._torch.models import modeling_kimi_linear as mkl
from tensorrt_llm._torch.modules.rms_norm import RMSNorm

HIDDEN = 7168
EPS = 1e-6

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="needs an SM100/SM103/SM107 GPU",
)


def _modules(seed: int):
    torch.manual_seed(seed)
    proj = nn.Linear(HIDDEN, 1, bias=False, dtype=torch.bfloat16, device="cuda")
    nn.init.normal_(proj.weight, std=0.02)
    norm = mkl.KimiK3RMSNorm(HIDDEN, eps=EPS, dtype=torch.bfloat16).cuda()
    out_norm = RMSNorm(hidden_size=HIDDEN, eps=EPS, dtype=torch.bfloat16).cuda()
    with torch.no_grad():
        norm.weight.copy_(1 + 0.1 * torch.randn(HIDDEN, device="cuda"))
        out_norm.weight.copy_(1 + 0.1 * torch.randn(HIDDEN, device="cuda"))
    return proj, norm, out_norm


def _rows(*shape):
    return torch.randn(*shape, device="cuda").to(torch.bfloat16)


def _patched(mode: str):
    return mock.patch.multiple(
        mkl,
        _K3_ATTN_RES_PDL=mode != "0",
        _K3_ATTN_RES_PDL_MODE=mode,
        _K3_ATTN_RES_PDL_MAX_M=64,
        _ATTN_RES_TOPOLOGY="split",
        _FUSED_ATTN_RES_MAX_TOKENS=32,
    )


def _close_to_cpp(actual: torch.Tensor, expected: torch.Tensor, exact: bool):
    if exact:
        assert torch.equal(actual, expected)
    else:
        # Statistics summed in another order: rare differences of one or two BF16 rounding steps.
        a, e = actual.float(), expected.float()
        bound = (
            torch.maximum(a.abs(), e.abs()) * 2.0**-6
            + 2.0**-8 * e.pow(2).mean(-1, keepdim=True).sqrt()
        )
        assert bool(((a - e).abs() <= bound).all())
        assert float(((a - e) != 0).float().mean()) <= 2e-2


@pytest.mark.parametrize("exact", [False])
@pytest.mark.parametrize("snapshots", [1, 3, 4, 8])
@pytest.mark.parametrize("m", [7, 32, 56])
def test_dispatch_matches_cpp(m: int, snapshots: int, exact: bool, monkeypatch):
    from tensorrt_llm._torch.kernels.blackwell import k3_attn_res

    monkeypatch.setattr(k3_attn_res, "_EXACT", exact)
    proj, norm, out_norm = _modules(m + snapshots)
    prefix, addend, block = _rows(m, HIDDEN), _rows(m, HIDDEN), _rows(snapshots, m, HIDDEN)
    with _patched("0"):
        ref_out = mkl._apply_attn_res_and_rmsnorm(prefix, block, proj, norm, out_norm)
        ref_upd, ref_add_out = mkl._apply_attn_res_add_and_rmsnorm(
            prefix, addend, block, proj, norm, out_norm
        )
    with _patched("1"):
        assert mkl._k3_attn_res_pdl(prefix, None, block, proj, norm, out_norm) is not None
        out = mkl._apply_attn_res_and_rmsnorm(prefix, block, proj, norm, out_norm)
        upd, add_out = mkl._apply_attn_res_add_and_rmsnorm(
            prefix, addend, block, proj, norm, out_norm
        )
    if m <= 32:
        # Below the split threshold the C++ path is the per-token kernel.
        _close_to_cpp(out, ref_out, exact)
        _close_to_cpp(add_out, ref_add_out, exact)
        assert torch.equal(upd, ref_upd)
    else:
        # Above it the C++ path is the persistent kernel (different summation order).
        for actual, expected in ((out, ref_out), (add_out, ref_add_out), (upd, ref_upd)):
            torch.testing.assert_close(actual.float(), expected.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("snapshots", [1, 8])
@pytest.mark.parametrize("m", [7, 32])
@pytest.mark.parametrize("exact", [False])
def test_deferred_moe_residual(m: int, snapshots: int, exact: bool, monkeypatch):
    from tensorrt_llm._torch.kernels.blackwell import k3_attn_res

    monkeypatch.setattr(k3_attn_res, "_EXACT", exact)
    proj, norm, out_norm = _modules(m * snapshots)
    deferred = mkl._DeferredMoEResidual(_rows(m, HIDDEN), _rows(m, HIDDEN), _rows(m, HIDDEN))
    block = _rows(snapshots, m, HIDDEN)
    with _patched("2"):
        assert mkl._defer_moe_residual(m)
        assert not mkl._defer_moe_residual(mkl._K3_ATTN_RES_PDL_MAX_M + 1)
        prefix, out = mkl._k3_attn_res_pdl_moe_add(deferred, block, proj, norm, out_norm)
    with _patched("0"):
        ref_prefix = mkl._materialize_prefix_sum(deferred)
        ref_out = mkl._apply_attn_res_and_rmsnorm(ref_prefix, block, proj, norm, out_norm)
    assert torch.equal(prefix, ref_prefix)
    _close_to_cpp(out, ref_out, exact)


class _FakeMoE(nn.Module):
    """Stands in for ``KimiK3MoERuntime``: routed/shared outputs derived from the input."""

    def forward(
        self, hidden_states, all_rank_num_tokens=None, *, residual=None, defer_residual=False
    ):
        routed = (hidden_states.float() * 0.5).to(torch.bfloat16)
        shared = (hidden_states.float() * -0.25).to(torch.bfloat16)
        if defer_residual:
            return mkl._DeferredMoEResidual(residual, routed, shared)
        from tensorrt_llm._torch.modules.kimi_k3_moe_residual import _fused_moe_residual_add

        return _fused_moe_residual_add(routed, shared, residual)


def _fake_layer(layer_idx: int, seed: int):
    layer = mkl.KimiLinearDecoderLayer.__new__(mkl.KimiLinearDecoderLayer)
    nn.Module.__init__(layer)
    layer.layer_idx = layer_idx
    layer.attn_res_block_size = 12
    layer.is_kda = True
    layer.is_moe = True
    layer.token_sliced = False
    layer.linear_attn = lambda h, metadata: (h.float() * 0.75).to(torch.bfloat16)
    layer.block_sparse_moe = _FakeMoE()
    proj_a, norm_a, layer.input_layernorm = _modules(seed)
    proj_b, norm_b, layer.post_attention_layernorm = _modules(seed + 1)
    layer.self_attention_res_proj, layer.self_attention_res_norm = proj_a, norm_a
    layer.mlp_res_proj, layer.mlp_res_norm = proj_b, norm_b
    return layer


@pytest.mark.parametrize("m", [7, 32])
def test_decoder_layers_with_deferred_moe_residual(m: int, monkeypatch):
    """Two decoder layers: mode 2 (MoE add folded into the next mix) equals the C++ path."""
    from tensorrt_llm._torch.kernels.blackwell import k3_attn_res

    monkeypatch.setattr(k3_attn_res, "_EXACT", True)
    monkeypatch.setattr(mkl, "_K3_FUSE_MOE_RESIDUAL", True)
    layers = [_fake_layer(1, 10), _fake_layer(2, 20)]
    bank = _rows(8, m, HIDDEN)
    hidden = _rows(m, HIDDEN)

    def run(mode):
        h, snaps = hidden, 3
        with _patched(mode):
            for layer in layers:
                h, snaps = layer(h, bank, snaps, None)
                if mode == "2":
                    assert isinstance(h, mkl._DeferredMoEResidual)
            return mkl._materialize_prefix_sum(h)

    assert torch.equal(run("2"), run("0"))


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


@pytest.mark.parametrize("snapshots", [1, 2, 4, 8])
@pytest.mark.parametrize("m", [1, 6, 12, 24, 32, 56])
def test_mix_on_a_zero_prefix_equals_the_mix_on_the_layer_row(m: int, snapshots: int):
    """Block-border A_mid: ``bf16(0 + x)`` is ``x``, and the PDL kernel's mix of it has the bits
    of its mix of ``x`` taken as the layer row (the border layer's mix without the switch)."""
    proj, norm, out_norm = _modules(m + 3 * snapshots)
    x, block = _rows(m, HIDDEN), _rows(snapshots, m, HIDDEN)
    zeros = torch.zeros_like(x)
    weights = (proj.weight.reshape(-1), norm.weight, out_norm.weight)
    with _patched("1"):
        ref = mkl._k3_attn_res_pdl(x, None, block, proj, norm, out_norm)
        assert ref is not None
        updated, out = torch.ops.trtllm.k3_attn_res_add_rmsnorm(zeros, x, block, *weights, EPS, EPS)
    assert _same_bits(updated, x)
    assert _same_bits(out, ref)
    assert not bool(zeros.any())


class _FakePending:
    """Stands in for a ``LamportPending``: the attention output that A_mid would finish."""

    def __init__(self, value: torch.Tensor):
        self.value = value
        self.shape = value.shape

    def materialize(self) -> torch.Tensor:
        return self.value


class _OfferedAttention:
    """Stands in for the attention block: hands back a pending pushed all-reduce where the layer
    offers the in-place read (``ar_result_in_place``), unless ``reduce_itself``."""

    def __init__(self, reduce_itself: bool = False):
        self.ar_result_in_place = False
        self.ar_finish_deferred = False
        self.reduce_itself = reduce_itself
        self.offered = []

    def __call__(self, hidden_states, attn_metadata):
        self.offered.append(self.ar_result_in_place)
        out = (hidden_states.float() * 0.75).to(torch.bfloat16)
        if self.ar_result_in_place and not self.reduce_itself:
            return _FakePending(out)
        return out


def _fake_lamport_mix(prefix, addend, block, proj, norm, out_norm):
    """``_k3_attn_res_pdl_lamport`` with the addend read from the fake instead of a workspace:
    the same ADD_PREFIX kernel on a tensor addend."""
    weights = (proj.weight.reshape(-1), norm.weight, out_norm.weight)
    return torch.ops.trtllm.k3_attn_res_add_rmsnorm(
        prefix, addend.materialize(), block, *weights, EPS, EPS
    )


def _run_border_layer(layer_idx, m, monkeypatch, *, switch, reduce_itself=False, no_fusion=False):
    monkeypatch.setattr(mkl, "_K3_FUSE_MOE_RESIDUAL", True)
    monkeypatch.setattr(mkl, "LamportPending", _FakePending)
    monkeypatch.setattr(
        mkl,
        "_k3_attn_res_pdl_lamport",
        (lambda *args: None) if no_fusion else _fake_lamport_mix,
    )
    torch.manual_seed(100 + layer_idx + m)
    layer = _fake_layer(layer_idx, 30)
    layer.linear_attn = _OfferedAttention(reduce_itself)
    bank = _rows(8, m, HIDDEN)
    hidden = _rows(m, HIDDEN)
    with (
        _patched("1"),
        mock.patch.multiple(mkl, _K3_AR_PUSH_AMID=True, _K31_BLOCK_BORDER_AR_PUSH=switch),
    ):
        prefix, snaps = layer(hidden, bank, 1, None)
    return prefix, snaps, bank, layer.linear_attn.offered


@pytest.mark.parametrize("m", [6, 24])
def test_block_border_layer_keeps_the_pushed_all_reduce(m: int, monkeypatch):
    """A block-border layer: without the switch the attention block is not offered A_mid's
    in-place read; with it the layer offers it and mixes on a zero prefix, with the same bits.
    Where the attention block reduces its output itself, or the Lamport mix does not apply, the
    layer falls back to the mix on the reduced tensor."""
    ref_prefix, ref_snaps, ref_bank, offered = _run_border_layer(12, m, monkeypatch, switch=False)
    assert offered == [False] and ref_snaps == 2
    for kwargs in ({}, {"reduce_itself": True}, {"no_fusion": True}):
        prefix, snaps, bank, offered = _run_border_layer(12, m, monkeypatch, switch=True, **kwargs)
        assert offered == [True] and snaps == 2, kwargs
        assert _same_bits(prefix, ref_prefix), kwargs
        assert _same_bits(bank, ref_bank), kwargs


def test_block_border_switch_leaves_other_layers_alone(monkeypatch):
    """A layer inside a block already has A_mid's in-place read; the switch changes nothing."""
    ref_prefix, ref_snaps, _, offered = _run_border_layer(13, 6, monkeypatch, switch=False)
    assert offered == [True] and ref_snaps == 1
    prefix, snaps, _, offered = _run_border_layer(13, 6, monkeypatch, switch=True)
    assert offered == [True] and snaps == 1
    assert _same_bits(prefix, ref_prefix)


def test_block_border_zero_prefix_gates(monkeypatch):
    proj, norm, out_norm = _modules(5)
    rows, block = _rows(6, HIDDEN), _rows(2, 6, HIDDEN)
    args = (rows, block, proj, norm, out_norm)
    with _patched("1"), mock.patch.multiple(mkl, _K3_AR_PUSH_AMID=True):
        monkeypatch.setattr(mkl, "_K31_BLOCK_BORDER_AR_PUSH", False)
        assert mkl._k31_block_border_zero_prefix(*args) is None
        monkeypatch.setattr(mkl, "_K31_BLOCK_BORDER_AR_PUSH", True)
        zeros = mkl._k31_block_border_zero_prefix(*args)
        assert zeros is not None and zeros.shape == rows.shape and not bool(zeros.any())
        assert zeros.dtype == torch.bfloat16 and zeros.is_contiguous()
        # Rows above the PDL kernel's limit, and a server without A_mid's in-place read.
        big = _rows(mkl._K3_ATTN_RES_PDL_MAX_M + 1, HIDDEN)
        big_block = _rows(2, big.shape[0], HIDDEN)
        assert mkl._k31_block_border_zero_prefix(big, big_block, proj, norm, out_norm) is None
        with mock.patch.multiple(mkl, _K3_AR_PUSH_AMID=False):
            assert mkl._k31_block_border_zero_prefix(*args) is None
