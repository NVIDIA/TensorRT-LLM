# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Helix16 ULL target's DSpark tap convention gate (``TRTLLM_K3_ULL_DSPARK_TAP_PREFIX``).

Tap = running PREFIX sum = what the generic stack captures under ``KIMI_K3_AUX_ATTN_RES_STREAM=0``:
for tapped layer L the incoming prefix of layer L+1 (L's MoE output folded in, BF16, before any
block-boundary reset); mixture = ``_apply_attn_res`` of that prefix.

* CPU: gate default off; the entry mix's target path does not depend on ``TAP_MIX`` (AST); the
  kernel's prefix row is the BF16 add the generic ``_DeferredMoEResidual.materialize`` does.
* 1 GPU (SM100+): one ``PreparedAttnRes`` consumer in its three variants (no aux, ``bind_aux(mix=
  False)``, ``bind_aux(mix=True)``): outputs, prefix and block rows bitwise equal across variants; the
  prefix aux equals the stored prefix row bitwise; the mix aux equals the fp32 reference mixture.
Full-model (16 GPU) checks run outside this unit test.
"""

import ast
import pathlib
from types import SimpleNamespace

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[7] / "tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl"
MODELING = ROOT / "kimi_k3_nvfp4__sm_107__helix16_moetp16ep1/modeling.py"


def test_gate_default_off():
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.ops.common import k3_ull_features as f

    assert f.PROFILE.dspark_tap_prefix is False
    assert "dspark_tap_prefix" not in f.PROFILE.changed()


def test_entry_mix_target_path_independent_of_tap_mix():
    """In ``_entry_mix``'s tapped branch ``mixed`` / ``normed`` are unconditional; TAP_MIX only
    selects which tensor is handed to the capture."""
    tree = ast.parse(MODELING.read_text())
    fn = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_entry_mix"
    )
    src = ast.get_source_segment(MODELING.read_text(), fn)
    assert "mixed = _apply_attn_res(prefix, valid, proj, norm)\n" in src
    assert "normed = rms_norm(mixed, out_norm.weight, out_norm.eps)" in src
    assert "if TAP_MIX else prefix" not in src
    # every other TAP_MIX use is the chain construction
    uses = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "TAP_MIX"]
    assert len(uses) == 3  # assignment, chain ctor, entry-mix capture branch


def test_prefix_row_is_bf16_add():
    torch.manual_seed(0)
    old = torch.randn(8, 7168, dtype=torch.bfloat16)
    delta = torch.randn(8, 7168, dtype=torch.bfloat16)
    kernel_row = (old.float() + delta.float()).to(torch.bfloat16)  # kernel: bf16x2(old + cur)
    generic = old + delta  # materialize(): BF16 add
    assert torch.equal(kernel_row, generic)


def _mixture(blocks, prefix, norm_w, query_w, eps):
    v = torch.cat((blocks, prefix.unsqueeze(1)), dim=1).float()  # [M, nb + 1, H]
    k = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + eps)
    scores = (k * (norm_w.float() * query_w.float())).sum(-1)
    return (scores.softmax(-1).unsqueeze(1) @ v).squeeze(1).to(torch.bfloat16)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="the CuTe cluster AttnRes consumer needs SM100+",
)
@pytest.mark.parametrize("rows", [1, 8])
@pytest.mark.parametrize("nb", [3, 6])
def test_consumer_prefix_aux_bitwise_and_mix_reference(rows, nb):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kernels.k3r_attn_res.ull.prepared import (
        PreparedAttnRes,
    )

    H, eps, dev = 7168, 1e-6, "cuda"
    g = torch.Generator(device=dev).manual_seed(1234 + rows + nb)

    def rnd(*shape, scale=1.0):
        return (torch.randn(*shape, device=dev, generator=g) * scale).to(torch.bfloat16)

    norm_w, query_w, out_w = rnd(H, scale=0.5).abs() + 0.5, rnd(H, scale=0.1), rnd(H).abs() + 0.5
    mod = lambda w: SimpleNamespace(weight=w, variance_epsilon=eps)  # noqa: E731
    target = SimpleNamespace(
        self_attention_res_norm=mod(norm_w),
        self_attention_res_proj=SimpleNamespace(weight=query_w),
        input_layernorm=mod(out_w),
        prev_valid_blocks=nb,
        is_block_write_layer=False,
        block_write_idx=0,
    )
    bank0 = rnd(nb + 2, rows, H)  # [K, M, H]
    prefix0, delta = rnd(rows, H), rnd(rows, H)
    expected_prefix = prefix0 + delta

    def run(aux_mode):
        c = PreparedAttnRes.for_target(target, has_delta=True)
        aux = None
        if aux_mode is not None:
            c.bind_aux(mix=aux_mode == "mix")
            aux = torch.zeros(rows, H, dtype=torch.bfloat16, device=dev)
        bank, prefix = bank0.clone(), prefix0.clone()
        out = torch.zeros(rows, H, dtype=torch.bfloat16, device=dev)
        c.run(delta, prefix, bank.permute(1, 0, 2), out, aux)
        torch.cuda.synchronize()
        return out, prefix, bank, aux

    base = run(None)
    pre = run("prefix")
    mix = run("mix")
    for name, got in (("prefix", pre), ("mix", mix)):
        assert torch.equal(got[0], base[0]), f"{name}: normed output changed"
        assert torch.equal(got[1], base[1]), f"{name}: prefix row changed"
        assert torch.equal(got[2], base[2]), f"{name}: block rows changed"
    assert torch.equal(base[1], expected_prefix)
    assert torch.equal(pre[3], expected_prefix), "prefix aux != running prefix"
    ref = _mixture(bank0[:nb].permute(1, 0, 2), expected_prefix, norm_w, query_w, eps)
    torch.testing.assert_close(mix[3], ref, rtol=2e-2, atol=2e-2)
