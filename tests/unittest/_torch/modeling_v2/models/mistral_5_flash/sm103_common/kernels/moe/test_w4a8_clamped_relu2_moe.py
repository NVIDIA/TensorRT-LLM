# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit, CUDA parity, CUDA-graph, and latency microbenchmark tests for SM103 W4A8 clamped_relu2 MoE."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.moe.mxfp4_clamped_relu2 import (
    MX_BLOCK_SIZE,
    PackedMxfp4Experts,
    _run_flashinfer_group_gemm,
    _run_ref,
    pack_mxfp4_expert_weights,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe import (
    CLUSTER_MAX_ROWS,
    NUM_EXPERTS,
    SUPPORTED_2CTA_N_TILES,
    TOP_K_ACTUAL,
    TOP_K_PAD,
    Sm103MoeWorkspace,
    choose_n_tile,
    fused_sigmoid_logit_bias_router,
    is_sm103_cutedsl_moe_available,
    max_tiles_for,
    moe_finalize_fp32_ref,
    pad_topk_to_12,
    plan_sort,
    run_moe_finalize_fp32,
    run_sm103_w4a8_clamped_relu2_moe,
    runner_sort_512,
    runner_sort_512_ref,
    workspace_bytes_1cta,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.layer_views import (
    sigmoid_logit_bias_routing,
)

_REPO_ROOT = Path(__file__).resolve().parents[9]
_MOE_PKG_DIR = (
    _REPO_ROOT
    / "tensorrt_llm"
    / "_torch"
    / "modeling_v2"
    / "models"
    / "mistral_5_flash"
    / "sm103_common"
    / "kernels"
    / "moe"
)


def _has_blackwell_cutedsl() -> bool:
    return is_sm103_cutedsl_moe_available()


_REQUIRES_SM100 = pytest.mark.skipif(
    not _has_blackwell_cutedsl(),
    reason="Requires SM100/SM103 CUDA device with cutlass CuTe-DSL and flashinfer.mxfp8_quantize",
)


def _make_random_packed_experts(
    e_local: int,
    hidden: int,
    inter_local: int,
    *,
    seed: int = 42,
    device: torch.device | str = "cpu",
    tp_rank: int = 0,
    tp_size: int = 1,
) -> PackedMxfp4Experts:
    """Create random unshuffled PackedMxfp4Experts matching ML5 weight scale distributions."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    inter_full = inter_local * tp_size
    w1_u8 = torch.randint(
        0, 256, (e_local, inter_full, hidden // 2), dtype=torch.uint8, generator=gen
    )
    # Keep scales in [2^-6, 2^-2] so FC1 outputs span realistic negative/positive/clamped ranges.
    w1_sf = torch.randint(
        121,
        126,
        (e_local, inter_full, hidden // MX_BLOCK_SIZE),
        dtype=torch.uint8,
        generator=gen,
    )
    w2_u8 = torch.randint(
        0, 256, (e_local, hidden, inter_full // 2), dtype=torch.uint8, generator=gen
    )
    w2_sf = torch.randint(
        120,
        125,
        (e_local, hidden, inter_full // MX_BLOCK_SIZE),
        dtype=torch.uint8,
        generator=gen,
    )
    return pack_mxfp4_expert_weights(
        w1_u8,
        w1_sf,
        w2_u8,
        w2_sf,
        tp_rank=tp_rank,
        tp_size=tp_size,
        device=torch.device(device),
    )


def _make_routing(
    num_tokens: int,
    num_experts: int,
    top_k: int,
    *,
    seed: int = 123,
    device: torch.device | str = "cpu",
    routed_scale: float = 3.16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate random router logits/bias and reference top-k ids/scales."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    logits = (torch.randn((num_tokens, num_experts), generator=gen) * 1.5).to(torch.bfloat16)
    bias = (torch.randn((num_experts,), generator=gen) * 0.25).to(torch.float32)
    ids, scales = sigmoid_logit_bias_routing(logits, bias, top_k, routed_scale, bias_space="logit")
    dev = torch.device(device)
    return logits.to(dev), bias.to(dev), ids.to(dev), scales.to(dev)


def _parity_metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, float]:
    a = actual.float().reshape(-1)
    b = expected.float().reshape(-1)
    diff = (a - b).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    b_norm = float(b.norm().item())
    l2_rel = float((a - b).norm().item() / max(b_norm, 1e-8))
    if a.norm().item() > 1e-8 and b_norm > 1e-8:
        cos = float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())
    else:
        cos = 1.0 if max_abs < 1e-6 else 0.0
    return {"max_abs": max_abs, "l2_rel": l2_rel, "cosine_sim": cos}


# ===========================================================================
# CPU-only unit tests (always runnable without GPU)
# ===========================================================================


@pytest.mark.cpu_only
def test_moe_package_has_zero_cross_family_or_default_target_imports() -> None:
    """Enforce zero imports from sibling model families (e.g., kimi_k31) or mxfp4__sm_10x__default."""
    expected_files = {
        "__init__.py",
        "ptx_helpers.py",
        "router_and_sort.py",
        "w4a8_clamped_relu2_1cta.py",
        "w4a8_clamped_relu2_2cta.py",
        "moe_finalize.py",
        "runner.py",
    }
    present = {p.name for p in _MOE_PKG_DIR.glob("*.py")}
    assert expected_files.issubset(present), f"Missing files: {expected_files - present}"

    forbidden = ("kimi_k31", "deepseek", "mistral_large4", "mxfp4__sm_10x__default")
    for path in sorted(_MOE_PKG_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        assert bad not in alias.name, f"{path.name} imports forbidden {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for bad in forbidden:
                    assert bad not in mod, f"{path.name} imports from forbidden {mod}"


@pytest.mark.cpu_only
def test_choose_n_tile_covers_all_ml5_topologies() -> None:
    # Low-M TEP4 decode (E_local=128, inter=7168, T=1..64 -> avg_m = 0.08..5.0) -> 1-CTA tile 8.
    assert choose_n_tile(1, 128, 7168) == (8, False)
    assert choose_n_tile(16, 128, 7168) == (8, False)
    assert choose_n_tile(64, 128, 7168) == (8, False)

    # Mid-M DEP4 decode and prefill chunks (E_local=128, inter=7168, GB300 152-SM calibrated):
    assert choose_n_tile(128, 128, 7168) == (16, False)
    assert choose_n_tile(256, 128, 7168) == (16, False)
    assert choose_n_tile(512, 128, 7168) == (16, False)
    assert choose_n_tile(1024, 128, 7168) == (64, False)
    assert choose_n_tile(2560, 128, 7168) == (64, True)
    assert choose_n_tile(4096, 128, 7168) == (128, True)
    assert choose_n_tile(6144, 128, 7168) == (256, True)

    # EP8 (E_local=64, inter=7168):
    assert choose_n_tile(16, 64, 7168) == (8, False)
    assert choose_n_tile(64, 64, 7168) == (16, False)
    assert choose_n_tile(128, 64, 7168) == (16, False)
    assert choose_n_tile(256, 64, 7168) == (16, False)
    assert choose_n_tile(1024, 64, 7168) == (32, False)
    assert choose_n_tile(1280, 64, 7168) == (64, True)
    assert choose_n_tile(2048, 64, 7168) == (128, True)

    # TP4/EP1 (E_local=512, inter=1792 -> 1792 % 256 == 0, 2-CTA eligible at large prefill T):
    assert choose_n_tile(64, 512, 1792) == (8, False)
    assert choose_n_tile(2048, 512, 1792) == (16, False)
    assert choose_n_tile(4096, 512, 1792) == (64, False)
    assert choose_n_tile(10240, 512, 1792) == (64, True)

    # TP8/EP1 (E_local=512, inter=896 -> 896 % 256 != 0, must stay on 1-CTA):
    assert choose_n_tile(4096, 512, 896) == (64, False)
    assert choose_n_tile(16384, 512, 896) == (64, False)
    with pytest.raises(ValueError, match="2-CTA mode requires"):
        choose_n_tile(1024, 512, 896, force_mode="2cta")

    # 2-CTA supported tiles must all be powers of two (matching RunnerSort512).
    assert SUPPORTED_2CTA_N_TILES == (64, 128, 256)
    with pytest.raises(ValueError, match="not supported for 2cta"):
        choose_n_tile(1024, 128, 7168, force_mode="2cta", force_n_tile=192)
    with pytest.raises(ValueError, match="force_n_tile=192"):
        choose_n_tile(1024, 128, 7168, force_n_tile=192)


@pytest.mark.cpu_only
def test_plan_sort_and_max_tiles_invariants() -> None:
    for rows in (1, 4, 16, 64, 256, 257, 1024, 4096, 16384):
        for local_num in (64, 128, 256, 512):
            for tile in (8, 16, 32, 64, 128, 256):
                ctas, words, lcap, per_cta, stage = plan_sort(rows, local_num, tile)
                assert ctas in (1, 2, 4, 8, 16)
                assert ctas * per_cta >= rows
                assert 32 * words >= per_cta
                assert lcap >= max(64, local_num)
                assert 8 * lcap * words <= 160 * 1024
                if ctas > 1:
                    assert stage == 0
                assert max_tiles_for(rows, local_num, tile) >= 1

    with pytest.raises(ValueError, match="rows="):
        plan_sort(CLUSTER_MAX_ROWS + 1, 128, 128)
    with pytest.raises(ValueError, match="tile="):
        plan_sort(16, 128, 12)


@pytest.mark.cpu_only
def test_fused_router_and_pad_topk_cpu_parity() -> None:
    for bias_space in ("logit", "score"):
        gen = torch.Generator().manual_seed(99)
        logits = torch.randn((19, NUM_EXPERTS), dtype=torch.bfloat16, generator=gen)
        bias = torch.randn((NUM_EXPERTS,), dtype=torch.float32, generator=gen)
        ref_ids, ref_w = sigmoid_logit_bias_routing(
            logits, bias, TOP_K_ACTUAL, 3.16, bias_space=bias_space
        )
        ids_pad, w_pad = fused_sigmoid_logit_bias_router(
            logits, bias, topk=TOP_K_ACTUAL, routed_scale=3.16, bias_space=bias_space
        )
        assert ids_pad.shape == (19, TOP_K_PAD) and ids_pad.dtype == torch.int32
        assert w_pad.shape == (19, TOP_K_PAD) and w_pad.dtype == torch.float32
        assert torch.equal(ids_pad[:, :TOP_K_ACTUAL], ref_ids)
        assert torch.all(ids_pad[:, TOP_K_ACTUAL:] == -1)
        torch.testing.assert_close(w_pad[:, :TOP_K_ACTUAL], ref_w, atol=1e-6, rtol=1e-6)
        assert torch.all(w_pad[:, TOP_K_ACTUAL:] == 0.0)

        ids_pad2, w_pad2 = pad_topk_to_12(ref_ids, ref_w)
        assert torch.equal(ids_pad2, ids_pad)
        assert torch.equal(w_pad2, w_pad)

    # Caller-supplied out_ids_pad / out_weights_pad must be validated for contiguity, shape, dtype.
    gen = torch.Generator().manual_seed(101)
    logits = torch.randn((8, NUM_EXPERTS), dtype=torch.bfloat16, generator=gen)
    bias = torch.randn((NUM_EXPERTS,), dtype=torch.float32, generator=gen)
    ref_ids, ref_w = sigmoid_logit_bias_routing(logits, bias, TOP_K_ACTUAL, 3.16)
    noncontig_ids = torch.empty((TOP_K_PAD, 8), dtype=torch.int32).t()
    noncontig_w = torch.empty((TOP_K_PAD, 8), dtype=torch.float32).t()
    wrong_shape_ids = torch.empty((8, TOP_K_ACTUAL), dtype=torch.int32)
    valid_ids = torch.empty((8, TOP_K_PAD), dtype=torch.int32)
    valid_w = torch.empty((8, TOP_K_PAD), dtype=torch.float32)

    with pytest.raises(ValueError, match="out_ids_pad must be contiguous"):
        fused_sigmoid_logit_bias_router(
            logits, bias, out_ids_pad=noncontig_ids, out_weights_pad=valid_w
        )
    with pytest.raises(ValueError, match="out_weights_pad must be contiguous"):
        fused_sigmoid_logit_bias_router(
            logits, bias, out_ids_pad=valid_ids, out_weights_pad=noncontig_w
        )
    with pytest.raises(ValueError, match="out_ids_pad must be contiguous"):
        pad_topk_to_12(ref_ids, ref_w, out_ids_pad=wrong_shape_ids, out_weights_pad=valid_w)
    with pytest.raises(ValueError, match="out_weights_pad must be contiguous"):
        pad_topk_to_12(ref_ids, ref_w, out_ids_pad=valid_ids, out_weights_pad=noncontig_w)


@pytest.mark.cpu_only
def test_runner_sort_512_ref_and_finalize_ref_exactness() -> None:
    rows, e_local, ep_rank, tile = 25, 16, 2, 8
    _, _, ids, scales = _make_routing(rows, 64, TOP_K_ACTUAL, seed=77)
    ids_pad, w_pad = pad_topk_to_12(ids, scales)
    e2p, p2t, total, t2e, t2l, nt = runner_sort_512_ref(
        ids_pad, local_offset=ep_rank * e_local, local_num=e_local, tile=tile
    )
    nt_i = int(nt.item())
    tot_i = int(total.item())
    assert tot_i == nt_i * tile
    # Verify every active local pick maps cleanly and reconstructs token order.
    e2p_2d = e2p.view(rows, TOP_K_PAD)
    for t in range(rows):
        for s in range(TOP_K_PAD):
            g = int(ids_pad[t, s].item())
            p = int(e2p_2d[t, s].item())
            if ep_rank * e_local <= g < (ep_rank + 1) * e_local:
                assert 0 <= p < tot_i
                assert int(p2t[p].item()) == t
                assert int(t2e[p // tile].item()) == g - ep_rank * e_local
                assert p < int(t2l[p // tile].item())
            else:
                assert p == -1

    # Verify finalize ref matches manual weighted sum.
    hidden = 128
    y = torch.randn((max(1, tot_i), hidden), dtype=torch.bfloat16)
    got = moe_finalize_fp32_ref(y, e2p, w_pad)
    expected = torch.zeros((rows, hidden), dtype=torch.float32)
    for t in range(rows):
        for s in range(TOP_K_PAD):
            p = int(e2p_2d[t, s].item())
            if p >= 0:
                expected[t] += float(w_pad[t, s].item()) * y[p].float()
    assert torch.equal(got, expected.to(torch.bfloat16))


@pytest.mark.cpu_only
def test_1cta_streamk_guards_n_tile_and_grid_deadlock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify M2 (n_tile > _STREAMK_MAX_N_TILE disables Stream-K) and M5 (grid > num_sms raises)."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe import (
        w4a8_clamped_relu2_1cta as mod1,
    )

    recorded: list[tuple[Any, ...]] = []

    def _fake_compiled(*args: Any) -> Any:
        recorded.append(args)
        return lambda *call_args: None

    class _FakeStream:
        cuda_stream = 0

    class _FakeCuda:
        @staticmethod
        def CUstream(s: int) -> int:
            return s

    monkeypatch.setattr(mod1, "_HAS_CUTEDSL", True)
    monkeypatch.setattr(mod1, "num_sms", lambda device=None: 148)
    monkeypatch.setattr(mod1, "_compiled_1cta", _fake_compiled)
    monkeypatch.setattr(mod1, "_fp4_ptr", lambda t: 0)
    monkeypatch.setattr(mod1, "_sf_ptr", lambda t: 0)
    monkeypatch.setattr(mod1, "_i32_arg", lambda t: t)
    monkeypatch.setattr(mod1, "Int32", int)
    monkeypatch.setattr(mod1, "Int64", int)
    monkeypatch.setattr(mod1, "cuda", _FakeCuda)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: _FakeStream())

    w1 = torch.empty((2, 256, 128), dtype=torch.uint8)  # inter=256, hidden=256 -> kt=2
    w1_sf = torch.empty((2, 256, 8), dtype=torch.uint8)
    x = torch.empty((4, 256), dtype=torch.uint8)
    x_sf = torch.empty((4, 8), dtype=torch.uint8)
    h = torch.empty((64, 256), dtype=torch.uint8)
    h_sf = torch.empty((64, 8), dtype=torch.uint8)
    i32 = torch.zeros(8, dtype=torch.int32)
    small_ws = torch.zeros(workspace_bytes_1cta(16, grid=148), dtype=torch.uint8)

    # M2: explicit use_streamk=True with n_tile=32 (> 16) must disable Stream-K, not fail on ws size.
    mod1.run_w4a8_clamped_relu2_1cta(
        w1,
        w1_sf,
        None,
        None,
        x,
        x_sf,
        h,
        h_sf,
        None,
        i32,
        i32,
        i32,
        i32[:1],
        small_ws,
        n_tile=32,
        max_tiles=4,
        use_streamk=True,
    )
    assert len(recorded) == 1
    # _compiled_1cta(..., streamk_fc1=recorded[0][7], max_stages=..., const_grid=recorded[0][9])
    assert recorded[0][7] is False
    assert recorded[0][9] == 0

    # M5: explicit use_streamk=True with n_tile=16 and grid > num_sms must raise ValueError.
    with pytest.raises(ValueError, match="Stream-K FC1 requires grid"):
        mod1.run_w4a8_clamped_relu2_1cta(
            w1,
            w1_sf,
            None,
            None,
            x,
            x_sf,
            h,
            h_sf,
            None,
            i32,
            i32,
            i32,
            i32[:1],
            small_ws,
            n_tile=16,
            max_tiles=4,
            use_streamk=True,
            grid=149,
        )


@pytest.mark.cpu_only
def test_cutedsl_struct_declarations_not_stringified_by_pep563() -> None:
    """Guard against PEP-563 (`from __future__ import annotations`) breaking `@cute.struct`.

    Under `cutlass 4.8.0`, `cute.struct.__init__` reads `cls.__annotations__` verbatim without
    evaluating strings. Inside a `@cute.jit` / `@cute.kernel` function, the CuTe-DSL AST
    preprocessor re-compiles the function AST without `CO_FUTURE_ANNOTATIONS`, so field
    annotations evaluate to real `cute.struct.Align` / `MemRange` objects even when the module
    imports `from __future__ import annotations`. Outside `@cute.jit` / `@cute.kernel` (e.g.
    `__init__` or module scope), PEP-563 turns them into `str` and raises `TypeError` at runtime.

    Assert that every `@cute.struct` class across `sm103_common/` is either defined inside a
    `@cute.jit` / `@cute.kernel` function OR in a module without `from __future__ import
    annotations` (and specifically that `moe_finalize.py` satisfies both).
    """
    sm103_root = _MOE_PKG_DIR.parents[3]
    seen_structs: list[str] = []

    for path in sorted(sm103_root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        has_future_annotations = any(
            isinstance(stmt, ast.ImportFrom)
            and stmt.module == "__future__"
            and any(alias.name == "annotations" for alias in stmt.names)
            for stmt in tree.body
        )

        def _visit(node: ast.AST, in_cute_dsl_fn: bool) -> None:
            if isinstance(node, ast.ClassDef):
                is_cute_struct = any(
                    ast.unparse(dec).endswith("cute.struct") for dec in node.decorator_list
                )
                if is_cute_struct:
                    rel = path.relative_to(sm103_root).as_posix()
                    seen_structs.append(f"{rel}:{node.name}")
                    assert in_cute_dsl_fn or not has_future_annotations, (
                        f"{rel}:{node.lineno} defines @cute.struct `{node.name}` outside "
                        "@cute.jit/@cute.kernel in a module with `from __future__ import annotations`"
                    )
                for child in node.body:
                    _visit(child, in_cute_dsl_fn)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                is_cute_fn = any(
                    ast.unparse(dec).endswith(("cute.jit", "cute.kernel"))
                    for dec in node.decorator_list
                )
                for child in node.body:
                    _visit(child, in_cute_dsl_fn or is_cute_fn)
            else:
                for child in ast.iter_child_nodes(node):
                    _visit(child, in_cute_dsl_fn)

        _visit(tree, False)

    assert len(seen_structs) >= 4, f"Expected >= 4 @cute.struct definitions, found {seen_structs}"
    assert "kernels/moe/moe_finalize.py:SharedStorage" in seen_structs

    # Also confirm moe_finalize.py omits `from __future__ import annotations` explicitly.
    finalize_tree = ast.parse(
        (_MOE_PKG_DIR / "moe_finalize.py").read_text(encoding="utf-8"),
        filename="moe_finalize.py",
    )
    assert not any(
        isinstance(stmt, ast.ImportFrom)
        and stmt.module == "__future__"
        and any(alias.name == "annotations" for alias in stmt.names)
        for stmt in finalize_tree.body
    )


# ===========================================================================
# SM100 / SM103 CUDA tests (parity, edge cases, CUDA graph, microbenchmark)
# ===========================================================================


@_REQUIRES_SM100
@pytest.mark.parametrize("num_tokens", [1, 4, 16, 64, 256, 257, 1024])
@pytest.mark.parametrize("local_num,ep_rank", [(64, 3), (128, 1), (512, 0)])
@pytest.mark.parametrize("tile", [8, 16, 64, 128])
def test_cuda_runner_sort_512_matches_reference(
    num_tokens: int, local_num: int, ep_rank: int, tile: int
) -> None:
    """Bit-exact parity of CuTe-DSL RunnerSort512Kernel (1-CTA fast & cluster paths) vs ref."""
    if num_tokens <= 4 and tile >= 64 and local_num == 512:
        pytest.skip("covered by smaller tile sweep")
    _, _, ids, scales = _make_routing(
        num_tokens, NUM_EXPERTS, TOP_K_ACTUAL, seed=300 + num_tokens, device="cuda"
    )
    ids_pad, _ = pad_topk_to_12(ids, scales)
    local_offset = ep_rank * local_num
    e2p, p2t, total, t2e, t2l, nt = runner_sort_512(ids_pad, local_offset, local_num, tile)
    ref_e2p, ref_p2t, ref_total, ref_t2e, ref_t2l, ref_nt = runner_sort_512_ref(
        ids_pad, local_offset, local_num, tile
    )
    torch.cuda.synchronize()
    nt_i = int(nt.item())
    tot_i = int(total.item())
    assert nt_i == int(ref_nt.item())
    assert tot_i == int(ref_total.item())
    assert torch.equal(e2p, ref_e2p)
    if nt_i > 0:
        assert torch.equal(t2e[:nt_i], ref_t2e[:nt_i])
        assert torch.equal(t2l[:nt_i], ref_t2l[:nt_i])
        assert torch.equal(p2t[:tot_i], ref_p2t[:tot_i])


@_REQUIRES_SM100
@pytest.mark.parametrize("bias_space", ["logit", "score"])
@pytest.mark.parametrize("num_tokens", [1, 16, 128, 1024])
def test_cuda_fused_router_512_top10_matches_reference(bias_space: str, num_tokens: int) -> None:
    gen = torch.Generator().manual_seed(500 + num_tokens)
    logits = (torch.randn((num_tokens, NUM_EXPERTS), generator=gen) * 1.5).to(
        dtype=torch.bfloat16, device="cuda"
    )
    bias = (torch.randn((NUM_EXPERTS,), generator=gen) * 0.3).to(dtype=torch.float32, device="cuda")
    ref_ids, ref_w = sigmoid_logit_bias_routing(
        logits, bias, TOP_K_ACTUAL, 3.16, bias_space=bias_space
    )
    ids_pad, w_pad = fused_sigmoid_logit_bias_router(
        logits, bias, topk=TOP_K_ACTUAL, routed_scale=3.16, bias_space=bias_space
    )
    torch.cuda.synchronize()
    assert torch.equal(ids_pad[:, :TOP_K_ACTUAL], ref_ids)
    assert torch.all(ids_pad[:, TOP_K_ACTUAL:] == -1)
    torch.testing.assert_close(w_pad[:, :TOP_K_ACTUAL], ref_w, atol=1e-5, rtol=1e-5)
    assert torch.all(w_pad[:, TOP_K_ACTUAL:] == 0.0)


@_REQUIRES_SM100
@pytest.mark.parametrize("num_tokens", [1, 3, 16, 65, 256])
def test_cuda_moe_finalize_fp32_matches_reference(num_tokens: int) -> None:
    hidden = 1536
    _, _, ids, scales = _make_routing(
        num_tokens, NUM_EXPERTS, TOP_K_ACTUAL, seed=600 + num_tokens, device="cuda"
    )
    ids_pad, w_pad = pad_topk_to_12(ids, scales)
    e2p, _p2t, total, _t2e, _t2l, _nt = runner_sort_512(ids_pad, 0, 128, 8)
    tot_i = max(1, int(total.item()))
    y = torch.randn((tot_i, hidden), dtype=torch.bfloat16, device="cuda")
    out = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device="cuda")
    run_moe_finalize_fp32(y, e2p, w_pad, out)
    ref = moe_finalize_fp32_ref(y, e2p, w_pad)
    torch.cuda.synchronize()
    # FMA single-rounding in PTX vs separate mul+add double-rounding in PyTorch reference can
    # differ by 1 BF16 ULP at rare midpoint ties on larger batches (e.g. T=65, 256).
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


@_REQUIRES_SM100
@pytest.mark.parametrize(
    ("mode", "n_tile"),
    [
        ("1cta", 8),
        ("1cta", 16),
        ("1cta", 32),
        ("1cta", 64),
        ("2cta", 64),
        ("2cta", 128),
        ("2cta", 256),
    ],
)
@pytest.mark.parametrize("num_tokens", [1, 4, 16, 64, 256, 1024])
def test_cuda_w4a8_clamped_relu2_moe_parity_all_tiles(
    mode: str, n_tile: int, num_tokens: int
) -> None:
    """Verify 1-CTA & 2-CTA CuTe-DSL MoE parity vs both _run_ref and _run_flashinfer_group_gemm."""
    # Keep runtime brisk while exercising every (mode, n_tile) across decode & prefill shapes.
    if mode == "2cta" and n_tile >= 256 and num_tokens < 64:
        pytest.skip("large 2-CTA tiles tested at T >= 64")
    if mode == "1cta" and n_tile == 8 and num_tokens == 1024:
        pytest.skip("1-CTA tile 8 tested up to T = 256")

    hidden = 1536
    # Use realistic ML5 expert layouts: (E_local=64, inter=7168) at EP8 for speed + full width.
    e_local = 64
    ep_size = 8
    ep_rank = 1
    inter_local = 7168

    packed = _make_random_packed_experts(e_local, hidden, inter_local, seed=1001, device="cuda")
    gen = torch.Generator(device="cpu").manual_seed(2000 + num_tokens)
    x = (torch.randn((num_tokens, hidden), generator=gen) * 0.4).to(
        dtype=torch.bfloat16, device="cuda"
    )
    _, _, ids, scales = _make_routing(
        num_tokens, e_local * ep_size, TOP_K_ACTUAL, seed=3000 + num_tokens, device="cuda"
    )

    out_cute = run_sm103_w4a8_clamped_relu2_moe(
        x,
        packed,
        ids,
        scales,
        clamp_value=16.0,
        ep_rank=ep_rank,
        ep_size=ep_size,
        force_mode=mode,
        force_n_tile=n_tile,
        fallback_on_unsupported=False,
    )
    out_fi = _run_flashinfer_group_gemm(x, packed, ids, scales, clamp_value=16.0, ep_rank=ep_rank)
    torch.cuda.synchronize()

    m_fi = _parity_metrics(out_cute, out_fi)
    # CuTe-DSL and FlashInfer group_gemm both run W4A8 MXFP8xMXFP4 with BF16 clamped_relu2:
    # expect tight parity (small differences only from tanh.approx vs torch.tanh & reduction order).
    assert m_fi["l2_rel"] < 0.015, f"({mode}, n_tile={n_tile}, T={num_tokens}) vs FI: {m_fi}"
    assert m_fi["cosine_sim"] > 0.9995, f"({mode}, n_tile={n_tile}, T={num_tokens}) vs FI: {m_fi}"

    if num_tokens <= 64:
        out_ref = _run_ref(x, packed, ids, scales, clamp_value=16.0, ep_rank=ep_rank)
        m_ref = _parity_metrics(out_cute, out_ref)
        # W4A8 dynamic MXFP8 quantization vs unquantized BF16 reference typically has ~3-6% l2_rel.
        assert m_ref["l2_rel"] < 0.08, f"({mode}, n_tile={n_tile}, T={num_tokens}) vs ref: {m_ref}"
        assert m_ref["cosine_sim"] > 0.995, (
            f"({mode}, n_tile={n_tile}, T={num_tokens}) vs ref: {m_ref}"
        )


@_REQUIRES_SM100
@pytest.mark.parametrize(
    ("e_local", "ep_size", "inter_local", "ep_rank"),
    [
        (128, 4, 7168, 0),  # EP4 / DEP4 / TEP4 full intermediate
        (64, 8, 7168, 3),  # EP8 / DEP8 / TEP8 full intermediate
        (512, 1, 1792, 0),  # TP4 / EP1 sharded intermediate
        (512, 1, 896, 0),  # TP8 / EP1 (inter % 256 != 0 -> 1-CTA path)
    ],
)
@pytest.mark.parametrize("num_tokens", [1, 16, 256])
def test_cuda_ml5_production_geometries_auto_dispatch(
    e_local: int, ep_size: int, inter_local: int, ep_rank: int, num_tokens: int
) -> None:
    """Test auto tile selection & fused-router entry point across all ML5 production geometries."""
    hidden = 1536
    packed = _make_random_packed_experts(
        e_local, hidden, inter_local, seed=4000 + e_local, device="cuda"
    )
    gen = torch.Generator(device="cpu").manual_seed(5000 + num_tokens)
    x = (torch.randn((num_tokens, hidden), generator=gen) * 0.4).to(
        dtype=torch.bfloat16, device="cuda"
    )
    logits, bias, ids, scales = _make_routing(
        num_tokens, NUM_EXPERTS, TOP_K_ACTUAL, seed=6000 + num_tokens, device="cuda"
    )

    out_prerouted = run_sm103_w4a8_clamped_relu2_moe(
        x,
        packed,
        ids,
        scales,
        clamp_value=16.0,
        ep_rank=ep_rank,
        ep_size=ep_size,
        fallback_on_unsupported=False,
    )
    out_fused = run_sm103_w4a8_clamped_relu2_moe(
        x,
        packed,
        router_logits=logits,
        router_bias=bias,
        topk=TOP_K_ACTUAL,
        routed_scale=3.16,
        clamp_value=16.0,
        ep_rank=ep_rank,
        ep_size=ep_size,
        fallback_on_unsupported=False,
    )
    out_fi = _run_flashinfer_group_gemm(x, packed, ids, scales, clamp_value=16.0, ep_rank=ep_rank)
    torch.cuda.synchronize()

    m_fi = _parity_metrics(out_prerouted, out_fi)
    m_fused = _parity_metrics(out_fused, out_prerouted)
    assert m_fi["l2_rel"] < 0.015, f"geometry={(e_local, inter_local, num_tokens)} vs FI: {m_fi}"
    assert m_fused["l2_rel"] < 1e-4, f"fused router mismatch: {m_fused}"


@_REQUIRES_SM100
def test_cuda_empty_local_experts_and_all_negative_fc1() -> None:
    """Edge cases: (1) zero tokens routed to this EP rank; (2) all FC1 outputs <= 0 -> exact 0."""
    hidden, inter_local, e_local, ep_size = 1536, 1792, 128, 4
    packed = _make_random_packed_experts(e_local, hidden, inter_local, seed=7001, device="cuda")
    x = torch.randn((16, hidden), dtype=torch.bfloat16, device="cuda") * 0.3

    # Case 1: every token routes exclusively to rank 0 (experts 0..9), while we run ep_rank = 2.
    ids_remote = (
        torch.arange(TOP_K_ACTUAL, dtype=torch.int32, device="cuda")
        .unsqueeze(0)
        .expand(16, -1)
        .contiguous()
    )
    scales = torch.full((16, TOP_K_ACTUAL), 0.316, dtype=torch.float32, device="cuda")
    for mode, n_tile in (("1cta", 8), ("2cta", 64)):
        out = run_sm103_w4a8_clamped_relu2_moe(
            x,
            packed,
            ids_remote,
            scales,
            clamp_value=16.0,
            ep_rank=2,
            ep_size=ep_size,
            force_mode=mode,
            force_n_tile=n_tile,
            fallback_on_unsupported=False,
        )
        torch.cuda.synchronize()
        assert torch.all(out == 0.0), f"Expected exact zeros on empty EP rank ({mode}, {n_tile})"

    # Case 2: zero input x -> all FC1 outputs = 0 -> amax = 0 in every MXFP8 block -> exact 0 output.
    x_zero = torch.zeros((16, hidden), dtype=torch.bfloat16, device="cuda")
    ids_local = (
        torch.arange(TOP_K_ACTUAL, dtype=torch.int32, device="cuda")
        .unsqueeze(0)
        .expand(16, -1)
        .contiguous()
    )
    for mode, n_tile in (("1cta", 8), ("2cta", 64)):
        out = run_sm103_w4a8_clamped_relu2_moe(
            x_zero,
            packed,
            ids_local,
            scales,
            clamp_value=16.0,
            ep_rank=0,
            ep_size=ep_size,
            force_mode=mode,
            force_n_tile=n_tile,
            fallback_on_unsupported=False,
        )
        torch.cuda.synchronize()
        assert torch.all(out == 0.0), f"Expected exact zeros on zero input ({mode}, {n_tile})"


@_REQUIRES_SM100
@pytest.mark.parametrize(
    "mode,n_tile,num_tokens", [("1cta", 8, 16), ("1cta", 16, 64), ("2cta", 128, 512)]
)
def test_cuda_graph_capture_and_replay_zero_sync(mode: str, n_tile: int, num_tokens: int) -> None:
    """Verify 100% CUDA-graph capture & replay with static Sm103MoeWorkspace and changing inputs."""
    hidden, inter_local, e_local, ep_size = 1536, 7168, 64, 8
    packed = _make_random_packed_experts(e_local, hidden, inter_local, seed=8001, device="cuda")
    ws = Sm103MoeWorkspace(num_tokens, e_local, inter_local, hidden, n_tile, torch.device("cuda"))

    x_buf = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="cuda") * 0.3
    _, _, ids0, scales0 = _make_routing(
        num_tokens, NUM_EXPERTS, TOP_K_ACTUAL, seed=8002, device="cuda"
    )
    ids_buf = ids0.clone()
    scales_buf = scales0.clone()
    out_buf = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device="cuda")

    # Warmup compile & cache on side stream before graph capture.
    warmup_stream = torch.cuda.Stream()
    with torch.cuda.stream(warmup_stream):
        run_sm103_w4a8_clamped_relu2_moe(
            x_buf,
            packed,
            ids_buf,
            scales_buf,
            clamp_value=16.0,
            ep_rank=0,
            ep_size=ep_size,
            force_mode=mode,
            force_n_tile=n_tile,
            output=out_buf,
            workspace=ws,
            fallback_on_unsupported=False,
        )
    warmup_stream.synchronize()

    # Capture CUDA graph (fails immediately if any D2H sync exists).
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_sm103_w4a8_clamped_relu2_moe(
            x_buf,
            packed,
            ids_buf,
            scales_buf,
            clamp_value=16.0,
            ep_rank=0,
            ep_size=ep_size,
            force_mode=mode,
            force_n_tile=n_tile,
            output=out_buf,
            workspace=ws,
            fallback_on_unsupported=False,
        )

    # Replay with completely new input activations and routing assignments.
    x_new = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="cuda") * 0.3
    _, _, ids_new, scales_new = _make_routing(
        num_tokens, NUM_EXPERTS, TOP_K_ACTUAL, seed=8099, device="cuda"
    )
    x_buf.copy_(x_new)
    ids_buf.copy_(ids_new)
    scales_buf.copy_(scales_new)
    graph.replay()
    torch.cuda.synchronize()

    eager = run_sm103_w4a8_clamped_relu2_moe(
        x_new,
        packed,
        ids_new,
        scales_new,
        clamp_value=16.0,
        ep_rank=0,
        ep_size=ep_size,
        force_mode=mode,
        force_n_tile=n_tile,
        fallback_on_unsupported=False,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_buf, eager)


@_REQUIRES_SM100
def test_cuda_latency_microbenchmark_vs_flashinfer_group_gemm() -> None:
    """Latency microbenchmark comparing SM103 CuTe-DSL MoE vs _run_flashinfer_group_gemm.

    Sweeps ``T in {1, 4, 16, 64, 256, 1024}`` across ML5's three core geometries:
    - ``(E_local=128, inter=7168)`` (EP4 / DEP4 / TEP4)
    - ``(E_local=64,  inter=7168)`` (EP8 / DEP8 / TEP8)
    - ``(E_local=512, inter=1792)`` (TP4 / EP1)
    """
    hidden = 1536
    warmup_iters = 5
    bench_iters = 20
    geometries = [
        (128, 4, 7168),
        (64, 8, 7168),
        (512, 1, 1792),
    ]
    token_counts = [1, 4, 16, 64, 256, 1024]

    def _time_us(fn: Any) -> float:
        for _ in range(warmup_iters):
            fn()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(bench_iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        return float(start.elapsed_time(end) * 1000.0 / bench_iters)

    rows_summary: list[str] = []
    for e_local, ep_size, inter_local in geometries:
        packed = _make_random_packed_experts(
            e_local, hidden, inter_local, seed=9000 + e_local, device="cuda"
        )
        for num_tokens in token_counts:
            x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="cuda") * 0.4
            _, _, ids, scales = _make_routing(
                num_tokens, NUM_EXPERTS, TOP_K_ACTUAL, seed=9100 + num_tokens, device="cuda"
            )
            n_tile, use_2cta = choose_n_tile(num_tokens, e_local, inter_local, hidden=hidden)
            ws = Sm103MoeWorkspace(
                num_tokens, e_local, inter_local, hidden, n_tile, torch.device("cuda")
            )
            out_buf = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device="cuda")

            cute_us = _time_us(
                lambda: run_sm103_w4a8_clamped_relu2_moe(
                    x,
                    packed,
                    ids,
                    scales,
                    clamp_value=16.0,
                    ep_rank=0,
                    ep_size=ep_size,
                    output=out_buf,
                    workspace=ws,
                    fallback_on_unsupported=False,
                )
            )
            fi_us = _time_us(
                lambda: _run_flashinfer_group_gemm(
                    x, packed, ids, scales, clamp_value=16.0, ep_rank=0
                )
            )
            speedup = fi_us / max(cute_us, 1e-3)
            rows_summary.append(
                f"E={e_local:3d} I={inter_local:4d} T={num_tokens:4d} "
                f"({'2cta' if use_2cta else '1cta'}:{n_tile:3d}) "
                f"cute={cute_us:7.1f}us fi_gg={fi_us:7.1f}us speedup={speedup:5.2f}x"
            )
            assert cute_us > 0.0 and fi_us > 0.0

    # Emit concise table when run with pytest -s.
    print("\n--- SM103 W4A8 clamped_relu2 MoE Microbenchmark ---")
    for line in rows_summary:
        print(line)
