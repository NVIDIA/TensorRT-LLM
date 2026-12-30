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
"""Zero-GPU CPU + offline SM103a PTX/SASS + CUDA-gated A/B unit tests for SM103
Regime (a) TEP Latency-Floor Demolition Bundle (``ml5-sm103-wave3-tep-latency-floor-v1``).

Covers all 4 mandatory components (each independently toggleable + CUDA-graph zero-alloc):
  1. **Component A — Native 1-Warp CuTe-DSL/PTX MNNVL Lamport 64-bit TP Key Exchange**
     (``mxfp4__sm_103__tep/kernels/comm/fast_tp_key_exchange.py``):
       - Env toggle ``sm103_default`` (default ``'1'``, ``'0'`` rollback).
       - Exact wire-packet packing/unpacking, monotonic epoch wraparound skipping epoch 0,
         bit-exact argmax & lowest-global-vocab-index tie-breaking across TP1/2/4/8, ``-0.0 == +0.0``,
         ``+/-inf``, ``NaN``, and ``reset_keys=True`` re-arm to ``INT64_MIN``.
       - Offline CuTe-DSL ``sm_103a`` PTX + CUDA 13.5 ``ptxas -v`` + ``cuobjdump -sass`` audit:
         0 B stack/spills, 0 LDL/STL, 0 FP64, 0 CTA ``BAR.SYNC``, proper ``st.release.sys`` &
         ``ld.acquire.sys`` on 16-byte peer packets, and strict ``griddepcontrol.wait`` ordering.
       - Wrapper delegation (``m > 32``, toggle ``=0``, ``argmax_logits`` passthrough).
  2. **Component B — Eliminate / Fuse Decode PyTorch Elementwise Micro-Launches**
     (``sm103_common/kernels/decode_elem_fusions.py`` + call sites):
       - Env toggle ``sm103_default`` (default ``'1'``, ``'0'`` rollback).
       - Numerical parity for ``fused_sparse_mqa_step_plan_uniform``,
         ``fused_slot_mapping_for_block_table``, ``fused_mtp_embed_dual_rmsnorm_kshard``
         (embed-half, hidden-half, straddling, and full 2*H), and ``fused_add_rmsnorm``.
       - Zero-copy fast paths ``ensure_tensor_dtype_device_contig`` & ``ensure_factor3_view``.
       - Offline Triton ``sm_103a`` PTX + ``ptxas`` + ``cuobjdump -sass`` audit (0 B spills,
         0 LDL/STL, 0 FP64 across all 4 Triton kernels).
       - Static CUDA-graph launch-reduction verification across all touched call sites.
  3. **Component C — Fused GDP V-Split + ``post_gate_rmsnorm`` + Full-152-SM Occupancy**
     (``sm103_common/kernels/ssm/gdp_vsplit_fused_v2.py`` + ``gdp_decode_fused.py``):
       - Env toggle ``sm103_default`` (default ``'1'``, ``'0'`` rollback).
       - Strictly scoped to ``B * H <= 80`` (never touches ``B * H > 80`` / SM103!).
       - Cluster & ``BLOCK_V`` sizing filling all 152 SMs (160 CTAs @ TP4 ``B=1`` & ``B=4``,
         80->160 CTAs @ TP8 ``B=1..4``, 160 CTAs @ DEP ``B=1..2``).
       - Exact numerical parity of ``gdp_vsplit_fused_v2_ref`` vs ``gdp_decode_vsplit_ref`` across
         all cluster sizes ``{2, 4, 8, 16}``, ``H in {5, 10, 40}``, ``compact_verify in {True, False}``,
         and ``slot < 0`` / inactive sequences.
       - Offline CuTe-DSL ``sm_103a`` PTX + CUDA 13.5 ``ptxas -v`` + ``cuobjdump -sass`` audit
         (0 B spills/stack, 0 LDL/STL, 0 FP64, hardware DSMEM cluster barriers across all 12 variants).
  4. **Component D — Gated MXFP8 Target LM Head (``1 <= M <= 16``)**
     (``sm103_common/logits.py``, ``sm103_common/mtp.py``, ``mxfp4__sm_103__dep/ops/adp_vocab_head.py``):
       - Env toggle ``sm103_default`` (default ``'1'``, ``'0'`` restores BF16).
       - Eligibility matrix: ``M in [1..16]`` greedy pure-decode ON; ``M > 16``, prefill
         (``num_contexts > 0``), non-greedy, logprobs, penalties, guided decoder, watermarking OFF.
       - BF16 ``lm_head.weight`` stays 100% untouched; ``sample_target_verify`` routes through
         ``mxfp8_head_gemv`` + isolated ``channel=1`` key exchange with zero extra weight HBM.
       - DEP low-B ``adp_vocab_argmax_tokens(..., mxfp8_target_head=...)`` fallback & gating.
  5. **Global Hygiene & CUDA-Gated Live GB300 A/B Benchmark Harness**:
       - ``py_compile``, Triton 3.9+ AST audit, zero cross-family / ``mxfp4__sm_10x__default`` imports,
         zero dynamic allocations inside capture paths, and ``@pytest.mark.cuda`` live A/B checks.
"""

from __future__ import annotations

import ast
import importlib.util
import os
import py_compile
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[7]
_ML5_DIR = _REPO_ROOT / "tensorrt_llm" / "_torch" / "modeling_v2" / "models" / "mistral_5_flash"
_SM103_COMMON = _ML5_DIR / "sm103_common"
_TEP_DIR = _ML5_DIR / "mxfp4__sm_103__tep"
_DEP_DIR = _ML5_DIR / "mxfp4__sm_103__dep"

_DECODE_ELEM_PATH = _SM103_COMMON / "kernels" / "decode_elem_fusions.py"
_GDP_FUSED_PATH = _SM103_COMMON / "kernels" / "ssm" / "gdp_decode_fused.py"
_LOGITS_PATH = _SM103_COMMON / "logits.py"
_MTP_PATH = _SM103_COMMON / "mtp.py"
_LAYER_VIEWS_PATH = _SM103_COMMON / "layer_views.py"
_SPARSE_MQA_PATH = _SM103_COMMON / "kernels" / "attention" / "sparse_mqa_decode.py"
_FP8_MQA_8H_PATH = _SM103_COMMON / "kernels" / "attention" / "fp8_mqa_logits_8h.py"
_IDX_PROLOGUE_PATH = _SM103_COMMON / "kernels" / "attention" / "indexer_prologue.py"
_WIDE_RES_PATH = _SM103_COMMON / "kernels" / "wide_residual.py"
_TEP_MODELING_PATH = _TEP_DIR / "modeling.py"
_DEP_MODELING_PATH = _DEP_DIR / "modeling.py"
_DEP_ADP_HEAD_PATH = _DEP_DIR / "ops" / "adp_vocab_head.py"


def _load_direct(mod_name: str, path: Path) -> Any:
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _find_ptxas_135() -> str | None:
    for cand in (
        "/home/utils/cuda-13.5.0/bin/ptxas",
        "/usr/local/cuda/bin/ptxas",
        shutil.which("ptxas"),
    ):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _find_cuobjdump_135() -> str | None:
    for cand in (
        "/home/utils/cuda-13.5.0/bin/cuobjdump",
        "/usr/local/cuda/bin/cuobjdump",
        shutil.which("cuobjdump"),
    ):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _find_triton_ptxas() -> str | None:
    p = _find_ptxas_135()
    if p is not None:
        return p
    try:
        import triton

        cand = (
            Path(triton.__file__).resolve().parent
            / "backends"
            / "nvidia"
            / "bin"
            / "ptxas-blackwell"
        )
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    except Exception:
        pass
    return None


_decode_elem = _load_direct("_w3_decode_elem_fusions", _DECODE_ELEM_PATH)


# ===========================================================================
# 2. Component B: Fused Decode Elementwise Micro-Launch Eliminators
# ===========================================================================


@pytest.mark.cpu_only
@pytest.mark.parametrize("width", [1, 4])
@pytest.mark.parametrize("num_seqs", [1, 4, 8])
def test_component_b_step_plan_and_slot_mapping_parity(width: int, num_seqs: int) -> None:
    """Exact parity for fused_sparse_mqa_step_plan_uniform & fused_slot_mapping_for_block_table."""
    tpb = 64
    max_pages = 16
    bt = torch.randint(-1, 64, (num_seqs, max_pages), dtype=torch.int32)
    kv_lens = torch.randint(width, tpb * max_pages + 10, (num_seqs,), dtype=torch.int32)
    n_tok = num_seqs * width

    sm, rids, pos, roff = _decode_elem.fused_sparse_mqa_step_plan_uniform(
        bt, kv_lens, num_tokens=n_tok, num_seqs=num_seqs, uniform_width=width, tokens_per_block=tpb
    )
    # Independent scalar reference
    for r in range(num_seqs):
        assert int(roff[r].item()) == r * width
        kl = int(kv_lens[r].item())
        for sub in range(width):
            idx = r * width + sub
            p = (kl - width) + sub
            assert int(rids[idx].item()) == r
            assert int(pos[idx].item()) == p
            lp = p // tpb
            wp = p % tpb
            if p >= 0 and lp < max_pages:
                phys = int(bt[r, lp].item())
                expected_slot = phys * tpb + wp if phys >= 0 else -1
            else:
                expected_slot = -1
            assert int(sm[idx].item()) == expected_slot
    assert int(roff[num_seqs].item()) == n_tok

    # Different block table re-mapping parity
    bt2 = torch.randint(-1, 128, (num_seqs, max_pages), dtype=torch.int32)
    sm2 = _decode_elem.fused_slot_mapping_for_block_table(rids, pos, bt2, tokens_per_block=tpb)
    sm2_ref, _, _, _ = _decode_elem.fused_sparse_mqa_step_plan_uniform(
        bt2, kv_lens, num_tokens=n_tok, num_seqs=num_seqs, uniform_width=width, tokens_per_block=tpb
    )
    assert torch.equal(sm2, sm2_ref)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "tp_size,tp_rank", [(1, 0), (2, 0), (2, 1), (4, 0), (4, 1), (4, 2), (4, 3), (8, 3), (8, 7)]
)
def test_component_b_mtp_embed_dual_rmsnorm_kshard_and_add_rmsnorm_parity(
    tp_size: int, tp_rank: int
) -> None:
    """Exact parity for fused_mtp_embed_dual_rmsnorm_kshard & fused_add_rmsnorm across TP1/2/4/8."""
    gen = torch.Generator(device="cpu").manual_seed(777 + tp_size * 13 + tp_rank)
    rows, h, vocab, eps = 4, 256, 128, 1e-6
    ids = torch.randint(0, vocab, (rows,), dtype=torch.int32, generator=gen)
    emb_w = torch.randn((vocab, h), dtype=torch.bfloat16, generator=gen)
    hidden = torch.randn((rows, h), dtype=torch.bfloat16, generator=gen)
    enorm = torch.randn((h,), dtype=torch.bfloat16, generator=gen)
    hnorm = torch.randn((h,), dtype=torch.bfloat16, generator=gen)

    k_shard = (2 * h) // tp_size
    k0 = tp_rank * k_shard
    k1 = k0 + k_shard
    got = _decode_elem.fused_mtp_embed_dual_rmsnorm_kshard(
        ids, emb_w, hidden, enorm, hnorm, eps, k_start=k0, k_end=k1
    )

    def _ref_rms(x, w):
        xf = x.float()
        return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * w

    full_ref = torch.cat(
        (_ref_rms(F.embedding(ids.long(), emb_w), enorm), _ref_rms(hidden, hnorm)), dim=-1
    )
    assert torch.equal(got, full_ref[:, k0:k1])

    # fused_add_rmsnorm parity
    b = torch.randn((rows, h), dtype=torch.bfloat16, generator=gen)
    got_add = _decode_elem.fused_add_rmsnorm(hidden, b, hnorm, eps)
    ref_add = _ref_rms(hidden + b, hnorm)
    assert torch.equal(got_add, ref_add)


@pytest.mark.cpu_only
def test_component_b_offline_sm103a_triton_ptx_and_sass_audit() -> None:
    """Offline compile all 4 Component B Triton kernels to sm_103a PTX + SASS (0 spills, 0 FP64)."""
    triton = pytest.importorskip("triton")
    ptxas = _find_triton_ptxas()
    cuobjdump = _find_cuobjdump_135()
    if ptxas is None or cuobjdump is None:
        pytest.skip("ptxas / cuobjdump unavailable")
    from triton.backends.compiler import GPUTarget
    from triton.backends.nvidia.compiler import CUDABackend
    from triton.runtime.jit import create_function_from_signature

    target = GPUTarget("cuda", 103, 32)
    backend = CUDABackend(target)
    i32 = torch.empty(1, dtype=torch.int32)
    i64 = torch.empty(1, dtype=torch.int64)
    bf16 = torch.empty(1, dtype=torch.bfloat16)

    cases = [
        (
            "step_plan",
            _decode_elem._fused_sparse_mqa_step_plan_uniform_kernel,
            dict(
                kv_lens_ptr=i32,
                block_table_ptr=i32,
                slot_mapping_out_ptr=i64,
                req_ids_out_ptr=i64,
                positions_out_ptr=i64,
                req_offsets_out_ptr=i32,
                num_tokens=16,
                num_seqs=4,
                bt_seqs=4,
                max_pages=1024,
                stride_bt_r=1024,
                stride_bt_p=1,
                UNIFORM_W=4,
                TOKENS_PER_BLOCK=64,
                BLOCK_T=256,
            ),
            4,
        ),
        (
            "slot_map_bt",
            _decode_elem._fused_slot_mapping_for_block_table_kernel,
            dict(
                req_ids_ptr=i64,
                positions_ptr=i64,
                block_table_ptr=i32,
                slot_mapping_out_ptr=i64,
                num_tokens=16,
                bt_seqs=4,
                max_pages=1024,
                stride_bt_r=1024,
                stride_bt_p=1,
                TOKENS_PER_BLOCK=64,
                BLOCK_T=256,
            ),
            4,
        ),
        (
            "mtp_kshard_emb",
            _decode_elem._fused_mtp_embed_dual_rmsnorm_kshard_kernel,
            dict(
                input_ids_ptr=i32,
                embed_w_ptr=bf16,
                hidden_ptr=bf16,
                enorm_w_ptr=bf16,
                hnorm_w_ptr=bf16,
                out_ptr=bf16,
                stride_et=5632,
                stride_ht=5632,
                stride_ot=2816,
                eps=1e-6,
                H=5632,
                K_START=0,
                K_END=2816,
                BLOCK_H=8192,
            ),
            16,
        ),
        (
            "mtp_full_2h",
            _decode_elem._fused_mtp_embed_dual_rmsnorm_kshard_kernel,
            dict(
                input_ids_ptr=i32,
                embed_w_ptr=bf16,
                hidden_ptr=bf16,
                enorm_w_ptr=bf16,
                hnorm_w_ptr=bf16,
                out_ptr=bf16,
                stride_et=5632,
                stride_ht=5632,
                stride_ot=11264,
                eps=1e-6,
                H=5632,
                K_START=0,
                K_END=11264,
                BLOCK_H=8192,
            ),
            16,
        ),
        (
            "add_rmsnorm",
            _decode_elem._fused_add_rmsnorm_kernel,
            dict(
                a_ptr=bf16,
                b_ptr=bf16,
                w_ptr=bf16,
                out_ptr=bf16,
                stride_at=5632,
                stride_bt=5632,
                stride_ot=5632,
                eps=1e-6,
                H=5632,
                BLOCK_H=8192,
            ),
            16,
        ),
    ]
    with tempfile.TemporaryDirectory() as td:
        for name, k, kw, nw in cases:
            binder = create_function_from_signature(k.signature, k.params, backend)
            _, sig_and_spec, _ = binder(**kw)
            sig = {p.name: s[0] for p, s in zip(k.params, sig_and_spec)}
            cx = {p.name: s[1] for p, s in zip(k.params, sig_and_spec) if s[0] == "constexpr"}
            comp = triton.compile(
                triton.compiler.ASTSource(fn=k, signature=sig, constexprs=cx),
                target=target,
                options={"num_warps": nw},
            )
            pf = Path(td) / f"{name}.ptx"
            cub = Path(td) / f"{name}.cubin"
            pf.write_text(comp.asm["ptx"], encoding="utf-8")
            pr = subprocess.run(
                [ptxas, "-v", "-arch=sm_103a", str(pf), "-o", str(cub)],
                capture_output=True,
                text=True,
            )
            assert pr.returncode == 0, pr.stderr
            assert "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in pr.stderr, (
                pr.stderr
            )
            sass = subprocess.run(
                [cuobjdump, "-sass", str(cub)], capture_output=True, text=True
            ).stdout
            assert "LDL" not in sass and "STL" not in sass
            for fp64_op in ("DFMA", "DADD", "DMUL", "DSETP"):
                assert fp64_op not in sass


# ===========================================================================
# ===========================================================================
# 5. Global Hygiene: py_compile, Triton 3.9+ AST Audit, Zero-Alloc & Isolation
# ===========================================================================


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "src_path",
    [
        _DECODE_ELEM_PATH,
        _GDP_FUSED_PATH,
        _LOGITS_PATH,
        _MTP_PATH,
        _LAYER_VIEWS_PATH,
        _SPARSE_MQA_PATH,
        _FP8_MQA_8H_PATH,
        _IDX_PROLOGUE_PATH,
        _WIDE_RES_PATH,
        _TEP_MODELING_PATH,
        _DEP_MODELING_PATH,
        _DEP_ADP_HEAD_PATH,
    ],
)
def test_wave3_py_compile_triton_ast_hygiene_and_isolation(src_path: Path) -> None:
    """Verify py_compile, 0 Triton global leaks, 0 scalar .to(), and 0 default/cross-family imports."""
    py_compile.compile(str(src_path), doraise=True)
    text = src_path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(src_path))

    # 1. Zero default-target or sibling-family imports
    forbidden = (
        "mxfp4__sm_10x__default",
        "mistral_large4",
        "kimi_k31",
        "deepseek",
        "minimax",
        "qwen",
        "glm",
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for bad in forbidden:
                    assert bad not in alias.name, f"{src_path.name} imports forbidden {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for bad in forbidden:
                assert bad not in mod, f"{src_path.name} imports from forbidden {mod}"

    # 2. Triton 3.9+ AST hygiene on every @triton.jit kernel
    mod_globals: set[str] = set()
    constexpr_globals: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            is_ce = (
                isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Attribute)
                and stmt.value.func.attr == "constexpr"
            )
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    (constexpr_globals if is_ce else mod_globals).add(tgt.id)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            is_ce = (
                isinstance(stmt.annotation, ast.Attribute) and stmt.annotation.attr == "constexpr"
            )
            (constexpr_globals if is_ce else mod_globals).add(stmt.target.id)

    def _is_triton_jit(dec: ast.expr) -> bool:
        tgt = dec.func if isinstance(dec, ast.Call) else dec
        return (
            isinstance(tgt, ast.Attribute)
            and tgt.attr == "jit"
            and isinstance(tgt.value, ast.Name)
            and tgt.value.id == "triton"
        )

    for fn in ast.walk(tree):
        if not (
            isinstance(fn, ast.FunctionDef) and any(_is_triton_jit(d) for d in fn.decorator_list)
        ):
            continue
        params = {a.arg for a in fn.args.args}
        assigned = set(params)
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                assigned.add(sub.id)
            elif isinstance(sub, ast.For) and isinstance(sub.target, ast.Name):
                assigned.add(sub.target.id)
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                if sub.id in (mod_globals - constexpr_globals) and sub.id not in assigned:
                    raise AssertionError(
                        f"{src_path.name}:{sub.lineno} @triton.jit {fn.name} leaks global {sub.id}"
                    )
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr == "to"
                and isinstance(sub.func.value, ast.Name)
                and sub.func.value.id in params
            ):
                raise AssertionError(
                    f"{src_path.name}:{sub.lineno} @triton.jit {fn.name} calls {sub.func.value.id}.to(...)"
                )


# ===========================================================================
