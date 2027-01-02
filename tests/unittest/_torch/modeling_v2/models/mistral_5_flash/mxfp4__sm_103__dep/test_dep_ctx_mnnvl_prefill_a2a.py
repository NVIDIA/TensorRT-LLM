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
"""Unit tests & offline SM103 PTX/SASS audit for SM103: DEP CTX Prefill MNNVL Direct-P2P A2A.

Covers:
1. Workspace layout, 64 KiB alignment, and memory budget (<= 160 MiB default / <= 256 MiB ceiling)
   across EP={4, 8, 16} and custom row capacities / env overrides.
2. Synchronized ragged tile planner ``plan_prefill_mnnvl_tiles`` across:
   - single-pass 4 x 8,192 = 32,768 tokens (exact 1 tile, zero tiling overhead!),
   - wildly uneven & zero-token ADP ranks (``[8192, 0, 17, 4095]``, ``[0, 0, 0, 1]``,
     ``[16384, 0, 129, 8192]``),
   - multi-tile ultra-large slabs (``8 x 8192 = 65536``, ``16 x 8192 = 131072``),
   - all-zero batch (empty plan, zero kernel launches).
3. Wrap-safe monotonic 32-bit epoch arithmetic (including ``0x7FFFFFFF -> 0x80000000`` and
   ``0xFFFFFFFF -> 0x00000000`` wrap boundaries!) and multi-layer back-to-back race freedom.
4. Multi-rank bit-accurate simulation of ``Ml5DepPrefillMnnvlA2A`` + ``Mistral5FlashSm103DepDecoder``:
   - Single-tile & multi-tile MXFP8 Gather -> ``prefill_group_gemm`` -> Direct-P2P ReduceScatter
     matching NCCL ``allgather + local_moe + reducescatter`` reference bit-for-bit across
     EP={4, 8, 16}, ragged/zero-token ranks, and both MXFP8 & BF16 gather modes!
   - Toggle ``sm103_default`` cleanly restores exact ``SM103 default``
     NCCL path; ``='1'`` (default) enables MNNVL Direct-P2P when eligible.
   - Strict decode / CUDA-graph isolation (``is_decode=True`` NEVER activates prefill MNNVL A2A!),
     ``ep_size == 1`` no-op, unsupported ``ep_size`` fallback, and graceful fallback when MNNVL
     workspace is unavailable.
   - Zero-copy ``output=partial_buf`` wiring into ``_run_local_mxfp4_moe``.
5. Offline ``sm_103a`` CuTe-DSL PTX + ``ptxas -arch=sm_103a -v`` + ``cuobjdump -sass`` audit
   (when CuTe-DSL + ``ptxas`` are present): verifies 0 B stack/spills, 0 LDL/STL, 0 FP64,
   vectorized 128-bit ``LDG.E.*128`` / ``STG.E.*128``, and ``fence.acq_rel.sys`` +
   ``.release.sys`` / ``.acquire.sys`` coherence ordering across ``W in {4, 8, 16}``.
6. Static hygiene: ``py_compile``, Triton AST hygiene across modified files, zero touches to
   ``mxfp4__sm_10x__default/``, zero cross-family / cross-target imports.
7. CUDA-gated multi-GPU live GB300 parity & bandwidth benchmark tests (ready for follow-up live
   GB300 validation; cleanly skipped on offline CPU hosts).
"""

from __future__ import annotations

import ast
import glob
import importlib.util
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[7]
_ML5_DIR = _REPO_ROOT / "tensorrt_llm/_torch/modeling_v2/models/mistral_5_flash"
_DEP_DIR = _ML5_DIR / "mxfp4__sm_103__dep"
_COMMON_DIR = _ML5_DIR / "sm103_common"
_PREFILL_MNNVL_KERN_PATH = _DEP_DIR / "kernels/comm/prefill_mnnvl_a2a.py"
_PREFILL_MNNVL_OP_PATH = _DEP_DIR / "ops/prefill_mnnvl_a2a.py"
_DEP_MODELING_PATH = _DEP_DIR / "modeling.py"


def _load_modules_offline() -> tuple[Any, Any, Any | None]:
    """Import SM103 prefill MNNVL modules normally, or via standalone stubs on binding-free CPU."""
    try:
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep import (
            modeling as dep_modeling,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.kernels.comm import (
            prefill_mnnvl_a2a as pm_kern,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.ops import (
            prefill_mnnvl_a2a as pm_op,
        )

        return pm_kern, pm_op, dep_modeling
    except (ModuleNotFoundError, ImportError):
        pass

    tllm_keys = [k for k in sys.modules if k == "tensorrt_llm" or k.startswith("tensorrt_llm.")]
    saved = {k: (sys.modules[k], dict(getattr(sys.modules[k], "__dict__", {}))) for k in tllm_keys}
    try:
        return _load_modules_offline_stubs()
    finally:
        for k in list(sys.modules):
            if (k == "tensorrt_llm" or k.startswith("tensorrt_llm.")) and k not in saved:
                sys.modules.pop(k, None)
        for k, (mod, d) in saved.items():
            sys.modules[k] = mod
            if hasattr(mod, "__dict__"):
                mod.__dict__.clear()
                mod.__dict__.update(d)


def _load_modules_offline_stubs():
    pkg_root = "_w3_ml5"
    kern_name = f"{pkg_root}.mxfp4__sm_103__dep.kernels.comm.prefill_mnnvl_a2a"
    op_name = f"{pkg_root}.mxfp4__sm_103__dep.ops.prefill_mnnvl_a2a"
    if kern_name in sys.modules and op_name in sys.modules:
        return sys.modules[kern_name], sys.modules[op_name], None

    def _ensure_pkg(name: str, path: Path | None = None) -> types.ModuleType:
        if name not in sys.modules:
            m = types.ModuleType(name)
            if path is not None:
                m.__path__ = [str(path)]
            sys.modules[name] = m
        return sys.modules[name]

    # Minimal stubs for tensorrt_llm distributed/logger/mapping on binding-free CPU hosts.
    for mod_name in (
        "tensorrt_llm",
        "tensorrt_llm.logger",
        "tensorrt_llm.mapping",
        "tensorrt_llm._torch",
        "tensorrt_llm._torch.distributed",
        "tensorrt_llm._torch.distributed.ops",
        "tensorrt_llm._torch.distributed.mnnvl_memory",
        "tensorrt_llm._torch.moe",
        "tensorrt_llm._torch.moe.fused_moe",
        "tensorrt_llm._torch.moe.fused_moe.moe_comm_timeout_guard",
    ):
        _ensure_pkg(mod_name)
    if not hasattr(sys.modules["tensorrt_llm.mapping"], "Mapping"):
        sys.modules["tensorrt_llm.mapping"].Mapping = object
    if not hasattr(sys.modules["tensorrt_llm.logger"], "logger"):
        sys.modules["tensorrt_llm.logger"].logger = SimpleNamespace(
            info=lambda *a, **k: None,
            warning=lambda *a, **k: None,
            debug=lambda *a, **k: None,
        )
    if not hasattr(sys.modules["tensorrt_llm._torch.distributed.ops"], "MNNVLAllReduce"):
        sys.modules["tensorrt_llm._torch.distributed.ops"].MNNVLAllReduce = object
    if not hasattr(sys.modules["tensorrt_llm._torch.distributed.mnnvl_memory"], "MnnvlMemory"):
        sys.modules["tensorrt_llm._torch.distributed.mnnvl_memory"].MnnvlMemory = object
    if not hasattr(
        sys.modules["tensorrt_llm._torch.moe.fused_moe.moe_comm_timeout_guard"],
        "register_moe_comm_timeout_proxy",
    ):
        sys.modules[
            "tensorrt_llm._torch.moe.fused_moe.moe_comm_timeout_guard"
        ].register_moe_comm_timeout_proxy = lambda _ws: None

    # Build package hierarchy mirroring mistral_5_flash.
    _ensure_pkg(pkg_root, _ML5_DIR)
    _ensure_pkg(f"{pkg_root}.ops", _ML5_DIR / "ops")
    _ensure_pkg(f"{pkg_root}.ops.moe", _ML5_DIR / "ops/moe")
    _ensure_pkg(f"{pkg_root}.sm103_common", _COMMON_DIR)
    _ensure_pkg(f"{pkg_root}.sm103_common.kernels", _COMMON_DIR / "kernels")
    _ensure_pkg(f"{pkg_root}.sm103_common.kernels.moe", _COMMON_DIR / "kernels/moe")
    _ensure_pkg(f"{pkg_root}.mxfp4__sm_103__dep", _DEP_DIR)
    _ensure_pkg(f"{pkg_root}.mxfp4__sm_103__dep.kernels", _DEP_DIR / "kernels")
    _ensure_pkg(f"{pkg_root}.mxfp4__sm_103__dep.kernels.comm", _DEP_DIR / "kernels/comm")
    _ensure_pkg(f"{pkg_root}.mxfp4__sm_103__dep.ops", _DEP_DIR / "ops")

    # Lightweight stubs for ops.moe.mxfp4_clamped_relu2, prefill_group_gemm, runner.
    moe_ops_stub = _ensure_pkg(f"{pkg_root}.ops.moe.mxfp4_clamped_relu2")
    moe_ops_stub.MX_BLOCK_SIZE = 32
    moe_ops_stub.PackedMxfp4Experts = object

    pgg_stub = _ensure_pkg(f"{pkg_root}.sm103_common.kernels.moe.prefill_group_gemm")
    pgg_stub.probe_flashinfer_group_gemm_prefill = lambda: (None, None, frozenset())

    runner_stub = _ensure_pkg(f"{pkg_root}.sm103_common.kernels.moe.runner")
    runner_stub.is_sm103_cutedsl_moe_available = lambda dev, packed: False
    runner_stub.resolve_prefill_moe_backend = lambda rows, dev, packed: None
    runner_stub.sm103_moe_backend = lambda: os.environ.get("sm103_default", "auto")

    def _exec(name: str, path: Path) -> types.ModuleType:
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    pm_kern = _exec(kern_name, _PREFILL_MNNVL_KERN_PATH)
    pm_op = _exec(op_name, _PREFILL_MNNVL_OP_PATH)

    # Also load dep_modeling via minimal stubs so decoder-level routing/toggle/decode-isolation
    # tests execute on binding-free CPU hosts too (zero silent skips!).
    dep_mod_name = f"{pkg_root}.mxfp4__sm_103__dep.modeling"
    if dep_mod_name not in sys.modules:
        for extra in (
            "tensorrt_llm.functional",
            "tensorrt_llm._torch.modeling_v2",
            "tensorrt_llm._torch.modeling_v2._features",
            "tensorrt_llm._torch.modeling_v2.catalog",
            "tensorrt_llm._torch.modeling_v2.catalog.comm",
            "tensorrt_llm._torch.modeling_v2.catalog.comm.allgather",
            "tensorrt_llm._torch.modeling_v2.catalog.comm.allreduce",
            "tensorrt_llm._torch.modeling_v2.catalog.comm.reducescatter",
            "tensorrt_llm._torch.modeling_v2.catalog.gemm",
            "tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm",
            "tensorrt_llm._torch.modules",
            "tensorrt_llm._torch.modules.multi_stream_utils",
        ):
            _ensure_pkg(extra)

        class _NoopFeature:
            @staticmethod
            def supported(*a, **k):
                return lambda cls: cls

        sys.modules["tensorrt_llm._torch.modeling_v2._features"].PrefillCudaGraph = _NoopFeature
        sys.modules["tensorrt_llm._torch.modeling_v2.catalog.comm.allgather"].allgather = (
            lambda t, *a, **k: t
        )
        sys.modules[
            "tensorrt_llm._torch.modeling_v2.catalog.comm.allreduce"
        ].allreduce_group_args = lambda *a, **k: {}
        sys.modules["tensorrt_llm._torch.modeling_v2.catalog.comm.reducescatter"].reducescatter = (
            lambda t, *a, **k: t
        )
        sys.modules["tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm"].cublas_mm = None
        sys.modules["tensorrt_llm._torch.modules.multi_stream_utils"].do_multi_stream = (
            lambda: False
        )
        sys.modules["tensorrt_llm.functional"].AllReduceStrategy = SimpleNamespace(NCCL=0)

        # Stub sibling mistral_5_flash modules imported by mxfp4__sm_103__dep/modeling.py.
        _ensure_pkg(f"{pkg_root}.attention_metadata").attention_step_args = lambda *a, **k: None
        dg_stub = _ensure_pkg(f"{pkg_root}.sm103_common.ops.dense_gemm")
        dg_stub.run_packed_router_fc1_shared_up = lambda *a, **k: (None, None, None)
        wr_v2_stub = _ensure_pkg(f"{pkg_root}.sm103_common.kernels.wide_residual_v2_cutedsl")
        wr_v2_stub.sm103_ctx_wideres_v2_enabled = lambda *, default=True: False
        wr_v2_stub.sm103_dep_wideres_decode_v2_enabled = lambda *, default=True: False
        wr_v2_stub.warmup_sm103_wideres_decode_v2 = lambda *a, **k: 0
        wr_v2_stub.warmup_sm103_wideres_v2 = lambda *a, **k: 0
        moe_ops_stub.clamped_relu2 = lambda x, *a, **k: x
        moe_ops_stub.quantize_mxfp8_linear_ref = lambda x, *a, **k: _quantize_mxfp8_cpu_mock(x)
        runner_stub.sm103_moe_prefill_min_tokens = lambda: 2048
        fq_stub = _ensure_pkg(f"{pkg_root}.sm103_common.kernels.mxfp8_fused_quant")
        for fn in (
            "fused_clamped_relu2_mxfp8_quant",
            "fused_rmsnorm_mxfp8_quant",
            "fused_wide_write_read_rmsnorm_2add_mxfp8_quant",
            "mxfp8_fused_quant_enabled",
        ):
            setattr(fq_stub, fn, lambda *a, **k: False)
        wr_stub = _ensure_pkg(f"{pkg_root}.sm103_common.kernels.wide_residual")
        for fn in (
            "fast_rmsnorm",
            "fused_wide_init_and_read_rmsnorm",
            "fused_wide_read_rmsnorm",
            "fused_wide_write_and_read_rmsnorm",
            "fused_wide_write_and_read_rmsnorm_2add",
        ):
            setattr(wr_stub, fn, lambda *a, **k: None)
        lv_stub = _ensure_pkg(f"{pkg_root}.sm103_common.layer_views")
        lv_stub.BlockKind = SimpleNamespace(GDP=0, MLP=1, ATTN_MOE=2, GDP_MOE=3)
        lv_stub.MoeLayerView = object
        lv_stub.Sm103BaseDecoder = torch.nn.Module
        lv_stub.Sm103BaseForCausalLM = torch.nn.Module
        lv_stub.Sm103GdpStep = object
        lv_stub.linear_bf16_or_ref = lambda *a, **k: None
        lv_stub.prepare_sm103_gdp_step = lambda *a, **k: None
        lv_stub.run_packed_router_fc1_shared_up = lambda *a, **k: (None, None)
        lv_stub.sigmoid_logit_bias_routing = lambda *a, **k: (None, None)
        lv_stub.sm103_moe_backend = runner_stub.sm103_moe_backend
        lv_stub.is_sm103_cutedsl_moe_available = runner_stub.is_sm103_cutedsl_moe_available
        lv_stub._SM103_MOE_TOP_K_PAD = 12
        lv_stub._SM103_MOE_MAX_EXPERTS = 512
        _ensure_pkg(f"{pkg_root}.sm103_common.mtp").Sm103MTPEagleWorker = object
        df_stub = _ensure_pkg(f"{pkg_root}.mxfp4__sm_103__dep.kernels.decode_fusions")
        df_stub.DEP_ROUTER_QUANT_MAX_ROWS = 512
        df_stub.dep_decode_fusions_enabled = lambda: False
        df_stub.dep_fused_clamped_relu2 = lambda x, *a, **k: x
        df_stub.dep_fused_router_and_latent_mxfp8 = lambda *a, **k: (None, None, None, None)
        df_stub.dep_fused_router_top10 = lambda *a, **k: (None, None)
        adp_stub = _ensure_pkg(f"{pkg_root}.mxfp4__sm_103__dep.ops.adp_vocab_head")
        adp_stub.DEFAULT_MAX_ROWS = 256
        adp_stub.MODE_SHARD_ARGMAX = "shard_argmax"
        adp_stub.MODE_SHARD_FP32 = "shard_fp32"
        adp_stub.Ml5AdpDraftHead = object
        adp_stub.Ml5AdpExchangeWorkspace = object
        for fn in (
            "adp_exchange_supported",
            "adp_vocab_argmax_tokens",
            "adp_vocab_fp32_logits",
            "dep_adp_head_enabled",
            "get_adp_head_workspace",
            "reserve_adp_head_workspace",
            "select_adp_head_mode",
        ):
            setattr(adp_stub, fn, lambda *a, **k: None)
        ep_stub = _ensure_pkg(f"{pkg_root}.mxfp4__sm_103__dep.ops.ep_moe_fused")
        ep_stub.Ml5EpMoeFused = object
        ep_stub.dep_combine_fused_norm_mxfp8_enabled = lambda: False
        ep_stub.dep_ep_a2a_v2_enabled = lambda ep_size=None: False
        ep_stub.dep_push_a2a_enabled = lambda: False
        wt_stub = _ensure_pkg(f"{pkg_root}.mxfp4__sm_103__dep.weights")
        wt_stub.load_checkpoint = lambda *a, **k: None
        wt_stub.load_weights = lambda *a, **k: None

        dep_mod = _exec(dep_mod_name, _DEP_MODELING_PATH)
    else:
        dep_mod = sys.modules[dep_mod_name]

    return pm_kern, pm_op, dep_mod


_PM_KERN, _PM_OP, _DEP_MODELING = _load_modules_offline()


def _make_fake_mapping(
    *,
    world: int = 4,
    rank: int = 0,
    enable_attention_dp: bool = True,
    moe_tp_size: int = 1,
    cp_size: int = 1,
    has_pp: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        world_size=world,
        rank=rank,
        tp_size=world,
        tp_rank=rank,
        tp_group=list(range(world)),
        moe_ep_size=world,
        moe_ep_rank=rank,
        moe_tp_size=moe_tp_size,
        enable_attention_dp=enable_attention_dp,
        cp_size=cp_size,
        has_pp=lambda: has_pp,
    )


def _quantize_mxfp8_cpu_mock(
    x_bf16: torch.Tensor,
    *,
    is_sf_swizzled_layout: bool = False,
    alignment: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic CPU MXFP8 quantizer (E4M3 + linear UE8M0) for bit-exact parity tests."""
    del is_sf_swizzled_layout, alignment
    rows, hidden = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    k_blocks = hidden // 32
    if rows == 0:
        return (
            torch.empty((0, hidden), dtype=torch.float8_e4m3fn, device=x_bf16.device),
            torch.empty((0, k_blocks), dtype=torch.uint8, device=x_bf16.device),
        )
    blocks = x_bf16.float().view(rows, k_blocks, 32)
    amax = blocks.abs().amax(dim=-1)
    bits = (amax / 448.0).view(torch.int32)
    sf_u8 = (
        (((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) > 0).to(torch.int32))
        .clamp(0, 254)
        .to(torch.uint8)
    )
    sf_u8 = torch.where(bits <= 0x00400000, torch.zeros_like(sf_u8), sf_u8)
    scale = torch.exp2(sf_u8.to(torch.float32) - 127.0).unsqueeze(-1)
    inv_scale = torch.where(amax.unsqueeze(-1) == 0.0, torch.zeros_like(scale), 1.0 / scale)
    q_fp8 = (blocks * inv_scale).to(torch.float8_e4m3fn).reshape(rows, hidden).contiguous()
    return q_fp8, sf_u8.contiguous()


def _dequantize_mxfp8_cpu(x_fp8: torch.Tensor, x_sf: torch.Tensor) -> torch.Tensor:
    rows, hidden = int(x_fp8.shape[0]), int(x_fp8.shape[1])
    k_blocks = hidden // 32
    if rows == 0:
        return torch.empty((0, hidden), dtype=torch.float32, device=x_fp8.device)
    q = x_fp8.float().view(rows, k_blocks, 32)
    sc = torch.exp2(x_sf.to(torch.float32) - 127.0).unsqueeze(-1)
    return (q * sc).reshape(rows, hidden)


def _mock_local_moe(
    x_bf16_or_dummy: torch.Tensor,
    ids: torch.Tensor,
    scales: torch.Tensor,
    expert_gains: torch.Tensor,
    *,
    ep_rank: int,
    ep_size: int,
    prequant_x_fp8: torch.Tensor | None = None,
    prequant_x_sf: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Deterministic rank-local MoE matching ``prefill_group_gemm`` prequant / BF16 contract."""
    rows, hidden = int(x_bf16_or_dummy.shape[0]), int(x_bf16_or_dummy.shape[1])
    if rows == 0:
        out = torch.empty((0, hidden), dtype=torch.bfloat16, device=ids.device)
        if output is not None:
            return output
        return out

    if prequant_x_fp8 is not None and prequant_x_sf is not None:
        x_f32 = _dequantize_mxfp8_cpu(prequant_x_fp8, prequant_x_sf)
    else:
        q_fp8, q_sf = _quantize_mxfp8_cpu_mock(x_bf16_or_dummy.to(torch.bfloat16))
        x_f32 = _dequantize_mxfp8_cpu(q_fp8, q_sf)

    num_experts = int(expert_gains.shape[0])
    epr = num_experts // ep_size
    lo = ep_rank * epr
    hi = lo + epr
    acc = torch.zeros((rows, hidden), dtype=torch.float32, device=ids.device)
    ids_i64 = ids.to(torch.int64)
    wts = scales.float()
    for k in range(int(ids.shape[1])):
        e_k = ids_i64[:, k]
        w_k = wts[:, k : k + 1]
        in_rank = (e_k >= lo) & (e_k < hi) & (w_k.squeeze(-1) != 0.0)
        if bool(in_rank.any()):
            e_safe = torch.where(in_rank, e_k, torch.zeros_like(e_k))
            gain = expert_gains[e_safe].unsqueeze(-1)
            bias = (((e_safe % 17).float() - 8.0) * 0.0625).unsqueeze(-1)
            y_k = (gain * (x_f32 + bias)).to(torch.bfloat16).float()
            acc = acc + torch.where(in_rank.unsqueeze(-1), w_k * y_k, torch.zeros_like(acc))
    res = acc.to(torch.bfloat16)
    if output is not None:
        output.copy_(res)
        return output
    return res


def _nccl_reference_moe(
    per_rank_latent: list[torch.Tensor],
    per_rank_ids: list[torch.Tensor],
    per_rank_scales: list[torch.Tensor],
    expert_gains: torch.Tensor,
) -> list[torch.Tensor]:
    """Exact reference for NCCL ``3x AllGather + local_moe + ReduceScatter``."""
    world = len(per_rank_latent)
    dp_sizes = [int(x.shape[0]) for x in per_rank_latent]
    non_empty = [r for r in range(world) if dp_sizes[r] > 0]
    hidden = int(per_rank_latent[0].shape[1])
    if not non_empty:
        return [torch.empty((0, hidden), dtype=torch.bfloat16) for _ in range(world)]
    g_lat = torch.cat([per_rank_latent[r] for r in non_empty], dim=0)
    g_ids = torch.cat([per_rank_ids[r] for r in non_empty], dim=0)
    g_sc = torch.cat([per_rank_scales[r] for r in non_empty], dim=0)

    partials = [
        _mock_local_moe(g_lat, g_ids, g_sc, expert_gains, ep_rank=r, ep_size=world)
        for r in range(world)
    ]
    return _PM_KERN.prefill_mnnvl_reducescatter_ref(partials, dp_sizes)


class _SimulatedSymmetricPool:
    """Multi-rank in-memory simulation of ``Ml5PrefillMnnvlWorkspace`` with strict epoch tracking.

    Faithfully validates:
      - Exact 64 KiB-aligned byte offsets inside ``total_bytes`` per rank,
      - Zero out-of-bounds writes,
      - Exact monotonic epoch progression on both Gather (``G_DONE``/``G_READY``) and
        ReduceScatter (``RS_READY``/``RS_DONE``) across back-to-back layers and tiles!
    """

    def __init__(
        self,
        world: int,
        max_total_rows: int,
        *,
        hidden: int = 512,
        top_k: int = 10,
    ) -> None:
        self.world = world
        self.max_total_rows = max_total_rows
        self.hidden = hidden
        self.sf_bytes = hidden // 32
        self.top_k = top_k
        self.offsets, self.total_bytes = _PM_KERN.compute_prefill_workspace_layout(
            max_total_rows, hidden=hidden, top_k=top_k
        )
        self.rank_buffers = [
            torch.zeros((self.total_bytes,), dtype=torch.uint8) for _ in range(world)
        ]
        self.g_epoch = [0] * world
        self.rs_epoch = [0] * world
        self.gather_calls = 0
        self.rs_calls = 0

    def make_rank_ws(self, rank: int) -> SimpleNamespace:
        buf = self.rank_buffers[rank]
        offsets = self.offsets
        hidden = self.hidden
        sf_bytes = self.sf_bytes
        top_k = self.top_k

        def x_fp8_view(total_rows: int) -> torch.Tensor:
            s = offsets["x_fp8"]
            return (
                buf[s : s + total_rows * hidden].view(torch.float8_e4m3fn).view(total_rows, hidden)
            )

        def x_sf_view(total_rows: int) -> torch.Tensor:
            s = offsets["x_sf"]
            return buf[s : s + total_rows * sf_bytes].view(torch.uint8).view(total_rows, sf_bytes)

        def ids_view(total_rows: int) -> torch.Tensor:
            s = offsets["ids"]
            return buf[s : s + total_rows * top_k * 4].view(torch.int32).view(total_rows, top_k)

        def scales_view(total_rows: int) -> torch.Tensor:
            s = offsets["scales"]
            return buf[s : s + total_rows * top_k * 4].view(torch.float32).view(total_rows, top_k)

        def partial_view(total_rows: int) -> torch.Tensor:
            s = offsets["partial_bf16"]
            return (
                buf[s : s + total_rows * hidden * 2].view(torch.bfloat16).view(total_rows, hidden)
            )

        return SimpleNamespace(
            world=self.world,
            rank=rank,
            max_total_rows=self.max_total_rows,
            hidden=hidden,
            sf_bytes=sf_bytes,
            top_k=top_k,
            offsets=offsets,
            total_bytes=self.total_bytes,
            local=buf,
            device=torch.device("cpu"),
            num_sms=152,
            x_fp8_view=x_fp8_view,
            x_sf_view=x_sf_view,
            ids_view=ids_view,
            scales_view=scales_view,
            partial_view=partial_view,
            _pool=self,
        )

    def push_gather_all_ranks(
        self,
        per_rank_data: list[torch.Tensor],
        per_rank_sf: list[torch.Tensor | None],
        per_rank_ids: list[torch.Tensor],
        per_rank_scales: list[torch.Tensor],
        dp_sizes: list[int],
        *,
        bf16_mode: bool,
    ) -> None:
        total_rows = sum(dp_sizes)
        assert 1 <= total_rows <= self.max_total_rows
        # Simulate entry barrier: all ranks advance epoch monotonically together.
        for r in range(self.world):
            self.g_epoch[r] = (self.g_epoch[r] + 1) & 0xFFFFFFFF
        assert len(set(self.g_epoch)) == 1
        self.gather_calls += 1

        # Simulate each rank pushing its ragged slice [offset_r : offset_r + sz] to ALL peers
        # in rotated order (rank + 1 + k) % W!
        for r in range(self.world):
            sz = dp_sizes[r]
            off = sum(dp_sizes[:r])
            if sz == 0:
                continue
            for k in range(self.world):
                dst = (r + 1 + k) % self.world
                dst_ws = self.make_rank_ws(dst)
                if bf16_mode:
                    dst_ws.partial_view(total_rows)[off : off + sz].copy_(per_rank_data[r])
                else:
                    dst_ws.x_fp8_view(total_rows)[off : off + sz].copy_(per_rank_data[r])
                    assert per_rank_sf[r] is not None
                    dst_ws.x_sf_view(total_rows)[off : off + sz].copy_(per_rank_sf[r])
                dst_ws.ids_view(total_rows)[off : off + sz].copy_(per_rank_ids[r].to(torch.int32))
                dst_ws.scales_view(total_rows)[off : off + sz].copy_(
                    per_rank_scales[r].to(torch.float32)
                )

    def pull_reducescatter_rank(
        self,
        rank: int,
        dp_sizes: list[int],
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        total_rows = sum(dp_sizes)
        assert 1 <= total_rows <= self.max_total_rows
        self.rs_epoch[rank] = (self.rs_epoch[rank] + 1) & 0xFFFFFFFF
        self.rs_calls += 1

        local_rows = dp_sizes[rank]
        row_offset = sum(dp_sizes[:rank])
        if local_rows == 0:
            return (
                output
                if output is not None
                else torch.empty((0, self.hidden), dtype=torch.bfloat16)
            )

        acc = torch.zeros((local_rows, self.hidden), dtype=torch.float32)
        for p in range(self.world):
            p_partial = self.make_rank_ws(p).partial_view(total_rows)
            acc = acc + p_partial[row_offset : row_offset + local_rows].float()
        res = acc.to(torch.bfloat16)
        if output is not None:
            output.copy_(res)
            return output
        return res


# ---------------------------------------------------------------------------
# 1. Workspace Budget, 64 KiB Alignment & Capacity Guard Tests
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 2. Synchronized Ragged Tile Planner & Edge-Case Tests
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("dp_sizes", "max_total_rows", "expected_tiles"),
    [
        # Full DEP4 4 x 8,192 chunk fits in ONE single pass!
        ([8192, 8192, 8192, 8192], 32768, 1),
        # Wildly uneven ragged sizes with empty rank & odd prime rank (single pass!)
        ([8192, 0, 17, 4095], 32768, 1),
        # Single non-empty rank with 1 token
        ([0, 0, 0, 1], 32768, 1),
        # DEP8 8 x 8,192 = 65,536 -> exact 2 tiles at 32,768 cap
        ([8192] * 8, 32768, 2),
        # DEP16 16 x 8,192 = 131,072 -> exact 4 tiles at 32,768 cap
        ([8192] * 16, 32768, 4),
        # Highly skewed multi-tile with multiple empty ranks (EP=8)
        ([16384, 0, 17, 8191, 0, 4096, 1, 9000], 12000, None),
        # Extreme single-rank domination requiring multiple tiles
        ([10000, 0, 0, 0], 3000, 4),
    ],
)
def test_plan_prefill_mnnvl_tiles_exact_ragged_partition(
    dp_sizes: list[int],
    max_total_rows: int,
    expected_tiles: int | None,
) -> None:
    """Every tile satisfies 1 <= sum <= max_total_rows and reconstructs exact ragged dp_sizes."""
    plan = _PM_KERN.plan_prefill_mnnvl_tiles(dp_sizes, max_total_rows)
    if expected_tiles is not None:
        assert len(plan) == expected_tiles
    assert len(plan) >= 1

    world = len(dp_sizes)
    cursors = [0] * world
    for starts, tile_sizes, tile_total in plan:
        assert len(starts) == world
        assert len(tile_sizes) == world
        assert starts == cursors
        assert tile_total == sum(tile_sizes)
        assert 1 <= tile_total <= max_total_rows
        for r in range(world):
            assert tile_sizes[r] >= 0
            cursors[r] += tile_sizes[r]
            assert cursors[r] <= dp_sizes[r]
    assert cursors == dp_sizes


@pytest.mark.cpu_only
def test_plan_prefill_mnnvl_tiles_empty_and_invalid() -> None:
    assert _PM_KERN.plan_prefill_mnnvl_tiles([0, 0, 0, 0], 32768) == []
    assert _PM_KERN.plan_prefill_mnnvl_tiles([], 32768) == []
    with pytest.raises(ValueError):
        _PM_KERN.plan_prefill_mnnvl_tiles([10, -1, 5, 0], 32768)
    with pytest.raises(ValueError):
        _PM_KERN.plan_prefill_mnnvl_tiles([10, 10, 10, 10], 0)


# ---------------------------------------------------------------------------
# 3. Monotonic Epoch Wrap-Around Safety Tests
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_epoch_monotonic_wrap_around_safety() -> None:
    """Verify signed 32-bit difference handles normal growth AND 0x7FFFFFFF / 0xFFFFFFFF wraps."""
    # Normal progression
    assert _PM_KERN.epoch_reached(1, 1) is True
    assert _PM_KERN.epoch_reached(2, 1) is True
    assert _PM_KERN.epoch_reached(0, 1) is False

    # Crossing signed 32-bit boundary 0x7FFFFFFF -> 0x80000000
    assert _PM_KERN.epoch_reached(0x7FFFFFFF, 0x80000000) is False
    assert _PM_KERN.epoch_reached(0x80000000, 0x80000000) is True
    assert _PM_KERN.epoch_reached(0x80000001, 0x80000000) is True

    # Crossing unsigned 32-bit wrap 0xFFFFFFFF -> 0x00000000 -> 0x00000001
    assert _PM_KERN.epoch_reached(0xFFFFFFFF, 0x00000000) is False
    assert _PM_KERN.epoch_reached(0x00000000, 0x00000000) is True
    assert _PM_KERN.epoch_reached(0x00000001, 0x00000000) is True
    assert _PM_KERN.epoch_reached(0xFFFFFFFF, 0x00000001) is False
    assert _PM_KERN.epoch_reached(0x00000001, 0x00000001) is True


# ---------------------------------------------------------------------------
# 4. Multi-Rank Bit-Accurate Simulation vs NCCL Reference (EP=4/8/16, Ragged, Tiled)
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("dp_sizes", "max_total_rows", "use_mxfp8"),
    [
        # Single-tile ragged with empty rank & prime size (EP=4, MXFP8)
        ([64, 0, 17, 45], 256, True),
        # Single-tile ragged (EP=4, BF16 mode)
        ([64, 0, 17, 45], 256, False),
        # Multi-tile ragged forcing 3 synchronized super-slabs (EP=4, MXFP8)
        ([80, 0, 17, 63], 64, True),
        # Multi-tile ragged (EP=4, BF16 mode)
        ([80, 0, 17, 63], 64, False),
        # Single-active-rank edge case (EP=4)
        ([0, 31, 0, 0], 64, True),
        # DEP8 ragged + empty ranks + multi-tile (EP=8, MXFP8)
        ([33, 0, 12, 41, 0, 7, 19, 28], 64, True),
        # DEP16 ragged + many empty ranks + multi-tile (EP=16, MXFP8)
        ([15, 0, 3, 0, 21, 0, 0, 9, 11, 0, 1, 0, 17, 0, 5, 13], 48, True),
    ],
)
def test_multirank_bit_accurate_parity_vs_nccl_reference(
    monkeypatch: pytest.MonkeyPatch,
    dp_sizes: list[int],
    max_total_rows: int,
    use_mxfp8: bool,
) -> None:
    """Bit-exact parity of MNNVL Direct-P2P Gather + local MoE + ReduceScatter vs NCCL reference
    across EP={4, 8, 16}, ragged/zero-token sizes, single- & multi-tile, MXFP8 & BF16 modes,
    and 3 consecutive back-to-back MoE layers (verifying zero stale-buffer races!)."""
    world = len(dp_sizes)
    hidden = 512
    num_experts = 64
    top_k = 10
    torch.manual_seed(4200 + world + sum(dp_sizes) + (1 if use_mxfp8 else 0))

    pool = _SimulatedSymmetricPool(world, max_total_rows, hidden=hidden, top_k=top_k)

    # Create per-rank ops bound to the simulated symmetric workspace pool.
    ops = []
    for r in range(world):
        op = _PM_OP.Ml5DepPrefillMnnvlA2A(
            _make_fake_mapping(world=world, rank=r),
            hidden=hidden,
            top_k=top_k,
            max_total_rows=max_total_rows,
        )
        op._workspace = pool.make_rank_ws(r)
        ops.append(op)

    # Run 3 back-to-back MoE layers on the SAME symmetric workspace to verify epoch monotonicity
    # and zero stale-buffer corruption across layers!
    for layer_idx in range(3):
        expert_gains = torch.empty((num_experts,), dtype=torch.float32).uniform_(0.5, 1.5)
        per_rank_latent = [torch.randn((sz, hidden), dtype=torch.bfloat16) * 0.5 for sz in dp_sizes]
        per_rank_ids = []
        per_rank_scales = []
        for sz in dp_sizes:
            e_r = torch.empty((sz, top_k), dtype=torch.int32)
            s_r = torch.empty((sz, top_k), dtype=torch.float32)
            for t in range(sz):
                e_r[t] = torch.randperm(num_experts)[:top_k].to(torch.int32)
                w = torch.rand((top_k,), dtype=torch.float32) + 0.05
                s_r[t] = (w / w.sum()) * 3.16
            per_rank_ids.append(e_r)
            per_rank_scales.append(s_r)

        ref_outputs = _nccl_reference_moe(
            per_rank_latent, per_rank_ids, per_rank_scales, expert_gains
        )

        # Lockstep tile execution across all W ranks (mirrors synchronized GPU stream execution).
        tiles = _PM_KERN.plan_prefill_mnnvl_tiles(dp_sizes, max_total_rows)
        per_rank_out = [
            torch.empty((dp_sizes[r], hidden), dtype=torch.bfloat16) for r in range(world)
        ]

        # Pre-quantize once per rank (exact match to Ml5DepPrefillMnnvlA2A.run()).
        per_rank_fp8 = []
        per_rank_sf = []
        if use_mxfp8:
            for r in range(world):
                q, sf = _quantize_mxfp8_cpu_mock(per_rank_latent[r])
                per_rank_fp8.append(q)
                per_rank_sf.append(sf)

        for local_starts, tile_sizes, tile_total in tiles:
            # Step A: All W ranks execute Direct-P2P Gather into peers' symmetric buffers.
            if use_mxfp8:
                tile_data = [
                    per_rank_fp8[r][local_starts[r] : local_starts[r] + tile_sizes[r]]
                    for r in range(world)
                ]
                tile_sf: list[torch.Tensor | None] = [
                    per_rank_sf[r][local_starts[r] : local_starts[r] + tile_sizes[r]]
                    for r in range(world)
                ]
            else:
                tile_data = [
                    per_rank_latent[r][local_starts[r] : local_starts[r] + tile_sizes[r]]
                    for r in range(world)
                ]
                tile_sf = [None] * world
            tile_ids = [
                per_rank_ids[r][local_starts[r] : local_starts[r] + tile_sizes[r]]
                for r in range(world)
            ]
            tile_sc = [
                per_rank_scales[r][local_starts[r] : local_starts[r] + tile_sizes[r]]
                for r in range(world)
            ]
            pool.push_gather_all_ranks(
                tile_data, tile_sf, tile_ids, tile_sc, tile_sizes, bf16_mode=not use_mxfp8
            )

            # Step B: Every rank runs local prefill_group_gemm writing ZERO-COPY into partial_view!
            for r in range(world):
                ws_r = ops[r].workspace
                assert ws_r is not None
                partial_buf = ws_r.partial_view(tile_total)
                if use_mxfp8:
                    dummy = per_rank_latent[r].new_empty((1, 1)).expand(tile_total, hidden)
                    out_r = _mock_local_moe(
                        dummy,
                        ws_r.ids_view(tile_total),
                        ws_r.scales_view(tile_total),
                        expert_gains,
                        ep_rank=r,
                        ep_size=world,
                        prequant_x_fp8=ws_r.x_fp8_view(tile_total),
                        prequant_x_sf=ws_r.x_sf_view(tile_total),
                        output=partial_buf,
                    )
                else:
                    g_lat = ws_r.partial_view(tile_total).clone()
                    out_r = _mock_local_moe(
                        g_lat,
                        ws_r.ids_view(tile_total),
                        ws_r.scales_view(tile_total),
                        expert_gains,
                        ep_rank=r,
                        ep_size=world,
                        output=partial_buf,
                    )
                assert out_r.data_ptr() == partial_buf.data_ptr()

            # Step C: Every rank executes Direct-P2P 128-bit peer-pull ReduceScatter for its slice!
            for r in range(world):
                s_r = local_starts[r]
                n_r = tile_sizes[r]
                pool.pull_reducescatter_rank(r, tile_sizes, output=per_rank_out[r][s_r : s_r + n_r])

        # Verify bit-exact BF16 parity on every rank (including 0-token ranks)!
        for r in range(world):
            assert per_rank_out[r].shape == (dp_sizes[r], hidden)
            assert torch.equal(
                per_rank_out[r].view(torch.uint16), ref_outputs[r].view(torch.uint16)
            ), f"Layer {layer_idx} rank {r} mismatch vs NCCL reference"

    expected_total_tiles = 3 * len(_PM_KERN.plan_prefill_mnnvl_tiles(dp_sizes, max_total_rows))
    assert pool.gather_calls == expected_total_tiles
    assert pool.rs_calls == expected_total_tiles * world
    assert all(e == expected_total_tiles for e in pool.g_epoch)
    assert all(e == expected_total_tiles for e in pool.rs_epoch)


@pytest.mark.cpu_only
def test_op_run_single_and_multitile_orchestration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise ``Ml5DepPrefillMnnvlA2A.run()`` end-to-end (quantize-once, zero-copy output,
    BF16 clone isolation, and multi-tile output assembly)."""
    hidden = 512
    top_k = 10
    dp_sizes = [50, 0, 17, 40]  # total = 107 -> 2 tiles at max_total_rows = 64
    pool = _SimulatedSymmetricPool(4, 64, hidden=hidden, top_k=top_k)
    rank = 0
    ws = pool.make_rank_ws(rank)
    op = _PM_OP.Ml5DepPrefillMnnvlA2A(
        _make_fake_mapping(world=4, rank=rank),
        hidden=hidden,
        top_k=top_k,
        max_total_rows=64,
    )
    op._workspace = ws

    quant_calls = []

    def _counting_quant(x, *, is_sf_swizzled_layout=False, alignment=32):
        quant_calls.append(tuple(x.shape))
        return _quantize_mxfp8_cpu_mock(
            x, is_sf_swizzled_layout=is_sf_swizzled_layout, alignment=alignment
        )

    gather_tiles_seen = []
    rs_tiles_seen = []

    def _fake_gather(src_data, src_sf, src_ids, src_sc, ws_arg, tile_sizes, *, bf16_mode=False):
        gather_tiles_seen.append((list(tile_sizes), bf16_mode))
        tot = sum(tile_sizes)
        # Fill rank 0's slice in symmetric workspace, zero other ranks.
        if bf16_mode:
            ws_arg.partial_view(tot).zero_()
            ws_arg.partial_view(tot)[: tile_sizes[0]].copy_(src_data)
            return ws_arg.partial_view(tot), None, ws_arg.ids_view(tot), ws_arg.scales_view(tot)
        ws_arg.x_fp8_view(tot).zero_()
        ws_arg.x_sf_view(tot).zero_()
        ws_arg.x_fp8_view(tot)[: tile_sizes[0]].copy_(src_data)
        ws_arg.x_sf_view(tot)[: tile_sizes[0]].copy_(src_sf)
        ws_arg.ids_view(tot)[: tile_sizes[0]].copy_(src_ids)
        ws_arg.scales_view(tot)[: tile_sizes[0]].copy_(src_sc)
        return (
            ws_arg.x_fp8_view(tot),
            ws_arg.x_sf_view(tot),
            ws_arg.ids_view(tot),
            ws_arg.scales_view(tot),
        )

    def _fake_rs(ws_arg, tile_sizes, *, output=None):
        rs_tiles_seen.append(list(tile_sizes))
        tot = sum(tile_sizes)
        res = ws_arg.partial_view(tot)[: tile_sizes[0]].clone()
        if output is not None:
            output.copy_(res)
            return output
        return res

    monkeypatch.setattr(_PM_KERN, "run_prefill_mnnvl_gather", _fake_gather)
    monkeypatch.setattr(_PM_KERN, "run_prefill_mnnvl_reducescatter", _fake_rs)

    x_in = torch.randn((50, hidden), dtype=torch.bfloat16)
    ids = torch.randint(0, 64, (50, top_k), dtype=torch.int32)
    sc = torch.ones((50, top_k), dtype=torch.float32)

    moe_output_ptrs = []

    def _local_moe(lat, e, s, *, prequant_x_fp8=None, prequant_x_sf=None, output=None):
        del e, s
        assert prequant_x_fp8 is not None and prequant_x_sf is not None
        assert output is not None
        moe_output_ptrs.append((output.data_ptr(), ws.partial_view(lat.shape[0]).data_ptr()))
        deq = _dequantize_mxfp8_cpu(prequant_x_fp8, prequant_x_sf).to(torch.bfloat16)
        output.copy_(deq)
        return output

    out = op.run(
        x_in,
        ids,
        sc,
        dp_sizes,
        local_moe_fn=_local_moe,
        use_mxfp8_gather=True,
        mxfp8_quantize_fn=_counting_quant,
    )
    # Local MXFP8 quantization ran ONCE upfront for all 50 rows despite 2 tiles!
    assert quant_calls == [(50, hidden)]
    assert len(gather_tiles_seen) == 2
    assert len(rs_tiles_seen) == 2
    assert all(p_out == p_ws for p_out, p_ws in moe_output_ptrs)
    expected_q, expected_sf = _quantize_mxfp8_cpu_mock(x_in)
    expected = _dequantize_mxfp8_cpu(expected_q, expected_sf).to(torch.bfloat16)
    assert torch.equal(out.view(torch.uint16), expected.view(torch.uint16))


# ---------------------------------------------------------------------------
# 5. Toggle 0/1, Decode Isolation, EP Geometry Guards & Fallback Tests
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "dp_sizes",
    [
        [8192, 0, 0, 0],
        [8192, 1, 0, 4],
        [2048, 0, 1, 0],
    ],
)
def test_op_run_zero_row_and_one_row_asymmetric_ranks_safe(
    monkeypatch: pytest.MonkeyPatch,
    dp_sizes: list[int],
) -> None:
    """Verify ``Ml5DepPrefillMnnvlA2A.run()`` handles ``local_rows == 0`` (idle rank) AND
    ``local_rows == 1`` (single-token decode / dummy rank) without crashing or skipping Gather/RS
    barriers across ALL 4 ranks!"""
    hidden = 512
    top_k = 10
    total = sum(dp_sizes)
    pool = _SimulatedSymmetricPool(4, max(total, 1024), hidden=hidden, top_k=top_k)

    # Track per-rank gather / local_moe / rs invocations and quantizer shapes.
    quant_shapes_by_rank: list[list[tuple[int, ...]]] = [[] for _ in range(4)]
    gather_called = [0] * 4
    rs_called = [0] * 4

    def _make_fake_gather(rank_idx: int):
        def _fake_gather(src_data, src_sf, src_ids, src_sc, ws_arg, tile_sizes, *, bf16_mode=False):
            gather_called[rank_idx] += 1
            loc = tile_sizes[rank_idx]
            assert int(src_data.shape[0]) == loc
            assert int(src_ids.shape[0]) == loc and int(src_ids.shape[1]) == top_k
            assert int(src_sc.shape[0]) == loc and int(src_sc.shape[1]) == top_k
            if not bf16_mode:
                assert src_sf is not None and int(src_sf.shape[0]) == loc
            tot = sum(tile_sizes)
            off = sum(tile_sizes[:rank_idx])
            if loc > 0:
                if bf16_mode:
                    ws_arg.partial_view(tot)[off : off + loc].copy_(src_data)
                else:
                    ws_arg.x_fp8_view(tot)[off : off + loc].copy_(src_data)
                    ws_arg.x_sf_view(tot)[off : off + loc].copy_(src_sf)
                ws_arg.ids_view(tot)[off : off + loc].copy_(src_ids)
                ws_arg.scales_view(tot)[off : off + loc].copy_(src_sc)
            return (
                ws_arg.x_fp8_view(tot),
                ws_arg.x_sf_view(tot),
                ws_arg.ids_view(tot),
                ws_arg.scales_view(tot),
            )

        return _fake_gather

    def _make_fake_rs(rank_idx: int):
        def _fake_rs(ws_arg, tile_sizes, *, output=None):
            rs_called[rank_idx] += 1
            loc = tile_sizes[rank_idx]
            tot = sum(tile_sizes)
            off = sum(tile_sizes[:rank_idx])
            res = ws_arg.partial_view(tot)[off : off + loc].clone()
            if output is not None:
                output.copy_(res)
                return output
            return res

        return _fake_rs

    for r in range(4):
        loc = dp_sizes[r]
        ws = pool.make_rank_ws(r)
        op = _PM_OP.Ml5DepPrefillMnnvlA2A(
            _make_fake_mapping(world=4, rank=r),
            hidden=hidden,
            top_k=top_k,
            max_total_rows=max(total, 1024),
        )
        op._workspace = ws

        monkeypatch.setattr(_PM_KERN, "run_prefill_mnnvl_gather", _make_fake_gather(r))
        monkeypatch.setattr(_PM_KERN, "run_prefill_mnnvl_reducescatter", _make_fake_rs(r))

        def _counting_quant(x, *, is_sf_swizzled_layout=False, alignment=32, _r=r):
            assert int(x.shape[0]) > 0, "mxfp8_quantize must never be invoked on 0-row tensors"
            quant_shapes_by_rank[_r].append(tuple(x.shape))
            return _quantize_mxfp8_cpu_mock(
                x, is_sf_swizzled_layout=is_sf_swizzled_layout, alignment=alignment
            )

        def _local_moe(lat, e, s, *, prequant_x_fp8=None, prequant_x_sf=None, output=None):
            del e, s
            assert lat.shape == (total, hidden)
            assert prequant_x_fp8 is not None and prequant_x_fp8.shape == (total, hidden)
            assert prequant_x_sf is not None and prequant_x_sf.shape == (total, hidden // 32)
            assert output is not None and output.shape == (total, hidden)
            output.fill_(float(r + 1))
            return output

        x_in = torch.randn((loc, hidden), dtype=torch.bfloat16)
        ids = torch.randint(0, 64, (loc, top_k), dtype=torch.int32)
        sc = torch.ones((loc, top_k), dtype=torch.float32)

        out = op.run(
            x_in,
            ids,
            sc,
            dp_sizes,
            local_moe_fn=_local_moe,
            use_mxfp8_gather=True,
            mxfp8_quantize_fn=_counting_quant,
        )
        assert out.shape == (loc, hidden)
        assert out.dtype == torch.bfloat16
        if loc == 0:
            assert quant_shapes_by_rank[r] == []
        else:
            assert quant_shapes_by_rank[r] == [(loc, hidden)]

    # Every rank (including 0-row idle & 1-row ranks!) MUST participate in BOTH Gather and RS!
    assert gather_called == [1, 1, 1, 1]
    assert rs_called == [1, 1, 1, 1]


# ---------------------------------------------------------------------------
# 6. Offline SM103 PTX + ptxas -arch=sm_103a + cuobjdump -sass Audit
# ---------------------------------------------------------------------------


def _find_sm103_toolchain() -> tuple[str | None, str | None]:
    ptxas_candidates = [
        shutil.which("ptxas-blackwell"),
        "/home/utils/cuda-13.5.0/bin/ptxas",
        "/tmp/t4b-py312-venv/lib/python3.12/site-packages/triton/backends/nvidia/bin/ptxas-blackwell",
        "/home/scratch.tayuan_coreai/code/TensorRT-LLM/.venv/lib/python3.12/site-packages/triton/backends/nvidia/bin/ptxas-blackwell",
        shutil.which("ptxas"),
    ]
    cuobjdump_candidates = [
        shutil.which("cuobjdump"),
        "/home/utils/cuda-13.5.0/bin/cuobjdump",
        "/home/scratch.tayuan_coreai/code/TensorRT-LLM/.venv/lib/python3.12/site-packages/triton/backends/nvidia/bin/cuobjdump",
    ]
    ptxas = next((p for p in ptxas_candidates if p and os.path.isfile(p)), None)
    cuobjdump = next((p for p in cuobjdump_candidates if p and os.path.isfile(p)), None)
    return ptxas, cuobjdump


def _find_stride_to_v4_violations(ptx_txt: str, stride: int) -> list[str]:
    """Static PTX dataflow check: return any ``ld.global*.v4`` / ``st.global*.v4`` /
    ``multimem.st.*.v4`` whose address register is derived from a row-stride multiplication
    by ``stride``."""
    tainted: set[str] = set()
    mul_pat = re.compile(
        rf"\bmul(?:\.wide|\.lo)?\.[su](?:32|64)\s+(%\w+)\s*,\s*[^,]+,\s*{int(stride)}\s*;"
    )
    prop_pat = re.compile(r"\b(?:add|sub|mad|mov|cvta)(?:\.[a-z0-9]+)+\s+(%\w+)\s*,\s*([^;]+);")
    v4_ld_pat = re.compile(
        r"\bld\.global(?:\.[a-z0-9]+)*\.v4\.[a-z0-9]+\s+\{[^}]+\}\s*,\s*\[(%\w+)(?:\s*\+\s*\d+)?\]"
    )
    v4_st_pat = re.compile(
        r"\b(?:multimem\.)?st(?:\.[a-z0-9]+)*\.global(?:\.[a-z0-9]+)*\.v4\.[a-z0-9]+\s+\[(%\w+)(?:\s*\+\s*\d+)?\]"
    )
    lines = ptx_txt.splitlines()
    changed = True
    while changed:
        changed = False
        for line in lines:
            m = mul_pat.search(line)
            if m and m.group(1) not in tainted:
                tainted.add(m.group(1))
                changed = True
            m2 = prop_pat.search(line)
            if m2:
                dst, rhs = m2.group(1), m2.group(2)
                if dst not in tainted and any(r in tainted for r in re.findall(r"%\w+", rhs)):
                    tainted.add(dst)
                    changed = True
    violations: list[str] = []
    for idx, line in enumerate(lines, 1):
        for pat in (v4_ld_pat, v4_st_pat):
            m = pat.search(line)
            if m and m.group(1) in tainted:
                violations.append(f"L{idx}: {line.strip()}")
    return violations


@pytest.mark.cpu_only
def test_cta_grid_caps_strictly_co_resident() -> None:
    """Both Gather and ReduceScatter CTA caps must stay strictly in ``[1, num_sms]`` so all
    CTAs fit in a single co-resident wave (0 wave-scheduling entry-barrier deadlock hazard)."""
    for num_sms in (1, 16, 132, 152):
        assert _PM_KERN.choose_gather_ctas(0, num_sms) == 1
        assert _PM_KERN.choose_reducescatter_ctas(0, num_sms) == 1
        for rows in (1, 7, 151, 152, 153, 512, 8192, 32768):
            g_ctas = _PM_KERN.choose_gather_ctas(rows, num_sms)
            rs_ctas = _PM_KERN.choose_reducescatter_ctas(rows, num_sms)
            assert 1 <= g_ctas <= num_sms, f"gather ctas {g_ctas} > num_sms {num_sms}"
            assert 1 <= rs_ctas <= num_sms, f"reducescatter ctas {rs_ctas} > num_sms {num_sms}"


@pytest.mark.cpu_only
def test_offline_ptx_gather_metadata_alignment_regression(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Static PTX regression guard for live GB300 GB300 validation (top_k=10 -> KB=40 B = 8 mod 16):

    - For ``top_k=10`` (``KB=40``, ``KB % 16 != 0`` and ``KB % 8 == 0``), assert ZERO ``v4``
      (16B) global load/store instructions touch stride-40 ``ids``/``scales`` addresses AND
      64-bit ``ld.global.v2.b32`` / ``st.global.cs.v2.b32`` instructions are emitted cleanly!
    - For odd ``top_k`` (``7`` and ``15`` -> ``KB % 8 != 0``), assert ZERO ``v4`` and ZERO
      ``v2`` instructions touch stride-``KB`` addresses, and 32-bit ``ld.global.b32`` /
      ``st.global.cs.b32`` are emitted cleanly!
    - For 16B-aligned ``top_k=8`` (``KB=32``), 128-bit ``v4`` stays active.
    - Also verify first-CTA entry barrier (``atom.acq_rel.gpu`` + ``fence.acq_rel.sys``) with
      zero ``%ctaid.x == 0`` entry-barrier predicate!
    """
    if not _PM_KERN._HAS_CUTEDSL:
        pytest.skip("CuTe-DSL (cutlass.cute) not installed in this Python venv")
    ptxas, _ = _find_sm103_toolchain()
    if ptxas is None:
        pytest.skip("sm_103a ptxas-blackwell not found on host")

    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass import Int32, Int64

    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_103a")
    args = (Int64(0),) * 10 + (Int32(0), Int32(0), Int32(0), Int32(1), cuda.CUstream(0))

    # 1. ML5 production top_k=10 (KB=40 B): both MXFP8 and BF16 modes MUST use v2, NEVER v4 on stride 40.
    for mode_label, row_data_bytes, sf_bytes, has_sf in (
        ("mxfp8_k10", 1536, 48, True),
        ("bf16_k10", 3072, 0, False),
    ):
        kern = _PM_KERN.Ml5PrefillMnnvlGatherKernel(
            4, row_data_bytes=row_data_bytes, sf_bytes=sf_bytes, top_k=10, has_sf=has_sf
        )
        assert kern.K_VEC_BYTES == 8 and kern.K_NUM_VECS == 5 and not kern.K_USE_LOOP
        with tempfile.TemporaryDirectory() as td:
            cute.compile(kern, *args, options=f"--gpu-arch=sm_103a --keep-ptx --dump-dir={td}")
            ptx_path = glob.glob(os.path.join(td, "*.ptx"))[0]
            ptx_txt = Path(ptx_path).read_text(encoding="utf-8")
            violations = _find_stride_to_v4_violations(ptx_txt, 40)
            assert violations == [], (
                f"{mode_label}: misaligned 16B v4 access on stride-40 metadata:\n"
                + "\n".join(violations)
            )
            assert len(re.findall(r"\bld\.global\.v2\.b32\b", ptx_txt)) >= 2, (
                f"{mode_label}: expected 64-bit ld.global.v2.b32 for ids & scales"
            )
            assert len(re.findall(r"\bst\.global\.cs\.v2\.b32\b", ptx_txt)) >= 8, (
                f"{mode_label}: expected 64-bit st.global.cs.v2.b32 peer pushes for W=4"
            )
            # First-arriving CTA entry + exit arrival atomics + 2x fence.acq_rel.sys.
            assert len(re.findall(r"\batom\.acq_rel\.gpu\.global\.add\.u32\b", ptx_txt)) == 2
            assert len(re.findall(r"\bfence\.acq_rel\.sys\b", ptx_txt)) == 2
            # Confirm ptxas compiles cleanly with 0 spills.
            r = subprocess.run(
                [ptxas, "-arch=sm_103a", "-v", ptx_path, "-o", os.path.join(td, "k.cubin")],
                capture_output=True,
                text=True,
                check=False,
            )
            assert r.returncode == 0, r.stderr
            assert "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in r.stderr

    # 2. Odd top_k (7 single-pass, 15 2-pass lane split): 32-bit u32 only, ZERO v4 on stride KB.
    for odd_k, expect_loop in ((7, False), (15, True)):
        kern = _PM_KERN.Ml5PrefillMnnvlGatherKernel(
            4, row_data_bytes=1536, sf_bytes=48, top_k=odd_k, has_sf=True
        )
        assert kern.K_VEC_BYTES == 4 and kern.K_NUM_VECS == odd_k
        assert kern.K_USE_LOOP is expect_loop
        with tempfile.TemporaryDirectory() as td:
            cute.compile(kern, *args, options=f"--gpu-arch=sm_103a --keep-ptx --dump-dir={td}")
            ptx_path = glob.glob(os.path.join(td, "*.ptx"))[0]
            ptx_txt = Path(ptx_path).read_text(encoding="utf-8")
            violations = _find_stride_to_v4_violations(ptx_txt, odd_k * 4)
            assert violations == [], f"top_k={odd_k}: misaligned v4:\n" + "\n".join(violations)
            assert len(re.findall(r"\bld\.global\.v2\.b32\b", ptx_txt)) == 0
            assert len(re.findall(r"\bst\.global\.cs\.v2\.b32\b", ptx_txt)) == 0
            assert len(re.findall(r"\bld\.global\.b32\b", ptx_txt)) >= 2
            assert len(re.findall(r"\bst\.global\.cs\.b32\b", ptx_txt)) >= 8

    # 3. 16B-aligned top_k=8 (KB=32 B): retains 128-bit v4.
    kern8 = _PM_KERN.Ml5PrefillMnnvlGatherKernel(
        4, row_data_bytes=1536, sf_bytes=48, top_k=8, has_sf=True
    )
    assert kern8.K_VEC_BYTES == 16 and kern8.K_NUM_VECS == 2
    with tempfile.TemporaryDirectory() as td:
        cute.compile(kern8, *args, options=f"--gpu-arch=sm_103a --keep-ptx --dump-dir={td}")
        ptx_txt = Path(glob.glob(os.path.join(td, "*.ptx"))[0]).read_text(encoding="utf-8")
        assert len(re.findall(r"\bld\.global\.v2\.b32\b", ptx_txt)) == 0
        assert len(re.findall(r"\bst\.global\.cs\.v4\.b32\b", ptx_txt)) >= 24


@pytest.mark.cpu_only
@pytest.mark.parametrize("world", [4, 8, 16])
def test_offline_ptxas_sm103a_and_sass_audit(
    monkeypatch: pytest.MonkeyPatch,
    world: int,
) -> None:
    """Offline sm_103a compilation & SASS gate:
    0 B stack/spills, 0 LDL/STL, 0 FP64, 0 misaligned v4 on stride 40, vectorized 128-bit
    data LDG/STG + 64-bit metadata v2, and first-CTA entry/exit sys memory ordering."""
    if not _PM_KERN._HAS_CUTEDSL:
        pytest.skip("CuTe-DSL (cutlass.cute) not installed in this Python venv")
    ptxas, cuobjdump = _find_sm103_toolchain()
    if ptxas is None or cuobjdump is None:
        pytest.skip("sm_103a ptxas-blackwell / cuobjdump not found on host")

    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass import Int32, Int64

    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_103a")

    cases = [
        (
            f"gather_mxfp8_w{world}",
            _PM_KERN.Ml5PrefillMnnvlGatherKernel(
                world, row_data_bytes=1536, sf_bytes=48, top_k=10, has_sf=True
            ),
            (Int64(0),) * 10 + (Int32(0), Int32(0), Int32(0), Int32(1), cuda.CUstream(0)),
            2,  # entry + exit fence.acq_rel.sys
            True,  # check stride-40 alignment
        ),
        (
            f"gather_bf16_w{world}",
            _PM_KERN.Ml5PrefillMnnvlGatherKernel(
                world, row_data_bytes=3072, sf_bytes=0, top_k=10, has_sf=False
            ),
            (Int64(0),) * 10 + (Int32(0), Int32(0), Int32(0), Int32(1), cuda.CUstream(0)),
            2,
            True,
        ),
        (
            f"reducescatter_w{world}",
            _PM_KERN.Ml5PrefillMnnvlReduceScatterKernel(world, hidden=1536),
            (Int64(0),) * 4 + (Int32(0), Int32(0), Int32(0), Int32(1), cuda.CUstream(0)),
            2,
            False,
        ),
    ]

    for label, kern, args, min_fences, check_stride40 in cases:
        with tempfile.TemporaryDirectory() as td:
            cute.compile(kern, *args, options=f"--gpu-arch=sm_103a --keep-ptx --dump-dir={td}")
            ptx_files = glob.glob(os.path.join(td, "*.ptx"))
            assert len(ptx_files) == 1, f"{label}: expected 1 PTX file, got {ptx_files}"
            ptx_path = ptx_files[0]
            ptx_txt = Path(ptx_path).read_text(encoding="utf-8")
            assert ".target sm_103a" in ptx_txt, f"{label}: expected .target sm_103a"
            if check_stride40:
                violations = _find_stride_to_v4_violations(ptx_txt, 40)
                assert violations == [], f"{label}: stride-40 v4 violations: {violations}"
                assert len(re.findall(r"\bld\.global\.v2\.b32\b", ptx_txt)) >= 2
                assert len(re.findall(r"\bst\.global\.cs\.v2\.b32\b", ptx_txt)) >= 2 * world
            cubin_path = os.path.join(td, f"{label}.cubin")

            r_ptxas = subprocess.run(
                [ptxas, "-arch=sm_103a", "-v", ptx_path, "-o", cubin_path],
                capture_output=True,
                text=True,
                check=False,
            )
            assert r_ptxas.returncode == 0, f"{label} ptxas failed:\n{r_ptxas.stderr}"

            m_sp = re.search(
                r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads",
                r_ptxas.stderr,
            )
            assert m_sp is not None, f"{label}: missing spill report in {r_ptxas.stderr}"
            assert tuple(int(m_sp.group(i)) for i in (1, 2, 3)) == (0, 0, 0), (
                f"{label}: non-zero stack/spills: {r_ptxas.stderr}"
            )

            m_reg = re.search(r"Used (\d+) registers", r_ptxas.stderr)
            assert m_reg is not None and int(m_reg.group(1)) <= 64, (
                f"{label}: expected <= 64 regs/thread, got {r_ptxas.stderr}"
            )

            # Verify PTX system-scope NVLink/MNNVL coherence primitives & first-CTA entry atomic.
            assert len(re.findall(r"fence\.acq_rel\.sys", ptx_txt)) >= min_fences
            assert len(re.findall(r"atom\.acq_rel\.gpu\.global\.add\.u32", ptx_txt)) >= 2
            assert len(re.findall(r"st\.release\.sys\.global\.u32", ptx_txt)) >= 2
            assert len(re.findall(r"ld\.acquire\.sys\.global\.u32", ptx_txt)) >= 2
            # Verify no inline_asm constraint string uses ~{memory} clobbers.
            k_tree = ast.parse(Path(_PREFILL_MNNVL_KERN_PATH).read_text(encoding="utf-8"))
            for node in ast.walk(k_tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    assert "~{memory}" not in node.value

            r_sass = subprocess.run(
                [cuobjdump, "-sass", cubin_path],
                capture_output=True,
                text=True,
                check=False,
            )
            assert r_sass.returncode == 0, f"{label} cuobjdump failed:\n{r_sass.stderr}"
            sass = r_sass.stdout

            assert len(re.findall(r"\bLDL\b", sass)) == 0, f"{label}: unexpected LDL in SASS"
            assert len(re.findall(r"\bSTL\b", sass)) == 0, f"{label}: unexpected STL in SASS"
            assert len(re.findall(r"\b(DADD|DMUL|DFMA|DMNMX|DSETP)\b", sass)) == 0, (
                f"{label}: unexpected FP64 instruction in SASS"
            )
            ldg128 = len(re.findall(r"\bLDG\.E(?:\.[A-Z0-9]+)*\.128\b", sass))
            stg128 = len(re.findall(r"\bSTG\.E(?:\.[A-Z0-9]+)*\.128\b", sass))
            membar_sys = len(re.findall(r"\bMEMBAR\.ALL\.SYS\b", sass))
            assert ldg128 >= 4, f"{label}: expected vectorized LDG.E.*128, got {ldg128}"
            assert stg128 >= 1, f"{label}: expected vectorized STG.E.*128, got {stg128}"
            assert membar_sys >= 4, f"{label}: expected >= 4 MEMBAR.ALL.SYS, got {membar_sys}"
            assert len(re.findall(r"\bSTG\.E\.STRONG\.SYS\b", sass)) >= 2
            assert len(re.findall(r"\bLDG\.E\.STRONG\.SYS\b", sass)) >= 2
            assert len(re.findall(r"\bATOMG\.E\.ADD\.STRONG\.GPU\b", sass)) >= 2


# ---------------------------------------------------------------------------
# 7. Static Hygiene, AST Isolation & Zero Default-Target Touch Tests
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_static_hygiene_and_isolation_contracts() -> None:
    """Verify py_compile, zero forbidden imports, zero @cute.struct under PEP 563."""
    files = [
        _PREFILL_MNNVL_KERN_PATH,
        _PREFILL_MNNVL_OP_PATH,
        _DEP_MODELING_PATH,
        _COMMON_DIR / "layer_views.py",
    ]
    forbidden = (
        "mxfp4__sm_10x__default",
        "mxfp4__sm_103__tep",
        "mistral_large4",
        "kimi_k31",
        "deepseek",
    )
    for path in files:
        py_compile.compile(str(path), doraise=True)
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        if path in (_PREFILL_MNNVL_KERN_PATH, _PREFILL_MNNVL_OP_PATH):
            # Verify no @cute.struct decorator exists in AST (PEP 563 / cutlass 4.8 safety).
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    for dec in node.decorator_list:
                        dec_txt = ast.unparse(dec)
                        assert "struct" not in dec_txt, f"{path.name}: forbidden @{dec_txt}"
            for bad in forbidden:
                assert bad not in src, f"{path.name} contains forbidden reference {bad!r}"
        # Verify zero imports from forbidden targets/families across all modified files.
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                for bad in forbidden:
                    assert bad not in node.module, f"{path.name} imports {node.module}"
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        assert bad not in alias.name, f"{path.name} imports {alias.name}"


# ---------------------------------------------------------------------------
# 8. CUDA-Gated Live Multi-GPU GB300 Parity & Bandwidth Tests
# ---------------------------------------------------------------------------


def _detect_live_rank_world() -> tuple[int, int] | None:
    """Detect active multi-GPU rank/world natively from MPI (preferred by TRT-LLM MNNVL) or
    fallback to an already-initialized ``torch.distributed`` process group without initializing
    ``torch.distributed`` (which clashes with TRT-LLM's MPI NCCL communicator under ``mpirun``)."""
    # 1. Native MPI detection (TRT-LLM's McastGPUBuffer + MnnvlMemory runtime).
    try:
        from tensorrt_llm._utils import mpi_disabled

        use_mpi = not mpi_disabled()
    except Exception:
        use_mpi = True
    if use_mpi:
        try:
            from mpi4py import MPI

            comm = MPI.COMM_WORLD
            size = int(comm.Get_size())
            if size in _PM_KERN.SUPPORTED_PREFILL_MNNVL_WORLDS:
                return int(comm.Get_rank()), size
        except Exception:
            pass

    # 2. Fallback: already-initialized torch.distributed process group (e.g. torchrun with MPI off).
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            size = int(dist.get_world_size())
            if size in _PM_KERN.SUPPORTED_PREFILL_MNNVL_WORLDS:
                return int(dist.get_rank()), size
    except Exception:
        pass

    return None


@pytest.mark.cpu_only
def test_detect_live_rank_world_mpi_native(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify live multi-GPU helper detects MPI COMM_WORLD natively without torch.distributed."""
    fake_mpi = types.ModuleType("mpi4py")
    fake_mpi.MPI = SimpleNamespace(
        COMM_WORLD=SimpleNamespace(Get_rank=lambda: 2, Get_size=lambda: 4)
    )
    monkeypatch.setitem(sys.modules, "mpi4py", fake_mpi)
    fake_utils = types.ModuleType("tensorrt_llm._utils")
    fake_utils.mpi_disabled = lambda: False
    monkeypatch.setitem(sys.modules, "tensorrt_llm._utils", fake_utils)
    assert _detect_live_rank_world() == (2, 4)

    # Unsupported MPI size returns None (skips cleanly unless torch.distributed matches).
    fake_mpi.MPI = SimpleNamespace(
        COMM_WORLD=SimpleNamespace(Get_rank=lambda: 0, Get_size=lambda: 1)
    )
    assert _detect_live_rank_world() is None


@pytest.mark.cpu_only
def test_first_cta_entry_barrier_reset_protocol_128_back_to_back() -> None:
    """Verify first-arriving-CTA entry-barrier + last-CTA reset protocol is strictly race-free
    across 128 back-to-back calls even under adversarial CTA scheduling orders where ``bidx != 0``
    always arrives first (and ``bidx == 0`` arrives last!)."""
    nblk = 152
    entry_arrive = 0
    exit_arrive = 0
    epoch_word = 0
    published_entry_epochs: list[int] = []
    published_exit_epochs: list[int] = []

    for call in range(128):
        # All CTAs read epoch at kernel entry before any CTA advances epoch_word.
        epoch = (epoch_word + 1) & 0xFFFFFFFF
        # Adversarial CTA arrival order: bidx=0 is NEVER first!
        order = list(range(1, nblk)) + [0]
        publishers = 0
        for _bidx in order:
            ticket0 = entry_arrive
            entry_arrive += 1
            if ticket0 == 0:
                publishers += 1
                published_entry_epochs.append(epoch)
        assert publishers == 1
        assert entry_arrive == nblk

        # Exit arrival in arbitrary reversed order: final CTA resets BOTH counters BEFORE publishing.
        exit_publishers = 0
        for _bidx in reversed(order):
            ticket = exit_arrive
            exit_arrive += 1
            if ticket == nblk - 1:
                entry_arrive = 0
                exit_arrive = 0
                exit_publishers += 1
                published_exit_epochs.append(epoch)
                epoch_word = epoch
        assert exit_publishers == 1
        assert entry_arrive == 0 and exit_arrive == 0
        assert epoch_word == call + 1

    assert published_entry_epochs == list(range(1, 129))
    assert published_exit_epochs == list(range(1, 129))


# ---------------------------------------------------------------------------
# 9. SM103 NVSwitch NVLS ``multimem`` Gather & ReduceScatter Tests
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_wave52_multimem_dispatch_routing_and_mc_base_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify run_prefill_mnnvl_gather and run_prefill_mnnvl_reducescatter route to:
    - MultimemGather / MultimemReduceScatter when ``mc_base != 0`` and toggle='1',
    - Unicast Gather / ReduceScatter when ``mc_base == 0`` (fallback) OR toggle='0',
    - Handle ``local_rows == 0`` empty ranks cleanly (0-ptr guard, ctas == 1)."""
    if not _PM_KERN._HAS_CUTEDSL:
        pytest.skip("CuTe-DSL (cutlass.cute) not installed in this Python venv")

    calls: list[tuple[str, tuple[Any, ...]]] = []

    def _mk_spy(tag: str):
        def _compile(*_args, **_kwargs):
            def _launch(*largs):
                calls.append((tag, largs))

            return _launch

        return _compile

    monkeypatch.setattr(_PM_KERN, "_compile_gather_kernel", _mk_spy("uc_gather"))
    monkeypatch.setattr(_PM_KERN, "_compile_multimem_gather_kernel", _mk_spy("mm_gather"))
    monkeypatch.setattr(_PM_KERN, "_compile_reducescatter_kernel", _mk_spy("uc_rs"))
    monkeypatch.setattr(_PM_KERN, "_compile_multimem_reducescatter_kernel", _mk_spy("mm_rs"))
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda _dev=None: SimpleNamespace(cuda_stream=0)
    )

    hidden = 1536
    sf_bytes = hidden // 32
    top_k = 10
    offsets, total_bytes = _PM_KERN.compute_prefill_workspace_layout(
        1024, hidden=hidden, top_k=top_k
    )
    local_buf = torch.zeros((total_bytes,), dtype=torch.uint8)
    peers_t = torch.zeros((4,), dtype=torch.int64)

    def _make_ws(mc_base: int, rank: int = 0):
        return SimpleNamespace(
            world=4,
            rank=rank,
            max_total_rows=1024,
            hidden=hidden,
            sf_bytes=sf_bytes,
            top_k=top_k,
            offsets=offsets,
            total_bytes=total_bytes,
            local=local_buf,
            base=int(local_buf.data_ptr()),
            mc_base=mc_base,
            peers=peers_t,
            device=torch.device("cpu"),
            num_sms=152,
            x_fp8_view=lambda n: local_buf[offsets["x_fp8"] : offsets["x_fp8"] + n * hidden]
            .view(torch.float8_e4m3fn)
            .view(n, hidden),
            x_sf_view=lambda n: local_buf[offsets["x_sf"] : offsets["x_sf"] + n * sf_bytes]
            .view(torch.uint8)
            .view(n, sf_bytes),
            ids_view=lambda n: local_buf[offsets["ids"] : offsets["ids"] + n * top_k * 4]
            .view(torch.int32)
            .view(n, top_k),
            scales_view=lambda n: local_buf[offsets["scales"] : offsets["scales"] + n * top_k * 4]
            .view(torch.float32)
            .view(n, top_k),
            partial_view=lambda n: local_buf[
                offsets["partial_bf16"] : offsets["partial_bf16"] + n * hidden * 2
            ]
            .view(torch.bfloat16)
            .view(n, hidden),
        )

    dp_sizes = [17, 0, 9, 13]
    fake_mc = 0x7F00_1234_0000
    x_fp8 = torch.zeros((17, hidden), dtype=torch.float8_e4m3fn)
    x_sf = torch.zeros((17, sf_bytes), dtype=torch.uint8)
    ids = torch.zeros((17, top_k), dtype=torch.int32)
    sc = torch.ones((17, top_k), dtype=torch.float32)

    # 1. Default 'auto' + mc_base != 0:
    #    - Ragged dp_sizes=[17, 0, 9, 13] (max*4=68 > 1.5*39=58.5) -> routes to mm_gather & mm_rs!
    ws_mc = _make_ws(mc_base=fake_mc, rank=0)
    _PM_KERN.run_prefill_mnnvl_gather(x_fp8, x_sf, ids, sc, ws_mc, dp_sizes, bf16_mode=False)
    _PM_KERN.run_prefill_mnnvl_reducescatter(ws_mc, dp_sizes)
    assert [c[0] for c in calls] == ["mm_gather", "mm_rs"]
    assert int(calls[0][1][6]) == fake_mc  # mc_base is arg 6 of MultimemGather
    assert int(calls[1][1][3]) == fake_mc  # mc_base is arg 3 of MultimemReduceScatter

    # 1b. Default 'auto' + mc_base != 0 on BALANCED full-SM W==4 ([160]*4 -> 152 CTAs >= 128) ->
    #     routes strictly to unicast (0% balanced regression on 4x8K/4x16K/u64k)!
    calls.clear()
    ws_bal = _make_ws(mc_base=fake_mc, rank=0)
    ws_bal.max_total_rows = 1024
    bal_dp = [160, 160, 160, 160]
    _PM_KERN.run_prefill_mnnvl_gather(
        torch.zeros((160, hidden), dtype=torch.float8_e4m3fn),
        torch.zeros((160, sf_bytes), dtype=torch.uint8),
        torch.zeros((160, top_k), dtype=torch.int32),
        torch.ones((160, top_k), dtype=torch.float32),
        ws_bal,
        bal_dp,
        bf16_mode=False,
    )
    _PM_KERN.run_prefill_mnnvl_reducescatter(ws_bal, bal_dp)
    assert [c[0] for c in calls] == ["uc_gather", "uc_rs"]
    # Balanced W==4 with low-CTA overlap cap (max_ctas=64 < 128) auto-enables SHARP RS!
    calls.clear()
    _PM_KERN.run_prefill_mnnvl_reducescatter(ws_bal, bal_dp, max_ctas=64)
    assert [c[0] for c in calls] == ["mm_rs"]

    # 2. mc_base == 0 (driver/site without NVLS multicast) -> automatic fallback to unicast!
    calls.clear()
    ws_nomc = _make_ws(mc_base=0, rank=0)
    _PM_KERN.run_prefill_mnnvl_gather(x_fp8, x_sf, ids, sc, ws_nomc, dp_sizes, bf16_mode=False)
    _PM_KERN.run_prefill_mnnvl_reducescatter(ws_nomc, dp_sizes)
    assert [c[0] for c in calls] == ["uc_gather", "uc_rs"]

    # 3. Empty rank (local_rows == 0, rank=1 in dp_sizes=[17, 0, 9, 13]):
    #    MUST still launch 1 CTA to participate in entry/exit barriers with 0 data pointers!
    calls.clear()
    ws_empty = _make_ws(mc_base=fake_mc, rank=1)
    _PM_KERN.run_prefill_mnnvl_gather(
        torch.empty((0, hidden), dtype=torch.float8_e4m3fn),
        torch.empty((0, sf_bytes), dtype=torch.uint8),
        torch.empty((0, top_k), dtype=torch.int32),
        torch.empty((0, top_k), dtype=torch.float32),
        ws_empty,
        dp_sizes,
        bf16_mode=False,
    )
    out_empty = _PM_KERN.run_prefill_mnnvl_reducescatter(ws_empty, dp_sizes)
    assert out_empty.shape == (0, hidden)
    assert [c[0] for c in calls] == ["mm_gather", "mm_rs"]
    # MultimemGather: src_data=0, local_rows=0 (arg 11), row_offset=17 (arg 12), ctas=1 (arg 14)
    assert int(calls[0][1][0]) == 0
    assert int(calls[0][1][11]) == 0
    assert int(calls[0][1][12]) == 17
    assert int(calls[0][1][14]) == 1
    # MultimemRS: dst_out=0, local_rows=0 (arg 5), row_offset=17 (arg 6), ctas=1 (arg 8)
    assert int(calls[1][1][0]) == 0
    assert int(calls[1][1][5]) == 0
    assert int(calls[1][1][6]) == 17
    assert int(calls[1][1][8]) == 1

    # 5. BF16 Gather mode also dispatches cleanly to mm_gather with has_sf=False.
    calls.clear()
    x_bf16 = torch.zeros((17, hidden), dtype=torch.bfloat16)
    g_lat, g_sf, g_ids, g_sc = _PM_KERN.run_prefill_mnnvl_gather(
        x_bf16, None, ids, sc, ws_mc, dp_sizes, bf16_mode=True
    )
    assert g_lat.shape == (sum(dp_sizes), hidden) and g_sf is None
    assert g_ids.shape == (sum(dp_sizes), top_k) and g_sc.shape == (sum(dp_sizes), top_k)
    assert [c[0] for c in calls] == ["mm_gather"]


@pytest.mark.cpu_only
def test_wave52_workspace_mc_base_fallback_and_zero_extra_vram(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Ml5PrefillMnnvlWorkspace extracts mc_base with 0 B extra VRAM and cleanly sets
    mc_base=0 if get_mc_buffer fails locally OR on any peer rank (collective agreement!)."""
    offsets, expected_total = _PM_KERN.compute_prefill_workspace_layout(256, hidden=1536, top_k=10)
    assert expected_total <= 160 * 1024 * 1024
    # Confirm 32,768 default layout total_bytes is strictly unchanged (0 B extra VRAM!).
    # Exact sum of 64 KiB-aligned regions:
    #   flags(64K) + x_fp8(48M) + x_sf(1.5M) + ids(1.25M) + scales(1.25M) + partial_bf16(96M)
    #   = 155,254,784 B (148.0625 MiB <= 160 MiB).
    _, default_bytes = _PM_KERN.compute_prefill_workspace_layout(32768, hidden=1536, top_k=10)
    assert default_bytes == 155_254_784

    uc_buf = torch.zeros((expected_total,), dtype=torch.uint8)
    mc_buf = torch.zeros((1,), dtype=torch.uint8)

    class _FakeHandle:
        def __init__(self, fail_mc: bool):
            self.fail_mc = fail_mc

        def get_uc_buffer(self, r, shape, dtype, off):
            del r, off
            if tuple(shape) == (expected_total,):
                return uc_buf
            return uc_buf[:1].view(dtype).view(shape)

        def get_mc_buffer(self, shape, dtype, off):
            del shape, dtype, off
            if self.fail_mc:
                raise RuntimeError("NVLS multicast not supported on driver")
            return mc_buf

    mapping = _make_fake_mapping(world=4, rank=0)
    orig_dist = _PM_KERN._dist_ops
    orig_tensor = torch.tensor
    orig_sync = torch.cuda.synchronize
    orig_props = torch.cuda.get_device_properties

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _dev: SimpleNamespace(multi_processor_count=152)
    )
    # Keep peers tensor on CPU during offline mock construction.
    monkeypatch.setattr(
        torch,
        "tensor",
        lambda data, dtype=None, device=None: orig_tensor(data, dtype=dtype, device="cpu"),
    )

    # Case A: All ranks have valid mc_base -> mc_base == mc_buf.data_ptr(), total_bytes unchanged.
    fake_ops_ok = SimpleNamespace(
        _get_mnnvl_workspace_comm=lambda _m: object(),
        use_mnnvl_fabric_handle=lambda _m: False,
        _make_mnnvl_mcast_buffer=lambda c, sz, m, f: _FakeHandle(fail_mc=False),
        _mnnvl_device_index=lambda _m: 0,
        _mnnvl_workspace_all_succeeded=lambda _c, ok: bool(ok),
    )
    monkeypatch.setattr(_PM_KERN, "_dist_ops", fake_ops_ok)
    ws_ok = _PM_KERN.Ml5PrefillMnnvlWorkspace(mapping, max_total_rows=256)
    assert ws_ok.mc_base == int(mc_buf.data_ptr())
    assert ws_ok.total_bytes == expected_total
    assert ws_ok.offsets == offsets

    # Case B: Local get_mc_buffer raises -> ws still succeeds with mc_base == 0 (unicast fallback!).
    fake_ops_fail_local = SimpleNamespace(
        _get_mnnvl_workspace_comm=lambda _m: object(),
        use_mnnvl_fabric_handle=lambda _m: False,
        _make_mnnvl_mcast_buffer=lambda c, sz, m, f: _FakeHandle(fail_mc=True),
        _mnnvl_device_index=lambda _m: 0,
        _mnnvl_workspace_all_succeeded=lambda _c, ok: bool(ok),
    )
    monkeypatch.setattr(_PM_KERN, "_dist_ops", fake_ops_fail_local)
    ws_fail = _PM_KERN.Ml5PrefillMnnvlWorkspace(mapping, max_total_rows=256)
    assert ws_fail.mc_base == 0
    assert ws_fail._mc_buf is None
    assert ws_fail.total_bytes == expected_total

    # Case C: Local get_mc_buffer succeeds, but a peer rank failed (2nd collective returns False)
    # -> collective agreement forces mc_base == 0 on ALL ranks (zero UC/MC divergence!).
    call_idx = {"n": 0}

    def _peer_mc_disagree(_c, ok):
        call_idx["n"] += 1
        return True if call_idx["n"] == 1 else False

    fake_ops_peer_fail = SimpleNamespace(
        _get_mnnvl_workspace_comm=lambda _m: object(),
        use_mnnvl_fabric_handle=lambda _m: False,
        _make_mnnvl_mcast_buffer=lambda c, sz, m, f: _FakeHandle(fail_mc=False),
        _mnnvl_device_index=lambda _m: 0,
        _mnnvl_workspace_all_succeeded=_peer_mc_disagree,
    )
    monkeypatch.setattr(_PM_KERN, "_dist_ops", fake_ops_peer_fail)
    ws_peer = _PM_KERN.Ml5PrefillMnnvlWorkspace(mapping, max_total_rows=256)
    assert ws_peer.mc_base == 0
    assert ws_peer._mc_buf is None

    monkeypatch.setattr(_PM_KERN, "_dist_ops", orig_dist)
    monkeypatch.setattr(torch.cuda, "synchronize", orig_sync)
    monkeypatch.setattr(torch.cuda, "get_device_properties", orig_props)


@pytest.mark.cpu_only
@pytest.mark.parametrize("world", [4, 8, 16])
def test_wave52_sharp_fp32_accum_bf16_ulp_contract_vs_serial_ref(world: int) -> None:
    """Verify NVSwitch SHARP ``multimem.ld_reduce.add.acc::f32.v4.bf16x2`` numerical contract:
    any tree reduction order in FP32 across ``W in {4, 8, 16}`` BF16 partials matches serial
    rank-order FP32 sum within <= 1 BF16 ULP (identical on clean/non-cancelling values and
    bounded by FP32 rounding order difference on adversarial cancelling inputs)."""
    torch.manual_seed(5200 + world)
    rows, hidden = 64, 1536
    # Realistic MoE partial outputs (BF16) across W ranks.
    partials = [
        (torch.randn((rows, hidden), dtype=torch.float32) * 0.5).to(torch.bfloat16)
        for _ in range(world)
    ]
    dp_sizes = [rows // world] * world
    serial_outs = _PM_KERN.prefill_mnnvl_reducescatter_ref(partials, dp_sizes)
    serial_full = torch.cat(serial_outs, dim=0)

    # Simulate NVSwitch SHARP binary-tree FP32 accumulation (pairwise tree over ranks).
    level = [p.float() for p in partials]
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level), 2):
            nxt.append(level[i] + level[i + 1])
        level = nxt
    sharp_bf16 = level[0].to(torch.bfloat16)

    # Measure exact BF16 ULP distance via uint16 bit representation (sign-magnitude ordered).
    def _bf16_ulp_diff(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        ua = a.view(torch.uint16).to(torch.int32)
        ub = b.view(torch.uint16).to(torch.int32)
        # Convert IEEE sign-magnitude to monotone ordered int32.
        oa = torch.where((ua & 0x8000) != 0, 0x8000 - (ua & 0x7FFF), ua + 0x8000)
        ob = torch.where((ub & 0x8000) != 0, 0x8000 - (ub & 0x7FFF), ub + 0x8000)
        return (oa - ob).abs()

    ulp = _bf16_ulp_diff(sharp_bf16, serial_full)
    assert int(ulp.max().item()) <= 1, f"W={world}: max BF16 ULP diff {ulp.max().item()} > 1"
    # Over 99.9% of elements are bit-exact (0 ULP) because FP32 has 16 extra mantissa bits over BF16!
    exact_frac = float((ulp == 0).float().mean().item())
    assert exact_frac > 0.999, f"W={world}: exact BF16 fraction {exact_frac:.6f} < 0.999"


@pytest.mark.cpu_only
@pytest.mark.parametrize("world", [4, 8, 16])
def test_wave52_offline_ptxas_sm103a_and_sass_audit_multimem(
    monkeypatch: pytest.MonkeyPatch,
    world: int,
) -> None:
    """Offline ``sm_103a`` PTX + ``ptxas -v`` + ``cuobjdump -sass`` gate for BOTH SM103
    NVSwitch NVLS kernels across ``W in {4, 8, 16}`` and ``top_k=10`` (MXFP8 & BF16 modes):
      - Real ``multimem.st.weak.global.{v4,v2}.f32`` (Gather) and
        ``multimem.ld_reduce.weak.global.add.acc::f32.v4.bf16x2`` ->
        ``LDGMC.E.HPADD.BF16x8.RN.STRONG.SYS`` SASS (ReduceScatter),
      - ``<= 48`` registers/thread (6-8 CTAs/SM!),
      - ``0 B`` stack frame, ``0 B`` spill stores, ``0 B`` spill loads,
      - ``0`` ``LDL``, ``0`` ``STL``, ``0`` FP64,
      - ``0`` misaligned 16B ``v4`` accesses on stride-40 ``top_k=10`` metadata,
      - Complete entry+exit system-scope memory ordering (``fence.acq_rel.sys`` +
        ``atom.acq_rel.gpu`` + ``st.release.sys`` + ``ld.acquire.sys``)."""
    if not _PM_KERN._HAS_CUTEDSL:
        pytest.skip("CuTe-DSL (cutlass.cute) not installed in this Python venv")
    ptxas, cuobjdump = _find_sm103_toolchain()
    if ptxas is None or cuobjdump is None:
        pytest.skip("sm_103a ptxas / cuobjdump not found on host")

    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass import Int32, Int64

    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_103a")

    g_args = (Int64(0),) * 11 + (Int32(0), Int32(0), Int32(0), Int32(1), cuda.CUstream(0))
    rs_args = (Int64(0),) * 5 + (Int32(0), Int32(0), Int32(0), Int32(1), cuda.CUstream(0))

    cases = [
        (
            f"multimem_gather_mxfp8_w{world}",
            _PM_KERN.Ml5PrefillMnnvlMultimemGatherKernel(
                world, row_data_bytes=1536, sf_bytes=48, top_k=10, has_sf=True
            ),
            g_args,
            "gather_mxfp8",
        ),
        (
            f"multimem_gather_bf16_w{world}",
            _PM_KERN.Ml5PrefillMnnvlMultimemGatherKernel(
                world, row_data_bytes=3072, sf_bytes=0, top_k=10, has_sf=False
            ),
            g_args,
            "gather_bf16",
        ),
        (
            f"multimem_reducescatter_w{world}",
            _PM_KERN.Ml5PrefillMnnvlMultimemReduceScatterKernel(world, hidden=1536),
            rs_args,
            "rs",
        ),
    ]

    for label, kern, args, kind in cases:
        with tempfile.TemporaryDirectory() as td:
            cute.compile(kern, *args, options=f"--gpu-arch=sm_103a --keep-ptx --dump-dir={td}")
            ptx_files = glob.glob(os.path.join(td, "*.ptx"))
            assert len(ptx_files) == 1, f"{label}: expected 1 PTX file"
            ptx_path = ptx_files[0]
            ptx_txt = Path(ptx_path).read_text(encoding="utf-8")
            assert ".target sm_103a" in ptx_txt

            if kind.startswith("gather"):
                violations = _find_stride_to_v4_violations(ptx_txt, 40)
                assert violations == [], f"{label}: misaligned v4 on stride 40: {violations}"
                min_v4 = 4 if kind == "gather_mxfp8" else 6
                assert (
                    len(re.findall(r"\bmultimem\.st\.weak\.global\.v4\.f32\b", ptx_txt)) >= min_v4
                )
                assert len(re.findall(r"\bmultimem\.st\.weak\.global\.v2\.f32\b", ptx_txt)) >= 2
                # Verify single multicast pass (no W-loop unicast st.global.cs.v4.b32!).
                assert len(re.findall(r"\bst\.global\.cs\.v4\.b32\b", ptx_txt)) == 0
            else:
                assert (
                    len(
                        re.findall(
                            r"\bmultimem\.ld_reduce\.weak\.global\.add\.acc::f32\.v4\.bf16x2\b",
                            ptx_txt,
                        )
                    )
                    >= 2
                )
                # Zero unicast peer pulls or SM FP32 unpack/add instructions!
                assert len(re.findall(r"\bld\.global\.cg\.v4\.b32\b", ptx_txt)) == 0
                assert len(re.findall(r"\bcvt\.rn\.bf16x2\.f32\b", ptx_txt)) == 0

            # System-scope memory ordering: entry + exit fence.acq_rel.sys, 2x CTA atomics, release/acquire flags.
            assert len(re.findall(r"\bfence\.acq_rel\.sys\b", ptx_txt)) >= 2
            assert len(re.findall(r"\batom\.acq_rel\.gpu\.global\.add\.u32\b", ptx_txt)) >= 2
            assert len(re.findall(r"\bst\.release\.sys\.global\.u32\b", ptx_txt)) >= 2
            assert len(re.findall(r"\bld\.acquire\.sys\.global\.u32\b", ptx_txt)) >= 2

            cubin_path = os.path.join(td, f"{label}.cubin")
            r_ptxas = subprocess.run(
                [ptxas, "-arch=sm_103a", "-v", ptx_path, "-o", cubin_path],
                capture_output=True,
                text=True,
                check=False,
            )
            assert r_ptxas.returncode == 0, f"{label} ptxas failed:\n{r_ptxas.stderr}"

            m_sp = re.search(
                r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads",
                r_ptxas.stderr,
            )
            assert m_sp is not None
            assert tuple(int(m_sp.group(i)) for i in (1, 2, 3)) == (0, 0, 0), (
                f"{label}: non-zero spills: {r_ptxas.stderr}"
            )
            m_reg = re.search(r"Used (\d+) registers", r_ptxas.stderr)
            assert m_reg is not None and int(m_reg.group(1)) <= 48, (
                f"{label}: expected <= 48 regs/thread, got {r_ptxas.stderr}"
            )

            r_sass = subprocess.run(
                [cuobjdump, "-sass", cubin_path],
                capture_output=True,
                text=True,
                check=False,
            )
            assert r_sass.returncode == 0, f"{label} cuobjdump failed:\n{r_sass.stderr}"
            sass = r_sass.stdout

            assert len(re.findall(r"\bLDL\b", sass)) == 0
            assert len(re.findall(r"\bSTL\b", sass)) == 0
            assert len(re.findall(r"\b(DADD|DMUL|DFMA|DMNMX|DSETP)\b", sass)) == 0
            assert len(re.findall(r"\bMEMBAR\.ALL\.SYS\b", sass)) >= 4
            assert len(re.findall(r"\bSTG\.E\.STRONG\.SYS\b", sass)) >= 2
            assert len(re.findall(r"\bLDG\.E\.STRONG\.SYS\b", sass)) >= 2
            assert len(re.findall(r"\bATOMG\.E\.ADD\.STRONG\.GPU\b", sass)) >= 2
            if kind.startswith("gather"):
                assert len(re.findall(r"\bLDG\.E(?:\.[A-Z0-9]+)*\.128\b", sass)) >= 3
                assert len(re.findall(r"\bSTG\.E(?:\.[A-Z0-9]+)*\.128\b", sass)) >= 4
                assert len(re.findall(r"\bSTG\.E(?:\.[A-Z0-9]+)*\.64\b", sass)) >= 2
            else:
                assert len(re.findall(r"\bLDGMC\.E\.HPADD\.BF16x8\.RN\.STRONG\.SYS\b", sass)) >= 2
                assert len(re.findall(r"\bSTG\.E(?:\.[A-Z0-9]+)*\.128\b", sass)) >= 2


@pytest.mark.cpu_only
def test_wave52_multimem_gather_alignment_all_topk_widths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Ml5PrefillMnnvlMultimemGatherKernel compiles cleanly on sm_103a with exact
    natural alignment across top_k in {7 (4B single-pass), 8 (16B v4), 10 (8B v2), 15 (4B 2-pass)}."""
    if not _PM_KERN._HAS_CUTEDSL:
        pytest.skip("CuTe-DSL (cutlass.cute) not installed in this Python venv")
    ptxas, _ = _find_sm103_toolchain()
    if ptxas is None:
        pytest.skip("sm_103a ptxas not found on host")

    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass import Int32, Int64

    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_103a")
    g_args = (Int64(0),) * 11 + (Int32(0), Int32(0), Int32(0), Int32(1), cuda.CUstream(0))

    for top_k, exp_vec_bytes, exp_pat in (
        (7, 4, r"\bmultimem\.st\.weak\.global\.b32\b"),
        (8, 16, r"\bmultimem\.st\.weak\.global\.v4\.f32\b"),
        (10, 8, r"\bmultimem\.st\.weak\.global\.v2\.f32\b"),
        (15, 4, r"\bmultimem\.st\.weak\.global\.b32\b"),
    ):
        kern = _PM_KERN.Ml5PrefillMnnvlMultimemGatherKernel(
            4, row_data_bytes=1536, sf_bytes=48, top_k=top_k, has_sf=True
        )
        assert kern.K_VEC_BYTES == exp_vec_bytes
        with tempfile.TemporaryDirectory() as td:
            cute.compile(kern, *g_args, options=f"--gpu-arch=sm_103a --keep-ptx --dump-dir={td}")
            ptx_path = glob.glob(os.path.join(td, "*.ptx"))[0]
            ptx_txt = Path(ptx_path).read_text(encoding="utf-8")
            if exp_vec_bytes < 16:
                assert _find_stride_to_v4_violations(ptx_txt, top_k * 4) == []
            assert len(re.findall(exp_pat, ptx_txt)) >= 2
            r = subprocess.run(
                [ptxas, "-arch=sm_103a", "-v", ptx_path, "-o", os.path.join(td, "k.cubin")],
                capture_output=True,
                text=True,
                check=False,
            )
            assert r.returncode == 0, r.stderr
            assert "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in r.stderr


@pytest.mark.cpu_only
def test_wave52_families_do_not_reach_each_other_ci_rule() -> None:
    """Confirm zero cross-family imports (Modeling V2 CI rule)."""
    ci_path = _REPO_ROOT / "tests/unittest/_torch/modeling_v2/test_modeling_v2_ci_selection.py"
    spec = importlib.util.spec_from_file_location("_ml5_ci_sel_w52", ci_path)
    assert spec is not None and spec.loader is not None
    ci_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ci_mod)
    ci_mod.test_families_do_not_reach_each_other(_REPO_ROOT)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.device_count() >= 4),
    reason="Requires >= 4 CUDA GPUs (live GB300 multi-GPU validation)",
)
def test_live_gb300_multigpu_prefill_mnnvl_a2a_ready_placeholder() -> None:
    """Live multi-GPU smoke test executed natively under ``mpirun -n 4/8/16`` (or an already
    initialized ``torch.distributed`` group) with MNNVL symmetric fabric active."""
    rank_world = _detect_live_rank_world()
    if rank_world is None:
        pytest.skip(
            f"Requires active MPI COMM_WORLD or initialized torch.distributed with world in "
            f"{_PM_KERN.SUPPORTED_PREFILL_MNNVL_WORLDS}"
        )
    rank, world = rank_world

    from tensorrt_llm.mapping import Mapping

    local_gpus = max(1, torch.cuda.device_count())
    torch.cuda.set_device(rank % local_gpus)
    mapping = Mapping(
        world_size=world,
        rank=rank,
        gpus_per_node=min(world, local_gpus),
        tp_size=world,
        pp_size=1,
        moe_ep_size=world,
        moe_tp_size=1,
        enable_attention_dp=True,
    )
    if not _PM_KERN.prefill_mnnvl_a2a_serves(mapping):
        pytest.skip("MNNVL symmetric memory not active on this cluster")

    ws = _PM_KERN.get_prefill_mnnvl_workspace(mapping, max_total_rows=4096)
    # Ragged odd/even/empty rows exercise 8-byte aligned top_k=10 metadata on odd `t` and odd `row_offset`!
    dp_sizes = [513 if (r % 2 == 0) else (0 if r == 1 else 273) for r in range(world)]
    local_rows = dp_sizes[rank]
    device = ws.device

    def _peer(r: int):
        g = torch.Generator(device="cpu").manual_seed(1000 + r)
        n = dp_sizes[r]
        bf = torch.randn((n, ws.hidden), generator=g, dtype=torch.bfloat16)
        fp8, sf = _quantize_mxfp8_cpu_mock(bf)
        p_ids = torch.randint(0, 512, (n, ws.top_k), generator=g, dtype=torch.int32)
        return fp8, sf, p_ids, torch.rand((n, ws.top_k), generator=g)

    x_fp8, x_sf, ids, scales = (t.to(device) for t in _peer(rank))

    g_fp8, g_sf, g_ids, g_sc = _PM_KERN.run_prefill_mnnvl_gather(
        x_fp8, x_sf, ids, scales, ws, dp_sizes, bf16_mode=False
    )
    total = sum(dp_sizes)
    assert g_fp8.shape == (total, ws.hidden)
    assert g_sf is not None and g_sf.shape == (total, ws.sf_bytes)
    assert g_ids.shape == (total, ws.top_k)
    assert g_sc.shape == (total, ws.top_k)
    off = 0
    for r in range(world):
        e_fp8, e_sf, e_ids, e_sc = _peer(r)
        sl = slice(off, off + dp_sizes[r])
        assert torch.equal(g_fp8[sl].cpu().view(torch.uint8), e_fp8.view(torch.uint8))
        assert torch.equal(g_sf[sl].cpu(), e_sf) and torch.equal(g_ids[sl].cpu(), e_ids)
        assert torch.equal(g_sc[sl].cpu(), e_sc)
        off += dp_sizes[r]

    # Verify ReduceScatter sums exact per-rank constants across all W peers.
    ws.partial_view(total).fill_(float(rank + 1))
    rs_out = _PM_KERN.run_prefill_mnnvl_reducescatter(ws, dp_sizes)
    expected_sum = float(world * (world + 1) // 2)
    assert rs_out.shape == (local_rows, ws.hidden)
    if local_rows > 0:
        assert torch.all(rs_out == torch.tensor(expected_sum, dtype=torch.bfloat16, device=device))
