#!/usr/bin/env python3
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
"""Single-engine multi-workload Pareto sweep and dual-pass module probe runner.

Load weights once, configure case-specific KV capacity and Pareto CUDA graph
batch sizes, and sweep all decode, prefill, chunked, and mixed workloads inside
one executor lifetime. Write standardized JSON for downstream DB ingestion.
"""

from __future__ import annotations

import argparse
import contextlib
import inspect
import json
import math
import os
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

DEFAULT_PARETO_WORKLOADS: list[dict[str, Any]] = [
    {
        "id": "dec_b1_kv1k",
        "kind": "decode",
        "region": "low_latency",
        "batch_size": 1,
        "kv_len": 1024,
        "ctx_len": 0,
        "probe": False,
    },
    {
        "id": "dec_b4_kv8k",
        "kind": "decode",
        "region": "low_latency",
        "batch_size": 4,
        "kv_len": 8192,
        "ctx_len": 0,
        "probe": False,
    },
    {
        "id": "dec_b8_kv12k",
        "kind": "decode",
        "region": "low_latency",
        "batch_size": 8,
        "kv_len": 12288,
        "ctx_len": 0,
        "probe": False,
    },
    {
        "id": "dec_b16_kv4k",
        "kind": "decode",
        "region": "knee",
        "batch_size": 16,
        "kv_len": 4096,
        "ctx_len": 0,
        "probe": False,
    },
    {
        "id": "dec_b32_kv8k",
        "kind": "decode",
        "region": "knee",
        "batch_size": 32,
        "kv_len": 8192,
        "ctx_len": 0,
        "probe": False,
    },
    {
        "id": "dec_b64_kv4k",
        "kind": "decode",
        "region": "high_tput",
        "batch_size": 64,
        "kv_len": 4096,
        "ctx_len": 0,
        "probe": False,
    },
    {
        "id": "dec_b64_kv12k",
        "kind": "decode",
        "region": "high_tput",
        "batch_size": 64,
        "kv_len": 12288,
        "ctx_len": 0,
        "probe": False,
    },
    {
        "id": "dec_b128_kv4k",
        "kind": "decode",
        "region": "high_tput",
        "batch_size": 128,
        "kv_len": 4096,
        "ctx_len": 0,
        "probe": False,
    },
    {
        "id": "dec_b256_kv2k",
        "kind": "decode",
        "region": "high_tput",
        "batch_size": 256,
        "kv_len": 2048,
        "ctx_len": 0,
        "probe": False,
    },
    {
        "id": "ctx_4k",
        "kind": "prefill",
        "region": "ctx_mixed",
        "batch_size": 1,
        "kv_len": 0,
        "ctx_len": 4096,
        "probe": True,
    },
    {
        "id": "ctx_12k",
        "kind": "prefill",
        "region": "ctx_mixed",
        "batch_size": 1,
        "kv_len": 0,
        "ctx_len": 12288,
        "probe": True,
    },
    {
        "id": "chunk_4k_kv8k",
        "kind": "chunked",
        "region": "ctx_mixed",
        "batch_size": 1,
        "kv_len": 8192,
        "ctx_len": 4096,
        "probe": True,
    },
    {
        "id": "mixed_2k_b32_kv4k",
        "kind": "mixed",
        "region": "ctx_mixed",
        "batch_size": 32,
        "kv_len": 4096,
        "ctx_len": 2048,
        "probe": True,
    },
]

STANDARD_MODULE_BUCKETS: tuple[str, ...] = (
    "attention",
    "recurrent_kda",
    "moe",
    "dense_mlp",
    "engram",
    "residual_norm_comm",
    "spec_draft",
)


@dataclass(frozen=True)
class ModelSpec:
    """Static launch specification for one Pareto benchmark model."""

    key: str
    name: str
    subdir: str
    total_layers: int
    default_tp: int
    default_ep: int
    tokens_per_block: int
    kv_cache_dtype: str
    modeling_v2: str
    max_seq_len: int = 16384
    max_num_tokens: int = 16384
    max_batch_size: int = 256
    default_kv_max_tokens: int = 900_000
    extra_kv_cfg: tuple[tuple[str, Any], ...] = ()
    extra_llm_kwargs: tuple[tuple[str, Any], ...] = ()
    sparse_attention_kind: Optional[str] = None
    checkpoint_format: Optional[str] = None
    env_subdir_var: Optional[str] = None
    enable_cuda_graph: bool = True
    enable_chunked_prefill: bool = True
    disable_overlap_scheduler: bool = False
    # True when the runtime exposes Python decoder layers for forward-hook probing;
    # False for fused native C++ step targets (e.g. glm_5_3_flash_nvfp4__sm_10x__tp4).
    supports_module_probe: bool = True


MODEL_SPECS: dict[str, ModelSpec] = {
    "glm53": ModelSpec(
        key="glm53",
        name="GLM-5.3-Flash-NVFP4",
        subdir="GLM-5.3-Flash-NVFP4",
        total_layers=45,
        default_tp=4,
        default_ep=1,
        tokens_per_block=128,
        kv_cache_dtype="auto",
        modeling_v2="require",
        extra_kv_cfg=(("enable_kv_pool_rebalance", False),),
        supports_module_probe=False,
    ),
    "glm53_fp8": ModelSpec(
        key="glm53_fp8",
        name="GLM-5.3",
        subdir="GLM-5.3",
        total_layers=92,
        default_tp=8,
        default_ep=8,
        tokens_per_block=128,
        kv_cache_dtype="auto",
        modeling_v2="auto",
        supports_module_probe=True,
    ),
    "dsv41": ModelSpec(
        key="dsv41",
        name="DeepSeek-V4.1-Flash-NVFP4",
        subdir="DeepSeek-V4.1-Flash-NVFP4",
        total_layers=40,
        default_tp=4,
        default_ep=2,
        tokens_per_block=128,
        kv_cache_dtype="fp8",
        modeling_v2="auto",
        max_batch_size=288,
        default_kv_max_tokens=4_000_000,
        extra_kv_cfg=(("avg_seq_len", 4096),),
        sparse_attention_kind="csa2",
        supports_module_probe=True,
    ),
    "kimi31": ModelSpec(
        key="kimi31",
        name="Kimi-K3.1-Pro",
        subdir="Kimi-K3.1-Pro",
        total_layers=93,
        default_tp=8,
        default_ep=8,
        tokens_per_block=64,
        kv_cache_dtype="fp8",
        modeling_v2="require",
        extra_kv_cfg=(
            ("use_kv_cache_manager_v2", True),
            ("mamba_ssm_cache_dtype", "float32"),
        ),
        sparse_attention_kind="dsa_fp8",
        supports_module_probe=True,
    ),
    "muse_spark": ModelSpec(
        key="muse_spark",
        name="Muse-Spark-Open-816B-A42B-NVFP4",
        subdir="Muse-Spark-Open-816B-A42B-NVFP4",
        total_layers=64,
        default_tp=4,
        default_ep=4,
        tokens_per_block=128,
        kv_cache_dtype="fp8",
        modeling_v2="auto",
        extra_llm_kwargs=(
            ("moe_config", {"backend": "TRTLLM"}),
            ("allreduce_strategy", "NCCL"),
            ("disable_mm_encoder", True),
        ),
        supports_module_probe=True,
    ),
    "mistral_large4": ModelSpec(
        key="mistral_large4",
        name="Mistral-Large-4-1T-A52B-NVFP4",
        subdir="Mistral-Large-4-1T-A52B-NVFP4",
        total_layers=72,
        default_tp=4,
        default_ep=4,
        tokens_per_block=64,
        kv_cache_dtype="fp8",
        modeling_v2="require",
        checkpoint_format="mistral",
        extra_kv_cfg=(("enable_kv_pool_rebalance", False),),
        supports_module_probe=False,
    ),
    "qwen4_35b": ModelSpec(
        key="qwen4_35b",
        name="Qwen4-35B-A3B-NVFP4",
        subdir="nvidia-Qwen4-35B-A3B-NVFP4",
        total_layers=40,
        default_tp=4,
        default_ep=1,
        tokens_per_block=128,
        kv_cache_dtype="fp8",
        modeling_v2="require",
        default_kv_max_tokens=1_500_000,
        supports_module_probe=False,
    ),
    "inkling2": ModelSpec(
        key="inkling2",
        name="Inkling-2-Small",
        subdir="Inkling-2-Small",
        total_layers=48,
        default_tp=4,
        default_ep=4,
        tokens_per_block=128,
        kv_cache_dtype="auto",
        modeling_v2="require",
        enable_cuda_graph=False,
        enable_chunked_prefill=False,
        disable_overlap_scheduler=True,
        extra_kv_cfg=(
            ("use_kv_cache_manager_v2", True),
            ("enable_block_reuse", False),
            ("enable_swa_scratch_reuse", False),
        ),
        supports_module_probe=False,
    ),
    "beam": ModelSpec(
        key="beam",
        name="Reflection-Beam-NVFP4",
        subdir="Reflection-Beam-NVFP4",
        env_subdir_var="TRTLLM_TEST_TARGET_RELATIVE_PATH",
        total_layers=52,
        default_tp=4,
        default_ep=1,
        tokens_per_block=32,
        kv_cache_dtype="auto",
        modeling_v2="require",
        checkpoint_format="beam_nvfp4",
        max_num_tokens=8192,
        enable_cuda_graph=False,
        enable_chunked_prefill=False,
        disable_overlap_scheduler=True,
        supports_module_probe=False,
    ),
    "nemotron3_super": ModelSpec(
        key="nemotron3_super",
        name="NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4",
        subdir="NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4",
        total_layers=88,
        default_tp=4,
        default_ep=4,
        tokens_per_block=128,
        kv_cache_dtype="fp8",
        modeling_v2="auto",
        extra_kv_cfg=(
            ("mamba_ssm_cache_dtype", "float16"),
            ("mamba_ssm_stochastic_rounding", True),
            ("mamba_ssm_philox_rounds", 5),
        ),
        extra_llm_kwargs=(("moe_config", {"backend": "CUTLASS"}),),
        supports_module_probe=True,
    ),
    "nemotron3_ultra": ModelSpec(
        key="nemotron3_ultra",
        name="NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4",
        subdir="NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4",
        total_layers=118,
        default_tp=4,
        default_ep=4,
        tokens_per_block=128,
        kv_cache_dtype="fp8",
        modeling_v2="auto",
        extra_kv_cfg=(
            ("mamba_ssm_cache_dtype", "float16"),
            ("mamba_ssm_stochastic_rounding", True),
            ("mamba_ssm_philox_rounds", 5),
        ),
        extra_llm_kwargs=(("moe_config", {"backend": "CUTEDSL"}),),
        supports_module_probe=True,
    ),
    "nemotron3_nano_30b": ModelSpec(
        key="nemotron3_nano_30b",
        name="NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4",
        subdir="NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4",
        total_layers=52,
        default_tp=1,
        default_ep=1,
        tokens_per_block=128,
        kv_cache_dtype="fp8",
        modeling_v2="auto",
        supports_module_probe=True,
    ),
    "nemotron3_nano_4b": ModelSpec(
        key="nemotron3_nano_4b",
        name="NVIDIA-Nemotron-3-Nano-4B-FP8",
        subdir="NVIDIA-Nemotron-3-Nano-4B-FP8",
        total_layers=32,
        default_tp=1,
        default_ep=1,
        tokens_per_block=128,
        kv_cache_dtype="fp8",
        modeling_v2="auto",
        supports_module_probe=True,
    ),
    "nemotron3_nano_omni": ModelSpec(
        key="nemotron3_nano_omni",
        name="NVIDIA-Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4",
        subdir="NVIDIA-Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4",
        total_layers=52,
        default_tp=1,
        default_ep=1,
        tokens_per_block=128,
        kv_cache_dtype="auto",
        modeling_v2="auto",
        extra_kv_cfg=(("mamba_ssm_cache_dtype", "float32"),),
        extra_llm_kwargs=(
            ("moe_config", {"backend": "CUTLASS"}),
            ("disable_mm_encoder", True),
        ),
        supports_module_probe=True,
    ),
    "nemotron35_lightning": ModelSpec(
        key="nemotron35_lightning",
        name="NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4",
        subdir="NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4",
        total_layers=52,
        default_tp=1,
        default_ep=1,
        tokens_per_block=128,
        kv_cache_dtype="fp8",
        modeling_v2="auto",
        extra_llm_kwargs=(("moe_config", {"backend": "CUTEDSL"}),),
        supports_module_probe=True,
    ),
}


def resolve_model_path(spec: ModelSpec, model_path_override: Optional[str] = None) -> Path:
    """Resolve model checkpoint directory from explicit override or LLM_MODELS_ROOT."""
    if model_path_override:
        return Path(model_path_override)
    models_root = os.environ.get("LLM_MODELS_ROOT", "")
    if spec.env_subdir_var:
        env_val = os.environ.get(spec.env_subdir_var, "").strip()
        if env_val:
            candidate = Path(env_val)
            if candidate.is_absolute():
                return candidate
            if models_root:
                return Path(models_root) / candidate
    if not models_root:
        raise ValueError("Set LLM_MODELS_ROOT or pass --model-path.")
    return Path(models_root) / spec.subdir


def detect_total_layers(checkpoint_dir: Path, fallback: int) -> int:
    """Read num_hidden_layers from checkpoint config.json when available."""
    cfg_path = checkpoint_dir / "config.json"
    if not cfg_path.is_file():
        return fallback
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return fallback
    for container in (
        cfg,
        cfg.get("text_config"),
        cfg.get("llm_config"),
        cfg.get("language_config"),
    ):
        if isinstance(container, dict):
            val = container.get("num_hidden_layers")
            if isinstance(val, int) and val > 0:
                return val
    return fallback


def parse_layer_window(text: str, total_layers: int) -> tuple[int, int]:
    """Parse layer window 'start:end' or 'full' into a validated (start, end) tuple."""
    raw = text.strip().lower()
    if raw in ("full", "all", ""):
        return (0, total_layers)
    parts = raw.replace("[", "").replace(")", "").replace(",", ":").split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid layer window '{text}'; expected 'start:end' or 'full'.")
    start, end = int(parts[0]), int(parts[1])
    if start != 0:
        raise ValueError("Prefix slicing requires start=0 to preserve model routing and weights.")
    if not (1 <= end <= total_layers):
        raise ValueError(f"Layer window end={end} is outside [1, {total_layers}].")
    return (start, end)


def pareto_cuda_graph_batch_sizes(
    workloads: list[dict[str, Any]], max_batch_size: int
) -> list[int]:
    """Collect the exact sorted decode batch sizes present in the Pareto matrix."""
    sizes = sorted(
        {
            int(w["batch_size"])
            for w in workloads
            if w["kind"] == "decode" and int(w["batch_size"]) <= max_batch_size
        }
    )
    return sizes or [1]


def compute_proxy_metrics(
    workload: dict[str, Any],
    step_ms: float,
    world_size: int,
) -> dict[str, Optional[float]]:
    """Compute proxy Pareto coordinates from one unprobed forward step latency."""
    if step_ms <= 0 or world_size <= 0:
        return {
            "proxy_tps_per_user": None,
            "proxy_tps_per_gpu": None,
            "proxy_ctx_tok_s_per_gpu": None,
        }
    kind = workload["kind"]
    if kind == "decode":
        tps_user = 1000.0 / step_ms
        tps_gpu = float(workload["batch_size"]) * tps_user / float(world_size)
        return {
            "proxy_tps_per_user": round(tps_user, 2),
            "proxy_tps_per_gpu": round(tps_gpu, 2),
            "proxy_ctx_tok_s_per_gpu": None,
        }
    step_tokens = int(workload["ctx_len"]) + (int(workload["batch_size"]) if kind == "mixed" else 0)
    ctx_tok_s_gpu = float(step_tokens) * 1000.0 / step_ms / float(world_size)
    return {
        "proxy_tps_per_user": None,
        "proxy_tps_per_gpu": None,
        "proxy_ctx_tok_s_per_gpu": round(ctx_tok_s_gpu, 2),
    }


def classify_submodule_bucket(name: str, cls_name: str) -> str:
    """Map one decoder sub-module name/class into one of the 7 standard buckets."""
    token = f"{name} {cls_name}".lower()
    if "engram" in token:
        return "engram"
    if (
        "kda" in token
        or "mamba" in token
        or "gdn" in token
        or "linear_attn" in token
        or "recurrent" in token
    ):
        return "recurrent_kda"
    if "moe" in token or "expert" in token:
        return "moe"
    if "attn" in token or "mla" in token or "csa" in token or "swa" in token:
        return "attention"
    if "mlp" in token or "ffn" in token:
        return "dense_mlp"
    if "draft" in token or "mtp" in token or "eagle" in token:
        return "spec_draft"
    return "residual_norm_comm"


def aggregate_module_breakdown_ms(raw_timings_ms: dict[str, float]) -> dict[str, float]:
    """Normalize arbitrary per-submodule timings into the 7 fixed module buckets."""
    totals = {k: 0.0 for k in STANDARD_MODULE_BUCKETS}
    for key, val in raw_timings_ms.items():
        bucket = key if key in totals else classify_submodule_bucket(key, "")
        totals[bucket] += float(val)
    return {k: round(v, 3) for k, v in totals.items() if v > 0.0}


def validate_pareto_payload(
    payload: dict[str, Any],
    spec: ModelSpec,
    expected_workloads: Optional[list[dict[str, Any]]] = None,
) -> None:
    """Validate sweep JSON completeness, latencies, and module-probe outputs."""
    assert payload.get("model_name") == spec.name, (
        f"Expected model_name={spec.name!r}, got {payload.get('model_name')!r}"
    )
    workloads = (
        expected_workloads if expected_workloads is not None else select_workloads(None, spec)
    )
    expected_ids = [w["id"] for w in workloads]
    probe_ids = {w["id"] for w in workloads if w.get("probe")}

    cases = payload.get("cases", [])
    seen_ids: list[str] = [c.get("id", "") for c in cases]
    assert len(seen_ids) == len(set(seen_ids)), f"Duplicate workload IDs in payload: {seen_ids}"

    case_by_id = {c["id"]: c for c in cases}
    missing = [wid for wid in expected_ids if wid not in case_by_id]
    unexpected = [wid for wid in seen_ids if wid not in set(expected_ids)]
    assert not missing, f"Missing required workloads: {missing}"
    assert not unexpected, f"Unexpected workloads in payload: {unexpected}"

    if spec.supports_module_probe:
        assert payload.get("probe_available") is True, (
            f"Expected probe_available=True for {spec.name}"
        )

    valid_buckets = set(STANDARD_MODULE_BUCKETS)
    for wid in expected_ids:
        case = case_by_id[wid]
        assert case.get("status") == "OK", (
            f"Workload {wid} failed: status={case.get('status')!r}, error={case.get('error')!r}"
        )
        unprobed = case.get("unprobed") or {}
        lat = unprobed.get("engine_ms_max_rank")
        assert isinstance(lat, (int, float)) and math.isfinite(lat) and lat > 0.0, (
            f"Workload {wid} invalid unprobed engine_ms_max_rank: {lat!r}"
        )
        if spec.supports_module_probe and wid in probe_ids:
            probed = case.get("probed")
            assert isinstance(probed, dict), f"Workload {wid} missing probed payload"
            p_lat = probed.get("engine_ms_max_rank")
            assert isinstance(p_lat, (int, float)) and math.isfinite(p_lat) and p_lat > 0.0, (
                f"Workload {wid} invalid probed engine_ms_max_rank: {p_lat!r}"
            )
            breakdown = (probed.get("probe") or {}).get("module_breakdown_ms")
            assert isinstance(breakdown, dict) and len(breakdown) > 0, (
                f"Workload {wid} produced empty module_breakdown_ms"
            )
            for b_key, b_val in breakdown.items():
                assert b_key in valid_buckets, (
                    f"Workload {wid} emitted unknown module bucket {b_key!r}"
                )
                assert isinstance(b_val, (int, float)) and math.isfinite(b_val) and b_val >= 0.0, (
                    f"Workload {wid} bucket {b_key!r} has invalid timing {b_val!r}"
                )


def select_workloads(
    workload_ids: Optional[list[str]],
    spec: Optional[ModelSpec] = None,
) -> list[dict[str, Any]]:
    """Return Pareto workloads filtered by explicit IDs and model constraints."""
    candidates = list(DEFAULT_PARETO_WORKLOADS)
    if workload_ids:
        wanted = set(workload_ids)
        candidates = [w for w in candidates if w["id"] in wanted]
    if spec is not None:
        filtered: list[dict[str, Any]] = []
        for w in candidates:
            if int(w["batch_size"]) > spec.max_batch_size:
                continue
            step_tokens = int(w["ctx_len"]) + (int(w["batch_size"]) if w["kind"] == "mixed" else 0)
            if not spec.enable_chunked_prefill and w["kind"] in ("chunked", "mixed"):
                continue
            if step_tokens > spec.max_num_tokens:
                continue
            filtered.append(w)
        candidates = filtered
    if not candidates:
        raise ValueError(f"No matching workloads for filter: {sorted(workload_ids or [])}")
    return candidates


def _build_sparse_attention_config(kind: Optional[str]) -> Any:
    if kind is None:
        return None
    if kind == "csa2":
        return {"algorithm": "csa2", "enable_heuristic_topk": True}
    if kind == "dsa_fp8":
        from tensorrt_llm.llmapi import DeepSeekSparseAttentionConfig

        return DeepSeekSparseAttentionConfig(indexer_k_dtype="fp8")
    raise ValueError(f"Unknown sparse_attention_kind: {kind}")


def _build_llm_args_kwargs(
    spec: ModelSpec,
    *,
    model_path: Path,
    tp_size: int,
    ep_size: int,
    cuda_graph_batch_sizes: list[int],
    kv_max_tokens: int,
) -> dict[str, Any]:
    kv_cfg: dict[str, Any] = {
        "enable_block_reuse": False,
        "dtype": spec.kv_cache_dtype,
        "tokens_per_block": spec.tokens_per_block,
        "max_tokens": kv_max_tokens,
    }
    for k, v in spec.extra_kv_cfg:
        kv_cfg[k] = v

    llm_args_kwargs: dict[str, Any] = {
        "model": str(model_path),
        "trust_remote_code": True,
        "tensor_parallel_size": tp_size,
        "moe_expert_parallel_size": ep_size,
        "max_batch_size": spec.max_batch_size,
        "max_num_tokens": spec.max_num_tokens,
        "max_seq_len": spec.max_seq_len,
        "enable_chunked_prefill": spec.enable_chunked_prefill,
        "kv_cache_config": kv_cfg,
        "cuda_graph_config": {"batch_sizes": cuda_graph_batch_sizes}
        if spec.enable_cuda_graph
        else None,
    }
    if spec.sparse_attention_kind is not None:
        llm_args_kwargs["sparse_attention_config"] = _build_sparse_attention_config(
            spec.sparse_attention_kind
        )
    return llm_args_kwargs


def _deterministic_prompt(seed_idx: int, length: int, vocab_size: int) -> list[int]:
    """Generate a deterministic, non-trivial prompt token sequence."""
    limit = max(100, min(vocab_size - 1, 50_000))
    base = 1000 + (seed_idx * 997) % limit
    return [((base + i * 31) % limit) + 1 for i in range(length)]


class _DualPassModuleProbe:
    """Zero-sync CUDA-event forward-hook probe across decoder layers."""

    def __init__(self, model: Any) -> None:
        self._layers = self._discover_layers(model)
        self._handles: list[Any] = []
        self._events: list[tuple[str, Any, Any]] = []

    @property
    def available(self) -> bool:
        return len(self._layers) > 0

    @staticmethod
    def _discover_layers(model: Any) -> list[Any]:
        for attr_path in (
            ("model", "layers"),
            ("layers",),
            ("language_model", "model", "layers"),
        ):
            obj = model
            for attr in attr_path:
                obj = getattr(obj, attr, None)
                if obj is None:
                    break
            if obj is not None and hasattr(obj, "__len__") and len(obj) > 0:
                return list(obj)
        return []

    @contextlib.contextmanager
    def capture(self):
        import torch

        self._events.clear()
        self._handles.clear()
        try:
            for layer in self._layers:
                for child_name, child in layer.named_children():
                    bucket = classify_submodule_bucket(child_name, type(child).__name__)

                    def _pre(_mod, _inp, _b=bucket):
                        ev = torch.cuda.Event(enable_timing=True)
                        ev.record()
                        self._events.append((_b, ev, None))

                    def _post(_mod, _inp, _out, _b=bucket):
                        ev = torch.cuda.Event(enable_timing=True)
                        ev.record()
                        for idx in range(len(self._events) - 1, -1, -1):
                            if self._events[idx][0] == _b and self._events[idx][2] is None:
                                self._events[idx] = (_b, self._events[idx][1], ev)
                                break

                    self._handles.append(child.register_forward_pre_hook(_pre))
                    self._handles.append(child.register_forward_hook(_post))
            yield self
        finally:
            for h in self._handles:
                h.remove()
            self._handles.clear()

    def summarize_ms(self, n_iters: int) -> dict[str, float]:
        import torch

        torch.cuda.synchronize()
        acc: dict[str, float] = {}
        denom = max(1, int(n_iters))
        for bucket, ev_s, ev_e in self._events:
            if ev_s is not None and ev_e is not None:
                acc[bucket] = acc.get(bucket, 0.0) + float(ev_s.elapsed_time(ev_e)) / denom
        return aggregate_module_breakdown_ms(acc)


@contextlib.contextmanager
def _allocate_workload_batch(
    *,
    workload: dict[str, Any],
    model_engine: Any,
    resource_manager: Any,
    kv_cache_manager: Any,
    vocab_size: int,
    req_id_base: int,
):
    """Allocate a workload batch through the KV cache manager dummy-request path.

    Supports both KV cache manager V1 and V2, including past KV history and
    recurrent-state allocation for decode, prefill, chunked, and mixed batches.
    """
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
    from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests

    runner: Any = model_engine._runner
    factory = runner._dummy_requests
    config = factory._config
    draft_kv = None
    if config.spec_config is not None:
        from tensorrt_llm._torch.speculative import get_draft_request_manager

        draft_kv = get_draft_request_manager(config.spec_config, resource_manager)

    kind = workload["kind"]
    ctx_specs: list[tuple[int, int, int]] = []  # (past_kv, chunk, total)
    gen_kv_lens: list[int] = []
    if kind == "decode":
        gen_kv_lens = [int(workload["kv_len"])] * int(workload["batch_size"])
    elif kind in ("prefill", "chunked"):
        past_kv = int(workload["kv_len"])
        chunk = int(workload["ctx_len"])
        ctx_specs = [(past_kv, chunk, past_kv + chunk)]
    else:
        ctx_specs = [(0, int(workload["ctx_len"]), int(workload["ctx_len"]))]
        gen_kv_lens = [int(workload["kv_len"])] * int(workload["batch_size"])

    ctx_requests: list[Any] = []
    gen_requests: list[Any] = []
    next_id = req_id_base

    try:
        if ctx_specs:
            ctx_ids = list(range(next_id, next_id + len(ctx_specs)))
            next_id += len(ctx_specs)
            allocated_ctx = kv_cache_manager.add_dummy_requests(
                ctx_ids,
                token_nums=[total for _, _, total in ctx_specs],
                is_gen=False,
                max_num_draft_tokens=0,
                kv_reserve_draft_tokens=config.max_draft_loop_tokens,
                use_mrope=config.use_mrope,
                max_beam_width=config.max_beam_width,
                draft_kv_cache_manager=draft_kv,
                **factory._dummy_request_kwargs(resource_manager, len(ctx_specs)),
            )
            if allocated_ctx is None:
                raise RuntimeError(f"KV cache allocation failed for context {workload['id']}")
            ctx_requests = allocated_ctx
            for idx, (req, (past_kv, chunk, total)) in enumerate(zip(ctx_requests, ctx_specs)):
                req.state = LlmRequestState.CONTEXT_INIT
                req.context_current_position = past_kv
                req.context_chunk_size = chunk
                req.cached_tokens = past_kv
                req.py_batch_idx = None
                toks = _deterministic_prompt(idx, total, vocab_size)
                req.get_tokens_range = lambda beam, b, e, _t=toks: _t[b:e]
                req.get_tokens = lambda beam=0, _t=toks: _t

        if gen_kv_lens:
            gen_ids = list(range(next_id, next_id + len(gen_kv_lens)))
            next_id += len(gen_kv_lens)
            allocated_gen = kv_cache_manager.add_dummy_requests(
                gen_ids,
                token_nums=[kv + 1 for kv in gen_kv_lens],
                is_gen=True,
                max_num_draft_tokens=0,
                kv_reserve_draft_tokens=config.max_draft_loop_tokens,
                use_mrope=config.use_mrope,
                max_beam_width=config.max_beam_width,
                draft_kv_cache_manager=draft_kv,
                **factory._dummy_request_kwargs(resource_manager, len(gen_kv_lens)),
            )
            if allocated_gen is None:
                raise RuntimeError(f"KV cache allocation failed for decode {workload['id']}")
            gen_requests = allocated_gen
            limit = max(100, min(vocab_size - 1, 50_000))
            for idx, req in enumerate(gen_requests):
                tok = 1000 + (idx * 997) % limit
                req.get_last_tokens = lambda beam=0, _tok=tok: _tok
                req.py_draft_tokens = []

        batch = ScheduledRequests()
        for req in ctx_requests:
            batch.append_context_request(req)
        batch.generation_requests = gen_requests

        total_bs = len(ctx_requests) + len(gen_requests)
        batch = factory.finish_cuda_graph_warmup_request(
            batch, resource_manager, total_bs, draft_len=0
        )
    except BaseException:
        for req in (ctx_requests or []) + (gen_requests or []):
            kv_cache_manager.free_resources(req)
            if draft_kv is not None:
                draft_kv.free_resources(req)
        raise

    if batch is None:
        raise RuntimeError(f"finish_cuda_graph_warmup_request failed for {workload['id']}")

    with factory.release_batch_context(batch, resource_manager) as managed_batch:
        yield managed_batch


def run_pareto_sweep(
    *,
    model_key: str,
    model_path: Optional[str],
    layer_window_str: str,
    tp_size: Optional[int],
    ep_size: Optional[int],
    workload_ids: Optional[list[str]],
    warmup_iters: int,
    measure_iters: int,
    kv_max_tokens: Optional[int],
    autotuner_cache_path: Optional[str],
    output_json: Path,
) -> dict[str, Any]:
    """Execute one single-engine multi-workload Pareto sweep and write JSON on rank 0."""
    t_start = time.perf_counter()
    os.environ.setdefault("TRTLLM_SKIP_KV_CACHE_ESTIMATION", "1")
    if autotuner_cache_path:
        os.environ["TLLM_AUTOTUNER_CACHE_PATH"] = autotuner_cache_path

    import torch
    from mpi4py import MPI

    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
    from tensorrt_llm._torch.pyexecutor.py_executor_creator import create_py_executor
    from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
    from tensorrt_llm._utils import local_mpi_rank, mpi_rank, mpi_world_size
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
    from tensorrt_llm.tools.layer_wise_benchmarks.engine_runner import cache_regions, fill_random_
    from tensorrt_llm.tools.layer_wise_benchmarks.runner import Runner

    t_import = time.perf_counter()
    spec = MODEL_SPECS[model_key]
    resolved_path = resolve_model_path(spec, model_path)
    actual_total_layers = detect_total_layers(resolved_path, spec.total_layers)
    win_start, win_end = parse_layer_window(layer_window_str, actual_total_layers)
    num_layers = win_end - win_start
    workloads = select_workloads(workload_ids, spec)

    rank = mpi_rank()
    world_size = mpi_world_size()
    torch.cuda.set_device(local_mpi_rank())

    eff_tp = tp_size if tp_size is not None else min(spec.default_tp, world_size)
    eff_ep = ep_size if ep_size is not None else min(spec.default_ep, world_size)
    cg_batches = pareto_cuda_graph_batch_sizes(workloads, spec.max_batch_size)
    eff_kv_tokens = kv_max_tokens or spec.default_kv_max_tokens

    llm_args_kwargs = _build_llm_args_kwargs(
        spec,
        model_path=resolved_path,
        tp_size=eff_tp,
        ep_size=eff_ep,
        cuda_graph_batch_sizes=cg_batches,
        kv_max_tokens=eff_kv_tokens,
    )
    sig = inspect.signature(TorchLlmArgs)
    if "modeling_v2" in sig.parameters:
        llm_args_kwargs["modeling_v2"] = spec.modeling_v2
    if spec.disable_overlap_scheduler and "disable_overlap_scheduler" in sig.parameters:
        llm_args_kwargs["disable_overlap_scheduler"] = True
    if spec.checkpoint_format is not None and "checkpoint_format" in sig.parameters:
        llm_args_kwargs["checkpoint_format"] = spec.checkpoint_format
    for k, v in spec.extra_llm_kwargs:
        if k in sig.parameters:
            llm_args_kwargs[k] = v

    t_exec0 = time.perf_counter()
    trunc_num_layers = num_layers if num_layers < actual_total_layers else None
    executor = None
    try:
        with Runner.truncate_layers_ctx(str(resolved_path), trunc_num_layers):
            llm_args = TorchLlmArgs(**llm_args_kwargs)
            executor = create_py_executor(
                llm_args, checkpoint_dir=str(resolved_path), start_worker=False
            )
        if not isinstance(executor, PyExecutor):
            raise TypeError(
                f"{resolved_path} builds a {type(executor).__name__}; "
                "the Pareto runner requires a PyExecutor generation engine"
            )
        t_exec1 = time.perf_counter()

        assert executor.model_engine is not None and executor.resource_manager is not None
        model_engine = executor.model_engine
        resource_manager = executor.resource_manager
        kv_mgr = resource_manager.get_resource_manager(ResourceManagerType.KV_CACHE_MANAGER)
        assert kv_mgr is not None and model_engine.model is not None

        regions = cache_regions(kv_mgr)
        fill_random_(regions, seed=42)
        torch.cuda.synchronize()

        model = model_engine.model
        model_class = type(model).__name__
        pretrained_cfg = model.model_config.pretrained_config
        text_cfg = getattr(pretrained_cfg, "text_config", None) or pretrained_cfg
        vocab_size = int(getattr(text_cfg, "vocab_size", 128_000))

        probe = _DualPassModuleProbe(model)
        if spec.supports_module_probe and not probe.available:
            raise RuntimeError(
                f"Module probe expected decoder layers on {spec.name} ({model_class}), "
                "but none were discovered"
            )

        gpu_mem_alloc_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)

        t_sweep0 = time.perf_counter()
        cases_out: list[dict[str, Any]] = []
        req_id_base = 1

        for w in workloads:
            local_err: Optional[str] = None
            batch_cm: Any = None
            scheduled: Any = None
            try:
                batch_cm = _allocate_workload_batch(
                    workload=w,
                    model_engine=model_engine,
                    resource_manager=resource_manager,
                    kv_cache_manager=kv_mgr,
                    vocab_size=vocab_size,
                    req_id_base=req_id_base,
                )
                scheduled = batch_cm.__enter__()
                req_id_base += max(1, int(w["batch_size"])) + 2
                fill_random_(regions, seed=42)
            except Exception as exc:  # noqa: BLE001
                local_err = str(exc)

            # Synchronize allocation outcome across all ranks before entering collectives.
            all_errs = MPI.COMM_WORLD.allgather(local_err)
            if any(e is not None for e in all_errs):
                if scheduled is not None and batch_cm is not None:
                    batch_cm.__exit__(None, None, None)
                err_msg = next(e for e in all_errs if e is not None)
                cases_out.append(
                    {
                        "id": w["id"],
                        "kind": w["kind"],
                        "region": w["region"],
                        "status": "ERROR",
                        "error": err_msg,
                    }
                )
                continue

            try:
                # Pass 1: unprobed timing (CUDA graph replay for decode, eager for context/mixed).
                for _ in range(warmup_iters):
                    model_engine.forward(scheduled, resource_manager)
                torch.cuda.synchronize()
                MPI.COMM_WORLD.Barrier()

                step_times_ms: list[float] = []
                for _ in range(measure_iters):
                    ev_s = torch.cuda.Event(enable_timing=True)
                    ev_e = torch.cuda.Event(enable_timing=True)
                    ev_s.record()
                    model_engine.forward(scheduled, resource_manager)
                    ev_e.record()
                    torch.cuda.synchronize()
                    step_times_ms.append(float(ev_s.elapsed_time(ev_e)))

                med_local = statistics.median(step_times_ms)
                p90_idx = min(len(step_times_ms) - 1, int(0.9 * len(step_times_ms)))
                p90_local = sorted(step_times_ms)[p90_idx]
                jitter = (
                    (max(step_times_ms) - min(step_times_ms)) / med_local * 100.0
                    if med_local > 0
                    else 0.0
                )
                max_rank_ms = float(MPI.COMM_WORLD.allreduce(med_local, op=MPI.MAX))

                probed_payload = None
                if w["probe"] and spec.supports_module_probe:
                    probe_iters = max(2, min(5, measure_iters))
                    with probe.capture():
                        ev_ps = torch.cuda.Event(enable_timing=True)
                        ev_pe = torch.cuda.Event(enable_timing=True)
                        ev_ps.record()
                        for _ in range(probe_iters):
                            model_engine.forward(scheduled, resource_manager)
                        ev_pe.record()
                        torch.cuda.synchronize()
                    probed_ms = float(ev_ps.elapsed_time(ev_pe)) / probe_iters
                    probed_max_rank = float(MPI.COMM_WORLD.allreduce(probed_ms, op=MPI.MAX))
                    probed_payload = {
                        "engine_ms_max_rank": round(probed_max_rank, 3),
                        "model_ms_max_rank": round(probed_max_rank, 3),
                        "probe": {"module_breakdown_ms": probe.summarize_ms(probe_iters)},
                    }

                proxy = compute_proxy_metrics(w, max_rank_ms, world_size)
                active_kv = int(w["batch_size"]) * int(w["kv_len"]) + int(w["ctx_len"])
                step_tokens = int(w["ctx_len"]) + (
                    int(w["batch_size"]) if w["kind"] in ("decode", "mixed") else 0
                )
                cases_out.append(
                    {
                        "id": w["id"],
                        "kind": w["kind"],
                        "region": w["region"],
                        "status": "OK",
                        "batch_size": int(w["batch_size"]),
                        "kv_len": int(w["kv_len"]),
                        "active_kv_tokens": active_kv,
                        "step_tokens": step_tokens,
                        "unprobed": {
                            "engine_ms_max_rank": round(max_rank_ms, 3),
                            "model_ms_max_rank": round(max_rank_ms, 3),
                            "p90_ms_rank0": round(p90_local, 3),
                            "jitter_pct": round(jitter, 2),
                        },
                        "probed": probed_payload,
                        "proxy_tps_per_user": proxy["proxy_tps_per_user"],
                        "proxy_tps_per_gpu": proxy["proxy_tps_per_gpu"],
                        "proxy_ctx_tok_per_s_per_gpu": proxy["proxy_ctx_tok_s_per_gpu"],
                    }
                )
            finally:
                if batch_cm is not None:
                    batch_cm.__exit__(None, None, None)

        t_sweep1 = time.perf_counter()
        result = {
            "model_key": spec.key,
            "model_name": spec.name,
            "model_class": model_class,
            "world_size": world_size,
            "tp_size": eff_tp,
            "ep_size": eff_ep,
            "layer_window": [win_start, win_end],
            "num_layers": num_layers,
            "total_layers": actual_total_layers,
            "probe_available": probe.available,
            "probe_expected": spec.supports_module_probe,
            "kv_blocks": getattr(kv_mgr, "blocks_in_primary_pool", None),
            "kv_max_tokens_cfg": eff_kv_tokens,
            "gpu_mem_alloc_gb": gpu_mem_alloc_gb,
            "timing_s": {
                "import_s": round(t_import - t_start, 2),
                "create_executor_s": round(t_exec1 - t_exec0, 2),
                "sweep_all_cases_s": round(t_sweep1 - t_sweep0, 2),
                "total_wall_s": round(t_sweep1 - t_start, 2),
            },
            "cases": cases_out,
        }
        if rank == 0:
            output_json.parent.mkdir(parents=True, exist_ok=True)
            output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
        MPI.COMM_WORLD.Barrier()
        return result
    finally:
        if executor is not None:
            executor.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run single-engine LWB Pareto and module-probe sweep."
    )
    parser.add_argument("--model", required=True, choices=sorted(MODEL_SPECS.keys()))
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--layer-window", default="full", help="Layer range '0:N' or 'full'.")
    parser.add_argument("--tp", type=int, default=None)
    parser.add_argument("--ep", type=int, default=None)
    parser.add_argument("--workloads", nargs="*", default=None)
    parser.add_argument("--warmup-iters", type=int, default=5)
    parser.add_argument("--measure-iters", type=int, default=15)
    parser.add_argument("--kv-max-tokens", type=int, default=None)
    parser.add_argument("--autotuner-cache", default=None)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    run_pareto_sweep(
        model_key=args.model,
        model_path=args.model_path,
        layer_window_str=args.layer_window,
        tp_size=args.tp,
        ep_size=args.ep,
        workload_ids=args.workloads,
        warmup_iters=args.warmup_iters,
        measure_iters=args.measure_iters,
        kv_max_tokens=args.kv_max_tokens,
        autotuner_cache_path=args.autotuner_cache,
        output_json=Path(args.output_json),
    )


if __name__ == "__main__":
    main()
