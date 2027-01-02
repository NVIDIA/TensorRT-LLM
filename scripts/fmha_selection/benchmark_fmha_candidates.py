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

"""Targeted GPU microbenchmark harness for FMHA candidate backends.

Consumes a Schema v2 benchmark plan emitted by
``detect_fmha_changes.py --benchmark-plan-output``, isolates each candidate FMHA
backend via ``FmhaManager(attn, fmha_libs=[lib])``, and measures steady-state CUDA
latency across ``(batch_size, kv_len)`` grids with optional binary-search crossover
refinement.

Output ``benchmark_results.json`` follows the exact Schema v2 ``records[]`` contract
consumed by ``perf_tables.py update`` and ``FmhaPerfTableStore.ingest_benchmark_results()``.
Hardcoded heuristic ``_is_perf_favorable`` gates are bypassed by default via
``bypass_fmha_perf_gates()`` so optimized kernels can be measured across all shapes.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import statistics
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

if __package__:
    from .extract_fmha_catalog import find_repo_root
else:
    from extract_fmha_catalog import find_repo_root


def _git_head_sha(repo_root: Path) -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def detect_gpu_environment() -> dict[str, Any]:
    """Detect local CUDA GPU name and SM version (e.g., 90, 100, 103, 107)."""
    import torch

    if not torch.cuda.is_available():
        return {"cuda_available": False, "gpu_name": None, "sm_version": None}
    props = torch.cuda.get_device_properties(0)
    return {
        "cuda_available": True,
        "gpu_name": props.name,
        "sm_version": props.major * 10 + props.minor,
        "multi_processor_count": props.multi_processor_count,
    }


def _summarize_latencies_us(samples_ms: list[float]) -> dict[str, float]:
    """Compute robust latency summary statistics in microseconds from ms timings."""
    us = sorted(s * 1000.0 for s in samples_ms)
    n = len(us)
    p90_idx = min(n - 1, int(0.9 * (n - 1)))
    return {
        "median_us": round(statistics.median(us), 3),
        "mean_us": round(statistics.fmean(us), 3),
        "min_us": round(us[0], 3),
        "p90_us": round(us[p90_idx], 3),
        "std_us": round(statistics.stdev(us), 3) if n > 1 else 0.0,
        "samples": n,
    }


def _time_callable_cuda(
    fn: Callable[[], None],
    *,
    warmup: int,
    iters: int,
    use_cuda_graph: bool,
) -> tuple[dict[str, float], bool]:
    """Time a CUDA callable using CUDA Events, optionally wrapped in a CUDA Graph."""
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    graphed = False
    run_fn = fn
    graph = None
    if use_cuda_graph:
        try:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                fn()
            torch.cuda.synchronize()
            run_fn = graph.replay
            graphed = True
        except Exception:
            graph = None
            run_fn = fn
            graphed = False

    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        start_events[i].record()
        run_fn()
        end_events[i].record()
    torch.cuda.synchronize()
    samples_ms = [s.elapsed_time(e) for s, e in zip(start_events, end_events)]
    return _summarize_latencies_us(samples_ms), graphed


def _resolve_pool_geometry(
    *,
    batch_size: int,
    kv_seq_len: int,
    seq_len_q: int,
    is_generation: bool,
    tokens_per_block: int,
    pool_max_batch_size: int | None = None,
    pool_max_kv_len: int | None = None,
) -> tuple[int, int, int]:
    """Return ``(pool_max_batch_size, max_seq_len, max_tokens)`` for KV cache allocation.

    Keeping ``pool_max_batch_size`` and ``pool_max_kv_len`` fixed across a sweep stabilizes
    the KV pool page count and attention workspace size so AutoTuner caches populated once
    at ``max_batch_size`` hit across every ``(batch_size, kv_len)`` point.
    """
    eff_max_batch = max(batch_size, int(pool_max_batch_size or batch_size))
    eff_max_kv = max(kv_seq_len, int(pool_max_kv_len or kv_seq_len))
    eff_seq_len_q = max(1, seq_len_q) if is_generation else eff_max_kv
    max_seq_len = eff_max_kv + eff_seq_len_q + tokens_per_block
    blocks_per_req = (max_seq_len + tokens_per_block - 1) // tokens_per_block + 1
    max_tokens = max(blocks_per_req * tokens_per_block * eff_max_batch, tokens_per_block * 16)
    return eff_max_batch, max_seq_len, max_tokens


def _fmha_uses_autotuner(fmha_libs: list[Any] | tuple[Any, ...], lib_name: str) -> bool:
    for fmha in fmha_libs:
        if getattr(type(fmha), "uses_autotuner", False):
            return True
    return lib_name == "cute_dsl_mla"


def _maybe_prewarm_autotuner(
    fmha_libs: list[Any] | tuple[Any, ...],
    lib_name: str,
    run_once: Callable[[], None],
    *,
    prewarm_autotuner: bool,
    autotune_ctx_factory: Callable[[], Any] | None = None,
) -> bool:
    """Run one AutoTuner tuning pass when ``prewarm_autotuner`` is requested for an autotuned lib."""
    if not prewarm_autotuner or not _fmha_uses_autotuner(fmha_libs, lib_name):
        return False
    if autotune_ctx_factory is None:
        from tensorrt_llm._torch.autotuner import autotune

        ctx = autotune(tune_mode=True, quiet=True)
    else:
        ctx = autotune_ctx_factory()
    with ctx:
        run_once()
    return True


def measure_candidate_libraries_gpu(
    sweep: dict[str, Any],
    batch_size: int,
    kv_seq_len: int,
    *,
    bypass_perf_gates: bool = True,
    warmup: int = 10,
    iters: int = 30,
    use_cuda_graph: bool = True,
    pool_max_batch_size: int | None = None,
    pool_max_kv_len: int | None = None,
    prewarm_autotuner: bool = False,
) -> dict[str, dict[str, Any]]:
    """Measure each candidate FMHA library on the local CUDA GPU for one shape."""
    import torch

    import tensorrt_llm

    try:
        from tensorrt_llm._torch.attention.backends.fmha import bypass_fmha_perf_gates
    except ImportError:

        def bypass_fmha_perf_gates(_enabled: bool = True):
            return contextlib.nullcontext()

    from tensorrt_llm._torch.attention.backends.interface import (
        AttentionInputType,
        AttentionRuntimeFeatures,
        MLAParams,
        PositionalEmbeddingParams,
        RopeParams,
    )
    from tensorrt_llm._torch.attention.backends.trtllm import (
        TrtllmAttention,
        TrtllmAttentionMetadata,
    )
    from tensorrt_llm._torch.metadata import KVCacheParams
    from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
    from tensorrt_llm._utils import str_dtype_to_binding, torch_dtype_to_str
    from tensorrt_llm.functional import PositionEmbeddingType
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    phase = sweep["phase"]
    is_mla = bool(sweep.get("is_mla", False))
    num_heads = int(sweep["num_heads"])
    seq_len_q = int(sweep["seq_len_q"])
    has_fp8_kv = bool(sweep.get("has_fp8_kv_cache", False))
    candidate_libs: list[str] = list(sweep["candidate_libs"])

    is_generation = phase == "generation"
    kv_dtype = torch.float8_e4m3fn if has_fp8_kv else torch.bfloat16
    tokens_per_block = int(
        sweep.get("tokens_per_block", 64 if is_mla else 32) or (64 if is_mla else 32)
    )
    q_lora_rank = int(sweep.get("q_lora_rank", 1536))
    kv_lora_rank = int(sweep.get("kv_lora_rank", 512))
    qk_rope_head_dim = int(sweep.get("qk_rope_head_dim", 64))
    qk_nope_head_dim = int(sweep.get("qk_nope_head_dim", 128))
    v_head_dim = int(sweep.get("v_head_dim", 128))
    head_dim = int(sweep.get("head_dim", 128))
    num_kv_heads = (
        (1 if is_generation else num_heads)
        if is_mla
        else int(sweep.get("num_kv_heads", max(1, num_heads // 4)))
    )
    eff_max_batch, max_seq_len, max_tokens = _resolve_pool_geometry(
        batch_size=batch_size,
        kv_seq_len=kv_seq_len,
        seq_len_q=seq_len_q,
        is_generation=is_generation,
        tokens_per_block=tokens_per_block,
        pool_max_batch_size=pool_max_batch_size,
        pool_max_kv_len=pool_max_kv_len,
    )

    cache_type = (
        tensorrt_llm.bindings.internal.batch_manager.CacheType.SELFKONLY
        if is_mla
        else tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF
    )
    kv_head_dim = (kv_lora_rank + qk_rope_head_dim) if is_mla else head_dim
    mapping = Mapping(world_size=1, tp_size=1, rank=0)

    kv_cache_manager = KVCacheManager(
        KvCacheConfig(max_tokens=max_tokens, enable_block_reuse=False),
        cache_type,
        num_layers=1,
        num_kv_heads=1 if is_mla else num_kv_heads,
        head_dim=kv_head_dim,
        tokens_per_block=tokens_per_block,
        max_seq_len=max_seq_len,
        max_batch_size=eff_max_batch,
        mapping=mapping,
        dtype=str_dtype_to_binding(torch_dtype_to_str(kv_dtype)),
    )

    results: dict[str, dict[str, Any]] = {}
    dummy_requests = None
    try:
        token_nums = [kv_seq_len + 1 if is_generation else seq_len_q] * batch_size
        dummy_requests = kv_cache_manager.add_dummy_requests(
            list(range(batch_size)),
            token_nums=token_nums,
            is_gen=is_generation,
            max_num_draft_tokens=(seq_len_q - 1) if (is_generation and seq_len_q > 1) else 0,
        )
        seq_lens = [seq_len_q] * batch_size
        cached_tokens = [kv_seq_len if is_generation else 0] * batch_size
        eff_max_kv = max(kv_seq_len, int(pool_max_kv_len or kv_seq_len))
        metadata = TrtllmAttentionMetadata(
            max_num_requests=eff_max_batch,
            max_num_tokens=max(
                eff_max_batch * seq_len_q, eff_max_batch * eff_max_kv if is_generation else 0
            ),
            kv_cache_manager=kv_cache_manager,
            runtime_features=AttentionRuntimeFeatures(),
            num_contexts=0 if is_generation else batch_size,
            seq_lens=torch.tensor(seq_lens, dtype=torch.int),
            request_ids=list(range(batch_size)),
            prompt_lens=[kv_seq_len if is_generation else seq_len_q] * batch_size,
            kv_cache_params=KVCacheParams(
                use_cache=True,
                num_cached_tokens_per_seq=cached_tokens,
            ),
            mapping=mapping,
        )
        metadata.prepare()
        if is_generation and seq_len_q > 1:
            metadata.update_spec_dec_param(
                batch_size=batch_size,
                is_spec_decoding_enabled=True,
                is_spec_dec_tree=False,
                is_spec_dec_dynamic_tree=False,
                max_draft_len=seq_len_q - 1,
                max_total_draft_tokens=seq_len_q - 1,
            )

        quant_config = QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8.value) if has_fp8_kv else None
        attn_head_dim = (
            (
                kv_lora_rank + qk_rope_head_dim
                if is_generation
                else qk_nope_head_dim + qk_rope_head_dim
            )
            if is_mla
            else head_dim
        )
        attn_kwargs: dict[str, Any] = {
            "layer_idx": 0,
            "num_heads": num_heads,
            "head_dim": attn_head_dim,
            "num_kv_heads": num_kv_heads,
            "quant_config": quant_config,
            "q_scaling": 1.0,
            "use_fmha_libs_env": False,
        }
        if is_mla:
            attn_kwargs["pos_embd_params"] = PositionalEmbeddingParams(
                type=PositionEmbeddingType.yarn,
                rope=RopeParams(
                    dim=qk_rope_head_dim,
                    max_positions=max(163840, max_seq_len + 64),
                    theta=10000.0,
                ),
                is_neox=False,
            )
            attn_kwargs["mla_params"] = MLAParams(
                q_lora_rank=q_lora_rank,
                kv_lora_rank=kv_lora_rank,
                qk_nope_head_dim=qk_nope_head_dim,
                qk_rope_head_dim=qk_rope_head_dim,
                v_head_dim=v_head_dim,
                predicted_tokens_per_seq=seq_len_q if is_generation else 1,
            )
        attn = TrtllmAttention(**attn_kwargs)

        total_tokens = batch_size * seq_len_q
        fwd_kwargs: dict[str, Any] = {
            "attention_input_type": (
                AttentionInputType.generation_only
                if is_generation
                else AttentionInputType.context_only
            ),
        }
        if is_mla and is_generation:
            q = torch.randn(
                total_tokens,
                num_heads * (kv_lora_rank + qk_rope_head_dim),
                dtype=torch.bfloat16,
                device="cuda",
            )
            q_pe = torch.randn(
                total_tokens,
                num_heads,
                qk_rope_head_dim,
                dtype=torch.bfloat16,
                device="cuda",
            )
            latent_cache = torch.randn(
                total_tokens,
                kv_lora_rank + qk_rope_head_dim,
                dtype=torch.bfloat16,
                device="cuda",
            )
            k, v = None, None
            cu_q_seqlens = torch.empty(batch_size + 1, dtype=torch.int32, device="cuda")
            cu_kv_seqlens = torch.empty(batch_size + 1, dtype=torch.int32, device="cuda")
            fmha_scheduler_counter = torch.empty(1, dtype=torch.uint32, device="cuda")
            if has_fp8_kv:
                mla_bmm1_scale = torch.empty(2, dtype=torch.float32, device="cuda")
                mla_bmm2_scale = torch.empty(1, dtype=torch.float32, device="cuda")
                quant_q_buffer = torch.empty(
                    total_tokens,
                    num_heads * (kv_lora_rank + qk_rope_head_dim),
                    dtype=torch.uint8,
                    device="cuda",
                )
            else:
                mla_bmm1_scale = None
                mla_bmm2_scale = None
                quant_q_buffer = None

            attn.mla_rope_generation(
                q,
                q_pe,
                latent_cache,
                metadata,
                cu_q_seqlens,
                cu_kv_seqlens,
                fmha_scheduler_counter,
                mla_bmm1_scale,
                mla_bmm2_scale,
                quant_q_buffer,
            )
            fwd_kwargs.update(
                {
                    "latent_cache": latent_cache,
                    "q_pe": q_pe,
                    "cu_q_seqlens": cu_q_seqlens,
                    "cu_kv_seqlens": cu_kv_seqlens,
                    "fmha_scheduler_counter": fmha_scheduler_counter,
                    "mla_bmm1_scale": mla_bmm1_scale,
                    "mla_bmm2_scale": mla_bmm2_scale,
                    "quant_q_buffer": quant_q_buffer,
                }
            )
        elif is_mla:
            qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
            q = torch.randn(
                total_tokens, num_heads * qk_head_dim, dtype=torch.bfloat16, device="cuda"
            )
            k = torch.randn(
                total_tokens, num_kv_heads * qk_head_dim, dtype=torch.bfloat16, device="cuda"
            )
            v = torch.randn(
                total_tokens, num_kv_heads * v_head_dim, dtype=torch.bfloat16, device="cuda"
            )
            latent_cache = torch.randn(
                total_tokens,
                kv_lora_rank + qk_rope_head_dim,
                dtype=torch.bfloat16,
                device="cuda",
            )
            fwd_kwargs["latent_cache"] = latent_cache
        else:
            q = torch.randn(
                total_tokens,
                (num_heads + 2 * num_kv_heads) * head_dim,
                dtype=torch.bfloat16,
                device="cuda",
            )
            k, v = None, None

        with bypass_fmha_perf_gates(bypass_perf_gates):
            for lib in candidate_libs:
                try:
                    attn._fmha_libs = (lib,)
                    attn._rebuild_fmha_manager()
                    assert attn._fmha_manager is not None
                    if not attn._fmha_manager.fmha_libs:
                        results[lib] = {"status": "unsupported"}
                        continue

                    def _run_once(
                        layer=attn,
                        q_t=q,
                        k_t=k,
                        v_t=v,
                        meta=metadata,
                        fkwargs=fwd_kwargs,
                    ) -> None:
                        layer.forward(q_t, k_t, v_t, meta, **fkwargs)

                    _maybe_prewarm_autotuner(
                        attn._fmha_manager.fmha_libs,
                        lib,
                        _run_once,
                        prewarm_autotuner=prewarm_autotuner,
                    )

                    stats, graphed = _time_callable_cuda(
                        _run_once,
                        warmup=warmup,
                        iters=iters,
                        use_cuda_graph=use_cuda_graph,
                    )
                    results[lib] = {
                        "status": "ok",
                        "cuda_graph": graphed,
                        **stats,
                    }
                except RuntimeError as exc:
                    if "No TRT-LLM attention FMHA library supports this request" in str(exc):
                        results[lib] = {"status": "unsupported"}
                    else:
                        results[lib] = {
                            "status": "error",
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                except Exception as exc:
                    results[lib] = {
                        "status": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
    finally:
        if dummy_requests is not None:
            for req in dummy_requests:
                kv_cache_manager.free_resources(req)
        kv_cache_manager.shutdown()

    return results


def _winner_from_lib_results(lib_results: dict[str, dict[str, Any]]) -> str | None:
    best_lib: str | None = None
    best_us: float | None = None
    for lib, rec in lib_results.items():
        if rec.get("status") != "ok":
            continue
        med = float(rec["median_us"])
        if best_us is None or med < best_us:
            best_us = med
            best_lib = lib
    return best_lib


def run_benchmark_plan(
    plan_bundle: dict[str, Any],
    *,
    repo_root: Path,
    measure_fn: Callable[[dict[str, Any], int, int], dict[str, dict[str, Any]]] | None = None,
    gpu_env: dict[str, Any] | None = None,
    allow_sm_mismatch: bool = False,
    refine_crossovers: bool = True,
    max_refine_steps: int = 4,
    warmup: int = 10,
    iters: int = 30,
    use_cuda_graph: bool = True,
    use_autotuner: bool = True,
    bypass_perf_gates_override: bool | None = None,
) -> dict[str, Any]:
    """Execute all per-SM benchmark plans and return Schema v2 benchmark results."""
    env = gpu_env if gpu_env is not None else detect_gpu_environment()
    current_sm = env.get("sm_version")
    plans = plan_bundle.get("plans", [])
    records: list[dict[str, Any]] = []
    skipped_plans: list[dict[str, Any]] = []

    for plan in plans:
        raw_sms = plan.get("sm_versions")
        if raw_sms:
            target_sms = [int(s) for s in raw_sms]
        elif plan.get("sm_version") is not None:
            target_sms = [int(plan["sm_version"])]
        else:
            target_sms = []

        bypass = (
            bypass_perf_gates_override
            if bypass_perf_gates_override is not None
            else bool(plan.get("bypass_perf_gates", True))
        )
        if (
            target_sms
            and current_sm is not None
            and current_sm not in target_sms
            and not allow_sm_mismatch
        ):
            skipped_plans.append(
                {
                    "status": "skipped_sm_mismatch",
                    "expected_sm_versions": target_sms,
                    "actual_sm_version": current_sm,
                    "changed_backends": plan.get("changed_backends", []),
                }
            )
            continue

        def _measure(
            sweep_cfg: dict[str, Any],
            batch_size: int,
            kv_seq_len: int,
            *,
            _bypass: bool = bypass,
            pool_max_batch_size: int | None = None,
            pool_max_kv_len: int | None = None,
            prewarm_autotuner: bool = False,
        ) -> dict[str, dict[str, Any]]:
            if measure_fn is not None:
                return measure_fn(sweep_cfg, batch_size, kv_seq_len)
            return measure_candidate_libraries_gpu(
                sweep_cfg,
                batch_size,
                kv_seq_len,
                bypass_perf_gates=_bypass,
                warmup=warmup,
                iters=iters,
                use_cuda_graph=use_cuda_graph,
                pool_max_batch_size=pool_max_batch_size,
                pool_max_kv_len=pool_max_kv_len,
                prewarm_autotuner=prewarm_autotuner,
            )

        for sweep in plan.get("sweeps", []):
            raw_kv_lens = sweep.get("kv_lens") or sweep.get("kv_seq_lens") or [4096]
            kv_lens = sorted({int(v) for v in raw_kv_lens})
            batch_sizes = sorted({int(v) for v in (sweep.get("batch_sizes") or [1, 8, 32, 64])})
            max_batch_size = max(batch_sizes)
            max_kv_len = max(kv_lens)
            autotuner_prewarmed = False
            measurements_by_kv: dict[int, dict[int, dict[str, dict[str, Any]]]] = {}

            for kv_len in kv_lens:
                per_batch: dict[int, dict[str, dict[str, Any]]] = {}
                # Measure max_batch_size first on the initial KV length so any AutoTuner
                # backend populates all power-of-2 batch buckets in one pass and hits cache
                # on every subsequent (B, KV) point.
                ordered_batches = (
                    list(reversed(batch_sizes))
                    if (use_autotuner and not autotuner_prewarmed)
                    else batch_sizes
                )
                for b in ordered_batches:
                    should_prewarm = (
                        use_autotuner and not autotuner_prewarmed and b == max_batch_size
                    )
                    per_batch[b] = _measure(
                        sweep,
                        b,
                        kv_len,
                        pool_max_batch_size=max_batch_size,
                        pool_max_kv_len=max_kv_len,
                        prewarm_autotuner=should_prewarm,
                    )
                    if should_prewarm:
                        autotuner_prewarmed = True

                # Binary-search refinement around adjacent winner crossovers when >=2 candidates run.
                if (
                    refine_crossovers
                    and max_refine_steps > 0
                    and len(sweep.get("candidate_libs", [])) > 1
                ):
                    for _ in range(max_refine_steps):
                        sorted_bs = sorted(per_batch.keys())
                        new_points: list[int] = []
                        for b_lo, b_hi in zip(sorted_bs, sorted_bs[1:]):
                            if b_hi - b_lo <= 1:
                                continue
                            w_lo = _winner_from_lib_results(per_batch[b_lo])
                            w_hi = _winner_from_lib_results(per_batch[b_hi])
                            if w_lo != w_hi and w_lo is not None and w_hi is not None:
                                mid = (b_lo + b_hi) // 2
                                if mid not in per_batch:
                                    new_points.append(mid)
                        if not new_points:
                            break
                        for mid in new_points:
                            per_batch[mid] = _measure(
                                sweep,
                                mid,
                                kv_len,
                                pool_max_batch_size=max_batch_size,
                                pool_max_kv_len=max_kv_len,
                                prewarm_autotuner=False,
                            )

                measurements_by_kv[kv_len] = per_batch

            rec_sm = int(
                current_sm
                if current_sm is not None
                else (sweep.get("sm_version") or (target_sms[0] if target_sms else 0))
            )
            phase = str(sweep["phase"]).strip().lower()
            num_heads = int(sweep["num_heads"])
            head_dim = int(sweep.get("head_dim", 128))
            is_mla = bool(sweep.get("is_mla", False))
            q_dtype = str(sweep.get("q_dtype", "bfloat16"))
            output_dtype = str(sweep.get("output_dtype", q_dtype))
            tokens_per_block = int(sweep.get("tokens_per_block", 64 if is_mla else 32))
            num_kv_heads = int(
                sweep.get("num_kv_heads", 1 if (is_mla and phase == "generation") else num_heads)
            )
            v_head_dim = int(sweep.get("v_head_dim", head_dim))
            seq_len_q = 0 if phase == "context" else int(sweep.get("seq_len_q", 1))

            for kv_len in sorted(measurements_by_kv.keys()):
                for b in sorted(measurements_by_kv[kv_len].keys()):
                    lib_res = measurements_by_kv[kv_len][b]
                    candidates_payload: dict[str, dict[str, Any]] = {}
                    for lib_name, stats in lib_res.items():
                        supported = (
                            stats.get("status") == "ok" and stats.get("median_us") is not None
                        )
                        entry: dict[str, Any] = {"supported": supported}
                        if supported:
                            entry["median_us"] = float(stats["median_us"])
                            if "mean_us" in stats:
                                entry["mean_us"] = float(stats["mean_us"])
                            if "min_us" in stats:
                                entry["min_us"] = float(stats["min_us"])
                            if "p90_us" in stats:
                                entry["p90_us"] = float(stats["p90_us"])
                            if "std_us" in stats:
                                entry["std_us"] = float(stats["std_us"])
                            if "samples" in stats:
                                entry["samples"] = int(stats["samples"])
                        else:
                            entry["reason"] = str(
                                stats.get("reason", stats.get("status", "unsupported"))
                            )
                        candidates_payload[lib_name] = entry

                    records.append(
                        {
                            "sm_version": rec_sm,
                            "is_mla": is_mla,
                            "num_heads": num_heads,
                            "num_kv_heads": num_kv_heads,
                            "head_dim": head_dim,
                            "v_head_dim": v_head_dim,
                            "has_fp8_kv_cache": bool(sweep.get("has_fp8_kv_cache", False)),
                            "has_fp4_kv_cache": bool(sweep.get("has_fp4_kv_cache", False)),
                            "q_dtype": q_dtype,
                            "output_dtype": output_dtype,
                            "tokens_per_block": tokens_per_block,
                            "sparse_algorithm": str(sweep.get("sparse_algorithm", "")),
                            "phase": phase,
                            "seq_len_q": seq_len_q,
                            "sliding_window": int(sweep.get("sliding_window", 0)),
                            "has_sinks": bool(sweep.get("has_sinks", False)),
                            "is_cross": bool(sweep.get("is_cross", False)),
                            "is_chunked_prefill": bool(sweep.get("is_chunked_prefill", False)),
                            "kv_replicas": int(sweep.get("kv_replicas", 1)),
                            "batch_size": b,
                            "kv_len": kv_len,
                            "winner": _winner_from_lib_results(lib_res),
                            "candidates": candidates_payload,
                        }
                    )

    return {
        "schema_version": 2,
        "metadata": {
            "git_commit": _git_head_sha(repo_root),
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "sm_version": current_sm,
            "gpu_name": env.get("gpu_name"),
            "multi_processor_count": env.get("multi_processor_count"),
        },
        "skipped_plans": skipped_plans,
        "records": records,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run targeted GPU microbenchmarks for candidate FMHA libraries."
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument(
        "--plan",
        type=Path,
        required=True,
        help="Path to benchmark_plan.json produced by detect_fmha_changes.py.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Path to write structured benchmark_results.json.",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument("--no-autotuner", action="store_true")
    parser.add_argument("--no-bypass-perf-gates", action="store_true")
    parser.add_argument("--no-refine-crossovers", action="store_true")
    parser.add_argument("--max-refine-steps", type=int, default=4)
    parser.add_argument(
        "--allow-sm-mismatch",
        action="store_true",
        help="Run even if the current GPU SM version does not match plan.sm_versions.",
    )
    args = parser.parse_args(argv)

    repo_root = find_repo_root(args.repo_root)
    plan_bundle = json.loads(args.plan.read_text(encoding="utf-8"))
    gpu_env = detect_gpu_environment()
    if not gpu_env["cuda_available"]:
        print(
            "[ERROR] No CUDA GPU detected on this host. Run on a Slurm GPU node.", file=sys.stderr
        )
        return 1

    output = run_benchmark_plan(
        plan_bundle,
        repo_root=repo_root,
        gpu_env=gpu_env,
        allow_sm_mismatch=args.allow_sm_mismatch,
        refine_crossovers=not args.no_refine_crossovers,
        max_refine_steps=args.max_refine_steps,
        warmup=args.warmup,
        iters=args.iters,
        use_cuda_graph=not args.no_cuda_graph,
        use_autotuner=not args.no_autotuner,
        bypass_perf_gates_override=False if args.no_bypass_perf_gates else None,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Wrote FMHA GPU benchmark results to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
