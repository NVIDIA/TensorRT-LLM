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
"""Two-node GB300 (2 x 4 GPUs) Mistral 5 Flash disaggregated serving accuracy suite.

Covers Python NIXL disaggregated serving (``modeling_v2="require"``,
``cache_transceiver_config={"backend": "NIXL", "transceiver_runtime": "PYTHON"}``) across:

- Symmetric TEP4 CTX -> TEP4 GEN with BF16 KV cache (``kv_cache_config.dtype="auto"``)
- Symmetric TEP4 CTX -> TEP4 GEN with 528-B FP8 KV cache (``kv_cache_config.dtype="fp8"``)
- Asymmetric TEP4 CTX -> DEP4 GEN with 528-B FP8 KV cache (live 4->1 GDP 7-section conv &
  40-head SSM gather + 1-sender replicated 528-B FP8 KV & 132-B DSA indexer fan-out)
- Symmetric TEP4 CTX -> TEP4 GEN and asymmetric TEP4 CTX -> DEP4 GEN with 528-B FP8 KV cache
  and MTP depth=3 speculative decoding
- Optional multimodal image P->D verification (``--include-mm`` or
  ``MISTRAL_5_FLASH_DISAGG_INCLUDE_MM=1``)

Also exposes reusable YAML/CLI builders (``build_worker_config``,
``build_disagg_proxy_config``, ``write_disagg_launch_bundle``, and ``main``) so the exact
same configs and verification checks can be launched directly on an ``nsc-lhr`` 2-node GB300
Slurm lease.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shlex
import socket
import struct
import time
import zlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
import yaml

try:
    import openai
    import requests
    import test_common.magic_import  # noqa: F401
    from mpi4py import MPI
    from test_common import cluster_env
    from test_common.http_utils import wait_for_endpoint_down, wait_for_endpoint_ready

    __extra_import_path__ = ["~/tests/unittest/llmapi/apps"]
    from openai_server import RemoteDisaggOpenAIServer, RemoteOpenAIServer

    from defs.accuracy.accuracy_core import GSM8K
    from defs.accuracy.modeling_v2._extra_checks import sparse_topk_exceeded
    from defs.accuracy.test_disaggregated_serving import (
        DuckLLM,
        MyThreadPoolExecutor,
        Result,
        run_accuracy_test,
    )
    from defs.conftest import llm_models_root
    from tensorrt_llm._torch.modeling_v2 import MODELING_V2_VALIDATE_ENV
    from tensorrt_llm._utils import get_free_port, get_sm_version
    from tensorrt_llm.executor.mpi_session import (
        RemoteMpiCommSessionClient,
        get_mpi_world_size,
        split_mpi_env,
    )
    from tensorrt_llm.executor.utils import LlmLauncherEnvs, create_mpi_comm_session
    from tensorrt_llm.llmapi import CompletionOutput, RequestOutput, SamplingParams
    from tensorrt_llm.llmapi.disagg_utils import ServerRole
    from tensorrt_llm.llmapi.llm_args import LlmArgs
    from tensorrt_llm.llmapi.tokenizer import load_hf_tokenizer

    _SERVING_IMPORTS_ERROR: Exception | None = None
except Exception as _exc:  # pragma: no cover - allows standalone YAML CLI without MPI/bindings
    _SERVING_IMPORTS_ERROR = _exc
    MODELING_V2_VALIDATE_ENV = "TRTLLM_MODELING_V2_VALIDATE"

MODEL_NAME = "mistralai/NemoChonk-Flash-422B-A24B-Preview"
DEFAULT_MODEL_SUBDIR = "NemoChonk-Flash-422B-A24B-Preview"
INDEX_TOPK = 2048
REASONING_PARSER = "mistral_large_4"
DEFAULT_TOKENS_PER_BLOCK = 64

_GREEDY_SMOKE_PROMPTS: tuple[tuple[str, str], ...] = (
    ("Answer with the city name only. The capital of France is", "paris"),
    ("Compute 19 * 23 and give only the number:", "437"),
)
_PASSKEY_FILLER = (
    "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
)
_PASSKEY_VALUE = "71432"


@dataclass(frozen=True)
class DisaggPreset:
    """Declarative 2-node (2 x 4 GB300) disaggregated serving topology preset."""

    name: str
    ctx_enable_attention_dp: bool
    gen_enable_attention_dp: bool
    kv_cache_dtype: str  # "auto" (BF16) or "fp8" (528-B FP8)
    tensor_parallel_size: int = 4
    moe_expert_parallel_size: int = 4
    tokens_per_block: int = DEFAULT_TOKENS_PER_BLOCK
    max_seq_len: int = 32768
    max_num_tokens: int = 32768
    max_batch_size: int = 16
    mtp_layers: int = 0


PRESETS: dict[str, DisaggPreset] = {
    "tep4_to_tep4_bf16": DisaggPreset(
        name="tep4_to_tep4_bf16",
        ctx_enable_attention_dp=False,
        gen_enable_attention_dp=False,
        kv_cache_dtype="auto",
    ),
    "tep4_to_tep4_fp8": DisaggPreset(
        name="tep4_to_tep4_fp8",
        ctx_enable_attention_dp=False,
        gen_enable_attention_dp=False,
        kv_cache_dtype="fp8",
    ),
    "tep4_to_dep4_fp8": DisaggPreset(
        name="tep4_to_dep4_fp8",
        ctx_enable_attention_dp=False,
        gen_enable_attention_dp=True,
        kv_cache_dtype="fp8",
    ),
    "tep4_to_tep4_fp8_mtp": DisaggPreset(
        name="tep4_to_tep4_fp8_mtp",
        ctx_enable_attention_dp=False,
        gen_enable_attention_dp=False,
        kv_cache_dtype="fp8",
        mtp_layers=3,
    ),
    "tep4_to_dep4_fp8_mtp": DisaggPreset(
        name="tep4_to_dep4_fp8_mtp",
        ctx_enable_attention_dp=False,
        gen_enable_attention_dp=True,
        kv_cache_dtype="fp8",
        mtp_layers=3,
    ),
    "tep4_to_tep4_fp8_1m": DisaggPreset(
        name="tep4_to_tep4_fp8_1m",
        ctx_enable_attention_dp=False,
        gen_enable_attention_dp=False,
        kv_cache_dtype="fp8",
        max_seq_len=1_048_576,
        max_num_tokens=32768,
        max_batch_size=8,
    ),
}


@dataclass(frozen=True)
class _RecordedLength:
    prompt: int
    total: int


class _DisaggSparseAdapter:
    """Adapter exposing recorded request lengths to ``_extra_checks.sparse_topk_exceeded``."""

    def __init__(self, lengths: list[_RecordedLength], index_topk: int = INDEX_TOPK) -> None:
        self.options = {"sparse_attention_config": {"index_topk": index_topk}}
        self._lengths = lengths

    def model_config(self) -> dict[str, Any]:
        return {"index_topk": self.options["sparse_attention_config"]["index_topk"]}

    def lengths(self) -> list[_RecordedLength]:
        return list(self._lengths)


def build_worker_config(
    *,
    enable_attention_dp: bool,
    kv_cache_dtype: str = "fp8",
    tensor_parallel_size: int = 4,
    moe_expert_parallel_size: int = 4,
    tokens_per_block: int = DEFAULT_TOKENS_PER_BLOCK,
    max_seq_len: int = 32768,
    max_num_tokens: int = 32768,
    max_batch_size: int = 16,
    free_gpu_memory_fraction: float = 0.80,
    enable_block_reuse: bool = True,
    mamba_periodic_snapshot_interval: int | None = 1024,
    enable_chunked_prefill: bool = True,
    mtp_layers: int = 0,
    perf_metrics_output_dir: str | None = None,
) -> dict[str, Any]:
    """Build a ``trtllm-serve`` extra-LLM-API options dict for a Mistral 5 Flash disagg worker."""
    if kv_cache_dtype not in ("auto", "fp8", "fp8_ds_mla"):
        raise ValueError(
            f"Unsupported kv_cache_dtype {kv_cache_dtype!r}; expected 'auto', 'fp8', or 'fp8_ds_mla'"
        )
    kv_cache_cfg: dict[str, Any] = {
        "dtype": kv_cache_dtype,
        "tokens_per_block": tokens_per_block,
        "enable_block_reuse": enable_block_reuse,
        "free_gpu_memory_fraction": free_gpu_memory_fraction,
    }
    if enable_block_reuse and mamba_periodic_snapshot_interval:
        # Hybrid Mamba/GDP models require an explicit snapshot policy to keep block reuse enabled.
        kv_cache_cfg["mamba_state_config"] = {
            "periodic_snapshot_interval": mamba_periodic_snapshot_interval,
        }
    cfg: dict[str, Any] = {
        "checkpoint_format": "mistral",
        "tensor_parallel_size": tensor_parallel_size,
        "moe_expert_parallel_size": moe_expert_parallel_size,
        "enable_attention_dp": enable_attention_dp,
        "modeling_v2": "require",
        "env_overrides": {MODELING_V2_VALIDATE_ENV: "1"},
        "max_batch_size": max_batch_size,
        "max_num_tokens": max_num_tokens,
        "max_seq_len": max_seq_len,
        "enable_chunked_prefill": enable_chunked_prefill,
        "cuda_graph_config": {
            "max_batch_size": max_batch_size,
            "enable_padding": True,
        },
        "kv_cache_config": kv_cache_cfg,
        "cache_transceiver_config": {
            "backend": "NIXL",
            "transceiver_runtime": "PYTHON",
        },
        "return_perf_metrics": True,
    }
    if mtp_layers > 0:
        # Context and generation must use matching MTP layer counts in Wave 4A.
        cfg["speculative_config"] = {
            "decoding_type": "MTP",
            "num_nextn_predict_layers": mtp_layers,
        }
    if perf_metrics_output_dir is not None:
        cfg["perf_metrics_output_dir"] = perf_metrics_output_dir
    return cfg


def build_disagg_proxy_config(
    *,
    ctx_host: str,
    gen_host: str,
    ctx_port: int = 8001,
    gen_port: int = 8002,
    proxy_host: str | None = None,
    proxy_port: int = 8000,
    perf_metrics_max_requests: int = 4096,
) -> dict[str, Any]:
    """Build a ``trtllm-serve disaggregated`` proxy YAML configuration dict."""
    return {
        "hostname": proxy_host or ctx_host,
        "port": proxy_port,
        "context_servers": {
            "num_instances": 1,
            "urls": [f"{ctx_host}:{ctx_port}"],
        },
        "generation_servers": {
            "num_instances": 1,
            "urls": [f"{gen_host}:{gen_port}"],
        },
        "perf_metrics_max_requests": perf_metrics_max_requests,
    }


def write_disagg_launch_bundle(
    output_dir: Path,
    *,
    preset: DisaggPreset,
    model_path: str,
    ctx_host: str,
    gen_host: str,
    ctx_port: int = 8001,
    gen_port: int = 8002,
    proxy_port: int = 8000,
    free_gpu_memory_fraction: float = 0.80,
) -> dict[str, Path]:
    """Emit ``ctx_config.yaml``, ``gen_config.yaml``, ``disagg_proxy.yaml``, and ``launch.sh``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ctx_metrics = str(output_dir / "ctx_metrics")
    gen_metrics = str(output_dir / "gen_metrics")

    ctx_cfg = build_worker_config(
        enable_attention_dp=preset.ctx_enable_attention_dp,
        kv_cache_dtype=preset.kv_cache_dtype,
        tensor_parallel_size=preset.tensor_parallel_size,
        moe_expert_parallel_size=preset.moe_expert_parallel_size,
        tokens_per_block=preset.tokens_per_block,
        max_seq_len=preset.max_seq_len,
        max_num_tokens=preset.max_num_tokens,
        max_batch_size=preset.max_batch_size,
        free_gpu_memory_fraction=free_gpu_memory_fraction,
        mtp_layers=preset.mtp_layers,
        perf_metrics_output_dir=ctx_metrics,
    )
    gen_cfg = build_worker_config(
        enable_attention_dp=preset.gen_enable_attention_dp,
        kv_cache_dtype=preset.kv_cache_dtype,
        tensor_parallel_size=preset.tensor_parallel_size,
        moe_expert_parallel_size=preset.moe_expert_parallel_size,
        tokens_per_block=preset.tokens_per_block,
        max_seq_len=preset.max_seq_len,
        max_num_tokens=preset.max_num_tokens,
        max_batch_size=preset.max_batch_size,
        free_gpu_memory_fraction=free_gpu_memory_fraction,
        mtp_layers=preset.mtp_layers,
        perf_metrics_output_dir=gen_metrics,
    )
    proxy_cfg = build_disagg_proxy_config(
        ctx_host=ctx_host,
        gen_host=gen_host,
        ctx_port=ctx_port,
        gen_port=gen_port,
        proxy_host=ctx_host,
        proxy_port=proxy_port,
    )

    ctx_yaml = output_dir / "ctx_config.yaml"
    gen_yaml = output_dir / "gen_config.yaml"
    proxy_yaml = output_dir / "disagg_proxy.yaml"
    launch_sh = output_dir / "launch_nsc_lhr.sh"

    ctx_yaml.write_text(yaml.safe_dump(ctx_cfg, sort_keys=False))
    gen_yaml.write_text(yaml.safe_dump(gen_cfg, sort_keys=False))
    proxy_yaml.write_text(yaml.safe_dump(proxy_cfg, sort_keys=False))

    ctx_cmd = shlex.join(
        [
            "trtllm-serve",
            model_path,
            "--host",
            ctx_host,
            "--port",
            str(ctx_port),
            "--server_role",
            "CONTEXT",
            "--num_serve_frontends",
            "1",
            "--extra_llm_api_options",
            str(ctx_yaml),
        ]
    )
    gen_cmd = shlex.join(
        [
            "trtllm-serve",
            model_path,
            "--host",
            gen_host,
            "--port",
            str(gen_port),
            "--server_role",
            "GENERATION",
            "--num_serve_frontends",
            "1",
            "--extra_llm_api_options",
            str(gen_yaml),
        ]
    )
    proxy_cmd = shlex.join(["trtllm-serve", "disaggregated", "-c", str(proxy_yaml)])
    launch_sh.write_text(
        "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                f"# Preset: {preset.name} | CTX={ctx_host}:{ctx_port} | GEN={gen_host}:{gen_port}",
                f"# Node 0 (CTX, 4x GB300): {ctx_cmd}",
                f"# Node 1 (GEN, 4x GB300): {gen_cmd}",
                f"# Proxy  (Node 0):        {proxy_cmd}",
                "",
                "cat <<'EOF'",
                f"Node 0 CTX:   {ctx_cmd}",
                f"Node 1 GEN:   {gen_cmd}",
                f"Node 0 Proxy: {proxy_cmd}",
                "EOF",
                "",
            ]
        )
    )
    return {
        "ctx_config": ctx_yaml,
        "gen_config": gen_yaml,
        "disagg_proxy": proxy_yaml,
        "launch_script": launch_sh,
    }


def _resolve_model_path() -> str:
    override = os.environ.get("MISTRAL_5_FLASH_CHECKPOINT_DIR")
    if override:
        return override
    return f"{llm_models_root()}/{DEFAULT_MODEL_SUBDIR}"


def _gsm8k_sample_limit() -> int | None:
    raw = os.environ.get("MISTRAL_5_FLASH_DISAGG_GSM8K_LIMIT", "").strip()
    if not raw:
        return None
    limit = int(raw)
    if limit <= 0:
        raise ValueError(f"MISTRAL_5_FLASH_DISAGG_GSM8K_LIMIT must be positive, got {limit}")
    return limit


_MM_COLORS = re.compile(r"\b(red|blue|green|yellow|orange|purple|pink|brown|gray|grey)\b")
_MM_REFUSAL = re.compile(r"can't|cannot|don't|didn't|unable|blank|not see")
_MM_THINK_BLOCK = re.compile(r"\[THINK\].*?\[/THINK\]", re.DOTALL)


def _include_mm_from_env() -> bool:
    return os.environ.get("MISTRAL_5_FLASH_DISAGG_INCLUDE_MM", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _build_synthetic_test_png_data_url(width: int = 224, height: int = 168) -> str:
    """Build a base64 PNG data URL showing a large red circle on a white background."""
    try:
        from PIL import Image, ImageDraw

        image = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(image)
        margin = max(8, min(width, height) // 8)
        draw.ellipse((margin, margin, width - margin - 1, height - margin - 1), fill="red")
        buf = BytesIO()
        image.save(buf, "PNG")
        png_bytes = buf.getvalue()
    except ImportError:
        cx, cy = width / 2.0, height / 2.0
        radius = min(width, height) * 0.375
        r2 = radius * radius
        rows = bytearray()
        for y in range(height):
            rows.append(0)
            dy2 = (y - cy) ** 2
            for x in range(width):
                if (x - cx) ** 2 + dy2 <= r2:
                    rows.extend((255, 0, 0))
                else:
                    rows.extend((255, 255, 255))

        def _chunk(tag: bytes, payload: bytes) -> bytes:
            return (
                struct.pack("!I", len(payload))
                + tag
                + payload
                + struct.pack("!I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
            )

        ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
        png_bytes = (
            b"\x89PNG\r\n\x1a\n"
            + _chunk(b"IHDR", ihdr)
            + _chunk(b"IDAT", zlib.compress(bytes(rows)))
            + _chunk(b"IEND", b"")
        )
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def _strip_reasoning_text(text: str) -> str:
    try:
        from tensorrt_llm.llmapi.reasoning import ReasoningParserFactory

        parsed = ReasoningParserFactory.create_reasoning_parser(REASONING_PARSER).parse(text)
        if parsed.content is not None:
            return parsed.content
    except Exception:
        pass
    return _MM_THINK_BLOCK.sub("", text).strip()


def _check_multimodal_serving(url: str, model: str, output: Path) -> dict[str, Any]:
    """Send a base64 PNG image chat completion through the disagg proxy (CTX -> GEN)."""
    data_url = _build_synthetic_test_png_data_url()
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "You are checking a test image. Ignore the white background and "
                            "answer only the question with one word."
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": "What color is the large shape?"},
                ],
            }
        ],
        "temperature": 0.0,
        "max_tokens": 512,
        "chat_template_kwargs": {"reasoning_effort": "low"},
    }
    response = requests.post(f"{url}/v1/chat/completions", json=payload, timeout=600)
    response.raise_for_status()
    result = response.json()
    with (output / "mm_disagg.jsonl").open("w") as stream:
        stream.write(json.dumps(result) + "\n")
    message = result["choices"][0]["message"]
    raw_content = message.get("content") or ""
    answer = _strip_reasoning_text(raw_content).strip()
    lower = answer.lower().replace("\u2019", "'")
    assert answer, f"Empty multimodal P->D response: {result}"
    assert not _MM_REFUSAL.search(lower), f"Multimodal P->D refusal: {answer!r}"
    colors = _MM_COLORS.findall(lower)
    assert colors and colors[0] == "red", (
        f"Expected 'red' from multimodal P->D image check, got {answer!r}"
    )
    return {"passed": True, "answer": answer, "usage": result.get("usage")}


def _expected_generation_requests(*, include_mm: bool = False, run_gsm8k: bool = True) -> int:
    limit = _gsm8k_sample_limit()
    gsm8k_count = (limit if limit is not None else GSM8K.NUM_SAMPLES) if run_gsm8k else 0
    # Greedy smoke prompts + cold/warm sparse passkey pair + optional MM image + GSM8K samples.
    return len(_GREEDY_SMOKE_PROMPTS) + 2 + (1 if include_mm else 0) + gsm8k_count


def _assert_generation_transfer_telemetry(metrics_dir: Path, expected_requests: int) -> int:
    """Assert every generation request completed with positive NIXL transfer size and timing."""
    records = [
        json.loads(line)
        for path in sorted(metrics_dir.glob("perf_metrics-generation-*.jsonl"))
        for line in path.read_text().splitlines()
        if line.strip()
    ]
    assert len(records) == expected_requests, (
        f"Expected {expected_requests} generation transfer records in {metrics_dir}, "
        f"found {len(records)}"
    )
    assert all(record["status"] == "complete" for record in records), records
    for record in records:
        timing = record["perf_metrics"]["timing_metrics"]
        assert timing["kv_cache_size"] > 0, record
        assert 0 < timing["kv_cache_transfer_start"] <= timing["kv_cache_transfer_end"], record
    return len(records)


def _check_serving(
    url: str,
    model: str,
    output: Path,
    *,
    kv_cache_dtype: str,
    run_gsm8k: bool = True,
    include_mm: bool = False,
) -> dict[str, Any]:
    """Run greedy smoke, >2048 sparse passkey (cold/warm), optional image P->D, and GSM8K."""
    if _SERVING_IMPORTS_ERROR is not None:
        raise RuntimeError(
            "Serving dependencies are unavailable in this environment"
        ) from _SERVING_IMPORTS_ERROR

    summary: dict[str, Any] = {"url": url, "kv_cache_dtype": kv_cache_dtype}
    with (
        openai.OpenAI(
            api_key="1234567890", base_url=f"{url}/v1", timeout=600, max_retries=0
        ) as client,
        MyThreadPoolExecutor(max_workers=16) as pool,
    ):

        def send_request(prompt: str, sampling_params: SamplingParams, streaming: bool):
            assert not streaming and not sampling_params.use_beam_search
            assert sampling_params.guided_decoding is None
            response = client.completions.create(
                model=model,
                prompt=prompt,
                stream=False,
                max_tokens=sampling_params.max_tokens,
                n=sampling_params.n,
                best_of=sampling_params.best_of,
                temperature=(
                    sampling_params.temperature if sampling_params.top_p is not None else 0
                ),
                top_p=sampling_params.top_p,
                stop=sampling_params.stop,
                seed=sampling_params.seed,
                extra_body={"skip_special_tokens": sampling_params.skip_special_tokens},
            )
            result = Result(
                id=0,
                sampling_params=sampling_params,
                outputs=[
                    CompletionOutput(text=choice.text, index=index)
                    for index, choice in enumerate(response.choices)
                ],
            )
            request_output = RequestOutput._from_generation_result(result, prompt=prompt)
            setattr(request_output, "result", result.result)
            return request_output

        def generate_async(prompt: str, sampling_params: SamplingParams, streaming: bool = False):
            future = pool.submit(send_request, prompt, sampling_params, streaming)
            pool.futures.append(future)
            return future

        tokenizer = load_hf_tokenizer(model)
        llm = DuckLLM(
            LlmArgs(model=model, checkpoint_format="mistral"),
            tokenizer,
            generate_async,
            url,
        )
        llm.args.quant_config.quant_algo = "W4A16_MXFP4"
        if kv_cache_dtype in ("fp8", "fp8_ds_mla"):
            llm.args.quant_config.kv_cache_quant_algo = "FP8"

        # 1. Greedy smoke prompts over disaggregated P->D serving.
        smoke_records: list[dict[str, Any]] = []
        for prompt_text, expected_substring in _GREEDY_SMOKE_PROMPTS:
            response = requests.post(
                f"{url}/v1/completions",
                json={"model": model, "prompt": prompt_text, "temperature": 0, "max_tokens": 32},
                timeout=600,
            )
            response.raise_for_status()
            payload = response.json()
            text = payload["choices"][0]["text"]
            assert text.strip(), f"Empty greedy smoke response for prompt: {prompt_text!r}"
            assert expected_substring in text.lower(), (
                f"Expected {expected_substring!r} in greedy smoke response {text!r}"
            )
            smoke_records.append(payload)
        summary["greedy_smoke_passed"] = len(smoke_records)

        # 2. Long-context (>2048) cold + warm passkey retrieval & sparse_topk_exceeded check.
        passkey_prompt = (
            _PASSKEY_FILLER * 400
            + f"\nRemember this pass key: {_PASSKEY_VALUE}.\n"
            + _PASSKEY_FILLER * 400
            + "\nWhat is the pass key? Answer with just the number:"
        )
        tokens = tokenizer.encode(passkey_prompt)
        assert INDEX_TOPK < len(tokens) < 32700, (
            f"Passkey prompt length {len(tokens)} must fall in ({INDEX_TOPK}, 32700)"
        )

        recorded_lengths: list[_RecordedLength] = []
        with (output / "requests.jsonl").open("w") as evidence:
            for item in smoke_records:
                evidence.write(json.dumps(item) + "\n")
            for warm in (False, True):
                response = requests.post(
                    f"{url}/v1/completions",
                    json={"model": model, "prompt": tokens, "temperature": 0, "max_tokens": 16},
                    timeout=600,
                )
                response.raise_for_status()
                result = response.json()
                evidence.write(json.dumps(result) + "\n")
                evidence.flush()
                assert _PASSKEY_VALUE in result["choices"][0]["text"], result
                usage = result["usage"]
                assert usage["prompt_tokens"] == len(tokens), usage
                assert usage["completion_tokens"] >= 1, usage
                cached = usage["prompt_tokens_details"]["cached_tokens"]
                assert cached > 0 if warm else cached == 0, usage
                recorded_lengths.append(
                    _RecordedLength(
                        prompt=int(usage["prompt_tokens"]),
                        total=int(usage["prompt_tokens"]) + int(usage["completion_tokens"]),
                    )
                )

        sparse_evidence = sparse_topk_exceeded(
            _DisaggSparseAdapter(recorded_lengths, index_topk=INDEX_TOPK)
        )
        summary["sparse_topk_evidence"] = sparse_evidence
        print(f"sparse_topk_exceeded evidence ({kv_cache_dtype}): {sparse_evidence}", flush=True)

        # 2b. Optional multimodal image P->D check over OpenAI chat completions.
        if include_mm:
            summary["multimodal_disagg"] = _check_multimodal_serving(url, model, output)

        # 3. GSM8K accuracy gate (full 1319 samples by default; optional limit for fast bringup).
        if run_gsm8k:
            gsm8k_kwargs: dict[str, Any] = {
                "num_fewshot": 5,
                "apply_chat_template": True,
                "reasoning_parser": REASONING_PARSER,
                "chat_template_kwargs": {"reasoning_effort": "low"},
                "log_samples": True,
                "output_path": str(output / "gsm8k"),
            }
            sample_limit = _gsm8k_sample_limit()
            if sample_limit is not None:
                gsm8k_kwargs["num_samples"] = sample_limit
            run_accuracy_test(
                llm,
                MODEL_NAME,
                [GSM8K],
                extra_evaluator_kwargs={GSM8K: gsm8k_kwargs},
            )
            summary["gsm8k_evaluated"] = True
            summary["gsm8k_num_samples"] = (
                sample_limit if sample_limit is not None else GSM8K.NUM_SAMPLES
            )
            samples_json = output / "gsm8k" / "samples_gsm8k.json"
            if samples_json.is_file():
                summary["gsm8k_results"] = json.loads(samples_json.read_text()).get("results")

    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _worker_info() -> tuple[int, str, int]:
    MPI.COMM_WORLD.Barrier()
    return MPI.COMM_WORLD.rank, socket.gethostname(), get_free_port()


def _serve_worker(
    workers: list[tuple[int, str, int]],
    model: str,
    ctx_config: dict[str, Any],
    gen_config: dict[str, Any],
    output: Path,
    url: str,
    expected_gen_requests: int,
) -> dict[str, Any]:
    rank = MPI.COMM_WORLD.rank
    result: dict[str, Any] = {"rank": rank}
    if rank not in (0, 4):
        return result
    role = ServerRole.CONTEXT if rank == 0 else ServerRole.GENERATION
    worker_cfg = ctx_config if role is ServerRole.CONTEXT else gen_config
    metrics_dir = output / f"rank{rank}" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    # Isolate node-local MPI instances from the outer CI worker pool.
    env, _ = split_mpi_env(
        [
            *LlmLauncherEnvs,
            "tllm_mpi_size",
            "MASTER_ADDR",
            "MASTER_PORT",
            "RANK",
            "WORLD_SIZE",
            "LOCAL_RANK",
            "LOCAL_WORLD_SIZE",
        ]
    )
    cluster_env.apply_ucx_env(env, cluster_name=os.environ.get("SLURM_CLUSTER_NAME"))
    with RemoteOpenAIServer(
        model,
        host=workers[rank][1],
        port=workers[rank][2],
        rank=0,
        role=role,
        extra_config={**worker_cfg, "perf_metrics_output_dir": str(metrics_dir)},
        env=env,
        wait=False,
    ) as server:
        wait_for_endpoint_ready(f"{url}/health", timeout=1800, server_proc=server.proc)
        wait_for_endpoint_down(f"{url}/health", timeout=7200)
    if role is ServerRole.GENERATION:
        result["transfers"] = _assert_generation_transfer_telemetry(
            metrics_dir, expected_gen_requests
        )
    return result


def _run_two_node_disagg_gate(
    preset: DisaggPreset,
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Execute one 2-node (2 x 4 GB300) disaggregated serving accuracy gate."""
    if _SERVING_IMPORTS_ERROR is not None:
        raise RuntimeError(
            "Serving dependencies are unavailable in this environment"
        ) from _SERVING_IMPORTS_ERROR

    assert get_mpi_world_size() == 8 and MPI.COMM_WORLD.size == 1, (
        "Run under the CI trtllm-llmapi-launch with two nodes and four workers per node"
    )
    assert get_sm_version() in (100, 103, 107), (
        f"Expected Blackwell/Rubin (SM100/SM103/SM107), got SM{get_sm_version()}"
    )

    model = _resolve_model_path()
    if not Path(model).is_dir():
        pytest.skip(f"Mistral 5 Flash checkpoint directory unavailable: {model}")

    session = create_mpi_comm_session(8)
    assert isinstance(session, RemoteMpiCommSessionClient)
    workers = sorted(session.submit_sync(_worker_info))
    assert len(workers) == 8 and [rank for rank, _, _ in workers] == list(range(8)), workers
    hosts = [host for _, host, _ in workers]
    assert len(set(hosts)) == 2 and len(set(hosts[:4])) == len(set(hosts[4:])) == 1, hosts

    base_out = Path(os.environ.get("TRTLLM_ACCURACY_OUTPUT_DIR", tmp_path))
    output = base_out / preset.name
    output.mkdir(parents=True, exist_ok=True)
    proxy_port = get_free_port()
    url = f"http://{hosts[0]}:{proxy_port}"

    ctx_config = build_worker_config(
        enable_attention_dp=preset.ctx_enable_attention_dp,
        kv_cache_dtype=preset.kv_cache_dtype,
        tensor_parallel_size=preset.tensor_parallel_size,
        moe_expert_parallel_size=preset.moe_expert_parallel_size,
        tokens_per_block=preset.tokens_per_block,
        max_seq_len=preset.max_seq_len,
        max_num_tokens=preset.max_num_tokens,
        max_batch_size=preset.max_batch_size,
        mtp_layers=preset.mtp_layers,
    )
    gen_config = build_worker_config(
        enable_attention_dp=preset.gen_enable_attention_dp,
        kv_cache_dtype=preset.kv_cache_dtype,
        tensor_parallel_size=preset.tensor_parallel_size,
        moe_expert_parallel_size=preset.moe_expert_parallel_size,
        tokens_per_block=preset.tokens_per_block,
        max_seq_len=preset.max_seq_len,
        max_num_tokens=preset.max_num_tokens,
        max_batch_size=preset.max_batch_size,
        mtp_layers=preset.mtp_layers,
    )
    include_mm = _include_mm_from_env()
    expected_gen_requests = _expected_generation_requests(include_mm=include_mm)

    with (
        capfd.disabled(),
        RemoteDisaggOpenAIServer(
            ctx_servers=[f"{hosts[0]}:{workers[0][2]}"],
            gen_servers=[f"{hosts[4]}:{workers[4][2]}"],
            port=proxy_port,
            disagg_config={"hostname": hosts[0], "perf_metrics_max_requests": 4096},
            wait_ready=False,
            server_start_timeout=1800,
        ) as proxy,
    ):
        session.submit(
            _serve_worker,
            workers,
            model,
            ctx_config,
            gen_config,
            output,
            url,
            expected_gen_requests,
            sync=True,
        )
        try:
            wait_for_endpoint_ready(f"{url}/health", timeout=1800, server_proc=proxy.proc)
            _check_serving(
                url,
                model,
                output,
                kv_cache_dtype=preset.kv_cache_dtype,
                include_mm=include_mm,
            )
        finally:
            proxy.terminate()
            deadline = time.monotonic() + 180
            while not (results := session.poll()):
                assert time.monotonic() < deadline, "CI MPI workers did not stop"
                time.sleep(1)
            if isinstance(results, BaseException):
                raise results
            assert len(results) == 8, results
            (output / "handoff.json").write_text(json.dumps(results) + "\n")
    assert len(session.submit_sync(_worker_info)) == 8


@pytest.mark.skip_less_mpi_world_size(8)
@pytest.mark.timeout(7200)
def test_mistral_5_flash_disagg_tep4_to_tep4_bf16(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """Symmetric 2-node GB300 TEP4 CTX -> TEP4 GEN disaggregated gate (BF16 KV)."""
    _run_two_node_disagg_gate(PRESETS["tep4_to_tep4_bf16"], tmp_path, capfd)


@pytest.mark.skip_less_mpi_world_size(8)
@pytest.mark.timeout(7200)
def test_mistral_5_flash_disagg_tep4_to_tep4_fp8(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """Symmetric 2-node GB300 TEP4 CTX -> TEP4 GEN disaggregated gate (528-B FP8 KV)."""
    _run_two_node_disagg_gate(PRESETS["tep4_to_tep4_fp8"], tmp_path, capfd)


@pytest.mark.skip_less_mpi_world_size(8)
@pytest.mark.timeout(7200)
def test_mistral_5_flash_disagg_tep4_to_dep4_fp8(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """Asymmetric 2-node GB300 TEP4 CTX -> DEP4 GEN disaggregated gate (528-B FP8 KV)."""
    _run_two_node_disagg_gate(PRESETS["tep4_to_dep4_fp8"], tmp_path, capfd)


@pytest.mark.skip_less_mpi_world_size(8)
@pytest.mark.timeout(7200)
def test_mistral_5_flash_disagg_tep4_to_tep4_fp8_mtp(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """Symmetric 2-node GB300 TEP4 CTX -> TEP4 GEN disaggregated gate (528-B FP8 KV + MTP-3)."""
    _run_two_node_disagg_gate(PRESETS["tep4_to_tep4_fp8_mtp"], tmp_path, capfd)


@pytest.mark.skip_less_mpi_world_size(8)
@pytest.mark.timeout(7200)
def test_mistral_5_flash_disagg_tep4_to_dep4_fp8_mtp(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """Asymmetric 2-node GB300 TEP4 CTX -> DEP4 GEN disaggregated gate (528-B FP8 KV + MTP-3)."""
    _run_two_node_disagg_gate(PRESETS["tep4_to_dep4_fp8_mtp"], tmp_path, capfd)


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Emit nsc-lhr 2-node GB300 Mistral 5 Flash disagg YAMLs or validate a live URL."
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS),
        default="tep4_to_tep4_fp8",
        help="Topology & KV cache preset to emit or validate.",
    )
    parser.add_argument(
        "--model",
        default="/path/to/NemoChonk-Flash-422B-A24B-Preview",
        help="Path to the Mistral 5 Flash MXFP4 checkpoint directory.",
    )
    parser.add_argument("--ctx-host", default="node0", help="Context worker hostname/IP.")
    parser.add_argument("--gen-host", default="node1", help="Generation worker hostname/IP.")
    parser.add_argument("--ctx-port", type=int, default=8001, help="Context server port.")
    parser.add_argument("--gen-port", type=int, default=8002, help="Generation server port.")
    parser.add_argument("--proxy-port", type=int, default=8000, help="Disagg proxy port.")
    parser.add_argument(
        "--free-gpu-memory-fraction",
        type=float,
        default=0.80,
        help="KV cache free_gpu_memory_fraction for emitted worker configs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where YAML configs, launch script, and/or validation evidence are written.",
    )
    parser.add_argument(
        "--verify-url",
        default=None,
        help="Optional running disagg proxy URL (e.g. http://<node0>:8000) to validate live.",
    )
    parser.add_argument(
        "--skip-gsm8k",
        action="store_true",
        help="With --verify-url, run greedy smoke + >2048 passkey only (skip GSM8K).",
    )
    parser.add_argument(
        "--include-mm",
        action="store_true",
        help="With --verify-url, also send a base64 PNG image chat completion through CTX -> GEN.",
    )
    parser.add_argument(
        "--gen-metrics-dir",
        type=Path,
        default=None,
        help="Optional generation perf_metrics directory to verify NIXL transfer telemetry.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for generating nsc-lhr disagg configs or validating a live disagg endpoint."""
    args = _build_cli_parser().parse_args(argv)
    preset = PRESETS[args.preset]
    if args.verify_url:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        include_mm = args.include_mm or _include_mm_from_env()
        summary = _check_serving(
            args.verify_url,
            args.model,
            args.output_dir,
            kv_cache_dtype=preset.kv_cache_dtype,
            run_gsm8k=not args.skip_gsm8k,
            include_mm=include_mm,
        )
        if args.gen_metrics_dir is not None:
            expected_requests = _expected_generation_requests(
                include_mm=include_mm,
                run_gsm8k=not args.skip_gsm8k,
            )
            transfer_count = _assert_generation_transfer_telemetry(
                args.gen_metrics_dir, expected_requests
            )
            records = [
                json.loads(line)
                for path in sorted(args.gen_metrics_dir.glob("perf_metrics-generation-*.jsonl"))
                for line in path.read_text().splitlines()
                if line.strip()
            ]
            kv_sizes = [r["perf_metrics"]["timing_metrics"]["kv_cache_size"] for r in records]
            durations_ms = [
                (
                    r["perf_metrics"]["timing_metrics"]["kv_cache_transfer_end"]
                    - r["perf_metrics"]["timing_metrics"]["kv_cache_transfer_start"]
                )
                * 1000.0
                for r in records
            ]
            summary["transfer_telemetry"] = {
                "verified_records": transfer_count,
                "min_kv_cache_size_bytes": min(kv_sizes),
                "max_kv_cache_size_bytes": max(kv_sizes),
                "mean_kv_cache_size_bytes": round(sum(kv_sizes) / len(kv_sizes), 1),
                "min_transfer_ms": round(min(durations_ms), 3),
                "max_transfer_ms": round(max(durations_ms), 3),
                "mean_transfer_ms": round(sum(durations_ms) / len(durations_ms), 3),
            }
            (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))
        return 0

    emitted = write_disagg_launch_bundle(
        args.output_dir,
        preset=preset,
        model_path=args.model,
        ctx_host=args.ctx_host,
        gen_host=args.gen_host,
        ctx_port=args.ctx_port,
        gen_port=args.gen_port,
        proxy_port=args.proxy_port,
        free_gpu_memory_fraction=args.free_gpu_memory_fraction,
    )
    for label, path in emitted.items():
        print(f"{label}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
