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

"""TP1 GSM8K regression for the dense Qwen3.5 block-FP8 paths on Qwen3.6-27B."""

import json
from collections import Counter
from functools import wraps
from pathlib import Path

import pytest
import torch

from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm.llmapi import KvCacheConfig
from tensorrt_llm.quantization import QuantAlgo

from ..conftest import llm_models_root
from .accuracy_core import GSM8K, HypothesisTestingParams


def _count_fusions(patch: pytest.MonkeyPatch) -> Counter[str]:
    """Only count successful dispatches after model warmup."""
    from tensorrt_llm._torch.kernels.fused_ops import fp8_block_quant
    from tensorrt_llm._torch.modules.fp8_block_gate_up import Fp8BlockGateUp
    from tensorrt_llm._torch.modules.mamba import gdn_mixer

    hits: Counter[str] = Counter()

    def track(owner: object, name: str, key: str) -> None:
        original = getattr(owner, name)

        @wraps(original)
        def counted(*args: object, **kwargs: object) -> object:
            result = original(*args, **kwargs)
            if result is not None:
                hits[key] += 1
            return result

        patch.setattr(owner, name, counted)

    track(fp8_block_quant, "gemma_residual_norm_fp8_block_quant", "residual")
    track(fp8_block_quant, "sigmoid_mul_fp8_block_quant", "output_gate")
    track(fp8_block_quant, "gdn_norm_fp8_block_quant", "gdn_norm")
    track(Fp8BlockGateUp, "forward", "gate_up")
    track(gdn_mixer, "fused_gdn_conv_post_conv", "gdn_conv")
    return hits


def _check_gate_up_prefill(llm: LLM, modules: list[torch.nn.Module], hits: Counter[str]) -> None:
    """Check native dispatch independently of the batches formed by GSM8K."""
    from tensorrt_llm._torch.modules.fp8_block_gate_up import Fp8BlockGateUp
    from tensorrt_llm._torch.modules.gated_mlp import GatedMLP

    # All dense layers use the same projection layout in this TP1 checkpoint.
    mlp = next(m for m in modules if isinstance(m, GatedMLP))
    projection = mlp.gate_up_proj
    device = projection.weight.device
    rows = 1024
    eligible = (
        Fp8BlockGateUp._supports_device(device)
        and mlp._can_fuse_fp8_block_gate_up()
        and getattr(projection, "weight_scale_block128", None) is None
        and projection.accepts_packed_block_fp8(
            torch.empty((rows, mlp.hidden_size), device=device, dtype=torch.bfloat16)
        )
    )
    # A single request fits the token budget and max_tokens=1 avoids a decode step.
    before = hits["gate_up"]
    output = llm.generate(
        [42] * rows, SamplingParams(max_tokens=1, temperature=0.0), use_tqdm=False
    )
    assert len(output.outputs[0].token_ids) == 1
    prefill_hits = hits["gate_up"] - before
    print(f"Gate/Up prefill {rows=} {eligible=} {prefill_hits=}")
    assert bool(prefill_hits) == eligible


def _score(model: Path, *, eager: bool, qkvz_fp8: bool, conv: bool) -> float:
    from tensorrt_llm._torch.models.modeling_qwen3_next import Qwen3NextAttention
    from tensorrt_llm._torch.modules.mamba.gdn_mixer import Qwen3NextGatedDeltaNet

    evaluator = GSM8K.EVALUATOR_CLS(
        **GSM8K.EVALUATOR_KWARGS,
        num_samples=GSM8K.NUM_SAMPLES,
        apply_chat_template=True,
        fewshot_as_multiturn=True,
        chat_template_kwargs={"enable_thinking": False},
    )
    model_kwargs = {}
    if qkvz_fp8:
        config = json.loads((model / "config.json").read_text(encoding="utf-8"))
        model_kwargs["quantization_config"] = config["quantization_config"]

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TRTLLM_QWEN3_EAGER_FUSION_DISABLED", "0" if eager else "1")
        patch.setenv("TRTLLM_GDN_FUSED_CONV", "1" if conv else "0")
        # The class reads the environment at import time, before the first engine.
        patch.setattr(Qwen3NextGatedDeltaNet, "_fused_conv_post_conv", conv)
        with LLM(
            model=str(model),
            modeling_v2="off",
            tensor_parallel_size=1,
            speculative_config=None,
            model_kwargs=model_kwargs,
            max_num_tokens=8192,
            max_batch_size=8,
            max_seq_len=8192,
            enable_chunked_prefill=True,
            kv_cache_config=KvCacheConfig(enable_block_reuse=False, free_gpu_memory_fraction=0.6),
        ) as llm:
            assert llm.args.quant_config.quant_algo == QuantAlgo.FP8_BLOCK_SCALES
            assert llm.args.speculative_config is None
            modules = list(llm._executor.engine.model_engine.model.modules())
            projections = [m.in_proj_qkvz for m in modules if isinstance(m, Qwen3NextGatedDeltaNet)]
            attention = [m for m in modules if isinstance(m, Qwen3NextAttention)]
            assert attention
            gate_in_backend = any(m.use_gqa_decode_fmha for m in attention)
            expected_dtype = torch.float8_e4m3fn if qkvz_fp8 else torch.bfloat16
            assert projections and all(
                p.has_fp8_block_scales == qkvz_fp8 and p.weight.dtype == expected_dtype
                for p in projections
            )
            hits = _count_fusions(patch)
            score = evaluator.evaluate(
                llm,
                SamplingParams(
                    max_tokens=GSM8K.MAX_OUTPUT_LEN,
                    truncate_prompt_tokens=GSM8K.MAX_INPUT_LEN,
                    temperature=0.0,
                ),
                sampling_override=True,
                scores_filter="exact_match,flexible-extract",
            )
            assert evaluator.evaluated_samples == GSM8K.NUM_SAMPLES
            assert 0 < score <= 100
            expected = {"residual", "gdn_norm"} if eager else set()
            optional = {"gate_up"} if eager else set()
            # GQA decode FMHA applies the gate inside the attention backend.
            if eager and not gate_in_backend:
                expected.add("output_gate")
            if conv:
                expected.add("gdn_conv")
            print(
                f"{eager=} {qkvz_fp8=} {conv=} {gate_in_backend=} "
                f"GSM8K={score:.3f} hits={dict(hits)}"
            )
            assert expected <= set(hits) <= expected | optional
            if eager and not qkvz_fp8:
                _check_gate_up_prefill(llm, modules, hits)
            return score


def test_qwen35_block_fp8_gsm8k(monkeypatch: pytest.MonkeyPatch) -> None:
    """Change one setting at a time without speculative decoding."""
    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("The Gate/Up epilogue requires SM103")
    monkeypatch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
    model = Path(llm_models_root()) / "Qwen3.6-27B-FP8"
    assert not (model / "hf_quant_config.json").exists(), "Use an HF FP8 config.json checkpoint"
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    quant = config["quantization_config"]
    assert quant["quant_method"] == "fp8" and quant["weight_block_size"] == [128, 128]
    text = config.get("text_config", config)
    assert config["model_type"] in ("qwen3_5", "qwen3_5_text")
    assert (text["hidden_size"], text["intermediate_size"]) == (5120, 17408)
    control = _score(model, eager=False, qkvz_fp8=False, conv=False)
    default = _score(model, eager=True, qkvz_fp8=False, conv=False)
    qkvz = _score(model, eager=True, qkvz_fp8=True, conv=False)
    fused = _score(model, eager=True, qkvz_fp8=True, conv=True)
    for name, before, after in (
        ("eager", control, default),
        ("QKVZ", default, qkvz),
        ("GDN convolution", qkvz, fused),
        ("combined", control, fused),
    ):
        print(f"{name}: GSM8K change {after - before:+.3f} pp")
        HypothesisTestingParams(before, GSM8K.NUM_SAMPLES).assert_passing(after)
