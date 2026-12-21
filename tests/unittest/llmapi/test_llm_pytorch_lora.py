# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import shutil
import tempfile
from pathlib import Path

import pytest
import torch
from peft import LoraConfig as PeftLoraConfig
from peft import get_peft_model
from transformers import AutoModelForCausalLM
from utils.llm_data import llm_models_root
from utils.util import force_ampere, skip_gpu_memory_less_than_40gb

from tensorrt_llm import LLM
from tensorrt_llm._torch.peft.lora.config import LoraConfig
from tensorrt_llm._utils import mpi_disabled
from tensorrt_llm.executor.request import LoRARequest
from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig, RequestOutput
from tensorrt_llm.sampling_params import SamplingParams

from .llm_test_utils import global_kvcache_config
from .lora_test_utils import create_mock_nemo_lora_checkpoint, test_lora_with_and_without_cuda_graph
from .model_paths import get_model_path


@test_lora_with_and_without_cuda_graph
def test_gemma3_1b_instruct_multi_lora(
    cuda_graph_config: CudaGraphConfig | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = f"{llm_models_root()}/gemma/gemma-3-1b-it"

    target_modules = ["attn_q", "attn_k", "attn_v"]

    # Set up temporary directory for LoRA adapters
    with tempfile.TemporaryDirectory() as lora_dir:
        print("Creating dummy LoRAs...")

        model = AutoModelForCausalLM.from_pretrained(
            model_dir, dtype=torch.bfloat16, device_map="cpu"
        )
        peft_lora_config = PeftLoraConfig(
            r=8, target_modules=["q_proj", "k_proj", "v_proj"], bias="none", task_type="CAUSAL_LM"
        )
        lora_model = get_peft_model(model, peft_lora_config)
        lora_paths = [f"{lora_dir}/lora_{i}" for i in range(2)]
        # PEFT initializes B to zero. Pair that no-op adapter with a reproducible nonzero one.
        lora_model.save_pretrained(lora_paths[0])
        generator = torch.Generator().manual_seed(42)
        with torch.no_grad():
            for name, param in lora_model.named_parameters():
                if ".lora_A." in name or ".lora_B." in name:
                    param.normal_(std=0.05, generator=generator)
        lora_model.save_pretrained(lora_paths[1])
        del lora_model, model

        trtllm_lora_config = LoraConfig(
            lora_dir=lora_paths,
            lora_target_modules=target_modules,
            max_lora_rank=8,
            max_loras=2,
            max_cpu_loras=2,
        )
        # Gemma3's non-inclusive sliding window requires KV cache reuse to be disabled.
        kv_cache_config = KvCacheConfig(
            enable_block_reuse=False,
            enable_partial_reuse=False,
        )
        prompt = "What is the capital of France?"
        requests = [LoRARequest(f"lora-{i}", i, path) for i, path in enumerate(lora_paths)]
        # Gathering generation logits can run the TP1 worker in the pytest process.
        monkeypatch.setenv("TLLM_NUMA_AWARE_WORKER_AFFINITY", "0")
        with LLM(
            model_dir,
            lora_config=trtllm_lora_config,
            kv_cache_config=kv_cache_config,
            cuda_graph_config=cuda_graph_config,
            gather_generation_logits=True,
        ) as llm:
            # Both adapters must decode from the same first token in every invocation.
            forced_token = llm.tokenizer.encode("Paris", add_special_tokens=False)[-1]
            sampling = SamplingParams(
                max_tokens=2,
                temperature=0,
                ignore_eos=True,
                return_generation_logits=True,
                embedding_bias=((forced_token, 1000.0),),
            )

            def step_probabilities(result: RequestOutput) -> torch.Tensor:
                output = result.outputs[0]
                assert output.token_ids == [forced_token] * sampling.max_tokens
                assert output.generation_logits is not None
                assert output.generation_logits.shape[0] == sampling.max_tokens
                logits = output.generation_logits.to(dtype=torch.float32, copy=True)
                # Compare adapter predictions over the vocabulary outside the forced token.
                logits[:, forced_token] = -torch.inf
                return logits.softmax(dim=-1)

            references = [
                step_probabilities(llm.generate(prompt, sampling, lora_request=req))
                for req in requests
            ]
            outputs = llm.generate([prompt, prompt], sampling, lora_request=requests)

        assert len(outputs) == 2
        for i, result in enumerate(outputs):
            probs = step_probabilities(result)
            own = torch.linalg.vector_norm(probs - references[i], dim=-1)
            other = torch.linalg.vector_norm(probs - references[1 - i], dim=-1)
            assert (own < other).all(), f"adapter {i}, distances by step: {own=} {other=}"


@skip_gpu_memory_less_than_40gb
def test_lora_many_adapters_no_memory_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify GPU memory stays bounded when loading many unique LoRA adapters.

    Creates 20 dummy adapters but sets max_loras=2 and max_cpu_loras=4 to
    force eviction.  Without proper cleanup, _lora_weights can accumulate
    GPU tensors for every loaded adapter, causing unbounded memory growth.
    """
    if mpi_disabled():
        pytest.skip("Ray allocates adapter memory in a separate worker process")

    model_dir = f"{llm_models_root()}/gemma/gemma-3-1b-it"
    num_adapters = 20
    target_modules = ["attn_q", "attn_k", "attn_v"]
    # memory_allocated() measures allocations in the calling process.
    monkeypatch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
    monkeypatch.setenv("TLLM_NUMA_AWARE_WORKER_AFFINITY", "0")

    with tempfile.TemporaryDirectory() as lora_dir:
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, dtype=torch.bfloat16, device_map="auto"
        )
        hf_modules = ["q_proj", "k_proj", "v_proj"]
        peft_lora_config = PeftLoraConfig(
            r=8, target_modules=hf_modules, bias="none", task_type="CAUSAL_LM"
        )
        lora_paths = [f"{lora_dir}/lora_{i}" for i in range(num_adapters)]
        lora_model = get_peft_model(model, peft_lora_config)
        lora_model.save_pretrained(lora_paths[0])
        del lora_model, model
        torch.cuda.empty_cache()
        # Eviction is keyed by adapter ID. Give each ID its own checkpoint path.
        for path in lora_paths[1:]:
            shutil.copytree(lora_paths[0], path)

        trtllm_lora_config = LoraConfig(
            lora_dir=lora_paths[:1],
            lora_target_modules=target_modules,
            max_lora_rank=8,
            max_loras=2,
            max_cpu_loras=4,
        )
        kv_cache_config = KvCacheConfig(enable_block_reuse=False, enable_partial_reuse=False)
        sampling_params = SamplingParams(max_tokens=2, temperature=0, ignore_eos=True)
        warmup_count = 5

        mem_samples = []
        with LLM(model_dir, lora_config=trtllm_lora_config, kv_cache_config=kv_cache_config) as llm:
            for i, path in enumerate(lora_paths):
                lora_req = LoRARequest(f"lora-{i}", i, path)
                output = llm.generate(
                    "Hello, tell me a story.", sampling_params, lora_request=lora_req
                )
                assert len(output.outputs[0].token_ids) == sampling_params.max_tokens
                if i >= warmup_count:
                    mem_samples.append(torch.cuda.memory_allocated())

        num_measured = len(mem_samples)
        assert mem_samples[0] > 0, "Expected live GPU allocations from the inference worker"

        total_growth = mem_samples[-1] - mem_samples[0]
        per_adapter_mb = (total_growth / (num_measured - 1)) / (1024 * 1024)

        # Each adapter is ~3 MB on GPU (r=8, 3 modules, 26 layers, bf16).
        # The C++ PeftCacheManager handles eviction and _lora_weights
        # stays empty, so per-adapter growth should be ~0.  If GPU tensors
        # leak, we would see ~3 MB/adapter of linear growth.  Threshold
        # of 1 MB/adapter catches leaks while tolerating noise from
        # allocator fragmentation averaged over many samples.
        max_per_adapter_mb = 1.0
        assert per_adapter_mb < max_per_adapter_mb, (
            f"GPU memory growing at {per_adapter_mb:.2f} MB/adapter over "
            f"{num_measured} adapters (total {total_growth / (1024**2):.1f} MB). "
            f"Possible _lora_weights leak."
        )


@pytest.fixture(scope="module")
def nemo_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return create_mock_nemo_lora_checkpoint(
        tmp_path_factory.mktemp("nemo_lora"), hidden_size=128, num_layers=2, lora_rank=8
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("target_modules", [[], ["attn_qkv"]], ids=["inferred", "explicit"])
def test_load_torch_nemo_lora_function(nemo_checkpoint: Path, target_modules: list[str]) -> None:
    from tensorrt_llm._torch.peft.lora.manager import load_torch_nemo_lora

    lora_config = LoraConfig(
        lora_dir=[str(nemo_checkpoint)],
        lora_ckpt_source="nemo",
        lora_target_modules=target_modules,
        max_lora_rank=8,
    )

    assert load_torch_nemo_lora(lora_config) is None
    assert lora_config.lora_target_modules == ["attn_qkv"]
    assert lora_config.trtllm_modules_to_hf_modules == {"attn_qkv": "attn_qkv"}


@pytest.mark.cpu_only
def test_nemo_lora_unsupported_modules_validation(nemo_checkpoint: Path) -> None:
    """Test validation of unsupported modules in NeMo LoRA."""
    from tensorrt_llm._torch.peft.lora.manager import load_torch_nemo_lora

    # Test validation: should fail with unsupported modules
    invalid_config = LoraConfig(
        lora_dir=[str(nemo_checkpoint)],
        lora_ckpt_source="nemo",
        lora_target_modules=["attn_qkv", "mlp_h_to_4h"],  # mlp_h_to_4h not supported
        max_lora_rank=8,
    )

    with pytest.raises(ValueError, match="NeMo LoRA only supports"):
        load_torch_nemo_lora(invalid_config)


@force_ampere
@test_lora_with_and_without_cuda_graph
def test_gqa_nemo_lora(tmp_path, cuda_graph_config):
    """Test NeMo-format LoRA checkpoint loading and GQA support in TinyLlama.

    A NeMo-format LoRA checkpoint with grouped query attention loads into a
    TinyLlama model and produces deterministic output with temperature=0.
    The adapted output differs from the output without LoRA.

    The dummy checkpoint uses seed=42 for both output comparisons.
    """
    # TinyLlama's exact GQA configuration
    hidden_size = 2048
    num_layers = 22
    num_q_heads = 32  # Query attention heads
    num_kv_heads = 4  # Key/Value heads (GQA)
    lora_rank = 8

    nemo_path = create_mock_nemo_lora_checkpoint(
        tmp_path,
        hidden_size=hidden_size,
        num_layers=num_layers,
        lora_rank=lora_rank,
        num_attention_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        seed=42,  # NOTE: the seed=42 is important for the test to pass.
    )
    expected_lora_text_output = "Paris. The capital of France is Paris. The"
    test_prompts = ["The capital of France is"]
    sampling_params = SamplingParams(max_tokens=10, temperature=0.0)

    lora_config = LoraConfig(
        lora_dir=[str(nemo_path)],
        lora_ckpt_source="nemo",
        max_lora_rank=lora_rank,
    )

    model_path = get_model_path("llama-models-v2/TinyLlama-1.1B-Chat-v1.0")

    llm = LLM(
        model=model_path,
        lora_config=lora_config,
        kv_cache_config=global_kvcache_config,
        cuda_graph_config=cuda_graph_config,
    )

    try:
        lora_req = LoRARequest("tinyllama-gqa-test", 0, str(nemo_path), lora_ckpt_source="nemo")

        lora_outputs = llm.generate(test_prompts, sampling_params, lora_request=[lora_req])

        # For the above deterministic dummy LoRA checkpoint,
        # with temperature=0.0,
        # the expected output text should always be the same.
        assert lora_outputs[0].outputs[0].text == expected_lora_text_output, (
            f"Expected output text: {expected_lora_text_output}, "
            f"got: {lora_outputs[0].outputs[0].text}"
        )
        assert len(lora_outputs) == 1

        # Generate without LoRA.
        # The LoRA weights are tuned/large enough that
        # they differ from a no-LoRA run.
        base_outputs = llm.generate(test_prompts, sampling_params)
        assert base_outputs[0].outputs[0].text != expected_lora_text_output, (
            f"No-LoRA output should differ from expected output text: {expected_lora_text_output}, "
            f"got: {base_outputs[0].outputs[0].text}"
        )
    finally:
        llm.shutdown()
