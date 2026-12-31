# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import re

import pytest
import torch
import torch.nn.functional as F
from transformers import PretrainedConfig
from utils.llm_data import llm_models_root
from utils.util import skip_gpu_memory_less_than, skip_single_gpu

from tensorrt_llm import LLM
from tensorrt_llm._torch.attention.backends import TrtllmAttentionMetadata
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_nemotron import NemotronForCausalLM
from tensorrt_llm._torch.models.modeling_nemotron_h import NemotronHForCausalLM
from tensorrt_llm._torch.models.modeling_utils import get_registered_model_class
from tensorrt_llm.llmapi import KvCacheConfig
from tensorrt_llm.llmapi.llm_args import (CudaGraphConfig,
                                          PrefillCudaGraphBackend)
from tensorrt_llm.sampling_params import SamplingParams


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@torch.inference_mode()
def test_nemotron_forward_reference(monkeypatch):
    monkeypatch.setenv("TLLM_FMHA_LIBS", "fallback")
    config = PretrainedConfig(
        architectures=["NemotronForCausalLM"],
        num_hidden_layers=2,
        hidden_size=256,
        intermediate_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=16,
        vocab_size=128,
        torch_dtype=torch.float16,
        norm_eps=1e-5,
        attention_bias=False,
        mlp_bias=False,
        partial_rotary_factor=1.0,
        rope_theta=10000.0,
        tie_word_embeddings=False,
        pad_token_id=None,
        bos_token_id=1,
        eos_token_id=2,
    )
    model_cls = get_registered_model_class("NemotronForCausalLM")
    assert model_cls is NemotronForCausalLM
    model_config = ModelConfig(pretrained_config=config,
                               attn_backend="TRTLLM",
                               max_num_tokens=4,
                               max_seq_len=16)
    model = model_cls(model_config).cuda().eval()
    assert len(model.model.layers) == config.num_hidden_layers
    generator = torch.Generator(device="cuda").manual_seed(0)
    for parameter in model.parameters():
        if parameter.ndim == 1:
            parameter.uniform_(0.5, 1.5, generator=generator)
        else:
            parameter.normal_(mean=0.0, std=0.02, generator=generator)
    model.post_load_weights()

    input_ids = torch.tensor([3, 5, 7, 11], dtype=torch.int, device="cuda")
    metadata = TrtllmAttentionMetadata(
        max_num_requests=1,
        max_num_tokens=input_ids.numel(),
        num_contexts=1,
        seq_lens=torch.tensor([input_ids.numel()], dtype=torch.int),
        request_ids=[0],
    )
    metadata.max_seq_len = config.max_position_embeddings
    metadata.prepare()

    def layer_norm(x, norm):
        return F.layer_norm(x, (config.hidden_size, ),
                            norm.weight.float() + 1, norm.bias.float(),
                            config.norm_eps)

    head_dim = config.hidden_size // config.num_attention_heads
    positions = torch.arange(input_ids.numel(), device="cuda")
    inv_freq = config.rope_theta**(
        -torch.arange(0, head_dim, 2, device="cuda").float() / head_dim)
    angles = positions.float()[:, None] * inv_freq[None, :]
    angles = torch.cat((angles, angles), dim=-1).unsqueeze(0)

    def rotate(x):
        first, second = x.chunk(2, dim=-1)
        return x * angles.cos() + torch.cat(
            (-second, first), dim=-1) * angles.sin()

    future = torch.ones(input_ids.numel(),
                        input_ids.numel(),
                        dtype=torch.bool,
                        device="cuda").triu(1)
    q_size = config.num_attention_heads * head_dim
    kv_size = config.num_key_value_heads * head_dim
    groups = config.num_attention_heads // config.num_key_value_heads

    # Compute the reference independently of the native layers and FMHA.
    hidden = F.embedding(input_ids.long(),
                         model.model.embed_tokens.weight.float())
    for layer in model.model.layers:
        attention = layer.self_attn
        normalized = layer_norm(hidden, layer.input_layernorm)
        qkv = F.linear(normalized, attention.qkv_proj.weight.float())
        q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
        q = rotate(
            q.reshape(-1, config.num_attention_heads, head_dim).transpose(0, 1))
        k = rotate(
            k.reshape(-1, config.num_key_value_heads, head_dim).transpose(0, 1))
        v = v.reshape(-1, config.num_key_value_heads, head_dim).transpose(0, 1)
        k = k.repeat_interleave(groups, dim=0)
        v = v.repeat_interleave(groups, dim=0)
        scores = q @ k.transpose(-1, -2) / head_dim**0.5
        probabilities = scores.masked_fill(future, float("-inf")).softmax(-1)
        attended = (probabilities @ v).transpose(0, 1).reshape(-1, q_size)
        hidden = hidden + F.linear(attended, attention.o_proj.weight.float())
        normalized = layer_norm(hidden, layer.post_attention_layernorm)
        up = F.linear(normalized, layer.mlp.up_proj.weight.float())
        hidden = hidden + F.linear(up.relu().square(),
                                   layer.mlp.down_proj.weight.float())
    expected = F.linear(layer_norm(hidden, model.model.norm),
                        model.lm_head.weight.float())

    context_logits = model(attn_metadata=metadata,
                           input_ids=input_ids,
                           return_context_logits=True)
    assert context_logits.shape == (input_ids.numel(), config.vocab_size)
    assert context_logits.dtype == torch.float32
    assert torch.isfinite(context_logits).all()
    torch.testing.assert_close(context_logits, expected, atol=5e-3, rtol=5e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@torch.inference_mode()
def test_nemotron_h_forward_reference(monkeypatch):
    monkeypatch.setenv("TLLM_FMHA_LIBS", "fallback")
    config = PretrainedConfig(
        architectures=["NemotronHForCausalLM"],
        hybrid_override_pattern="*-",
        num_hidden_layers=2,
        hidden_size=256,
        intermediate_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=16,
        vocab_size=128,
        torch_dtype=torch.float16,
        rms_norm_eps=1e-5,
        attention_bias=False,
        tie_word_embeddings=False,
        pad_token_id=None,
        bos_token_id=1,
        eos_token_id=2,
    )
    model_cls = get_registered_model_class("NemotronHForCausalLM")
    assert model_cls is NemotronHForCausalLM
    model_config = ModelConfig(pretrained_config=config,
                               attn_backend="TRTLLM",
                               max_num_tokens=4,
                               max_seq_len=16)
    model = model_cls(model_config).cuda().eval()
    generator = torch.Generator(device="cuda").manual_seed(0)
    for parameter in model.parameters():
        if parameter.ndim == 1:
            parameter.uniform_(0.5, 1.5, generator=generator)
        else:
            parameter.normal_(mean=0.0, std=0.02, generator=generator)
    model.post_load_weights()

    input_ids = torch.tensor([3, 5, 7, 11], dtype=torch.int, device="cuda")
    metadata = TrtllmAttentionMetadata(
        max_num_requests=1,
        max_num_tokens=input_ids.numel(),
        num_contexts=1,
        seq_lens=torch.tensor([input_ids.numel()], dtype=torch.int),
        request_ids=[0],
    )
    metadata.max_seq_len = config.max_position_embeddings
    metadata.prepare()

    def rms_norm(x, weight):
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) +
                               config.rms_norm_eps) * weight.float()

    # Compute the reference independently of the native layers and FMHA.
    attention_layer, mlp_layer = model.model.layers
    attention = attention_layer.mixer
    hidden = F.embedding(input_ids.long(),
                         model.model.embed_tokens.weight.float())
    normalized = rms_norm(hidden, attention_layer.norm.weight)
    qkv = F.linear(normalized, attention.qkv_proj.weight.float())
    q_size = config.num_attention_heads * config.head_dim
    kv_size = config.num_key_value_heads * config.head_dim
    q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
    q = q.reshape(-1, config.num_attention_heads,
                  config.head_dim).transpose(0, 1)
    k = k.reshape(-1, config.num_key_value_heads,
                  config.head_dim).transpose(0, 1)
    v = v.reshape(-1, config.num_key_value_heads,
                  config.head_dim).transpose(0, 1)
    groups = config.num_attention_heads // config.num_key_value_heads
    k = k.repeat_interleave(groups, dim=0)
    v = v.repeat_interleave(groups, dim=0)
    scores = q @ k.transpose(-1, -2) / config.head_dim**0.5
    future = torch.ones(input_ids.numel(),
                        input_ids.numel(),
                        dtype=torch.bool,
                        device="cuda").triu(1)
    probabilities = scores.masked_fill(future, float("-inf")).softmax(-1)
    attended = (probabilities @ v).transpose(0, 1).reshape(-1, q_size)
    hidden = hidden + F.linear(attended, attention.o_proj.weight.float())
    normalized = rms_norm(hidden, mlp_layer.norm.weight)
    up = F.linear(normalized, mlp_layer.mixer.up_proj.weight.float())
    hidden = hidden + F.linear(up.relu().square(),
                               mlp_layer.mixer.down_proj.weight.float())
    expected = F.linear(rms_norm(hidden, model.model.norm_f.weight),
                        model.lm_head.weight.float())

    context_logits = model(attn_metadata=metadata,
                           input_ids=input_ids,
                           return_context_logits=True)
    assert context_logits.shape == (input_ids.numel(), config.vocab_size)
    assert context_logits.dtype == torch.float32
    assert torch.isfinite(context_logits).all()
    torch.testing.assert_close(context_logits, expected, atol=5e-3, rtol=5e-3)

    last_logits = model(attn_metadata=metadata, input_ids=input_ids)
    assert last_logits.shape == (1, config.vocab_size)
    torch.testing.assert_close(last_logits, expected[-1:], atol=5e-3, rtol=5e-3)


_NANO_30B_BF16 = "NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"

# Breakable prefill CUDA graphs (BCG) on the hybrid path. Under BCG the Mamba2
# layers run through the eager_on_graph boundary op (mamba2_mixer.py), so this
# covers the NemotronH-specific bridge rather than the generic BCG runner
# (which unittest/_torch/pyexecutor/test_breakable_cuda_graph.py exercises).
_BCG_MAX_NUM_TOKENS = 256
_BCG_CAPTURE_NUM_TOKENS = [64, 128, 256]
# Probability-ratio bound shared with ray_orchestrator/multi_gpu/
# test_accuracy_with_allreduce_strategy.py::compare_logprobs (e^-2.30 ~ 0.1x).
_BCG_LOGPROB_TOLERANCE = 2.30
# Every prompt repeats one trained token. Ids 0-513 of the Nemotron-3 vocab are
# added control tokens, most of them untrained <SPECIAL_n> placeholders; a prompt
# built from one (the Qwen3.5 parity test's ids 23 and 31, which are ordinary
# BPE tokens there) gives a flat next-token distribution whose leading
# candidates tie within run-to-run noise (https://nvbugs/6777501). Id 17 is the
# trained </tool_response> token. NemotronH disables KV block reuse by default,
# so the shared prefix across prompts is never reused.
_BCG_PROMPT_TOKEN = 17
# Context batches: an exact capture bucket, one token past a bucket (padded
# replay), two context requests of unequal length in one batch, and a prompt
# longer than max_num_tokens (chunked prefill: 256 + 44).
_BCG_CONTEXT_BATCHES = [
    [[_BCG_PROMPT_TOKEN] * 128],
    [[_BCG_PROMPT_TOKEN] * 129],
    [[_BCG_PROMPT_TOKEN] * 64, [_BCG_PROMPT_TOKEN] * 65],
    [[_BCG_PROMPT_TOKEN] * 300],
]
# The mixed-batch section adds the streaming decode request and the context
# request admitted while it decodes.
_BCG_MIXED_BATCH_REQUESTS = 2
# Decode length of the streaming request, with EOS ignored.
_BCG_STREAM_MAX_TOKENS = 64
# One (token_ids, logprobs) entry per request from each backend run.
_BCG_NUM_REQUESTS = (sum(len(batch) for batch in _BCG_CONTEXT_BATCHES) +
                     _BCG_MIXED_BATCH_REQUESTS)


def _first_step_logprobs(output) -> torch.Tensor:
    """Log-probabilities of the first generated position for one request."""
    return torch.log_softmax(
        output.outputs[0].generation_logits[0].float().cpu(), dim=-1)


def _assert_mixed_batch_overlap(decoding_out, admitted_out) -> None:
    """Prove that `admitted` was prefilled while `decoding` was still decoding.

    Both requests return per-request iteration metrics taken from the engine's
    iteration counter. With the overlap scheduler disabled, a batch capacity of
    4 and 65 + 1 tokens inside the token budget, the scheduler runs every active
    generation request each iteration, so admitted's first iteration (its
    context chunk) falling inside decoding's generation window means that
    iteration carried a context chunk and a decode token together.
    """
    dec = decoding_out.outputs[0].request_perf_metrics
    adm = admitted_out.outputs[0].request_perf_metrics
    assert dec is not None and adm is not None, "request_perf_metrics missing"
    assert None not in (dec.first_iter, dec.last_iter, adm.first_iter), (
        f"iteration metrics not populated: decoding {dec.first_iter}.."
        f"{dec.last_iter}, admitted {adm.first_iter}")
    assert dec.first_iter < adm.first_iter <= dec.last_iter, (
        f"no mixed batch: decoding ran iterations [{dec.first_iter}, "
        f"{dec.last_iter}] but admitted was prefilled at iteration "
        f"{adm.first_iter}")


def _run_nemotron_h_prefill_backend(backend: PrefillCudaGraphBackend,
                                    tp_size: int):
    """Run the fixed prompt schedule with one prefill CUDA graph backend.

    Returns one (token_ids, first_step_logprobs) pair per request, in a
    deterministic order shared by both backends.
    """
    # ignore_eos on every compared request: the two backends may legitimately
    # pick different greedy tokens after the first step (see the test
    # docstring), and if one of them is EOS the arms would stop at different
    # lengths for a difference the test otherwise accepts.
    sampling_params = SamplingParams(max_tokens=4,
                                     temperature=0.0,
                                     ignore_eos=True,
                                     return_generation_logits=True)
    per_request = []
    with LLM(
            model=f"{llm_models_root(check=True)}/{_NANO_30B_BF16}",
            tensor_parallel_size=tp_size,
            # Pin NCCL so the allreduce path under BCG is the plain one on
            # every platform (AUTO may pick MNNVL on multi-node NVLink).
            allreduce_strategy="NCCL",
            max_batch_size=4,
            max_num_tokens=_BCG_MAX_NUM_TOKENS,
            enable_chunked_prefill=True,
            disable_overlap_scheduler=True,
            gather_generation_logits=True,
            kv_cache_config=KvCacheConfig(mamba_ssm_cache_dtype="float32"),
            cuda_graph_config=CudaGraphConfig(enable_padding=True,
                                              max_batch_size=4),
            prefill_cuda_graph_backend=backend,
            prefill_capture_num_tokens=_BCG_CAPTURE_NUM_TOKENS,
    ) as llm:
        # The validator must not have downgraded the requested backend.
        assert llm.args.prefill_cuda_graph_backend == backend
        for batch in _BCG_CONTEXT_BATCHES:
            for output in llm.generate(batch, sampling_params=sampling_params):
                per_request.append((list(output.outputs[0].token_ids),
                                    _first_step_logprobs(output)))

        # The first prefill fills the token budget, so the second request
        # must start in a later iteration alongside the first request's decode.
        # Submit both before waiting for streamed logits: response transport
        # can otherwise delay admission until the first request has finished.
        decoding = llm.generate_async([_BCG_PROMPT_TOKEN] * _BCG_MAX_NUM_TOKENS,
                                      sampling_params=SamplingParams(
                                          max_tokens=_BCG_STREAM_MAX_TOKENS,
                                          temperature=0.0,
                                          ignore_eos=True,
                                          return_generation_logits=True,
                                          return_perf_metrics=True),
                                      streaming=True)
        admitted = llm.generate_async([_BCG_PROMPT_TOKEN] * 65,
                                      sampling_params=SamplingParams(
                                          max_tokens=4,
                                          temperature=0.0,
                                          ignore_eos=True,
                                          return_generation_logits=True,
                                          return_perf_metrics=True),
                                      streaming=False)
        # Each streamed response carries only its newest step's logits.
        next(decoding)
        decoding_first_step_logprobs = _first_step_logprobs(decoding)
        decoding_out = decoding.result()
        admitted_out = admitted.result()
        _assert_mixed_batch_overlap(decoding_out, admitted_out)
        per_request.append((list(decoding_out.outputs[0].token_ids),
                            decoding_first_step_logprobs))
        per_request.append((list(admitted_out.outputs[0].token_ids),
                            _first_step_logprobs(admitted_out)))
    return per_request


@skip_gpu_memory_less_than((2 * 30 + 1) * 2**30)
@skip_single_gpu
@pytest.mark.gpu2
@pytest.mark.mpi_ray_parity
@pytest.mark.parametrize("tp_size", [pytest.param(2, id="tp2")])
def test_nemotron_h_breakable_prefill_cuda_graph(tp_size, monkeypatch,
                                                 tmp_path):
    """Compare eager and breakable prefill with NCCL allreduce on two ranks.

    Compare the first-token distributions for each prefill shape, including
    mixed context/decode batches. Tied MoE logits can change the greedy pick,
    so each pick must be within the probability-ratio bound in both runs.
    """
    eager = _run_nemotron_h_prefill_backend(PrefillCudaGraphBackend.DISABLED,
                                            tp_size)
    # PyExecutor profiles the serving loop after warmup. Decode-only CUDA
    # graphs do not call this prefill replay method.
    # Forward an empty window to workers even if the Ray cluster inherited one.
    monkeypatch.setenv("TLLM_PROFILE_START_STOP", "")
    monkeypatch.setenv("TLLM_LINE_PROFILER_PATH",
                       str(tmp_path / "replay-{pid}.txt"))
    monkeypatch.setenv(
        "TLLM_LINE_PROFILER_FUNCTIONS",
        "tensorrt_llm._torch.pyexecutor.breakable_cuda_graph.breakable_cuda_graph."
        "BreakableCUDAGraph.replay")
    bcg = _run_nemotron_h_prefill_backend(PrefillCudaGraphBackend.BREAKABLE,
                                          tp_size)
    reports = list(tmp_path.glob("replay-*.txt"))
    assert len(reports) == tp_size, f"Missing TP serving profiles: {reports}"
    for report in reports:
        profile = report.read_text()
        elapsed = re.search(r"^Total time: (\S+) s$", profile, re.MULTILINE)
        assert "BreakableCUDAGraph.replay" in profile, profile
        assert elapsed and float(elapsed[1]) > 0, (
            f"No breakable prefill graph replay during serving in {report}")
    assert len(eager) == len(bcg) == _BCG_NUM_REQUESTS

    identical = 0
    worst_diff = 0.0
    worst_margin = 0.0
    for i, ((eager_ids, eager_lp), (bcg_ids,
                                    bcg_lp)) in enumerate(zip(eager, bcg)):
        assert len(bcg_ids) == len(eager_ids) > 0, (
            f"request {i}: BCG produced {len(bcg_ids)} tokens, "
            f"eager {len(eager_ids)}")
        eager_top1 = eager_ids[0]
        bcg_top1 = bcg_ids[0]
        diff = (eager_lp[eager_top1] - bcg_lp[eager_top1]).abs().item()
        worst_diff = max(worst_diff, diff)
        assert diff < _BCG_LOGPROB_TOLERANCE, (
            f"request {i}: BCG log-prob of eager's first token differs by "
            f"{diff:.3f} nats (bound {_BCG_LOGPROB_TOLERANCE})")
        # Tie-immune replacement for "BCG's pick is in eager's top-2": each
        # arm's greedy pick may be at most the bound less likely than the
        # other arm's own pick, judged by the other arm. When the leading
        # candidates tie, any of them passes; a genuinely divergent pick does
        # not.
        eager_margin = (eager_lp[eager_top1] - eager_lp[bcg_top1]).item()
        bcg_margin = (bcg_lp[bcg_top1] - bcg_lp[eager_top1]).item()
        worst_margin = max(worst_margin, eager_margin, bcg_margin)
        assert eager_margin < _BCG_LOGPROB_TOLERANCE, (
            f"request {i}: BCG first token {bcg_top1} is {eager_margin:.3f} "
            f"nats less likely than eager's first token {eager_top1} under "
            f"eager (bound {_BCG_LOGPROB_TOLERANCE})")
        assert bcg_margin < _BCG_LOGPROB_TOLERANCE, (
            f"request {i}: eager first token {eager_top1} is {bcg_margin:.3f} "
            f"nats less likely than BCG's first token {bcg_top1} under BCG "
            f"(bound {_BCG_LOGPROB_TOLERANCE})")
        identical += int(bcg_ids == eager_ids)
    print(f"BCG vs eager: {identical}/{len(eager)} sequences identical, "
          f"worst first-token log-prob diff {worst_diff:.3f} nats, "
          f"worst greedy-pick margin {worst_margin:.3f} nats")
