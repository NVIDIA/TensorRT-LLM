# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from utils.llm_data import llm_models_root
from utils.util import skip_gpu_memory_less_than, skip_single_gpu

from tensorrt_llm import LLM
from tensorrt_llm.llmapi import KvCacheConfig
from tensorrt_llm.llmapi.llm import RequestOutput
from tensorrt_llm.llmapi.llm_args import (CudaGraphConfig,
                                          PrefillCudaGraphBackend)
from tensorrt_llm.sampling_params import SamplingParams


def get_logprobs(token_ids: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    raw_probs = torch.softmax(logits, dim=-1)
    index = token_ids.unsqueeze(1)
    assert index.device == raw_probs.device, (
        "index and raw_probs should be on the same device, "
        f"but got index location: {index.device}, raw_probs location: {raw_probs.device}"
    )
    token_probs = torch.gather(raw_probs, dim=1, index=index).squeeze(-1)
    return torch.log(token_probs)


def extract_decode_logprobs(result: RequestOutput,
                            gen_idx: int = 0) -> torch.Tensor:
    """Shared by test_modeling_nemotron_h_multimodal.py."""
    token_ids = torch.tensor(result.outputs[gen_idx].token_ids)
    logits = result.outputs[gen_idx].generation_logits
    return get_logprobs(token_ids, logits)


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
@pytest.mark.mpi_ray_parity
@pytest.mark.parametrize("tp_size", [
    pytest.param(1, id="tp1"),
    pytest.param(2, marks=skip_single_gpu, id="tp2"),
])
def test_nemotron_h_breakable_prefill_cuda_graph(tp_size):
    """Real-weight Nano: breakable prefill CUDA graphs vs eager prefill.

    Same context / chunked-prefill / mixed-admission schedule with
    prefill_cuda_graph_backend DISABLED and BREAKABLE. The first generated
    token is the direct product of the (captured) prefill, so its
    distribution is compared per request within the repo's accepted
    probability-ratio bound, and each arm's greedy pick must lie within that
    same bound of the other arm's greedy pick under the other arm's
    distribution. A rank test (BCG's pick in eager's top-2) is not used: the
    leading candidates can tie within run-to-run noise, which made the rank
    test a coin flip (https://nvbugs/6777501).
    Full-sequence greedy equality is reported but not required: Nano-30B-A3B
    is MoE and can flip greedy tokens under padding-induced numeric drift.
    NCCL allreduce is pinned: tp1 has
    no allreduce at all, tp2 (skipped below 2 GPUs) runs the NCCL allreduce inside the captured
    segments. Runs under the MPI executor and, with --run-ray, under the Ray
    executor (mpi_ray_parity). The mixed-admission overlap is proved from the
    two requests' iteration metrics, not assumed.
    """
    eager = _run_nemotron_h_prefill_backend(PrefillCudaGraphBackend.DISABLED,
                                            tp_size)
    bcg = _run_nemotron_h_prefill_backend(PrefillCudaGraphBackend.BREAKABLE,
                                          tp_size)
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
