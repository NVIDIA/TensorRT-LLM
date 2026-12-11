# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.kernels.blackwell.argmax_epilogue import argmax_tokens_from_keys
from tensorrt_llm._torch.modules.bf16_argmax_head import (
    prepare_bf16_head,
    try_bf16_head_keys,
    try_bf16_head_logits,
)
from tensorrt_llm._torch.modules.embedding import LMHead

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)

_HIDDEN = 5120
_TP8_VOCAB = 16160


@torch.inference_mode()
@pytest.mark.parametrize("rows, vocab", [(6, 5376), (13, 32320), (16, 129280)])
def test_sm103_bf16_lm_head_falls_back(rows, vocab):
    x = torch.empty((rows, _HIDDEN), dtype=torch.bfloat16, device="cuda")
    shard = torch.empty((vocab, _HIDDEN), dtype=torch.bfloat16, device="cuda")
    assert prepare_bf16_head(shard), "the GB300 CI wheel must contain the sm_103a kernel"
    keys = torch.zeros((rows,), dtype=torch.int64, device="cuda")
    assert try_bf16_head_keys(x, shard, valid_vocab=len(shard), keys=keys) is None


@pytest.mark.parametrize("rows", [1, 6, 12])
@torch.inference_mode()
def test_sm103_bf16_lm_head_argmax_graph(rows):
    rng = torch.Generator(device="cuda").manual_seed(91)
    x = torch.randn((rows, _HIDDEN), dtype=torch.bfloat16, device="cuda", generator=rng)
    # Force persistent CTAs to refill their stages across vocabulary tiles.
    vocab = (4 if rows == 12 else 2) * _TP8_VOCAB
    weight = torch.randn((vocab, _HIDDEN), device="cuda", dtype=torch.bfloat16, generator=rng)
    valid = vocab - 3
    offset = 2 * _TP8_VOCAB
    assert prepare_bf16_head(weight)
    key_buffer = torch.zeros((rows,), dtype=torch.int64, device="cuda")

    def predict():
        keys = try_bf16_head_keys(
            x, weight, valid_vocab=valid, vocab_offset=offset, keys=key_buffer
        )
        assert keys is not None
        return argmax_tokens_from_keys(keys)

    def verify(tokens):
        logits = x @ weight[:valid].T
        assert torch.equal(tokens, logits.argmax(-1) + offset)

    verify(predict())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        tokens = predict()
    for replay in range(3):
        # Includes an actual data change, a tie across vocabulary tiles, and a NaN row.
        x.normal_(generator=rng)
        if replay == 0:
            weight[valid - 1].copy_(x[0] * 128)
        elif replay == 1:
            weight[0].copy_(x[0] * 128)
            weight[valid - 1].copy_(weight[0])
            weight[-3:].copy_(x[0].expand(3, -1) * 256)
        elif replay == 2:
            x[-1].fill_(float("nan"))
        graph.replay()
        verify(tokens)
    assert (
        try_bf16_head_keys(
            torch.empty((13, _HIDDEN), dtype=torch.bfloat16, device="cuda"),
            weight,
            valid_vocab=valid,
            keys=key_buffer,
        )
        is None
    )


def _loaded_model(cls, head):
    # Exercise the model's load hook without constructing the decoder stack.
    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    model.lm_head = head
    model.spec_worker = None
    model.spec_config = None
    head.use_sm103_bf16_head = False
    model.cache_derived_state()
    assert head.use_sm103_bf16_head
    return model


@torch.inference_mode()
def test_sm103_bf16_lm_head_short_logits(monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_103__tep8_moe_tp4_ep2.modeling import (
        ModelingV2DeepseekV41FlashNvfp4Sm103Tep8MoeTp4Ep2,
    )
    from tensorrt_llm._torch.modules import bf16_argmax_head

    head = LMHead(_TP8_VOCAB, _HIDDEN, dtype=torch.bfloat16).cuda()
    head.weight.normal_()
    _loaded_model(ModelingV2DeepseekV41FlashNvfp4Sm103Tep8MoeTp4Ep2, head)
    x = torch.randn((7, _HIDDEN), dtype=torch.bfloat16, device="cuda")
    # Probe the compiled operator independently of LMHead and its Python dispatch.
    # One supported TP8 projection qualifies all three widths on this runtime.
    require_native = (
        torch.__version__ == "2.15.0+cu132"
        and not torch.cuda.tunable.is_enabled()
        and not torch.are_deterministic_algorithms_enabled()
        and torch.backends.cuda.preferred_blas_library().name == "Cublas"
        and torch.backends.cuda.cublas_workspace_size() == 32 * 1024 * 1024
        and torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        and torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k
        and torch.ops.trtllm.bf16_head_logits_sm103(x[:1], head.weight) is not None
    )
    calls = []

    def record(inputs, weight):
        result = try_bf16_head_logits(inputs, weight)
        calls.append((len(inputs), len(weight), result is not None))
        return result

    monkeypatch.setattr(bf16_argmax_head, "try_bf16_head_logits", record)
    for start, end in ((0, _TP8_VOCAB), (5376, 10752), (10752, _TP8_VOCAB)):

        def project(inputs):
            if start == 0:
                return head.local_logits(inputs)
            return head.forward_slice(inputs, start, end)

        weight = head.weight[start:end]
        for rows in range(1, 8):
            calls.clear()
            actual = project(x[:rows])
            ref = x[:rows] @ weight.T
            assert torch.equal(actual.view(torch.int16), ref.view(torch.int16))
            assert calls == [(rows, end - start, require_native and rows <= 6)]

        graph = torch.cuda.CUDAGraph()
        calls.clear()
        with torch.cuda.graph(graph):
            logits = project(x[:6])
        assert calls == [(6, end - start, require_native)]
        x.normal_()
        graph.replay()
        assert torch.equal(logits.view(torch.int16), (x[:6] @ weight.T).view(torch.int16))
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda.tunable, "is_enabled", lambda: True)
        assert try_bf16_head_logits(x[:6], head.weight) is None
    head.output_dtype = torch.float32
    assert head.local_logits(x[:6]).dtype == torch.float32


@torch.inference_mode()
def test_sm103_bf16_lm_head_verify_graph(monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_103__default.modeling import (
        ModelingV2DeepseekV41FlashNvfp4Sm103Default,
    )
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_103__dep.modeling import (
        ModelingV2DeepseekV41FlashNvfp4Sm103Dep,
    )
    from tensorrt_llm._torch.models.modeling_deepseekv41 import DeepseekV41ForCausalLM
    from tensorrt_llm._torch.modules import bf16_argmax_head
    from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor
    from tensorrt_llm._torch.speculative.dspark import DSv4DSparkWorker
    from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode
    from tensorrt_llm.mapping import Mapping

    head = LMHead(_TP8_VOCAB, _HIDDEN, dtype=torch.bfloat16).cuda()
    head.weight.normal_()
    _loaded_model(DeepseekV41ForCausalLM, head)
    _loaded_model(ModelingV2DeepseekV41FlashNvfp4Sm103Dep, head)
    model = _loaded_model(ModelingV2DeepseekV41FlashNvfp4Sm103Default, head)
    model.logits_processor = LogitsProcessor(allow_context_logits_plan=False)
    config = SimpleNamespace(
        max_draft_len=5,
        spec_dec_mode=SpeculativeDecodingMode.DSPARK,
        use_rejection_sampling=False,
        enable_penalty=False,
    )
    worker = DSv4DSparkWorker(config, Mapping())
    model.spec_worker = worker
    model.draft_model = None
    worker.prepare_vocab_sharded_sampling(head)
    worker.prewarm_fused_heads(head, 6)
    x = torch.randn((6, _HIDDEN), device="cuda", dtype=torch.bfloat16)
    attn = SimpleNamespace(num_seqs=1, num_contexts=0)
    spec = SimpleNamespace(
        runtime_draft_len=5,
        gather_ids=torch.arange(6, device="cuda"),
        is_ragged_verify=False,
        is_cuda_graph=True,
        use_rejection_sampling=False,
        enable_penalty=False,
        skip_verify_row_gather=True,
        is_all_greedy_sample=True,
        is_all_temperature_only=False,
        temperature_only=False,
        local_all_temperature_only=False,
        temperatures=torch.ones(6, device="cuda"),
        seeds=torch.arange(6, device="cuda"),
        offsets=torch.zeros(6, dtype=torch.long, device="cuda"),
    )
    calls = []

    def record(*args, **kwargs):
        keys = try_bf16_head_keys(*args, **kwargs)
        assert keys is not None
        calls.append(True)
        return keys

    monkeypatch.setattr(bf16_argmax_head, "try_bf16_head_keys", record)

    def verify():
        logits, sharded = model._verify_logits(x, attn, spec)
        assert not sharded and logits.shape == (6, 0)
        tokens = worker._fused_target_tokens
        assert tokens is not None
        return tokens

    verify()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        tokens = verify()
    assert len(calls) == 2
    x.normal_()
    graph.replay()
    assert torch.equal(tokens, (x @ head.weight.T).argmax(-1))
    spec.is_all_greedy_sample = False
    spec.is_all_temperature_only = True
    verify()
    assert len(calls) == 2
