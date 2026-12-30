# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.kernels.blackwell.argmax_epilogue import argmax_tokens_from_keys
from tensorrt_llm._torch.modules.bf16_argmax_head import prepare_bf16_head
from tensorrt_llm._torch.modules.embedding import LMHead

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)

_HIDDEN = 5120
_TP8_VOCAB = 16160


@torch.inference_mode()
def test_sm103_bf16_lm_head_vocab_bounds() -> None:
    weight = torch.empty((8192, _HIDDEN), dtype=torch.bfloat16, device="cuda")
    assert prepare_bf16_head(weight, len(weight)) == 12
    assert prepare_bf16_head(weight, 5376) == 0
    assert prepare_bf16_head(weight, len(weight) + 1) == 0
    assert prepare_bf16_head(weight, len(weight), (1 << 18) - len(weight)) == 0

    x = weight[:6]
    keys = torch.zeros(len(x), dtype=torch.int64, device="cuda")
    for valid, offset in [(len(weight) + 1, 0), (len(weight), (1 << 18) - len(weight))]:
        with pytest.raises(RuntimeError, match="invalid row count or vocabulary range"):
            torch.ops.trtllm.bf16_head_argmax_keys_sm103(x, weight, valid, offset, keys)
    assert not keys.any()


@pytest.mark.parametrize("rows", [1, 6, 12])
@torch.inference_mode()
def test_sm103_bf16_lm_head_argmax_graph(rows: int) -> None:
    rng = torch.Generator(device="cuda").manual_seed(91)
    x = torch.randint(-3, 4, (rows, _HIDDEN), dtype=torch.bfloat16, device="cuda", generator=rng)
    # With two CTAs per SM, CTA 0 visits the last tile on its third iteration.
    sm_count = torch.cuda.get_device_properties(x.device).multi_processor_count
    vocab = (4 * sm_count + 1) * 128 if rows in (6, 12) else 2 * _TP8_VOCAB
    weight = torch.randint(
        -3, 4, (vocab, _HIDDEN), device="cuda", dtype=torch.bfloat16, generator=rng
    )
    valid = vocab - 3
    offset = 2 * _TP8_VOCAB
    assert prepare_bf16_head(weight, valid, offset) >= rows
    key_buffer = torch.zeros((rows,), dtype=torch.int64, device="cuda")

    def predict() -> torch.Tensor:
        result = torch.ops.trtllm.bf16_head_argmax_keys_sm103(x, weight, valid, offset, key_buffer)
        assert result is None
        return argmax_tokens_from_keys(key_buffer)

    def verify(tokens: torch.Tensor) -> None:
        logits = x @ weight[:valid].T
        assert torch.equal(tokens, logits.argmax(-1) + offset)

    verify(predict())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        tokens = predict()
    for replay in range(3):
        # Includes an actual data change, a tie across vocabulary tiles, and a NaN row.
        x.random_(-3, 4, generator=rng)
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


@torch.inference_mode()
def test_sm103_bf16_lm_head_verify_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.kernels.blackwell import argmax_epilogue
    from tensorrt_llm._torch.models.modeling_speculative import SpecDecOneEngineForCausalLM
    from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor
    from tensorrt_llm._torch.speculative.dspark_v41 import DSv41DSparkWorker
    from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode
    from tensorrt_llm.mapping import Mapping

    head = LMHead(_TP8_VOCAB, _HIDDEN, dtype=torch.bfloat16).cuda()
    rng = torch.Generator(device="cuda").manual_seed(27)
    head.weight.random_(-3, 4, generator=rng)
    model = SimpleNamespace(lm_head=head)
    model.logits_processor = LogitsProcessor(allow_context_logits_plan=False)
    config = SimpleNamespace(
        max_draft_len=5,
        spec_dec_mode=SpeculativeDecodingMode.DSPARK,
        use_rejection_sampling=False,
        enable_penalty=False,
    )
    worker = DSv41DSparkWorker(config, Mapping())
    model.spec_worker = worker
    model.draft_model = None
    worker.prepare_vocab_sharded_sampling(head)
    worker.prewarm_fused_heads(head, 6)
    x = torch.randint(-3, 4, (6, _HIDDEN), device="cuda", dtype=torch.bfloat16, generator=rng)
    attn = SimpleNamespace(num_seqs=1, num_contexts=0)
    spec = SimpleNamespace(
        runtime_draft_len=5,
        draft_tokens=None,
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
    native = torch.ops.trtllm.bf16_head_argmax_keys_sm103
    calls = []

    def record(*args) -> None:
        native(*args)
        calls.append(True)

    monkeypatch.setattr(torch.ops.trtllm, "bf16_head_argmax_keys_sm103", record)

    def verify() -> torch.Tensor:
        logits, sharded = SpecDecOneEngineForCausalLM._verify_logits(model, x, attn, spec)
        assert not sharded and logits.shape == (6, 0)
        if spec.is_all_greedy_sample:
            assert worker._pending_argmax_keys is not None
        else:
            assert worker._fused_target_tokens is not None
        accepted, _ = worker._fused_accept(logits, attn, spec)
        assert worker._pending_argmax_keys is None
        assert worker._fused_target_tokens is None
        return accepted.flatten().long()

    verify()
    graph = torch.cuda.CUDAGraph()
    with monkeypatch.context() as capture_patch:
        capture_patch.setattr(argmax_epilogue, "is_bf16_argmax_ready", lambda *a, **kw: False)
        with torch.cuda.graph(graph):
            tokens = verify()
    assert len(calls) == 2
    for _ in range(2):
        x.random_(-3, 4, generator=rng)
        graph.replay()
        assert torch.equal(tokens, (x @ head.weight.T).argmax(-1))
        assert worker._fused_target_keys is not None
        assert not worker._fused_target_keys[:6].any()

    def interrupt_eager_verify() -> None:
        # Stop after the head writes a large maximum for token 7.
        spec.is_cuda_graph = False
        x.copy_(head.weight[7])
        with patch.object(
            worker, "_reshape_draft_tokens_for_accept", side_effect=torch.cuda.OutOfMemoryError
        ):
            with pytest.raises(torch.cuda.OutOfMemoryError):
                verify()
        assert worker._pending_argmax_keys is not None
        x.zero_()

    # Replay bypasses Python cleanup. The all-zero input must select token 0 on every row.
    interrupt_eager_verify()
    graph.replay()
    expected = torch.zeros_like(tokens)
    assert torch.equal(tokens, expected)
    assert torch.equal(verify(), expected)

    # A clear recorded during capture would run too late for this eager retry.
    interrupt_eager_verify()
    spec.is_cuda_graph = True
    retry_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(retry_graph):
        retry_tokens = verify()
    spec.is_cuda_graph = False
    assert torch.equal(verify(), expected)
    retry_graph.replay()
    assert torch.equal(retry_tokens, expected)

    calls.clear()
    spec.is_cuda_graph = True
    spec.is_all_greedy_sample = False
    spec.is_all_temperature_only = True
    verify()
    assert not calls
