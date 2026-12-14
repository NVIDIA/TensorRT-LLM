# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bitwise test of the K3 context host trim on the FlashInfer KDA prefill (one GPU).

The same module, weights, inputs and pools run once with every trim item off and once with
every item on (the switches of ``k3_ctx_host_trim`` are read at call time): outputs, the
recurrent-state and convolution-state pools (every row, touched or not) must be byte-equal.
Covers the eager forward and the split core under a breakable CUDA graph (captured on a dummy
batch, replayed on live batches), cold, warm and mixed requests, 1-8 requests, padded and
unpadded rows, BF16 and FP32 recurrent pools.
"""

import weakref
from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip("fla")

from tensorrt_llm._torch.attention_backend import AttentionMetadata  # noqa: E402
from tensorrt_llm._torch.modules import k3_ctx_host_trim as host_trim  # noqa: E402
from tensorrt_llm._torch.modules.kimi_kda import (  # noqa: E402
    KimiKDALinearAttention,
    kimi_kda_mixer,
)
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph_runner import (  # noqa: E402
    BreakableCUDAGraphRunner,
)
from tensorrt_llm._torch.utils import model_extra_attrs  # noqa: E402
from tests.unittest._torch.modules.kimi_kda.kda_module_test_utils import (  # noqa: E402
    clone_pool,
    make_attention,
    make_batch,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="FlashInfer KDA requires SM100/SM103/SM107",
)

HEADS, HIDDEN = 12, 768
BUCKET = 256
ITEMS = ("KDA_VALIDATE", "KDA_CONST", "KDA_DIRECT", "KDA_LAUNCH")
ITEM_SETS = [
    (),
    ("KDA_DIRECT",),
    ("KDA_VALIDATE",),
    ("KDA_CONST",),
    ("KDA_VALIDATE", "KDA_LAUNCH"),  # the launch verdicts hang off the batch plan
    ("KDA_VALIDATE", "KDA_LAUNCH", "KDA_DIRECT"),
    ITEMS,
]  # () is the base


@pytest.fixture(scope="module")
def attention() -> KimiKDALinearAttention:
    return make_attention(HEADS, hidden_size=HIDDEN)


def set_trim(items) -> None:
    """Enable exactly ``items`` (True/False selects all or none)."""
    if isinstance(items, bool):
        items = ITEMS if items else ()
    for item in ITEMS:
        setattr(host_trim, item, item in items)


@pytest.fixture(autouse=True)
def _restore_trim():
    saved = {item: getattr(host_trim, item) for item in ITEMS}
    yield
    for item, value in saved.items():
        setattr(host_trim, item, value)


def live_batch(batch, lengths, pool_dtype):
    state = clone_pool(batch.state)
    if pool_dtype != state.dtype:
        state = state.to(pool_dtype)
    cache = SimpleNamespace(conv=batch.conv.clone(), temporal=state)
    metadata = AttentionMetadata(max_num_requests=len(lengths), max_num_tokens=sum(lengths))
    metadata.seq_lens = torch.tensor(lengths, dtype=torch.int32)
    metadata.num_contexts = len(lengths)
    metadata.mamba_metadata = SimpleNamespace(**vars(batch.metadata))  # fresh slices per forward
    metadata.kv_cache_manager = SimpleNamespace(mamba_layer_cache=lambda _: cache)
    return metadata, cache


class Body(nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.attention = attention
        self.metadata = None

    def forward(self, hidden_states):
        return self.attention(hidden_states, self.metadata)


def same_bytes(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def case_batch(lengths, initial, padded_stride):
    return make_batch(HEADS, lengths, hidden_size=HIDDEN, initial=initial, padded=padded_stride)


EAGER_CASES = [
    ([40], "fresh"),
    ([40], "continuation"),
    ([17, 65], "mixed"),
    ([17, 65], "continuation"),
    ([5, 9, 33], "fresh"),
    ([64, 64, 64, 64], "mixed"),
    ([3, 7, 11, 13, 17, 19, 23, 29], "mixed"),
    ([1, 2], "fresh"),
]


@pytest.mark.parametrize("trim_items", ITEM_SETS[1:], ids=lambda t: "+".join(x[4:] for x in t) if len(t) < 4 else "all")
@pytest.mark.parametrize("pool_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("lengths, initial", EAGER_CASES)
@pytest.mark.parametrize("pad", [0, 13])
@torch.inference_mode()
def test_eager_forward_is_bytewise_equal(
    attention, lengths, initial, pad, pool_dtype, trim_items
) -> None:
    batch = case_batch(lengths, initial, padded_stride=pad > 0)
    padding = torch.randn(pad, HIDDEN, device="cuda", dtype=torch.bfloat16)
    hidden = torch.cat([batch.hidden, padding]) if pad else batch.hidden
    results = {}
    for on in (False, True):
        set_trim(trim_items if on else ())
        metadata, cache = live_batch(batch, lengths, pool_dtype)
        for _ in range(2):  # the second forward reuses the metadata and the cached verdicts
            out = attention(hidden, metadata).clone()
            torch.cuda.synchronize()
            results.setdefault(on, []).append((out, cache.conv.clone(), cache.temporal.clone()))
    for base, trim in zip(results[False], results[True]):
        for a, b in zip(base, trim):
            assert same_bytes(a, b)


@pytest.mark.parametrize("trim_items", ITEM_SETS[1:], ids=lambda t: "+".join(x[4:] for x in t) if len(t) < 4 else "all")
@pytest.mark.parametrize("pool_dtype", [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_graph_capture_and_replay_is_bytewise_equal(
    attention, pool_dtype, trim_items, monkeypatch
) -> None:
    """Descending buckets with several warm-up forwards, then replays on live batches."""
    monkeypatch.setattr(kimi_kda_mixer, "_KDA_BCG_WHOLE_MIXER", False)
    live = [
        ([17, 65], "mixed"),
        ([40], "fresh"),
        ([5, 9, 33], "continuation"),
        ([64, 64, 64, 64], "mixed"),
        ([100], "continuation"),
        ([17, 65], "mixed"),
    ]
    buckets = [BUCKET, BUCKET // 2]
    results = {}
    for on in (False, True):
        set_trim(trim_items if on else ())
        dummy_lengths = [BUCKET // 4, BUCKET // 4]
        dummy = make_batch(HEADS, dummy_lengths, hidden_size=HIDDEN, input_seed=5, padded=True)
        dummy_md, _ = live_batch(dummy, dummy_lengths, pool_dtype)
        body = Body(attention)
        body.metadata = dummy_md
        runner = BreakableCUDAGraphRunner(body)
        extra = {
            "attention_metadata": weakref.ref(dummy_md),
            "kda_layers": {attention.layer_idx_str: weakref.ref(attention)},
        }
        outs = []
        try:
            with model_extra_attrs(extra):
                for bucket in buckets:  # descending, as the engine captures
                    static_input = torch.zeros(bucket, HIDDEN, device="cuda", dtype=torch.bfloat16)

                    def engine_forward(static_input=static_input):
                        if runner.is_capturing:
                            return runner.capture_model_body(lambda: body(static_input))
                        return body(static_input)

                    for _ in range(3):  # several eager warm-up forwards of one size
                        warm_md, _ = live_batch(dummy, dummy_lengths, pool_dtype)
                        body.metadata = warm_md
                        extra["attention_metadata"] = weakref.ref(warm_md)
                        body(static_input[: sum(dummy_lengths)])
                    runner.capture(bucket, engine_forward)
                    for lengths, initial in live:
                        total = sum(lengths)
                        if total > bucket:
                            continue
                        for _ in range(2):  # replay twice: closures run again on each replay
                            batch = case_batch(lengths, initial, padded_stride=True)
                            md, cache = live_batch(batch, lengths, pool_dtype)
                            extra["attention_metadata"] = weakref.ref(md)
                            body.metadata = md
                            static_input.zero_()
                            static_input[:total] = batch.hidden
                            out = runner.execute(bucket, lambda: body(static_input)).clone()
                            torch.cuda.synchronize()
                            outs.append((out, cache.conv.clone(), cache.temporal.clone()))
        finally:
            runner.clear()
        results[on] = outs
    assert len(results[False]) == len(results[True]) > 0
    for base, trim in zip(results[False], results[True]):
        for a, b in zip(base, trim):
            assert same_bytes(a, b)
