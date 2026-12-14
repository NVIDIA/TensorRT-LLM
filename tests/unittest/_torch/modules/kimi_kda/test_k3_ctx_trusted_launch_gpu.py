# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test that the K3 context host trim ``KDA_LAUNCH`` takes its trusted launches (one GPU).

A trusted launch that returns ``None`` falls back to the registered op and gives the same bytes,
so the bitwise suite (``test_k3_ctx_host_trim_bitwise.py``) cannot tell a silent fall-back from
the trim. Here two KDA layers with different weights run in turn on ONE metadata object, re-bound
per forward as the engine's ``prepare`` does, over a fresh forward and two continuations. With
every KDA item on, each layer must take the trusted convolution and the trusted Small-BH
recurrence in every forward; with the items off, neither runs. Outputs and both layers' conv and
recurrent state pools must equal the items-off run byte for byte.
"""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("fla")

from tests.unittest._torch.modules.kimi_kda.kda_module_test_utils import (  # noqa: E402
    clone_pool,
    make_attention,
    make_batch,
)

from tensorrt_llm._torch.attention_backend import AttentionMetadata  # noqa: E402
from tensorrt_llm._torch.modules import k3_ctx_host_trim as host_trim  # noqa: E402
from tensorrt_llm._torch.modules.kimi_kda import _kda_trusted_launch as trusted_launch  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="FlashInfer KDA requires SM100/SM103/SM107",
)

HEADS, HIDDEN = 12, 768
ITEMS = ("KDA_VALIDATE", "KDA_CONST", "KDA_DIRECT", "KDA_LAUNCH")
# New tokens per request in each forward: fresh, then two continuations.
FORWARDS = {
    1: [[40], [17], [65]],
    2: [[17, 65], [9, 33], [64, 5]],
    4: [[5, 9, 33, 64], [7, 11, 13, 17], [3, 40, 2, 21]],
}


@pytest.fixture(autouse=True)
def _restore_items():
    saved = {item: getattr(host_trim, item) for item in ITEMS}
    yield
    for item, value in saved.items():
        setattr(host_trim, item, value)


def set_items(on: bool) -> None:
    for item in ITEMS:
        setattr(host_trim, item, on)


def same_bytes(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def count_trusted_launches(monkeypatch) -> dict:
    """Per KDA layer, the trusted launches that ran (a ``None`` return falls back to the op)."""
    counts = {"convolve": {}, "recurrence": {}}
    for name, per_layer in counts.items():
        original = getattr(trusted_launch, name)

        def launch(mixer, *args, _original=original, _per_layer=per_layer, **kwargs):
            out = _original(mixer, *args, **kwargs)
            if out is not None:
                _per_layer[id(mixer)] = _per_layer.get(id(mixer), 0) + 1
            return out

        monkeypatch.setattr(trusted_launch, name, launch)
    return counts


def run_arm(layers, forwards, batches, initial, *, on: bool):
    """Every forward of one arm; both layers share one metadata object per forward."""
    set_items(on)
    caches = [
        SimpleNamespace(conv=batch.conv.clone(), temporal=clone_pool(batch.state))
        for batch in initial
    ]
    metadata = AttentionMetadata(
        max_num_requests=max(len(new) for new in forwards),
        max_num_tokens=max(sum(new) for new in forwards),
    )
    metadata.kv_cache_manager = SimpleNamespace(mamba_layer_cache=lambda idx: caches[idx])
    outputs = []
    for new, batch in zip(forwards, batches):
        metadata.seq_lens = torch.tensor(new, dtype=torch.int32)
        metadata.num_contexts = len(new)
        metadata.mamba_metadata = SimpleNamespace(**vars(batch.metadata))  # fresh per forward
        for layer in layers:
            outputs.append(layer(batch.hidden, metadata).clone())
    torch.cuda.synchronize()
    state = [pool.clone() for cache in caches for pool in (cache.conv, cache.temporal)]
    return state, outputs


@pytest.mark.parametrize("n", sorted(FORWARDS))
@torch.inference_mode()
def test_two_layers_on_one_metadata_take_both_trusted_launches(monkeypatch, n) -> None:
    forwards = FORWARDS[n]
    layers = [make_attention(HEADS, hidden_size=HIDDEN, weight_seed=seed) for seed in (17, 29)]
    layers[1].layer_idx = 1
    batches = [
        make_batch(
            HEADS,
            new,
            hidden_size=HIDDEN,
            initial="fresh" if f == 0 else "continuation",
            input_seed=40 + f,
        )
        for f, new in enumerate(forwards)
    ]
    initial = [
        make_batch(HEADS, forwards[0], hidden_size=HIDDEN, input_seed=70 + i)
        for i in range(len(layers))
    ]
    trusted = count_trusted_launches(monkeypatch)
    off_state, off_out = run_arm(layers, forwards, batches, initial, on=False)
    for name, per_layer in trusted.items():
        assert not per_layer, f"trusted {name} launches with the items off: {per_layer}"
    on_state, on_out = run_arm(layers, forwards, batches, initial, on=True)
    assert len(off_state) == len(on_state) and len(off_out) == len(on_out) == 2 * len(forwards)
    for i, (want, got) in enumerate(zip(off_state, on_state)):
        assert same_bytes(want, got), f"state pool {i} differs"
    for i, (want, got) in enumerate(zip(off_out, on_out)):
        assert want.dtype == got.dtype and want.shape == got.shape, i
        assert same_bytes(want, got), f"output {i} differs"
    for layer in layers:
        assert "_k3_ctx_trim_conv" in layer.__dict__, "KDA_LAUNCH never reached its conv verdict"
        assert "_k3_ctx_trim_fi" in layer.__dict__, (
            "KDA_LAUNCH never reached its recurrence verdict"
        )
        for name, per_layer in trusted.items():
            launched = per_layer.get(id(layer), 0)
            assert launched == len(forwards), (
                f"layer {layer.layer_idx}: {launched} trusted {name} launches, want {len(forwards)}"
            )
