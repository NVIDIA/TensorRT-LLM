# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A ModelCore generation step captured in a CUDA graph and replayed against eager, on one GPU.

The core is two layers at the checkpoint's widths with random weights: layer 0 a sparse (DSA) layer
with the dense MLP, layer 1 a 512-token windowed layer with the latent MoE (all 512 experts, so the
routed kernels are the target's). The pools are the target's cache manager's; the metadata is the
engine's DSA metadata and, for the captured step, its CUDA graph copy. Two requests are prefilled
past `index_topk` and past the window, so each decode row's sparse layer attends an
`index_topk`-wide selection and its windowed layer the window.
"""

import json

import pytest
import torch

from tensorrt_llm._torch.attention.backends.interface import AttentionRuntimeFeatures
from tensorrt_llm._torch.attention.backends.utils import get_attention_backend
from tensorrt_llm._torch.metadata import KVCacheParams
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.cache_manager import Hyv4FlashCacheManager
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__default.modeling import (  # noqa: E501
    Hyv4FlashCore,
)
from tensorrt_llm._torch.pyexecutor._util import (
    _create_kv_cache_manager,
    get_kv_cache_manager_cls,
    model_declared_kv_cache_manager_cls,
)
from tensorrt_llm._torch.pyexecutor.engine.metadata import build_attention_metadata
from tensorrt_llm._torch.pyexecutor.model_loader import validate_and_set_kv_cache_quant
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping

__extra_import_path__ = [".."]
from _hyv4_flash_config import config_dict  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="the target's kernels are built for sm_103",
)

TOKENS_PER_BLOCK = 32
MAX_SEQ_LEN = 4096
MAX_NUM_TOKENS = 8192
#: Two requests, both past `index_topk` (2048) and the window (512), ending in different blocks.
PROMPTS = (2100, 2077)
#: The KV length the graph is captured at, as the engine captures decode graphs at warm-up on short
#: requests: below the window and below `index_topk`.
CAPTURE_KV = 8
#: The second replay's tokens past the first, into the next block.
LATER = 40


class _Declares:
    runtime_hooks = RuntimeHooks(kv_cache_manager_cls=Hyv4FlashCacheManager)


def _two_layer_config() -> dict:
    """The checkpoint's config cut to a sparse layer with the dense MLP and a windowed MoE layer.

    The vision config stays: the core declares the tower's weights (the shell runs it)."""
    config = config_dict(dfly_target_kv_layers=None, dfly_target_index_layer=None)
    text = config["text_config"]
    text.update(
        num_hidden_layers=2,
        layer_types=["deepseek_sparse_attention", "sliding_attention"],
        indexer_types=["full", "full"],
        mlp_layer_types=["dense", "sparse"],
        swa_pattern=[0, 1],
        engram_layer_ids=[],
        engram_layer_head_vocab_sizes={},
    )
    return config


def _fill_random(w: torch.nn.ParameterDict) -> None:
    """Random weights of the checkpoint's magnitudes: unit-variance FP8 with 1/sqrt(fan-in) block
    scales, bf16 at 1/sqrt(fan-in), norms one, biases and sinks zero."""
    gen = torch.Generator(device="cuda").manual_seed(0)
    for name, param in w.items():
        t = param.data
        if not t.is_floating_point():
            t.zero_()
        elif t.dtype == torch.float8_e4m3fn:
            for part in t.view(-1, *t.shape[-2:]):  # one expert at a time: bounded scratch
                part.copy_(
                    torch.randn(part.shape, generator=gen, device="cuda", dtype=torch.bfloat16)
                )
        elif name.endswith("_scale") and t.dtype == torch.float32 and t.dim() >= 2:
            t.fill_((128.0 * t.shape[-1]) ** -0.5)
        elif "norm" in name:
            t.fill_(1.0)
        elif "bias" in name or name.endswith("_sink"):
            t.zero_()
        else:
            fan_in = t.shape[-1] if t.dim() == 2 else t.shape[-2] if t.dim() > 2 else 1
            t.copy_(
                torch.randn(t.shape, generator=gen, device="cuda", dtype=torch.float32)
                * fan_in**-0.5
            )


class _Target:
    """The two-layer core, its cache manager and the engine's eager and CUDA graph metadata."""

    def __init__(self, tmp_path) -> None:
        (tmp_path / "config.json").write_text(json.dumps(_two_layer_config()))
        mapping = Mapping(world_size=1, tp_size=1, rank=0, moe_tp_size=1, moe_ep_size=1)
        model_config = ModelConfig.from_pretrained(
            str(tmp_path), mapping=mapping, max_num_tokens=MAX_NUM_TOKENS, max_seq_len=MAX_SEQ_LEN
        )
        validate_and_set_kv_cache_quant(model_config, "auto")
        kv_cache_config = KvCacheConfig(
            enable_block_reuse=False, max_tokens=16384, use_kv_cache_manager_v2=True
        )
        self.cm = _create_kv_cache_manager(
            None,
            model_declared_kv_cache_manager_cls(
                _Declares(), get_kv_cache_manager_cls(model_config, kv_cache_config)
            ),
            mapping,
            kv_cache_config,
            tokens_per_block=TOKENS_PER_BLOCK,
            max_seq_len=MAX_SEQ_LEN,
            max_batch_size=len(PROMPTS),
            spec_config=None,
            sparse_attention_config=model_config.sparse_attention_config,
            max_num_tokens=MAX_NUM_TOKENS,
            max_beam_width=1,
            kv_connector_manager=None,
            model_config=model_config,
            dtype=torch.bfloat16,
            max_cuda_graph_batch_size=len(PROMPTS),
        )
        with torch.device("cuda"):
            self.core = Hyv4FlashCore(model_config)
        _fill_random(self.core.w)
        self.core.post_load_weights()
        self.pools = [self.cm.get_buffers(layer) for layer in range(2)]
        for pool in self.pools:
            pool.zero_()
        backend = get_attention_backend(
            model_config.attn_backend,
            sparse_params=model_config.sparse_attention_config.to_sparse_params(
                pretrained_config=model_config.pretrained_config
            ),
        )
        self.md = build_attention_metadata(
            model_config,
            max_batch_size=len(PROMPTS),
            max_num_tokens=MAX_NUM_TOKENS,
            max_beam_width=1,
            attention_backend=backend,
            attention_runtime_features=AttentionRuntimeFeatures(),
            mapping=mapping,
            cache_indirection=None,
            kv_cache_manager=self.cm,
        )
        self.md.max_seq_len = MAX_SEQ_LEN
        self.cm.add_dummy_requests(
            list(range(len(PROMPTS))), token_nums=[p + LATER + 8 for p in PROMPTS]
        )

    def step(self, md, seq_lens, cached, prompt_lens=PROMPTS):
        """Fill `md` for one step of both requests, as the engine does, and prepare it."""
        md.seq_lens = torch.tensor(seq_lens, dtype=torch.int)
        md.num_contexts = len(PROMPTS) if cached == [0] * len(PROMPTS) else 0
        md.request_ids = list(range(len(PROMPTS)))
        md.prompt_lens = list(prompt_lens)
        md.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=list(cached))
        md.prepare()
        md.on_update_kv_lens()
        return md

    def snapshot(self) -> list[torch.Tensor]:
        return [pool.clone() for pool in self.pools]

    def restore(self, saved: list[torch.Tensor]) -> None:
        for pool, copy in zip(self.pools, saved):
            pool.copy_(copy)

    def shutdown(self) -> None:
        self.cm.shutdown()


def _bits(t: torch.Tensor) -> torch.Tensor:
    """The raw bytes, so a NaN compares equal to itself and nowhere else."""
    return t.contiguous().view(torch.uint8)


def _assert_bitwise(actual: torch.Tensor, expected: torch.Tensor, what: str) -> None:
    assert actual.shape == expected.shape, what
    differ = (_bits(actual) != _bits(expected)).sum().item()
    assert differ == 0, f"{what}: {differ} bytes differ"


@pytest.fixture(scope="module")
def target(tmp_path_factory):
    t = _Target(tmp_path_factory.mktemp("hyv4_cuda_graph"))
    try:
        yield t
    finally:
        t.shutdown()


@torch.inference_mode()
def test_generation_step_replays_eager_bit_for_bit(target):
    """A generation-only step captured in a CUDA graph at a short KV length, as the engine's warm-up
    captures, then replayed at the requests' KV lengths and again `LATER` tokens on: each replay's
    output and pools equal the eager step's from the same pools.

    Regressions: a host value of the step frozen into the graph at capture (the attention entry's
    host KV bound, a step-sized buffer, a branch on the step's lengths) makes a replay past the
    window or past `index_topk` attend other keys than eager; a device op the capture records
    against a temporary makes a replay differ; a pool write the graph misses or repeats shows in
    the pools.
    """
    t, batch = target, len(PROMPTS)
    gen = torch.Generator(device="cuda").manual_seed(1)
    vocab = t.core.dims.vocab
    prompt_ids = torch.randint(
        0, vocab, (sum(PROMPTS),), generator=gen, device="cuda", dtype=torch.int
    )
    prompt_positions = torch.cat([torch.arange(p, dtype=torch.int, device="cuda") for p in PROMPTS])
    t.core(t.step(t.md, list(PROMPTS), [0] * batch), prompt_ids, prompt_positions)

    graph_md = t.md.create_cuda_graph_metadata(batch)
    graph_md.max_seq_len = MAX_SEQ_LEN
    short = [CAPTURE_KV - 1] * batch
    t.step(graph_md, [1] * batch, short, prompt_lens=[CAPTURE_KV] * batch)
    static_ids = torch.zeros(batch, dtype=torch.int, device="cuda")
    static_positions = torch.tensor(short, dtype=torch.int, device="cuda")
    start = t.snapshot()
    # The engine's warm-up forward before capture; it writes the pools, so they are restored.
    t.core(graph_md, static_ids, static_positions)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = t.core(graph_md, static_ids, static_positions)
    t.restore(start)

    for offset in (0, LATER):
        cached = [p + offset for p in PROMPTS]
        ids = torch.randint(0, vocab, (batch,), generator=gen, device="cuda", dtype=torch.int)
        positions = torch.tensor(cached, dtype=torch.int, device="cuda")
        start = t.snapshot()
        eager = t.core(t.step(t.md, [1] * batch, cached), ids, positions).clone()
        eager_pools = t.snapshot()
        t.restore(start)
        # Otherwise the comparisons below could pass on an empty step.
        assert torch.isfinite(eager).all(), "the eager output is not finite"
        for layer, (before, after) in enumerate(zip(start, eager_pools)):
            assert not torch.equal(_bits(before), _bits(after)), (
                f"layer {layer}: no pool row written"
            )

        t.step(graph_md, [1] * batch, cached)
        static_ids.copy_(ids)
        static_positions.copy_(positions)
        graph.replay()
        torch.cuda.synchronize()

        kv = [c + 1 for c in cached]
        _assert_bitwise(static_out, eager, f"replay at KV {kv}: output")
        for layer, (pool, expected) in enumerate(zip(t.snapshot(), eager_pools)):
            _assert_bitwise(pool, expected, f"replay at KV {kv}: layer {layer} pool")
