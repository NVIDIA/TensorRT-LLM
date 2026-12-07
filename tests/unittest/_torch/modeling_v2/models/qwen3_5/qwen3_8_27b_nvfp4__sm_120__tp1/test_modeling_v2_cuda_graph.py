# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ModelCore's CUDA graph test: one decode step of `DecodeTarget.forward` captured as a
CUDA graph (on the auxiliary stream fork the engine's capture enables), replayed on new
input ids, against the same step run eagerly from the same caches.

The core has the checkpoint's layer widths (every kernel is built for them) but four layers
-- three Gated-DeltaNet, one gated attention, the checkpoint's pattern -- and a 2048-token
vocabulary, with random weights quantized as the export stores them. The caches are a
single-layer fp8 paged KV pool from the catalog attention harness (its history written by
the target's attention op) and one quantized recurrent-state pool and conv pool per
Gated-DeltaNet layer. A batch of 8 decode rows takes the Marlin projections, the fused
recurrence + gated norm, the early-trigger layer-boundary norm, the unfused gate_up with the
permuted SwiGLU kernel and the shared-prefix XQA scan.

Both the hidden states and every cache the step writes must match bit for bit: the graph
runs the same kernels on the same inputs.
"""

from types import SimpleNamespace

import pytest
import torch
from _torch.modeling_v2.attention import test_modeling_v2_thop_attention as harness
from _torch.modeling_v2.models.qwen3_5.qwen3_8_27b_nvfp4__sm_120__tp1.attention.test_modeling_v2_attention_sm120 import (  # noqa: E501
    _QWEN35,
    _AsTargetOp,
    _env,
    _fill_history,
)
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_8_27b_nvfp4__sm_120__tp1 import (  # noqa: E501
    modeling as M,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_8_27b_nvfp4__sm_120__tp1.ops.attention.attention_sm120 import (  # noqa: E501
    AttentionSm120Buffers,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_8_27b_nvfp4__sm_120__tp1.ops.ssm._gdn_state_q8 import (  # noqa: E501
    q8_quant_scatter,
)
from tensorrt_llm._torch.modules.multi_stream_utils import with_multi_stream
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.skipif(
    get_sm_version() != 120, reason="the Qwen3.8-27B sm_120 tp1 target is certified on sm_120"
)

DEV = "cuda"
#: Decode rows of the captured step, and the KV history of each sequence before it.
BATCH = 8
CACHED = (300, 31, 128, 512, 7, 200, 96, 64)
#: The attention layer of the four-layer core, and its row in the harness's pool mapping.
ATTN_LAYER = 3
VOCAB = 2048
_E4M3_MAX, _NVFP4_MAX = 448.0, 448.0 * 6.0


def _text_config() -> PretrainedConfig:
    """The checkpoint's text tower at four layers and a small vocabulary."""
    return PretrainedConfig(
        architectures=["Qwen3_5ForCausalLM"],
        model_type="qwen3_5_text",
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        full_attention_interval=4,
        hidden_size=5120,
        intermediate_size=17408,
        num_attention_heads=24,
        num_key_value_heads=4,
        head_dim=256,
        linear_num_key_heads=16,
        linear_num_value_heads=48,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        vocab_size=VOCAB,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention_bias=False,
        attn_output_gate=True,
        tie_word_embeddings=False,
        torch_dtype=torch.bfloat16,
        max_position_embeddings=4096,
        partial_rotary_factor=0.25,
        rope_parameters=dict(
            rope_type="default",
            rope_theta=10000000,
            partial_rotary_factor=0.25,
            mrope_section=[11, 11, 10],
            mrope_interleaved=True,
        ),
    )


def _fp8(rows: int, cols: int, g) -> tuple[torch.Tensor, torch.Tensor]:
    """An FP8 per-tensor weight and its scale for `randn * cols**-0.5` values."""
    w = torch.randn(rows, cols, generator=g, device=DEV) * cols**-0.5
    scale = w.abs().amax() / _E4M3_MAX
    return (w / scale).to(torch.float8_e4m3fn), scale


def _nvfp4(rows: int, cols: int, g, swizzled: bool):
    """An NVFP4 weight, its E4M3 scales and its global scale for `randn * cols**-0.5`."""
    w = (torch.randn(rows, cols, generator=g, device=DEV) * cols**-0.5).to(torch.bfloat16)
    w_global = (_NVFP4_MAX / w.abs().amax().float()).reshape(1)
    fp4, sf = torch.ops.trtllm.fp4_quantize(w, w_global, 16, False, swizzled)
    return fp4.view(torch.uint8), sf.view(torch.uint8), w_global


def _fill_weights(core, seed: int) -> None:
    """Every declared parameter, in the form `weights.py` stores it."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    w = core.w
    # Activations entering the quantized GEMMs stay within about this magnitude.
    act_amax = 8.0

    def put(key, value):
        w[key].data.copy_(value.reshape(w[key].shape).to(w[key].dtype))

    for i in range(core.num_layers):
        for tag, inter_in, inter_out in (
            ("gate_up", core.hidden, 2 * core.inter),
            ("down", core.inter, core.hidden),
        ):
            fp4, sf, w_global = _nvfp4(inter_out, inter_in, g, swizzled=True)
            act_global = torch.full((1,), _NVFP4_MAX / act_amax, device=DEV)
            put(f"l{i}_{tag}_w", fp4)
            put(f"l{i}_{tag}_sf", sf)
            put(f"l{i}_{tag}_is", act_global)
            put(f"l{i}_{tag}_alpha", 1.0 / (act_global * w_global))
        put(f"l{i}_in_norm", torch.randn(core.hidden, generator=g, device=DEV) * 0.1)
        put(f"l{i}_post_norm", torch.randn(core.hidden, generator=g, device=DEV) * 0.1)
        fp8_tags = (
            (("qkv", core.qkv_rows, core.hidden), ("o", core.hidden, core.q_width))
            if core.is_attn[i]
            else (
                ("qkvz", 2 * core.key_dim + 2 * core.value_dim, core.hidden),
                ("out", core.hidden, core.value_dim),
            )
        )
        for tag, rows, cols in fp8_tags:
            w8, scale = _fp8(rows, cols, g)
            put(f"l{i}_{tag}_w", w8)
            put(f"l{i}_{tag}_ws", scale)
            put(f"l{i}_{tag}_is", torch.tensor(act_amax / _E4M3_MAX, device=DEV))
        if core.is_attn[i]:
            put(f"l{i}_q_norm", torch.randn(core.head_dim, generator=g, device=DEV) * 0.1)
            put(f"l{i}_k_norm", torch.randn(core.head_dim, generator=g, device=DEV) * 0.1)
        else:
            nv = core.num_v_heads
            put(f"l{i}_ba_w", torch.randn(2 * nv, core.hidden, generator=g, device=DEV) * 0.01)
            put(f"l{i}_conv_w", torch.randn(core.conv_dim, 4, generator=g, device=DEV) * 0.5)
            put(f"l{i}_A_log", torch.empty(nv, device=DEV).uniform_(0.0, 2.5, generator=g))
            put(f"l{i}_dt_bias", torch.randn(nv, generator=g, device=DEV) * 0.1)
            put(f"l{i}_gnorm", 1.0 + torch.randn(core.head_v_dim, generator=g, device=DEV) * 0.1)
    put("embed", torch.randn(VOCAB, core.hidden, generator=g, device=DEV))
    put("norm", torch.randn(core.hidden, generator=g, device=DEV) * 0.1)
    fp4, sf, w_global = _nvfp4(VOCAB, core.hidden, g, swizzled=False)
    put("lm_w", fp4)
    put("lm_sf", sf.view(torch.float8_e4m3fn))
    put("lm_ws2", 1.0 / w_global)
    put("lm_is", torch.tensor(act_amax / _NVFP4_MAX, device=DEV))


@pytest.fixture(scope="module")
def core():
    model_config = ModelConfig(pretrained_config=_text_config(), mapping=Mapping())
    with torch.device(DEV):
        core = M.Qwen3827BTp1ModelingV2(model_config, model_config.pretrained_config)
    _fill_weights(core, seed=1)
    core.post_load_weights()
    return core


def _bind(core, monkeypatch):
    """The step's caches and metadata: an fp8 KV pool holding `CACHED` tokens per
    sequence (written by the target's attention op), one page more each for the step's
    row, and per Gated-DeltaNet layer a conv pool and a quantized state pool."""
    monkeypatch.setattr(harness, "op", _AsTargetOp())
    env = _env(dict(_QWEN35, max_num_requests=BATCH))
    rids = list(range(BATCH))
    for rid in rids:
        env.add_request(rid, CACHED[rid])
    torch.manual_seed(3)
    _fill_history(env, rids, list(CACHED))
    kv_lens = [c + 1 for c in CACHED]
    for idx, rid in enumerate(rids):
        env._ensure_pages(rid, kv_lens[idx])
        row = env.block_offsets[0, idx]
        for j, page in enumerate(env.pages[rid]):
            row[0, j] = 2 * page
            row[1, j] = 2 * page + 1

    g = torch.Generator(device=DEV).manual_seed(4)
    slots = torch.arange(1, BATCH + 1, dtype=torch.int32, device=DEV)
    conv, ssm = {}, {}
    for i in core.gdn_layers:
        conv[i] = (torch.randn(BATCH + 2, core.conv_dim, 3, generator=g, device=DEV) * 0.5).to(
            torch.bfloat16
        )
        ssm[i] = torch.zeros(BATCH + 2, core.num_v_heads, 260, 128, dtype=torch.int8, device=DEV)
        states = torch.randn(BATCH, core.num_v_heads, 128, 128, generator=g, device=DEV) * 0.1
        q8_quant_scatter(states, ssm[i], slots)
    core._bound = M._Bound(
        cm=None,
        pool_idx={ATTN_LAYER: 0},
        conv=conv,
        ssm=ssm,
        attn_buffers=AttentionSm120Buffers(max_tokens=64, max_seqs=BATCH, device=DEV),
    )
    md = SimpleNamespace(
        kv_lens_cuda_runtime=torch.tensor(kv_lens, dtype=torch.int32, device=DEV),
        kv_lens_runtime=torch.tensor(kv_lens, dtype=torch.int32),
        prompt_lens_cuda_runtime=torch.tensor(CACHED, dtype=torch.int32, device=DEV),
        prompt_lens_cpu_runtime=torch.tensor(CACHED, dtype=torch.int32),
        kv_cache_block_offsets=env.block_offsets,
        host_kv_cache_pool_pointers=env.pool_pointers,
        host_kv_cache_pool_mapping=env.pool_mapping,
        tokens_per_block=env.tokens_per_block,
        max_seq_len=env.max_seq_len,
        mamba_metadata=SimpleNamespace(state_indices=slots),
    )
    caches = [env.kv_cache, *conv.values(), *ssm.values()]
    return md, caches


def test_decode_step_graph_replays_the_eager_step(core, monkeypatch) -> None:
    md, caches = _bind(core, monkeypatch)
    start = [c.clone() for c in caches]

    def restore():
        for c, s in zip(caches, start):
            c.copy_(s)

    positions = (md.kv_lens_cuda_runtime - 1).view(1, 1, BATCH).expand(3, 1, BATCH).contiguous()
    g = torch.Generator(device=DEV).manual_seed(5)
    static_ids = torch.randint(0, VOCAB, (BATCH,), generator=g, device=DEV, dtype=torch.int32)
    new_ids = torch.randint(0, VOCAB, (BATCH,), generator=g, device=DEV, dtype=torch.int32)
    target = core._decode
    target.prepare(md, False)

    def step(ids):
        return target.forward(md, input_ids=ids, position_ids=positions)

    # Warm up (JIT compiles) on a side stream, then capture as the engine does: with the
    # auxiliary-stream fork of in_proj_ba enabled.
    restore()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side), with_multi_stream(True):
        step(static_ids)
    torch.cuda.current_stream().wait_stream(side)
    restore()
    graph = torch.cuda.CUDAGraph()
    with with_multi_stream(True), torch.cuda.graph(graph):
        out_graph = step(static_ids)

    restore()
    want = step(new_ids).clone()
    want_caches = [c.clone() for c in caches]

    restore()
    static_ids.copy_(new_ids)
    graph.replay()
    torch.cuda.synchronize()

    assert torch.isfinite(want.float()).all(), "the eager step is not finite"
    assert torch.equal(out_graph.view(torch.int16), want.view(torch.int16)), "hidden states"
    for got, expected in zip(caches, want_caches):
        assert torch.equal(got.view(torch.uint8), expected.view(torch.uint8)), "a cache"
