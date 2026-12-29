# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Runtime-level parity: KimiKDALinearAttention fused verify vs sequential verify.

Simulates two chained speculative-verification rounds through
``KimiKDALinearAttention.forward_verify`` in both worlds:

* Sequential world: the legacy intermediate-buffer path
  (``forward_verify_fla``) plus the manager's legacy promotion
  (copy the accepted step's conv window / SSM state into the live pools).
* Fused world: the ``trtllm::kda_mtp_decode`` replay path
  (``forward_verify_fused``) with per-slot replay caches, in-place state
  commit after the golden token, and only the accepted-draft count
  recorded between rounds.

Identical hidden states are fed to both worlds; the fused world additionally
uses fused QKV(G) and full- or low-rank gate projections with multi-stream overlap. With mixed
per-request acceptance between rounds, matching round-2 outputs proves the
projection fusion, packed row/slot bookkeeping, conv-window seeding and the
in-kernel gated RMSNorm epilogue reproduce the promoted-state semantics.

Requires 1 Blackwell GPU, fla-core, nvidia-cutlass-dsl. Skips otherwise.
"""

from types import MethodType, SimpleNamespace

import pytest
import torch

_HAVE_DEPS = True
_DEP_ERR = None
try:
    import cuda.bindings.driver  # noqa: F401
    import cutlass  # noqa: F401
    from fla.ops.kda import fused_recurrent_kda  # noqa: F401

    # The model module transitively imports the optional deps above, so it
    # must stay behind the guard too or collection fails instead of skipping.
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
    from tensorrt_llm._torch.configs.kimi_linear import KimiLinearConfig
    from tensorrt_llm._torch.modules.kimi_kda import KimiKDALinearAttention
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import (
        MambaAcceptanceBatch,
    )
    from tensorrt_llm._utils import get_sm_version, is_sm_100f
except ImportError as e:
    _HAVE_DEPS = False
    _DEP_ERR = str(e)


def _is_blackwell():
    if not torch.cuda.is_available():
        return False
    prop = torch.cuda.get_device_properties(0)
    return prop.major * 10 + prop.minor in (100, 103, 107)


pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
    pytest.mark.skipif(not _is_blackwell(), reason="needs sm100/sm103/sm107"),
    pytest.mark.skipif(not _HAVE_DEPS, reason=f"deps: {_DEP_ERR}"),
]

HIDDEN = 512
H = 8  # per-rank head count outside the drop's tuned set — general variant
K = 128
W = 4
M = 2  # draft tokens per round
LB = -5.0


@torch.no_grad()
def _make_runtime(
    seed, aux_stream=None, checkpoint_fp8=False, *, num_heads=H, use_full_rank_gate=True
):
    # A real KimiLinearConfig (not a SimpleNamespace) so the runtime sees the
    # same config surface it does in production. ``linear_attn_config`` carries
    # the per-layer KDA params the runtime reads plus the (unused here)
    # kda_layers/full_attn_layers schedule the config's own validation requires.
    cfg = KimiLinearConfig(
        hidden_size=HIDDEN,
        rms_norm_eps=1e-5,
        linear_attn_config=dict(
            kda_layers=[1],
            full_attn_layers=[],
            num_heads=num_heads,
            head_dim=K,
            short_conv_kernel_size=W,
            use_full_rank_gate=use_full_rank_gate,
            gate_lower_bound=LB,
        ),
    )
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization import QuantAlgo

    model_config = ModelConfig(
        quant_config=QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES if checkpoint_fp8 else None)
    )
    rt = KimiKDALinearAttention(
        cfg,
        layer_idx=0,
        aux_stream=aux_stream,
        model_config=model_config,
    ).to("cuda")
    gen = torch.Generator(device="cuda").manual_seed(seed)
    for name, p in rt.named_parameters():
        if p.dtype == torch.float8_e4m3fn:
            p.copy_(torch.randint(-32, 33, p.shape, generator=gen, device="cuda").to(p.dtype))
        elif name.endswith("weight_scale"):
            p.fill_(0.001)
        elif name.endswith("input_scale"):
            p.fill_(1.0)
        elif name.endswith("A_log"):
            p.copy_(torch.randn(p.shape, generator=gen, device="cuda", dtype=torch.float32) * 0.5)
        elif name.endswith("dt_bias"):
            p.copy_(torch.randn(p.shape, generator=gen, device="cuda", dtype=torch.float32) * 0.1)
        else:
            p.copy_(
                (torch.randn(p.shape, generator=gen, device="cuda", dtype=torch.float32) * 0.03).to(
                    p.dtype
                )
            )
    # The fused-verify conv constants are prebuilt at weight-load finalize
    # time in production; the runtime never computes them lazily. Mirror
    # that here (after the random init above, which they snapshot).
    rt._build_mtp_conv_weights()
    return rt


def _make_pools(B, seed, *, num_heads=H):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    d = num_heads * K
    conv_pool = (
        torch.randn(B, 3 * d, W - 1, generator=gen, device="cuda", dtype=torch.float32) * 0.5
    ).to(torch.bfloat16)
    ssm_pool = torch.randn(B, num_heads, K, K, generator=gen, device="cuda", dtype=torch.float32)
    ssm_pool *= torch.linspace(0.5, 1.5, K, device="cuda").view(1, 1, K, 1)
    return conv_pool, ssm_pool


def _make_fused_layer_cache(B, conv_pool, *, num_heads=H):
    """Replay caches shaped like PythonMambaCacheManager's KDA allocation,
    with the committed conv window seeded from the base pool (the prefill
    seeding contract: the base pool stores committed columns directly)."""
    d = num_heads * K
    S = W - 1 + M

    def _conv_cache(section):
        # Raw bf16 projection inputs, dim-contiguous.
        cache = torch.zeros(B, S, d, device="cuda", dtype=torch.bfloat16).transpose(-1, -2)
        cache[:, :, : W - 1] = conv_pool[:, section * d : (section + 1) * d]
        return cache

    from tensorrt_llm._torch.modules.kimi_kda.kimi_k3_mamba_metadata import KDAVerifyMode

    return SimpleNamespace(
        kda_conv_q=_conv_cache(0),
        kda_conv_k=_conv_cache(1),
        kda_conv_v=_conv_cache(2),
        kda_k_cache=torch.zeros(B, M, d, device="cuda", dtype=torch.bfloat16),
        kda_g_cache=torch.zeros(B, M, d, device="cuda", dtype=torch.float32),
        kda_v_cache=torch.zeros(B, M, d, device="cuda", dtype=torch.bfloat16),
        kda_beta_cache=torch.zeros(B, M, num_heads, device="cuda", dtype=torch.bfloat16),
        prev_num_accepted_tokens=torch.zeros(B, dtype=torch.int32, device="cuda"),
        kda_verify_mode=KDAVerifyMode.FUSED_REPLAY,
        uniform_verify_steps=1 + M,
        intermediate_conv_window=None,
        intermediate_ssm=None,
    )


def _make_seq_layer_cache(B, *, num_heads=H):
    from tensorrt_llm._torch.modules.kimi_kda.kimi_k3_mamba_metadata import KDAVerifyMode

    d = num_heads * K
    return SimpleNamespace(
        kda_k_cache=None,
        kda_verify_mode=KDAVerifyMode.INTERMEDIATE,
        uniform_verify_steps=M + 1,
        intermediate_conv_window=torch.zeros(
            B, M + 1, 3 * d, W - 1, device="cuda", dtype=torch.bfloat16
        ),
        intermediate_ssm=torch.zeros(B, M + 1, num_heads, K, K, device="cuda", dtype=torch.float32),
    )


def _promote_sequential(layer_cache, conv_pool, ssm_pool, accept):
    """The manager's legacy promotion: accepted step's states -> pools."""
    B = conv_pool.shape[0]
    rows = torch.arange(B, device="cuda")
    conv_pool.copy_(layer_cache.intermediate_conv_window[rows, accept])
    ssm_pool.copy_(layer_cache.intermediate_ssm[rows, accept])


def _capture_mtp_verify(runtime):
    """Record the kwargs of every fused verify launch, then run it."""
    calls = []
    mtp_verify = runtime._dispatch.mtp_verify

    def _capturing_mtp_verify(**kwargs):
        calls.append(kwargs)
        return mtp_verify(**kwargs)

    runtime._dispatch.mtp_verify = _capturing_mtp_verify
    return calls


def _assert_fused_epilogue_call(call, runtime, use_full_rank_gate):
    """The fused verify ran with the in-kernel output norm on packed rows."""
    assert call["fuse_output_norm"]
    assert call["packed_token_layout"]
    assert call["cu_seqlens"] is None
    assert not call["mxfp8_output"]
    onorm_g = call["onorm_g"]
    assert onorm_g.stride(-1) == 1 and onorm_g.stride(-2) == K
    if use_full_rank_gate:
        # The gate and q/k/v stay strided views of the fused QKVG output.
        row_stride = 4 * runtime.proj_size
        assert onorm_g.stride(1) == row_stride
        for name in ("x_q", "x_k", "x_v"):
            assert call[name].stride(1) == row_stride
            assert call[name].stride(-1) == 1
    assert call["beta"].stride(-1) == 1


def _rep(name, a, b):
    a, b = a.float(), b.float()
    cos = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
    rel = ((a - b).norm() / (b.norm() + 1e-12)).item()
    print(f"  {name}: cos={cos:.6f} rel_l2={rel:.3e}")
    return cos > 0.999 and rel < 3e-2


def _make_kvcm_replay_manager(num_heads):
    """A V2 hybrid manager whose KVCM pools hold the KDA states and replay caches, with a host tier to offload to.

    Its batch size leaves room for more living caches than the recurrent-state pool has slots, so newer caches can push
    the suspended requests' recurrent states to the host tier."""
    from tensorrt_llm._torch.modules.kimi_kda.cache_manager import KimiK3HybridCacheManager
    from tensorrt_llm._torch.pyexecutor.config_utils import MambaKVCacheParams
    from tensorrt_llm._torch.pyexecutor.resource_manager import CacheTypeCpp, DataType
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig, MTPDecodingConfig
    from tensorrt_llm.mapping import Mapping

    return KimiK3HybridCacheManager(
        mamba_params=MambaKVCacheParams(
            state_size=K,
            conv_kernel=W,
            num_heads=num_heads,
            n_groups=num_heads,
            head_dim=K,
            mamba_layer_mask=[True, True],
            target_full_attention_layer_mask=[False, False],
            num_mamba_layers=2,
            num_draft_layers=0,
            dtype=torch.bfloat16,
            mamba_ssm_cache_dtype=torch.float32,
        ),
        kv_cache_config=KvCacheConfig(
            max_tokens=128, host_cache_size=64 << 20, enable_block_reuse=False
        ),
        kv_cache_type=CacheTypeCpp.SELF,
        num_kv_heads=0,
        head_dim=K,
        tokens_per_block=32,
        max_seq_len=64,
        max_batch_size=16,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        dtype=DataType.BF16,
        spec_config=MTPDecodingConfig(max_draft_len=M),
        layer_mask=[False, False],
        conv_state_layout="q_k_v",
        kda_replay_num_spec=M,
    )


def _offload_and_resume(manager, request_ids):
    """Suspend the requests' KV caches, push their recurrent-state pages to the host tier with newer caches, and
    resume them; returns the state slots and the replay slots they resume in."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CACHE_LEVEL1, _introspection

    stream = torch.cuda.current_stream().cuda_stream
    caches = [manager.kv_cache_map[rid] for rid in request_ids]
    for cache in caches:
        cache.suspend()
    group = manager.ssm_layer_group_id
    pool = next(
        pool
        for pool in manager.impl.pool_group_descs
        if any(variant.layer_group_id == group for variant in pool.slot_desc.variants)
    )
    # Every living cache holds a replay slot, and the replay region has room, resume headroom included, for the
    # IndexMapper's living caches only.
    num_pressure = pool.num_slots + len(caches)
    if manager.replay_layer_group_id is not None:
        num_pressure = min(num_pressure, manager._index_mapper_capacity - len(manager.kv_cache_map))
    pressure = []
    try:
        for _ in range(num_pressure):
            other = manager.impl.create_kv_cache()
            pressure.append(other)
            assert other.resume(stream)
            other.suspend()
    finally:
        for other in pressure:
            other.close()
    # The suspended requests' pages must have been evicted to the host tier, or
    # the resume below would not exercise the offload path at all.
    assert max(_introspection.storage_utilization(manager.impl, CACHE_LEVEL1)) > 0
    new_slots, new_replay_slots = [], []
    for cache in reversed(caches):
        assert cache.resume(stream)
        new_slots.append(cache.get_ssm_block_base_index(group))
        new_replay_slots.append(cache.get_ssm_block_base_index(manager.replay_layer_group_id))
    return (
        torch.tensor(list(reversed(new_slots)), dtype=torch.int32, device="cuda"),
        torch.tensor(list(reversed(new_replay_slots)), dtype=torch.int32, device="cuda"),
    )


@torch.no_grad()
@pytest.mark.parametrize(
    ("num_heads", "use_full_rank_gate", "checkpoint_fp8", "large_state_stride", "kvcm_replay"),
    [
        (H, True, False, False, False),
        (H, True, True, False, False),
        (16, False, False, False, False),
        (64, False, False, False, False),
        (64, False, False, True, False),
        (H, True, False, False, True),
    ],
    ids=[
        "full-rank-bf16",
        "full-rank-fp8",
        "low-rank-h16",
        "low-rank-h64",
        "large-state-stride",
        "full-rank-bf16-kvcm-offload",
    ],
)
def test_fused_vs_sequential_two_rounds(
    request, num_heads, use_full_rank_gate, checkpoint_fp8, large_state_stride, kvcm_replay
):
    """With ``kvcm_replay``, the fused world keeps its states and replay caches in a V2 manager's KVCM pools, and
    the requests are offloaded to the host tier and resumed in other slots between the two rounds."""
    from tensorrt_llm._torch.modules.multi_stream_utils import with_multi_stream

    torch.manual_seed(0)
    B = 4
    T = M + 1
    rt_seq = _make_runtime(
        seed=1,
        checkpoint_fp8=checkpoint_fp8,
        num_heads=num_heads,
        use_full_rank_gate=use_full_rank_gate,
    )
    rt_fused = _make_runtime(
        seed=1,
        aux_stream=torch.cuda.Stream(),
        checkpoint_fp8=checkpoint_fp8,
        num_heads=num_heads,
        use_full_rank_gate=use_full_rank_gate,
    )
    rt_fused.finalize_decode_weights()
    if checkpoint_fp8:
        from tensorrt_llm._torch.modules.linear import Linear

        for runtime in (rt_seq, rt_fused):
            for module in runtime.modules():
                if isinstance(module, Linear):
                    module.post_load_weights()
        assert rt_fused.qkvg_proj is not None
        assert rt_fused._bfa_proj_weight is not None
    else:
        assert rt_fused._qkvg_proj_weight is not None
        assert rt_fused._bfa_proj_weight is not None
    assert rt_fused._onorm_w_f32 is not None
    mtp_calls = _capture_mtp_verify(rt_fused)
    slot_indices = torch.arange(B, dtype=torch.int32, device="cuda")

    conv_pool_seq, ssm_pool_seq = _make_pools(B, seed=2, num_heads=num_heads)
    conv_pool_fused = conv_pool_seq.clone()
    if large_state_stride:
        # Only four small states are populated. The gaps reproduce V2's
        # coalesced layer layout, with the last slot beyond INT32_MAX elements.
        state_stride = ((2**31 // (B - 1)) // (K * K) + 1) * K * K
        storage_size = (B - 1) * state_stride + num_heads * K * K
        free_bytes, _ = torch.cuda.mem_get_info()
        if free_bytes < storage_size * ssm_pool_seq.element_size() + 2**30:
            pytest.skip("large-stride regression needs 9 GiB of free GPU memory")
        storage = torch.empty(storage_size, dtype=ssm_pool_seq.dtype, device="cuda")
        ssm_pool_fused = storage.as_strided(ssm_pool_seq.shape, (state_stride, K * K, K, 1))
        ssm_pool_fused.copy_(ssm_pool_seq)
    else:
        ssm_pool_fused = ssm_pool_seq.clone()
    cache_seq = _make_seq_layer_cache(B, num_heads=num_heads)
    cache_fused = _make_fused_layer_cache(B, conv_pool_fused, num_heads=num_heads)
    fused_slots = slot_indices
    request_ids = list(range(101, 101 + B))
    replay_slots = slot_indices
    replay_manager = _make_kvcm_replay_manager(num_heads) if kvcm_replay else None
    if replay_manager is not None:
        request.addfinalizer(replay_manager.shutdown)
        replay_manager.add_dummy_requests(request_ids, token_nums=[32] * B, is_gen=False)
        fused_slots = torch.tensor(
            replay_manager.get_state_indices(request_ids), dtype=torch.int32, device="cuda"
        )
        # The replay caches live in a pool of their own, with slots of their own.
        assert replay_manager.replay_layer_group_id is not None
        replay_slots = torch.tensor(
            replay_manager.get_replay_state_indices(request_ids), dtype=torch.int32, device="cuda"
        )
        cache_fused = replay_manager.mamba_layer_cache(0)
        conv_pool_fused = cache_fused.conv
        ssm_pool_fused = cache_fused.temporal
        conv_pool_fused.index_copy_(0, fused_slots.long(), conv_pool_seq)
        ssm_pool_fused.index_copy_(0, fused_slots.long(), ssm_pool_seq)
        replay_manager.on_state_transfer_complete(request_ids)

    gen = torch.Generator(device="cuda").manual_seed(3)

    def tokens(scale=0.5):
        return (
            torch.randn(B * T, HIDDEN, generator=gen, device="cuda", dtype=torch.float32) * scale
        ).to(torch.bfloat16)

    ok = True
    # ---- Round 1 (no pending drafts) ----
    x1 = tokens()
    out1_seq = rt_seq._project_output(
        rt_seq.forward_verify_fla(x1, T, cache_seq, conv_pool_seq, ssm_pool_seq, slot_indices)
    )
    with with_multi_stream(True):
        out1_fused = rt_fused._project_output(
            rt_fused.forward_verify(
                x1,
                T,
                cache_fused,
                conv_pool_fused,
                ssm_pool_fused,
                fused_slots,
                replay_slot_indices=replay_slots,
            )
        )
    _assert_fused_epilogue_call(mtp_calls[-1], rt_fused, use_full_rank_gate)
    print("round 1:")
    ok &= _rep("out", out1_fused, out1_seq)

    # ---- Acceptance: 0, 1, 2, 0 drafts across the 4 requests ----
    accept = torch.tensor([0, 1, 2, 0], dtype=torch.long, device="cuda")
    _promote_sequential(cache_seq, conv_pool_seq, ssm_pool_seq, accept)
    cache_fused.prev_num_accepted_tokens.index_copy_(0, replay_slots.long(), accept.to(torch.int32))
    if replay_manager is not None:
        fused_slots, replay_slots = _offload_and_resume(replay_manager, request_ids)

    # ---- Round 2 (fused path replays the accepted drafts) ----
    x2 = tokens()
    out2_seq = rt_seq._project_output(
        rt_seq.forward_verify_fla(x2, T, cache_seq, conv_pool_seq, ssm_pool_seq, slot_indices)
    )
    core2_fused = x2.new_empty(B * T, num_heads, K)
    with with_multi_stream(True):
        result2_fused = rt_fused.forward_verify(
            x2,
            T,
            cache_fused,
            conv_pool_fused,
            ssm_pool_fused,
            fused_slots,
            output=core2_fused,
            replay_slot_indices=replay_slots,
        )
    assert result2_fused is core2_fused
    assert len(mtp_calls) == 2
    _assert_fused_epilogue_call(mtp_calls[-1], rt_fused, use_full_rank_gate)
    out2_fused = rt_fused._project_output(core2_fused)
    print("round 2 (mixed replay):")
    ok &= _rep("out", out2_fused, out2_seq)

    # Committed pool state cross-check: fused pool holds the state after
    # round-2's golden token; reproduce it in the sequential world by
    # promoting with accept=0 (golden only).
    _promote_sequential(
        cache_seq, conv_pool_seq, ssm_pool_seq, torch.zeros(B, dtype=torch.long, device="cuda")
    )
    ok &= _rep("committed ssm", ssm_pool_fused.index_select(0, fused_slots.long()), ssm_pool_seq)

    assert ok


def _run_one_verify_round(runtime, x, batch, seed, **verify_kwargs):
    conv_pool, ssm_pool = _make_pools(batch, seed=seed)
    layer_cache = _make_fused_layer_cache(batch, conv_pool)
    slot_indices = torch.arange(batch, dtype=torch.int32, device="cuda")
    return runtime.forward_verify(
        x, M + 1, layer_cache, conv_pool, ssm_pool, slot_indices, **verify_kwargs
    )


@torch.no_grad()
def test_fused_verify_falls_back_without_output_norm_weights():
    """Without finalized o_norm weights the verify keeps the Python output gate."""
    batch = 2
    runtime = _make_runtime(seed=5)
    runtime.finalize_decode_weights()
    x = (torch.randn(batch * (M + 1), HIDDEN, device="cuda") * 0.5).to(torch.bfloat16)
    fused_out = runtime._project_output(_run_one_verify_round(runtime, x, batch, seed=6))

    runtime._onorm_w_f32 = None
    calls = _capture_mtp_verify(runtime)
    fallback_out = runtime._project_output(_run_one_verify_round(runtime, x, batch, seed=6))

    assert len(calls) == 1
    assert "fuse_output_norm" not in calls[0]
    assert calls[0]["cu_seqlens"] is not None
    assert _rep("fallback vs fused epilogue", fallback_out, fused_out)


@torch.no_grad()
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_fused_verify_multi_wave_runs_two_cta_kernel(monkeypatch, state_dtype):
    """A verify grid of more (head, request) tiles than SMs runs the two-CTAs-per-SM kernel, with
    bitwise the outputs, state and replay caches of ``kda_decode_mtp_kernel``, over two rounds
    with mixed acceptance."""
    from tensorrt_llm._torch.custom_ops import cute_dsl_kimi_k3_kda_mtp_ops as mtp_ops

    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    batch = num_sms // H + 4
    steps = M + 1
    runtime = _make_runtime(seed=1)
    runtime.finalize_decode_weights()
    conv_pool, ssm_pool = _make_pools(batch, seed=2)
    cache = _make_fused_layer_cache(batch, conv_pool)
    worlds = []
    for _ in range(2):
        worlds.append(
            (
                ssm_pool.to(state_dtype, copy=True),
                SimpleNamespace(
                    **{
                        key: value.clone() if isinstance(value, torch.Tensor) else value
                        for key, value in vars(cache).items()
                    }
                ),
            )
        )
    select = mtp_ops._select_verify_kernel
    selected = []

    def v1_reference(**kwargs):
        selected.append(select(**kwargs))
        return "v1"

    slots = torch.arange(batch, dtype=torch.int32, device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(3)
    for rnd in range(2):
        x = (torch.randn(batch * steps, HIDDEN, generator=gen, device="cuda") * 0.5).bfloat16()
        with monkeypatch.context() as patch:
            patch.setattr(mtp_ops, "_select_verify_kernel", v1_reference)
            ref = runtime.forward_verify_fused(x, steps, worlds[0][1], worlds[0][0], slots)
        out = runtime.forward_verify_fused(x, steps, worlds[1][1], worlds[1][0], slots)
        assert selected[-1] == "two_cta"
        assert torch.equal(out, ref), f"round {rnd} out"
        assert torch.equal(worlds[1][0], worlds[0][0]), f"round {rnd} state"
        for key in (
            "kda_conv_q",
            "kda_conv_k",
            "kda_conv_v",
            "kda_k_cache",
            "kda_g_cache",
            "kda_v_cache",
            "kda_beta_cache",
        ):
            assert torch.equal(getattr(worlds[1][1], key), getattr(worlds[0][1], key)), key
        accept = torch.randint(0, M + 1, (batch,), generator=gen, device="cuda", dtype=torch.int32)
        for _, world_cache in worlds:
            world_cache.prev_num_accepted_tokens.copy_(accept)


class _PrequantizedProjectionStub(torch.nn.Module):
    """o_proj stand-in that records the prequantized pair it receives."""

    supports_prequantized_input = True

    def __init__(self, out_features):
        super().__init__()
        self.out_features = out_features
        self.calls = []

    def forward(self, x):
        return x.new_zeros(x.shape[0], self.out_features)

    def forward_prequantized(self, activation, activation_scale):
        self.calls.append((activation, activation_scale))
        return torch.zeros(
            activation.shape[0], self.out_features, dtype=torch.bfloat16, device="cuda"
        )


@torch.no_grad()
@pytest.mark.parametrize("allow, with_output", [(True, False), (False, False), (True, True)])
def test_fused_verify_mxfp8_output_gating(allow, with_output):
    """MXFP8 output only when allowed, unbuffered and accepted by o_proj."""
    batch = 2
    rows = batch * (M + 1)
    runtime = _make_runtime(seed=9)
    runtime.finalize_decode_weights()
    stub = _PrequantizedProjectionStub(HIDDEN)
    runtime.o_proj = stub
    calls = []

    def _fake_mtp_verify(**kwargs):
        calls.append(kwargs)
        if kwargs["mxfp8_output"]:
            activation = torch.zeros(rows, H * K, device="cuda").to(torch.float8_e4m3fn)
            return activation, torch.zeros(128 * H * 4, dtype=torch.uint8, device="cuda")
        return torch.zeros(1, rows, H, K, dtype=torch.bfloat16, device="cuda")

    runtime._dispatch.mtp_verify = _fake_mtp_verify
    x = torch.zeros(rows, HIDDEN, dtype=torch.bfloat16, device="cuda")
    output = x.new_empty(rows, H, K) if with_output else None
    core = _run_one_verify_round(
        runtime, x, batch, seed=10, output=output, allow_prequantized_output=allow
    )
    out = runtime._project_output(core)

    expect_mxfp8 = allow and not with_output
    assert calls[-1]["fuse_output_norm"]
    assert calls[-1]["mxfp8_output"] is expect_mxfp8
    assert len(stub.calls) == int(expect_mxfp8)
    assert out.shape == (rows, HIDDEN)
    if with_output:
        assert core is output


@torch.no_grad()
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (10, 7),
    reason="the MXFP8 verify epilogue feeds the Rubin (SM107) CuTe MXFP8 GEMM",
)
def test_fused_verify_mxfp8_output_matches_bf16_projection():
    """SM107: epilogue-quantized o_proj input matches the BF16 core path."""
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_RUBIN_AVAILABLE
    from tensorrt_llm._torch.modules.fp8_block_scale_weight_read_linear import (
        Fp8BlockScaleWeightReadLinear,
    )

    if not IS_CUTLASS_DSL_RUBIN_AVAILABLE:
        pytest.skip("needs the Rubin CuTe DSL")
    batch = 4
    runtime = _make_runtime(seed=11)
    runtime.finalize_decode_weights()
    runtime.o_proj = Fp8BlockScaleWeightReadLinear.from_linear(runtime.o_proj)
    assert runtime.o_proj.supports_prequantized_input
    calls = _capture_mtp_verify(runtime)
    x = (torch.randn(batch * (M + 1), HIDDEN, device="cuda") * 0.5).to(torch.bfloat16)

    bf16_out = runtime._project_output(_run_one_verify_round(runtime, x, batch, seed=12))
    mxfp8_core = _run_one_verify_round(runtime, x, batch, seed=12, allow_prequantized_output=True)
    mxfp8_out = runtime._project_output(mxfp8_core)

    assert [call["mxfp8_output"] for call in calls] == [False, True]
    assert mxfp8_core.activation.dtype is torch.float8_e4m3fn
    assert mxfp8_core.scale.dtype is torch.uint8
    assert _rep("mxfp8 vs bf16 o_proj input", mxfp8_out, bf16_out)


def _make_replay_state(B, conv_pool, ssm_pool, *, num_heads=H):
    """A KDA MTP replay state over the given pools, one replay slot per state slot, and its layer cache."""
    from tensorrt_llm._torch.modules.kimi_kda.cache_manager import KDAMtpReplayState
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import MambaStateLayout
    from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig
    from tensorrt_llm.mapping import Mapping

    layout = MambaStateLayout(
        layer_mask=(True,),
        pp_layers=(0,),
        mamba_pp_layers=(0,),
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        conv_state_shape=tuple(conv_pool.shape[1:]),
        ssm_state_shape=tuple(ssm_pool.shape[1:]),
        conv_state_dtype=conv_pool.dtype,
        ssm_state_dtype=ssm_pool.dtype,
        n_groups_per_rank=num_heads,
        max_batch_size=B,
        state_index_capacity=B,
        slot_capacity=B,
        spec_config=MTPDecodingConfig(max_draft_len=M),
        conv_section_dims=(num_heads * K,) * 3,
        conv_state_layout="q_k_v",
    )
    state = KDAMtpReplayState(M)
    state.validate(layout)
    state.bind(layout, [ssm_pool], [conv_pool])
    return state, state.make_layer_cache(0, conv_pool, ssm_pool)


def _verify_step_metadata(layer_cache, slots, verify_lens, *, ragged):
    """Generation-only attention metadata of one verify step, as ``_forward_impl`` reads it: request ``i`` owns
    ``verify_lens[i]`` packed rows of a layer cache that holds its pools."""
    lens = torch.tensor(verify_lens, dtype=torch.int32)
    num_requests, num_rows = len(verify_lens), int(lens.sum())
    no_dummies = torch.zeros(num_requests, dtype=torch.bool, device="cuda")
    metadata = SimpleNamespace(
        mamba_metadata=SimpleNamespace(
            state_indices=slots,
            replay_state_indices=slots,
            query_start_loc_long=torch.zeros(1, dtype=torch.long, device="cuda"),
            kda_cu_seqlens=None,
            generation_state_indices=None,
            generation_replay_state_indices=None,
            generation_slot_pairs=None,
        ),
        num_contexts=0,
        num_ctx_tokens=0,
        num_seqs=num_requests,
        num_generations=num_requests,
        num_tokens=num_rows,
        seq_lens=lens,
        seq_lens_cuda=lens.cuda(),
        is_ragged_verify=ragged,
        row_req_idx_cuda=torch.repeat_interleave(torch.arange(num_requests), lens.long()).cuda(),
        ragged_uniform_source_rows=torch.empty(
            num_requests * (M + 1), dtype=torch.long, device="cuda"
        ),
        ragged_uniform_kept_rows=torch.empty(num_rows, dtype=torch.long, device="cuda"),
        _ragged_num_rows=num_rows,
        _ragged_uniform_rows_width=0,
        kv_cache_manager=SimpleNamespace(
            mamba_layer_cache=lambda _: layer_cache,
            get_replay_dummy_request_mask=lambda: no_dummies,
        ),
    )
    # The attention metadata's own row maps, over this step's rows.
    metadata.ragged_uniform_rows = MethodType(TrtllmAttentionMetadata.ragged_uniform_rows, metadata)
    return metadata


@torch.no_grad()
@pytest.mark.parametrize("path", ["fused", "sequential", "replay"])
def test_ragged_verify_matches_uniform(path):
    """A ragged verify step, where request ``i`` verifies only its first ``n_i`` rows, gives those rows the outputs
    of the uniform step over the same tokens and leaves the state the next round continues from: with every
    verified draft accepted, the next round matches too."""
    if path == "replay" and not is_sm_100f(get_sm_version()):
        pytest.skip("KDA MTP replay requires an SM100/SM103 GPU")
    steps = M + 1
    verify_lens = [steps, 2, 1, 2]
    batch = len(verify_lens)
    runtime = _make_runtime(seed=1)
    if path != "sequential":
        runtime.finalize_decode_weights()
    slots = torch.arange(batch, dtype=torch.int32, device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(3)
    x1, x2 = (
        (torch.randn(batch * steps, HIDDEN, generator=gen, device="cuda") * 0.5).to(torch.bfloat16)
        for _ in range(2)
    )
    # The ragged step's packed rows: the first n_i rows of each request.
    kept = torch.tensor(
        [i * steps + j for i, n in enumerate(verify_lens) for j in range(n)], device="cuda"
    )
    # Every verified draft is accepted: the most a ragged request can replay or promote.
    accept = torch.tensor(verify_lens, device="cuda") - 1

    def run(ragged):
        conv_pool, ssm_pool = _make_pools(batch, seed=2)
        state = None
        if path == "replay":
            state, cache = _make_replay_state(batch, conv_pool, ssm_pool)
        else:
            cache = (
                _make_fused_layer_cache(batch, conv_pool)
                if path == "fused"
                else _make_seq_layer_cache(batch)
            )
            cache.conv, cache.temporal = conv_pool, ssm_pool

        def metadata(lens, is_ragged):
            return _verify_step_metadata(cache, slots, lens, ragged=is_ragged)

        if ragged:
            # The breakable-CUDA-graph contract: the packed rows' core goes to the caller's buffer.
            core1 = x1.new_empty(kept.numel(), H, K)
            result = runtime._forward_impl(
                x1.index_select(0, kept), metadata(verify_lens, True), output=core1
            )
            assert result is core1
        else:
            core1 = runtime._forward_impl(x1, metadata([steps] * batch, False))
            core1 = core1.index_select(0, kept)
        if path == "fused":
            cache.prev_num_accepted_tokens.copy_(accept)
        elif path == "sequential":
            _promote_sequential(cache, conv_pool, ssm_pool, accept)
        else:
            # The replay commits the accepted rows' Conv window and history after sampling.
            assert state is not None
            state.update(
                MambaAcceptanceBatch(
                    attention_metadata=None,
                    num_contexts=0,
                    num_generations=batch,
                    num_accepted_tokens=accept + 1,
                    accepted_positions=accept,
                    source_state_indices=slots,
                    destination_state_indices=slots,
                    is_dummy_request=torch.zeros(batch, dtype=torch.bool, device="cuda"),
                )
            )
        committed = ssm_pool.clone(), conv_pool.clone()
        core2 = runtime._forward_impl(x2, metadata([steps] * batch, False))
        return core1, *committed, core2, ssm_pool

    names = (
        "round 1 kept rows",
        "committed state",
        "committed conv window",
        "round 2",
        "state after round 2",
    )
    for name, actual, expected in zip(names, run(True), run(False)):
        assert actual.shape == expected.shape, name
        assert _rep(name, actual, expected), name


@torch.no_grad()
def test_ragged_verify_routing(monkeypatch):
    """A ragged step is verification whatever its row count, on the uniform layout the caches are sized for and
    without the MXFP8 handoffs, which carry the batch's own rows."""
    batch = 3
    runtime = _make_runtime(seed=5)
    runtime.accept_prequantized_qkvg_input(lambda num_rows: True)
    conv_pool, ssm_pool = _make_pools(batch, seed=6)
    cache = _make_fused_layer_cache(batch, conv_pool)
    cache.conv, cache.temporal = conv_pool, ssm_pool
    slots = torch.arange(batch, dtype=torch.int32, device="cuda")
    calls = []

    def forward_verify(x2d, num_steps, *args, **kwargs):
        calls.append((x2d, num_steps, kwargs))
        return x2d.new_zeros(x2d.shape[0], H, K)

    def forward_decode(*args, **kwargs):
        raise AssertionError("a ragged step must not take the plain decode path")

    monkeypatch.setattr(runtime, "forward_verify", forward_verify)
    monkeypatch.setattr(runtime, "forward_decode", forward_decode)

    # One row per request: the row count of a plain decode step.
    x = (torch.randn(batch, HIDDEN, device="cuda") * 0.5).to(torch.bfloat16)
    metadata = _verify_step_metadata(cache, slots, [1] * batch, ragged=True)
    core = runtime._forward_impl(x, metadata, prequantized_input=(x, x))

    assert core.shape == (batch, H, K)
    ((x_uniform, num_steps, kwargs),) = calls
    assert num_steps == M + 1
    assert torch.equal(x_uniform, x.repeat_interleave(M + 1, dim=0))
    assert kwargs["output"] is None
    assert not kwargs["allow_prequantized_output"]
    assert kwargs["prequantized_input"] is None

    metadata = _verify_step_metadata(cache, slots, [2, 1, 2], ragged=True)
    assert not runtime.takes_prequantized_input(metadata.num_tokens, metadata)
    metadata.is_ragged_verify = False
    assert runtime.takes_prequantized_input(metadata.num_tokens, metadata)
