# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KDA runtime projection and speculative-verification parity.

The verify path must produce, for every step t, exactly the state and output
that t sequential single-token forward_decode calls would produce — the two
paths call the same FLA kernels with the same [B, 1] shapes, so agreement is
expected to near-bitwise tolerance. A real mismatch here means the verify
implementation (state threading, conv stepping, intermediate writes) is
wrong; e2e text divergence on truncated models alone does NOT indicate a bug
(batched MoE reduction order flips argmax on noise logits).

The fused prefill/decode projection paths must also match the
separate-projection reference for output and cache updates.

Needs 1 GPU + fla-core; runs with random weights (no checkpoint).
"""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("fla")

from kimi_kda_test_utils import get_production_decode_kernel_path

from tensorrt_llm._torch.modules.kimi_kda import KimiKDALinearAttention
from tensorrt_llm._torch.modules.kimi_kda.kimi_k3_mamba_metadata import KimiK3MambaMetadata
from tensorrt_llm._torch.modules.multi_stream_utils import with_multi_stream
from tensorrt_llm._torch.pyexecutor.device_copy import CopySite, DeviceCopyBuffer


class _Cfg:
    hidden_size = 256
    rms_norm_eps = 1e-6
    linear_attn_config = {
        "num_heads": 4,
        "head_dim": 64,
        "short_conv_kernel_size": 4,
        "use_full_rank_gate": True,
        "gate_lower_bound": None,
    }


class _K3Cfg:
    hidden_size = 768
    rms_norm_eps = 1e-6
    linear_attn_config = {
        "num_heads": 6,
        "head_dim": 128,
        "short_conv_kernel_size": 4,
        "use_full_rank_gate": True,
        "gate_lower_bound": -5.0,
    }


def test_forward_preserves_native_int32_state_indices(monkeypatch):
    attention = KimiKDALinearAttention(_Cfg(), layer_idx=0)
    state_indices = torch.tensor([3, 1], dtype=torch.int32)
    captured = {}

    def forward_decode(hidden_states, conv_pool, ssm_pool, slot_indices, *args, **kwargs):
        captured["slot_indices"] = slot_indices
        captured["ssm_state_indices"] = kwargs["ssm_state_indices"]
        return torch.zeros_like(hidden_states)

    monkeypatch.setattr(attention, "forward_decode", forward_decode)
    from tensorrt_llm._torch.modules.kimi_kda.kimi_k3_mamba_metadata import KDAVerifyMode

    layer_cache = SimpleNamespace(
        conv=torch.empty(4, 3 * attention.proj_size, attention.conv_size),
        temporal=torch.empty(
            4,
            attention.num_heads,
            attention.head_dim,
            attention.head_k_dim,
        ),
        kda_verify_mode=KDAVerifyMode.INTERMEDIATE,
    )
    metadata = SimpleNamespace(
        mamba_metadata=SimpleNamespace(
            state_indices=state_indices,
            replay_state_indices=state_indices,
            query_start_loc_long=torch.zeros(1, dtype=torch.long),
            kda_cu_seqlens=None,
            generation_state_indices=None,
            generation_replay_state_indices=None,
            generation_slot_pairs=None,
        ),
        num_contexts=0,
        num_ctx_tokens=0,
        num_tokens=2,
        seq_lens=torch.tensor([1, 1]),
        kv_cache_manager=SimpleNamespace(mamba_layer_cache=lambda _: layer_cache),
    )

    output = attention(torch.empty(2, _Cfg.hidden_size, dtype=torch.bfloat16), metadata)

    assert output.shape == (2, _Cfg.hidden_size)
    assert captured["slot_indices"].data_ptr() == state_indices.data_ptr()
    assert captured["ssm_state_indices"].data_ptr() == state_indices.data_ptr()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_forward_uses_metadata_aligned_generation_state_indices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attention = KimiKDALinearAttention(_Cfg(), layer_idx=0).cuda()
    captured: dict[str, torch.Tensor] = {}

    def forward_prefill(
        hidden_states: torch.Tensor, *args: object, **kwargs: object
    ) -> torch.Tensor:
        return torch.zeros_like(hidden_states)

    def forward_verify(
        hidden_states: torch.Tensor,
        num_steps: int,
        layer_cache: SimpleNamespace,
        conv_pool: torch.Tensor,
        ssm_pool: torch.Tensor,
        slot_indices: torch.Tensor,
        output: torch.Tensor | None = None,
        allow_prequantized_output: bool = False,
        replay_slot_indices: torch.Tensor | None = None,
        prequantized_input: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        captured["slot_indices"] = slot_indices
        captured["replay_slot_indices"] = replay_slot_indices
        return torch.zeros_like(hidden_states)

    monkeypatch.setattr(attention, "forward_prefill", forward_prefill)
    monkeypatch.setattr(attention, "forward_verify", forward_verify)
    from tensorrt_llm._torch.modules.kimi_kda.kimi_k3_mamba_metadata import KDAVerifyMode

    layer_cache = SimpleNamespace(
        conv=torch.empty(0, device="cuda"),
        temporal=torch.empty(0, device="cuda"),
        kda_verify_mode=KDAVerifyMode.FUSED_REPLAY,
    )

    class KdaCacheManager:
        kda_verify_mode = KDAVerifyMode.FUSED_REPLAY

        def __init__(self) -> None:
            self._state_indices_buffer = DeviceCopyBuffer(
                torch.tensor([9, 4], dtype=torch.int32, device="cuda"),
                site=CopySite.RECURRENT_STATE_INDICES,
            )

        def get_state_indices(self, request_ids: list[int], is_padding: list[bool]) -> torch.Tensor:
            return self._state_indices_buffer.tensor[: len(request_ids)]

        def mamba_layer_cache(self, layer_idx: int) -> SimpleNamespace:
            return layer_cache

    manager = KdaCacheManager()
    mamba_metadata = KimiK3MambaMetadata(max_batch_size=2, chunk_size=8, max_num_tokens=4)
    metadata = SimpleNamespace(
        num_contexts=1,
        num_ctx_tokens=1,
        num_tokens=4,
        seq_lens=torch.tensor([1, 1], dtype=torch.int),
        seq_lens_cuda=torch.tensor([1, 1], dtype=torch.int, device="cuda"),
        kv_cache_manager=manager,
        request_ids=[10, 11],
        kv_cache_params=SimpleNamespace(
            num_cached_tokens_per_seq=torch.tensor([0], dtype=torch.int),
        ),
    )
    mamba_metadata.prepare(metadata)
    metadata.mamba_metadata = mamba_metadata
    hidden_states = torch.empty(4, _Cfg.hidden_size, dtype=torch.bfloat16, device="cuda")
    generation_slice = mamba_metadata.state_indices[1:]
    aligned_indices = mamba_metadata.generation_state_indices

    assert generation_slice.data_ptr() % 16 != 0
    assert aligned_indices.data_ptr() % 16 == 0

    output = attention(hidden_states, metadata)

    assert output.shape == hidden_states.shape
    assert captured["slot_indices"].data_ptr() == aligned_indices.data_ptr()
    # Without replay slots of their own, the replay caches use the state slots.
    assert captured["replay_slot_indices"].data_ptr() == aligned_indices.data_ptr()
    torch.testing.assert_close(aligned_indices, generation_slice)


class _LayerCache:
    def __init__(self, slots, dim3, w, h, v, k, t_max, device, ssm_dtype=torch.float32):
        self.conv = torch.zeros(slots, dim3, w, dtype=torch.bfloat16, device=device)
        self.temporal = torch.zeros(slots, h, v, k, dtype=ssm_dtype, device=device)
        self.intermediate_conv_window = torch.zeros(
            slots, t_max, dim3, w, dtype=torch.bfloat16, device=device
        )
        # The cache manager allocates the scratch states in the pool's dtype.
        self.intermediate_ssm = torch.zeros(slots, t_max, h, v, k, dtype=ssm_dtype, device=device)
        from tensorrt_llm._torch.modules.kimi_kda.kimi_k3_mamba_metadata import KDAVerifyMode

        # This double drives the sequential-verify path, not the KDA
        # fused-replay path, so it has no kda_* replay caches.
        self.kda_verify_mode = KDAVerifyMode.INTERMEDIATE
        self.uniform_verify_steps = t_max


def _decode_metadata(layer_cache: SimpleNamespace, slot_indices: torch.Tensor) -> SimpleNamespace:
    batch = slot_indices.shape[0]
    state_indices = slot_indices.to(torch.int32)
    mamba_metadata = SimpleNamespace(
        state_indices=state_indices,
        replay_state_indices=state_indices,
        query_start_loc_long=torch.zeros(1, device=slot_indices.device, dtype=torch.long),
        kda_cu_seqlens=None,
        generation_state_indices=None,
        generation_replay_state_indices=None,
        generation_slot_pairs=None,
        _arange_buffer=torch.arange(batch + 1, device=slot_indices.device, dtype=torch.int32),
    )
    cache_manager = SimpleNamespace(mamba_layer_cache=lambda _: layer_cache)
    return SimpleNamespace(
        mamba_metadata=mamba_metadata,
        num_contexts=0,
        num_ctx_tokens=0,
        num_tokens=batch,
        seq_lens=torch.ones(batch, device=slot_indices.device, dtype=torch.int32),
        kv_cache_manager=cache_manager,
    )


def _prefill_metadata(
    layer_cache: SimpleNamespace, slot_indices: torch.Tensor, cu_seqlens: torch.Tensor
) -> SimpleNamespace:
    batch = slot_indices.shape[0]
    state_indices = slot_indices.to(torch.int32)
    mamba_metadata = SimpleNamespace(
        state_indices=state_indices,
        replay_state_indices=state_indices,
        query_start_loc=cu_seqlens.to(torch.int32),
        query_start_loc_long=cu_seqlens,
        has_initial_states=torch.zeros(batch, dtype=torch.bool, device=slot_indices.device),
        use_initial_states=False,
        kda_cu_seqlens=None,
        kda_cu_seqlens_cpu=None,
        kda_max_seqlen=int((cu_seqlens[1:] - cu_seqlens[:-1]).max()) if batch else 0,
        kda_seq_order=None,
        kda_cu_chunks=None,
        generation_state_indices=None,
        generation_replay_state_indices=None,
        generation_slot_pairs=None,
    )
    cache_manager = SimpleNamespace(mamba_layer_cache=lambda _: layer_cache)
    return SimpleNamespace(
        mamba_metadata=mamba_metadata,
        num_contexts=batch,
        num_ctx_tokens=int(cu_seqlens[-1]),
        num_tokens=int(cu_seqlens[-1]),
        seq_lens=cu_seqlens[1:] - cu_seqlens[:-1],
        kv_cache_manager=cache_manager,
    )


@torch.no_grad()
def test_kda_prefill_matches_reference():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")

    torch.manual_seed(0)
    device = "cuda"
    cfg = _K3Cfg()
    lin = cfg.linear_attn_config
    h = lin["num_heads"]
    head_dim = lin["head_dim"]
    d = h * head_dim
    w = lin["short_conv_kernel_size"]

    runtime = KimiKDALinearAttention(cfg, layer_idx=0).to(device)
    if get_production_decode_kernel_path(runtime) != "optimized":
        pytest.skip("needs an SM100/SM103 GPU")
    for param in runtime.parameters():
        if param.is_floating_point():
            torch.nn.init.normal_(param, std=0.02)

    reference = KimiKDALinearAttention(cfg, layer_idx=0).to(device)
    reference.load_state_dict(runtime.state_dict())
    reference._build_mtp_conv_weights()
    runtime.finalize_decode_weights()

    slots = 4
    slot_indices = torch.tensor([2, 0], device=device, dtype=torch.long)
    cu_seqlens = torch.tensor([0, 3, 5], device=device, dtype=torch.long)
    hidden_states = torch.randn(5, cfg.hidden_size, device=device, dtype=torch.bfloat16) * 0.05
    conv_seed = torch.randn(slots, 3 * d, w - 1, device=device, dtype=torch.bfloat16) * 0.02
    state_seed = (
        torch.randn(slots, h, head_dim, head_dim, device=device, dtype=torch.float32) * 0.01
    )

    from tensorrt_llm._torch.modules.kimi_kda.kimi_k3_mamba_metadata import KDAVerifyMode

    expected_cache = SimpleNamespace(
        conv=conv_seed.clone(),
        temporal=state_seed.clone(),
        kda_verify_mode=KDAVerifyMode.INTERMEDIATE,
    )
    expected = reference(hidden_states, _prefill_metadata(expected_cache, slot_indices, cu_seqlens))

    actual_cache = SimpleNamespace(
        conv=conv_seed.clone(),
        temporal=state_seed.clone(),
        kda_verify_mode=KDAVerifyMode.INTERMEDIATE,
    )
    actual = runtime(hidden_states, _prefill_metadata(actual_cache, slot_indices, cu_seqlens))

    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(actual_cache.conv, expected_cache.conv, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(actual_cache.temporal, expected_cache.temporal, rtol=2e-2, atol=2e-2)


@torch.no_grad()
@pytest.mark.parametrize("num_heads", [6, 8])
def test_kda_decode_matches_reference(num_heads):
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")

    torch.manual_seed(0)
    device = "cuda"
    cfg = _K3Cfg()
    cfg.linear_attn_config = {**cfg.linear_attn_config, "num_heads": num_heads}
    lin = cfg.linear_attn_config
    h = lin["num_heads"]
    head_dim = lin["head_dim"]
    d = h * head_dim
    w = lin["short_conv_kernel_size"]

    runtime = KimiKDALinearAttention(cfg, layer_idx=0, aux_stream=torch.cuda.Stream()).to(device)
    if get_production_decode_kernel_path(runtime) != "optimized":
        pytest.skip("needs an SM100/SM103 GPU")
    for param in runtime.parameters():
        if param.is_floating_point():
            torch.nn.init.normal_(param, std=0.02)

    reference = KimiKDALinearAttention(cfg, layer_idx=0).to(device)
    reference.load_state_dict(runtime.state_dict())
    runtime.finalize_decode_weights()
    assert runtime._qkvg_proj_weight is not None
    assert runtime._bfa_proj_weight is not None

    batch = 3
    slots = batch + 2
    slot_indices = torch.tensor([2, 0, 4], device=device, dtype=torch.long)
    hidden_states = torch.randn(batch, cfg.hidden_size, device=device, dtype=torch.bfloat16) * 0.05
    conv_seed = torch.randn(slots, 3 * d, w - 1, device=device, dtype=torch.bfloat16) * 0.02
    state_seed = (
        torch.randn(slots, h, head_dim, head_dim, device=device, dtype=torch.float32) * 0.01
    )

    from tensorrt_llm._torch.modules.kimi_kda.kimi_k3_mamba_metadata import KDAVerifyMode

    expected_cache = SimpleNamespace(
        conv=conv_seed.clone(),
        temporal=state_seed.clone(),
        kda_verify_mode=KDAVerifyMode.INTERMEDIATE,
    )
    expected = reference(hidden_states, _decode_metadata(expected_cache, slot_indices))

    actual_cache = SimpleNamespace(
        conv=conv_seed.clone(),
        temporal=state_seed.clone(),
        kda_verify_mode=KDAVerifyMode.INTERMEDIATE,
    )
    with with_multi_stream(True):
        actual = runtime(hidden_states, _decode_metadata(actual_cache, slot_indices))

    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(actual_cache.conv, expected_cache.conv, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(actual_cache.temporal, expected_cache.temporal, rtol=2e-4, atol=2e-4)
    untouched = torch.ones(slots, dtype=torch.bool, device=device)
    untouched[slot_indices] = False
    assert torch.equal(actual_cache.conv[untouched], expected_cache.conv[untouched])
    assert torch.equal(actual_cache.temporal[untouched], expected_cache.temporal[untouched])


def _make_verify_runtime(cfg, mode: str, t_steps: int, device: str):
    """The mixer set up for one verify ``mode``, and the scratch buffers' step count."""
    runtime = KimiKDALinearAttention(cfg, layer_idx=0).to(device)
    # dt_bias is torch.empty at construction and only filled by
    # load_weights(); with random weights it holds heap garbage, and a
    # NaN/Inf bit pattern poisons both paths identically (nvbug 6599150).
    torch.nn.init.normal_(runtime.dt_bias, std=0.1)
    t_max = t_steps
    if mode == "batched_fused_proj":
        # Fused projections feed the strided-section inputs of the one-launch
        # verify, and spare time slots exercise the scratch-buffer row stride.
        runtime.finalize_decode_weights()
        t_max = t_steps + 1
    if mode == "per_step":
        runtime._packed_conv_weight = None
    else:
        # The packed convolution weight selects the one-launch verify path.
        runtime._build_mtp_conv_weights()
    return runtime, t_max


@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("t_steps", [2, 3])
@pytest.mark.parametrize("mode", ["per_step", "batched", "batched_fused_proj"])
def test_kda_verify_matches_sequential_decode(batch, t_steps, mode):
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    torch.manual_seed(0)
    device = "cuda"
    cfg = _Cfg()
    lin = cfg.linear_attn_config
    h = lin["num_heads"]
    dim = h * lin["head_dim"]
    w = lin["short_conv_kernel_size"]

    runtime, t_max = _make_verify_runtime(cfg, mode, t_steps, device)
    slots = batch + 2  # non-trivial slot mapping
    cache = _LayerCache(slots, 3 * dim, w - 1, h, lin["head_dim"], lin["head_dim"], t_max, device)
    slot_indices = torch.arange(2, 2 + batch, device=device, dtype=torch.long)

    # Random-but-fixed starting state and inputs.
    torch.nn.init.normal_(cache.conv[2 : 2 + batch], std=0.02)
    torch.nn.init.normal_(cache.temporal[2 : 2 + batch], std=0.02)
    x = torch.randn(batch, t_steps, cfg.hidden_size, dtype=torch.bfloat16, device=device) * 0.1

    # --- Reference: t sequential in-place decodes on a cloned pool. ---
    ref_conv = cache.conv.clone()
    ref_ssm = cache.temporal.clone()
    ref_outs, ref_conv_steps, ref_ssm_steps = [], [], []
    for t in range(t_steps):
        core = runtime.forward_decode(x[:, t], ref_conv, ref_ssm, slot_indices)
        out = runtime._project_output(core)
        ref_outs.append(out)
        ref_conv_steps.append(ref_conv.index_select(0, slot_indices).clone())
        ref_ssm_steps.append(ref_ssm.index_select(0, slot_indices).clone())

    # --- Verify path: one call, intermediates into the scratch buffers. ---
    pristine_conv = cache.conv.clone()
    pristine_ssm = cache.temporal.clone()
    verify_core = torch.empty(
        batch * t_steps,
        h,
        lin["head_dim"],
        dtype=torch.bfloat16,
        device=device,
    )
    verify_result = runtime.forward_verify(
        x.reshape(batch * t_steps, cfg.hidden_size),
        t_steps,
        cache,
        cache.conv,
        cache.temporal,
        slot_indices,
        output=verify_core,
    )
    assert verify_result is verify_core
    out_verify = runtime._project_output(verify_core)

    # Live pools must be untouched by verification.
    torch.testing.assert_close(cache.conv, pristine_conv, rtol=0, atol=0)
    torch.testing.assert_close(cache.temporal, pristine_ssm, rtol=0, atol=0)

    out_verify = out_verify.reshape(batch, t_steps, cfg.hidden_size)
    for t in range(t_steps):
        torch.testing.assert_close(out_verify[:, t], ref_outs[t], rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(
            cache.intermediate_conv_window[:batch, t], ref_conv_steps[t], rtol=2e-2, atol=2e-2
        )
        torch.testing.assert_close(
            cache.intermediate_ssm[:batch, t], ref_ssm_steps[t], rtol=2e-2, atol=2e-2
        )


@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("t_steps", [2, 3])
@pytest.mark.parametrize("mode", ["per_step", "batched", "batched_fused_proj"])
@torch.no_grad()
def test_kda_verify_bf16_pool_rounds_only_the_written_states(batch, t_steps, mode):
    """A BF16 state pool verifies like an FP32 pool holding the same values.

    Every verify path reads the addressed rows into FP32 and carries the state
    from step to step in FP32, so each step's intermediate state is the FP32
    pool's, rounded once to BF16 when it is written: within one BF16 ulp of
    rounding the FP32 pool's state with torch (the one-launch kernel's store
    can round a tie the other way). Rounding between steps would move a large
    share of the later states off that rounding.

    The per-step path stages both pools into FP32 before its kernel, so its
    output is the FP32 pool's bit for bit. The one-launch path hands the pool
    rows to its recurrent kernel directly, and Triton compiles that kernel per
    state dtype with a different register layout for the state tile; its
    reductions can then round an output element differently.
    """
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    torch.manual_seed(0)
    device = "cuda"
    cfg = _Cfg()
    lin = cfg.linear_attn_config
    h, head_dim = lin["num_heads"], lin["head_dim"]
    dim = h * head_dim
    w = lin["short_conv_kernel_size"]
    runtime, t_max = _make_verify_runtime(cfg, mode, t_steps, device)
    slots = batch + 2
    shape = (slots, 3 * dim, w - 1, h, head_dim, head_dim, t_max, device)
    fp32_cache = _LayerCache(*shape, ssm_dtype=torch.float32)
    bf16_cache = _LayerCache(*shape, ssm_dtype=torch.bfloat16)
    slot_indices = torch.arange(2, 2 + batch, device=device, dtype=torch.long)
    conv_seed = torch.randn(batch, 3 * dim, w - 1, device=device) * 0.02
    state_seed = (torch.randn(batch, h, head_dim, head_dim, device=device) * 0.02).bfloat16()
    for cache in (fp32_cache, bf16_cache):
        cache.conv[2 : 2 + batch] = conv_seed.bfloat16()
        cache.temporal[2 : 2 + batch] = state_seed.to(cache.temporal.dtype)
    pristine_bf16_pool = bf16_cache.temporal.clone()
    x = torch.randn(batch * t_steps, cfg.hidden_size, dtype=torch.bfloat16, device=device) * 0.1

    def verify(cache):
        core = torch.empty(batch * t_steps, h, head_dim, dtype=torch.bfloat16, device=device)
        runtime.forward_verify(
            x, t_steps, cache, cache.conv, cache.temporal, slot_indices, output=core
        )
        return core

    fp32_core = verify(fp32_cache)
    bf16_core = verify(bf16_cache)

    if mode == "per_step":
        assert torch.equal(bf16_core, fp32_core)
    else:
        torch.testing.assert_close(bf16_core, fp32_core)
    written = bf16_cache.intermediate_ssm[:batch, :t_steps].float()
    rounded = fp32_cache.intermediate_ssm[:batch, :t_steps].bfloat16().float()
    torch.testing.assert_close(written, rounded, rtol=2**-7, atol=0)
    assert (written != rounded).float().mean() < 1e-4, "states differ beyond rounding ties"
    assert torch.equal(
        bf16_cache.intermediate_conv_window[:batch, :t_steps],
        fp32_cache.intermediate_conv_window[:batch, :t_steps],
    )
    assert torch.equal(bf16_cache.temporal, pristine_bf16_pool), "verify wrote the live pool"
