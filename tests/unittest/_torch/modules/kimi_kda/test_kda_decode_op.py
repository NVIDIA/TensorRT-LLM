# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Parity tests for the optimized Kimi K3 KDA decode op."""

import copy
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("fla")

from kimi_kda_test_utils import (  # noqa: E402
    KimiKDAReference,
    KimiKDATestCachedState,
    get_production_decode_kernel_path,
)

from tensorrt_llm._torch.modules.kimi_kda import KimiKDALinearAttention, _kda_decode  # noqa: E402
from tensorrt_llm._torch.modules.kimi_kda._kda_kernels import (  # noqa: E402
    is_kda_optimized_supported,
)

# 73: deliberately odd and > 64 to cover non-power-of-two batched decode.
BATCH_SIZE = 73
NUM_HEADS = 96
HEAD_DIM = 128
CONV_KERNEL_SIZE = 4
HIDDEN_SIZE = 7168


def _has_supported_gpu() -> bool:
    # Defer to the predicate the runtime actually dispatches on rather than
    # restating its capability set. It accepts SM100/SM103 only; SM107 takes
    # the FLA fallback in KDAKernelDispatch, so admitting it here would run
    # these parity assertions against the unoptimized path.
    if not torch.cuda.is_available():
        return False
    return is_kda_optimized_supported()


pytestmark = pytest.mark.skipif(
    not _has_supported_gpu(),
    reason="KDA optimized decode kernels require Blackwell SM100/SM103",
)


def _make_attention_pair(
    *,
    finalize_decode_weights: bool = True,
    num_heads: int = NUM_HEADS,
    use_full_rank_gate: bool = True,
) -> tuple[KimiKDALinearAttention, KimiKDAReference]:
    common = {
        "hidden_size": HIDDEN_SIZE,
        "num_heads": num_heads,
        "head_dim": HEAD_DIM,
        "conv_kernel_size": CONV_KERNEL_SIZE,
        "use_full_rank_gate": use_full_rank_gate,
        "gate_lower_bound": -5.0,
        "rms_norm_eps": 1e-5,
        "dtype": torch.bfloat16,
    }
    cfg = SimpleNamespace(
        hidden_size=HIDDEN_SIZE,
        rms_norm_eps=common["rms_norm_eps"],
        linear_attn_config={
            "num_heads": num_heads,
            "head_dim": HEAD_DIM,
            "short_conv_kernel_size": CONV_KERNEL_SIZE,
            "use_full_rank_gate": common["use_full_rank_gate"],
            "gate_lower_bound": common["gate_lower_bound"],
        },
    )
    optimized = KimiKDALinearAttention(cfg, layer_idx=0).to("cuda")
    with torch.no_grad():
        optimized.dt_bias.zero_()
    reference = KimiKDAReference(**common).to("cuda")
    reference.load_state_dict(optimized.state_dict())
    if finalize_decode_weights:
        optimized.finalize_decode_weights()

    assert get_production_decode_kernel_path(optimized) == "optimized"
    return optimized, reference


def _make_cache(
    batch_size: int = BATCH_SIZE, *, num_heads: int = NUM_HEADS
) -> KimiKDATestCachedState:
    projection_size = num_heads * HEAD_DIM
    return KimiKDATestCachedState(
        conv_state_q=(
            torch.randn(
                batch_size,
                projection_size,
                CONV_KERNEL_SIZE,
                dtype=torch.bfloat16,
                device="cuda",
            )
            * 0.05
        ),
        conv_state_k=(
            torch.randn(
                batch_size,
                projection_size,
                CONV_KERNEL_SIZE,
                dtype=torch.bfloat16,
                device="cuda",
            )
            * 0.05
        ),
        conv_state_v=(
            torch.randn(
                batch_size,
                projection_size,
                CONV_KERNEL_SIZE,
                dtype=torch.bfloat16,
                device="cuda",
            )
            * 0.05
        ),
        recurrent_state=(
            torch.randn(
                batch_size,
                num_heads,
                HEAD_DIM,
                HEAD_DIM,
                dtype=torch.float32,
                device="cuda",
            )
            * 0.05
        ),
    )


def _run_production_decode(
    attention: KimiKDALinearAttention,
    hidden_states: torch.Tensor,
    initial_cache: KimiKDATestCachedState,
    *,
    conv_pool: torch.Tensor | None = None,
    state_pool: torch.Tensor | None = None,
    slot_indices: torch.Tensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    include_metadata: bool = True,
) -> tuple[torch.Tensor, KimiKDATestCachedState]:
    batch_size = hidden_states.shape[0]
    projection_size = attention.proj_size
    if slot_indices is None:
        slot_indices = torch.arange(batch_size, device="cuda", dtype=torch.long)
    if conv_pool is None:
        conv_pool = torch.cat(
            [
                initial_cache.conv_state_q[:, :, 1:],
                initial_cache.conv_state_k[:, :, 1:],
                initial_cache.conv_state_v[:, :, 1:],
            ],
            dim=1,
        ).clone()
    if state_pool is None:
        state_pool = initial_cache.recurrent_state.clone()

    metadata = (
        SimpleNamespace(
            _arange_buffer=torch.arange(batch_size + 1, device="cuda", dtype=torch.int32)
        )
        if include_metadata
        else None
    )
    core = attention.forward_decode(
        hidden_states.squeeze(1),
        conv_pool,
        state_pool,
        slot_indices,
        metadata,
        ssm_state_indices=ssm_state_indices,
    )
    output = attention._project_output(core)
    selected_conv = conv_pool.index_select(0, slot_indices)
    return output.unsqueeze(1), KimiKDATestCachedState(
        conv_state_q=torch.cat(
            [initial_cache.conv_state_q[:, :, 1:2], selected_conv[:, :projection_size]], dim=-1
        ),
        conv_state_k=torch.cat(
            [
                initial_cache.conv_state_k[:, :, 1:2],
                selected_conv[:, projection_size : 2 * projection_size],
            ],
            dim=-1,
        ),
        conv_state_v=torch.cat(
            [initial_cache.conv_state_v[:, :, 1:2], selected_conv[:, 2 * projection_size :]],
            dim=-1,
        ),
        recurrent_state=state_pool.index_select(0, slot_indices),
    )


def _assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    actual_float = actual.float()
    expected_float = expected.float()
    cosine = torch.nn.functional.cosine_similarity(
        actual_float.flatten(), expected_float.flatten(), dim=0
    ).item()
    relative_l2 = ((actual_float - expected_float).norm() / (expected_float.norm() + 1e-12)).item()
    assert cosine > 0.999
    assert relative_l2 < 3e-2


@torch.no_grad()
@pytest.mark.parametrize("num_heads", [16, 64])
def test_low_rank_gate_projections_match_unfused_linears(num_heads: int) -> None:
    """Check each gate before nonlinearities can hide projection-layout errors."""
    torch.manual_seed(31)
    optimized, reference = _make_attention_pair(num_heads=num_heads, use_full_rank_gate=False)
    hidden = torch.randn(2, 5, HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16)
    beta, forget_gate, output_gate = optimized._project_gate_inputs(hidden)
    expected = (
        reference.b_proj(hidden),
        reference.f_b_proj(reference.f_a_proj(hidden)),
        reference.g_b_proj(reference.g_a_proj(hidden)),
    )
    for actual, wanted in zip((beta, forget_gate, output_gate), expected):
        torch.testing.assert_close(actual, wanted, rtol=0.02, atol=0.002)


@torch.no_grad()
@pytest.mark.parametrize("batch_size", [1, BATCH_SIZE])
@pytest.mark.parametrize(
    ("num_heads", "use_full_rank_gate"),
    [(NUM_HEADS, True), (16, False), (64, False)],
    ids=["full-rank", "low-rank-h16", "low-rank-h64"],
)
def test_optimized_decode_matches_fla_reference(
    batch_size: int, num_heads: int, use_full_rank_gate: bool
) -> None:
    torch.manual_seed(0)
    optimized, reference = _make_attention_pair(
        num_heads=num_heads, use_full_rank_gate=use_full_rank_gate
    )
    hidden_states = (
        torch.randn(
            batch_size,
            1,
            HIDDEN_SIZE,
            dtype=torch.bfloat16,
            device="cuda",
        )
        * 0.05
    )
    initial_cache = _make_cache(batch_size, num_heads=num_heads)

    actual_output, actual_cache = _run_production_decode(
        optimized,
        hidden_states,
        copy.deepcopy(initial_cache),
        ssm_state_indices=torch.arange(batch_size, device="cuda", dtype=torch.int32),
    )
    assert optimized._o_dense is not None, "decode must exercise the fused kernel"
    expected_output, expected_cache = reference.forward_decode(
        hidden_states, copy.deepcopy(initial_cache)
    )

    _assert_close(actual_output, expected_output)
    _assert_close(actual_cache.recurrent_state, expected_cache.recurrent_state)
    _assert_close(actual_cache.conv_state_q, expected_cache.conv_state_q)
    _assert_close(actual_cache.conv_state_k, expected_cache.conv_state_k)
    _assert_close(actual_cache.conv_state_v, expected_cache.conv_state_v)


@torch.no_grad()
@pytest.mark.parametrize(
    ("fallback_case", "batch_size"),
    (
        ("unfused-projections", 1),
        ("unfused-projections", BATCH_SIZE),
        ("missing-metadata", 1),
        ("capture-before-staging", 1),
    ),
    ids=(
        "unfused-projections-b1",
        "unfused-projections-odd-large-batch",
        "missing-metadata",
        "capture-before-staging",
    ),
)
def test_decode_fallback_matches_fla_reference(monkeypatch, fallback_case, batch_size):
    """Cover missing fused projections/metadata and capture-safe staging fallback."""
    torch.manual_seed(2)
    finalize_weights = fallback_case != "unfused-projections"
    optimized, reference = _make_attention_pair(finalize_decode_weights=finalize_weights)
    if fallback_case == "capture-before-staging":
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    hidden_states = (
        torch.randn(
            batch_size,
            1,
            HIDDEN_SIZE,
            dtype=torch.bfloat16,
            device="cuda",
        )
        * 0.05
    )
    initial_cache = _make_cache(batch_size)
    actual_output, actual_cache = _run_production_decode(
        optimized,
        hidden_states,
        copy.deepcopy(initial_cache),
        include_metadata=fallback_case != "missing-metadata",
    )
    expected_output, expected_cache = reference.forward_decode(
        hidden_states, copy.deepcopy(initial_cache)
    )

    _assert_close(actual_output, expected_output)
    _assert_close(actual_cache.recurrent_state, expected_cache.recurrent_state)
    _assert_close(actual_cache.conv_state_q, expected_cache.conv_state_q)
    _assert_close(actual_cache.conv_state_k, expected_cache.conv_state_k)
    _assert_close(actual_cache.conv_state_v, expected_cache.conv_state_v)


@torch.no_grad()
@pytest.mark.parametrize(
    ("batch_size", "slot_gap"),
    [(3, 0), (3, 4096), (1, 0)],
    ids=["many-dense-pool", "many-strided-pool", "compact-dense-pool"],
)
def test_optimized_decode_updates_indexed_recurrent_state_pool_in_place(
    batch_size: int,
    slot_gap: int,
) -> None:
    torch.manual_seed(1)
    optimized, _ = _make_attention_pair()
    hidden_states = (
        torch.randn(
            batch_size,
            1,
            HIDDEN_SIZE,
            dtype=torch.bfloat16,
            device="cuda",
        )
        * 0.05
    )
    initial_cache = _make_cache(batch_size)

    local_output, local_cache = _run_production_decode(
        optimized, hidden_states, copy.deepcopy(initial_cache)
    )

    slots = batch_size + 3
    slot_indices = torch.arange(
        slots - 1,
        slots - batch_size - 1,
        -1,
        dtype=torch.int32,
        device="cuda",
    )
    dense_slot_stride = NUM_HEADS * HEAD_DIM * HEAD_DIM
    state_storage = torch.randn(
        slots * (dense_slot_stride + slot_gap),
        dtype=torch.float32,
        device="cuda",
    )
    state_pool = state_storage.as_strided(
        (slots, NUM_HEADS, HEAD_DIM, HEAD_DIM),
        (dense_slot_stride + slot_gap, HEAD_DIM * HEAD_DIM, HEAD_DIM, 1),
    )
    state_pool.mul_(0.2)
    assert state_pool.is_contiguous() is (slot_gap == 0)
    state_pool.index_copy_(0, slot_indices.long(), initial_cache.recurrent_state)
    unselected_indices = torch.arange(3, device="cuda")
    unselected_before = state_pool.index_select(0, unselected_indices).clone()
    conv_pool = torch.randn(
        slots,
        3 * NUM_HEADS * HEAD_DIM,
        CONV_KERNEL_SIZE - 1,
        dtype=torch.bfloat16,
        device="cuda",
    )
    conv_pool.index_copy_(
        0,
        slot_indices.long(),
        torch.cat(
            [
                initial_cache.conv_state_q[:, :, 1:],
                initial_cache.conv_state_k[:, :, 1:],
                initial_cache.conv_state_v[:, :, 1:],
            ],
            dim=1,
        ),
    )

    indexed_output, indexed_cache = _run_production_decode(
        optimized,
        hidden_states,
        initial_cache,
        conv_pool=conv_pool,
        state_pool=state_pool,
        slot_indices=slot_indices.long(),
        ssm_state_indices=slot_indices,
    )

    torch.testing.assert_close(indexed_output, local_output, rtol=0, atol=0)
    torch.testing.assert_close(
        indexed_cache.recurrent_state,
        local_cache.recurrent_state,
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        state_pool.index_select(0, unselected_indices),
        unselected_before,
        rtol=0,
        atol=0,
    )


def _make_direct_decode_args(
    batch_size: int,
    num_heads: int,
    *,
    indexed_state: bool,
) -> dict:
    device = torch.device("cuda")
    projection_size = num_heads * HEAD_DIM
    slots = batch_size + 1 if indexed_state else batch_size
    state = torch.zeros(
        slots,
        num_heads,
        HEAD_DIM,
        HEAD_DIM,
        dtype=torch.float32,
        device=device,
    )
    indices = (
        torch.arange(1, batch_size + 1, dtype=torch.int32, device=device) if indexed_state else None
    )
    return {
        "x_q": torch.randn(1, batch_size, num_heads, HEAD_DIM, dtype=torch.bfloat16, device=device)
        * 0.01,
        "x_k": torch.randn(1, batch_size, num_heads, HEAD_DIM, dtype=torch.bfloat16, device=device)
        * 0.01,
        "x_v": torch.randn(1, batch_size, num_heads, HEAD_DIM, dtype=torch.bfloat16, device=device)
        * 0.01,
        "w_q_t": torch.randn(
            CONV_KERNEL_SIZE,
            projection_size,
            dtype=torch.bfloat16,
            device=device,
        )
        * 0.01,
        "w_k_t": torch.randn(
            CONV_KERNEL_SIZE,
            projection_size,
            dtype=torch.bfloat16,
            device=device,
        )
        * 0.01,
        "w_v_t": torch.randn(
            CONV_KERNEL_SIZE,
            projection_size,
            dtype=torch.bfloat16,
            device=device,
        )
        * 0.01,
        "bias_q": None,
        "bias_k": None,
        "bias_v": None,
        "cs_q": torch.zeros(
            batch_size,
            projection_size,
            CONV_KERNEL_SIZE - 1,
            dtype=torch.bfloat16,
            device=device,
        ),
        "cs_k": torch.zeros(
            batch_size,
            projection_size,
            CONV_KERNEL_SIZE - 1,
            dtype=torch.bfloat16,
            device=device,
        ),
        "cs_v": torch.zeros(
            batch_size,
            projection_size,
            CONV_KERNEL_SIZE - 1,
            dtype=torch.bfloat16,
            device=device,
        ),
        "A_log": torch.zeros(num_heads, dtype=torch.float32, device=device),
        "g": torch.zeros(1, batch_size, num_heads, HEAD_DIM, dtype=torch.bfloat16, device=device),
        "dt_bias": torch.zeros(projection_size, dtype=torch.float32, device=device),
        "beta": torch.zeros(1, batch_size, num_heads, dtype=torch.bfloat16, device=device),
        "state": state,
        "onorm_g": torch.zeros(
            1, batch_size, num_heads, HEAD_DIM, dtype=torch.bfloat16, device=device
        ),
        "onorm_weight": torch.ones(HEAD_DIM, dtype=torch.float32, device=device),
        "out": torch.empty(
            batch_size,
            1,
            num_heads,
            HEAD_DIM,
            dtype=torch.bfloat16,
            device=device,
        ),
        "ssm_state_indices": indices,
        "lower_bound": -5.0,
    }


@torch.no_grad()
@pytest.mark.parametrize("num_heads", [2, 32], ids=["compact-heads", "many-heads"])
def test_decode_reads_row_strided_projection_slices(num_heads: int) -> None:
    """Fused-projection views match packed inputs with direct W-1 updates."""
    torch.manual_seed(2)
    batch_size = 5
    args = _make_direct_decode_args(batch_size, num_heads, indexed_state=True)
    projection_size = num_heads * HEAD_DIM
    slots = args["state"].shape[0]
    initial_conv_pool = torch.randn(
        slots,
        3 * projection_size,
        CONV_KERNEL_SIZE - 1,
        dtype=torch.bfloat16,
        device="cuda",
    )
    for name in ("g", "beta", "onorm_g"):
        args[name].normal_(std=0.01)

    def clone_args(conv_pool: torch.Tensor) -> dict:
        cloned = {
            name: value.clone() if isinstance(value, torch.Tensor) else value
            for name, value in args.items()
            if name not in ("cs_q", "cs_k", "cs_v")
        }
        cloned.update(
            cs_q=conv_pool[:, :projection_size],
            cs_k=conv_pool[:, projection_size : 2 * projection_size],
            cs_v=conv_pool[:, 2 * projection_size :],
            update_conv_cache=True,
        )
        return cloned

    packed_conv_pool = initial_conv_pool.clone()
    packed_args = clone_args(packed_conv_pool)
    packed_output = _kda_decode.run_kda_decode_fusion_cuda(**packed_args)

    # One wide row exercises every supported per-token row stride at once.
    row_width = 5 * projection_size + num_heads
    projection = torch.empty(
        batch_size,
        row_width,
        dtype=torch.bfloat16,
        device="cuda",
    )
    for section, name in enumerate(("x_q", "x_k", "x_v", "onorm_g", "g")):
        projection[:, section * projection_size : (section + 1) * projection_size] = args[
            name
        ].view(batch_size, projection_size)
    projection[:, 5 * projection_size :] = args["beta"].view(batch_size, num_heads)

    qkvg = (
        projection[:, : 4 * projection_size]
        .unflatten(-1, (4, num_heads, HEAD_DIM))
        .permute(1, 0, 2, 3)
    )
    strided_g = (
        projection[:, 4 * projection_size : 5 * projection_size]
        .unflatten(-1, (num_heads, HEAD_DIM))
        .unsqueeze(0)
    )
    strided_beta = projection[:, 5 * projection_size :].unsqueeze(0)
    assert not qkvg[0:1].is_contiguous()
    assert not strided_g.is_contiguous()
    assert not strided_beta.is_contiguous()

    strided_conv_pool = initial_conv_pool.clone()
    strided_args = clone_args(strided_conv_pool)
    strided_args.update(
        x_q=qkvg[0:1],
        x_k=qkvg[1:2],
        x_v=qkvg[2:3],
        onorm_g=qkvg[3:4],
        g=strided_g,
        beta=strided_beta,
    )
    strided_output = _kda_decode.run_kda_decode_fusion_cuda(**strided_args)

    torch.testing.assert_close(strided_output, packed_output, rtol=0, atol=0)
    torch.testing.assert_close(strided_args["state"], packed_args["state"], rtol=0, atol=0)
    torch.testing.assert_close(strided_conv_pool, packed_conv_pool, rtol=0, atol=0)
    torch.testing.assert_close(strided_conv_pool[0], initial_conv_pool[0], rtol=0, atol=0)


@torch.no_grad()
@pytest.mark.parametrize(
    ("num_heads", "batch_size", "indexed_state"),
    [
        (2, 1, False),
        (96, 1, True),
        (64, 1, False),
        (64, 2, True),
        (64, 3, True),
    ],
)
def test_kda_decode_is_cuda_graph_safe(
    num_heads: int,
    batch_size: int,
    indexed_state: bool,
) -> None:
    args = _make_direct_decode_args(
        batch_size,
        num_heads,
        indexed_state=indexed_state,
    )
    expected_args = {
        name: value.clone() if isinstance(value, torch.Tensor) else value
        for name, value in args.items()
    }
    expected_output = _kda_decode.run_kda_decode_fusion_cuda(**expected_args)

    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        captured_output = _kda_decode.run_kda_decode_fusion_cuda(**args)
    graph.replay()
    torch.cuda.synchronize()
    assert captured_output is args["out"]
    torch.testing.assert_close(captured_output, expected_output, rtol=0, atol=0)
    torch.testing.assert_close(args["state"], expected_args["state"], rtol=0, atol=0)


@torch.no_grad()
def test_kda_decode_shares_batch_sized_o_dense_across_layers(monkeypatch) -> None:
    """Multiple KDA layers share one max_batch_size-sized decode buffer via mamba_metadata
    instead of each allocating a conv_pool.shape[0]-sized tensor."""
    from tensorrt_llm._torch.modules.kimi_kda.kimi_k3_mamba_metadata import KimiK3MambaMetadata

    torch.manual_seed(7)
    layer0, _ = _make_attention_pair(num_heads=NUM_HEADS, use_full_rank_gate=True)
    layer1, _ = _make_attention_pair(num_heads=NUM_HEADS, use_full_rank_gate=True)

    max_batch_size = 4
    pool_slots = 8
    batch_size = 2
    metadata = KimiK3MambaMetadata(max_batch_size=max_batch_size, chunk_size=128, max_num_tokens=64)

    # First touch under stream capture must return None without caching a graph-private buffer.
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        assert (
            metadata.get_shared_decode_output_buffer(
                batch_size, NUM_HEADS, HEAD_DIM, dtype=torch.bfloat16, device=torch.device("cuda")
            )
            is None
        )
        assert not metadata._shared_decode_out_buffers

    hidden = torch.randn(batch_size, HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda") * 0.05
    conv_pool = torch.zeros(
        pool_slots,
        3 * NUM_HEADS * HEAD_DIM,
        CONV_KERNEL_SIZE - 1,
        dtype=torch.bfloat16,
        device="cuda",
    )
    state_pool = torch.zeros(
        pool_slots,
        NUM_HEADS,
        HEAD_DIM,
        HEAD_DIM,
        dtype=torch.float32,
        device="cuda",
    )
    slots = torch.tensor([7, 1], dtype=torch.int32, device="cuda")

    out0 = layer0.forward_decode(
        hidden, conv_pool, state_pool, slots.long(), metadata, ssm_state_indices=slots
    )
    out1 = layer1.forward_decode(
        hidden, conv_pool, state_pool, slots.long(), metadata, ssm_state_indices=slots
    )
    assert out0.shape == (batch_size, NUM_HEADS, HEAD_DIM)
    assert out1.shape == (batch_size, NUM_HEADS, HEAD_DIM)
    assert layer0._o_dense is not None
    assert layer0._o_dense is layer1._o_dense, "KDA layers must share one decode output buffer"
    assert layer0._o_dense.shape == (max_batch_size, 1, NUM_HEADS, HEAD_DIM), (
        f"Expected max_batch_size={max_batch_size} rows, not pool_slots={pool_slots}: "
        f"got {layer0._o_dense.shape}"
    )

    with pytest.raises(AssertionError, match="reallocating would corrupt"):
        metadata.get_shared_decode_output_buffer(
            max_batch_size + 1,
            NUM_HEADS,
            HEAD_DIM,
            dtype=torch.bfloat16,
            device=torch.device("cuda"),
        )
