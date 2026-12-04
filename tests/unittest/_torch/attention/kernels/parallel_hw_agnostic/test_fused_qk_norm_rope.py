# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from tensorrt_llm._torch.attention.backends.interface import RopeParams
from tensorrt_llm._torch.attention.rotary_embedding import MRotaryEmbedding, RotaryEmbedding
from tensorrt_llm._torch.modules.rms_norm import RMSNorm


@pytest.mark.cpu_only
@pytest.mark.parametrize("producer", ["norm_rope", "main_kv", "horizontal"])
def test_fp8_producer_meta_keeps_dynamic_num_tokens(producer: str) -> None:
    """All FP8 fake kernels must retain the symbolic token dimension."""
    with FakeTensorMode(shape_env=ShapeEnv()) as mode:
        num_tokens = mode.shape_env.create_unbacked_symint()
        qkv = torch.empty((num_tokens, 1280), dtype=torch.bfloat16)
        positions = torch.empty((num_tokens,), dtype=torch.int32)
        slots = torch.empty((num_tokens,), dtype=torch.int32)
        weight = torch.empty(128, dtype=torch.bfloat16)
        kv_cache = torch.empty((2, 2, 1, 128, 128), dtype=torch.float8_e4m3fn)
        if producer == "norm_rope":
            output = torch.ops.trtllm.fused_qk_norm_rope_to_fp8(
                qkv,
                8,
                1,
                1,
                128,
                64,
                1e-5,
                weight,
                weight,
                10000.0,
                True,
                positions,
                1.0,
                0.0,
                0.0,
                1.0,
                True,
                True,
                False,
                0,
                0,
            )
            outputs, tails = [output], [(1280,)]
        elif producer == "main_kv":
            output = torch.ops.trtllm.minimax_m3_fp8_qk_norm_rope_kv_insert(
                qkv,
                kv_cache,
                slots,
                8,
                1,
                1,
                128,
                64,
                1e-5,
                weight,
                weight,
                10000.0,
                True,
                positions,
            )
            outputs, tails = [output], [(8, 128)]
        else:
            packed = torch.empty((num_tokens, 1536), dtype=torch.bfloat16)
            index_cache = torch.empty((2, 1, 128, 128), dtype=torch.float8_e4m3fn)
            rope = torch.empty((16, 2, 32), dtype=torch.float32)
            outputs = torch.ops.trtllm.minimax_m3_fp8_qkv_indexer_norm_rope_kv_insert(
                packed,
                kv_cache,
                index_cache,
                slots,
                8,
                1,
                1,
                128,
                64,
                1e-5,
                weight,
                weight,
                weight,
                weight,
                rope,
                positions,
            )
            tails = [(8, 128), (1, 128)]

    for output, tail in zip(outputs, tails):
        assert isinstance(output.shape[0], torch.SymInt)
        assert output.shape[0].node.expr == num_tokens.node.expr
        assert output.shape[1:] == tail
        assert output.dtype == torch.float8_e4m3fn


@torch.inference_mode()
def torch_ref_rms_norm_rope(
    qkv,
    num_heads_q,
    num_heads_k,
    num_heads_v,
    head_dim,
    rotary_dim,
    eps,
    q_weight,
    k_weight,
    base,
    is_neox,
    position_ids,
    use_gemma=False,
):
    """
    PyTorch reference implementation of RMSNorm+RoPE for verification.

    Uses TensorRT-LLM's own RMSNorm and RotaryEmbedding modules to ensure consistency
    with the expected behavior of the fused kernel.

    Args:
        qkv: Combined QKV tensor of shape [num_tokens, hidden_size]
        num_heads_q: Number of query heads
        num_heads_k: Number of key heads
        num_heads_v: Number of value heads (unused for normalization/RoPE but needed for tensor splitting)
        head_dim: Dimension of each head
        rotary_dim: Dimension for RoPE
        eps: Epsilon value for RMS normalization
        q_weight: RMSNorm weights for query [head_dim]
        k_weight: RMSNorm weights for key [head_dim]
        base: Base value for RoPE calculations
        is_neox: Whether to use NeoX style RoPE
        position_ids: Position IDs for RoPE of shape [num_tokens]
        use_gemma: Whether QK norm is Gemma-style RMSNorm (scale by (1 + weight))

    Returns:
        Combined tensor with Q and K parts normalized and RoPE applied
    """
    # Get input shape information
    num_tokens = qkv.shape[0]
    hidden_size = qkv.shape[1]

    # Calculate dimensions for Q, K, V segments
    q_size = num_heads_q * head_dim
    k_size = num_heads_k * head_dim
    v_size = num_heads_v * head_dim

    # Verify dimensions match
    assert hidden_size == q_size + k_size + v_size, (
        f"Hidden size {hidden_size} doesn't match Q+K+V dimensions {q_size + k_size + v_size}"
    )

    # Split the tensor into Q, K, V parts
    q = qkv[:, :q_size]
    k = qkv[:, q_size : q_size + k_size]
    v = qkv[:, q_size + k_size :]

    # Create and apply RMSNorm modules with custom weights
    q_norm = (
        RMSNorm(hidden_size=head_dim, eps=eps, use_gemma=use_gemma).to(qkv.device).to(qkv.dtype)
    )
    k_norm = (
        RMSNorm(hidden_size=head_dim, eps=eps, use_gemma=use_gemma).to(qkv.device).to(qkv.dtype)
    )

    # Set the weights to the provided weights
    q_norm.weight.data.copy_(q_weight)
    k_norm.weight.data.copy_(k_weight)

    # Apply RMSNorm to Q and K
    q_normalized = q_norm(q.reshape(num_tokens * num_heads_q, head_dim)).reshape(num_tokens, q_size)
    k_normalized = k_norm(k.reshape(num_tokens * num_heads_k, head_dim)).reshape(num_tokens, k_size)

    # Create and apply RotaryEmbedding module
    rope_params = RopeParams(
        dim=rotary_dim,  # Set the rotary dimension
        theta=base,  # Base value for RoPE calculations
        max_positions=8192,  # Large enough for any reasonable hidden size
    )
    rotary_emb = RotaryEmbedding(rope_params=rope_params, head_dim=head_dim, is_neox=is_neox).to(
        qkv.device
    )

    # Apply RoPE to the normalized Q and K
    [q_rope, k_rope] = rotary_emb(position_ids, [q_normalized, k_normalized])

    # Combine Q, K, V back together
    result = torch.cat([q_rope, k_rope, v], dim=1)

    return result


head_dims = [64, 128]
# (Q heads, K heads, V heads)
num_heads_groups = [
    (16, 8, 8),  # Qwen3-0.6B, Qwen3-1.7B
    (32, 8, 8),  # Qwen3-4B, Qwen3-8B, Qwen3-30B-A3B
    (40, 8, 8),  # Qwen3-14B
    (64, 8, 8),  # Qwen3-32B, Qwen3-235B-A22B
    (24, 8, 8),  # GLM 4.6
]
num_tokens_list = [1, 3, 8, 32, 256]
is_neox_list = [False, True]
partial_rotary_factor_list = [1.0, 0.5]
dtypes = [torch.bfloat16, torch.float16]


@pytest.mark.parametrize("head_dim", head_dims)
@pytest.mark.parametrize("num_heads_group", num_heads_groups)
@pytest.mark.parametrize("num_tokens", num_tokens_list)
@pytest.mark.parametrize("is_neox", is_neox_list)
@pytest.mark.parametrize("dtype", dtypes)
@pytest.mark.parametrize("partial_rotary_factor", partial_rotary_factor_list)
def test_fused_qk_norm_rope(
    head_dim, num_heads_group, num_tokens, partial_rotary_factor, is_neox, dtype
):
    """
    Test the fused QK RMSNorm + RoPE operation with various configurations.

    This test verifies that the fused kernel correctly applies:
    1. RMSNorm to both query (Q) and key (K) portions of the QKV tensor
    2. Rotary Position Embeddings (RoPE) to the normalized Q and K
    3. Leaves the value (V) portion unchanged

    Args:
        head_dim: Dimension of each attention head
        num_heads_group: Tuple of (num_heads_q, num_heads_k, num_heads_v)
        num_tokens: Number of tokens to process
        dtype: Data type (float16 or bfloat16)
    """
    device = "cuda"
    torch_dtype = dtype

    # Unpack head counts
    num_heads_q, num_heads_k, num_heads_v = num_heads_group

    # Calculate total hidden dimension
    hidden_size = (num_heads_q + num_heads_k + num_heads_v) * head_dim

    # Generate random inputs directly as 2D [num_tokens, hidden_size]
    torch.random.manual_seed(0)
    qkv = torch.randn(num_tokens, hidden_size, dtype=torch_dtype, device=device)
    qkv_copy = qkv.clone()

    # Generate position IDs with +100 offset to test decoding scenarios
    position_ids = torch.arange(num_tokens, dtype=torch.int32, device=device) + 100

    # Generate random weights for RMSNorm
    q_weight = torch.randn(head_dim, dtype=torch_dtype, device=device) * 5.0
    k_weight = torch.randn(head_dim, dtype=torch_dtype, device=device) * 5.0

    # Set RMSNorm and RoPE parameters
    eps = 1e-5
    base = 10000.0

    factor, low, high, attention_factor = 1.0, 0, 0, 1.0
    rotary_dim = int(head_dim * partial_rotary_factor)
    # Run the custom fusedQKNormRope operation
    torch.ops.trtllm.fused_qk_norm_rope(
        qkv,
        num_heads_q,
        num_heads_k,
        num_heads_v,
        head_dim,
        rotary_dim,
        eps,
        q_weight,
        k_weight,
        base,
        is_neox,
        position_ids,
        factor,
        low,
        high,
        attention_factor,
        True,
        False,  # use_gemma (standard RMSNorm reference below)
        False,  # use_mrope (plain RoPE)
        0,  # mrope_section1 (unused when use_mrope=False)
        0,  # mrope_section2
    )
    output = qkv  # This op is inplace

    # Compute reference output using TensorRT LLM modules
    ref_output = torch_ref_rms_norm_rope(
        qkv_copy,
        num_heads_q,
        num_heads_k,
        num_heads_v,
        head_dim,
        rotary_dim,
        eps,
        q_weight,
        k_weight,
        base,
        is_neox,
        position_ids,
    )

    rtol, atol = (1e-3, 2e-2) if dtype == torch.float16 else (5e-2, 1e-1)
    torch.testing.assert_close(
        output,
        ref_output,
        rtol=rtol,
        atol=atol,
    )
    v_offset = (num_heads_q + num_heads_k) * head_dim
    torch.testing.assert_close(output[:, v_offset:], qkv_copy[:, v_offset:], rtol=0, atol=0)

    if dtype == torch.float16:
        # Check aggregate Q/K precision separately from per-element error near zero.
        reference_qk = ref_output[:, :v_offset].float()
        qk_error = output[:, :v_offset].float() - reference_qk
        relative_rms_error = torch.linalg.vector_norm(qk_error) / torch.linalg.vector_norm(
            reference_qk
        )
        assert relative_rms_error.item() <= torch.finfo(dtype).eps


@pytest.mark.parametrize("is_neox", [False, True])
def test_fused_qk_norm_rope_fp16_head_dim_256(is_neox: bool) -> None:
    """Cover the FP16 256-dimension specialization with reference and exact V checks."""
    test_fused_qk_norm_rope(
        head_dim=256,
        num_heads_group=(8, 1, 1),
        num_tokens=3,
        partial_rotary_factor=1.0,
        is_neox=is_neox,
        dtype=torch.float16,
    )


@pytest.mark.parametrize("dtype", dtypes)
@pytest.mark.parametrize("rotary_dim", [32, 48])
def test_fused_qk_norm_rope_neox_partial_rotary(dtype: torch.dtype, rotary_dim: int) -> None:
    """Check NeoX pairing for rotary halves that span 8 or 12 lanes."""
    head_dim = 64
    test_fused_qk_norm_rope(
        head_dim=head_dim,
        num_heads_group=(8, 1, 1),
        num_tokens=3,
        partial_rotary_factor=rotary_dim / head_dim,
        is_neox=True,
        dtype=dtype,
    )


def _make_fused_qk_norm_rope_inputs(
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create valid inputs for two Q heads and one K/V head of dimension 64."""
    qkv = torch.zeros(3, 4 * 64, dtype=dtype, device="cuda")
    positions = torch.arange(3, dtype=torch.int32, device="cuda") + 100
    q_weight = torch.ones(64, dtype=dtype, device="cuda")
    k_weight = torch.ones_like(q_weight)
    return qkv, positions, q_weight, k_weight


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("weight_name", ["q_weight", "k_weight"])
def test_fused_qk_norm_rope_rejects_mismatched_weights(
    dtype: torch.dtype, weight_name: str
) -> None:
    """Each norm weight must independently match the QKV dtype."""
    qkv, positions, q_weight, k_weight = _make_fused_qk_norm_rope_inputs(dtype)
    mismatched_dtype = torch.bfloat16 if dtype == torch.float16 else torch.float16
    if weight_name == "q_weight":
        q_weight = q_weight.to(mismatched_dtype)
    else:
        k_weight = k_weight.to(mismatched_dtype)
    with pytest.raises(RuntimeError, match=rf"{weight_name} dtype is .* while .* is expected"):
        torch.ops.trtllm.fused_qk_norm_rope(
            qkv,
            2,
            1,
            1,
            64,
            64,
            1e-5,
            q_weight,
            k_weight,
            10000.0,
            True,
            positions,
            1.0,
            0.0,
            0.0,
            1.0,
            True,
            False,
            False,
            0,
            0,
        )


def test_fused_qk_norm_rope_to_fp8_rejects_fp16_input() -> None:
    """FP8 output requires BF16 input even when FP16 norm weights match."""
    qkv, positions, q_weight, k_weight = _make_fused_qk_norm_rope_inputs(torch.float16)
    with pytest.raises(RuntimeError, match="FP8 output requires a bfloat16 QKV input"):
        torch.ops.trtllm.fused_qk_norm_rope_to_fp8(
            qkv,
            2,
            1,
            1,
            64,
            64,
            1e-5,
            q_weight,
            k_weight,
            10000.0,
            True,
            positions,
            1.0,
            0.0,
            0.0,
            1.0,
            True,
            False,
            False,
            0,
            0,
        )


@torch.inference_mode()
def torch_ref_gemma_mrope(
    qkv,
    num_heads_q,
    num_heads_k,
    num_heads_v,
    head_dim,
    rotary_dim,
    eps,
    q_weight,
    k_weight,
    base,
    is_neox,
    position_ids_3d,
    mrope_section,
):
    """Reference for the Gemma-RMSNorm + interleaved-mRoPE fused path.

    Mirrors apply_qk_norm_rope's fused branch: Gemma RMSNorm (scale by
    (1 + weight)) on Q/K, then interleaved mRoPE via MRotaryEmbedding.
    """
    num_tokens = qkv.shape[0]
    q_size = num_heads_q * head_dim
    k_size = num_heads_k * head_dim
    q = qkv[:, :q_size]
    k = qkv[:, q_size : q_size + k_size]
    v = qkv[:, q_size + k_size :]

    q_norm = RMSNorm(hidden_size=head_dim, eps=eps, use_gemma=True).to(qkv.device).to(qkv.dtype)
    k_norm = RMSNorm(hidden_size=head_dim, eps=eps, use_gemma=True).to(qkv.device).to(qkv.dtype)
    q_norm.weight.data.copy_(q_weight)
    k_norm.weight.data.copy_(k_weight)
    q_n = q_norm(q.reshape(num_tokens * num_heads_q, head_dim)).reshape(num_tokens, q_size)
    k_n = k_norm(k.reshape(num_tokens * num_heads_k, head_dim)).reshape(num_tokens, k_size)

    rope_params = RopeParams(dim=rotary_dim, theta=base, max_positions=8192)
    rotary_emb = MRotaryEmbedding(
        rope_params=rope_params,
        head_dim=head_dim,
        mrope_section=mrope_section,
        is_neox=is_neox,
        mrope_interleaved=True,
    ).to(qkv.device)
    [q_rope, k_rope] = rotary_emb(position_ids_3d, [q_n, k_n])
    return torch.cat([q_rope, k_rope, v], dim=1)


@pytest.mark.skip(
    reason="WIP: standalone MRotaryEmbedding reference shape handling needs "
    "fixing. The kernel's Gemma + interleaved-mRoPE path is validated "
    "end-to-end by the Qwen3.5 accuracy test."
)
@pytest.mark.parametrize("head_dim", [128])
@pytest.mark.parametrize("num_heads_group", [(16, 8, 8), (32, 8, 8)])
@pytest.mark.parametrize("num_tokens", [1, 3, 8, 256])
@pytest.mark.parametrize("is_neox", [False, True])
@pytest.mark.parametrize("partial_rotary_factor", [1.0, 0.5])
def test_fused_qk_norm_rope_gemma_mrope(
    head_dim, num_heads_group, num_tokens, partial_rotary_factor, is_neox
):
    """Cover the Gemma-RMSNorm + interleaved-mRoPE fused path (Qwen3.5)."""
    device = "cuda"
    dtype = torch.bfloat16
    num_heads_q, num_heads_k, num_heads_v = num_heads_group
    hidden_size = (num_heads_q + num_heads_k + num_heads_v) * head_dim

    torch.random.manual_seed(0)
    qkv = torch.randn(num_tokens, hidden_size, dtype=dtype, device=device)
    qkv_copy = qkv.clone()

    # 3D position_ids [3, num_tokens] with distinct t/h/w to exercise the
    # interleaved section selection (identical components would hide bugs).
    base_pos = torch.arange(num_tokens, dtype=torch.int32, device=device)
    position_ids_3d = torch.stack(
        [base_pos + 100, base_pos + 50, base_pos + 10], dim=0
    ).contiguous()

    q_weight = torch.randn(head_dim, dtype=dtype, device=device) * 5.0
    k_weight = torch.randn(head_dim, dtype=dtype, device=device) * 5.0

    eps = 1e-5
    base = 10000.0
    factor, low, high, attention_factor = 1.0, 0, 0, 1.0
    rotary_dim = int(head_dim * partial_rotary_factor)
    half = rotary_dim // 2
    s = half // 3
    mrope_section = [half - 2 * s, s, s]  # sums to half (rotary_dim/2)

    torch.ops.trtllm.fused_qk_norm_rope(
        qkv,
        num_heads_q,
        num_heads_k,
        num_heads_v,
        head_dim,
        rotary_dim,
        eps,
        q_weight,
        k_weight,
        base,
        is_neox,
        position_ids_3d,
        factor,
        low,
        high,
        attention_factor,
        True,  # is_qk_norm
        True,  # use_gemma
        True,  # use_mrope
        mrope_section[1],
        mrope_section[2],
    )
    output = qkv

    ref_output = torch_ref_gemma_mrope(
        qkv_copy,
        num_heads_q,
        num_heads_k,
        num_heads_v,
        head_dim,
        rotary_dim,
        eps,
        q_weight,
        k_weight,
        base,
        is_neox,
        position_ids_3d,
        mrope_section,
    )

    torch.testing.assert_close(output, ref_output, rtol=5e-2, atol=1e-1)


_FP8_NUM_HEADS_GROUPS = (
    (16, 8, 8),
    (32, 8, 8),
    (8, 1, 1),  # MiniMax-M3 sharded GQA (num_heads=8, num_kv_heads=1)
)


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("num_heads_group", _FP8_NUM_HEADS_GROUPS)
@pytest.mark.parametrize("num_tokens", [1, 3, 8, 256])
@pytest.mark.parametrize("is_neox", [False, True])
@pytest.mark.parametrize("partial_rotary_factor", [1.0, 0.5])
# MiniMax-M3 stores every RMSNorm as a Gemma norm, so use_gemma=True is what ships.
@pytest.mark.parametrize("use_gemma", [False, True])
def test_fused_qk_norm_rope_to_fp8(
    head_dim, num_heads_group, num_tokens, partial_rotary_factor, is_neox, use_gemma
):
    """Test the FP8 out-variant of fused QK RMSNorm + RoPE.

    Checks that the input is left untouched, the output is FP8 E4M3 of the same
    shape, V is a bit-exact E4M3 cast of the input V, and Q/K match the BF16
    reference after dequantization.
    """
    device = "cuda"
    dtype = torch.bfloat16
    num_heads_q, num_heads_k, num_heads_v = num_heads_group
    hidden_size = (num_heads_q + num_heads_k + num_heads_v) * head_dim

    torch.random.manual_seed(0)
    qkv = torch.randn(num_tokens, hidden_size, dtype=dtype, device=device)
    qkv_ref = qkv.clone()

    position_ids = torch.arange(num_tokens, dtype=torch.int32, device=device) + 100
    q_weight = torch.randn(head_dim, dtype=dtype, device=device) * 5.0
    k_weight = torch.randn(head_dim, dtype=dtype, device=device) * 5.0

    eps = 1e-5
    base = 10000.0
    factor, low, high, attention_factor = 1.0, 0, 0, 1.0
    rotary_dim = int(head_dim * partial_rotary_factor)

    out_fp8 = torch.ops.trtllm.fused_qk_norm_rope_to_fp8(
        qkv,
        num_heads_q,
        num_heads_k,
        num_heads_v,
        head_dim,
        rotary_dim,
        eps,
        q_weight,
        k_weight,
        base,
        is_neox,
        position_ids,
        factor,
        low,
        high,
        attention_factor,
        True,  # is_qk_norm
        use_gemma,
        False,  # use_mrope (plain RoPE)
        0,  # mrope_section1
        0,  # mrope_section2
    )

    assert out_fp8.dtype == torch.float8_e4m3fn
    assert tuple(out_fp8.shape) == (num_tokens, hidden_size)
    # Out-of-place: the BF16 input must be left byte-for-byte unchanged.
    torch.testing.assert_close(qkv, qkv_ref, rtol=0.0, atol=0.0)

    # V is copy-cast only, so it pins down the kernel's FP8 rounding against
    # torch's. The inputs stay well inside E4M3 range, so the two casts'
    # clamp/NaN behaviors don't diverge.
    v_start = (num_heads_q + num_heads_k) * head_dim
    torch.testing.assert_close(
        out_fp8[:, v_start:].float(),
        qkv_ref[:, v_start:].to(torch.float8_e4m3fn).float(),
        rtol=0.0,
        atol=0.0,
    )

    ref_output = torch_ref_rms_norm_rope(
        qkv_ref,
        num_heads_q,
        num_heads_k,
        num_heads_v,
        head_dim,
        rotary_dim,
        eps,
        q_weight,
        k_weight,
        base,
        is_neox,
        position_ids,
        use_gemma=use_gemma,
    )

    # Dominated by the single E4M3 rounding: 3 mantissa bits give a worst-case
    # relative error of 2^-4 = 6.25%, plus the ~2^-9 the BF16 reference carries.
    torch.testing.assert_close(
        out_fp8.float(),
        ref_output.float(),
        rtol=0.07,
        atol=0.1,
    )


# The launcher lets one warp process several heads of a token and reuse the
# token's RoPE cos/sin for all of them. It picks heads_per_warp as the largest
# divisor of the head count, at most half of it, that keeps
# num_tokens * num_heads / heads_per_warp >= 16 * SM count. If no divisor fits,
# it splits the heads as evenly as possible and the last warp of a token gets
# fewer heads. So, on any GPU with 11 to 512 SMs:
# - a call with 4096 tokens gives each warp half of the heads, rounded up
#   (4096 * 2 >= 16 * 512);
# - calls with 4 tokens keep one head per warp for up to 80 heads (4 * 80 / 2 < 16 * 11).
_MANY_HEADS_PER_WARP_TOKENS = 4096
_ONE_HEAD_PER_WARP_TOKENS = 4
_YARN = dict(factor=4.0, low=20.0, high=46.0, attention_factor=1.1386)
_LARGE_CALL_CASES = {
    # Qwen3-VL-8B decoder: 32 Q + 8 KV heads, interleaved mRoPE with sections (24, 20, 20).
    "qwen3_vl_mrope": dict(base=5e6, eps=1e-6, use_mrope=True),
    "neox": dict(),
    "interleave": dict(is_neox=False),
    "yarn": dict(**_YARN),
    "partial_rotary": dict(rotary_dim=64),
    "head_dim_64": dict(head_dim=64, rotary_dim=64),
    # 64 Q + 8 KV heads, head_dim 64, YaRN, no QK norm (gpt-oss).
    "head_dim_64_no_qk_norm_yarn": dict(
        num_heads_q=64, head_dim=64, rotary_dim=64, is_qk_norm=False, **_YARN
    ),
    "head_dim_256_gemma": dict(num_heads_q=16, head_dim=256, rotary_dim=256, use_gemma=True),
    # 64 Q + 4 KV heads (Qwen3-235B-A22B): 68 heads, so each warp gets 34 heads.
    "68_heads": dict(num_heads_q=64, num_heads_k=4),
    # Qwen3-VL-235B-A22B at TP4: 16 Q + 1 KV heads with mRoPE. In place there are
    # 17 heads, so a token's two warps get 9 and 8 heads.
    "17_heads_mrope": dict(num_heads_q=16, num_heads_k=1, base=5e6, eps=1e-6, use_mrope=True),
}


@pytest.mark.parametrize("out_fp8", [False, True], ids=["bf16_in_place", "fp8_out_of_place"])
@pytest.mark.parametrize("case", list(_LARGE_CALL_CASES))
@torch.inference_mode()
def test_fused_qk_norm_rope_large_call_matches_small_calls(case, out_fp8):
    """A large call, where a warp processes several heads of a token, gives the
    same bits as small calls on the same tokens, where a warp processes one head.
    """
    p = dict(
        num_heads_q=32,
        num_heads_k=8,
        head_dim=128,
        rotary_dim=128,
        eps=1e-5,
        base=1e6,
        is_neox=True,
        factor=1.0,
        low=0.0,
        high=0.0,
        attention_factor=1.0,
        is_qk_norm=True,
        use_gemma=False,
        use_mrope=False,
    )
    p.update(_LARGE_CALL_CASES[case])
    num_tokens = _MANY_HEADS_PER_WARP_TOKENS
    head_dim = p["head_dim"]
    hidden_size = (p["num_heads_q"] + 2 * p["num_heads_k"]) * head_dim

    torch.random.manual_seed(0)
    qkv = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda") * 3.0
    q_weight = torch.randn(head_dim, dtype=torch.bfloat16, device="cuda")
    k_weight = torch.randn(head_dim, dtype=torch.bfloat16, device="cuda")
    tokens = torch.arange(num_tokens, dtype=torch.int32, device="cuda")
    if p["use_mrope"]:
        # Distinct temporal / height / width rows, as for image tokens.
        position_ids = torch.stack([tokens // 256, tokens // 16 % 16, tokens % 16]) + 100
        mrope_section = [24, 20, 20]
    else:
        position_ids = tokens * 7 + 100
        mrope_section = [0, 0, 0]

    def run(qkv, position_ids):
        args = (
            qkv,
            p["num_heads_q"],
            p["num_heads_k"],
            p["num_heads_k"],
            head_dim,
            p["rotary_dim"],
            p["eps"],
            q_weight,
            k_weight,
            p["base"],
            p["is_neox"],
            position_ids.contiguous(),
            p["factor"],
            p["low"],
            p["high"],
            p["attention_factor"],
            p["is_qk_norm"],
            p["use_gemma"],
            p["use_mrope"],
            mrope_section[1],
            mrope_section[2],
        )
        if out_fp8:
            return torch.ops.trtllm.fused_qk_norm_rope_to_fp8(*args)
        torch.ops.trtllm.fused_qk_norm_rope(*args)
        return qkv

    large_call = run(qkv.clone(), position_ids)
    step = _ONE_HEAD_PER_WARP_TOKENS
    small_calls = torch.cat(
        [
            run(qkv[start : start + step].clone(), position_ids[..., start : start + step])
            for start in range(0, num_tokens, step)
        ]
    )
    bits = torch.uint8 if out_fp8 else torch.int16
    assert torch.equal(large_call.view(bits), small_calls.view(bits))
