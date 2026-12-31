# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The key shift of an FP8 KV cache: its effect on the keys, and when a layer uses it.

The cases run ``Fp8KeyShiftMixin`` on a small stand-in for ``Attention``, because ``Attention`` needs
CUDA. ``unittest/_torch/modeling/test_modeling_qwen.py`` covers the real layers and the KV cache.
"""

import math
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention import fp8_key_shift
from tensorrt_llm._torch.attention.backends.interface import RopeParams
from tensorrt_llm._torch.attention.rotary_embedding import MRotaryEmbedding, RotaryEmbedding
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

pytestmark = pytest.mark.cpu_only

NUM_KV_HEADS = 2
HEAD_DIM = 16
NUM_PAIRS = HEAD_DIM // 2
KV_SIZE = NUM_KV_HEADS * HEAD_DIM
Q_SIZE = 2 * KV_SIZE
MAX_POSITIONS = 4096
THETA = 1e6
INV_FREQ = 1.0 / THETA ** (torch.arange(NUM_PAIRS) / NUM_PAIRS)


def _k_bias() -> torch.Tensor:
    """Head 0 has a large bias in the two slowest RoPE pairs, as the Qwen2 models have."""
    bias = torch.linspace(-1, 1, KV_SIZE).view(NUM_KV_HEADS, HEAD_DIM)
    bias[0, NUM_PAIRS - 1] = 304.0
    bias[0, HEAD_DIM - 1] = -210.0
    bias[0, HEAD_DIM - 2] = 90.0
    return bias


class _Attention:
    """The parts of ``Attention`` that the mixin uses."""

    def __init__(self, k_bias, kv_cache_quant_algo=QuantAlgo.FP8, mrope_section=None):
        self.num_key_value_heads, self.head_dim = k_bias.shape
        self.kv_size = k_bias.numel()
        self.quant_config = QuantConfig(kv_cache_quant_algo=kv_cache_quant_algo)
        self.pos_embd_params = SimpleNamespace(
            rope=RopeParams(dim=HEAD_DIM, theta=THETA, max_positions=MAX_POSITIONS),
            mrope_section=mrope_section,
        )
        self.qkv_proj = SimpleNamespace()
        self.set_k_bias(k_bias)

    def set_k_bias(self, k_bias):
        bias = torch.zeros(Q_SIZE + 2 * self.kv_size, dtype=torch.bfloat16)
        bias[Q_SIZE : Q_SIZE + self.kv_size] = k_bias.flatten()
        self.qkv_proj.bias = torch.nn.Parameter(bias, requires_grad=False)

    def forward(self, position_ids, hidden_states, attn_metadata):
        return position_ids

    def preprocess_qkv(self, qkv, position_ids, attn_metadata=None):
        return qkv


class _ShiftedAttention(fp8_key_shift.Fp8KeyShiftMixin, _Attention):
    pass


@pytest.fixture(autouse=True)
def _run_on_cpu(monkeypatch):
    """Give the RoPE constants on the CPU."""

    def create_rope_const_params(self, interleave=True):
        angles = torch.outer(torch.arange(self.max_positions), INV_FREQ)
        return INV_FREQ, torch.stack((angles.cos(), angles.sin()), dim=1)

    monkeypatch.setattr(RopeParams, "create_rope_const_params", create_rope_const_params)
    monkeypatch.delenv(fp8_key_shift.FP8_KEY_SHIFT_ENV, raising=False)


@pytest.mark.parametrize("mrope_section", [None, [4, 3, 1]], ids=["rope", "mrope"])
def test_shift_removes_only_a_constant_from_the_rotated_keys(mrope_section):
    num_tokens = 256
    generator = torch.Generator().manual_seed(0)
    layer = _ShiftedAttention(_k_bias(), mrope_section=mrope_section)
    layer.post_load_weights()

    rope = layer.pos_embd_params.rope
    if mrope_section is None:
        rotary_emb = RotaryEmbedding(rope, head_dim=HEAD_DIM)
        position_ids = torch.arange(num_tokens)[None]
    else:
        rotary_emb = MRotaryEmbedding(rope, head_dim=HEAD_DIM, mrope_section=mrope_section)
        # The temporal, height and width positions of a token can differ.
        position_ids = torch.randint(0, MAX_POSITIONS, (3, 1, num_tokens), generator=generator)
    qkv = torch.randn(num_tokens, Q_SIZE + 2 * KV_SIZE, generator=generator) * 4
    qkv = (qkv + layer.qkv_proj.bias).to(torch.bfloat16)
    shifted_qkv = layer.preprocess_qkv(qkv.clone(), position_ids)

    keys_of_qkv = slice(Q_SIZE, Q_SIZE + KV_SIZE)
    for other in (slice(0, Q_SIZE), slice(Q_SIZE + KV_SIZE, None)):
        assert torch.equal(shifted_qkv[:, other], qkv[:, other])

    def rotate(qkv):
        (keys,) = rotary_emb(position_ids, [qkv[:, keys_of_qkv].double()])
        return keys.view(num_tokens, NUM_KV_HEADS, HEAD_DIM)

    keys, shifted_keys = rotate(qkv), rotate(shifted_qkv)
    constant = (keys - shifted_keys).mean(dim=0)
    # BF16 has a step of 2 at 304, and the smaller result has a finer one.
    torch.testing.assert_close(shifted_keys, keys - constant, atol=0.2, rtol=0)
    assert keys.abs().max() > 300
    assert shifted_keys.abs().max() < 48

    # In FP8, the shifted keys of head 0 give a much better attention distribution.
    queries = torch.randn(64, HEAD_DIM, generator=generator, dtype=torch.float64)

    def attention(stored_keys):
        return torch.softmax(queries @ stored_keys.T / math.sqrt(HEAD_DIM), dim=-1)

    def fp8_error(stored_keys):
        fp8_keys = stored_keys.to(torch.float8_e4m3fn).double()
        return (attention(fp8_keys) - attention(keys[:, 0])).abs().sum(dim=-1).mean()

    assert fp8_error(shifted_keys[:, 0]) < 0.2 * fp8_error(keys[:, 0])


def test_weight_update_writes_the_shift_in_place():
    layer = _ShiftedAttention(_k_bias())
    layer.post_load_weights()
    tensors = tuple(layer._key_shift)
    old_shift = layer._key_shift.shift.clone()

    layer.set_k_bias(_k_bias() * 0.5)
    layer.post_load_weights()
    # Captured CUDA graphs read these tensors.
    assert all(new is old for new, old in zip(layer._key_shift, tensors, strict=True))
    torch.testing.assert_close(layer._key_shift.shift, old_shift * 0.5, atol=1e-2, rtol=0)


def test_layers_that_keep_their_keys(monkeypatch):
    def shifts(**kwargs):
        layer = _ShiftedAttention(_k_bias(), **kwargs)
        layer.post_load_weights()
        return layer._key_shift is not None

    assert shifts()
    assert not shifts(kv_cache_quant_algo=None)
    assert not shifts(kv_cache_quant_algo=QuantAlgo.NVFP4)
    monkeypatch.setenv(fp8_key_shift.FP8_KEY_SHIFT_ENV, "off")
    assert not shifts()
    monkeypatch.setenv(fp8_key_shift.FP8_KEY_SHIFT_ENV, "0")
    with pytest.raises(ValueError, match="must be 'auto' or 'off'"):
        shifts()


def test_warning_about_positions_that_the_shift_does_not_cover(monkeypatch):
    class _Module(_ShiftedAttention, torch.nn.Module):
        def __init__(self, k_bias):
            torch.nn.Module.__init__(self)
            _ShiftedAttention.__init__(self, k_bias)

    warnings = []
    monkeypatch.setattr(
        fp8_key_shift.logger, "warning_once", lambda message, key: warnings.append(message)
    )
    slow, fast = _Module(_k_bias()), _Module(_k_bias())
    slow.post_load_weights()
    # Pair 5 turns 0.36 rad in the 2048 positions of the mean and 5.8 rad in 32768 positions.
    bias = _k_bias()
    bias[1, 5] = 304.0
    fast.set_k_bias(bias)
    fast.post_load_weights()

    fp8_key_shift.warn_about_uncovered_positions(slow, MAX_POSITIONS)
    assert not warnings
    first = fast.first_uncovered_position(8 * MAX_POSITIONS)
    assert fp8_key_shift.MAX_MEAN_POSITIONS < first < 2 * fp8_key_shift.MAX_MEAN_POSITIONS
    fp8_key_shift.warn_about_uncovered_positions(torch.nn.Sequential(slow, fast), 8 * MAX_POSITIONS)
    assert len(warnings) == 1 and f"from position {first}," in warnings[0]


def test_rope_without_inverse_frequencies_keeps_its_keys(monkeypatch):
    # The long RoPE has two sets of frequencies, so it returns none.
    monkeypatch.setattr(RopeParams, "create_rope_const_params", lambda self: (None, None))
    layer = _ShiftedAttention(_k_bias())
    layer.post_load_weights()
    assert layer._key_shift is None


def test_key_transform_names_the_shift():
    class _Module(fp8_key_shift.Fp8KeyShiftMixin, torch.nn.Module):
        pass

    layer = _Module()
    model = torch.nn.Sequential(torch.nn.Identity(), layer)
    assert fp8_key_shift.key_transform_of(model) is None
    layer._key_shift = fp8_key_shift.KeyShift(*torch.zeros(3, 1))
    assert fp8_key_shift.key_transform_of(model) == fp8_key_shift.FP8_KEY_SHIFT_ID


@pytest.mark.parametrize("num_axes", [1, 3], ids=["rope", "mrope"])
def test_draft_tree_uses_the_depth_of_its_tokens(num_axes):
    layer = _ShiftedAttention(_k_bias())
    layer.post_load_weights()
    # A context request with 2 tokens, then two trees: a root, two children and a grandchild.
    axes = torch.arange(num_axes)[:, None] * 100
    position_ids = axes + torch.tensor([0, 1, 10, 11, 12, 13, 50, 51, 52, 53])
    original = position_ids.clone()
    metadata = SimpleNamespace(
        is_cuda_graph=True,
        is_spec_dec_dynamic_tree=True,
        use_spec_decoding=True,
        num_contexts=1,
        num_seqs=3,
        num_ctx_tokens=2,
        seq_lens=torch.tensor([2, 4, 4]),
        spec_decoding_position_offsets=torch.tensor([0, 1, 1, 2, 0, 1, 1, 2, -1, -1]),
    )
    expected = axes + torch.tensor([0, 1, 10, 11, 11, 12, 50, 51, 51, 52])
    assert torch.equal(layer.forward(position_ids, None, metadata), expected)
    # The drafter reads the original positions later.
    assert torch.equal(position_ids, original)

    metadata.use_spec_decoding = False
    assert layer.forward(position_ids, None, metadata) is position_ids


@pytest.mark.parametrize("is_cuda_graph", [False, True])
def test_only_a_cuda_graph_uses_the_compiled_subtraction(is_cuda_graph, monkeypatch):
    calls = []
    for name in ("subtract_before_rope_", "compiled_subtract_before_rope_"):
        monkeypatch.setattr(fp8_key_shift, name, lambda *args, name=name: calls.append(name))
    layer = _ShiftedAttention(_k_bias())
    layer.post_load_weights()
    position_ids = torch.zeros(1, 1, dtype=torch.int32)
    # Attention.forward does not give the metadata to preprocess_qkv for all kernels.
    layer.forward(position_ids, None, SimpleNamespace(is_cuda_graph=is_cuda_graph))
    layer.preprocess_qkv(torch.zeros(1, Q_SIZE + 2 * KV_SIZE), position_ids)
    assert calls == ["compiled_subtract_before_rope_" if is_cuda_graph else "subtract_before_rope_"]


def test_shift_needs_position_ids():
    layer = _ShiftedAttention(_k_bias())
    layer.post_load_weights()
    with pytest.raises(ValueError, match="needs position_ids"):
        layer.preprocess_qkv(torch.zeros(1, Q_SIZE + 2 * KV_SIZE), None)
