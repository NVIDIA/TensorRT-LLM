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
import math
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from utils.spawn_process import SpawnProcessContext, spawn_process

import tensorrt_llm
from tensorrt_llm._torch.attention.backends.interface import (
    AttentionInputType, KVCacheParams, PositionalEmbeddingParams,
    PredefinedAttentionMask, RopeParams, RotaryScalingType)
from tensorrt_llm._torch.attention.backends.trtllm import (
    TrtllmAttention, TrtllmAttentionMetadata)
from tensorrt_llm._torch.attention.qk_norm_attention import \
    compute_yarn_parameters
from tensorrt_llm._torch.attention.rotary_embedding import (MRotaryEmbedding,
                                                            RotaryEmbedding)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import \
    KVCacheManagerV2
from tensorrt_llm._utils import is_sm_100f, str_dtype_to_binding
from tensorrt_llm.functional import PositionEmbeddingType, RopeEmbeddingUtils
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping


class TestRotaryEmbedding:
    """Test suite for RotaryEmbedding module."""

    @pytest.fixture
    def basic_rope_params(self):
        """Create basic RopeParams for testing."""
        return RopeParams(
            dim=128,
            theta=1000000.0,
            alpha=1.0,
            scale_type=RotaryScalingType.none,
            scale=1.0,
            max_positions=32768,
            original_max_positions=1024,
            beta_fast=32,
            beta_slow=1,
            mscale=1.0,
            mscale_all_dim=0.0,
            short_factor=None,
            long_factor=None,
            max_seq_len=None,
            duplicate_data=True,
        )

    def test_rotary_embedding_sanity(self, basic_rope_params):
        """Test RotaryEmbedding with sanity test."""
        assert torch.cuda.is_available(), "This test requires CUDA"
        device = "cuda"

        head_dim = 128
        seq_len = 1000
        num_heads = 8

        rope = RotaryEmbedding(rope_params=basic_rope_params,
                               head_dim=head_dim,
                               is_neox=True)

        # Move rotary_cos_sin to the correct device
        rope.rotary_cos_sin = rope.rotary_cos_sin.to(device)

        # Create test inputs in remove_input_padding format
        q = torch.randn(seq_len,
                        num_heads * head_dim,
                        dtype=torch.float16,
                        device=device)
        k = torch.randn(seq_len,
                        num_heads * head_dim,
                        dtype=torch.float16,
                        device=device)
        position_ids = torch.arange(seq_len, device=device)

        # Forward pass
        result = rope.forward(position_ids, [q, k])
        assert len(result) == 2
        assert result[0].shape == q.shape
        assert result[1].shape == k.shape


class TestMRotaryEmbedding:
    """Test suite for MRotaryEmbedding module."""

    @pytest.fixture
    def basic_rope_params(self):
        """Create basic RopeParams for testing."""
        return RopeParams(
            dim=128,
            theta=1000000.0,
            alpha=1.0,
            scale_type=RotaryScalingType.none,
            scale=1.0,
            max_positions=32768,
            original_max_positions=1024,
            beta_fast=32,
            beta_slow=1,
            mscale=1.0,
            mscale_all_dim=0.0,
            short_factor=None,
            long_factor=None,
            max_seq_len=None,
            duplicate_data=True,
        )

    def test_mrotary_embedding_sanity_3d_position_ids(self, basic_rope_params):
        """Test MRotaryEmbedding forward pass with 3D position_ids."""
        assert torch.cuda.is_available(), "This test requires CUDA"
        device = "cuda"
        head_dim = 128
        seq_len = 1000
        num_heads = 8
        mrope_section = [16, 24, 24]

        mrope = MRotaryEmbedding(rope_params=basic_rope_params,
                                 head_dim=head_dim,
                                 mrope_section=mrope_section,
                                 is_neox=True)

        # Create test inputs with 3D position_ids (for mrope)
        q = torch.randn(seq_len,
                        num_heads * head_dim,
                        dtype=torch.float16,
                        device=device)
        k = torch.randn(seq_len,
                        num_heads * head_dim,
                        dtype=torch.float16,
                        device=device)
        position_ids = torch.stack([
            torch.arange(seq_len).unsqueeze(0),
            torch.arange(seq_len).unsqueeze(0),
            torch.arange(seq_len).unsqueeze(0)
        ],
                                   dim=0)  # Shape: [3, batch_size, seq_len]

        # Forward pass
        result = mrope.forward(position_ids, [q, k])

        assert len(result) == 2
        assert result[0].shape == q.shape
        assert result[1].shape == k.shape

    def test_mrotary_embedding_sanity_1d_position_ids(self, basic_rope_params):
        """Test MRotaryEmbedding forward pass with 1D position_ids (fallback to regular RoPE)."""
        assert torch.cuda.is_available(), "This test requires CUDA"
        device = "cuda"

        head_dim = 128
        seq_len = 1000
        num_heads = 8
        mrope_section = [16, 24, 24]

        mrope = MRotaryEmbedding(rope_params=basic_rope_params,
                                 head_dim=head_dim,
                                 mrope_section=mrope_section,
                                 is_neox=True)

        # Create test inputs with 1D position_ids (fallback case)
        q = torch.randn(seq_len,
                        num_heads * head_dim,
                        dtype=torch.float32,
                        device=device)
        k = torch.randn(seq_len,
                        num_heads * head_dim,
                        dtype=torch.float32,
                        device=device)
        position_ids = torch.arange(seq_len, device=device)

        # Forward pass
        result = mrope.forward(position_ids, [q, k])

        assert len(result) == 2
        assert result[0].shape == q.shape
        assert result[1].shape == k.shape


class TestDuplicateData:
    """Tests for duplicate_data support in RoPE table creation."""

    @pytest.mark.parametrize("dim,max_positions,theta", [
        (64, 4096, 10000.0),
        (64, 4096, 1000000.0),
        (128, 8192, 10000.0),
    ])
    def test_attention_plugin_duplicate_matches_manual_cat(
            self, dim, max_positions, theta):
        """duplicate_data=True should equal creating without duplication then
        manually concatenating, which is what _normalize_mla_rotary_cache_layout did."""
        _, cs_no = RopeEmbeddingUtils.create_sinusoidal_positions_for_attention_plugin(
            num_pos=max_positions,
            dim=dim,
            theta=theta,
            duplicate_data=False,
        )
        _, cs_yes = RopeEmbeddingUtils.create_sinusoidal_positions_for_attention_plugin(
            num_pos=max_positions,
            dim=dim,
            theta=theta,
            duplicate_data=True,
        )

        t = torch.tensor(cs_no).view(max_positions, -1, 2)
        expected = torch.cat([t, t], dim=1).reshape(1, -1).contiguous()
        actual = torch.tensor(cs_yes)
        assert actual.shape == expected.shape
        torch.testing.assert_close(actual, expected)

    def test_create_rope_const_params_mla_table_size(self):
        """With duplicate_data=True and interleave=True, the table should have
        dim*2 floats per position (doubled)."""
        rp = RopeParams(dim=64,
                        theta=10000.0,
                        max_positions=2048,
                        duplicate_data=True)
        _, cos_sin = rp.create_rope_const_params(interleave=True)
        floats_per_pos = cos_sin.numel() // rp.max_positions
        assert floats_per_pos == rp.dim * 2

    def test_create_rope_const_params_normal_table_size(self):
        """With duplicate_data=False and interleave=True, the table should have
        dim floats per position (normal)."""
        rp = RopeParams(dim=64,
                        theta=10000.0,
                        max_positions=2048,
                        duplicate_data=False)
        _, cos_sin = rp.create_rope_const_params(interleave=True)
        floats_per_pos = cos_sin.numel() // rp.max_positions
        assert floats_per_pos == rp.dim


@pytest.mark.cpu_only
@pytest.mark.parametrize("scaling, expected_factor, expected_attention", [
    (dict(factor=4.0), 4.0, 1.0 + 0.1 * math.log(4.0)),
    (dict(factor=None), 2.0, 1.0 + 0.1 * math.log(2.0)),
    (dict(factor=1.0, attention_factor=1.1), 1.0, 1.1),
])
def test_yarn_factor_precedence(scaling, expected_factor, expected_attention):
    config = SimpleNamespace(rope_theta=10000.0,
                             hidden_size=4096,
                             num_attention_heads=32,
                             max_position_embeddings=65536,
                             rope_scaling={
                                 "rope_type": "yarn",
                                 "original_max_position_embeddings": 32768,
                                 **scaling,
                             })

    factor, _, _, attention_factor = compute_yarn_parameters(config)

    assert factor == expected_factor
    assert attention_factor == pytest.approx(expected_attention)


@pytest.mark.cpu_only
class TestLongRopeFactorChoice:
    """LongRoPE builds one table for every request: the short factors only when
    max_seq_len fits in original_max_position_embeddings, the long factors
    otherwise, with a warning that short requests lose accuracy."""

    DIM = 8
    ORIGINAL_MAX_POS = 16
    NUM_POS = 64
    SHORT_FACTOR = [1.0, 1.5, 2.0, 2.5]
    LONG_FACTOR = [4.0, 8.0, 16.0, 32.0]

    def _expected_table(self, factor: list[float]) -> np.ndarray:
        inv_freq = 1.0 / (10000.0**(np.arange(0, self.DIM, 2) / self.DIM))
        angles = np.outer(np.arange(self.NUM_POS),
                          inv_freq / np.asarray(factor))
        mscale = np.sqrt(1.0 + np.log(self.NUM_POS / self.ORIGINAL_MAX_POS) /
                         np.log(self.ORIGINAL_MAX_POS))
        return np.stack((np.cos(angles), np.sin(angles)), axis=-1) * mscale

    @pytest.mark.parametrize("max_seq_len,expect_long", [
        (None, True),
        (17, True),
        (16, False),
        (8, False),
    ])
    def test_factor_choice_and_warning(self, monkeypatch: pytest.MonkeyPatch,
                                       max_seq_len: int | None,
                                       expect_long: bool) -> None:
        warnings = []
        monkeypatch.setattr(logger, "warning_once",
                            lambda *msg, key: warnings.append(" ".join(msg)))

        _, table = RopeEmbeddingUtils.create_sinusoidal_positions_long_rope(
            num_pos=self.NUM_POS,
            dim=self.DIM,
            theta=10000.0,
            original_max_pos=self.ORIGINAL_MAX_POS,
            short_factor=self.SHORT_FACTOR,
            long_factor=self.LONG_FACTOR,
            max_seq_len=max_seq_len,
        )

        expected = self._expected_table(
            self.LONG_FACTOR if expect_long else self.SHORT_FACTOR)
        np.testing.assert_allclose(table.reshape(expected.shape),
                                   expected,
                                   rtol=1e-5,
                                   atol=1e-5)
        if expect_long:
            assert len(warnings) == 1
            assert "set max_seq_len to 16 or less" in warnings[0]
        else:
            assert warnings == []


class TestFromConfigDuplicateData:
    """Tests for RopeParams.from_config setting duplicate_data based on qk_rope_head_dim."""

    @staticmethod
    def _make_config(**overrides):
        defaults = dict(
            hidden_size=4096,
            num_attention_heads=32,
            max_position_embeddings=4096,
            rope_theta=10000.0,
            model_type="llama",
        )
        defaults.update(overrides)

        class _Cfg:
            pass

        cfg = _Cfg()
        for k, v in defaults.items():
            setattr(cfg, k, v)
        return cfg

    def test_no_qk_rope_head_dim(self):
        rp = RopeParams.from_config(self._make_config())
        assert rp.duplicate_data is False

    def test_with_qk_rope_head_dim(self):
        rp = RopeParams.from_config(self._make_config(qk_rope_head_dim=64))
        assert rp.duplicate_data is True
        assert rp.dim == 64


@pytest.mark.cpu_only
class TestFromConfigPerLayerType:
    """RopeParams.from_config on Gemma 3, whose rope_parameters is keyed by
    layer type on transformers 5.x and flat on 4.x."""

    @staticmethod
    def _gemma3_4b_text_config():
        from transformers import Gemma3TextConfig

        # Text config of google/gemma-3-4b-it, as written in its config.json.
        return Gemma3TextConfig(
            hidden_size=2560,
            num_attention_heads=8,
            num_key_value_heads=4,
            head_dim=256,
            num_hidden_layers=34,
            max_position_embeddings=131072,
            rope_theta=1000000.0,
            rope_local_base_freq=10000.0,
            rope_scaling={
                "rope_type": "linear",
                "factor": 8.0
            },
        )

    def test_full_attention_keeps_linear_scaling(self):
        rp = RopeParams.from_config(self._gemma3_4b_text_config())
        assert rp.theta == 1000000.0
        assert rp.scale_type == RotaryScalingType.linear
        assert rp.scale == 8.0


class TestUnfusedRopeOwnership:
    """With rope_fusion=False the Python rotary module owns RoPE; the backend
    must receive no position-embedding params. yarn is not listed in
    PositionEmbeddingType.is_rope(), which used to leak the params through and
    made the attention kernel rotate a second time (double RoPE)."""

    def test_unfused_yarn_rope_is_applied_exactly_once(self):
        from tensorrt_llm._torch.attention.attention import Attention
        from tensorrt_llm._torch.attention.backends.interface import \
            PositionalEmbeddingParams
        from tensorrt_llm._torch.attention.backends.trtllm import \
            TrtllmAttention
        from tensorrt_llm._torch.model_config import ModelConfig
        from tensorrt_llm.functional import PositionEmbeddingType

        yarn_params = PositionalEmbeddingParams(
            type=PositionEmbeddingType.yarn,
            rope=RopeParams(
                dim=32,
                theta=150000,
                scale_type=RotaryScalingType.yarn,
                scale=32.0,
                max_positions=1024,
                original_max_positions=256,
                beta_fast=32,
                beta_slow=1,
                duplicate_data=False,
            ),
            is_neox=True,
        )
        attn = Attention(
            hidden_size=256,
            num_attention_heads=8,
            num_key_value_heads=8,
            max_position_embeddings=1024,
            bias=False,
            pos_embd_params=yarn_params,
            rope_fusion=False,
            layer_idx=0,
            dtype=torch.bfloat16,
            config=ModelConfig(),
        )

        assert attn.rotary_emb is not None
        # 0 means the kernel side received no position embedding.
        assert isinstance(attn.attn, TrtllmAttention)
        assert attn.attn.attn_layer_config.position_embedding_type == 0

    def test_unfused_yarn_rotation_matches_fused_kernel_convention(self):
        """The unfused (Python) yarn rotation must match the NeoX rotate-half
        convention the fused kernel applies with the same cos/sin table."""
        head_dim = 64
        num_pos, num_heads = 64, 4
        rope_params = RopeParams(
            dim=head_dim,
            theta=150000,
            scale_type=RotaryScalingType.yarn,
            scale=32.0,
            max_positions=1024,
            original_max_positions=256,
            beta_fast=32,
            beta_slow=1,
            duplicate_data=False,
        )
        emb = RotaryEmbedding(rope_params, head_dim=head_dim, is_neox=True)
        torch.manual_seed(0)
        q = torch.randn(num_pos, num_heads * head_dim)
        positions = torch.arange(num_pos).cuda()
        # Single-target call takes the pure-torch path.
        q_unfused = emb(positions, [q.cuda()])[0].cpu()

        # Reference: NeoX rotate-half with the exact table the kernel reads.
        table = emb.rotary_cos_sin.cpu()  # (max_pos, 2, head_dim/2)
        cos = table[:num_pos, 0, :].unsqueeze(1)
        sin = table[:num_pos, 1, :].unsqueeze(1)
        qh = q.view(num_pos, num_heads, head_dim)
        q1, q2 = qh[..., :head_dim // 2], qh[..., head_dim // 2:]
        q_ref = torch.cat((q1 * cos - q2 * sin, q2 * cos + q1 * sin),
                          dim=-1).reshape(num_pos, -1)

        torch.testing.assert_close(q_unfused, q_ref, rtol=1e-5, atol=1e-5)


class _CudaByteView:
    """Expose a raw device pointer as a zero-copy CUDA byte array."""

    def __init__(self, pointer: int, size: int) -> None:
        self.__cuda_array_interface__ = {
            "shape": (size, ),
            "typestr": "|u1",
            "data": (pointer, False),
            "version": 3,
        }


def _check_cu(result):
    """Verify a CUDA driver binding call and return its payload."""
    status, *rest = result
    if int(status) != 0:
        raise RuntimeError(f"CUDA driver call failed with status {status}")
    return rest[0] if len(rest) == 1 else tuple(rest)


@contextmanager
def _guarded_cuda_tensor(source: torch.Tensor):
    """Place a copy of *source* immediately after an unmapped CUDA guard page."""
    from cuda.bindings import driver as cuda

    device = source.device.index
    if device is None:
        device = torch.cuda.current_device()
    prop = cuda.CUmemAllocationProp()
    prop.type = cuda.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = device
    gran = int(
        _check_cu(
            cuda.cuMemGetAllocationGranularity(
                prop,
                cuda.CUmemAllocationGranularity_flags.
                CU_MEM_ALLOC_GRANULARITY_MINIMUM,
            )))
    mapped_bytes = ((source.nbytes + gran - 1) // gran) * gran
    total_bytes = gran + mapped_bytes
    base = int(_check_cu(cuda.cuMemAddressReserve(total_bytes, gran, 0, 0)))
    mapped_ptr = base + gran
    mapped = False
    tensor = None
    view = None
    try:
        handle = _check_cu(cuda.cuMemCreate(mapped_bytes, prop, 0))
        try:
            _check_cu(cuda.cuMemMap(mapped_ptr, mapped_bytes, 0, handle, 0))
            mapped = True
        finally:
            _check_cu(cuda.cuMemRelease(handle))
        access = cuda.CUmemAccessDesc()
        access.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        access.location.id = device
        access.flags = cuda.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        _check_cu(cuda.cuMemSetAccess(mapped_ptr, mapped_bytes, [access], 1))
        view = _CudaByteView(mapped_ptr, source.nbytes)
        tensor = torch.as_tensor(view, device=f"cuda:{device}").view(
            source.dtype).view(source.shape)
        assert tensor.data_ptr() == mapped_ptr
        tensor.copy_(source)
        torch.cuda.synchronize(device)
        yield tensor
    finally:
        del tensor, view
        try:
            torch.cuda.synchronize(device)
        except RuntimeError:
            pass
        if mapped:
            cuda.cuMemUnmap(mapped_ptr, mapped_bytes)
        cuda.cuMemAddressFree(base, total_bytes)


def _helix_zero_kv_preprocessing_worker(
    context: SpawnProcessContext,
    kernel_mode: str,
    replay_kv_len: int,
    replay_inactive: bool,
) -> None:
    """Run guarded CUDA graph replay for QKV preprocessing in an isolated process."""
    num_heads = 32
    num_kv_heads = 8
    head_dim = 128
    tokens_per_block = 32
    capture_kv_len = 64
    dtype = torch.bfloat16

    mapping = Mapping(world_size=1, tp_size=1, rank=0)
    kv_cache_manager = KVCacheManagerV2(
        kv_cache_config=KvCacheConfig(
            max_tokens=1024,
            enable_block_reuse=False,
            tokens_per_block=tokens_per_block,
        ),
        kv_cache_type=tensorrt_llm.bindings.internal.batch_manager.CacheType.
        SELF,
        num_layers=1,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        tokens_per_block=tokens_per_block,
        max_seq_len=256,
        max_batch_size=4,
        mapping=mapping,
        dtype=str_dtype_to_binding("bfloat16"),
    )
    try:
        kv_cache_manager.add_dummy_requests([0],
                                            is_gen=True,
                                            token_nums=[capture_kv_len])
        if kernel_mode == "v2_none":
            pos_embd = None
        else:
            scale_type = (RotaryScalingType.dynamic if kernel_mode == "v1_neox"
                          else RotaryScalingType.none)
            pos_embd = PositionalEmbeddingParams(
                type=PositionEmbeddingType.rope_gpt_neox,
                rope=RopeParams(
                    dim=head_dim,
                    theta=1000000.0,
                    max_positions=256,
                    scale_type=scale_type,
                    scale=1.0,
                ),
                is_neox=True,
            )

        attn = TrtllmAttention(
            layer_idx=0,
            num_heads=num_heads,
            head_dim=head_dim,
            num_kv_heads=num_kv_heads,
            pos_embd_params=pos_embd,
            fmha_libs=["trtllm_gen"],
            use_fmha_libs_env=False,
        )
        meta = TrtllmAttentionMetadata(
            seq_lens=torch.tensor([1], dtype=torch.int),
            request_ids=[0],
            max_num_requests=1,
            num_contexts=0,
            prompt_lens=[capture_kv_len - 1],
            max_num_tokens=256,
            kv_cache_manager=kv_cache_manager,
            kv_cache_params=KVCacheParams(
                use_cache=True,
                num_cached_tokens_per_seq=[capture_kv_len - 1],
            ),
            is_cuda_graph=True,
        )
        meta.enable_helix = True
        meta.helix_is_inactive_rank = torch.tensor([False],
                                                   dtype=torch.bool,
                                                   device="cuda")
        meta.helix_is_inactive_rank_cpu = meta.helix_is_inactive_rank.cpu(
        ).pin_memory()
        meta.helix_position_offsets = torch.tensor([capture_kv_len - 1],
                                                   dtype=torch.int32,
                                                   device="cuda")
        meta.helix_position_offsets_cpu = meta.helix_position_offsets.cpu(
        ).pin_memory()
        meta.prepare()
        kv_buffers = kv_cache_manager.get_buffers(0, kv_layout="HND")
        assert kv_buffers is not None
        block_id = kv_cache_manager.get_batch_cache_indices([0], 0)[0][0]

        torch.manual_seed(0)
        qkv = torch.empty(1, (num_heads + 2 * num_kv_heads) * head_dim,
                          dtype=dtype,
                          device="cuda").uniform_(0.5, 1.5)
        out = torch.empty(1, num_heads * head_dim, dtype=dtype, device="cuda")
        softmax_stats = torch.empty(1,
                                    num_heads,
                                    2,
                                    dtype=torch.float32,
                                    device="cuda")

        with _guarded_cuda_tensor(
                meta.kv_cache_block_offsets) as guarded_offsets:
            meta.kv_cache_block_offsets = guarded_offsets

            def run_step() -> None:
                attn.forward(
                    qkv,
                    None,
                    None,
                    meta,
                    attention_mask=PredefinedAttentionMask.CAUSAL,
                    attention_input_type=AttentionInputType.generation_only,
                    output=out,
                    softmax_stats_tensor=softmax_stats,
                )

            run_step()
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    run_step()
                torch.cuda.synchronize()

                meta.kv_lens_cuda_runtime.fill_(replay_kv_len)
                meta.helix_is_inactive_rank.fill_(replay_inactive)
                meta.helix_position_offsets.fill_(1)
                kv_buffers.zero_()
                torch.cuda.synchronize()

                graph.replay()
                torch.cuda.synchronize()
            finally:
                del graph
                meta.kv_cache_block_offsets = None

        if replay_inactive:
            assert torch.count_nonzero(kv_buffers).item() == 0
        else:
            slot = replay_kv_len - 1
            q_dim = num_heads * head_dim
            kv_dim = num_kv_heads * head_dim
            k_expected = qkv[:,
                             q_dim:q_dim + kv_dim].view(num_kv_heads, head_dim)
            v_expected = qkv[:, q_dim + kv_dim:].view(num_kv_heads, head_dim)
            torch.testing.assert_close(
                kv_buffers[block_id, 0, :, slot],
                k_expected,
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                kv_buffers[block_id, 1, :, slot],
                v_expected,
                rtol=0,
                atol=0,
            )
            assert torch.isfinite(out).all()
            assert torch.isfinite(softmax_stats).all()
            assert (softmax_stats[..., 1] > 0).all()
        context.send("done", True)
    finally:
        kv_cache_manager.shutdown()


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_sm_100f()),
    reason="Requires an SM100-family GPU supported by TrtllmGenFmha",
)
@pytest.mark.parametrize(
    ("kernel_mode", "replay_kv_len", "replay_inactive"),
    [
        pytest.param("v2_none", 0, True, id="v2-none-zero-kv-inactive"),
        pytest.param("v2_neox", 0, True, id="v2-neox-zero-kv-inactive"),
        pytest.param("v1_neox", 0, True, id="v1-neox-zero-kv-inactive"),
        pytest.param("v2_none", 2, False, id="v2-none-active-control"),
    ],
)
def test_helix_inactive_zero_kv_preprocessing_no_oob(
    kernel_mode: str,
    replay_kv_len: int,
    replay_inactive: bool,
) -> None:
    """Verify QKV preprocessing skips KV block lookups on empty inactive Helix ranks."""
    with spawn_process(
            _helix_zero_kv_preprocessing_worker,
            kernel_mode,
            replay_kv_len,
            replay_inactive,
    ) as proc:
        assert proc.receive("done", timeout=120.0) is True
        assert proc.wait(timeout=30.0) == 0
