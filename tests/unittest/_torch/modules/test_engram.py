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
"""DeepSeek-V4.1 Engram prefill, disaggregated handoff and graphed decode."""

import contextlib
import multiprocessing
import os
import queue
import time
import uuid
from collections.abc import Sequence
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from cuda.bindings import driver as cuda
from utils.util import skip_pre_blackwell

from tensorrt_llm._torch.models import modeling_deepseekv41 as v41
from tensorrt_llm._torch.models.modeling_utils import MetaInitMode
from tensorrt_llm._torch.modules.engram import EngramConfig, EngramHashProvider
from tensorrt_llm._torch.modules.engram import _host_memory as host_memory
from tensorrt_llm._torch.modules.engram import engram as engram_module
from tensorrt_llm._torch.modules.engram import functional as engram_functional
from tensorrt_llm._torch.modules.engram.projection import EngramFp8Projection
from tensorrt_llm._torch.modules.linear import (
    flashinfer_mxfp8_autotune,
    flashinfer_mxfp8_decode_graph_capture,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
from tensorrt_llm.bindings import SamplingConfig


def _reference_v41_engram_gate(
    hidden: torch.Tensor,
    kv: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    eps: float,
    add_residual: bool,
) -> torch.Tensor:
    """Keys-first gate with a single cast after the FP32 residual addition."""
    _, hc, dim = hidden.shape
    keys, value = kv.float().split([hc * dim, dim], dim=-1)
    keys = keys.reshape(-1, hc, dim)
    h = hidden.float()
    weight = query_weight.float() * key_weight.float()
    rstd = (h.square().mean(-1) + eps).rsqrt() * (keys.square().mean(-1) + eps).rsqrt()
    dot = (h * weight * keys).sum(-1) * rstd * dim**-0.5
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
    value = gate.unsqueeze(-1) * value.unsqueeze(-2)
    return (h + value if add_residual else value).to(hidden.dtype)


def _hashes(
    provider: EngramHashProvider, tokens: list[int], positions: Sequence[int]
) -> torch.Tensor:
    return provider.compute_hashes(
        torch.tensor(tokens, dtype=torch.long, device="cuda"),
        position_ids=torch.tensor(positions, dtype=torch.long, device="cuda"),
        request_ids=[41],
        seq_lens_host=torch.tensor([len(tokens)], dtype=torch.int32),
        max_seq_len=64,
    )[1].clone()


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Engram FP8 execution requires CUDA")
@pytest.mark.parametrize("add_residual", [False, True])
@torch.no_grad()
def test_v41_engram_gate_parity(monkeypatch: pytest.MonkeyPatch, add_residual: bool) -> None:
    if torch.cuda.get_device_capability()[0] != 10 or not hasattr(
        torch.ops.trtllm, "mxfp8_mxfp8_gemm"
    ):
        pytest.skip("Native MXFP8 Engram WKV requires a compiled Blackwell backend")
    monkeypatch.delenv("TRTLLM_MXFP8_GEMM_BACKEND", raising=False)
    torch.manual_seed(151)
    buckets = [101, 103, 107, 109]
    config = EngramConfig(
        layer_ids=[1],
        max_ngram_size=3,
        n_head_per_ngram=2,
        n_embed_per_ngram=256,
        hidden_size=256,
        hc_mult=4,
        norm_eps=1e-20,
        dtype=torch.bfloat16,
    )
    # Fix tokenizer metadata, not the hashing or request-history implementation.
    mapping = SimpleNamespace(
        compressed_tokenizer=SimpleNamespace(lookup_table=torch.arange(256) // 2),
        pad_id=0,
        layer_multipliers={1: torch.tensor([17, 31, 47])},
        vocab_size_across_layers={1: [buckets[:2], buckets[2:]]},
    )
    monkeypatch.setattr(
        engram_module,
        "NgramHashMapping",
        (lambda **kwargs: mapping),
    )
    aggregate, generation = EngramHashProvider(config), EngramHashProvider(config)
    with torch.device("cuda"):
        module = v41.DeepseekV41Engram(1, config, vocab_sizes_flat=buckets)
    table = module.multi_head_embedding
    table_pointers = (table.weight.data_ptr(), table.scale.data_ptr())
    module.cuda()
    table.to(device="cuda", dtype=torch.bfloat16)
    assert table._requires_regular_checkpoint_loading
    assert table.weight.device.type == table.scale.device.type == "cpu"
    assert table.weight.is_pinned() and table.scale.is_pinned()
    assert table.weight.dtype == torch.float8_e4m3fn
    assert table.scale.dtype == torch.float8_e8m0fnu
    assert table_pointers == (table.weight.data_ptr(), table.scale.data_ptr())
    assert module.short_conv is None
    assert isinstance(module.kv_proj, EngramFp8Projection)
    method = module.kv_proj.quant_method
    assert method.use_cutlass, "dequantized WKV is not native FP8 execution"
    assert method.backend == "trtllm"
    assert module.kv_proj._use_flashinfer_mxfp8_decode_graph_default

    table_weight = torch.randn(sum(buckets), 128).to(torch.float8_e4m3fn)
    table_scale = torch.randint(125, 130, (sum(buckets), 4), dtype=torch.uint8)
    table.load_weights([{"weight": table_weight, "scale": table_scale.view(torch.float8_e8m0fnu)}])
    weight = torch.randn(1280, 512).to(torch.float8_e4m3fn)
    scale = torch.randint(123, 130, (40, 16), dtype=torch.uint8)
    checkpoint = {"layers.1.engram.wkv.weight": weight, "layers.1.engram.wkv.scale": scale}
    forwarded = v41._remap_deepseek_v41_checkpoint_keys(checkpoint, num_hidden_layers=2)
    stem = "model.layers.1.engram.kv_proj"
    assert forwarded[stem + ".weight"] is weight
    assert forwarded[stem + ".scale"] is scale
    assert forwarded.census.folded == 0
    module.kv_proj.load_weights(
        [{"weight": forwarded[stem + ".weight"], "scale": forwarded[stem + ".scale"]}]
    )
    torch.testing.assert_close(
        module.kv_proj.weight.view(torch.uint8).cpu(), weight.view(torch.uint8), rtol=0, atol=0
    )
    module.query_norm_weight.copy_(torch.randn_like(module.query_norm_weight))
    module.key_norm_weight.copy_(torch.randn_like(module.key_norm_weight))
    module.post_load_weights()
    assert module._gate_norm_product.dtype == torch.float32
    pointers = (
        table.weight.data_ptr(),
        table.scale.data_ptr(),
        module._gate_norm_product.data_ptr(),
    )
    module.warmup_kernels()

    if add_residual:
        # Release gate geometry, with a small unused projection and table.
        gate_config = replace(config, hidden_size=5120, n_embed_per_ngram=64)
        with torch.device("cuda"):
            gate_module = v41.DeepseekV41Engram(1, gate_config, vocab_sizes_flat=buckets)
        gate_module.query_norm_weight.copy_(torch.randn_like(gate_module.query_norm_weight))
        gate_module.key_norm_weight.copy_(torch.randn_like(gate_module.key_norm_weight))
        gate_module.post_load_weights()
        launch = Mock(wraps=engram_functional._engram_gate_kernel.run)
        sm103_warmup_calls: list[bool] = []
        with monkeypatch.context() as gate_patch:
            gate_patch.setattr(engram_functional._engram_gate_kernel, "run", launch)
            if engram_functional.engram_sm103_supported():
                orig_warmup_sm103 = torch.ops.trtllm.engram_gate_sm103

                def _spy_warmup_sm103(*args, **kwargs):
                    sm103_warmup_calls.append(bool(args[5]))
                    return orig_warmup_sm103(*args, **kwargs)

                gate_patch.setattr(torch.ops.trtllm, "engram_gate_sm103", _spy_warmup_sm103)
            gate_module.warmup_kernels()
        if engram_functional.engram_sm103_supported():
            # On SM103, the precomputed-weight call dispatches to engram_gate_sm103 instead of Triton.
            assert [call.kwargs["PRECOMPUTED_WEIGHT"] for call in launch.call_args_list] == [False]
            assert sm103_warmup_calls == [True]
        else:
            assert [call.kwargs["PRECOMPUTED_WEIGHT"] for call in launch.call_args_list] == [
                False,
                torch.cuda.get_device_capability() in ((10, 3), (10, 7)),
            ]
        gate_hidden = torch.randn(3, 4, 5120, dtype=torch.bfloat16, device="cuda")
        gate_kv = torch.randn(3, 25600, dtype=torch.bfloat16, device="cuda")
        expected_gate = _reference_v41_engram_gate(
            gate_hidden,
            gate_kv,
            gate_module.query_norm_weight,
            gate_module.key_norm_weight,
            gate_config.norm_eps,
            True,
        )
        for product in (None, gate_module._gate_norm_product):
            actual_gate = v41.engram_gate(
                gate_hidden,
                gate_kv,
                gate_module.query_norm_weight,
                gate_module.key_norm_weight,
                gate_config.norm_eps,
                add_residual=True,
                norm_weight_product=product,
            )
            torch.testing.assert_close(actual_gate, expected_gate, rtol=8e-3, atol=2e-6)
    else:
        # Also cover SM103 engram_gate_sm103 with add_residual=False (delta output).
        gate_config = replace(config, hidden_size=5120, n_embed_per_ngram=64)
        with torch.device("cuda"):
            gate_module = v41.DeepseekV41Engram(1, gate_config, vocab_sizes_flat=buckets)
        gate_module.query_norm_weight.copy_(torch.randn_like(gate_module.query_norm_weight))
        gate_module.key_norm_weight.copy_(torch.randn_like(gate_module.key_norm_weight))
        gate_module.post_load_weights()
        gate_hidden = torch.randn(3, 4, 5120, dtype=torch.bfloat16, device="cuda")
        gate_kv = torch.randn(3, 25600, dtype=torch.bfloat16, device="cuda")
        expected_delta = _reference_v41_engram_gate(
            gate_hidden,
            gate_kv,
            gate_module.query_norm_weight,
            gate_module.key_norm_weight,
            gate_config.norm_eps,
            False,
        )
        # Automatic SM103 dispatch is scoped to add_residual=True, hc=4 (matching Triton's
        # precomputed 4-warp specialization); verify add_residual=False routes to Triton while
        # direct torch.ops.trtllm.engram_gate_sm103(..., add_residual=False) still matches ref.
        if engram_functional.engram_sm103_supported():
            orig_sm103_gate = torch.ops.trtllm.engram_gate_sm103
            delta_calls: list[bool] = []

            def _spy_sm103_gate(*args, **kwargs):
                delta_calls.append(bool(args[5]))
                return orig_sm103_gate(*args, **kwargs)

            with monkeypatch.context() as mp_delta:
                mp_delta.setattr(torch.ops.trtllm, "engram_gate_sm103", _spy_sm103_gate)
                actual_delta = v41.engram_gate(
                    gate_hidden,
                    gate_kv,
                    gate_module.query_norm_weight,
                    gate_module.key_norm_weight,
                    gate_config.norm_eps,
                    add_residual=False,
                    norm_weight_product=gate_module._gate_norm_product,
                )
            assert delta_calls == []
            direct_delta = torch.empty_like(gate_hidden)
            assert gate_module._gate_norm_product is not None
            torch.ops.trtllm.engram_gate_sm103(
                gate_hidden,
                gate_kv,
                gate_module._gate_norm_product,
                direct_delta,
                gate_config.norm_eps,
                False,
                False,
            )
            torch.testing.assert_close(direct_delta, expected_delta, rtol=8e-3, atol=2e-6)
        else:
            actual_delta = v41.engram_gate(
                gate_hidden,
                gate_kv,
                gate_module.query_norm_weight,
                gate_module.key_norm_weight,
                gate_config.norm_eps,
                add_residual=False,
                norm_weight_product=gate_module._gate_norm_product,
            )
        torch.testing.assert_close(actual_delta, expected_delta, rtol=8e-3, atol=2e-6)

    table_reference = (
        table_weight.float() * torch.exp2(table_scale.float() - 127).repeat_interleave(32, 1)
    ).cuda()
    reference_offsets = torch.tensor(
        [sum(buckets[:head]) for head in range(len(buckets))], device="cuda"
    )
    expanded_scale = (
        torch.exp2(scale.float() - 127).repeat_interleave(32, 0).repeat_interleave(32, 1)
    )
    projection_reference = (weight.float() * expanded_scale).cuda().t()

    def check_output(
        hidden: torch.Tensor,
        hashes: torch.Tensor,
        embeddings: torch.Tensor,
        kv: torch.Tensor,
        actual: torch.Tensor,
    ) -> None:
        expected_embeddings = (
            table_reference[hashes + reference_offsets].flatten(1).to(hidden.dtype)
        )
        torch.testing.assert_close(embeddings, expected_embeddings, rtol=0, atol=0)
        reference_kv = expected_embeddings.float() @ projection_reference
        assert torch.isfinite(kv).all() and reference_kv.norm() > 0
        # Preserve the native W8A8 tolerance; checkpoint bytes and lookup are exact.
        assert (kv.float() - reference_kv).norm() / reference_kv.norm() < 0.04
        expected = _reference_v41_engram_gate(
            hidden,
            kv,
            module.query_norm_weight,
            module.key_norm_weight,
            config.norm_eps,
            add_residual,
        )
        assert actual.dtype == torch.bfloat16 and actual.is_contiguous()
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, rtol=8e-3, atol=2e-6)

    prompt = [11, 13, 15]
    hashes = _hashes(aggregate, prompt, range(len(prompt)))
    hidden = torch.randn(3, 4, 256, dtype=torch.bfloat16, device="cuda")
    embeddings = module.precompute(hashes)
    kv = module.precompute_kv(embeddings)
    actual = module(hidden, embeddings, add_residual=add_residual)
    check_output(hidden, hashes, embeddings, kv, actual)

    input_ids = torch.tensor([17], device="cuda")
    position_ids = torch.tensor([3], device="cuda")
    lengths = torch.tensor([1], dtype=torch.int32)
    hidden = torch.randn(1, 4, 256, dtype=torch.bfloat16, device="cuda")
    generation.compute_hashes(input_ids)
    captured_hashes = generation._cached_hashes[1]
    hash_pointer = captured_hashes.data_ptr()

    def forward() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        embeddings = module.precompute(generation.compute_hashes(input_ids)[1])
        kv = module.precompute_kv(embeddings)
        return (
            embeddings,
            kv,
            module(hidden, embeddings, add_residual=add_residual, precomputed_kv=kv),
        )

    assert method.enable_flashinfer_auto(), (
        "the pinned Blackwell runtime must provide MXFP8 FlashInfer"
    )
    with flashinfer_mxfp8_autotune():
        forward()
    method.mark_flashinfer_autotuned()
    flashinfer = Mock(wraps=method._flashinfer_mxfp8)
    monkeypatch.setattr(method, "_flashinfer_mxfp8", flashinfer)
    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        for _ in range(3):
            forward()
    torch.cuda.current_stream().wait_stream(warm)
    torch.cuda.synchronize()
    assert flashinfer.call_count == 0, "eager execution must retain its native backend"
    graph = torch.cuda.CUDAGraph()
    with flashinfer_mxfp8_decode_graph_capture(), torch.cuda.graph(graph):
        embeddings, kv, actual = forward()
    capture_calls = flashinfer.call_count
    assert capture_calls > 0, "decode capture must use the tuned FlashInfer kernel"

    reads = []

    def get_tokens_range(beam: int, start: int, end: int) -> list[int]:
        reads.append((beam, start, end))
        return prompt[start:end]

    model = SimpleNamespace(model=SimpleNamespace(use_engram=True, engram_hash_provider=generation))
    request = LlmRequest(
        request_id=41,
        max_new_tokens=3,
        input_tokens=prompt,
        sampling_config=SamplingConfig(1),
        is_streaming=False,
        draft_tokens=None,
    )
    monkeypatch.setattr(request, "get_tokens_range", get_tokens_range)
    v41.DeepseekV41ForCausalLM.prepare_disagg_generation_request(
        (model),
        request,
    )
    assert reads == [(0, 1, 3)]
    assert 41 in generation._pending_history_seeds
    previous_hashes = None
    for position, token in enumerate([21, 23, 25], start=len(prompt)):
        input_ids.fill_(token)
        position_ids.fill_(position)
        if position < 5:
            hidden.copy_(torch.randn_like(hidden))
        else:
            hidden.zero_()
        refreshed = generation.refresh_captured_hashes(
            input_ids,
            position_ids=position_ids,
            request_ids=[41],
            seq_lens_host=lengths,
            max_seq_len=64,
        )[1]
        assert refreshed.data_ptr() == hash_pointer
        expected_hashes = _hashes(aggregate, [token], [position])
        torch.testing.assert_close(refreshed, expected_hashes, rtol=0, atol=0)
        if previous_hashes is not None:
            assert not torch.equal(refreshed, previous_hashes)
        previous_hashes = refreshed.clone()
        graph.replay()
        torch.cuda.synchronize()
        check_output(hidden, expected_hashes, embeddings, kv, actual)
        native_kv = module.precompute_kv(embeddings)
        assert flashinfer.call_count == capture_calls
        assert isinstance(kv, torch.Tensor)
        assert isinstance(native_kv, torch.Tensor)
        assert (kv.float() - native_kv.float()).norm() / native_kv.float().norm() < 1e-3
        assert not generation._pending_history_seeds
        assert pointers == (
            table.weight.data_ptr(),
            table.scale.data_ptr(),
            module._gate_norm_product.data_ptr(),
        )
    assert reads == [(0, 1, 3)], "later decode steps must not reseed prompt history"
    v41.DeepseekV41ForCausalLM.release_request_state(model, 41)
    assert 41 not in generation._pending_history_seeds
    assert 41 not in generation._history_row_of


def _check_host_numa(tensor: torch.Tensor) -> None:
    """``tensor`` is pinned and, with host-NUMA VMM, mapped on the GPU's host NUMA node."""
    assert tensor.device.type == "cpu" and tensor.is_pinned()
    numa_node = engram_module.host_numa_node(torch.cuda.current_device())
    if numa_node is None:
        return
    _, handle = cuda.cuMemRetainAllocationHandle(tensor.data_ptr())
    _, properties = cuda.cuMemGetAllocationPropertiesFromHandle(handle)
    cuda.cuMemRelease(handle)
    assert properties.location.type == cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST_NUMA
    assert properties.location.id == numa_node


def _sharded_lookup_reference(
    table: engram_module.ShardedFp8MultiHeadEmbedding, indices: torch.Tensor
) -> torch.Tensor:
    """Dequantize owned rows on the host; row shards return zero for unowned rows."""
    heads = slice(table.head_start, table.head_start + table.num_local_heads)
    index = indices[:, heads].cpu() + table.offsets.cpu()
    owned = None
    if not table.shard_heads:
        owned = (index >= table.vocab_start_idx) & (index < table.vocab_end_idx)
        index = torch.where(owned, index - table.vocab_start_idx, 0)
    scale = torch.exp2(table.scale.view(torch.uint8).float() - 127)
    rows = table.weight.float() * scale.repeat_interleave(table.block_size, dim=1)
    values = rows[index]
    if not table.shard_heads:
        values = torch.where(owned[..., None], values, 0)
    return values.to(table.dtype)


def _host_table(
    buckets: list[int], tp_size: int, tp_rank: int, device: int = 0, *, check_numa: bool = True
) -> engram_module.ShardedFp8MultiHeadEmbedding:
    """Build, move and fill a table whose weight and scale shards stay in host memory."""
    with torch.device(f"cuda:{device}"):
        table = engram_module.ShardedFp8MultiHeadEmbedding(
            buckets, 128, dtype=torch.bfloat16, tp_size=tp_size, tp_rank=tp_rank
        )
    pointers = (table.weight.data_ptr(), table.scale.data_ptr())
    table.cuda(device)
    assert pointers == (table.weight.data_ptr(), table.scale.data_ptr())
    if check_numa:
        _check_host_numa(table.weight)
        _check_host_numa(table.scale)
    rows = sum(buckets)
    table.load_weights(
        [
            {
                "weight": torch.randn(rows, 128).to(torch.float8_e4m3fn),
                "scale": torch.randint(120, 135, (rows, 4), dtype=torch.uint8).view(
                    torch.float8_e8m0fnu
                ),
            }
        ]
    )
    # The device view aliases the host table instead of copying it.
    weight_view, scale_view = table.storage()
    assert weight_view.device == scale_view.device == torch.device("cuda", device)
    assert weight_view.data_ptr() == table.weight.data_ptr()
    assert scale_view.data_ptr() == table.scale.data_ptr()
    return table


@pytest.mark.skipif(not torch.cuda.is_available(), reason="UVA lookup requires CUDA")
@pytest.mark.parametrize(
    "num_heads,tp_size,tp_rank",
    [(4, 2, 1), (3, 2, 1)],
    ids=["head_shard-background", "row_shard-background"],
)
@torch.no_grad()
def test_sharded_fp8_lookup_host_tables(num_heads: int, tp_size: int, tp_rank: int) -> None:
    """Host tables map on the GPU's host NUMA node and look up exactly."""
    torch.manual_seed(7)
    buckets = [16411 + 6 * head for head in range(num_heads)]
    table = _host_table(buckets, tp_size, tp_rank)
    assert table.shard_heads == (tp_size > 1 and num_heads % tp_size == 0)
    indices = torch.stack([torch.randint(0, n, (517,)) for n in buckets], dim=1).cuda()
    actual = table(indices, background=True)
    torch.cuda.synchronize()
    expected = _sharded_lookup_reference(table, indices)
    assert expected.count_nonzero() > 0
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="UVA lookup requires CUDA")
@pytest.mark.parametrize(
    "num_heads", [4, 3], ids=["head_shard-background-gpu0", "row_shard-background-gpu0"]
)
@torch.no_grad()
def test_sharded_fp8_lookup_after_host_numa_oom(
    monkeypatch: pytest.MonkeyPatch, num_heads: int
) -> None:
    """A local NUMA OOM that outlasts page-cache eviction preserves exact host-table lookup for both shard layouts."""
    if host_memory.host_numa_node(0) is None:
        pytest.skip("host NUMA VMM is unavailable")
    create = Mock(return_value=(cuda.CUresult.CUDA_ERROR_OUT_OF_MEMORY,))
    monkeypatch.setattr(cuda, "cuMemCreate", create)
    # A free eviction lock and an eviction that reports success without running its child: each table
    # retries once, then falls back.
    monkeypatch.setattr(
        host_memory,
        "_eviction_lock",
        (lambda mode: contextlib.nullcontext((-1, False))),
    )
    evict = Mock(return_value=True)
    monkeypatch.setattr(
        host_memory,
        "evict_numa_node_page_cache",
        (evict),
    )
    torch.manual_seed(11)
    buckets = [16411 + 6 * head for head in range(num_heads)]
    table = _host_table(buckets, tp_size=2, tp_rank=1, check_numa=False)
    assert create.call_count == 4 and evict.call_count == 2
    assert table.weight.is_pinned() and table.scale.is_pinned()
    indices = torch.stack([torch.randint(0, n, (517,)) for n in buckets], dim=1).cuda()
    actual = table(indices, background=True)
    torch.cuda.synchronize()
    expected = _sharded_lookup_reference(table, indices)
    assert expected.count_nonzero() > 0
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Engram hashing requires CUDA")
def test_engram_hashes_retain_only_captured_and_latest_shapes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Context passes of many token counts keep only the captured shape's buffers and the latest
    pass's, match the general path exactly, and a graph captured in between keeps replaying right."""
    layers, ngram, heads = (1, 15), 4, 3
    bound = torch.iinfo(torch.int64).max // 256
    mapping = SimpleNamespace(
        compressed_tokenizer=SimpleNamespace(lookup_table=torch.arange(256) // 2),
        pad_id=0,
        layer_multipliers={
            layer: torch.tensor([bound - 2 * (layer + i) for i in range(ngram)]) for layer in layers
        },
        vocab_size_across_layers={
            layer: [[101 + 2 * (o * heads + h) for h in range(heads)] for o in range(ngram - 1)]
            for layer in layers
        },
    )
    monkeypatch.setattr(
        engram_module,
        "NgramHashMapping",
        (lambda **kwargs: mapping),
    )
    config = EngramConfig(layer_ids=list(layers), max_ngram_size=ngram, n_head_per_ngram=heads)
    provider, reference = EngramHashProvider(config), EngramHashProvider(config)
    monkeypatch.setattr(reference, "_compute_decode_hashes", lambda *args: None)
    generator = torch.Generator().manual_seed(29)

    def arguments(requests: dict[int, list[int]], padded: int | None = None) -> dict:
        return dict(
            input_ids=torch.tensor(sum(requests.values(), []), device="cuda"),
            position_ids=torch.tensor(
                [p for tokens in requests.values() for p in range(len(tokens))], device="cuda"
            ),
            request_ids=list(requests),
            seq_lens_host=torch.tensor([len(t) for t in requests.values()], dtype=torch.int32),
            max_seq_len=1024,
            padded_num_tokens=padded,
        )

    def release(requests: dict[int, list[int]]) -> None:
        for request_id in requests:
            provider.release_request_state(request_id)
            reference.release_request_state(request_id)

    def decode(step: int) -> dict[int, list[int]]:
        return {9000 + 10 * step + i: [(7 * step + 3 * i) % 256] for i in range(3)}

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    capture = arguments(decode(0), padded=4)
    with torch.cuda.stream(stream):
        warm = provider.compute_hashes(**capture)
    stream.synchronize()
    pointers = {layer: value.data_ptr() for layer, value in warm.items()}
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = {
            layer: value.clone() for layer, value in provider.compute_hashes(**capture).items()
        }
    release(decode(0))
    captured_shape = tuple((4, (ngram - 1) * heads) for _ in layers)

    sizes = [1, 3, 7, 16, 31, 64, 97, 128, 200, 255, 333, 401, 512, 640, 777, 1000, 90, 45, 9, 2]
    for step, size in enumerate(sizes, start=1):
        requests = {step: torch.randint(0, 256, (size,), generator=generator).tolist()}
        kwargs = arguments(requests)
        actual, expected = provider.compute_hashes(**kwargs), reference.compute_hashes(**kwargs)
        for layer in layers:
            torch.testing.assert_close(actual[layer], expected[layer], rtol=0, atol=0)
        release(requests)
        retained = set(provider._cached_hashes_store)
        assert retained == {captured_shape, tuple((size, (ngram - 1) * heads) for _ in layers)}
        if step % 4 == 0:
            kwargs = arguments(decode(step), padded=4)
            with torch.cuda.stream(stream):
                refreshed = provider.refresh_captured_hashes(**kwargs)
                expected = reference.compute_hashes(**kwargs)
                graph.replay()
            stream.synchronize()
            assert {layer: value.data_ptr() for layer, value in refreshed.items()} == pointers
            for layer in layers:
                torch.testing.assert_close(captured[layer], expected[layer], rtol=0, atol=0)
            release(decode(step))


class _OwnerRows:
    """Checkpoint rows whose first read, by the owner, lets the next processes start; with
    ``imported`` it reads its rows only once an importer finished ``load_weights``."""

    def __init__(self, rows: torch.Tensor, loading, imported=None) -> None:
        self.rows, self.loading, self.imported = rows, loading, imported

    def __getitem__(self, index):
        self.loading.set()
        # Meanwhile the next processes join this owner.
        if self.imported is not None:
            if not self.imported.wait(timeout=120):
                raise TimeoutError("an importer waited for the table inside load_weights")
        else:
            time.sleep(3)
        return self.rows[index]


def _node_shared_table_process(
    rank: int, scenario: str, key: str, loading, imported, write, written, results
) -> None:
    """A worker builds a table with the share key as the model loader does and looks it up; then the
    owner overwrites a row and every other process reports whether its table shows it."""
    torch.cuda.set_device(0)
    torch.manual_seed(13)
    buckets = [16411 + 6 * head for head in range(4)]
    rows = sum(buckets)
    checkpoint = {
        "weight": torch.randn(rows, 128).to(torch.float8_e4m3fn),
        "scale": torch.randint(120, 135, (rows, 4), dtype=torch.uint8).view(torch.float8_e8m0fnu),
    }
    indices = torch.stack([torch.randint(0, n, (517,)) for n in buckets], dim=1).cuda()
    with MetaInitMode():
        plain = engram_module.ShardedFp8MultiHeadEmbedding(buckets, 128, dtype=torch.bfloat16)
    plain.cuda()
    plain.load_weights([checkpoint])
    with torch.no_grad():
        expected = plain(indices).cpu()
    del plain

    if rank == 0:
        if scenario == "owner_numa_oom":
            cuda.cuMemCreate = Mock(return_value=(cuda.CUresult.CUDA_ERROR_OUT_OF_MEMORY,))
            # Eviction reports success without running its child, so the owner retries once.
            host_memory.evict_numa_node_page_cache = Mock(return_value=True)
        # A rank of a multi-rank worker must not wait inside load_weights for another worker.
        gate = imported if scenario == "import_before_fill" else None
        checkpoint = {
            **checkpoint,
            "weight": _OwnerRows(checkpoint["weight"], loading, gate),
        }
    if rank > 0 and not loading.wait(timeout=300):
        raise TimeoutError("the owner did not start loading the table")
    with MetaInitMode():
        table = engram_module.ShardedFp8MultiHeadEmbedding(
            buckets, 128, dtype=torch.bfloat16, share_key=key
        )
    table.cuda()
    table.load_weights([checkpoint])
    if rank == 1:
        imported.set()
    table.post_load_weights()
    with torch.no_grad():
        results.put((rank, torch.equal(table(indices).cpu(), expected)))
    row = table.weight.view(torch.uint8)[0]
    if rank == 0:
        if not write.wait(timeout=600):
            raise TimeoutError("no write request")
        row.fill_(0x5A)
        written.set()
    else:
        if not written.wait(timeout=600):
            raise TimeoutError("the owner did not write")
        results.put((rank, bool((row == 0x5A).all())))


def _collect(results, count: int, processes, deadline: float) -> list:
    """``count`` results of the table processes; fails once one of them exits with an error."""
    outcomes = []
    while len(outcomes) < count:
        try:
            outcomes.append(results.get(timeout=5))
        except queue.Empty:
            assert all(process.exitcode in (None, 0) for process in processes)
            assert time.monotonic() < deadline, "the table processes timed out"
    return outcomes


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
@pytest.mark.parametrize("scenario", ["owner_numa_oom", "import_before_fill"])
def test_sharded_fp8_tables_node_shared(monkeypatch: pytest.MonkeyPatch, scenario: str) -> None:
    """One process per GPU loads a node-shared table and the others map that copy in place, finish
    load_weights before the owner fills it and wait in post_load_weights."""
    if host_memory.host_numa_node(0) is None:
        pytest.skip("host NUMA VMM is unavailable")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpus = visible.split(",") if visible else [str(i) for i in range(torch.cuda.device_count())]
    gpus = gpus[:4]
    context = multiprocessing.get_context("spawn")
    loading = context.Event()
    imported, write, written = context.Event(), context.Event(), context.Event()
    results = context.Queue()
    key = uuid.uuid4().hex
    processes = [
        context.Process(
            target=_node_shared_table_process,
            args=(rank, scenario, key, loading, imported, write, written, results),
        )
        for rank in range(len(gpus))
    ]
    for gpu, process in zip(gpus, processes):
        # Launchers start each single-process worker with only its own GPU visible.
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", gpu)
        process.start()
    try:
        deadline = time.monotonic() + 600
        lookups = _collect(results, len(processes), processes, deadline)
        write.set()
        sightings = _collect(results, len(processes) - 1, processes, deadline)
    finally:
        write.set()
        written.set()
        for process in processes:
            process.join(timeout=120)
        for process in processes:
            if process.is_alive():
                process.kill()
                process.join()
    assert all(process.exitcode == 0 for process in processes)
    assert all(equal for _, equal in lookups)
    # Importers read the owner's memory in place.
    assert all(seen for _, seen in sightings)


def _allocation_numa_node(tensor: torch.Tensor) -> int | None:
    """Host NUMA node of the VMM allocation behind ``tensor``; None for other memory."""
    result, handle = cuda.cuMemRetainAllocationHandle(tensor.data_ptr())
    if result != cuda.CUresult.CUDA_SUCCESS:
        return None
    _, properties = cuda.cuMemGetAllocationPropertiesFromHandle(handle)
    cuda.cuMemRelease(handle)
    if properties.location.type != cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST_NUMA:
        return None
    return properties.location.id


def _numa_placement_process(
    gpu: str, tp_size: int, tp_rank: int, after, joining, done, wait_s: float, key: str, results
) -> None:
    """Join shard ``tp_rank`` of a node-shared table (2 s after ``after`` is set, if given); report
    ownership, the owner's allocation node, and whether rows and lookups match a private copy."""
    torch.cuda.set_device(0)
    engram_module._OFF_HOME_CLAIM_WAIT_S = wait_s
    torch.manual_seed(17)
    buckets = [16411 + 6 * head for head in range(4)]
    rows = sum(buckets)
    checkpoint = {
        "weight": torch.randn(rows, 128).to(torch.float8_e4m3fn),
        "scale": torch.randint(120, 135, (rows, 4), dtype=torch.uint8).view(torch.float8_e8m0fnu),
    }
    indices = torch.stack([torch.randint(0, n, (517,)) for n in buckets], dim=1).cuda()
    shard = {"tp_size": tp_size, "tp_rank": tp_rank}
    with MetaInitMode():
        private = engram_module.ShardedFp8MultiHeadEmbedding(
            buckets, 128, dtype=torch.bfloat16, **shard
        )
    private.cuda()
    private.load_weights([checkpoint])
    with torch.no_grad():
        expected = private(indices).cpu()
    expected_rows = [tensor.view(torch.uint8).clone() for tensor in (private.weight, private.scale)]
    del private

    if after is not None:
        if not after.wait(timeout=300):
            raise TimeoutError("the worker to follow did not start joining")
        time.sleep(2)
    joining.set()
    with MetaInitMode():
        table = engram_module.ShardedFp8MultiHeadEmbedding(
            buckets, 128, dtype=torch.bfloat16, share_key=key, **shard
        )
    table.cuda()
    table.load_weights([checkpoint])
    table.post_load_weights()
    with torch.no_grad():
        actual = table(indices).cpu()
    shared = table._share is not None
    owner = shared and table._share._listener is not None
    rows_equal = all(
        torch.equal(tensor.view(torch.uint8), rows)
        for tensor, rows in zip((table.weight, table.scale), expected_rows)
    )
    lookups_equal = torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    node = _allocation_numa_node(table.weight) if owner else None
    results.put((gpu, owner, shared, node, rows_equal, lookups_equal))
    # Owners serve their tables until every worker has reported, as a running server would.
    if not done.wait(timeout=600):
        raise TimeoutError("the test did not finish")


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs GPUs on two host NUMA nodes")
def test_sharded_fp8_tables_node_shared_numa_placement(monkeypatch: pytest.MonkeyPatch) -> None:
    """Shard r of a 2-way split is owned and allocated on host node r although a worker off that
    node joins first, and rows and lookups match a private copy bit for bit."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpus = visible.split(",") if visible else [str(i) for i in range(torch.cuda.device_count())]
    gpu_nodes = [host_memory.host_numa_node(index) for index in range(len(gpus))]
    if None in gpu_nodes or len(set(gpu_nodes)) < 2:
        pytest.skip("needs host NUMA VMM and GPUs on two host NUMA nodes")
    host_nodes = sorted(set(gpu_nodes))
    by_node = [[g for g, n in zip(gpus, gpu_nodes) if n == node] for node in host_nodes[:2]]
    if min(len(on_node) for on_node in by_node) < 2:
        pytest.skip("needs two GPUs on each of two host NUMA nodes")
    (a0, a1), (b0, b1) = by_node[0][:2], by_node[1][:2]
    # Workers as (gpu, tp_size, tp_rank, index of the worker this one joins after): each shard has a
    # worker on both nodes, like DEP2 instances on GPUs (0, 2) and (3, 1), and the one off the
    # shard's home node joins first.
    wait_s = 60.0
    workers = [(a0, 2, 0, 1), (b0, 2, 0, None), (b1, 2, 1, 3), (a1, 2, 1, None)]
    owners = {a0: host_nodes[0], b1: host_nodes[1]}
    context = multiprocessing.get_context("spawn")
    joining = [context.Event() for _ in workers]
    done = context.Event()
    results = context.Queue()
    key = uuid.uuid4().hex
    processes = []
    for index, (gpu, tp_size, tp_rank, after) in enumerate(workers):
        process = context.Process(
            target=_numa_placement_process,
            args=(
                gpu,
                tp_size,
                tp_rank,
                None if after is None else joining[after],
                joining[index],
                done,
                wait_s,
                key,
                results,
            ),
        )
        # Launchers start each single-process worker with only its own GPU visible.
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", gpu)
        process.start()
        processes.append(process)
    try:
        outcomes = _collect(results, len(processes), processes, time.monotonic() + 600)
    finally:
        done.set()
        for process in processes:
            process.join(timeout=120)
        for process in processes:
            if process.is_alive():
                process.kill()
                process.join()
    assert all(process.exitcode == 0 for process in processes)
    assert all(shared and rows and lookups for _, _, shared, _, rows, lookups in outcomes), outcomes
    owned = {gpu: node for gpu, owner, _, node, _, _ in outcomes if owner}
    assert owned == owners, owned


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Engram FP8 execution requires CUDA")
@pytest.mark.parametrize("tp", [4, 8])
@torch.no_grad()
def test_v41_wkv_shards_match_replicated_columns(monkeypatch: pytest.MonkeyPatch, tp: int) -> None:
    """Each rank's column shard of the precomputed Engram WKV equals the replicated
    projection's columns bit for bit, eagerly (native GEMM) and with the tuned decode-graph
    backends, at every decode size the precompute serves."""
    if torch.cuda.get_device_capability()[0] != 10 or not hasattr(
        torch.ops.trtllm, "mxfp8_mxfp8_gemm"
    ):
        pytest.skip("Native MXFP8 Engram WKV requires a compiled Blackwell backend")
    monkeypatch.delenv("TRTLLM_MXFP8_GEMM_BACKEND", raising=False)
    torch.manual_seed(173)
    out_features, in_features = 2048, 512
    with torch.device("cuda"):
        full = EngramFp8Projection(in_features, out_features, torch.bfloat16)
    weight = torch.randn(out_features, in_features).to(torch.float8_e4m3fn)
    scale = torch.randint(118, 126, (out_features // 32, in_features // 32), dtype=torch.uint8)
    full.load_weights([{"weight": weight, "scale": scale}])
    shards = [v41._wkv_shard_projection(full, rank, tp) for rank in range(tp)]
    rows = out_features // tp
    for rank, shard in enumerate(shards):
        assert shard.out_features == rows
        # The E4M3 rows are a view of the replicated weight, not a copy.
        assert shard.weight.data_ptr() == full.weight.data_ptr() + rank * rows * in_features
    inputs = {
        m: torch.randn(m, in_features, device="cuda").bfloat16() * 3 for m in (1, 6, 40, 48, 64)
    }

    def check() -> None:
        for m, x in inputs.items():
            expected = full(x)
            actual = torch.cat([shard(x) for shard in shards], dim=1)
            assert torch.equal(actual, expected), f"M={m}"

    check()
    methods = [full.quant_method] + [shard.quant_method for shard in shards]
    if not all(method.enable_flashinfer_auto() for method in methods):
        pytest.skip("the pinned Blackwell runtime must provide MXFP8 FlashInfer")
    with flashinfer_mxfp8_autotune(), flashinfer_mxfp8_decode_graph_capture():
        check()
    for method in methods:
        method.mark_flashinfer_autotuned()
    with flashinfer_mxfp8_decode_graph_capture():
        check()


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="SM103 Engram kernel test requires CUDA")
@pytest.mark.parametrize(
    "has_post,batch_size,valid_rows,use_mask",
    [
        pytest.param(False, 0, 0, False, id="empty"),
        pytest.param(False, 1, 1, False, id="single_row-no_post"),
        pytest.param(True, 1, 1, False, id="single_row-with_post"),
        pytest.param(False, 13, 5, False, id="mixed_step_partial-no_post"),
        pytest.param(True, 13, 5, False, id="mixed_step_partial-with_post"),
        pytest.param(False, 13, 5, True, id="mixed_step_partial_mask-no_post"),
        pytest.param(True, 13, 5, True, id="mixed_step_partial_mask-with_post"),
        pytest.param(False, 13, 0, False, id="mixed_step_zero_valid-no_post"),
        pytest.param(True, 13, 0, False, id="mixed_step_zero_valid-with_post"),
        pytest.param(False, 17, 17, True, id="multimodal_mask-no_post"),
        pytest.param(True, 17, 17, True, id="multimodal_mask-with_post"),
        pytest.param(False, 129, 129, False, id="cross_128_sf_tile-no_post"),
        pytest.param(True, 129, 129, False, id="cross_128_sf_tile-with_post"),
    ],
)
@torch.no_grad()
def test_sm103_engram_fused_gate_collapse_norm(
    has_post: bool, batch_size: int, valid_rows: int, use_mask: bool
) -> None:
    """Verify 1-ahead fused EngramGate + mHC Collapse + RMSNorm (+ MXFP8) across mixed-step and boundary shapes."""
    if not engram_functional.engram_sm103_supported():
        pytest.skip("SM103 Engram kernels require SM103")

    torch.manual_seed(2026)
    hc, dim = 4, 5120
    engram_eps, norm_eps = 1e-5, 1e-6

    hidden_in = torch.randn((batch_size, hc, dim), dtype=torch.bfloat16, device="cuda") * 0.5
    x_prev = (
        torch.randn((batch_size, dim), dtype=torch.bfloat16, device="cuda") * 0.5
        if has_post
        else None
    )
    post_mix = (
        torch.randn((batch_size, hc), dtype=torch.float32, device="cuda") * 0.3
        if has_post
        else None
    )
    comb_mix = (
        torch.randn((batch_size, hc, hc), dtype=torch.float32, device="cuda") * 0.25
        if has_post
        else None
    )
    kv = (
        torch.randn((valid_rows, (hc + 1) * dim), dtype=torch.bfloat16, device="cuda") * 0.5
        if valid_rows > 0
        else None
    )
    q_w = torch.randn((hc, dim), dtype=torch.bfloat16, device="cuda")
    k_w = torch.randn((hc, dim), dtype=torch.bfloat16, device="cuda")
    gnp = (q_w.float() * k_w.float()).contiguous()
    pre_mix = torch.softmax(torch.randn((batch_size, hc), dtype=torch.float32, device="cuda"), -1)
    norm_weight = torch.randn((dim,), dtype=torch.bfloat16, device="cuda")
    token_mask = (
        (torch.arange(batch_size, device="cuda") % 3 != 0).to(torch.uint8) if use_mask else None
    )

    res_out = torch.empty_like(hidden_in)
    y_bf16 = torch.empty((batch_size, dim), dtype=torch.bfloat16, device="cuda")
    padded_m = ((batch_size + 127) // 128) * 128
    y_fp8 = torch.empty((batch_size, dim), dtype=torch.float8_e4m3fn, device="cuda")
    y_sf = torch.full((padded_m * (dim // 32),), 0xAB, dtype=torch.uint8, device="cuda")

    torch.ops.trtllm.engram_fused_gate_collapse_norm(
        x_prev,
        hidden_in,
        post_mix,
        comb_mix.reshape(batch_size, 16) if comb_mix is not None else None,
        kv,
        gnp,
        pre_mix,
        norm_weight,
        res_out,
        y_bf16,
        y_fp8,
        y_sf,
        token_mask,
        engram_eps,
        norm_eps,
        valid_rows,
    )
    if batch_size == 0:
        return

    # Reference computation in exact FP32 (avoid TF32 einsum/matmul) matching
    # mHC post -> Engram gate -> mHC collapse -> RMSNorm.
    if has_post:
        assert x_prev is not None and post_mix is not None and comb_mix is not None
        h_ref = (
            post_mix[:, :, None] * x_prev.float()[:, None, :]
            + (comb_mix[:, :, :, None] * hidden_in.float()[:, :, None, :]).sum(dim=1)
        ).to(torch.bfloat16)
    else:
        h_ref = hidden_in.clone()

    if valid_rows > 0:
        gated = _reference_v41_engram_gate(
            h_ref[:valid_rows], kv, q_w, k_w, engram_eps, add_residual=True
        )
        if token_mask is not None:
            gated = torch.where(
                token_mask[:valid_rows, None, None].bool(), gated, h_ref[:valid_rows]
            )
        h_ref[:valid_rows] = gated

    torch.testing.assert_close(res_out, h_ref, rtol=8e-3, atol=2e-3)

    collapsed = (pre_mix[:, :, None] * h_ref.float()).sum(dim=1).to(torch.bfloat16)
    rstd = torch.rsqrt(collapsed.float().square().mean(dim=-1, keepdim=True) + norm_eps)
    expected_y = (collapsed.float() * rstd * norm_weight.float()).to(torch.bfloat16)
    torch.testing.assert_close(y_bf16, expected_y, rtol=1.6e-2, atol=2e-3)

    # Verify exact MXFP8 payload + swizzled scale bytes against mxfp8_quantize and zeroed padding.
    from tensorrt_llm._torch.utils import unswizzle_sf

    sf_unswizzled = unswizzle_sf(y_sf, padded_m, dim, scaling_vector_size=32)
    if padded_m > batch_size:
        assert torch.all(sf_unswizzled[batch_size:] == 0)
    ref_fp8, ref_sf = torch.ops.trtllm.mxfp8_quantize(y_bf16, True)
    assert torch.equal(y_fp8.view(torch.uint8), ref_fp8.view(torch.uint8))
    assert torch.equal(y_sf.view(torch.uint8), ref_sf.view(torch.uint8))


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="SM103 decoder test requires CUDA")
@torch.no_grad()
def test_sm103_decoder_resolved_fused_engram_matches_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify DeepseekV41DecoderLayer resolved-state fused Engram path matches fallback
    with text + masked image rows and preserves input residual without in-place aliasing."""
    if not engram_functional.engram_sm103_supported():
        pytest.skip("SM103 Engram kernels require SM103")

    from types import SimpleNamespace

    from tensorrt_llm._torch.modules.mhc.hyper_connection import HCState

    torch.manual_seed(2027)
    num_rows, hc, dim = 2, 4, 5120
    buckets = [32] * 6
    engram_cfg = EngramConfig(
        max_ngram_size=4,
        n_head_per_ngram=2,
        n_embed_per_ngram=64,
        layer_ids=[1],
        hidden_size=dim,
        hc_mult=hc,
        dtype=torch.bfloat16,
    )
    with torch.device("cuda"):
        engram_mod = v41.DeepseekV41Engram(1, engram_cfg, vocab_sizes_flat=buckets)
    engram_mod.query_norm_weight.copy_(torch.randn_like(engram_mod.query_norm_weight))
    engram_mod.key_norm_weight.copy_(torch.randn_like(engram_mod.key_norm_weight))
    engram_mod.post_load_weights()

    norm_weight = torch.randn((dim,), dtype=torch.bfloat16, device="cuda")
    norm_eps = 1e-6

    class _StopAfterAttn(Exception):
        pass

    captured: dict[str, torch.Tensor] = {}

    class _StubHcAttn:
        mult = hc

        def lagged_coefficients(self, res, release_after_wait=False):
            captured["residual"] = res.clone()
            z = torch.zeros((res.shape[0], hc), dtype=torch.float32, device=res.device)
            return z, z, torch.zeros((res.shape[0], hc, hc), dtype=torch.float32, device=res.device)

        def pre_mapping_lagged(self, res, pre_mix, norm_weight, norm_eps, **kwargs):
            captured["residual"] = res.clone()
            collapsed = (pre_mix[:, :, None] * res.float()).sum(dim=1).to(torch.bfloat16)
            rstd = torch.rsqrt(collapsed.float().square().mean(dim=-1, keepdim=True) + norm_eps)
            layer_input = (collapsed.float() * rstd * norm_weight.float()).to(torch.bfloat16)
            pre, post, comb = self.lagged_coefficients(res)
            outputs = pre, post, comb, layer_input
            return (*outputs, None) if kwargs.get("return_coeff_event") else outputs

    class _StubAttn:
        def takes_mxfp8_input_for(self, _m):
            return False

        def __call__(self, *, hidden_states, **kwargs):
            captured["layer_input"] = hidden_states.clone()
            raise _StopAfterAttn()

    layer = v41.DeepseekV41DecoderLayer.__new__(v41.DeepseekV41DecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.layer_idx = 1
    layer.hidden_size = dim
    layer.engram = engram_mod
    layer.hc_attn = _StubHcAttn()
    layer.self_attn = _StubAttn()
    layer.input_layernorm = SimpleNamespace(weight=norm_weight, variance_epsilon=norm_eps)
    layer.disable_attn_allreduce = True
    layer._mhc_coeff_stream = None
    layer._mhc_attn_events = None
    layer._mhc_split = lambda *args, **kwargs: False
    layer._mhc_fused_allreduce = lambda: None

    residual_orig = torch.randn((num_rows, hc, dim), dtype=torch.bfloat16, device="cuda") * 0.5
    pre_mix = torch.softmax(torch.randn((num_rows, hc), dtype=torch.float32, device="cuda"), -1)
    kv = torch.randn((num_rows, (hc + 1) * dim), dtype=torch.bfloat16, device="cuda") * 0.5
    image_mask = torch.tensor([False, True], dtype=torch.bool, device="cuda")
    position_ids = torch.arange(num_rows, dtype=torch.int32, device="cuda")

    def run_once(enable_fused: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        captured.clear()
        res_in = residual_orig.clone()
        orig_fused = torch.ops.trtllm.engram_fused_gate_collapse_norm
        fused_calls = [0]

        def _spy_fused(*args, **kwargs):
            fused_calls[0] += 1
            return orig_fused(*args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(torch.ops.trtllm, "engram_fused_gate_collapse_norm", _spy_fused)
            if not enable_fused:
                mp.setattr(engram_functional, "engram_sm103_supported", lambda: False)
            with pytest.raises(_StopAfterAttn):
                layer.forward(
                    position_ids=position_ids,
                    hc_state=HCState.resolved(res_in, pre_mix=pre_mix),
                    attn_metadata=None,
                    engram_embeddings=v41._PrecomputedEngramKV(kv),
                    image_mask=image_mask,
                )
        return res_in, captured["residual"], captured["layer_input"], fused_calls[0]

    res_in_after_fused, fused_res, fused_li, fused_count = run_once(True)
    _, ref_res, ref_li, fallback_count = run_once(False)

    assert fused_count == 1
    assert fallback_count == 0
    # Resolved fused path must not mutate the caller's input residual buffer in place.
    assert torch.equal(res_in_after_fused, residual_orig)
    # Masked image row (row 1) must receive zero Engram delta.
    assert torch.equal(fused_res[1], residual_orig[1])
    torch.testing.assert_close(fused_res, ref_res, rtol=8e-3, atol=2e-3)
    torch.testing.assert_close(fused_li, ref_li, rtol=1.6e-2, atol=2e-3)

    # Verify full byte-range overlap check rejects partially overlapping views while
    # allowing disjoint views from the same backing tensor and producing exact outputs.
    base = torch.randn((4, hc, dim), dtype=torch.bfloat16, device="cuda")
    y_tmp = torch.empty((2, dim), dtype=torch.bfloat16, device="cuda")
    gnp = engram_mod._gate_norm_product
    assert gnp is not None
    with pytest.raises(RuntimeError, match="must not overlap"):
        torch.ops.trtllm.engram_fused_gate_collapse_norm(
            None,
            base[:2],
            None,
            None,
            kv,
            gnp,
            pre_mix,
            norm_weight,
            base[1:3],
            y_tmp,
            None,
            None,
            None,
            engram_mod.norm_eps,
            norm_eps,
            2,
        )
    ref_disjoint_res = torch.empty((2, hc, dim), dtype=torch.bfloat16, device="cuda")
    ref_disjoint_y = torch.empty((2, dim), dtype=torch.bfloat16, device="cuda")
    torch.ops.trtllm.engram_fused_gate_collapse_norm(
        None,
        base[:2].clone(),
        None,
        None,
        kv,
        gnp,
        pre_mix,
        norm_weight,
        ref_disjoint_res,
        ref_disjoint_y,
        None,
        None,
        None,
        engram_mod.norm_eps,
        norm_eps,
        2,
    )
    torch.ops.trtllm.engram_fused_gate_collapse_norm(
        None,
        base[:2],
        None,
        None,
        kv,
        gnp,
        pre_mix,
        norm_weight,
        base[2:4],
        y_tmp,
        None,
        None,
        None,
        engram_mod.norm_eps,
        norm_eps,
        2,
    )
    assert torch.equal(base[2:4], ref_disjoint_res)
    assert torch.equal(y_tmp, ref_disjoint_y)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Fallback test requires CUDA")
@torch.no_grad()
def test_sm103_engram_fail_closed_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """When SM103 support is absent, engram_gate and adp_exchange fail closed cleanly."""
    from tensorrt_llm._torch.modules.engram import adp_exchange

    # Verify SM103-gated capacity and shape/rank/block-size gating when SM103 support is True.
    with monkeypatch.context() as mp_on:
        mp_on.setattr(engram_functional, "engram_sm103_supported", lambda: True)
        assert adp_exchange.engine_capacity(2048) == 2048
        assert adp_exchange.engine_capacity(2049) is None
        assert adp_exchange._supports_sm103_fast_exchange(4, 256, 32)
        assert adp_exchange._supports_sm103_fast_exchange(4, 128, 32)
        assert not adp_exchange._supports_sm103_fast_exchange(33, 256, 32)
        assert not adp_exchange._supports_sm103_fast_exchange(4, 64, 32)
        assert not adp_exchange._supports_sm103_fast_exchange(4, 256, 16)

    # Single canonical helper gates both functional.engram_gate and adp_exchange.
    monkeypatch.setattr(engram_functional, "engram_sm103_supported", lambda: False)
    assert adp_exchange.engine_capacity(256) == 256
    assert adp_exchange.engine_capacity(257) is None
    assert not adp_exchange._supports_sm103_fast_exchange(4, 256, 32)

    # Disabled SM103 must size buffer_bytes with the Triton packet-layout formula.
    nr, cap, heads, dim, nlayers = 4, 16, 24, 256, 2
    expected_packet_bytes = 8 * (
        2 * nr * (1 + nlayers * cap * heads * 2) + nlayers * cap * heads * (dim // 2)
    )
    assert (
        adp_exchange.EngramAdpExchange.buffer_bytes(nr, cap, heads, dim, nlayers)
        == expected_packet_bytes
    )

    torch.manual_seed(99)
    hidden = torch.randn((4, 4, 5120), dtype=torch.bfloat16, device="cuda")
    kv = torch.randn((4, 5 * 5120), dtype=torch.bfloat16, device="cuda")
    q_w = torch.randn((4, 5120), dtype=torch.bfloat16, device="cuda")
    k_w = torch.randn((4, 5120), dtype=torch.bfloat16, device="cuda")
    prod = (q_w.float() * k_w.float()).contiguous()

    expected = _reference_v41_engram_gate(hidden, kv, q_w, k_w, 1e-5, add_residual=True)
    triton_spy = Mock(wraps=engram_functional._engram_gate_kernel.run)
    monkeypatch.setattr(engram_functional._engram_gate_kernel, "run", triton_spy)
    actual = engram_functional.engram_gate(
        hidden, kv, q_w, k_w, 1e-5, add_residual=True, norm_weight_product=prod
    )
    assert len(triton_spy.call_args_list) == 1
    if torch.cuda.get_device_capability() in ((10, 3), (10, 7)):
        assert triton_spy.call_args_list[0].kwargs["PRECOMPUTED_WEIGHT"] is True
    torch.testing.assert_close(actual, expected, rtol=8e-3, atol=2e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Compiled receive test requires CUDA")
@pytest.mark.parametrize("max_num_streams", [1, 2])
@torch.no_grad()
def test_sm103_engram_adp_receive_wait_survives_compile_dce(max_num_streams: int) -> None:
    """Verify engram_adp_receive_wait produces a data-dependent rows view so Backend.optimize()
    preserves it through DCE and MultiStreamDAG (max_num_streams=2) orders downstream WKV reads
    strictly after the wait."""
    if not engram_functional.engram_sm103_supported():
        pytest.skip("SM103 Engram kernels require SM103")

    from tensorrt_llm._torch.compilation.backend import Backend
    from tensorrt_llm._torch.compilation.multi_stream.auto_multi_stream import MultiStreamDAG
    from tensorrt_llm._torch.modules.engram.adp_exchange import EngramAdpExchange, ExchangeRound

    device = torch.device("cuda")
    heads, dim, cap, local_count = 4, 128, 8, 3
    hidden_k = heads * dim
    row_bytes = hidden_k * 2
    flags_byte_base = ((cap * row_bytes + 255) // 256) * 256
    buf = torch.zeros(flags_byte_base + 256, dtype=torch.uint8, device=device)
    payload = torch.randn((local_count, hidden_k), dtype=torch.bfloat16, device=device)
    local_raw = buf[: cap * row_bytes].view(torch.bfloat16).view(cap, hidden_k)
    local_raw[:local_count].copy_(payload)

    # state[0] = 2 -> adpReceiveWaitKernel waits for epoch = state[0] - 1 = 1 at flags_byte_base.
    state = torch.tensor([2], dtype=torch.int32, device=device)
    peers = torch.tensor([int(buf.data_ptr())], dtype=torch.int64, device=device)
    buf[flags_byte_base : flags_byte_base + 4].view(torch.int32).fill_(1)

    ex = EngramAdpExchange.__new__(EngramAdpExchange)
    ex._use_sm103_cuda = True
    ex._cuda_rlx = True
    ex._local_raw_ptrs = [int(buf.data_ptr())]
    ex._fast_row_flags_byte_base = flags_byte_base
    ex._state = state
    ex._peers = peers
    ex.rank = 0
    ex.nranks = 1
    ex.heads = heads
    ex.dim = dim
    round_ = ExchangeRound(
        hashes=(),
        gathered=torch.empty((0,), dtype=torch.int64, device=device),
        counts=torch.tensor([local_count], dtype=torch.int32, device=device),
        local_count=local_count,
        max_count=local_count,
    )

    backend = Backend(enable_inductor=False, max_num_streams=max_num_streams)
    captured_gms: list[torch.fx.GraphModule] = []
    pre_ms_dags: list[MultiStreamDAG] = []
    orig_optimize = backend.optimize

    def _capture_optimize(gm, example_inputs):
        # Capture the pre-multi-stream DAG right before scheduling to assert the direct edge.
        if max_num_streams > 1:
            import copy

            pre_gm = copy.deepcopy(gm)
            pre_gm.graph.eliminate_dead_code()
            pre_ms_dags.append(MultiStreamDAG(pre_gm))
        out_gm = orig_optimize(gm, example_inputs)
        captured_gms.append(out_gm)
        return out_gm

    backend.optimize = _capture_optimize  # type: ignore[method-assign]

    w_kv = torch.randn((hidden_k, hidden_k), dtype=torch.bfloat16, device=device)
    other_x = torch.randn((local_count, hidden_k), dtype=torch.bfloat16, device=device)
    other_w = torch.randn((hidden_k, hidden_k), dtype=torch.bfloat16, device=device)

    @torch.compile(backend=backend, fullgraph=True)
    def _compiled_receive_wkv(
        w_proj: torch.Tensor, aux_x: torch.Tensor, aux_w: torch.Tensor
    ) -> torch.Tensor:
        # Parallel independent GEMM encourages MultiStreamDAG to use stream 1 alongside WKV.
        aux = torch.mm(aux_x, aux_w)
        rows = ex.receive(round_, 0, zero_copy=True)
        wkv = torch.mm(rows, w_proj)
        return wkv + aux

    out = _compiled_receive_wkv(w_kv, other_x, other_w)
    torch.cuda.synchronize()

    assert len(captured_gms) == 1
    nodes = list(captured_gms[0].graph.nodes)
    wait_op = torch.ops.trtllm.engram_adp_receive_wait.default
    wait_indices = [
        i for i, n in enumerate(nodes) if n.op == "call_function" and n.target is wait_op
    ]
    assert len(wait_indices) == 1, (
        f"engram_adp_receive_wait missing after Backend.optimize(): {nodes}"
    )
    wait_node = nodes[wait_indices[0]]
    wkv_indices = [
        i
        for i, n in enumerate(nodes)
        if n.op == "call_function" and n.target is torch.ops.aten.mm.default and wait_node in n.args
    ]
    assert len(wkv_indices) == 1, "WKV aten.mm must directly consume engram_adp_receive_wait output"
    assert wait_indices[0] < wkv_indices[0]

    if max_num_streams > 1:
        assert len(pre_ms_dags) == 1
        dag = pre_ms_dags[0]
        dag_wait = next(n for n in dag.nodes if n.op == "call_function" and n.target is wait_op)
        dag_wkv = next(
            n
            for n in dag.nodes
            if n.op == "call_function"
            and n.target is torch.ops.aten.mm.default
            and dag_wait in n.args
        )
        assert dag.nodes[dag_wait] in dag.nodes[dag_wkv].in_edges.values(), (
            "MultiStreamDAG missing dependency edge from engram_adp_receive_wait to WKV consumer"
        )

    expected = torch.mm(payload, w_kv) + torch.mm(other_x, other_w)
    assert torch.equal(out, expected)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="SM103 parity test requires CUDA")
@torch.no_grad()
def test_sm103_engram_gate_cancellation_and_mxfp8_tiny_scale_bitwise_parity() -> None:
    """Verify SM103 standalone gate, fused gate, and Triton gate match bit-for-bit on adversarial
    cancellation cases (cross-warp and single-lane FMA), and fused MXFP8 matches mxfp8_quantize
    byte-for-byte on tiny code-zero blocks (2**-120), all-zero blocks, and FP8-only 8B-aligned views."""
    if not engram_functional.engram_sm103_supported():
        pytest.skip("SM103 Engram kernels require SM103")

    hc, dim = 4, 5120
    eps = 1e-5

    # Case 1: Cross-warp cancellation (keys nonzero at cols 0, 512, 1024).
    h1 = torch.ones((1, hc, dim), dtype=torch.bfloat16, device="cuda")
    kv1 = torch.zeros((1, (hc + 1) * dim), dtype=torch.bfloat16, device="cuda")
    for j in range(hc):
        kv1[0, j * dim + 0] = 1.0
        kv1[0, j * dim + 512] = -(2.0**-25)
        kv1[0, j * dim + 1024] = -1.0
    kv1[0, hc * dim :] = -2.0
    qw1 = torch.ones((hc, dim), dtype=torch.bfloat16, device="cuda")
    kw1 = torch.ones((hc, dim), dtype=torch.bfloat16, device="cuda")
    wp1 = (qw1.float() * kw1.float()).contiguous()

    # Case 2: Single-lane FMA cancellation (a = 131/128).
    a = 131.0 / 128.0
    h2 = torch.zeros((1, hc, dim), dtype=torch.bfloat16, device="cuda")
    kv2 = torch.zeros((1, (hc + 1) * dim), dtype=torch.bfloat16, device="cuda")
    qw2 = torch.ones((hc, dim), dtype=torch.bfloat16, device="cuda")
    kw2 = torch.ones((hc, dim), dtype=torch.bfloat16, device="cuda")
    for j in range(hc):
        h2[0, j, 0] = a
        h2[0, j, 1] = a
        h2[0, j, 2] = -0.5
        kv2[0, j * dim + 0] = a
        kv2[0, j * dim + 1] = -a
        qw2[j, 0] = a
        qw2[j, 1] = a
        kw2[j, 0] = a
        kw2[j, 1] = a
    kv2[0, hc * dim + 2] = 1.0
    wp2 = (qw2.float() * kw2.float()).contiguous()

    for h, kv, qw, kw, wp in ((h1, kv1, qw1, kw1, wp1), (h2, kv2, qw2, kw2, wp2)):
        triton_out = torch.empty_like(h)
        engram_functional._launch_triton_engram_gate(h, kv, qw, kw, triton_out, eps, True, wp)
        sm103_out = torch.empty_like(h)
        torch.ops.trtllm.engram_gate_sm103(h, kv, wp, sm103_out, eps, True, False)
        fused_res = torch.empty_like(h)
        fused_y = torch.empty((1, dim), dtype=torch.bfloat16, device="cuda")
        torch.ops.trtllm.engram_fused_gate_collapse_norm(
            None,
            h,
            None,
            None,
            kv,
            wp,
            torch.full((1, hc), 0.25, dtype=torch.float32, device="cuda"),
            torch.ones((dim,), dtype=torch.bfloat16, device="cuda"),
            fused_res,
            fused_y,
            None,
            None,
            None,
            eps,
            1e-6,
            1,
        )
        assert torch.equal(sm103_out.view(torch.int16), triton_out.view(torch.int16))
        assert torch.equal(fused_res.view(torch.int16), triton_out.view(torch.int16))

    # Case 2b: All -0.0 dot row (h=-1, w=+1, keys=+0, v=-2): Triton's masked +0 tiles turn
    # -0.0 into +0.0 before copysignf; verify both SM103 kernels match Triton bit-for-bit.
    h_neg0 = torch.full((1, hc, dim), -1.0, dtype=torch.bfloat16, device="cuda")
    kv_neg0 = torch.zeros((1, (hc + 1) * dim), dtype=torch.bfloat16, device="cuda")
    kv_neg0[0, hc * dim :] = -2.0
    qw_one = torch.ones((hc, dim), dtype=torch.bfloat16, device="cuda")
    kw_one = torch.ones((hc, dim), dtype=torch.bfloat16, device="cuda")
    wp_one = (qw_one.float() * kw_one.float()).contiguous()
    triton_neg0 = torch.empty_like(h_neg0)
    engram_functional._launch_triton_engram_gate(
        h_neg0, kv_neg0, qw_one, kw_one, triton_neg0, eps, True, wp_one
    )
    sm103_neg0 = torch.empty_like(h_neg0)
    torch.ops.trtllm.engram_gate_sm103(h_neg0, kv_neg0, wp_one, sm103_neg0, eps, True, False)
    fused_neg0 = torch.empty_like(h_neg0)
    torch.ops.trtllm.engram_fused_gate_collapse_norm(
        None,
        h_neg0,
        None,
        None,
        kv_neg0,
        wp_one,
        torch.full((1, hc), 0.25, dtype=torch.float32, device="cuda"),
        torch.ones((dim,), dtype=torch.bfloat16, device="cuda"),
        fused_neg0,
        torch.empty((1, dim), dtype=torch.bfloat16, device="cuda"),
        None,
        None,
        None,
        eps,
        1e-6,
        1,
    )
    assert torch.equal(sm103_neg0.view(torch.int16), triton_neg0.view(torch.int16))
    assert torch.equal(fused_neg0.view(torch.int16), triton_neg0.view(torch.int16))

    # Case 2c: Seeded 4,096 random (token, head) rows asserting 100% bit-for-bit equality
    # across Triton 4-warp, standalone SM103, and fused SM103 (catching 1-ULP division drift).
    torch.manual_seed(2030)
    sweep_tokens = 1024
    h_sw = torch.randn((sweep_tokens, hc, dim), dtype=torch.bfloat16, device="cuda") * 0.5
    kv_sw = torch.randn((sweep_tokens, (hc + 1) * dim), dtype=torch.bfloat16, device="cuda") * 0.5
    qw_sw = torch.randn((hc, dim), dtype=torch.bfloat16, device="cuda") * 0.5
    kw_sw = torch.randn((hc, dim), dtype=torch.bfloat16, device="cuda") * 0.5
    wp_sw = (qw_sw.float() * kw_sw.float()).contiguous()
    triton_sw = torch.empty_like(h_sw)
    engram_functional._launch_triton_engram_gate(
        h_sw, kv_sw, qw_sw, kw_sw, triton_sw, eps, True, wp_sw
    )
    sm103_sw = torch.empty_like(h_sw)
    torch.ops.trtllm.engram_gate_sm103(h_sw, kv_sw, wp_sw, sm103_sw, eps, True, False)
    fused_sw = torch.empty_like(h_sw)
    torch.ops.trtllm.engram_fused_gate_collapse_norm(
        None,
        h_sw,
        None,
        None,
        kv_sw,
        wp_sw,
        torch.full((sweep_tokens, hc), 0.25, dtype=torch.float32, device="cuda"),
        torch.ones((dim,), dtype=torch.bfloat16, device="cuda"),
        fused_sw,
        torch.empty((sweep_tokens, dim), dtype=torch.bfloat16, device="cuda"),
        None,
        None,
        None,
        eps,
        1e-6,
        sweep_tokens,
    )
    assert torch.equal(sm103_sw.view(torch.int16), triton_sw.view(torch.int16))
    assert torch.equal(fused_sw.view(torch.int16), triton_sw.view(torch.int16))

    # Case 3: Tiny nonzero MXFP8 block (amax <= 2**-120 -> scale code 0, rcp=1.0 -> 0x00),
    # all-zero block, subnormal sf block, and FP8-only 8B-not-32B view at 32 & 128 rows.
    torch.manual_seed(2029)
    for batch_size in (32, 128):
        hidden = torch.zeros((batch_size, hc, dim), dtype=torch.bfloat16, device="cuda")
        # Row 0 block 0: tiny nonzero 2**-120 (scale code 0); block 1: all-zero; block 2: normal.
        hidden[0, :, 0] = 2.0**-120
        hidden[0, :, 64:96] = 0.25
        hidden[1:, :, :] = (
            torch.randn((batch_size - 1, hc, dim), dtype=torch.bfloat16, device="cuda") * 0.5
        )
        pre_mix = torch.full((batch_size, hc), 0.25, dtype=torch.float32, device="cuda")
        nw = torch.ones((dim,), dtype=torch.bfloat16, device="cuda")
        # Scale col 0..31 by 2**-121 so post-RMSNorm y_bf16 hits nonzero code-zero (~2**-120)
        # on both generic (batch=32) and V256 (batch=128) mxfp8_quantize paths.
        nw[:32] = 2.0**-121
        wp = torch.ones((hc, dim), dtype=torch.float32, device="cuda")
        res_out = torch.empty_like(hidden)
        y_bf16 = torch.empty((batch_size, dim), dtype=torch.bfloat16, device="cuda")
        padded_m = ((batch_size + 127) // 128) * 128
        y_fp8_buf = torch.empty(batch_size * dim + 8, dtype=torch.uint8, device="cuda")
        # Offset by 8 bytes: 8B-aligned, NOT 32B-aligned.
        y_fp8 = y_fp8_buf[8 : 8 + batch_size * dim].view(torch.float8_e4m3fn).view(batch_size, dim)
        assert (y_fp8.data_ptr() & 7) == 0 and (y_fp8.data_ptr() & 31) != 0
        y_sf = torch.empty(padded_m * (dim // 32), dtype=torch.uint8, device="cuda")

        # First compute BF16 reference with y_bf16 present.
        torch.ops.trtllm.engram_fused_gate_collapse_norm(
            None,
            hidden,
            None,
            None,
            None,
            wp,
            pre_mix,
            nw,
            res_out,
            y_bf16,
            None,
            None,
            None,
            eps,
            1e-6,
            0,
        )
        # Confirm we actually generated nonzero code-zero entries in block 0.
        assert (y_bf16[1:, :32].abs() > 0).any()
        # Then compute FP8-only (y_bf16=None) into the 8B-not-32B-aligned y_fp8 buffer.
        res_out2 = torch.empty_like(hidden)
        torch.ops.trtllm.engram_fused_gate_collapse_norm(
            None,
            hidden,
            None,
            None,
            None,
            wp,
            pre_mix,
            nw,
            res_out2,
            None,
            y_fp8,
            y_sf,
            None,
            eps,
            1e-6,
            0,
        )
        ref_fp8, ref_sf = torch.ops.trtllm.mxfp8_quantize(y_bf16, True)
        assert torch.equal(y_fp8.view(torch.uint8), ref_fp8.view(torch.uint8))
        assert torch.equal(y_sf.view(torch.uint8), ref_sf.view(torch.uint8))


@skip_pre_blackwell
@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="SM103 alignment/compile test requires CUDA"
)
@torch.no_grad()
def test_sm103_engram_alignment_and_fullgraph_compile(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify native ops reject misaligned vector pointers, engram_gate routes offset views cleanly
    to fallback, accepts 16B-not-32B weight_prod, and traces cleanly with fullgraph=True."""
    if not engram_functional.engram_sm103_supported():
        pytest.skip("SM103 Engram kernels require SM103")

    torch.manual_seed(2031)
    hc, dim = 4, 5120
    eps = 1e-5
    h = torch.randn((2, hc, dim), dtype=torch.bfloat16, device="cuda") * 0.5
    kv = torch.randn((2, (hc + 1) * dim), dtype=torch.bfloat16, device="cuda") * 0.5
    qw = torch.randn((hc, dim), dtype=torch.bfloat16, device="cuda") * 0.5
    kw = torch.randn((hc, dim), dtype=torch.bfloat16, device="cuda") * 0.5
    wp_backing_mis = torch.empty(hc * dim + 8, dtype=torch.float32, device="cuda")
    wp_backing_16b = torch.empty(hc * dim + 8, dtype=torch.float32, device="cuda")
    wp_vals = (qw.float() * kw.float()).reshape(-1)
    # 4B offset -> misaligned for float4 (16B).
    wp_misaligned = wp_backing_mis[1 : 1 + hc * dim].copy_(wp_vals).view(hc, dim)
    # 16B offset -> 16B-aligned, NOT 32B-aligned (valid for float4).
    wp_16b = wp_backing_16b[4 : 4 + hc * dim].copy_(wp_vals).view(hc, dim)
    assert (wp_misaligned.data_ptr() & 15) != 0
    assert (wp_16b.data_ptr() & 15) == 0 and (wp_16b.data_ptr() & 31) != 0

    out = torch.empty_like(h)
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        torch.ops.trtllm.engram_gate_sm103(h, kv, wp_misaligned, out, eps, True, False)
    # 16B-not-32B weight_prod succeeds for both residual and delta modes.
    torch.ops.trtllm.engram_gate_sm103(h, kv, wp_16b, out, eps, True, False)
    torch.ops.trtllm.engram_gate_sm103(h, kv, wp_16b, out, eps, False, False)

    # Offset BF16 view rejected by fused native op.
    h_backing = torch.empty(2 * hc * dim + 1, dtype=torch.bfloat16, device="cuda")
    h_off = h_backing[1:].view(2, hc, dim).copy_(h)
    assert (h_off.data_ptr() & 15) != 0
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        torch.ops.trtllm.engram_fused_gate_collapse_norm(
            None,
            h_off,
            None,
            None,
            kv,
            wp_16b,
            torch.full((2, hc), 0.25, dtype=torch.float32, device="cuda"),
            torch.ones((dim,), dtype=torch.bfloat16, device="cuda"),
            torch.empty_like(h),
            torch.empty((2, dim), dtype=torch.bfloat16, device="cuda"),
            None,
            None,
            None,
            eps,
            1e-6,
            2,
        )

    # engram_gate routes misaligned weight_prod to Triton fallback without faulting.
    got_mis = engram_functional.engram_gate(
        h, kv, qw, kw, eps, add_residual=True, norm_weight_product=wp_misaligned
    )
    ref_out = torch.empty_like(h)
    engram_functional._launch_triton_engram_gate(h, kv, qw, kw, ref_out, eps, True, wp_16b)
    assert torch.equal(got_mis.view(torch.int16), ref_out.view(torch.int16))

    # fullgraph=True tracing: allocated, supplied, exact in-place, and offset view into larger backing.
    @torch.compile(fullgraph=True)
    def _gate_alloc(x, k, q, kw_, wp_):
        return engram_functional.engram_gate(
            x, k, q, kw_, eps, add_residual=True, norm_weight_product=wp_
        )

    @torch.compile(fullgraph=True)
    def _gate_out(x, k, q, kw_, wp_, dst):
        return engram_functional.engram_gate(
            x, k, q, kw_, eps, add_residual=True, norm_weight_product=wp_, out=dst
        )

    assert torch.equal(
        _gate_alloc(h, kv, qw, kw, wp_16b).view(torch.int16), ref_out.view(torch.int16)
    )
    dst_disjoint = torch.empty_like(h)
    assert torch.equal(
        _gate_out(h, kv, qw, kw, wp_16b, dst_disjoint).view(torch.int16), ref_out.view(torch.int16)
    )
    h_inplace = h.clone()
    assert torch.equal(
        _gate_out(h_inplace, kv, qw, kw, wp_16b, h_inplace).view(torch.int16),
        ref_out.view(torch.int16),
    )

    backing = torch.full((4, hc, dim), -3.0, dtype=torch.bfloat16, device="cuda")
    out_view = backing[1:3]
    res_view = _gate_out(h, kv, qw, kw, wp_16b, out_view)
    assert torch.equal(res_view.view(torch.int16), ref_out.view(torch.int16))
    assert torch.equal(backing[1:3].view(torch.int16), ref_out.view(torch.int16))
    assert torch.all(backing[0] == -3.0) and torch.all(backing[3] == -3.0)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Deterministic mHC test requires CUDA")
@torch.no_grad()
def test_sm103_engram_deterministic_mhc_coefficients_batch_invariant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With FORCE_DETERMINISTIC=1, lagged_coefficients and pre_mapping_lagged produce bit-for-bit
    identical coefficients for row 0 at M=1, M=9, and M=65 without entering AutoTuner."""
    from tensorrt_llm._torch.autotuner import AutoTuner
    from tensorrt_llm._torch.modules.mhc.hyper_connection import mHC

    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    torch.manual_seed(2032)
    hc, dim = 4, 5120
    with torch.device("cuda"):
        mod = mHC(
            mult=hc,
            hidden_size=dim,
            sinkhorn_iters=20,
            dtype=torch.bfloat16,
            single_pass_boundary=True,
        )
    # Use the adversarial mixer pattern [1, 2**-24, -1] on leading columns and load derived state.
    mod.fn.zero_()
    mod.fn[:, 0] = 1.0
    mod.fn[:, 1] = 2.0**-24
    mod.fn[:, 2] = -1.0
    mod.scale.fill_(0.5)
    mod.base.zero_()
    mod.post_load_weights()

    row0 = torch.zeros((1, hc, dim), dtype=torch.bfloat16, device="cuda")
    row0[0, 0, :3] = 1.0
    tuner_calls = [0]
    orig_choose = AutoTuner.choose_one

    def _spy_choose(self_tuner, *args, **kwargs):
        tuner_calls[0] += 1
        return orig_choose(self_tuner, *args, **kwargs)

    monkeypatch.setattr(AutoTuner, "choose_one", _spy_choose)

    nw = torch.ones((dim,), dtype=torch.bfloat16, device="cuda")
    for replicated, batch_sizes in ((True, (1, 9)), (False, (1, 17, 65))):
        mod.replicated = replicated
        results_lagged = []
        results_pre = []
        for m in batch_sizes:
            res = torch.randn((m, hc, dim), dtype=torch.bfloat16, device="cuda") * 0.25
            res[0].copy_(row0[0])
            pre_ext = torch.full((m, hc, 1), 0.25, dtype=torch.float32, device="cuda")
            p1, po1, c1 = mod.lagged_coefficients(res)
            p2, po2, c2, _ = mod.pre_mapping_lagged(res, pre_ext, norm_weight=nw, norm_eps=1e-6)
            results_lagged.append((p1[0].clone(), po1[0].clone(), c1[0].clone()))
            results_pre.append((p2[0].clone(), po2[0].clone(), c2[0].clone()))
        for idx in range(1, len(batch_sizes)):
            for t_idx in range(3):
                assert torch.equal(results_lagged[idx][t_idx], results_lagged[0][t_idx])
                assert torch.equal(results_pre[idx][t_idx], results_pre[0][t_idx])

    assert tuner_calls[0] == 0, "FORCE_DETERMINISTIC=1 must bypass AutoTuner"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_ep2_p2p_wait_release_fake_and_record_stream_external() -> None:
    """Verify ep2_p2p_wait / ep2_p2p_release have side-effect-free fake impls and
    trtllm::record_stream handles externally owned buffers cleanly under cudaMallocAsync."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    from tensorrt_llm._torch.distributed.ep2_ctx_p2p import _cuda_view
    from tensorrt_llm._torch.modules.multi_stream_utils import with_multi_stream
    from tensorrt_llm._torch.utils import model_extra_attrs

    with FakeTensorMode():
        # Unaligned/bogus pointers would fail TORCH_CHECK in C++ if real impl ran during tracing.
        assert torch.ops.trtllm.ep2_p2p_wait(1, 1, 1, 16, False, 0, -1) is None
        assert torch.ops.trtllm.ep2_p2p_release(1, 1, 1, 0, -1) is None

    # External raw CUDA allocation wrapped via __cuda_array_interface__ must not raise under record_stream.
    from cuda.bindings import runtime as cudart

    err, ptr = cudart.cudaMalloc(4096)
    assert int(err) == 0
    try:
        ext_view = _cuda_view(int(ptr), (16, 16), torch.float32, torch.device("cuda"))
        with (
            model_extra_attrs({"global_stream": torch.cuda.current_stream()}),
            with_multi_stream(True),
        ):
            torch.ops.trtllm.record_stream(ext_view, 0)
    finally:
        cudart.cudaFree(ptr)


@torch.inference_mode()
def test_engram_precompute_graph_replay() -> None:
    config = EngramConfig(
        max_ngram_size=2,
        n_embed_per_ngram=8,
        n_head_per_ngram=2,
        hidden_size=8,
        hc_mult=1,
        dtype=torch.float32,
    )
    mod = engram_module.Engram(
        1, config, vocab_sizes_flat=[4, 4], stream=torch.cuda.Stream()
    ).cuda()
    ids = torch.zeros((2, 2), dtype=torch.int64, device="cuda")
    assert mod.sync_event is not None
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        mod.precompute(ids)
        stream.wait_event(mod.sync_event)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        embeddings = mod.precompute(ids)
        stream.wait_event(mod.sync_event)
        result = embeddings.clone()
    for index in (1, 2):
        ids.fill_(index)
        graph.replay()
        torch.testing.assert_close(result, mod.multi_head_embedding(ids).flatten(-2))


@pytest.mark.cpu_only
def test_engram_precompute_stream_gating(monkeypatch: pytest.MonkeyPatch) -> None:
    """Engram.precompute gates side-stream execution and record_stream calls."""

    class _TrackedTensor:
        def __init__(self, data: torch.Tensor):
            self.data = data
            self.shape = data.shape
            self.recorded_streams: list[object] = []

        def record_stream(self, stream: object) -> None:
            self.recorded_streams.append(stream)

        def flatten(self, start_dim: int = 0) -> "_TrackedTensor":
            return _TrackedTensor(self.data.flatten(start_dim=start_dim))

        def to(self, dtype: torch.dtype) -> "_TrackedTensor":
            return _TrackedTensor(self.data.to(dtype))

    caller_stream = Mock(name="caller_stream")
    side_stream = Mock(name="side_stream")
    sync_event = Mock(name="sync_event")
    entered_streams: list[object] = []
    active_stream = caller_stream
    operations: list[tuple[str, object]] = []
    sync_event.record.side_effect = lambda: operations.append(("record", active_stream))
    capturing = False

    @contextlib.contextmanager
    def _fake_stream_ctx(stream: object):
        nonlocal active_stream
        entered_streams.append(stream)
        previous, active_stream = active_stream, stream
        try:
            yield
        finally:
            active_stream = previous

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: active_stream)
    monkeypatch.setattr(torch.cuda, "stream", _fake_stream_ctx)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)

    mod: Any = engram_module.Engram.__new__(engram_module.Engram)
    torch.nn.Module.__init__(mod)
    mod.stream = side_stream
    mod.sync_event = sync_event

    def lookup(ids: _TrackedTensor) -> _TrackedTensor:
        operations.append(("lookup", active_stream))
        return _TrackedTensor(torch.zeros((ids.shape[0], 2, 4), dtype=torch.float32))

    mod.multi_head_embedding = lookup

    cap = engram_module._ENGRAM_PRECOMPUTE_STREAM_MAX_TOKENS

    # Large prefill batches run synchronously on the caller stream without record_stream.
    large_ids = _TrackedTensor(torch.zeros((cap + 1, 2), dtype=torch.int64))
    large_out = mod.precompute(large_ids, dtype=torch.bfloat16)
    assert entered_streams == []
    side_stream.wait_stream.assert_not_called()
    assert large_ids.recorded_streams == []
    assert large_out.recorded_streams == []
    sync_event.record.assert_called_once()
    assert large_out.shape == (cap + 1, 8)
    assert large_out.data.dtype == torch.bfloat16

    # Empty batches also run synchronously without touching the side stream.
    sync_event.reset_mock()
    empty_ids = _TrackedTensor(torch.zeros((0, 2), dtype=torch.int64))
    empty_out = mod.precompute(empty_ids)
    assert entered_streams == []
    side_stream.wait_stream.assert_not_called()
    assert empty_ids.recorded_streams == []
    assert empty_out.recorded_streams == []
    sync_event.record.assert_called_once()
    assert empty_out.shape == (0, 8)

    # Small eager batches overlap on the side stream and record both streams.
    sync_event.reset_mock()
    small_ids = _TrackedTensor(torch.zeros((cap, 2), dtype=torch.int64))
    small_out = mod.precompute(small_ids, dtype=torch.bfloat16)
    assert entered_streams == [side_stream]
    side_stream.wait_stream.assert_called_once_with(caller_stream)
    assert small_ids.recorded_streams == [side_stream]
    assert small_out.recorded_streams == [caller_stream]
    sync_event.record.assert_called_once()
    assert small_out.shape == (cap, 8)
    assert small_out.data.dtype == torch.bfloat16

    # Captured small batches still fork onto the side stream but skip record_stream.
    entered_streams.clear()
    side_stream.reset_mock()
    sync_event.reset_mock()
    capturing = True
    cap_ids = _TrackedTensor(torch.zeros((16, 2), dtype=torch.int64))
    cap_out = mod.precompute(cap_ids)
    assert entered_streams == [side_stream]
    side_stream.wait_stream.assert_called_once_with(caller_stream)
    assert cap_ids.recorded_streams == []
    assert cap_out.recorded_streams == []
    sync_event.record.assert_called_once()
    assert cap_out.shape == (16, 8)
    assert operations == [
        (op, stream)
        for stream in (caller_stream, caller_stream, side_stream, side_stream)
        for op in ("lookup", "record")
    ]
