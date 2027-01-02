# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.attention.backends.interface import PredefinedAttentionMask
from tensorrt_llm._torch.attention.backends.sparse.params import (
    BlockSparseForwardInputs,
    SparseBackendForwardArgs,
    SparseRuntimeParams,
)
from tensorrt_llm._torch.attention.backends.sparse.skip_softmax import (
    SkipSoftmaxParams,
    SkipSoftmaxScheduler,
)
from tensorrt_llm._torch.visual_gen.attention.backends import trtllm as visual_trtllm
from tensorrt_llm._torch.visual_gen.config import create_attention_metadata_state
from tensorrt_llm._torch.visual_gen.cuda_graph_runner import resolved_extra_keys_scope

_REQUIRES_SM100 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="the VisualGen TRTLLM FMHA path is exercised on SM100 or SM103",
)


class _FakeBaseTrtllmAttentionMetadata:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.prepare_calls = 0
        self.seq_lens = None
        self.num_contexts = None
        self.max_seq_len = None
        self.request_ids = None

    def prepare(self):
        self.prepare_calls += 1


def _make_block_sparse_inputs():
    return BlockSparseForwardInputs(
        q_block_size=64,
        kv_block_size=64,
        max_blocks_per_row=1,
        block_indptr=torch.tensor([[[0, 1]]], dtype=torch.int32),
        block_indices=torch.tensor([0], dtype=torch.int32),
    )


class _StopAtFmhaDispatch(Exception):
    pass


def _make_core_forward_metadata():
    metadata = object.__new__(visual_trtllm.BaseTrtllmAttentionMetadata)
    seq_lens = torch.tensor([4], dtype=torch.int32)
    metadata._seq_lens = seq_lens
    metadata._seq_lens_kv = seq_lens
    metadata._seq_lens_cuda = None
    metadata.kv_cache_manager = None
    metadata._max_seq_len_storage = 4
    metadata.use_paged_context_fmha = False
    metadata.cu_q_seqlens = None
    metadata.cu_kv_seqlens = None
    metadata.enable_flash_mla = False
    metadata.spec_bl_tree_first_sparse_mask_offset_kv = None
    metadata.spec_decoding_bl_tree_mask = None
    metadata.kv_lens_cuda_runtime = torch.tensor([4], dtype=torch.int32)
    metadata.kv_lens_runtime = torch.tensor([4], dtype=torch.int32)
    metadata.prompt_lens_cuda_runtime = torch.tensor([4], dtype=torch.int32)
    metadata.prompt_lens_cpu_runtime = torch.tensor([4], dtype=torch.int32)
    metadata.host_request_types_runtime = torch.tensor([0], dtype=torch.int32)
    metadata.max_context_q_len_override = None
    return metadata


def _make_wrapper(cls=visual_trtllm.TrtllmAttention, *, quant_attention_config=None):
    attention = object.__new__(cls)
    attention.quant_attention_config = quant_attention_config
    attention.layer_idx = 0
    attention.sparse_params = None
    attention.is_dense_layer = False
    attention.metadata = visual_trtllm.TrtllmAttentionMetadata(
        device=torch.device("cpu"), attention_metadata_state={}
    )
    return attention


def _capture_core_forward(monkeypatch, captured: dict):
    prepared_metadata = object()
    monkeypatch.setattr(
        visual_trtllm.TrtllmAttention,
        "_prepare_metadata",
        lambda self, batch_size, seq_len: prepared_metadata,
    )
    monkeypatch.setattr(
        visual_trtllm.TrtllmAttention,
        "_concat_qkv",
        lambda self, q, k, v, batch_size, seq_len, kv_seq_len: torch.cat(
            [
                q.reshape(batch_size * seq_len, -1),
                k.reshape(batch_size * kv_seq_len, -1),
                v.reshape(batch_size * kv_seq_len, -1),
            ],
            dim=-1,
        ),
    )

    def _capture_base_forward(self, q, k, v, metadata, forward_args=None, **kwargs):
        captured.update(
            q=q,
            k=k,
            v=v,
            metadata=metadata,
            forward_args=forward_args,
            kwargs=kwargs,
        )
        return q[:, :16]

    monkeypatch.setattr(visual_trtllm.BaseTrtllmAttention, "forward", _capture_base_forward)
    return prepared_metadata


def test_trtllm_attention_metadata_caches_distinct_seq_lens(monkeypatch):
    monkeypatch.setattr(
        visual_trtllm,
        "BaseTrtllmAttentionMetadata",
        _FakeBaseTrtllmAttentionMetadata,
    )
    attention_metadata_state = {}
    metadata = visual_trtllm.TrtllmAttentionMetadata(
        device=torch.device("cpu"),
        attention_metadata_state=attention_metadata_state,
    )

    first_seq_lens = torch.tensor([64], dtype=torch.int32)
    first_metadata = metadata.prepare(batch_size=1, seq_lens=first_seq_lens)
    first_seq_lens.fill_(999)

    second_metadata = metadata.prepare(batch_size=1, seq_lens=torch.tensor([96], dtype=torch.int32))
    first_metadata_again = metadata.prepare(
        batch_size=1,
        seq_lens=torch.tensor([64], dtype=torch.int32),
    )

    assert first_metadata is first_metadata_again
    assert first_metadata is not second_metadata
    assert first_metadata.prepare_calls == 1
    assert second_metadata.prepare_calls == 1

    metadata_cache = attention_metadata_state["metadata_cache"]
    assert set(metadata_cache) == {
        (1, (64,)),
        (1, (96,)),
    }
    assert metadata_cache[(1, (64,))]["metadata"] is first_metadata
    assert metadata_cache[(1, (96,))]["metadata"] is second_metadata

    first_cached_seq_lens = metadata_cache[(1, (64,))]["seq_lens"]
    second_cached_seq_lens = metadata_cache[(1, (96,))]["seq_lens"]
    assert torch.equal(first_cached_seq_lens, torch.tensor([64], dtype=torch.int32))
    assert torch.equal(second_cached_seq_lens, torch.tensor([96], dtype=torch.int32))
    assert first_cached_seq_lens is not second_cached_seq_lens
    assert first_cached_seq_lens.data_ptr() != second_cached_seq_lens.data_ptr()
    assert first_metadata.seq_lens is first_cached_seq_lens
    assert second_metadata.seq_lens is second_cached_seq_lens


def test_trtllm_attention_layers_share_metadata_and_its_plan_cache(monkeypatch):
    """Planned FMHA wrappers live on the core metadata, which the layers of one
    component share per shape; another component gets its own metadata."""
    monkeypatch.setattr(
        visual_trtllm, "BaseTrtllmAttentionMetadata", _FakeBaseTrtllmAttentionMetadata
    )
    state = create_attention_metadata_state()
    first = visual_trtllm.TrtllmAttentionMetadata(
        device=torch.device("cpu"), attention_metadata_state=state
    )
    second = visual_trtllm.TrtllmAttentionMetadata(
        device=torch.device("cpu"), attention_metadata_state=state
    )
    other = visual_trtllm.TrtllmAttentionMetadata(
        device=torch.device("cpu"), attention_metadata_state=create_attention_metadata_state()
    )
    seq_lens = torch.tensor([64], dtype=torch.int32)

    shared = first.prepare(1, seq_lens)
    assert second.prepare(1, seq_lens) is shared
    assert other.prepare(1, seq_lens) is not shared
    assert set(state) == {"metadata_cache"}


@pytest.mark.cpu_only
def test_trtllm_attention_metadata_cache_is_lru_bounded_and_preserves_captured_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        visual_trtllm, "BaseTrtllmAttentionMetadata", _FakeBaseTrtllmAttentionMetadata
    )
    monkeypatch.setattr(visual_trtllm.TrtllmAttentionMetadata, "_MAX_METADATA_CACHE_ENTRIES", 2)
    capturing = [False]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing[0])

    state = create_attention_metadata_state()
    metadata = visual_trtllm.TrtllmAttentionMetadata(
        device=torch.device("cpu"), attention_metadata_state=state
    )

    # Verify eager LRU hit refreshes recency (distinguishing LRU from FIFO):
    # cap=2: prepare 64, 96, hit 64, prepare 128 -> 64 stays resident, 96 evicted.
    eager_meta_64 = metadata.prepare(1, 64)
    metadata.prepare(1, 96)
    assert metadata.prepare(1, 64) is eager_meta_64
    metadata.prepare(1, 128)
    cache = state["metadata_cache"]
    assert len(cache) == 2
    assert (1, (64,)) in cache and cache[(1, (64,))]["metadata"] is eager_meta_64
    assert (1, (128,)) in cache and (1, (96,)) not in cache

    # Mark seq_len=64, 128, and a new 160 as captured: pinned keys do not consume
    # unpinned capacity, so all three captured keys remain resident.
    capturing[0] = True
    captured_64 = metadata.prepare(1, 64)
    captured_128 = metadata.prepare(1, 128)
    captured_160 = metadata.prepare(1, 160)
    capturing[0] = False

    assert len(cache) == 3
    assert cache[(1, (64,))]["metadata"] is captured_64
    assert cache[(1, (128,))]["metadata"] is captured_128
    assert cache[(1, (160,))]["metadata"] is captured_160

    # Eager insertions still retain up to _MAX_METADATA_CACHE_ENTRIES (2) unpinned
    # entries alongside the 3 pinned entries, evicting the oldest unpinned entry.
    metadata.prepare(1, 192)
    metadata.prepare(1, 224)
    metadata.prepare(1, 256)
    assert len(cache) == 5
    assert (1, (64,)) in cache and (1, (128,)) in cache and (1, (160,)) in cache
    assert (1, (192,)) not in cache
    assert (1, (224,)) in cache and (1, (256,)) in cache


@pytest.mark.cpu_only
def test_trtllm_head_group_metadata_preflight_tracks_lru_eviction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        visual_trtllm, "BaseTrtllmAttentionMetadata", _FakeBaseTrtllmAttentionMetadata
    )
    monkeypatch.setattr(visual_trtllm.TrtllmAttentionMetadata, "_MAX_METADATA_CACHE_ENTRIES", 1)
    attention = _make_wrapper()
    attention.num_heads = 2
    attention._head_group_backends = {}

    attention.prepare_head_groups((2,), 1, 64, capturing=False)
    cache = attention.metadata._metadata_cache
    first = cache[(1, (64,))]["metadata"]
    attention.metadata.prepare(1, 96)
    assert (1, (64,)) not in cache

    with pytest.raises(RuntimeError, match="not warmed before graph capture"):
        attention.prepare_head_groups((2,), 1, 64, capturing=True)
    assert (1, (64,)) not in cache

    attention.prepare_head_groups((2,), 1, 64, capturing=False)
    second = cache[(1, (64,))]["metadata"]
    assert second is not first and second.prepare_calls == 1
    attention.prepare_head_groups((2,), 1, 64, capturing=True)
    assert cache[(1, (64,))]["metadata"] is second


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_graph_metadata_plans_its_own_wrappers():
    metadata = visual_trtllm.TrtllmAttentionMetadata(
        attention_metadata_state=create_attention_metadata_state()
    ).prepare(1, 64)
    metadata.fmha_plan_caches["library"] = {"profile": object()}

    graph_metadata = metadata.create_cuda_graph_metadata(1)

    assert graph_metadata.fmha_plan_caches == {}
    assert set(metadata.fmha_plan_caches) == {"library"}


def test_wrapper_uses_the_runner_resolved_phase_without_reading_the_timestep(monkeypatch):
    attention = _make_wrapper()
    attention.sparse_params = SimpleNamespace(disabled_until_timestep=0.6)
    reads = Mock(side_effect=AssertionError("timestep read despite a runner-resolved phase"))
    monkeypatch.setattr(visual_trtllm, "graph_phase_for_timestep", reads)

    with resolved_extra_keys_scope({"sparse_attn_phase": 1}):
        assert attention._sparse_attn_phase(torch.tensor([0.8])) == 1
    reads.assert_not_called()


def test_forward_flattens_fused_qkv_without_copy(monkeypatch):
    captured = {}
    prepared_metadata = _capture_core_forward(monkeypatch, captured)
    attention = _make_wrapper()
    qkv = torch.randn(1, 4, 6, 8)
    timestep = torch.tensor([12])

    output = attention.forward(qkv, None, None, batch_size=1, seq_len=4, timestep=timestep)

    assert output.shape == (1, 4, 16)
    assert captured["q"].shape == (4, 48)
    assert captured["q"].data_ptr() == qkv.data_ptr()
    assert captured["k"] is None and captured["v"] is None
    assert captured["metadata"] is prepared_metadata
    assert captured["forward_args"].timestep is timestep
    assert captured["forward_args"].sparse_backend_args is None
    assert captured["forward_args"].sparse_runtime_params == SparseRuntimeParams()
    assert captured["kwargs"] == {}


def test_forward_hands_separate_qkv_and_backend_args_to_core_for_block_sparse_routes(
    monkeypatch,
):
    captured = {}
    _capture_core_forward(monkeypatch, captured)
    attention = _make_wrapper()
    q = torch.randn(1, 4, 2, 8)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    backend_args = SparseBackendForwardArgs(block_sparse_inputs=_make_block_sparse_inputs())

    output = attention.forward(
        q,
        k,
        v,
        batch_size=1,
        seq_len=4,
        sparse_backend_args=backend_args,
    )

    assert output.shape == (1, 4, 16)
    assert captured["q"].data_ptr() == q.data_ptr()
    assert captured["k"].data_ptr() == k.data_ptr()
    assert captured["v"].data_ptr() == v.data_ptr()
    assert captured["q"].shape == captured["k"].shape == captured["v"].shape == (4, 16)
    assert captured["forward_args"].sparse_backend_args is backend_args
    assert captured["forward_args"].sparse_runtime_params == SparseRuntimeParams()


def test_forward_hands_separate_qkv_to_core_when_backend_rejects_fused_qkv(monkeypatch):
    class _SeparateQkvAttention(visual_trtllm.TrtllmAttention):
        @classmethod
        def support_fused_qkv(cls) -> bool:
            return False

    captured = {}
    _capture_core_forward(monkeypatch, captured)
    attention = _make_wrapper(_SeparateQkvAttention)
    q = torch.randn(1, 4, 2, 8)

    attention.forward(q, q, q, batch_size=1, seq_len=4)

    assert captured["k"] is not None and captured["v"] is not None
    assert captured["q"].shape == (4, 16)
    assert captured["forward_args"].sparse_backend_args is None


@pytest.mark.parametrize("has_block_sparse_inputs", [False, True])
def test_forward_reaches_core_fmha_with_module_predicted_routes(
    monkeypatch,
    has_block_sparse_inputs,
):
    metadata = _make_core_forward_metadata()
    monkeypatch.setattr(
        visual_trtllm.TrtllmAttention,
        "_prepare_metadata",
        lambda self, batch_size, seq_len: metadata,
    )

    attention = _make_wrapper()
    attention.sparse_params = None
    attention.is_mla_enable = False
    attention.num_heads = 2
    attention.num_kv_heads = 2
    attention.head_dim = 8
    attention.get_local_layer_idx = Mock(return_value=0)
    attention._ensure_rope_table_size = Mock()
    attention.print_skip_softmax_stat = False
    attention.kv_scale_orig_quant = None
    attention.kv_scale_quant_orig = None
    attention.sparse_kv_predict = Mock(return_value=(None, None))
    attention.sparse_attn_predict = Mock(return_value=(None, None))
    select_fmha = Mock(side_effect=_StopAtFmhaDispatch)
    attention._fmha_manager = SimpleNamespace(
        fmha_libs=[object()],
        select=select_fmha,
    )
    carrier = _make_block_sparse_inputs() if has_block_sparse_inputs else None
    backend_args = SparseBackendForwardArgs(block_sparse_inputs=carrier)
    q = torch.randn(1, 4, 2, 8)
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    with pytest.raises(_StopAtFmhaDispatch):
        attention.forward(q, k, v, batch_size=1, seq_len=4, sparse_backend_args=backend_args)

    select_fmha.assert_called_once()
    attention.sparse_kv_predict.assert_called_once()
    attention.sparse_attn_predict.assert_called_once()
    core_forward_args = select_fmha.call_args.args[5]
    assert core_forward_args.sparse_backend_args is backend_args
    runtime_params = core_forward_args.sparse_runtime_params
    assert isinstance(runtime_params, SparseRuntimeParams)
    assert runtime_params.block_sparse_inputs is carrier
    assert runtime_params.sparse_attn_indices_block_size == 0


@_REQUIRES_SM100
def test_trtllm_skip_softmax_cutoff_is_capturable_with_a_device_timestep() -> None:
    """Under the phase the CUDA graph runner resolves for the call, eager warmup
    and capture use the host phase and never read the device timestep."""
    params = SkipSoftmaxParams(
        scheduler=SkipSoftmaxScheduler(
            threshold_scale_factor_prefill=5000.0, disabled_until_timestep=0.6
        )
    )
    attention = visual_trtllm.TrtllmAttention(
        layer_idx=0,
        num_heads=2,
        head_dim=128,
        dtype=torch.bfloat16,
        attention_metadata_state=create_attention_metadata_state(),
        sparse_params=params,
    )
    batch_size, seq_len = 1, 256
    q = torch.randn(batch_size, seq_len, 2, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    timestep = torch.tensor([0.8], device="cuda")

    def forward() -> torch.Tensor:
        return attention.forward(q, k, v, batch_size=batch_size, seq_len=seq_len, timestep=timestep)

    # The runner publishes the phase it keyed the graph on (0: dense prefix).
    with resolved_extra_keys_scope({"sparse_attn_phase": 0}):
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                eager = forward()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = forward()
    graph.replay()
    torch.cuda.synchronize()

    torch.testing.assert_close(captured, eager)


def test_vc_attention_eager_runs_keep_only_the_current_shape(monkeypatch) -> None:
    """Without the CUDA graph runner the layer drops the value grouping of a previous
    K/V shape; under the runner every captured shape keeps its grouping, which eager calls
    at that shape share, and eager calls for new shapes (a block call warmup did not
    capture) leave those groupings unchanged. The grouped token range of a call reaches the
    preprocessor."""
    from tensorrt_llm._torch.attention.backends.prims_ts import VCAttentionPreprocessor
    from tensorrt_llm.visual_gen.args import VCQuantAttentionConfig

    monkeypatch.setenv("TLLM_FMHA_LIBS", "+prims_ts")
    attention = visual_trtllm.TrtllmAttention(
        layer_idx=0,
        num_heads=2,
        head_dim=128,
        dtype=torch.bfloat16,
        attention_metadata_state=create_attention_metadata_state(),
        quant_attention_config=VCQuantAttentionConfig(),
    )

    def operands(seq_len: int) -> None:
        x = torch.randn(seq_len, 2 * 128, device="cuda", dtype=torch.bfloat16)
        attention._vc_operands(x, x, x, 1, seq_len, seq_len, None)

    runner = attention._vc_preprocessor
    assert isinstance(runner, VCAttentionPreprocessor)
    first = attention._vc_eager_preprocessor
    operands(256)
    operands(256)
    assert attention._vc_eager_preprocessor is first
    operands(384)
    assert attention._vc_eager_preprocessor is not first
    with resolved_extra_keys_scope({"vc_smooth_phase": 2}):
        operands(512)
        operands(256)
    captured = dict(runner.groupings)
    assert list(captured) == [(1, 512, 2, None), (1, 256, 2, None)]
    operands(256)
    assert isinstance(attention._vc_eager_preprocessor, VCAttentionPreprocessor)
    assert list(attention._vc_eager_preprocessor.groupings) == [(1, 384, 2, None)]
    operands(640)
    operands(768)
    assert attention._vc_preprocessor is runner
    assert list(runner.groupings) == list(captured)
    assert all(runner.groupings[shape] is entry for shape, entry in captured.items())
    assert isinstance(attention._vc_eager_preprocessor, VCAttentionPreprocessor)
    assert list(attention._vc_eager_preprocessor.groupings) == [(1, 768, 2, None)]
    # The grouped token range of a forward call reaches the preprocessor. A call
    # without one groups the whole sequence. Under the runner the resolved phase
    # names the preprocessor path in place of a step.
    seen = []

    def prepare(self, k, v, *, q=None, denoise_step=None, grouped_tokens=None, mode=None):
        seen.append((grouped_tokens, denoise_step, mode))
        return Mock()

    monkeypatch.setattr(VCAttentionPreprocessor, "prepare", prepare)
    monkeypatch.setattr(
        visual_trtllm.TrtllmAttention,
        "_prepare_metadata",
        lambda self, batch_size, seq_len: _make_core_forward_metadata(),
    )
    attention._fmha_manager = SimpleNamespace(
        fmha_libs=[object()], select=Mock(side_effect=_StopAtFmhaDispatch)
    )
    x = torch.randn(1, 256, 2, 128, device="cuda", dtype=torch.bfloat16)
    for grouped_tokens in (None, (0, 128)):
        with pytest.raises(_StopAtFmhaDispatch):
            attention.forward(x, x, x, batch_size=1, seq_len=256, grouped_tokens=grouped_tokens)
    with resolved_extra_keys_scope({"vc_smooth_phase": 3}), pytest.raises(_StopAtFmhaDispatch):
        attention.forward(x, x, x, batch_size=1, seq_len=256)
    # The warm phase refreshes the grouping in the captured call only. The
    # runner's warm-up calls before the capture keep it.
    with resolved_extra_keys_scope({"vc_smooth_phase": 2}):
        for capturing in (False, True):
            monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
            with pytest.raises(_StopAtFmhaDispatch):
                attention.forward(x, x, x, batch_size=1, seq_len=256)
    # An eager call at a captured shape passes the mode of its step's phase and no step.
    attention.metadata._metadata_state["denoise_step"] = (4, 50)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    with pytest.raises(_StopAtFmhaDispatch):
        attention.forward(x, x, x, batch_size=1, seq_len=256)
    assert seen == [
        (None, None, None),
        ((0, 128), None, None),
        (None, None, "cold"),
        (None, None, "keep"),
        (None, None, "warm"),
        (None, None, "warm"),
    ]


@_REQUIRES_SM100
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("valid_seq_len", [0, 5, 8])
def test_trtllm_padded_self_attention_matches_valid_rows(fused: bool, valid_seq_len: int) -> None:
    """Uniform prefix trimming matches masked attention for fused and separate QKV."""
    attention = visual_trtllm.TrtllmAttention(
        num_heads=2,
        head_dim=128,
        dtype=torch.bfloat16,
        attention_metadata_state=create_attention_metadata_state(),
    )
    torch.manual_seed(42)
    batch_size = 2
    q, k, v = [
        torch.randn(batch_size, 8, 2, 128, device="cuda", dtype=torch.bfloat16) for _ in range(3)
    ]
    mask = torch.arange(8, device="cuda")[None] < valid_seq_len
    mask = mask.expand(batch_size, -1)
    expected = (
        torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask[:, None, None]
        )
        .transpose(1, 2)
        .flatten(2)
    )
    query = torch.cat((q, k, v), dim=2) if fused else q
    kwargs = dict(
        batch_size=batch_size, seq_len=8, valid_seq_len=valid_seq_len, discard_padded_queries=True
    )
    forward = attention.forward
    attention.forward = Mock(wraps=forward)
    actual = forward(query, None if fused else k, None if fused else v, **kwargs)
    assert attention.forward.call_count == int(valid_seq_len > 0)
    attention.forward = forward
    torch.testing.assert_close(actual[mask], expected[mask], atol=2e-2, rtol=2e-2)
    assert torch.count_nonzero(actual[~mask]) == 0
    with pytest.raises(ValueError, match="discarded padded queries"):
        attention.forward(q, k, v, kv=Mock(), **kwargs)
    with pytest.raises(ValueError, match="discarded padded queries"):
        attention.forward(q, k, v, attention_mask=PredefinedAttentionMask.CAUSAL, **kwargs)
    for invalid_length in (None, -1, 9, [5, 7], True, 5.0, torch.tensor(5)):
        with pytest.raises(ValueError, match="host integer"):
            attention.forward(
                q, k, v, key_padding_mask=mask, **{**kwargs, "valid_seq_len": invalid_length}
            )


@_REQUIRES_SM100
def test_trtllm_padding_requires_explicit_opt_in() -> None:
    """Existing callers retain dense behavior unless they opt into prefix masking."""
    attention = visual_trtllm.TrtllmAttention(
        num_heads=2,
        head_dim=128,
        dtype=torch.bfloat16,
        attention_metadata_state=create_attention_metadata_state(),
    )
    q, k, v = [torch.randn(2, 8, 2, 128, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    mask = torch.zeros(2, 8, device="cuda", dtype=torch.bool)
    attention._forward_padded_self_attention = Mock(side_effect=AssertionError("not opted in"))
    expected = attention.forward(q, k, v, batch_size=2, seq_len=8)
    actual = attention.forward(q, k, v, batch_size=2, seq_len=8, key_padding_mask=mask)
    torch.testing.assert_close(actual, expected)
    attention._forward_padded_self_attention.assert_not_called()


@pytest.mark.parametrize("mode", ["dense", "quant", "sparse"])
def test_legacy_mask_preserves_attention_dispatch(monkeypatch, mode: str) -> None:
    """Preserve legacy dispatch and verify each mode rejects opt-in masking for the right reason."""
    captured = {}
    _capture_core_forward(monkeypatch, captured)
    attention = _make_wrapper(
        quant_attention_config=visual_trtllm.QuantAttentionConfig() if mode == "quant" else None
    )
    if mode == "sparse":
        attention.sparse_params = SkipSoftmaxParams()
    q = torch.randn(1, 4, 2, 8)
    mask = torch.tensor([[True, False, True, False]])
    backend_args = (
        SparseBackendForwardArgs(block_sparse_inputs=_make_block_sparse_inputs())
        if mode == "sparse"
        else None
    )
    kwargs = dict(batch_size=1, seq_len=4, sparse_backend_args=backend_args)
    expected = attention.forward(q, q, q, **kwargs)
    expected_args = captured["forward_args"]
    actual = attention.forward(q, q, q, key_padding_mask=mask, **kwargs)
    torch.testing.assert_close(actual, expected)
    assert captured["forward_args"] == expected_args
    match = "host integer" if mode == "dense" else "dense self-attention"
    with pytest.raises(ValueError, match=match):
        attention.forward(q, q, q, key_padding_mask=mask, discard_padded_queries=True, **kwargs)
