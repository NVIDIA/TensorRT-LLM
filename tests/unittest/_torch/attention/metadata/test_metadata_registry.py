# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for attention metadata v2."""

from __future__ import annotations

import weakref
from copy import copy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from tensorrt_llm._torch.attention.backends import interface as interface_module
from tensorrt_llm._torch.attention.backends.interface import AttentionRuntimeFeatures
from tensorrt_llm._torch.attention.metadata import chunked_prefill as chunked_prefill_module
from tensorrt_llm._torch.attention.metadata import core as core_module
from tensorrt_llm._torch.attention.metadata import mla_context as mla_context_module
from tensorrt_llm._torch.attention.metadata.base import (
    ATTENTION_METADATA_VERSION_ENV,
    Metadata,
    _Registry,
    attention_metadata_version,
    build_metadata,
)
from tensorrt_llm._torch.attention.metadata.batch_inputs import BatchInputs, MetadataConfig
from tensorrt_llm._torch.attention.metadata.chunked_prefill import (
    MERGE_OP_COPY,
    MERGE_OP_MERGE,
    MERGE_OP_SKIP,
    ChunkedPrefillMetadata,
)
from tensorrt_llm._torch.attention.metadata.core import TrtllmCoreMetadata
from tensorrt_llm._torch.attention.metadata.draft.base import DraftMetadata
from tensorrt_llm._torch.attention.metadata.draft.dense_linear import DenseLinearDraftMetadata
from tensorrt_llm._torch.attention.metadata.draft.dflash import DFlashDraftMetadata
from tensorrt_llm._torch.attention.metadata.draft.linear import LinearDraftMetadata
from tensorrt_llm._torch.attention.metadata.draft.linear_lengths import LinearDraftLengthsMetadata
from tensorrt_llm._torch.attention.metadata.draft.shared_kv_cache_dense_linear import (
    SharedKVCacheDenseLinearDraftMetadata,
)
from tensorrt_llm._torch.attention.metadata.draft.shared_kv_cache_linear import (
    SharedKVCacheLinearDraftMetadata,
)
from tensorrt_llm._torch.attention.metadata.draft.standalone_dspark import (
    StandaloneDSparkDraftMetadata,
)
from tensorrt_llm._torch.attention.metadata.mla_context import MlaContextMetadata
from tensorrt_llm._torch.attention.metadata.sparse import SparseMetadata
from tensorrt_llm._torch.attention.metadata.spec_decoding import SpecDecodingMetadata
from tensorrt_llm._torch.memory.monitor import claims
from tensorrt_llm._torch.memory.monitor.names import ATTENTION_WORKSPACE
from tensorrt_llm._torch.metadata import KVCacheParams

pytestmark = pytest.mark.cpu_only


def _dummy_inputs(**overrides) -> BatchInputs:
    base = dict(
        seq_lens=torch.zeros((0,), dtype=torch.int),
        num_contexts=0,
        request_ids=[],
        prompt_lens=[],
        kv_cache_params=KVCacheParams(use_cache=True),
    )
    base.update(overrides)
    return BatchInputs(**base)


@pytest.mark.parametrize(
    ("env_val", "expected"),
    [
        (None, "v1"),
        ("", "v1"),
        ("   ", "v1"),
        ("v1", "v1"),
        ("V1", "v1"),
        ("v2", "v2"),
        (" V2 ", "v2"),
    ],
)
def test_attention_metadata_version(
    monkeypatch: pytest.MonkeyPatch, env_val: str | None, expected: str
) -> None:
    if env_val is None:
        monkeypatch.delenv(ATTENTION_METADATA_VERSION_ENV, raising=False)
    else:
        monkeypatch.setenv(ATTENTION_METADATA_VERSION_ENV, env_val)
    assert attention_metadata_version() == expected


@pytest.mark.parametrize("value", ["old", "new", "v3"])
def test_attention_metadata_version_rejects_invalid(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv(ATTENTION_METADATA_VERSION_ENV, value)
    with pytest.raises(ValueError, match="TRTLLM_ATTENTION_METADATA_VERSION must be 'v1' or 'v2'"):
        attention_metadata_version()


def test_draft_hooks_work_without_trtllm_core() -> None:
    steps = []

    class CustomDraft(DraftMetadata):
        def begin_draft_step(self, step: int) -> None:
            steps.append(step)

    draft = build_metadata([CustomDraft], MetadataConfig())
    assert draft.attached_types() == [CustomDraft]
    draft.begin_draft_step_all(0)
    assert steps == [0]


def test_registry_duplicate_public_field_raises_type_error() -> None:
    class FeatureA(Metadata):
        def __init__(self, registry: _Registry, config: MetadataConfig) -> None:
            super().__init__(registry, config)
            self.shared_name = 1

    class FeatureB(Metadata):
        def __init__(self, registry: _Registry, config: MetadataConfig) -> None:
            super().__init__(registry, config)
            self.shared_name = 2

    with pytest.raises(TypeError, match="shared_name"):
        build_metadata([FeatureA, FeatureB], MetadataConfig())


def test_registry_subclass_stand_in_and_prepare_order() -> None:
    order: list[str] = []

    class BaseFeature(Metadata):
        def __init__(self, registry: _Registry, config: MetadataConfig) -> None:
            super().__init__(registry, config)
            self.base_val = "base"

        def prepare(self, inputs: BatchInputs) -> None:
            order.append(type(self).__name__)

    class DerivedFeature(BaseFeature):
        def __init__(self, registry: _Registry, config: MetadataConfig) -> None:
            super().__init__(registry, config)
            self.derived_val = "derived"

    class ConsumerFeature(Metadata):
        requires = (BaseFeature,)

        def __init__(self, registry: _Registry, config: MetadataConfig) -> None:
            super().__init__(registry, config)
            self.consumer_val = 0

        def prepare(self, inputs: BatchInputs) -> None:
            order.append(type(self).__name__)

    root = build_metadata([ConsumerFeature, DerivedFeature], MetadataConfig())
    assert isinstance(root, ConsumerFeature)
    assert isinstance(root.get_metadata(BaseFeature), DerivedFeature)
    assert root.get_metadata(DerivedFeature) is root.get_metadata(BaseFeature)
    assert root.attached_types() == [DerivedFeature, ConsumerFeature]
    root.prepare_all(_dummy_inputs())
    assert order == ["DerivedFeature", "ConsumerFeature"]


def test_registry_attribute_routing_and_unknown_name() -> None:
    class Owner(Metadata):
        def __init__(self, registry: _Registry, config: MetadataConfig) -> None:
            super().__init__(registry, config)
            self.public_x = 10
            self._private_y = 20

    class Peer(Metadata):
        requires = (Owner,)

        def __init__(self, registry: _Registry, config: MetadataConfig) -> None:
            super().__init__(registry, config)
            self.peer_z = 30

    owner = build_metadata([Owner, Peer], MetadataConfig())
    peer = owner.get_metadata(Peer)
    assert peer is not None
    assert peer.public_x == 10
    assert peer._private_y == 20
    assert owner.peer_z == 30

    # Non-owner __setattr__ writes through to the owner.
    peer.public_x = 99
    assert owner.public_x == 99
    assert "public_x" not in vars(peer)

    with pytest.raises(AttributeError):
        _ = owner.nonexistent_field
    with pytest.raises(AttributeError):
        _ = getattr(owner, "__nonexistent_dunder__")


def test_metadata_v2_custom_masks_reach_attention() -> None:
    from tensorrt_llm._torch.attention.attention import Attention
    from tensorrt_llm._torch.attention.backends.interface import CustomAttentionMask
    from tensorrt_llm._torch.models.modeling_cohere2 import Cohere2Attention
    from tensorrt_llm._torch.models.modeling_gemma3 import Gemma3Attention

    core = object.__new__(TrtllmCoreMetadata)
    mask = torch.ones((1, 1), dtype=torch.bool)
    for layer_type in (Gemma3Attention, Cohere2Attention):
        layer = object.__new__(layer_type)
        layer.attention_window_size = None
        with patch.object(Attention, "forward") as forward:
            layer.forward(
                position_ids=None,
                hidden_states=torch.zeros((1, 1)),
                attn_metadata=core,
                attention_mask=CustomAttentionMask.CUSTOM,
                attention_mask_data=mask,
            )
        assert forward.call_args.kwargs["attn_metadata"] is core
        assert forward.call_args.kwargs["attention_mask_data"] is mask


def test_metadata_v2_custom_ops_resolve_registered_layers() -> None:
    """Custom ops retrieve the same live core, layer and speculative state."""
    from tensorrt_llm._torch.attention.attention import extract_extra_attrs
    from tensorrt_llm._torch.models import modeling_minimaxm3
    from tensorrt_llm._torch.modules.kimi_kda import kimi_kda_mixer
    from tensorrt_llm._torch.modules.mamba import gdn_mixer, mamba2_mixer
    from tensorrt_llm._torch.utils import model_extra_attrs

    core = object.__new__(TrtllmCoreMetadata)
    attention = object.__new__(modeling_minimaxm3.MiniMaxM3Attention)
    kda = object.__new__(kimi_kda_mixer.KimiKDALinearAttention)
    gdn = object.__new__(gdn_mixer.Qwen3NextGatedDeltaNet)
    mamba2 = object.__new__(mamba2_mixer.Mamba2Mixer)
    spec = object()
    with model_extra_attrs(
        {
            "attention_metadata": weakref.ref(core),
            "spec_metadata": spec,
            "attn_layers": {"0": weakref.ref(attention)},
            "kda_layers": {"1": weakref.ref(kda)},
            "gdn_layers": {"2": weakref.ref(gdn)},
            "mamba2_layers": {"3": weakref.ref(mamba2)},
        }
    ):
        assert extract_extra_attrs("0", "attn") == (core, attention)
        assert modeling_minimaxm3._extract_minimax_m3_attention_extra_attrs("0") == (
            core,
            attention,
        )
        assert kimi_kda_mixer._extract_kda_extra_attrs("1") == (core, kda)
        assert gdn_mixer._extract_gdn_extra_attrs("2") == (core, gdn, spec)
        assert mamba2_mixer._extract_mamba2_extra_attrs("3") == (core, mamba2, spec)


def test_chunked_prefill_prepare_partitions_and_merge_ops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(chunked_prefill_module, "prefer_pinned", lambda: False)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, **kwargs: self.clone())

    class StubCore(TrtllmCoreMetadata):
        def __init__(self, registry: _Registry, config: MetadataConfig) -> None:
            Metadata.__init__(self, registry, config)
            self._num_contexts = 0
            self._num_seqs = 0

        @property
        def num_contexts(self) -> int:
            return self._num_contexts

        @property
        def num_seqs(self) -> int:
            return self._num_seqs

    class StubMlaContext(MlaContextMetadata):
        requires = (TrtllmCoreMetadata,)

        def __init__(self, registry: _Registry, config: MetadataConfig) -> None:
            Metadata.__init__(self, registry, config)
            self.num_ctx_cached_tokens = 0

    def run_case(cached_tokens: list[int], total_chunk_size: int) -> ChunkedPrefillMetadata:
        cfg = MetadataConfig(
            runtime_features=AttentionRuntimeFeatures(
                chunked_prefill=True,
                chunk_size=total_chunk_size,
                chunked_prefill_buffer_batch_size=1,
            )
        )
        root = build_metadata([StubCore, StubMlaContext, ChunkedPrefillMetadata], cfg)
        core = root.get_metadata(StubCore)
        mla = root.get_metadata(StubMlaContext)
        chunked = root.get_metadata(ChunkedPrefillMetadata)
        assert core is not None and mla is not None and chunked is not None
        core._num_contexts = len(cached_tokens)
        core._num_seqs = len(cached_tokens)
        mla.num_ctx_cached_tokens = sum(cached_tokens)
        step = _dummy_inputs(
            seq_lens=torch.ones((len(cached_tokens),), dtype=torch.int),
            num_contexts=len(cached_tokens),
            kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=cached_tokens),
        )
        chunked.prepare(step)
        return chunked

    # Case 1: [0, 5, 12] with total_chunk_size=8 -> 3 loops (5+3, 8, 1).
    c1 = run_case([0, 5, 12], 8)
    assert c1.chunked_loop_num == 3
    assert c1.max_chunk_len_per_loop == [5, 8, 1]
    assert c1.host_chunked_seq_len.tolist() == [[0, 5, 3], [0, 0, 8], [0, 0, 1]]
    assert c1.host_chunked_global_offset.tolist() == [[0, 0, 0], [0, 5, 3], [0, 0, 11], [0, 0, 12]]
    assert c1.host_merge_op_tensor.tolist() == [
        [MERGE_OP_SKIP, MERGE_OP_COPY, MERGE_OP_COPY],
        [MERGE_OP_SKIP, MERGE_OP_SKIP, MERGE_OP_MERGE],
        [MERGE_OP_SKIP, MERGE_OP_SKIP, MERGE_OP_MERGE],
        [MERGE_OP_COPY, MERGE_OP_MERGE, MERGE_OP_MERGE],
    ]

    # Case 2: Exact multiple of total_chunk_size with an uncached request in the middle.
    c2 = run_case([8, 0, 16], 8)
    assert c2.chunked_loop_num == 3
    assert c2.max_chunk_len_per_loop == [8, 8, 8]
    assert c2.host_chunked_seq_len.tolist() == [[8, 0, 0], [0, 0, 8], [0, 0, 8]]
    assert c2.host_merge_op_tensor.tolist() == [
        [MERGE_OP_COPY, MERGE_OP_SKIP, MERGE_OP_SKIP],
        [MERGE_OP_SKIP, MERGE_OP_SKIP, MERGE_OP_COPY],
        [MERGE_OP_SKIP, MERGE_OP_SKIP, MERGE_OP_MERGE],
        [MERGE_OP_MERGE, MERGE_OP_COPY, MERGE_OP_MERGE],
    ]


def _patch_cpu_core_allocations(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        interface_module.AttentionMetadata,
        "get_empty",
        staticmethod(
            lambda buffers, tensor_shape, dtype, cache_name, capture_graph=False: torch.zeros(
                tensor_shape, dtype=dtype
            )
        ),
    )
    orig_empty = torch.empty

    def cpu_empty(*args, **kwargs):
        if kwargs.get("device") == "cuda":
            kwargs = {**kwargs, "device": "cpu"}
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", cpu_empty)
    monkeypatch.setattr(core_module, "prefer_pinned", lambda: False)
    monkeypatch.setattr(mla_context_module, "prefer_pinned", lambda: False)


def _fake_kv_manager():
    return SimpleNamespace(
        num_pools=1,
        max_blocks_per_seq=4,
        max_seq_len=64,
        tokens_per_block=16,
        host_kv_cache_block_offsets=torch.zeros((1, 4, 2, 4), dtype=torch.int32),
    )


@pytest.mark.parametrize(
    ("draft_cls", "draft_mode", "expect_ok"),
    [
        (DenseLinearDraftMetadata, "none", False),
        (DenseLinearDraftMetadata, "same", False),
        (DenseLinearDraftMetadata, "separate", True),
        (LinearDraftMetadata, "none", False),
        (LinearDraftMetadata, "same", False),
        (LinearDraftMetadata, "separate", True),
        (SharedKVCacheDenseLinearDraftMetadata, "none", True),
        (SharedKVCacheDenseLinearDraftMetadata, "same", True),
        (SharedKVCacheDenseLinearDraftMetadata, "separate", False),
        (SharedKVCacheLinearDraftMetadata, "none", True),
        (SharedKVCacheLinearDraftMetadata, "same", True),
        (SharedKVCacheLinearDraftMetadata, "separate", False),
    ],
)
def test_draft_cache_manager_compatibility_guards(
    monkeypatch: pytest.MonkeyPatch,
    draft_cls: type[Metadata],
    draft_mode: str,
    expect_ok: bool,
) -> None:
    _patch_cpu_core_allocations(monkeypatch)
    monkeypatch.setattr(claims, "_claimed_owners", {})
    target_mgr = _fake_kv_manager()
    draft_mgr = (
        None
        if draft_mode == "none"
        else (target_mgr if draft_mode == "same" else _fake_kv_manager())
    )
    cfg = MetadataConfig(
        max_num_requests=2,
        max_num_tokens=8,
        max_num_sequences=2,
        kv_cache_manager=target_mgr,
        draft_kv_cache_manager=draft_mgr,
    )
    types = [TrtllmCoreMetadata, SpecDecodingMetadata, SparseMetadata, draft_cls]
    if not expect_ok:
        with pytest.raises(ValueError, match="draft KV cache"):
            build_metadata(types, cfg)
    else:
        core = build_metadata(types, cfg)
        assert isinstance(core, TrtllmCoreMetadata)
        draft = core.get_metadata(draft_cls)
        assert draft is not None
        expected_mgr = draft_mgr if draft_mode == "separate" else target_mgr
        assert draft.draft_metadata.kv_cache_manager is expected_mgr
        assert draft.draft_metadata.workspace is core.workspace
        graph = core.create_cuda_graph_metadata(1)
        assert graph.draft_metadata.workspace is None
        assert graph.draft_metadata.cuda_graph_workspace is core.cuda_graph_workspace
        for target in (core, graph):
            _check_draft_workspace_claim(
                target, shared=draft_cls is SharedKVCacheLinearDraftMetadata
            )


def _check_draft_workspace_claim(target: TrtllmCoreMetadata, *, shared: bool) -> None:
    class FakeCudaBuffer(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    claims.claim_attention_metadata(target)
    plans = target.draft_metadata.fmha_plan_caches
    assert (plans is target.fmha_plan_caches) is shared
    buffer = torch.empty(1).as_subclass(FakeCudaBuffer)
    plans["prims_ts_sparse_mla.workspace"] = {"buffer": buffer}
    assert claims.claimed_runtime_storages().count((buffer.data_ptr(), ATTENTION_WORKSPACE)) == 1


@pytest.mark.parametrize("draft_cls", [DFlashDraftMetadata, StandaloneDSparkDraftMetadata])
def test_cuda_graph_returns_core_with_independent_draft(
    monkeypatch: pytest.MonkeyPatch, draft_cls: type[DraftMetadata]
) -> None:
    _patch_cpu_core_allocations(monkeypatch)
    config = MetadataConfig(
        max_num_requests=1,
        max_num_sequences=1,
        max_num_tokens=2,
        max_draft_tokens=1,
        kv_cache_manager=_fake_kv_manager(),
        draft_kv_cache_manager=_fake_kv_manager(),
    )
    core = build_metadata(
        [TrtllmCoreMetadata, SpecDecodingMetadata, SparseMetadata, draft_cls], config
    )
    graph = core.create_cuda_graph_metadata(1, max_draft_tokens=1)
    assert isinstance(graph, TrtllmCoreMetadata)
    assert graph.is_cuda_graph
    draft = graph.get_metadata(draft_cls)
    assert draft is not None and draft is not core.get_metadata(draft_cls)
    assert draft.get_metadata(TrtllmCoreMetadata) is graph


def test_draft_hooks_share_one_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_cpu_core_allocations(monkeypatch)
    initialized = []

    class DraftMode(SharedKVCacheDenseLinearDraftMetadata):
        draft_requires = (MlaContextMetadata, *SharedKVCacheDenseLinearDraftMetadata.draft_requires)

    class DraftOnly(Metadata):
        requires = (TrtllmCoreMetadata,)

        def init_cuda_graph_metadata(self, graph_metadata: Metadata) -> None:
            initialized.append((self, graph_metadata))

    class DraftHook(DraftMetadata):
        requires = (LinearDraftLengthsMetadata,)
        draft_requires = (DraftOnly,)

    config = MetadataConfig(
        max_num_requests=1,
        max_num_tokens=2,
        max_num_sequences=1,
        kv_cache_manager=_fake_kv_manager(),
    )
    core = build_metadata([TrtllmCoreMetadata, DraftMode, DraftHook], config)
    lengths = core.get_metadata(LinearDraftLengthsMetadata)
    hook = core.get_metadata(DraftHook)
    assert lengths is not None and hook is not None
    draft = core.draft_metadata
    assert isinstance(draft, TrtllmCoreMetadata)
    assert hook.draft_metadata is lengths.draft_metadata is draft
    assert core.get_metadata(DraftOnly) is None
    assert draft.get_metadata(DraftOnly) is not None
    assert draft.attached_types().count(TrtllmCoreMetadata) == 1
    assert draft.get_metadata(DraftMetadata) is None
    graph_draft = core.create_cuda_graph_metadata(1).draft_metadata
    assert initialized == [(draft.get_metadata(DraftOnly), graph_draft.get_metadata(DraftOnly))]


@pytest.mark.parametrize("requirements", [(), (DraftMetadata,)])
def test_linear_draft_requires_core(
    monkeypatch: pytest.MonkeyPatch, requirements: tuple[type[Metadata], ...]
) -> None:
    _patch_cpu_core_allocations(monkeypatch)

    class DraftMode(SharedKVCacheDenseLinearDraftMetadata):
        draft_requires = requirements

    config = MetadataConfig(kv_cache_manager=_fake_kv_manager())
    with pytest.raises(ValueError, match="DraftMode"):
        build_metadata([TrtllmCoreMetadata, DraftMode], config)


def test_core_metadata_two_stage_length_preparation(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import patch

    from tensorrt_llm._torch.pyexecutor import device_copy
    from tensorrt_llm._torch.pyexecutor.device_copy import CopySite

    _patch_cpu_core_allocations(monkeypatch)
    kv_mgr = _fake_kv_manager()
    kv_mgr.copy_batch_block_offsets = lambda *args, **kwargs: None
    cfg = MetadataConfig(
        max_num_requests=4,
        max_num_tokens=16,
        max_num_sequences=4,
        kv_cache_manager=kv_mgr,
    )
    core = build_metadata([TrtllmCoreMetadata], cfg)

    step = _dummy_inputs(
        seq_lens=torch.tensor([3, 2, 2], dtype=torch.int),
        num_contexts=1,
        request_ids=[1, 2, 3],
        prompt_lens=[4, 5, 7],
        kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[1, 5, 7]),
        stage_host=True,
    )
    with patch.object(device_copy, "copy", wraps=device_copy.copy) as copy:
        core.prepare_all(step)
    assert [call.args[0] for call in copy.call_args_list] == [
        CopySite.ATTN_BASE_SEQ_LENS,
        CopySite.ATTN_PROMPT_LENS,
        CopySite.ATTN_BASE_KV_LENS,
        CopySite.ATTN_SEQ_LENS_FROM_BASE,
        CopySite.ATTN_KV_LENS_FROM_BASE,
    ]
    assert core.seq_lens_cuda.tolist() == [3, 2, 2]
    assert core.prompt_lens_cuda_runtime.tolist() == [4, 5, 7]
    assert core.base_kv_lens_cuda[:3].tolist() == [4, 7, 9]
    assert core.kv_lens_cuda_runtime.tolist() == [4, 7, 9]
    kv_ptr = core.kv_lens_cuda.data_ptr()
    seq_ptr = core.seq_lens_cuda.data_ptr()

    offsets = torch.tensor([-2, -1], dtype=torch.int32)
    step_derived = _dummy_inputs(
        seq_lens=step.seq_lens,
        num_contexts=1,
        request_ids=[1, 2, 3],
        prompt_lens=[4, 5, 7],
        kv_cache_params=step.kv_cache_params,
        kv_lens_offsets=offsets,
        stage_host=False,
    )
    # Two stage_host=False passes with negative offsets must not accumulate.
    core.prepare_all(step_derived)
    assert core.kv_lens_cuda_runtime.tolist() == [4, 5, 8]
    assert core.kv_lens_cuda.data_ptr() == kv_ptr
    assert core.seq_lens_cuda.data_ptr() == seq_ptr

    core.prepare_all(step_derived)
    assert core.kv_lens_cuda_runtime.tolist() == [4, 5, 8]
    assert core.kv_lens_cuda.data_ptr() == kv_ptr
    assert core.seq_lens_cuda.data_ptr() == seq_ptr

    # No-offset control restores the staged base lengths.
    step_no_offset = _dummy_inputs(
        seq_lens=step.seq_lens,
        num_contexts=1,
        request_ids=[1, 2, 3],
        prompt_lens=[4, 5, 7],
        kv_cache_params=step.kv_cache_params,
        kv_lens_offsets=None,
        stage_host=False,
    )
    core.prepare_all(step_no_offset)
    assert core.kv_lens_cuda_runtime.tolist() == [4, 7, 9]


@pytest.mark.parametrize(
    ("case", "expected_max_blocks"),
    [
        ("non_spec", 2),
        ("draft_kv_cache_manager", None),
        ("max_draft_tokens", None),
        ("is_spec_decoding_enabled", None),
        ("num_extra_kv_tokens", None),
        ("has_speculative_draft_tokens", None),
        ("zero_tokens_per_block", None),
    ],
)
def test_core_metadata_copy_batch_block_offsets_max_blocks(
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    expected_max_blocks: int | None,
) -> None:
    _patch_cpu_core_allocations(monkeypatch)
    seen_max_blocks: list[int | None] = []
    kv_mgr = _fake_kv_manager()
    if case == "zero_tokens_per_block":
        kv_mgr.tokens_per_block = 0

    def record_copy(*args, max_blocks=None, **kwargs) -> None:
        seen_max_blocks.append(max_blocks)

    kv_mgr.copy_batch_block_offsets = record_copy
    cfg = MetadataConfig(
        max_num_requests=2,
        max_num_tokens=8,
        max_num_sequences=2,
        kv_cache_manager=kv_mgr,
        draft_kv_cache_manager=_fake_kv_manager() if case == "draft_kv_cache_manager" else None,
        max_draft_tokens=2 if case == "max_draft_tokens" else 0,
        runtime_features=AttentionRuntimeFeatures(
            has_speculative_draft_tokens=(case == "has_speculative_draft_tokens")
        ),
    )
    core = build_metadata([TrtllmCoreMetadata], cfg)
    if case == "is_spec_decoding_enabled":
        core.is_spec_decoding_enabled = True

    step = _dummy_inputs(
        seq_lens=torch.tensor([4], dtype=torch.int),
        num_contexts=1,
        request_ids=[1],
        prompt_lens=[20],
        kv_cache_params=KVCacheParams(
            use_cache=True,
            num_cached_tokens_per_seq=[16],
            num_extra_kv_tokens=2 if case == "num_extra_kv_tokens" else 0,
        ),
        stage_host=True,
    )
    core.prepare_all(step)
    assert seen_max_blocks == [expected_max_blocks]


@pytest.mark.parametrize(
    ("draft_cls", "separate"),
    [
        (DenseLinearDraftMetadata, True),
        (SharedKVCacheDenseLinearDraftMetadata, False),
    ],
)
@pytest.mark.parametrize("chunked_prefill", [False, True])
def test_eagle3_mla_drafter_attaches_mla_context_metadata(
    monkeypatch: pytest.MonkeyPatch,
    draft_cls: type[Metadata],
    separate: bool,
    chunked_prefill: bool,
) -> None:
    _patch_cpu_core_allocations(monkeypatch)
    target_mgr = _fake_kv_manager()
    draft_mgr = _fake_kv_manager() if separate else None
    cfg = MetadataConfig(
        max_num_requests=2,
        max_num_tokens=8,
        max_num_sequences=2,
        kv_cache_manager=target_mgr,
        draft_kv_cache_manager=draft_mgr,
        runtime_features=AttentionRuntimeFeatures(
            cache_reuse=True,
            chunked_prefill=chunked_prefill,
            chunk_size=16,
            chunked_prefill_buffer_batch_size=1,
        ),
        draft_is_mla=True,
    )
    core = build_metadata(
        [TrtllmCoreMetadata, SpecDecodingMetadata, SparseMetadata, draft_cls], cfg
    )
    draft = core.get_metadata(draft_cls)
    assert draft is not None
    assert draft.draft_metadata.get_metadata(MlaContextMetadata) is not None
    assert draft.draft_metadata.enable_context_mla_with_cached_kv is True
    assert (
        draft.draft_metadata.get_metadata(ChunkedPrefillMetadata) is not None
    ) is chunked_prefill


def _build_sparse_core(
    backend: type,
    manager: object,
    params: object,
    *,
    mla: bool,
    draft_manager: object | None = None,
) -> TrtllmCoreMetadata:
    from tensorrt_llm._torch.pyexecutor.engine.metadata import build_attention_metadata_v2
    from tensorrt_llm.mapping import Mapping

    spec_config = None
    if draft_manager is not None:
        from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode

        spec_config = SimpleNamespace(
            spec_dec_mode=SpeculativeDecodingMode.MTP_EAGLE_ONE_MODEL,
            is_linear_tree=True,
            max_draft_len=3,
        )
    return build_attention_metadata_v2(
        SimpleNamespace(
            pretrained_config=SimpleNamespace(
                kv_lora_rank=512 if mla else None, qk_rope_head_dim=64
            ),
            sparse_attention_config=SimpleNamespace(to_sparse_metadata_params=lambda **kw: params),
            is_generation=True,
            enable_flash_mla=False,
        ),
        max_batch_size=2,
        max_num_tokens=8,
        max_beam_width=1,
        attention_backend=backend,
        attention_runtime_features=AttentionRuntimeFeatures(cache_reuse=True),
        mapping=Mapping(world_size=1),
        kv_cache_manager=manager,
        draft_kv_cache_manager=draft_manager,
        spec_config=spec_config,
    )


def _dsa_setup(monkeypatch: pytest.MonkeyPatch):
    from tensorrt_llm._torch.attention.backends.sparse.dsa import (
        DSAMetadataParams,
        DSATrtllmAttention,
    )
    from tensorrt_llm._torch.attention.metadata import dsa

    _patch_cpu_core_allocations(monkeypatch)
    monkeypatch.setattr(dsa, "get_num_sms", lambda: 1)
    monkeypatch.setattr(dsa, "get_sm_version", lambda: 100)
    monkeypatch.setattr(dsa, "prefer_pinned", lambda: False)
    monkeypatch.setattr(
        dsa, "get_paged_mqa_logits_metadata", lambda *args: torch.zeros((2, 2), dtype=torch.int32)
    )
    manager = _fake_kv_manager()
    manager.index_head_dim = 128
    manager.indexer_k_cache_page_scale = 2
    manager.copy_batch_block_offsets = lambda *args, **kw: None
    manager.get_pool_block_indices = lambda *args, **kw: torch.tensor(
        [[3, 7, -1, -1], [5, 9, -1, -1]], dtype=torch.int32
    )
    manager.dtype = torch.bfloat16
    manager.head_dim = 4
    manager.get_unique_primary_pool = lambda: torch.zeros((10, 1, 1, 16, 4))
    params = DSAMetadataParams(
        indexer_max_chunk_size=32,
        max_sparse_topk=4,
        index_head_dim=128,
        enable_indexer_skip=False,
        enable_heuristic_topk=False,
        use_cute_dsl_topk=False,
        use_cute_dsl_paged_mqa_logits=False,
        q_split_threshold=32,
    )
    return DSATrtllmAttention, manager, params


def test_dsa_v2_physical_pages_and_corrected_slot_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.attention.metadata import dsa

    backend, manager, params = _dsa_setup(monkeypatch)
    core = _build_sparse_core(backend, manager, params, mla=True)
    step = _dummy_inputs(
        seq_lens=torch.tensor([2, 1], dtype=torch.int32),
        num_contexts=1,
        request_ids=[8, 3],
        prompt_lens=[17, 8],
        kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[15, 9]),
    )
    core.prepare_all(step)
    assert core.get_metadata(dsa.DSAMetadata) is not None
    assert core.block_table[:, :2].tolist() == [[3, 7], [5, -1]]
    assert core.indexer_k_cache_block_offsets.tolist() == [[6, 14, 0, 0], [10, 18, 0, 0]]
    assert core.num_ctx_mla_kv_tokens == 17
    assert core.cu_seqlen_ke[:2].tolist() == [16, 17]
    stride = 16 * (128 + 4)
    assert core.slot_mapping_fp8_fullkv.shape == (17,)
    assert core.slot_mapping_fp8_fullkv[16].item() == 14 * stride
    core.prepare_all(replace(step, stage_host=False, kv_lens_offsets=torch.tensor([-1])))
    assert core.req_idx_per_token[:3].tolist() == [0, 0, 1]
    assert core.slot_mapping_fp8[:3].tolist() == [
        6 * stride + 15 * 128,
        14 * stride,
        10 * stride + 8 * 128,
    ]
    assert core.gen_kv_indptr[:2].tolist() == [0, 9]
    core._ensure_pool_view_cached(local_layer_idx=0)
    assert core._cached_req_idx_gen.tolist() == [0]

    monkeypatch.setattr(dsa, "_fused_dsa_metadata_enabled", lambda: False)
    decode = replace(step, num_contexts=0, seq_lens=torch.ones(2, dtype=torch.int32))
    core.prepare_all(decode)
    core.prepare_all(replace(decode, stage_host=False))
    assert core.num_ctx_mla_kv_tokens == core.num_ctx_kv_tokens == 0
    assert core.gen_cached_token_indptr.tolist() == [0, 15, 24]
    assert core.gen_kv_indptr.tolist() == [0, 16, 26]
    assert core.req_idx_per_token[:2].tolist() == [0, 1]


def test_dsa_mtp_reuses_prefill_topk_for_short_prompts(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch import utils
    from tensorrt_llm._torch.attention.metadata import dsa
    from tensorrt_llm._torch.attention.metadata.batch_inputs import SpecStepInputs
    from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode

    backend, manager, params = _dsa_setup(monkeypatch)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 0))
    monkeypatch.setattr(dsa, "_fused_dsa_metadata_enabled", lambda: False)
    monkeypatch.setattr(utils, "is_piecewise_running", lambda: True)
    target = _build_sparse_core(
        backend,
        manager,
        replace(params, enable_indexer_skip=True, mtp_index_share=True),
        mla=True,
        draft_manager=manager,
    )
    hooks = target.get_metadata(DraftMetadata)
    draft = hooks.draft_metadata
    step = _dummy_inputs(
        seq_lens=torch.tensor([2, 2], dtype=torch.int),
        num_contexts=2,
        request_ids=[1, 2],
        prompt_lens=[2, 2],
        kv_cache_params=KVCacheParams(
            use_cache=True, num_cached_tokens_per_seq=[0, 0], num_extra_kv_tokens=2
        ),
        spec=SpecStepInputs(
            SpeculativeDecodingMode.MTP_EAGLE_ONE_MODEL, 3, 3, tokens_per_gen_step=4
        ),
    )
    target.prepare_all(step)
    draft.prepare_all(step)
    target.prepare_all(replace(step, stage_host=False))
    hooks.begin_draft_loop_all(torch.ones(2, dtype=torch.int))
    hooks.begin_draft_step_all(0)
    assert draft.skip_indexer_for_ctx_reqs
    hooks.end_draft_step_all(0)
    hooks.begin_draft_step_all(1)
    assert draft.indexer_skip_topk
    assert not draft.skip_indexer_for_gen_reqs
    hooks.end_draft_step_all(1)
    hooks.end_draft_loop_all()


def _qsa_setup(monkeypatch: pytest.MonkeyPatch):
    from tensorrt_llm._torch.attention.backends.sparse.qsa import (
        QSASparseMetadataParams,
        QSATrtllmAttention,
        kernels,
    )
    from tensorrt_llm._torch.modules.qwen4_exp.cache_manager import Qwen4ExpHybridCacheManager

    _patch_cpu_core_allocations(monkeypatch)
    manager = Mock(spec=Qwen4ExpHybridCacheManager, **vars(_fake_kv_manager()))
    manager.num_attention_op_pools = 2
    manager.fp4_mla_layout = None
    manager.mixed_precision_high_layers = None
    manager.keeps_recurrent_state = False
    manager.num_locality_domains = 1
    manager.enable_swa_scratch_reuse = False
    manager.qsa_position_layer_id = 3
    manager.get_qsa_attention_pool_layout.return_value = (1, 6)

    def unscale(
        *, scaled_block_table: torch.Tensor, block_table: torch.Tensor, page_index_scale: int
    ) -> None:
        block_table.copy_(scaled_block_table // page_index_scale)

    monkeypatch.setattr(kernels, "triton_qsa_unscale_block_table", unscale)
    return QSATrtllmAttention, manager, QSASparseMetadataParams(token_topk=8, compress_ratio=4)


def test_qsa_v2_refreshes_packed_rows_in_place(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.attention.metadata.qsa import QSAMetadata

    backend, manager, params = _qsa_setup(monkeypatch)
    core = _build_sparse_core(backend, manager, params, mla=False)
    graph = core.create_cuda_graph_metadata(2)
    assert graph.get_metadata(QSAMetadata) is not None
    assert graph.qsa_block_table.data_ptr() != core.qsa_block_table.data_ptr()
    step = _dummy_inputs(
        seq_lens=torch.tensor([2, 1], dtype=torch.int32),
        num_contexts=1,
        request_ids=[1, 2],
        prompt_lens=[5, 4],
        kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[3, 7]),
    )
    core.kv_cache_block_offsets[1, :, 0, 0] = torch.tensor([12, 18])
    core.prepare_all(step)
    positions = core.qsa_logical_positions
    core.prepare_all(replace(step, stage_host=False))
    assert core.qsa_block_table[:, 0].tolist() == [2, 3]
    assert core.qsa_req_idx_per_token[:3].tolist() == [0, 0, 1]
    assert positions[:3].tolist() == [3, 4, 7]
    assert core.qsa_visible_blocks[:3].tolist() == [1, 1, 2]
    core.prepare_all(replace(step, stage_host=False, kv_lens_offsets=torch.tensor([-1])))
    assert core.qsa_logical_positions is positions
    assert positions[:3].tolist() == [3, 4, 6]
    assert core.qsa_sequence_lengths[:3].tolist() == [5, 5, 7]
    assert core.qsa_visible_blocks[:3].tolist() == [1, 1, 1]

    # A pipeline rank with only recurrent layers has no QSA pages.
    manager.qsa_position_layer_id = None
    local = core.create_cuda_graph_metadata(2)
    local.prepare_all(step)
    local.prepare_all(replace(step, stage_host=False))
    assert not local.qsa_has_local_layers
    assert not hasattr(local, "qsa_block_table")


@pytest.mark.parametrize("algorithm", ["dsa", "qsa"])
def test_sparse_mtp_eagle_draft_steps(monkeypatch: pytest.MonkeyPatch, algorithm: str) -> None:
    from tensorrt_llm._torch.attention.metadata.batch_inputs import SpecStepInputs
    from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 0))
    if algorithm == "dsa":
        from tensorrt_llm._torch.attention.metadata import dsa

        backend, manager, params = _dsa_setup(monkeypatch)
        monkeypatch.setattr(dsa, "_fused_dsa_metadata_enabled", lambda: False)
        draft_manager = copy(manager)
        draft_manager.indexer_k_cache_page_scale = 3
    else:
        from tensorrt_llm._torch.attention.backends.sparse.qsa import kernels

        backend, manager, params = _qsa_setup(monkeypatch)
        manager.qsa_shared_topk_slots = {3: 0}
        _, draft_manager, _ = _qsa_setup(monkeypatch)
        draft_manager.qsa_shared_topk_slots = {4: 0, 5: 1}
        draft_manager.get_qsa_attention_pool_layout.return_value = (0, 2)

        def decode_mapping(*, kv_lens, logical_positions, **kwargs):
            logical_positions.copy_(kv_lens - 1)

        monkeypatch.setattr(kernels, "triton_qsa_decode_token_mapping", decode_mapping)

    target = _build_sparse_core(
        backend,
        manager,
        replace(params, mtp_index_share=True),
        mla=algorithm == "dsa",
        draft_manager=draft_manager,
    )
    hooks = target.get_metadata(DraftMetadata)
    draft = hooks.draft_metadata
    assert draft.kv_cache_manager is draft_manager
    step = _dummy_inputs(
        seq_lens=torch.tensor([2, 4], dtype=torch.int),
        num_contexts=1,
        request_ids=[1, 2],
        prompt_lens=[16, 6],
        kv_cache_params=KVCacheParams(
            use_cache=True, num_cached_tokens_per_seq=[14, 6], num_extra_kv_tokens=2
        ),
        spec=SpecStepInputs(
            SpeculativeDecodingMode.MTP_EAGLE_ONE_MODEL, 3, 3, tokens_per_gen_step=4
        ),
    )
    target.prepare_all(step)
    draft.prepare_all(step)
    target.prepare_all(replace(step, stage_host=False, kv_lens_offsets=torch.tensor([-1])))
    if algorithm == "qsa":
        draft.kv_cache_block_offsets[0, :, 0, 0] = torch.tensor([8, 12])
    accepted = torch.tensor([1, 2], dtype=torch.int)
    hooks.begin_draft_loop_all(accepted)
    hooks.begin_draft_step_all(0)
    assert draft.kv_lens_cuda_runtime.tolist() == [16, 9]
    if algorithm == "dsa":
        assert draft.in_mtp_draft_loop and not draft.indexer_skip_topk
        assert draft.mtp_num_accepted is accepted
        assert draft.shared_topk_indices is not target.shared_topk_indices
        assert draft.block_table[0, 1] == 7
        assert draft.gen_kv_indptr[1] == 9
        assert not draft.indexer_schedule_stale
    else:
        assert draft.qsa_in_mtp_draft_loop and not draft.qsa_indexer_skip_topk
        assert draft.qsa_mtp_num_accepted is accepted
        assert draft.qsa_block_table is not target.qsa_block_table
        assert draft.qsa_logical_positions is not target.qsa_logical_positions
        assert draft.qsa_needs_speculative_snapshot
        assert draft.qsa_block_table[:, 0].tolist() == [4, 6]
        assert draft.qsa_logical_positions[:6].tolist() == [14, 15, 5, 6, 7, 8]
        assert draft.qsa_shared_topk_indices.shape[0] == 2
        draft.qsa_shared_topk_captured_slots.add(1)
    hooks.end_draft_step_all(0)

    for i in (1, 2):
        hooks.begin_draft_step_all(i)
        assert draft.kv_lens_cuda_runtime.tolist() == [16 + i, 7 + i]
        assert draft.kv_lens_runtime.tolist() == [16 + i, 10 + i]
        assert target.kv_lens_runtime.tolist() == [16, 10]
        if algorithm == "dsa":
            assert draft.indexer_skip_topk and not target.in_mtp_draft_loop
            assert draft.indexer_schedule_stale
            assert draft.max_gen_seq_len == 1
            assert draft.slot_mapping_fp8[0] == 7 * 3 * 16 * 132 + (i - 1) * 128
            assert draft.gen_kv_indptr.tolist() == [0, 16 + i, 23 + 2 * i]
        else:
            assert draft.qsa_indexer_skip_topk and not target.qsa_in_mtp_draft_loop
            assert draft.qsa_logical_positions[:2].tolist() == [15 + i, 6 + i]
            assert draft.qsa_shared_topk_captured_slots == {1}
        hooks.end_draft_step_all(i)
    hooks.end_draft_loop_all()
    assert target.seq_lens_cuda.tolist() == [2, 4]
    assert target.kv_lens_cuda_runtime.tolist() == [16, 9]
    if algorithm == "dsa":
        assert not draft.indexer_skip_topk and not draft.in_mtp_draft_loop
        assert draft.mtp_num_accepted is None
    else:
        assert not draft.qsa_indexer_skip_topk and not draft.qsa_in_mtp_draft_loop
        assert draft.qsa_mtp_num_accepted is None
        assert not draft.qsa_shared_topk_captured_slots
