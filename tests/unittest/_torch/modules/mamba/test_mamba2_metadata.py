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
"""Unit tests for Mamba2 metadata preparation optimizations."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from _torch.helpers import triton_num_compiled

from tensorrt_llm._torch.modules.fla.cached_replay import CACHED_REPLAY_PARTITION_MIN_BATCH_SIZE
from tensorrt_llm._torch.modules.fla.gdn_metadata import GDNMambaMetadata, GDNVerifyMode
from tensorrt_llm._torch.modules.mamba import mamba2_metadata, replay_metadata
from tensorrt_llm._torch.modules.mamba.cache_manager import (
    MIN_REPLAY_HISTORY_SIZE,
    Mamba2VerifyMode,
    ReplayStateUpdateMetadata,
)
from tensorrt_llm._torch.modules.mamba.mamba2_metadata import (
    Mamba2Metadata,
    cu_seqlens_to_chunk_indices_offsets,
    cu_seqlens_to_chunk_indices_offsets_triton,
)
from tensorrt_llm._torch.modules.mamba.replay_metadata import (
    _FUSED_GDN_REPLAY_WORK_ITEMS_MAX_BATCH_SIZE,
    REPLAY_WORK_CACHE_BUF_IDX,
    REPLAY_WORK_CACHE_SLOT,
    REPLAY_WORK_ITEM_WIDTH,
    REPLAY_WORK_PNAT,
    REPLAY_WORK_POSITION_IN_DECODE_BATCH,
    REPLAY_WORK_REPLAY_SLOT,
    ReplayMamba2Metadata,
    _build_replay_work_items_torch,
    _build_replay_work_items_triton,
)
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.device_copy import CopySite, DeviceCopyBuffer

skip_no_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA required for triton kernels",
)


@pytest.fixture(autouse=True)
def _fresh_dynamo_cache():
    """Compile the ATen work-item builder per test. Together the tests hand it more layouts
    (contiguous or strided bookkeeping, shared or private replay slots, a single decode) than
    dynamo's recompile limit admits in one process, while a manager keeps one layout."""
    torch._dynamo.reset()


class _GdnReplayCacheManager:
    mamba2_verify_mode = Mamba2VerifyMode.REPLAY
    gdn_verify_mode = GDNVerifyMode.CACHED_REPLAY
    supports_dynamic_draft_len = False
    use_gdn_cached_replay_all_layer_commit = True

    @staticmethod
    def gdn_replay_partitioned(num_decodes):
        return num_decodes >= CACHED_REPLAY_PARTITION_MIN_BATCH_SIZE

    def __init__(self, prev_num_accepted_tokens, cache_buf_idx):
        self.prev_num_accepted_tokens = prev_num_accepted_tokens
        self.cache_buf_idx = cache_buf_idx

    def get_replay_state_update_metadata(self):
        return ReplayStateUpdateMetadata(
            prev_num_accepted_tokens=self.prev_num_accepted_tokens,
            cache_buf_idx=self.cache_buf_idx,
            replay_step_width=6,
            replay_history_size=MIN_REPLAY_HISTORY_SIZE,
        )


def _gdn_replay_attn_metadata(
    manager: object, batch_size: int, num_contexts: int, width: int = 6
) -> SimpleNamespace:
    """Build attention metadata with one query token per context request."""
    return SimpleNamespace(
        kv_cache_manager=manager,
        seq_lens=torch.tensor([1] * num_contexts + [width] * (batch_size - num_contexts)),
        num_contexts=num_contexts,
        num_ctx_tokens=num_contexts,
        num_tokens=num_contexts + (batch_size - num_contexts) * width,
    )


@pytest.mark.parametrize("metadata_cls", [ReplayMamba2Metadata, GDNMambaMetadata])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("num_decodes", [0, 2])
def test_replay_mode_uses_one_metadata_query(monkeypatch, metadata_cls, enabled, num_decodes):
    replay = SimpleNamespace(
        prev_num_accepted_tokens=torch.zeros(10, dtype=torch.int32),
        cache_buf_idx=torch.zeros(10, dtype=torch.int32),
        replay_step_width=3,
        replay_history_size=MIN_REPLAY_HISTORY_SIZE,
    )

    class Manager:
        mamba2_verify_mode = Mamba2VerifyMode.REPLAY if enabled else Mamba2VerifyMode.INTERMEDIATE
        gdn_verify_mode = GDNVerifyMode.CACHED_REPLAY if enabled else GDNVerifyMode.INTERMEDIATE
        supports_dynamic_draft_len = False
        use_gdn_cached_replay_all_layer_commit = False
        get_replay_state_update_metadata = Mock(return_value=replay if enabled else None)

        @property
        def use_replay_state_update(self):
            raise AssertionError("Replay mode must come from verify_mode, not the legacy flag")

    manager = Manager()
    metadata = object.__new__(metadata_cls)
    metadata.state_indices = [7, 2, 9]
    metadata.replay_state_indices = [8, 3, 10]
    metadata.replay_work_items = object()
    metadata.replay_n_writes = object()
    build = Mock()
    # Contiguous bookkeeping up to the fused maximum takes the one-launch builder, anything else
    # the ATen one; either way the replay mode comes from the explicit VerifyMode enum.
    for builder in ("_build_replay_work_items_torch", "_build_replay_work_items_triton"):
        monkeypatch.setattr(replay_metadata, builder, build)
    if metadata_cls is GDNMambaMetadata:
        GDNMambaMetadata._prepare_replay_work_items(
            metadata, _gdn_replay_attn_metadata(manager, 1 + num_decodes, 1, width=3)
        )
    else:
        ReplayMamba2Metadata._prepare_replay_work_items(metadata, manager, 1 + num_decodes, 1)
    if enabled:
        manager.get_replay_state_update_metadata.assert_called_once_with()
    else:
        manager.get_replay_state_update_metadata.assert_not_called()
    if metadata_cls is GDNMambaMetadata:
        assert metadata.replay_num_decodes == (num_decodes if enabled else 0)
    if enabled and num_decodes:
        build.assert_called_once_with(
            [2, 9],
            replay.prev_num_accepted_tokens,
            replay.cache_buf_idx,
            metadata.replay_work_items,
            metadata.replay_n_writes,
            replay.replay_step_width,
            replay.replay_history_size,
            [3, 10],
        )
    else:
        build.assert_not_called()


def test_replay_metadata_optional_for_non_mamba_manager():
    metadata = object.__new__(GDNMambaMetadata)
    metadata.replay_num_decodes = 10
    metadata._prepare_replay_work_items(_gdn_replay_attn_metadata(SimpleNamespace(), 3, 1))
    assert metadata.replay_num_decodes == 0
    # The Mamba2 metadata keeps no decode count; it builds nothing without replay.
    ReplayMamba2Metadata._prepare_replay_work_items(
        object.__new__(ReplayMamba2Metadata), SimpleNamespace(), 3, 1
    )


def test_mamba2_replay_builds_work_items_without_the_gdn_gates(monkeypatch):
    """Mamba2 replay always reads the work items: the GDN gates (FlashInfer ring replay, the
    fused small-batch commit) leave the Mamba2 metadata alone."""
    build = Mock()
    monkeypatch.setattr(replay_metadata, "_build_replay_work_items_triton", build)
    manager = _GdnReplayCacheManager(
        torch.zeros(4, dtype=torch.int32), torch.zeros(4, dtype=torch.int32)
    )
    manager.gdn_verify_mode = GDNVerifyMode.FLASHINFER_RING_REPLAY
    for metadata_cls, builds in ((ReplayMamba2Metadata, True), (GDNMambaMetadata, False)):
        build.reset_mock()
        metadata = object.__new__(metadata_cls)
        metadata.state_indices = metadata.replay_state_indices = [0, 1, 2]
        metadata.replay_work_items = metadata.replay_n_writes = object()
        if metadata_cls is GDNMambaMetadata:
            GDNMambaMetadata._prepare_replay_work_items(
                metadata, _gdn_replay_attn_metadata(manager, 3, 1)
            )
        else:
            ReplayMamba2Metadata._prepare_replay_work_items(metadata, manager, 3, 1)
        assert build.called is builds, metadata_cls


class _StateIndexCacheManager:
    """Returns ``state_indices`` as set, a list or a CPU tensor, for a batch of decode requests."""

    def __init__(self, state_indices):
        self.state_indices = state_indices

    def get_state_indices(self, request_ids, is_padding):
        return self.state_indices[: len(request_ids)]


def _decode_attn_metadata(kv_cache_manager):
    """Attention metadata of a two-request decode step."""
    seq_lens = torch.tensor([1, 1], dtype=torch.int)
    return SimpleNamespace(
        seq_lens=seq_lens,
        seq_lens_cuda=seq_lens.cuda(),
        num_contexts=0,
        num_ctx_tokens=0,
        kv_cache_manager=kv_cache_manager,
        request_ids=[10, 11],
        kv_cache_params=None,
    )


@skip_no_cuda
@pytest.mark.parametrize("metadata_cls", [ReplayMamba2Metadata, GDNMambaMetadata])
def test_prepare_fills_static_replay_slots_for_private_replay(metadata_cls):
    """A manager with PRIVATE replay buffers gets its replay slots copied into one static buffer, so CUDA graphs keep
    reading the same address; otherwise the replay slots alias the state slots."""

    class PrivateReplayCacheManager(_StateIndexCacheManager):
        replay_layer_group_id = 1

        def __init__(self, state_indices, replay_indices):
            super().__init__(state_indices)
            self.replay_indices = replay_indices

        def get_replay_state_indices(self, request_ids):
            return self.replay_indices[: len(request_ids)]

    manager = PrivateReplayCacheManager([4, 1], [6, 0])
    metadata = metadata_cls(max_batch_size=2, chunk_size=8)
    metadata.prepare(_decode_attn_metadata(manager))
    address = metadata.replay_state_indices.data_ptr()
    assert address != metadata.state_indices.data_ptr()
    torch.cuda.synchronize()
    assert metadata.state_indices[:2].tolist() == [4, 1]
    assert metadata.replay_state_indices.tolist() == [6, 0]
    manager.replay_indices = [3, 5]
    metadata.prepare(_decode_attn_metadata(manager))
    torch.cuda.synchronize()
    assert metadata.replay_state_indices.data_ptr() == address
    assert metadata.replay_state_indices.tolist() == [3, 5]

    coupled = metadata_cls(max_batch_size=2, chunk_size=8)
    coupled.prepare(_decode_attn_metadata(_StateIndexCacheManager([4, 1])))
    assert coupled.replay_state_indices is coupled.state_indices


@skip_no_cuda
def test_generic_metadata_keeps_no_replay_slots_or_work_items():
    """The generic Mamba metadata prepares the state slots only, even for a manager with replay slots of its own;
    the replay slots and work items are the family metadata classes', as is the GDN state."""

    class PrivateReplayCacheManager(_StateIndexCacheManager):
        replay_layer_group_id = 1

        def get_replay_state_indices(self, request_ids):
            raise AssertionError("The generic metadata must not read replay slots")

        def get_replay_state_update_metadata(self):
            raise AssertionError("The generic metadata must not build replay work items")

    metadata = Mamba2Metadata(max_batch_size=2, chunk_size=8)
    metadata.prepare(_decode_attn_metadata(PrivateReplayCacheManager([4, 1])))
    torch.cuda.synchronize()
    assert metadata.state_indices[:2].tolist() == [4, 1]
    for name in (
        "replay_state_indices",
        "replay_work_items",
        "replay_n_writes",
        "replay_num_decodes",
        "_replay_slots",
        "_prepare_replay_work_items",
        "gdn_iteration_context",
        "prefill_needs_state_reset",
        "state_reset_done",
        "state_indices_decode",
        "inforward_split",
        "inforward_split_for_warmup",
        "_prepare_inforward_split",
    ):
        assert not hasattr(metadata, name), name
    assert issubclass(ReplayMamba2Metadata, Mamba2Metadata)
    assert issubclass(GDNMambaMetadata, Mamba2Metadata)


def _torch_reference_work_items(
    state_indices, prev_num_accepted_tokens, cache_buf_idx, replay_indices=None
):
    """Run the production ATen path into fresh buffers.

    The Triton kernel's contract is that it reproduces this path exactly, so
    this path -- not a third hand-written copy -- is what it is compared to.
    """
    num_decodes = state_indices.numel()
    work_items = torch.zeros(num_decodes, REPLAY_WORK_ITEM_WIDTH, dtype=torch.int32, device="cuda")
    n_writes = torch.zeros(1, dtype=torch.int32, device="cuda")
    _build_replay_work_items_torch(
        state_indices,
        prev_num_accepted_tokens,
        cache_buf_idx,
        work_items,
        n_writes,
        6,
        MIN_REPLAY_HISTORY_SIZE,
        replay_indices,
    )
    return work_items, n_writes


@skip_no_cuda
class TestCuSeqlensToChunkIndicesOffsets:
    """Tests for cu_seqlens_to_chunk_indices_offsets_triton function."""

    def test_new_batches_reuse_the_compiled_kernel(self):
        """Sequence and chunk counts that are and are not multiples of 16."""
        kernel = mamba2_metadata._cu_seqlens_triton_kernel

        def chunk(seq_lens):
            cu_seqlens = torch.tensor([0] + seq_lens, device="cuda").cumsum(0).int()
            cu_seqlens_to_chunk_indices_offsets_triton(cu_seqlens, chunk_size=8)

        batches = ([64, 64], [3] * 16, [5] * 17, [8, 8, 1])
        chunk(batches[0])
        compiled = triton_num_compiled(kernel)
        for seq_lens in batches[1:]:
            chunk(seq_lens)
        assert triton_num_compiled(kernel) == compiled

    def test_empty_sequence(self):
        """Test with empty cu_seqlens (no sequences)."""
        cu_seqlens = torch.tensor([0], dtype=torch.int, device="cuda")
        chunk_size = 8

        indices_triton, offsets_triton = cu_seqlens_to_chunk_indices_offsets_triton(
            cu_seqlens, chunk_size
        )

        assert indices_triton.numel() == 0
        assert offsets_triton.numel() == 0

    def test_single_sequence_aligned(self):
        """Test with a single sequence that aligns with chunk size."""
        cu_seqlens = torch.tensor([0, 16], dtype=torch.int, device="cuda")
        chunk_size = 8

        indices_ref, offsets_ref = cu_seqlens_to_chunk_indices_offsets(cu_seqlens, chunk_size)
        indices_triton, offsets_triton = cu_seqlens_to_chunk_indices_offsets_triton(
            cu_seqlens, chunk_size
        )

        torch.testing.assert_close(indices_triton, indices_ref)
        torch.testing.assert_close(offsets_triton, offsets_ref)


@skip_no_cuda
class TestMamba2Metadata:
    def test_prepare_handles_tensor_cached_tokens(self):
        metadata = Mamba2Metadata(max_batch_size=4, chunk_size=8)
        seq_lens = torch.tensor([4, 3], dtype=torch.int)
        attn_metadata = SimpleNamespace(
            seq_lens=seq_lens,
            seq_lens_cuda=seq_lens.cuda(),
            num_contexts=2,
            num_ctx_tokens=7,
            kv_cache_manager=None,
            request_ids=None,
            kv_cache_params=SimpleNamespace(
                num_cached_tokens_per_seq=torch.tensor([0, 5], dtype=torch.int),
            ),
        )

        metadata.prepare(attn_metadata)

        assert metadata.has_initial_states_cpu.is_pinned()
        torch.testing.assert_close(metadata.has_initial_states_cpu[:2], torch.tensor([False, True]))
        torch.testing.assert_close(
            metadata.has_initial_states[:2].cpu(), torch.tensor([False, True])
        )
        assert metadata.use_initial_states is True
        assert metadata.chunk_indices is not None
        assert metadata.chunk_offsets is not None

    def test_prepare_skips_an_unchanged_state_index_upload(self, monkeypatch):
        """A decode step whose state indices (a list from the cache manager) did not change enqueues no upload: the
        device buffer keeps values the host never sent. A changed step uploads again."""
        # The test writes the buffer behind prepare() to see the skip, which the check of skipped copies reports.
        monkeypatch.setattr(device_copy, "CHECK_MODE", False)
        manager = _StateIndexCacheManager([3, 1])
        metadata = Mamba2Metadata(max_batch_size=2, chunk_size=8)
        attn_metadata = _decode_attn_metadata(manager)

        metadata.prepare(attn_metadata)
        torch.cuda.synchronize()
        assert metadata.state_indices[:2].tolist() == [3, 1]

        metadata.state_indices.fill_(-1)
        metadata.prepare(attn_metadata)
        torch.cuda.synchronize()
        assert metadata.state_indices[:2].tolist() == [-1, -1]

        manager.state_indices = [3, 2]
        metadata.prepare(attn_metadata)
        torch.cuda.synchronize()
        assert metadata.state_indices[:2].tolist() == [3, 2]

    def test_prepare_uploads_state_indices_from_a_list_or_a_cpu_tensor(self):
        """State indices that come as a list, then a CPU tensor, then the first list again all reach the device: the
        tensor step's upload updates the record of what the device holds, so the last step is not taken as
        unchanged."""
        manager = _StateIndexCacheManager([3, 1])
        metadata = Mamba2Metadata(max_batch_size=2, chunk_size=8)
        attn_metadata = _decode_attn_metadata(manager)

        for state_indices, expected in (
            ([3, 1], [3, 1]),
            (torch.tensor([5, 6], dtype=torch.int32), [5, 6]),
            ([3, 1], [3, 1]),
        ):
            manager.state_indices = state_indices
            metadata.prepare(attn_metadata)
            torch.cuda.synchronize()
            assert metadata.state_indices[:2].tolist() == expected

    def test_check_of_skipped_copies_reports_a_write_behind_prepare(self, monkeypatch):
        """With the check of skipped copies on (TLLM_DEBUG_MODE=1, or the unit-test fixture), a state index buffer
        that something other than prepare() wrote fails the next prepare() whose indices did not change."""
        monkeypatch.setattr(device_copy, "CHECK_MODE", True)
        manager = _StateIndexCacheManager([3, 1])
        metadata = Mamba2Metadata(max_batch_size=2, chunk_size=8)
        attn_metadata = _decode_attn_metadata(manager)

        metadata.prepare(attn_metadata)
        metadata.prepare(attn_metadata)
        metadata.state_indices[:2].copy_(torch.tensor([5, 6], dtype=torch.int32))
        with pytest.raises(
            RuntimeError,
            match=r"RECURRENT_METADATA_INDICES.*unchanged=True.*Held \[5, 6\], expected \[3, 1\]",
        ):
            metadata.prepare(attn_metadata)

    def test_prepare_alias_keeps_one_owner_across_manager_and_metadata_writes(self, monkeypatch):
        class CacheManager:
            def __init__(self):
                self._state_indices_buffer = DeviceCopyBuffer(
                    torch.zeros(2, dtype=torch.int32, device="cuda"),
                    site=CopySite.RECURRENT_STATE_INDICES,
                )
                self.alias = True
                self.values = [9, 2]

            def get_state_indices(self, request_ids, is_padding):
                if self.alias:
                    return self._state_indices_buffer.tensor
                return self.values

        manager = CacheManager()
        metadata = Mamba2Metadata(max_batch_size=2, chunk_size=8)
        attn_metadata = _decode_attn_metadata(manager)
        address = manager._state_indices_buffer.tensor.data_ptr()
        writes = []
        original = torch.Tensor.copy_

        def counted(dst, src, *args, **kwargs):
            if dst.is_cuda and dst.data_ptr() == address:
                writes.append(src.tolist())
            return original(dst, src, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "copy_", counted)
        manager._state_indices_buffer.update(torch.tensor([1, 2], dtype=torch.int32))
        metadata.prepare(attn_metadata)
        torch.cuda.synchronize()
        assert metadata.state_indices.tolist() == [1, 2]
        manager.alias = False
        metadata.prepare(attn_metadata)
        torch.cuda.synchronize()
        assert manager._state_indices_buffer.tensor.tolist() == [9, 2]
        manager._state_indices_buffer.update(torch.tensor([1, 2], dtype=torch.int32))
        manager.alias = True
        metadata.prepare(attn_metadata)
        manager._state_indices_buffer.update(torch.tensor([1, 2], dtype=torch.int32))
        metadata.prepare(attn_metadata)
        torch.cuda.synchronize()
        assert metadata.state_indices.tolist() == [1, 2]
        assert manager._state_indices_buffer.tensor.tolist() == [1, 2]
        assert metadata.state_indices.data_ptr() == address
        assert writes == [[1, 2], [9, 2], [1, 2]]

    @pytest.mark.parametrize("metadata_cls", [ReplayMamba2Metadata, GDNMambaMetadata])
    def test_prepare_replay_work_items_write_first(self, metadata_cls):
        class ReplayCacheManager:
            mamba2_verify_mode = Mamba2VerifyMode.REPLAY
            gdn_verify_mode = GDNVerifyMode.CACHED_REPLAY
            supports_dynamic_draft_len = False
            use_gdn_cached_replay_all_layer_commit = False

            def __init__(self):
                self.state_indices = [0, 3, 1, 4, 2]
                self.prev_num_accepted_tokens = torch.tensor(
                    [0, 4, 10, 11, 20], dtype=torch.int32, device="cuda"
                )
                self.cache_buf_idx = torch.tensor([0, 1, 0, 1, 0], dtype=torch.int32, device="cuda")

            def get_state_indices(self, request_ids, is_padding):
                return self.state_indices[: len(request_ids)]

            def get_replay_state_update_metadata(self):
                return ReplayStateUpdateMetadata(
                    prev_num_accepted_tokens=self.prev_num_accepted_tokens,
                    cache_buf_idx=self.cache_buf_idx,
                    replay_step_width=6,
                    replay_history_size=MIN_REPLAY_HISTORY_SIZE,
                )

        metadata = metadata_cls(max_batch_size=5, chunk_size=8)
        seq_lens = torch.tensor([2, 6, 6, 6, 6], dtype=torch.int)
        attn_metadata = SimpleNamespace(
            seq_lens=seq_lens,
            seq_lens_cuda=seq_lens.cuda(),
            num_contexts=1,
            num_ctx_tokens=2,
            num_tokens=int(seq_lens.sum()),
            kv_cache_manager=ReplayCacheManager(),
            request_ids=[10, 11, 12, 13, 14],
            kv_cache_params=SimpleNamespace(
                num_cached_tokens_per_seq=torch.tensor([0], dtype=torch.int),
            ),
        )

        metadata.prepare(attn_metadata)

        # Without separate replay slots, the replay slot is the state slot.
        expected = torch.tensor(
            [
                [0, 3, 11, 1, 3],
                [2, 4, 20, 0, 4],
                [1, 1, 4, 1, 1],
                [3, 2, 10, 0, 2],
            ],
            dtype=torch.int32,
            device="cuda",
        )
        actual = metadata.replay_work_items[:4]
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            metadata.replay_n_writes.cpu(), torch.tensor([2], dtype=torch.int32)
        )
        assert actual[0, REPLAY_WORK_POSITION_IN_DECODE_BATCH] == 0
        assert actual[0, REPLAY_WORK_CACHE_SLOT] == 3
        assert actual[0, REPLAY_WORK_PNAT] == 11
        assert actual[0, REPLAY_WORK_CACHE_BUF_IDX] == 1
        assert actual[0, REPLAY_WORK_REPLAY_SLOT] == 3

    @pytest.mark.parametrize(
        "num_decodes",
        [
            1,
            8,
            16,
            17,
            40,
            255,
            256,
            _FUSED_GDN_REPLAY_WORK_ITEMS_MAX_BATCH_SIZE - 1,
            _FUSED_GDN_REPLAY_WORK_ITEMS_MAX_BATCH_SIZE,
        ],
    )
    def test_replay_work_items_triton_matches_torch(self, num_decodes):
        """The two builders must agree everywhere the dispatch may pick either.

        num_decodes 17 and 255 are not powers of two, so the kernel runs with
        masked-off lanes -- those must contribute nothing to the write-first
        prefix sum.
        """
        num_slots = num_decodes + 7
        prev_num_accepted_tokens = torch.arange(num_slots, dtype=torch.int32, device="cuda") % 21
        cache_buf_idx = torch.arange(num_slots, dtype=torch.int32, device="cuda") % 2
        state_indices = torch.randperm(num_slots, device="cuda")[:num_decodes].to(torch.int32)

        triton_items = torch.zeros(
            num_decodes, REPLAY_WORK_ITEM_WIDTH, dtype=torch.int32, device="cuda"
        )
        triton_n_writes = torch.zeros(1, dtype=torch.int32, device="cuda")
        _build_replay_work_items_triton(
            state_indices,
            prev_num_accepted_tokens,
            cache_buf_idx,
            triton_items,
            triton_n_writes,
            6,
            MIN_REPLAY_HISTORY_SIZE,
        )
        torch_items, torch_n_writes = _torch_reference_work_items(
            state_indices, prev_num_accepted_tokens, cache_buf_idx
        )

        torch.testing.assert_close(triton_items, torch_items)
        torch.testing.assert_close(triton_n_writes, torch_n_writes)

    @pytest.mark.parametrize(
        "private_replay", [False, True], ids=["shared-slots", "private-replay"]
    )
    def test_replay_work_items_triton_compiles_once(self, private_replay):
        """Every decode count and every decode-slice offset (the step's context requests come
        first) reuses one compiled kernel: a mixed step that reached a new specialization would
        compile it while serving.

        With private replay the replay slots are a slice of their own at the same offset, and the
        accepted counts and active buffers are strided columns of per-slot replay metadata rows,
        as a manager that keeps them in its KV cache pool hands them out."""
        num_slots = 300
        slots = torch.arange(num_slots, dtype=torch.int32, device="cuda")
        if private_replay:
            replay_meta = torch.zeros(num_slots, 4, dtype=torch.int32, device="cuda")
            replay_meta[:, 0] = slots % 21
            replay_meta[:, 1] = slots % 2
            prev_num_accepted_tokens, cache_buf_idx = replay_meta[:, 0], replay_meta[:, 1]
        else:
            prev_num_accepted_tokens, cache_buf_idx = slots % 21, slots % 2
        storage = torch.randperm(num_slots, device="cuda").to(torch.int32)
        replay_storage = (
            torch.randperm(num_slots, device="cuda").to(torch.int32) if private_replay else None
        )
        kernel = replay_metadata._prepare_gdn_replay_work_items_kernel
        compiled = []
        for num_contexts, num_decodes in ((0, 1), (0, 16), (1, 17), (2, 40), (3, 64), (5, 255)):
            state_indices = storage[num_contexts : num_contexts + num_decodes]
            replay_indices = (
                replay_storage[num_contexts : num_contexts + num_decodes]
                if private_replay
                else None
            )
            items = torch.zeros(
                num_decodes, REPLAY_WORK_ITEM_WIDTH, dtype=torch.int32, device="cuda"
            )
            n_writes = torch.zeros(1, dtype=torch.int32, device="cuda")
            _build_replay_work_items_triton(
                state_indices,
                prev_num_accepted_tokens,
                cache_buf_idx,
                items,
                n_writes,
                6,
                MIN_REPLAY_HISTORY_SIZE,
                replay_indices,
            )
            expected_items, expected_n_writes = _torch_reference_work_items(
                state_indices, prev_num_accepted_tokens, cache_buf_idx, replay_indices
            )
            torch.testing.assert_close(items, expected_items)
            torch.testing.assert_close(n_writes, expected_n_writes)
            compiled.append(len(kernel.device_caches[torch.cuda.current_device()][0]))
        assert len(set(compiled)) == 1, compiled

    def test_prepare_replay_work_items_uses_the_selected_builder(self):
        """The entry point must feed the builder the decode slice, not the whole batch."""
        num_contexts, num_decodes = 3, 40
        num_slots = num_contexts + num_decodes + 7
        prev_num_accepted_tokens = torch.arange(num_slots, dtype=torch.int32, device="cuda") % 21
        cache_buf_idx = torch.arange(num_slots, dtype=torch.int32, device="cuda") % 2
        state_indices = torch.randperm(num_slots, device="cuda")[: num_contexts + num_decodes].to(
            torch.int32
        )
        manager = _GdnReplayCacheManager(prev_num_accepted_tokens, cache_buf_idx)
        metadata = GDNMambaMetadata(max_batch_size=num_contexts + num_decodes, chunk_size=8)
        metadata.state_indices[: num_contexts + num_decodes].copy_(state_indices)

        metadata._prepare_replay_work_items(
            _gdn_replay_attn_metadata(manager, num_contexts + num_decodes, num_contexts)
        )
        expected_items, expected_n_writes = _torch_reference_work_items(
            state_indices[num_contexts:], prev_num_accepted_tokens, cache_buf_idx
        )

        torch.testing.assert_close(metadata.replay_work_items[:num_decodes], expected_items)
        torch.testing.assert_close(metadata.replay_n_writes, expected_n_writes)

    @pytest.mark.parametrize(
        ("num_decodes", "expect_fused"),
        [
            pytest.param(8, False, id="below-partition-min"),
            pytest.param(16, True, id="partition-min"),
            pytest.param(1024, True, id="fused-max"),
            pytest.param(1025, False, id="above-fused-max"),
        ],
    )
    def test_prepare_gdn_replay_work_items_dispatch_boundary(
        self, monkeypatch, num_decodes, expect_fused
    ):
        """Pin which batch sizes reach the single-launch kernel.

        The equivalence tests above pass on either side of this boundary, so
        without this the fused launch could silently stop being used.
        """
        num_slots = num_decodes + 7
        prev_num_accepted_tokens = torch.arange(num_slots, dtype=torch.int32, device="cuda") % 21
        cache_buf_idx = torch.arange(num_slots, dtype=torch.int32, device="cuda") % 2
        manager = _GdnReplayCacheManager(prev_num_accepted_tokens, cache_buf_idx)
        metadata = GDNMambaMetadata(max_batch_size=num_decodes, chunk_size=8)
        metadata.state_indices.copy_(torch.arange(num_decodes, dtype=torch.int32, device="cuda"))

        launches = []
        original_kernel = replay_metadata._prepare_gdn_replay_work_items_kernel

        class _CountingKernel:
            def __getitem__(self, grid):
                launches.append(grid)
                return original_kernel[grid]

        monkeypatch.setattr(
            replay_metadata, "_prepare_gdn_replay_work_items_kernel", _CountingKernel()
        )

        metadata._prepare_replay_work_items(_gdn_replay_attn_metadata(manager, num_decodes, 0))

        assert bool(launches) is expect_fused

    @pytest.mark.parametrize(
        ("num_decodes", "strided", "expect_fused"),
        [
            pytest.param(1, None, True, id="single"),
            pytest.param(8, None, True, id="small"),
            pytest.param(1024, None, True, id="fused-max"),
            pytest.param(1025, None, False, id="above-fused-max"),
            pytest.param(8, "prev_num_accepted_tokens", True, id="strided-accepted-counts"),
            pytest.param(8, "cache_buf_idx", True, id="strided-buffer-index"),
            pytest.param(1025, "cache_buf_idx", False, id="strided-above-fused-max"),
        ],
    )
    def test_prepare_replay_work_items_without_all_layer_commit_dispatch(
        self, monkeypatch, num_decodes, strided, expect_fused
    ):
        """Without the all-layer commit every batch up to the fused maximum builds in one launch,
        also from a strided accepted-count or buffer-index tensor (the kernel reads both through
        their strides, as a manager that keeps them in its KV cache pool hands them out); larger
        batches take the ATen path. Either way the work items are the ATen builder's."""
        num_slots = num_decodes + 7
        slots = torch.arange(2 * num_slots, dtype=torch.int32, device="cuda")
        bookkeeping = {"prev_num_accepted_tokens": slots % 21, "cache_buf_idx": slots % 2}
        # The strided one holds every other element: as many slots, not contiguous.
        prev_num_accepted_tokens, cache_buf_idx = (
            values[::2] if name == strided else values[:num_slots]
            for name, values in bookkeeping.items()
        )
        manager = _GdnReplayCacheManager(prev_num_accepted_tokens, cache_buf_idx)
        manager.use_gdn_cached_replay_all_layer_commit = False
        metadata = GDNMambaMetadata(max_batch_size=num_decodes, chunk_size=8)
        state_indices = torch.randperm(num_slots, device="cuda")[:num_decodes].to(torch.int32)
        metadata.state_indices.copy_(state_indices)

        launches = []
        original_kernel = replay_metadata._prepare_gdn_replay_work_items_kernel

        class _CountingKernel:
            def __getitem__(self, grid):
                launches.append(grid)
                return original_kernel[grid]

        monkeypatch.setattr(
            replay_metadata, "_prepare_gdn_replay_work_items_kernel", _CountingKernel()
        )

        metadata._prepare_replay_work_items(_gdn_replay_attn_metadata(manager, num_decodes, 0))

        assert bool(launches) is expect_fused
        expected_items, expected_n_writes = _torch_reference_work_items(
            state_indices, prev_num_accepted_tokens, cache_buf_idx
        )
        torch.testing.assert_close(metadata.replay_work_items[:num_decodes], expected_items)
        torch.testing.assert_close(metadata.replay_n_writes, expected_n_writes)

    @pytest.mark.parametrize("num_decodes", [40, _FUSED_GDN_REPLAY_WORK_ITEMS_MAX_BATCH_SIZE])
    @pytest.mark.parametrize("all_layer_commit", [False, True])
    def test_prepare_replay_work_items_private_replay_matches_coupled(
        self, monkeypatch, all_layer_commit, num_decodes
    ):
        """Private replay keeps the accepted counts and active buffers in strided per-slot
        metadata rows at replay slots of its own; the decode slice of those slots starts after
        the step's context requests. Every batch up to the fused maximum still builds in one
        launch, and the work items are the coupled layout's (bookkeeping at the state slots) with
        the replay slot column filled from the replay slots."""
        num_contexts = 3
        batch_size = num_contexts + num_decodes
        num_slots = batch_size + 7
        state_indices = torch.randperm(num_slots, device="cuda")[:batch_size].to(torch.int32)
        replay_indices = torch.randperm(num_slots, device="cuda")[:batch_size].to(torch.int32)
        decode_states = state_indices[num_contexts:].long()
        decode_replays = replay_indices[num_contexts:].long()
        pnat = torch.randint(0, 21, (num_decodes,), dtype=torch.int32, device="cuda")
        active_buffer = torch.randint(0, 2, (num_decodes,), dtype=torch.int32, device="cuda")

        coupled_pnat = torch.zeros(num_slots, dtype=torch.int32, device="cuda")
        coupled_buffer = torch.zeros_like(coupled_pnat)
        coupled_pnat[decode_states] = pnat
        coupled_buffer[decode_states] = active_buffer
        replay_meta = torch.full((num_slots, 4), -1, dtype=torch.int32, device="cuda")
        replay_meta[decode_replays, 0] = pnat
        replay_meta[decode_replays, 1] = active_buffer

        def build(prev_num_accepted_tokens, cache_buf_idx, private_slots):
            manager = _GdnReplayCacheManager(prev_num_accepted_tokens, cache_buf_idx)
            manager.use_gdn_cached_replay_all_layer_commit = all_layer_commit
            metadata = GDNMambaMetadata(max_batch_size=batch_size, chunk_size=8)
            metadata.state_indices[:batch_size].copy_(state_indices)
            if private_slots is not None:
                metadata._replay_slots.indices[:batch_size].copy_(private_slots)
                metadata.replay_state_indices = metadata._replay_slots.indices
            metadata._prepare_replay_work_items(
                _gdn_replay_attn_metadata(manager, batch_size, num_contexts)
            )
            return metadata.replay_work_items[
                :num_decodes
            ].clone(), metadata.replay_n_writes.clone()

        launches = []
        original_kernel = replay_metadata._prepare_gdn_replay_work_items_kernel

        class _CountingKernel:
            def __getitem__(self, grid):
                launches.append(grid)
                return original_kernel[grid]

        monkeypatch.setattr(
            replay_metadata, "_prepare_gdn_replay_work_items_kernel", _CountingKernel()
        )
        private_items, private_n_writes = build(
            replay_meta[:, 0], replay_meta[:, 1], replay_indices
        )
        assert len(launches) == 1
        coupled_items, coupled_n_writes = build(coupled_pnat, coupled_buffer, None)

        expected_items, expected_n_writes = _torch_reference_work_items(
            state_indices[num_contexts:],
            replay_meta[:, 0],
            replay_meta[:, 1],
            replay_indices[num_contexts:],
        )
        assert torch.equal(private_items, expected_items)
        assert torch.equal(private_n_writes, expected_n_writes)
        assert torch.equal(private_n_writes, coupled_n_writes)
        replay_column = REPLAY_WORK_REPLAY_SLOT
        assert torch.equal(private_items[:, :replay_column], coupled_items[:, :replay_column])
        # Each work item's replay slot is its request's replay slot, its cache slot its state slot.
        positions = private_items[:, REPLAY_WORK_POSITION_IN_DECODE_BATCH].long()
        assert torch.equal(
            private_items[:, replay_column], replay_indices[num_contexts:][positions]
        )
        assert torch.equal(
            coupled_items[:, replay_column], coupled_items[:, REPLAY_WORK_CACHE_SLOT]
        )

    def test_prepare_gdn_replay_work_items_cuda_graph_replay(self):
        num_decodes = 40
        num_slots = num_decodes + 7
        prev_num_accepted_tokens = torch.arange(num_slots, dtype=torch.int32, device="cuda") % 21
        cache_buf_idx = torch.arange(num_slots, dtype=torch.int32, device="cuda") % 2
        manager = _GdnReplayCacheManager(prev_num_accepted_tokens, cache_buf_idx)
        metadata = GDNMambaMetadata(max_batch_size=num_decodes, chunk_size=8)
        metadata.state_indices.copy_(torch.arange(num_decodes, dtype=torch.int32, device="cuda"))

        metadata._prepare_replay_work_items(_gdn_replay_attn_metadata(manager, num_decodes, 0))
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            metadata._prepare_replay_work_items(_gdn_replay_attn_metadata(manager, num_decodes, 0))

        updated_state_indices = torch.arange(
            num_slots - 1,
            num_slots - num_decodes - 1,
            -1,
            dtype=torch.int32,
            device="cuda",
        )
        metadata.state_indices.copy_(updated_state_indices)
        prev_num_accepted_tokens.copy_(
            (torch.arange(num_slots, dtype=torch.int32, device="cuda") * 7) % 21
        )
        cache_buf_idx.bitwise_xor_(1)
        graph.replay()
        torch.cuda.synchronize()

        expected_items, expected_n_writes = _torch_reference_work_items(
            updated_state_indices, prev_num_accepted_tokens, cache_buf_idx
        )
        torch.testing.assert_close(metadata.replay_work_items[:num_decodes], expected_items)
        torch.testing.assert_close(metadata.replay_n_writes, expected_n_writes)

    def test_prepare_replay_work_items_skips_flashinfer_ring_replay(self):
        """Ring replay folds in-kernel, so no work items are built at any batch size."""
        num_decodes = 40
        prev_num_accepted_tokens = torch.full((num_decodes,), 13, dtype=torch.int32, device="cuda")
        manager = _GdnReplayCacheManager(
            prev_num_accepted_tokens, torch.zeros_like(prev_num_accepted_tokens)
        )
        manager.use_gdn_cached_replay_all_layer_commit = False
        manager.gdn_verify_mode = GDNVerifyMode.FLASHINFER_RING_REPLAY
        metadata = GDNMambaMetadata(max_batch_size=num_decodes, chunk_size=8)
        metadata.state_indices.copy_(torch.arange(num_decodes, dtype=torch.int32, device="cuda"))
        metadata.replay_work_items.fill_(-7)
        metadata.replay_n_writes.fill_(-7)

        metadata._prepare_replay_work_items(_gdn_replay_attn_metadata(manager, num_decodes, 0))

        assert metadata.replay_num_decodes == num_decodes
        assert (metadata.replay_work_items == -7).all()
        assert (metadata.replay_n_writes == -7).all()

    def test_single_sequence_unaligned(self):
        """Test with a single sequence that doesn't align with chunk size."""
        cu_seqlens = torch.tensor([0, 10], dtype=torch.int, device="cuda")
        chunk_size = 8

        indices_ref, offsets_ref = cu_seqlens_to_chunk_indices_offsets(cu_seqlens, chunk_size)
        indices_triton, offsets_triton = cu_seqlens_to_chunk_indices_offsets_triton(
            cu_seqlens, chunk_size
        )

        torch.testing.assert_close(indices_triton, indices_ref)
        torch.testing.assert_close(offsets_triton, offsets_ref)

    def test_two_sequences_aligned(self):
        """Test with two sequences, both aligned with chunk boundaries."""
        cu_seqlens = torch.tensor([0, 8, 16], dtype=torch.int, device="cuda")
        chunk_size = 8

        indices_ref, offsets_ref = cu_seqlens_to_chunk_indices_offsets(cu_seqlens, chunk_size)
        indices_triton, offsets_triton = cu_seqlens_to_chunk_indices_offsets_triton(
            cu_seqlens, chunk_size
        )

        torch.testing.assert_close(indices_triton, indices_ref)
        torch.testing.assert_close(offsets_triton, offsets_ref)

    def test_two_sequences_misaligned(self):
        """Test with two sequences where second starts at misaligned position."""
        # Example from docstring: cu_seqlens = [0, 5, 10], chunk_size = 8
        # -> chunk_indices = [0, 0, 1], chunk_offsets = [0, 5, 0]
        cu_seqlens = torch.tensor([0, 5, 10], dtype=torch.int, device="cuda")
        chunk_size = 8

        indices_ref, offsets_ref = cu_seqlens_to_chunk_indices_offsets(cu_seqlens, chunk_size)
        indices_triton, offsets_triton = cu_seqlens_to_chunk_indices_offsets_triton(
            cu_seqlens, chunk_size
        )

        # Verify against expected values from docstring
        expected_indices = torch.tensor([0, 0, 1], dtype=torch.int, device="cuda")
        expected_offsets = torch.tensor([0, 5, 0], dtype=torch.int, device="cuda")

        torch.testing.assert_close(indices_ref, expected_indices)
        torch.testing.assert_close(offsets_ref, expected_offsets)

        torch.testing.assert_close(indices_triton, indices_ref)
        torch.testing.assert_close(offsets_triton, offsets_ref)

    @pytest.mark.parametrize("chunk_size", [8, 16, 32, 64, 128])
    def test_multiple_sequences_various_chunk_sizes(self, chunk_size):
        """Test with multiple sequences and various chunk sizes."""
        # Create sequences with varying lengths
        cu_seqlens = torch.tensor([0, 10, 25, 40, 60, 75], dtype=torch.int, device="cuda")

        indices_ref, offsets_ref = cu_seqlens_to_chunk_indices_offsets(cu_seqlens, chunk_size)
        indices_triton, offsets_triton = cu_seqlens_to_chunk_indices_offsets_triton(
            cu_seqlens, chunk_size
        )

        torch.testing.assert_close(indices_triton, indices_ref)
        torch.testing.assert_close(offsets_triton, offsets_ref)

    def test_all_sequences_within_one_chunk(self):
        """Test when all sequences fit within a single chunk."""
        cu_seqlens = torch.tensor([0, 2, 4, 6], dtype=torch.int, device="cuda")
        chunk_size = 64  # Large chunk size

        indices_ref, offsets_ref = cu_seqlens_to_chunk_indices_offsets(cu_seqlens, chunk_size)
        indices_triton, offsets_triton = cu_seqlens_to_chunk_indices_offsets_triton(
            cu_seqlens, chunk_size
        )

        torch.testing.assert_close(indices_triton, indices_ref)
        torch.testing.assert_close(offsets_triton, offsets_ref)
