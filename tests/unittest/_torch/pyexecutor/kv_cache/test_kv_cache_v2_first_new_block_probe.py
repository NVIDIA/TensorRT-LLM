# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Unit tests for ``KVCacheManagerV2.probe_first_new_block_key``.

The probe feeds the scheduler's prefix-aware skip. Its one silent failure mode
is keying a *different* block than the request goes on to commit -- the skip
then simply never fires, with no error anywhere. These tests pin the two halves
of that contract:

* the probe marshals tokens and the reuse scope exactly like
  ``prepare_context_cache`` does, and
* it forwards the core probe result without a second tree lookup.

No GPU: the KV cache manager is stubbed down to the attributes both paths touch.
"""

from unittest.mock import Mock, patch

import numpy as np
import pytest

from tensorrt_llm._torch.models.modeling_gemma4mm import Gemma4InputProcessor
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm.inputs.registry import maybe_compute_mm_embed_cumsum

pytestmark = pytest.mark.cpu_only

TOKENS_PER_BLOCK = 4


def make_stub_manager(
    tokens_per_block: int = TOKENS_PER_BLOCK,
    enable_block_reuse: bool = True,
    reuse_match_backoff: int = 0,
) -> KVCacheManagerV2:
    """A KVCacheManagerV2 reduced to what the two token paths need."""
    mgr = object.__new__(KVCacheManagerV2)
    mgr.tokens_per_block = tokens_per_block
    mgr.enable_block_reuse = enable_block_reuse
    mgr._swa_endpoint_rewind = 0
    # Read by _context_reuse_tokens, which both paths marshal through. Non-zero
    # for a one-model draft, which reads D prompt tokens past the target's end.
    mgr.reuse_match_backoff = reuse_match_backoff
    mgr.vocab_size = 32000
    mgr.event_manager = None
    mgr.conversation_manager = None
    mgr.kv_connector_manager = None
    mgr.kv_cache_map = {}
    mgr.index_mapper = Mock()
    mgr.index_mapper.num_free_slots.return_value = 1
    mgr.index_mapper.add_new_sequence.return_value = 0
    mgr.max_beam_width = 1
    mgr.num_pools = 0  # no pool buffers wired in this stub
    mgr._has_cp_helix = False
    # _create_kv_cache consults these before it reaches impl.create_kv_cache;
    # per-request stats are opt-in and off in this stub's manager.
    mgr.is_draft = False
    mgr.enable_stats = False
    mgr.is_estimating_kv_cache = False
    mgr._request_stats_enabled_ids = set()
    mgr._allocation_stream = None
    mgr._on_allocation_stream = set()
    mgr._allocation_ready = {}
    mgr._stream = Mock()
    mgr.impl = Mock()
    mgr.impl.probe_first_new_block_key.return_value = b"probed-block-key"
    mgr.impl.create_kv_cache.return_value = Mock(num_committed_tokens=0, beam_width=1)
    # Resume touches real CUDA state; the token marshalling is already done.
    mgr._resume_and_restore = lambda req_id, kv_cache: True
    return mgr


class StubRequest:
    """The request fields the two token paths read, and nothing else.

    Deliberately not a ``Mock``: an attribute the stub forgets must raise here
    rather than autocreate a truthy stand-in that silently steers the code
    under test down a branch the stub does not model.
    """

    def __init__(
        self,
        tokens,
        request_id=0,
        lora_task_id=None,
        cache_salt=None,
        return_perf_metrics=False,
    ):
        self._tokens = list(tokens)
        self.py_request_id = request_id
        self.is_first_context_chunk = True
        self.is_disagg_generation_init_state = False
        self.is_context_only_request = False
        self.is_dummy = False
        self.lora_task_id = lora_task_id
        self.cache_salt = cache_salt
        self.kv_cache_retention_config = None
        # LlmRequest's own default; a truthy value here turns on the
        # per-request stats branch of _create_kv_cache.
        self.return_perf_metrics = return_perf_metrics
        self.prompt_len = len(self._tokens)
        self.total_input_len_cp = len(self._tokens)
        self.context_current_position = 0
        self.multimodal_hashes = None
        self.multimodal_uuids = None
        self.multimodal_positions = None
        self.multimodal_lengths = None
        self.multimodal_item_run_cu_offsets = None
        self.multimodal_run_positions = None
        self.multimodal_run_lengths = None
        self.py_mm_run_metadata = None

    def get_tokens(self, beam=0):
        return list(self._tokens)

    # The C++ binding returns a zero-copy int32 numpy view, not a list. The two
    # carry the same ids but not the same semantics: an array of more than one
    # element has no truth value, so a boolean test on the marshalled tokens
    # raises here and passes silently on the list.
    def get_tokens_view(self, beam=0):
        return np.asarray(self._tokens, dtype=np.int32)

    def set_prepopulated_prompt_len(self, num_tokens, tokens_per_block):
        pass


def make_request(tokens, request_id=0, lora_task_id=None, cache_salt=None, **kwargs):
    return StubRequest(tokens, request_id, lora_task_id, cache_salt, **kwargs)


def prepared_tokens_and_scope(mgr, req):
    """Tokens and reuse scope that ``prepare_context_cache`` hands to the impl."""
    mgr.impl.create_kv_cache.reset_mock()
    # A settled claim short-circuits the match, so drop any cache a previous
    # call in the same test left behind.
    mgr.kv_cache_map.pop(req.py_request_id, None)
    mgr.prepare_context_cache(req)
    args, _ = mgr.impl.create_kv_cache.call_args
    scope, tokens = args[0], args[1]
    return list(tokens), scope


def probed_tokens_and_scope(mgr, req):
    """Tokens and reuse scope that the probe hands to the impl."""
    mgr.impl.probe_first_new_block_key.reset_mock()
    mgr.probe_first_new_block_key(req)
    mgr.impl.probe_first_new_block_key.assert_called_once()
    mgr.impl.probe_reuse.assert_not_called()
    args, _ = mgr.impl.probe_first_new_block_key.call_args
    scope, tokens = args[0], args[1]
    return list(tokens), scope


def test_gemma4_vision_rematches_a_prefix_inside_an_image() -> None:
    # The 26B/31B processor marks image tokens for bidirectional attention.
    with patch("transformers.AutoProcessor.from_pretrained"):
        processor = Gemma4InputProcessor(
            "gemma4", Mock(text_config=Mock(use_bidirectional_attention="vision")), Mock()
        )
    req = make_request(range(32))
    req.py_multimodal_data = {
        "multimodal_embed_mask_cumsum": np.cumsum([0] * 4 + [1] * 20 + [0] * 8)
    }
    maybe_compute_mm_embed_cumsum(
        req.get_tokens(), {"multimodal_data": req.py_multimodal_data}, processor
    )
    mgr = make_stub_manager()
    mgr._early_freed_index_requests = set()
    with patch.object(mgr.impl, "create_kv_cache") as create:
        create.side_effect = lambda scope, tokens, **kwargs: Mock(
            num_committed_tokens=min(8, len(tokens)), beam_width=1
        )
        assert mgr.prepare_context_cache(req) == 4
        assert [len(call.args[1]) for call in create.call_args_list] == [31, 4]


def test_image_prefix_rematch_preserves_mixed_precision_backoff() -> None:
    req = make_request(range(1281))
    req.py_multimodal_data = {
        "mm_bidirectional_blocks": True,
        "multimodal_embed_mask_cumsum": np.cumsum([0] * 1024 + [1] * 256 + [0]),
    }
    mgr = make_stub_manager(tokens_per_block=128)
    mgr.mixed_precision_reuse = "recompute"
    mgr.last_n = 512
    mgr._mixed_precision_low_prefix_len = {}
    mgr._early_freed_index_requests = set()
    mgr._resume_and_restore = Mock(return_value=True)
    with (
        patch.object(KVCacheManagerV2, "_mixed_precision_high_groups", [0]),
        patch.object(mgr.impl, "create_kv_cache") as create,
    ):
        # The first hit has its window, but the image-start match does not.
        create.side_effect = [
            Mock(
                num_committed_tokens=depth,
                beam_width=1,
                is_active=False,
                reuse_status=[Mock(group_id=0, complete=complete)],
            )
            for depth, complete in [(1152, True), (1024, False), (512, False)]
        ]
        assert mgr.prepare_context_cache(req) == 512
        assert [len(call.args[1]) for call in create.call_args_list] == [1280, 1024, 512]


class TestTokenParity:
    """The probe must key the same block the request will commit."""

    @pytest.mark.parametrize("return_perf_metrics", [False, True])
    @pytest.mark.parametrize("reuse_match_backoff", [0, 2])
    def test_tokens_match_prepare_context(self, return_perf_metrics, reuse_match_backoff):
        # Both settings of return_perf_metrics, because it selects which manager
        # attributes _create_kv_cache reads on the way to the impl. Both settings
        # of the backoff, because it is the one input that lengthens the match
        # evidence: a probe that marshals tokens itself instead of going through
        # _context_reuse_tokens agrees at 0 and diverges at 2.
        mgr = make_stub_manager(reuse_match_backoff=reuse_match_backoff)
        req = make_request(range(20), return_perf_metrics=return_perf_metrics)
        assert probed_tokens_and_scope(mgr, req)[0] == prepared_tokens_and_scope(mgr, req)[0]

    def test_last_token_is_excluded(self):
        """The match drops the final token (it cannot be recovered)."""
        mgr = make_stub_manager()
        tokens = list(range(20))
        req = make_request(tokens)
        assert probed_tokens_and_scope(mgr, req)[0] == tokens[:-1]

    def test_reuse_scope_matches_prepare_context(self):
        mgr = make_stub_manager()
        req = make_request(range(20), lora_task_id=7, cache_salt="tenant-a")
        _, probe_scope = probed_tokens_and_scope(mgr, req)
        _, create_scope = prepared_tokens_and_scope(mgr, req)
        # Iterate rather than read attributes: both the NamedTuple and the C++
        # binding are field-iterable (see reuse_scope_to_bytes), lora_id first.
        assert tuple(probe_scope) == tuple(create_scope)
        assert tuple(probe_scope)[0] == 7
        assert tuple(probe_scope)[1] == "tenant-a"

    def test_cache_salt_changes_the_scope(self) -> None:
        """Different reuse namespaces must not dedup against each other."""
        mgr = make_stub_manager()
        _, plain = probed_tokens_and_scope(mgr, make_request(range(20)))
        _, salted = probed_tokens_and_scope(mgr, make_request(range(20), cache_salt="tenant-a"))
        assert tuple(plain) != tuple(salted)

    def test_lora_id_changes_the_scope(self) -> None:
        mgr = make_stub_manager()
        _, base = probed_tokens_and_scope(mgr, make_request(range(20)))
        _, lora = probed_tokens_and_scope(mgr, make_request(range(20), lora_task_id=3))
        assert tuple(base) != tuple(lora)

    def test_request_changes_are_visible_to_next_probe(self) -> None:
        mgr = make_stub_manager()
        req = make_request(range(20))
        before, _ = probed_tokens_and_scope(mgr, req)
        req._tokens[0] = 999
        after, _ = probed_tokens_and_scope(mgr, req)
        assert after == [999] + before[1:]

    @pytest.mark.parametrize("key", [None, bytes(range(32))])
    def test_core_result_is_returned_without_a_second_lookup(self, key: bytes | None) -> None:
        mgr = make_stub_manager()
        mgr.impl.probe_first_new_block_key.return_value = key
        assert mgr.probe_first_new_block_key(make_request(range(20))) is key
        mgr.impl.probe_first_new_block_key.assert_called_once()
        mgr.impl.probe_reuse.assert_not_called()

    @pytest.mark.parametrize("uuid", [None, "probe-item"])
    def test_multimodal_tokens_match_prepare_context(self, uuid: str | None) -> None:
        """Probe and preparation preserve both digest identity and optional UUIDs."""
        mgr = make_stub_manager()
        req = make_request(range(20))
        req.multimodal_hashes = [[17] * 8]
        if uuid is not None:
            req.multimodal_uuids = [uuid]
        req.multimodal_positions = [3]
        req.multimodal_lengths = [2]
        probed, _ = probed_tokens_and_scope(mgr, req)
        prepared, _ = prepared_tokens_and_scope(mgr, req)
        assert probed == prepared
        if uuid is None:
            assert isinstance(probed[3], bytes) and len(probed[3]) == 32
        else:
            assert probed[3].digest == prepared[3].digest == (17).to_bytes(4, "big") * 8
            assert probed[3].uuid == prepared[3].uuid == uuid
        req.multimodal_hashes[0][0] = 19
        changed, _ = probed_tokens_and_scope(mgr, req)
        assert changed[3] != probed[3]
        assert changed[:3] + changed[4:] == probed[:3] + probed[4:]
        if uuid is not None:
            assert changed[3].uuid == uuid

    def test_augmentation_call_matches_prepare_context(self):
        """Multimodal requests key on content digests, so the probe has to use
        the same augmentation call -- same bounds, same request."""
        mgr = make_stub_manager()
        calls = []
        original = mgr._augment_tokens_for_block_reuse

        def recording(tokens, req, start=0, end=None):
            calls.append((list(tokens), id(req), start, end))
            return original(tokens, req, start, end)

        mgr._augment_tokens_for_block_reuse = recording
        req = make_request(range(20))
        mgr.prepare_context_cache(req)
        mgr.probe_first_new_block_key(req)
        assert len(calls) == 2
        assert calls[0] == calls[1]


class TestGuards:
    def test_none_without_block_reuse(self):
        mgr = make_stub_manager(enable_block_reuse=False)
        assert mgr.probe_first_new_block_key(make_request(range(20))) is None
        mgr.impl.probe_first_new_block_key.assert_not_called()
        mgr.impl.probe_reuse.assert_not_called()

    @pytest.mark.parametrize("num_tokens", [0, 1])
    def test_none_for_degenerate_prompts(self, num_tokens):
        mgr = make_stub_manager()
        assert mgr.probe_first_new_block_key(make_request(range(num_tokens))) is None
        mgr.impl.probe_first_new_block_key.assert_not_called()

    def test_none_when_prompt_shorter_than_one_block(self):
        mgr = make_stub_manager()
        mgr.impl.probe_first_new_block_key.return_value = None
        assert mgr.probe_first_new_block_key(make_request(range(TOKENS_PER_BLOCK))) is None
        mgr.impl.probe_first_new_block_key.assert_called_once()

    def test_probe_does_not_create_a_kv_cache(self):
        """Read-only: the probe must not touch the tree or take a slot."""
        mgr = make_stub_manager()
        mgr.probe_first_new_block_key(make_request(range(20)))
        mgr.impl.create_kv_cache.assert_not_called()
        mgr.index_mapper.add_new_sequence.assert_not_called()
        mgr.impl.probe_reuse.assert_not_called()
        assert mgr.kv_cache_map == {}


def test_marshalled_tokens_are_never_boolean_tested():
    """The probe must test the token sequence by length, not by truthiness.

    ``_context_reuse_tokens`` hands back the request's zero-copy int32 view when
    the C++ core is installed, and ``bool()`` on an array of more than one
    element raises. A truthiness guard therefore does not degrade to a missed
    deferral: it takes down the executor event loop on the first context request
    of every run, which is every run, since block reuse and prefix-aware
    scheduling are both on by default.
    """
    mgr = make_stub_manager()
    req = make_request(range(20))
    with pytest.raises(ValueError):
        bool(mgr._context_reuse_tokens(req))
    assert mgr.probe_first_new_block_key(req) is not None
