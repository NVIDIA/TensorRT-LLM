# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How often ``DecoderInputPreparer.preprocess_inputs`` refreshes the attention metadata of a
speculative decode step (``on_update_kv_lens``).

A Helix verify group rederives its KV lengths from the corrected positions at the end of the
method and refreshes the metadata there. With the DSpark glue fusion that last refresh is the
only one of the step; the refresh behind the overlap scheduler's KV-length correction, whose
result the last one replaces, is not run. Steps without a Helix verify group, and steps without
the glue fusion, refresh as before.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import inputs as decoder_inputs

NUM_GEN, TOKENS_PER_STEP = 2, 6
NUM_TOKENS = NUM_GEN * TOKENS_PER_STEP


class _Metadata:
    """Attention metadata of a pure-decode step that records its refreshes."""

    def __init__(self, helix_verify_group: bool):
        self.kv_cache_manager = object()
        self.num_seqs = self.num_generations = NUM_GEN
        self.num_contexts = self.num_ctx_tokens = self.num_chunked_ctx_requests = 0
        self.kv_lens_cuda = torch.tensor([100, 200], dtype=torch.int32)
        self.helix_position_offsets = torch.zeros(NUM_TOKENS, dtype=torch.int32)
        self._helix_spec_tokens_valid = helix_verify_group
        self.calls = []

    def on_update_kv_lens(self):
        self.calls.append("refresh")

    def recompute_helix_spec_buffers(self, num_tokens, tokens_per_step):
        assert (num_tokens, tokens_per_step) == (NUM_TOKENS, TOKENS_PER_STEP)
        self.calls.append("helix buffers")


def _preprocess(monkeypatch, *, helix, verify_group, glue_fusion, overlap=True):
    monkeypatch.setattr(
        decoder_inputs, "glue_fusion_enabled", lambda name: glue_fusion and name == "pre_meta"
    )
    metadata = _Metadata(verify_group)
    preparer = SimpleNamespace(
        _config=SimpleNamespace(disable_overlap_scheduler=not overlap),
        mapping=SimpleNamespace(has_cp_helix=lambda: helix),
        _buffers=SimpleNamespace(
            previous_pos_id_offsets_cuda=torch.full((NUM_TOKENS,), 3, dtype=torch.int32),
            previous_kv_lens_offsets_cuda=torch.tensor([3, 3], dtype=torch.int32),
        ),
        guided_decoder=None,
        get_runtime_tokens_per_gen_step=lambda draft_len: draft_len + 1,
    )
    inputs = {
        "attn_metadata": metadata,
        "input_ids": torch.zeros(NUM_TOKENS, dtype=torch.int64),
        "position_ids": torch.zeros(1, NUM_TOKENS, dtype=torch.int32),
    }
    decoder_inputs.DecoderInputPreparer.preprocess_inputs(
        preparer, inputs, enable_spec_decode=True, runtime_draft_len=TOKENS_PER_STEP - 1
    )
    if overlap:
        # The accepted-count corrections were applied, whichever refresh followed them.
        assert metadata.kv_lens_cuda.tolist() == [103, 203]
        assert bool((inputs["position_ids"] == 3).all())
        assert bool((metadata.helix_position_offsets == (3 if helix and verify_group else 0)).all())
    return metadata.calls


def test_helix_verify_group_refreshes_once_with_the_glue_fusion(monkeypatch):
    calls = _preprocess(monkeypatch, helix=True, verify_group=True, glue_fusion=True)
    # The one refresh follows the Helix buffers, which hold the lengths it reads.
    assert calls == ["helix buffers", "refresh"]


@pytest.mark.parametrize(
    "helix, verify_group, glue_fusion, overlap, expected",
    [
        # No glue fusion: the first refresh, the one behind the correction, and the Helix one.
        (True, True, False, True, ["refresh", "refresh", "helix buffers", "refresh"]),
        (False, False, False, True, ["refresh", "refresh"]),
        # Glue fusion without a Helix verify group: the refresh behind the correction only.
        (False, False, True, True, ["refresh"]),
        (True, False, True, True, ["refresh"]),
        # Without the overlap scheduler there is no correction: the first refresh stays.
        (True, True, True, False, ["refresh", "helix buffers", "refresh"]),
        (False, False, True, False, ["refresh"]),
    ],
)
def test_other_steps_refresh_as_before(
    monkeypatch, helix, verify_group, glue_fusion, overlap, expected
):
    calls = _preprocess(
        monkeypatch,
        helix=helix,
        verify_group=verify_group,
        glue_fusion=glue_fusion,
        overlap=overlap,
    )
    assert calls == expected
