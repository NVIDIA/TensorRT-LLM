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

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.speculative.interface import DraftRowPick
from tensorrt_llm._torch.speculative.mtp import MTPWorker

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def attn_metadata() -> SimpleNamespace:
    return SimpleNamespace(
        num_seqs=2,
        num_contexts=1,
        seq_lens_cuda=torch.tensor([4, 2]),
        kv_cache_manager=None,
        all_rank_num_tokens=None,
    )


def _run_mtp(
    attn_metadata: SimpleNamespace,
    spec_metadata: SimpleNamespace,
    layers: list[Mock],
    *,
    enable_attention_dp: bool,
) -> dict[str, torch.Tensor]:
    worker = object.__new__(MTPWorker)
    worker.mapping = SimpleNamespace(enable_attention_dp=enable_attention_dp, cp_size=1)
    worker._row_pick = DraftRowPick("test MTP layers")
    worker.guided_decoder = None
    worker.sa_enhancer = None
    worker.fused_draft_head = None
    worker.use_separate_draft_kv_cache = False
    worker._auxiliary_state_handlers = []

    original_counts = attn_metadata.all_rank_num_tokens

    def restore(metadata: SimpleNamespace) -> None:
        assert metadata.all_rank_num_tokens is original_counts

    # Isolate the draft loop from target verification and device-specific metadata setup.
    worker._restore_attn_metadata_from_spec_dec = Mock(side_effect=restore)
    worker.change_attn_metadata = Mock()
    worker.update_mtp_hidden_states = Mock()
    worker.sample_and_accept_draft_tokens = Mock(
        return_value=(torch.zeros(2, 3, dtype=torch.long), torch.ones(2, dtype=torch.long))
    )
    worker.prepare_drafter_inputs = Mock(
        return_value={
            "input_ids": torch.arange(6),
            "position_ids": torch.arange(6),
            "hidden_states": torch.zeros(6, 3),
            "attn_metadata": attn_metadata,
        }
    )
    worker.sample_draft_tokens = Mock(
        side_effect=lambda logits, spec_metadata, batch_size, draft_step: logits.argmax(dim=-1)
    )
    spec_metadata.runtime_draft_len = 2
    spec_metadata.batch_indices_cuda = torch.arange(2)
    return worker._forward_impl(
        input_ids=torch.arange(7),
        position_ids=torch.arange(7),
        hidden_states=torch.zeros(7, 3),
        logits=torch.zeros(7, 3),
        attn_metadata=attn_metadata,
        spec_metadata=spec_metadata,
        draft_model=SimpleNamespace(mtp_layers=layers, embed_tokens=None, lm_head=None),
    )


def _draft_logits(
    hidden_states: torch.Tensor, lm_head: object, attn_metadata: SimpleNamespace
) -> torch.Tensor:
    return hidden_states[attn_metadata.seq_lens_cuda.cumsum(dim=0) - 1]


def _adp_forward(
    *,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    hidden_states: torch.Tensor,
    embed_tokens: object,
    attn_metadata: SimpleNamespace,
    all_rank_num_tokens: list[int] | None = None,
    pick_rows: torch.Tensor | None = None,
) -> torch.Tensor:
    assert all_rank_num_tokens == [6, 4]
    assert attn_metadata.all_rank_num_tokens == [6, 4]
    assert hidden_states.shape[0] == 6
    assert pick_rows is None
    return hidden_states.clone()


def test_mtp_uses_draft_token_counts_in_both_attention_dp_layers(
    attn_metadata: SimpleNamespace,
) -> None:
    attn_metadata.all_rank_num_tokens = [7, 6]
    layers = [
        Mock(side_effect=_adp_forward, shared_head=_draft_logits, supports_pick_rows=True)
        for _ in range(2)
    ]

    output = _run_mtp(
        attn_metadata, SimpleNamespace(all_rank_num_tokens=[6, 4]), layers, enable_attention_dp=True
    )

    assert [layer.call_count for layer in layers] == [1, 1]
    assert output["next_draft_tokens"].shape == (2, 2)
    assert attn_metadata.all_rank_num_tokens == [7, 6]


def test_mtp_restores_target_token_counts_when_attention_dp_layer_raises(
    attn_metadata: SimpleNamespace,
) -> None:
    attn_metadata.all_rank_num_tokens = [7, 6]
    first_layer = Mock(side_effect=_adp_forward, shared_head=_draft_logits, supports_pick_rows=True)
    failing_layer = Mock(side_effect=RuntimeError("draft layer failed"), supports_pick_rows=True)

    with pytest.raises(RuntimeError, match="draft layer failed"):
        _run_mtp(
            attn_metadata,
            SimpleNamespace(all_rank_num_tokens=[6, 4]),
            [first_layer, failing_layer],
            enable_attention_dp=True,
        )

    assert failing_layer.call_args.kwargs["all_rank_num_tokens"] == [6, 4]
    assert attn_metadata.all_rank_num_tokens == [7, 6]


@pytest.mark.parametrize("has_counts_field", [False, True], ids=["missing", "none"])
def test_mtp_omits_token_count_kwarg_without_attention_dp(
    attn_metadata: SimpleNamespace, has_counts_field: bool
) -> None:
    def forward(
        *,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        embed_tokens: object,
        attn_metadata: SimpleNamespace,
    ) -> torch.Tensor:
        assert attn_metadata.all_rank_num_tokens is None
        return hidden_states.clone()

    layer = Mock(side_effect=forward, shared_head=_draft_logits, supports_pick_rows=False)
    spec_metadata = SimpleNamespace()
    if has_counts_field:
        spec_metadata.all_rank_num_tokens = None

    output = _run_mtp(attn_metadata, spec_metadata, [layer, layer], enable_attention_dp=False)

    assert layer.call_count == 2
    assert output["next_draft_tokens"].shape == (2, 2)
    assert attn_metadata.all_rank_num_tokens is None
