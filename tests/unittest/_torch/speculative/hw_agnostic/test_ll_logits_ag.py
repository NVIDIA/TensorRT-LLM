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
"""Single-request TP16 vocabulary gathers and the identity verification-row path."""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch

from tensorrt_llm._torch.distributed import ll_exchange, mnnvl_memory
from tensorrt_llm._torch.models.modeling_speculative import SpecDecOneEngineForCausalLM
from tensorrt_llm._torch.modules import embedding
from tensorrt_llm._torch.modules.linear import TensorParallelMode
from tensorrt_llm._torch.speculative.ll_logits_ag import _LogitsGather
from tensorrt_llm.mapping import Mapping

SHARD = 16384


@pytest.mark.cpu_only
def test_logits_gather_keeps_rows_and_falls_back_without_reprojection(monkeypatch) -> None:
    exchange = Mock(spec=ll_exchange.TPGroupExchange)
    exchange.allgather.side_effect = lambda x: torch.cat([x + rank for rank in range(16)], dim=-1)
    gather = _LogitsGather(exchange, torch.device("cpu"))
    # The local projection returns strided FP32 logits. The draft may have a leading batch axis.
    local = torch.arange(SHARD * 9, dtype=torch.float32).view(SHARD, 9).t()
    head = SimpleNamespace(
        tp_mode=TensorParallelMode.COLUMN,
        gather_output=True,
        gather_output_sizes=None,
        logits_gather_op=gather,
        padding_size=0,
        mapping=Mapping(world_size=16, tp_size=16, gpus_per_node=4),
        local_logits=Mock(side_effect=lambda x: x),
        apply_linear=Mock(side_effect=lambda x, _: x),
        bias=None,
    )
    fallback = Mock(return_value=torch.empty(7, 16 * SHARD))
    monkeypatch.setattr(embedding, "allgather", fallback)
    for x in (local, local[1:].unsqueeze(0)):
        out = embedding.LMHead.forward(head, x)
        assert out.shape == (*x.shape[:-1], 16 * SHARD)
        assert torch.equal(out[..., -SHARD:], x + 15)
        assert torch.equal(out[..., :SHARD], x)
        assert exchange.allgather.call_args.args[0].is_contiguous()
    assert embedding.LMHead.forward(head, local, gather_output=False) is local
    fallback.assert_not_called()
    head.local_logits.reset_mock()
    shorter = local[:7]
    assert embedding.LMHead.forward(head, shorter) is fallback.return_value
    head.local_logits.assert_called_once_with(shorter)
    fallback.assert_called_once_with(shorter, head.mapping)
    assert gather(local.bfloat16()) is None
    assert gather(local[:, :-1]) is None
    assert gather(local.unsqueeze(0).expand(2, -1, -1)) is None
    assert exchange.allgather.call_count == 2


@pytest.mark.cpu_only
def test_logits_exchange_launch_shape(monkeypatch) -> None:
    exchange = ll_exchange.TPGroupExchange.__new__(ll_exchange.TPGroupExchange)
    exchange.group_size = 16
    exchange.num_channels = 1
    exchange.max_words = 9 * SHARD
    exchange.grank = 3
    exchange._num_sms = 148
    exchange._state = [object()]
    exchange._peers = [object()]
    exchange._channel_kind = {}
    exchange._pdl = True
    kernel = MagicMock()
    monkeypatch.setattr(ll_exchange, "_ll_group_kernel", kernel)
    for rows, blocks in ((9, 576), (8, 512)):
        exchange.allgather(torch.empty(rows, SHARD))
        kernel.__getitem__.assert_called_with((blocks,))
        args, kwargs = kernel.__getitem__.return_value.call_args
        assert args[4:] == (rows * SHARD, SHARD, 16 * SHARD, blocks, 3)
        assert (kwargs["G"], kwargs["BLOCK"], kwargs["num_warps"]) == (16, 256, 4)
        assert kwargs["WAIT"] and kwargs["launch_pdl"] and kwargs["TRIGGER"] == 0
    exchange._num_sms = 128
    exchange.allgather(torch.empty(9, SHARD))
    kernel.__getitem__.assert_called_with((512,))


@pytest.mark.cpu_only
def test_logits_exchange_agrees_on_partial_setup_failure(monkeypatch) -> None:
    from tensorrt_llm import _utils

    mapping = Mapping(world_size=16, tp_size=16, gpus_per_node=4)
    comm = Mock()
    comm.allgather.side_effect = [[True] * 16, [True] * 15 + [False]]
    monkeypatch.setattr(_utils, "mpi_disabled", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 3))
    monkeypatch.setattr(mnnvl_memory.TpMnnvlMemory, "get_comm", lambda _: comm)
    monkeypatch.setattr(mnnvl_memory.MnnvlMemory, "supports_mnnvl", lambda: True)
    storage = Mock()
    monkeypatch.setattr(ll_exchange._PeerBuffers, "create_mnnvl", storage)
    close = Mock()
    cls = ll_exchange.TPGroupExchange
    monkeypatch.setattr(cls, "__init__", lambda *args, **kwargs: None)
    monkeypatch.setattr(cls, "close", close)
    assert cls.create_tp16_allgather(mapping, 9 * SHARD) is None
    assert storage.call_args.args[1] == 2 * 16 * 9 * SHARD * 4
    close.assert_called_once()
    comm.allgather.side_effect = [[False] + [True] * 15]
    assert cls.create_tp16_allgather(mapping, 9 * SHARD) is None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert cls.create_tp16_allgather(mapping, 9 * SHARD) is None
    assert storage.call_count == 1


@pytest.mark.cpu_only
def test_identity_verify_rows_keeps_context_gather() -> None:
    rows = torch.arange(18).view(9, 2)
    meta = SimpleNamespace(skip_verify_row_gather=True, gather_ids=torch.arange(9))
    attn = SimpleNamespace(num_contexts=0)
    worker = SimpleNamespace(
        takes_vocab_sharded_target_logits=lambda *_: False,
        reads_lm_head_dtype_logits=False,
        target_logits=lambda x, *_: x,
    )
    model = SimpleNamespace(
        spec_worker=worker, lm_head=None, logits_processor=None, draft_model=None
    )
    verify = SpecDecOneEngineForCausalLM._verify_logits
    assert verify(model, rows, attn, meta)[0] is rows
    meta.gather_ids = torch.arange(8, -1, -1)
    attn.num_contexts = 1
    assert torch.equal(verify(model, rows, attn, meta)[0], rows.flip(0))
    attn.num_contexts = 0
    meta.gather_ids = meta.gather_ids[:3]
    assert torch.equal(verify(model, rows, attn, meta)[0], rows.flip(0)[:3])
