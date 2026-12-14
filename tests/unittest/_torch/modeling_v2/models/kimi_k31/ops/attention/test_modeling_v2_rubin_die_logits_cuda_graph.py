# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test of the die_logits decode graph variant (Rubin): both graphs of one batch size.

Each graph runs what a decode graph of the dep16 and tep8 targets runs for the indexer logits: the
step's schedule selection (``die_logits_schedule_of_step`` on graph metadata of value 0 or 1), the
plain schedule, and four PDL logits launches on alternating ticket slots. Before every replay the
lengths are rewritten in place and the value-1 metadata's homes are refreshed as its ``prepare``
does. The replayed die-aware schedule matches the build's reference on those homes; both graphs,
the eager die-aware step and the eager plain kernel give the same logits bit for bit; and the
ticket counters stay armed.
"""

import dataclasses
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.rubin_die_logits_schedule import (  # noqa: E501
    DIE_LOGITS_MIN_KEYS,
    DIE_LOGITS_VARIANT,
    die_logits_schedule_of_step,
    prepare_die_home,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.rubin_die_logits_schedule import (  # noqa: E501
    build_rubin_die_logits_schedule as build_schedule,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.rubin_fp8_paged_mqa_logits import (  # noqa: E501
    rubin_fp8_paged_mqa_logits as op,
)
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata

__extra_import_path__ = ["../../../..", ".", "../.."]
import _k31_dsa_inputs as inputs  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 107,
    reason="the die-aware logits need Rubin's two locality domains",
)

_NEXT_N = 4
_LAYERS = 4
_MAX_LEN = 196608
_LENS = [196000, 190000, 300, 192000, 185000, 194000, 188000, 191000]


class _Manager:
    """The KV cache manager's home of every request (``get_locality_domains``)."""

    def __init__(self, homes: list[int]) -> None:
        self.homes = homes

    def get_locality_domains(self, request_ids):
        return [self.homes[r] for r in request_ids]


def _metadata(manager, ctx_lens: torch.Tensor, variant: int | None) -> SimpleNamespace:
    """A decode step's metadata: of a CUDA graph serving ``variant``, or eager when None."""
    batch = ctx_lens.shape[0]
    return SimpleNamespace(
        is_cuda_graph=variant is not None,
        skip_indexer_for_gen_reqs=False,
        decode_graph_variant=lambda name: variant if name == DIE_LOGITS_VARIANT else None,
        kv_lens=ctx_lens.cpu(),
        get_indexer_kv_lens=lambda lens: lens,
        gen_indexer_kv_lens_cuda_runtime=ctx_lens,
        kv_cache_manager=manager,
        request_ids=list(range(batch)),
        num_contexts=0,
        num_seqs=batch,
        max_num_requests=batch,
        kv_lens_cuda=ctx_lens,
        die_home=None,
    )


def _out(rows: int) -> torch.Tensor:
    return torch.full((rows, _MAX_LEN), 12345.0, dtype=torch.float32, device="cuda")


def _causal(lens: torch.Tensor) -> torch.Tensor:
    ends = lens.long().repeat_interleave(_NEXT_N) - _NEXT_N + 1
    ends = ends + torch.arange(_NEXT_N, device=lens.device).repeat(lens.shape[0])
    return torch.arange(_MAX_LEN, device=lens.device)[None, :] < ends[:, None]


def test_die_logits_graph_variants_match_eager():
    gen = torch.Generator().manual_seed(17)
    batch, rows = len(_LENS), len(_LENS) * _NEXT_N
    lens = torch.tensor(_LENS, dtype=torch.int32)
    kv_cache, table = inputs.paged_cache(lens.tolist(), 64, "int", gen)
    q = inputs.queries(rows, "int", gen).view(
        batch, _NEXT_N, inputs.NUM_INDEX_HEADS, inputs.HEAD_DIM
    )
    w = inputs.weights(rows, "int", gen)
    ctx_lens = lens.cuda()
    manager = _Manager(torch.randint(0, 2, (batch,), generator=gen).tolist())
    pools = SimpleNamespace(num_domains=2, die_logits=None, gen_requests=batch)
    graph_md = {v: _metadata(manager, ctx_lens, v) for v in (0, 1)}
    outs = {v: [_out(rows) for _ in range(_LAYERS)] for v in (0, 1)}

    def step(md, out):
        die = die_logits_schedule_of_step(md, pools, 0, batch, _NEXT_N)
        sched = get_paged_mqa_logits_metadata(
            md.gen_indexer_kv_lens_cuda_runtime.view(-1, 1),
            inputs.SCHEDULE_BLOCK_KV,
            inputs.num_sms(),
        )
        for layer in range(_LAYERS):
            op(
                q, kv_cache, w, ctx_lens, table, sched, _MAX_LEN, True, out[layer],
                pdl=True, die_schedule=die, die_slot=layer & 1,
            )  # fmt: skip
        return die

    prepare_die_home(graph_md[1])
    graphs = {}
    for v in (0, 1):
        assert (step(graph_md[v], outs[v]) is None) == (v == 0)
        torch.cuda.synchronize()
        graphs[v] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[v]):
            step(graph_md[v], outs[v])

    for _ in range(3):
        new = [int(torch.randint(n * 7 // 8, n + 1, (1,), generator=gen)) for n in _LENS]
        assert sum(new) >= DIE_LOGITS_MIN_KEYS
        ctx_lens.copy_(torch.tensor(new, dtype=torch.int32))
        manager.homes = torch.randint(0, 2, (batch,), generator=gen).tolist()
        prepare_die_home(graph_md[1])
        for v in (0, 1):
            graphs[v].replay()
        replayed = dataclasses.replace(pools.die_logits, home=graph_md[1].die_home)
        ref = build_schedule.reference(ctx_lens, replayed)
        for d, sms in enumerate(replayed.die_sms):
            rows_d = [tuple(r) for r in replayed.schedule_meta[d, : sms + 1].tolist()]
            assert rows_d == ref["schedule_meta"][d], f"die {d}"
        eager_md = _metadata(manager, ctx_lens, None)
        eager_die = [_out(rows) for _ in range(_LAYERS)]
        assert step(eager_md, eager_die) is not None
        plain = op(
            q, kv_cache, w, ctx_lens, table,
            get_paged_mqa_logits_metadata(
                ctx_lens.view(-1, 1), inputs.SCHEDULE_BLOCK_KV, inputs.num_sms()
            ),
            _MAX_LEN, True, _out(rows),
        )  # fmt: skip
        torch.cuda.synchronize()
        assert graph_md[1].die_home[:batch].tolist() == manager.homes
        causal = _causal(ctx_lens)
        for layer in range(_LAYERS):
            for got in (outs[0][layer], outs[1][layer], eager_die[layer]):
                assert torch.equal(got[causal], plain[causal]), layer
    assert int(pools.die_logits.die_state[:, :3].abs().sum()) == 0, "ticket counters not rearmed"
