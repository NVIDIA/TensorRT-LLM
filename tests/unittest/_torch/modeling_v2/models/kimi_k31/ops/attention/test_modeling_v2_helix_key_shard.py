# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test of the general targets' key-sharded decode Top-K under Helix (``ops/attention/helix.py``) on one tray
of four GPUs.

Four MPI ranks of a Helix CP 4 group run decode steps as a Helix generation server does. Every rank rebuilds the
whole group's index keys, queries and weights from one seed, keeps the keys of its own pages (page ``g`` of a
request on rank ``g % 4``) in a paged index-key cache, decides the step as the Helix DSA metadata does and makes
the engine indexer's ``_fill_decode_topk`` call.
Its rows and kept counts must equal the merge entry's reference over every rank's exact local logits, bit for bit:
on a plain decode step and on verify windows, behind a context request's rows, with requests shorter than the
Top-K and requests some ranks hold no key of, and with short requests only (three of the four ranks then hold no
key at all). A second step runs through the same workspace.

MPI-spawning: under srun the pool hangs, so run it under ``mpirun -n 1`` without the Slurm/PMIx environment.
"""

from types import SimpleNamespace

import pytest
import torch

__extra_import_path__ = ["../.."]
from _k31_utils import (  # noqa: E402 — needs the path declared above
    on_ranks,
    pickle_by_value,
    run_per_rank,
)

pickle_by_value(__name__)

WORLD = 4
PAGE = 64
HEADS, DIM = 32, 128
TOP_K = 2048
#: Keys of each generation request over the whole group, the step's new tokens included: more than the Top-K;
#: fewer; two keys on rank 1 and none on ranks 2 and 3; one page (rank 0 only); barely more keys than a window
#: has rows.
_LENS = (9000, 300, 66, 40, 9)
#: Short requests only, each on one page: rank 0 holds every key, the other ranks none.
_SHORT_LENS = (40, 9, 30)
#: Rows of the context request ahead of the generation rows.
_CTX_ROWS = 3
#: The widest verify window of the server (1 + max draft), which sizes the workspace.
_MAX_NEXT_N = 8
pytestmark = on_ranks(WORLD, 103, 107, cutedsl=True)


def _group_step(lens: tuple, next_n: int, seed: int):
    """The step's inputs over the whole group: each generation request's keys ``[len, 128]`` and scales ``[len]``,
    and the generation rows' queries ``[rows, 32, 128]`` and weights ``[rows, 32]``. Small integers, power-of-two
    scales and weights in sixteenths: every logit is an exact fp32 value, and equal scores occur."""
    gen = torch.Generator().manual_seed(seed)
    keys = [torch.randint(-3, 4, (n, DIM), generator=gen).float() for n in lens]
    scales = [torch.pow(2.0, torch.randint(-6, 2, (n,), generator=gen).float()) for n in lens]
    rows = len(lens) * next_n
    q = torch.randint(-3, 4, (rows, HEADS, DIM), generator=gen).float()
    w = torch.randint(-3, 4, (rows, HEADS), generator=gen).float() / 16
    return keys, scales, q, w


def _owned(length: int, rank: int) -> torch.Tensor:
    """The positions, ascending, of the keys ``rank`` holds of a request of ``length`` keys."""
    pos = torch.arange(length)
    return pos[(pos // PAGE) % WORLD == rank]


def _paged_cache(keys, scales, gen: torch.Generator):
    """An index-key cache ``[pages, 64, 1, 132]`` holding each request's keys on random pages (random bytes
    elsewhere), and its ``[requests, pages]`` table."""
    pages = [-(-k.shape[0] // PAGE) for k in keys]
    total = sum(pages) + 4
    base = torch.randint(0, 256, (total, PAGE * (DIM + 4)), generator=gen).to(torch.uint8)
    perm = torch.randperm(total, generator=gen).tolist()
    table = torch.zeros(len(keys), max(max(pages), 1), dtype=torch.int32)
    used = 0
    for b, (k, s) in enumerate(zip(keys, scales)):
        for i in range(pages[b]):
            page = perm[used]
            used += 1
            table[b, i] = page
            chunk = slice(i * PAGE, min((i + 1) * PAGE, k.shape[0]))
            count = chunk.stop - chunk.start
            base[page, : count * DIM] = (
                k[chunk].to(torch.float8_e4m3fn).view(torch.uint8).reshape(-1)
            )
            base[page, PAGE * DIM : PAGE * DIM + 4 * count] = (
                s[chunk].contiguous().view(torch.uint8)
            )
    return base.cuda().view(total, PAGE, 1, DIM + 4), table.cuda()


def _rank_step(lens: tuple, next_n: int, seed: int) -> dict:
    """One rank's two steps of a cell; runs inside an MPI pool worker."""
    import tensorrt_llm
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import helix
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.rubin_dsa_key_shard import (
        rubin_dsa_key_shard_merge,
        rubin_dsa_key_shard_sync,
    )
    from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata
    from tensorrt_llm.mapping import Mapping

    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    mapping = Mapping(
        world_size=WORLD,
        rank=rank,
        tp_size=1,
        cp_size=WORLD,
        cp_config={"cp_type": "HELIX", "use_nccl_for_alltoall": False},
        gpus_per_node=WORLD,
    )
    num_gen, rows = len(lens), len(lens) * next_n
    indexer = SimpleNamespace(n_heads=HEADS, layer_idx=0)
    num_sms = torch.cuda.get_device_properties(rank).multi_processor_count
    fails = []
    for step in range(2):
        keys, scales, q, w = _group_step(lens, next_n, seed + step)
        # What each rank holds of each request, and how much of it each row sees.
        owned = [[_owned(n, r) for n in lens] for r in range(WORLD)]
        seen = [n - next_n + t + 1 for n in lens for t in range(next_n)]
        bounds = [
            torch.tensor(
                [int((owned[r][row // next_n] < seen[row]).sum()) for row in range(rows)],
                dtype=torch.int32,
            )
            for r in range(WORLD)
        ]
        # Every rank's exact local logits, for the merge reference.
        width = max(o.numel() for per_rank in owned for o in per_rank)
        local_logits = [torch.zeros(rows, width) for _ in range(WORLD)]
        for b in range(num_gen):
            k = (keys[b].double() * scales[b].double()[:, None]).cuda()
            req = slice(b * next_n, (b + 1) * next_n)
            score = torch.einsum("thd,jd->thj", q[req].double().cuda(), k).relu()
            exact = (score * w[req].double().cuda()[:, :, None]).sum(1).float().cpu()
            for r in range(WORLD):
                local_logits[r][req, : owned[r][b].numel()] = exact[:, owned[r][b]]
        want_rows, want_counts, _ = rubin_dsa_key_shard_merge.reference(
            local_logits, bounds, rank, TOP_K, None
        )

        # This rank's step: its own keys in a paged cache, behind a context request's rows.
        gen = torch.Generator().manual_seed(seed + 100 * rank + step)
        cache, table = _paged_cache(
            [keys[b][owned[rank][b]] for b in range(num_gen)],
            [scales[b][owned[rank][b]] for b in range(num_gen)],
            gen,
        )
        table = torch.cat([torch.zeros_like(table[:1]), table])
        local_lens = torch.tensor([o.numel() for o in owned[rank]], dtype=torch.int32).cuda()
        row_lens = torch.full((1 + rows,), -7, dtype=torch.int32, device="cuda")
        my_bounds = bounds[rank].cuda()
        metadata = SimpleNamespace(
            mapping=mapping,
            enable_helix=True,
            kv_cache_manager=SimpleNamespace(
                get_indexer_k_cache_buffers=lambda layer: cache,
                max_blocks_per_seq=40,
                max_draft_len=_MAX_NEXT_N - 1,
                max_total_draft_tokens=_MAX_NEXT_N - 1,
            ),
            use_cute_dsl_paged_mqa_logits=True,
            max_num_sequences=num_gen,
            _draft_sizing_cap=0,
            _indexer_compress_ratio=1,
            _tokens_per_block=PAGE,
            num_contexts=1,
            num_generations=num_gen,
            num_seqs=1 + num_gen,
            num_ctx_tokens=_CTX_ROWS,
            num_tokens=_CTX_ROWS + rows,
            is_ragged_verify=False,
            indexer_schedule_stale=False,
            # A plain decode step carries no per-token bounds: each row sees all its request's local keys.
            helix_spec_row_kv_lens=lambda n: my_bounds[:n] if next_n > 1 else None,
            helix_sparse_row_lens_dest=lambda n: row_lens[1 : 1 + n],
            gen_indexer_kv_lens_cuda_runtime=local_lens,
            indexer_k_cache_block_offsets=table,
            scheduler_metadata_buffer=get_paged_mqa_logits_metadata(
                local_lens.view(-1, 1), PAGE, num_sms
            ),
        )
        pad_q = torch.randint(-3, 4, (_CTX_ROWS, HEADS, DIM), generator=gen).float()
        q8 = torch.cat([pad_q, q]).to(torch.float8_e4m3fn).cuda()
        weights = torch.cat([torch.ones(_CTX_ROWS, HEADS), w]).cuda()
        out = torch.full((_CTX_ROWS + rows, TOP_K), -7, dtype=torch.int32, device="cuda")
        # The metadata's two decisions: the deployment at init, the step on every KV-length refresh.
        metadata._helix_key_shard_served = helix._helix_key_shard_served(metadata)
        metadata.helix_key_shard_next_n = helix._helix_key_shard_next_n(metadata)
        if metadata.helix_key_shard_next_n != next_n:
            fails.append(
                (step, f"step decided as {metadata.helix_key_shard_next_n} rows per request")
            )
        with torch.inference_mode():
            taken = helix._helix_key_shard_top_k(
                indexer,
                helix.MAX_N_TILE // HEADS,
                metadata,
                q8,
                weights,
                out,
                _CTX_ROWS,
                rows,
            )
        torch.cuda.synchronize()
        ws = helix._helix_key_shard(metadata, TOP_K).ws
        # A server's ranks meet again at the Helix exchange of the layer's attention outputs before any of them
        # scores the next layer; here they meet on the host.
        rubin_dsa_key_shard_sync(ws)
        if not taken:
            fails.append((step, "not taken"))
            continue
        if not torch.equal(out[_CTX_ROWS:].cpu(), want_rows):
            fails.append((step, "rows"))
        if not torch.equal(row_lens[1:].cpu(), want_counts):
            fails.append((step, "counts"))
        if not bool((out[:_CTX_ROWS] == -7).all()) or int(row_lens[0]) != -7:
            fails.append((step, "wrote outside the generation rows"))
    return dict(rank=rank, fails=fails)


@pytest.mark.gpu4
@pytest.mark.parametrize("mpi_pool_executor", [WORLD], indirect=True)
@pytest.mark.parametrize("lens", [_LENS, _SHORT_LENS], ids=["long and short", "short only"])
@pytest.mark.parametrize("next_n", [1, 5, _MAX_NEXT_N])
def test_key_shard_top_k_over_four_cp_ranks(mpi_pool_executor, next_n, lens):
    """A plain decode step (one row per request), a verify window of 5 rows and the widest one of 8."""
    results = run_per_rank(mpi_pool_executor, _rank_step, lens, next_n, 1000 + next_n, world=WORLD)
    for r in results:
        assert not r["fails"], r
