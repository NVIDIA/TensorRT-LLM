# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for attention_bf16 over a caller-built bf16 paged KV pool (TP4 geometry: 6 q heads, 1 kv head, d256).

Builds the pool and block offsets by hand (single layer, K page offset 2p and V 2p+1), appends each sequence's
history through earlier calls, then checks the call's output against the fp32 SDPA reference over the mirrored
K/V histories and checks the pool holds the appended K/V."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.attention.attention_bf16 import (
    AttentionBatch,
    make_spec_decode_params,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.attention.attention_bf16 import (
    attention_bf16 as op,
)
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(get_sm_version() != 120, reason="certified on sm_120")

TPB, NUM_PAGES, MAX_SEQS, MAX_BLOCKS = 32, 64, 4, 8
MAX_SEQ_LEN = MAX_BLOCKS * TPB


class Env:
    def __init__(self, h, hkv, d):
        self.h, self.hkv, self.d = h, hkv, d
        self.pool = torch.zeros(NUM_PAGES, 2, hkv, TPB, d, dtype=torch.bfloat16, device="cuda")
        self.pool_pointers = torch.zeros(1, 2, dtype=torch.int64)
        self.pool_pointers[0, 0] = self.pool.data_ptr()
        self.pool_mapping = torch.zeros(1, 2, dtype=torch.int32)
        self.block_offsets = torch.zeros(
            1, MAX_SEQS, 2, MAX_BLOCKS, dtype=torch.int32, device="cuda"
        )
        self.workspace = torch.empty(0, dtype=torch.int8, device="cuda")
        self.pages = {}
        self.next_page = 0
        self.k_hist = {}
        self.v_hist = {}
        self.prompt = {}

    def call(self, seq_ids, new_lens, num_contexts, p, qkv):
        kv_lens, ctx_lens = [], []
        for i, (sid, new) in enumerate(zip(seq_ids, new_lens)):
            cached = sum(t.shape[0] for t in self.k_hist.setdefault(sid, []))
            self.v_hist.setdefault(sid, [])
            self.prompt.setdefault(sid, cached + new)
            total = cached + new
            pages = self.pages.setdefault(sid, [])
            while len(pages) * TPB < total:
                pages.append(self.next_page)
                self.next_page += 1
            for j, pg in enumerate(pages):
                self.block_offsets[0, i, 0, j] = 2 * pg
                self.block_offsets[0, i, 1, j] = 2 * pg + 1
            kv_lens.append(total)
            ctx_lens.append(new if i < num_contexts else self.prompt[sid])
        n = len(seq_ids)
        types = torch.tensor([0 if i < num_contexts else 1 for i in range(n)], dtype=torch.int32)
        batch = AttentionBatch(
            kv_lens=torch.tensor(kv_lens, dtype=torch.int32, device="cuda"),
            host_kv_lens=torch.tensor(kv_lens, dtype=torch.int32),
            host_total_kv_lens=torch.tensor(
                [sum(kv_lens[:num_contexts]), sum(kv_lens[num_contexts:])], dtype=torch.int32
            ),
            context_lengths=torch.tensor(ctx_lens, dtype=torch.int32, device="cuda"),
            host_context_lengths=torch.tensor(ctx_lens, dtype=torch.int32),
            request_types=types,
            block_offsets=self.block_offsets,
            pool_pointers=self.pool_pointers,
            pool_mapping=self.pool_mapping,
            workspace=self.workspace,
            max_num_requests=MAX_SEQS,
            max_seq_len=MAX_SEQ_LEN,
            tokens_per_block=TPB,
            spec=make_spec_decode_params(MAX_SEQS, p - 1) if p > 1 else None,
        )
        out = torch.empty(qkv.shape[0], self.h * self.d, dtype=torch.bfloat16, device="cuda")
        num_ctx_tokens = sum(new_lens[:num_contexts])
        op.is_valid(
            qkv,
            out,
            batch,
            layer_idx=0,
            num_contexts=num_contexts,
            num_ctx_tokens=num_ctx_tokens,
            predicted_tokens_per_seq=p,
            num_heads=self.h,
            num_kv_heads=self.hkv,
            head_size=self.d,
        )
        op(
            qkv,
            out,
            batch,
            layer_idx=0,
            num_contexts=num_contexts,
            num_ctx_tokens=num_ctx_tokens,
            predicted_tokens_per_seq=p,
            num_heads=self.h,
            num_kv_heads=self.hkv,
            head_size=self.d,
        )
        torch.cuda.synchronize()
        qw, kw = self.h * self.d, self.hkv * self.d
        start = 0
        for sid, new in zip(seq_ids, new_lens):
            rows = qkv[start : start + new]
            self.k_hist[sid].append(rows[:, qw : qw + kw].reshape(new, self.hkv, self.d))
            self.v_hist[sid].append(rows[:, qw + kw :].reshape(new, self.hkv, self.d))
            start += new
        return out, kv_lens

    def check(self, qkv, out, seq_ids, new_lens, kv_lens):
        qw = self.h * self.d
        q = qkv[:, :qw]
        k = torch.cat([torch.cat(self.k_hist[s]) for s in seq_ids]).reshape(-1, self.hkv * self.d)
        v = torch.cat([torch.cat(self.v_hist[s]) for s in seq_ids]).reshape(-1, self.hkv * self.d)
        want = op.reference(q, k, v, list(new_lens), kv_lens, self.h, self.hkv, self.d)
        torch.testing.assert_close(out, want, rtol=2e-2, atol=2e-2)
        # The pool holds the appended K and V of every sequence, the cached prefix included (bit copies).
        for s in seq_ids:
            kk = torch.cat(self.k_hist[s])  # [L, hkv, d]
            vv = torch.cat(self.v_hist[s])
            for pos in range(kk.shape[0]):
                pg = self.pages[s][pos // TPB]
                assert torch.equal(self.pool[pg, 0, :, pos % TPB], kk[pos]), ("K", s, pos)
                assert torch.equal(self.pool[pg, 1, :, pos % TPB], vv[pos]), ("V", s, pos)


def _rand_qkv(rows, h, hkv, d, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(rows, (h + 2 * hkv) * d, generator=g, device="cuda").to(torch.bfloat16)


@pytest.mark.parametrize("cell", op.CELLS, ids=lambda c: c.why)
def test_cells(cell):
    s = cell.spec
    h, hkv, d = s["num_heads"], s["num_kv_heads"], s["head_size"]
    env = Env(h, hkv, d)
    cached, new, nctx, p = s["cached"], s["new"], s["num_contexts"], s["p"]
    seq_ids = list(range(len(new)))
    # Fill each sequence's cached prefix with a context call (one sequence at a time).
    for sid, c in zip(seq_ids, cached):
        if c:
            env.call([sid], [c], 1, 1, _rand_qkv(c, h, hkv, d, 10 + sid))
    qkv = _rand_qkv(sum(new), h, hkv, d, 99)
    out, kv_lens = env.call(seq_ids, list(new), nctx, p, qkv)
    env.check(qkv, out, seq_ids, new, kv_lens)
