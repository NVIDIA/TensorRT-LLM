# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for qwen4_35b_a3b_bf16's copy of the thop_attention entry, `thop_attention__r3`.

The paged-pool machinery is the catalog test's (`attention/test_modeling_v2_thop_attention.py`:
`_PagedAttnEnv`, `_cell_paged`, `_compare`), reduced to the bf16 pool this target serves: a
caller-owned single-layer pool `[pages, 2, Hkv, tokens_per_block, D]`, its pointer and mapping
tensors, a block-offset table of `max_num_requests` rows, and the int32 host/device length
tensors, built for real. Each cell fills its sequences' histories through uncertified context
calls, then makes the certified call and gates it against the entry's own `reference` over the
history the pool should hold, reads the pool back bitwise, and checks that no page or page tail
the appends should not have written moved.

Beside `_compare`, every cell measures the models its band has to separate from what the op
computes at this geometry, 16 q heads over 2 kv heads (8 per group, a decode q-tile the catalog's
24/2/256 cells do not reach):

- the interleaved GQA mapping: q head h read against kv head h % Hkv instead of h // 8;
- the full-block mask, where a sequence has more than one q row: a draft or context row seeing
  its later siblings;
- the dropped history, where a sequence has one: every q row seeing only this call's rows.
"""

import math
import zlib
from typing import Dict, List, Optional, Tuple

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_bf16__sm_103__tp1.ops.attention.thop_attention__r3 import (  # noqa: E501
    STANDARD,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_bf16__sm_103__tp1.ops.attention.thop_attention__r3 import (  # noqa: E501
    thop_attention as op,
)

__extra_import_path__ = ["../../../../.."]
from _validating import (  # noqa: E402,F401 — path above; fixture by name
    ULP,
    assert_within_ulp,
    certifying,
    validating,
)

assert torch.cuda.is_available(), "thop_attention__r3 requires a CUDA device"

MASK_CAUSAL = 1  # AttentionMaskType.causal

# The band a rival is measured against, the catalog test's: assert_close's bf16 default rtol and
# an atol of a little over one bf16 ulp at magnitude 1.
ATOL = 5e-3
RTOL = 1.6e-2

# How far a rival model has to sit outside that band: the catalog test's threshold for its
# 24/2/256 rivals (45x-183x measured there). The separations measured at 16/2/256 are in the
# entry's `note`.
MIN_SEPARATION = 3.0

#: The most rows one uncertified history-filling context call takes.
FILL_TOKENS = 8192


def _compare(out: torch.Tensor, ref: torch.Tensor) -> None:
    """The catalog test's band for this op: 8 bf16 ulp element-wise against the row scale and 4
    of relative RMS.

    Attention accumulates twice -- once over the KV range inside the softmax, once over the same
    range in the value product -- and the kernel splits both differently from a single fp32
    pass, which is all that separates it from `reference` over a bf16 pool: K and V reach the
    pool and the kernel as the same bf16 values `reference` reads.
    """
    assert_within_ulp(out, ref, element_ulp=8.0, rms_ulp=4.0, ulp=ULP[torch.bfloat16])


def _band_usage(out: torch.Tensor, ref: torch.Tensor) -> Tuple[float, float]:
    """How much of `_compare`'s element and RMS gates the output uses (1.0 is the gate)."""
    flat_out = out.float().reshape(-1, out.shape[-1])
    flat_ref = ref.float().reshape(-1, ref.shape[-1])
    scale = flat_ref.abs().amax(dim=1, keepdim=True).clamp_min(1e-9)
    element = ((flat_out - flat_ref).abs() / scale).max().item() / (8.0 * ULP[torch.bfloat16])
    rms = (flat_out - flat_ref).pow(2).mean().sqrt() / flat_ref.pow(2).mean().sqrt()
    return element, rms.item() / (4.0 * ULP[torch.bfloat16])


def _separation(out: torch.Tensor, rival: torch.Tensor) -> float:
    """How many times over the atol + rtol*|rival| allowance the output's largest departure from
    a rival model is; a value above 1.0 is exactly an assert_close failure."""
    diff = (out.float() - rival.float()).abs()
    return float((diff / (ATOL + RTOL * rival.float().abs())).max())


class _PagedAttnEnv:
    """Real op state: a caller-owned bf16 paged KV pool and explicit metadata tensors.

    Mirrors every K/V row fed to the op per request, so the reference reads the true sequence
    history and the pool can be checked against it.
    """

    def __init__(
        self,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        tokens_per_block: int,
        num_blocks: int,
        max_batch: int,
        max_blocks_per_seq: int,
    ) -> None:
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.tokens_per_block = tokens_per_block
        self.max_batch = max_batch
        self.max_seq_len = max_blocks_per_seq * tokens_per_block
        # Single-layer, single-pool paged KV cache (HND layout).
        self.kv_cache = torch.zeros(
            num_blocks,
            2,
            num_kv_heads,
            tokens_per_block,
            head_dim,
            dtype=torch.bfloat16,
            device="cuda",
        )
        self.pool_pointers = torch.zeros(1, 2, dtype=torch.int64, device="cpu")
        self.pool_pointers[0, 0] = self.kv_cache.data_ptr()
        self.pool_mapping = torch.zeros(1, 2, dtype=torch.int32, device="cpu")
        self.block_offsets = torch.zeros(
            1, max_batch, 2, max_blocks_per_seq, dtype=torch.int32, device="cuda"
        )
        # Auto-resized in place by the op on first call.
        self.workspace = torch.empty(0, dtype=torch.int8, device="cuda")

        self._next_free_page = 0
        self.pages: Dict[int, List[int]] = {}
        self.prompt_lens: Dict[int, int] = {}
        self.k_history: Dict[int, List[torch.Tensor]] = {}
        self.v_history: Dict[int, List[torch.Tensor]] = {}

    def add_request(self, request_id: int, prompt_len: int) -> None:
        self.pages[request_id] = []
        self.prompt_lens[request_id] = prompt_len
        self.k_history[request_id] = []
        self.v_history[request_id] = []

    def cached_len(self, request_id: int) -> int:
        return sum(t.shape[0] for t in self.k_history[request_id])

    def _ensure_pages(self, request_id: int, total_tokens: int) -> None:
        needed = -(-total_tokens // self.tokens_per_block)
        pages = self.pages[request_id]
        while len(pages) < needed:
            pages.append(self._next_free_page)
            self._next_free_page += 1

    def call_op(
        self,
        qkv: torch.Tensor,
        seq_lens: List[int],
        num_contexts: int,
        request_ids: List[int],
        ctx_lens: List[int],
        predicted_tokens_per_seq: int = 1,
        op_overrides: Optional[Dict] = None,
    ) -> torch.Tensor:
        """One causal, paged-context thop_attention call over explicitly constructed batch state.

        `seq_lens` is each sequence's q-row count (P for a generation row, which is also its
        new-token count); `ctx_lens` its `context_lengths`: this call's rows for a context, the
        prompt length for a generation row. `op_overrides` replaces named op arguments.
        """
        ns = len(request_ids)
        kv_lens = []  # cached + new, per sequence
        for rid, new in zip(request_ids, seq_lens):
            total = self.cached_len(rid) + new
            assert total <= self.max_seq_len
            self._ensure_pages(rid, total)
            kv_lens.append(total)
            # K page offset of page p is 2*p, V is 2*p + 1 (single-layer pool).
            row = self.block_offsets[0, len(kv_lens) - 1]
            for j, p in enumerate(self.pages[rid]):
                row[0, j] = 2 * p
                row[1, j] = 2 * p + 1

        req_types = [0 if i < num_contexts else 1 for i in range(ns)]
        total_ctx_kv = sum(kv_lens[:num_contexts])
        total_gen_kv = sum(kv_lens[num_contexts:])
        num_ctx_tokens = sum(seq_lens[:num_contexts])
        output = torch.empty(
            sum(seq_lens), self.num_heads * self.head_dim, dtype=qkv.dtype, device=qkv.device
        )
        op_kwargs = dict(
            q=qkv,
            k=None,  # packed QKV rides inside q
            v=None,
            output=output,
            output_sf=None,
            workspace=self.workspace,
            sequence_length=torch.tensor(kv_lens, dtype=torch.int32, device="cuda"),
            host_past_key_value_lengths=torch.tensor(kv_lens, dtype=torch.int32),
            host_total_kv_lens=torch.tensor([total_ctx_kv, total_gen_kv], dtype=torch.int32),
            context_lengths=torch.tensor(ctx_lens, dtype=torch.int32, device="cuda"),
            host_context_lengths=torch.tensor(ctx_lens, dtype=torch.int32),
            host_request_types=torch.tensor(req_types, dtype=torch.int32),
            max_context_q_len_override=None,
            kv_cache_block_offsets=self.block_offsets,
            host_kv_cache_pool_pointers=self.pool_pointers,
            host_kv_cache_pool_mapping=self.pool_mapping,
            cache_indirection=None,
            kv_scale_orig_quant=None,
            kv_scale_quant_orig=None,
            out_scale=None,
            rotary_inv_freq=None,
            rotary_cos_sin=None,
            latent_cache=None,
            q_pe=None,
            block_ids_per_seq=None,
            attention_sinks=None,
            is_fused_qkv=True,
            update_kv_cache=True,
            predicted_tokens_per_seq=predicted_tokens_per_seq,
            local_layer_idx=0,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            tokens_per_block=self.tokens_per_block,
            max_num_requests=self.max_batch,
            max_context_length=self.max_seq_len,
            max_seq_len=self.max_seq_len,
            attention_window_size=self.max_seq_len,
            beam_width=1,
            mask_type=MASK_CAUSAL,
            quant_mode=0,
            q_scaling=1.0,
            position_embedding_type=0,  # no in-kernel RoPE
            rope_dim=0,
            rope_base=10000.0,
            rope_scale_type=0,
            rope_scale=1.0,
            rope_short_m_scale=1.0,
            rope_long_m_scale=1.0,
            rope_max_positions=1024,
            rope_original_max_positions=1024,
            use_paged_context_fmha=True,
            attention_input_type=0,  # mixed
            is_mla_enable=False,
            chunked_prefill_buffer_batch_size=1,
            q_lora_rank=None,
            kv_lora_rank=None,
            qk_nope_head_dim=None,
            qk_rope_head_dim=None,
            v_head_dim=None,
            rope_append=None,
            mrope_rotary_cos_sin=None,
            mrope_position_deltas=None,
            helix_position_offsets=None,
            helix_is_inactive_rank=None,
            attention_chunk_size=None,
            softmax_stats_tensor=None,
            is_spec_decoding_enabled=False,
            use_spec_decoding=False,
            is_spec_dec_tree=False,
            spec_decoding_generation_lengths=None,
            spec_decoding_position_offsets=None,
            spec_decoding_packed_mask=None,
            spec_decoding_bl_tree_mask_offset=None,
            spec_decoding_bl_tree_mask=None,
            spec_bl_tree_first_sparse_mask_offset_kv=None,
            sparse_kv_indices=None,
            sparse_kv_offsets=None,
            sparse_attn_indices=None,
            sparse_attn_offsets=None,
            sparse_attn_indices_block_size=0,
            num_contexts=num_contexts,
            num_ctx_tokens=num_ctx_tokens,
        )
        op_kwargs.update(op_overrides or {})
        with validating(op):
            op(**op_kwargs)
        torch.cuda.synchronize()

        # Record the K/V rows just appended, per request.
        q_w = self.num_heads * self.head_dim
        kv_w = self.num_kv_heads * self.head_dim
        start = 0
        for rid, sl in zip(request_ids, seq_lens):
            rows = qkv[start : start + sl]
            self.k_history[rid].append(
                rows[:, q_w : q_w + kv_w].view(sl, self.num_kv_heads, self.head_dim)
            )
            self.v_history[rid].append(
                rows[:, q_w + kv_w :].view(sl, self.num_kv_heads, self.head_dim)
            )
            start += sl
        return output

    def check_cache(self, request_id: int) -> None:
        """The pool holds exactly the bf16 K/V rows fed so far for this request, bitwise."""
        k_seq = torch.cat(self.k_history[request_id])  # [total, Hkv, D]
        v_seq = torch.cat(self.v_history[request_id])
        total, tpb = k_seq.shape[0], self.tokens_per_block
        got_k, got_v = [], []
        for j, p in enumerate(self.pages[request_id]):
            n = min(tpb, total - j * tpb)
            if n <= 0:
                break
            got_k.append(self.kv_cache[p, 0, :, :n, :].permute(1, 0, 2))
            got_v.append(self.kv_cache[p, 1, :, :n, :].permute(1, 0, 2))
        got_k, got_v = torch.cat(got_k).contiguous(), torch.cat(got_v).contiguous()
        assert torch.equal(got_k.view(torch.uint8), k_seq.contiguous().view(torch.uint8)), (
            f"K cache mismatch: request {request_id}"
        )
        assert torch.equal(got_v.view(torch.uint8), v_seq.contiguous().view(torch.uint8)), (
            f"V cache mismatch: request {request_id}"
        )

    def check_unwritten_pool_zero(self) -> None:
        """Pool bytes no append should have written still hold the initial zeros: pages never
        allocated to a request, and the unwritten tail rows of each request's last page."""
        tpb = self.tokens_per_block
        written = torch.zeros(self.kv_cache.shape[0], dtype=torch.int64)
        for rid, pages in self.pages.items():
            total = self.cached_len(rid)
            for j, p in enumerate(pages):
                written[p] = min(tpb, total - j * tpb)
        token = torch.arange(tpb).view(1, tpb)
        unwritten = (token >= written.view(-1, 1)).to("cuda")  # [pages, tpb]
        nonzero = (self.kv_cache.view(torch.int16) != 0).any(dim=-1).any(dim=2).any(dim=1)
        bad = (nonzero & unwritten).nonzero()
        assert bad.numel() == 0, f"pool rows written outside the appends (page, row): {bad[:8]}"

    def random_qkv(self, num_tokens: int) -> torch.Tensor:
        width = (self.num_heads + 2 * self.num_kv_heads) * self.head_dim
        return torch.randn(num_tokens, width, dtype=torch.bfloat16, device="cuda")


def _op_reference(
    env: _PagedAttnEnv,
    q: torch.Tensor,
    seq_lens: List[int],
    request_ids: List[int],
    causal: bool = True,
) -> torch.Tensor:
    """`op.reference` over the history the env mirrored for these requests; `q` is the q rows
    `[T, Hq * D]`. Call it after the op call, so each history ends with this call's K/V and the
    bottom-right alignment puts this call's q rows at its end. causal=False is the full-block
    rival: every row of a sequence seeing all of this call's rows."""
    hq, hkv, d = env.num_heads, env.num_kv_heads, env.head_dim
    ks = [torch.cat(env.k_history[rid]) for rid in request_ids]
    vs = [torch.cat(env.v_history[rid]) for rid in request_ids]
    return op.reference(
        q,
        torch.cat(ks).reshape(-1, hkv * d),
        torch.cat(vs).reshape(-1, hkv * d),
        list(seq_lens),
        [k.shape[0] for k in ks],
        num_heads=hq,
        num_kv_heads=hkv,
        qk_head_dim=d,
        v_head_dim=d,
        softmax_scale=1.0 / math.sqrt(d),
        causal=causal,
    )


def _interleaved_gqa_rival(
    env: _PagedAttnEnv, q: torch.Tensor, seq_lens: List[int], request_ids: List[int]
) -> torch.Tensor:
    """`reference` with q head h read against kv head h % Hkv rather than h // (Hq / Hkv).

    `reference` groups consecutive q heads (`repeat_interleave`); handing it the q heads in the
    order j -> (j % rep) * Hkv + j // rep, and putting its output columns back, makes slot j
    hold a head whose `h % Hkv` is `j // rep`.
    """
    hq, hkv, d = env.num_heads, env.num_kv_heads, env.head_dim
    rep = hq // hkv
    order = torch.tensor([(j % rep) * hkv + j // rep for j in range(hq)], device=q.device)
    permuted = q.view(-1, hq, d)[:, order].reshape(-1, hq * d)
    out = _op_reference(env, permuted, seq_lens, request_ids)
    unpermuted = torch.empty_like(out).view(-1, hq, d)
    unpermuted[:, order] = out.view(-1, hq, d)
    return unpermuted.view(-1, hq * d)


def _history_dropped_rival(
    env: _PagedAttnEnv, qkv: torch.Tensor, seq_lens: List[int]
) -> torch.Tensor:
    """`reference` over each sequence's own rows of this call and nothing else: what a call
    that never read the pool computes."""
    hq, hkv, d = env.num_heads, env.num_kv_heads, env.head_dim
    q_w, kv_w = hq * d, hkv * d
    return op.reference(
        qkv[:, :q_w],
        qkv[:, q_w : q_w + kv_w],
        qkv[:, q_w + kv_w :],
        list(seq_lens),
        list(seq_lens),
        num_heads=hq,
        num_kv_heads=hkv,
        qk_head_dim=d,
        v_head_dim=d,
        softmax_scale=1.0 / math.sqrt(d),
        causal=True,
    )


def _cell_paged(cell, arm) -> None:
    """One cell over a single-layer bf16 paged pool.

    Uncertified context calls of at most `FILL_TOKENS` rows fill each sequence's `cached`
    tokens; the certified call then appends `new` rows per sequence (P for a generation row)
    with the engine's `max_seq_len` and `max_context_length`, and is gated against
    `op.reference` over the history it should have attended.
    """
    spec = cell.spec
    arm(op)
    torch.manual_seed(zlib.crc32(cell.why.encode()))
    assert spec["input_type"] == STANDARD and spec["quant_mode"] == 0 and spec["mask_type"] == 1
    assert spec["use_paged_context_fmha"] and spec["window"] is None and not spec["sinks"]
    cached, new, nc = spec["cached"], spec["new"], spec["num_contexts"]
    p = spec["predicted_tokens_per_seq"]
    assert all(n == p for n in new[nc:]), "a generation row carries P q rows"
    assert not any(cached[:nc]), "context steps are fresh"
    assert sum(new) <= spec["max_num_tokens"], "a step carries at most max_num_tokens rows"
    env = _PagedAttnEnv(
        num_heads=spec["num_heads"],
        num_kv_heads=spec["num_kv_heads"],
        head_dim=spec["head_size"],
        tokens_per_block=spec["tokens_per_block"],
        num_blocks=spec["num_blocks"],
        max_batch=spec["max_num_requests"],
        max_blocks_per_seq=spec["max_blocks_per_seq"],
    )
    overrides = dict(
        max_seq_len=spec["max_seq_len"],
        max_context_length=spec["max_context_length"],
        attention_window_size=spec["max_seq_len"],
    )
    rids = list(range(len(new)))
    for rid in rids:
        env.add_request(rid, cached[rid] + (new[rid] if rid < nc else 0))
    groups: List[List[int]] = []
    for rid in (rid for rid in rids if cached[rid]):
        if not groups or sum(cached[r] for r in groups[-1]) + cached[rid] > FILL_TOKENS:
            groups.append([])
        groups[-1].append(rid)
    for prior in groups:
        hist = [cached[rid] for rid in prior]
        env.call_op(
            env.random_qkv(sum(hist)),
            hist,
            len(prior),
            prior,
            ctx_lens=hist,
            op_overrides=overrides,
        )

    qkv = env.random_qkv(sum(new))
    out = env.call_op(
        qkv,
        list(new),
        nc,
        rids,
        ctx_lens=[new[i] if i < nc else env.prompt_lens[i] for i in rids],
        predicted_tokens_per_seq=p,
        op_overrides=overrides,
    )
    q = qkv[:, : env.num_heads * env.head_dim]
    ref = _op_reference(env, q, list(new), rids)
    element, rms = _band_usage(out, ref)
    _compare(out, ref)

    rivals = {"interleaved GQA": _interleaved_gqa_rival(env, q, list(new), rids)}
    if max(new) > 1:
        rivals["full block"] = _op_reference(env, q, list(new), rids, causal=False)
    if any(cached):
        rivals["history dropped"] = _history_dropped_rival(env, qkv, list(new))
    seps = {name: _separation(out, rival) for name, rival in rivals.items()}
    print(
        f"\n[thop_attention__r3] {cell.why}: element gate {element:.3f}, RMS gate {rms:.3f}; "
        + ", ".join(f"{name} {sep:.1f}x" for name, sep in seps.items())
    )
    for name, sep in seps.items():
        assert sep > MIN_SEPARATION, f"{cell.why}: the {name} model only {sep:.3g}x outside"

    for rid in rids:
        env.check_cache(rid)
    env.check_unwritten_pool_zero()


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — fixture by name
    """Drive every configuration the entry claims, arming `certifying` so the run also proves
    the entry's own `__call__` and `reference` were the ones exercised."""
    _cell_paged(cell, certifying)


def test_guard_refuses_non_divisible_head_counts() -> None:
    """Hq must be a whole multiple of Hkv, and the wrapper is the one to say so: the catalog
    measured a context-only call at 6q/4kv d128 returning without raising, its last two head
    columns all-zero. Not driven unguarded here; at 16 q heads, 3 kv heads is such a pair."""
    with pytest.raises(AssertionError, match="must be a multiple of"):
        op.is_valid(num_heads=16, num_kv_heads=3)
    op.is_valid(num_heads=16, num_kv_heads=2)


def test_guard_refuses_a_misshapen_sink_buffer() -> None:
    """The op reads `attention_sinks` as `num_heads` raw fp32 values from its data pointer (the
    catalog measured a strided view and a short buffer read silently wrong). This target passes
    no sinks; the guard it carries still refuses those buffers at its head count."""
    good = torch.zeros(16, dtype=torch.float32, device="cuda")
    for bad in (torch.zeros(32, dtype=torch.float32, device="cuda")[::2], good[:8]):
        with pytest.raises(AssertionError, match="attention_sinks must be contiguous"):
            op.is_valid(num_heads=16, num_kv_heads=2, attention_sinks=bad)
    op.is_valid(num_heads=16, num_kv_heads=2, attention_sinks=good)
