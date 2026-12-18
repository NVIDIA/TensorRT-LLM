# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gen lever ``verify_fold`` (``kernels/step_fold`` + ``ops/spec/verify_fold``) against the built-in DFlash step.

1. The op against its ``reference`` (the built-in statements) and, for the values both write, against the TEP target's
   ``dflash_verify_fold`` reference: force modes none / fixed / fractional (counter bumped once per call), 1..64
   requests, context lengths at the ceiling (the query-position clamp) and past the arena columns (the store-column
   clamp), the windowed base and the in-place offsets present or not, repeated (CUDA-graph padding) slots, int32 and
   int64 sampled tokens. Bitwise every output and the in-place ``kv_lens`` / counter.
2. The worker: a ``DFlashWorker`` re-classed by ``step_fold.install(verify_fold=True)`` against a built-in one over the
   served methods in ``_forward_impl``'s order (``_sample_and_accept_draft_tokens_base`` with the greedy sampler,
   ``_prepare_attn_metadata_for_dflash``, ``_prepare_kv_for_draft_forward``, ``prepare_1st_drafter_inputs`` over the
   in-place windowed arena with and without the context hoist, ``_restore_attn_metadata_from_spec_dec``) for several
   steps carrying the arena state: bitwise the accepted tokens and counts, the rewind, ``kv_lens_cuda``, the saved and
   copied ``_seq_lens_cuda``, every returned drafter input, ``_ctx_len`` / ``_ctx_base`` / ``_ctx_off``, the live arena
   columns, the forced-acceptance counter; eager and as a CUDA-graph replay (GPU). The declines (warmup, context rows,
   ragged verification, paged arena) run the built-in; a consumer handed another step's tensors raises.

The built-in step is (``_store_step_context`` then ``_commit_context``), which empties the dummy slot
(length, window base and, in place, window offset) after every length update. The fold's written-out store calls the
same commit and ``store_fold`` empties the dummy slot in its length kernel, so the full ``_ctx_len`` / ``_ctx_base`` /
``_ctx_off`` buffers (the padding dummy's included) still compare bitwise.

Runs on a CUDA device, or on the CPU with ``TRITON_INTERPRET=1`` (the CPU emulation; the graph test is skipped).
"""

from __future__ import annotations

import importlib
import os
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    gen_levers,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
    step_fold,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.spec import (  # noqa: E501
    arena_relocate,
    store_fold,
    verify_fold,
)
from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.speculative import dflash as _dflash

GPU = torch.cuda.is_available()
if not GPU and os.environ.get("TRITON_INTERPRET") != "1":
    pytest.skip("verify_fold: needs a CUDA device or TRITON_INTERPRET=1", allow_module_level=True)
DEV = torch.device("cuda" if GPU else "cpu")

K, BLOCK, VOCAB, MASK_ID = 7, 8, 500, 7


@pytest.fixture(autouse=True)
def _no_capture_query_without_a_device(monkeypatch):
    """The CPU emulation: the built-in methods ask whether a capture is running, which needs a device."""
    if not GPU:
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)


POOL = 1 << 16


def tep_reference():
    return importlib.import_module(
        gen_levers.TEP_PACKAGE + ".ops.spec.dflash_verify_fold"
    ).dflash_verify_fold


def make_op_case(seed, g, force, windowed, inplace, target_dtype, dup):
    gen = torch.Generator().manual_seed(seed)
    slots_n = 70
    target = torch.randint(0, VOCAB, (g, K + 1), generator=gen)
    drafts = target[:, :K].clone().to(torch.int32)
    # strict acceptance: break each request's drafts at a random position (or none)
    cut = torch.randint(0, K + 1, (g,), generator=gen)
    for i in range(g):
        if cut[i] < K:
            drafts[i, cut[i]] = (drafts[i, cut[i]] + 1) % VOCAB
    slots = torch.randperm(slots_n, generator=gen)[:g].to(torch.int64)
    if dup and g > 2:
        slots[g // 2 :] = slots_n - 1  # the CUDA-graph padding repeats the dummy slot
    ctx_len = torch.randint(0, 4000, (slots_n,), generator=gen, dtype=torch.int64)
    max_ctx = 3998  # some lengths at / past the ceiling
    ctx_len[slots[:2]] = torch.tensor([3995, 3998])[: min(2, g)]
    base = (
        torch.randint(0, 2000, (slots_n,), generator=gen, dtype=torch.int64) if windowed else None
    )
    if base is not None:
        base = torch.minimum(base, ctx_len)
    off = torch.randint(0, 300, (slots_n,), generator=gen, dtype=torch.int64) if inplace else None
    col_max = 2063 if windowed else max_ctx - 1
    pool = torch.rand(POOL, generator=gen, dtype=torch.float32)
    counter = torch.tensor([int(torch.randint(0, 10**6, (1,), generator=gen))], dtype=torch.int64)
    kv_lens = torch.randint(0, 10**5, (72,), generator=gen, dtype=torch.int32)
    seq_lens = torch.randint(0, 9, (40,), generator=gen, dtype=torch.int32)
    plan = {
        "none": (verify_fold.FORCE_NONE, 0, 0, 0.0),
        "fixed": (verify_fold.FORCE_FIXED, 3, K + 1, 0.0),
        "fractional": (verify_fold.FORCE_FRACTIONAL, 4, K + 1, 0.05),
    }[force]
    t = lambda x: None if x is None else x.to(DEV)  # noqa: E731
    return dict(
        target_tokens=t(target.reshape(-1).to(target_dtype)),
        draft_tokens=t(drafts),
        force_mode=plan[0],
        base_total=plan[1],
        max_total=plan[2],
        frac=plan[3],
        pool=t(pool),
        counter=t(counter),
        slots=t(slots),
        ctx_len=t(ctx_len),
        ctx_base=t(base),
        ctx_off=t(off),
        max_ctx=max_ctx,
        col_max=col_max,
        block_size=BLOCK,
        mask_token_id=MASK_ID,
        kv_lens=t(kv_lens),
        seq_lens=t(seq_lens),
    )


def clone_case(c):
    return {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in c.items()}


@pytest.mark.parametrize("force", ["none", "fixed", "fractional"])
@pytest.mark.parametrize("layout", ["dense", "windowed", "inplace"])
@pytest.mark.parametrize("g", [1, 5, 32, 64])
def test_fold_op_is_bitwise_the_builtin_statements(force, layout, g):
    for seed, dtype, dup in ((g * 3 + 1, torch.int64, False), (g * 3 + 2, torch.int32, True)):
        c = make_op_case(seed, g, force, layout != "dense", layout == "inplace", dtype, dup)
        ref_in, got_in = clone_case(c), clone_case(c)
        ref = verify_fold.dep8_verify_fold.reference(**ref_in)
        got = verify_fold.dep8_verify_fold(**got_in)
        for name in verify_fold.VerifyFold._fields:
            a, b = getattr(got, name), getattr(ref, name)
            assert a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b), name
        assert torch.equal(got_in["kv_lens"], ref_in["kv_lens"])
        assert torch.equal(got_in["counter"], ref_in["counter"])
        assert torch.equal(got_in["seq_lens"], c["seq_lens"])  # read only
        if force == "fractional":
            assert int(got_in["counter"]) == int(c["counter"]) + 1


@pytest.mark.parametrize("force", ["none", "fractional"])
def test_fold_op_agrees_with_the_tep_reference(force):
    """The values the TEP target's fold also writes, against its reference (the built-in chain)."""
    tep = tep_reference()
    c = make_op_case(77, 24, force, True, True, torch.int64, False)
    ours = verify_fold.dep8_verify_fold(**clone_case(c))
    t = clone_case(c)
    theirs = tep.reference(
        t["target_tokens"],
        t["draft_tokens"],
        t["force_mode"],
        t["base_total"],
        t["max_total"],
        t["frac"],
        t["pool"],
        t["counter"],
        t["slots"],
        t["ctx_len"],
        t["max_ctx"],
        BLOCK,
        MASK_ID,
        t["kv_lens"],
        t["seq_lens"],
    )
    for name in (
        "accepted",
        "num_accepted",
        "rewind",
        "gen_rows",
        "bonus",
        "num_accepted_long",
        "query_positions",
        "ctx_positions",
        "offsets",
        "embed_ids",
        "seq_lens_copy",
    ):
        assert torch.equal(getattr(ours, name), getattr(theirs, name)), name


# --- the worker -------------------------------------------------------------------------------------------------

B, H, P, L, NKV, HD, SLOTS, KEEP, RUNWAY = 5, 64, 32, 2, 2, 8, 9, 40, 16
COLS = KEEP + K + 1
REGION = COLS + RUNWAY
MAXCTX = 10_000


class Drafter(torch.nn.Module):
    """Stand-in drafter: the methods the step's store calls (deterministic, the hoist test's)."""

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(3)
        self.fc = torch.nn.Parameter(
            (torch.randn(P, H, generator=g) / 8).to(torch.bfloat16).to(DEV), requires_grad=False
        )
        self.hidden_norm = torch.nn.Identity()
        self.wk = (torch.randn(L, NKV * HD, P, generator=g) / 4).to(DEV)
        self.wv = (torch.randn(L, NKV * HD, P, generator=g) / 4).to(DEV)
        embed = torch.nn.Embedding(VOCAB, H).to(DEV)
        self.draft_model_full = SimpleNamespace(model=SimpleNamespace(embed_tokens=embed))
        self.mask_token_id = MASK_ID

    def project_target_hidden(self, hs):
        return torch.nn.functional.linear(hs, self.fc)

    def precompute_context_kv(self, proj, pos):
        rope = torch.cos(pos.float())[:, None, None, None]
        k = torch.einsum("np,lkp->nlk", proj.float(), self.wk).reshape(-1, L, NKV, HD) * rope
        v = torch.einsum("np,lkp->nlk", proj.float(), self.wv).reshape(-1, L, NKV, HD)
        return k.to(proj.dtype), v.to(proj.dtype)


class Meta(AttentionMetadata):
    """The built-in AttentionMetadata's spec-dec save / restore, without its constructor."""


def make_meta():
    m = object.__new__(Meta)
    m._saved_tensors = {}
    m._num_contexts = 0
    m._num_ctx_tokens = 0
    m.cross = None
    m._seq_lens = torch.full((B,), K + 1, dtype=torch.int32)
    m._seq_lens_cuda = torch.full((B,), K + 1, dtype=torch.int32, device=DEV)
    m.kv_lens_cuda = torch.zeros((B + 3,), dtype=torch.int32, device=DEV)
    m._d8_seq_lens_cuda_buffer, m._d8_seq_lens_buffer = m._seq_lens_cuda, m._seq_lens
    return m


def make_worker(rate, relocate=None, inplace=True):
    w = _dflash.DFlashWorker.__new__(_dflash.DFlashWorker)
    torch.nn.Module.__init__(w)
    w.spec_config = SimpleNamespace(max_draft_len=K, mask_token_id=None)
    w.force_num_accepted_tokens = rate
    w._force_accept_rng_pool = None
    w._force_accept_rng_counter = None
    w.guided_decoder = None
    w.mapping = None
    w._d2t = None
    w._resolved_mask_token_id = None
    w._compute_block_size = BLOCK
    w._ctx_buf_inited = True
    w._max_ctx = MAXCTX
    # slot 7 is outside every step and past the ceiling: the whole-buffer clamp acts on it
    w._ctx_len = torch.tensor(
        [60, 3, 0, 44, 51, 9, 70, MAXCTX + 5, 0], dtype=torch.long, device=DEV
    )
    w._ctx_base = torch.tensor([30, 0, 0, 10, 20, 0, 40, 0, 0], dtype=torch.long, device=DEV)
    w._batch_to_slot = torch.tensor(
        [4, 0, 3, 6, 8, 8, 8], dtype=torch.long, device=DEV
    )  # 8: the padding dummy
    w._dummy_slot = SLOTS - 1  # the built-in commit empties it after every length update
    w._ctx_block_tables = None
    w._ctx_keep = KEEP
    w._ctx_cols = COLS
    w._ctx_paged = False
    w._ctx_kv_buf = None
    w._ctx_page_table = None
    w._ctx_hoist = None
    w._kv_rewind_pending = False
    w._kv_rewind_amount = None
    w._kv_rewind_nc = None
    w._kv_rewind_bs = None
    w._ctx_k_buf = torch.zeros(SLOTS, L, REGION, NKV, HD, dtype=torch.bfloat16, device=DEV)
    w._ctx_v_buf = torch.zeros_like(w._ctx_k_buf)
    if not inplace:  # the shifted (compact) windowed arena: _compact_ctx_window, no offsets
        w._ctx_off = w._ctx_k_view = w._ctx_v_view = None
        w._ctx_k_buf = torch.zeros(SLOTS, L, COLS, NKV, HD, dtype=torch.bfloat16, device=DEV)
        w._ctx_v_buf = torch.zeros_like(w._ctx_k_buf)
        return w
    inplace = _dflash.WindowArenaInplace(relocate or arena_relocate.arena_relocate, RUNWAY, "test")
    if GPU:
        w._init_ctx_inplace(inplace, SLOTS, L, COLS, REGION, NKV, HD)
    else:  # _init_ctx_inplace's statements on the CPU (it allocates on "cuda" and asks about a capture)
        w._ctx_inplace, w._ctx_region = inplace, REGION
        w._ctx_off = torch.zeros(SLOTS, dtype=torch.long, device=DEV)
        rows = SLOTS * L * REGION - (L - 1) * REGION - COLS + 1
        size, stride = (rows, L, COLS, NKV, HD), (NKV * HD, REGION * NKV * HD, NKV * HD, HD, 1)
        w._ctx_k_view = w._ctx_k_buf.as_strided(size, stride)
        w._ctx_v_view = w._ctx_v_buf.as_strided(size, stride)
    w._ctx_off.copy_(torch.tensor([3, 0, 0, 15, 7, 0, 2, 0, 0], dtype=torch.long, device=DEV))
    return w


class Step:
    """One generation-only verify step's inputs in static buffers."""

    def __init__(self, num_gens=B):
        self.g = num_gens
        self.logits = torch.zeros((num_gens * (K + 1), VOCAB), dtype=torch.float32, device=DEV)
        self.draft = torch.zeros((num_gens * K,), dtype=torch.int32, device=DEV)
        self.captured = torch.zeros((num_gens * (K + 1), H), dtype=torch.bfloat16, device=DEV)
        self.spec = SimpleNamespace(
            is_cuda_graph=False,
            is_ragged_verify=False,
            is_all_greedy_sample=True,
            runtime_draft_len=K,
            hidden_size=H,
            draft_tokens=self.draft,
            get_hidden_states=lambda n: self.captured[:n],
        )

    def fill(self, seed):
        gen = torch.Generator().manual_seed(seed)
        tgt = torch.randint(0, VOCAB, (self.g, K + 1), generator=gen)
        logits = torch.randn((self.g * (K + 1), VOCAB), generator=gen)
        logits[torch.arange(self.g * (K + 1)), tgt.reshape(-1)] = 50.0
        self.logits.copy_(logits)
        drafts = tgt[:, :K].clone()
        cut = torch.randint(0, K + 1, (self.g,), generator=gen)
        for i in range(self.g):
            if cut[i] < K:
                drafts[i, cut[i]] = (drafts[i, cut[i]] + 1) % VOCAB
        self.draft.copy_(drafts.reshape(-1).to(torch.int32))
        self.captured.copy_(torch.randn(self.captured.shape, generator=gen).to(torch.bfloat16))


def run_step(w, drafter, step, attn, fold_step=None, hoist=False):
    """``_forward_impl``'s order on a generation-only step, from the acceptance to the restore."""
    g = step.g
    if fold_step is not None:
        w.__dict__["_d8_fold_step"] = fold_step
    if hoist:
        w._ctx_hoist = w._launch_ctx_hoist(drafter, step.spec, attn, g * (K + 1), 0, g)
        assert w._ctx_hoist is not None
    draft_tokens = step.draft.reshape(g, K)
    accepted, num_accepted = w._sample_and_accept_draft_tokens_base(
        step.logits, draft_tokens, 0, g, step.spec
    )
    w._prepare_attn_metadata_for_dflash(attn, step.spec)
    w._prepare_kv_for_draft_forward(attn, num_accepted, 0, g)
    seq_copy = attn._seq_lens_cuda
    inputs = w.prepare_1st_drafter_inputs(
        None, None, None, accepted, num_accepted, attn, step.spec, drafter, g * (K + 1)
    )
    w._join_ctx_hoist()
    seq_copy_after = seq_copy.clone()
    w._restore_attn_metadata_from_spec_dec(attn)
    if fold_step is not None:
        w.__dict__["_d8_fold_step"] = None
    out = dict(
        accepted=accepted,
        num_accepted=num_accepted,
        rewind=w._kv_rewind_amount,
        seq_copy=seq_copy_after,
    )
    for key in (
        "noise_embedding",
        "query_positions",
        "num_ctx_per_req",
        "ctx_cache_batch_idx",
        "first_prev_tokens",
    ):
        out[key] = inputs[key]
    return out


def live_columns(w):
    """Every slot's live arena columns [base, len) through the drafter's view (its window offset applied)."""
    out = []
    for s in range(SLOTS):
        n = int(w._ctx_len[s] - w._ctx_base[s])
        off = 0 if w._ctx_off is None else int(w._ctx_off[s])
        out.append(
            (w._ctx_k_buf[s, :, off : off + n].clone(), w._ctx_v_buf[s, :, off : off + n].clone())
        )
    return out


def assert_same(ref_w, w, ref_out, out, ref_attn, attn):
    for key in ref_out:
        assert torch.equal(out[key], ref_out[key]), key
    assert ref_out["accepted"].dtype == out["accepted"].dtype == torch.int32
    for name in ("_ctx_len", "_ctx_base", "_ctx_off"):
        a, b = getattr(w, name), getattr(ref_w, name)
        assert (a is None and b is None) or torch.equal(a, b), name
    # the padding dummy's slot is empty after every step, on both sides
    dummy = ref_w._dummy_slot
    assert int(w._ctx_len[dummy]) == 0 and int(w._ctx_base[dummy]) == 0
    assert w._ctx_off is None or int(w._ctx_off[dummy]) == 0
    for (rk, rv), (k, v) in zip(live_columns(ref_w), live_columns(w)):
        assert torch.equal(k, rk) and torch.equal(v, rv)
    assert torch.equal(attn.kv_lens_cuda, ref_attn.kv_lens_cuda)
    assert torch.equal(attn._seq_lens_cuda, ref_attn._seq_lens_cuda) and not attn._saved_tensors
    # after the restore the metadata holds its own buffers again (graph inputs are bound by address)
    assert (
        attn._seq_lens_cuda is attn._d8_seq_lens_cuda_buffer
        and attn._seq_lens is attn._d8_seq_lens_buffer
    )
    assert attn._seq_lens_cuda.data_ptr() == attn._d8_seq_lens_cuda_buffer.data_ptr()
    assert torch.equal(attn._seq_lens, ref_attn._seq_lens)
    assert int(w._ctx_len.max()) <= MAXCTX  # the whole-buffer clamp ran
    if (
        ref_w._force_accept_rng_counter is not None
    ):  # the forced-acceptance state advances as the built-in's
        assert torch.equal(w._force_accept_rng_counter, ref_w._force_accept_rng_counter)
        assert torch.equal(w._force_accept_rng_pool, ref_w._force_accept_rng_pool)


def fold_worker(rate, store=False, relocate=None, inplace=True):
    w = make_worker(rate, relocate, inplace)
    assert step_fold.install(w, verify_fold=True, store_fold=store) is True and w._fold_verify
    assert w._fold_store == store
    return w


@pytest.mark.parametrize("rate", [0.0, 2.0, 3.05])
@pytest.mark.parametrize("hoist", [False, True])
@pytest.mark.parametrize("store", [False, True])
def test_worker_fold_is_bitwise_the_builtin_eager(rate, hoist, store, monkeypatch):
    if not GPU:
        pytest.skip("the built-in prepare_1st_drafter_inputs allocates on cuda")
    if hoist:
        monkeypatch.setattr(_dflash, "_DRAFT_CTX_HOIST_SOURCE", "test")
    drafter = Drafter()
    moved = []

    def counting_relocate(k, v, slots, off, ncols, runway):
        moved.append(bool((off > runway).any()))
        return arena_relocate.arena_relocate(k, v, slots, off, ncols, runway)

    ref_w, w = make_worker(rate, counting_relocate), fold_worker(rate, store, counting_relocate)
    ref_attn, attn = make_meta(), make_meta()
    for seed in range(6):
        ref_step, step = Step(), Step()
        ref_step.fill(seed)
        step.fill(seed)
        ref_out = run_step(ref_w, drafter, ref_step, ref_attn, hoist=hoist)
        st = step_fold._Step(
            attn_metadata=attn, spec_metadata=step.spec, warmup=False, draft_model=drafter
        )
        out = run_step(w, drafter, step, attn, st, hoist=hoist)
        assert st.fold is not None and st.consumed == set(step_fold.FOLD_CONSUMERS)
        assert_same(ref_w, w, ref_out, out, ref_attn, attn)
        # the rewind the walk / built-in applies after the draft
        ref_w._apply_kv_rewind_after_draft(ref_attn, ref_step.spec)
        w._apply_kv_rewind_after_draft(attn, step.spec)
        assert torch.equal(attn.kv_lens_cuda, ref_attn.kv_lens_cuda)
    assert w._fold_verify_built
    assert any(moved)  # some step relocated a window
    assert bool(w.__dict__.get("_d8_store_engaged")) == store


@pytest.mark.parametrize("decline", ["warmup", "ragged", "paged"])
def test_worker_declines_run_the_builtin(decline):
    drafter = Drafter()
    ref_w, w = make_worker(3.05), fold_worker(3.05)
    ref_attn, attn = make_meta(), make_meta()
    ref_step, step = Step(), Step()
    ref_step.fill(5)
    step.fill(5)
    st = step_fold._Step(
        attn_metadata=attn,
        spec_metadata=step.spec,
        warmup=(decline == "warmup"),
        draft_model=drafter,
    )
    if decline == "ragged":
        # Only the fold's guard reads the flag here (the stand-in step has no ragged layout): it must not fold.
        step.spec.is_ragged_verify = True
        w.__dict__["_d8_fold_step"] = st
        assert not w._verify_fold_applies(
            st, step.logits, step.draft.reshape(B, K), 0, B, step.spec
        )
        return
    if decline == "paged":
        w._ctx_paged = True
        assert not w._fold_arena_ok()
        return
    if not GPU:
        pytest.skip("the built-in prepare_1st_drafter_inputs allocates on cuda")
    ref_out = run_step(ref_w, drafter, ref_step, ref_attn)
    out = run_step(w, drafter, step, attn, st)
    assert st.fold is None
    assert_same(ref_w, w, ref_out, out, ref_attn, attn)


def test_consumers_refuse_another_steps_tensors():
    drafter = Drafter()
    w = fold_worker(0.0)
    attn = make_meta()
    step = Step()
    step.fill(9)
    st = step_fold._Step(
        attn_metadata=attn, spec_metadata=step.spec, warmup=False, draft_model=drafter
    )
    w.__dict__["_d8_fold_step"] = st
    accepted, num_accepted = w._sample_and_accept_draft_tokens_base(
        step.logits, step.draft.reshape(B, K), 0, B, step.spec
    )
    assert st.fold is not None and w._kv_rewind_pending
    with pytest.raises(step_fold.FoldStateError):
        w._prepare_attn_metadata_for_dflash(make_meta(), step.spec)
    w._prepare_attn_metadata_for_dflash(attn, step.spec)
    with pytest.raises(step_fold.FoldStateError):
        w._prepare_kv_for_draft_forward(attn, num_accepted.clone(), 0, B)
    w._prepare_kv_for_draft_forward(attn, num_accepted, 0, B)
    with pytest.raises(step_fold.FoldStateError):
        w.prepare_1st_drafter_inputs(
            None, None, None, accepted.clone(), num_accepted, attn, step.spec, drafter, B * (K + 1)
        )
    w._restore_attn_metadata_from_spec_dec(attn)
    w.__dict__["_d8_fold_step"] = None


def test_forward_impl_refuses_an_untaken_fold(monkeypatch):
    drafter = Drafter()
    w = fold_worker(0.0)
    attn = make_meta()
    step = Step()
    step.fill(4)

    def forward(self, *a, **k):  # the acceptance only: the consumers never run
        self._sample_and_accept_draft_tokens_base(
            step.logits, step.draft.reshape(B, K), 0, B, step.spec
        )
        return "out"

    monkeypatch.setattr(_dflash.DFlashWorker, "_forward_impl", forward)
    with pytest.raises(step_fold.FoldStateError, match="not taken by"):
        w._forward_impl(None, None, None, None, attn, step.spec, drafter)


@pytest.mark.skipif(not GPU, reason="CUDA graphs need a device")
@pytest.mark.parametrize("rate", [0.0, 3.05])
@pytest.mark.parametrize("store", [False, True])
def test_worker_fold_graph_replay_is_bitwise_the_builtin(rate, store, monkeypatch):
    monkeypatch.setattr(_dflash, "_DRAFT_CTX_HOIST_SOURCE", "test")
    drafter = Drafter()
    ref_w, w = make_worker(rate), fold_worker(rate, store)
    ref_attn, attn = make_meta(), make_meta()
    # eager first on both (the kernel build, cuBLAS handles, the RNG pool), carrying identical state
    for seed in (200, 201):
        ref_step, step = Step(), Step()
        ref_step.fill(seed)
        step.fill(seed)
        run_step(ref_w, drafter, ref_step, ref_attn, hoist=True)
        st = step_fold._Step(
            attn_metadata=attn, spec_metadata=step.spec, warmup=False, draft_model=drafter
        )
        run_step(w, drafter, step, attn, st, hoist=True)
    step = Step()
    step.spec.is_cuda_graph = True
    step.fill(300)
    graph = torch.cuda.CUDAGraph()
    holder = {}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    snapshot = {
        n: getattr(w, n).clone()
        for n in ("_ctx_len", "_ctx_base", "_ctx_off", "_ctx_k_buf", "_ctx_v_buf")
    }
    kv0, counter0 = (
        attn.kv_lens_cuda.clone(),
        None if w._force_accept_rng_counter is None else w._force_accept_rng_counter.clone(),
    )
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            st = step_fold._Step(
                attn_metadata=attn, spec_metadata=step.spec, warmup=False, draft_model=drafter
            )
            holder["out"] = run_step(w, drafter, step, attn, st, hoist=True)
            holder["st"] = st
    torch.cuda.current_stream().wait_stream(stream)
    assert holder["st"].fold is not None
    for (
        n,
        v,
    ) in (
        snapshot.items()
    ):  # the capture ran nothing: put back what the Python side may have touched
        getattr(w, n).copy_(v)
    attn.kv_lens_cuda.copy_(kv0)
    if counter0 is not None:
        w._force_accept_rng_counter.copy_(counter0)
    for seed in range(301, 306):
        ref_step = Step()
        ref_step.fill(seed)
        step.fill(seed)
        ref_out = run_step(ref_w, drafter, ref_step, ref_attn, hoist=True)
        graph.replay()
        torch.cuda.synchronize()
        assert_same(ref_w, w, ref_out, holder["out"], ref_attn, attn)


def test_fold_build_leaves_the_global_rng_alone():
    """The fold's build (at the first eager sampler call, before the built-in's first forced draw)
    makes the forced-acceptance pool from its own seeded CPU generator: the global CPU / CUDA RNG states are unchanged
    and the pool is the built-in's, bit for bit."""
    drafter = Drafter()
    ref_w, w = make_worker(3.05), fold_worker(3.05)
    attn = make_meta()
    step = Step()
    step.fill(1)
    st = step_fold._Step(
        attn_metadata=attn, spec_metadata=step.spec, warmup=True, draft_model=drafter
    )
    w.__dict__["_d8_fold_step"] = st
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state() if GPU else None
    w._sample_tokens_for_batch(
        step.logits, step.spec, 0, B
    )  # the warmup's sampler call: builds the fold
    w.__dict__["_d8_fold_step"] = None
    assert w._fold_verify_built
    assert torch.equal(torch.get_rng_state(), cpu_state)
    if GPU:
        assert torch.equal(torch.cuda.get_rng_state(), cuda_state)
    ref_w._ensure_force_accept_rng_state(DEV)
    assert torch.equal(w._force_accept_rng_pool, ref_w._force_accept_rng_pool)
    assert int(w._force_accept_rng_counter) == int(ref_w._force_accept_rng_counter) == 0


@pytest.mark.parametrize("dummy", [False, True], ids=["no_dummy", "dummy_emptied"])
@pytest.mark.parametrize("g", [1, 5, 9])
def test_store_fold_op_is_bitwise_its_reference(g, dummy):
    """store_fold against the built-in store statements on the in-place arena (relocations included). With
    ``dummy_slot`` (its commit) one batch entry is the padding dummy, entering the step with a stale (non-empty)
    state: both empty it after the clamp, before the window advance."""
    gen = torch.Generator().manual_seed(40 + g)
    slots_n, layers, region, nkv, hd, keep, runway = 12, 2, 64, 2, 8, 40, 16
    slots = torch.randperm(slots_n - 1, generator=gen)[:g].to(torch.int64)
    # the arena's invariants: window phys = len - base <= keep, offset <= runway (region = keep + K + 1 + runway)
    ctx_len = torch.randint(50, 90, (slots_n,), generator=gen, dtype=torch.int64)
    base = ctx_len - torch.randint(30, keep + 1, (slots_n,), generator=gen, dtype=torch.int64)
    off = torch.randint(0, runway + 1, (slots_n,), generator=gen, dtype=torch.int64)
    ctx_len[slots_n - 1] = 10_001  # a slot outside the step, past max_ctx: the whole-buffer clamp
    dummy_slot = None
    if dummy:
        dummy_slot = int(slots[-1])  # one entry (a repeated dummy would race in both index writes)
        off[dummy_slot] = (
            runway  # stale: the store writes past the offset, the commit then empties the slot
        )
    t = lambda x: x.to(DEV)  # noqa: E731
    c = make_op_case(77 + g, g, "fractional", True, True, torch.int64, False)
    c.update(
        slots=t(slots),
        ctx_len=t(ctx_len),
        ctx_base=t(base),
        ctx_off=t(off),
        col_max=keep + K,
        max_ctx=10_000,
    )
    fold = verify_fold.dep8_verify_fold.reference(**clone_case(c))
    rows = g * (K + 1)
    k_new = (torch.randn((rows, layers, nkv, hd), generator=gen) * 4).to(torch.bfloat16)
    k_new[0, 0, 0, :3] = torch.tensor([float("inf"), float("nan"), -0.0])
    k_new[K, 0, 0, :4] = torch.tensor(
        [float("inf"), float("nan"), -3.0, -0.0]
    )  # row K: always masked (x 0)
    v_new = (torch.randn((rows, layers, nkv, hd), generator=gen)).to(torch.bfloat16)
    k_buf = (torch.randn((slots_n, layers, region, nkv, hd), generator=gen)).to(torch.bfloat16)
    v_buf = (torch.randn((slots_n, layers, region, nkv, hd), generator=gen)).to(torch.bfloat16)
    seq = torch.full((g + 3,), 3, dtype=torch.int32)
    state = [t(x) for x in (k_new, v_new, k_buf, v_buf, ctx_len, base, off, seq)]

    def run(fn, st):
        kn, vn, kb, vb, ln, bs, of, sq = [x.clone() for x in st]
        out = fn(
            kn,
            vn,
            kb,
            vb,
            fold.write_mask,
            fold.slot_flat,
            fold.col_flat,
            t(slots),
            fold.num_accepted_long,
            ln,
            bs,
            of,
            10_000,
            keep,
            runway,
            arena_relocate.arena_relocate,
            sq,
            K + 1,
            dummy_slot=dummy_slot,
        )
        return out, (kb, vb, ln, bs, of, sq)

    ref_out, ref_state = run(store_fold.dep8_store_fold.reference, state)
    out, got_state = run(store_fold.dep8_store_fold, state)
    assert torch.equal(out.num_ctx, ref_out.num_ctx) and torch.equal(out.vrows, ref_out.vrows)
    if dummy:
        assert int(ref_out.num_ctx[-1]) == 0  # the dummy entry attends no context
        assert all(int(x[dummy_slot]) == 0 for x in ref_state[2:5])  # len, base, off emptied
    for a, b in zip(got_state, ref_state):
        assert torch.equal(
            a.view(torch.int16) if a.dtype == torch.bfloat16 else a,
            b.view(torch.int16) if b.dtype == torch.bfloat16 else b,
        )


@pytest.mark.skipif(not GPU, reason="the built-in prepare_1st_drafter_inputs allocates on cuda")
def test_store_fold_declines_the_compact_window():
    """On the shifted (compact) windowed arena store_fold declines; the folded step is the built-in."""
    drafter = Drafter()
    ref_w, w = make_worker(3.05, inplace=False), fold_worker(3.05, store=True, inplace=False)
    ref_attn, attn = make_meta(), make_meta()
    for seed in range(3):
        ref_step, step = Step(), Step()
        ref_step.fill(seed)
        step.fill(seed)
        ref_out = run_step(ref_w, drafter, ref_step, ref_attn)
        st = step_fold._Step(
            attn_metadata=attn, spec_metadata=step.spec, warmup=False, draft_model=drafter
        )
        out = run_step(w, drafter, step, attn, st)
        assert st.fold is not None
        for key in ref_out:
            assert torch.equal(out[key], ref_out[key]), key
        assert torch.equal(w._ctx_len, ref_w._ctx_len) and torch.equal(w._ctx_base, ref_w._ctx_base)
    assert not w.__dict__.get("_d8_store_engaged")


def test_store_fold_declines_other_layouts_and_needs_verify_fold():
    """Paged arena, per-request block tables, no offsets -> _store_fold_takes False; store_fold
    without verify_fold is refused at install."""
    w = fold_worker(0.0, store=True)
    rows = torch.zeros((B * (K + 1), L, NKV, HD), dtype=torch.bfloat16, device=DEV)
    assert w._store_fold_takes(rows, rows.clone(), B)
    for attr, value in (
        ("_ctx_paged", True),
        ("_ctx_block_tables", torch.zeros(1)),
        ("_ctx_off", None),
    ):
        old = getattr(w, attr)
        setattr(w, attr, value)
        assert not w._store_fold_takes(rows, rows.clone(), B), attr
        setattr(w, attr, old)
    w2 = make_worker(0.0)
    with pytest.raises(ValueError, match="name verify_fold with it"):
        step_fold.install(w2, store_fold=True)
