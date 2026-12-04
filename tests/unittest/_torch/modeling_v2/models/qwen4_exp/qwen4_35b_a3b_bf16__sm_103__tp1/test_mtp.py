# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The target's one-model MTP-Eagle: the draft layer, the state a rejected draft leaves, and a
long prompt at depth 3, each against the built-in implementation.

* **The state after a rejected draft** (one GPU, no checkpoint): one verify step of the target's
  `SpeculativeRollback` over the target's pool shapes, with the target's own PLE and QSA index
  kernels writing every draft row, then the commit at random accepted counts. The PLE n-gram
  history and dilated-conv state, every attention layer's index-K plane and the position plane
  must hold exactly what the same kernels leave after the accepted rows alone. Both staging
  paths: a generation-only step's (`verify_step_setup`, the one-launch stage and commit) and a
  mixed step's (a context request beside the verify rows, the torch staging).
* **The draft layer against the built-in's MTP on the same weights** (one GPU, the cut
  checkpoint with its MTP module, `_helpers.write_cut_checkpoint`): MTP depth 1, eager (so every
  draft step runs in Python), the built-in (`modeling_v2="off"`) and the target
  (`modeling_v2="require"`). Every draft step's draft logits (the MTP layer's `shared_head`
  output) are recorded on both and compared row by row while the two runs' draft inputs are the
  same: the steps before the first whose preceding draft tokens or emitted tokens differ.
* **A long prompt at depth 3** (one GPU, the full checkpoint): a pass-key prompt above the QSA
  budget (2048 tokens), so the draft layer's attention selects sparsely, at the gates' options
  with MTP depth 3, the built-in (`off`) and the target (`require`). Both must retrieve the key
  and agree on the first greedy tokens, and the draft layer's sparse index scoring must have run
  on its own index plane. The reference is the built-in at the same depth: on free text above the
  budget the built-in's own MTP and non-speculative runs part at near-ties within the first few
  tokens, so only a decided continuation (the key) is held token for token.
"""

from __future__ import annotations

import copy
import json
import weakref

import pytest
import torch

from . import _helpers as H
from .test_forward import (
    _SHORT,
    _long_prompt,
    cut_dir,  # noqa: F401 -- the cut, by fixture name
)
from .test_routing import _CORE, _TARGET

_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="runs on a GPU")

#: The QSA indexer's budget: attention is dense up to it and sparse above it.
INDEXER_BUDGET = 2048

# ---------------------------------------------------- the state after a rejected draft ---

#: The target's PLE and QSA pool geometry (`pool.pool_geometry` of the checkpoint).
_HC_COUNT, _HIDDEN = 4, 2048
_STREAM = _HC_COUNT * _HIDDEN
_PLE_STATE_LEN = 9  # (ple_conv_kernel_size - 1) * ngram_size
_NGRAM_CONTEXT = 2  # ngram_size - 1
_PLE_DILATION = 3  # ngram_size
_TOKENS_PER_BLOCK = 32
_INDEX_HEAD_DIM = 128
_ATTENTION_LAYERS = 10
_COMPRESS_RATIO = 4
_MROPE_SECTION = (11, 11, 10)
_ROTARY_DIM = 64
_EPS = 1e-6
_PAD_SLOT_ID = -1
_EOS = 248044
_VOCAB = 248320
#: The checkpoint's PLE layer multipliers, over small stand-in head vocabularies (the table's
#: contents do not enter the pools).
_MULTIPLIERS = (23703573157769, 20109073645365, 8052911324071)
_NGRAM_HEADS = 16


def _slots(n, g):
    """`n` distinct state slots of a 3n-slot pool, scattered."""
    return torch.randperm(3 * n, generator=g)[:n].tolist()


class _Step:
    """One verify step over the target's pools: `n` generation requests of `p` rows, after a
    context request of `context` rows when `context` is set. Every tensor the kernels read,
    and copies of the pools before the step."""

    def __init__(self, n: int, p: int, context: int, seed: int):
        dev = torch.device("cuda")
        g = torch.Generator().manual_seed(seed)
        self.n, self.p, self.context = n, p, context
        num_ctx = 1 if context else 0
        batch = num_ctx + n
        slots = _slots(batch, g)
        self.si_all = torch.tensor(slots, dtype=torch.int32, device=dev)
        self.si_d = self.si_all[num_ctx:].clone()
        pool_slots = 3 * batch
        # The PLE pools: the n-gram id history and the dilated conv state.
        self.ngram = torch.randint(0, _VOCAB, (pool_slots, _NGRAM_CONTEXT), generator=g).to(dev)
        self.conv = torch.randn(pool_slots, _STREAM, _PLE_STATE_LEN, generator=g)
        self.conv = self.conv.to(torch.bfloat16).to(dev)
        # Each generation request continues a history of 37..250 tokens; the context request
        # starts at 0.
        starts = [0] * num_ctx + [int(x) for x in torch.randint(37, 250, (n,), generator=g)]
        lengths = [context] * num_ctx + [p] * n
        self.lengths = lengths
        rows = sum(lengths)
        self.rows, self.prefix = rows, context
        req, logical = [], []
        for r, (start, length) in enumerate(zip(starts, lengths)):
            req += [r] * length
            logical += list(range(start, start + length))
        self.req_idx = torch.tensor(req, dtype=torch.int32, device=dev)
        self.logical = torch.tensor(logical, dtype=torch.int64, device=dev)
        cols = -(-(max(s + n_ for s, n_ in zip(starts, lengths))) // _TOKENS_PER_BLOCK) + 1
        pages = batch * cols + 7
        self.block_table = torch.randperm(pages, generator=g)[: batch * cols]
        self.block_table = self.block_table.reshape(batch, cols).to(torch.int32).to(dev)
        # The trunk's index-K planes as the stock manager lays them out (one coalesced pool,
        # each layer's plane a page-strided view) and the shared position plane.
        pool = torch.randn(pages, _ATTENTION_LAYERS, _TOKENS_PER_BLOCK, 1, _INDEX_HEAD_DIM)
        self.index_pool = pool.to(torch.bfloat16).to(dev)
        self.planes = [self.index_pool[:, i] for i in range(_ATTENTION_LAYERS)]
        self.position = torch.randint(0, 5000, (pages, _TOKENS_PER_BLOCK, 3), generator=g)
        self.position = self.position.to(torch.int32).to(dev)
        # The step's inputs.
        self.input_ids = torch.randint(0, _VOCAB, (rows,), generator=g).to(torch.int32).to(dev)
        pos = self.logical.to(torch.int32)
        self.position_ids = torch.stack([pos, pos, pos]).reshape(3, 1, rows).contiguous()
        self.raw_k = [
            torch.randn(rows, 1, _INDEX_HEAD_DIM, generator=g).to(torch.bfloat16).to(dev)
            for _ in range(_ATTENTION_LAYERS)
        ]
        self.k_norm = (0.1 * torch.randn(_INDEX_HEAD_DIM, generator=g)).to(torch.bfloat16)
        self.k_norm = self.k_norm.to(dev)
        exponent = torch.arange(0, _ROTARY_DIM, 2, dtype=torch.float64)
        inv_freq = (1.0 / (1e7 ** (exponent / _ROTARY_DIM))).to(torch.float32)
        angles = torch.arange(8192, dtype=torch.float32).unsqueeze(1) * inv_freq.unsqueeze(0)
        self.cos_sin = torch.cat([torch.cos(angles), torch.sin(angles)], 1).contiguous().to(dev)
        # The PLE side path's operands at the checkpoint's widths, random.
        jitter = torch.randint(0, 50, (_NGRAM_HEADS,), generator=g)
        vocab = [1000 + 7 * h + int(x) for h, x in enumerate(jitter)]
        offsets = [sum(vocab[:h]) for h in range(_NGRAM_HEADS)]
        self.mult = torch.tensor(_MULTIPLIERS, dtype=torch.int64, device=dev)
        self.head_vocab = torch.tensor(vocab, dtype=torch.int64, device=dev)
        self.head_offs = torch.tensor(offsets, dtype=torch.int64, device=dev)
        table_rows = sum(vocab)
        self.table = torch.randn(table_rows, 128, generator=g).to(torch.bfloat16).to(dev)
        self.scale = torch.ones([1, 1, 1], dtype=torch.bfloat16, device=dev)

        def w(*shape, s=1.0):
            return (s * torch.randn(*shape, generator=g)).to(torch.bfloat16).to(dev)

        self.hc = w(rows, _STREAM)
        self.key = w(rows, _STREAM)
        self.value = w(rows, _HIDDEN)
        self.norms = [w(_STREAM, s=0.1) for _ in range(4)]
        self.conv_w = w(_STREAM, 1, 4, s=0.3)
        self.accepted = [int(x) for x in torch.randint(1, p + 1, (n,), generator=g)]
        # Before the step.
        self.ngram0, self.conv0 = self.ngram.clone(), self.conv.clone()
        self.index0, self.position0 = self.index_pool.clone(), self.position.clone()

    # --------------------------------------------------------------- the kernels ---

    def ple(self, ngram, conv, ids, si, carry, qsl, max_rows, conv_input=None, rows=None):
        """The target's PLE launches over `rows` (all of the step's by default)."""
        from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ple.ple_ngram_embed import (
            ple_ngram_embed,
        )
        from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_bf16__sm_103__tp1.ops.ple.ple_gate_conv_inject_norm import (  # noqa: E501
            ple_gate_conv_inject_norm,
        )

        sel = slice(None) if rows is None else rows
        ple_ngram_embed(
            ids,
            ngram,
            si,
            carry,
            qsl,
            self.table,
            self.scale,
            self.mult,
            self.head_vocab,
            self.head_offs,
            _EOS,
            max_rows,
        )
        nk, nq, nc, nn_ = self.norms
        ple_gate_conv_inject_norm(
            self.hc[sel].contiguous(),
            self.key[sel].contiguous(),
            self.value[sel].contiguous(),
            nk,
            nq,
            nc,
            self.conv_w,
            conv,
            si,
            qsl,
            nn_,
            _EPS,
            _HC_COUNT,
            1e-6,
            _PLE_DILATION,
            _PAD_SLOT_ID,
            max_rows,
            carry,
            conv_input=conv_input,
        )

    def index(self, plane_slot, rows=None):
        """The target's QSA index branch on one attention layer's plane over `rows`: the raw
        key and positions stored, every completed group compressed."""
        from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_paged_index_store import (  # noqa: E501
            qsa_paged_index_store,
        )
        from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_prefill_compress import (  # noqa: E501
            qsa_prefill_compress,
        )

        sel = slice(None) if rows is None else rows
        req, logical = self.req_idx[sel].contiguous(), self.logical[sel].contiguous()
        coords = torch.transpose(torch.reshape(self.position_ids, [3, -1]), 0, 1)[sel]
        plane = self.planes[plane_slot]
        qsa_paged_index_store(
            self.raw_k[plane_slot][sel].contiguous(),
            coords.contiguous(),
            plane,
            self.position,
            req,
            logical,
            self.block_table,
            _TOKENS_PER_BLOCK,
        )
        qsa_prefill_compress(
            logical_positions=logical,
            request_indices=req,
            block_table=self.block_table,
            index_cache=plane,
            position_cache=self.position,
            k_norm_weight=self.k_norm,
            cos_sin=self.cos_sin,
            eps=_EPS,
            tokens_per_block=_TOKENS_PER_BLOCK,
            compress_ratio=_COMPRESS_RATIO,
            mrope_section=_MROPE_SECTION,
        )


def _verify_step(step: _Step, fused_setup: bool) -> None:
    """The step as the targets run it: open the staging, the PLE launches with their staging,
    each attention layer's index branch after its staging, then the worker's commit."""
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.verify_step_setup import (
        verify_step_setup,
    )
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ssm.cu_seqlens_from_seq_lens import (
        cu_seqlens_from_seq_lens,
    )
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_bf16__sm_103__tp1.modeling import (  # noqa: E501
        SpeculativeRollback,
    )

    dev = step.input_ids.device
    rollback = SpeculativeRollback()
    rollback.set_index_planes(step.planes)
    num_ctx = 1 if step.context else 0
    seq_lens = torch.tensor(step.lengths, dtype=torch.int32, device=dev)
    if fused_setup:
        # DecodeTarget.forward: a generation-only verify step.
        assert not step.context
        _, qsl, slots, pages, within, index_old = verify_step_setup(
            step.position_ids,
            seq_lens,
            step.si_all,
            step.req_idx,
            step.logical,
            step.block_table,
            _TOKENS_PER_BLOCK,
            *rollback.index_planes,
        )
        rollback.begin_staged(
            num_gens=step.n,
            rows_per_gen=step.p,
            slots=slots,
            pages=pages,
            within=within,
            index_all=index_old,
        )
        carry, max_rows = None, step.p
    else:
        # PrefillTarget.prepare: the verify rows behind a context request.
        rollback.begin(
            num_contexts=num_ctx,
            prefix_tokens=step.prefix,
            num_gens=step.n,
            rows_per_gen=step.p,
            slots=step.si_d,
            request_indices=step.req_idx[step.prefix :],
            logical_positions=step.logical[step.prefix :],
            block_table=step.block_table,
            tokens_per_block=_TOKENS_PER_BLOCK,
        )
        qsl = cu_seqlens_from_seq_lens(seq_lens, torch.int64)
        carry = torch.tensor([False] * num_ctx + [True] * step.n, device=dev)
        max_rows = step.rows
    rollback.stage_ple_verify(step.ngram, step.conv, step.input_ids)
    conv_input = torch.empty_like(step.hc)
    step.ple(step.ngram, step.conv, step.input_ids, step.si_all, carry, qsl, max_rows, conv_input)
    rollback.stage_ple_conv_input(conv_input)
    for layer in range(_ATTENTION_LAYERS):
        rollback.stage_index(step.position)
        step.index(layer)
    accepted = torch.tensor([1] * num_ctx + step.accepted, dtype=torch.int32, device=dev)
    rollback.commit_speculative_states(accepted, step.si_all, num_ctx)


def _accepted_rows(step: _Step) -> list[int]:
    """The step's rows a non-speculative run would have written: the context request's and each
    generation request's accepted prefix."""
    rows = list(range(step.prefix))
    for s, a in enumerate(step.accepted):
        start = step.prefix + s * step.p
        rows += list(range(start, start + a))
    return rows


@_gpu
@pytest.mark.parametrize(
    "n, p, context, fused_setup",
    [(4, 2, 0, True), (4, 4, 0, True), (3, 4, 37, False)],
    ids=["mtp-decode", "mtp3-decode", "mtp3-mixed"],
)
def test_a_rejected_draft_leaves_the_accepted_prefix(n, p, context, fused_setup):
    """After a verify step whose drafts were partly rejected, the PLE pools, every index-K
    plane and the position plane hold what the same kernels leave after each request's
    accepted rows alone (and the context request's rows), bit for bit."""
    if tuple(torch.cuda.get_device_capability()) != (10, 3):
        pytest.skip("the target's kernels run on sm_103")
    step = _Step(n, p, context, seed=7 + p + context)
    assert any(a < p for a in step.accepted), "the seed rejects no draft"
    context_slot = step.si_all[0] if context else None
    _verify_step(step, fused_setup)
    torch.cuda.synchronize()

    # The QSA planes: the step's stores and compressions of the accepted rows only.
    expected = copy.copy(step)
    expected.index_pool, expected.position = step.index0.clone(), step.position0.clone()
    expected.planes = [expected.index_pool[:, i] for i in range(_ATTENTION_LAYERS)]
    rows = torch.tensor(_accepted_rows(step), dtype=torch.long, device=step.input_ids.device)
    for layer in range(_ATTENTION_LAYERS):
        expected.index(layer, rows)
    assert torch.equal(step.position, expected.position), "the position plane"
    for layer in range(_ATTENTION_LAYERS):
        assert torch.equal(step.planes[layer], expected.planes[layer]), f"index-K plane {layer}"

    # The PLE pools: each generation request's slot after its accepted rows alone, from the
    # pools before the step (a one-sequence decode launch of `a` rows).
    for s, a in enumerate(step.accepted):
        ngram, conv = step.ngram0.clone(), step.conv0.clone()
        start = step.prefix + s * step.p
        sel = torch.arange(start, start + a, device=step.input_ids.device)
        si = step.si_d[s : s + 1].clone()
        qsl = torch.tensor([0, a], dtype=torch.int64, device=si.device)
        step.ple(ngram, conv, step.input_ids[sel].contiguous(), si, None, qsl, a, rows=sel)
        slot = int(si[0])
        assert torch.equal(step.ngram[slot], ngram[slot]), f"request {s} (a={a}): n-gram history"
        assert torch.equal(step.conv[slot], conv[slot]), f"request {s} (a={a}): PLE conv state"
    if context_slot is not None:
        # The context request's slot is the forward's alone: the commit leaves it.
        ngram, conv = step.ngram0.clone(), step.conv0.clone()
        sel = torch.arange(0, context, device=step.input_ids.device)
        qsl = torch.tensor([0, context], dtype=torch.int64, device=sel.device)
        carry = torch.tensor([False], device=sel.device)
        si = step.si_all[:1].clone()
        step.ple(
            ngram, conv, step.input_ids[:context].contiguous(), si, carry, qsl, context, rows=sel
        )
        slot = int(context_slot)
        assert torch.equal(step.ngram[slot], ngram[slot]), "the context request's n-gram history"
        assert torch.equal(step.conv[slot], conv[slot]), "the context request's PLE conv state"


# ----------------------------------------------- the engines: the draft layer, on the cut ---

#: Draft depth and greedy tokens of the draft-layer comparison. At depth 1 an engine step emits
#: at most two tokens, so every request is still running at draft step `_DRAFT_STEPS - 1`.
_DRAFT_TOKENS = 16
_DRAFT_STEPS = (_DRAFT_TOKENS - 1) // 2

#: Draft-logit bounds, pooled over the compared rows (13 to 16 rows). The draft layer reads the
#: trunk's residual, which carries the cross-engine bf16 + MoE noise of `test_forward`. On the
#: release weights (GB300, 2026-12-03) the target measured p50 cosine 0.9978, min 0.9847, p50
#: relative difference 0.0705, max 0.219 and argmax agreement 9 of 13 against the built-in, while
#: the whole model's MTP acceptance matched it (depth 1: 1.8426 vs 1.8473; depth 3: 2.5691 vs
#: 2.5741 over 64 GSM8K prompts); the bounds sit outside that.
DRAFT_MIN_P50_COSINE = 0.995
DRAFT_MIN_COSINE = 0.95
DRAFT_MAX_P50_REL_DIFF = 0.10
DRAFT_MAX_REL_DIFF = 0.35
DRAFT_MIN_ARGMAX_AGREEMENT = 0.60


def _draft_options() -> dict:
    """The cut's options with MTP depth 1 and no CUDA graphs: every draft step runs in Python,
    where its head's output is recorded."""
    return H.cut_llm_options(
        speculative_config=dict(decoding_type="MTP", max_draft_len=1), cuda_graph_config=None
    )


def _recorder(rows: dict):
    """`on_model` for `run_llm`: record every draft step's draft logits (the MTP layer's
    `shared_head` output) on the host, row by row under the request each row is (the step's
    `attn_metadata.request_ids`, in batch order: the requests of one batch join the engine's
    steps as they arrive), for the built-in (an `nn.Module` head) and the target (a method of
    its `MTPLayer`) alike. `rows` maps a request id to its draft rows, one per draft step."""

    def record(attn_metadata, out) -> None:
        ids = list(attn_metadata.request_ids)
        assert len(ids) == out.shape[0], (ids, tuple(out.shape))
        for request, row in zip(ids, out.detach().float().cpu()):
            rows.setdefault(request, []).append(row)

    def attach(model) -> None:
        layer = model.draft_model.mtp_layers[0]
        head = layer.shared_head
        if isinstance(head, torch.nn.Module):
            head.register_forward_hook(lambda m, args, out: record(args[2], out))
            return

        def recorded(hidden_states, lm_head, attn_metadata, return_context_logits):
            out = head(hidden_states, lm_head, attn_metadata, return_context_logits)
            record(attn_metadata, out)
            return out

        layer.shared_head = recorded

    return attach


@_gpu
@pytest.mark.high_cuda_memory
def test_the_draft_layer_matches_the_builtin(cut_dir):  # noqa: F811
    """Every draft step's draft logits are the built-in MTP layer's within the bf16 + MoE
    tolerance, on the steps whose inputs the two runs share."""
    if tuple(torch.cuda.get_device_capability()) != (10, 3):
        pytest.skip("the target runs on sm_103")
    text = json.loads((cut_dir / "config.json").read_text())["text_config"]
    calls: dict[str, dict] = {"oracle": {}, "target": {}}
    runs = {}
    params = H.greedy_params(_DRAFT_TOKENS, context_logits=False, generation_logits=False)
    for name, mode in (("oracle", "off"), ("target", "require")):
        runs[name] = H.run_llm(
            cut_dir,
            mode,
            {"short": _SHORT},
            _DRAFT_TOKENS,
            _draft_options(),
            claim_cut=text if mode == "require" else None,
            params=params,
            on_model=_recorder(calls[name]),
        )
    from tensorrt_llm._torch.models.modeling_qwen4_exp import Qwen4ExpForConditionalGeneration

    assert runs["oracle"].implementation is Qwen4ExpForConditionalGeneration
    assert runs["target"].implementation is _TARGET
    batch = len(_SHORT)
    oracle_tokens = [c.token_ids for c in runs["oracle"].completions["short"]]
    target_tokens = [c.token_ids for c in runs["target"].completions["short"]]
    # Each engine's request ids rise in submission order: the r-th is prompt r. A request runs
    # its draft-extend step after its prefill, then one draft step an engine step.
    drafts = {}
    for name, by_request in calls.items():
        assert len(by_request) == batch, (name, sorted(by_request))
        drafts[name] = [by_request[request] for request in sorted(by_request)]
        for r, steps in enumerate(drafts[name]):
            assert len(steps) >= _DRAFT_STEPS, (name, r, len(steps))
    oracle_rows, target_rows, compared = [], [], [0] * batch
    for r in range(batch):
        for step in range(_DRAFT_STEPS):
            # Draft step `step` reads the same inputs on both runs when every earlier draft
            # token and the tokens emitted so far (at most 1 + 2 * step at depth 1) agree:
            # the acceptances, and so the rows the step continues from, then agree too.
            emitted = 1 + 2 * step
            if oracle_tokens[r][:emitted] != target_tokens[r][:emitted]:
                break
            previous = [int(drafts[name][r][step - 1].argmax()) for name in drafts] if step else []
            if previous and previous[0] != previous[1]:
                break
            oracle_rows.append(drafts["oracle"][r][step])
            target_rows.append(drafts["target"][r][step])
            compared[r] += 1
    assert sum(compared) >= batch, f"too few draft steps share their inputs: {compared}"
    agreement = H.row_agreement(torch.stack(oracle_rows), torch.stack(target_rows))
    report = f"draft logits over {compared} steps per request: {agreement}"
    print(report)
    assert agreement.p50_cosine >= DRAFT_MIN_P50_COSINE, report
    assert agreement.min_cosine >= DRAFT_MIN_COSINE, report
    assert agreement.p50_rel_diff <= DRAFT_MAX_P50_REL_DIFF, report
    assert agreement.max_rel_diff <= DRAFT_MAX_REL_DIFF, report
    assert agreement.argmax_agreement >= DRAFT_MIN_ARGMAX_AGREEMENT, report


# ------------------------------------- the engines: a long prompt at depth 3, full model ---

#: Greedy tokens of the long-prompt comparison, and how many of them must agree: the space and
#: the pass key's five digits (one token each) after the prompt's closing "The pass key is". The
#: free text after the key may part at a near-tie (measured: both runs agree on 8 tokens).
_LONG_TOKENS = 24
_MIN_AGREEING = 6
#: The pass key the long prompt hides in the middle of its log.
_PASS_KEY = "71432"


def _pass_key_prompt() -> str:
    """`test_forward`'s inventory log (about 3,000 tokens) with a pass key in its middle, ending
    where the key is the next thing to say: a continuation decided by the sparse draft and trunk
    attention reaching back past the QSA budget, not by a near-tie."""
    log, _ = _long_prompt().rsplit("\n\nQuestion:", 1)
    lines = log.split("\n")
    middle = len(lines) // 2
    lines.insert(middle, f"The pass key is {_PASS_KEY}. Remember it. {_PASS_KEY} is the pass key.")
    return "\n".join(lines) + "\n\nWhat is the pass key? The pass key is"


def _full_options(**overrides) -> dict:
    """The gates' options on the full checkpoint, with a KV budget that lets two engines run
    one after the other in one process."""
    options = copy.deepcopy(_CORE)
    options["kv_cache_config"] = dict(options["kv_cache_config"], free_gpu_memory_fraction=0.5)
    options.update(overrides)
    return options


class _DraftScores:
    """Wraps the target module's `qsa_paged_index_scores` while installed: counts the calls
    that score the draft layer's own index plane (the draft attention's sparse path)."""

    def __init__(self) -> None:
        from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_bf16__sm_103__tp1 import (  # noqa: E501
            modeling,
        )

        self.modeling = modeling
        self.scores = modeling.qsa_paged_index_scores
        self.core = None
        self.draft_calls = 0
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        draft = self.core()._draft_bound
        if draft is not None and kwargs["index_cache"] is draft.pools.index_cache:
            self.draft_calls += 1
        return self.scores(*args, **kwargs)

    def attach(self, model) -> None:
        """`on_model` for `run_llm`."""
        self.core = weakref.ref(model.model)
        self.modeling.qsa_paged_index_scores = self

    def detach(self) -> None:
        self.modeling.qsa_paged_index_scores = self.scores


@_gpu
@pytest.mark.high_cuda_memory
def test_mtp3_long_prompt_matches_the_builtin_greedy_output():
    """At MTP depth 3 a pass-key prompt above the QSA budget decodes the built-in's greedy
    tokens (the built-in at the same depth) and retrieves the key, and the draft layer scores
    its own index plane sparsely."""
    if tuple(torch.cuda.get_device_capability()) != (10, 3):
        pytest.skip("the target runs on sm_103")
    source = H.checkpoint_dir()
    if source is None:
        pytest.skip(f"{H.CHECKPOINT} is not under LLM_MODELS_ROOT")
    prompts = {"long": [_pass_key_prompt()]}
    options = _full_options(speculative_config=dict(decoding_type="MTP", max_draft_len=3))
    params = H.greedy_params(_LONG_TOKENS, context_logits=False, generation_logits=False)
    oracle = H.run_llm(source, "off", prompts, _LONG_TOKENS, options, params=params)
    scores = _DraftScores()
    try:
        target = H.run_llm(
            source, "require", prompts, _LONG_TOKENS, options, params=params, on_model=scores.attach
        )
    finally:
        scores.detach()
    assert target.implementation is _TARGET
    (ref,), (out,) = oracle.completions["long"], target.completions["long"]
    assert out.prompt_token_ids == ref.prompt_token_ids
    assert len(ref.prompt_token_ids) > INDEXER_BUDGET
    agreeing = next(
        (s for s, (a, b) in enumerate(zip(ref.token_ids, out.token_ids)) if a != b),
        _LONG_TOKENS,
    )
    report = (
        f"{agreeing}/{_LONG_TOKENS} greedy tokens agree on a {len(ref.prompt_token_ids)}-token "
        f"prompt; index scores: {scores.calls} calls, {scores.draft_calls} on the draft layer's "
        f"plane; built-in {ref.text!r}, target {out.text!r}"
    )
    print(report)
    assert scores.draft_calls > 0, f"the draft layer's attention stayed dense: {report}"
    assert _PASS_KEY in ref.text, f"the built-in did not retrieve the key: {ref.text!r}"
    assert _PASS_KEY in out.text, f"the target did not retrieve the key: {out.text!r}"
    assert agreeing >= _MIN_AGREEING, report
