# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The embedded DSpark worker drafts at the context step the block the generation path drafts from
the same state, and the request's first generation step verifies it."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.step_hooks import DECODE_COPY_PLAN
from tensorrt_llm._torch.models.modeling_dspark import (
    CompactTPArgmax,
    DSv4DSparkDraftModel,
    DSv4DSparkForCausalLM,
    dspark_attention_forward_batched,
)
from tensorrt_llm._torch.models.modeling_speculative import VanillaMarkov
from tensorrt_llm._torch.modules.embedding import Embedding, LMHead
from tensorrt_llm._torch.modules.mhc.hyper_connection import mHC
from tensorrt_llm._torch.modules.rms_norm import RMSNorm
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.speculative.dspark import DSparkSpecMetadata, DSv4DSparkWorker
from tensorrt_llm._torch.speculative.dspark_v41 import DSv41DSparkWorker
from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import ReusePolicy

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not IS_CUTLASS_DSL_AVAILABLE
    or get_sm_version() not in (100, 103, 107),
    reason="The DSpark draft kernels require an SM100, SM103 or SM107 GPU with CuTe DSL",
)

K = 5
WINDOW, HEAD_DIM, ROPE_DIM, HEADS, Q_RANK, GROUPS, O_RANK = 128, 512, 64, 8, 256, 8, 128
HIDDEN, CAPTURES, HC, VOCAB, MARKOV_RANK = 1024, 3, 4, 512, 256
PAGES = 3
# Past one window, so the prompt's last frame shares its window slot with an older one.
PROMPT = WINDOW + 3
REQUEST = 100


class _AttentionStageDraft(DSv4DSparkDraftModel):
    """The embedded V4.1 drafter with each stage reduced to its captured-context attention."""

    uses_lagged_pre = True

    def _forward_stage(self, stage, h, main_x, start_pos, freqs_cis, moe_input_ids, *args, **kw):
        stage_window, slots, valid_len = args
        attn = dspark_attention_forward_batched(
            mHC.collapse(h, kw["pre_mix"]),
            main_x,
            start_pos,
            stage_window,
            slots,
            valid_len,
            freqs_cis=freqs_cis,
            persist=True,
            rope_metadata=kw["rope_metadata"],
            ring_attention_metadata=kw["ring_attention_metadata"],
            block_tables=kw["page_tables"],
            capacities=kw["page_capacities"],
            **stage._dspark_attn,
            **self._attn_params,
        )
        return (h + attn.unsqueeze(-2)).contiguous(), kw["pre_mix"]


def _normal(gen, *shape, dtype=torch.bfloat16):
    return (torch.randn(*shape, generator=gen, device="cuda") * 0.05).to(dtype)


def _drafter(gen, reuses_tokens: bool) -> DSv4DSparkForCausalLM:
    """A one-stage drafter whose worker takes its greedy tokens (``LMHead``) or samples its logits."""
    stage = nn.Module()
    stage.main_proj = nn.Linear(CAPTURES * HIDDEN, HIDDEN, bias=False, dtype=torch.bfloat16)
    stage.main_norm = RMSNorm(hidden_size=HIDDEN, eps=1e-6, dtype=torch.bfloat16)
    stage.norm = RMSNorm(hidden_size=HIDDEN, eps=1e-6, dtype=torch.bfloat16)
    stage.hc_ffn = SimpleNamespace(collapse=mHC.collapse)
    stage.markov_head = VanillaMarkov(vocab_size=VOCAB, markov_rank=MARKOV_RANK)
    stage.confidence_head = None
    stage._dspark_attn = {
        "wq_a": _normal(gen, Q_RANK, HIDDEN),
        "q_norm_w": torch.ones(Q_RANK, dtype=torch.bfloat16, device="cuda"),
        "wq_b": _normal(gen, HEADS * HEAD_DIM, Q_RANK),
        "wkv": _normal(gen, HEAD_DIM, HIDDEN),
        "kv_norm_w": torch.ones(HEAD_DIM, dtype=torch.bfloat16, device="cuda"),
        "wo_a": _normal(gen, GROUPS * O_RANK, HEADS * HEAD_DIM // GROUPS),
        "wo_b": _normal(gen, HIDDEN, GROUPS * O_RANK),
        "attn_sink": _normal(gen, HEADS, dtype=torch.float32),
    }

    model = _AttentionStageDraft.__new__(_AttentionStageDraft)
    nn.Module.__init__(model)
    model.model_config = SimpleNamespace(mapping=Mapping())
    model.block_size = K
    model.num_stages = 1
    model.hc_mult = HC
    model.noise_token_id = VOCAB - 1
    model._attn_params = {
        "n_heads": HEADS,
        "head_dim": HEAD_DIM,
        "softmax_scale": HEAD_DIM**-0.5,
        "rope_head_dim": ROPE_DIM,
        "n_groups": GROUPS,
        "o_lora_rank": O_RANK,
        "window_size": WINDOW,
        "eps": 1e-6,
        "q_b_norm_enabled": False,
    }
    model._rope_theta = 10000.0
    model._freqs_cap = 1024
    model._freqs_table_cache = {}
    model._compact_tp_argmax = CompactTPArgmax()
    model._context_wkv_fp8 = None
    model._projection_gemm = None
    model.embed_tokens = Embedding(VOCAB, HIDDEN, dtype=torch.bfloat16)
    if reuses_tokens:
        model.lm_head = LMHead(VOCAB, HIDDEN, dtype=torch.bfloat16)
    else:
        model.lm_head = nn.Linear(HIDDEN, VOCAB, bias=False, dtype=torch.bfloat16)
    model.mtp_layers = nn.ModuleList([stage])
    model.cuda()
    stage.markov_head.to(torch.bfloat16)
    for weight in (
        model.embed_tokens.weight,
        model.lm_head.weight,
        stage.markov_head.markov_w1.weight,
        stage.markov_head.markov_w2.weight,
    ):
        weight.copy_(_normal(gen, *weight.shape))
    # Ternary weights over <= 256 entries: exact BF16 sums at any row count.
    stage.main_proj.weight.copy_(
        torch.randint(-1, 2, stage.main_proj.weight.shape, generator=gen, device="cuda")
    )
    stage.main_norm.weight.fill_(1)
    stage.norm.weight.fill_(1)
    model._pack_backfill_wkv_weights()

    draft = DSv4DSparkForCausalLM.__new__(DSv4DSparkForCausalLM)
    nn.Module.__init__(draft)
    draft.dspark_model = model
    draft.num_stages = 1
    draft._attn_params = model._attn_params
    assert draft.supports_greedy_token_reuse == reuses_tokens
    return draft


def _captured_rows(gen, rows: int) -> torch.Tensor:
    values = torch.randint(-1, 2, (rows, CAPTURES * HIDDEN), generator=gen, device="cuda")
    keep = torch.rand(rows, CAPTURES * HIDDEN, generator=gen, device="cuda").topk(256).indices
    mask = torch.zeros_like(values).scatter_(1, keep, 1)
    return (values * mask).bfloat16()


def _metadata() -> DSparkSpecMetadata:
    return DSparkSpecMetadata(
        max_draft_len=K,
        max_total_draft_tokens=K,
        spec_dec_mode=SpeculativeDecodingMode.DSPARK,
        max_num_requests=4,
        layers_to_capture=[0, 1, 2],
        hidden_size=HIDDEN,
        max_num_tokens=256,
        dtype=torch.bfloat16,
    )


def _worker(paged: bool, draft, metadata) -> DSv4DSparkWorker:
    """The V4 worker on rolling windows, or the V4.1 worker on the private draft pages the CSA2
    manager publishes for a new request."""
    config = SimpleNamespace(
        max_draft_len=K,
        spec_dec_mode=SpeculativeDecodingMode.DSPARK,
        enable_confidence_scheduling=False,
        enable_fused_confidence_scheduler=False,
        confidence_cost_table_path=None,
        confidence_calibration_path=None,
        use_rejection_sampling=False,
    )
    worker = (DSv41DSparkWorker if paged else DSv4DSparkWorker)(config, Mapping())
    worker.set_draft_model(draft)
    assert worker.drafts_context_requests()
    if paged:
        worker._lazy_init(draft, metadata)
        slot = worker._assign_slot(REQUEST, reset=False)
        worker._batch_to_slot[0] = slot
        worker._position_initialized[slot] = True
        rows = worker._batch_to_slot.shape[0]
        worker._draft_reuse_policy = ReusePolicy.PRIVATE
        worker._draft_kv_buffers = (
            torch.zeros(PAGES, 1, 1, WINDOW, HEAD_DIM, dtype=torch.bfloat16, device="cuda"),
        )
        worker._draft_block_tables = torch.full((rows, PAGES), -1, dtype=torch.int32, device="cuda")
        worker._draft_block_tables[0] = torch.arange(PAGES, dtype=torch.int32)
        worker._draft_capacities = torch.zeros(rows, dtype=torch.long, device="cuda")
        worker._draft_capacities[0] = PAGES * WINDOW
    return worker


def _step(
    worker, draft, metadata, positions, captured, target, *, drafts=None, draft_context=False
):
    """One target step of the request: its whole prompt without ``drafts``, else the window of its
    last token and ``drafts``. ``target`` holds the target's token at each verified row."""
    tokens = positions.numel()
    context = drafts is None
    metadata.request_ids = [REQUEST]
    metadata.num_generations = 0 if context else 1
    metadata.runtime_draft_len = K
    metadata.draft_tokens = None if context else drafts.to(torch.int32)
    metadata.context_draft_ids = frozenset({REQUEST}) if draft_context else frozenset()
    metadata.captured_hidden_states[:tokens].copy_(captured)
    metadata.prepare()
    attn_metadata = SimpleNamespace(
        num_seqs=1,
        num_contexts=int(context),
        num_ctx_tokens=tokens if context else 0,
        num_tokens=tokens,
        _seq_lens=torch.tensor([tokens], dtype=torch.int32),
    )
    return worker.forward(
        torch.zeros(tokens, dtype=torch.int32, device="cuda"),
        positions.view(1, -1),
        None,
        F.one_hot(target.cuda(), VOCAB).float(),
        attn_metadata,
        metadata,
        draft,
    )


def _assert_same_history(worker, reference, paged: bool) -> None:
    slot, reference_slot = worker._req_to_slot[REQUEST], reference._req_to_slot[REQUEST]
    assert worker._ctx_len[slot].item() == reference._ctx_len[reference_slot].item()
    assert worker._valid_len[slot].item() == reference._valid_len[reference_slot].item()
    if paged:
        for pool, reference_pool in zip(worker._draft_kv_buffers, reference._draft_kv_buffers):
            assert torch.equal(pool, reference_pool)
    else:
        assert torch.equal(worker._kv_windows[slot], reference._kv_windows[reference_slot])


@pytest.mark.parametrize("paged", [False, True], ids=["v4_window_logits", "v41_pages_tokens"])
@torch.inference_mode()
def test_context_step_drafts_the_generation_steps_block(paged):
    gen = torch.Generator(device="cuda").manual_seed(0)
    draft = _drafter(gen, reuses_tokens=paged)
    captured = _captured_rows(gen, PROMPT + K + 1)
    prompt_rows, step_rows = captured[:PROMPT], captured[PROMPT:]
    positions = torch.arange(PROMPT + K + 1, dtype=torch.int32, device="cuda")
    first = torch.tensor([7])

    metadata = _metadata()
    worker = _worker(paged, draft, metadata)
    # Under the latency-bound target's copy plan, as the engine runs a context step.
    copier = device_copy.DeviceCopier(
        DECODE_COPY_PLAN, torch.device("cuda", torch.cuda.current_device())
    )
    with device_copy.active(copier):
        drafted = _step(
            worker, draft, metadata, positions[:PROMPT], prompt_rows, first, draft_context=True
        )

    # Reference: rewind the prompt's last token and run it as a generation step with rejected placeholders.
    reference_metadata = _metadata()
    reference = _worker(paged, draft, reference_metadata)
    placeholders = _step(
        reference, draft, reference_metadata, positions[:PROMPT], prompt_rows, first
    )
    assert not placeholders["next_draft_tokens"].any()
    slot = reference._req_to_slot[REQUEST]
    reference._ctx_len[slot] -= 1
    reference._valid_len[slot] -= 1
    generated = _step(
        reference,
        draft,
        reference_metadata,
        positions[PROMPT - 1 : PROMPT + K],
        torch.cat((prompt_rows[-1:], step_rows[:K])),
        torch.cat((first, torch.zeros(K, dtype=torch.long))),
        drafts=placeholders["next_draft_tokens"][0],
    )
    assert generated["new_tokens_lens"].tolist() == [1]
    drafts = drafted["next_draft_tokens"][0]
    assert drafts.any()
    assert torch.equal(drafted["next_draft_tokens"], generated["next_draft_tokens"])
    assert torch.equal(drafted["next_new_tokens"], generated["next_new_tokens"])
    _assert_same_history(worker, reference, paged)

    # The first generation step verifies the drafted block; the target agrees with all of it.
    target = torch.cat((drafts.long().cpu(), first))
    window = positions[PROMPT : PROMPT + K + 1]
    verified = _step(worker, draft, metadata, window, step_rows, target, drafts=drafts)
    followed = _step(reference, draft, reference_metadata, window, step_rows, target, drafts=drafts)
    assert verified["new_tokens_lens"].tolist() == [K + 1]
    assert verified["new_tokens"][0].tolist() == target.tolist()
    for name in ("new_tokens", "new_tokens_lens", "next_draft_tokens", "next_new_tokens"):
        assert torch.equal(verified[name], followed[name]), name
    _assert_same_history(worker, reference, paged)
