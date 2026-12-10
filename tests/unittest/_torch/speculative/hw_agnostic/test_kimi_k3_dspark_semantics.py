# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3 DSpark drafter-forward semantics (MR A).

Validates the weights-independent dspark math against a port of the
DeepSpec reference (github.com/deepseek-ai/DeepSpec):
  - vanilla Markov intra-block logit bias (deepspec/modeling/dspark/
    markov_head.py VanillaMarkov, greedy chain of sample_block_tokens),
  - the shift_label output convention (block slot j predicts draft token
    j+1; deepspec/eval/dspark/draft_ops.py build_dspark_proposal),
  - sliding-window attention on 'sliding_attention' draft layers
    (HF flash translation: window_size = (w-1, w-1), non-causal),
and the no-regression property: a dflash_config WITHOUT dspark fields
resolves to the exact pre-dspark behavior (slots 1..K, no window, no
Markov bias). CPU-only where possible; the tiny end-to-end block-decode
parity test needs CUDA + flash_attn and is skip-guarded.

Confidence-scheduled verification is MR B: here we only check that
confidence_proj weights load without being used.
"""

import math
import re
from types import SimpleNamespace
from typing import Optional

import pytest
import torch
import torch.nn.functional as F
from _torch.helpers import dspark_markov_chain_logits_reference

from tensorrt_llm._torch.models.modeling_dflash import DFlashForCausalLM, dspark_layer_window_size
from tensorrt_llm._torch.models.modeling_dspark import GQADSparkForCausalLM
from tensorrt_llm._torch.models.modeling_speculative import dspark_markov_step_bias
from tensorrt_llm._torch.pyexecutor import input_commit
from tensorrt_llm._torch.speculative.dflash import dflash_draft_slot_ids

needs_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="drafter module construction needs CUDA"
)


def _has_absorbed_mla_kernel() -> bool:
    """SM100-family only: trtllm-gen has no absorbed-MLA decode below it.

    This directory is mapped to the CPU and H100 stages, so a plain
    torch.cuda.is_available() gate sends the paged variant to sm90, where the
    kernel does not exist -- it either raises inside flashinfer or falls back
    to eager and trips the branch assertion. Either way the failure is about
    the stage, not the code.
    """
    if not torch.cuda.is_available():
        return False
    from tensorrt_llm._utils import is_sm_100f

    return is_sm_100f()


needs_absorbed_mla = pytest.mark.skipif(
    not _has_absorbed_mla_kernel(),
    reason="paged absorbed-MLA decode needs an SM100-family GPU",
)

# ---------------------------------------------------------------------------
# Reference: line-for-line port of DeepSpec VanillaMarkov
# (deepspec/modeling/dspark/markov_head.py) at temperature 0.
# ---------------------------------------------------------------------------


class _RefVanillaMarkov:
    def __init__(self, markov_w1: torch.Tensor, markov_w2: torch.Tensor):
        # markov_w1: nn.Embedding(vocab, rank).weight  -> [vocab, rank]
        # markov_w2: nn.Linear(rank, vocab, bias=False).weight -> [vocab, rank]
        self.w1 = markov_w1
        self.w2 = markov_w2

    def compute_step_bias(self, token_ids: torch.Tensor) -> torch.Tensor:
        # markov_w2(markov_w1(ids))
        return F.linear(F.embedding(token_ids.long(), self.w1), self.w2)

    def sample_block_tokens(self, base_logits: torch.Tensor, first_prev_token_ids: torch.Tensor):
        """Greedy (temperature 0) reference chain."""
        sampled, corrected = [], []
        prev = first_prev_token_ids.long()
        for step in range(base_logits.shape[1]):
            step_logits = base_logits[:, step, :] + self.compute_step_bias(prev)
            corrected.append(step_logits.unsqueeze(1))
            nxt = torch.argmax(step_logits, dim=-1)
            sampled.append(nxt)
            prev = nxt
        return torch.stack(sampled, dim=1), torch.cat(corrected, dim=1)


VOCAB, RANK, B, K = 512, 16, 3, 7


def _random_markov(seed=1234, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    w1 = torch.randn(VOCAB, RANK, generator=g, dtype=dtype)
    w2 = torch.randn(VOCAB, RANK, generator=g, dtype=dtype)
    base = torch.randn(B, K, VOCAB, generator=g, dtype=dtype)
    anchor = torch.randint(0, VOCAB, (B,), generator=g)
    return w1, w2, base, anchor


def test_markov_step_bias_formula():
    """bias over vocab = markov_w1[prev] @ markov_w2.T (both [vocab, rank])."""
    w1, w2, _, anchor = _random_markov()
    bias = dspark_markov_step_bias(anchor, w1, w2)
    expected = w1[anchor] @ w2.T
    torch.testing.assert_close(bias, expected)


def test_markov_chain_matches_deepspec_reference():
    """Corrected block logits and the greedy token chain match the ported
    DeepSpec VanillaMarkov.sample_block_tokens bitwise (same dtype/ops)."""
    w1, w2, base, anchor = _random_markov()
    ref_tokens, ref_logits = _RefVanillaMarkov(w1, w2).sample_block_tokens(base, anchor)

    out = dspark_markov_chain_logits_reference(base, anchor, w1, w2)
    assert torch.equal(out, ref_logits)
    # Greedy per-position argmax of the corrected logits reproduces the
    # reference sequentially-sampled chain (what sample_draft_tokens does).
    assert torch.equal(torch.argmax(out, dim=-1), ref_tokens)


def test_markov_chain_empty_block_is_noop():
    w1, w2, base, anchor = _random_markov()
    empty = base[:, :0, :]
    assert dspark_markov_chain_logits_reference(empty, anchor, w1, w2) is empty


def test_markov_chain_sharded_matches_full_vocab():
    """The DFlashWorker TP path — every rank runs the chain on its
    contiguous markov_w2/logits vocab shard, chained through a global
    argmax over all shards — reassembles to the full-vocab chain."""
    w1, w2, base, anchor = _random_markov()
    full = dspark_markov_chain_logits_reference(base, anchor, w1, w2)

    tp = 4
    shard_w = VOCAB // tp
    shards = [slice(r * shard_w, (r + 1) * shard_w) for r in range(tp)]

    # Lockstep emulation: per-rank shard bias, "TP gather" = global argmax
    # across the concatenated shards (what greedy_sample_draft_with_tp_gather
    # computes), returning full-vocab ids for the next markov_w1 lookup.
    prev = anchor.long()
    rank_outputs = [[] for _ in range(tp)]
    for i in range(K):
        step_shards = []
        for r, sl in enumerate(shards):
            bias = dspark_markov_step_bias(prev, w1, w2[sl])
            step = base[:, i, sl] + bias
            rank_outputs[r].append(step)
            step_shards.append(step)
        prev = torch.argmax(torch.cat(step_shards, dim=-1), dim=-1)

    reassembled = torch.cat([torch.stack(rank_outputs[r], dim=1) for r in range(tp)], dim=-1)
    torch.testing.assert_close(reassembled, full)


# ---------------------------------------------------------------------------
# shift_label slot convention
# ---------------------------------------------------------------------------


def test_slot_ids_plain_dflash_matches_old_formula():
    """No-regression: shift_label off reproduces the previous inline
    formula (mask slots 1..K)."""
    num_gens, block, k = 3, 8, 7
    ids = dflash_draft_slot_ids(num_gens, block, k, False, device="cpu")
    bases = torch.arange(num_gens, dtype=torch.long) * block
    offs = torch.arange(k, dtype=torch.long)
    old = (bases.unsqueeze(1) + 1 + offs.unsqueeze(0)).flatten()
    assert torch.equal(ids, old)


def test_slot_ids_shift_label_uses_anchor_slot():
    """DSpark shift_label: slots 0..K-1; slot 0 (anchor token slot)
    predicts the first draft token (DeepSpec build_dspark_proposal reads
    block_hidden[:, :block_size])."""
    ids = dflash_draft_slot_ids(2, 8, 8, True, device="cpu")
    assert ids.tolist() == list(range(8)) + [8 + j for j in range(8)]
    # With shift_label, K == block_size stays in range (plain would not).
    assert ids.max().item() == 2 * 8 - 1


# ---------------------------------------------------------------------------
# SWA window convention
# ---------------------------------------------------------------------------


def test_swa_window_conventions():
    sliding = ["sliding_attention", "full_attention"]
    # HF flash translation: window_size = (w-1, w-1) on sliding layers.
    assert dspark_layer_window_size(True, 1024, sliding, 0) == (1023, 1023)
    assert dspark_layer_window_size(True, 1024, sliding, 1) == (-1, -1)
    # use_swa off -> flash-attn default regardless of layer_types.
    assert dspark_layer_window_size(False, 1024, sliding, 0) == (-1, -1)
    # No layer_types declared + use_swa -> window on every layer.
    assert dspark_layer_window_size(True, 8, None, 0) == (7, 7)


# ---------------------------------------------------------------------------
# Tiny end-to-end drafter: config parsing, weight loading, block-decode
# parity vs an eager bf16 reference (needs CUDA + flash_attn).
# ---------------------------------------------------------------------------

TINY = dict(
    architectures=["DFlashDraftModel"],
    model_type="qwen3",
    block_size=4,
    hidden_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    # 128 = the real K3 drafter head_dim; small head dims are rejected by
    # the fusedQKNormRope kernel the bf16 block decode uses.
    head_dim=128,
    intermediate_size=128,
    hidden_act="silu",
    rms_norm_eps=1e-6,
    vocab_size=VOCAB,
    max_position_embeddings=2048,
    rope_theta=10000.0,
    rope_scaling=None,
    attention_bias=False,
    torch_dtype="bfloat16",
    num_target_layers=4,
    tie_word_embeddings=False,
)

SWA_WINDOW = 8
CTX_LEN = 24  # > SWA_WINDOW so the window binds
NUM_CAPTURE = 2


def _tiny_config(
    dspark: bool, *, published_spelling: bool = False, mask_token_id: Optional[int] = VOCAB - 2
):
    """Tiny drafter config.

    ``published_spelling`` reproduces the two public K3 DSpark checkpoints
    (RadixArk, Inferact): the head switches sit at the TOP level, the
    confidence flag is ``enable_confidence_head``, and neither ``shift_label``
    nor ``projector_type`` is declared at all -- shift_label rides on the
    DSpark default. Reading only ``dflash_config`` resolves markov_rank to 0
    there, which drops the heads without raising.
    """
    from transformers import Qwen3Config

    cfg = dict(TINY)
    dflash = {"target_layer_ids": [0, 1]}
    if mask_token_id is not None:
        dflash["mask_token_id"] = mask_token_id
    if dspark and published_spelling:
        cfg.update(
            markov_rank=RANK,
            markov_head_type="vanilla",
            enable_confidence_head=True,
            confidence_head_with_markov=True,
        )
        cfg["dflash_config"] = dflash
        return Qwen3Config.from_dict(cfg)
    if dspark:
        dflash.update(
            projector_type="dspark",
            causal=False,
            use_swa=True,
            swa_window_size=SWA_WINDOW,
            shift_label=True,
            markov_rank=RANK,
            markov_head_type="vanilla",
            use_confidence_head=True,
        )
        cfg["layer_types"] = ["sliding_attention"] * cfg["num_hidden_layers"]
        cfg["sliding_window"] = SWA_WINDOW
    cfg["dflash_config"] = dflash
    return Qwen3Config.from_dict(cfg)


def _tiny_weights(seed=7, *, published_head_keys=False):
    """Tiny drafter weights.

    ``published_head_keys`` names the head tensors the way both public
    checkpoints ship them -- after the submodules that own them -- instead of
    the bare spellings the DSv4 stage weights use.
    """
    g = torch.Generator().manual_seed(seed)

    def rnd(*shape):
        return (torch.randn(*shape, generator=g) * 0.05).to(torch.bfloat16)

    h, inter = TINY["hidden_size"], TINY["intermediate_size"]
    nh, nkv, hd = (TINY["num_attention_heads"], TINY["num_key_value_heads"], TINY["head_dim"])
    head = {
        "markov_w1.weight": rnd(VOCAB, RANK),
        "markov_w2.weight": rnd(VOCAB, RANK),
        "confidence_proj.weight": rnd(1, h + RANK),
        "confidence_proj.bias": rnd(1),
    }
    if published_head_keys:
        head = {
            "markov_head.markov_w1.weight": head["markov_w1.weight"],
            "markov_head.markov_w2.weight": head["markov_w2.weight"],
            "confidence_head.proj.weight": head["confidence_proj.weight"],
            "confidence_head.proj.bias": head["confidence_proj.bias"],
        }
    w = {
        "fc.weight": rnd(h, h * NUM_CAPTURE),
        "hidden_norm.weight": rnd(h) + 1.0,
        "norm.weight": rnd(h) + 1.0,
        **head,
    }
    for i in range(TINY["num_hidden_layers"]):
        p = f"layers.{i}."
        w[p + "self_attn.q_proj.weight"] = rnd(nh * hd, h)
        w[p + "self_attn.k_proj.weight"] = rnd(nkv * hd, h)
        w[p + "self_attn.v_proj.weight"] = rnd(nkv * hd, h)
        w[p + "self_attn.o_proj.weight"] = rnd(h, nh * hd)
        w[p + "self_attn.q_norm.weight"] = rnd(hd) + 1.0
        w[p + "self_attn.k_norm.weight"] = rnd(hd) + 1.0
        w[p + "input_layernorm.weight"] = rnd(h) + 1.0
        w[p + "post_attention_layernorm.weight"] = rnd(h) + 1.0
        w[p + "mlp.gate_proj.weight"] = rnd(inter, h)
        w[p + "mlp.up_proj.weight"] = rnd(inter, h)
        w[p + "mlp.down_proj.weight"] = rnd(h, inter)
    return w


def _build_drafter(
    dspark: bool,
    weights,
    *,
    published_spelling: bool = False,
    dflash_attention_backend: str = "VANILLA",
    mask_token_id: Optional[int] = VOCAB - 2,
):
    from tensorrt_llm._torch.model_config import ModelConfig

    model_config = ModelConfig(
        pretrained_config=_tiny_config(
            dspark, published_spelling=published_spelling, mask_token_id=mask_token_id
        ),
        attn_backend="TRTLLM",
    )
    # The DSpark head set lives in the DSpark drafter, not in the DFlash base.
    drafter_cls = GQADSparkForCausalLM if dspark else DFlashForCausalLM
    drafter = drafter_cls(model_config, dflash_attention_backend=dflash_attention_backend).to(
        "cuda"
    )
    # Drop dspark head tensors for the plain drafter (schema without them).
    if not dspark:
        weights = {k: v for k, v in weights.items() if not k.startswith(("markov_", "confidence_"))}
    drafter.load_weights(dict(weights))
    return drafter


def _rms(x, w, eps=1e-6):
    # fp32 accumulation, x's dtype out -- the same contract as trtllm's RMSNorm.
    # Returning fp32 unconditionally would silently upcast a bf16 reference at
    # the first norm and make every downstream matmul fp32.
    xf = x.float()
    return ((xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)) * w.float()).to(x.dtype)


def _rope(x, positions, theta=10000.0):
    # NeoX half-split convention, matching RotaryEmbedding(is_neox=True).
    # x: [T, heads, hd]; positions: [T]
    hd = x.shape[-1]
    inv = 1.0 / theta ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd)
    ang = positions.double().unsqueeze(-1) * inv  # [T, hd/2]
    cos = ang.cos().to(x.dtype).unsqueeze(1)
    sin = ang.sin().to(x.dtype).unsqueeze(1)
    x1, x2 = x[..., : hd // 2], x[..., hd // 2 :]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def _reference_block_decode(weights, captured, noise_embed, use_swa, causal=False):
    """Eager bf16 port of the DeepSpec dspark block decode
    (Qwen3DSparkDecoderLayer stack over [context ; draft block]).

    bf16 matches the drafter, so the comparison measures the algorithm rather
    than the dtype; torch keeps fp32 accumulation inside its bf16 matmuls.

    ``use_swa`` windows both sides of the query (the DeepSpec convention);
    ``causal`` with it is the speculators convention of a causal sliding
    window: a query at position p attends the keys in (p - SWA_WINDOW, p].
    """
    bf16 = torch.bfloat16
    w = {k: v.to(bf16) for k, v in weights.items()}
    nh, nkv, hd = (TINY["num_attention_heads"], TINY["num_key_value_heads"], TINY["head_dim"])
    ctx = captured.shape[0]
    blk = noise_embed.shape[0]
    ctx_pos = torch.arange(ctx, dtype=torch.long)
    q_pos = torch.arange(ctx, ctx + blk, dtype=torch.long)
    all_pos = torch.cat([ctx_pos, q_pos])

    # Target feature projection: hidden_norm(fc(captured)); constant across
    # layers, no input_layernorm on the context path (generic DFlash).
    ctx_feat = _rms(captured.to(bf16) @ w["fc.weight"].T, w["hidden_norm.weight"])

    hs = noise_embed.to(bf16)
    for i in range(TINY["num_hidden_layers"]):
        p = f"layers.{i}."
        h = _rms(hs, w[p + "input_layernorm.weight"])
        q = (h @ w[p + "self_attn.q_proj.weight"].T).view(blk, nh, hd)
        k_ctx = (ctx_feat @ w[p + "self_attn.k_proj.weight"].T).view(ctx, nkv, hd)
        k_noise = (h @ w[p + "self_attn.k_proj.weight"].T).view(blk, nkv, hd)
        v_ctx = (ctx_feat @ w[p + "self_attn.v_proj.weight"].T).view(ctx, nkv, hd)
        v_noise = (h @ w[p + "self_attn.v_proj.weight"].T).view(blk, nkv, hd)
        k = torch.cat([k_ctx, k_noise], dim=0)
        v = torch.cat([v_ctx, v_noise], dim=0)
        q = _rms(q, w[p + "self_attn.q_norm.weight"])
        k = _rms(k, w[p + "self_attn.k_norm.weight"])
        q = _rope(q, q_pos)
        k = _rope(k, all_pos)
        # GQA expand
        rep = nh // nkv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        scores = torch.einsum("qhd,khd->hqk", q, k) / hd**0.5
        if use_swa:
            dist = q_pos.unsqueeze(1) - all_pos.unsqueeze(0)
            hidden_keys = (dist > SWA_WINDOW - 1) | (dist < (0 if causal else 1 - SWA_WINDOW))
            scores = scores.masked_fill(hidden_keys.unsqueeze(0), float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        o = torch.einsum("hqk,khd->qhd", attn, v).reshape(blk, nh * hd)
        hs = hs + o @ w[p + "self_attn.o_proj.weight"].T
        h2 = _rms(hs, w[p + "post_attention_layernorm.weight"])
        gate = h2 @ w[p + "mlp.gate_proj.weight"].T
        up = h2 @ w[p + "mlp.up_proj.weight"].T
        hs = hs + (F.silu(gate) * up) @ w[p + "mlp.down_proj.weight"].T
    return _rms(hs, w["norm.weight"])


def _has_flash_attn():
    try:
        import flash_attn  # noqa: F401

        return True
    except ImportError:
        return False


needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or not _has_flash_attn(),
    reason="tiny block-decode parity needs CUDA + flash_attn",
)


@needs_gpu
def test_dspark_drafter_loads_head_weights_and_parses_config():
    weights = _tiny_weights()
    drafter = _build_drafter(True, weights)
    assert drafter._dspark_shift_label and drafter._use_swa
    assert drafter._swa_window == SWA_WINDOW
    assert drafter._layer_windows == [(SWA_WINDOW - 1, SWA_WINDOW - 1)] * 2
    assert drafter.has_markov_head
    torch.testing.assert_close(drafter.markov_w1.cpu(), weights["markov_w1.weight"])
    torch.testing.assert_close(drafter.markov_w2.cpu(), weights["markov_w2.weight"])
    # Confidence weights loaded for MR B, but never consumed here.
    torch.testing.assert_close(
        drafter.confidence_proj_weight.cpu(), weights["confidence_proj.weight"]
    )
    assert drafter.confidence_proj_bias is not None


@needs_gpu
def test_gqa_dspark_keeps_its_trained_mask_row_over_the_target_embedding():
    """The GQA drafter takes the target's embedding (load_weights_from_target_model), but a checkpoint that ships its
    own embedding trained the mask token's row, which the target's embedding does not have. The drafter keeps that row
    as ``mask_token_embedding``, and the worker's noise block puts it in every masked slot; slot 0 stays the bonus
    token's embedding from the shared lookup.
    """
    h = TINY["hidden_size"]
    weights = _tiny_weights()
    g = torch.Generator().manual_seed(23)
    weights["embed_tokens.weight"] = (torch.randn(VOCAB, h, generator=g) * 0.05).to(torch.bfloat16)
    drafter = _build_drafter(True, weights)
    target_embed = torch.nn.Embedding(VOCAB, h).to("cuda", torch.bfloat16)
    target = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=target_embed),
        lm_head=torch.nn.Linear(h, VOCAB, bias=False),
    )
    drafter.load_weights_from_target_model(target)

    mask_id = drafter.mask_token_id
    trained = weights["embed_tokens.weight"][mask_id]
    assert not torch.equal(target_embed.weight[mask_id].detach().cpu(), trained)
    torch.testing.assert_close(drafter.mask_token_embedding.cpu(), trained, rtol=0, atol=0)

    from tensorrt_llm._torch.speculative.dflash import dflash_noise_block_embedding

    bonus = torch.tensor([3, 5], dtype=torch.long, device="cuda")
    block = 4
    with torch.no_grad():
        noise = dflash_noise_block_embedding(
            drafter.draft_model_full.model.embed_tokens,
            bonus,
            mask_id,
            block,
            drafter.mask_token_embedding,
        )
    assert tuple(noise.shape) == (2, block, h)
    torch.testing.assert_close(
        noise[:, 0].cpu(), target_embed.weight[bonus].detach().cpu(), rtol=0, atol=0
    )
    for j in range(1, block):
        torch.testing.assert_close(noise[:, j].cpu(), trained.expand(2, -1), rtol=0, atol=0)


@needs_gpu
def test_gqa_dspark_mask_row_takes_the_drafter_dtype_and_device_at_load():
    """The kept row is cast once, at load, to the drafter's dtype (bf16 here, from an fp32 checkpoint) and placed on
    the device of the drafter's own parameters, so the worker's noise block uses it as is."""
    weights = _tiny_weights()
    g = torch.Generator().manual_seed(29)
    weights["embed_tokens.weight"] = torch.randn(VOCAB, TINY["hidden_size"], generator=g) * 0.05
    drafter = _build_drafter(True, weights)

    row = drafter.mask_token_embedding
    assert row.dtype == torch.bfloat16
    assert row.device == drafter.fc.weight.device
    trained = weights["embed_tokens.weight"][drafter.mask_token_id].to(torch.bfloat16)
    torch.testing.assert_close(row.cpu(), trained, rtol=0, atol=0)


@needs_gpu
@pytest.mark.parametrize(
    "width, mask_token_id, message",
    [
        (TINY["hidden_size"], VOCAB + 1, f"mask_token_id {VOCAB + 1} is not a row"),
        (TINY["hidden_size"], -1, "mask_token_id -1 is not a row"),
        (
            TINY["hidden_size"] + 8,
            VOCAB - 2,
            rf"expected \[rows, hidden_size={TINY['hidden_size']}\]",
        ),
    ],
    ids=["mask_id_past_the_rows", "negative_mask_id", "wrong_width"],
)
def test_gqa_dspark_rejects_a_mask_row_the_shipped_embedding_does_not_have(
    width, mask_token_id, message
):
    """A mask id that is not a row of the shipped embedding, or rows that are not hidden_size wide, fail at load,
    before any weight is copied, with an error that names the problem."""
    weights = _tiny_weights()
    weights["embed_tokens.weight"] = torch.zeros(VOCAB, width, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match=message):
        _build_drafter(True, weights, mask_token_id=mask_token_id)


@needs_gpu
def test_gqa_dspark_keeps_no_mask_row_when_its_config_names_no_mask_token():
    """With no mask token named by the drafter config or a speculative config, the drafter keeps DFlash's default id
    (vocab_size), one past the shipped rows: it keeps no row and loads."""
    weights = _tiny_weights()
    weights["embed_tokens.weight"] = torch.zeros(VOCAB, TINY["hidden_size"], dtype=torch.bfloat16)
    drafter = _build_drafter(True, weights, mask_token_id=None)
    assert drafter.mask_token_id == VOCAB
    assert getattr(drafter, "mask_token_embedding", None) is None


@needs_gpu
def test_gqa_dspark_warns_when_its_shipped_embedding_keeps_no_mask_row():
    """Keeping no row for DFlash's default id is logged as a warning, since the masked slots then use the shared
    embedding's row instead of a trained one."""
    from unittest.mock import patch

    from tensorrt_llm._torch.models import modeling_dspark

    weights = _tiny_weights()
    weights["embed_tokens.weight"] = torch.zeros(VOCAB, TINY["hidden_size"], dtype=torch.bfloat16)
    with patch.object(modeling_dspark.logger, "warning") as warning:
        drafter = _build_drafter(True, weights, mask_token_id=None)
    assert getattr(drafter, "mask_token_embedding", None) is None
    messages = [" ".join(map(str, call.args)) for call in warning.call_args_list]
    assert any("no trained mask row is kept" in m for m in messages), messages


@needs_gpu
def test_gqa_dspark_keeps_the_trained_row_of_the_speculative_configs_mask_id():
    """A checkpoint that names its mask token only as ``dspark_noise_token_id``: the speculative config resolves that
    key and the worker embeds its id, while the drafter config resolution falls back to DFlash's default. The builder
    hands the drafter the speculative config's id, so the drafter keeps that id's trained row and its mask id is the
    worker's."""
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_dspark import _build_dspark_draft

    mask_id = VOCAB - 2
    pretrained = _tiny_config(True, mask_token_id=None)
    pretrained.dspark_noise_token_id = mask_id
    spec = SimpleNamespace(
        mask_token_id=mask_id,
        attention_backend="VANILLA",
        draft_is_embedded_in_target=False,
        context_kv_only=False,
    )
    drafter = _build_dspark_draft(
        SimpleNamespace(spec_config=spec),
        ModelConfig(pretrained_config=pretrained, attn_backend="TRTLLM"),
        None,
        None,
    ).to("cuda")
    weights = _tiny_weights()
    g = torch.Generator().manual_seed(31)
    trained = (torch.randn(VOCAB, TINY["hidden_size"], generator=g) * 0.05).to(torch.bfloat16)
    weights["embed_tokens.weight"] = trained
    drafter.load_weights(dict(weights))

    assert isinstance(drafter, GQADSparkForCausalLM)
    assert drafter.mask_token_id == spec.mask_token_id
    torch.testing.assert_close(drafter.mask_token_embedding.cpu(), trained[mask_id], rtol=0, atol=0)


@needs_gpu
def test_published_drafter_spelling_activates_the_heads():
    """Both public K3 DSpark checkpoints load with their heads live.

    They declare the switches at the top level and name the head tensors after
    the owning submodules. Reading only ``dflash_config`` and the bare tensor
    names resolves markov_rank to 0 and drops markov_w1/w2 on the floor:
    correct output, lower acceptance, nothing raised.
    """
    weights = _tiny_weights(published_head_keys=True)
    drafter = _build_drafter(True, weights, published_spelling=True)

    assert drafter.has_markov_head, "markov weights dropped despite being in the checkpoint"
    assert drafter._dspark_use_confidence_head, "enable_confidence_head spelling not resolved"
    # Declared nowhere in the published config, so it rides on the DSpark
    # default. False would run slots 1..K on a block_size-K drafter and read
    # the next request's anchor slot.
    assert drafter._dspark_shift_label
    torch.testing.assert_close(drafter.markov_w1.cpu(), weights["markov_head.markov_w1.weight"])
    assert drafter.confidence_proj_bias is not None


@needs_gpu
@needs_cuda
def test_head_weights_without_a_resolvable_rank_raise():
    """The inverse of the missing-weights check.

    A checkpoint that ships markov_w1/w2 while the rank resolves to 0 means the
    switches were spelled somewhere this build cannot read. Loading it anyway
    would silently cost acceptance, so it is an error.
    """
    from tensorrt_llm._torch.model_config import ModelConfig

    # dspark head weights, but a config that declares no head switches at all.
    model_config = ModelConfig(pretrained_config=_tiny_config(False), attn_backend="TRTLLM")
    drafter = GQADSparkForCausalLM(model_config).to("cuda")

    with pytest.raises(ValueError, match="markov_rank resolved to 0"):
        drafter.load_weights(_tiny_weights(published_head_keys=True))


def test_dflash_refuses_a_drafter_that_declares_the_dspark_heads():
    """``decoding_type: DFlash`` must reject a DSpark drafter, not degrade it.

    DFlash does not implement the Markov / confidence / shift_label semantics,
    so serving one here would lower the acceptance rate with no error and no
    way to attribute it back.
    """
    from tensorrt_llm._torch.models import modeling_dflash

    model_config = SimpleNamespace(
        spec_config=SimpleNamespace(attention_backend="TRTLLM", speculative_model="/nonexistent")
    )
    draft_config = SimpleNamespace(pretrained_config=_tiny_config(True))

    with pytest.raises(ValueError, match="DSpark"):
        modeling_dflash._build_dflash_draft(model_config, draft_config, None, None)


@pytest.mark.parametrize(
    "layers,expected",
    [
        # MLA-shaped: no per-head q/k/v projection to split at all.
        ([SimpleNamespace(self_attn=SimpleNamespace())], "qkv_proj"),
        # GQA-shaped but heterogeneous: the cross-layer K/V fusion needs one
        # uniform num_key_value_heads.
        (
            [
                SimpleNamespace(self_attn=SimpleNamespace(qkv_proj=object(), num_key_value_heads=n))
                for n in (8, 8, 4)
            ],
            "[2]",
        ),
    ],
    ids=["no_fused_qkv", "mismatched_kv_heads"],
)
def test_block_decode_rejects_a_backbone_it_cannot_express(layers, expected):
    """The GQA precondition replaced the old per-model_type whitelist.

    Without it the registry happily builds an unsupported backbone and the
    failure surfaces much later inside _build_fused_kv_buffers, or as silently
    mis-sliced weights.
    """
    drafter = DFlashForCausalLM.__new__(DFlashForCausalLM)
    drafter.model = SimpleNamespace(layers=layers)
    drafter.config = SimpleNamespace()

    with pytest.raises(ValueError, match=re.escape(expected)):
        drafter._validate_gqa_shape()


def _tp_reducing_backbone(gemma_norm: Optional[str] = None):
    """A stand-in backbone whose o_proj and down projection reduce over the TP group; ``gemma_norm`` names the
    one norm that is a Gemma norm."""

    def norm(name):
        return SimpleNamespace(use_gemma=name == gemma_norm)

    reducing = SimpleNamespace(all_reduce=object())
    layers = [
        SimpleNamespace(
            self_attn=SimpleNamespace(o_proj=reducing),
            mlp=SimpleNamespace(down_proj=reducing),
            input_layernorm=norm(f"input_layernorm_{idx}"),
            post_attention_layernorm=norm(f"post_attention_layernorm_{idx}"),
        )
        for idx in range(2)
    ]
    return SimpleNamespace(layers=layers, norm=norm("norm"))


@pytest.mark.parametrize(
    "tp_split,block_conv,gemma_norm,expected",
    [
        (True, False, None, True),
        (False, False, None, False),
        (True, True, None, False),
        (True, False, "input_layernorm_1", False),
        (True, False, "post_attention_layernorm_0", False),
        (True, False, "norm", False),
    ],
    ids=[
        "fused",
        "no_tp_split",
        "block_conv",
        "gemma_input_norm",
        "gemma_post_attention_norm",
        "gemma_final_norm",
    ],
)
def test_block_decode_fuses_its_all_reduces_only_over_plain_norms(
    tp_split, block_conv, gemma_norm, expected
):
    """The fused all-reduce applies the norm's ``weight``. A Gemma norm applies ``1 + weight``, so a drafter on
    such a backbone keeps the separate steps. The decision is taken once per drafter."""
    drafter = DFlashForCausalLM.__new__(DFlashForCausalLM)
    drafter._tp_split = tp_split
    drafter.attention_convs = object() if block_conv else None
    drafter.model = _tp_reducing_backbone(gemma_norm)

    assert drafter._block_fuses_reduces() is expected
    drafter.model = None  # Decided once: the backbone is not read again.
    assert drafter._block_fuses_reduces() is expected


@pytest.mark.parametrize("fused", [False, True], ids=["separate_steps", "fused"])
def test_gqa_dspark_block_qkv_takes_the_drafter_gemm_only_with_the_fused_block_decode(
    monkeypatch, fused
):
    """Without the fused block decode the [q | k | v] projection is the module's own, whatever the drafter GEMM
    switches say: TLLM_DSPARK_DRAFT_FP8=1 alone leaves this drafter's block decode as it was."""

    class _Projection:
        bias = None
        has_any_quant = False
        weight = torch.zeros(1, 1, dtype=torch.bfloat16)

        def __call__(self, hidden):
            return hidden - 1

    roles = []

    def draft_gemm(hidden, weight, role):
        roles.append(role)
        return hidden + 1

    monkeypatch.setattr("tensorrt_llm._torch.models.modeling_dspark.draft_gemm", draft_gemm)
    drafter = GQADSparkForCausalLM.__new__(GQADSparkForCausalLM)
    drafter._fuses_reduces = fused

    out = drafter._block_qkv(
        SimpleNamespace(qkv_proj=_Projection()), torch.zeros(1, 1, dtype=torch.bfloat16)
    )

    assert roles == (["qkv"] if fused else [])
    assert out.item() == (1.0 if fused else -1.0)


@needs_gpu
def test_plain_dflash_drafter_keeps_old_gates():
    """No-regression: a config WITHOUT dspark fields resolves to the exact
    old code path (no window, no markov, mask slots 1..K).

    The DFlash base no longer carries the DSpark head set at all, so the
    assertions are that those attributes are absent rather than inert.
    """
    drafter = _build_drafter(False, _tiny_weights())
    assert not drafter._use_swa
    assert drafter._layer_windows == [(-1, -1)] * 2
    for absent in (
        "_dspark_shift_label",
        "has_markov_head",
        "markov_w1",
        "confidence_proj_weight",
        "apply_markov_chain_logits",
    ):
        assert not hasattr(drafter, absent), f"DFlash base still carries {absent}"


@needs_gpu
def test_legacy_causal_dflash_config_constructs():
    """No-regression: legacy DFlash drafter configs (e.g. Laguna) declare
    causal=true without any dspark fields; their causality is handled by
    the legacy decode path, so construction must not raise."""
    from tensorrt_llm._torch.model_config import ModelConfig

    cfg = _tiny_config(False)
    cfg.dflash_config = dict(cfg.dflash_config, causal=True)
    drafter = DFlashForCausalLM(ModelConfig(pretrained_config=cfg, attn_backend="TRTLLM"))
    assert drafter._layer_windows == [(-1, -1)] * 2
    assert not hasattr(drafter, "has_markov_head")


@needs_gpu
def test_dspark_causal_config_rejected():
    """The dspark block decode only supports the non-causal convention."""
    from tensorrt_llm._torch.model_config import ModelConfig

    cfg = _tiny_config(True)
    cfg.dflash_config = dict(cfg.dflash_config, causal=True)
    with pytest.raises(ValueError, match="non-causal DSpark convention"):
        GQADSparkForCausalLM(ModelConfig(pretrained_config=cfg, attn_backend="TRTLLM"))


@needs_gpu
def test_dspark_projector_type_alone_rejects_causal():
    """projector_type='dspark' marks the dspark convention even when no
    dspark feature flag is enabled; causal=true must still be rejected."""
    from tensorrt_llm._torch.model_config import ModelConfig

    cfg = _tiny_config(False)
    cfg.dflash_config = dict(cfg.dflash_config, projector_type="dspark", causal=True)
    with pytest.raises(ValueError, match="non-causal DSpark convention"):
        GQADSparkForCausalLM(ModelConfig(pretrained_config=cfg, attn_backend="TRTLLM"))


def _run_block_decode(drafter, weights, captured, noise_embed):
    dev = "cuda"
    blk = TINY["block_size"]
    proj = drafter.project_target_hidden(captured.to(dev, torch.bfloat16))
    ctx_pos = torch.arange(CTX_LEN, device=dev)
    k, v = drafter.precompute_context_kv(proj, ctx_pos)
    L = drafter._num_attn_layers
    nkv, hd = drafter._num_kv_heads, drafter._head_dim
    pool_k = torch.zeros(1, L, CTX_LEN + blk, nkv, hd, dtype=torch.bfloat16, device=dev)
    pool_v = torch.zeros_like(pool_k)
    pool_k[0, :, :CTX_LEN] = k.permute(1, 0, 2, 3)
    pool_v[0, :, :CTX_LEN] = v.permute(1, 0, 2, 3)
    q_pos = torch.arange(CTX_LEN, CTX_LEN + blk, device=dev).unsqueeze(0)
    out = drafter.dflash_forward(
        noise_embedding=noise_embed.to(dev, torch.bfloat16).unsqueeze(0),
        query_positions=q_pos,
        num_ctx_per_req=torch.tensor([CTX_LEN], device=dev),
        ctx_k_cache=pool_k,
        ctx_v_cache=pool_v,
        ctx_cache_batch_idx=torch.tensor([0], device=dev),
    )
    return out.float().cpu()


@needs_gpu
def test_dspark_block_decode_matches_reference():
    """The full drafter block decode (fc/hidden_norm projection, per-layer
    QKV + q/k-norm + RoPE, non-causal SWA flash attention over
    [context ; block], MLP, final norm) matches the eager bf16 reference; the
    no-window reference does NOT match (the window demonstrably binds)."""
    torch.manual_seed(0)
    weights = _tiny_weights()
    drafter = _build_drafter(True, weights)

    g = torch.Generator().manual_seed(42)
    captured = torch.randn(CTX_LEN, TINY["hidden_size"] * NUM_CAPTURE, generator=g) * 0.5
    noise_embed = torch.randn(TINY["block_size"], TINY["hidden_size"], generator=g) * 0.5

    out = _run_block_decode(drafter, weights, captured, noise_embed)

    # The reference consumes the same bf16 inputs the drafter sees.
    captured_q = captured.to(torch.bfloat16)
    noise_q = noise_embed.to(torch.bfloat16)
    expected_swa = _reference_block_decode(weights, captured_q, noise_q, True)
    expected_full = _reference_block_decode(weights, captured_q, noise_q, False)

    diff_swa = (out - expected_swa).abs().max().item()
    diff_full = (out - expected_full).abs().max().item()
    # Tolerance well below the SWA-vs-full gap; see the measured values below.
    assert diff_swa < 0.02, f"SWA parity failed: max abs diff {diff_swa}"
    assert diff_full > 4 * max(diff_swa, 1e-4), (
        f"negative control failed: no-window reference too close "
        f"({diff_full} vs swa {diff_swa}) — window may not be applied"
    )


def _tiny_speculators_config():
    """The tiny drafter in the speculators layout, stating a causal sliding window in every layer as
    Inferact/Kimi-K3.1-Pro-DSpark does."""
    backbone = {
        key: TINY[key]
        for key in (
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "hidden_act",
            "rms_norm_eps",
            "max_position_embeddings",
            "vocab_size",
            "attention_bias",
        )
    }
    backbone.update(
        model_type="qwen3",
        rope_parameters={"rope_theta": TINY["rope_theta"], "rope_type": "default"},
        layer_types=["sliding_attention"] * TINY["num_hidden_layers"],
        sliding_window=SWA_WINDOW,
        use_sliding_window=True,
    )
    return dict(
        architectures=["DSparkDraftModel"],
        speculators_model_type="dspark",
        # The layers whose input is captured: target_layer_ids [0, 1].
        aux_hidden_state_layer_ids=[1, 2],
        block_size=TINY["block_size"],
        dtype="bfloat16",
        markov_rank=RANK,
        markov_head_type="vanilla",
        enable_confidence_head=True,
        confidence_head_with_markov=True,
        mask_token_id=VOCAB - 2,
        sample_from_anchor=True,
        sliding_window_non_causal=False,
        full_attention_causal=True,
        transformer_layer_config=backbone,
    )


@needs_gpu
def test_speculators_causal_window_block_decode_matches_reference():
    """A speculators drafter that states a causal sliding window (Inferact/Kimi-K3.1-Pro-DSpark) decodes its block
    with it: a query at position p attends the keys in (p - window, p], of the context and of its own block. The
    two-sided window of the DeepSpec drafters and full attention do NOT match."""
    from transformers import Qwen3Config

    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import translate_speculators_dspark_config

    weights = _tiny_weights(published_head_keys=True)
    pretrained_config = Qwen3Config.from_dict(
        translate_speculators_dspark_config(_tiny_speculators_config())
    )
    drafter = GQADSparkForCausalLM(
        ModelConfig(pretrained_config=pretrained_config, attn_backend="TRTLLM"),
        dflash_attention_backend="VANILLA",
    ).to("cuda")
    drafter.load_weights(dict(weights))

    assert drafter.has_markov_head and drafter._dspark_shift_label
    assert drafter.target_layer_ids == [0, 1]
    for layer_idx in range(TINY["num_hidden_layers"]):
        assert drafter._resolve_block_attention(layer_idx) == (True, (SWA_WINDOW - 1, 0))

    g = torch.Generator().manual_seed(44)
    captured = torch.randn(CTX_LEN, TINY["hidden_size"] * NUM_CAPTURE, generator=g) * 0.5
    noise_embed = torch.randn(TINY["block_size"], TINY["hidden_size"], generator=g) * 0.5

    out = _run_block_decode(drafter, weights, captured, noise_embed)

    captured_q = captured.to(torch.bfloat16)
    noise_q = noise_embed.to(torch.bfloat16)
    expected = _reference_block_decode(weights, captured_q, noise_q, True, causal=True)
    two_sided = _reference_block_decode(weights, captured_q, noise_q, True)
    full = _reference_block_decode(weights, captured_q, noise_q, False)

    diff = (out - expected).abs().max().item()
    # bf16 rounding only: one bf16 step is 0.03125 for values of size 4 to 8, and the largest difference measured
    # over seeds 40 to 51 is 0.016 to 0.031, while the two other references are 0.57 or more away.
    assert diff < 0.05, f"causal-window parity failed: max abs diff {diff}"
    for name, other in (("two-sided window", two_sided), ("full attention", full)):
        other_diff = (out - other).abs().max().item()
        assert other_diff > 4 * max(diff, 1e-4), (
            f"negative control failed: the {name} reference is too close ({other_diff} vs {diff})"
        )


class _RecordingGenOps:
    """Stands in for the TRTLLM-Gen attention ops of the paged block decode: keeps the operands
    of every call and returns an output that follows the query."""

    def __init__(self):
        self.calls = []

    def get_workspace_size(self, **kwargs):
        return 64

    def get_multi_ctas_kv_counter_size(self, *args):
        return 64

    def batch_decode_with_kv_cache(self, *, query, kv_cache, block_tables, seq_lens, out, **kwargs):
        self.calls.append(
            dict(
                query=query.view(torch.uint8).clone(),
                keys=kv_cache[0].contiguous().view(torch.uint8).clone(),
                values=kv_cache[1].contiguous().view(torch.uint8).clone(),
                block_tables=block_tables.clone(),
                seq_lens=seq_lens.clone(),
                window_left=kwargs["window_left"],
                q_len_per_req=kwargs["q_len_per_req"],
            )
        )
        out.copy_(query.to(out.dtype) * 0.25)


@needs_gpu
@pytest.mark.parametrize("one_launch_store", [False, True], ids=["eager_store", "one_launch_store"])
def test_fp8_paged_block_decode_takes_the_block_placement(monkeypatch, one_launch_store):
    """Over an FP8 paged cache, a block decode handed the worker's block placement writes the same pages and
    gives the attention the same operands as one that places the block itself."""
    from transformers import Qwen3Config

    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.speculative.spec_tail_kernels import DraftBlockPlacement
    from tensorrt_llm.llmapi.llm_args import translate_speculators_dspark_config

    if one_launch_store:
        monkeypatch.setenv("TLLM_DFLASH_KV_STORE_ONE_LAUNCH", "1")
    pretrained_config = Qwen3Config.from_dict(
        translate_speculators_dspark_config(_tiny_speculators_config())
    )
    drafter = GQADSparkForCausalLM(
        ModelConfig(pretrained_config=pretrained_config, attn_backend="TRTLLM"),
        dflash_attention_backend="VANILLA",
    ).to("cuda")
    drafter.load_weights(dict(_tiny_weights(published_head_keys=True)))
    drafter._build_fused_kv_buffers()  # the cache geometry read below
    ops = _RecordingGenOps()
    drafter.dflash_attention_backend = "TRTLLM"
    drafter._dflash_trtllm_gen_ops = ops

    block, hidden = TINY["block_size"], TINY["hidden_size"]
    kv_heads, head_dim, layers = drafter._num_kv_heads, drafter._head_dim, drafter._num_attn_layers
    page, pages_per_row, table_rows, batch = 16, 4, 5, 3
    g = torch.Generator(device="cuda").manual_seed(45)
    # The second request's block crosses a page boundary.
    num_ctx = torch.tensor([5, 30, 16], device="cuda")
    rows = torch.tensor([1, 2, 3], device="cuda")
    table = torch.randperm(table_rows * pages_per_row, device="cuda", generator=g).to(torch.int32)
    table = table.view(table_rows, pages_per_row)
    noise = (torch.randn(batch, block, hidden, device="cuda", generator=g) * 0.5).to(torch.bfloat16)
    query_positions = num_ctx.view(-1, 1) + torch.arange(block, device="cuda")
    storage = (
        torch.rand(
            (layers, table_rows * pages_per_row, 2, kv_heads, page, head_dim),
            device="cuda",
            generator=g,
        )
        + 0.5
    ).to(torch.float8_e4m3fn)

    positions = query_positions.reshape(-1)
    block_rows = rows.repeat_interleave(block)
    seq_lens = (num_ctx + block).to(torch.int32)
    placement = DraftBlockPlacement(
        pages=table[block_rows, positions // page].long().view(batch, block),
        offsets=(positions % page).view(batch, block),
        seq_lens=seq_lens,
        kv_bounds=seq_lens.repeat_interleave(block),
    )

    def decode(block_placement):
        pools = list(storage.clone())
        ops.calls.clear()
        out = drafter.dflash_forward(
            noise_embedding=noise,
            query_positions=query_positions,
            num_ctx_per_req=num_ctx,
            ctx_k_cache=None,
            ctx_v_cache=None,
            ctx_cache_batch_idx=rows,
            ctx_kv_cache=pools,
            ctx_page_table=table,
            block_placement=block_placement,
        )
        return out.clone(), pools, list(ops.calls)

    ref_out, ref_pools, ref_calls = decode(None)
    out, pools, calls = decode(placement)

    assert len(calls) == len(ref_calls) == layers
    for call, ref in zip(calls, ref_calls):
        assert call["window_left"] == ref["window_left"] == SWA_WINDOW - 1
        assert call["q_len_per_req"] == ref["q_len_per_req"] == block
        for key in ("query", "keys", "values", "block_tables", "seq_lens"):
            assert call[key].dtype == ref[key].dtype and torch.equal(call[key], ref[key]), key
    assert torch.equal(out, ref_out)
    for pool, ref_pool, init in zip(pools, ref_pools, storage):
        assert torch.equal(pool.view(torch.uint8), ref_pool.view(torch.uint8))
        # The block's K and V went to its own positions, and only there.
        changed = (
            (pool.view(torch.uint8) != init.view(torch.uint8)).any(dim=-1).any(dim=2).any(dim=1)
        )
        expected = torch.zeros_like(changed)
        expected[placement.pages.reshape(-1), placement.offsets.reshape(-1)] = True
        assert torch.equal(changed, expected)


@needs_gpu
def test_plain_dflash_block_decode_matches_full_attention_reference():
    """No-regression numeric check: the plain-DFlash drafter (no dspark
    fields) still runs full non-causal attention over the whole context."""
    weights = _tiny_weights()
    drafter = _build_drafter(False, weights)
    g = torch.Generator().manual_seed(43)
    captured = torch.randn(CTX_LEN, TINY["hidden_size"] * NUM_CAPTURE, generator=g) * 0.5
    noise_embed = torch.randn(TINY["block_size"], TINY["hidden_size"], generator=g) * 0.5
    out = _run_block_decode(drafter, weights, captured, noise_embed)
    expected = _reference_block_decode(
        weights, captured.to(torch.bfloat16), noise_embed.to(torch.bfloat16), False
    )
    diff = (out - expected).abs().max().item()
    assert diff < 0.02, f"plain DFlash parity failed: max abs diff {diff}"


# ---------------------------------------------------------------------------
# MLA-backboned DSpark drafter (Inferact/Kimi-K3-DSpark shape).
#
# The GQA block decode cannot express it: there is no per-head K/V to fuse, and
# the cache holds one MLA latent per token instead of a K and a V half. What
# can break silently here is the absorption and the YaRN rope the drafter was
# distilled under, so both are checked against references written in the
# un-absorbed / HF form rather than against the same math again.
# ---------------------------------------------------------------------------

MLA_HIDDEN = 64
MLA_INTERMEDIATE = 32
MLA_HEADS = 4
MLA_Q_LORA = 16
# Real MLA head geometry, even though everything else here is tiny. Shrinking
# these silently disables both kernel paths: flashinfer's MLA templates are
# specialised on (kv_lora, rope) = (512, 64) and fail to compile at 16/4, and
# the fused RMSNorm/RoPE op requires rope_dim/2 % 32 == 0. With the old toy
# dims every "kernel" variant fell back to eager and the test proved nothing.
MLA_KV_LORA = 512
MLA_NOPE = 128
MLA_ROPE = 64
MLA_V_DIM = 128
MLA_LAYERS = 2
MLA_BLOCK = 3
MLA_LATENT = MLA_KV_LORA + MLA_ROPE
MLA_THETA = 50000.0
MLA_FACTOR = 4.0
MLA_ORIG_MAX = 64


def _tiny_mla_config():
    """Tiny MLA drafter config in the published (TorchSpec) spelling.

    Mirrors Inferact/Kimi-K3-DSpark: an architecture label no registry knows,
    ``model_type`` "k3_dspark", head switches and ``target_layer_ids`` at the
    top level, and YaRN under the transformers-v5 ``rope_parameters`` key.
    """
    from transformers import PretrainedConfig

    cfg = PretrainedConfig(
        architectures=["K3DSparkModel"],
        model_type="k3_dspark",
        hidden_size=MLA_HIDDEN,
        intermediate_size=MLA_INTERMEDIATE,
        num_hidden_layers=MLA_LAYERS,
        num_attention_heads=MLA_HEADS,
        num_key_value_heads=MLA_HEADS,
        q_lora_rank=MLA_Q_LORA,
        kv_lora_rank=MLA_KV_LORA,
        qk_nope_head_dim=MLA_NOPE,
        qk_rope_head_dim=MLA_ROPE,
        v_head_dim=MLA_V_DIM,
        vocab_size=VOCAB,
        rms_norm_eps=1e-6,
        max_position_embeddings=256,
        rope_theta=MLA_THETA,
        block_size=MLA_BLOCK,
        mask_token_id=VOCAB - 3,
        target_layer_ids=[0, 1],
        markov_rank=RANK,
        markov_head_type="vanilla",
        enable_confidence_head=True,
        confidence_head_with_markov=True,
        tie_word_embeddings=False,
        rope_parameters={
            "rope_type": "yarn",
            "factor": MLA_FACTOR,
            "original_max_position_embeddings": MLA_ORIG_MAX,
            "rope_theta": MLA_THETA,
            "beta_fast": 32,
            "beta_slow": 1,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
        },
    )
    cfg.dflash_config = {"mask_token_id": VOCAB - 3, "target_layer_ids": [0, 1]}
    cfg.torch_dtype = torch.bfloat16
    return cfg


def _tiny_mla_weights(seed=11):
    g = torch.Generator().manual_seed(seed)

    def rnd(*shape):
        return (torch.randn(*shape, generator=g) * 0.05).to(torch.bfloat16)

    qk_head_dim = MLA_NOPE + MLA_ROPE
    w = {
        # TorchSpec spellings, deliberately not SpecForge's fc/hidden_norm/norm.
        "context_proj.weight": rnd(MLA_HIDDEN, MLA_HIDDEN * NUM_CAPTURE),
        "context_norm.weight": rnd(MLA_HIDDEN).abs() + 1.0,
        "final_norm.weight": rnd(MLA_HIDDEN).abs() + 1.0,
        "embed_tokens.weight": rnd(VOCAB, MLA_HIDDEN),
        "markov_head.markov_w1.weight": rnd(VOCAB, RANK),
        "markov_head.markov_w2.weight": rnd(VOCAB, RANK),
        "confidence_head.proj.weight": rnd(1, MLA_HIDDEN + RANK),
        "confidence_head.proj.bias": rnd(1),
    }
    for i in range(MLA_LAYERS):
        p = f"layers.{i}."
        w[p + "input_layernorm.weight"] = rnd(MLA_HIDDEN).abs() + 1.0
        w[p + "post_attention_layernorm.weight"] = rnd(MLA_HIDDEN).abs() + 1.0
        w[p + "self_attn.q_a_proj.weight"] = rnd(MLA_Q_LORA, MLA_HIDDEN)
        w[p + "self_attn.q_a_layernorm.weight"] = rnd(MLA_Q_LORA).abs() + 1.0
        w[p + "self_attn.q_b_proj.weight"] = rnd(MLA_HEADS * qk_head_dim, MLA_Q_LORA)
        w[p + "self_attn.kv_a_proj_with_mqa.weight"] = rnd(MLA_LATENT, MLA_HIDDEN)
        w[p + "self_attn.kv_a_layernorm.weight"] = rnd(MLA_KV_LORA).abs() + 1.0
        w[p + "self_attn.kv_b_proj.weight"] = rnd(MLA_HEADS * (MLA_NOPE + MLA_V_DIM), MLA_KV_LORA)
        w[p + "self_attn.o_proj.weight"] = rnd(MLA_HIDDEN, MLA_HEADS * MLA_V_DIM)
        w[p + "mlp.gate_proj.weight"] = rnd(MLA_INTERMEDIATE, MLA_HIDDEN)
        w[p + "mlp.up_proj.weight"] = rnd(MLA_INTERMEDIATE, MLA_HIDDEN)
        w[p + "mlp.down_proj.weight"] = rnd(MLA_HIDDEN, MLA_INTERMEDIATE)
    return w


def _build_mla_drafter(weights, *, dflash_attention_backend="TRTLLM"):
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_dspark import MLADSparkForCausalLM

    model_config = ModelConfig(pretrained_config=_tiny_mla_config(), attn_backend="TRTLLM")
    drafter = MLADSparkForCausalLM(
        model_config, dflash_attention_backend=dflash_attention_backend
    ).to("cuda")
    drafter.load_weights(dict(weights))
    return drafter


def _hf_yarn_reference(dim, base, factor, original_max, max_pos, beta_fast=32.0, beta_slow=1.0):
    """Line-for-line port of HF ``DeepseekV3YarnRotaryEmbedding`` (mscale 1)."""

    def find_dim(num_rotations):
        return (dim * math.log(original_max / (num_rotations * 2 * math.pi))) / (2 * math.log(base))

    low = max(math.floor(find_dim(beta_fast)), 0)
    high = min(math.ceil(find_dim(beta_slow)), dim - 1)
    if low == high:
        high += 0.001
    freq_extra = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    freq_inter = 1.0 / (factor * base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    ramp = torch.clamp((torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low), 0, 1)
    inv_freq = freq_inter * ramp + freq_extra * (1 - ramp)
    freqs = torch.outer(torch.arange(max_pos, dtype=torch.float32), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def _hf_apply_rope(x, cos, sin):
    """HF ``DeepseekV3`` rope: de-interleave, then the half-split rotation."""
    d = x.shape[-1]
    x = x.reshape(*x.shape[:-1], d // 2, 2).transpose(-1, -2).reshape(*x.shape[:-1], d)
    x1, x2 = x[..., : d // 2], x[..., d // 2 :]
    return x * cos + torch.cat((-x2, x1), dim=-1) * sin


def test_mla_dspark_yarn_rope_matches_hf_reference():
    """The drafter's YaRN table and rotation are HF DeepSeek's.

    Both published MLA drafters are distilled under HF/vLLM numerics. Routing
    through ``RopeParams`` instead picks up the fused MLA kernel's
    ``duplicate_data`` / GPT-J packing convention, which rotates differently and
    costs acceptance with nothing raised.
    """
    from tensorrt_llm._torch.models.modeling_dspark import (
        apply_dspark_mla_rope,
        build_dspark_mla_yarn_rope,
    )

    dim, max_pos = 8, 32
    cos, sin = build_dspark_mla_yarn_rope(
        dim=dim,
        base=MLA_THETA,
        scaling_factor=MLA_FACTOR,
        original_max_position_embeddings=MLA_ORIG_MAX,
        max_position_embeddings=max_pos,
        beta_fast=32.0,
        beta_slow=1.0,
        mscale=1.0,
        mscale_all_dim=1.0,
        device="cpu",
    )
    ref_cos, ref_sin = _hf_yarn_reference(dim, MLA_THETA, MLA_FACTOR, MLA_ORIG_MAX, max_pos)
    torch.testing.assert_close(cos, ref_cos)
    torch.testing.assert_close(sin, ref_sin)

    g = torch.Generator().manual_seed(3)
    x = torch.randn(5, 3, dim, generator=g)
    pos = torch.tensor([0, 7, 31])
    torch.testing.assert_close(
        apply_dspark_mla_rope(x, cos[pos], sin[pos]),
        _hf_apply_rope(x, ref_cos[pos], ref_sin[pos]),
    )


def _reference_mla_block_decode(weights, captured, noise_embed, *, swap_kv_b=False):
    """Eager bf16 MLA block decode, written in the UN-ABSORBED form.

    The drafter attends the stored latent directly (``q_nope`` folded through
    ``kv_b_proj``'s K half); this expands the latent into per-head K/V and runs
    plain attention instead, so agreement is evidence about the absorption
    rather than a restatement of it. ``swap_kv_b`` is the negative control:
    exchanging the K and V halves must break parity.

    bf16, matching the drafter, so the comparison measures the ALGORITHM and
    not the dtype. torch keeps fp32 accumulation inside its bf16 matmuls, which
    is also what the drafter's GEMMs and its fp32 attention accumulator do.
    """
    from tensorrt_llm._torch.models.modeling_dspark import apply_dspark_mla_rope

    bf16 = torch.bfloat16
    w = {k: v.to(bf16) for k, v in weights.items()}
    ctx, blk = captured.shape[0], noise_embed.shape[0]
    ctx_pos = torch.arange(ctx, dtype=torch.long)
    q_pos = torch.arange(ctx, ctx + blk, dtype=torch.long)
    cos, sin = _hf_yarn_reference(
        MLA_ROPE, MLA_THETA, MLA_FACTOR, MLA_ORIG_MAX, MLA_ORIG_MAX * int(MLA_FACTOR)
    )
    cos, sin = cos.to(bf16), sin.to(bf16)
    scale = _yarn_mscale_sq() / (MLA_NOPE + MLA_ROPE) ** 0.5

    # Context features: context_norm(context_proj(captured)); constant across
    # layers and NOT passed through input_layernorm (the DFlash contract).
    ctx_feat = _rms(captured.to(bf16) @ w["context_proj.weight"].T, w["context_norm.weight"])

    hs = noise_embed.to(bf16)
    for i in range(MLA_LAYERS):
        p = f"layers.{i}."
        h = _rms(hs, w[p + "input_layernorm.weight"])

        q = _rms(h @ w[p + "self_attn.q_a_proj.weight"].T, w[p + "self_attn.q_a_layernorm.weight"])
        q = (q @ w[p + "self_attn.q_b_proj.weight"].T).view(blk, MLA_HEADS, MLA_NOPE + MLA_ROPE)
        q_nope, q_rope = q.split([MLA_NOPE, MLA_ROPE], dim=-1)
        q_rope = apply_dspark_mla_rope(q_rope, cos[q_pos].unsqueeze(1), sin[q_pos].unsqueeze(1))

        def latent_of(x, pos):
            lat = x @ w[p + "self_attn.kv_a_proj_with_mqa.weight"].T
            return torch.cat(
                [
                    _rms(lat[..., :MLA_KV_LORA], w[p + "self_attn.kv_a_layernorm.weight"]),
                    apply_dspark_mla_rope(lat[..., MLA_KV_LORA:], cos[pos], sin[pos]),
                ],
                dim=-1,
            )

        kv = torch.cat([latent_of(ctx_feat, ctx_pos), latent_of(h, q_pos)], dim=0)
        kv_b = w[p + "self_attn.kv_b_proj.weight"].view(
            MLA_HEADS, MLA_NOPE + MLA_V_DIM, MLA_KV_LORA
        )
        k_b, v_b = kv_b[:, :MLA_NOPE], kv_b[:, MLA_NOPE:]
        if swap_kv_b:
            k_b, v_b = v_b, k_b
        c_kv, k_pe = kv[:, :MLA_KV_LORA], kv[:, MLA_KV_LORA:]
        k = torch.cat(
            [
                torch.einsum("tc,hdc->thd", c_kv, k_b),
                k_pe.unsqueeze(1).expand(-1, MLA_HEADS, -1),
            ],
            dim=-1,
        )
        v = torch.einsum("tc,hvc->thv", c_kv, v_b)

        scores = torch.einsum("qhd,khd->hqk", torch.cat([q_nope, q_rope], -1), k) * scale
        attn = torch.softmax(scores, dim=-1)
        o = torch.einsum("hqk,khv->qhv", attn, v).reshape(blk, MLA_HEADS * MLA_V_DIM)

        hs = hs + o @ w[p + "self_attn.o_proj.weight"].T
        h2 = _rms(hs, w[p + "post_attention_layernorm.weight"])
        gate = h2 @ w[p + "mlp.gate_proj.weight"].T
        up = h2 @ w[p + "mlp.up_proj.weight"].T
        hs = hs + (F.silu(gate) * up) @ w[p + "mlp.down_proj.weight"].T
    return _rms(hs, w["final_norm.weight"])


def _yarn_mscale_sq():
    m = 0.1 * 1.0 * math.log(MLA_FACTOR) + 1.0
    return m * m


# trtllm-gen accepts only 32 or 64 (production uses 64); the wrapper path is
# looser, so a smaller value silently tests one variant and not the other.
MLA_PAGE = 32

# Two pages so the batch crosses a page boundary -- a single page never
# exercises this addressing. No longer a hard requirement since
# cute_dsl_custom_ops.py pre-marks the degenerate (1, 1) table.
MLA_CTX_LEN = 40  # ceil((40 + MLA_BLOCK) / MLA_PAGE) = 2 pages
MLA_SHORT_CTX_LEN = 20  # one page, and the block stays inside it


def _run_mla_block_decode(drafter, requests, paged=False):
    """Drive one block decode over a BATCH, optionally through the paged cache.

    ``requests`` is a list of ``(captured, noise_embed)`` pairs with deliberately
    unequal context lengths. B >= 2 with unequal lengths is what makes the paged
    path testable: at B == 1 the page table's stride is 1 either way, so ``.t()``
    and ``.t().contiguous()`` are indistinguishable, and ``kv_bounds`` built with
    ``repeat`` instead of ``repeat_interleave`` gives the same vector.

    ``paged=False`` keeps the dense arena the eager reference path uses.
    ``paged=True`` hands ``dflash_forward`` a page table, which is what selects
    the kernel paths -- without it ``use_kernel`` is False and every kernel
    variant silently falls back to the same eager branch.
    """
    dev = "cuda"
    batch = len(requests)
    ctx_lens = [c.shape[0] for c, _ in requests]
    max_ctx = max(ctx_lens)

    latents = []
    for captured, _ in requests:
        proj = drafter.project_target_hidden(captured.to(dev, torch.bfloat16))
        latent, v = drafter.precompute_context_kv(proj, torch.arange(captured.shape[0], device=dev))
        assert v is None, "an MLA drafter stores no V half"
        assert latent.shape == (captured.shape[0], MLA_LAYERS, 1, MLA_LATENT)
        latents.append(latent)

    kwargs = dict(
        noise_embedding=torch.stack([n.to(dev, torch.bfloat16) for _, n in requests]),
        query_positions=torch.stack([torch.arange(L, L + MLA_BLOCK, device=dev) for L in ctx_lens]),
        num_ctx_per_req=torch.tensor(ctx_lens, device=dev),
        ctx_v_cache=None,
        ctx_cache_batch_idx=torch.arange(batch, device=dev),
    )
    if not paged:
        pool = torch.zeros(
            batch,
            MLA_LAYERS,
            max_ctx + MLA_BLOCK,
            1,
            MLA_LATENT,
            dtype=torch.bfloat16,
            device=dev,
        )
        for b, latent in enumerate(latents):
            pool[b, :, : ctx_lens[b]] = latent.permute(1, 0, 2, 3)
        out = drafter.dflash_forward(ctx_k_cache=pool, **kwargs)
        # dflash_forward returns [B * block, hidden]; give the caller the batch
        # axis back. At B == 1 the flat form happened to match the reference's
        # [block, hidden], which is why this never surfaced before.
        return out.reshape(batch, MLA_BLOCK, -1).float().cpu()

    # [pages, kv_factor=1, nkv=1, page_size, head_dim] per layer, plus a block's
    # worth of slack: the manager reserves it, and the non-causal path writes
    # the draft block into it. Each request owns a DISJOINT page range, so a
    # transposed or mis-ordered page table reads another request's context
    # rather than silently reading the same one back.
    per_req = -(-(max_ctx + MLA_BLOCK) // MLA_PAGE)
    pool = [
        torch.zeros(batch * per_req, 1, 1, MLA_PAGE, MLA_LATENT, dtype=torch.bfloat16, device=dev)
        for _ in range(MLA_LAYERS)
    ]
    for b, latent in enumerate(latents):
        pos = torch.arange(ctx_lens[b], device=dev)
        rows = b * per_req + pos // MLA_PAGE
        cols = pos % MLA_PAGE
        for layer_idx in range(MLA_LAYERS):
            pool[layer_idx][rows, 0, 0, cols] = latent[:, layer_idx, 0]
    page_table = torch.arange(batch * per_req, device=dev, dtype=torch.int32).view(batch, per_req)
    out = drafter.dflash_forward(
        ctx_k_cache=pool[0], ctx_kv_cache=pool, ctx_page_table=page_table, **kwargs
    )
    return out.reshape(batch, MLA_BLOCK, -1).float().cpu()


@needs_cuda
@pytest.mark.parametrize(
    "paged,backend",
    [
        (False, "VANILLA"),
        pytest.param(True, "TRTLLM", marks=needs_absorbed_mla),
        pytest.param(True, "CUTEDSL", marks=needs_absorbed_mla),
    ],
    ids=["eager", "kernel_fixup", "cute_dsl"],
)
def test_mla_dspark_block_decode_matches_unabsorbed_reference(monkeypatch, paged, backend):
    """Absorbed block decode == un-absorbed eager MLA, and the halves are not
    interchangeable (the negative control keeps this from being a tautology).

    The paged variants write the draft block into the pool and read it back
    through a kernel, so a bug in that write shows up here as a parity failure
    rather than as lower acceptance length. Both kernels meet the same reference;
    they differ in whether the strict upper triangle comes from a separate fixup
    (TRTLLM) or from kv_bounds in one pass (CUTEDSL).

    Two facts say the batch is wired right rather than the tolerance being
    generous: ctx 20 is IDENTICAL across the eager and paged paths (a wrong page
    range or kv_bounds for the short request would not be), and ctx 40 is
    bit-identical to the same request run alone.
    """
    import tensorrt_llm._torch.models.modeling_dspark as md

    # Count the builder instead of trusting the parametrisation: the paged
    # variant has to enter the kernel branch, and a fixture that quietly falls
    # back to eager is exactly how this test used to pass without testing
    # anything (no page table, then MLA dims and a page size both kernels
    # reject).
    calls = {"fixup": 0}
    _original = md._build_mla_block_fixup

    def _counted(*a, **kw):
        calls["fixup"] += 1
        return _original(*a, **kw)

    monkeypatch.setattr(md, "_build_mla_block_fixup", _counted)
    if backend == "CUTEDSL":
        reason = md.cute_dsl_mla_decode_unavailability_reason()
        if reason is not None:
            pytest.skip(f"cute-dsl MLA decode unavailable: {reason}")
    torch.manual_seed(0)
    weights = _tiny_mla_weights()
    drafter = _build_mla_drafter(weights, dflash_attention_backend=backend)

    g = torch.Generator().manual_seed(42)
    # Two requests with UNEQUAL context lengths. MLA_CTX_LEN spans two pages and
    # puts the draft block in the second; MLA_SHORT_CTX_LEN sits inside the
    # first, so the two requests differ in page count, in intra-page offset and
    # in kv_bounds. At B == 1 none of those can disagree.
    requests = [
        (
            torch.randn(L, MLA_HIDDEN * NUM_CAPTURE, generator=g) * 0.5,
            torch.randn(MLA_BLOCK, MLA_HIDDEN, generator=g) * 0.5,
        )
        for L in (MLA_CTX_LEN, MLA_SHORT_CTX_LEN)
    ]

    out = _run_mla_block_decode(drafter, requests, paged=paged)
    expected = torch.stack(
        [
            _reference_mla_block_decode(weights, c.to(torch.bfloat16), n.to(torch.bfloat16))
            for c, n in requests
        ]
    )
    swapped = torch.stack(
        [
            _reference_mla_block_decode(
                weights, c.to(torch.bfloat16), n.to(torch.bfloat16), swap_kv_b=True
            )
            for c, n in requests
        ]
    )

    assert calls == {"fixup": 1 if paged else 0}, f"paged={paged} took the wrong branch: {calls}"
    assert out.shape[0] == len(requests)

    diff = (out - expected).abs().max().item()
    diff_swapped = (out - swapped).abs().max().item()
    # Job 3049452, per request vs the bf16 reference: ctx 40 is 0.023438 eager /
    # 0.015625 paged, ctx 20 is 0.015625 in both. Every value is an exact
    # multiple of 2^-6 -- one bf16 ULP here -- so 0.03 leaves ~1.5 ULP.
    assert diff < 0.03, f"MLA parity failed: max abs diff {diff}"
    assert diff_swapped > 4 * max(diff, 1e-4), (
        f"negative control failed: kv_b K/V halves swapped is too close "
        f"({diff_swapped} vs {diff}) -- the absorption may not be exercised"
    )


@needs_cuda
def test_mla_dspark_loads_the_torchspec_spelling_and_keeps_its_embedding():
    """Loads unconverted, and does not adopt the target's embedding.

    Two silent failures guarded here: the TorchSpec capture projection is
    ``context_proj`` / ``context_norm`` / ``final_norm`` where the DFlash base
    expects ``fc`` / ``hidden_norm`` / ``norm``, and the drafter ships a trained
    ``embed_tokens`` whose values differ from the target's, so taking the
    target's would feed the block decode embeddings it was not distilled on.
    """
    weights = _tiny_mla_weights()
    drafter = _build_mla_drafter(weights)

    assert drafter._dspark_shift_label
    assert drafter.has_markov_head
    assert drafter._kv_factor == 1, "the MLA cache stores one latent, not K and V"
    assert (drafter._num_kv_heads, drafter._head_dim) == (1, MLA_LATENT)
    torch.testing.assert_close(drafter.markov_w1.cpu(), weights["markov_head.markov_w1.weight"])
    torch.testing.assert_close(
        drafter.fc.weight.cpu().float(), weights["context_proj.weight"].float()
    )

    target = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=torch.nn.Embedding(VOCAB, MLA_HIDDEN)),
        lm_head=torch.nn.Linear(MLA_HIDDEN, VOCAB, bias=False),
    )
    drafter.load_weights_from_target_model(target)
    assert drafter.lm_head is target.lm_head
    torch.testing.assert_close(
        drafter.model.embed_tokens.weight.cpu().float(), weights["embed_tokens.weight"].float()
    )


@needs_cuda
@pytest.mark.parametrize(
    "backend,variant",
    [("VANILLA", "eager"), ("TRTLLM", "trtllm_gen"), ("CUTEDSL", "cute_dsl")],
)
def test_mla_dspark_backend_selects_its_own_block_decode(backend, variant):
    """The field picks among this class's implementations, not the worker's.

    Neither worker op set may be loaded -- otherwise a drafter that never calls
    them drags in an optional dependency, and the worker's per-backend shape
    checks (which the absorbed 64:1 / head_dim 576 shape fails) bind on a path
    that does not use them. What the field DOES drive is _mla_block_decode_variant,
    and getting that wrong is silent: every variant returns the same shape.
    """
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_dspark import (
        MLADSparkForCausalLM,
        cute_dsl_mla_decode_unavailability_reason,
    )

    if backend == "CUTEDSL":
        reason = cute_dsl_mla_decode_unavailability_reason()
        if reason is not None:
            pytest.skip(f"cute-dsl MLA decode unavailable: {reason}")

    model_config = ModelConfig(pretrained_config=_tiny_mla_config(), attn_backend="VANILLA")
    drafter = MLADSparkForCausalLM(model_config, dflash_attention_backend=backend)
    assert drafter._uses_worker_attention_backend is False
    assert drafter.dflash_attention_backend == backend
    assert drafter._dflash_flash_attention is None
    assert drafter._dflash_trtllm_gen_ops is None
    assert drafter._mla_block_decode_variant(paged=True) == variant
    # No page tables, no kernel: the private arena is eager whatever was asked.
    assert drafter._mla_block_decode_variant(paged=False) == "eager"


@needs_cuda
@needs_absorbed_mla
def test_mla_dspark_cute_dsl_takes_a_single_page_batch_one():
    """One page and one request -- the page table the runtime used to reject.

    (max_blocks, B) == (1, 1) has stride (1, 1) and no dimension with size > 1,
    so CuTe DSL's layout deduction refused to pick a leading dimension even though
    with both extents 1 the choice cannot change an address. Reachable whenever
    the draft pool is one page deep and a single request is resident -- a
    first-draft-step shape, and since AUTO resolves to CUTEDSL, the default path.

    The parity bound is the same one the batched test uses; a wrongly deduced
    axis would show up as a magnitude error, not a last-bit one.
    """
    import tensorrt_llm._torch.models.modeling_dspark as md

    reason = md.cute_dsl_mla_decode_unavailability_reason()
    if reason is not None:
        pytest.skip(f"cute-dsl MLA decode unavailable: {reason}")

    torch.manual_seed(0)
    weights = _tiny_mla_weights()
    drafter = _build_mla_drafter(weights, dflash_attention_backend="CUTEDSL")
    g = torch.Generator().manual_seed(42)
    captured = torch.randn(MLA_SHORT_CTX_LEN, MLA_HIDDEN * NUM_CAPTURE, generator=g) * 0.5
    noise = torch.randn(MLA_BLOCK, MLA_HIDDEN, generator=g) * 0.5

    out = _run_mla_block_decode(drafter, [(captured, noise)], paged=True)
    expected = _reference_mla_block_decode(
        weights, captured.to(torch.bfloat16), noise.to(torch.bfloat16)
    )
    diff = (out[0] - expected).abs().max().item()
    assert diff < 0.03, f"single-page parity failed: max abs diff {diff}"


def _k31_scope(monkeypatch, drafts=True, role=""):
    """Select the drafting Kimi K3.1 paths (input_commit.configure_k31_engine) for this test:
    ``drafts`` turns on the fused draft tail, ``role="generation"`` also the generation-server
    paths."""
    monkeypatch.setattr(input_commit, "_K31", drafts)
    monkeypatch.setattr(input_commit, "_K31_DRAFTS", drafts)
    monkeypatch.setattr(input_commit, "_K31_ATTENTION_DP", False)
    monkeypatch.setattr(input_commit, "_K31_GENERATION", drafts and role == "generation")


@needs_cuda
@needs_absorbed_mla
def test_mla_dspark_tail_v2_is_bitwise(monkeypatch):
    """The fused tail (``tail_v2_enabled``) changes launches, not values.

    The fused block RoPE kernel (query rope half + block latent norm/rope +
    pool store) and the one-launch context latents must reproduce the
    separate launches bit for bit: a batch of two unequal requests
    through the paged cute-dsl block decode, and the layer-major context
    latents against the per-layer ones.
    """
    import tensorrt_llm._torch.models.modeling_dspark as md

    reason = md.cute_dsl_mla_decode_unavailability_reason()
    if reason is not None:
        pytest.skip(f"cute-dsl MLA decode unavailable: {reason}")

    torch.manual_seed(0)
    weights = _tiny_mla_weights()
    drafter = _build_mla_drafter(weights, dflash_attention_backend="CUTEDSL")
    g = torch.Generator().manual_seed(42)
    requests = [
        (
            torch.randn(L, MLA_HIDDEN * NUM_CAPTURE, generator=g) * 0.5,
            torch.randn(MLA_BLOCK, MLA_HIDDEN, generator=g) * 0.5,
        )
        for L in (MLA_CTX_LEN, MLA_SHORT_CTX_LEN)
    ]
    _k31_scope(monkeypatch, drafts=False)
    base = _run_mla_block_decode(drafter, requests, paged=True)
    captured = requests[0][0].to("cuda", torch.bfloat16)
    projected = drafter.project_target_hidden(captured)
    positions = torch.arange(37, 37 + captured.shape[0], device="cuda")
    ctx_base, _ = drafter.precompute_context_kv(projected, positions)

    _k31_scope(monkeypatch)
    fused = _run_mla_block_decode(drafter, requests, paged=True)
    ctx_fused, _ = drafter.precompute_context_kv(projected, positions)

    assert ctx_base is not None and ctx_fused is not None
    assert torch.equal(fused.view(torch.int32), base.view(torch.int32))
    assert torch.equal(ctx_fused.view(torch.int16), ctx_base.view(torch.int16))


@needs_cuda
def test_mla_dspark_auto_backend_resolves_to_cutedsl():
    """AUTO is the one-pass kernel, and it must reach the dispatch as such.

    Asserting the dispatch and not just the field: every variant returns the
    same shape, so a default that resolved but never reached
    _mla_block_decode_variant would be silent.
    """
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_dspark import (
        MLADSparkForCausalLM,
        cute_dsl_mla_decode_unavailability_reason,
    )

    reason = cute_dsl_mla_decode_unavailability_reason()
    if reason is not None:
        pytest.skip(f"cute-dsl MLA decode unavailable: {reason}")
    model_config = ModelConfig(pretrained_config=_tiny_mla_config(), attn_backend="VANILLA")
    drafter = MLADSparkForCausalLM(model_config, dflash_attention_backend="AUTO")
    assert drafter.dflash_attention_backend == "CUTEDSL"
    assert drafter._mla_block_decode_variant(paged=True) == "cute_dsl"


@needs_cuda
def test_gqa_dspark_auto_backend_prefers_trtllm_and_degrades():
    """AUTO on the GQA drafter follows the op set's own availability probe.

    VANILLA needs the optional flash-attn package and TRTLLM needs flashinfer
    on SM100/SM103, so AUTO must consult the probe rather than assume either.
    """
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_dspark import GQADSparkForCausalLM
    from tensorrt_llm._torch.speculative.dflash_attention import (
        dflash_trtllm_gen_unavailability_reason,
    )

    model_config = ModelConfig(pretrained_config=_tiny_config(True), attn_backend="VANILLA")
    drafter = GQADSparkForCausalLM(model_config, dflash_attention_backend="AUTO")
    expected = "VANILLA" if dflash_trtllm_gen_unavailability_reason() else "TRTLLM"
    assert drafter.dflash_attention_backend == expected


def test_mla_dspark_still_rejects_an_unknown_backend():
    """Dropping the VANILLA-only guard must not drop the typo check."""
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_dspark import MLADSparkForCausalLM

    model_config = ModelConfig(pretrained_config=_tiny_mla_config(), attn_backend="VANILLA")
    with pytest.raises(ValueError, match="attention backend must be one of"):
        MLADSparkForCausalLM(model_config, dflash_attention_backend="FLASHINFER")


def test_gqa_dspark_rejects_the_mla_only_backend():
    """CUTEDSL is MLA-only; the GQA drafter must not accept it silently."""
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_dspark import GQADSparkForCausalLM

    model_config = ModelConfig(pretrained_config=_tiny_config(True), attn_backend="VANILLA")
    with pytest.raises(ValueError, match="attention backend must be one of"):
        GQADSparkForCausalLM(model_config, dflash_attention_backend="CUTEDSL")


def test_mla_dspark_rope_conventions_agree_on_scores():
    """The drafter's adjacent-pair RoPE must be the HF one up to a lane swap.

    The block decode moved off the HF layout onto the layout the fused
    RMSNorm/RoPE kernel consumes. That is only sound because the permutation
    cancels inside q_rope . k_rope -- and only if EVERY producer switches. The
    negative control is the half-migrated state, which is silent in accuracy and
    shows up solely as lower acceptance length.
    """
    from tensorrt_llm._torch.models.modeling_dspark import (
        apply_dspark_rotary_batched,
        build_dspark_mla_yarn_freqs_cis,
        build_dspark_mla_yarn_rope,
    )

    torch.manual_seed(0)
    dim, batch, blk, heads = 64, 3, 8, 4
    params = dict(
        dim=dim,
        base=50000.0,
        scaling_factor=32.0,
        original_max_position_embeddings=32768,
        max_position_embeddings=256,
        beta_fast=32.0,
        beta_slow=1.0,
        mscale=1.0,
        mscale_all_dim=1.0,
        device="cpu",
    )
    cos, sin = build_dspark_mla_yarn_rope(**params)
    freqs = build_dspark_mla_yarn_freqs_cis(**params)

    pos = torch.arange(blk)
    q = torch.randn(batch, blk, heads, dim)
    k = torch.randn(batch, blk, dim)
    fc = freqs[pos].unsqueeze(0).expand(batch, blk, dim // 2)

    hf_q = _hf_apply_rope(q, cos[pos].view(1, blk, 1, dim), sin[pos].view(1, blk, 1, dim))
    hf_k = _hf_apply_rope(k, cos[pos].view(1, blk, dim), sin[pos].view(1, blk, dim))
    ap_q = apply_dspark_rotary_batched(q, fc)
    ap_k = apply_dspark_rotary_batched(k, fc)

    perm = torch.empty(dim, dtype=torch.long)
    perm[: dim // 2] = torch.arange(0, dim, 2)
    perm[dim // 2 :] = torch.arange(1, dim, 2)
    torch.testing.assert_close(hf_q, ap_q[..., perm], atol=1e-5, rtol=1e-5)

    hf_score = torch.einsum("bshd,bsd->bsh", hf_q, hf_k)
    ap_score = torch.einsum("bshd,bsd->bsh", ap_q, ap_k)
    torch.testing.assert_close(hf_score, ap_score, atol=1e-4, rtol=1e-4)

    # Negative control: only q migrated.
    mixed = torch.einsum("bshd,bsd->bsh", ap_q, hf_k)
    assert (mixed - hf_score).abs().max() > 1e-2, (
        "mixing the two RoPE conventions must change the scores; if it does not, "
        "this test cannot catch a half-finished migration"
    )


def test_mla_block_fixup_stays_inside_the_allocation():
    """A context that fills its allocation must still leave the block room.

    The bound comes from dflash.py, so it is called here rather than restated: a
    test computing `allocated - block_size` itself would still pass against a path
    truncating to `allocated`. The MLA writes the block's latents at
    ctx_len..ctx_len+block_size, so that regression puts the first on the first
    unallocated page, clamped from a negative placeholder to 0 -- another request's.
    """
    from tensorrt_llm._torch.models.modeling_dspark import _build_mla_block_fixup
    from tensorrt_llm._torch.speculative.dflash import dflash_allocated_ctx_limit

    page_size, block_size, allocated_pages = 8, 3, 2
    allocated = allocated_pages * page_size
    # Entries past the allocation are the clamped placeholders: physical 0.
    page_tables = torch.tensor([[41, 42, 0, 0]])

    ctx_len = dflash_allocated_ctx_limit(torch.tensor([allocated_pages]), page_size, block_size)
    fixup = _build_mla_block_fixup(ctx_len, page_tables, block_size, page_size)

    # Exactly the last allocated page, not merely a subset of the allocation:
    # `<= {41, 42}` also passes for a block that landed a page early.
    assert set(fixup.pages.flatten().tolist()) == {42}
    assert int(fixup.seq_lens_i32[0]) <= allocated

    # Negative control: the value the production path yields if the block room
    # is dropped. It must reach the unallocated page, or this bound is untested.
    overrun = _build_mla_block_fixup(torch.tensor([allocated]), page_tables, block_size, page_size)
    assert 0 in overrun.pages.flatten().tolist()


def test_mla_rope_table_follows_runtime_max_seq_len():
    """The position table is sized by what is served, not what is advertised.

    K3 declares max_position_embeddings = 1,048,576; at complex64 that table is
    ~256 MiB per rank, built through full-size fp32 cos/sin. The served
    max_seq_len is what the context cache is bounded by, so the table follows
    it. Only the length moves -- YaRN's correction range is computed from
    original_max_position_embeddings.
    """
    from tensorrt_llm._torch.models.modeling_dspark import _resolve_dspark_mla_rope_params

    cfg = _tiny_mla_config()
    cfg.max_position_embeddings = 1 << 20

    advertised = _resolve_dspark_mla_rope_params(cfg)
    served = _resolve_dspark_mla_rope_params(cfg, SimpleNamespace(max_seq_len=4096))

    assert advertised["max_positions"] == 1 << 20
    assert served["max_positions"] == 4096
    # the YaRN inputs that decide the rotation must not move with it
    for key in ("theta", "scaling_factor", "original_max_positions", "beta_fast", "beta_slow"):
        assert advertised[key] == served[key]


@pytest.mark.parametrize(
    "max_ctx,checkpoint_block_size,max_draft_len",
    [
        (8205, None, 7),  # the shipped recipe: no block_size, fallback K+1 = 8
        (8205, 7, 7),  # a checkpoint declaring a window NARROWER than the verify group
        (4104, 16, 3),  # ... and one declaring a WIDER window
        (1026, 2, 1),
    ],
)
def test_dflash_position_ceiling_covers_both_index_paths(
    max_ctx, checkpoint_block_size, max_draft_len
):
    """The published ceiling must exceed every index the forward can produce.

    Two independent position sets read the same table, and they do not have the
    same reach: the block decode runs to ctx_len + block_size - 1 while the
    context path runs to ctx_len + max_draft_len. Sizing for either one alone is
    short whenever the other is wider, which is why the ceiling takes a max.

    max_ctx here is the RUNTIME value (attn_metadata.max_seq_len, what ctx_len
    is clamped to), not model_config.max_seq_len -- 8205 is the measured value
    for a configured 8192 with max_draft_len 7.
    """
    from tensorrt_llm._torch.speculative.dflash import dflash_position_ceiling

    block_size = checkpoint_block_size or (max_draft_len + 1)
    ceiling = dflash_position_ceiling(max_ctx, block_size, max_draft_len)

    # dflash.py: query_position_ids = clamp(ctx_len + num_accepted) + j
    worst_block = max_ctx + block_size - 1
    # dflash.py: ctx_position_ids = ctx_len + [0, max_draft_len]
    worst_ctx = max_ctx + max_draft_len

    assert ceiling > worst_block, (
        f"ceiling {ceiling} does not cover block decode index {worst_block} "
        f"(max_ctx {max_ctx}, block_size {block_size})"
    )
    assert ceiling > worst_ctx, (
        f"ceiling {ceiling} does not cover context index {worst_ctx} "
        f"(max_ctx {max_ctx}, max_draft_len {max_draft_len})"
    )
    # and no more than one position of slack, so it cannot quietly grow
    assert ceiling == max(worst_block, worst_ctx) + 1


@needs_cuda
def test_mla_rope_table_prefers_the_runtime_ceiling_over_the_config_cap():
    """A worker-published ceiling replaces the config-derived cap outright.

    Not max() of the two: with max_seq_len unset the config cap is the
    checkpoint's advertised max_position_embeddings (1,048,576 for K3), and
    taking the larger would rebuild exactly the ~256 MiB table the cap exists to
    avoid. Exercises the real _mla_freqs_cis, so it also pins that the table is
    still lazy enough to see an attribute set after construction.
    """
    drafter = _build_mla_drafter(_tiny_mla_weights())
    # construction-time cap: the plain config value, no lookahead baked in
    assert drafter._mla_rope_params["max_positions"] == _tiny_mla_config().max_position_embeddings

    drafter._runtime_position_ceiling = 8213
    table = drafter._mla_freqs_cis(torch.device("cuda"))
    assert table.shape[0] == 8213, (
        f"table has {table.shape[0]} positions, expected the published ceiling 8213"
    )


@needs_cuda
def test_mla_drafter_rejects_a_checkpoint_missing_backbone_weights():
    """Only lm_head may be absent; a truncated backbone must not load quietly.

    The generic loader skips a module whose whole subtree filters to nothing,
    so allow_partial_loading=False would not catch this either -- the check has
    to come from the drafter's own module tree.
    """
    weights = _tiny_mla_weights()
    drafter = _build_mla_drafter(weights)

    # Module-granular on purpose: a fused module (gate_up_proj) is stored
    # unfused, and dropping half is a parameter-level gap the loader's naming
    # cannot see. Derive the prefix -- DFlash checkpoints omit `model.`.
    victim = next(k for k in weights if k.endswith("self_attn.o_proj.weight"))
    truncated = {k: v for k, v in weights.items() if k != victim}
    assert len(truncated) == len(weights) - 1

    with pytest.raises(ValueError, match="WEIGHTS_SHARED_WITH_TARGET"):
        drafter.load_weights(truncated)


@needs_cuda
@pytest.mark.parametrize("victim", ["context_proj.weight", "context_norm.weight"])
def test_mla_drafter_requires_the_wrapper_owned_tensors(victim):
    """fc / hidden_norm are built FROM the checkpoint, so no module walk sees them.

    They live on the wrapper, not on draft_model_full, and the extraction is
    `if <name> in remapped`. Without an explicit requirement a checkpoint that
    omits them loads clean and the drafter runs with no capture projection:
    has_target_features stays False, _ctx_len never advances, and it drafts
    from an empty context for the life of the process.
    """
    weights = _tiny_mla_weights()
    drafter = _build_mla_drafter(weights)

    assert victim in weights, "fixture no longer ships the TorchSpec spelling"
    truncated = {k: v for k, v in weights.items() if k != victim}

    with pytest.raises(ValueError, match="wrapper owns"):
        drafter.load_weights(truncated)


@needs_cuda
def test_mla_drafter_rejects_a_partial_fused_component_set():
    """One of q/k/v present is not the module being present.

    The fused load path accepts a subset under allow_partial_loading and
    leaves the absent shards at torch.empty -- uninitialised device memory,
    not zeros -- so the check has to require every component, not any.
    """
    weights = _tiny_mla_weights()
    drafter = _build_mla_drafter(weights)

    # gate_proj/up_proj, NOT an unfused module: the checkpoint stores them
    # separately and the module tree names them once as mlp.gate_up_proj, so
    # dropping one is the only way to reach the fused branch of _supplied.
    # (kv_b_proj would exercise the plain _has path and duplicate the
    # missing-backbone test above.)
    victim = next(k for k in weights if k.endswith("mlp.gate_proj.weight"))
    assert any(k.endswith("mlp.up_proj.weight") for k in weights), (
        "the surviving half of the fused pair must be present, or this is not "
        "testing the fused branch"
    )
    truncated = {k: v for k, v in weights.items() if k != victim}

    with pytest.raises(ValueError, match="WEIGHTS_SHARED_WITH_TARGET"):
        drafter.load_weights(truncated)


def test_mla_dspark_raises_when_the_requested_backend_cannot_run(monkeypatch):
    """An explicit backend the build cannot serve must not degrade silently.

    The old behaviour fell through ``_mla_block_decode_variant`` to the eager
    reference: identical output, orders slower, nothing raised. Only a log line
    distinguished it, and that line named the GQA op set this drafter never
    loads.
    """
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_dspark import MLADSparkForCausalLM

    monkeypatch.setattr(MLADSparkForCausalLM, "_mla_decode_op", staticmethod(lambda: None))
    model_config = ModelConfig(pretrained_config=_tiny_mla_config(), attn_backend="VANILLA")
    with pytest.raises(ValueError, match="trtllm_batch_decode_with_kv_cache_mla"):
        MLADSparkForCausalLM(model_config, dflash_attention_backend="TRTLLM")


def test_mla_dspark_auto_does_not_degrade_to_the_eager_reference(monkeypatch):
    """AUTO on this family propagates the reason instead of falling back.

    The GQA drafter degrades because VANILLA/FlashAttention is a real path on a
    smaller part. This drafter needs a 288 GB Blackwell part to hold the target
    at all, so the eager reference is never the answer -- see
    ``_auto_fallback_attention_backend = None``.
    """
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models import modeling_dspark
    from tensorrt_llm._torch.models.modeling_dspark import MLADSparkForCausalLM

    # AUTO's pick is CUTEDSL; make it unavailable, and TRTLLM too, so a
    # degrade to either kernel backend would also be caught.
    monkeypatch.setattr(
        modeling_dspark, "cute_dsl_mla_decode_unavailability_reason", lambda: "probe says no"
    )
    monkeypatch.setattr(MLADSparkForCausalLM, "_mla_decode_op", staticmethod(lambda: None))
    model_config = ModelConfig(pretrained_config=_tiny_mla_config(), attn_backend="VANILLA")
    with pytest.raises(ValueError, match="does not degrade"):
        MLADSparkForCausalLM(model_config, dflash_attention_backend="AUTO")


def test_gqa_dspark_auto_still_degrades(monkeypatch):
    """The base policy is unchanged: a GQA drafter falls back rather than raise."""
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models import modeling_dflash
    from tensorrt_llm._torch.models.modeling_dspark import GQADSparkForCausalLM

    monkeypatch.setattr(
        modeling_dflash, "dflash_trtllm_gen_unavailability_reason", lambda: "probe says no"
    )
    model_config = ModelConfig(pretrained_config=_tiny_config(True), attn_backend="VANILLA")
    drafter = GQADSparkForCausalLM(model_config, dflash_attention_backend="AUTO")
    assert drafter.dflash_attention_backend == "VANILLA"
