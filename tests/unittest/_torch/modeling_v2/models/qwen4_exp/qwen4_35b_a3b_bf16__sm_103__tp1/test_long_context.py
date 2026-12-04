# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B (BF16): the long-context path, against the built-in implementation.

Above the QSA indexer budget (2048 tokens) every full-attention layer selects: it scores the
compressed index keys, keeps the top `block_topk` groups, expands them to tokens and attends over
those alone. And the operator's release deployment (`RELEASE`: `max_num_tokens` 32768 without
chunked prefill, `max_batch_size` 16, half the free memory for the KV cache, `max_seq_len` 32768
or unset, which resolves to `max_position_embeddings`, 1048576) puts positions far past where a
rope that evaluates `sin`/`cos` on the fly holds its phase. Four layers of checks:

* **Routing** (CPU): the release options, with and without `max_seq_len`, with MTP at depth 3
  and the encoder limits, resolve to the target under `modeling_v2="require"`.
* **The rope** (one GPU, no engine): the target's fp32 cos|sin table is the built-in's bit for
  bit, and both planes' norm + rope (`_attention_rope`) match the built-in's (its fused
  `fused_qkv_gemma_rmsnorm_rope_gate` on the main plane, its QSA indexer's norm and
  `MRotaryEmbedding` on the index plane) at positions up to 1048575, text and 3-D.
* **The layer** (one GPU, the 4-layer cut of `test_forward.py`, whose layer 3 is the QSA
  attention): inside the target engine, every sparse step of layer 3 is also run through the
  built-in QSA backend (`tensorrt_llm/_torch/attention/backends/sparse/qsa/`) on the *same*
  projection row and the *same* cache history (`_QsaProbe`): the built-in's rope, K/V store,
  index store and compression, index scores, Top-K selection, expansion and sparse GQA, then the
  caches are put back and the target runs. Contexts of about 3k, 16k and 32k tokens and one past
  32768 positions, each prefilled whole and followed by decode steps.
* **The model** (one GPU, the whole checkpoint, `RELEASE` without speculation): for about 3k-,
  16.8k- and 32k-token prompts that ask for a record a seventh of the way back, the greedy answer
  is the record and the built-in's tokens, and the logits stay within the envelope a second
  build of the built-in measures; twelve pass-key prompts of 3k-24k tokens served at once each
  return their key; at `max_seq_len` 32768 and unset. Each engine runs in a process of its own
  (`_engine_main`). The built-in oracle runs with `max_seq_len` unset: with it set to 32768 the
  built-in corrupts or crashes on concurrent long prompts (the operator's measurement; here an
  illegal memory access on the pass-key batch), a defect on its own sparse path.

Tolerances are stated where they are asserted, each with what it is measured against.
"""

from __future__ import annotations

import copy
import gc
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from . import _helpers as H

#: The operator's release deployment of this checkpoint (`examples/configs/curated/
#: qwen4-35b-a3b-bf16.yaml` on the release branch), `max_seq_len` 32768; the release drops it.
RELEASE = dict(
    trust_remote_code=True,
    max_batch_size=16,
    max_num_tokens=32768,
    max_seq_len=32768,
    enable_chunked_prefill=False,
    encoder_max_batch_size=8,
    encoder_max_num_tokens=65536,
    cuda_graph_config=dict(enable_padding=True, max_batch_size=16),
    kv_cache_config=dict(enable_block_reuse=False, free_gpu_memory_fraction=0.5),
    speculative_config=dict(decoding_type="MTP", max_draft_len=3),
)
#: `max_seq_len` settings of the release: set, and unset (resolves to 1048576).
SETTINGS = {"max_seq_len=32768": 32768, "max_seq_len=unset": None}

#: The QSA indexer budget: attention is dense up to it and selects above it.
INDEXER_BUDGET = 2048

_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="runs on a GPU")


def _release(max_seq_len: int | None, *, speculation: bool = True) -> dict:
    options = copy.deepcopy(RELEASE)
    if max_seq_len is None:
        del options["max_seq_len"]
    else:
        options["max_seq_len"] = max_seq_len
    if not speculation:
        del options["speculative_config"]
    return options


def _modeling():
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_bf16__sm_103__tp1 import (
        modeling,
    )

    return modeling


# ------------------------------------------------------------------ routing, on CPU ---


@pytest.mark.cpu_only
@pytest.mark.parametrize("speculation", [True, False], ids=["mtp3", "no-spec"])
@pytest.mark.parametrize("setting", list(SETTINGS))
def test_the_release_deployment_resolves_to_the_target(tmp_path, monkeypatch, setting, speculation):
    """The release options, as the loader resolves them on this checkpoint's config.json, land on
    the target under `require` and `auto`, with `max_seq_len` 32768 and unset."""
    from .test_routing import _TARGET, _checkpoint, _loaded, _resolve

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 3))
    monkeypatch.delenv("TRTLLM_USE_GDN_REPLAY", raising=False)
    path = _checkpoint(tmp_path)
    options = _release(SETTINGS[setting], speculation=speculation)
    llm_args, model_config = _loaded(path, "require", options=options)
    assert llm_args.max_seq_len == SETTINGS[setting]
    assert llm_args.max_num_tokens == 32768 and llm_args.max_batch_size == 16
    assert not llm_args.enable_chunked_prefill
    assert (llm_args.encoder_max_batch_size, llm_args.encoder_max_num_tokens) == (8, 65536)
    if speculation:
        assert model_config.spec_config.max_draft_len == 3
    for mode in ("require", "auto"):
        assert _resolve(path, mode, options=options) is _TARGET, mode


# ------------------------------------------------------------- the rope, one GPU ---

#: The checkpoint's rope: theta, the rotary prefix of each head, interleaved mRoPE sections.
_THETA = 1e7
_ROTARY_DIM = 64
_MROPE_SECTION = (11, 11, 10)
_MAX_POSITION_EMBEDDINGS = 1048576
#: Position ranges the rope is checked over, the last one ending at the table's last row.
_POSITION_RANGES = ((0, 32768), (32768, 131072), (131072, _MAX_POSITION_EMBEDDINGS))
#: Each side against the fp64 evaluation of the same rotation over the same table
#: (`qwen4_exp_qk_norm_rope.reference`), in ulp of the row's largest element: the band the entry
#: is certified to. The built-in's index query is rounded twice (its norm's bf16 output, then
#: its rope's), so the two sides may differ by both bands together.
_ROPE_MAX_ULP = 2.0
_ROPE_MAX_ULP_BETWEEN = 2 * _ROPE_MAX_ULP


def _text_config():
    from tensorrt_llm._torch.configs import Qwen4ExpTextConfig

    from .test_routing import _CONFIG

    return Qwen4ExpTextConfig(**copy.deepcopy(_CONFIG["text_config"]))


def _builtin_pos_embd(text):
    """The rope parameters the built-in attention and its QSA indexer are built with (read off
    a copy: `RopeParams.from_config` folds the rope block into the config it reads)."""
    from tensorrt_llm._torch.attention.backends.interface import (
        PositionalEmbeddingParams,
        RopeParams,
    )
    from tensorrt_llm.functional import PositionEmbeddingType

    text = copy.deepcopy(text)
    rope = getattr(text, "rope_parameters", None) or text.rope_scaling
    return PositionalEmbeddingParams(
        type=PositionEmbeddingType.mrope,
        rope=RopeParams.from_config(text),
        mrope_section=list(rope["mrope_section"]),
        mrope_interleaved=bool(rope.get("mrope_interleaved", False)),
    )


def _builtin_indexer(text, pos_embd, sparse_params):
    """The built-in QSA indexer module (its norms, its rope and its Top-K), on `text`."""
    from tensorrt_llm._torch.attention.backends.sparse.qsa.indexer import QSAIndexer

    attention = SimpleNamespace(
        pretrained_config=SimpleNamespace(
            torch_dtype=torch.bfloat16, rms_norm_eps=text.rms_norm_eps
        ),
        hidden_size=text.hidden_size,
        pos_embd_params=pos_embd,
    )
    return QSAIndexer(attention, sparse_params).cuda()


def _ulp(x: torch.Tensor) -> torch.Tensor:
    """One bf16 ulp at each row's largest magnitude, `[rows, 1]`."""
    peak = x.float().abs().amax(dim=-1, keepdim=True).clamp_min(2.0**-100)
    return torch.exp2(torch.floor(torch.log2(peak)) - 7)


def _max_ulps(got: torch.Tensor, want: torch.Tensor) -> float:
    """The largest element difference in ulps of its row's scale; rows are the last dim."""
    got, want = got.float().flatten(0, -2), want.float().flatten(0, -2)
    return float(((got - want).abs() / _ulp(want)).max()) if want.numel() else 0.0


def _rope_core(table: torch.Tensor):
    """The core fields `_attention_rope` reads, at this checkpoint's geometry."""
    return SimpleNamespace(
        heads_q=16,
        heads_kv=2,
        head_dim=256,
        index_heads=4,
        index_kv_heads=1,
        index_head_dim=128,
        index_col=9216,
        rotary_dim=_ROTARY_DIM,
        eps=1e-6,
        mrope_section=_MROPE_SECTION,
        _cos_sin=table,
    )


@_gpu
def test_the_rope_table_is_the_builtins_bit_for_bit():
    """Every row of the target's table (`Qwen435bA3bBf16Core._rope_table`) is the built-in's
    (`RopeParams.create_rope_const_params`, which its attention and QSA indexer read), and it
    reaches `max_position_embeddings` plus the verify overhang at `max_seq_len` unset."""
    M = _modeling()
    text = _text_config()
    builtin = _builtin_pos_embd(text).rope.create_rope_const_params(interleave=False)[1]
    builtin = builtin.reshape(_MAX_POSITION_EMBEDDINGS, _ROTARY_DIM)
    rows = _MAX_POSITION_EMBEDDINGS + 2 * M._pool.MAX_VERIFY_WIDTH
    ns = SimpleNamespace(rope_rows=rows, rotary_dim=_ROTARY_DIM, theta=_THETA)
    table = M.Qwen435bA3bBf16Core._rope_table(ns, torch.device("cuda"))
    assert table.shape == (rows, _ROTARY_DIM) and table.dtype == torch.float32
    assert torch.equal(table[:_MAX_POSITION_EMBEDDINGS], builtin)


def _random_positions(gen, lo: int, hi: int, tokens: int, spatial: bool) -> torch.Tensor:
    """`[3, tokens]` int32 positions in `[lo, hi)`: three equal rows (text), or with `spatial`
    the temporal row and two smaller grid rows (an image's), as the input processor makes."""
    t = torch.randint(lo, hi, (tokens,), generator=gen)
    if not spatial:
        return torch.stack([t, t, t]).to(torch.int32)
    h = (t - torch.randint(0, 64, (tokens,), generator=gen)).clamp_min(0)
    w = (t - torch.randint(0, 64, (tokens,), generator=gen)).clamp_min(0)
    return torch.stack([t, h, w]).to(torch.int32)


@_gpu
@pytest.mark.parametrize("spatial", [False, True], ids=["text", "3d"])
@pytest.mark.parametrize("tokens", [16, 2048], ids=["decode-launch", "prefill-launch"])
@pytest.mark.parametrize("lo,hi", _POSITION_RANGES, ids=lambda v: str(v))
def test_both_planes_rope_match_the_builtin_past_32768(lo, hi, tokens, spatial):
    """`_attention_rope` on a projection row against the built-in's rope of the same row, over
    each one's own table: the main q/k heads against `fused_qkv_gemma_rmsnorm_rope_gate` (the
    built-in attention's fused prologue, fed the same q|gate interleaved row), the index query
    against the built-in indexer's gemma norm and `MRotaryEmbedding`; and both against the fp64
    rotation, where the target is within the entry's band at every position. 2048 tokens reach
    the CuTe DSL launch (from 1024), 16 the Triton one."""
    from tensorrt_llm._torch.attention.backends.sparse.qsa.indexer import _position_coordinates
    from tensorrt_llm._torch.attention.kernels.fused_qk_norm_rope_gate import (
        fused_qkv_gemma_rmsnorm_rope_gate,
    )
    from tensorrt_llm.llmapi.llm_args import QSASparseAttentionConfig as QsaConfig

    M = _modeling()
    if tuple(torch.cuda.get_device_capability()) != M._ARCH:
        pytest.skip("the target's rope runs on sm_103")
    text = _text_config()
    pos_embd = _builtin_pos_embd(text)
    indexer = _builtin_indexer(text, pos_embd, QsaConfig().to_sparse_params(pretrained_config=text))
    builtin_table = indexer.rotary_emb.rotary_cos_sin  # [P, 2, pairs]
    ns = SimpleNamespace(
        rope_rows=_MAX_POSITION_EMBEDDINGS + 2 * M._pool.MAX_VERIFY_WIDTH,
        rotary_dim=_ROTARY_DIM,
        theta=_THETA,
    )
    table = M.Qwen435bA3bBf16Core._rope_table(ns, torch.device("cuda"))
    core = _rope_core(table)

    gen = torch.Generator().manual_seed(lo + tokens + spatial)
    dev = torch.device("cuda")
    proj = (torch.randn(tokens, 9984, generator=gen) * 2).to(dev, torch.bfloat16)
    weights = [
        (torch.randn(d, generator=gen) * 0.3).to(dev, torch.bfloat16) for d in (256, 256, 128, 128)
    ]
    L = SimpleNamespace(q_norm=weights[0], k_norm=weights[1], idx_qn=weights[2], idx_kn=weights[3])
    pos3 = _random_positions(gen, lo, hi, tokens, spatial).to(dev)
    raw = proj.clone()

    index_scratch = torch.empty(tokens, 768, dtype=torch.bfloat16, device=dev)
    M._attention_rope(core, proj, index_scratch, L, pos3)
    q_index = M._index_query(core, index_scratch)

    q, k, v, gate = torch.split(raw[:, :9216], [4096, 512, 512, 4096], 1)
    interleaved = torch.stack([q.view(tokens, 16, 256), gate.view(tokens, 16, 256)], 2)
    qkv_builtin = torch.cat([interleaved.reshape(tokens, 8192), k, v], 1).contiguous()
    packed, _ = fused_qkv_gemma_rmsnorm_rope_gate(
        qkv_builtin, L.q_norm, L.k_norm, builtin_table, pos3, 1e-6, 16, 2, 256, _ROTARY_DIM,
        _MROPE_SECTION,
    )  # fmt: skip
    main_ulps = _max_ulps(
        proj[:, :4608].view(tokens, 18, 256), packed[:, :4608].view(tokens, 18, 256)
    )

    q_raw = raw[:, 9216 : 9216 + 512].view(tokens, 4, 128)
    indexer.q_layernorm.weight.data.copy_(L.idx_qn)
    q_ref = indexer.q_layernorm(q_raw.reshape(-1, 128)).reshape_as(q_raw)
    q_ref = indexer._apply_rope(q_ref, _position_coordinates(pos3.view(3, 1, tokens), tokens))
    index_ulps = _max_ulps(q_index, q_ref)

    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qwen4_exp_qk_norm_rope import (  # noqa: E501
        qwen4_exp_qk_norm_rope,
    )

    exact_proj, exact_index = qwen4_exp_qk_norm_rope.reference(
        raw, torch.empty_like(q_index), pos3, table, L.q_norm, L.k_norm, L.idx_qn, num_heads_q=16,
        num_heads_k=2, head_dim=256, index_heads=4, index_head_dim=128, index_q_col=9216,
        rotary_dim=_ROTARY_DIM, eps=1e-6, mrope_section1=_MROPE_SECTION[1],
        mrope_section2=_MROPE_SECTION[2], index_mrope_section1=_MROPE_SECTION[1],
        index_mrope_section2=_MROPE_SECTION[2],
    )  # fmt: skip
    exact_main = exact_proj[:, :4608].view(tokens, 18, 256)
    errors = {
        "target main": _max_ulps(proj[:, :4608].view(tokens, 18, 256), exact_main),
        "target index": _max_ulps(q_index, exact_index),
        "builtin main": _max_ulps(packed[:, :4608].view(tokens, 18, 256), exact_main),
        "builtin index": _max_ulps(q_ref, exact_index),
    }
    print(f"[rope {lo}..{hi} x{tokens} {'3d' if spatial else 'text'}] target vs builtin: main "
          f"{main_ulps:.2f} ulp, index {index_ulps:.2f} ulp; vs fp64: "
          + ", ".join(f"{k} {v:.2f}" for k, v in errors.items()))  # fmt: skip
    assert errors["target main"] <= _ROPE_MAX_ULP, errors
    assert errors["target index"] <= _ROPE_MAX_ULP, errors
    assert main_ulps <= _ROPE_MAX_ULP_BETWEEN, main_ulps
    assert index_ulps <= _ROPE_MAX_ULP_BETWEEN, index_ulps
    # The v heads and everything past the index query are not the rope's.
    assert torch.equal(proj[:, 4608:], raw[:, 4608:])


# ------------------------------------------------------------- the layer, one GPU ---

#: The probe's contexts: prompt tokens, each prefilled whole, then `LAYER_DECODE_STEPS` decode
#: steps. `past-32768` puts its last prompt rows and every decode row at positions >= 32768.
LAYER_CONTEXTS = {"3k": 3000, "16k": 16384, "32k": 32000, "past-32768": 33500}
LAYER_DECODE_STEPS = 3
#: The probe engine's limits: the longest context and its decode steps, one prompt per step.
LAYER_MAX_SEQ_LEN = 40960
LAYER_MAX_NUM_TOKENS = 34816

#: Index query (rounded twice on the built-in's side) and the stored K / compressed index
#: keys, target against built-in: the two sides' rope bands together.
LAYER_MAX_ULP = _ROPE_MAX_ULP_BETWEEN
#: Index scores, `|target - builtin| / max |builtin|` over each row's visible blocks: fp32 dot
#: products of index queries that differ by the rounding above.
LAYER_MAX_SCORE_REL = 0.02
#: A selection difference is a tie when the block's built-in score is within this many times the
#: row's largest score difference of the row's boundary (its `block_topk`-th) score.
TIE_WIDTH = 2.0
#: Sparse GQA of the target's own selection, by the built-in's kernel on the target's caches.
LAYER_ATTN_SAME_SELECTION_ULP = 4.0
#: The target's attention output against the built-in's own (its own rope, caches and
#: selection). Rows whose selections agree differ by the rounding of their inputs alone. Rows
#: whose selections swap boundary ties attend over other groups, by however much attention
#: those carry: every row stays far above what a wrong selection gives (cosine well below 0.9
#: across most rows), and 99% of rows stay at the agreeing rows' level.
LAYER_ATTN_MIN_COSINE_AGREEING = 0.9999
LAYER_ATTN_MIN_COSINE = 0.95
LAYER_ATTN_MIN_P01_COSINE = 0.999


class _QsaProbe:
    """Runs the built-in QSA backend inside the target's sparse attention steps and compares.

    Patched onto the target's modeling module (its forward looks each function up there). On a
    step whose longest sequence is past the indexer budget, before the target writes anything
    for the step (`_index_plane`), the probe saves the step's pages of the K/V, index and position
    planes, runs the built-in on the step's raw projection (what `_attention_rope` was handed),
    keeps what it produced, restores the pages and lets the target run. Scores, selection and
    attention are then compared as the target produces them, and the planes once it is done.
    Each sparse step leaves one record in `records`."""

    def __init__(self, M):
        self.M = M
        self.active = False
        self.case = None
        self.md = None
        self.indexer = None
        self.step: dict | None = None
        self.records: list[dict] = []

    # ---- the hooks --------------------------------------------------------------------------

    def install(self, mp: pytest.MonkeyPatch) -> None:
        M = self.M
        orig = dict(
            begin_step=M.Qwen435bA3bBf16Core.begin_step,
            rope=M._attention_rope,
            index_plane=M._index_plane,
            scores=M.qsa_paged_index_scores,
            selection=M._selection,
            sparse_gqa=M._sparse_gqa,
        )

        def begin_step(core, attn_metadata, *args, **kwargs):
            self.md, self.core = attn_metadata, core
            return orig["begin_step"](core, attn_metadata, *args, **kwargs)

        def rope(core, proj, index_scratch, L, pos3):
            raw = proj.clone() if self.active else None
            orig["rope"](core, proj, index_scratch, L, pos3)
            if self.active:
                self.step = dict(raw=raw, pos3=pos3.clone(), L=L, rows=proj.shape[0])
                self.step["q_index"] = M._index_query(core, index_scratch).clone()

        def index_plane(core, proj, i, L, qsa):
            md = self.md
            num_seqs = md.num_seqs
            longest = int(md.kv_lens_runtime[:num_seqs].max()) if num_seqs else 0
            if self.active and longest > core.dense_threshold:
                self._builtin(core, i)
            else:
                self.step = None
            return orig["index_plane"](core, proj, i, L, qsa)

        def scores(*args, **kwargs):
            out = orig["scores"](*args, **kwargs)
            if self.step is not None:
                self.step.setdefault("scores", []).append(out.clone())
            return out

        def selection(core, scores_, visible_blocks, logical, seq_lens_q, topk_indices, row_starts,
                      out, live_cols=None):  # fmt: skip
            orig["selection"](core, scores_, visible_blocks, logical, seq_lens_q, topk_indices,
                              row_starts, out, live_cols)  # fmt: skip
            if self.step is not None:
                self.step.setdefault("blocks", []).append(topk_indices.clone())
                self.step.setdefault("tokens", []).append(out.clone())

        def sparse_gqa(core, kv, q, block_table, selected, request_indices, tpb, query_positions):
            out = orig["sparse_gqa"](core, kv, q, block_table, selected, request_indices, tpb,
                                     query_positions)  # fmt: skip
            if self.step is not None:
                self._compare(core, kv, q, selected, request_indices, query_positions, out)
                self.step = None
            return out

        mp.setattr(M.Qwen435bA3bBf16Core, "begin_step", begin_step)
        mp.setattr(M, "_attention_rope", rope)
        mp.setattr(M, "_index_plane", index_plane)
        mp.setattr(M, "qsa_paged_index_scores", scores)
        mp.setattr(M, "_selection", selection)
        mp.setattr(M, "_sparse_gqa", sparse_gqa)

    # ---- the built-in side ------------------------------------------------------------------

    def _planes(self, i):
        cm = self.md.kv_cache_manager
        kv = cm.get_buffers(i, kv_layout="HND")
        return kv[:, 0], kv[:, 1], cm.get_index_k_buffer(i), cm.get_qsa_position_buffer()

    def _pages(self) -> torch.Tensor:
        """Every page the step's sequences hold, through their current length."""
        md = self.md
        tpb = md.kv_cache_manager.tokens_per_block
        table = md.qsa_block_table
        lens = [int(n) for n in md.kv_lens_runtime[: md.num_seqs].tolist()]
        pages = [table[s, : -(-n // tpb)] for s, n in enumerate(lens)]
        return torch.unique(torch.cat(pages).to(torch.long))

    def _builtin(self, core, i) -> None:
        from tensorrt_llm._torch.attention.backends.sparse.qsa.indexer import _position_coordinates
        from tensorrt_llm._torch.attention.backends.sparse.qsa.kernels import (
            triton_qsa_paged_index_scores,
            triton_qsa_paged_kv_store,
        )
        from tensorrt_llm._torch.attention.backends.sparse.qsa.module import (
            expand_qsa_block_indices,
            qsa_sparse_gqa,
            select_qsa_paged_tokens,
        )
        from tensorrt_llm._torch.attention.backends.sparse.qsa.prims_ts_core import (
            use_prims_ts_indexer,
        )
        from tensorrt_llm._torch.attention.kernels.fused_qk_norm_rope_gate import (
            fused_qkv_gemma_rmsnorm_rope_gate,
        )

        md, step = self.md, self.step
        cfg = core.model_config.pretrained_config
        params = core.model_config.sparse_attention_config.to_sparse_params(pretrained_config=cfg)
        if self.indexer is None:
            self.indexer = _builtin_indexer(cfg, _builtin_pos_embd(cfg), params)
        indexer, L = self.indexer, step["L"]
        indexer.q_layernorm.weight.data.copy_(L.idx_qn)
        indexer.k_layernorm.weight.data.copy_(L.idx_kn)
        n, raw, pos3 = step["rows"], step["raw"], step["pos3"]
        tpb = md.kv_cache_manager.tokens_per_block
        k_cache, v_cache, index_cache, position_cache = planes = self._planes(i)
        pages = self._pages()
        saved = [t[pages].clone() for t in planes]

        # The built-in attention's prologue on its q|gate-interleaved projection row.
        q, k, v, gate = torch.split(raw[:, : core.qkv_width + core.q_width],
                                    [core.q_width, core.kv_width, core.kv_width, core.q_width], 1)  # fmt: skip
        hq, hk, d = core.heads_q, core.heads_kv, core.head_dim
        interleaved = torch.stack([q.view(n, hq, d), gate.view(n, hq, d)], 2).reshape(
            n, 2 * core.q_width
        )
        packed, _ = fused_qkv_gemma_rmsnorm_rope_gate(
            torch.cat([interleaved, k, v], 1).contiguous(), L.q_norm, L.k_norm,
            indexer.rotary_emb.rotary_cos_sin, pos3, core.eps, hq, hk, d, core.rotary_dim,
            tuple(core.mrope_section),
        )  # fmt: skip
        q_ref, k_ref, v_ref = (
            t.reshape(n, -1, d).contiguous()
            for t in torch.split(packed, [core.q_width, core.kv_width, core.kv_width], 1)
        )
        # Its QSA indexer: the query's norm + rope, the raw-key store and the group compression.
        idx = raw[:, core.index_col : core.index_col + core.index_width]
        q_raw = idx[:, : core.index_heads * core.index_head_dim].reshape(n, core.index_heads, -1)
        token_k = idx[:, core.index_heads * core.index_head_dim :].reshape(
            n, core.index_kv_heads, -1
        )
        coords = _position_coordinates(pos3.view(3, 1, n), n)
        qi_ref = indexer.q_layernorm(q_raw.reshape(-1, core.index_head_dim)).reshape_as(q_raw)
        qi_ref = indexer._apply_rope(qi_ref, coords).contiguous()
        indexer.update_cache_and_compress(i, token_k.contiguous(), coords, md)
        req_idx = md.qsa_req_idx_per_token[:n]
        logical = md.qsa_logical_positions[:n]
        seq_lens = md.qsa_sequence_lengths[:n]
        visible = md.qsa_visible_blocks[:n]
        triton_qsa_paged_kv_store(
            k=k_ref, v=v_ref, k_cache=k_cache, v_cache=v_cache,
            request_indices=req_idx, logical_positions=logical, block_table=md.qsa_block_table,
            tokens_per_block=tpb,
        )  # fmt: skip
        context = md.num_contexts > 0
        scores = triton_qsa_paged_index_scores(
            q=qi_ref, index_cache=index_cache, block_table=md.qsa_block_table,
            query_positions=logical, request_indices=req_idx, tokens_per_block=tpb,
            compress_ratio=params.compress_ratio, only_visible_blocks=False, context_rows=context,
        )  # fmt: skip
        blocks = torch.full([n, params.block_topk], -1, dtype=torch.int32, device=raw.device)
        row_starts = torch.zeros([n], dtype=torch.int32, device=raw.device)
        chunk = 4096
        for a in range(0, n, chunk):
            b = min(a + chunk, n)
            select_qsa_paged_tokens(
                qi_ref[a:b], index_cache, logical[a:b], seq_lens[a:b], req_idx[a:b], md, params,
                top_k=indexer.top_k, top_k_output=blocks[a:b], top_k_row_starts=row_starts[a:b],
                visible_blocks=visible[a:b], context_rows=context, expand_blocks=False,
            )  # fmt: skip
        tokens = expand_qsa_block_indices(
            blocks, logical, seq_lens, compress_ratio=params.compress_ratio,
            token_topk=params.token_topk,
        )  # fmt: skip
        out = torch.empty([n, hq, d], dtype=raw.dtype, device=raw.device)
        for a in range(0, n, chunk):
            b = min(a + chunk, n)
            out[a:b] = qsa_sparse_gqa(
                q=q_ref[a:b], k_cache=k_cache, v_cache=v_cache,
                selected_tokens=tokens[a:b], request_indices=req_idx[a:b], metadata=md,
                softmax_scale=core.softmax_scale,
                query_positions=logical[a:b] if context else None,
                compress_ratio=params.compress_ratio if context else None,
            )  # fmt: skip
        step.update(
            slots=self._slots(req_idx, logical, tpb),
            ref_q_index=qi_ref,
            ref_scores=scores,
            ref_blocks=blocks,
            ref_out=out,
            context=context,
            visible=visible.clone(),
            positions=logical.clone(),
            prims_ts_indexer=use_prims_ts_indexer(
                params, qi_ref, tokens_per_block=tpb, is_decode=not context
            ),  # fmt: skip
            params=params,
        )
        step["ref_planes"] = self._written(planes, step["slots"])
        for t, s in zip(planes, saved):
            t[pages] = s

    def _slots(self, req_idx, logical, tpb):
        """The page and in-page row of each of the step's tokens: the plane entries it writes
        (a completed group's compressed key goes in its last member's row, one of the step's)."""
        logical = logical.to(torch.long)
        page = self.md.qsa_block_table[req_idx.to(torch.long), logical // tpb].to(torch.long)
        return page, logical % tpb

    @staticmethod
    def _written(planes, slots):
        """The step's entries of the K, V, index and position planes."""
        page, row = slots
        k_cache, v_cache, index_cache, position_cache = planes
        return [k_cache[page, :, row], v_cache[page, :, row], index_cache[page, row],
                position_cache[page, row]]  # fmt: skip

    # ---- the comparison ---------------------------------------------------------------------

    def _compare(self, core, kv, q, selected, request_indices, query_positions, out) -> None:
        from tensorrt_llm._torch.attention.backends.sparse.qsa.module import qsa_sparse_gqa

        md, step = self.md, self.step
        n = step["rows"]
        params = step["params"]
        rec = dict(case=self.case, rows=n, context=step["context"],
                   max_position=int(step["pos3"].max()), prims_ts_indexer=step["prims_ts_indexer"])  # fmt: skip
        rec["index_q_ulp"] = _max_ulps(step["q_index"], step["ref_q_index"])
        planes = self._written(self._planes(self.layer), step["slots"])
        rec["k_ulp"] = _max_ulps(planes[0], step["ref_planes"][0])
        rec["v_equal"] = bool(torch.equal(planes[1], step["ref_planes"][1]))
        rec["index_ulp"] = _max_ulps(planes[2], step["ref_planes"][2])
        rec["positions_equal"] = bool(torch.equal(planes[3], step["ref_planes"][3]))

        # Scores over each row's visible blocks.
        got = torch.cat(step["scores"])[:n]
        want = step["ref_scores"][:, : got.shape[1]]
        cols = torch.arange(got.shape[1], device=got.device)
        vis = cols[None, :] < step["visible"][:, None].to(cols.dtype)
        diff = torch.where(vis, (got - want).abs(), 0.0)
        peak = torch.where(vis, want.abs(), 0.0).amax(1).clamp_min(1e-30)
        row_diff = diff.amax(1)
        rec["score_rel"] = float((row_diff / peak).max())

        # Selection against the built-in's own (its own index query): the differences that are
        # not ties of its scores within the scoring difference.
        blocks_t = torch.cat(step["blocks"])[:n].to(torch.long)
        mt = _group_mask(blocks_t, got.shape[1])
        rec["selected_groups"] = int(mt.sum(1).max())
        differ, non_ties = _selection_differences(mt, step["ref_blocks"], want, vis, row_diff,
                                                  params.block_topk)  # fmt: skip
        rec["selection_rows_differ"] = int(differ.any(1).sum())
        rec["selection_max_swapped"] = int(differ.sum(1).max()) // 2
        rec["selection_non_ties"] = non_ties
        agree = ~differ.any(1)
        # And the built-in's selection from the target's own index query and index plane: the
        # same inputs, so only ties within the two score kernels' difference may differ.
        same_q_scores, same_q_blocks = self._builtin_selection(step["q_index"])
        same_q_scores = same_q_scores[:, : got.shape[1]]
        same_q_diff = torch.where(vis, (got - same_q_scores).abs(), 0.0).amax(1)
        rec["same_q_score_rel"] = float((same_q_diff / peak).max())
        differ_q, rec["same_q_selection_non_ties"] = _selection_differences(
            mt, same_q_blocks, same_q_scores, vis, same_q_diff, params.block_topk
        )
        rec["same_q_selection_rows_differ"] = int(differ_q.any(1).sum())
        # Rows whose groups agree expand to the same tokens.
        toks_t = torch.cat(step["tokens"])[:n][agree]
        toks_r = self._expand(step["ref_blocks"][agree], step, agree)
        # Either side may pad its rows wider with -1; compare the sorted token sets.
        width_t = max(toks_t.shape[1], toks_r.shape[1])
        toks_t, toks_r = (torch.nn.functional.pad(t, [0, width_t - t.shape[1]], value=-1)
                          for t in (toks_t, toks_r))  # fmt: skip
        rec["tokens_equal_where_groups_agree"] = bool(
            torch.equal(torch.sort(toks_t, 1).values, torch.sort(toks_r, 1).values)
        )

        # Attention: the built-in kernel over the target's own selection and caches, then the
        # built-in's own output.
        hq, d = core.heads_q, core.head_dim
        ref_same = torch.empty_like(out)
        for a in range(0, n, 4096):
            b = min(a + 4096, n)
            ref_same[a:b] = qsa_sparse_gqa(
                q=q[a:b], k_cache=kv.k, v_cache=kv.v, selected_tokens=selected[a:b],
                request_indices=request_indices[a:b], metadata=md, softmax_scale=core.softmax_scale,
                query_positions=None if query_positions is None else query_positions[a:b],
                compress_ratio=None if query_positions is None else core.compress_ratio,
            )  # fmt: skip
        rec["attn_same_selection_ulp"] = _max_ulps(
            out.reshape(n, hq, d), ref_same.reshape(n, hq, d)
        )
        cos = torch.nn.functional.cosine_similarity(
            out.reshape(n, -1).double(), step["ref_out"].reshape(n, -1).double(), dim=1, eps=1e-30
        )
        rec["attn_min_cos"] = float(cos.min())
        rec["attn_p01_cos"] = float(torch.quantile(cos, 0.01))
        rec["attn_min_cos_agreeing"] = float(cos[agree].min()) if bool(agree.any()) else 1.0
        self.records.append(rec)
        print(f"[probe] {rec}", flush=True)

    def _builtin_selection(self, q_index):
        """The built-in's index scores and Top-K groups for `q_index` over the current index
        plane (the target's, once it has written the step)."""
        from tensorrt_llm._torch.attention.backends.sparse.qsa.kernels import (
            triton_qsa_paged_index_scores,
        )
        from tensorrt_llm._torch.attention.backends.sparse.qsa.module import select_qsa_paged_tokens

        md, step = self.md, self.step
        params, n = step["params"], step["rows"]
        index_cache = self._planes(self.layer)[2]
        tpb = md.kv_cache_manager.tokens_per_block
        req_idx = md.qsa_req_idx_per_token[:n]
        logical = md.qsa_logical_positions[:n]
        scores = triton_qsa_paged_index_scores(
            q=q_index, index_cache=index_cache, block_table=md.qsa_block_table,
            query_positions=logical, request_indices=req_idx, tokens_per_block=tpb,
            compress_ratio=params.compress_ratio, only_visible_blocks=False,
            context_rows=step["context"],
        )  # fmt: skip
        blocks = torch.full([n, params.block_topk], -1, dtype=torch.int32, device=q_index.device)
        row_starts = torch.zeros([n], dtype=torch.int32, device=q_index.device)
        for a in range(0, n, 4096):
            b = min(a + 4096, n)
            select_qsa_paged_tokens(
                q_index[a:b], index_cache, logical[a:b], md.qsa_sequence_lengths[a:b],
                req_idx[a:b], md, params, top_k=self.indexer.top_k, top_k_output=blocks[a:b],
                top_k_row_starts=row_starts[a:b], visible_blocks=md.qsa_visible_blocks[a:b],
                context_rows=step["context"], expand_blocks=False,
            )  # fmt: skip
        return scores, blocks

    def _expand(self, blocks, step, rows):
        from tensorrt_llm._torch.attention.backends.sparse.qsa.module import (
            expand_qsa_block_indices,
        )

        params = step["params"]
        md = self.md
        n = step["rows"]
        return expand_qsa_block_indices(
            blocks.to(torch.int32).contiguous(), md.qsa_logical_positions[:n][rows],
            md.qsa_sequence_lengths[:n][rows], compress_ratio=params.compress_ratio,
            token_topk=params.token_topk,
        )  # fmt: skip


def _group_mask(blocks: torch.Tensor, width: int) -> torch.Tensor:
    """`[rows, width]`: which compressed groups each row of `blocks` (ids, -1 padded) keeps."""
    rows = blocks.shape[0]
    m = torch.zeros([rows, width + 1], dtype=torch.bool, device=blocks.device)
    blocks = blocks.to(torch.long)
    m.scatter_(1, torch.where(blocks >= 0, blocks, width), True)
    return m[:, :width]


def _selection_differences(kept, ref_blocks, ref_scores, visible, score_diff, block_topk):
    """Where `kept` (the target's groups) and `ref_blocks` (the built-in's) differ, and how
    many differing groups are not ties: a group is a tie when the row is a full Top-K and its
    built-in score is within `TIE_WIDTH` times the row's largest score difference between the
    two sides (`score_diff`) of the row's boundary (its `block_topk`-th built-in score)."""
    mr = _group_mask(ref_blocks, kept.shape[1])
    differ = kept ^ mr
    full = mr.sum(1) == block_topk
    boundary = torch.where(mr, ref_scores, float("inf")).amin(1)
    peak = torch.where(visible, ref_scores.abs(), 0.0).amax(1)
    tol = TIE_WIDTH * score_diff + 1e-6 * peak
    tie = full[:, None] & ((ref_scores - boundary[:, None]).abs() <= tol[:, None])
    return differ, int((differ & ~tie).sum())


_PLACES = ("Oslo", "Lima", "Kyoto", "Accra", "Perth", "Quito", "Riga", "Hanoi", "Cork", "Bern",
           "Tunis", "Dakar", "Baku", "Minsk", "Sofia", "Lagos")  # fmt: skip
_ITEMS = ("copper wire", "oak planks", "glass jars", "wool socks", "brass hinges", "rice",
          "olive oil", "paper rolls", "steel bolts", "tea leaves", "lamp oil", "salt")  # fmt: skip
_VERBS = ("shipped", "received", "returned", "counted", "repaired", "ordered", "sold")
_LOG_HEAD = "Below is an inventory log. Read it and answer the question at the end.\n\n"


def _record(rng: random.Random, i: int) -> str:
    return (f"Record {i:05d}: the {rng.choice(_PLACES)} depot {rng.choice(_VERBS)} "
            f"{rng.randint(2, 990)} units of {rng.choice(_ITEMS)} on day {rng.randint(1, 365)}.\n")  # fmt: skip


def _prompt_ids(tokenizer, tokens: int, seed: int) -> list[int]:
    """`tokens` token ids of a deterministic inventory log (natural text the model reads)."""
    rng = random.Random(seed)
    ids: list[int] = tokenizer.encode(_LOG_HEAD, add_special_tokens=False)
    record = 0
    while len(ids) < tokens:
        lines = "".join(_record(rng, record + j) for j in range(64))
        record += 64
        ids += tokenizer.encode(lines, add_special_tokens=False)
    return ids[:tokens]


def _retrieval_prompt_ids(tokenizer, tokens: int, seed: int) -> tuple[list[int], str]:
    """About `tokens` token ids: an inventory log, then the question to copy one record from a
    seventh of the way in, so the answer is fixed by what attention reads that far back; and that
    answer, the record's text after its `Record <k>:`."""
    rng = random.Random(seed)
    enc = lambda s: tokenizer.encode(s, add_special_tokens=False)  # noqa: E731
    ids, lines = enc(_LOG_HEAD), []
    budget = tokens - 48
    texts = []
    while True:
        text = _record(rng, len(lines))
        line = enc(text)
        if len(ids) + sum(map(len, lines)) + len(line) > budget:
            break
        lines.append(line)
        texts.append(text)
    k = len(lines) // 7
    question = (
        f"\nQuestion: what does record {k:05d} say? Copy it exactly.\nAnswer: Record {k:05d}:"
    )
    answer = texts[k].removeprefix(f"Record {k:05d}:").rstrip("\n")
    return ids + [t for line in lines for t in line] + enc(question), answer


@pytest.fixture(scope="session")
def cut_dir(tmp_path_factory):
    source = H.checkpoint_dir()
    if source is None:
        pytest.skip(f"{H.CHECKPOINT} is not under LLM_MODELS_ROOT")
    cached = os.environ.get("QWEN4_35B_A3B_BF16_CUT_DIR")
    dest = Path(cached) if cached else tmp_path_factory.mktemp("cut") / H.CHECKPOINT
    path = H.write_cut_checkpoint(source, dest)
    yield path
    if not cached:
        import shutil

        shutil.rmtree(path, ignore_errors=True)


@pytest.fixture(scope="module")
def probe_records(cut_dir):
    """Every sparse layer-3 step of the target engine on the cut, compared with the built-in."""
    from transformers import AutoTokenizer

    from tensorrt_llm import LLM, SamplingParams

    M = _modeling()
    if tuple(torch.cuda.get_device_capability()) != M._ARCH:
        pytest.skip("the target runs on sm_103")
    text = json.loads((cut_dir / "config.json").read_text())["text_config"]
    tokenizer = AutoTokenizer.from_pretrained(str(cut_dir), trust_remote_code=True)
    prompts = {name: _prompt_ids(tokenizer, n, seed=n) for name, n in LAYER_CONTEXTS.items()}
    params = SamplingParams(max_tokens=1 + LAYER_DECODE_STEPS, temperature=0.0, top_k=1,
                            ignore_eos=True)  # fmt: skip
    probe = _QsaProbe(M)
    probe.layer = text["layer_types"].index("full_attention")
    options = H.cut_llm_options(
        max_seq_len=LAYER_MAX_SEQ_LEN,
        max_num_tokens=LAYER_MAX_NUM_TOKENS,
        max_batch_size=2,
        cuda_graph_config=None,
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
        mp.setenv("TRTLLM_MODELING_V2_VALIDATE", "1")
        H.let_the_target_claim_the_cut(mp, text)
        probe.install(mp)
        llm = LLM(model=str(cut_dir), modeling_v2="require", **options)
        try:
            assert type(llm._executor.engine.model_engine.model).__name__ == (
                "ModelingV2Qwen435bA3bBf16Sm103Tp1"
            )
            for name, ids in prompts.items():
                probe.case, probe.active = name, True
                start = time.perf_counter()
                out = llm.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)[0]
                probe.active = False
                print(f"[probe] {name}: {len(ids)} prompt tokens, generated "
                      f"{list(out.outputs[0].token_ids)} in {time.perf_counter() - start:.1f} s")  # fmt: skip
        finally:
            probe.active = False
            llm.shutdown()
            del llm
            gc.collect()
            torch.cuda.empty_cache()
    return probe.records


@_gpu
@pytest.mark.high_cuda_memory
@pytest.mark.parametrize("context", list(LAYER_CONTEXTS))
def test_qsa_layer_matches_the_builtin_backend(probe_records, context):
    """Layer 3's sparse steps of `context` (the prefill and each decode step): the planes, the
    index scores, the selection up to ties and the attention output are the built-in's."""
    records = [r for r in probe_records if r["case"] == context]
    prefill = [r for r in records if r["context"]]
    decode = [r for r in records if not r["context"]]
    assert len(prefill) == 1 and prefill[0]["rows"] == LAYER_CONTEXTS[context], records
    assert len(decode) == LAYER_DECODE_STEPS, records
    if context == "past-32768":
        assert prefill[0]["max_position"] >= 32768 and all(
            r["max_position"] >= 32768 for r in decode
        )
    failures = []
    for r in records:
        checks = {
            "index query": r["index_q_ulp"] <= LAYER_MAX_ULP,
            "stored K": r["k_ulp"] <= LAYER_MAX_ULP,
            "stored V": r["v_equal"],
            "index keys": r["index_ulp"] <= LAYER_MAX_ULP,
            "positions": r["positions_equal"],
            "scores": r["score_rel"] <= LAYER_MAX_SCORE_REL,
            "selection": r["selection_non_ties"] == 0,
            "selection (same index query)": r["same_q_selection_non_ties"] == 0,
            "expansion": r["tokens_equal_where_groups_agree"],
            "attention (same selection)": r["attn_same_selection_ulp"]
            <= LAYER_ATTN_SAME_SELECTION_ULP,
            "attention (agreeing rows)": r["attn_min_cos_agreeing"]
            >= LAYER_ATTN_MIN_COSINE_AGREEING,
            "attention": r["attn_min_cos"] >= LAYER_ATTN_MIN_COSINE
            and r["attn_p01_cos"] >= LAYER_ATTN_MIN_P01_COSINE,
        }
        failures += [f"{name}: {r}" for name, ok in checks.items() if not ok]
    # Past the budget the selection is sparse: a row keeps `block_topk` groups, not every one.
    assert prefill[0]["selected_groups"] == INDEXER_BUDGET // 4, prefill[0]
    assert not failures, "\n".join(failures)


# ------------------------------------------------------------- the model, one GPU ---

#: Greedy prompts (about 3k, 16.8k and 32k tokens) and the tokens each generates.
E2E_PROMPTS = {"3k": 3000, "16.8k": 16800, "32k": 32000}
E2E_MAX_TOKENS = 32
#: Pass-key prompts served at once: twelve lengths from 3k to 24k tokens.
PASS_KEY_LENGTHS = (3000, 5000, 7000, 9000, 11000, 13000, 15000, 17000, 19000, 21000, 23000, 24000)
PASS_KEY_MAX_TOKENS = 16
#: Generation logits over the identical-prefix steps (the oracle and candidate saw the same
#: tokens), at whole-model depth, outside the envelope two builds of the built-in itself measure
#: against each other on the release weights (GB300, 2026-12-03). Run alone: the second build
#: of the oracle, 74 rows, cos p50 0.9921, p10 0.944, min 0.852; the target, 68 rows, p50
#: 0.9937, p10 0.928, min 0.861. In the directory's shared pytest process: the second build, 66
#: rows, p50 0.9923, p10 0.927, min 0.796; the target, 65 rows, p50 0.9943, p10 0.951, min
#: 0.791. Forty layers of bf16 and routed-expert flips compound what the 4-layer cut of
#: `test_forward.py` keeps above 0.999, and the minimum is one row; every candidate copies the
#: record exactly and follows the oracle's greedy answer either way.
E2E_MIN_P50_COSINE = 0.985
E2E_MIN_P10_COSINE = 0.90
E2E_MIN_COSINE = 0.75

#: The whole-model engines: the oracle (the built-in, `max_seq_len` unset), the target at both
#: settings, and a second build of the oracle: its run-to-run noise, the harness's self-check.
E2E_ENGINES = {
    "builtin max_seq_len=unset": ("off", None),
    "target max_seq_len=32768": ("require", 32768),
    "target max_seq_len=unset": ("require", None),
    "builtin max_seq_len=unset, second engine": ("off", None),
}
#: Candidate -> its engine.
E2E_CANDIDATES = {
    "target max_seq_len=32768": "target max_seq_len=32768",
    "target max_seq_len=unset": "target max_seq_len=unset",
    "builtin": "builtin max_seq_len=unset, second engine",
}


def _pass_key_prompt(tokenizer, tokens: int, key: int, depth: float) -> list[int]:
    """A pass-key prompt of about `tokens` tokens: filler with the key at `depth` of it."""
    head = ("There is an important piece of information hidden inside a lot of irrelevant text. "
            "Find it and memorize it. I will quiz you about it.\n\n")  # fmt: skip
    filler = (
        "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
    )
    needle = f"\nThe pass key is {key}. Remember it. {key} is the pass key.\n"
    tail = "\nWhat is the pass key? The pass key is"
    enc = lambda s: tokenizer.encode(s, add_special_tokens=False)  # noqa: E731
    fixed = len(enc(head)) + len(enc(needle)) + len(enc(tail))
    unit = enc(filler)
    reps = max(1, (tokens - fixed) // len(unit))
    before = int(reps * depth)
    return enc(head) + unit * before + enc(needle) + unit * (reps - before) + enc(tail)


def _engine_main(spec_path: str) -> None:
    """One whole-model engine, in a process of its own: build it, run the spec's cases one after
    the other, save what they returned and exit (so the next engine gets the whole GPU)."""
    from tensorrt_llm import LLM, SamplingParams

    spec = json.loads(Path(spec_path).read_text())
    llm = LLM(model=spec["model"], modeling_v2=spec["mode"], **spec["options"])
    result = {"implementation": type(llm._executor.engine.model_engine.model).__name__}
    try:
        for name, case in spec["cases"].items():
            params = SamplingParams(
                max_tokens=case["max_tokens"],
                temperature=0.0,
                top_k=1,
                ignore_eos=case["ignore_eos"],
                return_generation_logits=case["logits"],
            )
            prompts = [{"prompt_token_ids": ids} for ids in case["prompts"]]
            start = time.perf_counter()
            if case["concurrent"]:
                outputs = llm.generate(prompts, params, use_tqdm=False)
            else:
                outputs = [llm.generate([p], params, use_tqdm=False)[0] for p in prompts]
            result[name] = [
                dict(
                    token_ids=list(o.outputs[0].token_ids),
                    text=o.outputs[0].text,
                    logits=(
                        o.outputs[0].generation_logits.float().cpu() if case["logits"] else None
                    ),
                )
                for o in outputs
            ]
            print(f"[{spec['name']}] {name}: {time.perf_counter() - start:.1f} s", flush=True)
    finally:
        llm.shutdown()
    torch.save(result, spec["out"])


class _ModelRuns:
    """Each whole-model engine's results, made the first time a test asks (one process each)."""

    def __init__(self, workdir: Path, model: Path):
        from transformers import AutoTokenizer

        self.workdir, self.model = workdir, model
        tokenizer = AutoTokenizer.from_pretrained(str(model), trust_remote_code=True)
        self.tokenizer = tokenizer
        rng = random.Random(1048576)
        self.keys = [rng.randint(10000, 99999) for _ in PASS_KEY_LENGTHS]
        depths = [rng.random() for _ in PASS_KEY_LENGTHS]
        retrieval = [_retrieval_prompt_ids(tokenizer, n, seed=n) for n in E2E_PROMPTS.values()]
        self.answers = [answer for _, answer in retrieval]
        self.cases = {
            "greedy": dict(
                prompts=[ids for ids, _ in retrieval],
                max_tokens=E2E_MAX_TOKENS, ignore_eos=True, logits=True, concurrent=False,
            ),
            "pass_key": dict(
                prompts=[_pass_key_prompt(tokenizer, n, k, d)
                         for n, k, d in zip(PASS_KEY_LENGTHS, self.keys, depths)],
                max_tokens=PASS_KEY_MAX_TOKENS, ignore_eos=False, logits=False, concurrent=True,
            ),
        }  # fmt: skip
        self._done: dict[str, dict | Exception] = {}

    def __call__(self, name: str) -> dict:
        if name not in self._done:
            mode, max_seq_len = E2E_ENGINES[name]
            tag = name.replace(" ", "_").replace("=", "").replace(",", "")
            out = self.workdir / f"{tag}.pt"
            spec = dict(
                name=name, model=str(self.model), mode=mode, out=str(out), cases=self.cases,
                options=_release(max_seq_len, speculation=False),
            )  # fmt: skip
            spec_path = self.workdir / f"{tag}.json"
            spec_path.write_text(json.dumps(spec))
            code = (f"import sys; sys.path[:0] = {sys.path!r}; import importlib; "
                    f"importlib.import_module({__name__!r})._engine_main({str(spec_path)!r})")  # fmt: skip
            env = dict(os.environ, TLLM_WORKER_USE_SINGLE_PROCESS="1", TRTLLM_MODELING_V2_VALIDATE="1",
                       PYTHONUNBUFFERED="1")  # fmt: skip
            start = time.perf_counter()
            proc = subprocess.run([sys.executable, "-c", code], env=env, check=False)
            print(f"\n[{name}] engine process exited {proc.returncode} after "
                  f"{time.perf_counter() - start:.1f} s")  # fmt: skip
            if proc.returncode != 0 or not out.is_file():
                self._done[name] = RuntimeError(f"{name}: engine process exited {proc.returncode}")
            else:
                self._done[name] = torch.load(out, weights_only=False)
        done = self._done[name]
        if isinstance(done, Exception):
            raise done
        return done


@pytest.fixture(scope="module")
def model_runs(tmp_path_factory):
    model = H.checkpoint_dir()
    if model is None:
        pytest.skip(f"{H.CHECKPOINT} is not under LLM_MODELS_ROOT")
    if tuple(torch.cuda.get_device_capability()) != (10, 3):
        pytest.skip("the target runs on sm_103")
    if torch.cuda.get_device_properties(0).total_memory < 200 * 2**30:
        pytest.skip("the whole checkpoint (114 GB) and the release KV budget need one GB300")
    return _ModelRuns(tmp_path_factory.mktemp("release"), model)


@_gpu
@pytest.mark.high_cuda_memory
@pytest.mark.parametrize("candidate", list(E2E_CANDIDATES))
def test_long_prompts_greedy_agree_with_the_builtin(model_runs, candidate):
    """For 3k-, 16.8k- and 32k-token prompts that ask for a record a seventh of the way back,
    the candidate copies the record exactly, its greedy tokens are the oracle's (the built-in,
    `max_seq_len` unset, one request at a time) through that answer, and its generation logits
    over the identical-prefix steps are within the whole-model envelope."""
    oracle = model_runs("builtin max_seq_len=unset")
    got = model_runs(E2E_CANDIDATES[candidate])
    expected = "Qwen4ExpForConditionalGeneration"
    if candidate.startswith("target"):
        expected = "ModelingV2Qwen435bA3bBf16Sm103Tp1"
    assert oracle["implementation"] == "Qwen4ExpForConditionalGeneration", oracle["implementation"]
    assert got["implementation"] == expected, got["implementation"]
    rows_o, rows_c, failures = [], [], []
    for name, answer, ref, out in zip(
        E2E_PROMPTS, model_runs.answers, oracle["greedy"], got["greedy"], strict=True
    ):
        a, b = ref["token_ids"], out["token_ids"]
        assert len(a) == len(b) == E2E_MAX_TOKENS
        d = next((s for s, (x, y) in enumerate(zip(a, b)) if x != y), E2E_MAX_TOKENS)
        steps = min(d + 1, E2E_MAX_TOKENS)
        rows_o.append(ref["logits"][:steps])
        rows_c.append(out["logits"][:steps])
        note = f"{candidate} {name}: {d}/{E2E_MAX_TOKENS} tokens agree"
        if d < E2E_MAX_TOKENS:
            row = ref["logits"][d].float()
            gap = float((row.max() - row[b[d]]) / row.abs().max())
            note += f"; at step {d} the oracle's top logit leads the candidate's token by {gap:.4f}"
        print(f"{note}\n    answer:    {answer!r}\n    oracle:    {ref['text']!r}\n"
              f"    candidate: {out['text']!r}")  # fmt: skip
        if not ref["text"].startswith(answer):
            failures.append(f"{name}: the oracle does not copy the record: {ref['text']!r}")
            continue
        if not out["text"].startswith(answer):
            failures.append(f"{note}: the candidate does not copy {answer!r}: {out['text']!r}")
        # The oracle's tokens that spell the answer; the candidate's are those same tokens.
        spelled = next(m for m in range(1, E2E_MAX_TOKENS + 1)
                       if model_runs.tokenizer.decode(a[:m]).startswith(answer))  # fmt: skip
        if d < spelled:
            failures.append(f"{note}: diverges inside the answer ({spelled} tokens)")
    agreement = H.row_agreement(torch.cat(rows_o), torch.cat(rows_c))
    print(f"{candidate} generation logits, {agreement}")
    if (
        agreement.p50_cosine < E2E_MIN_P50_COSINE
        or agreement.p10_cosine < E2E_MIN_P10_COSINE
        or agreement.min_cosine < E2E_MIN_COSINE
    ):
        failures.append(f"{candidate} generation logits, {agreement}")
    assert not failures, "\n".join(failures)


@_gpu
@pytest.mark.high_cuda_memory
@pytest.mark.parametrize("setting", list(SETTINGS))
def test_concurrent_pass_keys_are_retrieved(model_runs, setting):
    """Twelve pass-key prompts of 3k-24k tokens, served at once, each return their key."""
    got = model_runs(f"target {setting}")
    assert got["implementation"] == "ModelingV2Qwen435bA3bBf16Sm103Tp1", got["implementation"]
    missed = []
    for n, key, out in zip(PASS_KEY_LENGTHS, model_runs.keys, got["pass_key"], strict=True):
        print(f"{setting} pass key {key} at {n} tokens: {out['text']!r}")
        if str(key) not in out["text"]:
            missed.append(f"{n} tokens: wanted {key}, got {out['text']!r}")
    assert not missed, "\n".join(missed)


@_gpu
@pytest.mark.high_cuda_memory
def test_the_builtin_oracle_retrieves_the_pass_keys(model_runs):
    """The oracle itself, at `max_seq_len` unset, retrieves every key: the prompts are fair."""
    got = model_runs("builtin max_seq_len=unset")
    texts = [out["text"] for out in got["pass_key"]]
    missed = [
        (n, k, t) for n, k, t in zip(PASS_KEY_LENGTHS, model_runs.keys, texts) if str(k) not in t
    ]
    assert not missed, missed
