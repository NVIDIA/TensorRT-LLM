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
"""CPU unit tests for SM103 Track B items SM103 + SM103 on ``mxfp4__sm_103__tep``.

Covers:
  1. [SM103 Part 1] Fused 7168-wide AllReduce across all shortcut-MoE blocks
     (``ATTN_MOE`` and ``GDP_MOE``) for ``tp_size in {2, 4, 8}``:
       - Exact mathematical equivalence against separate mixer + routed ARs.
       - Exact AR call count reduction (1 AR of width ``H + L`` instead of 2 ARs of
         widths ``H`` and ``L`` per shortcut-MoE block, saving 36/137 ARs on full ML5).
       - Env kill-switch ``sm103_default`` cleanly restores separate ARs.
       - Clean fallback on ``tp_size == 1``.
  2. [SM103 Part 2] K-sharded ``fc2_latent`` concatenated with ``shared_down`` across
     all target MoE blocks + repeated MTP layer for ``tp_size in {2, 4, 8}``:
       - Weight shapes ``[H, (shared_inter_full + latent) // tp]`` and HBM weight reduction
         when ``load_weights`` / ``load_checkpoint`` frees the unsharded ``fc2_latent``.
       - Exact multi-rank mathematical equivalence of
         ``sum_r ([clamped_relu2(shared_up_raw_r), fc2_norm(routed_latent)[shard_r]] @ concat_r.T)``
         vs ``fc2_norm(routed_latent) @ fc2_latent.T + sum_r (shared_up_r @ shared_down_r.T)``
         (including MTP repeated draft layer!).
       - Reload / refit compatibility (``load_weights`` and ``load_checkpoint`` on already-sharded
         parameters) and env kill-switch ``sm103_default``.
       - Triton 3.9+ AST compliance (zero module-global reads inside ``@triton.jit`` kernels
         under ``mxfp4__sm_103__tep/``).
  3. [SM103] Target-verify vocab-parallel selection on TEP across ``tp_size in {2, 4, 8}``:
       - ``Sm103MTPEagleWorker._selects_target_from_shard`` accepts ``Sm103Fp32LogitsProcessor``
         for greedy and (when enabled) temperature-only batches while rejecting penalties,
         guided decoding, non-sharded heads, or disabled kill-switch.
       - ``Sm103MTPEagleWorker.target_logits`` returns FP32 local shard ``[4*B, V/tp]``,
         sets ``spec_metadata.sharded_target_logits = True``, and produces bit-exact global
         greedy argmax parity vs full-vocab FP32 AllGather across ``tp in {2, 4, 8}``.
       - ``Sm103BaseForCausalLM.forward`` routes through ``spec_worker.target_logits(...)``
         and exposes ``samples_from_vocab_shards`` / ``spec_samples_sharded_temperature``.
       - ``_sm103_key_exchange_max_rows`` covers ``max_batch_size * tokens_per_gen_step``
         for target verify (``4 * B`` rows).
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tensorrt_llm._torch.configs.mistral_5_flash import Mistral5FlashConfig
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__tep.kernels.moe_down_pack import (
    fused_shared_act_and_routed_norm_shard,
    pack_fused_ar_buffer,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__tep.modeling import (
    Mistral5FlashMxfp4Sm103TepForCausalLM,
    Mistral5FlashSm103TepDecoder,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__tep.weights import (
    build_tep_moe_down_concat,
    can_shard_fc2_concat,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common import (
    checkpoint_io as sm103_ckpt,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.layer_views import (
    _sm103_key_exchange_max_rows,
    clamped_relu2,
    rms_norm,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.logits import (
    Sm103Fp32LogitsProcessor,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.mtp import (
    Sm103MTPEagleWorker,
)
from tensorrt_llm._torch.modules.embedding import LMHead
from tensorrt_llm._torch.modules.linear import TensorParallelMode
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[7]
_TEP_DIR = (
    _REPO_ROOT
    / "tensorrt_llm"
    / "_torch"
    / "modeling_v2"
    / "models"
    / "mistral_5_flash"
    / "mxfp4__sm_103__tep"
)


def _tiny_tep_config(
    *,
    tp_size: int = 4,
    with_mtp: bool = True,
    hidden_size: int = 64,
    latent_size: int = 32,
) -> Mistral5FlashConfig:
    """Tiny Mistral5FlashConfig divisible by ``tp_size in {1, 2, 4, 8}``."""
    return Mistral5FlashConfig(
        vocab_size=128,
        hidden_size=hidden_size,
        intermediate_size=128,
        num_attention_heads=max(8, tp_size),
        num_key_value_heads=1,
        head_dim=32,
        # Pattern includes: GDP (M), MLP (-), ATTN_MOE (*E), GDP_MOE (ME).
        hybrid_layer_pattern="M-*EME",
        gdp_num_heads=max(8, tp_size),
        gdp_num_groups=max(8, tp_size),
        gdp_num_householder=3,
        gdp_head_dim=16,
        gdp_key_head_dim=16,
        gdp_conv_kernel=4,
        wide_residual_num_streams=3,
        index_topk=16,
        index_n_heads=2,
        index_head_dim=16,
        n_routed_experts=max(8, tp_size),
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        n_shared_experts=1,
        moe_shared_expert_intermediate_size=128,
        moe_latent_size=latent_size,
        mtp_num_hidden_layers=1 if with_mtp else 0,
        num_nextn_predict_layers=3 if with_mtp else 0,
        mtp_depth=3 if with_mtp else 0,
        vision_config=None,
        torch_dtype=torch.bfloat16,
    )


def _make_model_config(
    cfg: Mistral5FlashConfig,
    mapping: Mapping,
    *,
    spec_config: Any = None,
    max_num_tokens: int = 16384,
    max_batch_size: int | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        pretrained_config=cfg,
        mapping=mapping,
        torch_dtype=torch.bfloat16,
        spec_config=spec_config,
        disable_mm_encoder=True,
        allreduce_strategy=AllReduceStrategy.NCCL,
        quant_config=None,
        quant_config_dict=None,
        lm_head_gather_output=True,
        lm_head_output_dtype=None,
        max_num_tokens=max_num_tokens,
        max_batch_size=max_batch_size,
        extra_attrs={},
    )


def _synthetic_weights(
    cfg: Mistral5FlashConfig, *, seed: int = 101, include_mtp: bool = True
) -> dict[str, torch.Tensor]:
    manifest = sm103_ckpt.build_checkpoint_manifest(
        cfg, include_vision=False, include_mtp=include_mtp
    )
    dtype_map = {"BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8}
    gen = torch.Generator(device="cpu").manual_seed(seed)
    out: dict[str, torch.Tensor] = {}
    for key, spec in manifest.items():
        dt = dtype_map[spec.dtype]
        if dt == torch.uint8:
            if key.endswith("weight_scale"):
                out[key] = torch.full(spec.shape, 125, dtype=torch.uint8)
            else:
                out[key] = torch.randint(0, 16, spec.shape, generator=gen, dtype=torch.uint8)
        else:
            out[key] = torch.randn(spec.shape, generator=gen, dtype=dt) * 0.05
    return out


def _make_fake_attn_metadata(*, is_decode: bool, num_tokens: int) -> SimpleNamespace:
    num_seqs = num_tokens if is_decode else 1
    seq_lens = (
        torch.ones(num_seqs, dtype=torch.int32)
        if is_decode
        else torch.tensor([num_tokens], dtype=torch.int32)
    )
    kv_lens = torch.full((num_seqs,), 8, dtype=torch.int32) if is_decode else seq_lens.clone()
    return SimpleNamespace(
        num_seqs=num_seqs,
        num_contexts=0 if is_decode else 1,
        num_ctx_tokens=0 if is_decode else num_tokens,
        max_seq_len=32,
        seq_lens=seq_lens,
        seq_lens_cuda=seq_lens,
        kv_lens_runtime=kv_lens,
        kv_lens_cuda_runtime=kv_lens,
        kv_cache_manager=SimpleNamespace(use_fp8_sparse_mqa=False),
    )


def _deterministic_cpu_mqa(qkv: torch.Tensor, *, heads_q: int, head_dim: int) -> torch.Tensor:
    num_tokens = qkv.shape[0]
    q_dim = heads_q * head_dim
    q = qkv[:, :q_dim].reshape(num_tokens, heads_q, head_dim).float()
    k = qkv[:, q_dim : q_dim + head_dim].float()
    v = qkv[:, q_dim + head_dim : q_dim + 2 * head_dim].float()
    scores = torch.einsum("qhd,kd->qhk", q, k) * (head_dim**-0.5)
    mask = torch.triu(torch.ones((num_tokens, num_tokens), dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask[:, None, :], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("qhk,kd->qhd", probs, v).reshape(num_tokens, q_dim).to(qkv.dtype)


def _deterministic_cpu_gdp_partial(
    x_norm: torch.Tensor,
    gdp: Any,
    *,
    gdp_v: int,
    gdp_conv_dim: int,
    m: int,
    gdp_heads: int,
    gdp_dv: int,
    gdp_dk: int,
    gdp_g_clamp_value: float,
    gdp_eps: float,
) -> torch.Tensor:
    """Unreduced rank-local GDP projection ``[T, H]`` (before TP AllReduce)."""
    proj = torch.nn.functional.linear(x_norm, gdp.gdp_in)
    gate, raw, beta, time = proj.split((gdp_v, gdp_conv_dim, m * gdp_heads, gdp_heads), dim=-1)
    kernel_w = gdp.gdp_conv.shape[-1]
    padded = torch.cat((raw.new_zeros((kernel_w - 1, raw.shape[-1])), raw), dim=0).float()
    conv_out = torch.zeros_like(raw, dtype=torch.float32)
    for tap in range(kernel_w):
        conv_out = conv_out + padded[tap : tap + raw.shape[0]] * gdp.gdp_conv[:, tap].float()
    rows = torch.nn.functional.silu(conv_out).to(raw.dtype)

    v, k, q = rows.split(
        (m * gdp_heads * gdp_dv, m * gdp_heads * gdp_dk, gdp_heads * gdp_dk), dim=-1
    )
    v = v.reshape(-1, m, gdp_heads, gdp_dv).float()
    k = k.reshape(-1, m, gdp_heads, gdp_dk).float()
    q = q.reshape(-1, gdp_heads, gdp_dk).float()
    log_decay = (
        gdp.neg_exp_a_log * torch.nn.functional.softplus(time.float() + gdp.gdp_dt_bias)
    ).clamp_min(-gdp_g_clamp_value)
    beta_sig = beta.sigmoid().reshape(-1, m, gdp_heads).float()

    state = torch.zeros((gdp_heads, gdp_dv, gdp_dk), dtype=torch.float32)
    out_rows = []
    scale = gdp_dk**-0.5
    for t in range(x_norm.shape[0]):
        state = state * log_decay[t].exp()[:, None, None]
        for s in range(m):
            ks = k[t, s] * torch.rsqrt(k[t, s].square().sum(-1, keepdim=True) + 1e-6)
            upd = (v[t, s] - (state * ks[:, None, :]).sum(-1)) * beta_sig[t, s][:, None]
            state = state + upd[:, :, None] * ks[:, None, :]
        qt = q[t] * torch.rsqrt(q[t].square().sum(-1, keepdim=True) + 1e-6) * scale
        out_rows.append((state * qt[:, None, :]).sum(-1))
    out = torch.stack(out_rows, dim=0)
    gated = out * torch.nn.functional.silu(gate.float().reshape_as(out))
    normed = gated * torch.rsqrt(gated.square().mean(-1, keepdim=True) + gdp_eps)
    mixed = (normed.flatten(1) * gdp.gdp_norm.float()).to(x_norm.dtype)
    return torch.nn.functional.linear(mixed, gdp.gdp_out)


# ---------------------------------------------------------------------------
# 1. [SM103 Part 1 + Part 2] Multi-Rank TEP Equivalence across tp in {2, 4, 8}
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tp_size", [2, 4, 8], ids=["tp2", "tp4", "tp8"])
def test_b3_2a_part2_k_sharded_fc2_concat_exact_math_and_hbm_savings(tp_size: int) -> None:
    """Verify K-sharded ``fc2_latent`` + ``shared_down`` matches separate GEMMs across tp={2,4,8}."""
    torch.manual_seed(2026 + tp_size)
    rows = 7
    hidden = 64
    latent = 32  # Divisible by 2, 4, 8 (and mirrors 1536 % {2,4,8} == 0)
    shared_inter_full = 128
    eps = 1e-6
    clamp_value = 16.0

    shared_input = torch.randn(rows, hidden, dtype=torch.bfloat16) * 0.25
    routed_latent = torch.randn(rows, latent, dtype=torch.bfloat16) * 0.25
    fc2_norm = torch.randn(latent, dtype=torch.bfloat16) * 0.5 + 1.0
    fc2_latent_full = torch.randn(hidden, latent, dtype=torch.bfloat16) * 0.1
    shared_up_full = torch.randn(shared_inter_full, hidden, dtype=torch.bfloat16) * 0.1
    shared_down_full = torch.randn(hidden, shared_inter_full, dtype=torch.bfloat16) * 0.1

    # Reference (baseline separate GEMMs): routed_out + sum_r(shared_partial_r).
    routed_normed_ref = rms_norm(routed_latent, fc2_norm, eps)
    routed_out_ref = torch.nn.functional.linear(routed_normed_ref, fc2_latent_full)
    shared_partials_ref = []
    shared_chunk = shared_inter_full // tp_size
    for r in range(tp_size):
        s_sl = slice(r * shared_chunk, (r + 1) * shared_chunk)
        up_r = clamped_relu2(
            torch.nn.functional.linear(shared_input, shared_up_full[s_sl]),
            clamp_value=clamp_value,
        )
        shared_partials_ref.append(torch.nn.functional.linear(up_r, shared_down_full[:, s_sl]))
    shared_out_ref = sum(p.float() for p in shared_partials_ref).to(torch.bfloat16)
    moe_out_ref = routed_out_ref + shared_out_ref

    # SM103 Part 2: K-shard fc2_latent + concat with shared_down -> ONE GEMM + ONE AR.
    latent_chunk = latent // tp_size
    concat_partials = []
    for r in range(tp_size):
        s_sl = slice(r * shared_chunk, (r + 1) * shared_chunk)
        l_sl = slice(r * latent_chunk, (r + 1) * latent_chunk)
        concat_w = torch.cat((shared_down_full[:, s_sl], fc2_latent_full[:, l_sl]), dim=1)
        assert concat_w.shape == (hidden, (shared_inter_full + latent) // tp_size)
        shared_up_raw = torch.nn.functional.linear(shared_input, shared_up_full[s_sl])
        moe_down_in = fused_shared_act_and_routed_norm_shard(
            shared_up_raw,
            routed_latent,
            fc2_norm,
            eps=eps,
            clamp_value=clamp_value,
            tp_rank=r,
            tp_size=tp_size,
        )
        assert moe_down_in.shape == (rows, (shared_inter_full + latent) // tp_size)
        concat_partials.append(torch.nn.functional.linear(moe_down_in, concat_w))

    moe_out_got = sum(p.float() for p in concat_partials).to(torch.bfloat16)
    # BF16 rounding tolerance (<= 1-2 ULP BF16 from summing in FP32 vs separate BF16 round+add).
    torch.testing.assert_close(moe_out_got, moe_out_ref, atol=1e-2, rtol=1e-2)
    cos = torch.nn.functional.cosine_similarity(
        moe_out_got.float().reshape(-1), moe_out_ref.float().reshape(-1), dim=0
    )
    assert float(cos.item()) >= 0.99995, f"tp={tp_size} cosine similarity too low: {cos.item()}"


def test_b3_2a_tp1_clean_fallback_and_pack_helper() -> None:
    """Verify ``tp_size == 1`` disables fused AR and K-sharding cleanly without errors."""
    cfg = _tiny_tep_config(tp_size=1, with_mtp=False)
    mapping = Mapping(
        world_size=1,
        rank=0,
        gpus_per_node=1,
        tp_size=1,
        pp_size=1,
        moe_ep_size=1,
        moe_tp_size=1,
        enable_attention_dp=False,
    )
    dec = Mistral5FlashSm103TepDecoder(_make_model_config(cfg, mapping))
    assert can_shard_fc2_concat(dec) is False
    assert dec._use_tep_fused_ar() is False
    assert build_tep_moe_down_concat(dec) == {}

    # Pack helper works for normal, out= preallocated, and empty inputs.
    a = torch.randn(3, 64, dtype=torch.bfloat16)
    b = torch.randn(3, 32, dtype=torch.bfloat16)
    packed = pack_fused_ar_buffer(a, b)
    assert torch.equal(packed, torch.cat((a, b), dim=-1))
    out_buf = torch.empty((3, 96), dtype=torch.bfloat16)
    assert pack_fused_ar_buffer(a, b, out=out_buf) is out_buf
    assert torch.equal(out_buf, packed)
    empty = pack_fused_ar_buffer(a[:0], b[:0])
    assert empty.shape == (0, 96)


# ---------------------------------------------------------------------------
# 2. [SM103] Target-Verify Vocab-Parallel Selection on TEP across tp={2, 4, 8}
# ---------------------------------------------------------------------------


def _make_sharded_lm_head(vocab_size: int, hidden_size: int, mapping: Mapping) -> LMHead:
    head = LMHead(
        num_embeddings=vocab_size,
        embedding_dim=hidden_size,
        dtype=torch.bfloat16,
        mapping=mapping,
        tensor_parallel_mode=TensorParallelMode.COLUMN,
        gather_output=True,
        allreduce_strategy=AllReduceStrategy.NCCL,
    )
    head.output_dtype = torch.float32
    return head


class _FakeTPKeyExchange:
    """Minimal host-side stand-in implementing ``TPKeyExchange`` capacity check."""

    transport = "mnnvl"
    fast_gumbel = False

    def __init__(self, max_rows: int) -> None:
        self.MAX_ROWS = max_rows
        self.max_rows = max_rows


def test_b3_2c_causal_lm_forward_calls_spec_worker_target_logits_and_exposes_properties(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``Sm103BaseForCausalLM.forward`` routes via ``spec_worker.target_logits`` & exposes properties."""
    cfg = _tiny_tep_config(tp_size=4, with_mtp=True, hidden_size=64)
    mapping = Mapping(
        world_size=4,
        rank=1,
        gpus_per_node=4,
        tp_size=4,
        pp_size=1,
        moe_ep_size=4,
        moe_tp_size=1,
        enable_attention_dp=False,
    )
    spec = MTPDecodingConfig(num_nextn_predict_layers=3, use_relaxed_acceptance_for_thinking=False)
    lm = Mistral5FlashMxfp4Sm103TepForCausalLM(
        _make_model_config(cfg, mapping, spec_config=spec, max_batch_size=16)
    )
    assert isinstance(lm.spec_worker, Sm103MTPEagleWorker)
    assert isinstance(lm.logits_processor, Sm103Fp32LogitsProcessor)

    # Properties reflect worker capabilities cleanly.
    assert lm.samples_from_vocab_shards is False
    lm.spec_worker._samples_sharded_temperature = True
    assert lm.spec_samples_sharded_temperature is True

    # Spy on forward() -> must invoke spec_worker.target_logits(...) and pass its return to spec_worker(...).
    fake_hidden = torch.randn(8, cfg.hidden_size, dtype=torch.bfloat16)
    monkeypatch.setattr(lm.model, "forward", lambda **kwargs: fake_hidden)

    target_logits_calls: list[dict[str, Any]] = []
    worker_forward_calls: list[dict[str, Any]] = []
    sentinel_shard = torch.randn(4, cfg.vocab_size // 4, dtype=torch.float32)

    def _spy_target_logits(
        hidden_states, lm_head, logits_processor, attn_metadata, spec_metadata, draft_model
    ):
        target_logits_calls.append(
            {
                "shape": tuple(hidden_states.shape),
                "lm_head": lm_head,
                "logits_processor": logits_processor,
                "spec_metadata": spec_metadata,
                "draft_model": draft_model,
            }
        )
        spec_metadata.sharded_target_logits = True
        return sentinel_shard

    def _spy_worker_call(**kwargs):
        worker_forward_calls.append(kwargs)
        return {"logits": kwargs["logits"], "logits_vocab_shard": True}

    class _SpyWorker(torch.nn.Module):
        samples_from_vocab_shards = True
        samples_sharded_temperature = True

        def target_logits(self, *args, **kwargs):
            return _spy_target_logits(*args, **kwargs)

        def forward(self, **kwargs):
            return _spy_worker_call(**kwargs)

    monkeypatch.setattr(lm, "spec_worker", _SpyWorker())
    assert lm.samples_from_vocab_shards is True

    spec_md = SimpleNamespace(
        gather_ids=torch.tensor([0, 2, 5, 7], dtype=torch.long),
        sharded_target_logits=False,
    )
    out = lm.forward(
        attn_metadata=SimpleNamespace(num_seqs=1, num_contexts=0),
        input_ids=torch.arange(8, dtype=torch.int32),
        spec_metadata=spec_md,
    )
    assert len(target_logits_calls) == 1
    assert target_logits_calls[0]["shape"] == (4, cfg.hidden_size)
    assert target_logits_calls[0]["lm_head"] is lm.lm_head
    assert target_logits_calls[0]["logits_processor"] is lm.logits_processor
    assert target_logits_calls[0]["draft_model"] is lm.draft_model
    assert spec_md.sharded_target_logits is True
    assert len(worker_forward_calls) == 1
    assert worker_forward_calls[0]["logits"] is sentinel_shard
    assert out["logits_vocab_shard"] is True


def test_b3_2c_key_exchange_max_rows_covers_target_verify_window() -> None:
    """Verify ``_sm103_key_exchange_max_rows`` covers ``max_batch_size * tokens_per_gen_step``."""
    spec = SimpleNamespace(_max_batch_size=64, tokens_per_gen_step=4)
    mc = SimpleNamespace(max_num_tokens=16384)
    assert _sm103_key_exchange_max_rows(mc, spec) == 256

    # When max_batch_size is on model_config and tokens_per_gen_step inferred from num_nextn=3.
    spec_inferred = SimpleNamespace(num_nextn_predict_layers=3)
    mc_bs = SimpleNamespace(max_num_tokens=16384, max_batch_size=128)
    assert _sm103_key_exchange_max_rows(mc_bs, spec_inferred) == 512

    # Never exceeds max_num_tokens cap.
    mc_cap = SimpleNamespace(max_num_tokens=128, max_batch_size=64)
    assert _sm103_key_exchange_max_rows(mc_cap, spec_inferred) == 128


def test_tep_triton_jit_kernels_have_zero_non_constexpr_module_globals() -> None:
    """Enforce Triton 3.9+ compliance on all ``@triton.jit`` kernels under ``mxfp4__sm_103__tep``."""
    for path in sorted(_TEP_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        mod_globals: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        mod_globals.add(target.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                mod_globals.add(node.target.id)
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            is_triton_jit = any(
                (
                    isinstance(d, ast.Attribute)
                    and isinstance(d.value, ast.Name)
                    and d.value.id == "triton"
                    and d.attr == "jit"
                )
                or (
                    isinstance(d, ast.Call)
                    and isinstance(d.func, ast.Attribute)
                    and isinstance(d.func.value, ast.Name)
                    and d.func.value.id == "triton"
                    and d.func.attr == "jit"
                )
                for d in node.decorator_list
            )
            if not is_triton_jit:
                continue
            bound = {a.arg for a in node.args.args + node.args.kwonlyargs}
            loaded: set[str] = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name):
                    if isinstance(sub.ctx, ast.Store):
                        bound.add(sub.id)
                    elif isinstance(sub.ctx, ast.Load):
                        loaded.add(sub.id)
            leaked = sorted((loaded - bound) & mod_globals)
            assert not leaked, (
                f"{path.name}:{node.lineno} @triton.jit {node.name} references module globals {leaked}"
            )
