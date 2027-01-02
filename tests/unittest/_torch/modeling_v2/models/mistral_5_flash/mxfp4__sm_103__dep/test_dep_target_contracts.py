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
"""CPU contracts, ADP collective path, and forward parity tests for ``mxfp4__sm_103__dep``."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tensorrt_llm._torch.configs.mistral_5_flash import Mistral5FlashConfig
from tensorrt_llm._torch.modeling_v2._features import PrefillCudaGraph
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash import decoder as default_decoder_mod
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_10x__default.modeling import (
    Mistral5FlashMxfp4ForCausalLM,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep import (
    modeling as dep_modeling,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.modeling import (
    DecodeTarget,
    Mistral5FlashMxfp4Sm103DepForCausalLM,
    Mistral5FlashSm103DepDecoder,
    PrefillTarget,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.multimodal import (
    Mistral5FlashMxfp4Sm103DepForConditionalGenerationV2,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.moe.mxfp4_clamped_relu2 import (
    run_mxfp4_clamped_relu2_moe,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common import (
    checkpoint_io as sm103_ckpt,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common import (
    layer_views as sm103_views,
)
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.mapping import Mapping


def _tiny_dep_config() -> Mistral5FlashConfig:
    return Mistral5FlashConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=64,
        hybrid_layer_pattern="M-*EME",
        gdp_num_heads=4,
        gdp_num_groups=4,
        gdp_num_householder=3,
        gdp_head_dim=16,
        gdp_key_head_dim=32,
        gdp_conv_kernel=4,
        wide_residual_num_streams=3,
        index_topk=16,
        index_n_heads=2,
        index_head_dim=16,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        n_shared_experts=1,
        moe_shared_expert_intermediate_size=64,
        moe_latent_size=32,
        mtp_num_hidden_layers=0,
        num_nextn_predict_layers=0,
        mtp_depth=0,
        vision_config=None,
        torch_dtype=torch.bfloat16,
    )


def _make_model_config(
    cfg: Mistral5FlashConfig,
    *,
    world_size: int = 1,
    rank: int = 0,
    moe_ep_size: int = 1,
    enable_attention_dp: bool = True,
) -> SimpleNamespace:
    mapping = Mapping(
        world_size=world_size,
        rank=rank,
        gpus_per_node=world_size,
        tp_size=world_size,
        pp_size=1,
        moe_ep_size=moe_ep_size,
        moe_tp_size=1,
        enable_attention_dp=enable_attention_dp,
    )
    return SimpleNamespace(
        pretrained_config=cfg,
        mapping=mapping,
        torch_dtype=torch.bfloat16,
        spec_config=None,
        disable_mm_encoder=False,
        allreduce_strategy=AllReduceStrategy.NCCL,
        quant_config=None,
        quant_config_dict=None,
        lm_head_gather_output=True,
        lm_head_output_dtype=None,
    )


def _synthetic_weights(cfg: Mistral5FlashConfig, seed: int = 321) -> dict[str, torch.Tensor]:
    manifest = sm103_ckpt.build_checkpoint_manifest(cfg, include_vision=False, include_mtp=False)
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


def _deterministic_cpu_attention(qkv: torch.Tensor, *, heads_q: int, head_dim: int) -> torch.Tensor:
    num_tokens = qkv.shape[0]
    q_dim = heads_q * head_dim
    q = qkv[:, :q_dim].reshape(num_tokens, heads_q, head_dim).float()
    k = qkv[:, q_dim : q_dim + head_dim].float()
    v = qkv[:, q_dim + head_dim : q_dim + 2 * head_dim].float()
    scores = torch.einsum("qhd,kd->qhk", q, k) * (head_dim**-0.5)
    mask = torch.triu(torch.ones((num_tokens, num_tokens), dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask[:, None, :], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = torch.einsum("qhk,kd->qhd", probs, v)
    return out.reshape(num_tokens, q_dim).to(qkv.dtype)


def _deterministic_cpu_gdp(
    x_norm: torch.Tensor,
    gdp_in: torch.Tensor,
    gdp_conv: torch.Tensor,
    neg_exp_a_log: torch.Tensor,
    gdp_dt_bias: torch.Tensor,
    gdp_norm: torch.Tensor,
    gdp_out: torch.Tensor,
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
    proj = torch.nn.functional.linear(x_norm, gdp_in)
    gate, raw, beta, time = proj.split((gdp_v, gdp_conv_dim, m * gdp_heads, gdp_heads), dim=-1)
    kernel_w = gdp_conv.shape[-1]
    padded = torch.cat((raw.new_zeros((kernel_w - 1, raw.shape[-1])), raw), dim=0).float()
    conv_out = torch.zeros_like(raw, dtype=torch.float32)
    for tap in range(kernel_w):
        conv_out = conv_out + padded[tap : tap + raw.shape[0]] * gdp_conv[:, tap].float()
    rows = torch.nn.functional.silu(conv_out).to(raw.dtype)

    v, k, q = rows.split(
        (m * gdp_heads * gdp_dv, m * gdp_heads * gdp_dk, gdp_heads * gdp_dk), dim=-1
    )
    v = v.reshape(-1, m, gdp_heads, gdp_dv).float()
    k = k.reshape(-1, m, gdp_heads, gdp_dk).float()
    q = q.reshape(-1, gdp_heads, gdp_dk).float()
    log_decay = (
        neg_exp_a_log * torch.nn.functional.softplus(time.float() + gdp_dt_bias)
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
    mixed = (normed.flatten(1) * gdp_norm.float()).to(x_norm.dtype)
    return torch.nn.functional.linear(mixed, gdp_out)


@pytest.mark.cpu_only
def test_dep_step_targets_replicated_shapes_and_contracts() -> None:
    """Verify innermost step_targets, replicated attention/GDP shapes, and non-ADP rejection."""
    assert Mistral5FlashMxfp4Sm103DepForCausalLM.step_targets == (PrefillTarget, DecodeTarget)
    assert Mistral5FlashMxfp4Sm103DepForConditionalGenerationV2.step_targets == (
        PrefillTarget,
        DecodeTarget,
    )
    assert Mistral5FlashMxfp4Sm103DepForConditionalGenerationV2.llm_class is (
        Mistral5FlashMxfp4Sm103DepForCausalLM
    )
    assert Mistral5FlashSm103DepDecoder.supports_prefill_cuda_graph is False
    for target in (PrefillTarget, DecodeTarget):
        found, entry = PrefillCudaGraph._find_declaration(target)
        assert found is True
        when, warn = entry
        assert warn is True and when is not None

    cfg = _tiny_dep_config()
    dep_dec = Mistral5FlashSm103DepDecoder(
        _make_model_config(cfg, world_size=2, rank=1, moe_ep_size=2, enable_attention_dp=True)
    )
    assert dep_dec.tp_size == 1 and dep_dec.dp_size == 2 and dep_dec.dp_rank == 1
    assert dep_dec.heads_q == cfg.num_attention_heads
    assert dep_dec.gdp_heads == cfg.gdp_num_heads
    assert dep_dec.local_experts == cfg.n_routed_experts // 2

    # Reject non-ADP mapping on DEP decoder.
    with pytest.raises(ValueError, match="enable_attention_dp=True"):
        Mistral5FlashSm103DepDecoder(
            _make_model_config(cfg, world_size=2, rank=0, moe_ep_size=2, enable_attention_dp=False)
        )


@pytest.mark.cpu_only
def test_dep_adp_moe_collective_invocation_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify DEP invokes 3x allgather + local MoE + reducescatter matching default ADP semantics."""
    cfg = _tiny_dep_config()
    weights = _synthetic_weights(cfg, seed=77)
    dep_model = Mistral5FlashMxfp4Sm103DepForCausalLM(
        _make_model_config(cfg, world_size=2, rank=0, moe_ep_size=2, enable_attention_dp=True)
    )
    dep_model.load_weights(weights)
    dep_model.post_load_weights()

    ag_calls: list[tuple[tuple[int, ...], Any]] = []
    rs_calls: list[tuple[tuple[int, ...], Any]] = []

    def _fake_allgather(tensor: torch.Tensor, sizes: Any, group: Any, pg: Any) -> torch.Tensor:
        del group, pg
        ag_calls.append((tuple(tensor.shape), sizes))
        return torch.cat((tensor, tensor), dim=0)

    def _fake_reducescatter(tensor: torch.Tensor, sizes: Any, group: Any, pg: Any) -> torch.Tensor:
        del group, pg
        rs_calls.append((tuple(tensor.shape), sizes))
        return tensor[: tensor.shape[0] // 2]

    def _cpu_ref_moe(*args: Any, **kwargs: Any) -> torch.Tensor:
        kwargs["backend"] = "ref"
        return run_mxfp4_clamped_relu2_moe(*args, **kwargs)

    monkeypatch.setattr(dep_modeling, "allgather", _fake_allgather)
    monkeypatch.setattr(dep_modeling, "reducescatter", _fake_reducescatter)
    monkeypatch.setattr(
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.moe.mxfp4_clamped_relu2.run_mxfp4_clamped_relu2_moe",
        _cpu_ref_moe,
    )

    moe_layer = next(v for v in dep_model.model.layer_views if v.moe is not None)
    assert moe_layer.moe is not None
    x = torch.randn(3, cfg.hidden_size, dtype=torch.bfloat16)
    out = dep_model.model._run_moe_view(moe_layer.moe, x, x, dp_sizes=[3, 3])

    assert out.shape == (3, cfg.hidden_size)
    assert len(ag_calls) == 3
    assert len(rs_calls) == 1
    assert all(sizes is None for _, sizes in ag_calls)
    assert rs_calls[0] == ((6, cfg.moe_latent_size), None)


@pytest.mark.cpu_only
@pytest.mark.parametrize("is_decode", [False, True], ids=["prefill", "decode"])
def test_dep_idle_rank_rows_zero_participates_in_moe_collectives(
    monkeypatch: pytest.MonkeyPatch,
    is_decode: bool,
) -> None:
    """Verify DEP idle rank (``rows == 0``, ``peer_active=True``) skips mixers and joins MoE collectives."""
    cfg = _tiny_dep_config()
    weights = _synthetic_weights(cfg, seed=88)
    dep_model = Mistral5FlashMxfp4Sm103DepForCausalLM(
        _make_model_config(cfg, world_size=2, rank=0, moe_ep_size=2, enable_attention_dp=True)
    )
    dep_model.load_weights(weights)
    dep_model.post_load_weights()

    peer_rows = 2
    ag_calls: list[tuple[tuple[int, ...], Any]] = []
    rs_calls: list[tuple[tuple[int, ...], Any]] = []
    local_moe_rows: list[int] = []

    def _fake_allgather(tensor: torch.Tensor, sizes: Any, group: Any, pg: Any) -> torch.Tensor:
        del group, pg
        ag_calls.append((tuple(tensor.shape), sizes))
        assert tensor.shape[0] == 0
        if tensor.dtype == torch.int32:
            return torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
        if tensor.dtype == torch.float32:
            return torch.full((peer_rows, tensor.shape[1]), 0.5, dtype=torch.float32)
        return torch.ones((peer_rows, tensor.shape[1]), dtype=tensor.dtype) * 0.05

    def _fake_reducescatter(tensor: torch.Tensor, sizes: Any, group: Any, pg: Any) -> torch.Tensor:
        del group, pg
        rs_calls.append((tuple(tensor.shape), sizes))
        return tensor[:0]

    def _forbid_mixer(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Idle rank (rows == 0) must not execute attention or GDP mixers.")

    orig_sm103_moe = sm103_views.sm103_w4a8_clamped_relu2_moe

    def _spy_sm103_moe(latent_in: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        local_moe_rows.append(latent_in.shape[0])
        kwargs["fallback_backend"] = "ref"
        kwargs["use_cutedsl_kernel"] = False
        return orig_sm103_moe(latent_in, *args, **kwargs)

    monkeypatch.setattr(dep_modeling, "allgather", _fake_allgather)
    monkeypatch.setattr(dep_modeling, "reducescatter", _fake_reducescatter)
    monkeypatch.setattr(sm103_views, "sm103_w4a8_clamped_relu2_moe", _spy_sm103_moe)
    monkeypatch.setattr(sm103_views.Sm103BaseDecoder, "_run_attention_view", _forbid_mixer)
    monkeypatch.setattr(sm103_views.Sm103BaseDecoder, "_run_gdp_view", _forbid_mixer)

    empty_ids = torch.empty((0,), dtype=torch.int32)
    md = SimpleNamespace(
        num_seqs=0,
        num_contexts=0,
        num_ctx_tokens=0,
        max_seq_len=32,
        seq_lens=torch.empty((0,), dtype=torch.int32),
        seq_lens_cuda=torch.empty((0,), dtype=torch.int32),
        kv_lens_runtime=torch.empty((0,), dtype=torch.int32),
        kv_lens_cuda_runtime=torch.empty((0,), dtype=torch.int32),
        all_rank_num_tokens=[0, peer_rows],
    )
    target = dep_model.model._decode if is_decode else dep_model.model._prefill

    hidden = target.forward(md, input_ids=empty_ids, all_rank_num_tokens=[0, peer_rows])
    assert hidden.shape == (0, cfg.hidden_size)
    assert hidden.dtype == torch.bfloat16

    num_moe_blocks = sum(1 for v in dep_model.model.layer_views if v.moe is not None)
    assert num_moe_blocks == 2
    assert len(ag_calls) == 3 * num_moe_blocks
    assert all(sizes == [0, peer_rows] for _, sizes in ag_calls)
    assert len(rs_calls) == num_moe_blocks
    assert rs_calls == [((peer_rows, cfg.moe_latent_size), [0, peer_rows])] * num_moe_blocks
    assert local_moe_rows == [peer_rows] * num_moe_blocks

    # Also exercise CausalLM.forward() on an idle rank (picks DecodeTarget via num_contexts==0).
    ag_calls.clear()
    rs_calls.clear()
    local_moe_rows.clear()
    logits = dep_model(
        md, input_ids=empty_ids, return_context_logits=True, all_rank_num_tokens=[0, peer_rows]
    )
    assert logits.shape == (0, cfg.vocab_size)
    assert logits.dtype == torch.float32
    assert len(ag_calls) == 3 * num_moe_blocks
    assert len(rs_calls) == num_moe_blocks
    assert local_moe_rows == [peer_rows] * num_moe_blocks


@pytest.mark.cpu_only
@pytest.mark.parametrize("is_decode", [False, True], ids=["prefill", "decode"])
def test_dep_forward_numerical_parity_against_default_tiny_cpu(
    monkeypatch: pytest.MonkeyPatch, is_decode: bool
) -> None:
    """Verify end-to-end forward logits of SM103 DEP match ``mxfp4__sm_10x__default`` on CPU."""
    cfg = _tiny_dep_config()
    weights = _synthetic_weights(cfg, seed=99)

    default_model = Mistral5FlashMxfp4ForCausalLM(
        _make_model_config(cfg, world_size=1, rank=0, moe_ep_size=1, enable_attention_dp=True)
    )
    dep_model = Mistral5FlashMxfp4Sm103DepForCausalLM(
        _make_model_config(cfg, world_size=1, rank=0, moe_ep_size=1, enable_attention_dp=True)
    )
    assert default_model.lm_head.weight.dtype == torch.bfloat16
    assert dep_model.lm_head.weight.dtype == torch.bfloat16
    default_model.load_weights(weights)
    dep_model.load_weights(weights)
    dep_model.post_load_weights()

    monkeypatch.setattr(
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.attention_metadata.attention_step_args",
        lambda md, *, n_rows, decode=False: {"num_ctx_tokens": 0 if decode else n_rows},
    )
    monkeypatch.setattr(
        sm103_views,
        "attention_step_args",
        lambda md, *, n_rows, decode=False: {"num_ctx_tokens": 0 if decode else n_rows},
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.gdp.prepare_gdp_step",
        lambda md, n_rows: SimpleNamespace(contexts=0 if is_decode else 1),
    )
    monkeypatch.setattr(
        sm103_views,
        "prepare_sm103_gdp_step",
        lambda md, n_rows: SimpleNamespace(contexts=0 if is_decode else 1),
    )

    def _default_run_attn(self, layer_idx, prefix, x_norm, raw_hidden, step_args, md, **kw):
        del layer_idx, raw_hidden, step_args, md, kw
        qkv = torch.nn.functional.linear(x_norm, self.w[f"{prefix}qkv"])
        out = _deterministic_cpu_attention(qkv, heads_q=self.heads_q, head_dim=self.head_dim)
        return self.tp_reduce(torch.nn.functional.linear(out, self.w[f"{prefix}o"])), None

    def _sm103_run_attn(self, layer_idx, attn, x_norm, raw_hidden, step_args, md, **kw):
        del layer_idx, raw_hidden, step_args, md, kw
        qkv = torch.nn.functional.linear(x_norm, attn.qkv)
        out = _deterministic_cpu_attention(qkv, heads_q=self.heads_q, head_dim=self.head_dim)
        return self._reduce_mixer(torch.nn.functional.linear(out, attn.o)), None

    def _default_run_gdp(self, layer_idx, prefix, x_norm, gdp_step, md):
        del layer_idx, gdp_step, md
        proj = _deterministic_cpu_gdp(
            x_norm,
            self.w[f"{prefix}gdp_in"],
            self.w[f"{prefix}gdp_conv"],
            -self.w[f"{prefix}gdp_a_log"].float().exp(),
            self.w[f"{prefix}gdp_dt_bias"],
            self.w[f"{prefix}gdp_norm"],
            self.w[f"{prefix}gdp_out"],
            gdp_v=self.gdp_v,
            gdp_conv_dim=self.gdp_conv,
            m=self.m,
            gdp_heads=self.gdp_heads,
            gdp_dv=self.gdp_dv,
            gdp_dk=self.gdp_dk,
            gdp_g_clamp_value=self.gdp_g_clamp_value,
            gdp_eps=self.gdp_eps,
        )
        return self.tp_reduce(proj)

    def _sm103_run_gdp(self, layer_idx, gdp, x_norm, gdp_step, md, *, x_norm_mxfp8=None, **kw):
        del layer_idx, gdp_step, md, x_norm_mxfp8, kw
        proj = _deterministic_cpu_gdp(
            x_norm,
            gdp.gdp_in,
            gdp.gdp_conv,
            gdp.neg_exp_a_log,
            gdp.gdp_dt_bias,
            gdp.gdp_norm,
            gdp.gdp_out,
            gdp_v=self.gdp_v,
            gdp_conv_dim=self.gdp_conv,
            m=self.m,
            gdp_heads=self.gdp_heads,
            gdp_dv=self.gdp_dv,
            gdp_dk=self.gdp_dk,
            gdp_g_clamp_value=self.gdp_g_clamp_value,
            gdp_eps=self.gdp_eps,
        )
        return self._reduce_mixer(proj)

    def _cpu_ref_moe(*args: Any, **kwargs: Any) -> torch.Tensor:
        kwargs["backend"] = "ref"
        return run_mxfp4_clamped_relu2_moe(*args, **kwargs)

    monkeypatch.setattr(
        default_decoder_mod.Mistral5FlashDecoder, "_run_attention", _default_run_attn
    )
    monkeypatch.setattr(default_decoder_mod.Mistral5FlashDecoder, "_run_gdp", _default_run_gdp)
    monkeypatch.setattr(sm103_views.Sm103BaseDecoder, "_run_attention_view", _sm103_run_attn)
    monkeypatch.setattr(sm103_views.Sm103BaseDecoder, "_run_gdp_view", _sm103_run_gdp)
    monkeypatch.setattr(
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.moe.mxfp4_clamped_relu2.run_mxfp4_clamped_relu2_moe",
        _cpu_ref_moe,
    )

    called_targets: list[type] = []
    orig_prefill = dep_modeling.PrefillTarget.forward
    orig_decode = dep_modeling.DecodeTarget.forward

    def _spy_prefill(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        called_targets.append(PrefillTarget)
        return orig_prefill(self, *args, **kwargs)

    def _spy_decode(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        called_targets.append(DecodeTarget)
        return orig_decode(self, *args, **kwargs)

    monkeypatch.setattr(dep_modeling.PrefillTarget, "forward", _spy_prefill)
    monkeypatch.setattr(dep_modeling.DecodeTarget, "forward", _spy_decode)

    input_ids = torch.tensor([2, 9, 14, 28], dtype=torch.int32)
    md = _make_fake_attn_metadata(is_decode=is_decode, num_tokens=input_ids.numel())

    ref_logits = default_model(md, input_ids=input_ids, return_context_logits=True)
    got_logits = dep_model(md, input_ids=input_ids, return_context_logits=True)

    assert called_targets == [DecodeTarget if is_decode else PrefillTarget]
    assert got_logits.shape == ref_logits.shape
    assert got_logits.dtype == torch.float32
    torch.testing.assert_close(got_logits, ref_logits, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="Blackwell SM103 GPU required",
)
def test_cuda_dep_decoder_step_cuda_graph_replay() -> None:
    """Capture SM103 DEP DecodeTarget once, replay on changed inputs, and verify parity with eager."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention.fp8_dsa_indexer import (
        INDEXER_CACHE_BYTES_PER_TOKEN,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention.sparse_mqa_fp8 import (
        FP8_ROW_BYTES,
    )
    from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata

    device = torch.device("cuda")
    cfg = Mistral5FlashConfig(
        vocab_size=64,
        hidden_size=256,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=256,
        hybrid_layer_pattern="*E*E",
        gdp_num_heads=4,
        gdp_num_groups=4,
        gdp_num_householder=3,
        gdp_head_dim=64,
        gdp_key_head_dim=64,
        gdp_conv_kernel=4,
        wide_residual_num_streams=3,
        index_topk=2048,
        index_n_heads=8,
        index_head_dim=128,
        n_routed_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=256,
        n_shared_experts=1,
        moe_shared_expert_intermediate_size=256,
        moe_latent_size=256,
        mtp_num_hidden_layers=0,
        num_nextn_predict_layers=0,
        vision_config=None,
        torch_dtype=torch.bfloat16,
    )
    weights = {k: v.to(device) for k, v in _synthetic_weights(cfg, seed=609).items()}
    model = Mistral5FlashMxfp4Sm103DepForCausalLM(
        _make_model_config(cfg, world_size=1, rank=0, moe_ep_size=1, enable_attention_dp=True)
    )
    model.load_weights(weights)
    model.post_load_weights()

    kv_lens = (2560, 3072)
    max_seq_len = 4096
    tokens_per_block = 32
    num_seqs = len(kv_lens)
    max_blocks = max_seq_len // tokens_per_block
    num_blocks = num_seqs * max_blocks
    block_table = torch.arange(num_blocks, dtype=torch.int32, device=device).view(
        num_seqs, max_blocks
    )
    gen = torch.Generator(device="cpu").manual_seed(610)
    fp8_caches: dict[int, torch.Tensor] = {}
    idx_caches: dict[int, torch.Tensor] = {}
    one_scales = torch.full((4,), 0.25, dtype=torch.float32).view(torch.uint8)
    for layer_idx in (0, 1):
        kv_buf = torch.zeros(
            (num_blocks, tokens_per_block, FP8_ROW_BYTES), dtype=torch.uint8, device=device
        )
        kv_buf[:, :, :512].copy_(
            torch.randint(
                0x20, 0x40, (num_blocks, tokens_per_block, 512), generator=gen, dtype=torch.uint8
            )
        )
        kv_buf[:, :, 512:].copy_(one_scales)
        fp8_caches[layer_idx] = kv_buf
        idx_buf = torch.zeros(
            (num_blocks, tokens_per_block, 1, INDEXER_CACHE_BYTES_PER_TOKEN),
            dtype=torch.uint8,
            device=device,
        )
        idx_buf.view(num_blocks, -1)[:, : tokens_per_block * 128].copy_(
            torch.randint(
                0x20, 0x40, (num_blocks, tokens_per_block * 128), generator=gen, dtype=torch.uint8
            )
        )
        idx_buf.view(num_blocks, -1)[:, tokens_per_block * 128 :].copy_(
            torch.full((num_blocks, tokens_per_block), 0.5, dtype=torch.float32)
            .view(torch.uint8)
            .reshape(num_blocks, tokens_per_block * 4)
        )
        idx_caches[layer_idx] = idx_buf

    class _FakeKvManager:
        use_fp8_sparse_mqa = True
        tokens_per_block = 32
        indexer_k_cache_page_scale = 1

        def get_sparse_mqa_fp8_kv_buffer(self, layer_idx: int) -> torch.Tensor:
            return fp8_caches[layer_idx]

        def get_index_k_buffers(self, layer_idx: int) -> tuple[torch.Tensor, None]:
            return idx_caches[layer_idx], None

    seq_lens_cpu = torch.ones(num_seqs, dtype=torch.int32)
    kv_lens_cpu = torch.tensor(kv_lens, dtype=torch.int32)
    seq_lens_dev = seq_lens_cpu.to(device)
    kv_lens_dev = kv_lens_cpu.to(device)
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    sched = get_paged_mqa_logits_metadata(kv_lens_dev.view(-1, 1).contiguous(), 64, sm_count)
    kv_block_offsets = torch.stack((block_table, block_table), dim=1).unsqueeze(0).contiguous()
    md = SimpleNamespace(
        num_seqs=num_seqs,
        num_contexts=0,
        num_ctx_tokens=0,
        max_seq_len=max_seq_len,
        max_context_length=max_seq_len,
        max_num_requests=num_seqs,
        max_num_sequences=num_seqs,
        tokens_per_block=tokens_per_block,
        seq_lens=seq_lens_cpu,
        seq_lens_cuda=seq_lens_dev,
        prompt_lens_cpu_runtime=seq_lens_cpu,
        prompt_lens_cuda_runtime=seq_lens_dev,
        kv_lens=kv_lens_cpu,
        kv_lens_cuda=kv_lens_dev,
        kv_lens_runtime=kv_lens_cpu,
        kv_lens_cuda_runtime=kv_lens_dev,
        host_total_kv_lens=kv_lens_cpu,
        host_request_types_runtime=torch.ones(num_seqs, dtype=torch.int32),
        kv_cache_block_offsets=kv_block_offsets,
        host_kv_cache_pool_pointers=None,
        host_kv_cache_pool_mapping=None,
        effective_workspace=None,
        block_table=block_table,
        block_ids_per_seq=block_table,
        indexer_scheduler_metadata=sched,
        kv_cache_manager=_FakeKvManager(),
        trtllm_gen_jit_warmup=False,
        use_paged_context_fmha=False,
        effective_beam_width=1,
        cache_indirection=None,
        max_context_q_len_override=None,
        is_cross=False,
        is_spec_decoding_enabled=False,
        use_spec_decoding=False,
        is_spec_dec_tree=False,
        spec_decoding_generation_lengths=None,
        spec_decoding_position_offsets=None,
        spec_decoding_packed_mask=None,
        spec_decoding_bl_tree_mask_offset=None,
        spec_decoding_bl_tree_mask=None,
        spec_bl_tree_first_sparse_mask_offset_kv=None,
        max_total_draft_tokens=0,
        num_sparse_topk=2048,
        flash_mla_tile_scheduler_metadata=None,
        flash_mla_num_splits=None,
        force_prepare_spec_dec_tree_mask=False,
        mamba_metadata=SimpleNamespace(
            state_indices=torch.arange(num_seqs, dtype=torch.int32, device=device),
            has_initial_states=torch.zeros(num_seqs, dtype=torch.bool, device=device),
            query_start_loc=torch.zeros(1, dtype=torch.int32, device=device),
            query_start_loc_long=torch.zeros(1, dtype=torch.int64, device=device),
        ),
        is_cuda_graph=True,
    )
    decoder = model.model
    input_ids = torch.tensor([6, 31], dtype=torch.int32, device=device)
    position_ids = torch.tensor([2559, 3071], dtype=torch.int32, device=device)

    with torch.inference_mode():
        _ = decoder.forward(md, input_ids=input_ids, position_ids=position_ids)
        torch.cuda.synchronize()
        fp8_snap = {k: v.clone() for k, v in fp8_caches.items()}
        idx_snap = {k: v.clone() for k, v in idx_caches.items()}

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_graph = decoder.forward(md, input_ids=input_ids, position_ids=position_ids)
        out_capture = out_graph.clone()

        for k, v in fp8_snap.items():
            fp8_caches[k].copy_(v)
        for k, v in idx_snap.items():
            idx_caches[k].copy_(v)
        input_ids.copy_(torch.tensor([53, 13], dtype=torch.int32, device=device))
        graph.replay()
        torch.cuda.synchronize()
        out_replay = out_graph.clone()

        for k, v in fp8_snap.items():
            fp8_caches[k].copy_(v)
        for k, v in idx_snap.items():
            idx_caches[k].copy_(v)
        out_eager = decoder.forward(md, input_ids=input_ids, position_ids=position_ids)
        torch.cuda.synchronize()

    assert not torch.equal(out_replay, out_capture), "DEP graph replay ignored changed inputs"
    torch.testing.assert_close(out_replay, out_eager, rtol=1.5e-2, atol=3e-2)
