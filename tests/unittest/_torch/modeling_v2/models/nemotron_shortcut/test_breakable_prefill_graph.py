# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for breakable prefill CUDA graph support on ShortcutForCausalLM."""

from __future__ import annotations

import contextlib
from functools import partial
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder as decoder_mod
from tensorrt_llm._torch.configs.nemotron_shortcut import NemotronShortcutTextConfig
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import archs
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import moe as moe_mod
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import (
    ShortcutDecoder,
    ShortcutForCausalLM,
    ShortcutSm90ForCausalLM,
    Sm90ShortcutDecoder,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.moe import grouped_experts
from tensorrt_llm._torch.utils import model_extra_attrs


@pytest.mark.cpu_only
def test_prepare_bcg_step_and_break_tail_zeroing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify step prep refreshes state across live==0 / live>0 and breaks zero padded rows."""
    bind_calls: list[object] = []
    attn_step_calls: list[tuple[int, bool]] = []

    monkeypatch.setattr(
        decoder_mod,
        "attention_step_args",
        lambda md, n_rows, decode: attn_step_calls.append((n_rows, decode)) or {"n_rows": n_rows},
    )
    monkeypatch.setattr(decoder_mod, "prepare_gdp_step", lambda md, n_rows: ("gdp", n_rows))

    core = ShortcutDecoder.__new__(ShortcutDecoder)
    core._init_bcg_state()
    # The GDP break mixes through the decoder's override point. A break that calls gdp_mixer
    # itself runs the family mixer on this bare decoder and fails.
    core._gdp_mixer = lambda p, x, md, layer_idx, step, **kw: torch.full(
        (x.shape[0], 4), float(layer_idx + 1)
    )
    core._kv_layer = {}
    core._cache_bound = False
    core._bind_cache_layout = lambda md: (
        bind_calls.append(md)
        or core._kv_layer.update({0: "kv0"})
        or setattr(core, "_cache_bound", True)
    )
    core.index = None
    core.has_local_attention = True
    core.has_gdp = True
    core._layers = [{"layer_idx": 0, "id": 0}]
    core._layer_by_id = {0: core._layers[0]}
    core.tp_reduce = lambda t: t

    def _attend_stub(kv, p, qkv, iq, step, md, plan, idx, *, return_quantized: bool = False):
        assert return_quantized is False
        return torch.full((qkv.shape[0], 6), 3.0), None

    core._attend = _attend_stub

    holder = ShortcutForCausalLM.__new__(ShortcutForCausalLM)
    holder.__dict__["model"] = core

    # 1. Idle rank (live == 0): skips _bind_cache_layout and zeroes entire output buffers.
    md0 = SimpleNamespace(num_tokens=0, num_contexts=0)
    holder._prepare_bcg_step(md0)
    assert bind_calls == []
    assert core._bcg_state is not None
    assert core._bcg_state.live == 0
    assert core._bcg_state.step is None and core._bcg_state.gdp_step is None
    g_buf = torch.ones((8, 4))
    a_buf = torch.ones((8, 6))
    core._bcg_gdp_break(0, torch.zeros((8, 4)), g_buf)
    core._bcg_attn_break(0, torch.zeros((8, 6)), torch.zeros((8, 6)), a_buf)
    assert torch.equal(g_buf, torch.zeros((8, 4)))
    assert torch.equal(a_buf, torch.zeros((8, 6)))

    # 2. A live step refreshes _bcg_state, writes live rows, and zeroes padded tail rows.
    md1 = SimpleNamespace(num_tokens=3, num_contexts=1)
    holder._prepare_bcg_step(md1)
    assert len(bind_calls) == 1
    assert core._bcg_state is not None
    assert core._bcg_state.live == 3
    assert core._bcg_state.step == {"n_rows": 3}
    assert core._bcg_state.gdp_step == ("gdp", 3)
    assert attn_step_calls == [(3, False)]

    g_buf.fill_(9.0)
    a_buf.fill_(9.0)
    core._bcg_gdp_break(0, torch.zeros((8, 4)), g_buf)
    core._bcg_attn_break(0, torch.zeros((8, 6)), torch.zeros((8, 6)), a_buf)
    assert torch.equal(g_buf[:3], torch.full((3, 4), 1.0))
    assert torch.equal(g_buf[3:], torch.zeros((5, 4)))
    assert torch.equal(a_buf[:3], torch.full((3, 6), 3.0))
    assert torch.equal(a_buf[3:], torch.zeros((5, 6)))


@pytest.mark.cpu_only
def test_mtp_forward_slices_padded_tokens_and_clears_bcg_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify MTP forward slices padded tensors and always clears _bcg_state."""
    captured: dict[str, object] = {}

    class _DummyEplb:
        def forward_scope(self) -> contextlib.AbstractContextManager[None]:
            return contextlib.nullcontext()

    class _DummyCore:
        def __init__(self, *, fail: bool = False) -> None:
            self.eplb = _DummyEplb()
            self._kv_layer = {0: "kv0"}
            self._cache_bound = True
            self.has_local_attention = True
            self.mtp_enabled = True
            self.is_last_pp = True
            self.index = None
            self.has_gdp = False
            self._bcg_state = None
            self._fail = fail

        def __call__(
            self,
            *,
            attn_metadata: Any,
            input_ids: torch.Tensor | None,
            position_ids: torch.Tensor | None,
            inputs_embeds: torch.Tensor | None,
            lora_params: Any,
        ) -> torch.Tensor:
            assert self._bcg_state is not None
            assert self._bcg_state.md is attn_metadata
            assert self._bcg_state.live == attn_metadata.num_tokens
            assert self._bcg_state.step == {"n_rows": attn_metadata.num_tokens}
            if self._fail:
                raise RuntimeError("injected body failure")
            return torch.arange(attn_metadata.padded_num_tokens * 4, dtype=torch.float32).reshape(
                attn_metadata.padded_num_tokens, 4
            )

    monkeypatch.setattr(decoder_mod, "is_in_breakable_cuda_graph", lambda: True)
    monkeypatch.setattr(
        decoder_mod, "attention_step_args", lambda md, n_rows, decode: {"n_rows": n_rows}
    )

    holder = ShortcutForCausalLM.__new__(ShortcutForCausalLM)
    core = _DummyCore()
    holder.__dict__["model"] = core
    holder.__dict__["lm_head"] = object()
    holder.__dict__["draft_model"] = object()
    holder.__dict__["logits_processor"] = lambda h, head, md, gather: h
    holder.__dict__["spec_worker"] = lambda **kw: captured.update(kw) or kw

    md = SimpleNamespace(num_tokens=3, padded_num_tokens=8, num_contexts=1)
    spec_md = SimpleNamespace(gather_ids=torch.tensor([0, 2]))
    input_ids = torch.arange(8, dtype=torch.int32)
    position_ids = torch.arange(8, dtype=torch.int32).unsqueeze(0)

    holder.forward(
        attn_metadata=md,
        input_ids=input_ids,
        position_ids=position_ids,
        spec_metadata=spec_md,
    )
    assert core._bcg_state is None
    expected_hidden = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    assert torch.equal(captured["hidden_states"], expected_hidden)
    assert torch.equal(captured["input_ids"], torch.tensor([0, 1, 2], dtype=torch.int32))
    assert torch.equal(captured["position_ids"], torch.tensor([[0, 1, 2]], dtype=torch.int32))
    assert torch.equal(captured["logits"], expected_hidden[[0, 2]])
    assert ShortcutDecoder.supports_prefill_cuda_graph is True

    # Exceptions inside forward must also drop per-step BCG references.
    failing_core = _DummyCore(fail=True)
    holder.__dict__["model"] = failing_core
    with pytest.raises(RuntimeError, match="injected body failure"):
        holder.forward(
            attn_metadata=md,
            input_ids=input_ids,
            position_ids=position_ids,
            spec_metadata=spec_md,
        )
    assert failing_core._bcg_state is None


@pytest.mark.cpu_only
def test_moe_masks_padded_rows_before_dp_allgather(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ShortcutDecoder.moe routes padded rows to -1 before attention-DP allgather."""
    gathered_inputs: list[torch.Tensor] = []

    def _stub_allgather(
        x: torch.Tensor, sizes: list[int] | None, group: list[int], pg: Any
    ) -> torch.Tensor:
        gathered_inputs.append(x.clone())
        return x

    monkeypatch.setattr(decoder_mod, "allgather", _stub_allgather)
    monkeypatch.setattr(decoder_mod, "reducescatter", lambda x, sizes, group, pg: x)

    core = ShortcutDecoder.__new__(ShortcutDecoder)
    core.attn_dp = True
    core.batch_invariant = False
    core.dp_size = 2
    core._dep_lam = None
    core._dep_lam_rag = None
    core.tp_group = [0, 1]
    core.process_group = None
    core.topk = 2
    core.routed_scale = 1.0
    core.moe_ep_rank = 0
    core.clamp = 10.0
    core.eps = 1e-6
    core.mm = lambda x, w, out_dtype=None, quantized=None: (x @ w).to(out_dtype or x.dtype)
    core._norm = lambda x, w: x
    core._norm_rounded_q = lambda x, w, plan=None: (x, None)
    core._mlp = lambda x, up, down, red, x_q=None, plan_down=None: torch.zeros_like(x)

    n_rows, hidden, latent, num_experts = 6, 8, 4, 4
    routed_in = torch.ones((n_rows, hidden), dtype=torch.float32)
    shared_in = torch.zeros_like(routed_in)
    p: dict[str, Any] = {
        "router": torch.arange(hidden * num_experts, dtype=torch.float32).reshape(
            hidden, num_experts
        )
        * 0.01,
        "router_bias": torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float32),
        "fc1_latent": torch.eye(hidden, latent, dtype=torch.float32),
        "fc2_norm": torch.ones(latent, dtype=torch.float32),
        "fc2_latent": torch.eye(latent, hidden, dtype=torch.float32),
        "shared_up": None,
        "shared_down": None,
        "experts_up": None,
        "experts_down": None,
        "expert_op": lambda lat, ids, w, up, down, rank, clamp: torch.zeros_like(lat),
    }

    # Mask longer than n_rows tests slicing to ids.shape[0]; rows 0..2 live, rows 3..5 padded.
    pad_mask = torch.tensor([False, False, False, True, True, True, True, True], dtype=torch.bool)
    with model_extra_attrs({"moe_graph_padding": pad_mask}):
        core.moe(p, routed_in, shared_in, None, lambda t: t)

    assert len(gathered_inputs) == 3
    gathered_ids = gathered_inputs[1]
    assert gathered_ids.shape == (n_rows, core.topk)
    assert (gathered_ids[:3] >= 0).all()
    assert (gathered_ids[3:] == -1).all()


class _Nvfp4KvTestDecoder(ShortcutDecoder):
    nvfp4_kv = True

    def _declare_attention(self, w: Any, prefix: str, P: Any) -> None:
        super()._declare_attention(w, prefix, P)
        w[prefix + "kv_scales"] = P(3, dtype=torch.float32)
        w[prefix + "inv_kv_scales"] = P(3, dtype=torch.float32)

    def _attention_views(self, prefix: str) -> dict[str, Any]:
        views = super()._attention_views(prefix)
        views["kv_scales"] = self.w[prefix + "kv_scales"]
        views["inv_kv_scales"] = self.w[prefix + "inv_kv_scales"]
        return views


class _Nvfp4KvTestForCausalLM(ShortcutForCausalLM):
    decoder_cls = _Nvfp4KvTestDecoder


class _Sm90Nvfp4KvTestDecoder(_Nvfp4KvTestDecoder, Sm90ShortcutDecoder):
    """The NVFP4 KV test decoder with the SM90 ops and the SM90 expert binding."""


class _Sm90Nvfp4KvTestForCausalLM(ShortcutSm90ForCausalLM):
    decoder_cls = _Sm90Nvfp4KvTestDecoder


class _Bf16TestForCausalLM(ShortcutForCausalLM):
    decoder_cls = ShortcutDecoder


class _MiniCacheManager:
    """Minimal CUDA hybrid cache holding GDP state, index keys, and NVFP4 or BF16 KV pages."""

    def __init__(
        self,
        core: ShortcutDecoder,
        *,
        num_slots: int = 6,
        num_kv_pages: int | None = None,
        page_size: int = 32,
        pages_per_seq: int = 1,
        max_batch: int = 4,
        verify_width: int = 2,
        nvfp4_kv: bool = True,
        seed: int = 31,
    ) -> None:
        self.num_slots = num_slots
        self.num_kv_pages = num_slots if num_kv_pages is None else num_kv_pages
        self.page_size = page_size
        self.pages_per_seq = pages_per_seq
        self.nvfp4_kv = nvfp4_kv
        self.slot_scale = 2
        self.layer_offsets = {1: 0}
        self.index_scales = [self.slot_scale]
        self.mixed_precision_max_seq_len = page_size * pages_per_seq
        gen = torch.Generator(device="cuda").manual_seed(seed)
        conv_w = core.gdp_kernel - 1
        self.conv = (
            torch.randn(num_slots, core.gdp_conv, conv_w, device="cuda", generator=gen) * 0.25
        ).bfloat16()
        self.temporal = (
            torch.randn(
                num_slots, core.gdp_heads, core.gdp_dv, core.gdp_dk, device="cuda", generator=gen
            )
            * 0.1
        )
        self.intermediate_conv_window = torch.zeros(
            max_batch, verify_width, core.gdp_conv, conv_w, dtype=torch.bfloat16, device="cuda"
        )
        self.intermediate_ssm = torch.zeros(
            max_batch,
            verify_width,
            core.gdp_heads,
            core.gdp_dv,
            core.gdp_dk,
            dtype=torch.float32,
            device="cuda",
        )
        self.intermediate_state_indices = torch.arange(max_batch, dtype=torch.int32, device="cuda")
        self.index_k = (
            torch.randn(
                self.num_kv_pages, page_size, 1, core.index_dim, device="cuda", generator=gen
            )
            * 0.25
        ).bfloat16()
        if nvfp4_kv:
            self.kv_data = torch.randint(
                0,
                256,
                (self.num_kv_pages, 2, 1, page_size, core.head_dim // 2),
                dtype=torch.uint8,
                device="cuda",
                generator=gen,
            )
            # Positive e4m3 scales avoiding 0x7f (NaN) keep pre-existing history finite.
            self.kv_scales = torch.randint(
                0x28,
                0x3B,
                (self.num_kv_pages, 2, 1, page_size, core.head_dim // 16),
                dtype=torch.uint8,
                device="cuda",
                generator=gen,
            )
            self.kv_bf16 = None
            self.pool_pointers = None
            self.workspace = None
        else:
            self.kv_data = None
            self.kv_scales = None
            self.kv_bf16 = (
                torch.randn(
                    self.num_kv_pages, 2, 1, page_size, core.head_dim, device="cuda", generator=gen
                )
                * 0.25
            ).bfloat16()
            self.pool_pointers = torch.zeros(1, 2, dtype=torch.int64, device="cpu")
            self.pool_pointers[0, 0] = self.kv_bf16.data_ptr()
            self.workspace = torch.empty(0, dtype=torch.int8, device="cuda")
        self._mamba_cache = SimpleNamespace(
            conv=self.conv,
            temporal=self.temporal,
            intermediate_conv_window=self.intermediate_conv_window,
            intermediate_ssm=self.intermediate_ssm,
        )

    def mamba_layer_cache(self, layer_idx: int) -> SimpleNamespace:
        assert layer_idx == 0
        return self._mamba_cache

    def get_index_k_buffer(self, layer: int, head_dim: int) -> torch.Tensor:
        assert layer == 1 and head_dim == self.index_k.shape[-1]
        return self.index_k

    def get_nvfp4_kv_buffers(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        assert layer == 1 and self.kv_data is not None and self.kv_scales is not None
        return self.kv_data, self.kv_scales

    def snapshot(self) -> dict[str, torch.Tensor]:
        snap = {
            "conv": self.conv.clone(),
            "temporal": self.temporal.clone(),
            "intermediate_conv_window": self.intermediate_conv_window.clone(),
            "intermediate_ssm": self.intermediate_ssm.clone(),
            "index_k": self.index_k.clone(),
        }
        if self.nvfp4_kv:
            assert self.kv_data is not None and self.kv_scales is not None
            snap["kv_data"] = self.kv_data.clone()
            snap["kv_scales"] = self.kv_scales.clone()
        else:
            assert self.kv_bf16 is not None
            snap["kv_bf16"] = self.kv_bf16.clone()
        return snap

    def restore(self, snap: dict[str, torch.Tensor]) -> None:
        self.conv.copy_(snap["conv"])
        self.temporal.copy_(snap["temporal"])
        self.intermediate_conv_window.copy_(snap["intermediate_conv_window"])
        self.intermediate_ssm.copy_(snap["intermediate_ssm"])
        self.index_k.copy_(snap["index_k"])
        if self.nvfp4_kv:
            assert self.kv_data is not None and self.kv_scales is not None
            self.kv_data.copy_(snap["kv_data"])
            self.kv_scales.copy_(snap["kv_scales"])
        else:
            assert self.kv_bf16 is not None
            self.kv_bf16.copy_(snap["kv_bf16"])


def _build_tiny_decoder(
    seed: int = 17,
    *,
    nvfp4_kv: bool = True,
    head_dim: int = 64,
    index_topk: int = 32,
    sm90: bool = False,
) -> ShortcutForCausalLM:
    from tensorrt_llm.mapping import Mapping

    cfg = NemotronShortcutTextConfig(
        dtype=torch.bfloat16,
        vocab_size=64,
        hidden_size=64,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=head_dim,
        index_topk=index_topk,
        index_head_dim=64,
        gdp_num_heads=4,
        gdp_num_groups=4,
        gdp_num_householder=3,
        gdp_head_dim=16,
        gdp_key_head_dim=32,
        gdp_conv_kernel=4,
        n_routed_experts=16,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        moe_shared_expert_intermediate_size=64,
        moe_latent_size=32,
        block_types=["shortcut_moe_gdp", "shortcut_moe_attn"],
        residual_in_fp32=True,
        moe_router_bias_space="logit",
        gdp_g_clamp_value=20.0,
    )
    if sm90:
        assert nvfp4_kv, "the SM90 test decoder stores NVFP4 KV pages"
        model_cls = _Sm90Nvfp4KvTestForCausalLM
    else:
        model_cls = _Nvfp4KvTestForCausalLM if nvfp4_kv else _Bf16TestForCausalLM
    holder = model_cls(ModelConfig(pretrained_config=cfg, mapping=Mapping(world_size=1)))
    holder.to("cuda")
    gen = torch.Generator(device="cuda").manual_seed(seed)
    with torch.no_grad():
        for name, param in holder.model.w.items():
            if name.endswith(("kv_scales", "inv_kv_scales")):
                param.fill_(1.0)
            elif name.endswith("router_bias"):
                # Space biases apart so 1-ULP rounding cannot flip top-k expert choice.
                param.copy_(
                    torch.arange(param.numel(), dtype=param.dtype, device=param.device) * 0.5
                )
            elif name.endswith("gdp_a_log"):
                param.fill_(-1.0)
            elif name.endswith("gdp_dt_bias"):
                param.zero_()
            elif name.endswith("norm") or name.endswith("norm_in"):
                param.fill_(1.0)
            elif name == "embed":
                param.copy_(
                    torch.randn(param.shape, device=param.device, generator=gen).to(param.dtype)
                )
            elif param.ndim == 1:
                param.copy_(
                    torch.linspace(-0.3, 0.3, param.numel(), dtype=param.dtype, device=param.device)
                )
            else:
                scale = 0.01 if name.endswith("router") else 0.05
                param.copy_(
                    (torch.randn(param.shape, device=param.device, generator=gen) * scale).to(
                        param.dtype
                    )
                )
    holder.cache_derived_state()
    return holder


def _make_step_metadata(
    cache: _MiniCacheManager,
    *,
    slots: list[int],
    seq_lens: list[int],
    past_lens: list[int],
    num_contexts: int,
    has_initial_states: list[bool],
    padded_num_tokens: int | None = None,
    kv_pages: list[list[int]] | None = None,
) -> SimpleNamespace:
    num_seqs = len(slots)
    num_tokens = sum(seq_lens)
    num_ctx_tokens = sum(seq_lens[:num_contexts])
    kv_lens = [past + length for past, length in zip(past_lens, seq_lens)]
    prompt_lens = [
        length if idx < num_contexts else kv_lens[idx] for idx, length in enumerate(seq_lens)
    ]
    seq_lens_cpu = torch.tensor(seq_lens, dtype=torch.int32)
    kv_lens_cpu = torch.tensor(kv_lens, dtype=torch.int32)
    prompt_lens_cpu = torch.tensor(prompt_lens, dtype=torch.int32)
    slots_cuda = torch.tensor(slots, dtype=torch.int32, device="cuda")
    offsets = torch.zeros(
        (1, max(num_seqs, 1), 2, cache.pages_per_seq), dtype=torch.int32, device="cuda"
    )
    if num_seqs:
        if kv_pages is None:
            assert cache.pages_per_seq == 1
            pages_t = slots_cuda.unsqueeze(1)
        else:
            pages_t = torch.tensor(kv_pages, dtype=torch.int32, device="cuda")
        offsets[0, :, 0, :] = pages_t * cache.slot_scale
        offsets[0, :, 1, :] = offsets[0, :, 0, :] + 1
    ctx_bounds = [0]
    for length in seq_lens[:num_contexts]:
        ctx_bounds.append(ctx_bounds[-1] + length)
    query_start_loc = torch.tensor(ctx_bounds, dtype=torch.int32, device="cuda")
    mamba_md = SimpleNamespace(
        state_indices=slots_cuda,
        has_initial_states=torch.tensor(has_initial_states, dtype=torch.bool, device="cuda"),
        query_start_loc=query_start_loc,
        query_start_loc_long=query_start_loc.long(),
    )
    max_seq_len = cache.page_size * cache.pages_per_seq
    total_kv_lens = torch.tensor(
        [sum(kv_lens[:num_contexts]), sum(kv_lens[num_contexts:])], dtype=torch.int32
    )
    return SimpleNamespace(
        kv_cache_manager=cache,
        num_tokens=num_tokens,
        padded_num_tokens=padded_num_tokens,
        num_contexts=num_contexts,
        num_ctx_tokens=num_ctx_tokens,
        num_seqs=num_seqs,
        seq_lens=seq_lens_cpu,
        seq_lens_cuda=seq_lens_cpu.cuda(),
        kv_lens_runtime=kv_lens_cpu,
        kv_lens_cuda_runtime=kv_lens_cpu.cuda(),
        host_total_kv_lens=total_kv_lens,
        prompt_lens_cpu_runtime=prompt_lens_cpu,
        prompt_lens_cuda_runtime=prompt_lens_cpu.cuda(),
        host_request_types_runtime=torch.tensor(
            [0] * num_contexts + [1] * (num_seqs - num_contexts), dtype=torch.int32
        ),
        kv_cache_block_offsets=offsets,
        host_kv_cache_pool_pointers=cache.pool_pointers,
        host_kv_cache_pool_mapping=torch.tensor([[0, 0]], dtype=torch.int32),
        effective_workspace=cache.workspace,
        tokens_per_block=cache.page_size,
        max_num_requests=4,
        max_num_sequences=4,
        max_context_length=max_seq_len,
        max_seq_len=max_seq_len,
        trtllm_gen_jit_warmup=False,
        use_paged_context_fmha=True,
        effective_beam_width=1,
        cache_indirection=None,
        block_ids_per_seq=None,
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
        max_total_draft_tokens=2,
        spec_bl_tree_first_sparse_mask_offset_kv=None,
        num_sparse_topk=None,
        flash_mla_tile_scheduler_metadata=None,
        flash_mla_num_splits=None,
        force_prepare_spec_dec_tree_mask=False,
        mamba_metadata=mamba_md,
    )


def _v_grouped_scale_entries(
    v_scales: torch.Tensor, page: int, positions: torch.Tensor
) -> torch.Tensor:
    """Gather NVFP4 V scale bytes at ``positions`` using the 4-token grouped layout."""
    heads, tpb, groups = v_scales.shape[1], v_scales.shape[2], v_scales.shape[3]
    flat = v_scales[page].reshape(heads, tpb * groups)
    base = (positions // 4) * (4 * groups) + (positions % 4)
    cols = base[:, None] + 4 * torch.arange(groups, device=v_scales.device)
    return flat[:, cols]


def _assert_caches_match(
    bcg: dict[str, torch.Tensor],
    eager: dict[str, torch.Tensor],
    base: dict[str, torch.Tensor],
    *,
    num_slots: int,
    slots: list[int],
    seq_lens: list[int],
    past_lens: list[int],
    num_contexts: int,
    verify_width: int = 1,
) -> None:
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention import (
        qsa_paged_sparse_gqa_nvfp4,
    )

    dequantize_tokens = qsa_paged_sparse_gqa_nvfp4._dequantize_tokens

    inactive = sorted(set(range(num_slots)) - set(slots))
    for slot in inactive:
        for key in ("conv", "temporal", "index_k", "kv_data", "kv_scales"):
            assert torch.equal(bcg[key][slot], base[key][slot])
            assert torch.equal(eager[key][slot], base[key][slot])

    torch.testing.assert_close(bcg["conv"], eager["conv"], rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(bcg["temporal"], eager["temporal"], rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(bcg["index_k"], eager["index_k"], rtol=2e-2, atol=2e-2)

    committed = slots[:num_contexts] if verify_width > 1 else slots
    for slot in committed:
        assert not torch.equal(bcg["conv"][slot], base["conv"][slot])
        assert not torch.equal(bcg["temporal"][slot], base["temporal"][slot])

    if verify_width > 1:
        for slot in slots[num_contexts:]:
            assert torch.equal(bcg["conv"][slot], base["conv"][slot])
            assert torch.equal(bcg["temporal"][slot], base["temporal"][slot])
        decodes = len(slots) - num_contexts
        torch.testing.assert_close(
            bcg["intermediate_conv_window"][:decodes],
            eager["intermediate_conv_window"][:decodes],
            rtol=2e-2,
            atol=2e-2,
        )
        torch.testing.assert_close(
            bcg["intermediate_ssm"][:decodes],
            eager["intermediate_ssm"][:decodes],
            rtol=1e-2,
            atol=1e-2,
        )
        assert not torch.equal(
            bcg["intermediate_conv_window"][:decodes], base["intermediate_conv_window"][:decodes]
        )
        assert not torch.equal(
            bcg["intermediate_ssm"][:decodes], base["intermediate_ssm"][:decodes]
        )

    page_size = base["kv_data"].shape[3]
    written_pages: list[int] = []
    written_pos: list[int] = []
    for slot, past, length in zip(slots, past_lens, seq_lens):
        end = past + length
        assert not torch.equal(bcg["index_k"][slot, past:end], base["index_k"][slot, past:end])
        assert not torch.equal(
            bcg["kv_data"][slot, :, :, past:end], base["kv_data"][slot, :, :, past:end]
        )
        if past > 0:
            assert torch.equal(bcg["index_k"][slot, :past], base["index_k"][slot, :past])
            assert torch.equal(
                bcg["kv_data"][slot, :, :, :past], base["kv_data"][slot, :, :, :past]
            )
        assert torch.equal(bcg["index_k"][slot, end:], base["index_k"][slot, end:])
        assert torch.equal(bcg["kv_data"][slot, :, :, end:], base["kv_data"][slot, :, :, end:])
        unwritten = list(range(0, past)) + list(range(end, page_size))
        if unwritten:
            unwritten_t = torch.tensor(unwritten, dtype=torch.long, device=base["kv_scales"].device)
            for snap in (bcg, eager):
                # K scales are token-major [pages, heads, tpb, groups].
                assert torch.equal(
                    snap["kv_scales"][slot, 0, :, unwritten_t, :],
                    base["kv_scales"][slot, 0, :, unwritten_t, :],
                )
                # V scales use 4-token grouped columns [tpb/4, groups, 4].
                assert torch.equal(
                    _v_grouped_scale_entries(snap["kv_scales"][:, 1], slot, unwritten_t),
                    _v_grouped_scale_entries(base["kv_scales"][:, 1], slot, unwritten_t),
                )
        written_pages.extend([slot] * length)
        written_pos.extend(range(past, end))

    pages_t = torch.tensor(written_pages, dtype=torch.long, device="cuda")
    pos_t = torch.tensor(written_pos, dtype=torch.long, device="cuda")
    for role, grouped in ((0, False), (1, True)):
        bcg_vals = dequantize_tokens(
            bcg["kv_data"][:, role], bcg["kv_scales"][:, role], pages_t, pos_t, 1.0, grouped=grouped
        )
        eager_vals = dequantize_tokens(
            eager["kv_data"][:, role],
            eager["kv_scales"][:, role],
            pages_t,
            pos_t,
            1.0,
            grouped=grouped,
        )
        rms_err = (bcg_vals - eager_vals).pow(2).mean().sqrt().item()
        rms_ref = eager_vals.pow(2).mean().sqrt().item()
        assert rms_err <= 5e-2 * rms_ref + 2e-2


def _assert_bf16_caches_match(
    bcg: dict[str, torch.Tensor],
    eager: dict[str, torch.Tensor],
    base: dict[str, torch.Tensor],
    *,
    num_slots: int,
    num_kv_pages: int,
    page_size: int,
    slots: list[int],
    kv_pages: list[list[int]],
    seq_lens: list[int],
    past_lens: list[int],
) -> None:
    for slot in sorted(set(range(num_slots)) - set(slots)):
        for key in ("conv", "temporal"):
            assert torch.equal(bcg[key][slot], base[key][slot])
            assert torch.equal(eager[key][slot], base[key][slot])

    active_pages = {p for pages in kv_pages for p in pages}
    for page in sorted(set(range(num_kv_pages)) - active_pages):
        for key in ("index_k", "kv_bf16"):
            assert torch.equal(bcg[key][page], base[key][page])
            assert torch.equal(eager[key][page], base[key][page])

    torch.testing.assert_close(bcg["conv"], eager["conv"], rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(bcg["temporal"], eager["temporal"], rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(bcg["index_k"], eager["index_k"], rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(bcg["kv_bf16"], eager["kv_bf16"], rtol=2e-2, atol=2e-2)

    for slot in slots:
        assert not torch.equal(bcg["conv"][slot], base["conv"][slot])
        assert not torch.equal(bcg["temporal"][slot], base["temporal"][slot])

    for pages, past, length in zip(kv_pages, past_lens, seq_lens):
        written_by_page: dict[int, set[int]] = {p: set() for p in pages}
        for pos in range(past, past + length):
            page = pages[pos // page_size]
            written_by_page[page].add(pos % page_size)
        for page_ord, page in enumerate(pages):
            written = written_by_page[page]
            if written:
                idx = torch.tensor(sorted(written), dtype=torch.long, device=base["kv_bf16"].device)
                assert not torch.equal(bcg["index_k"][page, idx], base["index_k"][page, idx])
                assert not torch.equal(
                    bcg["kv_bf16"][page, :, :, idx], base["kv_bf16"][page, :, :, idx]
                )
            unwritten = sorted(set(range(page_size)) - written)
            if unwritten:
                idx = torch.tensor(unwritten, dtype=torch.long, device=base["kv_bf16"].device)
                for snap in (bcg, eager):
                    assert torch.equal(snap["index_k"][page, idx], base["index_k"][page, idx])
                page_start = page_ord * page_size
                prefix_unwritten = [u for u in unwritten if page_start + u < past]
                if prefix_unwritten:
                    pidx = torch.tensor(
                        prefix_unwritten, dtype=torch.long, device=base["kv_bf16"].device
                    )
                    for snap in (bcg, eager):
                        assert torch.equal(
                            snap["kv_bf16"][page, :, :, pidx], base["kv_bf16"][page, :, :, pidx]
                        )
                tail_unwritten = [u for u in unwritten if page_start + u >= past + length]
                if tail_unwritten:
                    tidx = torch.tensor(
                        tail_unwritten, dtype=torch.long, device=base["kv_bf16"].device
                    )
                    assert torch.equal(
                        bcg["kv_bf16"][page, :, :, tidx], eager["kv_bf16"][page, :, :, tidx]
                    )


def _assert_bitwise(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Assert the same shape, dtype and bits. Unlike torch.equal, -0.0 differs from +0.0."""
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    bits = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[actual.element_size()]
    assert torch.equal(actual.contiguous().view(bits), expected.contiguous().view(bits))


class _ExpertCalls:
    """Copy the inputs and the output of each MoE layer's expert op into fixed buffers.

    Wrap the ops, then run the warmup and the capture. The first call allocates the buffers, and
    the copies of a captured call run again at each replay. The rows of each activation call in
    the last call of each layer are recorded too. A replay runs the activations of the capture.
    """

    def __init__(self, core: ShortcutDecoder, monkeypatch: pytest.MonkeyPatch) -> None:
        self.layers = [p for p in core._layers if "expert_op" in p]
        self.ops = [p["expert_op"] for p in self.layers]
        self.seen: dict[int, tuple[torch.Tensor, ...]] = {}
        self.activations: dict[int, list[int]] = {}
        self._active: int | None = None
        activate = moe_mod.clamped_relu2

        def record_activation(
            x: torch.Tensor, clamp: float, row_scale: torch.Tensor | None = None
        ) -> torch.Tensor:
            if self._active is not None:
                self.activations[self._active].append(x.shape[0])
            return activate(x, clamp, row_scale)

        monkeypatch.setattr(moe_mod, "clamped_relu2", record_activation)
        for index, p in enumerate(self.layers):
            p["expert_op"] = partial(self._record, index)

    def _record(self, index: int, *args: Any, **kwargs: Any) -> torch.Tensor:
        latent, ids, weights = args[:3]
        self.activations[index] = []
        self._active = index
        try:
            out = self.ops[index](*args, **kwargs)
        finally:
            self._active = None
        if index not in self.seen:
            self.seen[index] = tuple(t.clone() for t in (latent, ids, weights, out))
        else:
            for buf, t in zip(self.seen[index], (latent, ids, weights, out)):
                buf.copy_(t)
        return out

    def restore(self) -> None:
        """Bind the ops again. A captured graph keeps the copies."""
        for p, op in zip(self.layers, self.ops):
            p["expert_op"] = op


def _capture_bucket(
    holder: ShortcutForCausalLM,
    cache: _MiniCacheManager,
    base_snapshot: dict[str, torch.Tensor],
    cap_md: SimpleNamespace,
    static_input_ids: torch.Tensor,
    stream: torch.cuda.Stream,
) -> tuple[Any, torch.Tensor]:
    from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import (
        BreakableCUDAGraph,
        BreakableCUDAGraphCapture,
        enable_breakable_cuda_graph,
    )

    core = holder.model
    graph = BreakableCUDAGraph()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.inference_mode(), enable_breakable_cuda_graph():
        with torch.cuda.stream(stream):
            try:
                for _ in range(2):
                    cache.restore(base_snapshot)
                    holder._prepare_bcg_step(cap_md)
                    core(attn_metadata=cap_md, input_ids=static_input_ids)
                cache.restore(base_snapshot)
                holder._prepare_bcg_step(cap_md)
                with BreakableCUDAGraphCapture(
                    graph, pool=torch.cuda.graph_pool_handle(), stream=stream
                ):
                    captured_out = core(attn_metadata=cap_md, input_ids=static_input_ids)
            finally:
                core._bcg_state = None
    torch.cuda.current_stream().wait_stream(stream)
    return graph, captured_out


#: Expert rows per activation block of the SM90 decoder in the replay test. A bucket of 8 tokens
#: routes 8 x 2 slots + 1 spare row. Some blocks of 5 rows then hold the rows of two experts.
_BCG_ACT_ROWS = 5


def _publish_padding(mask: torch.Tensor, live: int) -> None:
    """Mark the rows after ``live`` as graph padding in place, as the runner does for a BCG step."""
    mask[:live].fill_(False)
    mask[live:].fill_(True)


@pytest.mark.parametrize(
    "sm90",
    [
        pytest.param(
            False,
            id="sm10x",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available()
                or not archs.sm10x_served(torch.cuda.get_device_capability()),
                reason=f"requires {archs.sm10x_names()}",
            ),
        ),
        pytest.param(
            True,
            id="sm90",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available() or torch.cuda.get_device_capability() != archs.SM_90,
                reason="the SM90 decoder bounds the BF16 expert activation on SM90",
            ),
        ),
    ],
)
def test_breakable_prefill_graph_capture_and_replay_matches_eager(
    monkeypatch: pytest.MonkeyPatch, sm90: bool
) -> None:
    """Capture one bucket on a 2-layer GDP+attention decoder and verify live replays vs eager.

    On SM90 the capture and each replay use the runner's padding mask, and the decoder computes
    the expert activation in blocks of `_BCG_ACT_ROWS` rows. Each SM90 replay changes the tokens
    and the routing. Its experts are bitwise equal to the unbounded experts on the same inputs."""
    from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import enable_breakable_cuda_graph

    monkeypatch.delenv("FORCE_DETERMINISTIC", raising=False)
    if sm90:
        # The SM90 decoder binds the bound when it builds its layer views.
        monkeypatch.setattr(decoder_mod, "_ACT_ROWS", _BCG_ACT_ROWS)

    holder = _build_tiny_decoder(seed=17, sm90=sm90)
    core = holder.model
    cache = _MiniCacheManager(core, num_slots=6, page_size=32, max_batch=4, verify_width=2)
    base_snapshot = cache.snapshot()

    bucket_tokens = 8
    static_input_ids = torch.tensor([1, 2, 3, 4, 5, 60, 61, 62], dtype=torch.int32, device="cuda")
    cap_md = _make_step_metadata(
        cache,
        slots=[0, 1],
        seq_lens=[3, 2],
        past_lens=[0, 4],
        num_contexts=2,
        has_initial_states=[False, True],
        padded_num_tokens=bucket_tokens,
    )

    stream = torch.cuda.Stream()
    # The runner publishes one padding mask for the BCG steps of a bucket. It updates the mask in
    # place for each step. The SM10x case runs without it.
    padding = torch.zeros(bucket_tokens, dtype=torch.bool, device="cuda")

    def step_attrs() -> Any:
        if sm90:
            return model_extra_attrs({"moe_graph_padding": padding})
        return contextlib.nullcontext()

    experts = _ExpertCalls(core, monkeypatch) if sm90 else None
    _publish_padding(padding, cap_md.num_tokens)
    try:
        with step_attrs():
            graph, captured_out = _capture_bucket(
                holder, cache, base_snapshot, cap_md, static_input_ids, stream
            )
    finally:
        if experts is not None:
            experts.restore()
    try:
        if experts is not None:
            assert len(experts.layers) == 2
            for rows in experts.activations.values():
                # MV2-EXCEPTION(unit-test): act_rows bounds the activation temporaries; the rows
                # of each activation call are that bound.
                assert len(rows) > 1 and max(rows) <= _BCG_ACT_ROWS
                assert sum(rows) == bucket_tokens * core.topk + 1
            # The warmup of the capture left the routing of the captured step in the buffers.
            captured_ids = [experts.seen[i][1].clone() for i in range(len(experts.layers))]
            # The router bias selects the experts of this decoder. Each replay rolls it, so every
            # token takes other experts than in the captured step.
            router_biases = [p["router_bias"] for p in experts.layers]
            base_biases = [bias.clone() for bias in router_biases]
        assert graph.num_breaks == 2
        assert graph.num_segments == 3

        replays = [
            # Shorter padded tail: single fresh context request with new tokens.
            dict(
                live_ids=[11, 22, 33],
                pad_ids=[55, 56, 57, 58, 59],
                slots=[2],
                seq_lens=[3],
                past_lens=[0],
                num_contexts=1,
                has_initial_states=[False],
            ),
            # Full bucket: mixed context + three decode requests with no padded tail.
            dict(
                live_ids=[7, 8, 9, 10, 12, 13, 14, 15],
                pad_ids=[],
                slots=[3, 0, 4, 5],
                seq_lens=[5, 1, 1, 1],
                past_lens=[0, 6, 2, 7],
                num_contexts=1,
                has_initial_states=[False],
            ),
            # Padded mixed step: resumed context + two decode requests with fresh tail tokens.
            dict(
                live_ids=[30, 31, 32, 33, 34],
                pad_ids=[1, 2, 3],
                slots=[4, 1, 5],
                seq_lens=[3, 1, 1],
                past_lens=[5, 3, 8],
                num_contexts=1,
                has_initial_states=[True],
            ),
        ]
        full_bucket_crossed = False

        for replay, case in enumerate(replays):
            live = len(case["live_ids"])
            md = _make_step_metadata(
                cache,
                slots=case["slots"],
                seq_lens=case["seq_lens"],
                past_lens=case["past_lens"],
                num_contexts=case["num_contexts"],
                has_initial_states=case["has_initial_states"],
                padded_num_tokens=bucket_tokens,
            )
            padded = torch.tensor(
                case["live_ids"] + case["pad_ids"], dtype=torch.int32, device="cuda"
            )
            live_ids = padded[:live].contiguous()
            if experts is not None:
                with torch.inference_mode():
                    for bias, base in zip(router_biases, base_biases):
                        bias.copy_(base.roll(3 * (replay + 1)))
            _publish_padding(padding, live)

            cache.restore(base_snapshot)
            static_input_ids.copy_(padded)
            stream.wait_stream(torch.cuda.current_stream())
            with (
                torch.inference_mode(),
                enable_breakable_cuda_graph(),
                torch.cuda.stream(stream),
                step_attrs(),
            ):
                try:
                    holder._prepare_bcg_step(md)
                    graph.replay()
                finally:
                    core._bcg_state = None
            torch.cuda.current_stream().wait_stream(stream)
            bcg_out = captured_out[:live].clone()
            bcg_caches = cache.snapshot()
            if experts is not None:
                for index, p in enumerate(experts.layers):
                    latent, ids, weights, routed = experts.seen[index]
                    # The live rows of both steps route to other experts.
                    common = min(live, cap_md.num_tokens)
                    assert not torch.equal(ids[:common], captured_ids[index][:common])
                    # The mask drops the padding rows from the routing.
                    assert int((ids >= 0).sum()) == live * core.topk
                    assert bool((ids[live:] == -1).all())
                    with torch.inference_mode():
                        unbounded = grouped_experts(
                            latent,
                            ids,
                            weights,
                            p["experts_up"],
                            p["experts_down"],
                            core.moe_ep_rank,
                            core.clamp,
                        )
                    _assert_bitwise(routed, unbounded)
                if live == bucket_tokens:
                    # The live rows of the full bucket cross several block boundaries.
                    full_bucket_crossed = live * core.topk > 2 * _BCG_ACT_ROWS

            cache.restore(base_snapshot)
            with torch.inference_mode():
                eager_out = core(attn_metadata=md, input_ids=live_ids).clone()
            eager_caches = cache.snapshot()

            torch.testing.assert_close(bcg_out, eager_out, rtol=3e-2, atol=3e-2)
            _assert_caches_match(
                bcg_caches,
                eager_caches,
                base_snapshot,
                num_slots=cache.num_slots,
                slots=case["slots"],
                seq_lens=case["seq_lens"],
                past_lens=case["past_lens"],
                num_contexts=case["num_contexts"],
            )
        assert full_bucket_crossed or experts is None

        # Idle rank (live == 0) must leave every cache buffer untouched.
        md0 = _make_step_metadata(
            cache,
            slots=[],
            seq_lens=[],
            past_lens=[],
            num_contexts=0,
            has_initial_states=[],
            padded_num_tokens=bucket_tokens,
        )
        _publish_padding(padding, 0)
        cache.restore(base_snapshot)
        stream.wait_stream(torch.cuda.current_stream())
        with (
            torch.inference_mode(),
            enable_breakable_cuda_graph(),
            torch.cuda.stream(stream),
            step_attrs(),
        ):
            try:
                holder._prepare_bcg_step(md0)
                graph.replay()
            finally:
                core._bcg_state = None
        torch.cuda.current_stream().wait_stream(stream)
        idle_caches = cache.snapshot()
        for key in base_snapshot:
            assert torch.equal(idle_caches[key], base_snapshot[key])
        if experts is not None:
            for index in range(len(experts.layers)):
                assert bool((experts.seen[index][1] == -1).all())
    finally:
        stream.synchronize()
        graph.reset()


@pytest.mark.skipif(
    not torch.cuda.is_available() or not archs.sm10x_served(torch.cuda.get_device_capability()),
    reason=f"requires {archs.sm10x_names()}",
)
def test_bf16_sparse_attention_breakable_graph_replay_matches_eager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify BF16 sparse thop_attention break replays multiple live lengths against eager."""
    from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import enable_breakable_cuda_graph

    monkeypatch.delenv("FORCE_DETERMINISTIC", raising=False)

    holder = _build_tiny_decoder(seed=23, nvfp4_kv=False, head_dim=128, index_topk=16)
    core = holder.model
    cache = _MiniCacheManager(
        core,
        num_slots=6,
        num_kv_pages=12,
        page_size=32,
        pages_per_seq=2,
        max_batch=4,
        verify_width=2,
        nvfp4_kv=False,
        seed=43,
    )
    base_snapshot = cache.snapshot()

    bucket_tokens = 8
    static_input_ids = torch.tensor([1, 2, 3, 4, 5, 60, 61, 62], dtype=torch.int32, device="cuda")
    # Cached prefixes exceed index_topk=16 so plan.sparse is True on capture and every replay.
    cap_md = _make_step_metadata(
        cache,
        slots=[0, 1],
        kv_pages=[[0, 1], [2, 3]],
        seq_lens=[3, 2],
        past_lens=[20, 24],
        num_contexts=2,
        has_initial_states=[True, True],
        padded_num_tokens=bucket_tokens,
    )

    stream = torch.cuda.Stream()
    graph, captured_out = _capture_bucket(
        holder, cache, base_snapshot, cap_md, static_input_ids, stream
    )
    try:
        assert graph.num_breaks == 2
        assert graph.num_segments == 3

        replays = [
            # Shorter padded context crossing page boundary with past > index_topk.
            dict(
                live_ids=[11, 22, 33],
                pad_ids=[55, 56, 57, 58, 59],
                slots=[2],
                kv_pages=[[4, 5]],
                seq_lens=[3],
                past_lens=[34],
                num_contexts=1,
                has_initial_states=[True],
            ),
            # Full bucket: mixed sparse context + three sparse decode requests.
            dict(
                live_ids=[7, 8, 9, 10, 12, 13, 14, 15],
                pad_ids=[],
                slots=[3, 0, 4, 5],
                kv_pages=[[6, 7], [0, 1], [8, 9], [10, 11]],
                seq_lens=[5, 1, 1, 1],
                past_lens=[30, 22, 36, 40],
                num_contexts=1,
                has_initial_states=[True],
            ),
            # Padded mixed step with different live length.
            dict(
                live_ids=[30, 31, 32, 33, 34],
                pad_ids=[1, 2, 3],
                slots=[4, 1, 5],
                kv_pages=[[8, 9], [2, 3], [10, 11]],
                seq_lens=[3, 1, 1],
                past_lens=[26, 33, 21],
                num_contexts=1,
                has_initial_states=[True],
            ),
        ]

        for case in replays:
            live = len(case["live_ids"])
            md = _make_step_metadata(
                cache,
                slots=case["slots"],
                kv_pages=case["kv_pages"],
                seq_lens=case["seq_lens"],
                past_lens=case["past_lens"],
                num_contexts=case["num_contexts"],
                has_initial_states=case["has_initial_states"],
                padded_num_tokens=bucket_tokens,
            )
            padded = torch.tensor(
                case["live_ids"] + case["pad_ids"], dtype=torch.int32, device="cuda"
            )
            live_ids = padded[:live].contiguous()

            cache.restore(base_snapshot)
            static_input_ids.copy_(padded)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.inference_mode(), enable_breakable_cuda_graph(), torch.cuda.stream(stream):
                try:
                    holder._prepare_bcg_step(md)
                    assert core._bcg_state is not None and core._bcg_state.plan is not None
                    assert core._bcg_state.plan.sparse is True
                    graph.replay()
                finally:
                    core._bcg_state = None
            torch.cuda.current_stream().wait_stream(stream)
            bcg_out = captured_out[:live].clone()
            bcg_caches = cache.snapshot()

            cache.restore(base_snapshot)
            with torch.inference_mode():
                eager_out = core(attn_metadata=md, input_ids=live_ids).clone()
            eager_caches = cache.snapshot()

            torch.testing.assert_close(bcg_out, eager_out, rtol=3e-2, atol=3e-2)
            _assert_bf16_caches_match(
                bcg_caches,
                eager_caches,
                base_snapshot,
                num_slots=cache.num_slots,
                num_kv_pages=cache.num_kv_pages,
                page_size=cache.page_size,
                slots=case["slots"],
                kv_pages=case["kv_pages"],
                seq_lens=case["seq_lens"],
                past_lens=case["past_lens"],
            )
    finally:
        stream.synchronize()
        graph.reset()


@pytest.mark.skipif(
    not torch.cuda.is_available() or not archs.sm10x_served(torch.cuda.get_device_capability()),
    reason=f"requires {archs.sm10x_names()}",
)
def test_mixed_nvfp4_kv_mtp_breakable_graph_matches_eager_within_bf16_tolerance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify mixed NVFP4 KV + MTP BCG replay matches eager within BF16 tolerance."""
    from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import enable_breakable_cuda_graph

    monkeypatch.delenv("FORCE_DETERMINISTIC", raising=False)

    candidate_calls = 0
    real_apply_candidate_rows = decoder_mod._apply_candidate_rows

    def _spy_candidate_rows(*args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal candidate_calls
        candidate_calls += 1
        return real_apply_candidate_rows(*args, **kwargs)

    monkeypatch.setattr(decoder_mod, "_apply_candidate_rows", _spy_candidate_rows)

    holder = _build_tiny_decoder(seed=29)
    core = holder.model
    cache = _MiniCacheManager(core, num_slots=6, page_size=32, max_batch=4, verify_width=2)
    base_snapshot = cache.snapshot()

    bucket_tokens = 8
    # Capture with num_ctx=2 + two MTP verify requests of width 2 (live=6, padded tail=2).
    static_input_ids = torch.tensor([2, 4, 6, 8, 10, 12, 61, 62], dtype=torch.int32, device="cuda")
    cap_md = _make_step_metadata(
        cache,
        slots=[0, 1, 2],
        seq_lens=[2, 2, 2],
        past_lens=[0, 4, 6],
        num_contexts=1,
        has_initial_states=[False],
        padded_num_tokens=bucket_tokens,
    )

    stream = torch.cuda.Stream()
    graph, captured_out = _capture_bucket(
        holder, cache, base_snapshot, cap_md, static_input_ids, stream
    )
    try:
        assert graph.num_breaks == 2
        assert graph.num_segments == 3
        assert candidate_calls == 0

        # Replay with a different dynamic num_ctx=3 + two MTP verify requests (live=7, tail=1).
        live_ids = [5, 11, 17, 23, 29, 35, 41]
        padded = torch.tensor(live_ids + [63], dtype=torch.int32, device="cuda")
        replay_md = _make_step_metadata(
            cache,
            slots=[3, 4, 5],
            seq_lens=[3, 2, 2],
            past_lens=[0, 5, 8],
            num_contexts=1,
            has_initial_states=[False],
            padded_num_tokens=bucket_tokens,
        )

        cache.restore(base_snapshot)
        static_input_ids.copy_(padded)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.inference_mode(), enable_breakable_cuda_graph(), torch.cuda.stream(stream):
            try:
                holder._prepare_bcg_step(replay_md)
                graph.replay()
            finally:
                core._bcg_state = None
        torch.cuda.current_stream().wait_stream(stream)
        assert candidate_calls == 0
        bcg_out = captured_out[: len(live_ids)].clone()
        bcg_caches = cache.snapshot()

        # Non-BI eager skips _apply_candidate_rows so wide_residual_reads stays active.
        cache.restore(base_snapshot)
        with torch.inference_mode():
            eager_out = core(attn_metadata=replay_md, input_ids=padded[: len(live_ids)]).clone()
        eager_caches = cache.snapshot()
        assert candidate_calls == 0

        # Context rows and MTP candidate rows both stay within BF16 rounding tolerance.
        torch.testing.assert_close(bcg_out[:3], eager_out[:3], rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(bcg_out[3:], eager_out[3:], rtol=3e-2, atol=3e-2)
        _assert_caches_match(
            bcg_caches,
            eager_caches,
            base_snapshot,
            num_slots=cache.num_slots,
            slots=[3, 4, 5],
            seq_lens=[3, 2, 2],
            past_lens=[0, 5, 8],
            num_contexts=1,
            verify_width=2,
        )

        # BI eager invokes _apply_candidate_rows on the NVFP4 KV + MTP mixed step.
        cache.restore(base_snapshot)
        core.batch_invariant = True
        try:
            with torch.inference_mode():
                core(attn_metadata=replay_md, input_ids=padded[: len(live_ids)])
        finally:
            core.batch_invariant = False
        assert candidate_calls > 0
    finally:
        stream.synchronize()
        graph.reset()


@pytest.mark.skipif(
    not torch.cuda.is_available() or not archs.served(torch.cuda.get_device_capability()),
    reason=f"requires {archs.served_names()}",
)
def test_moe_graph_padding_persistent_mask_updates_across_replays() -> None:
    """Verify in-place moe_graph_padding updates reach expert dispatch across CUDA graph replays."""
    holder = _build_tiny_decoder(seed=37)
    core = holder.model
    eager_layer = dict(core._layers[0])
    layer = dict(core._layers[0])
    real_expert_op = eager_layer["expert_op"]

    bucket = 8
    hidden = core.hidden
    latent = core.latent
    gen = torch.Generator(device="cuda").manual_seed(41)
    static_routed = (torch.randn((bucket, hidden), device="cuda", generator=gen) * 0.5).to(
        torch.bfloat16
    )
    static_shared = (torch.randn((bucket, hidden), device="cuda", generator=gen) * 0.5).to(
        torch.bfloat16
    )
    pad_mask = torch.zeros((bucket,), dtype=torch.bool, device="cuda")
    pad_mask[5:] = True
    captured_ids = torch.empty((bucket, core.topk), dtype=torch.int32, device="cuda")
    captured_mixed = torch.empty((bucket, latent), dtype=torch.float32, device="cuda")

    def _spy_expert_op(
        lat: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        up: Any,
        down: Any,
        ep_rank: int,
        clamp: float,
    ) -> torch.Tensor:
        captured_ids.copy_(ids)
        mixed = real_expert_op(lat, ids, weights, up, down, ep_rank, clamp)
        captured_mixed.copy_(mixed.float())
        return mixed

    layer["expert_op"] = _spy_expert_op
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.inference_mode(), torch.cuda.stream(stream):
        with model_extra_attrs({"moe_graph_padding": pad_mask}):
            for _ in range(2):
                core.moe(layer, static_routed, static_shared, None, lambda t: t)
            with torch.cuda.graph(graph, stream=stream):
                captured_out = core.moe(layer, static_routed, static_shared, None, lambda t: t)
    torch.cuda.current_stream().wait_stream(stream)
    try:
        for live in (3, 6, 0):
            pad_mask.fill_(True)
            if live > 0:
                pad_mask[:live].fill_(False)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.inference_mode(), torch.cuda.stream(stream):
                graph.replay()
            torch.cuda.current_stream().wait_stream(stream)

            if live > 0:
                assert bool((captured_ids[:live] >= 0).all())
                with torch.inference_mode():
                    eager_out = core.moe(
                        eager_layer, static_routed[:live], static_shared[:live], None, lambda t: t
                    )
                torch.testing.assert_close(captured_out[:live], eager_out, rtol=2e-2, atol=2e-2)
            if live < bucket:
                assert bool((captured_ids[live:] == -1).all())
                assert bool((captured_mixed[live:] == 0).all())
    finally:
        stream.synchronize()
        graph.reset()
