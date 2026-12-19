# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for breakable prefill CUDA graph support on ShortcutForCausalLM."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

import tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder as decoder_mod
from tensorrt_llm._torch.configs.nemotron_shortcut import NemotronShortcutTextConfig
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._features import AdvancedFeature
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import archs
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import (
    ShortcutDecoder,
    ShortcutForCausalLM,
    _use_breakable_prefill,
)
from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend, TorchLlmArgs


@pytest.mark.cpu_only
def test_breakable_prefill_env_evaluated_dynamically(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TLLM_SHORTCUT_BREAKABLE_PREFILL", raising=False)
    monkeypatch.delenv("FORCE_DETERMINISTIC", raising=False)
    assert _use_breakable_prefill() is True

    monkeypatch.setenv("TLLM_SHORTCUT_BREAKABLE_PREFILL", "0")
    assert _use_breakable_prefill() is False

    monkeypatch.setenv("TLLM_SHORTCUT_BREAKABLE_PREFILL", "1")
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    assert _use_breakable_prefill() is False


@pytest.mark.cpu_only
def test_prefill_and_decode_target_feature_support(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TLLM_SHORTCUT_BREAKABLE_PREFILL", raising=False)
    monkeypatch.delenv("FORCE_DETERMINISTIC", raising=False)
    config = ModelConfig(pretrained_config=NemotronShortcutTextConfig())
    args = TorchLlmArgs(
        model="/tmp/dummy_model",
        prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE,
    )
    refusals, warnings = AdvancedFeature.partition_gaps(ShortcutForCausalLM, config, args)
    assert refusals == []
    assert warnings == []


@pytest.mark.cpu_only
def test_replay_hook_and_break_tail_zeroing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify replay hook refreshes metadata across live==0 / live>0 and breaks zero padded rows."""
    bind_calls: list[object] = []
    attn_step_calls: list[tuple[int, bool]] = []

    monkeypatch.setattr(
        decoder_mod,
        "attention_step_args",
        lambda md, n_rows, decode: attn_step_calls.append((n_rows, decode)) or {"n_rows": n_rows},
    )
    monkeypatch.setattr(decoder_mod, "prepare_gdp_step", lambda md, n_rows: ("gdp", n_rows))
    monkeypatch.setattr(
        decoder_mod,
        "gdp_mixer",
        lambda core, p, x, md, layer_idx, step, projection=None, out_buf=None: torch.full(
            (x.shape[0], 4), float(layer_idx + 1)
        ),
    )

    core = ShortcutDecoder.__new__(ShortcutDecoder)
    core._init_bcg_state()
    core._kv_layer = {}
    core._bind_cache_layout = lambda md: bind_calls.append(md) or core._kv_layer.update({0: "kv0"})
    core.index = None
    core.has_gdp = True
    core._layers = [{"id": 0}]
    core.tp_reduce = lambda t: t
    core._attend = lambda kv, p, qkv, iq, step, md, plan, layer_idx: (
        torch.full((qkv.shape[0], 6), 3.0),
        None,
    )

    holder = ShortcutForCausalLM.__new__(ShortcutForCausalLM)
    holder.__dict__["model"] = core

    # 1. Idle rank (live == 0): skips _bind_cache_layout and zeroes entire output buffers.
    md0 = SimpleNamespace(num_tokens=0, num_contexts=0)
    holder.prepare_breakable_cuda_graph_replay({"attn_metadata": md0})
    assert bind_calls == []
    assert core._bcg_live == 0
    assert core._bcg_step is None and core._bcg_gdp_step is None
    assert core._bcg_prepped is False
    g_buf = torch.ones((8, 4))
    a_buf = torch.ones((8, 6))
    core._bcg_gdp_break(0, torch.zeros((8, 4)), g_buf)
    core._bcg_attn_break(0, torch.zeros((8, 6)), torch.zeros((8, 6)), a_buf)
    assert torch.equal(g_buf, torch.zeros((8, 4)))
    assert torch.equal(a_buf, torch.zeros((8, 6)))

    # 2. A consecutive direct replay call refreshes metadata without manual flag resets.
    md1 = SimpleNamespace(num_tokens=3, num_contexts=1)
    holder.prepare_breakable_cuda_graph_replay({"attn_metadata": md1})
    assert len(bind_calls) == 1
    assert core._bcg_live == 3
    assert core._bcg_step == {"n_rows": 3}
    assert core._bcg_gdp_step == ("gdp", 3)
    assert core._bcg_prepped is False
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
def test_mtp_forward_slices_padded_tokens_and_resets_bcg_prepped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify MTP forward slices padded tensors and always clears _bcg_prepped."""
    captured: dict[str, object] = {}

    class _DummyEplb:
        def forward_scope(self):
            import contextlib

            return contextlib.nullcontext()

    class _DummyCore:
        def __init__(self) -> None:
            self.eplb = _DummyEplb()
            self._kv_layer = {0: "kv0"}
            self.index = None
            self.has_gdp = False
            self._bcg_prepped = False

        def __call__(self, *, attn_metadata, input_ids, position_ids, inputs_embeds, lora_params):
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
    assert core._bcg_prepped is False
    assert core._bcg_md is None
    assert core._bcg_step is None
    assert core._bcg_plan is None
    assert core._bcg_gdp_step is None
    expected_hidden = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    assert torch.equal(captured["hidden_states"], expected_hidden)
    assert torch.equal(captured["input_ids"], torch.tensor([0, 1, 2], dtype=torch.int32))
    assert torch.equal(captured["position_ids"], torch.tensor([[0, 1, 2]], dtype=torch.int32))
    assert torch.equal(captured["logits"], expected_hidden[[0, 2]])
    assert ShortcutDecoder.supports_prefill_cuda_graph is True


class _Nvfp4KvTestDecoder(ShortcutDecoder):
    nvfp4_kv = True

    def _declare_attention(self, w, prefix, P) -> None:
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


class _MiniCacheManager:
    """Minimal CUDA hybrid cache holding GDP state, index keys, and NVFP4 KV pages."""

    def __init__(
        self,
        core: ShortcutDecoder,
        *,
        num_slots: int = 6,
        page_size: int = 32,
        max_batch: int = 4,
        verify_width: int = 2,
        seed: int = 31,
    ) -> None:
        self.num_slots = num_slots
        self.page_size = page_size
        self.slot_scale = 2
        self.layer_offsets = {1: 0}
        self.index_scales = [self.slot_scale]
        self.mixed_precision_max_seq_len = page_size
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
            torch.randn(num_slots, page_size, 1, core.index_dim, device="cuda", generator=gen)
            * 0.25
        ).bfloat16()
        self.kv_data = torch.randint(
            0,
            256,
            (num_slots, 2, 1, page_size, core.head_dim // 2),
            dtype=torch.uint8,
            device="cuda",
            generator=gen,
        )
        # Positive e4m3 scales avoiding 0x7f (NaN) keep pre-existing history finite.
        self.kv_scales = torch.randint(
            0x28,
            0x3B,
            (num_slots, 2, 1, page_size, core.head_dim // 16),
            dtype=torch.uint8,
            device="cuda",
            generator=gen,
        )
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
        assert layer == 1
        return self.kv_data, self.kv_scales

    def snapshot(self) -> dict[str, torch.Tensor]:
        return {
            "conv": self.conv.clone(),
            "temporal": self.temporal.clone(),
            "intermediate_conv_window": self.intermediate_conv_window.clone(),
            "intermediate_ssm": self.intermediate_ssm.clone(),
            "index_k": self.index_k.clone(),
            "kv_data": self.kv_data.clone(),
            "kv_scales": self.kv_scales.clone(),
        }

    def restore(self, snap: dict[str, torch.Tensor]) -> None:
        self.conv.copy_(snap["conv"])
        self.temporal.copy_(snap["temporal"])
        self.intermediate_conv_window.copy_(snap["intermediate_conv_window"])
        self.intermediate_ssm.copy_(snap["intermediate_ssm"])
        self.index_k.copy_(snap["index_k"])
        self.kv_data.copy_(snap["kv_data"])
        self.kv_scales.copy_(snap["kv_scales"])


def _build_tiny_decoder(seed: int = 17) -> _Nvfp4KvTestForCausalLM:
    from tensorrt_llm.mapping import Mapping

    cfg = NemotronShortcutTextConfig(
        dtype=torch.bfloat16,
        vocab_size=64,
        hidden_size=64,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=64,
        index_topk=32,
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
    holder = _Nvfp4KvTestForCausalLM(
        ModelConfig(pretrained_config=cfg, mapping=Mapping(world_size=1))
    )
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
) -> SimpleNamespace:
    num_seqs = len(slots)
    num_tokens = sum(seq_lens)
    num_ctx_tokens = sum(seq_lens[:num_contexts])
    kv_lens = [past + length for past, length in zip(past_lens, seq_lens)]
    seq_lens_cpu = torch.tensor(seq_lens, dtype=torch.int32)
    kv_lens_cpu = torch.tensor(kv_lens, dtype=torch.int32)
    slots_cuda = torch.tensor(slots, dtype=torch.int32, device="cuda")
    offsets = torch.empty((1, max(num_seqs, 1), 2, 1), dtype=torch.int32, device="cuda")
    if num_seqs:
        offsets[0, :, 0, 0] = slots_cuda * cache.slot_scale
        offsets[0, :, 1, 0] = offsets[0, :, 0, 0] + 1
    else:
        offsets.zero_()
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
        host_total_kv_lens=kv_lens_cpu,
        prompt_lens_cpu_runtime=seq_lens_cpu,
        prompt_lens_cuda_runtime=seq_lens_cpu.cuda(),
        host_request_types_runtime=torch.tensor(
            [0] * num_contexts + [1] * (num_seqs - num_contexts), dtype=torch.int32
        ),
        kv_cache_block_offsets=offsets,
        host_kv_cache_pool_pointers=None,
        host_kv_cache_pool_mapping=torch.tensor([[0, 0]], dtype=torch.int32),
        effective_workspace=None,
        tokens_per_block=cache.page_size,
        max_num_requests=4,
        max_num_sequences=4,
        max_context_length=cache.page_size,
        max_seq_len=cache.page_size,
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


def _capture_bucket(
    holder: _Nvfp4KvTestForCausalLM,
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
            for _ in range(2):
                cache.restore(base_snapshot)
                holder.prepare_breakable_cuda_graph_replay({"attn_metadata": cap_md})
                core(attn_metadata=cap_md, input_ids=static_input_ids)
            cache.restore(base_snapshot)
            holder.prepare_breakable_cuda_graph_replay({"attn_metadata": cap_md})
            with BreakableCUDAGraphCapture(
                graph, pool=torch.cuda.graph_pool_handle(), stream=stream
            ):
                captured_out = core(attn_metadata=cap_md, input_ids=static_input_ids)
    torch.cuda.current_stream().wait_stream(stream)
    return graph, captured_out


@pytest.mark.skipif(
    not torch.cuda.is_available() or not archs.served(torch.cuda.get_device_capability()),
    reason=f"requires {archs.served_names()}",
)
def test_breakable_prefill_graph_capture_and_replay_matches_eager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Capture one bucket on a 2-layer GDP+attention decoder and verify live replays vs eager."""
    from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import enable_breakable_cuda_graph

    monkeypatch.delenv("TLLM_SHORTCUT_BREAKABLE_PREFILL", raising=False)
    monkeypatch.delenv("FORCE_DETERMINISTIC", raising=False)

    holder = _build_tiny_decoder(seed=17)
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
    graph, captured_out = _capture_bucket(
        holder, cache, base_snapshot, cap_md, static_input_ids, stream
    )
    try:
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

        for case in replays:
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

            cache.restore(base_snapshot)
            static_input_ids.copy_(padded)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.inference_mode(), enable_breakable_cuda_graph(), torch.cuda.stream(stream):
                holder.prepare_breakable_cuda_graph_replay({"attn_metadata": md})
                graph.replay()
            torch.cuda.current_stream().wait_stream(stream)
            bcg_out = captured_out[:live].clone()
            bcg_caches = cache.snapshot()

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
        cache.restore(base_snapshot)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.inference_mode(), enable_breakable_cuda_graph(), torch.cuda.stream(stream):
            holder.prepare_breakable_cuda_graph_replay({"attn_metadata": md0})
            graph.replay()
        torch.cuda.current_stream().wait_stream(stream)
        idle_caches = cache.snapshot()
        for key in base_snapshot:
            assert torch.equal(idle_caches[key], base_snapshot[key])
    finally:
        stream.synchronize()
        graph.reset()


@pytest.mark.skipif(
    not torch.cuda.is_available() or not archs.served(torch.cuda.get_device_capability()),
    reason=f"requires {archs.served_names()}",
)
def test_mixed_nvfp4_kv_mtp_breakable_graph_matches_eager_within_bf16_tolerance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify mixed NVFP4 KV + MTP BCG replay matches eager within BF16 tolerance."""
    from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import enable_breakable_cuda_graph

    monkeypatch.delenv("TLLM_SHORTCUT_BREAKABLE_PREFILL", raising=False)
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
            holder.prepare_breakable_cuda_graph_replay({"attn_metadata": replay_md})
            graph.replay()
        torch.cuda.current_stream().wait_stream(stream)
        assert candidate_calls == 0
        bcg_out = captured_out[: len(live_ids)].clone()
        bcg_caches = cache.snapshot()

        # Eager (default non-BI) matches BCG directly without _apply_candidate_rows.
        cache.restore(base_snapshot)
        with torch.inference_mode():
            eager_out = core(attn_metadata=replay_md, input_ids=padded[: len(live_ids)]).clone()
        eager_caches = cache.snapshot()

        # Batch-invariant eager invokes _apply_candidate_rows on NVFP4 KV + MTP mixed steps.
        cache.restore(base_snapshot)
        prev_bi = core.batch_invariant
        core.batch_invariant = True
        try:
            with torch.inference_mode():
                eager_bi_out = core(
                    attn_metadata=replay_md, input_ids=padded[: len(live_ids)]
                ).clone()
        finally:
            core.batch_invariant = prev_bi
        assert candidate_calls > 0

        # Context rows and MTP candidate rows stay within BF16 tolerance against both eager paths.
        torch.testing.assert_close(bcg_out[:3], eager_out[:3], rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(bcg_out[3:], eager_out[3:], rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(bcg_out[:3], eager_bi_out[:3], rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(bcg_out[3:], eager_bi_out[3:], rtol=3e-2, atol=3e-2)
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
    finally:
        stream.synchronize()
        graph.reset()
