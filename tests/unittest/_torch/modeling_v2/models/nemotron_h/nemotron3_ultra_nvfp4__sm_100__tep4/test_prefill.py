# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TEP4 prefill with a carried context and a recycled state slot."""

from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_h import breakable
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.nemotron3_ultra_nvfp4__sm_100__tep4 import (  # noqa: E501
    modeling,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.ssm import prefill
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import enable_breakable_cuda_graph
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph_runner import BreakableCUDAGraphRunner


@pytest.mark.cpu_only
def test_mixed_prefill_resets_only_the_fresh_row(monkeypatch: pytest.MonkeyPatch) -> None:
    # Adapt the CPU references to the GPU ops' in-place outputs. The target
    # still gathers, masks and commits the recurrent state itself.
    conv_reference = modeling.causal_conv1d_fwd.reference
    scan_reference = prefill.mamba_chunk_scan_combined.reference

    def conv(x, weight, bias, pool, *args) -> torch.Tensor:
        out, states = conv_reference(x, weight, bias, pool, *args)
        pool.copy_(states)
        return out

    def scan(*args) -> torch.Tensor:
        out, final = scan_reference(*args)
        args[16].copy_(out)  # output buffer
        return final

    monkeypatch.setattr(modeling, "causal_conv1d_fwd", conv)
    monkeypatch.setattr(prefill, "mamba_chunk_scan_combined", scan)
    monkeypatch.setattr(modeling, "attention_step_args", lambda md: {})
    monkeypatch.setattr(modeling, "cublas_scaled_mm", lambda x, w, *a, **kw: x @ w)
    monkeypatch.setattr(modeling, "flashinfer_fused_add_rmsnorm", lambda x, r, *a: (x + r, x + r))
    for name in (
        "allreduce",
        "flashinfer_rmsnorm",
        "static_quantize_e4m3_per_tensor",
        "rms_norm_gated_grouped",
    ):
        monkeypatch.setattr(modeling, name, lambda x, *a, **kw: x)

    dims = SimpleNamespace(
        kinds=["mamba"],
        num_layers=1,
        q_width_r=1,
        d_inner_r=1,
        conv_r=3,
        heads_r=1,
        head_dim_ssm=1,
        gn_r=1,
        groups_r=1,
        ssm_state=1,
        norm_group=1,
    )
    weights = defaultdict(
        lambda: torch.zeros(1),
        l0_in_proj_w=torch.ones(5, 1),
        l0_out_proj_w=torch.ones(1, 1),
        l0_conv_w=torch.full((3, 3), 0.125),
        l0_conv_b=torch.zeros(3),
    )
    config = SimpleNamespace(pretrained_config=SimpleNamespace(layer_norm_epsilon=1e-5))
    core = SimpleNamespace(
        dims=dims,
        model_config=config,
        w=weights,
        ar_args={},
        initial_state=modeling.gather_and_mask_initial_state,
        cake_d={},
        cake_runners=modeling.CakeSsdRunners(),
    )
    target = modeling.PrefillTarget(core)

    def run(slot_values: list[float], carried: list[bool]) -> tuple[torch.Tensor, ...]:
        n = len(carried)
        slots = torch.arange(n - 1, -1, -1, dtype=torch.int32)
        ssm = torch.tensor(slot_values, dtype=torch.float16).view(n, 1, 1, 1)
        windows = ssm.view(n, 1, 1).expand(n, 3, 2).clone()
        core._bound = SimpleNamespace(conv=[windows], ssm=[ssm], stochastic_rounding=False)
        mm = SimpleNamespace(
            state_indices=slots,
            query_start_loc=torch.arange(n + 1, dtype=torch.int32),
            has_initial_states=torch.tensor(carried),
            use_initial_states=any(carried),
            seq_idx=None,
            chunk_indices=None,
            chunk_offsets=None,
            chunk_size=128,
        )
        md = SimpleNamespace(
            num_contexts=n, num_ctx_tokens=n, num_seqs=n, mamba_metadata=mm, max_seq_len=32
        )
        output = target.forward(md, inputs_embeds=torch.ones(n, 1))
        return output, windows[slots], ssm[slots]

    # Slot 1 carries history. Slot 0 contains stale data from a previous request.
    mixed = run([9.0, 3.0], [True, False])
    carried = run([3.0], [True])
    fresh = run([0.0], [False])
    # With A = 0 the positive update must increase the carried state.
    assert carried[2].item() > 3.0
    for actual, first, second in zip(mixed, carried, fresh, strict=True):
        torch.testing.assert_close(actual, torch.cat([first, second]), rtol=0, atol=0)


def _breakable_shell(dims, bound, layer, monkeypatch: pytest.MonkeyPatch):
    """Run the real shell and decoder with one local layer and identity projections."""
    cls = modeling.NemotronUltraTep4ModelingV2
    core = cls.__new__(cls)
    torch.nn.Module.__init__(core)
    core.dims, core._bound, core.ar_args = dims, bound, {}
    core.kv_unit_scale = torch.ones(1)
    core.model_config = SimpleNamespace(pretrained_config=SimpleNamespace(layer_norm_epsilon=1e-5))
    core.w = {"l0_norm": None}
    monkeypatch.setattr(modeling, "_layer_views", lambda _: [(layer, None)])
    core._breakable = modeling.BreakablePrefillTarget(core)
    monkeypatch.setattr(modeling, "flashinfer_rmsnorm", lambda x, *_: x)
    monkeypatch.setattr(modeling, "flashinfer_fused_add_rmsnorm", lambda x, r, *_: (x, r))
    monkeypatch.setattr(modeling, "allreduce", lambda x, *a, **kw: x)
    cls = modeling.ModelingV2Nemotron3UltraNvfp4Sm100Tep4
    shell = cls.__new__(cls)
    torch.nn.Module.__init__(shell)
    shell.model, shell.layer_idx = core, -1
    shell.spec_worker = shell.lm_head = None
    shell.logits_processor = SimpleNamespace(forward=lambda x, *_: x)
    return shell


@pytest.mark.cpu_only
def test_tep4_breakable_attention_reuses_bucket_with_new_mtp_rows(monkeypatch: pytest.MonkeyPatch):
    """A replay skips the decoder's Python but must use the current split and KV slots."""
    dims = SimpleNamespace(q_heads_r=16, q_width_r=16, head_dim=1)
    bound = SimpleNamespace(cm=None, pool_row={0: 0}, stochastic_rounding=False)
    shell = _breakable_shell(dims, bound, modeling._Attention(None, None), monkeypatch)
    inputs = torch.arange(128, dtype=torch.float32).view(8, 16)
    captured = []

    def capture(*args, inner) -> None:
        captured.append((inner, args))
        inner(*args)

    def replay(**kwargs) -> torch.Tensor:
        ((inner, args),) = captured
        inner(*args)
        return args[1]

    def attention(q, output, num_heads, num_kv_heads, offset, **kwargs) -> None:
        assert (num_heads, num_kv_heads) == (16, 1)
        output.copy_(q + offset)

    monkeypatch.setattr(modeling, "cublas_mm", lambda x, _: x)
    monkeypatch.setattr(modeling, "eager_on_graph", capture)
    monkeypatch.setattr(breakable, "thop_attention", attention)
    monkeypatch.setattr(
        breakable, "attention_step_args", lambda md: {"offset": md.kv_cache_block_offsets[0]}
    )
    spec = SimpleNamespace(runtime_draft_len=5, is_layer_capture=lambda _: False)
    with enable_breakable_cuda_graph():
        for slot, lengths in enumerate(((8,), (2, 6), (1, 6), (4,))):
            md = SimpleNamespace(
                num_contexts=1,
                num_ctx_tokens=lengths[0],
                num_seqs=len(lengths),
                num_tokens=sum(lengths),
                seq_lens=torch.tensor(lengths, dtype=torch.int32),
                max_seq_len=2048,
                kv_cache_manager=None,
                kv_cache_block_offsets=[slot],
                padded_num_tokens=None,
            )
            if slot == 1:
                monkeypatch.setattr(shell.model, "forward", replay)
            out = shell(md, inputs_embeds=inputs, spec_metadata=spec)
            torch.testing.assert_close(out[: md.num_tokens], inputs[: md.num_tokens] + slot)
            assert torch.count_nonzero(out[md.num_tokens :]) == 0
        md.num_seqs, md.num_ctx_tokens, md.num_tokens = 2, 2, 7
        md.seq_lens = torch.tensor([2, 5], dtype=torch.int32)
        with pytest.raises(ValueError, match="verify width"):
            shell(md, inputs_embeds=inputs, spec_metadata=spec)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
    reason="requires the SM100 Cake SSD backend",
)
def test_tep4_breakable_replays_mamba_like_unpadded_prefill(monkeypatch: pytest.MonkeyPatch):
    """Change context lengths, carry flags and generation rows on one SM100 graph."""
    generator = torch.Generator(device="cuda").manual_seed(817)
    heads, hd, groups, state = 64, 64, 2, 128
    inner, gn = heads * hd, groups * state
    conv, bucket = inner + 2 * gn, 128

    def random(*shape: int, dtype=torch.bfloat16) -> torch.Tensor:
        return torch.randn(shape, device="cuda", generator=generator, dtype=dtype) * 0.05

    dims = SimpleNamespace(
        q_width_r=1,
        d_inner_r=inner,
        gn_r=gn,
        conv_r=conv,
        heads_r=heads,
        head_dim_ssm=hd,
        groups_r=groups,
        ssm_state=state,
        norm_group=inner // groups,
    )
    a = -torch.linspace(0.25, 1.25, heads, device="cuda")
    d = torch.ones(heads, device="cuda")
    bias = torch.linspace(-4.0, -3.0, heads, device="cuda")
    layer = modeling._Mamba(
        **{
            **dict.fromkeys(modeling._Mamba._fields),
            "conv_w": random(conv, 4),
            "conv_b": random(conv),
            "A": a,
            "A_hd": a[:, None, None].expand(heads, hd, state),
            "D": d,
            "D_hd": d[:, None].expand(heads, hd),
            "D_cake": d.bfloat16(),
            "dt_bias": bias,
            "dt_bias_hd": bias[:, None].expand(heads, hd),
        }
    )
    windows = random(3, conv, 3)
    states = random(3, heads, hd, state, dtype=torch.float16)
    initial = windows.clone(), states.clone()
    bound = SimpleNamespace(
        cm=None, conv=[windows], ssm=[states], stochastic_rounding=True, philox_rounds=5
    )
    shell = _breakable_shell(dims, bound, layer, monkeypatch)
    core = shell.model
    core.initial_state = modeling.gather_initial_state_fp32
    core.cake_runners = modeling.CakeSsdRunners()
    core._prefill = modeling.PrefillTarget(core)
    seeds = torch.tensor([[713, 827]], dtype=torch.int64, device="cuda")
    monkeypatch.setattr(modeling, "rounding_seeds", lambda *_: seeds)
    monkeypatch.setattr(modeling, "attention_step_args", lambda _: {})
    monkeypatch.setattr(modeling, "static_quantize_e4m3_per_tensor", lambda x, _: x)
    monkeypatch.setattr(modeling, "rms_norm_gated_grouped", lambda x, *a, **kw: x)
    # Generation convolution mutates a projection. Protect the replay input buffer.
    monkeypatch.setattr(modeling, "cublas_scaled_mm", lambda x, *a, **kw: x.clone())

    def metadata(lengths, slots, carry):
        nc = len(lengths)
        seq_lens = [*lengths, *([1] * (len(slots) - nc))]
        mm = SimpleNamespace(
            state_indices=torch.tensor(slots, device="cuda", dtype=torch.int32),
            query_start_loc=torch.tensor([0, *lengths], device="cuda", dtype=torch.int32).cumsum(
                0, dtype=torch.int32
            ),
            has_initial_states=torch.tensor(carry, device="cuda", dtype=torch.bool),
            use_initial_states=any(carry),
            chunk_size=128,
            seq_idx=None,
        )
        return SimpleNamespace(
            num_contexts=nc,
            num_ctx_tokens=sum(lengths),
            num_seqs=len(slots),
            num_tokens=sum(seq_lens),
            seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
            kv_cache_manager=None,
            max_seq_len=2048,
            padded_num_tokens=None,
            mamba_metadata=mm,
        )

    cases = [
        metadata([bucket], [0], [False]),
        metadata([19, 11], [1, 0], [True, False]),
        metadata([29], [0, 2], [True]),
    ]
    inputs = random(bucket, inner + conv + heads)
    runner = BreakableCUDAGraphRunner(core)

    def body():
        return shell(md, inputs_embeds=inputs)

    def engine_forward():
        return runner.capture_model_body(body) if runner.is_capturing else body()

    with enable_breakable_cuda_graph():
        for md in cases:
            body()
    torch.cuda.synchronize()
    md = cases[0]
    assert runner.capture(bucket, engine_forward)
    try:
        for md in cases[1:]:
            inputs.copy_(random(*inputs.shape))
            seeds.add_(1)
            windows.copy_(initial[0])
            states.copy_(initial[1])
            actual = runner.execute(bucket, body).clone()
            actual_windows, actual_states = windows.clone(), states.clone()
            windows.copy_(initial[0])
            states.copy_(initial[1])
            expected = shell(md, inputs_embeds=inputs[: md.num_tokens])
            torch.testing.assert_close(actual[: md.num_tokens], expected, rtol=0, atol=0)
            assert torch.count_nonzero(actual[md.num_tokens :]) == 0
            torch.testing.assert_close(actual_windows, windows, rtol=0, atol=0)
            torch.testing.assert_close(actual_states, states, rtol=0, atol=0)
    finally:
        runner.clear()
