# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TEP4 prefill with a carried context and a recycled state slot."""

from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_h.nemotron3_ultra_nvfp4__sm_100__tep4 import (  # noqa: E501
    modeling,
)


@pytest.mark.cpu_only
def test_mixed_prefill_resets_only_the_fresh_row(monkeypatch: pytest.MonkeyPatch) -> None:
    # Adapt the CPU references to the GPU ops' in-place outputs. The target
    # still gathers, masks and commits the recurrent state itself.
    conv_reference = modeling.causal_conv1d_fwd.reference
    scan_reference = modeling.mamba_chunk_scan_combined.reference

    def conv(x, weight, bias, pool, *args) -> torch.Tensor:
        out, states = conv_reference(x, weight, bias, pool, *args)
        pool.copy_(states)
        return out

    def scan(*args) -> torch.Tensor:
        out, final = scan_reference(*args)
        args[16].copy_(out)  # output buffer
        return final

    monkeypatch.setattr(modeling, "causal_conv1d_fwd", conv)
    monkeypatch.setattr(modeling, "mamba_chunk_scan_combined", scan)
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
    core = SimpleNamespace(dims=dims, model_config=config, w=weights, ar_args={})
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
