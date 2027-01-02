# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.kernels import (
    cublaslt_pinned_bf16 as pinned_mod,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.ops.target_policy import (
    target_policy_context,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.policy import (
    TARGET_POLICY,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.runtime_state import (
    U8RuntimeState,
    u8_runtime_state_context,
)
from tensorrt_llm._utils import get_sm_version


def _is_sm100() -> bool:
    return torch.cuda.is_available() and get_sm_version() == 100


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
def test_u8_cublaslt_pinned_bf16_linear_and_all_routes_cuda() -> None:
    torch.manual_seed(3)
    dev = torch.device("cuda")
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    st_u8 = U8RuntimeState()
    with target_policy_context(TARGET_POLICY), u8_runtime_state_context(st_u8):
        assert pinned_mod.cublaslt_pinned_bf16_available()
        assert pinned_mod.h3_cublaslt_pin_active(pinned_mod.H3_OUT_PROJ_K, pinned_mod.H3_OUT_PROJ_N)

        # Validate every configured exact_m and range bound route via AlgoInit + AlgoCheck.
        cfg = pinned_mod.load_pinned_config()
        failures: list[str] = []
        checked = 0
        for proj_name, proj_cfg in cfg.get("projections", {}).items():
            k_dim = int(proj_cfg["in_features"])
            n_dim = int(proj_cfg["out_features"])
            for m_str, spec_str in (proj_cfg.get("exact_m") or {}).items():
                if not spec_str:
                    continue
                m_val = int(m_str)
                spec = pinned_mod.AlgoSpec.from_any(spec_str)
                plan, reason = pinned_mod.build_plan_for_spec_with_reason(
                    m=m_val, n=n_dim, k=k_dim, spec=spec, device=dev_idx
                )
                checked += 1
                if plan is None:
                    failures.append(f"{proj_name}[exact_m={m_val}]: {reason}")
                else:
                    plan.destroy()
            for rng in proj_cfg.get("ranges") or []:
                spec_str = rng.get("spec")
                if not spec_str:
                    continue
                spec = pinned_mod.AlgoSpec.from_any(spec_str)
                for bound_name in ("min_m", "max_m"):
                    m_val = int(rng[bound_name])
                    plan, reason = pinned_mod.build_plan_for_spec_with_reason(
                        m=m_val, n=n_dim, k=k_dim, spec=spec, device=dev_idx
                    )
                    checked += 1
                    if plan is None:
                        failures.append(f"{proj_name}[range {bound_name}={m_val}]: {reason}")
                    else:
                        plan.destroy()
        assert checked > 0
        assert not failures, "Pinned cuBLASLt routes fell back:\n" + "\n".join(failures)

        pinned_m = 4480
        lx = torch.randn(pinned_m, pinned_mod.H3_OUT_PROJ_K, device=dev, dtype=torch.bfloat16) * 0.1
        lw = (
            torch.randn(
                pinned_mod.H3_OUT_PROJ_N,
                pinned_mod.H3_OUT_PROJ_K,
                device=dev,
                dtype=torch.bfloat16,
            )
            * 0.02
        )
        lo = pinned_mod.cublaslt_pinned_bf16_linear(lx, lw)
        plan = st_u8.cublaslt_plan_cache.get(
            (dev_idx, pinned_m, pinned_mod.H3_OUT_PROJ_N, pinned_mod.H3_OUT_PROJ_K)
        )
        assert plan is not None and not plan.fallback_to_stock, getattr(plan, "fallback_reason", "")
        lr = F.linear(lx.float(), lw.float()).to(torch.bfloat16)
        torch.testing.assert_close(lo, lr, atol=3e-2, rtol=3e-2)
    st_u8.cleanup()

    # Standalone call outside u8_runtime_state_context must keep handle/workspace/plan alive through run.
    with target_policy_context(TARGET_POLICY):
        lo_standalone = pinned_mod.cublaslt_pinned_bf16_linear(lx, lw)
        torch.testing.assert_close(lo_standalone, lr, atol=3e-2, rtol=3e-2)
