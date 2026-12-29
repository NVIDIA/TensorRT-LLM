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

import pytest
import torch
import torch._library.utils as library_utils
from torch._subclasses.fake_tensor import FakeTensorMode

import tensorrt_llm  # noqa: F401

# The MiniMax-M3 trtllm:: ops' fake impls are registered by the family's kernels package. The family's own native
# ops (namespace mv2_minimax_m3) register their fakes when its library loads, so they are not imported here.
import tensorrt_llm._torch.modeling_v2.models.minimax_m3.kernels.fake_ops  # noqa: F401
import tensorrt_llm._torch.pyexecutor.step_inputs  # noqa: F401

pytestmark = pytest.mark.cpu_only


def discover_namespace_ops(namespace: str, prefix: str = ""):
    """Discover custom ops in a specific namespace."""
    # C++ custom ops are lazy loaded, cannot use torch.ops.x to discover all custom ops.
    # Use schemas to discover instead.
    ops_schemas = torch._C._jit_get_all_schemas()
    ops = []

    ns_prefix = f"{namespace}::{prefix}"
    print("Discovering custom ops:")
    for schema in ops_schemas:
        if not schema.name.startswith(ns_prefix):
            continue
        op = library_utils.lookup_op(schema.name)
        ops.append(op)
        print(f"    {op._name}")
    return ops


def discover_custom_ops(namespaces):
    """Discover all custom ops in the codebase."""
    discovered_ops = []
    for ns in namespaces:
        ops = discover_namespace_ops(ns)
        print(f"Total {len(ops)} custom ops in namespace {ns}")
        discovered_ops.extend(ops)
    return discovered_ops


@pytest.fixture(scope="module", autouse=True)
def custom_ops():
    """Discover custom ops in the codebase."""
    custom_op_namespaces = ("trtllm",)

    return discover_custom_ops(custom_op_namespaces)


# Better to add OpInfo for each custom op, and use opcheck to test the custom ops.
# Currently OpInfo for custom ops are not available in the codebase.
# As a trade-off, only fake registration is checked.
def test_register_fake(custom_ops):
    """Test custom operator fake impl registration."""

    # Custom ops that are not required to have fake impl.
    waivers = {
        "trtllm::record_stream",
        "trtllm::wait_event",
        "trtllm::record_event",
        "trtllm::set_stream",
    }

    # TODO: add fake impl for these ops in follow-up PRs.
    to_fix = {
        "trtllm::lora_grouped_gemm",
        "trtllm::lora_grouped_gemm_cuda_graph",
        "trtllm::lora_group_gemm_param_fill_row_reorder_fusion",
        "trtllm::mtp_relaxed_acceptance_op",
        "trtllm::mtp_update_hidden_states_op",
        "trtllm::mtp_prepare_drafter_inputs_op",
        "trtllm::selective_scan",
        "trtllm::reducescatter_list",
        "trtllm::reducescatter_list_pg",
        "trtllm::fp8_per_tensor_scale_moe_runner",
        "trtllm::migrate_to_host_accessible",
        "trtllm::mnnvl_moe_alltoallv_prepare_without_allgather",
        "trtllm::mamba_conv1d",
        "trtllm::llama4_moe_tp8ep1_min_latency",
        "trtllm::llama4_fp8_fp8_gemm_swiglu",
        "trtllm::llama4_fp8_bf16_gemm",
        "trtllm::llama4_bf16_bf16_gemm",
        "trtllm::fused_topk_softmax",
        "trtllm::fp8_batched_quantize_1x128_permute102",
        "trtllm::fp8_block_scaling_moe_gemm",
        "trtllm::fp8_block_scaling_bmm_out",
        "trtllm::fp8_block_scaling_bmm",
        "trtllm::fp4_batched_quantize",
        "trtllm::fp4_gemm_trtllmgen",
        "trtllm::fp4_bmm",
        "trtllm::fp4_fp8_gemm_trtllmgen",
        "trtllm::cuda_scaled_mm",
        "trtllm::initialize_static_lowprecision_buffers",
        "trtllm::cutlass_scaled_mm",
        "trtllm::fp8_per_tensor_scaling_tllmg_gemm",
        "trtllm::load_chunked_kv_cache_for_mla",
        "trtllm::load_paged_kv_cache_for_mla",
        "trtllm::set_paged_kv_cache_for_mla",
        "trtllm::set_chunked_kv_cache_for_mla",
        "trtllm::mla_rope_append_paged_kv_assign_q",
        "trtllm::fused_qk_norm_rope",
        "trtllm::bf16_mxe2m1_block_scale_moe_runner",
        "trtllm::e4m3_mxe2m1_block_scale_moe_runner",
        "trtllm::mxe4m3_mxe2m1_block_scale_moe_runner",
        "trtllm::mxfp8_quantize",
        "trtllm::mamba2_mtp_ssm_cache_update",
        "trtllm::build_dynamic_tree_op",
        "trtllm::verify_dynamic_tree_greedy_out_packed_op",
    }

    ops_missing_fake_impl = []

    for op in custom_ops:
        if op._name in waivers or op._name in to_fix:
            continue
        if not library_utils.has_fake_kernel(op):
            ops_missing_fake_impl.append(op)

    names = ", ".join(op._name for op in ops_missing_fake_impl)
    assert len(ops_missing_fake_impl) == 0, f"Custom ops missing fake impl: {names}"


@pytest.mark.parametrize("rows", [2, 6])
def test_sm103_low_m_fake(rows):
    with FakeTensorMode():
        x = torch.empty((rows, 5120), dtype=torch.bfloat16, device="cuda:0")
        router = x.new_empty((384, 5120))
        gate_up = x.new_empty((768, 5120), dtype=torch.float8_e4m3fn)
        scales = x.new_empty((768, 160), dtype=torch.uint8)
        logits = torch.ops.trtllm.low_m_router_sm103(x, router)
        hidden = torch.ops.trtllm.low_m_gate_up_sm103(x, gate_up, scales, 7.0)
        assert logits.dtype == torch.float32
        assert hidden.dtype == torch.bfloat16
        for out in (logits, hidden):
            assert out.shape == (rows, 384)
            assert out.device == x.device
            assert out.is_contiguous()


def _dkg_inputs(device):
    latent = torch.empty((6, 1024), dtype=torch.bfloat16, device=device)
    residual = latent.new_empty((6, 4, 5120))
    workspace = latent.new_empty((3 * 8 * 6 * 5120 // 2,), dtype=torch.float32)
    return (
        latent,
        latent.new_empty((5120, 1024), dtype=torch.float8_e4m3fn),
        latent.new_empty((5120, 32), dtype=torch.uint8),
        residual,
        latent.new_empty((6, 4), dtype=torch.float32),
        latent.new_empty((6, 4, 4), dtype=torch.float32),
        latent.new_empty((6, 4), dtype=torch.float32),
        latent.new_empty((5120,)),
        latent.new_empty((1,), dtype=torch.float32),
        workspace,
        torch.empty_like(workspace),
        latent.new_empty((9,), dtype=torch.uint32),
    )


def test_dkg_rejects_workspace_functionalization():
    def run(*inputs):
        return torch.ops.trtllm.mhc_dkg_obar_sm103(*inputs, 1e-6, 0)

    compiled = torch.compile(run, backend="aot_eager", fullgraph=True)
    with pytest.raises(RuntimeError, match="mhc_dkg_obar_sm103 does not support functionalization"):
        compiled(*_dkg_inputs("cpu"))


def test_sm103_mhc_dkg_obar_fake():
    with FakeTensorMode():
        inputs = _dkg_inputs("cuda:0")
        latent, residual = inputs[0], inputs[3]
        outputs = torch.ops.trtllm.mhc_dkg_obar_sm103(*inputs, 1e-6, 0)
        assert outputs[0] is not residual
        expected = (
            (residual.shape, residual.dtype),
            ((6, 5120), torch.bfloat16),
            ((6, 2560), torch.uint8),
            ((1920,), torch.uint8),
        )
        for out, (shape, dtype) in zip(outputs, expected, strict=True):
            assert out.shape == shape
            assert out.dtype == dtype
            assert out.device == latent.device
            assert out.is_contiguous()


def test_sm103_fast_shared_fc2_ab_fake():
    with FakeTensorMode():
        hidden = torch.empty((9, 576), dtype=torch.bfloat16, device="cuda:0")
        w2 = torch.empty((5120, 576), dtype=torch.float8_e4m3fn, device=hidden.device)
        s2 = torch.empty((5120, 18), dtype=torch.uint8, device=hidden.device)
        out = torch.ops.trtllm.sm103_fast_shared_fc2_ab(hidden, w2, s2, 80)
        assert out.shape == (9, 5120)
        assert out.dtype == hidden.dtype
        assert out.device == hidden.device
        assert out.is_contiguous()
