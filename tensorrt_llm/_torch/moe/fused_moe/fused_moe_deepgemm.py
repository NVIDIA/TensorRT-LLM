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

from typing import Dict, Optional, Union

import torch
import triton
import triton.language as tl

import tensorrt_llm.quantization.utils.fp8_utils as fp8_utils
from tensorrt_llm._torch.memory_buffer_utils import get_memory_buffers
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.moe.core.deepgemm_fp8_block_scales import (
    DeepGemmFp8BlockScalesWeights, DeepGemmScratchWorkspace,
    run_deepgemm_fp8_block_scales_moe)
from tensorrt_llm._torch.utils import (ActivationType, AuxStreamType,
                                       Fp4QuantizedTensor)
from tensorrt_llm.logger import logger
from tensorrt_llm.models.modeling_utils import QuantAlgo

from .activation import (DEFAULT_MOE_ACTIVATION, ActivationParamShape,
                         MoEActivation, MoEActivationSupport)
from .impl_base import MoEImplBase, apply_moe_impl_construction_state
from .impl_contract import (MoEDeployment, MoEEligibility, MoEInputRequirement,
                            MoEProblem, MoERejectReason, MoERunContext,
                            MoEStaticCapability)
from .impl_identity import MoEImplDescriptor, MoEImplId, register_moe_impl
from .interface import MoESchedulerKind, _reject
from .quantization import (DeepSeekFP8BlockScalesFusedMoEMethodDeepGemm,
                           MoEWeightLoadingMode, UnquantizedFusedMoEMethod)
from .routing import BaseMoeRoutingMethod

_DEFAULT_DEEPGEMM_MOE_MAX_NUM_TOKENS = 18688


def _configure_deepgemm_moe_max_num_tokens(model_config: ModelConfig) -> None:
    """Cap only the workspace size ModelConfig derived for itself.

    A size the deployment configured is honored as-is; the derived
    ``max_num_tokens * dp_size`` is capped to keep the 8k/1k case OOM-safe.
    Each outcome is logged once, since ConfigurableMoE reads the size only
    after the backend is built and an unexpected one is otherwise invisible.
    """
    default = _DEFAULT_DEEPGEMM_MOE_MAX_NUM_TOKENS
    moe_max_num_tokens = model_config.moe_max_num_tokens
    key = "deepgemm_moe_max_num_tokens"

    if not model_config.is_moe_max_num_tokens_default():
        configured = f"Using the configured moe_max_num_tokens {moe_max_num_tokens}"
        if moe_max_num_tokens > default:
            logger.warning_once(
                f"{configured}, above the DeepGEMM default {default}; this may "
                "increase GPU memory usage.",
                key=key)
        else:
            logger.info_once(f"{configured}.", key=key)
        return

    derived = (f"derived moe_max_num_tokens (max_num_tokens "
               f"{model_config.max_num_tokens} * dp_size "
               f"{model_config.mapping.dp_size})")
    if moe_max_num_tokens <= default:
        logger.info_once(f"Using the {derived}.", key=key)
        return

    logger.info_once(
        f"Clamping the {derived} to the DeepGEMM default {default}; set "
        "moe_config.max_num_tokens to size the workspace explicitly.",
        key=key)
    was_frozen = model_config._frozen
    model_config._frozen = False
    model_config.moe_max_num_tokens = default
    model_config._frozen = was_frozen


@triton.jit
def _masked_index_copy_group_quant_fp8(
    input_ptr,
    out_q_ptr,
    out_s_ptr,
    # mask indices
    start_offsets_ptr,
    row_indices_ptr,
    # dimensions
    row_size,
    col_size,
    dim_size,
    group_size,
    # output scale factor size
    aligned_col,
    aligned_dim,
    # quantization parameters
    eps,
    fp8_max,
    # block size
    BLOCK: tl.constexpr,
    NUM_STAGE: tl.constexpr,
):
    group_block = tl.program_id(0)
    token_block = tl.program_id(1)
    token_block_num = tl.num_programs(1)

    # calculate group and element offsets
    num_tokens = tl.load(start_offsets_ptr + row_size)
    elem_offsets = group_block * group_size * 4 + tl.arange(0, BLOCK)
    output_s_offs = out_s_ptr + group_block * aligned_col

    # process tokens
    for token_index in tl.range(token_block,
                                num_tokens,
                                token_block_num,
                                num_stages=NUM_STAGE):
        # load indices
        row_idx = tl.load(row_indices_ptr + token_index)
        start_offset = tl.load(start_offsets_ptr + row_idx)
        idx = row_idx * col_size + token_index - start_offset
        idx_s = row_idx * aligned_dim * aligned_col + token_index - start_offset

        output_s_int32 = 0
        for group_index in tl.range(4):
            # load input data
            dim_offset = elem_offsets + group_index * group_size
            valid = dim_offset < dim_size
            input_data = tl.load(input_ptr + token_index * dim_size +
                                 dim_offset,
                                 mask=valid,
                                 other=0.0)
            # quantization
            _absmax = tl.maximum(tl.max(tl.abs(input_data)), eps)
            output_s = _absmax / fp8_max
            output_s = tl.exp2(tl.ceil(tl.log2(tl.abs(output_s))))
            output_q = tl.clamp(input_data / output_s, -fp8_max,
                                fp8_max).to(out_q_ptr.dtype.element_ty)
            output_s = output_s.to(tl.int32, bitcast=True) >> 23
            output_s_int32 += output_s << (group_index * 8)

            # store quantized values and scaling factor
            tl.store(out_q_ptr + idx * dim_size + dim_offset,
                     output_q,
                     mask=valid)
        tl.store(output_s_offs + idx_s, output_s_int32)


def masked_index_copy_group_quant_fp8(
    output: torch.Tensor,
    output_s: torch.Tensor,
    input: torch.Tensor,
    start_offsets: torch.Tensor,
    row_indices: torch.Tensor,
    group_size: int,
    eps: float = 1e-10,
):
    assert (
        input.shape[-1] % group_size == 0
    ), "the last dimension of `input` cannot be divisible by `group_size`"
    assert input.is_contiguous(), "`input` is not contiguous"
    assert input.ndim == 2, "Input must be a 2D tensor"
    assert output.ndim == 3, "Output must be a 3D tensor, [row, col, dim]"
    assert start_offsets.shape[
        0] == output.shape[0] + 1, "Start offsets must be (num_experts + 1)"

    num_tokens = input.shape[0]
    row_size = output.shape[0]
    col_size = output.shape[1]
    dim_size = output.shape[2]

    alignment = 4
    scale_dim = (dim_size + group_size - 1) // group_size
    padded_dim_size = (scale_dim + alignment - 1) // alignment * alignment
    padded_col_size = (col_size + alignment - 1) // alignment * alignment

    # get block/grid/stage/warp
    num_groups = (dim_size + group_size - 1) // group_size
    BLOCK = group_size
    if num_tokens <= 1000 or col_size <= 256:  # Small workload
        TOKEN_BLOCK_NUM = 256
        NUM_STAGES = 4
        num_warps = 2
    elif num_tokens <= 10000 or col_size <= 2048:  # Medium workload
        TOKEN_BLOCK_NUM = 1024
        NUM_STAGES = 2
        num_warps = 1
    else:  # Large workload
        TOKEN_BLOCK_NUM = 2048
        NUM_STAGES = 2
        num_warps = 1
    grid = (
        (num_groups + 3) // 4,
        TOKEN_BLOCK_NUM,
    )

    # FP8 quantization parameters
    finfo = torch.finfo(torch.float8_e4m3fn)
    fp8_max = finfo.max

    _masked_index_copy_group_quant_fp8[grid](
        input,
        output,
        output_s,
        start_offsets,
        row_indices,
        row_size,
        col_size,
        dim_size,
        group_size,
        padded_col_size,
        padded_dim_size // 4,
        eps,
        fp8_max,
        BLOCK=BLOCK,
        NUM_STAGE=NUM_STAGES,
        num_warps=num_warps,
    )
    output_s = output_s.transpose(1, 2)[:, :col_size, :]
    return output_s


@triton.jit
def masked_index_gather_kernel(output_ptr, input_ptr, start_offsets_ptr,
                               row_indices_ptr, row_size, col_size, dim_size,
                               BLOCK_SIZE: tl.constexpr):
    # get program id and block offset
    pid = tl.program_id(0)
    num_tokens = tl.load(start_offsets_ptr + row_size)

    token_idx = pid
    valid_token = token_idx < num_tokens
    if not valid_token:
        return

    row_idx = tl.load(row_indices_ptr + token_idx)
    start_offset = tl.load(start_offsets_ptr + row_idx)
    col_idx = token_idx - start_offset

    # Process elements in blocks
    for hidden_start in tl.range(0, dim_size, BLOCK_SIZE):
        hidden_indices = hidden_start + tl.arange(0, BLOCK_SIZE)
        valid_hidden = hidden_indices < dim_size

        input_offset = row_idx * col_size * dim_size + col_idx * dim_size + hidden_indices
        input_val = tl.load(input_ptr + input_offset,
                            mask=valid_hidden,
                            other=0.0)

        output_offset = pid * dim_size + hidden_indices
        tl.store(output_ptr + output_offset, input_val, mask=valid_hidden)


@torch.no_grad()
def triton_masked_index_gather(output, input, start_offsets, row_indices):
    assert output.ndim == 2, "Output must be a 2D tensor"
    assert input.ndim == 3, "Input must be a 3D tensor, [row, col, dim]"
    assert start_offsets.shape[
        0] == input.shape[0] + 1, "Start offsets must be (num_experts + 1)"

    row_size = input.shape[0]
    col_size = input.shape[1]
    dim_size = input.shape[2]
    num_tokens = output.shape[0]

    grid = (num_tokens, )
    # launch kernel
    masked_index_gather_kernel[grid](output,
                                     input,
                                     start_offsets,
                                     row_indices,
                                     row_size,
                                     col_size,
                                     dim_size,
                                     BLOCK_SIZE=1024)
    return


@register_moe_impl
class DeepgemmCudaFp8BlockScalesImpl(MoEImplBase):
    """``deepgemm.cuda.grouped_gemm.fp8_block_scales``.

    DeepGEMM masked grouped GEMM over FP8 block scales, SM100/SM103/SM107.

    Args:
        num_experts (int): Number of experts in the MoE layer.
        top_k (int): Number of top experts to select for each input token.
        hidden_size (int): Size of the hidden state.
        intermediate_size (int): Size of the intermediate state.
        aux_stream_dict (Optional[Dict[AuxStreamType, torch.cuda.Stream]]): Auxiliary CUDA streams for overlapping.
        dtype (Optional[torch.dtype]): Data type for the weights.
        reduce_results (bool): Whether to reduce the results across devices.
        model_config (ModelConfig): Configuration object for the model.
    """

    descriptor = MoEImplDescriptor(
        identity=MoEImplId("deepgemm", "cuda", "grouped_gemm",
                           "fp8_block_scales"),
        scheduler_kind=MoESchedulerKind.EXTERNAL_COMM,
        capabilities=MoEStaticCapability(
            supports_graph_padding_trim=True,
            supports_eplb=True,
            supports_apply_router_weight_on_input=True),
        input_requirement=MoEInputRequirement(
            routing_scales_dtype=torch.float32,
            requires_run_moe_workspace=True,
        ),
        doc=
        "DeepGEMM masked grouped GEMM over FP8 block scales, SM100/SM103/SM107.",
    )

    # Taken off the descriptor, not restated: the scheduler reads these three
    # attributes and the registry publishes the descriptor, so a second literal
    # would let the two drift apart.
    scheduler_kind = descriptor.scheduler_kind
    capabilities = descriptor.capabilities
    input_requirement = descriptor.input_requirement

    # The DeepGEMM Triton activation kernel implements SwiGLU only, and takes
    # the clamp by value -- a per-expert tensor would never be read.
    activation_support = MoEActivationSupport(
        kinds=frozenset({ActivationType.Swiglu}),
        limit=ActivationParamShape.UNIFORM_SCALAR,
    )

    def supports_moe_output_in_alltoall_workspace(self):
        # ``run_moe`` emits into its own workspace buffers and never writes a
        # caller-supplied output tensor, so nothing would fill a workspace-backed
        # buffer that ``combine()`` then reads.
        return False

    @classmethod
    def can_implement(cls, p: MoEProblem, d: MoEDeployment) -> MoEEligibility:
        """DeepGEMM grouped GEMM: FP8 block scales on SM100/SM103/SM107."""
        sm_version = d.env.sm
        quant_algo = p.quant_algo

        if sm_version not in {100, 103, 107}:
            return _reject(
                MoERejectReason.SM_UNSUPPORTED,
                f"DeepGemmFusedMoE requires SM100, SM103, or SM107, "
                f"got SM{sm_version}")

        # moe_permute_op only supports float32, bfloat16, float16
        if p.dtype_act not in {torch.float32, torch.bfloat16, torch.float16}:
            return _reject(
                MoERejectReason.DTYPE_UNSUPPORTED,
                f"DeepGemmFusedMoE requires float32, bfloat16, or float16 activation, "
                f"got {p.dtype_act}")

        # DeepGemmFusedMoE does NOT support unquantized mode
        if quant_algo is None:
            return _reject(
                MoERejectReason.QUANT_UNSUPPORTED,
                "DeepGemmFusedMoE does not support unquantized mode")

        # DeepGemmFusedMoE does NOT support swiglu_gptoss_style
        if p.swiglu_gptoss_style:
            return _reject(
                MoERejectReason.ACTIVATION_UNSUPPORTED,
                "DeepGemmFusedMoE does not support swiglu_gptoss_style (bias/swiglu with custom alpha/beta/limit)"
            )

        # DeepGemmFusedMoE The inter-GEMM activation is a hardcoded silu_and_mul
        if p.activation_type != ActivationType.Swiglu:
            return _reject(
                MoERejectReason.ACTIVATION_UNSUPPORTED,
                f"DeepGemmFusedMoE only supports SwiGLU (got {p.activation})")

        # Only FP8_BLOCK_SCALES is supported
        if quant_algo == QuantAlgo.FP8_BLOCK_SCALES:
            return MoEEligibility.ok()

        return _reject(
            MoERejectReason.QUANT_UNSUPPORTED,
            f"DeepGemmFusedMoE does not support quant_algo={quant_algo}")

    # To reuse pytorch memory segments allocated during graph capture.
    buffers = get_memory_buffers()

    def __init__(
        self,
        *,
        routing_method: BaseMoeRoutingMethod,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        dtype: Optional[torch.dtype] = None,
        reduce_results: bool = False,
        model_config: ModelConfig = ModelConfig(),
        aux_stream_dict: Optional[Dict[AuxStreamType,
                                       torch.cuda.Stream]] = None,
        weight_loading_mode: MoEWeightLoadingMode = MoEWeightLoadingMode.
        VANILLA,
        apply_router_weight_on_input: bool = False,
        layer_idx: Optional[int] = None,
        activation: MoEActivation = DEFAULT_MOE_ACTIVATION,
        init_load_balancer: bool = False,
    ):
        # moe_max_num_tokens is set in ModelConfig.__post_init__ if not specified
        # The default value is max_num_tokens * dp_size
        # For DeepGemm, we need to limit moe_max_num_tokens to avoid OOM
        # The default moe_max_num_tokens is calculated from the following formula:
        # max_isl = 8196, max_batch_size = 1024, mtp = 0
        # max_num_tokens = ((mtp+1)*max_batch_size+max_isl+128+63)//64*64 = 9344
        # moe_max_num_tokens = max_num_tokens * 2 = 18688
        # It can avoid OOM for 8k/1k cases.
        # Preserve an explicit deployment value. Only clamp the derived
        # default, which keeps the existing OOM-safe behavior when the user
        # does not size the DeepGEMM workspace deliberately.
        _configure_deepgemm_moe_max_num_tokens(model_config)

        super().__init__(eplb=None)
        apply_moe_impl_construction_state(
            self,
            routing_method=routing_method,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            dtype=dtype,
            reduce_results=reduce_results,
            model_config=model_config,
            aux_stream_dict=aux_stream_dict,
            weight_loading_mode=weight_loading_mode,
            layer_idx=layer_idx,
            activation=activation,
            init_load_balancer=init_load_balancer,
        )
        self.apply_router_weight_on_input = apply_router_weight_on_input

        self._weights_created = False
        if not model_config.skip_create_weights_in_init:
            self.create_weights()

    def _supports_load_balancer(self) -> bool:
        return True

    def _check_configs(self):
        assert self._weights_created
        if self.apply_router_weight_on_input:
            assert self.routing_method.top_k == 1, "Current walkaround only supports top-1 routing"

    def get_workspace(self,
                      m_max: int,
                      group_size: int,
                      *,
                      stream_index: int = 0) -> DeepGemmScratchWorkspace:
        # Overlapping chunks need distinct scratch. Reuse each stream's named
        # buffers across layers and forwards, including CUDA graph capture.
        suffix = f"_stream_{stream_index}" if stream_index else ""

        capture_graph = torch.cuda.is_current_stream_capturing()
        hidden_size = self.hidden_size
        intermediate_size = self.intermediate_size_per_partition
        num_experts = self.expert_size_per_partition

        # create workspace
        fp8_dim = max(hidden_size, intermediate_size)
        workspace_0 = type(self).buffers.get_buffer(
            (num_experts * m_max * fp8_dim, ),
            dtype=torch.float8_e4m3fn,
            buffer_name=f"workspace_0{suffix}",
            reserve_buffer=capture_graph)
        workspace_1 = type(self).buffers.get_buffer(
            (num_experts * m_max * max(intermediate_size * 2, hidden_size), ),
            dtype=torch.bfloat16,
            buffer_name=f"workspace_1{suffix}",
            reserve_buffer=capture_graph)

        # create workspace for scaling factors
        m_padded = fp8_utils.align(m_max, 4)
        scale_k = fp8_utils.ceil_div(fp8_dim, group_size)
        scale_k_padded = fp8_utils.align(scale_k, 4)

        workspace_sf = type(self).buffers.get_buffer(
            (num_experts * (scale_k_padded // 4) * m_padded, ),
            dtype=torch.int32,
            buffer_name=f"workspace_sf{suffix}",
            reserve_buffer=capture_graph)

        return DeepGemmScratchWorkspace(workspace_0=workspace_0,
                                        workspace_1=workspace_1,
                                        workspace_sf=workspace_sf)

    def get_workspaces(self, chunk_size_list: list[int]) -> list[dict]:
        """
        Get workspaces for multiple chunks.

        Args:
            chunk_size_list: List of chunk sizes

        Returns:
            List of workspace dictionaries, one per chunk
        """
        workspaces = []
        for stream_index, chunk_size in enumerate(chunk_size_list):
            m_max = fp8_utils.align(chunk_size, 128)
            workspace = self.get_workspace(m_max,
                                           128,
                                           stream_index=stream_index)
            workspaces.append(workspace)
        return workspaces

    def _get_quant_method(self):
        if self.quant_config is not None and self.quant_config.layer_quant_mode.has_any_quant(
                exclude_kv_cache=True):
            if self.quant_config.layer_quant_mode.has_fp8_block_scales():
                return DeepSeekFP8BlockScalesFusedMoEMethodDeepGemm()
            else:
                raise ValueError(
                    f"Unsupported quantization mode: {self.quant_config.quant_mode}"
                )
        else:
            return UnquantizedFusedMoEMethod()

    def quantize_input(
        self,
        x: Union[torch.Tensor, Fp4QuantizedTensor],
        post_quant_comm: bool = True,
    ):
        """Quantize inputs prior to post-communication (alltoall/allgather) or before MoE computation.

        Args:
            x: Input tensor to quantize
            post_quant_comm:
                If True, quantize for post-quant communication path.
                If False, quantize for non-communication path

        Returns: (x, x_sf) where x_sf is None for DeepGemm

        For DeepGemm with has_deepseek_fp8_block_scales:
        - Quantization is deferred to run_moe (after permutation)
        - WAR: FP8 block scales doesn't support permutation of quantized inputs
        """
        x_sf = None
        if self.has_deepseek_fp8_block_scales:
            # FP8 block scales doesn't support permutation of quantized inputs.
            # WAR: The quantization is in run_moe.
            pass
        else:
            raise ValueError(
                f"{self.__class__.__name__} doesn't support quantization mode {self.quant_config.quant_mode}."
            )

        return x, x_sf

    def run_moe(
        self,
        ctx: MoERunContext,
        *,
        workspace: Optional[DeepGemmScratchWorkspace] = None,
    ) -> torch.Tensor:
        """
        Run MoE computation with DeepGemm backend.

        This method encapsulates the core MoE computation logic, handling FP8 block scales
        quantization with DeepGemm backend.

        Args:
            ctx: Run context; ``x`` is unquantized and ``x_sf`` must be None.
            workspace: Buffers for intermediate results, allocated once per
                      chunk by the scheduler so the aux stream can reuse them.
                      Required keys: 'workspace_0', 'workspace_1', 'workspace_sf'

        Returns:
            final_hidden_states tensor.
        """
        x = ctx.x
        token_selected_experts = ctx.token_selected_experts
        token_final_scales = ctx.token_final_scales
        x_sf = ctx.x_sf
        assert self.has_deepseek_fp8_block_scales
        assert x_sf is None
        assert workspace is not None, "workspace is required for DeepGemm backend"
        assert token_selected_experts is not None
        assert token_final_scales is not None

        return run_deepgemm_fp8_block_scales_moe(
            x,
            DeepGemmFp8BlockScalesWeights(self.w3_w1_weight,
                                          self.quant_scales[0], self.w2_weight,
                                          self.quant_scales[1]),
            topk_slot_ids=token_selected_experts,
            topk_weights=token_final_scales,
            workspace=workspace,
            tp_size=self.tp_size,
            tp_rank=self.tp_rank,
            ep_size=self.ep_size,
            ep_rank=self.ep_rank,
            cluster_size=self.cluster_size,
            cluster_rank=self.cluster_rank,
            unpadded_hidden_size=self.unpadded_hidden_size,
            swiglu_limit=self.act_clamp,
            # Multi-rank reduction and combine use BF16 payloads. Locally
            # the gather writes the requested activation dtype directly.
            output_dtype=ctx.output_dtype
            if self.parallel_size == 1 else torch.bfloat16,
        )


# An alias, not a base class, so there is no second class to keep in step.
DeepGemmFusedMoE = DeepgemmCudaFp8BlockScalesImpl
