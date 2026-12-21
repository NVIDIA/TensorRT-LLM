# Adapted from https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py
# Adapted from https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/configs/qwen3_next.py
# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import weakref
from typing import Any, NamedTuple, Optional, Tuple

import torch
from torch import nn
from transformers import Qwen3NextConfig

from tensorrt_llm._torch.modules.fla.gdn_dispatch import GDNKernelDispatch
from tensorrt_llm._torch.modules.fla.gdn_infra import (
    _GDN_NVTX_PROBE,
    _inforward_split_conv_states,
    _mixed_scan_prefill_layout,
    _prefill_cu_seqlens_cpu,
    _reset_gdn_states_all_layers,
    _verify_conv_launch,
    _verify_intermediate_state_indices,
)
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from ...attention.backends import AttentionMetadata
from ...autotuner import AutoTuner
from ...distributed import AllReduceParams
from ...model_config import ModelConfig
from ...pyexecutor.breakable_cuda_graph import eager_on_graph, is_in_breakable_cuda_graph
from ...speculative import SpecMetadata
from ...utils import (
    EventType,
    Fp8PerTokenQuantizedTensor,
    get_model_extra_attrs,
    is_gdn_replay_enabled,
    is_torch_compiling,
)
from ..fla.gdn_metadata import GDNMambaMetadata, GDNVerifyMode
from ..linear import (
    FP8QDQLinearMethod,
    FP8RowwiseLinearMethod,
    Linear,
    TensorParallelMode,
    UnquantizedLinearMethod,
)
from ..low_m_gemm import low_m_gemm_dispatcher
from ..low_m_mma_gemm import conv_supported, low_m_mma_gemm, warp_mma_supported
from ..multi_stream_utils import maybe_execute_in_parallel, maybe_execute_in_parallel_deferred_join
from ..rms_norm_fp8_per_token import (
    rms_norm_gated_fp8_per_token,
    rms_norm_gated_fp8_per_token_eligible,
)
from .causal_conv1d_triton import causal_conv1d_update as causal_conv1d_update_triton
from .gdn_inforward_split import split_conv_states, split_conv_states_ok
from .layernorm_gated import RMSNorm as RMSNormGated
from .layernorm_gated import rms_norm_gated_token_major
from .mamba2_mixer import _cached_arange
from .recurrent_state_cache import reset_recurrent_state_rows

# Shapes trtllm::gdn_verify covers besides the 128-wide heads (see gdnVerifyKernels.h).
_FUSED_VERIFY_MIN_TOKENS = 2
_FUSED_VERIFY_MAX_TOKENS = 8
_FUSED_VERIFY_HISTORY = 16


class GdnIterationContext(NamedTuple):
    """Metadata-derived arguments of forward_extend / forward_decode shared across GDN layers.

    Built once per iteration by the first GDN layer, stored on
    ``GDNMambaMetadata.gdn_iteration_context``, and cleared by every
    ``GDNMambaMetadata.prepare`` / ``prepare_steady_gen_step``.
    """

    has_initial_states: Optional[torch.Tensor]
    has_initial_states_bs: Optional[torch.Tensor]
    has_initial_states_p: Optional[torch.Tensor]
    cache_indices: torch.Tensor
    query_start_loc: Optional[torch.Tensor]
    query_start_loc_p: Optional[torch.Tensor]
    query_start_loc_long: Optional[torch.Tensor]
    batch_size: int
    num_prefill_tokens: int
    num_decode_tokens: int
    state_indices_p: torch.Tensor
    state_indices_d: torch.Tensor
    replay_state_indices_d: torch.Tensor
    num_prefill: int
    num_decodes: int
    is_target_verify: bool
    verify_mode: Optional[GDNVerifyMode]
    intermediate_state_indices: Optional[torch.Tensor]
    replay_metadata: object
    replay_work_items: Optional[torch.Tensor]
    replay_n_writes: Optional[torch.Tensor]
    use_cached_replay_all_layer_commit: bool
    replay_is_dummy: Optional[torch.Tensor]
    scan_state_indices: Optional[torch.Tensor]
    scan_cu_seqlens: Optional[torch.Tensor]
    scan_prefill_layout: object
    decode_cu_seqlens_long: torch.Tensor
    decode_state_indices: Optional[torch.Tensor]
    g_linear: bool


def _reject_branching_verify_tree(
    spec_metadata: Optional[SpecMetadata], draft_token_num: int
) -> None:
    """Reject branching speculative trees until GDN conv and recurrence follow parent links."""
    if spec_metadata is None:
        return
    is_tree = bool(
        getattr(spec_metadata, "is_spec_dec_tree", False)
        or getattr(spec_metadata, "is_spec_dec_dynamic_tree", False)
    )
    if not is_tree:
        return
    resource_mgr = getattr(spec_metadata, "spec_resource_manager", None)
    tree_mgr = getattr(resource_mgr, "spec_tree_manager", None)
    top_k = getattr(tree_mgr, "dynamic_tree_max_topK", None)
    if top_k is not None and top_k <= 1:
        return
    max_total_draft = getattr(spec_metadata, "max_total_draft_tokens", None)
    draft_budget = max_total_draft if max_total_draft is not None else draft_token_num - 1
    if draft_budget <= 1 and draft_token_num <= 2:
        return
    raise NotImplementedError(
        "GDN target verification does not support branching speculative decoding trees "
        "(conv1d and recurrent state updates do not follow parent links)."
    )


class FusedVerifyPlan(NamedTuple):
    """Per-call state of a fused target-verify step (Qwen3NextGatedDeltaNet._fused_verify_plan).

    In fused-verify mode, a decode-only cached-replay MTP verify step fuses the conv1d update into
    the low-M ``in_proj`` epilogue or runs the standalone conv1d update kernel. It then launches
    one fused replay and gated RMSNorm kernel (``trtllm::gdn_verify`` or ``gdn_verify_tcgen05``).
    """

    kv_cache_manager: object
    num_decodes: int
    draft_token_num: int
    replay_metadata: object
    layer_cache: object
    state_indices: torch.Tensor
    replay_indices: torch.Tensor
    conv_weight: torch.Tensor


def _extract_gdn_extra_attrs(layer_idx: str):
    extra_attrs = get_model_extra_attrs()
    assert extra_attrs is not None, "Model extra attrs is not set"

    metadata_ref = extra_attrs.get("attention_metadata", None)
    assert metadata_ref is not None, "Attention metadata is not set"
    metadata = metadata_ref()
    assert isinstance(metadata, AttentionMetadata)

    gdn_layers = extra_attrs.get("gdn_layers", None)
    assert gdn_layers is not None, "GDN layer is not registered"
    gdn_layer_ref = gdn_layers.get(layer_idx, None)
    assert gdn_layer_ref is not None, f"Cannot find GDN layer for layer {layer_idx}"
    gdn_layer = gdn_layer_ref()
    assert isinstance(gdn_layer, Qwen3NextGatedDeltaNet)

    return metadata, gdn_layer, extra_attrs.get("spec_metadata", None)


@torch.library.custom_op("trtllm::gdn_custom_op_inplace", mutates_args=("output",))
def gdn_custom_op_inplace(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    layer_idx: str,
    output: torch.Tensor,
) -> None:
    if _GDN_NVTX_PROBE:
        torch.cuda.nvtx.range_push("gdn_op")
    attn_metadata, gdn_layer, spec_metadata = _extract_gdn_extra_attrs(layer_idx)
    num_tokens = attn_metadata.num_tokens
    gdn_layer.forward_core(
        mixed_qkv[:num_tokens],
        a[:num_tokens],
        b[:num_tokens],
        attn_metadata,
        attn_metadata.mamba_metadata,
        spec_metadata=spec_metadata,
        output=output[:, :num_tokens, :, :],
    )
    if _GDN_NVTX_PROBE:
        torch.cuda.nvtx.range_pop()


def _gdn_prefill_graph_key(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    layer_idx: str,
    output: torch.Tensor,
) -> Optional[tuple]:
    attn_metadata, gdn_layer, _ = _extract_gdn_extra_attrs(layer_idx)
    return gdn_layer.prefill_graph_key(attn_metadata)


def _gdn_prefill_graph_body(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    layer_idx: str,
    output: torch.Tensor,
) -> None:
    """Run the core of a context-only batch over padded rows for prefill graph capture."""
    attn_metadata, gdn_layer, spec_metadata = _extract_gdn_extra_attrs(layer_idx)
    mamba_metadata = attn_metadata.mamba_metadata
    padded = (
        _cached_arange(mixed_qkv.shape[0], mixed_qkv.device)
        >= mamba_metadata.query_start_loc[attn_metadata.num_contexts]
    ).unsqueeze(-1)
    for rows in (mixed_qkv, a, b):
        rows.masked_fill_(padded, 0)
    gdn_layer.forward_core(
        mixed_qkv, a, b, attn_metadata, mamba_metadata, spec_metadata=spec_metadata, output=output
    )


# Under a breakable prefill CUDA graph the GDN core is an eager break; a
# context-only batch's core replays as a CUDA graph per prefill graph key.
maybe_bcg_gdn_custom_op_inplace = eager_on_graph(
    gdn_custom_op_inplace,
    graph_key=_gdn_prefill_graph_key,
    graph_body=_gdn_prefill_graph_body,
)


def ensure_divisibility(numerator, denominator):
    """Ensure that numerator is divisible by the denominator."""
    assert numerator % denominator == 0, "{} is not divisible by {}".format(numerator, denominator)


def divide(numerator, denominator):
    """Ensure that numerator is divisible by the denominator and return the quotient."""
    ensure_divisibility(numerator, denominator)
    return numerator // denominator


class Qwen3NextGatedDeltaNet(nn.Module):
    resident_min_rows: int = 0
    resident_ba_min_rows: int = 0
    verify_tcgen05_min_rows: int = 0
    verify_tcgen05_tokens: int = 0

    def __init__(
        self,
        model_config: ModelConfig[Qwen3NextConfig],
        aux_stream: torch.cuda.Stream,
        layer_idx: Optional[int] = None,
        *,
        fused_verify: bool = False,
        resident_min_rows: int = 0,
        resident_ba_min_rows: int = 0,
        verify_tcgen05_min_rows: int = 0,
        fused_prefill: bool = False,
    ):
        """Gated DeltaNet mixer.

        Args:
            fused_verify: Verify MTP drafts with fused target-verify kernels where shapes allow.
            resident_min_rows: Row gate for resident-weight FP8 GEMM with conv1d epilogue.
            resident_ba_min_rows: Row gate for split-K ``in_proj_ba`` replica on aux stream.
            verify_tcgen05_min_rows: Row gate for tcgen05 fused replay + gated RMSNorm kernel.
            fused_prefill: Run context-only prefill on fused conv1d + post-conv and split copies.
        """
        super().__init__()
        config = model_config.pretrained_config
        self.model_config = model_config
        self.pretrained_config = config
        replay_enabled = is_gdn_replay_enabled()
        if replay_enabled:
            logger.info_once(
                "GDN MTP replay is requested; set TRTLLM_USE_GDN_REPLAY=0 to disable it",
                key="gdn_mtp_replay_cached",
            )
        else:
            logger.info_once(
                "GDN MTP replay is disabled; set TRTLLM_USE_GDN_REPLAY=1 to enable it",
                key="gdn_mtp_replay_disabled",
            )

        # tensor parallel
        tp_size = model_config.mapping.tp_size
        pp_size = model_config.mapping.pp_size
        if model_config.mapping.enable_attention_dp:
            tp_size = 1

        mapping = Mapping(
            world_size=tp_size * pp_size,
            tp_size=tp_size,
            pp_size=pp_size,
            rank=model_config.mapping.rank,
            gpus_per_node=model_config.mapping.gpus_per_node,
            enable_attention_dp=model_config.mapping.enable_attention_dp,
        )
        self.mapping = mapping

        self.attn_tp_rank = mapping.tp_rank
        self.attn_tp_size = mapping.tp_size
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.num_k_heads_per_tp = divide(self.num_k_heads, self.attn_tp_size)
        self.num_v_heads_per_tp = divide(self.num_v_heads, self.attn_tp_size)
        self.key_dim_per_tp = self.head_k_dim * self.num_k_heads_per_tp
        self.value_dim_per_tp = self.head_v_dim * self.num_v_heads_per_tp
        self.conv_dim_per_tp = self.key_dim_per_tp * 2 + self.value_dim_per_tp

        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.layer_idx = layer_idx
        self.layer_idx_str = str(layer_idx)
        self.activation = config.hidden_act
        self.layer_norm_epsilon = config.rms_norm_eps

        self._dispatch = GDNKernelDispatch(
            head_k_dim=self.head_k_dim,
            head_v_dim=self.head_v_dim,
            num_k_heads_per_tp=self.num_k_heads_per_tp,
            num_v_heads_per_tp=self.num_v_heads_per_tp,
            conv_dim_per_tp=self.conv_dim_per_tp,
            conv_kernel_size=self.conv_kernel_size,
            activation=self.activation,
            fused_prefill=fused_prefill,
        )
        self.prefill_graphable = self._dispatch.prefill_graphable

        self.register_to_config = False
        if model_config is not None:
            if "gdn_layers" not in model_config.extra_attrs:
                model_config.extra_attrs["gdn_layers"] = {}
            suffix = 0
            while self.layer_idx_str in model_config.extra_attrs["gdn_layers"]:
                self.layer_idx_str = str(layer_idx) + f"_{suffix}"
                suffix += 1
            model_config.extra_attrs["gdn_layers"][self.layer_idx_str] = weakref.ref(self)
            self.register_to_config = True

        # QKV
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = Linear(
            self.conv_kernel_size,
            self.conv_dim,
            bias=False,
            dtype=config.torch_dtype,
            mapping=mapping,
            tensor_parallel_mode=TensorParallelMode.COLUMN,
            quant_config=model_config.get_quant_config(),
            reduce_output=False,
            skip_create_weights_in_init=model_config.skip_create_weights_in_init,
            allreduce_strategy=model_config.allreduce_strategy,
            force_dynamic_quantization=model_config.force_dynamic_quantization,
            use_cute_dsl_blockscaling_mm=False,
        )

        self.in_proj_qkvz = Linear(
            self.hidden_size,
            self.key_dim * 2 + self.value_dim * 2,
            bias=False,
            dtype=config.torch_dtype,
            mapping=mapping,
            tensor_parallel_mode=TensorParallelMode.COLUMN,
            quant_config=model_config.get_quant_config(),
            reduce_output=False,
            skip_create_weights_in_init=model_config.skip_create_weights_in_init,
            allreduce_strategy=model_config.allreduce_strategy,
            force_dynamic_quantization=model_config.force_dynamic_quantization,
            use_cute_dsl_blockscaling_mm=False,
        )
        self.in_proj_ba = Linear(
            self.hidden_size,
            self.num_v_heads * 2,
            bias=False,
            dtype=config.torch_dtype,
            mapping=mapping,
            tensor_parallel_mode=TensorParallelMode.COLUMN,
            quant_config=model_config.get_quant_config(),
            reduce_output=False,
            skip_create_weights_in_init=model_config.skip_create_weights_in_init,
            allreduce_strategy=model_config.allreduce_strategy,
            force_dynamic_quantization=model_config.force_dynamic_quantization,
            use_cute_dsl_blockscaling_mm=False,
        )

        # Fused [qkvz | b | pad | a | pad] input projection weight, built in cache_derived_state().
        self._in_proj_fused_weight: Optional[torch.Tensor] = None
        self._in_proj_qkvz_rows: int = 0
        self._in_proj_b_col: int = 0
        self._in_proj_a_col: int = 0
        self.dt_bias = nn.Parameter(
            torch.ones(
                (self.num_v_heads // self.attn_tp_size),
                dtype=torch.float32,
            ),
            requires_grad=False,
        )

        A = torch.empty(divide(self.num_v_heads, self.attn_tp_size), dtype=torch.float32).uniform_(
            0, 16
        )
        self.A_log = nn.Parameter(
            torch.log(A),
            requires_grad=False,
        )
        self.A_log._no_weight_decay = True

        self.norm = RMSNormGated(
            self.head_v_dim,
            eps=self.layer_norm_epsilon,
            group_size=None,
            norm_before_gate=True,
            device=torch.cuda.current_device(),
            dtype=config.torch_dtype,
        )

        self.out_proj = Linear(
            self.value_dim,
            self.hidden_size,
            bias=False,
            dtype=config.torch_dtype,
            mapping=mapping,
            tensor_parallel_mode=TensorParallelMode.ROW,
            quant_config=model_config.get_quant_config(),
            reduce_output=True,
            skip_create_weights_in_init=model_config.skip_create_weights_in_init,
            allreduce_strategy=model_config.allreduce_strategy,
            force_dynamic_quantization=model_config.force_dynamic_quantization,
            use_cute_dsl_blockscaling_mm=False,
        )

        self.event_dict = {key: torch.cuda.Event() for key in [EventType.Main, EventType.Attention]}
        self.aux_stream = aux_stream
        self._out_proj_fp8_per_token = False

        self.resident_min_rows = resident_min_rows
        self.resident_ba_min_rows = resident_ba_min_rows
        self.fused_verify = (
            fused_verify
            and self.head_k_dim == 128
            and self.head_v_dim == 128
            and self.conv_kernel_size == 4
            and self.activation in ("silu", "swish")
            and self.num_v_heads_per_tp % self.num_k_heads_per_tp == 0
            and self.norm.weight.dtype == torch.bfloat16
        )
        self.fuse_conv1d_into_in_proj = self.fused_verify and warp_mma_supported()
        if (
            self.fused_verify
            and verify_tcgen05_min_rows > 0
            and model_config.spec_config is not None
        ):
            tokens = model_config.spec_config.tokens_per_gen_step
            hv, hk = self.num_v_heads_per_tp, self.num_k_heads_per_tp
            if self._dispatch.verify_tcgen05_supported(tokens, hv, hk, fp8_out=True):
                self.verify_tcgen05_min_rows = verify_tcgen05_min_rows
                self.verify_tcgen05_tokens = tokens

    def setup_aliases(self) -> None:
        """Move ``in_proj_qkvz.weight`` into the fused projection buffer."""
        self._refresh_fused_in_proj()

    def cache_derived_state(self) -> None:
        """Attach downstream static quantization state after loading weights."""
        self.norm.fp8_scale = None
        self._out_proj_fp8_per_token = isinstance(
            self.out_proj.quant_method, FP8RowwiseLinearMethod
        )
        if isinstance(self.out_proj.quant_method, FP8QDQLinearMethod):
            scale = self.out_proj.quant_method.get_static_input_scale(self.out_proj)
            self.norm.fp8_scale = scale.detach() if scale is not None else None
        if self.verify_tcgen05_min_rows > 0 and self.norm.fp8_scale is not None:
            GDNKernelDispatch.compile_verify_tcgen05(
                self.verify_tcgen05_tokens, self.num_v_heads_per_tp, self.num_k_heads_per_tp
            )
        self._refresh_fused_in_proj()

    def _fused_in_proj_eligible(self) -> bool:
        """Check whether the two input projections qualify for one fused BF16 GEMM."""
        projections = (getattr(self, "in_proj_qkvz", None), getattr(self, "in_proj_ba", None))
        if not all(isinstance(lin, Linear) for lin in projections):
            return False
        for lin in projections:
            if type(lin.quant_method) is not UnquantizedLinearMethod:
                return False
            if lin.bias is not None or lin.lora is not None:
                return False
            if lin.use_custom_cublas_mm or lin.use_cute_dsl_bf16_gemm:
                return False
            if getattr(lin, "_locality_domain_weight_shards", None) is not None:
                return False
            weight = getattr(lin, "weight", None)
            if weight is None or weight.dim() != 2:
                return False
        wq, wb = self.in_proj_qkvz.weight, self.in_proj_ba.weight
        return wq.dtype == wb.dtype and wq.device == wb.device and wq.shape[1] == wb.shape[1]

    def _refresh_fused_in_proj(self) -> None:
        """Maintain one ``[qkvz | b | pad | a | pad]`` weight for fused BF16 input projections."""
        if not self._fused_in_proj_eligible():
            self._in_proj_fused_weight = None
            return
        wq, wb = self.in_proj_qkvz.weight, self.in_proj_ba.weight
        rows_q = wq.shape[0]
        n_gate = wb.shape[0] // 2
        assert wb.shape[0] == 2 * n_gate, f"in_proj_ba rows {wb.shape[0]} are not [b | a]"
        align = max(1, 32 // wq.element_size())

        def _up(x: int) -> int:
            return -(-x // align) * align

        b_col = _up(rows_q)
        a_col = b_col + _up(n_gate)
        shape = (a_col + _up(n_gate), wq.shape[1])
        fused = self._in_proj_fused_weight
        if (
            fused is None
            or fused.shape != shape
            or fused.dtype != wq.dtype
            or fused.device != wq.device
        ):
            fused = torch.zeros(shape, dtype=wq.dtype, device=wq.device)
            self._in_proj_fused_weight = fused
        slab = fused[:rows_q]
        if wq.data.data_ptr() != slab.data_ptr() or wq.data.stride() != slab.stride():
            slab.copy_(wq.data)
            wq.data = slab
        fused[b_col : b_col + n_gate].copy_(wb.data[:n_gate])
        fused[a_col : a_col + n_gate].copy_(wb.data[n_gate:])
        self._in_proj_qkvz_rows = rows_q
        self._in_proj_b_col = b_col
        self._in_proj_a_col = a_col

    def post_load_weights(self) -> None:
        self.cache_derived_state()

    def _lowm_in_proj(
        self,
        hidden_states: torch.Tensor,
        h_fp8: Optional[torch.Tensor],
        conv: Optional[dict] = None,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """Run fused low-M warp-MMA ``(in_proj_qkvz, in_proj_ba)`` with optional conv1d epilogue."""
        qkvz, ba = self.in_proj_qkvz, self.in_proj_ba
        dispatcher = low_m_gemm_dispatcher(qkvz)
        if (
            dispatcher is None
            or not dispatcher.takes_rows(qkvz, hidden_states.shape[0])
            or not isinstance(qkvz.quant_method, FP8QDQLinearMethod)
            or qkvz.bias is not None
            or ba.bias is not None
            or ba.weight.dtype != torch.bfloat16
            or ba.weight.shape[0] % 8 != 0
            or hidden_states.dim() != 2
            or hidden_states.dtype != torch.bfloat16
        ):
            return None
        input_scale = qkvz.quant_method.get_static_input_scale(qkvz)
        if input_scale is None:
            return None
        act = "fp8" if h_fp8 is not None else "quant"
        m = hidden_states.shape[0]
        if self.fuse_conv1d_into_in_proj and AutoTuner.get().is_tuning_mode:
            dispatcher.apply_fp8(
                hidden_states if h_fp8 is None else h_fp8,
                qkvz.weight,
                qkvz.weight_scale,
                input_scale,
                hidden_states.dtype,
                single_cta_k=True,
            )
        tactic = dispatcher.warp_mma_tactic(
            m,
            qkvz.weight,
            qkvz.weight_scale,
            input_scale,
            quantize=h_fp8 is None,
            single_cta_k=self.fuse_conv1d_into_in_proj,
        )
        if tactic is None:
            return None
        if conv is not None and not conv_supported(
            m, tactic, conv["weight"].shape[0], conv["tokens"]
        ):
            return None
        return low_m_mma_gemm(
            x16=hidden_states,
            x8=h_fp8,
            w_fp8=qkvz.weight,
            weight_scale=qkvz.weight_scale,
            input_scale=input_scale,
            fp8_act=act,
            w_bf16=ba.weight,
            split_out=qkvz.weight.shape[0],
            out_dtype=hidden_states.dtype,
            tactic=tactic,
            tactic_bf16=(tactic[0], 1, tactic[2] if len(tactic) > 2 else 1),
            conv=conv,
        )

    def _compute_tokenwise_inputs(
        self,
        hidden_states: torch.Tensor | Fp8PerTokenQuantizedTensor,
        h_fp8: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.cuda.Event]]:
        """Project activations to ``(mixed_qkv, z, a, b, ba_ready)``.

        ``h_fp8`` carries the same activations quantized to E4M3 with ``in_proj_qkvz``'s static
        input scale while ``in_proj_ba`` stays BF16. When ``in_proj_ba`` runs on the aux stream,
        callers must wait on ``ba_ready`` before reading ``a`` or ``b``; otherwise ``ba_ready``
        is ``None``.
        """
        fused_weight = self._in_proj_fused_weight
        if fused_weight is not None:
            projected = torch.nn.functional.linear(hidden_states, fused_weight)
            num_tokens = projected.shape[0]
            n_gate = self.num_v_heads_per_tp
            mixed_qkv = projected[:, : self.conv_dim_per_tp]
            z = projected[:, self.conv_dim_per_tp : self._in_proj_qkvz_rows].view(
                num_tokens, n_gate, self.head_v_dim
            )
            b = projected[:, self._in_proj_b_col : self._in_proj_b_col + n_gate]
            a = projected[:, self._in_proj_a_col : self._in_proj_a_col + n_gate]
            return mixed_qkv, z, a, b, None
        fused = self._lowm_in_proj(hidden_states, h_fp8) if not is_torch_compiling() else None
        ba_ready = None
        if fused is not None:
            projected_states_qkvz, projected_states_ba = fused
        else:
            qkvz_input = hidden_states
            if h_fp8 is not None and isinstance(self.in_proj_qkvz.quant_method, FP8QDQLinearMethod):
                qkvz_input = h_fp8

            def _compute_projected_states_qkvz():
                return self.in_proj_qkvz(qkvz_input)

            hidden_states_ba = hidden_states
            if isinstance(hidden_states, Fp8PerTokenQuantizedTensor):
                hidden_states_ba = hidden_states.unquantized_hidden_states

            def _compute_projected_states_ba():
                return self.in_proj_ba(hidden_states_ba)

            if h_fp8 is not None and self.mapping.enable_attention_dp:
                projected_states_ba, projected_states_qkvz = maybe_execute_in_parallel(
                    _compute_projected_states_ba,
                    _compute_projected_states_qkvz,
                    self.event_dict[EventType.Main],
                    self.event_dict[EventType.Attention],
                    self.aux_stream,
                    disable_on_compile=True,
                )
            else:
                projected_states_qkvz, projected_states_ba, ba_ready = (
                    maybe_execute_in_parallel_deferred_join(
                        _compute_projected_states_qkvz,
                        _compute_projected_states_ba,
                        self.event_dict[EventType.Main],
                        self.event_dict[EventType.Attention],
                        self.aux_stream,
                        disable_on_compile=True,
                    )
                )

        num_tokens = projected_states_qkvz.shape[0]
        mixed_qkv = projected_states_qkvz[:, : self.conv_dim_per_tp]
        z = projected_states_qkvz[:, self.conv_dim_per_tp :].view(
            num_tokens, self.num_v_heads_per_tp, self.head_v_dim
        )
        b = projected_states_ba[:, : self.num_v_heads_per_tp]
        a = projected_states_ba[:, self.num_v_heads_per_tp :]

        return mixed_qkv, z, a, b, ba_ready

    def _postprocess_gdn_output(
        self,
        attn_out: torch.Tensor,
        z: torch.Tensor,
        all_reduce_params: Optional[AllReduceParams] = None,
    ):
        attn_out = attn_out.reshape(-1, self.head_v_dim)
        if self._out_proj_fp8_per_token and rms_norm_gated_fp8_per_token_eligible(attn_out, z):
            fp8_out, scale = rms_norm_gated_fp8_per_token(
                attn_out, z, self.norm.weight, self.norm.eps
            )
            return self.out_proj(
                Fp8PerTokenQuantizedTensor(fp8_out, scale), all_reduce_params=all_reduce_params
            )
        attn_out = rms_norm_gated_token_major(
            attn_out,
            z,
            self.norm.weight,
            self.norm.eps,
            fp8_scale=self.norm.fp8_scale,
        )
        attn_out = attn_out.view(-1, self.value_dim_per_tp)
        return self.out_proj(attn_out, all_reduce_params=all_reduce_params)

    def _fused_verify_plan(
        self,
        attn_metadata: AttentionMetadata,
        spec_metadata: Optional[SpecMetadata],
        num_rows: int,
    ) -> Optional[FusedVerifyPlan]:
        """Build per-call state for a fused target-verify step, or return ``None``."""
        if (
            not self.fused_verify
            or spec_metadata is None
            or is_torch_compiling()
            or attn_metadata.num_contexts != 0
        ):
            return None
        kv_cache_manager: Any = attn_metadata.kv_cache_manager
        num_decodes = attn_metadata.seq_lens.shape[0]
        if (
            num_decodes == 0
            or kv_cache_manager.gdn_verify_mode is not GDNVerifyMode.CACHED_REPLAY
            or not kv_cache_manager.is_speculative()
            or kv_cache_manager.gdn_replay_partitioned(num_decodes)
        ):
            return None
        draft_token_num = spec_metadata.runtime_draft_len + 1
        replay_metadata = kv_cache_manager.get_replay_state_update_metadata()
        if (
            replay_metadata is None
            or draft_token_num != replay_metadata.replay_step_width
            or num_rows != num_decodes * draft_token_num
        ):
            return None
        layer_cache = kv_cache_manager.mamba_layer_cache(self.layer_idx)
        if layer_cache is None or layer_cache.intermediate_conv_window is None:
            return None
        mamba_metadata = attn_metadata.mamba_metadata
        state_indices = mamba_metadata.state_indices[:num_decodes]
        replay_indices = mamba_metadata.replay_state_indices[:num_decodes]
        if not (
            _FUSED_VERIFY_MIN_TOKENS <= draft_token_num <= _FUSED_VERIFY_MAX_TOKENS
            and replay_metadata.replay_history_size == _FUSED_VERIFY_HISTORY
            and layer_cache.temporal.dtype == torch.bfloat16
            and state_indices.dtype == torch.int32
            and replay_indices.dtype == torch.int32
        ):
            return None
        conv_weight = self.conv1d.weight
        if conv_weight.dim() == 3:
            conv_weight = conv_weight.view(conv_weight.shape[0], conv_weight.shape[2])
        return FusedVerifyPlan(
            kv_cache_manager=kv_cache_manager,
            num_decodes=num_decodes,
            draft_token_num=draft_token_num,
            replay_metadata=replay_metadata,
            layer_cache=layer_cache,
            state_indices=state_indices,
            replay_indices=replay_indices,
            conv_weight=conv_weight,
        )

    def _fused_verify_replay_norm(
        self,
        plan: FusedVerifyPlan,
        mixed_qkv: torch.Tensor,
        z: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
    ) -> torch.Tensor:
        """Run fused replay + gated RMSNorm (+ FP8) on convolved q|k|v rows."""
        layer_cache = plan.layer_cache
        verify = torch.ops.trtllm.gdn_verify
        if (
            0 < self.verify_tcgen05_min_rows <= mixed_qkv.shape[0]
            and plan.draft_token_num == self.verify_tcgen05_tokens
            and self.norm.fp8_scale is not None
        ):
            tcgen05_fn = GDNKernelDispatch.get_verify_tcgen05_fn()
            if tcgen05_fn is not None:
                verify = tcgen05_fn
        return verify(
            mixed_qkv,
            z,
            a,
            b,
            self.A_log,
            self.dt_bias,
            self.norm.weight,
            self.norm.fp8_scale,
            self.norm.eps,
            layer_cache.temporal,
            plan.state_indices,
            layer_cache.old_x,
            layer_cache.old_B,
            layer_cache.old_dt,
            layer_cache.cache_buf_idx,
            layer_cache.prev_num_accepted_tokens,
            plan.replay_indices,
        )

    def _fused_verify_inproj(
        self,
        hidden_states: torch.Tensor,
        h_fp8: Optional[torch.Tensor],
        plan: FusedVerifyPlan,
    ) -> Optional[torch.Tensor]:
        """Run low-M ``in_proj`` with conv1d epilogue followed by fused replay + norm."""
        if low_m_gemm_dispatcher(self.in_proj_qkvz) is None:
            return None
        layer_cache = plan.layer_cache
        res = self._lowm_in_proj(
            hidden_states,
            h_fp8,
            conv=dict(
                weight=plan.conv_weight,
                state=layer_cache.conv,
                slots=plan.state_indices,
                windows=layer_cache.intermediate_conv_window,
                tokens=plan.draft_token_num,
            ),
        )
        if res is None:
            return None
        out_qkvz, out_ba = res
        num_tokens = out_qkvz.shape[0]
        mixed_qkv = out_qkvz[:, : self.conv_dim_per_tp]
        z = out_qkvz[:, self.conv_dim_per_tp :].view(
            num_tokens, self.num_v_heads_per_tp, self.head_v_dim
        )
        b = out_ba[:, : self.num_v_heads_per_tp]
        a = out_ba[:, self.num_v_heads_per_tp :]
        return self._fused_verify_replay_norm(plan, mixed_qkv, z, a, b)

    def _resident_verify_inproj(
        self,
        hidden_states: torch.Tensor,
        h_fp8: Optional[torch.Tensor],
        plan: FusedVerifyPlan,
    ) -> Optional[torch.Tensor]:
        """Run resident-weight FP8 GEMM with conv1d epilogue and aux-stream ``in_proj_ba``."""
        if (
            not self.resident_min_rows
            or h_fp8 is None
            or is_torch_compiling()
            or hidden_states.shape[0] < self.resident_min_rows
        ):
            return None
        qkvz = self.in_proj_qkvz
        if (
            not isinstance(qkvz.quant_method, FP8QDQLinearMethod)
            or qkvz.bias is not None
            or h_fp8.dtype != torch.float8_e4m3fn
            or h_fp8.dim() != 2
            or not h_fp8.is_contiguous()
            or qkvz.weight.dtype != torch.float8_e4m3fn
        ):
            return None
        resident = GDNKernelDispatch.get_resident_fp8_gemm_mod()
        if resident is None:
            return None

        layer_cache = plan.layer_cache
        conv = resident.ConvUpdate(
            weight=plan.conv_weight,
            state=layer_cache.conv,
            slots=plan.state_indices,
            windows=layer_cache.intermediate_conv_window,
            tokens=plan.draft_token_num,
        )
        weight = qkvz.weight
        if plan.conv_weight.shape[0] != self.conv_dim_per_tp or not resident.supports_conv(
            h_fp8, weight, conv
        ):
            return None
        input_scale = qkvz.quant_method.get_static_input_scale(qkvz)
        if input_scale is None:
            return None

        def _qkvz():
            return resident.resident_fp8_gemm(
                h_fp8, weight, input_scale, qkvz.weight_scale, conv=conv
            )

        ba = self.in_proj_ba
        ba_replica = None
        if 0 < self.resident_ba_min_rows <= hidden_states.shape[0] and ba.bias is None:
            inproj_ba_splitk = GDNKernelDispatch.get_inproj_ba_splitk_mod()
            if inproj_ba_splitk is not None and inproj_ba_splitk.supports(hidden_states, ba.weight):
                ba_replica = inproj_ba_splitk.ba_splitk

        def _ba():
            if ba_replica is not None:
                return ba_replica(hidden_states, ba.weight)
            return ba(hidden_states)

        out_qkvz, out_ba, ba_ready = maybe_execute_in_parallel_deferred_join(
            _qkvz,
            _ba,
            self.event_dict[EventType.Main],
            self.event_dict[EventType.Attention],
            self.aux_stream,
            disable_on_compile=True,
        )
        num_tokens = out_qkvz.shape[0]
        mixed_qkv = out_qkvz[:, : self.conv_dim_per_tp]
        z = out_qkvz[:, self.conv_dim_per_tp :].view(
            num_tokens, self.num_v_heads_per_tp, self.head_v_dim
        )
        b = out_ba[:, : self.num_v_heads_per_tp]
        a = out_ba[:, self.num_v_heads_per_tp :]
        if ba_ready is not None:
            ba_ready.wait()
        return self._fused_verify_replay_norm(plan, mixed_qkv, z, a, b)

    def _fused_verify(
        self,
        mixed_qkv: torch.Tensor,
        z: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        ba_ready: Optional[torch.cuda.Event],
        plan: FusedVerifyPlan,
    ) -> torch.Tensor:
        """Run standalone verify conv1d update followed by fused replay + gated RMSNorm."""
        num_decodes = plan.num_decodes
        draft_token_num = plan.draft_token_num
        layer_cache = plan.layer_cache
        block_n, num_warps = _verify_conv_launch(num_decodes, mixed_qkv.shape[-1])
        conv_out = causal_conv1d_update_triton(
            mixed_qkv.reshape(num_decodes, draft_token_num, -1).transpose(1, 2),
            layer_cache.conv,
            self.conv1d.weight,
            self.conv1d.bias,
            self.activation,
            conv_state_indices=plan.state_indices,
            intermediate_conv_window=layer_cache.intermediate_conv_window,
            intermediate_state_indices=_verify_intermediate_state_indices(
                plan.kv_cache_manager, num_decodes, plan.state_indices.device
            ),
            launch_dependent_kernels=True,
            launch_with_pdl_wait=True,
            hoist_x=True,
            _block_n=block_n,
            _num_warps=num_warps,
        )
        mixed_qkv = conv_out.transpose(1, 2).reshape(num_decodes * draft_token_num, -1)
        if ba_ready is not None:
            ba_ready.wait()
        return self._fused_verify_replay_norm(plan, mixed_qkv, z, a, b)

    def forward_decode(
        self,
        conv_states,
        ssm_states,
        query_start_loc_long,
        spec_metadata: Optional[SpecMetadata] = None,
        intermediate_conv_states: Optional[torch.Tensor] = None,
        intermediate_ssm_states: Optional[torch.Tensor] = None,
        is_target_verify: bool = False,
        output: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        dispatch = self._dispatch
        mixed_qkv = kwargs["mixed_qkv"]
        a = kwargs["a"]
        b = kwargs["b"]
        cache_indices = kwargs["cache_indices"]
        num_decodes = kwargs["num_decodes"]

        if is_target_verify:
            assert spec_metadata is not None
            draft_token_num = spec_metadata.runtime_draft_len + 1
            _reject_branching_verify_tree(spec_metadata, draft_token_num)
            layer_cache = kwargs.get("layer_cache")
            verify_mode = kwargs["verify_mode"]
            assert verify_mode is not None
            return dispatch.verify(
                verify_mode=verify_mode,
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                conv_weight=self.conv1d.weight,
                conv_bias=self.conv1d.bias,
                conv_states=conv_states,
                ssm_states=ssm_states,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                state_indices=cache_indices,
                num_decodes=num_decodes,
                draft_token_num=draft_token_num,
                intermediate_conv_states=intermediate_conv_states,
                intermediate_ssm_states=intermediate_ssm_states,
                intermediate_state_indices=kwargs.get("intermediate_state_indices"),
                replay_metadata=kwargs.get("replay_metadata"),
                layer_cache=layer_cache,
                replay_indices=kwargs.get("replay_state_indices_d"),
                replay_is_dummy=kwargs.get("replay_is_dummy"),
                replay_work_items=kwargs.get("replay_work_items"),
                replay_n_writes=kwargs.get("replay_n_writes"),
                use_cached_replay_all_layer_commit=kwargs.get(
                    "use_cached_replay_all_layer_commit", False
                ),
                output=output,
                pdl_wait=True,
                pack_decode_qkv=False,
            )

        mixed_qkv = dispatch.conv_decode(
            mixed_qkv, conv_states, self.conv1d.weight, self.conv1d.bias, cache_indices
        )
        return dispatch.decode_recurrent(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            ssm_states=ssm_states,
            state_indices=cache_indices,
            cu_seqlens_long=query_start_loc_long,
            output=output,
            prefer_direct_launch=False,
        )

    def forward_extend(
        self,
        conv_states,
        ssm_states,
        spec_metadata: Optional[SpecMetadata] = None,
        intermediate_conv_states: Optional[torch.Tensor] = None,
        intermediate_ssm_states: Optional[torch.Tensor] = None,
        is_target_verify: bool = False,
        output: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        dispatch = self._dispatch
        mixed_qkv = kwargs["mixed_qkv"]
        a = kwargs["a"]
        b = kwargs["b"]
        batch_size = kwargs["batch_size"]
        has_initial_states = kwargs.get("has_initial_states_bs")
        if has_initial_states is None:
            has_initial_states = kwargs["has_initial_states"][:batch_size]
        cache_indices = kwargs["cache_indices"]
        query_start_loc = kwargs["query_start_loc"]
        query_start_loc_long = kwargs["query_start_loc_long"]
        num_prefill_tokens = kwargs["num_prefill_tokens"]
        num_decode_tokens = kwargs["num_decode_tokens"]
        state_indices_p = kwargs["state_indices_p"]
        state_indices_d = kwargs["state_indices_d"]
        num_prefill = kwargs["num_prefill"]
        num_decodes = kwargs["num_decodes"]
        state_workspace = kwargs.get("state_workspace")
        cu_seqlens_cpu = kwargs.get("cu_seqlens_cpu")
        inforward_split = kwargs.get("inforward_split")
        g_linear = kwargs.get("g_linear")
        if g_linear is None:
            g_linear = dispatch.prefill_g_is_linear

        decode_recurrent: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
        prefill_inputs = None
        conv_weight = self.conv1d.weight
        conv_bias = self.conv1d.bias

        fused_conv = dispatch.can_use_fused_prefill_conv(
            num_decode_tokens=num_decode_tokens,
            mixed_qkv=mixed_qkv,
            conv_weight=conv_weight,
            conv_states=conv_states,
            query_start_loc=query_start_loc,
            cache_indices=cache_indices,
            has_initial_states=has_initial_states,
        )
        inforward_window = None
        if inforward_split is not None:
            if num_decode_tokens > 0 or is_target_verify:
                raise RuntimeError("In-forward Mamba snapshots need a context-only batch")
            if not (
                fused_conv
                and dispatch.fused_split_copies
                and split_conv_states_ok(conv_states, mixed_qkv, kwargs["inforward_stage"][1])
            ):
                inforward_window = mixed_qkv.index_select(0, inforward_split.conv_win)

        # Mixed prefill + target-verify step: run prefill scan and unified verify separately.
        if num_decode_tokens > 0 and is_target_verify:
            assert spec_metadata is not None
            draft_token_num = spec_metadata.runtime_draft_len + 1
            _reject_branching_verify_tree(spec_metadata, draft_token_num)
            mixed_qkv_p = mixed_qkv[:num_prefill_tokens]
            mixed_qkv_d = mixed_qkv[num_prefill_tokens:]
            a_d = a[num_prefill_tokens:]
            b_d = b[num_prefill_tokens:]
            expected_verify_tokens = num_decodes * draft_token_num
            assert num_decodes > 0, f"GDN verify requires num_decodes > 0, got {num_decodes}"
            assert mixed_qkv_d.shape[0] == expected_verify_tokens, (
                f"GDN verify expected {expected_verify_tokens} mixed_qkv rows "
                f"(num_decodes={num_decodes}, draft_token_num={draft_token_num}), "
                f"got {mixed_qkv_d.shape[0]}"
            )
            assert a_d.shape[0] == expected_verify_tokens, (
                f"GDN verify expected {expected_verify_tokens} gate-a rows, got {a_d.shape[0]}"
            )
            assert b_d.shape[0] == expected_verify_tokens, (
                f"GDN verify expected {expected_verify_tokens} gate-b rows, got {b_d.shape[0]}"
            )
            assert intermediate_conv_states is not None, (
                "GDN verify requires intermediate_conv_states buffer"
            )
            query_start_loc_p = kwargs.get("query_start_loc_p")
            if query_start_loc_p is None:
                query_start_loc_p = query_start_loc[: num_prefill + 1]
            has_initial_states_p = kwargs.get("has_initial_states_p")
            if has_initial_states_p is None:
                has_initial_states_p = has_initial_states[:num_prefill]

            attn_out_prefill = None
            if num_prefill_tokens > 0:
                query_p, key_p, value_p, g_p, beta_p, _ = dispatch.conv_prefill(
                    mixed_qkv=mixed_qkv_p,
                    conv_weight=conv_weight,
                    conv_bias=conv_bias,
                    conv_states=conv_states,
                    has_initial_state=has_initial_states_p,
                    cache_indices=state_indices_p,
                    query_start_loc=query_start_loc_p,
                    a=a[:num_prefill_tokens],
                    b=b[:num_prefill_tokens],
                    A_log=self.A_log,
                    dt_bias=self.dt_bias,
                    g_linear=g_linear,
                    beta_dtype=torch.float32 if dispatch.force_deterministic else b.dtype,
                    scratch=False,
                )
                output_p = output[:, :num_prefill_tokens, :, :] if output is not None else None
                attn_out_prefill = dispatch.prefill_scan(
                    query=query_p,
                    key=key_p,
                    value=value_p,
                    g=g_p,
                    beta=beta_p,
                    ssm_states=ssm_states,
                    state_indices=state_indices_p,
                    cu_seqlens=query_start_loc_long[: num_prefill + 1],
                    num_prefill_tokens=num_prefill_tokens,
                    output=output_p,
                    g_linear=g_linear,
                    state_workspace=state_workspace,
                    cu_seqlens_cpu=cu_seqlens_cpu,
                    pin_plain_kernel=False,
                )

            layer_cache = kwargs.get("layer_cache")
            verify_mode = kwargs["verify_mode"]
            assert verify_mode is not None
            output_d = output[:, num_prefill_tokens:, :, :] if output is not None else None
            attn_out_decode = dispatch.verify(
                verify_mode=verify_mode,
                mixed_qkv=mixed_qkv_d,
                a=a_d,
                b=b_d,
                conv_weight=conv_weight,
                conv_bias=conv_bias,
                conv_states=conv_states,
                ssm_states=ssm_states,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                state_indices=state_indices_d,
                num_decodes=num_decodes,
                draft_token_num=draft_token_num,
                intermediate_conv_states=intermediate_conv_states,
                intermediate_ssm_states=intermediate_ssm_states,
                intermediate_state_indices=kwargs.get("intermediate_state_indices"),
                replay_metadata=kwargs.get("replay_metadata"),
                layer_cache=layer_cache,
                replay_indices=kwargs.get("replay_state_indices_d"),
                replay_is_dummy=kwargs.get("replay_is_dummy"),
                replay_work_items=kwargs.get("replay_work_items"),
                replay_n_writes=kwargs.get("replay_n_writes"),
                use_cached_replay_all_layer_commit=kwargs.get(
                    "use_cached_replay_all_layer_commit", False
                ),
                output=output_d,
                pdl_wait=False,
                pack_decode_qkv=True,
            )
            if output is not None:
                return output
            if attn_out_prefill is None:
                return attn_out_decode
            return torch.cat((attn_out_prefill, attn_out_decode), dim=1)

        if num_decode_tokens > 0:
            mixed_qkv_p = mixed_qkv[:num_prefill_tokens]
            mixed_qkv_d = mixed_qkv[num_prefill_tokens:]
            query_start_loc_p = kwargs.get("query_start_loc_p")
            if query_start_loc_p is None:
                query_start_loc_p = query_start_loc[: num_prefill + 1]
            has_initial_states_p = kwargs.get("has_initial_states_p")
            if has_initial_states_p is None:
                has_initial_states_p = has_initial_states[:num_prefill]
            mixed_qkv_d = dispatch.conv_decode(
                mixed_qkv_d, conv_states, conv_weight, conv_bias, state_indices_d
            )
            assert num_decode_tokens == num_decodes, "mixed decode rows are one token each"
            decode_recurrent = (mixed_qkv_d, a[num_prefill_tokens:], b[num_prefill_tokens:])
            prefill_inputs = dispatch.conv_prefill(
                mixed_qkv=mixed_qkv_p,
                conv_weight=conv_weight,
                conv_bias=conv_bias,
                conv_states=conv_states,
                has_initial_state=has_initial_states_p,
                cache_indices=state_indices_p,
                query_start_loc=query_start_loc_p,
                a=a[:num_prefill_tokens],
                b=b[:num_prefill_tokens],
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                g_linear=g_linear,
            )
        else:
            prefill_inputs = dispatch.conv_prefill(
                mixed_qkv=mixed_qkv,
                conv_weight=conv_weight,
                conv_bias=conv_bias,
                conv_states=conv_states,
                has_initial_state=has_initial_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                a=a,
                b=b,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                g_linear=g_linear,
                use_fused_prefill_conv=fused_conv,
            )
            if inforward_split is not None:
                if fused_conv and inforward_window is None:
                    split_conv_states(
                        conv_states, mixed_qkv, inforward_split, kwargs["inforward_stage"][1]
                    )
                else:
                    assert inforward_window is not None
                    _inforward_split_conv_states(
                        conv_states, inforward_window, inforward_split, kwargs["inforward_stage"][1]
                    )

        assert prefill_inputs is not None
        query, key, value, g, beta, packed = prefill_inputs
        if inforward_split is not None:
            return dispatch.prefill_scan(
                query=query,
                key=key,
                value=value,
                g=g,
                beta=beta,
                ssm_states=ssm_states,
                state_indices=cache_indices,
                cu_seqlens=query_start_loc_long,
                num_prefill_tokens=num_prefill_tokens,
                output=output,
                g_linear=g_linear,
                inforward_split=inforward_split,
                stage_ssm=kwargs["inforward_stage"][0],
            )

        if (
            kwargs.get("scan_state_indices") is not None
            and kwargs.get("scan_cu_seqlens") is not None
        ):
            scan_state_indices = kwargs["scan_state_indices"]
            scan_cu_seqlens = kwargs["scan_cu_seqlens"]
        else:
            scan_state_indices = cache_indices
            scan_cu_seqlens = query_start_loc_long
        output_p = output
        if decode_recurrent is not None:
            layout = kwargs.get("scan_prefill_layout")
            if layout is None:
                layout = _mixed_scan_prefill_layout(
                    num_prefill, scan_state_indices, scan_cu_seqlens
                )
            scan_state_indices, scan_cu_seqlens = layout
            if output is not None:
                output_p = output[:, :num_prefill_tokens]

        core_attn_out = dispatch.prefill_scan(
            query=query,
            key=key,
            value=value,
            g=g,
            beta=beta,
            ssm_states=ssm_states,
            state_indices=scan_state_indices,
            cu_seqlens=scan_cu_seqlens,
            num_prefill_tokens=num_prefill_tokens,
            output=output_p,
            g_linear=g_linear,
            packed=packed,
            state_workspace=state_workspace,
            cu_seqlens_cpu=cu_seqlens_cpu,
        )

        if decode_recurrent is not None:
            mixed_qkv_d, a_d, b_d = decode_recurrent
            decode_slots = kwargs.get("decode_state_indices")
            if decode_slots is None:
                decode_slots = state_indices_d
            elif decode_slots.shape[0] != num_decodes:
                decode_slots = decode_slots[:num_decodes]
            decode_cu_seqlens_long = kwargs.get("decode_cu_seqlens_long")
            attn_out_decode = dispatch.decode_recurrent(
                mixed_qkv=mixed_qkv_d,
                a=a_d,
                b=b_d,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                ssm_states=ssm_states,
                state_indices=decode_slots,
                cu_seqlens_long=decode_cu_seqlens_long
                if decode_cu_seqlens_long is not None
                else query_start_loc_long[num_prefill:] - num_prefill_tokens,
                output=output[:, num_prefill_tokens:] if output is not None else None,
                prefer_direct_launch=True,
            )
            if output is not None:
                return output
            return torch.cat((core_attn_out, attn_out_decode), dim=1)

        return core_attn_out

    def _reset_prefill_states(
        self,
        attn_metadata: AttentionMetadata,
        mamba_metadata,
        ssm_states: torch.Tensor,
        conv_states: torch.Tensor,
        state_indices_p: torch.Tensor,
        has_initial_states_p: torch.Tensor,
    ) -> None:
        """Zero recurrent and conv state for context requests starting without initial state."""
        if torch.cuda.is_current_stream_capturing():
            reset_recurrent_state_rows(
                ssm_states, state_indices_p, has_initial_states_p, conv_states
            )
            return
        if not mamba_metadata.prefill_needs_state_reset:
            return
        if mamba_metadata.state_reset_done:
            return
        kv_cache_manager: Any = attn_metadata.kv_cache_manager
        pools = kv_cache_manager.all_layer_state_pools()
        if pools is None:
            reset_recurrent_state_rows(
                ssm_states, state_indices_p, has_initial_states_p, conv_states
            )
            return
        _reset_gdn_states_all_layers(pools[0], pools[1], state_indices_p, has_initial_states_p)
        mamba_metadata.state_reset_done = True

    def forward(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        mamba_metadata: GDNMambaMetadata,
        spec_metadata: Optional[SpecMetadata] = None,
        all_reduce_params: Optional[AllReduceParams] = None,
        h_fp8: Optional[torch.Tensor] = None,
    ):
        plan = self._fused_verify_plan(attn_metadata, spec_metadata, hidden_states.shape[0])
        if plan is not None:
            fused = self._fused_verify_inproj(hidden_states, h_fp8, plan)
            if fused is None:
                fused = self._resident_verify_inproj(hidden_states, h_fp8, plan)
            if fused is not None:
                return self.out_proj(fused, all_reduce_params=all_reduce_params)

        mixed_qkv, z, a, b, ba_ready = self._compute_tokenwise_inputs(hidden_states, h_fp8)
        if plan is not None:
            fused = self._fused_verify(mixed_qkv, z, a, b, ba_ready, plan)
            return self.out_proj(fused, all_reduce_params=all_reduce_params)
        if ba_ready is not None:
            ba_ready.wait()
        attn_out = mixed_qkv.new_empty(
            (1, mixed_qkv.shape[0], self.num_v_heads_per_tp, self.head_v_dim)
        )

        use_breakable_cuda_graph = not is_torch_compiling() and is_in_breakable_cuda_graph()
        if self.register_to_config and (is_torch_compiling() or use_breakable_cuda_graph):
            maybe_bcg_gdn_custom_op_inplace(mixed_qkv, a, b, self.layer_idx_str, attn_out)
        else:
            attn_out = self.forward_core(
                mixed_qkv,
                a,
                b,
                attn_metadata,
                mamba_metadata,
                spec_metadata=spec_metadata,
                output=attn_out,
            )

        return self._postprocess_gdn_output(attn_out, z, all_reduce_params)

    def prefill_graph_key(self, attn_metadata: AttentionMetadata) -> Optional[tuple]:
        """Return the CUDA graph key for context-only prefill, or ``None`` for eager execution."""
        num_contexts = attn_metadata.num_contexts
        if (
            not self.prefill_graphable
            or num_contexts == 0
            or attn_metadata.seq_lens.shape[0] != num_contexts
        ):
            return None
        mamba_metadata = attn_metadata.mamba_metadata
        layer_cache = attn_metadata.kv_cache_manager.mamba_layer_cache(self.layer_idx)
        split = mamba_metadata.inforward_split
        # Grouped workspace prefill slices cu_seqlens on the host; when a multi-context
        # batch exceeds the bounded state workspace, skip graph capture so different token
        # splits within one token bucket cannot replay stale group slices.
        if (
            split is None
            and num_contexts > 1
            and self._dispatch.prefill_needs_state_workspace
            and num_contexts
            > GDNKernelDispatch.prefill_state_workspace_capacity(
                tuple(layer_cache.temporal.shape[1:])
            )
        ):
            return None
        key = (
            num_contexts,
            mamba_metadata.query_start_loc.data_ptr(),
            mamba_metadata.query_start_loc_long.data_ptr(),
            mamba_metadata.state_indices.data_ptr(),
            mamba_metadata.has_initial_states.data_ptr(),
            layer_cache.conv.data_ptr(),
            layer_cache.temporal.data_ptr(),
        )
        if split is not None:
            key += (split.k, split.num_tail_tokens, split.cu.data_ptr())
        return key

    def _iteration_context(
        self,
        attn_metadata: AttentionMetadata,
        mamba_metadata: GDNMambaMetadata,
        spec_metadata: Optional[SpecMetadata],
        has_layer_cache: bool,
    ) -> GdnIterationContext:
        """Build metadata-derived arguments shared by all GDN layers in one iteration."""
        dispatch = self._dispatch
        num_prefills = attn_metadata.num_contexts
        batch_size = attn_metadata.seq_lens.shape[0]
        num_decodes = batch_size - num_prefills
        num_prefill_tokens = attn_metadata.num_ctx_tokens
        num_decode_tokens = attn_metadata.num_tokens - num_prefill_tokens
        has_initial_states = mamba_metadata.has_initial_states
        state_indices = mamba_metadata.state_indices[:batch_size]
        state_indices_p, state_indices_d = torch.split(state_indices, [num_prefills, num_decodes])
        replay_state_indices_d = mamba_metadata.replay_state_indices[
            num_prefills : num_prefills + num_decodes
        ]
        kv_cache_manager: Any = attn_metadata.kv_cache_manager
        is_target_verify = (
            num_decodes > 0
            and spec_metadata is not None
            and kv_cache_manager.is_speculative()
            and has_layer_cache
        )
        if is_target_verify:
            _reject_branching_verify_tree(spec_metadata, spec_metadata.runtime_draft_len + 1)
        intermediate_state_indices = (
            _verify_intermediate_state_indices(kv_cache_manager, num_decodes, state_indices.device)
            if is_target_verify
            else None
        )
        verify_mode = kv_cache_manager.gdn_verify_mode if is_target_verify else None
        replay_metadata = (
            kv_cache_manager.get_replay_state_update_metadata()
            if verify_mode not in (None, GDNVerifyMode.INTERMEDIATE)
            else None
        )
        if is_target_verify and replay_metadata is None:
            verify_mode = GDNVerifyMode.INTERMEDIATE
        replay_is_dummy = None
        if verify_mode is GDNVerifyMode.MTP_REPLAY:
            dummy_mask = kv_cache_manager.get_replay_dummy_request_mask()
            replay_is_dummy = dummy_mask[num_prefills : num_prefills + num_decodes]
        partitioned_replay = (
            verify_mode is GDNVerifyMode.CACHED_REPLAY
            and kv_cache_manager.gdn_replay_partitioned(num_decodes)
        )
        pass_replay_work_items = partitioned_replay
        use_cached_replay_all_layer_commit = (
            partitioned_replay and kv_cache_manager.use_gdn_cached_replay_all_layer_commit
        )
        decode_state_indices = mamba_metadata.state_indices_decode
        if decode_state_indices is not None:
            decode_state_indices = decode_state_indices[:num_decodes]
        query_start_loc = mamba_metadata.query_start_loc
        query_start_loc_long = mamba_metadata.query_start_loc_long
        query_start_loc_p = scan_state_indices = scan_cu_seqlens = scan_prefill_layout = None
        if num_prefills > 0:
            if query_start_loc is not None:
                query_start_loc_p = query_start_loc[: num_prefills + 1]
            scan_state_indices, scan_cu_seqlens = state_indices, query_start_loc_long
            if scan_cu_seqlens is not None:
                scan_prefill_layout = _mixed_scan_prefill_layout(
                    num_prefills, scan_state_indices, scan_cu_seqlens
                )
        has_initial_states_bs = has_initial_states_p = None
        if has_initial_states is not None:
            has_initial_states_bs = has_initial_states[:batch_size]
            has_initial_states_p = has_initial_states[:num_prefills]
        return GdnIterationContext(
            has_initial_states=has_initial_states,
            has_initial_states_bs=has_initial_states_bs,
            has_initial_states_p=has_initial_states_p,
            cache_indices=state_indices,
            query_start_loc=query_start_loc,
            query_start_loc_p=query_start_loc_p,
            query_start_loc_long=query_start_loc_long,
            batch_size=batch_size,
            num_prefill_tokens=num_prefill_tokens,
            num_decode_tokens=num_decode_tokens,
            state_indices_p=state_indices_p,
            state_indices_d=state_indices_d,
            replay_state_indices_d=replay_state_indices_d,
            num_prefill=num_prefills,
            num_decodes=num_decodes,
            is_target_verify=is_target_verify,
            verify_mode=verify_mode,
            intermediate_state_indices=intermediate_state_indices,
            replay_metadata=replay_metadata,
            replay_work_items=mamba_metadata.replay_work_items[:num_decodes]
            if pass_replay_work_items
            else None,
            replay_n_writes=mamba_metadata.replay_n_writes if pass_replay_work_items else None,
            use_cached_replay_all_layer_commit=use_cached_replay_all_layer_commit,
            replay_is_dummy=replay_is_dummy,
            scan_state_indices=scan_state_indices,
            scan_cu_seqlens=scan_cu_seqlens,
            scan_prefill_layout=scan_prefill_layout,
            decode_cu_seqlens_long=mamba_metadata.arange_long(num_decodes),
            decode_state_indices=decode_state_indices,
            g_linear=dispatch.prefill_g_is_linear,
        )

    def forward_core(
        self,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        attn_metadata: AttentionMetadata,
        mamba_metadata: GDNMambaMetadata,
        spec_metadata: Optional[SpecMetadata] = None,
        output: Optional[torch.Tensor] = None,
    ):
        dispatch = self._dispatch
        layer_cache = attn_metadata.kv_cache_manager.mamba_layer_cache(self.layer_idx)
        conv_states = layer_cache.conv
        ssm_states = layer_cache.temporal

        common = mamba_metadata.gdn_iteration_context
        if common is None:
            common = self._iteration_context(
                attn_metadata, mamba_metadata, spec_metadata, layer_cache is not None
            )
            mamba_metadata.gdn_iteration_context = common
        num_prefills = common.num_prefill
        if num_prefills > 0:
            self._reset_prefill_states(
                attn_metadata,
                mamba_metadata,
                ssm_states,
                conv_states,
                common.state_indices_p,
                common.has_initial_states_p,
            )
        kwargs = common._asdict()
        is_target_verify = kwargs.pop("is_target_verify")
        intermediate_conv_states = (
            layer_cache.intermediate_conv_window if is_target_verify else None
        )
        intermediate_ssm_states = layer_cache.intermediate_ssm if is_target_verify else None
        kwargs["mixed_qkv"] = mixed_qkv
        kwargs["a"] = a
        kwargs["b"] = b
        kwargs["layer_cache"] = layer_cache
        inforward_split = mamba_metadata.inforward_split if num_prefills > 0 else None
        if inforward_split is not None:
            kwargs["inforward_split"] = inforward_split
            kwargs["inforward_stage"] = (
                attn_metadata.kv_cache_manager.inforward_snapshot_stage_views(self.layer_idx)
            )
        if num_prefills > 0:
            state_workspace = dispatch.get_prefill_state_workspace(
                self.model_config, attn_metadata, ssm_states
            )
            if state_workspace is not None and num_prefills > state_workspace[0].shape[0]:
                kwargs["cu_seqlens_cpu"] = _prefill_cu_seqlens_cpu(
                    attn_metadata.seq_lens, num_prefills
                )
            return self.forward_extend(
                conv_states,
                ssm_states,
                spec_metadata=spec_metadata,
                intermediate_conv_states=intermediate_conv_states,
                intermediate_ssm_states=intermediate_ssm_states,
                is_target_verify=is_target_verify,
                output=output,
                state_workspace=state_workspace,
                **kwargs,
            )
        return self.forward_decode(
            conv_states,
            ssm_states,
            spec_metadata=spec_metadata,
            intermediate_conv_states=intermediate_conv_states,
            intermediate_ssm_states=intermediate_ssm_states,
            is_target_verify=is_target_verify,
            output=output,
            **kwargs,
        )
