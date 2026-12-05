# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Amazon Ergo's routed-expert output normalization for the NVFP4 benchmark."""

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.moe.fused_moe.routing import DeepSeekV3MoeRoutingMethod
from tensorrt_llm.functional import AllReduceFusionOp, AllReduceStrategy
from tensorrt_llm.mapping import Mapping

from .specs import ModelSpec


class ErgoRoutingMethod(DeepSeekV3MoeRoutingMethod):
    @property
    def requires_separated_routing(self) -> bool:
        # Finalization needs both the selected expert ids and their routing weights.
        return True


@triton.jit
def _norm_combine(
    rows,
    indices,
    ids,
    weights,
    gain,
    out,
    row_stride,
    num_rows,
    offset,
    local_experts,
    eps,
    TOP_K: tl.constexpr,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0, tl.float32)
    for k in tl.static_range(TOP_K):
        slot = token * TOP_K + k
        row = tl.load(indices + slot).to(tl.int64)
        expert = tl.load(ids + slot) - offset
        if (row >= 0) & (row < num_rows) & (expert >= 0) & (expert < local_experts):
            y = tl.load(rows + row * row_stride + col, mask=col < H, other=0).to(tl.float32)
            rms_inv = tl.rsqrt(tl.sum(y * y, axis=0) / H + eps)
            gamma = tl.load(gain + expert * H + col, mask=col < H, other=0)
            w = tl.load(weights + slot).to(tl.float32)
            acc += y * rms_inv * gamma * w
    tl.store(out + token.to(tl.int64) * H + col, acc, mask=col < H)


def _sum_on_group(value: torch.Tensor, group: list[int]) -> torch.Tensor:
    if len(group) == 1:
        return value
    # The native allreduce takes a signed int32 element count.
    max_rows = torch.iinfo(torch.int32).max // value.size(-1)
    if value.size(0) > max_rows:
        result = torch.empty_like(value)
        for start in range(0, value.size(0), max_rows):
            chunk = slice(start, start + max_rows)
            result[chunk].copy_(_sum_on_group(value[chunk], group))
        return result
    return torch.ops.trtllm.allreduce(
        input=value,
        residual=None,
        norm_weight=None,
        scale=None,
        bias=None,
        workspace=None,
        group=group,
        strategy=AllReduceStrategy.NCCL,
        op=AllReduceFusionOp.NONE,
        eps=0.0,
        trigger_completion_at_end=False,
    )[0]


class ErgoPostNormMoE(torch.nn.Module):
    def __init__(self, mapping: Mapping, model: ModelSpec, device: torch.device):
        super().__init__()
        self.mapping = mapping
        self.hidden = model.hidden_size
        self.top_k = model.top_k
        self.eps = model.post_expert_norm_eps
        local_experts = model.num_experts // mapping.moe_ep_size
        self.offset = local_experts * mapping.moe_ep_rank
        # Synthetic, non-uniform gains. A global expert gets the same vector at every EP size.
        experts = torch.arange(self.offset, self.offset + local_experts, device=device)
        channels = torch.arange(self.hidden, device=device)
        gain = 0.875 + ((experts[:, None] * 7 + channels) % 33).float() / 128
        self.register_buffer("gain", gain)

    def finalize_callback(self):
        return self.finalize

    def attach_experts(self, moe):
        self.moe = moe
        return self

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("moe"), name)

    def finalize(
        self,
        *,
        gemm2_output,
        expanded_idx_to_permuted_idx,
        token_selected_slots,
        routing_weights,
        num_tokens,
    ):
        if token_selected_slots is None:
            raise ValueError("Ergo output normalization requires the dispatched expert ids.")
        ids = token_selected_slots.reshape(num_tokens, self.top_k).contiguous()
        index = expanded_idx_to_permuted_idx.reshape_as(ids).contiguous()
        weights = routing_weights.reshape_as(ids).contiguous()
        out = gemm2_output.new_empty((num_tokens, self.hidden))
        # FP32 FC2 partials must be summed before the nonlinear RMSNorm. Bound the
        # temporary [tokens, top_k, hidden] workspace on large prefill inputs.
        tp = self.mapping.moe_tp_size > 1
        chunk = max(1, (32 * 1024**2) // (self.hidden * self.top_k)) if tp else max(1, num_tokens)
        for start in range(0, num_tokens, chunk):
            stop = min(num_tokens, start + chunk)
            rows = gemm2_output
            idx = index[start:stop]
            if tp:
                flat = idx.reshape(-1)
                valid = (flat >= 0) & (flat < rows.size(0))
                if rows.size(0):
                    gathered = rows.index_select(0, flat.clamp(0, rows.size(0) - 1))[
                        :, : self.hidden
                    ]
                    canonical = torch.where(valid[:, None], gathered.float(), 0.0)
                else:
                    canonical = rows.new_zeros((flat.numel(), self.hidden), dtype=torch.float32)
                rows = _sum_on_group(canonical, self.mapping.moe_tp_group)
                idx = torch.arange(flat.numel(), device=rows.device, dtype=torch.int32)
            # In attention DP, ReduceScatter sums over TP replicas as well as EP ranks.
            if tp and self.mapping.enable_attention_dp and self.mapping.moe_tp_rank != 0:
                out[start:stop].zero_()
            else:
                _norm_combine[(stop - start,)](
                    rows,
                    idx,
                    ids[start:stop],
                    weights[start:stop],
                    self.gain,
                    out[start:stop],
                    rows.stride(0),
                    rows.shape[0],
                    self.offset,
                    self.gain.shape[0],
                    self.eps,
                    TOP_K=self.top_k,
                    H=self.hidden,
                    BLOCK=triton.next_power_of_2(self.hidden),
                    num_warps=8,
                )
        return out

    def forward(self, x, router_logits, **kwargs):
        kwargs.update(do_finalize=False, output_dtype=x.dtype, use_dp_padding=False)
        combined = self.moe(x, router_logits, **kwargs)
        if not self.mapping.enable_attention_dp:
            combined = _sum_on_group(combined, self.mapping.moe_ep_group)
        return combined
