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

from typing import TYPE_CHECKING, Optional, cast

import torch

from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
)

from .phased import FmhaParams, PhasedFmha

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.trtllm import (
        TrtllmAttention,
        TrtllmAttentionMetadata,
    )


def generation_rows_uniform(
    q: torch.Tensor,
    metadata: "TrtllmAttentionMetadata",
    num_gen_tokens: Optional[int] = None,
) -> bool:
    """Whether every generation row of a batch carries the same number of query tokens.

    A phased generation library slices the generation tokens into ``num_generations`` equal
    rows. The executor pads linear speculative drafts to ``max_total_draft_tokens``, but a
    request without drafts (speculation disabled for it, or no overlap scheduler) is packed as a
    single-token row, and such a batch can still divide evenly. Rows hold between 1 and
    ``1 + max_total_draft_tokens`` tokens, so an average of either bound proves uniformity
    without touching a tensor; any other average is checked on the host sequence lengths.

    ``num_gen_tokens`` defaults to the tokens of ``q`` after the context tokens (``q`` holds the
    whole batch); pass it when ``q`` holds only the generation phase.
    """
    num_contexts = metadata.num_contexts
    num_generations = metadata.num_generations
    if num_gen_tokens is None:
        num_gen_tokens = q.shape[0] - metadata.num_ctx_tokens
    if num_generations <= 0 or num_gen_tokens <= 0 or num_gen_tokens % num_generations:
        return False
    q_len = num_gen_tokens // num_generations
    if q_len == 1 or q_len == 1 + (getattr(metadata, "max_total_draft_tokens", None) or 0):
        return True
    seq_lens = getattr(metadata, "seq_lens", None)
    if seq_lens is None or seq_lens.device.type != "cpu":
        return False
    gen_lens = seq_lens[num_contexts : num_contexts + num_generations]
    return gen_lens.numel() == num_generations and bool((gen_lens == q_len).all())


class CombinedFmha(PhasedFmha):
    """Combine context and generation implementations for mixed batches.

    With ``whole_batch_context``, the context implementation supports the whole mixed batch
    and serves it alone unless the generation library takes this step's generation rows: they
    must be uniform and ``PhasedFmha.serves_mixed_generation_rows`` must accept them. With a
    ``generation_fallback``, the generation rows the generation library does not take go to it.
    """

    def __init__(self, attn: "TrtllmAttention"):
        super().__init__(attn)
        self._context_impl: Optional[PhasedFmha] = None
        self._generation_impl: Optional[PhasedFmha] = None
        self._generation_fallback: Optional[PhasedFmha] = None
        self._active_generation_impl: Optional[PhasedFmha] = None
        self._whole_batch_context = False

    def set_fmha_impls(
        self,
        context_impl: PhasedFmha,
        generation_impl: PhasedFmha,
        *,
        whole_batch_context: bool = False,
        generation_fallback: Optional[PhasedFmha] = None,
    ) -> None:
        self._context_impl = context_impl
        self._generation_impl = generation_impl
        self._generation_fallback = generation_fallback
        self._active_generation_impl = generation_impl
        self._whole_batch_context = whole_batch_context
        impls = [context_impl, generation_impl]
        if generation_fallback is not None:
            impls.append(generation_fallback)
        self.supports_workspace_reclamation = all(
            impl.supports_workspace_reclamation for impl in impls
        )
        self.REQUIRES_PAGED_KV = any(impl.REQUIRES_PAGED_KV for impl in impls)
        self.NEEDS_BLOCK_EXTENT = any(impl.NEEDS_BLOCK_EXTENT for impl in impls)

    def _get_context_impl(self) -> PhasedFmha:
        if self._context_impl is None:
            raise RuntimeError("CombinedFmha context implementation is not configured.")
        return self._context_impl

    def _get_generation_impl(self) -> PhasedFmha:
        if self._generation_impl is None:
            raise RuntimeError("CombinedFmha generation implementation is not configured.")
        return self._generation_impl

    def forward(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        metadata: "TrtllmAttentionMetadata",
        forward_args: AttentionForwardArgs,
    ) -> None:
        takes_mixed_rows = (
            forward_args.attention_input_type == AttentionInputType.mixed
            and metadata.num_contexts > 0
            and metadata.num_generations > 0
            and generation_rows_uniform(q, metadata)
            and self._get_generation_impl().serves_mixed_generation_rows(metadata)
        )
        if self._whole_batch_context and not takes_mixed_rows:
            self._get_context_impl().forward(q, k, v, metadata, forward_args)
            return
        self._active_generation_impl = self._get_generation_impl()
        if (
            self._generation_fallback is not None
            and forward_args.attention_input_type == AttentionInputType.mixed
            and not takes_mixed_rows
        ):
            self._active_generation_impl = self._generation_fallback
        super().forward(q, k, v, metadata, forward_args)

    def prepare_workspace(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        metadata: "TrtllmAttentionMetadata",
        forward_args: AttentionForwardArgs,
        workspace: torch.Tensor,
    ) -> None:
        context_impl = self._get_context_impl()
        generation_impl = self._get_generation_impl()
        context_impl.prepare_workspace(
            q,
            k,
            v,
            metadata,
            forward_args,
            workspace,
        )
        generation_impl.prepare_workspace(
            q,
            k,
            v,
            metadata,
            forward_args,
            workspace,
        )
        if self._generation_fallback is not None:
            self._generation_fallback.prepare_workspace(
                q,
                k,
                v,
                metadata,
                forward_args,
                workspace,
            )

    def run_context(self, params: FmhaParams) -> None:
        self._get_context_impl().run_context(params)

    def run_generation(self, params: FmhaParams) -> None:
        cast(PhasedFmha, self._active_generation_impl).run_generation(params)
