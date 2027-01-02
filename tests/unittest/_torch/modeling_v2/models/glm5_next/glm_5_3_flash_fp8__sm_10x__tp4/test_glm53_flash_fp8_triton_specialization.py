# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The FP8 tp4 target's Triton kernels keep one compiled variant across row counts.

Triton specializes an integer argument on its value class (1, a multiple of 16, other) and a
pointer on its 16-byte alignment, so an argument that changes from step to step compiles a new
variant the first time a step brings a new class, while the engine serves. The row counts these
kernels take only bound masks and loops, and the k-pool selection reads one value per program from
its KV-length and request-id rows, which context steps slice at token offsets.
"""

import pytest

from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.attention import (  # noqa: E501
    generation_rows,
    head_major,
    kpool_select,
    latent_values,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.comm import (  # noqa: E501
    sp_collectives,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.norm import (  # noqa: E501
    rms_norm_gated_token_major,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.sampling import (  # noqa: E501
    chain_accept,
    draft_sample,
    padding_rows,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.spec import (  # noqa: E501
    draft_rows,
    window_embedding,
)

pytestmark = pytest.mark.cpu_only

#: (kernel, integer arguments that must not be specialized, pointers whose alignment must not be).
_KERNELS = (
    (sp_collectives._allgather_kernel, {"rows", "num_rows"}, set()),
    (sp_collectives._reducescatter_kernel, {"rows", "num_rows"}, set()),
    (sp_collectives._ffn_gather_kernel, {"rows", "num_rows"}, set()),
    (head_major._absorb_query_kernel, {"rows"}, set()),
    (head_major._saturate_kernel, {"R"}, set()),
    (head_major._quantize_kernel, {"R"}, set()),
    (latent_values._latent_values_kernel, {"R"}, set()),
    (rms_norm_gated_token_major._rms_norm_gated_fwd_multirow_kernel, {"M"}, set()),
    (kpool_select._kpool_select_kernel, set(), {"KV_LENS", "REQUEST_IDS"}),
    (sp_collectives._vocab_gather_kernel, {"rows"}, set()),
    (draft_sample._draft_stats_kernel, {"vocab", "nsplit", "dummy_row"}, {"temps", "slots"}),
    (
        draft_sample._draft_write_kernel,
        {"vocab", "nsplit", "dummy_row", "step_offset", "slot_offset"},
        {"temps", "seeds", "offsets", "slots"},
    ),
    (
        chain_accept._chain_tiles_kernel,
        {"num_draft", "vocab", "num_tiles"},
        {"tokens", "slots", "seeds", "offsets"},
    ),
    (
        chain_accept._chain_finish_kernel,
        {"num_draft", "vocab", "num_tiles"},
        {"tokens", "slots", "seeds", "offsets"},
    ),
    (
        padding_rows._zero_padding_rows_kernel,
        {"first_request", "rows_per_request", "dummy_row", "vocab"},
        {"slots"},
    ),
    (
        draft_rows._step0_rows_kernel,
        {"num_contexts", "num_gens", "width", "num_ctx_tokens"},
        {"seq_lens", "num_accepted", "batch_indices"},
    ),
    (
        draft_rows._next_new_tokens_kernel,
        {"batch", "num_draft", "accepted_stride", "drafts_stride"},
        {"accepted", "batch_indices", "num_accepted", "drafts"},
    ),
    (generation_rows._generation_rows_kernel, {"pages", "table_stride"}, {"kv_lens", "tables"}),
    (window_embedding._window_embedding_kernel, {"hidden"}, {"ids"}),
)


def _jit_function(kernel):
    """The JIT function under any ``triton.heuristics`` / ``triton.autotune`` wrappers."""
    while not hasattr(kernel, "do_not_specialize"):
        kernel = kernel.fn
    return kernel


def _names(jit_function, entries):
    return {jit_function.arg_names[e] if isinstance(e, int) else e for e in entries or ()}


@pytest.mark.parametrize(
    "kernel, unspecialized, unaligned",
    _KERNELS,
    ids=[_jit_function(k).fn.__name__ for k, _, _ in _KERNELS],
)
def test_arguments_that_change_per_step_do_not_select_a_compiled_variant(
    kernel, unspecialized, unaligned
):
    jit_function = _jit_function(kernel)
    assert unspecialized <= _names(jit_function, jit_function.do_not_specialize)
    assert unaligned <= _names(jit_function, jit_function.do_not_specialize_on_alignment)
