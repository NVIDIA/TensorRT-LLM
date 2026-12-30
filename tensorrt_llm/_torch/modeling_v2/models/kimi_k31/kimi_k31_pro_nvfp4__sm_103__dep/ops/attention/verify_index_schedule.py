# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Share one native paged-indexer schedule across narrow five/six-request verification layers."""

import torch

from ....kernels.attention.paged_mqa_schedule import warp_paged_mqa_schedule_into


def refresh_long_verify_schedule(metadata) -> None:
    """Refresh the rank-local, native six-token score schedule before the first MLA layer."""
    if (
        getattr(metadata, "num_contexts", 0) != 0
        or metadata.num_seqs not in (5, 6)
        or metadata.num_sms != 152
        or not metadata.use_cute_dsl_paged_mqa_logits
        or metadata.is_ragged_verify
        or metadata.dsl_kernel_atoms != 1
        or metadata.dsl_expand_factor != 1
        or metadata._indexer_compress_ratio != 1
    ):
        return
    lengths = metadata.gen_indexer_kv_lens_cuda_runtime
    schedule = metadata.scheduler_metadata_buffer
    if (
        lengths is not None
        and lengths.shape == (metadata.num_seqs,)
        and lengths.dtype == torch.int32
        and lengths.is_cuda
        and schedule is not None
        and schedule.shape == (153, 2)
        and schedule.dtype == torch.int32
        and schedule.device == lengths.device
        and schedule.is_contiguous()
    ):
        warp_paged_mqa_schedule_into(lengths, 152, schedule, cap_long_verify=True)
