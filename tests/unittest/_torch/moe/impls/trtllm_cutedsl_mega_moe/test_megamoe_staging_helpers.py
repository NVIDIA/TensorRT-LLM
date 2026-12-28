# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared inputs for MegaMoE staging tests.

This module contains no tests. The ``test_`` prefix lets CBTS find direct importers.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.moe.fused_moe.mega_moe import mega_moe_cute_dsl as mm

IMPL = mm.TrtllmCutedslMegaMoeNvfp4Impl


@pytest.fixture
def preparation_backend(monkeypatch: pytest.MonkeyPatch) -> mm.TrtllmCutedslMegaMoeNvfp4Impl:
    """The backend on CPU tensors, with only quantization and launch endpoints replaced."""

    class Quantize:
        def __call__(self, x, *args, **kwargs):
            return torch.zeros(len(x), 32, dtype=torch.uint8), torch.zeros(
                len(x), 4, dtype=torch.uint8
            )

        def into(self, x, scale, activation, sf, *args):
            activation.zero_()
            sf.zero_()

    def stage(x, scale, activation, sf, ids, weights, out_ids, out_weights, *args):
        activation.zero_()
        sf.zero_()
        out_ids[: len(ids)].copy_(ids)
        out_weights[: len(ids)].copy_(weights)

    monkeypatch.setattr(mm, "_MEGAMOE_PRIME_LADDER", False)
    monkeypatch.setattr(torch.ops.trtllm, "fp4_quantize", Quantize())
    monkeypatch.setattr(torch.ops.trtllm, "megamoe_stage_inputs", stage)
    backend = IMPL.__new__(IMPL)
    torch.nn.Module.__init__(backend)
    for name, value in dict(
        _active_launch_max_tokens=8,
        _active_launch_output_dtype=torch.bfloat16,
        _quantized_into=None,
        _prestaged=None,
        _handed_out_route_staging=None,
        _shared_expert=None,
        _slot_of_expert=None,
        _replicated=False,
        _padding_drop_buckets=set(),
        ep_size=2,
        ep_rank=0,
        tactic_autotune=False,
        _genphase_direct_input_buckets=set(),
        _maxt_buckets=(8, 16),
        max_num_tokens=16,
        _topk_idx_dtype=torch.int64,
        _weights_created=True,
        _symm_providers={16: object()},
        _local_staging_cache={},
        _launch_buffers={},
        dtype=torch.bfloat16,
        hidden_size=64,
        expert_size_per_partition=4,
        intermediate_size_per_partition=32,
        intermediate_size_expand_ratio=2,
        routing_method=SimpleNamespace(experts_per_token=2),
        fc31_input_scale=torch.ones(1),
        fc31_act_scale=None,
        quant_method=SimpleNamespace(cache_derived_state=lambda module: None),
        layer_load_balancer=None,
    ).items():
        setattr(backend, name, value)
    for name, shape in (
        ("mega_fc1_weight", (4, 64, 32)),
        ("mega_fc2_weight", (4, 64, 16)),
        ("mega_fc1_weight_sf", (4, 512)),
        ("mega_fc2_weight_sf", (4, 512)),
    ):
        backend.register_parameter(
            name, torch.nn.Parameter(torch.zeros(shape, dtype=torch.uint8), requires_grad=False)
        )
    for name in ("fc31_alpha", "fc2_alpha", "fc1_norm_const"):
        backend.register_parameter(name, torch.nn.Parameter(torch.ones(4), requires_grad=False))

    def build(**kwargs):
        bucket, dtype = kwargs["launch_max_T"], kwargs["output_dtype"]
        buffers = mm._MegaMoeBuffers(
            activation=torch.zeros(bucket, 32, dtype=torch.uint8),
            activation_sf=torch.zeros(bucket, 4, dtype=torch.uint8),
            topk_idx_local=torch.zeros(bucket, 2, dtype=torch.int64),
            topk_weights=torch.zeros(bucket, 2),
            combine_output=torch.zeros(bucket, 1, 64, dtype=dtype),
            shared_workspace=torch.zeros(1),
            peer_offsets=(0, 0),
        )
        backend._local_staging_cache[
            mm._StagingKey(bucket, 2, 64, str(kwargs["device"]), dtype)
        ] = {}
        return buffers

    backend._build_buffers = build
    backend._stage_inputs = lambda **kwargs: None
    backend._launch_megamoe_kernel = lambda **kwargs: kwargs["combine_output"]
    backend._acquire_buffers(
        top_k=2, hidden=64, device=torch.device("cpu"), output_dtype=torch.bfloat16, launch_max_T=8
    )
    return backend


def _garbage(shape, dtype, generator, device):
    """A buffer of random bytes, as a bucket holds after earlier launches."""
    nbytes = torch.Size(shape).numel() * torch.empty((), dtype=dtype).element_size()
    raw = torch.randint(0, 256, (nbytes,), dtype=torch.uint8, generator=generator)
    return raw.view(dtype).view(shape).to(device)
