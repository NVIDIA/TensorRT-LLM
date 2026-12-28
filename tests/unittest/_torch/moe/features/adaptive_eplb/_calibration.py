# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared calibration records for the adaptive EPLB balancer and cache."""

import json

import tensorrt_llm
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb import balancer as module

NUM_SLOTS, EP_SIZE = 16, 4


def _calibration(bucket_fields=None, **identity) -> str:
    """A calibration of buckets of 8 and 16 tokens per GPU for the test balancer."""
    mine = dict(device="NVIDIA GB300", sm=103, sm_count=152, ep_size=EP_SIZE, hosts=1, top_k=2)
    mine.update(nvml_device_lookup="cuda_uuid", num_slots=NUM_SLOTS, tile_rows={"8": 8, "16": 8})
    doc = dict(zip(("schema", "version"), module.CALIBRATION))
    doc.update(identity=dict(dict(mine, tactics={"8": "a", "16": "a"}), **identity))
    doc.update(rates=dict(hbm_bytes_per_s=4e12, fp4_dense_flops_per_s=1e16))
    buckets = [
        dict(tokens=8, scale=0.8, per_active_slot_us=0, route_us=1.5),
        dict(tokens=16, scale=1.1),  # without its own costs: the model's
    ]
    doc.update(buckets=buckets)
    for bucket in buckets:
        bucket.update(bucket_fields or {})
    doc.update(measurement=dict(trtllm_version=tensorrt_llm.__version__))
    return json.dumps(doc)
