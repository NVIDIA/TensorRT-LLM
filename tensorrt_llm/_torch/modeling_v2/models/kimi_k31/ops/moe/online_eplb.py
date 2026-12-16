# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-chunk decode on the standard native EPLB worker (shared by MXFP4 and NVFP4 DEP)."""

import os
from collections.abc import Callable

import torch

from tensorrt_llm._torch.modules.multi_stream_utils import do_multi_stream

from ...kernels.moe.eplb_counts import ExpertCountAllReduce

#: Opt-in switch (default off): ``1`` (or legacy ``TRTLLM_K31_NV_EPLB_ASYNC_RELEASE=1``) joins
#: a layer's CPU release signal on the next layer's route instead of at release. Read once at
#: ``_register_weight_slots``.
ENV_ASYNC_RELEASE = "TRTLLM_K31_EPLB_ASYNC_RELEASE"
_ENV_ASYNC_RELEASE_ALIAS = "TRTLLM_K31_NV_EPLB_ASYNC_RELEASE"


def async_release_enabled() -> bool:
    for name in (ENV_ASYNC_RELEASE, _ENV_ASYNC_RELEASE_ALIAS):
        raw = os.environ.get(name)
        if raw is not None:
            value = raw.strip()
            if value not in ("", "0", "1"):
                raise ValueError(f"{name} must be 0 or 1, got {value!r}")
            return value == "1"
    return False


class DecodeEplb:
    """Keep the native wait flag and slot output alive across eager forwards."""

    def __init__(
        self,
        balancer,
        ids: torch.Tensor,
        num_slots: int,
        capture_stream: torch.cuda.Stream,
        pool,
        chain: list | None = None,
        order: int = 0,
        store_routed_slots: Callable[[torch.Tensor, torch.Tensor, int], None] | None = None,
    ):
        self.balancer = balancer
        self.handle = balancer.single_layer_load_balancer_ptr
        self.num_slots = num_slots
        if store_routed_slots is None:
            raise ValueError("DecodeEplb requires store_routed_slots callback")
        self._store_routed_slots = store_routed_slots
        self.main = torch.cuda.Event()
        self.aux = torch.cuda.Event()
        # Async release: ``chain`` is shared by the model's decode layers. ``chain[0]`` holds the
        # previous layer's unjoined CPU-signal event; the layers follow in forward (layer index)
        # order, so ``chain[1]`` starts a forward and ``chain[-1]`` ends it.
        self.chain = chain
        self.order = order
        if chain is not None:
            self.updated = torch.cuda.Event()
            self.released = torch.cuda.Event()
            chain.append(self)
            chain[1:] = sorted(chain[1:], key=lambda layer: layer.order)

        # The native wait and router own their outputs. Retain each as a single-node
        # graph for eager execution. Native round-robin arbitration is prefix-stable.
        def capture(fn, *args):
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(pool=pool, capture_error_mode="thread_local")
            try:
                result = fn(*args)
            finally:
                graph.capture_end()
            return graph, result

        with torch.cuda.stream(capture_stream):
            self.eager_wait, self.enabled = capture(
                torch.ops.trtllm.moe_load_balance_wait_gpu_stage, self.handle
            )
            self.eager_route, self.slots = capture(
                torch.ops.trtllm.moe_load_balance_routing, ids[:512], True, self.handle
            )

    def _on_aux(self, fn, signal=False):
        if not do_multi_stream():
            return fn()
        self.main.record()
        with torch.cuda.stream(self.balancer.aux_stream):
            self.main.wait()
            result = fn()
            if signal:
                self.aux.record()
            return result

    def start(self):
        if self.chain is not None and self is self.chain[1]:
            self.chain[0] = None  # nothing pending crosses forwards

        def wait():
            if torch.cuda.is_current_stream_capturing():
                return torch.ops.trtllm.moe_load_balance_wait_gpu_stage(self.handle)
            self.eager_wait.replay()
            return self.enabled

        return self._on_aux(wait, signal=True)

    def route(
        self,
        ids: torch.Tensor,
        dst: torch.Tensor,
        enabled: torch.Tensor,
        allreduce: ExpertCountAllReduce,
    ) -> None:
        if do_multi_stream():
            if self.chain is not None and self.chain[0] is not None:
                self.chain[0].wait()  # the previous layer's CPU signal, long done
                self.chain[0] = None
            self.aux.wait()

        def update():
            counts = self.balancer.local_statistic_tensor
            global_counts = allreduce.from_ids(counts, ids, enabled)
            torch.ops.trtllm.moe_hierarchical_statistic_update(global_counts, enabled, self.handle)
            if self.chain is not None:
                self.updated.record()

        self._on_aux(update)
        if torch.cuda.is_current_stream_capturing():
            slots = torch.ops.trtllm.moe_load_balance_routing(ids, True, self.handle)
        else:
            self.eager_route.replay()
            slots = self.slots[: ids.shape[0]]
        self._store_routed_slots(slots, dst, self.num_slots)

    def release(self) -> None:
        # The worker may move weights as soon as it owns this layer. Join the last
        # weight read with the load-factor update before sending the CPU signal.
        if self.chain is not None and do_multi_stream() and self is not self.chain[-1]:

            def signal():
                torch.ops.trtllm.moe_load_balance_set_cpu_stage(self.handle)
                self.released.record()

            self._on_aux(signal)
            self.updated.wait()
            self.chain[0] = self.released
            return
        self._on_aux(
            lambda: torch.ops.trtllm.moe_load_balance_set_cpu_stage(self.handle), signal=True
        )
        if do_multi_stream():
            self.aux.wait()
