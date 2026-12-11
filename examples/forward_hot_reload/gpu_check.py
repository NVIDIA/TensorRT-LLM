# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU check: install, swap and restore a forward on a real engine.

Greedy outputs of a warm pass (prefix cache filled by the pass before) are the
reference: a cold pass may pick a different token after a near tie. An identity
candidate must keep them, a zero candidate must change them, and restore must
bring them back; each install runs a cold pass first. Exit 0 on PASS.
"""

import argparse
import hashlib
import json
import sys
import uuid

from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm.executor.rpc import RPCClient
from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig

IDENTITY = b"""
def forward(core, *args, **kwargs):
    return type(core).forward(core, *args, **kwargs)
"""
ZERO = b"""
def forward(core, *args, **kwargs):
    return type(core).forward(core, *args, **kwargs) * 0
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tp", type=int, default=1)
    args = parser.parse_args()

    prefix = "You are a careful assistant. " * 40
    prompts = [f"{prefix}Question {i}: name a prime larger than {10 * i}." for i in range(6)]
    params = SamplingParams(max_tokens=24, temperature=0.0)
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        max_batch_size=8,
        kv_cache_config=KvCacheConfig(enable_block_reuse=True, free_gpu_memory_fraction=0.3),
        cuda_graph_config=CudaGraphConfig(batch_sizes=[1, 2, 4, 8]),
    )
    client = RPCClient(llm._executor.rpc_addr, hmac_key=llm._executor.hmac_key, timeout=900)

    def call(method, **kwargs):
        return getattr(client, method)(**kwargs).remote()

    def generate():
        return [output.outputs[0].token_ids for output in llm.generate(prompts, params)]

    def install(source):
        return call(
            "forward_hot_reload_install",
            source=source,
            sha256=hashlib.sha256(source).hexdigest(),
            operation_id=uuid.uuid4().hex,
        )["state"]

    def warm():
        generate()
        return generate()

    reference = warm()
    checks = {"deterministic": generate() == reference}
    checks["identity"] = install(IDENTITY) == "READY" and warm() == reference
    checks["zero"] = install(ZERO) == "READY" and warm() != reference
    restored = call("forward_hot_reload_restore", operation_id=uuid.uuid4().hex)["state"]
    checks["restore"] = restored == "READY" and warm() == reference
    checks["final"] = call("forward_hot_reload_status")["state"] == "READY"
    ok = all(checks.values())
    print(json.dumps(checks), "PASS" if ok else "FAIL", flush=True)
    client.close()
    llm.shutdown()
    return 0 if ok else 1


# MPI workers re-import this file; only the driver runs the check.
if __name__ == "__main__":
    sys.exit(main())
