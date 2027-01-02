# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build an isolated Python overlay and generate the two full worker profiles."""

import ast
import os
import shutil
import sys
from pathlib import Path

import yaml

src = Path(os.environ["K31_SOURCE"]).resolve() / "tensorrt_llm"
wheel = Path(os.environ["K31_WHEEL"])
model = os.environ["K31_MODEL"]
draft = os.environ["K31_DRAFT"]
ctx_host, gen_host = sys.argv[1:]
if not wheel.is_absolute() or not all(Path(p).is_absolute() for p in (model, draft)):
    raise ValueError("Use absolute paths for the installed package and both models.")
out = Path("overlay/tensorrt_llm")
shutil.copytree(src, out, symlinks=True)
if not (out.parent / "triton_kernels").exists():
    (out.parent / "triton_kernels").symlink_to(src.parent / "triton_kernels")


def change(path: str, before: str, after: str) -> None:
    p = out / path
    s = p.read_text()
    if s.count(before) != 1:
        raise ValueError(f"Expected one hook location in {path}")
    s = s.replace(before, after)
    ast.parse(s)
    new = p.with_suffix(".new")
    with new.open("x") as stream:
        stream.write(s)
    new.replace(p)


change(
    "_torch/modules/linear.py",
    "from tensorrt_llm.bindings.BuildInfo import ENABLE_TORCH_DIST_NVLS",
    "from tensorrt_llm.bindings import BuildInfo\n"
    'ENABLE_TORCH_DIST_NVLS = getattr(BuildInfo, "ENABLE_TORCH_DIST_NVLS", False)',
)
serve = "commands/serve.py"
change(
    serve,
    "        if (primary.tensor_parallel_size != 2",
    """        if (primary.tensor_parallel_size == primary.moe_expert_parallel_size == 16
                and primary.pipeline_parallel_size == primary.context_parallel_size == 1
                and primary.modeling_v2 == 'require'
                and primary.speculative_config is not None
                and primary.speculative_config.spec_dec_mode.is_dflash()
                and primary.speculative_config.max_draft_len == 4
                and primary.prefill_cuda_graph_backend == "disabled"
                and primary.lora_config is None and primary.torch_compile_config is None
                and kv is not None and kv.use_kv_cache_manager_v2
                and xfer is not None and xfer.backend == 'NIXL'
                and xfer.transceiver_runtime == 'PYTHON'
                and len(resolved) == 2 and resolved[0].enable_attention_dp
                and resolved[0].role == resolved[1].role
                and resolved[0].max_batch_size == resolved[1].max_batch_size
                and str(primary.model) == os.environ['K31_MODEL']):
            return resolved
        if (primary.tensor_parallel_size != 2""",
)
change(
    serve,
    "        if any(not profile.enable_attention_dp\n               for profile in prepared_profiles):",
    "        if llm_args.get('tensor_parallel_size') != 16 and any(not profile.enable_attention_dp\n"
    "               for profile in prepared_profiles):",
)
change(
    "executor/base_worker.py",
    "        self.engine = create_py_executor(**args)",
    "        import k31_pair\n        self.engine = k31_pair.build(self, create_py_executor, args)",
)
py = "_torch/pyexecutor/"
change(
    py + "py_executor_creator.py",
    "    kv_cache_creator = KvCacheCreator(",
    "    import k31_pair\n"
    "    k31_pair.prepare_other(model_engine, create_py_executor)\n"
    "    kv_cache_creator = KvCacheCreator(",
)
change(
    py + "py_executor.py",
    "    def _event_loop_wrapper(self) -> None:\n",
    "    def _event_loop_wrapper(self) -> None:\n        if hasattr(self, 'k31_go'):\n            self.k31_go.wait()\n",
)
change(
    py + "py_executor.py",
    '        """Bind the validated catalog to this engine before accepting traffic."""',
    """        if hasattr(self, 'k31_go'):
            import k31_pair
            return k31_pair.configure(self, profiles, worker_id)""",
)
change(
    py + "py_executor.py",
    "        change_layout = target.enable_attention_dp != self.enable_attention_dp",
    """        if hasattr(self, 'k31_go'):
            import k31_pair
            return k31_pair.handoff(self, target, epoch, receipt)
        change_layout = target.enable_attention_dp != self.enable_attention_dp""",
)
kimi = "_torch/modeling_v2/models/kimi_k31/"
change(
    kimi + "ops/moe/routed_experts.py",
    "        for name, shape in shapes._asdict().items():",
    "        import k31_pair\n        for name, shape in shapes._asdict().items():",
)
change(
    kimi + "ops/moe/routed_experts.py",
    "nn.Parameter(torch.empty(shape, dtype=EXPERT_WEIGHT_DTYPE), requires_grad=False)",
    "k31_pair.bind(self, name, shape, EXPERT_WEIGHT_DTYPE)",
)
change(
    kimi + "kimi_k31_pro_mxfp4__sm_10x__default/weights.py",
    "    _load_expert_slices(llm, weights, expert_jobs)",
    "    import k31_pair\n    k31_pair.share(expert_jobs)",
)

registry = out / "_torch/custom_ops/cpp_custom_ops.py"
registry.unlink()
registry.symlink_to(wheel / "_torch/custom_ops/cpp_custom_ops.py")
for rel in (
    "deep_ep",
    "deep_gemm",
    "flash_mla",
    "deep_ep_cpp_tllm.cpython-312-aarch64-linux-gnu.so",
    "deep_gemm_cpp_tllm.cpython-312-aarch64-linux-gnu.so",
    "flash_mla_cpp_tllm.cpython-312-aarch64-linux-gnu.so",
    "tensorrt_llm_transfer_agent_binding.cpython-312-aarch64-linux-gnu.so",
    "libs",
    "bindings",
    "bindings.cpython-312-aarch64-linux-gnu.so",
    "include",
    "contracts/engine/v1/_generated",
):
    if not (out / rel).is_symlink() and not (out / rel).exists():
        (out / rel).symlink_to(wheel / rel)

for role in ("ctx", "gen"):
    context = role == "ctx"
    kv = dict(
        avg_seq_len=150000 if context else 140000,
        dtype="fp8",
        tokens_per_block=64,
        enable_block_reuse=context,
        free_gpu_memory_fraction=0.65 if context else 0.90,
        use_kv_cache_manager_v2=True,
    )
    sparse = dict(algorithm="dsa", enable_heuristic_topk=True, gvr_deterministic_topk=True)
    cfg = dict(
        tensor_parallel_size=16,
        moe_expert_parallel_size=16,
        enable_attention_dp=True,
        max_seq_len=1048576,
        modeling_v2="require",
        trust_remote_code=True,
        max_batch_size=8 if context else 32,
        max_num_tokens=16384 if context else 256,
        disable_overlap_scheduler=context,
        print_iter_log=True,
        stream_interval=10 if context else 100,
        num_serve_frontends=1,
        kv_cache_config=kv,
        sparse_attention_config=sparse,
        moe_config={"max_num_tokens": 33024} if context else {},
        cache_transceiver_config=dict(
            backend="NIXL",
            transceiver_runtime="PYTHON",
            kv_cache_bounce_size_mb=0,
            kv_transfer_timeout_ms=600000,
        ),
        speculative_config=dict(
            speculative_model=draft,
            decoding_type="DFlash",
            advanced_sampling_mode="no_topk",
            max_draft_len=4,
            use_rejection_sampling=True,
        ),
    )
    if context:
        sparse["q_split_threshold"] = 1024
        cfg.update(
            prefill_cuda_graph_backend="disabled",
            enable_chunked_prefill=True,
            disable_mm_encoder=True,
            cuda_graph_config=dict(max_batch_size=1),
        )
        kv.update(
            host_cache_size=128 << 30,
            disk_cache_size=512 << 30,
            disk_cache_path=os.environ["K31_LOCAL"] + "/kv",
            disk_prefetch_num_reqs=0,
            block_reuse_config=dict(max_num_turns=4, policy="per_conversation"),
            mamba_state_config=dict(
                additional_snapshot_offsets_from_end=[0],
                additional_snapshot_offsets_from_start=list(range(16384, 36865, 4096)),
            ),
        )
    else:
        cfg.update(
            num_postprocess_workers=4,
            cuda_graph_config=dict(batch_sizes=list(range(1, 17)), enable_padding=True),
        )
    alt = dict(cfg, enable_attention_dp=False)
    alt.pop("num_serve_frontends")
    cfg.update(
        profile_name=role + "-dep16", alternative=[dict(profile_name=role + "-tep16", llm_args=alt)]
    )
    Path(role + ".yaml").write_text(yaml.safe_dump(cfg))
Path("router.yaml").write_text(
    yaml.safe_dump(
        dict(
            hostname="127.0.0.1",
            port=29120,
            model=model,
            context_servers=dict(urls=[ctx_host + ":29111"]),
            generation_servers=dict(urls=[gen_host + ":29112"]),
        )
    )
)
