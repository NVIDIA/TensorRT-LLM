# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import itertools
import json
import os
from unittest import mock

import numpy as np
import nvtx
import torch
import yaml

from tensorrt_llm._torch.autotuner import AutoTuner, NvMMHConfig, autotune
from tensorrt_llm._torch.modules.multi_stream_utils import with_multi_stream
from tensorrt_llm._torch.nccl_window_graph import (
    nccl_window_graph_capture,
    release_nccl_window_graph_owner,
)
from tensorrt_llm._utils import local_mpi_rank, mpi_rank, mpi_world_size
from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
from tensorrt_llm.logger import logger
from tensorrt_llm.tools.layer_wise_benchmarks import get_calibrator
from tensorrt_llm.tools.layer_wise_benchmarks.engine_runner import (
    EngineRunner,
    merge_llm_args,
    prefix_num_layers,
    select_backend,
    validate_dspark,
)
from tensorrt_llm.tools.layer_wise_benchmarks.mark_utils import mark_ranges
from tensorrt_llm.tools.layer_wise_benchmarks.runner import BalanceMethod, Runner


def comma_separated_ints(s):
    return [int(x) for x in s.split(",")]


def comma_separated_floats(s):
    return [float(x) for x in s.split(",")]


# Parse cmdline
parser = argparse.ArgumentParser()
parser.add_argument("config_path", type=str)
parser.add_argument("--model", type=str, help="Pretrained model name or path")
parser.add_argument(
    "--layer-indices",
    type=comma_separated_ints,
    help="Comma separated indices of layers, should be a contiguous range",
)
parser.add_argument("--run-type", type=str, choices=["CTX", "GEN"])
parser.add_argument(
    "--backend",
    type=str,
    choices=["auto", "layers", "engine"],
    help='How layers are built and run. "layers": call model.model.layers[i] directly.'
    ' "engine": build the first N layers (layer_indices must be 0..N-1) through the serving'
    " executor and replay a generation or eager context step for models without per-layer modules"
    ' (modeling_v2 targets). Default "auto": "engine" with modeling_v2: require on a routed'
    ' architecture, or for an architecture with no built-in model; "layers" otherwise.',
)
parser.add_argument(
    "--llm-args",
    help="Engine backend only: TorchLlmArgs fields merged over the ones derived from these"
    " options (speculative_config, sparse_attention_config, kv_cache_config, ...). A YAML path"
    " on the command line, or a mapping in the config file.",
)
parser.add_argument(
    "--align-kv-pages",
    action=argparse.BooleanOptionalAction,
    default=None,
    help="Seed the active KV pages by logical position for repeated engine GEN comparisons.",
)
parser.add_argument("--scaled-from", type=int)
# KV cache related args
parser.add_argument("--max-batch-size", type=int)
parser.add_argument("--tokens-per-block", type=int)
parser.add_argument("--max-seq-len", type=int)
parser.add_argument(
    "--use-kv-cache-manager-v2", action=argparse.BooleanOptionalAction, default="auto"
)
group = parser.add_mutually_exclusive_group()
group.add_argument("--enable-attention-dp", action="store_true", dest="enable_attention_dp")
group.add_argument("--no-enable-attention-dp", action="store_false", dest="enable_attention_dp")
parser.set_defaults(enable_attention_dp=None)
parser.add_argument("--kv-cache-dtype", type=str, choices=["fp8", "fp8_ds_mla", "nvfp4", "auto"])
parser.add_argument(
    "--mamba-ssm-cache-dtype", type=str, choices=["auto", "float16", "bfloat16", "float32"]
)
parser.add_argument("--kv-pool-headroom", type=int, default=1)
parser.add_argument("--enable-swa-scratch-reuse", action="store_true")
# Model init args
parser.add_argument(
    "--vision-config",
    type=str,
    choices=["none", "checkpoint"],
    help="Which vision tower to build from a composite multimodal checkpoint. Default"
    ' "none": drop it and profile the text decoder layers, which is all this tool runs.',
)
parser.add_argument("--load-format", type=str, choices=["AUTO", "DUMMY"])
parser.add_argument("--max-num-tokens", type=int)
parser.add_argument("--moe-backend", type=str)
# No choices= (same as --moe-backend above): both flags feed MoeConfig.backend,
# whose Literal is the authoritative list. A second list here can only drift.
parser.add_argument("--moe-backend-for-prefill", type=str)
parser.add_argument("--moe-max-num-tokens", type=int)
parser.add_argument(
    "--moe-load-balancer",
    type=str,
    help="MoeConfig.load_balancer: a YAML file path, or a mapping when set in the config"
    " file, e.g. {mode: per_layer_dynamic, num_slots: 408}. Supports per_layer_dynamic"
    " without CUDA graphs, and static standard EPLB (layer_updates_per_iter 0)."
    " Default: no load balancer.",
)
parser.add_argument(
    "--spec-max-draft-len",
    type=int,
    help="Draft tokens per generation step. Required by models whose multi-token verify"
    " path needs cache-manager-allocated speculative buffers (Kimi K3 KDA). Must equal"
    " seq_len_q - 1.",
)
group = parser.add_mutually_exclusive_group()
group.add_argument(
    "--use-low-precision-moe-combine", action="store_true", dest="use_low_precision_moe_combine"
)
group.add_argument(
    "--no-use-low-precision-moe-combine",
    action="store_false",
    dest="use_low_precision_moe_combine",
)
parser.set_defaults(use_low_precision_moe_combine=None)
group = parser.add_mutually_exclusive_group()
group.add_argument("--enable-autotuner", action="store_true", dest="enable_autotuner")
group.add_argument("--no-enable-autotuner", action="store_false", dest="enable_autotuner")
parser.set_defaults(enable_autotuner=None)
group = parser.add_mutually_exclusive_group()
group.add_argument(
    "--enable-autotuner-nvmmh",
    action="store_true",
    dest="enable_autotuner_nvmmh",
    help="Use nvMatmulHeuristics to prune CuTe DSL GEMM/BMM tactics (requires autotuner enabled)",
)
group.add_argument(
    "--no-enable-autotuner-nvmmh",
    action="store_false",
    dest="enable_autotuner_nvmmh",
)
parser.set_defaults(enable_autotuner_nvmmh=None)
group = parser.add_mutually_exclusive_group()
group.add_argument("--use-cuda-graph", action="store_true", dest="use_cuda_graph")
group.add_argument("--no-use-cuda-graph", action="store_false", dest="use_cuda_graph")
parser.set_defaults(use_cuda_graph=None)
# Per iteration args
parser.add_argument("--batch-size", type=comma_separated_ints, dest="batch_size_list")
parser.add_argument("--seq-len-q", type=comma_separated_ints, dest="seq_len_q_list")
parser.add_argument("--seq-len-kv-cache", type=comma_separated_ints, dest="seq_len_kv_cache_list")
parser.add_argument("--balance-method", type=str)
parser.add_argument("--balance-ratio", type=comma_separated_floats, dest="balance_ratio_list")
# Calibration
parser.add_argument("--replay-file-path", type=str)
parser.add_argument("--replay-start-iter", type=int)
parser.add_argument("--replay-stop-iter", type=int)
group = parser.add_mutually_exclusive_group()
group.add_argument("--replay-verify-metadata", action="store_true", dest="replay_verify_metadata")
group.add_argument(
    "--no-replay-verify-metadata", action="store_false", dest="replay_verify_metadata"
)
# Without this the "default on" below is dead code. In a mutually exclusive group
# argparse seeds the dest from the FIRST action's default -- store_true's False --
# so replay_verify_metadata is always a real bool and never None, and passing
# neither flag silently disabled verification instead of enabling it.
parser.set_defaults(replay_verify_metadata=None)
# Schedule
parser.add_argument("--warmup-times", type=int, default=20)
parser.add_argument("--run-times", type=int, default=100)
args = parser.parse_args()
# Load YAML file
with open(args.config_path) as f:
    config = yaml.safe_load(f)
del args.config_path
for k, v in vars(args).items():
    if k.endswith("_list"):
        config_key = k[: -len("_list")]
        if v is None and config_key in config:
            v = config[config_key]
            if isinstance(v, list):
                pass
            elif v is None or isinstance(v, (int, float)):
                v = [v]
            else:
                raise ValueError(f'Config "{config_key}" in YAML should be a value or a list')
            setattr(args, k, v)
    else:
        config_key = k
        if v is None and config_key in config:
            v = config[config_key]
            setattr(args, k, v)
    if config_key in config:
        del config[config_key]
if config:
    raise ValueError(f"Config {','.join(config.keys())} from file are not options")
# Set default values
if args.max_batch_size is None:
    args.max_batch_size = max(args.batch_size_list)
if args.enable_attention_dp is None:
    args.enable_attention_dp = False
if args.kv_cache_dtype is None:
    args.kv_cache_dtype = "auto"
if args.mamba_ssm_cache_dtype is None:
    args.mamba_ssm_cache_dtype = "auto"
if args.vision_config is None:
    args.vision_config = "none"
if args.max_num_tokens is None:
    args.max_num_tokens = args.max_batch_size * max(args.seq_len_q_list)
if args.moe_backend_for_prefill is None:
    # Prefill only fills the KV cache for the GEN measurement, so it just needs a backend
    # that can serve this checkpoint on this GPU, which AUTO resolves.
    args.moe_backend_for_prefill = "AUTO"
if args.use_low_precision_moe_combine is None:
    args.use_low_precision_moe_combine = False
if args.enable_autotuner is None:
    args.enable_autotuner = True
if args.enable_autotuner_nvmmh is None:
    args.enable_autotuner_nvmmh = False
if args.enable_autotuner_nvmmh and not args.enable_autotuner:
    parser.error("enable_autotuner_nvmmh requires autotuner to be enabled")
if args.use_cuda_graph is None:
    args.use_cuda_graph = False
if (args.replay_start_iter is None) != (args.replay_stop_iter is None):
    parser.error("Both --replay-start-iter and --replay-stop-iter must be provided or none")
if args.replay_file_path and os.environ.get("ENABLE_PERFECT_ROUTER") == "expert_ids":
    parser.error(
        "--replay-file-path replays the recorded expert IDs over the ones that"
        " ENABLE_PERFECT_ROUTER=expert_ids substitutes; run the perfect-router arm without it"
    )
if args.replay_verify_metadata is None:
    args.replay_verify_metadata = True
if args.spec_max_draft_len is not None:
    if args.run_type != "GEN":
        parser.error("--spec-max-draft-len only applies to --run-type GEN")
    if args.spec_max_draft_len < 1:
        parser.error("--spec-max-draft-len must be >= 1")
    if args.seq_len_q_list != [args.spec_max_draft_len + 1]:
        parser.error(
            f"--spec-max-draft-len {args.spec_max_draft_len} implies a single seq_len_q"
            f" {args.spec_max_draft_len + 1}, got {args.seq_len_q_list}"
        )
if args.backend is None:
    args.backend = "auto"
if isinstance(args.llm_args, str):
    with open(args.llm_args) as f:
        args.llm_args = yaml.safe_load(f) or {}
elif args.llm_args is None:
    args.llm_args = {}
args.backend = select_backend(args.backend, args.model, args.llm_args)
if args.max_seq_len is None:
    args.max_seq_len = max(args.seq_len_q_list) + max(args.seq_len_kv_cache_list or [0])
    if args.backend == "engine" and args.run_type == "CTX":
        args.max_seq_len += 1
if args.align_kv_pages and (args.backend != "engine" or args.run_type != "GEN"):
    parser.error("align_kv_pages requires engine GEN")
if args.load_format is None:
    # modeling_v2 targets finalize their decode weights while loading them, which DUMMY skips.
    args.load_format = "AUTO" if args.backend == "engine" else "DUMMY"
if args.backend == "engine":
    if args.run_type == "CTX":
        if args.seq_len_kv_cache_list not in (None, [0]):
            parser.error("engine CTX measures uncached prompts only")
        if args.use_cuda_graph or args.llm_args.get("speculative_config"):
            parser.error("engine CTX requires eager mode without speculative decoding")
        args.seq_len_kv_cache_list = [0]
        if args.max_seq_len <= max(args.seq_len_q_list):
            parser.error("engine CTX requires max_seq_len >= seq_len_q + 1 for the output token")
    if args.balance_method is None:
        args.balance_method = "NotModified"
    if args.balance_ratio_list is None:
        args.balance_ratio_list = [None]
    if args.scaled_from is not None or args.balance_method != "NotModified":
        parser.error(
            "the engine backend runs the model as served: no --scaled-from, and"
            " --balance-method NotModified"
        )
    depth = prefix_num_layers(args.layer_indices)
    spec = args.llm_args.get("speculative_config") or {}
    if str(spec.get("decoding_type", "")).lower() == "dspark":
        validate_dspark(args.model, depth, spec.get("max_draft_len", 0), args.seq_len_q_list)
    if not args.use_cuda_graph and args.llm_args.get("cuda_graph_config") is not None:
        parser.error(
            "llm_args.cuda_graph_config is set but use_cuda_graph is false; set use_cuda_graph"
            " (the captured batch sizes come from batch_size) or drop cuda_graph_config"
        )
    needed_tokens = max(args.batch_size_list) * max(args.seq_len_q_list)
    max_num_tokens = args.llm_args.get("max_num_tokens", args.max_num_tokens)
    if max_num_tokens > needed_tokens:
        logger.warning(
            f"Layer-wise benchmarks: max_num_tokens {max_num_tokens} > the {needed_tokens} tokens"
            " measured; the executor autotunes every bucket up to it at startup (minutes for"
            " serving-sized values). Leave max_num_tokens unset unless a larger graph is needed."
        )
elif args.llm_args:
    parser.error("--llm-args applies to the engine backend only")
print(args)

# Speculative decoding shape only: the harness has no sampler, so no drafts are
# ever accepted. This exists so the cache manager allocates the multi-token
# verify buffers (Kimi K3 KDA replay caches) that seq_len_q > 1 needs.
spec_config = None
if args.spec_max_draft_len is not None:
    from tensorrt_llm.llmapi.llm_args import SADecodingConfig

    spec_config = SADecodingConfig(max_draft_len=args.spec_max_draft_len)

# MPI args
rank = mpi_rank()
world_size = mpi_world_size()
local_rank = local_mpi_rank()
torch.cuda.set_device(local_rank)

# Create KV cache manager
mapping = Runner.create_mapping(enable_attention_dp=args.enable_attention_dp)
kv_cache_manager = None
if args.backend == "layers":
    logger.info("Layer-wise benchmarks: Create KV cache manager")
    kv_cache_manager = Runner.create_kv_cache_manager(
        args.model,
        mapping,
        tokens_per_block=args.tokens_per_block,
        max_batch_size=args.max_batch_size,
        max_seq_len=args.max_seq_len,
        kv_cache_dtype=args.kv_cache_dtype,
        mamba_ssm_cache_dtype=args.mamba_ssm_cache_dtype,
        layer_indices=args.layer_indices,
        kv_pool_headroom=args.kv_pool_headroom,
        enable_swa_scratch_reuse=args.enable_swa_scratch_reuse,
        spec_config=spec_config,
        vision_config=args.vision_config,
        use_kv_cache_manager_v2=args.use_kv_cache_manager_v2,
    )
    logger.info("Layer-wise benchmarks: Create KV cache manager  ... Done")
attn_workspace = torch.empty((0,), device="cuda", dtype=torch.int8)

# Create other global objects
AutoTuner.get().clear_cache()
capture_stream = torch.cuda.Stream()
mark_ranges()

# Create runner
logger.info("Layer-wise benchmarks: Create runner")
if args.backend == "engine":
    # The executor builds the KV cache, autotunes and captures the CUDA graphs of
    # batch_size_list; the options above give the defaults, llm_args the rest.
    engine_llm_args = {
        "model": args.model,
        "tensor_parallel_size": mapping.tp_size,
        "moe_expert_parallel_size": mapping.moe_ep_size,
        "enable_attention_dp": mapping.enable_attention_dp,
        "load_format": args.load_format,
        "max_batch_size": args.max_batch_size,
        "max_seq_len": args.max_seq_len,
        "max_num_tokens": args.max_num_tokens,
        "enable_autotuner": args.enable_autotuner,
        "kv_cache_config": {
            "dtype": args.kv_cache_dtype,
            "mamba_ssm_cache_dtype": args.mamba_ssm_cache_dtype,
            "enable_block_reuse": False,
            **({"tokens_per_block": args.tokens_per_block} if args.tokens_per_block else {}),
        },
        **({"moe_config": {"backend": args.moe_backend}} if args.moe_backend else {}),
        "cuda_graph_config": {"batch_sizes": sorted(set(args.batch_size_list))}
        if args.use_cuda_graph
        else None,
    }
    runner = EngineRunner(
        args.model,
        llm_args=TorchLlmArgs(**merge_llm_args(engine_llm_args, args.llm_args)),
        layer_indices=args.layer_indices,
        align_kv_pages=bool(args.align_kv_pages),
    )
    kv_cache_manager = runner.kv_cache_manager
else:
    runner = Runner(
        args.model,
        mapping,
        load_format=args.load_format,
        moe_backend=args.moe_backend,
        layer_indices=args.layer_indices,
        scaled_from=args.scaled_from,
        max_seq_len=args.max_seq_len,
        max_num_tokens=args.max_num_tokens,
        moe_max_num_tokens=args.moe_max_num_tokens,
        kv_cache_dtype=args.kv_cache_dtype,
        mamba_ssm_cache_dtype=args.mamba_ssm_cache_dtype,
        use_low_precision_moe_combine=args.use_low_precision_moe_combine,
        use_cuda_graph=args.use_cuda_graph,
        spec_config=spec_config,
        vision_config=args.vision_config,
        moe_load_balancer=args.moe_load_balancer,
    )
logger.info("Layer-wise benchmarks: Create runner  ... Done")

calibrator = get_calibrator()
if args.replay_file_path:
    calibrator.init(
        "REPLAY",
        args.replay_file_path,
        args.layer_indices,
        replay_verify_metadata=args.replay_verify_metadata,
        mapping=mapping,
    )
    if args.replay_start_iter is None:
        replay_start_iter, replay_stop_iter = calibrator.get_replay_iteration_range()
    else:
        replay_start_iter, replay_stop_iter = args.replay_start_iter, args.replay_stop_iter
        # An inverted window is empty, so the membership check below reports nothing
        # missing and lets it through -- and the replay index at the bottom of this
        # file then divides by (stop - start + 1), which is zero or negative.
        if replay_start_iter > replay_stop_iter:
            parser.error(
                f"--replay-start-iter {replay_start_iter} is past --replay-stop-iter "
                f"{replay_stop_iter}; the window is inclusive on both ends."
            )
        # Check the window before pre_step() indexes into it: a missing iteration
        # otherwise surfaces as a KeyError thousands of lines into an interleaved
        # multi-rank log. Membership, not bounds -- a calibration with a hole
        # satisfies a first/last comparison and still dies at that KeyError.
        missing_count, missing = calibrator.get_missing_replay_iterations(
            replay_start_iter, replay_stop_iter
        )
        if missing_count:
            shown = ", ".join(str(i) for i in missing)
            if missing_count > len(missing):
                shown += f", ... ({missing_count:d} in total)"
            parser.error(
                f"--replay-start-iter/--replay-stop-iter ask for iterations "
                f"[{replay_start_iter}, {replay_stop_iter}], but "
                f"{args.replay_file_path} does not hold {shown}. Pick a window it "
                f"does hold, or drop both flags to take the recorded range, which "
                f"has to be contiguous."
            )
    logger.info(
        f"Layer-wise benchmarks: Replay iteration range [{replay_start_iter}, {replay_stop_iter}]"
    )
    # The replay has to put the same number of tokens through MoE that the calibration
    # recorded, or it profiles different routing and still reports a number. Scoped to
    # the window being replayed: iterations outside it may hold another shape, and
    # those are none of this run's business.
    try:
        recorded_tokens = calibrator.get_replay_token_count(replay_start_iter, replay_stop_iter)
    except ValueError as e:
        # Report it the way the rest of this block does rather than as a traceback:
        # the message names the shapes and the iterations that carry them, which is
        # what the caller has to act on.
        parser.error(f"{args.replay_file_path}: {e}")
    mismatched = [
        (b, s)
        for b in args.batch_size_list
        for s in args.seq_len_q_list
        if b * s != recorded_tokens
    ]
    if mismatched:
        parser.error(
            f"{args.replay_file_path} recorded {recorded_tokens} tokens per "
            f"iteration, but --batch-size/--seq-len-q ask for "
            f"{', '.join(f'{b}x{s}={b * s}' for b, s in mismatched)}. "
            f"seq_len_q > 1 is MTP and also needs --spec-max-draft-len seq_len_q-1."
        )
else:
    calibrator.init("NONE", None, None)
    replay_start_iter, replay_stop_iter = 1, 1  # To avoid None in mathematics
calibrator.maybe_wrap_model(runner.model)

# Autotune
# The engine backend's executor already autotuned in its warmup.
if args.enable_autotuner and args.backend == "layers":
    cache_path = os.getenv("TLLM_AUTOTUNER_CACHE_PATH") or None
    AutoTuner.get().nvmmh_config = NvMMHConfig() if args.enable_autotuner_nvmmh else None
    logger.info(f"Layer-wise benchmarks: Autotuner nvmmh_config={AutoTuner.get().nvmmh_config}")
    AutoTuner.get().setup_distributed_state(mapping)
    # Profile only the buckets the benchmarked shapes map to, not every token-count bucket up
    # to them as a serving warmup does: those are the buckets the runs below look up, and the
    # rest of the sweep would only cover shapes this run never executes.
    with autotune(cache_path=cache_path, skip_dynamic_tuning_buckets=True):
        for batch_size, seq_len_q, seq_len_kv_cache in itertools.product(
            args.batch_size_list, args.seq_len_q_list, args.seq_len_kv_cache_list
        ):
            run_pack = runner.create_run_pack(
                args.run_type,
                batch_size=batch_size,
                request_id_begin=0,
                seq_len_q=seq_len_q,
                seq_len_kv_cache=seq_len_kv_cache,
                kv_cache_manager=kv_cache_manager,
                attn_workspace=attn_workspace,
            )
            run_pack()
else:
    run_pack = runner.create_run_pack(
        args.run_type,
        batch_size=max(args.batch_size_list),
        request_id_begin=0,
        seq_len_q=max(args.seq_len_q_list),
        seq_len_kv_cache=args.seq_len_kv_cache_list[0],
        kv_cache_manager=kv_cache_manager,
        attn_workspace=attn_workspace,
    )
    run_pack()

# Prefill KV cache. The engine backend fills its cache pools with seeded random bytes instead.
if args.run_type == "GEN" and args.backend == "layers":
    logger.info("Layer-wise benchmarks: Create runner for prefill")
    ctx_seq_len_q = max(args.seq_len_kv_cache_list)
    ctx_batch_size = min(
        args.max_batch_size,
        max(1, 20480 // ctx_seq_len_q),
    )
    ctx_attn_workspace = torch.empty((0,), device="cuda", dtype=torch.int8)
    with mock.patch.dict(
        os.environ,
        {"TRTLLM_FORCE_COMM_METHOD": "ALLGATHER"},
        clear=False,
    ):
        ctx_runner = Runner(
            args.model,
            mapping,
            load_format=args.load_format,
            moe_backend=args.moe_backend_for_prefill,
            layer_indices=args.layer_indices,
            scaled_from=args.scaled_from,
            max_seq_len=args.max_seq_len,
            max_num_tokens=ctx_batch_size * ctx_seq_len_q,
            moe_max_num_tokens=16384,
            kv_cache_dtype=args.kv_cache_dtype,
            mamba_ssm_cache_dtype=args.mamba_ssm_cache_dtype,
            use_low_precision_moe_combine=args.use_low_precision_moe_combine,
            use_cuda_graph=False,
            vision_config=args.vision_config,
        )
    logger.info("Layer-wise benchmarks: Create runner for prefill  ... Done")

    logger.info("Layer-wise benchmarks: Prefill KV cache")
    assert ctx_batch_size <= args.max_batch_size
    assert ctx_seq_len_q + 0 <= args.max_seq_len
    num_requests = max(args.batch_size_list)
    for request_id_begin in range(0, num_requests, ctx_batch_size):
        run_pack = ctx_runner.create_run_pack(
            "CTX",
            batch_size=min(ctx_batch_size, num_requests - request_id_begin),
            request_id_begin=request_id_begin,
            seq_len_q=ctx_seq_len_q,
            seq_len_kv_cache=0,
            kv_cache_manager=kv_cache_manager,
            attn_workspace=ctx_attn_workspace,
        )
        run_pack(check=True)
    del ctx_runner
    del ctx_attn_workspace
    logger.info("Layer-wise benchmarks: Prefill KV cache  ... Done")

# Warm up
logger.info("Layer-wise benchmarks: Warmup")
for batch_size, seq_len_q, seq_len_kv_cache, balance_ratio in [
    *itertools.product(
        args.batch_size_list,
        args.seq_len_q_list,
        args.seq_len_kv_cache_list,
        args.balance_ratio_list,
    ),
]:
    assert batch_size <= args.max_batch_size
    assert seq_len_q + seq_len_kv_cache <= args.max_seq_len
    assert batch_size * seq_len_q <= args.max_num_tokens
    run_pack = runner.create_run_pack(
        args.run_type,
        batch_size=batch_size,
        request_id_begin=0,
        seq_len_q=seq_len_q,
        seq_len_kv_cache=seq_len_kv_cache,
        kv_cache_manager=kv_cache_manager,
        attn_workspace=attn_workspace,
    )
    with runner.replace_routing_method_ctx(
        balance_method=BalanceMethod[args.balance_method], balance_ratio=balance_ratio
    ):
        if args.use_cuda_graph:
            capture_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(capture_stream):
                run_pack(check=True)
            torch.cuda.current_stream().wait_stream(capture_stream)
        else:
            # Eager runs warm up on the stream they are timed on: per-layer
            # dynamic EPLB binds its submission stream on first use.
            run_pack(check=True)
torch.cuda.synchronize()
logger.info("Layer-wise benchmarks: Warmup  ... Done")

events = [
    torch.cuda.Event(enable_timing=True) for _ in range(args.warmup_times + args.run_times + 1)
]
[e.record() for e in events]  # Explicitly warmup events because torch is lazy
engine_events = [
    (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
    for _ in range(args.warmup_times + args.run_times)
]
[e.record() for pair in engine_events for e in pair]

# The engine backend's run pack replays the executor's own CUDA graph.
capture_graph = args.use_cuda_graph and args.backend == "layers"
torch.cuda.cudart().cudaProfilerStart()
with nvtx.annotate(f"layer_wise_benchmarks args {json.dumps(args.__dict__)}"):
    pass  # Use `annotate` instead of `mark` to avoid addition lines on the Nsight Systems UI
for batch_size, seq_len_q, seq_len_kv_cache, balance_ratio in itertools.product(
    args.batch_size_list, args.seq_len_q_list, args.seq_len_kv_cache_list, args.balance_ratio_list
):
    # Profile: capture graph and replay it
    problem_spec = {
        "batch_size": batch_size,
        "seq_len_q": seq_len_q,
        "seq_len_kv_cache": seq_len_kv_cache,
        "balance_ratio": balance_ratio,
    }
    with nvtx.annotate(f"layer_wise_benchmarks problem_spec {json.dumps(problem_spec)}"):
        pass
    run_pack = runner.create_run_pack(
        args.run_type,
        batch_size=batch_size,
        request_id_begin=0,
        seq_len_q=seq_len_q,
        seq_len_kv_cache=seq_len_kv_cache,
        kv_cache_manager=kv_cache_manager,
        attn_workspace=attn_workspace,
    )
    with runner.replace_routing_method_ctx(
        balance_method=BalanceMethod[args.balance_method], balance_ratio=balance_ratio
    ):
        run_pack()
        if capture_graph:
            with with_multi_stream(True):
                g = torch.cuda.CUDAGraph()
                # Bind NCCL-window buffers requested during capture to this graph's pool.
                graph_pool = torch.cuda.graph_pool_handle()
                with nccl_window_graph_capture(
                    g, graph_pool, stream=capture_stream, capture_error_mode="global"
                ):
                    run_pack()

        balance_ratio_str = "" if balance_ratio is None else f" balance={balance_ratio:.2g}"
        nvtx_message = f"b={batch_size} s={seq_len_q} past={seq_len_kv_cache}{balance_ratio_str} NP{world_size}"
        calibrator.start()
        for i in range(args.warmup_times + args.run_times):
            events[i].record()
            replay_iter = replay_start_iter + i % (replay_stop_iter - replay_start_iter + 1)
            calibrator.pre_step(replay_iter)
            if args.backend == "engine":
                # Time and mark the replay alone: the engine prepares its inputs on the host first.
                run_pack(events=engine_events[i], nvtx_message=nvtx_message)
                if i > 0:
                    # As the overlap scheduler does: the host runs at most one step ahead.
                    engine_events[i - 1][1].synchronize()
            else:
                with nvtx.annotate(nvtx_message):
                    if capture_graph:
                        g.replay()
                    else:
                        run_pack()
            calibrator.post_step(replay_iter)
        events[-1].record()
        calibrator.stop()
    torch.cuda.synchronize()
    if capture_graph:
        # Hand the pool's NCCL-window buffers back only after the graph is gone.
        g.reset()
        release_nccl_window_graph_owner(graph_pool)

    # Print statistics
    #   Print before `cudaProfilerStop` to ensure messages are included in the profile
    if args.backend == "engine":
        time_list = [start.elapsed_time(stop) for start, stop in engine_events]
        host_list = [start.elapsed_time(stop) for start, stop in zip(events, events[1:])]
        print(
            f"[RANK {rank}]  engine step incl. host input preparation: median"
            f" {np.median(host_list[args.warmup_times :]) * 1000:.1f} (us)"
        )
    else:
        time_list = [start.elapsed_time(stop) for start, stop in zip(events, events[1:])]
    time_list = time_list[args.warmup_times :]
    print(
        f"[RANK {rank}]"
        f"  batch_size {batch_size}"
        f"  seq_len_q {seq_len_q}"
        f"  seq_len_kv_cache {seq_len_kv_cache}"
        + ("" if balance_ratio is None else f"  balance_ratio {balance_ratio:.2g}")
        + f"  mean {np.mean(time_list) * 1000:.1f}"
        f"  median {np.median(time_list) * 1000:.1f}"
        f"  min {np.min(time_list) * 1000:.1f}"
        f"  max {np.max(time_list) * 1000:.1f}"
        f"  P90 {np.percentile(time_list, 90) * 1000:.1f}"
        f"  (us)"
    )
torch.cuda.cudart().cudaProfilerStop()

if args.backend == "engine":
    runner.shutdown()
else:
    runner.shutdown_moe_load_balancer()
