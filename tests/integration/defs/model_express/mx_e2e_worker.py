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
"""Run one process role for the ModelExpress donor/receiver E2E test."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import time
from pathlib import Path

from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm.llmapi import KvCacheConfig, MoeConfig

# Eight prompts of distinct lengths (4-12 tokens). Every ID stays below 30000
# so the same probe is valid for TinyLlama (32000-token vocabulary), Mistral,
# and Qwen tokenizers; the leading `1` mirrors a BOS token.
_PROMPT_TOKEN_IDS = (
    (1, 42, 7, 9),
    (1, 17, 23, 5, 11),
    (1, 306, 626, 263, 4086, 1904),
    (1, 450, 4996, 17354, 1701, 29916, 432),
    (1, 3, 4, 5, 6, 7, 8, 9),
    (1, 1724, 338, 278, 7483, 310, 3444, 29973, 13),
    (1, 15043, 3186, 29991, 1128, 526, 366, 2599, 9826, 29973),
    (1, 12, 34, 56, 78, 910, 1112, 1314, 1516, 1718, 1920, 2122),
)
# Greedy tokens generated per prompt; `end_id=-1` keeps every output exactly
# this long so the orchestrator can compare fixed-length token-ID lists.
_MAX_NEW_TOKENS = 32
# Engine limits fit each prompt plus generated tokens in `_MAX_SEQ_LEN`
# and bound each iteration's token budget with `_MAX_NUM_TOKENS`.
_MAX_SEQ_LEN = 128
_MAX_NUM_TOKENS = 256
# A row can add one longer token-ID prompt (`--long-prompt-tokens`) for layers that act only
# on longer sequences, such as a layer that compresses its KV cache once per 128 tokens.
_LONG_PROMPT_MIN_TOKENS = max(len(prompt) for prompt in _PROMPT_TOKEN_IDS) + 1
# The image probe asks each question about each `--image`, so vision-language
# rows also run the vision encoder and multimodal positions on every role.
_IMAGE_PROBE_QUESTIONS = (
    "Describe the image in one sentence.",
    "What colors dominate this image?",
    "List the main objects in this image.",
    "Where could this picture have been taken?",
)
# Image prompts are a few hundred tokens each. Every role uses these same
# limits; with `--exact-token-comparison` every role also runs one prompt at a time.
_IMAGE_MAX_SEQ_LEN = 1024
_IMAGE_MAX_NUM_TOKENS = 4096
_PROBES = ("text", "image")
# Exit status of a receiver whose own transfer self-check failed before any
# accuracy evaluation was attempted.
SELF_CHECK_FAILED_EXIT_CODE = 3
_EVAL_TASKS = ("MMLU", "GSM8K")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", choices=("baseline", "donor", "receiver"), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tp-size", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mx-url")
    parser.add_argument("--ready-file", type=Path)
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--max-serve-seconds", type=float, default=1800.0)
    parser.add_argument(
        "--exact-token-comparison",
        action="store_true",
        help="Use deterministic attention and single-request batches for exact token comparisons",
    )
    parser.add_argument(
        "--probe",
        choices=_PROBES,
        default="text",
        help="Behavioral probe: token-ID text prompts, or image prompts built from --image",
    )
    parser.add_argument(
        "--image",
        action="append",
        default=[],
        type=Path,
        help="Image file for the image probe; repeat for more images",
    )
    parser.add_argument(
        "--long-prompt-tokens",
        type=int,
        help="Add one token-ID prompt of this many tokens to the text probe",
    )
    moe_group = parser.add_argument_group(
        "moe", "MoE settings that every role of one row must share"
    )
    moe_group.add_argument("--moe-ep-size", type=int, default=1)
    moe_group.add_argument("--moe-disable-finalize-fusion", action="store_true")
    parser.add_argument(
        "--model-kwargs",
        type=json.loads,
        help="JSON object of checkpoint config overrides that every role of a row shares",
    )
    eval_group = parser.add_argument_group(
        "eval", "Run an accuracy evaluator on the loaded model instead of the token probe"
    )
    eval_group.add_argument("--eval-task", choices=_EVAL_TASKS)
    eval_group.add_argument("--eval-num-samples", type=int)
    eval_group.add_argument("--eval-dataset-path")
    eval_group.add_argument("--eval-max-input-len", type=int)
    eval_group.add_argument("--eval-max-output-len", type=int)
    eval_group.add_argument("--eval-max-batch-size", type=int, default=32)
    eval_group.add_argument("--eval-kv-fraction", type=float, default=0.6)
    eval_group.add_argument("--eval-random-seed", type=int, default=0)
    eval_group.add_argument("--eval-apply-chat-template", action="store_true")
    eval_group.add_argument("--eval-system-prompt")
    args = parser.parse_args(argv)
    if args.probe == "image":
        if not args.image:
            parser.error("--probe image requires at least one --image")
        if args.eval_task is not None:
            parser.error("--probe image is not supported with --eval-task")
    elif args.image:
        parser.error("--image requires --probe image")
    if args.long_prompt_tokens is not None:
        if args.probe != "text" or args.eval_task is not None:
            parser.error("--long-prompt-tokens requires the text probe")
        if args.long_prompt_tokens < _LONG_PROMPT_MIN_TOKENS:
            parser.error(f"--long-prompt-tokens must be at least {_LONG_PROMPT_MIN_TOKENS}")
    if args.eval_task is not None:
        if args.role == "donor":
            parser.error("--eval-task is not supported for the donor role")
        required = (
            "eval_num_samples",
            "eval_dataset_path",
            "eval_max_input_len",
            "eval_max_output_len",
        )
        absent = [name for name in required if getattr(args, name) is None]
        if absent:
            flags = ", ".join("--" + name.replace("_", "-") for name in absent)
            parser.error(f"--eval-task requires {flags}")
    return args


def _llm_kwargs(args: argparse.Namespace) -> dict[str, object]:
    kwargs: dict[str, object] = {
        "model": args.model,
        "backend": "pytorch",
        "checkpoint_format": "HF" if args.role == "baseline" else "MX",
        "tensor_parallel_size": args.tp_size,
        "dtype": "bfloat16",
        "attn_backend": "TRTLLM",
        # Evaluators feed string prompts and need the tokenizer; the token
        # probe works on token IDs only.
        "skip_tokenizer_init": args.eval_task is None,
        "max_batch_size": len(_PROMPT_TOKEN_IDS),
        "max_num_tokens": _MAX_NUM_TOKENS,
        "max_seq_len": _MAX_SEQ_LEN,
        "kv_cache_config": KvCacheConfig(free_gpu_memory_fraction=0.15),
    }
    if args.long_prompt_tokens is not None:
        # The engine limits also fit the long prompt and its generated tokens.
        long_seq_len = args.long_prompt_tokens + _MAX_NEW_TOKENS
        kwargs.update(
            {
                "max_batch_size": len(_PROMPT_TOKEN_IDS) + 1,
                "max_num_tokens": max(_MAX_NUM_TOKENS, args.long_prompt_tokens),
                "max_seq_len": -(-long_seq_len // _MAX_SEQ_LEN) * _MAX_SEQ_LEN,
            }
        )
    if args.probe == "image":
        # Image prompts are built from text and need the tokenizer and the
        # model's multimodal input processor.
        kwargs.update(
            {
                "skip_tokenizer_init": False,
                "max_batch_size": len(args.image) * len(_IMAGE_PROBE_QUESTIONS),
                "max_num_tokens": _IMAGE_MAX_NUM_TOKENS,
                "max_seq_len": _IMAGE_MAX_SEQ_LEN,
            }
        )
    if args.eval_task is not None:
        # Size the engine for the evaluator instead of the short probe. The
        # donor keeps the probe sizing. SourceIdentity hashes realized tensor
        # shapes, so this only works for families whose parameters and
        # buffers do not depend on engine limits.
        max_seq_len = args.eval_max_input_len + args.eval_max_output_len
        kwargs.update(
            {
                "max_batch_size": args.eval_max_batch_size,
                "max_num_tokens": max(8192, max_seq_len),
                "max_seq_len": max_seq_len,
                "kv_cache_config": KvCacheConfig(free_gpu_memory_fraction=args.eval_kv_fraction),
            }
        )
    if args.model_kwargs:
        kwargs["model_kwargs"] = args.model_kwargs
    if args.moe_ep_size != 1:
        kwargs["moe_expert_parallel_size"] = args.moe_ep_size
    # Collect every `MoeConfig` field first and build the config once, so one
    # MoE flag never replaces the config that another flag set.
    moe_config_fields: dict[str, object] = {}
    if args.moe_disable_finalize_fusion:
        # The CUTLASS FC2+finalize fusion is not deterministic for top-k > 2;
        # the roles of one row must generate identical greedy tokens.
        moe_config_fields["disable_finalize_fusion"] = True
    if moe_config_fields:
        kwargs["moe_config"] = MoeConfig(**moe_config_fields)
    env_overrides = _rank_process_env_overrides(args)
    if env_overrides:
        kwargs["env_overrides"] = env_overrides
    if args.role != "baseline":
        if not args.mx_url:
            raise ValueError("MX donor and receiver roles require --mx-url")
        # ModelExpress checks once for a compatible source and otherwise loads
        # natively; the receiver starts only after donor readiness.
        kwargs["mx_config"] = {"server_url": args.mx_url}
    return kwargs


def _rank_process_env_overrides(args: argparse.Namespace) -> dict[str, str]:
    """Environment for the executor rank processes.

    MPI-spawned ranks inherit only selected `TRTLLM*`/`TLLM*` variables, so
    everything the loaders read must travel through `LLM(env_overrides=...)`.
    The weight-manifest variables apply to every role (the HF baseline too).
    `MX_TRANSFER_LOG_DIR` applies to MX roles only; the MX checkpoint loader
    raises the `modelexpress` logger to INFO when it is set, which is how the
    RDMA completion records reach this process's log.
    `--exact-token-comparison` adds `FORCE_ATTENTION_KERNEL_DETERMINISTIC=1`
    and `FORCE_MULTI_BLOCK_MODE=OFF` for every comparison role.
    """
    overrides: dict[str, str] = {}
    if args.exact_token_comparison:
        overrides["FORCE_ATTENTION_KERNEL_DETERMINISTIC"] = "1"
        overrides["FORCE_MULTI_BLOCK_MODE"] = "OFF"
    manifest_dir = os.environ.get("MX_WEIGHT_MANIFEST_DIR")
    if manifest_dir:
        overrides["MX_WEIGHT_MANIFEST_DIR"] = manifest_dir
        overrides["MX_WEIGHT_MANIFEST_ROLE"] = args.role
    if args.role != "baseline":
        transfer_log_dir = os.environ.get("MX_TRANSFER_LOG_DIR")
        if transfer_log_dir:
            overrides["MX_TRANSFER_LOG_DIR"] = transfer_log_dir
    return overrides


def _self_check_receiver_transfer(tp_size: int) -> None:
    """Abort before spending eval time unless every rank received its shard through MX P2P.

    `MXCheckpointLoader` writes `manifest.transfer.receiver.rank<N>.json` only
    after rank N received its complete shard through P2P, and `LLM(...)`
    returns only after every rank finished loading, so each file either exists
    here or that rank loaded some other way. Problems are printed and the
    process exits with `SELF_CHECK_FAILED_EXIT_CODE` so the orchestrator can
    label the failure; its transfer-evidence and manifest comparisons stay
    authoritative.
    """
    from tensorrt_llm._torch.weight_sharing import (
        WEIGHT_MANIFEST_DIR_ENV,
        load_weight_manifest,
        manifest_file_name,
    )

    manifest_dir = os.environ.get(WEIGHT_MANIFEST_DIR_ENV)
    if not manifest_dir:
        raise ValueError(
            f"The receiver eval role requires {WEIGHT_MANIFEST_DIR_ENV} for its transfer self-check"
        )
    problems: list[str] = []
    for rank in range(tp_size):
        path = Path(manifest_dir) / manifest_file_name("transfer", "receiver", rank)
        if not path.is_file():
            problems.append(f"rank {rank} wrote no MX transfer manifest ({path.name})")
            continue
        try:
            boundary = load_weight_manifest(path).context.get("boundary")
        except (OSError, TypeError, ValueError, KeyError) as error:
            problems.append(f"rank {rank} has an unreadable transfer manifest {path.name}: {error}")
            continue
        if boundary != "receiver_p2p_success":
            problems.append(f"rank {rank} transfer manifest records boundary {boundary!r}")
    if problems:
        entries = sorted(path.name for path in Path(manifest_dir).glob("*"))
        print("MX_ACCURACY_SELF_CHECK_FAILED: " + "; ".join(problems), flush=True)
        print(f"Weight manifest directory {manifest_dir} holds {entries}", flush=True)
        sys.exit(SELF_CHECK_FAILED_EXIT_CODE)


def _long_prompt_token_ids(token_count: int) -> list[int]:
    """Return a fixed prompt of `token_count` token IDs below 30000, like the fixed prompts."""
    return [1] + [(37 * index + 11) % 29000 + 2 for index in range(token_count - 1)]


def _probe_prompts(llm: LLM, args: argparse.Namespace) -> list[object]:
    """Return the probe prompts: token-ID lists, or image prompts for `--probe image`."""
    if args.probe == "text":
        prompts = [list(prompt) for prompt in _PROMPT_TOKEN_IDS]
        if args.long_prompt_tokens is not None:
            prompts.append(_long_prompt_token_ids(args.long_prompt_tokens))
        return prompts
    from tensorrt_llm.inputs import default_multimodal_input_loader

    config = json.loads((Path(args.model) / "config.json").read_text(encoding="utf-8"))
    questions = [question for _image in args.image for question in _IMAGE_PROBE_QUESTIONS]
    images = [str(image) for image in args.image for _question in _IMAGE_PROBE_QUESTIONS]
    return default_multimodal_input_loader(
        tokenizer=llm.tokenizer,
        model_dir=args.model,
        model_type=config["model_type"],
        modality="image",
        prompts=questions,
        media=images,
    )


def _run_eval(llm: LLM, args: argparse.Namespace) -> dict[str, object]:
    """Run the requested `tensorrt_llm.evaluate` task with the reference sampling params."""
    import tensorrt_llm.evaluate as evaluate

    evaluator_cls = getattr(evaluate, args.eval_task)
    evaluator = evaluator_cls(
        dataset_path=args.eval_dataset_path,
        num_samples=args.eval_num_samples,
        random_seed=args.eval_random_seed,
        apply_chat_template=args.eval_apply_chat_template,
        system_prompt=args.eval_system_prompt,
    )
    # Same construction as `accuracy_core.AccuracyTask.evaluate`: greedy by
    # default, prompts truncated to the task's input length.
    sampling_params = SamplingParams(
        max_tokens=args.eval_max_output_len,
        truncate_prompt_tokens=args.eval_max_input_len,
    )
    evaluate_kwargs: dict[str, object] = {}
    if "scores_filter" in inspect.signature(evaluator.evaluate).parameters:
        evaluate_kwargs["scores_filter"] = None
    started = time.perf_counter()
    score = float(evaluator.evaluate(llm, sampling_params=sampling_params, **evaluate_kwargs))
    return {
        "eval_task": args.eval_task,
        "eval_num_samples": args.eval_num_samples,
        "eval_seconds": time.perf_counter() - started,
        "score": score,
        "engine": {
            "max_batch_size": args.eval_max_batch_size,
            "max_seq_len": args.eval_max_input_len + args.eval_max_output_len,
            "max_num_tokens": max(8192, args.eval_max_input_len + args.eval_max_output_len),
            "kv_fraction": args.eval_kv_fraction,
        },
        "sampling": {
            "max_tokens": args.eval_max_output_len,
            "truncate_prompt_tokens": args.eval_max_input_len,
        },
    }


def main() -> None:
    args = _parse_args()
    if args.role == "donor" and (args.ready_file is None or args.stop_file is None):
        raise ValueError("The donor role requires --ready-file and --stop-file")
    if args.role == "donor" and args.max_serve_seconds <= 0:
        raise ValueError("The donor role requires --max-serve-seconds > 0")

    llm_kwargs = _llm_kwargs(args)
    started = time.perf_counter()
    with LLM(**llm_kwargs) as llm:
        load_seconds = time.perf_counter() - started
        if args.eval_task is not None:
            self_check_started = time.perf_counter()
            if args.role == "receiver":
                _self_check_receiver_transfer(args.tp_size)
            eval_payload: dict[str, object] = {
                "role": args.role,
                "tp_size": args.tp_size,
                "load_seconds": load_seconds,
                "self_check_seconds": time.perf_counter() - self_check_started,
            }
            eval_payload.update(_run_eval(llm, args))
            args.output.write_text(json.dumps(eval_payload, indent=2) + "\n", encoding="utf-8")
            print("MX_WORKER_METRICS " + json.dumps(eval_payload), flush=True)
            return

        sampling_params = SamplingParams(
            max_tokens=_MAX_NEW_TOKENS,
            temperature=0.0,
            top_k=1,
            end_id=-1,
            pad_id=0,
        )
        prompts = _probe_prompts(llm, args)
        generate_started = time.perf_counter()
        if args.exact_token_comparison:
            # One request at a time gives every role the same batch shapes, which exact
            # token comparison needs. One call for all prompts leaves the batches to
            # request arrival, which can differ between roles.
            results = [
                result
                for prompt in prompts
                for result in llm.generate([prompt], sampling_params=sampling_params)
            ]
        else:
            results = list(llm.generate(prompts, sampling_params=sampling_params))
        generate_seconds = time.perf_counter() - generate_started
        payload: dict[str, object] = {
            "role": args.role,
            "tp_size": args.tp_size,
            "probe": args.probe,
            "load_seconds": load_seconds,
            "generate_seconds": generate_seconds,
            "max_new_tokens": _MAX_NEW_TOKENS,
            "prompt_count": len(prompts),
            "prompt_lengths": [len(result.prompt_token_ids) for result in results],
            "token_ids": [list(result.outputs[0].token_ids) for result in results],
        }
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        if args.role == "donor":
            assert args.ready_file is not None
            assert args.stop_file is not None
            args.ready_file.write_text("ready\n", encoding="utf-8")
            deadline = time.monotonic() + args.max_serve_seconds
            while not args.stop_file.exists():
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"The stop file {args.stop_file} did not appear within "
                        f"{args.max_serve_seconds}s"
                    )
                time.sleep(0.2)


if __name__ == "__main__":
    main()
