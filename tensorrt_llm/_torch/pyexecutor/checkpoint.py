# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resident checkpoint protection for a fixed, single-node MPI cohort."""

import json
import os
import socket
import threading
import time
import traceback
from contextlib import AbstractContextManager
from dataclasses import fields
from enum import IntEnum
from typing import TYPE_CHECKING

import torch
from mpi4py import MPI

from tensorrt_llm._utils import mpi_comm, set_thread_local_mpi_comm
from tensorrt_llm.checkpoint_format import CheckpointFormat
from tensorrt_llm.executor.checkpoint import (
    CHECKPOINT_REQUIRED_ENV,
    CheckpointContext,
    CheckpointProbeLimits,
    CheckpointProfile,
    CheckpointStep,
    RankCheckpointEvidence,
    checkpoint_digest,
    validate_checkpoint_evidence,
)
from tensorrt_llm.logger import logger
from tensorrt_llm.math_utils import ceil_div

if TYPE_CHECKING:
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

    from .cuda_graph_runner import CUDAGraphRunner
    from .engine.runners.decoder import DecoderRunner
    from .kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from .py_executor import PyExecutor

# Each architecture requires the profile checks documented in checkpoint-lifecycle.md.
_SUPPORTED_MODEL_ARCHITECTURES = frozenset({"Qwen3ForCausalLM"})


class _CheckpointTag(IntEnum):
    ACTION = 0
    ACK = 1
    CLOSE = 2
    CLOSE_ACK = 3


_ACK_POLL_SECONDS = 0.01
_CLOSE_TIMEOUT_SECONDS = 5.0
_MAX_RANK_HISTORY = 256


def _resident_graph_inventory(runner: "CUDAGraphRunner") -> dict:
    """Record the resident bindings for every warmed key, not only the probed key."""
    from torch.utils._pytree import tree_map_only

    def tensor_binding(tensor: torch.Tensor) -> tuple:
        return (tensor.data_ptr(), tuple(tensor.shape), tuple(tensor.stride()), str(tensor.dtype))

    result = {}
    for key, graph in runner.graphs.items():
        metadata = runner.graph_metadata[key]
        result[repr(key)] = {
            "graph": id(graph),
            "pool": graph.pool(),
            "output": (
                id(runner.graph_outputs[key]),
                tree_map_only(torch.Tensor, tensor_binding, runner.graph_outputs[key]),
            ),
            "metadata": {
                name: (id(owner), runner._snapshot_graph_tensor_ptrs(owner))
                for name in ("attn_metadata", "spec_metadata")
                if (owner := metadata[name]) is not None
            },
        }
    return {
        "keys": result,
        "shared_inputs": {
            name: tensor_binding(tensor) for name, tensor in runner.shared_static_tensors.items()
        },
    }


def _resident_tp1_kv_inventory(manager: "KVCacheManagerV2", padding_ids: set[int]) -> dict:
    """Check the parked GPU-only manager and copy its live slot assignments.

    TP2 needs a separate check that a mismatch on one rank blocks the whole cohort.

    Args:
        manager: Resident V2 manager after the scheduler and copies have drained.
        padding_ids: Internal requests retained by the warmed graph runner.

    Returns:
        Rows, slots, guard pages and pool occupancy for restore, validation end and activation.

    Raises:
        RuntimeError: If backing, owners, rows, live pages or guard pages are invalid,
            or the no-reuse pool has evictable pages.
    """
    from tensorrt_llm.runtime.kv_cache_manager_v2 import GPU_LEVEL

    from .kv_cache.kv_cache_manager_v2 import _GUARD_PAGE_REQUEST_ID, BAD_PAGE_INDEX

    if not manager.impl.is_memory_ready():
        raise RuntimeError("Resident KV backing is not ready.")
    guards = {
        layer: page
        for layer in manager.layer_offsets
        if (page := manager.guard_page_index(layer)) is not None
    }
    expected = padding_ids | ({_GUARD_PAGE_REQUEST_ID} if guards else set())
    mapper = manager.index_mapper
    if expected != manager.kv_cache_map.keys() or mapper.size() != len(expected):
        raise RuntimeError("Resident KV owners do not match the graph and scheduler.")

    bindings = []
    rows = set()
    for request_id in sorted(expected):
        cache = manager.kv_cache_map[request_id]
        row = mapper.get_index(request_id)
        owner = f"Resident KV owner {request_id} (row {row})"
        if cache.id != request_id:
            raise RuntimeError(f"{owner} has cache ID {cache.id}.")
        if not cache.is_active:
            raise RuntimeError(f"{owner} is inactive.")
        if cache.num_committed_tokens != 0:
            raise RuntimeError(f"{owner} has committed tokens.")
        if not 0 <= cache.history_length <= cache.capacity:
            raise RuntimeError(f"{owner} has an invalid history length.")
        if not 1 <= cache.beam_width <= manager.max_beam_width:
            raise RuntimeError(f"{owner} has an invalid beam width.")
        if cache.num_blocks != ceil_div(cache.capacity, manager.tokens_per_block):
            raise RuntimeError(f"{owner} has an invalid block count.")
        if not 0 <= row < mapper.size() + mapper.num_free_slots():
            raise RuntimeError(f"{owner} has an out-of-range scheduler row.")
        if row in rows:
            raise RuntimeError(f"{owner} shares a scheduler row.")
        # Batch members bind their page tables to the Batch, not the manager's host rows.
        if cache.batch_row is not None:
            raise RuntimeError(f"{owner} uses a Batch-owned page table.")
        rows.add(row)
        slots = []
        for group in range(manager.num_pools):
            stale_start, stale_end = manager._stale_block_range(group, cache.history_length)
            for beam in range(cache.beam_width):
                # The cached table can alias mutable, padded host storage. The reference
                # reads actual page holders; neither padding nor a borrowed view is evidence.
                owned = tuple(cache.get_aggregated_page_indices(group, beam))
                table = cache.get_base_page_indices(group, beam)
                host_row = manager.host_kv_cache_block_offsets[
                    group, row * manager.max_beam_width + beam, 0
                ]
                location = f"{owner}, group {group}, beam {beam}"
                if (
                    len(owned) != cache.num_blocks
                    or tuple(table[: cache.num_blocks]) != owned
                    or tuple(host_row[: cache.num_blocks].tolist()) != owned
                ):
                    raise RuntimeError(f"{location}: page table disagrees with owned slots.")
                for ordinal, slot in enumerate(owned):
                    if slot == BAD_PAGE_INDEX and not stale_start <= ordinal < stale_end:
                        raise RuntimeError(f"{location}: missing live page at block {ordinal}.")
                slots.append(owned)
        bindings.append(
            (request_id, row, cache.capacity, cache.history_length, cache.beam_width, slots)
        )
    for layer, page in guards.items():
        # The attention backend consumes layer-scaled guard indices, not raw native slots.
        indices = manager.get_batch_cache_indices([_GUARD_PAGE_REQUEST_ID], layer_idx=layer)[0]
        if page != next((slot for slot in indices if slot != BAD_PAGE_INDEX), None):
            raise RuntimeError("Resident KV guard does not reference its reserved page.")
    stats = manager.get_storage_statistics(GPU_LEVEL)
    if any(pool.evictable for pool in stats):
        raise RuntimeError("Resident GPU-only KV without reuse still has evictable pages.")
    return {
        "bindings": bindings,
        "guards": guards,
        "occupancy": [(pool.total, pool.free) for pool in stats],
    }


def _checkpoint_configuration(args: "TorchLlmArgs") -> tuple[dict, dict]:
    """Separate shared settings from resolved rank-local capacity.

    Args:
        args: Final engine arguments after native memory budgeting.

    Returns:
        Detached shared configuration and local capacity. Both participate in
        profile identity, but only shared settings must match across ranks.
    """
    from transformers import PreTrainedTokenizerFast

    from tensorrt_llm.tokenizer import TransformersTokenizer

    for name in ("checkpoint_loader", "batched_logits_processor", "post_processor_hook"):
        if getattr(args, name, None) is not None:
            raise ValueError(f"Checkpoint profile does not support runtime field {name}.")
    tokenizer = args.tokenizer
    tokenizer_identity = tokenizer
    if tokenizer is not None and not isinstance(tokenizer, str):
        if type(tokenizer) is not TransformersTokenizer or not isinstance(
            tokenizer.tokenizer, PreTrainedTokenizerFast
        ):
            raise ValueError(
                "Checkpoint profile requires a standard fast tokenizer or no tokenizer."
            )
        native = tokenizer.tokenizer
        tokenizer_identity = {
            "class": f"{type(native).__module__}.{type(native).__qualname__}",
            "backend": json.loads(native.backend_tokenizer.to_str()),
            "special_tokens": native.special_tokens_map,
            "chat_template": native.chat_template,
        }
    shared = args.model_dump(mode="json", exclude={"env_overrides", "tokenizer"})
    shared["tokenizer"] = tokenizer_identity
    local = {"max_gpu_total_bytes": shared["kv_cache_config"].pop("max_gpu_total_bytes")}
    return shared, local


class NativeCheckpoint:
    """Own a persistent scheduler park and evidence on each MPI rank.

    Construct collectively on the final executor's startup thread, before any
    event loop starts. The dedicated communicator is not an MPI failure domain.
    The supervisor must remain outside the worker job's effective abort scope.
    """

    _validation_runner: "CUDAGraphRunner | None" = None

    def __init__(self, engine: "PyExecutor") -> None:
        """Resolve the cohort and reject unsupported resource owners collectively.

        Args:
            engine: Warmed final PyExecutor, with worker threads not yet started.

        Raises:
            RuntimeError: If any rank has an unsupported owner or configuration.
        """
        self.engine = engine
        self.session_id: str | None = None
        self._source_session_id: str | None = None
        self._parked: AbstractContextManager | None = None
        self._baseline: dict | None = None
        self._command_lock = threading.Lock()
        self._stop = threading.Event()
        self._listener: threading.Thread | None = None
        self._close_complete = False
        self._failed = False
        self._phase: CheckpointStep | None = None
        self._validation_replays = 0
        self._completed: dict[tuple[str, str], tuple[str, dict]] = {}
        self._pending_sends: list = []
        self._pending_close_acks: set[int] | None = None
        if engine._disable_mpi:
            raise RuntimeError("Checkpoint lifecycle currently requires MPI.")
        self._comm = mpi_comm().Dup() if engine.dist.world_size > 1 else None
        local = {"rank": engine.dist.rank, "host": socket.gethostname(), "error": None}
        try:
            if self._comm is not None and MPI.Query_thread() < MPI.THREAD_MULTIPLE:
                raise RuntimeError("Multi-rank checkpoint listeners require MPI_THREAD_MULTIPLE.")
            self._check_profile()
            local["device"] = str(torch.cuda.get_device_properties(engine.device_id).uuid)
            local["model"] = type(engine.model_engine.model).__name__
            args, local["capacity"] = _checkpoint_configuration(engine.llm_args)
            local["probe_limits"] = CheckpointProbeLimits(
                vocab_size=engine.model_engine.model.model_config.pretrained_config.vocab_size,
                max_seq_len=engine.max_seq_len,
                max_input_len=engine.max_input_len,
                max_num_tokens=engine.max_num_tokens,
                chunked_prefill=engine.llm_args.enable_chunked_prefill,
            ).model_dump()
            args["probe_limits"] = local["probe_limits"]
            local["profile"] = checkpoint_digest(args)
            self._resident_decoder()
        except Exception as exc:
            # Every rank must reach the startup agreement even on a local probe failure.
            local["error"] = str(exc)
        cohort = self._comm.allgather(local) if self._comm is not None else [local]
        if (
            any(item["error"] is not None for item in cohort)
            or len({item["host"] for item in cohort}) != 1
            or sorted(item["rank"] for item in cohort) != list(range(engine.dist.world_size))
        ):
            raise RuntimeError(f"Unsupported checkpoint cohort: {cohort}")
        if len({item["profile"] for item in cohort}) != 1:
            raise RuntimeError("MPI ranks resolved different checkpoint configurations.")
        self.profile = CheckpointProfile(
            profile_digest=checkpoint_digest(
                {
                    "shared": local["profile"],
                    "rank_capacities": [item["capacity"] for item in cohort],
                }
            ),
            cohort_digest=checkpoint_digest(cohort),
            ranks=list(range(engine.dist.world_size)),
            probe_limits=local["probe_limits"],
        )
        self._host = local["host"]
        self._device_uuid = local["device"]

    def _start_observing_replays(self) -> None:
        self._validation_replays = 0
        runner = self.engine.model_engine.cuda_graph_runner
        runner.register_pre_replay_hook(self._observe_replay)
        self._validation_runner = runner

    def _stop_observing_replays(self) -> None:
        if self._validation_runner is not None:
            self._validation_runner.unregister_pre_replay_hook(self._observe_replay)
            self._validation_runner = None

    def _observe_replay(
        self, key: object, num_tokens: int, static_tensors: dict, current_inputs: dict
    ) -> None:
        """Count actual graph submissions during the private validation window.

        Args:
            key: Graph selected by the existing runner.
            num_tokens: Token count for this replay.
            static_tensors: Runner-owned captured inputs, not modified here.
            current_inputs: Current generation inputs, not modified here.
        """
        if self._phase == CheckpointStep.VALIDATION_START:
            self._validation_replays += 1

    def _check_profile(self) -> None:
        """Prove absence of unqualified owners, rather than infer it from idleness."""
        from tensorrt_llm._torch.distributed import ops
        from tensorrt_llm._torch.memory.monitor.settings import full_mode_in

        from .kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
        from .resource_manager import ResourceManagerType

        engine = self.engine
        args = engine.llm_args
        loader = engine.model_engine.model_loader
        if loader is not None and loader._gms_backend is not None:
            raise RuntimeError("Checkpoint does not support GMS-backed weights.")
        if loader is not None and loader._checkpoint_loader is not None:
            if loader._checkpoint_loader.checkpoint_format == CheckpointFormat.MX:
                raise RuntimeError("Checkpoint does not support MX weight sharing.")
        if engine._profile_controller.has_active_or_scheduled_window():
            raise RuntimeError("Checkpoint has an unqualified profiling window.")
        if full_mode_in(args.memory_monitor_config) or engine._rank_reporter is not None:
            raise RuntimeError(
                "Checkpoint does not support full memory monitoring or rank reports."
            )
        if (
            engine._disable_mpi
            or engine.dist.world_size not in (1, 2)
            or engine.dist.pp_size != 1
            or engine.dist.cp_size != 1
            or engine.enable_attention_dp
            or args.num_serve_frontends != 1
            or args.num_postprocess_workers != 0
            or args.enable_resource_governor
            or args.allreduce_strategy != "NCCL"
            or args.torch_compile_config is not None
            or args.guided_decoding_backend is not None
            or type(engine.model_engine.model).__name__ not in _SUPPORTED_MODEL_ARCHITECTURES
        ):
            raise RuntimeError(
                "Checkpoint currently requires dense Qwen3, MPI TP, PP1/CP1, "
                "ordinary NCCL and one text frontend without auxiliary owners."
            )
        if (
            engine.kv_cache_transceiver is not None
            or engine.kv_connector_manager is not None
            or engine.draft_model_engine is not None
            or engine.drafter is not None
            or engine.dwdp_manager is not None
            or bool(engine.get_openengine_discovery())
        ):
            raise RuntimeError(
                "Checkpoint cannot prove absence of external KV or auxiliary owners."
            )
        manager = engine.kv_cache_manager
        events = args.kv_cache_config.kv_events_config
        if events is not None and events.enable_kv_cache_events:
            raise RuntimeError("Checkpoint has an unqualified external KV event publisher.")
        if (
            type(manager) is not KVCacheManagerV2
            or manager._sharing is not None
            or manager.remote_donor is not None
            or manager.has_remote_cache_level
            or manager.has_cache_tier_below_gpu
            or engine.enable_kv_cache_reuse
        ):
            raise RuntimeError(
                "Resident checkpoint requires dense GPU-only V2 without reuse, lender or remote KV."
            )
        allowed = {ResourceManagerType.KV_CACHE_MANAGER, ResourceManagerType.SEQ_SLOT_MANAGER}
        if any(
            resource is not None and resource_type not in allowed
            for resource_type, resource in engine.resource_manager.resource_managers.items()
        ):
            raise RuntimeError("Checkpoint has an unqualified resource manager.")
        invalid_env = [
            name
            for name, value in CHECKPOINT_REQUIRED_ENV.items()
            if os.environ.get(name, "0" if name == "TRTLLM_GPU_KEEPALIVE" else None) != value
        ]
        if invalid_env:
            raise RuntimeError(f"Checkpoint requires disabled settings: {', '.join(invalid_env)}.")
        if ops._NCCL_SYMMETRIC_ZERO_COPY:
            raise RuntimeError(
                "Set TLLM_NCCL_SYMMETRIC_ZERO_COPY=0 before importing TensorRT-LLM "
                "on every rank; the effective NCCL setting is still enabled."
            )

    def start(self) -> None:
        """Start the peer command listener after collective startup is complete."""
        if self._comm is not None and self.engine.dist.rank != 0:
            self._listener = threading.Thread(
                target=self._listen, daemon=True, name="checkpoint-control"
            )
            self._listener.start()

    def _listen(self) -> None:
        """Process bounded checkpoint commands independently of the parked scheduler."""
        set_thread_local_mpi_comm(self._comm)
        try:
            torch.cuda.set_device(self.engine.device_id)
            while True:
                status = MPI.Status()
                message = self._comm.recv(source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=status)
                source, tag = status.Get_source(), status.Get_tag()
                if tag == _CheckpointTag.CLOSE and source == 0:
                    with self._command_lock:
                        deadline = time.monotonic() + message
                        self.fail_closed()
                        self._release_checkpoint_control()
                        self._pending_sends.append(
                            self._comm.isend(True, dest=0, tag=_CheckpointTag.CLOSE_ACK)
                        )
                        self._stop.set()
                        self._wait_for_sends(deadline)
                        self._close_complete = True
                    break
                if source != 0 or tag != _CheckpointTag.ACTION:
                    raise RuntimeError("Unexpected checkpoint control message.")
                with self._command_lock:
                    if message["step"] == CheckpointStep.CONFIRM_CAPTURE:
                        self._retire_sends()
                        if self._pending_sends:
                            continue  # Do not accumulate ACKs for an unreachable reader.
                    reply = self._run_message(message)
                    self._pending_sends.append(
                        self._comm.isend(reply, dest=0, tag=_CheckpointTag.ACK)
                    )
                    self._retire_sends()
        except Exception:
            # A PREPARE acknowledgement may already be at the controller. Losing
            # the receiver is not authority to let the scheduler run again.
            with self._command_lock:
                self.fail_closed()
            logger.error(
                "Checkpoint listener failed; host cleanup is required.\n", traceback.format_exc()
            )
        finally:
            set_thread_local_mpi_comm(None)

    def _retire_sends(self) -> None:
        """Retain pending MPI sends until the transport proves completion."""
        self._pending_sends = [request for request in self._pending_sends if not request.test()[0]]

    def _wait_for_sends(self, deadline: float) -> None:
        """Complete owned sends without blocking indefinitely during shutdown.

        Call with the command lock held, or after the listener has retired.
        Requests remain owned on timeout; the caller must not release resources.

        Args:
            deadline: Local monotonic shutdown deadline.

        Raises:
            TimeoutError: If any MPI send remains incomplete at the deadline.
        """
        while self._pending_sends:
            self._retire_sends()
            if not self._pending_sends:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Checkpoint sends are still active; host cleanup is required.")
            time.sleep(min(_ACK_POLL_SECONDS, remaining))

    def _remaining(self, deadline: float) -> float:
        """Reject work outside the original local command budget.

        Args:
            deadline: Monotonic local deadline for this command.

        Returns:
            Positive remaining seconds.

        Raises:
            RuntimeError: If shutdown started.
            TimeoutError: If the command budget expired.
        """
        if self._stop.is_set():
            raise RuntimeError("Checkpoint control is shutting down.")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Checkpoint rank operation timed out.")
        return remaining

    def group_step(
        self,
        step: str,
        context: dict,
        remaining_seconds: float,
        validation_token: str | None = None,
        source_session_id: str | None = None,
    ) -> list[dict]:
        """Coordinate one step with exact acknowledgements from every participant.

        Args:
            step: Internal CheckpointStep value.
            context: Validated logical operation envelope.
            remaining_seconds: Controller's remaining budget, never a template timestamp.
            validation_token: Private one-use generation token when starting validation.
            source_session_id: Captured source identity on the first restore command.

        Returns:
            Per-rank evidence, only after all required ranks have acknowledged.

        Raises:
            RuntimeError: If a rank fails or returns inconsistent evidence.
            TimeoutError: If any required acknowledgement is missing.
        """
        if self.engine.dist.rank != 0:
            raise RuntimeError("Only rank zero coordinates checkpoint commands.")
        if remaining_seconds <= 0:
            raise TimeoutError("Checkpoint operation budget expired before dispatch.")
        deadline = time.monotonic() + remaining_seconds
        if not self._command_lock.acquire(timeout=remaining_seconds):
            raise TimeoutError("Another checkpoint command is still running.")
        try:
            parsed = CheckpointContext.model_validate(context)
            action = CheckpointStep(step)
            if self._failed and action != CheckpointStep.ABORT:
                raise RuntimeError("Checkpoint group failed; host cleanup is required.")
            if (parsed.operation_id, action.value) not in self._completed:
                self._check_step_order(action)
            if action == CheckpointStep.CONFIRM_CAPTURE:
                self._retire_sends()
                if self._pending_sends:
                    raise RuntimeError("Checkpoint transport still has an outstanding send.")
            message = {
                "step": action.value,
                "context": parsed.model_dump(mode="json"),
                "remaining_seconds": self._remaining(deadline),
                "validation_token": validation_token,
                "source_session_id": source_session_id,
            }
            # Check the leader last before publishing positive fence or activation evidence.
            leader_last = action in (
                CheckpointStep.ACTIVATION_COMMIT,
                CheckpointStep.CONFIRM_CAPTURE,
            )
            for rank in self.profile.ranks[1:]:
                self._pending_sends.append(
                    self._comm.isend(message, dest=rank, tag=_CheckpointTag.ACTION)
                )
            replies = []
            if not leader_last:
                replies.append(self._run_message(message))
            for rank in self.profile.ranks[1:]:
                while True:
                    self._remaining(deadline)
                    if self._comm.Iprobe(source=rank, tag=_CheckpointTag.ACK):
                        reply = self._comm.recv(source=rank, tag=_CheckpointTag.ACK)
                        if (
                            reply.get("operation_id") == parsed.operation_id
                            and reply.get("step") == action.value
                        ):
                            replies.append(reply)
                            break
                    time.sleep(_ACK_POLL_SECONDS)
            expected = self.profile.ranks[1:] if leader_last else self.profile.ranks
            self._validate_replies(replies, parsed, expected, action)
            if leader_last:
                self._remaining(deadline)
                replies.append(self._run_message(message))
                self._validate_replies(replies, parsed, self.profile.ranks, action)
            self._retire_sends()
            if action == CheckpointStep.CONFIRM_CAPTURE:
                self._remaining(deadline)
            return [reply["evidence"] for reply in replies]
        except Exception:
            if step != CheckpointStep.CONFIRM_CAPTURE:
                self.fail_closed()
            raise
        finally:
            self._command_lock.release()

    def _validate_replies(
        self,
        replies: list[dict],
        context: CheckpointContext,
        ranks: list[int],
        step: CheckpointStep,
    ) -> None:
        """Validate participant identities before the leader commits admission.

        Args:
            replies: Native acknowledgements received for this step.
            context: Current operation identity.
            ranks: Exact required participants at this point.
            step: Expected action and its required checks.

        Raises:
            RuntimeError: If an acknowledgement is missing, stale or failed.
        """
        if any(reply.get("error") is not None for reply in replies):
            raise RuntimeError(f"Checkpoint participant failed: {replies}")
        evidence = [RankCheckpointEvidence.model_validate(reply["evidence"]) for reply in replies]
        validate_checkpoint_evidence(step, context, evidence, ranks)

    def _run_message(self, message: dict) -> dict:
        """Execute an identity-bound step once; cache its terminal acknowledgement.

        Args:
            message: Internal command from the authenticated rank-zero dispatcher.

        Returns:
            Identity-bound evidence or an error acknowledgement. An exact retry
            returns the recorded result without repeating native mutations.
        """
        step = CheckpointStep(message["step"])
        context = CheckpointContext.model_validate(message["context"])
        if step == CheckpointStep.CONFIRM_CAPTURE:
            # Never cache or replay a fence observation. It does not advance the
            # rank phase, consume mutation history, or touch GPU resources.
            deadline = time.monotonic() + min(
                message["remaining_seconds"], context.time_budget_seconds
            )
            control_id = self.engine._active_control_id
            prepared = (
                self._completed.get(
                    (control_id.removeprefix("checkpoint:"), CheckpointStep.PREPARE.value)
                )
                if control_id and control_id.startswith("checkpoint:")
                else None
            )
            held = (
                prepared is not None
                and prepared[1].get("error") is None
                and self._phase == CheckpointStep.PREPARE
                and self.session_id == context.session_id
                and self.profile.profile_digest == context.profile_digest
                and self.profile.cohort_digest == context.cohort_digest
                and self._parked is not None
                and self.engine.control_request_barrier.is_set()
                and not self.engine.control_action_done.is_set()
                and self.engine.executor_request_queue.checkpoint_admission_closed()
                and not self._failed
                and not self._stop.is_set()
                and time.monotonic() < deadline
            )
            reply = {"operation_id": context.operation_id, "step": step.value}
            if not held or prepared is None:
                return {**reply, "error": "Source capture fence is not held."}
            return {
                **reply,
                "evidence": RankCheckpointEvidence(
                    rank=self.engine.dist.rank,
                    session_id=context.session_id,
                    profile_digest=self.profile.profile_digest,
                    cohort_digest=self.profile.cohort_digest,
                    checks=["source_fence_held"],
                    state_digest=prepared[1]["evidence"]["state_digest"],
                ).model_dump(),
            }
        key = (context.operation_id, step.value)
        fingerprint = checkpoint_digest(
            {
                "step": step.value,
                "context": message["context"],
                "token": message.get("validation_token"),
                "source": message.get("source_session_id"),
            }
        )
        previous = self._completed.get(key)
        if previous is not None:
            if previous[0] != fingerprint:
                return {
                    "operation_id": context.operation_id,
                    "step": step.value,
                    "error": "Conflicting checkpoint rank command.",
                }
            return previous[1]
        reply = {"operation_id": context.operation_id, "step": step.value, "error": None}
        try:
            torch.cuda.set_device(self.engine.device_id)
            if len(self._completed) >= _MAX_RANK_HISTORY:
                raise RuntimeError("Checkpoint rank history is full.")
            deadline = time.monotonic() + min(
                message["remaining_seconds"], context.time_budget_seconds
            )
            self._remaining(deadline)
            if (
                context.profile_digest != self.profile.profile_digest
                or context.cohort_digest != self.profile.cohort_digest
            ):
                raise ValueError("Checkpoint command targets another profile or cohort.")
            if self._failed and step != CheckpointStep.ABORT:
                raise RuntimeError("Checkpoint rank failed; host cleanup is required.")
            reply["evidence"] = self._apply_step(
                step,
                context,
                deadline,
                message.get("validation_token"),
                message.get("source_session_id"),
            ).model_dump()
            self._remaining(deadline)
        except Exception as error:
            self._failed = True
            self.engine.executor_request_queue.fail_checkpoint()
            # Only cancel an unowned sentinel. Once entered, control_action owns
            # the scheduler completion until coordinated abort or shutdown.
            if self._parked is None and step in (
                CheckpointStep.PREPARE,
                CheckpointStep.VALIDATION_END,
            ):
                self.engine._record_sleep_wakeup_abort(
                    f"checkpoint:{context.operation_id}", str(error), release_active=True
                )
            reply["error"] = str(error)
        self._completed[key] = (fingerprint, reply)
        return reply

    def _park(self, context: CheckpointContext, deadline: float) -> None:
        """Hold the existing drain context until validation or activation releases it.

        Args:
            context: Session that owns the native admission gate.
            deadline: Local deadline for the scheduler acknowledgement.

        Raises:
            TimeoutError: If scheduler ownership or drain cannot complete in time.
        """
        if self._parked is not None:
            return
        control_id = f"checkpoint:{context.operation_id}"
        parked = self.engine.control_action(
            drain=True,
            control_id=control_id,
            checkpoint_owner=self,
            timeout=self._remaining(deadline),
        )
        parked.__enter__()
        self._parked = parked
        self.engine.model_engine.wait_for_input_copy()
        torch.cuda.synchronize()

    def _unpark(self) -> None:
        """Release scheduler protection, without changing checkpoint admission."""
        if self._parked is not None:
            parked, self._parked = self._parked, None
            parked.__exit__(None, None, None)

    def _release_checkpoint_control(self) -> None:
        """Retire owned parks and a scheduler sentinel whose command failed early."""
        self._stop_observing_replays()
        if self._parked is not None:
            self._unpark()
            return
        control_id = getattr(self.engine, "_active_control_id", None)
        if control_id is not None and control_id.startswith("checkpoint:"):
            self.engine._record_sleep_wakeup_abort(
                control_id, "Checkpoint control stopped.", release_active=True
            )

    def _resident_decoder(self) -> "DecoderRunner":
        """Return the warmed decoder only if all its graph owners are supported."""
        from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend

        from .engine.runners.decoder import DecoderRunner

        decoder = self.engine.model_engine._runner
        if not isinstance(decoder, DecoderRunner):
            raise RuntimeError("Checkpoint requires a decoder runner.")
        if (
            decoder._config.prefill_cuda_graph_backend != PrefillCudaGraphBackend.DISABLED
            or decoder._graphs.breakable_cuda_graph_runner is not None
        ):
            raise RuntimeError("Checkpoint does not support prefill CUDA graphs.")
        if not decoder.cuda_graph_runner.graphs:
            raise RuntimeError("Checkpoint requires the final warmed CUDA graphs.")
        return decoder

    def _inventory(self) -> dict:
        """Inspect retained native owners and graph-visible resident storage.

        Returns:
            Owner IDs, committed token counts, tensor addresses, layouts and graph keys.
            TP1 also records KV rows, live slots, guard pages and GPU pool occupancy.

        Raises:
            RuntimeError: If the cohort, profile, protected boundary or KV state is invalid.
        """
        from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheTier

        engine = self.engine
        self._check_profile()
        if (
            socket.gethostname() != self._host
            or str(torch.cuda.get_device_properties(engine.device_id).uuid) != self._device_uuid
        ):
            raise RuntimeError("Checkpoint destination changed its fixed host/device cohort.")
        if (
            self._parked is None
            or engine.active_requests
            or engine.waiting_queue
            or engine.previous_batch is not None
            or engine._has_pending_connector_transfers()
            or engine.executor_request_queue.has_pending_non_cancellation_requests()
        ):
            raise RuntimeError("Checkpoint lacks a fully drained, protected scheduler boundary.")
        manager = engine.kv_cache_manager
        decoder = self._resident_decoder()
        runner = decoder.cuda_graph_runner
        kv_inventory = {}
        if engine.dist.world_size == 1:
            kv_inventory["resident_kv"] = _resident_tp1_kv_inventory(
                manager, runner.retiring_padding_ids(engine.resource_manager, manager)
            )
            # A native cache or page holder can outlive its entry in the engine.
            manager.impl.validate_resident_owners(list(manager.kv_cache_map.values()))
        owners = []
        for request_id, cache in sorted(manager.kv_cache_map.items()):
            if not manager.impl.is_stats_excluded(request_id):
                raise RuntimeError(f"Checkpoint still has a user KV owner: {request_id}.")
            owners.append((request_id, cache.num_committed_tokens))
        runner_storage = {}
        for field in fields(decoder._buffers):
            tensor = getattr(decoder._buffers, field.name)
            if tensor is not None:
                runner_storage[field.name] = (
                    tensor.data_ptr(),
                    tensor.untyped_storage().data_ptr(),
                    list(tensor.shape),
                    list(tensor.stride()),
                    str(tensor.dtype),
                )
        weights = {
            name: (
                tensor.data_ptr(),
                tensor.untyped_storage().data_ptr(),
                list(tensor.shape),
                list(tensor.stride()),
                str(tensor.dtype),
            )
            for name, tensor in list(engine.model_engine.model.named_parameters())
            + list(engine.model_engine.model.named_buffers())
        }
        pools = []
        for layer in sorted(manager.layer_offsets):
            tensor = manager.get_buffers(layer)
            if tensor is None:
                raise RuntimeError("Checkpoint cannot inspect a dense KV pool.")
            pools.append((layer, tensor.data_ptr(), list(tensor.shape), list(tensor.stride())))
        return {
            "owners": owners,
            **kv_inventory,
            "pools": pools,
            "weights": weights,
            "runner_storage": runner_storage,
            "graphs": _resident_graph_inventory(runner),
            "gpu_bytes": manager.impl.get_num_bytes(0, CacheTier.GPU_MEM),
            "capacity_budget": engine.llm_args.kv_cache_config.max_gpu_total_bytes,
        }

    def _check_step_order(self, step: CheckpointStep) -> None:
        """Reject illegal progression before dispatch and again on each participant."""
        predecessors = {
            CheckpointStep.PREPARE: None,
            CheckpointStep.CONFIRM_CAPTURE: CheckpointStep.PREPARE,
            CheckpointStep.RESTORE: CheckpointStep.PREPARE,
            CheckpointStep.VALIDATION_START: CheckpointStep.RESTORE,
            CheckpointStep.VALIDATION_END: CheckpointStep.VALIDATION_START,
            CheckpointStep.ACTIVATION_PREPARE: CheckpointStep.VALIDATION_END,
            CheckpointStep.ACTIVATION_COMMIT: CheckpointStep.ACTIVATION_PREPARE,
        }
        if step != CheckpointStep.ABORT and self._phase != predecessors[step]:
            raise RuntimeError("Checkpoint rank transition is out of order.")

    def _apply_step(
        self,
        step: CheckpointStep,
        context: CheckpointContext,
        deadline: float,
        token: str | None,
        source_session_id: str | None,
    ) -> RankCheckpointEvidence:
        """Apply one internal state transition under the rank's ownership checks.

        Args:
            step: Next native transition, or terminal abort.
            context: Operation identity bound to the fixed cohort.
            deadline: Local command deadline.
            token: Single-use private generation permit, only for validation start.
            source_session_id: Captured source identity, only for restore binding.

        Returns:
            Checks completed by this rank and its retained inventory hash.

        Raises:
            RuntimeError: If ordering, ownership or resident validity checks fail.
            TimeoutError: If native drain exceeds the local budget.
        """
        queue = self.engine.executor_request_queue
        self._check_step_order(step)
        checks = []
        if step == CheckpointStep.PREPARE:
            if self.session_id is not None:
                raise RuntimeError("Checkpoint source is already claimed.")
            self._check_profile()
            self.session_id = context.session_id
            self._source_session_id = context.session_id
            queue.close_checkpoint_admission(context.session_id)
            self._park(context, deadline)
            self._baseline = self._inventory()
            checks = [
                "admission_closed",
                "scheduler_drained",
                "no_external_exposure",
                "resident_owners_recorded",
            ]
        elif step == CheckpointStep.RESTORE:
            if source_session_id != self._source_session_id or self._baseline is None:
                raise RuntimeError("Restore does not identify the protected source.")
            queue.bind_checkpoint_restore(source_session_id, context.session_id)
            self.session_id = context.session_id
            if self._inventory() != self._baseline:
                raise RuntimeError("Restored resident storage or internal owners changed.")
            checks = ["fresh_restore_session", "memory_present", "resident_state_matches"]
        else:
            if step != CheckpointStep.ABORT and self.session_id != context.session_id:
                raise RuntimeError("Stale checkpoint rank session.")
            if step == CheckpointStep.VALIDATION_START:
                if self._baseline is None or self._parked is None or not token:
                    raise RuntimeError("Private validation requires restored protected state.")
                if self.engine.dist.rank == 0:
                    queue.set_checkpoint_validation(context.session_id, token)
                self._start_observing_replays()
                self._unpark()
                checks = ["private_validation_only", "public_admission_closed"]
            elif step == CheckpointStep.VALIDATION_END:
                queue.set_checkpoint_validation(context.session_id, None)
                self._park(context, deadline)
                self._stop_observing_replays()
                if self._validation_replays == 0:
                    raise RuntimeError("Private validation did not replay a warmed CUDA graph.")
                if self._inventory() != self._baseline:
                    raise RuntimeError("Validation left stale owners or changed graph storage.")
                checks = [
                    "validation_retired",
                    "scheduler_drained",
                    "resident_state_matches",
                    "warmed_graph_replayed",
                ]
            elif step == CheckpointStep.ACTIVATION_PREPARE:
                if self._parked is None or self._inventory() != self._baseline:
                    raise RuntimeError("Activation lacks current protected runtime evidence.")
                checks = ["activation_prepared", "runtime_valid", "public_admission_closed"]
            elif step == CheckpointStep.ACTIVATION_COMMIT:
                if self._parked is None:
                    raise RuntimeError("Activation lacks a prepared rank.")
                self._unpark()
                queue.open_checkpoint_admission(context.session_id)
                checks = ["activation_committed"]
            elif step == CheckpointStep.ABORT:
                # A partial restore can leave this rank bound to the source session.
                self.fail_closed()
                self._release_checkpoint_control()
                checks = ["progression_stopped", "public_admission_closed", "host_cleanup_required"]
        self._phase = step
        return RankCheckpointEvidence(
            rank=self.engine.dist.rank,
            session_id=context.session_id,
            profile_digest=self.profile.profile_digest,
            cohort_digest=self.profile.cohort_digest,
            checks=checks,
            state_digest=checkpoint_digest(self._baseline),
        )

    def fail_closed(self) -> None:
        """Revoke validation and public admission without releasing resources."""
        self._failed = True
        self.engine.executor_request_queue.fail_checkpoint()

    def close(self, timeout: float = _CLOSE_TIMEOUT_SECONDS) -> None:
        """Retire commands before engine shutdown can release their resources.

        Args:
            timeout: Maximum local wait for command and listener retirement, in seconds.

        Raises:
            TimeoutError: If control is still active. The caller must retain engine
                resources and arrange process cleanup outside the worker.
        """
        deadline = time.monotonic() + timeout
        self._stop.set()
        self.fail_closed()
        if self._comm is not None and self.engine.dist.rank != 0:
            # The listener owns peer park release and CLOSE_ACK, even when local
            # worker shutdown starts before rank zero or there is no current park.
            if self._listener is not None:
                self._listener.join(timeout=max(0.0, deadline - time.monotonic()))
                if self._listener.is_alive():
                    raise TimeoutError(
                        "Checkpoint listener is still active; host cleanup is required."
                    )
            if not self._close_complete:
                raise TimeoutError(
                    "Checkpoint leader shutdown is unconfirmed; host cleanup is required."
                )
            return

        if not self._command_lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
            raise TimeoutError("Checkpoint command is still active; host cleanup is required.")
        try:
            if self._close_complete:
                return
            if self._comm is not None:
                if self._pending_close_acks is None:
                    self._pending_close_acks = set(range(1, self.engine.dist.world_size))
                    for rank in self._pending_close_acks:
                        self._pending_sends.append(
                            self._comm.isend(
                                max(0.0, deadline - time.monotonic()),
                                dest=rank,
                                tag=_CheckpointTag.CLOSE,
                            )
                        )
                # A timed-out caller may return while the original CLOSE is in flight.
                for rank in tuple(self._pending_close_acks):
                    while not self._comm.Iprobe(source=rank, tag=_CheckpointTag.CLOSE_ACK):
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                "Checkpoint peer shutdown is unconfirmed; host cleanup is required."
                            )
                        time.sleep(_ACK_POLL_SECONDS)
                    self._comm.recv(source=rank, tag=_CheckpointTag.CLOSE_ACK)
                    self._pending_close_acks.remove(rank)
            self._wait_for_sends(deadline)
            self._release_checkpoint_control()
            self._close_complete = True
        finally:
            self._command_lock.release()
        # MPI owns the duplicated communicator through process teardown. Do not
        # collectively free it while another rank can still be in failure cleanup.
