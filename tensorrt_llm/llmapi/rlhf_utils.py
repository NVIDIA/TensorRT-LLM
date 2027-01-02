# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import base64
import gc
import os
import pickletools  # nosec B403
import sys
from typing import TYPE_CHECKING, Optional

import torch
from torch.multiprocessing.reductions import rebuild_cuda_tensor

from tensorrt_llm._torch.moe.fused_moe.moe_load_balancer import BaseMoeLoadBalancer
from tensorrt_llm._torch.utils import get_device_uuid
from tensorrt_llm.executor.ray.utils import control_action_decorator
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

_REBUILD_CUDA_TENSOR_TOKEN = object()
_TENSOR_CLASS_TOKEN = object()
_PARAMETER_CLASS_TOKEN = object()
_TYPED_STORAGE_TOKEN = object()
_SIZE_TOKEN = object()

_REBUILD_CUDA_TENSOR_ARITY = 15
_IPC_HANDLE_LITERAL_OPS = frozenset(
    {
        "INT",
        "BININT",
        "BININT1",
        "BININT2",
        "LONG",
        "LONG1",
        "LONG4",
        "UNICODE",
        "SHORT_BINUNICODE",
        "BINUNICODE",
        "BINUNICODE8",
        "SHORT_BINBYTES",
        "BINBYTES",
        "BINBYTES8",
    }
)
_IPC_WEIGHT_HANDLE_GLOBALS = {
    ("torch.multiprocessing.reductions", "rebuild_cuda_tensor"): _REBUILD_CUDA_TENSOR_TOKEN,
    ("torch", "Tensor"): _TENSOR_CLASS_TOKEN,
    ("torch.nn.parameter", "Parameter"): _PARAMETER_CLASS_TOKEN,
    ("torch.storage", "TypedStorage"): _TYPED_STORAGE_TOKEN,
    ("torch", "Size"): _SIZE_TOKEN,
    **{
        ("torch", name): value
        for name, value in vars(torch).items()
        if isinstance(value, torch.dtype)
    },
}


def _scan_nonneg_int_tuple(value: tuple[object, ...]) -> tuple[bool, bool]:
    has_zero = False
    for item in value:
        if type(item) is not int or item < 0 or item > sys.maxsize:
            return False, False
        if item == 0:
            has_zero = True
    return True, has_zero


def _check_nonneg_int_tuple(
    value: object,
    cache: dict[int, tuple[bool, bool]],
) -> tuple[bool, bool]:
    if not isinstance(value, tuple):
        return False, False
    key = id(value)
    cached = cache.get(key)
    if cached is not None:
        return cached
    result = _scan_nonneg_int_tuple(value)
    cache[key] = result
    return result


def _replay_ipc_weight_handles_pickle(pickled: bytes) -> object:
    """Stream-replay serialized CUDA IPC handle metadata as inert data."""
    stack: list[object] = []
    marks: list[int] = []
    memo: dict[int, object] = {}
    size_memo: dict[int, tuple[tuple[object, ...], torch.Size]] = {}
    frame_end = 0
    prev_pos = -1

    for opcode, arg, pos in pickletools.genops(pickled):
        if prev_pos < frame_end < pos:
            raise ValueError("Serialized weight handles pickle is malformed")
        prev_pos = pos

        name = opcode.name
        if name == "PROTO":
            if pos != 0 or not 0 <= arg <= 5:
                raise ValueError("Serialized weight handles pickle is malformed")
            continue
        if name == "STOP":
            if pos + 1 != len(pickled):
                raise ValueError("Serialized weight handles pickle is malformed")
            break
        if name == "FRAME":
            if pos < frame_end or pos + 9 + arg > len(pickled):
                raise ValueError("Serialized weight handles pickle is malformed")
            frame_end = pos + 9 + arg
            continue

        floor = marks[-1] if marks else 0
        if name in ("PUT", "BINPUT", "LONG_BINPUT"):
            if arg < 0 or len(stack) <= floor:
                raise ValueError("Serialized weight handles pickle is malformed")
            memo[arg] = stack[-1]
        elif name == "MEMOIZE":
            if len(stack) <= floor:
                raise ValueError("Serialized weight handles pickle is malformed")
            memo[len(memo)] = stack[-1]
        elif name in ("GET", "BINGET", "LONG_BINGET"):
            if arg not in memo:
                raise ValueError("Serialized weight handles pickle is malformed")
            stack.append(memo[arg])
        elif name == "MARK":
            marks.append(len(stack))
        elif name == "EMPTY_LIST":
            stack.append([])
        elif name == "APPEND":
            if len(stack) - floor < 2 or type(stack[-2]) is not list:
                raise ValueError("Serialized weight handles pickle is malformed")
            stack[-2].append(stack.pop())
        elif name == "APPENDS":
            if not marks:
                raise ValueError("Serialized weight handles pickle is malformed")
            mark_idx = marks.pop()
            if mark_idx <= (marks[-1] if marks else 0) or type(stack[mark_idx - 1]) is not list:
                raise ValueError("Serialized weight handles pickle is malformed")
            stack[mark_idx - 1].extend(stack[mark_idx:])
            del stack[mark_idx:]
        elif name == "EMPTY_TUPLE":
            stack.append(())
        elif name in ("TUPLE1", "TUPLE2", "TUPLE3"):
            count = int(name[-1])
            if len(stack) - floor < count:
                raise ValueError("Serialized weight handles pickle is malformed")
            items = tuple(stack[-count:])
            del stack[-count:]
            stack.append(items)
        elif name in ("LIST", "TUPLE"):
            if not marks:
                raise ValueError("Serialized weight handles pickle is malformed")
            mark_idx = marks.pop()
            items = stack[mark_idx:] if name == "LIST" else tuple(stack[mark_idx:])
            del stack[mark_idx:]
            stack.append(items)
        elif name == "NONE":
            stack.append(None)
        elif name == "NEWFALSE":
            stack.append(False)
        elif name == "NEWTRUE":
            stack.append(True)
        elif name in ("GLOBAL", "STACK_GLOBAL"):
            if name == "STACK_GLOBAL":
                if len(stack) - floor < 2:
                    raise ValueError("Serialized weight handles pickle is malformed")
                qualname = stack.pop()
                module = stack.pop()
                if not (type(module) is str and type(qualname) is str):
                    raise ValueError("Serialized weight handles pickle is malformed")
            else:
                nl1 = pickled.index(b"\n", pos + 1)
                nl2 = pickled.index(b"\n", nl1 + 1)
                if pickled[pos + 1 : nl2 + 1] != (arg.replace(" ", "\n", 1) + "\n").encode():
                    raise ValueError("Serialized weight handles pickle is malformed")
                module, qualname = arg.split(" ", 1)
            resolved = _IPC_WEIGHT_HANDLE_GLOBALS.get((module, qualname))
            if resolved is None:
                raise ValueError(f"Import {module} | {qualname} is not allowed")
            stack.append(resolved)
        elif name == "REDUCE":
            if len(stack) - floor < 2:
                raise ValueError("Serialized weight handles pickle is malformed")
            call_args = stack.pop()
            func_token = stack.pop()
            if func_token is not _SIZE_TOKEN or type(call_args) is not tuple or len(call_args) != 1:
                raise ValueError("Unsupported REDUCE in serialized weight handles")
            dims = call_args[0]
            if type(dims) is torch.Size:
                stack.append(dims)
                continue
            cached_size = size_memo.get(id(dims))
            if cached_size is not None:
                stack.append(cached_size[1])
            else:
                if type(dims) is not tuple or not _scan_nonneg_int_tuple(dims)[0]:
                    raise ValueError("Unsupported REDUCE in serialized weight handles")
                size_obj = torch.Size(dims)
                size_memo[id(dims)] = (dims, size_obj)
                stack.append(size_obj)
        elif name in _IPC_HANDLE_LITERAL_OPS:
            stack.append(arg)
        else:
            raise ValueError(f"Serialized weight handles use unsupported pickle opcode {name}")

    if marks or len(stack) != 1:
        raise ValueError("Serialized weight handles pickle is malformed")
    return stack[0]


def _deserialize_ipc_weight_handles(serialized_handles: str) -> list:
    decoded_data = base64.b64decode(serialized_handles)
    raw_handles = _replay_ipc_weight_handles_pickle(decoded_data)

    if not isinstance(raw_handles, list):
        raise ValueError(
            f"Deserialized data must be a list, got {type(raw_handles).__name__} instead"
        )

    validated_handles = []
    tuple_cache: dict[int, tuple[bool, bool]] = {}
    for index, entry in enumerate(raw_handles):
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise ValueError(
                f"Weight handle at index {index} must be a (param_name, tensor_handle) pair"
            )
        param_name, tensor_handle = entry
        if not isinstance(param_name, str):
            raise ValueError(
                f"Weight handle name at index {index} must be a str, got {type(param_name).__name__}"
            )
        if not isinstance(tensor_handle, (tuple, list)) or len(tensor_handle) != 2:
            raise ValueError(f"Tensor handle for {param_name!r} must be a (func, args) pair")
        func_token, args = tensor_handle
        if func_token is not _REBUILD_CUDA_TENSOR_TOKEN:
            raise ValueError(f"Tensor handle for {param_name!r} uses disallowed callable")
        if not isinstance(args, (tuple, list)) or len(args) != _REBUILD_CUDA_TENSOR_ARITY:
            raise ValueError(f"Tensor handle for {param_name!r} has invalid args length")
        (
            tensor_cls_token,
            tensor_size,
            tensor_stride,
            tensor_offset,
            storage_cls_token,
            dtype,
            storage_device,
            storage_handle,
            storage_size_bytes,
            storage_offset_bytes,
            requires_grad,
            ref_counter_handle,
            ref_counter_offset,
            event_handle,
            event_sync_required,
        ) = args
        if tensor_cls_token is _TENSOR_CLASS_TOKEN:
            tensor_cls = torch.Tensor
        elif tensor_cls_token is _PARAMETER_CLASS_TOKEN:
            tensor_cls = torch.nn.parameter.Parameter
        else:
            raise ValueError(f"Tensor handle for {param_name!r} uses disallowed tensor class")
        if storage_cls_token is not _TYPED_STORAGE_TOKEN:
            raise ValueError(f"Tensor handle for {param_name!r} uses disallowed storage class")
        size_valid, size_has_zero = _check_nonneg_int_tuple(tensor_size, tuple_cache)
        stride_valid, _ = _check_nonneg_int_tuple(tensor_stride, tuple_cache)
        if not (
            size_valid
            and stride_valid
            and len(tensor_size) == len(tensor_stride)
            and type(tensor_offset) is int
            and tensor_offset >= 0
            and isinstance(dtype, torch.dtype)
            and type(storage_device) is int
            and isinstance(requires_grad, bool)
            and type(storage_size_bytes) is int
            and storage_size_bytes >= 0
        ):
            raise ValueError(f"Tensor handle for {param_name!r} has invalid metadata")
        if storage_handle is None or storage_size_bytes == 0:
            storage_valid = (
                size_has_zero
                and (storage_handle is None or isinstance(storage_handle, bytes))
                and (storage_handle is not None or storage_size_bytes == 0)
                and (
                    storage_offset_bytes is None
                    or (type(storage_offset_bytes) is int and storage_offset_bytes >= 0)
                )
                and (ref_counter_handle is None or isinstance(ref_counter_handle, bytes))
                and (
                    ref_counter_offset is None
                    or (type(ref_counter_offset) is int and ref_counter_offset >= 0)
                )
                and (event_handle is None or isinstance(event_handle, bytes))
                and (event_sync_required is None or isinstance(event_sync_required, bool))
            )
        else:
            storage_valid = (
                isinstance(storage_handle, bytes)
                and type(storage_offset_bytes) is int
                and storage_offset_bytes >= 0
                and isinstance(ref_counter_handle, bytes)
                and type(ref_counter_offset) is int
                and ref_counter_offset >= 0
                and isinstance(event_handle, bytes)
                and isinstance(event_sync_required, bool)
            )
        if not storage_valid:
            raise ValueError(f"Tensor handle for {param_name!r} has invalid metadata")

        resolved_args = (
            tensor_cls,
            tensor_size,
            tensor_stride,
            tensor_offset,
            torch.storage.TypedStorage,
            dtype,
            storage_device,
            storage_handle,
            storage_size_bytes,
            storage_offset_bytes,
            requires_grad,
            ref_counter_handle,
            ref_counter_offset,
            event_handle,
            event_sync_required,
        )
        validated_handles.append((param_name, (rebuild_cuda_tensor, resolved_args)))

    return validated_handles


class WorkerExtension:
    """Worker extension class for extending TensorRT-LLM Ray workers with custom functionality.

    This class can be injected into tensorrt_llm.LLM() by specifying it via the
    ray_worker_extension_cls parameter in LLMArgs when using orchestrator_type='ray'.
    The extension methods will be available on each Ray worker and can be called via
    the LLM's collective RPC mechanism.

    Examples:
        Creating an LLM with worker extension:

        >>> llm = LLM(
        ...     model=model_dir,
        ...     orchestrator_type="ray",
        ...     ray_worker_extension_cls="rlhf_utils.WorkerExtension",
        ... )

        Calling extension methods via collective RPC:

        >>> llm._collective_rpc("update_weights", args=(ipc_handles,))
    """

    engine: "PyExecutor"
    device_id: int

    @staticmethod
    def _refit_modules(model: torch.nn.Module):
        """Yield each module once, skipping torch.compile wrappers.

        ``torch.compile`` leaves an ``OptimizedModule`` in the tree, and that
        wrapper forwards unknown attributes to ``_orig_mod``. A plain
        ``model.modules()`` walk therefore reaches every compiled submodule
        TWICE -- once through the wrapper, once as itself -- and fires each
        refit hook twice. Any non-idempotent weight transform is then applied
        twice and the weights are scrambled in place.

        This is defence in depth, not the fix for the Qwen3.5 397B refit
        corruption -- that one was the compile wrapper renaming parameter paths
        so ``load_weights`` matched nothing, handled by
        ``unwrap_compiled_model_for_refit``. Double invocation was never
        observed on that model (the wrapped scope owns none of these hooks), but
        it does occur for any model whose wrapped scope does own one.

        Deduplicating here makes refit correct regardless of whether a compile
        wrapper happens to be installed, so it does not depend on the caller
        unwrapping first.
        """
        # Opt-out so the dedup can be isolated from the other refit fixes when
        # bisecting; the dedup is correct regardless, so it defaults on.
        if os.environ.get("TLLM_REFIT_DEDUP_MODULES", "1") == "0":
            yield from model.modules()
            return
        seen = set()
        for module in model.modules():
            # ``_orig_mod`` is the marker for a torch.compile wrapper and is a
            # real attribute on it, so this does not go through the forwarding
            # __getattr__ that causes the problem. Keyed on the attribute rather
            # than on the class name so it survives renames and subclasses.
            # The wrapped module is visited on its own in this same walk.
            if getattr(module, "_orig_mod", None) is not None:
                continue
            if id(module) in seen:
                continue
            seen.add(id(module))
            yield module

    def begin_weight_update(self) -> None:
        """Prepare modules and captures for refit."""
        model_engine = self.engine.model_engine
        model_engine.unwrap_compiled_model_for_refit()
        model_engine.model_loader.begin_update_weights()
        for module in self._refit_modules(model_engine.model):
            if hasattr(module, "pre_reload_weights") and not getattr(
                module, "_weights_removed", False
            ):
                module.pre_reload_weights()

    def finish_weight_update(self) -> None:
        """Finalize runtime caches and captures after refit."""
        self.engine.reset_prefix_cache()
        torch.cuda.synchronize()
        self.engine.model_engine.restore_compiled_model_after_refit(self.engine.resource_manager)

    def finalize_weight_update(self) -> None:
        """Finalize a refit and refresh post-load state safely for CUDA Graph replay."""
        model_engine = self.engine.model_engine
        model = model_engine.model
        model_engine.model_loader.finalize_update_weights()
        # _refit_modules, not model.modules(): a torch.compile wrapper in the
        # tree would otherwise make every hook below fire twice per module.
        for module in self._refit_modules(model):
            if hasattr(module, "process_weights_after_loading") and not getattr(
                module, "_weights_removed", False
            ):
                module.process_weights_after_loading()
            if hasattr(module, "post_load_weights") and not getattr(
                module, "_weights_removed", False
            ):
                module.post_load_weights()

    def _reject_kv_connector_store(self, action: str) -> None:
        """Refuse a weight refit while a KV cache connector loads or saves KV.

        A connector store names KV by the tokens and the connector configuration, not by the
        weights. ``reset_prefix_cache`` clears only the local reuse state. After a refit, the
        store can thus still serve KV that the previous weights computed.

        Raises:
            RuntimeError: If the engine has a KV cache connector that loads or saves KV.
        """
        if getattr(self.engine, "_kv_connector_moves_kv", False):
            raise RuntimeError(
                f"{action} is not supported while a KV cache connector loads or saves KV. "
                "The connector store keeps the KV that the previous weights computed, under "
                "the same keys, and a prefix cache reset does not clear it. Remove "
                "kv_connector_config, or use a connector role that does not transfer KV."
            )

    @control_action_decorator
    def update_weights(self, ipc_handles: Optional[dict] = None):
        """Update model weights from IPC (Inter-Process Communication) handles.

        This method receives shared memory handles from another process (typically FSDP training),
        reconstructs tensors from these handles, and loads them into the TensorRT-LLM model.
        Uses the control_action_decorator to ensure all active requests are finished before
        updating weights.

        Args:
            ipc_handles: Dictionary mapping device UUIDs to either lists of
                        ``(param_name, tensor_handle)`` tuples or base64-encoded pickle strings
                        encoding ``reduce_tensor`` CUDA IPC handles (protocol 3+ when carrying
                        byte handles, decoded as inert data without ``pickle.Unpickler``).
                        Each ``tensor_handle`` is a ``(func, args)`` pair.

        Raises:
            ValueError: If the current device's UUID is not found in ``ipc_handles`` or a
                        serialized handle payload is malformed or fails validation.
            RuntimeError: If a KV cache connector loads or saves KV. The weights do not change.
            Exception: Re-raises any exception encountered during weight update.
        """
        self._reject_kv_connector_store("update_weights")
        try:
            if not hasattr(self.engine.model_engine.model, "first_pre_reload_weights"):
                self.begin_weight_update()
                setattr(self.engine.model_engine.model, "first_pre_reload_weights", True)
            if ipc_handles is not None:
                logger.info("Update weights from IPC handles")
                device_uuid = get_device_uuid(self.device_id)

                if device_uuid not in ipc_handles:
                    raise ValueError(f"Device UUID {device_uuid} not found in ipc_handles")

                weights = {}

                serialized_handles = ipc_handles[device_uuid]
                if isinstance(serialized_handles, str):
                    logger.info("Deserializing base64-encoded weight handles")
                    all_handles = _deserialize_ipc_weight_handles(serialized_handles)
                else:
                    # Data is already in the correct format (backward compatibility)
                    all_handles = serialized_handles

                for param_name, tensor_handle in all_handles:
                    func, args = tensor_handle
                    list_args = list(args)
                    list_args[6] = self.device_id
                    tensor = func(*list_args)
                    weights[param_name] = tensor

                logger.info(f"weights key size: {len(weights.keys())}")
                # Encoder outputs are weight-derived. The control action is
                # draining by default, so any live reference or reservation
                # here is a lifecycle error rather than state that may be
                # force-dropped. Invalidate before every partial reload; a
                # multi-call update session must not expose outputs from an
                # earlier weight bucket through the persistent cache.
                self.engine.invalidate_multimodal_encoder_cache()
                self.engine.model_engine.model_loader.reload(
                    self.engine.model_engine.model, weights, allow_partial_loading=True
                )
                del weights
                torch.cuda.ipc_collect()
            else:
                logger.info("Finalize update weights")
                self.finalize_weight_update()
                moe_load_balancer = getattr(self.engine.model_engine, "moe_load_balancer", None)
                if isinstance(moe_load_balancer, BaseMoeLoadBalancer):
                    moe_load_balancer.register_weight_slots_after_to_cuda()
                    logger.info("moe_load_balancer finalizing model...")
                    moe_load_balancer.finalize_model()
                    logger.info("moe_load_balancer finalize model done")
                # Finalization can post-process weights; drop outputs encoded
                # since the last bucket reload.
                self.engine.invalidate_multimodal_encoder_cache()
                delattr(self.engine.model_engine.model, "first_pre_reload_weights")

                # Done once after all buckets to avoid per-bucket cleanup overhead.
                gc.collect()
                torch.cuda.ipc_collect()
                torch.cuda.empty_cache()
                self.finish_weight_update()
                self.engine.sampler.fail_nonfinite_logits = True

        except Exception as e:
            self.engine.model_engine.model_loader.abort_update_weights()
            if hasattr(self.engine.model_engine.model, "first_pre_reload_weights"):
                delattr(self.engine.model_engine.model, "first_pre_reload_weights")
            logger.error("Encountered an error in update_weights")
            raise e

    @control_action_decorator
    def reset_prefix_cache(self) -> None:
        """Invalidate the KV cache prefix reuse state after weight updates.

        Drains in-flight requests first, like update_weights(): clearing the reuse state
        detaches the whole radix tree, and a request that is still holding blocks from it
        would go on committing into the detached subtree.

        Raises:
            RuntimeError: If a KV cache connector loads or saves KV, because the reset
                cannot clear the connector store.
        """
        self._reject_kv_connector_store("reset_prefix_cache")
        self.engine.reset_prefix_cache()

    @control_action_decorator
    def wait_for_engine_idle(self) -> None:
        """Block until the engine has no active or queued requests."""
        pass

    def check_weights_updated(self) -> bool:
        """Check if the weights are updated to 0."""
        weights_updated = True
        for name, p in self.engine.model_engine.model.named_parameters():
            weights_updated = weights_updated and torch.allclose(p, torch.zeros_like(p))
        return weights_updated

    def start_profile(self):
        torch.cuda.profiler.start()

    def stop_profile(self):
        torch.cuda.profiler.stop()
