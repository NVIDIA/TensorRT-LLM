# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import collections
import ctypes
import datetime
import errno
import hashlib
import inspect
import io
import logging
import math
import os
import re
import sys
import tempfile
import threading
import time
import traceback
import warnings
import weakref
from contextlib import nullcontext
from functools import wraps
from pathlib import Path
from queue import Empty, Queue
from typing import (Any, Callable, ContextManager, Iterable, List, Optional,
                    Set, Tuple, Type, get_type_hints)

import filelock
import huggingface_hub
import psutil
import torch
from huggingface_hub import snapshot_download
from pydantic import BaseModel
from tqdm.auto import tqdm

from tensorrt_llm.logger import Singleton, logger


class StrictBaseModel(BaseModel):
    """
    A base model that forbids arbitrary fields.

    All user-facing configuration classes should inherit from this to ensure
    typos and invalid fields are caught at validation time.
    """

    class Config:
        extra = "forbid"


def print_traceback_on_error(func):

    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            # Imported here: executor.utils imports this module.
            from ..executor.utils import is_request_rejection
            logger_debug(f"Exception in {func.__name__}: {e}\n", "red")
            if not is_request_rejection(e):  # a client error
                traceback.print_exc()
            raise e

    return wrapper


def print_colored(message,
                  color: Optional[str] = None,
                  writer: io.TextIOWrapper = sys.stderr):
    colors = dict(
        grey="\x1b[38;20m",
        yellow="\x1b[33;20m",
        red="\x1b[31;20m",
        bold_red="\x1b[31;1m",
        bold_green="\033[1;32m",
        green="\033[0;32m",
        cyan="\033[0;36m",
    )
    reset = "\x1b[0m"

    if color:
        writer.write(colors[color] + message + reset)
    else:
        writer.write(message)


def get_current_location(skip_frames: int = 2) -> str:
    """
    Get the current execution location in format 'module.class.function'.

    Args:
        skip_frames: Number of stack frames to skip (default 2 to skip this function and its caller)

    Returns:
        String in format 'module.class.function' or 'module.function' if not in a class
    """
    stack = inspect.stack()
    if len(stack) <= skip_frames:
        return "unknown"

    frame = stack[skip_frames]
    module_name = frame.frame.f_globals.get('__name__', 'unknown')
    function_name = frame.function

    # Try to determine if we're in a class method
    class_name = None
    if 'self' in frame.frame.f_locals:
        # This is likely an instance method
        obj = frame.frame.f_locals['self']
        class_name = obj.__class__.__name__
    elif 'cls' in frame.frame.f_locals:
        # This might be a class method
        cls = frame.frame.f_locals['cls']
        if inspect.isclass(cls):
            class_name = cls.__name__

    # Build the location string
    if class_name:
        return f"{module_name}.{class_name}.{function_name}"
    else:
        return f"{module_name}.{function_name}"


def logger_debug_enabled() -> bool:
    """Check the explicit debug channel and effective DEBUG levels.

    Module overrides resolve to llmapi, matching logger_debug. Python logging
    filters and handler levels are not checked.
    """
    return enable_llmapi_debug() or (logger.is_debug_enabled()
                                     and logger.python_logger.isEnabledFor(
                                         logging.DEBUG))


def logger_debug(message,
                 color: Optional[str] = None,
                 writer: io.TextIOWrapper = sys.stderr):
    """ Print the message if the llmapi debug mode is enabled. Fallback to logger.debug if not. """
    if enable_llmapi_debug():
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        location = get_current_location()
        cur_dualname = "..." + location[-47:] if len(
            location) > 50 else location
        print_colored(f"{timestamp} [{cur_dualname}]", "bold_green", writer)
        print_colored(f" {message}\n", color, writer)
        writer.flush()
    else:
        # Fallback to logger.debug
        logger.debug(message)


def file_with_glob_exists(directory, glob) -> bool:
    path = Path(directory)
    for file_path in path.glob(glob):
        if file_path.is_file():
            return True
    return False


def file_with_suffix_exists(directory, suffix) -> bool:
    return file_with_glob_exists(directory, f'*{suffix}')


def get_device_count() -> int:
    return torch.cuda.device_count() if torch.cuda.is_available() else 0


def get_total_gpu_memory(device: int) -> int:
    # Compat for no GPU environment, only for device=0.
    # Otherwise, the caller should ensure there are that many GPUs.
    if device == 0 and get_device_count() == 0:
        return 0

    return torch.cuda.get_device_properties(device).total_memory


class GpuArch:

    @staticmethod
    def get_arch() -> int:
        return get_gpu_arch()

    @staticmethod
    def is_post_hopper() -> bool:
        return get_gpu_arch() >= 9

    @staticmethod
    def is_post_ampere() -> bool:
        return get_gpu_arch() >= 8


def get_gpu_arch(device: int = 0) -> int:
    return torch.cuda.get_device_properties(device).major


def is_directory_empty(directory: Path) -> bool:
    return not any(directory.iterdir())


class ExceptionHandler(metaclass=Singleton):

    def __init__(self):
        self._sys_excepthook: Callable = sys.excepthook
        self._obj_refs_and_callbacks: List[Tuple[weakref.ReferenceType,
                                                 str]] = []

    def __call__(self, exc_type, exc_value, traceback):
        self._sys_excepthook(exc_type, exc_value, traceback)

        for obj_ref, callback_name in self._obj_refs_and_callbacks:
            if (obj := obj_ref()) is not None:
                callback = getattr(obj, callback_name)
                callback()

    def register(self, obj: Any, callback_name: str):
        assert callable(getattr(obj, callback_name, None))
        self._obj_refs_and_callbacks.append((weakref.ref(obj), callback_name))


exception_handler = ExceptionHandler()
sys.excepthook = exception_handler

# Use the system temporary directory to share the cache
temp_dir = tempfile.gettempdir()


def get_file_lock(model_name: str,
                  cache_dir: Optional[str] = None) -> filelock.FileLock:
    # Hash the model name to avoid invalid characters in the lock file path
    hashed_model_name = hashlib.sha256(model_name.encode()).hexdigest()

    cache_dir = cache_dir or temp_dir
    os.makedirs(cache_dir, exist_ok=True)

    lock_file_path = os.path.join(cache_dir, f"{hashed_model_name}.lock")

    return filelock.FileLock(lock_file_path)


class DisabledTqdm(tqdm):

    def __init__(self, *args, **kwargs):
        kwargs["disable"] = True
        super().__init__(*args, **kwargs)


def split_hf_repo_subfolder(model: str) -> Tuple[str, Optional[str]]:
    """Split ``owner/repo/sub/dir`` into the repo id and the subfolder.

    A model that ships a component in a subfolder of its repository, such as a
    speculative drafter, names it as ``owner/repo/<subfolder>``. Anything that
    is not a relative path of at least three parts is returned unchanged.
    """
    parts = model.split("/")
    if (len(parts) < 3 or model.startswith((".", "/")) or not all(parts)
            or any(part in (".", "..") for part in parts)):
        return model, None
    return "/".join(parts[:2]), "/".join(parts[2:])


def download_hf_model(model: str, revision: Optional[str] = None) -> Path:
    """Download a HuggingFace repo, or only ``<subfolder>`` of ``owner/repo/<subfolder>``.

    Returns the local directory of the repo, or of the subfolder.
    """
    repo_id, subfolder = split_hf_repo_subfolder(model)
    if subfolder is None:
        download_kwargs = {"ignore_patterns": ["original/**/*"]}
    else:
        download_kwargs = {"allow_patterns": [f"{subfolder}/*"]}
    logger.info(f"Downloading model {model} from HuggingFace")
    with get_file_lock(model):
        hf_folder = snapshot_download(
            repo_id,
            local_files_only=huggingface_hub.constants.HF_HUB_OFFLINE,
            revision=revision,
            tqdm_class=DisabledTqdm,
            **download_kwargs)
    logger.info(f"Finished downloading model {model} from HuggingFace")
    model_dir = Path(hf_folder)
    if subfolder is not None:
        model_dir = model_dir / subfolder
        if not model_dir.is_dir():
            raise FileNotFoundError(
                f"HuggingFace repo {repo_id} has no subfolder {subfolder!r}.")
    return model_dir


def download_hf_partial(model: str,
                        allow_patterns: List[str],
                        revision: Optional[str] = None) -> Path:
    """Download a partial model from HuggingFace, preserving ``owner/repo/<subfolder>`` support.

    Args:
        model: The model name or path (optionally ``owner/repo/<subfolder>``).
        allow_patterns: The patterns to allow for the model.
        revision: The revision to use for the model.

    Returns:
        The path to the downloaded model (or subfolder when specified).
    """
    repo_id, subfolder = split_hf_repo_subfolder(model)
    effective_patterns = ([f"{subfolder}/{p}" for p in allow_patterns]
                          if subfolder is not None else allow_patterns)
    with get_file_lock(repo_id):
        hf_folder = snapshot_download(
            repo_id,
            local_files_only=huggingface_hub.constants.HF_HUB_OFFLINE,
            revision=revision,
            allow_patterns=effective_patterns,
            tqdm_class=DisabledTqdm)
    model_dir = Path(hf_folder)
    if subfolder is not None:
        model_dir = model_dir / subfolder
        if not model_dir.is_dir():
            raise FileNotFoundError(
                f"HuggingFace repo {repo_id} has no subfolder {subfolder!r}.")
    return model_dir


def download_hf_pretrained_config(model: str,
                                  revision: Optional[str] = None) -> Path:
    return download_hf_partial(model, ["config.json"], revision)


def append_docstring(docstring: str):
    ''' A decorator to append a docstring to a function. '''

    def decorator(fn):
        fn.__doc__ = (fn.__doc__ or '') + docstring
        return fn

    return decorator


def set_docstring(docstring: str):
    ''' A decorator to set a docstring to a function. '''

    def decorator(fn):
        fn.__doc__ = docstring
        return fn

    return decorator


def get_directory_size_in_gb(directory: Path) -> float:
    """ Get the size of the directory. """
    if not (directory.is_dir() and directory.exists()):
        raise ValueError(f"{directory} is not a directory.")
    total_size = 0
    for dirpath, dirnames, filenames in os.walk(directory):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            total_size += os.path.getsize(fp)
    return total_size / 1024**3  # GB


class ManagedThread(threading.Thread):
    """ A thread that will put exceptions into an external queue if the task fails.

    There are two approaches to stop the thread:
        1. Set stop_event to stop the loop
        2. Let `task` return False

    Args:
        task (Callable[..., bool]): The task to run repeatedly in the thread, should return False if break the loop.
        error_queue (Queue): The queue to put exceptions into if the task fails.
        name (str): The name of the thread.
        **kwargs: The arguments to pass to the task
    """

    def __init__(self,
                 task: Callable[..., bool],
                 error_queue: Queue,
                 name: Optional[str] = None,
                 stop_event: Optional[threading.Event] = None,
                 context: Optional[ContextManager[Any]] = None,
                 **kwargs):
        super().__init__(name=name)
        self.task = task
        self.error_queue = error_queue
        self.kwargs = kwargs
        self.daemon = True
        self.stop_event = stop_event or threading.Event()
        self.context = context or nullcontext()

    def run(self):
        with self.context:
            while not self.stop_event.is_set():
                task = self.task
                if isinstance(task, weakref.WeakMethod):
                    task = task()
                    if task is None:
                        # Normally, this should not happen.
                        logger.warning("WeakMethod is expired.")
                        break

                try:
                    if not task(**self.kwargs):
                        break
                except Exception as e:
                    logger.error(
                        f"Error in thread {self.name}: {e}\n{traceback.format_exc()}"
                    )
                    self.error_queue.put(e)

        logger.info(f"Thread {self.name} stopped.")

    def stop(self):
        self.stop_event.set()


_enable_llm_debug_ = None


def enable_llm_debug() -> bool:
    ''' Tell whether to enable the debug mode for LLM class.  '''
    global _enable_llm_debug_
    if _enable_llm_debug_ is None:
        _enable_llm_debug_ = os.environ.get("TLLM_LLM_ENABLE_DEBUG", "0") == "1"
    return _enable_llm_debug_


_enable_llmapi_debug_ = None


def enable_llmapi_debug() -> bool:
    global _enable_llmapi_debug_
    if _enable_llmapi_debug_ is None:
        _enable_llmapi_debug_ = os.environ.get("TLLM_LLMAPI_ENABLE_DEBUG",
                                               "0") == "1"
    return _enable_llmapi_debug_


def enable_worker_single_process_for_tp1() -> bool:
    ''' Tell whether to make worker use single process for TP1.
    This is helpful for return-logits performance and debugging. '''
    return os.environ.get("TLLM_WORKER_USE_SINGLE_PROCESS", "0") == "1"


class AsyncQueue:
    """
    A queue-style container that provides both sync and async interface.
    This is used to provide a compatible interface for janus.Queue.
    """

    class EventLoopShutdownError(Exception):
        pass

    class MixedSyncAsyncAPIError(Exception):
        pass

    def __init__(self):
        self._q = collections.deque()
        self._event = asyncio.Event()
        self._tainted = False
        self._loop = asyncio.get_event_loop()
        self._sync_ref = None

    @property
    def sync_q(self):
        # The synchronous view keeps the queue alive. The reverse reference
        # must be weak so unread outputs are released even with GC disabled.
        view = self._sync_ref() if self._sync_ref is not None else None
        if view is None:
            view = _SyncQueue(self, self._loop)
            self._sync_ref = weakref.ref(view)
        return view

    def full(self) -> bool:
        return len(self._q) == self._q.maxlen

    def empty(self) -> bool:
        return not self._q

    def qsize(self) -> int:
        """Return the number of items available at this instant."""
        return len(self._q)

    def put(self, item) -> None:
        self._q.append(item)
        self._event.set()

    # Decoupled put and notify.
    # Deque is thread safe so we can put from outside the event loop.
    # However, we have to schedule notify in event loop because it's not thread safe.
    # In this case the notify part may get scheduled late, to the point that
    # corresponding data in deque may have already been consumed.
    # Avoid firing the event in this case.
    def put_nowait(self, item) -> None:
        self._q.append(item)

    def put_front_nowait(self, item: object) -> None:
        self._q.appendleft(item)

    def notify(self) -> None:
        if self._q:
            self._event.set()

    def unsafe_get(self):
        # Unsafe get taints the queue, renders it unusable by async methods.
        self._tainted = True
        # Use exception to detect empty. Pre-check is not thread safe.
        try:
            return self._q.popleft()
        except IndexError:
            raise asyncio.QueueEmpty() from None

    async def get(self, timeout=None):
        if self._tainted:
            raise AsyncQueue.MixedSyncAsyncAPIError()

        # Blocking path: timeout is None (wait indefinitely)
        if timeout is None:
            # Wait indefinitely until the queue is non-empty.
            # It is necessary to check if the queue is empty after waking.
            # Because multiple waiting coroutines may be awakened simultaneously when a new item entries empty queue.
            # These coroutines will all pop this item from queue, and then raise IndexError.
            while not self._q:
                await self._event.wait()
        # Blocking path: timeout > 0 (timed wait, retry with remaining time).
        elif timeout > 0:
            # Compute the deadline; if the queue is still empty after waking, continue waiting for the remaining time.
            loop = asyncio.get_running_loop()
            deadline = loop.time() + timeout
            while not self._q:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise asyncio.TimeoutError()
                # This may raise asyncio.TimeoutError.
                await asyncio.wait_for(self._event.wait(), timeout=remaining)
        # Non-blocking path: timeout <= 0.
        elif not self._q:
            raise asyncio.QueueEmpty()

        res = self._q.popleft()
        if not self._q:
            self._event.clear()
        return res


class _SyncQueue:
    """
    A simplified Queue that provides a `put` method that is compatible with the asyncio event loop.
    """

    def __init__(self,
                 queue: "AsyncQueue",
                 loop: Optional[asyncio.AbstractEventLoop] = None):
        self._aq = queue
        self._loop = loop or asyncio.get_event_loop()

    def _notify(self) -> None:
        if not self._loop.is_running():
            raise AsyncQueue.EventLoopShutdownError()
        try:
            self._loop.call_soon_threadsafe(self._aq.notify)
        except RuntimeError as error:
            if self._loop.is_closed():
                raise AsyncQueue.EventLoopShutdownError() from error
            raise

    def put(self, item) -> None:
        self._aq.put_nowait(item)
        self._notify()

    def put_nowait(self, item) -> None:
        """ Put item without notify the event. """
        self._aq.put_nowait(item)

    def put_front(self, item: object) -> None:
        """Enqueue ``item`` at the head of the queue and notify the loop."""
        self._aq.put_front_nowait(item)
        self._notify()

    def put_front_nowait(self, item: object) -> None:
        """Enqueue ``item`` at the head of the queue without notifying the loop."""
        self._aq.put_front_nowait(item)

    # Notify many queues in one callback, to cut down context switch overhead.
    @staticmethod
    def _notify_many(queues: Iterable["_SyncQueue"]):
        for queue in queues:
            queue._aq.notify()

    @staticmethod
    def notify_many(loop: asyncio.AbstractEventLoop,
                    queues: List["_SyncQueue"]) -> None:
        """ Notify the events in the loop. """

        if not loop.is_running():
            raise AsyncQueue.EventLoopShutdownError()
        try:
            loop.call_soon_threadsafe(_SyncQueue._notify_many,
                                      frozenset(queues))
        except RuntimeError as error:
            if loop.is_closed():
                raise AsyncQueue.EventLoopShutdownError() from error
            raise

    @property
    def loop(self) -> asyncio.AbstractEventLoop:
        return self._loop

    def full(self) -> bool:
        return self._aq.full()

    def get(self, timeout=None):
        # Here is the WAR for jupyter scenario where trt-llm detects the event loop existence.
        # However, this event loop launched by jupyter rather than trt-llm. It led the GenerationResult initialized
        # w/ AsyncQueue and call the get() unintentionally.

        warnings.warn(
            "LLM API is running in async mode because you have a running event loop,"
            " but you are using sync API. This may lead to potential performance loss."
        )

        # We can't call asyncio.run_coroutine_threadsafe(self._aq.get(), self.loop) and wait the returned Future,
        # since we are in the same event loop, and we can't yield the thread while waiting result.
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            try:
                return self._aq.unsafe_get()
            except asyncio.QueueEmpty:
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        # Match `queue.Queue.get()` semantics; a silent `None` return would be
                        # mis-handled downstream as an unknown response type.
                        raise Empty() from None
                    time.sleep(min(0.01, remaining))
                else:
                    time.sleep(0.01)


def _wake_result_queues(
        refs: tuple[weakref.ReferenceType[AsyncQueue], ...]) -> None:
    for ref in refs:
        if (queue := ref()) is not None:
            try:
                queue.notify()
            except (Exception, asyncio.CancelledError) as exc:
                exc.__traceback__ = None
                logger.error(f"Failed to wake a result reader: {exc}")


def notify_result_queues(loop: asyncio.AbstractEventLoop,
                         queues: Iterable[_SyncQueue]) -> None:
    """Schedule one weak wakeup for a batch, including on a paused loop.

    A synchronous reader can already consume these frames. Retry only the
    notification. A paused loop processes the callback when it resumes.
    """
    refs = None
    for attempt in range(2):
        try:
            if loop.is_closed():
                return
            if refs is None:
                refs = tuple(weakref.ref(q._aq) for q in queues)
            loop.call_soon_threadsafe(_wake_result_queues, refs)
            return
        except (Exception, asyncio.CancelledError) as exc:
            # A retained scheduling error must not keep the dispatcher alive.
            exc.__traceback__ = None
            if attempt:
                logger.error(f"Failed to schedule a result wakeup: {exc}")


def _put_plain_result(queue: Queue,
                      item: object,
                      front: bool,
                      *,
                      fallback: bool = False) -> None:
    # Result queues are unbounded. The reader cannot acquire the mutex
    # until we commit the append or roll back the task count.
    with queue.not_empty:
        count = queue.unfinished_tasks
        queue.not_empty.notify()
        queue.unfinished_tasks = count + 1
        try:
            if fallback:
                append = collections.deque.appendleft if front else collections.deque.append
                append(queue.queue, item)
            elif front:
                queue.queue.appendleft(item)
            else:
                queue._put(item)
        except BaseException:
            queue.unfinished_tasks = count
            raise


def put_result_queue(queue: Queue | _SyncQueue,
                     item: object,
                     *,
                     front: bool = False,
                     notify: bool = True) -> None:
    """Transfer a result to its queue. Only a rejected insertion raises.

    Use notify=False when the dispatcher batches calls to notify_result_queues.
    """
    if isinstance(queue, _SyncQueue):
        wake = (queue, ) if notify else ()
        if front:
            queue.put_front_nowait(item)
        else:
            queue.put_nowait(item)
        if notify:
            notify_result_queues(queue.loop, wake)
    elif isinstance(queue, Queue):
        _put_plain_result(queue, item, front)
    else:
        queue.put(item)


def put_result_error(queue: Queue | _SyncQueue,
                     error: BaseException,
                     *,
                     front: bool = False,
                     notify: bool = True) -> None:
    """Wake existing readers on their shared queue after an insertion fails."""
    if isinstance(queue, _SyncQueue):
        append = collections.deque.appendleft if front else collections.deque.append
        append(queue._aq._q, error)
        if notify:
            notify_result_queues(queue.loop, (queue, ))
    elif isinstance(queue, Queue):
        _put_plain_result(queue, error, front, fallback=True)
    else:
        queue.put(error)


def put_queue_front(queue: object,
                    item: object,
                    *,
                    notify: bool = True) -> None:
    """Enqueue ``item`` ahead of unread entries in a ``_SyncQueue`` or ``queue.Queue``.

    The consumer pops from the left without a lock, so the backlog is never cleared:
    ``appendleft`` keeps the deque non-empty for a consumer that already saw it non-empty.
    When ``notify`` is False on a ``_SyncQueue``, the caller is responsible for batch-notifying
    its event loop via :meth:`_SyncQueue.notify_many`.
    """
    if isinstance(queue, _SyncQueue):
        if notify:
            queue.put_front(item)
        else:
            queue.put_front_nowait(item)
        return
    if isinstance(queue, Queue):
        _put_plain_result(queue, item, front=True)
        return
    put = getattr(queue, "put", None)
    if callable(put):
        put(item)


def get_numa_aware_cpu_affinity(device_id):
    '''Query NVML for NUMA-aware CPU affinity for the specified CUDA device.

    Args:
        device_id: The CUDA device ID to query for optimal CPU affinity.
                   This is the logical CUDA device index (after
                   CUDA_VISIBLE_DEVICES remapping). The function will
                   resolve it to the physical NVML device index.

    Returns:
        List of CPU IDs representing the optimal CPU affinity mask for the device.

    Raises:
        pynvml.NVMLError: If NVML operations fail or device_id is invalid.
    '''
    cpu_count = psutil.cpu_count()

    # If this is not a NUMA system, or we hit an exception, default to
    # unconstrained CPU affinity
    cpu_affinity = list(range(cpu_count))

    if not os.path.isdir("/sys/devices/system/node/node1"):
        return cpu_affinity

    try:
        # initialize NVML
        import pynvml
        pynvml.nvmlInit()

        # Resolve the physical NVML device index from the logical CUDA
        # device_id.  NVML always enumerates *all* GPUs on the system
        # regardless of CUDA_VISIBLE_DEVICES, so when the user restricts
        # visibility (e.g. CUDA_VISIBLE_DEVICES=3,4), logical device 0
        # actually corresponds to physical GPU 3.
        cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if cuda_visible is not None and cuda_visible.strip():
            visible_tokens = [
                x.strip() for x in cuda_visible.split(",") if x.strip()
            ]
            if 0 <= device_id < len(visible_tokens):
                token = visible_tokens[device_id]
                if token.isdigit():
                    nvml_device_id = int(token)
                else:
                    logger.warning(
                        f"CUDA_VISIBLE_DEVICES token '{token}' is non-numeric; "
                        f"falling back to device_id ({device_id}) as NVML index."
                    )
                    nvml_device_id = device_id
            else:
                logger.warning(
                    f"device_id {device_id} exceeds CUDA_VISIBLE_DEVICES "
                    f"list length ({len(visible_tokens)}), falling back to "
                    f"device_id as NVML index.")
                nvml_device_id = device_id
        else:
            nvml_device_id = device_id

        # Get the number of bits per ulong
        c_ulong_bits = ctypes.sizeof(ctypes.c_ulong) * 8

        # Determine how large our cpu set array from NVML needs to be
        cpu_set_size = math.ceil(cpu_count / c_ulong_bits)

        # Get the optimal CPU affinity for this device according to the NUMA
        # topology
        handle = pynvml.nvmlDeviceGetHandleByIndex(nvml_device_id)
        affinity_masks = pynvml.nvmlDeviceGetCpuAffinity(handle, cpu_set_size)

        # Convert CPU masks to python list
        cpu_affinity = []
        for cpu_id in range(cpu_count):
            mask_array_index = cpu_id // c_ulong_bits
            mask_bit_index = cpu_id % c_ulong_bits
            if affinity_masks[mask_array_index] & (1 << mask_bit_index):
                cpu_affinity.append(cpu_id)
    finally:
        try:
            pynvml.nvmlShutdown()
        except:
            pass  # Ignore shutdown errors

    return cpu_affinity


def parse_cpu_list(spec: str) -> Set[int]:
    """``"132-175,308-351"`` -> the set of CPU ids it names (empty for an empty spec)."""
    cpus: Set[int] = set()
    for part in (spec or "").replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.update(range(int(lo), int(hi) + 1))
        else:
            cpus.add(int(part))
    return cpus


WORKER_AFFINITY_EXCLUDE_ENV = "TLLM_WORKER_AFFINITY_EXCLUDE_CPUS"
WORKER_AFFINITY_MIN_CPUS = 8


def exclude_cpus_from_affinity(cpus: List[int],
                               spec: str,
                               *,
                               min_cpus: int = WORKER_AFFINITY_MIN_CPUS
                               ) -> Tuple[List[int], List[int]]:
    """Drop the CPUs named by ``spec`` from ``cpus`` unless too few would remain.

    Returns ``(kept, dropped)``; ``dropped`` is empty when nothing was removed
    (empty spec, no overlap, or fewer than ``min_cpus`` would be left).
    """
    try:
        excluded = parse_cpu_list(spec)
    except ValueError:
        logger.warning(
            f"Ignoring malformed {WORKER_AFFINITY_EXCLUDE_ENV}={spec!r}; "
            "CPU affinity is left unfiltered.")
        return list(cpus), []
    if not excluded:
        return list(cpus), []
    kept = [c for c in cpus if c not in excluded]
    dropped = [c for c in cpus if c in excluded]
    if not dropped:
        return list(cpus), []
    if len(kept) < min_cpus:
        logger.warning(f"Ignoring {WORKER_AFFINITY_EXCLUDE_ENV}={spec!r}: only "
                       f"{len(kept)} CPUs would remain, fewer than {min_cpus}.")
        return list(cpus), []
    return kept, dropped


def _set_affinity_all_threads(cpus: list[int]) -> tuple[int, int]:
    """Best-effort bind of this process's threads to `cpus`.

    sched_setaffinity(pid) only binds the main thread, so threads created
    earlier (MPI, communication and I/O helpers) would keep their old mask.
    Binds each TID from one `/proc/self/task` snapshot: threads created
    concurrently may be missed, later ones inherit their creator's mask.

    Returns `(bound, attempted)`. Threads that exit during the walk count
    towards neither, so `(0, 0)` means nothing was rebound.
    """
    if not cpus:
        # An empty mask is EINVAL for every thread.
        logger.warning("Refusing to apply an empty CPU affinity mask; the "
                       "affinity of this process is left unchanged.")
        return 0, 0

    if not os.path.isdir("/proc/self/task"):
        # No procfs to enumerate TIDs. psutil is process-wide on Windows and
        # FreeBSD; on Linux it degrades to the main thread, as before.
        psutil.Process().cpu_affinity(cpus)
        return 1, 1

    try:
        tids = os.listdir("/proc/self/task")
    except OSError as e:
        # Affinity is a perf knob: degrade, do not fail worker startup.
        logger.warning(f"Could not enumerate /proc/self/task ({e}). The CPU "
                       f"affinity of this process is left unchanged.")
        return 0, 0

    bound = 0
    attempted = 0
    failures = collections.Counter()
    for tid in tids:
        try:
            os.sched_setaffinity(int(tid), cpus)
        except ProcessLookupError:
            # Exited after the snapshot; expected and benign.
            continue
        except OSError as e:
            attempted += 1
            failures[errno.errorcode.get(e.errno, e.errno)] += 1
        else:
            attempted += 1
            bound += 1

    if failures:
        logger.warning(
            f"Could not set the CPU affinity of {attempted - bound} of "
            f"{attempted} threads ({dict(failures)}). Those threads keep "
            f"their previous affinity mask.")
    return bound, attempted


def _reapply_current_thread_affinity_to_all_threads() -> tuple[int, int]:
    """Rebind existing threads to the calling thread's current CPU mask.

    This refreshes the snapshot taken by configure_cpu_affinity after
    model and KV-cache initialization may have created more threads. It does
    not choose or change the affinity policy.
    """
    if not hasattr(os, "sched_getaffinity"):
        return 0, 0
    try:
        cpus = list(os.sched_getaffinity(0))
    except OSError as e:
        logger.warning(
            f"Could not read the calling thread's CPU affinity before "
            f"starting executor threads: {e}.")
        return 0, 0
    return _set_affinity_all_threads(cpus)


def worker_affinity_managed() -> bool:
    """Whether TensorRT-LLM manages its worker threads' CPU affinity.

    False when ``TLLM_NUMA_AWARE_WORKER_AFFINITY`` is set to anything but 1 (the
    user configures affinity, e.g. with numactl or a container cpuset). Every
    affinity change of a worker -- ``configure_cpu_affinity`` and the executor
    thread pinning a model opts into -- follows this one decision.
    """
    return os.environ.get("TLLM_NUMA_AWARE_WORKER_AFFINITY") in (None, "1")


def configure_cpu_affinity(device_id: int) -> None:
    """Probe and configure the CPU affinity of the calling process based on NUMA topology.

    Args:
        device_id: The CUDA device ID to determine optimal CPU affinity.

    Note:
        Applies to every thread observed, not just the main thread; see
        `_set_affinity_all_threads`. In a process shared with caller code that
        includes non-worker threads, and the mask is not restored at shutdown.
        If the process already has constrained affinity, a warning is logged.
        Configuration is handled as follows:
            TLLM_NUMA_AWARE_WORKER_AFFINITY = <unset>
                -> Affinity is automatically configured if it is unconstrained,
                   and deleted if it is constrained externally by the user.
            TLLM_NUMA_AWARE_WORKER_AFFINITY = 1
                -> Affinity is unconditionally auto-configured.
            TLLM_NUMA_AWARE_WORKER_AFFINITY = 0 or any other value
                -> Affinity is unconditionally _not_ auto-configured.
    """
    pid = os.getpid()
    process = psutil.Process(pid)
    cpu_affinity = process.cpu_affinity()

    all_cpus = list(range(psutil.cpu_count()))

    constrained_affinity = (cpu_affinity != all_cpus)
    numa_aware_affinity = os.environ.get("TLLM_NUMA_AWARE_WORKER_AFFINITY")

    # If affinity is constrained but the user hasn't explicitly
    # requested NUMA-aware affinity, remove the constraints.
    if constrained_affinity:
        logger.warning(
            f"Worker process {pid} is affined to run on the following CPUs: "
            f"{cpu_affinity} (subset of all logical CPUs). This may harm "
            f"performance if set incorrectly.")
        if numa_aware_affinity is None:
            logger.warning(f"Worker process {pid} has constrained CPU affinity "
                           f"but `TLLM_NUMA_AWARE_WORKER_AFFINITY` is not set. "
                           f"Removing CPU affinity constraints.")
            bound, attempted = _set_affinity_all_threads(all_cpus)
            if bound < attempted:
                logger.warning(
                    f"Worker process {pid} could only remove the CPU affinity "
                    f"constraints of {bound} of {attempted} threads.")

    # If affinity is unconstrained and the user hasn't explicitly
    # prohibited it or the user has explicitly requested it, choose the
    # optimal affinity based upon the NUMA topology
    if ((numa_aware_affinity is None and not constrained_affinity)
            or (numa_aware_affinity == "1")):
        numa_cpus = get_numa_aware_cpu_affinity(device_id)
        # Keep the worker off the CPUs reserved for co-located services (for
        # example request-serving and agent-runner processes pinned to a slice
        # of one socket); without this exclusion the TP ranks whose GPUs sit on
        # that socket share those cores with them and their host path runs
        # 2-3x slower than the other ranks', so every all-reduce waits for them.
        exclude_spec = os.environ.get(WORKER_AFFINITY_EXCLUDE_ENV, "")
        numa_cpus, dropped = exclude_cpus_from_affinity(numa_cpus, exclude_spec)
        bound, attempted = _set_affinity_all_threads(numa_cpus)
        if bound == 0:
            logger.warning(
                f"Worker process {pid} could not set the NUMA-aware CPU "
                f"affinity of any thread. It will run without NUMA pinning, "
                f"which may impact performance.")
        else:
            logger.info(
                f"Worker process {pid} CPU affinity set to "
                f"{process.cpu_affinity()} for optimal NUMA-aware scheduling "
                f"({bound}/{attempted} threads" +
                (f"; {len(dropped)} service CPUs excluded: {dropped[0]}-{dropped[-1]}"
                 if dropped else "") + ").")


def generate_api_docs_as_docstring(model: Type[BaseModel],
                                   include_annotations=False,
                                   indent="") -> str:
    """
    Generates API documentation for a Pydantic BaseModel, formatted as a
    Python docstring.

    Args:
        model: The Pydantic BaseModel class.

    Returns:
        A string containing the API documentation formatted as a docstring.
    """
    docstring_lines = []

    if include_annotations:
        # Class docstring
        if model.__doc__:
            docstring_lines.append(model.__doc__.strip())
            docstring_lines.append(
                "")  # Add a blank line after the class docstring

        docstring_lines.append(f"{indent}Args:")

    schema = model.schema()
    type_hints = get_type_hints(model)
    type_alias = {
        'integer': 'int',
        'number': 'float',
        'boolean': 'bool',
        'string': 'str',
        'array': 'list',
    }

    for field_name, field_info in schema['properties'].items():
        if field_name.startswith("_"):  # skip private fields
            continue
        if field_info.get("status", None) == "deprecated":
            continue

        field_type = field_info.get('type', None)
        field_description = field_info.get('description', '')
        field_default = field_info.get('default', None)
        field_required = field_name in schema.get('required', [])

        # Get full type path from type hints if available
        if field_type:
            type_str = type_alias.get(field_type, field_type)
        elif field_name in type_hints:
            type_str = str(type_hints[field_name])
            type_str = type_str.replace("typing.", "")
            # Extract just the class name from full class path
            for regex in [r"<class '([^']+)'>", r"<enum '([^']+)'>"]:
                if (match := re.match(regex, type_str)) is not None:
                    type_str = match.group(1)
                    break
        else:
            type_str = field_type or 'Any'

        # Format the argument documentation with 12 spaces indent for args
        arg_line = f"{indent}    {field_name} ({type_str}): "
        if status := field_info.get("status", None):
            arg_line += f":tag:`{status}` "
        elif LABEL_STABLE_APIS:
            arg_line += f":tag:`stable` "

        if field_description:
            arg_line += field_description.split('\n')[0]  # First line with type

        docstring_lines.append(arg_line)

        # Add remaining description lines and default value with 16 spaces indent
        if field_description and '\n' in field_description:
            remaining_lines = field_description.split('\n')[1:]
            for line in remaining_lines:
                docstring_lines.append(f"{indent}        {line}")

        if not field_required or field_default is not None:
            default_str = str(
                field_default) if field_default is not None else "None"
            docstring_lines[-1] += f" Defaults to {default_str}."

    if include_annotations:
        docstring_lines.append("")  # Empty line before Returns
        return_annotation = "None"  # Default to None, adjust if needed
        docstring_lines.append(
            f"{indent}Returns:\n{indent}    {return_annotation}")

    return "\n".join(docstring_lines)


def get_type_repr(cls):
    """Handle built-in types gracefully. """
    module_name = cls.__module__
    if module_name == 'builtins':  # Special case for built-in types
        return cls.__qualname__
    return f"{module_name}.{cls.__qualname__}"


LABEL_STABLE_APIS: bool = True
""" Whether to label the stable APIs with `stable` tags. """


class ApiParamTagger:
    ''' A helper to tag the api doc according to the status of the fields.
    The status is set in the json_schema_extra of the field.
    '''

    def __call__(self, cls: Type[BaseModel]) -> None:
        """ The main entry point to tag the api doc. """
        if cls.__name__ in ["LlmArgs", "TorchLlmArgs"]:
            # TODO: apply this to other classes
            self._process_pydantic_model(cls)

    def _process_pydantic_model(self, cls: Type[BaseModel]) -> None:
        """Process the Pydantic model to add tags to the fields.
        """
        for field_name, field_info in cls.model_fields.items():
            if field_info.json_schema_extra and 'status' in field_info.json_schema_extra:
                status = field_info.json_schema_extra['status']
                self._amend_pydantic_field_description_with_tags(
                    cls, [field_name], status)
            else:
                self._amend_pydantic_field_description_with_tags(
                    cls, [field_name], "stable")

    def _amend_pydantic_field_description_with_tags(self, cls: Type[BaseModel],
                                                    field_names: list[str],
                                                    tag: str) -> None:
        """Amend the description of the fields with tags.
        e.g. :tag:`beta` or :tag:`prototype`
        Args:
            cls: The Pydantic BaseModel class.
            field_names: The names of the fields to amend.
            tag: The tag to add to the fields.
        """
        assert field_names
        for field_name in field_names:
            field = cls.model_fields[field_name]
            cls.model_fields[
                field_name].description = f":tag:`{tag}` {field.description}"
        cls.model_rebuild(force=True)


def tag_llm_params():
    from tensorrt_llm.llmapi.llm_args import LlmArgs
    ApiParamTagger()(LlmArgs)


class ApiStatusRegistry:
    ''' A registry to store the status of the api.

    usage:

    @ApiStatusRegistry.set_api_status("beta")
    def my_method(self, *args, **kwargs):
        pass

    class App:
        @ApiStatusRegistry.set_api_status("beta")
        def my_method(self, *args, **kwargs):
            pass
    '''
    method_to_status = {}

    @classmethod
    def set_api_status(cls, status: str):

        def decorator(func):
            # Use qualified name to support class methods
            if func.__qualname__ in cls.method_to_status:
                logger.debug(
                    f"Method {func.__qualname__} already has a status, skipping the decorator"
                )
                return func
            cls.method_to_status[func.__qualname__] = status
            func.__doc__ = cls.amend_api_doc_with_status_tags(func)
            return func

        return decorator

    @classmethod
    def get_api_status(cls, method: Callable) -> Optional[str]:
        return cls.method_to_status.get(method.__qualname__, None)

    @classmethod
    def amend_api_doc_with_status_tags(cls, method: Callable) -> str:
        status = cls.get_api_status(method)
        if status is None:
            return method.__doc__
        return f":tag:`{status}` {method.__doc__}"


set_api_status = ApiStatusRegistry().set_api_status
get_api_status = ApiStatusRegistry().get_api_status
