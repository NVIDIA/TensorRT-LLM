# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import copy
import gc
import inspect
import json
import linecache
import math
import os
import socket
import struct
import sys
import tempfile
import threading
import trace
import traceback
import weakref
from collections.abc import Mapping
from contextlib import contextmanager
from ctypes import byref
from enum import EnumMeta
from functools import lru_cache, partial, wraps
from typing import Any, Callable, Dict, List, Optional, Sequence, TypeVar, Union

import numpy as np
import nvtx
from mpi4py import MPI
from mpi4py.util import pkl5
from typing_extensions import ParamSpec

# isort: off
import torch

try:
    from cuda.bindings import runtime as cudart
except ImportError:
    from cuda import cudart

try:
    from pynvml import (
        NVMLError,
        nvmlDeviceGetCount,
        nvmlDeviceGetHandleByIndex,
        nvmlDeviceGetHandleByUUID,
        nvmlDeviceGetTotalEnergyConsumption,
        nvmlInit,
        nvmlShutdown,
    )

    has_nvml = True
except ImportError:
    has_nvml = False
# isort: on

from tensorrt_llm.bindings import (DataType, LayerType, global_steady_clock_now,
                                   steady_clock_now)
from tensorrt_llm.bindings.BuildInfo import ENABLE_MULTI_DEVICE
from tensorrt_llm.logger import logger

# numpy doesn't know bfloat16, define abstract binary type instead
np_bfloat16 = np.dtype('V2', metadata={"dtype": "bfloat16"})
np_float8 = np.dtype('V1', metadata={"dtype": "float8"})


def get_hf_rope_theta(config: Any, default: float = 10000.0) -> float:
    """Return RoPE ``theta`` from a Hugging Face ``PreTrainedConfig``-like object.

    Transformers v5+ nests ``rope_theta`` under ``rope_parameters`` for several
    models (e.g. LLaMA); older releases expose ``config.rope_theta`` directly.
    """
    theta = getattr(config, "rope_theta", None)
    if theta is not None:
        return float(theta)
    rope_params = getattr(config, "rope_parameters", None)
    if isinstance(rope_params, dict):
        theta = rope_params.get("rope_theta")
        if theta is not None:
            return float(theta)
    return default


def torch_to_numpy(x: torch.Tensor):
    assert isinstance(x, torch.Tensor), \
        f'x must be a torch.Tensor object, but got {type(x)}.'
    if x.dtype == torch.bfloat16:
        return x.view(torch.int16).detach().cpu().numpy().view(np_bfloat16)
    elif x.dtype == torch.float8_e4m3fn:
        return x.view(torch.int8).detach().cpu().numpy().view(np_float8)
    else:
        return x.detach().cpu().numpy()


def numpy_to_torch(x):
    if x.dtype == np_bfloat16:
        return torch.from_numpy(x.view(np.int16)).view(torch.bfloat16)
    elif x.dtype == np_float8:
        return torch.from_numpy(x.view(np.int8)).view(torch.float8_e4m3fn)
    else:
        return torch.from_numpy(x)


def get_steady_clock_now_in_seconds() -> float:
    """Time from the C++ runtime's steady clock, in seconds.

    Use this raw clock for elapsed durations. For absolute metrics timestamps
    and rank-adjusted clock calibration, use AdjustedSteadyClock or
    get_global_steady_clock_now_in_seconds.
    """
    return steady_clock_now().total_seconds()


def get_global_steady_clock_now_in_seconds() -> float:
    """Time from the runtime's rank-adjusted steady clock, in seconds."""
    return global_steady_clock_now().total_seconds()


class AdjustedSteadyClock:
    """Steady clock mapped into a shared reference clock domain.

    The C++ runtime first aligns every rank to its rank-0 steady clock. The
    reference offset then maps that process-wide clock into the frontend or
    disaggregated-server domain used to combine request metrics.
    """

    def __init__(
        self,
        reference_offset: float = 0,
        time_source: Callable[[],
                              float] = get_global_steady_clock_now_in_seconds,
    ) -> None:
        self._time_source = time_source
        self.set_reference_offset(reference_offset)

    def set_reference_offset(self, reference_offset: float) -> None:
        reference_offset = float(reference_offset)
        if not math.isfinite(reference_offset):
            raise ValueError("reference_offset must be finite")
        self._reference_offset = reference_offset

    def now(self) -> float:
        """Return current time in the configured reference clock domain."""
        return self.to_reference_time(self._time_source())

    def to_reference_time(self, timestamp: float) -> float:
        """Map a rank-adjusted steady-clock timestamp to the reference domain."""
        return float(timestamp) + self._reference_offset


def CUASSERT(cuda_ret):
    err = cuda_ret[0]
    if err != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(
            f"CUDA ERROR: {err}, error code reference: https://nvidia.github.io/cuda-python/module/cudart.html#cuda.cudart.cudaError_t"
        )
    if len(cuda_ret) > 1:
        return cuda_ret[1:]
    return None


def numpy_to_dtype(x, dtype: str):
    if str_dtype_to_np(dtype) == x.dtype:
        return x
    if x.dtype not in [np_bfloat16, np_float8
                       ] and dtype not in ['bfloat16', 'fp8']:
        return x.astype(str_dtype_to_np(dtype))
    else:
        return torch_to_numpy(numpy_to_torch(x).to(str_dtype_to_torch(dtype)))


fp32_array = partial(np.array, dtype=np.float32)
fp16_array = partial(np.array, dtype=np.float16)
int32_array = partial(np.array, dtype=np.int32)
int64_array = partial(np.array, dtype=np.int64)
bool_array = partial(np.array, dtype=np.bool_)


def bf16_array(x):
    x = torch.tensor(x, dtype=torch.bfloat16)
    x = torch_to_numpy(x)
    return x


def copy_torch_to_numpy(x: torch.Tensor, ndarray: np.array):
    if x.dtype == torch.bfloat16:
        torch.from_numpy(ndarray.view(np.int16)).copy_(x.view(torch.int16))
    elif x.dtype == torch.float8_e4m3fn:
        torch.from_numpy(ndarray.view(np.int8)).copy_(x.view(torch.int8))
    else:
        torch.from_numpy(ndarray).copy_(x)
    return ndarray


def torch_version():
    return torch.__version__


_str_to_np_dict = dict(
    float16=np.float16,
    float32=np.float32,
    int64=np.int64,
    int32=np.int32,
    int8=np.int8,
    uint8=np.uint8,
    bool=np.bool_,
    bfloat16=np_bfloat16,
    fp8=np_float8,
)


def str_dtype_to_np(dtype):
    ret = _str_to_np_dict.get(dtype)
    assert ret is not None, f'Unsupported dtype: {dtype}'
    return ret


_str_to_torch_dtype_dict = dict(
    bfloat16=torch.bfloat16,
    float16=torch.float16,
    float32=torch.float32,
    int64=torch.int64,
    int32=torch.int32,
    int8=torch.int8,
    uint8=torch.uint8,
    bool=torch.bool,
    fp8=torch.float8_e4m3fn,
)


def str_dtype_to_torch(dtype):
    ret = _str_to_torch_dtype_dict.get(dtype)
    assert ret is not None, f'Unsupported dtype: {dtype}'
    return ret


_str_to_binding_dtype_dict = dict(
    bfloat16=DataType.BF16,
    float16=DataType.HALF,
    float32=DataType.FLOAT,
    int64=DataType.INT64,
    int32=DataType.INT32,
    int8=DataType.INT8,
    uint8=DataType.UINT8,
    bool=DataType.BOOL,
    fp8=DataType.FP8,
)
_binding_to_str_dtype = {v: k for k, v in _str_to_binding_dtype_dict.items()}

_binding_dtype_bits = {
    DataType.INT64: 64,
    DataType.FLOAT: 32,
    DataType.INT32: 32,
    DataType.BF16: 16,
    DataType.HALF: 16,
    DataType.BOOL: 8,
    DataType.FP8: 8,
    DataType.INT8: 8,
    DataType.UINT8: 8,
    DataType.NVFP4: 4,
}


def binding_layer_type_to_str(layer_type: LayerType) -> str:
    return layer_type.name.lower()


def binding_to_str_dtype(binding_dtype) -> str:
    ret = _binding_to_str_dtype.get(binding_dtype)
    assert ret is not None, f'Unsupported binding dtype: {binding_dtype}'
    return ret


def binding_to_torch_dtype(binding_dtype) -> torch.dtype:
    ret = _binding_to_str_dtype.get(binding_dtype)
    assert ret is not None, f'Unsupported binding dtype: {binding_dtype}'
    return str_dtype_to_torch(ret)


def binding_dtype_size(dtype: DataType) -> int:
    return get_size_in_bytes(1, dtype)


def get_size_in_bytes(num_elements: int, dtype: DataType):
    total_num_bits = _binding_dtype_bits[dtype] * num_elements
    assert total_num_bits % 8 == 0, f"Total number of bits {total_num_bits} must be divisible by 8"
    return total_num_bits // 8


def str_dtype_to_binding(dtype):
    ret = _str_to_binding_dtype_dict.get(dtype)
    assert ret is not None, f'Unsupported dtype: {dtype}'
    return ret


_torch_dtype_to_str_dict = {v: k for k, v in _str_to_torch_dtype_dict.items()}


def torch_dtype_to_str(dtype):
    return _torch_dtype_to_str_dict[dtype]


_torch_to_np_dtype_dict = {
    torch.bool: np.bool_,
    torch.uint8: np.uint8,
    torch.int8: np.int8,
    torch.int16: np.int16,
    torch.int32: np.int32,
    torch.int64: np.int64,
    torch.float16: np.float16,
    torch.bfloat16: np_bfloat16,
    torch.float8_e4m3fn: np_float8,
    torch.float32: np.float32,
    torch.float64: np.float64,
    torch.complex64: np.complex64,
    torch.complex128: np.complex128,
}


def torch_dtype_to_np(dtype):
    ret = _torch_to_np_dtype_dict.get(dtype)
    assert ret is not None, f'Unsupported dtype: {dtype}'
    return ret


_np_to_torch_dtype_dict = {
    np.bool_: torch.bool,
    np.uint8: torch.uint8,
    np.int8: torch.int8,
    np.int16: torch.int16,
    np.int32: torch.int32,
    np.int64: torch.int64,
    np.float16: torch.float16,
    np_bfloat16: torch.bfloat16,
    np_float8: torch.float8_e4m3fn,
    np.float32: torch.float32,
    np.float64: torch.float64,
    np.complex64: torch.complex64,
    np.complex128: torch.complex128,
}


def np_dtype_to_torch(dtype):
    ret = _np_to_torch_dtype_dict.get(dtype)
    assert ret is not None, f'Unsupported dtype: {dtype}'
    return ret


_torch_to_binding_dtype_dict = {
    torch.float16: DataType.HALF,
    torch.float32: DataType.FLOAT,
    torch.int64: DataType.INT64,
    torch.int32: DataType.INT32,
    torch.int8: DataType.INT8,
    torch.float8_e4m3fn: DataType.FP8,
    torch.qint8: DataType.INT8,
    torch.bool: DataType.BOOL,
    torch.bfloat16: DataType.BF16
}


def torch_dtype_to_binding(dtype):
    ret = _torch_to_binding_dtype_dict.get(dtype)
    assert ret is not None, f'Unsupported dtype: {dtype}'
    return ret


_torch_dtype_to_np_typestr_dict = {
    torch.float16: "<f2",
    torch.float32: "<f4",
    torch.int64: "<i8",
    torch.int32: "<i4",
    torch.int8: "|i1",
    torch.float8_e4m3fn: "|i1",
    torch.qint8: "|u1",
    torch.bool: "|b1",
    torch.bfloat16: "<f2",
    torch.uint8: "|u1",
}


def torch_dtype_to_np_typestr(dtype):
    ret = _torch_dtype_to_np_typestr_dict.get(dtype)
    assert ret is not None, f'Unsupported dtype: {dtype}'
    return ret


def dim_to_trt_axes(dim):
    """Converts torch dim, or tuple of dims to a tensorrt axes bitmask"""
    if not isinstance(dim, tuple):
        dim = (dim, )

    # create axes bitmask for reduce layer
    axes = 0
    for d in dim:
        axes |= 1 << d

    return axes


def trt_axes_to_dim(axes: int) -> List[int]:
    """Converts tensorrt axes bitmask to dims"""
    dim = []
    for i in range(32):
        if axes & (1 << i):
            dim.append(i)

    return dim


def dim_resolve_negative(dim, ndim):
    if not isinstance(dim, tuple):
        dim = (dim, )
    pos = []
    for d in dim:
        if d < 0:
            d = ndim + d
        pos.append(d)
    return tuple(pos)


def get_free_port() -> int:
    return get_free_ports(1)[0]


def get_free_ports(num=1) -> List[int]:
    sockets = [
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) for _ in range(num)
    ]
    for s in sockets:
        s.bind(('', 0))
    ports = [s.getsockname()[1] for s in sockets]
    for s in sockets:
        s.close()
    logger.info(
        f"[get_free_ports] pid={os.getpid()} reserved ports={ports} via "
        f"bind-then-close (subject to TOCTOU reuse before rebinding)")
    return ports


# mpi4py only exports MPI_COMM_TYPE_SHARED, so we define OMPI_COMM_TYPE_HOST here
OMPI_COMM_TYPE_HOST = 9

comm = pkl5.Intracomm(MPI.COMM_WORLD)


def set_mpi_comm(new_comm):
    global comm
    comm = new_comm


thread_local_comm = threading.local()


def set_thread_local_mpi_comm(new_comm):
    thread_local_comm.value = new_comm


def mpi_comm():
    if hasattr(thread_local_comm,
               "value") and thread_local_comm.value is not None:
        return thread_local_comm.value
    return comm


_local_comm = None


def local_mpi_comm():
    # Split lazily instead of at import time. Splitting needs an MPI runtime
    # that supports it, and `import tensorrt_llm` must not require one: a
    # CPU-only build container can complete MPI_Init and handle Comm.Dup,
    # Comm.Split and Create_group, yet still fail Split_type with
    # MPI_ERR_OTHER — for the portable MPI_COMM_TYPE_SHARED just as much as for
    # OMPI_COMM_TYPE_HOST — which turned the import itself into a hard error.
    # Every consumer of this communicator is already lazy, so nothing needs it
    # before first use.
    global _local_comm
    if _local_comm is None:
        _local_comm = mpi_comm().Split_type(split_type=OMPI_COMM_TYPE_HOST)
    return _local_comm


# Global TorchDist instance for Ray orchestrator
_torch_comm = None


def set_torch_comm(torch_comm_instance):
    """Set global TorchDist instance"""
    global _torch_comm
    _torch_comm = torch_comm_instance


def torch_comm():
    """Get global TorchDist instance"""
    if _torch_comm is None:
        raise RuntimeError(
            "TorchDist not initialized. Call set_torch_comm() first.")
    return _torch_comm


_ENV_SWITCH_ON = ("1", "true", "on", "yes")
_ENV_SWITCH_OFF = ("0", "false", "off", "no")


def env_switch(name: str) -> Optional[bool]:
    """An on/off environment variable: None when unset or empty, else True or False.

    Accepts 1 / true / on / yes and 0 / false / off / no in any case, and raises
    ValueError naming the variable for any other value.
    """
    word = os.environ.get(name, "").strip().lower()
    if not word:
        return None
    if word in _ENV_SWITCH_ON:
        return True
    if word in _ENV_SWITCH_OFF:
        return False
    raise ValueError(
        f"{name}={os.environ[name]!r}: expected 1 / true / on / yes (set) or "
        "0 / false / off / no / empty (unset)")


def mpi_disabled() -> bool:
    """True if TLLM_DISABLE_MPI is set to "1", False otherwise."""
    return os.environ.get("TLLM_DISABLE_MPI") == "1"


def mpi_rank():
    if mpi_disabled():
        try:
            return torch.distributed.get_rank()
        except ValueError:
            # Fallback: return 0 when MPI is absent (Ray / Slurm PMIx)
            return 0
    return mpi_comm().Get_rank() if ENABLE_MULTI_DEVICE else 0


def global_mpi_rank():
    if mpi_disabled():
        # Fallback: return 0 when MPI is absent (Ray / Slurm PMIx)
        return 0

    return MPI.COMM_WORLD.Get_rank() if ENABLE_MULTI_DEVICE else 0


def global_mpi_size():
    return MPI.COMM_WORLD.Get_size() if ENABLE_MULTI_DEVICE else 1


def mpi_world_size():
    return mpi_comm().Get_size() if ENABLE_MULTI_DEVICE else 1


def local_mpi_rank():
    if mpi_disabled():
        # For Ray/non-MPI: the device was already set during worker init
        # torch.cuda.current_device() returns the correct local device ID
        try:
            return torch.cuda.current_device()
        except ValueError:
            return 0
    return mpi_comm().Get_rank() % torch.cuda.device_count(
    ) if ENABLE_MULTI_DEVICE else 0


def local_mpi_size():
    return local_mpi_comm().Get_size() if ENABLE_MULTI_DEVICE else 1


def default_gpus_per_node():
    num_gpus = torch.cuda.device_count()
    num_ranks = local_mpi_size()
    assert num_gpus > 0, "No GPU found on the node"
    if num_ranks > num_gpus:
        logger.warning(f"{num_ranks} MPI ranks will share {num_gpus} GPUs.")
    return min(num_ranks, num_gpus)


def mpi_barrier():
    if ENABLE_MULTI_DEVICE:
        mpi_comm().Barrier()


def local_mpi_barrier():
    if ENABLE_MULTI_DEVICE:
        local_mpi_comm().Barrier()


def mpi_broadcast(obj, root=0):
    return mpi_comm().bcast(obj, root) if global_mpi_size() > 1 else obj


def mpi_allgather(obj):
    return mpi_comm().allgather(obj) if ENABLE_MULTI_DEVICE else obj


def mpi_isend(buf, dest, tag=0):
    # isend in buf-like objects (e.g. numpy array)
    # return request handle if ENABLE_MULTI_DEVICE
    if ENABLE_MULTI_DEVICE:
        return mpi_comm().Isend(buf, dest, tag=tag)
    return None


def mpi_send(buf, dest, tag=0):
    # send in buf-like objects (e.g. numpy array)
    # return request handle if ENABLE_MULTI_DEVICE
    if ENABLE_MULTI_DEVICE:
        mpi_comm().Send(buf, dest, tag=tag)
    return None


def mpi_recv(buf, source, tag):
    # recv in buf-like object (e.g. numpy array)
    if ENABLE_MULTI_DEVICE:
        return mpi_comm().Recv(buf, source, tag=tag)
    return None


def mpi_send_object(obj, dest, tag=0):
    if ENABLE_MULTI_DEVICE:
        mpi_comm().send(obj, dest=dest, tag=tag)


def mpi_isend_object(obj, dest, tag=0):
    if ENABLE_MULTI_DEVICE:
        return mpi_comm().isend(obj, dest=dest, tag=tag)
    return None


def mpi_recv_object(source, tag):
    if ENABLE_MULTI_DEVICE:
        return mpi_comm().recv(source=source, tag=tag)
    return None


def pad_vocab_size(vocab_size, tp_size):
    return int(math.ceil(vocab_size / tp_size) * tp_size)


def to_dict(obj):
    return copy.deepcopy(obj.__dict__)


def to_json_string(obj):
    if not isinstance(obj, dict):
        obj = to_dict(obj)
    return json.dumps(obj, indent=2, sort_keys=True) + "\n"


def to_json_file(obj, json_file_path):
    with open(json_file_path, "w", encoding="utf-8") as writer:
        writer.write(to_json_string(obj))


def numpy_fp32_to_bf16(src):
    # Numpy doesn't support bfloat16 type
    # Convert float32 to bfloat16 manually and assign with bf16 abstract type
    original_shape = src.shape
    src = src.flatten()
    src = np.ascontiguousarray(src)

    assert src.dtype == np.float32
    dst = np.empty_like(src, dtype=np.uint16)
    for i in range(len(dst)):
        bytes = struct.pack('<f', src[i])
        dst[i] = struct.unpack('<H', struct.pack('BB', bytes[2], bytes[3]))[0]
    return dst.reshape(original_shape).view(np_bfloat16)


_extra_attrs_by_object: Dict[int, Dict[str, Any]] = {}


def get_extra_attr(obj, attr_name):
    if id(obj) not in _extra_attrs_by_object:
        return None
    extra_attrs = _extra_attrs_by_object[id(obj)]
    return extra_attrs.get(attr_name)


def _clean_extra_attrs(obj_id):
    if obj_id in _extra_attrs_by_object:
        del _extra_attrs_by_object[obj_id]


def set_extra_attr(obj, attr_name, value):
    if id(obj) not in _extra_attrs_by_object:
        _extra_attrs_by_object[id(obj)] = {}
        weakref.finalize(obj, _clean_extra_attrs, id(obj))
    _extra_attrs_by_object[id(obj)][attr_name] = value


def has_extra_attr(obj, attr_name):
    if id(obj) not in _extra_attrs_by_object:
        return False
    return attr_name in _extra_attrs_by_object[id(obj)]


def set_obj_attrs(
    obj: torch.Tensor,
    ojb_attrs: Optional[Dict[str, Any]],
):
    """Set attributes on a object.

    This method is used to set attributes on a object. This method
    will not overwrite existing attributes.
    """
    if ojb_attrs is None:
        return
    for key, value in ojb_attrs.items():
        assert not hasattr(
            obj, key), (f"Overwriting existing tensor attribute: {key}")
        setattr(obj, key, value)


def get_init_params(obj, cls=None):
    """
    Get all parameters in object's __init__.
    Use cls's __init__ as filter if cls provided.
    """
    names = None
    if cls is not None:
        names = set(list(inspect.signature(cls.__init__).parameters)[1:])
    return {
        name: getattr(obj, name)
        for name in list(inspect.signature(obj.__class__.__init__).parameters)
        [1:] if names is None or name in names
    }


def release_gc():
    ''' Release memory allocated by PyTorch and Python garbage collector explicitly and immediately.
    This could be used when some states might be kept in memory even after the variables are deleted.
    '''
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


if torch.cuda.device_count() == 0:

    def get_sm_version():
        return -1
else:

    @lru_cache(maxsize=1)
    def get_sm_version():
        prop = torch.cuda.get_device_properties(0)
        return prop.major * 10 + prop.minor


@lru_cache(maxsize=1)
def is_sm_100f(sm_version=None):
    if sm_version is None:
        sm_version = get_sm_version()
    return sm_version >= 100 and sm_version < 110


def is_blackwell_datacenter(sm_version=None):
    """SM 10.0 or SM 10.3 (B200 / B300 class); unlike ``is_sm_100f``, not SM 10.7."""
    if sm_version is None:
        sm_version = get_sm_version()
    return sm_version in (100, 103)


@lru_cache(maxsize=1)
def is_sm_120f(sm_version=None):
    if sm_version is None:
        sm_version = get_sm_version()
    return sm_version >= 120 and sm_version < 130


@lru_cache(maxsize=1)
def is_flashinfer_gdn_prefill_supported_arch(sm_version=None):
    """Whether FlashInfer ships the GDN (gated-delta-rule) chunk-prefill kernel.

    FlashInfer builds the chunk-prefill kernel for Hopper (SM90), the SM100
    family (SM100/SM103/SM107) and consumer Blackwell (SM120/SM121). On other
    architectures the kernel aborts at launch, so callers must fall back to the
    vendored Triton kernels.
    """
    if sm_version is None:
        sm_version = get_sm_version()
    return sm_version in (90, 100, 103, 107, 120, 121)


@lru_cache(maxsize=1)
def is_flashinfer_gdn_decode_supported_arch(sm_version=None):
    """Whether FlashInfer ships the GDN bf16-state decode / MTP-verify kernels.

    These are built only for Hopper (SM90) and datacenter Blackwell (SM100/SM103).
    """
    if sm_version is None:
        sm_version = get_sm_version()
    return sm_version in (90, 100, 103)


def print_all_stacks():
    """Print stack traces for all threads"""
    for thread_id, frame in sys._current_frames().items():
        logger.error(f"Thread {thread_id} stack trace:\n" +
                     "".join(traceback.format_stack(frame)))


def is_trace_enabled(env_var: str):
    value = os.environ.get(env_var, "-1")
    if value == "ALL":
        return True
    if value == "-1":
        # early return w/o calling global_mpi_rank() for Ray path
        return False
    try:
        return int(value) == global_mpi_rank()
    except ValueError:
        return False


def trace_func(func):

    @wraps(func)
    def wrapper(*args, **kwargs):

        def globaltrace(frame, why, arg):
            if why == "call":
                code = frame.f_code
                filename = frame.f_globals.get('__file__', None)
                if filename:
                    modulename = os.path.splitext(os.path.basename(filename))[0]
                    if not tracer.ignore.names(filename, modulename):
                        print(
                            f"[rank{rank}] --- path: {filename} , funcname: {code.co_name}"
                        )
                        return localtrace
                else:
                    return None

        def localtrace(frame, why, arg):
            if why == "line":
                filename = frame.f_code.co_filename
                lineno = frame.f_lineno
                bname = os.path.basename(filename)
                print(
                    f"[rank{rank}] {bname}:{lineno}: {linecache.getline(filename, lineno)}",
                    end="")
            return localtrace

        ignoredirs = [
            os.path.dirname(package.__file__) for package in [os, torch, trace]
        ]
        tracer = trace.Trace(trace=1, count=0, ignoredirs=ignoredirs)
        rank = global_mpi_rank()
        tracer.globaltrace = globaltrace
        tracer.localtrace = localtrace
        result = tracer.runfunc(func, *args, **kwargs)
        return result

    return wrapper


class BaseEnumMeta(EnumMeta):

    def __contains__(cls, item):
        try:
            cls(item)
        except ValueError:
            return False
        return True


class QuantModeWrapper:

    def __init__(self, objs):
        self.objs = objs

    def __getattr__(self, name):
        # Missing Python protocol hooks must not be forwarded as quantization
        # queries: reducing __deepcopy__ results turns the wrapper into an int.
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)

        def method_wrapper(*args, **kwargs):
            result = False
            for obj in self.objs:
                attr = getattr(obj, name)
                if callable(attr):
                    result = result | attr(*args, **kwargs)
            return result

        return method_wrapper

    def __repr__(self):
        return f"QuantModeWrapper: ({self.objs})"

    def __str__(self):
        obj_strs = [str(obj) for obj in self.objs]
        return f"[{', '.join(obj_strs)}]"

    def __getitem__(self, index):
        return self.objs[index]


PYTHON_DEFAULT_GC_THRESHOLDS = gc.get_threshold()


@contextmanager
def customized_gc_thresholds(gen0_threshold: Optional[int] = None):
    try:
        if gen0_threshold:
            gc.set_threshold(gen0_threshold)
            logger.debug(
                f'Set Python GC threshold to customized value: {gen0_threshold}'
            )
        yield
    finally:
        if gen0_threshold:
            gc.set_threshold(*PYTHON_DEFAULT_GC_THRESHOLDS)
            logger.debug(
                f'Reset Python GC thresholds to default value: {PYTHON_DEFAULT_GC_THRESHOLDS}'
            )


class _NullRange:
    """Disabled NVTX range: a no-op context manager and an identity decorator.

    A contextlib-based null context used as a decorator re-creates its
    generator context manager on every call of the decorated function, which
    the LLM API result path pays once per streamed response.
    """
    __slots__ = ()

    def __enter__(self):
        return None

    def __exit__(self, *exc_info):
        return False

    def __call__(self, func):
        return func


_NULL_RANGE = _NullRange()

_T = TypeVar("_T")


def nvtx_range(msg: str,
               color: str = "grey",
               domain: str = "TensorRT-LLM",
               category: Optional[str] = None) -> Callable[[_T], _T]:
    """
    Creates an NVTX range annotation for profiling.

    This function returns a context manager that marks the beginning and end of a
    range in NVIDIA Tools Extension (NVTX) profiling tools like Nsight Systems.

    Args:
        msg (str): The message/name for the NVTX range.
        color (str, optional): The color to use for the range in the profiler. Defaults to "grey".
        domain (str, optional): The domain name for the range. Defaults to "TensorRT-LLM".
        category (str, optional): The category for the range. Defaults to None.

    Returns:
        contextmanager: A context manager that marks the NVTX range.
    """
    return nvtx.annotate(msg, color=color, domain=domain, category=category)


def nvtx_range_debug(msg: str,
                     color: str = "grey",
                     domain: str = "TensorRT-LLM",
                     category: Optional[str] = None):
    """
    Creates an NVTX range annotation for debugging purposes.

    Similar to nvtx_range, but only creates the range if specific environment
    variables are set, making it suitable for debug profiling.

    Args:
        msg (str): The message/name for the NVTX range.
        color (str, optional): The color to use for the range in the profiler. Defaults to "grey".
        domain (str, optional): The domain name for the range. Defaults to "TensorRT-LLM".
        category (str, optional): The category for the range. Defaults to None.

    Returns:
        contextmanager: A context manager that marks the NVTX range if enabled.
                        If disabled, a shared, stateless no-op (``_NULL_RANGE``)
                        that is both a context manager and an identity
                        decorator; it is safe for concurrent and nested use.
    """
    if os.getenv("TLLM_LLMAPI_ENABLE_NVTX", "0") == "1" or \
            os.getenv("TLLM_NVTX_DEBUG", "0") == "1":
        return nvtx_range(msg, color=color, domain=domain, category=category)
    else:
        return _NULL_RANGE


def nvtx_mark_debug(msg: str,
                    color: str = "grey",
                    domain: str = "TensorRT-LLM",
                    category: Optional[str] = None) -> None:
    """
    Creates an NVTX marker for debugging purposes.
    """
    if os.getenv("TLLM_LLMAPI_ENABLE_NVTX", "0") == "1" or \
            os.getenv("TLLM_NVTX_DEBUG", "0") == "1":
        nvtx_mark(msg, color=color, domain=domain, category=category)


def nvtx_mark(msg: str,
              color: str = "grey",
              domain: str = "TensorRT-LLM",
              category: Optional[str] = None):
    """
    Creates an NVTX marker for profiling.

    This function places a single marker point in NVIDIA Tools Extension (NVTX)
    profiling tools like Nsight Systems, useful for marking specific events.

    Args:
        msg (str): The message/name for the NVTX marker.
        color (str, optional): The color to use for the marker in the profiler. Defaults to "grey".
        domain (str, optional): The domain name for the marker. Defaults to "TensorRT-LLM".
        category (str, optional): The category for the marker. Defaults to None.
    """
    nvtx.mark(msg, color=color, category=category, domain=domain)


def volume(d: Sequence[int]):
    return np.prod(d)


class TensorWrapper:
    """
    A wrapper wraps raw data pointer to a tensor-like object. Could be compatibale with openai triton kernel and be converted to `torch.Tensor` with zero-copy overhead.
    """

    def __init__(
        self,
        data_ptr: int,
        dtype: Union[torch.dtype, str, np.dtype, DataType],
        shape: Sequence[int],
        strides: Optional[Sequence[int]] = None,
    ):
        assert isinstance(data_ptr, int)
        self._data_ptr = data_ptr
        self.dtype = dtype
        self.shape = shape
        self.strides = strides

    def data_ptr(self):
        return self._data_ptr

    @property
    def dtype(self):
        return self._dtype

    @property
    def shape(self):
        return getattr(self, "_shape", None)

    @dtype.setter
    def dtype(self, dtype: Union[torch.dtype, str, np.dtype, DataType]):
        if isinstance(dtype, torch.dtype):
            self._dtype = dtype
        elif isinstance(dtype, str):
            self._dtype = str_dtype_to_torch(dtype)
        elif isinstance(dtype, np.dtype):
            self._dtype = np_dtype_to_torch(dtype)
        elif isinstance(dtype, DataType):
            self._dtype = binding_to_torch_dtype(dtype)
        else:
            raise TypeError(f"Unsupported dtype: {dtype}")

    @shape.setter
    def shape(self, shape: Sequence[int]):
        self._shape = tuple(int(i) for i in shape)

    def numel(self):
        return volume(self.shape)

    @property
    def __cuda_array_interface__(self):
        return {
            "shape":
            self.shape,
            "typestr":
            torch_dtype_to_np_typestr(self.dtype),
            "data": (self.data_ptr() if self.numel() > 0 else 0, False),
            "strides": [
                i * torch.tensor([], dtype=self.dtype).element_size()
                for i in self.strides
            ] if self.strides is not None else None,
            "version":
            3,
        }


def convert_to_torch_tensor(
        tensor: Union[TensorWrapper, torch.Tensor]) -> torch.Tensor:
    """
    This function is to convert the `TensorWrapper` to torch.Tensor.
    """
    if isinstance(tensor, torch.Tensor):
        return tensor

    old_ptr = tensor.data_ptr()
    new_tensor = torch.as_tensor(tensor).view(tensor.dtype)
    new_ptr = new_tensor.data_ptr()
    if old_ptr != new_ptr:
        raise RuntimeError(
            "Data pointer mismatch after converting to torch.Tensor")
    return new_tensor


class KVCacheEventSerializer:

    @classmethod
    def get_event_serialize_func(cls, event_type):
        return {
            "KVCacheCreatedData": cls._created_to_json,
            "KVCacheStoredData": cls._stored_to_json,
            "KVCacheStoredBlockData": cls._stored_block_to_json,
            "KVCacheRemovedData": cls._removed_to_json,
            "KVCacheUpdatedData": cls._updated_to_json,
        }.get(event_type, None)

    @classmethod
    def serialize(cls, events):
        if events is None:
            return None

        if not isinstance(events, list):
            return cls.to_json_str(events)

        return [cls.to_json_str(event) for event in events]

    @classmethod
    def to_json_str(cls, event):
        if event is None:
            return {}

        event_type = type(event.data).__name__
        event_serialize_func = cls.get_event_serialize_func(event_type)
        if event_serialize_func is None:
            raise ValueError(f"Unknown KVCache event data type: {event_type}")

        json_str = {
            "event_id": event.event_id,
            "data": event_serialize_func(event.data),
            "window_size": event.window_size,
        }
        hash_algo = getattr(event, "hash_algo", None)
        if hash_algo is not None:
            json_str["hash_algo"] = hash_algo
        layer_group_id = getattr(event, "layer_group_id", None)
        if layer_group_id is not None:
            json_str["layer_group_id"] = layer_group_id
        if event.attention_dp_rank is not None:
            json_str["attention_dp_rank"] = event.attention_dp_rank

        return json_str

    @staticmethod
    def _created_to_json(data):
        return {
            "type": "created",
            "num_blocks_per_cache_level": data.num_blocks_per_cache_level
        }

    @staticmethod
    def _stored_to_json(data):
        return {
            "type":
            "stored",
            "parent_hash":
            data.parent_hash,
            "blocks": [
                KVCacheEventSerializer._stored_block_to_json(block)
                for block in data.blocks
            ]
        }

    @staticmethod
    def _stored_block_to_json(data):
        return {
            "type":
            "stored_block",
            "block_hash":
            data.block_hash,
            "tokens": [
                KVCacheEventSerializer._unique_tokens_to_json(token)
                for token in data.tokens
            ],
            # "lora_id": data.lora_id, # TODO (shreyasm): enable serialization of lora_id
            "cache_salt":
            data.cache_salt,
            "cache_level":
            data.cache_level,
            "priority":
            data.priority,
            "mm_keys":
            KVCacheEventSerializer._mm_keys_to_json(data)
        }

    @staticmethod
    def _removed_to_json(data):
        return {"type": "removed", "block_hashes": data.block_hashes}

    @staticmethod
    def _updated_to_json(data):
        return {
            "type":
            "updated",
            "block_hash":
            data.block_hash,
            "cache_level":
            KVCacheEventSerializer._event_diff_to_json(data.cache_level),
            "priority":
            KVCacheEventSerializer._event_diff_to_json(data.priority)
        }

    @staticmethod
    def _event_diff_to_json(data):
        if data is None:
            return None
        return {
            "type": "event_diff",
            "new_value": data.new_value,
            "old_value": data.old_value
        }

    @staticmethod
    def _unique_tokens_to_json(data):
        return {
            "type": "unique_token",
            "token_id": data.token_id,
            "token_extra_id": data.token_extra_id
        }

    @staticmethod
    def _mm_key_to_json(data):
        # V2 uses a four-element internal form to mark UUID as additive:
        # (digest_bytes, start_offset, uuid, preserve_digest_hash). V1 retains
        # the legacy three-element form where UUID replaces the hash field.
        preserve_digest_hash = len(data) == 4 and data[3]
        if len(data) == 4:
            hash_array, start_offset, uuid, _ = data
        elif len(data) == 3:
            hash_array, start_offset, uuid = data
        else:
            # Backward compatibility: old format (hash_array, start_offset)
            hash_array, start_offset = data
            uuid = None

        # Convert array to hex string
        hash_hex = ''.join(f'{b:02x}' for b in hash_array)

        result = {
            "type": "mm_key",
            "hash": hash_hex if preserve_digest_hash or uuid is None else uuid,
            "start_offset": start_offset
        }
        if preserve_digest_hash and uuid is not None:
            result["uuid"] = uuid
        return result

    @staticmethod
    def _mm_keys_to_json(data):
        # MmKeys is a list of MmKey
        if hasattr(data, 'mm_keys') and data.mm_keys:
            return [
                KVCacheEventSerializer._mm_key_to_json(mm_key)
                for mm_key in data.mm_keys
            ]
        else:
            return []


prometheus_multiproc_dir: tempfile.TemporaryDirectory[str]


def set_prometheus_multiproc_dir() -> object:
    # Adapted from: https://github.com/sgl-project/sglang/blob/v0.4.10/python/sglang/srt/utils.py#L1266
    global prometheus_multiproc_dir
    if "PROMETHEUS_MULTIPROC_DIR" in os.environ:
        logger.info("User set PROMETHEUS_MULTIPROC_DIR detected.")
        prometheus_multiproc_dir = tempfile.TemporaryDirectory(
            dir=os.environ["PROMETHEUS_MULTIPROC_DIR"])
    else:
        prometheus_multiproc_dir = tempfile.TemporaryDirectory()
        os.environ["PROMETHEUS_MULTIPROC_DIR"] = prometheus_multiproc_dir.name
    logger.info(
        f"PROMETHEUS_MULTIPROC_DIR: {os.environ['PROMETHEUS_MULTIPROC_DIR']}")


@lru_cache(maxsize=1)
def get_cc_and_nvle_status() -> tuple[bool, bool]:
    """Query NVML for the confidential compute and NVLink encryption state.

    Returns:
        A tuple of ``(cc_enabled, nvle_enabled)``.
    """

    try:
        import pynvml
    except ImportError:
        logger.error("pynvml not available; assuming CC and NVLE are off")
        return False, False

    cc_enabled = False
    nvle_enabled = False

    try:
        pynvml.nvmlInit()

        # Hopper and newer supports a more nuanced query of confidential
        # compute settings
        cc_settings = pynvml.c_nvmlSystemConfComputeSettings_v1_t()
        ret = pynvml.nvmlSystemGetConfComputeSettings(byref(cc_settings))
        pynvml._nvmlCheckReturn(ret)
        # PPCIE implies CC, but NVLE does not necessarily
        cc_enabled = (cc_settings.ccFeature
                      == pynvml.NVML_CC_SYSTEM_FEATURE_ENABLED
                      or cc_settings.multiGpuMode
                      == pynvml.NVML_CC_SYSTEM_MULTIGPU_PROTECTED_PCIE)
        nvle_enabled = (
            cc_settings.multiGpuMode == pynvml.NVML_CC_SYSTEM_MULTIGPU_NVLE)
    # pynvml generates its error subclasses from NVML status codes.
    except pynvml.NVMLError_NotSupported:  # pyrefly: ignore[missing-attribute]
        # Simple query for older GPUs
        try:
            cc_state = pynvml.nvmlSystemGetConfComputeState()
            cc_enabled = (
                cc_state.ccFeature == pynvml.NVML_CC_SYSTEM_FEATURE_ENABLED)
        except pynvml.NVMLError as error:
            logger.error(f"Error querying CC and NVLE state: {error!s}")
    except pynvml.NVMLError as error:
        logger.error(f"Error querying CC and NVLE state: {error!s}")
    finally:
        # Shutdown
        try:
            pynvml.nvmlShutdown()
        except pynvml.NVMLError:
            # Ignore shutdown errors
            pass

    return cc_enabled, nvle_enabled


def confidential_compute_enabled() -> bool:
    """Return whether confidential compute restrictions are enabled."""
    cc_enabled, _ = get_cc_and_nvle_status()
    return cc_enabled


@lru_cache(maxsize=None)
def prefer_pinned() -> bool:
    """
    Returns whether pinned memory is beneficial for performance.

    While pinned memory is typically preferred for H2D and D2H transfers, it
    offers no advantage when Confidential Compute (CC) is enabled. In fact, CC
    forces most transfers to be synchronous. The exception is pageable H2D
    copies smaller than 2MB, which remain asynchronous.

    Since input preparation relies heavily on these small H2D copies, usage of
    pageable (and not pinned) memory across the board is preferred in CC mode
    to maintain asynchronous execution.
    """
    return torch.cuda.device_count() > 0 and not confidential_compute_enabled()


def maybe_pin_memory(tensor: torch.Tensor) -> torch.Tensor:
    """
    Pin the Tensor memory if pinning is preferred/beneficial for performance.

    Idempotent: if the tensor is already pinned, returns it unchanged.
    PyTorch's `.pin_memory()` is itself a no-op for an already-pinned
    tensor, but the call still goes through a CPython dispatch + pybind
    boundary; gating on `is_pinned()` skips that for the common case
    in tight loops (e.g. `AttentionMetadata.prepare()` re-pinning
    `kv_lens` that callers already pinned upstream).
    """
    if prefer_pinned() and not tensor.is_pinned():
        return tensor.pin_memory()
    return tensor


def wait_event(event: torch.cuda.Event) -> None:
    """``event.synchronize()``, skipped for a completed event: ``synchronize``
    releases the GIL even then, ``query`` keeps it."""
    if not event.query():
        event.synchronize()


_current_cuda_streams: dict[tuple[int, int], torch.cuda.Stream] = {}


def current_cuda_stream(
        device_index: Optional[int] = None) -> torch.cuda.Stream:
    """``torch.cuda.current_stream()`` without a per-call device lookup or Stream construction."""
    if device_index is None:
        device_index = torch._C._cuda_getDevice()
    key = (device_index, torch._C._cuda_getCurrentRawStream(device_index))
    stream = _current_cuda_streams.get(key)
    if stream is None:
        stream = _current_cuda_streams[key] = torch.cuda.current_stream(
            device_index)
    return stream


class CudaStreamScope:
    """``torch.cuda.stream(stream)`` for a stream of the current device, without
    the per-call device lookups."""

    __slots__ = ("_stream", "_previous")

    def __init__(self, stream: Optional[torch.cuda.Stream]) -> None:
        self._stream = stream
        self._previous = None

    def __enter__(self) -> None:
        if self._stream is not None:
            self._previous = torch.cuda.current_stream(
                self._stream.device_index)
            torch.cuda.set_stream(self._stream)

    def __exit__(self, *exc_info) -> None:
        if self._previous is not None:
            torch.cuda.set_stream(self._previous)
            self._previous = None


def async_tensor_h2d(data, dtype: torch.dtype,
                     device: Union[str, torch.device]) -> torch.Tensor:
    """Build a CPU tensor from `data` and ship it to `device` with a
    non-blocking H->D copy.

    Mirrors vLLM's helper of the same name. Centralizes the pinned-CPU
    + `cudaMemcpyAsync` pattern so callers don't have to choose
    between `pin_memory=prefer_pinned()` + `.to(..., non_blocking=True)`
    (sequence input) and `maybe_pin_memory(t).to(..., non_blocking=True)`
    (existing CPU tensor input). Without pinning, `non_blocking=True`
    silently degrades to a staging copy.

    `data` may be:
      * a Python sequence (list/tuple/etc.) — built via `torch.tensor`.
      * a CPU `torch.Tensor` — reused (and cast to `dtype` if needed)
        before pinning.
    """
    if isinstance(data, torch.Tensor):
        assert data.device.type == "cpu", (
            "async_tensor_h2d expects a CPU tensor; got "
            f"device={data.device}")
        if data.dtype != dtype:
            data = data.to(dtype)
        if prefer_pinned() and not data.is_pinned():
            data = data.pin_memory()
        return data.to(device, non_blocking=True)
    # Sequence input -- let torch.tensor pin during construction.
    return torch.tensor(
        data,
        dtype=dtype,
        pin_memory=prefer_pinned(),
    ).to(device, non_blocking=True)


P = ParamSpec("P")


# From: https://stackoverflow.com/a/4104188/2749989
def run_once(f: Callable[P, None]) -> Callable[P, None]:

    def wrapper(*args: P.args, **kwargs: P.kwargs) -> None:
        if not wrapper.has_run:  # type: ignore[attr-defined]
            wrapper.has_run = True  # type: ignore[attr-defined]
            return f(*args, **kwargs)

    wrapper.has_run = False  # type: ignore[attr-defined]
    return wrapper


# 64Ki slots (512 KiB) make the reserving frame land in a fresh 1 MiB chunk,
# leaving about 512 KiB for the frames it calls.
_FRAME_STACK_RESERVE_SLOTS = 1 << 16
_FRAME_STACK_RESERVE_DISABLE_ENV = "TLLM_DISABLE_FRAME_STACK_RESERVE"


def run_with_frame_stack_reserve(fn: Callable[P, _T], /, *args: P.args,
                                 **kwargs: P.kwargs) -> _T:
    """Call ``fn`` from a frame that reserves a large CPython data-stack chunk.

    CPython allocates frames in per-thread data-stack chunks. On versions that
    release an emptied chunk immediately (CPython gh-142183), a frequently
    called function whose frame lands on a chunk boundary maps and unmaps
    memory on every call. On affected interpreters, this function's
    ``co_stacksize`` is raised to ``_FRAME_STACK_RESERVE_SLOTS`` at import, so
    its frame alone needs a new, large chunk, and a long-running loop called
    through it starts near the beginning of that chunk. Ordinary call depths
    below it then never reach a boundary. The reserved slots are never
    written, so they cost little resident memory, although a frame object
    built for this frame (for a traceback or a profiler) allocates them.

    Wrap a thread's long-running entry point once; every call maps and later
    unmaps one chunk of its own. On interpreters that cache an emptied chunk,
    and when ``TLLM_DISABLE_FRAME_STACK_RESERVE`` is set to ``1`` at import
    time, this is a plain call.

    Args:
        fn: The callable to run.
        *args: Positional arguments forwarded to ``fn``.
        **kwargs: Keyword arguments forwarded to ``fn``.

    Returns:
        Whatever ``fn`` returns. Exceptions from ``fn`` propagate unchanged.
    """
    return fn(*args, **kwargs)


def _frame_stack_reserve_needed(implementation: str,
                                version: Sequence[int]) -> bool:
    """Whether the given interpreter frees an emptied data-stack chunk.

    Args:
        implementation: ``sys.implementation.name``.
        version: ``sys.version_info`` or a ``(major, minor, micro)`` tuple.
    """
    if implementation != "cpython":
        return False
    # 3.11 introduced chunked data stacks; 3.13.13 and 3.14.4 keep one
    # emptied chunk per thread for reuse.
    version = tuple(version[:3])
    return ((3, 11) <= version < (3, 13, 13) or (3, 14) <= version < (3, 14, 4))


def _needs_frame_stack_reserve() -> bool:
    if os.environ.get(_FRAME_STACK_RESERVE_DISABLE_ENV) == "1":
        return False
    return _frame_stack_reserve_needed(sys.implementation.name,
                                       sys.version_info)


if _needs_frame_stack_reserve():
    # Enlarge the frame only; the bytecode and everything else are unchanged.
    run_with_frame_stack_reserve.__code__ = (
        run_with_frame_stack_reserve.__code__.replace(
            co_stacksize=_FRAME_STACK_RESERVE_SLOTS))

TORCH_PYBIND11_ABI = None


def torch_pybind11_abi() -> str:
    global TORCH_PYBIND11_ABI
    if TORCH_PYBIND11_ABI is None:
        if (hasattr(torch._C, '_PYBIND11_COMPILER_TYPE')
                and hasattr(torch._C, '_PYBIND11_STDLIB')
                and hasattr(torch._C, '_PYBIND11_BUILD_ABI')):
            # Old pybind11 abi string before torch 2.9.0
            TORCH_PYBIND11_ABI = f"{torch._C._PYBIND11_COMPILER_TYPE}{torch._C._PYBIND11_STDLIB}{torch._C._PYBIND11_BUILD_ABI}"
        else:
            # New pybind11 abi string since torch 2.9.0
            TORCH_PYBIND11_ABI = f"system_libstdcpp_gxx_abi_1xxx_use_cxx11_abi_{int(torch.compiled_with_cxx11_abi())}"
    return TORCH_PYBIND11_ABI


@lru_cache(maxsize=1)
def is_device_integrated() -> bool:
    """Check if the current GPU device is integrated (shares physical memory with CPU).

    Integrated GPU systems include DGX Spark and other unified memory architectures.
    This function caches the result to avoid repeated CUDA device property queries.

    Returns:
        bool: True if the GPU is integrated, False otherwise. Returns False if CUDA
              is not available.
    """
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_properties().is_integrated


def pageable_copies_fault_in_driver(device: Optional[int] = None) -> bool:
    """Whether a host-to-device copy from pageable memory faults the source in
    inside the driver.

    GPUs that read pageable memory through the host page tables (e.g.
    Grace-based GB200/GB300) take the page faults of a not-yet-mapped source,
    such as a fresh mmap of a checkpoint, inside the copy, which is several
    times slower than faulting the same pages on the CPU first.

    `device` is the index of the CUDA device that receives the copy. `None`
    selects the device that is current at the time of the call. The function
    caches one result for each device index.
    """
    if not torch.cuda.is_available():
        return False
    if device is None:
        device = torch.cuda.current_device()
    return _device_uses_host_page_tables(device)


@lru_cache(maxsize=None)
def _device_uses_host_page_tables(device: int) -> bool:
    """Whether the device reads pageable memory through the host page tables.

    This is the cached driver query of `pageable_copies_fault_in_driver`.
    """
    err, value = cudart.cudaDeviceGetAttribute(
        cudart.cudaDeviceAttr.cudaDevAttrPageableMemoryAccessUsesHostPageTables,
        device)
    return err == cudart.cudaError_t.cudaSuccess and value == 1


# Environment variable to enable garbage collection profiling.
# Set to "1" to enable recording of garbage collection events during profiling.
PROFILE_RECORD_GC_ENV_VAR_NAME = "TLLM_PROFILE_RECORD_GC"


class _GCNvtxHandle:
    """Handle object for GC NVTX watcher to keep it alive."""


# Singleton for the GC NVTX watcher handle.
_gc_watcher_handle: Optional[_GCNvtxHandle] = None


def _setup_gc_nvtx_profiling() -> Optional[_GCNvtxHandle]:
    """
    Set up NVTX range markers for Python garbage collection events (singleton).
    This helps in profiling to visualize when GC occurs during execution.

    This function is called automatically at module import time. The environment
    variable TLLM_PROFILE_RECORD_GC must be set before importing this module.

    This is an internal function and should not be called directly by users.

    Returns:
        _GCNvtxHandle or None: A handle object that keeps the GC callback alive,
                               or None if GC profiling is not enabled.
    """
    global _gc_watcher_handle

    # Return existing handle if already initialized
    if _gc_watcher_handle is not None:
        return _gc_watcher_handle

    enabled = os.environ.get(PROFILE_RECORD_GC_ENV_VAR_NAME, None)
    if not enabled:
        return None

    range_id: Optional[int] = None

    def gc_callback(phase, _):
        nonlocal range_id
        if phase == "start":
            assert range_id is None, "Unexpected state in GC callback: another GC while last GC not finished?"
            range_id = torch.cuda.nvtx.range_start("Python GC")
        elif phase == "stop":
            assert range_id is not None, "Unexpected state in GC callback: no active GC but got GC finished?"
            torch.cuda.nvtx.range_end(range_id)
            range_id = None

    gc.callbacks.append(gc_callback)

    def gc_cleanup(callback):
        try:
            gc.callbacks.remove(callback)
        except ValueError:
            pass

    handle = _GCNvtxHandle()
    weakref.finalize(handle, gc_cleanup, gc_callback)

    _gc_watcher_handle = handle
    return handle


# Initialize GC NVTX profiling singleton at module import time
_setup_gc_nvtx_profiling()


class EnergyMonitor:
    """Context manager that tracks GPU energy consumption via NVML.

    Measures total energy (Joules) across all GPUs used by the process,
    scaling by world_size / device_count for multi-node setups.
    """

    def __init__(self, world_size):
        self._enabled = has_nvml
        self._world_size = world_size
        self._start_energies = None
        self._total_energy = None
        if self._enabled:
            try:
                nvmlInit()
                self._handles = self._get_gpu_handles(world_size)
                self._device_count = len(self._handles)
            except (NVMLError, ValueError) as e:
                logger.warning(f"Failed to initialize NVML: {e}")
                self._enabled = False

    @staticmethod
    def _get_gpu_handles(world_size):
        cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        device_ids = ([e.strip() for e in cuda_visible.split(",")
                       if e.strip()] if cuda_visible else [])

        if not device_ids:
            count = min(nvmlDeviceGetCount(), world_size)
            return [nvmlDeviceGetHandleByIndex(i) for i in range(count)]

        handles = []
        for device_id in device_ids[:world_size]:
            if device_id.startswith(("GPU-", "MIG-")):
                handles.append(nvmlDeviceGetHandleByUUID(device_id))
            else:
                handles.append(nvmlDeviceGetHandleByIndex(int(device_id)))
        return handles

    def __enter__(self):
        if self._enabled:
            try:
                self._start_energies = [
                    nvmlDeviceGetTotalEnergyConsumption(handle)
                    for handle in self._handles
                ]
            except NVMLError as e:
                logger.warning(f"Failed to read GPU energy on start: {e}")
                self._start_energies = None
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if not self._enabled or self._start_energies is None:
            return False

        try:
            total_energy = 0.0
            for handle, start_energy in zip(self._handles,
                                            self._start_energies):
                energy = (nvmlDeviceGetTotalEnergyConsumption(handle) -
                          start_energy) / 1000.0
                total_energy += energy
            self._total_energy = (total_energy * self._world_size /
                                  self._device_count)
        except NVMLError as e:
            logger.warning(f"Failed to read GPU energy on stop: {e}")
        finally:
            try:
                nvmlShutdown()
            except NVMLError:
                pass
        return False

    def get_current_energy(self):
        """Get total energy consumed (Joules) since __enter__ without stopping.

        Unlike total_energy which is only available after __exit__, this method
        can be called at any point while the monitor is active to get a live
        reading of energy consumed so far.
        """
        if not self._enabled:
            return None
        try:
            total_energy = 0.0
            for handle in self._handles:
                total_energy += nvmlDeviceGetTotalEnergyConsumption(
                    handle) / 1000.0
            return total_energy * self._world_size / self._device_count
        except NVMLError as e:
            logger.warning(f"Failed to read GPU energy: {e}")
            return None

    @property
    def total_energy(self):
        return self._total_energy


DISAGG_ROLE_ENV = "TRTLLM_DISAGG_ROLE"


def normalize_disagg_role(role: Optional[str]) -> Optional[str]:
    """`"context"` or `"generation"` for a `TRTLLM_DISAGG_ROLE` value.

    Matched as the usage telemetry matches it: case-insensitive, with the
    compatible legacy values that start with `ctx` or `gen` (`ctx0`,
    `gen0`). None for any other value.
    """
    normalized = (role or "").lower()
    if normalized == "context" or normalized.startswith("ctx"):
        return "context"
    if normalized.startswith("gen"):
        return "generation"
    return None


def resolve_disagg_role(llm_args: Any = None) -> str:
    """``"context"`` on a disaggregated context server, else ``"generation"`` (also a server
    started without a role, which cannot be told apart from an aggregated one).

    ``trtllm-serve --server_role`` puts the role in the process environment and in
    ``llm_args.env_overrides``, which reach MPI ranks spawned before it was set; the overrides
    are read first.
    """
    overrides = (llm_args.get("env_overrides") if isinstance(llm_args, Mapping)
                 else getattr(llm_args, "env_overrides", None))
    role = (overrides or {}).get(DISAGG_ROLE_ENV)
    if role is None:
        role = os.environ.get(DISAGG_ROLE_ENV)
    return "context" if normalize_disagg_role(
        role) == "context" else "generation"
