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

"""Read a host's allocated physical GPUs via the NVIDIA driver using only system Python."""

import ctypes
import json
import sys
from contextlib import contextmanager


class _Memory(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in ("total", "free", "used")]


@contextmanager
def nvml_reader(uuids: list[str]):
    lib = ctypes.CDLL("libnvidia-ml.so.1")

    def check(code: int) -> None:
        if code:
            lib.nvmlErrorString.restype = ctypes.c_char_p
            raise OSError(f"NVML: {lib.nvmlErrorString(code).decode()}")

    check(lib.nvmlInit_v2())
    try:
        handles = {}
        for uuid in uuids:
            handle = ctypes.c_void_p()
            check(lib.nvmlDeviceGetHandleByUUID(uuid.encode("ascii"), ctypes.byref(handle)))
            handles[uuid] = handle

        def measure() -> dict[str, int]:
            free = {}
            for uuid, handle in handles.items():
                memory = _Memory()
                check(lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(memory)))
                free[uuid] = memory.free
            return free

        yield measure
    finally:
        lib.nvmlShutdown()


def main() -> None:
    with nvml_reader(json.loads(input())) as measure:
        print("ready", flush=True)
        for token in sys.stdin:
            print(json.dumps([token.strip(), measure()]), flush=True)


if __name__ == "__main__":
    main()
