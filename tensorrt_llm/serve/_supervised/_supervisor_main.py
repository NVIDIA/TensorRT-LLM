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
"""Stdlib-only entrypoint executed by absolute script path for ``ProcManager``.

Launched via::

    os.execv(sys.executable, [sys.executable, "/abs/path/_supervisor_main.py", "--spec-fd", "<fd>"])

Executing by file path avoids executing ``tensorrt_llm/__init__.py``, keeping
the supervisor process free of ``torch``, MPI, and HTTP framework imports.
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import sys
from pathlib import Path
from types import ModuleType


def _load_sibling(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load supervisor module {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="trtllm-serve supervised ProcManager")
    parser.add_argument("--spec-fd", type=int, required=True, help="Inherited JSON spec FD")
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="Python logging level for the supervisor process",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="[%(asctime)s] [%(levelname)s] [supervisor] %(message)s",
    )

    here = Path(__file__).resolve().parent
    protocol = _load_sibling("protocol", here / "protocol.py")
    proc_manager = _load_sibling("proc_manager", here / "proc_manager.py")

    raw_spec = protocol.read_json_fd(args.spec_fd, close=True)
    spec = proc_manager.SupervisorSpec.from_dict(raw_spec)
    return proc_manager.ProcManager(spec).run()


if __name__ == "__main__":
    raise SystemExit(main())
