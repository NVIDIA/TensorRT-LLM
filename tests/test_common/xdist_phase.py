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
"""Split a unit-test bundle into a pytest-xdist phase and a serial phase.

A bundle that runs with xdist workers shares one GPU between them. Tests marked
``no_xdist`` need the GPU to themselves, for example because they measure
device-wide free memory. ``--xdist-phase=parallel`` deselects them from the
worker run and lists them in ``--xdist-serial-tests``; ``--xdist-phase=serial``
then runs only them, without workers.
"""

import os

import pytest

NO_XDIST_MARKER = "no_xdist"


def add_options(parser) -> None:
    """Register the phase options on a pytest parser."""
    parser.addoption(
        "--xdist-phase",
        choices=("parallel", "serial"),
        default=None,
        help="parallel: deselect tests marked no_xdist; serial: run only them.",
    )
    parser.addoption(
        "--xdist-serial-tests",
        default=None,
        help="With --xdist-phase=parallel, write the node IDs of the deselected no_xdist tests "
        "to this file, one per line.",
    )


def split_items(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Keep the items that belong to the requested phase.

    Under xdist every worker collects the same items and writes the same list,
    so the file is replaced atomically rather than appended to.
    """
    phase = config.getoption("--xdist-phase", default=None)
    if phase is None:
        return
    serial = [item for item in items if item.get_closest_marker(NO_XDIST_MARKER) is not None]
    serial_ids = {id(item) for item in serial}
    parallel = [item for item in items if id(item) not in serial_ids]
    keep, drop = (parallel, serial) if phase == "parallel" else (serial, parallel)
    if drop:
        config.hook.pytest_deselected(items=drop)
        items[:] = keep

    path = config.getoption("--xdist-serial-tests", default=None)
    if phase == "parallel" and path:
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        temp_path = f"{path}.{os.getpid()}.tmp"
        with open(temp_path, "w", encoding="utf-8") as f:
            f.writelines(f"{item.nodeid}\n" for item in serial)
        os.replace(temp_path, path)
