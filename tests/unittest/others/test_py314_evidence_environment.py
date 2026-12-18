# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Temporary test of an evidence run: report the test environment.

Do not merge this file.
"""

import importlib
import importlib.metadata
import inspect
import subprocess
import sys
import threading

import pytest


def _version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _default_start_method() -> str:
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import multiprocessing; print(multiprocessing.get_start_method())",
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return f"not known ({error!r})"
    return result.stdout.strip() or f"not known (status {result.returncode})"


def _mpi_library() -> str:
    try:
        from mpi4py import MPI

        return MPI.Get_library_version().splitlines()[0]
    except (ImportError, RuntimeError) as error:
        return f"not known ({error!r})"


def _mpi4py_pool_thread_rules() -> str:
    """Return the source lines of mpi4py that decide how the pool manager thread ends."""
    found = []
    for name in ("mpi4py.futures._core", "mpi4py.futures._lib"):
        try:
            source = inspect.getsource(importlib.import_module(name))
        except (ImportError, OSError, TypeError):
            # Each major version of mpi4py has one of the two module names.
            continue
        lines = [
            line.strip()
            for line in source.splitlines()
            if "daemon" in line or "_register_atexit" in line or "THREADS_QUEUES" in line
        ]
        found.append(f"{name}: " + " | ".join(lines[:10]))
    return " ;; ".join(found) or "not found"


def test_report_environment() -> None:
    """Fail on purpose, so that the test report shows the values of the environment."""
    pytest.fail(
        "Environment of the evidence run (this test fails on purpose): "
        f"python={sys.version.split()[0]}; default start method={_default_start_method()}; "
        f"mpi4py={_version('mpi4py')}; MPI library={_mpi_library()}; "
        f"pyyaml={_version('PyYAML')}; pytest-asyncio={_version('pytest-asyncio')}; "
        f"threading._register_atexit={hasattr(threading, '_register_atexit')}; "
        f"threading._shutdown_locks={hasattr(threading, '_shutdown_locks')}; "
        f"mpi4py pool thread rules: {_mpi4py_pool_thread_rules()}"
    )
