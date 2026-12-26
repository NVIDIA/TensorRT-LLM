# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression test for tests/unittest/conftest.py::pytest_ignore_collect with --ignore."""

from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only


def test_cpu_only_ignore_collect_respects_cli_ignore(
    tmp_path: Path, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
):
    conftest_mod = next(
        mod
        for mod in request.config.pluginmanager.get_plugins()
        if getattr(mod, "__file__", None)
        and Path(mod.__file__).resolve() == Path(__file__).resolve().parents[1] / "conftest.py"
    )

    test_dir = tmp_path / "suite"
    test_dir.mkdir()
    (test_dir / "test_kept.py").write_text(
        "import pytest\n\n@pytest.mark.cpu_only\ndef test_kept():\n    pass\n"
    )
    ignored_file = test_dir / "test_ignored.py"
    ignored_file.write_text(
        "import pytest\n\n@pytest.mark.cpu_only\ndef test_ignored():\n    pass\n"
    )
    (test_dir / "test_gpu_only.py").write_text(
        'raise RuntimeError("GPU-only file must be skipped before import under -m cpu_only")\n'
    )

    class _ConftestHookWrapper:
        def pytest_ignore_collect(self, collection_path, config):
            return conftest_mod.pytest_ignore_collect(collection_path, config)

    collected: list[str] = []

    class _Collector:
        def pytest_collection_modifyitems(self, items):
            collected.extend(item.nodeid for item in items)

    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    rc = pytest.main(
        [
            "--collect-only",
            "-q",
            "--noconftest",
            f"--rootdir={test_dir}",
            "-o",
            "addopts=",
            "-p",
            "no:cacheprovider",
            "-m",
            "cpu_only",
            str(test_dir),
            f"--ignore={ignored_file}",
        ],
        plugins=[_ConftestHookWrapper(), _Collector()],
    )
    assert rc == 0
    assert collected == ["test_kept.py::test_kept"]
