# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``TRTLLM_PRECOMPILED_LINK`` in ``setup.py``'s ``extract_from_precompiled``.

The local-directory source normally copies the compiled artifacts into the
checkout. ``TRTLLM_PRECOMPILED_LINK=1`` symlinks them instead so several
checkouts can share one build tree.

The tests load the packaging helpers from the AST to avoid invoking setup().
"""

import ast
import json
import os
import re
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

import pytest

pytestmark = pytest.mark.cpu_only

_SETUP_PY = Path(__file__).resolve().parents[3] / "setup.py"
_WANTED = (
    "is_visual_gen_native_artifact",
    "stage_visual_gen_native_libs",
    "should_skip_precompiled_package_data",
    "warn_on_build_skew",
    "extract_from_precompiled",
)


def _load(name):
    assert _SETUP_PY.is_file(), _SETUP_PY
    tree = ast.parse(_SETUP_PY.read_text(encoding="utf-8"))
    wanted = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in _WANTED
    ]
    assert {node.name for node in wanted} == set(_WANTED)
    namespace = {"os": os, "re": re, "Path": Path}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), str(_SETUP_PY), "exec"), namespace)
    return namespace[name]


@pytest.fixture(scope="module")
def extract_from_precompiled():
    return _load("extract_from_precompiled")


@pytest.fixture(scope="module")
def warn_on_build_skew():
    return _load("warn_on_build_skew")


@pytest.fixture
def build_tree(tmp_path, monkeypatch):
    """A source checkout holding compiled artifacts, and an empty destination."""
    source = tmp_path / "built-checkout"
    (source / "tensorrt_llm" / "libs").mkdir(parents=True)
    (source / "tensorrt_llm" / "libs" / "libtensorrt_llm.so").write_text("so")
    (source / "3rdparty" / "fmha_sm100").mkdir(parents=True)
    (source / "3rdparty" / "fmha_sm100" / "__init__.py").write_text("")

    destination = tmp_path / "checkout"
    destination.mkdir()
    monkeypatch.chdir(destination)
    return source


PACKAGE_DATA = ["libs/*.so"]


def _run(
    extract: Callable[[str, list[str], str], None],
    source: Path,
    workspace: Path,
    link: bool,
    package_data: list[str] | None = None,
) -> None:
    previous = os.environ.get("TRTLLM_PRECOMPILED_LINK")
    os.environ["TRTLLM_PRECOMPILED_LINK"] = "1" if link else "0"
    try:
        extract(str(source), PACKAGE_DATA if package_data is None else package_data, str(workspace))
    finally:
        if previous is None:
            os.environ.pop("TRTLLM_PRECOMPILED_LINK", None)
        else:
            os.environ["TRTLLM_PRECOMPILED_LINK"] = previous


def test_link_mode_symlinks_the_artifacts(extract_from_precompiled, build_tree, tmp_path):
    _run(extract_from_precompiled, build_tree, tmp_path, link=True)

    lib = Path("tensorrt_llm/libs/libtensorrt_llm.so")
    assert lib.is_symlink()
    assert Path(os.readlink(lib)) == (build_tree / "tensorrt_llm" / "libs" / "libtensorrt_llm.so")
    fmha = Path("3rdparty/fmha_sm100")
    assert fmha.is_symlink()
    assert Path(os.readlink(fmha)) == build_tree / "3rdparty" / "fmha_sm100"


def test_link_mode_keeps_an_existing_fmha_symlink(extract_from_precompiled, build_tree, tmp_path):
    """A link already pointing at this source is left untouched."""
    Path("3rdparty").mkdir()
    os.symlink(build_tree / "3rdparty" / "fmha_sm100", "3rdparty/fmha_sm100")

    _run(extract_from_precompiled, build_tree, tmp_path, link=True)

    assert Path(os.readlink("3rdparty/fmha_sm100")) == build_tree / "3rdparty" / "fmha_sm100"


def test_link_mode_relinks_fmha_when_the_source_changed(
    extract_from_precompiled, build_tree, tmp_path
):
    """A link to a different source is repointed, not kept stale."""
    other = tmp_path / "other-fmha"
    other.mkdir()
    Path("3rdparty").mkdir()
    os.symlink(other, "3rdparty/fmha_sm100")

    _run(extract_from_precompiled, build_tree, tmp_path, link=True)

    assert Path(os.readlink("3rdparty/fmha_sm100")) == build_tree / "3rdparty" / "fmha_sm100"


def test_link_mode_rejects_the_current_checkout(extract_from_precompiled, build_tree, tmp_path):
    """Linking a checkout onto itself would destroy its own artifacts."""
    from setuptools.errors import SetupError

    with pytest.raises(SetupError, match="current directory"):
        _run(extract_from_precompiled, Path.cwd(), tmp_path, link=True)


def test_link_mode_replaces_a_stale_artifact(extract_from_precompiled, build_tree, tmp_path):
    """A real file left by an earlier copy-mode install is not kept."""
    Path("tensorrt_llm/libs").mkdir(parents=True)
    Path("tensorrt_llm/libs/libtensorrt_llm.so").write_text("stale")

    _run(extract_from_precompiled, build_tree, tmp_path, link=True)

    assert Path("tensorrt_llm/libs/libtensorrt_llm.so").is_symlink()


def test_copy_mode_is_unchanged(extract_from_precompiled, build_tree, tmp_path):
    _run(extract_from_precompiled, build_tree, tmp_path, link=False)

    lib = Path("tensorrt_llm/libs/libtensorrt_llm.so")
    assert lib.is_file() and not lib.is_symlink()
    assert lib.read_text() == "so"
    fmha = Path("3rdparty/fmha_sm100")
    assert fmha.is_dir() and not fmha.is_symlink()
    assert (fmha / "__init__.py").is_file()


@pytest.mark.parametrize("source_kind", ["wheel", "copy", "link"])
def test_precompiled_visual_gen_libs_follow_manifest(
    extract_from_precompiled, build_tree, tmp_path, source_kind
):
    catalog = "libth_visual_gen_catalog.so"
    model = "libth_visual_gen_example.so"
    stale = "libth_visual_gen_obsolete.so"
    manifest = "visual_gen_native.json"
    data = {
        catalog: b"catalog",
        model: b"model",
        manifest: json.dumps(
            {
                "catalog/activation": {"library": catalog, "namespace": "vg_catalog"},
                "models/example": {"library": model, "namespace": "vg_example"},
            }
        ).encode(),
    }
    libs = Path("tensorrt_llm/libs")
    libs.mkdir(parents=True)
    (libs / stale).symlink_to(tmp_path / "missing")
    source = build_tree
    if source_kind == "wheel":
        source = tmp_path / "precompiled.whl"
        with zipfile.ZipFile(source, "w") as archive:
            archive.writestr("fmha_sm100/__init__.py", "")
            for name, content in {**data, stale: b"extra"}.items():
                archive.writestr(str(libs / name), content)
    else:
        for name, content in {**data, stale: b"extra"}.items():
            (source / libs / name).write_bytes(content)

    _run(extract_from_precompiled, source, tmp_path, link=source_kind == "link")
    for name, content in data.items():
        assert (libs / name).read_bytes() == content
        assert (libs / name).is_symlink() == (source_kind == "link")
    assert not os.path.lexists(libs / stale)

    # Installing an older precompiled build also removes this build's optional native code.
    (build_tree / libs / manifest).unlink(missing_ok=True)
    _run(extract_from_precompiled, build_tree, tmp_path, link=False)
    assert not any(os.path.lexists(libs / name) for name in data)


@pytest.mark.parametrize("source_kind", ["wheel", "copy", "link"])
def test_precompiled_preserves_source_schemas(
    extract_from_precompiled, build_tree, tmp_path, monkeypatch, source_kind
):
    paths = (
        "tensorrt_llm/schemas/trtllm-serve-config.schema.json",
        "tensorrt_llm/usage/schemas/trtllm_usage_event_schema.json",
        "tensorrt_llm/_torch/modeling_v2/models/minimax_m3/m31_tuning/sm107/tp2/autotuner_cache.json",
    )
    for name in paths:
        path = Path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("current-checkout")
        old = build_tree / name
        old.parent.mkdir(parents=True, exist_ok=True)
        old.write_text("old-precompiled-build")
    source = build_tree
    if source_kind == "wheel":
        source = tmp_path / "precompiled.whl"
        with zipfile.ZipFile(source, "w") as archive:
            archive.writestr("fmha_sm100/__init__.py", "")
            for name in paths:
                archive.writestr(name, "old-precompiled-build")
    monkeypatch.setenv("TRTLLM_PRECOMPILED_LINK", "1" if source_kind == "link" else "0")
    extract_from_precompiled(
        str(source),
        PACKAGE_DATA
        + [
            "schemas/*.json",
            "usage/schemas/*.json",
            "_torch/modeling_v2/models/minimax_m3/m31_tuning/**/*.json",
        ],
        str(tmp_path),
    )
    for name in paths:
        assert Path(name).read_text() == "current-checkout"
        assert not Path(name).is_symlink()


def test_link_mode_rejects_a_wheel(extract_from_precompiled, build_tree, tmp_path):
    """There is no build tree to point at, so fail instead of copying."""
    from setuptools.errors import SetupError

    wheel = tmp_path / "tensorrt_llm-0.0.0.whl"
    wheel.write_text("")

    with pytest.raises(SetupError, match="TRTLLM_PRECOMPILED_LINK"):
        _run(extract_from_precompiled, wheel, tmp_path, link=True)


def test_wheel_extracts_embedded_nccl_ep(extract_from_precompiled, tmp_path, monkeypatch):
    """Wheel inputs stage NCCL-EP below 3rdparty for repackaging."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    monkeypatch.chdir(checkout)
    (checkout / "3rdparty" / "nccl_extensions").mkdir(parents=True)
    (checkout / "3rdparty" / "nccl_extensions" / "stale").write_text("stale")
    wheel = tmp_path / "tensorrt_llm-0.0.0.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("fmha_sm100/__init__.py", "")
        archive.writestr("nccl/ep/__init__.py", "")
        archive.writestr("nccl/ep/lib/libnccl_ep.so", "ep")
        archive.writestr("nccl/_extensions/bindings/binding.so", "binding")

    _run(extract_from_precompiled, wheel, tmp_path, link=False)

    package_root = checkout / "3rdparty" / "nccl_extensions"
    assert not (package_root / "stale").exists()
    assert (package_root / "nccl" / "ep" / "lib" / "libnccl_ep.so").read_text() == "ep"
    assert (package_root / "nccl" / "_extensions" / "bindings" / "binding.so").is_file()


# --------------------------------------------------------------------------
# Build-skew warning
# --------------------------------------------------------------------------
def _fake_git(monkeypatch, heads, diff_output="", diff_fails=False):
    """Stub ``git rev-parse`` / ``git diff`` with canned output."""
    import subprocess

    class Done:
        def __init__(self, stdout):
            self.stdout = stdout

    def run(argv, **kwargs):
        if "rev-parse" in argv:
            return Done(heads[argv[argv.index("-C") + 1]] + "\n")
        assert argv[1] == "diff", argv
        if diff_fails:
            raise subprocess.CalledProcessError(1, argv)
        return Done(diff_output)

    monkeypatch.setattr(subprocess, "run", run)


def test_no_warning_when_the_checkouts_match(warn_on_build_skew, monkeypatch, capfd):
    _fake_git(monkeypatch, {"/src": "a" * 40, ".": "a" * 40})

    warn_on_build_skew("/src")

    assert capfd.readouterr().out == ""


def test_no_warning_when_nothing_native_differs(warn_on_build_skew, monkeypatch, capfd):
    """The two checkouts are meant to differ; only the native inputs matter."""
    _fake_git(monkeypatch, {"/src": "a" * 40, ".": "b" * 40}, diff_output="")

    warn_on_build_skew("/src")

    assert capfd.readouterr().out == ""


def test_warns_when_native_inputs_differ(warn_on_build_skew, monkeypatch, capfd):
    _fake_git(
        monkeypatch,
        {"/src": "a" * 40, ".": "b" * 40},
        diff_output="cpp/one.cu\ncpp/two.cu\nsetup.py\n3rdparty/x\n",
    )

    warn_on_build_skew("/src")

    out = capfd.readouterr().out
    assert "WARNING" in out
    assert "aaaaaaaaaaaa" in out and "bbbbbbbbbbbb" in out
    assert "4 files feeding" in out
    assert "cpp/one.cu" in out and "..." in out
    assert "ABI skew" in out


def test_warns_generically_when_the_diff_cannot_be_taken(warn_on_build_skew, monkeypatch, capfd):
    """Two unrelated clones do not share an object store."""
    _fake_git(monkeypatch, {"/src": "a" * 40, ".": "b" * 40}, diff_fails=True)

    warn_on_build_skew("/src")

    out = capfd.readouterr().out
    assert "WARNING" in out and "could not be inspected" in out


def test_skew_check_is_skipped_outside_a_repo(warn_on_build_skew, monkeypatch, capfd):
    import subprocess

    def run(argv, **kwargs):
        raise subprocess.CalledProcessError(128, argv)

    monkeypatch.setattr(subprocess, "run", run)

    warn_on_build_skew("/src")

    assert "Cannot check for build skew" in capfd.readouterr().out


@pytest.mark.parametrize(
    "filename, skipped",
    [
        (
            "tensorrt_llm/_torch/modeling_v2/models/minimax_m3/m31_tuning/sm107/tp2/autotuner_cache.json",
            True,
        ),
        (
            "tensorrt_llm/_torch/modeling_v2/models/minimax_m3/m31_tuning/sm107/tp2/autotuner_cache.bin",
            False,
        ),
    ],
)
def test_m31_tactic_pins_are_source_owned(filename, skipped):
    assert _load("should_skip_precompiled_package_data")(filename) is skipped


_CUDA_HEADERS = tuple(
    f"cuda_{kind}.{suffix}" for kind in ("bf16", "fp16", "fp8") for suffix in ("h", "hpp")
)


@pytest.fixture(scope="module")
def linux_package_data() -> list[str]:
    tree = ast.parse(_SETUP_PY.read_text(encoding="utf-8"))
    platform_block = next(
        node
        for node in tree.body
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == "on_windows"
    )
    assignment = next(
        node
        for node in platform_block.orelse
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "package_data" for target in node.targets
        )
    )
    return ast.literal_eval(assignment.value)


def _cuda_source(build_tree: Path, tmp_path: Path, source_kind: str) -> Path:
    include = build_tree / "tensorrt_llm/include"
    include.mkdir(parents=True)
    for name in _CUDA_HEADERS:
        (include / name).write_text(name)
    toolkit_header = tmp_path / "build-toolkit-header.h"
    toolkit_header.write_text(_CUDA_HEADERS[0])
    (include / _CUDA_HEADERS[0]).unlink()
    (include / _CUDA_HEADERS[0]).symlink_to(toolkit_header)
    nested = include / "deep_gemm/compiler.cuh"
    nested.parent.mkdir()
    nested.write_text("nested header")
    if source_kind != "wheel":
        return build_tree
    wheel = tmp_path / "headers.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for file in build_tree.rglob("*"):
            if file.is_file():
                relative = file.relative_to(build_tree).as_posix()
                archive.write(file, relative.removeprefix("3rdparty/"))
    return wheel


@pytest.mark.parametrize("source_kind", ["wheel", "copy", "link"])
def test_precompiled_cuda_headers_replace_file_entries(
    extract_from_precompiled: Callable[[str, list[str], str], None],
    build_tree: Path,
    tmp_path: Path,
    linux_package_data: list[str],
    source_kind: str,
) -> None:
    source = _cuda_source(build_tree, tmp_path, source_kind)
    include = Path("tensorrt_llm/include")
    include.mkdir(parents=True)
    external = tmp_path / "toolkit"
    external.mkdir()
    for name in _CUDA_HEADERS:
        (external / name).write_text("toolkit")
    (include / _CUDA_HEADERS[1]).symlink_to(external / _CUDA_HEADERS[1])
    os.link(external / _CUDA_HEADERS[2], include / _CUDA_HEADERS[2])
    # A source and destination can already be the same inode in copy mode.
    os.link(build_tree / include / _CUDA_HEADERS[3], include / _CUDA_HEADERS[3])
    unrelated = include / "developer.h"
    unrelated.write_text("local header")

    _run(extract_from_precompiled, source, tmp_path, source_kind == "link", linux_package_data)

    for name in _CUDA_HEADERS:
        header = include / name
        assert header.read_text() == name
        assert header.is_symlink() == (source_kind == "link")
        assert (build_tree / include / name).read_text() == name
        assert (external / name).read_text() == "toolkit"
    assert (include / "deep_gemm/compiler.cuh").read_text() == "nested header"
    assert unrelated.read_text() == "local header"
    assert not list(include.glob(".cuda-headers-*"))
    if source_kind == "link":
        (build_tree / include / _CUDA_HEADERS[0]).write_text("rebuilt")
        assert (include / _CUDA_HEADERS[0]).read_text() == "rebuilt"


@pytest.mark.parametrize(
    "invalid_layout", ["package_link", "include_link", "header_directory", "missing_source"]
)
def test_precompiled_cuda_headers_reject_invalid_layout_before_mutation(
    extract_from_precompiled: Callable[[str, list[str], str], None],
    build_tree: Path,
    tmp_path: Path,
    linux_package_data: list[str],
    invalid_layout: str,
) -> None:
    from setuptools.errors import SetupError

    source = _cuda_source(build_tree, tmp_path, "copy")
    include = Path("tensorrt_llm/include")
    external = tmp_path / "shared"
    external.mkdir()
    (external / "keep.h").write_text("untouched")
    linked_parent = None
    if invalid_layout in ("package_link", "include_link"):
        linked_parent = include.parent if invalid_layout == "package_link" else include
        linked_parent.parent.mkdir(parents=True, exist_ok=True)
        linked_parent.symlink_to(external, target_is_directory=True)
        error = "must be a real directory"
    else:
        include.mkdir(parents=True)
        (include / _CUDA_HEADERS[0]).write_text("old")
        if invalid_layout == "header_directory":
            (include / _CUDA_HEADERS[-1]).mkdir()
            error = "Cannot replace CUDA header directory"
        else:
            missing = source / include / _CUDA_HEADERS[-1]
            missing.unlink()
            missing.symlink_to(tmp_path / "missing-toolkit-header.h")
            error = "CUDA header source is not a readable file"
    fmha = Path("3rdparty/fmha_sm100")
    fmha.mkdir(parents=True)
    (fmha / "keep.py").write_text("old fmha")

    with pytest.raises(SetupError, match=error):
        _run(extract_from_precompiled, source, tmp_path, False, linux_package_data)

    assert sorted(path.name for path in external.iterdir()) == ["keep.h"]
    assert (external / "keep.h").read_text() == "untouched"
    assert (fmha / "keep.py").read_text() == "old fmha"
    assert not Path("tensorrt_llm/libs").exists()
    if linked_parent is not None:
        assert linked_parent.is_symlink() and linked_parent.resolve() == external
    else:
        assert (include / _CUDA_HEADERS[0]).read_text() == "old"
        if invalid_layout == "header_directory":
            assert (include / _CUDA_HEADERS[-1]).is_dir()


def test_precompiled_cuda_header_read_failure_preserves_existing_headers(
    extract_from_precompiled: Callable[[str, list[str], str], None],
    build_tree: Path,
    tmp_path: Path,
    linux_package_data: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import shutil

    source = _cuda_source(build_tree, tmp_path, "copy")
    include = Path("tensorrt_llm/include")
    include.mkdir(parents=True)
    for name in _CUDA_HEADERS:
        (include / name).write_text("old")
    original_copy = shutil.copyfileobj
    calls = 0

    def fail_second_header(src: BinaryIO, dst: BinaryIO, length: int = 0) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            dst.write(b"partial")
            raise OSError("injected header read failure")
        original_copy(src, dst, length)

    monkeypatch.setattr(shutil, "copyfileobj", fail_second_header)
    with pytest.raises(OSError, match="injected header read failure"):
        _run(extract_from_precompiled, source, tmp_path, False, linux_package_data)

    assert calls == 2
    assert all((include / name).read_text() == "old" for name in _CUDA_HEADERS)
    assert not list(include.glob(".cuda-headers-*"))
    assert not Path("tensorrt_llm/libs").exists()
