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


def _run(extract, source, workspace, link):
    previous = os.environ.get("TRTLLM_PRECOMPILED_LINK")
    os.environ["TRTLLM_PRECOMPILED_LINK"] = "1" if link else "0"
    try:
        extract(str(source), PACKAGE_DATA, str(workspace))
    finally:
        if previous is None:
            os.environ.pop("TRTLLM_PRECOMPILED_LINK", None)
        else:
            os.environ["TRTLLM_PRECOMPILED_LINK"] = previous


@pytest.fixture(scope="module")
def linux_package_data() -> list[str]:
    """Return the Linux platform block of ``package_data`` in ``setup.py``.

    Only the top-level ``if on_windows: ... else: ...`` block is executed, with
    ``on_windows`` forced to False, so the test sees the real patterns without
    running ``setup()``. The entries ``setup.py`` appends after that block are
    not included.
    """
    tree = ast.parse(_SETUP_PY.read_text(encoding="utf-8"))
    platform_branch = next(
        node
        for node in tree.body
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == "on_windows"
    )
    namespace = {"on_windows": False}
    exec(
        compile(ast.Module(body=[platform_branch], type_ignores=[]), str(_SETUP_PY), "exec"),
        namespace,
    )
    return namespace["package_data"]


def _write_wheel(path: Path, members: dict[str, str]) -> Path:
    """Write a minimal precompiled wheel holding ``members`` (name -> content)."""
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("fmha_sm100/__init__.py", "")
        for name, content in members.items():
            archive.writestr(name, content)
    return path


def _install(
    extract: Callable[[str, list[str], str], None],
    package_data: list[str],
    build_tree: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source_kind: str,
    contents: dict[str, str],
) -> None:
    """Install ``contents`` from a wheel, or by copying or linking ``build_tree``.

    For the copy and link sources the files must already exist in ``build_tree``.
    """
    source = build_tree
    if source_kind == "wheel":
        source = _write_wheel(tmp_path / "precompiled.whl", contents)
    monkeypatch.setenv("TRTLLM_PRECOMPILED_LINK", "1" if source_kind == "link" else "0")
    extract(str(source), package_data, str(tmp_path))


def _assert_installed(contents: dict[str, str], source_kind: str) -> None:
    """Check that every path in ``contents`` holds its content, linked in link mode."""
    for name, content in contents.items():
        artifact = Path(name)
        assert artifact.read_text() == content, name
        assert artifact.is_symlink() == (source_kind == "link"), name


# NIXL and UCX in their own installed layout, as in /usr/local/ucx/lib:
# libraries directly under libs/nixl and libs/ucx, plugins in subdirectories,
# versioned SONAMEs and a SONAME symlink chain.
_TRANSPORT_FILES = (
    "tensorrt_llm/libs/nixl/libnixl.so",
    "tensorrt_llm/libs/nixl/plugins/libplugin_UCX.so",
    "tensorrt_llm/libs/ucx/libucp.so.0.0.0",
    "tensorrt_llm/libs/ucx/libucs.so.0",
    "tensorrt_llm/libs/ucx/ucx/libuct_cuda.so.0",
)
_TRANSPORT_SYMLINKS = {
    "tensorrt_llm/libs/ucx/libucp.so.0": "libucp.so.0.0.0",
    "tensorrt_llm/libs/ucx/libucp.so": "libucp.so.0",
}
_UCP_REAL = "tensorrt_llm/libs/ucx/libucp.so.0.0.0"


def _transport_contents() -> dict[str, str]:
    """Map every transport path to the content it must resolve to."""
    contents = {name: name for name in _TRANSPORT_FILES}
    contents.update({name: _UCP_REAL for name in _TRANSPORT_SYMLINKS})
    return contents


def _make_transport_tree(root: Path) -> None:
    """Create the NIXL/UCX files and SONAME symlinks below ``root``."""
    for name in _TRANSPORT_FILES:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    for name, target in _TRANSPORT_SYMLINKS.items():
        (root / name).symlink_to(target)


@pytest.mark.parametrize("source_kind", ["wheel", "copy", "link"])
def test_precompiled_keeps_direct_and_nested_transport_libraries(
    extract_from_precompiled: Callable[[str, list[str], str], None],
    linux_package_data: list[str],
    build_tree: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source_kind: str,
) -> None:
    """Precompiled installs keep NIXL/UCX libraries at every depth.

    ``libs/nixl/**/*`` and ``libs/ucx/**/*`` must select the libraries directly
    in ``libs/nixl`` and ``libs/ucx`` as well as the nested plugins. Versioned
    SONAMEs and the symlink chain to them must also arrive, resolving to the
    real library. Wheels store the symlinks as regular files.
    """
    contents = _transport_contents()
    _make_transport_tree(build_tree)
    _install(
        extract_from_precompiled,
        linux_package_data,
        build_tree,
        tmp_path,
        monkeypatch,
        source_kind,
        contents,
    )
    _assert_installed(contents, source_kind)


# build_wheel.py installs these CUDA headers directly in tensorrt_llm/include,
# where DeepGEMM's NVRTC compilation looks for them.
_CUDA_HEADERS = tuple(
    f"tensorrt_llm/include/cuda_{kind}.{suffix}"
    for kind in ("fp16", "bf16", "fp8")
    for suffix in ("h", "hpp")
)


@pytest.mark.parametrize("source_kind", ["wheel", "copy", "link"])
def test_precompiled_keeps_the_cuda_headers_directly_in_include(
    extract_from_precompiled: Callable[[str, list[str], str], None],
    linux_package_data: list[str],
    build_tree: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source_kind: str,
) -> None:
    """``include/**/*`` selects the headers directly in ``include`` and nested ones."""
    contents = {
        name: name for name in (*_CUDA_HEADERS, "tensorrt_llm/include/deep_gemm/impls/a.cuh")
    }
    for name in contents:
        path = build_tree / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    _install(
        extract_from_precompiled,
        linux_package_data,
        build_tree,
        tmp_path,
        monkeypatch,
        source_kind,
        contents,
    )
    _assert_installed(contents, source_kind)


def _setuptools_selection(package_data: list[str], root: Path) -> set[str]:
    """Return the ``tensorrt_llm`` files below ``root`` that setuptools packages.

    This is the selection ``build_py`` makes when ``setup.py`` builds a wheel.
    """
    from setuptools import Distribution
    from setuptools.command.build_py import build_py

    command = build_py(
        Distribution(
            {
                "packages": ["tensorrt_llm"],
                "package_dir": {"tensorrt_llm": str(root / "tensorrt_llm")},
                "package_data": {"tensorrt_llm": package_data},
            }
        )
    )
    command.ensure_finalized()
    ((package, _, _, filenames),) = command.data_files
    return {f"{package}/{Path(name).as_posix()}" for name in filenames}


@pytest.mark.parametrize("source_kind", ["wheel", "copy", "link"])
def test_precompiled_extracts_everything_setuptools_packages_below_recursive_patterns(
    extract_from_precompiled: Callable[[str, list[str], str], None],
    linux_package_data: list[str],
    build_tree: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source_kind: str,
) -> None:
    """Precompiled installs select what setuptools selects under every ``X/**/*``.

    The tree holds a file directly under, and a file nested below, the root of
    every ``X/**/*`` pattern in the Linux platform block of ``package_data``.
    Every file setuptools' ``build_py`` selects in the tree must also be installed.
    """
    roots = [
        pattern[: -len("/**/*")] for pattern in linux_package_data if pattern.endswith("/**/*")
    ]
    assert {"include", "libs/nixl", "libs/ucx"} <= set(roots)
    contents = {}
    for root in roots:
        for name in ("direct.bin", "nested/inner.bin"):
            contents[f"tensorrt_llm/{root}/{name}"] = f"{root}/{name}"
    for name, content in contents.items():
        path = build_tree / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)

    selected = _setuptools_selection(linux_package_data, build_tree)
    assert set(contents) <= selected
    expected = {name: (build_tree / name).read_text() for name in selected}
    _install(
        extract_from_precompiled,
        linux_package_data,
        build_tree,
        tmp_path,
        monkeypatch,
        source_kind,
        expected,
    )
    _assert_installed(expected, source_kind)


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
        str(source), PACKAGE_DATA + ["schemas/*.json", "usage/schemas/*.json"], str(tmp_path)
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
