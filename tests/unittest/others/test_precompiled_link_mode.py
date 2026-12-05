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
import ntpath
import os
import re
import tempfile
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import IO

import pytest

pytestmark = pytest.mark.cpu_only

_SETUP_PY = Path(__file__).resolve().parents[3] / "setup.py"
_WANTED = (
    "is_visual_gen_native_artifact",
    "stage_visual_gen_native_libs",
    "should_skip_precompiled_package_data",
    "warn_on_build_skew",
    "precompiled_wheel_member_path",
    "extract_from_precompiled",
)


def _load(name, os_module: ModuleType | SimpleNamespace = os):
    """Return the setup.py function ``name``, with ``os_module`` as its ``os``."""
    assert _SETUP_PY.is_file(), _SETUP_PY
    tree = ast.parse(_SETUP_PY.read_text(encoding="utf-8"))
    wanted = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in _WANTED
    ]
    assert {node.name for node in wanted} == set(_WANTED)
    namespace = {"os": os_module, "re": re, "Path": Path}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), str(_SETUP_PY), "exec"), namespace)
    return namespace[name]


@pytest.fixture(scope="module")
def extract_from_precompiled():
    return _load("extract_from_precompiled")


@pytest.fixture(scope="module")
def warn_on_build_skew():
    return _load("warn_on_build_skew")


@pytest.fixture(scope="module")
def precompiled_wheel_member_path() -> Callable[[str], str]:
    return _load("precompiled_wheel_member_path")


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
    extract: Callable[..., None],
    source: Path,
    workspace: Path,
    link: bool,
    package_data: list[str] = PACKAGE_DATA,
) -> None:
    previous = os.environ.get("TRTLLM_PRECOMPILED_LINK")
    os.environ["TRTLLM_PRECOMPILED_LINK"] = "1" if link else "0"
    try:
        extract(str(source), package_data, str(workspace))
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


@pytest.fixture
def umask_022() -> Iterator[None]:
    """Pin the umask, so the mode of a new file is 0o644."""
    previous = os.umask(0o022)
    try:
        yield
    finally:
        os.umask(previous)


def _snapshot(root: Path) -> dict[str, str]:
    """Map every entry below ``root``, without following links, to its state."""
    state = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            state[str(path.relative_to(root))] = f"link:{os.readlink(path)}"
        elif path.is_dir():
            state[str(path.relative_to(root))] = "dir"
        else:
            state[str(path.relative_to(root))] = f"file:{path.read_text()}"
    return state


def _install_wheel(
    extract: Callable[..., None], package_data: list[str], wheel: Path, workspace: Path
) -> None:
    """Install ``wheel`` into the current directory."""
    _run(extract, wheel, workspace, link=False, package_data=package_data)


def test_wheel_replaces_link_mode_symlinks_without_touching_the_build_tree(
    extract_from_precompiled: Callable[..., None],
    linux_package_data: list[str],
    build_tree: Path,
    tmp_path: Path,
    umask_022: None,
) -> None:
    """A wheel install over a link-mode checkout leaves the shared build tree alone.

    A ``TRTLLM_PRECOMPILED_LINK=1`` install leaves the libraries as symlinks
    into another checkout's build tree. The wheel install replaces each link by
    a regular file with the wheel's content and the mode of a new file.
    """
    names = (*_TRANSPORT_FILES, *_TRANSPORT_SYMLINKS)
    _make_transport_tree(build_tree)
    shared = _snapshot(build_tree)
    _run(extract_from_precompiled, build_tree, tmp_path, link=True, package_data=linux_package_data)
    assert all(Path(name).is_symlink() for name in names)

    wheel = _write_wheel(tmp_path / "precompiled.whl", {name: f"wheel:{name}" for name in names})
    _install_wheel(extract_from_precompiled, linux_package_data, wheel, tmp_path)

    assert _snapshot(build_tree) == shared
    for name in names:
        artifact = Path(name)
        assert not artifact.is_symlink(), name
        assert artifact.read_text() == f"wheel:{name}", name
        assert artifact.stat().st_mode & 0o777 == 0o644, name


@pytest.mark.parametrize("target_exists", [True, False], ids=["existing", "dangling"])
def test_wheel_replaces_the_transport_directory_links_of_a_linking_build(
    extract_from_precompiled: Callable[..., None],
    linux_package_data: list[str],
    build_tree: Path,
    tmp_path: Path,
    target_exists: bool,
) -> None:
    """A wheel install over a linking build leaves the system NIXL and UCX alone.

    ``build_wheel.py --linking_install_binary`` makes ``libs/nixl`` and
    ``libs/ucx`` directory links to the system installations, which hold
    libraries directly in the linked directory and in subdirectories. The
    wheel install replaces both links with real directories holding the
    wheel's direct and nested libraries. A checkout reused outside the
    container that built it has dangling links there, which are replaced too.
    """
    system = tmp_path / "system"
    if target_exists:
        _make_transport_tree(system)
    Path("tensorrt_llm/libs").mkdir(parents=True)
    for name in ("nixl", "ucx"):
        Path("tensorrt_llm/libs", name).symlink_to(system / "tensorrt_llm" / "libs" / name)
    before = _snapshot(system) if target_exists else None
    contents = {name: f"wheel:{name}" for name in (*_TRANSPORT_FILES, *_TRANSPORT_SYMLINKS)}
    wheel = _write_wheel(tmp_path / "precompiled.whl", contents)

    _install_wheel(extract_from_precompiled, linux_package_data, wheel, tmp_path)

    if target_exists:
        assert _snapshot(system) == before
    else:
        assert not system.exists()
    for name in ("nixl", "ucx"):
        directory = Path("tensorrt_llm/libs", name)
        assert directory.is_dir() and not directory.is_symlink(), name
    for name, content in contents.items():
        artifact = Path(name)
        assert not artifact.is_symlink(), name
        assert artifact.read_text() == content, name


@pytest.mark.parametrize("source_kind", ["wheel", "copy", "link"])
def test_precompiled_replaces_the_links_of_a_linking_build(
    extract_from_precompiled: Callable[[str, list[str], str], None],
    linux_package_data: list[str],
    build_tree: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source_kind: str,
) -> None:
    """Every precompiled source leaves the system NIXL/UCX and the CUDA toolkit alone.

    ``build_wheel.py --linking_install_binary`` makes ``libs/nixl`` and
    ``libs/ucx`` directory links to the system installations and links each
    CUDA header in ``include`` to the toolkit's. The install replaces those
    links: the destination gets real directories holding the libraries
    directly in them and nested below them, and the headers, as regular files
    with the source's content, or in link mode as links into the source
    checkout. The linked system and toolkit files are not changed.
    """
    system = tmp_path / "system"
    _make_transport_tree(system)
    toolkit = tmp_path / "toolkit"
    toolkit.mkdir()
    for name in _CUDA_HEADERS:
        (toolkit / Path(name).name).write_text(f"toolkit:{name}")
    Path("tensorrt_llm/libs").mkdir(parents=True)
    Path("tensorrt_llm/include").mkdir()
    for name in ("nixl", "ucx"):
        Path("tensorrt_llm/libs", name).symlink_to(system / "tensorrt_llm" / "libs" / name)
    for name in _CUDA_HEADERS:
        Path(name).symlink_to(toolkit / Path(name).name)
    outside = {root: _snapshot(root) for root in (system, toolkit)}
    contents = {name: f"precompiled:{name}" for name in (*_TRANSPORT_FILES, *_CUDA_HEADERS)}
    for name, content in contents.items():
        path = build_tree / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)

    _install(
        extract_from_precompiled,
        linux_package_data,
        build_tree,
        tmp_path,
        monkeypatch,
        source_kind,
        contents,
    )

    assert {root: _snapshot(root) for root in outside} == outside
    for name in ("nixl", "nixl/plugins", "ucx", "ucx/ucx"):
        directory = Path("tensorrt_llm/libs", name)
        assert directory.is_dir() and not directory.is_symlink(), name
    for name, content in contents.items():
        artifact = Path(name)
        assert artifact.read_text() == content, name
        if source_kind == "link":
            assert Path(os.readlink(artifact)) == build_tree / name, name
        else:
            assert not artifact.is_symlink(), name


@pytest.mark.parametrize(
    "member",
    [
        "tensorrt_llm/libs/nixl/./libnixl.so",
        "tensorrt_llm//libs/nixl/libnixl.so",
        "/tensorrt_llm/libs/nixl/libnixl.so",
        "tensorrt_llm/libs/../libs/nixl/libnixl.so",
        "tensorrt_llm/libs/nixl/",
        "tensorrt_llm/include/generated/model?.h",
    ],
)
def test_wheel_member_path_matches_zipfile(
    precompiled_wheel_member_path: Callable[[str], str], tmp_path: Path, member: str
) -> None:
    out = tmp_path / "zipfile"
    with zipfile.ZipFile(tmp_path / "member.whl", "w") as archive:
        archive.writestr(member, "")
    with zipfile.ZipFile(tmp_path / "member.whl") as archive:
        expected = os.path.relpath(archive.extract(member, out), out)

    assert precompiled_wheel_member_path(member) == expected


@pytest.mark.parametrize(
    ("member", "expected"),
    [
        ("tensorrt_llm/libs/libnixl.so", r"tensorrt_llm\libs\libnixl.so"),
        ("tensorrt_llm/include/generated/model?.h", r"tensorrt_llm\include\generated\model_.h"),
        ("tensorrt_llm/libs/a:b<c>.so", r"tensorrt_llm\libs\a_b_c_.so"),
        ("tensorrt_llm/include/tree./x.h", r"tensorrt_llm\include\tree\x.h"),
    ],
)
def test_wheel_member_path_applies_the_windows_name_rules(member: str, expected: str) -> None:
    """On Windows, invalid characters become '_' and trailing dots are dropped, as in zipfile."""
    windows_os = SimpleNamespace(sep="\\", curdir=".", pardir="..", path=ntpath)
    precompiled_wheel_member_path = _load("precompiled_wheel_member_path", windows_os)

    assert precompiled_wheel_member_path(member) == expected


def test_wheel_sanitizes_members_that_climb_out_of_the_package(
    extract_from_precompiled: Callable[..., None],
    linux_package_data: list[str],
    build_tree: Path,
    tmp_path: Path,
) -> None:
    """A ``..`` member lands where ``ZipFile.extract`` would put it, inside the checkout.

    ``fnmatch``'s ``*`` matches ``/`` and ``..``, so
    ``tensorrt_llm/libs/nixl/../../../../outside_link`` matches ``libs/nixl/**/*``.
    Its raw name points at a link above the checkout, which must be left alone.
    """
    shared = tmp_path / "shared.so"
    shared.write_text("shared")
    outside = tmp_path / "outside_link"
    outside.symlink_to(shared)
    assert Path.cwd().parent == tmp_path
    wheel = _write_wheel(
        tmp_path / "precompiled.whl",
        {
            "tensorrt_llm/libs/nixl/libnixl.so": "nixl",
            "tensorrt_llm/libs/nixl/../../../../outside_link": "wheel",
        },
    )

    _install_wheel(extract_from_precompiled, linux_package_data, wheel, tmp_path)

    assert outside.is_symlink()
    assert shared.read_text() == "shared"
    landed = Path("tensorrt_llm/libs/nixl/outside_link")
    assert not landed.is_symlink()
    assert landed.read_text() == "wheel"


def test_wheel_refuses_a_package_linked_outside_the_checkout(
    extract_from_precompiled: Callable[..., None],
    linux_package_data: list[str],
    build_tree: Path,
    tmp_path: Path,
) -> None:
    """With ``tensorrt_llm`` itself elsewhere, nothing is removed or written."""
    from setuptools.errors import SetupError

    package = tmp_path / "outside-package"
    package.mkdir()
    (tmp_path / "outside-libs" / "nixl").mkdir(parents=True)
    (tmp_path / "outside-libs" / "nixl" / "libnixl.so").write_text("sys")
    (package / "libs").symlink_to(tmp_path / "outside-libs")
    Path("tensorrt_llm").symlink_to(package)
    Path("3rdparty/fmha_sm100").mkdir(parents=True)
    Path("3rdparty/fmha_sm100/__init__.py").write_text("checkout")
    Path("3rdparty/nccl_extensions/nccl/ep").mkdir(parents=True)
    Path("3rdparty/nccl_extensions/nccl/ep/__init__.py").write_text("checkout")
    roots = (Path.cwd(), tmp_path / "outside-libs", package)
    before = {root: _snapshot(root) for root in roots}
    wheel = _write_wheel(
        tmp_path / "precompiled.whl",
        {"nccl/ep/__init__.py": "wheel", "tensorrt_llm/libs/nixl/libnixl.so": "wheel"},
    )

    with pytest.raises(SetupError, match="outside the checkout"):
        _install_wheel(extract_from_precompiled, linux_package_data, wheel, tmp_path)

    assert {root: _snapshot(root) for root in before} == before


def test_wheel_refuses_a_3rdparty_linked_outside_the_checkout(
    extract_from_precompiled: Callable[..., None],
    linux_package_data: list[str],
    build_tree: Path,
    tmp_path: Path,
) -> None:
    """With ``3rdparty`` linked to a shared tree, its FMHA tree is not removed."""
    from setuptools.errors import SetupError

    shared = tmp_path / "shared-3rdparty"
    (shared / "fmha_sm100").mkdir(parents=True)
    (shared / "fmha_sm100" / "__init__.py").write_text("shared")
    Path("3rdparty").symlink_to(shared)
    Path("tensorrt_llm/libs").mkdir(parents=True)
    Path("tensorrt_llm/libs/libtensorrt_llm.so").write_text("previous")
    before = {root: _snapshot(root) for root in (shared, Path.cwd())}
    wheel = _write_wheel(
        tmp_path / "precompiled.whl", {"tensorrt_llm/libs/libtensorrt_llm.so": "wheel"}
    )

    with pytest.raises(SetupError, match="3rdparty resolves to"):
        _install_wheel(extract_from_precompiled, linux_package_data, wheel, tmp_path)

    assert {root: _snapshot(root) for root in before} == before


@pytest.mark.parametrize("top", ["tensorrt_llm", "3rdparty"])
def test_wheel_refuses_a_top_level_path_that_is_not_a_directory(
    extract_from_precompiled: Callable[..., None],
    linux_package_data: list[str],
    build_tree: Path,
    tmp_path: Path,
    top: str,
) -> None:
    """A regular file where ``tensorrt_llm`` or ``3rdparty`` belongs is refused before any change."""
    from setuptools.errors import SetupError

    for directory in {"tensorrt_llm", "3rdparty"} - {top}:
        Path(directory).mkdir()
    Path(top).write_text("not a directory")
    if top != "3rdparty":
        Path("3rdparty/fmha_sm100").mkdir()
        Path("3rdparty/fmha_sm100/__init__.py").write_text("checkout")
    before = _snapshot(Path.cwd())
    wheel = _write_wheel(
        tmp_path / "precompiled.whl", {"tensorrt_llm/libs/libtensorrt_llm.so": "wheel"}
    )

    with pytest.raises(SetupError, match=f"{top} is not a directory"):
        _install_wheel(extract_from_precompiled, linux_package_data, wheel, tmp_path)

    assert _snapshot(Path.cwd()) == before


_STAGING_ROOTS = (
    "fmha_sm100",
    "fmha_sm100_q8kv8",
    "fmha_sm100_prefill_bf16x",
    "nccl_extensions",
)


@pytest.mark.parametrize("root", _STAGING_ROOTS)
def test_wheel_refuses_a_staging_root_that_is_a_regular_file(
    extract_from_precompiled: Callable[..., None],
    linux_package_data: list[str],
    build_tree: Path,
    tmp_path: Path,
    root: str,
) -> None:
    """A regular file at a staging root is refused before any tree is removed."""
    from setuptools.errors import SetupError

    Path("tensorrt_llm").mkdir()
    Path("3rdparty").mkdir()
    for other in _STAGING_ROOTS:
        if other == root:
            Path("3rdparty", other).write_text("not a directory")
        else:
            Path("3rdparty", other).mkdir()
            Path("3rdparty", other, "__init__.py").write_text("checkout")
    before = _snapshot(Path.cwd())
    wheel = _write_wheel(
        tmp_path / "precompiled.whl",
        {
            "fmha_sm100_q8kv8/__init__.py": "wheel",
            "fmha_sm100_prefill_bf16x/__init__.py": "wheel",
            "nccl/ep/__init__.py": "wheel",
            "tensorrt_llm/libs/libtensorrt_llm.so": "wheel",
        },
    )

    with pytest.raises(
        SetupError, match=re.escape(f"{os.path.join('3rdparty', root)} is not a directory")
    ):
        _install_wheel(extract_from_precompiled, linux_package_data, wheel, tmp_path)

    assert _snapshot(Path.cwd()) == before


def test_wheel_replaces_a_directory_link_inside_the_checkout(
    extract_from_precompiled: Callable[..., None],
    linux_package_data: list[str],
    build_tree: Path,
    tmp_path: Path,
) -> None:
    """A link into tracked sources is replaced, so the wheel's headers do not overwrite them.

    ``include/deep_gemm`` links to ``cpp/include/tensorrt_llm/deep_gemm``, so
    the destination still resolves inside the checkout.
    """
    sources = Path("cpp/include/tensorrt_llm/deep_gemm")
    (sources / "impls").mkdir(parents=True)
    (sources / "impls" / "a.cuh").write_text("source")
    Path("tensorrt_llm/include").mkdir(parents=True)
    Path("tensorrt_llm/include/deep_gemm").symlink_to(sources.resolve())
    wheel = _write_wheel(
        tmp_path / "precompiled.whl", {"tensorrt_llm/include/deep_gemm/impls/a.cuh": "wheel"}
    )

    _install_wheel(extract_from_precompiled, linux_package_data, wheel, tmp_path)

    assert (sources / "impls" / "a.cuh").read_text() == "source"
    deep_gemm = Path("tensorrt_llm/include/deep_gemm")
    assert deep_gemm.is_dir() and not deep_gemm.is_symlink()
    assert (deep_gemm / "impls" / "a.cuh").read_text() == "wheel"


@pytest.mark.parametrize(
    ("blocker", "message"),
    [
        ("file", "tensorrt_llm/libs/nixl is not a directory"),
        ("directory", "tensorrt_llm/libs/nixl/libnixl.so is a directory"),
    ],
)
def test_wheel_refuses_before_writing_anything(
    extract_from_precompiled: Callable[..., None],
    linux_package_data: list[str],
    build_tree: Path,
    tmp_path: Path,
    blocker: str,
    message: str,
) -> None:
    """A destination that cannot be written is found before the first write.

    Either ``libs/nixl`` is a regular file where a member needs a directory,
    or ``libs/nixl/libnixl.so`` is a real directory where a member is a file.
    """
    from setuptools.errors import SetupError

    Path("tensorrt_llm/libs").mkdir(parents=True)
    Path("tensorrt_llm/libs/libtensorrt_llm.so").write_text("previous")
    if blocker == "file":
        Path("tensorrt_llm/libs/nixl").write_text("not a directory")
    else:
        Path("tensorrt_llm/libs/nixl/libnixl.so").mkdir(parents=True)
    Path("3rdparty/fmha_sm100").mkdir(parents=True)
    Path("3rdparty/fmha_sm100/__init__.py").write_text("checkout")
    before = _snapshot(Path.cwd())
    wheel = _write_wheel(
        tmp_path / "precompiled.whl",
        {
            "tensorrt_llm/libs/libtensorrt_llm.so": "wheel",
            "tensorrt_llm/libs/nixl/libnixl.so": "wheel",
        },
    )

    with pytest.raises(SetupError, match=re.escape(message)):
        _install_wheel(extract_from_precompiled, linux_package_data, wheel, tmp_path)

    assert _snapshot(Path.cwd()) == before


@pytest.mark.parametrize("file_first", [True, False])
def test_wheel_refuses_a_member_that_is_also_the_directory_of_another(
    extract_from_precompiled: Callable[..., None],
    linux_package_data: list[str],
    build_tree: Path,
    tmp_path: Path,
    file_first: bool,
) -> None:
    """A wheel file at a path the wheel also uses as a directory is found before the first write.

    Neither path exists in the checkout, so only the wheel itself conflicts.
    """
    from setuptools.errors import SetupError

    Path("tensorrt_llm/include").mkdir(parents=True)
    Path("3rdparty/fmha_sm100").mkdir(parents=True)
    Path("3rdparty/fmha_sm100/__init__.py").write_text("checkout")
    before = _snapshot(Path.cwd())
    members = ["tensorrt_llm/include/tree/node", "tensorrt_llm/include/tree/node/header.h"]
    if not file_first:
        members.reverse()
    wheel = _write_wheel(tmp_path / "precompiled.whl", {name: "wheel" for name in members})

    with pytest.raises(SetupError, match="tensorrt_llm/include/tree/node is also a directory"):
        _install_wheel(extract_from_precompiled, linux_package_data, wheel, tmp_path)

    assert _snapshot(Path.cwd()) == before


@pytest.mark.parametrize("file_first", [True, False])
@pytest.mark.parametrize(
    ("prefix", "staged"),
    [
        ("fmha_sm100", "3rdparty/fmha_sm100"),
        ("fmha_sm100_q8kv8", "3rdparty/fmha_sm100_q8kv8"),
        ("nccl/ep", "3rdparty/nccl_extensions/nccl/ep"),
    ],
)
def test_wheel_refuses_a_staged_member_that_is_also_the_directory_of_another(
    extract_from_precompiled: Callable[..., None],
    linux_package_data: list[str],
    build_tree: Path,
    tmp_path: Path,
    prefix: str,
    staged: str,
    file_first: bool,
) -> None:
    """A file/directory conflict among the staged 3rdparty members is found before any cleanup."""
    from setuptools.errors import SetupError

    Path("tensorrt_llm").mkdir()
    for package in ("fmha_sm100", "fmha_sm100_q8kv8", "nccl_extensions/nccl/ep"):
        Path("3rdparty", package).mkdir(parents=True)
        Path("3rdparty", package, "__init__.py").write_text("checkout")
    before = _snapshot(Path.cwd())
    members = [f"{prefix}/kernels", f"{prefix}/kernels/x.py"]
    if not file_first:
        members.reverse()
    wheel = _write_wheel(tmp_path / "precompiled.whl", {name: "wheel" for name in members})

    conflict = os.path.join(*staged.split("/"), "kernels")
    with pytest.raises(SetupError, match=re.escape(f"{conflict} is also a directory")):
        _install_wheel(extract_from_precompiled, linux_package_data, wheel, tmp_path)

    assert _snapshot(Path.cwd()) == before


@pytest.mark.parametrize("with_manifest", [False, True])
def test_wheel_checks_a_libs_file_only_when_staging_visual_gen_libs(
    extract_from_precompiled: Callable[..., None],
    linux_package_data: list[str],
    build_tree: Path,
    tmp_path: Path,
    with_manifest: bool,
) -> None:
    """A regular file at ``tensorrt_llm/libs`` is refused, before any cleanup, only for VisualGen.

    Without a VisualGen manifest and with no ``libs`` members, the install
    writes nothing into ``libs`` and leaves the file alone.
    """
    from setuptools.errors import SetupError

    Path("tensorrt_llm").mkdir()
    Path("tensorrt_llm/libs").write_text("not a directory")
    Path("3rdparty/fmha_sm100").mkdir(parents=True)
    Path("3rdparty/fmha_sm100/__init__.py").write_text("checkout")
    Path("3rdparty/fmha_sm100_q8kv8").mkdir()
    Path("3rdparty/fmha_sm100_q8kv8/__init__.py").write_text("checkout")
    before = _snapshot(Path.cwd())
    members = {"fmha_sm100_q8kv8/__init__.py": "wheel"}
    if with_manifest:
        library = "libth_visual_gen_example.so"
        members[f"tensorrt_llm/libs/{library}"] = "wheel"
        members["tensorrt_llm/libs/visual_gen_native.json"] = json.dumps(
            {"models/example": {"library": library, "namespace": "vg_example"}}
        )
    wheel = _write_wheel(tmp_path / "precompiled.whl", members)

    if with_manifest:
        libs = os.path.join("tensorrt_llm", "libs")
        with pytest.raises(SetupError, match=re.escape(f"{libs} is not a directory")):
            _install_wheel(extract_from_precompiled, linux_package_data, wheel, tmp_path)
        assert _snapshot(Path.cwd()) == before
    else:
        _install_wheel(extract_from_precompiled, linux_package_data, wheel, tmp_path)
        assert Path("tensorrt_llm/libs").read_text() == "not a directory"
        assert Path("3rdparty/fmha_sm100/__init__.py").read_text() == ""
        assert Path("3rdparty/fmha_sm100_q8kv8/__init__.py").read_text() == "wheel"


def test_wheel_removes_temporary_files_left_by_a_killed_install(
    extract_from_precompiled: Callable[..., None],
    linux_package_data: list[str],
    build_tree: Path,
    tmp_path: Path,
) -> None:
    """Only names that ``tempfile.mkstemp`` gives the writer are removed."""
    nixl = Path("tensorrt_llm/libs/nixl")
    nixl.mkdir(parents=True)
    fd, _ = tempfile.mkstemp(dir=nixl, prefix=".precompiled-")
    os.close(fd)
    (nixl / ".precompiled-notes").write_text("user")
    wheel = _write_wheel(
        tmp_path / "precompiled.whl", {"tensorrt_llm/libs/nixl/libnixl.so": "wheel"}
    )

    _install_wheel(extract_from_precompiled, linux_package_data, wheel, tmp_path)

    assert sorted(p.name for p in nixl.iterdir()) == [".precompiled-notes", "libnixl.so"]


@pytest.mark.parametrize("link", [False, True], ids=["copy", "link"])
def test_local_directory_skips_temporary_files_of_the_wheel_writer(
    extract_from_precompiled: Callable[..., None],
    linux_package_data: list[str],
    build_tree: Path,
    tmp_path: Path,
    link: bool,
) -> None:
    nixl = build_tree / "tensorrt_llm" / "libs" / "nixl"
    nixl.mkdir(parents=True)
    (nixl / "libnixl.so").write_text("nixl")
    fd, _ = tempfile.mkstemp(dir=nixl, prefix=".precompiled-")
    os.close(fd)

    _run(extract_from_precompiled, build_tree, tmp_path, link=link, package_data=linux_package_data)

    assert sorted(p.name for p in Path("tensorrt_llm/libs/nixl").iterdir()) == ["libnixl.so"]


def test_wheel_keeps_the_previous_library_when_writing_fails(
    extract_from_precompiled: Callable[..., None],
    linux_package_data: list[str],
    build_tree: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An interrupted write leaves the previous file in place and no temporary files."""
    import shutil

    nixl = Path("tensorrt_llm/libs/nixl/libnixl.so")
    nixl.parent.mkdir(parents=True)
    nixl.write_text("previous")
    wheel = _write_wheel(tmp_path / "precompiled.whl", {nixl.as_posix(): "wheel"})
    copyfileobj = shutil.copyfileobj

    def interrupted(source: IO[bytes], target: IO[bytes], *args: object, **kwargs: object) -> None:
        # Only the NIXL member fails; ZipFile.extract copies fmha_sm100 this way too.
        if source.name != nixl.as_posix():
            return copyfileobj(source, target, *args, **kwargs)
        target.write(b"partial")
        raise OSError("interrupted")

    monkeypatch.setattr(shutil, "copyfileobj", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        _install_wheel(extract_from_precompiled, linux_package_data, wheel, tmp_path)

    assert nixl.read_text() == "previous"
    assert [p.name for p in nixl.parent.iterdir()] == [nixl.name]


def test_wheel_keeps_the_mode_of_an_existing_regular_file(
    extract_from_precompiled: Callable[..., None],
    linux_package_data: list[str],
    build_tree: Path,
    tmp_path: Path,
    umask_022: None,
) -> None:
    """A wheel refresh replaces an existing regular file's content and keeps its permission bits.

    A restrictive mode set on an installed library survives the refresh.
    """
    nixl = Path("tensorrt_llm/libs/nixl/libnixl.so")
    nixl.parent.mkdir(parents=True)
    nixl.write_text("previous")
    nixl.chmod(0o640)
    wheel = _write_wheel(tmp_path / "precompiled.whl", {nixl.as_posix(): "wheel"})

    _install_wheel(extract_from_precompiled, linux_package_data, wheel, tmp_path)

    assert not nixl.is_symlink()
    assert nixl.read_text() == "wheel"
    assert nixl.stat().st_mode & 0o7777 == 0o640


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
@pytest.mark.parametrize("with_manifest", [True, False])
def test_precompiled_stages_visual_gen_libs_into_a_linked_libs_directory(
    extract_from_precompiled: Callable[[str, list[str], str], None],
    linux_package_data: list[str],
    build_tree: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    with_manifest: bool,
    source_kind: str,
) -> None:
    """VisualGen staging replaces a ``libs`` link instead of writing or removing files through it.

    The source holds no ordinary ``libs`` files, so only the VisualGen staging
    writes into ``libs``. A source without a manifest removes stale VisualGen
    files from the checkout's ``libs``, not from the linked tree.
    """
    library = "libth_visual_gen_example.so"
    manifest = "visual_gen_native.json"
    shared = tmp_path / "shared-libs"
    shared.mkdir()
    (shared / library).write_text("shared")
    (shared / manifest).write_text("{}")
    Path("tensorrt_llm").mkdir()
    Path("tensorrt_llm/libs").symlink_to(shared)
    before = _snapshot(shared)
    (build_tree / "tensorrt_llm" / "libs" / "libtensorrt_llm.so").unlink()
    contents = {}
    if with_manifest:
        contents = {
            f"tensorrt_llm/libs/{library}": "precompiled",
            f"tensorrt_llm/libs/{manifest}": json.dumps(
                {"models/example": {"library": library, "namespace": "vg_example"}}
            ),
        }
    for name, content in contents.items():
        (build_tree / name).write_text(content)

    _install(
        extract_from_precompiled,
        linux_package_data,
        build_tree,
        tmp_path,
        monkeypatch,
        source_kind,
        contents,
    )

    assert _snapshot(shared) == before
    libs = Path("tensorrt_llm/libs")
    assert libs.is_dir() and not libs.is_symlink()
    if with_manifest:
        _assert_installed(contents, source_kind)
    else:
        assert list(libs.iterdir()) == []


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
    """Wheel inputs stage NCCL-EP below 3rdparty for repackaging.

    The previous ``fmha_sm100`` and NCCL-EP trees are replaced, so their stale
    files are gone.
    """
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    monkeypatch.chdir(checkout)
    (checkout / "3rdparty" / "nccl_extensions").mkdir(parents=True)
    (checkout / "3rdparty" / "nccl_extensions" / "stale").write_text("stale")
    (checkout / "3rdparty" / "fmha_sm100").mkdir()
    (checkout / "3rdparty" / "fmha_sm100" / "stale.py").write_text("stale")
    wheel = tmp_path / "tensorrt_llm-0.0.0.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("fmha_sm100/__init__.py", "")
        archive.writestr("nccl/ep/__init__.py", "")
        archive.writestr("nccl/ep/lib/libnccl_ep.so", "ep")
        archive.writestr("nccl/_extensions/bindings/binding.so", "binding")

    _run(extract_from_precompiled, wheel, tmp_path, link=False)

    assert sorted(p.name for p in (checkout / "3rdparty" / "fmha_sm100").iterdir()) == [
        "__init__.py"
    ]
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
