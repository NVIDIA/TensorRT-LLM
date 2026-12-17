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
"""Unit tests for the BOLT OSS engine helpers (scripts/bolt).

Covers the pure logic most likely to regress silently:
- manifest.select_workloads: the manifest records the workloads ACTUALLY
  profiled (explicit list) rather than the full suite declaration.
- apply_bolt.profile_for: ELF-basename -> profile-file mapping (.yaml preferred,
  .fdata fallback, multi-dot names like the python bindings, empty/missing).
- apply_bolt.repack_wheel: member permission bits and compression survive the
  unzip/rezip round trip, which zipfile does NOT give us for free.
- apply_bolt._apply: a bolted tarball is repacked as gzip, with pigz or without.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.cpu_only

REPO_ROOT = Path(__file__).resolve().parents[3]
BOLT_DIR = REPO_ROOT / "scripts" / "bolt"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, BOLT_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with patch.object(sys, "path", sys.path.copy()):
        spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def manifest():
    return _load("manifest")


@pytest.fixture(scope="module")
def apply_bolt():
    return _load("apply_bolt")


# --------------------------- manifest.select_workloads ---------------------------
def test_select_workloads_explicit_overrides_suite(manifest, tmp_path):
    suite = tmp_path / "suite.yaml"
    suite.write_text("workloads:\n  - name: from_suite\n")
    # The explicit list (what actually ran) must win over the suite declaration.
    assert manifest.select_workloads("a,b,c", suite) == ["a", "b", "c"]


def test_select_workloads_strips_and_drops_empty(manifest):
    assert manifest.select_workloads(" a , ,b ,", None) == ["a", "b"]


def test_select_workloads_no_arg_no_suite(manifest):
    assert manifest.select_workloads(None, None) == []


def test_select_workloads_falls_back_to_enabled_suite_entries(manifest, tmp_path):
    pytest.importorskip("yaml")
    suite = tmp_path / "suite.yaml"
    suite.write_text("workloads:\n  - name: w_enabled\n  - name: w_disabled\n    enabled: false\n")
    assert manifest.select_workloads(None, suite) == ["w_enabled"]


# ------------------------------ apply_bolt.profile_for ---------------------------
def test_profile_for_prefers_yaml_over_fdata(apply_bolt, tmp_path):
    (tmp_path / "libtensorrt_llm.yaml").write_text("x")
    (tmp_path / "libtensorrt_llm.fdata").write_text("y")
    got = apply_bolt.profile_for("libtensorrt_llm.so", tmp_path)
    assert got is not None and got.name == "libtensorrt_llm.yaml"


def test_profile_for_falls_back_to_fdata(apply_bolt, tmp_path):
    (tmp_path / "libth_common.fdata").write_text("y")
    got = apply_bolt.profile_for("libth_common.so", tmp_path)
    assert got is not None and got.name == "libth_common.fdata"


def test_profile_for_strips_only_trailing_so(apply_bolt, tmp_path):
    # Python bindings carry dots in the stem; only the final `.so` is stripped.
    stem = "bindings.cpython-312-aarch64-linux-gnu"
    (tmp_path / f"{stem}.yaml").write_text("x")
    got = apply_bolt.profile_for(f"{stem}.so", tmp_path)
    assert got is not None and got.name == f"{stem}.yaml"


def test_profile_for_missing_returns_none(apply_bolt, tmp_path):
    assert apply_bolt.profile_for("no_such_lib.so", tmp_path) is None


def test_profile_for_ignores_empty_profile(apply_bolt, tmp_path):
    (tmp_path / "lib.yaml").write_text("")  # zero-size is treated as absent
    assert apply_bolt.profile_for("lib.so", tmp_path) is None


# --------------------------- apply_bolt.is_bolt_applicable -----------------------
def _compile_so(path: Path, emit_relocs: bool) -> bool:
    """Build a trivial .so, optionally BOLT-compatible. False if no toolchain."""
    if shutil.which("gcc") is None:
        return False
    src = path.with_suffix(".c")
    src.write_text("int f(void){ return 1; }\n")
    cmd = ["gcc", "-shared", "-fPIC", "-o", str(path), str(src)]
    if emit_relocs:
        cmd.insert(3, "-Wl,--emit-relocs")
    return subprocess.run(cmd, capture_output=True, timeout=60).returncode == 0


needs_toolchain = pytest.mark.skipif(
    shutil.which("gcc") is None or shutil.which("readelf") is None,
    reason="needs gcc and readelf to produce/inspect a real ELF",
)


@needs_toolchain
def test_is_bolt_applicable_requires_emit_relocs(apply_bolt, tmp_path):
    # The distinction the guard exists for: both are valid ELFs that llvm-bolt
    # will happily process, but only one carries the .rela.text it needs to do
    # so correctly. A build that silently loses ENABLE_BOLT_COMPATIBLE=ON looks
    # exactly like the first one.
    plain = tmp_path / "plain.so"
    assert _compile_so(plain, emit_relocs=False)
    assert apply_bolt.is_bolt_applicable(plain) is False

    compat = tmp_path / "compat.so"
    assert _compile_so(compat, emit_relocs=True)
    assert apply_bolt.is_bolt_applicable(compat) is True


def test_is_bolt_applicable_without_readelf_does_not_block(apply_bolt, tmp_path, monkeypatch):
    # No readelf means "cannot tell", and refusing to optimize on that would
    # turn a missing utility into a build failure.
    def _no_readelf(*_a, **_k):
        raise OSError("readelf not found")

    monkeypatch.setattr(apply_bolt.subprocess, "run", _no_readelf)
    probe = tmp_path / "anything.so"
    probe.write_bytes(b"\x7fELF")
    assert apply_bolt.is_bolt_applicable(probe) is True


# ------------------------------ apply_bolt.repack_wheel --------------------------
def _mode_of(zip_path: Path, member: str) -> int:
    with zipfile.ZipFile(zip_path) as zf:
        return zf.getinfo(member).external_attr >> 16


def _build_wheel(path: Path, members: dict) -> dict:
    """Write a zip whose members carry explicit unix modes; return their ZipInfos."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, (data, mode) in members.items():
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = (mode & 0xFFFF) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, data)
    with zipfile.ZipFile(path) as zf:
        return {i.filename: i for i in zf.infolist()}


def test_apply_discovers_manifest_beside_profiles(apply_bolt, tmp_path, monkeypatch):
    """Every promoted bundle ships manifest.json, so the drift check needs no flag."""
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    (profiles / "libfoo.yaml").write_text("---\n")
    manifest = profiles / "manifest.json"
    manifest.write_text("{}")

    seen = {}

    def fake_standalone(wheel, output, pdir, strip, dry_run, passed_manifest, strict):
        seen["manifest"] = passed_manifest
        return 0

    monkeypatch.setattr(apply_bolt, "bolt_standalone_wheel", fake_standalone)
    args = argparse.Namespace(
        profiles=profiles,
        wheel=tmp_path / "in.whl",
        output=tmp_path / "out.whl",
        strip=False,
        dry_run=False,
        manifest=None,
        strict=False,
    )
    assert apply_bolt._apply(args, tmp_path) == 0
    assert seen["manifest"] == manifest


def test_repack_wheel_preserves_member_modes(apply_bolt, tmp_path):
    src = tmp_path / "src.whl"
    infos = _build_wheel(
        src,
        {
            "pkg/runner.sh": ("#!/bin/sh\n", 0o755),
            "pkg/lib.so": ("\x7fELF-ish", 0o644),
        },
    )
    # Mimic process_wheel: extract (which drops modes), mutate, then repack.
    work = tmp_path / "work"
    with zipfile.ZipFile(src) as zf:
        zf.extractall(work)
    (work / "pkg" / "lib.so").write_text("bolted payload")

    out = tmp_path / "out.whl"
    apply_bolt.repack_wheel(work, out, infos)

    # The executable keeps its exec bit; the untouched member keeps its mode.
    assert _mode_of(out, "pkg/runner.sh") & stat.S_IXUSR
    assert stat.S_IMODE(_mode_of(out, "pkg/runner.sh")) == 0o755
    assert stat.S_IMODE(_mode_of(out, "pkg/lib.so")) == 0o644
    with zipfile.ZipFile(out) as zf:
        assert zf.read("pkg/lib.so") == b"bolted payload"


def test_repack_wheel_regression_plain_write_loses_exec_bit(apply_bolt, tmp_path):
    """Guards the reason repack_wheel exists: zf.write() would drop the mode."""
    src = tmp_path / "src.whl"
    _build_wheel(src, {"pkg/runner.sh": ("#!/bin/sh\n", 0o755)})
    work = tmp_path / "work"
    with zipfile.ZipFile(src) as zf:
        zf.extractall(work)
    naive = tmp_path / "naive.whl"
    with zipfile.ZipFile(naive, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(work / "pkg" / "runner.sh", "pkg/runner.sh")
    assert not _mode_of(naive, "pkg/runner.sh") & stat.S_IXUSR


def test_repack_wheel_preserves_member_compression(apply_bolt: ModuleType, tmp_path: Path) -> None:
    """A wheel built without compression is not deflated by the repack."""
    src = tmp_path / "src.whl"
    with zipfile.ZipFile(src, "w") as zf:
        for name, compress_type in (
            ("pkg/lib.so", zipfile.ZIP_STORED),
            ("pkg/meta.txt", zipfile.ZIP_DEFLATED),
        ):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o644 << 16
            info.compress_type = compress_type
            zf.writestr(info, "x" * 4096)
    with zipfile.ZipFile(src) as zf:
        infos = {i.filename: i for i in zf.infolist()}
        zf.extractall(tmp_path / "work")
    (tmp_path / "work" / "pkg" / "lib.so").write_text("bolted payload")

    out = tmp_path / "out.whl"
    apply_bolt.repack_wheel(tmp_path / "work", out, infos)
    with zipfile.ZipFile(out) as zf:
        assert zf.getinfo("pkg/lib.so").compress_type == zipfile.ZIP_STORED
        assert zf.getinfo("pkg/meta.txt").compress_type == zipfile.ZIP_DEFLATED
        assert zf.read("pkg/lib.so") == b"bolted payload"


def test_repack_wheel_falls_back_for_new_members(apply_bolt, tmp_path):
    src = tmp_path / "src.whl"
    infos = _build_wheel(src, {"pkg/lib.so": ("x", 0o644)})
    work = tmp_path / "work"
    with zipfile.ZipFile(src) as zf:
        zf.extractall(work)
    # A member created after extraction has no original ZipInfo to honor.
    (work / "pkg" / "GENERATED").write_text("new")
    out = tmp_path / "out.whl"
    apply_bolt.repack_wheel(work, out, infos)
    with zipfile.ZipFile(out) as zf:
        assert sorted(zf.namelist()) == ["pkg/GENERATED", "pkg/lib.so"]


# ----------------------------- apply_bolt._apply (tarball) -----------------------
@pytest.mark.parametrize("pigz", [True, False], ids=["pigz", "no-pigz"])
def test_apply_repacks_tarball_as_gzip(
    apply_bolt: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pigz: bool
) -> None:
    """The bolted tarball is a gzip tarball of the same tree, whichever program compressed it."""
    if pigz and shutil.which("pigz") is None:
        pytest.skip("pigz is not installed")
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    (profiles / "libfoo.yaml").write_text("---\n")
    tree = tmp_path / "src" / "TensorRT-LLM"
    (tree / "lib").mkdir(parents=True)
    (tree / "lib" / "libfoo.so").write_bytes(b"\x7fELF payload")
    (tree / "README").write_text("unchanged\n")
    tarball = tmp_path / "in.tar.gz"
    subprocess.run(
        ["tar", "-C", str(tree.parent), "-czf", str(tarball), tree.name], check=True, timeout=60
    )

    bolted = []

    def fake_bolt_elf(elf: Path, *_args: object) -> None:
        bolted.append(elf.name)
        elf.write_bytes(b"\x7fELF bolted")

    monkeypatch.setattr(apply_bolt, "is_bolt_applicable", lambda _path: True)
    monkeypatch.setattr(apply_bolt, "bolt_elf", fake_bolt_elf)
    real_which = shutil.which
    monkeypatch.setattr(
        apply_bolt.shutil,
        "which",
        lambda name, *a, **k: None if name == "pigz" and not pigz else real_which(name, *a, **k),
    )
    commands = []
    real_run = apply_bolt.run

    def recording_run(cmd: list[str]) -> tuple[int, str]:
        commands.append(cmd)
        return real_run(cmd)

    monkeypatch.setattr(apply_bolt, "run", recording_run)

    out = tmp_path / "out.tar.gz"
    args = argparse.Namespace(
        profiles=profiles,
        wheel=None,
        tarball=tarball,
        output=out,
        strip=False,
        dry_run=False,
        manifest=None,
        strict=False,
    )
    assert apply_bolt._apply(args, tmp_path / "work") == 0

    assert bolted == ["libfoo.so"]
    repack = next(cmd for cmd in commands if str(out) in cmd)
    assert any("pigz" in arg for arg in repack) == pigz
    assert out.read_bytes()[:2] == b"\x1f\x8b"
    with tarfile.open(out, "r:gz") as tf:
        assert sorted(m.name for m in tf.getmembers() if m.isfile()) == [
            "TensorRT-LLM/README",
            "TensorRT-LLM/lib/libfoo.so",
        ]
        assert tf.extractfile("TensorRT-LLM/README").read() == b"unchanged\n"
        assert tf.extractfile("TensorRT-LLM/lib/libfoo.so").read() == b"\x7fELF bolted"


def _tar_apply_args(
    tmp_path: Path,
    wheel_count: int = 1,
    loose: bool = False,
    dry_run: bool = False,
    version_prefix: str = "1.4.0rc",
) -> argparse.Namespace:
    profiles = tmp_path / "profiles"
    profiles.mkdir(parents=True)
    (profiles / "libfoo.yaml").write_text("profile")
    (profiles / "libloose.yaml").write_text("profile")
    tree = tmp_path / "source" / "TensorRT-LLM"
    tree.mkdir(parents=True)
    first_wheel_name = f"tensorrt_llm-{version_prefix}1-cp312-cp312-manylinux_2_39_aarch64.whl"
    for index in range(wheel_count):
        version = f"{version_prefix}{index + 1}"
        wheel = tree / f"tensorrt_llm-{version}-cp312-cp312-manylinux_2_39_aarch64.whl"
        _build_wheel(
            wheel,
            {
                "tensorrt_llm/libs/libfoo.so": (b"\x7fELF original", 0o644),
                f"tensorrt_llm-{version}.dist-info/RECORD": (
                    "tensorrt_llm/libs/libfoo.so,,\n",
                    0o644,
                ),
            },
        )
    if loose:
        (tree / "libloose.so").write_bytes(b"\x7fELF loose")
    input_tar = tmp_path / "input.tar.gz"
    with tarfile.open(input_tar, "w:gz") as archive:
        archive.add(tree, arcname=tree.name)
    return argparse.Namespace(
        profiles=profiles,
        wheel=None,
        tarball=input_tar,
        output=tmp_path / "output.tar.gz",
        output_wheel=tmp_path / "published-wheel" / first_wheel_name,
        strip=False,
        dry_run=dry_run,
        manifest=None,
        strict=False,
    )


def _fake_bolt(elf: Path, _profile: Path, _flags: list[str], _strip: bool, dry_run: bool) -> None:
    if not dry_run:
        elf.write_bytes(elf.read_bytes() + b" optimized")


def test_tar_exports_the_already_processed_wheel(
    apply_bolt: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _tar_apply_args(tmp_path / "run1", version_prefix="1.4.0rc")
    second = _tar_apply_args(tmp_path / "run2", version_prefix="1.5.0rc")
    original_tar = first.tarball.read_bytes()
    real_which = shutil.which
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: "/usr/bin/llvm-bolt" if name == "llvm-bolt" else real_which(name),
    )
    monkeypatch.setattr(apply_bolt, "is_bolt_applicable", lambda _path: True)
    monkeypatch.setattr(apply_bolt, "bolt_elf", _fake_bolt)
    original_process = apply_bolt.process_wheel
    processed = []

    def process_once(
        wheel: Path, profiles: Path, flags: list[str], strip: bool, dry_run: bool
    ) -> int:
        processed.append(wheel.name)
        return original_process(wheel, profiles, flags, strip, dry_run)

    monkeypatch.setattr(apply_bolt, "process_wheel", process_once)
    reused_workdir = tmp_path / "work"
    for args in (first, second):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "apply_bolt.py",
                "--tarball",
                str(args.tarball),
                "--profiles",
                str(args.profiles),
                "--output",
                str(args.output),
                "--output-wheel",
                str(args.output_wheel),
                "--workdir",
                str(reused_workdir),
            ],
        )
        assert apply_bolt.main() == 0
    assert processed == [first.output_wheel.name, second.output_wheel.name]
    assert first.tarball.read_bytes() == original_tar
    assert list(reused_workdir.glob("extract-*")) == []
    for args in (first, second):
        with tarfile.open(args.output) as archive:
            wheel_members = [m.name for m in archive.getmembers() if m.name.endswith(".whl")]
            assert wheel_members == [f"TensorRT-LLM/{args.output_wheel.name}"]
            member = archive.extractfile(wheel_members[0])
            assert member is not None
            assert member.read() == args.output_wheel.read_bytes()
        with zipfile.ZipFile(args.output_wheel) as archive:
            assert archive.read("tensorrt_llm/libs/libfoo.so") == b"\x7fELF original optimized"


def test_tar_export_requires_the_wheel_itself_to_be_bolted(
    apply_bolt: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = _tar_apply_args(tmp_path, loose=True)
    (args.profiles / "libfoo.yaml").unlink()
    monkeypatch.setattr(apply_bolt, "is_bolt_applicable", lambda _path: True)
    monkeypatch.setattr(apply_bolt, "bolt_elf", _fake_bolt)
    args.output_wheel.parent.mkdir()
    args.output_wheel.write_bytes(b"stale output")
    assert apply_bolt._apply(args, tmp_path / "work") == 2
    assert not args.output_wheel.exists()
    assert not args.output.exists()


def test_tar_export_isolates_profile_bundles_across_reused_workdir(
    apply_bolt: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _tar_apply_args(tmp_path / "run1", loose=True)
    second = _tar_apply_args(tmp_path / "run2", loose=True)
    (second.profiles / "libfoo.yaml").unlink()
    bundles = []
    for index, args in enumerate((first, second), start=1):
        bundle = tmp_path / f"bundle{index}.tar.gz"
        with tarfile.open(bundle, "w:gz") as archive:
            archive.add(args.profiles, arcname="profiles")
        bundles.append(bundle)
    real_which = shutil.which
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: "/usr/bin/llvm-bolt" if name == "llvm-bolt" else real_which(name),
    )
    monkeypatch.setattr(apply_bolt, "is_bolt_applicable", lambda _path: True)
    monkeypatch.setattr(apply_bolt, "bolt_elf", _fake_bolt)
    reused_workdir = tmp_path / "work"
    for args, bundle, expected_rc in (
        (first, bundles[0], 0),
        (second, bundles[1], 2),
    ):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "apply_bolt.py",
                "--tarball",
                str(args.tarball),
                "--profiles",
                str(bundle),
                "--output",
                str(args.output),
                "--output-wheel",
                str(args.output_wheel),
                "--workdir",
                str(reused_workdir),
            ],
        )
        assert apply_bolt.main() == expected_rc
    assert first.output_wheel.is_file()
    assert not second.output_wheel.exists()
    assert not second.output.exists()
    assert list(reused_workdir.glob("profiles-*")) == []
    assert list(reused_workdir.glob("extract-*")) == []


@pytest.mark.parametrize("wheel_count", [0, 2])
def test_tar_export_requires_one_release_wheel(
    apply_bolt: ModuleType, tmp_path: Path, wheel_count: int
) -> None:
    args = _tar_apply_args(tmp_path, wheel_count=wheel_count, loose=True)
    assert apply_bolt._apply(args, tmp_path / "work") == 2
    assert not args.output_wheel.exists()


def test_tar_export_preserves_the_release_filename(apply_bolt: ModuleType, tmp_path: Path) -> None:
    args = _tar_apply_args(tmp_path)
    args.output_wheel = args.output_wheel.with_name("retagged.whl")
    args.output_wheel.parent.mkdir(parents=True, exist_ok=True)
    args.output_wheel.write_bytes(b"existing wheel")
    assert apply_bolt._apply(args, tmp_path / "work") == 2
    assert args.output_wheel.read_bytes() == b"existing wheel"


def test_tar_dry_run_does_not_export(
    apply_bolt: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = _tar_apply_args(tmp_path, dry_run=True)
    monkeypatch.setattr(apply_bolt, "is_bolt_applicable", lambda _path: True)
    monkeypatch.setattr(apply_bolt, "bolt_elf", _fake_bolt)
    assert apply_bolt._apply(args, tmp_path / "work") == 0
    assert not args.output_wheel.exists()
    assert not args.output.exists()


def test_tar_repack_failure_does_not_leave_an_export(
    apply_bolt: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = _tar_apply_args(tmp_path)
    monkeypatch.setattr(apply_bolt, "is_bolt_applicable", lambda _path: True)
    monkeypatch.setattr(apply_bolt, "bolt_elf", _fake_bolt)
    original_run = apply_bolt.run

    def fail_repack(command: list[str]) -> tuple[int, str]:
        if "-cf" in command:
            return 1, "repack failed"
        return original_run(command)

    monkeypatch.setattr(apply_bolt, "run", fail_repack)
    assert apply_bolt._apply(args, tmp_path / "work") == 2
    assert not args.output_wheel.exists()


def test_standalone_mode_rejects_output_wheel_option(
    apply_bolt: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "apply_bolt.py",
            "--wheel",
            str(tmp_path / "input.whl"),
            "--profiles",
            str(tmp_path),
            "--output",
            str(tmp_path / "output.whl"),
            "--output-wheel",
            str(tmp_path / "extra.whl"),
        ],
    )
    with pytest.raises(SystemExit) as failure:
        apply_bolt.main()
    assert failure.value.code == 2


@pytest.mark.parametrize("export_wheel", [False, True])
def test_apply_latest_optional_wheel_argument(tmp_path: Path, export_wheel: bool) -> None:
    toolkit = tmp_path / "bolt"
    internal = toolkit / "internal"
    internal.mkdir(parents=True)
    script = internal / "apply_latest.sh"
    shutil.copy2(BOLT_DIR / "internal" / "apply_latest.sh", script)
    (internal / "stage_llvm_bolt.sh").write_text(":\n")
    (internal / "artifactory.sh").write_text("exit 0\n")
    captured = tmp_path / "arguments.txt"
    (toolkit / "apply_bolt.py").write_text(
        "import sys\nfrom pathlib import Path\n"
        f"Path({str(captured)!r}).write_text('\\n'.join(sys.argv[1:]))\n"
    )
    input_tar = tmp_path / "input.tar.gz"
    input_tar.touch()
    command = ["bash", str(script), "main", "aarch64-linux-gnu", str(input_tar), "out.tar.gz"]
    if export_wheel:
        command.append("published wheels/original.whl")
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"ARTIFACTORY_NETRC", "ARTIFACTORY_NETRC_REMOVE_AFTER_READ"}
    }
    result = subprocess.run(command, capture_output=True, text=True, timeout=10, env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    arguments = captured.read_text().splitlines()
    assert arguments[:2] == ["--tarball", str(input_tar)]
    if export_wheel:
        index = arguments.index("--output-wheel")
        assert arguments[index + 1] == "published wheels/original.whl"
    else:
        assert "--output-wheel" not in arguments


# --------------------------- check_a53_veneers.find_veneers ----------------------
# GNU ld's erratum-843419 workaround leaves a branch out to a stub that performs
# a displaced load and branches straight back. BOLT mistakes that for a tail call
# and clobbers x16 at the return site, so these have to be refused before BOLT
# runs rather than detected afterwards.
EM_AARCH64 = 183
EM_X86_64 = 62


@pytest.fixture(scope="module")
def a53():
    spec = importlib.util.spec_from_file_location(
        "check_a53_veneers", BOLT_DIR / "internal" / "check_a53_veneers.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _b(src: int, dst: int) -> int:
    """Encode an unconditional AArch64 `b` from src to dst."""
    return 0x14000000 | (((dst - src) >> 2) & 0x03FFFFFF)


def _elf(path: Path, words: list[int], base: int = 0x1000, machine: int = EM_AARCH64) -> Path:
    """Minimal ELF64 carrying `words` in a single executable section."""
    import struct

    code = b"".join(struct.pack("<I", w) for w in words)
    code_off = 64
    shoff = code_off + len(code)

    hdr = bytearray(64)
    hdr[0:16] = b"\x7fELF\x02\x01\x01\x00" + bytes(8)
    struct.pack_into("<HHI", hdr, 16, 3, machine, 1)  # type, machine, ver
    struct.pack_into("<Q", hdr, 40, shoff)  # e_shoff
    struct.pack_into("<HHHHHH", hdr, 52, 64, 0, 0, 64, 2, 0)

    null_sh = bytes(64)
    text_sh = bytearray(64)
    # name, type=PROGBITS, flags=ALLOC|EXECINSTR, addr, offset, size
    struct.pack_into("<IIQQQQ", text_sh, 0, 0, 1, 0x2 | 0x4, base, code_off, len(code))

    path.write_bytes(bytes(hdr) + code + null_sh + bytes(text_sh))
    return path


def test_find_veneers_detects_erratum_round_trip(a53, tmp_path):
    base = 0x1000
    # b 0x1000 -> 0x1010; 0x1010 does the load; 0x1014 branches back to 0x1004.
    words = [_b(base, base + 0x10)] + [0xD503201F] * 3 + [0xF9400001, _b(base + 0x14, base + 4)]
    elf = _elf(tmp_path / "veneer.so", words, base)
    assert a53.find_veneers(str(elf)) == [(base, base + 0x10)]


def test_find_veneers_ignores_branch_that_does_not_return(a53, tmp_path):
    base = 0x1000
    words = [_b(base, base + 0x10)] + [0xD503201F] * 5
    elf = _elf(tmp_path / "plain.so", words, base)
    assert a53.find_veneers(str(elf)) == []


def test_find_veneers_ignores_loop_latch(a53, tmp_path):
    """A one-instruction latch branching back into its body is the same shape.

    `S: b T` / `T+4: b S+4` on its own matches ordinary compiler output. Only a
    real veneer holds the displaced load or store at T, and after
    -mno-fix-cortex-a53-843419 a false positive is the only way this can fire.
    """
    base = 0x1000
    words = [_b(base, base + 0x10)] + [0xD503201F] * 3
    words += [_b(base + 0x10, base + 0x20), _b(base + 0x14, base + 4)]
    elf = _elf(tmp_path / "latch.so", words, base)
    assert a53.find_veneers(str(elf)) == []


def test_find_veneers_ignores_non_aarch64(a53, tmp_path):
    base = 0x1000
    words = [_b(base, base + 0x10)] + [0xD503201F] * 3 + [0xF9400001, _b(base + 0x14, base + 4)]
    elf = _elf(tmp_path / "x86.so", words, base, machine=EM_X86_64)
    assert a53.find_veneers(str(elf)) == []


def test_find_veneers_ignores_non_elf(a53, tmp_path):
    junk = tmp_path / "notelf.so"
    junk.write_bytes(b"this is not an ELF file")
    assert a53.find_veneers(str(junk)) == []


def test_bolt_elf_refuses_binary_with_a53_veneers(apply_bolt, tmp_path, monkeypatch):
    """BOLT must never see these: it miscompiles them and still exits 0."""
    base = 0x1000
    words = [_b(base, base + 0x10)] + [0xD503201F] * 3 + [0xF9400001, _b(base + 0x14, base + 4)]
    elf = _elf(tmp_path / "libwith.so", words, base)
    profile = tmp_path / "libwith.yaml"
    profile.write_text("---\n")

    calls = []
    monkeypatch.setattr(apply_bolt, "run", lambda cmd: calls.append(cmd) or (0, ""))

    with pytest.raises(apply_bolt.BoltApplyError, match="cortex-a53-843419"):
        apply_bolt.bolt_elf(elf, profile, [], strip=False, dry_run=False)
    assert calls == [], "llvm-bolt must not run on a binary with these veneers"


def test_is_bolt_applicable_treats_readelf_failure_as_no_verdict(apply_bolt, tmp_path, monkeypatch):
    """A readelf that runs and fails says nothing about ENABLE_BOLT_COMPATIBLE."""

    def _failing(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="readelf: Error: bad")

    monkeypatch.setattr(apply_bolt.subprocess, "run", _failing)
    probe = tmp_path / "lib.so"
    probe.write_bytes(b"\x7fELF")
    assert apply_bolt.is_bolt_applicable(probe) is True


def test_find_veneers_tolerates_truncated_elf_header(a53, tmp_path):
    """apply_bolt.is_elf only reads 4 bytes, so this reaches find_veneers."""
    full = b"\x7fELF\x02\x01\x01\x00"
    for size in range(4, 64):
        stub = tmp_path / f"trunc{size}.so"
        stub.write_bytes(full.ljust(size, b"\x00")[:size])
        assert a53.find_veneers(str(stub)) == []


def test_bolt_elf_does_not_crash_on_truncated_elf(apply_bolt, tmp_path, monkeypatch):
    elf = tmp_path / "libtrunc.so"
    elf.write_bytes(b"\x7fELF")
    profile = tmp_path / "libtrunc.yaml"
    profile.write_text("---\n")

    def fake_llvm_bolt(cmd):
        # Stand in for the real tool by producing the -o file, so the chmod and
        # os.replace that follow run for real instead of being patched out.
        Path(cmd[cmd.index("-o") + 1]).write_bytes(b"\x7fELF")
        return 0, ""

    monkeypatch.setattr(apply_bolt, "run", fake_llvm_bolt)
    # No veneers to find, so this must reach llvm-bolt rather than raise.
    apply_bolt.bolt_elf(elf, profile, [], strip=False, dry_run=False)
    assert elf.read_bytes() == b"\x7fELF"
