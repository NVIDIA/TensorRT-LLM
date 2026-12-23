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
import os
import platform
import re
import stat
import subprocess
import sys
from pathlib import Path

from setuptools import find_namespace_packages, find_packages, setup
from setuptools.command.build_py import build_py
from setuptools.command.install_lib import install_lib
from setuptools.dist import Distribution


def parse_requirements(filename: os.PathLike):
    with open(filename) as f:
        requirements = f.read().splitlines()

        def extract_url(line):
            return next(filter(lambda x: x[0] != '-', line.split()))

        extra_URLs = []
        deps = []
        for line in requirements:
            if line.startswith("#") or line.startswith("-r") or line.startswith(
                    "-c"):
                continue

            # handle -i and --extra-index-url options
            if "-i " in line or "--extra-index-url" in line:
                extra_URLs.append(extract_url(line))
            else:
                deps.append(line)
    return deps, extra_URLs


_ENGINE_V1_PROTO_NAMES: tuple[str, ...] = (
    "capabilities",
    "common",
    "control",
    "disagg",
    "output",
    "request",
    "session",
    "stats",
)


def sanity_check():
    tensorrt_llm_path = Path(__file__).resolve().parent / "tensorrt_llm"
    for config_kind in ("config", "disagg-config", "visual-gen-config"):
        schema = tensorrt_llm_path / "schemas" / f"trtllm-serve-{config_kind}.schema.json"
        if not schema.is_file():
            raise ImportError(
                f"Missing configuration schema: {schema}. Restore the checked-in "
                "schema files, or regenerate them with "
                "python3 scripts/generate_trtllm_serve_schemas.py "
                "using a matching TensorRT-LLM build before packaging.")
    if not (tensorrt_llm_path / "bindings").exists():
        raise ImportError(
            'The `bindings` module does not exist. Please check the package integrity. '
            'If you are attempting to use the pip development mode (editable installation), '
            'please execute `scripts/build_wheel.py` first, and then run `pip install -e .`.'
        )
    if not (Path(__file__).resolve().parent / "3rdparty" /
            "fmha_sm100").is_dir():
        raise ImportError(
            'The `fmha_sm100` package is missing. Please execute '
            '`scripts/build_wheel.py` first (CMake FetchContent stages it under '
            '3rdparty/fmha_sm100), or use TRTLLM_USE_PRECOMPILED to extract it '
            'from a published wheel.')
    if not (tensorrt_llm_path / "grpc" / "openengine" / "_generated" /
            "openengine_pb2.py").is_file():
        raise ImportError(
            'The checked-in private OpenEngine bindings are missing. Please check the package integrity.'
        )
    engine_v1_gen = (tensorrt_llm_path / "contracts" / "engine" / "v1" /
                     "_generated")
    missing_engine_v1 = [
        name for name in (
            "__init__.py",
            *(f"{proto}_pb2.py" for proto in _ENGINE_V1_PROTO_NAMES),
        ) if not (engine_v1_gen / name).is_file()
    ]
    if missing_engine_v1:
        raise ImportError(
            'Generated trtllm.engine.v1 protobuf bindings are missing '
            f'under {engine_v1_gen} ({", ".join(missing_engine_v1)}). '
            'Run `scripts/build_wheel.py` or '
            '`python3 scripts/generate_contract_protos.py` before packaging.')


def get_version():
    version_file = Path(
        __file__).resolve().parent / "tensorrt_llm" / "version.py"
    version = None
    with open(version_file) as f:
        for line in f:
            if not line.startswith("__version__"):
                continue
            version = line.split('"')[1]

    if version is None:
        raise RuntimeError(f"Could not set version from {version_file}")

    # For develop / editable installs (`pip install -e .` or
    # `python setup.py develop`), append the git commit hash as a PEP 440
    # local version segment so the installed package is identifiable,
    # e.g. "1.3.0rc21+58d8964d13".
    is_develop = any(arg in sys.argv for arg in ("develop", "editable_wheel"))
    if is_develop:
        try:
            commit = subprocess.check_output(
                ["git", "rev-parse", "--short=10", "HEAD"],
                cwd=Path(__file__).resolve().parent,
                stderr=subprocess.DEVNULL).decode().strip()
        except (subprocess.CalledProcessError, FileNotFoundError, OSError):
            commit = ""
        commit = re.sub(r"[^A-Za-z0-9.]", "", commit)
        if commit:
            version = f"{version}+{commit}"

    return version


def get_project_urls() -> dict[str, str]:
    source_commit = os.getenv("TRTLLM_BUILD_SOURCE_COMMIT")
    if not source_commit:
        return {}

    return {
        "Source Commit":
        f"https://github.com/NVIDIA/TensorRT-LLM/commit/{source_commit}",
    }


def get_license():
    """Get license files for the wheel package.

    Prefers auto-generated ATTRIBUTIONS.md (copied to project root by build_wheel.py)
    when available, falling back to hard-coded platform-specific attribution files.
    """
    import sysconfig

    # Check for auto-generated attributions (copied to project root by build_wheel.py)
    auto_generated_attributions = Path("ATTRIBUTIONS.md")
    if auto_generated_attributions.exists():
        return ["LICENSE", "ATTRIBUTIONS.md"]

    # Fall back to hard-coded platform-specific attribution files
    platform_tag = sysconfig.get_platform()
    if "x86_64" in platform_tag:
        return ["LICENSE", "ATTRIBUTIONS-CPP-x86_64.md"]
    elif "arm64" in platform_tag or "aarch64" in platform_tag:
        return ["LICENSE", "ATTRIBUTIONS-CPP-aarch64.md"]
    else:
        raise RuntimeError(f"Unrecognized CPU architecture: {platform_tag}")


class BinaryDistribution(Distribution):
    """Distribution which always forces a binary package with platform name"""

    def has_ext_modules(self):
        return True


on_windows = platform.system() == "Windows"
required_deps, extra_URLs = parse_requirements(
    Path("requirements-windows.txt" if on_windows else "requirements.txt"))
devel_deps, _ = parse_requirements(
    Path("requirements-dev-windows.txt"
         if on_windows else "requirements-dev.txt"))
mx_deps = ["modelexpress>=0.5.1,<0.6.0"]
# The model-streamer extra reuses the runai-model-streamer line of
# requirements-dev.txt, so the version range is written in one place.
model_streamer_deps = [
    requirement for requirement in devel_deps
    if requirement.startswith("runai-model-streamer")
]
# OpenEngine's private schema bindings ship in this wheel and use the base
# grpcio dependency; its empty extra remains an install-compatible feature
# marker. SMG still consumes its external generated package.
grpc_smg_deps, _ = parse_requirements(Path("requirements-grpc-smg.txt"))
constraints_file = Path("constraints.txt")
if constraints_file.exists():
    constraints, _ = parse_requirements(constraints_file)
    required_deps.extend(constraints)

if on_windows:
    package_data = [
        'libs/th_common.dll', 'libs/tensorrt_llm.dll', 'bindings.*.pyd',
        '_postproc.*.pyd', "include/**/*", 'libs/libth_visual_gen_*.dll'
    ]
else:
    package_data = [
        'libs/libtensorrt_llm.so',
        'libs/libth_common.so',
        'libs/libth_modeling_v2_*.so',
        'libs/libth_visual_gen_*.so',
        'libs/libtensorrt_llm_ucx_wrapper.so',
        'libs/libdecoder_attention_0.so',
        'libs/libtensorrt_llm_nixl_wrapper.so',
        'libs/nixl/**/*',
        'tensorrt_llm_transfer_agent_binding*.so',
        'tensorrt_llm_transfer_agent_binding.pyi',
        'libs/libtensorrt_llm_mooncake_wrapper.so',
        'libs/ucx/**/*',
        'libs/libpg_utils.so',
        'libs/libdecoder_attention_1.so',
        'libs/nvshmem/License.txt',
        'libs/nvshmem/nvshmem_bootstrap_uid.so.3',
        'libs/nvshmem/nvshmem_transport_ibgda.so.103',
        'bindings.*.so',
        '_postproc.*.so',
        'deep_ep/LICENSE',
        'deep_ep/*.py',
        'deep_ep_cpp_tllm.*.so',
        "include/**/*",
        'deep_gemm/LICENSE',
        'deep_gemm/include/**/*',
        'deep_gemm/*.py',
        'deep_gemm_cpp_tllm.*.so',
        'flash_mla/LICENSE',
        'flash_mla/*.py',
        'flash_mla_cpp_tllm.*.so',
    ]

package_data += [
    'libs/visual_gen_native.json',
    'bindings/*.pyi',
    'bindings/**/*.pyi',
    'evaluate/lm_eval_tasks/**/*',
    'schemas/*.json',
    'usage/schemas/*.json',
    '_torch/modeling_v2/models/minimax_m3/m31_tuning/**/*.json',
    # Compiled at run time by the Qwen3.6-27B FP8 SM120 TP4 host mailbox allreduce.
    '_torch/modeling_v2/models/qwen3_5/qwen3_5_27b_fp8__sm_120__tp4/csrc/*.h',
    '_torch/modeling_v2/models/qwen3_5/qwen3_5_27b_fp8__sm_120__tp4/csrc/*.cu',
    'grpc/openengine/_generated/*.pyi',
    'grpc/openengine/proto/manifest.json',
    'grpc/openengine/proto/openengine/v1/*.proto',
    'grpc/openengine/proto/trtllm/openengine/v1/*.proto',
    'contracts/engine/v1/_generated/*.py',
    'contracts/engine/v1/_generated/*.pyi',
    'contracts/engine/v1/_generated/.contracts-generated',
    'contracts/engine/v1/manifest.json',
]

# MSA packages staged under 3rdparty/ by scripts/build_wheel.py from the msa_vllm
# FetchContent tree (the MiniMax-M3.1 Q8KV8 index scorer and BF16X sparse
# prefill) and the msa_v1 one (the MiniMax-M3.1 Q8KV4 sparse decode attention
# and decode indexer). Optional in precompiled installs: a wheel built before
# them lacks them, and the MiniMax-M3.1 paths that use them then report them
# unavailable. extract_from_precompiled lists the same names locally.
MSA_PACKAGES = {
    "fmha_sm100_q8kv8": ['*.py', 'src/**/*', 'LICENSE', 'NOTICE'],
    "fmha_sm100_prefill_bf16x":
    ['*.py', 'csrc/**/*', 'LICENSE', 'NOTICE', 'README.md'],
    "msa_v1_q8kv4":
    ['*.py', 'attention/**/*', 'indexer/**/*', 'LICENSE', 'NOTICE'],
}


def download_precompiled(workspace: str, version: str) -> str:
    import glob
    import subprocess

    from setuptools.errors import SetupError

    cmd = [
        "python3", "-m", "pip", "download", f"tensorrt_llm=={version}",
        f"--dest={workspace}", "--no-deps",
        "--extra-index-url=https://pypi.nvidia.com"
    ]
    try:
        subprocess.check_call(cmd)
        wheel_path = glob.glob(f"{workspace}/tensorrt_llm-*.whl")[0]
    except Exception as e:
        raise SetupError(
            "Failed to download the automatically resolved wheel, please try specifying TRTLLM_USE_PRECOMPILED with a link or local path to a valid wheel."
        ) from e
    else:
        return wheel_path


def is_visual_gen_native_artifact(name: str) -> bool:
    return name == "visual_gen_native.json" or (
        name.startswith("libth_visual_gen_") and name.endswith((".so", ".dll")))


def stage_visual_gen_native_libs(src, dst: Path, *, link: bool = False) -> None:
    """Stage the native manifest and its libraries from a directory or a zipfile.Path."""
    import json
    import shutil
    import tempfile

    manifest = src / "visual_gen_native.json"
    names = []
    if manifest.is_file():
        libraries = {
            entry["library"]
            for entry in json.loads(manifest.read_text()).values()
        }
        for name in sorted(libraries):
            if not re.fullmatch(r"libth_visual_gen_[A-Za-z0-9_]+\.(?:so|dll)",
                                name):
                raise ValueError(
                    f"Invalid VisualGen library name {name!r} in {manifest}")
            if not (src / name).is_file():
                raise FileNotFoundError(
                    f"Missing VisualGen library {src / name} listed in {manifest}"
                )
            names.append(name)
        names.append(manifest.name)

    if names:
        dst.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dst) as tmp:
            for name in names:
                target = Path(tmp) / name
                if link:
                    target.symlink_to((src / name).absolute())
                elif isinstance(src, Path):
                    shutil.copy2(src / name, target)
                else:
                    with (src /
                          name).open("rb") as inp, target.open("wb") as out:
                        shutil.copyfileobj(inp, out)
            for name in names:
                os.replace(Path(tmp) / name, dst / name)
    if dst.is_dir():
        for old in dst.iterdir():
            if is_visual_gen_native_artifact(
                    old.name) and old.name not in names:
                old.unlink()


class BuildPy(build_py):

    def run(self):
        super().run()
        if not self.dry_run and not self.editable_mode:
            # Incremental builds keep build_lib output of MSA packages an earlier build staged; drop the ones
            # this source tree no longer provides, so the wheel does not carry them.
            import shutil
            for msa_package in MSA_PACKAGES:
                if not Path("3rdparty", msa_package).is_dir():
                    shutil.rmtree(Path(self.build_lib) / msa_package,
                                  ignore_errors=True)
            # Incremental setuptools builds retain package data from earlier native configurations.
            source = Path(self.get_package_dir("tensorrt_llm")) / "libs"
            stage_visual_gen_native_libs(
                source,
                Path(self.build_lib) / "tensorrt_llm/libs")


# Read once for hard_link(), since setup() runs the build in this process.
# os.umask() is the only way to read the umask, and it also sets a new one, so
# we set the old one back.
UMASK = os.umask(0)
os.umask(UMASK)
# Windows has no os.geteuid(), and Windows builds do not use hard_link().
EUID = None if on_windows else os.geteuid()


def hard_link(src: str, dst: str, preserve_mode: bool = True) -> bool:
    """Make ``dst`` a hard link to ``src`` unless ``dst`` requires a new mode.

    If a file is already at ``dst``, it will be removed first. Windows builds
    do not use it (see ``cmdclass`` in ``setup()``).

    Args:
        preserve_mode: set it to True to try hard linking ``dst`` which displays
            the same mode as ``src``. ``src`` is then linked only when it is
            owner-writable and we own it or are root that may chmod it. Set it
            to False when the caller wants ``dst`` to have the mode of a new
            file. In this case, if ``src`` does not match this mode, the
            function will return False and not create a hard link.

    Returns:
        True if hard link is created successfully on ``dst``.
    """
    # src_lstat is the src path itself, even when it is a symlink.
    src_lstat = os.lstat(src)
    src_stat = src_lstat
    if stat.S_ISLNK(src_lstat.st_mode):
        # os.link does not follow a symlinked src on every platform, so we get
        # its real path first.
        src = os.path.realpath(src)
        src_stat = os.stat(src)
    if preserve_mode:
        # setuptools will make each package-data file owner-writable after it
        # copies the file. To avoid we creating a hard link that modifies the
        # source file mode due to setuptools's write bit change, we need to check
        # if the source file is already writable.
        # Only the owner or root may chmod a file, so we also check that we
        # own it or are root.
        linkable = (bool(src_stat.st_mode & stat.S_IWUSR)
                    and EUID in (0, src_stat.st_uid))
        if linkable and EUID != src_stat.st_uid:
            # Root still may not chmod another user's file on an NFS export
            # that squashes root, or when the owner is outside root's user
            # namespace. So we try the chmod first. Setting the current mode
            # changes only the file's ctime.
            try:
                os.chmod(src, stat.S_IMODE(src_stat.st_mode))
            except OSError:
                linkable = False
    else:
        # check if the source file has the same mode as a new file
        # 666: rw-rw-rw-
        linkable = stat.S_IMODE(src_stat.st_mode) == 0o666 & ~UMASK
    try:
        dst_stat = os.lstat(dst)
    except FileNotFoundError:
        pass
    else:
        # if src and dst links to the same file:
        if os.path.samestat(src_stat, dst_stat):
            if linkable:
                return True
            # dst can be src itself, e.g. when build/lib is the source folder.
            # Unlinking it would delete the source, so we let setuptools handle it.
            if os.path.realpath(src) == os.path.realpath(dst):
                return False
            # dst is an old hard link to src but the src file mode is not suitable
            # for setuptools. So we shouldn't continue making it a hard link.
            os.unlink(dst)
            return False
        # If src and dst links to the same symlink, unlinking it would change the
        # source folder, so we let setuptools handle it.
        if os.path.samestat(src_lstat, dst_stat):
            return False
        # If src and dst are on different filesystems, a link cannot be created.
        if dst_stat.st_dev != src_stat.st_dev or not linkable:
            return False
        os.unlink(dst)
    if not linkable:
        return False
    try:
        os.link(src, dst)
    except OSError:
        return False
    return True


class HardLinkBuildPy(BuildPy):
    """Hard-links package files into build/lib instead of copying them."""

    def copy_file(self,
                  infile: str,
                  outfile: str,
                  preserve_mode: bool = True,
                  preserve_times: bool = True,
                  link: str | None = None,
                  level: int = 1) -> tuple[str, bool]:
        # Editable installs pass their own link mode, and dry runs must not
        # change files. Modules are copied with preserve_mode=False, which
        # gives them the mode of a new file.
        if link is None and not self.dry_run and hard_link(
                infile, outfile, preserve_mode=preserve_mode):
            return outfile, True
        return super().copy_file(infile, outfile, preserve_mode, preserve_times,
                                 link, level)


def raise_walk_error(error: OSError) -> None:
    """Make os.walk() raise on a folder it cannot list."""
    raise error


class HardLinkInstallLib(install_lib):
    """Hard-links build/lib into the folder bdist_wheel zips."""

    def copy_tree(self, infile: str, outfile: str, *args,
                  **kwargs) -> list[str]:
        bdist_wheel = self.distribution.get_command_obj("bdist_wheel",
                                                        create=False)
        # Only bdist_wheel's folder, which it deletes after zipping, gets
        # links. Other installs, dry runs, and ones that leave out
        # namespace-package files, copy as setuptools does.
        if (self.dry_run or bdist_wheel is None or self.get_exclusions()
                or not Path(outfile).resolve().is_relative_to(
                    Path(bdist_wheel.bdist_dir).resolve())):
            return super().copy_tree(infile, outfile, *args, **kwargs)
        outfiles = []
        # Like setuptools, fail on a folder we cannot list.
        for root, dirs, files in os.walk(infile,
                                         onerror=raise_walk_error,
                                         followlinks=True):
            # Like setuptools, skip NFS placeholders of deleted open files,
            # both files and folders.
            dirs[:] = [name for name in dirs if not name.startswith(".nfs")]
            dst_root = os.path.normpath(
                os.path.join(outfile, os.path.relpath(root, infile)))
            self.mkpath(dst_root)
            for name in files:
                if name.startswith(".nfs"):
                    continue
                src_file = os.path.join(root, name)
                dst_file = os.path.join(dst_root, name)
                if not hard_link(src_file, dst_file):
                    self.copy_file(src_file, dst_file)
                outfiles.append(dst_file)
        return outfiles


def should_skip_precompiled_package_data(filename: str) -> bool:
    """Return True for package data handled separately from precompiled file globs.

    Precompiled wheels own native bits. Source owns configuration/telemetry schemas, the
    OpenEngine contract and the kernel sources compiled at run time. Skip those wheel files so
    Python-only edits layer over old wheels and tracked bindings from the current checkout
    remain authoritative.
    """
    filename = filename.replace("\\", "/")
    prefix = "tensorrt_llm/libs/"
    if filename.startswith(prefix) and is_visual_gen_native_artifact(
            filename[len(prefix):]):
        return True
    if filename.startswith(
        ("tensorrt_llm/schemas/", "tensorrt_llm/usage/schemas/",
         "tensorrt_llm/_torch/modeling_v2/models/minimax_m3/m31_tuning/")):
        return filename.endswith(".json")
    if filename.startswith("tensorrt_llm/_torch/modeling_v2/models/qwen3_5/"
                           "qwen3_5_27b_fp8__sm_120__tp4/csrc/"):
        return filename.endswith((".h", ".cu"))
    return filename.startswith((
        "tensorrt_llm/grpc/openengine/_generated/",
        "tensorrt_llm/grpc/openengine/proto/",
        "tensorrt_llm/contracts/engine/v1/manifest.json",
    ))


def warn_on_build_skew(precompiled_location: str) -> None:
    """Warn when the source checkout differs from this one where it matters.

    The precompiled artifacts are reused as they are, never rebuilt, so any
    difference in what feeds the native build makes them stale. This is
    advisory: it never fails the install, since the two checkouts are often
    meant to differ (that is the point of reusing a build) and only some of
    those differences matter.
    """
    import subprocess

    NATIVE_BUILD_INPUTS = [
        "contracts/",
        "cpp/",
        "3rdparty/",
        "setup.py",
        "scripts/build_wheel.py",
        "requirements.txt",
        "tensorrt_llm/executor/native/",
        ":(glob)tensorrt_llm/_torch/modeling_v2/models/**/csrc/**",
        ":(glob)tensorrt_llm/_torch/visual_gen/modeling_v2/catalog/**/csrc/**",
        ":(glob)tensorrt_llm/_torch/visual_gen/modeling_v2/models/**/csrc/**",
    ]

    def head_of(checkout: str) -> str | None:
        try:
            done = subprocess.run(["git", "-C", checkout, "rev-parse", "HEAD"],
                                  capture_output=True,
                                  text=True,
                                  check=True)
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip() or None

    source_head = head_of(precompiled_location)
    current_head = head_of(".")
    if source_head is None or current_head is None:
        print("Cannot check for build skew: one of the two checkouts is not a "
              "git repository. Make sure the precompiled artifacts were built "
              "from these sources.")
        return
    if source_head == current_head:
        return

    stale = ("Import errors mentioning 'rebuild and install' after this may be "
             "ABI skew; rebuild, or pick a precompiled source that matches.")
    try:
        # Both revisions are reachable here when the two checkouts are
        # worktrees of one clone, which is the case this is meant to catch.
        done = subprocess.run(
            ["git", "diff", "--name-only", source_head, current_head, "--"] +
            NATIVE_BUILD_INPUTS,
            capture_output=True,
            text=True,
            check=True)
    except (OSError, subprocess.SubprocessError):
        print(
            f"WARNING: the precompiled artifacts come from {source_head[:12]} "
            f"but this checkout is {current_head[:12]}, and the difference "
            f"could not be inspected from here. {stale}")
        return

    changed = done.stdout.split()
    if not changed:
        return
    shown = ", ".join(changed[:3])
    if len(changed) > 3:
        shown += ", ..."
    count = f"{len(changed)} file" + ("s" if len(changed) > 1 else "")
    print(
        f"WARNING: the precompiled artifacts come from {source_head[:12]} but "
        f"this checkout is {current_head[:12]}; {count} feeding the "
        f"native build changed ({shown}). {stale}")


def extract_from_precompiled(precompiled_location: str, package_data: list[str],
                             workspace: str) -> None:
    """Extract package data (binaries and other materials) from a precompiled wheel or local directory to the working directory.
    This allows skipping the compilation, and repackaging the binaries and Python files in the working directory to a new wheel.

    Supports three source types:
    - Local directory (git clone structure): e.g., /home/dev/TensorRT-LLM
    - Local wheel file: e.g., /path/to/tensorrt_llm-*.whl
    - Remote URL: Downloads and extracts from URL (wheel or tar.gz)

    With TRTLLM_PRECOMPILED_LINK=1 a local directory is symlinked instead of
    copied, so several checkouts can share one build tree.
    """
    import fnmatch
    import shutil
    import sys
    import tarfile
    import tempfile
    import zipfile
    from pathlib import PurePosixPath
    from urllib.request import urlretrieve

    from setuptools.errors import SetupError

    # The packages of MSA_PACKAGES and engine.v1 proto names, listed here
    # so this function stays self-contained (tests run it outside this module).
    msa_packages = ("fmha_sm100_q8kv8", "fmha_sm100_prefill_bf16x",
                    "msa_v1_q8kv4")
    engine_v1_proto_names = (
        "capabilities",
        "common",
        "control",
        "disagg",
        "output",
        "request",
        "session",
        "stats",
    )
    engine_v1_gen_parts = (
        "tensorrt_llm",
        "contracts",
        "engine",
        "v1",
        "_generated",
    )
    engine_v1_gen_dir = "/".join(engine_v1_gen_parts)
    engine_v1_gen_prefix = f"{engine_v1_gen_dir}/"
    engine_v1_expected_files = frozenset((
        "__init__.py",
        ".contracts-generated",
        *(f"{name}_pb2.py" for name in engine_v1_proto_names),
        *(f"{name}_pb2.pyi" for name in engine_v1_proto_names),
    ))

    def _validate_archive_member_path(member_name: str) -> PurePosixPath:
        if not member_name or "\\" in member_name or "\x00" in member_name:
            raise SetupError(
                f"Invalid path in precompiled wheel: {member_name!r}")
        raw_parts = member_name.rstrip("/").split("/")
        if member_name.startswith("/") or any(part in ("", ".", "..")
                                              for part in raw_parts):
            raise SetupError(
                f"Unsafe path traversal in precompiled wheel: {member_name!r}")
        pure = PurePosixPath(member_name)
        if pure.is_absolute() or (pure.parts and ":" in pure.parts[0]):
            raise SetupError(
                f"Invalid path in precompiled wheel: {member_name!r}")
        return pure

    def _is_zip_symlink(info: zipfile.ZipInfo) -> bool:
        import stat

        return stat.S_ISLNK(info.external_attr >> 16)

    def _is_engine_v1_generated_path(path_str: str) -> bool:
        normalized = path_str.replace("\\", "/")
        return (normalized == engine_v1_gen_dir
                or normalized.startswith(engine_v1_gen_prefix))

    def _extract_engine_v1_generated_filename(path_str: str,
                                              *,
                                              strict: bool = False
                                              ) -> str | None:
        if not path_str or "\x00" in path_str:
            if strict:
                raise SetupError(
                    f"Invalid path in precompiled source: {path_str!r}")
            return None
        if strict and "\\" in path_str:
            raise SetupError(
                f"Invalid backslash path in precompiled wheel: {path_str!r}")
        normalized = path_str.replace("\\", "/")
        raw_parts = normalized.rstrip("/").split("/")
        if normalized.startswith("/") or any(part in ("", ".", "..")
                                             for part in raw_parts):
            if strict:
                raise SetupError(
                    f"Unsafe path traversal in precompiled wheel: {path_str!r}")
            return None
        pure = PurePosixPath(normalized)
        if pure.is_absolute() or (pure.parts and ":" in pure.parts[0]):
            if strict:
                raise SetupError(
                    f"Invalid path in precompiled wheel: {path_str!r}")
            return None
        if pure.parts == (*engine_v1_gen_parts, pure.name):
            if pure.name in engine_v1_expected_files:
                return pure.name
        return None

    def _commit_staged_engine_v1_generated(staging_dir: Path) -> None:
        # Atomically replace destination `_generated/` only when the incoming
        # staged set contains every expected binding file as a regular file.
        if not all((staging_dir /
                    name).is_file() and not (staging_dir / name).is_symlink()
                   for name in engine_v1_expected_files):
            return
        dst_gen = Path(engine_v1_gen_dir)
        dst_gen.parent.mkdir(parents=True, exist_ok=True)
        # Materialize the complete set in a umask-respecting subdirectory inside
        # a sibling temp directory under the destination parent so replacement
        # does not leave partial files, preserve 0o700 mkdtemp permissions, or
        # write through a symlinked/hard-linked destination tree.
        sibling_tmp = Path(
            tempfile.mkdtemp(prefix="._generated_stage_", dir=dst_gen.parent))
        staged_dir = sibling_tmp / "generated"
        staged_dir.mkdir()
        backup_path: Path | None = None
        try:
            for name in sorted(engine_v1_expected_files):
                shutil.copy2(staging_dir / name, staged_dir / name)
            if dst_gen.is_symlink():
                orig_target = os.readlink(dst_gen)
                dst_gen.unlink()
                try:
                    os.replace(staged_dir, dst_gen)
                except BaseException:
                    os.symlink(orig_target, dst_gen)
                    raise
            elif dst_gen.exists():
                backup_path = Path(
                    tempfile.mkdtemp(prefix="._generated_old_",
                                     dir=dst_gen.parent))
                backup_path.rmdir()
                os.replace(dst_gen, backup_path)
                try:
                    os.replace(staged_dir, dst_gen)
                except BaseException:
                    try:
                        os.replace(backup_path, dst_gen)
                    except OSError as restore_err:
                        print(
                            f"WARNING: Failed to restore backup {backup_path} to "
                            f"{dst_gen} after install failure: {restore_err}. "
                            "Backup retained on disk.",
                            file=sys.stderr,
                        )
                    else:
                        backup_path = None
                    raise
                else:
                    if backup_path.is_dir() and not backup_path.is_symlink():
                        shutil.rmtree(backup_path, ignore_errors=True)
                    else:
                        backup_path.unlink(missing_ok=True)
                    backup_path = None
            else:
                os.replace(staged_dir, dst_gen)
        finally:
            if sibling_tmp.exists():
                shutil.rmtree(sibling_tmp, ignore_errors=True)

    # Only a local directory can be linked; a wheel or a URL has no build tree
    # to point at.
    link_artifacts = os.getenv("TRTLLM_PRECOMPILED_LINK", "0") not in ("", "0")
    if link_artifacts and not os.path.isdir(precompiled_location):
        raise SetupError(
            "TRTLLM_PRECOMPILED_LINK=1 requires TRTLLM_PRECOMPILED_LOCATION to "
            "be a local directory in git-clone layout, but got "
            f"{precompiled_location}.")
    # Linking a checkout onto itself would unlink the real artifacts and
    # replace them with symlinks that point to themselves, destroying the
    # build tree this mode is meant to share.
    if link_artifacts and os.path.realpath(
            precompiled_location) == os.path.realpath("."):
        raise SetupError(
            "TRTLLM_PRECOMPILED_LINK=1 needs a source checkout separate from "
            "this one, but TRTLLM_PRECOMPILED_LOCATION resolves to the current "
            "directory.")

    # Handle local directory (assuming repo structure)
    if os.path.isdir(precompiled_location):
        precompiled_location = os.path.abspath(precompiled_location)
        print(
            f"Using local directory as precompiled source: {precompiled_location}"
        )
        warn_on_build_skew(precompiled_location)
        source_tensorrt_llm = os.path.join(precompiled_location, "tensorrt_llm")
        if not os.path.isdir(source_tensorrt_llm):
            raise SetupError(
                f"Directory {precompiled_location} does not contain a tensorrt_llm folder."
            )

        with tempfile.TemporaryDirectory(prefix="engine_v1_gen_stage_",
                                         dir=workspace) as gen_stage_str:
            gen_stage_dir = Path(gen_stage_str)

            def _stage_local_file(src_file: str, rel_path: str) -> None:
                dst_file = rel_path

                # Skip yaml files
                if dst_file.endswith(".yaml"):
                    return

                # Keep source-owned package data local so Python-only schema edits
                # layer over precompiled wheels.
                if should_skip_precompiled_package_data(dst_file):
                    return

                # Stage incoming engine.v1 generated bindings into an isolated
                # staging directory; only commit them if the complete set arrives.
                if _is_engine_v1_generated_path(dst_file):
                    fname = _extract_engine_v1_generated_filename(dst_file)
                    if fname is None:
                        return
                    for filename_pattern in package_data:
                        if fnmatch.fnmatchcase(
                                rel_path, f"tensorrt_llm/{filename_pattern}"):
                            break
                    else:
                        return
                    if os.path.islink(src_file) or not os.path.isfile(src_file):
                        return
                    print(f"Staging {rel_path} from local directory.")
                    shutil.copy2(src_file, gen_stage_dir / fname)
                    return

                # Skip .py files EXCEPT for build-generated extension wrappers.
                if dst_file.endswith(".py"):
                    allowed_dirs = (
                        "tensorrt_llm/deep_gemm/",
                        "tensorrt_llm/deep_ep/",
                        "tensorrt_llm/flash_mla/",
                    )
                    if not any(dst_file.startswith(d) for d in allowed_dirs):
                        return

                # Check if file matches any pattern using fnmatch (same as wheel extraction)
                for filename_pattern in package_data:
                    if fnmatch.fnmatchcase(rel_path,
                                           f"tensorrt_llm/{filename_pattern}"):
                        break
                else:
                    return

                dst_dir = os.path.dirname(dst_file)
                if dst_dir:
                    os.makedirs(dst_dir, exist_ok=True)
                if link_artifacts:
                    if os.path.lexists(dst_file):
                        os.unlink(dst_file)
                    print(f"Linking {rel_path} from local directory.")
                    os.symlink(os.path.abspath(src_file), dst_file)
                else:
                    print(f"Copying {rel_path} from local directory.")
                    if os.path.islink(dst_file):
                        os.unlink(dst_file)
                    shutil.copy2(src_file, dst_file)

            # Walk through all files and match using fnmatch (consistent with wheel extraction)
            for root, dirs, files in os.walk(source_tensorrt_llm):
                for filename in files:
                    src_file = os.path.join(root, filename)
                    # Get path relative to precompiled_location (e.g., "tensorrt_llm/libs/libtensorrt_llm.so")
                    rel_path = os.path.relpath(src_file, precompiled_location)
                    _stage_local_file(src_file, rel_path)

            # `os.walk` does not traverse directory symlinks, so when
            # `build_wheel.py --linking_install_binary` leaves
            # `tensorrt_llm/contracts/engine/v1/_generated` as a symlink to the
            # CMake build tree, stage its generated files explicitly without
            # enabling `followlinks=True` on the whole walk.
            source_gen_dir = os.path.join(source_tensorrt_llm, "contracts",
                                          "engine", "v1", "_generated")
            if os.path.islink(source_gen_dir) and os.path.isdir(source_gen_dir):
                for entry in sorted(os.listdir(source_gen_dir)):
                    src_file = os.path.join(source_gen_dir, entry)
                    if os.path.islink(src_file) or not os.path.isfile(src_file):
                        continue
                    _stage_local_file(src_file,
                                      f"{engine_v1_gen_prefix}{entry}")

            _commit_staged_engine_v1_generated(gen_stage_dir)

        source_fmha = os.path.join(precompiled_location, "3rdparty",
                                   "fmha_sm100")
        if not os.path.isdir(source_fmha):
            raise SetupError(
                f"Precompiled directory {precompiled_location} predates MSA "
                "packaging and does not contain 3rdparty/fmha_sm100. Use a "
                "precompiled source built with MSA packaging support.")
        dst_fmha = os.path.join("3rdparty", "fmha_sm100")
        if link_artifacts:
            if os.path.islink(dst_fmha) and os.path.realpath(
                    dst_fmha) == os.path.realpath(source_fmha):
                # Already points at this source; leave the shared link alone.
                print(f"Keeping existing fmha_sm100 symlink: {dst_fmha}")
            else:
                # A stale link (pointing at a different source) or a real
                # directory: replace it so fmha_sm100 tracks the same source
                # as the other linked artifacts.
                if os.path.islink(dst_fmha):
                    os.unlink(dst_fmha)
                elif os.path.isdir(dst_fmha):
                    shutil.rmtree(dst_fmha)
                # copytree() creates the parent below; os.symlink() does not.
                os.makedirs(os.path.dirname(dst_fmha), exist_ok=True)
                print(f"Linking fmha_sm100 from local directory: {source_fmha}")
                os.symlink(source_fmha, dst_fmha)
        else:
            print(f"Copying fmha_sm100 from local directory: {source_fmha}")
            if os.path.islink(dst_fmha):
                os.unlink(dst_fmha)
            elif os.path.isdir(dst_fmha):
                shutil.rmtree(dst_fmha)
            shutil.copytree(source_fmha, dst_fmha)

        for msa_package in msa_packages:
            source_msa = os.path.join(precompiled_location, "3rdparty",
                                      msa_package)
            dst_msa = os.path.join("3rdparty", msa_package)
            if os.path.islink(dst_msa):
                os.unlink(dst_msa)
            elif os.path.isdir(dst_msa):
                shutil.rmtree(dst_msa)
            if not os.path.isdir(source_msa):
                continue
            if link_artifacts:
                print(f"Linking {msa_package} from local directory: "
                      f"{source_msa}")
                os.symlink(source_msa, dst_msa)
            else:
                print(f"Copying {msa_package} from local directory: "
                      f"{source_msa}")
                shutil.copytree(source_msa, dst_msa)

        source_nccl_extensions = os.path.join(precompiled_location, "3rdparty",
                                              "nccl_extensions")
        if os.path.isdir(source_nccl_extensions):
            dst_nccl_extensions = os.path.join("3rdparty", "nccl_extensions")
            if link_artifacts:
                if os.path.islink(dst_nccl_extensions) and os.path.realpath(
                        dst_nccl_extensions) == os.path.realpath(
                            source_nccl_extensions):
                    print("Keeping existing NCCL-EP symlink: "
                          f"{dst_nccl_extensions}")
                else:
                    if os.path.islink(dst_nccl_extensions):
                        os.unlink(dst_nccl_extensions)
                    elif os.path.isdir(dst_nccl_extensions):
                        shutil.rmtree(dst_nccl_extensions)
                    os.makedirs(os.path.dirname(dst_nccl_extensions),
                                exist_ok=True)
                    print("Linking embedded NCCL-EP packages from local "
                          f"directory: {source_nccl_extensions}")
                    os.symlink(source_nccl_extensions, dst_nccl_extensions)
            else:
                print("Copying embedded NCCL-EP packages from local directory: "
                      f"{source_nccl_extensions}")
                if os.path.islink(dst_nccl_extensions):
                    os.unlink(dst_nccl_extensions)
                elif os.path.isdir(dst_nccl_extensions):
                    shutil.rmtree(dst_nccl_extensions)
                shutil.copytree(source_nccl_extensions, dst_nccl_extensions)
        else:
            print("Precompiled directory does not contain embedded NCCL-EP "
                  "packages; continuing without NCCL-EP.")
        stage_visual_gen_native_libs(Path(source_tensorrt_llm) / "libs",
                                     Path("tensorrt_llm/libs"),
                                     link=link_artifacts)
        return

    # Handle local file or remote URL
    if os.path.isfile(precompiled_location):
        precompiled_path = precompiled_location
        print(f"Using local precompiled file: {precompiled_path}.")
    else:
        precompiled_filename = precompiled_location.split("/")[-1]
        precompiled_path = os.path.join(workspace, precompiled_filename)
        print(
            f"Downloading precompiled file from {precompiled_location} to {precompiled_path}."
        )
        try:
            urlretrieve(precompiled_location, filename=precompiled_path)
        except Exception as e:
            raise SetupError(
                f"Failed to get precompiled file from {precompiled_location}."
            ) from e

    if precompiled_path.endswith("tar.gz"):
        with tarfile.open(precompiled_path, "r:gz") as tar:
            for member in tar.getmembers():
                if fnmatch.fnmatchcase(member.name,
                                       "TensorRT-LLM/tensorrt_llm-*.whl"):
                    break
            else:
                raise SetupError(
                    f"Failed to get wheel file from {precompiled_path}.")

            wheel_path = os.path.join(workspace, member.name)
            tar.extract(member, path=workspace, filter=tarfile.data_filter)
    else:
        wheel_path = precompiled_path

    with zipfile.ZipFile(wheel_path) as wheel:
        # Reject any archive member with unsafe traversal/absolute paths up front
        # before modifying any destination directories on disk.
        validated_members: list[tuple[zipfile.ZipInfo, PurePosixPath]] = [
            (file, _validate_archive_member_path(file.filename))
            for file in wheel.filelist
        ]
        dst_fmha = os.path.join("3rdparty", "fmha_sm100")
        wheel_has_fmha = any(pure.parts[:1] == ("fmha_sm100", )
                             for _file, pure in validated_members)
        if not wheel_has_fmha:
            raise SetupError(
                f"Precompiled wheel {wheel_path} predates MSA packaging and "
                "does not contain fmha_sm100. Use a precompiled wheel built "
                "with MSA packaging support.")
        if os.path.islink(dst_fmha):
            os.unlink(dst_fmha)
        elif os.path.isdir(dst_fmha):
            shutil.rmtree(dst_fmha)
        for msa_package in msa_packages:
            dst_msa = os.path.join("3rdparty", msa_package)
            if os.path.islink(dst_msa):
                os.unlink(dst_msa)
            elif os.path.isdir(dst_msa):
                shutil.rmtree(dst_msa)
        dst_nccl_extensions = os.path.join("3rdparty", "nccl_extensions")
        if os.path.islink(dst_nccl_extensions):
            os.unlink(dst_nccl_extensions)
        elif os.path.isdir(dst_nccl_extensions):
            shutil.rmtree(dst_nccl_extensions)
        with tempfile.TemporaryDirectory(prefix="engine_v1_gen_stage_",
                                         dir=workspace) as gen_stage_str:
            gen_stage_dir = Path(gen_stage_str)
            for file, pure in validated_members:
                # Skip yaml files
                if file.filename.endswith(".yaml"):
                    continue

                # Keep source-owned package data local so Python-only schema edits
                # layer over precompiled wheels.
                if should_skip_precompiled_package_data(file.filename):
                    continue

                # Top-level MSA package in the wheel; stage under 3rdparty for
                # setuptools package_dir, matching scripts/build_wheel.py.
                if file.filename.startswith(
                        tuple(f"{name}/"
                              for name in ("fmha_sm100", *msa_packages))):
                    print(
                        f"Extracting and including {file.filename} from precompiled wheel."
                    )
                    wheel.extract(file, path="3rdparty")
                    continue

                # NCCL-EP is a top-level namespace package in the wheel. Stage it
                # beneath 3rdparty for package_dir, matching build_wheel.py.
                if file.filename.startswith(("nccl/ep/", "nccl/_extensions/")):
                    print(
                        f"Extracting and including {file.filename} from precompiled wheel."
                    )
                    wheel.extract(file, path=dst_nccl_extensions)
                    continue

                # Stage engine.v1 generated bindings into a temporary directory
                # via validated filenames and only commit if the full set arrives.
                if _is_engine_v1_generated_path(file.filename):
                    if file.is_dir() or _is_zip_symlink(file):
                        continue
                    fname = _extract_engine_v1_generated_filename(file.filename,
                                                                  strict=True)
                    if fname is None:
                        continue
                    if pure.parts != (*engine_v1_gen_parts, fname):
                        continue
                    for filename_pattern in package_data:
                        if fnmatch.fnmatchcase(
                                file.filename,
                                f"tensorrt_llm/{filename_pattern}"):
                            break
                    else:
                        continue
                    print(f"Staging {file.filename} from precompiled wheel.")
                    with wheel.open(
                            file, "r") as src_fh, (gen_stage_dir /
                                                   fname).open("wb") as dst_fh:
                        shutil.copyfileobj(src_fh, dst_fh)
                    continue

                # Skip .py files EXCEPT for build-generated extension wrappers.
                if file.filename.endswith(".py"):
                    allowed_dirs = (
                        "tensorrt_llm/deep_gemm/",
                        "tensorrt_llm/deep_ep/",
                        "tensorrt_llm/flash_mla/",
                    )
                    if not any(
                            file.filename.startswith(d) for d in allowed_dirs):
                        continue

                for filename_pattern in package_data:
                    if fnmatch.fnmatchcase(file.filename,
                                           f"tensorrt_llm/{filename_pattern}"):
                        break
                else:
                    continue
                print(
                    f"Extracting and including {file.filename} from precompiled wheel."
                )
                wheel.extract(file)
            _commit_staged_engine_v1_generated(gen_stage_dir)
        stage_visual_gen_native_libs(zipfile.Path(wheel, "tensorrt_llm/libs/"),
                                     Path("tensorrt_llm/libs"))


precompiled: str | None = os.getenv("TRTLLM_USE_PRECOMPILED")
precompiled_location: str | None = os.getenv("TRTLLM_PRECOMPILED_LOCATION")
use_precompiled: bool = (precompiled is not None
                         and precompiled != "0") or (precompiled_location
                                                     is not None)


def _maybe_generate_engine_v1_contract_bindings() -> None:
    """Generate tensorrt_llm/contracts/engine/v1/_generated/ when building from a checkout.

    scripts/build_wheel.py populates `_generated/` from CMake's `engine_wire_proto`
    target before invoking setuptools (and in out-of-tree staging does not copy `contracts/`
    or `scripts/`). When installing directly from a source checkout (e.g.
    `TRTLLM_USE_PRECOMPILED=1 pip install -e .`), reuse a pre-populated `_generated`
    directory (including a symlinked directory or symlinked files inside it) when all
    expected files are present, `.contracts-generated` matches the live SHA-256 tree
    digest of `contracts/engine/v1/*.proto`, and the generated `*_pb2.py` files match
    the checkout's declared Protobuf runtime floor.

    When regeneration is required, unowned regular directories holding unknown files are
    left untouched for the generator's ownership check to reject; otherwise any prior
    `_generated` directory or symlink is moved aside to a sibling backup before invoking
    the generator and restored if generation fails.
    """
    import hashlib
    import json
    import os
    import shutil
    import tempfile

    repo_root = Path(__file__).resolve().parent
    gen_dir = (repo_root / "tensorrt_llm" / "contracts" / "engine" / "v1" /
               "_generated")
    proto_dir = repo_root / "contracts" / "engine" / "v1"
    generator = repo_root / "scripts" / "generate_contract_protos.py"
    if not (proto_dir.is_dir() and generator.is_file()):
        return

    def _read_runtime_protobuf_floor() -> str | None:
        req_path = repo_root / "requirements.txt"
        if req_path.is_file():
            floor_re = re.compile(
                r"^protobuf>=(?P<floor>[0-9]+(?:\.[0-9]+)*)(?:,|;|\s|$)")
            for raw_line in req_path.read_text(encoding="utf-8").splitlines():
                match = floor_re.match(raw_line.strip())
                if match is not None:
                    return match.group("floor")
        manifest_path = (repo_root / "tensorrt_llm" / "contracts" / "engine" /
                         "v1" / "manifest.json")
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return None
            if isinstance(manifest, dict):
                floors = manifest.get("runtime_floors")
                if isinstance(floors, dict):
                    pb_floor = floors.get("protobuf")
                    if isinstance(pb_floor, str) and re.fullmatch(
                            r"[0-9]+(?:\.[0-9]+)*", pb_floor):
                        return pb_floor
        return None

    def _matches_runtime_protobuf_floor(runtime_floor: str | None) -> bool:
        if runtime_floor is None:
            return True
        gencode_re = re.compile(
            r"^# Protobuf Python Version: ([0-9]+(?:\.[0-9]+)*)$", re.MULTILINE)
        floor_tuple = tuple(int(part) for part in runtime_floor.split("."))
        for name in _ENGINE_V1_PROTO_NAMES:
            pb2_path = gen_dir / f"{name}_pb2.py"
            try:
                content = pb2_path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                return False
            match = gencode_re.search(content)
            if match is None:
                continue
            gencode_tuple = tuple(
                int(part) for part in match.group(1).split("."))
            if gencode_tuple > floor_tuple:
                return False
            if floor_tuple[0] not in {gencode_tuple[0], gencode_tuple[0] + 1}:
                return False
        return True

    h = hashlib.sha256()
    for name in sorted(_ENGINE_V1_PROTO_NAMES):
        proto_file = proto_dir / f"{name}.proto"
        if not proto_file.is_file():
            return
        digest = hashlib.sha256(proto_file.read_bytes()).hexdigest()
        h.update(f"engine/v1/{name}.proto\0{digest}\n".encode("utf-8"))
    live_digest = f"sha256-tree-v1:{h.hexdigest()}"

    expected_files = (
        "__init__.py",
        ".contracts-generated",
        *(f"{name}_pb2.py" for name in _ENGINE_V1_PROTO_NAMES),
        *(f"{name}_pb2.pyi" for name in _ENGINE_V1_PROTO_NAMES),
    )
    marker = gen_dir / ".contracts-generated"
    marker_lines: list[str] | None = None
    if gen_dir.is_dir() and all(
        (gen_dir / name).is_file() for name in expected_files):
        try:
            marker_lines = marker.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            marker_lines = None
    if (marker_lines is not None
            and f"tree_digest={live_digest}" in marker_lines and
            _matches_runtime_protobuf_floor(_read_runtime_protobuf_floor())):
        return

    cmd = [
        sys.executable,
        str(generator),
        "--proto-root",
        str(repo_root / "contracts"),
        "--out-dir",
        str(gen_dir),
    ]

    if not gen_dir.is_symlink() and gen_dir.is_dir():
        owned = marker.is_file() and not marker.is_symlink()
        non_cache_entries = [
            entry for entry in gen_dir.iterdir() if entry.name != "__pycache__"
        ]
        known_files = set(expected_files)
        if not owned and not all(entry.is_symlink() or
                                 (entry.is_file() and entry.name in known_files)
                                 for entry in non_cache_entries):
            # Preserve unowned directories holding unknown hand-authored files
            # and delegate directly so the generator emits its standard error.
            subprocess.check_call(cmd)
            return

    backup_path: Path | None = None
    if gen_dir.is_symlink() or gen_dir.exists():
        backup_path = Path(
            tempfile.mkdtemp(prefix="._generated_old_", dir=gen_dir.parent))
        backup_path.rmdir()
        os.replace(gen_dir, backup_path)

    try:
        subprocess.check_call(cmd)
    except BaseException:
        if backup_path is not None:
            if gen_dir.is_symlink():
                gen_dir.unlink()
            elif gen_dir.is_dir():
                shutil.rmtree(gen_dir, ignore_errors=True)
            elif gen_dir.exists():
                gen_dir.unlink(missing_ok=True)
            try:
                os.replace(backup_path, gen_dir)
            except OSError as restore_err:
                print(
                    f"WARNING: Failed to restore backup {backup_path} to "
                    f"{gen_dir} after generation failure: {restore_err}. "
                    "Backup retained on disk.",
                    file=sys.stderr,
                )
        raise
    else:
        if backup_path is not None:
            if backup_path.is_dir() and not backup_path.is_symlink():
                shutil.rmtree(backup_path, ignore_errors=True)
            else:
                backup_path.unlink(missing_ok=True)


if use_precompiled:
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as tempdir:
        if not precompiled_location:
            version = precompiled if precompiled != "1" else get_version()
            precompiled_location = download_precompiled(tempdir, version)
        extract_from_precompiled(precompiled_location, package_data, tempdir)

_maybe_generate_engine_v1_contract_bindings()
sanity_check()

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

packages = find_packages()
exclude_package_data = {}

# Add vendored triton_kernels as an explicit top-level package.
# This is vendored from the Triton project and kept at repo root so its
# internal absolute imports (e.g., "from triton_kernels.foo import bar") work.
packages += find_packages(include=["triton_kernels", "triton_kernels.*"])

# fmha_sm100 is staged under 3rdparty/ by scripts/build_wheel.py from the
# CMake FetchContent tree (same packaging role as tensorrt_llm/deep_ep).
package_dirs = {"fmha_sm100": "3rdparty/fmha_sm100"}
packages += ["fmha_sm100"]
msa_package_data = {}
for msa_package, msa_package_patterns in MSA_PACKAGES.items():
    if Path("3rdparty", msa_package).is_dir():
        package_dirs[msa_package] = f"3rdparty/{msa_package}"
        packages += [msa_package]
        msa_package_data[msa_package] = msa_package_patterns

# NCCL-EP is staged from the source-built nccl-extensions wheel under
# 3rdparty/. Its ``nccl`` package is a namespace shared with nccl4py, so
# register only its staged namespace subpackages and preserve nccl4py core.
nccl_extensions_root = Path("3rdparty/nccl_extensions")
nccl_extensions_package_data = {}
if (nccl_extensions_root / "nccl").is_dir():
    packages += find_namespace_packages(
        where=str(nccl_extensions_root),
        include=("nccl.ep", "nccl.ep.*", "nccl._extensions",
                 "nccl._extensions.*"),
    )
    package_dirs["nccl"] = str(nccl_extensions_root / "nccl")
    nccl_extensions_package_data = {
        "nccl.ep": ["lib/*.so", "lib/cu*/libnccl_ep.so.0", "include/**/*"],
        "nccl._extensions.bindings": ["*.so", "_internal/*.so"],
        "nccl._extensions.bindings._internal": ["*.so"],
    }


def get_build_state_options():
    """Optionally redirect setuptools build state out of the source tree.

    When TRTLLM_WHEEL_STAGING_DIR is set (e.g. by scripts/build_wheel.py
    --build_root), the setuptools staging tree (build/) and *.egg-info are
    written there instead of into the checkout. This keeps metadata-heavy
    churn off slow network filesystems; behavior is unchanged when unset.
    """
    staging_dir = os.environ.get("TRTLLM_WHEEL_STAGING_DIR")
    if not staging_dir:
        return {}
    staging = Path(staging_dir)
    egg_base = staging / "egg-info"
    egg_base.mkdir(parents=True, exist_ok=True)
    return {
        "build": {
            "build_base": str(staging / "build")
        },
        "egg_info": {
            "egg_base": str(egg_base)
        },
    }


# https://setuptools.pypa.io/en/latest/references/keywords.html
setup(
    name='tensorrt_llm',
    version=get_version(),
    description=
    ('TensorRT LLM provides users with an easy-to-use Python API to define Large Language Models (LLMs) and supports '
     'state-of-the-art optimizations to perform inference efficiently on NVIDIA GPUs.'
     ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="NVIDIA Corporation",
    url="https://github.com/NVIDIA/TensorRT-LLM",
    download_url="https://github.com/NVIDIA/TensorRT-LLM/tags",
    packages=packages,
    package_dir=package_dirs,
    exclude_package_data=exclude_package_data,
    # TODO Add windows support for python bindings.
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.14",
    ],
    distclass=BinaryDistribution,
    # If not on Windows, use hard links to reduce pressure on inode server.
    cmdclass={"build_py": BuildPy} if on_windows else {
        "build_py": HardLinkBuildPy,
        "install_lib": HardLinkInstallLib,
    },
    options=get_build_state_options(),
    license="NVIDIA Software License Agreement, Apache License 2.0, and others",
    keywords="nvidia tensorrt deeplearning inference",
    package_data={
        'tensorrt_llm':
        package_data,
        'triton_kernels': ['LICENSE', 'VERSION', 'README.md'],
        'fmha_sm100': [
            'LICENSE',
            'NOTICE',
            '*.py',
            'csrc/**/*',
            'cute/**/*',
            'cutlass/include/**/*',
            'cutlass/tools/util/include/**/*',
            'cutlass/LICENSE.txt',
        ],
        **msa_package_data,
        **nccl_extensions_package_data,
    },
    license_files=get_license(),
    entry_points={
        'console_scripts': [
            'trtllm-bench=tensorrt_llm.commands.bench:main',
            'trtllm-serve=tensorrt_llm.commands.serve:main',
            'trtllm-eval=tensorrt_llm.commands.eval:main',
        ],
    },
    scripts=[
        'tensorrt_llm/llmapi/trtllm-llmapi-launch',
        'tensorrt_llm/llmapi/_llmapi_process_guard.py',
        'tensorrt_llm/llmapi/_llmapi_mpi_stop.py',
        'tensorrt_llm/serve/render/trtllm-render',
    ],
    # Enables commands like: `pip install "tensorrt-llm[devel]"` to install optional deps together with TRTLLM
    extras_require={
        "devel": devel_deps + grpc_smg_deps,
        "openengine": [],
        "mx": mx_deps,
        "model-streamer": model_streamer_deps,
        "grpc-smg": grpc_smg_deps,
    },
    zip_safe=True,
    install_requires=required_deps,
    dependency_links=
    extra_URLs,  # Warning: Dependency links support has been dropped by pip 19.0
    python_requires=">=3.12, <4",
    project_urls=get_project_urls())
