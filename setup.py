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
import subprocess
import sys
from pathlib import Path

from setuptools import find_namespace_packages, find_packages, setup
from setuptools.command.build_py import build_py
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
        "include/**/*", 'libs/libth_visual_gen_*.dll'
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
    'grpc/openengine/_generated/*.pyi',
    'grpc/openengine/proto/manifest.json',
    'grpc/openengine/proto/openengine/v1/*.proto',
    'grpc/openengine/proto/trtllm/openengine/v1/*.proto',
]

# MSA packages staged under 3rdparty/ by scripts/build_wheel.py from the msa_vllm
# FetchContent tree (the MiniMax-M3.1 Q8KV8 index scorer and BF16X sparse
# prefill). Optional in precompiled installs: a wheel built before them lacks
# them, and the MiniMax-M3.1 paths that use them then report them unavailable.
# extract_from_precompiled lists the same names locally.
MSA_VLLM_PACKAGES = {
    "fmha_sm100_q8kv8": ['*.py', 'src/**/*', 'LICENSE', 'NOTICE'],
    "fmha_sm100_prefill_bf16x":
    ['*.py', 'csrc/**/*', 'LICENSE', 'NOTICE', 'README.md'],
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
            # Incremental setuptools builds retain package data from earlier native configurations.
            source = Path(self.get_package_dir("tensorrt_llm")) / "libs"
            stage_visual_gen_native_libs(
                source,
                Path(self.build_lib) / "tensorrt_llm/libs")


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
        ("tensorrt_llm/schemas/", "tensorrt_llm/usage/schemas/")):
        return filename.endswith(".json")
    return filename.startswith((
        "tensorrt_llm/grpc/openengine/_generated/",
        "tensorrt_llm/grpc/openengine/proto/",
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
        "cpp/",
        "3rdparty/",
        "setup.py",
        "scripts/build_wheel.py",
        "requirements.txt",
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


def precompiled_wheel_member_path(filename: str) -> str:
    """Return the path ``ZipFile.extract`` writes the member ``filename`` to.

    The path is relative to the extraction directory. This mirrors zipfile's
    member-name sanitization: '/' becomes os.sep, a drive and leading
    separators are dropped, and '', '.' and '..' components are removed, so
    the result never leaves the extraction directory. On Windows, characters
    that are invalid in file names are then replaced and trailing dots
    dropped, by the same zipfile helper ZipFile.extract uses.
    """
    import zipfile

    name = filename.replace("/", os.sep)
    if os.path.altsep:
        name = name.replace(os.path.altsep, os.sep)
    name = os.path.splitdrive(name)[1]
    name = os.sep.join(part for part in name.split(os.sep)
                       if part not in ("", os.curdir, os.pardir))
    if os.sep == "\\":
        name = zipfile.ZipFile._sanitize_windows_name(name, os.sep)
    return name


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
    import stat
    import tarfile
    import tempfile
    import zipfile
    from urllib.request import urlretrieve

    from setuptools.errors import SetupError

    def matches_package_data(path: str) -> bool:
        """Return whether ``path`` is selected by ``package_data``.

        setuptools globs package_data recursively, so '**/' may match no
        directory there: 'libs/ucx/**/*' also selects files directly in
        libs/ucx. Each pattern is therefore also tried with '**/' removed.
        fnmatch's '*' still matches '/', so patterns such as 'deep_gemm/*.py'
        keep selecting nested files.
        """
        for filename_pattern in package_data:
            pattern = f"tensorrt_llm/{filename_pattern}"
            if fnmatch.fnmatchcase(path, pattern) or fnmatch.fnmatchcase(
                    path, pattern.replace("**/", "")):
                return True
        return False

    # The packages of MSA_VLLM_PACKAGES, listed here so this function stays
    # self-contained (tests run it outside this module).
    msa_vllm_packages = ("fmha_sm100_q8kv8", "fmha_sm100_prefill_bf16x")
    # Prefix of the temporary files the wheel writer below swaps into place,
    # and the whole name tempfile.mkstemp gives them. The next install
    # removes any that a killed install left in a directory it writes into;
    # the copy and link walk does not copy or link them from the source.
    # Other names with the prefix are left alone.
    temp_prefix = ".precompiled-"
    temp_name = re.compile(re.escape(temp_prefix) + "[a-z0-9_]{8}")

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

    # Both the local-directory walk and the wheel writer below prepare each
    # directory they write into below tensorrt_llm/ with prepare_parent.
    # Directory links there, such as the ones a build_wheel.py
    # --linking_install_binary build leaves (tensorrt_llm/libs/ucx points at
    # the system UCX), are replaced by real directories before the first write
    # into them. tensorrt_llm and 3rdparty themselves must be directories of
    # this checkout, or the package would be written, and the staged 3rdparty
    # trees removed, somewhere else.
    checkout_root = os.path.realpath(os.curdir)
    for top in ("tensorrt_llm", "3rdparty"):
        resolved = os.path.realpath(top)
        if os.path.commonpath([checkout_root, resolved]) != checkout_root:
            raise SetupError(
                f"Refusing to install precompiled artifacts: {top} resolves to "
                f"{resolved}, outside the checkout {checkout_root}. Make {top} "
                "a directory of this checkout and rerun the install.")
        if os.path.lexists(top) and not os.path.isdir(top):
            raise SetupError(
                f"Refusing to install precompiled artifacts: {top} is not a "
                "directory. Make it a directory of this checkout and rerun the "
                "install.")

    def package_components(path: str) -> list[str]:
        """Return path and its ancestors below tensorrt_llm, outermost first."""
        parts = path.split(os.sep)
        depths = range(2, len(parts) + 1)
        return [os.sep.join(parts[:depth]) for depth in depths]

    prepared_parents: set[str] = set()

    def prepare_parent(parent: str) -> None:
        """Make parent a real directory inside the checkout, once per parent.

        Each link from tensorrt_llm down to parent, whether it points at a
        directory, a file or nothing, is unlinked, never what it points to,
        and replaced by an empty directory. Temporary files that a killed
        install left in parent are removed.
        """
        if parent in prepared_parents:
            return
        for component in package_components(parent):
            if os.path.islink(component):
                print(f"Replacing the link {component} -> "
                      f"{os.readlink(component)} with a real directory.")
                os.unlink(component)
                os.mkdir(component)
        os.makedirs(parent, exist_ok=True)
        if os.path.commonpath([checkout_root,
                               os.path.realpath(parent)]) != checkout_root:
            raise SetupError(
                f"Refusing to install precompiled artifacts into {parent}: "
                f"it resolves outside the checkout {checkout_root}.")
        for name in os.listdir(parent):
            leftover = os.path.join(parent, name)
            if temp_name.fullmatch(name) and not stat.S_ISDIR(
                    os.lstat(leftover).st_mode):
                os.unlink(leftover)
        prepared_parents.add(parent)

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

        # Walk through all files and match using fnmatch (consistent with wheel extraction)
        for root, dirs, files in os.walk(source_tensorrt_llm):
            for filename in files:
                if temp_name.fullmatch(filename):
                    continue
                src_file = os.path.join(root, filename)
                # Get path relative to precompiled_location (e.g., "tensorrt_llm/libs/libtensorrt_llm.so")
                rel_path = os.path.relpath(src_file, precompiled_location)
                dst_file = rel_path

                # Skip yaml files
                if dst_file.endswith(".yaml"):
                    continue

                # Keep source-owned package data local so Python-only schema edits
                # layer over precompiled wheels.
                if should_skip_precompiled_package_data(dst_file):
                    continue

                # Skip .py files EXCEPT for generated C++ extension wrappers
                # (deep_gemm, deep_ep, flash_mla Python files are generated during build)
                if dst_file.endswith(".py"):
                    allowed_dirs = ("tensorrt_llm/deep_gemm/",
                                    "tensorrt_llm/deep_ep/",
                                    "tensorrt_llm/flash_mla/")
                    if not any(dst_file.startswith(d) for d in allowed_dirs):
                        continue

                if not matches_package_data(rel_path):
                    continue

                # dst_file's directory is now a real directory of this
                # checkout, so unlinking or replacing dst_file below never
                # reaches a directory a link points to.
                prepare_parent(os.path.dirname(dst_file))
                if link_artifacts:
                    if os.path.lexists(dst_file):
                        os.unlink(dst_file)
                    print(f"Linking {rel_path} from local directory.")
                    os.symlink(os.path.abspath(src_file), dst_file)
                else:
                    print(f"Copying {rel_path} from local directory.")
                    # Drop a file link, from a prior link-mode run or a
                    # --linking_install_binary build (the CUDA headers in
                    # include), so copy2 writes a real file instead of
                    # following the link into the tree it points to.
                    if os.path.islink(dst_file):
                        os.unlink(dst_file)
                    shutil.copy2(src_file, dst_file)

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

        for msa_package in msa_vllm_packages:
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
        source_libs = Path(source_tensorrt_llm) / "libs"
        source_manifest = source_libs / "visual_gen_native.json"
        libs = os.path.join("tensorrt_llm", "libs")
        # As for a wheel below: a link at libs is replaced before VisualGen
        # staging writes into it or removes stale files from it.
        if source_manifest.is_file() or os.path.isdir(libs):
            prepare_parent(libs)
        stage_visual_gen_native_libs(source_libs,
                                     Path(libs),
                                     link=link_artifacts)
        return

    def check_destination(file: zipfile.ZipInfo, destination: str) -> None:
        """Refuse a member whose destination conflicts with the checkout.

        The member is refused if a component of its directory exists but is
        not a directory, or if it is a file and destination is a real
        directory. A link component is replaced by a real directory before
        the first write, so nothing at or below one is inspected.
        """
        directory = destination if file.is_dir() else os.path.dirname(
            destination)
        for component in package_components(directory):
            if os.path.islink(component):
                return
            if os.path.lexists(component) and not os.path.isdir(component):
                raise SetupError(
                    f"Refusing to extract {file.filename} from the precompiled "
                    f"wheel: {component} is not a directory. Remove it and "
                    "rerun the install.")
        if not file.is_dir() and os.path.isdir(
                destination) and not os.path.islink(destination):
            raise SetupError(
                f"Refusing to extract {file.filename} from the precompiled "
                f"wheel: {destination} is a directory. Remove it and rerun "
                "the install.")

    # The umask can only be read by setting it. A new file gets
    # 0o666 & ~umask, the mode ZipFile.extract's open() would give it.
    umask = os.umask(0)
    os.umask(umask)

    def write_member(wheel: zipfile.ZipFile, file: zipfile.ZipInfo,
                     destination: str) -> None:
        """Write the member file to destination through a temporary file.

        os.replace swaps the new file in, so a file symlink left by a
        TRTLLM_PRECOMPILED_LINK=1 install is replaced instead of written
        through into the build tree it points to, and destination never holds
        a partial file. An existing regular file keeps its mode.
        """
        if file.is_dir():
            prepare_parent(destination)
            return
        parent = os.path.dirname(destination)
        prepare_parent(parent)
        fd, tmp = tempfile.mkstemp(dir=parent, prefix=temp_prefix)
        try:
            with os.fdopen(fd, "wb") as target, wheel.open(file) as source:
                shutil.copyfileobj(source, target)
            try:
                existing = os.lstat(destination)
            except FileNotFoundError:
                existing = None
            if existing is not None and stat.S_ISREG(existing.st_mode):
                mode = stat.S_IMODE(existing.st_mode)
            else:
                mode = 0o666 & ~umask
            os.chmod(tmp, mode)
            os.replace(tmp, destination)
        except BaseException:
            os.unlink(tmp)
            raise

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
        dst_fmha = os.path.join("3rdparty", "fmha_sm100")
        wheel_has_fmha = any(
            file.filename.startswith("fmha_sm100/") for file in wheel.filelist)
        if not wheel_has_fmha:
            raise SetupError(
                f"Precompiled wheel {wheel_path} predates MSA packaging and "
                "does not contain fmha_sm100. Use a precompiled wheel built "
                "with MSA packaging support.")
        dst_nccl_extensions = os.path.join("3rdparty", "nccl_extensions")
        # Select every member and its destination before the first write, so
        # a refused destination leaves the checkout as it was.
        # (member, directory) pairs extracted below 3rdparty, and
        # (member, destination) pairs written into tensorrt_llm.
        to_extract: list[tuple[zipfile.ZipInfo, str]] = []
        to_write: list[tuple[zipfile.ZipInfo, str]] = []
        for file in wheel.filelist:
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
                          for name in ("fmha_sm100", *msa_vllm_packages))):
                to_extract.append((file, "3rdparty"))
                continue

            # NCCL-EP is a top-level namespace package in the wheel. Stage it
            # beneath 3rdparty for package_dir, matching build_wheel.py.
            if file.filename.startswith(("nccl/ep/", "nccl/_extensions/")):
                to_extract.append((file, dst_nccl_extensions))
                continue

            # Skip .py files EXCEPT for generated C++ extension wrappers
            # (deep_gemm, deep_ep, flash_mla Python files are generated during build)
            if file.filename.endswith(".py"):
                allowed_dirs = (
                    "tensorrt_llm/deep_gemm/",
                    "tensorrt_llm/deep_ep/",
                    "tensorrt_llm/flash_mla/",
                )
                if not any(file.filename.startswith(d) for d in allowed_dirs):
                    continue

            if not matches_package_data(file.filename):
                continue
            # The destination is the path ZipFile.extract would use.
            destination = precompiled_wheel_member_path(file.filename)
            check_destination(file, destination)
            to_write.append((file, destination))

        # A file cannot also be the directory of another member, in
        # tensorrt_llm or in a staged 3rdparty tree.
        planned = to_write + [
            (file,
             os.path.join(directory, precompiled_wheel_member_path(
                 file.filename))) for file, directory in to_extract
        ]
        planned_directories: set[str] = set()
        for file, destination in planned:
            directory = destination if file.is_dir() else os.path.dirname(
                destination)
            planned_directories.update(package_components(directory))
        for file, destination in planned:
            if not file.is_dir() and destination in planned_directories:
                raise SetupError(
                    f"Refusing to extract {file.filename} from the precompiled "
                    f"wheel: {destination} is also a directory of other wheel "
                    "members.")

        # VisualGen staging below writes the manifest's libraries into libs,
        # so a libs that cannot hold them is refused here.
        libs = os.path.join("tensorrt_llm", "libs")
        visual_gen_manifest = "tensorrt_llm/libs/visual_gen_native.json"
        has_visual_gen = visual_gen_manifest in wheel.namelist()
        if has_visual_gen:
            check_destination(wheel.getinfo(visual_gen_manifest),
                              os.path.join(libs, "visual_gen_native.json"))

        # The staging roots are replaced below. Refuse one that is neither a
        # directory nor a link before removing any of them.
        staging_roots = (dst_fmha, *(os.path.join("3rdparty", name)
                                     for name in msa_vllm_packages),
                         dst_nccl_extensions)
        for root in staging_roots:
            if os.path.lexists(root) and not os.path.islink(
                    root) and not os.path.isdir(root):
                raise SetupError(
                    "Refusing to extract the precompiled wheel: "
                    f"{root} is not a directory. Remove it and rerun the "
                    "install.")

        if os.path.islink(dst_fmha):
            os.unlink(dst_fmha)
        elif os.path.isdir(dst_fmha):
            shutil.rmtree(dst_fmha)
        for msa_package in msa_vllm_packages:
            dst_msa = os.path.join("3rdparty", msa_package)
            if os.path.islink(dst_msa):
                os.unlink(dst_msa)
            elif os.path.isdir(dst_msa):
                shutil.rmtree(dst_msa)
        if os.path.islink(dst_nccl_extensions):
            os.unlink(dst_nccl_extensions)
        elif os.path.isdir(dst_nccl_extensions):
            shutil.rmtree(dst_nccl_extensions)
        for file, directory in to_extract:
            print(
                f"Extracting and including {file.filename} from precompiled wheel."
            )
            wheel.extract(file, path=directory)
        for file, destination in to_write:
            print(
                f"Extracting and including {file.filename} from precompiled wheel."
            )
            write_member(wheel, file, destination)
        # VisualGen staging writes into libs, or removes stale VisualGen
        # files from a libs directory, so a link there is replaced like the
        # parent of any other member. A libs it does not touch is left as is.
        if has_visual_gen or os.path.isdir(libs):
            prepare_parent(libs)
        stage_visual_gen_native_libs(zipfile.Path(wheel, "tensorrt_llm/libs/"),
                                     Path(libs))


precompiled: str | None = os.getenv("TRTLLM_USE_PRECOMPILED")
precompiled_location: str | None = os.getenv("TRTLLM_PRECOMPILED_LOCATION")
use_precompiled: bool = (precompiled is not None
                         and precompiled != "0") or (precompiled_location
                                                     is not None)

if use_precompiled:
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as tempdir:
        if not precompiled_location:
            version = precompiled if precompiled != "1" else get_version()
            precompiled_location = download_precompiled(tempdir, version)
        extract_from_precompiled(precompiled_location, package_data, tempdir)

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
msa_vllm_package_data = {}
for msa_package, msa_package_patterns in MSA_VLLM_PACKAGES.items():
    if Path("3rdparty", msa_package).is_dir():
        package_dirs[msa_package] = f"3rdparty/{msa_package}"
        packages += [msa_package]
        msa_vllm_package_data[msa_package] = msa_package_patterns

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
        "nccl.ep": ["lib/*.so", "include/**/*"],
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
    ],
    distclass=BinaryDistribution,
    cmdclass={"build_py": BuildPy},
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
        **msa_vllm_package_data,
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
    extras_require={
        "devel": devel_deps + grpc_smg_deps,
        "openengine": [],
        "mx": mx_deps,
        "grpc-smg": grpc_smg_deps,
    },
    zip_safe=True,
    install_requires=required_deps,
    dependency_links=
    extra_URLs,  # Warning: Dependency links support has been dropped by pip 19.0
    python_requires=">=3.12, <4",
    project_urls=get_project_urls())
