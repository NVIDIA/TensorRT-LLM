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

import argparse
import json
import os
import shlex
import subprocess
import sys
import sysconfig

import requests

# Standalone script: ran directly via `python3 check_pip_install.py`, so won't
# get pythonpath added by pytest. Deliberately not named test_*, so pytest
# never collects it and this entry cannot reach the pytest process.
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.llm_data import llm_models_root  # noqa: E402


def get_expected_license_files():
    """Get expected license files based on platform architecture.

    Returns both the required LICENSE file and valid attribution file options.
    The wheel may contain either auto-generated ATTRIBUTIONS.md or
    platform-specific hard-coded attribution files.
    """
    platform_tag = sysconfig.get_platform()

    # LICENSE is always required
    required = ["LICENSE"]

    # Valid attribution files: auto-generated or platform-specific hard-coded
    if "x86_64" in platform_tag:
        valid_attributions = ["ATTRIBUTIONS.md", "ATTRIBUTIONS-CPP-x86_64.md"]
    elif "arm64" in platform_tag or "aarch64" in platform_tag:
        valid_attributions = ["ATTRIBUTIONS.md", "ATTRIBUTIONS-CPP-aarch64.md"]
    else:
        raise RuntimeError(f"Unrecognized CPU architecture: {platform_tag}")

    return required, valid_attributions


def verify_license_files():
    """Verify that the correct license files are packaged.

    Checks for required files (LICENSE) and ensures at least one valid
    attribution file is present (either auto-generated or hard-coded).
    """
    required_files, valid_attributions = get_expected_license_files()

    result = subprocess.run(
        'python3 -c "from importlib.metadata import distribution; '
        'import os; '
        'dist_path = distribution(\'tensorrt_llm\')._path; '
        'print(dist_path); '
        'license_dir = os.path.join(dist_path, \'licenses\'); '
        'print(license_dir); '
        'files = os.listdir(license_dir) if os.path.exists(license_dir) else []; '
        'print(f\'Found: {files}\'); '
        'import json; print(json.dumps(files))"',
        shell=True,
        capture_output=True,
        text=True,
        timeout=60)

    if result.returncode != 0:
        print("ERROR: License files check failed!")
        print(result.stdout)
        print(result.stderr)
        exit(1)

    # Parse the output to get the list of files
    output_lines = result.stdout.strip().split('\n')
    try:
        found_files = json.loads(output_lines[-1])
    except (json.JSONDecodeError, IndexError):
        print("ERROR: Could not parse license files from output!")
        print(result.stdout)
        exit(1)

    # Check required files are present
    missing_required = [f for f in required_files if f not in found_files]
    if missing_required:
        print(f"ERROR: Missing required license files: {missing_required}")
        print(f"Found: {found_files}")
        exit(1)

    # Check that at least one valid attribution file is present
    found_attributions = [f for f in found_files if f in valid_attributions]
    if not found_attributions:
        print("ERROR: No valid attribution file found!")
        print(f"Expected one of: {valid_attributions}")
        print(f"Found: {found_files}")
        exit(1)

    # Check for unexpected files (not required and not valid attributions)
    all_valid = set(required_files + valid_attributions)
    unexpected = [f for f in found_files if f not in all_valid]
    if unexpected:
        print(f"WARNING: Unexpected license files found: {unexpected}")

    verified_files = required_files + found_attributions
    print(f"✓ License files verified: {', '.join(verified_files)}")


def verify_openengine_distribution() -> None:
    """Verify the installed wheel's OpenEngine metadata and static payload."""
    from importlib.metadata import distribution

    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    dist = distribution("tensorrt_llm")
    provided_extras = set(dist.metadata.get_all("Provides-Extra") or ())
    expected_requirements = {"grpc-smg": Requirement("smg-grpc-proto>=0.4.2")}
    missing_extras = {"grpc-smg", "openengine"} - provided_extras
    if missing_extras:
        raise RuntimeError("Missing TensorRT-LLM wheel extras: " +
                           ", ".join(sorted(missing_extras)))

    requirements = [Requirement(raw) for raw in (dist.requires or ())]
    for extra, expected in expected_requirements.items():
        declared = any(
            canonicalize_name(requirement.name) == canonicalize_name(
                expected.name) and requirement.specifier == expected.specifier
            and requirement.marker is not None
            and requirement.marker.evaluate({"extra": extra})
            for requirement in requirements)
        if not declared:
            raise RuntimeError(
                f"Wheel extra {extra!r} does not declare {expected}")

    for expected_grpc in (Requirement("grpcio>=1.73.1,<2"),
                          Requirement("grpcio-health-checking>=1.73.1,<1.82")):
        grpc_declared = any(
            canonicalize_name(requirement.name) == canonicalize_name(
                expected_grpc.name) and requirement.specifier ==
            expected_grpc.specifier and requirement.marker is None
            for requirement in requirements)
        if not grpc_declared:
            raise RuntimeError(
                f"TensorRT-LLM does not declare base requirement {expected_grpc}"
            )

    proto_names = (
        "encoded_media",
        "encoding",
        "error",
        "generation",
        "kv",
        "lifecycle",
        "lora",
        "model",
        "openengine",
        "server",
    )
    expected_files = {
        "tensorrt_llm/grpc/openengine/_generated/__init__.py",
        *(f"tensorrt_llm/grpc/openengine/_generated/{name}_pb2.py"
          for name in proto_names),
        *(f"tensorrt_llm/grpc/openengine/_generated/{name}_pb2.pyi"
          for name in proto_names),
        "tensorrt_llm/grpc/openengine/_generated/openengine_pb2_grpc.py",
        "tensorrt_llm/grpc/openengine/_generated/encoder_transfer_pb2.py",
        "tensorrt_llm/grpc/openengine/_generated/encoder_transfer_pb2.pyi",
        "tensorrt_llm/grpc/openengine/_generated/encoder_transfer_pb2_grpc.py",
        "tensorrt_llm/grpc/openengine/proto/manifest.json",
        "tensorrt_llm/grpc/openengine/proto/trtllm/openengine/v1/encoder_transfer.proto",
        *(f"tensorrt_llm/grpc/openengine/proto/openengine/v1/{name}.proto"
          for name in proto_names),
    }
    installed_files = {str(path) for path in (dist.files or ())}
    missing_files = expected_files - installed_files
    if missing_files:
        raise RuntimeError("Missing OpenEngine wheel files: " +
                           ", ".join(sorted(missing_files)))

    print("✓ OpenEngine wheel metadata and static payload verified")


def get_cpython_version():
    python_version = sys.version_info[:]
    assert python_version[0] == 3
    assert python_version[1] in [12, 14]
    return "cp{}{}".format(python_version[0], python_version[1])


URL_SCHEMES = ("http://", "https://")


def get_wheel_url(wheel_path, version_local, cpython_version):
    """Get the wheel that wheel_path names.

    Returns the absolute path of a local wheel file, or the direct wheel URL
    for a wheel given by URL (directory listing or direct URL).
    """
    if not wheel_path.startswith(URL_SCHEMES):
        if os.path.isfile(wheel_path):
            return os.path.abspath(wheel_path)
        if os.path.isabs(wheel_path):
            print(f"Fail to find the wheel file {wheel_path}")
            exit(1)
        wheel_path = "https://" + wheel_path

    if wheel_path.endswith(".whl"):
        return wheel_path

    res = requests.get(wheel_path)
    if res.status_code != 200:
        print(f"Fail to get the result of {wheel_path}")
        exit(1)
    wheel_name = None
    for line in res.text.split("\n"):
        if not line.startswith('<a href="'):
            continue
        filename = line.split('"')[1]
        if not filename.endswith(".whl"):
            continue
        try:
            from packaging.utils import parse_wheel_filename
            name, ver, build, tags = parse_wheel_filename(filename)
        except Exception as e:
            print(f"error: {e}")
            continue
        if name != "tensorrt-llm":
            continue
        if not ver.local and not version_local:
            pass
        elif ver.local == version_local or ver.local and version_local and ver.local.startswith(
                version_local):
            pass
        else:
            continue

        (tag, ) = tags
        if tag.abi != cpython_version or tag.interpreter != cpython_version:
            continue
        wheel_name = filename
        break
    if not wheel_name:
        print(f"Fail to get the wheel name of {wheel_path}")
        exit(1)
    if wheel_path[-1] == "/":
        wheel_path = wheel_path[:-1]
    return f"{wheel_path}/{wheel_name}"


def is_local_wheel(wheel):
    """Whether get_wheel_url returned a local file rather than a URL."""
    return not wheel.startswith(URL_SCHEMES)


def download_wheel(args):
    """Download a wheel given by URL into the working directory.

    A local wheel file is used where it is: nothing is downloaded, and no
    wheel is removed from the working directory.

    Returns:
        The absolute path of the local wheel file, or None when the wheel was
        downloaded.
    """
    wheel_url = get_wheel_url(args.wheel_path, args.version_local,
                              args.cpython_version)
    if is_local_wheel(wheel_url):
        return wheel_url
    subprocess.check_call("rm *.whl || true", shell=True)
    subprocess.check_call(f"apt-get install -y wget && wget -q {wheel_url}",
                          shell=True)
    return None


def get_torch_constraint_file(constraint_dir="."):
    """Create a torch constraint file if torch is already installed.

    This prevents pip from changing the pre-installed PyTorch version,
    which could cause ABI incompatibility issues.

    Args:
        constraint_dir: Directory to create the constraint file in.

    Returns:
        Path to constraint file if torch is installed, None otherwise.
    """
    try:
        torch_version_result = subprocess.run(
            ['python3', '-c', 'import torch; print(torch.__version__)'],
            capture_output=True,
            text=True,
            check=True,
            timeout=60)
        torch_version = torch_version_result.stdout.strip()
        if torch_version:
            print(f"Found installed torch version: {torch_version}")
            # Strip the local version label (e.g. +5aff3928d8.nv26.05) so the
            # constraint satisfies PEP 440 ordered-comparison specifiers like
            # ">=2.12.0a0,<=2.13.0a0" — local versions are excluded from such
            # comparisons and would cause a pip conflict.
            from packaging.version import Version
            torch_version_public = Version(torch_version).public
            constraint_file = os.path.join(constraint_dir,
                                           "torch-constraint.txt")
            with open(constraint_file, "w") as f:
                f.write(f"torch=={torch_version_public}\n")
            print(f"Created {constraint_file} to constrain torch version "
                  f"(public: {torch_version_public}, full: {torch_version}).")
            return constraint_file
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("Torch is not installed. Proceeding without constraint.")
    return None


def install_tensorrt_llm(wheel_file=None):
    """Install the tensorrt_llm wheel with torch version constraint.

    Args:
        wheel_file: Absolute path of the wheel to install. When None, the
            wheel downloaded into the working directory is installed.
    """
    print("##########  Install tensorrt_llm package  ##########")

    wheel = shlex.quote(wheel_file) if wheel_file else "tensorrt_llm-*.whl"
    install_command = f"pip3 install {wheel}"
    constraint_file = get_torch_constraint_file()
    if constraint_file:
        install_command += f" -c {constraint_file}"

    print(f"Executing command: {install_command}")
    subprocess.check_call(install_command, shell=True)


def create_link_for_models():
    models_root = llm_models_root()
    if not models_root.exists():
        print(f"ERROR: Models root {models_root} does not exist")
        exit(1)
    src_dst_dict = {
        # Qwen3-0.6B
        f"{models_root}/Qwen3/Qwen3-0.6B": f"{os.getcwd()}/Qwen3/Qwen3-0.6B",
    }
    # quickstart_example.py loads TinyLlama by its Hugging Face name; this local
    # copy, where the models root has one, keeps it from being downloaded.
    tinyllama = f"{models_root}/llama-models-v2/TinyLlama-1.1B-Chat-v1.0"
    if os.path.isdir(tinyllama):
        link = os.path.join(os.getcwd(), "TinyLlama",
                            "TinyLlama-1.1B-Chat-v1.0")
        src_dst_dict[tinyllama] = link

    for src, dst in src_dst_dict.items():
        if not os.path.islink(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.symlink(src, dst, target_is_directory=True)


def run_sanity_check(examples_path="../../examples"):
    """Run sanity checks after installation."""
    print("##########  Test import tensorrt_llm  ##########")
    subprocess.check_call(
        'python3 -c "import tensorrt_llm; print(tensorrt_llm.__version__)"',
        shell=True)
    print("##########  Verify license files  ##########")
    verify_license_files()

    print("##########  Create link for models  ##########")
    create_link_for_models()

    print("##########  Test quickstart example  ##########")
    subprocess.check_call(
        f"python3 {examples_path}/llm-api/quickstart_example.py", shell=True)


def install_system_libs():
    """Install required system libraries for tensorrt_llm."""
    print("##########  Install required system libs  ##########")
    if not os.path.exists("/usr/local/mpi/bin/mpicc"):
        subprocess.check_call("apt-get -y install libopenmpi-dev", shell=True)

    subprocess.check_call("apt-get -y install libzmq3-dev", shell=True)
    subprocess.check_call("apt-get -y install python3-pip python3-dev",
                          shell=True)
    subprocess.check_call("pip3 install --ignore-installed pip || true",
                          shell=True)
    subprocess.check_call("pip3 install --ignore-installed setuptools || true",
                          shell=True)
    subprocess.check_call("pip3 install --ignore-installed wheel || true",
                          shell=True)


def test_pip_install(args):
    install_system_libs()

    install_tensorrt_llm(download_wheel(args))

    verify_openengine_distribution()
    run_sanity_check()


def test_python_builds(args):
    """Test Python builds using precompiled wheel (sanity check only).

    This test verifies the TRTLLM_PRECOMPILED_LOCATION workflow:
    1. Install required system libs
    2. Use precompiled wheel (URL or local file) to extract C++ bindings
    3. Build Python-only wheel (editable install with torch constraint)
    4. Verify installation works correctly
    5. Run quickstart example
    6. Clean up editable install to leave env in clean state
    """
    print("##########  Python Builds Test  ##########")

    install_system_libs()

    wheel_url = get_wheel_url(args.wheel_path, args.version_local,
                              args.cpython_version)
    print(f"Using precompiled wheel: {wheel_url}")

    repo_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", ".."))
    print(f"Repository root: {repo_root}")

    # Uninstall existing tensorrt_llm to test fresh editable install
    subprocess.run("pip3 uninstall -y tensorrt_llm",
                   shell=True,
                   check=False,
                   timeout=300)

    print("##########  Install with TRTLLM_PRECOMPILED_LOCATION  ##########")
    env = os.environ.copy()
    env["TRTLLM_PRECOMPILED_LOCATION"] = wheel_url

    install_cmd = ["pip3", "install", "-e", ".", "-v"]
    constraint_file = get_torch_constraint_file(repo_root)
    if constraint_file:
        install_cmd.extend(["-c", constraint_file])

    subprocess.check_call(install_cmd, cwd=repo_root, env=env)
    run_sanity_check(examples_path=f"{repo_root}/examples")

    # Clean up: uninstall editable install to leave env in clean state
    print("##########  Clean up editable install  ##########")
    subprocess.run("pip3 uninstall -y tensorrt_llm",
                   shell=True,
                   check=False,
                   timeout=300)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check Pip Install")
    parser.add_argument("--wheel_path",
                        type=str,
                        required=True,
                        help="The wheel to check: a local wheel file, or the "
                        "URL of a wheel or of a directory listing with it")
    parser.add_argument("--version_local",
                        type=str,
                        required=False,
                        help="The local version prefix. e.g. ngcpytorch")
    parser.add_argument("--cpython_version",
                        type=str,
                        default=get_cpython_version(),
                        help="The CPython version. e.g. cp312")
    args = parser.parse_args()
    test_python_builds(args)
    test_pip_install(args)
