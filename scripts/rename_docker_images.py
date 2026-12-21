#!/usr/bin/env python3
# Copyright (c) 2025-2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse as _ap
import base64
import datetime as _dt
import json
import netrc
import os
import pathlib as _pl
import subprocess as _sp
from urllib.parse import quote
from urllib.request import Request, urlopen

CURRENT_TAG_FILE = "current_image_tags.properties"
IMAGE_MAPPING = {
    "LLM_DOCKER_IMAGE":
    "artifactory.nvidia.com/sw-tensorrt-llm-docker-local/tensorrt-llm-staging/__stage__:x86_64-__stage__-torch_skip",
    "LLM_SBSA_DOCKER_IMAGE":
    "artifactory.nvidia.com/sw-tensorrt-llm-docker-local/tensorrt-llm-staging/__stage__:sbsa-__stage__-torch_skip",
    "LLM_SBSA_WHEEL_DOCKER_IMAGE":
    "artifactory.nvidia.com/sw-tensorrt-llm-docker-local/tensorrt-llm-staging/__stage__:sbsa-ubuntu24-torch_skip-py312",
    "LLM_SBSA_WHEEL_PY314_DOCKER_IMAGE":
    "artifactory.nvidia.com/sw-tensorrt-llm-docker-local/tensorrt-llm-staging/__stage__:sbsa-ubuntu26-torch_skip-py314",
    "LLM_ROCKYLINUX8_PY312_DOCKER_IMAGE":
    "artifactory.nvidia.com/sw-tensorrt-llm-docker-local/tensorrt-llm-staging/__stage__:x86_64-rockylinux8-torch_skip-py312",
    "LLM_ROCKYLINUX8_PY314_DOCKER_IMAGE":
    "artifactory.nvidia.com/sw-tensorrt-llm-docker-local/tensorrt-llm-staging/__stage__:x86_64-rockylinux8-torch_skip-py314",
}


def parse_arguments() -> _ap.Namespace:
    parser = _ap.ArgumentParser(
        description="Retag Docker images using the Artifactory API by default.",
        epilog="API authentication: set ARTIFACTORY_TOKEN to an access token, "
        "or configure credentials for the registry host in ~/.netrc. "
        "With --use-docker, authenticate using docker login.")
    parser.add_argument(
        'src_build_id',
        type=int,
        help="The name of the source build id release the Docker image.")
    parser.add_argument(
        'dst_mr',
        type=int,
        help="The number of the merge request for the destination image.")
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help="Simulate the rename process without making any changes.")
    parser.add_argument(
        '--use-docker',
        action='store_true',
        help="Pull, tag and push images locally with Docker instead of using "
        "the Artifactory API.")
    parser.add_argument(
        "--timestamp",
        type=str,
        required=False,
        help="The timestamp to use for the destination image name.")
    parser.add_argument(
        "--stage",
        type=str,
        required=False,
        default="tritondevel",
        help=
        "The new stage part of the destination image name (default: tritondevel)."
    )
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "--commit",
        type=str,
        default=None,
        help=
        "GitHub mode: short commit SHA embedded in the source image tag (default: `git rev-parse --short HEAD`)."
    )
    source_group.add_argument(
        "--src-branch",
        dest="src_branch",
        type=str,
        default=None,
        help="GitLab mode: source branch name embedded in the source image tag. "
        "When set, the tag is built as `<prefix>-<src_branch>-<src_build_id>` instead of the GitHub-PR layout."
    )
    return parser.parse_args()


def get_current_timestamp() -> str:
    """Get the current timestamp in YYYYMMDDhhmm format."""
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%d%H%M")


def get_current_commit() -> str:
    """Return the 7-char short SHA of the current git HEAD."""
    return _sp.run(["git", "rev-parse", "--short=7", "HEAD"],
                   check=True,
                   text=True,
                   capture_output=True).stdout.strip()[:7]


def run_shell_command(command: str, dry_run: bool) -> None:
    """Run a shell command and display its output.

    Args:
        command (str): The shell command to execute.
    """
    print(command)
    if not dry_run:
        _sp.run(command, shell=True, check=True, text=True)


def _split_image(image: str) -> tuple[str, str, str, str]:
    """Split an explicitly tagged image into registry, repo key, name and tag."""
    registry, repo_key, image_tag = image.split("/", 2)
    name, tag = image_tag.rsplit(":", 1)
    if not all((registry, repo_key, name, tag)) or "@" in image:
        raise ValueError(f"Expected a tagged Artifactory image: {image}")
    return registry, repo_key, name, tag


def retag_image(src_image: str, dst_image: str, dry_run: bool) -> None:
    """Copy an image to a new name and tag using Artifactory Docker promotion.

    Args:
        src_image: Fully qualified source image with an explicit tag.
        dst_image: Fully qualified destination image on the same registry.
        dry_run: Print the request without contacting Artifactory.
    """
    registry, src_repo, src_name, src_tag = _split_image(src_image)
    dst_registry, dst_repo, dst_name, dst_tag = _split_image(dst_image)
    if registry != dst_registry:
        raise ValueError("Artifactory promotion requires the same registry")
    url = (f"https://{registry}/artifactory/api/docker/"
           f"{quote(src_repo, safe='')}/v2/promote")
    payload = {
        "targetRepo": dst_repo,
        "dockerRepository": src_name,
        "targetDockerRepository": dst_name,
        "tag": src_tag,
        "targetTag": dst_tag,
        "copy": True,
    }
    print(f"POST {url} {json.dumps(payload)}")
    if dry_run:
        return

    headers = {"Content-Type": "application/json"}
    token = os.environ.get("ARTIFACTORY_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    else:
        try:
            credentials = netrc.netrc().authenticators(registry)
        except FileNotFoundError:
            credentials = None
        if credentials is None:
            raise ValueError("Set ARTIFACTORY_TOKEN or configure ~/.netrc "
                             f"credentials for {registry}")
        login, _, password = credentials
        encoded = base64.b64encode(f"{login}:{password}".encode()).decode()
        headers["Authorization"] = f"Basic {encoded}"

    request = Request(url,
                      data=json.dumps(payload).encode(),
                      headers=headers,
                      method="POST")
    with urlopen(request, timeout=300) as response:
        print(f"Retagged {src_image} -> {dst_image}: HTTP {response.status}")


def find_script_directory() -> _pl.Path:
    """Find the directory containing this Python script.

    Returns:
        str: The absolute path of the script's directory.
    """
    return _pl.Path(__file__).resolve().parent


def extract_line_after_prefix(file_path: _pl.Path, prefix: str) -> str | None:
    """
    Extracts the line starting with a certain prefix from the given file.

    Args:
        file_path (Path): Path to the file.
        prefix (str): Prefix to search for.

    Returns:
        str: The line starting with the prefix, or None if no such line exists.
    """
    with open(file_path, 'r') as file:
        for line in file:
            if line.startswith(prefix):
                return line[len(prefix):].strip()
    return None


def image_prefix(full_image_name: str) -> str:
    """
    Extracts the image prefix from a full image name.
    Args:
        full_image_name (str): Full image name.

    Returns:
        str: Image prefix.
    """
    dash = '-'
    last_index = full_image_name.rfind(dash)  # Find the last occurrence
    if last_index == -1:
        raise ValueError("Invalid image name format")
    second_last_index = full_image_name.rfind(
        dash, 0, last_index)  # Look for the next occurrence before the last
    if second_last_index == -1:
        raise ValueError("Invalid image name format")
    return full_image_name[:second_last_index]


def replace_text_between_dashes(input_string: str, dash_idx: int,
                                replacement: str) -> str:
    """
    Replace the text between the third and second '-' from the back in a string.

    Args:
        input_string (str): Original string.
        dash_idx (int): Index of the dash to start replacing (from the back).
        replacement (str): Replacement text.

    Returns:
        str: Updated string with the replacement applied.

    Raises:
        ValueError: If the input string does not have at least three dashes.
    """
    dash_indices = [i for i, char in enumerate(input_string) if char == '-']
    if len(dash_indices) < dash_idx:
        raise ValueError(f"Input string must have at least {dash_idx} dashes.")

    # Find the indices of third and second last dashes
    start_dash_idx = dash_indices[-dash_idx]
    stop_dash_idx = dash_indices[-dash_idx + 1]

    # Replace the segment between the dashes
    updated_string = (input_string[:start_dash_idx + 1] + replacement +
                      input_string[stop_dash_idx:])
    return updated_string


def find_and_replace_in_files(directory, file_extension: str,
                              search_string: str, replace_string: str,
                              dry_run: bool) -> None:
    """
    Perform find-and-replace in all files within a directory tree matching a specific extension.

    Args:
        directory (str or PathLike): Root directory of the search.
        file_extension (str): File extension to filter (e.g., ".txt").
        search_string (str): String to search for.
        replace_string (str): String to replace the search string with.
        dry_run (bool): Whether to perform the find-and-replace operation or not.
    """
    for root, _, files in os.walk(directory):
        for file in files:
            if file.endswith(file_extension):
                file_path = os.path.join(root, file)
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()

                # Replace strings in file content
                updated_content = content.replace(search_string, replace_string)
                if content != updated_content:
                    print(f"Updating {file_path}")
                    if not dry_run:
                        with open(file_path, "w", encoding="utf-8") as f:
                            f.write(updated_content)


def rename_images(*,
                  src_build_id: int,
                  dst_mr: int,
                  stage: str,
                  commit: str | None = None,
                  src_branch: str | None = None,
                  timestamp: str | None = None,
                  dry_run: bool = False,
                  use_docker: bool = False) -> None:
    if src_branch is not None:
        src_branch_sanitized = src_branch.replace("/", "_")
        src_suffix = f"{src_branch_sanitized}-{src_build_id}"
        print(
            f"Renaming images (GitLab mode) from branch {src_branch} build id {src_build_id} to MR {dst_mr}"
        )
    else:
        commit = (commit or get_current_commit())[:7]
        src_suffix = f"{commit}-github-pr-{dst_mr}-{src_build_id}"
        print(
            f"Renaming images (GitHub mode) at commit {commit} build id {src_build_id} to MR {dst_mr}"
        )
    if dry_run:
        print("Dry-run mode enabled. No actual changes will be made.")
    else:
        print("Renaming images...")

    timestamp = timestamp or get_current_timestamp()
    base_dir = find_script_directory().parent
    current_tags_path = base_dir / "jenkins" / CURRENT_TAG_FILE

    for dst_key, src_pattern in IMAGE_MAPPING.items():
        print(f"Processing {dst_key} ...")
        src_image = f"{src_pattern}-{src_suffix}".replace("__stage__", stage)
        dst_image_old = extract_line_after_prefix(current_tags_path,
                                                  dst_key + "=").strip('"')
        dst_image = replace_text_between_dashes(
            f"{image_prefix(dst_image_old)}-{timestamp}-{dst_mr}", 3, stage)

        if use_docker:
            platform = "linux/arm64" if "SBSA" in dst_key else "linux/amd64"
            run_shell_command(f"docker pull --platform {platform} {src_image}",
                              dry_run)
            run_shell_command(f"docker tag {src_image} {dst_image}", dry_run)
            run_shell_command(f"docker push {dst_image}", dry_run)
        else:
            retag_image(src_image, dst_image, dry_run)
        find_and_replace_in_files(current_tags_path.parent,
                                  current_tags_path.name, dst_image_old,
                                  dst_image, dry_run)


def main() -> None:
    args = parse_arguments()
    rename_images(**vars(args))


if __name__ == "__main__":
    main()
