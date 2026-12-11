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
"""Apply the launch permit's node-specific GPU assignment before starting an MPI rank."""

import base64
import json
import os
import socket
import subprocess
import sys


def main() -> None:
    layout = json.loads(base64.urlsafe_b64decode(sys.argv[1]))
    hosts = {socket.gethostname(), socket.getfqdn()}
    if "SLURMD_NODENAME" in os.environ:
        hosts.add(os.environ["SLURMD_NODENAME"])
    hosts.update(host.split(".", 1)[0] for host in tuple(hosts))
    if len(layout) == 1:
        hosts.add("localhost")
    matches = hosts.intersection(layout)
    if len(matches) != 1:
        raise SystemExit(f"Cannot identify this rank's assigned GPUs on {socket.gethostname()}")
    devices = layout[matches.pop()]
    visible = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True, timeout=10
    ).splitlines()
    if missing := set(devices).difference(visible):
        raise SystemExit(f"Rank did not receive its allocated physical GPUs: {sorted(missing)}")
    os.environ.update(
        CUDA_VISIBLE_DEVICES=",".join(devices),
        TRTLLM_STANDBY_ROLE="standby",
        TRTLLM_STANDBY_LAUNCH_ID=sys.argv[2],
    )
    command = sys.argv[3:]
    os.execvpe(command[0], command, os.environ)


if __name__ == "__main__":
    main()
