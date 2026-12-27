#!/bin/bash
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

set -euo pipefail

have_headers=false
have_library=false
if printf '#include <gdrapi.h>\n' | cc -E -x c - >/dev/null 2>&1; then
    have_headers=true
fi
if ldconfig -p | grep 'libgdrapi\.so\.2 ' >/dev/null; then
    have_library=true
fi
if ${have_headers} && ${have_library}; then
    echo "GDRCOPY_EXISTING_PRESERVED=1"
    exit 0
fi
if ${have_headers} || ${have_library}; then
    echo "Incomplete GDRCopy installation; refusing to overwrite existing files." >&2
    exit 1
fi

. /etc/os-release
# Match GDRCopy in the NGC PyTorch base images.
GDRCOPY_VERSION=2.5.1
ARCH=$(uname -m)
# TODO: Add an internal CI mirror after verifying the pinned 2.5.1 DEB/RPM packages.
DOWNLOAD_ROOT="https://developer.download.nvidia.com/compute/redist/gdrcopy/CUDA%2013.0"
WORK_DIR=$(mktemp -d)
trap 'rm -rf "${WORK_DIR}"' EXIT
cd "${WORK_DIR}"

download() {
    curl --connect-timeout 30 --max-time 300 --retry 3 --retry-delay 2 \
        -fsSL "${DOWNLOAD_ROOT}/$1" -o "${1##*/}"
    sha256sum "${1##*/}"
}

case "${ID}:${VERSION_ID}:${ARCH}" in
    ubuntu:22.04:x86_64|ubuntu:24.04:x86_64)
        package="libgdrapi_${GDRCOPY_VERSION}-1_amd64.Ubuntu${VERSION_ID/./_}.deb"
        download "ubuntu${VERSION_ID/./_}/x64/${package}"
        dpkg -i "${package}"
        ;;
    ubuntu:22.04:aarch64|ubuntu:24.04:aarch64)
        package="libgdrapi_${GDRCOPY_VERSION}-1_arm64.Ubuntu${VERSION_ID/./_}.deb"
        download "ubuntu${VERSION_ID/./_}/aarch64/${package}"
        dpkg -i "${package}"
        ;;
    ubuntu:26.04:x86_64)
        # GDRCopy has no Ubuntu 26.04 package; install the Ubuntu 24.04 one.
        package="libgdrapi_${GDRCOPY_VERSION}-1_amd64.Ubuntu24_04.deb"
        download "ubuntu24_04/x64/${package}"
        dpkg -i "${package}"
        ;;
    ubuntu:26.04:aarch64)
        # GDRCopy ${GDRCOPY_VERSION} has no Ubuntu 26.04 package; install the Ubuntu 24.04 one.
        package="libgdrapi_${GDRCOPY_VERSION}-1_arm64.Ubuntu24_04.deb"
        download "ubuntu24_04/aarch64/${package}"
        dpkg -i "${package}"
        ;;
    rocky:8*:x86_64)
        runtime="gdrcopy-${GDRCOPY_VERSION}-1.el8.x86_64.rpm"
        development="gdrcopy-devel-${GDRCOPY_VERSION}-1.el8.noarch.rpm"
        download "rhel8/x64/${runtime}"
        download "rhel8/x64/${development}"
        rpm -qp --requires "${runtime}" "${development}"
        dnf install -y "./${runtime}" "./${development}"
        ;;
    *)
        echo "No GDRCopy ${GDRCOPY_VERSION} package selected for ${ID} ${VERSION_ID} ${ARCH}." >&2
        exit 1
        ;;
esac
ldconfig
printf '#include <gdrapi.h>\n' | cc -E -x c - >/dev/null
ldconfig -p | grep 'libgdrapi\.so\.2 '
echo "GDRCOPY_USERSPACE_INSTALLED=${GDRCOPY_VERSION}"
