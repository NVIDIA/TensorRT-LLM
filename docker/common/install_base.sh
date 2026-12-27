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

set -ex

GITHUB_URL="https://github.com"
if [ -n "${GITHUB_MIRROR}" ]; then
    GITHUB_URL=${GITHUB_MIRROR}
    export PIP_INDEX_URL="https://artifactory.nvidia.com/artifactory/api/pypi/pypi-remote/simple"
fi

if [ -n "${GITHUB_MIRROR}" ]; then
  BOOST_URL="https://artifactory.nvidia.com/artifactory/sw-dl-triton-generic-local/triton/ci-cd/binaries/boost/1.80.0/boost_1_80_0.tar.gz"
else
  BOOST_URL="https://archives.boost.io/release/1.80.0/source/boost_1_80_0.tar.gz"
fi

install_boost() {
  # Install boost version >= 1.78 for boost::span
  # Current libboost-dev apt packages are < 1.78, so install from tar.gz
  wget --no-verbose --retry-connrefused --timeout=180 --tries=10 --continue -O /tmp/boost.tar.gz ${BOOST_URL} \
    && tar xzf /tmp/boost.tar.gz -C /tmp \
    && mv /tmp/boost_1_80_0/boost /usr/include/boost \
    && rm -rf /tmp/boost_1_80_0 /tmp/boost.tar.gz
}

set_bash_env() {
  # The wrapper installed at `ENV` sources this original file with xtrace disabled.
  local original_sh_env="${TRTLLM_ORIGINAL_SH_ENV:-${ENV}}"
  if [ ! -f "${BASH_ENV}" ]; then
    touch "${BASH_ENV}"
  fi
  # In the existing base images, as long as `ENV` is set, it will be enabled by `BASH_ENV`.
  if [ ! -f "${original_sh_env}" ]; then
    touch "${original_sh_env}"
    (echo "test -f \"${ENV}\" && source \"${ENV}\"" && cat "${BASH_ENV}") > /tmp/shinit_f
    mv /tmp/shinit_f "${BASH_ENV}"
  fi
}

cleanup() {
  # Clean up apt/dnf cache.
  # NOTE: When this script runs under a BuildKit RUN with cache mounts on
  # /var/cache/apt and /var/lib/apt (see docker/Dockerfile.multi), `apt-get
  # clean` and `rm -rf /var/lib/apt/lists/*` operate on the persistent cache
  # mount rather than the image layer, so they would wipe the cache between
  # builds. The mount itself ensures these paths are not baked into the
  # layer, so skipping the apt cleanup here keeps the image size unchanged
  # while preserving the cache for incremental rebuilds.
  if [ -f /etc/debian_version ]; then
    echo "Removing python3-pygments from Ubuntu..."
    apt-get remove -y python3-pygments || true
    apt-get autoremove -y || true
  elif [ -f /etc/redhat-release ]; then
    echo "Removing python3-pygments from Rocky Linux..."
    dnf remove -y python3-pygments || true
    dnf clean all
    rm -rf /var/cache/dnf
  fi

  # Clean up temporary files
  rm -rf /tmp/* /var/tmp/*

  # pip's wheel cache lives at /root/.cache/pip, which is also a BuildKit
  # cache mount in the devel stage. `pip3 cache purge` would empty that
  # mount; rely on the mount lifecycle instead.

  # Clean up documentation
  rm -rf /usr/share/doc/* /usr/share/man/* /usr/share/info/*

  # Clean up locale files
  find /usr/share/locale -maxdepth 1 -mindepth 1 -type d ! -name 'en*' -exec rm -rf {} +
}

init_ubuntu() {
  apt-get update
  # Packages only needed by CI/dev images; NGC release images (IS_NGC_RELEASE=1, set by the
  # NGC release build in jenkins/BuildDockerImage.groovy) skip them.
  local ci_only_packages=()
  if [ "${IS_NGC_RELEASE:-0}" != "1" ]; then
    ci_only_packages+=(
      git-lfs
    )
  fi
  # Packages whose name carries a version that differs between Ubuntu releases.
  local version_id
  version_id=$(grep -oP '(?<=^VERSION_ID=).+' /etc/os-release | tr -d '"')
  local libstdcxx_dev_package="libstdc++-14-dev"
  local libapt_pkg_package="libapt-pkg6.0t64"
  local openmpi_fortran_packages=()
  local apt_owned_python_packages=()
  if [ "${version_id}" = "26.04" ]; then
    libstdcxx_dev_package="libstdc++-15-dev"
    libapt_pkg_package="libapt-pkg7.0"
    # libopenmpi-dev accepts one of several Fortran compilers and apt picks gfortran-16, which
    # installs GCC 16 beside the default GCC 15. Naming gfortran-15 keeps a single GCC.
    openmpi_fortran_packages+=(gfortran-15)
    # python3-pip depends on python3-wheel, which depends on python3-packaging. pip cannot
    # replace that copy, so a requirement that needs a newer packaging fails to install.
    apt_owned_python_packages+=(packaging)
  fi
  apt-get install -y --no-install-recommends \
    libtool \
    autoconf \
    automake \
    pkg-config \
    ccache \
    gdb \
    "${ci_only_packages[@]}" \
    clang \
    graphviz \
    lld \
    llvm \
    libclang-rt-dev \
    "${libstdcxx_dev_package}" \
    libnuma1 \
    libnuma-dev \
    python3-dev \
    python3-pip \
    python-is-python3 \
    wget \
    pigz \
    libzmq3-dev \
    libssl3t64 \
    openssl \
    apt \
    apt-utils \
    libbrotli1 \
    "${libapt_pkg_package}"
  if ! command -v mpirun &> /dev/null; then
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      "${openmpi_fortran_packages[@]}" \
      openmpi-bin \
      libopenmpi-dev
  fi
  if [ "${version_id}" = "26.04" ]; then
    # On Ubuntu 26.04, libstdc++-13-dev ships a standalone GCC 13 libstdc++.so
    # without CXXABI_1.3.15. Point it to the system libstdc++.so.6 so g++-13 can
    # link against system C++ shared libraries built with GCC 15.
    local multiarch
    multiarch="$(uname -m)-linux-gnu"
    local gcc13_libstdcxx="/usr/lib/gcc/${multiarch}/13/libstdc++.so"
    if [ -f "${gcc13_libstdcxx}" ] && [ ! -L "${gcc13_libstdcxx}" ] && [ -e "/usr/lib/${multiarch}/libstdc++.so.6" ]; then
      ln -sf "../../../${multiarch}/libstdc++.so.6" "${gcc13_libstdcxx}"
    fi
  fi

  # PEP 668: Allow break system packages for ubuntu24.04,
  # and ubuntu22.04 (currently not used) shouldn't be affected.
  pip3 config set global.break-system-packages true
  pip3 install pip wheel
  # WAR: pin setuptools<80; setuptools>=80 breaks `python setup_library.py develop`
  # used by cutlass. Use --ignore-installed to avoid failing on system setuptools
  # that lack a RECORD file (installed via apt without pip metadata). The same holds for
  # the packages in apt_owned_python_packages: pip installs its own copy, which it can
  # replace later.
  pip3 install --ignore-installed "setuptools<80" "${apt_owned_python_packages[@]}"
  # WAR: uninstall dependencies that has vulnerability or need upgrading.
  # pip and wheel are already installed to /usr/local/ above, so removing
  # the apt packages leaves pip3 functional.

  echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH' >> "${ENV}"
  # Remove previous TRT installation
  if [[ $(apt list --installed | grep libnvinfer) ]]; then
    apt-get remove --purge -y libnvinfer*
  fi
  if [[ $(apt list --installed | grep tensorrt) ]]; then
    apt-get remove --purge -y tensorrt*
  fi
  pip3 uninstall -y tensorrt
}

configure_repos_rockylinux() {
  # Use a single mirror to avoid package version conflicts when public mirrors are out of sync with each other.
  if [ -n "${GITHUB_MIRROR}" ]; then
    sed -i -e '/^mirrorlist=/d' \
      -e 's|^#baseurl=.*/\$contentdir/|baseurl=https://artifactory.nvidia.com/artifactory/rockylinux-rpm-remote/|' \
      /etc/yum.repos.d/Rocky-{BaseOS,AppStream,Extras}.repo
  fi

  # The CUDA Rocky Linux 8 base image also enables Red Hat UBI 8 repositories.
  # Only some UBI repositories are enabled, so dnf can pick a newer UBI package
  # whose dependencies exist in neither the enabled UBI repositories nor the Rocky
  # ones, and the install fails. The Rocky repositories carry the same packages,
  # so install from them only. The setting persists for later build steps.
  local ubi_repos
  ubi_repos=$(
    set -o pipefail
    dnf repolist --enabled | awk '$1 ~ /^ubi-8-/ {print $1}'
  )
  if [ -z "${ubi_repos}" ]; then
    return
  fi
  dnf install -y --disablerepo='ubi-8-*' dnf-plugins-core
  # shellcheck disable=SC2086 # one repository id per word
  dnf config-manager --set-disabled ${ubi_repos}
}

install_python_rockylinux() {
  PYTHON_VERSION=$1
  PYTHON_MAJOR="3"
  PYTHON_URL="https://www.python.org/ftp/python/${PYTHON_VERSION}/Python-${PYTHON_VERSION}.tgz"
  if [ -n "${GITHUB_MIRROR}" ]; then
    PYTHON_URL="https://artifactory.nvidia.com/artifactory/api/vcs/downloadTag/vcs-remote/python/cpython/v${PYTHON_VERSION}?ext=tar.gz"
  fi
  dnf makecache --refresh
  dnf install \
    epel-release \
    compiler-rt \
    curl \
    make \
    gcc \
    openssl-devel \
    bzip2-devel \
    llvm-toolset \
    lld \
    libffi-devel \
    numactl \
    numactl-devel \
    zlib-devel \
    xz-devel \
    sqlite-devel \
    -y
  echo "Installing Python ${PYTHON_VERSION}..."
  curl -L ${PYTHON_URL} | tar -zx -C /tmp
  if [ -n "${GITHUB_MIRROR}" ]; then
    mv /tmp/cpython-${PYTHON_VERSION} /tmp/Python-${PYTHON_VERSION}
  fi
  cd /tmp/Python-${PYTHON_VERSION}
  bash -c "./configure --enable-shared --prefix=/opt/python/${PYTHON_VERSION} --enable-ipv6 \
    LDFLAGS=-Wl,-rpath=/opt/python/${PYTHON_VERSION}/lib,--disable-new-dtags && make -j$(nproc) && make install"
  ln -s /opt/python/${PYTHON_VERSION}/bin/python3 /usr/local/bin/python
  echo "export PATH=/opt/python/${PYTHON_VERSION}/bin:\$PATH" >> "${ENV}"
  cd .. && rm -rf /tmp/Python-${PYTHON_VERSION}
}

install_pyp_rockylinux() {
  bash -c "pip3 install pytest"
}

install_gcctoolset_rockylinux() {
  dnf install -y gcc gcc-c++ file libtool make wget bzip2 bison flex
  # https://catalog.ngc.nvidia.com/orgs/nvidia/containers/cuda
  echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH' >> "${ENV}"
  dnf install \
    patch \
    vim \
    wget \
    git-lfs \
    gcc-toolset-11 \
    -y
  dnf install \
    openmpi \
    openmpi-devel \
    pigz \
    rdma-core-devel \
    zeromq-devel \
    -y
  echo ". scl_source enable gcc-toolset-11" >> "${ENV}"
  echo 'export PATH=/usr/lib64/openmpi/bin:$PATH' >> "${ENV}"
}

# Install base packages depending on the base OS
ID=$(grep -oP '(?<=^ID=).+' /etc/os-release | tr -d '"')
set_bash_env
case "$ID" in
  ubuntu)
    init_ubuntu
    install_boost
    ;;
  rocky)
    configure_repos_rockylinux
    install_python_rockylinux $1
    install_pyp_rockylinux
    install_gcctoolset_rockylinux
    install_boost
    ;;
  *)
    echo "Unable to determine OS..."
    exit 1
    ;;
esac

# Final cleanup
cleanup
