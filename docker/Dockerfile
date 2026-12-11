# syntax=docker/dockerfile:1
# Copyright (C) 2021-2022, Xilinx, Inc.
# Copyright (C) 2022-2026, Advanced Micro Devices, Inc.
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of FINN nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

# Stages: base (Ubuntu, FINN's locked dependencies) -> finn (plus the runtimes named
# in FINN_RUNTIMES; FINN itself is the mounted checkout, installed editable at start)
# -> release (FINN installed from its wheel, no source tree).

# Must match the Ubuntu release the runtime manifests were built for; each
# manifest may declare EXPECT_OS, which docker/install-runtimes.sh checks. The
# digest pins the tag's bytes: a republished tag cannot change the image.
ARG UBUNTU_TAG=noble-20240605@sha256:2e863c44b718727c860746568e1d54afd13b2fa71b160f5cd9058fc436217b30


# --- base --------------------------------------------------------------------
FROM ubuntu:${UBUNTU_TAG} AS base
LABEL maintainer="Jakoba Petri-Koenig <jakoba.petri-koenig@amd.com>, Thomas Preusser <thomas.preusser@amd.com>"

# Some Vitis dependencies prompt for a timezone during installation.
ENV TZ="Europe/Dublin"
ARG DEBIAN_FRONTEND=noninteractive
RUN ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone

# Recommends stay on: dropping them changes the Vivado/XRT runtime in ways that
# only a full synthesis run would show. python3-dev provides Python.h for the
# XSI extension build; python3-venv lets users and tests create further venvs;
# tcsh is required by LSF esub scripts (/bin/csh shebang); tcl (tclsh) lets the
# tests check FINN's generated Tcl outside Vivado.
RUN apt-get update && \
    apt-get install -y \
    build-essential \
    ca-certificates \
    libc6-dev-i386 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libyaml-0-2 \
    libjsoncpp-dev \
    libxml2-dev \
    libzmq3-dev \
    libpixman-1-0 \
    nano \
    rsync \
    git \
    openssh-client \
    wget \
    unzip \
    zip \
    locales \
    lsb-release \
    python3 \
    python3-dev \
    python3-venv \
    python-is-python3 \
    pybind11-dev \
    libfmt-dev \
    libboost-dev \
    libjansson-dev \
    libgetdata-dev \
    libncurses6 \
    libcap2 \
    libnss-wrapper \
    g++-13 \
    cmake \
    tcsh \
    tcl \
    tini && \
    rm -rf /var/lib/apt/lists/*

# LSB loader. lmutil and several Xilinx tool wrappers request the interpreter
# /lib64/ld-lsb-x86-64.so.3; without it they fail with a misleading "No such file
# or directory". It is an alias for the normal loader.
RUN set -eu; \
    loader=$(ls /lib/*-linux-gnu/ld-linux-x86-64.so.2 2>/dev/null | head -1); \
    [ -n "$loader" ] || { echo "ERROR: no ld-linux-x86-64.so.2 found" >&2; exit 1; }; \
    mkdir -p /lib64; \
    ln -sf "$loader" /lib64/ld-lsb-x86-64.so.3; \
    test -e /lib64/ld-lsb-x86-64.so.3

RUN echo "StrictHostKeyChecking no" >> /etc/ssh/ssh_config
RUN locale-gen "en_US.UTF-8"
ENV LANG="en_US.UTF-8" \
    LC_ALL="en_US.UTF-8" \
    LANGUAGE="en_US:en"

# FLEXlm workaround. Licence checkout fingerprints the host through libudev and
# corrupts the heap doing it ("realloc(): invalid pointer"); preloading the system
# libudev avoids it. Set as image ENV so direct docker exec inherit it. The
# check fails the build if a new base moves the library.
RUN test -e /lib/x86_64-linux-gnu/libudev.so.1 || \
    { echo "ERROR: libudev.so.1 is not at the preloaded path; update LD_PRELOAD" >&2; exit 1; }
RUN test -e /usr/lib/x86_64-linux-gnu/libnss_wrapper.so
ENV LD_PRELOAD=/lib/x86_64-linux-gnu/libudev.so.1:/lib/x86_64-linux-gnu/libcap.so.2:/usr/lib/x86_64-linux-gnu/libnss_wrapper.so

ENV NUM_DEFAULT_WORKERS=4 \
    LOCALHOST_URL="localhost" \
    SHELL=/bin/bash

# A stable non-root default user. docker/run overrides it with --user $UID:$GID.
# /etc/passwd and /etc/group are writable inside the container: the entrypoint adds the
# caller's uid/gid there, for tools that resolve it without the nss_wrapper preload
# (batch-farm clients that run without the preload reject a nameless uid).
# The Ubuntu base ships an `ubuntu` user at uid 1000; it goes, and `agent` takes a system
# uid, so that a caller with uid 1000 gets its own name there as any other caller does.
RUN userdel --remove ubuntu 2>/dev/null || true; \
    groupadd --system --gid 999 agent && \
    useradd --create-home --system --uid 999 --gid 999 --shell /bin/bash agent && \
    chmod 0755 /home/agent && \
    mkdir -p /home/agent/.local/bin /home/agent/.cache && \
    chown -R agent:agent /home/agent && \
    chmod 0666 /etc/passwd /etc/group



COPY --from=ghcr.io/astral-sh/uv:0.10.0 /uv /uvx /usr/local/bin/

# /opt/venv is active for every process (direct docker exec included), not
# only for login shells. It uses the distro Python; uv never downloads one.
ENV VIRTUAL_ENV=/opt/venv \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    PATH=/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

ARG FINN_UV_NO_CACHE=0

# FINN's locked dependencies. FINN itself is not installed here; the entrypoint
# installs it editable from the mounted checkout.
# The venv is writable by any user because containers run as the caller's uid and
# the entrypoint installs into it; each container's writable layer is its own.
RUN --mount=type=bind,source=pyproject.toml,target=/tmp/finn-lock/pyproject.toml \
    --mount=type=bind,source=uv.lock,target=/tmp/finn-lock/uv.lock \
    --mount=type=bind,source=src/finn/resources,target=/tmp/finn-lock/src/finn/resources \
    --mount=type=bind,source=src/finn/resources.toml,target=/tmp/finn-lock/src/finn/resources.toml \
    --mount=type=bind,source=src/finn/util/paths.py,target=/tmp/finn-lock/src/finn/util/paths.py \
    --mount=type=cache,target=/root/.cache/uv \
    uv venv --python /usr/bin/python3.12 /opt/venv && \
    cd /tmp/finn-lock && \
    if [ "$FINN_UV_NO_CACHE" = 1 ]; then export UV_LINK_MODE=hardlink; fi && \
    UV_NO_CACHE="$FINN_UV_NO_CACHE" uv sync --locked --no-install-project && \
    chmod -R a+rwX /opt/venv

# Fail the build on an inconsistent environment. The pytest run is not redundant
# with the metadata check: a plugin import failure (as with jupyter/anyio) has no
# metadata conflict.
RUN uv pip check && \
    python -c "import numpy, onnx, onnxruntime, torch, qonnx, brevitas" && \
    mkdir -p /tmp/pytest-probe && \
    printf 'def test_probe():\n    assert True\n' > /tmp/pytest-probe/test_probe.py && \
    (cd /tmp/pytest-probe && pytest -q -p no:cacheprovider >/dev/null) && \
    rm -rf /tmp/pytest-probe

# Redistributable external resources (finn-hlslib) in the read-only system cache,
# at the pins in finn/resources.toml. finn.resources uses only the standard
# library, so it runs from the mounted sources before FINN is installed.
RUN --mount=type=bind,source=src/finn/resources,target=/tmp/src/finn/resources \
    --mount=type=bind,source=src/finn/resources.toml,target=/tmp/src/finn/resources.toml \
    --mount=type=bind,source=src/finn/util/paths.py,target=/tmp/src/finn/util/paths.py \
    PYTHONPATH=/tmp/src python -B -m finn.resources fetch --all --redistributable-only \
        --dest /opt/finn/resources >/dev/null && \
    rm -f /opt/finn/resources/.*.lock
ENV FINN_RESOURCES_SYSTEM_CACHE=/opt/finn/resources

# The container environment (docker/profile.sh): the caller's home and identity, and
# AMD's environment sourced from the release the launcher names. The entrypoint
# sources it; so do login shells and, through BASH_ENV, every bash `docker exec` starts.
# The release lookup it shares with native shells and CI (scripts/xilinx-release.sh).
COPY --chmod=0644 scripts/xilinx-release.sh /opt/finn/xilinx-release.sh
COPY --chmod=0644 docker/profile.sh /etc/profile.d/finn.sh
ENV BASH_ENV=/etc/profile.d/finn.sh
RUN echo '. /etc/profile.d/finn.sh' >> /etc/bash.bashrc

COPY --chmod=0755 docker/identity.py /usr/local/bin/finn-identity
COPY --chmod=0644 uv.lock /opt/finn/uv.lock
COPY --chmod=0755 docker/entrypoint.sh /usr/local/bin/finn-entrypoint

# No setuid or setgid programs. /etc/passwd and /etc/group are writable (above), so
# with a setuid su any process in the container could add a uid-0 entry and become
# root. The build fails if any are left; the finn stage repeats this after the runtimes.
RUN find / -xdev -perm /6000 -type f -exec chmod a-s {} + && \
    left=$(find / -xdev -perm /6000 -type f) && \
    if [ -n "$left" ]; then echo "ERROR: setuid/setgid files remain:" $left >&2; exit 1; fi

# tini reaps zombies as PID 1 for all container commands.
ENTRYPOINT ["/usr/bin/tini", "--", "finn-entrypoint"]
CMD ["bash"]
USER agent


# --- finn --------------------------------------------------------------------
# FINN_RUNTIMES names manifests in docker/runtimes/ (e.g. "xrt" or "xrt,slash");
# empty by default. Manifests and supplied packages are bind-mounted, so an
# unselected runtime's package never lands in a layer; fetched packages stay in
# BuildKit's cache between builds. See docker/runtimes/README.md.
FROM base AS finn
USER root
ARG FINN_RUNTIMES=""
ENV FINN_RUNTIMES=${FINN_RUNTIMES}
RUN --mount=type=bind,source=docker/runtimes,target=/tmp/runtimes \
    --mount=type=bind,source=docker/packages,target=/tmp/packages \
    --mount=type=bind,source=docker/install-runtimes.sh,target=/tmp/install-runtimes.sh \
    --mount=type=cache,target=/var/cache/finn-runtimes \
    sh /tmp/install-runtimes.sh
# No setuid or setgid programs from the runtimes either (see the base stage).
RUN find / -xdev -perm /6000 -type f -exec chmod a-s {} + && \
    left=$(find / -xdev -perm /6000 -type f) && \
    if [ -n "$left" ]; then echo "ERROR: setuid/setgid files remain:" $left >&2; exit 1; fi
USER agent


# --- release -----------------------------------------------------------------
# FINN as pip installs it: the wheel of this checkout, and no source tree. The
# bind is writable because the build backend writes its build directory there.
FROM base AS wheel
USER root
# The build context has no git metadata: the version comes in as FINN_VERSION
# (docker/run passes the checkout's), else it is setuptools-scm's fallback.
ARG FINN_VERSION=""
RUN --mount=type=bind,source=.,target=/tmp/finn-source,rw \
    if [ -n "$FINN_VERSION" ]; then export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_FINN="$FINN_VERSION"; fi && \
    uv build --wheel --no-build-isolation --out-dir /opt/finn/wheel /tmp/finn-source

FROM finn AS release
USER root
RUN --mount=type=bind,from=wheel,source=/opt/finn/wheel,target=/tmp/wheel \
    uv pip install --no-deps /tmp/wheel/*.whl && uv pip check
ENV FINN_RELEASE=1
USER agent
