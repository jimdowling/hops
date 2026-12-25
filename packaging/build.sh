#!/bin/bash
# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
#
# Builds the hops distributions into <out dir>, dist/ at the root of the repository by default:
#   hops-<version>.tar.gz                                  sdist
#   hops-<version>-cp310-abi3-manylinux_2_28_x86_64.whl    for CPython 3.10 and later on Linux x86_64
#   SHA256SUMS
#
# It needs bash, docker or podman, an x86_64 machine and the network: every step runs in a
# container pinned by digest, which downloads the Rust toolchain and the crates, and for the
# install checks pyarrow, hopsworks and the old hops from PyPI. Nothing is installed on the machine
# and nothing but <out dir> is written, apart from the cache volume.
#
# The wheel is built from the unpacked sdist. The build fails when
#   - the sdist holds anything a build from source does not need,
#   - the wheel does not load on glibc 2.28 (auditwheel),
#   - hops and hops._native do not import from the wheel on the oldest and newest Python below,
#   - packaging/check_install.sh fails: the wheel beside hopsworks, and as an upgrade of the old hops.
#
# usage: [CACHE_SCOPE=<name>] [CARGO_BUILD_JOBS=<n>] [BUILD_NICE=<n>] packaging/build.sh [out dir]
#
# CACHE_SCOPE names the volume that keeps the Rust toolchain and the downloaded crates between
# builds; compiled output is never kept. CARGO_BUILD_JOBS bounds the parallel compile jobs.
# BUILD_NICE is the niceness of the compile: `nice` on this script does not reach a container.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:-$ROOT/dist}
RUST_VERSION=1.100.1
RUSTUP_VERSION=1.29.3
RUSTUP_SHA256=b1c8cb14e30889e7e2999e6b69e62d9e9b9ffc0f4df8180564d306d9680e6c55
MATURIN_VERSION=1.16.0
# aws-lc, the TLS provider's library, is built with it.
CMAKE_VERSION=3.31.10
MANYLINUX=quay.io/pypa/manylinux_2_28_x86_64@sha256:d9d8d09287b28dfe379b4398704f96753344924da416bbabacbdbf953993a05a
PYTHON_OLDEST=python:3.10-slim@sha256:6ff506466f8b1e981719b468cc0023b8ef000b983cdec0eafe119d01f379e31d
PYTHON_NEWEST=python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7
CACHE_VOLUME=hops-wheels-${CACHE_SCOPE:-local}
# What a build from source needs, as `LC_ALL=C sort` orders it.
SDIST_HOLDS="Cargo.lock Cargo.toml DEVIATIONS.md LICENSE PKG-INFO README.md pyproject.toml python src"

if [ "$(uname -m)" != x86_64 ]; then
    echo "builds the Linux x86_64 wheel natively, so it runs on an x86_64 machine" >&2
    exit 1
fi
# The containers run as root. Under a rootless engine that is the caller; otherwise what they
# write is handed back.
OWNER="$(id -u):$(id -g)"
RUN=(run --rm)
if docker info > /dev/null 2>&1; then
    ENGINE=docker
    if docker info --format '{{.SecurityOptions}}' | grep -q rootless; then
        OWNER=0:0
    fi
elif podman info > /dev/null 2>&1; then
    ENGINE=podman
    # Without it SELinux hides the mounted checkout from the container.
    RUN+=(--security-opt label=disable)
    if [ "$(podman info --format '{{.Host.Security.Rootless}}')" = true ]; then
        OWNER=0:0
    fi
else
    echo "needs a running docker or podman" >&2
    exit 1
fi
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
if [ -n "$(ls -A "$OUT")" ]; then
    echo "$OUT is not empty" >&2
    exit 1
fi

echo "=== sdist, and the wheel built from it"
"$ENGINE" "${RUN[@]}" -v "$ROOT:/src:ro" -v "$OUT:/out" -v "$CACHE_VOLUME:/cache" \
    -e OWNER="$OWNER" -e RUST_VERSION="$RUST_VERSION" -e RUSTUP_VERSION="$RUSTUP_VERSION" \
    -e RUSTUP_SHA256="$RUSTUP_SHA256" -e MATURIN_VERSION="$MATURIN_VERSION" \
    -e CMAKE_VERSION="$CMAKE_VERSION" -e SDIST_HOLDS="$SDIST_HOLDS" \
    -e BUILD_NICE="${BUILD_NICE:-0}" -e CARGO_BUILD_JOBS \
    "$MANYLINUX" bash -euc '
    export CARGO_HOME=/cache/cargo RUSTUP_HOME=/cache/rustup CARGO_TARGET_DIR=/tmp/target LC_ALL=C
    export PATH=/cache/cargo/bin:/tmp/tools/bin:$PATH
    # The cache volume keeps rustup between builds, so one installed at another version is replaced.
    if [ "$(/cache/cargo/bin/rustup --version 2> /dev/null | cut -d" " -f2)" != "$RUSTUP_VERSION" ]; then
        curl -sSfL -o /tmp/rustup-init \
            "https://static.rust-lang.org/rustup/archive/$RUSTUP_VERSION/x86_64-unknown-linux-gnu/rustup-init"
        echo "$RUSTUP_SHA256  /tmp/rustup-init" | sha256sum -c -
        chmod +x /tmp/rustup-init
        /tmp/rustup-init -y -q --no-modify-path --profile minimal --default-toolchain none
    fi
    rustup toolchain install "$RUST_VERSION" --profile minimal --no-self-update
    rustup default "$RUST_VERSION"
    /opt/python/cp312-cp312/bin/python -m venv /tmp/tools
    /tmp/tools/bin/pip install --quiet "maturin==$MATURIN_VERSION" "cmake==$CMAKE_VERSION"

    maturin sdist --manifest-path /src/Cargo.toml --out /tmp/sdist
    sdist=$(ls /tmp/sdist/hops-*.tar.gz)
    held=$(tar -tzf "$sdist" | cut -d/ -f2 | sort -u | tr "\n" " ")
    if [ "$held" != "$SDIST_HOLDS " ]; then
        printf "the sdist holds:  %s\nit is to hold:    %s\n" "$held" "$SDIST_HOLDS" >&2
        exit 1
    fi
    # A checkout that is no git repository has nothing that keeps its compiled files out.
    if tar -tzf "$sdist" | grep -E "\.(so|pyc)$" >&2; then
        echo "the sdist holds compiled files" >&2
        exit 1
    fi

    mkdir /tmp/unpacked
    tar -xzf "$sdist" -C /tmp/unpacked --strip-components=1
    nice -n "$BUILD_NICE" maturin build --release --locked --compatibility manylinux_2_28 \
        --manifest-path /tmp/unpacked/Cargo.toml --out /tmp/wheel
    cp "$sdist" /tmp/wheel/hops-*-manylinux_2_28_x86_64.whl /out/
    chown "$OWNER" /out/*'

echo "=== the wheel loads on glibc 2.28"
"$ENGINE" "${RUN[@]}" -v "$OUT:/dist:ro" "$MANYLINUX" bash -euc '
    # auditwheel names the oldest manylinux the extension fits, in a text it wraps.
    audit=$(auditwheel show /dist/hops-*.whl)
    tag="consistent with the following platform tag: \"manylinux_2_\([0-9]*\)_x86_64\""
    glibc=$(tr "\n" " " <<< "$audit" | sed -n "s/.*$tag.*/\1/p")
    if [ -z "$glibc" ] || [ "$glibc" -gt 28 ]; then
        printf "%s\nthe wheel does not hold its manylinux_2_28 tag\n" "$audit" >&2
        exit 1
    fi
    echo "auditwheel: manylinux_2_${glibc}_x86_64"'

for image in "$PYTHON_OLDEST" "$PYTHON_NEWEST"; do
    echo "=== pip installs the wheel and hops imports, ${image%%@*}"
    "$ENGINE" "${RUN[@]}" -v "$OUT:/dist:ro" "$image" bash -euc '
        pip install --quiet --root-user-action=ignore --only-binary :all: /dist/hops-*.whl
        python - <<"PY"
import importlib.metadata

import hops
import hops._native

assert hops.__version__ == importlib.metadata.version("hops"), hops.__version__
print(hops.__version__, hops._native.__file__)
PY'
done

echo "=== beside hopsworks, and as an upgrade of the old hops, ${PYTHON_NEWEST%%@*}"
"$ENGINE" "${RUN[@]}" -v "$ROOT/packaging:/packaging:ro" -v "$OUT:/dist:ro" "$PYTHON_NEWEST" \
    bash -euc 'bash /packaging/check_install.sh /dist/hops-*.whl'

(cd "$OUT" && sha256sum -- * > SHA256SUMS)
ls -l "$OUT"
