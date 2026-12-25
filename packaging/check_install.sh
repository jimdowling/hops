#!/bin/bash
# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
#
# Checks what installing a hops wheel does to an environment that holds a neighbour or a
# predecessor, each in a throwaway virtual environment:
#   1. Beside hopsworks: the `hops` command stays the one of the hopsworks package, the same file
#      doing the same, and `import hops` gives this library.
#   2. As an upgrade of the old hops (hops-util-py, on PyPI up to 3.8.0.0): `import hops` gives
#      this library, and no module of the old one is left.
#
# It needs python3 with venv, 3.10 or later, and PyPI, from which it installs hopsworks, pyarrow
# and the old hops. The old hops is installed without its dependencies: the check is about the
# files of that distribution. When none of its releases installs on the Python at hand, the second
# part says so and is not a failure.
#
# usage: [PYTHON=<python3>] packaging/check_install.sh <wheel>
set -euo pipefail

WHEEL=${1:?usage: packaging/check_install.sh <wheel>}
WHEEL=$(cd "$(dirname "$WHEEL")" && pwd)/$(basename "$WHEEL")
VERSION=$(basename "$WHEEL" | cut -d- -f2)
PYTHON=${PYTHON:-python3}
# Newest first; the first that installs is the one upgraded from.
OLD_VERSIONS="3.8.0.0 3.7.0.0 3.5.0.0 3.4.3.0"
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

echo "--- beside hopsworks"
"$PYTHON" -m venv "$WORK/beside"
bin=$WORK/beside/bin
"$bin/pip" install --quiet hopsworks
# What the command prints and how it exits, whichever that is before this library is there.
command_does() { "$bin/hops" --help 2>&1 || echo "exit status $?"; }
cp "$bin/hops" "$WORK/hops.before"
does_before=$(command_does)
echo "hops --help: $(head -n 1 <<< "$does_before")"
"$bin/pip" install --quiet "$WHEEL"
if ! cmp -s "$bin/hops" "$WORK/hops.before"; then
    echo "installing $(basename "$WHEEL") rewrote $bin/hops" >&2
    exit 1
fi
if [ "$(command_does)" != "$does_before" ]; then
    echo "the hops command of hopsworks does something else with $(basename "$WHEEL") installed" >&2
    exit 1
fi
"$bin/python" - "$VERSION" <<'PY'
import importlib.metadata as metadata
import sys

import hops
import hopsworks

[command] = metadata.entry_points(group="console_scripts", name="hops")
assert command.dist.name == "hopsworks", command.dist.name
assert not metadata.distribution("hops").entry_points, "hops installs a command"
assert hops.__version__ == sys.argv[1] == metadata.version("hops"), hops.__version__
beside = f"hops {hops.__version__} beside hopsworks {metadata.version('hopsworks')}"
print(f"{beside}: the hops command is {command.value}")
PY

echo "--- as an upgrade of the old hops"
"$PYTHON" -m venv "$WORK/upgrade"
bin=$WORK/upgrade/bin
old=
for version in $OLD_VERSIONS; do
    if "$bin/pip" install --quiet --no-deps "hops==$version" > "$WORK/pip.log" 2>&1; then
        old=$version
        break
    fi
done
if [ -z "$old" ]; then
    echo "NOT CHECKED: no old hops release ($OLD_VERSIONS) installs on $("$bin/python" -V)."
    echo "pip said of the last one:"
    tail -n 5 "$WORK/pip.log"
    exit 0
fi
"$bin/python" -c 'import importlib.util as u; assert u.find_spec("hops.hdfs"), "no old hops there"'
"$bin/pip" install --quiet --upgrade "$WHEEL"
"$bin/python" - "$VERSION" "$old" <<'PY'
import importlib.metadata as metadata
import importlib.util
import sys

import hops
import hops._native

assert hops.__version__ == sys.argv[1] == metadata.version("hops"), hops.__version__
old = ("hdfs", "experiment", "kafka", "featurestore", "util", "version")
left = [name for name in old if importlib.util.find_spec(f"hops.{name}") is not None]
assert not left, f"modules of the old hops are left: {left}"
print(f"hops {sys.argv[2]} upgraded to {hops.__version__}: none of its modules is left")
PY
