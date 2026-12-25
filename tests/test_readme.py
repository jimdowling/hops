# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""The examples of README.md.

A fenced block marked `python` is executed, in the order of the file and in one namespace
with the blocks before it. What it prints is compared with the block marked `text output`
that follows it. A block marked `python server` needs a REST server or a catalog: it is
compiled and not run.
"""

import contextlib
import importlib
import io
import itertools
import pathlib
import re
from dataclasses import dataclass

README = pathlib.Path(__file__).resolve().parents[1] / "README.md"
RUN = "python"
SERVER = "python server"
OUTPUT = "text output"
# Modules of the library that had the name before 5.5.0, which the README says are gone.
GONE = {"hops.hdfs", "hops.experiment", "hops.kafka"}


@dataclass
class Block:
    info: str
    # Of its first line in README.md, counted from 1.
    line: int
    text: str

    def code(self, filename):
        """Compiled so that a line of it has the number it has in README.md."""
        return compile("\n" * (self.line - 1) + self.text, filename, "exec")


def blocks():
    found = []
    opened = None
    for number, line in enumerate(README.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.startswith("```"):
            if opened is not None:
                opened.text += line + "\n"
        elif opened is None:
            opened = Block(line[3:].strip(), number + 1, "")
        else:
            found.append(opened)
            opened = None
    assert opened is None, f"the block that starts at line {opened.line} is not closed"
    return found


BLOCKS = blocks()


def test_every_python_block_says_whether_it_runs():
    marks = {block.info for block in BLOCKS if block.info.startswith("python")}
    assert marks <= {RUN, SERVER}, marks
    assert sum(block.info == RUN for block in BLOCKS) > 10
    for before, block in itertools.pairwise(BLOCKS):
        if block.info == OUTPUT:
            assert before.info == RUN, f"line {block.line}: no example prints this output"


def exists(name):
    """Whether a dotted name can be imported: the longest part of it that is a module, and
    the rest as attributes. `hops.offline` and `hops.udf` are modules and also functions."""
    parts = name.split(".")
    for cut in range(len(parts), 0, -1):
        try:
            found = importlib.import_module(".".join(parts[:cut]))
        except ImportError:
            continue
        try:
            for part in parts[cut:]:
                found = getattr(found, part)
        except AttributeError:
            return False
        return True
    return False


def test_the_names_the_text_gives_exist():
    named = set(re.findall(r"`@?(hops(?:\.[A-Za-z_]\w*)+)", README.read_text(encoding="utf-8")))
    assert GONE < named
    for name in sorted(named):
        assert exists(name) == (name not in GONE), name


def test_the_variables_of_the_live_checks_are_those_the_text_lists():
    variable = re.compile(r"HOPS_CHECK_[A-Z0-9_]+")
    read = set()
    for script in (README.parent / "tests" / "integration").glob("*.py"):
        read.update(variable.findall(script.read_text(encoding="utf-8")))
    assert set(variable.findall(README.read_text(encoding="utf-8"))) == read


def test_the_examples_that_need_a_server_compile():
    for block in BLOCKS:
        if block.info == SERVER:
            block.code("README.md")


def test_the_examples_run_and_print_what_the_readme_shows(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RONDB_PASSWORD", "not-a-password")
    monkeypatch.setenv("CATALOG_CLIENT_SECRET", "not-a-secret")
    # A file with every example at its line of the README: saving a feature view reads the
    # source of its transformation functions from the file they were compiled from.
    script = tmp_path / "readme_examples.py"
    lines = [""] * len(README.read_text(encoding="utf-8").splitlines())
    for block in BLOCKS:
        if block.info == RUN:
            code = block.text.splitlines()
            lines[block.line - 1 : block.line - 1 + len(code)] = code
    script.write_text("\n".join(lines) + "\n", encoding="utf-8")

    namespace = {"__name__": "readme_examples"}
    for block, after in zip(BLOCKS, [*BLOCKS[1:], None]):
        if block.info != RUN:
            continue
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            exec(block.code(str(script)), namespace)  # noqa: S102
        shown = after.text if after is not None and after.info == OUTPUT else ""
        assert printed.getvalue() == shown, f"the example at README.md line {block.line}"
