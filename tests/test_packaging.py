"""The data files have to travel with the software, both ways it is installed.

A pip install carries what ``[tool.setuptools.package-data]`` lists. A frozen
macOS build carries what ``packaging/panpred.spec`` lists. Neither notices what
is missing: the file is simply absent, every test passes, and the first person
to click the feature that needed it gets an error naming a path inside the
application bundle.

That has now happened twice -- ``examples/`` was left out of 1.0 and the typing
databases out of 1.3 -- so these tests derive the answer from the package itself
rather than from a list someone has to remember to update.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import tomllib

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "panpred"
SPEC = ROOT / "packaging" / "panpred.spec"
PYPROJECT = ROOT / "pyproject.toml"

IGNORED = {"__pycache__", ".pytest_cache", ".ruff_cache"}
#: Files that are source, not data: nothing needs to ship them as data.
SOURCE_SUFFIXES = {".py", ".pyc", ".pyi", ".pyo"}


def data_directories() -> set[str]:
    """Every directory inside the package that holds data the build must carry.

    Reported as the shallowest such directory, so ``typingdb`` covers
    ``typingdb/mlst`` -- copying the parent brings the child with it.
    """
    found: set[str] = set()
    for path in PACKAGE.rglob("*"):
        if not path.is_file() or path.suffix in SOURCE_SUFFIXES:
            continue
        if any(part in IGNORED for part in path.relative_to(PACKAGE).parts):
            continue
        relative = path.relative_to(PACKAGE).parent
        if relative == Path("."):
            continue
        found.add(relative.as_posix())
    # Keep only the topmost of any nested pair.
    return {d for d in found if not any(d != other and d.startswith(other + "/") for other in found)}


def spec_package_data() -> tuple[str, ...]:
    """``PACKAGE_DATA`` from the PyInstaller spec, read without running it."""
    tree = ast.parse(SPEC.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "PACKAGE_DATA" for t in node.targets
        ):
            return tuple(ast.literal_eval(node.value))
    raise AssertionError("packaging/panpred.spec no longer defines PACKAGE_DATA")


def package_data_patterns() -> list[str]:
    config = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    return config["tool"]["setuptools"]["package-data"]["panpred"]


def covered_by(directory: str, entries) -> bool:
    return any(directory == entry or directory.startswith(entry + "/") for entry in entries)


def test_the_package_actually_carries_data():
    """A guard on the guard: if this is empty the other two tests prove nothing."""
    directories = data_directories()
    assert directories
    assert "typingdb" in directories, "the typing databases are missing from the source tree"
    assert "pretrained" in directories


@pytest.mark.parametrize("directory", sorted(data_directories()))
def test_the_installer_bundles_every_data_directory(directory):
    """What the .app carries.

    The 1.3 failure was exactly this: panpred/typingdb existed, was listed in
    pyproject, was found by every test, and was not in the spec -- so the
    installed application reported the Clermont primer set missing from its own
    Resources directory.
    """
    assert covered_by(directory, spec_package_data()), (
        f"panpred/{directory} is not in PACKAGE_DATA in packaging/panpred.spec, so the "
        "macOS application would ship without it"
    )


@pytest.mark.parametrize("directory", sorted(data_directories()))
def test_a_pip_install_carries_every_data_directory(directory):
    """What a wheel carries. Patterns are per-directory, so check each one."""
    prefixes = {pattern.rsplit("/", 1)[0] for pattern in package_data_patterns() if "/" in pattern}
    assert covered_by(directory, prefixes), (
        f"panpred/{directory} has no pattern under [tool.setuptools.package-data] in "
        "pyproject.toml, so a pip install would ship without it"
    )


def test_the_spec_lists_nothing_that_does_not_exist():
    for relative in spec_package_data():
        assert (PACKAGE / relative).is_dir(), f"panpred/{relative} is in the spec but not on disk"


def test_the_examples_are_bundled():
    """The interface offers the bundled example, so it has to be in the bundle."""
    assert (ROOT / "examples").is_dir()
    assert 'EXAMPLES = ROOT / "examples"' in SPEC.read_text(encoding="utf-8")
