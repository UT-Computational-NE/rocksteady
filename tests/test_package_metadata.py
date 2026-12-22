"""
The installed rocksteady distribution's metadata: what ``pip install`` delivers, not the source tree (#187). The test
jobs check the editable install, and CI's build job the wheel, by running the sdist's tests against it.

An editable install's metadata, its bundled license file included, is a copy made when it was installed. So outside
an sdist, the installed license file is also compared with this tree's LICENSE, a checkout's or a worktree's: a
LICENSE edited since the install then fails locally. An edit to pyproject.toml shows only once the package is
reinstalled, or in CI. An sdist's tests run against a wheel built from it, and the sdist has a LICENSE only while
pyproject.toml lists it, so there the bundled-file check alone says what is wrong. Each check returns what is wrong
with a distribution, so that the tests at the end run it on distributions built here as well.
"""

import importlib.metadata as md
import os

import pytest
from packaging.requirements import Requirement  # a dependency of pytest

import rocksteady

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# An unpacked sdist has PKG-INFO at its root, a checkout does not (as in tests/test_import_source.py).
IN_SDIST = os.path.exists(os.path.join(ROOT, "PKG-INFO"))
COPYRIGHT = "Copyright (c) 2026, Board of Regents, The University of Texas System"
DOCS_URL = "https://rocksteady.readthedocs.io"
DOCUMENTATION = f"Documentation, {DOCS_URL}"


@pytest.fixture(name="dist", scope="module")
def _dist():
    """
    The first rocksteady distribution in sys.path order that has a RECORD (the specification for recording installed
    packages), so one an installer installed. The egg-info that ``pip install -e`` leaves in a checkout's src/, which
    pytest puts first on sys.path, has no RECORD and bundles no license file.
    """
    installed = [d for d in md.distributions(name="rocksteady") if d.read_text("RECORD") is not None]
    assert installed, ("No installed rocksteady distribution: install the package (pip install -e . from the "
                       "main checkout, or the wheel) into the environment that runs the tests.")
    return installed[0]


def _which(dist):
    """The distribution, for a failure message: a stale install is fixed by reinstalling it."""
    return f"rocksteady {dist.version}, installed at {dist.locate_file('')} (if that install is stale, reinstall it)"


def _expression_problem(dist):
    """What is wrong with ``dist``'s license expression, or None."""
    expression = dist.metadata.get("License-Expression")
    if expression != "BSD-3-Clause":
        return (f"{_which(dist)} declares the license expression {expression!r}, not 'BSD-3-Clause': keep "
                f"license = \"BSD-3-Clause\" in the [project] table of pyproject.toml.")
    return None


def _license_file_problem(dist):
    """What is wrong with ``dist``'s bundled license file, or None: it must list and bundle LICENSE, with the line."""
    if "LICENSE" not in (dist.metadata.get_all("License-File") or []):
        return (f"{_which(dist)} lists no license file LICENSE: keep license-files = [\"LICENSE\"] in the [project] "
                f"table of pyproject.toml.")
    text = dist.read_text("licenses/LICENSE")
    if text is None:
        return (f"{_which(dist)} lists LICENSE but does not bundle it at licenses/LICENSE: reinstall it from a wheel "
                f"built with pyproject.toml's build-system.")
    if COPYRIGHT not in text.splitlines():
        return (f"{_which(dist)} bundles a LICENSE without the line {COPYRIGHT!r}: put it back in LICENSE "
                f"(docs/adr/0003).")
    return None


def _stale_license_problem(dist, tree_license):
    """
    What is wrong with ``dist``'s bundled license file compared with ``tree_license``, this tree's text, or None. A
    distribution that bundles none is left to ``_license_file_problem``: reinstalling would not bundle one.
    """
    bundled = dist.read_text("licenses/LICENSE")
    if bundled is not None and bundled != tree_license:
        return (f"{_which(dist)} bundles a license file other than this tree's LICENSE ({ROOT}): if that LICENSE is "
                f"right, reinstall the package from this tree. In a worktree, pip install -e . would point a shared "
                f"environment's install at it (AGENTS.md), so install into an environment of the worktree's own.")
    return None


def _direct_url_problem(dist):
    """What is wrong with ``dist``'s requirements, or None. PyPI rejects a distribution with one ``name @ url``."""
    direct = [r for r in dist.requires or [] if Requirement(r).url is not None]
    if direct:
        return (f"{_which(dist)} has direct-URL requirements, which PyPI rejects: depend on a released version instead "
                f"of {direct} in pyproject.toml.")
    return None


def _documentation_url_problem(dist):
    """What is wrong with ``dist``'s project URLs, or None. PyPI shows a Documentation URL in the page's sidebar."""
    urls = dist.metadata.get_all("Project-URL") or []
    if DOCUMENTATION not in urls:
        return (f"{_which(dist)} has the project URLs {urls}, without {DOCUMENTATION!r}: keep Documentation = "
                f"\"{DOCS_URL}\" in the [project.urls] table of pyproject.toml.")
    return None


def _tree_license():
    with open(os.path.join(ROOT, "LICENSE"), encoding="utf-8") as f:
        return f.read()


def test_the_license_is_declared_as_an_spdx_expression(dist):
    problem = _expression_problem(dist)
    assert problem is None, problem


def test_the_bundled_license_file_names_the_board_of_regents_as_copyright_holder(dist):
    problem = _license_file_problem(dist)
    assert problem is None, problem


@pytest.mark.skipif(IN_SDIST, reason="an sdist's tests run against a wheel built from it, not a copy made at install")
def test_the_bundled_license_file_is_this_trees_license(dist):
    problem = _stale_license_problem(dist, _tree_license())
    assert problem is None, problem


def test_the_tree_comparison_is_skipped_in_an_sdist_only():
    """
    In a checkout it must run: it is the test that fails when LICENSE was edited after an editable install. IN_SDIST
    is checked against where rocksteady is imported from: a checkout's src/ (pyproject.toml's pythonpath), and in an
    sdist run with ``-o pythonpath=``, the installed package (tests/test_import_source.py checks both).
    """
    assert IN_SDIST is not rocksteady.__file__.startswith(os.path.join(ROOT, "src") + os.sep), rocksteady.__file__
    skips = [m for m in getattr(test_the_bundled_license_file_is_this_trees_license, "pytestmark", [])
             if m.name == "skipif"]
    assert [m.args for m in skips] == [(IN_SDIST,)]


def test_no_requirement_is_a_direct_url(dist):
    problem = _direct_url_problem(dist)
    assert problem is None, problem


def test_the_documentation_url_is_a_project_url(dist):
    problem = _documentation_url_problem(dist)
    assert problem is None, problem


# The checks, on distributions built in a temporary directory: each passes the good one and finds each fault.

GOOD_METADATA = ["Metadata-Version: 2.4", "Name: rocksteady", "Version: 0.0", "License-Expression: BSD-3-Clause",
                 "License-File: LICENSE", "Project-URL: Homepage, https://github.com/UT-Computational-NE/rocksteady",
                 f"Project-URL: {DOCUMENTATION}", "Project-URL: Issues, https://example.org/issues",
                 "Requires-Dist: numpy>=1.22", 'Requires-Dist: pytest; extra == "test"']
GOOD_LICENSE = f"BSD 3-Clause License\n\n{COPYRIGHT}\n\nRedistribution and use ...\n"


def _built(tmp_path, metadata=None, license_text=GOOD_LICENSE):
    """A distribution with ``metadata``'s lines (by default the good ones), bundling ``license_text`` unless None."""
    info = tmp_path / "rocksteady-0.0.dist-info"
    (info / "licenses").mkdir(parents=True)
    (info / "METADATA").write_text("\n".join(GOOD_METADATA if metadata is None else metadata) + "\n")
    if license_text is not None:
        (info / "licenses" / "LICENSE").write_text(license_text)
    return md.PathDistribution(info)


def _without(field):
    return [line for line in GOOD_METADATA if not line.startswith(field + ":")]


def test_the_checks_pass_a_good_distribution(tmp_path):
    dist = _built(tmp_path)
    assert [_expression_problem(dist), _license_file_problem(dist), _stale_license_problem(dist, GOOD_LICENSE),
            _direct_url_problem(dist), _documentation_url_problem(dist)] == [None] * 5


@pytest.mark.parametrize("expression", [None, "MIT", "BSD-3-Clause OR MIT"])
def test_a_license_expression_other_than_bsd_3_clause_is_found(tmp_path, expression):
    metadata = _without("License-Expression") + ([] if expression is None else [f"License-Expression: {expression}"])
    assert f"declares the license expression {expression!r}" in _expression_problem(_built(tmp_path, metadata))


def test_a_license_file_bundled_but_not_listed_is_found(tmp_path):
    assert "lists no license file LICENSE" in _license_file_problem(_built(tmp_path, _without("License-File")))


def test_a_license_file_listed_but_not_bundled_is_found(tmp_path):
    assert "does not bundle it" in _license_file_problem(_built(tmp_path, license_text=None))


@pytest.mark.parametrize("line", ["Copyright (c) 2026, UT Computational NE",
                                  COPYRIGHT + " and contributors",
                                  "Portions " + COPYRIGHT])
def test_a_license_file_without_the_copyright_line_as_a_line_is_found(tmp_path, line):
    problem = _license_file_problem(_built(tmp_path, license_text=GOOD_LICENSE.replace(COPYRIGHT, line)))
    assert "bundles a LICENSE without the line" in problem


def test_a_bundled_license_file_other_than_this_trees_is_found(tmp_path):
    assert "other than this tree's LICENSE" in _stale_license_problem(_built(tmp_path), GOOD_LICENSE + "\n")


def test_a_distribution_bundling_no_license_file_is_left_to_the_bundled_file_check(tmp_path):
    """Reinstalling would not bundle one; ``_license_file_problem`` says what would."""
    dist = _built(tmp_path, license_text=None)
    assert _stale_license_problem(dist, GOOD_LICENSE) is None
    assert "does not bundle it" in _license_file_problem(dist)


def test_a_direct_url_requirement_is_found_among_others(tmp_path):
    direct = 'pandas @ https://example.org/pandas-2.0.tar.gz ; extra == "docs"'
    metadata = GOOD_METADATA[:-1] + [f"Requires-Dist: {direct}", GOOD_METADATA[-1]]
    assert f"instead of {[direct]!r}" in _direct_url_problem(_built(tmp_path, metadata))


@pytest.mark.parametrize("url", [None, f"Documentation, {DOCS_URL}/en/latest", f"Docs, {DOCS_URL}"])
def test_a_missing_or_other_documentation_url_is_found_among_others(tmp_path, url):
    """The Documentation URL sits between two other project URLs; ``url`` takes its place, or nothing does."""
    i = GOOD_METADATA.index(f"Project-URL: {DOCUMENTATION}")
    assert [GOOD_METADATA[i - 1][:12], GOOD_METADATA[i + 1][:12]] == ["Project-URL:"] * 2
    metadata = GOOD_METADATA[:i] + ([] if url is None else [f"Project-URL: {url}"]) + GOOD_METADATA[i + 1:]
    assert f"without {DOCUMENTATION!r}" in _documentation_url_problem(_built(tmp_path, metadata))


def test_a_distribution_without_project_urls_is_found(tmp_path):
    assert f"without {DOCUMENTATION!r}" in _documentation_url_problem(_built(tmp_path, _without("Project-URL")))
