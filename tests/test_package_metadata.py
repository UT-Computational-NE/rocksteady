"""
The installed rocksteady distribution's metadata: what ``pip install`` delivers, not the source tree (#187), and the
citation file beside it, which must give its version (#190). The test jobs check the editable install, and CI's build
job the wheel, by running the sdist's tests against it, with the citation file at the root of the checkout or sdist.

An editable install's metadata, its bundled license file included, is a copy made when it was installed. So outside
an sdist, the installed license file is also compared with this tree's LICENSE, a checkout's or a worktree's: a
LICENSE edited since the install then fails locally. An edit to pyproject.toml shows only once the package is
reinstalled, or in CI. An sdist's tests run against a wheel built from it, and the sdist has a LICENSE only while
pyproject.toml lists it, so there the bundled-file check alone says what is wrong. Each check returns what is wrong
with a distribution, so that the tests at the end run it on distributions built here as well.
"""

import email.utils
import importlib.metadata as md
import os
import re

import pytest
from packaging.requirements import Requirement  # a dependency of pytest

import rocksteady

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# An unpacked sdist has PKG-INFO at its root, a checkout does not (as in tests/test_import_source.py).
IN_SDIST = os.path.exists(os.path.join(ROOT, "PKG-INFO"))
COPYRIGHT = "Copyright (c) 2026, Board of Regents, The University of Texas System"
AUTHOR = ("Nicholas Patrick Luciano", "nicholas.luciano@austin.utexas.edu")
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


def _person_problem(dist, role):
    """
    What is wrong with ``dist``'s ``role``, "Author" or "Maintainer", or None. Core metadata gives a person with an
    email as an address in the role's -email field; one without an email is not enough.
    """
    field = f"{role}-email"
    given = dist.metadata.get_all(field) or []
    if AUTHOR not in email.utils.getaddresses(given):
        name, address = AUTHOR
        return (f"{_which(dist)} does not name {name} <{address}> in {field}, "
                f"{f'which is {given}' if given else 'which it does not have'}: list {{ name = \"{name}\", email = \"{address}\" }} in "
                f"{role.lower()}s in the [project] table of pyproject.toml.")
    return None


def _citation_problem(dist, root):
    """
    What is wrong with the citation file at ``root``, or None: its one top-level ``version`` must be ``dist``'s. It
    is read as text, so the test extra needs no YAML parser, and only in double quotes, where YAML reads the text as
    written (it reads a plain 1.10 as the number 1.1).
    """
    path = os.path.join(root, "CITATION.cff")
    if not os.path.exists(path):
        return (f"There is no citation file at {path}: restore CITATION.cff, and keep it listed in MANIFEST.in so "
                f"that the sdist ships it.")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    fix = f"set version to \"{dist.version}\" and date-released to the release's date in {path}"
    keys = len(re.findall(r"""^(?:version|"version"|'version')[ \t]*:""", text, re.M))
    if keys > 1:
        return f"The citation file {path} has {keys} top-level versions: keep one, {fix}."
    found = re.search(r'^version:[ \t]+"([^"]*)"(?:[ \t]+(?:#.*)?)?$', text, re.M)
    if found is None:
        return f"The citation file {path} has no top-level version in double quotes: {fix}."
    cited = found.group(1)
    if cited != dist.version:
        return f"The citation file gives version {cited!r}, but {_which(dist)}: {fix}."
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


@pytest.mark.parametrize("role", ["Author", "Maintainer"])
def test_the_author_is_named_in_full_as_author_and_as_maintainer(dist, role):
    problem = _person_problem(dist, role)
    assert problem is None, problem


def test_the_citation_file_gives_the_installed_version(dist):
    problem = _citation_problem(dist, ROOT)
    assert problem is None, problem


def test_no_requirement_is_a_direct_url(dist):
    problem = _direct_url_problem(dist)
    assert problem is None, problem


def test_the_documentation_url_is_a_project_url(dist):
    problem = _documentation_url_problem(dist)
    assert problem is None, problem


# The checks, on distributions built in a temporary directory: each passes the good one and finds each fault.

GOOD_METADATA = ["Metadata-Version: 2.4", "Name: rocksteady", "Version: 0.0",
                 "Author-email: Nicholas Patrick Luciano <nicholas.luciano@austin.utexas.edu>",
                 "Maintainer-email: Nicholas Patrick Luciano <nicholas.luciano@austin.utexas.edu>",
                 "License-Expression: BSD-3-Clause", "License-File: LICENSE",
                 "Project-URL: Homepage, https://github.com/UT-Computational-NE/rocksteady",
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
            _direct_url_problem(dist), _documentation_url_problem(dist), _person_problem(dist, "Author"),
            _person_problem(dist, "Maintainer")] == [None] * 7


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


@pytest.mark.parametrize("role", ["Author", "Maintainer"])
@pytest.mark.parametrize("lines", [[],
                                   ["{role}: Nicholas Patrick Luciano"],
                                   ["{role}-email: Nicholas Luciano <nicholas.luciano@austin.utexas.edu>"],
                                   ["{role}-email: Nicholas Patrick Luciano <npl436@eid.utexas.edu>"]])
def test_a_role_without_the_author_named_in_full_with_the_email_is_found(tmp_path, role, lines):
    metadata = _without(f"{role}-email") + [line.format(role=role) for line in lines]
    assert f"does not name Nicholas Patrick Luciano <nicholas.luciano@austin.utexas.edu> in {role}-email" in (
        _person_problem(_built(tmp_path, metadata), role))


@pytest.mark.parametrize("lines, says", [([], "which it does not have"),
                                         (["Author-email: Jane Doe <jane@example.org>"],
                                          "which is ['Jane Doe <jane@example.org>']")])
def test_the_role_field_found_wanting_is_quoted_or_named_as_missing(tmp_path, lines, says):
    problem = _person_problem(_built(tmp_path, _without("Author-email") + lines), "Author")
    assert f"in Author-email, {says}: list" in problem


def test_an_author_between_other_authors_passes(tmp_path):
    metadata = _without("Author-email") + [
        'Author-email: "Doe, Jane" <jane@example.org>, Nicholas Patrick Luciano <nicholas.luciano@austin.utexas.edu>, '
        'Joe Bloggs <joe@example.org>']
    assert _person_problem(_built(tmp_path, metadata), "Author") is None


def _cited(tmp_path, text):
    (tmp_path / "CITATION.cff").write_text(text)
    return tmp_path


CFF = "cff-version: 1.2.0\ntitle: rocksteady\n{version}\ndate-released: 2026-10-24\n"


@pytest.mark.parametrize("line", ['version: "0.0"', 'version:   "0.0"  # the release', 'version: "0.0" # "0.1"',
                                  'version: "0.0"   ', 'version:\t"0.0"'])
def test_the_citation_file_with_the_distributions_version_passes(tmp_path, line):
    dist = _built(tmp_path)
    assert _citation_problem(dist, _cited(tmp_path, CFF.format(version=line))) is None


@pytest.mark.parametrize("line, cited", [('version: "0.1"', "0.1"), ('version: "0.0.0"', "0.0.0"),
                                         ('version: "0.0.dev1"', "0.0.dev1"), ('version: "0"', "0")])
def test_a_citation_file_with_another_version_is_found(tmp_path, line, cited):
    problem = _citation_problem(_built(tmp_path), _cited(tmp_path, CFF.format(version=line)))
    assert f"gives version {cited!r}, but rocksteady 0.0" in problem
    assert 'set version to "0.0" and date-released' in problem


@pytest.mark.parametrize("line", ["", 'references:\n  - version: "0.0"', '# version: "0.0"', "version:",
                                  'version:"0.0"', 'version: "0.0"x'])
def test_a_citation_file_without_a_top_level_version_is_found(tmp_path, line):
    problem = _citation_problem(_built(tmp_path), _cited(tmp_path, CFF.format(version=line)))
    assert 'has no top-level version in double quotes: set version to "0.0"' in problem


@pytest.mark.parametrize("line", ["version: 0.0", "version: '0.0'", "version: 0.0 # the release"])
def test_a_citation_file_version_not_in_double_quotes_is_found(tmp_path, line):
    """YAML reads a plain 0.0 as a number, and 1.10 as 1.1: GitHub would cite that, whatever the text says."""
    problem = _citation_problem(_built(tmp_path), _cited(tmp_path, CFF.format(version=line)))
    assert 'has no top-level version in double quotes: set version to "0.0"' in problem


@pytest.mark.parametrize("second", ['version: "0.1"', "version : 0.1", '"version": "0.1"', "'version' : 0.1"])
def test_a_citation_file_with_two_top_level_versions_is_found(tmp_path, second):
    """A YAML parser that allows a repeated key reads the last; neither may stand for the file's version."""
    problem = _citation_problem(_built(tmp_path), _cited(tmp_path, CFF.format(version='version: "0.0"\n' + second)))
    assert 'has 2 top-level versions: keep one, set version to "0.0"' in problem


def test_a_missing_citation_file_is_found(tmp_path):
    assert "There is no citation file" in _citation_problem(_built(tmp_path), tmp_path)


@pytest.mark.parametrize("url", [None, f"Documentation, {DOCS_URL}/en/latest", f"Docs, {DOCS_URL}"])
def test_a_missing_or_other_documentation_url_is_found_among_others(tmp_path, url):
    """The Documentation URL sits between two other project URLs; ``url`` takes its place, or nothing does."""
    i = GOOD_METADATA.index(f"Project-URL: {DOCUMENTATION}")
    assert [GOOD_METADATA[i - 1][:12], GOOD_METADATA[i + 1][:12]] == ["Project-URL:"] * 2
    metadata = GOOD_METADATA[:i] + ([] if url is None else [f"Project-URL: {url}"]) + GOOD_METADATA[i + 1:]
    assert f"without {DOCUMENTATION!r}" in _documentation_url_problem(_built(tmp_path, metadata))


def test_a_distribution_without_project_urls_is_found(tmp_path):
    assert f"without {DOCUMENTATION!r}" in _documentation_url_problem(_built(tmp_path, _without("Project-URL")))
