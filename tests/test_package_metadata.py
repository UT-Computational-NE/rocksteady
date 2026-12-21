"""
The installed rocksteady distribution's metadata: what ``pip install`` delivers, not the source tree (#187). The test
jobs check the editable install, and CI's build job the wheel, by running the sdist's tests against it.
"""

import importlib.metadata as md

import pytest
from packaging.requirements import Requirement  # a dependency of pytest

COPYRIGHT = "Copyright (c) 2026, Board of Regents, The University of Texas System"


@pytest.fixture(name="dist", scope="module")
def _dist():
    """
    The rocksteady distribution an installer installed, first on sys.path as an import finds it. It has a RECORD
    (the specification for recording installed packages), which the egg-info that ``pip install -e`` leaves in
    src/ lacks: that egg-info, first on sys.path in a checkout, bundles no license file.
    """
    installed = [d for d in md.distributions(name="rocksteady") if d.read_text("RECORD") is not None]
    assert installed, ("No installed rocksteady distribution: install the package (pip install -e . from the "
                       "main checkout, or the wheel) into the environment that runs the tests.")
    return installed[0]


def _which(dist):
    """The distribution, for a failure message: a stale install is fixed by reinstalling it."""
    return f"rocksteady {dist.version}, installed at {dist.locate_file('')} (if that install is stale, reinstall it)"


def test_the_license_is_declared_as_an_spdx_expression(dist):
    expression = dist.metadata.get("License-Expression")
    assert expression == "BSD-3-Clause", (
        f"{_which(dist)} declares the license expression {expression!r}, not 'BSD-3-Clause': keep "
        f"license = \"BSD-3-Clause\" in the [project] table of pyproject.toml.")


def test_the_bundled_license_file_names_the_board_of_regents_as_copyright_holder(dist):
    files = dist.metadata.get_all("License-File") or []
    assert "LICENSE" in files, (f"{_which(dist)} lists no license file LICENSE: keep "
                               f"license-files = [\"LICENSE\"] in the [project] table of pyproject.toml.")
    text = dist.read_text("licenses/LICENSE")
    assert text is not None, (f"{_which(dist)} lists LICENSE but does not bundle it at licenses/LICENSE: build "
                              f"it with setuptools 77 or later (pyproject.toml's build-system).")
    assert COPYRIGHT in text.splitlines(), (
        f"{_which(dist)} bundles a LICENSE without the line {COPYRIGHT!r}: put it back in LICENSE (docs/adr/0003).")


def test_no_requirement_is_a_direct_url(dist):
    """PyPI rejects a distribution with a requirement ``name @ url``."""
    direct = [r for r in dist.requires or [] if Requirement(r).url is not None]
    assert not direct, (f"{_which(dist)} has direct-URL requirements, which PyPI rejects: depend on a "
                        f"released version instead of {direct} in pyproject.toml.")
