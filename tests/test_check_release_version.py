"""tools/check_release_version.py, the version guard of .github/workflows/publish.yml (#189): the built wheel and sdist
must be the release tag's version without its leading v, and neither a dev nor a local version."""

import os
import subprocess
import sys
import tarfile
import zipfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GUARD = os.path.join(ROOT, "tools", "check_release_version.py")


def _dist(tmp_path, version, sdist_versions=None):
    """A dist directory with one wheel, holding only a METADATA whose version is `version`, and an empty sdist named
    for each of `sdist_versions` (default: `version` alone)."""
    dist = tmp_path / "dist"
    dist.mkdir()
    with zipfile.ZipFile(dist / f"rocksteady-{version}-py3-none-any.whl", "w") as wheel:
        wheel.writestr(f"rocksteady-{version}.dist-info/METADATA",
                       f"Metadata-Version: 2.4\nName: rocksteady\nVersion: {version}\n\nThe README.\n")
    for sdist_version in [version] if sdist_versions is None else sdist_versions:
        with tarfile.open(dist / f"rocksteady-{sdist_version}.tar.gz", "w:gz"):
            pass
    return dist


# The guard imports packaging, which pytest requires: the test extra and CI's jobs that install pytest have it.
def _guard(*args):
    return subprocess.run([sys.executable, GUARD, *map(str, args)], capture_output=True, text=True, check=False)


# A release candidate is a pre-release but not a dev version: it passes.
@pytest.mark.parametrize("version", ["0.6.0", "0.6.0rc1"])
def test_a_release_built_at_its_tag_passes(tmp_path, version):
    result = _guard(f"v{version}", _dist(tmp_path, version))
    assert result.returncode == 0, result.stderr
    assert f"rocksteady {version}, from tag v{version}" in result.stdout


def test_a_tag_of_another_version_fails(tmp_path):
    result = _guard("v0.6.1", _dist(tmp_path, "0.6.0"))
    assert result.returncode == 1
    assert "built '0.6.0', but the release is tagged 'v0.6.1'" in result.stderr


def test_a_tag_without_its_v_fails(tmp_path):
    result = _guard("0.6.0", _dist(tmp_path, "0.6.0"))
    assert result.returncode == 1
    assert "release tag '0.6.0' does not start with v" in result.stderr


# The tag less its first character must equal the built version as a string: neither less every leading v, nor
# equal as a version (0.6 == 0.6.0).
@pytest.mark.parametrize("tag, version", [("vv0.6.0", "0.6.0"), ("v0.6.0", "0.6")])
def test_a_tag_that_is_not_exactly_v_and_the_version_fails(tmp_path, tag, version):
    result = _guard(tag, _dist(tmp_path, version))
    assert result.returncode == 1
    assert f"built {version!r}, but the release is tagged {tag!r}" in result.stderr


def test_a_version_that_is_not_pep_440_fails(tmp_path):
    result = _guard("vsoon", _dist(tmp_path, "soon"))
    assert result.returncode == 1
    assert "built 'soon', which is not a version" in result.stderr


@pytest.mark.parametrize("with_dist, extra", [(False, []), (True, ["more"])])
def test_other_than_two_arguments_fail(tmp_path, with_dist, extra):
    dist = _dist(tmp_path, "0.6.0")
    result = _guard("v0.6.0", *([dist] if with_dist else []), *extra)
    assert result.returncode == 2
    assert "usage: python tools/check_release_version.py TAG DIST" in result.stderr


def test_a_dev_version_fails_at_its_own_tag(tmp_path):
    result = _guard("v0.6.0.dev1", _dist(tmp_path, "0.6.0.dev1"))
    assert result.returncode == 1
    assert "built '0.6.0.dev1', a dev or local version" in result.stderr


def test_a_local_version_fails_at_its_own_tag(tmp_path):
    result = _guard("v0.6.0+g1234abc", _dist(tmp_path, "0.6.0+g1234abc"))
    assert result.returncode == 1
    assert "built '0.6.0+g1234abc', a dev or local version" in result.stderr


@pytest.mark.parametrize("sdist_versions, held", [(["0.5.1"], "rocksteady-0.5.1.tar.gz"),
                                                   (["0.6.0", "0.6.1"], "rocksteady-0.6.0.tar.gz, rocksteady-0.6.1.tar.gz"),
                                                   ([], "no sdist")])
def test_any_sdists_but_the_one_of_that_version_fail(tmp_path, sdist_versions, held):
    result = _guard("v0.6.0", _dist(tmp_path, "0.6.0", sdist_versions))
    assert result.returncode == 1
    assert f"holds {held}, not rocksteady-0.6.0.tar.gz alone" in result.stderr


def test_a_second_wheel_fails(tmp_path):
    dist = _dist(tmp_path, "0.6.0")
    (dist / "rocksteady-0.5.1-py3-none-any.whl").write_bytes((dist / "rocksteady-0.6.0-py3-none-any.whl").read_bytes())
    result = _guard("v0.6.0", dist)
    assert result.returncode == 1
    assert ("holds rocksteady-0.5.1-py3-none-any.whl, rocksteady-0.6.0-py3-none-any.whl, not one wheel"
            in result.stderr)


def test_no_wheel_fails(tmp_path):
    dist = _dist(tmp_path, "0.6.0")
    (dist / "rocksteady-0.6.0-py3-none-any.whl").unlink()
    result = _guard("v0.6.0", dist)
    assert result.returncode == 1
    assert "holds no wheel, not one wheel" in result.stderr
