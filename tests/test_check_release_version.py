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


def _dist(tmp_path, version, sdist_version=None):
    """A dist directory as `python -m build` leaves it: one wheel, whose METADATA holds `version`, and one sdist."""
    dist = tmp_path / "dist"
    dist.mkdir()
    with zipfile.ZipFile(dist / f"rocksteady-{version}-py3-none-any.whl", "w") as wheel:
        wheel.writestr(f"rocksteady-{version}.dist-info/METADATA",
                       f"Metadata-Version: 2.4\nName: rocksteady\nVersion: {version}\n\nThe README.\n")
    with tarfile.open(dist / f"rocksteady-{sdist_version or version}.tar.gz", "w:gz"):
        pass
    return dist


def _guard(tag, dist):
    return subprocess.run([sys.executable, GUARD, tag, str(dist)], capture_output=True, text=True, check=False)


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
    assert "release tag '0.6.0' is not vX.Y.Z" in result.stderr


def test_a_dev_version_fails_at_its_own_tag(tmp_path):
    result = _guard("v0.6.0.dev1", _dist(tmp_path, "0.6.0.dev1"))
    assert result.returncode == 1
    assert "built '0.6.0.dev1', a dev or local version" in result.stderr


def test_a_local_version_fails_at_its_own_tag(tmp_path):
    result = _guard("v0.6.0+g1234abc", _dist(tmp_path, "0.6.0+g1234abc"))
    assert result.returncode == 1
    assert "built '0.6.0+g1234abc', a dev or local version" in result.stderr


def test_an_sdist_of_another_version_fails(tmp_path):
    result = _guard("v0.6.0", _dist(tmp_path, "0.6.0", sdist_version="0.5.1"))
    assert result.returncode == 1
    assert "holds rocksteady-0.5.1.tar.gz, not rocksteady-0.6.0.tar.gz alone" in result.stderr


def test_a_second_wheel_fails(tmp_path):
    dist = _dist(tmp_path, "0.6.0")
    (dist / "rocksteady-0.5.1-py3-none-any.whl").write_bytes((dist / "rocksteady-0.6.0-py3-none-any.whl").read_bytes())
    result = _guard("v0.6.0", dist)
    assert result.returncode == 1
    assert ("holds rocksteady-0.5.1-py3-none-any.whl, rocksteady-0.6.0-py3-none-any.whl, not one wheel"
            in result.stderr)
