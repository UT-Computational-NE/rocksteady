"""tools/check_release_version.py, the version guard of .github/workflows/publish.yml (#189): the built wheel and sdist
must be the release tag's version without its leading v, and neither a dev nor a local version. Each refusal's whole
message is pinned, its advice included."""

import os
import subprocess
import sys
import tarfile
import zipfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GUARD = os.path.join(ROOT, "tools", "check_release_version.py")


def _dist(tmp_path, version, sdists=None, wheel_version=None):
    """A dist directory with one wheel, named for `wheel_version` (default: `version`) and holding only a METADATA whose
    version is `version`, and an empty tar archive for each name in `sdists` (default: `rocksteady-<version>.tar.gz`
    alone)."""
    dist = tmp_path / "dist"
    dist.mkdir()
    with zipfile.ZipFile(dist / f"rocksteady-{wheel_version or version}-py3-none-any.whl", "w") as wheel:
        wheel.writestr(f"rocksteady-{version}.dist-info/METADATA",
                       f"Metadata-Version: 2.4\nName: rocksteady\nVersion: {version}\n\nThe README.\n")
    for sdist in [f"rocksteady-{version}.tar.gz"] if sdists is None else sdists:
        with tarfile.open(dist / sdist, "w:gz"):
            pass
    return dist


# The guard imports packaging, which pytest requires: the test extra and CI's jobs that install pytest have it.
def _guard(*args):
    return subprocess.run([sys.executable, GUARD, *map(str, args)], capture_output=True, text=True, check=False)


def _refused(tag, dist):
    """The guard's message, without its prefix, after it exits with status 1."""
    result = _guard(tag, dist)
    assert result.returncode == 1, result.stdout
    assert result.stderr.startswith("check_release_version: "), result.stderr
    return result.stderr.removeprefix("check_release_version: ").rstrip("\n")


# A release candidate is a pre-release, and 0.6.0.post1 a post-release, but neither is a dev version: both pass.
@pytest.mark.parametrize("version", ["0.6.0", "0.6.0rc1", "0.6.0.post1"])
def test_a_release_built_at_its_tag_passes(tmp_path, version):
    dist = _dist(tmp_path, version)
    result = _guard(f"v{version}", dist)
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"{dist}: rocksteady {version}, from tag v{version}\n"


def test_the_version_is_the_wheels_metadata_not_its_file_name(tmp_path):
    dist = _dist(tmp_path, "0.6.0", wheel_version="0.5.1")
    assert _refused("v0.5.1", dist) == (
        "built '0.6.0', but the release is tagged 'v0.5.1'; set rocksteady.__version__ to '0.5.1', or tag the release "
        "v0.6.0")


# The tag less its first character must equal the built version as a string, not merely as a version (0.6 == 0.6.0).
# The advice is to set the version the tag names, or to tag the built version.
@pytest.mark.parametrize("tag, version", [("v0.6.1", "0.6.0"), ("v0.6.0", "0.6")])
def test_a_tag_of_another_version_fails(tmp_path, tag, version):
    assert _refused(tag, _dist(tmp_path, version)) == (
        f"built {version!r}, but the release is tagged {tag!r}; set rocksteady.__version__ to {tag[1:]!r}, or tag the "
        f"release v{version}")


# A tag that names the built version in another spelling, which setuptools normalises: only retagging helps, since
# setting rocksteady.__version__ to the tag's spelling builds the same normalised version again. vv0.6.0 is such a
# spelling (packaging reads a leading v), so the tag is read less its first v only, not less every leading v.
@pytest.mark.parametrize("tag, version", [("v0.6.0-rc1", "0.6.0rc1"), ("vv0.6.0", "0.6.0")])
def test_a_tag_that_spells_the_version_another_way_fails(tmp_path, tag, version):
    assert _refused(tag, _dist(tmp_path, version)) == (
        f"built {version!r}, but the release is tagged {tag!r}, another spelling of that version; tag the release "
        f"v{version}")


# A tag that spells another version unnormalised: setting rocksteady.__version__ to the tag's spelling would build the
# normalised version, which that tag would then refuse as another spelling, so the advice names the normalised version
# for both.
@pytest.mark.parametrize("tag, named", [("v0.6.1-rc1", "0.6.1rc1"), ("vv0.6.1", "0.6.1")])
def test_a_tag_that_spells_another_version_unnormalised_fails(tmp_path, tag, named):
    assert _refused(tag, _dist(tmp_path, "0.6.0")) == (
        f"built '0.6.0', but the release is tagged {tag!r}; set rocksteady.__version__ to {named!r} and tag the "
        f"release v{named}, or tag the release v0.6.0")


# A tag that names a dev or local version: setting rocksteady.__version__ to it would be refused as one, so only
# retagging helps.
@pytest.mark.parametrize("tag", ["v0.6.1.dev1", "v0.6.1+abc"])
def test_a_tag_that_names_a_dev_or_local_version_fails(tmp_path, tag):
    assert _refused(tag, _dist(tmp_path, "0.6.0")) == (
        f"built '0.6.0', but the release is tagged {tag!r}, a dev or local version; tag the release v0.6.0")


def test_a_tag_that_names_no_version_fails(tmp_path):
    assert _refused("vnext", _dist(tmp_path, "0.6.0")) == (
        "built '0.6.0', but the release is tagged 'vnext', which names no version; tag the release v0.6.0")


# A capital V is not the v the tag must start with.
@pytest.mark.parametrize("tag", ["0.6.0", "V0.6.0"])
def test_a_tag_without_its_v_fails(tmp_path, tag):
    assert _refused(tag, _dist(tmp_path, "0.6.0")) == (
        f"release tag {tag!r} does not start with v; tag the release vX.Y.Z")


def test_a_version_that_is_not_pep_440_fails(tmp_path):
    assert _refused("vsoon", _dist(tmp_path, "soon")) == (
        "built 'soon', which is not a version; set rocksteady.__version__ to a PEP 440 version")


@pytest.mark.parametrize("with_dist, extra", [(False, []), (True, ["more"])])
def test_other_than_two_arguments_fail(tmp_path, with_dist, extra):
    dist = _dist(tmp_path, "0.6.0")
    result = _guard("v0.6.0", *([dist] if with_dist else []), *extra)
    assert result.returncode == 2
    assert result.stderr == "usage: python tools/check_release_version.py TAG DIST\n"


@pytest.mark.parametrize("version", ["0.6.0.dev1", "0.6.0+g1234abc"])
def test_a_dev_or_local_version_fails_at_its_own_tag(tmp_path, version):
    assert _refused(f"v{version}", _dist(tmp_path, version)) == (
        f"built {version!r}, a dev or local version, not a release; set rocksteady.__version__ to a version without "
        ".devN or +local, and tag the release v<that version>")


@pytest.mark.parametrize("sdists, held", [
    (["rocksteady-0.5.1.tar.gz"], "rocksteady-0.5.1.tar.gz"),
    (["rocksteady-0.6.0.tar.gz", "rocksteady-0.6.1.tar.gz"], "rocksteady-0.6.0.tar.gz, rocksteady-0.6.1.tar.gz"),
    (["other-0.6.0.tar.gz", "rocksteady-0.6.0.tar.gz"], "other-0.6.0.tar.gz, rocksteady-0.6.0.tar.gz"),
    ([], "no sdist"),
])
def test_any_sdists_but_the_one_of_that_version_fail(tmp_path, sdists, held):
    dist = _dist(tmp_path, "0.6.0", sdists)
    assert _refused("v0.6.0", dist) == (
        f"{dist} holds {held}, not rocksteady-0.6.0.tar.gz alone; build the wheel and sdist together, into an empty "
        "directory")


@pytest.mark.parametrize("stray", ["rocksteady-0.5.1-py3-none-any.whl", "other-0.6.0-py3-none-any.whl"])
def test_a_second_wheel_fails(tmp_path, stray):
    dist = _dist(tmp_path, "0.6.0")
    (dist / stray).write_bytes((dist / "rocksteady-0.6.0-py3-none-any.whl").read_bytes())
    held = ", ".join(sorted([stray, "rocksteady-0.6.0-py3-none-any.whl"]))
    assert _refused("v0.6.0", dist) == f"{dist} holds {held}, not one wheel; build once, into an empty directory"


def test_no_wheel_fails(tmp_path):
    dist = _dist(tmp_path, "0.6.0")
    (dist / "rocksteady-0.6.0-py3-none-any.whl").unlink()
    assert _refused("v0.6.0", dist) == f"{dist} holds no wheel, not one wheel; build once, into an empty directory"
