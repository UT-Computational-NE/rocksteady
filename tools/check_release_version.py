"""
The version guard of the publish workflow (.github/workflows/publish.yml, #189).

    python tools/check_release_version.py TAG DIST

``TAG`` is the release's tag (``vX.Y.Z``); ``DIST`` is the directory ``python -m build`` wrote.

The built version comes from ``rocksteady.__version__``, not from the tag; this guard is what ties the two together.
It exits with status 1, saying why and what to change, unless ``TAG`` starts with ``v``, ``DIST`` holds one wheel, the
version in that wheel's METADATA is a PEP 440 version that is neither a dev nor a local version and is the same string
as ``TAG`` without its first character, and ``DIST`` holds one sdist, ``rocksteady-<version>.tar.gz``. Any other
number of arguments exits with status 2. A wheel that is not a zip holding one ``.dist-info/METADATA`` raises instead.
Needs ``packaging``.
"""

import glob
import os
import sys
import zipfile
from email.parser import HeaderParser

from packaging.version import InvalidVersion, Version


def fail(message):
    sys.exit(f"check_release_version: {message}")


def built_version(dist):
    """The version in the METADATA of the one wheel in ``dist``."""
    wheels = sorted(glob.glob(os.path.join(dist, "*.whl")))
    if len(wheels) != 1:
        names = ", ".join(os.path.basename(w) for w in wheels) or "no wheel"
        fail(f"{dist} holds {names}, not one wheel; build once, into an empty directory")
    with zipfile.ZipFile(wheels[0]) as wheel:
        (metadata,) = [n for n in wheel.namelist() if n.endswith(".dist-info/METADATA")]
        return HeaderParser().parsestr(wheel.read(metadata).decode())["Version"]


def mismatch_advice(expected, version):
    """What to change when the tag, less its ``v``, is ``expected`` and the built version is ``version``: advice that
    makes the guard pass when followed. ``version`` is already a release, so retagging always works."""
    try:
        parsed = Version(expected)
    except InvalidVersion:
        return f", which names no version; tag the release v{version}"
    named = str(parsed)  # what setuptools builds when rocksteady.__version__ is set to expected
    if named == version:  # setting rocksteady.__version__ to the tag's spelling would build the same version again
        return f", another spelling of that version; tag the release v{version}"
    if parsed.is_devrelease or parsed.local is not None:  # setting it would be refused as a dev or local version
        return f", a dev or local version; tag the release v{version}"
    if named != expected:  # setting it would build named, which this tag would refuse as another spelling
        return f"; set rocksteady.__version__ to {named!r} and tag the release v{named}, or tag the release v{version}"
    return f"; set rocksteady.__version__ to {expected!r}, or tag the release v{version}"


def main(argv):
    if len(argv) != 2:
        print("usage: python tools/check_release_version.py TAG DIST", file=sys.stderr)
        sys.exit(2)
    tag, dist = argv
    if not tag.startswith("v"):
        fail(f"release tag {tag!r} does not start with v; tag the release vX.Y.Z")
    expected = tag[1:]
    version = built_version(dist)
    try:
        parsed = Version(version)
    except InvalidVersion:
        fail(f"built {version!r}, which is not a version; set rocksteady.__version__ to a PEP 440 version")
    if parsed.is_devrelease or parsed.local is not None:
        fail(f"built {version!r}, a dev or local version, not a release; set rocksteady.__version__ to a version "
             "without .devN or +local, and tag the release v<that version>")
    if version != expected:
        fail(f"built {version!r}, but the release is tagged {tag!r}{mismatch_advice(expected, version)}")
    sdists = sorted(os.path.basename(p) for p in glob.glob(os.path.join(dist, "*.tar.gz")))
    if sdists != [f"rocksteady-{version}.tar.gz"]:
        fail(f"{dist} holds {', '.join(sdists) or 'no sdist'}, not rocksteady-{version}.tar.gz alone; build the wheel "
             "and sdist together, into an empty directory")
    print(f"{dist}: rocksteady {version}, from tag {tag}")


if __name__ == "__main__":
    main(sys.argv[1:])
