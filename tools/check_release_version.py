"""
The version guard of the publish workflow (.github/workflows/publish.yml, #189).

    python tools/check_release_version.py TAG DIST

``TAG`` is the release's tag (``vX.Y.Z``); ``DIST`` is the directory ``python -m build`` wrote.

The built version comes from ``rocksteady.__version__``, not from the tag; this guard is what ties the two together.
It exits with status 1, saying why, unless ``TAG`` starts with ``v``, ``DIST`` holds one wheel, the version in that
wheel's METADATA is a PEP 440 version that is neither a dev nor a local version and is the same string as ``TAG``
without its first character, and ``DIST`` holds one sdist, ``rocksteady-<version>.tar.gz``. Any other number of
arguments exits with status 2. Needs ``packaging``.
"""

import glob
import os
import sys
import zipfile
from email.parser import HeaderParser

from packaging.version import InvalidVersion, Version


def built_version(dist):
    """The version in the METADATA of the one wheel in ``dist``."""
    wheels = sorted(glob.glob(os.path.join(dist, "*.whl")))
    if len(wheels) != 1:
        names = ", ".join(os.path.basename(w) for w in wheels) or "no wheel"
        sys.exit(f"check_release_version: {dist} holds {names}, not one wheel; build once, into an empty directory")
    with zipfile.ZipFile(wheels[0]) as wheel:
        (metadata,) = [n for n in wheel.namelist() if n.endswith(".dist-info/METADATA")]
        return HeaderParser().parsestr(wheel.read(metadata).decode())["Version"]


def main(argv):
    if len(argv) != 2:
        print("usage: python tools/check_release_version.py TAG DIST", file=sys.stderr)
        sys.exit(2)
    tag, dist = argv
    if not tag.startswith("v"):
        sys.exit(f"check_release_version: release tag {tag!r} does not start with v; tag the release vX.Y.Z")
    expected = tag[1:]
    version = built_version(dist)
    try:
        parsed = Version(version)
    except InvalidVersion:
        sys.exit(f"check_release_version: built {version!r}, which is not a version; set rocksteady.__version__ to "
                 "the release's version")
    if parsed.is_devrelease or parsed.local is not None:
        sys.exit(f"check_release_version: built {version!r}, a dev or local version, not a release; set "
                 "rocksteady.__version__ to the release's version")
    if version != expected:
        sys.exit(f"check_release_version: built {version!r}, but the release is tagged {tag!r}; set "
                 f"rocksteady.__version__ to {expected!r}, or tag the release v{version}")
    sdists = sorted(os.path.basename(p) for p in glob.glob(os.path.join(dist, "*.tar.gz")))
    if sdists != [f"rocksteady-{version}.tar.gz"]:
        sys.exit(f"check_release_version: {dist} holds {', '.join(sdists) or 'no sdist'}, not "
                 f"rocksteady-{version}.tar.gz alone; build the wheel and sdist together, from one checkout")
    print(f"{dist}: rocksteady {version}, from tag {tag}")


if __name__ == "__main__":
    main(sys.argv[1:])
