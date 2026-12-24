"""
The differences in rocksteady's public API between two refs, for checking a release's Upgrading list (#207; see
docs/agents/coding-standards.md's *A release's Upgrading list is checked against the code at both tags*).

    python tools/diff_api.py OLD_REF [NEW_REF]

Run it inside the repository. ``NEW_REF`` defaults to ``HEAD``, so uncommitted changes are not compared. Each ref's
``src`` is extracted with ``git archive`` into a temporary directory, and ``rocksteady`` is imported from that
extraction in a process of its own, which records:

- the field names, in order, of every public dataclass;
- the signature of every public function and public class, and of each public method of a public class: a function,
  static method or class method in the class's own ``__dict__``.

A public name has no leading underscore, sits in a module whose dotted name has no part with one, and is defined in
that module (its ``__module__``), not imported into it. So a public name re-exported from a private module is not
compared, and neither is a property, a constant or a nested class. A signature is ``str(inspect.signature(...))``,
with any `` at 0x...`` address in it removed, so that a default's address does not differ between the two processes,
or ``<no signature>`` when ``inspect`` gives none (an exception class, for one).

It prints each difference, sorted by qualified name, as an entry of three lines: the qualified name and what differs
(``fields`` or ``signature``), then ``  old: `` and ``  new: `` with the two values, ``None`` on the side that has
none: where the name is missing, or, for ``fields``, where the class is not a dataclass. It prints nothing when there is no difference, and exits with status 0 either way. It exits with status 1,
saying why, when ``git archive`` fails, when importing a ref's ``rocksteady`` raises, or when the ``rocksteady``
imported for a ref does not come from that ref's extraction, which happens when the extraction holds no importable
``rocksteady`` and another copy (an install in the environment, a directory on ``PYTHONPATH``) is found instead. Any
other number of arguments exits with status 2.
"""

import dataclasses
import importlib
import inspect
import io
import json
import os
import pkgutil
import re
import subprocess
import sys
import tarfile
import tempfile

TOOLS = os.path.dirname(os.path.abspath(__file__))


def fail(message):
    sys.exit(f"diff_api: {message}")


def _signature(obj):
    try:
        text = str(inspect.signature(obj))
    except (TypeError, ValueError):  # a callable without one, such as some builtin bases' constructors
        return "<no signature>"
    return re.sub(r" at 0x[0-9a-fA-F]+", "", text)


def _public(name):
    return not any(part.startswith("_") for part in name.split("."))


def entries(src, ref):
    """The ``(qualified name, what, value)`` of each field list and signature of the rocksteady imported from ``src``,
    which must come from there."""
    sys.path.insert(0, src)
    rocksteady = importlib.import_module("rocksteady")
    origin = getattr(rocksteady, "__file__", None)
    if origin is None or not os.path.realpath(origin).startswith(os.path.realpath(src) + os.sep):
        fail(f"{ref}: rocksteady was imported from {origin}, not from {ref}'s src/; check that {ref} has "
             "src/rocksteady/__init__.py")
    modules = [rocksteady] + [importlib.import_module(m.name)
                              for m in pkgutil.walk_packages(rocksteady.__path__, "rocksteady.") if _public(m.name)]
    entries = []
    for module in modules:
        for name, obj in vars(module).items():
            if name.startswith("_") or getattr(obj, "__module__", None) != module.__name__:
                continue
            qualified = f"{module.__name__}.{name}"
            if inspect.isfunction(obj):
                entries.append((qualified, "signature", _signature(obj)))
            elif inspect.isclass(obj):
                if dataclasses.is_dataclass(obj):
                    entries.append((qualified, "fields", repr(tuple(f.name for f in dataclasses.fields(obj)))))
                entries.append((qualified, "signature", _signature(obj)))
                for attr, member in vars(obj).items():
                    if not attr.startswith("_") and (inspect.isfunction(member)
                                                     or isinstance(member, (staticmethod, classmethod))):
                        entries.append((f"{qualified}.{attr}", "signature", _signature(getattr(obj, attr))))
    return entries


def print_entries(src, ref):
    """Print ``entries(src, ref)`` as JSON. The child process that :func:`snapshot` starts runs this."""
    print(json.dumps(entries(src, ref)))


def snapshot(ref):
    """The entries of ``ref``'s rocksteady, as a mapping from ``(qualified name, what)`` to the value."""
    archive = subprocess.run(["git", "archive", "--format=tar", ref, "src"], capture_output=True, check=False)
    if archive.returncode != 0:
        fail(f"git archive {ref} src failed: {archive.stderr.decode().strip()}")
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
            if hasattr(tarfile, "data_filter"):  # refuses links and paths that leave tmp; Python 3.10.12 and later
                tar.extractall(tmp, filter="data")
            else:
                tar.extractall(tmp)
        src = os.path.join(tmp, "src")
        child = subprocess.run(
            [sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); import diff_api; "
             "diff_api.print_entries(sys.argv[2], sys.argv[3])", TOOLS, src, ref],
            cwd=tmp, capture_output=True, text=True, check=False)
    if child.returncode != 0:
        sys.stderr.write(child.stderr)
        sys.exit(1)
    return {(name, what): value for name, what, value in json.loads(child.stdout)}


def main(argv):
    if len(argv) not in (1, 2):
        print("usage: python tools/diff_api.py OLD_REF [NEW_REF]", file=sys.stderr)
        sys.exit(2)
    old_ref, new_ref = argv[0], argv[1] if len(argv) == 2 else "HEAD"
    old, new = snapshot(old_ref), snapshot(new_ref)
    for key in sorted(old.keys() | new.keys()):
        if old.get(key) != new.get(key):
            print(f"{key[0]} {key[1]}\n  old: {old.get(key)}\n  new: {new.get(key)}")


if __name__ == "__main__":
    main(sys.argv[1:])
