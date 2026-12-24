"""tools/diff_api.py, which lists the differences in public dataclass fields and signatures between two refs, for
checking a release's Upgrading list (#207). Each case of a difference, or of none, commits a toy src/rocksteady twice
and pins the whole output; the refusals and failures are checked by their exit status and by their message, or its
start or the last line of its traceback."""

import os
import subprocess
import sys
import textwrap

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, "tools", "diff_api.py")
# The test's own git settings only: no signing or hooks from the user's config, and a fixed author.
GIT_ENV = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", GIT_AUTHOR_NAME="test",
               GIT_AUTHOR_EMAIL="test@example.com", GIT_COMMITTER_NAME="test", GIT_COMMITTER_EMAIL="test@example.com")


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], env=GIT_ENV, capture_output=True, text=True,
                          check=True).stdout.strip()


def _commit(repo, files):
    """Commit ``files``, a mapping of paths under src/rocksteady to their text, as the whole of src/, and return the
    commit's SHA."""
    if not (repo / ".git").exists():
        repo.mkdir(parents=True, exist_ok=True)
        _git(repo, "init", "-q")
    _git(repo, "rm", "-rq", "--ignore-unmatch", "src")
    for path, text in files.items():
        file = repo / "src" / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(textwrap.dedent(text))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "commit")
    return _git(repo, "rev-parse", "HEAD")


def _tool(repo, *args, env=None):
    return subprocess.run([sys.executable, TOOL, *args], cwd=repo, env=env, capture_output=True, text=True,
                          check=False, timeout=120)


def _diff(tmp_path, old, new):
    """The tool's output for the commits of ``old`` and then ``new``, after it exits with status 0."""
    repo = tmp_path / "repo"
    old_sha, new_sha = _commit(repo, old), _commit(repo, new)
    result = _tool(repo, old_sha, new_sha)
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_a_dataclass_that_gains_a_field_prints_its_fields_and_signature(tmp_path):
    old = {"rocksteady/__init__.py": "", "rocksteady/shapes.py": """
        from dataclasses import dataclass


        @dataclass
        class Point:
            x: int
        """}
    new = {"rocksteady/__init__.py": "", "rocksteady/shapes.py": """
        from dataclasses import dataclass


        @dataclass
        class Point:
            x: int
            y: int = 0
        """}
    assert _diff(tmp_path, old, new) == (
        "rocksteady.shapes.Point fields\n"
        "  old: ('x',)\n"
        "  new: ('x', 'y')\n"
        "rocksteady.shapes.Point signature\n"
        "  old: (x: int) -> None\n"
        "  new: (x: int, y: int = 0) -> None\n")


def test_a_function_that_gains_a_keyword_prints_its_signature(tmp_path):
    old = {"rocksteady/__init__.py": "", "rocksteady/fit.py": "def fit(t, y):\n    pass\n"}
    new = {"rocksteady/__init__.py": "", "rocksteady/fit.py": "def fit(t, y, subtype=None):\n    pass\n"}
    assert _diff(tmp_path, old, new) == (
        "rocksteady.fit.fit signature\n"
        "  old: (t, y)\n"
        "  new: (t, y, subtype=None)\n")


def test_a_removed_function_is_none_on_the_new_side_and_an_added_one_on_the_old(tmp_path):
    old = {"rocksteady/__init__.py": "", "rocksteady/fit.py": "def gone(a):\n    pass\n"}
    new = {"rocksteady/__init__.py": "", "rocksteady/fit.py": "def came(b):\n    pass\n"}
    assert _diff(tmp_path, old, new) == (
        "rocksteady.fit.came signature\n"
        "  old: None\n"
        "  new: (b)\n"
        "rocksteady.fit.gone signature\n"
        "  old: (a)\n"
        "  new: None\n")


# A plain method, a static method and a class method each print their own signature, the class's unchanged.
def test_a_public_method_whose_signature_changes_prints_it(tmp_path):
    old = {"rocksteady/__init__.py": "", "rocksteady/model.py": """
        class Model:
            def update(self, x):
                pass

            @staticmethod
            def make(a):
                pass

            @classmethod
            def load(cls, path):
                pass
        """}
    new = {"rocksteady/__init__.py": "", "rocksteady/model.py": """
        class Model:
            def update(self, x, *, strict=True):
                pass

            @staticmethod
            def make(a, b):
                pass

            @classmethod
            def load(cls, path, mode="r"):
                pass
        """}
    assert _diff(tmp_path, old, new) == (
        "rocksteady.model.Model.load signature\n"
        "  old: (path)\n"
        "  new: (path, mode='r')\n"
        "rocksteady.model.Model.make signature\n"
        "  old: (a)\n"
        "  new: (a, b)\n"
        "rocksteady.model.Model.update signature\n"
        "  old: (self, x)\n"
        "  new: (self, x, *, strict=True)\n")


# Changes in a private module, to a private function, class or method of a public module, to a public module's name
# imported from elsewhere (a private module, the standard library), and to a public module's other values.
def test_changes_to_private_and_imported_names_print_nothing(tmp_path):
    public = """
        from rocksteady._helpers import helper
        from functools import {imported}

        LIMIT = {limit}


        def _private({args}):
            pass


        class _Hidden:
            def method(self, {args}):
                pass


        class Shown:
            def _method(self, {args}):
                pass
        """
    old = {"rocksteady/__init__.py": "", "rocksteady/_helpers.py": "def helper(a):\n    pass\n",
           "rocksteady/_inner/__init__.py": "", "rocksteady/_inner/deep.py": "def deep(a):\n    pass\n",
           "rocksteady/api.py": public.format(imported="reduce", limit=1, args="a")}
    new = {"rocksteady/__init__.py": "", "rocksteady/_helpers.py": "def helper(a, b):\n    pass\n",
           "rocksteady/_inner/__init__.py": "", "rocksteady/_inner/deep.py": "def deep(a, b):\n    pass\n",
           "rocksteady/api.py": public.format(imported="partial", limit=2, args="a, b")}
    assert _diff(tmp_path, old, new) == ""


# A ref whose src/ holds no rocksteady, or a rocksteady without __init__.py (a namespace package, which a regular
# package later on the path wins over): a decoy first on PYTHONPATH, standing in for an install in the environment,
# would be imported instead, and the tool refuses to compare it. The decoy that removes its own __file__ stands in for
# a copy without one, such as a namespace package.
@pytest.mark.parametrize("files", [{"other/__init__.py": ""}, {"rocksteady/core.py": "def fit(t):\n    pass\n"}])
@pytest.mark.parametrize("decoy_text", ["", "del globals()['__file__']\n"])
def test_a_ref_without_an_importable_rocksteady_is_refused(tmp_path, files, decoy_text):
    decoy = tmp_path / "decoy" / "rocksteady"
    decoy.mkdir(parents=True)
    (decoy / "__init__.py").write_text(decoy_text)
    repo = tmp_path / "repo"
    good = _commit(repo, {"rocksteady/__init__.py": ""})
    bad = _commit(repo, files)
    result = _tool(repo, good, bad, env=dict(os.environ, PYTHONPATH=str(tmp_path / "decoy")))
    assert result.returncode == 1, result.stdout
    origin = None if decoy_text else decoy / "__init__.py"
    assert result.stderr == (
        f"diff_api: {bad}: rocksteady was imported from {origin}, not from {bad}'s src/; check that {bad} has "
        "src/rocksteady/__init__.py\n")
    assert result.stdout == ""


# NEW_REF defaults to HEAD, the commit, so a change not committed is not compared.
def test_one_ref_is_compared_with_head(tmp_path):
    repo = tmp_path / "repo"
    old = _commit(repo, {"rocksteady/__init__.py": "", "rocksteady/fit.py": "def fit(t):\n    pass\n"})
    _commit(repo, {"rocksteady/__init__.py": "", "rocksteady/fit.py": "def fit(t, y):\n    pass\n"})
    (repo / "src" / "rocksteady" / "fit.py").write_text("def fit(t, y, z):\n    pass\n")
    result = _tool(repo, old)
    assert result.returncode == 0, result.stderr
    assert result.stdout == (
        "rocksteady.fit.fit signature\n"
        "  old: (t)\n"
        "  new: (t, y)\n")


@pytest.mark.parametrize("args", [[], ["v0.5.1", "HEAD", "extra"]])
def test_a_wrong_number_of_arguments_exits_2(tmp_path, args):
    result = _tool(tmp_path, *args)
    assert result.returncode == 2
    assert result.stderr == "usage: python tools/diff_api.py OLD_REF [NEW_REF]\n"


# A class that inspect gives no signature for, such as an exception, and a default whose repr holds an address, which
# differs between the two processes but not between the refs.
def test_a_class_without_a_signature_and_a_defaults_address(tmp_path):
    module = "SENTINEL = object()\n\n\ndef fit(t, missing=SENTINEL):\n    pass\n"
    old = {"rocksteady/__init__.py": "", "rocksteady/core.py": module}
    new = {"rocksteady/__init__.py": "", "rocksteady/core.py": module + "\n\nclass FitError(Exception):\n    pass\n"}
    assert _diff(tmp_path, old, new) == (
        "rocksteady.core.FitError signature\n"
        "  old: None\n"
        "  new: <no signature>\n")


def test_a_ref_git_cannot_archive_exits_1(tmp_path):
    repo = tmp_path / "repo"
    _commit(repo, {"rocksteady/__init__.py": ""})
    result = _tool(repo, "v9.9.9")
    assert result.returncode == 1, result.stdout
    assert result.stderr.startswith("diff_api: git archive v9.9.9 src failed: "), result.stderr
    assert result.stdout == ""


def test_a_directory_outside_a_repository_exits_1(tmp_path):
    result = _tool(tmp_path, "HEAD", env=dict(GIT_ENV, GIT_CEILING_DIRECTORIES=str(tmp_path.parent)))
    assert result.returncode == 1, result.stdout
    assert result.stderr.startswith("diff_api: git rev-parse --show-toplevel failed: "), result.stderr
    assert result.stdout == ""


def test_a_ref_whose_rocksteady_raises_on_import_exits_1_with_the_traceback(tmp_path):
    repo = tmp_path / "repo"
    good = _commit(repo, {"rocksteady/__init__.py": ""})
    bad = _commit(repo, {"rocksteady/__init__.py": "raise RuntimeError('broken at this ref')\n"})
    result = _tool(repo, good, bad)
    assert result.returncode == 1, result.stdout
    assert result.stderr.endswith("RuntimeError: broken at this ref\n"), result.stderr
    assert result.stdout == ""


# The two refs are read in two processes; a set's repr follows its hash order, which differs between processes unless
# their hash seeds agree. Six strings make an equal order by chance unlikely.
def test_an_unchanged_frozenset_default_prints_nothing(tmp_path):
    module = ("def fit(t, states=frozenset({'steady', 'transient', 'indeterminate', 'all', 'up', 'down'})):\n"
              "    pass\n")
    files = {"rocksteady/__init__.py": "", "rocksteady/core.py": module}
    assert _diff(tmp_path, files, files) == ""


# inspect.signature raises TypeError, not ValueError, for a class whose __signature__ is not a Signature.
def test_a_class_whose_signature_raises_type_error_prints_no_signature(tmp_path):
    old = {"rocksteady/__init__.py": "", "rocksteady/core.py": ""}
    new = {"rocksteady/__init__.py": "", "rocksteady/core.py": "class Odd:\n    __signature__ = 5\n"}
    assert _diff(tmp_path, old, new) == (
        "rocksteady.core.Odd signature\n"
        "  old: None\n"
        "  new: <no signature>\n")


def test_it_runs_from_a_subdirectory_of_the_repository(tmp_path):
    repo = tmp_path / "repo"
    old = _commit(repo, {"rocksteady/__init__.py": "", "rocksteady/fit.py": "def fit(t):\n    pass\n"})
    new = _commit(repo, {"rocksteady/__init__.py": "", "rocksteady/fit.py": "def fit(t, y):\n    pass\n"})
    result = _tool(repo / "src" / "rocksteady", old, new)
    assert result.returncode == 0, result.stderr
    assert result.stdout == (
        "rocksteady.fit.fit signature\n"
        "  old: (t)\n"
        "  new: (t, y)\n")
