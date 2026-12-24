"""tools/check.sh names its interpreter and stops when it lacks the extra it needs (#84) or the package's dependencies,
or when the interpreter is not executable or exits non-zero (#90); runs a selection (#87); the full run typechecks
(#93) and lints (#106). It reads only [project]'s dependencies and its extras, as tomllib does, or stops (#206)."""

import os
import shlex
import shutil
import signal
import subprocess
import sys
import sysconfig

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECK = os.path.join(ROOT, "tools", "check.sh")

pytestmark = pytest.mark.skipif(not os.path.exists(CHECK) or sys.platform == "win32",
                                reason="tools/check.sh is not in the sdist, and needs bash")


def _check(python, *args, pythonpath=None, path_first=None, script=CHECK, timeout=60):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}  # a PYTHONPATH could undo -S below
    env["PYTHON"] = str(python)
    if pythonpath is not None:
        env["PYTHONPATH"] = str(pythonpath)
    if path_first is not None:
        env["PATH"] = str(path_first) + os.pathsep + env["PATH"]
    # In its own process group, which a timeout ends whole: killing bash alone would leave its python running.
    with subprocess.Popen(["bash", script, *args], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                          start_new_session=True) as proc:
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            raise
    return subprocess.CompletedProcess(proc.args, proc.returncode, out, err)


@pytest.fixture(params=["tomllib", "by hand"])
def by_hand(request):
    """Whether check.sh reads pyproject.toml by hand, as on Python 3.10, which has no tomllib, or with tomllib."""
    if request.param == "tomllib" and sys.version_info < (3, 11):
        pytest.skip("Python 3.10 has no tomllib")
    return request.param == "by hand"


def _check_project(tmp_path, pyproject, *, by_hand=False, hide=(), python=sys.executable, timeout=60):
    """A copy of tools/check.sh in a scratch project with this ``pyproject`` text (or bytes), run by ``python`` on a
    passing test there. check.sh's own calls to python (``-c``) find neither tomllib, when ``by_hand``, nor the modules
    in ``hide``; pytest still does."""
    (tmp_path / "tools").mkdir(parents=True)
    shutil.copy(CHECK, tmp_path / "tools" / "check.sh")
    (tmp_path / "pyproject.toml").write_bytes(pyproject if isinstance(pyproject, bytes) else pyproject.encode())
    (tmp_path / "test_scratch.py").write_text("def test_scratch():\n    pass\n")
    hidden = (*hide, "tomllib") if by_hand else hide
    site = None
    if hidden:
        site = tmp_path / "site"
        site.mkdir()
        (site / "sitecustomize.py").write_text(
            f"import sys\nif sys.orig_argv[1:2] == ['-c']:\n    for m in {hidden!r}:\n        sys.modules[m] = None\n")
    return _check(python, "test_scratch.py", script=tmp_path / "tools" / "check.sh", pythonpath=site, timeout=timeout)


def _check_beside(tmp_path, dependencies, *, assign=" = ", test_extra='"pytest>=7"', above="", below="", **kwargs):
    """``_check_project`` with a pyproject.toml whose [project] has ``dependencies<assign>[<dependencies>]``, or no
    ``dependencies`` when it is None, and whose extras are ``test = [<test_extra>]``, with ``above`` before [project]
    and ``below`` at the end."""
    listed = "" if dependencies is None else f"dependencies{assign}[{dependencies}]\n"
    return _check_project(tmp_path, f'{above}[project]\nname = "scratch"\n{listed}\n'
                                    f'[project.optional-dependencies]\ntest = [{test_extra}]\n{below}', **kwargs)


REFUSED = "check.sh: cannot read pyproject.toml's dependencies"


def _refused_by_hand(line):
    """check.sh's whole message when its hand reader refuses this line of pyproject.toml."""
    return (f"{REFUSED}: this Python has no tomllib, so check.sh reads pyproject.toml by hand, and it does not read "
            f"line {line}. On Python 3.11 or later, check.sh reads the file with tomllib instead.\n")


@pytest.mark.parametrize("where", ["above", "below"])
@pytest.mark.parametrize("missing_elsewhere", [True, False], ids=["missing elsewhere", "missing in [project]"])
def test_a_dependencies_key_in_another_table_changes_nothing_it_names(tmp_path, by_hand, where, missing_elsewhere):
    # The key in [tool.x], above or below [project], names one distribution, [project]'s another; only [project]'s may
    # be named as missing.
    other, project = ('"no-such-other"', '"numpy"') if missing_elsewhere else ('"numpy"', '"no-such-project"')
    table = f"[tool.x]\ndependencies = [{other}]\n"
    place = {"above": table + "\n", "below": "\n" + table}
    run = _check_beside(tmp_path, project, **{where: place[where]}, by_hand=by_hand)
    if missing_elsewhere:
        assert run.returncode == 0, run.stderr
        assert "1 passed" in run.stdout
    else:
        assert run.returncode == 1
        assert "lacks no-such-project, which the package needs." in run.stderr
    assert "no-such-other" not in run.stderr


def test_an_escape_tomllib_reads_is_read_as_it_does_or_refused(tmp_path, by_hand):
    # tomllib reads "num\u0070y" as numpy, which is installed; the hand reader refuses this escape.
    run = _check_beside(tmp_path, r'"num\u' r'0070y", "no-such-after"', by_hand=by_hand)
    assert run.returncode == 1
    if by_hand:
        assert _refused_by_hand(3) in run.stderr
    else:
        assert "lacks no-such-after, which the package needs." in run.stderr
    assert "numu0070y" not in run.stderr


def test_an_empty_requirement_is_refused_not_dropped(tmp_path, by_hand):
    # tomllib keeps the empty string, which names no distribution: the read stops, not passing over it.
    run = _check_beside(tmp_path, '"", "numpy"', by_hand=by_hand)
    assert run.returncode == 1
    assert f"""{REFUSED}: the requirement '' names no distribution.""" in run.stderr
    assert "passed" not in run.stdout


@pytest.mark.parametrize("test_extra, want", [('"pytest>=7"', "'pytest>=7'"), ("", "pytest"),
                                              ('"pytest-cov>=4", "pytest>=7"', "'pytest>=7'")],
                         ids=["listed in the extra", "not listed in the extra", "after another named like it"])
def test_a_missing_module_is_named_with_its_requirement_only_from_the_extras(tmp_path, by_hand, test_extra, want):
    # pytest's module cannot be found. A string for it in another table, above and below the extras, is not used.
    run = _check_beside(tmp_path, '"numpy"', test_extra=test_extra, above='[tool.x]\nnote = "pytest>=99"\n\n',
                        below='\n[tool.y]\npins = ["pytest>=98"]\n',
                        by_hand=by_hand, hide=("pytest",))
    assert run.returncode == 1
    assert "lacks pytest, from the test extra." in run.stderr
    assert f"{sys.executable} -m pip install {want})" in run.stderr


@pytest.mark.parametrize("dependencies", [None, '"numpy"'], ids=["no dependencies", "dependencies in another table"])
def test_a_project_without_dependencies_is_refused(tmp_path, by_hand, dependencies):
    below = "" if dependencies is None else f"\n[tool.x]\ndependencies = [{dependencies}]\n"
    run = _check_beside(tmp_path, None, below=below, by_hand=by_hand)
    assert run.returncode == 1
    assert f"{REFUSED}: [project] has no list of strings named dependencies." in run.stderr
    assert "passed" not in run.stdout


def test_a_missing_module_is_named_without_a_requirement_when_there_are_no_extras(tmp_path, by_hand):
    run = _check_project(tmp_path, '[project]\nname = "scratch"\ndependencies = ["numpy"]\n', by_hand=by_hand,
                         hide=("pytest",))
    assert run.returncode == 1
    assert "lacks pytest, from the test extra." in run.stderr
    assert f"{sys.executable} -m pip install pytest)" in run.stderr


def test_an_extras_requirement_over_lines_is_given_whole(tmp_path, by_hand):
    # Only tomllib reads a newline into a string, from the escape \n, which the hand reader refuses.
    run = _check_beside(tmp_path, '"numpy"', test_extra=r'"pytest>=7;\npython_version > \"3\""', by_hand=by_hand,
                        hide=("pytest",))
    assert run.returncode == 1
    if by_hand:
        assert _refused_by_hand(6) in run.stderr
    else:
        want = shlex.quote('pytest>=7;\npython_version > "3"')
        assert f"{sys.executable} -m pip install {want})" in run.stderr


@pytest.mark.parametrize("pyproject", ['project = "scratch"\n', '[tool.x]\n'], ids=["not a table", "no [project]"])
def test_a_project_that_is_missing_or_not_a_table_is_refused(tmp_path, by_hand, pyproject):
    run = _check_project(tmp_path, pyproject, by_hand=by_hand)
    assert run.returncode == 1
    assert REFUSED in run.stderr and "passed" not in run.stdout


@pytest.mark.parametrize("dependencies", ['"numpy"', "[1]"], ids=["a string", "a list of a number"])
def test_dependencies_that_are_not_a_list_of_strings_are_refused(tmp_path, by_hand, dependencies):
    run = _check_project(tmp_path, f'[project]\nname = "scratch"\ndependencies = {dependencies}\n', by_hand=by_hand)
    assert run.returncode == 1
    assert REFUSED in run.stderr and "lacks" not in run.stderr


@pytest.mark.parametrize("pyproject, line, why", [
    ('[project.optional-dependencies]\ndocs = "sphinx"\n', 5,
     "an extra in [project.optional-dependencies] is not a list of strings."),
    ('optional-dependencies = ["sphinx"]\n', 4, "[project]'s optional-dependencies is not a table."),
], ids=["an extra", "the extras"])
def test_extras_that_are_not_lists_of_strings_are_refused(tmp_path, by_hand, pyproject, line, why):
    run = _check_project(tmp_path, f'[project]\nname = "scratch"\ndependencies = ["numpy"]\n{pyproject}',
                         by_hand=by_hand)
    assert run.returncode == 1
    want = f"check.sh: cannot read pyproject.toml's optional-dependencies: {why}\n"
    if by_hand:
        want = _refused_by_hand(line)
    assert want in run.stderr and "passed" not in run.stdout


PROJECT = '[project]\nname = "scratch"\n'

# Forms the hand reader reads, with the requirements it reads in [project]'s dependencies: each as tomllib does.
READ_BY_HAND = {
    "a quoted header and key": ('["project"]\nname = "scratch"\n\'dependencies\' = ["no-such-a"]\n', ["no-such-a"]),
    "a header with spaces": ('[ project ]\nname = "scratch"\n"dependencies" = ["no-such-a"]\n', ["no-such-a"]),
    "a line in an array that looks like a header": (
        '[tool.x]\nx = [\n    ["project"],\n    "dependencies = [\\"no-such-x\\"]",\n]\n\n'
        f'{PROJECT}dependencies = ["no-such-a"]\n', ["no-such-a"]),
    "strings and comments that look like a header": (
        f'[tool.x]\nnote = "[project]"  # [project]\n# dependencies = ["no-such-x"]\n\n{PROJECT}'
        'dependencies = ["no-such-a"]\n', ["no-such-a"]),
    "a subtable before [project]": (f'[project.urls]\nHomepage = "x"\n\n{PROJECT}dependencies = ["no-such-a"]\n',
                                    ["no-such-a"]),
    "a dependencies key in a subtable of [project]": (
        f'{PROJECT}dependencies = ["no-such-a"]\n\n[project.urls]\ndependencies = ["no-such-x"]\n', ["no-such-a"]),
    "an array of tables above": (f'[[tool.x]]\ndependencies = ["no-such-x"]\n\n[[tool.x]]\n\n{PROJECT}'
                                 'dependencies = ["no-such-a"]\n', ["no-such-a"]),
    "inline tables": (f'{PROJECT}license = {{ text = "MIT" }}\n'
                      'readme = { file = "README.md", "content-type" = \'text/markdown\' }\n'
                      'dependencies = ["no-such-a"]\n', ["no-such-a"]),
    "tabs in a string and a comment": (f'{PROJECT}dependencies = ["no-such-a;\tos_name == \'x\'"]  #\tc\n',
                                       ["no-such-a;\tos_name == 'x'"]),
    "nested lists and inline tables": (f'{PROJECT}x = [[], ["a", [\'b\']], [{{}}, {{ y = [{{ z = "c" }}] }}],]\n'
                                       'dependencies = []\n', []),
    "lists nested 100 deep": (f'[tool.x]\nx = {"[" * 100}{"]" * 100}\n\n{PROJECT}dependencies = ["no-such-a"]\n',
                              ["no-such-a"]),
    "a list of inline tables": (f'{PROJECT}authors = [{{ name = "x", dependencies = ["no-such-x"] }}]\n'
                                'dependencies = ["no-such-a"]\n', ["no-such-a"]),
    "CRLF line ends": (
        f'{PROJECT}dependencies = [\n    "no-such-a",  # c\n    \'no-such-b\',\n]\n'.replace("\n", "\r\n"),
        ["no-such-a", "no-such-b"]),
    "a trailing comma and blank lines": (f'{PROJECT}dependencies = [\n\n    "no-such-a"\n\n    ,\n]\n', ["no-such-a"]),
    "an empty list": (f'{PROJECT}dependencies = []\n', []),
    "escaped quotes and backslashes": (f'{PROJECT}dependencies = [\'no-such-a; os_name == "\\x"\', '
                                       '"no-such-b; os_name == \\"\\\\\\""]\n',
                                       ['no-such-a; os_name == "\\x"', 'no-such-b; os_name == "\\"']),
}


@pytest.mark.parametrize("form", READ_BY_HAND)
def test_the_hand_reader_reads_these_forms_as_tomllib_does(tmp_path, form):
    pyproject, want = READ_BY_HAND[form]
    if sys.version_info >= (3, 11):
        import tomllib
        assert tomllib.loads(pyproject)["project"]["dependencies"] == want
    run = _check_project(tmp_path, pyproject, by_hand=True)
    if want:
        assert run.returncode == 1
        assert f"lacks {' '.join(r.split(';')[0] for r in want)}, which the package needs." in run.stderr
        assert f"{sys.executable} -m pip install {' '.join(shlex.quote(r) for r in want)})" in run.stderr
    else:
        assert run.returncode == 0, run.stderr
    assert "no-such-x" not in run.stderr


NOT_UTF_8 = f'{PROJECT}dependencies = ["numpy"]\n'.encode() + b"# \xe9\n"

# Forms the hand reader refuses, with the line it names. tomllib reads some of them, and refuses others.
REFUSED_BY_HAND = {
    "a multi-line basic string": (f'[tool.x]\ns = """\n{PROJECT}dependencies = ["no-such-x"]\n"""\n\n{PROJECT}'
                                  'dependencies = ["numpy"]\n', 2),
    "a multi-line literal string": (f"[tool.x]\ns = '''\n{PROJECT}dependencies = ['no-such-x']\n'''\n\n{PROJECT}"
                                    'dependencies = ["numpy"]\n', 2),
    "a dotted key": ('project.dependencies = ["no-such-x"]\n', 1),
    "a dotted key in [project]": (f'{PROJECT}dependencies = ["numpy"]\nurls.x = "y"\n', 4),
    "an inline table for [project]": ('project = { name = "scratch", dependencies = ["no-such-x"] }\n', 1),
    "an inline table for the extras": (f'{PROJECT}dependencies = ["numpy"]\noptional-dependencies = {{ test = [] }}\n',
                                       4),
    "an escape in a key": (f'{PROJECT}"dependencie\\u' + '0073" = ["no-such-x"]\n', 3),
    "an escape in a requirement": (f'{PROJECT}dependencies = ["numpy", "no-such-x\\t"]\n', 3),
    "a repeated key": (f'{PROJECT}dependencies = ["numpy"]\ndependencies = ["no-such-x"]\n', 4),
    "a repeated extra": (
        f'{PROJECT}dependencies = ["numpy"]\n\n[project.optional-dependencies]\ntest = []\ntest = []\n', 7),
    "a list for the extras": (f'{PROJECT}dependencies = ["numpy"]\noptional-dependencies = ["pytest"]\n', 4),
    "a string for [project]": ('project = "scratch"\n', 1),
    "a key that is not a bare key": (f'{PROJECT}dependencies = ["numpy"]\nnot+bare = 1\n', 4),
    "a repeated key in [project]": (f'{PROJECT}name = "other"\ndependencies = ["numpy"]\n', 3),
    "a header for a table an inline table declared": (
        f'{PROJECT}dependencies = ["numpy"]\nurls = {{ Homepage = "x" }}\n\n[project.urls]\n', 6),
    "two values on a line": (f'{PROJECT}description = "x" dependencies = ["no-such-x"]\ndependencies = ["numpy"]\n', 3),
    "a value that is not a string": (f'{PROJECT}version = 1.2.3\ndependencies = ["numpy"]\n', 3),
    "a word for a value": (f'{PROJECT}x = True\ndependencies = []\n', 3),
    "a word in a table under [project]": (f'{PROJECT}dependencies = ["numpy"]\n\n[project.urls]\nx = nope\n', 6),
    "a key set twice in an inline table": (
        f'{PROJECT}authors = [{{ name = "a", name = "b" }}]\ndependencies = []\n', 3),
    "a dotted key in an inline table": (f'{PROJECT}authors = [{{ a.b = "x" }}]\ndependencies = []\n', 3),
    "a comma after the last key of an inline table": (
        f'{PROJECT}authors = [{{ name = "a", }}]\ndependencies = []\n', 3),
    "two strings without a comma in a value": (f'{PROJECT}keywords = ["a" "b"]\ndependencies = []\n', 3),
    "a key without = in an inline table": (f'{PROJECT}authors = [{{ name : "a" }}]\ndependencies = []\n', 3),
    "keys without a comma in an inline table": (
        f'{PROJECT}authors = [{{ name = "a" email = "b" }}]\ndependencies = []\n', 3),
    "a string after a value": (f'{PROJECT}description = "x" "y"\ndependencies = []\n', 3),
    "a comma after a value": (f'{PROJECT}description = "x",\ndependencies = []\n', 3),
    "inline tables nested deeper than 100": (f'{PROJECT}x = {"{ a = " * 101}"s"{" }" * 101}\ndependencies = []\n', 3),
    "lists nested deeper than 100": (f'[tool.x]\nx = {"[" * 101}{"]" * 101}\n\n{PROJECT}dependencies = []\n', 2),
    "a comma before the first item": (f'{PROJECT}keywords = [, "a"]\ndependencies = []\n', 3),
    "an escape in a value": (f'{PROJECT}description = "a\\tb"\ndependencies = []\n', 3),
    "a delete character in a string": (f'{PROJECT}dependencies = ["numpy\x7f"]\n', 3),
    "an escape TOML 1.1 adds": (f'{PROJECT}dependencies = ["numpy\\e"]\n', 3),
    "a key for a table a header declared": (
        f'[project.urls]\nx = "y"\n\n{PROJECT}urls = "z"\ndependencies = ["numpy"]\n', 6),
    "a key for a table a header declared under it": (
        f'[project.urls.x]\n\n{PROJECT}urls = "z"\ndependencies = ["numpy"]\n', 5),
    "a header for a key already set": (f'{PROJECT}dependencies = ["numpy"]\nreadme = "x"\n\n[project.readme]\n', 6),
    "brackets that do not match": (f'[tool.x]\na = [{{]\n{PROJECT}dependencies = ["no-such-x"]\n}}\n\n{PROJECT}'
                                   'dependencies = ["numpy"]\n', 2),
    "a repeated header": (f'{PROJECT}dependencies = ["numpy"]\n\n[tool.x]\n\n[tool.x]\n', 7),
    "an array of tables for [project]": (f'[[project]]\nname = "scratch"\ndependencies = ["numpy"]\n', 1),
    "a table for the dependencies": (f'{PROJECT}\n[project.dependencies]\nnumpy = ">=1"\n', 4),
    "a table for an extra": (f'{PROJECT}dependencies = ["numpy"]\n\n[project.optional-dependencies.test]\n', 5),
    "a header over two lines": (f'[project\n]\nname = "scratch"\ndependencies = ["numpy"]\n', 1),
    "a key after a header": (f'[tool.x] dependencies = ["no-such-x"]\n\n{PROJECT}dependencies = ["numpy"]\n', 1),
    "an inline table over lines": (f'[tool.x]\nx = {{\n    a = 1\n}}\n\n{PROJECT}dependencies = ["numpy"]\n', 2),
    "a space between the brackets of an array of tables": (f'[ [tool.x] ]\n\n{PROJECT}dependencies = ["numpy"]\n', 1),
    "two strings without a comma": (f'{PROJECT}dependencies = ["numpy" "no-such-x"]\n', 3),
    "a comma before the first string": (f'{PROJECT}dependencies = [, "numpy"]\n', 3),
    "two commas": (f'{PROJECT}dependencies = ["numpy",,]\n', 3),
    "a list in the list": (f'{PROJECT}dependencies = [["numpy"]]\n', 3),
    "a value after the list": (f'{PROJECT}dependencies = ["numpy"], "no-such-x"\n', 3),
    "a value after a list over lines": (f'{PROJECT}dependencies = [\n    "numpy",\n] "no-such-x"\n', 3),
    "no value": (f'{PROJECT}dependencies =\n["numpy"]\n', 3),
    "a carriage return without a line feed": (f'{PROJECT}dependencies = ["numpy"]\rx = 1\n', 3),
    "a control character in a comment": (f'{PROJECT}dependencies = ["numpy"]  # \x01\n', 3),
    "a byte-order mark": (f'﻿{PROJECT}dependencies = ["numpy"]\n', 1),
    "an unclosed list": (f'{PROJECT}dependencies = ["numpy"\n', 3),
    "an unclosed list above [project]": (f'[tool.x]\nx = [\n\n{PROJECT}dependencies = ["numpy"]\n', 2),
    "a closing bracket too many": (f'{PROJECT}dependencies = ["numpy"]]\n', 3),
    "a string, not a list": (f'{PROJECT}dependencies = "numpy"\n', 3),
    "a key without =": (f'{PROJECT}dependencies = ["numpy"]\nurls {{}}\n', 4),
    "a space between the closing brackets of an array of tables": (f'[[tool.x] ]\n\n{PROJECT}dependencies = []\n', 1),
    "a byte that is not UTF-8": (NOT_UTF_8, 4),
}


@pytest.mark.parametrize("form", REFUSED_BY_HAND)
def test_the_hand_reader_refuses_these_forms_on_every_version(tmp_path, form):
    pyproject, line = REFUSED_BY_HAND[form]
    run = _check_project(tmp_path, pyproject, by_hand=True)
    assert run.returncode == 1
    assert _refused_by_hand(line) in run.stderr
    assert "no-such-x" not in run.stderr and "passed" not in run.stdout


@pytest.mark.parametrize("pyproject, why", [
    (NOT_UTF_8, "'utf-8' codec can't decode byte 0xe9 in position 54: invalid continuation byte"),
    (f'[tool.x]\nx = {"[" * 600}{"]" * 600}\n\n{PROJECT}dependencies = []\n'.encode(),
     "maximum recursion depth exceeded"),
], ids=["a byte that is not UTF-8", "lists nested 600 deep"])
def test_a_file_tomllib_does_not_read_is_refused_with_its_error(tmp_path, pyproject, why):
    if sys.version_info < (3, 11):
        pytest.skip("Python 3.10 has no tomllib")
    run = _check_project(tmp_path, pyproject)
    assert run.returncode == 1
    assert run.stderr.startswith(f"{REFUSED}: tomllib does not read the file ({why}")
    assert "Traceback" not in run.stderr


def test_this_projects_pyproject_is_read_with_tomllib_and_by_hand(tmp_path, by_hand):
    # With pytest's module hidden, each reader names it with the test extra's requirement: [project]'s dependencies
    # are read and installed, and the extras are read, so a form that Python 3.10 refuses fails on every version.
    with open(os.path.join(ROOT, "pyproject.toml"), encoding="utf-8") as f:
        run = _check_project(tmp_path, f.read(), by_hand=by_hand, hide=("pytest",))
    assert run.returncode == 1
    assert "lacks pytest, from the test extra." in run.stderr
    assert f"{sys.executable} -m pip install 'pytest>=7')" in run.stderr


def test_a_dependency_is_checked_as_its_distribution_when_its_module_is_named_otherwise(tmp_path, by_hand):
    # python-dateutil's module is dateutil.
    run = _check_beside(tmp_path, '"numpy>=1.22", "python-dateutil>=2.8"', by_hand=by_hand)
    assert run.returncode == 0, run.stderr
    assert "1 passed" in run.stdout


def test_a_missing_distribution_after_one_with_extras_is_named_with_its_requirement(tmp_path, by_hand):
    # Two missing distributions, one with extras and one with a dotted name, each after a requirement with extras.
    run = _check_beside(tmp_path, '"numpy>=1.22", "pandas[excel]>=1.5", "no-such-distribution[x]>=1", '
                                  '"no.such.distribution>=2"', by_hand=by_hand)
    assert run.returncode == 1
    assert "lacks no-such-distribution no.such.distribution, which the package needs." in run.stderr
    assert f"{sys.executable} -m pip install 'no-such-distribution[x]>=1' 'no.such.distribution>=2')" in run.stderr
    assert "passed" not in run.stdout


def test_a_dependency_list_over_lines_with_comments_is_read_whole(tmp_path, by_hand):
    # `dependencies=[` without spaces; a comment holding ] and a quote; a single-quoted missing requirement with a
    # leading space, between installed ones; a space before a comma; and a marker holding a ; and escaped quotes
    # around a #. Each missing distribution is named, and its requirement is given as written, quoted for the shell.
    run = _check_beside(tmp_path, '\n    "numpy>=1.22",  # arrays ] that don\'t end the list\n'
                                  "    ' no-such-single >= 1',\n    'pandas >= 1.5' ,\n"
                                  '    "no-such-distribution [x] >= 1",\n'
                                  '    "no-such-marked>=2; python_version >= \'3\' and os_name != \\"#\\"",\n'
                                  '    "pytest>=7",\n', assign="=", by_hand=by_hand)
    assert run.returncode == 1
    assert "lacks no-such-single no-such-distribution no-such-marked, which the package needs." in run.stderr
    want = ("' no-such-single >= 1' 'no-such-distribution [x] >= 1' "
            """'no-such-marked>=2; python_version >= '"'"'3'"'"' and os_name != "#"')""")
    assert f"{sys.executable} -m pip install {want}" in run.stderr
    assert "passed" not in run.stdout


def test_a_dependency_list_it_cannot_read_stops_the_run(tmp_path, by_hand):
    # A bare word is not a TOML string: the read stops there, before the missing requirement after it, and says so.
    run = _check_beside(tmp_path, 'numpy, "no-such-after>=1"', by_hand=by_hand)
    assert run.returncode == 1
    want = f"{REFUSED}: tomllib does not read the file (Invalid value (at line 3, column 17)).\n"
    if by_hand:
        want = _refused_by_hand(3)
    assert want in run.stderr and "no-such-after" not in run.stderr
    assert "passed" not in run.stdout


def test_a_list_it_cannot_read_after_many_comments_holding_a_hash_stops_the_run_promptly(tmp_path, by_hand):
    # Each comment ends only at its line's end, not at any # inside it: a read that could end it at either would try
    # every combination of the 40 before giving up on the bare word, and would not stop within the timeout.
    lines = "".join(f'\n    "numpy>=1.22",  # see #{i}' for i in range(40))
    run = _check_beside(tmp_path, lines + "\n    numpy,\n", by_hand=by_hand, timeout=20)
    assert run.returncode == 1
    assert REFUSED in run.stderr


def test_a_missing_module_of_the_extra_is_named_with_its_requirement_as_written(tmp_path):
    # This interpreter without site-packages (-S) lacks pytest. The extra's requirement has a space before its version
    # and a marker holding quotes, which the shell needs escaped.
    bare = tmp_path / "bare-python"
    bare.write_text(f'#!/bin/sh\nexec "{sys.executable}" -S "$@"\n')
    bare.chmod(0o755)
    run = _check_beside(tmp_path / "project", "", test_extra='"pytest >= 7; python_version >= \'3\'"', python=bare)
    assert run.returncode == 1
    assert "lacks pytest, from the test extra." in run.stderr
    assert f"""{sys.executable} -m pip install 'pytest >= 7; python_version >= '"'"'3'"'"'')""" in run.stderr


def test_an_interpreter_without_the_dev_extra_is_named_and_stops_the_checks(tmp_path):
    bare = tmp_path / "bare-python"  # this interpreter, without site-packages: no pytest, no sphinx
    bare.write_text(f'#!/bin/sh\nexec "{sys.executable}" -S "$@"\n')
    bare.chmod(0o755)
    run = _check(bare)
    assert run.returncode == 1
    assert str(bare) in run.stderr and sys.executable in run.stderr  # as given, and the binary it runs
    assert "pytest" in run.stderr and "sphinx" in run.stderr and "mypy" in run.stderr  # the full run typechecks
    assert "pylint" in run.stderr and "pycodestyle" in run.stderr  # and lints
    # Its own dependencies first.
    assert "lacks numpy pandas python-dateutil, which the package needs, and pytest" in run.stderr
    # That interpreter's own pip, for the missing distributions only: `pip install -e` from a worktree would point
    # the environment's editable install at the worktree.
    # With the minimum versions the extras in pyproject.toml ask for.
    want = ("'numpy>=1.22' 'pandas>=1.5' 'python-dateutil>=2.8.1' 'pytest>=7' 'mypy>=1.10' 'pylint>=3' "
            "'pycodestyle>=2.11' 'sphinx>=7' 'sphinx-rtd-theme>=2' 'myst-parser>=2'")
    assert f"{sys.executable} -m pip install {want}" in run.stderr
    # A fresh environment is set up with the editable install, from the main checkout.
    assert 'pip install -e ".[dev]" from the main checkout' in run.stderr
    assert "passed" not in run.stdout  # stopped before the tests ran


def test_a_missing_interpreter_is_named_and_stops_the_checks(tmp_path):
    run = _check(tmp_path / "no-such-python")
    assert run.returncode == 1
    assert f"check.sh: there is no interpreter {tmp_path / 'no-such-python'}." in run.stderr


def test_a_missing_interpreter_named_without_a_directory_is_named_and_stops_the_checks():
    run = _check("no-such-python-on-path")  # looked up on PATH, as the default python is
    assert run.returncode == 1
    assert "check.sh: there is no interpreter no-such-python-on-path." in run.stderr


def test_arguments_select_the_tests_and_skip_mypy_lint_and_the_docs_build(tmp_path):
    # As in CI's test jobs, which install only the test extra: the docs modules cannot be found.
    (tmp_path / "sitecustomize.py").write_text(
        "import sys\nfor m in ('sphinx', 'sphinx_rtd_theme', 'myst_parser'):\n    sys.modules[m] = None\n")
    run = _check(sys.executable, "tests/test_check_sh.py::test_a_missing_interpreter_is_named_and_stops_the_checks",
                 pythonpath=tmp_path)
    assert run.returncode == 0, run.stderr
    assert "1 passed" in run.stdout
    assert "check.sh: the selected tests passed; no mypy, lint or docs build" in run.stdout


def test_a_selection_leaves_out_the_slow_tests_unless_it_asks_for_them():
    slow = ("tests/test_asymptote.py", "-k", "test_false_pass_rate_at_the_limit", "--co")  # 9 slow cases
    default = _check(sys.executable, *slow)
    assert default.returncode == 5, default.stdout + default.stderr  # pytest: nothing collected
    assert "test_false_pass_rate_at_the_limit" not in default.stdout
    asked = _check(sys.executable, *slow, "-m", "slow")  # a later -m wins over "not slow"
    assert asked.returncode == 0, asked.stdout + asked.stderr
    assert asked.stdout.count("test_false_pass_rate_at_the_limit") == 9


def test_a_selection_asks_only_for_the_test_extra(tmp_path):
    run = _check(tmp_path / "no-such-python", "tests/test_check_sh.py")
    assert run.returncode == 1
    assert "test extra" in run.stderr and "dev extra" not in run.stderr


def test_a_python_that_is_not_executable_is_named_as_such(tmp_path):
    plain = tmp_path / "plain-python"
    plain.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    plain.chmod(0o644)
    run = _check(plain)
    assert run.returncode == 1
    assert f"check.sh: {plain} is not executable" in run.stderr
    assert "there is no interpreter" not in run.stderr


def test_a_python_on_path_that_is_not_executable_is_named_as_such(tmp_path):
    plain = tmp_path / "py3x"  # named without a directory, as found on PATH
    plain.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    plain.chmod(0o644)
    run = _check("py3x", path_first=tmp_path)
    assert run.returncode == 1
    assert "check.sh: py3x is not executable" in run.stderr


def test_a_python_that_exits_non_zero_is_named_and_stops_the_checks(tmp_path):
    broken = tmp_path / "broken-python"  # it runs, but every call fails, as in a broken environment
    broken.write_text("#!/bin/sh\necho 'no module named encodings' >&2\nexit 3\n")
    broken.chmod(0o755)
    run = _check(broken)
    assert run.returncode == 1
    assert f"check.sh: {broken} exited with status 3" in run.stderr
    assert "no module named encodings" in run.stderr  # its own error, passed through


def test_a_python_that_exits_non_zero_after_the_version_check_is_named_and_stops_the_checks(tmp_path):
    # It runs without site-packages, so modules are missing, and fails the one call that finds them.
    broken = tmp_path / "broken-python"
    broken.write_text('#!/bin/sh\ncase "$*" in *importlib.util*) echo boom >&2; exit 5;; esac\n'
                      f'exec "{sys.executable}" -S "$@"\n')
    broken.chmod(0o755)
    run = _check(broken)
    assert run.returncode == 1
    assert f"check.sh: {broken} exited with status 5" in run.stderr
    assert "boom" in run.stderr and "lacks" not in run.stderr


@pytest.mark.parametrize("args", [(), ("tests/test_check_sh.py",)], ids=["full run", "selection"])
def test_an_interpreter_without_the_packages_dependencies_is_named_and_stops_the_checks(tmp_path, args):
    # This interpreter without site-packages (-S), on a path holding everything installed there but numpy, so that
    # numpy's distribution is missing as well as its module.
    site = tmp_path / "site"
    site.mkdir()
    for lib in {sysconfig.get_paths()["purelib"], sysconfig.get_paths()["platlib"]}:
        for entry in os.listdir(lib):
            if not entry.lower().startswith("numpy") and not (site / entry).exists():
                (site / entry).symlink_to(os.path.join(lib, entry))
    bare = tmp_path / "bare-python"
    bare.write_text(f'#!/bin/sh\nexec "{sys.executable}" -S "$@"\n')
    bare.chmod(0o755)
    run = _check(bare, *args, pythonpath=site)
    assert run.returncode == 1
    # A selection needs only pytest; a full run may lack the dev extra too (CI's test jobs install the test extra).
    end = "." if args else ""
    assert f"lacks numpy, which the package needs{end}" in run.stderr
    end = ")" if args else ""
    assert f"{sys.executable} -m pip install 'numpy>=1.22'{end}" in run.stderr  # its minimum version in pyproject.toml
    assert "passed" not in run.stdout and "error" not in run.stdout  # stopped before pytest collected anything
