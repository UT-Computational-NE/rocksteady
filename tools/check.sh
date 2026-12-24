#!/usr/bin/env bash
# The fast checks CI runs (.github/workflows/tests.yml): the tests without the slow Monte Carlo, mypy (configured in
# pyproject.toml), tools/lint.sh (pylint on the messages it enforces, pycodestyle on blank lines), and the strict docs
# build. Needs the package's dependencies and the modules of the dev extra (a selection: the test extra); when they are
# missing it says how to install them, and it names an interpreter that is not executable or exits non-zero. Exports
# PYTHONPATH=src for the docs build, which imports this checkout's rocksteady (pytest, and the processes tests start,
# get src/ from pyproject.toml and tests/conftest.py). Set PYTHON to pick the interpreter (default: python on PATH).
# With arguments, it runs only that pytest selection, without mypy, lint or the docs build:
# tools/check.sh tests/test_optimal.py -k infeasible
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
py="${PYTHON:-python}"
# Agent shells can inherit another environment's python first on PATH: say which one runs, and stop early
# when it lacks the package's dependencies or the extra the run needs: dev (mypy, the `lint` extra's pylint and
# pycodestyle, and the modules of the `test` and `docs` extras in pyproject.toml), or only test for a selection.
selection=$#  # the number of pytest arguments; 0 for the full run
if [ "$selection" -gt 0 ]; then
  extra=test; needs=(pytest)
else
  extra=dev; needs=(pytest mypy pylint pycodestyle sphinx sphinx_rtd_theme myst_parser)
fi
file="$py"  # bash's command -v passes over a file that is not executable, unless found by name on PATH
[[ "$py" == */* ]] || file="$(command -v "$py" || true)"
if [[ -e "$file" && ! -x "$file" ]]; then
  echo "check.sh: $py is not executable. Make it executable (chmod +x), or set PYTHON to one that has the $extra" \
       "extra." >&2
  exit 1
fi
if ! command -v "$py" >/dev/null; then
  echo "check.sh: there is no interpreter $py. Set PYTHON to one that has the $extra extra." >&2
  exit 1
fi
crashed() {  # after a call to "$py" exits non-zero with status $1, so that set -e does not end the script unnamed
  echo "check.sh: $py exited with status $1 (any error it printed is above). Set PYTHON to one that has the $extra" \
       "extra." >&2
  exit 1
}
info="$("$py" -c 'import sys; print(sys.version.split()[0], sys.executable)')" || crashed $?
exe="${info#* }"
echo "check.sh: $py is Python ${info%% *} at $exe"
# The distributions of the package's dependencies that are not installed ([project]'s `dependencies` in
# pyproject.toml; neither markers nor an installed one's extras are checked), a ;, the modules of the extra that cannot
# be found, a ;, then the requirements to install, quoted for the shell: the missing dependencies as written there,
# then each missing module's distribution (its name with - for _), as an extra in [project.optional-dependencies]
# writes it, if one does. Or, when it cannot read them, a ! and why. pyproject.toml is read with tomllib, as setuptools
# reads it, or on Python 3.10, which has no tomllib, by hand: that reader refuses each form it might read otherwise.
read -r -d '' read_deps <<'EOF' || true  # read's status is 1 at the end of its input
import importlib.metadata as md, importlib.util as u, re, shlex, sys

def refuse(why):
    print("!" + why)
    sys.exit()

def by_hand(data):
    """[project]'s dependencies (None if it has none) and [project.optional-dependencies]'s extras, read from the
    bytes of a pyproject.toml in a form that tomllib reads the same, or refused."""
    def stop(pos):
        refuse("dependencies: this Python has no tomllib, so check.sh reads pyproject.toml by hand, and it does not "
               f"read line {text.count(chr(10), 0, pos) + 1}. On Python 3.11 or later, check.sh reads the file with "
               "tomllib instead.")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as e:
        text = data[:e.start].decode("utf-8")
        stop(len(text))
    ctrl = r"\x00-\x08\x0a-\x1f\x7f"  # the control characters TOML allows in no string or comment
    lexer = re.compile(r"(\"\"\"|''')|(\r?\n)|([ \t]+|#[^%s]*)|(\"(?:[^\"\\%s]|\\[^%s])*\"|'[^'%s]*')|([][{}=,.])"
                       r"|([^][{}=,.\s#\"'%s]+)" % (ctrl, ctrl, ctrl, ctrl, ctrl))
    # The tokens of each statement outside an array or inline table, with their positions: a newline inside an array
    # does not end one. A multi-line string, whose lines could look like statements, is refused, and so is a newline
    # in an inline table, which TOML 1.0 does not allow, and brackets nested more than 100 deep.
    statements, current, opened, pos = [], [], [], 0
    while pos < len(text):
        m = lexer.match(text, pos)
        if m is None or m.group(1):
            stop(pos)
        newline, space, string, mark, word = m.groups()[1:]
        if newline and any(o == "{" for o, _ in opened):
            stop(pos)
        elif newline and not opened:
            if current:
                statements.append(current)
            current = []
        elif not newline and not space:
            if mark and mark in "[{":
                opened.append((mark, pos))
                if len(opened) > 100:  # tomllib reads arrays 496 deep, inline tables 330 (3.12 to 3.15, default limit)
                    stop(pos)
            elif mark and mark in "]}":
                if not opened or opened[-1][0] != "[{"["]}".index(mark)]:
                    stop(pos)
                opened.pop()
            current.append((m.group(0), pos, "string" if string else "word" if word else "mark"))
        pos = m.end()
    if opened:
        stop(opened[-1][1])
    if current:
        statements.append(current)
    def key(tokens, i):
        """The parts of the dotted key at tokens[i], and the index after it. A quoted part may not hold an escape."""
        parts = []
        while True:
            if i == len(tokens):
                stop(tokens[-1][1])
            t, pos, kind = tokens[i]
            if kind == "word" and re.fullmatch(r"[A-Za-z0-9_-]+", t) or kind == "string" and "\\" not in t:
                parts.append(t[1:-1] if kind == "string" else t)
            else:
                stop(pos)
            i += 1
            if i == len(tokens) or tokens[i][0] != ".":
                return parts, i
            i += 1
    # A string with no escape but \" and \\ (TOML 1.1, which Python 3.15's tomllib reads, adds \x and \e).
    plain = re.compile(r"'.*'|\"(?:[^\\]|\\[\"\\])*\"")
    def strings(tokens):
        """The plain strings in an array of them."""
        if tokens[0][0] != "[" or tokens[-1][0] != "]":
            stop(tokens[0][1])
        values = []
        for t, pos, kind in tokens[1:-1]:
            if kind == "string" and len(values) % 2 == 0 and plain.fullmatch(t):
                values.append(t[1:-1] if t[0] == "'" else re.sub(r"\\(.)", r"\1", t[1:-1]))
            elif t == "," and len(values) % 2 == 1:
                values.append(",")
            else:
                stop(pos)
        return values[::2]
    def value(tokens, i):
        """The index after the value at tokens[i]: a plain string, an array of values, or an inline table whose keys
        are set once each, not dotted, to values. A statement's brackets match, so no index passes its end."""
        t, pos, kind = tokens[i]
        if kind == "string" and plain.fullmatch(t):
            return i + 1
        if t == "[":
            i += 1
            while tokens[i][0] != "]":
                i = value(tokens, i)
                if tokens[i][0] == ",":
                    i += 1
                elif tokens[i][0] != "]":
                    stop(tokens[i][1])
            return i + 1
        if t == "{":
            i, names = i + 1, set()
            while tokens[i][0] != "}":
                if names:
                    if tokens[i][0] != ",":
                        stop(tokens[i][1])
                    i += 1
                parts, j = key(tokens, i)
                if len(parts) > 1 or parts[0] in names or tokens[j][0] != "=":
                    stop(tokens[i][1])
                names.add(parts[0])
                i = value(tokens, j + 1)
            return i + 1
        stop(pos)
    # Only [project]'s dependencies key and its extras' keys are read, and only in their tables. In [project] and the
    # tables under it, each table is declared once, by a header, and each key is set once, not dotted, to a value: a
    # list of plain strings for those keys, and a plain string, an array or an inline table for the others. tomllib
    # refuses some of the other forms. The rest of the file is left to pytest, which reads it next.
    deps, extras, table, headers = None, {}, [], []
    keys, tables = set(), set()  # under [project]: the keys set, and the tables declared or implied by a header
    for tokens in statements:
        if tokens[0][0] == "[":
            array_of_tables = len(tokens) > 1 and tokens[1][0] == "[" and tokens[1][1] == tokens[0][1] + 1
            table, i = key(tokens, 2 if array_of_tables else 1)
            closing = tokens[i:]
            if ([t for t, _, _ in closing] != ["]"] * (1 + array_of_tables)
                    or array_of_tables and closing[1][1] != closing[0][1] + 1
                    or "\n" in text[tokens[0][1]:closing[-1][1]] or not array_of_tables and table in headers):
                stop(tokens[0][1])
            if table[:1] == ["project"]:
                prefixes = {tuple(table[:n]) for n in range(2, len(table) + 1)}
                if (array_of_tables or table[1:2] == ["dependencies"] or len(table) > 2
                        and table[1] == "optional-dependencies" or prefixes & keys):
                    stop(tokens[0][1])
                tables |= prefixes
            headers.append(table)
            continue
        parts, i = key(tokens, 0)
        if i == len(tokens) or tokens[i][0] != "=" or i + 1 == len(tokens):
            stop(tokens[0][1])
        path = table + parts
        if path[:1] != ["project"]:
            continue
        if (len(parts) > 1 or path in (["project"], ["project", "optional-dependencies"]) or tuple(path) in keys
                or tuple(path) in tables):
            stop(tokens[0][1])
        keys.add(tuple(path))
        if path == ["project", "dependencies"]:
            deps = strings(tokens[i + 1:])
        elif path[:2] == ["project", "optional-dependencies"]:
            extras[path[2]] = strings(tokens[i + 1:])
        else:
            end = value(tokens, i + 1)
            if end != len(tokens):
                stop(tokens[end][1])
    return deps, extras

with open("pyproject.toml", "rb") as f:
    data = f.read()
try:
    import tomllib
except ImportError:  # Python 3.10
    deps, extras = by_hand(data)
else:
    try:
        project = tomllib.loads(data.decode("utf-8")).get("project")
    except (ValueError, RecursionError) as e:
        refuse(f"dependencies: tomllib does not read the file ({e}).")
    if not isinstance(project, dict):
        project = {}
    deps, extras = project.get("dependencies"), project.get("optional-dependencies", {})
def listed(reqs):
    return isinstance(reqs, list) and all(isinstance(r, str) for r in reqs)
if not listed(deps):
    refuse("dependencies: [project] has no list of strings named dependencies.")
if not isinstance(extras, dict):
    refuse("optional-dependencies: [project]'s optional-dependencies is not a table.")
if not all(listed(reqs) for reqs in extras.values()):
    refuse("optional-dependencies: an extra in [project.optional-dependencies] is not a list of strings.")
def name(req):
    m = re.match(r"\s*([\w.-]+)", req)
    if m is None:
        refuse(f"dependencies: the requirement {req!r} names no distribution.")
    return m.group(1)
def installed(req):
    try:
        md.distribution(name(req))
    except md.PackageNotFoundError:
        return False
    return True
absent = [r for r in deps if not installed(r)]
modules = [m for m in sys.argv[1:] if u.find_spec(m) is None]
print(" ".join(name(r) for r in absent), end=";")
print(" ".join(modules), end=";")
in_extras = [r for reqs in extras.values() for r in reqs]
def as_listed(dist):
    return next((r for r in in_extras if re.fullmatch(re.escape(dist) + r"\s*(?:[<>=!~].*)?", r, re.S)), dist)
print(" ".join(shlex.quote(r) for r in absent + [as_listed(m.replace("_", "-")) for m in modules]))
EOF
out="$("$py" -c "$read_deps" "${needs[@]}")" || crashed $?
if [[ "$out" == '!'* ]]; then
  echo "check.sh: cannot read pyproject.toml's ${out#!}" >&2
  exit 1
fi
missing_deps="${out%%;*}" out="${out#*;}"
missing_extra="${out%%;*}" install="${out#*;}"  # requirements last: a marker may hold a ;
missing="${missing_deps}${missing_deps:+${missing_extra:+ }}${missing_extra}"
if [ -n "$missing" ]; then
  what="${missing_deps:+$missing_deps, which the package needs}"
  what="${what}${missing_extra:+${what:+, and }$missing_extra, from the $extra extra}"
  # Name the distributions with the requirements in pyproject.toml, not `pip install -e ".[$extra]"`: run from a
  # worktree, that would point the environment's editable install at the worktree, for every session using the
  # environment. A fresh environment needs that install once, from the main checkout.
  echo "check.sh: $py ($exe) lacks $what. Install them into it" \
       "($exe -m pip install $install), or set PYTHON to an interpreter that has them. A fresh environment is set" \
       "up with pip install -e \".[dev]\" from the main checkout, not a worktree." >&2
  exit 1
fi
"$py" -m pytest -m "not slow" -q "$@"  # with arguments, only that selection; a later -m overrides "not slow"
if [ "$selection" -gt 0 ]; then
  echo "check.sh: the selected tests passed; no mypy, lint or docs build"
  exit 0
fi
"$py" -m mypy
PYTHON="$py" tools/lint.sh
out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT
"$py" -m sphinx -W --keep-going -q -b html docs/source "$out"
echo "check.sh: tests, mypy, lint and strict docs build passed"
