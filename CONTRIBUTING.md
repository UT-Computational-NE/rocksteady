# Contributing to rocksteady

This guide says how a change gets into rocksteady. It points to the pages that already cover each step rather than
repeating them. Everyone who takes part follows the [code of conduct](CODE_OF_CONDUCT.md). To report a security
vulnerability, follow the [security policy](SECURITY.md) instead of opening an issue.

## Start with an issue

Every change starts as an issue: a
[bug report or a feature request](https://github.com/UT-Computational-NE/rocksteady/issues/new/choose). Agree on the
change in the issue before writing code, so that no work goes into a pull request that won't merge. A pull request
names the issue it closes (`Closes #<number>`).

## Set up and run the tests

The documentation's [Development](https://rocksteady.readthedocs.io/en/latest/development.html) page covers setting
up an environment, running the tests and building the docs.

## Run the checks

[`tools/check.sh`](tools/check.sh) runs the fast checks that CI runs: the tests without the slow ones, mypy, lint
and the strict docs build. Run it before you open a pull request; CI runs these checks, and more, on each pull
request.

## Use the project's vocabulary

[`GLOSSARY.md`](GLOSSARY.md) defines the words rocksteady uses for its concepts, and the words it avoids. For
example, a sample has a label and a segment has a state. `tests/test_vocabulary.py`, one of the tests that
`tools/check.sh` runs, fails on some uses of the phrases that the glossary avoids.

## Record a change in behaviour

A change in behaviour gets an entry under "Unreleased" in [`CHANGELOG.md`](CHANGELOG.md). After a release there
is no such section: the first entry adds it, above the latest release.

## Review

A pull request merges into `main` only after an approving review from someone with write access to the
repository.
