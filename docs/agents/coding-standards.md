# Coding standards

The judgement calls a reviewer checks in every diff. A rule a tool can decide lives in a check instead:

- `tools/lint.sh`: the lint rules this repo enforces.
- mypy: the types in `src/rocksteady`.
- `tests/test_vocabulary.py`: the phrases `GLOSSARY.md` avoids that are always wrong. A phrase wrong only in some contexts is a review call.
- `tests/test_wording_of_tests.py`: a test does not name the review or PR that found it.

Add a rule here when reviews raise the same call twice, or when the user admits one sooner (recorded on #92). Move it into a check, and delete it here, once a tool can decide it.

## Rules

- **Pin the exact value.** When code converts a value (coerces a type, counts, normalises a form), checks the items of a collection, or applies an offset, an origin, a phase or a zone, a test asserts the exact result. Its input must be one on which a weaker version of the code gives a different answer:
  - `type(x) is bool`, not `x == True`, which `np.True_` also passes;
  - a count of two, not one, so that `.any()` cannot stand in for `.sum()`;
  - for `any(...)` or `all(...)` over options, states, segments or masks, the deciding item (one that matches for `any`, one that fails for `all`) neither first nor last, beside items that decide the other way, or else two cases beside such items, one with it first and one with it last, so that neither the other check, `items[0]` nor `items[-1]` can stand in;
  - for an offset, an origin, a phase or a zone, a value that the code's fallback cannot reach by accident: not a whole number of periods from the default (an origin 3600 s from 0 with 7200 s periods, UTC-6 with 4 h periods), and not already in the zone a conversion targets (New York, not UTC, when the code may convert to UTC).

  In PR #104, a dropped `bool()` and a count that the only test held at 1 both survived the tests. In PR #139, `all(...)` and then the first option's subtype each survived in place of `any(...)` over the options: every case had subtypes on every state, and then only on the first state. The tests then needed a case at each end, subtypes on the first state only and on the last state only: with only the last-state case, the last option's subtype would have survived. In PR #136, a UTC-6 origin with 2 h periods was a whole number of periods from UTC, and an origin of 3e8 s with 300 s periods a whole number from 0 s, so a `tz_convert` mutant and then every mutant that ignored the origin survived. In PR #152, a UTC origin beside a naive index gave the same periods whether or not the code converted it to UTC.
- **A widened input brings its degenerate cases.** When a change makes an argument accept a new form, test that form's degenerate cases in the same change: a repeated item, an empty collection, a different order.

  In PR #104, accepting `(name, bool)` pairs as well as a mapping let one mask be named twice. Which pair won then depended on the order a set iterated in.
- **A test claims no more than it checks.** A test's name, docstring and comments say only what its assertions pin down. A word such as "every", "only" or "and nothing else", or a mechanism the test never exercises, is a claim its assertions must check; otherwise narrow the words, or add the check.

  In PR #126 (#118), a guard's docstring said "Every test marked `checkout_only` runs in a checkout …" while the guard checked a fixed list, and "Only the checkout-only tests check the conftest's PYTHONPATH under another install, so a checkout must run each of them", though only one of them does. In PR #120 (#109), a test named "…matches missing text and nothing else" checked three differing cases (fixed in #122).
- **A restatement keeps the code's qualifiers.** When prose (a guide page, the README, the CHANGELOG, a docstring, an example's comment) restates what the code does, or what a docstring or another page says it does, it carries over each qualifier the source states: "on its own", "for any call that both accept", "once its model is fitted in full". A restatement that drops one claims more than the code does. It is the prose counterpart of *A test claims no more than it checks*. `docs/agents/review.md`'s *Probing restatements* finds the sentences a change has made untrue; this rule asks for the qualifiers in the first draft.

  In PR #131 (#67), the own review and review 1 found four sentences that had dropped a qualifier:
  - "a catch-all declared last … takes only the segments that no earlier subtype can take within the constraints", without the module docstring's "on its own" (with the least-sum tie-break, a catch-all can take a segment to let a neighbour take an earlier subtype);
  - "returns the segments, objective and counts that 0.5.0 returned", without "for any call that both accept"; the first fix, "for any call that 0.5.0 also accepted", was still too wide;
  - "a longer segment never costs less", without "once its model is fitted in full", and "Pruning stays exact", without the exponential models' caveat on default bounds;
  - "On the optimiser's own segments, they give back the optimiser's subtypes", an example's comment, without the guide's "when the call's caps, durations and penalties name states only" (the docstring's "when those constraints name states only").
- **A loop over a caller's value ends on every input.** When code unwraps, walks or retries a value the caller passes, a test feeds it each form that gives back itself or its own kind, and checks that it ends with the result or error it had before: a masked value (`np.ma.masked[()] is np.ma.masked`), an array type whose items are 0-d arrays of that type (an astropy `Quantity`), a container that holds itself. A hang is worse than the error it replaced, and a test suite that hangs does not say which input did it.

  In PR #170 (#163), a loop that reads a 0-d array as the value it holds hung on a new form in each review: a masked 0-d array (review 1), a subclass whose items are its own type (review 2), and an object array that holds itself (review 3). Main had returned a result or raised an error for each.
- **A shortcut gives what the path it skips gave.** When a change keeps a worked-out value, skips a step or swaps a call for a cheaper one, and promises the same behaviour, a test keeps the old path as a reference and compares the two on the inputs that can tell them apart: a field that changes without being reassigned (a 0-d array written into), a subclass whose methods read state that changes, and an input on which the old path warns or raises. The shortcut gives the same values, and the same warnings and errors, where each property or call is used on its own as well as together.

  In PR #182 (#180), each review found a way kept derived values of a `CriterionResult` differed from 0.5.1: they went stale after a 0-d field was written into (review 1); `isinstance` in place of an exact type check would have kept them for a `float` subclass whose arithmetic reads state that changes (review 2); and working out all three at once made `invalid_reason`, read alone, warn on an overflow that only `ratio` and `outcome` reach (review 3).
- **A refusal's advice works when followed.** When code refuses an input and says what to change, a test pins the whole message, advice included. Following the advice to the letter clears that refusal, though a later check may still refuse for its own reason. Advice built from the input gets a case for each form that input can take: one the code normalises (setuptools builds `0.6.0rc1` from `0.6.0-rc1`), and one the advice would lead straight into another refusal (a version the same guard refuses).

  In PR #199 (#189), the own review found that a tag spelt `v0.6.0-rc1`, on a `0.6.0rc1` build, was told to set `__version__` to `0.6.0-rc1`, which builds `0.6.0rc1` again. Review 1 found the same advice failing when followed for a tag that spells another version unnormalised (`v0.6.1-rc1`), and for a tag that names a dev or local version, which the guard's dev-or-local check then refused.
