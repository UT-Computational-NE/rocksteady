# Changelog

## Unreleased

### Tests and CI

- `tools/check.sh` reads only `[project]`'s `dependencies` in
  `pyproject.toml`, not the first `dependencies` key in any table, and
  takes the install advice for a missing module of the extra only from
  `[project.optional-dependencies]`, not from any matching string in the
  file. It reads the file with `tomllib`, as setuptools does. Python 3.10
  has no `tomllib`, so there it reads the file by hand, in fewer forms, and
  refuses the rest: among them a multi-line string anywhere in the file, a
  repeated table header, and, in `[project]` or a table under it, a dotted
  key, a key set twice, a string with an escape other than `\"` and `\\`,
  and a value other than a string, an array or an inline table (for
  `dependencies` and each extra, other than a list of strings). On 3.10, a
  form that `tomllib` refuses elsewhere in the file is left to pytest,
  which reads the file next. A form either reader refuses (on 3.11 and
  later, any file `tomllib` does not read), a `[project]` without a
  `dependencies` list, and an empty requirement in it each stop the run
  with a message that names what it cannot read in `pyproject.toml`
  (`dependencies` or `optional-dependencies`), not a traceback (#206).

## 0.6.0

The first release published to PyPI, so `pip install rocksteady` installs
it, and archived on Zenodo, with a DOI (#184). Subtypes with models of
their own, reports by subtype and soft count caps (#57, #58, #59);
transients joined to their neighbours' levels with `join_transients=True`
(#179); `batch.run` in about 40 % less time per sample on one machine,
with the same output (#180); periods of numeric times worked out in exact
arithmetic (#155, #165); with an aware `DatetimeIndex`, an aware
`period_origin` converted to the index's zone (#144, #159). Breaking:
`count_by_period`, `optimal_segments` and `OptimalSegmentation.counts`
refuse by name a `per` or `period_origin` that is NaT, a numeric
`period_origin` that is not finite, a time as `per` or `period_origin` of
numeric times, and an aware `period_origin` string without a whole date
(#138, #144, #154, #159, #163); with numeric times, `count_by_period` and
`optimal_segments` refuse a `per` that gives a sample a period number of
`2**53` or more in magnitude, counted from the period start in
`[0, per)` (#155, #165); and a criterion's `relative`, and two `Timing`
options, must be `True` or `False` (#178). The Board of Regents,
The University of Texas System is named as copyright holder (#187); the
author is named in full, with a citation file (#190); the funding is
acknowledged (#188); and the repository has a code of conduct, a security
policy and a contributing guide (#191).

Upgrading from 0.5.1. Behaviour changes to check:
- **Breaking:** with times as a `DatetimeIndex`, `count_by_period`,
  `optimal_segments` and `OptimalSegmentation.counts` refuse a
  `period_origin` that pandas reads as NaT (`pd.NaT`, `"NaT"`, `""`,
  `np.datetime64("NaT")`, `pd.NA`) with a `ValueError` that names it
  (#138). 0.5.1 accepted it and put every sample in one period indexed
  `NaT`, so a `max_counts` cap bound the whole record as one period (on
  pandas 1.5, `pd.NA` raised `TypeError`). A `per` that pandas reads as NaT
  (`pd.NaT`, `"NaT"`, `""`, `pd.NA`, `np.timedelta64("NaT", "h")`) raised
  pandas' `TypeError` (`unsupported operand type(s) for //`; on pandas 1.5,
  `OutOfBoundsTimedelta` or `ValueError` for some forms); it now raises
  `ValueError`.
- **Breaking:** with numeric times, `count_by_period`, `optimal_segments`
  and `OptimalSegmentation.counts` refuse a `period_origin` that is not a
  finite number of seconds (#144). 0.5.1 accepted `np.nan`, `np.inf` and
  `-np.inf` and put every sample in one period (indexed by that value), so a
  `max_counts` cap bound the whole record as one period. `pd.NaT`, `pd.NA`
  and a numpy NaT (`np.datetime64("NaT")` or `np.timedelta64("NaT")`, any
  unit; #154), as `period_origin` or as `per`, raised `float()`'s
  `TypeError`; they now raise `ValueError`.
- **Breaking:** with numeric times, `count_by_period` and
  `optimal_segments` refuse a `per` that gives a sample a period number of
  `2**53` or more in magnitude, counted from the period start in
  `[0, per)` (`period_origin` modulo `per`), with a `ValueError` that names
  `per`, `period_origin` and the sample's time (#155, #165). With
  `per=1e-300`, `optimal_segments(..., method="exact")` on six hourly
  samples from 0 s did not finish in 20 s in 0.5.1. Some calls are refused
  that 0.5.1 got right: `per=1` with samples at `2**53` s and on, 2 s
  apart, gave each sample its own period. `count_by_period` with a `per`
  also refuses an infinite time, naming it (`optimal_segments` already
  refused one); 0.5.1 counted that sample in a period of its own, far
  from the times. A period start past the most negative float is refused
  too, naming `per`, `period_origin` and the sample (#165); only a `per`
  near the largest float gives one. With `per=1.5e308`, 0.5.1 indexed the
  period of the sample at `-1.7e308` s as `-inf`.
- With numeric times, each sample falls in the period exact arithmetic
  gives it, taking the floats as given, and each period is indexed by the
  float nearest its exact start (#165). 0.5.1 worked periods out in
  floats, which gave wrong periods without an error when `period_origin`
  was far from the times.
  Six hourly samples from 0 s with `per=7200` fell in one period with
  `period_origin=1e300` (the period numbers overflowed int64), and in two
  periods, starting 0 s and 16384 s, with `period_origin=1e20`; they now
  fall two to a period, in periods starting -800 s, 6400 s and 13600 s.
  With `period_origin=-(2**48) * 7200`, the periods were indexed 0 s,
  7168 s and 14336 s, not 0 s, 7200 s and 14400 s. Floats also misplaced
  a sample just before a period start: with `per=0.1`, the sample at
  0.5 s fell in the period indexed 0.5; the float `0.1` is a little more
  than a tenth, so five periods end just after 0.5 s, and it now falls in
  the period indexed 0.4.
- **Breaking:** with numeric times, `count_by_period`, `optimal_segments`
  and `OptimalSegmentation.counts` refuse a time as `per` or
  `period_origin`, whatever its unit, with a `ValueError` that names it
  (#163): numeric times are seconds, and a time is never read as a number
  of them. 0.5.1 read an `np.timedelta64` or `np.datetime64` in
  nanoseconds, an `np.timedelta64` without a unit, or a 0-d array of one,
  as that many seconds: `per=np.timedelta64(3600, "ns")` gave hourly
  periods. Every other time (`np.timedelta64(1, "h")`, `pd.Timedelta`,
  `pd.Timestamp`, `pd.Period`, a `pd.DateOffset`, or a `datetime`, `date`,
  `time` or `timedelta`) raised `float()`'s `TypeError`. So did a 0-d
  array of a NaT (numpy's or `pd.NaT`) or of `pd.NA`, which now gets the
  `ValueError` of the value it holds.
- With an aware `DatetimeIndex`, an aware `period_origin` in another zone
  starts different periods: it is converted to the index's zone first
  (#144). Beside a Chicago index in March, `"2026-03-02 07:00+00:00"`
  started four-hour periods at 19:00, 23:00, 03:00, ...; it now starts them
  at 21:00, 01:00, 05:00, ..., as `"2026-03-02 01:00-06:00"` (01:00 in
  Chicago) does. The conversion is at the origin's own instant, so its date
  decides the hour: `"2026-07-01 07:00+00:00"` is 02:00 in Chicago
  (daylight saving time) and starts them on 02:00's grid, even beside a
  March record (#159). An origin in the index's own zone (that zone, not
  a fixed offset such as `-06:00`, which is Chicago's only in winter) with
  a whole date (see the next item), or a naive one, gives the same periods
  as in 0.5.1; beside a naive index, an aware origin still keeps its own
  clock.
- **Breaking:** with times as a `DatetimeIndex`, `count_by_period`,
  `optimal_segments` and `OptimalSegmentation.counts` refuse an aware
  `period_origin` string without a whole date (year, month and day), such
  as `"07:00+00:00"`, `"7am UTC"` or `"2026-03 07:00+00:00"`, with a
  `ValueError` that names it (#159). 0.5.1 read it on its own clock, on
  the date pandas gave it: today, year 1 or the 1st of the month. Before
  pandas 3.0, 0.5.1 raised `OutOfBoundsDatetime` on a string dated in
  year 1: pandas 1.5 cannot parse it, and on pandas 2.x 0.5.1 could not
  cast it to nanoseconds. Converted to the index's zone, as an aware
  origin now is, today's date would make the periods depend on the season
  the code runs in. A naive string without a date (`"01:00"`) is still
  accepted.
- **Breaking:** `DeviationCriterion` and `AsymptoteCriterion` refuse a
  `relative` that is not `True` or `False`, and `Timing` refuses such a
  `hold_when_undecided` or `undecided_counts_toward_hold`, with a
  `ValueError` that names the criterion or option, as in
  "DeviationCriterion 'power': relative must be True or False, got
  'false'" or "Timing.hold_when_undecided must be True or False, got
  'false'" (#178). A numpy bool is accepted. `build_detector` refuses them
  in a spec the same way. 0.5.1 read text, numbers, `None` and lists as
  true or false, so `"false"` from a TOML or YAML spec was read as true,
  with no error: `relative="false"` judged the criterion relative to the
  signal's level (a `DeviationCriterion` with `limit=1.0` allowed a
  deviation of 100 % of the level, or of `scale_floor` if larger, not 1
  signal unit), and `hold_when_undecided="false"` kept the last decided
  label through undecided windows.
- Two error messages read differently; code that matches their text needs
  updating (#137; the rule is under Changed). Without `subtypes`, `initial`
  or `final`, the infeasibility `ValueError` of `optimal_segments` opened
  "no segmentation satisfies the constraints (counts, durations,
  transitions, first and last segments) and the subtypes' conditions on
  these candidate breakpoints"; it now opens "no segmentation satisfies
  the constraints (counts, durations, transitions) on these candidate
  breakpoints". Without subtypes, `initial` or `final`, `classify_segments`'
  error opened "these segments cannot be typed: no choice of subtypes
  satisfies the transitions, first and last segments and the subtypes'
  conditions"; it now opens "these segments cannot be typed: they do not
  satisfy the transitions". A call with subtypes but neither `initial` nor
  `final`, or with `initial` or `final` but no subtypes (an empty
  `subtypes` counts as none), changes its opening too: it keeps only the
  clauses it uses (see Changed). In the first case, both openings drop ",
  first and last segments". In the second, `optimal_segments` drops " and
  the subtypes' conditions", and `classify_segments`' error opens "these
  segments cannot be typed: they do not satisfy the transitions, first and
  last segments". Only a call with subtypes and also `initial` or `final`
  keeps 0.5.1's opening. Matching "no segmentation satisfies the
  constraints" or "these segments cannot be typed" still works.
- The tables of segments gain a `subtype` column after `state` (`None` for
  a segment without one): `report.fit_report`'s and `compare_report`'s
  `by_interval`, `Report.by_interval` and `Report.to_dict()`, and
  `metrics.stats_by_segment` (#58). Code that reads these columns by
  position, or compares whole frames, needs updating. The printed table of
  segments gains a `subtype` column only when some segment has a subtype.
- A model spec keyed by state may have a `"subtypes"` key (#57) and a
  `"join_transients"` key (#179), so the `ValueError` for any other key
  reads "a state-keyed model spec may only have keys ['indeterminate',
  'steady', 'transient'], 'subtypes' and 'join_transients', with at least
  one state, got [...]"; 0.5.1's read "... may only have keys
  ['indeterminate', 'steady', 'transient'], got [...]". Matching "a
  state-keyed model spec may only have keys" still works.
- `Subtype` has a new seventh field, `model` (None unless given; #57),
  which shows in its `repr` and in `dataclasses.asdict`, and makes
  `dataclasses.astuple` seven items long.
- `OptimalSegmentation` has two new fields, `models` and `overflow`, after
  `subtypes`, and its `info` holds `"overflow_cost"` and
  `"free_parameter_cost"` (#57, #59, #179). `n_fits` can be lower (or
  higher with `first_order` and `y0` fixed, whose segments are no longer
  pruned), and `info["upper_bound"]` finite where it was infinite (#175).
- `optimal_segments` with `first_order` and `y0` fixed returns the optimum
  where 0.5.1 could return a segmentation that cost more, and can take many
  times longer (#175; see Fixed).
- `StepChange.update`, given a value numpy cannot store as a float64
  (`"x"`), raises on that call and leaves the value out of its history
  (#180). 0.5.1 kept it, and raised once the history was full and on every
  call until the value left it, so the flags after it can differ too. The
  detector gives `StepChange` floats only.
- Otherwise, every call returns what 0.5.1 returned and raises where 0.5.1
  raised.

### Added

- A citation file, `CITATION.cff` (CFF 1.2.0), so that GitHub offers "Cite
  this repository": the author, with affiliation and ORCID, the
  license, the repository, the docs, and the version and release date of
  the release, 0.6.0 (#190, #193). The sdist ships it.
- A `.mailmap` that shows the author's two git identities as one,
  Nicholas Patrick Luciano (#190).
- The package's project URLs list the documentation,
  https://rocksteady.readthedocs.io, which PyPI shows in the package page's
  sidebar (#188).
- `Subtype(model=...)`: a subtype fits its segments with a model of its
  own instead of its state's, in `optimal_segments` (a pulse fitted with a
  parabola among transients fitted with a line, say). With `"bic"`, such a
  subtype takes its model's penalty. A model spec keyed by state may list
  subtypes' models under `"subtypes"`, as `{"steady": 0, "transient": 1,
  "subtypes": {"pulse": 2}}`, for `fit.piecewise_fit`, `fit.fit_model`,
  `fit.resolve_model`, `fit.validate_models` and `report.fit_report`; the
  new `OptimalSegmentation.models` is that spec for the optimiser's
  signal, so `fit_report(values, res.segments, {signal: res.models})` fits
  each segment as the optimiser did (#57).
- Reports by subtype, `by="subtype"`: `report.fit_report` and
  `metrics.stats_by_state` follow each state's row with one row per subtype
  its segments carry, sorted by name; `optimal.count_by_period` follows
  each state's column with its subtypes' columns, counting as
  `OptimalSegmentation.counts` does; `compare_segments` labels each sample
  with its segment's subtype, or its state when it has none. They take
  segments from any source, and refuse a subtype carried by segments of
  two states, or named like a state, like `"all"` (in `fit_report`,
  `stats_by_state` and `count_by_period`) or like `"none"` (in
  `compare_segments`) (#58).
- Soft caps for `optimal_segments`: `overflow_penalty={name: cost}` lets
  the caps of names in `max_counts` be exceeded, each segment beyond its
  cap in a period (counted once against each period it touches) adding
  `cost` to the objective, so an unusual day gets an extra
  segment at a cost instead of a distorted segmentation or no result. The
  search stays exact, with no more count layers than hard caps.
  `OptimalSegmentation.overflow` holds the segments beyond each soft cap per
  period, `info["overflow_cost"]` their cost, and `summary()` names the caps
  that overflowed. Transitions, `initial`, `final` and durations stay hard
  (#59).
- Joined transients for `optimal_segments`: `join_transients=True` fits
  each transient as the line from the previous steady segment's level, at
  its first sample, to the next segment's level, at that segment's first
  sample, so a transient between two different levels can no longer be
  flat and take a plateau that a cap keeps from being steady. At the record's start or end only its inner
  side is joined. Steady segments are fitted on their own, as before (ADR
  0002). The option needs `{"steady": 0, "transient": 1}` (a subtype's own
  model too) and refuses `indeterminate`; no transient follows a
  transient, and none borders a steady segment with no finite sample. With
  `"bic"`, a transient joined on both sides is charged no free parameter.
  The search stays exact on the candidates, at up to about `m**4` steps
  for `m` candidates: a day of 1 s samples with 288 candidates and
  `refine` took about 9 s on an Apple M3 Max, against 2 s without the
  option.
  `OptimalSegmentation.models` carries `"join_transients": True`, which
  `fit.piecewise_fit`, `fit.validate_models` and `report.fit_report`
  accept, so the report fits the segments as the optimiser did; given
  segments it cannot join, `fit_report` raises `ValueError` naming them
  (#179).

### Changed

- The package metadata names the author in full, Nicholas Patrick Luciano,
  with an email, as author and as maintainer (#190). The author was
  "Nicholas Luciano", without an email, and there was no maintainer. The
  docs name the same author, in place of UT Computational NE.
- LICENSE (bundled in the sdist and the wheel), the README and the docs'
  copyright now name the Board of Regents, The University of Texas System
  as copyright holder, in place of UT Computational NE (#187). The license
  is still BSD 3-Clause.
- `batch.run` takes about 40 % less time per sample, with the same output
  bit for bit (#180). On an 86,400-sample day with a TRIGA-like detector
  (five deviation criteria, three step disturbances, a floor latch), 113 µs
  became 66 µs on one machine. `CriterionResult` keeps its
  `invalid_reason`, `ratio` and `outcome` until `statistic`, `uncertainty`,
  `limit` or `k` is reassigned, and only while each of them is exactly a
  `float`, `int` or `np.float64`, whose value and arithmetic cannot change
  (a subclass of `CriterionResult`, or a field of another type or of a
  subclass of these, still works them out on every read).
  `batch.run` reads each ratio once a row. `DeviationCriterion`,
  `stats.linear_fit` and `StepChange` take their means without
  `ndarray.mean`'s wrapper, which gives the same values. `StepChange` keeps
  its history in a float64 array rather than a deque, so a value numpy
  cannot store as a float64 (`"x"`; `None` is stored as NaN, as before),
  given to `StepChange.update` directly, raises on that call and is left
  out of the history. 0.5.1 kept it, and raised once the history was full
  and on every call until the value left it, so the flags after it can
  differ too. The detector gives `StepChange` floats only.
- With an aware `DatetimeIndex`, an aware `period_origin` in another zone
  is converted to the index's zone before periods start on its wall clock,
  so the same instant in any zone starts the same periods. It was read on
  its own clock: beside a Chicago index, 07:00 UTC on a date in standard
  time (01:00 in Chicago) started four-hour periods on 07:00's grid
  (23:00, 03:00, ...), not 01:00's. It is converted at its own instant, so
  07:00 UTC on a date in daylight saving time (02:00 in Chicago) starts
  them on 02:00's grid, whatever the record's season (#159). An origin in
  the index's own zone (not a fixed offset that matches it in one season)
  with a whole date, or a naive one, gives the same periods as before;
  beside a naive index, an aware origin still keeps its own clock (#144).
- An aware `period_origin` string without a whole date (year, month and
  day) is refused with a `ValueError` that names it, beside an aware or a
  naive index: pandas dates `"07:00+00:00"` today, `"7am UTC"` in year 1
  (pandas 1.5 cannot hold it) and `"2026-03 07:00+00:00"` on the 1st
  (#159). A zone name dateutil does not know is left to pandas, which
  refuses it (pandas 3) or drops it with a warning and reads the time as
  naive; the machine's own zone name (`"07:00 CST"` on a machine in
  Chicago) counts as aware, and without a date is refused.
- `python-dateutil` (2.8.1 or later) is a declared dependency; pandas
  already required it. `optimal.py` uses it to tell an aware string
  without a whole date (#159).
- The `ValueError` for an infeasible `optimal_segments` names only what
  the call uses: "first and last segments" only when `initial` or `final`
  is given, and "the subtypes' conditions" only with subtypes. Without
  them it opens "no segmentation satisfies the constraints (counts,
  durations, transitions) on these candidate breakpoints".
  `classify_segments`' error does the same, and without subtypes it says
  the segments "do not satisfy the transitions" instead of naming a choice
  of subtypes and their conditions (#137).
- `optimal_segments` prunes where it used to run unpruned: when the cheap
  constant fits that bound the search chose a segment too short for a slow
  model (`first_order`, `exp`) to fit, `info["upper_bound"]` was infinite.
  The model is now kept off segments with no more valid samples (but not
  off those with none) and the constant fits choose again, so with the
  built-in models the bound is finite whenever a segmentation the models
  can fit exists. Results do not change (except by the `y0` fix under
  Fixed); `n_fits` can fall. A cheap `overflow_penalty` made this
  likelier, and it happened without soft caps too (#175).

### Fixed

- `optimal_segments` with `first_order` and `y0` fixed could return a
  segmentation costing more than the optimum, with `prune=True` (the
  default) whenever the pruning bound was finite: pruning assumes a
  segment's cost never falls as it grows, but `y0` is pinned at the
  segment's first valid sample, so a segment that starts earlier can cost
  less. Such a model's segments are no longer pruned, so every candidate
  segment is fitted with it, and a call can take many times longer: on 300
  samples with `method="exact"`, 78 s where it took 9 s before this change
  (and missed the optimum). `max_duration_s` limits the segments fitted
  (#175).
- With times as a `DatetimeIndex`, a `per` that pandas reads as NaT
  (`pd.NaT`, `"NaT"`, `""`, `pd.NA`, `np.timedelta64("NaT", "h")`) is
  refused with a `ValueError` that names it; it failed with pandas' bare
  `TypeError` (`unsupported operand type(s) for //`). A `period_origin`
  that pandas reads as NaT is refused the same way; it raised nothing and
  put every sample in one period indexed `NaT`, so a `max_counts` cap
  bound the whole record as one period. This applies to `count_by_period`,
  `optimal_segments` and `OptimalSegmentation.counts` (#138).
- With numeric times, a `period_origin` that is not a finite number of
  seconds (`np.nan`, `np.inf`, `pd.NaT`, `pd.NA`) is refused with a
  `ValueError` that names it. A NaN or infinite origin raised nothing and
  put every sample in one period (indexed `nan`, `inf` or `-inf`), so a
  `max_counts` cap bound the whole record as one period; `pd.NaT` and
  `pd.NA` failed with `float()`'s `TypeError`, as did a `per` of either,
  which now gets "per must be a positive number of seconds". This applies
  to `count_by_period`, `optimal_segments` and
  `OptimalSegmentation.counts` (#144).
- With numeric times, a numpy NaT (`np.datetime64("NaT")` or
  `np.timedelta64("NaT")`, any unit) as `period_origin` gets "period_origin
  must be a finite number of seconds", and as `per` gets "per must be a
  positive number of seconds", each naming the value; both failed with
  `float()`'s `TypeError`. This applies to `count_by_period`,
  `optimal_segments` and `OptimalSegmentation.counts` (#154).
- With numeric times, periods are worked out in exact arithmetic: each
  sample falls in `floor((t - period_origin) / per)`, taking the floats as
  given, and each period start is the float nearest
  `period_origin + k * per`. Floats rounded `t - period_origin` when the
  origin was far from the times (`1e20` beside hourly samples from 0 s,
  with `per=7200`), and past `2**63` in magnitude the period numbers
  overflowed int64 (with `period_origin=1e300`, every sample fell in one
  period); they also misplaced a sample whose quotient rounded onto a
  period start, and the period starts themselves. All of it happened
  without an error (#155, #165). A `per` that gives a sample a period
  number of `2**53` or more in magnitude, counted from the period start in
  `[0, per)`, is refused with a `ValueError` that names `per`,
  `period_origin` and the sample's time: from `2**53` on, a float no
  longer holds every whole number, and a tiny `per` made the optimiser
  walk every period. This applies to `count_by_period` and
  `optimal_segments`. `count_by_period` with a `per` also refuses an
  infinite time, naming it; it counted that sample in a period of its
  own, far from the times (#155). A period start past the most negative
  float, which no index can show, is refused by name; it was indexed
  `-inf` (#165).
- With numeric times, a time as `per` or `period_origin` gets "with
  numeric times, per (or period_origin) must be a number of seconds, not a
  time", naming the value, whatever its unit: an `np.datetime64` or
  `np.timedelta64` of any unit or none, a `pd.Timestamp`, `pd.Timedelta`,
  `pd.Period` or `pd.DateOffset`, or a `datetime`, `date`, `time` or
  `timedelta`, each also in a 0-d array. A numpy time in nanoseconds, or
  an `np.timedelta64` without a unit, was read as that many seconds, and
  the rest failed with `float()`'s `TypeError`. A 0-d array of a NaT
  (numpy's or `pd.NaT`) or of `pd.NA` is read as the value it holds, so it
  gets that value's `ValueError`; it failed with `float()`'s `TypeError`.
  This applies to `count_by_period`, `optimal_segments` and
  `OptimalSegmentation.counts` (#163).

### Documentation

- An Acknowledgments section in the README and on the docs front page:
  rocksteady was developed at The University of Texas at Austin with
  funding from the State of Texas through the Texas Nuclear Digital Twin
  Program (#188).
- `docs/adr/0003-the-board-of-regents-holds-the-copyright.md`: why the
  Board of Regents holds the copyright under BSD 3-Clause, that
  rocksteady was never released under MIT, and why tags v0.2.0 to v0.5.1
  keep UT Computational NE (#187).
- A code of conduct (Contributor Covenant 2.1; reports go to the
  maintainer), a security policy (report a vulnerability through GitHub's
  private vulnerability reporting; only the latest release is supported),
  a contributing guide, issue templates for bug reports and feature
  requests, and a pull request template (#191). `tests/test_vocabulary.py`
  scans them too.
- `docs/agents/coding-standards.md`: a refusal's advice works when
  followed; a test pins the whole message, and advice built from the input
  gets a case for each form the input can take (#189).
- `docs/agents/coding-standards.md`: a test claims no more than it checks;
  its name, docstring and comments say only what its assertions pin down
  (#128).
- `docs/agents/coding-standards.md`: a restatement keeps the code's
  qualifiers; prose that restates what the code does carries over each
  qualifier its source states, such as "on its own" (#133).
- `docs/agents/coding-standards.md`: a check whether any item, or every
  item, of a collection matches is tested with the deciding item neither
  first nor last, beside items that decide the other way (or with a case at
  each end), so that neither the other check (`all(...)` for `any(...)`),
  the first item nor the last can stand in for it (#146, #156).
- `docs/agents/coding-standards.md`: a loop over a caller's value ends on
  every input; a test feeds it each form that gives back itself or its own
  kind (a masked value, an array type whose items are its own type, a
  container that holds itself) (#163).
- `docs/agents/coding-standards.md`: a test that pins an offset, an origin,
  a phase or a zone uses one the code's fallback cannot reach by accident:
  not a whole number of periods from the default, and not already in the
  zone a conversion targets (#158).
- `docs/agents/review.md`: the shape of `review.json` for a review posted
  as the bot: `event`, `body`, `comments[]` and `commit_id` (#79).
- `docs/agents/review.md`: a change that converts a time between zones, or
  reads one on a wall clock, is probed with an input from the other
  daylight-saving season, one without a whole date, and the fall-back and
  spring-forward hours (#159).

### Tests and CI

- `tests/test_package_metadata.py` checks the installed distribution, not
  the source tree: its license expression is `BSD-3-Clause`, its bundled
  LICENSE has the Board of Regents copyright line, and no requirement is a
  direct URL (#187). The test jobs run it against the editable install,
  the build job against the wheel. Outside an sdist, it also fails when the
  installed license file differs from the LICENSE of the checkout or
  worktree the tests run from, as an editable install's does after LICENSE
  is edited, until it is reinstalled. Each check also runs on distributions
  the tests build in a temporary directory, with each fault it finds.
  The tests also check that the project URLs include Documentation,
  https://rocksteady.readthedocs.io (#188).
- `tests/test_package_metadata.py` also checks that the installed
  distribution names Nicholas Patrick Luciano, with the email, as author
  and as maintainer, and that the citation file at the root of the
  checkout or sdist gives the installed distribution's version, in double
  quotes, as its one top-level `version` (#190).
- The build job runs `twine check --strict` on the sdist and the wheel
  (#187).
- `.github/workflows/publish.yml` uploads a published GitHub Release to
  PyPI, by trusted publishing from the environment `pypi`, with no stored
  token; it runs on nothing else, no push or pull request (#189). It builds
  the sdist and the wheel once and runs `twine check --strict` on them.
  `tools/check_release_version.py` then refuses, before any upload, a
  built version other than the release tag without its leading `v`, and a
  dev or local version, saying what to change.
- The repository's ignore rules cover each clone's local agent settings,
  `.claude/settings.local.json` (#188).
- The wall-clock test of `period_origin` pins each accepted form beside a
  Chicago `DatetimeIndex`: a naive string, `pd.Timestamp`,
  `datetime.datetime` and `np.datetime64` (in ns and in minutes), and aware
  ones in Chicago, UTC and New York, each through `count_by_period` and a
  capped `optimal_segments` (#145). It also pins aware strings with a date
  (ISO, `Z` and RFC 2822 forms) and a naive string without one (#159).
- An aware `period_origin` dated in the other season from a Chicago record
  is pinned on its own instant's grid: a July 07:00 UTC beside a March
  record on 02:00's, and a March one beside a July record on 01:00's,
  through `count_by_period` and a capped `optimal_segments` (#159). On
  pandas 3, a zone name pandas does not know (`"07:00 CST"`) is pinned to
  get pandas' own error, with no warning before it.
- CI's `min-deps` job pins python-dateutil 2.8.1, the oldest that
  `pyproject.toml` allows, and prints it (#159, #172).
- A Ctrl-C or SIGTERM during `tools/mutate.py`'s restore of a file waits
  until the file is back, whatever thread takes the signal (#172). The
  restore blocked both with a signal mask, which holds a signal in the
  calling thread only. A signal sent to the process could go to another
  thread that did not block it, and the main thread then ran the handler
  at its next signal check (on CPython 3.10, its next GIL re-take or
  explicit check), mask or not: in the middle of the write, leaving the
  file empty, or after the restore, so that it raised nothing there. The
  tool's own process has one thread, but
  `test_a_signal_during_the_restore_waits_for_it_to_finish` ran the
  restore in pytest's, beside numpy's OpenBLAS threads (3 on CI's runner).
  It failed there now and then, and on 3 of 3 runs with python-dateutil
  2.8.1 in `min-deps`; why that version made it fail every time, and why
  no interrupt surfaced later in those runs, was not traced. The restore
  now holds the signals with Python handlers, which run in the main
  thread, and once the file is back sends the held signals again in the
  order they came, the first whose handler raises ending the restore. A
  signal that comes while it swaps the handlers in still lets it write the
  file. It must be called from the main thread. The test now runs a
  thread of its own that does not block the signal and waits until some
  thread has taken it, so the old restore fails it every time; it covers
  SIGTERM too.
- The hang test in `tests/test_mutate.py` no longer fails on a loaded
  machine. Its `TIMEOUT` of 3 s also bound the unmutated run and the quick
  mutant, whose pytest start-up alone could exceed it; it is now 20 s, and
  the test's project slows every pytest start-up by 3 s, so the test
  itself shows the headroom. It takes about 27 s (#134). Its bound on the
  whole run is now 60 s and its slow test sleeps 120 s: at 50 s against a
  60 s sleep, the bound gave out under load before the quick mutant's
  `TIMEOUT` would (#148).
- The `[timeout]` case of `test_a_process_a_test_started_ends_with_the_run`
  gets the same headroom. Its `TIMEOUT` of 4 s also bound the unmutated
  run, and the mutant's run until it started its child; it is now 20 s,
  with every pytest start-up in its project 3 s slower. It takes about
  30 s (#147).
- `tools/check.sh` stops before pytest, naming them and the install
  command, when its interpreter lacks one of the package's
  dependencies (those `pyproject.toml` lists: numpy, pandas and, since
  #159, python-dateutil). It names an
  interpreter that exits non-zero, which ended the script without a message
  of its own, and a `PYTHON` that is not executable, which it called
  missing (#90).
- `tools/check.sh` checks the package's dependencies as installed
  distributions (`importlib.metadata`), not as modules named like them, so
  a dependency whose module has another name (python-dateutil's is
  `dateutil`) counts as installed, and a dotted name is not imported. Its
  read of `pyproject.toml`'s `dependencies` survives a requirement with
  extras (`"pkg[x]>=1"`), whose `]` ended the list early, and a list over
  several lines with comments, single-quoted strings or escaped quotes. A
  list it cannot read stops the run. The install command gives each
  missing requirement as written there, with its extras, version and
  marker, quoted for the shell (as it does the extra's, which may now
  have a space before the version). Markers are not evaluated, so a
  requirement whose marker is false still counts as needed, and an
  installed dependency's extras are not checked (#153).
- `tools/check.sh` keeps the number of its pytest arguments, not a yes or
  no worked out in a subshell, to tell a selection from the full run, with
  no behaviour change (#95).
- mypy also checks the bodies of functions without annotations
  (`check_untyped_defs`); the one finding needed a `cast`, with no
  behaviour change (#98).
- `tests/test_lint_sh.py` lints a module in each of `src`, `tests`, `tools`
  and `examples`, so dropping a directory from either linter's command in
  `tools/lint.sh` fails a test (#115).
- `tests/test_vocabulary.py` flags "passing state" after any of "a", "the",
  "its", "their" and "each", not only "a passing state" (#81). "domain
  rule" no longer counts after "time" or "frequency" (with a hyphen or a
  space) or before "out", so "time-domain rules" and "the frequency domain
  rules out …" pass, while "cross-domain rules" is still flagged. "all
  statistics under limits" and "within a tolerance band of the sensor"
  stay flagged by choice: syntax cannot tell them from the wrong uses, and
  "under their limits" and "within the sensor's tolerance band" say them
  without the phrase (#89).
- Each near-miss in `tests/test_vocabulary.py` must share a word other than
  an article with its phrase and sit on a boundary of the phrase's pattern
  (relaxing that boundary alone flags it). An entry needs at least one, a
  narrowing (`after`, `not_after`, `not_before`) needs one on it, and each
  boundary needs one across the entries (#89).

## 0.5.1

Caller-named subtypes for best-fit segments, with `classify_segments`
(#55, #67); an infeasibility error that names where it gets stuck (#62);
docs in the glossary's terms (#56); no numpy 2.5 warnings on pandas 2.x
(#121); a period beside a `DatetimeIndex` must carry a unit (#127).

Upgrading from 0.5.0. Behaviour changes to check:
- **Breaking:** `optimal_segments` refuses two calls that 0.5.0 accepted:
  a state whose `min_duration_s` exceeds its `max_duration_s` (#117), and
  a `penalty` mapping that names something other than a state with a model
  or a subtype (#63).
- **Breaking:** with times as a `DatetimeIndex`, `count_by_period`,
  `optimal_segments` and `OptimalSegmentation.counts` refuse a number as
  `per` or `period_origin`, and a `per` without a unit (`"7200"`, a
  unitless `np.timedelta64`). 0.5.0 read such a number as nanoseconds, so
  `per=7200` gave 7200 ns periods; give `"2h"`, a Timedelta, or a
  timestamp for `period_origin` (#127). With numeric times, a number is
  still seconds.
- Some error messages read differently; code that matches their text needs
  updating. The `ValueError` for an infeasible `optimal_segments` says
  *constraints* (0.5.0 said "limits") and names the time where it gets
  stuck, its period, and the caps and transitions in force (#56, #62).
  `models` naming an unknown state says which argument and which states
  are valid (#61). `max_counts`, `transitions` (keys and targets),
  `min_duration_s` and `max_duration_s` naming an unknown name say "names
  'bogus', which is not a state with a model or a subtype" (0.5.0: "names
  state 'bogus', which has no model"); a state without a model keeps
  0.5.0's text (#61, #63). Messages say "sample spacing" for
  `Timing.sample_period_s` (#56).
- With pruning and a nonlinear model, an infeasible call takes seconds
  where 0.5.0 took hundredths of a second: it fits models up to where every
  segmentation gets stuck (about 4 s against 0.02 s for the methods page's
  example) (#62).
- `n_fits` can be lower: the model of a state capped at 0 segments per
  period is never fitted (#62).
- `Segment` has a new fifth field, `subtype` (None without subtypes),
  which shows in its `repr` and in `dataclasses.asdict`, and makes
  `dataclasses.astuple` five items long, so `start, stop, state, forced =
  astuple(seg)` now raises; `OptimalSegmentation` has
  `subtypes`, and its `info` holds `"subtypes"` and `"events"` (#61, #65).
- `Report.provenance["parameter_reference"]` says "segment centre" for
  `poly`, so exported JSON reads differently (#56).
- On pandas 1.5, an empty `count_by_period` table with numeric periods has
  a float index, as on later pandas (#75). Past pandas' nanosecond range,
  clock times raise `OutOfBoundsDatetime` or `OutOfBoundsTimedelta` the
  same way on every supported pandas, and a period string that pandas
  cannot read still raises `ValueError`, now with a message that names it
  (#121).
- For contributors: the `test` extra needs `pytest>=7`, `dev` installs the
  `docs`, `typecheck` and `lint` extras (sphinx, mypy, pylint,
  pycodestyle), and `docs/requirements.txt` is gone; use
  `pip install -e ".[docs]"` (#73, #93, #99, #106). `rocksteady.report` no
  longer imports `State` as a side effect; import it from `rocksteady`
  (#106).
- Otherwise, an `optimal_segments` call with no `subtypes`, `events`,
  `initial` or `final` returns the segments, objective and counts that
  0.5.0 returned.

### Added

- Subtypes for best-fit segments (#55; #61, #63, #64, #65, #66, #117):
  segments of `optimal_segments` can take caller-named subtypes, every
  constraint can name them, and `classify_segments` gives the same
  subtypes to segments from elsewhere. The best-fit segments guide page
  explains them, with a flow-loop example and a sketch of a reactor's
  scheme (#67).
  - `rs.Subtype(state, ...)` names a refinement of one state, with
    optional conditions on the segment alone. `level=(lo, hi)`: its mean
    lies in `[lo, hi)`, held exactly (a mean at an end costs no more than
    any other), with `None` for an open end.
    `peak=(lo, hi)`: its maximum lies in `[lo, hi)`. `max_rise_s` with
    `rise_fraction` (default 0.95): it reaches
    `y0 + rise_fraction * (top - y0)` within `max_rise_s` of its first
    sample, `y0` being its first finite sample and `top` its maximum, so
    rise time works for a non-zero baseline. `events={mask: True or
    False}`: it contains, or does not contain, a flagged sample of that
    event mask in `[start, stop)`. A segment must meet all of its
    subtype's conditions; one with no finite sample meets no level, peak
    or rise condition. A subtype is fitted with its state's model.
  - `optimal_segments(..., subtypes={name: Subtype}, events={name:
    boolean mask})`. Once a state has subtypes, every segment of it takes
    one of them (ADR 0001); a subtype with no conditions is a catch-all.
    An event mask has one value per sample and no tolerance; widen it to
    accept an event just outside a segment.
  - Every constraint can name subtypes. `max_counts`: a state's cap
    counts all of its segments, and a state's and a subtype's caps both
    bind. `transitions`: a state's name stands for all of its subtypes,
    and the allowed pairs are the union over all entries, so the
    operating sequence (cold → heat-up → hot → cool-down → cold) tells
    apart transients with the same conditions. New `initial=` and
    `final=` restrict the record's first and last segments (default: any;
    a one-segment record must satisfy both). `min_duration_s` /
    `max_duration_s`: a subtype's and its state's bounds both bind.
    `penalty`: a subtype's replaces its state's, which it takes otherwise
    and with `"bic"`.
  - Subtypes of one state may overlap. Among segmentations of equal
    objective the optimiser takes the least sum of the subtypes'
    positions among their state's, so no segment could, on its own, take
    an earlier-declared subtype that accepts it at the same penalty without
    breaking a constraint; that sum can also decide an exact tie between
    states.
    `refine` keeps each segment's subtype while it moves boundaries, then
    types its final segments again by the same program. Pruning stays
    exact.
  - Results: `Segment.subtype` (None for a state without subtypes;
    `Segment.state` stays the state, so reports and statistics by state
    are unchanged), `OptimalSegmentation.subtypes`, a `counts` column per
    subtype, counts by subtype in `summary()`, `info["events"]`, and
    `penalty` listing every state's and then every subtype's. The
    infeasibility error mentions the subtypes' conditions among what no
    segmentation satisfies, and names `initial` and `final` when given.
  - `rs.classify_segments(t, y, segments, subtypes=..., events=...,
    transitions=..., initial=..., final=...)` runs the same program with
    the breakpoints and states fixed and no count caps, durations or
    penalties, so ties go as in the optimiser, and a transient with no
    conditions is typed from its neighbours. On the optimiser's own
    segments it returns the optimiser's subtypes when the optimiser's
    caps, durations and penalties name states only. When
    the segments cannot be typed, its `ValueError` names where.
  - Refused up front: a subtype of an unknown state or of a state with no
    model, a subtype named like a state, an unknown name in a constraint,
    a condition naming a mask that `events` does not include, a mask that
    is not boolean or not as long as `t`, a mask named twice in one
    subtype, a range that is not two numbers in order, a negative
    `max_rise_s`, a `rise_fraction` outside (0, 1] or without
    `max_rise_s`, and a subtype whose duration bounds, with its state's,
    leave no duration.
  - With no `subtypes`, `events`, `initial` or `final`, results are
    unchanged.
- `optimal_segments` names the argument and the valid states when `models`
  names an unknown state (#61).

### Changed

- `optimal_segments` refuses a state whose own `min_duration_s` exceeds
  its `max_duration_s` (`ValueError: state 'transient' can take no segment:
  ...`), with or without subtypes. It used to accept such bounds without
  subtypes and never use the state (#117).
- A `penalty` mapping for `optimal_segments` that names something other
  than a state with a model or a subtype is now rejected, like every other
  constraint; it used to be ignored (#63).
- When no segmentation satisfies the constraints, the `ValueError` from
  `optimal_segments` names the earliest candidate time after which none can
  continue, the period containing it (its start, as `count_by_period`
  indexes periods, or "the whole record"), and the caps and transitions in
  force, so the unusual day in a long batch run can be found (#62).
- `optimal_segments` no longer fits the model of a state capped at 0
  segments per period, which can never be used, so `n_fits` can be lower;
  the results are unchanged. With pruning, an infeasible call fits models
  up to where every segmentation gets stuck, which costs seconds where
  0.5.0 raised at once (#62).
- With times as a `DatetimeIndex`, a number as `per` (an int, a float, a
  bool or a numpy number) is refused with a `ValueError` that names the
  forms to use, a string (`"2h"`) or a Timedelta. pandas read the number as
  nanoseconds, so `per=7200` gave 7200 ns periods, though the docstring
  said seconds. A `per` without a unit, a string holding only a number
  (`"7200"`) or an `np.timedelta64` without one, is refused for the same
  reason, and so is a number as `period_origin` (it was nanoseconds after
  the epoch, though the docstring said seconds); give a timestamp. This
  applies to `count_by_period`, `optimal_segments` and
  `OptimalSegmentation.counts`; with numeric times a number is still
  seconds for both (#127).

### Fixed

- `count_by_period` and `OptimalSegmentation.counts` build their table as
  integers, so pandas 2.2 and 2.3 no longer warn about downcasting on
  `fillna`; the tables are unchanged. On pandas 1.5, a table with no
  segments and a `DatetimeIndex` no longer fails, and an empty one with
  numeric periods has a float index (it was object), as on later pandas (#75).
- On pandas 2.x with numpy 2.5 or later, a string `per` (`"1D"`, `"12h"`)
  and the clock times in reports no longer make numpy warn that a timedelta
  without a unit is deprecated, which a later numpy will make an error.
  Periods, counts and clock times are unchanged on pandas 1.5, 2.3 and 3.1,
  except past pandas' nanosecond range: on pandas 3, a clock time after
  2262-04-11 now raises `OutOfBoundsDatetime` (`OutOfBoundsTimedelta` 292
  years or more after the record's start), as on pandas 1.5 and 2.3; on
  pandas 1.5, one 292 years or more after the start raises
  `OutOfBoundsTimedelta` where it raised `OverflowError`. A string
  that pandas cannot read as a period still raises `ValueError`, now with
  a message that names it ("Could not convert 'bogus' to NumPy timedelta")
  (#121).

### Documentation

- `GLOSSARY.md` defines an *event mask*, and the methods page says what an
  infeasible call costs with a nonlinear model (#67).
- The docs and docstrings follow the vocabulary in `GLOSSARY.md`, now
  published as a glossary page with ADR 0001 (subtypes) and the
  contributor-agent notes (`AGENTS.md`, `docs/agents/`) (#56). Wording only;
  no API names change:
  - a contiguous run in one state is a *segment*; the "Intervals" guide
    page is now "Segments, fits and statistics by state";
  - the optimiser has *constraints* (counts per period, transitions,
    durations, penalties); a *limit* is a criterion's threshold;
  - overrides are domain knowledge that forces a label, not "rules";
  - the spacing of samples is the *sample spacing*; a *period* is the
    optimiser's counting span.
- Error messages say "sample spacing" for `Timing.sample_period_s`, and an
  infeasible `optimal_segments` reports that no segmentation satisfies the
  *constraints* (#56).
- `Report.provenance["parameter_reference"]` says "segment centre" for
  `poly` (was "interval centre"), so exported JSON reads differently (#56).
- `docs/agents/issue-tracker.md` gives the issue format, and what a child
  ticket adds: the sub-issue link, a row in its parent's table, `blocked_by`
  links (#87).
- `docs/agents/review.md`: probe boundaries and tie-breaks with exact
  arithmetic on quantised data; check that a PR is mergeable before
  waiting for CI, and test-merge it with the current base before merging.
  The issue format asks for boundaries and tie-breaks as checkable
  properties (#93).
- `docs/agents/review.md`: probe restatements. For each argument or rule a
  change alters, grep its name in the module docstring, `README.md`,
  `docs/source/` and the error messages, and check that each sentence is
  still true (#106).
- `docs/agents/review.md`: probe with mutants. Break each added line once,
  besides disabling each guard: drop each coercion, swap each reduction for
  its neighbour, shift each index or bound by one; some test must go red.
  Wait for CI only once `headRefOid` is the pushed SHA, as `mergeable` can
  still describe the previous head; read checks with `--json name,bucket`
  (#111).
- `docs/agents/coding-standards.md` holds the judgement calls a reviewer
  checks in every diff, and names the checks that decide the mechanical
  rules; `docs/agents/review.md` points at it. It starts with two rules from
  PR #104: a test pins the exact value a conversion produces, and a widened
  input brings its degenerate cases (#92).

### Tests and CI

- A `docs` extra (`pip install -e ".[docs]"`, included in `dev`) replaces
  `docs/requirements.txt` for CI and Read the Docs (#73).
- `tools/check.sh` runs CI's fast checks locally: the tests without `slow`,
  and the strict docs build (#73).
- `tests/test_vocabulary.py` fails on phrases `GLOSSARY.md` avoids that are
  always wrong (#73).
- Each avoided phrase in `tests/test_vocabulary.py` carries a near-miss,
  correct text the scan must not flag (#84).
- `tools/check.sh` prints the Python it runs, and stops early, naming the
  fix, when that Python is missing or lacks the dev extra (#84).
- `tools/check.sh <pytest args>` runs only that test selection, without
  the docs build, and needs only the test extra (#87).
- mypy checks `src/rocksteady` (configured in `pyproject.toml`; in the
  `typecheck` extra, included in `dev`) in a new CI job and in the full
  `tools/check.sh` run. The 62 errors it found are fixed with
  annotations, narrowing, renamed variables and equivalent rewrites
  (`np.max(x)` for `x.max()`, for example); no behaviour changes (#93).
- `pyproject.toml` configures pylint for editors that lint with it:
  120-character lines, and no notices for the docstring, size and naming
  conventions the code does not follow (#93).
- When its interpreter lacks a module, `tools/check.sh` names the
  distributions to install (`pip install mypy`) instead of
  `pip install -e ".[dev]"`, which, run from a worktree, would point the
  environment's editable install at the worktree (#93).
- The sdist ships every file under `tests/` (`MANIFEST.in` grafts the
  directory and excludes compiled files), so test data of a new file type
  needs no listing; CI's `build` job checks the sdist's `tests/` against
  `git ls-files tests` (#75).
- A `FutureWarning` fails the test that raises it (`filterwarnings` in
  `pyproject.toml`) (#75).
- A pandas `Pandas4Warning`, which subclasses `DeprecationWarning` and so
  escapes the `FutureWarning` filter, fails the test that raises it too,
  where pandas defines it (3.0 and later; `tests/conftest.py` adds the
  filter). The golden comparison in `tests/test_regression.py` casts its
  text columns to object before filling a missing entry with `""`, as
  pandas 3.1 asks of a column without text, which reads as float64 (#109).
- numpy's `DeprecationWarning` for a timedelta without a unit fails the
  test that raises it, as a `FutureWarning` does. A new CI job,
  `pandas2-numpy25` (Python 3.13, pandas 2.3, numpy 2.5), is where numpy
  raises it; the test jobs never do (#121).
- pytest imports the checkout's own `src/` (`pythonpath` in
  `pyproject.toml`; the `test` extra needs `pytest>=7`), even where the
  environment's editable install points at another checkout, and so do
  the processes tests start (`tests/conftest.py` puts the same
  `rocksteady` first on `PYTHONPATH`). To run an unpacked sdist's tests
  against an installed package, pass `-o pythonpath=`, as CI's `build`
  job does; a test fails when an sdist's tests import its own `src/` (#99).
- `tools/lint.sh` runs pylint on four messages only: unused imports,
  unused variables, self-assignment and lambda assignment, over `src`,
  `tests`, `tools` and `examples`. The full `tools/check.sh` run and a new
  `lint` CI job run it (a `lint` extra, included in `dev`). The 16 hits it
  found are fixed, one an unused import in `rocksteady.report` (#106).
- `tests/test_wording_of_tests.py` fails on a test comment or docstring that
  names a review or a pull request by number (`review 1 of PR #83`,
  `PR #46`, `pull request #102`); a test says what it pins down. The
  existing ones are reworded (#106).
- `tools/lint.sh` also runs pycodestyle on blank lines (E301, E302, E303,
  E305, E306): two around a top-level definition, one before a method or a
  nested definition, none in excess. pylint does not check these. Both
  linters always run, so one run reports every finding. `pycodestyle` joins
  the `lint` extra, the three hits it found are fixed, and CI's `lint` job
  also runs `tests/test_lint_sh.py` (#111).
- `tests/test_frozen_values.py`: every public frozen value (`Signal`,
  `Timing`, `Subtype`, `Segment`), with every optional field set, rebuilds
  equal and hashes alike through `dataclasses.replace`, its constructor
  given every field, and pickle. A public frozen dataclass without a case
  fails it (#111).
- `tools/mutate.py SPEC.py` runs a mutation probe (#101). A Python spec
  names the file, the pytest selection and the mutants (literal `old` →
  `new`, each `old` matching exactly once, or the spec is refused before
  any test runs). The tool runs the selection once per mutant and restores
  the file byte for byte after each, also on Ctrl-C. It reports each mutant
  red or survived, and exits non-zero when an unmarked mutant survives.
  A mutant whose tests hang is stopped after a timeout (`TIMEOUT`, or ten
  times the unmutated run, at least 60 s) and counts as red. The file's
  cached bytecode is deleted first, so a same-length mutant cannot run as
  the cached original, and a second run on the same file is refused, by
  whatever path it names the file (a symlink or a hard link). That lock is
  on the file itself, opened for writing (an exclusive flock over NFS needs
  it), so the tool leaves nothing in the temp directory; a file it cannot
  write or lock is refused as such (#124).
  `docs/agents/review.md` points the mutant probe at it.

## 0.5.0

Best-fit segments under limits (#45), the documentation site (#47, #49), the
asymptote criterion (#7), and data-driven timing (#51).

Upgrading from 0.4.0. Behaviour changes to check:
- **Breaking:** `Timing` requires `block_s` and `window_s`, and `Detector`
  requires a `timing` (#51). Code that relied on the old 30 s / 300 s
  defaults raises a clear error; `rs.suggest_timing` proposes values.
- A detector whose window has fewer blocks than a criterion's calibration
  needs issues a `CalibrationWarning` (#51).
- Criteria receive the times at which block means were measured. This
  differs from 0.4.0 only for blocks with tolerated missing samples (#7).
- `batch.run(with_results=True)` adds `detail_<criterion>_<key>` columns for
  criteria that declare diagnostics (#7).

### Added

- `rs.suggest_timing(steady, dt, transient=None, ...)` proposes `block_s`
  and `window_s` from the application's data (#51). It measures:
  - the noise correlation time of a steady stretch, for a block of a few
    correlation times;
  - optionally, a typical transient's time constant, which caps the block
    length.

  Missing samples keep their place on the time grid: correlations are
  measured within contiguous runs, never across a gap. The window is 40
  blocks unless `max_window_s` limits it, and never exceeds that limit. It
  returns a `TimingSuggestion` with the measurements and the reasoning
  (including conflicts), and `.timing(...)` builds a `Timing`. It sets
  nothing itself.
- `rocksteady.CalibrationWarning` and `Criterion.recommended_blocks`: a
  detector whose window has fewer blocks than a criterion's calibration needs
  warns. The thresholds are 20 for `DriftCriterion` and `AsymptoteCriterion`
  and 10 for `BoundCriterion` (#51).

- `rs.AsymptoteCriterion` (`"asymptote"` in specs): certifies that a
  first-order approach has reached its asymptote, i.e. that the remaining
  approach `d = A exp(-t_end / tau)` at the window end is within a limit
  (#7).
  - **The test** takes the worst case over every `tau` the data allow (a
    profile-likelihood confidence set on a `tau` grid up to the caller's
    `tau_max`), each `d(tau)` with an AR(1) uncertainty. A test that trusts
    a fitted `tau` passed falsely up to 15 % of the time in calibration
    when the window spanned about `tau`.
  - **Flat or unresolved windows** are bounded by about `tau_max × |slope|`,
    with no separate mode.
  - **Calibration:** at the limit, with `tau_max` = 2 tau, the false-pass
    rate is at most 2.5 % for 40 or more blocks and about 5 % at 20
    (nominal 2.5 %); `tools/coverage_mc.py --asymptote` reproduces it.
  - **Cost:** about 1 ms per evaluation (1.5 ms with 300-sample blocks).
- `CriterionResult.details` (optional numeric diagnostics) and
  `Criterion.detail_keys`. `batch.run(with_results=True)` adds
  `detail_<criterion>_<key>` columns, the same for an empty record, and
  rejects two diagnostics that would share a column name, before reading any
  input (#7).
- `Criterion.uses_block_masks`: a criterion that sets it receives
  `valid`, the (n_blocks, block_samples) validity of the samples behind
  each block mean (None when all blocks are complete).
  `AsymptoteCriterion` averages its exponential basis over exactly those
  samples, which is exact for any pattern of tolerated gaps (#7).
- `Criterion.bind_timing(timing)`: an optional hook the `Detector` calls once
  with its `Timing`. `AsymptoteCriterion` uses it to evaluate at the current
  sample, `(block_samples - 1) * sample_period_s / 2` after the last block
  centre (#7).
- `fit.golden_refine`: the golden-section refinement shared by the fit
  models and `AsymptoteCriterion`; fit results are unchanged (#7).
- `rs.optimal_segments`: best-fit segments under limits (#45).
  - **Objective:** breakpoints and per-segment states that minimise the total
    squared error of each segment's fit, the model chosen per state, plus a
    per-segment penalty (default `"bic"`).
  - **Limits:** at most N segments of a state per period (`per`,
    `max_counts`); a segment counts against every period it touches, and
    periods follow a `DatetimeIndex`'s wall clock. Also allowed
    `transitions` (default: any) and per-state `min_duration_s` /
    `max_duration_s`.
  - **Methods:** `subset` (among given candidates, e.g. the detector's
    boundaries), `refine` (local search around them) and `exact` (every
    sample, or a grid). All three share one dynamic program; `exact`
    matches brute force.
  - **Speed:** constant and linear costs come from running sums. Other
    models are fitted with `fit.fit_model`, with a bound on known feasible
    cost to prune.
  - **Output:** `OptimalSegmentation` with `segments` (for `fit_report`),
    RMS, SSE and per-period counts.
  - **Helpers:** `rs.compare_segments` (sample agreement and confusion
    against, e.g., the detector) and `optimal.count_by_period`.
  - `tools/benchmark.py optimal`: a week at 1 Hz.

### Changed

- **Breaking:** `Timing` requires `block_s` and `window_s`, and `Detector`
  requires a `timing`. The old placeholders (30 s blocks in a 300 s window,
  10 blocks) were in the range the docs call unreliable for the drift test.
  The error message points to `rs.suggest_timing` and the new
  "Choosing block and window lengths" guide section. `sample_period_s` keeps
  its default of 1 s, since a wrong one shows up at once as rejected or
  gapped timestamps (#51).
- Criteria receive the times at which the block means were measured. A
  block with tolerated missing samples is placed at the mean time of its
  valid samples rather than at its nominal centre; complete blocks are
  unchanged. This corrects the drift slope's timing on partial blocks, and
  keeps `AsymptoteCriterion` from extrapolating a partial block's mean
  (#7).

### Fixed

- `DeviationCriterion(relative=True)` on a window whose mean and
  `scale_floor` are both zero is undecided; it raised `ZeroDivisionError`
  (#7).

### Documentation

- An adapter guide and a methods page on the documentation site (#49).
  - **Writing an adapter:** the four-part pattern (configuration, a
    detector from a spec, streaming, batch), the signatures of the calls
    adapters make (rendered from the code), and the contracts and
    registration of custom criteria, disturbances, overrides, slope
    methods and fit models.
  - **Two runnable examples** in `docs/source/examples/`. The test suite
    runs them (`tests/test_docs_examples.py`), and the sdist now includes
    `docs/`.
  - **Methods:** the mathematics as implemented, with links to each
    function. It covers block means, the three-way equivalence test and the
    margin ratio, the deviation, drift (`ar1`, `nw`, with the calibration
    table) and band criteria, the integrated autocorrelation time and
    `N_eff`, disturbances and the state machine, fit models with variable
    projection and the AR(1) sandwich covariance, the comparison statistics,
    and constrained optimal segmentation by dynamic programming.
  - **The README's references** are now alphabetical and extended (Bellman;
    Golub and Pereyra; Jackson et al.; JCGM 100; Neumaier; Schuirmann;
    Schwarz; Sokal; Truong et al.; Wellek; White), still the single
    bibliography.
- A Read the Docs site, https://rocksteady.readthedocs.io (#47).
  - **Build:** Sphinx with the Read the Docs theme, configured by
    `.readthedocs.yaml`, `docs/requirements.txt` and `docs/source/conf.py`.
  - **Guide:** the pages include the README's sections, so the README stays
    the single source.
  - **API reference:** one page per public module, generated from the
    docstrings. The `Timing` and `Reason` docstrings and a few others were
    reformatted as valid reStructuredText.
  - **CI:** a `docs` job builds with warnings as errors.
  - **README:** links to the site; its example, changelog and licence links
    are now absolute.

## 0.4.0

Fixes from the 0.3.0 review (#14-#21), validation, verdict reasons and the
missing-sample policy, run-output time metadata, performance, provenance,
provider contracts, and invariant tests and CI (#22-#28).

Upgrading from 0.3.0. Behaviour changes to check:
- A record sampled faster than `sample_period_s` (a step under half a period)
  now raises instead of being counted as full periods (#22).
- Tolerated NaN rows no longer split a steady interval; segmentation bridges
  them (#24).
- `batch.run` has new columns: `reason`, `valid` and `window_start_s`
  (#22, #24).
- Configurations, and criterion results, that were silently accepted may now
  be rejected or undecided (#23). So may duplicate signal or criterion names
  (#14).

### Fixed

- Duplicate signal or criterion names are rejected when a `Detector` is
  built. With duplicate criterion names, a later passing result used to
  overwrite an earlier failing one, so acceptance depended on criterion order.
  Every criterion's outcome is now counted independently. `batch.run` and
  `batch.signal_values` reject DataFrames with duplicate column names (#14).
- Drift slopes use the effective block duration (`block_s` rounded to whole
  samples) for the block times. With `block_s` not a whole number of
  samples, the slope was scaled by `block_s / effective_block_s`, and a drift
  above the limit could be certified. `block_s` shorter than one sample is
  rejected. `Timing` exposes `effective_block_s`, `evaluated_samples`,
  `evaluated_window_s` and `effective`. `segments_from` backfills over the
  evaluated span (#15).
- `signals.spread` is NaN when any channel is not finite. Python's `max` and
  `min` handled NaN by position, so a missing channel could be ignored and a
  record certified on partial data, depending on channel order (#16).
- `segments_from` backfills by time when the run output has `t_s`, so a
  steady segment covers exactly its certifying window even when tolerated
  timestamp gaps left samples out of the record. Counting stored rows
  could reach back past the window into rejected data. `segments` gains
  `t=` and `backfill_s=` (#17).
- `FloorLatch`: a disturbance beginning releases the latch even on the
  sample where the signal crosses the floor. Previously the crossing
  latched first, and the label was forced steady straight after the
  disturbance, skipping the settling time (#18).
- `EventLog` flags an instantaneous event at the first sample's time, and an
  event already under way at the first sample. The first sample used to
  expire such events before checking them. Events that ended before the
  record began are still not replayed (#19).
- `batch.fit_report` uses the `t_s` saved in a `batch.run` output passed as
  `labels`. It used to re-infer times from the index, so fits and interval
  times could differ from the run that produced the labels. It now rejects
  labels whose length or index do not match `df`, and an explicit `t` that
  conflicts with saved `t_s` (#20).
- `batch.run` builds its output with an explicit column schema. An empty
  record used to return only `t_s`, which broke `segments_from` and
  `batch.fit_report`. With `with_results=True` there is one
  `ratio_<criterion>` column per criterion. `stats_by_segment`, and the
  interval tables of `fit_report` and `compare_report`, keep their columns
  when there are no segments (#21).

### Changed

- Configurations are validated when they are built, whether by constructor
  or by plain-data spec (the same checks run either way); errors name the
  component and option (#23):
  - finite timing values;
  - non-empty names, and signal references in disturbances and overrides;
  - finite, ordered bounds and positive limits;
  - positive-integer averaging lengths;
  - non-negative event durations;
  - `FloorLatch` floor > 0 and release factor >= 1.

  Some configurations accepted before are now rejected.
- A criterion result with a negative or non-finite uncertainty or coverage
  factor, or a non-positive limit, is undecided. It used to pass.
  `CriterionResult.invalid_reason` says why (#23).
- Fit search bounds (`tau_min`/`tau_max`, `T_min`/`T_max`) must be finite,
  positive and ordered. `validate_models` checks option names and values
  before any data is processed, using `fit.check_model_options` and each
  provider's `validate_options` (#23).
- `states.check_segments` rejects segments outside the record or overlapping
  each other, and allows partial coverage. `piecewise_fit` and the
  statistics use it (#23).
- The missing-sample hold policy is specified: a tolerated missing sample
  is `indeterminate` (reason `missing` or `unreadable`) whatever the
  undecided options, and the hold clock pauses over it, as over omitted
  timestamps. `segments`/`segments_from` bridge such samples inside a
  steady run (`segments(..., bridge=)`, from the `reason` column), so NaN
  rows and omitted timestamps give the same steady intervals. A steady run
  is no longer split by tolerated NaN rows (#24).
- Sampling contract: `update` rejects a step shorter than half a sample
  period (a record sampled faster than `sample_period_s`), which was
  previously counted as a full period. `Timing.grid_tolerance` (default
  0.5) can be lowered to also reject steps off the sampling grid (#22).

### Added

- Verdict reasons: `Verdict.reason` (`rs.Reason`) says why a sample has its
  label (certified, forced, disturbance, settling time, failed, undecided,
  invalid result, low coverage, insufficient history, missing, unreadable,
  gap reset). `batch.run` returns it as a `reason` column (#24).
- Forced-versus-certified provenance downstream: `Segment.forced` is True
  when an override forced a label in the segment, and the interval tables
  of `fit_report`, `compare_report` and `stats_by_segment` carry a `forced`
  column (#24).
- `batch.run` adds `valid` (the sample was readable and finite) and
  `window_start_s` (start of the window examined on each row: a passing
  row's certifying window), from `Verdict.valid` and
  `Verdict.window_start_s`. Output rows map one-to-one to input rows, with
  the same index (#22).
- `error_stats`, `signal_stats`, `stats_by_state` and `stats_by_segment`
  take sample times `t=`, and `fit_report`/`compare_report` pass them.
  Autocorrelation is no longer estimated across omitted timestamps, where
  adjacent stored rows are not adjacent observations
  (`metrics.split_at_time_gaps`) (#22).
- `tools/benchmark.py`: scaling of `slope_ar1`, `Detector.update`
  (blocks, channels, window copy), fragmented `acf_tau` and `EventLog` (#25).

- Provenance: `Report.provenance` records the rocksteady version, time origin
  and sample period, normalized model specs (`fit.normalize_model`) and
  parameter order per signal and state, uncertainty methods and NRMSE
  normalization. `batch.fit_report` adds the detector's effective timing,
  validity policy and components (`batch.detector_provenance`) and the
  segmentation settings. The tables carry it in `.attrs["rocksteady"]`, and
  `Report.to_dict()`/`to_json()` export it with the tables and fits (#26).
- Stable evaluation: `FitResult.t_ref` (when `params` are stated),
  `FitResult.evaluation` (a stable, JSON-ready form: for `exp` growth the
  amplitude at the interval end, which cannot underflow), `FitResult.predict(t)`,
  `FitResult.to_dict()` and `fit.evaluate(model, evaluation, t)`. Interval
  tables gain `t_ref_s` (#26).
- Fits flag `time_gaps` when the valid samples are not consecutive. This
  makes the AR(1) assumption visible: consecutive valid samples are one
  sample apart. `uncertainty="ar1_time"` (opt-in) models the actual sample
  positions; `_ar1.ar1_apply(..., steps=)` and `_ar1.gap_steps` support it (#26).

- Provider protocols `registry.SlopeMethod`, `FitModel` and `SignalBuilder`.
  Slope methods and fit models must accept `(t, y)` positionally, which is
  checked when they are registered. `registry.check_options` binds options to
  a provider's signature and calls its optional `validate_options`. Fit
  models use it (`fit.check_model_options`), and so does `DriftCriterion`
  for `method_options`: a misspelled or out-of-range slope option fails
  when the detector is built, naming the criterion, method and option. The
  built-in `ar1` and `nw` methods validate their options (#27).

### Tests and CI

- `tests/test_invariants.py` adds cross-cutting invariants. The focused
  regressions stay with their fixes (#14-#21). The invariants cover:
  - criterion renaming and reordering;
  - derived-signal missingness under channel permutation;
  - units, which scale slopes and levels but not time constants or labels;
  - omitted timestamps vs missing rows;
  - backfill confined to the certifying window and never across a
    disturbance or reset;
  - empty vs non-empty schemas.

  The deterministic snapshots and the Monte Carlo calibration are kept (#28).
- CI adds a `min-deps` job: Python 3.10 with numpy 1.22 and pandas 1.5, the
  minimums in `pyproject.toml`. The `build` job runs the extracted sdist's
  tests against the installed wheel, outside the source tree, with no
  editable install or `PYTHONPATH` (#28).

### Documentation

- Dependencies: pandas stays a required dependency. The streaming detector
  needs numpy only and does not import pandas, which is tested. `batch`,
  `metrics` and `report` use pandas (the docs said only `batch`). Making
  pandas an optional extra was considered and deferred; it would break
  `pip install rocksteady` for every batch user (#27).
- Stateful components (disturbances, overrides) belong to one detector.
  `build_detector(spec)` builds fresh ones on every call, and rocksteady
  never copies components (#27).
- The `factory` example uses `rs.factory.signal(...)`; `rs.signal` was never
  exported (#27).

### Performance

- `stats.slope_ar1` no longer forms dense n x n lag and correlation
  matrices, and the unbounded process-wide lag-matrix cache is gone. It
  uses the O(n) AR(1) primitive `ar1_apply`, moved with a new `ar1_quad` to
  the dependency-free module `rocksteady._ar1` (`rocksteady.fit.ar1_apply`
  still works). 10,000 blocks: 624 ms to 1.8 ms per call; 90 blocks: 74 to
  33 us. Uncertainties agree with the dense algorithm to 1e-11 (relative);
  slopes and coverage factors are identical (#25).
- `ar1_apply` runs its recursions on Python floats: same results bit for
  bit, several times faster (fit covariances of long intervals) (#25).
- `stats.acf_tau` accumulates only the lags each piece has. One day-long
  piece plus 10,000 short ones: 461 ms to 52 ms, identical results (#25).

## 0.3.0

Interval fits and statistics by state (milestone v0.3.0, #1-#6).

### Added

- `rocksteady.states`: `State` (steady, transient, indeterminate),
  `Segment`, `segments(labels, backfill_samples=, min_samples=)` and
  `segments_from(detector, labels)`, which split a labelled record into
  intervals by state. Steady segments are the accepted intervals,
  optionally backfilled over their certifying window (#1).
- `batch.signal_values(detector, df)`: the detector's signal values for
  every row (#1).
- `rocksteady.fit`: fit models for intervals, registered in
  `registry.fit_models` (#2).
  - The `"poly"` model fits a polynomial of any order on scaled time.
    Its parameters are the derivatives at the interval centre: `level`,
    `slope`, `curvature`, ...
  - Parameter covariances are corrected for autocorrelation with an
    AR(1) sandwich, computed in O(n).
  - `piecewise_fit` fits each segment with the model for its state; the
    model spec is per signal and optionally per state.
- Exponential fit models, fitted by variable projection with numpy only (#3):
  - `"first_order"` (`y_inf + (y0 - y_inf) exp(-t/tau)`; option `y0=0`
    gives `A(1 - exp(-lambda t))`);
  - `"exp"` (`c + A exp(t/T)`, with T a reactor period).

  Time constants come with uncertainties corrected for autocorrelation,
  and the flags `tau_unidentifiable` and `tau_at_bound`.
- `rocksteady.metrics`, statistics with uncertainties corrected for
  autocorrelation (#4):
  - `signal_stats` (per interval, about its fit: mean, std, `tau_int`,
    `N_eff`, `u_mean`);
  - `error_stats` (`a - b`: n, time, bias, std, MAE, RMSE, max|e|, NRMSE,
    r, `tau_int`, `N_eff`, `u_bias`);
  - `stats_by_state` and `stats_by_segment`.
- `stats.acf_tau`: integrated autocorrelation time pooled over pieces,
  never across their boundaries; FFT-based for long pieces (#4).
  `pair_weighted=True` weights each lag by its share of within-piece pairs.
  This gives the time constant for the uncertainty of a mean pooled over
  separate pieces, and the metrics use it for `N_eff`.
- `rocksteady.report` (#5):
  - `fit_report` (each signal against its piecewise fit, by state and by
    interval, with fitted parameters);
  - `compare_report` (`a` against `b`, by state and by interval);
  - `Report`, with `by_state` and `by_interval` DataFrames, `fits`, and
    plain-text tables.
- `batch.fit_report(detector, df, models)`: run, segment and report in one
  call (#5).
- Examples print fit and comparison reports; README section "Intervals,
  fits and statistics by state" (#6).

### Notes

- `segments_from` takes the `batch.run` output and backfills exactly the
  certifying window (`window_samples - 1` samples). Override-forced
  steady runs are not backfilled, and backfill never crosses a
  disturbance.
- Fit parameter covariances do not depend on parameter units. Parameters
  the data cannot determine get infinite variance and the flag
  `rank_deficient`.

### Changed

- `stats.tau_int` delegates to `stats.acf_tau`. Results are unchanged (to
  rounding), and long series are much faster.
- `batch.intervals` and `batch.accepted_intervals` accept any sequence of
  labels (strings or `Label`), not only a pandas Series, and return plain
  `int` indices.

## 0.2.0

### Packaging

- BSD 3-Clause license; `src/` layout; `py.typed`; version single-sourced from
  `rocksteady.__version__`; Python 3.10 or later.
- The application adapters that 0.1 shipped alongside the library are
  removed from the repository; they now live with the projects that use
  them.

### Breaking changes

- `Test` is renamed `Outcome`, and `CriterionResult.test` is renamed
  `CriterionResult.outcome`. The old name made pytest try to collect the
  enum as a test class in any test module that imported it.
- `Detector.update` raises `ValueError` if `t` does not increase.
- A step in `t` of more than 1.5 sample periods is now treated as a gap.
  With the default `Timing.max_gap_s = 0` it resets the detector, as a
  non-finite sample already did. Previously timestamps were ignored.
- `DriftCriterion` now defaults to the calibrated `"ar1"` slope
  uncertainty with a method-supplied coverage factor (`k=None`). The 0.1
  behaviour is `DriftCriterion(..., method="nw", k=2.0)`. Its arguments
  after `limit_per_s` are keyword-only, and `max_lag_frac` moved to
  `method_options={"max_lag_frac": ...}`.
  Why: in Monte Carlo checks, the 0.1 Newey-West interval falsely
  certified a drift limit 10.6 % of the time at 40 blocks with AR(1)
  phi = 0.5 (nominal 2.3 %), and 17.7 % at phi = 0.8. `"ar1"` stays at
  or under 4.8 % from 40 blocks up. It is more conservative on strongly
  autocorrelated windows.
- `rocksteady.core.linear_residuals` is removed (use
  `rocksteady.stats.linear_fit(t, y)[2]`), so the core depends on numpy
  only.

### Label changes

- At the start of a record (no disturbance since `reset`), the settling
  wait `settle_s` after the window first fills is labelled
  `indeterminate` instead of `settling`, because nothing was disturbed.
  The wait itself is unchanged. Golden snapshot `drift`: samples 299-358.

### Added

- Provider registries (`rocksteady.registry`) and factories
  (`rs.criterion`, `rs.disturbance`, `rs.override`, `rs.build_detector`).
  Every built-in component is registered by name, and user components can
  be registered the same way. `rs.build_detector(spec)` assembles a
  detector from a plain-data (JSON-compatible) spec whose entries may also
  be built objects.
- Slope-uncertainty methods are pluggable (`registry.slope_methods`):
  `"ar1"` (AR(1) error model, bias-corrected phi, Student-t factor on the
  effective degrees of freedom) and `"nw"` (0.1). `tools/coverage_mc.py`
  calibrates every registered method.
- `stats.t_quantile`: exact Student-t quantiles (integer degrees of
  freedom), without scipy.
- `stats.mean_with_uncertainty(..., u_type_b=...)` returns `u_combined`,
  the Type A and Type B parts combined in quadrature.
- The streaming detector no longer needs pandas at import time; only
  `batch.run` uses it.
- `rocksteady.signals`: `mean`, `spread`, `difference` source builders.
- `FloorLatch` override: below a floor, after a downward crossing, the
  label is forced (steady by default) until the signal recovers.
- `Timing.max_gap_s` and `Timing.min_block_coverage`: tolerate short runs
  of missing data, using NaN-aware block means.
- `Timing.undecided_counts_toward_hold` (default True, the previous
  behaviour).
- `Criterion.min_blocks`; the detector rejects windows too short for its
  criteria.
- `batch.run` uses a `DatetimeIndex` for sample times when `t` is not given.

### Documentation

- `stats.tau_int` and `mean_with_uncertainty` document their estimator
  and why it differs from Zhang (2006).
- `DeviationCriterion` documents that its interval is a calibrated
  heuristic, not a confidence interval.

### Fixed

- `CriterionResult.ratio` is infinite when the statistic or uncertainty is
  not finite, so `Verdict.eta` and `Verdict.limiting` no longer depend on
  the order of the criteria.
