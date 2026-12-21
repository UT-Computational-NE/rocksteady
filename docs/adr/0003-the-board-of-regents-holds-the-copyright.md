# The Board of Regents holds the copyright, under BSD-3-Clause

rocksteady is licensed BSD-3-Clause, `Copyright (c) 2026, Board of Regents, The University of Texas System`. The code is UT intellectual property, and UT policy requires its license to name the Board of Regents as copyright holder, so the holder is neither "UT Computational NE", the group, nor the author. UT prefers BSD-3-Clause for permissive releases; Apache-2.0 would need Discovery to Impact's specific permission.

rocksteady was never released under MIT. An MIT license, `Copyright (c) 2026 Nicholas Luciano`, was added on the repository's first day (1854a60, 12:22) and replaced by BSD-3-Clause 33 minutes later (a4488c2), about an hour after the first commit, which had no license. a4488c2 is the commit that v0.2.0 tags, so no tag or release carries MIT.

Tags v0.2.0 to v0.5.1 name "UT Computational NE" and keep it: tags are immutable and already public. The corrected line ships from 0.6.0. `tests/test_package_metadata.py` checks it in what `pip install` delivers.
