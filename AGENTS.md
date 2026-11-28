# Research workflow

- Keep symbolic calculations exact where possible. State coordinate charts, tensor index order, signs, units, parameter assumptions, and excluded singularities.
- Prefer small computations with independent analytical or numerical checks. Compare numerical trajectories on a common grid and report the norm, tolerances, sampling, and interval.
- Keep experiment entry points deterministic and runnable from the repository root. Pin dependencies in `requirements.txt` and document any interpreter changes.
- Run `python -m pytest -q` and `python -m experiments.benchmarks --kerr` before proposing changes to the baseline. Add a targeted regression test for changed scientific behavior.
- Append dated entries to `RESEARCH_LOG.md` with the hypothesis, command, result, and any failed or inconclusive checks. Distinguish analytic identities, exact point evaluations, and numerical evidence.
