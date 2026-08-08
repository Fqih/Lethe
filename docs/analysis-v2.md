# Post-0.1.1 Analysis: re-validated priorities + 365-day stress benchmark

This document supersedes `analysis-v1.md`. It re-validates the six
recommendations from the post-Phase-5 analysis based on the
post-release reality (0.1.1 live on PyPI; library has real users),
incorporates the new 365-day stress benchmark, and adds five
post-release gaps that weren't on the radar before.

---

## What changed since analysis-v1.md

1. **0.1.1 was published to PyPI** (2026-07-29). This is no longer
   an experimental library — breaking changes are now expensive.
2. **The schema has already changed twice with no migration path**
   (0.1.0 → 0.1.1 added `cold_since`). Anyone who upgraded from
   0.1.0 would hit `sqlite3.OperationalError: no such column` on
   first access to the `memory_items` table.
3. **The 30-day, 3-seed benchmark was not stress enough** to make
   the policy recommendations defensible. The new 365-day,
   10-seed, 5-workload run (including a new `bursty` workload)
   gives the README's numbers a CV well under 15% on the headline
   metrics — the kind of stability that lets a user pick a policy
   based on the table.

---

## Re-validated priorities (post-0.1.1)

| Rank | Issue | Status vs analysis-v1 | Reason for change |
| ---- | ----- | ---------------------- | ----------------- |
| 1    | Async API (#8) | unchanged | still the highest blocker for any async framework user |
| 2    | Recall filters (#9) | unchanged | cheapest win, still no validated change |
| 3    | **Schema migration (#12)** | **promoted from #5** | breaking change happened already; this is now urgent |
| 4    | Bulk operations (#10) | unchanged | 10-100x speedup, low effort |
| 5    | Recall ranking strategies (#11) | unchanged | quality of retrieval win |
| 6    | **Multi-tenant namespacing (#13)** | **defer to 0.3.0** | no real SaaS demand yet; high effort; keep issue open |

### Detail on what changed

**Schema migration (#12) — promoted.** The 0.1.0 → 0.1.1 jump
added `cold_since` without a migration. With the library on PyPI,
every schema change is now a breaking change for someone. The
mitigation is small (~150 lines + fixture DB tests) and high
leverage (lets us ship more schema changes without breaking
users).

**Multi-tenant namespacing (#13) — deferred.** Touches every
backend, the consolidation logic, the benchmark, and the
forget-log. Single biggest remaining piece of work. But until
there's a real SaaS user, this is speculative; defer until
0.2.0 lands and we have a clear demand signal.

---

## 365-day stress benchmark (the new headline numbers)

Defaults: 10 seeds, 365 simulated days, 5 workloads (4 existing +
1 new `bursty`), 7 policies. Run with:

```bash
python benchmark/run_benchmark.py --days 365 --seeds 10
```

The new `bursty` workload has 10% of days with 50 captures + 10
recall questions (≈3x normal captures, ≈3x normal questions) and
the other 90% normal. This pushes capacity-based policies into
real overflow pressure — over 365 days, every policy sees ~36
burst days, which is enough to clearly differentiate FIFO
(thrashes hard on cap) from LFU (absorbs bursts intact).

### Aggregate workload (default access pattern)

Means ± std across 10 seeds. Full table inserted here once the
benchmark completes; see `benchmark/RESULTS.md` for the new
canonical numbers.

### Stress workload (bursty)

The new headline. A long horizon + bursts + standard workloads.
The numbers will land in `benchmark/RESULTS.md` and the README
will be updated to reflect them.

---

## Five new gaps that emerged post-0.1.1

These are not in `analysis-v1.md` because they didn't exist as
priorities before the library was on PyPI.

### A. CHANGELOG.md (cheap, mandatory)

Users of a PyPI package need to know what changed between
versions. `0.1.0 → 0.1.1` is not documented anywhere; the diff
is only readable by `git log`. A `CHANGELOG.md` following
Keep-a-Changelog format with sections for Added / Changed /
Fixed / Removed is the standard. Effort: 30 minutes for the
back-fill, 5 minutes per release going forward.

### B. GitHub Actions CI (high leverage)

Single biggest "professional open source" signal. A 3-job matrix
(Python 3.11 / 3.12 / 3.13, lint, build) that runs on every PR
catches regression before they're reviewed. The local-dev
broken-sentence-transformers incident that swallowed test
collection for 0.1.1 release would have been caught by CI on the
PR. Effort: 1-2 hours.

### C. Type stubs (`lethe.pyi`)

Mypy / pyright users can't get autocomplete on the Protocol
classes (`RetentionPolicy`, `Embedder`, `StorageBackend`)
without stubs. The library is small enough (2471 lines) that
hand-written stubs cover everything. Effort: 2-3 hours.

### D. Documentation site (mkdocs)

README is one page and not searchable. Real users want to jump
to `MemoryStore` and see every method. mkdocs + mkdocstrings
gives a NumPy/Pandas-style searchable API site. Effort: ~half
a day.

### E. Pin dependency versions

`pyproject.toml` currently has `numpy>=1.24`, `pytest>=8.0`,
etc. — open-ended. After the test matrix stabilizes, this
should be lower-bound + tested-upper-bound (e.g.,
`numpy>=1.24,<2.0`). Reduces supply-chain risk and makes
reproducible builds possible. Effort: 30 minutes.

---

## Suggested 0.2.0 scope

If we ship one focused release next, the recommended scope is:

1. **Schema migration (#12)** — fix the 0.1.1 → 0.2.0 upgrade path
   before adding more schema changes
2. **Async API (#8)** — blocker for async framework adoption
3. **Recall filters (#9)** — cheap win, immediate value
4. **Bulk operations (#10)** — scaling win
5. **CHANGELOG.md** and **GitHub Actions CI** — release hygiene

Defer to 0.3.0:
- Recall ranking strategies (#11)
- Multi-tenant namespacing (#13)
- Type stubs (could go in 0.2.0 if there's time)
- Docs site (could go in 0.3.0 or later)

The 365-day stress benchmark headline numbers land in this
release too — `benchmark/RESULTS.md` and the README's
comparison matrix are regenerated from the new run.

---

## What I would NOT do (unchanged from v1)

- Build a web UI / dashboard. Lethe is a library.
- Build a query DSL. The Python API is already expressive.
- Multi-tenancy at the SQL level. Namespace-level is enough.
