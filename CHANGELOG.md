# Changelog

All notable changes to Lethe are documented here. The format is based
on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1] - 2026-07-29

### Added

- **Real embedding integration** via `lethe.integrations.sentence_transformers_embedder.SentenceTransformersEmbedder`
  (issue #2). Drop-in replacement for `HashFakeEmbedder` that uses
  any sentence-transformers model. Install with `pip install
  "lethe-agent[sentence-transformers]"`. The benchmark stays on
  `HashFakeEmbedder` for determinism.
- **Eviction hooks** on `MemoryStore` (issue #5).
  `MemoryStore.add_eviction_hook(callable)` registers a callback that
  fires once per deletion (cold-expiry or merge-loser) with the
  `ForgetLogEntry`. Hooks fire *after* the append-only ForgetLog
  entry is written, so a hook that reads `store.forget_log()` sees
  the new entry.
- **Smarter stability reporting** in `benchmark/metrics.py`
  (issue #4). `StabilityReport` now includes `median`, `min_value`,
  and `max_value` alongside the existing `mean`, `std_dev`, and CV.
  The "stable" flag also accepts a small-absolute-range fallback for
  metrics that are near a floor (e.g., TTL recall near 0.20) where
  even a real signal looks like a huge CV.
- **Default seed count** bumped from 3 to 5 in the benchmark. The
  30-day × 3-seed run had CV > 20% on some sub-scenario TTL metrics;
  5 seeds keeps the aggregate workload comfortably below that bar.

### Changed

- **Default benchmark horizon** updated to expose the policy
  recommendations against longer sessions. The benchmark script's
  defaults now match the headline numbers in `benchmark/RESULTS.md`.
- **License metadata** corrected in `pyproject.toml`.

### Fixed

- **Latent embedder regression** from the broken `sentence-transformers`
  install during the 0.1.0 release: the optional extra now imports
  cleanly and the `Embedder` Protocol accepts `SentenceTransformersEmbedder`
  without forcing a dependency on the heavyweight package.
- **`Latency` column** in the benchmark comparison table now reports
  mean retrieval latency per `recall(query, k=5)` call rather than the
  accumulated latency, which used to be reported as a per-day total
  and was confusable with the stored metric semantics.

### Removed

- Nothing.

### Notes

- This is the first release published to PyPI. Users coming from
  0.1.0 will see a database schema change (the `cold_since` column
  was added). The migration path is planned for 0.2.0; until then,
  databases created by 0.1.0 will need to be recreated or patched
  with `ALTER TABLE memory_items ADD COLUMN cold_since REAL NULL`.

## [0.1.0] - 2026-07-15

### Added

- Initial release of Lethe. A selective-memory library for AI agents
  with importance scoring, time decay, retrieval reinforcement, and
  an append-only Forget Log.
- `MemoryStore` as the public entry point.
- `DecayConfig` as the single source of truth for tunable behavior.
- Two `StorageBackend` implementations: `InMemoryBackend` (default)
  and `SQLiteBackend` (durable across restarts).
- `HashFakeEmbedder` (dependency-free, deterministic) as the default
  `Embedder`. Pluggable via the `Embedder` Protocol.
- Pluggable retention policies: `FIFOPolicy`, `LRUPolicy`,
  `LFUPolicy`, `TTLPolicy`, `LIFOPolicy`, and the default
  `ScoreDecayPolicy` ("Lethe").
- `PinnedOverlay` wrapper to protect items from any base policy.
- LangGraph adapter in `lethe.integrations.langgraph_adapter`.
- Multi-policy benchmark (`benchmark/run_benchmark.py`) with 4
  workloads and a stability report.
- Long-running agent demo (`examples/long_running_agent_demo.py`).
- Comprehensive test suite covering capture, scoring, decay math,
  retrieval reinforcement, consolidation (promotion, demotion,
  dedup), the Forget Log's zero-gaps invariant, parity between
  in-memory and SQLite backends, and the LangGraph adapter.

[0.1.1]: https://github.com/Fqih/Lethe/releases/tag/v0.1.1
[0.1.0]: https://github.com/Fqih/Lethe/releases/tag/v0.1.0
