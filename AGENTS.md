# AGENTS.md

- Python, managed with `uv`. Lint: `ruff check` with `select = ["ALL"]`. Types: `ty check`. Tests: `pytest`.
- Minimal code, few comments, no speculative abstractions. Readability first.
- Pre-match columns only as features. Post-match columns are leakage; see `spi_bench/data.py` and the guard test.
- Every model arm reports through `spi_bench.metrics` and writes JSON to `results/`.
- Decision API calls are cached under `results/cache/`; never re-pay for a cached match.
