# AGENTS.md

- Python, managed with `uv`. Lint: `ruff check` with `select = ["ALL"]`. Types: `ty check`. Tests: `pytest`.
- Minimal code, few comments, no speculative abstractions. Readability first.
- No SPI-derived columns or `adj_score` as inputs. Scores and xG enter only through earlier dates; same-date matches never see each other.
- The clean test set (`probtie != 0`) is the headline. Select on validation, evaluate the test set once.
