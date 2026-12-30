# Contributing to `marine-extremes`

Thank you for contributing to `marine-extremes`! This guide covers local setup, code style, testing, and pull request expectations.

## Local Development Setup

Requirements:
- Python 3.11+
- Rust toolchain (`rustup` with `rustfmt` and `clippy`)
- `maturin>=1.7`

Install in editable release mode with all optional I/O, MCP, and dev extras:

```bash
maturin develop --locked --release --extras io,mcp,dev
```

## Code Style & Linting

Run all Rust and Python quality gates locally before opening a pull request:

```bash
# Rust formatting, lints, and unit tests
cargo fmt --check
cargo clippy --locked --lib -- -D warnings
cargo test --locked --lib

# Python lints (configured in pyproject.toml)
ruff check python tests examples benchmarks
```

Optional pre-commit hooks are provided in `.pre-commit-config.yaml`:

```bash
pre-commit install
pre-commit run --all-files
```

## Running Tests & Smoke Checks

```bash
# Quick checks across local domains
python -m pytest -q -m l1

# Full Python suite with reasons for skipped external data checks
python -m pytest -q -rs

# Standalone quickstart smoke test
python examples/quickstart.py
```

## Pull Request Guidelines

1. Fork the repository and create a focused branch from `main`.
2. Keep public APIs (`mx.detect`, `mx.compute_climatology`, `mx.open_spool`, `mx.build_mask`, `mx.open`, `marine-extremes-run`, `marine-extremes-mcp`) backward compatible unless explicitly discussed in an issue.
3. Add or update domain tests under `tests/` (for example, `tests/detection/`, `tests/baselines/`, or `tests/output/`) covering bug fixes and edge cases.
4. Keep numerical parity with existing compatibility presets (`m_mhw`, `oliver`, `heatwaveR`, `standard`).
5. Update documentation (`README.md`, `README.zh-CN.md`, `docs/reference*.md`) when adding or changing user-facing options.
