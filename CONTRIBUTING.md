# Contributing

Thanks for your interest in `mdfs`!

## Setup

```bash
make venv          # creates .venv (Python 3.12) with mdfs, the dev tools and CUDA JAX
.venv/bin/pre-commit install -t pre-commit -t pre-push   # install the git hooks
.venv/bin/python -c "import jax; print(jax.devices())"   # check GPU
```

## Development workflow

1. Branch off `main`.
1. Write tests first (the suite mirrors `src/mdfs/`; physics changes must keep
   `tests/test_params_vs_openmm.py` green).
1. Implement, keeping energy functions pure and units in the OpenMM convention
   (nm / ps / amu / kJ/mol / e -- see `src/mdfs/constants.py`).
1. Run the local gate before committing:
   ```bash
   make format lint mypy bandit test
   ```
   Slow / end-to-end tests: `make slow-test`. Tests run on CPU by default; use
   `JAX_PLATFORMS=cuda make test` to run them on the GPU.
1. Use conventional-commit messages (`feat:`, `fix:`, `refactor:`, `test:`,
   `docs:`, `chore:`). Never bypass hooks with `--no-verify`.
1. Open a PR once CI is green.

## Conventions

See [AGENTS.md](AGENTS.md) for the full list (absolute imports, `pathlib`,
`logging` over `print`, Google docstrings, type hints, immutable aggregates,
parameters sourced from OpenMM's resolved `System`).
