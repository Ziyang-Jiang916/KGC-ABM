# Contributing to KGC-ABM

Contributions are welcome through GitHub issues and pull requests. The project
maintainers retain write and merge control over the official repository.

## Workflow

1. Fork the repository and create a focused branch from `main`.
2. Keep changes limited to one clear purpose.
3. Do not commit `.env`, credentials, generated `outputs/`, raw data archives,
   server logs, or local paths.
4. Add or update tests for behavioral changes.
5. Run the relevant tests before opening a pull request.
6. Explain the change, its motivation, and the verification performed.

## Development Checks

Install the project in editable mode with test dependencies:

```bash
python -m pip install -e ".[test]"
```

Run the Python test suite:

```bash
pytest -q
```

Viewer changes must also pass its JavaScript checks:

```bash
node viewer/tests/playback_core.test.mjs
```

## Licensing

By submitting a contribution for inclusion in KGC-ABM, you agree that it may
be distributed under the Apache License 2.0. Derived animation data under
`viewer/animation_data/` is licensed separately as documented in that
directory.
