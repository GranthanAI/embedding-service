# embedding-service leftovers-1

| Check | Before | After |
|---|---|---|
| black --check app tests | exit 1, 22 files would be reformatted | exit 0, 48 unchanged |
| flake8 app tests (CI command, default 79 cols) | exit 1, 335 findings | exit 0, 0 findings |
| isort --check-only app tests | exit 1, 15 files | exit 0 |
| pytest tests/unit | not re-run before | exit 0, 56 passed |

Commits: (1) black only; (2) flake8/isort fixes; (3) uv.lock + CI + Dockerfile.

Notes
- flake8 had no config. Added `.flake8` (max-line-length = 88 to match black; generated gRPC stubs excluded). With the 88 limit and after black, 276 findings remained; the rest were fixed by hand: long comments/docstrings/strings re-wrapped, 8 unused imports removed (logger in main.py and embedding_service.py, np in model_manager.py, EmbeddingService in test_api.py, ValidationException in test_embedding_service.py), 2 placeholder-less f-strings made plain strings, E203 avoided by a local `end` variable in the bulk slice loop.
- Only per-line noqa: 2 over-long test function names in tests/unit/test_model_selection.py (`# noqa: E501`, reason inline; names kept so test ids are unchanged).
- black/isort now exclude app/grpc/generated (CI generates these stubs before linting; they are not hand-written).
- isort was also failing in CI's lint step; fixed (import ordering only).
- uv.lock was already present locally but gitignored; removed the ignore, `uv lock` reported it current (74 packages), committed.
- CI and Dockerfile use `uv sync --frozen` (Dockerfile: `--frozen --no-dev --no-install-project`, `COPY pyproject.toml uv.lock`). Locally: `uv sync --frozen --dry-run` exit 0 (no changes). Docker build NOT run (CPU torch wheels are huge); the docker step is unverified.
- Tests: no live LLM/network calls; unit tests only (tests/integration not run, as in CI).
