# ops-1 report: embedding-service

| Part | Status |
| --- | --- |
| O1 CI (`.github/workflows/ci.yml`) | red locally |
| O2 Dockerfile / .dockerignore | edited, not built locally |
| O3 metrics | n/a |
| O4 Sentry | done, tested with a fake event |

## O1 CI
`uv.lock` is gitignored in this repo and there is no requirements.txt, so CI runs `uv sync` (resolves from pyproject.toml; the CPU torch index is configured there), generates the gRPC stubs (not committed; same commands as the Dockerfile), lint (`black --check`, `isort --check-only`, `flake8`), `pytest tests/unit`, `docker build`. **Lint red on main, left red.** Recommend committing uv.lock.

Unit tests: 56 passed.

## O2 Docker
Existing Dockerfile; changed to `COPY pyproject.toml uv.lock*` and `uv sync --no-dev` (no `--frozen`) so it builds from a fresh checkout without the gitignored lock. Added .dockerignore. **`docker build` not run locally**: the image pulls the CPU torch wheels over a slow link; CI will build it.

## O3 Metrics
Not in scope.

## O4 Sentry
`app/core/sentry.py` + `app/core/redaction.py`; initialised in `app/main.py` (REST and gRPC share one process). No Kafka consumers in this service. Test: `tests/unit/test_sentry.py`.

Redaction (`app/core/redaction.py`): drops request bodies, cookies and `request.env`, query strings, local variables and user data except the id; blanks any key named like key, token, secret, password, credential, authorization, cookie, jwt, bearer, email, invite, share, signature, razorpay (substring) or otp, code, pin, phone, session, content, body, document, prompt, message, text, snippet, summary, fact, title, filename, payload (whole word); masks JWTs, Bearer tokens, e-mail addresses, Razorpay ids, API keys and URL secrets inside strings. `traces_sample_rate` 0.05, `send_default_pii=False`, no local variables. Without a DSN nothing starts.

## Environment variables the owner must set
`SENTRY_DSN` (empty = Sentry off), `SENTRY_ENVIRONMENT` (defaults to `APP_ENV`), `SENTRY_RELEASE` (the git sha, set by the deploy)


## Still red / not done
Lint: black would reformat 25 files and flake8 reports about 350 findings (existing code; the new files are black-formatted). Docker build not verified locally.
