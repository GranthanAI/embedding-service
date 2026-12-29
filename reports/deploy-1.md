# Deploy-1: embedding-service

## Changes
- CI: after `docker build`, the workflow now runs the image twice: `uvicorn --version`, then `import app.main`.

## Checks (local image `embedding-service:deploy1`, 2.02 GB)
- Launcher: pass. App import (with the generated gRPC stubs, `--network none`, no model weights): pass.
- Unit tests (`tests/unit`): 56 passed.
- The CI workflow itself has not run (nothing pushed).

## Note
- The image's CMD is `python -m app.main`; the model is loaded at startup from `MODEL_PATH`, which these checks do not do.
