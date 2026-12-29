# Dependency source: pyproject.toml + the committed uv.lock (requires-python >= 3.12).
# --build-arg EMBEDDING_PROVIDER=local (default) | openai. The openai image has no
# torch / sentence-transformers and cannot run the local provider or the reranker.

# --- Build Stage ---
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /build

# Install exactly what uv.lock pins (runtime dependencies only); --frozen fails
# instead of re-resolving if the lock is out of date.
ARG EMBEDDING_PROVIDER=local
COPY pyproject.toml uv.lock ./
RUN case "$EMBEDDING_PROVIDER" in \
        local) uv sync --frozen --no-dev --no-install-project ;; \
        openai) uv sync --frozen --no-dev --no-group local --no-install-project ;; \
        *) echo "EMBEDDING_PROVIDER must be local or openai" >&2; exit 1 ;; \
    esac

# The tokenizer file is downloaded on first use: bake it in so the service needs no
# second internet host at run time.
RUN TIKTOKEN_CACHE_DIR=/opt/tiktoken /opt/venv/bin/python -c \
    "import tiktoken; tiktoken.get_encoding('cl100k_base')"

# Generate the gRPC stubs (not committed), keeping the package-style import the
# service expects: `from app.grpc.generated import embedding_pb2`.
COPY protos/ ./protos/
RUN mkdir -p app/grpc/generated \
    && /opt/venv/bin/python -m grpc_tools.protoc -Iprotos \
        --python_out=app/grpc/generated --grpc_python_out=app/grpc/generated protos/embedding.proto \
    && sed -i 's/^import embedding_pb2 as embedding__pb2/from app.grpc.generated import embedding_pb2 as embedding__pb2/' \
        app/grpc/generated/embedding_pb2_grpc.py

# --- Final Production Stage ---
FROM python:3.12-slim AS runner

RUN useradd --system --uid 10001 --create-home appuser

WORKDIR /app

ARG EMBEDDING_PROVIDER=local
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/tiktoken /opt/tiktoken
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken \
    EMBEDDING_PROVIDER="$EMBEDDING_PROVIDER"

COPY app/ ./app/
COPY protos/ ./protos/
COPY --from=builder /build/app/grpc/generated/ ./app/grpc/generated/

# No .env is baked into the image: supply configuration (MODEL_PATH, ports, ...)
# through the environment and mount the model weights at MODEL_PATH.
USER appuser

EXPOSE 8005 50054

CMD ["python", "-m", "app.main"]
