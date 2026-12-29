"""OpenAI embeddings behind the same interface as ModelManager, so the service,
query cache, metrics and gRPC layers do not care which one runs.

Limits and facts (checked 2026-12-29 against developers.openai.com):
https://developers.openai.com/api/reference/resources/embeddings/methods/create
  1-2048 inputs per request, 8192 tokens per input, 300000 tokens per request,
  `dimensions` supported by text-embedding-3 models.
https://developers.openai.com/api/docs/guides/embeddings
  third-generation models use the cl100k_base encoding.
Texts and the API key are never logged; response bodies are never put in errors.
"""

import math
import random
import threading
import time
from typing import Callable, List, Optional, Tuple

import httpx

from app.core.exceptions import ModelLoadException, UpstreamException
from app.core.logging import logger
from app.core.metrics import (
    EMBEDDING_INPUTS,
    EMBEDDING_TRUNCATED,
    MODEL_LOADED,
    PROVIDER_REQUESTS,
    PROVIDER_TOKENS,
)

MAX_INPUTS_PER_REQUEST = 2048
MAX_TOKENS_PER_REQUEST = 300_000
# The API reference says 8192; OpenAI's cookbook says 8191. The lower one is safe.
MAX_TOKENS_PER_INPUT = 8191
ENCODING = "cl100k_base"
MAX_BACKOFF_SECONDS = 20.0


def _load_encoding():
    try:
        import tiktoken

        return tiktoken.get_encoding(ENCODING)
    except Exception as e:  # the encoding file is downloaded on first use
        logger.warning(
            f"tiktoken {ENCODING} unavailable ({type(e).__name__}); "
            "using UTF-8 bytes as an upper bound of the token count"
        )
        return None


class OpenAIEmbedder:
    reports_tokens = True
    normalize = True

    def __init__(
        self,
        api_key: str,
        model_name: str = "text-embedding-3-small",
        dimension: int = 768,
        base_url: str = "https://api.openai.com/v1",
        connect_timeout: float = 5.0,
        read_timeout: float = 30.0,
        max_retries: int = 3,
        max_concurrent: int = 8,
        max_seq_length: int = 0,
        encoding=None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self._api_key = api_key
        self.model_name = model_name
        self._dimension = dimension
        self.base_url = base_url.rstrip("/")
        self.connect_timeout = connect_timeout
        self.read_timeout = read_timeout
        self.max_retries = max_retries
        self.max_concurrent = max_concurrent
        self._limit = (
            min(max_seq_length, MAX_TOKENS_PER_INPUT)
            if max_seq_length > 0
            else MAX_TOKENS_PER_INPUT
        )
        self._slots = threading.BoundedSemaphore(max_concurrent)
        self._encoding = encoding
        self._sleep = sleep
        self._client: Optional[httpx.Client] = None

    @classmethod
    def from_settings(cls, s) -> "OpenAIEmbedder":
        return cls(
            api_key=s.OPENAI_API_KEY.get_secret_value().strip(),
            model_name=s.OPENAI_EMBEDDING_MODEL,
            dimension=s.OPENAI_EMBEDDING_DIMENSION,
            base_url=s.OPENAI_BASE_URL,
            connect_timeout=s.OPENAI_CONNECT_TIMEOUT_SECONDS,
            read_timeout=s.OPENAI_READ_TIMEOUT_SECONDS,
            max_retries=s.OPENAI_MAX_RETRIES,
            max_concurrent=s.OPENAI_MAX_CONCURRENT_REQUESTS,
            max_seq_length=s.MAX_SEQ_LENGTH,
        )

    # ── the ModelManager interface ───────────────────────────────────────────
    def load_model(self) -> None:
        """Checks configuration only. No request is made to OpenAI."""
        if not self._api_key:
            raise ModelLoadException(
                "EMBEDDING_PROVIDER=openai needs OPENAI_API_KEY; refusing to start."
            )
        if self._encoding is None:
            self._encoding = _load_encoding()
        self._client = httpx.Client(
            timeout=httpx.Timeout(self.read_timeout, connect=self.connect_timeout),
            limits=httpx.Limits(max_connections=self.max_concurrent),
        )
        MODEL_LOADED.set(1)
        logger.info(
            f"OpenAI embeddings configured: model={self.model_name} "
            f"dimension={self._dimension}"
        )

    def is_loaded(self) -> bool:
        return self._client is not None

    def unload(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
        MODEL_LOADED.set(0)

    @property
    def cache_namespace(self) -> str:
        return f"openai:{self.model_name}:{self._dimension}"

    def get_dimension(self) -> int:
        return self._dimension

    def get_max_seq_length(self) -> int:
        return self._limit

    def get_tokenizer_id(self) -> str:
        return f"tiktoken:{ENCODING}"

    def encode_single(self, text: str) -> List[float]:
        return self.encode_single_with_usage(text)[0]

    def encode_batch(self, texts: List[str]) -> List[List[float]]:
        return self.encode_batch_with_usage(texts)[0]

    def encode_single_with_usage(self, text: str) -> Tuple[List[float], int]:
        vectors, tokens = self.encode_batch_with_usage([text])
        return vectors[0], tokens

    def encode_batch_with_usage(
        self, texts: List[str]
    ) -> Tuple[List[List[float]], int]:
        """Vectors in input order and the tokens billed for all requests."""
        vectors: List[List[float]] = []
        total = 0
        for piece in self._split(texts):
            part, tokens = self._request(piece)
            vectors.extend(part)
            total += tokens
        return vectors, total

    # ── limits ───────────────────────────────────────────────────────────────
    def _fit(self, text: str) -> Tuple[str, int]:
        """(text within the per-input limit, its token count). Longer input is cut,
        as the local model does, and counted in embedding_truncated_total.
        """
        if self._encoding is None:
            raw = text.encode("utf-8")
            if len(raw) <= self._limit:
                return text, len(raw)
            EMBEDDING_TRUNCATED.inc()
            cut = raw[: self._limit].decode("utf-8", errors="ignore")
            return cut, len(cut.encode("utf-8"))
        ids = self._encoding.encode(text, disallowed_special=())
        if len(ids) <= self._limit:
            return text, len(ids)
        EMBEDDING_TRUNCATED.inc()
        return self._encoding.decode(ids[: self._limit]), self._limit

    def _split(self, texts: List[str]):
        """Consecutive slices within the per-request item and token limits."""
        piece: List[str] = []
        size = 0
        for text in texts:
            text, tokens = self._fit(text)
            EMBEDDING_INPUTS.inc()
            if piece and (
                len(piece) >= MAX_INPUTS_PER_REQUEST
                or size + tokens > MAX_TOKENS_PER_REQUEST
            ):
                yield piece
                piece, size = [], 0
            piece.append(text)
            size += tokens
        if piece:
            yield piece

    # ── HTTP ─────────────────────────────────────────────────────────────────
    def _request(self, texts: List[str]) -> Tuple[List[List[float]], int]:
        if self._client is None:
            raise ModelLoadException("Embedding provider is not configured.")
        body = {
            "model": self.model_name,
            "input": texts,
            "dimensions": self._dimension,
            "encoding_format": "float",
        }
        headers = {"Authorization": f"Bearer {self._api_key}"}
        for attempt in range(self.max_retries + 1):
            retry_after = None
            try:
                with self._slots:
                    response = self._client.post(
                        f"{self.base_url}/embeddings", json=body, headers=headers
                    )
            except httpx.TimeoutException:
                error, retry = self._error("timeout", "DEADLINE_EXCEEDED"), True
            except httpx.HTTPError as e:
                error, retry = self._error(type(e).__name__, "UNAVAILABLE"), True
            else:
                status = response.status_code
                if status == 200:
                    result = self._parse(response, len(texts))
                    PROVIDER_REQUESTS.labels(result="success").inc()
                    PROVIDER_TOKENS.inc(result[1])
                    return result
                if status == 429:
                    error = self._error("HTTP 429", "RESOURCE_EXHAUSTED")
                    # an exhausted quota does not come back in seconds
                    retry = _error_code(response) != "insufficient_quota"
                    retry_after = response.headers.get("retry-after")
                else:
                    error = self._error(f"HTTP {status}", "UNAVAILABLE")
                    retry = status >= 500
            if not retry or attempt >= self.max_retries:
                raise error
            delay = _backoff(attempt, retry_after)
            logger.warning(
                f"{error.message}; retry {attempt + 1}/{self.max_retries} "
                f"in {delay:.1f}s"
            )
            self._sleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover

    def _error(self, what: str, code: str) -> UpstreamException:
        PROVIDER_REQUESTS.labels(result=code.lower()).inc()
        return UpstreamException(f"OpenAI embeddings request failed: {what}", code)

    def _parse(
        self, response: httpx.Response, expected: int
    ) -> Tuple[List[List[float]], int]:
        try:
            data = response.json()
            model = str(data.get("model") or self.model_name)
            rows = sorted(data["data"], key=lambda r: r["index"])
            tokens = int(data["usage"]["total_tokens"])
            vectors = [[float(x) for x in r["embedding"]] for r in rows]
        except (ValueError, KeyError, TypeError):
            raise self._error("malformed response", "UNAVAILABLE") from None
        if not model.startswith(self.model_name):
            raise self._error("answered by a different model", "UNAVAILABLE")
        if len(vectors) != expected:
            raise self._error("wrong number of embeddings", "UNAVAILABLE")
        if any(len(v) != self._dimension for v in vectors):
            raise self._error(
                f"embedding dimension is not {self._dimension}", "UNAVAILABLE"
            )
        return [_l2_normalise(v) for v in vectors], tokens


def _l2_normalise(vector: List[float]) -> List[float]:
    norm = math.sqrt(sum(x * x for x in vector))
    return [x / norm for x in vector] if norm > 0 else vector


def _error_code(response: httpx.Response) -> str:
    try:
        return str(response.json()["error"]["code"])
    except (ValueError, KeyError, TypeError):
        return ""


def _backoff(attempt: int, retry_after: Optional[str]) -> float:
    """Exponential with jitter; a Retry-After header wins (both capped)."""
    try:
        asked = float(retry_after) if retry_after else 0.0
    except ValueError:
        asked = 0.0
    base = 0.5 * (2**attempt)
    return min(MAX_BACKOFF_SECONDS, max(asked, base * (0.5 + random.random())))
