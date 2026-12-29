import time
from typing import List

from app.core.exceptions import (
    BatchSizeExceededException,
    EmptyTextException,
    TextTooLongException,
    ValidationException,
)
from app.core.metrics import (
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_ERRORS,
    EMBEDDING_LATENCY,
    EMBEDDING_REQUESTS,
)
from app.models.model_manager import ModelManager
from app.schemas.embedding import (
    BatchEmbeddingResponse,
    EmbeddingResponse,
)


class EmbeddingService:
    """
    Business service layer responsible for validating incoming requests,
    invoking the ModelManager singleton, and gathering latency metrics.
    """

    def __init__(
        self,
        model_manager: ModelManager,
        max_text_length: int = 8192,
        max_batch_size: int = 256,
        query_cache=None,
        query_prefix: str = "",
        passage_prefix: str = "",
    ):
        self.model_manager = model_manager
        self.max_text_length = max_text_length
        self.max_batch_size = max_batch_size
        self.query_cache = query_cache
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix

    def validate_text(self, text: str) -> str:
        if text is None:
            EMBEDDING_ERRORS.labels(error_type="EmptyTextException").inc()
            raise EmptyTextException("Text field cannot be null.")

        stripped = text.strip()
        if not stripped:
            EMBEDDING_ERRORS.labels(error_type="EmptyTextException").inc()
            raise EmptyTextException("Text cannot be empty or whitespace-only.")

        if len(stripped) > self.max_text_length:
            EMBEDDING_ERRORS.labels(error_type="TextTooLongException").inc()
            raise TextTooLongException(self.max_text_length, len(stripped))

        return stripped

    def generate_single(self, text: str) -> EmbeddingResponse:
        start_time = time.perf_counter()
        EMBEDDING_REQUESTS.labels(request_type="single", status="attempt").inc()

        try:
            valid_text = self.validate_text(text)
            cache = self.query_cache
            # The cache is keyed by model AND prefix: the same text embeds
            # differently under another prefix, and a Redis layer outlives
            # restarts.
            manager = self.model_manager
            # A provider that bills by token says so; its vectors also depend on
            # settings the model name does not show (dimension).
            metered = getattr(manager, "reports_tokens", False) is True
            name = manager.cache_namespace if metered else manager.model_name
            cache_model = f"{name}|{self.query_prefix}" if self.query_prefix else name
            vector = cache.get(cache_model, valid_text) if cache else None
            tokens = 0 if metered else None  # a cache hit costs nothing
            if vector is None:
                if metered:
                    vector, tokens = manager.encode_single_with_usage(
                        self.query_prefix + valid_text
                    )
                else:
                    vector = manager.encode_single(self.query_prefix + valid_text)
                if cache:
                    cache.put(cache_model, valid_text, vector)

            duration = time.perf_counter() - start_time
            EMBEDDING_LATENCY.labels(request_type="single").observe(duration)
            EMBEDDING_REQUESTS.labels(request_type="single", status="success").inc()

            return EmbeddingResponse(
                model=self.model_manager.model_name,
                dimension=self.model_manager.get_dimension(),
                embedding=vector,
                total_tokens=tokens,
            )
        except Exception as e:
            EMBEDDING_REQUESTS.labels(request_type="single", status="failure").inc()
            raise e

    def generate_batch(self, texts: List[str]) -> BatchEmbeddingResponse:
        start_time = time.perf_counter()
        EMBEDDING_REQUESTS.labels(request_type="batch", status="attempt").inc()

        try:
            if not texts:
                EMBEDDING_ERRORS.labels(error_type="EmptyBatchException").inc()
                raise ValidationException("Batch 'texts' list cannot be empty.")

            if len(texts) > self.max_batch_size:
                EMBEDDING_ERRORS.labels(error_type="BatchSizeExceededException").inc()
                raise BatchSizeExceededException(self.max_batch_size, len(texts))

            EMBEDDING_BATCH_SIZE.observe(len(texts))

            validated_texts = [self.validate_text(t) for t in texts]
            inputs = [self.passage_prefix + t for t in validated_texts]
            tokens = None
            if getattr(self.model_manager, "reports_tokens", False) is True:
                vectors, tokens = self.model_manager.encode_batch_with_usage(inputs)
            else:
                vectors = self.model_manager.encode_batch(inputs)

            duration = time.perf_counter() - start_time
            EMBEDDING_LATENCY.labels(request_type="batch").observe(duration)
            EMBEDDING_REQUESTS.labels(request_type="batch", status="success").inc()

            return BatchEmbeddingResponse(
                model=self.model_manager.model_name,
                dimension=self.model_manager.get_dimension(),
                embeddings=vectors,
                total_tokens=tokens,
            )
        except Exception as e:
            EMBEDDING_REQUESTS.labels(request_type="batch", status="failure").inc()
            raise e
