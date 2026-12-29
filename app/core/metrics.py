from prometheus_client import Counter, Gauge, Histogram

EMBEDDING_REQUESTS = Counter(
    "embedding_requests_total",
    "Total embedding requests received",
    ["request_type", "status"],
)

EMBEDDING_LATENCY = Histogram(
    "embedding_latency_seconds",
    "Latency of embedding generation in seconds",
    ["request_type"],
    buckets=(0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)

EMBEDDING_BATCH_SIZE = Histogram(
    "embedding_batch_size",
    "Distribution of batch sizes in batch requests",
    buckets=(1, 5, 10, 20, 50, 100, 200, 256),
)

MODEL_LOADED = Gauge(
    "model_loaded_status",
    "Gauge indicating whether model is loaded in memory (1 = loaded, 0 = unloaded)",
)

EMBEDDING_ERRORS = Counter(
    "embedding_errors_total", "Total errors occurred during processing", ["error_type"]
)

RERANK_REQUESTS = Counter(
    "rerank_requests_total", "Total rerank requests received", ["status"]
)

RERANK_LATENCY = Histogram(
    "rerank_latency_seconds",
    "Latency of rerank requests in seconds",
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

RERANK_PASSAGES = Histogram(
    "rerank_passages",
    "Passages per rerank request",
    buckets=(1, 5, 10, 20, 30, 50, 100),
)

RERANK_ERRORS = Counter("rerank_errors_total", "Rerank errors", ["error_type"])

RERANK_MODEL_LOADED = Gauge(
    "rerank_model_loaded_status", "1 when the reranker model is resident in memory"
)

EMBEDDING_INPUTS = Counter(
    "embedding_inputs_total",
    "Texts examined for truncation (denominator for embedding_truncated_total)",
)

EMBEDDING_TRUNCATED = Counter(
    "embedding_truncated_total",
    "Texts longer than the model max_seq_length in tokens (the model truncates them "
    "silently)",
)

BULK_REJECTED = Counter(
    "embedding_bulk_rejected_total",
    "Bulk batches rejected because the bulk queue was full",
)

PROVIDER_REQUESTS = Counter(
    "embedding_provider_requests_total",
    "HTTP attempts to a remote embedding provider",
    ["result"],
)

PROVIDER_TOKENS = Counter(
    "embedding_provider_tokens_total",
    "Tokens billed by the remote embedding provider",
)
