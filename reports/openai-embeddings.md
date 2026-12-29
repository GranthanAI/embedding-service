# OpenAI embeddings for production (text-embedding-3-small, 768)

Local all-MiniLM-L6-v2 (384) stays the default. Nothing here calls OpenAI unless `EMBEDDING_PROVIDER=openai`.
gRPC is compatible: the only change is a new optional `total_tokens` on both embedding responses.

Facts used, read 2026-12-29: 1-2048 inputs per request, 8192 tokens per input, 300,000 tokens per request
([API reference](https://developers.openai.com/api/reference/resources/embeddings/methods/create)); `cl100k_base`,
unit-length vectors, `dimensions`
([guide](https://developers.openai.com/api/docs/guides/embeddings)); US$0.02 per 1M tokens
([model page](https://developers.openai.com/api/docs/models/text-embedding-3-small)). The code cuts inputs at 8191
(OpenAI's cookbook figure), one under the reference's 8192.

## Settings

embedding-service:

| Setting | Default | Meaning |
|---|---|---|
| `EMBEDDING_PROVIDER` | `local` | `local` or `openai`; also the Docker build arg of the same name |
| `OPENAI_API_KEY` | empty | secret; `openai` without it refuses to start |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | |
| `OPENAI_EMBEDDING_DIMENSION` | `768` | |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | |
| `OPENAI_CONNECT_TIMEOUT_SECONDS` / `OPENAI_READ_TIMEOUT_SECONDS` | `5` / `30` | per attempt |
| `OPENAI_MAX_RETRIES` | `3` | 429, 5xx, timeouts, connection errors; never 400/401 or `insufficient_quota` |
| `OPENAI_MAX_CONCURRENT_REQUESTS` | `8` | |

gRPC errors: `RESOURCE_EXHAUSTED` (429), `DEADLINE_EXCEEDED` (timeout), `UNAVAILABLE` (everything else from the
provider, including 400/401). `Rerank` answers `UNIMPLEMENTED`. `/health` and `/ready` call nobody.
`GetModelInfo`: 768, `max_seq_length` 8191, `tokenizer_id` `tiktoken:cl100k_base`. Longer inputs are cut (as the local
model does) and counted in `embedding_truncated_total`. `MAX_TEXT_LENGTH` and `MAX_BATCH_SIZE` still apply.

Image: `docker build --build-arg EMBEDDING_PROVIDER=openai .` has no torch or sentence-transformers (uv dependency
group `local`, installed by default for development). The tokenizer file is baked into the image.

memory-service:

| Setting | Local (default) | Production (openai) |
|---|---|---|
| `VECTOR_DIMENSION` | `384` | `768` |
| `EMBEDDING_MODEL_NAME` | `all-MiniLM-L6-v2` | `text-embedding-3-small` |
| `EMBEDDING_MODEL_VERSION` | `v1.0.0` | `openai-768` |
| `MILVUS_COLLECTION_NAME` (new) | `user_memory_vectors` | `user_memory_vectors_te3s_768` |
| `EMBEDDING_SIMILARITY_OVERRIDES` (new) | empty | empty until calibrated |
| `GRPC_TIMEOUT_SECONDS` | `5.0` | check against real latency (see open items) |

An existing collection with another dimension stops memory-service at startup; nothing is dropped or recreated.
When embedding-service reports tokens, memory-service also refuses a different model name or vector size.

## Migration order

Production starting empty:

1. billing-service: deploy, then `python -m billing.cli pricing seed` (adds the `text-embedding-3-small` price).
   Do this first, or the first usage events go to `billing.usage.dlq` (they can be replayed).
2. embedding-service: build with `--build-arg EMBEDDING_PROVIDER=openai`, set `OPENAI_API_KEY`.
3. retrieval-service: make the changes below, then set it to the new model and 768.
4. memory-service: set the production column above before the first start; it creates the 768 collection.
5. Nothing to re-embed.

A system that already has memory data:

1. Steps 1-2. Stop memory-service (its consumers would write to the old collection).
2. With the new memory settings:
   `docker run --rm --env-file <prod env> <memory image> python -m app.scripts.reembed --dry-run`, then without
   `--dry-run`. It reads ACTIVE facts from Cassandra and inserts into the new collection; run it again to resume.
   It prints billed tokens (operator cost, no `usage.metered`).
3. Start memory-service. The old collection stays for rollback (restore the old settings; facts learned after the
   switch are missing there until `reconcile_user_facts` or a reverse re-embed).

The script has never been run against a real stack, only against doubles.

## Thresholds (memory-service)

All values are unchanged. Every one below was chosen for all-MiniLM-L6-v2 and must be **calibrated** for the new
model (needs an API key). Override per model with `EMBEDDING_SIMILARITY_OVERRIDES`,
e.g. `{"text-embedding-3-small": {"retrieval_min": <n>}}`.

| Key / setting | Value | What it compares |
|---|---|---|
| `retrieval_min` (`RETRIEVAL_MIN_SIMILARITY`) | 0.3 | query embedding vs stored fact: below it the fact is not injected |
| `candidate_min` | 0.6 | new fact vs stored fact of the user: below it the stored fact is not shown to the judge |
| `preferences`, `goals`, `projects` / `personal` / `interests` | 0.85 / 0.88 / 0.75 | new fact vs top candidate, only when the judge gave no answer: at or above = same memory |
| `stable_baseline` | 0.4 | not a comparison: the score preference and profile facts get in ranking, next to real cosines |
| `RETRIEVAL_WEIGHT_SIMILARITY` | 0.5 | weight of the cosine against recency and importance in ranking |

`FACT_MERGE_SIMILARITY_THRESHOLD` (0.85) is read by no code; the category values above are what runs.
History search and anchor matching are word-based and unaffected.

## Usage metering

`usage.metered` through memory's outbox, only when the response carries `total_tokens > 0` (local models and cache
hits publish nothing): call `{"provider": "openai", "model": "text-embedding-3-small", "input_tokens": n,
"output_tokens": 0}`.

* fact vectors: in the `memory.facts` job (merge, edit of a saved fact, reconcile);
* context lookups: one `memory.lookup` event per `GetMemoryContext` with a query, written off the request path.

## Open items

1. **Calibrate** the thresholds above (and retrieval-service's, if any depend on cosine) with a key.
2. No real OpenAI call has been made: the provider is tested against a fake HTTP server only.
3. Query latency: a remote call can take longer than callers allow (retrieval 0.4 s, memory 5 s including
   embedding-service's retries). Measure, then set the deadlines.
4. A batch split into several requests that fails part way has spent the earlier requests' tokens; they are not
   reported. A call that times out at the client after OpenAI billed it is likewise not metered.
5. Token splitting uses tiktoken; if its file cannot be loaded, UTF-8 bytes are used as an upper bound, which cuts
   long non-English inputs earlier.
6. Docker images of this change were not built (the user asked for no more images), so image size and the in-image
   launcher / import checks are unverified. CI has a step for both variants.
7. billing's `tests/integration` and memory's `tests/integration` were not run.

## Still to do in retrieval-service and llm-service

### retrieval-service

1. **Proto**: copy `embedding-service/protos/embedding.proto` to `protos/embedding.proto` and regenerate
   `app/grpc/embedding_pb2*.py`.
2. **Expected model**: production env `EMBEDDING_MODEL_EXPECTED=text-embedding-3-small`,
   `EMBEDDING_DIMENSION_EXPECTED=768`. Defaults stay MiniLM/384. `app/stores/generations.py` has
   `embedding_dimension: int = 384` as a dataclass default; check nothing relies on it.
3. **Milvus / OpenSearch**: an empty production creates the index at 768 (set `MILVUS_COLLECTION_NAME` to a new name
   if the store is not empty). With data: build a new index generation with the new model and switch to it; never
   alter the 384 collection. Make sure a dimension mismatch with an existing collection fails at startup.
4. **Tokenizer (breaks silently today)**: `GetModelInfo.tokenizer_id` is now `tiktoken:cl100k_base`.
   `app/ingestion/tokenization.py` `load_counter` passes it to `hf_hub_download`, which fails and falls back to the
   word estimate with only a warning. Add a tiktoken counter (count and split) for the `tiktoken:` prefix, add
   `tiktoken` to the dependencies and bake the encoding into the image (`TIKTOKEN_CACHE_DIR`, see
   embedding-service's Dockerfile). `max_seq_length` 8191 does not enlarge chunks (`CHUNK_TARGET_TOKENS_V2`=200
   still applies); only the hard maximum grows. `TOKEN_COUNT_TOKENIZER_ID` (MiniLM) is separate; decide whether to
   change it.
5. **Deadlines**: `EMBEDDING_QUERY_TIMEOUT_SECONDS=0.4` inside `QUERY_PIPELINE_DEADLINE_SECONDS=1.8` is likely too
   short for a remote call; with `EMBEDDING_FAILURE_FALLBACK_BM25` the dense leg would silently disappear. Measure and
   raise. `embed_query` retries on any gRPC error, on top of embedding-service's own retries.
6. **Reranker**: openai mode answers `UNIMPLEMENTED`. Keep `RERANK_ENABLED=false` in production (default), so
   `RERANK_COVERAGE_THRESHOLDS` stays unused.
7. **Calibrate**: `MMR_LAMBDA` / `MMR_RELEVANCE_FLOOR` mix relevance with chunk-to-chunk cosine (`app/query/mmr.py`),
   so re-run the retrieval benchmark with the new model. `COVERAGE_RANK_*` are rank-based (off).
8. **Usage**: publish `usage.metered` 1.0 from its transactional outbox when `response.HasField("total_tokens")` and
   it is > 0 (both `embed_query` and `embed_chunks`; sum per job):
   `{"event_type": "usage.metered", "schema_version": "1.0", "event_id": <stable per job or query>,
   "occurred_at": <UTC>, "producer": "retrieval-service", "user_id": <owner uuid>, "conversation_id": null,
   "request_message_id": null, "feature": "retrieval.ingest" | "retrieval.query", "calls": [{"provider": "openai",
   "model": <response.model>, "purpose": <feature>, "input_tokens": <total_tokens>, "cached_input_tokens": 0,
   "output_tokens": 0, "usage_estimated": false}], "fixed_cost_micro_inr": 0}`, Kafka key = `user_id`, topic
   `usage.metered`. billing already prices the model; no billing change is needed. Publish nothing in local mode.

### llm-service

Nothing for embeddings: it has no embedding-service client and no vector thresholds, and memory publishes its own
lookup usage. Only check that its deadlines for `GetMemoryContext` and retrieval still hold once the query embedding
is a remote call.
