"""The OpenAI provider against a fake HTTP server on 127.0.0.1: no real API call."""

import json
import math
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import MagicMock

import grpc
import pytest

from app.core.config import SystemSettings
from app.core.container import Container
from app.core.exceptions import ModelLoadException, UpstreamException
from app.grpc.generated import embedding_pb2
from app.grpc.servicer import EmbeddingServiceServicer
from app.models import openai_embedder
from app.models.openai_embedder import OpenAIEmbedder
from app.services.embedding_service import EmbeddingService
from app.services.query_cache import QueryCache

KEY = "sk-test-not-a-real-key-000000000000"


class WordEncoding:
    """One token per word: limits are tested without the real tokenizer file."""

    def encode(self, text, disallowed_special=()):
        return text.split()

    def decode(self, ids):
        return " ".join(ids)


class FakeOpenAI:
    """Answers /v1/embeddings. A text "t<n> ..." gets a vector pointing at angle n,
    so order can be checked. `script` holds statuses / "slow" to answer first.
    """

    def __init__(self):
        self.requests, self.script = [], []
        self.model = "text-embedding-3-small"
        self.dimension = None
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                fake.requests.append(
                    {"path": self.path, "auth": self.headers["authorization"], **body}
                )
                step = fake.script.pop(0) if fake.script else 200
                if step == "slow":
                    time.sleep(0.6)
                    step = 200
                code = None
                if isinstance(step, tuple):
                    step, code = step
                if step != 200:
                    payload = {"error": {"code": code, "message": "echo SECRET-INPUT"}}
                else:
                    size = fake.dimension or body["dimensions"]
                    data = []
                    for i, text in enumerate(body["input"]):
                        n = int(text.split()[0].lstrip("t") or 0)
                        vector = [0.0] * size
                        vector[0], vector[1] = 3.0, float(n)
                        data.append({"index": i, "embedding": vector})
                    tokens = sum(len(t.split()) for t in body["input"])
                    payload = {
                        "model": fake.model,
                        "data": list(reversed(data)),
                        "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
                    }
                raw = json.dumps(payload).encode()
                try:
                    self.send_response(step)
                    self.send_header("content-type", "application/json")
                    self.send_header("content-length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                except ConnectionError:
                    pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def fake():
    server = FakeOpenAI()
    yield server
    server.server.shutdown()
    server.server.server_close()


def embedder(fake, **kw):
    kw.setdefault("encoding", WordEncoding())
    kw.setdefault("sleep", lambda s: None)
    e = OpenAIEmbedder(KEY, base_url=fake.url, **kw)
    e.load_model()
    return e


def angle(vector):
    return round(vector[1] / vector[0] * 3.0)


def test_single_reports_model_dimension_tokens_and_a_unit_vector(fake):
    res = EmbeddingService(embedder(fake)).generate_single("t4 hello there")
    assert (res.model, res.dimension, res.total_tokens) == (
        "text-embedding-3-small",
        768,
        3,
    )
    assert math.isclose(sum(x * x for x in res.embedding), 1.0)
    sent = fake.requests[0]
    assert sent["path"] == "/v1/embeddings" and sent["auth"] == f"Bearer {KEY}"
    assert sent["dimensions"] == 768 and sent["model"] == "text-embedding-3-small"


def test_order_and_tokens_survive_splitting_by_items_and_by_tokens(fake, monkeypatch):
    monkeypatch.setattr(openai_embedder, "MAX_INPUTS_PER_REQUEST", 3)
    res = EmbeddingService(embedder(fake)).generate_batch([f"t{n}" for n in range(8)])
    assert [len(r["input"]) for r in fake.requests] == [3, 3, 2]
    assert [angle(v) for v in res.embeddings] == list(range(8))
    assert res.total_tokens == 8

    fake.requests.clear()
    monkeypatch.setattr(openai_embedder, "MAX_TOKENS_PER_REQUEST", 5)
    vectors, tokens = embedder(fake).encode_batch_with_usage(
        ["t1 a a", "t2 a", "t3 a a a a", "t4"]
    )
    assert [len(r["input"]) for r in fake.requests] == [2, 1, 1]
    assert [angle(v) for v in vectors] == [1, 2, 3, 4] and tokens == 11


def test_an_input_over_the_token_limit_is_cut(fake):
    embedder(fake, max_seq_length=2).encode_single("t1 two three four")
    assert fake.requests[0]["input"] == ["t1 two"]


def test_without_the_tokenizer_utf8_bytes_bound_the_tokens(fake, monkeypatch):
    monkeypatch.setattr(openai_embedder, "_load_encoding", lambda: None)
    embedder(fake, encoding=None, max_seq_length=5).encode_single("t1 ééé")
    assert fake.requests[0]["input"] == ["t1 é"]


@pytest.mark.parametrize("failure", [429, 500, 503])
def test_rate_limits_and_server_errors_are_retried(fake, failure):
    fake.script = [failure, failure]
    delays = []
    assert embedder(fake, sleep=delays.append).encode_single("t1")
    assert len(fake.requests) == 3 and 0 < delays[0] < delays[1] * 3


def test_a_timeout_is_retried_then_reported_as_deadline_exceeded(fake):
    fake.script = ["slow"]
    assert embedder(fake, read_timeout=0.2).encode_single("t1")
    assert len(fake.requests) == 2
    fake.script = ["slow", "slow"]
    with pytest.raises(UpstreamException) as error:
        embedder(fake, read_timeout=0.2, max_retries=1).encode_single("t1")
    assert error.value.code == "DEADLINE_EXCEEDED"


@pytest.mark.parametrize(
    "step,code",
    [
        (400, "UNAVAILABLE"),
        (401, "UNAVAILABLE"),
        ((429, "insufficient_quota"), "RESOURCE_EXHAUSTED"),
    ],
)
def test_errors_that_will_not_go_away_are_not_retried(fake, step, code):
    fake.script = [step]
    with pytest.raises(UpstreamException) as error:
        embedder(fake).encode_single("t1")
    assert len(fake.requests) == 1 and error.value.code == code
    assert KEY not in error.value.message and "SECRET" not in error.value.message


@pytest.mark.parametrize(
    "step,status",
    [
        (503, grpc.StatusCode.UNAVAILABLE),
        (429, grpc.StatusCode.RESOURCE_EXHAUSTED),
        ("slow", grpc.StatusCode.DEADLINE_EXCEEDED),
    ],
)
@pytest.mark.parametrize("batch", [False, True])
def test_grpc_status_of_a_provider_failure(fake, step, status, batch):
    fake.script = [step]
    service = EmbeddingService(embedder(fake, max_retries=0, read_timeout=0.2))
    servicer, context = EmbeddingServiceServicer(service), MagicMock()
    if batch:
        request = embedding_pb2.BatchEmbeddingRequest(texts=["t1"])
        servicer.GenerateEmbeddings(request, context)
    else:
        servicer.GenerateEmbedding(embedding_pb2.EmbeddingRequest(text="t1"), context)
    assert context.abort.call_args.args[0] == status


@pytest.mark.parametrize(
    "attr,value", [("model", "text-embedding-ada-002"), ("dimension", 1536)]
)
def test_another_model_or_dimension_in_the_answer_is_an_error(fake, attr, value):
    setattr(fake, attr, value)
    with pytest.raises(UpstreamException):
        embedder(fake).encode_single("t1")


def test_grpc_responses_carry_tokens_and_model_info(fake):
    servicer = EmbeddingServiceServicer(
        EmbeddingService(embedder(fake), query_cache=QueryCache(size=4))
    )
    request = embedding_pb2.EmbeddingRequest(text="t1 a b")
    first = servicer.GenerateEmbedding(request, MagicMock())
    cached = servicer.GenerateEmbedding(request, MagicMock())
    assert first.HasField("total_tokens") and first.total_tokens == 3
    assert cached.HasField("total_tokens") and cached.total_tokens == 0
    assert len(fake.requests) == 1
    batch = servicer.GenerateEmbeddings(
        embedding_pb2.BatchEmbeddingRequest(texts=["t1", "t2"]), MagicMock()
    )
    assert batch.total_tokens == 2 and batch.dimension == 768
    info = servicer.GetModelInfo(embedding_pb2.ModelInfoRequest(), MagicMock())
    assert (info.model, info.dimension, info.max_seq_length, info.tokenizer_id) == (
        "text-embedding-3-small",
        768,
        8191,
        "tiktoken:cl100k_base",
    )
    assert info.normalized


def test_local_provider_leaves_total_tokens_unset():
    manager = MagicMock(model_name="all-MiniLM-L6-v2")
    manager.get_dimension.return_value = 384
    manager.encode_single.return_value = [0.1] * 384
    manager.encode_batch.return_value = [[0.1] * 384]
    servicer = EmbeddingServiceServicer(EmbeddingService(manager))
    single = servicer.GenerateEmbedding(
        embedding_pb2.EmbeddingRequest(text="a"), MagicMock()
    )
    batch = servicer.GenerateEmbeddings(
        embedding_pb2.BatchEmbeddingRequest(texts=["a"]), MagicMock()
    )
    assert not single.HasField("total_tokens") and not batch.HasField("total_tokens")


def test_defaults_are_local_and_the_key_is_never_shown(monkeypatch):
    for name in ("EMBEDDING_PROVIDER", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    s = SystemSettings(_env_file=None)
    assert s.EMBEDDING_PROVIDER == "local" and s.OPENAI_EMBEDDING_DIMENSION == 768
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    assert KEY not in repr(SystemSettings(_env_file=None))


@pytest.mark.asyncio
async def test_openai_without_a_key_refuses_to_start(monkeypatch):
    from app.core import container as module

    monkeypatch.setattr(
        module,
        "settings",
        SystemSettings(_env_file=None, EMBEDDING_PROVIDER="openai", OPENAI_API_KEY=""),
    )
    with pytest.raises(ModelLoadException, match="OPENAI_API_KEY"):
        await Container().init_resources()


@pytest.mark.asyncio
async def test_openai_container_has_no_reranker_and_makes_no_call(fake, monkeypatch):
    from app.core import container as module

    monkeypatch.setattr(openai_embedder, "_load_encoding", WordEncoding)
    monkeypatch.setattr(
        module,
        "settings",
        SystemSettings(
            _env_file=None,
            EMBEDDING_PROVIDER="openai",
            OPENAI_API_KEY=KEY,
            OPENAI_BASE_URL=fake.url,
        ),
    )
    container = Container()
    await container.init_resources()
    assert container.reranker is None and container.model_manager.is_loaded()
    assert fake.requests == []
    context = MagicMock()
    EmbeddingServiceServicer(container.embedding_service, container.reranker).Rerank(
        embedding_pb2.RerankRequest(query="q", passages=["a"]), context
    )
    assert context.abort.call_args.args[0] == grpc.StatusCode.UNIMPLEMENTED
    await container.shutdown_resources()


def test_the_app_imports_without_torch_or_sentence_transformers():
    code = (
        "import sys\n"
        "sys.modules['torch'] = sys.modules['sentence_transformers'] = None\n"
        "import app.main\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=300)
