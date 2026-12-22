import json as _json
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError

import pytest

from nugget_rag.embedder import (
    MAX_BATCH_SIZE,
    MAX_RESPONSE_BYTES,
    EmbedClient,
    EmbedError,
    _is_plain_http_remote,
)
from nugget_rag.http_util import validate_url
from nugget_rag.scorer import top_nuggets
from nugget_rag.vectors import cosine_similarity, embed_scores
from tests.conftest import DEEP_JSON


def _make_cm_mock(data: bytes) -> MagicMock:
    """Return a urlopen callable mock that acts as a context manager yielding a resp with .read()."""
    resp = MagicMock()
    resp.read.return_value = data
    cm = MagicMock()
    cm.__enter__ = MagicMock(return_value=resp)
    cm.__exit__ = MagicMock(return_value=False)
    return MagicMock(return_value=cm)


def _cm_side_effect(fn):
    """Wrap a side_effect fn(req, timeout)->bytes so urlopen acts as context manager."""

    def wrapper(req, timeout):
        data = fn(req, timeout)
        resp = MagicMock()
        resp.read.return_value = data
        cm = MagicMock()
        cm.__enter__ = MagicMock(return_value=resp)
        cm.__exit__ = MagicMock(return_value=False)
        return cm

    return wrapper


# --- URL スキーム検証 (SSRF 対策) ---


def test_validate_url_allows_http():
    validate_url("http://localhost:9092")  # should not raise


def test_validate_url_allows_https():
    validate_url("https://example.com/embed")  # should not raise


def test_validate_url_rejects_file_scheme():
    with pytest.raises(ValueError, match="file"):
        validate_url("file:///etc/passwd")


def test_validate_url_rejects_ftp_scheme():
    with pytest.raises(ValueError, match="ftp"):
        validate_url("ftp://internal-host/resource")


def test_validate_url_rejects_imds_url():
    """AWS IMDSv1 経由の SSRF を防ぐ。スキームが http でも検証済みなら通過するが、
    ここではカスタムスキーム的な悪用パターンを確認する。"""
    # file:// / ftp:// は拒否される
    with pytest.raises(ValueError):
        validate_url("file://169.254.169.254/latest/meta-data/")


def test_validate_url_rejects_empty_netloc():
    with pytest.raises(ValueError, match="no host"):
        validate_url("http://")


def test_validate_url_rejects_empty_netloc_with_path():
    with pytest.raises(ValueError, match="no host"):
        validate_url("http:///path")


@pytest.mark.parametrize(
    "url",
    [
        "http://user:secret-token@example.invalid:9092",
        "https://token-only@example.invalid",
        "http://@example.invalid",
    ],
)
def test_validate_url_rejects_userinfo_without_echoing_url(url):
    with pytest.raises(ValueError, match="userinfo") as ei:
        validate_url(url)
    assert "secret-token" not in str(ei.value)
    assert "token-only" not in str(ei.value)


def test_validate_url_no_host_error_does_not_echo_url():
    with pytest.raises(ValueError, match="no host") as ei:
        validate_url("http://?key=secret-token")
    assert "secret-token" not in str(ei.value)


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:8000",
        "http://127.0.0.1:8000/embed",
        "http://[::1]:8000",
        "http://[::1]:8000/embed",
        "https://example.com/path",
        "https://example.com:443/path?x=1",
        "http://example.com:",  # empty port means the scheme default
        "http://example.com:65535",
    ],
)
def test_validate_url_keeps_accepting_valid_urls(url):
    validate_url(url)  # should not raise


@pytest.mark.parametrize(
    "url",
    [
        "http://:8080",
        "http://:8080/path",
        "https://:443",
        "http://:",
        "http://?key=secret-token",
        "http://#secret-token",
    ],
)
def test_validate_url_rejects_empty_hostname(url):
    with pytest.raises(ValueError, match="no host") as ei:
        validate_url(url)
    assert "secret-token" not in str(ei.value)


@pytest.mark.parametrize(
    "url",
    [
        "http://host:abc/",
        "http://host:secret-token/",
        "http://host:99999",
        "http://host:65536",
        "http://127.0.0.1:99999/embed",
        "http://[::1]:abc",
        "http://host:-1",
    ],
)
def test_validate_url_rejects_invalid_port(url):
    with pytest.raises(ValueError, match="invalid port") as ei:
        validate_url(url)
    assert "secret-token" not in str(ei.value)
    assert "99999" not in str(ei.value)
    assert ei.value.__cause__ is None
    assert ei.value.__suppress_context__  # the urllib message echoes the port text


def test_embed_client_rejects_invalid_port_base_url():
    with pytest.raises(ValueError, match="invalid port"):
        EmbedClient("http://example.invalid:abc")


def test_embed_client_rejects_userinfo_base_url():
    with pytest.raises(ValueError, match="userinfo"):
        EmbedClient("http://user:secret-token@example.invalid:9092")


# --- リダイレクト遮断 (#147: X-API-Key 転送防止) ---


def test_embed_302_redirect_raises_embed_error_without_following():
    """302 応答は追従せず即 EmbedError。リトライもされない（hits == 1）。"""
    from nugget_rag.embedder import EmbedError
    from tests.conftest import redirect_server

    with redirect_server() as (base_url, hits):
        client = EmbedClient(base_url, timeout=5)
        with pytest.raises(EmbedError, match="302"):
            client.embed(["hello"])
    assert hits == ["/embed/batch"]


def test_embed_client_rejects_file_scheme_base_url():
    with pytest.raises(ValueError, match="file"):
        EmbedClient("file:///etc/passwd")


def test_embed_client_rejects_ftp_scheme_base_url():
    with pytest.raises(ValueError, match="ftp"):
        EmbedClient("ftp://internal/resource")


def test_embed_client_accepts_http_base_url():
    client = EmbedClient("http://localhost:9092")
    assert client.base_url == "http://localhost:9092"


def test_embed_client_accepts_https_base_url():
    client = EmbedClient("https://embed.example.com")
    assert client.base_url == "https://embed.example.com"


# --- EmbedClient.embed() エラーパス ---


def _client():
    return EmbedClient("http://localhost:9092")


def test_embed_empty_texts_returns_empty():
    assert _client().embed([]) == []


@patch("nugget_rag.http_util.time.sleep")
def test_embed_url_error_raises(mock_sleep):
    from nugget_rag.embedder import EmbedError

    with patch("nugget_rag.embedder.urlopen", side_effect=URLError("refused")):
        with pytest.raises(EmbedError, match="failed after"):
            _client().embed(["hello"])


@patch("nugget_rag.http_util.time.sleep")
def test_embed_http_error_raises(mock_sleep):
    from nugget_rag.embedder import EmbedError

    err = HTTPError("http://x", 500, "Server Error", {}, None)
    with patch("nugget_rag.embedder.urlopen", side_effect=err):
        with pytest.raises(EmbedError, match="500"):
            _client().embed(["hello"])


def test_embed_unknown_key_raises_embed_error_with_detail():
    """Response with neither 'vectors' nor 'embeddings' raises EmbedError with key list."""
    from nugget_rag.embedder import EmbedError

    with patch("nugget_rag.embedder.urlopen", _make_cm_mock(b'{"data": [[1.0, 2.0]]}')):
        with pytest.raises(EmbedError, match="'vectors' or 'embeddings'"):
            _client().embed(["hello"])


def test_embed_embeddings_key_fallback_succeeds():
    """Response with 'embeddings' key (legacy schema) is accepted transparently."""
    with patch("nugget_rag.embedder.urlopen", _make_cm_mock(b'{"embeddings": [[0.1, 0.2]]}')):
        result = _client().embed(["hello"])
    assert result == [[0.1, 0.2]]


def test_embed_count_mismatch_raises_embed_error():
    """Mismatched vector count raises EmbedError with a descriptive message."""
    from nugget_rag.embedder import EmbedError

    with patch(
        "nugget_rag.embedder.urlopen", _make_cm_mock(b'{"vectors": [[0.1, 0.2], [0.3, 0.4]]}')
    ):
        # Sending 1 text but receiving 2 vectors should raise
        with pytest.raises(EmbedError, match="mismatch"):
            _client().embed(["only one text"])


def test_embed_empty_vectors_reports_count_mismatch_not_missing_key():
    """`{"vectors": []}` for a non-empty batch is a count mismatch, not a missing key (#329)."""
    from nugget_rag.embedder import EmbedError

    with patch("nugget_rag.embedder.urlopen", _make_cm_mock(b'{"vectors": []}')):
        with pytest.raises(EmbedError) as excinfo:
            _client().embed(["hello"])
    assert "Embedding count mismatch: sent 1 texts, got 0 vectors" in str(excinfo.value)
    assert "key in response" not in str(excinfo.value)


def test_embed_vectors_key_takes_precedence_over_embeddings_even_if_empty():
    """When both keys exist, 'vectors' wins even if empty (-> count mismatch) (#329)."""
    from nugget_rag.embedder import EmbedError

    body = b'{"vectors": [], "embeddings": [[0.1]]}'
    with patch("nugget_rag.embedder.urlopen", _make_cm_mock(body)):
        with pytest.raises(EmbedError, match="count mismatch: sent 1 texts, got 0 vectors"):
            _client().embed(["hello"])


@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        pytest.param(DEEP_JSON, id="deep-json"),
        pytest.param(b"[" + b"1" * 5000 + b"]", id="long-integer"),
    ],
)
def test_embed_invalid_json_raises(body):
    with patch("nugget_rag.embedder.urlopen", _make_cm_mock(body)) as mock_open:
        with pytest.raises(EmbedError, match="response format"):
            _client().embed(["hello"])
    mock_open.assert_called_once()


def test_embed_request_value_error_is_not_a_response_error():
    with patch("nugget_rag.embedder.urlopen", side_effect=ValueError("invalid request")):
        with pytest.raises(ValueError, match="invalid request"):
            _client().embed(["hello"])


def test_embed_success_returns_vectors():
    with patch(
        "nugget_rag.embedder.urlopen", _make_cm_mock(b'{"vectors": [[0.1, 0.2], [0.3, 0.4]]}')
    ):
        result = _client().embed(["text1", "text2"])
    assert result == [[0.1, 0.2], [0.3, 0.4]]


def test_cosine_identical():
    v = [1.0, 0.0, 0.0]
    assert cosine_similarity(v, v) == 1.0


def test_cosine_orthogonal():
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0


def test_cosine_zero_vector():
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0


def test_embed_scores_length():
    query_vec = [1.0, 0.0]
    sent_vecs = [[0.5, 0.5], [1.0, 0.0], [0.0, 1.0]]
    scores = embed_scores(query_vec, sent_vecs)
    assert len(scores) == 3


def test_embed_scores_ranking():
    query_vec = [1.0, 0.0]
    sent_vecs = [[0.0, 1.0], [1.0, 0.0]]  # second is identical to query
    scores = embed_scores(query_vec, sent_vecs)
    assert scores[1] > scores[0]


def test_top_nuggets_with_vectors():
    sentences = [
        "KV cache reuse reduces inference cost.",
        "Diffusion models generate images.",
        "KV caching is essential for transformer efficiency.",
    ]

    # KV sentences are close to the query vector
    result = top_nuggets(
        "KV cache reuse",
        sentences,
        top_k=2,
        embed_weight=0.8,
        query_vec=[1.0, 0.0, 0.0],
        sent_vecs=[[0.9, 0.1, 0.0], [0.0, 1.0, 0.0], [0.8, 0.1, 0.1]],
    )
    assert len(result) == 2
    # Both KV-related sentences should win
    assert all("KV" in r or "kv" in r.lower() for r in result)


# --- バッチ分割テスト (MAX_BATCH_SIZE) ---


@patch("nugget_rag.embedder.urlopen")
def test_embed_splits_large_batch(mock_open):
    """texts > MAX_BATCH_SIZE のとき urlopen が複数回呼ばれる。"""

    def raw_side_effect(req, timeout):
        batch_size = len(_json.loads(req.data)["texts"])
        return _json.dumps({"vectors": [[0.1, 0.2]] * batch_size}).encode()

    mock_open.side_effect = _cm_side_effect(raw_side_effect)

    n = MAX_BATCH_SIZE + 10
    vecs = _client().embed(["text"] * n)
    assert len(vecs) == n
    assert mock_open.call_count == 2  # 256 + 10


@patch("nugget_rag.embedder.urlopen")
def test_embed_exact_batch_size_single_call(mock_open):
    """texts == MAX_BATCH_SIZE のとき urlopen は 1 回だけ。"""
    data = _json.dumps({"vectors": [[0.0]] * MAX_BATCH_SIZE}).encode()
    mock_open.side_effect = _cm_side_effect(lambda req, timeout: data)
    vecs = _client().embed(["t"] * MAX_BATCH_SIZE)
    assert len(vecs) == MAX_BATCH_SIZE
    assert mock_open.call_count == 1


@patch("nugget_rag.embedder.urlopen")
def test_embed_batch_preserves_order(mock_open):
    """複数バッチでもベクトルの順序が保たれる。"""
    call_idx = [0]

    def raw_side_effect(req, timeout):
        batch = _json.loads(req.data)["texts"]
        vecs = [[float(i + call_idx[0] * MAX_BATCH_SIZE)] for i in range(len(batch))]
        call_idx[0] += 1
        return _json.dumps({"vectors": vecs}).encode()

    mock_open.side_effect = _cm_side_effect(raw_side_effect)
    n = MAX_BATCH_SIZE + 5
    vecs = _client().embed(["t"] * n)
    assert len(vecs) == n
    for i, v in enumerate(vecs):
        assert v == [float(i)]


# --- リトライテスト (max_retries) ---


def _retry_client(max_retries=3, backoff=0.0):
    return EmbedClient("http://localhost:9092", max_retries=max_retries, retry_backoff=backoff)


def _ok_response(n=1):
    data = _json.dumps({"vectors": [[0.1]] * n}).encode()
    resp = MagicMock()
    resp.read.return_value = data
    cm = MagicMock()
    cm.__enter__ = MagicMock(return_value=resp)
    cm.__exit__ = MagicMock(return_value=False)
    return cm


@patch("nugget_rag.http_util.time.sleep")
@patch("nugget_rag.embedder.urlopen")
def test_retry_succeeds_on_second_attempt(mock_open, mock_sleep):
    """1 回目 URLError → 2 回目成功 → ベクトルが返る。"""
    mock_open.side_effect = [URLError("transient"), _ok_response()]
    vecs = _retry_client(max_retries=3).embed(["t"])
    assert vecs == [[0.1]]
    assert mock_open.call_count == 2


@patch("nugget_rag.http_util.time.sleep")
@patch("nugget_rag.embedder.urlopen")
def test_retry_exhausted_raises_embed_error(mock_open, mock_sleep):
    """max_retries 回すべて URLError → EmbedError。"""
    from nugget_rag.embedder import EmbedError

    mock_open.side_effect = URLError("down")
    with pytest.raises(EmbedError, match="retries"):
        _retry_client(max_retries=2, backoff=0.0).embed(["t"])
    assert mock_open.call_count == 3  # 初回 + 2 回リトライ


@patch("nugget_rag.http_util.time.sleep")
@patch("nugget_rag.embedder.urlopen")
def test_retry_4xx_does_not_retry(mock_open, mock_sleep):
    """4xx HTTPError はリトライせず即 EmbedError。"""
    from nugget_rag.embedder import EmbedError

    exc = HTTPError(url=None, code=401, msg="Unauthorized", hdrs=None, fp=None)  # type: ignore[arg-type]
    mock_open.side_effect = exc
    with pytest.raises(EmbedError, match="401"):
        _retry_client(max_retries=3).embed(["t"])
    assert mock_open.call_count == 1


@patch("nugget_rag.http_util.time.sleep")
@patch("nugget_rag.embedder.urlopen")
def test_retry_5xx_retries(mock_open, mock_sleep):
    """5xx HTTPError はリトライする。"""
    from nugget_rag.embedder import EmbedError

    exc = HTTPError(url=None, code=503, msg="Service Unavailable", hdrs=None, fp=None)  # type: ignore[arg-type]
    mock_open.side_effect = [exc, exc, exc]
    with pytest.raises(EmbedError):
        _retry_client(max_retries=2, backoff=0.0).embed(["t"])
    assert mock_open.call_count == 3


@patch("nugget_rag.http_util.time.sleep")
@patch("nugget_rag.embedder.urlopen")
def test_retry_5xx_closes_response_before_retry(mock_open, mock_sleep):
    """5xx HTTPError のレスポンスボディはリトライ前に close される (#141)。"""
    from nugget_rag.embedder import EmbedError

    excs = [
        HTTPError(url=None, code=503, msg="Service Unavailable", hdrs=None, fp=None)  # type: ignore[arg-type]
        for _ in range(3)
    ]
    close_mocks = []
    for exc in excs:
        exc.close = MagicMock()  # type: ignore[method-assign]
        close_mocks.append(exc.close)
    mock_open.side_effect = excs
    with pytest.raises(EmbedError):
        _retry_client(max_retries=2, backoff=0.0).embed(["t"])
    for close_mock in close_mocks:
        close_mock.assert_called_once()


@patch("nugget_rag.http_util.time.sleep")
@patch("nugget_rag.embedder.urlopen")
def test_retry_max_retries_zero_no_retry(mock_open, mock_sleep):
    """max_retries=0 → リトライなし、1 回のみ試行。"""
    from nugget_rag.embedder import EmbedError

    mock_open.side_effect = URLError("down")
    with pytest.raises(EmbedError):
        _retry_client(max_retries=0).embed(["t"])
    assert mock_open.call_count == 1


@patch("nugget_rag.http_util.time.sleep")
@patch("nugget_rag.embedder.urlopen")
def test_retry_backoff_called(mock_open, mock_sleep):
    """リトライ間に time.sleep が backoff * 2^attempt で呼ばれる。"""
    mock_open.side_effect = [URLError("err"), URLError("err"), _ok_response()]
    _retry_client(max_retries=3, backoff=1.0).embed(["t"])
    assert mock_sleep.call_count == 2
    mock_sleep.assert_any_call(1.0)  # attempt 0: 1.0 * 2^0
    mock_sleep.assert_any_call(2.0)  # attempt 1: 1.0 * 2^1


# --- read() 中の例外 / 非 dict レスポンス (#232) ---


def _read_raises_cm(exc: BaseException) -> MagicMock:
    resp = MagicMock()
    resp.read.side_effect = exc
    cm = MagicMock()
    cm.__enter__ = MagicMock(return_value=resp)
    cm.__exit__ = MagicMock(return_value=False)
    return cm


@patch("nugget_rag.http_util.time.sleep")
@patch("nugget_rag.embedder.urlopen")
def test_read_timeout_exhausted_raises_embed_error(mock_open, mock_sleep):
    from nugget_rag.embedder import EmbedError

    mock_open.side_effect = lambda *a, **k: _read_raises_cm(TimeoutError("read timed out"))
    with pytest.raises(EmbedError, match="failed after"):
        EmbedClient("http://localhost:9092", max_retries=2).embed(["a"])
    assert mock_open.call_count == 3


@patch("nugget_rag.http_util.time.sleep")
@patch("nugget_rag.embedder.urlopen")
def test_read_ssl_error_exhausted_raises_embed_error(mock_open, mock_sleep):
    """read() 中の ssl.SSLError は他の read エラーと同じく再試行し、使い切ったら EmbedError。"""
    import ssl

    from nugget_rag.embedder import EmbedError

    mock_open.side_effect = lambda *a, **k: _read_raises_cm(ssl.SSLError("read failed"))
    with pytest.raises(EmbedError, match="failed after 2 retries"):
        EmbedClient("http://localhost:9092", max_retries=2).embed(["a"])
    assert mock_open.call_count == 3
    assert mock_sleep.call_count == 2


@patch("nugget_rag.http_util.time.sleep")
@patch("nugget_rag.embedder.urlopen")
def test_read_incomplete_retries_then_succeeds(mock_open, mock_sleep):
    import http.client

    ok = _make_cm_mock(_json.dumps({"vectors": [[0.1]]}).encode()).return_value
    mock_open.side_effect = [_read_raises_cm(http.client.IncompleteRead(b"x")), ok]
    assert EmbedClient("http://localhost:9092").embed(["a"]) == [[0.1]]
    assert mock_open.call_count == 2


@pytest.mark.parametrize("payload", [b"[]", b"null"])
@patch("nugget_rag.embedder.urlopen")
def test_non_dict_json_raises_embed_error(mock_open, payload):
    from nugget_rag.embedder import EmbedError

    mock_open.return_value = _make_cm_mock(payload).return_value
    with pytest.raises(EmbedError, match="Unexpected"):
        EmbedClient("http://localhost:9092").embed(["a"])


@patch("nugget_rag.embedder.urlopen")
def test_invalid_utf8_response_raises_embed_error(mock_open):
    mock_open.return_value = _make_cm_mock(b'{"vectors": "\xff\xfe"}').return_value
    with pytest.raises(EmbedError, match="Unexpected"):
        EmbedClient("http://localhost:9092").embed(["a"])


@pytest.mark.parametrize("vecs", [5, "abc", {"a": 1}])
@patch("nugget_rag.embedder.urlopen")
def test_non_list_vectors_raises_embed_error(mock_open, vecs):
    mock_open.return_value = _make_cm_mock(_json.dumps({"vectors": vecs}).encode()).return_value
    with pytest.raises(EmbedError, match="Unexpected"):
        EmbedClient("http://localhost:9092").embed(["a"])


@pytest.mark.parametrize(
    "body",
    [
        b'{"vectors": [null]}',
        b'{"vectors": [["a"]]}',
        b'{"vectors": [[]]}',
        b'{"vectors": [[true]]}',
        b'{"vectors": [[NaN]]}',
        b'{"vectors": [[Infinity]]}',
        b'{"vectors": [[0.1, null]]}',
        b'{"vectors": [1.0]}',
        b'{"embeddings": [[]]}',
        b'{"vectors": [[1' + b"0" * 400 + b"]]}",  # int too large for float (cosine would overflow)
        b'{"vectors": [[-1' + b"0" * 400 + b"]]}",
        b'{"vectors": [[1e999]]}',
    ],
)
@patch("nugget_rag.http_util.time.sleep")
@patch("nugget_rag.embedder.urlopen")
def test_malformed_vector_elements_raise_embed_error_without_retry(mock_open, mock_sleep, body):
    """#326: each vector must be a non-empty list of finite numbers; no retry, no value echo."""
    mock_open.return_value = _make_cm_mock(body).return_value
    with pytest.raises(EmbedError, match="vector 0") as ei:
        EmbedClient("http://localhost:9092").embed(["a"])
    assert mock_open.call_count == 1
    mock_sleep.assert_not_called()
    assert "Infinity" not in str(ei.value) and "'a'" not in str(ei.value)
    assert "0" * 50 not in str(ei.value)


@pytest.mark.parametrize(
    "bad",
    [
        10**200,
        -(10**200),
        1e200,
        -1e200,
        1.5e100,
        10**101,
        10**400,  # float() would raise OverflowError
    ],
)
def test_validate_vectors_rejects_too_large_values_without_echo(bad):
    """Values whose square could overflow in cosine_similarity are rejected (position/type only)."""
    from nugget_rag.embedder import validate_vectors

    with pytest.raises(EmbedError, match="vector 1 element 0") as ei:
        validate_vectors([[0.1], [bad, 1]])
    assert str(bad)[:12] not in str(ei.value)
    assert "int" in str(ei.value) or "float" in str(ei.value)


def test_validate_vectors_accepts_values_at_limit_and_cosine_is_finite():
    """Accepted vectors give a finite cosine, even at the bound and at a large dimension."""
    import math

    from nugget_rag.embedder import MAX_ABS_ELEMENT, validate_vectors

    dim = 100_000
    vecs = [[MAX_ABS_ELEMENT] * dim, [-MAX_ABS_ELEMENT] * dim, [int(MAX_ABS_ELEMENT)] * dim]
    validate_vectors(vecs)
    for a in vecs:
        for b in vecs:
            assert math.isfinite(cosine_similarity(a, b))
    assert cosine_similarity(vecs[0], vecs[0]) == pytest.approx(1.0)


def test_validate_vectors_rejects_just_over_limit():
    from nugget_rag.embedder import MAX_ABS_ELEMENT, validate_vectors

    with pytest.raises(EmbedError, match="vector 0 element 0"):
        validate_vectors([[MAX_ABS_ELEMENT * 1.0000001]])


@patch("nugget_rag.embedder.urlopen")
def test_embed_oversized_value_raises_embed_error(mock_open):
    mock_open.return_value = _make_cm_mock(b'{"vectors": [[1e200, 1]]}').return_value
    with pytest.raises(EmbedError, match="vector 0 element 0"):
        EmbedClient("http://localhost:9092").embed(["a"])


def test_embed_vectors_null_message_names_vectors_type_not_missing_key():
    """`"vectors": null` with 'embeddings' present: keys exist, so the error is about type (no fallback)."""
    body = b'{"vectors": null, "embeddings": [[0.1]]}'
    with patch("nugget_rag.embedder.urlopen", _make_cm_mock(body)):
        with pytest.raises(EmbedError) as ei:
            _client().embed(["hello"])
    msg = str(ei.value)
    assert "'vectors' must be a list, got NoneType" in msg
    assert "Expected 'vectors' or 'embeddings' key" not in msg


def test_embed_embeddings_null_message_names_embeddings_type():
    with patch("nugget_rag.embedder.urlopen", _make_cm_mock(b'{"embeddings": null}')):
        with pytest.raises(EmbedError, match="'embeddings' must be a list, got NoneType"):
            _client().embed(["hello"])


@patch("nugget_rag.embedder.urlopen")
def test_well_formed_vectors_still_accepted(mock_open):
    mock_open.return_value = _make_cm_mock(
        b'{"vectors": [[1, 0.5, -2.0e-3], [0, 0, 1]]}'
    ).return_value
    assert EmbedClient("http://localhost:9092").embed(["a", "b"]) == [[1, 0.5, -2.0e-3], [0, 0, 1]]


# --- 平文 http:// + 非ループバックでの X-API-Key 警告 (#245) ---


def _embed_with_key(url, key, monkeypatch):
    if key is None:
        monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    else:
        monkeypatch.setenv("EMBEDDING_API_KEY", key)
    with patch("nugget_rag.embedder.urlopen", _make_cm_mock(b'{"vectors": [[0.1]]}')):
        EmbedClient(url).embed(["a"])


@pytest.mark.parametrize(
    "url",
    [
        "http://embed.example.com:9092",
        "http://10.0.0.5:9092",
        "http://localhost.example.com",
    ],
)
def test_plain_http_non_loopback_with_key_warns(url, monkeypatch, capsys):
    _embed_with_key(url, "dummy-key", monkeypatch)
    err = capsys.readouterr().err
    assert "[WARN]" in err
    assert "X-API-Key" in err
    assert "dummy-key" not in err


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:9092",
        "http://LOCALHOST:9092",
        "http://127.0.0.1:9092",
        "http://127.1.2.3:9092",
        "http://[::1]:9092",
        "https://embed.example.com",
    ],
)
def test_loopback_or_https_with_key_does_not_warn(url, monkeypatch, capsys):
    _embed_with_key(url, "dummy-key", monkeypatch)
    assert capsys.readouterr().err == ""


def test_plain_http_non_loopback_without_key_does_not_warn(monkeypatch, capsys):
    _embed_with_key("http://embed.example.com", None, monkeypatch)
    assert capsys.readouterr().err == ""


def test_plain_http_warning_emitted_once_per_client(monkeypatch, capsys):
    monkeypatch.setenv("EMBEDDING_API_KEY", "dummy-key")
    client = EmbedClient("http://embed.example.com")
    with patch("nugget_rag.embedder.urlopen", _make_cm_mock(b'{"vectors": [[0.1]]}')):
        client.embed(["a"])
        client.embed(["b"])
    assert capsys.readouterr().err.count("[WARN]") == 1


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://LOCALHOST", False),
        ("http://127.1.2.3", False),
        ("http://[::1]", False),
        ("http://user:pw@127.0.0.1", False),
        ("http://[::ffff:127.0.0.1]", False),
        ("http://localhost.", False),
        ("http://foo.localhost", False),
        ("http://127.0.0.1@evil.com", True),
        ("http://localhost.example.com", True),
        ("http://10.0.0.5", True),
        ("https://10.0.0.5", False),
        ("https://embed.example.com", False),
    ],
)
def test_is_plain_http_remote(url, expected):
    assert _is_plain_http_remote(url) is expected


# --- 408/429 の再試行と Retry-After (#284) ---


def _http_err(code, retry_after=None):
    from email.message import Message

    hdrs = Message()
    if retry_after is not None:
        hdrs["Retry-After"] = retry_after
    return HTTPError(url=None, code=code, msg="err", hdrs=hdrs, fp=None)  # type: ignore[arg-type]


@pytest.mark.parametrize("code", [408, 429])
@patch("nugget_rag.http_util.time.sleep")
@patch("nugget_rag.embedder.urlopen")
def test_retry_408_429_then_success(mock_open, mock_sleep, code):
    mock_open.side_effect = [_http_err(code), _ok_response()]
    assert _retry_client(max_retries=3).embed(["t"]) == [[0.1]]
    assert mock_open.call_count == 2


@patch("nugget_rag.http_util.time.sleep")
@patch("nugget_rag.embedder.urlopen")
def test_retry_404_fails_immediately(mock_open, mock_sleep):
    from nugget_rag.embedder import EmbedError

    mock_open.side_effect = _http_err(404)
    with pytest.raises(EmbedError, match="404"):
        _retry_client(max_retries=3).embed(["t"])
    assert mock_open.call_count == 1
    mock_sleep.assert_not_called()


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("7", 7),
        ("999", 30),
        ("abc", 0.5),
        ("-3", 0.5),
        ("1.5", 0.5),
        (None, 0.5),
        ("9" * 5000, 0.5),
    ],
)
@patch("nugget_rag.http_util.time.sleep")
@patch("nugget_rag.embedder.urlopen")
def test_retry_after_is_capped_and_invalid_ignored(mock_open, mock_sleep, header, expected):
    mock_open.side_effect = [_http_err(429, header), _ok_response()]
    _retry_client(max_retries=3, backoff=0.5).embed(["t"])
    assert [c.args[0] for c in mock_sleep.call_args_list] == [expected]


# --- API キーの制御文字/非 ASCII はキー値を含まない EmbedError で止める (#303) ---


@pytest.mark.parametrize(
    "key",
    [
        "dummy-key-1234\r",
        "dummy-key-1234\r\n",
        "dummy-key-1234\n",
        "dummy-\tkey-1234",
        "dummy-key-1234\x7f",
        "dummy-key-1234é",
        "dummy-key-1234あ",
    ],
)
def test_api_key_with_control_or_non_ascii_chars_raises_without_leaking_key(key, monkeypatch):
    monkeypatch.setenv("EMBEDDING_API_KEY", key)
    with patch("nugget_rag.embedder.urlopen") as mock_open:
        with pytest.raises(EmbedError) as excinfo:
            EmbedClient("http://127.0.0.1:9").embed(["a"])
    mock_open.assert_not_called()
    msg = str(excinfo.value)
    assert "dummy-key-1234" not in msg
    assert "dummy" not in msg
    assert "API key" in msg
    assert excinfo.value.__cause__ is None


def test_api_key_clean_value_still_accepted(monkeypatch):
    _embed_with_key("http://127.0.0.1:9", "dummy-key-1234", monkeypatch)


# --- 応答サイズ上限 (#271) ---


def _padded_json(total: int) -> bytes:
    """Valid JSON response padded with trailing whitespace to exactly ``total`` bytes."""
    base = b'{"vectors": [[0.0]]}'
    return base + b" " * (total - len(base))


@patch("nugget_rag.http_util.time.sleep")
@patch("nugget_rag.embedder.urlopen")
def test_oversized_response_raises_embed_error_without_retry(mock_open, mock_sleep):
    cm = _make_cm_mock(b"x" * (MAX_RESPONSE_BYTES + 1))
    mock_open.return_value = cm.return_value
    with pytest.raises(EmbedError, match="exceeds") as ei:
        _retry_client().embed(["a"])
    assert mock_open.call_count == 1
    mock_sleep.assert_not_called()
    assert "example" not in str(ei.value)
    cm.return_value.__enter__.return_value.read.assert_called_once_with(MAX_RESPONSE_BYTES + 1)


@patch("nugget_rag.embedder.urlopen")
def test_response_at_size_limit_is_accepted(mock_open):
    mock_open.return_value = _make_cm_mock(_padded_json(MAX_RESPONSE_BYTES)).return_value
    assert EmbedClient("http://localhost:9092").embed(["a"]) == [[0.0]]


@patch("nugget_rag.http_util.time.sleep")
@patch("nugget_rag.embedder.urlopen")
def test_truncated_body_retries_like_incomplete_read(mock_open, mock_sleep):
    """read(amt) には IncompleteRead が出ないため、Content-Length 不足を自前で再試行扱いにする。"""
    short = MagicMock()
    short.read.return_value = b'{"vectors"'
    short.headers.get.return_value = "100"
    cm = MagicMock()
    cm.__enter__ = MagicMock(return_value=short)
    cm.__exit__ = MagicMock(return_value=False)
    ok = _ok_response()
    mock_open.side_effect = [cm, ok]
    assert _retry_client().embed(["a"]) == [[0.1]]
    assert mock_open.call_count == 2


# --- loopback targets bypass HTTP(S)_PROXY (X-API-Key must not reach a proxy) ---


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://localhost:9092", True),
        ("http://api.localhost:9092", True),
        ("http://127.0.0.1:9092", True),
        ("https://[::1]:9092", True),
        ("http://[::ffff:127.0.0.1]:9092", True),
        ("http://192.0.2.10:9092", False),
        ("https://embed.example.com", False),
        ("http://localhost.example.com", False),
    ],
)
def test_is_loopback_url(url, expected):
    from nugget_rag.embedder import _is_loopback_url

    assert _is_loopback_url(url) is expected


def test_direct_opener_ignores_proxy_env(monkeypatch):
    """HTTP_PROXY set, NO_PROXY unset: the loopback opener has no proxy handler at all.

    An empty ProxyHandler suppresses build_opener's env-derived default and, having no
    proxies, registers no http_open/https_open of its own.
    """
    from urllib.request import ProxyHandler

    from nugget_rag.http_util import urlopen_direct

    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:3128")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:3128")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    assert not [h for h in urlopen_direct.__self__.handlers if isinstance(h, ProxyHandler)]


@pytest.mark.parametrize("url", ["http://localhost:9092", "http://127.0.0.1:9092"])
def test_loopback_embed_uses_proxyless_opener(monkeypatch, url):
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:3128")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.setenv("EMBEDDING_API_KEY", "k")
    with (
        patch("nugget_rag.embedder.urlopen_direct", _make_cm_mock(b'{"vectors": [[0.1]]}')) as d,
        patch("nugget_rag.embedder._proxied_urlopen") as p,
    ):
        assert EmbedClient(url, max_retries=0).embed(["a"]) == [[0.1]]
    assert d.call_count == 1
    p.assert_not_called()


def test_non_loopback_embed_keeps_proxy_opener(monkeypatch):
    monkeypatch.setenv("EMBEDDING_API_KEY", "k")
    with (
        patch("nugget_rag.embedder.urlopen_direct") as d,
        patch("nugget_rag.embedder._proxied_urlopen", _make_cm_mock(b'{"vectors": [[0.1]]}')) as p,
    ):
        assert EmbedClient("https://embed.example.com", max_retries=0).embed(["a"]) == [[0.1]]
    assert p.call_count == 1
    d.assert_not_called()


def test_shared_urlopen_unchanged_for_fetch_papers():
    """fetch_papers keeps the env-proxy-aware opener: its urlopen is http_util.urlopen,
    not the proxy-less one."""
    import pathlib

    from nugget_rag import http_util

    path = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "fetch_papers.py"
    assert "urlopen_direct" not in path.read_text(encoding="utf-8")
    assert http_util.urlopen is not http_util.urlopen_direct
