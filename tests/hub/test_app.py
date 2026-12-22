"""The hub over HTTP: docs/hub/PROTOCOL.md, endpoint by endpoint."""

import base64
import gzip
import hashlib
import http.client
import json
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import peewee as pw
import pytest
import uvicorn
from fastapi.testclient import TestClient

from promptkeep.hub import derive, store
from promptkeep.hub.app import create_app
from promptkeep.hub.models import Blob, Record, Session

SESSION = "11111111-2222-4333-8444-555555555555"
LAPTOP = "aaaaaaaa-0000-4000-8000-000000000001"
PNG = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 8
SHA = hashlib.sha256(PNG).hexdigest()

# Small caps, so the tests can go over them.
LIMITS = store.Limits(max_file_bytes=100_000, max_request_bytes=200_000)


@pytest.fixture
def hub(tmp_path):
    """An open hub with two identities."""
    store.open_hub(tmp_path / "hub")
    store.add_identity("ann", "Ann")
    store.add_identity("ben", "Ben")
    yield tmp_path / "hub"
    store.close_hub()


@pytest.fixture
def client(hub):
    """An HTTP client for a hub with small limits."""
    with TestClient(create_app(LIMITS)) as client:
        yield client


def bearer(token):
    """The header a token travels in."""
    return {"Authorization": f"Bearer {token}"}


def ingest_token(slug, device_id=LAPTOP):
    """Headers of a device paired with an identity."""
    device = {"id": device_id, "name": "MacBook"}
    return bearer(store.pair(store.new_pairing_code(slug), device).token)


def read_token(slug):
    """Headers of a read token."""
    return bearer(store.mint_token("read", slug))


def admin_token():
    """Headers of an admin token."""
    return bearer(store.mint_token("admin"))


def batch(*texts, start=0, session=SESSION, path="main.jsonl"):
    """An ingest payload whose lines sit one after another from ``start``."""
    lines = []
    for text in texts:
        lines.append({"offset": start, "text": text})
        start += len(text.encode("utf-8", "surrogatepass")) + 1
    about = {"id": session, "cwd": "/work", "project": "-work", "entrypoint": "cli"}
    return {"session": about, "file": {"path": path, "epoch": 0}, "lines": lines}


def file_headers(data=PNG, session=SESSION, **changes):
    """The headers of a file upload."""
    about = base64.urlsafe_b64encode(json.dumps({"id": session, "cwd": "/w"}).encode()).decode()
    headers = {
        "X-Promptkeep-Sha256": hashlib.sha256(data).hexdigest(),
        "X-Promptkeep-Session": about.rstrip("="),
        "Content-Type": "application/octet-stream",
        **changes,
    }
    return {name: value for name, value in headers.items() if value is not None}


def key_of(slug, session=SESSION):
    """The hub's key for an identity's session."""
    return Session.get(identity=store._identity(slug), session_id=session).key


def assert_error(response, status, slug):
    """An error answer: the right status and exactly the documented shape."""
    assert (response.status_code, response.json()["error"]) == (status, slug), response.text
    assert set(response.json()) == {"error", "detail"}


def user_line(text, **extra):
    """A transcript line of a person typing."""
    record = {
        "type": "user",
        "uuid": hashlib.md5(text.encode()).hexdigest(),
        "sessionId": SESSION,
        "timestamp": "2026-01-02T03:04:05.000Z",
        "message": {"role": "user", "content": text},
    }
    return json.dumps({**record, **extra})


class TestPairing:
    """POST /v1/pair, the one endpoint without a token."""

    def test_pairing_then_whoami(self, client):
        """The token works at once and says who it is."""
        device = {"id": LAPTOP, "name": "MacBook", "os_user": "ann", "platform": "darwin"}
        code = store.new_pairing_code("ann")
        response = client.post("/v1/pair", json={"code": code.lower(), "device": device})
        answer = response.json()
        token = answer.pop("token")
        assert answer == {"identity": "ann", "name": "Ann", "device": "MacBook"}
        assert client.get("/v1/whoami", headers=bearer(token)).json() == {
            **answer,
            "scope": "ingest",
            "limits": {"max_file_bytes": 100_000, "max_request_bytes": 200_000},
        }

    def test_failures_are_uniform_and_limited(self, client):
        """Ten a minute; then even the right code waits, or guessing would still pay."""
        device = {"id": LAPTOP, "name": "MacBook"}
        good = store.new_pairing_code("ann")
        for number in range(9):
            code = f"AAAA-AAA{number}"
            assert_error(
                client.post("/v1/pair", json={"code": code, "device": device}), 403, "invalid_code"
            )

        # A success in between doesn't use up an attempt.
        other = store.new_pairing_code("ben")
        assert client.post("/v1/pair", json={"code": other, "device": device}).status_code == 200
        assert_error(
            client.post("/v1/pair", json={"code": 5, "device": device}), 403, "invalid_code"
        )
        assert_error(
            client.post("/v1/pair", json={"code": good, "device": device}), 429, "too_many_attempts"
        )

    def test_the_limit_holds_under_a_burst(self, client):
        """Concurrent guesses are counted before they are judged."""
        body = {"code": "AAAA-AAAA", "device": {"id": LAPTOP, "name": "M"}}
        with ThreadPoolExecutor(8) as pool:
            answers = list(pool.map(lambda _: client.post("/v1/pair", json=body), range(24)))
        assert sorted(answer.status_code for answer in answers) == [403] * 10 + [429] * 14

    @pytest.mark.parametrize("body", [b"", b"[]", b"{", b'"x"', b"[" * 50_000, b"\xff", b"{}"])
    def test_nonsense(self, client, body):
        """Anything may arrive at an open endpoint."""
        assert client.post("/v1/pair", content=body).status_code == 400

    def test_a_large_body(self, client):
        """An anonymous caller doesn't get to send megabytes."""
        assert_error(client.post("/v1/pair", content=b" " * 70_000), 413, "too_large")


class TestScopes:
    """Who may call what."""

    READS = [
        "/v1/identities",
        "/v1/sessions",
        "/v1/prompts",
        "/v1/sessions/{key}",
        "/v1/sessions/{key}/messages",
        "/v1/sessions/{key}/raw?path=main.jsonl",
        "/v1/blobs/{sha}?session={key}",
    ]

    def fill(self, client):
        """One session of ann's with an image in it; returns its key."""
        line = json.dumps({"type": "user", "x": {"data": base64.b64encode(PNG).decode()}})
        response = client.post("/v1/ingest", json=batch(line), headers=ingest_token("ann"))
        assert response.json() == {"stored": 1, "duplicates": 0}
        return key_of("ann")

    @pytest.mark.parametrize(
        "headers", [{}, {"Authorization": "Bearer pkh_x"}, {"Authorization": "x"}]
    )
    def test_no_token_no_answer(self, client, headers):
        """401 everywhere, before the body is looked at."""
        for url in (*self.READS, "/v1/whoami"):
            assert_error(client.get(url, headers=headers), 401, "unauthorized")
        assert_error(client.post("/v1/ingest", content=b"{", headers=headers), 401, "unauthorized")
        put = client.put(f"/v1/sessions/{SESSION}/files/a", content=b"x", headers=headers)
        assert_error(put, 401, "unauthorized")
        assert_error(client.delete("/v1/sessions/x", headers=headers), 401, "unauthorized")
        assert_error(client.post("/v1/sessions/x/move", headers=headers), 401, "unauthorized")

    def test_reading(self, client):
        """The owner and an admin see it; to everyone else it doesn't exist."""
        key = self.fill(client)
        for template in self.READS:
            url = template.format(key=key, sha=SHA)
            assert client.get(url, headers=read_token("ann")).status_code == 200, url
            assert client.get(url, headers=admin_token()).status_code == 200, url
            assert_error(client.get(url, headers=ingest_token("ann")), 404, "not_found")
            if "{key}" in template:
                assert_error(client.get(url, headers=read_token("ben")), 404, "not_found")

        # Listings simply leave it out, also when asked for by name.
        for url in ("/v1/sessions", "/v1/sessions?identity=ann", "/v1/prompts?identity=ann"):
            assert client.get(url, headers=read_token("ben")).json()["items"] == []
        assert "ann" not in client.get("/v1/identities", headers=read_token("ben")).text

    def test_a_missing_session_and_a_hidden_one_look_the_same(self, client):
        """The 404 must not confirm that a key exists."""
        key, ben = self.fill(client), read_token("ben")
        for template in self.READS[3:]:
            hidden = client.get(template.format(key=key, sha=SHA), headers=ben)
            missing = client.get(template.format(key="0" * 16, sha=SHA), headers=ben)
            assert (hidden.status_code, hidden.content) == (missing.status_code, missing.content)

    def test_writing(self, client):
        """Only an ingest token writes; only an admin rearranges."""
        key = self.fill(client)
        for headers in (read_token("ann"), admin_token()):
            assert_error(
                client.post("/v1/ingest", json=batch("x"), headers=headers), 403, "forbidden"
            )
            url = f"/v1/sessions/{SESSION}/files/a"
            put = client.put(url, content=PNG, headers={**file_headers(), **headers})
            assert_error(put, 403, "forbidden")
        for headers in (read_token("ann"), ingest_token("ann")):
            move = client.post(
                f"/v1/sessions/{key}/move", json={"identity": "ben"}, headers=headers
            )
            assert_error(move, 404, "not_found")
            assert_error(client.delete(f"/v1/sessions/{key}", headers=headers), 404, "not_found")
        assert key_of("ann") == key

    def test_whoami_for_an_admin(self, client):
        """An admin is nobody in particular."""
        answer = client.get("/v1/whoami", headers=admin_token()).json()
        assert (answer["scope"], answer["identity"], answer["device"]) == ("admin", None, None)


class TestIngest:
    """POST /v1/ingest."""

    def test_the_transcript_comes_back_byte_for_byte(self, client):
        """Whatever was in the file, in whatever batches, compressed or not."""
        lines = [
            user_line("héllo 🎈"),
            "not json",
            "",
            "nul \0 and \u2028",
            json.dumps(
                {"message": {"content": [{"source": {"data": base64.b64encode(PNG).decode()}}]}}
            ),
            json.dumps({"text": f"$pkblob:{SHA}$"}),
            '{"spacing" :  1.0, "escape": "\\u00e9\\/"}',
        ]
        headers = ingest_token("ann")
        first, rest = batch(*lines[:3]), batch(*lines)
        assert client.post("/v1/ingest", json=first, headers=headers).json()["stored"] == 3
        response = client.post(
            "/v1/ingest",
            content=gzip.compress(json.dumps(rest).encode()),
            headers={**headers, "Content-Encoding": "gzip"},
        )
        assert response.json() == {"stored": 4, "duplicates": 3}

        url = f"/v1/sessions/{key_of('ann')}/raw?path=main.jsonl"
        raw = client.get(url, headers=read_token("ann"))
        assert raw.content == "".join(line + "\n" for line in lines).encode()
        assert raw.headers["content-length"] == str(len(raw.content))
        assert Blob.select().count() == 1

    def test_a_lone_surrogate_survives_the_envelope(self, client):
        """Valid JSON, though not valid Unicode; never a 500, on the way in or out."""
        body = json.dumps(batch('{"type":"user","message":{"content":"x\ud800"}}'))
        headers = ingest_token("ann")
        assert client.post("/v1/ingest", content=body, headers=headers).json()["stored"] == 1
        key, reader = key_of("ann"), read_token("ann")
        for part in ("", "/messages"):
            assert client.get(f"/v1/sessions/{key}{part}", headers=reader).status_code == 200
        raw = client.get(f"/v1/sessions/{key}/raw", headers=reader).content
        assert raw.decode("utf-8", "surrogatepass").count("\ud800") == 1

    def test_conflict(self, client):
        """409, with the slug the client switches on."""
        headers = ingest_token("ann")
        client.post("/v1/ingest", json=batch("one"), headers=headers)
        assert_error(
            client.post("/v1/ingest", json=batch("two"), headers=headers), 409, "offset_conflict"
        )

    @pytest.mark.parametrize(
        ("body", "encoding", "status"),
        [
            (b"{", "", 400),
            (b"\xff\xfe", "", 400),
            (b"[" * 100_000, "", 400),
            (b'{"session":' + b"9" * 5000 + b"}", "", 400),
            (b"[]", "", 400),
            (b"not gzip", "gzip", 400),
            (b"", "gzip", 400),
            (gzip.compress(b"{}")[:-4], "gzip", 400),
            (gzip.compress(b"{}") + b"x", "gzip", 400),
            (b"{}", "br", 415),
        ],
    )
    def test_undecodable_bodies(self, client, body, encoding, status):
        """Refused in the documented shape."""
        headers = {**ingest_token("ann"), "Content-Encoding": encoding}
        response = client.post("/v1/ingest", content=body, headers=headers)
        assert response.status_code == status and set(response.json()) == {"error", "detail"}

    def test_the_limit_applies_to_what_arrives(self, client):
        """With a Content-Length or without, compressed or not."""
        headers = ingest_token("ann")
        large = json.dumps(batch("x" * 250_000)).encode()
        assert_error(client.post("/v1/ingest", content=large, headers=headers), 413, "too_large")
        pieces = (large[start : start + 1000] for start in range(0, len(large), 1000))
        assert_error(client.post("/v1/ingest", content=pieces, headers=headers), 413, "too_large")
        zipped = {**headers, "Content-Encoding": "gzip"}
        assert_error(
            client.post("/v1/ingest", content=gzip.compress(large), headers=zipped),
            413,
            "too_large",
        )

        # Exactly at the limit is fine, chunked too.
        room = LIMITS.max_request_bytes - len(json.dumps(batch("")))
        full = json.dumps(batch("x" * room)).encode()
        response = client.post("/v1/ingest", content=iter([full]), headers=headers)
        assert len(full) == LIMITS.max_request_bytes and response.json()["stored"] == 1

    def test_a_decompression_bomb(self, client, monkeypatch):
        """Half a gigabyte of zeros is refused without ever being unpacked."""
        packer = zlib.compressobj(9, wbits=31)
        bomb = b"".join(packer.compress(bytes(1 << 20)) for _ in range(190)) + packer.flush()
        assert len(bomb) < LIMITS.max_request_bytes
        produced = []
        real = zlib.decompressobj

        class Watched:
            """A decompressor that records how much it was allowed to produce."""

            def __init__(self, **options):
                """Wrap a real one."""
                self._real = real(**options)

            def __getattr__(self, name):
                """Everything but decompress goes straight through."""
                return getattr(self._real, name)

            def decompress(self, data, max_length):
                """Decompress and note the size."""
                piece = self._real.decompress(data, max_length)
                produced.append(len(piece))
                return piece

        monkeypatch.setattr("promptkeep.hub.app.zlib.decompressobj", Watched)
        headers = {**ingest_token("ann"), "Content-Encoding": "gzip"}
        assert_error(client.post("/v1/ingest", content=bomb, headers=headers), 413, "too_large")
        assert sum(produced) == LIMITS.max_request_bytes + 1

    def test_no_200_without_a_commit(self, client, monkeypatch):
        """A database that can't write is a 503, which the client retries."""
        headers = ingest_token("ann")
        client.get("/v1/whoami", headers=headers)

        def locked():
            """What peewee raises when the write lock never comes."""
            raise pw.OperationalError("database is locked")

        monkeypatch.setattr(store, "_write", locked)
        response = client.post("/v1/ingest", json=batch("one"), headers=headers)
        assert_error(response, 503, "unavailable")
        monkeypatch.undo()
        assert client.post("/v1/ingest", json=batch("one"), headers=headers).json()["stored"] == 1

    def test_a_derivation_bug_is_not_the_clients_problem(self, client, monkeypatch):
        """The lines are stored, so the answer is 200."""
        monkeypatch.setattr(derive, "index_records", lambda *_: 1 / 0)
        response = client.post("/v1/ingest", json=batch("one"), headers=ingest_token("ann"))
        assert response.json() == {"stored": 1, "duplicates": 0}

    def test_concurrent_clients(self, client):
        """Many requests at once, half of them repeats: every line once, no errors."""
        headers = ingest_token("ann")

        def send(number):
            """One of twenty batches, each sent twice."""
            start = (number % 20) * 100
            payload = batch(*(f"{start + n:04}" for n in range(5)), start=start)
            return client.post("/v1/ingest", json=payload, headers=headers).json()

        with ThreadPoolExecutor(8) as pool:
            answers = list(pool.map(send, range(40)))
        assert sum(answer["stored"] for answer in answers) == 100
        assert sum(answer["duplicates"] for answer in answers) == 100
        assert Record.select().count() == 100


class TestFiles:
    """PUT /v1/sessions/{id}/files/{path} and reading blobs back."""

    URL = f"/v1/sessions/{SESSION}/files/"

    def put(self, client, path="a.png", data=PNG, token=None, **changes):
        """Upload a file as ann."""
        headers = {**file_headers(data, **changes), **(token or ingest_token("ann"))}
        return client.put(self.URL + path, content=data, headers=headers)

    def test_a_file_comes_back(self, client):
        """Stored under its path, readable through the session that has it."""
        response = self.put(client, "attachments/caf%C3%A9%20%23.png")
        assert response.json() == {"sha256": SHA, "size": len(PNG)}
        detail = client.get(f"/v1/sessions/{key_of('ann')}", headers=read_token("ann"))
        assert "attachments/café #.png" in json.dumps(detail.json(), ensure_ascii=False)
        blob = client.get(f"/v1/blobs/{SHA}?session={key_of('ann')}", headers=read_token("ann"))
        assert blob.content == PNG
        assert blob.headers["content-type"] == "image/png"
        assert blob.headers["content-disposition"].startswith("inline")

    @pytest.mark.parametrize("declared", ["image/svg+xml", "text/html", "image/png", "x/<script>"])
    def test_nothing_active_is_ever_shown_in_place(self, client, declared):
        """The bytes decide, whatever they were called."""
        page = b"<svg onload=alert(1)>"
        sha = self.put(client, "x.svg", page, **{"Content-Type": declared}).json()["sha256"]
        blob = client.get(f"/v1/blobs/{sha}?session={key_of('ann')}", headers=read_token("ann"))
        assert blob.headers["content-disposition"].startswith("attachment")
        assert blob.headers["x-content-type-options"] == "nosniff"
        assert blob.headers["content-security-policy"] == "sandbox"

    def test_a_blob_needs_a_session_that_has_it(self, client):
        """Knowing a hash is not a right to its bytes, not even for its own identity."""
        self.put(client)
        other = SESSION.replace("5", "6")
        client.post("/v1/ingest", json=batch("x", session=other), headers=ingest_token("ann"))
        client.post("/v1/ingest", json=batch("x"), headers=ingest_token("ben"))
        ann, ben = read_token("ann"), read_token("ben")
        url = f"/v1/blobs/{SHA}?session="
        assert client.get(url + key_of("ann"), headers=ann).status_code == 200
        assert_error(client.get(url + key_of("ann", other), headers=ann), 404, "not_found")
        assert_error(client.get(url + key_of("ben"), headers=ben), 404, "not_found")
        assert_error(client.get(url + key_of("ann"), headers=ben), 404, "not_found")
        assert_error(client.get(f"/v1/blobs/{SHA}", headers=ann), 400, "bad_request")
        for name in ("nope", "..%2f..%2fhub.db", "0" * 64):
            missing = client.get(f"/v1/blobs/{name}?session={key_of('ann')}", headers=ann)
            assert_error(missing, 404, "not_found")

    def test_a_damaged_upload(self, client):
        """The hash is required and has to match."""
        for sha in ("0" * 64, "x", None):
            response = self.put(client, **{"X-Promptkeep-Sha256": sha})
            assert_error(response, 400, "hash_mismatch")
        assert Session.select().count() == 0

    def test_a_file_over_the_limit(self, client, hub):
        """413 however it is sent, with nothing left behind; then the client marks it skipped."""
        large = bytes(100_001)
        assert_error(self.put(client, data=large), 413, "too_large")
        headers = {**file_headers(large), **ingest_token("ann")}
        pieces = iter([large[:60_000], large[60_000:]])
        response = client.put(self.URL + "a", content=pieces, headers=headers)
        assert_error(response, 413, "too_large")
        assert list((hub / "tmp").iterdir()) == list((hub / "blobs").iterdir()) == []
        skipped = {"X-Promptkeep-Skipped": "too_large", "X-Promptkeep-Size": "100001"}
        response = self.put(client, "big.mov", b"", **skipped)
        assert response.json() == {"sha256": "", "size": 100_001}

        # A skipped file has no bytes to serve.
        url = f"/v1/sessions/{key_of('ann')}"
        assert "skipped" in client.get(url, headers=read_token("ann")).text

    @pytest.mark.parametrize(
        "changes",
        [
            {"X-Promptkeep-Session": None},
            {"X-Promptkeep-Session": "%%%"},
            {"X-Promptkeep-Session": "e30"},
            {"X-Promptkeep-Session": base64.urlsafe_b64encode(b"[" * 9000).decode()},
            {"session": SESSION.replace("1", "2")},
            {"X-Promptkeep-Skipped": "because", "X-Promptkeep-Size": "5"},
            {"X-Promptkeep-Skipped": "too_large"},
            {"X-Promptkeep-Skipped": "too_large", "X-Promptkeep-Size": "-5"},
            {"X-Promptkeep-Skipped": "too_large", "X-Promptkeep-Size": "9" * 19},
            {"X-Promptkeep-Skipped": "too_large", "X-Promptkeep-Size": "9" * 5000},
        ],
    )
    def test_malformed_headers(self, client, changes):
        """Each is a 400 and stores nothing."""
        assert_error(self.put(client, **changes), 400, "bad_request")
        assert Session.select().count() == 0

    @pytest.mark.parametrize(
        "path", ["%2e%2e/x", "a/%2e%2e/b", "a//b", "a%5Cb", "a%00b", "a%1Bb", "a/", "", "x" * 513]
    )
    def test_bad_paths(self, client, path):
        """Judged after percent-decoding, which is where they would be dangerous."""
        assert_error(self.put(client, path), 400, "bad_path")


class TestAdmin:
    """Moving and deleting."""

    def test_moving(self, client):
        """The session changes hands and the laptop's next line follows it."""
        laptop, admin = ingest_token("ann"), admin_token()
        client.post("/v1/ingest", json=batch("one"), headers=laptop)
        key = key_of("ann")
        response = client.post(f"/v1/sessions/{key}/move", json={"identity": "ben"}, headers=admin)
        assert response.json() == {"key": key, "identity": "ben"}
        client.post("/v1/ingest", json=batch("two", start=4), headers=laptop)
        raw = client.get(f"/v1/sessions/{key}/raw", headers=read_token("ben"))
        assert raw.content == b"one\ntwo\n"
        assert_error(client.get(f"/v1/sessions/{key}", headers=read_token("ann")), 404, "not_found")

    def test_bad_moves(self, client):
        """Clean refusals."""
        client.post("/v1/ingest", json=batch("one"), headers=ingest_token("ann"))
        admin, url = admin_token(), f"/v1/sessions/{key_of('ann')}/move"
        assert_error(client.post(url, content=b"{", headers=admin), 400, "bad_json")
        for body in ([], {}, {"identity": 5}, {"identity": "nobody"}):
            assert_error(client.post(url, json=body, headers=admin), 404, "unknown_identity")
        missing = client.post("/v1/sessions/x/move", json={"identity": "ben"}, headers=admin)
        assert_error(missing, 404, "not_found")

    def test_deleting(self, client, hub):
        """The session and its bytes are gone, and gone twice is a 404."""
        client.put(
            f"/v1/sessions/{SESSION}/files/a",
            content=PNG,
            headers={**file_headers(), **ingest_token("ann")},
        )
        admin, url = admin_token(), f"/v1/sessions/{key_of('ann')}"
        assert client.delete(url, headers=admin).status_code == 200
        assert list((hub / "blobs").glob("*/*")) == []
        assert_error(client.delete(url, headers=admin), 404, "not_found")


class TestErrors:
    """Every failure speaks the same JSON."""

    def test_routes_that_do_not_exist(self, client):
        """404 and 405 from the framework are translated, and there is no API browser."""
        for url in ("/", "/docs", "/openapi.json", "/v1/nope"):
            assert_error(client.get(url), 404, "not_found")
        assert_error(client.get("/v1/ingest"), 405, "method_not_allowed")

    @pytest.mark.parametrize("query", ["limit=x", "limit=1e3", "cursor=%00garbage", "limit=-1"])
    def test_bad_queries_are_never_a_500(self, client, query):
        """Whatever is in a query string, the answer is a clean one."""
        for url in ("/v1/sessions", "/v1/prompts"):
            response = client.get(f"{url}?{query}", headers=admin_token())
            assert response.status_code in (200, 400), response.text

    def test_a_bug_is_a_500_that_says_nothing(self, hub, monkeypatch):
        """No traceback to the client, just something it will retry."""
        monkeypatch.setattr(store, "authenticate", lambda _: 1 / 0)
        with TestClient(create_app(), raise_server_exceptions=False) as client:
            response = client.get("/v1/whoami", headers=bearer("x"))
        assert_error(response, 500, "internal")
        assert "division" not in response.text


def test_a_refusal_reaches_a_client_that_is_still_sending(hub):
    """Over a real socket: hanging up on an upload would look like a network failure.

    The client treats those as "retry", and a 401 or 413 as "stop", so the
    answer has to arrive. TestClient has no socket and can't show this.
    """
    app = create_app(store.Limits(max_request_bytes=5_000_000))
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="error"))
    thread = threading.Thread(target=server.run)
    thread.start()
    try:
        while not server.started:
            time.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]

        # Bodies far larger than the socket buffers: a legitimate size, and one over the cap.
        refusals = ((bearer("pkh_revoked"), 4_000_000, 401), (ingest_token("ann"), 8_000_000, 413))
        for token, size, status in refusals:
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            headers = {**token, "Connection": "close"}
            connection.request("POST", "/v1/ingest", bytes(size), headers)
            response = connection.getresponse()
            assert response.status == status and "error" in json.loads(response.read())
            connection.close()
    finally:
        server.should_exit = True
        thread.join()
