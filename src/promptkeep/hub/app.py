"""The hub's HTTP surface: docs/hub/PROTOCOL.md as a FastAPI app.

This module authenticates, moves bytes and shapes answers; ``store`` writes
and ``reader`` reads. Two rules keep it honest:

* **The event loop never waits for the database or the disk.** Bodies are
  received by async handlers, because a slow client must not cost a thread.
  All other work runs in the threadpool, one function per request, so one
  thread's connection serves it from start to finish.
* **A refusal is answered only after its request was read** (within reason).
  On a ``Connection: close`` request, which is what urllib and most proxies
  send, uvicorn hangs up as soon as it has answered. A client still sending
  then sees a reset, which it retries, instead of the 401 or 413 that tells it
  to stop.
"""

from __future__ import annotations

import base64
import json
import logging
import threading
import time
import zlib
from collections import deque
from collections.abc import Callable
from pathlib import PurePosixPath
from typing import IO, Any, TypeVar

import anyio
import peewee as pw
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect

from . import reader, store

logger = logging.getLogger("promptkeep.hub")

T = TypeVar("T")

_CHUNK = 1 << 20

# Bodies that are a line of JSON, not somebody's transcript.
_SMALL_BODY = 64 * 1024

# How long to keep reading a request that has already been refused.
_DRAIN_SECONDS = 30

_PAIRING_FAILURES = 10
_PAIRING_WINDOW_SECONDS = 60

# What a browser may show in place. Anything else, SVG and HTML above all, is a download.
_INLINE_TYPES = {"image/png", "image/jpeg", "image/gif", "image/webp"}


def create_app(limits: store.Limits | None = None) -> FastAPI:
    """Build the app. Call after ``store.open_hub``; routes use whatever hub is open."""
    limits = limits or store.Limits()
    app = FastAPI(title="promptkeep hub", docs_url=None, redoc_url=None, openapi_url=None)
    _add_error_handlers(app, limits)
    _add_write_routes(app, limits)
    _add_read_routes(app)
    _add_admin_routes(app)
    return app


# --- errors ------------------------------------------------------------------------


def _add_error_handlers(app: FastAPI, limits: store.Limits) -> None:
    """Give every failure the one JSON shape the client understands."""

    @app.exception_handler(store.HubError)
    async def refused(request: Request, error: store.HubError) -> Response:
        """The hub said no."""
        await _drain(request, limits.max_request_bytes)
        return _error(error.status, error.slug, error.detail)

    @app.exception_handler(pw.OperationalError)
    async def busy(request: Request, error: pw.OperationalError) -> Response:
        """The database is locked or its disk is full; worth another try later."""
        logger.error("hub: database unavailable", exc_info=error)
        return _error(503, "unavailable", "the hub cannot reach its database right now")

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, error: RequestValidationError) -> Response:
        """A query parameter is missing or of the wrong type."""
        names = ", ".join(str(problem["loc"][-1]) for problem in error.errors())
        return _error(400, "bad_request", f"missing or invalid: {names}")

    @app.exception_handler(HTTPException)
    async def unrouted(request: Request, error: HTTPException) -> Response:
        """No such route, or not with this method."""
        slug = {404: "not_found", 405: "method_not_allowed"}.get(error.status_code, "http_error")
        return _error(error.status_code, slug, str(error.detail))

    @app.exception_handler(ClientDisconnect)
    async def gone(request: Request, error: ClientDisconnect) -> Response:
        """The client hung up mid-body; nobody reads this, but it isn't a server error."""
        return _error(400, "incomplete_body", "the request ended early")

    @app.exception_handler(Exception)
    async def broken(request: Request, error: Exception) -> Response:
        """A bug. Starlette logs the traceback; the client only learns to retry."""
        return _error(500, "internal", "the hub failed to handle this request")


def _error(status: int, slug: str, detail: str) -> JSONResponse:
    """The error body every endpoint answers with."""
    return JSONResponse({"error": slug, "detail": detail}, status_code=status)


async def _drain(request: Request, limit: int) -> None:
    """Read and discard what is left of a refused request; see the module docstring."""
    discarded = 0
    with anyio.move_on_after(_DRAIN_SECONDS):
        try:
            async for chunk in request.stream():
                discarded += len(chunk)
                if discarded > limit:
                    return
        except (RuntimeError, ClientDisconnect):
            # RuntimeError is how Starlette says the body was already read to its end.
            return


# --- requests ----------------------------------------------------------------------


async def _in_worker(work: Callable[..., T], *args: Any) -> T:
    """Run blocking work on a pool thread, with a database connection for its duration."""

    def connected() -> T:
        """The work, inside this thread's connection."""
        with store.connection():
            return work(*args)

    return await run_in_threadpool(connected)


def _principal(request: Request) -> store.Principal:
    """Whoever the request's bearer token proves; 401 when it proves nothing."""
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    principal = store.authenticate(token.strip()) if scheme.lower() == "bearer" else None
    if principal is None:
        raise store.HubError("unauthorized", "missing, unknown or revoked token", 401)
    return principal


def _uploader(request: Request) -> store.Principal:
    """The principal of an ingest token; any other scope is a 403."""
    principal = _principal(request)
    if principal.scope != "ingest":
        raise store.HubError("forbidden", "this needs an ingest token", 403)
    return principal


def _visible(request: Request) -> str | None:
    """The identity a caller may read: its own, or None for an admin's everything.

    An ingest token reads nothing, so to it these routes hold nothing: the same
    404 as a session that belongs to someone else.
    """
    principal = _principal(request)
    if principal.scope == "admin":
        return None
    if principal.scope != "read" or principal.identity is None:
        raise store.HubError("not_found", "nothing here that this token may read", 404)
    return principal.identity.slug


def _require_admin(request: Request) -> None:
    """Admins only; to anyone else the route holds nothing."""
    if _principal(request).scope != "admin":
        raise store.HubError("not_found", "nothing here that this token may change", 404)


async def _receive(request: Request, sink: IO[bytes], limit: int) -> None:
    """Copy the request body into a file, refusing it past the limit.

    Counts what arrives rather than trusting Content-Length, which a chunked
    request doesn't have.
    """
    received = 0
    async for chunk in request.stream():
        received += len(chunk)
        if received > limit:
            raise store.HubError("too_large", f"the body is over {limit} bytes", 413)
        if chunk:
            await run_in_threadpool(sink.write, chunk)


def _json_body(body: IO[bytes], encoding: str, limit: int) -> Any:
    """Decompress and parse a received body, or HubError."""
    body.seek(0)
    encoding = encoding.strip().lower()
    if encoding not in ("", "identity", "gzip"):
        raise store.HubError("bad_encoding", "Content-Encoding must be gzip or absent", 415)
    data = _gunzip(body, limit) if encoding == "gzip" else body.read()

    # RecursionError: nesting is unlimited in JSON and not in Python.
    try:
        return json.loads(data)
    except (ValueError, RecursionError) as error:
        raise store.HubError("bad_json", "the body is not JSON") from error


def _gunzip(body: IO[bytes], limit: int) -> bytearray:
    """Decompress a gzip body, stopping as soon as it grows past the limit.

    A few kilobytes of gzip can expand to gigabytes, so the decompressor is
    never allowed to produce more than the bytes still acceptable.
    """
    decoder = zlib.decompressobj(wbits=31)
    data = bytearray()
    try:
        while not decoder.eof:
            chunk = decoder.unconsumed_tail or body.read(_CHUNK)
            if not chunk:
                raise store.HubError("bad_encoding", "the gzip body is truncated")
            data += decoder.decompress(chunk, limit + 1 - len(data))
            if len(data) > limit:
                raise store.HubError("too_large", f"the body is over {limit} bytes", 413)
    except zlib.error as error:
        raise store.HubError("bad_encoding", "the body is not valid gzip") from error

    # One gzip member is the whole body; trailing bytes mean something went wrong.
    if decoder.unused_data or body.read(1):
        raise store.HubError("bad_encoding", "there is data after the gzip body")
    return data


# --- write routes ------------------------------------------------------------------


def _add_write_routes(app: FastAPI, limits: store.Limits) -> None:
    """Pairing, and everything an ingest token is for."""
    guard = _PairingGuard()

    @app.post("/v1/pair")
    async def pair(request: Request) -> Response:
        """Trade a pairing code for an ingest token."""
        with store.scratch_file() as body:
            await _receive(request, body, _SMALL_BODY)

            def work() -> store.PairResult:
                """Count the attempt first, so a burst of guesses can't outrun the limit."""
                attempt = guard.admit()
                payload = _json_body(body, "", _SMALL_BODY)
                fields = payload if isinstance(payload, dict) else {}
                result = store.pair(fields.get("code"), fields.get("device"))
                guard.forgive(attempt)
                return result

            result = await _in_worker(work)
        return JSONResponse(
            {
                "token": result.token,
                "identity": result.identity.slug,
                "name": result.identity.name,
                "device": result.device.name,
            }
        )

    @app.get("/v1/whoami")
    async def whoami(request: Request) -> Response:
        """Who the token is, and how much it may send at once."""
        principal = await _in_worker(_principal, request)
        return JSONResponse(
            {
                "identity": principal.identity.slug if principal.identity else None,
                "name": principal.identity.name if principal.identity else None,
                "device": principal.device.name if principal.device else None,
                "scope": principal.scope,
                "limits": {
                    "max_file_bytes": limits.max_file_bytes,
                    "max_request_bytes": limits.max_request_bytes,
                },
            }
        )

    @app.post("/v1/ingest")
    async def ingest(request: Request) -> Response:
        """Store a batch of transcript lines. 200 means they are on disk."""
        principal = await _in_worker(_uploader, request)
        encoding = request.headers.get("content-encoding", "")
        with store.scratch_file() as body:
            # The compressed body has the same cap: gzip can also be all overhead.
            await _receive(request, body, limits.max_request_bytes)

            def work() -> store.IngestResult:
                """Unpack and store, on one thread."""
                payload = _json_body(body, encoding, limits.max_request_bytes)
                return store.ingest(principal, payload)

            result = await _in_worker(work)
        return JSONResponse({"stored": result.stored, "duplicates": result.duplicates})

    @app.put("/v1/sessions/{session_id}/files/{path:path}")
    async def put_file(request: Request, session_id: str, path: str) -> Response:
        """Store a whole file of a session, or note that it was too large to send."""
        principal = await _in_worker(_uploader, request)
        session = _session_header(request, session_id)
        media_type = request.headers.get("content-type")

        # A file over the cap comes as two headers and no body.
        if "x-promptkeep-skipped" in request.headers:
            size = _size_header(request)
            row = await _in_worker(store.skip_file, principal, session, path, size, media_type)
            return JSONResponse({"sha256": row.sha256, "size": row.size})

        sha256 = request.headers.get("x-promptkeep-sha256", "")
        with store.scratch_file() as body:
            await _receive(request, body, limits.max_file_bytes)

            def work() -> Any:
                """Verify and store what was received."""
                body.seek(0)
                return store.put_file(principal, session, path, body, sha256, media_type)

            row = await _in_worker(work)
        return JSONResponse({"sha256": row.sha256, "size": row.size})


def _session_header(request: Request, session_id: str) -> dict[str, Any]:
    """The ``session`` object from its header; it must agree with the URL."""
    value = request.headers.get("x-promptkeep-session", "")
    try:
        session = json.loads(base64.urlsafe_b64decode(value + "=" * (-len(value) % 4)))
    except (ValueError, RecursionError):
        session = None
    if not isinstance(session, dict) or session.get("id") != session_id:
        raise store.HubError(
            "bad_request", "X-Promptkeep-Session must be base64url JSON for the session in the URL"
        )
    return session


def _size_header(request: Request) -> int:
    """The true size of a skipped file. Bounded in length: int() of a long string is slow."""
    if request.headers["x-promptkeep-skipped"] != "too_large":
        raise store.HubError("bad_request", "X-Promptkeep-Skipped must be too_large")
    value = request.headers.get("x-promptkeep-size", "")
    if not (value.isascii() and value.isdigit() and len(value) <= 19):
        raise store.HubError("bad_request", "X-Promptkeep-Size must be a number of bytes")
    return int(value)


class _PairingGuard:
    """Ten failed pairings a minute, for the whole process.

    Not per address: behind a proxy everyone has the same one, and a limit an
    attacker can multiply by adding addresses isn't much of one.
    """

    def __init__(self) -> None:
        """No failures yet."""
        self._attempts: deque[float] = deque()
        self._lock = threading.Lock()

    def admit(self) -> float:
        """Count an attempt as failed until ``forgive`` says otherwise; 429 past the limit."""
        now = time.monotonic()
        with self._lock:
            while self._attempts and self._attempts[0] <= now - _PAIRING_WINDOW_SECONDS:
                self._attempts.popleft()
            if len(self._attempts) >= _PAIRING_FAILURES:
                raise store.HubError("too_many_attempts", "wait a minute and try again", 429)
            self._attempts.append(now)
        return now

    def forgive(self, attempt: float) -> None:
        """A pairing succeeded, so it doesn't count."""
        with self._lock:
            if attempt in self._attempts:
                self._attempts.remove(attempt)


# --- read routes -------------------------------------------------------------------


def _add_read_routes(app: FastAPI) -> None:
    """What a read or admin token may ask. Every answer is scoped by ``_visible``."""

    def answer(request: Request, read: Callable[..., Any], *args: Any, **filters: Any) -> Response:
        """Run one reader function for this caller; its None is a 404, its ValueError a 400."""
        given = {name: value for name, value in filters.items() if value is not None}
        with store.connection():
            # Not in the snapshot: proving a token may note when it was last used.
            scope = _visible(request)
            try:
                with store.snapshot():
                    result = read(scope, *args, **given)
            except ValueError as error:
                raise store.HubError("bad_request", str(error)) from error
        if result is None:
            raise store.HubError("not_found", "no such session", 404)
        return JSONResponse(result)

    @app.get("/v1/identities")
    def identities(request: Request) -> Response:
        """The identities the caller may see, with their totals."""
        return answer(request, reader.identities)

    @app.get("/v1/sessions")
    def sessions(
        request: Request,
        identity: str | None = None,
        device: str | None = None,
        project: str | None = None,
        q: str | None = None,
        since: str | None = None,
        until: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> Response:
        """Sessions, newest activity first."""
        return answer(
            request,
            reader.sessions,
            identity=identity,
            device=device,
            project=project,
            q=q,
            since=since,
            until=until,
            limit=limit,
            cursor=cursor,
        )

    @app.get("/v1/sessions/{key}")
    def session(request: Request, key: str) -> Response:
        """One session with its files and attachments."""
        return answer(request, reader.session, key)

    @app.get("/v1/sessions/{key}/messages")
    def messages(
        request: Request,
        key: str,
        path: str | None = None,
        after: str | None = None,
        limit: int | None = None,
    ) -> Response:
        """A session's messages in order."""
        return answer(request, reader.messages, key, path=path, after=after, limit=limit)

    @app.get("/v1/prompts")
    def prompts(
        request: Request,
        identity: str | None = None,
        project: str | None = None,
        q: str | None = None,
        since: str | None = None,
        until: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> Response:
        """What people typed, newest first."""
        return answer(
            request,
            reader.prompts,
            identity=identity,
            project=project,
            q=q,
            since=since,
            until=until,
            limit=limit,
            cursor=cursor,
        )

    @app.get("/v1/sessions/{key}/raw")
    def raw(request: Request, key: str, path: str = "main.jsonl", every: bool = False) -> Response:
        """A file's stored lines, byte for byte; with ``every``, what a rewrite dropped too.

        Assembled before the first byte is sent: the lines come from a cursor
        that belongs to this thread, and a payload that can't be read back
        must be an error, not a transcript that stops half way.
        """
        spool = store.scratch_file()
        try:
            with store.connection():
                scope = _visible(request)
                with store.snapshot():
                    lines = reader.raw_lines(scope, key, path, every)
                    if lines is None:
                        raise store.HubError("not_found", "no such session or file", 404)
                    for line in lines:
                        spool.write(line.encode("utf-8", "surrogatepass") + b"\n")
            size = spool.tell()
            spool.seek(0)
        except BaseException:
            spool.close()
            raise
        return StreamingResponse(
            iter(lambda: spool.read(_CHUNK), b""),
            media_type="application/x-ndjson",
            headers={"Content-Length": str(size), "X-Content-Type-Options": "nosniff"},
            background=BackgroundTask(spool.close),
        )

    @app.get("/v1/blobs/{sha256}")
    def blob(request: Request, sha256: str, session: str) -> Response:
        """The bytes of a blob the given session references."""
        with store.connection():
            attachment = reader.blob(_visible(request), session, sha256)
        if attachment is None or attachment.status != "stored":
            raise store.HubError("not_found", "no such blob in this session", 404)

        # Shown in place only if the bytes themselves are an image, whatever the client called it.
        path = store.blob_path(attachment.sha256)
        with open(path, "rb") as file:
            sniffed = store.sniff(file.read(16))
        inline = sniffed in _INLINE_TYPES
        return FileResponse(
            path,
            media_type=sniffed if inline else attachment.media_type or "application/octet-stream",
            filename=PurePosixPath(attachment.path).name or attachment.sha256,
            content_disposition_type="inline" if inline else "attachment",
            headers={"X-Content-Type-Options": "nosniff", "Content-Security-Policy": "sandbox"},
        )


# --- admin routes ------------------------------------------------------------------


def _add_admin_routes(app: FastAPI) -> None:
    """Rearranging what is stored."""

    @app.post("/v1/sessions/{key}/move")
    async def move(request: Request, key: str) -> Response:
        """Give a session to another identity; answers with the key it has there."""
        await _in_worker(_require_admin, request)
        with store.scratch_file() as body:
            await _receive(request, body, _SMALL_BODY)

            def work() -> tuple[str, str]:
                """Move, and read back who owns it while the connection is open."""
                payload = _json_body(body, "", _SMALL_BODY)
                identity = payload.get("identity") if isinstance(payload, dict) else None
                session = store.move_session(key, identity)
                return session.key, session.identity.slug

            moved_key, slug = await _in_worker(work)
        return JSONResponse({"key": moved_key, "identity": slug})

    @app.delete("/v1/sessions/{key}")
    def delete(request: Request, key: str) -> Response:
        """Delete a session and every blob only it used."""
        with store.connection():
            _require_admin(request)
            store.delete_session(key)
        return JSONResponse({"deleted": key})
