"""A stub hub and a stand-in for one laptop, for driving the plugin from outside.

Nothing here imports the plugin: tests run its launcher as Claude Code does, and
check what a hub would have received. The stub implements the write half of
docs/hub/PROTOCOL.md, strictly enough that a client bug shows up as a refusal.
All data is made up.
"""

from __future__ import annotations

import base64
import fcntl
import gzip
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import pytest

PLUGIN = Path(__file__).resolve().parents[2] / "plugins" / "claude-code"
LAUNCHER = PLUGIN / "scripts" / "launch.sh"


def wait_for(condition, timeout: float = 10.0):
    """Poll until ``condition()`` is truthy and return its value."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = condition()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError("condition not met in time")


def now() -> str:
    """The present moment as Claude Code writes it in a record."""
    return datetime.now(UTC).isoformat(timespec="milliseconds")[:-6] + "Z"


class StubHub:
    """The hub's write endpoints, remembering what was stored for whom."""

    def __init__(self):
        """Start serving on a free port of the loopback interface."""
        self.codes: dict[str, str] = {}
        self.tokens: dict[str, str] = {}
        self.lines: dict[tuple, str] = {}
        self.files: dict[tuple, dict] = {}
        self.sessions: dict[str, dict] = {}
        self.requests: list[tuple[str, str]] = []
        self.failures: list[int] = []
        self.impostor: tuple[int, dict] | None = None
        self.limits = {"max_file_bytes": 50 * 1024 * 1024, "max_request_bytes": 144 * 1024 * 1024}
        self.during_ingest = None
        self.lock = threading.Lock()
        self.server = None
        self.port = 0
        self.start()

    def start(self) -> None:
        """Listen; after a stop, on the same port as before."""
        hub = self

        class Handler(BaseHTTPRequestHandler):
            """Routes requests to the stub around it."""

            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                """Keep the test output clean."""

            def _handle(self):
                """Read the whole request, answer it as JSON."""
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                status, answer = hub.answer(self.command, self.path, self.headers, body)
                raw = json.dumps(answer).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            do_GET = do_POST = do_PUT = _handle

        self.server = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()

    def stop(self) -> None:
        """Go offline: connections are refused until start()."""
        self.server.shutdown()
        self.server.server_close()

    @property
    def url(self) -> str:
        """Where the client finds this hub."""
        return f"http://127.0.0.1:{self.port}"

    def code(self, identity: str) -> str:
        """A fresh pairing code for an identity."""
        code = f"CODE-{len(self.codes) + 1:04d}"
        self.codes[code] = identity
        return code

    def answer(self, method: str, path: str, headers, body: bytes) -> tuple[int, dict]:
        """One request in, (status, JSON) out."""
        with self.lock:
            self.requests.append((method, path))
        if path == "/v1/pair":
            return self._pair(json.loads(body))

        # Something in front of the hub answers in its place.
        if self.impostor and method != "GET":
            return self.impostor

        # Identity comes from the token and from nothing else.
        identity = self.tokens.get(headers.get("Authorization", "").removeprefix("Bearer "))
        if not identity:
            return 401, {"error": "invalid_token", "detail": "unknown token"}
        if path == "/v1/whoami":
            return 200, {"identity": identity, "scope": "ingest", "limits": self.limits}

        # Scripted trouble, one status per write request.
        if self.failures:
            return self.failures.pop(0), {"error": "scripted", "detail": "as the test asked"}
        if path == "/v1/ingest":
            return self._ingest(identity, headers, body)
        return self._put(identity, path, headers, body)

    def _pair(self, request: dict) -> tuple[int, dict]:
        """Trade a single-use code for a token."""
        identity = self.codes.pop(request["code"], None)
        if not identity:
            return 403, {"error": "invalid_code", "detail": "no such code"}
        assert uuid.UUID(request["device"]["id"])
        token = f"pkh_{uuid.uuid4().hex}{len(self.tokens):011d}"
        self.tokens = {t: who for t, who in self.tokens.items() if who != identity}
        self.tokens[token] = identity
        return 200, {"token": token, "identity": identity, "name": identity.title(), "device": "d"}

    def _ingest(self, identity: str, headers, body: bytes) -> tuple[int, dict]:
        """Store lines, all or none, as the contract's idempotency rule says."""
        body = gzip.decompress(body) if headers.get("Content-Encoding") == "gzip" else body
        if len(body) > self.limits["max_request_bytes"]:
            return 413, {"error": "too_large", "detail": "request too large"}
        request = json.loads(body)
        if self.during_ingest:
            self.during_ingest()

        session, file = request["session"], request["file"]
        new = {}
        for line in request["lines"]:
            key = (identity, session["id"], file["path"], file["epoch"], line["offset"])
            assert "\n" not in line["text"]
            if self.lines.get(key, line["text"]) != line["text"]:
                return 409, {"error": "offset_conflict", "detail": "other bytes there"}
            new[key] = line["text"]
        with self.lock:
            duplicates = len(new.keys() & self.lines.keys())
            self.lines.update(new)
            self.sessions[session["id"]] = session
        return 200, {"stored": len(new) - duplicates, "duplicates": duplicates}

    def _put(self, identity: str, path: str, headers, body: bytes) -> tuple[int, dict]:
        """Store a whole file, or note that it was too large."""
        _, _, _, sid, _, name = unquote(path).split("/", 5)
        session = json.loads(base64.urlsafe_b64decode(headers["X-Promptkeep-Session"]))
        assert session["id"] == sid
        if len(body) > self.limits["max_file_bytes"]:
            return 413, {"error": "too_large", "detail": "file too large"}
        if headers["X-Promptkeep-Sha256"] != hashlib.sha256(body).hexdigest():
            return 400, {"error": "hash_mismatch", "detail": "not those bytes"}
        self.files[(identity, sid, name)] = {
            "body": body,
            "type": headers["Content-Type"],
            "skipped": headers.get("X-Promptkeep-Skipped"),
            "size": headers.get("X-Promptkeep-Size"),
        }
        if headers.get("X-Promptkeep-Skipped"):
            return 200, {"sha256": "", "size": int(headers["X-Promptkeep-Size"])}
        return 200, {"sha256": hashlib.sha256(body).hexdigest(), "size": len(body)}

    def stored(self, identity: str, sid: str, path: str = "main.jsonl") -> list[tuple]:
        """(epoch, offset, text) of every line an identity has of a file, in order."""
        with self.lock:
            return sorted(
                (epoch, offset, text)
                for (who, session, name, epoch, offset), text in self.lines.items()
                if (who, session, name) == (identity, sid, path)
            )

    def says(self, identity: str, sid: str, path: str = "main.jsonl") -> list[str]:
        """The made-up messages an identity has of a file, in order."""
        texts = [json.loads(text) for _, _, text in self.stored(identity, sid, path)]
        return [text["message"] for text in texts if "message" in text]


class Laptop:
    """One OS login: a state directory, Claude's projects, and the plugin."""

    def __init__(self, root: Path, hub: StubHub, python: str):
        """Lay out the directories and a PATH on which ``python`` is python3."""
        self.root, self.hub = root, hub
        self.home = root / "state"
        self.claude = root / "claude"
        self.work = root / "work"
        self.work.mkdir(parents=True)
        (root / "bin").mkdir()
        (root / "bin" / "python3").symlink_to(python)
        self.env = {
            "PATH": f"{root / 'bin'}:/usr/bin:/bin",
            "HOME": str(root),
            "PROMPTKEEP_HOME": str(self.home),
            "CLAUDE_CONFIG_DIR": str(self.claude),
            "CLAUDE_CODE_ENTRYPOINT": "cli",
            "CLAUDE_PID": "4242",
            "PROMPTKEEP_TIME_SCALE": "0.02",
        }

    def run(self, *args, stdin: str = "", env: dict | None = None, cwd=None):
        """Run the launcher with a clean environment and return the finished process."""
        return subprocess.run(
            ["sh", str(LAUNCHER), *map(str, args)],
            input=stdin,
            capture_output=True,
            text=True,
            env={**self.env, **(env or {})},
            cwd=cwd or self.work,
            timeout=30,
        )

    def cli(self, *args, ok: bool = True, **kwargs) -> str:
        """Run a command and return what it printed."""
        done = self.run(*args, **kwargs)
        assert (done.returncode == 0) == ok, done.stdout + done.stderr
        assert "pkh_" not in done.stdout + done.stderr
        return done.stdout

    def pair(self, identity: str, *extra) -> None:
        """Pair this laptop with the hub as an identity."""
        self.cli("setup", self.hub.url, self.hub.code(identity), *extra)

    def config(self) -> dict:
        """What the plugin has in its config.json."""
        return json.loads((self.home / "config.json").read_text())

    def state(self, session: Session) -> dict:
        """What the plugin remembers of a session."""
        return json.loads((self.home / "sessions" / f"{session.id}.json").read_text())

    def session(self, cwd: Path | None = None, sid: str | None = None) -> Session:
        """A Claude Code session that has not written anything yet."""
        return Session(self, cwd or self.work, sid or str(uuid.uuid4()))

    @contextmanager
    def no_uploader(self):
        """Keep uploaders from running for a block; what they would do comes after."""
        self.idle()
        with open(self.home / "locks" / "uploader", "w") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield
        self.cli("sync")

    def idle(self) -> None:
        """Wait until no uploader is running and none is due."""

        def done() -> bool:
            """No notes left, and the uploader's lock is free."""
            if any((self.home / "wake").glob("*")):
                return False
            with open(self.home / "locks" / "uploader", "w") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    return False
            return True

        wait_for(done)


class Session:
    """A session as Claude Code would write it, and the hooks it would fire."""

    def __init__(self, laptop: Laptop, cwd: Path, sid: str):
        """Name the transcript as Claude Code does; the file does not exist yet."""
        self.laptop, self.cwd, self.id = laptop, cwd, sid
        self.path = laptop.claude / "projects" / "-made-up-project" / f"{sid}.jsonl"
        self.folder = self.path.with_suffix("")

    def write(self, *messages: str, to: str | None = None, **more) -> None:
        """Append records, as a user typing or a sub-agent working would."""
        path = self.folder / to if to else self.path
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            for message in messages:
                record = {"type": "user", "message": message, "sessionId": self.id}
                record = {**record, "uuid": str(uuid.uuid4()), "timestamp": now(), **more}
                handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    def hook(self, event: str, env: dict | None = None, **fields) -> str:
        """Fire a hook and return its stdout; hooks never fail and never use stderr."""
        payload = {
            "session_id": self.id,
            "transcript_path": str(self.path),
            "cwd": str(self.cwd),
            "hook_event_name": event,
            **fields,
        }
        done = self.laptop.run("hook", stdin=json.dumps(payload), env=env, cwd=self.cwd)
        assert (done.returncode, done.stderr) == (0, "")
        return done.stdout

    def start(self, source: str = "startup", env: dict | None = None) -> str:
        """Fire SessionStart and return the line the user sees."""
        out = self.hook("SessionStart", env=env, source=source)
        return json.loads(out)["systemMessage"] if out else ""

    def prompt(self, *messages: str, env: dict | None = None, **fields) -> None:
        """Type something: Claude Code writes the record and fires the hook."""
        self.write(*messages)
        self.hook("UserPromptSubmit", env=env, prompt=messages[-1], **fields)

    def use(self, *args, ok: bool = True, env: dict | None = None) -> str:
        """Type /promptkeep:use in this session."""
        return self.laptop.cli("use", "--session", self.id, *args, ok=ok, env=env, cwd=self.cwd)


@pytest.fixture
def hub():
    """A stub hub, gone after the test."""
    stub = StubHub()
    yield stub
    stub.stop()


@pytest.fixture
def laptop(tmp_path, hub):
    """A laptop with the plugin installed and nothing paired."""
    machine = Laptop(tmp_path / "laptop", hub, os.path.realpath(sys.executable))
    yield machine

    # Uploaders are detached on purpose; do not let one outlive its test.
    if (machine.home / "wake").exists():
        machine.idle()
