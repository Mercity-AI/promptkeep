"""The uploader: ships what sessions hold to the hubs of their owners.

Started detached by hooks, or in the foreground by ``sync`` and ``import``. One
runs per machine. The files on disk are the queue; a cursor moves only after the
hub said 2xx, so stopping at any point loses nothing.

What to read is decided under the session's lock (`_next_cut`), reading and
sending happen without it, and `_commit` takes it again. That order is what
keeps a `use` in between safe: it cuts at or after the size we saw, so nothing
written after it can be in the batch.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import http.client
import json
import mimetypes
import os
import re
import ssl
import time
import urllib.parse

from . import VERSION, sessions, state
from .hook import EVERYTHING, wake_uploader

BATCH_BYTES = 4 * 1024 * 1024
RETRY_DELAYS = (0.5, 2, 6)
WATCH_SECONDS = 4
TIMEOUT_SECONDS = 30
MAX_RESTARTS = 5

# An opaque value Claude Code exchanges with Anthropic in a request header. It says
# nothing about the session and might let its holder do something, so it stays here.
OPAQUE = "atis-latch"
SESSION_KEY = re.compile(rb'"sessionId"\s*:\s*"')
FORKED_KEY = re.compile(rb'"forkedFrom"\s*:')


def scaled(seconds: float) -> float:
    """A waiting time. $PROMPTKEEP_TIME_SCALE shortens them all, for the tests."""
    return seconds * float(os.environ.get("PROMPTKEEP_TIME_SCALE", 1))


class Blocked(Exception):
    """Nothing more can be sent for a profile in this run; its cursors stay put."""


class Refused(Exception):
    """The hub will not take one file, for a reason other than who is asking."""

    def __init__(self, profile: str, path: str, status: int, answer: dict):
        """Keep the profile; say which file and what the hub answered."""
        super().__init__(f"{path}: {explain(status, answer)}")
        self.profile = profile


# --- http -----------------------------------------------------------------------------


def _tls() -> ssl.SSLContext:
    """The default TLS context, with macOS's certificates where Python has none."""
    context = ssl.create_default_context()
    if not context.cert_store_stats()["x509_ca"] and os.path.exists("/etc/ssl/cert.pem"):
        context.load_verify_locations("/etc/ssl/cert.pem")
    return context


class Hub:
    """One hub, over one kept-alive connection.

    Plain http.client: it never follows a redirect, which would resend the
    token to wherever the answer points.
    """

    def __init__(self, url: str, token: str | None = None):
        """Prepare to talk to ``url``; nothing is opened yet."""
        parts = urllib.parse.urlsplit(url)
        self.base = parts.path.rstrip("/")
        self.headers = {"User-Agent": f"promptkeep-claude-code/{VERSION}"}
        if token:
            self.headers["Authorization"] = f"Bearer {token}"
        if parts.scheme == "https":
            self.connection = http.client.HTTPSConnection(
                parts.netloc, timeout=TIMEOUT_SECONDS, context=_tls()
            )
        else:
            self.connection = http.client.HTTPConnection(parts.netloc, timeout=TIMEOUT_SECONDS)

    def request(self, method: str, path: str, body: bytes = b"", **headers) -> tuple[int, dict]:
        """One round trip: (status, decoded answer). Raises on a network failure."""
        headers = {name.replace("_", "-"): value for name, value in headers.items()}
        try:
            try:
                self.connection.request(
                    method, self.base + path, body or None, {**self.headers, **headers}
                )
            except (BrokenPipeError, ConnectionResetError):
                # A hub that refuses a large body early has answered already.
                pass
            response = self.connection.getresponse()
            raw = response.read()
        except (OSError, http.client.HTTPException):
            self.connection.close()
            raise

        # Proxies answer with HTML, so an answer that is not JSON is only opaque.
        try:
            answer = json.loads(raw)
        except ValueError:
            answer = {}
        return response.status, answer if isinstance(answer, dict) else {}


def explain(status: int, answer: dict) -> str:
    """A hub's refusal as one printable line for the log and for people."""
    detail = str(answer.get("detail") or answer.get("error") or "no explanation")
    return f"{status} {''.join(c for c in detail if c.isprintable())[:200]}"


# What to say about a 413 that did not come from the hub.
_PROXY_LIMIT = {"detail": "a proxy in front of the hub refuses uploads this large; raise its limit"}


def _too_large(answer: dict) -> bool:
    """Whether a 413 is the hub's own, which is final, and not some proxy's."""
    return answer.get("error") == "too_large"


# --- reading lines --------------------------------------------------------------------


def _skipped_line(size: int, sha256: str, reason: str = "too_large") -> str:
    """What stands in for a line that is too large to send, or not ours to pass on.

    A function of the line alone: sending it twice must be the same bytes, or
    the hub would call the second one a conflict.
    """
    return json.dumps(
        {"type": "promptkeep-skipped", "reason": reason, "bytes": size, "sha256": sha256}
    )


def _is_opaque(raw: bytes) -> bool:
    """Whether a line is an ``OPAQUE`` record, by its own type and not by what it quotes."""
    if OPAQUE.encode() not in raw:
        return False
    try:
        return json.loads(raw).get("type") == OPAQUE
    except (ValueError, AttributeError):
        return False


class Batch:
    """The lines of one request, read from where a cut says up to a size or count."""

    def __init__(self, cut: dict, lines_limit: int | None, as_marker: bool, longest: int):
        """Read the cut's next lines. ``as_marker`` replaces the first by its marker."""
        self.lines: list[dict] = []
        self.stop = cut["cursor"]
        self.origins: dict[str, str | None] = {}
        self.withheld = 0
        total = 0

        with open(os.open(cut["path"], os.O_RDONLY | os.O_NOFOLLOW), "rb") as handle:
            # The bytes before the cursor, which the new mark is computed over.
            handle.seek(max(0, self.stop - sessions.MARK_BYTES))
            self.tail = handle.read(self.stop - handle.tell())

            # The segment was cut mid-line: the rest of it is the owner before's.
            if self.tail and not self.tail.endswith(b"\n"):
                rest, _, _ = self._line(handle, longest)
                if rest is None:
                    return

            # A line is ours when it starts before the limit, wherever it ends.
            while self.stop < cut["limit"] and total < BATCH_BYTES:
                if lines_limit and len(self.lines) >= lines_limit:
                    break
                offset = self.stop
                raw, size, sha256 = self._line(handle, longest)
                if raw is None:
                    break

                if self._withheld(raw, cut):
                    self.withheld += len(raw)
                    continue
                if as_marker or size > longest:
                    text = _skipped_line(size, sha256 or hashlib.sha256(raw).hexdigest())
                elif _is_opaque(raw):
                    text = _skipped_line(size, "", "opaque")
                else:
                    # JSON cannot carry invalid UTF-8; the offset stays right anyway.
                    text = raw[:-1].decode("utf-8", errors="replace")
                self.lines.append({"offset": offset, "text": text})
                total += len(raw)

    def acknowledged_by(self, answer: dict) -> bool:
        """Whether the hub's answer accounts for every line of this batch."""
        counts = (answer.get("stored"), answer.get("duplicates"))
        return all(type(n) is int for n in counts) and sum(counts) == len(self.lines)

    def _line(self, handle, longest: int) -> tuple[bytes | None, int, str | None]:
        """Consume one line: (bytes, size without newline, sha256 if it was too long).

        bytes is None while the line has no newline yet: it is still being
        written and waits. A line over ``longest`` is measured and hashed in
        pieces, so it never has to fit in memory; bytes is then only its start.
        """
        raw = piece = handle.readline(longest + 1)
        size, tail, sha256 = len(raw), self.tail + raw[-sessions.MARK_BYTES :], None
        if len(raw) > longest and not raw.endswith(b"\n"):
            sha256 = hashlib.sha256(raw)
            while piece and not piece.endswith(b"\n"):
                piece = handle.readline(1024 * 1024)
                size += len(piece)
                tail = (tail + piece)[-sessions.MARK_BYTES :]
                sha256.update(piece[:-1] if piece.endswith(b"\n") else piece)
        if not piece.endswith(b"\n"):
            return None, 0, None
        self.stop += size
        self.tail = tail[-sessions.MARK_BYTES :]
        return raw, size - 1, sha256 and sha256.hexdigest()

    def _withheld(self, raw: bytes, cut: dict) -> bool:
        """Whether a transcript line repeats somebody else's words, so must stay home.

        A fork begins with copies of its predecessor's records. They keep their
        timestamps, but only /branch says where they came from (``forkedFrom``);
        a --fork-session gives them the new session's id and no other trace. So
        in a segment with others' content before it (``since``), a record is
        sent if it was made after that, or if its origin is known and would
        have sent it as the same profile. A record without a timestamp is
        derived state, such as a title or ``last-prompt``, and quotes who knows
        whom.
        """
        # Nearly every session is one person's, and its lines name the session itself.
        own = b'"sessionId":"' + cut["sid"].encode() + b'"' in raw
        copied = FORKED_KEY.search(raw) or (not own and SESSION_KEY.search(raw))
        if not cut["since"] and not copied:
            return False

        # These bytes may be nested in some content, so look at the record itself.
        try:
            record = json.loads(raw)
            made = str(record.get("timestamp") or "")
            link = record.get("forkedFrom")
            origin = link.get("sessionId") if isinstance(link, dict) else record.get("sessionId")
        except (ValueError, AttributeError):
            return bool(cut["since"])

        if not isinstance(origin, str) or origin == cut["sid"]:
            return bool(cut["since"]) and made < cut["since"]
        if origin not in self.origins:
            self.origins[origin] = sessions.vouched_since(origin, cut["profile"])
        return self.origins[origin] is None or made < self.origins[origin]


# --- the uploader ---------------------------------------------------------------------


class Uploader:
    """One run: its connections, what it found blocked, and what it has sent."""

    def __init__(self):
        """Start with fresh configuration and nothing blocked."""
        self.config = state.load_config()
        self.hubs: dict[str, Hub] = {}
        self.blocked: set[str] = set()
        self.problems: dict[str, str] = {}
        self.refused: set[tuple[str, str]] = set()
        self.sent_lines = 0
        self.sent_files = 0

    def refresh(self) -> None:
        """A new trigger: read the configuration again and give every hub a new chance."""
        self.config = state.load_config()
        self.hubs.clear()
        self.blocked.clear()
        self.problems.clear()
        self.refused.clear()

    def usable(self, profile: str | None) -> bool:
        """Whether a profile is paired here and has not failed in this run."""
        return profile in self.config["profiles"] and profile not in self.blocked

    def limits(self, profile: str) -> dict:
        """The size caps of a profile's hub."""
        return state.limits_of(self.config, profile)

    def call(self, profile: str, method: str, path: str, body: bytes, stored, **headers):
        """A request as a profile, retried while the failure is one that passes.

        Returns (status, answer) for anything the caller can act on, and
        raises Blocked when the profile is done for in this run: the hub is
        unreachable, refuses the token, or is not what answered. ``stored``
        checks a 2xx: a proxy's login page is one too, and taking it for the
        hub's word would throw away what we were asked to deliver.
        """
        known = self.config["profiles"][profile]
        if profile not in self.hubs:
            self.hubs[profile] = Hub(known["url"], known["token"])

        # Network failures, 429 and 5xx get a few spaced attempts.
        for delay in (*RETRY_DELAYS, None):
            try:
                status, answer = self.hubs[profile].request(method, path, body, **headers)
                problem = explain(status, answer)
            except (OSError, http.client.HTTPException) as error:
                status, answer, problem = 0, {}, f"cannot reach the hub: {error}"
            if status not in (0, 429) and status < 500:
                break
            if delay is not None:
                time.sleep(scaled(delay))

        if 200 <= status < 300 and not stored(answer):
            status = 0
            problem = "something that is not the hub answered; is there a login or proxy page?"

        # Healthy again, unless something else already failed in this run.
        if 200 <= status < 300 and profile not in self.problems:
            state.set_health(profile, None)

        # A redirect means the address is wrong; following it could leak the token.
        if status in (0, 401, 403, 429) or status >= 500 or 300 <= status < 400:
            self.blocked.add(profile)
            self.failed(profile, problem)
            raise Blocked(problem)
        return status, answer

    def failed(self, profile: str, problem: str) -> None:
        """Note a failure for the log and for `status`. The next trigger tries again."""
        self.problems[profile] = problem
        state.set_health(profile, problem)
        state.log(f"{profile}: {problem}")

    # --- one session

    def serve(self, sid: str) -> bool:
        """``_ship`` a session; whatever is wrong with it must not stop the others."""
        try:
            return self._ship(sid)
        except Exception as error:
            state.log(f"{sid}: {type(error).__name__}: {error}")
            return False

    def _ship(self, sid: str) -> bool:
        """Send what a session has waiting. True if there may be more very soon."""
        # Take stock under the lock, and pick only what needs work.
        with sessions.session(sid) as current:
            if current is None or not current["seen"]:
                return False
            found = sessions.scan(current)
        if sessions.MAIN not in found:
            sessions.drop_if_gone(sid)

        # A session that began with copied history: not a byte before we know whose.
        if not current.get("traced", True):
            return False

        steps = []
        for name, (path, info) in found.items():
            if name in current["files"]:
                if self._next_cut(current, name, path, info.st_size):
                    steps.append((self._ship_lines, name, path))
            elif sessions.blob_waits(current["blobs"][name], info):
                steps.append((self._ship_blob, name, path))
        steps += [(self._ship_attachment, entry, None) for entry in current["spool"]]
        steps = [step for step in steps if (sid, str(step[1])) not in self.refused]

        # One step's failure must not hold up the others: they may be another
        # owner's, on another hub.
        active = False
        for step, what, path in steps:
            try:
                active = step(current, what, path) or active
            except Blocked:
                continue
            except Refused as problem:
                # The hub will not have this file. The next trigger tries again.
                self.refused.add((sid, str(what)))
                self.failed(problem.profile, str(problem))
            except Exception as error:
                state.log(f"{sid}: {type(error).__name__}: {error}")
        return active

    def _describe(self, current: dict) -> dict:
        """The protocol's ``session`` object."""
        return {
            "id": current["id"],
            "cwd": current["cwd"],
            "project": current["project"],
            "entrypoint": current["entrypoint"],
            "plugin_version": VERSION,
        }

    # --- line files

    def _next_cut(self, current: dict, name: str, path: str, size: int) -> dict | None:
        """The first stretch of a file that may be sent now, or None.

        ``limit`` is the file's size at this moment, not "the end": bytes that
        appear later may already be someone else's.
        """
        file = current["files"][name]
        for index, segment in enumerate(file["segments"]):
            limit = size if segment["end"] is None else min(segment["end"], size)
            if self.usable(segment["profile"]) and segment["cursor"] < limit:
                return {
                    "sid": current["id"],
                    "name": name,
                    "path": path,
                    "epoch": file["epoch"],
                    "index": index,
                    "profile": segment["profile"],
                    "cursor": segment["cursor"],
                    "since": segment.get("since"),
                    "limit": limit,
                }
        return None

    def _ship_lines(self, described: dict, name: str, path: str) -> bool:
        """Send a file's waiting lines, batch by batch. True if any cursor moved."""
        moved, lines_limit, as_marker, restarts = False, None, False, 0
        while True:
            # Decide what to read while nobody can change its owner.
            with sessions.session(described["id"]) as current:
                size = os.path.getsize(path)
                sessions.check_rewritten(current, name, path, size)
                cut = self._next_cut(current, name, path, size)
            if not cut:
                return moved
            profile = cut["profile"]
            most = self.limits(profile)["max_request_bytes"]
            batch = Batch(cut, lines_limit, as_marker, longest=most)

            # Only a line that is still being written is left.
            if batch.stop == cut["cursor"]:
                return moved

            if batch.lines:
                payload = {
                    "session": self._describe(described),
                    "file": {"path": name, "epoch": cut["epoch"]},
                    "lines": batch.lines,
                }
                body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()

                # The hub measures the body unpacked, and so do we before asking.
                status, answer = 413, {"error": "too_large"}
                if len(body) <= most:
                    packed = gzip.compress(body, compresslevel=5)
                    headers = {"Content_Type": "application/json", "Content_Encoding": "gzip"}
                    status, answer = self.call(
                        profile, "POST", "/v1/ingest", packed, batch.acknowledged_by, **headers
                    )

                # Too large: half as many lines, and for a single one its marker.
                # But only the hub may decide that; a proxy with a lower limit is
                # a mistake somebody can correct, and the line waits for that.
                if status == 413 and len(batch.lines) == 1 and not _too_large(answer):
                    raise Refused(profile, name, status, _PROXY_LIMIT)
                if status == 413 and not as_marker:
                    lines_limit = len(batch.lines) // 2 or 1
                    as_marker = len(batch.lines) == 1
                    continue

                # The hub holds other bytes at these offsets: a rewrite we did
                # not notice, or our state was lost.
                if status == 409 and restarts < MAX_RESTARTS:
                    restarts += 1
                    self._restart(cut)
                    continue
                if status >= 300:
                    raise Refused(profile, name, status, answer)
                self.sent_lines += len(batch.lines)

            self._commit(cut, batch)
            moved, lines_limit, as_marker = True, None, False

    def _commit(self, cut: dict, batch: Batch) -> None:
        """Move the cursor past a stored batch, if the segment is still the one we read."""
        with sessions.session(cut["sid"]) as current:
            file = current["files"][cut["name"]]
            segment = file["segments"][cut["index"]] if file["epoch"] == cut["epoch"] else None
            if not segment or segment["cursor"] != cut["cursor"]:
                return
            segment["cursor"] = batch.stop
            if batch.withheld:
                segment["withheld"] = segment.get("withheld", 0) + batch.withheld
            if not file["mark"] or batch.stop > file["mark"][0]:
                file["mark"] = [batch.stop, sessions.digest(batch.tail)]

    def _restart(self, cut: dict) -> None:
        """Send a segment again from its start, under an epoch the hub has not seen."""
        with sessions.session(cut["sid"]) as current:
            file = current["files"][cut["name"]]
            if file["epoch"] == cut["epoch"]:
                file["epoch"] += 1
                segment = file["segments"][cut["index"]]
                segment["cursor"], segment["withheld"] = segment["start"], 0
        state.log(f"{cut['sid']} {cut['name']}: conflict, restarted as epoch {cut['epoch'] + 1}")

    # --- whole files

    def _put(self, described: dict, profile: str, path: str, data: bytes | None, **about) -> None:
        """PUT one file; ``data`` None says it is over the cap. Returns once the hub has it."""
        packed = json.dumps(self._describe(described)).encode()
        headers = {
            "Content_Type": about["media_type"] or "application/octet-stream",
            "X_Promptkeep_Sha256": hashlib.sha256(data or b"").hexdigest(),
            "X_Promptkeep_Session": base64.urlsafe_b64encode(packed).decode(),
        }
        if data is None:
            headers["X_Promptkeep_Skipped"] = "too_large"
            headers["X_Promptkeep_Size"] = str(about["size"])

        url = f"/v1/sessions/{described['id']}/files/{urllib.parse.quote(path)}"
        promised = {
            "sha256": headers["X_Promptkeep_Sha256"] if data is not None else "",
            "size": about["size"] if data is None else len(data),
        }
        status, answer = self.call(
            profile,
            "PUT",
            url,
            data or b"",
            lambda said: promised.items() <= said.items(),
            **headers,
        )

        # The hub's cap is lower than it told us when we paired. A proxy's is not
        # a reason to give the file up.
        if status == 413 and not _too_large(answer):
            raise Refused(profile, path, status, _PROXY_LIMIT)
        if status == 413 and data is not None:
            self._put(described, profile, path, None, **about)
            return
        if status >= 300:
            raise Refused(profile, path, status, answer)
        self.sent_files += 1

    def _ship_blob(self, described: dict, name: str, path: str) -> bool:
        """Send a tool result or other whole file. True if it is still being written."""
        with sessions.session(described["id"]) as current:
            info = os.stat(path)
            blob = current["blobs"][name]
        if not self.usable(blob["profile"]) or not sessions.blob_waits(blob, info):
            return False

        # A file touched this very second may be half written; look again shortly.
        if 0 <= time.time() - info.st_mtime < scaled(1):
            return True

        data = None
        if info.st_size <= self.limits(blob["profile"])["max_file_bytes"]:
            with open(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as handle:
                data = handle.read()
        after = os.stat(path)
        if (after.st_size, after.st_mtime_ns) != (info.st_size, info.st_mtime_ns):
            return True

        media_type = mimetypes.guess_type(name)[0]
        about = {"media_type": media_type, "size": info.st_size}
        self._put(described, blob["profile"], name, data, **about)
        with sessions.session(described["id"]) as current:
            current["blobs"][name]["sent"] = [info.st_size, info.st_mtime_ns]
        return False

    def _ship_attachment(self, described: dict, entry: dict, _path: None) -> bool:
        """Send a file the user attached, from the copy the hook made, then drop the copy."""
        if not self.usable(entry["profile"]):
            return False

        # An oversized one was never read, so its name and size stand in for its hash.
        data, copy = None, None
        key = hashlib.sha256(f"{entry['name']}:{entry['size']}".encode()).hexdigest()
        if entry["copy"]:
            copy = state.folder("spool") / entry["copy"]
            data = copy.read_bytes()
            key = hashlib.sha256(data).hexdigest()

        path = f"attachments/{key[:12]}-{entry['name']}"
        media_type = entry["media_type"] or mimetypes.guess_type(entry["name"])[0]
        about = {"media_type": media_type, "size": entry["size"]}
        self._put(described, entry["profile"], path, data, **about)
        with sessions.session(described["id"]) as current:
            current["spool"].remove(entry)
        if copy:
            copy.unlink()
        return False


# --- running --------------------------------------------------------------------------


def _claim_notes() -> set[str]:
    """Take the notes hooks left: session ids, and perhaps EVERYTHING."""
    names = set()
    for note in state.folder("wake").iterdir():
        note.unlink()
        names.add(note.name)
    return names


def _work(uploader: Uploader) -> None:
    """Serve notes until no new ones come and the noted sessions stop growing.

    The transcript is written behind the hook's back, so the end of a turn can
    reach the disk after the hook that announced it. Hence the watching.
    """
    watched: set[str] = set()
    served: set[str] = set()
    quiet = 0.0
    while quiet < WATCH_SECONDS:
        notes = _claim_notes()
        if notes:
            quiet = 0.0
            uploader.refresh()
            watched |= notes - {EVERYTHING}

        # A sweep: every session, for whatever it has left.
        if EVERYTHING in notes:
            for sid in sessions.known():
                uploader.serve(sid)
                served.add(sid)

        for sid in watched:
            if uploader.serve(sid):
                quiet = 0.0
        time.sleep(scaled(0.5))
        quiet += 0.5

    # Whatever could not go now must survive until it can.
    for sid in served | watched:
        sessions.keep(sid)


def main() -> int:
    """The detached uploader: at most one at a time, and no trigger goes unserved.

    A hook leaves its note before it looks at the lock. So either we see the
    note in the check after releasing, or the hook saw the lock free and
    started an uploader of its own.
    """
    try:
        while any(state.folder("wake").iterdir()):
            fd = state.try_lock("uploader")
            if fd is None:
                return 0
            try:
                _work(Uploader())
            finally:
                os.close(fd)
    except Exception as error:
        state.log(f"uploader failed: {type(error).__name__}: {error}")
    return 0


def run_now(sids: list[str]) -> Uploader | None:
    """Upload these sessions in the foreground; None if another upload will not finish."""
    deadline = time.monotonic() + 60
    fd = state.try_lock("uploader")
    while fd is None:
        if time.monotonic() > deadline:
            return None
        time.sleep(0.1)
        fd = state.try_lock("uploader")

    # A few rounds, for files that were still being written in the first.
    uploader = Uploader()
    try:
        left = sids
        for _ in range(5):
            left = [sid for sid in left if uploader.serve(sid)]
            if not left:
                break
            time.sleep(scaled(1))
        for sid in sids:
            sessions.keep(sid)
    finally:
        os.close(fd)

    # A hook that found the lock taken counted on us to see its note.
    if any(state.folder("wake").iterdir()):
        wake_uploader()
    return uploader
