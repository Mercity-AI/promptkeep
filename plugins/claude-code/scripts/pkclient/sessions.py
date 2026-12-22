"""Which bytes of which file belong to whom: the per-session state and its rules.

Claude Code keeps a session as ``<id>.jsonl`` plus a directory ``<id>/`` with
sub-agent transcripts and tool results, and two more directories elsewhere (see
``BESIDE``). The transcript is the upload queue; this
module only remembers positions in it. One JSON file per session::

    transcript, cwd, project, entrypoint    where it is and how it was started
    profile, why                            who owns what comes next (null: nobody)
    held                                    why nobody does, if somebody still might:
                                            "undecided" (`use` will say) or "handover"
    used                                    whether anybody typed anything in it yet
    traced                                  false while a session that began with copied
                                            history has not been compared with its origin
    files   path -> {"epoch", "mark", "segments"}            JSONL, sent line by line
    blobs   path -> {"profile", "sent", "sealed"}            everything else, sent whole
    spool   attachments copied aside at the moment they were submitted

A **segment** is a byte range with one owner: ``{"profile", "start", "end", "cursor"}``,
``end`` null while it is still growing. A line belongs to the segment its *first*
byte falls in, so a cut may land in the middle of a line that is still being
written. Bytes nobody owns are never sent. When that is only because we could not
tell whose they were, the segment says ``claimable`` and ``import`` may assign it.

A session changes hands only while it is unused, whether by `use`, by resuming it or
through the environment. Later, a reply or a sub-agent of
the person before may still be under way, and no position in a file separates it
from what the next one types. So the rest of the session is withheld, sub-agents
already running stay with their owner, and the next person goes on in a new one.

Position alone does not make a line its owner's. A fork starts with copies of
older records, and Claude Code keeps repeating titles and the last prompt, which
may quote whoever was there before. So a segment that begins after somebody
else's content says ``since``: of the main transcript, only records stamped
later than that are sent (see ``upload.Batch``). That goes for sub-agents too.
``withheld`` counts the bytes passed over; `import` can send them after all.

``mark`` is ``[offset, hash of the bytes just before it]`` for the furthest
position we rely on. If it stops matching, the file was rewritten underneath us.

Claude Code deletes old transcripts, sent or not. What is still waiting when an
upload ends is therefore hard-linked under ``kept/<id>/``: no extra space, the same
bytes, and they stay until they are sent (see ``keep``).

Hooks and the uploader both write this state. Each change happens inside
``session()``, which holds the session's lock and reads it afresh.
"""

from __future__ import annotations

import filecmp
import glob
import hashlib
import json
import os
import re
import shutil
import time
import uuid
import zlib
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import state

MARK_BYTES = 4096

# How far into a transcript its first message is looked for.
HEAD_BYTES = 4 * 1024 * 1024
MAIN = "main.jsonl"

# What Claude Code keeps about a session outside its project directory, each in a
# folder named after the session: images as the user uploaded them (a transcript
# may hold a smaller version), and files as they were before Claude edited them.
UPLOADS = "uploads"
HISTORY = "file-history"
BESIDE = (UPLOADS, HISTORY)

# Claude Code's cache of a title that the transcript's own records already carry.
IGNORED = ("custom-title.json",)
FORGET_AFTER_DAYS = 30


# --- state files ----------------------------------------------------------------------


def _state_file(sid: str) -> Path:
    """Where a session's state is kept."""
    return state.home() / "sessions" / f"{sid}.json"


def peek(sid: str) -> dict | None:
    """A session's state for reading only. Writes are atomic, so no lock is needed."""
    return state.read_json(_state_file(sid))


@contextmanager
def session(sid: str, create: bool = False):
    """Lock a session, yield its state (None if unknown), and save what changed.

    The lock is one of 256 shared by hash, so lock files never pile up. Hold
    it for file bookkeeping only, never across a request.
    """
    with state.lock(f"session-{zlib.crc32(sid.encode()) % 256:02x}"):
        current = peek(sid)
        if current is None and create:
            current = {"id": sid, "seen": False, "used": False, "held": None}
            current.update(files={}, blobs={}, spool=[])

        before = json.dumps(current)
        yield current

        if current is not None and json.dumps(current) != before:
            state.folder("sessions")
            state.write_json(_state_file(sid), current)


def known() -> list[str]:
    """Every session this machine has state for, most recently touched first."""
    files = [path for path in state.folder("sessions").glob("*.json") if path.name[0] != "."]
    files.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return [path.stem for path in files]


def drop_if_gone(sid: str) -> None:
    """Forget a session whose transcript Claude Code itself deleted long ago."""
    with session(sid) as current:
        old = time.time() - _state_file(sid).stat().st_mtime > FORGET_AFTER_DAYS * 86400
        waits = current["spool"] or _kept(sid).exists()
        if old and not waits and not os.path.exists(current.get("transcript") or ""):
            _state_file(sid).unlink()


# --- files on disk --------------------------------------------------------------------


def valid_path(path: str) -> bool:
    """Whether the hub accepts this path (see "Write endpoints" in PROTOCOL.md)."""
    if len(path) > 512 or "\\" in path or re.search(r"[\x00-\x1f\x7f-\x9f\ud800-\udfff]", path):
        return False
    return all(part not in ("", ".", "..") for part in path.split("/"))


def files_on_disk(current: dict) -> dict[str, tuple[str, os.stat_result]]:
    """Every file of the session: hub path -> (local path, stat). Symlinks are skipped.

    A link could point anywhere, and following it would send whatever is there.
    A file Claude Code deleted is found where ``keep`` put it, if it was waiting.
    """
    transcript = current.get("transcript")
    if not transcript:
        return {}
    found = {}

    def add(relative: str, path: str) -> None:
        """Record one regular file under its hub path."""
        if relative in IGNORED or not valid_path(relative):
            return
        if os.path.isfile(path) and not os.path.islink(path):
            found[relative] = (path, os.stat(path))

    # What was kept first, then the session's directory, then the transcript:
    # the later one wins a name, so a live file always beats its kept link.
    root = transcript[: -len(".jsonl")]
    roots = [(str(_kept(current["id"])), "")] if current.get("id") else []
    config, sid = os.path.dirname(os.path.dirname(os.path.dirname(root))), os.path.basename(root)
    roots += [(os.path.join(config, name, sid), f"{name}/") for name in BESIDE]
    for top, prefix in [*roots, (root, "")]:
        for folder, _, names in [] if os.path.islink(top) else os.walk(top):
            for name in names:
                path = os.path.join(folder, name)
                add(prefix + os.path.relpath(path, top).replace(os.sep, "/"), path)
    add(MAIN, transcript)
    return found


def _kept(sid: str) -> Path:
    """Where links to a session's waiting files are."""
    return state.home() / "kept" / sid


def kept_transcripts() -> list[Path]:
    """The former paths of transcripts that Claude Code deleted and ``keep`` still has."""
    paths = [Path((peek(sid) or {}).get("transcript") or "") for sid in known()]
    return [path for path in paths if not path.exists() and transcript_of(path).exists()]


def transcript_of(path: Path) -> Path:
    """Where a transcript can be read: in its place, or where ``keep`` linked it."""
    return path if path.exists() else _kept(path.stem) / MAIN


def keep(sid: str) -> None:
    """Link every file that still has something waiting, and drop the links that are done with.

    A link rather than a copy: it takes no space, follows what is appended, and
    outlives the deletion of the original. It needs one file system for both,
    which a home directory normally is; elsewhere we can only say so in the log.
    """
    # Look again first: a background agent may have started a file since the last scan.
    with session(sid) as current:
        if current is None or not current["seen"]:
            return
        scan(current)
        waits = {name: path for name, path, _, _ in _waiting_files(current)}

    # Links to what has been sent, or to a file that was since replaced.
    for folder, _, names in list(os.walk(_kept(sid))):
        for name in names:
            link = os.path.join(folder, name)
            source = waits.get(os.path.relpath(link, _kept(sid)).replace(os.sep, "/"))
            if source is None or not os.path.samefile(source, link):
                os.unlink(link)

    for name, path in waits.items():
        link = _kept(sid) / name
        if link.exists():
            continue
        state.folder("kept", sid, *Path(name).parts[:-1])
        try:
            os.link(path, link)
        except OSError as error:
            state.log(f"{sid} {name}: cannot be kept beyond Claude Code's own copy: {error}")

    if not waits:
        shutil.rmtree(_kept(sid), ignore_errors=True)


def _stamp(info: os.stat_result) -> list[int]:
    """What tells one content of a whole file from the next."""
    return [info.st_size, info.st_mtime_ns]


def digest(tail: bytes) -> str:
    """The hash half of a mark, over at most the last MARK_BYTES of ``tail``."""
    return hashlib.sha256(tail[-MARK_BYTES:]).hexdigest()[:32]


def _mark_at(path: str, offset: int) -> list:
    """The mark for a position in a file."""
    with open(path, "rb") as handle:
        handle.seek(max(0, offset - MARK_BYTES))
        return [offset, digest(handle.read(min(offset, MARK_BYTES)))]


# --- segments -------------------------------------------------------------------------


def _segment(profile: str | None, start: int, end: int | None = None, **extra) -> dict:
    """A fresh segment with nothing of it sent yet."""
    return {"profile": profile, "start": start, "end": end, "cursor": start, **extra}


def _open(current: dict, start: int) -> dict:
    """A segment for whatever the session's current profile writes from ``start`` on."""
    extra = {"since": current["since"]} if current.get("since") else {}
    return _segment(current["profile"], start, **extra, **_holding(current))


def _holding(current: dict) -> dict:
    """The marks on content nobody owns yet: `import` may claim it, and `use` if undecided."""
    held = current.get("held")
    return {"claimable": True, "undecided": held == "undecided"} if held else {}


def _not_alone(current: dict, grace: float = 0) -> None:
    """From this moment on, the session holds content that is not its owner's.

    ``grace`` is for when a prompt brought us here: its record is stamped a
    little before its hook runs. Never otherwise, or the last words of the
    person before would pass for the next one's.
    """
    moment = datetime.now(timezone.utc) - timedelta(seconds=grace)  # noqa: UP017 (3.9)
    current["since"] = moment.isoformat(timespec="milliseconds")[:-6] + "Z"


def _disown(current: dict, file: dict, path: str, size: int, claimable: bool) -> None:
    """Give what a file holds now to nobody, and what is written next to the owner."""
    file["segments"] = [_segment(None, 0, size, claimable=claimable), _open(current, size)]
    file["mark"] = _mark_at(path, size)


def check_rewritten(current: dict, name: str, path: str, size: int) -> None:
    """Start a file over under a new epoch if its content changed under our mark.

    With one owner the whole file is still theirs, so it is sent again. (Not
    always the session's present one: see ``withhold``.) With several, the boundaries between them no longer mean anything and any guess
    could hand one person's words to another: what is there now goes to
    nobody, and only what follows to the current owner. `import` can claim it,
    unless part of the file had been switched off, which is a promise not to
    send it.
    """
    file = current["files"][name]
    mark = file["mark"]
    if not mark or (size >= mark[0] and _mark_at(path, mark[0]) == mark):
        return

    file["epoch"] += 1
    owners = {(s["profile"], bool(s.get("claimable"))) for s in file["segments"]}
    if len(owners) == 1:
        again = {**file["segments"][-1], "start": 0, "end": None, "cursor": 0}
        file["segments"], file["mark"] = [again], None
        return

    private = any(s["profile"] is None and not s.get("claimable") for s in file["segments"])
    _not_alone(current)
    _disown(current, file, path, size, claimable=not private)
    state.log(f"{current['id']} {name} was rewritten and had several owners: withheld {size} bytes")


def scan(current: dict, existing_is_unknown: bool = False) -> dict:
    """Bring the state in line with the files on disk, and return those files.

    A file seen for the first time belongs to the session's current profile.
    ``existing_is_unknown`` is for a session that was there before we were:
    whatever it already holds was written by we do not know whom.
    """
    found = files_on_disk(current)
    if MAIN in found:
        _remember_first(current)
    _trace(current)
    for name, (path, info) in found.items():
        if name.endswith(".jsonl"):
            # A line stream: new, or possibly rewritten since we last looked.
            if name in current["files"]:
                check_rewritten(current, name, path, info.st_size)
                continue
            file = {"epoch": 0, "mark": None, "segments": [_open(current, 0)]}
            if existing_is_unknown and info.st_size:
                _disown(current, file, path, info.st_size, claimable=True)
            current["files"][name] = file

        elif name not in current["blobs"]:
            # A whole file. Sealed: later content is not known to be its owner's.
            blob = {"profile": current["profile"], "sent": None, "sealed": None}
            blob.update(_holding(current))
            if existing_is_unknown:
                blob.update(profile=None, sealed=_stamp(info), claimable=True, undecided=False)
            current["blobs"][name] = blob
            _credit(current, name, path)
    return found


# --- copies of another session --------------------------------------------------------


def _first_uuid(path: str) -> str | None:
    """The id of a transcript's first message, which a fork shares with its origin."""
    try:
        with open(path, "rb") as handle:
            for line in handle.readlines(HEAD_BYTES):
                record = json.loads(line) if b'"uuid"' in line else None
                if isinstance(record, dict) and isinstance(record.get("uuid"), str):
                    return record["uuid"]
    except (OSError, ValueError):
        pass
    return None


def _trace(current: dict) -> None:
    """Find out whose history a forked session began with, once there is something to compare.

    Claude Code does not say where a --fork-session came from, but the copied
    records keep their ids, so the origin is the transcript in the same folder
    that begins with the same one. If all of it was this profile's, so is all
    of the fork, down to the records that bear no date. If any of it was
    somebody else's or unclaimed, the fork is a used session changing hands,
    and if any was private, so is the fork: it goes on quoting its origin. If
    we do not know, only what is dated after the fork is sent.
    """
    if current.get("traced", True) or current["profile"] is None:
        return
    first = _remember_first(current)
    if first is None:
        # Too early to tell, unless there is plenty and still no message in it.
        path = transcript_of(Path(current["transcript"]))
        current["traced"] = path.exists() and path.stat().st_size > HEAD_BYTES
        return
    current["traced"] = True

    # An origin whose content was private makes the copy private too. One that
    # had anybody else in it, or nobody who would own up to it, is not ours.
    origins = _origins(current, first)
    known_ones = [origin for origin in map(peek, origins) if origin and origin["seen"]]
    if any(_private(origin) for origin in known_ones):
        _make_private(current)
    elif any(origin["held"] or _people(origin) - {current["profile"]} for origin in known_ones):
        _disclaim(current)
    elif origins and all(vouched_since(sid, current["profile"]) == "" for sid in origins):
        _vouch(current)


def _remember_first(current: dict) -> str | None:
    """The session's first message id, kept in its state so that it outlives the transcript."""
    if not current.get("first"):
        current["first"] = _first_uuid(str(transcript_of(Path(current["transcript"]))))
    return current["first"]


def _origins(current: dict, first: str) -> set[str]:
    """The other sessions that begin with this message, still on disk or only remembered."""
    folder = glob.escape(os.path.dirname(current["transcript"]))
    paths = [path for path in glob.glob(f"{folder}/*.jsonl") if _first_uuid(path) == first]
    remembered = [sid for sid in known() if (peek(sid) or {}).get("first") == first]
    return {*(Path(path).stem for path in paths), *remembered} - {current["id"]}


def _private(current: dict) -> bool:
    """Whether any part of a session was switched off, which nothing takes back."""
    segments = [segment for file in current["files"].values() for segment in file["segments"]]
    owned = [*segments, *current["blobs"].values()]
    off = current["profile"] is None and not current["held"]
    return off or any(item["profile"] is None and not item.get("claimable") for item in owned)


def _make_private(current: dict) -> None:
    """A copy of something private: as if it had been switched off from the start."""
    current.update(profile=None, held=None, why=PRIVATE_COPY)
    for file in current["files"].values():
        file["segments"] = [_segment(None, 0)]
    for blob in current["blobs"].values():
        blob.update(profile=None, claimable=False, undecided=False)


def _vouch(current: dict) -> None:
    """The whole session is its owner's after all, so send what was passed over for want of proof."""
    current["since"] = None
    for file in current["files"].values():
        for segment in file["segments"]:
            if segment.pop("since", None) or segment.get("withheld"):
                segment["cursor"], segment["withheld"] = segment["start"], 0


def _people(current: dict | None) -> set[str]:
    """Everybody who owns a part of a session."""
    if not current:
        return set()
    segments = [segment for file in current["files"].values() for segment in file["segments"]]
    owned = {item["profile"] for item in [*segments, *current["blobs"].values()]}
    return (owned | {current["profile"]}) - {None}


def _disclaim(current: dict) -> None:
    """A fork of somebody else's session: none of it is recorded, though `import` may claim it."""
    current.update(profile=None, held="handover", why=HANDOVER)
    for file in current["files"].values():
        file["segments"] = [_segment(None, 0, claimable=True)]
    for blob in current["blobs"].values():
        blob.update(profile=None, claimable=True, undecided=False)


def _credit(current: dict, name: str, path: str) -> None:
    """Take a whole file from a session's owner if it is a copy of somebody else's.

    A fork may start with copies of its origin's files, made at any moment and
    with nothing on them to say so. The same bytes under the same name in
    another session are such a copy; anything else is new, so its owner's.
    """
    blob = current["blobs"][name]
    if not current.get("since") or blob["profile"] is None:
        return

    # Where another session would have it: beside the projects, or with its transcript.
    projects = os.path.dirname(os.path.dirname(current["transcript"]))
    kind, _, rest = name.partition("/")
    if kind in BESIDE:
        base, inside = os.path.join(os.path.dirname(projects), kind), rest
    else:
        base, inside = os.path.join(projects, "*"), name
    pattern = os.path.join(base if "*" in base else glob.escape(base), "*", glob.escape(inside))
    depth = len(Path(inside).parts)

    for twin in glob.glob(pattern):
        sid = Path(twin).parts[-depth - 1]
        if sid == current["id"] or not filecmp.cmp(path, twin, shallow=False):
            continue
        theirs = ((peek(sid) or {}).get("blobs") or {}).get(name) or {"claimable": True}
        if theirs.get("profile") != blob["profile"]:
            private = theirs.get("profile") is None and not theirs.get("claimable")
            blob.update(profile=None, claimable=not private, undecided=False)
            return


# --- changing hands -------------------------------------------------------------------

HANDOVER = "it holds somebody else's work; type /clear and what follows is yours"
PRIVATE_COPY = "it copies a session that was switched off; type /clear to be recorded again"


def switch(current: dict, name: str | None, why: str, grace: float = 0) -> None:
    """From here on the session is ``name``'s; everything already written is not.

    Only for a session nobody has used yet, for ``off``, and to ask again who
    is there: in any other case what the last person set in motion may still
    be writing, and ``withhold`` is the safe answer.

    Cuts every line file at its present end. Whole files keep the owner they
    were found under, and are sealed: if one changes after the switch, its new
    content is a mix of two people and goes to neither.
    """
    # Files nobody has looked at yet were written under the outgoing profile.
    found = scan(current)
    profile, held = state.owner(name), "undecided" if name == "ask" else None
    current["why"] = why
    if (profile, held) == (current["profile"], current.get("held")):
        return
    current.update(profile=profile, held=held)
    if MAIN in found and found[MAIN][1].st_size:
        _not_alone(current, grace)

    for file_name in current["files"]:
        _cut(current, file_name, found)
    _seal(current, found)


def withhold(current: dict, why: str = HANDOVER) -> None:
    """Stop recording a session that somebody else is about to go on with.

    What the owner's sub-agents still write is the owner's. The transcript
    itself may get the owner's last reply or the next person's first words, in
    any order, so nobody gets the rest of it unless `import` says whose it was.
    """
    found = scan(current)
    current.update(profile=None, held="handover", why=why)
    if MAIN in current["files"]:
        _cut(current, MAIN, found)
    _seal(current, found)


def decide(current: dict, profile: str, why: str) -> None:
    """Somebody said whose an undecided session is: all of it so far, and what follows.

    Unless a part of it is already somebody else's, or turns out to be a copy
    of that. Then this is a used session changing hands after all.
    """
    found = scan(current)
    if _people(current) - {profile}:
        withhold(current)
        return
    undecided = [name for name, blob in current["blobs"].items() if blob.get("undecided")]
    claim(current, profile, only="undecided")
    current.update(profile=profile, held=None, why=why)

    # The same person before and after a resume: nothing in it is anybody else's.
    main = current["files"].get(MAIN)
    if main and all(s["profile"] == profile for s in main["segments"]):
        if not main["segments"][0].get("since"):
            _vouch(current)

    # Asking had sealed the files, in case the answer was another one.
    for blob in current["blobs"].values():
        if blob["profile"] == profile:
            blob["sealed"] = None

    # Now that there is a name to compare with.
    _trace(current)
    for name in undecided:
        if name in found and current["profile"]:
            _credit(current, name, found[name][0])


def reopen(current: dict, config: dict, resumed: bool, grace: float) -> None:
    """A session we know goes on in what may be another person's hands.

    The environment and a choice made in this Claude say who is there; a
    folder rule or the machine's default only guess. So if the first differ
    from the owner the session changes hands, and if only a guess does, it
    asks again. What was switched off stays off.
    """
    forced, chosen = state.forced_profile(), state.recall_choice()
    if not (forced or resumed) or current["held"] == "handover":
        return
    if current["profile"] is None and not current["held"]:
        return
    name, why = state.resolve(config, current["cwd"], chosen)
    if name == current["profile"]:
        return

    # Nobody claimed it so far. Only the environment can't be asked to.
    if current["held"] == "undecided" and not forced:
        return
    if name == "off" and (forced or chosen) or not current["used"]:
        switch(current, name, why, grace)
    elif forced or chosen:
        withhold(current)
    else:
        switch(current, "ask", "resumed, and nobody said by whom", grace)


def _cut(current: dict, name: str, found: dict) -> None:
    """End a line file's last segment at its present end; the session's owner opens the next."""
    file = current["files"][name]
    last = file["segments"][-1]

    # Gone, for now at least. Should it come back, nobody can say whose it
    # is: with two owners and a mark that never matches, it counts as rewritten.
    if name not in found:
        last["end"] = last["start"]
        file["segments"].append(_open(current, last["start"]))
        file["mark"] = [last["start"], "gone"]
        return
    path, info = found[name]

    # Nothing was written under the outgoing profile: just hand it over.
    if last["start"] >= info.st_size:
        file["segments"][-1] = _open(current, last["start"])
        return

    last["end"] = info.st_size
    file["segments"].append(_open(current, info.st_size))
    file["mark"] = _mark_at(path, info.st_size)


def _seal(current: dict, found: dict) -> None:
    """Freeze every whole file as it is now; what it becomes later may be a mix."""
    for name, blob in current["blobs"].items():
        if name in found and not blob["sealed"]:
            blob["sealed"] = _stamp(found[name][1])


# --- what a hook reports --------------------------------------------------------------


def session_id_of(event: dict) -> str | None:
    """The session a hook event is about: its transcript's file name, per the contract."""
    for candidate in (Path(str(event.get("transcript_path") or "")).stem, event.get("session_id")):
        if isinstance(candidate, str) and state.SESSION_ID.fullmatch(candidate):
            return candidate
    return None


def observe(current: dict, event: dict, config: dict) -> None:
    """Take in a hook event; the first one of a session decides whose it is."""
    transcript = event.get("transcript_path")
    if isinstance(transcript, str) and transcript.endswith(".jsonl"):
        current["transcript"] = transcript
        current["project"] = os.path.basename(os.path.dirname(transcript))

    # A prompt's record may be stamped just before its hook runs, so then "from
    # now on" means from a moment ago. Our own commands are not use of a session.
    prompted = event.get("hook_event_name") == "UserPromptSubmit"
    grace = 2 if prompted else 0
    if prompted and not str(event.get("prompt") or "").lstrip().startswith("/promptkeep:"):
        current["used"] = True

    source = event.get("source")
    if current["seen"]:
        reopen(current, config, source == "resume", grace)
        return

    cwd = event.get("cwd")
    current["cwd"] = cwd if isinstance(cwd, str) else None
    current["entrypoint"] = os.environ.get("CLAUDE_CODE_ENTRYPOINT")

    # /clear, /branch and /resume go on in the same process, with the same
    # person at it. A new process has dropped any choice (see ``hook.handle``).
    chosen = current.pop("chosen", None) or state.recall_choice()
    name, current["why"] = state.resolve(config, current["cwd"], chosen)
    current["profile"], current["held"] = state.owner(name), None
    if name == "ask":
        current["held"] = "undecided"

    # A session that starts now is wholly its owner's. One we meet halfway
    # (paired mid-session, or resumed from before pairing) could have been
    # anyone's until now, so only what follows is. A fork's file is new, but
    # begins with copies of older records that may be anyone's too.
    if source not in ("startup", "clear"):
        current["used"] = True
        current["traced"] = False
        _not_alone(current, grace)
    scan(current, existing_is_unknown=source not in ("startup", "clear", "fork"))
    current["seen"] = True


def spool(current: dict, attachments: list, limit: int) -> None:
    """Copy submitted attachments aside, bound to whoever is submitting them.

    The originals can be temporary files that are gone before the uploader
    runs. Only one that is over the size cap is not copied, just noted.
    """
    for attachment in attachments:
        path = attachment.get("file_path") if isinstance(attachment, dict) else None
        nobody = current["profile"] is None and not current.get("held")
        if nobody or not isinstance(path, str) or not os.path.isfile(path):
            continue

        # A pasted image Claude Code saved with the session is swept like the rest.
        transcript = current.get("transcript")
        if transcript and path.startswith(transcript[: -len(".jsonl")] + os.sep):
            continue

        # A name the hub accepts as the last part of a path, extension kept.
        name = re.sub(r"[\x00-\x1f\x7f-\x9f\ud800-\udfff\\/]", "_", os.path.basename(path))[-120:]
        size = os.path.getsize(path)
        media_type = str(attachment.get("media_type"))
        entry = {
            "profile": current["profile"],
            "name": name,
            "media_type": media_type if re.fullmatch(r"[\w.+-]+/[\w.+-]+", media_type) else None,
            "size": size,
            "copy": None,
            **_holding(current),
        }
        if size <= limit:
            entry["copy"] = f"{current['id']}-{uuid.uuid4().hex}"
            shutil.copyfile(path, state.folder("spool") / entry["copy"])
        current["spool"].append(entry)


# --- questions about a session --------------------------------------------------------


def vouched_since(sid: str, profile: str) -> str | None:
    """From which timestamp on a session's records are known to be ``profile``'s.

    "" is from its very beginning, None is never: the session is unknown here,
    or somebody else, or nobody, owns a part of it.
    """
    current = peek(sid) if state.SESSION_ID.fullmatch(sid) else None
    file = (current or {}).get("files", {}).get(MAIN)
    if not file or any(segment["profile"] != profile for segment in file["segments"]):
        return None
    if not current.get("traced", True):
        return None
    return max(segment.get("since") or "" for segment in file["segments"])


def blob_waits(blob: dict, info: os.stat_result) -> bool:
    """Whether a whole file still has to be sent, and may be."""
    stamp = _stamp(info)
    return blob["profile"] is not None and stamp != blob["sent"] and blob["sealed"] in (None, stamp)


def _waiting_files(current: dict) -> list[tuple[str, str, str | None, int]]:
    """(hub path, local path, owner, bytes) of everything on disk the hub does not have yet.

    Without an owner only what `import` could still assign counts; what was
    switched off is not waiting for anything.
    """
    rows = []
    for name, (path, info) in files_on_disk(current).items():
        # Lines past each cursor, up to the segment's end or the file's.
        for segment in current["files"].get(name, {}).get("segments", []):
            end = info.st_size if segment["end"] is None else min(segment["end"], info.st_size)
            if segment["profile"] is not None or segment.get("claimable"):
                rows.append((name, path, segment["profile"], end - segment["cursor"]))
            rows.append((name, path, None, segment.get("withheld", 0)))

        # Whole files.
        blob = current["blobs"].get(name)
        if blob and (blob_waits(blob, info) or blob.get("claimable")):
            rows.append((name, path, blob["profile"], info.st_size))

        # One that changed after it was sealed: its owner's, unless `off` was involved.
        elif blob and blob["profile"] and blob["sealed"] not in (None, _stamp(info)):
            if not _private(current):
                rows.append((name, path, None, info.st_size))
    return [row for row in rows if row[3] > 0]


def waiting(current: dict) -> dict:
    """Bytes not on the hub yet, by profile. Under None: bytes `import` could claim."""
    totals: dict = {}
    spooled = [(entry["profile"], entry["size"]) for entry in current["spool"]]
    for profile, size in [*((row[2], row[3]) for row in _waiting_files(current)), *spooled]:
        totals[profile] = totals.get(profile, 0) + size
    return totals


def claim(current: dict, profile: str, only: str = "claimable") -> None:
    """Give what nobody owns yet to ``profile``; ``only`` names the mark it must bear."""
    segments = [segment for file in current["files"].values() for segment in file["segments"]]
    for item in [*segments, *current["blobs"].values(), *current["spool"]]:
        if item.get(only):
            item["profile"] = profile
            item.pop("claimable", None)
            item.pop("undecided", None)

    # `import` also vouches for what became of the owner's files after a cut.
    if only == "claimable" and not _private(current):
        for blob in current["blobs"].values():
            if blob["profile"] == profile:
                blob["sealed"] = None

    # And for what was passed over in the owner's own segments.
    for segment in segments if only == "claimable" else []:
        if segment["profile"] == profile and (segment.get("withheld") or segment.get("since")):
            segment.pop("since", None)
            segment["cursor"], segment["withheld"] = segment["start"], 0


def assign(current: dict, profile: str, sure: bool) -> None:
    """What `import` does: give a session's ownerless content to a profile.

    ``sure`` is for a session somebody named by its id, which is believed even
    of a fork whose origin says otherwise. Not of a private one, though.
    """
    scan(current)
    mine = {"profile": profile, "held": None, "why": "imported"}
    if not current.get("traced", True) or current["held"] == "undecided":
        before = {key: current[key] for key in mine}
        current.update(mine)
        _trace(current)
        if _private(current) and current["why"] == PRIVATE_COPY:
            return
        if current["held"] == "handover" and not sure:
            return

        # It has no message to trace it by and may never get one, but it has an owner now.
        current["traced"] = True
        if before["held"] != "undecided" and before["profile"] is None:
            current.update(before)
    claim(current, profile)


def rewind(current: dict) -> None:
    """Forget what was sent, so that a hub restored from an old backup gets it again."""
    for file in current["files"].values():
        for segment in file["segments"]:
            segment["cursor"], segment["withheld"] = segment["start"], 0
    for blob in current["blobs"].values():
        blob["sent"] = None
