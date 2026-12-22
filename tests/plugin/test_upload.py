"""Does everything arrive, once, however badly the network or the files behave?"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from .conftest import PLUGIN, Laptop, wait_for

SYSTEM_PYTHON = "/usr/bin/python3"
PASTED = b"\x89PNG pasted"


@pytest.fixture
def paired(laptop):
    """A laptop with one person on it."""
    laptop.pair("ana")
    return laptop


@pytest.mark.parametrize("python", [os.path.realpath(sys.executable), SYSTEM_PYTHON])
def test_a_whole_session_arrives(python, tmp_path, hub):
    """The main path, end to end, also under the oldest Python the plugin supports."""
    if not Path(python).exists():
        pytest.skip(f"{python} is not installed")
    laptop = Laptop(tmp_path / "laptop", hub, python)
    laptop.pair("ana")

    # The transcript does not exist yet when the session starts.
    session = laptop.session()
    assert "recording this session as ana" in session.start()
    session.write("first", "grüße, 世界 \u2028 done")
    session.write("a helper's work", to="subagents/agent-1.jsonl")
    (session.folder / "subagents" / "agent-1.meta.json").write_text('{"kind":"helper"}')
    (session.folder / "tool-results").mkdir()
    (session.folder / "tool-results" / "shot 1.png").write_bytes(b"\x89PNG made up")
    (session.folder / "tool-results" / "link.txt").symlink_to(laptop.home / "config.json")

    # The attachment is gone by the time anyone looks at it.
    pasted = tmp_path / "pasted: 1.png"
    pasted.write_bytes(PASTED)
    attached = {"type": "image", "media_type": "image/png", "file_path": str(pasted)}
    kept = {**attached, "file_path": str(session.folder / "tool-results" / "shot 1.png")}
    session.hook("UserPromptSubmit", prompt="look", attachments=[attached, kept])
    pasted.unlink()

    for event in ("SubagentStop", "PreCompact", "Interrupt", "StopFailure", "Stop"):
        assert session.hook(event) == ""
    session.hook("SessionEnd", reason="other")
    laptop.idle()

    # Every line is there, verbatim, at its byte offset.
    raw = session.path.read_bytes()
    stored = hub.stored("ana", session.id)
    assert b"".join(text.encode() + b"\n" for _, _, text in stored) == raw
    assert all(raw[offset:].startswith(text.encode()) for _, offset, text in stored)
    assert hub.says("ana", session.id, "subagents/agent-1.jsonl") == ["a helper's work"]

    # So is every file, but not what a link points to.
    files = {name: file for (_, _, name), file in hub.files.items()}
    pasted_as = f"attachments/{hashlib.sha256(PASTED).hexdigest()[:12]}-pasted: 1.png"
    helper = "subagents/agent-1.meta.json"
    assert sorted(files) == [pasted_as, helper, "tool-results/shot 1.png"]
    assert files["tool-results/shot 1.png"]["body"] == b"\x89PNG made up"
    assert (files[pasted_as]["body"], files[pasted_as]["type"]) == (PASTED, "image/png")
    assert list((laptop.home / "spool").iterdir()) == []

    # And the hub was told where it all came from.
    about = hub.sessions[session.id]
    assert about["cwd"] == str(session.cwd) and about["project"] == "-made-up-project"
    assert about["entrypoint"] == "cli"
    manifest = json.loads((PLUGIN / ".claude-plugin" / "plugin.json").read_text())
    assert about["plugin_version"] == manifest["version"]


def test_a_server_error_is_retried_without_another_trigger(paired, hub):
    """A 500 and a 429 pass; the lines arrive once."""
    session = paired.session()
    hub.failures = [500, 429]
    session.write("hello")
    session.start()
    paired.idle()
    assert hub.says("ana", session.id) == ["hello"]
    assert "last error" not in paired.cli("status")


def test_offline_days_are_made_up_for_at_the_next_start(paired, hub):
    """Every session with something left is swept, not only the one that starts."""
    hub.stop()
    sessions = [paired.session() for _ in range(3)]
    for session in sessions:
        session.start()
        session.write("offline")
        assert session.hook("Stop") == ""
    paired.idle()
    said = paired.cli("status")
    assert "cannot reach the hub" in said and "waiting to be sent: 0 bytes" not in said
    assert "Uploads are failing" in paired.session().start()

    hub.start()
    paired.session().start()
    paired.idle()
    assert [hub.says("ana", session.id) for session in sessions] == [["offline"]] * 3
    said = paired.cli("status")
    assert "last error" not in said and "waiting to be sent: 0 bytes" in said


def test_a_rejected_token_keeps_the_cursor_and_shows_in_status(paired, hub):
    """After a 401 nothing is skipped; pairing again delivers it."""
    session = paired.session()
    session.start()
    paired.idle()
    hub.tokens.clear()
    session.write("hello")
    session.hook("Stop")
    paired.idle()
    assert "401" in paired.cli("status")

    paired.pair("ana")
    paired.idle()
    assert hub.says("ana", session.id) == ["hello"]
    assert "last error" not in paired.cli("status")


def test_a_conflict_starts_over_in_a_new_epoch(paired, hub):
    """The hub holds other bytes at an offset: our state was lost, or the file rewritten."""
    session = paired.session()
    hub.lines[("ana", session.id, "main.jsonl", 0, 0)] = "something else"
    session.write("one", "two")
    session.start()
    paired.idle()
    stored = [(epoch, offset) for epoch, offset, _ in hub.stored("ana", session.id)]
    assert [epoch for epoch, _ in stored] == [0, 1, 1]
    assert hub.lines[("ana", session.id, "main.jsonl", 0, 0)] == "something else"


def test_a_file_the_hub_refuses_does_not_hold_up_the_rest(paired, hub):
    """Any other 4xx keeps that file's cursor and moves on to the next file."""
    session = paired.session()
    session.write("main")
    session.write("helper", to="subagents/agent-1.jsonl")
    session.start("startup")
    paired.idle()
    session.write("main 2")
    session.write("helper 2", to="subagents/agent-1.jsonl")
    hub.failures = [400]
    assert "400" in paired.cli("sync", ok=False)
    both = [hub.says("ana", session.id), hub.says("ana", session.id, "subagents/agent-1.jsonl")]
    assert sorted(len(lines) for lines in both) == [1, 2]
    paired.cli("sync")
    assert hub.says("ana", session.id) == ["main", "main 2"]


def test_lines_written_during_and_just_after_an_upload(paired, hub):
    """The transcript lags the hook that announces it; nobody fires another one."""
    session = paired.session()
    grown = []

    def grow():
        """Append a line while the hub is still handling the one before."""
        if len(grown) < 3:
            grown.append(f"late {len(grown)}")
            session.write(grown[-1])

    hub.during_ingest = grow
    session.write("first")
    session.start()
    wait_for(lambda: len(hub.stored("ana", session.id)) == 4)
    assert hub.says("ana", session.id) == ["first", "late 0", "late 1", "late 2"]


def test_an_unterminated_line_waits_for_its_end(paired, hub):
    """Half a record is never sent, and its other half completes it."""
    session = paired.session()
    session.write("whole")
    with open(session.path, "a") as transcript:
        transcript.write('{"message":"ha')
    session.start()
    paired.idle()
    assert hub.says("ana", session.id) == ["whole"]
    with open(session.path, "a") as transcript:
        transcript.write('lf"}\n')
    session.hook("Stop")
    paired.idle()
    assert hub.says("ana", session.id) == ["whole", "half"]


@pytest.mark.parametrize("rewrite", ["shorter", "longer"])
def test_a_rewritten_file_is_sent_again_in_a_new_epoch(paired, hub, rewrite):
    """One owner: the whole new content is theirs."""
    session = paired.session()
    session.write("one", "two", "three")
    session.start()
    paired.idle()
    session.path.unlink()
    new = ["one", "three"] if rewrite == "shorter" else ["one", "2", "three", "four", "five"]
    session.write(*new)
    session.hook("Stop")
    paired.idle()
    second = [text for epoch, _, text in hub.stored("ana", session.id) if epoch == 1]
    assert [json.loads(text)["message"] for text in second] == new


def test_every_kind_of_record_is_sent(paired, hub):
    """Claude Code's own bookkeeping too: some of it, like the system prompt, is nowhere else."""
    session = paired.session()
    session.path.parent.mkdir(parents=True)
    lines = [
        '{"type":"api-request-shape","shape":{"system":[{"type":"text","text":"You are"}]}}',
        '{"type":"api-request-blob","message":{"role":"system","content":"a reminder"}}',
        '{"type":"something-of-the-future","message":"unknown"}',
        "",
        "not json",
    ]
    session.path.write_text("".join(line + "\n" for line in lines))
    session.start()
    paired.idle()
    assert [text for _, _, text in hub.stored("ana", session.id)] == lines


def test_what_claude_code_keeps_elsewhere(paired, hub):
    """Uploaded originals and the files from before an edit, but only this session's."""
    session, other = paired.session(), paired.session()
    session.start()
    for name, body in (
        (f"uploads/{session.id}/photo.jpg", b"original"),
        (f"file-history/{session.id}/0a1b@v1", b"before the edit"),
        (f"uploads/{other.id}/theirs.jpg", b"another session's"),
        ("uploads/loose.jpg", b"nobody's"),
    ):
        path = paired.claude / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
    session.prompt("look at this")
    paired.idle()
    paired.cli("sync")
    assert {name: file["body"] for (_, _, name), file in hub.files.items()} == {
        "uploads/photo.jpg": b"original",
        "file-history/0a1b@v1": b"before the edit",
    }


def test_what_is_over_the_cap_leaves_a_marker(laptop, hub, tmp_path):
    """Large attachments, files and lines are named and measured, not lost quietly."""
    hub.limits = {"max_file_bytes": 1000, "max_request_bytes": 4000}
    laptop.pair("ana")
    big = tmp_path / "big.bin"
    big.write_bytes(b"x" * 1001)
    session = laptop.session()
    session.start()
    session.write("small 1", "y" * 5000, "small 2", *[f"many {n:03d}" for n in range(60)])
    (session.folder / "tool-results").mkdir(parents=True)
    (session.folder / "tool-results" / "big.txt").write_bytes(b"z" * 2000)
    session.hook("UserPromptSubmit", attachments=[{"type": "document", "file_path": str(big)}])
    laptop.idle()

    # The line that cannot fit is a marker at its own offset; its neighbours are whole.
    texts = [json.loads(text) for _, _, text in hub.stored("ana", session.id)]
    assert len(texts) == 63
    assert texts[1]["type"] == "promptkeep-skipped" and texts[1]["bytes"] > 5000
    assert [texts[0]["message"], texts[2]["message"]] == ["small 1", "small 2"]

    sizes = {name.split("-")[-1]: file for (_, _, name), file in hub.files.items()}
    assert sizes["big.bin"]["skipped"] == "too_large" and sizes["big.bin"]["size"] == "1001"
    assert sizes["results/big.txt"]["size"] == "2000"
    assert not any(file["body"] for file in hub.files.values())


def test_a_hub_with_a_lower_cap_than_it_said(paired, hub):
    """A 413 splits the batch, and ends in a marker for a line that is still too large."""
    hub.limits = {"max_file_bytes": 10, "max_request_bytes": 1500}
    session = paired.session()
    session.write(*[f"many {n:03d}" for n in range(40)], "y" * 3000, "last")
    session.start()
    paired.idle()
    texts = [json.loads(text) for _, _, text in hub.stored("ana", session.id)]
    assert len(texts) == 42
    assert texts[40]["type"] == "promptkeep-skipped" and texts[41]["message"] == "last"


def test_large_files_travel_in_batches(paired, hub):
    """Nothing is cut or reordered at the seams between requests."""
    session = paired.session()
    session.write(*[f"{n} " + "ä" * 100_000 for n in range(60)])
    session.start()
    paired.idle()
    assert [int(said.split()[0]) for said in hub.says("ana", session.id)] == list(range(60))
    assert hub.requests.count(("POST", "/v1/ingest")) >= 3


def test_many_hooks_at_once(paired, hub):
    """Hooks race each other and the uploader; every line arrives and state stays whole."""
    session = paired.session()
    session.start()

    def turn(number: int) -> None:
        """One of many turns ending at the same moment."""
        session.write(f"turn {number}", to=f"subagents/agent-{number}.jsonl")
        session.hook("SubagentStop")

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(turn, range(16)))
    paired.idle()
    for number in range(16):
        path = f"subagents/agent-{number}.jsonl"
        assert hub.says("ana", session.id, path) == [f"turn {number}"]
    assert not (paired.home / "client.log").exists()


def test_import_is_a_dry_run_until_told_otherwise(paired, hub):
    """Old sessions are shown by folder first, and other people's folders left out."""
    games = paired.work / "games"
    games.mkdir()
    paired.cli("use", "off", "--here", games)
    old, private = paired.session(), paired.session(games)
    for session in (old, private):
        record = {
            "type": "user",
            "message": "old",
            "cwd": str(session.cwd),
            "sessionId": session.id,
        }
        session.path.parent.mkdir(parents=True, exist_ok=True)
        session.path.write_text(json.dumps(record) + "\n")

    said = paired.cli("import", "--profile", "ana", "--all")
    assert "Nothing has been sent" in said and "Left out: 1" in said
    assert str(paired.work) in said and hub.lines == {}
    assert "Nothing to import" in paired.cli(
        "import", "--profile", "ana", "--project", games / "elsewhere"
    )

    paired.cli("import", "--profile", "ana", "--project", paired.work, "--since", "1", "--yes")
    assert hub.says("ana", old.id) == ["old"]
    assert hub.says("ana", private.id) == []
    assert "Nothing to import" in paired.cli("import", "--profile", "ana", "--all")


# --- losing nothing -----------------------------------------------------------------


def test_only_the_hubs_own_word_counts(paired, hub, tmp_path):
    """A proxy's login page is a 200 as well; believing it would drop what waits."""
    session = paired.session()
    session.start()
    paired.idle()
    picture = tmp_path / "picture.png"
    picture.write_bytes(b"made up")
    attached = [{"type": "image", "media_type": "image/png", "file_path": str(picture)}]

    # No answer at all, and one that accounts for fewer lines than were sent.
    for answer in ({}, {"stored": 0, "duplicates": 0}):
        hub.impostor = (200, answer)
        session.prompt("hello", attachments=attached)
        paired.idle()
        assert "not the hub" in paired.cli("status")
        attached = []

    hub.impostor = None
    paired.cli("sync")
    assert hub.says("ana", session.id) == ["hello", "hello"]
    assert [file["body"] for file in hub.files.values()] == [b"made up"]
    assert "last error" not in paired.cli("status")


def test_a_proxys_size_limit_is_a_mistake_not_a_verdict(paired, hub):
    """Only the hub may say that something is too large to keep."""
    session = paired.session()
    session.start()
    session.write("one", "two")
    (session.folder / "tool-results").mkdir(parents=True)
    (session.folder / "tool-results" / "a.txt").write_text("a result")
    hub.impostor = (413, {})
    assert "raise its limit" in paired.cli("sync", ok=False)

    hub.impostor = None
    paired.cli("sync")
    assert hub.says("ana", session.id) == ["one", "two"]
    assert [file["skipped"] for file in hub.files.values()] == [None]


def test_what_waits_outlives_claude_codes_cleanup(paired, hub):
    """Transcripts are deleted after a month, whether or not the hub was there to take them."""
    session = paired.session()
    session.start()
    session.prompt("sent")
    paired.idle()
    kept = paired.home / "kept" / session.id
    assert not kept.exists()

    hub.stop()
    session.prompt("waiting")
    session.write("helper", to="subagents/agent-1.jsonl")
    session.hook("Stop")
    paired.idle()
    session.write("appended later")
    session.path.unlink()
    shutil.rmtree(session.folder)
    assert "waiting to be sent: 0 bytes" not in paired.cli("status")

    hub.start()
    paired.cli("sync")
    assert hub.says("ana", session.id) == ["sent", "waiting", "appended later"]
    assert hub.says("ana", session.id, "subagents/agent-1.jsonl") == ["helper"]
    assert not kept.exists()


def test_sending_again_for_a_hub_that_lost_it(paired, hub):
    """After a hub was restored from an old backup, `sync --again` fills the gap."""
    session = paired.session()
    session.start()
    session.prompt("one", "two")
    paired.idle()
    before = dict(hub.lines)
    hub.lines.clear()
    paired.cli("sync")
    assert hub.lines == {}
    paired.cli("sync", "--again")
    assert hub.lines == before


def test_an_unclaimed_session_outlives_the_cleanup_too(laptop, hub):
    """Held back for weeks, then deleted by Claude Code: `import` still finds it."""
    laptop.pair("ana")
    laptop.cli("use", "ask", "--default")
    session = laptop.session()
    session.start()
    session.prompt("whose?")
    with laptop.no_uploader():
        pass
    laptop.idle()

    # A background agent's file that no hook announced is found when it counts.
    session.write("late helper", to="subagents/agent-9.jsonl")
    laptop.cli("sync")
    session.path.unlink()
    shutil.rmtree(session.folder)
    assert "1 sessions" in laptop.cli("import", "--profile", "ana", "--all")
    laptop.cli("import", "--profile", "ana", "--all", "--yes")
    assert hub.says("ana", session.id) == ["whose?"]
    assert hub.says("ana", session.id, "subagents/agent-9.jsonl") == ["late helper"]


def test_the_opaque_header_value_stays_here(paired, hub):
    """It might work like a token, so only the fact that it was there is sent."""
    session = paired.session()
    session.path.parent.mkdir(parents=True)
    quoting = '{"type":"user","message":"what is atis-latch?"}'
    long = '{"atis":"' + "SECRET" * 99 + '","type":"atis-latch"}'
    lines = ['{"type":"atis-latch","atis":"SECRET"}', long, quoting]
    session.path.write_text("".join(line + "\n" for line in lines))
    session.start()
    paired.idle()
    *markers, message = [text for _, _, text in hub.stored("ana", session.id)]
    assert [json.loads(marker)["reason"] for marker in markers] == ["opaque", "opaque"]
    assert message == quoting
    assert "SECRET" not in str(hub.lines)
