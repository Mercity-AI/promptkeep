"""Whose session is it? The rules that keep two people on one laptop apart."""

from __future__ import annotations

import json
import shutil
import stat
import subprocess

import pytest

from .conftest import LAUNCHER, wait_for


@pytest.fixture
def shared(laptop):
    """A laptop where Ann paired first, and is the default, and Ben second."""
    laptop.pair("ann")
    laptop.pair("ben")
    laptop.cli("use", "ann", "--default")
    return laptop


# --- an unpaired machine ------------------------------------------------------------


def test_unpaired_is_inert_and_says_so_once(laptop, hub):
    """A plugin that synced itself here writes a notice, once, and nothing else ever."""
    session = laptop.session()
    assert "not paired" in session.start()

    session.write("hello")
    assert session.hook("UserPromptSubmit", prompt="hello") == ""
    assert session.hook("Stop") == ""
    assert laptop.session().start() == ""
    assert laptop.session().start(env={"PROMPTKEEP_PROFILE": "ann"}) == ""

    assert [path.name for path in laptop.home.iterdir()] == ["noticed"]
    assert hub.requests == []


def test_no_python_means_silence_for_hooks_and_a_sentence_for_people(laptop, tmp_path):
    """A machine without a usable python3 must not see hook errors on every prompt."""
    tools = tmp_path / "tools"
    tools.mkdir()
    for name in ("sh", "dirname"):
        (tools / name).symlink_to(shutil.which(name))

    # A Mac whose developer tools are missing: /usr/bin/python3 is only a stub.
    (tools / "uname").write_text("#!/bin/sh\necho Darwin\n")
    (tools / "xcode-select").write_text("#!/bin/sh\nexit 2\n")
    (tools / "command").write_text("")
    for name in ("uname", "xcode-select"):
        (tools / name).chmod(0o755)

    script = LAUNCHER.read_text()
    for path in ("/opt/homebrew/bin/python3", "/usr/local/bin/python3"):
        assert path in script
        script = script.replace(path, "/nonexistent/python3")
    (tmp_path / "launch.sh").write_text(script.replace("$(command -v python3)", "/usr/bin/python3"))

    def launch(*args):
        """Run the altered launcher with only the stand-in tools on the PATH."""
        command = [str(tools / "sh"), str(tmp_path / "launch.sh"), *args]
        return subprocess.run(command, env={"PATH": str(tools)}, capture_output=True, text=True)

    done = launch("hook")
    assert (done.returncode, done.stdout, done.stderr) == (0, "", "")
    assert "python3 was not found" in launch("status").stdout


# --- the four steps -----------------------------------------------------------------


def test_the_four_steps_in_order(shared, hub):
    """Environment, then this session's choice, then the longest folder rule, then default."""
    games = shared.work / "games"
    (games / "secret").mkdir(parents=True)
    shared.cli("use", "ben", "--here", games)
    shared.cli("use", "off", "--here", games / "secret")

    def who(cwd, env=None):
        """The notice a new session in a folder starts with."""
        return shared.session(cwd).start(env=env)

    # 4: the default. 3: the closest rule above the folder. 1: the environment.
    assert "as ann (this machine's default)" in who(shared.work)
    assert "as ben (folder rule for" in who(games)
    assert "not recorded (folder rule for" in who(games / "secret")
    assert "as ann (set by PROMPTKEEP_PROFILE)" in who(games, {"PROMPTKEEP_PROFILE": "Ann"})
    assert "not recorded (set by" in who(shared.work, {"PROMPTKEEP_PROFILE": "off"})

    # 2: a choice made for the session beats the rule, but not the environment.
    session = shared.session(games)
    session.start()
    session.use("ann")
    session.write("typed by Ann")
    session.hook("Stop")
    shared.idle()
    assert hub.says("ann", session.id) == ["typed by Ann"]
    refusal = session.use("ben", ok=False, env={"PROMPTKEEP_PROFILE": "ann"})
    assert "outranks" in refusal


def test_folder_rules_can_be_cleared_and_ignore_spelling(shared):
    """One folder has one rule, whichever way its path is written."""
    folder = shared.work / "Ben Stuff"
    folder.mkdir()
    link = shared.work / "link"
    link.symlink_to(folder)

    shared.cli("use", "ben", "--here", link)
    assert "as ben" in shared.session(folder).start()
    shared.cli("use", "off", "--here", cwd=folder)
    assert len(shared.config()["rules"]) == 1
    assert "Cleared" in shared.cli("use", "clear", "--here", link)
    assert "as ann" in shared.session(folder).start()


def test_a_name_that_is_not_paired_never_falls_through_to_the_default(shared, hub):
    """A forgotten or misspelt ben is still not the ann."""
    games = shared.work / "games"
    games.mkdir()
    shared.cli("use", "ben", "--here", games)
    assert "The rule for" in shared.cli("forget", "ben")

    session = shared.session(games)
    assert "belongs to 'ben'" in session.start()
    session.write("typed by Ben")
    session.hook("Stop")
    shared.idle()
    assert hub.lines == {}

    # Pairing Ben again delivers what waited, to Ben.
    shared.pair("ben")
    shared.idle()
    assert hub.says("ben", session.id) == ["typed by Ben"]
    assert hub.says("ann", session.id) == []


# --- switching ----------------------------------------------------------------------


def test_a_used_session_does_not_change_hands(shared, hub):
    """Late output of the person before must not pass for the next one's, so nobody gets it."""
    session = shared.session()
    session.start()
    session.prompt("ann 1")
    session.write("ann's helper 1", to="subagents/agent-1.jsonl")
    assert "Type /clear now" in session.use("ben")

    # Still under way when Ben took over, in whatever order it lands.
    session.write("Ann's late reply")
    session.write("ann's helper 2", to="subagents/agent-1.jsonl")
    session.prompt("typed by Ben, who did not read that")
    session.write("whose helper is this?", to="subagents/agent-2.jsonl")
    session.hook("SessionEnd", reason="clear")
    after = shared.session()
    assert "as ben" in after.start("clear")
    after.prompt("ben 1")
    after.hook("Stop")
    shared.idle()

    helper = "subagents/agent-1.jsonl"
    assert hub.says("ann", session.id) == ["ann 1"]
    assert hub.says("ann", session.id, helper) == ["ann's helper 1", "ann's helper 2"]
    assert {identity for identity, sid, *_ in hub.lines if sid == session.id} == {"ann"}
    assert hub.says("ben", after.id) == ["ben 1"]

    # It is not lost either, but only a person can say whose it was.
    # and not as part of a bulk import.
    assert "has no owner" in shared.cli("status")
    said = shared.cli("import", "--profile", "ann", "--all", "--yes")
    assert f"--only {session.id}" in said
    assert "Ann's late reply" not in hub.says("ann", session.id)
    shared.cli("import", "--profile", "ann", "--only", session.id, "--yes")
    assert "Ann's late reply" in hub.says("ann", session.id)


def test_off_is_for_good_in_that_session(shared, hub):
    """Coming back from off needs a new session, or the end of the private part would go too."""
    session = shared.session()
    session.start()
    session.prompt("ann 1")
    session.use("off")
    session.prompt("private")
    assert "/clear" in session.use("ann")
    session.write("a late reply to the private part")
    session.hook("Stop")
    shared.idle()
    assert hub.says("ann", session.id) == ["ann 1"]
    shared.cli("import", "--profile", "ann", "--all", "--yes")
    assert "private" not in hub.says("ann", session.id)


def test_two_people_on_one_login_are_asked(laptop, hub, tmp_path):
    """Pairing a second person ends guessing; until somebody answers, nothing leaves."""
    laptop.pair("ann")
    assert "as ann" in laptop.session().start()
    laptop.pair("ann")
    assert laptop.config()["default"] == "ann"
    laptop.pair("ben")
    assert "every new session asks" in laptop.cli("status")

    session = laptop.session()
    notice = session.start()
    assert "/promptkeep:use ann or /promptkeep:use ben" in notice
    picture = tmp_path / "picture.png"
    picture.write_bytes(b"made up")
    attached = [{"type": "image", "media_type": "image/png", "file_path": str(picture)}]
    session.prompt("typed before saying who", attachments=attached)
    session.write("a helper", to="subagents/agent-1.jsonl")
    session.hook("Stop")
    picture.unlink()
    laptop.idle()
    assert (hub.lines, hub.files) == ({}, {})
    assert "held back" in laptop.cli("status", "--session", session.id)

    # One answer settles the session from its first word, and only that session.
    other = laptop.session()
    other.start()
    other.prompt("nobody's yet")
    assert "from its beginning" in session.use("ben")
    session.prompt("ben 2")
    laptop.idle()
    assert hub.says("ben", session.id) == ["typed before saying who", "ben 2"]
    assert hub.says("ben", session.id, "subagents/agent-1.jsonl") == ["a helper"]
    assert [file["body"] for file in hub.files.values()] == [b"made up"]
    assert {identity for identity, *_ in hub.lines} == {"ben"}
    assert hub.says("ben", other.id) == []

    # A rule answers in advance, and choosing a default ends the asking.
    laptop.cli("use", "ben", "--here", laptop.work)
    assert "as ben" in laptop.session().start()
    laptop.cli("use", "clear", "--here", laptop.work)
    laptop.cli("use", "ann", "--default")
    laptop.pair("guest")
    assert "as ann" in laptop.session().start()


def test_an_undecided_session_that_is_switched_off(laptop, hub):
    """Off beats asking: the question is not raised again for that session."""
    laptop.pair("ann")
    laptop.cli("use", "ask", "--default")
    session = laptop.session()
    session.start()
    session.prompt("before")
    session.use("off")
    session.prompt("private")
    session.use("ann")
    session.prompt("after")
    laptop.idle()
    assert hub.lines == {}
    laptop.cli("import", "--profile", "ann", "--all", "--yes")
    assert "private" not in hub.says("ann", session.id)
    assert "add --default" in session.use("ask", ok=False)


def test_the_cut_of_a_switch(shared, hub):
    """Where one owner's bytes end and the next one's begin, in a session not used yet."""
    session = shared.session()
    session.start()

    # No uploader looks at the files in between: the switch alone has to notice them.
    with shared.no_uploader():
        session.write("ann 1", "ann 2")
        session.write("ann's helper", to="subagents/agent-1.jsonl")
        session.use("ben")
        session.write("a title about Ann", type="custom-title", timestamp=None)
        session.write("ben 1")
        session.write("ben's helper", to="subagents/agent-1.jsonl")
        session.write("ben's own helper", to="subagents/agent-2.jsonl")
        session.use("off")
        session.write("private")
        session.write("private helper", to="subagents/agent-3.jsonl")
        session.use("ann")
        session.write("ann 3")

    assert hub.says("ann", session.id) == ["ann 1", "ann 2", "ann 3"]
    assert hub.says("ben", session.id) == ["ben 1"]
    assert hub.says("ann", session.id, "subagents/agent-1.jsonl") == ["ann's helper"]
    assert hub.says("ben", session.id, "subagents/agent-1.jsonl") == ["ben's helper"]
    assert hub.says("ben", session.id, "subagents/agent-2.jsonl") == ["ben's own helper"]
    assert not any("private" in text for text in hub.lines.values())

    # Offsets are those of the one real file, whoever owns the line.
    raw = session.path.read_bytes()
    for identity in ("ann", "ben"):
        for _, offset, text in hub.stored(identity, session.id):
            assert raw[offset:].startswith(text.encode() + b"\n")


def test_switching_while_an_upload_is_under_way(shared, hub):
    """The uploader works on what it was given; the switch still cuts where it cuts."""
    session = shared.session()

    def switch_now():
        """Hand over while the hub is still handling Ann's lines."""
        hub.during_ingest = None
        session.write("ann 2")
        session.use("ben")
        session.write("ben 1")

    hub.during_ingest = switch_now
    session.write("ann 1")
    session.start()
    wait_for(lambda: hub.says("ben", session.id))
    shared.idle()
    assert hub.says("ann", session.id) == ["ann 1", "ann 2"]
    assert hub.says("ben", session.id) == ["ben 1"]


def test_switching_while_a_line_is_half_written(shared, hub):
    """A line belongs to whoever began it, even if it is finished after the switch."""
    session = shared.session()
    session.start()
    session.write("ann 1")
    with open(session.path, "a") as transcript:
        transcript.write('{"type":"user","message":"an')
    session.use("ben")
    with open(session.path, "a") as transcript:
        transcript.write('n 2"}\n')
    session.write("ben 1")
    session.hook("Stop")
    shared.idle()

    assert hub.says("ann", session.id) == ["ann 1", "ann 2"]
    assert hub.says("ben", session.id) == ["ben 1"]


def test_handing_over_the_keyboard_as_documented(shared, hub):
    """/clear, then `use`: the README's advice, with nothing lost and nothing mixed."""
    first, second = shared.session(), shared.session()
    first.start()
    first.use("ann")
    first.prompt("ann 1")
    first.hook("SessionEnd", reason="clear")
    second.start("clear")
    second.hook("UserPromptSubmit", prompt="/promptkeep:use ben")
    assert "recorded as 'ben'" in second.use("ben")
    second.prompt("ben 1")
    second.hook("Stop")
    shared.idle()
    assert (hub.says("ann", first.id), hub.says("ben", first.id)) == (["ann 1"], [])
    assert (hub.says("ann", second.id), hub.says("ben", second.id)) == ([], ["ben 1"])


def test_a_choice_survives_clear_but_not_a_new_claude(shared, hub):
    """/clear starts a session with a new id; the person at the keyboard is the same."""
    first = shared.session()
    first.start()
    first.use("ben")
    first.hook("SessionEnd", reason="clear")

    second = shared.session()
    assert "as ben" in second.start("clear")
    second.write("still Ben")
    second.hook("SessionEnd", reason="prompt_input_exit")
    assert "as ann" in shared.session().start("clear")

    # Another Claude, even under a recycled pid, starts from the rules again.
    first.use("ben")
    assert "as ann" in shared.session().start("startup")
    assert "as ann" in shared.session().start("clear")
    shared.idle()
    assert hub.says("ben", second.id) == ["still Ben"]


def test_the_environment_takes_over_a_resumed_session(shared, hub):
    """Ben's own shell alias resumes Ann's session: from there on it is Ben."""
    session = shared.session()
    session.start()
    session.write("ann 1")
    notice = session.start("resume", env={"PROMPTKEEP_PROFILE": "ben"})
    assert "as ben" in notice
    session.write("ben 1")
    session.hook("Stop", env={"PROMPTKEEP_PROFILE": "ben"})
    shared.idle()
    assert hub.says("ann", session.id) == ["ann 1"]
    assert hub.says("ben", session.id) == ["ben 1"]


def test_use_before_any_hook_saw_the_session(shared, hub):
    """Pairing and choosing in a session that began unpaired takes effect from there."""
    session = shared.session()
    session.write("before we knew")
    session.use("ben")
    session.hook("Stop")
    session.write("ben 1")
    session.hook("Stop")
    shared.idle()
    assert hub.says("ben", session.id) == ["ben 1"]
    assert hub.says("ann", session.id) == []


# --- resuming and forking ------------------------------------------------------------


@pytest.mark.parametrize("how", ["use", "environment"])
def test_resuming_somebody_elses_session(shared, hub, how):
    """Whoever says they are Ben does not write into Ann's session, or out of it."""
    session, ben = shared.session(), {"PROMPTKEEP_PROFILE": "ben"}
    session.start()
    session.prompt("ann 1")
    session.hook("SessionEnd", reason="other")

    # In Ben's Claude, by /resume after a choice or under Ben's alias.
    if how == "use":
        first = shared.session()
        first.start()
        first.use("ben")
        notice, env = session.start("resume"), None
    else:
        notice, env = session.start("resume", env=ben), ben
    assert "type /clear" in notice
    session.prompt("ben 1", env=env)
    photo = shared.claude / "uploads" / session.id / "photo.jpg"
    photo.parent.mkdir(parents=True)
    photo.write_text("Ben's photo")
    session.write("a summary of what Ann said", type="user")
    session.hook("Stop", env=env)
    shared.idle()
    shared.cli("sync")
    assert hub.says("ann", session.id) == ["ann 1"]
    assert hub.says("ben", session.id) == []
    assert hub.files == {}


def test_resuming_when_nobody_says_who_is_there(shared, hub):
    """On a machine that asks, resuming asks again, and the right answer loses nothing."""
    shared.cli("use", "ask", "--default")
    session = shared.session()
    session.start()
    session.use("ann")
    session.prompt("ann 1")
    session.hook("SessionEnd", reason="other")
    assert "whose session is this?" in session.start("resume")
    session.prompt("ann 2")
    session.write("undated", type="api-request-blob", timestamp=None)
    shared.idle()
    assert hub.says("ann", session.id) == ["ann 1"]
    session.use("ann")
    shared.idle()
    assert hub.says("ann", session.id) == ["ann 1", "ann 2", "undated"]

    # And the wrong one gives nothing away.
    session.hook("SessionEnd", reason="other")
    session.start("resume")
    session.prompt("ben 1")
    assert "Type /clear now" in session.use("ben")
    shared.idle()
    assert hub.says("ben", session.id) == []
    assert "ben 1" not in hub.says("ann", session.id)


def test_a_fork_of_ones_own_session_is_whole(shared, hub):
    """The first record's id leads to the origin, so even undated records can go."""
    own, fork = shared.session(), shared.session()
    own.start()
    own.write("ann 1", uuid="u-1")
    own.prompt("ann 2")
    shared.idle()

    fork.start("fork")
    fork.write("ann 1", uuid="u-1", timestamp="2026-01-01T00:00:00.000Z")
    fork.write("the system prompt", type="api-request-blob", timestamp=None)
    fork.prompt("ann 3")
    shared.idle()
    assert hub.says("ann", fork.id) == ["ann 1", "the system prompt", "ann 3"]


@pytest.mark.parametrize("asked", [False, True])
def test_a_fork_of_somebody_elses_session_is_withheld(shared, hub, asked):
    """It would go on summarising and quoting them, so it is a used session changing hands."""
    if asked:
        shared.cli("use", "ask", "--default")
    bens, fork = shared.session(), shared.session()
    bens.start(env={"PROMPTKEEP_PROFILE": "ben"})
    bens.write("ben 1", uuid="u-1")
    bens.hook("Stop", env={"PROMPTKEEP_PROFILE": "ben"})
    shared.idle()

    # Claude Code has other files ready before the first copied record is written.
    early = shared.claude / "uploads" / fork.id / "photo.jpg"
    early.parent.mkdir(parents=True)
    early.write_text("Ben's photo")
    fork.start("fork")
    shared.idle()
    fork.write("ben 1", uuid="u-1", timestamp="2026-01-01T00:00:00.000Z")
    fork.prompt("a new prompt")
    fork.write("a summary of what Ben said")
    if asked:
        assert "Type /clear now" in fork.use("ann")
    fork.hook("Stop")
    shared.idle()
    assert fork.id not in hub.sessions
    assert hub.files == {}
    assert "type /clear" in fork.start("compact")


@pytest.mark.parametrize("became", ["Ben's", "private", "unclaimed"])
def test_a_fork_of_a_session_that_was_only_partly_ones_own(shared, hub, became):
    """What was withheld from the origin must not come out through its copy."""
    origin, fork = shared.session(), shared.session()
    if became == "unclaimed":
        shared.cli("use", "ask", "--default")
    origin.start()
    origin.write("ann 1", uuid="u-1")
    origin.hook("UserPromptSubmit", prompt="ann 1")
    if became != "unclaimed":
        origin.use("ben" if became == "Ben's" else "off")
    origin.prompt("not Ann's to have")
    shared.idle()

    # The origin is even gone from disk by the time the copy is looked at.
    ann = {"PROMPTKEEP_PROFILE": "ann"}
    fork.start("fork", env=ann)
    origin.path.unlink()
    fork.write("ann 1", uuid="u-1", timestamp="2026-01-01T00:00:00.000Z")
    fork.write("not Ann's to have", timestamp="2026-01-01T00:00:01.000Z")
    fork.prompt("go on", env=ann)
    fork.write("a summary of what is not Ann's to have")
    fork.hook("Stop", env=ann)
    shared.idle()
    assert hub.says("ann", fork.id) == []
    shared.cli("import", "--profile", "ann", "--all", "--yes")
    assert hub.says("ann", fork.id) == []

    # Named one by one it can be claimed, but never what was private.
    shared.cli("import", "--profile", "ann", "--only", fork.id, "--yes")
    assert bool(hub.says("ann", fork.id)) == (became != "private")


def test_an_imported_session_is_a_used_one(shared, hub):
    """It was never typed in under our eyes, but it holds somebody's work all the same."""
    session, ben = shared.session(), {"PROMPTKEEP_PROFILE": "ben"}
    session.write("ann 1")
    shared.cli("import", "--profile", "ann", "--all", "--yes")
    session.start("resume", env=ben)
    session.write("a summary of what Ann said")
    session.hook("Stop", env=ben)
    shared.idle()
    assert hub.says("ann", session.id) == ["ann 1"]
    assert hub.says("ben", session.id) == []


def test_a_file_that_changes_after_the_same_person_resumed(laptop, hub):
    """Asking seals the files; the right answer has to open them again."""
    laptop.pair("ann")
    laptop.cli("use", "ask", "--default")
    session = laptop.session()
    session.start()
    session.use("ann")
    session.prompt("ann 1")
    result = session.folder / "tool-results" / "a.txt"
    result.parent.mkdir(parents=True)
    result.write_text("first")
    laptop.cli("sync")
    session.hook("SessionEnd", reason="other")
    session.start("resume")

    # Changed before the answer, and again after it.
    result.write_text("second version")
    assert "has no owner" in laptop.cli("status")
    session.use("ann")
    laptop.cli("sync")
    assert [file["body"] for file in hub.files.values()] == [b"second version"]
    result.write_text("the third version")
    laptop.cli("sync")
    assert [file["body"] for file in hub.files.values()] == [b"the third version"]


def test_an_unclaimed_fork_that_claude_code_deleted_can_be_imported(laptop, hub):
    """Untraced, unclaimed and only in the kept copy: still not stuck."""
    laptop.pair("ann")
    laptop.cli("use", "ask", "--default")
    fork = laptop.session()
    fork.start("fork")
    fork.prompt("ann 1")
    laptop.idle()
    laptop.cli("sync")
    fork.path.unlink()
    laptop.cli("import", "--profile", "ann", "--only", fork.id, "--yes")
    assert hub.says("ann", fork.id) == ["ann 1"]
    assert "waiting to be sent: 0 bytes" in laptop.cli("status")

    # One with no message in it says why it waits.
    empty = laptop.session()
    empty.start("fork", env={"PROMPTKEEP_PROFILE": "ann"})
    empty.write("a title", type="custom-title", uuid=None)
    assert "began as a copy" in laptop.cli("status")


def test_off_covers_every_file_and_outranks_import(shared, hub):
    """Private means private for a fork, for its files, and for a bulk import."""
    fork = shared.session()
    fork.start("fork", env={"PROMPTKEEP_PROFILE": "off"})
    fork.prompt("private", env={"PROMPTKEEP_PROFILE": "off"})
    history = shared.claude / "file-history" / fork.id / "0a1b@v1"
    history.parent.mkdir(parents=True)
    history.write_text("private")
    fork.hook("Stop", env={"PROMPTKEEP_PROFILE": "off"})
    fork.start("resume")
    fork.prompt("still private")
    shared.cli("import", "--profile", "ann", "--all", "--yes")
    shared.idle()
    assert (hub.lines, hub.files) == ({}, {})


# --- content whose owner we cannot know ---------------------------------------------


def test_a_session_from_before_pairing_starts_at_its_present_end(laptop, hub):
    """An old session resumed after pairing could hold anyone's words until now."""
    session = laptop.session()
    session.write("who knows")
    session.write("who knows either", to="subagents/agent-1.jsonl")
    laptop.pair("ann")
    session.start("resume")
    session.write("ann 1")
    session.hook("Stop")
    laptop.idle()
    session.write("an undated record", timestamp=None)
    session.hook("Stop")
    laptop.idle()
    assert hub.says("ann", session.id) == ["ann 1"]
    assert hub.says("ann", session.id, "subagents/agent-1.jsonl") == []

    # Only an explicit import may say whose the rest was.
    assert "has no owner" in laptop.cli("status")
    laptop.cli("import", "--profile", "ann", "--all", "--yes")
    assert hub.says("ann", session.id) == ["who knows", "ann 1", "an undated record"]
    assert "has no owner" not in laptop.cli("status")
    assert hub.says("ann", session.id, "subagents/agent-1.jsonl") == ["who knows either"]


def test_forking_someone_elses_session_leaves_their_words_behind(shared, hub):
    """A fork begins with copied records; only one's own come along.

    The three ways Claude Code has marked a copy: with the id of the session it
    came from, with ``forkedFrom`` (/branch), and not at all (--fork-session).
    """
    bens, own = shared.session(), shared.session()
    bens.start(env={"PROMPTKEEP_PROFILE": "ben"})
    bens.write("ben 1")
    own.start()
    own.write("ann 1")
    before = "2026-01-01T00:00:00.000Z"

    fork = shared.session()
    fork.start("fork")
    fork.write("ben 1", sessionId=bens.id, timestamp=before)
    fork.write("ben 1", forkedFrom={"sessionId": bens.id}, timestamp=before)
    fork.write("ben 1", timestamp=before)
    fork.write("ann 1", sessionId=own.id, timestamp=before)
    fork.write("ann 1", forkedFrom={"sessionId": own.id}, timestamp=before)
    fork.write("ben 1", type="last-prompt", timestamp=None)
    fork.write("ann 2")
    fork.hook("Stop")
    shared.idle()
    assert hub.says("ann", fork.id) == ["ann 1", "ann 1", "ann 2"]

    # Nor do they come along through a fork of the fork.
    second = shared.session()
    second.start("fork")
    second.write("ben 1", forkedFrom={"sessionId": fork.id}, timestamp=before)
    second.write("ann 3")
    second.hook("Stop")
    shared.idle()
    assert hub.says("ann", second.id) == ["ann 3"]
    assert hub.says("ben", bens.id) == ["ben 1"]


def test_a_fork_moments_after_the_original_was_written(shared, hub):
    """No grace period may let another person's last words through."""
    bens, fork = shared.session(), shared.session()
    bens.start(env={"PROMPTKEEP_PROFILE": "ben"})
    fork.write("Ben's last words")
    fork.write("Ben's helper", to="subagents/agent-1.jsonl")
    fork.start("fork")
    fork.prompt("ann 1")
    shared.idle()
    assert hub.says("ann", fork.id) == ["ann 1"]
    assert hub.says("ann", fork.id, "subagents/agent-1.jsonl") == []

    # Ben's files, copied along at whatever moment, and one of the fork's own.
    for sid, name, body in (
        (bens.id, "file-history/{}/0a1b@v1", "Ben's file"),
        (fork.id, "file-history/{}/0a1b@v1", "Ben's file"),
        (bens.id, "uploads/{}/photo.jpg", "Ben's photo"),
        (fork.id, "uploads/{}/photo.jpg", "Ben's photo"),
        (fork.id, "file-history/{}/9f9f@v1", "Ann's file"),
    ):
        path = shared.claude / name.format(sid)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
    fork.prompt("ann 2")
    shared.idle()
    shared.cli("sync")
    anns = {name: file["body"] for (who, _, name), file in hub.files.items() if who == "ann"}
    assert anns == {"file-history/9f9f@v1": b"Ann's file"}


def test_a_rewritten_file_with_two_owners_goes_to_neither(shared, hub):
    """The boundary between two people is meaningless once the bytes moved."""
    session = shared.session()
    session.start()
    session.write("ann 1", "ann 2")
    session.use("ben")
    session.write("ben 1")
    session.hook("Stop")
    shared.idle()

    lines = session.path.read_text().splitlines(keepends=True)
    session.path.write_text("".join(lines[1:]))
    session.hook("Stop")
    shared.idle()
    session.write("ben 2")
    session.hook("Stop")
    shared.idle()
    assert hub.says("ann", session.id) == ["ann 1", "ann 2"]
    assert hub.says("ben", session.id) == ["ben 1", "ben 2"]


def test_a_transcript_that_was_away_during_a_switch_goes_to_neither(shared, hub):
    """Moved aside and back: the cut could not be made, so there is none to rely on."""
    session = shared.session()
    session.start()
    session.write("ann 1")
    session.hook("Stop")
    shared.idle()
    aside = session.path.rename(shared.root / "aside")
    session.use("ben")
    aside.rename(session.path)
    session.hook("Stop")
    shared.idle()
    session.write("ben 1")
    session.hook("Stop")
    shared.idle()
    assert hub.says("ben", session.id) == ["ben 1"]


def test_a_whole_file_that_changes_after_a_switch_goes_to_neither(shared, hub):
    """A file that is replaced as a whole may mix two people's work."""
    session = shared.session()
    session.start()
    session.write("ann 1")
    (session.folder / "tool-results").mkdir(parents=True)
    result = session.folder / "tool-results" / "a.txt"
    result.write_text("Ann's")
    session.use("ben")
    session.hook("Stop")
    shared.idle()

    result.write_text("Ann's and Ben's")
    session.hook("Stop")
    shared.idle()
    assert [file["body"] for file in hub.files.values()] == [b"Ann's"]


# --- pairing ------------------------------------------------------------------------


def test_setup_keeps_its_secrets_and_its_device(laptop, hub):
    """Private files, one device id for good, plain http only to this very machine."""
    laptop.pair("ann")
    device = laptop.config()["device"]["id"]
    assert stat.S_IMODE(laptop.home.stat().st_mode) == 0o700
    assert stat.S_IMODE((laptop.home / "config.json").stat().st_mode) == 0o600

    laptop.pair("ben")
    config = laptop.config()
    assert config["device"]["id"] == device

    refusal = laptop.cli("setup", "http://hub.example.com", "CODE", ok=False)
    assert "not encrypted" in refusal
    assert "did not accept" in laptop.cli("setup", hub.url, "WRONG", ok=False)


def test_a_name_never_changes_its_meaning(laptop, hub):
    """Bytes waiting for 'ben' must not reach whoever is called that next."""
    laptop.pair("ben")
    session = laptop.session()
    hub.stop()
    session.start()
    session.write("typed by Ben")
    session.hook("Stop")
    laptop.idle()
    hub.start()

    laptop.cli("forget", "ben")
    said = laptop.cli("setup", hub.url, hub.code("ann"), "--as", "ben")
    assert "Profile 'ben-2'" in said and "means something else" in said
    laptop.cli("sync")
    assert hub.lines == {}


def test_pairing_the_same_identity_again_renews_every_profile_using_it(laptop, hub):
    """The hub revokes the old token, so no profile may be left holding it."""
    laptop.pair("ann", "--as", "me")
    laptop.pair("ann")
    assert list(laptop.config()["profiles"]) == ["me"]
    session = laptop.session()
    session.start()
    session.write("hello")
    laptop.cli("sync")
    assert hub.says("ann", session.id) == ["hello"]
    assert json.loads(session.hook("SessionStart", source="compact"))["systemMessage"]
