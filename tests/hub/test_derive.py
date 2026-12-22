"""Messages and session summaries: right, and the same however the lines arrived."""

import json
import random

import pytest
from transcripts import EARLIER, IMAGE, SESSION, Transcript, enroll, placed, send, title

from promptkeep.hub import derive, store
from promptkeep.hub.models import Message, Record, Session, SessionFile

AGENT = "subagents/agent-1.jsonl"
SUMMARY = (
    "title", "first_prompt", "started_at", "last_activity_at", "prompt_count", "message_count",
    "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens",
)  # fmt: skip


@pytest.fixture
def ann(tmp_path):
    """An open hub, and someone who may upload to it."""
    store.open_hub(tmp_path / "hub")
    yield enroll("ann")
    store.close_hub()


def summary():
    """The derived half of the only session."""
    return {name: getattr(Session.get(), name) for name in SUMMARY}


def contents():
    """Every message in reading order, by what it says and where it is rather than by row id."""
    columns = [
        column
        for column in Message._meta.sorted_fields
        if column.name not in ("id", "session", "file", "record")
    ]
    rows = (
        Message.select(SessionFile.path, Record.epoch, Record.offset, *columns)
        .join(Record)
        .join(SessionFile)
        .order_by(SessionFile.path, Record.epoch, Record.offset, Message.position)
    )
    return list(rows.tuples())


# --- what a session adds up to -------------------------------------------------------------


def test_a_session_adds_up(ann):
    t = Transcript()
    send(
        ann,
        [
            t.user("start here"),
            t.reply("Looking.", id="a", tokens=5),
            t.tool(id="a", tokens=5),
            t.result("a file"),
            t.reply("Found it.", id="b", tokens=7),
            t.queued("also this", humanTurn=True),
            title("My session"),
            "not json",
        ],
    )
    assert summary() == {
        "title": "My session",
        "first_prompt": "start here",
        "started_at": "2026-01-01T00:00:00.000Z",
        "last_activity_at": "2026-01-01T00:00:05.000Z",
        "prompt_count": 2,
        "message_count": 6,
        "input_tokens": 2,
        "output_tokens": 12,
        "cache_read_tokens": 200,
        "cache_write_tokens": 2000,
    }


def test_usage_grows_across_uploads_and_is_counted_once(ann):
    """The last piece of a response knows the final count, whenever it arrives."""
    t = Transcript()
    pieces = placed(
        [
            t.assistant({"type": "thinking", "thinking": ""}, id="a", tokens=1),
            t.reply("Half", id="a", tokens=1),
            t.tool(id="a", tokens=40),
        ]
    )
    for piece in pieces:
        send(ann, [piece])
    assert summary()["output_tokens"] == 40
    assert summary()["cache_write_tokens"] == 1000
    kept = Message.select().where(Message.output_tokens.is_null(False))
    assert [(row.kind, row.output_tokens) for row in kept] == [("tool_use", 40)]


def test_inherited_history_is_shown_but_not_counted(ann):
    before, t = Transcript("old", session=EARLIER), Transcript("new", minute=5)
    send(ann, [before.user("old prompt"), before.reply("Old reply.", tokens=99)])
    assert summary()["last_activity_at"] is None
    send(ann, placed([t.user("new prompt"), t.reply("New reply.", id="n")], start=9999))
    assert [(row.text, row.inherited) for row in Message.select()] == [
        ("old prompt", True),
        ("Old reply.", True),
        ("new prompt", False),
        ("New reply.", False),
    ]
    facts = summary()
    assert (facts["prompt_count"], facts["message_count"], facts["output_tokens"]) == (1, 2, 10)
    assert facts["first_prompt"] == "new prompt"
    assert facts["started_at"] == "2026-01-01T00:05:00.000Z"


def test_a_sub_agents_instructions_are_not_a_prompt_but_its_tokens_count(ann):
    agent = Transcript("agent")
    send(ann, [agent.user("look into it"), agent.reply("Looked.", tokens=30)], path=AGENT)
    assert [row.kind for row in Message.select()] == ["notice", "reply"]
    facts = summary()
    assert (facts["prompt_count"], facts["first_prompt"], facts["output_tokens"]) == (0, None, 30)


def test_a_rewritten_file_replaces_what_it_repeats(ann):
    """The new epoch lacks one line and changes another; nothing is counted twice."""
    t = Transcript()
    kept, dropped, reply = t.user("kept"), t.user("dropped"), t.reply("before", tokens=5)
    send(ann, [kept, dropped, reply])
    rewritten = json.loads(reply)
    rewritten["message"]["content"][0]["text"] = "after"
    send(ann, [kept, json.dumps(rewritten)], epoch=1)
    assert [row.text for row in Message.select().join(Record).order_by(Record.epoch)] == [
        "dropped",
        "kept",
        "after",
    ]
    facts = summary()
    assert (facts["prompt_count"], facts["output_tokens"]) == (2, 5)


def test_the_users_title_beats_claudes(ann):
    lines = placed(
        [title("Claude's", "ai-title"), title("First"), title("Later"), title("No", "ai-title")]
    )
    expected = ["Claude's", "First", "Later", "Later"]
    for line, name in zip(lines, expected, strict=True):
        send(ann, [line])
        assert summary()["title"] == name


def test_a_blob_keeps_its_type_and_leaves_the_text(ann):
    send(ann, [Transcript().user([{"type": "text", "text": "this"}, IMAGE])])
    row = Message.get()
    [blob] = json.loads(row.blobs)
    assert row.text == "this"
    assert blob["media_type"] == "image/png"
    assert store.blob_path(blob["sha256"]).exists()


def test_a_message_without_a_time_gets_its_arrival(ann):
    line = json.loads(Transcript().user("when?"))
    del line["timestamp"]
    send(ann, [json.dumps(line)])
    assert Message.get().timestamp.endswith("Z")
    assert summary()["started_at"] == Message.get().timestamp


def test_a_long_first_prompt_is_cut_in_the_summary_only(ann):
    send(ann, [Transcript().user("x" * 9000)])
    assert len(summary()["first_prompt"]) == 500
    assert len(Message.get().text) == 9000


def test_indexing_the_same_records_again_changes_nothing(ann):
    t = Transcript()
    send(ann, [t.user("hi"), t.reply("Hello.")])
    before = contents(), summary()
    records = [(row, derive._stored_text(row)) for row in Record.select()]
    derive.index_records(Session.get(), SessionFile.get(), records)
    assert (contents(), summary()) == before


# --- the same however it arrived -----------------------------------------------------------


def _conversation(rng):
    """A made-up session: {(path, epoch): lines}, with every case that spans lines in it."""
    old, t, agent = Transcript("o", EARLIER), Transcript("m", minute=1), Transcript("a", minute=2)
    main = [old.user("before"), old.reply("Before.", id="o1"), old.reply("Before.", id="o1")]
    helper = [agent.user("do this")]
    for turn in range(12):
        main.append(t.user(rng.choice(["do it", [IMAGE], "/x", "<system-reminder>r"])))

        # Responses in one to four pieces, the usage growing on some.
        for number in range(rng.randint(1, 3)):
            tokens = rng.randint(1, 50)
            for piece in range(rng.randint(1, 4)):
                write = rng.choice([t.reply, t.tool])
                main.append(write(f"r{piece}", id=f"{turn}-{number}", tokens=tokens + piece))
            main.append(t.result(["fine", {"type": "text", "text": "ok"}]))
        main += rng.sample(
            [
                title(f"Title {turn}"),
                title(f"AI title {turn}", "ai-title"),
                t.queued("meanwhile", humanTurn=True),
                t.queued("a task ended", commandMode="task-notification"),
                t.record("mode", mode="plan"),
                "{broken",
            ],
            k=3,
        )
        helper.append(agent.reply("Working.", id=f"h{turn // 2}", tokens=turn))

    # The main file is then rewritten without some of its lines, and continues.
    again = [line for line in main if rng.random() < 0.8] + [t.user("one more"), t.reply("Yes.")]
    return {("main.jsonl", 0): main, (AGENT, 0): helper, ("main.jsonl", 1): again}


def _requests(files, rng, size, in_order):
    """The session cut into uploads of up to ``size`` lines, the files' uploads interleaved."""
    queues = []
    for (path, epoch), lines in files.items():
        lines, cuts = placed(lines), []
        while lines:
            cut = rng.randint(1, size)
            cuts.append((path, epoch, lines[:cut]))
            lines = lines[cut:]
        queues.append(cuts)

    # A rewrite starts after what it rewrites, and lines within a file keep their
    # order; that is all a client promises.
    if not in_order:
        everything = [request for cuts in queues for request in cuts]
        return rng.sample(everything, len(everything))
    queues = [queues[0] + queues[2], queues[1]]
    found = []
    while queues := [cuts for cuts in queues if cuts]:
        found.append(rng.choice(queues).pop(0))
    return found


@pytest.mark.parametrize("seed", range(6))
def test_batches_and_reindexing_do_not_change_the_result(tmp_path, seed):
    """Whole files at once, any split, any order, and a rebuild: one and the same result."""
    files = _conversation(random.Random(seed))
    results = []
    for size, in_order in ((10_000, True), (1, True), (5, True), (40, True), (5, False)):
        store.open_hub(tmp_path / f"{size}-{in_order}")
        ann = enroll("ann")
        for path, epoch, lines in _requests(files, random.Random(seed + size), size, in_order):
            send(ann, lines, path=path, epoch=epoch)
        results.append((contents(), summary()))

        # The running totals are what a count from scratch gives, and so is a rebuild.
        derive.refresh_session(Session.get())
        results.append((contents(), summary()))
        lines = derive.reindex()
        results.append((contents(), summary()))
        assert lines == Record.select().count()
        store.close_hub()
    assert results[0][1]["prompt_count"] > 0
    for other in results[1:]:
        assert other == results[0]


def test_reindex_spans_many_pages(ann, monkeypatch):
    """Pages end in the middle of a response, and of an epoch, without a trace."""
    for (path, epoch), lines in _conversation(random.Random(1)).items():
        send(ann, lines, path=path, epoch=epoch)
    before = contents(), summary()
    monkeypatch.setattr(derive, "_CHUNK", 3)
    Session.update(title="wrong", output_tokens=5).execute()
    derive.reindex(Session.get())
    assert (contents(), summary()) == before


def test_moving_a_session_onto_another_merges_them(ann):
    """Half a session under each identity, brought together: one session, counted once."""
    ben = enroll("ben")
    t = Transcript()
    lines = placed([t.user("mine"), t.reply("a", id="r"), t.reply("b", id="r"), t.user("his")])
    send(ann, lines[:2])
    send(ben, lines[2:])
    key = Session.get(Session.identity == ben.identity).key
    store.move_session(key, "ann")
    assert Session.get().session_id == SESSION
    assert (summary()["prompt_count"], summary()["output_tokens"]) == (2, 10)
