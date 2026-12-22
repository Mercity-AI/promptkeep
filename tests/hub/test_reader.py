"""The read side: scope in every function, pages that lose nothing, JSON-ready shapes."""

import hashlib
import json

import pytest
from transcripts import IMAGE, PNG, Transcript, enroll, placed, send, title

from promptkeep.hub import derive, reader, store
from promptkeep.hub.models import Record, Session

AGENT = "subagents/agent-1.jsonl"
OTHER = "22222222-2222-4333-8444-555555555555"
DESKTOP = "aaaaaaaa-0000-4000-8000-000000000002"
PNG_SHA = hashlib.sha256(PNG).hexdigest()


def session_id(number):
    """A distinct session UUID."""
    return f"{number:08}-2222-4333-8444-555555555555"


def pages(read, *args, start="cursor", **filters):
    """Follow a listing to its end and return the items of every page."""
    found, cursor = [], None
    while True:
        page = read(*args, **filters, **{start: cursor})
        json.dumps(page)
        found.append(page["items"])
        cursor = page["next_cursor"]
        if cursor is None:
            return found


@pytest.fixture
def hub(tmp_path):
    """ann has a session with a sub-agent and an image; ben has one of their own."""
    store.open_hub(tmp_path / "hub")
    ann, ben = enroll("ann"), enroll("ben")
    t, agent = Transcript(), Transcript("agent")
    send(
        ann,
        [
            t.user([{"type": "text", "text": "Deploy the 100% build"}, IMAGE]),
            t.reply("On it.", id="a", tokens=3),
            t.tool(id="a", tokens=3),
            t.result("done"),
            title("Release day"),
        ],
    )
    send(ann, [agent.user("check it"), agent.reply("Checked.")], path=AGENT)
    game = Transcript("game", session=OTHER, minute=10)
    send(ben, [game.user("make a snake game")], session=OTHER, cwd="/ben/snake", project="-ben")
    yield {"ann": ann, "ben": ben}
    store.close_hub()


def key_of(slug):
    """The key of the one session an identity has."""
    [item] = reader.sessions(None, identity=slug)["items"]
    return item["key"]


# --- scope -------------------------------------------------------------------------------


def test_scope_hides_everything_else(hub):
    mine, his = key_of("ann"), key_of("ben")
    assert [row["slug"] for row in reader.identities("ben")["items"]] == ["ben"]
    assert [row["key"] for row in reader.sessions("ben")["items"]] == [his]
    assert reader.sessions("ben", identity="ann")["items"] == []
    assert [row["text"] for row in reader.prompts("ben")["items"]] == ["make a snake game"]
    assert reader.prompts("ben", identity="ann")["items"] == []
    assert {row["identity"] for row in reader.tokens("ben")["items"]} == {"ben"}
    assert reader.session("ben", mine) is None
    assert reader.messages("ben", mine) is None
    assert reader.raw_lines("ben", mine, "main.jsonl") is None
    assert reader.blob("ben", mine, PNG_SHA) is None


def test_an_unknown_key_is_none(hub):
    for read in (reader.session, reader.messages, reader.raw_lines):
        assert read(None, "nope") is None
    assert reader.blob(None, "nope", PNG_SHA) is None


# --- shapes ------------------------------------------------------------------------------


def test_identities_have_totals(hub):
    store.add_identity("new")
    rows = {row["slug"]: row for row in reader.identities(None)["items"]}
    assert rows["ann"] == {
        "slug": "ann",
        "name": "Ann",
        "sessions": 1,
        "prompts": 1,
        "last_activity_at": "2026-01-01T00:00:03.000Z",
    }
    assert (rows["new"]["sessions"], rows["new"]["prompts"]) == (0, 0)


def test_one_session(hub):
    about = reader.session("ann", key_of("ann"))
    json.dumps(about)
    assert about["title"] == "Release day"
    assert about["first_prompt"] == "Deploy the 100% build"
    assert about["device"]["name"] == "laptop"
    assert (about["prompt_count"], about["message_count"], about["output_tokens"]) == (1, 6, 13)
    assert about["files"] == [
        {"path": "main.jsonl", "device": "laptop", "lines": 5},
        {"path": AGENT, "device": "laptop", "lines": 2},
    ]
    [image] = about["attachments"]
    assert (image["path"], image["sha256"], image["size"]) == (None, PNG_SHA, len(PNG))


def test_messages_of_a_file(hub):
    found = reader.messages("ann", key_of("ann"))["items"]
    assert [row["kind"] for row in found] == ["prompt", "reply", "tool_use", "tool_result"]
    assert found[0]["blobs"] == [{"sha256": PNG_SHA, "media_type": "image/png"}]
    assert [row["output_tokens"] for row in found] == [None, None, 3, None]
    found = reader.messages("ann", key_of("ann"), path=AGENT)["items"]
    assert [row["text"] for row in found] == ["check it", "Checked."]
    assert reader.messages("ann", key_of("ann"), path="nope")["items"] == []


def test_blobs_need_a_claim(hub):
    assert reader.blob("ann", key_of("ann"), PNG_SHA).size == len(PNG)
    assert reader.blob(None, key_of("ben"), PNG_SHA) is None
    assert reader.blob(None, key_of("ann"), "") is None


# --- filters -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("q", "count"),
    [("100%", 1), ("DEPLOY", 1), ("release", 1), ("/work/a", 1), ("1_0", 0), ("%", 1), ("_", 0)],
)
def test_q_is_a_plain_substring_of_a_session(hub, q, count):
    assert len(reader.sessions("ann", q=q)["items"]) == count


def test_q_on_prompts(hub):
    assert len(reader.prompts(None, q="SNAKE")["items"]) == 1
    assert reader.prompts(None, q="s%e")["items"] == []
    assert reader.prompts(None, q="On it")["items"] == []  # a reply is not a prompt


def test_filters(hub):
    def keys(**filters):
        """The identities whose sessions match."""
        return [row["identity"] for row in reader.sessions(None, **filters)["items"]]

    assert keys() == ["ben", "ann"]
    assert keys(project="/ben/snake") == keys(project="-ben") == ["ben"]
    assert keys(device="laptop") == ["ben", "ann"]
    assert keys(device="other") == []
    assert keys(since="2026-01-01T00:10:00Z") == ["ben"]
    assert keys(until="2026-01-01T00:10:00Z") == ["ann"]
    assert keys(since="2026-01-01T05:40:00+05:30") == ["ben"]
    prompts = reader.prompts(None, until="2026-01-01T00:10:00Z")["items"]
    assert [row["identity"] for row in prompts] == ["ann"]


@pytest.mark.parametrize(
    "filters",
    [
        {"since": "yesterday"},
        {"q": "x" * 2000},
        {"cursor": "!!"},
        {"cursor": "WzEsMl0"},
        {"cursor": reader._encoded(("", 2**70))},
        {"cursor": reader._encoded(("", True))},
    ],
)
def test_bad_input_is_a_value_error(hub, filters):
    for read in (reader.sessions, reader.prompts):
        with pytest.raises(ValueError):
            read(None, **filters)


def test_a_cursor_of_another_listing_is_refused(hub):
    with pytest.raises(ValueError):
        reader.messages(None, key_of("ann"), after=reader._encoded(("", 1)))


# --- pages -------------------------------------------------------------------------------


@pytest.mark.parametrize("limit", [1, 2, 3, 100])
def test_pages_are_complete_when_times_tie(hub, limit):
    """Five sessions active at the same moment, one never: each exactly once, in one order."""
    for number in range(5):
        lines = [Transcript(f"s{number}", session=session_id(number)).user(f"p{number}")]
        send(hub["ann"], lines, session=session_id(number))
    send(hub["ann"], ["not json"], session=session_id(9))
    found = pages(reader.sessions, "ann", limit=limit)
    assert all(len(page) <= limit for page in found)
    listed = [row["session_id"] for page in found for row in page]
    assert len(listed) == len(set(listed)) == 7
    assert listed[-1] == session_id(9)
    assert listed == [row["session_id"] for row in reader.sessions("ann")["items"]]

    typed = [row["text"] for page in pages(reader.prompts, "ann", limit=limit) for row in page]
    assert sorted(typed) == ["Deploy the 100% build", "p0", "p1", "p2", "p3", "p4"]


def test_new_rows_do_not_disturb_a_page_being_read(hub):
    first = reader.sessions(None, limit=1)
    late = Transcript("late", session=session_id(3), minute=60)
    send(hub["ann"], [late.user("later")], session=session_id(3))
    second = reader.sessions(None, limit=1, cursor=first["next_cursor"])
    assert [first["items"][0]["identity"], second["items"][0]["identity"]] == ["ben", "ann"]


def test_message_pages_survive_a_reindex(hub):
    """A page may end between the blocks of one line, and ids may change under it."""
    t = Transcript("many", minute=5)
    blocks = [{"type": "text", "text": f"b{number}"} for number in range(3)]
    lines = [t.assistant(*blocks, id=f"m{number}") for number in range(4)]
    send(hub["ann"], placed(lines, start=100_000))
    whole = reader.messages("ann", key_of("ann"))["items"]
    found, after = [], None
    while True:
        page = reader.messages("ann", key_of("ann"), limit=2, after=after)
        found += page["items"]
        after = page["next_cursor"]
        if after is None:
            break
        derive.reindex()
    assert found == whole
    assert len(whole) == 16


def test_a_session_continued_on_another_machine_reads_as_one(hub):
    desk = enroll("ann", device=DESKTOP, name="desk")
    more = Transcript("desk", minute=30)
    send(desk, [more.user("on the desktop"), more.reply("Yes.")])
    found = pages(reader.messages, "ann", key_of("ann"), start="after", limit=3)
    assert [len(page) for page in found] == [3, 3]
    assert found[1][-1]["text"] == "Yes."


# --- raw lines ---------------------------------------------------------------------------


def test_raw_lines_are_what_was_sent(hub, monkeypatch):
    t = Transcript("raw", session=OTHER)
    lines = [t.user([IMAGE]), "not json", '{"cut": "\\ud83d"}', "\ud83d", '{ "spaced" : 1 }']
    send(hub["ben"], lines, path=AGENT, session=OTHER)
    monkeypatch.setattr(reader, "_RAW_CHUNK", 2)
    assert list(reader.raw_lines("ben", key_of("ben"), AGENT)) == lines
    assert reader.raw_lines("ben", key_of("ben"), "nope") is None


def test_raw_lines_of_a_rewritten_file_are_its_latest_state(hub):
    """A rewrite sent whole replaces all; one that restarts half way keeps what came before."""
    path = "subagents/agent-2.jsonl"
    send(hub["ann"], ["one", "two", "three"], path=path)
    send(hub["ann"], ["ONE", "TWO"], path=path, epoch=1)
    read = lambda: list(reader.raw_lines("ann", key_of("ann"), path))  # noqa: E731
    assert read() == ["ONE", "TWO"]
    send(hub["ann"], [{"offset": 4, "text": "again"}], path=path, epoch=2)
    assert read() == ["ONE", "again"]
    assert Record.select().count() > 6


def test_an_empty_hub(tmp_path):
    store.open_hub(tmp_path / "hub")
    assert reader.sessions(None) == reader.prompts(None) == {"items": [], "next_cursor": None}
    assert reader.identities(None)["items"] == []
    assert Session.select().count() == 0
    store.close_hub()
