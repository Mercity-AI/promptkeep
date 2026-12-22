"""Reading one transcript line: what counts as a prompt, and what never raises."""

import json

import pytest
from transcripts import EARLIER, SESSION, Transcript, title

from promptkeep.hub.transcript import Usage, normalise_time, parse_line

SHA = "ab" * 32
MARKER = f"$pkblob:{SHA}$"
PICTURE = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": MARKER}}
REMINDER = "<system-reminder>\nremember this\n</system-reminder>"

t = Transcript()


def parse(line, **options):
    """Parse a line as part of the test session."""
    return parse_line(line, SESSION, **options)


def said(line, **options):
    """A line's messages as (kind, text) pairs."""
    return [(message.kind, message.text) for message in parse(line, **options).messages]


# --- the user's turn ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"origin": {"kind": "human"}, "promptSource": "typed"},
        {"promptSource": "sdk"},
        {"origin": "nonsense"},
    ],
)
def test_what_a_person_typed_is_a_prompt(fields):
    assert said(t.user("fix the bug", **fields)) == [("prompt", "fix the bug")]


@pytest.mark.parametrize(
    "fields",
    [
        {"isMeta": True},
        {"isCompactSummary": True},
        {"isVisibleInTranscriptOnly": True},
        {"isSidechain": True},
        {"origin": {"kind": "peer"}},
        {"origin": {"kind": "task-notification"}},
        {"promptSource": "system"},
    ],
)
def test_what_nobody_typed_is_a_notice(fields):
    assert said(t.user("some text", **fields)) == [("notice", "some text")]


@pytest.mark.parametrize(
    "text",
    [
        "[Request interrupted by user]",
        "<task-notification>done</task-notification>",
        "<local-command-caveat>ignore these</local-command-caveat>",
    ],
)
def test_machine_text_without_any_flag_is_still_a_notice(text):
    assert said(t.user(text)) == [("notice", text)]
    assert said(t.user([{"type": "text", "text": text}])) == [("notice", text)]


def test_text_and_images_are_one_prompt():
    message = parse(t.user([PICTURE, {"type": "text", "text": "like this"}])).messages
    assert len(message) == 1
    assert message[0].kind == "prompt"
    assert message[0].text == "like this"
    assert message[0].blobs == ({"sha256": SHA, "media_type": "image/png"},)


def test_an_image_alone_is_a_prompt():
    [message] = parse(t.user([PICTURE])).messages
    assert (message.kind, message.text) == ("prompt", None)


def test_a_reminder_in_front_of_a_prompt_is_not_part_of_it():
    expected = [("notice", REMINDER), ("prompt", "go on")]
    assert said(t.user(f"{REMINDER}\n\ngo on")) == expected
    blocks = [{"type": "text", "text": REMINDER}, {"type": "text", "text": "go on"}]
    assert said(t.user(blocks)) == expected
    assert said(t.user(REMINDER)) == [("notice", REMINDER)]


def test_a_slash_command_reads_as_it_was_typed():
    command = "<command-name>/review</command-name>\n<command-message>review</command-message>"
    assert said(t.user(command)) == [("prompt", "/review")]
    command += "\n<command-args>src --fast</command-args>"
    assert said(t.user(command)) == [("prompt", "/review src --fast")]
    skill = "<command-message>deploy</command-message>\n<command-name>/deploy</command-name>"
    assert said(t.user(skill)) == [("prompt", "/deploy")]


def test_local_output_is_a_notice_without_its_tags():
    output = "<local-command-stdout>Set model</local-command-stdout>"
    assert said(t.user(output)) == [("notice", "Set model")]
    assert said(t.user("<local-command-stdout></local-command-stdout>")) == []


def test_a_shell_line_is_a_prompt_and_its_output_a_notice():
    line = "<bash-input>ls</bash-input><bash-stdout>a.txt</bash-stdout><bash-stderr></bash-stderr>"
    assert said(t.user(line)) == [("prompt", "!ls"), ("notice", "a.txt")]


def test_commands_kept_as_system_records():
    command = "<command-name>/model</command-name><command-args>best</command-args>"
    assert said(t.record("system", content=command)) == [("prompt", "/model best")]
    assert said(t.record("system", content=command, isMeta=True))[0][0] == "notice"
    assert said(t.record("system", content="Compacted")) == [("notice", "Compacted")]
    assert said(t.record("system", subtype="turn_duration", durationMs=5)) == []


def test_tool_results():
    results = [
        {"type": "tool_result", "tool_use_id": "a", "content": "plain"},
        {"type": "tool_result", "tool_use_id": "b", "content": [PICTURE]},
        {
            "type": "tool_result",
            "tool_use_id": "c",
            "content": [
                {"type": "text", "text": "one"},
                {"type": "tool_reference", "tool_name": "Two"},
            ],
        },
        {"type": "tool_result", "tool_use_id": "d"},
        {"type": "text", "text": "added by Claude Code"},
    ]
    messages = parse(t.user(results)).messages
    assert [(m.kind, m.text, m.tool_use_id) for m in messages] == [
        ("tool_result", "plain", "a"),
        ("tool_result", None, "b"),
        ("tool_result", "one\nTwo", "c"),
        ("tool_result", None, "d"),
        ("notice", "added by Claude Code", None),
    ]
    assert messages[1].blobs == ({"sha256": SHA, "media_type": "image/png"},)


# --- prompts typed while Claude was working ------------------------------------------------


@pytest.mark.parametrize("marks", [{"humanTurn": True}, {"origin": {"kind": "human"}}])
def test_a_queued_prompt_counts(marks):
    assert said(t.queued("and the tests", **marks)) == [("prompt", "and the tests")]


def test_a_queued_prompt_may_have_blocks():
    blocks = [PICTURE, {"type": "text", "text": REMINDER}, {"type": "text", "text": "this one"}]
    messages = parse(t.queued(blocks, humanTurn=True)).messages
    assert [(m.kind, m.text) for m in messages] == [("notice", REMINDER), ("prompt", "this one")]
    assert messages[1].blobs == ({"sha256": SHA, "media_type": "image/png"},)


@pytest.mark.parametrize(
    "marks",
    [
        {"commandMode": "task-notification"},
        {"origin": {"kind": "peer"}},
        {"origin": {"kind": "coordinator"}, "commandMode": None, "isMeta": True},
        {},
    ],
)
def test_what_the_machine_queued_does_not(marks):
    assert said(t.queued("finished", **marks)) == [("notice", "finished")]


@pytest.mark.parametrize(
    ("content", "media_type"),
    [
        ({"type": "image", "file": {"base64": MARKER, "type": "image/png"}}, "image/png"),
        ({"type": "pdf", "file": {"base64": MARKER, "filePath": "/work/a"}}, "application/pdf"),
    ],
)
def test_a_file_named_in_a_prompt(content, media_type):
    file = {"type": "file", "filename": "/work/a", "displayPath": "a", "content": content}
    [message] = parse(t.record("attachment", attachment=file)).messages
    assert (message.kind, message.text) == ("notice", "Attached a")
    assert message.blobs == ({"sha256": SHA, "media_type": media_type},)


def test_other_attachments():
    file = {"type": "file", "displayPath": "a.py", "content": {"type": "text", "file": {}}}
    assert said(t.record("attachment", attachment=file)) == [("notice", "Attached a.py")]
    assert said(t.record("attachment", attachment={"type": "date", "content": "x"})) == []


# --- replies -----------------------------------------------------------------------------


def test_the_blocks_of_a_reply():
    line = parse(
        t.assistant(
            {"type": "thinking", "thinking": "hmm", "signature": "secret"},
            {"type": "text", "text": "Done."},
            {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls é"}},
            {"type": "server_tool_use", "id": "t2", "name": "advisor", "input": {}},
            {
                "type": "advisor_tool_result",
                "tool_use_id": "t2",
                "content": {"type": "advisor_result", "text": "fine"},
            },
            {"type": "advisor_tool_result", "tool_use_id": "t3", "content": {"encrypted": "zzz"}},
            tokens=7,
        )
    )
    assert [(m.kind, m.text, m.tool_name, m.tool_use_id) for m in line.messages] == [
        ("thinking", "hmm", None, None),
        ("reply", "Done.", None, None),
        ("tool_use", '{"command": "ls é"}', "Bash", "t1"),
        ("tool_use", "{}", "advisor", "t2"),
        ("tool_result", "fine", None, "t2"),
        ("tool_result", None, None, "t3"),
    ]
    assert (line.model, line.api_message_id) == ("claude-test", "msg-1")
    assert line.usage == Usage(1, 7, 100, 1000)


@pytest.mark.parametrize("block", [{"type": "thinking", "thinking": ""}, {"type": "new"}, 5])
def test_usage_always_has_a_message_to_sit_on(block):
    line = parse(t.assistant(block))
    assert line.usage is not None
    assert len(line.messages) == 1


def test_an_error_claude_code_wrote_is_not_a_reply():
    line = parse(t.reply("API Error", model="<synthetic>"))
    assert [(m.kind, m.text) for m in line.messages] == [("notice", "API Error")]
    assert line.usage is None


# --- the envelope --------------------------------------------------------------------------


def test_history_copied_from_another_session_is_inherited():
    assert not parse(t.user("hi")).inherited
    assert parse(Transcript(session=EARLIER).user("hi")).inherited
    assert parse(t.user("hi", forkedFrom={"sessionId": EARLIER})).inherited
    assert not parse('{"type": "user", "message": {"content": "hi"}}').inherited


def test_titles():
    assert parse(title(" Fix the login ")).title == "Fix the login"
    assert parse(title("Login", "ai-title")).title == "Login"
    assert parse(title("  ")).title is None


def test_a_marker_is_only_a_blob_if_it_was_lifted():
    line = t.user(f"what does {MARKER} mean?")
    assert said(line, lifted=[]) == [("prompt", f"what does {MARKER} mean?")]
    assert said(line, lifted=[SHA]) == [("prompt", "what does [blob] mean?")]
    assert parse(line, lifted=[SHA]).messages[0].blobs == ({"sha256": SHA, "media_type": None},)


def test_a_payload_that_was_not_lifted_is_not_shown():
    small = {"type": "image", "source": {**PICTURE["source"], "data": "aGk="}}
    assert said(t.user([small]), lifted=[]) == [("prompt", "[image/png]")]


def test_times_are_one_spelling_of_utc():
    assert normalise_time("2026-01-02T03:04:05Z") == "2026-01-02T03:04:05.000Z"
    assert normalise_time("2026-01-02T03:04:05.678901+05:30") == "2026-01-01T21:34:05.678Z"
    assert normalise_time("2026-01-02") == "2026-01-02T00:00:00.000Z"
    for bad in (None, 5, "", "yesterday", "0001-01-01T00:00:00+05:00"):
        assert normalise_time(bad) is None


def test_text_that_utf8_cannot_carry_is_replaced():
    [message] = parse(r'{"type": "user", "message": {"content": "cut \ud83d\u0000"}}').messages
    assert message.text == "cut \ufffd\ufffd"


def test_wrong_types_anywhere_do_not_raise():
    """Put every kind of wrong value at every place of every kind of line."""
    lines = [
        t.user([PICTURE, {"type": "text", "text": "x"}], origin={"kind": "human"}),
        t.result([PICTURE, {"type": "text", "text": "x"}]),
        t.queued([{"type": "text", "text": "x"}], humanTurn=True, origin={"kind": "human"}),
        t.assistant({"type": "text", "text": "x"}, {"type": "tool_use", "input": {"a": 1}}),
        t.record("system", content="x"),
        t.record("attachment", attachment={"type": "file", "content": {"file": {"base64": "x"}}}),
        title("x"),
    ]
    for line in lines:
        for broken in _broken(json.loads(line)):
            for message in parse(json.dumps(broken)).messages:
                assert message.text is None or isinstance(message.text, str)


def _broken(value):
    """Copies of a JSON value with one part of it, at any depth, replaced."""
    yield from (None, 5, -1.5, True, "", "text", [], {}, [None], [[["x"]]], {"type": []}, 10**30)
    if isinstance(value, dict):
        for key in value:
            yield from ({**value, key: other} for other in _broken(value[key]))
    elif isinstance(value, list):
        for i in range(len(value)):
            yield from ([*value[:i], other, *value[i + 1 :]] for other in _broken(value[i]))


@pytest.mark.parametrize("line", ["", "not json", "[" * 100_000, "null", "[]", "5", '{"type":'])
def test_a_line_that_is_not_a_record_says_nothing(line):
    assert parse(line).messages == ()


def test_nesting_deeper_than_python_follows():
    for depth in (100, 400, 900, 990, 5000):
        nested = "[" * depth + "]" * depth
        parse(f'{{"type": "user", "message": {{"content": {nested}}}}}')
        block = f'{{"type": "tool_use", "input": {nested}}}'
        parse(f'{{"type": "assistant", "message": {{"content": [{block}], "usage": {{}}}}}}')
