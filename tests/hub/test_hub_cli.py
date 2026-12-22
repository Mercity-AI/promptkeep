"""`promptkeep hub`: run ``promptkeep.cli.main`` as a shell would and read what it prints."""

import json
import subprocess
import sys

import pytest
from transcripts import IMAGE, Transcript, enroll, send, title

from promptkeep import cli
from promptkeep.hub import cli as hub_cli
from promptkeep.hub import reader, store
from promptkeep.hub.models import Session

AGENT = "subagents/agent-1.jsonl"


@pytest.fixture
def data(tmp_path, monkeypatch):
    """A hub directory with one session of ann's in it, found through the environment."""
    folder = tmp_path / "hub"
    store.open_hub(folder)
    ann = enroll("ann")
    t, agent = Transcript(), Transcript("agent")
    send(
        ann,
        [
            t.user([{"type": "text", "text": "Deploy\nit \x1b[31mnow\x1b]0;pwned\x07"}, IMAGE]),
            t.assistant({"type": "thinking", "thinking": "Should I?"}, id="a"),
            t.reply("On it.", id="a"),
            t.tool(id="a", input={"command": "make"}),
            t.result("built"),
            t.user("background noise", isMeta=True),
            title("Release day"),
        ],
    )
    send(ann, [agent.user("check it"), agent.reply("Checked.")], path=AGENT)
    store.close_hub()
    monkeypatch.setenv("PROMPTKEEP_HUB_DATA", str(folder))
    return folder


@pytest.fixture
def key(data):
    """The key of ann's session."""
    store.open_hub(data)
    found = Session.get().key
    store.close_hub()
    return found


def run(capsys, *argv):
    """Run `promptkeep hub ...` and return what it printed to stdout."""
    cli.main(["hub", *argv])
    return capsys.readouterr().out


def refused(*argv):
    """Run a command that must fail, and return its message."""
    with pytest.raises(SystemExit) as failure:
        cli.main(["hub", *argv])
    return str(failure.value)


# --- the data directory ------------------------------------------------------------------


@pytest.mark.parametrize(
    "command",
    [
        ["sessions"],
        ["prompts"],
        ["show", "k"],
        ["export"],
        ["reindex"],
        ["identity", "list"],
        ["token", "list"],
        ["pair", "ann"],
        ["token", "create", "--scope", "admin"],
        ["move", "k", "ann"],
        ["delete", "k", "--yes"],
    ],
)
def test_only_starting_a_hub_creates_one(tmp_path, command):
    missing = tmp_path / "typo"
    assert "no hub at" in refused(*command, "--data", str(missing))
    assert not missing.exists()


def test_data_wins_over_the_environment(data, tmp_path, capsys):
    assert "added ben (Ben)" in run(
        capsys, "identity", "add", "ben", "--name", "Ben", "--data", str(tmp_path / "new")
    )
    assert "ben" not in run(capsys, "identity", "list")
    assert "ben" in run(capsys, "identity", "list", "--data", str(tmp_path / "new"))


# --- identities, pairing, tokens -----------------------------------------------------------


def test_identities(data, capsys):
    header, row = run(capsys, "identity", "list").strip().splitlines()
    assert header.split() == ["IDENTITY", "NAME", "SESSIONS", "PROMPTS", "LAST", "ACTIVITY"]
    assert row.split() == ["ann", "Ann", "1", "1", "2026-01-01", "00:00"]
    assert "already exists" in refused("identity", "add", "ann")


@pytest.mark.parametrize(
    ("url", "line"),
    [
        ("https://hub.example.com", "/promptkeep:setup https://hub.example.com {code}"),
        ("hub.example.com", "/promptkeep:setup https://hub.example.com {code}"),
        ("http://127.0.0.1:8421", "/promptkeep:setup http://127.0.0.1:8421 {code}"),
        ("http://10.0.0.5:8421", "/promptkeep:setup http://10.0.0.5:8421 {code} --allow-http"),
    ],
)
def test_pair_prints_the_line_to_type(data, capsys, url, line):
    out = run(capsys, "pair", "ann", "--url", url).splitlines()
    code = out[0].split()[1]
    assert out[2].strip() == line.format(code=code)
    store.open_hub(data)
    paired = store.pair(code, {"id": "bbbbbbbb-0000-4000-8000-000000000001", "name": "desk"})
    assert paired.identity.slug == "ann"
    store.close_hub()


def test_pair_needs_an_identity_that_exists(data):
    assert refused("pair", "nobody") == "promptkeep hub: no such identity"


def test_tokens(data, capsys):
    token = run(capsys, "token", "create", "--scope", "read", "--identity", "ann").strip()
    store.open_hub(data)
    assert store.authenticate(token).scope == "read"
    store.close_hub()

    # The list shows the paired laptop's token and this one, and neither in full.
    out = run(capsys, "token", "list")
    assert token not in out
    row = next(line for line in out.splitlines() if f"…{token[-4:]}" in line)
    assert row.split()[1:3] == ["read", "ann"]
    run(capsys, "token", "revoke", row.split()[0])
    store.open_hub(data)
    assert store.authenticate(token) is None
    store.close_hub()
    assert "revoked" in run(capsys, "token", "list")
    assert "no live token" in refused("token", "revoke", row.split()[0])


def test_a_read_token_needs_an_identity(data):
    assert "an identity" in refused("token", "create", "--scope", "read")


# --- reading -----------------------------------------------------------------------------


def test_sessions(data, key, capsys):
    header, row = run(capsys, "sessions").strip().splitlines()
    assert header.startswith("KEY")
    assert row.startswith(key)
    assert "/work/app" in row
    assert row.endswith("Release day")
    assert run(capsys, "sessions", "--q", "nothing like it") == "no sessions\n"
    assert "ISO 8601" in refused("sessions", "--since", "yesterday")


def test_a_cut_listing_says_so(data, capsys):
    store.open_hub(data)
    other = "22222222-2222-4333-8444-555555555555"
    send(enroll("ann"), [Transcript(session=other).user("another")], session=other)
    store.close_hub()
    cli.main(["hub", "prompts", "--limit", "1"])
    out, err = capsys.readouterr()
    assert len(out.splitlines()) == 2
    assert "there are more" in err
    cli.main(["hub", "prompts", "--limit", "2"])
    assert capsys.readouterr().err == ""


def test_prompts(data, key, capsys):
    row = run(capsys, "prompts").splitlines()[1]
    assert row.split()[:4] == ["2026-01-01", "00:00", "ann", key]
    assert "Deploy it now" in row
    assert "Deploy\nit now" in run(capsys, "prompts", "--full")


def test_show(data, key, capsys):
    out = run(capsys, "show", key)
    assert out.startswith("Release day\nann · laptop · /work/app")
    assert "user · 2026-01-01 00:00\n  Deploy\n  it now" in out
    assert "  [image/png " in out
    assert "claude · 2026-01-01 00:00\n  On it." in out
    assert "notice · 2026-01-01 00:00\n  background noise" in out
    assert "make" not in out and "Should I?" not in out
    assert "not shown: 1 with --thinking, 2 with --tools" in out
    assert f"also: --path {AGENT} (2 lines)" in out

    out = run(capsys, "show", key, "--tools", "--thinking")
    assert 'tool Bash · 2026-01-01 00:00\n  {"command": "make"}' in out
    assert "result · 2026-01-01 00:00\n  built" in out
    assert "thinking · 2026-01-01 00:00\n  Should I?" in out
    assert "not shown" not in out
    assert "Checked." in run(capsys, "show", key, "--path", AGENT)
    assert "no session with key" in refused("show", "nope")
    assert "has no file" in refused("show", key, "--path", "nope")


def test_nothing_reaches_the_terminal_that_it_would_obey(data, key, capsys):
    for command in (["sessions"], ["prompts"], ["prompts", "--full"], ["show", key, "--tools"]):
        out = run(capsys, *command)
        assert "\x1b" not in out and "\x07" not in out


def test_export_messages(data, key, capsys):
    rows = [json.loads(line) for line in run(capsys, "export").splitlines()]
    assert [(row["path"], row["kind"]) for row in rows] == [
        ("main.jsonl", "prompt"),
        ("main.jsonl", "thinking"),
        ("main.jsonl", "reply"),
        ("main.jsonl", "tool_use"),
        ("main.jsonl", "tool_result"),
        ("main.jsonl", "notice"),
        (AGENT, "notice"),
        (AGENT, "reply"),
    ]
    assert {row["session"] for row in rows} == {key}
    assert len(run(capsys, "export", key, "--path", AGENT).splitlines()) == 2
    assert run(capsys, "export", "--identity", "nobody") == ""


def test_export_raw_is_byte_exact(data, key, tmp_path, capsysbinary):
    store.open_hub(data)
    sent = [*reader.raw_lines(None, key)]
    assert IMAGE["source"]["data"] in sent[0]
    store.close_hub()
    expected = "".join(f"{line}\n" for line in sent).encode()
    cli.main(["hub", "export", key, "--raw"])
    assert capsysbinary.readouterr().out == expected
    cli.main(["hub", "export", key, "--raw", "-o", str(tmp_path / "out.jsonl")])
    assert (tmp_path / "out.jsonl").read_bytes() == expected
    assert "say which" in refused("export", "--raw")
    assert "has no file" in refused("export", key, "--raw", "--path", "nope")


# --- changing ----------------------------------------------------------------------------


def test_move(data, key, capsys):
    run(capsys, "identity", "add", "ben")
    assert run(capsys, "move", key, "ben") == f"{key} now belongs to ben\n"
    assert key in run(capsys, "sessions", "--identity", "ben")
    assert "no such session" in refused("move", "nope", "ben")


def test_delete_asks_first(data, key, capsys):
    message = refused("delete", key)
    assert "Release day" in message and "--yes" in message
    assert key in run(capsys, "sessions")
    assert run(capsys, "delete", key, "--yes").startswith(f"deleted {key}")
    assert run(capsys, "sessions") == "no sessions\n"


def test_reindex(data, key, capsys):
    before = run(capsys, "show", key, "--tools")
    assert run(capsys, "reindex") == "read 9 lines again\n"
    assert run(capsys, "reindex", key) == "read 9 lines again\n"
    assert run(capsys, "show", key, "--tools") == before
    assert "no session with key" in refused("reindex", "nope")


# --- serving, and the extra ----------------------------------------------------------------


def test_serve_believes_forwarded_headers_only_when_told(tmp_path, capsys, monkeypatch):
    calls = []
    monkeypatch.setattr(hub_cli.uvicorn, "run", lambda app, **options: calls.append(options))
    new = str(tmp_path / "new")
    assert "http://127.0.0.1:8421" in run(capsys, "serve", "--data", new)
    run(capsys, "serve", "--data", new, "--host", "0.0.0.0", "--trusted-proxy", "10.0.0.1")
    assert (calls[0]["proxy_headers"], calls[0]["forwarded_allow_ips"]) == (False, "")
    assert (calls[1]["proxy_headers"], calls[1]["forwarded_allow_ips"]) == (True, "10.0.0.1")
    assert calls[0]["workers"] == calls[1]["workers"] == 1
    assert (tmp_path / "new" / "hub.db").exists()


def test_a_missing_extra_is_explained():
    """In a fresh interpreter, so that hiding the module can't leak into other tests."""
    script = (
        "import sys; sys.modules['fastapi'] = None\n"
        "from promptkeep import cli\n"
        "cli.main(['hub', 'sessions'])"
    )
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert done.returncode == 1
    assert "pip install 'promptkeep[hub]'" in done.stderr


def test_the_librarys_cli_lists_the_hub(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    assert "stores Claude Code sessions" in capsys.readouterr().out
