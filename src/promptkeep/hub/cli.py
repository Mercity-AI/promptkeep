"""The `promptkeep hub` commands: running a hub, and reading what it stores.

    promptkeep hub serve                         the server the plugin sends to
    promptkeep hub identity add ann           someone whose work it stores
    promptkeep hub pair ann --url https://…   a code that connects one machine
    promptkeep hub token create --scope read --identity ann
    promptkeep hub sessions --identity ann    stored sessions, newest activity first
    promptkeep hub show KEY --tools              one session as a conversation
    promptkeep hub prompts --q deploy            what people typed
    promptkeep hub export KEY --raw              the transcript, byte for byte
    promptkeep hub move KEY ben                  give a session to another identity
    promptkeep hub delete KEY --yes
    promptkeep hub reindex                       rebuild messages from the stored lines

They work on the data directory itself, so they run on the hub's host, next to
a running server or without one. Whoever can read that directory can read
everything: there is no login here, and identities and tokens can only be made
here. As in ``promptkeep.cli``, reads present what a ``reader`` function
returns, as plain text that pipes and greps.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import IO, Any
from urllib.parse import urlsplit

import uvicorn

from . import derive, reader, store, upkeep
from .app import create_app
from .models import Session
from .transcript import MAIN_FILE

# Terminal control sequences: transcripts are full of them, and printing one
# lets whatever Claude read recolour, retitle or write to this terminal.
_CONTROL = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|[\x00-\x08\x0b-\x1f\x7f-\x9f]")

# Which kinds `show` prints only on request, and the flag that asks for them.
_OPTIONAL_KINDS = {"tool_use": "--tools", "tool_result": "--tools", "thinking": "--thinking"}

# How `show` titles each kind.
_LABELS = {"prompt": "user", "reply": "claude", "tool_use": "tool", "tool_result": "result"}


def main(argv: Sequence[str]) -> None:
    """Parse the arguments after `promptkeep hub` and run one command."""
    args = _build_parser().parse_args(argv)
    data = Path(args.data or os.environ.get("PROMPTKEEP_HUB_DATA") or "promptkeep-hub")

    # Only what starts a hub may create one: anything else would answer a
    # mistyped --data with an empty hub, and leave it there.
    if not args.creates and not (data / "hub.db").exists():
        raise SystemExit(
            f"promptkeep hub: no hub at {data} (pass --data DIR or set PROMPTKEEP_HUB_DATA)"
        )
    try:
        store.open_hub(data)
        args.run(args)
    except store.HubError as exc:
        raise SystemExit(f"promptkeep hub: {exc.detail}") from None
    except ValueError as exc:
        # reader raises ValueError for a time or a query it can't use.
        raise SystemExit(f"promptkeep hub: {exc}") from None
    finally:
        store.close_hub()


def _build_parser() -> argparse.ArgumentParser:
    """The argument parser: every command takes `--data`, and names what runs it."""
    parser = argparse.ArgumentParser(
        prog="promptkeep hub", description="Store Claude Code sessions, and read them back."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    data = argparse.ArgumentParser(add_help=False)
    data.add_argument(
        "--data", help="the hub's directory (default: $PROMPTKEEP_HUB_DATA or ./promptkeep-hub)"
    )

    def command(
        group: Any, name: str, run: Callable[[argparse.Namespace], None], help: str, **defaults: Any
    ) -> argparse.ArgumentParser:
        """Add one command to a group of them."""
        added = group.add_parser(name, parents=[data], help=help)
        added.set_defaults(run=run, creates=False, **defaults)
        return added

    # Running it.
    serve = command(commands, "serve", _serve, "run the server")
    serve.set_defaults(creates=True)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8421)
    serve.add_argument(
        "--trusted-proxy",
        metavar="IPS",
        help="believe X-Forwarded-* from these comma-separated addresses, or * (default: nobody)",
    )

    # Who may use it.
    identity = commands.add_parser("identity", help="whose work the hub stores")
    identities = identity.add_subparsers(dest="action", required=True)
    add = command(identities, "add", _identity_add, "add an identity")
    add.set_defaults(creates=True)
    add.add_argument("slug", help="lower-case letters, digits, - and _")
    add.add_argument("--name", help="how to show it (default: the slug)")
    command(identities, "list", _identity_list, "every identity, with session and prompt counts")
    pair = command(commands, "pair", _pair, "a one-time code that connects a machine")
    pair.add_argument("identity")
    pair.add_argument(
        "--url", default="http://127.0.0.1:8421", help="how that machine reaches this hub"
    )
    token = commands.add_parser("token", help="tokens for reading over HTTP")
    tokens = token.add_subparsers(dest="action", required=True)
    create = command(tokens, "create", _token_create, "make a token; it is shown once")
    create.add_argument("--scope", choices=["read", "admin"], required=True)
    create.add_argument("--identity", help="whose sessions a read token may read")
    command(tokens, "list", _token_list, "every token, those of paired machines included")
    revoke = command(tokens, "revoke", _token_revoke, "stop a token from working")
    revoke.add_argument("id", type=int)

    # Reading it.
    sessions = command(commands, "sessions", _sessions, "stored sessions, newest activity first")
    prompts = command(commands, "prompts", _prompts, "what people typed, newest first")
    prompts.add_argument("--full", action="store_true", help="print each prompt in full")
    for listing in (sessions, prompts):
        listing.add_argument("--identity")
        listing.add_argument("--project", help="a session's cwd, or Claude's name for it")
        listing.add_argument("--q", metavar="TEXT", help="only what contains this")
        listing.add_argument("--since", metavar="TIME", help="ISO 8601; UTC unless it says")
        listing.add_argument("--until", metavar="TIME", help="up to, not including, this time")
        listing.add_argument("--limit", type=int, default=20)
    sessions.add_argument("--device", help="a device's name or id")
    show = command(commands, "show", _show, "one session as a conversation")
    show.add_argument("key")
    show.add_argument("--path", default=MAIN_FILE, help="a sub-agent's transcript instead")
    show.add_argument("--tools", action="store_true", help="include tool calls and results")
    show.add_argument("--thinking", action="store_true", help="include thinking")
    export = command(commands, "export", _export, "messages as JSON lines, or a raw transcript")
    export.add_argument("key", nargs="?", help="one session (default: all of them)")
    export.add_argument("--identity", help="only this identity's sessions")
    export.add_argument("--path", help="only this file of a session")
    export.add_argument("--raw", action="store_true", help="the stored lines, byte for byte")
    export.add_argument(
        "--every", action="store_true", help="with --raw: also what Claude Code later rewrote"
    )
    export.add_argument("-o", "--output", help="write to a file instead of stdout")

    # Changing it.
    move = command(commands, "move", _move, "give a session, and what follows, to an identity")
    move.add_argument("key")
    move.add_argument("identity")
    delete = command(commands, "delete", _delete, "delete a session and its files")
    delete.add_argument("key")
    delete.add_argument("--yes", action="store_true", help="really do it")
    reindex = command(commands, "reindex", _reindex, "rebuild messages from the stored lines")
    reindex.add_argument("key", nargs="?", help="one session (default: all of them)")

    # Keeping it.
    backup = command(commands, "backup", _backup, "copy the hub, running or not, to a directory")
    backup.add_argument("destination", type=Path)
    command(commands, "verify", _verify, "check the database and every stored file")
    return parser


# --- running it ------------------------------------------------------------------------


def _serve(args: argparse.Namespace) -> None:
    """Run the server until it is stopped.

    One process on purpose: SQLite has one writer, and the pairing limit is
    counted in memory. Forwarded headers are off unless asked for, because
    uvicorn's default believes them from any local process.
    """
    app = create_app()
    print(f"promptkeep hub at http://{args.host}:{args.port}", flush=True)
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        workers=1,
        log_level="warning",
        server_header=False,
        proxy_headers=args.trusted_proxy is not None,
        forwarded_allow_ips=args.trusted_proxy or "",
    )


# --- identities and tokens ---------------------------------------------------------------


def _identity_add(args: argparse.Namespace) -> None:
    """Create an identity."""
    added = store.add_identity(args.slug, args.name)
    print(f"added {added.slug} ({added.name})")
    print(f"connect a machine with: promptkeep hub pair {added.slug}")


def _identity_list(args: argparse.Namespace) -> None:
    """Every identity with its totals."""
    rows = [
        (row["slug"], row["name"], row["sessions"], row["prompts"], _when(row["last_activity_at"]))
        for row in reader.identities(None)["items"]
    ]
    headers = ("IDENTITY", "NAME", "SESSIONS", "PROMPTS", "LAST ACTIVITY")
    _table(headers, rows, right={2, 3}, empty="no identities yet")


def _pair(args: argparse.Namespace) -> None:
    """A pairing code, and the line to type in Claude Code on the other machine."""
    code = store.new_pairing_code(args.identity)
    url = args.url if "://" in args.url else f"https://{args.url}"

    # The plugin refuses to send a token in the clear unless it is told to.
    address = urlsplit(url)
    local = address.hostname in ("localhost", "127.0.0.1", "::1")
    consent = " --allow-http" if address.scheme == "http" and not local else ""
    print(f"code: {code} (works once, for 15 minutes)")
    print("In Claude Code on that machine:")
    print(f"  /promptkeep:setup {url} {code}{consent}")
    if local:
        print("That address only works on this machine; for another one, pass --url.")


def _token_create(args: argparse.Namespace) -> None:
    """Make a token. It alone goes to stdout, so a script can capture it."""
    print(store.mint_token(args.scope, args.identity))
    print("Store it now: it is not shown again.", file=sys.stderr)


def _token_list(args: argparse.Namespace) -> None:
    """Every token by id, with what it may do and whether it still works."""
    rows = [
        (
            row["id"],
            row["scope"],
            row["identity"] or "—",
            row["device"] or "—",
            f"…{row['hint']}",
            _when(row["created_at"]),
            _when(row["last_used_at"]),
            f"revoked {_when(row['revoked_at'])}" if row["revoked_at"] else "live",
        )
        for row in reader.tokens(None)["items"]
    ]
    headers = ("ID", "SCOPE", "IDENTITY", "DEVICE", "TOKEN", "CREATED", "LAST USED", "STATUS")
    _table(headers, rows, right={0}, empty="no tokens yet")


def _token_revoke(args: argparse.Namespace) -> None:
    """Revoke a token by id."""
    if not store.revoke_token(args.id):
        raise SystemExit(f"promptkeep hub: no live token with id {args.id}")
    print(f"revoked token {args.id}")


# --- reading ---------------------------------------------------------------------------


def _sessions(args: argparse.Namespace) -> None:
    """Stored sessions as a table."""
    found = _listed(reader.sessions, args, "identity", "device", "project", "q", "since", "until")
    rows = [
        (
            row["key"],
            row["identity"],
            row["device"]["name"],
            _when(row["last_activity_at"]),
            row["prompt_count"],
            row["message_count"],
            row["output_tokens"],
            row["cwd"] or row["project"] or "—",
            _one_line(row["title"] or row["first_prompt"] or "—"),
        )
        for row in found
    ]
    headers = ("KEY", "IDENTITY", "DEVICE", "LAST ACTIVITY", "PROMPTS", "MESSAGES", "TOKENS OUT")
    _table(headers + ("CWD", "TITLE"), rows, right={4, 5, 6}, empty="no sessions")


def _prompts(args: argparse.Namespace) -> None:
    """What people typed, one line each, or in full."""
    found = _listed(reader.prompts, args, "identity", "project", "q", "since", "until")
    if not args.full:
        rows = [
            (_when(row["timestamp"]), row["identity"], row["session"], _one_line(_said(row), 100))
            for row in found
        ]
        _table(("WHEN", "IDENTITY", "SESSION", "PROMPT"), rows, empty="no prompts")
        return
    for row in found:
        print(f"--- {_when(row['timestamp'])} · {row['identity']} · {row['session']}")
        print(_plain(_said(row)))
        print()


def _show(args: argparse.Namespace) -> None:
    """A session: a header, then the conversation, then what was left out of it."""
    about = _required(reader.session(None, args.key), args.key)
    if args.path not in [file["path"] for file in about["files"]]:
        raise SystemExit(f"promptkeep hub: session {args.key} has no file {args.path!r}")
    print(_plain(about["title"] or about["session_id"]))
    print(
        f"{about['identity']} · {_plain(about['device']['name'])} · {_plain(about['cwd'] or '—')}"
        f" · {_when(about['started_at'])} to {_when(about['last_activity_at'])}"
    )
    print(
        f"{about['prompt_count']} prompts · {about['message_count']} messages · "
        f"{about['input_tokens']} tokens in, {about['output_tokens']} out, "
        f"{about['cache_read_tokens']} read from cache, {about['cache_write_tokens']} written to it"
    )
    for file in about["files"]:
        if file["path"] != args.path:
            print(f"also: --path {_plain(file['path'])} ({file['lines']} lines)")

    # Notices are the machine talking to itself: one line is enough to know.
    # Claude often withholds its thinking, and then there is nothing to show.
    hidden: dict[str, int] = {}
    wanted = {"--tools": args.tools, "--thinking": args.thinking}
    for row in _messages(args.key, args.path):
        if row["kind"] == "thinking" and not row["text"]:
            continue
        flag = _OPTIONAL_KINDS.get(row["kind"])
        if flag is not None and not wanted[flag]:
            hidden[flag] = hidden.get(flag, 0) + 1
            continue
        text = _one_line(_said(row), 100) if row["kind"] == "notice" else _plain(_said(row))
        label = _LABELS.get(row["kind"], row["kind"])
        name = f" {_plain(row['tool_name'])}" if row["tool_name"] else ""
        history = " · from an earlier session" if row["inherited"] else ""
        print(f"\n{label}{name} · {_when(row['timestamp'])}{history}")
        print("\n".join(f"  {line}".rstrip() for line in text.splitlines()))
    if hidden:
        counts = ", ".join(f"{count} with {flag}" for flag, count in hidden.items())
        print(f"\nnot shown: {counts}")


def _export(args: argparse.Namespace) -> None:
    """Messages as JSON lines, each with its session's key and file, or one raw transcript."""
    if args.key is not None:
        keys: Iterator[str] = iter([_required(reader.session(None, args.key), args.key)["key"]])
    else:
        keys = (row["key"] for row in _pages(reader.sessions, identity=args.identity))
    if args.raw:
        if args.key is None:
            raise SystemExit("promptkeep hub: --raw exports one session; say which")
        path = args.path or MAIN_FILE
        lines = reader.raw_lines(None, args.key, path, args.every)
        if lines is None:
            raise SystemExit(f"promptkeep hub: session {args.key} has no file {path!r}")
    else:
        lines = _exported(keys, args.path)

    # Bytes, not text: a raw line may hold what no text encoding accepts.
    if args.output is None:
        _write(lines, sys.stdout.buffer)
        return
    with open(args.output, "wb") as file:
        count = _write(lines, file)
    print(f"wrote {count} lines to {args.output}", file=sys.stderr)


def _exported(keys: Iterator[str], path: str | None) -> Iterator[str]:
    """Every message of some sessions as JSON, file by file."""
    for key in keys:
        # A session deleted since it was listed has nothing left to export.
        about = reader.session(None, key) or {"files": []}
        for name in dict.fromkeys(file["path"] for file in about["files"]):
            if path is None or name == path:
                for row in _messages(key, name):
                    record = {"session": key, "path": name, **row}
                    yield json.dumps(record, ensure_ascii=False)


def _write(lines: Iterator[str], out: IO[bytes]) -> int:
    """Write lines to a binary stream; returns how many."""
    count = 0
    for line in lines:
        out.write(line.encode("utf-8", "surrogatepass") + b"\n")
        count += 1
    out.flush()
    return count


# --- changing --------------------------------------------------------------------------


def _move(args: argparse.Namespace) -> None:
    """Give a session to another identity; what the laptop sends later follows it."""
    moved = store.move_session(args.key, args.identity)
    print(f"{moved.key} now belongs to {moved.identity.slug}")


def _delete(args: argparse.Namespace) -> None:
    """Delete a session, once the user has said --yes to a description of it."""
    about = _required(reader.session(None, args.key), args.key)
    what = f"{about['key']} ({about['identity']}, {about['prompt_count']} prompts, "
    what += f"{_one_line(about['title'] or about['first_prompt'] or 'untitled')})"
    if not args.yes:
        raise SystemExit(f"promptkeep hub: this deletes {what} for good; add --yes to do it")
    store.delete_session(args.key)
    print(f"deleted {what}")


def _backup(args: argparse.Namespace) -> None:
    """Copy the hub, which may be running, to a directory another hub could serve."""
    copied = upkeep.backup(args.destination)
    print(f"backed up to {args.destination} ({copied} new blobs)")


def _verify(args: argparse.Namespace) -> None:
    """Check the database and every blob; exit code 1 if anything is wrong."""
    problems = 0
    for problem in upkeep.verify():
        print(problem)
        problems += 1
    if problems:
        raise SystemExit(f"promptkeep hub: {problems} problems found")
    print("everything is there and intact")


def _reindex(args: argparse.Namespace) -> None:
    """Rebuild one session's messages, or everybody's."""
    session = None
    if args.key is not None:
        session = _required(Session.get_or_none(Session.key == args.key), args.key)
    print(f"read {derive.reindex(session)} lines again")


# --- helpers ---------------------------------------------------------------------------


def _pages(read: Callable[..., Any], *args: Any, start: str = "cursor", **filters: Any) -> Any:
    """Every item of a paged listing. ``start`` names the parameter that takes the cursor."""
    cursor = None
    while True:
        page = read(None, *args, limit=500, **{start: cursor}, **filters)
        yield from page["items"]
        cursor = page["next_cursor"]
        if cursor is None:
            return


def _messages(key: str, path: str) -> Iterator[dict[str, Any]]:
    """Every message of one file of a session, in order."""
    yield from _pages(reader.messages, key, start="after", path=path)


def _listed(read: Callable[..., Any], args: argparse.Namespace, *names: str) -> list[Any]:
    """Up to --limit items matching the named filters, saying so when there are more."""
    found: list[Any] = []
    for row in _pages(read, **{name: getattr(args, name) for name in names}):
        if len(found) >= args.limit:
            print(f"only the first {args.limit}; there are more (--limit)", file=sys.stderr)
            break
        found.append(row)
    return found


def _required(found: Any, key: str) -> Any:
    """``found``, or exit because no session has this key."""
    if found is None:
        raise SystemExit(f"promptkeep hub: no session with key {key!r}")
    return found


def _table(
    headers: tuple[str, ...],
    rows: list[tuple[Any, ...]],
    right: set[int] | None = None,
    empty: str = "nothing to show",
) -> None:
    """Print an aligned table, its columns as wide as their content; ``right`` aligns numbers.

    The same look as ``promptkeep.cli``'s, but its cells are other people's
    text, so they are stripped of anything a terminal would act on.
    """
    if not rows:
        print(empty)
        return
    right = right or set()
    cells = [headers, *(tuple(_plain(str(value)) for value in row) for row in rows)]
    widths = [max(len(row[i]) for row in cells) for i in range(len(headers))]
    for row in cells:
        line = "  ".join(
            value.rjust(widths[i]) if i in right else value.ljust(widths[i])
            for i, value in enumerate(row)
        )
        print(line.rstrip())


def _said(row: dict[str, Any]) -> str:
    """A message's text, then a line for each image or file that came with it."""
    blobs = [f"[{blob['media_type'] or 'file'} {blob['sha256']}]" for blob in row["blobs"]]
    return "\n".join(([row["text"]] if row["text"] else []) + blobs)


def _plain(text: str) -> str:
    """Text without the characters a terminal would obey rather than print."""
    return _CONTROL.sub("", text)


def _one_line(text: str, width: int = 60) -> str:
    """Text on one line, cut to ``width`` with an ellipsis."""
    line = " ".join(_plain(text).split())
    return line if len(line) <= width else line[: width - 1] + "…"


def _when(timestamp: str | None) -> str:
    """A stored time (always UTC) to the minute, or a dash."""
    return timestamp[:16].replace("T", " ") if timestamp else "—"
