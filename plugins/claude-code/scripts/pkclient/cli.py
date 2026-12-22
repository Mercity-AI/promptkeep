"""The commands a person types: setup, use, status, sync, import, forget.

The first four are also skills (``/promptkeep:setup`` and so on), so whatever is
printed here ends up in a conversation. Nothing here ever prints a token.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import shlex
import socket
import sys
import time
import urllib.parse
import uuid
from pathlib import Path

from . import hook, sessions, state, upload

LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")


class Refused(Exception):
    """A command cannot do what was asked; the message says why, for a person."""


# --- setup ----------------------------------------------------------------------------


def _clean_url(url: str, allow_http: bool) -> str:
    """The hub's address in one normal form, refusing to send a token in the clear."""
    parts = urllib.parse.urlsplit(url if "://" in url else f"https://{url}")
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username:
        raise Refused(f"'{url}' is not a hub address. It looks like https://hub.example.com")
    if parts.scheme == "http" and parts.hostname not in LOCAL_HOSTS and not allow_http:
        raise Refused(
            "That address is not encrypted, so anyone on the way could read your sessions. "
            "Use https://, or add --allow-http if you are sure about this network."
        )
    return f"{parts.scheme}://{parts.netloc}{parts.path}".rstrip("/")


def _ask(hub: upload.Hub, method: str, path: str, body: bytes = b"", **headers) -> tuple[int, dict]:
    """One request in the foreground, with network trouble put in plain words."""
    try:
        return hub.request(method, path, body, **headers)
    except (OSError, upload.http.client.HTTPException) as error:
        raise Refused(f"Could not reach the hub: {error}") from error


def _free_name(config: dict, wanted: str, asked_for: bool, identity: str, url: str) -> str:
    """A profile name that never stood for anyone else on this machine.

    Bytes waiting in old sessions are bound to a name. Giving that name a new
    meaning would deliver them to the wrong person, so a taken one gets a
    number. Asking for a name with --as may move the same identity to a new
    address, which is how a hub that changed its URL keeps its backlog.
    """
    name, number = wanted, 1
    while name in config["names"] or name in state.RESERVED:
        known = config["names"].get(name, {"identity": None, "url": None})
        same_place = known["url"] == url or (asked_for and name == wanted)
        if known["identity"] == identity and same_place:
            break
        number += 1
        name = f"{wanted}-{number}"
    return name


def setup(args: argparse.Namespace) -> None:
    """Pair this machine: trade a code for a token and store it as a profile."""
    url = _clean_url(args.url, args.allow_http)
    if args.name and (not state.PROFILE_NAME.fullmatch(args.name) or args.name in state.RESERVED):
        raise Refused(
            "A profile name is lower-case letters, digits, - and _, and not off, ask or clear."
        )

    # The device id is minted once and kept, so pairing again is the same device.
    with state.edit_config() as config:
        config["device"] = config["device"] or {
            "id": str(uuid.uuid4()),
            "name": socket.gethostname().split(".")[0],
            "os_user": getpass.getuser(),
            "platform": sys.platform,
        }
        device = config["device"]

    hub = upload.Hub(url)
    body = json.dumps({"code": args.code, "device": device}).encode()
    status, answer = _ask(hub, "POST", "/v1/pair", body, Content_Type="application/json")
    if status == 403:
        raise Refused("The hub did not accept that code. A code works once, for 15 minutes.")
    if status != 200 or not answer.get("token"):
        raise Refused(f"The hub did not pair this machine: {upload.explain(status, answer)}")

    # Also proves that the token works; its limits are optional knowledge.
    hub = upload.Hub(url, answer["token"])
    status, about = _ask(hub, "GET", "/v1/whoami")
    limits = about.get("limits") if status == 200 else None

    identity = str(answer["identity"])
    person = str(answer.get("name") or identity)
    with state.edit_config() as config:
        # The same identity paired again: the hub has revoked the old token, so
        # every profile that used it gets the new one.
        again = [
            name
            for name, known in config["profiles"].items()
            if known["identity"] == identity and known["url"] == url
        ]
        for name in again:
            config["profiles"][name]["token"] = answer["token"]

        wanted = args.name or (again[0] if again else identity)
        name = _free_name(config, wanted, bool(args.name), identity, url)
        first = not config["profiles"] and not config["default"]
        config["profiles"][name] = {
            "url": url,
            "token": answer["token"],
            "identity": identity,
            "person": person,
            "limits": limits if isinstance(limits, dict) else None,
        }
        config["names"][name] = {"identity": identity, "url": url}
        if first:
            config["default"] = name

        # A second person on this login. Nobody ever said the first one is who
        # sits here by default; that was only the order of pairing.
        usual = config["profiles"].get(config["default"])
        shared = bool(usual) and usual["identity"] != identity and not config["default_chosen"]
        if shared:
            config["default"] = "ask"
    state.set_health(name, None)

    print(f"Paired. Profile '{name}' stores sessions as {person} ({identity}) at {url}.")
    if name != wanted:
        print(f"It is not called '{wanted}': that name means something else on this machine.")
    if config["default"] == name:
        print("It is this machine's default: every session is stored under it unless a folder rule")
        print("or /promptkeep:use says otherwise. Recording starts with your next message.")
    else:
        if shared:
            print("More than one person uses this login now, so every new session asks whose it is")
            print("and is not sent before somebody says. To have a default again:")
            print("  /promptkeep:use <profile> --default")
        else:
            print(f"The default stays '{config['default'] or 'off'}'.")
        print("Use this profile with:")
        print(f"  /promptkeep:use {name}                 this session")
        print(f"  /promptkeep:use {name} --here ~/dir    every session in a folder")

    # Whatever was waiting for this profile can go now.
    hook.wake_uploader(hook.EVERYTHING)


# --- use ------------------------------------------------------------------------------


def _session_arg(args: argparse.Namespace) -> str | None:
    """The session a command was typed in, if it was typed in one."""
    sid = args.session or os.environ.get("CLAUDE_CODE_SESSION_ID") or ""
    return sid if state.SESSION_ID.fullmatch(sid) else None


def _use_session(sid: str, name: str) -> None:
    """Hand this session, from here on, to a profile or to nobody."""
    forced = state.forced_profile()
    if forced:
        raise Refused(
            f"PROMPTKEEP_PROFILE={forced} is set for this Claude Code and outranks this command. "
            "Quit, unset it and start again to switch."
        )

    # The transcript is written in the background. Cut once it is quiet, so that
    # what was said before is on the right side of the cut.
    transcript = (sessions.peek(sid) or {}).get("transcript") or ""
    size, deadline, still_since = -1, time.monotonic() + 2, time.monotonic()
    while time.monotonic() < min(deadline, still_since + upload.scaled(0.3)):
        now = os.path.getsize(transcript) if os.path.exists(transcript) else 0
        if now != size:
            size, still_since = now, time.monotonic()
        time.sleep(0.03)

    # A session no hook has reported yet decides when the first one does.
    why = "chosen with /promptkeep:use"
    with sessions.session(sid, create=True) as current:
        if not current["seen"]:
            current["chosen"] = name
            said = f"From here on this session is {_recorded(name)}."
        elif name != "off" and current["profile"] == name:
            said = f"This session is already {_recorded(name)}."
        elif name != "off" and current["held"] == "undecided":
            sessions.decide(current, name, why)
            said = f"This session is {_recorded(name)}, from its beginning."
        elif name != "off" and current["used"]:
            # Off is a promise about this session that nobody takes back.
            private = current["profile"] is None and not current["held"]
            if not private:
                sessions.withhold(current)
            said = "This session was switched off for good." if private else ""
        else:
            sessions.switch(current, name, why)
            said = f"From here on this session is {_recorded(name)}."
        if current["held"] == "handover":
            said = "This session holds somebody else's work, so nothing more of it is recorded."
        if name != "off" and current["seen"] and current["profile"] != name:
            said += f"\nType /clear now. What follows is {_recorded(name)}."
    state.remember_choice(name)
    hook.wake_uploader(sid)

    print(said)
    if name == "off":
        print("That is for good: to be recorded again, type /clear and choose a profile.")


def _use_folder(folder: str, name: str, sid: str | None) -> None:
    """Set or clear the rule for a folder and everything below it."""
    path = os.path.realpath(os.path.expanduser(folder))
    if name != "clear" and not os.path.isdir(path):
        raise Refused(f"There is no folder {path}.")

    # A rule for the same folder under another spelling is the same rule.
    with state.edit_config() as config:
        same = [rule for rule in config["rules"] if state.same_folder(rule, path)]
        for rule in same:
            del config["rules"][rule]
        if name != "clear":
            config["rules"][path] = name

    if name == "clear":
        print(f"Cleared the rule for {path}." if same else f"There was no rule for {path}.")
    else:
        print(f"New sessions in {path} and below are {_recorded(name)}.")

    # The difference between a rule and a switch has to be said, not guessed.
    current = sessions.peek(sid) if sid else None
    if name != "clear" and current and current["seen"] and current["profile"] != state.owner(name):
        print(f"This session is unchanged: still {_recorded(current['profile'])}.")
        print(f"To switch it too: /promptkeep:use {name}")


def _recorded(name: str | None) -> str:
    """How to say what a profile, "ask", "off" or nobody means for a session."""
    if name == "ask":
        return "held back until somebody says whose it is"
    return "not recorded" if name in (None, "off") else f"recorded as '{name}'"


def use(args: argparse.Namespace) -> None:
    """Choose a profile for this session, for a folder, or for the machine."""
    name, sid = args.profile.lower(), _session_arg(args)
    config = state.load_config()
    if name not in config["profiles"] and name not in state.RESERVED:
        paired = ", ".join(config["profiles"]) or "none yet"
        raise Refused(f"There is no profile '{name}' on this machine. Paired: {paired}.")
    if name == "clear" and args.here is None:
        raise Refused("'clear' removes a folder rule: use clear --here [PATH]")
    if name == "ask" and args.here is None and not args.default:
        raise Refused("'ask' is for new sessions: add --default or --here [PATH]")

    if args.here is not None:
        session_folder = (sessions.peek(sid) or {}).get("cwd") if sid else None
        _use_folder(args.here or session_folder or os.getcwd(), name, sid)
    elif args.default:
        with state.edit_config() as config:
            config["default"], config["default_chosen"] = name, True
        print(f"New sessions on this machine are {_recorded(name)}, unless a folder rule or")
        print("/promptkeep:use says otherwise. Sessions already started keep their owner.")
    elif sid:
        _use_session(sid, name)
    else:
        raise Refused("Not inside a Claude Code session. Add --here [PATH] or --default.")


# --- status ---------------------------------------------------------------------------


def _amount(size: int) -> str:
    """A byte count for people."""
    for unit in ("bytes", "KB", "MB"):
        if size < 1024:
            return f"{size:.0f} {unit}" if unit == "bytes" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def _terminal_command() -> str:
    """How to run this CLI from a terminal, wherever the plugin is installed."""
    launcher = Path(__file__).resolve().parents[1] / "launch.sh"
    return f"sh {shlex.quote(str(launcher))}"


def status(args: argparse.Namespace) -> None:
    """Show who is being recorded here, what is waiting, and what went wrong."""
    config = state.load_config()
    if not config["profiles"]:
        print("This machine is not paired. Nothing is recorded or sent.")
        print("Pair it: /promptkeep:setup <hub-url> <pairing-code>")
        return

    # This session, or what a session here would be.
    sid = _session_arg(args)
    current = sessions.peek(sid) if sid else None
    if current and current["seen"]:
        name = "ask" if current.get("held") == "undecided" else current["profile"]
        print(f"This session is {_recorded(name)} ({current['why']}).")
    else:
        profile, why = state.resolve(config, os.getcwd(), None)
        print(f"A new session in this folder would be {_recorded(profile)} ({why}).")

    # Waiting bytes over every session, by profile.
    totals: dict = {}
    untraced = 0
    for known in sessions.known():
        with sessions.session(known) as about:
            if about["seen"]:
                sessions.scan(about)
                untraced += not about.get("traced", True) and bool(about["profile"])
            for profile, size in sessions.waiting(about).items():
                totals[profile] = totals.get(profile, 0) + size
    unknown = totals.pop(None, 0)

    print("\nProfiles")
    health = state.load_health()
    for name, about in config["profiles"].items():
        default = ", this machine's default" if config["default"] == name else ""
        print(f"  {name}: {about['person']} ({about['identity']}) at {about['url']}{default}")
        print(f"    waiting to be sent: {_amount(totals.pop(name, 0))}")
        if name in health:
            print(f"    last error, {health[name]['at']}: {health[name]['error']}")
    for name, size in totals.items():
        print(f"  {name}: not paired here, {_amount(size)} waiting for it")
    if config["default"] == "ask":
        print("  default: every new session asks whose it is")
    elif config["default"] not in config["profiles"]:
        print(f"  default: {config['default'] or 'none, so only rules and /promptkeep:use record'}")

    if config["rules"]:
        print("\nFolder rules")
        for folder, name in config["rules"].items():
            print(f"  {folder}: {name}")

    if untraced:
        print(
            f"\n{untraced} sessions began as a copy of another and hold no message yet to tell of"
        )
        print("which. They wait for one, or for `import`.")
    if unknown:
        print(
            f"\n{_amount(unknown)} in known sessions has no owner: written before pairing, before"
        )
        print(
            "anybody said whose it is, or during a handover. It is not sent; `import` can assign it."
        )
    print(f"\nIn a terminal: {_terminal_command()} --help")


# --- sync and import ------------------------------------------------------------------


def _upload(sids: list[str]) -> int:
    """Upload sessions now and say how it went; the exit code is 1 if something is left."""
    uploader = upload.run_now(sids)
    if uploader is None:
        raise Refused("Another upload is still running. Try again in a minute.")
    print(f"Sent {uploader.sent_lines} lines and {uploader.sent_files} files.")
    for profile, problem in uploader.problems.items():
        print(f"{profile}: {problem}")
    return 1 if uploader.problems else 0


def sync(args: argparse.Namespace) -> int:
    """Send everything that is waiting, in the foreground."""
    if not state.load_config()["profiles"]:
        raise Refused("This machine is not paired: /promptkeep:setup <hub-url> <pairing-code>")

    # The hub takes a line it already has as a duplicate, so this is only slow.
    if args.again:
        for sid in sessions.known():
            with sessions.session(sid) as current:
                sessions.rewind(current)
    return _upload(sessions.known())


def _peek_transcript(path: Path) -> dict:
    """The cwd and entrypoint a transcript names in its first records."""
    about: dict = {"cwd": None, "entrypoint": None}
    with open(path, "rb") as handle:
        for _ in range(200):
            line = handle.readline(1024 * 1024)
            if not line or about["cwd"]:
                break
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict) and isinstance(record.get("cwd"), str):
                about = {"cwd": record["cwd"], "entrypoint": record.get("entrypoint")}
    return about


def import_(args: argparse.Namespace) -> int:
    """Assign sessions from before pairing to a profile and send them.

    Never happens by itself: old sessions on a shared machine could be
    anyone's. Leaves alone what already has an owner, what was switched off,
    and folders whose rule names someone else.
    """
    config, name = state.load_config(), args.profile
    if name not in config["profiles"]:
        raise Refused(f"There is no profile '{name}' on this machine.")
    wanted = {os.path.realpath(os.path.expanduser(args.project)): name} if args.project else None
    oldest = time.time() - args.since * 86400 if args.since else 0

    # Collect candidates: how many sessions and bytes each folder would add.
    root = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude") / "projects"
    chosen, folders, others, shared = [], {}, 0, []
    for path in sorted([*root.glob("*/*.jsonl"), *sessions.kept_transcripts()]):
        if not state.SESSION_ID.fullmatch(path.stem):
            continue
        source = sessions.transcript_of(path)
        if source.stat().st_mtime < oldest:
            continue
        about = _peek_transcript(source)
        if wanted and not state.match_rule(wanted, about["cwd"]):
            continue

        # What several people had their hands in is not for a bulk command to give away.
        current = sessions.peek(path.stem)
        if args.only and path.stem != args.only:
            continue
        if current and current["held"] == "handover" and not args.only:
            shared.append(path.stem)
            continue

        # A known session offers only what was left without an owner.
        if current and current["seen"]:
            size = sessions.waiting(current).get(None, 0)
        else:
            probe = {"transcript": str(path)}
            size = sum(info.st_size for _, info in sessions.files_on_disk(probe).values())
        if not size:
            continue

        rule = state.match_rule(config["rules"], about["cwd"])
        if rule and rule[1] != name:
            others += 1
            continue
        chosen.append((path, about))
        count, total = folders.get(about["cwd"], (0, 0))
        folders[about["cwd"]] = (count + 1, total + size)

    # Show the plan by folder; that is where a stranger's sessions stand out.
    for folder, (count, size) in sorted(folders.items(), key=lambda item: str(item[0])):
        print(f"  {count:4d} sessions  {_amount(size):>10}  {folder or '(folder unknown)'}")
    if others:
        print(f"Left out: {others} sessions in folders whose rule names another profile.")
    if shared:
        print("Left out, because more than one person used them. To assign one all the same:")
        for sid in shared:
            print(f"  import --profile {name} --only {sid}")
    if not chosen:
        print("Nothing to import.")
        return 0
    if not args.yes:
        print(f"This would store {len(chosen)} sessions as '{name}'. Check that they are all")
        print("theirs, then run it again with --yes. Nothing has been sent.")
        return 0

    # Take ownership of all of them first, since forks look at their origins.
    for path, about in chosen:
        with sessions.session(path.stem, create=True) as current:
            if not current["seen"]:
                current.update(about, transcript=str(path), project=path.parent.name, seen=True)
                current["used"] = True
                current.update(profile=name, why="imported")
                sessions.scan(current)
            sessions.assign(current, name, sure=bool(args.only))
    return _upload([path.stem for path, _ in chosen])


def forget(args: argparse.Namespace) -> None:
    """Remove a profile and its token from this machine."""
    with state.edit_config() as config:
        if config["profiles"].pop(args.profile, None) is None:
            raise Refused(f"There is no profile '{args.profile}' on this machine.")
        was_default = config["default"] == args.profile
        if was_default:
            config["default"] = None
        ruled = [folder for folder, name in config["rules"].items() if name == args.profile]
    state.set_health(args.profile, None)

    print(f"Forgot '{args.profile}'. What the hub already has stays there, and so does the")
    print("token until you revoke it on the hub.")
    if was_default and config["profiles"]:
        print("It was the default, so sessions are not recorded now unless a folder rule or")
        print("/promptkeep:use says so. Choose another: /promptkeep:use <profile> --default")
    for folder in ruled:
        print(f"The rule for {folder} stays, so nobody else is recorded there. To remove it:")
        print(f"  /promptkeep:use clear --here {shlex.quote(folder)}")


# --- the command line -----------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    """Describe the commands. --session is what the skills pass, so it stays out of help."""
    parser = argparse.ArgumentParser(
        prog="promptkeep (Claude Code plugin)",
        description="Store Claude Code sessions on a promptkeep hub, under the right identity.",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def command(name: str, action, summary: str) -> argparse.ArgumentParser:
        """Add one command with the options they all share."""
        sub = commands.add_parser(name, help=summary, description=summary)
        sub.add_argument("--session", help=argparse.SUPPRESS)
        sub.set_defaults(action=action)
        return sub

    sub = command("setup", setup, "pair this machine with a hub")
    sub.add_argument("url", metavar="hub-url")
    sub.add_argument("code", metavar="pairing-code")
    sub.add_argument("--as", dest="name", metavar="NAME", help="what to call the profile here")
    sub.add_argument("--allow-http", action="store_true", help="accept an unencrypted address")

    sub = command("use", use, "choose who is recorded: this session, a folder, or the machine")
    sub.add_argument("profile", help="a profile, 'off', 'ask', or 'clear' with --here")
    where = sub.add_mutually_exclusive_group()
    where.add_argument("--here", nargs="?", const="", metavar="PATH", help="a folder's rule")
    where.add_argument("--default", action="store_true", help="this machine's default")

    command("status", status, "show who is recorded, what is waiting, and the last error")
    sub = command("sync", sync, "send everything that is waiting, now")
    sub.add_argument(
        "--again", action="store_true", help="and what was sent before (a hub lost it)"
    )

    sub = command("import", import_, "store sessions from before pairing (shows a plan first)")
    sub.add_argument("--profile", required=True, help="whose sessions they are")
    which = sub.add_mutually_exclusive_group(required=True)
    which.add_argument("--project", metavar="PATH", help="only sessions started in this folder")
    which.add_argument("--all", action="store_true", help="every session on this machine")
    which.add_argument("--only", metavar="ID", help="one session, even if several people used it")
    sub.add_argument("--since", type=float, metavar="DAYS", help="only sessions this recent")
    sub.add_argument("--yes", action="store_true", help="really do it")

    sub = command("forget", forget, "remove a profile from this machine")
    sub.add_argument("profile")
    return parser


def main(argv: list[str]) -> int:
    """Run one command; refusals are a sentence, not a traceback."""
    args = _parser().parse_args(argv)
    try:
        return args.action(args) or 0
    except (Refused, OSError) as problem:
        print(problem)
        return 1
