"""What runs on every Claude Code hook: note the session, wake the uploader, get out of the way.

A hook must never fail, block or say anything Claude would read as output (a
PreCompact hook's stdout, for one, becomes instructions for the summary). The
only thing printed is one JSON line at SessionStart for the person at the
keyboard, saying under which identity they are being recorded.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

from . import sessions, state

# Marks "sweep every session", next to the session ids in the wake directory.
EVERYTHING = "all"


def wake_uploader(*names: str) -> None:
    """Leave a note for the uploader and make sure one is running, fully detached.

    The note comes first. A running uploader looks for notes once more after
    giving up its lock, so between that and our look at the lock no trigger
    can fall through (see ``upload.main``).
    """
    for name in names:
        (state.folder("wake") / name).touch()

    # Somebody is at it already and will find the note.
    fd = state.try_lock("uploader")
    if fd is None:
        return
    os.close(fd)

    # Its own session and no inherited streams: Claude neither waits for it
    # nor takes it down when it exits.
    main = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "main.py")
    subprocess.Popen(
        [sys.executable, "-I", "-S", main, "upload"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        cwd=str(state.home()),
    )


def notice(current: dict, config: dict) -> str:
    """The line shown at session start: who this is recorded as, and why."""
    profile, why = current["profile"], current["why"]
    if current.get("held") == "undecided":
        names = " or ".join(f"/promptkeep:use {name}" for name in config["profiles"])
        return (
            f"promptkeep: whose session is this? {names}. Until you say, it is kept on this "
            "machine and not sent."
        )
    if profile is None:
        return f"promptkeep: this session is not recorded ({why})."

    known = config["profiles"].get(profile)
    if not known:
        return (
            f"promptkeep: this session belongs to '{profile}' ({why}), which is not paired on "
            "this machine. Nothing is sent until it is."
        )

    # With the environment in charge /promptkeep:use would only refuse.
    text = f"promptkeep: recording this session as {profile} ({why})."
    if not state.forced_profile():
        text += " Not you? /promptkeep:use"
    if profile in state.load_health():
        text += " Uploads are failing: /promptkeep:status"
    return text


def _say(message: str) -> None:
    """Show the person a line through the one channel a hook has for that."""
    print(json.dumps({"systemMessage": message}))


def _unpaired(starting: bool) -> None:
    """On a machine nobody paired: say so once, ever, and do nothing else."""
    if not starting or (state.home() / "noticed").exists():
        return
    (state.folder() / "noticed").touch()
    _say(
        "promptkeep is installed but this machine is not paired, so nothing is recorded or sent. "
        "To pair it: /promptkeep:setup <hub-url> <pairing-code>. This is shown once."
    )


def handle(event: dict) -> None:
    """React to one hook event."""
    name = event.get("hook_event_name")
    starting = name == "SessionStart"
    config = state.load_config()
    if not config["profiles"]:
        return _unpaired(starting)

    sid = sessions.session_id_of(event)
    if not sid:
        return None

    # A new process may have been given the pid of one that made a choice.
    if starting and event.get("source") == "startup":
        state.forget_choice()

    # Decide or confirm whose session this is, and secure its attachments.
    with sessions.session(sid, create=True) as current:
        sessions.observe(current, event, config)
        if name == "UserPromptSubmit" and isinstance(event.get("attachments"), list):
            limit = state.limits_of(config, current["profile"])["max_file_bytes"]
            sessions.spool(current, event["attachments"], limit)

    # After /clear the same process goes on as a new session; otherwise it is over.
    if name == "SessionEnd" and event.get("reason") not in ("clear", "resume"):
        state.forget_choice()

    # A start also picks up whatever interrupts, crashes and offline days left.
    wake_uploader(sid, *([EVERYTHING] if starting else []))
    if starting:
        _say(notice(current, config))
    return None


def main() -> int:
    """Handle the event on stdin. Whatever goes wrong is logged, and the exit code is 0."""
    try:
        handle(json.load(sys.stdin.buffer))
    except Exception as error:
        try:
            state.log(f"hook failed: {type(error).__name__}: {error}")
        except Exception:
            pass
    return 0
