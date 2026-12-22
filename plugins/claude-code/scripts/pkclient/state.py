"""The client's private directory: configuration, identity rules, locks and the log.

Everything lives in ``~/.promptkeep/claude-code`` (or ``$PROMPTKEEP_HOME``), on
purpose outside Claude's settings, plugin data and the project. Those can be
synced to another machine or committed to a repository, and pairing must never
travel with them.

``config.json`` holds the only secrets (ingest tokens). Its shape::

    device    {"id", "name", "os_user", "platform"}: minted once per directory
    profiles  name -> {"url", "token", "identity", "person", "limits"}
    names     name -> {"identity", "url"}: what each name ever stood for, kept after forget
    default   a profile name, "off", or null
    rules     folder -> a profile name or "off"
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import time
from contextlib import contextmanager
from pathlib import Path

SESSION_ID = re.compile(r"[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
PROFILE_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,62}")

# Words `use` gives a meaning of its own, so no profile may be called that.
RESERVED = ("off", "ask", "clear")

DEFAULT_LIMITS = {"max_file_bytes": 50 * 1024 * 1024, "max_request_bytes": 144 * 1024 * 1024}
LOG_BYTES = 1024 * 1024


# --- files ----------------------------------------------------------------------------


def home() -> Path:
    """The state directory, resolved on every call so tests can point it elsewhere."""
    return Path(os.environ.get("PROMPTKEEP_HOME") or Path.home() / ".promptkeep" / "claude-code")


def folder(*parts: str) -> Path:
    """A directory under the state directory, created private on first use."""
    path = home().joinpath(*parts)
    if not path.is_dir():
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path


def read_json(path: Path, default=None):
    """The file's JSON, or ``default`` when there is no such file.

    A file that exists but does not parse raises. Treating it as missing would
    forget who owns a session and decide again, possibly for the wrong person.
    """
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return default


def write_json(path: Path, data) -> None:
    """Replace a file atomically, readable by this user only."""
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=True, separators=(",", ":"))
    os.replace(temporary, path)


def log(message: str) -> None:
    """Append a line to client.log. Callers never pass tokens or conversation text."""
    path = folder() / "client.log"

    # One old generation is enough to look back at a bad day.
    if path.exists() and path.stat().st_size > LOG_BYTES:
        os.replace(path, path.with_suffix(".log.old"))

    with open(path, "a", encoding="utf-8", errors="replace") as handle:
        handle.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} [{os.getpid()}] {message}\n")


# --- locks ----------------------------------------------------------------------------


def try_lock(name: str) -> int | None:
    """Take a lock without waiting: its file descriptor, or None if it is held.

    flock belongs to the open file, so it goes away with its process however
    that ends. Descriptors are not inherited, so a child never keeps one alive.
    """
    fd = os.open(folder("locks") / name, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return None
    return fd


@contextmanager
def lock(name: str, timeout: float = 5.0):
    """Hold a lock for a block; TimeoutError rather than hanging Claude behind it."""
    deadline = time.monotonic() + timeout
    fd = try_lock(name)
    while fd is None:
        if time.monotonic() > deadline:
            raise TimeoutError(f"lock {name} is busy")
        time.sleep(0.005)
        fd = try_lock(name)
    try:
        yield
    finally:
        os.close(fd)


# --- configuration --------------------------------------------------------------------


def load_config() -> dict:
    """The configuration, with every key present even before the first pairing."""
    empty = {"device": None, "profiles": {}, "names": {}, "default": None, "rules": {}}
    # default_chosen: a person picked the default, rather than the order of pairing.
    return {**empty, "default_chosen": False, **read_json(home() / "config.json", {})}


@contextmanager
def edit_config():
    """Read, change and write the configuration under its lock."""
    with lock("config"):
        config = load_config()
        yield config
        write_json(folder() / "config.json", config)


def limits_of(config: dict, profile: str | None) -> dict:
    """The size caps the profile's hub announced when it was paired."""
    known = config["profiles"].get(profile) or {}
    return {**DEFAULT_LIMITS, **(known.get("limits") or {})}


# --- identity -------------------------------------------------------------------------


def same_folder(one: str, other: str) -> bool:
    """Whether two paths are one folder, through symlinks and letter case alike."""
    try:
        return os.path.samefile(one, other)
    except OSError:
        return one == other


def match_rule(rules: dict, cwd: str | None) -> tuple[str, str] | None:
    """The (folder, profile) rule closest above ``cwd``, or None.

    Walks up from the folder itself, so the first hit is the longest rule.
    Compares files rather than spelling: on a Mac ~/Ben and ~/ben are the same
    folder, and a rule that missed over that would record the wrong person.
    """
    if not cwd or not rules:
        return None

    here = Path(os.path.realpath(cwd))
    for candidate in (here, *here.parents):
        for rule, profile in rules.items():
            if same_folder(str(candidate), rule):
                return rule, profile
    return None


def owner(name: str | None) -> str | None:
    """A configured name as a segment owner: "off", "ask" and nothing at all are nobody."""
    return None if name in (None, "off", "ask") else name


def forced_profile() -> str | None:
    """What $PROMPTKEEP_PROFILE decides, if anything. Names are lower case; "ask" decides nothing."""
    name = (os.environ.get("PROMPTKEEP_PROFILE") or "").strip().lower()
    return name if name not in ("", "ask") else None


def resolve(config: dict, cwd: str | None, chosen: str | None) -> tuple[str | None, str]:
    """Whose session this is, and why: the contract's four steps, first match wins.

    The answer is a profile's name, "off", "ask" or None; ``owner`` reduces it.
    A name that is not paired here is still returned as the owner. Its bytes
    wait for that profile; falling through to the next step would hand one
    person's session to whoever is the machine's default.
    """
    if forced_profile():
        return forced_profile(), "set by PROMPTKEEP_PROFILE"

    if chosen:
        return chosen, "chosen with /promptkeep:use"

    rule = match_rule(config["rules"], cwd)
    if rule:
        return rule[1], f"folder rule for {rule[0]}"

    if config["default"]:
        return config["default"], "this machine's default"
    return None, "this machine has no default profile"


# --- one choice per Claude process ----------------------------------------------------


def _choice_file() -> Path | None:
    """Where the running Claude process keeps its `use` choice, if it told us its pid."""
    pid = os.environ.get("CLAUDE_PID", "")
    return folder("chosen") / pid if pid.isdigit() else None


def remember_choice(name: str) -> None:
    """Keep a `use` choice for the sessions this Claude process starts next.

    /clear and /branch start a session with a new id in the same process. The
    person at the keyboard has not changed, so neither may the identity.
    """
    path = _choice_file()
    if path:
        write_json(path, name)


def recall_choice() -> str | None:
    """What `use` last chose in this Claude process."""
    path = _choice_file()
    return read_json(path) if path else None


def forget_choice() -> None:
    """Drop the choice: the process ended, or a new one was given an old pid."""
    path = _choice_file()
    if path:
        path.unlink(missing_ok=True)


# --- what went wrong last -------------------------------------------------------------


def load_health() -> dict:
    """profile name -> {"error", "at"} for every profile whose last upload failed."""
    return read_json(home() / "health.json", {})


def set_health(profile: str, error: str | None) -> None:
    """Record a profile's latest failure, or clear it. Only uploaders write this."""
    health = load_health()
    if error == health.get(profile, {}).get("error"):
        return
    if error is None:
        del health[profile]
    else:
        health[profile] = {"error": error, "at": time.strftime("%Y-%m-%d %H:%M")}
    write_json(folder() / "health.json", health)
