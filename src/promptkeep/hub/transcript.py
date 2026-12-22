"""Reading one line of a Claude Code transcript.

Pure: a line of text in, a ``ParsedLine`` out, no database. This is the only
module that knows the transcript format, which is undocumented and changes
between Claude Code versions. So nothing in it trusts a shape: a field of the
wrong type reads as absent, a record of an unknown type yields no messages,
and no input makes it raise. What it misses today is still in the raw line,
and ``promptkeep hub reindex`` picks it up once this module learns it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Iterator
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any

# The path of a session's own transcript; every other file is a sub-agent's.
MAIN_FILE = "main.jsonl"

# Where store lifted a base64 payload out of the line.
_MARKER = re.compile(r"\$pkblob:([0-9a-f]{64})\$")

# What stands in a message's text for a blob that was in the middle of it.
_PLACEHOLDER = "[blob]"

# Characters JSON can spell and a TEXT column can't hold: half of a UTF-16
# pair, left by a client that cut a string mid-emoji, and NUL, where SQLite's
# own functions stop reading.
_UNSTORABLE = re.compile("[\x00\ud800-\udfff]")

# The tags Claude Code wraps around text it puts in the user's turn.
_REMINDER = re.compile(r"\s*<system-reminder\b[^>]*>.*?</system-reminder>\s*", re.DOTALL)
_COMMAND = re.compile(r"\s*<command-(?:name|message)>")
_COMMAND_NAME = re.compile(r"<command-name>(.*?)</command-name>", re.DOTALL)
_COMMAND_ARGS = re.compile(r"<command-args>(.*?)</command-args>", re.DOTALL)
_BASH_INPUT = re.compile(r"\s*<bash-input>(.*?)</bash-input>", re.DOTALL)
_OUTPUT_TAG = re.compile(r"</?(?:local-command|bash)-std(?:out|err)>")

# User text no person typed, on records that carry no other sign of it.
_MACHINE_TEXT = re.compile(
    r"\s*(?:\[Request interrupted by user"
    r"|<(?:local-command-(?:stdout|stderr|caveat)|bash-std(?:out|err)|task-notification"
    r"|teammate-message|agent-message|cross-session-message)\b)"
)

# Any of these on a user record means its text was not typed by a person.
_MACHINE_FLAGS = ("isMeta", "isCompactSummary", "isVisibleInTranscriptOnly", "isSidechain")

# The readable fields of a block that has no "text": tool references, web
# search hits, code execution output.
_TEXT_FIELDS = ("tool_name", "title", "url", "stdout", "stderr", "error_code")


@dataclass(frozen=True, slots=True)
class Usage:
    """The tokens one API response reported."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


@dataclass(frozen=True, slots=True)
class ParsedMessage:
    """One message found in a line. kind and blobs are as ``models.Message`` has them."""

    kind: str
    text: str | None = None
    blobs: tuple[dict[str, str | None], ...] = ()
    tool_name: str | None = None
    tool_use_id: str | None = None


@dataclass(frozen=True, slots=True)
class ParsedLine:
    """What one transcript line says; every field is empty when it doesn't.

    At most one of ``messages`` is a prompt. A line with ``usage`` always has
    at least one message, so the tokens have a row to sit on.
    """

    type: str | None = None
    uuid: str | None = None
    parent_uuid: str | None = None
    timestamp: str | None = None
    inherited: bool = False
    model: str | None = None
    api_message_id: str | None = None
    usage: Usage | None = None
    title: str | None = None
    messages: tuple[ParsedMessage, ...] = ()


@dataclass(frozen=True, slots=True)
class _Media:
    """An image or document inside a message: its payload (or marker) and type."""

    data: Any
    media_type: Any


def parse_line(text: str, session_id: str, lifted: Collection[str] | None = None) -> ParsedLine:
    """Parse one stored line of the session ``session_id``.

    ``lifted`` holds the blob hashes store really took out of this line; a
    marker for any other hash is text somebody wrote and stays text. None
    trusts every marker.
    """
    # Not JSON, or nested deeper than Python will follow: stored, not understood.
    try:
        record = json.loads(text)
        return _parse_record(record, session_id, lifted) if isinstance(record, dict) else _NOTHING
    except (ValueError, RecursionError):
        return _NOTHING


def normalise_time(value: Any) -> str | None:
    """An ISO 8601 time as UTC with milliseconds and a Z, or None.

    Every stored timestamp has this one spelling, so comparing them as text
    is comparing them in time. A time without an offset is taken as UTC.
    """
    if not isinstance(value, str):
        return None
    try:
        moment = datetime.fromisoformat(value)
        moment = moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment.astimezone(UTC)
    except (ValueError, OverflowError):
        return None
    return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")


_NOTHING = ParsedLine()


def _parse_record(
    record: dict[str, Any], session_id: str, lifted: Collection[str] | None
) -> ParsedLine:
    """The envelope every record shares, plus whatever its type adds."""
    # A resumed session copies its predecessor's records with their session id;
    # some versions of a fork rewrite the id and note the origin instead.
    origin_session = record.get("sessionId")
    line = ParsedLine(
        type=_string(record.get("type")),
        uuid=_string(record.get("uuid")),
        parent_uuid=_string(record.get("parentUuid")),
        timestamp=normalise_time(record.get("timestamp")),
        inherited=(isinstance(origin_session, str) and origin_session != session_id)
        or isinstance(record.get("forkedFrom"), dict),
    )

    # Titles are the one thing read from a record that is not a message.
    if line.type in ("custom-title", "ai-title"):
        title = _string(record.get("customTitle" if line.type == "custom-title" else "aiTitle"))
        return replace(line, title=title.strip() or None if title else None)

    # An unknown type yields no messages; its line is stored all the same.
    if line.type == "assistant":
        return _parse_assistant(line, _mapping(record.get("message")), lifted)
    if line.type == "user":
        messages = _user_messages(record, lifted)
    elif line.type == "attachment":
        messages = _attachment_messages(_mapping(record.get("attachment")), lifted)
    elif line.type == "system":
        messages = _system_messages(record, lifted)
    else:
        messages = []
    return replace(line, messages=tuple(messages))


# --- assistant records ---------------------------------------------------------------


def _parse_assistant(
    line: ParsedLine, message: dict[str, Any], lifted: Collection[str] | None
) -> ParsedLine:
    """One piece of an API response: usually a single content block.

    The response's usage is repeated on every piece; ``derive`` counts it once.
    """
    model = _string(message.get("model"))
    line = replace(line, model=model, api_message_id=_string(message.get("id")))

    # Claude Code writes its own errors as a reply from a model of this name.
    if model == "<synthetic>":
        notice = _message("notice", message.get("content"), lifted)
        return replace(line, messages=(notice,) if notice else ())

    # A block is one message, even a thinking block whose text was withheld.
    content = message.get("content")
    blocks = content if isinstance(content, list) else [{"type": "text", "text": content}]
    messages = [m for block in blocks if (m := _assistant_block(_mapping(block), lifted))]

    # Usage must have somewhere to sit, even if no block was understood.
    usage = _usage(message.get("usage"))
    if usage is not None and not messages:
        messages = [ParsedMessage("notice")]
    return replace(line, usage=usage, messages=tuple(messages))


def _assistant_block(block: dict[str, Any], lifted: Collection[str] | None) -> ParsedMessage | None:
    """One content block of a response, or None for a type we don't know."""
    kind = _string(block.get("type")) or ""
    if kind == "text":
        return _message("reply", block.get("text"), lifted)
    if kind in ("thinking", "redacted_thinking"):
        return _message("thinking", block.get("thinking"), lifted) or ParsedMessage("thinking")

    # tool_use, server_tool_use, mcp_tool_use: the arguments, as JSON.
    if kind.endswith("tool_use"):
        arguments = json.dumps(block.get("input"), ensure_ascii=False)
        found = _message("tool_use", arguments, lifted) or ParsedMessage("tool_use")
        return replace(
            found, tool_name=_string(block.get("name")), tool_use_id=_string(block.get("id"))
        )

    # advisor_tool_result, web_search_tool_result: answers from tools that ran
    # on Anthropic's side, so they arrive inside the reply.
    if kind.endswith("tool_result"):
        return _tool_result(block, lifted)
    return None


def _usage(value: Any) -> Usage | None:
    """The usage block of a response, or None when it has none."""
    if not isinstance(value, dict):
        return None
    return Usage(
        input_tokens=_count(value.get("input_tokens")),
        output_tokens=_count(value.get("output_tokens")),
        cache_read_tokens=_count(value.get("cache_read_input_tokens")),
        cache_write_tokens=_count(value.get("cache_creation_input_tokens")),
    )


# --- everything that arrives in the user's turn ----------------------------------------


def _user_messages(record: dict[str, Any], lifted: Collection[str] | None) -> list[ParsedMessage]:
    """A user record: tool results, text the machine wrote, or a person's prompt."""
    content = _mapping(record.get("message")).get("content")

    # Tool results come back as the user's turn. Text beside one is Claude Code's.
    results: list[ParsedMessage] = []
    others: list[Any] = []
    for block in content if isinstance(content, list) else []:
        if _mapping(block).get("type") == "tool_result":
            results.append(_tool_result(block, lifted))
        else:
            others.append(block)
    if results:
        beside = _message("notice", others, lifted)
        return [*results, beside] if beside else results

    # A flag or an origin other than a person settles it.
    origin = _mapping(record.get("origin")).get("kind")
    machine = (
        any(record.get(flag) for flag in _MACHINE_FLAGS)
        or origin not in (None, "human")
        or record.get("promptSource") == "system"
    )
    if machine:
        notice = _message("notice", content, lifted)
        return [notice] if notice else []
    return _typed_messages(content, lifted)


def _attachment_messages(
    attachment: dict[str, Any], lifted: Collection[str] | None
) -> list[ParsedMessage]:
    """What an attachment record adds to the conversation, which is mostly nothing.

    The two that matter are a prompt typed while Claude was working, which is
    never written as a user record, and a file named with @.
    """
    kind = attachment.get("type")
    if kind == "file":
        # The file's name, and the file itself when it is a picture or a PDF;
        # the text of any other is in the raw line.
        content = _mapping(attachment.get("content"))
        inner = _mapping(content.get("file"))
        name = attachment.get("displayPath") or attachment.get("filename")
        parts: list[Any] = [name if isinstance(name, str) else "a file"]
        if "base64" in inner:
            media_type = "application/pdf" if content.get("type") == "pdf" else inner.get("type")
            parts.append(_Media(inner["base64"], media_type))
        attached = _message("notice", parts, lifted)
        return [replace(attached, text=f"Attached {attached.text}")] if attached else []
    if kind != "queued_command":
        return []

    # Agents and finished tasks are queued the same way, so it must say it was a person.
    origin = _mapping(attachment.get("origin")).get("kind")
    human = attachment.get("humanTurn") is True or origin == "human"
    if attachment.get("commandMode") == "prompt" and human and not attachment.get("isMeta"):
        return _typed_messages(attachment.get("prompt"), lifted)
    notice = _message("notice", attachment.get("prompt"), lifted)
    return [notice] if notice else []


def _system_messages(record: dict[str, Any], lifted: Collection[str] | None) -> list[ParsedMessage]:
    """A system record that has text: a notice, or a slash command the person ran."""
    content = record.get("content")
    if not isinstance(content, str):
        return []
    command = None if record.get("isMeta") else _command(content)
    found = _message("prompt" if command else "notice", command or _unwrapped(content), lifted)
    return [found] if found else []


def _typed_messages(content: Any, lifted: Collection[str] | None) -> list[ParsedMessage]:
    """A turn a person took: one prompt, and a notice for each thing added to it."""
    before: list[str] = []
    typed: list[str | _Media] = []
    after: list[str] = []
    for part in _parts(content):
        if isinstance(part, _Media):
            typed.append(part)
            continue

        # Reminders are put in front of what the person wrote.
        while reminder := _REMINDER.match(part):
            before.append(reminder.group().strip())
            part = part[reminder.end() :]

        # What is left is a command, a shell line with its output, or plain text.
        if command := _command(part):
            typed.append(command)
        elif shell := _BASH_INPUT.match(part):
            typed.append(f"!{shell.group(1).strip()}")
            after.append(_unwrapped(part[shell.end() :]))
        elif _MACHINE_TEXT.match(part):
            after.append(_unwrapped(part))
        else:
            typed.append(part)

    # In reading order, leaving out whatever turned out to be empty.
    found = [_message("notice", text, lifted) for text in before]
    found.append(_message("prompt", typed, lifted))
    found.extend(_message("notice", text, lifted) for text in after)
    return [message for message in found if message]


def _command(text: str) -> str | None:
    """A slash command as the person typed it, or None if the text isn't one."""
    name = _COMMAND_NAME.search(text) if _COMMAND.match(text) else None
    if name is None:
        return None
    arguments = _COMMAND_ARGS.search(text)
    typed = f"/{name.group(1).strip().lstrip('/')} {arguments.group(1) if arguments else ''}"
    return typed.strip()


def _unwrapped(text: str) -> str:
    """A command's output without the tags around it."""
    return _OUTPUT_TAG.sub("", text)


# --- content blocks --------------------------------------------------------------------


def _tool_result(block: dict[str, Any], lifted: Collection[str] | None) -> ParsedMessage:
    """What a tool answered; a message even when the answer is empty or encrypted."""
    found = _message("tool_result", block.get("content"), lifted) or ParsedMessage("tool_result")
    return replace(found, tool_use_id=_string(block.get("tool_use_id")))


def _message(kind: str, content: Any, lifted: Collection[str] | None) -> ParsedMessage | None:
    """The text and blobs of ``content`` as one message, or None if it has neither."""
    texts: list[str] = []
    blobs: list[dict[str, str | None]] = []

    def claim(marker: re.Match[str], media_type: Any = None) -> str:
        """Turn a marker into a blob, or hand it back if nothing was lifted there."""
        if lifted is not None and marker.group(1) not in lifted:
            return marker.group()
        blobs.append({"sha256": marker.group(1), "media_type": _string(media_type)})
        return _PLACEHOLDER

    # A payload too small to have been lifted is named, never shown as text.
    for part in _parts(content):
        if isinstance(part, _Media):
            marker = _MARKER.fullmatch(part.data) if isinstance(part.data, str) else None
            if marker is None or claim(marker, part.media_type) != _PLACEHOLDER:
                texts.append(f"[{_string(part.media_type) or 'file'}]")
        elif text := _MARKER.sub(claim, _clean(part)).strip():
            texts.append(text)
    if not texts and not blobs:
        return None
    return ParsedMessage(kind, "\n".join(texts) or None, tuple(blobs))


def _parts(content: Any) -> Iterator[str | _Media]:
    """The text and media in a content value: a string, a block, or a list of either."""
    if isinstance(content, (str, _Media)):
        yield content
    elif isinstance(content, list):
        for item in content:
            yield from _parts(item)
    elif isinstance(content, dict):
        source = content.get("source")
        if isinstance(source, dict):
            # An image or a document: text ones and links read as text.
            if source.get("type") == "base64":
                yield _Media(source.get("data"), source.get("media_type"))
            else:
                yield from _parts(source.get("data") or source.get("url"))
        elif isinstance(content.get("text"), str):
            yield content["text"]
        else:
            fields = [content.get(name) for name in _TEXT_FIELDS]
            yield " ".join(value for value in fields if isinstance(value, str))


# --- values we don't trust -------------------------------------------------------------


def _mapping(value: Any) -> dict[str, Any]:
    """``value`` if it is an object, else an empty one."""
    return value if isinstance(value, dict) else {}


def _string(value: Any) -> str | None:
    """``value`` if it is a non-empty string that can be stored, else None."""
    return _clean(value) if isinstance(value, str) and value else None


def _clean(text: str) -> str:
    """``text`` with the characters a TEXT column can't hold replaced."""
    return _UNSTORABLE.sub("\ufffd", text)


def _count(value: Any) -> int:
    """A token count: ``value`` if it is a sane non-negative integer, else 0."""
    sane = isinstance(value, int) and not isinstance(value, bool) and 0 <= value < 2**53
    return value if sane else 0
