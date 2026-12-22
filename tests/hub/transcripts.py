"""Synthetic transcripts for the read side's tests, and a way to upload them.

Every line is made up here. The shapes are those of real transcripts; none of
the content is.
"""

import base64
import itertools
import json

from promptkeep.hub import store

SESSION = "11111111-2222-4333-8444-555555555555"
EARLIER = "99999999-2222-4333-8444-555555555555"
LAPTOP = "aaaaaaaa-0000-4000-8000-000000000001"

# Large enough for store to lift out of its line.
PNG = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 8
IMAGE = {
    "type": "image",
    "source": {
        "type": "base64",
        "media_type": "image/png",
        "data": base64.b64encode(PNG).decode(),
    },
}


class Transcript:
    """Builds one transcript line at a time, with a uuid and a second on the clock for each."""

    def __init__(self, name="r", session=SESSION, minute=0):
        """``name`` starts every uuid; ``minute`` is when the transcript starts, in January 2026."""
        self.name = name
        self.session = session
        self.start = minute * 60
        self.count = itertools.count()

    def record(self, type, **fields):
        """A record of any type, as its JSON line."""
        number = next(self.count)
        clock = self.start + number
        time = f"2026-01-01T{clock // 3600:02}:{clock // 60 % 60:02}:{clock % 60:02}.000Z"
        envelope = {
            "type": type,
            "uuid": f"{self.name}-{number}",
            "sessionId": self.session,
            "timestamp": time,
        }
        return json.dumps({**envelope, **fields})

    def user(self, content, **fields):
        """A user record; ``content`` is a string or blocks."""
        return self.record("user", message={"role": "user", "content": content}, **fields)

    def result(self, content, tool_use_id="t1"):
        """A tool's answer."""
        block = {"type": "tool_result", "tool_use_id": tool_use_id, "content": content}
        return self.user([block])

    def queued(self, prompt, **attachment):
        """A prompt queued while Claude was working."""
        attachment = {"commandMode": "prompt", "prompt": prompt, **attachment}
        return self.record("attachment", attachment={"type": "queued_command", **attachment})

    def assistant(self, *blocks, id="msg-1", tokens=10, model="claude-test", **message):
        """One piece of a response. ``tokens`` is its output; the other counts follow from it."""
        usage = {
            "input_tokens": 1,
            "output_tokens": tokens,
            "cache_read_input_tokens": 100,
            "cache_creation_input_tokens": 1000,
        }
        body = {"id": id, "model": model, "content": list(blocks), "usage": usage, **message}
        return self.record("assistant", message=body)

    def reply(self, text, **options):
        """A response, or a piece of one, that is text."""
        return self.assistant({"type": "text", "text": text}, **options)

    def tool(self, name="Bash", tool_use_id="t1", input=None, **options):
        """A response, or a piece of one, that calls a tool."""
        block = {"type": "tool_use", "id": tool_use_id, "name": name, "input": input or {}}
        return self.assistant(block, **options)


def title(text, kind="custom-title"):
    """A line that names the session: the user's name for it, or with ai-title Claude's."""
    field = "customTitle" if kind == "custom-title" else "aiTitle"
    return json.dumps({"type": kind, field: text, "sessionId": SESSION})


def enroll(slug, device=LAPTOP, name="laptop"):
    """Pair a device with an identity, made if need be; returns who its token proves it to be."""
    if slug not in {row.slug for row in store.Identity.select()}:
        store.add_identity(slug, slug.title())
    paired = store.pair(store.new_pairing_code(slug), {"id": device, "name": name})
    return store.authenticate(paired.token)


def placed(lines, start=0):
    """Lines with the offsets they would have in a file, as an ingest payload wants them."""
    found = []
    for text in lines:
        found.append({"offset": start, "text": text})
        start += len(text.encode("utf-8", "surrogatepass")) + 1
    return found


def send(who, lines, path="main.jsonl", epoch=0, session=SESSION, **labels):
    """Upload lines (or ones already ``placed``) as one request."""
    if isinstance(lines[0], str):
        lines = placed(lines)
    return store.ingest(
        who,
        {
            "session": {"id": session, "cwd": "/work/app", "project": "-work-app", **labels},
            "file": {"path": path, "epoch": epoch},
            "lines": lines,
        },
    )
