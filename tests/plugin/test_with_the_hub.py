"""The real plugin against the real hub, over HTTP: what the two suites each assume of the other.

Everything else here talks to a stub of the hub, and the hub's own tests to a
made-up client. A misunderstanding shared by a test and its stub shows only here.
"""

from __future__ import annotations

import base64
import os
import random
import sys
import threading

import pytest
import uvicorn

from promptkeep.hub import reader, store, upkeep
from promptkeep.hub.app import create_app

from .conftest import Laptop, wait_for


class RealHub:
    """A hub served by uvicorn on a free port, with the bit of StubHub that Laptop needs."""

    def __init__(self, data):
        """Open the hub and wait until it listens."""
        store.open_hub(data)
        config = uvicorn.Config(create_app(), host="127.0.0.1", port=0, log_level="error")
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        wait_for(lambda: self.server.started)
        port = self.server.servers[0].sockets[0].getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"

    def code(self, identity: str) -> str:
        """A pairing code, for an identity made on the spot."""
        store.add_identity(identity)
        return store.new_pairing_code(identity)

    def stop(self) -> None:
        """Stop serving and close the database."""
        self.server.should_exit = True
        self.thread.join(10)
        store.close_hub()


@pytest.fixture
def real(tmp_path):
    """A laptop paired with a real hub as two people, who are asked who they are."""
    hub = RealHub(tmp_path / "hub")
    laptop = Laptop(tmp_path / "laptop", hub, os.path.realpath(sys.executable))
    laptop.pair("ann")
    laptop.pair("ben")
    yield laptop
    laptop.idle()
    hub.stop()


def test_a_shared_laptop_end_to_end(real, tmp_path):
    """Text, a helper, a pasted image, a tool result; asked, answered, handed over, backed up."""
    image = b"\x89PNG\r\n\x1a\n" + random.Random(1).randbytes(5000)
    payload = base64.b64encode(image).decode()
    block = {"type": "base64", "media_type": "image/png", "data": payload}

    # Ann's session: nothing leaves until they say who they are.
    first = real.session()
    first.start()
    message = {"role": "user", "content": [{"type": "text", "text": "what is this?"}]}
    message["content"].append({"type": "image", "source": block})
    first.write(message, uuid="u-1", toolUseResult={"file": {"base64": payload}})
    first.hook("UserPromptSubmit", prompt="what is this?")
    first.write({"role": "user", "content": "look around"}, to="subagents/agent-1.jsonl")
    (first.folder / "tool-results").mkdir()
    (first.folder / "tool-results" / "a.txt").write_text("a long result")
    real.cli("sync")
    assert reader.sessions(None)["items"] == []
    first.use("ann")

    # Then Ben's, after /clear.
    first.use("ben")
    second = real.session()
    second.start("clear")
    second.write({"role": "user", "content": "make a game"}, uuid="u-2")
    second.hook("UserPromptSubmit", prompt="make a game")
    real.idle()
    real.cli("sync")

    # Each identity sees its own work, down to the bytes.
    (anns,), (bens,) = (reader.sessions(who)["items"] for who in ("ann", "ben"))
    assert (anns["session_id"], bens["session_id"]) == (first.id, second.id)
    assert [row["text"] for row in reader.prompts("ann")["items"]] == ["what is this?"]
    assert [row["text"] for row in reader.prompts("ben")["items"]] == ["make a game"]
    assert reader.session("ben", anns["key"]) is None
    for path, local in (
        ("main.jsonl", first.path),
        ("subagents/agent-1.jsonl", first.folder / "subagents" / "agent-1.jsonl"),
    ):
        lines = reader.raw_lines("ann", anns["key"], path)
        assert "".join(f"{line}\n" for line in lines) == local.read_text()
    held = reader.session("ann", anns["key"])["attachments"]
    assert sorted((row["path"], row["size"]) for row in held if row["path"]) == [
        ("tool-results/a.txt", len("a long result"))
    ]
    assert [row["size"] for row in held if not row["path"]] == [len(image)]

    # Nobody else's copy is missing anything, and neither is the backup's.
    upkeep.backup(tmp_path / "backup")
    assert list(upkeep.verify()) == []
