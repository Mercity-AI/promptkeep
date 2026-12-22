"""Keeping a hub's data safe: a backup that is whole, and a check that says so.

Not part of ``store``: nothing here is needed to serve a request.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
from collections.abc import Iterator
from pathlib import Path

from . import store
from .models import Attachment, Blob, Record, hub_proxy

_CHUNK = 1 << 20


def backup(destination: Path) -> int:
    """Copy the open hub to a directory while it runs; returns how many blobs were new there.

    Database and blobs belong together: a row whose blob was deleted before it
    could be copied would be a hole. So the copy of the database is made under
    the write lock, which deletions need too. The bulk of the blobs is copied
    before that, and what a former backup left at the destination is not copied
    again, so uploads wait for the database copy and little else.
    """
    folder = Path(destination)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (folder / "hub.db").exists() and os.path.samefile(folder / "hub.db", store.data_file()):
        raise store.HubError("bad_destination", "that is the hub's own directory")
    copied = _copy_blobs(folder)

    # Beside the last good copy first; only a finished one takes its place.
    unfinished = folder / "hub.db.new"
    unfinished.unlink(missing_ok=True)
    with store.exclusive():
        source, target = sqlite3.connect(store.data_file()), sqlite3.connect(unfinished)
        try:
            source.backup(target)
        finally:
            source.close()
            target.close()
        copied += _copy_blobs(folder)
    unfinished.chmod(0o600)

    # The old copy's journal, if somebody opened it, must not be applied to the new one.
    for leftover in ("hub.db-wal", "hub.db-shm"):
        (folder / leftover).unlink(missing_ok=True)
    os.replace(unfinished, folder / "hub.db")
    return copied


def _copy_blobs(folder: Path) -> int:
    """Copy the blobs the destination lacks, each complete before it gets its name."""
    copied = 0
    for sha, size in Blob.select(Blob.sha256, Blob.size).tuples().iterator():
        target = folder / "blobs" / sha[:2] / sha
        if target.exists() and target.stat().st_size == size:
            continue
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)

        # Deleted since we read its row, which is only possible outside the lock.
        partial = target.with_name(f"{sha}.new")
        try:
            shutil.copyfile(store.blob_path(sha), partial)
        except FileNotFoundError:
            continue
        os.replace(partial, target)
        copied += 1
    return copied


def verify() -> Iterator[str]:
    """Everything wrong with the open hub's data, one sentence each; nothing if it is whole."""
    # The database's own structure. A healthy one answers with a single "ok".
    for (said,) in hub_proxy.execute_sql("PRAGMA integrity_check").fetchall():
        if said != "ok":
            yield f"database: {said}"

    # Every blob: there, and still the bytes its name promises.
    known = set()
    for sha in [row[0] for row in Blob.select(Blob.sha256).tuples()]:
        known.add(sha)
        digest = hashlib.sha256()
        try:
            with open(store.blob_path(sha), "rb") as file:
                while chunk := file.read(_CHUNK):
                    digest.update(chunk)
        except FileNotFoundError:
            yield f"blob {sha}: the file is missing"
            continue
        if digest.hexdigest() != sha:
            yield f"blob {sha}: the file is damaged"

    # And every blob something refers to is one we know.
    stored = Attachment.select(Attachment.sha256).where(Attachment.status == "stored").distinct()
    wanted = {row[0] for row in stored.tuples()}
    lifting = Record.select(Record.blobs).where(Record.blobs.is_null(False)).tuples()
    for (blobs,) in lifting.iterator():
        wanted.update(json.loads(blobs))
    for sha in sorted(wanted - known):
        yield f"blob {sha}: referred to, but not stored"
