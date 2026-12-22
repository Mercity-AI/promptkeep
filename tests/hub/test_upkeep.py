"""Backups that are whole, checks that notice, and reads that see one moment."""

import threading
import time

import pytest
from test_store import PNG, SESSION, batch, enroll, image_line, session_of, stored

from promptkeep.hub import reader, store, upkeep


@pytest.fixture
def hub(tmp_path):
    """An open hub with two people in it."""
    store.open_hub(tmp_path / "hub")
    store.add_identity("ann")
    store.add_identity("bob")
    yield tmp_path / "hub"
    store.close_hub()


def test_a_backup_is_a_hub(hub, tmp_path):
    """Restoring is opening the copy; a second backup only adds what is new."""
    ann = enroll("ann")
    store.ingest(ann, batch(image_line(PNG)))
    copy = tmp_path / "copy"
    assert upkeep.backup(copy) == 1
    assert upkeep.backup(copy) == 0

    # What came after the backup is not in it.
    store.ingest(ann, batch("{}", session="11111111-2222-4333-8444-000000000001"))
    store.open_hub(copy)
    assert stored("ann") == [image_line(PNG)]
    assert len(reader.sessions(None)["items"]) == 1
    assert list(upkeep.verify()) == []

    # Over a copy that has been opened, and so may have a journal of its own.
    store.open_hub(hub)
    upkeep.backup(copy)
    store.open_hub(copy)
    assert len(reader.sessions(None)["items"]) == 2


def test_a_backup_does_not_go_over_the_hub_itself(hub):
    """The one mistake that would lose everything."""
    with pytest.raises(store.HubError):
        upkeep.backup(hub)


def test_a_backup_while_sessions_come_and_go(hub, tmp_path):
    """Every row's blob is in the copy, though both are being deleted meanwhile."""
    ann = enroll("ann")
    stop, rounds = threading.Event(), []

    def churn():
        """Upload an image of its own per round, and delete the session again."""
        with store.connection():
            while not stop.is_set():
                number = len(rounds)
                session = f"11111111-2222-4333-8444-{number:012}"
                store.ingest(
                    ann, batch(image_line(PNG + number.to_bytes(4, "big")), session=session)
                )
                if number % 2:
                    store.delete_session(session_of("ann", session).key)
                rounds.append(session)

    worker = threading.Thread(target=churn)
    worker.start()
    try:
        for number in range(12):
            # Not before something new has come and gone, however busy the machine is.
            seen, deadline = len(rounds), time.monotonic() + 10
            while len(rounds) < seen + 4 and time.monotonic() < deadline:
                time.sleep(0.001)
            upkeep.backup(tmp_path / str(number))
    finally:
        stop.set()
        worker.join()

    for number in range(12):
        store.open_hub(tmp_path / str(number))
        assert list(upkeep.verify()) == []
        assert reader.sessions(None)["items"]


def test_verify_names_what_is_wrong(hub):
    """A lost file and a damaged one are different sentences."""
    ann = enroll("ann")
    store.ingest(ann, batch(image_line(PNG)))
    (path,) = [path for path in (hub / "blobs").rglob("*") if path.is_file()]
    path.write_bytes(b"rot")
    assert [problem.split(": ")[1] for problem in upkeep.verify()] == ["the file is damaged"]
    path.unlink()
    assert [problem.split(": ")[1] for problem in upkeep.verify()] == ["the file is missing"]


def test_a_read_does_not_follow_a_session_to_its_next_owner(hub):
    """Moved and continued half way through an export: the export shows neither."""
    ann = enroll("ann")
    store.ingest(ann, batch("1"))
    key = session_of("ann").key
    with store.snapshot():
        lines = reader.raw_lines("ann", key)

        def move_on():
            """What an admin and the laptop do meanwhile, on another connection."""
            with store.connection():
                store.move_session(key, "bob")
                payload = batch("1", "2")
                store.ingest(ann, payload)

        worker = threading.Thread(target=move_on)
        worker.start()
        worker.join()
        assert list(lines) == ["1"]
    assert reader.raw_lines("ann", key) is None
    assert list(reader.raw_lines("bob", key)) == ["1", "2"]
    assert SESSION == reader.session("bob", key)["session_id"]


def test_a_raw_export_can_include_what_a_rewrite_dropped(hub):
    """The usual export is the file as it is now; nothing stored is out of reach, though."""
    ann = enroll("ann")
    store.ingest(ann, batch("one", "two"))
    store.ingest(ann, batch("a summary", epoch=1))
    key = session_of("ann").key
    assert list(reader.raw_lines("ann", key)) == ["a summary"]
    assert list(reader.raw_lines("ann", key, every=True)) == ["one", "two", "a summary"]
