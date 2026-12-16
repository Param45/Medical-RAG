"""scripts/mock_backend.py (§8.2): its page-range and event-stream parsing."""

from scripts.mock_backend import parse_ranges, read_sse


def test_page_ranges_make_one_document_each():
    assert parse_ranges("33-34, 36,1-10") == [(33, 34), (36, 36), (1, 10)]


def test_events_are_read_as_they_arrive():
    stream = [b"event: sentence\n", b'data: {"text": "Ca breast."}\n', b"\n",
              b"event: done\r\n", b'data: {"seconds": 1.5}\r\n', b"\r\n"]
    assert list(read_sse(stream)) == [("sentence", {"text": "Ca breast."}), ("done", {"seconds": 1.5})]
