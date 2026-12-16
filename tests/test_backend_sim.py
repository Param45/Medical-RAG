from pathlib import Path

import pytest

from scripts.backend_sim import DEMO, LEAK, summary_shape
from scripts.mock_backend import parse_ranges

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("label", list(DEMO))
def test_demo_documents_cover_every_page_once(label):
    _, pdf, ranges = DEMO[label]
    pages = [p for first, last in parse_ranges(ranges) for p in range(first, last + 1)]
    assert pages == list(range(1, len(pages) + 1))  # contiguous, in order, no overlap
    if (ROOT / pdf).exists():
        import fitz
        with fitz.open(str(ROOT / pdf)) as doc:
            assert len(doc) == len(pages)


def test_summary_shape_is_the_contracts():
    line = {"text": "Invasive ductal carcinoma.", "date": "2014-01-14"}
    good = {"sections": {"diagnosis": [line], "treatments": [], "timeline": [line]}, "gaps": []}
    assert summary_shape(good)
    assert not summary_shape({**good, "sections": {"diagnosis": [line]}})
    assert not summary_shape({**good, "sections": {**good["sections"], "timeline": [{**line, "evidence_id": "x"}]}})


def test_leak_pattern_finds_evidence_ids_and_labels_only():
    assert LEAK.search("Grade 3 [00000000-0000-4000-8000-00000000000b__report_0019__page_19__chunk_0].")
    assert LEAK.search("Grade 3 [E2].")
    assert not LEAK.search("Grade 3 [low]. Ki67 12-15%.")
