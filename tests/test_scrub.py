"""QUALITY_PLAN 7.2: identity fields leave the OCR text. All names here are invented."""

import json
import re
from pathlib import Path

import pytest

from pipeline.scrub import REDACTED, scrub_pages

ROOT = Path(__file__).resolve().parent.parent


def test_labelled_fields_titles_and_cross_page_names():
    pages = {
        1: "Patient Name : Rekha Verma | Age | 52\nW/O: Suresh Verma\nUHID No.: 1234567890\nMobile 98765 43210",
        2: "Pt. Name | : 52 F Rekha\nSmt. Kamla Devi accompanied\nRekha tolerated cycle 3 well",
        3: "Test Name | Result\nHb | 11.2\nc/o pain abdomen, s/o metastasis\nMR mild, Drug Name Paclitaxel",
    }
    out = scrub_pages(pages)
    text = "\n".join(out.values()).lower()
    for ident in ("rekha", "verma", "suresh", "kamla", "devi", "1234567890", "98765"):
        assert ident not in text
    assert "| age | 52" in text and ": 52 f" in text  # age and sex stay
    assert out[3] == pages[3]  # clinical shorthand and "Test/Drug Name" untouched
    assert "tolerated cycle 3 well" in out[2] and out[2].count(REDACTED) >= 3
    assert scrub_pages(out) == out  # idempotent: a redaction is not a name


def test_printout_footer_record_number_and_birth_date():
    out = scrub_pages({1: "Kumar, Asha | AIIMS\n123-45-6789 DOB:01/02/1960 | Pt Loc: OPD\nPlatelets 150-450, 12-03-2018"})[1]
    assert "6789" not in out and "1960" not in out
    assert "150-450, 12-03-2018" in out  # ranges and dates stay


def test_unlabelled_note_header_and_id_codes():
    pages = {
        1: "Kamini Rawat\nRT-DI-104455\n204455678 /61/F\n172209\nPerimenopausal woman, lump 2014",
        2: "Kamini Rawat 204455678/61/F\nHPR-1234567 IDC grade 2\nPlatelets 250000 | Tel 011-26588500",
        3: "RADIOTHERAPY\nPlan: 50 Gy in 25#",  # a title with no id line after it is not a name
    }
    out = scrub_pages(pages)
    text = "\n".join(out.values()).lower()
    for ident in ("kamini", "rawat", "104455", "204455678", "172209", "1234567", "26588500"):
        assert ident not in text
    assert "rt-di-[redacted]" in text and "hpr-[redacted] idc grade 2" in text
    assert "platelets 250000" in text and "/61/f" in text and out[3] == pages[3]


def test_hindi_labels_and_village_address():
    pages = {1: "सहमति पत्र नाम Kamini Rawat. लिंग F 55ys आयु\n·Vill. Nagla Khurd Po. Etah\nदूरभाष : 98100 12345"}
    out = scrub_pages(pages)[1].lower()
    for ident in ("kamini", "rawat", "nagla", "khurd", "98100"):
        assert ident not in out
    assert "लिंग f 55ys" in out


def test_name_on_the_line_after_its_label():
    pages = {1: "नाम\nKamini Rawat.\n\nलिंग\nF\n55ys", 2: "Patient Name\nCategory | : DELHI"}
    out = scrub_pages(pages)
    assert "Kamini" not in out[1] and "Rawat" not in out[1] and "लिंग" in out[1]
    assert out[2] == pages[2]  # the next line is not followed by age/sex: left alone


def test_blank_name_fields_change_nothing():
    pages = {1: "Patient Name |  | Age | 55 | Sex F\nHb : 11 gms/dl"}
    assert scrub_pages(pages) == pages


@pytest.mark.parametrize("pid", ["patient_a", "patient_b"])
def test_no_labelled_identifier_survives_in_evidence(pid):
    """Scrubbing the stored evidence again finds nothing: every value the rules see is gone."""
    path = ROOT / "data" / "evidence" / f"{pid}.json"
    if not path.exists():
        pytest.skip("no local evidence")
    records = json.loads(path.read_text(encoding="utf-8"))
    pages = {i: r.get("raw_text", "") for i, r in enumerate(records)}
    leaks = [i for i, t in scrub_pages(pages).items() if t != pages[i]]
    assert not leaks, f"{len(leaks)} evidence records still carry identity fields"
    assert not any(re.search(r"(?<!\d)[6-9]\d{9}(?!\d)", t) for t in pages.values())
