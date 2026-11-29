"""
Unit tests for User Medical Report Upload & Ephemeral Session Sandbox.
Replaces legacy admin rebuild tests.
"""

from unittest.mock import MagicMock, patch
import re

import pytest

from frontend.app import render_user_report_tab
import graph_backend.build as graph_build
from graph_backend.build import TEMP_NEO4J_CONFIG, get_driver_for_patient, get_temp_driver
from pageindex_backend.build import build_structured_facts
from core.patients import PATIENTS, is_temp_patient, register_patient, unregister_patient
from services.temp_session import (
    cleanup_temp_patient,
    get_temp_patient_paths,
    ingest_user_report,
    is_valid_temp_patient_id,
    new_temp_patient_id,
    purge_all_temporary_data,
)

FAKE_TEMP_CONFIG = {"uri": "neo4j+s://temp.example", "username": "temp_user", "password": "temp_pw", "database": None}


def test_is_temp_patient_and_registration():
    """Verify temporary patient registration and detection."""
    test_pid = "temp_test_patient"
    assert not is_temp_patient("patient_a")
    assert not is_temp_patient("patient_b")
    assert is_temp_patient(test_pid)

    register_patient(test_pid, "Test Temporary Patient", is_temp=True)
    assert is_temp_patient(test_pid)
    assert PATIENTS[test_pid] == "Test Temporary Patient"

    unregister_patient(test_pid)
    assert test_pid not in PATIENTS


def test_each_upload_gets_its_own_valid_temp_id():
    ids = {new_temp_patient_id() for _ in range(50)}
    assert len(ids) == 50
    assert all(is_valid_temp_patient_id(pid) and is_temp_patient(pid) for pid in ids)


@pytest.mark.parametrize("bad_id", ["temp_user_report", "patient_a", "../../etc/passwd", "temp_../../x", "", None])
def test_temp_paths_refuse_ids_not_made_by_new_temp_patient_id(bad_id):
    with pytest.raises(ValueError):
        get_temp_patient_paths(bad_id)


@patch("graph_backend.build.get_driver")
def test_driver_routing_for_temp_patient(mock_get_driver):
    """Verify get_driver_for_patient routes to temporary Neo4j DB for temp patients."""
    # Test regular patient uses default .env driver
    get_driver_for_patient("patient_a")
    mock_get_driver.assert_called_with()

    mock_get_driver.reset_mock()

    # Test temp patient uses temporary credentials
    with patch.dict(TEMP_NEO4J_CONFIG, FAKE_TEMP_CONFIG):
        get_driver_for_patient(new_temp_patient_id())
    mock_get_driver.assert_called_with(
        uri=FAKE_TEMP_CONFIG["uri"],
        username=FAKE_TEMP_CONFIG["username"],
        password=FAKE_TEMP_CONFIG["password"],
    )


@patch("graph_backend.build.get_driver")
def test_unconfigured_temp_db_never_falls_back_to_persistent(mock_get_driver):
    """Session cleanup wipes the temp DB, so a missing temp config must not resolve to NEO4J_URI."""
    with patch.dict(TEMP_NEO4J_CONFIG, {"uri": None, "username": None, "password": None}):
        with pytest.raises(RuntimeError, match="TEMP_NEO4J_URI"):
            get_temp_driver()
        with pytest.raises(RuntimeError):
            get_driver_for_patient(new_temp_patient_id())
    mock_get_driver.assert_not_called()


def test_no_neo4j_secret_defaults_in_source():
    source = open(graph_build.__file__, encoding="utf-8").read()
    # A default value in getenv("TEMP_NEO4J_*", "...") is how the credentials were hard-coded before
    assert not re.search(r"""getenv\(\s*["']TEMP_NEO4J_\w+["']\s*,""", source)


@pytest.mark.parametrize("engine", ["graph", "pageindex"])
@patch("services.temp_session.cleanup_temp_patient")
@patch("services.temp_session.build_pageindex_for_patient")
@patch("services.temp_session.build_graph_for_patient")
@patch("services.temp_session.run_schema_init")
@patch("services.temp_session.get_temp_driver")
@patch("services.temp_session.chunk_patient")
@patch("services.temp_session.split_patient_reports")
@patch("services.temp_session.ocr_all_pages")
@patch("services.temp_session.render_pdf_to_pages")
@patch("services.temp_session.load_evidence")
def test_ingest_user_report_pipeline(
    mock_load_ev,
    mock_render_pdf,
    mock_ocr,
    mock_split,
    mock_chunk,
    mock_get_temp_driver,
    mock_run_schema,
    mock_build_graph,
    mock_build_pi,
    mock_cleanup,
    engine,
    monkeypatch,
):
    """Verify ingest_user_report runs all shared stages, then builds only the active engine's index."""
    monkeypatch.setenv("RAG_ENGINE", engine)
    # Setup mocks
    mock_render_pdf.return_value = ["page_1.png", "page_2.png"]
    mock_ocr.return_value = [MagicMock(), MagicMock()]
    mock_report = MagicMock()
    mock_report.to_dict.return_value = {"report_id": "r1", "report_type": "LAB"}
    mock_split.return_value = [mock_report]
    mock_chunk.return_value = [MagicMock(), MagicMock(), MagicMock()]
    mock_load_ev.return_value = [MagicMock(), MagicMock()]

    mock_driver_instance = MagicMock()
    mock_get_temp_driver.return_value = mock_driver_instance
    mock_build_graph.return_value = {"triples_written": 25}
    mock_build_pi.return_value = MagicMock()

    test_pdf_content = b"%PDF-1.4 dummy pdf content"
    progress = []

    summary = ingest_user_report(
        pdf_bytes=test_pdf_content,
        original_filename="sample_cbc_report.pdf",
        progress_callback=progress.append,
    )
    test_pid = summary["patient_id"]
    try:
        assert is_valid_temp_patient_id(test_pid)
        assert summary["pages_count"] == 2
        assert summary["chunks_count"] == 3
        assert summary["engine"] == engine
        assert "sample_cbc_report" in summary["display_label"].lower() or "Sample Cbc Report" in summary["display_label"]

        if engine == "graph":
            assert summary["triples_written"] == 25
            assert summary["pageindex_ready"] is False
            mock_get_temp_driver.assert_called_once()
            mock_run_schema.assert_called_with(mock_driver_instance)
            mock_build_graph.assert_called_with(patient_id=test_pid, driver=mock_driver_instance)
            mock_driver_instance.close.assert_called_once()
            mock_build_pi.assert_not_called()
        else:
            assert summary["triples_written"] == 0
            assert summary["pageindex_ready"] is True
            mock_build_pi.assert_called_with(patient_id=test_pid)
            mock_get_temp_driver.assert_not_called()
            mock_build_graph.assert_not_called()

    finally:
        unregister_patient(test_pid)
        raw_p = get_temp_patient_paths(test_pid)["raw_pdf"]
        if raw_p.exists():
            raw_p.unlink()


@pytest.mark.parametrize("engine", ["graph", "pageindex"])
@patch("services.temp_session.delete_temp_patient_graph")
@patch("services.temp_session.wipe_temp_neo4j_database")
def test_cleanup_temp_patient(mock_wipe_all, mock_delete_graph, engine, monkeypatch):
    """Verify cleanup removes only this session: its disk paths, and its subgraph in the GraphRAG build."""
    monkeypatch.setenv("RAG_ENGINE", engine)
    mock_delete_graph.return_value = 10
    test_pid = new_temp_patient_id()
    other_pid = new_temp_patient_id()

    # Create dummy files for this session and another concurrent one
    paths = get_temp_patient_paths(test_pid)
    other_paths = get_temp_patient_paths(other_pid)
    for p in (paths["raw_pdf"], other_paths["raw_pdf"]):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("dummy")
    paths["reports_json"].parent.mkdir(parents=True, exist_ok=True)
    paths["reports_json"].write_text("[]")
    register_patient(test_pid, "Cleanup Test", is_temp=True)
    register_patient(other_pid, "Other Session", is_temp=True)

    try:
        result = cleanup_temp_patient(test_pid)

        assert result["patient_id"] == test_pid
        assert not paths["raw_pdf"].exists()
        assert not paths["reports_json"].exists()
        assert test_pid not in PATIENTS
        # The other session is untouched
        assert other_paths["raw_pdf"].exists()
        assert other_pid in PATIENTS
        mock_wipe_all.assert_not_called()
        if engine == "graph":
            assert result["neo4j_nodes_deleted"] == 10
            mock_delete_graph.assert_called_once_with(test_pid)
        else:
            assert result["neo4j_nodes_deleted"] == 0
            mock_delete_graph.assert_not_called()
    finally:
        other_paths["raw_pdf"].unlink(missing_ok=True)
        unregister_patient(other_pid)


@patch("services.temp_session.get_temp_driver")
def test_delete_temp_patient_graph_is_scoped_to_one_patient(mock_get_temp_driver):
    from services.temp_session import delete_temp_patient_graph

    session = mock_get_temp_driver.return_value.session.return_value.__enter__.return_value
    session.run.return_value.consume.return_value.counters.nodes_deleted = 3
    pid = new_temp_patient_id()

    assert delete_temp_patient_graph(pid) == 6
    first_query, kwargs = session.run.call_args_list[0].args[0], session.run.call_args_list[0].kwargs
    assert "MATCH (p:Patient {patient_id: $pid})" in first_query
    assert kwargs == {"pid": pid}
    # Shared vocabulary nodes are never deleted through a report
    assert "owned:Diagnosis" in first_query and "owned:LabTest" in first_query
    assert "MATCH (n) DETACH DELETE n" not in first_query
    mock_get_temp_driver.return_value.close.assert_called_once()


@patch("services.temp_session.wipe_temp_neo4j_database")
def test_purge_skips_neo4j_in_pageindex_build(mock_wipe_neo4j, monkeypatch):
    monkeypatch.setenv("RAG_ENGINE", "pageindex")
    purge_all_temporary_data()
    mock_wipe_neo4j.assert_not_called()


@patch("graph_backend.build.get_driver_for_patient")
def test_pageindex_build_never_reads_neo4j(mock_driver_for_patient, monkeypatch):
    """The temp Neo4j database may hold another deployment's session; PageIndex must not read it."""
    monkeypatch.setenv("RAG_ENGINE", "pageindex")
    pid = new_temp_patient_id()
    chunks = [{"evidence_record": {"raw_text": "Chemotherapy cycle 2 of 6", "evidence_id": f"{pid}__r1__page_1__chunk_0"}}]
    facts = build_structured_facts(pid, chunks)
    mock_driver_for_patient.assert_not_called()
    assert facts["chemo_cycles"][0]["cycle_number"] == 2
