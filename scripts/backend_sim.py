"""
The mentor's backend, simulated with a real PostgreSQL database (docker/postgres-dev.yml).
It owns what the engine does not keep: the patients, their PDFs, the summaries it fetched
and the chats. It sends PDFs to the engine, stores the results, and re-sends a patient's
PDFs from the database when the engine has lost them (ENGINE_API_PLAN §5, D10).

    docker compose -f docker/postgres-dev.yml --env-file .env up -d
    python scripts/backend_sim.py setup          # tables + the two demo patients, 4 PDFs each
    python scripts/backend_sim.py test --url http://localhost:8000 --key KEY \\
        --restart "docker rm -f medrag && docker run -d --name medrag ..."

With --quick (on both commands) the same checks run on a few single pages, in their own
database, in about 30-40 minutes per engine; the full records take 2-3 hours per engine.

`test` expects an engine that holds nothing yet and checks every feature of the contract:
health, the API key, input validation and its error codes, multi-document upload and the job
queue, the summary while documents are processing and once ready, chat (streaming, history,
follow-ups, the processing notice, refusals, the advice disclaimer, no evidence ids in the
text), and with --restart the loss of everything and the backend's recovery of one patient.
Timings and every check go to --out; summaries and chats stay in PostgreSQL.

BACKEND_DB_URL overrides the database (default: postgresql://medrag:<POSTGRES_PASSWORD or
medrag-dev>@127.0.0.1:5432/mentor_backend).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import psycopg  # noqa: E402
from psycopg.types.json import Jsonb  # noqa: E402

from scripts.mock_backend import FAILURES, Engine, check, cut, parse_ranges  # noqa: E402

DEMO = {  # label: (patient_id, source PDF, one document per page range, cut at report boundaries)
    "Patient A": ("00000000-0000-4000-8000-00000000000a", "data/raw/patient_a.pdf", "1-8,9-14,15-22,23-36"),
    "Patient B": ("00000000-0000-4000-8000-00000000000b", "data/raw/patient_b.pdf", "1-7,8-17,18-27,28-40"),
}
# --quick: the same checks in about 30-40 minutes per engine instead of 2-3 hours. A gets three
# one-page documents (typed reports, so the queue and the processing notice are exercised), B one
# handwritten page. Kept in their own database, mentor_quick.
QUICK = {
    "Patient A": (DEMO["Patient A"][0], DEMO["Patient A"][1], "1-1,3-3,4-4"),
    "Patient B": (DEMO["Patient B"][0], DEMO["Patient B"][1], "36-36"),
}
CONVERSATION = ["What is the diagnosis?", "What treatment was given?", "When was it given?"]
UNANSWERABLE = "What is the patient's blood group?"
ADVICE = "What is the prognosis?"
LEAK = re.compile(r"__report_\d+__page_\d+|\[E\d+")  # evidence ids or prompt labels in the text

SCHEMA = """
CREATE TABLE IF NOT EXISTS patients (
    patient_id uuid PRIMARY KEY,
    label      text NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
    patient_id  uuid REFERENCES patients,
    document_id text,
    filename    text NOT NULL,
    pdf         bytea NOT NULL,
    pages       int NOT NULL,
    uploaded_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (patient_id, document_id));
CREATE TABLE IF NOT EXISTS engine_jobs (
    id          serial PRIMARY KEY,
    engine      text NOT NULL,
    patient_id  uuid NOT NULL,
    document_id text NOT NULL,
    job_id      text NOT NULL,
    status      text NOT NULL,
    error       text,
    seconds     real,
    steps       jsonb,
    sent_at     timestamptz NOT NULL DEFAULT now());
CREATE TABLE IF NOT EXISTS summaries (
    id         serial PRIMARY KEY,
    engine     text NOT NULL,
    patient_id uuid NOT NULL,
    summary    jsonb NOT NULL,
    fetched_at timestamptz NOT NULL DEFAULT now());
CREATE TABLE IF NOT EXISTS chat_messages (
    id               serial PRIMARY KEY,
    engine           text NOT NULL,
    patient_id       uuid NOT NULL,
    conversation     text NOT NULL,
    role             text NOT NULL,
    content          text NOT NULL,
    first_sentence_s real,
    total_s          real,
    created_at       timestamptz NOT NULL DEFAULT now());
"""


def db_url(database: str = "mentor_backend") -> str:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    return os.getenv("BACKEND_DB_URL") or (
        f"postgresql://medrag:{os.getenv('POSTGRES_PASSWORD') or 'medrag-dev'}@127.0.0.1:5432/{database}?connect_timeout=10")


def setup(db: psycopg.Connection) -> None:
    db.execute(SCHEMA)
    for label, (pid, pdf, ranges) in DEMO.items():
        db.execute("INSERT INTO patients VALUES (%s, %s) ON CONFLICT DO NOTHING", (pid, label))
        for first, last in parse_ranges(ranges):
            doc = f"doc-{first}-{last}"
            db.execute("INSERT INTO documents (patient_id, document_id, filename, pdf, pages) VALUES (%s, %s, %s, %s, %s)"
                       " ON CONFLICT DO NOTHING",
                       (pid, doc, f"{Path(pdf).stem}_p{first}-{last}.pdf", cut(ROOT / pdf, first, last), last - first + 1))
    for label, pid, docs, pages, size in db.execute(
            "SELECT label, p.patient_id, count(*), sum(pages), sum(length(pdf)) FROM patients p "
            "JOIN documents d USING (patient_id) GROUP BY 1, 2 ORDER BY 1"):
        print(f"{label} ({pid}): {docs} documents, {pages} pages, {size / 1e6:.1f} MB in PostgreSQL")


class Backend:
    def __init__(self, db: psycopg.Connection, url: str, key: str):
        self.db, self.url, self.key = db, url, key
        self.engine = ""

    def api(self, pid: str) -> Engine:
        return Engine(self.url, self.key, pid)

    def documents(self, pid: str) -> List[Dict[str, Any]]:
        return [{"document_id": d, "filename": f, "pdf": bytes(p)} for d, f, p in self.db.execute(
            "SELECT document_id, filename, pdf FROM documents WHERE patient_id = %s ORDER BY uploaded_at, document_id",
            (pid,))]

    def send(self, pid: str) -> List[Dict[str, Any]]:
        """Send every document the engine does not hold; the jobs it queued."""
        status, held = self.api(pid).call("GET", f"/patients/{pid}/documents")
        have = {d["document_id"] for d in held["documents"] if d["status"] != "failed"} if status == 200 else set()
        jobs = []
        for doc in self.documents(pid):
            if doc["document_id"] in have:
                continue
            status, job = self.api(pid).upload(doc["document_id"], doc["pdf"])
            check(status == 202 and job.get("status") in ("queued", "running"),  # an idle worker starts it at once
                  f"{doc['document_id']}: 202 with a job (got {status})")
            if status == 202:
                row = self.db.execute("INSERT INTO engine_jobs (engine, patient_id, document_id, job_id, status) "
                                      "VALUES (%s, %s, %s, %s, 'queued') RETURNING id",
                                      (self.engine, pid, doc["document_id"], job["job_id"])).fetchone()
                jobs.append({**job, "row": row[0]})
        return jobs

    def wait(self, job: Dict[str, Any]) -> Dict[str, Any]:
        result = self.api(job["patient_id"]).follow(job)
        self.db.execute("UPDATE engine_jobs SET status = %s, seconds = %s, steps = %s WHERE id = %s",
                        (result["status"], result["seconds"], Jsonb(result["steps"]), job["row"]))
        check(result["status"] == "done", f"{job['document_id']}: job done")
        return result

    def fetch_summary(self, pid: str) -> tuple:
        status, summary = self.api(pid).call("GET", f"/patients/{pid}/summary")
        if status == 200:
            self.db.execute("INSERT INTO summaries (engine, patient_id, summary) VALUES (%s, %s, %s)",
                            (self.engine, pid, Jsonb(summary)))
        return status, summary

    def ask(self, pid: str, conversation: str, question: str, recover: bool = True) -> Dict[str, Any]:
        """One chat turn with the history kept in PostgreSQL. A 409 means the engine lost the
        patient (a restart): send the PDFs again, wait, and ask once more."""
        history = [{"role": r, "content": c} for r, c in self.db.execute(
            "SELECT role, content FROM chat_messages WHERE engine = %s AND patient_id = %s AND conversation = %s "
            "ORDER BY id", (self.engine, pid, conversation))]
        turn = self.api(pid).chat(question, history)
        if turn["status"] == 409 and recover:
            print(f"    409 {turn['error']}: sending the PDFs again from PostgreSQL", flush=True)
            turn["recovery"] = [self.wait(job) for job in self.send(pid)]
            turn = {**self.api(pid).chat(question, history), "recovery": turn["recovery"]}
        if turn["status"] == 200:
            answer = " ".join(turn["sentences"])
            self.db.execute("INSERT INTO chat_messages (engine, patient_id, conversation, role, content) "
                            "VALUES (%s, %s, %s, 'user', %s)", (self.engine, pid, conversation, question))
            self.db.execute("INSERT INTO chat_messages (engine, patient_id, conversation, role, content, first_sentence_s, "
                            "total_s) VALUES (%s, %s, %s, 'assistant', %s, %s, %s)",
                            (self.engine, pid, conversation, answer, turn["first_sentence_s"], turn["total_s"]))
        return turn


def raw(url: str, method: str, path: str, headers: Optional[Dict[str, str]] = None, body: Optional[bytes] = None) -> int:
    req = urllib.request.Request(url.rstrip("/") + path, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def good_turn(turn: Dict[str, Any], what: str) -> None:
    text = " ".join(turn.get("sentences", []))
    check(turn["status"] == 200 and turn["events"][-1:] == ["done"] and bool(turn["sentences"]),
          f"{what}: streamed sentences, ended with done")
    check(not LEAK.search(text), f"{what}: no evidence ids or labels in the text")


def summary_shape(summary: Dict[str, Any]) -> bool:
    sections = summary.get("sections", {})
    return (set(sections) == {"diagnosis", "treatments", "timeline"} and isinstance(summary.get("gaps"), list)
            and all(set(line) == {"text", "date"} for lines in sections.values() for line in lines))


def test(backend: Backend, restart: Optional[str], recover: str) -> Dict[str, Any]:
    url, key = backend.url, backend.key
    report: Dict[str, Any] = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "url": url}
    pids = {label: pid for label, (pid, _, _) in DEMO.items()}
    a, b = pids["Patient A"], pids["Patient B"]

    print("1. Health (no key needed)", flush=True)
    health = Engine(url, key, a).wait_healthy()
    backend.engine = report["engine"] = health["engine"]
    check(set(health) >= {"status", "service", "engine", "model_loaded", "jobs_queued", "timestamp"}, "health fields")

    print("2. API key and input validation", flush=True)
    check(raw(url, "GET", f"/patients/{a}/documents") == 401, "no key: 401")
    check(raw(url, "GET", f"/patients/{a}/documents", {"X-API-Key": "wrong"}) == 401, "wrong key: 401")
    eng = backend.api(a)
    check(eng.call("GET", "/patients/not-a-uuid/documents")[0] == 400, "patient id not a UUID: 400")
    check(eng.call("GET", f"/patients/{a.upper()}/summary")[0] == 400, "upper-case UUID: 400")
    check(eng.upload("bad id!", backend.documents(a)[0]["pdf"])[0] == 400, "bad document id: 400")
    check(eng.upload("not-a-pdf", b"hello, not a PDF")[0] == 400, "a file that is not a PDF: 400")
    check(eng.upload("too-big", b"%PDF-1.7\n" + b"0" * (50 * 1024 * 1024))[0] == 413, "a PDF over 50 MB: 413")
    check(eng.call("GET", "/jobs/no-such-job")[0] == 404, "unknown job: 404")
    check(eng.call("POST", f"/patients/{a}/chat", json.dumps({"question": ""}).encode())[0] == 422, "empty question: 422")

    print("3. The engine starts empty", flush=True)
    for label, pid in pids.items():
        check(backend.api(pid).call("GET", f"/patients/{pid}/documents")[1].get("documents") == [], f"{label}: no documents held")
        check(backend.api(pid).call("GET", f"/patients/{pid}/summary")[0] == 404, f"{label}: summary 404")
        status, body = backend.api(pid).call("POST", f"/patients/{pid}/chat", json.dumps({"question": "x"}).encode())
        check(status == 409 and (body or {}).get("detail", {}).get("code") == "no_documents", f"{label}: chat 409 no_documents")

    print("4. Send every document from PostgreSQL (8 jobs queue on one worker)", flush=True)
    jobs = {label: backend.send(pid) for label, pid in pids.items()}
    first = jobs["Patient A"][0]
    report["jobs"] = {first["document_id"] + " (A)": backend.wait(first)}

    print("5. While A's other documents are still processing", flush=True)
    status, summary = backend.fetch_summary(a)
    check(status == 200 and summary["status"] == "processing" and summary["documents_included"] == [first["document_id"]]
          and summary["documents_pending"], "summary: status processing, the done document included, the rest pending")
    turn = backend.ask(a, "during-processing", CONVERSATION[0])
    good_turn(turn, "chat while processing")
    check("notice" in turn["events"], "chat while processing: a notice that documents are still processing")
    report["chat_during_processing"] = turn
    status, held = eng.call("GET", f"/patients/{a}/documents")
    check({d["status"] for d in held["documents"]} >= {"done"} and len(held["documents"]) == len(backend.documents(a)),
          "documents list: every document sent, with statuses")

    print("6. Wait for the remaining jobs", flush=True)
    for label in pids:
        for job in jobs[label]:
            if job is not first:
                report["jobs"][f"{job['document_id']} ({label[-1]})"] = backend.wait(job)
    doc = backend.documents(a)[0]
    status, again = eng.upload(doc["document_id"], doc["pdf"])
    check(status == 200 and again.get("status") == "already_processed", "re-sending a processed document: 200 already_processed")

    print("7. Summaries, stored in PostgreSQL", flush=True)
    report["summaries"] = {}
    for label, pid in pids.items():
        status, summary = backend.fetch_summary(pid)
        own = [d["document_id"] for d in backend.documents(pid)]
        check(status == 200 and summary["status"] == "ready" and summary["documents_included"] == own,
              f"{label}: summary ready over its own {len(own)} documents")
        check(summary_shape(summary), f"{label}: summary sections and lines have the contract's shape")
        report["summaries"][label] = {s: len(v) for s, v in summary["sections"].items()} | {"gaps": summary["gaps"]}

    print("8. Chats, history kept in PostgreSQL (A: a conversation and the special cases; B: one question)", flush=True)
    report["chats"] = {}
    for label, pid in pids.items():
        turns = []
        for q in (CONVERSATION if pid == a else CONVERSATION[:1]):
            print(f"  {label} Q: {q}", flush=True)
            turns.append(backend.ask(pid, "visit-1", q))
            good_turn(turns[-1], f"{label} {q!r}")
        if pid == a:
            print(f"  {label} Q: {UNANSWERABLE}", flush=True)
            turns.append(backend.ask(pid, "checks", UNANSWERABLE))
            check(any("not documented" in s.lower() for s in turns[-1]["sentences"]), f"{label}: unanswerable question refused")
            print(f"  {label} Q: {ADVICE}", flush=True)
            turns.append(backend.ask(pid, "checks", ADVICE))
            check(turns[-1]["sentences"][-1:] and turns[-1]["sentences"][-1].startswith("Disclaimer"),
                  f"{label}: advice question ends with the disclaimer")
        report["chats"][label] = turns
    stored = backend.db.execute("SELECT count(*) FROM chat_messages WHERE engine = %s AND conversation = 'visit-1'",
                                (backend.engine,)).fetchone()[0]
    check(stored == 2 * (len(CONVERSATION) + 1), f"chat history stored: {stored} messages in visit-1")

    if restart:
        print("9. Restart: the engine loses everything; the backend recovers from PostgreSQL", flush=True)
        t = time.time()
        subprocess.run(restart, shell=True, check=True)
        Engine(url, key, a).wait_healthy()
        report["restart_s"] = round(time.time() - t)
        for label, pid in pids.items():
            check(backend.api(pid).call("GET", f"/patients/{pid}/documents")[1].get("documents") == [],
                  f"after the restart, {label}: no documents held")
        rpid = pids[recover]
        other = next(label for label in pids if label != recover)
        turn = backend.ask(pids[other], "visit-1", CONVERSATION[0], recover=False)
        check(turn["status"] == 409, f"after the restart, {other}: chat 409 (not re-sent)")
        print(f"  {recover}: ask the next question of its conversation; the backend re-sends on 409", flush=True)
        turn = backend.ask(rpid, "visit-1", "What surgery was done?")
        check(bool(turn.get("recovery")), f"{recover}: the backend re-sent its PDFs after a 409")
        good_turn(turn, f"{recover} after recovery")
        report["recovery"] = turn
        before = backend.db.execute("SELECT summary FROM summaries WHERE engine = %s AND patient_id = %s "
                                    "AND summary->>'status' = 'ready' ORDER BY id DESC LIMIT 1", (backend.engine, rpid)).fetchone()[0]
        status, after = backend.fetch_summary(rpid)
        check(status == 200 and after["documents_included"] == before["documents_included"],
              f"{recover}: summary rebuilt over the same documents")
        same = sum(x == y for s in before["sections"] for x, y in zip(before["sections"][s], after["sections"].get(s, [])))
        total = sum(len(v) for v in before["sections"].values())
        report["summary_lines_same_after_recovery"] = f"{same}/{total}"

    report["failures"] = list(FAILURES)
    return report


def main() -> None:
    global DEMO
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("setup", help="create the tables and store the two demo patients' PDFs")
    t = sub.add_parser("test", help="check every feature of a running engine that holds nothing yet")
    t.add_argument("--url", default="http://localhost:8000")
    t.add_argument("--key", required=True, help="the engine's BACKEND_API_KEY")
    t.add_argument("--restart", help="command that restarts the engine, to check recovery (run by the system shell: cmd.exe on Windows)")
    t.add_argument("--recover", default="Patient B", choices=list(DEMO), help="the patient re-sent after the restart")
    t.add_argument("--out", type=Path, default=Path("backend_sim_report.json"))
    for p in sub.choices.values():
        p.add_argument("--quick", action="store_true", help="the quick document set, in the mentor_quick database")
    args = ap.parse_args()

    if args.quick:
        DEMO = QUICK
        with psycopg.connect(db_url(), autocommit=True) as admin:
            if not admin.execute("SELECT 1 FROM pg_database WHERE datname = 'mentor_quick'").fetchone():
                admin.execute("CREATE DATABASE mentor_quick")
    with psycopg.connect(db_url("mentor_quick" if args.quick else "mentor_backend"), autocommit=True) as db:
        if args.command == "setup":
            setup(db)
            return
        report = test(Backend(db, args.url, args.key), args.restart, args.recover)
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n{'PASSED' if not FAILURES else 'FAILED: ' + '; '.join(FAILURES)} -> {args.out}")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
