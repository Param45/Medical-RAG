"""
Play the mentor's backend against a running engine (ENGINE_API_PLAN §8.2):

    python scripts/mock_backend.py --url http://localhost:8000 --key KEY \\
        --pdf data/raw/patient_b.pdf --docs 33-34,36 \\
        --restart "docker rm -f medrag && docker run -d --name medrag ..."

1. Upload each document of a test patient (pages cut from --pdf), 2. poll each job until done,
3. fetch the summary and save it to a local JSON file (standing in for PostgreSQL), 4. run a
scripted chat with follow-ups (sending history), printing the stream as it arrives, and
5. with --restart, restart the engine and check it holds nothing (documents empty, chat 409),
re-send the PDFs and check it recovers. Times per step, time to first sentence and total
answer time go to --out. Exits 1 if any check fails.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

QUESTIONS = ["What is the diagnosis?", "What treatment was given?", "And when was it given?"]
FAILURES: List[str] = []


def parse_ranges(spec: str) -> List[Tuple[int, int]]:
    """"1-10,11,12-40" -> [(1, 10), (11, 11), (12, 40)]: one document per range."""
    out = []
    for part in spec.split(","):
        first, _, last = part.strip().partition("-")
        out.append((int(first), int(last or first)))
    return out


def read_sse(lines: Iterable[bytes]) -> Iterator[Tuple[str, Dict[str, Any]]]:
    """(event, data) pairs from a text/event-stream, as they arrive."""
    event = None
    for raw in lines:
        line = raw.decode("utf-8").rstrip("\r\n")
        if line.startswith("event: "):
            event = line[7:]
        elif line.startswith("data: ") and event:
            yield event, json.loads(line[6:])
            event = None


def check(ok: bool, what: str) -> None:
    print(f"  [{'ok' if ok else 'FAIL'}] {what}", flush=True)
    if not ok:
        FAILURES.append(what)


class Engine:
    def __init__(self, url: str, key: str, patient_id: str):
        self.url, self.key, self.pid = url.rstrip("/"), key, patient_id

    def call(self, method: str, path: str, body: Optional[bytes] = None,
             content_type: str = "application/json") -> Tuple[int, Any]:
        req = urllib.request.Request(self.url + path, data=body, method=method,
                                     headers={"X-API-Key": self.key, "Content-Type": content_type})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            body = e.read()
            try:
                return e.code, json.loads(body or b"null")
            except ValueError:  # not the engine: a proxy's error page while the container starts
                return e.code, body.decode("utf-8", "replace")

    def wait_healthy(self, timeout: float = 900) -> Dict[str, Any]:
        t = time.time()
        while time.time() - t < timeout:
            try:
                status, health = self.call("GET", "/health")
                if status == 200:
                    print(f"  engine up after {time.time() - t:.0f}s: {health}", flush=True)
                    return health
            except (urllib.error.URLError, ConnectionError, OSError):
                pass
            time.sleep(2)
        raise SystemExit(f"the engine at {self.url} did not answer /health within {timeout:.0f}s")

    def upload(self, document_id: str, pdf: bytes) -> Tuple[int, Any]:
        b = uuid.uuid4().hex
        body = (f"--{b}\r\nContent-Disposition: form-data; name=\"document_id\"\r\n\r\n{document_id}\r\n"
                f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{document_id}.pdf\"\r\n"
                "Content-Type: application/pdf\r\n\r\n").encode() + pdf + f"\r\n--{b}--\r\n".encode()
        return self.call("POST", f"/patients/{self.pid}/documents", body, f"multipart/form-data; boundary={b}")

    def follow(self, job: Dict[str, Any]) -> Dict[str, Any]:
        """Poll a job to its end; returns {status, seconds, steps: {step: seconds}}."""
        t = last_t = time.time()
        steps: Dict[str, float] = {}
        last = None
        while True:
            status, j = self.call("GET", f"/jobs/{job['job_id']}")
            if status != 200:
                return {"status": f"http {status}", "seconds": round(time.time() - t), "steps": steps}
            if j["step"] != last:
                if last:
                    steps[last] = round(time.time() - last_t, 1)
                last, last_t = j["step"], time.time()
                print(f"    {time.time() - t:6.0f}s {j['status']} {j['step']}", flush=True)
            if j["status"] in ("done", "failed"):
                if last:
                    steps[last] = round(time.time() - last_t, 1)
                if j["error"]:
                    print(f"    error: {j['error']}")
                return {"status": j["status"], "seconds": round(time.time() - t), "steps": steps}
            time.sleep(3)

    def chat(self, question: str, history: List[Dict[str, str]]) -> Dict[str, Any]:
        t = time.time()
        req = urllib.request.Request(f"{self.url}/patients/{self.pid}/chat", method="POST",
                                     data=json.dumps({"question": question, "history": history}).encode(),
                                     headers={"X-API-Key": self.key, "Content-Type": "application/json"})
        out: Dict[str, Any] = {"question": question, "sentences": [], "first_sentence_s": None, "events": []}
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                for event, data in read_sse(r):
                    print(f"    {time.time() - t:6.1f}s {event}: {data}", flush=True)
                    out["events"].append(event)
                    if event == "sentence":
                        out["first_sentence_s"] = out["first_sentence_s"] or round(time.time() - t, 1)
                        out["sentences"].append(data["text"])
        except urllib.error.HTTPError as e:
            out["status"] = e.code
            out["error"] = json.loads(e.read() or b"null")
            return out
        out["status"], out["total_s"] = 200, round(time.time() - t, 1)
        return out


def cut(pdf: Path, first: int, last: int) -> bytes:
    import fitz
    with fitz.open(str(pdf)) as src, fitz.open() as doc:
        doc.insert_pdf(src, from_page=first - 1, to_page=last - 1)
        return doc.tobytes()


def send_all(engine: Engine, docs: Dict[str, bytes]) -> Dict[str, Any]:
    results = {}
    for document_id, pdf in docs.items():
        print(f"  upload {document_id}", flush=True)
        status, job = engine.upload(document_id, pdf)
        check(status == 202, f"{document_id}: 202 accepted (got {status})")
        if status == 202:
            results[document_id] = engine.follow(job)
            check(results[document_id]["status"] == "done", f"{document_id}: job done")
    return results


def run_chat(engine: Engine, questions: List[str]) -> List[Dict[str, Any]]:
    history, turns = [], []
    for q in questions:
        print(f"  Q: {q}", flush=True)
        turn = engine.chat(q, history)
        check(turn["status"] == 200 and turn["events"][-1:] == ["done"] and bool(turn["sentences"]),
              f"chat streamed sentences and ended with done: {q!r}")
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": " ".join(turn["sentences"])}]
        turns.append(turn)
    return turns


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--key", required=True, help="the engine's BACKEND_API_KEY")
    ap.add_argument("--pdf", type=Path, default=Path("data/raw/patient_b.pdf"))
    ap.add_argument("--docs", default="33-34,36", help="page ranges, one document each (default: B's 3-page cut)")
    ap.add_argument("--patient", default="00000000-0000-4000-8000-00000000000b", help="the test patient's UUID")
    ap.add_argument("--ask", action="append", help="a chat question, in order (default: 3 with follow-ups)")
    ap.add_argument("--restart", help="shell command that restarts the engine, to check recovery")
    ap.add_argument("--out", type=Path, default=Path("mock_backend_run.json"))
    args = ap.parse_args()

    engine = Engine(args.url, args.key, args.patient)
    docs = {f"doc-{a}-{b}": cut(args.pdf, a, b) for a, b in parse_ranges(args.docs)}
    report: Dict[str, Any] = {"url": args.url, "documents": list(docs), "started": time.strftime("%Y-%m-%d %H:%M:%S")}

    print("1. The engine starts empty", flush=True)
    report["health"] = engine.wait_healthy()
    check(engine.call("GET", f"/patients/{args.patient}/documents")[1] == {"patient_id": args.patient, "documents": []},
          "no documents held")
    check(engine.call("GET", "/patients/00000000-0000-4000-8000-000000000000/summary")[0] == 404, "summary 404 with no documents")

    print("2. Upload and follow each document", flush=True)
    report["jobs"] = send_all(engine, docs)
    status, again = engine.upload(next(iter(docs)), next(iter(docs.values())))
    check(status == 200 and again.get("status") == "already_processed", "re-sending a document: 200 already_processed")

    print("3. Summary, saved as the backend would store it", flush=True)
    status, summary = engine.call("GET", f"/patients/{args.patient}/summary")
    check(status == 200 and summary.get("status") == "ready" and summary.get("documents_included") == list(docs),
          "summary ready over every document")
    report["summary"] = summary
    print(json.dumps(summary, indent=1, ensure_ascii=False))

    print("4. Chat with follow-ups", flush=True)
    report["chat"] = run_chat(engine, args.ask or QUESTIONS)

    if args.restart:
        print("5. Restart: the engine holds nothing until the PDFs are sent again", flush=True)
        t = time.time()
        subprocess.run(args.restart, shell=True, check=True)
        engine.wait_healthy()
        report["restart_s"] = round(time.time() - t)
        status, held = engine.call("GET", f"/patients/{args.patient}/documents")
        check(status == 200 and held["documents"] == [], "after the restart: no documents held")
        status, body = engine.call("POST", f"/patients/{args.patient}/chat", json.dumps({"question": "x"}).encode())
        check(status == 409 and (body or {}).get("detail", {}).get("code") == "no_documents", "after the restart: chat 409 no_documents")
        report["jobs_after_restart"] = send_all(engine, docs)
        status, summary2 = engine.call("GET", f"/patients/{args.patient}/summary")
        check(status == 200 and summary2.get("documents_included") == list(docs), "recovered: summary over every document")
        report["chat_after_restart"] = run_chat(engine, (args.ask or QUESTIONS)[:1])

    report["failures"] = FAILURES
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n{'PASSED' if not FAILURES else 'FAILED: ' + '; '.join(FAILURES)} -> {args.out}")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
