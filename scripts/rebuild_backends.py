"""
Medical Records RAG Demo — Rebuild GraphRAG & PageIndex Backends

Wipes existing Neo4j knowledge graph nodes and PageIndex JSON trees,
then rebuilds both from the existing OCR, reports, chunks, and normalized entities.
The persistent patients go to the external LLM (EXTERNAL_LLM_*), and the graph's
triples are saved to data/graph/ so the Docker image can ship them.

    python scripts/rebuild_backends.py                    # full rebuild (paid LLM calls)
    python scripts/rebuild_backends.py --graph-from-cache # refill Neo4j from data/graph/, free
"""

import os
import sys
import time
from pathlib import Path

# Ensure project root is in sys.path
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# Ensure UTF-8 stdout on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv

from core.external import require_external_apis
from core.storage import data_dir
from graph_backend.build import build_all_patients, build_graph_for_patient, get_driver, run_schema_init
from pageindex_backend.build import build_all_pageindexes


def wipe_neo4j():
    """Wipes all nodes and relationships from the Neo4j database."""
    print("\n[1/4] Wiping Neo4j Knowledge Graph...")
    driver = get_driver()
    try:
        with driver.session() as session:
            # Query count before wipe
            res = session.run("MATCH (n) RETURN count(n) AS node_count")
            record = res.single()
            count_before = record["node_count"] if record else 0
            print(f"      Found {count_before} nodes in Neo4j. Deleting...")

            session.run("MATCH (n) DETACH DELETE n")
            print("      [OK] Neo4j database successfully wiped clean.")
    finally:
        driver.close()


def wipe_pageindex():
    """Deletes existing PageIndex tree JSON files."""
    print("\n[2/4] Wiping PageIndex local cache...")
    pageindex_dir = data_dir() / "pageindex"
    if pageindex_dir.exists():
        deleted = 0
        for f in pageindex_dir.glob("*.json"):
            f.unlink()
            deleted += 1
        print(f"      [OK] Deleted {deleted} PageIndex JSON file(s) from {pageindex_dir}.")
    else:
        pageindex_dir.mkdir(parents=True, exist_ok=True)
        print(f"      Created directory {pageindex_dir}.")


def rebuild_graph():
    """Rebuilds the Neo4j Knowledge Graph from existing chunks."""
    print("\n[3/4] Rebuilding GraphRAG (Neo4j)...")
    t0 = time.time()
    driver = get_driver()
    try:
        stats = build_all_patients(driver=driver)
    finally:
        driver.close()
    dt = round(time.time() - t0, 2)
    print(f"      [OK] GraphRAG build completed in {dt}s.")
    return stats


def rebuild_pageindex():
    """Rebuilds the PageIndex trees from existing reports/chunks."""
    print("\n[4/4] Rebuilding PageIndex Trees...")
    t0 = time.time()
    results = build_all_pageindexes()
    dt = round(time.time() - t0, 2)
    print(f"      [OK] PageIndex build completed in {dt}s.")
    return results


def rebuild_summaries():
    """QUALITY_PLAN 3.2: one checked, cited summary per persistent patient (data/graph/)."""
    import json
    from core.patients import all_patient_ids
    from pipeline.summaries import build_patient_summary, save_patient_summary

    print("\n[5/5] Writing patient summaries...")
    for pid in all_patient_ids():
        chunks = json.loads((data_dir() / "reports" / f"{pid}_chunks.json").read_text(encoding="utf-8"))
        summary = build_patient_summary(pid, chunks)
        path = save_patient_summary(summary)
        kept = {s: len(v) for s, v in summary["sections"].items()}
        print(f"      [OK] {pid}: {kept}, {len(summary['rejected'])} line(s) rejected -> {path}")


def refill_graph_from_cache():
    """Refill Neo4j from data/graph/*_triples.json: no LLM calls, PageIndex untouched."""
    from core.patients import all_patient_ids
    from graph_backend.build import triples_cache_path
    wipe_neo4j()
    driver = get_driver()
    try:
        run_schema_init(driver=driver)
        for pid in all_patient_ids():
            if triples_cache_path(pid).exists():
                build_graph_for_patient(pid, driver=driver, from_cache=True)
            else:
                print(f"[NEO4J] WARNING: no cached triples for {pid}; its graph stays empty until a rebuild.")
    finally:
        driver.close()


def main():
    load_dotenv()
    if "--graph-from-cache" in sys.argv[1:]:
        refill_graph_from_cache()
        return
    # Fail before wiping anything: the A/B data is built with the external models only.
    require_external_apis("Rebuilding the Patient A/B data")
    if "--summaries-only" in sys.argv[1:]:
        rebuild_summaries()
        return

    print("=" * 70)
    print("      REBUILDING GRAPHRAG & PAGEINDEX BACKENDS (PRESERVING CHUNKS)     ")
    print("=" * 70)
    total_start = time.time()

    # Step 1: Wipe Neo4j
    wipe_neo4j()

    # Step 2: Wipe PageIndex
    wipe_pageindex()

    # Step 3: Rebuild Neo4j Graph
    graph_stats = rebuild_graph()

    # Step 4: Rebuild PageIndex Trees
    pageindex_results = rebuild_pageindex()

    # Step 5: Patient summaries
    rebuild_summaries()

    total_elapsed = round(time.time() - total_start, 2)
    print("\n" + "=" * 70)
    print(f"ALL BACKENDS SUCCESSFULLY WIPED AND REBUILT IN {total_elapsed}s!")
    print("=" * 70)


if __name__ == "__main__":
    main()
