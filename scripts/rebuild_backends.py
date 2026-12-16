"""Refills Neo4j from the saved triples, with no model calls.

    python scripts/rebuild_backends.py --graph-from-cache
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

from core.patients import discover_patients
from graph_backend.build import build_graph_for_patient, get_driver, run_schema_init, triples_cache_path


def refill_graph_from_cache() -> None:
    driver = get_driver()
    try:
        with driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")
        run_schema_init(driver=driver)
        for pid in discover_patients():
            if triples_cache_path(pid).exists():
                build_graph_for_patient(pid, driver=driver, from_cache=True)
            else:
                print(f"[NEO4J] no saved triples for {pid}; its graph stays empty.")
    finally:
        driver.close()


if __name__ == "__main__":
    load_dotenv()
    if "--graph-from-cache" not in sys.argv[1:]:
        sys.exit(__doc__)
    refill_graph_from_cache()
