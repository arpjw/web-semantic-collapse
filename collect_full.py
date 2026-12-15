"""
Concurrent Exa collector for:
  1. Annual corpus: 300 topics x 9 years (2018-2026) = 2,700 cells
  2. Quarterly event-study: 40 topics x 24 quarters (2021 Q1 - 2026 Q4) = 960 cells
  3. Fixed-publication panel: 15 sites x 9 years (2018-2026) = 135 cells
Resumable via JSONL append logs; rate-limit safe.
"""

import argparse
import concurrent.futures
import json
import os
import time
from pathlib import Path
import requests

from taxonomy import FIXED_PANEL_SITES, QUARTERLY_TOPIC_IDS, get_all_topics

EXA_API_KEY = os.environ["EXA_API_KEY"]
DATA_DIR = Path("/home/ubuntu/repos/web-semantic-collapse/data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

ANNUAL_PATH = DATA_DIR / "annual_raw.jsonl"
QUARTERLY_PATH = DATA_DIR / "quarterly_raw.jsonl"
PANEL_PATH = DATA_DIR / "panel_raw.jsonl"

YEARS = list(range(2018, 2027))
QUARTERS = [
    (y, q, f"{y}-{m1:02d}-01T00:00:00.000Z", f"{y}-{m2:02d}-{d2:02d}T23:59:59.999Z")
    for y in range(2021, 2027)
    for q, (m1, m2, d2) in [
        (1, (1, 3, 31)),
        (2, (4, 6, 30)),
        (3, (7, 9, 30)),
        (4, (10, 12, 31)),
    ]
]


def exa_search(payload: dict) -> dict:
    for attempt in range(4):
        try:
            resp = requests.post(
                "https://api.exa.ai/search",
                headers={"x-api-key": EXA_API_KEY, "Content-Type": "application/json"},
                json=payload,
                timeout=45,
            )
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (2 ** attempt))
                continue
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            if attempt == 3:
                return {"_error": str(e), "results": [], "costDollars": {"total": 0.0}}
            time.sleep(1.5 * (2 ** attempt))
    return {"_error": "max_retries", "results": [], "costDollars": {"total": 0.0}}


def compact_results(results: list[dict]) -> list[dict]:
    return [
        {
            "url": r.get("url", ""),
            "title": r.get("title", ""),
            "publishedDate": r.get("publishedDate", ""),
            "author": r.get("author", ""),
            "text": r.get("text", ""),
        }
        for r in results
    ]


def load_cached_keys(path: Path, key_fn) -> set:
    done = set()
    if not path.exists():
        return done
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if not rec.get("error"):
                    done.add(key_fn(rec))
            except json.JSONDecodeError:
                continue
    return done


def run_batch(name: str, tasks: list, worker_fn, out_path: Path, max_workers: int = 10):
    print(f"\n=== [{name}] Launching {len(tasks)} tasks (workers={max_workers}) ===", flush=True)
    if not tasks:
        print(f"=== [{name}] Nothing to fetch (all cached). ===", flush=True)
        return 0.0

    total_cost = 0.0
    total_docs = 0
    errors = 0
    t0 = time.time()

    with out_path.open("a") as out_f:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(worker_fn, task) for task in tasks]
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                rec = fut.result()
                out_f.write(json.dumps(rec) + "\n")
                if i % 20 == 0 or i == len(tasks):
                    out_f.flush()
                total_cost += rec.get("cost_usd", 0.0)
                total_docs += rec.get("n_results", 0)
                if rec.get("error"):
                    errors += 1
                if i % 100 == 0 or i == len(tasks):
                    elapsed = time.time() - t0
                    rate = i / max(elapsed, 0.1)
                    eta = (len(tasks) - i) / max(rate, 0.01)
                    print(
                        f"  [{name}] {i}/{len(tasks)} | docs={total_docs} | "
                        f"cost=${total_cost:.2f} | err={errors} | {rate:.1f}/s | ETA {eta:.0f}s",
                        flush=True,
                    )
    print(f"=== [{name}] Complete: cost=${total_cost:.2f}, docs={total_docs}, errors={errors} ===", flush=True)
    return total_cost


def fetch_annual(task: tuple[dict, int]) -> dict:
    topic, year = task
    payload = {
        "query": topic["query"],
        "type": "neural",
        "numResults": 35,
        "startPublishedDate": f"{year}-01-01T00:00:00.000Z",
        "endPublishedDate": f"{year}-12-31T23:59:59.999Z",
        "contents": {"text": {"maxCharacters": 3500}},
    }
    if topic["domain"].startswith("academic_"):
        payload["category"] = "research paper"
    data = exa_search(payload)
    res = compact_results(data.get("results", []))
    return {
        "topic_id": topic["id"],
        "domain": topic["domain"],
        "query": topic["query"],
        "year": year,
        "cost_usd": data.get("costDollars", {}).get("total", 0.0),
        "n_results": len(res),
        "error": data.get("_error"),
        "results": res,
    }


def fetch_quarterly(task: tuple[dict, int, int, str, str]) -> dict:
    topic, year, q, start_iso, end_iso = task
    payload = {
        "query": topic["query"],
        "type": "neural",
        "numResults": 30,
        "startPublishedDate": start_iso,
        "endPublishedDate": end_iso,
        "contents": {"text": {"maxCharacters": 3000}},
    }
    if topic["domain"].startswith("academic_"):
        payload["category"] = "research paper"
    data = exa_search(payload)
    res = compact_results(data.get("results", []))
    return {
        "topic_id": topic["id"],
        "domain": topic["domain"],
        "query": topic["query"],
        "year": year,
        "quarter": q,
        "period": f"{year}-Q{q}",
        "cost_usd": data.get("costDollars", {}).get("total", 0.0),
        "n_results": len(res),
        "error": data.get("_error"),
        "results": res,
    }


def fetch_panel(task: tuple[dict, int]) -> dict:
    site, year = task
    payload = {
        "query": site["query"],
        "type": "neural",
        "numResults": 35,
        "includeDomains": [site["site"]],
        "startPublishedDate": f"{year}-01-01T00:00:00.000Z",
        "endPublishedDate": f"{year}-12-31T23:59:59.999Z",
        "contents": {"text": {"maxCharacters": 3500}},
    }
    data = exa_search(payload)
    res = compact_results(data.get("results", []))
    return {
        "panel_id": site["id"],
        "site": site["site"],
        "group": site["group"],
        "query": site["query"],
        "year": year,
        "cost_usd": data.get("costDollars", {}).get("total", 0.0),
        "n_results": len(res),
        "error": data.get("_error"),
        "results": res,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["all", "annual", "quarterly", "panel"], default="all")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    all_topics = get_all_topics()
    topic_by_id = {t["id"]: t for t in all_topics}
    grand_cost = 0.0

    if args.only in ("all", "panel"):
        done = load_cached_keys(PANEL_PATH, lambda r: (r["panel_id"], r["year"]))
        tasks = [(s, y) for s in FIXED_PANEL_SITES for y in YEARS if (s["id"], y) not in done]
        grand_cost += run_batch("panel", tasks, fetch_panel, PANEL_PATH, max_workers=args.workers)

    if args.only in ("all", "quarterly"):
        done = load_cached_keys(QUARTERLY_PATH, lambda r: (r["topic_id"], r["period"]))
        q_topics = [topic_by_id[tid] for tid in QUARTERLY_TOPIC_IDS]
        tasks = [
            (t, y, q, s, e)
            for t in q_topics
            for (y, q, s, e) in QUARTERS
            if (t["id"], f"{y}-Q{q}") not in done
        ]
        grand_cost += run_batch("quarterly", tasks, fetch_quarterly, QUARTERLY_PATH, max_workers=args.workers)

    if args.only in ("all", "annual"):
        done = load_cached_keys(ANNUAL_PATH, lambda r: (r["topic_id"], r["year"]))
        tasks = [(t, y) for t in all_topics for y in YEARS if (t["id"], y) not in done]
        grand_cost += run_batch("annual", tasks, fetch_annual, ANNUAL_PATH, max_workers=args.workers)

    print(f"\nALL COLLECTION FINISHED. Session spend: ${grand_cost:.2f}", flush=True)


if __name__ == "__main__":
    main()
