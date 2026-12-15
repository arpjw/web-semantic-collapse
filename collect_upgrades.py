"""
Collects three upgrade corpora via Exa API:
  1. Quarterly Event-Study Expansion: 40 -> 120 topics (12/domain) x 24 quarters (1,920 new calls)
  2. Non-Neural Keyword Control: 60 topics (6/domain) x 9 years using type="keyword" (540 calls)
  3. findSimilar Clone-Density: 400 balanced seed URLs (200 from 2019, 200 from 2025; 20/domain)
"""

import concurrent.futures
import json
import os
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

from analyze_full import clean_body, is_evergreen_overwritten
from collect_full import QUARTERS, QUARTERLY_PATH, YEARS, compact_results, load_cached_keys, run_batch
from taxonomy import DOMAINS, RAW_TOPICS, get_all_topics

EXA_API_KEY = os.environ["EXA_API_KEY"]
DATA_DIR = Path("/home/ubuntu/repos/web-semantic-collapse/data")
ANNUAL_PATH = DATA_DIR / "annual_raw.jsonl"
KEYWORD_PATH = DATA_DIR / "keyword_raw.jsonl"
CLONES_PATH = DATA_DIR / "clones_raw.jsonl"


def exa_post(endpoint: str, payload: dict) -> dict:
    url = f"https://api.exa.ai/{endpoint}"
    for attempt in range(4):
        try:
            resp = requests.post(
                url,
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


def fetch_quarterly_cell(task: tuple[dict, int, int, str, str]) -> dict:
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
    data = exa_post("search", payload)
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


def fetch_keyword_cell(task: tuple[dict, int]) -> dict:
    topic, year = task
    payload = {
        "query": topic["query"],
        "type": "keyword",
        "numResults": 30,
        "startPublishedDate": f"{year}-01-01T00:00:00.000Z",
        "endPublishedDate": f"{year}-12-31T23:59:59.999Z",
        "contents": {"text": {"maxCharacters": 3000}},
    }
    if topic["domain"].startswith("academic_"):
        payload["category"] = "research paper"
    data = exa_post("search", payload)
    res = compact_results(data.get("results", []))
    return {
        "topic_id": topic["id"],
        "domain": topic["domain"],
        "query": topic["query"],
        "year": year,
        "search_type": "keyword",
        "cost_usd": data.get("costDollars", {}).get("total", 0.0),
        "n_results": len(res),
        "error": data.get("_error"),
        "results": res,
    }


def build_clone_seeds() -> list[dict]:
    """Select 400 clean seed docs: 20 per domain in 2019, 20 per domain in 2025."""
    by_dom_yr = {}
    with ANNUAL_PATH.open() as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("error") or rec["year"] not in (2019, 2025):
                continue
            key = (rec["domain"], rec["year"])
            by_dom_yr.setdefault(key, []).append(rec)

    seeds = []
    for dom in DOMAINS:
        for yr in (2019, 2025):
            cells = sorted(by_dom_yr.get((dom, yr), []), key=lambda c: c["topic_id"])
            picked = 0
            for c in cells:
                if picked >= 20:
                    break
                for r in c["results"]:
                    url = r.get("url", "")
                    body = clean_body(r.get("text", ""))
                    if len(body) < 800:
                        continue
                    if is_evergreen_overwritten(r.get("title", ""), r.get("text", ""), yr):
                        continue
                    host = urlparse(url).netloc.lower()
                    if host.startswith("www."):
                        host = host[4:]
                    seeds.append({
                        "seed_id": f"{c['topic_id']}_{yr}",
                        "topic_id": c["topic_id"],
                        "domain": dom,
                        "year": yr,
                        "seed_url": url,
                        "seed_host": host,
                        "seed_title": (r.get("title") or "")[:160],
                        "seed_excerpt": body[150:1650] if len(body) > 1650 else body[:1500],
                    })
                    picked += 1
                    break
    return seeds


def fetch_clone_seed(seed: dict) -> dict:
    yr = seed["year"]
    payload = {
        "url": seed["seed_url"],
        "numResults": 15,
        "startPublishedDate": f"{yr}-01-01T00:00:00.000Z",
        "endPublishedDate": f"{yr}-12-31T23:59:59.999Z",
        "contents": {"text": {"maxCharacters": 2500}},
    }
    # For non-academic seeds, exclude seed's own domain so we measure cross-site cloning
    if not seed["domain"].startswith("academic_") and seed["seed_host"]:
        payload["excludeDomains"] = [seed["seed_host"]]
    data = exa_post("findSimilar", payload)
    res = compact_results(data.get("results", []))
    return {
        **seed,
        "cost_usd": data.get("costDollars", {}).get("total", 0.0),
        "n_results": len(res),
        "error": data.get("_error"),
        "results": res,
    }


def main():
    all_topics = get_all_topics()
    by_id = {t["id"]: t for t in all_topics}
    grand_cost = 0.0

    # 1. 60-topic non-neural keyword control (first 6 topics per domain)
    kw_topics = [by_id[tid] for dom in DOMAINS for tid, _ in RAW_TOPICS[dom][:6]]
    done_kw = load_cached_keys(KEYWORD_PATH, lambda r: (r["topic_id"], r["year"]))
    kw_tasks = [(t, y) for t in kw_topics for y in YEARS if (t["id"], y) not in done_kw]
    grand_cost += run_batch("keyword_control", kw_tasks, fetch_keyword_cell, KEYWORD_PATH, max_workers=12)

    # 2. 400-seed findSimilar clone-density
    seeds = build_clone_seeds()
    done_cl = load_cached_keys(CLONES_PATH, lambda r: r["seed_id"])
    cl_tasks = [s for s in seeds if s["seed_id"] not in done_cl]
    grand_cost += run_batch("clone_density", cl_tasks, fetch_clone_seed, CLONES_PATH, max_workers=12)

    # 3. Expand quarterly event-study to 120 topics (first 12 topics per domain)
    q120_topics = [by_id[tid] for dom in DOMAINS for tid, _ in RAW_TOPICS[dom][:12]]
    done_q = load_cached_keys(QUARTERLY_PATH, lambda r: (r["topic_id"], r["period"]))
    q_tasks = [
        (t, y, q, s, e)
        for t in q120_topics
        for (y, q, s, e) in QUARTERS
        if (t["id"], f"{y}-Q{q}") not in done_q
    ]
    grand_cost += run_batch("quarterly_120", q_tasks, fetch_quarterly_cell, QUARTERLY_PATH, max_workers=12)

    print(f"\nALL UPGRADE COLLECTION FINISHED. Spend: ${grand_cost:.2f}", flush=True)


if __name__ == "__main__":
    main()
