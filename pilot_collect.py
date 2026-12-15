import concurrent.futures
import json
import os
import time
from pathlib import Path
import requests

EXA_API_KEY = os.environ["EXA_API_KEY"]
OUT_PATH = Path("/home/ubuntu/repos/web-semantic-collapse/data/pilot_raw.jsonl")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

TOPICS = [
    # High-SEO / Commercial Guides
    {"id": "seo_sleep", "domain": "commercial_seo", "query": "how to improve sleep quality habits guide"},
    {"id": "seo_cold_email", "domain": "commercial_seo", "query": "best practices for cold email outreach B2B sales"},
    {"id": "seo_index_funds", "domain": "commercial_seo", "query": "how to start investing in index funds beginner guide"},
    {"id": "seo_fasting", "domain": "commercial_seo", "query": "complete guide to intermittent fasting benefits risks"},
    # Tech / Coding / Startup Writing
    {"id": "tech_startups", "domain": "tech_coding", "query": "why startups fail lessons learned founder postmortem"},
    {"id": "tech_microservices", "domain": "tech_coding", "query": "microservices vs monolith architecture tradeoffs engineering"},
    {"id": "tech_python", "domain": "tech_coding", "query": "how to write clean maintainable python code"},
    {"id": "tech_docker", "domain": "tech_coding", "query": "getting started with docker containers tutorial"},
    # Academic / Research Papers
    {"id": "acad_attention", "domain": "academic", "query": "transformer attention mechanism efficiency long context paper"},
    {"id": "acad_rl", "domain": "academic", "query": "reinforcement learning reward shaping exploration paper"},
    {"id": "acad_causal", "domain": "academic", "query": "causal inference observational data confounding study"},
    {"id": "acad_protein", "domain": "academic", "query": "protein folding deep learning structure prediction"},
    # Control / Low-SEO Human Domains
    {"id": "ctrl_grief", "domain": "human_control", "query": "personal essay on grief memory and growing older"},
    {"id": "ctrl_horology", "domain": "human_control", "query": "mechanical watch movement repair horology restoration"},
    {"id": "ctrl_sourdough", "domain": "human_control", "query": "sourdough starter fermentation hydration crumb troubleshooting"},
    {"id": "ctrl_litcrit", "domain": "human_control", "query": "book review literary criticism unreliable narrator"},
]

YEARS = list(range(2018, 2027))  # 2018..2026 inclusive


def fetch_cell(topic: dict, year: int) -> dict:
    payload = {
        "query": topic["query"],
        "type": "neural",
        "numResults": 35,
        "startPublishedDate": f"{year}-01-01T00:00:00.000Z",
        "endPublishedDate": f"{year}-12-31T23:59:59.999Z",
        "contents": {"text": {"maxCharacters": 4000}},
    }
    if topic["domain"] == "academic":
        payload["category"] = "research paper"

    for attempt in range(3):
        try:
            resp = requests.post(
                "https://api.exa.ai/search",
                headers={"x-api-key": EXA_API_KEY, "Content-Type": "application/json"},
                json=payload,
                timeout=45,
            )
            if resp.status_code == 429:
                time.sleep(2 * (attempt + 1))
                continue
            resp.raise_for_status()
            data = resp.json()
            return {
                "topic_id": topic["id"],
                "domain": topic["domain"],
                "query": topic["query"],
                "year": year,
                "cost_usd": data.get("costDollars", {}).get("total", 0.0),
                "n_results": len(data.get("results", [])),
                "results": [
                    {
                        "url": r.get("url", ""),
                        "title": r.get("title", ""),
                        "publishedDate": r.get("publishedDate", ""),
                        "author": r.get("author", ""),
                        "text": r.get("text", ""),
                    }
                    for r in data.get("results", [])
                ],
            }
        except Exception as e:
            if attempt == 2:
                return {
                    "topic_id": topic["id"],
                    "domain": topic["domain"],
                    "query": topic["query"],
                    "year": year,
                    "error": str(e),
                    "cost_usd": 0.0,
                    "n_results": 0,
                    "results": [],
                }
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def main():
    existing = set()
    if OUT_PATH.exists():
        with OUT_PATH.open() as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    if not rec.get("error"):
                        existing.add((rec["topic_id"], rec["year"]))

    tasks = [(t, y) for t in TOPICS for y in YEARS if (t["id"], y) not in existing]
    print(f"Fetching {len(tasks)} cells ({len(existing)} already cached)...")

    total_cost = 0.0
    total_docs = 0
    errors = 0
    t0 = time.time()

    with OUT_PATH.open("a") as out_f:
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(fetch_cell, t, y) for t, y in tasks]
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                rec = fut.result()
                out_f.write(json.dumps(rec) + "\n")
                out_f.flush()
                total_cost += rec.get("cost_usd", 0.0)
                total_docs += rec.get("n_results", 0)
                if rec.get("error"):
                    errors += 1
                if i % 24 == 0 or i == len(tasks):
                    print(
                        f"  [{i}/{len(tasks)}] docs={total_docs} cost=${total_cost:.2f} "
                        f"errors={errors} elapsed={time.time()-t0:.1f}s",
                        flush=True,
                    )

    print(f"Done. Total cost: ${total_cost:.2f}, total docs: {total_docs}, errors: {errors}")


if __name__ == "__main__":
    main()
