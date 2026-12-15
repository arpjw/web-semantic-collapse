"""
Style-Stripped Claim Decomposition (Ideas vs. Prose):
Extracts 5 standardized, style-neutral atomic claims/arguments per article across
30 stratified topics (3/domain) x 2 eras (2019 vs 2025) x 12 unique docs = 720 docs,
then compares Orthogonal Vendi Score on raw prose vs. style-stripped claims.
"""

import concurrent.futures
import json
import os
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import requests
from fastembed import TextEmbedding
from scipy import stats

from analyze_full import clean_body, is_evergreen_overwritten, vendi_score
from taxonomy import DOMAINS, RAW_TOPICS

OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]
ROOT = Path("/home/ubuntu/repos/web-semantic-collapse")
ANNUAL_PATH = ROOT / "data" / "annual_raw.jsonl"
CACHE_PATH = ROOT / "data" / "claims_cache.jsonl"
OUT_JSON = ROOT / "results" / "claim_decomposition.json"

SYSTEM_PROMPT = (
    "You extract the core substantive ideas of an article in completely standardized, "
    "style-neutral plain language. Output EXACTLY 5 concise bullet points (one sentence each, "
    "max 18 words each) summarizing the article's main concrete claims, arguments, findings, "
    "or actionable recommendations. Strip all author voice, tone, formatting, hype, and filler. "
    "No intro or outro text."
)


def extract_claims(doc: dict) -> dict:
    payload = {
        "model": "gpt-4o-mini",
        "temperature": 0.0,
        "max_tokens": 220,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Topic: {doc['query']}\n\nExcerpt:\n{doc['excerpt']}"},
        ],
    }
    for attempt in range(4):
        try:
            r = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"},
                json=payload,
                timeout=35,
            )
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (2 ** attempt))
                continue
            r.raise_for_status()
            data = r.json()
            claims = data["choices"][0]["message"]["content"].strip()
            return {**doc, "claims": claims, "error": None}
        except Exception as e:
            if attempt == 3:
                return {**doc, "claims": "", "error": str(e)}
            time.sleep(1.5 * (2 ** attempt))
    return {**doc, "claims": "", "error": "max_retries"}


def main():
    # Pick 6 topics per domain = 60 topics (reuses first 30 from claims_cache.jsonl)
    target_tids = {tid for dom in DOMAINS for tid, _ in RAW_TOPICS[dom][:6]}

    docs = []
    with ANNUAL_PATH.open() as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("error") or rec["topic_id"] not in target_tids or rec["year"] not in (2019, 2025):
                continue
            seen = set()
            picked = 0
            by_url = rec["domain"].startswith("academic_")
            for r in rec["results"]:
                if picked >= 12:
                    break
                url = r.get("url", "")
                host = urlparse(url).netloc.lower().lstrip("www.")
                dkey = url.split("?")[0] if by_url else host
                if dkey in seen:
                    continue
                body = clean_body(r.get("text", ""))
                if len(body) < 600:
                    continue
                if is_evergreen_overwritten(r.get("title", ""), r.get("text", ""), rec["year"]):
                    continue
                seen.add(dkey)
                excerpt = body[150:1650] if len(body) > 1650 else body[:1500]
                docs.append({
                    "doc_key": f"{rec['topic_id']}_{rec['year']}_{picked}",
                    "topic_id": rec["topic_id"],
                    "domain": rec["domain"],
                    "query": rec["query"],
                    "year": rec["year"],
                    "host": host,
                    "title": (r.get("title") or "")[:140],
                    "excerpt": excerpt,
                })
                picked += 1

    print(f"Prepared {len(docs)} excerpts across 30 topics (2019 vs 2025)", flush=True)

    cached = {}
    if CACHE_PATH.exists():
        with CACHE_PATH.open() as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    if not rec.get("error") and rec.get("claims"):
                        cached[rec["doc_key"]] = rec

    todo = [d for d in docs if d["doc_key"] not in cached]
    print(f"Extracting style-stripped claims for {len(todo)} docs ({len(cached)} cached)...", flush=True)
    t0 = time.time()
    if todo:
        with CACHE_PATH.open("a") as out_f:
            with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
                futs = [pool.submit(extract_claims, d) for d in todo]
                for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                    res = fut.result()
                    out_f.write(json.dumps(res) + "\n")
                    if i % 50 == 0 or i == len(todo):
                        out_f.flush()
                        print(f"  [{i}/{len(todo)}] elapsed={time.time()-t0:.1f}s", flush=True)
                    if not res.get("error") and res.get("claims"):
                        cached[res["doc_key"]] = res

    valid = [cached[d["doc_key"]] for d in docs if d["doc_key"] in cached]
    print(f"Valid claim-extracted docs: {len(valid)}", flush=True)

    # Embed raw prose and style-stripped claims with pre-ChatGPT all-MiniLM-L6-v2
    model = TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
    raw_embs = np.array(list(model.embed([d["excerpt"] for d in valid], batch_size=64)), dtype=np.float32)
    raw_embs /= np.clip(np.linalg.norm(raw_embs, axis=1, keepdims=True), 1e-12, None)

    clm_embs = np.array(list(model.embed([d["claims"] for d in valid], batch_size=64)), dtype=np.float32)
    clm_embs /= np.clip(np.linalg.norm(clm_embs, axis=1, keepdims=True), 1e-12, None)

    queries = sorted(set(d["query"] for d in valid))
    q_embs = {q: v / max(np.linalg.norm(v), 1e-12) for q, v in zip(queries, model.embed(queries))}

    by_cell = {}
    for idx, d in enumerate(valid):
        by_cell.setdefault((d["domain"], d["topic_id"], d["query"], d["year"]), []).append(idx)

    def orth_vendi(X, qv):
        dots = X @ qv
        Xp = X - np.outer(dots, qv)
        Xp /= np.clip(np.linalg.norm(Xp, axis=1, keepdims=True), 1e-12, None)
        return vendi_score(Xp)

    rows = []
    for (dom, tid, q, yr), idxs in by_cell.items():
        if len(idxs) < 10:
            continue
        idxs = idxs[:10]
        qv = q_embs[q]
        rows.append({
            "domain": dom,
            "topic_id": tid,
            "year": yr,
            "raw_vendi_orth": orth_vendi(raw_embs[idxs], qv),
            "claims_vendi_orth": orth_vendi(clm_embs[idxs], qv),
            "raw_vendi": vendi_score(raw_embs[idxs]),
            "claims_vendi": vendi_score(clm_embs[idxs]),
        })

    df = pd.DataFrame(rows)
    p19 = df[df["year"] == 2019].set_index(["domain", "topic_id"])
    p25 = df[df["year"] == 2025].set_index(["domain", "topic_id"])
    m = p25.join(p19, lsuffix="_2025", rsuffix="_2019", how="inner").reset_index()
    m["raw_pct"] = 100.0 * (m["raw_vendi_orth_2025"] - m["raw_vendi_orth_2019"]) / m["raw_vendi_orth_2019"]
    m["claims_pct"] = 100.0 * (m["claims_vendi_orth_2025"] - m["claims_vendi_orth_2019"]) / m["claims_vendi_orth_2019"]

    web = m[~m["domain"].str.startswith("academic_")]
    acad = m[m["domain"].str.startswith("academic_")]

    _, p_web_raw = stats.ttest_rel(web["raw_vendi_orth_2025"], web["raw_vendi_orth_2019"])
    _, p_web_clm = stats.ttest_rel(web["claims_vendi_orth_2025"], web["claims_vendi_orth_2019"])
    _, p_acad_clm = stats.ttest_rel(acad["claims_vendi_orth_2025"], acad["claims_vendi_orth_2019"])

    raw_drop = float(web["raw_pct"].mean())
    clm_drop = float(web["claims_pct"].mean())
    idea_share = float(100.0 * clm_drop / raw_drop) if raw_drop < 0 else 0.0
    corr_r, corr_p = stats.pearsonr(m["raw_pct"], m["claims_pct"])

    print(f"\n=== IDEAS VS. PROSE DECOMPOSITION (2019 -> 2025, {len(m)} TOPICS) ===")
    print(f"Topic-level correlation raw_pct vs claims_pct: r={corr_r:.4f} (p={corr_p:.2e})")
    print(f"Non-Academic Web (n={len(web)} topics):")
    print(f"  Raw Prose Orth. Vendi:      {raw_drop:+.2f}% (p={p_web_raw:.4f})")
    print(f"  Style-Stripped Claims Vendi:{clm_drop:+.2f}% (p={p_web_clm:.4f})")
    print(f"  Share surviving style-strip:{idea_share:.1f}%")
    print(f"Academic Papers (n={len(acad)} topics):")
    print(f"  Raw Prose Orth. Vendi:      {acad['raw_pct'].mean():+.2f}%")
    print(f"  Style-Stripped Claims Vendi:{acad['claims_pct'].mean():+.2f}% (p={p_acad_clm:.4f})")

    dom_rows = []
    for dom, g in m.groupby("domain"):
        dom_rows.append({
            "domain": dom,
            "n_topics": int(len(g)),
            "raw_pct": round(float(g["raw_pct"].mean()), 2),
            "claims_pct": round(float(g["claims_pct"].mean()), 2),
        })
    print("\nBy domain:")
    print(pd.DataFrame(dom_rows).sort_values("claims_pct").to_string(index=False))

    out = {
        "n_topics_total": int(len(m)),
        "corr_r": round(float(corr_r), 4),
        "corr_p": float(corr_p),
        "web": {
            "n_topics": int(len(web)),
            "raw_pct": round(raw_drop, 2),
            "raw_p": float(p_web_raw),
            "claims_pct": round(clm_drop, 2),
            "claims_p": float(p_web_clm),
            "idea_share_pct": round(idea_share, 1),
        },
        "academic": {
            "n_topics": int(len(acad)),
            "raw_pct": round(float(acad["raw_pct"].mean()), 2),
            "claims_pct": round(float(acad["claims_pct"].mean()), 2),
            "claims_p": float(p_acad_clm),
        },
        "by_domain": dom_rows,
        "topics": [
            {
                "domain": r["domain"],
                "topic_id": r["topic_id"],
                "raw_pct": round(float(r["raw_pct"]), 2),
                "claims_pct": round(float(r["claims_pct"]), 2),
            }
            for _, r in m.iterrows()
        ],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
