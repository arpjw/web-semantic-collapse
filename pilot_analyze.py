import gzip
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from fastembed import TextEmbedding
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer

RAW_PATH = Path("/home/ubuntu/repos/web-semantic-collapse/data/pilot_raw.jsonl")
OUT_DIR = Path("/home/ubuntu/repos/web-semantic-collapse/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

LLM_MARKERS = [
    "delve", "tapestry", "ever-evolving", "in today's", "comprehensive guide",
    "game-changer", "seamlessly", "paramount", "testament", "embark",
    "foster", "navigate the", "crucial role", "landscape of", "unlock the",
    "leverage the", "realm of", "pivotal", "intricate", "multifaceted",
]
LLM_REGEX = re.compile(r"\b(" + "|".join(re.escape(w) for w in LLM_MARKERS) + r")\b", re.IGNORECASE)

FUTURE_YEAR_RE = re.compile(
    r"(?:in|for|updated|revised|edition|guide|review|top|best|\(|\[)\s*(202[0-9])\b",
    re.IGNORECASE,
)


def is_evergreen_overwritten(title: str, text: str, pub_year: int) -> bool:
    head = (title or "") + "\n" + (text or "")[:1200]
    for m in FUTURE_YEAR_RE.finditer(head):
        mentioned = int(m.group(1))
        if mentioned >= pub_year + 2:
            return True
    # Also check title for any explicit future year >= pub_year + 2
    for m in re.finditer(r"\b(202[0-9])\b", title or ""):
        if int(m.group(1)) >= pub_year + 2:
            return True
    return False


def get_domain(url: str) -> str:
    try:
        host = urlparse(url).netloc.lower()
        return host[4:] if host.startswith("www.") else host
    except Exception:
        return url


def clean_body(text: str) -> str:
    if not text:
        return ""
    # Strip markdown links keeping anchor text, strip URLs, normalize whitespace
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    t = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", t)
    t = re.sub(r"https?://\S+", " ", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def extract_heading_tokens(text: str) -> set:
    headings = re.findall(r"^#{1,4}\s+(.+)$", text or "", flags=re.MULTILINE)
    tokens = set()
    stop = {"the", "and", "for", "with", "your", "how", "what", "why", "are", "you", "from", "that", "this", "into"}
    for h in headings[:15]:
        for w in re.findall(r"[a-z]{3,}", h.lower()):
            if w not in stop:
                tokens.add(w)
    return tokens


def vendi_score_from_embeddings(X: np.ndarray) -> float:
    # X: (k, d) L2-normalized rows
    k = X.shape[0]
    if k <= 1:
        return float(k)
    G = (X @ X.T) / k
    eigvals = np.linalg.eigvalsh(G)
    eigvals = eigvals[eigvals > 1e-12]
    entropy = -np.sum(eigvals * np.log(eigvals))
    return float(np.exp(entropy))


def mean_pairwise_cosine(X: np.ndarray) -> float:
    k = X.shape[0]
    if k <= 1:
        return 1.0
    G = X @ X.T
    return float((np.sum(G) - np.trace(G)) / (k * (k - 1)))


def gzip_redundancy_ratio(chunks: list[str]) -> float:
    # Lower ratio = more cross-document redundancy (more shared substrings)
    ind = sum(len(gzip.compress(c.encode("utf-8"), compresslevel=6)) for c in chunks)
    if ind == 0:
        return 1.0
    joint = len(gzip.compress("\n\n".join(chunks).encode("utf-8"), compresslevel=6))
    return float(joint / ind)


def llm_marker_rate(chunks: list[str]) -> float:
    total_words = 0
    total_hits = 0
    for c in chunks:
        words = len(c.split())
        total_words += words
        total_hits += len(LLM_REGEX.findall(c))
    return float(1000.0 * total_hits / max(total_words, 1))


def heading_jaccard(heading_sets: list[set]) -> float:
    non_empty = [s for s in heading_sets if len(s) >= 2]
    if len(non_empty) < 3:
        return float("nan")
    sims = []
    for i in range(len(non_empty)):
        for j in range(i + 1, len(non_empty)):
            u = len(non_empty[i] | non_empty[j])
            if u > 0:
                sims.append(len(non_empty[i] & non_empty[j]) / u)
    return float(np.mean(sims)) if sims else float("nan")


def main():
    cells = []
    with RAW_PATH.open() as f:
        for line in f:
            if line.strip():
                cells.append(json.loads(line))
    print(f"Loaded {len(cells)} cells from {RAW_PATH}")

    # Step 1: Hygiene & evergreen contamination report
    hygiene_rows = []
    prepared_docs = []  # flat list for batch embedding
    cell_doc_indices = {}  # (topic_id, year, mode) -> list of doc indices

    for cell in cells:
        tid = cell["topic_id"]
        dom = cell["domain"]
        year = cell["year"]
        seen_keys_raw = set()
        seen_keys_clean = set()
        n_total = len(cell["results"])
        n_evergreen = 0
        n_short = 0

        raw_idxs = []
        clean_idxs = []

        for r in cell["results"]:
            host = get_domain(r["url"])
            # For academic papers (e.g. arxiv.org), dedupe by URL path; otherwise by host
            dedup_key = r["url"].split("?")[0] if dom == "academic" else host
            body = clean_body(r.get("text", ""))
            if len(body) < 600:
                n_short += 1
                continue
            overwritten = is_evergreen_overwritten(r.get("title", ""), r.get("text", ""), year)
            if overwritten:
                n_evergreen += 1

            # Fixed 1,500-char excerpt skipping first 150 chars (often nav/title repetition)
            excerpt = body[150:1650] if len(body) > 1650 else body[:1500]
            h_tokens = extract_heading_tokens(r.get("text", ""))

            idx = len(prepared_docs)
            prepared_docs.append({
                "topic_id": tid,
                "domain": dom,
                "year": year,
                "query": cell["query"],
                "host": host,
                "url": r["url"],
                "title": r.get("title", ""),
                "overwritten": overwritten,
                "excerpt": excerpt,
                "heading_tokens": h_tokens,
            })

            if dedup_key not in seen_keys_raw:
                seen_keys_raw.add(dedup_key)
                raw_idxs.append(idx)
            if not overwritten and dedup_key not in seen_keys_clean:
                seen_keys_clean.add(dedup_key)
                clean_idxs.append(idx)

        cell_doc_indices[(tid, year, "raw")] = raw_idxs
        cell_doc_indices[(tid, year, "filtered")] = clean_idxs
        hygiene_rows.append({
            "topic_id": tid,
            "domain": dom,
            "year": year,
            "n_total": n_total,
            "n_short": n_short,
            "n_evergreen": n_evergreen,
            "evergreen_rate": n_evergreen / max(n_total - n_short, 1),
            "n_unique_raw": len(raw_idxs),
            "n_unique_filtered": len(clean_idxs),
        })

    hyg_df = pd.DataFrame(hygiene_rows)
    print("\n=== EVERGREEN OVERWRITE CONTAMINATION RATE BY DOMAIN & YEAR ===")
    piv = hyg_df.pivot_table(index="domain", columns="year", values="evergreen_rate", aggfunc="mean")
    print((piv * 100).round(1).to_string())
    print("\nMin unique filtered docs per cell:", hyg_df["n_unique_filtered"].min(),
          "| Median:", hyg_df["n_unique_filtered"].median())

    # Step 2: Embed all excerpts and queries with pre-ChatGPT all-MiniLM-L6-v2
    print(f"\nEmbedding {len(prepared_docs)} excerpts with all-MiniLM-L6-v2 (2021 model)...")
    model = TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
    unique_queries = sorted(set(c["query"] for c in cells))
    q_embs = {
        q: v / max(np.linalg.norm(v), 1e-12)
        for q, v in zip(unique_queries, model.embed(unique_queries))
    }
    texts = [d["excerpt"] for d in prepared_docs]
    embs = np.array(list(model.embed(texts, batch_size=64)), dtype=np.float32)
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    embs = embs / np.clip(norms, 1e-12, None)
    print("Embeddings shape:", embs.shape)

    # Step 3: Compute bootstrapped equal-k metrics (k=15, B=25)
    K = 15
    B = 25
    rng = np.random.default_rng(42)

    metric_rows = []
    for mode in ["filtered", "raw"]:
        for cell in cells:
            tid = cell["topic_id"]
            dom = cell["domain"]
            year = cell["year"]
            qv = q_embs[cell["query"]]
            idxs = cell_doc_indices[(tid, year, mode)]
            if len(idxs) < 8:
                continue
            k_eff = min(K, len(idxs))
            # If len(idxs) >= K, bootstrap B subsamples of exact size K
            vendi_vals, vendi_orth_vals, qsim_vals, cos_vals, tfidf_vendi_vals, gzip_vals = [], [], [], [], [], []
            n_boot = B if len(idxs) > K else 1
            for _ in range(n_boot):
                sub = rng.choice(idxs, size=k_eff, replace=False) if len(idxs) > K else np.array(idxs)
                X = embs[sub]
                dots = X @ qv
                qsim_vals.append(float(np.mean(dots)))
                vendi_vals.append(vendi_score_from_embeddings(X))
                X_perp = X - np.outer(dots, qv)
                X_perp /= np.clip(np.linalg.norm(X_perp, axis=1, keepdims=True), 1e-12, None)
                vendi_orth_vals.append(vendi_score_from_embeddings(X_perp))
                cos_vals.append(mean_pairwise_cosine(X))
                sub_texts = [prepared_docs[i]["excerpt"] for i in sub]
                gzip_vals.append(gzip_redundancy_ratio(sub_texts))
                vec = TfidfVectorizer(max_features=3000, stop_words="english")
                try:
                    T = vec.fit_transform(sub_texts).toarray()
                    tn = np.linalg.norm(T, axis=1, keepdims=True)
                    T = T / np.clip(tn, 1e-12, None)
                    tfidf_vendi_vals.append(vendi_score_from_embeddings(T))
                except ValueError:
                    pass

            all_texts = [prepared_docs[i]["excerpt"] for i in idxs]
            all_heads = [prepared_docs[i]["heading_tokens"] for i in idxs]

            metric_rows.append({
                "mode": mode,
                "topic_id": tid,
                "domain": dom,
                "year": year,
                "n_docs": len(idxs),
                "k_eff": k_eff,
                "vendi_semantic": float(np.mean(vendi_vals)),
                "vendi_orth": float(np.mean(vendi_orth_vals)),
                "query_sim": float(np.mean(qsim_vals)),
                "vendi_semantic_norm": float(np.mean(vendi_vals) / k_eff),
                "pairwise_cosine": float(np.mean(cos_vals)),
                "vendi_tfidf": float(np.mean(tfidf_vendi_vals)) if tfidf_vendi_vals else float("nan"),
                "gzip_ratio": float(np.mean(gzip_vals)),
                "llm_markers_per_1k": llm_marker_rate(all_texts),
                "heading_jaccard": heading_jaccard(all_heads),
            })

    df = pd.DataFrame(metric_rows)
    df.to_csv(OUT_DIR / "pilot_metrics.csv", index=False)
    hyg_df.to_csv(OUT_DIR / "pilot_hygiene.csv", index=False)

    # Print clean summary tables for filtered mode (k_eff == K only for fair comparison)
    fdf = df[(df["mode"] == "filtered") & (df["k_eff"] == K)].copy()
    print(f"\n=== FILTERED CELLS WITH FULL k={K}: {len(fdf)} / {len(cells)} ===")

    for metric, label in [
        ("vendi_semantic", "SEMANTIC VENDI SCORE (Effective # Unique Perspectives out of 15; LOWER = MORE COLLAPSED)"),
        ("pairwise_cosine", "MEAN PAIRWISE COSINE SIMILARITY (HIGHER = MORE HOMOGENIZED)"),
        ("gzip_ratio", "CROSS-DOC GZIP RATIO (LOWER = MORE REDUNDANT / REPETITIVE)"),
        ("llm_markers_per_1k", "LLM LEXICAL MARKERS PER 1,000 WORDS (SANITY CHECK)"),
    ]:
        print(f"\n--- {label} ---")
        p = fdf.pivot_table(index="domain", columns="year", values=metric, aggfunc="mean")
        print(p.round(3).to_string())

    # Pre (2018-2022) vs Post (2023-2026) paired comparison per domain
    print("\n=== PRE-CHATGPT (2018-2022) vs POST-CHATGPT (2023-2026) BY DOMAIN (FILTERED) ===")
    fdf["era"] = np.where(fdf["year"] <= 2022, "pre_2018_2022", "post_2023_2026")
    summary_rows = []
    for dom, g in fdf.groupby("domain"):
        pre = g[g["era"] == "pre_2018_2022"]
        post = g[g["era"] == "post_2023_2026"]
        t_v, p_v = stats.ttest_ind(post["vendi_semantic"], pre["vendi_semantic"], equal_var=False)
        t_g, p_g = stats.ttest_ind(post["gzip_ratio"], pre["gzip_ratio"], equal_var=False)
        t_m, p_m = stats.ttest_ind(post["llm_markers_per_1k"], pre["llm_markers_per_1k"], equal_var=False)
        summary_rows.append({
            "domain": dom,
            "vendi_pre": pre["vendi_semantic"].mean(),
            "vendi_post": post["vendi_semantic"].mean(),
            "vendi_delta": post["vendi_semantic"].mean() - pre["vendi_semantic"].mean(),
            "vendi_p": p_v,
            "gzip_pre": pre["gzip_ratio"].mean(),
            "gzip_post": post["gzip_ratio"].mean(),
            "gzip_delta": post["gzip_ratio"].mean() - pre["gzip_ratio"].mean(),
            "gzip_p": p_g,
            "llm_pre": pre["llm_markers_per_1k"].mean(),
            "llm_post": post["llm_markers_per_1k"].mean(),
            "llm_mult": post["llm_markers_per_1k"].mean() / max(pre["llm_markers_per_1k"].mean(), 1e-6),
        })
    sdf = pd.DataFrame(summary_rows)
    print(sdf.round(4).to_string(index=False))

    # Per-topic delta
    print("\n=== PER-TOPIC VENDI SCORE & LLM MARKER SHIFT (PRE vs POST) ===")
    trows = []
    for (dom, tid), g in fdf.groupby(["domain", "topic_id"]):
        pre = g[g["era"] == "pre_2018_2022"]
        post = g[g["era"] == "post_2023_2026"]
        if len(pre) == 0 or len(post) == 0:
            continue
        trows.append({
            "domain": dom,
            "topic_id": tid,
            "vendi_pre": pre["vendi_semantic"].mean(),
            "vendi_post": post["vendi_semantic"].mean(),
            "vendi_delta": post["vendi_semantic"].mean() - pre["vendi_semantic"].mean(),
            "gzip_delta": post["gzip_ratio"].mean() - pre["gzip_ratio"].mean(),
            "llm_pre": pre["llm_markers_per_1k"].mean(),
            "llm_post": post["llm_markers_per_1k"].mean(),
        })
    tdf = pd.DataFrame(trows).sort_values("vendi_delta")
    print(tdf.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
