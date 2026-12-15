"""
Full statistical and information-theoretic analysis for Web Semantic Collapse (2018-2026).

Produces:
  - results/annual_metrics.csv
  - results/quarterly_metrics.csv
  - results/panel_metrics.csv
  - results/hygiene_summary.csv
  - results/stats_summary.json
  - site/data/explorer_data.json  (complete payload for interactive explorer + 2D clouds)
"""

import gzip
import json
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from fastembed import TextEmbedding
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer

from taxonomy import DOMAINS, FIXED_PANEL_SITES, QUARTERLY_TOPIC_IDS

ROOT = Path("/home/ubuntu/repos/web-semantic-collapse")
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
SITE_DATA_DIR = ROOT / "site" / "data"
RES_DIR.mkdir(parents=True, exist_ok=True)
SITE_DATA_DIR.mkdir(parents=True, exist_ok=True)

LLM_MARKERS = [
    "delve", "tapestry", "ever-evolving", "in today's", "comprehensive guide",
    "game-changer", "seamlessly", "paramount", "testament", "embark",
    "foster", "navigate the", "crucial role", "landscape of", "unlock the",
    "leverage the", "realm of", "pivotal", "intricate", "multifaceted",
    "in conclusion", "it's important to note", "it is important to note",
    "stands as a", "serves as a", "plays a crucial", "harness the power",
]
LLM_REGEX = re.compile(r"\b(" + "|".join(re.escape(w) for w in LLM_MARKERS) + r")\b", re.IGNORECASE)

FUTURE_YEAR_RE = re.compile(
    r"(?:in|for|updated|revised|edition|guide|review|top|best|\(|\[)\s*(202[0-9])\b",
    re.IGNORECASE,
)


def is_evergreen_overwritten(title: str, text: str, pub_year: int) -> bool:
    head = (title or "") + "\n" + (text or "")[:1200]
    for m in FUTURE_YEAR_RE.finditer(head):
        if int(m.group(1)) >= pub_year + 2:
            return True
    for m in re.finditer(r"\b(202[0-9])\b", title or ""):
        if int(m.group(1)) >= pub_year + 2:
            return True
    return False


def get_host(url: str) -> str:
    try:
        h = urlparse(url).netloc.lower()
        return h[4:] if h.startswith("www.") else h
    except Exception:
        return url


def clean_body(text: str) -> str:
    if not text:
        return ""
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    t = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", t)
    t = re.sub(r"https?://\S+", " ", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def extract_heading_tokens(text: str) -> set:
    headings = re.findall(r"^#{1,4}\s+(.+)$", text or "", flags=re.MULTILINE)
    tokens = set()
    stop = {
        "the", "and", "for", "with", "your", "how", "what", "why", "are", "you",
        "from", "that", "this", "into", "about", "best", "top", "guide", "more",
    }
    for h in headings[:15]:
        for w in re.findall(r"[a-z]{3,}", h.lower()):
            if w not in stop:
                tokens.add(w)
    return tokens


def vendi_score(X: np.ndarray) -> float:
    k = X.shape[0]
    if k <= 1:
        return float(k)
    G = (X @ X.T) / k
    eigvals = np.linalg.eigvalsh(G)
    eigvals = eigvals[eigvals > 1e-12]
    return float(np.exp(-np.sum(eigvals * np.log(eigvals))))


def mean_pairwise_cosine(X: np.ndarray) -> float:
    k = X.shape[0]
    if k <= 1:
        return 1.0
    G = X @ X.T
    return float((np.sum(G) - np.trace(G)) / (k * (k - 1)))


def gzip_redundancy(chunks: list[str]) -> float:
    ind = sum(len(gzip.compress(c.encode("utf-8"), compresslevel=6)) for c in chunks)
    if ind == 0:
        return 1.0
    joint = len(gzip.compress("\n\n".join(chunks).encode("utf-8"), compresslevel=6))
    return float(joint / ind)


def llm_marker_rate(chunks: list[str]) -> float:
    words = 0
    hits = 0
    for c in chunks:
        words += len(c.split())
        hits += len(LLM_REGEX.findall(c))
    return float(1000.0 * hits / max(words, 1))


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


def load_jsonl_dedup(path: Path, key_fn) -> list[dict]:
    records = {}
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("error"):
                continue
            records[key_fn(rec)] = rec
    return list(records.values())


def prepare_corpus(cells: list[dict], cell_key_fn, dedup_by_url_fn):
    """Flatten valid documents and track hygiene statistics per cell."""
    docs = []
    cell_raw_idxs = {}
    cell_clean_idxs = {}
    hygiene = []

    for c in cells:
        ckey = cell_key_fn(c)
        year = c["year"]
        by_url = dedup_by_url_fn(c)
        seen_raw, seen_clean = set(), set()
        raw_idxs, clean_idxs = [], []
        n_total = len(c.get("results", []))
        n_short = 0
        n_evergreen = 0

        for r in c.get("results", []):
            url = r.get("url", "")
            host = get_host(url)
            dkey = url.split("?")[0] if by_url else host
            body = clean_body(r.get("text", ""))
            if len(body) < 600:
                n_short += 1
                continue
            ov = is_evergreen_overwritten(r.get("title", ""), r.get("text", ""), year)
            if ov:
                n_evergreen += 1
            excerpt = body[150:1650] if len(body) > 1650 else body[:1500]
            snippet = re.sub(r"\s+", " ", excerpt[:240]).strip()
            idx = len(docs)
            docs.append({
                "cell_key": ckey,
                "url": url,
                "host": host,
                "title": (r.get("title") or "").strip()[:160],
                "publishedDate": (r.get("publishedDate") or "")[:10],
                "overwritten": ov,
                "excerpt": excerpt,
                "snippet": snippet,
                "heading_tokens": extract_heading_tokens(r.get("text", "")),
            })
            if dkey not in seen_raw:
                seen_raw.add(dkey)
                raw_idxs.append(idx)
            if not ov and dkey not in seen_clean:
                seen_clean.add(dkey)
                clean_idxs.append(idx)

        cell_raw_idxs[ckey] = raw_idxs
        cell_clean_idxs[ckey] = clean_idxs
        hygiene.append({
            "cell_key": str(ckey),
            "domain": c.get("domain", c.get("group", "")),
            "year": year,
            "n_total": n_total,
            "n_short": n_short,
            "n_evergreen": n_evergreen,
            "evergreen_rate": n_evergreen / max(n_total - n_short, 1),
            "n_unique_raw": len(raw_idxs),
            "n_unique_filtered": len(clean_idxs),
        })

    return docs, cell_raw_idxs, cell_clean_idxs, pd.DataFrame(hygiene)


def embed_texts(model: TextEmbedding, texts: list[str], batch_size: int = 128) -> np.ndarray:
    arr = np.array(list(model.embed(texts, batch_size=batch_size)), dtype=np.float32)
    arr /= np.clip(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12, None)
    return arr


def compute_cell_metrics(
    cells: list[dict],
    cell_key_fn,
    docs: list[dict],
    embs: np.ndarray,
    q_embs: dict[str, np.ndarray],
    cell_idxs_map: dict,
    K: int = 15,
    B: int = 20,
    compute_tfidf: bool = True,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for c in cells:
        ckey = cell_key_fn(c)
        idxs = cell_idxs_map[ckey]
        if len(idxs) < K:
            continue
        qv = q_embs[c["query"]]
        v_raw, v_orth, q_sim, p_cos, gz, v_tfidf = [], [], [], [], [], []
        n_boot = B if len(idxs) > K else 1
        for _ in range(n_boot):
            sub = rng.choice(idxs, size=K, replace=False) if len(idxs) > K else np.array(idxs)
            X = embs[sub]
            dots = X @ qv
            q_sim.append(float(np.mean(dots)))
            v_raw.append(vendi_score(X))
            X_perp = X - np.outer(dots, qv)
            X_perp /= np.clip(np.linalg.norm(X_perp, axis=1, keepdims=True), 1e-12, None)
            v_orth.append(vendi_score(X_perp))
            p_cos.append(mean_pairwise_cosine(X))
            sub_texts = [docs[i]["excerpt"] for i in sub]
            gz.append(gzip_redundancy(sub_texts))
            if compute_tfidf and len(v_tfidf) < 5:
                try:
                    vec = TfidfVectorizer(max_features=2500, stop_words="english")
                    T = vec.fit_transform(sub_texts).toarray()
                    T /= np.clip(np.linalg.norm(T, axis=1, keepdims=True), 1e-12, None)
                    v_tfidf.append(vendi_score(T))
                except ValueError:
                    pass

        all_texts = [docs[i]["excerpt"] for i in idxs]
        all_heads = [docs[i]["heading_tokens"] for i in idxs]
        row = {
            "year": c["year"],
            "n_docs": len(idxs),
            "vendi_semantic": float(np.mean(v_raw)),
            "vendi_orth": float(np.mean(v_orth)),
            "query_sim": float(np.mean(q_sim)),
            "pairwise_cosine": float(np.mean(p_cos)),
            "gzip_ratio": float(np.mean(gz)),
            "vendi_tfidf": float(np.mean(v_tfidf)) if v_tfidf else float("nan"),
            "heading_jaccard": heading_jaccard(all_heads),
            "llm_markers_per_1k": llm_marker_rate(all_texts),
        }
        for k in ("topic_id", "domain", "period", "quarter", "panel_id", "site", "group"):
            if k in c:
                row[k] = c[k]
        rows.append(row)
    return pd.DataFrame(rows)


def fit_its_fe_clustered(df: pd.DataFrame, entity_col: str, time_col: str, y_col: str, t0: float) -> dict:
    """
    Interrupted Time Series with entity fixed effects (within-transformed) and
    entity-clustered Liang-Zeger sandwich standard errors:
      y_it = alpha_i + b_pre * (t - t0) + b_step * 1[t >= t0] + b_slope * (t - t0)*1[t >= t0] + e_it
    """
    sub = df[[entity_col, time_col, y_col]].dropna().copy()
    sub["t_c"] = sub[time_col] - t0
    sub["post"] = (sub[time_col] >= t0).astype(float)
    sub["post_t"] = sub["t_c"] * sub["post"]

    # Within-entity demeaning (exact entity fixed effects)
    cols = ["t_c", "post", "post_t", y_col]
    means = sub.groupby(entity_col)[cols].transform("mean")
    dm = sub[cols] - means

    X = dm[["t_c", "post", "post_t"]].to_numpy(dtype=np.float64)
    y = dm[y_col].to_numpy(dtype=np.float64)
    n, p = X.shape
    clusters = sub[entity_col].to_numpy()
    unique_clusters = np.unique(clusters)
    G = len(unique_clusters)

    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta

    # Cluster-robust meat matrix with small-sample correction
    meat = np.zeros((p, p), dtype=np.float64)
    for g in unique_clusters:
        mask = clusters == g
        u_g = X[mask].T @ resid[mask]
        meat += np.outer(u_g, u_g)

    dof_corr = (G / max(G - 1, 1)) * ((n - 1) / max(n - G - p, 1))
    cov = dof_corr * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.clip(np.diag(cov), 1e-18, None))
    t_stats = beta / se
    p_vals = 2 * stats.t.sf(np.abs(t_stats), df=max(G - 1, 1))

    # Post-period total slope = b_pre + b_slope
    c_vec = np.array([1.0, 0.0, 1.0])
    post_slope = float(c_vec @ beta)
    post_se = float(np.sqrt(max(c_vec @ cov @ c_vec, 1e-18)))
    post_p = float(2 * stats.t.sf(abs(post_slope / post_se), df=max(G - 1, 1)))

    names = ["pre_slope", "level_step", "slope_change"]
    out = {"n_obs": int(n), "n_clusters": int(G)}
    for i, nm in enumerate(names):
        out[nm] = {"coef": float(beta[i]), "se": float(se[i]), "t": float(t_stats[i]), "p": float(p_vals[i])}
    out["post_slope"] = {"coef": post_slope, "se": post_se, "p": post_p}
    return out


def build_showcase_clouds(
    annual_cells: list[dict],
    annual_docs: list[dict],
    annual_embs: np.ndarray,
    annual_clean_idxs: dict,
    topic_summary: pd.DataFrame,
) -> list[dict]:
    """
    Pick 30 showcase topics (3 per domain: most collapsed, median, most resilient)
    and compute joint 2D PCA coordinates across 2018-2026 so users can scrub the
    year slider and watch the embedding cloud tighten in real time.
    """
    cell_lookup = {(c["topic_id"], c["year"]): c for c in annual_cells}
    showcase_ids = []
    for dom in DOMAINS:
        sub = topic_summary[topic_summary["domain"] == dom].sort_values("vendi_orth_delta")
        if len(sub) < 3:
            continue
        picks = [sub.iloc[0], sub.iloc[len(sub) // 2], sub.iloc[-1]]
        for row in picks:
            showcase_ids.append((row["topic_id"], dom))

    clouds = []
    for tid, dom in showcase_ids:
        all_doc_idxs = []
        year_to_idxs = {}
        query_text = ""
        for yr in range(2018, 2027):
            c = cell_lookup.get((tid, yr))
            if not c:
                continue
            query_text = c["query"]
            idxs = annual_clean_idxs.get((tid, yr), [])[:15]
            year_to_idxs[yr] = idxs
            all_doc_idxs.extend(idxs)

        if len(all_doc_idxs) < 30:
            continue
        X = annual_embs[all_doc_idxs]
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(X)
        # Scale nicely to roughly [-1, 1]
        scale = float(np.percentile(np.abs(coords), 98)) or 1.0
        coords = coords / scale

        idx_to_xy = {doc_idx: (round(float(coords[k, 0]), 4), round(float(coords[k, 1]), 4))
                     for k, doc_idx in enumerate(all_doc_idxs)}

        years_payload = {}
        for yr, idxs in year_to_idxs.items():
            pts = []
            for doc_idx in idxs:
                d = annual_docs[doc_idx]
                x, y = idx_to_xy[doc_idx]
                pts.append({
                    "x": x,
                    "y": y,
                    "t": d["title"][:110],
                    "h": d["host"],
                    "u": d["url"],
                    "d": d["publishedDate"],
                    "s": d["snippet"][:180],
                })
            years_payload[str(yr)] = pts

        trow = topic_summary[topic_summary["topic_id"] == tid].iloc[0]
        clouds.append({
            "topic_id": tid,
            "domain": dom,
            "domain_label": DOMAINS[dom],
            "query": query_text,
            "vendi_pre": round(float(trow["vendi_pre"]), 2),
            "vendi_post": round(float(trow["vendi_post"]), 2),
            "vendi_orth_pre": round(float(trow["vendi_orth_pre"]), 2),
            "vendi_orth_post": round(float(trow["vendi_orth_post"]), 2),
            "vendi_orth_delta": round(float(trow["vendi_orth_delta"]), 2),
            "gzip_delta": round(float(trow["gzip_delta"]), 4),
            "llm_mult": round(float(trow["llm_mult"]), 2),
            "var_explained": [round(float(v), 3) for v in pca.explained_variance_ratio_],
            "years": years_payload,
        })
    return clouds


def main():
    t0 = time.time()
    print("Loading pre-ChatGPT embedding model: sentence-transformers/all-MiniLM-L6-v2 (2021)...", flush=True)
    model_minilm = TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # 1. ANNUAL CORPUS
    print("\n[1/4] Processing Annual Corpus (300 topics x 9 years)...", flush=True)
    annual_cells = load_jsonl_dedup(DATA_DIR / "annual_raw.jsonl", lambda r: (r["topic_id"], r["year"]))
    print(f"  Loaded {len(annual_cells)} annual cells", flush=True)
    annual_docs, annual_raw_idxs, annual_clean_idxs, hyg_annual = prepare_corpus(
        annual_cells,
        cell_key_fn=lambda c: (c["topic_id"], c["year"]),
        dedup_by_url_fn=lambda c: c["domain"].startswith("academic_"),
    )
    print(f"  Embedding {len(annual_docs)} annual excerpts...", flush=True)
    annual_embs = embed_texts(model_minilm, [d["excerpt"] for d in annual_docs])
    annual_queries = sorted(set(c["query"] for c in annual_cells))
    annual_q_embs = dict(zip(annual_queries, embed_texts(model_minilm, annual_queries)))

    annual_df = compute_cell_metrics(
        annual_cells,
        cell_key_fn=lambda c: (c["topic_id"], c["year"]),
        docs=annual_docs,
        embs=annual_embs,
        q_embs=annual_q_embs,
        cell_idxs_map=annual_clean_idxs,
        K=15,
        B=20,
        compute_tfidf=True,
    )
    annual_raw_df = compute_cell_metrics(
        annual_cells,
        cell_key_fn=lambda c: (c["topic_id"], c["year"]),
        docs=annual_docs,
        embs=annual_embs,
        q_embs=annual_q_embs,
        cell_idxs_map=annual_raw_idxs,
        K=15,
        B=10,
        compute_tfidf=False,
    )
    annual_df.to_csv(RES_DIR / "annual_metrics.csv", index=False)
    annual_raw_df.to_csv(RES_DIR / "annual_metrics_raw.csv", index=False)
    hyg_annual.to_csv(RES_DIR / "hygiene_summary.csv", index=False)
    print(f"  Annual metrics complete: {len(annual_df)} cells with k=15 ({time.time()-t0:.1f}s)", flush=True)

    # 2. CROSS-MODEL ROBUSTNESS CHECK (BAAI/bge-small-en-v1.5 on 50-topic stratified sample)
    print("\n[2/4] Cross-model robustness check (BAAI/bge-small-en-v1.5 on 50 topics)...", flush=True)
    bge_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    sample_tids = set()
    for dom in DOMAINS:
        dom_tids = sorted(set(c["topic_id"] for c in annual_cells if c["domain"] == dom))[:5]
        sample_tids.update(dom_tids)
    bge_cells = [c for c in annual_cells if c["topic_id"] in sample_tids]
    bge_doc_idxs = sorted({i for c in bge_cells for i in annual_clean_idxs[(c["topic_id"], c["year"])]})
    bge_idx_map = {orig: new for new, orig in enumerate(bge_doc_idxs)}
    bge_embs = embed_texts(bge_model, [annual_docs[i]["excerpt"] for i in bge_doc_idxs])
    bge_queries = sorted(set(c["query"] for c in bge_cells))
    bge_q_embs = dict(zip(bge_queries, embed_texts(bge_model, bge_queries)))

    bge_remapped_idxs = {
        (c["topic_id"], c["year"]): [bge_idx_map[i] for i in annual_clean_idxs[(c["topic_id"], c["year"])]]
        for c in bge_cells
    }
    bge_docs_sub = [annual_docs[i] for i in bge_doc_idxs]
    bge_df = compute_cell_metrics(
        bge_cells,
        cell_key_fn=lambda c: (c["topic_id"], c["year"]),
        docs=bge_docs_sub,
        embs=bge_embs,
        q_embs=bge_q_embs,
        cell_idxs_map=bge_remapped_idxs,
        K=15,
        B=15,
        compute_tfidf=False,
    )
    bge_df.to_csv(RES_DIR / "bge_robustness_metrics.csv", index=False)
    merged_bge = annual_df.merge(bge_df, on=["topic_id", "year"], suffixes=("_minilm", "_bge"))
    bge_r, bge_p = stats.pearsonr(merged_bge["vendi_orth_minilm"], merged_bge["vendi_orth_bge"])
    print(f"  BGE vs MiniLM Orthogonal Vendi correlation: r={bge_r:.4f} (p={bge_p:.2e}, n={len(merged_bge)})", flush=True)

    # 3. QUARTERLY EVENT-STUDY
    print("\n[3/4] Processing Quarterly Event-Study (40 topics x 24 quarters)...", flush=True)
    q_cells = load_jsonl_dedup(DATA_DIR / "quarterly_raw.jsonl", lambda r: (r["topic_id"], r["period"]))
    print(f"  Loaded {len(q_cells)} quarterly cells", flush=True)
    q_docs, _, q_clean_idxs, _ = prepare_corpus(
        q_cells,
        cell_key_fn=lambda c: (c["topic_id"], c["period"]),
        dedup_by_url_fn=lambda c: c["domain"].startswith("academic_"),
    )
    q_embs_docs = embed_texts(model_minilm, [d["excerpt"] for d in q_docs])
    q_queries = sorted(set(c["query"] for c in q_cells))
    q_embs_queries = dict(zip(q_queries, embed_texts(model_minilm, q_queries)))

    q_df = compute_cell_metrics(
        q_cells,
        cell_key_fn=lambda c: (c["topic_id"], c["period"]),
        docs=q_docs,
        embs=q_embs_docs,
        q_embs=q_embs_queries,
        cell_idxs_map=q_clean_idxs,
        K=12,
        B=15,
        compute_tfidf=False,
    )
    q_df["q_index"] = (q_df["year"] - 2021) * 4 + (q_df["quarter"] - 1)  # 0 = 2021-Q1, 8 = 2023-Q1
    q_df.to_csv(RES_DIR / "quarterly_metrics.csv", index=False)
    print(f"  Quarterly metrics complete: {len(q_df)} cells with k=12", flush=True)

    # 4. FIXED-PUBLICATION PANEL
    print("\n[4/4] Processing Fixed-Publication Panel (15 sites x 9 years)...", flush=True)
    p_cells = load_jsonl_dedup(DATA_DIR / "panel_raw.jsonl", lambda r: (r["panel_id"], r["year"]))
    p_docs, _, p_clean_idxs, _ = prepare_corpus(
        p_cells,
        cell_key_fn=lambda c: (c["panel_id"], c["year"]),
        dedup_by_url_fn=lambda c: True,  # Same site, so dedupe by URL
    )
    p_embs_docs = embed_texts(model_minilm, [d["excerpt"] for d in p_docs])
    p_queries = sorted(set(c["query"] for c in p_cells))
    p_embs_queries = dict(zip(p_queries, embed_texts(model_minilm, p_queries)))

    p_df = compute_cell_metrics(
        p_cells,
        cell_key_fn=lambda c: (c["panel_id"], c["year"]),
        docs=p_docs,
        embs=p_embs_docs,
        q_embs=p_embs_queries,
        cell_idxs_map=p_clean_idxs,
        K=15,
        B=20,
        compute_tfidf=False,
    )
    p_df.to_csv(RES_DIR / "panel_metrics.csv", index=False)
    print(f"  Fixed-panel metrics complete: {len(p_df)} cells with k=15", flush=True)

    # 5. FORMAL STATISTICAL TESTS & SUMMARIES
    print("\n=== COMPUTING ITS REGRESSIONS & SUMMARIES ===", flush=True)
    annual_df["era"] = np.where(annual_df["year"] <= 2022, "pre", "post")
    annual_df["is_academic"] = annual_df["domain"].str.startswith("academic_")

    its_results = {}
    its_results["all_non_academic_orth"] = fit_its_fe_clustered(
        annual_df[~annual_df["is_academic"]], "topic_id", "year", "vendi_orth", t0=2023.0
    )
    its_results["all_non_academic_raw"] = fit_its_fe_clustered(
        annual_df[~annual_df["is_academic"]], "topic_id", "year", "vendi_semantic", t0=2023.0
    )
    its_results["all_non_academic_gzip"] = fit_its_fe_clustered(
        annual_df[~annual_df["is_academic"]], "topic_id", "year", "gzip_ratio", t0=2023.0
    )
    its_results["all_academic_orth"] = fit_its_fe_clustered(
        annual_df[annual_df["is_academic"]], "topic_id", "year", "vendi_orth", t0=2023.0
    )
    its_results["quarterly_non_academic_orth"] = fit_its_fe_clustered(
        q_df[~q_df["domain"].str.startswith("academic_")], "topic_id", "q_index", "vendi_orth", t0=8.0
    )
    its_results["quarterly_academic_orth"] = fit_its_fe_clustered(
        q_df[q_df["domain"].str.startswith("academic_")], "topic_id", "q_index", "vendi_orth", t0=8.0
    )

    domain_summary_rows = []
    for dom, label in DOMAINS.items():
        g = annual_df[annual_df["domain"] == dom]
        pre = g[g["era"] == "pre"]
        post = g[g["era"] == "post"]
        # Paired topic-level test (each topic's post mean minus pre mean)
        t_pre = pre.groupby("topic_id")[["vendi_semantic", "vendi_orth", "gzip_ratio", "llm_markers_per_1k", "heading_jaccard"]].mean()
        t_post = post.groupby("topic_id")[["vendi_semantic", "vendi_orth", "gzip_ratio", "llm_markers_per_1k", "heading_jaccard"]].mean()
        paired = t_post.join(t_pre, lsuffix="_post", rsuffix="_pre", how="inner")
        _, p_orth = stats.ttest_rel(paired["vendi_orth_post"], paired["vendi_orth_pre"])
        _, p_raw = stats.ttest_rel(paired["vendi_semantic_post"], paired["vendi_semantic_pre"])
        _, p_gz = stats.ttest_rel(paired["gzip_ratio_post"], paired["gzip_ratio_pre"])
        its_dom = fit_its_fe_clustered(g, "topic_id", "year", "vendi_orth", t0=2023.0)

        ev_pre = hyg_annual[(hyg_annual["domain"] == dom) & (hyg_annual["year"] <= 2022)]["evergreen_rate"].mean()
        v2022 = g[g["year"] == 2022]["vendi_orth"].mean()
        v2026 = g[g["year"] == 2026]["vendi_orth"].mean()

        domain_summary_rows.append({
            "domain": dom,
            "label": label,
            "n_topics": int(len(paired)),
            "vendi_pre": float(paired["vendi_semantic_pre"].mean()),
            "vendi_post": float(paired["vendi_semantic_post"].mean()),
            "vendi_delta": float((paired["vendi_semantic_post"] - paired["vendi_semantic_pre"]).mean()),
            "vendi_pct": float(100.0 * (paired["vendi_semantic_post"] - paired["vendi_semantic_pre"]).mean() / paired["vendi_semantic_pre"].mean()),
            "vendi_p": float(p_raw),
            "vendi_orth_pre": float(paired["vendi_orth_pre"].mean()),
            "vendi_orth_post": float(paired["vendi_orth_post"].mean()),
            "vendi_orth_delta": float((paired["vendi_orth_post"] - paired["vendi_orth_pre"]).mean()),
            "vendi_orth_pct": float(100.0 * (paired["vendi_orth_post"] - paired["vendi_orth_pre"]).mean() / paired["vendi_orth_pre"].mean()),
            "vendi_orth_2022_to_2026_pct": float(100.0 * (v2026 - v2022) / v2022),
            "vendi_orth_p": float(p_orth),
            "gzip_pre": float(paired["gzip_ratio_pre"].mean()),
            "gzip_post": float(paired["gzip_ratio_post"].mean()),
            "gzip_delta": float((paired["gzip_ratio_post"] - paired["gzip_ratio_pre"]).mean()),
            "gzip_p": float(p_gz),
            "llm_pre": float(paired["llm_markers_per_1k_pre"].mean()),
            "llm_post": float(paired["llm_markers_per_1k_post"].mean()),
            "llm_mult": float(paired["llm_markers_per_1k_post"].mean() / max(paired["llm_markers_per_1k_pre"].mean(), 1e-6)),
            "evergreen_pre_pct": float(100.0 * ev_pre),
            "its_pre_slope": its_dom["pre_slope"]["coef"],
            "its_post_slope": its_dom["post_slope"]["coef"],
            "its_slope_change_p": its_dom["slope_change"]["p"],
            "pct_topics_declined": float(100.0 * (paired["vendi_orth_post"] < paired["vendi_orth_pre"]).mean()),
        })

    dom_sum_df = pd.DataFrame(domain_summary_rows).sort_values("vendi_orth_pct")
    print("\n=== DOMAIN COLLAPSE INDEX (SORTED BY ORTHOGONAL VENDI % DROP) ===")
    print(dom_sum_df[["domain", "vendi_orth_pre", "vendi_orth_post", "vendi_orth_pct", "vendi_orth_2022_to_2026_pct", "vendi_orth_p", "gzip_delta", "llm_mult", "pct_topics_declined"]].round(3).to_string(index=False))

    print("\n=== INTERRUPTED TIME SERIES (TOPIC FE, CLUSTERED SE) ===")
    for k, v in its_results.items():
        print(
            f"  {k:30s} | pre_slope={v['pre_slope']['coef']:+.4f} (p={v['pre_slope']['p']:.3f}) | "
            f"post_slope={v['post_slope']['coef']:+.4f} (p={v['post_slope']['p']:.4f}) | "
            f"slope_chg_p={v['slope_change']['p']:.4f}"
        )

    # Per-topic summary
    topic_rows = []
    for (dom, tid), g in annual_df.groupby(["domain", "topic_id"]):
        pre = g[g["era"] == "pre"]
        post = g[g["era"] == "post"]
        if len(pre) < 3 or len(post) < 3:
            continue
        yr_map = {int(r["year"]): round(float(r["vendi_orth"]), 3) for _, r in g.iterrows()}
        v_pre = float(pre["vendi_semantic"].mean())
        v_post = float(post["vendi_semantic"].mean())
        vo_pre = float(pre["vendi_orth"].mean())
        vo_post = float(post["vendi_orth"].mean())
        gz_pre = float(pre["gzip_ratio"].mean())
        gz_post = float(post["gzip_ratio"].mean())
        lm_pre = float(pre["llm_markers_per_1k"].mean())
        lm_post = float(post["llm_markers_per_1k"].mean())
        query = next(c["query"] for c in annual_cells if c["topic_id"] == tid)
        topic_rows.append({
            "topic_id": tid,
            "domain": dom,
            "domain_label": DOMAINS[dom],
            "query": query,
            "vendi_pre": v_pre,
            "vendi_post": v_post,
            "vendi_delta": v_post - v_pre,
            "vendi_orth_pre": vo_pre,
            "vendi_orth_post": vo_post,
            "vendi_orth_delta": vo_post - vo_pre,
            "vendi_orth_pct": 100.0 * (vo_post - vo_pre) / vo_pre,
            "gzip_delta": gz_post - gz_pre,
            "llm_pre": lm_pre,
            "llm_post": lm_post,
            "llm_mult": lm_post / max(lm_pre, 0.02),
            "yearly_orth": yr_map,
        })
    topic_sum_df = pd.DataFrame(topic_rows).sort_values("vendi_orth_pct")
    topic_sum_df.to_csv(RES_DIR / "topic_summary.csv", index=False)

    # Fixed-panel summary
    p_df["era"] = np.where(p_df["year"] <= 2022, "pre", "post")
    panel_rows = []
    for pid, g in p_df.groupby("panel_id"):
        pre = g[g["era"] == "pre"]
        post = g[g["era"] == "post"]
        if len(pre) < 2 or len(post) < 2:
            continue
        panel_rows.append({
            "panel_id": pid,
            "site": g["site"].iloc[0],
            "group": g["group"].iloc[0],
            "vendi_orth_pre": float(pre["vendi_orth"].mean()),
            "vendi_orth_post": float(post["vendi_orth"].mean()),
            "vendi_orth_pct": float(100.0 * (post["vendi_orth"].mean() - pre["vendi_orth"].mean()) / pre["vendi_orth"].mean()),
            "gzip_delta": float(post["gzip_ratio"].mean() - pre["gzip_ratio"].mean()),
            "llm_mult": float(post["llm_markers_per_1k"].mean() / max(pre["llm_markers_per_1k"].mean(), 0.02)),
            "yearly_orth": {int(r["year"]): round(float(r["vendi_orth"]), 3) for _, r in g.iterrows()},
        })
    panel_sum_df = pd.DataFrame(panel_rows).sort_values("vendi_orth_pct")
    print("\n=== FIXED-PUBLICATION LONGITUDINAL PANEL (SAME SITE 2018-22 vs 2023-26) ===")
    print(panel_sum_df[["site", "group", "vendi_orth_pre", "vendi_orth_post", "vendi_orth_pct", "gzip_delta", "llm_mult"]].round(3).to_string(index=False))

    # Build annual & quarterly series for explorer JSON
    annual_series = {}
    for dom in DOMAINS:
        g = annual_df[annual_df["domain"] == dom]
        pts = []
        for yr in range(2018, 2027):
            s = g[g["year"] == yr]
            if len(s) == 0:
                continue
            pts.append({
                "year": yr,
                "vendi_orth": round(float(s["vendi_orth"].mean()), 3),
                "vendi_orth_se": round(float(s["vendi_orth"].std(ddof=1) / np.sqrt(len(s))), 3),
                "vendi_semantic": round(float(s["vendi_semantic"].mean()), 3),
                "gzip_ratio": round(float(s["gzip_ratio"].mean()), 4),
                "llm_markers": round(float(s["llm_markers_per_1k"].mean()), 3),
                "query_sim": round(float(s["query_sim"].mean()), 3),
            })
        annual_series[dom] = pts

    # Quarterly grouped series (Non-academic Web vs High-SEO/Tech vs Academic)
    q_df["bucket"] = np.where(
        q_df["domain"].str.startswith("academic_"),
        "academic",
        np.where(
            q_df["domain"].isin(["commercial_seo", "health_wellness", "marketing_sales", "tech_coding"]),
            "high_seo_tech",
            "other_web",
        ),
    )
    quarterly_series = {}
    for bkt in ["high_seo_tech", "other_web", "academic"]:
        g = q_df[q_df["bucket"] == bkt]
        pts = []
        for yr in range(2021, 2027):
            for q in range(1, 5):
                per = f"{yr}-Q{q}"
                s = g[g["period"] == per]
                if len(s) == 0:
                    continue
                pts.append({
                    "period": per,
                    "q_index": (yr - 2021) * 4 + (q - 1),
                    "vendi_orth": round(float(s["vendi_orth"].mean()), 3),
                    "vendi_orth_se": round(float(s["vendi_orth"].std(ddof=1) / np.sqrt(len(s))), 3),
                    "vendi_semantic": round(float(s["vendi_semantic"].mean()), 3),
                    "gzip_ratio": round(float(s["gzip_ratio"].mean()), 4),
                    "llm_markers": round(float(s["llm_markers_per_1k"].mean()), 3),
                })
        quarterly_series[bkt] = pts

    # Showcase 2D embedding clouds (30 topics)
    print("\nBuilding 30 showcase 2D embedding clouds for interactive explorer...", flush=True)
    clouds = build_showcase_clouds(annual_cells, annual_docs, annual_embs, annual_clean_idxs, topic_sum_df)

    stats_payload = {
        "corpus": {
            "annual_cells": int(len(annual_cells)),
            "annual_docs_total": int(len(annual_docs)),
            "annual_cells_k15": int(len(annual_df)),
            "quarterly_cells": int(len(q_cells)),
            "quarterly_docs_total": int(len(q_docs)),
            "panel_cells": int(len(p_cells)),
            "panel_docs_total": int(len(p_docs)),
            "total_docs_analyzed": int(len(annual_docs) + len(q_docs) + len(p_docs)),
        },
        "robustness": {
            "bge_vs_minilm_r": round(float(bge_r), 4),
            "bge_vs_minilm_p": float(bge_p),
            "bge_n_cells": int(len(merged_bge)),
            "evergreen_seo_pre_pct": round(float(100.0 * hyg_annual[(hyg_annual["domain"] == "commercial_seo") & (hyg_annual["year"] <= 2022)]["evergreen_rate"].mean()), 2),
        },
        "its": its_results,
        "domains": dom_sum_df.to_dict(orient="records"),
        "panel": panel_sum_df.to_dict(orient="records"),
    }
    (RES_DIR / "stats_summary.json").write_text(json.dumps(stats_payload, indent=2))

    explorer_payload = {
        "meta": stats_payload["corpus"],
        "robustness": stats_payload["robustness"],
        "its": its_results,
        "domains": dom_sum_df.to_dict(orient="records"),
        "annual_series": annual_series,
        "quarterly_series": quarterly_series,
        "panel": panel_sum_df.to_dict(orient="records"),
        "topics": topic_sum_df.to_dict(orient="records"),
        "clouds": clouds,
    }
    (SITE_DATA_DIR / "explorer_data.json").write_text(json.dumps(explorer_payload))
    size_mb = (SITE_DATA_DIR / "explorer_data.json").stat().st_size / (1024 * 1024)
    print(f"\nExported explorer_data.json ({size_mb:.2f} MB) and stats_summary.json. Total time: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
