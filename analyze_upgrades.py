"""
Analyzes the three new upgrade corpora and merges everything into
results/stats_summary.json and site/data/explorer_data.json:
  1. 120-topic Quarterly Event-Study (reuses existing 40 topics from quarterly_metrics.csv,
     embeds only the 80 new topics for speed)
  2. 60-topic Non-Neural Keyword Control (type="keyword", BM25)
  3. 400-seed findSimilar Clone-Density (2019 vs 2025 cross-site near-clones)
  4. Merges claim_decomposition.json and forensic_cases.json
"""

import json
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from fastembed import TextEmbedding
from scipy import stats

from analyze_full import (
    clean_body,
    compute_cell_metrics,
    embed_texts,
    fit_its_fe_clustered,
    is_evergreen_overwritten,
    load_jsonl_dedup,
    prepare_corpus,
)
from taxonomy import DOMAINS

ROOT = Path("/home/ubuntu/repos/web-semantic-collapse")
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
SITE_DATA = ROOT / "site" / "data" / "explorer_data.json"


def analyze_keyword_control(model: TextEmbedding) -> dict:
    print("\n[1/3] Analyzing Non-Neural Keyword Control (type='keyword', 60 topics x 9 yrs)...", flush=True)
    cells = load_jsonl_dedup(DATA_DIR / "keyword_raw.jsonl", lambda r: (r["topic_id"], r["year"]))
    docs, _, clean_idxs, _ = prepare_corpus(
        cells,
        cell_key_fn=lambda c: (c["topic_id"], c["year"]),
        dedup_by_url_fn=lambda c: c["domain"].startswith("academic_"),
    )
    print(f"  Embedding {len(docs)} keyword-search excerpts...", flush=True)
    embs = embed_texts(model, [d["excerpt"] for d in docs])
    queries = sorted(set(c["query"] for c in cells))
    q_embs = dict(zip(queries, embed_texts(model, queries)))

    # Keyword search returns fewer results per cell (~7 average), so use K=5
    kw_df = compute_cell_metrics(
        cells,
        cell_key_fn=lambda c: (c["topic_id"], c["year"]),
        docs=docs,
        embs=embs,
        q_embs=q_embs,
        cell_idxs_map=clean_idxs,
        K=5,
        B=15,
        compute_tfidf=False,
    )
    kw_df.to_csv(RES_DIR / "keyword_control_metrics.csv", index=False)
    kw_df["era"] = np.where(kw_df["year"] <= 2022, "pre", "post")
    kw_df["is_academic"] = kw_df["domain"].str.startswith("academic_")

    web = kw_df[~kw_df["is_academic"]]
    acad = kw_df[kw_df["is_academic"]]

    def paired_shift(sub):
        pre = sub[sub["era"] == "pre"].groupby("topic_id")[["vendi_orth", "vendi_semantic", "gzip_ratio"]].mean()
        post = sub[sub["era"] == "post"].groupby("topic_id")[["vendi_orth", "vendi_semantic", "gzip_ratio"]].mean()
        p = post.join(pre, lsuffix="_post", rsuffix="_pre", how="inner")
        if len(p) < 3:
            return {"n_topics": int(len(p)), "orth_pct": 0.0, "orth_p": 1.0, "gzip_delta": 0.0}
        _, pv = stats.ttest_rel(p["vendi_orth_post"], p["vendi_orth_pre"])
        _, pg = stats.ttest_rel(p["gzip_ratio_post"], p["gzip_ratio_pre"])
        return {
            "n_topics": int(len(p)),
            "orth_pre": round(float(p["vendi_orth_pre"].mean()), 3),
            "orth_post": round(float(p["vendi_orth_post"].mean()), 3),
            "orth_pct": round(float(100.0 * (p["vendi_orth_post"] - p["vendi_orth_pre"]).mean() / p["vendi_orth_pre"].mean()), 2),
            "orth_p": float(pv),
            "gzip_delta": round(float((p["gzip_ratio_post"] - p["gzip_ratio_pre"]).mean()), 4),
            "gzip_p": float(pg),
        }

    its_kw_web = fit_its_fe_clustered(web, "topic_id", "year", "vendi_orth", t0=2023.0) if len(web) > 20 else {}
    res = {
        "n_cells_k5": int(len(kw_df)),
        "n_docs": int(len(docs)),
        "web": paired_shift(web),
        "academic": paired_shift(acad),
        "its_web": its_kw_web,
    }
    print(f"  Keyword Control Web (k=5, n={res['web']['n_topics']} topics): Orth Vendi {res['web']['orth_pct']:+.2f}% (p={res['web']['orth_p']:.4f}), gzip {res['web']['gzip_delta']:+.4f}", flush=True)
    print(f"  Keyword Control Academic (n={res['academic']['n_topics']} topics): Orth Vendi {res['academic']['orth_pct']:+.2f}% (p={res['academic']['orth_p']:.4f})", flush=True)
    return res


def analyze_clone_density(model: TextEmbedding) -> dict:
    print("\n[2/3] Analyzing findSimilar Clone-Density (400 seeds: 2019 vs 2025)...", flush=True)
    records = load_jsonl_dedup(DATA_DIR / "clones_raw.jsonl", lambda r: r["seed_id"])

    texts = []
    seed_map = []
    for rec in records:
        seed_idx = len(texts)
        texts.append(rec["seed_excerpt"])
        nb_idxs = []
        seen_hosts = {rec["seed_host"]}
        by_url = rec["domain"].startswith("academic_")
        for r in rec.get("results", []):
            url = r.get("url", "")
            host = urlparse(url).netloc.lower().lstrip("www.")
            if not by_url and host in seen_hosts:
                continue
            body = clean_body(r.get("text", ""))
            if len(body) < 500:
                continue
            if is_evergreen_overwritten(r.get("title", ""), r.get("text", ""), rec["year"]):
                continue
            seen_hosts.add(host)
            excerpt = body[150:1650] if len(body) > 1650 else body[:1500]
            nb_idxs.append(len(texts))
            texts.append(excerpt)
            if len(nb_idxs) >= 10:
                break
        if len(nb_idxs) >= 5:
            seed_map.append((rec, seed_idx, nb_idxs))

    print(f"  Embedding {len(texts)} seed+neighbor excerpts across {len(seed_map)} valid seeds...", flush=True)
    embs = embed_texts(model, texts)

    rows = []
    for rec, s_idx, nb_idxs in seed_map:
        sims = embs[nb_idxs] @ embs[s_idx]
        sims_sorted = np.sort(sims)[::-1]
        rows.append({
            "seed_id": rec["seed_id"],
            "domain": rec["domain"],
            "year": rec["year"],
            "is_academic": rec["domain"].startswith("academic_"),
            "n_neighbors": len(nb_idxs),
            "top5_mean_cos": float(np.mean(sims_sorted[:5])),
            "max_cos": float(sims_sorted[0]),
            "n_clones_75": int(np.sum(sims >= 0.75)),
            "n_clones_80": int(np.sum(sims >= 0.80)),
            "frac_clones_75": float(np.mean(sims >= 0.75)),
            "frac_clones_80": float(np.mean(sims >= 0.80)),
        })

    cdf = pd.DataFrame(rows)
    cdf.to_csv(RES_DIR / "clone_density_metrics.csv", index=False)

    def summarize(sub):
        s19 = sub[sub["year"] == 2019]
        s25 = sub[sub["year"] == 2025]
        _, p_cos = stats.ttest_ind(s25["top5_mean_cos"], s19["top5_mean_cos"], equal_var=False)
        _, p_c75 = stats.ttest_ind(s25["n_clones_75"], s19["n_clones_75"], equal_var=False)
        _, p_c80 = stats.ttest_ind(s25["n_clones_80"], s19["n_clones_80"], equal_var=False)
        c75_19, c75_25 = float(s19["n_clones_75"].mean()), float(s25["n_clones_75"].mean())
        c80_19, c80_25 = float(s19["n_clones_80"].mean()), float(s25["n_clones_80"].mean())
        return {
            "n_2019": int(len(s19)),
            "n_2025": int(len(s25)),
            "top5_cos_2019": round(float(s19["top5_mean_cos"].mean()), 4),
            "top5_cos_2025": round(float(s25["top5_mean_cos"].mean()), 4),
            "top5_cos_p": float(p_cos),
            "clones_75_2019": round(c75_19, 3),
            "clones_75_2025": round(c75_25, 3),
            "clones_75_mult": round(c75_25 / max(c75_19, 1e-4), 2),
            "clones_75_p": float(p_c75),
            "clones_80_2019": round(c80_19, 3),
            "clones_80_2025": round(c80_25, 3),
            "clones_80_mult": round(c80_25 / max(c80_19, 1e-4), 2),
            "clones_80_p": float(p_c80),
        }

    dom_rows = []
    for dom in DOMAINS:
        sub = cdf[cdf["domain"] == dom]
        st = summarize(sub)
        dom_rows.append({"domain": dom, **st})

    web_sum = summarize(cdf[~cdf["is_academic"]])
    acad_sum = summarize(cdf[cdf["is_academic"]])
    print(f"  Clone Density Web: top5 cos {web_sum['top5_cos_2019']} -> {web_sum['top5_cos_2025']} (p={web_sum['top5_cos_p']:.4f}) | clones>=0.75: {web_sum['clones_75_2019']} -> {web_sum['clones_75_2025']} ({web_sum['clones_75_mult']}x, p={web_sum['clones_75_p']:.4f}) | clones>=0.80: {web_sum['clones_80_mult']}x", flush=True)
    print(f"  Clone Density Academic: top5 cos {acad_sum['top5_cos_2019']} -> {acad_sum['top5_cos_2025']} (p={acad_sum['top5_cos_p']:.4f}) | clones>=0.75: {acad_sum['clones_75_mult']}x", flush=True)
    return {"web": web_sum, "academic": acad_sum, "by_domain": dom_rows, "n_docs": int(len(texts))}


def analyze_quarterly_120(model: TextEmbedding) -> tuple[pd.DataFrame, dict, dict, int]:
    print("\n[3/3] Expanding Quarterly Event-Study to 120 topics x 24 quarters...", flush=True)
    existing_df = pd.read_csv(RES_DIR / "quarterly_metrics.csv")
    existing_keys = set(zip(existing_df["topic_id"], existing_df["period"]))

    all_q_cells = load_jsonl_dedup(DATA_DIR / "quarterly_raw.jsonl", lambda r: (r["topic_id"], r["period"]))
    new_cells = [c for c in all_q_cells if (c["topic_id"], c["period"]) not in existing_keys]
    print(f"  Total quarterly cells={len(all_q_cells)} | already analyzed={len(existing_df)} | new to embed={len(new_cells)}", flush=True)

    new_docs_count = 0
    if new_cells:
        q_docs, _, q_clean_idxs, _ = prepare_corpus(
            new_cells,
            cell_key_fn=lambda c: (c["topic_id"], c["period"]),
            dedup_by_url_fn=lambda c: c["domain"].startswith("academic_"),
        )
        new_docs_count = len(q_docs)
        print(f"  Embedding {len(q_docs)} new quarterly excerpts...", flush=True)
        embs = embed_texts(model, [d["excerpt"] for d in q_docs])
        queries = sorted(set(c["query"] for c in new_cells))
        q_embs = dict(zip(queries, embed_texts(model, queries)))
        new_df = compute_cell_metrics(
            new_cells,
            cell_key_fn=lambda c: (c["topic_id"], c["period"]),
            docs=q_docs,
            embs=embs,
            q_embs=q_embs,
            cell_idxs_map=q_clean_idxs,
            K=12,
            B=15,
            compute_tfidf=False,
        )
        new_df["q_index"] = (new_df["year"] - 2021) * 4 + (new_df["quarter"] - 1)
        q_df = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        q_df = existing_df

    q_df = q_df.drop_duplicates(subset=["topic_id", "period"])
    q_df.to_csv(RES_DIR / "quarterly_metrics.csv", index=False)

    its_web = fit_its_fe_clustered(q_df[~q_df["domain"].str.startswith("academic_")], "topic_id", "q_index", "vendi_orth", t0=8.0)
    its_acad = fit_its_fe_clustered(q_df[q_df["domain"].str.startswith("academic_")], "topic_id", "q_index", "vendi_orth", t0=8.0)
    print(f"  120-topic Quarterly ITS Web: pre={its_web['pre_slope']['coef']:+.4f} (p={its_web['pre_slope']['p']:.3f}) | post={its_web['post_slope']['coef']:+.4f} (p={its_web['post_slope']['p']:.2e}) | break_p={its_web['slope_change']['p']:.4f}", flush=True)
    print(f"  120-topic Quarterly ITS Acad: pre={its_acad['pre_slope']['coef']:+.4f} (p={its_acad['pre_slope']['p']:.3f}) | post={its_acad['post_slope']['coef']:+.4f} (p={its_acad['post_slope']['p']:.3f}) | break_p={its_acad['slope_change']['p']:.4f}", flush=True)

    q_df["bucket"] = np.where(
        q_df["domain"].str.startswith("academic_"),
        "academic",
        np.where(
            q_df["domain"].isin(["commercial_seo", "health_wellness", "marketing_sales", "tech_coding"]),
            "high_seo_tech",
            "other_web",
        ),
    )
    q_series = {}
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
        q_series[bkt] = pts

    return q_df, {"quarterly_non_academic_orth": its_web, "quarterly_academic_orth": its_acad}, q_series, new_docs_count


def main():
    t0 = time.time()
    model = TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")

    kw_res = analyze_keyword_control(model)
    clone_res = analyze_clone_density(model)
    q_df, q_its, q_series, new_q_docs = analyze_quarterly_120(model)

    claims_res = json.loads((RES_DIR / "claim_decomposition.json").read_text())
    forensic_res = json.loads((RES_DIR / "forensic_cases.json").read_text())

    # Merge into stats_summary.json and explorer_data.json
    stats_obj = json.loads((RES_DIR / "stats_summary.json").read_text())
    stats_obj["corpus"]["quarterly_cells"] = int(len(q_df))
    stats_obj["corpus"]["quarterly_docs_total"] += int(new_q_docs)
    stats_obj["corpus"]["keyword_docs_total"] = int(kw_res["n_docs"])
    stats_obj["corpus"]["clone_docs_total"] = int(clone_res["n_docs"])
    stats_obj["corpus"]["total_docs_analyzed"] = (
        stats_obj["corpus"]["annual_docs_total"]
        + stats_obj["corpus"]["quarterly_docs_total"]
        + stats_obj["corpus"]["panel_docs_total"]
        + stats_obj["corpus"]["keyword_docs_total"]
        + stats_obj["corpus"]["clone_docs_total"]
    )
    stats_obj["its"].update(q_its)
    stats_obj["keyword_control"] = kw_res
    stats_obj["clone_density"] = clone_res
    stats_obj["claim_decomposition"] = claims_res
    (RES_DIR / "stats_summary.json").write_text(json.dumps(stats_obj, indent=2))

    exp_obj = json.loads(SITE_DATA.read_text())
    exp_obj["meta"] = stats_obj["corpus"]
    exp_obj["its"].update(q_its)
    exp_obj["quarterly_series"] = q_series
    exp_obj["keyword_control"] = kw_res
    exp_obj["clone_density"] = clone_res
    exp_obj["claim_decomposition"] = claims_res
    exp_obj["forensic"] = forensic_res
    SITE_DATA.write_text(json.dumps(exp_obj))

    print(f"\nALL UPGRADE ANALYSES COMPLETE in {time.time()-t0:.1f}s! Total docs analyzed: {stats_obj['corpus']['total_docs_analyzed']:,}", flush=True)


if __name__ == "__main__":
    main()
