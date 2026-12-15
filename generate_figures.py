"""
Generate 4 publication-grade, Twitter-ready figures (300 DPI) from results/.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

ROOT = Path("/home/ubuntu/repos/web-semantic-collapse")
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Editorial styling
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#D4D4D8",
    "axes.linewidth": 0.9,
    "axes.facecolor": "#FFFFFF",
    "figure.facecolor": "#FAF9F6",
    "grid.color": "#E4E4E7",
    "grid.linewidth": 0.7,
    "text.color": "#18181B",
    "axes.labelcolor": "#27272A",
    "xtick.color": "#52525B",
    "ytick.color": "#52525B",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

SHORT_NAMES = {
    "commercial_seo": "Personal Finance SEO",
    "health_wellness": "Health & Wellness",
    "marketing_sales": "Marketing & B2B Sales",
    "tech_coding": "Tech & Coding Tutorials",
    "startup_business": "Startups & Management",
    "news_analysis": "Macro & Policy Analysis",
    "academic_cs_ml": "Academic Papers (CS/ML)",
    "academic_bio_phys": "Academic Papers (Bio/Phys)",
    "food_lifestyle": "Craft, Food & Hobbies",
    "humanities_criticism": "Literary & Film Essays",
}

DOMAIN_COLORS = {
    "commercial_seo": "#C83E2B",
    "health_wellness": "#D95F3B",
    "marketing_sales": "#B83227",
    "tech_coding": "#E07A2F",
    "startup_business": "#C48A2C",
    "news_analysis": "#6B7280",
    "food_lifestyle": "#2E8B7A",
    "humanities_criticism": "#1D6F72",
    "academic_cs_ml": "#2B5B84",
    "academic_bio_phys": "#4A7C9B",
}


def load_data():
    stats = json.loads((RES_DIR / "stats_summary.json").read_text())
    annual = pd.read_csv(RES_DIR / "annual_metrics.csv")
    quarterly = pd.read_csv(RES_DIR / "quarterly_metrics.csv")
    panel = pd.read_csv(RES_DIR / "panel_metrics.csv")
    topics = pd.read_csv(RES_DIR / "topic_summary.csv")
    return stats, annual, quarterly, panel, topics


def fig1_quarterly_hero(stats, quarterly):
    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=300)

    quarterly["bucket"] = np.where(
        quarterly["domain"].str.startswith("academic_"),
        "academic",
        np.where(
            quarterly["domain"].isin(["commercial_seo", "health_wellness", "marketing_sales", "tech_coding"]),
            "high_seo_tech",
            "other_web",
        ),
    )

    series_cfg = [
        ("high_seo_tech", "Commercial SEO, Health, Marketing & Coding", "#C83E2B", 2.8, "o"),
        ("other_web", "Startups, News, Craft & Humanities", "#D9822B", 2.1, "s"),
        ("academic", "Academic Research Papers (arXiv / Journals)", "#2B5B84", 2.6, "^"),
    ]

    periods = sorted(quarterly["period"].unique())
    x_map = {p: i for i, p in enumerate(periods)}

    for bkt, label, color, lw, marker in series_cfg:
        g = quarterly[quarterly["bucket"] == bkt]
        # Normalize each topic to its own 2021-2022 pre-ChatGPT mean (= 100) for clean within-topic % change
        pre_means = g[g["year"] <= 2022].groupby("topic_id")["vendi_orth"].mean()
        g = g.copy()
        g["indexed"] = 100.0 * g["vendi_orth"] / g["topic_id"].map(pre_means)
        g = g.dropna(subset=["indexed"])

        agg = g.groupby("period")["indexed"].agg(["mean", "sem"]).reindex(periods)
        xs = np.arange(len(periods))
        ys = agg["mean"].to_numpy()
        se = agg["sem"].to_numpy()

        ax.plot(xs, ys, color=color, linewidth=lw, marker=marker, markersize=4.5, label=label, zorder=4)
        ax.fill_between(xs, ys - 1.96 * se, ys + 1.96 * se, color=color, alpha=0.12, zorder=2)

    # ChatGPT release vertical line (between 2022-Q4 idx=7 and 2023-Q1 idx=8)
    ax.axvline(7.5, color="#18181B", linestyle="--", linewidth=1.3, alpha=0.8, zorder=3)
    ax.axhline(100.0, color="#71717A", linestyle=":", linewidth=1.0, alpha=0.7, zorder=1)
    ax.text(
        7.75, ax.get_ylim()[1] - 0.8, "ChatGPT released\n(Nov 30, 2022)",
        fontsize=9.5, fontweight="bold", color="#18181B", va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FAF9F6", edgecolor="#D4D4D8", alpha=0.95),
    )

    ax.set_xticks(range(0, len(periods), 2))
    ax.set_xticklabels([periods[i] for i in range(0, len(periods), 2)], rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("Orthogonal Vendi Score (2021–2022 baseline = 100)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle="-", alpha=0.6)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E4E4E7", fontsize=9.5, loc="lower left")

    its_web = stats["its"]["quarterly_non_academic_orth"]
    its_acad = stats["its"]["quarterly_academic_orth"]
    subtitle = (
        f"120 topics × 24 quarters (k=12 unique sources/qtr, 95% CI, 2021 MiniLM). "
        f"Web slope-break p={its_web['slope_change']['p']:.4f} (post p={its_web['post_slope']['p']:.1e}); Academic p={its_acad['post_slope']['p']:.2f}."
    )
    fig.suptitle("Semantic Collapse of the Public Web After ChatGPT (2021–2026)", fontsize=15, fontweight="bold", x=0.06, ha="left", y=0.97)
    ax.set_title(subtitle, fontsize=9.0, color="#52525B", loc="left", pad=10)

    fig.text(
        0.06, 0.015,
        f"Source: {stats['corpus']['total_docs_analyzed']:,} full-text pages via Exa date-bounded neural search | Evergreen overwrites filtered | github.com/arpjw/web-semantic-collapse",
        fontsize=8, color="#71717A",
    )
    plt.tight_layout(rect=[0.03, 0.04, 0.99, 0.92])
    out = FIG_DIR / "fig1_hero_quarterly_event_study.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)


def fig2_style_vs_substance(stats):
    doms = pd.DataFrame(stats["domains"])
    fig, ax = plt.subplots(figsize=(10.5, 6.4), dpi=300)

    ax.axhline(0, color="#71717A", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.axvline(1.0, color="#71717A", linestyle="--", linewidth=1.0, alpha=0.7)

    for _, r in doms.iterrows():
        c = DOMAIN_COLORS.get(r["domain"], "#52525B")
        ax.scatter(
            r["llm_mult"], r["vendi_orth_pct"],
            s=190, color=c, edgecolors="#FFFFFF", linewidth=1.5, zorder=4, alpha=0.92,
        )
        # Smart label offset
        dx, dy = 0.06, 0.18
        if r["domain"] == "academic_bio_phys":
            dy = -0.55
        elif r["domain"] == "marketing_sales":
            dy = -0.55
        ax.annotate(
            SHORT_NAMES[r["domain"]],
            (r["llm_mult"], r["vendi_orth_pct"]),
            xytext=(dx, dy), textcoords="offset points" if False else "data",
            fontsize=9.2, fontweight="bold", color="#18181B",
        )

    # Re-do clean offset labels in points so they never collide
    ax.clear()
    ax.axhline(0, color="#71717A", linestyle="--", linewidth=1.0, alpha=0.7, zorder=1)
    ax.axvline(1.0, color="#71717A", linestyle="--", linewidth=1.0, alpha=0.7, zorder=1)
    ax.grid(True, linestyle="-", alpha=0.55, zorder=0)

    offsets = {
        "academic_cs_ml": (-11, 8),
        "academic_bio_phys": (-11, -12),
        "commercial_seo": (-11, -4),
        "health_wellness": (11, 2),
        "marketing_sales": (-11, -12),
        "tech_coding": (0, 22),
        "startup_business": (11, 0),
        "news_analysis": (-11, -10),
        "food_lifestyle": (12, 4),
        "humanities_criticism": (11, 10),
    }

    for _, r in doms.iterrows():
        c = DOMAIN_COLORS.get(r["domain"], "#52525B")
        ax.scatter(
            r["llm_mult"], r["vendi_orth_pct"],
            s=210, color=c, edgecolors="#FFFFFF", linewidth=1.6, zorder=4, alpha=0.93,
        )
        ox, oy = offsets.get(r["domain"], (10, 5))
        ha = "center" if ox == 0 else ("right" if ox < 0 else "left")
        ax.annotate(
            f"{SHORT_NAMES[r['domain']]}\n({r['vendi_orth_pct']:+.1f}%, {r['llm_mult']:.1f}×)",
            (r["llm_mult"], r["vendi_orth_pct"]),
            xytext=(ox, oy), textcoords="offset points",
            fontsize=8.4, fontweight="bold", color="#18181B", ha=ha, va="center",
        )

    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    ax.set_xlim(min(0.55, xlim[0] - 0.35), xlim[1] + 0.75)
    ax.set_ylim(ylim[0] - 1.8, max(2.2, ylim[1] + 1.4))

    # Subtle quadrant labels
    ax.text(
        ax.get_xlim()[1] - 0.1, ax.get_ylim()[1] - 0.25,
        "SURFACE POLISH ONLY\n(High LLM phrasing, intact idea diversity)",
        ha="right", va="top", fontsize=8.5, color="#2B5B84", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#EFF6FF", edgecolor="#BFDBFE", alpha=0.85),
    )
    ax.text(
        ax.get_xlim()[1] - 0.1, ax.get_ylim()[0] + 0.25,
        "FULL SEMANTIC COLLAPSE\n(High LLM phrasing + shrinking diversity)",
        ha="right", va="bottom", fontsize=8.5, color="#991B1B", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF2F2", edgecolor="#FECACA", alpha=0.85),
    )

    ax.set_xlabel("LLM Lexical Marker Surge (Post-2023 / Pre-2022 Rate Multiplier)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Semantic Diversity Shift (% Change in Orthogonal Vendi Score)", fontsize=10.5, fontweight="bold")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))

    fig.suptitle("Style vs. Substance: Where LLMs Changed Phrasing vs. Collapsed Ideas", fontsize=14.5, fontweight="bold", x=0.06, ha="left", y=0.97)
    ax.set_title("300 topics across 10 domains (2018–2022 vs. 2023–2026). Lower Y = stronger semantic collapse; higher X = more LLM-era vocabulary.", fontsize=9.2, color="#52525B", loc="left", pad=10)
    fig.text(0.06, 0.015, "Source: 91k+ annual full-text pages via Exa | Pre-ChatGPT all-MiniLM-L6-v2 | Evergreen overwrites removed", fontsize=8, color="#71717A")

    plt.tight_layout(rect=[0.03, 0.04, 0.99, 0.92])
    out = FIG_DIR / "fig2_style_vs_substance.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)


def fig3_collapse_leaderboard(stats, topics):
    doms = pd.DataFrame(stats["domains"]).sort_values("vendi_orth_pct", ascending=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 6.5), dpi=300, gridspec_kw={"width_ratios": [1.05, 1.0]})

    # Left: Domain Collapse Index
    y = np.arange(len(doms))
    colors = [DOMAIN_COLORS[d] for d in doms["domain"]]
    ax1.barh(y, doms["vendi_orth_pct"], color=colors, alpha=0.88, height=0.62, zorder=3)
    ax1.axvline(0, color="#18181B", linewidth=1.0, zorder=4)
    ax1.set_yticks(y)
    ax1.set_yticklabels([SHORT_NAMES[d] for d in doms["domain"]], fontsize=9.5, fontweight="bold")
    ax1.invert_yaxis()
    ax1.grid(axis="x", linestyle="-", alpha=0.55, zorder=0)
    ax1.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax1.set_xlabel("Orthogonal Vendi Score Change (2018–22 → 2023–26)", fontsize=9.8, fontweight="bold")
    ax1.set_title("A. Domain Collapse Index (30 topics each)", fontsize=11, fontweight="bold", loc="left", pad=8)

    for i, (_, r) in enumerate(doms.iterrows()):
        p = r["vendi_orth_p"]
        p_str = "p<.001" if p < 0.001 else (f"p={p:.3f}" if p < 0.01 else f"p={p:.2f}")
        val = r["vendi_orth_pct"]
        x_pos = val - 0.35 if val < 0 else val + 0.35
        ha = "right" if val < 0 else "left"
        ax1.text(x_pos, i, f"{val:+.1f}% ({p_str})", va="center", ha=ha, fontsize=8.2, color="#18181B", fontweight="bold")
    ax1.set_xlim(doms["vendi_orth_pct"].min() - 6.8, max(3.5, doms["vendi_orth_pct"].max() + 5.2))

    # Right: Top 8 Most Collapsed vs Top 8 Most Resilient Topics
    top_col = topics.sort_values("vendi_orth_pct").head(8)
    top_res = topics.sort_values("vendi_orth_pct").tail(8)
    both = pd.concat([top_col, top_res])
    y2 = np.arange(len(both))
    c2 = ["#C83E2B" if v < 0 else "#1D7A74" for v in both["vendi_orth_pct"]]
    ax2.barh(y2, both["vendi_orth_pct"], color=c2, alpha=0.86, height=0.65, zorder=3)
    ax2.axvline(0, color="#18181B", linewidth=1.0, zorder=4)
    ax2.axhline(7.5, color="#A1A1AA", linestyle="--", linewidth=0.9)
    labels2 = [f"{r['query'][:36]}…" if len(r["query"]) > 36 else r["query"] for _, r in both.iterrows()]
    ax2.set_yticks(y2)
    ax2.set_yticklabels(labels2, fontsize=8.2)
    ax2.invert_yaxis()
    ax2.grid(axis="x", linestyle="-", alpha=0.55, zorder=0)
    ax2.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax2.set_xlabel("Orthogonal Vendi Score Change (%)", fontsize=9.8, fontweight="bold")
    ax2.set_title("B. Top 8 Collapsed vs. Resilient Topics (n=300)", fontsize=11, fontweight="bold", loc="left", pad=8)

    fig.suptitle("The Web Collapse Index: Which Corners of the Internet Homogenized Most?", fontsize=14.5, fontweight="bold", x=0.04, ha="left", y=0.97)
    fig.text(0.04, 0.015, "Paired within-topic tests across 2018–2022 vs. 2023–2026 | k=15 unique sources per (topic, year), 20 bootstrap draws | github.com/arpjw/web-semantic-collapse", fontsize=8, color="#71717A")

    plt.tight_layout(rect=[0.02, 0.04, 0.99, 0.92])
    out = FIG_DIR / "fig3_collapse_index_leaderboard.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)


def fig4_robustness(stats, annual, panel):
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.2), dpi=300)

    # Panel A: Annual 2018-2026 trajectories (indexed to 2018-2022 = 100)
    ax = axes[0]
    focus = [
        ("commercial_seo", "Personal Finance SEO", "#C83E2B"),
        ("tech_coding", "Tech & Coding", "#E07A2F"),
        ("marketing_sales", "Marketing & B2B", "#881337"),
        ("academic_cs_ml", "Academic CS/ML", "#2B5B84"),
        ("academic_bio_phys", "Academic Bio/Phys", "#60A5FA"),
    ]
    for dom, lbl, col in focus:
        g = annual[annual["domain"] == dom].copy()
        pm = g[g["year"] <= 2022].groupby("topic_id")["vendi_orth"].mean()
        g["idx"] = 100.0 * g["vendi_orth"] / g["topic_id"].map(pm)
        agg = g.groupby("year")["idx"].mean()
        ax.plot(agg.index, agg.values, marker="o", markersize=4, linewidth=2.1, color=col, label=lbl)
    ax.axvline(2022.5, color="#18181B", linestyle="--", linewidth=1.1)
    ax.axhline(100, color="#71717A", linestyle=":", linewidth=0.9)
    ax.set_title("A. 9-Year Annual Pre-Trends (2018–2026)", fontsize=10.5, fontweight="bold", loc="left")
    ax.set_ylabel("Orthogonal Vendi (2018–22 = 100)", fontsize=9.2, fontweight="bold")
    ax.grid(axis="y", alpha=0.55)
    ax.legend(fontsize=7.6, frameon=True, facecolor="#FFFFFF", loc="lower left")

    # Panel B: Model-free gzip redundancy ratio
    ax = axes[1]
    doms = pd.DataFrame(stats["domains"]).sort_values("gzip_delta", ascending=True)
    y = np.arange(len(doms))
    ax.barh(y, doms["gzip_delta"] * 100.0, color=[DOMAIN_COLORS[d] for d in doms["domain"]], alpha=0.88, height=0.62)
    ax.axvline(0, color="#18181B", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT_NAMES[d] for d in doms["domain"]], fontsize=8.2)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.55)
    ax.set_xlabel("Δ Cross-Doc gzip Ratio (pp; lower = more redundant)", fontsize=8.8, fontweight="bold")
    ax.set_title("B. Model-Free Compression Check", fontsize=10.5, fontweight="bold", loc="left")

    # Panel C: Fixed-Publication Panel (same site 2018-22 vs 2023-26)
    ax = axes[2]
    pdf = pd.DataFrame(stats["panel"]).sort_values("vendi_orth_pct", ascending=True)
    y3 = np.arange(len(pdf))
    c3 = ["#C83E2B" if v < 0 else "#1D7A74" for v in pdf["vendi_orth_pct"]]
    ax.barh(y3, pdf["vendi_orth_pct"], color=c3, alpha=0.86, height=0.65)
    ax.axvline(0, color="#18181B", linewidth=1.0)
    ax.set_yticks(y3)
    ax.set_yticklabels(pdf["site"], fontsize=8.2)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.55)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.set_xlabel("Within-Site Orth. Vendi Change (%)", fontsize=8.8, fontweight="bold")
    ax.set_title("C. Fixed-Publication Panel (Same Site)", fontsize=10.5, fontweight="bold", loc="left")

    rob = stats["robustness"]
    fig.suptitle("Robustness: Flat Pre-Trends, Model-Free Compression, and Within-Site Tracking", fontsize=14, fontweight="bold", x=0.04, ha="left", y=0.98)
    fig.text(
        0.04, 0.015,
        f"Cross-model check: BGE-small-en-v1.5 vs. pre-ChatGPT MiniLM r = {rob['bge_vs_minilm_r']:.3f} (n={rob['bge_n_cells']} cells) | Evergreen pre-2023 overwrite rate in commercial SEO: {rob['evergreen_seo_pre_pct']:.1f}% (filtered)",
        fontsize=8.2, color="#52525B",
    )
    plt.tight_layout(rect=[0.02, 0.045, 0.99, 0.93])
    out = FIG_DIR / "fig4_robustness_and_fixed_panel.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)


def fig5_mechanisms_and_controls(stats):
    if "clone_density" not in stats or "claim_decomposition" not in stats or "keyword_control" not in stats:
        print("Skipping fig5 (upgrade stats not yet present)")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.4), dpi=300)

    # Panel A: findSimilar Clone Density (2019 vs 2025)
    ax = axes[0]
    cd = stats["clone_density"]
    labels = ["Public Web\n(8 domains)", "Academic Papers\n(CS/ML + Bio/Phys)"]
    v19 = [cd["web"]["clones_75_2019"], cd["academic"]["clones_75_2019"]]
    v25 = [cd["web"]["clones_75_2025"], cd["academic"]["clones_75_2025"]]
    x = np.arange(len(labels))
    w = 0.34
    ax.bar(x - w / 2, v19, width=w, color="#2B5B84", alpha=0.88, label="2019 (Pre-ChatGPT)")
    ax.bar(x + w / 2, v25, width=w, color="#C83E2B", alpha=0.90, label="2025 (Post-ChatGPT)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.2, fontweight="bold")
    ax.set_ylabel("Cross-Site Near-Clones / Article (cos ≥ 0.75)", fontsize=9.2, fontweight="bold")
    ax.set_title("A. Cross-Site Clone Density (findSimilar)", fontsize=10.5, fontweight="bold", loc="left")
    ax.grid(axis="y", alpha=0.55)
    ax.legend(fontsize=8.2, frameon=True, facecolor="#FFFFFF", loc="upper right")
    ax.set_ylim(0, max(v25) * 1.32)
    ax.text(0 + w / 2, v25[0] + 0.08, f"{cd['web']['clones_75_mult']:.2f}×\n(p<.0001)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#C83E2B")
    ax.text(1 + w / 2, v25[1] + 0.08, f"{cd['academic']['clones_75_mult']:.2f}×\n(p=.74)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#52525B")

    # Panel B: Style-Stripped Claim Decomposition (Ideas vs Prose)
    ax = axes[1]
    clm = stats["claim_decomposition"]
    dom_clm = pd.DataFrame(clm["by_domain"]).sort_values("claims_pct", ascending=True)
    y = np.arange(len(dom_clm))
    ax.barh(y - 0.18, dom_clm["raw_pct"], height=0.34, color="#A1A1AA", alpha=0.85, label="Raw Prose Δ%")
    c_clm = ["#C83E2B" if v < 0 else "#1D7A74" for v in dom_clm["claims_pct"]]
    ax.barh(y + 0.18, dom_clm["claims_pct"], height=0.34, color=c_clm, alpha=0.92, label="Style-Stripped Claims Δ%")
    ax.axvline(0, color="#18181B", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT_NAMES[d] for d in dom_clm["domain"]], fontsize=8.0)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.55)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.set_xlabel("2019 → 2025 Orth. Vendi Change (%)", fontsize=8.8, fontweight="bold")
    ax.set_title(f"B. Ideas vs. Prose (r={clm['corr_r']:.2f}, n=60 topics)", fontsize=10.5, fontweight="bold", loc="left")
    ax.legend(fontsize=7.6, frameon=True, facecolor="#FFFFFF", loc="lower left")

    # Panel C: Non-Neural Keyword Search Control vs Neural Search
    ax = axes[2]
    kw = stats["keyword_control"]
    # Compute neural mean across non-academic and academic domains for side-by-side comparison
    doms_df = pd.DataFrame(stats["domains"])
    neural_web = doms_df[~doms_df["domain"].str.startswith("academic_")]["vendi_orth_pct"].mean()
    neural_acad = doms_df[doms_df["domain"].str.startswith("academic_")]["vendi_orth_pct"].mean()

    cats = ["Public Web", "Academic Papers"]
    neural_vals = [neural_web, neural_acad]
    kw_vals = [kw["web"]["orth_pct"], kw["academic"]["orth_pct"]]
    x3 = np.arange(len(cats))
    ax.bar(x3 - w / 2, neural_vals, width=w, color="#C83E2B", alpha=0.88, label="Exa Neural Search (300 topics)")
    ax.bar(x3 + w / 2, kw_vals, width=w, color="#18181B", alpha=0.82, label="Exa Keyword/BM25 Control (60 topics)")
    ax.axhline(0, color="#18181B", linewidth=1.0)
    ax.set_xticks(x3)
    ax.set_xticklabels(cats, fontsize=9.2, fontweight="bold")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.set_ylabel("Pre → Post Orth. Vendi Change (%)", fontsize=9.0, fontweight="bold")
    ax.set_title("C. Non-Neural Retrieval Control (BM25)", fontsize=10.5, fontweight="bold", loc="left")
    ax.grid(axis="y", alpha=0.55)
    ax.legend(fontsize=7.8, frameon=True, facecolor="#FFFFFF", loc="lower right")
    ax.set_ylim(min(neural_web, kw["web"]["orth_pct"]) - 2.6, max(neural_acad, 2.5) + 1.8)
    ax.text(0 - w / 2, neural_vals[0] - 0.35, f"{neural_vals[0]:+.1f}%", ha="center", va="top", fontsize=8.4, fontweight="bold", color="#C83E2B")
    ax.text(1 - w / 2, neural_vals[1] + 0.25, f"{neural_vals[1]:+.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#C83E2B")
    ax.text(0 + w / 2, kw_vals[0] - 0.35, f"{kw_vals[0]:+.1f}%\n(p<.0001)", ha="center", va="top", fontsize=8.4, fontweight="bold", color="#18181B")
    ax.text(1 + w / 2, kw_vals[1] - 0.35, f"{kw_vals[1]:+.1f}%\n(p=.15)", ha="center", va="top", fontsize=8.4, color="#52525B")

    fig.suptitle("Mechanisms & Controls: Near-Clones Doubled, 41% Survives Style-Stripping, and BM25 Agrees", fontsize=13.8, fontweight="bold", x=0.03, ha="left", y=0.98)
    fig.text(
        0.03, 0.015,
        f"A: 397 balanced seeds (2019 vs 2025, same-year cross-site findSimilar) | B: gpt-4o-mini atomic claims on 1,440 docs | C: pure keyword (BM25) search (k=5) rules out neural-ranker confound",
        fontsize=8.0, color="#52525B",
    )
    plt.tight_layout(rect=[0.01, 0.045, 0.99, 0.93])
    out = FIG_DIR / "fig5_mechanisms_and_controls.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)


def main():
    stats, annual, quarterly, panel, topics = load_data()
    fig1_quarterly_hero(stats, quarterly)
    fig2_style_vs_substance(stats)
    fig3_collapse_leaderboard(stats, topics)
    fig4_robustness(stats, annual, panel)
    fig5_mechanisms_and_controls(stats)


if __name__ == "__main__":
    main()
