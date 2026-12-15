# Semantic Collapse of the Public Web (2018–2026)

An empirical measurement of whether the post-ChatGPT web actually lost **conceptual diversity**, or merely converged on **LLM-era phrasing** — built on **125,085 full-text web pages** collected via Exa date-bounded neural search across:

- **300 timeless topics × 9 years (2018–2026)** across 10 contrasting domains (2,700 cells; 92,104 valid excerpts)
- **40 representative topics × 24 quarters (2021 Q1–2026 Q4)** for an interrupted time-series event-study around ChatGPT's release (Nov 30, 2022)
- **15 fixed websites × 9 years (2018–2026)** tracked longitudinally to rule out cross-domain index-composition drift

## Key Findings

1. **Sharp post-2022 semantic collapse on the public web — flat pre-trends before ChatGPT.**
   In the quarterly event-study (topic fixed effects, topic-clustered SEs), non-academic web diversity was statistically flat in 2021–2022 (`+0.008/qtr`, `p = 0.502`), then turned sharply negative starting in 2023 Q1 (`-0.033/qtr`, `p < 0.0001`; slope-break `p = 0.0031`).
2. **Style vs. Substance split: Academic papers got LLM polish without semantic collapse.**
   Both academic domains saw large surges in LLM-era lexical markers (`2.24×` in CS/ML, `2.51×` in Bio/Physics/Econ), yet neither collapsed semantically (`+2.45%`, `p = 0.014` in CS/ML; `+0.44%`, `p = 0.46` in Bio/Phys).
3. **100% of Marketing/B2B and Tech/Coding topics declined — and Craft/Hobbyist blogs collapsed the hardest.**
   30/30 topics in `marketing_sales` (`-8.6%`, `p < 0.001`) and 30/30 in `tech_coding` (`-8.2%`, `p < 0.001`) lost diversity post-2022. `food_lifestyle` (craft, coffee, sourdough, woodworking, horology) dropped `-8.8%` (`-11.2%` from 2022→2026) alongside a `3.49×` surge in LLM lexical markers.
4. **Confirmed by model-free compression, cross-model embeddings, and within-site tracking.**
   - Cross-document `gzip` redundancy (zero neural embeddings) doubled its rate of decline post-2022 (`slope-break p = 0.0013`).
   - Cross-model check (`BAAI/bge-small-en-v1.5` vs. pre-ChatGPT `all-MiniLM-L6-v2`): `r = 0.701` (`p = 5.3e-67`, `n = 445` cells).
   - Fixed-publication panel: `blog.hubspot.com` (`-13.9%`), `substack.com` (`-9.7%`), `hbr.org` (`-8.5%`), `techcrunch.com` (`-8.1%`), `wired.com` (`-7.4%`), and `dev.to` (`-6.1%`, `8.4×` LLM markers) all narrowed internally, while `arxiv.org` (`+2.3%`), `nature.com` (`+1.9%`), and `aeon.co` (`+0.1%`) held steady.

## Figures

![Quarterly Event-Study](figures/fig1_hero_quarterly_event_study.png)
![Style vs. Substance](figures/fig2_style_vs_substance.png)
![Web Collapse Index](figures/fig3_collapse_index_leaderboard.png)
![Robustness & Fixed Panel](figures/fig4_robustness_and_fixed_panel.png)

## Methodological Controls

- **Orthogonal Vendi Score**: Because a denser 2026 search index naturally pulls top-*k* nearest neighbors closer to the query vector *q*, we project every document embedding onto the orthogonal complement *q*⊥ before computing the Vendi Score `exp(-∑ λᵢ log λᵢ)`. This makes semantic diversity geometrically invariant to radial query density.
- **Pre-ChatGPT Frozen Embeddings**: Primary embeddings use `sentence-transformers/all-MiniLM-L6-v2` (released 2021) to prevent post-2023 training-data leakage, cross-checked against `BAAI/bge-small-en-v1.5` and model-free `gzip` compression.
- **Evergreen Overwrite Filtering**: 7.1% of pre-2023 `commercial_seo` results are in-place 2025/2026 rewrites wearing old `publishedDate` metadata; these are detected and excluded before metric computation.
- **Equal-Sample Bootstrapping**: Every cell is evaluated on fixed 1,500-character body excerpts across equal-size unique-domain subsamples (`k = 15` annual/panel, `k = 12` quarterly, 15–20 bootstrap draws).

## Repository Layout

- `taxonomy.py` — 300 timeless topics (10 domains), 40 quarterly topics, and 15 fixed-panel sites
- `collect_full.py` — Concurrent, resumable Exa API collector (`EXA_API_KEY` env var)
- `analyze_full.py` — Preprocessing, evergreen filter, Orthogonal Vendi / `gzip` / TF-IDF / ITS regressions, and explorer JSON export
- `generate_figures.py` — Generates the 4 publication-grade 300 DPI figures in `figures/`
- `site/` — Zero-dependency interactive web explorer (open with any static file server, e.g. `python3 -m http.server -d site 8765`)
- `results/` — Aggregated CSVs and `stats_summary.json`

## Reproducing

```bash
pip install requests numpy scipy scikit-learn pandas matplotlib fastembed
export EXA_API_KEY="..."
python3 collect_full.py --workers 12
python3 analyze_full.py
python3 generate_figures.py
python3 -m http.server -d site 8765
```
