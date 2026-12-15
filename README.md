# Semantic Collapse of the Public Web (2018–2026)

An empirical measurement of whether the post-ChatGPT web actually lost **conceptual diversity**, or merely converged on **LLM-era phrasing** — built on **189,572 full-text web pages** collected via Exa date-bounded search across five independent corpora:

- **300 timeless topics × 9 years (2018–2026)** across 10 contrasting domains (2,700 cells; 92,104 valid excerpts)
- **120 representative topics × 24 quarters (2021 Q1–2026 Q4)** for a high-powered interrupted time-series event-study around ChatGPT's release (Nov 30, 2022)
- **15 fixed websites × 9 years (2018–2026)** tracked longitudinally to rule out cross-domain index-composition drift
- **60-topic non-neural keyword (BM25) control** (`type="keyword"`) to rule out neural-ranker retrieval artifacts
- **397 balanced 2019 vs. 2025 seed pages** queried via cross-site `findSimilar` to directly measure near-clone density

## Key Findings

1. **Sharp post-2022 semantic collapse on the public web — flat pre-trends before ChatGPT.**
   In the 120-topic quarterly event-study (topic fixed effects, topic-clustered SEs), non-academic web diversity was statistically flat in 2021–2022 (`-0.0033/qtr`, `p = 0.630`), then turned sharply negative starting in 2023 Q1 (`-0.0279/qtr`, `p = 2.16e-11`; **slope-break `p = 0.0006`**). Academic papers showed no break (`slope-break p = 0.42`).
2. **Cross-site near-clones nearly doubled (`1.87×`) on the public web — unchanged in academia (`0.90×`).**
   Using same-year Exa `findSimilar` (excluding the seed's own domain), an average 2025 public-web article has **2.40** cross-site near-clones (`cos ≥ 0.75`) vs. **1.28** in 2019 (`1.87×`, `p < 0.0001`; `1.84×` at `cos ≥ 0.80`), while academic papers stayed flat (`0.90×`, `p = 0.74`).
3. **~41% of the collapse survives complete style-stripping (Ideas vs. Prose decomposition).**
   Extracting 5 standardized, style-neutral atomic claims per article (`gpt-4o-mini`, `T=0`, 60 topics, 1,440 docs) reduces the non-academic web drop from `-6.45%` (raw prose, `p < 0.0001`) to `-2.65%` (claims, `p = 0.052`, topic-level `r = 0.58`, `p = 9.7e-7`). In `commercial_seo` (`-7.1%`), `tech_coding` (`-5.3%`), and `humanities_criticism` (`-8.8%`), nearly all collapse is conceptual; in `startup_business` and `food_lifestyle`, prose homogenization accounts for the larger share. *(Caveat: claim extraction itself uses an LLM, which can partially normalize phrasing across both years.)*
4. **Non-neural BM25 keyword search confirms the collapse (`-5.23%`, `p < 0.0001`).**
   Running Exa's pure keyword search (`type="keyword"`, no neural ranker) across 60 topics reproduces the public-web decline (`-5.23%`, `p < 0.0001`; academic `-2.21%`, `p = 0.15`), ruling out neural-ranker tightening as the cause.
5. **Style vs. Substance split: Academic papers got LLM polish without semantic collapse.**
   Both academic domains saw large surges in LLM-era lexical markers (`2.24×` in CS/ML, `2.51×` in Bio/Physics/Econ), yet neither collapsed semantically (`+2.45%`, `p = 0.014` in CS/ML; `+0.44%`, `p = 0.46` in Bio/Phys).
6. **100% of Marketing/B2B and Tech/Coding topics declined — and Craft/Hobbyist blogs collapsed the hardest.**
   30/30 topics in `marketing_sales` (`-8.6%`, `p < 0.001`) and 30/30 in `tech_coding` (`-8.2%`, `p < 0.001`) lost diversity post-2022. `food_lifestyle` (craft, coffee, sourdough, woodworking, horology) dropped `-8.8%` (`-11.2%` from 2022→2026) alongside a `3.49×` surge in LLM lexical markers.
7. **Confirmed by model-free compression, cross-model embeddings, and within-site tracking.**
   - Cross-document `gzip` redundancy (zero neural embeddings) doubled its rate of decline post-2022 (`slope-break p = 0.0013`).
   - Cross-model check (`BAAI/bge-small-en-v1.5` vs. pre-ChatGPT `all-MiniLM-L6-v2`): `r = 0.701` (`p = 5.3e-67`, `n = 445` cells).
   - Fixed-publication panel: `blog.hubspot.com` (`-13.9%`), `substack.com` (`-9.7%`), `hbr.org` (`-8.5%`), `techcrunch.com` (`-8.1%`), `wired.com` (`-7.4%`), and `dev.to` (`-6.1%`, `8.4×` LLM markers) all narrowed internally, while `arxiv.org` (`+2.3%`), `nature.com` (`+1.9%`), and `aeon.co` (`+0.1%`) held steady. (`nerdwallet.com` rose `+16.6%` from the lowest 2018 baseline `5.85` as its URL mix expanded from `/investing/learn` into `/banking/learn`, `/finance/studies`, and `/en/articles`.)

## Figures

![Quarterly Event-Study](figures/fig1_hero_quarterly_event_study.png)
![Style vs. Substance](figures/fig2_style_vs_substance.png)
![Web Collapse Index](figures/fig3_collapse_index_leaderboard.png)
![Robustness & Fixed Panel](figures/fig4_robustness_and_fixed_panel.png)
![Mechanisms & Controls](figures/fig5_mechanisms_and_controls.png)

## Methodological Controls

- **Orthogonal Vendi Score**: Because a denser 2026 search index naturally pulls top-*k* nearest neighbors closer to the query vector *q*, we project every document embedding onto the orthogonal complement *q*⊥ before computing the Vendi Score `exp(-∑ λᵢ log λᵢ)`. This makes semantic diversity geometrically invariant to radial query density.
- **Pre-ChatGPT Frozen Embeddings**: Primary embeddings use `sentence-transformers/all-MiniLM-L6-v2` (released 2021) to prevent post-2023 training-data leakage, cross-checked against `BAAI/bge-small-en-v1.5` and model-free `gzip` compression.
- **Evergreen Overwrite Filtering**: 7.1% of pre-2023 `commercial_seo` results are in-place 2025/2026 rewrites wearing old `publishedDate` metadata; these are detected and excluded before metric computation.
- **Equal-Sample Bootstrapping**: Every cell is evaluated on fixed 1,500-character body excerpts across equal-size unique-domain subsamples (`k = 15` annual/panel, `k = 12` quarterly, 15–20 bootstrap draws).

## Repository Layout

- `taxonomy.py` — 300 timeless topics (10 domains), quarterly topics, and 15 fixed-panel sites
- `collect_full.py` & `collect_upgrades.py` — Concurrent, resumable Exa API collectors (`EXA_API_KEY` env var) for annual, 120-topic quarterly, panel, BM25 keyword control, and `findSimilar` clone corpora
- `analyze_full.py` & `analyze_upgrades.py` — Preprocessing, evergreen filter, Orthogonal Vendi / `gzip` / ITS regressions, keyword control, clone density, and explorer JSON export
- `claim_decomposition.py` — Style-stripped atomic claim extraction (`gpt-4o-mini`, `T=0`, 60 topics)
- `forensic_case_studies.py` — Side-by-side 2019 vs. 2025 qualitative examples & URL-section drift
- `generate_figures.py` — Generates the 5 publication-grade 300 DPI figures in `figures/`
- `site/` — Zero-dependency interactive web explorer (open with any static file server, e.g. `python3 -m http.server -d site 8765`)
- `results/` — Aggregated CSVs, `stats_summary.json`, `claim_decomposition.json`, and `forensic_cases.json`

## Reproducing

```bash
pip install requests numpy scipy scikit-learn pandas matplotlib fastembed
export EXA_API_KEY="..."
export OPENAI_API_KEY="..."  # optional, for claim_decomposition.py
python3 collect_full.py --workers 12
python3 analyze_full.py
python3 collect_upgrades.py --workers 12
python3 claim_decomposition.py
python3 forensic_case_studies.py
python3 analyze_upgrades.py
python3 generate_figures.py
python3 -m http.server -d site 8765
```
