"""
Forensic case studies:
  1. Why did food_lifestyle collapse hardest (-8.8%, 3.5x LLM markers)?
  2. Why did api_rate_limit drop -20%?
  3. Why did nerdwallet.com rise (+16.6%) in the fixed-site panel?
Outputs results/forensic_cases.json with concrete 2019 vs 2025 side-by-side titles & excerpts.
"""

import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

from analyze_full import LLM_REGEX, clean_body, is_evergreen_overwritten

ROOT = Path("/home/ubuntu/repos/web-semantic-collapse")
ANNUAL_PATH = ROOT / "data" / "annual_raw.jsonl"
PANEL_PATH = ROOT / "data" / "panel_raw.jsonl"
OUT_JSON = ROOT / "results" / "forensic_cases.json"


def sample_topic(topic_id: str, years=(2019, 2025), limit=6):
    out = {}
    with ANNUAL_PATH.open() as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("topic_id") != topic_id or rec.get("year") not in years or rec.get("error"):
                continue
            items = []
            seen = set()
            for r in rec["results"]:
                if len(items) >= limit:
                    break
                host = urlparse(r.get("url", "")).netloc.lower().lstrip("www.")
                if host in seen:
                    continue
                body = clean_body(r.get("text", ""))
                if len(body) < 600 or is_evergreen_overwritten(r.get("title", ""), r.get("text", ""), rec["year"]):
                    continue
                seen.add(host)
                excerpt = body[150:1650] if len(body) > 1650 else body[:1500]
                hits = LLM_REGEX.findall(excerpt)
                items.append({
                    "title": (r.get("title") or "")[:120],
                    "host": host,
                    "url": r.get("url", ""),
                    "date": (r.get("publishedDate") or "")[:10],
                    "llm_hits": list(set(h.lower() for h in hits)),
                    "snippet": " ".join(excerpt[:260].split()),
                })
            out[str(rec["year"])] = items
    return out


def inspect_panel_site(site: str):
    pre_titles, post_titles = [], []
    pre_paths, post_paths = Counter(), Counter()
    with PANEL_PATH.open() as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("site") != site or rec.get("error"):
                continue
            yr = rec["year"]
            for r in rec["results"][:15]:
                path_seg = [p for p in urlparse(r.get("url", "")).path.split("/") if p][:2]
                seg = "/" + "/".join(path_seg)
                if yr <= 2022:
                    pre_titles.append((yr, (r.get("title") or "")[:100]))
                    pre_paths[seg] += 1
                else:
                    post_titles.append((yr, (r.get("title") or "")[:100]))
                    post_paths[seg] += 1
    return {
        "site": site,
        "pre_top_sections": pre_paths.most_common(6),
        "post_top_sections": post_paths.most_common(6),
        "pre_sample_titles": pre_titles[:6],
        "post_sample_titles": post_titles[:6],
    }


def main():
    cases = {
        "craft_ceramics": sample_topic("craft_ceramics"),
        "craft_sourdough": sample_topic("craft_sourdough"),
        "tech_api_rate_limit": sample_topic("tech_api_rate_limit"),
        "mkt_sales_objections": sample_topic("mkt_sales_objections"),
        "panel_nerdwallet": inspect_panel_site("nerdwallet.com"),
        "panel_hubspot": inspect_panel_site("blog.hubspot.com"),
        "panel_devto": inspect_panel_site("dev.to"),
    }
    OUT_JSON.write_text(json.dumps(cases, indent=2))
    print("=== FORENSIC HIGHLIGHTS ===")
    for k in ("craft_ceramics", "tech_api_rate_limit"):
        print(f"\n--- {k} ---")
        for yr in ("2019", "2025"):
            print(f"  [{yr}]")
            for item in cases[k].get(yr, [])[:3]:
                print(f"    * {item['host']} | {item['title']} | LLM={item['llm_hits']}")
    print("\n--- nerdwallet.com section shift ---")
    print("  Pre (2018-22):", cases["panel_nerdwallet"]["pre_top_sections"])
    print("  Post (2023-26):", cases["panel_nerdwallet"]["post_top_sections"])
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
