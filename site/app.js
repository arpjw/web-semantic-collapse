const SHORT_DOMAINS = {
  commercial_seo: "Personal Finance SEO",
  health_wellness: "Health & Wellness",
  marketing_sales: "Marketing & B2B Sales",
  tech_coding: "Tech & Coding",
  startup_business: "Startups & Mgmt",
  news_analysis: "Macro & Policy",
  academic_cs_ml: "Academic (CS/ML)",
  academic_bio_phys: "Academic (Bio/Phys)",
  food_lifestyle: "Craft & Hobbies",
  humanities_criticism: "Literary & Film",
};

const DOMAIN_COLORS = {
  commercial_seo: "#c83e2b",
  health_wellness: "#d95f3b",
  marketing_sales: "#9f1239",
  tech_coding: "#e07a2f",
  startup_business: "#c48a2c",
  news_analysis: "#6b7280",
  food_lifestyle: "#2e8b7a",
  humanities_criticism: "#1d6f72",
  academic_cs_ml: "#2b5b84",
  academic_bio_phys: "#4a7c9b",
};

const tooltip = document.getElementById("tooltip");
function showTip(e, html) {
  tooltip.innerHTML = html;
  tooltip.style.display = "block";
  tooltip.style.left = Math.min(window.innerWidth - 290, e.clientX + 14) + "px";
  tooltip.style.top = Math.max(10, e.clientY - 24) + "px";
}
function hideTip() { tooltip.style.display = "none"; }

let DATA = null;
let playTimer = null;

async function init() {
  const resp = await fetch("data/explorer_data.json");
  DATA = await resp.json();
  renderKPIs();
  renderQuarterly("vendi_orth");
  setupQuarterlyControls();
  setupCloudExplorer();
  renderQuadrant();
  renderDomainTable();
  setupTopicLeaderboard();
  renderMechanismsAndForensics();
  renderPanelTable();
}

function fmtP(p) {
  if (p < 0.0001) return "<0.0001";
  if (p < 0.001) return "<0.001";
  return p.toFixed(3);
}

function renderKPIs() {
  const m = DATA.meta;
  const r = DATA.robustness;
  const itsWeb = DATA.its.all_non_academic_orth;
  const itsAcad = DATA.its.all_academic_orth;
  const kpis = [
    {
      label: "Full-Text Pages Analyzed",
      value: m.total_docs_analyzed.toLocaleString(),
      sub: `300 topics · 24 quarters · 15 fixed sites`,
    },
    {
      label: "Web Post-2022 Slope",
      value: `${itsWeb.post_slope.coef.toFixed(3)}/yr`,
      sub: `p = ${fmtP(itsWeb.post_slope.p)} (pre-trend p = ${fmtP(itsWeb.pre_slope.p)})`,
      cls: "neg",
    },
    {
      label: "Academic Post-2022 Slope",
      value: `${itsAcad.post_slope.coef >= 0 ? "+" : ""}${itsAcad.post_slope.coef.toFixed(3)}/yr`,
      sub: `p = ${fmtP(itsAcad.post_slope.p)} (flat despite LLM prose)`,
      cls: "pos",
    },
    {
      label: "Cross-Model Robustness",
      value: `r = ${r.bge_vs_minilm_r.toFixed(3)}`,
      sub: `BGE-small vs. 2021 MiniLM · ${r.evergreen_seo_pre_pct}% SEO rewrites filtered`,
    },
  ];
  document.getElementById("kpi-grid").innerHTML = kpis
    .map(
      (k) => `
      <div class="kpi">
        <div class="kpi-label">${k.label}</div>
        <div class="kpi-value ${k.cls || ""}">${k.value}</div>
        <div class="kpi-sub">${k.sub}</div>
      </div>`
    )
    .join("");
}

function setupQuarterlyControls() {
  document.querySelectorAll("#q-metric-btns .pill-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#q-metric-btns .pill-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderQuarterly(btn.dataset.metric);
    });
  });
}

function renderQuarterly(metric) {
  const wrap = document.getElementById("quarterly-chart");
  const W = 980, H = 360;
  const pad = { l: 58, r: 24, t: 24, b: 56 };
  const buckets = [
    { key: "high_seo_tech", label: "Commercial SEO / Tech", color: "#c83e2b" },
    { key: "other_web", label: "Other Web", color: "#d97706" },
    { key: "academic", label: "Academic Papers", color: "#2b5b84" },
  ];

  // Index each bucket to its own 2021-2022 mean (= 100) except llm_markers
  const indexed = metric !== "llm_markers";
  const series = buckets.map((b) => {
    const raw = DATA.quarterly_series[b.key] || [];
    const pre = raw.filter((p) => p.q_index < 8);
    const base = pre.reduce((s, p) => s + p[metric], 0) / Math.max(pre.length, 1);
    return {
      ...b,
      pts: raw.map((p) => ({
        ...p,
        val: indexed ? (100 * p[metric]) / base : p[metric],
      })),
    };
  });

  const allVals = series.flatMap((s) => s.pts.map((p) => p.val));
  const yMin = Math.min(...allVals) * (indexed ? 0.985 : 0.9);
  const yMax = Math.max(...allVals) * (indexed ? 1.015 : 1.08);

  const periods = (series[0]?.pts || []).map((p) => p.period);
  const xScale = (i) => pad.l + (i / Math.max(periods.length - 1, 1)) * (W - pad.l - pad.r);
  const yScale = (v) => pad.t + (1 - (v - yMin) / Math.max(yMax - yMin, 1e-6)) * (H - pad.t - pad.b);

  let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;

  // Horizontal gridlines
  for (let t = 0; t <= 4; t++) {
    const v = yMin + (t / 4) * (yMax - yMin);
    const y = yScale(v);
    svg += `<line x1="${pad.l}" x2="${W - pad.r}" y1="${y}" y2="${y}" stroke="#e4e4e7" stroke-width="1"/>`;
    svg += `<text x="${pad.l - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#71717a" font-family="monospace">${indexed ? v.toFixed(0) : v.toFixed(2)}</text>`;
  }

  if (indexed && 100 >= yMin && 100 <= yMax) {
    const y100 = yScale(100);
    svg += `<line x1="${pad.l}" x2="${W - pad.r}" y1="${y100}" y2="${y100}" stroke="#a1a1aa" stroke-dasharray="3,3" stroke-width="1"/>`;
  }

  // ChatGPT vertical divider at 7.5 (between 2022-Q4 and 2023-Q1)
  const xChat = xScale(7.5);
  svg += `<line x1="${xChat}" x2="${xChat}" y1="${pad.t}" y2="${H - pad.b}" stroke="#18181b" stroke-dasharray="5,4" stroke-width="1.4"/>`;
  svg += `<text x="${xChat + 7}" y="${pad.t + 14}" font-size="11.5" font-weight="600" fill="#18181b">ChatGPT (Nov 30, 2022)</text>`;

  // X labels
  periods.forEach((per, i) => {
    if (i % 2 === 0 || i === periods.length - 1) {
      const x = xScale(i);
      svg += `<text x="${x}" y="${H - pad.b + 18}" text-anchor="middle" font-size="10.5" fill="#71717a" font-family="monospace">${per}</text>`;
    }
  });

  // Lines & points
  series.forEach((s) => {
    const d = s.pts.map((p, i) => `${i === 0 ? "M" : "L"}${xScale(p.q_index).toFixed(1)},${yScale(p.val).toFixed(1)}`).join(" ");
    svg += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.6"/>`;
    s.pts.forEach((p) => {
      svg += `<circle cx="${xScale(p.q_index).toFixed(1)}" cy="${yScale(p.val).toFixed(1)}" r="4" fill="${s.color}" stroke="#fff" stroke-width="1.3"
        class="q-pt" data-label="${s.label}" data-period="${p.period}" data-val="${p.val.toFixed(2)}" data-raw="${p[metric].toFixed(3)}"/>`;
    });
  });

  svg += `</svg>`;
  wrap.innerHTML = svg;

  wrap.querySelectorAll(".q-pt").forEach((el) => {
    el.addEventListener("mousemove", (e) => {
      showTip(e, `<strong>${el.dataset.label}</strong><br>${el.dataset.period}: ${el.dataset.val}${indexed ? " (idx)" : ""}<br>Raw: ${el.dataset.raw}`);
    });
    el.addEventListener("mouseleave", hideTip);
  });
}

function setupCloudExplorer() {
  const sel = document.getElementById("cloud-select");
  const slider = document.getElementById("year-slider");
  const playBtn = document.getElementById("play-btn");

  const sortedClouds = [...DATA.clouds].sort((a, b) => a.vendi_orth_delta - b.vendi_orth_delta);
  sel.innerHTML = sortedClouds
    .map(
      (c, i) =>
        `<option value="${i}">[${SHORT_DOMAINS[c.domain]}] ${c.query} (${c.vendi_orth_delta >= 0 ? "+" : ""}${c.vendi_orth_delta})</option>`
    )
    .join("");

  const renderCurrent = () => {
    const cloud = sortedClouds[Number(sel.value)];
    const yr = String(slider.value);
    document.getElementById("year-label").textContent = yr;
    document.getElementById("cloud-stats-badge").textContent =
      `Orth. Vendi: ${cloud.vendi_orth_pre} → ${cloud.vendi_orth_post} (${cloud.vendi_orth_delta >= 0 ? "+" : ""}${cloud.vendi_orth_delta}) · LLM ${cloud.llm_mult}×`;
    renderCloudSVG(cloud, yr);
  };

  sel.addEventListener("change", renderCurrent);
  slider.addEventListener("input", renderCurrent);
  playBtn.addEventListener("click", () => {
    if (playTimer) {
      clearInterval(playTimer);
      playTimer = null;
      playBtn.textContent = "Play 2018 → 2026";
      return;
    }
    slider.value = "2018";
    renderCurrent();
    playBtn.textContent = "Pause";
    playTimer = setInterval(() => {
      let v = Number(slider.value) + 1;
      if (v > 2026) v = 2018;
      slider.value = String(v);
      renderCurrent();
    }, 850);
  });

  renderCurrent();
}

function renderCloudSVG(cloud, yr) {
  const wrap = document.getElementById("cloud-svg-wrap");
  const inspector = document.getElementById("doc-inspector");
  const pts = cloud.years[yr] || [];
  const W = 540, H = 420, pad = 34;

  // Compute centroid & RMS spread radius
  const cx = pts.reduce((s, p) => s + p.x, 0) / Math.max(pts.length, 1);
  const cy = pts.reduce((s, p) => s + p.y, 0) / Math.max(pts.length, 1);
  const rms = Math.sqrt(
    pts.reduce((s, p) => s + (p.x - cx) ** 2 + (p.y - cy) ** 2, 0) / Math.max(pts.length, 1)
  );
  document.getElementById("radius-label").textContent = `2D RMS spread: ${rms.toFixed(3)} · ${pts.length} sites`;

  const xS = (x) => pad + ((x + 1.25) / 2.5) * (W - 2 * pad);
  const yS = (y) => pad + (1 - (y + 1.25) / 2.5) * (H - 2 * pad);
  const rPx = (rms / 2.5) * (W - 2 * pad);

  const isPost = Number(yr) >= 2023;
  const col = isPost ? "#c83e2b" : "#2b5b84";

  // Ghost points from all other years for spatial reference
  let ghost = "";
  Object.entries(cloud.years).forEach(([yKey, arr]) => {
    if (yKey === yr) return;
    arr.forEach((p) => {
      ghost += `<circle cx="${xS(p.x).toFixed(1)}" cy="${yS(p.y).toFixed(1)}" r="3" fill="#d4d4d8" opacity="0.4"/>`;
    });
  });

  let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;background:#faf9f6;border:1px solid #e4e4e7;border-radius:8px;display:block;">`;
  svg += `<line x1="${W / 2}" x2="${W / 2}" y1="${pad}" y2="${H - pad}" stroke="#e4e4e7"/>`;
  svg += `<line x1="${pad}" x2="${W - pad}" y1="${H / 2}" y2="${H / 2}" stroke="#e4e4e7"/>`;
  svg += ghost;
  // RMS spread circle around year's centroid
  svg += `<circle cx="${xS(cx).toFixed(1)}" cy="${yS(cy).toFixed(1)}" r="${rPx.toFixed(1)}" fill="${col}" fill-opacity="0.09" stroke="${col}" stroke-dasharray="4,3" stroke-width="1.5"/>`;
  svg += `<circle cx="${xS(cx).toFixed(1)}" cy="${yS(cy).toFixed(1)}" r="3.5" fill="${col}"/>`;

  pts.forEach((p, idx) => {
    svg += `<circle cx="${xS(p.x).toFixed(1)}" cy="${yS(p.y).toFixed(1)}" r="7" fill="${col}" stroke="#fff" stroke-width="1.8" style="cursor:pointer" class="cloud-dot" data-idx="${idx}"/>`;
  });

  svg += `<text x="${pad}" y="${H - 10}" font-size="10.5" fill="#71717a" font-family="monospace">PCA 1 (${(cloud.var_explained[0] * 100).toFixed(1)}% var) · ${isPost ? "Post-ChatGPT" : "Pre-ChatGPT"}</text>`;
  svg += `</svg>`;
  wrap.innerHTML = svg;

  inspector.innerHTML = pts
    .map(
      (p, idx) => `
      <div class="doc-card" data-idx="${idx}">
        <div class="doc-title"><a href="${p.u}" target="_blank" rel="noopener">${p.t || p.h}</a></div>
        <div class="doc-meta">${p.h} · ${p.d}</div>
        <div class="doc-snippet">${p.s}…</div>
      </div>`
    )
    .join("");

  wrap.querySelectorAll(".cloud-dot").forEach((dot) => {
    dot.addEventListener("mousemove", (e) => {
      const p = pts[Number(dot.dataset.idx)];
      showTip(e, `<strong>${p.t}</strong><br>${p.h} (${p.d})`);
    });
    dot.addEventListener("mouseleave", hideTip);
    dot.addEventListener("click", () => {
      const idx = dot.dataset.idx;
      inspector.querySelectorAll(".doc-card").forEach((c) => c.classList.remove("selected"));
      const card = inspector.querySelector(`.doc-card[data-idx="${idx}"]`);
      if (card) {
        card.classList.add("selected");
        card.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    });
  });
}

function renderQuadrant() {
  const wrap = document.getElementById("quadrant-chart");
  const doms = DATA.domains;
  const W = 500, H = 370, pad = { l: 54, r: 26, t: 24, b: 44 };
  const xs = doms.map((d) => d.llm_mult);
  const ys = doms.map((d) => d.vendi_orth_pct);
  const xMin = Math.min(0.7, ...xs) - 0.2, xMax = Math.max(...xs) + 0.45;
  const yMin = Math.min(...ys) - 1.5, yMax = Math.max(1.5, ...ys) + 1.5;

  const xS = (v) => pad.l + ((v - xMin) / (xMax - xMin)) * (W - pad.l - pad.r);
  const yS = (v) => pad.t + (1 - (v - yMin) / (yMax - yMin)) * (H - pad.t - pad.b);

  let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
  svg += `<line x1="${pad.l}" x2="${W - pad.r}" y1="${yS(0)}" y2="${yS(0)}" stroke="#a1a1aa" stroke-dasharray="4,3"/>`;
  svg += `<line x1="${xS(1)}" x2="${xS(1)}" y1="${pad.t}" y2="${H - pad.b}" stroke="#a1a1aa" stroke-dasharray="4,3"/>`;

  doms.forEach((d) => {
    const cx = xS(d.llm_mult), cy = yS(d.vendi_orth_pct);
    const col = DOMAIN_COLORS[d.domain] || "#52525b";
    svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="8" fill="${col}" stroke="#fff" stroke-width="1.6"
      class="q-dom" data-name="${SHORT_DOMAINS[d.domain]}" data-pct="${d.vendi_orth_pct.toFixed(1)}" data-llm="${d.llm_mult.toFixed(2)}" data-gz="${(d.gzip_delta * 100).toFixed(2)}"/>`;
    const alignRight = d.llm_mult > (xMin + xMax) * 0.65;
    svg += `<text x="${(cx + (alignRight ? -11 : 11)).toFixed(1)}" y="${(cy + 3.5).toFixed(1)}" text-anchor="${alignRight ? "end" : "start"}" font-size="10.5" font-weight="600" fill="#18181b">${SHORT_DOMAINS[d.domain]}</text>`;
  });

  svg += `<text x="${W / 2}" y="${H - 8}" text-anchor="middle" font-size="11" fill="#52525b">LLM Lexical Marker Surge (Post / Pre Multiplier →)</text>`;
  svg += `<text x="14" y="${H / 2}" text-anchor="middle" font-size="11" fill="#52525b" transform="rotate(-90 14 ${H / 2})">Orthogonal Vendi Δ% (← More Collapsed)</text>`;
  svg += `</svg>`;
  wrap.innerHTML = svg;

  wrap.querySelectorAll(".q-dom").forEach((el) => {
    el.addEventListener("mousemove", (e) => {
      showTip(e, `<strong>${el.dataset.name}</strong><br>Orth. Vendi: ${el.dataset.pct}%<br>LLM markers: ${el.dataset.llm}×<br>gzip Δ: ${el.dataset.gz}pp`);
    });
    el.addEventListener("mouseleave", hideTip);
  });
}

function renderDomainTable() {
  const tbody = document.querySelector("#domain-table tbody");
  tbody.innerHTML = DATA.domains
    .map((d) => {
      const cls = d.vendi_orth_pct < 0 ? "neg" : "pos";
      return `<tr>
        <td><span class="legend-dot" style="background:${DOMAIN_COLORS[d.domain]};margin-right:6px;"></span>${SHORT_DOMAINS[d.domain]}</td>
        <td class="num ${cls}">${d.vendi_orth_pct >= 0 ? "+" : ""}${d.vendi_orth_pct.toFixed(1)}%</td>
        <td class="num">${fmtP(d.vendi_orth_p)}</td>
        <td class="num">${(d.gzip_delta * 100).toFixed(2)}pp</td>
        <td class="num">${d.llm_mult.toFixed(2)}×</td>
      </tr>`;
    })
    .join("");
}

function divBarHTML(pct, maxAbs = 25) {
  const clamped = Math.max(-maxAbs, Math.min(maxAbs, pct));
  const w = (Math.abs(clamped) / maxAbs) * 50;
  const left = clamped < 0 ? 50 - w : 50;
  const bg = clamped < 0 ? "#c83e2b" : "#1d7a74";
  return `<div class="div-bar-wrap"><div class="div-bar-zero"></div><div class="div-bar" style="left:${left.toFixed(1)}%;width:${w.toFixed(1)}%;background:${bg};"></div></div>`;
}

function sparklineSVG(yearlyObj) {
  const yrs = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026];
  const pts = yrs.map((y, i) => [i, yearlyObj[String(y)] ?? yearlyObj[y]]).filter((p) => p[1] != null);
  if (pts.length < 2) return "";
  const vals = pts.map((p) => p[1]);
  const mn = Math.min(...vals), mx = Math.max(...vals);
  const W = 72, H = 20;
  const d = pts
    .map(([i, v], k) => {
      const x = (i / 8) * (W - 4) + 2;
      const y = H - 3 - ((v - mn) / Math.max(mx - mn, 1e-4)) * (H - 6);
      return `${k === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  const col = vals[vals.length - 1] < vals[0] ? "#c83e2b" : "#1d7a74";
  return `<svg width="${W}" height="${H}"><path d="${d}" fill="none" stroke="${col}" stroke-width="1.6"/></svg>`;
}

function setupTopicLeaderboard() {
  const df = document.getElementById("domain-filter");
  df.innerHTML = `<option value="all">All 10 Domains</option>` +
    Object.entries(SHORT_DOMAINS).map(([k, v]) => `<option value="${k}">${v}</option>`).join("");

  const render = () => {
    const q = document.getElementById("topic-search").value.trim().toLowerCase();
    const dom = df.value;
    const sort = document.getElementById("topic-sort").value;

    let rows = DATA.topics.filter((t) => {
      if (dom !== "all" && t.domain !== dom) return false;
      if (q && !t.query.toLowerCase().includes(q) && !t.topic_id.toLowerCase().includes(q)) return false;
      return true;
    });

    if (sort === "vendi_orth_pct_asc") rows.sort((a, b) => a.vendi_orth_pct - b.vendi_orth_pct);
    else if (sort === "vendi_orth_pct_desc") rows.sort((a, b) => b.vendi_orth_pct - a.vendi_orth_pct);
    else if (sort === "gzip_delta_asc") rows.sort((a, b) => a.gzip_delta - b.gzip_delta);
    else if (sort === "llm_mult_desc") rows.sort((a, b) => b.llm_mult - a.llm_mult);

    document.getElementById("topic-count").textContent = `${rows.length} topics`;
    document.querySelector("#topic-table tbody").innerHTML = rows
      .map((t) => {
        const cls = t.vendi_orth_pct < 0 ? "neg" : "pos";
        return `<tr>
          <td>${t.query}</td>
          <td style="font-size:12px;color:var(--muted);">${SHORT_DOMAINS[t.domain]}</td>
          <td class="num">${t.vendi_orth_pre.toFixed(1)} → ${t.vendi_orth_post.toFixed(1)}</td>
          <td class="num ${cls}">${t.vendi_orth_pct >= 0 ? "+" : ""}${t.vendi_orth_pct.toFixed(1)}%</td>
          <td class="bar-cell">${divBarHTML(t.vendi_orth_pct, 25)}</td>
          <td class="num">${(t.gzip_delta * 100).toFixed(2)}pp</td>
          <td class="num">${t.llm_mult.toFixed(1)}×</td>
          <td>${sparklineSVG(t.yearly_orth)}</td>
        </tr>`;
      })
      .join("");
  };

  document.getElementById("topic-search").addEventListener("input", render);
  df.addEventListener("change", render);
  document.getElementById("topic-sort").addEventListener("change", render);
  render();
}

function renderMechanismsAndForensics() {
  const mGrid = document.getElementById("mechanisms-grid");
  if (mGrid && DATA.clone_density && DATA.claim_decomposition && DATA.keyword_control) {
    const cd = DATA.clone_density;
    const clm = DATA.claim_decomposition;
    const kw = DATA.keyword_control;
    const cards = [
      {
        label: "Cross-Site Near-Clones (findSimilar)",
        value: `${cd.web.clones_75_mult.toFixed(2)}× more`,
        sub: `2019→2025 web (p=${fmtP(cd.web.clones_75_p)}); Academic: ${cd.academic.clones_75_mult.toFixed(2)}× (p=${fmtP(cd.academic.clones_75_p)})`,
        cls: "neg",
      },
      {
        label: "Ideas vs. Prose (Style-Stripped)",
        value: `${clm.web.idea_share_pct.toFixed(0)}% ideas`,
        sub: `Raw ${clm.web.raw_pct}% vs Claims ${clm.web.claims_pct}% (r=${clm.corr_r.toFixed(2)}, n=${clm.n_topics_total})`,
        cls: "neg",
      },
      {
        label: "Non-Neural Keyword Control (BM25)",
        value: `${kw.web.orth_pct.toFixed(1)}%`,
        sub: `Pure keyword search (p=${fmtP(kw.web.orth_p)}); rules out neural-ranker bias`,
        cls: "neg",
      },
    ];
    mGrid.innerHTML = cards
      .map(
        (c) => `<div class="kpi"><div class="kpi-label">${c.label}</div><div class="kpi-value ${c.cls}">${c.value}</div><div class="kpi-sub">${c.sub}</div></div>`
      )
      .join("");
  }

  const fGrid = document.getElementById("forensic-grid");
  if (fGrid && DATA.forensic) {
    const renderCase = (title, obj) => {
      const list = (yr) =>
        (obj[yr] || [])
          .slice(0, 3)
          .map(
            (x) => `<div class="doc-card" style="cursor:default;"><div class="doc-title"><a href="${x.url}" target="_blank" rel="noopener">${x.title}</a></div><div class="doc-meta">${x.host} · ${x.date}</div></div>`
          )
          .join("");
      return `<div>
        <div style="font-weight:600;font-size:13.5px;margin-bottom:8px;">${title}</div>
        <div style="font-family:var(--font-mono);font-size:11px;color:var(--accent-blue);margin-bottom:4px;">2019 (BESPOKE / STUDIO / ENGINEERING)</div>
        ${list("2019")}
        <div style="font-family:var(--font-mono);font-size:11px;color:var(--accent-red);margin:8px 0 4px;">2025 (HOMOGENIZED TEMPLATES)</div>
        ${list("2025")}
      </div>`;
    };
    fGrid.innerHTML =
      renderCase("API Rate Limiting (−20% collapse)", DATA.forensic.tech_api_rate_limit) +
      renderCase("Wheel Throwing & Ceramics (−18% collapse)", DATA.forensic.craft_ceramics);
  }
}

function renderPanelTable() {
  const tbody = document.querySelector("#panel-table tbody");
  tbody.innerHTML = DATA.panel
    .map((p) => {
      const cls = p.vendi_orth_pct < 0 ? "neg" : "pos";
      return `<tr>
        <td><strong>${p.site}</strong></td>
        <td style="font-size:12.5px;color:var(--muted);">${p.group.replace(/_/g, " ")}</td>
        <td class="num">${p.vendi_orth_pre.toFixed(2)}</td>
        <td class="num">${p.vendi_orth_post.toFixed(2)}</td>
        <td class="num ${cls}">${p.vendi_orth_pct >= 0 ? "+" : ""}${p.vendi_orth_pct.toFixed(1)}%</td>
        <td class="bar-cell">${divBarHTML(p.vendi_orth_pct, 20)}</td>
        <td class="num">${(p.gzip_delta * 100).toFixed(2)}pp</td>
        <td class="num">${p.llm_mult.toFixed(1)}×</td>
      </tr>`;
    })
    .join("");
}

init();
