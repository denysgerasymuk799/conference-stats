# Conference Stats

Data-driven charts of accepted-paper trends at top ML conferences — **ICLR**, **ICML** and **NeurIPS**, 2022–2026.

Every chart is built from public paper metadata (titles, abstracts, keywords, subject areas). Papers are labelled with offline, rule-based classifiers: no manual labelling and no LLM calls. Charts are rendered to 1980 × 1256 PNGs.

| Folder | Contents |
|---|---|
| `iclr_2026/` | ICLR 2022–2026 data + charts |
| `icml_2026/` | ICML 2022–2026 data (institutions, schedule, paper type) + charts |
| `neurips_2026/` | NeurIPS 2022–2026 data + charts |
| `combined_2026/` | ICLR + ICML + NeurIPS together: AI-safety topic taxonomy + charts |

---

## All three conferences (ICLR + ICML + NeurIPS)

Accepted main-track papers at all three venues, classified on **title + abstract** with one rule-set for every venue and year (`combined_2026/src/taxonomy.py`). A topic counts when its terms appear in the title or at least twice in the abstract, so passing mentions are not counted. Checked against blind labels on ~1,100 papers (including a 447-paper holdout the rules were never tuned on): about 94% of the papers counted under the 19 safety topics are safety-relevant, and healthcare matches are about 85% precise. **Evaluation & Auditing** also counts benchmark, audit and evaluation papers that are not about safety, but not papers proposing new methods (88% precise on a fresh 330-paper holdout).

![AI safety topics 2026](combined_2026/plots/trending_topics_ai_safety.png)

![Accepted papers 2022–2026](combined_2026/plots/number_of_papers.png)

```bash
python combined_2026/src/generate_plot.py all   # also writes combined_2026/data/AI_Safety_Papers_2026.xlsx (each paper + its topics)
```

---

## NeurIPS 2026

Main-track accepted papers grew from 2,671 (2022) to **7,895 (2026)**. The 2026 spreadsheet also holds the Evaluations & Datasets (970) and Position Paper (137) tracks, which the charts leave out.

![NeurIPS accepted papers](neurips_2026/plots/number_of_papers.png)

![NeurIPS paper archetypes](neurips_2026/plots/contribution_archetypes.png)

Three AI-safety domains are added to the ICLR topic list: **evaluation & auditing**, **trust & calibration**, and **verification & certification**.

![NeurIPS 2026 AI safety topics](neurips_2026/plots/trending_topics_ai_safety.png)

![Time-series vs computer vision](neurips_2026/plots/time_series_vs_cv.png)

![Biosignals vs health imaging](neurips_2026/plots/biosignal_vs_health_imaging.png)

```bash
python neurips_2026/src/fetch_neurips_openreview.py   # 2022–2026 → neurips_2026/data/NeurIPS_<year>.xlsx
python neurips_2026/src/generate_plot.py all          # or one: number_of_papers | contribution_archetypes |
                                                      # trending_topics_ai_safety | time_series_vs_cv |
                                                      # biosignal_vs_health_imaging
```

---

## ICML 2026

Accepted papers grew from 1,233 (2022) to **6,341 (2026)**.

![ICML accepted papers](icml_2026/plots/number_of_papers.png)

![ICML paper archetypes](icml_2026/plots/contribution_archetypes.png)

![ICML 2026 AI safety topics](icml_2026/plots/trending_topics_ai_safety.png)

```bash
python icml_2026/src/fetch_icml_openreview.py 2022 2023 2024 2025 2026   # → icml_2026/data/ICML_<year>.xlsx
python icml_2026/src/generate_plot.py all       # number_of_papers | contribution_archetypes | trending_topics_ai_safety
python icml_2026/src/classify_paper_type.py     # relabel Paper Type (Benchmark / Evaluation / Other) in place
```

`ICML_<year>.xlsx` columns: decision (Oral / Spotlight / Poster), title, authors, per-author institutions, abstract, primary area, keywords, program topic, paper type, and the poster-session schedule in local time.

---

## ICLR 2026

Accepted papers grew ~5× in five years, from ~1,100 (2022) to 5,356 (2026).

![ICLR accepted papers](iclr_2026/plots/number_of_papers.png)

![ICLR paper archetypes](iclr_2026/plots/contribution_archetypes.png)

![ICLR paper archetypes – AI safety](iclr_2026/plots/contribution_archetypes_ai_safety.png)

![ICLR trending topics](iclr_2026/plots/trending_topics.png)

![ICLR trending topics – AI safety](iclr_2026/plots/trending_topics_ai_safety.png)

![ICLR trending topics – healthcare](iclr_2026/plots/trending_topics_healthcare.png)

```bash
python iclr_2026/src/fetch_iclr_openreview.py          # → iclr_2026/data/ICLR_<year>.xlsx
python iclr_2026/src/classify_archetypes.py            # → iclr_2026/data/archetypes_classified.json
python iclr_2026/src/generate_plot.py <plot_name>      # number_of_papers | contribution_archetypes[_ai_safety] |
                                                       # trending_topics[_ai_safety|_healthcare]
```

---

## Method notes

- **Topic matching.** A paper is in a category when a term appears in its title, keywords, primary area or (NeurIPS / ICML) program topic. Field coverage varies by year: NeurIPS 2026 has no author keywords, and ICML 2023 has none of these fields beyond the title. So the ICML trend chart matches on **titles only**, the one field every year shares.
- **Archetypes** (New Method / Empirical Study / Theory / Benchmark / Other) come from a multi-signal regex scorer over each abstract. Signals include theorem / proof phrases, "we propose" near a method noun, and release verbs near "benchmark". NeurIPS and ICML reuse the ICLR classifier on abstracts only, because area names change from year to year. Their charts merge Empirical Study and Benchmark into **Evaluation & Benchmark**, and split **Efficiency** (quantization, pruning, KV cache, LoRA, measured speed-ups) out of "Other".
- **Main track only** for NeurIPS and ICML, so years are comparable.
- **Cross-checks.** OpenReview and the conference programs agree on the accepted set and orals in every year, with a handful of single-paper exceptions (papers made private or retracted after acceptance). The fetchers print these on every run.

---

## Setup

```bash
pip install -r requirements.txt
playwright install chromium
```

```
openreview-py>=2.2.0
pandas>=3.0.2
openpyxl>=3.1.5
playwright>=1.44.0
```

Chart.js and chartjs-plugin-datalabels are vendored in `src/vendor/`, so rendering works offline.

---

## Data Source

| Source | Used for | Notes |
|---|---|---|
| [OpenReview](https://openreview.net) — `api2.openreview.net/notes/search` (API v1 for NeurIPS 2022) | Which papers were accepted, plus title, authors, abstract, keywords, areas and venue label | The plain `/notes` endpoint now needs a Cloudflare challenge, so the scripts sweep the open search endpoint over stop-words. API v1 allows only ~5 requests a minute |
| `icml.cc` / `neurips.cc` virtual-site program JSON | Institutions, program topic, presentation type, session, room, poster number. All of ICML 2022 (reviewed on CMT, not OpenReview) | Falls back to the newest complete Wayback Machine snapshot when the live file is truncated or the site is down. `--no-program` skips neurips.cc |

Raw responses are cached in each `data/cache/` (git-ignored). No paper PDFs are downloaded or processed.
