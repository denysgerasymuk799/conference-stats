"""
Generate LinkedIn-ready charts from ICML acceptance data.

Usage:
    python icml_2026/src/generate_plot.py <plot_name>
    python icml_2026/src/generate_plot.py all

Available plots:
    number_of_papers           – Total, AI Safety and Healthcare accepted papers per year (2022–2026), title-matched
    contribution_archetypes    – New Method / Empirical / Theory / Benchmark / Other share per year
    trending_topics_ai_safety  – ICML 2026: top AI safety sub-topics, incl. evaluation / trust / verification

The chart templates, category term lists and AI-safety sub-topics are imported
from neurips_2026/src/generate_plot.py, and the archetype classifier from
iclr_2026/src/classify_archetypes.py, so all three conferences are measured and
drawn the same way.

A paper is matched on its Title, Keywords, Primary Area and the icml.cc program
Topic.  Field coverage differs by year: 2022 (CMT, program only) has subject
areas but no keywords; 2023 has title + abstract only; 2024 adds the program
topic; 2025–2026 have OpenReview keywords and primary areas.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).parent
DATA_DIR = SRC_DIR.parent / "data"
PLOTS_DIR = SRC_DIR.parent / "plots"
REPO = SRC_DIR.parent.parent

YEARS = [2022, 2023, 2024, 2025, 2026]
FOCUS_YEAR = 2026
MATCH_FIELDS = ("Title", "Keywords", "Primary Area", "Topic")
SOURCE = "Source: OpenReview, icml.cc."


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


kit = _load("neurips_generate_plot", REPO / "neurips_2026" / "src" / "generate_plot.py")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_year(year: int) -> pd.DataFrame:
    path = DATA_DIR / f"ICML_{year}.xlsx"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path} — run: python icml_2026/src/fetch_icml_openreview.py {year}")
    df = pd.read_excel(path).fillna("")
    df["_title"] = df["Title"].astype(str).str.lower()
    df["_text"] = (
        df[[c for c in MATCH_FIELDS if c in df.columns]]
        .astype(str).agg(" ".join, axis=1).str.lower().str.replace("_", " ")
    )
    return df


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_number_of_papers(output_path: Path):
    # Titles only: ICML 2023 papers carry no keywords, areas or program topic,
    # so matching every field made 2023 dip to half the share of its
    # neighbours.  The title is the one field every year has.
    print("Loading data (matching on titles) …")
    totals, safety, health = [], [], []
    for year in YEARS:
        df = load_year(year)
        totals.append(len(df))
        safety.append(int(kit.matches(df, kit.AI_SAFETY, field="_title").sum()))
        health.append(int(kit.matches(df, kit.HEALTHCARE, field="_title").sum()))
        print(f"  ICML {year}: total={totals[-1]:5d}  ai_safety={safety[-1]:5d}  "
              f"healthcare={health[-1]:4d}")

    script = kit._LINE_SCRIPT.format(
        years_json=json.dumps([str(y) for y in YEARS]),
        series_json=json.dumps([
            {"label": "Total Accepted", "data": totals, "color": kit.C_TOTAL},
            {"label": "AI Safety & Alignment", "data": safety, "color": kit.C_SAFETY},
            {"label": "Healthcare & Life Sciences", "data": health, "color": kit.C_HEALTH},
        ]),
    )
    html = kit.build_page(
        title=f"ICML Accepted Papers {YEARS[0]}–{YEARS[-1]}",
        footer=(
            "<strong>Healthcare & Life Sciences:</strong> papers with medical, clinical, biological, or "
            "life-science terms in the title.<br>"
            "<strong>AI Safety & Alignment:</strong> papers with safety, alignment, fairness, interpretability, "
            "or adversarial terms in the title. Titles only, the one field all years share. "
            f"Main conference only. {SOURCE}"
        ),
        script=script,
    )
    print("Rendering chart …")
    kit.screenshot_html(html, output_path)


def plot_contribution_archetypes(output_path: Path):
    classifier = kit._load_archetype_classifier()
    archetypes = list(kit.ARCHETYPE_GROUPS)     # same segments as the NeurIPS chart
    print("Classifying abstracts with the ICLR archetype classifier …")
    pct = {a: [] for a in archetypes}
    for year in YEARS:
        df = load_year(year)
        # Abstract only, as for NeurIPS: area coverage differs by year.
        counts = pd.Series(kit.archetype_labels(classifier, df)).value_counts()
        parts = []
        for a, members in kit.ARCHETYPE_GROUPS.items():
            n = sum(int(counts.get(m, 0)) for m in members)
            pct[a].append(round(100 * n / len(df), 1))
            parts.append(f"{a[:4]}={n}")
        print(f"  ICML {year}: total={len(df)}  " + "  ".join(parts))

    datasets = [{"label": a, "data": pct[a], "backgroundColor": c}
                for a, c in zip(archetypes, kit.ARCHETYPE_GROUP_COLORS)]
    html = kit.build_page(
        title=f"ICML Paper Archetypes {YEARS[0]}–{YEARS[-1]}",
        footer=kit.ARCHETYPE_FOOTER + f"Main conference only. {SOURCE}",
        script=kit._STACKED_SCRIPT.format(
            years_json=json.dumps([str(y) for y in YEARS]),
            datasets_json=json.dumps(datasets),
        ),
    )
    print("Rendering chart …")
    kit.screenshot_html(html, output_path)


def plot_trending_topics_ai_safety(output_path: Path, top_n: int = 12):
    df = load_year(FOCUS_YEAR)
    core = kit.matches(df, kit.AI_SAFETY)
    added = kit.matches(df, "|".join(f"(?:{p})" for p in kit.NEW_SAFETY_DOMAINS.values()))
    subset = df[core | added]
    total = len(subset)
    print(f"ICML {FOCUS_YEAR} AI safety papers: {total:,} "
          f"({int(core.sum()):,} by the ICLR terms + {total - int(core.sum())} via the new domains)")

    # Sub-topics on title + keywords only, as in the ICLR table.
    text = (subset["Title"] + " " + subset["Keywords"]).str.lower()
    ranked = sorted(
        ((name, int(text.str.contains(pattern, regex=True).sum()))
         for name, pattern in kit.SAFETY_TOPICS.items()),
        key=lambda kv: kv[1], reverse=True)
    for name, count in ranked:
        print(f"  {count:5d} ({100 * count / total:5.1f}%)  {name}")
    top = ranked[:top_n]
    missing = [n for n in kit.NEW_SAFETY_DOMAINS if n not in dict(top)]
    if missing:
        print(f"  note: outside the top {top_n}: {', '.join(missing)}")

    html = kit.build_table_page(
        title=f"ICML {FOCUS_YEAR} — Top {top_n} AI Safety Topics",
        footer=(
            f"Among {total:,} accepted AI Safety &amp; Alignment papers (safety-related terms in title, "
            f"keywords, primary area or program topic). "
            f"Includes three domains beyond the ICLR list: evaluation &amp; auditing of AI systems, "
            f"trust &amp; calibration, verification &amp; certification. "
            f"Sub-topics matched on title and keywords; a paper can match several. {SOURCE}"
        ),
        topics=top, total=total,
    )
    print("Rendering table …")
    kit.screenshot_html(html, output_path)


# ---------------------------------------------------------------------------
# Registry + main
# ---------------------------------------------------------------------------

PLOTS = {
    "number_of_papers": plot_number_of_papers,
    "contribution_archetypes": plot_contribution_archetypes,
    "trending_topics_ai_safety": plot_trending_topics_ai_safety,
}


def main():
    if len(sys.argv) < 2:
        print("Usage: python icml_2026/src/generate_plot.py <plot_name | all>")
        print("Available plots:", ", ".join(PLOTS))
        sys.exit(1)
    PLOTS_DIR.mkdir(exist_ok=True)
    names = list(PLOTS) if sys.argv[1] == "all" else [sys.argv[1]]
    for name in names:
        if name not in PLOTS:
            print(f"Unknown plot '{name}'. Available: {', '.join(PLOTS)}")
            sys.exit(1)
        PLOTS[name](PLOTS_DIR / f"{name}.png")


if __name__ == "__main__":
    main()
