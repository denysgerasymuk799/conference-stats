"""
Combined ICLR + ICML + NeurIPS charts (accepted main-track papers).

Plots
-----
  trending_topics_ai_safety   2026 AI-safety topics, all three venues together
  number_of_papers            2022–2026 totals, AI safety, healthcare & life sciences

Topics and categories are matched on title + abstract with the rules in
taxonomy.py (a term in the title, or at least two mentions in the abstract).

Usage
-----
  python combined_2026/src/generate_plot.py all
  python combined_2026/src/generate_plot.py trending_topics_ai_safety

Also writes combined_2026/data/AI_Safety_Papers_2026.xlsx: every 2026 paper
counted as AI safety, with its topics, so each bar can be inspected.
"""

import importlib.util
import json
import sys
import tempfile
import warnings
from pathlib import Path

import pandas as pd
from playwright.sync_api import sync_playwright

warnings.filterwarnings("ignore", message="This pattern is interpreted as a regular expression")

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
import data  # noqa: E402
from taxonomy import SAFETY_TOPICS  # noqa: E402

ROOT = SRC.parent
PLOTS_DIR = ROOT / "plots"
DATA_DIR = ROOT / "data"
FOCUS_YEAR = 2026
VENUES = "ICLR, ICML and NeurIPS"
SOURCE = "Source: OpenReview, iclr.cc, icml.cc, neurips.cc."

# Chart templates and palette from the NeurIPS script, so all charts match.
_spec = importlib.util.spec_from_file_location("neurips_plot", ROOT.parent / "neurips_2026/src/generate_plot.py")
kit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kit)

_CACHE: dict = {}


def papers() -> pd.DataFrame:
    if "df" not in _CACHE:
        print("Loading and classifying ICLR, ICML and NeurIPS 2022–2026 …")
        _CACHE["df"] = data.load_all()
    return _CACHE["df"]


def screenshot(html: str, output_path: Path, height: int = 628):
    """Render to a 1980-px-wide PNG (2× device pixel ratio)."""
    PLOTS_DIR.mkdir(exist_ok=True)
    html = html.replace("height: 628px", f"height: {height}px")
    with tempfile.NamedTemporaryFile(suffix=".html", mode="w", encoding="utf-8", delete=False) as f:
        f.write(html)
        tmp = Path(f.name)
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": 990, "height": height}, device_scale_factor=2)
            page.goto(tmp.as_uri(), wait_until="load")
            page.screenshot(path=str(output_path), clip={"x": 0, "y": 0, "width": 990, "height": height})
            browser.close()
    finally:
        tmp.unlink(missing_ok=True)
    print(f"Saved → {output_path}")


def plot_trending_topics_ai_safety(output_path: Path):
    df = papers()
    year = df[df["Year"] == FOCUS_YEAR]
    subset = year[year["Safety"]]
    total = len(subset)
    counts = subset["Topics"].explode().value_counts()
    ranked = [(name, int(counts.get(name, 0))) for name in SAFETY_TOPICS]
    ranked.sort(key=lambda kv: kv[1], reverse=True)

    by_venue = year.groupby("Conference").agg(n=("Title", "size"), s=("Safety", "sum"))
    print(f"{FOCUS_YEAR}: {len(year):,} accepted papers, {total:,} AI safety ({total / len(year):.1%})")
    for conf, r in by_venue.iterrows():
        print(f"  {conf:8} {int(r.s):5,} / {int(r.n):5,}  ({r.s / r.n:.1%})")
    for name, n in ranked:
        print(f"  {n:5d} ({100 * n / total:5.1f}%)  {name}")

    DATA_DIR.mkdir(exist_ok=True)
    out = subset.assign(Topics=subset["Topics"].map("; ".join))
    cols = ["Conference", "Title", "Topics", "Abstract"] + [c for c in ("OpenReview URL",) if c in out.columns]
    out[cols].sort_values(["Topics", "Conference", "Title"]).to_excel(
        DATA_DIR / f"AI_Safety_Papers_{FOCUS_YEAR}.xlsx", index=False)
    print(f"Saved → {DATA_DIR / f'AI_Safety_Papers_{FOCUS_YEAR}.xlsx'}")

    html = kit.build_table_page(
        title=f"ICLR + ICML + NeurIPS {FOCUS_YEAR} — AI Safety Topics",
        footer=(
            f"Among {total:,} AI-safety papers out of {len(year):,} accepted at {VENUES} {FOCUS_YEAR} (main tracks). "
            f"A topic counts when its terms appear in the title or at least twice in the abstract, so passing "
            f"mentions are not counted; a paper can match several topics. <strong>Evaluation &amp; Auditing</strong> "
            f"includes all benchmark, audit and evaluation papers (safety-related or not), but not papers proposing "
            f"new methods. {SOURCE}"
        ),
        topics=ranked, total=total,
    ).replace("height: 36px", "height: 31px")
    print("Rendering table …")
    screenshot(html, output_path, height=830)


def plot_number_of_papers(output_path: Path):
    df = papers()
    g = df.groupby("Year").agg(total=("Title", "size"), safety=("Safety", "sum"), health=("Healthcare", "sum"))
    for y, r in g.iterrows():
        print(f"  {y}: total={r.total:6,}  ai_safety={r.safety:5,} ({r.safety / r.total:.1%})  "
              f"healthcare={r.health:5,} ({r.health / r.total:.1%})")
    years = [str(y) for y in g.index]
    script = kit._LINE_SCRIPT.format(
        years_json=json.dumps(years),
        series_json=json.dumps([
            {"label": "Total Accepted", "data": [int(v) for v in g.total], "color": kit.C_TOTAL},
            {"label": "AI Safety & Alignment", "data": [int(v) for v in g.safety], "color": kit.C_SAFETY},
            {"label": "Healthcare & Life Sciences", "data": [int(v) for v in g.health], "color": kit.C_HEALTH},
        ]),
    )
    html = kit.build_page(
        title=f"ICLR + ICML + NeurIPS Accepted Papers {years[0]}–{years[-1]}",
        footer=(
            "<strong>AI Safety &amp; Alignment:</strong> papers matching any of the 20 AI-safety topics "
            "(alignment, jailbreaks, guardrails, interpretability, privacy, unlearning, robustness, …), including "
            "benchmark, audit and evaluation papers. "
            "<strong>Healthcare &amp; Life Sciences:</strong> medical, clinical, biological, genomic, protein, "
            "drug or neuroscience terms. Matched in the title or at least twice in the abstract. "
            f"Main tracks only. {SOURCE}"
        ),
        script=script,
    )
    print("Rendering chart …")
    screenshot(html, output_path)


PLOTS = {
    "trending_topics_ai_safety": plot_trending_topics_ai_safety,
    "number_of_papers": plot_number_of_papers,
}


def main():
    names = sys.argv[1:] or ["all"]
    if names == ["all"]:
        names = list(PLOTS)
    for name in names:
        if name not in PLOTS:
            sys.exit(f"Unknown plot '{name}'. Options: all, {', '.join(PLOTS)}")
        print(f"\n=== {name} ===")
        PLOTS[name](PLOTS_DIR / f"{name}.png")


if __name__ == "__main__":
    main()
