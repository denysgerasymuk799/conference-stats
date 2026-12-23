"""
Generate LinkedIn-ready charts from NeurIPS acceptance data.

Usage:
    python neurips_2026/src/generate_plot.py <plot_name>
    python neurips_2026/src/generate_plot.py all

Available plots:
    number_of_papers           – Total, AI Safety and Healthcare accepted papers per year (2022–2026)
    time_series_vs_cv          – NeurIPS 2026: Time-Series & Temporal AI vs Computer Vision papers
    biosignal_vs_health_imaging – NeurIPS 2026: Biosignal vs Health Imaging papers

All counts use the main track (the "NeurIPS.cc/<year>/Conference" group), so
the years are comparable; the 2026 Evaluations & Datasets and Position Paper
tracks are in the spreadsheet but excluded here.

A paper is matched on its Title, Keywords, Primary Area and the neurips.cc
program Topic ("Applications->Time Series"), case-insensitively — the ICLR
fields plus the program's finer subject taxonomy, which fills gaps in the
OpenReview metadata: NeurIPS 2026 notes carry no author keywords and 2022–2023
notes carry no primary area (2022 also has no program topic).  Secondary areas
are not used: they mark side interests, not what a paper is about.
"""

import json
import re
import sys
import tempfile
from pathlib import Path

import pandas as pd
from playwright.sync_api import sync_playwright

SRC_DIR = Path(__file__).parent
DATA_DIR = SRC_DIR.parent / "data"
PLOTS_DIR = SRC_DIR.parent / "plots"
VENDOR_DIR = SRC_DIR / "vendor"

YEARS = [2022, 2023, 2024, 2025, 2026]
FOCUS_YEAR = 2026
MAIN_TRACK = "Main"
MATCH_FIELDS = ("Title", "Keywords", "Primary Area", "Topic")


def _vendor_js(filename: str) -> str:
    return (VENDOR_DIR / filename).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_year(year: int) -> pd.DataFrame:
    path = DATA_DIR / f"NeurIPS_{year}.xlsx"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path} — run: python neurips_2026/src/fetch_neurips_openreview.py {year}")
    df = pd.read_excel(path).fillna("")
    df = df[df["Track"] == MAIN_TRACK].copy()
    # Areas arrive in snake_case ("ai_4_health"); make underscores word breaks.
    df["_text"] = (
        df[[c for c in MATCH_FIELDS if c in df.columns]]
        .astype(str).agg(" ".join, axis=1).str.lower().str.replace("_", " ")
    )
    df["_title"] = df["Title"].astype(str).str.lower()
    return df


def matches(df: pd.DataFrame, pattern: str, field: str = "_text") -> pd.Series:
    return df[field].str.contains(pattern, regex=True)


def _terms(words: list[str]) -> str:
    """Substring terms (as in the ICLR charts) → one escaped alternation."""
    return "|".join(re.escape(w) for w in words)


# ---------------------------------------------------------------------------
# Category definitions
# ---------------------------------------------------------------------------

# Same term lists as iclr_2026/src/generate_plot.py, so the two conferences are
# measured the same way.  "sociotechnical" is added because that is what the
# NeurIPS 2026 primary area covering safety, fairness and societal impact is
# called ("sociotechnical_ai").
HEALTHCARE_TERMS = [
    "health", "medic", "clinic", "patient", "disease", "diagnos",
    "treatment", "therapy", "drug", "cancer", "tumor", "tumour",
    "hospital", "biomedic", "ehr", "radiology", "pathology",
    "covid", "pandemic", "surgical", "surgery", "pharmaceu",
    "biology", "biological", "bioinformatic", "protein", "molecular",
    "molecule", "genomic", "genome", "neurosci",
    "eeg", "ecg", "electrocard", "biosignal", "fmri", "mri",
    "epilepsy", "cardiac", "cardio", "ultrasound", "physiolog",
    "anatomy", "anatomical", "mental health", "intensive care",
    "glucose", "respiratory", "wearable", "sleep", "spine", "spinal",
    "survival analysis",
]

AI_SAFETY_TERMS = [
    "privacy", "jailbreak", "explainab",
    "ai safety", "alignment", "adversarial", "fairness", "trustworthy",
    "interpretab", "hallucination", "red team", "value alignment",
    "reward hacking", "decepti", "safety", "toxic", "harmful",
    "societal", "ethic", "sociotechnical",
    "unlearn", "backdoor", "bias", "watermark", "poison", "attack", "vulnerab",
]

HEALTHCARE = _terms(HEALTHCARE_TERMS)
AI_SAFETY = _terms(AI_SAFETY_TERMS)

# Time-series & temporal AI: data indexed by time — forecasting, temporal /
# spatio-temporal modelling, event sequences, longitudinal records — plus the
# program topic "Applications->Time Series".  "Temporal logic" is excluded (a
# formal-methods term, not temporal data).
TIME_SERIES = (
    r"time[- ]series|\btsfms?\b|forecast|temporal(?! logic)|point process|hawkes"
    r"|longitudinal|irregularly[- ]sampled|trajectory prediction"
    r"|traffic (?:flow|prediction|forecast)|\beegs?\b|\becgs?\b|biosignal"
)

# Computer vision: the "computer_vision" primary area, any "Computer Vision->…"
# program topic, or a vision term in the title.  Word boundaries keep
# "supervision" / "revision" out.
COMPUTER_VISION = (
    r"computer vision|\bimages?\b|\bimaging\b|\bvideos?\b|\bvisual|\bvision\b"
    r"|\b3d\b|point clouds?|segmentation|object detection|\bpixels?\b|\bcameras?\b"
    r"|gaussian splatting|\bnerfs?\b|radiance fields?|depth estimation"
    r"|pose estimation|optical flow|\bscenes?\b|text-to-image"
)

# Biosignals: physiological recordings — EEG / MEG / ECoG / ECG / EMG / PPG,
# electrophysiology, wearables, BCIs, polysomnography.
BIOSIGNAL = (
    r"\beegs?\b|\bmeg\b|\becog\b|\bieeg\b|\becgs?\b|\bekg\b|\bemg\b|\beog\b"
    r"|\bppg\b|\bfnirs\b|electroencephalogra|electrocardiogra|electromyogra"
    r"|photoplethysmogra|bio-?signals?|physiological (?:signals?|time series|recordings?)"
    r"|electrophysiolog|wearable|heart rate|brain[- ]computer interfaces?|\bbcis?\b"
    r"|polysomnogra|sleep stag"
)

# Health imaging: clinical imaging modalities — radiology, CT, MRI, X-ray,
# ultrasound, histopathology / whole-slide images, ophthalmic, dermatology,
# endoscopy, and generic "medical image/vision" work.  fMRI brain decoding is
# neuroscience rather than clinical imaging and is not counted.
HEALTH_IMAGING = (
    r"medical imag|(?:medical|clinical|biomedical) (?:vision|visual|scans?)"
    r"|radiolog|radiograph|\bmri\b|magnetic resonance|\bct\b|\bcbct\b|computed tomography"
    r"|chest x-?rays?|x-?ray (?:images?|imaging|reports?)|ultrasound|sonograph"
    r"|echocardiogra|histopatholog|computational pathology|whole[- ]slide|\bwsis?\b"
    r"|pathology (?:images?|slides?)|mammogra|dermatolog|dermoscop|skin lesion"
    r"|retinal fundus|fundus (?:images?|photograph)|optical coherence tomography"
    r"|ophthalm|endoscop|colonoscop|polyp|positron emission|\bpet[/ -]ct\b"
    r"|tumou?r segmentation|lesion segmentation|organ segmentation|surgical video"
)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

_PAGE = """\
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 990px; height: 628px; overflow: hidden; background: #ffffff;
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Helvetica Neue', Arial, sans-serif;
  }}
  .card {{
    width: 990px; height: 628px; padding: 44px 56px 36px 56px;
    background: #ffffff; display: flex; flex-direction: column;
  }}
  .title {{
    font-size: 30px; font-weight: 800; color: #111827; line-height: 1.2;
    letter-spacing: -0.5px; margin-bottom: {title_gap}px;
  }}
  .subtitle {{ font-size: 16px; color: #6b7280; margin-bottom: 18px; }}
  .subtitle strong {{ color: #111827; font-weight: 700; }}
  .chart-wrap {{ flex: 1; position: relative; min-height: 0; }}
  .rule {{ height: 1px; background: #e5e7eb; margin-top: 14px; margin-bottom: 10px; }}
  .footer {{ font-size: 12.5px; color: #6b7280; line-height: 1.55; }}
  .footer strong {{ font-weight: 700; color: #374151; }}
</style>
<script>{chartjs_js}</script>
<script>{datalabels_js}</script>
</head>
<body>
<div class="card">
  <div class="title">{title}</div>
  {subtitle}
  <div class="chart-wrap"><canvas id="myChart"></canvas></div>
  <div class="rule"></div>
  <div class="footer">{footer}</div>
</div>
<script>
  Chart.register(ChartDataLabels);
  {script}
</script>
</body>
</html>
"""

# Line chart — same design as the ICLR "number_of_papers" chart.
_LINE_SCRIPT = """
  const YEARS = {years_json};
  const SERIES = {series_json};
  const last = YEARS.length - 1;

  new Chart(document.getElementById('myChart').getContext('2d'), {{
    type: 'line',
    data: {{
      labels: YEARS,
      datasets: SERIES.map(s => ({{
        label: s.label,
        data: s.data,
        borderColor: s.color,
        backgroundColor: 'transparent',
        borderWidth: 3,
        pointRadius: 7,
        pointHoverRadius: 9,
        pointBackgroundColor: s.color,
        pointBorderColor: '#fff',
        pointBorderWidth: 2.5,
        tension: 0.3,
        datalabels: {{
          display: ctx => ctx.dataIndex === last,
          anchor: 'center', align: 'right', offset: 14,
          color: s.color,
          font: {{ size: 15, weight: '800' }},
          formatter: v => v.toLocaleString('en-US'),
        }},
      }})),
    }},
    options: {{
      responsive: true, maintainAspectRatio: false, animation: false,
      layout: {{ padding: {{ top: 16, right: 90, bottom: 4, left: 0 }} }},
      scales: {{
        y: {{
          beginAtZero: true,
          ticks: {{
            color: '#9ca3af', font: {{ size: 14 }}, maxTicksLimit: 7,
            callback: v => v >= 1000 ? (v / 1000).toFixed(0) + 'k' : v,
          }},
          grid: {{ color: '#f3f4f6', lineWidth: 1.5 }},
          border: {{ display: false }},
        }},
        x: {{
          ticks: {{ color: '#111827', font: {{ size: 16, weight: '700' }}, padding: 8 }},
          grid: {{ display: false }},
          border: {{ display: false }},
        }},
      }},
      plugins: {{
        legend: {{
          position: 'top', align: 'start',
          labels: {{
            color: '#374151', font: {{ size: 14.5, weight: '600' }},
            padding: 24, usePointStyle: true, pointStyleWidth: 12,
          }},
        }},
        tooltip: {{ enabled: false }},
      }},
    }},
  }});
"""

# Horizontal part-of-whole bars: the full accepted-paper count on top, each
# category below it on the same linear scale, labelled with count and share.
_BAR_SCRIPT = """
  const ROWS = {rows_json};
  const TOTAL = {total};

  new Chart(document.getElementById('myChart').getContext('2d'), {{
    type: 'bar',
    data: {{
      labels: ROWS.map(r => r.label),
      datasets: [{{
        data: ROWS.map(r => r.value),
        backgroundColor: ROWS.map(r => r.color),
        borderRadius: 4,
        borderSkipped: 'start',
        barPercentage: 0.62,
        categoryPercentage: 1.0,
        minBarLength: 4,
      }}],
    }},
    options: {{
      indexAxis: 'y',
      responsive: true, maintainAspectRatio: false, animation: false,
      layout: {{ padding: {{ top: 4, right: 200, bottom: 0, left: 0 }} }},
      scales: {{
        x: {{
          beginAtZero: true,
          ticks: {{
            color: '#9ca3af', font: {{ size: 14 }}, maxTicksLimit: 6,
            callback: v => v >= 1000 ? (v / 1000).toFixed(v % 1000 ? 1 : 0) + 'k' : v,
          }},
          grid: {{ color: '#f3f4f6', lineWidth: 1.5 }},
          border: {{ display: false }},
        }},
        y: {{
          ticks: {{ color: '#111827', font: {{ size: 16, weight: '700' }}, padding: 10 }},
          grid: {{ display: false }},
          border: {{ display: false }},
        }},
      }},
      plugins: {{
        legend: {{ display: false }},
        tooltip: {{ enabled: false }},
        datalabels: {{
          anchor: 'end', align: 'right', offset: 10, clamp: false, clip: false,
          color: '#111827',
          font: ctx => ({{ size: 17, weight: '800' }}),
          formatter: (v, ctx) => {{
            const row = ROWS[ctx.dataIndex];
            if (row.isTotal) return v.toLocaleString('en-US') + ' papers';
            return [v.toLocaleString('en-US') + ' papers',
                    (100 * v / TOTAL).toFixed(1) + '% of all accepted'];
          }},
          textAlign: 'left',
        }},
      }},
    }},
  }});
"""


def build_page(title: str, footer: str, script: str, subtitle: str = "") -> str:
    return _PAGE.format(
        title=title,
        title_gap=6 if subtitle else 22,
        subtitle=f'<div class="subtitle">{subtitle}</div>' if subtitle else "",
        footer=footer,
        script=script,
        chartjs_js=_vendor_js("chartjs.min.js"),
        datalabels_js=_vendor_js("datalabels.min.js"),
    )


def screenshot_html(html: str, output_path: Path):
    """Render to a 1980×1256 PNG (2× device pixel ratio)."""
    PLOTS_DIR.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".html", mode="w",
                                     encoding="utf-8", delete=False) as f:
        f.write(html)
        tmp_path = Path(f.name)
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": 990, "height": 628},
                                    device_scale_factor=2)
            page.goto(tmp_path.as_uri(), wait_until="load")
            page.screenshot(path=str(output_path),
                            clip={"x": 0, "y": 0, "width": 990, "height": 628})
            browser.close()
    finally:
        tmp_path.unlink(missing_ok=True)
    print(f"Saved → {output_path}")


# ---------------------------------------------------------------------------
# Plot definitions
# ---------------------------------------------------------------------------

C_TOTAL = "#5046e5"     # indigo — matches the ICLR charts
C_SAFETY = "#f97316"    # orange
C_HEALTH = "#0891b2"    # cyan
C_ALL = "#cbd5e1"       # neutral reference bar
C_TS = "#f97316"
C_CV = "#5046e5"
C_BIO = "#db2777"
C_IMG = "#0891b2"


def plot_number_of_papers(output_path: Path):
    print("Loading data …")
    totals, safety, health = [], [], []
    for year in YEARS:
        df = load_year(year)
        totals.append(len(df))
        safety.append(int(matches(df, AI_SAFETY).sum()))
        health.append(int(matches(df, HEALTHCARE).sum()))
        print(f"  NeurIPS {year}: total={totals[-1]:5d}  ai_safety={safety[-1]:5d}  "
              f"healthcare={health[-1]:4d}")

    script = _LINE_SCRIPT.format(
        years_json=json.dumps([str(y) for y in YEARS]),
        series_json=json.dumps([
            {"label": "Total Accepted", "data": totals, "color": C_TOTAL},
            {"label": "AI Safety & Alignment", "data": safety, "color": C_SAFETY},
            {"label": "Healthcare & Life Sciences", "data": health, "color": C_HEALTH},
        ]),
    )
    html = build_page(
        title=f"NeurIPS Accepted Papers {YEARS[0]}–{YEARS[-1]}",
        footer=(
            "<strong>Healthcare & Life Sciences:</strong> papers with medical, clinical, biological, or "
            "life-science keywords in title, keywords, primary area, or program topic.<br>"
            "<strong>AI Safety & Alignment:</strong> papers with safety, alignment, fairness, "
            "interpretability, or adversarial keywords. Main track only. Source: OpenReview, neurips.cc."
        ),
        script=script,
    )
    print("Rendering chart …")
    screenshot_html(html, output_path)


def _comparison(output_path: Path, title: str, rows: list, footer: str):
    df = load_year(FOCUS_YEAR)
    total = len(df)
    data = [{"label": "All accepted papers", "value": total, "color": C_ALL, "isTotal": True}]
    masks = {}
    for label, pattern, color in rows:
        masks[label] = matches(df, pattern)
        n = int(masks[label].sum())
        data.append({"label": label, "value": n, "color": color, "isTotal": False})
        print(f"  {label:<28} {n:5d}  ({n / total:.1%} of {total})")
    (a, ma), (b, mb) = masks.items()
    print(f"  overlap (both)               {int((ma & mb).sum()):5d}")

    html = build_page(
        title=title,
        subtitle=f"Accepted main-track papers at NeurIPS {FOCUS_YEAR}, "
                 f"out of <strong>{total:,}</strong> in total",
        footer=footer,
        script=_BAR_SCRIPT.format(rows_json=json.dumps(data), total=total),
    )
    print("Rendering chart …")
    screenshot_html(html, output_path)


def plot_time_series_vs_cv(output_path: Path):
    print(f"NeurIPS {FOCUS_YEAR} — time-series vs computer vision")
    _comparison(
        output_path,
        title="Time-Series & Temporal AI vs Computer Vision",
        rows=[
            ("Computer Vision", COMPUTER_VISION, C_CV),
            ("Time-Series & Temporal AI", TIME_SERIES, C_TS),
        ],
        footer=(
            "<strong>Time-Series & Temporal AI:</strong> time-series, forecasting, temporal / spatio-temporal, "
            "point-process, longitudinal or EEG/ECG terms in the title, or the Time Series program topic.<br>"
            "<strong>Computer Vision:</strong> Computer Vision primary area or program topic, or image, video, "
            "visual, 3D or segmentation terms in the title. A paper can be in both. "
            "Source: OpenReview, neurips.cc."
        ),
    )


def plot_biosignal_vs_health_imaging(output_path: Path):
    print(f"NeurIPS {FOCUS_YEAR} — biosignal vs health imaging")
    _comparison(
        output_path,
        title="Biosignals vs Health Imaging",
        rows=[
            ("Health Imaging", HEALTH_IMAGING, C_IMG),
            ("Biosignals", BIOSIGNAL, C_BIO),
        ],
        footer=(
            "<strong>Biosignals:</strong> EEG, MEG, ECoG, ECG, EMG, PPG, electrophysiology, wearable-sensor "
            "or brain-computer-interface terms in the title.<br>"
            "<strong>Health Imaging:</strong> medical imaging, radiology, CT, MRI, chest X-ray, ultrasound, "
            "histopathology / whole-slide, ophthalmic, dermatology or endoscopy terms in the title "
            "(fMRI brain decoding excluded). Source: OpenReview, neurips.cc."
        ),
    )


# ---------------------------------------------------------------------------
# Registry + main
# ---------------------------------------------------------------------------

PLOTS = {
    "number_of_papers": plot_number_of_papers,
    "time_series_vs_cv": plot_time_series_vs_cv,
    "biosignal_vs_health_imaging": plot_biosignal_vs_health_imaging,
}


def main():
    if len(sys.argv) < 2:
        print("Usage: python neurips_2026/src/generate_plot.py <plot_name | all>")
        print("Available plots:", ", ".join(PLOTS))
        sys.exit(1)
    names = list(PLOTS) if sys.argv[1] == "all" else [sys.argv[1]]
    for name in names:
        if name not in PLOTS:
            print(f"Unknown plot '{name}'. Available: {', '.join(PLOTS)}")
            sys.exit(1)
        PLOTS[name](PLOTS_DIR / f"{name}.png")


if __name__ == "__main__":
    main()
