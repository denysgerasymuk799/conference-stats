"""Load accepted main-track papers from the ICLR, ICML and NeurIPS spreadsheets."""

import re
from pathlib import Path

import pandas as pd

import importlib.util

from taxonomy import SAFETY_TOPICS, is_evaluation, is_healthcare, safety_marker, safety_topics

SAFETY_TOPIC_ORDER = list(SAFETY_TOPICS)

REPO = Path(__file__).resolve().parents[2]
YEARS = [2022, 2023, 2024, 2025, 2026]
_spec = importlib.util.spec_from_file_location("iclr_archetypes", REPO / "iclr_2026/src/classify_archetypes.py")
_archetypes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_archetypes)

CONFERENCES = {
    "ICLR":    REPO / "iclr_2026/data/ICLR_{year}.xlsx",
    "ICML":    REPO / "icml_2026/data/ICML_{year}.xlsx",
    "NeurIPS": REPO / "neurips_2026/data/NeurIPS_{year}.xlsx",
}


def _clean(s: pd.Series) -> pd.Series:
    # Areas / keywords arrive in snake_case or comma lists; normalise whitespace.
    return (s.fillna("").astype(str).str.lower().str.replace("_", " ")
            .str.replace(r"\s+", " ", regex=True))


def load(conference: str, year: int) -> pd.DataFrame:
    df = pd.read_excel(str(CONFERENCES[conference]).format(year=year))
    if "Track" in df.columns:                      # NeurIPS: main track only
        df = df[df["Track"].fillna("Main") == "Main"]
    df = df.copy()
    df["Conference"], df["Year"] = conference, year
    df["_head"] = _clean(df["Title"])               # title only: keywords are missing in some venues/years
    df["_abstract"] = _clean(df["Abstract"])
    df["_norm_title"] = df["Title"].fillna("").astype(str).str.lower().map(lambda t: re.sub(r"[^a-z0-9]", "", t))
    df["Topics"] = [safety_topics(h, a) for h, a in zip(df["_head"], df["_abstract"])]
    df["Marker"] = [safety_marker(h, a) for h, a in zip(df["_head"], df["_abstract"])]
    # Evaluation papers (benchmarks, audits, evaluation studies) count as AI safety
    # even when their subject is not safety, but papers proposing new methods do not.
    df["Archetype"] = [_archetypes.classify(a, "") for a in df["_abstract"]]
    df["Evaluation"] = [is_evaluation(h, a, k) for h, a, k in zip(df["_head"], df["_abstract"], df["Archetype"])]
    df["Topics"] = [t if not e or "Evaluation & Auditing" in t else
                    [x for x in SAFETY_TOPIC_ORDER if x in t or x == "Evaluation & Auditing"]
                    for t, e in zip(df["Topics"], df["Evaluation"])]
    df["Safety"] = df["Topics"].map(bool) | df["Marker"]
    df["Healthcare"] = [is_healthcare(h, a) for h, a in zip(df["_head"], df["_abstract"])]
    return df[["Conference", "Year", "Title", "Abstract", "_head", "_abstract", "_norm_title",
               "Topics", "Marker", "Archetype", "Evaluation", "Safety", "Healthcare"] + [c for c in ("OpenReview URL",) if c in df.columns]]


def load_all(years=YEARS) -> pd.DataFrame:
    return pd.concat([load(c, y) for y in years for c in CONFERENCES], ignore_index=True)
