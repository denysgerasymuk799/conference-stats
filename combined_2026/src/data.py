"""Load accepted main-track papers from the ICLR, ICML and NeurIPS spreadsheets."""

import re
from pathlib import Path

import pandas as pd

from taxonomy import is_healthcare, safety_marker, safety_topics

REPO = Path(__file__).resolve().parents[2]
YEARS = [2022, 2023, 2024, 2025, 2026]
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
    df["Safety"] = df["Topics"].map(bool) | df["Marker"]
    df["Healthcare"] = [is_healthcare(h, a) for h, a in zip(df["_head"], df["_abstract"])]
    return df[["Conference", "Year", "Title", "Abstract", "_head", "_abstract", "_norm_title",
               "Topics", "Marker", "Safety", "Healthcare"] + [c for c in ("OpenReview URL",) if c in df.columns]]


def load_all(years=YEARS) -> pd.DataFrame:
    return pd.concat([load(c, y) for y in years for c in CONFERENCES], ignore_index=True)
