"""
Fetch NeurIPS accepted-paper metadata and save one spreadsheet per year to
data/NeurIPS_<year>.xlsx.

Two public sources, merged on the OpenReview forum id
-----------------------------------------------------
1. OpenReview (authoritative: decides which papers are accepted) → title,
   authors, abstract, primary / secondary area, keywords, TL;DR, contribution
   type, lay summary and the official venue label ("NeurIPS 2026 oral" /
   "... spotlight" / "... poster", "NeurIPS 2022 Accept").

   The plain /notes endpoint is behind a Cloudflare Turnstile challenge for
   anonymous clients, so this script uses the still-open /notes/search
   endpoint (API v2 for 2023+, API v1 for 2022).  Search needs a term, so it
   sweeps a list of stop-words and unions the results until several
   consecutive terms stop contributing new papers.  Public rejected
   submissions ("Submitted to NeurIPS 2026") are dropped by venue label.

2. neurips.cc virtual-site program (enrichment only) → per-author
   institutions, the program "topic" taxonomy ("Applications->Time Series",
   2023+), presentation type, site (NeurIPS 2026 ran in Sydney, Atlanta and
   Paris), poster session, room and poster number.  The static program JSON is
   complete for every year; if the live file is truncated or the site is down
   the newest complete Wayback snapshot is used.  Pass --no-program to skip
   neurips.cc entirely (those columns are then left blank).

   The two sources are cross-checked on every run: accepted papers with no
   program event, program events with no accepted OpenReview paper, and oral
   designations that disagree are reported.

Which tracks are fetched
------------------------
* 2026: the main track, the Evaluations & Datasets track and the Position
  Paper track (column "Track").
* 2022-2025: the main track only, which is what the year-over-year plot uses.

Usage:
    python neurips_2026/src/fetch_neurips_openreview.py [year ...] [--refresh] [--no-program]
"""

import ast
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

DATA_DIR = Path(__file__).parent.parent / "data"
CACHE_DIR = DATA_DIR / "cache"

OPENREVIEW_FORUM = "https://openreview.net/forum?id="
OPENREVIEW_PDF = "https://openreview.net/pdf?id="
OPENREVIEW_SEARCH_V2 = "https://api2.openreview.net/notes/search"
OPENREVIEW_SEARCH_V1 = "https://api.openreview.net/notes/search"
NEURIPS_STATIC = "https://neurips.cc/static/virtual/data/neurips-{year}-orals-posters.json"
WAYBACK_CDX = "http://web.archive.org/cdx/search/cdx"
WAYBACK_RAW = "https://web.archive.org/web/{ts}id_/{url}"

USER_AGENT = "conference-stats/1.0"

YEARS = [2022, 2023, 2024, 2025, 2026]

# OpenReview groups per track.  Only 2026 is fetched with its side tracks.
MAIN_TRACK = "Main"
TRACKS = {
    2026: {
        MAIN_TRACK:               "NeurIPS.cc/2026/Conference",
        "Evaluations & Datasets": "NeurIPS.cc/2026/Evaluations_and_Datasets_Track",
        "Position":               "NeurIPS.cc/2026/Position_Paper_Track",
    },
}

# Conference sites → local timezone for the schedule columns.  Multi-site years
# prefix the session name with the site ("Sydney Poster Session 5").
SITE_TZ = {
    "Sydney":      "Australia/Sydney",
    "Atlanta":     "America/New_York",
    "Paris":       "Europe/Paris",
    "San Diego":   "America/Los_Angeles",
    "Mexico City": "America/Mexico_City",
}
DEFAULT_SITE = {
    2022: ("New Orleans", "America/Chicago"),
    2023: ("New Orleans", "America/Chicago"),
    2024: ("Vancouver", "America/Vancouver"),
    2025: ("San Diego", "America/Los_Angeles"),
    2026: ("Sydney", "Australia/Sydney"),
}

# Stop-words swept through OpenReview search, most- to least-frequent.
SEARCH_TERMS = [
    "a", "the", "we", "and", "of", "to", "in", "for", "that", "is", "on",
    "with", "this", "by", "as", "are", "from", "it", "our", "can", "which",
    "model", "learning", "data", "method", "results", "propose", "show",
]
SEARCH_PAGE = 1000
DRY_TERMS = 3          # stop after this many consecutive terms add nothing
THROTTLE = {"v2": 2.0, "v1": 13.0}   # API v1 allows ~5 requests per minute

# openpyxl rejects control characters (U+0000–U+001F except \t \n \r, plus U+007F)
_ILLEGAL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_FORUM_ID = re.compile(r"[?&]id=([A-Za-z0-9_-]+)")


def _clean(s: str) -> str:
    return _ILLEGAL_CHARS.sub("", s).strip()


def tracks_for(year: int) -> dict:
    return TRACKS.get(year, {MAIN_TRACK: f"NeurIPS.cc/{year}/Conference"})


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def _get_json(url: str, timeout: int = 120, retries: int = 7):
    """GET JSON with retries and back-off on rate limiting."""
    delay = 15.0
    last = None
    for _attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code not in (429, 500, 502, 503, 504):
                raise
        except Exception as exc:            # transient network errors
            last = exc
        time.sleep(delay)
        delay = min(delay * 2, 120)
    raise RuntimeError(f"GET failed after retries: {url} ({last})")


def _cached(name: str, refresh: bool, produce):
    """Read `name` from data/cache/, otherwise call `produce()` and store it."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / name
    if path.exists() and not refresh:
        print(f"  (cached) {path.relative_to(DATA_DIR.parent)}")
        return json.loads(path.read_text())
    value = produce()
    path.write_text(json.dumps(value))
    return value


# ---------------------------------------------------------------------------
# OpenReview search sweep
# ---------------------------------------------------------------------------

def _search_page(api: str, term: str, group: str, offset: int) -> list:
    base = OPENREVIEW_SEARCH_V2 if api == "v2" else OPENREVIEW_SEARCH_V1
    params = urllib.parse.urlencode({
        "term": term,
        "group": group,
        "source": "forum",
        "limit": SEARCH_PAGE,
        "offset": offset,
    })
    return _get_json(f"{base}?{params}").get("notes", [])


def fetch_openreview_notes(year: int, group: str) -> dict:
    """Return {forum_id: note} for every public note in an OpenReview group."""
    api = "v2" if year >= 2023 else "v1"
    pause = THROTTLE[api]
    notes: dict[str, dict] = {}
    dry = 0

    for term in SEARCH_TERMS:
        before = len(notes)
        offset = 0
        while True:
            page = _search_page(api, term, group, offset)
            for note in page:
                notes[note.get("forum") or note["id"]] = note
            time.sleep(pause)
            if len(page) < SEARCH_PAGE:
                break
            offset += SEARCH_PAGE

        added = len(notes) - before
        print(f"  term {term!r:<12} → {len(notes)} unique notes (+{added})")
        dry = dry + 1 if added == 0 else 0
        if dry >= DRY_TERMS:
            break

    return notes


# ---------------------------------------------------------------------------
# neurips.cc program (enrichment)
# ---------------------------------------------------------------------------

def _is_complete(payload) -> bool:
    return (
        isinstance(payload, dict)
        and payload.get("next") in (None, "")
        and len(payload.get("results", [])) == payload.get("count")
    )


def _wayback_snapshot(url: str) -> dict | None:
    """Newest archived copy of `url` that is a complete (unpaginated) dump."""
    params = urllib.parse.urlencode({
        "url": url.replace("https://", ""),
        "output": "json",
        "fl": "timestamp,statuscode",
        "filter": "statuscode:200",
    })
    try:
        rows = _get_json(f"{WAYBACK_CDX}?{params}", timeout=60, retries=2)
    except Exception as exc:
        print(f"  Wayback index unavailable: {exc}")
        return None
    for ts, _status in sorted((rows or [])[1:], key=lambda r: r[0], reverse=True):
        print(f"  Trying Wayback snapshot {ts} …")
        try:
            payload = _get_json(WAYBACK_RAW.format(ts=ts, url=url), timeout=300, retries=2)
        except Exception as exc:
            print(f"    failed: {exc}")
            continue
        if _is_complete(payload):
            print(f"    complete: {payload['count']} events")
            return payload
    return None


def fetch_program(year: int) -> list:
    """Program events from the neurips.cc virtual site (Wayback if needed)."""
    url = NEURIPS_STATIC.format(year=year)
    print(f"  Fetching {url} …")
    try:
        live = _get_json(url, timeout=120, retries=2)
    except Exception as exc:              # site down → archived copy
        print(f"  → unavailable ({exc})")
        live = {}
    if _is_complete(live):
        print(f"  → complete: {live['count']} events")
        return live["results"]
    if live:
        print(f"  → truncated ({len(live.get('results', []))} of {live.get('count')} events)")
    archived = _wayback_snapshot(url)
    if archived is None:
        print("  WARNING: no complete program found — program columns will be sparse")
        return live.get("results", [])
    merged = {e["id"]: e for e in archived["results"]}
    merged.update({e["id"]: e for e in live.get("results", [])})
    return list(merged.values())


def _forum_ids(event: dict) -> list[str]:
    """Candidate OpenReview forum ids in `paper_url` and the `eventmedia` links."""
    urls = [str(event.get("paper_url") or "")]
    media = event.get("eventmedia") or []
    if isinstance(media, list):
        urls += [str((item or {}).get("uri") or "") for item in media]
    ids = []
    for url in urls:
        if "openreview.net/forum" not in url:
            continue
        match = _FORUM_ID.search(url)
        # Real forum ids are ~10 characters; NeurIPS 2025 oral talks carry
        # placeholders such as "2025-Oral--1028-9adda28f".
        if match and len(match.group(1)) <= 14:
            ids.append(match.group(1))
    return ids


def _event_forum_ids(events: list) -> dict:
    """
    {event id: OpenReview forum id}.  2025+ put the OpenReview link in
    `paper_url`; 2022-2024 point `paper_url` at proceedings.neurips.cc and keep
    the link in `eventmedia`.  Events with only a placeholder link (2025 oral
    talks) inherit the id of the poster event they list in `related_events_ids`.
    """
    resolved = {}
    for event in events:
        ids = _forum_ids(event)
        if ids:
            resolved[str(event.get("id"))] = ids[0]
    for event in events:
        key = str(event.get("id"))
        if key in resolved:
            continue
        related = event.get("related_events_ids") or []
        if isinstance(related, str):
            related = re.findall(r"\d+", related)
        for rid in related:
            if str(rid) in resolved:
                resolved[key] = resolved[str(rid)]
                break
    return resolved


_PRESENTATION_RANK = {"Oral": 3, "Spotlight": 2, "Poster": 1}


def index_program(events: list) -> dict:
    """
    {forum_id: {"poster", "best", "kinds", "group"}}.  Oral papers get a talk
    event in addition to their poster event, so each paper keeps both.
    """
    index: dict[str, dict] = {}
    forum_ids = _event_forum_ids(events)
    for event in events:
        forum_id = forum_ids.get(str(event.get("id")))
        if not forum_id:
            continue
        entry = index.setdefault(forum_id, {"poster": None, "best": None,
                                            "kinds": set(), "group": ""})
        kind = event.get("eventtype")
        entry["kinds"].add(kind)
        entry["group"] = entry["group"] or str(event.get("sourceurl") or "").split("id=")[-1]
        if kind == "Poster" and entry["poster"] is None:
            entry["poster"] = event
        best = entry["best"]
        if best is None or _PRESENTATION_RANK.get(kind, 0) > _PRESENTATION_RANK.get(
                best.get("eventtype"), 0):
            entry["best"] = event
    return index


def _none(value) -> str:
    return "" if value in (None, "None") else str(value)


def _parse_authors(raw) -> list:
    """Program author lists arrive either as lists or as Python-repr strings."""
    if isinstance(raw, list):
        return raw
    if not raw or raw == "None":
        return []
    try:
        value = ast.literal_eval(raw)
        return value if isinstance(value, list) else []
    except (ValueError, SyntaxError):
        return []


def _topic(event: dict | None) -> str:
    topic = _clean(_none((event or {}).get("topic")))
    if topic and "->" not in topic and "/" in topic:      # 2023: "Deep Learning/Theory"
        topic = topic.replace("/", "->", 1)
    return topic


def _site(event: dict | None, year: int) -> str:
    session = _none((event or {}).get("session"))
    for site in SITE_TZ:
        if session.startswith(site):
            return site
    return DEFAULT_SITE.get(year, ("", ""))[0] if event else ""


def _local_times(event: dict | None, tz: ZoneInfo) -> tuple[str, str, str]:
    start_raw = _none((event or {}).get("starttime"))
    if not start_raw:
        return "", "", ""
    start = datetime.fromisoformat(start_raw).astimezone(tz)
    end_raw = _none(event.get("endtime"))
    end = datetime.fromisoformat(end_raw).astimezone(tz) if end_raw else None
    return (start.strftime("%Y-%m-%d"), start.strftime("%H:%M"),
            end.strftime("%H:%M") if end else "")


def program_fields(entry: dict | None, year: int, n_authors: int) -> dict:
    entry = entry or {}
    best, poster = entry.get("best"), entry.get("poster") or entry.get("best")
    program_authors = (_parse_authors((best or {}).get("authors"))
                       or _parse_authors((poster or {}).get("authors")))
    institutions = [_none((a or {}).get("institution")) for a in program_authors]
    institutions = (institutions + [""] * n_authors)[:n_authors]
    site = _site(poster, year)
    tz_name = SITE_TZ.get(site) or DEFAULT_SITE.get(year, ("", "UTC"))[1]
    date, start, end = _local_times(poster, ZoneInfo(tz_name))
    room = _none((poster or {}).get("room_name"))
    position = _none((poster or {}).get("poster_position"))
    virtual = _none((poster or {}).get("virtualsite_url"))
    return {
        "Institutions":     "; ".join(institutions) if any(institutions) else "",
        "Topic":            _topic(best) or _topic(poster),
        "Presentation":     _none((best or {}).get("eventtype")),
        "Site":             site,
        "Date (local)":     date,
        "Start (local)":    start,
        "End (local)":      end,
        "Location":         " ".join(p for p in (room, position) if p),
        "Poster #":         position,
        "Session":          _none((poster or {}).get("session")),
        "Virtual Site URL": f"https://neurips.cc{virtual}" if virtual else "",
    }


def cross_check(year: int, df: pd.DataFrame, index: dict):
    """Report where OpenReview and the neurips.cc program disagree."""
    print("\nCross-check OpenReview ↔ neurips.cc program")
    for track, group in tracks_for(year).items():
        sub = df[df["Track"] == track]
        ids = set(sub["OpenReview URL"].str.split("id=").str[-1])
        program_ids = {fid for fid, e in index.items() if e["group"] == group}
        no_event = ids - set(index)
        extra = program_ids - ids
        print(f"  {track:<24} OpenReview accepted {len(ids):5d} | program {len(program_ids):5d}"
              f" | accepted w/o program event {len(no_event)} | program w/o accepted note {len(extra)}")
        for fid in sorted(no_event)[:5]:
            title = sub.loc[sub["OpenReview URL"].str.endswith(fid), "Title"].iloc[0]
            print(f"      no event: {fid}  {title[:80]}")
        for fid in sorted(extra)[:5]:
            print(f"      not accepted on OpenReview: {fid}")
        if year >= 2023:
            or_oral = set(sub.loc[sub["Decision"] == "Oral", "OpenReview URL"].str.split("id=").str[-1])
            pg_oral = {fid for fid in ids if "Oral" in index.get(fid, {}).get("kinds", set())}
            if or_oral != pg_oral:
                print(f"      oral mismatch: {len(or_oral - pg_oral)} OpenReview-only, "
                      f"{len(pg_oral - or_oral)} program-only")
            else:
                print(f"      orals agree ({len(or_oral)})")


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------

def _value(content: dict, key: str, default=""):
    raw = content.get(key)
    if isinstance(raw, dict) and "value" in raw:
        raw = raw["value"]
    return default if raw is None else raw


def _text(content: dict, *keys) -> str:
    for key in keys:
        value = _value(content, key, None)
        if value in (None, "", []):
            continue
        if isinstance(value, list):
            return _clean("; ".join(str(v) for v in value if v))
        return _clean(str(value))
    return ""


def parse_decision(venue: str, year: int) -> str | None:
    """'NeurIPS 2026 poster' → 'Poster'; None for non-accepted notes."""
    v = venue.lower()
    if not v.startswith(f"neurips {year}") or "submitted" in v or "withdrawn" in v \
            or "reject" in v:
        return None
    for label in ("oral", "spotlight", "poster"):
        if label in v:
            return label.title()
    return "Accept"


COLUMNS = [
    "Decision", "Presentation", "Track", "Title", "Authors", "Author IDs",
    "Institutions", "Abstract", "Primary Area", "Secondary Area", "Topic",
    "Keywords", "Contribution Type", "TLDR", "Lay Summary",
    "Site", "Date (local)", "Start (local)", "End (local)",
    "Location", "Poster #", "Session",
    "Venue", "OpenReview URL", "PDF URL", "Virtual Site URL",
]


def build_rows(year: int, notes_by_track: dict, index: dict) -> pd.DataFrame:
    rows = []
    for track, notes in notes_by_track.items():
        for forum_id, note in sorted(notes.items()):
            content = note["content"]
            venue = str(_value(content, "venue"))
            decision = parse_decision(venue, year)
            if decision is None:
                continue
            authors = _value(content, "authors", []) or []
            rows.append({
                **program_fields(index.get(forum_id), year, len(authors)),
                "Decision":          decision,
                "Track":             track,
                "Title":             _text(content, "title"),
                "Authors":           _text(content, "authors"),
                "Author IDs":        _text(content, "authorids"),
                "Abstract":          _text(content, "abstract"),
                "Primary Area":      _text(content, "primary_area"),
                "Secondary Area":    _text(content, "secondary_area"),
                "Keywords":          _text(content, "keywords"),
                "Contribution Type": _text(content, "contribution_type"),
                "TLDR":              _text(content, "TLDR", "TL;DR"),
                "Lay Summary":       _text(content, "lay_summary"),
                "Venue":             _clean(venue),
                "OpenReview URL":    OPENREVIEW_FORUM + forum_id,
                "PDF URL":           OPENREVIEW_PDF + forum_id,
            })
    return pd.DataFrame(rows, columns=COLUMNS)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def save(year: int, df: pd.DataFrame):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / f"NeurIPS_{year}.xlsx"
    df.to_excel(path, index=False, sheet_name="All Accepted")
    print(f"  Saved → {path}  ({len(df)} rows)")


def summarise(df: pd.DataFrame):
    print(f"\n  Accepted papers        {len(df)}")
    for (track, label), count in df.groupby(["Track", "Decision"]).size().items():
        print(f"    {track:<24} {label:<10} {count}")
    print(f"  Papers with no primary area   {(df['Primary Area'] == '').sum()}")
    print(f"  Papers with no keywords       {(df['Keywords'] == '').sum()}")
    print(f"  Papers with no institutions   {(df['Institutions'] == '').sum()}")
    print(f"  Papers with no program topic  {(df['Topic'] == '').sum()}")


def run(year: int, refresh: bool, use_program: bool):
    print(f"\n{'=' * 60}\n  NeurIPS {year}\n{'=' * 60}")
    notes_by_track = {}
    for track, group in tracks_for(year).items():
        print(f"\nOpenReview — {track} track ({group})")
        slug = group.split("/")[-1].lower()
        notes_by_track[track] = _cached(
            f"openreview_{year}_{slug}.json", refresh,
            lambda g=group: fetch_openreview_notes(year, g))
        print(f"  {len(notes_by_track[track])} public notes")

    index = {}
    if use_program:
        print("\nneurips.cc program (institutions, topic, schedule, sites)")
        events = _cached(f"program_{year}.json", refresh, lambda: fetch_program(year))
        index = index_program(events)
        print(f"  {len(events)} events → {len(index)} papers with an OpenReview link")

    df = build_rows(year, notes_by_track, index)
    if df.empty:
        print("  ERROR: no accepted papers found")
        sys.exit(1)
    if use_program:
        cross_check(year, df, index)
    save(year, df)
    summarise(df)


def main():
    years = [int(a) for a in sys.argv[1:] if not a.startswith("-")] or YEARS
    refresh = "--refresh" in sys.argv
    use_program = "--no-program" not in sys.argv
    for year in years:
        run(year, refresh, use_program)


if __name__ == "__main__":
    main()
