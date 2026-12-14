from __future__ import annotations

import re
from dateutil import parser as date_parser

from app.models import Result, SourceType

SOURCE_PRIORITY: dict[SourceType, int] = {
    "official_careers": 0,
    "employer_ats": 1,
    "job_platform": 2,
    "other": 3,
}

LOCATION_ALIASES = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "bombay": "Mumbai",
    "mumbai": "Mumbai",
    "gurgaon": "Gurugram",
    "gurugram": "Gurugram",
    "new delhi": "New Delhi",
    "delhi ncr": "Delhi NCR",
    "hyderabad": "Hyderabad",
    "pune": "Pune",
    "chennai": "Chennai",
    "kolkata": "Kolkata",
    "noida": "Noida",
    "remote": "Remote",
    "work from home": "Remote",
    "wfh": "Remote",
    "pan india": "India",
}

COMPANY_SUFFIX_RE = re.compile(
    r"\b(inc|ltd|limited|llc|corp|corporation|pvt|private|technologies|technology|labs|india|solutions)\b\.?",
    re.IGNORECASE,
)


def normalise_date(value: str) -> str:
    raw = (value or "").strip()
    if not raw or raw.lower() == "not stated":
        return "not stated"
    low = raw.lower()
    if any(w in low for w in ("rolling", "ongoing", "until filled", "continuous")):
        return "rolling"
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
        return raw
    try:
        dt = date_parser.parse(raw, fuzzy=True)
        return dt.strftime("%Y-%m-%d")
    except (ValueError, OverflowError):
        return "not stated"


def normalise_work_mode(value: str, location: str = "") -> str:
    combo = f"{value} {location}".lower()
    if "hybrid" in combo:
        return "hybrid"
    if any(k in combo for k in ("remote", "work from home", "wfh", "virtual")):
        return "remote"
    if any(k in combo for k in ("on-site", "onsite", "in-office", "in office", "office")):
        return "onsite"
    return "not stated"


def normalise_location(value: str) -> str:
    raw = (value or "").strip()
    if not raw or raw.lower() == "not stated":
        return "not stated"
    cleaned = re.sub(r"\b(hybrid|remote|on-?site)\b", "", raw, flags=re.IGNORECASE)
    cleaned = re.sub(r"[\s/|;]+", " ", cleaned).strip(" ,-")
    if not cleaned:
        return "Remote" if "remote" in raw.lower() else "not stated"

    parts = [p.strip() for p in re.split(r"[,/&]", cleaned) if p.strip()]
    out: list[str] = []
    seen: set[str] = set()
    for part in parts:
        canonical = LOCATION_ALIASES.get(part.lower(), part)
        key = canonical.lower()
        if key not in seen:
            seen.add(key)
            out.append(canonical)
    return ", ".join(out) if out else "not stated"


def normalise_company_key(company: str) -> str:
    s = COMPANY_SUFFIX_RE.sub("", company.lower())
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def normalise_title_key(title: str) -> str:
    s = title.lower()
    s = re.sub(r"\b(20\d{2}|summer|winter|spring|fall|india|bengaluru|bangalore|remote|hybrid)\b", "", s)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def dedupe_key(company: str, role_title: str) -> tuple[str, str]:
    return (normalise_company_key(company), normalise_title_key(role_title))


def _merge_locations(a: str, b: str) -> str:
    vals = []
    for loc in (a, b):
        if loc and loc.lower() != "not stated":
            vals.extend(p.strip() for p in loc.split(",") if p.strip())
    seen: set[str] = set()
    out: list[str] = []
    for v in vals:
        k = v.lower()
        if k not in seen:
            seen.add(k)
            out.append(v)
    return ", ".join(out) if out else "not stated"


def _merge_list(a: list[str], b: list[str], limit: int) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in a + b:
        k = item.strip().lower()
        if k and k not in seen:
            seen.add(k)
            out.append(item.strip())
    return out[:limit]


def _pick_better_result(a: Result, b: Result) -> tuple[Result, Result]:
    pa = SOURCE_PRIORITY[a.source_type]
    pb = SOURCE_PRIORITY[b.source_type]
    if pa < pb:
        return a, b
    if pb < pa:
        return b, a
    if len(a.evidence) >= len(b.evidence):
        return a, b
    return b, a


def normalise_result(r: Result) -> Result:
    loc = normalise_location(r.location)
    wm = normalise_work_mode(r.work_mode, r.location)
    deadline = normalise_date(r.deadline)
    posting_date = normalise_date(r.posting_date)
    all_urls = list(dict.fromkeys([u for u in (r.all_source_urls or [r.source_url]) if u]))
    return r.model_copy(
        update={
            "location": loc,
            "work_mode": wm,
            "deadline": deadline,
            "posting_date": posting_date,
            "all_source_urls": all_urls,
            "preferred_source": r.preferred_source or r.source_url,
        }
    )


def normalise_and_deduplicate(results: list[Result]) -> list[Result]:
    merged: dict[tuple[str, str], Result] = {}

    for raw in results:
        r = normalise_result(raw)
        key = dedupe_key(r.company, r.role_title)
        if key not in merged:
            merged[key] = r
            continue

        primary, secondary = _pick_better_result(merged[key], r)
        all_urls = list(
            dict.fromkeys(primary.all_source_urls + secondary.all_source_urls + [primary.source_url, secondary.source_url])
        )
        evidence = dict(secondary.evidence)
        evidence.update(primary.evidence)

        def _fill(p_val: str, s_val: str) -> str:
            return p_val if p_val and p_val.lower() != "not stated" else s_val

        apply_url = primary.apply_url
        if apply_url == "unverified" and secondary.apply_url != "unverified":
            apply_url = secondary.apply_url

        merged[key] = primary.model_copy(
            update={
                "location": _merge_locations(primary.location, secondary.location),
                "work_mode": _fill(primary.work_mode, secondary.work_mode),
                "duration": _fill(primary.duration, secondary.duration),
                "stipend": _fill(primary.stipend, secondary.stipend),
                "eligibility": _fill(primary.eligibility, secondary.eligibility),
                "posting_date": _fill(primary.posting_date, secondary.posting_date),
                "deadline": _fill(primary.deadline, secondary.deadline),
                "apply_url": apply_url,
                "preferred_source": primary.source_url,
                "all_source_urls": all_urls,
                "evidence": evidence,
                "skills_required": _merge_list(primary.skills_required, secondary.skills_required, 15),
                "responsibilities": _merge_list(primary.responsibilities, secondary.responsibilities, 8),
            }
        )

    return list(merged.values())