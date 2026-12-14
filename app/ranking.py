from __future__ import annotations

import json
import re
from typing import Awaitable, Callable

from app.llm import LLMClient, LLMError
from app.models import Result, ScoreBreakdown
from app.normalise import SOURCE_PRIORITY, normalise_company_key
from app.profile import NormalisedProfile

YEAR_RE = re.compile(r"\b(20\d{2})\b")
MONTHS_RE = re.compile(r"(\d+)\s*(?:\+\s*)?(?:to\s*\d+\s*)?months?", re.IGNORECASE)
WEEKS_RE = re.compile(r"(\d+)\s*weeks?", re.IGNORECASE)
STIPEND_RE = re.compile(r"(?:rs\.?|inr|₹)\s*([0-9,]+)\s*(k)?", re.IGNORECASE)


def _fallback_skill_match(
    user_skills: list[str], required_skills: list[str]
) -> tuple[list[str], list[str]]:
    user_low = [s.lower() for s in user_skills]
    matched: list[str] = []
    missing: list[str] = []
    for req in required_skills:
        rl = req.lower()
        if any(u in rl or rl in u for u in user_low):
            matched.append(req)
        else:
            missing.append(req)
    return matched, missing


async def _batch_match_skills(
    profile: NormalisedProfile,
    results: list[Result],
    llm: LLMClient,
    on_progress: Callable[[str, str], Awaitable[None]] | None = None,
) -> dict[str, tuple[list[str], list[str]]]:
    """One batched LLM call to match skills by meaning across all results."""
    items = [
        {"id": r.id, "role_title": r.role_title, "skills_required": r.skills_required}
        for r in results
        if r.skills_required
    ]
    mapping: dict[str, tuple[list[str], list[str]]] = {}
    if not items:
        return mapping

    system_prompt = (
        "Match a student's skills against each internship's required skills by meaning "
        "(e.g. FastAPI matches REST APIs/Python web frameworks, PostgreSQL matches SQL). "
        "For each item id, classify every string from skills_required into either matched_skills or missing_skills. "
        "Use only the exact strings from that item's skills_required. "
        "Return JSON: {\"matches\": {\"<id>\": {\"matched_skills\": [str], \"missing_skills\": [str]}}}."
    )
    user_prompt = json.dumps(
        {
            "student_skills": profile.skills,
            "resume_summary": profile.resume_experience_summary,
            "internships": items,
        },
        ensure_ascii=False,
    )

    async def _llm_wait(msg: str) -> None:
        if on_progress:
            await on_progress("ranking", msg)

    try:
        parsed = await llm.complete_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_completion_tokens=1500,
            on_progress=_llm_wait,
        )
        raw_matches = parsed.get("matches") or {}
        if isinstance(raw_matches, dict):
            req_by_id = {r.id: r.skills_required for r in results}
            for rid, req_skills in req_by_id.items():
                entry = raw_matches.get(rid)
                if not isinstance(entry, dict):
                    continue
                valid_set = {s.lower(): s for s in req_skills}
                matched = [
                    valid_set[str(s).lower()]
                    for s in (entry.get("matched_skills") or [])
                    if str(s).lower() in valid_set
                ]
                matched_low = {s.lower() for s in matched}
                missing = [s for s in req_skills if s.lower() not in matched_low]
                mapping[rid] = (matched, missing)
    except LLMError:
        pass

    return mapping


def _score_role(user_roles: list[str], role_title: str) -> float:
    title_low = role_title.lower()
    best = 0.0
    for role in user_roles:
        rl = role.lower()
        if rl in title_low or title_low in rl:
            return 20.0
        tokens = [t for t in re.findall(r"[a-z0-9]+", rl) if t not in ("intern", "internship", "the", "and")]
        if not tokens:
            continue
        hits = sum(1 for t in tokens if t in title_low)
        best = max(best, 20.0 * (hits / len(tokens)))
    return round(best, 1)


def _score_eligibility(profile: NormalisedProfile, eligibility: str) -> tuple[float, bool, str]:
    """Returns (points out of 15, conflict_flag, note)."""
    if not eligibility or eligibility.lower() == "not stated":
        return 7.5, False, "eligibility not stated"

    low = eligibility.lower()
    years = [int(y) for y in YEAR_RE.findall(low)]
    if years and profile.graduation_year not in years:
        return 0.0, True, f"batch conflict (posting mentions {years}, profile is {profile.graduation_year})"

    deg_low = profile.degree.lower()
    is_undergrad = any(k in deg_low for k in ("b.tech", "btech", "b.e", "be ", "b.sc", "bsc", "bca", "bachelor", "undergrad"))
    if is_undergrad:
        if "phd only" in low or "mba only" in low or ("only" in low and "master" in low and "bachelor" not in low):
            return 0.0, True, "degree conflict (requires postgraduate/PhD only)"

    return 15.0, False, "eligibility fits"


def _score_location_mode(profile: NormalisedProfile, r: Result) -> tuple[float, list[str]]:
    prefs = profile.request.preferences
    notes: list[str] = []

    # Location: 5 pts
    pref_loc = prefs.location.strip().lower()
    if not pref_loc:
        loc_pts = 5.0
    elif r.location.lower() == "not stated":
        loc_pts = 2.5
        notes.append("location not stated")
    elif pref_loc in r.location.lower() or r.work_mode == "remote":
        loc_pts = 5.0
    elif "india" in pref_loc and any(
        c in r.location.lower() for c in ("india", "bengaluru", "mumbai", "hyderabad", "pune", "delhi", "chennai", "noida", "gurugram")
    ):
        loc_pts = 4.0
    else:
        loc_pts = 1.0

    # Work mode: 5 pts
    pref_wm = prefs.work_mode
    if pref_wm == "any":
        wm_pts = 5.0
    elif r.work_mode.lower() == "not stated":
        wm_pts = 2.5
        notes.append("work mode not stated")
    elif r.work_mode.lower() == pref_wm:
        wm_pts = 5.0
    else:
        wm_pts = 1.0

    return round(loc_pts + wm_pts, 1), notes


def _parse_months(duration: str) -> float | None:
    m = MONTHS_RE.search(duration)
    if m:
        return float(m.group(1))
    w = WEEKS_RE.search(duration)
    if w:
        return float(w.group(1)) / 4.0
    return None


def _parse_stipend_inr(stipend: str) -> int | None:
    m = STIPEND_RE.search(stipend)
    if not m:
        return None
    val = int(m.group(1).replace(",", ""))
    if m.group(2):
        val *= 1000
    return val


def _score_duration_stipend(profile: NormalisedProfile, r: Result) -> tuple[float, list[str]]:
    prefs = profile.request.preferences
    notes: list[str] = []

    # Duration: 2.5 pts
    if prefs.min_duration_months is None:
        dur_pts = 2.5
    elif r.duration.lower() == "not stated":
        dur_pts = 1.25
        notes.append("duration not stated")
    else:
        months = _parse_months(r.duration)
        if months is None:
            dur_pts = 1.25
        elif months >= prefs.min_duration_months:
            dur_pts = 2.5
        else:
            dur_pts = 0.5

    # Stipend: 2.5 pts
    if prefs.min_stipend_inr_month is None:
        stip_pts = 2.5
    elif r.stipend.lower() == "not stated":
        stip_pts = 1.25
        notes.append("stipend not stated")
    else:
        amt = _parse_stipend_inr(r.stipend)
        if amt is None:
            stip_pts = 1.25
        elif amt >= prefs.min_stipend_inr_month:
            stip_pts = 2.5
        else:
            stip_pts = 0.5

    return round(dur_pts + stip_pts, 2), notes


def _score_domain(profile: NormalisedProfile, r: Result) -> float:
    domains = [d.strip().lower() for d in profile.request.preferences.domains if d.strip()]
    if not domains:
        return 5.0
    haystack = " ".join(
        [r.company, r.role_title, r.source_domain] + r.skills_required + r.responsibilities
    ).lower()
    hits = sum(1 for d in domains if d in haystack)
    return round(5.0 * (hits / len(domains)), 1)


def _is_target_company(profile: NormalisedProfile, r: Result) -> bool:
    if not profile.targets:
        return False
    comp_key = normalise_company_key(r.company)
    dom = r.source_domain.lower()
    for t in profile.targets:
        tk = normalise_company_key(t)
        if tk and (tk in comp_key or comp_key in tk or tk.replace(" ", "") in dom):
            return True
    return False


async def rank_results(
    profile: NormalisedProfile,
    results: list[Result],
    llm: LLMClient,
    on_progress: Callable[[str, str], Awaitable[None]] | None = None,
) -> list[Result]:
    if not results:
        return []

    semantic_map = await _batch_match_skills(profile, results, llm, on_progress=on_progress)
    ranked: list[Result] = []

    for r in results:
        notes: list[str] = []

        # 1. Skills (45)
        if not r.skills_required:
            matched, missing = [], []
            skill_pts = 22.5
            notes.append("skills not stated")
        else:
            if r.id in semantic_map:
                matched, missing = semantic_map[r.id]
            else:
                matched, missing = _fallback_skill_match(profile.skills, r.skills_required)
            skill_pts = round(45.0 * (len(matched) / len(r.skills_required)), 1)

        # 2. Role (20)
        role_pts = _score_role(profile.roles, r.role_title)

        # 3. Eligibility (15)
        elig_pts, conflict, elig_note = _score_eligibility(profile, r.eligibility)
        if conflict or "not stated" in elig_note:
            notes.append(elig_note)

        # 4. Location & Work Mode (10)
        loc_mode_pts, lm_notes = _score_location_mode(profile, r)
        notes.extend(lm_notes)

        # 5. Duration & Stipend (5)
        dur_stip_pts, ds_notes = _score_duration_stipend(profile, r)
        notes.extend(ds_notes)

        # 6. Domain (5)
        domain_pts = _score_domain(profile, r)

        # Hybrid target bonus (+5, capped at 100)
        target_bonus = 5.0 if (profile.request.mode == "hybrid" and _is_target_company(profile, r)) else 0.0
        if target_bonus > 0:
            notes.append("target company (+5)")

        raw_total = skill_pts + role_pts + elig_pts + loc_mode_pts + dur_stip_pts + domain_pts + target_bonus
        final_score = int(round(min(100.0, raw_total)))
        if conflict:
            final_score = min(final_score, 30)

        breakdown = ScoreBreakdown(
            skills=skill_pts,
            role=role_pts,
            eligibility=elig_pts,
            location_mode=loc_mode_pts,
            duration_stipend=dur_stip_pts,
            domain=domain_pts,
            target_bonus=target_bonus,
        )

        skill_summary = (
            f"Matched {len(matched)}/{len(r.skills_required)} skills"
            if r.skills_required
            else "Required skills not stated (half credit)"
        )
        rationale = skill_summary + ("; " + "; ".join(notes) if notes else "") + "."

        ranked.append(
            r.model_copy(
                update={
                    "match_score": final_score,
                    "score_breakdown": breakdown,
                    "matched_skills": matched,
                    "missing_skills": missing,
                    "match_rationale": rationale,
                    "eligibility_conflict": conflict,
                }
            )
        )

    ranked.sort(key=lambda x: (-x.match_score, SOURCE_PRIORITY[x.source_type]))
    return ranked