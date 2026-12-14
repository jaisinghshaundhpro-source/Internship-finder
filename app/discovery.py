from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from urllib.parse import urlparse

from app.models import SourceType
from app.profile import NormalisedProfile
from app.tinyfish import TinyFishClient, TinyFishError

ATS_DOMAINS = [
    "boards.greenhouse.io",
    "job-boards.greenhouse.io",
    "jobs.lever.co",
    "jobs.ashbyhq.com",
    "jobs.smartrecruiters.com",
    "myworkdayjobs.com",
]

JOB_PLATFORM_DOMAINS = (
    "internshala.com",
    "unstop.com",
    "naukri.com",
    "indeed.com",
    "glassdoor.com",
    "glassdoor.co.in",
    "wellfound.com",
    "foundit.in",
    "instahyre.com",
    "freshersworld.com",
    "freshershunt.in",
    "cutshort.io",
    "hirist.tech",
    "cuvette.tech",
    "simplyhired.com",
    "ziprecruiter.com",
    "monster.com",
    "shine.com",
    "timesjobs.com",
    "jooble.org",
)

CAREERS_PATH_HINTS = (
    "/careers",
    "/career",
    "/jobs",
    "/job/",
    "/internships",
    "/internship",
    "/students",
    "/university",
    "/campus",
    "/early-careers",
    "/openings",
    "/positions",
)

INTERN_TITLE_HINTS = (
    "intern",
    "trainee",
    "apprentice",
    "graduate engineer",
    "summer analyst",
    "co-op",
    "coop",
    "student",
    "campus",
    "fellow",
    "winter analyst",
    "industrial training",
)

SENIOR_TITLE_HINTS = (
    "senior",
    "sr.",
    "staff ",
    "principal",
    "director",
    "vp ",
    "vice president",
    "head of",
    "lead ",
    "architect",
    "manager",
    "distinguished",
    "iii",
    "iv",
    "sde 2",
    "sde-2",
    "sde ii",
    "sde 3",
    "sde-3",
)

MAX_CANDIDATES = 25


@dataclass
class Candidate:
    url: str
    title: str
    snippet: str
    source_type: SourceType
    source_domain: str
    target_company: str | None = None
    is_target: bool = False


@dataclass
class DiscoveryOutput:
    candidates: list[Candidate] = field(default_factory=list)
    excluded: list[dict[str, str]] = field(default_factory=list)
    failed_sources: list[dict[str, str]] = field(default_factory=list)


def extract_domain(url: str) -> str:
    host = urlparse(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


def is_linkedin(url: str) -> bool:
    host = extract_domain(url)
    return host == "linkedin.com" or host.endswith(".linkedin.com")


def classify_source_type(url: str) -> SourceType:
    parsed = urlparse(url)
    host = extract_domain(url)
    path = parsed.path.lower()

    if any(host == d or host.endswith("." + d) for d in ATS_DOMAINS):
        return "employer_ats"
    if any(host == d or host.endswith("." + d) for d in JOB_PLATFORM_DOMAINS):
        return "job_platform"
    if (
        host.startswith("careers.")
        or host.startswith("jobs.")
        or host.startswith("talent.")
        or host.startswith("campus.")
        or any(h in path for h in CAREERS_PATH_HINTS)
    ):
        return "official_careers"
    return "other"


def is_obvious_non_internship_title(title: str, url: str = "") -> str | None:
    """Return an exclusion reason if the title/URL is clearly not an internship."""
    text = f"{title} {url}".lower()
    has_intern = any(h in text for h in INTERN_TITLE_HINTS)
    if has_intern:
        return None
    if any(h in title.lower() for h in SENIOR_TITLE_HINTS):
        return "Senior or experienced role, not an internship"
    if re.search(r"\b([3-9]|1\d)\+?\s*(?:years|yrs)\b", text):
        return "Requires multiple years of full-time experience"
    return None


def _is_url(value: str) -> bool:
    v = value.strip()
    return v.startswith("http://") or v.startswith("https://")


def _build_discover_queries(profile: NormalisedProfile) -> list[tuple[str, list[str] | None]]:
    primary_role = profile.roles[0]
    secondary_role = profile.roles[1] if len(profile.roles) > 1 else primary_role
    top_skills = " ".join(profile.skills[:3])
    loc = profile.request.preferences.location.strip() or "India"
    grad = profile.graduation_year

    queries: list[tuple[str, list[str] | None]] = [
        (f"{primary_role} intern {loc} {grad} careers", None),
        (f"{primary_role} internship {top_skills} {loc}", ATS_DOMAINS),
        (f"{secondary_role} intern OR trainee OR summer analyst {loc}", ATS_DOMAINS),
        (f"{primary_role} internship {loc} apply stipend", None),
        (f"{primary_role} {profile.degree} internship {grad} {loc}", None),
    ]
    return queries[:5]


def _source_priority(source_type: SourceType) -> int:
    return {
        "official_careers": 0,
        "employer_ats": 1,
        "job_platform": 2,
        "other": 3,
    }[source_type]


async def discover_candidates(
    profile: NormalisedProfile,
    tf: TinyFishClient,
) -> DiscoveryOutput:
    mode = profile.request.mode
    loc_code = "IN"
    out = DiscoveryOutput()
    seen_urls: set[str] = set()

    def _add_candidate(
        url: str,
        title: str,
        snippet: str,
        *,
        target_company: str | None = None,
        is_target: bool = False,
    ) -> None:
        clean_url = url.strip().split("#")[0]
        if not clean_url.startswith(("http://", "https://")):
            return
        if is_linkedin(clean_url):
            out.excluded.append(
                {
                    "url": clean_url,
                    "title": title or "LinkedIn listing",
                    "reason": "Skipped LinkedIn per responsible-use rules",
                }
            )
            return
        if clean_url in seen_urls:
            return
        seen_urls.add(clean_url)

        non_intern_reason = is_obvious_non_internship_title(title, clean_url)
        if non_intern_reason:
            out.excluded.append(
                {"url": clean_url, "title": title or clean_url, "reason": non_intern_reason}
            )
            return

        out.candidates.append(
            Candidate(
                url=clean_url,
                title=title or clean_url,
                snippet=snippet or "",
                source_type=classify_source_type(clean_url),
                source_domain=extract_domain(clean_url),
                target_company=target_company,
                is_target=is_target,
            )
        )

    tasks: list[tuple[str, str | None, bool, asyncio.Future]] = []

    async def _run_search(
        query: str,
        include_domains: list[str] | None,
        target_company: str | None,
        is_target: bool,
    ) -> None:
        try:
            resp = await tf.search(
                query=query,
                purpose="Find live student internship openings",
                location=loc_code,
                language="en",
                include_domains=include_domains,
            )
        except TinyFishError as exc:
            out.failed_sources.append(
                {"url": f"search:{query}", "stage": "discovery", "error": str(exc)}
            )
            return

        for item in resp.get("results") or []:
            u = str(item.get("url") or "").strip()
            if not u:
                continue
            _add_candidate(
                url=u,
                title=str(item.get("title") or "").strip(),
                snippet=str(item.get("snippet") or "").strip(),
                target_company=target_company,
                is_target=is_target,
            )

    coros = []
    if mode in ("target", "hybrid") and profile.targets:
        role_hint = profile.roles[0]
        loc_hint = profile.request.preferences.location.strip() or "India"
        for target in profile.targets[:6]:
            if _is_url(target):
                _add_candidate(
                    url=target,
                    title=f"Target careers page ({extract_domain(target)})",
                    snippet="",
                    target_company=extract_domain(target),
                    is_target=True,
                )
            else:
                coros.append(
                    _run_search(
                        f"{target} careers {role_hint} intern {loc_hint}",
                        None,
                        target,
                        True,
                    )
                )
                coros.append(
                    _run_search(
                        f"{target} intern {role_hint}",
                        ATS_DOMAINS,
                        target,
                        True,
                    )
                )

    if mode in ("discover", "hybrid"):
        for query, domains in _build_discover_queries(profile):
            coros.append(_run_search(query, domains, None, False))

    if coros:
        await asyncio.gather(*coros)

    out.candidates.sort(
        key=lambda c: (
            0 if c.is_target else 1,
            _source_priority(c.source_type),
        )
    )
    out.candidates = out.candidates[:MAX_CANDIDATES]
    return out


async def follow_through_official_search(
    company: str,
    role_title: str,
    tf: TinyFishClient,
) -> list[Candidate]:
    """Single follow-through search on employer/ATS pages for a job-platform-only listing."""
    query = f"{company} {role_title} careers apply"
    try:
        resp = await tf.search(
            query=query,
            purpose="Verify job-platform internship on official employer or ATS page",
            location="IN",
            language="en",
        )
    except TinyFishError:
        return []

    found: list[Candidate] = []
    for item in resp.get("results") or []:
        u = str(item.get("url") or "").strip()
        if not u or is_linkedin(u):
            continue
        stype = classify_source_type(u)
        if stype in ("official_careers", "employer_ats"):
            found.append(
                Candidate(
                    url=u.split("#")[0],
                    title=str(item.get("title") or "").strip(),
                    snippet=str(item.get("snippet") or "").strip(),
                    source_type=stype,
                    source_domain=extract_domain(u),
                    target_company=company,
                    is_target=False,
                )
            )
    return found[:3]