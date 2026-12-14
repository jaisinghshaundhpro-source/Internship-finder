from __future__ import annotations

import asyncio
from typing import Any

from app.discovery import classify_source_type
from app.extraction import _verify_and_build_result, run_agent_fallback
from app.llm import LLMError
from app.models import Result, SearchRequest
from app.normalise import normalise_and_deduplicate, normalise_date
from app.profile import build_profile
from app.ranking import rank_results


class OfflineLLMStub:
    """Offline LLM stub that never makes network calls."""

    async def complete_json(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        raise LLMError("Offline test stub")


class BlockedAgentTinyFishStub:
    """TinyFish stub returning a COMPLETE event with status='blocked'."""

    def __init__(self) -> None:
        self.profiles_used: list[str] = []

    async def run_agent(
        self,
        url: str,
        goal: str,
        *,
        browser_profile: str = "lite",
        max_duration_seconds: int = 75,
        output_schema: dict[str, Any] | None = None,
        on_event: Any = None,
    ) -> dict[str, Any]:
        self.profiles_used.append(browser_profile)
        complete_evt = {
            "event": "COMPLETE",
            "data": {
                "type": "COMPLETE",
                "result": {
                    "status": "blocked",
                    "reason": "Cloudflare bot challenge blocked automated access.",
                    "jobs": [],
                },
            },
        }
        if on_event:
            await on_event(complete_evt)
        return {
            "events": [complete_evt],
            "streaming_url": None,
            "final_event": complete_evt,
        }


def _make_result(**overrides: Any) -> Result:
    base: dict[str, Any] = {
        "id": "res_1",
        "search_mode": "hybrid",
        "company": "Acme Corp",
        "role_title": "Backend Engineering Intern",
        "source_type": "official_careers",
        "source_domain": "acme.com",
        "source_url": "https://acme.com/careers/backend-intern",
        "location": "Bengaluru",
        "work_mode": "hybrid",
        "duration": "6 months",
        "stipend": "₹40,000/month",
        "eligibility": "B.Tech 2028 batch",
        "skills_required": ["Python", "FastAPI", "SQL"],
        "responsibilities": ["Build backend APIs"],
        "posting_date": "2026-12-01",
        "deadline": "2027-01-15",
        "apply_url": "https://acme.com/careers/backend-intern/apply",
        "preferred_source": "https://acme.com/careers/backend-intern",
        "all_source_urls": ["https://acme.com/careers/backend-intern"],
        "retrieved_at": "2026-12-14T10:00:00+00:00",
        "evidence": {"location": "Bengaluru", "stipend": "₹40,000/month"},
        "status": "unverified",
        "confidence": 0.7,
        "confidence_reason": "test fixture",
    }
    base.update(overrides)
    return Result(**base)


def test_date_normalisation() -> None:
    assert normalise_date("15 Jan 2027") == "2027-01-15"
    assert normalise_date("2027-02-28") == "2027-02-28"
    assert normalise_date("March 3, 2027") == "2027-03-03"
    assert normalise_date("Applications reviewed on a rolling basis") == "rolling"
    assert normalise_date("not stated") == "not stated"
    assert normalise_date("") == "not stated"


def test_deduplication_merges_and_prefers_official_or_ats() -> None:
    platform_copy = _make_result(
        id="plat_1",
        company="Acme Technologies Pvt Ltd",
        role_title="Backend Engineering Intern 2027",
        source_type="job_platform",
        source_domain="internshala.com",
        source_url="https://internshala.com/internship/detail/acme-backend",
        location="Mumbai",
        stipend="₹45,000/month",
        deadline="not stated",
        apply_url="https://internshala.com/internship/detail/acme-backend",
        preferred_source="https://internshala.com/internship/detail/acme-backend",
        all_source_urls=["https://internshala.com/internship/detail/acme-backend"],
        evidence={"stipend": "₹45,000/month"},
    )
    official_copy = _make_result(
        id="off_1",
        company="Acme",
        role_title="Backend Engineering Intern",
        source_type="official_careers",
        source_domain="acme.com",
        source_url="https://acme.com/careers/backend-intern",
        location="Bangalore",
        stipend="not stated",
        deadline="Jan 20, 2027",
        apply_url="https://acme.com/careers/backend-intern/apply",
        preferred_source="https://acme.com/careers/backend-intern",
        all_source_urls=["https://acme.com/careers/backend-intern"],
        evidence={"deadline": "Jan 20, 2027"},
    )

    deduped = normalise_and_deduplicate([platform_copy, official_copy])
    assert len(deduped) == 1

    item = deduped[0]
    assert item.source_type == "official_careers"
    assert item.preferred_source == "https://acme.com/careers/backend-intern"
    assert item.deadline == "2027-01-20"
    assert item.stipend == "₹45,000/month"
    assert "Bengaluru" in item.location and "Mumbai" in item.location
    assert set(item.all_source_urls) == {
        "https://acme.com/careers/backend-intern",
        "https://internshala.com/internship/detail/acme-backend",
    }


def test_scoring_two_profiles_rank_differently() -> None:
    backend_role = _make_result(
        id="backend_1",
        company="Stripe",
        role_title="Backend Engineering Intern",
        skills_required=["Python", "FastAPI", "SQL", "PostgreSQL"],
        location="Bengaluru",
        work_mode="hybrid",
        eligibility="Open to B.Tech 2028 students",
    )
    frontend_role = _make_result(
        id="frontend_1",
        company="Figma",
        role_title="Frontend UI Intern",
        skills_required=["React", "TypeScript", "CSS", "HTML"],
        location="Remote",
        work_mode="remote",
        eligibility="Open to B.Tech 2028 students",
    )

    backend_req = SearchRequest(
        mode="hybrid",
        skills=["Python", "FastAPI", "SQL", "PostgreSQL"],
        roles=["Backend Intern", "Software Engineering Intern"],
        degree="B.Tech CSE",
        graduation_year=2028,
        targets=["Stripe"],
        preferences={"location": "Bengaluru", "work_mode": "hybrid"},
        resume_text="",
    )
    frontend_req = SearchRequest(
        mode="hybrid",
        skills=["React", "TypeScript", "CSS", "HTML"],
        roles=["Frontend Intern", "UI Intern"],
        degree="B.Tech CSE",
        graduation_year=2028,
        targets=["Figma"],
        preferences={"location": "Remote", "work_mode": "remote"},
        resume_text="",
    )

    async def _run() -> tuple[list[Result], list[Result]]:
        llm = OfflineLLMStub()
        p_back = await build_profile(backend_req, llm)  # type: ignore[arg-type]
        p_front = await build_profile(frontend_req, llm)  # type: ignore[arg-type]
        r_back = await rank_results(p_back, [backend_role, frontend_role], llm)  # type: ignore[arg-type]
        r_front = await rank_results(p_front, [backend_role, frontend_role], llm)  # type: ignore[arg-type]
        return r_back, r_front

    ranked_back, ranked_front = asyncio.run(_run())
    assert ranked_back[0].id == "backend_1"
    assert ranked_front[0].id == "frontend_1"
    assert ranked_back[0].match_score > ranked_back[1].match_score
    assert ranked_front[0].match_score > ranked_front[1].match_score


def test_source_classification() -> None:
    assert classify_source_type("https://boards.greenhouse.io/stripe/jobs/12345") == "employer_ats"
    assert classify_source_type("https://jobs.lever.co/atlassian/abc-123") == "employer_ats"
    assert classify_source_type("https://internshala.com/internship/detail/python-intern") == "job_platform"
    assert classify_source_type("https://stripe.com/careers/listing/software-engineer-intern/8130867") == "official_careers"
    assert classify_source_type("https://example.org/blog/how-to-prepare") == "other"


def test_quote_rejection_when_not_in_page_text() -> None:
    page_text = (
        "Acme Corp — Software Engineering Intern\n"
        "Location: Bengaluru\n"
        "Skills: Python, SQL\n"
    )
    extracted = {
        "is_internship": True,
        "company": "Acme Corp",
        "role_title": "Software Engineering Intern",
        "location": "Bengaluru",
        "stipend": "₹50,000/month",
        "deadline": "2027-01-31",
        "skills_required": ["Python", "SQL", "Rust"],
        "evidence": {
            "location": "Location: Bengaluru",
            "stipend": "Stipend is ₹50,000/month",  # hallucinated, not in page_text
            "deadline": "Apply by 31 January 2027",  # hallucinated, not in page_text
        },
    }

    res, err = _verify_and_build_result(
        extracted,
        full_text=page_text,
        page_title="Software Engineering Intern - Acme Corp",
        page_url="https://acme.com/careers/swe-intern",
        final_url="https://acme.com/careers/swe-intern",
        page_links=[],
        search_mode="discover",
        candidate_source_type="official_careers",
    )
    assert err is None
    assert res is not None
    assert res.location == "Bengaluru"
    assert res.stipend == "not stated"
    assert res.deadline == "not stated"
    assert "stipend" not in res.evidence
    assert "deadline" not in res.evidence
    assert "Rust" not in res.skills_required


def test_value_not_matching_quote_is_rejected() -> None:
    page_text = (
        "Acme Corp — Data Science Intern\n"
        "Monthly stipend: ₹25,000 per month.\n"
        "Duration: 3 months.\n"
        "Applications close soon.\n"
    )
    extracted = {
        "is_internship": True,
        "company": "Acme Corp",
        "role_title": "Data Science Intern",
        "stipend": "₹50,000/month",  # number 50000 does not appear in quote
        "duration": "6 months",  # number 6 does not appear in quote
        "deadline": "2027-01-30",  # quote has no full date
        "skills_required": [],
        "evidence": {
            "stipend": "Monthly stipend: ₹25,000 per month.",
            "duration": "Duration: 3 months.",
            "deadline": "Applications close soon.",
        },
    }

    res, err = _verify_and_build_result(
        extracted,
        full_text=page_text,
        page_title="Data Science Intern - Acme Corp",
        page_url="https://acme.com/careers/ds-intern",
        final_url="https://acme.com/careers/ds-intern",
        page_links=[],
        search_mode="discover",
        candidate_source_type="official_careers",
    )
    assert err is None
    assert res is not None
    assert res.stipend == "not stated"
    assert res.duration == "not stated"
    assert res.deadline == "not stated"
    assert "stipend" not in res.evidence
    assert "duration" not in res.evidence
    assert "deadline" not in res.evidence


def test_agent_completed_result_with_status_blocked() -> None:
    tf_stub = BlockedAgentTinyFishStub()
    budget = [2]

    urls, err = asyncio.run(
        run_agent_fallback("https://protected-company.com/careers", tf_stub, budget)  # type: ignore[arg-type]
    )

    assert urls == []
    assert err is not None
    assert "blocked" in err.lower()
    # Lite ran first, saw status='blocked', and retried once with stealth
    assert tf_stub.profiles_used == ["lite", "stealth"]
    assert budget[0] == 0