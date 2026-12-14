from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field

SearchMode = Literal["hybrid", "discover", "target"]
WorkModePref = Literal["any", "remote", "hybrid", "onsite"]
SourceType = Literal["official_careers", "employer_ats", "job_platform", "other"]
ResultStatus = Literal["open", "closed", "unverified"]


class Preferences(BaseModel):
    location: str = ""
    work_mode: WorkModePref = "any"
    min_duration_months: int | None = None
    min_stipend_inr_month: int | None = None
    domains: list[str] = Field(default_factory=list)


class SearchRequest(BaseModel):
    mode: SearchMode = "hybrid"
    skills: list[str] = Field(default_factory=list)
    roles: list[str] = Field(default_factory=list)
    degree: str = ""
    graduation_year: int = 2028
    targets: list[str] = Field(default_factory=list)
    preferences: Preferences = Field(default_factory=Preferences)
    resume_text: str = ""


class ScoreBreakdown(BaseModel):
    skills: float = 0.0
    role: float = 0.0
    eligibility: float = 0.0
    location_mode: float = 0.0
    duration_stipend: float = 0.0
    domain: float = 0.0
    target_bonus: float = 0.0


class Result(BaseModel):
    id: str
    search_mode: SearchMode
    company: str
    role_title: str
    source_type: SourceType
    source_domain: str
    source_url: str
    location: str = "not stated"
    work_mode: str = "not stated"
    duration: str = "not stated"
    stipend: str = "not stated"
    eligibility: str = "not stated"
    skills_required: list[str] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list)
    posting_date: str = "not stated"
    deadline: str = "not stated"
    apply_url: str = "unverified"
    preferred_source: str = ""
    all_source_urls: list[str] = Field(default_factory=list)
    retrieved_at: str
    evidence: dict[str, str] = Field(default_factory=dict)
    match_score: int = 0
    score_breakdown: ScoreBreakdown = Field(default_factory=ScoreBreakdown)
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    match_rationale: str = ""
    eligibility_conflict: bool = False
    status: ResultStatus = "unverified"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence_reason: str = ""


class SearchStartedEvent(BaseModel):
    search_id: str


class ProgressEvent(BaseModel):
    stage: str
    message: str


class AgentLiveEvent(BaseModel):
    url: str
    streaming_url: str


class ExcludedEvent(BaseModel):
    url: str
    title: str
    reason: str


class SourceFailedEvent(BaseModel):
    url: str
    stage: str
    error: str


class StatsEvent(BaseModel):
    searches: int = 0
    fetched_urls: int = 0
    agent_runs: int = 0
    llm_calls: int = 0
    cache_hits: int = 0


class DoneEvent(BaseModel):
    search_id: str
    result_count: int
    message: str