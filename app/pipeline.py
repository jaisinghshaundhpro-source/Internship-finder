from __future__ import annotations

import asyncio
import uuid
from typing import Any, AsyncGenerator

from app.discovery import discover_candidates, follow_through_official_search
from app.export import save_session
from app.extraction import extract_internships
from app.llm import LLMClient
from app.models import (
    AgentLiveEvent,
    DoneEvent,
    ExcludedEvent,
    ProgressEvent,
    Result,
    SearchRequest,
    SearchStartedEvent,
    SourceFailedEvent,
    StatsEvent,
)
from app.normalise import normalise_and_deduplicate
from app.profile import build_profile
from app.ranking import rank_results
from app.tinyfish import TinyFishClient
from app.verification import verify_results


def _stats_payload(tf: TinyFishClient, llm: LLMClient) -> dict[str, Any]:
    return StatsEvent(
        searches=tf.searches,
        fetched_urls=tf.fetched_urls,
        agent_runs=tf.agent_runs,
        llm_calls=llm.llm_calls,
        cache_hits=tf.cache_hits + llm.cache_hits,
    ).model_dump()


async def run_search_pipeline(
    req: SearchRequest,
    tf: TinyFishClient,
    llm: LLMClient,
) -> AsyncGenerator[tuple[str, dict[str, Any]], None]:
    search_id = uuid.uuid4().hex[:10]
    yield ("search_started", SearchStartedEvent(search_id=search_id).model_dump())

    event_queue: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue()

    async def _push_progress(stage: str, message: str) -> None:
        await event_queue.put(("progress", ProgressEvent(stage=stage, message=message).model_dump()))

    async def _push_agent_live(url: str, streaming_url: str) -> None:
        await event_queue.put(
            ("agent_live", AgentLiveEvent(url=url, streaming_url=streaming_url).model_dump())
        )

    def _drain_queue() -> list[tuple[str, dict[str, Any]]]:
        items: list[tuple[str, dict[str, Any]]] = []
        while not event_queue.empty():
            items.append(event_queue.get_nowait())
        return items

    total_excluded = 0
    total_failed = 0

    # Stage 1: Profile
    yield ("progress", ProgressEvent(stage="profile", message="Validating profile and preferences").model_dump())
    try:
        profile = await build_profile(req, llm)
    except ValueError as exc:
        yield ("done", DoneEvent(search_id=search_id, result_count=0, message=f"Invalid input: {exc}").model_dump())
        return

    for warn in profile.warnings:
        yield ("progress", ProgressEvent(stage="profile", message=warn).model_dump())

    # Stage 2: Discovery
    yield ("progress", ProgressEvent(stage="discovery", message=f"Searching live sources in {req.mode} mode").model_dump())
    disc = await discover_candidates(profile, tf)

    for ex in disc.excluded:
        total_excluded += 1
        yield ("excluded", ExcludedEvent(**ex).model_dump())
    for fs in disc.failed_sources:
        total_failed += 1
        yield ("source_failed", SourceFailedEvent(**fs).model_dump())
    yield ("stats", _stats_payload(tf, llm))

    if not disc.candidates:
        save_session(search_id, [])
        msg = (
            f"No candidate pages found for {req.mode} mode "
            f"({total_excluded} excluded, {total_failed} source failures). "
            "Try broader roles, fewer constraints, or Hybrid mode."
        )
        yield ("done", DoneEvent(search_id=search_id, result_count=0, message=msg).model_dump())
        return

    # Stage 3: Extraction
    yield (
        "progress",
        ProgressEvent(
            stage="extraction",
            message=f"Fetching and extracting up to {len(disc.candidates)} candidate pages",
        ).model_dump(),
    )
    ext_task = asyncio.create_task(
        extract_internships(
            disc.candidates,
            search_mode=req.mode,
            tf=tf,
            llm=llm,
            on_progress=_push_progress,
            on_agent_live=_push_agent_live,
        )
    )
    while not ext_task.done():
        try:
            evt = await asyncio.wait_for(event_queue.get(), timeout=0.5)
            yield evt
        except asyncio.TimeoutError:
            pass
    ext = await ext_task
    for evt in _drain_queue():
        yield evt

    for ex in ext.excluded:
        total_excluded += 1
        yield ("excluded", ExcludedEvent(**ex).model_dump())
    for fs in ext.failed_sources:
        total_failed += 1
        yield ("source_failed", SourceFailedEvent(**fs).model_dump())
    yield ("stats", _stats_payload(tf, llm))

    # Stage 4: Normalisation & De-duplication
    yield ("progress", ProgressEvent(stage="normalise", message="Normalising dates, locations, and removing duplicates").model_dump())
    results = normalise_and_deduplicate(ext.results)

    # Decision 1: Follow-through for job-platform-only roles (max 5 per search)
    platform_only = [r for r in results if r.source_type == "job_platform"][:5]
    if platform_only:
        yield (
            "progress",
            ProgressEvent(
                stage="discovery",
                message=f"Following through to official/ATS pages for {len(platform_only)} job-platform listings",
            ).model_dump(),
        )
        follow_cands = []
        for r in platform_only:
            hits = await follow_through_official_search(r.company, r.role_title, tf)
            if hits:
                follow_cands.append(hits[0])
        if follow_cands:
            ft_ext = await extract_internships(
                follow_cands,
                search_mode=req.mode,
                tf=tf,
                llm=llm,
                max_extractions=len(follow_cands),
            )
            if ft_ext.results:
                results = normalise_and_deduplicate(results + ft_ext.results)
            yield ("stats", _stats_payload(tf, llm))

    if not results:
        save_session(search_id, [])
        msg = (
            f"No verified internship openings could be extracted "
            f"({total_excluded} excluded as non-internships/unverified, {total_failed} sources unreachable or blocked). "
            "Try adjusting roles, target companies, or running Discover mode."
        )
        yield ("done", DoneEvent(search_id=search_id, result_count=0, message=msg).model_dump())
        return

    # Stage 5: Ranking
    yield ("progress", ProgressEvent(stage="ranking", message=f"Scoring and ranking {len(results)} internships").model_dump())
    ranked = await rank_results(profile, results, llm, on_progress=_push_progress)
    for evt in _drain_queue():
        yield evt
    for r in ranked:
        yield ("result", r.model_dump())
    yield ("stats", _stats_payload(tf, llm))

    # Stage 6: Live Verification (ttl=0, bypass cache)
    yield (
        "progress",
        ProgressEvent(
            stage="verification",
            message=f"Re-checking top {min(10, len(ranked))} links live (ttl=0)",
        ).model_dump(),
    )
    verified, ver_failed = await verify_results(ranked, tf, max_verify=10)
    for fs in ver_failed:
        total_failed += 1
        yield ("source_failed", SourceFailedEvent(**fs).model_dump())
    for r in verified:
        yield ("result", r.model_dump())

    save_session(search_id, verified)
    yield ("stats", _stats_payload(tf, llm))

    open_count = sum(1 for r in verified if r.status == "open")
    closed_count = sum(1 for r in verified if r.status == "closed")
    unver_count = sum(1 for r in verified if r.status == "unverified")
    done_msg = (
        f"Found {len(verified)} verified internships "
        f"({open_count} open, {closed_count} closed, {unver_count} unverified). "
        "Confirm details on the official employer page before applying."
    )
    yield ("done", DoneEvent(search_id=search_id, result_count=len(verified), message=done_msg).model_dump())