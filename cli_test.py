from __future__ import annotations

import argparse
import asyncio
import json

from dotenv import load_dotenv

from app.discovery import discover_candidates
from app.extraction import extract_internships
from app.llm import LLMClient
from app.models import Preferences, SearchRequest
from app.profile import build_profile
from app.tinyfish import TinyFishClient


async def run_cli(args: argparse.Namespace) -> None:
    load_dotenv()
    tf = TinyFishClient()
    llm = LLMClient()

    req = SearchRequest(
        mode=args.mode,
        skills=[s.strip() for s in args.skills.split(",") if s.strip()],
        roles=[r.strip() for r in args.roles.split(",") if r.strip()],
        degree=args.degree,
        graduation_year=args.graduation_year,
        targets=[t.strip() for t in args.targets.split(",") if t.strip()],
        preferences=Preferences(
            location=args.location,
            work_mode=args.work_mode,
        ),
        resume_text=args.resume_text,
    )

    print("=== Stage 1: Profile ===")
    profile = await build_profile(req, llm)
    print(
        f"Mode={req.mode} | Skills={profile.skills} | Roles={profile.roles} | "
        f"Degree={profile.degree} | Grad={profile.graduation_year} | Targets={profile.targets}"
    )
    if profile.warnings:
        print("Warnings:", profile.warnings)

    print("\n=== Stage 2: Discovery ===")
    disc = await discover_candidates(profile, tf)
    print(f"Candidates kept: {len(disc.candidates)} | Excluded: {len(disc.excluded)} | Failed: {len(disc.failed_sources)}")
    for i, c in enumerate(disc.candidates[:10], 1):
        print(f"  {i}. [{c.source_type}] {c.source_domain} -> {c.title[:70]} ({c.url})")

    print("\n=== Stage 3: Extraction & Evidence Checks ===")

    async def _prog(stage: str, msg: str) -> None:
        print(f"  [progress:{stage}] {msg}")

    async def _live(url: str, s_url: str) -> None:
        print(f"  [agent_live] {url} -> {s_url}")

    ext = await extract_internships(
        disc.candidates,
        search_mode=req.mode,
        tf=tf,
        llm=llm,
        max_extractions=args.max_extractions,
        on_progress=_prog,
        on_agent_live=_live,
    )

    print(
        f"\nExtracted Results: {len(ext.results)} | "
        f"Excluded: {len(ext.excluded)} | Failed Sources: {len(ext.failed_sources)}"
    )
    for i, r in enumerate(ext.results, 1):
        print(f"\n[{i}] {r.company} — {r.role_title}")
        print(f"    Source: {r.source_type} ({r.source_domain}) | Status: {r.status} | Conf: {r.confidence}")
        print(f"    Location: {r.location} | Mode: {r.work_mode} | Duration: {r.duration} | Stipend: {r.stipend}")
        print(f"    Eligibility: {r.eligibility} | Deadline: {r.deadline}")
        print(f"    Skills ({len(r.skills_required)}): {', '.join(r.skills_required[:8])}")
        print(f"    Apply URL: {r.apply_url}")
        if r.evidence:
            print(f"    Evidence: {json.dumps(r.evidence, ensure_ascii=False)[:300]}")

    if ext.excluded:
        print("\n--- Excluded (sample) ---")
        for ex in ext.excluded[:5]:
            print(f"  - {ex['title'][:60]}: {ex['reason']}")

    if ext.failed_sources:
        print("\n--- Failed Sources (sample) ---")
        for fs in ext.failed_sources[:5]:
            print(f"  - [{fs['stage']}] {fs['url']}: {fs['error']}")

    print("\n=== Counters ===")
    print("TinyFish:", tf.stats())
    print("LLM:", llm.stats())


def main() -> None:
    parser = argparse.ArgumentParser(description="CLI test for profile, discovery, and extraction.")
    parser.add_argument("--mode", choices=["hybrid", "discover", "target"], default="hybrid")
    parser.add_argument("--skills", default="Python, FastAPI, SQL, TypeScript")
    parser.add_argument("--roles", default="Software Engineering Intern, Backend Intern")
    parser.add_argument("--degree", default="B.Tech Computer Science")
    parser.add_argument("--graduation-year", type=int, default=2028)
    parser.add_argument("--targets", default="Razorpay, Atlassian")
    parser.add_argument("--location", default="Bengaluru")
    parser.add_argument("--work-mode", choices=["any", "remote", "hybrid", "onsite"], default="any")
    parser.add_argument("--max-extractions", type=int, default=5)
    parser.add_argument("--resume-text", default="")
    args = parser.parse_args()
    asyncio.run(run_cli(args))


if __name__ == "__main__":
    main()