from __future__ import annotations

import argparse
import asyncio
import json
from urllib.parse import urlparse

from dotenv import load_dotenv

from app.discovery import Candidate, classify_source_type, extract_domain
from app.extraction import extract_internships, run_agent_fallback
from app.llm import LLMClient, LLMError
from app.tinyfish import TinyFishClient, TinyFishError


async def run_careers_agent_test(careers_url: str) -> None:
    """Test Agent fallback on a single careers URL, log all raw SSE events, then Fetch + evidence-check detail URLs."""
    load_dotenv()
    tf = TinyFishClient()
    llm = LLMClient()

    print(f"=== Agent Fallback Test: {careers_url} ===")
    budget = [2]

    async def _on_raw(evt: dict) -> None:
        print("RAW EVENT:", json.dumps(evt, ensure_ascii=False))

    async def _on_prog(stage: str, msg: str) -> None:
        print(f"[progress:{stage}] {msg}")

    async def _on_live(url: str, s_url: str) -> None:
        print(f"[agent_live] {url} -> {s_url}")

    detail_urls, err = await run_agent_fallback(
        careers_url,
        tf,
        budget,
        on_progress=_on_prog,
        on_agent_live=_on_live,
        on_raw_event=_on_raw,
    )
    print(f"\nAgent returned {len(detail_urls)} detail URLs | error={err}")
    for i, u in enumerate(detail_urls, 1):
        print(f"  {i}. {u}")

    if detail_urls:
        print("\n=== Fetching & Evidence-Checking Returned Detail URLs ===")
        cands = [
            Candidate(
                url=u,
                title=u,
                snippet="",
                source_type=classify_source_type(u),
                source_domain=extract_domain(u),
                is_target=True,
            )
            for u in detail_urls
        ]
        ext = await extract_internships(
            cands,
            search_mode="target",
            tf=tf,
            llm=llm,
            max_extractions=len(cands),
            on_progress=_on_prog,
            on_agent_live=_on_live,
        )
        print(
            f"Verified Results: {len(ext.results)} | "
            f"Excluded: {len(ext.excluded)} | Failed: {len(ext.failed_sources)}"
        )
        for i, r in enumerate(ext.results, 1):
            print(
                f"  [{i}] {r.company} — {r.role_title} | loc={r.location} | "
                f"deadline={r.deadline} | quotes={len(r.evidence)} | apply={r.apply_url}"
            )
        for fs in ext.failed_sources:
            print(f"  [failed:{fs['stage']}] {fs['url']} -> {fs['error']}")

    print("\n=== Counters ===")
    print("TinyFish:", tf.stats())
    print("LLM:", llm.stats())


async def run_smoke(run_agent: bool, agent_url: str) -> None:
    load_dotenv()
    tf = TinyFishClient()
    llm = LLMClient()

    print("=== 1. TinySearch ===")
    fetch_target = "https://example.com"
    try:
        search_res = await tf.search(
            query="software engineering intern India 2026",
            purpose="Smoke test for internship search",
            location="IN",
            bypass_cache=True,
        )
        print("Top-level keys:", list(search_res.keys()))
        items = search_res.get("results") or []
        print("Result count:", len(items))
        if items:
            print("First result keys:", list(items[0].keys()))
            for item in items:
                u = item.get("url", "")
                if u and "linkedin.com" not in urlparse(u).netloc.lower():
                    fetch_target = u
                    break
    except TinyFishError as exc:
        print("TinySearch FAILED:", exc)

    print(f"\n=== 2. TinyFetch ({fetch_target}) ===")
    try:
        fetch_res = await tf.fetch([fetch_target], bypass_cache=True)
        print("Top-level keys:", list(fetch_res.keys()))
        f_results = fetch_res.get("results") or []
        f_errors = fetch_res.get("errors") or []
        print("results count:", len(f_results), "| errors count:", len(f_errors))
        if f_results:
            first = f_results[0]
            print("First result keys:", list(first.keys()))
            text = first.get("text") or ""
            print("text length:", len(text), "| links count:", len(first.get("links") or []))
        if f_errors:
            print("errors[0]:", f_errors[0])
    except TinyFishError as exc:
        print("TinyFetch FAILED:", exc)

    print("\n=== 3. LLM Models ===")
    targets = llm.configured_targets()
    if not targets:
        print("No LLM keys configured in .env")
    for provider, model in targets:
        try:
            res = await llm.probe_model(
                provider,
                model,
                system_prompt="Return a compact JSON object with keys ok (bool) and echo (string).",
                user_prompt=f"Confirm JSON works for {model}.",
            )
            raw = res["raw"]
            msg_keys = list((raw.get("choices") or [{}])[0].get("message", {}).keys())
            print(
                f"[{provider}/{model}] OK | top keys: {list(raw.keys())} | "
                f"message keys: {msg_keys} | parsed: {res['parsed']}"
            )
        except LLMError as exc:
            print(f"[{provider}/{model}] FAILED: {exc}")

    if run_agent:
        print(f"\n=== 4. TinyAgent SSE ({agent_url}) ===")

        async def _print_event(evt: dict) -> None:
            print("RAW EVENT:", json.dumps(evt, ensure_ascii=False)[:600])

        try:
            agent_res = await tf.run_agent(
                url=agent_url,
                goal="List up to 3 job titles and their detail URLs visible on this page. Do not log in.",
                browser_profile="lite",
                max_duration_seconds=60,
                on_event=_print_event,
            )
            print("Total events:", len(agent_res["events"]))
            print("Streaming URL:", agent_res["streaming_url"])
        except TinyFishError as exc:
            print("TinyAgent FAILED:", exc)

    print("\n=== Counters ===")
    print("TinyFish:", tf.stats())
    print("LLM:", llm.stats())


def main() -> None:
    parser = argparse.ArgumentParser(description="Live smoke test for TinyFish and LLM clients.")
    parser.add_argument("--agent", action="store_true", help="Also run one small TinyAgent SSE call.")
    parser.add_argument(
        "--agent-url",
        default="https://news.ycombinator.com/jobs",
        help="Public page for --agent smoke test.",
    )
    parser.add_argument(
        "--careers-url",
        default="",
        help="Run the full Agent fallback + Fetch + evidence check on a careers URL and log raw SSE events.",
    )
    args = parser.parse_args()
    if args.careers_url:
        asyncio.run(run_careers_agent_test(args.careers_url))
    else:
        asyncio.run(run_smoke(args.agent, args.agent_url))


if __name__ == "__main__":
    main()