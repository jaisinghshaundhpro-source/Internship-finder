from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from app.discovery import is_linkedin
from app.extraction import normalise_for_evidence
from app.models import Result, ResultStatus
from app.tinyfish import TinyFishClient, TinyFishError

CLOSED_PATTERNS = (
    "no longer accepting applications",
    "applications are closed",
    "application closed",
    "this job is no longer available",
    "position has been filled",
    "role has been filled",
    "posting has expired",
    "this opening is closed",
    "job not found",
    "page not found",
    "404 not found",
)

LOGIN_OR_CAPTCHA_PATTERNS = (
    "sign in to continue",
    "log in to view",
    "verify you are a human",
    "captcha",
    "access denied",
    "just a moment...",
)

APPLY_HINTS = (
    "apply now",
    "apply for this",
    "submit application",
    "apply on",
    "apply here",
    "easy apply",
    "/apply",
    "application",
)


def _is_past_deadline(deadline: str) -> bool:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", deadline or ""):
        return False
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return deadline < today


def _title_present(role_title: str, norm_page: str) -> bool:
    norm_title = normalise_for_evidence(role_title)
    if norm_title and norm_title in norm_page:
        return True
    tokens = [t for t in re.findall(r"[a-z0-9]+", norm_title) if len(t) > 2]
    if not tokens:
        return False
    hits = sum(1 for t in tokens if t in norm_page)
    return hits / len(tokens) >= 0.6


def _has_apply_route(norm_page: str, links: list[Any], apply_url: str) -> bool:
    if any(h in norm_page for h in APPLY_HINTS):
        return True
    for link in links:
        href = link if isinstance(link, str) else str((link or {}).get("url") or (link or {}).get("href") or "")
        if any(k in href.lower() for k in ("apply", "greenhouse", "lever.co", "ashby", "workday", "smartrecruiters")):
            return True
    return apply_url not in ("", "unverified")


async def verify_results(
    results: list[Result],
    tf: TinyFishClient,
    max_verify: int = 10,
) -> tuple[list[Result], list[dict[str, str]]]:
    """Re-fetch shortlisted links with ttl=0 and bypass local cache."""
    if not results:
        return [], []

    failed_sources: list[dict[str, str]] = []
    shortlist = results[:max_verify]
    urls_to_check: list[str] = []
    target_url_by_id: dict[str, str] = {}

    for r in shortlist:
        check_url = r.apply_url if r.apply_url.startswith(("http://", "https://")) else r.source_url
        if is_linkedin(check_url):
            failed_sources.append(
                {"url": check_url, "stage": "verification", "error": "Skipped LinkedIn per responsible-use rules"}
            )
            continue
        target_url_by_id[r.id] = check_url
        if check_url not in urls_to_check:
            urls_to_check.append(check_url)

    pages_by_url: dict[str, dict[str, Any]] = {}
    errors_by_url: dict[str, str] = {}

    if urls_to_check:
        try:
            resp = await tf.fetch(urls_to_check, ttl=0, bypass_cache=True)
            for item in resp.get("results") or []:
                u = str(item.get("url") or "")
                if u:
                    pages_by_url[u] = item
            for err in resp.get("errors") or []:
                u = str(err.get("url") or "")
                msg = str(err.get("error") or "Fetch error")
                if u:
                    errors_by_url[u] = msg
                    failed_sources.append({"url": u, "stage": "verification", "error": msg})
        except TinyFishError as exc:
            failed_sources.append({"url": "verify_batch", "stage": "verification", "error": str(exc)})

    now_iso = datetime.now(timezone.utc).isoformat()
    verified: list[Result] = []

    for idx, r in enumerate(results):
        if idx >= max_verify:
            verified.append(
                r.model_copy(
                    update={
                        "status": "unverified",
                        "confidence": round(min(r.confidence, 0.5), 2),
                        "confidence_reason": "Outside top-10 live verification shortlist",
                    }
                )
            )
            continue

        if _is_past_deadline(r.deadline):
            verified.append(
                r.model_copy(
                    update={
                        "status": "closed",
                        "retrieved_at": now_iso,
                        "confidence": 0.9,
                        "confidence_reason": f"Deadline {r.deadline} has already passed",
                    }
                )
            )
            continue

        check_url = target_url_by_id.get(r.id)
        if not check_url:
            verified.append(
                r.model_copy(
                    update={
                        "status": "unverified",
                        "apply_url": "unverified",
                        "retrieved_at": now_iso,
                        "confidence": 0.3,
                        "confidence_reason": "LinkedIn link skipped per responsible-use rules",
                    }
                )
            )
            continue

        if check_url in errors_by_url:
            err_msg = errors_by_url[check_url].lower()
            if any(code in err_msg for code in ("404", "410", "not found")):
                status: ResultStatus = "closed"
                conf = 0.85
                reason = f"Live re-check returned not found ({errors_by_url[check_url][:80]})"
            else:
                status = "unverified"
                conf = 0.35
                reason = f"Live re-check failed ({errors_by_url[check_url][:80]})"
            verified.append(
                r.model_copy(
                    update={
                        "status": status,
                        "retrieved_at": now_iso,
                        "confidence": conf,
                        "confidence_reason": reason,
                    }
                )
            )
            continue

        page = pages_by_url.get(check_url)
        if not page or not (page.get("text") or "").strip():
            verified.append(
                r.model_copy(
                    update={
                        "status": "unverified",
                        "retrieved_at": now_iso,
                        "confidence": 0.4,
                        "confidence_reason": "Live re-check returned empty or JS-only page",
                    }
                )
            )
            continue

        text = str(page.get("text") or "")
        title = str(page.get("title") or "")
        links = page.get("links") or []
        norm_page = normalise_for_evidence(f"{title}\n{text}")

        # Login wall / CAPTCHA check
        if len(text.strip()) < 1500 and any(p in norm_page for p in LOGIN_OR_CAPTCHA_PATTERNS):
            failed_sources.append(
                {"url": check_url, "stage": "verification", "error": "Login wall or CAPTCHA on live re-check"}
            )
            verified.append(
                r.model_copy(
                    update={
                        "status": "unverified",
                        "retrieved_at": now_iso,
                        "confidence": 0.35,
                        "confidence_reason": "Live re-check hit login wall or CAPTCHA",
                    }
                )
            )
            continue

        closed_hit = next((p for p in CLOSED_PATTERNS if p in norm_page), None)
        if closed_hit or r.status == "closed":
            verified.append(
                r.model_copy(
                    update={
                        "status": "closed",
                        "retrieved_at": now_iso,
                        "confidence": 0.9,
                        "confidence_reason": f"Closed wording detected on live page ('{closed_hit or 'closed_signal'}')",
                    }
                )
            )
            continue

        has_title = _title_present(r.role_title, norm_page)
        has_apply = _has_apply_route(norm_page, links, r.apply_url)

        if has_title and has_apply:
            ev_bonus = min(0.2, 0.04 * len(r.evidence))
            verified.append(
                r.model_copy(
                    update={
                        "status": "open",
                        "retrieved_at": now_iso,
                        "confidence": round(min(0.98, 0.78 + ev_bonus), 2),
                        "confidence_reason": f"Live re-check confirmed title and apply route ({len(r.evidence)} verified quotes)",
                    }
                )
            )
        else:
            missing_parts = []
            if not has_title:
                missing_parts.append("role title")
            if not has_apply:
                missing_parts.append("apply route")
            verified.append(
                r.model_copy(
                    update={
                        "status": "unverified",
                        "retrieved_at": now_iso,
                        "confidence": 0.5,
                        "confidence_reason": f"Page loaded but could not confirm {' and '.join(missing_parts)}",
                    }
                )
            )

    return verified, failed_sources