from __future__ import annotations

import csv
import io
import json
from collections import OrderedDict

from app.models import Result

MAX_SESSIONS = 20
_SESSIONS: OrderedDict[str, list[Result]] = OrderedDict()

CSV_COLUMNS = [
    "id",
    "search_mode",
    "company",
    "role_title",
    "source_type",
    "source_domain",
    "source_url",
    "apply_url",
    "preferred_source",
    "location",
    "work_mode",
    "duration",
    "stipend",
    "eligibility",
    "posting_date",
    "deadline",
    "status",
    "match_score",
    "eligibility_conflict",
    "matched_skills",
    "missing_skills",
    "skills_required",
    "match_rationale",
    "confidence",
    "confidence_reason",
    "all_source_urls",
    "retrieved_at",
]


def save_session(search_id: str, results: list[Result]) -> None:
    _SESSIONS[search_id] = list(results)
    _SESSIONS.move_to_end(search_id)
    while len(_SESSIONS) > MAX_SESSIONS:
        _SESSIONS.popitem(last=False)


def get_session(search_id: str) -> list[Result] | None:
    return _SESSIONS.get(search_id)


def export_json(results: list[Result]) -> str:
    return json.dumps([r.model_dump() for r in results], indent=2, ensure_ascii=False)


def export_csv(results: list[Result]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_COLUMNS)
    writer.writeheader()
    for r in results:
        d = r.model_dump()
        row = {}
        for col in CSV_COLUMNS:
            val = d.get(col, "")
            if isinstance(val, list):
                row[col] = "; ".join(str(x) for x in val)
            else:
                row[col] = val
        writer.writerow(row)
    return buf.getvalue()