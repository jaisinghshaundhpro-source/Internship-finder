from __future__ import annotations

import json
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse

from app.export import export_csv, export_json, get_session
from app.llm import LLMClient
from app.models import SearchRequest
from app.pipeline import run_search_pipeline
from app.tinyfish import TinyFishClient

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
INDEX_HTML = BASE_DIR / "static" / "index.html"

app = FastAPI(title="Internship Finder (TinyFish x GDG Build Day)")

tf_client = TinyFishClient()
llm_client = LLMClient()


@app.get("/", response_class=HTMLResponse)
async def serve_index() -> Response:
    if INDEX_HTML.exists():
        return FileResponse(INDEX_HTML)
    return HTMLResponse(
        "<h1>Internship Finder API is running</h1>"
        "<p><code>static/index.html</code> has not been created yet. "
        "POST to <code>/api/search</code> or GET <code>/api/export</code>.</p>"
    )


@app.post("/api/search")
async def api_search(req: SearchRequest) -> StreamingResponse:
    async def _sse_stream():
        async for event_type, payload in run_search_pipeline(req, tf_client, llm_client):
            data = json.dumps(payload, ensure_ascii=False)
            yield f"event: {event_type}\ndata: {data}\n\n"

    return StreamingResponse(
        _sse_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/export")
async def api_export(
    search_id: str = Query(..., min_length=1),
    format: str = Query("json", pattern="^(csv|json)$"),
) -> Response:
    results = get_session(search_id)
    if results is None:
        raise HTTPException(status_code=404, detail=f"No results found for search_id '{search_id}'")

    if format == "csv":
        content = export_csv(results)
        return Response(
            content=content,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="internships_{search_id}.csv"'},
        )

    content = export_json(results)
    return Response(
        content=content,
        media_type="application/json; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="internships_{search_id}.json"'},
    )