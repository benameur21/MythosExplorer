"""Lightweight Starlette/Uvicorn web server for MythosExplorer.

Launch with:
    .\\venv\\Scripts\\python.exe web/server.py
Then open http://localhost:8000 in your browser.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict

# Ensure project root is importable when running `python web/server.py`
WEB_DIR = Path(__file__).resolve().parent
ROOT_DIR = WEB_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import uvicorn
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from config.settings import AVAILABLE_LLM_MODELS
from src.rag_pipeline import RAGPipeline
from utils.helpers import format_file_size, get_logger

logger = get_logger(__name__)

# Singleton RAG pipeline shared across requests
_pipeline: RAGPipeline | None = None


def get_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline()
    return _pipeline


def _serialize_chunks(chunks) -> list[Dict[str, Any]]:
    return [
        {
            "rank": c.rank,
            "chunk_id": c.chunk_id,
            "document_name": c.document_name,
            "title": c.title,
            "mythology": c.mythology,
            "page": c.page,
            "similarity_score": c.similarity_score,
            "content": c.content,
            "source_url": c.source_url,
        }
        for c in chunks
    ]


async def index_page(request: Request):
    return FileResponse(WEB_DIR / "index.html")


async def api_status(request: Request):
    p = get_pipeline()
    status = p.get_status()
    status["available_models"] = AVAILABLE_LLM_MODELS
    return JSONResponse(status)


async def api_documents(request: Request):
    p = get_pipeline()
    docs = p.loader.load_documents()
    registry = p.vector_store.load_registry().get("documents", {})
    items = []
    for d in docs:
        reg = registry.get(d.name, {})
        items.append(
            {
                "name": d.name,
                "title": d.metadata.get("title", d.name),
                "mythology": d.metadata.get("mythology", "Non spécifiée"),
                "file_type": d.file_type.upper(),
                "size": format_file_size(d.size_bytes),
                "source_url": d.metadata.get("source_url", ""),
                "total_pages": reg.get("total_pages", "—"),
                "chunk_count": reg.get("chunk_count", 0),
                "indexed": d.name in registry and reg.get("file_hash") == d.file_hash,
                "protected": p.loader.is_protected_document(d.name),
            }
        )
    return JSONResponse({"documents": items, "total_chunks": p.vector_store.get_total_chunks()})


async def api_upload(request: Request):
    p = get_pipeline()
    form = await request.form()
    file_item = form.get("file")
    if file_item is None or not hasattr(file_item, "read"):
        return JSONResponse({"ok": False, "message": "Aucun fichier reçu."}, status_code=400)

    content = await file_item.read()
    saved_path, msg = p.loader.save_uploaded_file(filename=file_item.filename, content=content)
    if saved_path is None:
        return JSONResponse({"ok": False, "message": msg}, status_code=400)

    report = p.index_corpus(force_reindex=False)
    return JSONResponse(
        {
            "ok": True,
            "message": msg,
            "indexed": report.indexed_documents,
            "total_chunks": report.total_chunks_in_store,
            "failed": report.failed_documents,
        }
    )


async def api_delete_document(request: Request):
    p = get_pipeline()
    filename = request.path_params["filename"]
    if p.loader.is_protected_document(filename):
        return JSONResponse(
            {
                "ok": False,
                "message": f"'{filename}' is a protected core corpus document and cannot be deleted.",
                "total_chunks": p.vector_store.get_total_chunks(),
            },
            status_code=403,
        )
    ok, msg = p.delete_document_and_index(filename)
    return JSONResponse(
        {"ok": ok, "message": msg, "total_chunks": p.vector_store.get_total_chunks()},
        status_code=200 if ok else 404,
    )


async def api_reindex(request: Request):
    p = get_pipeline()
    try:
        body = await request.json()
    except Exception:
        body = {}
    force = bool(body.get("force", False))
    report = p.index_corpus(force_reindex=force)
    return JSONResponse(
        {
            "ok": len(report.failed_documents) == 0,
            "indexed": report.indexed_documents,
            "skipped": report.skipped_documents,
            "failed": report.failed_documents,
            "total_chunks": report.total_chunks_in_store,
        }
    )


async def api_settings(request: Request):
    p = get_pipeline()
    body = await request.json()
    p.update_config(
        top_k=body.get("top_k"),
        similarity_threshold=body.get("similarity_threshold"),
        llm_model=body.get("llm_model"),
    )
    return JSONResponse({"ok": True, "status": p.get_status()})


async def api_ask(request: Request):
    p = get_pipeline()
    body = await request.json()
    query = str(body.get("query", "")).strip()
    mode = str(body.get("mode", "qa")).lower()
    civilizations = body.get("civilizations") or [
        "Mythologie grecque",
        "Mythologie égyptienne",
        "Mythologie nordique",
    ]
    civilization = str(body.get("civilization", "Toutes"))

    if not query:
        return JSONResponse({"error": "Empty query."}, status_code=400)

    if mode == "compare":
        res = p.compare_civilizations(
            topic=query,
            civilizations=civilizations,
            chunks_per_civ=int(body.get("chunks_per_civ", 3)),
        )
    elif mode == "myth":
        res = p.explore_myth(
            myth_query=query,
            civilization=civilization,
            top_k=int(body.get("top_k", 6)),
        )
    elif mode == "symbol":
        res = p.explore_symbol(
            symbol=query,
            top_k=int(body.get("top_k", 6)),
        )
    else:
        res = p.ask(query=query)

    return JSONResponse(
        {
            "query": res.query,
            "answer": res.answer,
            "sources": res.sources,
            "retrieved_chunks": _serialize_chunks(res.retrieved_chunks),
            "model": res.model,
            "insufficient_context": res.insufficient_context,
            "error": res.error,
        }
    )


routes = [
    Route("/", index_page),
    Route("/api/status", api_status, methods=["GET"]),
    Route("/api/documents", api_documents, methods=["GET"]),
    Route("/api/documents/upload", api_upload, methods=["POST"]),
    Route("/api/documents/{filename}", api_delete_document, methods=["DELETE"]),
    Route("/api/index", api_reindex, methods=["POST"]),
    Route("/api/settings", api_settings, methods=["POST"]),
    Route("/api/ask", api_ask, methods=["POST"]),
    Mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static"),
]

app = Starlette(debug=False, routes=routes)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    print(f"\n  MythosExplorer Web UI -> http://localhost:{port}\n")
    uvicorn.run(app, host="127.0.0.1", port=port)
