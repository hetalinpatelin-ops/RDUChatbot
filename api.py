#!/usr/bin/env python3
"""
FastAPI backend for the RDU Knowledge Base Chatbot.
Replaces Streamlit UI with REST API for Compute Engine deployment.
"""

import os
import json
import logging
from datetime import datetime
from typing import Dict, List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv

from rag_pipeline import RAGPipeline
from document_processor import DocumentProcessor
from local_db import (
    is_configured as db_is_configured,
    add_feedback as db_add_feedback,
    fetch_recent as db_fetch_recent,
    delete_feedback as db_delete_feedback,
    update_feedback as db_update_feedback,
    rehydrate_chroma as db_rehydrate_chroma,
    add_log as db_add_log,
    fetch_logs as db_fetch_logs,
)

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger("kb-chatbot")

app = FastAPI(title="RDU Knowledge Base Chatbot", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static frontend
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", include_in_schema=False)
def serve_frontend():
    return FileResponse("static/index.html")

# ---- Global state ----
rag_pipeline: Optional[RAGPipeline] = None
doc_processor: Optional[DocumentProcessor] = None
gemini_client = None
gemini_model_name: Optional[str] = None
local_llm_client = None
local_llm_model: Optional[str] = None
use_local_llm = False
admin_mode = os.getenv("ADMIN_MODE", "false").lower() == "true"


# ---- Request/Response models ----
class ChatRequest(BaseModel):
    query: str
    n_results: int = 6
    max_distance: Optional[float] = 2.5


class ChatResponse(BaseModel):
    response: str
    sources: List[str] = []


class IngestRequest(BaseModel):
    folder_path: str = "documents"


class FeedbackRequest(BaseModel):
    text: str
    source: str = "user_feedback"
    file_id: Optional[str] = None
    file_name: Optional[str] = None
    timestamp: Optional[str] = None


class FeedbackUpdateRequest(BaseModel):
    text: str


class SetupLLMRequest(BaseModel):
    provider: str  # "gemini" or "local"
    api_key: str
    model: Optional[str] = None
    base_url: Optional[str] = None


class SetupGeminiResponse(BaseModel):
    success: bool
    model: Optional[str] = None
    message: str


# ---- Helpers ----
def get_rag_pipeline() -> RAGPipeline:
    global rag_pipeline
    if rag_pipeline is None:
        rag_pipeline = RAGPipeline(
            model_name="all-MiniLM-L6-v2",
            chroma_path="/app/chroma_db",
            collection_name="kb_documents_v2",
        )
        # Rehydrate feedback from SQLite into ChromaDB on first init
        try:
            db_rehydrate_chroma(rag_pipeline)
        except Exception as e:
            logger.warning("Rehydrate skipped: %s", e)
    return rag_pipeline


def format_context(results: List[Dict]) -> str:
    blocks = []
    for r in results:
        meta = r.get("metadata", {}) or {}
        source = meta.get("file_name") or meta.get("filename") or meta.get("source") or "Unknown source"
        text = (r.get("document") or "").strip()
        if text:
            blocks.append(f"Source: {source}\n{text}")
    return "\n\n---\n\n".join(blocks)


def get_active_llm_provider() -> str:
    if use_local_llm and local_llm_client:
        return "local"
    if gemini_client:
        return "gemini"
    if local_llm_client:
        return "local"
    return "none"


def generate_llm_response(query: str, results: List[Dict]) -> str:
    context = format_context(results)
    if not context:
        return "I couldn't find relevant information in the knowledge base for that question."

    prompt = (
        "You are a helpful knowledge-base assistant. Answer using only the provided context. "
        "If the context does not contain the answer, say you don't know based on the available documents.\n\n"
        f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"
    )

    provider = get_active_llm_provider()
    try:
        if provider == "local" and local_llm_client:
            from openai import OpenAI
            client = OpenAI(api_key=os.getenv("LOCAL_LLM_API_KEY", "dummy"), base_url=local_llm_model or "http://localhost:11434/v1")
            response = client.chat.completions.create(
                model=os.getenv("LOCAL_LLM_MODEL", "auto"),
                messages=[
                    {"role": "system", "content": "Answer from provided context only. If missing, say you don't know."},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=1000,
            )
            return response.choices[0].message.content
        if provider == "gemini" and gemini_client:
            response = gemini_client.models.generate_content(
                model=gemini_model_name or "gemini-flash-lite-latest",
                contents=prompt,
            )
            return getattr(response, "text", "") or "Sorry, I couldn't generate a response."
        return "No LLM configured. Set GOOGLE_API_KEY or configure a local LLM via /setup-llm."
    except Exception as e:
        logger.error(f"Error generating response: {e}")
        return f"Sorry, I encountered an error generating a response: {e}"


# ---- Startup ----
@app.on_event("startup")
def startup():
    global rag_pipeline
    try:
        rag_pipeline = RAGPipeline(
            model_name="all-MiniLM-L6-v2",
            chroma_path="/app/chroma_db",
            collection_name="kb_documents_v2",
        )
        db_rehydrate_chroma(rag_pipeline)
        db_add_log("INFO", "RAG pipeline initialized on startup", "api")
    except Exception as e:
        logger.error(f"Startup RAG init failed: {e}")
        db_add_log("ERROR", f"Startup RAG init failed: {e}", "api")

    # Configure Gemini from env if available
    api_key = os.getenv("GOOGLE_API_KEY", "")
    if api_key:
        try:
            from google import genai
            client = genai.Client(api_key=api_key)
            models_to_try = [
                'gemini-flash-lite-latest',
                'gemini-2.0-flash-lite',
                'gemini-2.0-flash',
                'gemini-1.5-flash',
                'gemini-1.5-flash-8b',
            ]
            for model_name in models_to_try:
                try:
                    response = client.models.generate_content(model=model_name, contents="test")
                    global gemini_client, gemini_model_name
                    gemini_client = client
                    gemini_model_name = model_name
                    db_add_log("INFO", f"Gemini configured: {model_name}", "api")
                    break
                except Exception:
                    continue
        except Exception as e:
            logger.warning(f"Gemini auto-config failed: {e}")


# ---- Endpoints ----
@app.get("/")
def root():
    return {"status": "ok", "service": "RDU Knowledge Base Chatbot", "version": "2.0.0"}


@app.get("/health")
def health():
    return {"status": "healthy", "rag_ready": rag_pipeline is not None}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    try:
        rp = get_rag_pipeline()
        search_result = rp.search(req.query, n_results=req.n_results)
        results = search_result.get("results", []) or []

        if req.max_distance is not None:
            filtered = []
            for r in results:
                d = r.get("distance")
                try:
                    if d is None or float(d) <= float(req.max_distance):
                        filtered.append(r)
                except Exception:
                    filtered.append(r)
            results = filtered

        sources = []
        for r in results:
            meta = r.get("metadata", {}) or {}
            name = meta.get("file_name") or meta.get("filename") or meta.get("source")
            if name and name not in sources:
                sources.append(str(name))

        response = generate_llm_response(req.query, results)
        return ChatResponse(response=response, sources=sources)
    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest")
def ingest(req: IngestRequest = Body(default=IngestRequest())):
    """Process local documents folder into the knowledge base."""
    try:
        rp = get_rag_pipeline()
        folder_path = req.folder_path
        if not os.path.exists(folder_path):
            raise HTTPException(status_code=404, detail=f"Folder not found: {folder_path}")

        supported_extensions = (".txt", ".md", ".pdf", ".docx", ".json", ".xlsx", ".xlsm")
        processed = 0
        failed = 0
        total_chunks = 0

        for filename in os.listdir(folder_path):
            if not filename.lower().endswith(supported_extensions):
                continue
            filepath = os.path.join(folder_path, filename)
            try:
                content = extract_text_from_file(filepath)
                if not content.strip():
                    failed += 1
                    continue

                metadata = {
                    "file_id": f"local::{filename}",
                    "file_name": filename,
                    "filename": filename,
                    "filepath": filepath,
                    "source": "local_folder",
                    "processed_at": datetime.now().isoformat(),
                }

                if filename.lower().endswith(".md"):
                    chunks = rp.chunk_markdown(content, filename)
                    if chunks:
                        rp.add_documents(chunks=chunks, metadata=metadata, replace_existing=True)
                        processed += 1
                        total_chunks += len(chunks)
                    else:
                        failed += 1
                else:
                    ok = rp.add_document(content, metadata, chunk=True, replace_existing=True)
                    if ok:
                        processed += 1
                        total_chunks += len(rp.chunk_text(content)) if content else 0
                    else:
                        failed += 1
            except Exception as e:
                logger.error(f"Error processing {filename}: {e}")
                failed += 1

        db_add_log("INFO", f"Ingested {processed} docs, {failed} failed, {total_chunks} chunks from {folder_path}", "ingest")
        return {"processed": processed, "failed": failed, "chunks_added": total_chunks, "folder": folder_path}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ingest error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats")
def stats():
    try:
        rp = get_rag_pipeline()
        return rp.get_collection_stats()
    except Exception as e:
        logger.error(f"Stats error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/feedback")
def get_feedback(limit: int = 50):
    return db_fetch_recent(limit=limit)


@app.post("/feedback")
def post_feedback(req: FeedbackRequest):
    metadata = {
        "file_id": req.file_id or f"feedback::{datetime.now().strftime('%Y%m%d%H%M%S%f')}",
        "file_name": req.file_name or f"feedback_{datetime.now().strftime('%Y-%m-%d_%H%M%S')}",
        "source": req.source,
        "timestamp": req.timestamp or datetime.now().isoformat(),
        "type": "feedback",
    }
    ok = db_add_feedback(req.text, metadata)
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to add feedback")

    # Also add to ChromaDB so it's searchable
    try:
        rp = get_rag_pipeline()
        rp.add_document(req.text, metadata, chunk=True, replace_existing=False)
    except Exception as e:
        logger.warning(f"Feedback added to DB but not ChromaDB: {e}")

    return {"status": "ok", "metadata": metadata}


@app.delete("/feedback/{feedback_id}")
def delete_feedback_endpoint(feedback_id: int):
    ok = db_delete_feedback(feedback_id)
    if not ok:
        raise HTTPException(status_code=500, detail="Delete failed")
    return {"status": "deleted"}


@app.put("/feedback/{feedback_id}")
def update_feedback_endpoint(feedback_id: int, req: FeedbackUpdateRequest):
    ok = db_update_feedback(feedback_id, req.text)
    if not ok:
        raise HTTPException(status_code=500, detail="Update failed")
    return {"status": "updated"}


@app.get("/inspect")
def inspect_chunks(limit_per_file: int = 10):
    try:
        rp = get_rag_pipeline()
        all_data = rp.collection.get(include=["documents", "metadatas"])
        docs = all_data.get("documents", [])
        metas = all_data.get("metadatas", [])
        by_file = {}
        for i, doc in enumerate(docs):
            meta = metas[i] if i < len(metas) else {}
            fname = str(meta.get("file_name", meta.get("filename", "Unknown")))
            by_file.setdefault(fname, []).append({"document": doc, "metadata": meta})
        result = {}
        for fname, chunks in by_file.items():
            result[fname] = {
                "count": len(chunks),
                "preview": chunks[:limit_per_file],
            }
        return result
    except Exception as e:
        logger.error(f"Inspect error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/setup-llm")
def setup_llm(req: SetupLLMRequest):
    global gemini_client, gemini_model_name, local_llm_client, local_llm_model, use_local_llm

    if req.provider == "gemini":
        from google import genai
        client = genai.Client(api_key=req.api_key)
        model_name = req.model or "gemini-flash-lite-latest"
        try:
            client.models.generate_content(model=model_name, contents="test")
            gemini_client = client
            gemini_model_name = model_name
            use_local_llm = False
            db_add_log("INFO", f"Gemini LLM configured: {model_name}", "api")
            return SetupGeminiResponse(success=True, model=model_name, message="Gemini configured")
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Gemini setup failed: {e}")

    elif req.provider == "local":
        from openai import OpenAI
        base_url = req.base_url or "http://localhost:11434/v1"
        model = req.model or "auto"
        try:
            client = OpenAI(api_key=req.api_key or "dummy", base_url=base_url)
            client.chat.completions.create(model=model, messages=[{"role": "user", "content": "Hello"}], max_tokens=5)
            local_llm_client = client
            local_llm_model = model
            use_local_llm = True
            db_add_log("INFO", f"Local LLM configured: {model} @ {base_url}", "api")
            return SetupGeminiResponse(success=True, model=model, message="Local LLM configured")
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Local LLM setup failed: {e}")

    raise HTTPException(status_code=400, detail="Invalid provider. Use 'gemini' or 'local'.")


@app.get("/logs")
def get_logs(limit: int = 100):
    return db_fetch_logs(limit=limit)


# ---- Document text extraction (moved from app.py, Streamlit-free) ----
def extract_text_from_file(filepath: str) -> str:
    ext = os.path.splitext(filepath)[1].lower()
    if ext in (".txt", ".md", ".json"):
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read()
    elif ext == ".pdf":
        import fitz
        doc = fitz.open(filepath)
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        return text
    elif ext == ".docx":
        import docx
        doc = docx.Document(filepath)
        return "\n".join([para.text for para in doc.paragraphs])
    elif ext in (".xlsx", ".xlsm"):
        import openpyxl
        wb = openpyxl.load_workbook(filepath, read_only=True, data_only=True)
        text_parts = []
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = list(ws.iter_rows(values_only=True))
            if not rows:
                continue
            headers = [str(h).strip() if h is not None else f"col_{i}" for i, h in enumerate(rows[0])]
            text_parts.append(f"=== Sheet: {sheet_name} ===")
            name_idx = None
            phone_indices = []
            for i, h in enumerate(headers):
                hl = h.lower()
                if name_idx is None and ("name" in hl or "contact" in hl):
                    name_idx = i
                if "phone" in hl:
                    phone_indices.append(i)
            for row in rows[1:]:
                row_vals = []
                phone_vals = []
                name_val = None
                for i, v in enumerate(row):
                    if v is not None:
                        h = headers[i] if i < len(headers) else f"col_{i}"
                        row_vals.append(f"{h}: {v}")
                        if "phone" in h.lower() and str(v).strip():
                            phone_vals.append(str(v).strip())
                        if name_idx is not None and i == name_idx:
                            name_val = str(v).strip()
                if row_vals:
                    text_parts.append(" | ".join(row_vals))
                if name_val and phone_vals:
                    for p in phone_vals:
                        text_parts.append(f"{name_val} phone number: {p}")
                for p in phone_vals:
                    text_parts.append(f"phone number: {p}")
            for row in rows[1:]:
                vals = [str(v).strip() for v in row if v is not None]
                if vals:
                    text_parts.append(" ".join(vals))
        wb.close()
        return "\n".join(text_parts)
    return ""


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
