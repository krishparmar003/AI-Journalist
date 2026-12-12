"""FastAPI backend for AI Journalist, a multilingual research-and-writing agent (Vercel entrypoint)."""

import base64
import hmac
import json
import os
import re
import time
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from tavily import TavilyClient

from agent import build_graph, build_translation_graph
from documents import assemble, build_docx, extract_blocks, make_chunks, split_long, text_blocks

load_dotenv()

LANGUAGES = {"English", "Hindi", "Gujarati", "Marathi", "Bengali", "Tamil"}
CONTENT_TYPES = {"Article", "Blog post", "LinkedIn post", "Essay", "Email"}
TONES = {"Professional", "Conversational", "Formal", "Inspirational", "Analytical"}
LENGTHS = {"short": "around 300 words", "medium": "around 800 words", "long": "around 1500 words"}
MODELS = {"openai/gpt-oss-120b", "qwen/qwen3.6-27b", "openai/gpt-oss-20b"}
MAX_UPLOAD = 4 * 1024 * 1024  # Vercel rejects request bodies above ~4.5 MB
MAX_DOC_CHARS = 40_000  # keeps one translation within Groq rate limits and function time limits

# Two ways to use the app:
#  1. Visitors bring their own Groq/Tavily keys (sent with the request, never stored).
#  2. The owner enters OWNER_PASSWORD; the server then uses its own GROQ_API_KEY / TAVILY_API_KEY
#     from environment variables. Server keys are never used without the correct password.

app = FastAPI(title="AI Journalist")


class GenerateRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=500)
    language: str
    content_type: str
    tone: str
    length: str = "medium"
    model: str = "openai/gpt-oss-120b"
    use_web: bool = True
    groq_key: Optional[str] = None
    tavily_key: Optional[str] = None
    owner_password: Optional[str] = Field(default=None, max_length=200)


def sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def friendly_error(e: Exception) -> str:
    msg = str(e)
    low = msg.lower()
    if "429" in low or "rate limit" in low:
        return "Groq rate limit reached. Wait a minute, or switch to a smaller model."
    if "model_not_found" in low or "does not exist" in low or "decommissioned" in low:
        return "This model is not available on your Groq account. Pick another model in the dropdown."
    if "401" in low or "invalid api key" in low or "unauthorized" in low:
        return "Invalid API key (check your Groq and Tavily keys)."
    return f"Something went wrong: {msg[:300]}"


def resolve_keys(owner_password, groq_key, tavily_key):
    """Return (groq_key, tavily_key). Server keys are only released for the correct owner password."""
    if owner_password:
        expected = os.getenv("OWNER_PASSWORD", "")
        if not expected:
            raise HTTPException(403, "Owner access is not configured on this deployment.")
        if not hmac.compare_digest(owner_password.encode(), expected.encode()):
            time.sleep(1.5)  # slow down password guessing
            raise HTTPException(401, "Incorrect owner password.")
        return os.getenv("GROQ_API_KEY"), os.getenv("TAVILY_API_KEY")
    return groq_key, tavily_key


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/generate")
def generate(req: GenerateRequest):
    if req.language not in LANGUAGES:
        raise HTTPException(422, "Unsupported language.")
    if req.content_type not in CONTENT_TYPES:
        raise HTTPException(422, "Unsupported content type.")
    if req.tone not in TONES:
        raise HTTPException(422, "Unsupported tone.")
    if req.length not in LENGTHS:
        raise HTTPException(422, "Unsupported length.")
    if req.model not in MODELS:
        raise HTTPException(422, "Unsupported model.")

    groq_key, tavily_key = resolve_keys(req.owner_password, req.groq_key, req.tavily_key)
    if not groq_key:
        raise HTTPException(400, "A Groq API key is required.")
    if req.use_web and not tavily_key:
        raise HTTPException(400, "A Tavily API key is required for web research (or turn web research off).")

    def events():
        try:
            llm = ChatGroq(model=req.model, api_key=groq_key, temperature=0.6)
            tavily = TavilyClient(api_key=tavily_key) if req.use_web else None

            def search(query: str):
                res = tavily.search(query=query, max_results=3)
                return [
                    {"title": r.get("title", "Untitled"), "url": r["url"], "content": r.get("content", "")[:800]}
                    for r in res.get("results", [])
                ]

            graph = build_graph(llm, search)
            state = {
                "topic": req.topic.strip(),
                "language": req.language,
                "content_type": req.content_type,
                "tone": req.tone,
                "length": LENGTHS[req.length],
                "use_web": req.use_web,
            }
            for update in graph.stream(state, stream_mode="updates"):
                for node, out in update.items():
                    state.update(out)
                    yield sse({"type": "step", "node": node})
            yield sse({
                "type": "result",
                "draft": state.get("draft", ""),
                "sources": state.get("sources", []),
                "feedback": state.get("feedback", ""),
                "revisions": state.get("revisions", 0),
            })
        except Exception as e:  # surfaced to the UI instead of a broken stream
            yield sse({"type": "error", "message": friendly_error(e)})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/translate")
async def translate(
    file: Optional[UploadFile] = File(None),
    text: str = Form(""),
    source_language: str = Form("Auto-detect"),
    target_language: str = Form(...),
    model: str = Form("openai/gpt-oss-120b"),
    glossary: str = Form(""),
    auto_glossary: bool = Form(True),
    groq_key: Optional[str] = Form(None),
    owner_password: Optional[str] = Form(None),
):
    if source_language not in LANGUAGES | {"Auto-detect"} or target_language not in LANGUAGES:
        raise HTTPException(422, "Unsupported language.")
    if model not in MODELS:
        raise HTTPException(422, "Unsupported model.")
    key, _ = resolve_keys(owner_password, groq_key, None)
    if not key:
        raise HTTPException(400, "A Groq API key is required.")

    notes = []
    if file and file.filename:
        data = await file.read(MAX_UPLOAD + 1)
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "File is larger than 4 MB.")
        try:
            blocks, notes = extract_blocks(file.filename, data)
        except ValueError as e:
            raise HTTPException(422, str(e))
        except Exception:
            raise HTTPException(422, "Could not read this file. Is it damaged or password-protected?")
        name = file.filename.rsplit(".", 1)[0]
    elif text.strip():
        blocks, name = text_blocks(text), "translation"
    else:
        raise HTTPException(400, "Upload a file or paste some text.")

    blocks = split_long(blocks)
    total = sum(len(b["text"]) for b in blocks)
    if total > MAX_DOC_CHARS:
        raise HTTPException(413, f"Document is too long ({total:,} characters, limit {MAX_DOC_CHARS:,}). Split it into parts.")

    terms = {}
    for ln in glossary.splitlines():  # "term = translation"
        parts = re.split(r"\s*=>?\s*", ln.strip(), maxsplit=1)
        if len(parts) == 2 and all(p.strip() for p in parts):
            terms[parts[0].strip()] = parts[1].strip()

    def events():
        try:
            llm = ChatGroq(model=model, api_key=key, temperature=0.2)
            graph = build_translation_graph(llm)
            state = {
                "blocks": blocks, "source": source_language, "target": target_language,
                "glossary": terms, "auto_glossary": auto_glossary, "chunks": make_chunks(blocks),
                "idx": 0, "translated": {}, "last": "", "warnings": [],
            }
            for update in graph.stream(state, config={"recursion_limit": 1000}, stream_mode="updates"):
                for node, out in update.items():
                    state.update(out)
                    yield sse({"type": "step", "node": node, "detail": f"{state['idx']}/{len(state['chunks'])}"})
            result = assemble(blocks, state["translated"])
            yield sse({
                "type": "translation",
                "blocks": result,
                "warnings": notes + state["warnings"],
                "filename": f"{name}_{target_language}.docx",
                "docx": base64.b64encode(build_docx(result)).decode(),
            })
        except Exception as e:
            yield sse({"type": "error", "message": friendly_error(e)})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# Local dev only: on Vercel, files in public/ are served by the CDN.
if not os.getenv("VERCEL"):
    app.mount("/", StaticFiles(directory="public", html=True), name="public")
