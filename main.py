"""FastAPI service for the CLIP retrieval engine.

Run:  uvicorn main:app --port 8000
Docs: http://localhost:8000/docs
"""

from contextlib import asynccontextmanager
from dataclasses import asdict

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool

from retrieval import MAX_K, RetrievalEngine, image_from_bytes

engine: RetrievalEngine | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global engine
    engine = RetrievalEngine()
    yield


app = FastAPI(title="CLIP Cross-Modal Retrieval API", lifespan=lifespan)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "images_indexed": engine.image_index.ntotal,
        "captions_indexed": engine.text_index.ntotal if engine.text_index is not None else 0,
    }


@app.get("/search")
def search_images(
    q: str = Query(..., min_length=1, description="Text query"),
    k: int = Query(4, ge=1, le=MAX_K, description="Number of images to return"),
):
    """Text -> image search."""
    try:
        hits = engine.search_images(q, k)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return {"query": q, "results": [asdict(h) for h in hits]}


@app.post("/search/image")
async def search_captions(
    file: UploadFile = File(..., description="Image file"),
    k: int = Query(5, ge=1, le=MAX_K, description="Number of captions to return"),
):
    """Image -> caption search."""
    try:
        image = image_from_bytes(await file.read())
    except Exception:
        raise HTTPException(status_code=400, detail="Uploaded file is not a readable image.")
    try:
        hits = await run_in_threadpool(engine.search_captions, image, k)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    return {"filename": file.filename, "results": [asdict(h) for h in hits]}
