from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import os
import shutil
import numpy as np

from rag.loader import load_file
from rag.chunker import chunk_text
from rag.embeddings import embed_batch, embed
from rag.vectorstore import VectorStore
from rag.retriever import retrieve
from rag.generator import generate_answer

app = FastAPI()
FRONTEND_URL = os.getenv("FRONTEND_URL")
FastAPI_URL = os.getenv("EXPRESS_URL")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[f"{FRONTEND_URL}", f"{FastAPI_URL}"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class Query(BaseModel):
    query: str

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

ALLOWED_FILE_TYPES = [
    "application/pdf",
    "text/plain",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
]

vectorstore = VectorStore(dim=384)

@app.get("/")
async def health_check():
    return {"message": "FastAPI running"}

@app.post("/upload")
async def upload_files(files: List[UploadFile] = File(...)):

    try:
        uploaded_files = []

        for file in files:

            if file.content_type not in ALLOWED_FILE_TYPES:
                raise HTTPException(status_code=400, detail="Unsupported file type")

            file_path = os.path.join(UPLOAD_DIR, file.filename.replace(" ", "_"))

            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)

            text = load_file(file_path)

            if not text.strip():
                continue

            chunks = chunk_text(text)

            if not chunks:
                continue

            embeddings = embed_batch(chunks)

            embeddings = np.array(embeddings).astype("float32")

            vectorstore.add(embeddings, chunks)

            uploaded_files.append(file.filename)

        return {
            "status": True,
            "files": uploaded_files
        }

    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err))


@app.post("/query")
async def handle_query(payload: Query):

    if not payload.query.strip():
        raise HTTPException(status_code=400, detail="Empty query")

    try:
        context = retrieve(vectorstore, payload.query)

        answer = generate_answer(payload.query, context)

        return {
            "status": True,
            "answer": answer,
            "context": context
        }

    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err))
