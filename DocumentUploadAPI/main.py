
from aiohttp import request
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from DocumentUploadAPI.service.text_chunking import (TextChunkingService)
from pathlib import Path
import shutil
import uuid
from pydantic import BaseModel, Field

from DocumentUploadAPI.service.text_chunking import (TextChunkingService)

from DocumentUploadAPI.service.vector_store import (VectorStoreService)
import logging
from functools import lru_cache
from fastapi import HTTPException
from pydantic import BaseModel, Field
from DocumentUploadAPI.service.retrieval_service import (
    RetrievalService
)

from DocumentUploadAPI.service.llm_service import (
    LLMService
)

from DocumentUploadAPI.service.rag_service import (
    RAGService
)

app = FastAPI(
    title="Agentic AI Document Upload API",
    description="Upload documents for Agentic AI processing",
    version="1.0.0"
)

vector_store = VectorStoreService()

logger = logging.getLogger(__name__)

retrieval_service = RetrievalService(
    vector_store
)


@lru_cache(maxsize=1)
def get_rag_service():

    return RAGService(
        retrieval_service=retrieval_service,
        llm_service=LLMService()
    )

chunking_service = TextChunkingService(chunk_size=500, chunk_overlap=100)

class ChatRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=5000
    )

    top_k: int = Field(
        default=3,
        ge=1,
        le=20
    )

    min_similarity: float = Field(
        default=0.3,
        ge=0,
        le=1
    )

  
@app.post("/retrieve")
def retrieve_documents(request: ChatRequest):

    documents = retrieval_service.retrieve_documents(
        query=request.question,
        top_k=request.top_k,
        min_similarity=request.min_similarity
    )

    return {
        "question": request.question,
        "total_retrieved": len(documents),
        "documents": documents
    }

@app.post("/chat")
def chat(request: ChatRequest):

    try:

        rag_service = get_rag_service()

        result = rag_service.ask_question(
            question=request.question,
            top_k=request.top_k,
            min_similarity=request.min_similarity
        )

        return {
            "status": "success",
            **result
        }

    except Exception:

        logger.exception("RAG response generation failed")

        raise HTTPException(
            status_code=500,
            detail="Unable to generate response."
        )
  

class ChunkRequest(BaseModel):
    text: str
    filename: str = "document.txt"

class KnowledgeRequest(BaseModel):

    text: str = Field(min_length=1)
    filename: str = "document.txt"


class SearchRequest(BaseModel):

    query: str = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=20)


@app.post("/knowledge/store")
def store_knowledge(request: KnowledgeRequest):

    documents = (
        chunking_service.create_document_chunks(
            text=request.text,
            filename=request.filename
        )
    )

    stored_count = vector_store.add_documents(
        documents
    )

    return {
        "status": "success",
        "filename": request.filename,
        "chunks_stored": stored_count,
        "total_vectors": (
            vector_store.get_document_count()
        )
    }


@app.post("/knowledge/search")
def search_knowledge(request: SearchRequest):

    results = vector_store.search(
        query=request.query,
        top_k=request.top_k
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    search_results = []

    for document, metadata, distance in zip(
        documents,
        metadatas,
        distances
    ):

        search_results.append({
            "content": document,
            "metadata": metadata,
            "distance": distance,
            "similarity_score": round(
                1 - distance, 4
            )
        })

    return {
        "query": request.query,
        "total_results": len(search_results),
        "results": search_results
    }

@app.get("/knowledge/count")
def knowledge_count():

    return {
        "collection": "customer_support_knowledge",
        "total_vectors": (
            vector_store.get_document_count()
        )
    }

@app.post("/chunk")
async def chunk_document(request: ChunkRequest):

        documents = chunking_service.create_document_chunks(
        text=request.text,
        filename=request.filename
    )

        return {
        "status": "success",
        "filename": request.filename,
        "total_chunks": len(documents),
        "chunks": [
            {
                "content": doc.page_content,
                "metadata": doc.metadata
            }
            for doc in documents
        ]
    }


UPLOAD_DIR = Path(__file__).parent / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}


@app.get("/")
def home():
    return {
        "message": "Agentic AI Document Upload API is running"
    }


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):

    extension = Path(file.filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only PDF, DOCX and TXT files are allowed"
        )

    filename = f"{uuid.uuid4()}{extension}"
    filepath = UPLOAD_DIR / filename

    try:
        with filepath.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    finally:
        await file.close()

    return {
        "message": "Document uploaded successfully",
        "original_filename": file.filename,
        "saved_filename": filename,
        "location": str(filepath)
    }


@app.get("/documents")
def list_documents():

    documents = []

    for file in UPLOAD_DIR.iterdir():
        if file.is_file():
            documents.append(file.name)

    return {
        "total": len(documents),
        "documents": documents
    }

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "message": "FastAPI backend is running"
    }
