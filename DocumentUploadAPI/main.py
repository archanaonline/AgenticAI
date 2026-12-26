
from aiohttp import request
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.concurrency import run_in_threadpool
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
from fastapi import Request
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from DocumentUploadAPI.safety.exceptions import (
    ApplicationError
)

from DocumentUploadAPI.safety.logging_config import (
    logger
)

from DocumentUploadAPI.safety.safe_agent_service import (
    SafeAgentService
)

from DocumentUploadAPI.safety.model_monitor import (
    model_monitor
)

from DocumentUploadAPI.safety.input_validator import (
    InputValidator
)
from DocumentUploadAPI.agents.agent_orchestrator import (
    AgentOrchestrator
)

app = FastAPI(
    title="Agentic AI Document Upload API",
    description="Upload documents for Agentic AI processing",
    version="1.0.0"
)


@app.exception_handler(ApplicationError)
async def application_error_handler(
    request: Request,
    exc: ApplicationError
):

    logger.warning(
        "Application error: %s",
        type(exc).__name__
    )

    return JSONResponse(

        status_code=exc.status_code,

        content={

            "status": "error",

            "message": exc.message
        }
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    request: Request,
    exc: RequestValidationError
):

    logger.warning(
        "Invalid request format"
    )

    return JSONResponse(

        status_code=422,

        content={

            "status": "error",

            "message": (
                "Invalid request format. "
                "Please check your input."
            )
        }
    )


@app.exception_handler(Exception)
async def global_exception_handler(
    request: Request,
    exc: Exception
):

    logger.error(
        "Unhandled exception: %s",
        type(exc).__name__
    )

    return JSONResponse(

        status_code=500,

        content={

            "status": "error",

            "message": (
                "An unexpected error occurred. "
                "Please try again later."
            )
        }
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

        logger.exception(
            "RAG response generation failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to generate RAG response."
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

class AgentChatRequest(BaseModel):

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Customer support question"
    )

# Initialize Agent Orchestrator
agent_orchestrator = AgentOrchestrator(
    retrieval_service
)


# Initialize Safety Service
safe_agent_service = SafeAgentService(
    agent_orchestrator
)



@app.post("/agent/chat")
def agent_chat(request: AgentChatRequest):
    return safe_agent_service.execute(
        question=request.question
    )
  
@app.get("/monitor/metrics")
def get_model_metrics():

    return model_monitor.get_metrics()


@app.get("/monitor/health")
def get_model_health():

    return model_monitor.check_model_health()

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

    logger.info(
    "Document indexed successfully. Chunks: %s",
    stored_count
)

    return {
        "status": "success",
        "filename": request.filename,
        "chunks_stored": stored_count,
        "total_vectors": (
            vector_store.get_document_count()
        )
    }

def add_documents(self, documents):

    if not documents:
        return 0

    chunks = [
        doc.page_content
        for doc in documents
    ]

    metadatas = [
        doc.metadata
        for doc in documents
    ]

    print("Generating embeddings for:", len(chunks))

    embeddings = self.embedding_service.generate_embeddings(
        chunks
    )

    print("Embeddings generated:", len(embeddings))

    if len(embeddings) != len(chunks):
        raise ValueError("Embedding count mismatch")

    ids = [
        str(uuid.uuid4())
        for _ in chunks
    ]

    print("Adding documents to ChromaDB")

    self.collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print("ChromaDB count:", self.collection.count())

    return len(chunks)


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
    try:
        print("Filename:", file.filename)

        before_count = vector_store.get_document_count()

        print("Vector count before upload:", before_count)

        # Step 1: Read file
        file_content = await file.read(
            InputValidator.MAX_FILE_SIZE + 1
        )
        print("File size:", len(file_content), "bytes")

        # Step 2: Extract text
        extracted_text = await run_in_threadpool(
            InputValidator.extract_and_validate,
            filename=file.filename,
            content=file_content
        )

        print("Extracted characters:", len(extracted_text))

        # Step 3: Create chunks
        documents = chunking_service.create_document_chunks(
            text=extracted_text,
            filename=file.filename
        )
        print("Chunks created:", len(documents))
        if not documents:
            raise HTTPException(
                status_code=400,
                detail="No document chunks generated."
            )

        # Step 4: Store embeddings
        stored_count = await run_in_threadpool(
            vector_store.add_documents,
            documents
        )
        print("Chunks stored:", stored_count)

        # Step 5: Verify storage
        after_count = vector_store.get_document_count()

        print("Vector count after upload:", after_count)

        if stored_count <= 0 or after_count <= before_count:
            raise HTTPException(
                status_code=500,
                detail="Document indexing could not be confirmed."
            )

        print("========== INGESTION SUCCESS ==========")

        return {
            "status": "success",
            "filename": file.filename,
            "extracted_characters": len(extracted_text),
            "chunks_created": len(documents),
            "chunks_stored": stored_count,
            "vectors_before": before_count,
            "vectors_after": after_count,
            "message": "Document indexed successfully"
        }

    except (ApplicationError, HTTPException):
        raise

    except Exception:
        logger.exception("Document ingestion failed")
        raise HTTPException(
            status_code=500,
            detail="Document ingestion failed."
        )

    finally:
        await file.close()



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
