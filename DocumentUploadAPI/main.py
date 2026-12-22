
from fastapi import FastAPI, UploadFile, File, HTTPException
from pathlib import Path
import shutil
import uuid

app = FastAPI(
    title="Agentic AI Document Upload API",
    description="Upload documents for Agentic AI processing",
    version="1.0.0"
)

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
