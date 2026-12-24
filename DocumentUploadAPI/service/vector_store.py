
import chromadb
import uuid

from pathlib import Path

from DocumentUploadAPI.service.embedding_service import (
    EmbeddingService
)


class VectorStoreService:

    def __init__(self):

        db_path = (
            Path(__file__).resolve().parents[1]
            / "vector_db"
        )

        self.client = chromadb.PersistentClient(
            path=str(db_path)
        )

        self.collection = (
            self.client.get_or_create_collection(
                name="customer_support_knowledge",
                embedding_function=None,
                metadata={"hnsw:space": "cosine"}
            )
        )

        self.embedding_service = EmbeddingService()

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

        embeddings = (
            self.embedding_service.generate_embeddings(
                chunks
            )
        )

        ids = [
            str(uuid.uuid4())
            for _ in chunks
        ]

        self.collection.add(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas
        )

        return len(chunks)

    def search(self, query: str, top_k: int = 3):

        total = self.collection.count()

        if total == 0:
            return {
                "documents": [[]],
                "metadatas": [[]],
                "distances": [[]]
            }

        query_embedding = (
            self.embedding_service.generate_embedding(
                query
            )
        )

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, total),
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        return results

    def get_document_count(self):

        return self.collection.count()
