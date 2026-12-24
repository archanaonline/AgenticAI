from DocumentUploadAPI.service.vector_store  import (
    VectorStoreService
)

class RetrievalService:
    def __init__(self, vector_store: VectorStoreService):
        self.vector_store = vector_store


    def retrieve_documents(
        self,
        query: str,
        top_k: int = 3,
        min_similarity: float = 0.3
    ):

        if not query or not query.strip():
            return []
        
        results = self.vector_store.search(
            query=query,
            top_k=top_k
        )

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        retrieved_documents = []

        for content, metadata, distance in zip(
            documents,
            metadatas,
            distances
        ):

            similarity = 1 - distance

            if similarity >= min_similarity:

                retrieved_documents.append({
                    "content": content,
                    "metadata": metadata,
                    "distance": round(distance, 4),
                    "similarity_score": round(
                        similarity, 4
                    )
                })

        retrieved_documents.sort(
            key=lambda item: item["similarity_score"],
            reverse=True
        )

        return retrieved_documents

    def build_context(self, documents):

        context_parts = []

        for index, document in enumerate(
            documents, start=1
        ):

            source = document["metadata"].get(
                "source", "Unknown"
            )

            content = document["content"]

            context_parts.append(
                f"Document {index}\n"
                f"Source: {source}\n"
                f"Content: {content}"
            )

        return "\n\n".join(context_parts)