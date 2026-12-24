from DocumentUploadAPI.service.retrieval_service import (
    RetrievalService
)

from DocumentUploadAPI.service.llm_service import (
    LLMService  
)

class RAGService:
        
    def __init__(
        self,
        retrieval_service: RetrievalService,
        llm_service: LLMService
    ):
        self.retrieval_service = retrieval_service
        self.llm_service = llm_service

    def ask_question(
        self,
        question: str,
        top_k: int = 3,
        min_similarity: float = 0.3
    ):

      # Step 1: Retrieve relevant chunks

        documents = (
            self.retrieval_service.retrieve_documents(
                query=question,
                top_k=top_k,
                min_similarity=min_similarity
            )
        )

          # Step 2: Handle unavailable information
        if not documents:
               return {
                "question": question,
                "answer": (
                    "I could not find relevant information "
                    "in the uploaded knowledge base."
                ),
                "total_retrieved": 0,
                "sources": []
            }
          # Step 3: Build context
        context = self.retrieval_service.build_context(
            documents
        )

          # Step 4: Generate augmented response
        answer = self.llm_service.generate_response(
            question=question,
            context=context
        )

  # Step 5: Prepare source references
        sources = []

        for document in documents:

            sources.append({
                "filename": document["metadata"].get(
                    "source", "Unknown"
                ),
                "chunk_id": document["metadata"].get(
                    "chunk_id"
                ),
                "similarity_score": document[
                    "similarity_score"
                ],
                "content": document["content"]
            })

        return {
            "question": question,
            "answer": answer,
            "total_retrieved": len(documents),
            "sources": sources
        }