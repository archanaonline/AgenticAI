
from DocumentUploadAPI.service.vector_store import (
    VectorStoreService
)

from DocumentUploadAPI.service.retrieval_service import (
    RetrievalService
)

vector_store = VectorStoreService()

retrieval_service = RetrievalService(
    vector_store
)

query = "How can I reset my password?"

documents = retrieval_service.retrieve_documents(
    query=query,
    top_k=3,
    min_similarity=0.3
)

print("User Query:", query)
print("Retrieved Documents:", len(documents))

for document in documents:

    print("\nContent:", document["content"])

    print("Metadata:", document["metadata"])

    print(
        "Similarity:",
        document["similarity_score"]
    )

print("\nGenerated Context:")

print(
    retrieval_service.build_context(documents)
)
