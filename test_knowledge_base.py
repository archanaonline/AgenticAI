import json

from DocumentUploadAPI.service.vector_store import (
    VectorStoreService )

from DocumentUploadAPI.service.retrieval_service import (
    RetrievalService)

vector_store = VectorStoreService()

retrieval_service = RetrievalService(
    vector_store)

print("\n========== KNOWLEDGE BASE DEBUG ==========")

print("Total vectors:", vector_store.get_document_count())

print("\nStored Documents:")

stored_documents = vector_store.collection.get(
    limit=10,
    include=["documents", "metadatas"]
)
print(json.dumps(
    stored_documents,
    indent=4,
    ensure_ascii=False
))

question = "What is the refund period?"

print("\n========== VECTOR SEARCH ==========")

results = vector_store.search(
    query=question,
    top_k=5
)

print(json.dumps(
    results,
    indent=4,
    ensure_ascii=False
))

print("\n========== DOCUMENT RETRIEVAL ==========")

for threshold in [0.0, 0.2, 0.3, 0.5]:

    documents = retrieval_service.retrieve_documents(
        query=question,
        top_k=5,
        min_similarity=threshold
    )

    print("\nSimilarity threshold:", threshold)

    print("Retrieved documents:", len(documents))

    for document in documents:

        print("Source:", document["metadata"])

        print("Similarity:", document["similarity_score"])

        print("Content:", document["content"])

print("\n========== DEBUG COMPLETED ==========")