
from DocumentUploadAPI.service.embedding_service import (
    EmbeddingService
)

embedding_service = EmbeddingService()

text = "LangChain simplifies AI workflows."

embedding = embedding_service.generate_embedding(text)

print("Input Text:", text)
print("Embedding:", embedding[:10])
print("Embedding Dimensions:", len(embedding))
