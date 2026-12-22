from pathlib import Path
from functools import lru_cache
from xmlrpc import client

import chromadb
from chromadb.utils import embedding_functions

BASE_DIR = Path(__file__).resolve().parent.parent

VECTOR_STORE_DIR = BASE_DIR / "vector_store"

collection_name = "documents"

@lru_cache(maxsize=1)
def get_collection():
    client = chromadb.PersistentClient(
       path=str(VECTOR_STORE_DIR)
    )
    
    embedding_function = (
        embedding_functions
        .SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
    )


    collection = client.get_collection(
        name=collection_name,        
        embedding_function=embedding_functions
    )

    return collection


    def retrieve_documents(question: str, top_k: int = 5):
        
    collection = get_collection()

    total_documents = collection.count()

    if total_documents == 0:
        return []

    results = collection.query(
        query_texts=[question],
        n_results=min(top_k, total_documents),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=ef
    )

    return collection
