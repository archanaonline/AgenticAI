
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables before importing
# Hugging Face libraries

ENV_PATH = Path(__file__).resolve().parents[2] / ".env"

load_dotenv(ENV_PATH)

from sentence_transformers import SentenceTransformer


class EmbeddingService:

    def __init__(self):

        self.model_name = "all-MiniLM-L6-v2"

        self.hf_token = os.getenv("HF_TOKEN")

        self.model = SentenceTransformer(
            self.model_name,
            token=self.hf_token
        )

        print("Embedding model loaded successfully")

    def generate_embedding(self, text: str):

        return self.model.encode(
            text,
            normalize_embeddings=True
        ).tolist()

    def generate_embeddings(self, chunks: list[str]):

        return self.model.encode(
            chunks,
            normalize_embeddings=True
        ).tolist()
