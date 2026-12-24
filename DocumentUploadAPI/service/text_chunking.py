
from email.mime import text

from langchain_text_splitters import (RecursiveCharacterTextSplitter)

class TextChunkingService:
    
    def __init__(
            self, 
            chunk_size=500, 
            chunk_overlap=100):

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )

    def create_chunks(self, text: str) -> list[str]:
         if not text or not text.strip():
            return []

            return self.splitter.split_text(text)

    def create_document_chunks(
        self,
        text: str,
        filename: str
    ):

        documents = self.splitter.create_documents(
            texts=[text],
            metadatas=[{"source": filename}]
        )

        for index, document in enumerate(documents):
            document.metadata["chunk_id"] = index + 1

        return documents