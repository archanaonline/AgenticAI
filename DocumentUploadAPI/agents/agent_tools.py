import json
import operator

from typing import Type, type
from pydantic import BaseModel, Field, PrivateAttr
from crewai.tools import BaseTool

from DocumentUploadAPI.service import retrieval_service

# =====================================
# Tool 1: Knowledge Base Search
# =====================================

class SearchInput(BaseModel):

    query: str = Field(
        ...,
        description="Search query for knowledge base"
    )

class KnowledgeSearchTool(BaseTool):
        name: str = "knowledge_search"
        description: str = (
        "Search the customer support knowledge base "
        "and return relevant document content, "
        "source references and similarity scores."
    )
    
        args_schema: Type[BaseModel] = SearchInput

        _retrieval_service = PrivateAttr()
        _retrieved_sources: list = PrivateAttr(
        default_factory=list
    )

        def __init__(self, retrieval_service):

            super().__init__()

            self._retrieval_service = retrieval_service
        @property
        def retrieved_sources(self):

            return list(self._retrieved_sources)

        def _run(self, query: str) -> str:

            documents = (
            self._retrieval_service.retrieve_documents(
                query=query,
                top_k=3,
                min_similarity=0.3
            )
        )

            if not documents:
             return "No relevant information found."

            for document in documents:

                if document not in self._retrieved_sources:
                    self._retrieved_sources.append(document)

                return json.dumps(
                    documents,
                    ensure_ascii=False
                )

# =====================================
# Tool 2: Calculator
# =====================================

class CalculatorInput(BaseModel):

    number1: float

    number2: float

    operation: str = Field(
        ...,
        description=(
            "add, subtract, multiply or divide"
        )
    )
    class CalculatorTool(BaseTool):

        name: str = "calculator"

    description: str = (
        "Perform addition, subtraction, "
        "multiplication or division."
    )

args_schema: Type[BaseModel] = CalculatorInput

def _run(
        self,
        number1: float,
        number2: float,
        operation: str
    ) -> str:

        operations = {
            "add": operator.add,
            "subtract": operator.sub,
            "multiply": operator.mul,
            "divide": operator.truediv
        }

        operation = operation.lower().strip()

        if operation not in operations:
            return "Unsupported operation."

        if operation == "divide" and number2 == 0:
            return "Cannot divide by zero."

        result = operations[operation](
            number1,
            number2
        )

        return str(result)

# =====================================
# Tool 3: Evidence Validation
# =====================================

class ValidationInput(BaseModel):

    quote: str = Field(
        ...,
        description="Exact evidence quote to verify"
    )


class EvidenceValidationTool(BaseTool):

    name: str = "validate_evidence"

    description: str = (
        "Check whether an exact evidence quote "
        "exists in previously retrieved documents."
    )

    args_schema: Type[BaseModel] = ValidationInput

    _search_tool = PrivateAttr()

    def __init__(self, search_tool):

        super().__init__()

        self._search_tool = search_tool

    def _run(self, quote: str) -> str:

        normalized_quote = " ".join(
            quote.lower().split()
        )

        if not normalized_quote:
            return "Empty evidence quote."

        for document in (
            self._search_tool.retrieved_sources
        ):

            content = " ".join(
                document["content"].lower().split()
            )

            if normalized_quote in content:

                source = document["metadata"].get(
                    "source", "Unknown"
                )

                return f"Evidence found in {source}"

        return "Evidence not found."