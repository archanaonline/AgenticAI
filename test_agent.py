
import json

from DocumentUploadAPI.service.vector_store import (
    VectorStoreService
)

from DocumentUploadAPI.service.retrieval_service import (
    RetrievalService
)

from DocumentUploadAPI.agents.agent_orchestrator import (
    AgentOrchestrator
)


vector_store = VectorStoreService()

retrieval_service = RetrievalService(
    vector_store
)

agent_service = AgentOrchestrator(
    retrieval_service
)

question = (
    "I purchased a product 15 days ago. "
    "How many days do I have left "
    "to request a refund?"
)

result = agent_service.execute(question)

print("\nFINAL AGENT RESPONSE:\n")

print(
    json.dumps(
        result,
        indent=4,
        ensure_ascii=False
    )
)
