
from DocumentUploadAPI.service.llm_service import (
    LLMService
)

llm_service = LLMService()

question = "What is the refund period?"

context = """
Customers can request a refund within
30 days of purchase.
"""

response = llm_service.generate_response(
    question=question,
    context=context
)

print("Provider:", llm_service.provider)
print("Question:", question)
print("Response:", response)
