
import requests

API_URL = "http://127.0.0.1:8000"

try:
    print("Testing FastAPI connectivity...")

    response = requests.get(
        f"{API_URL}/openapi.json",
        timeout=10
    )

    response.raise_for_status()

    print("FastAPI Status:", response.status_code)

    print("\nTesting Knowledge Base...")

    response = requests.get(
        f"{API_URL}/knowledge/count",
        timeout=10
    )

    print("Knowledge Base:", response.text)

    print("\nTesting RAG API...")

    response = requests.post(
        f"{API_URL}/chat",
        json={
            "question": "What is the refund period?",
            "top_k": 3,
            "min_similarity": 0.3
        },
        timeout=600
    )

    print("Status Code:", response.status_code)
    print("Response:", response.text)

except requests.exceptions.ConnectionError as e:
    print("Connection Error:", str(e))

except requests.exceptions.Timeout as e:
    print("Timeout Error:", str(e))

except Exception as e:
    print("Error Type:", type(e).__name__)
    print("Error Details:", str(e))
