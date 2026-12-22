
import requests

BASE_URL = "http://127.0.0.1:8000"


def check_backend():
    try:
        response = requests.get(
            f"{BASE_URL}/health",
            timeout=5
        )
        return response.status_code == 200

    except requests.RequestException:
        return False


def upload_document(uploaded_file):

    files = {
        "file": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            uploaded_file.type
            or "application/octet-stream"
        )
    }

    response = requests.post(
        f"{BASE_URL}/upload",
        files=files,
        timeout=300
    )

    response.raise_for_status()
    return response.json()


def get_documents():

    response = requests.get(
        f"{BASE_URL}/documents",
        timeout=15
    )

    response.raise_for_status()
    return response.json()
