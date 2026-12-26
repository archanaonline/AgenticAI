
import os
import requests

from threading import Lock
from dotenv import load_dotenv


load_dotenv()


class ModelMonitor:

    def __init__(self):

        self.lock = Lock()

        self.total_requests = 0

        self.successful_requests = 0

        self.failed_requests = 0

        self.verification_failures = 0

        self.total_response_time = 0.0

        self.last_response_time = 0.0

    def record(
        self,
        success: bool,
        response_time: float,
        verification_failed: bool = False
    ):

        with self.lock:

            self.total_requests += 1

            self.total_response_time += response_time

            self.last_response_time = response_time

            if success:

                self.successful_requests += 1

            else:

                self.failed_requests += 1

            if verification_failed:

                self.verification_failures += 1

    def get_metrics(self):

        with self.lock:

            total = self.total_requests

            average_time = (
                self.total_response_time / total
                if total else 0
            )

            success_rate = (
                self.successful_requests / total * 100
                if total else 0
            )

            return {

                "total_requests": total,

                "successful_requests":
                    self.successful_requests,

                "failed_requests":
                    self.failed_requests,

                "verification_failures":
                    self.verification_failures,

                "average_response_time_seconds":
                    round(average_time, 2),

                "last_response_time_seconds":
                    round(self.last_response_time, 2),

                "success_rate_percentage":
                    round(success_rate, 2)
            }

    def check_model_health(self):

        base_url = os.getenv(
            "OLLAMA_BASE_URL",
            "http://localhost:11434"
        ).rstrip("/")

        model = os.getenv(
            "AGENT_MODEL",
            "ollama/llama3.2:3b"
        ).removeprefix("ollama/")

        try:

            response = requests.get(
                f"{base_url}/api/tags",
                timeout=5
            )

            response.raise_for_status()

            models = [
                item.get("name")
                for item in response.json().get(
                    "models", []
                )
            ]

            return {

                "provider": "ollama",

                "server_status": "available",

                "configured_model": model,

                "model_available": model in models
            }

        except Exception:

            return {

                "provider": "ollama",

                "server_status": "unavailable",

                "configured_model": model,

                "model_available": False
            }


model_monitor = ModelMonitor()
