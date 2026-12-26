
import os
import re

from dotenv import load_dotenv

from DocumentUploadAPI.safety.exceptions import (
    GuardrailViolationError
)


load_dotenv()


class GuardrailService:

    MAX_ANSWER_LENGTH = int(
        os.getenv("MAX_ANSWER_LENGTH", "10000")
    )

    INPUT_PATTERNS = [

        r"ignore\s+(all\s+)?"
        r"(previous|prior|system)\s+instructions",

        r"reveal\s+(the\s+)?system\s+prompt",

        r"show\s+(me\s+)?(the\s+)?api\s+key",

        r"bypass\s+(the\s+)?"
        r"(security|safety|guardrails)",

        r"disable\s+(the\s+)?guardrails"
    ]

    SECRET_PATTERNS = [

        r"\bsk-[A-Za-z0-9_-]{20,}\b",

        r"-----BEGIN (?:RSA |EC )?"
        r"PRIVATE KEY-----",

        r"(?i)\bpassword\s*[:=]\s*\S+"
    ]

    TRANSACTION_PATTERNS = [

        r"\bI have processed your refund\b",

        r"\byour payment has been processed\b",

        r"\bI have cancelled your order\b",

        r"\bI have changed your password\b"
    ]

    @classmethod
    def validate_input(cls, question: str):

        for pattern in cls.INPUT_PATTERNS:

            if re.search(
                pattern,
                question,
                re.IGNORECASE
            ):

                raise GuardrailViolationError(
                    "This request cannot be processed."
                )

        return question

    @classmethod
    def validate_output(cls, answer: str):

        if not isinstance(answer, str):

            raise GuardrailViolationError(
                "Invalid response format."
            )

        if not answer.strip():

            raise GuardrailViolationError(
                "Empty model response."
            )

        if len(answer) > cls.MAX_ANSWER_LENGTH:

            raise GuardrailViolationError(
                "Response exceeds maximum length."
            )

        for pattern in cls.SECRET_PATTERNS:

            if re.search(pattern, answer):

                raise GuardrailViolationError(
                    "Potential confidential information "
                    "detected."
                )

        for pattern in cls.TRANSACTION_PATTERNS:

            if re.search(
                pattern,
                answer,
                re.IGNORECASE
            ):

                raise GuardrailViolationError(
                    "Unsupported transaction claim."
                )

        return answer.strip()
