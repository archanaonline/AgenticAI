
import os
import re
import zipfile

from io import BytesIO
from pathlib import Path

from pypdf import PdfReader
from docx import Document
from dotenv import load_dotenv

from DocumentUploadAPI.safety.exceptions import (
    InputValidationError,
    FileValidationError,
    FileSizeError
)


load_dotenv()


class InputValidator:

    ALLOWED_EXTENSIONS = {
        ".pdf",
        ".docx",
        ".txt"
    }

    MAX_FILE_SIZE = int(
        os.getenv("MAX_FILE_SIZE_MB", "10")
    ) * 1024 * 1024

    MAX_QUESTION_LENGTH = int(
        os.getenv("MAX_QUESTION_LENGTH", "2000")
    )

    MAX_DOCUMENT_CHARACTERS = int(
        os.getenv(
            "MAX_DOCUMENT_CHARACTERS",
            "500000"
        )
    )

    @classmethod
    def validate_question(cls, question: str):

        if not isinstance(question, str):

            raise InputValidationError(
                "Question must be text."
            )

        question = question.strip()

        if not question:

            raise InputValidationError(
                "Question cannot be empty."
            )

        if len(question) > cls.MAX_QUESTION_LENGTH:

            raise InputValidationError(
                "Question exceeds maximum length."
            )

        if re.search(
            r"[\x00-\x08\x0b\x0c\x0e-\x1f]",
            question
        ):

            raise InputValidationError(
                "Question contains invalid characters."
            )

        return question

    @classmethod
    def validate_file(
        cls,
        filename: str,
        content: bytes
    ):

        if not filename:

            raise FileValidationError(
                "Filename is required."
            )

        extension = Path(filename).suffix.lower()

        if extension not in cls.ALLOWED_EXTENSIONS:

            raise FileValidationError(
                "Only PDF, DOCX and TXT files "
                "are supported."
            )

        if not content:

            raise FileValidationError(
                "Uploaded file is empty."
            )

        if len(content) > cls.MAX_FILE_SIZE:

            raise FileSizeError(
                "File exceeds maximum allowed size."
            )

        return extension

    @classmethod
    def validate_extracted_text(cls, text: str):

        if not text or not text.strip():

            raise FileValidationError(
                "No readable text found in document."
            )

        if len(text) > cls.MAX_DOCUMENT_CHARACTERS:

            raise FileValidationError(
                "Document contains too much text."
            )

        return text.strip()

    @classmethod
    def extract_and_validate(
        cls,
        filename: str,
        content: bytes
    ):

        extension = cls.validate_file(
            filename,
            content
        )

        try:

            if extension == ".pdf":

                if not content.startswith(b"%PDF-"):

                    raise FileValidationError(
                        "Invalid PDF file."
                    )

                reader = PdfReader(BytesIO(content))

                if reader.is_encrypted:

                    raise FileValidationError(
                        "Encrypted PDFs are not supported."
                    )

                if len(reader.pages) > 200:

                    raise FileValidationError(
                        "PDF exceeds page limit."
                    )

                parts = []
                total = 0

                for page in reader.pages:

                    part = page.extract_text() or ""

                    total += len(part)

                    if total > cls.MAX_DOCUMENT_CHARACTERS:

                        raise FileValidationError(
                            "PDF text exceeds limit."
                        )

                    parts.append(part)

                text = "\n".join(parts)

            elif extension == ".docx":

                with zipfile.ZipFile(
                    BytesIO(content)
                ) as archive:

                    entries = archive.infolist()

                    expanded_size = sum(
                        item.file_size
                        for item in entries
                    )

                    if (
                        len(entries) > 2000
                        or expanded_size > 50 * 1024 * 1024
                    ):

                        raise FileValidationError(
                            "DOCX archive exceeds limits."
                        )

                    if (
                        "word/document.xml"
                        not in archive.namelist()
                    ):

                        raise FileValidationError(
                            "Invalid Word document."
                        )

                document = Document(BytesIO(content))

                parts = [
                    paragraph.text
                    for paragraph in document.paragraphs
                ]

                for table in document.tables:

                    for row in table.rows:

                        parts.extend(
                            cell.text for cell in row.cells
                        )

                text = "\n".join(parts)

            else:

                text = content.decode("utf-8-sig")

                if "\x00" in text:

                    raise FileValidationError(
                        "Invalid text file content."
                    )

            return cls.validate_extracted_text(text)

        except FileValidationError:

            raise

        except Exception as exc:

            raise FileValidationError(
                "Document is corrupted or unreadable."
            ) from exc
