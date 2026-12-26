
class ApplicationError(Exception):

    status_code = 500

    def __init__(self, message):

        self.message = message

        super().__init__(message)


class InputValidationError(ApplicationError):

    status_code = 400


class FileValidationError(ApplicationError):

    status_code = 400


class FileSizeError(ApplicationError):

    status_code = 413


class GuardrailViolationError(ApplicationError):

    status_code = 400


class ModelExecutionError(ApplicationError):

    status_code = 503


class VerificationError(ApplicationError):

    status_code = 503
