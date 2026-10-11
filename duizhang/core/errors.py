"""Custom exception hierarchy for DuiZhang."""


class DuiZhangError(Exception):
    """Base exception for all DuiZhang errors."""
    pass


class ConfigurationError(DuiZhangError):
    """Raised when configuration is invalid or missing."""
    pass


class ValidationError(DuiZhangError):
    """Raised when input validation fails."""
    pass


class APIError(DuiZhangError):
    """Raised when an API call fails."""
    def __init__(self, message: str, status_code: int = None):
        super().__init__(message)
        self.status_code = status_code


class DatabaseError(DuiZhangError):
    """Raised when a database operation fails."""
    pass


class FileError(DuiZhangError):
    """Raised when a file operation fails."""
    def __init__(self, message: str, path: str = None):
        super().__init__(message)
        self.path = path


class TimeoutError(DuiZhangError):
    """Raised when an operation times out."""
    pass


class ModelError(DuiZhangError):
    """Raised when a model-related operation fails."""
    def __init__(self, message: str, model_name: str = None):
        super().__init__(message)
        self.model_name = model_name


class DataLoadError(DuiZhangError):
    """Raised when couplet data cannot be loaded."""
    pass


class PDFExtractionError(DuiZhangError):
    """Raised when PDF text extraction fails."""
    def __init__(self, message: str, pdf_path: str = None):
        super().__init__(message)
        self.pdf_path = pdf_path


class KnowledgeBaseError(DuiZhangError):
    """Raised when knowledge base operations fail."""
    pass


class EvaluationError(DuiZhangError):
    """Raised when couplet evaluation fails."""
    pass
