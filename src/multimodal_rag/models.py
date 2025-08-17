"""Data models for the multimodal RAG system."""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional
import numpy as np
from enum import Enum

class DocumentType(Enum):
    TEXT = "text"
    IMAGE = "image"

@dataclass
class Document:
    """Represents a document chunk with metadata and embedding"""
    content: str
    metadata: Dict[str, Any]
    embedding: Optional[np.ndarray] = None
    doc_type: DocumentType = DocumentType.TEXT
    
    def __post_init__(self):
        # Auto-detect document type if not specified
        if self.doc_type == DocumentType.TEXT and self.content.startswith("[Image:"):
            self.doc_type = DocumentType.IMAGE

@dataclass
class ProcessingStats:
    """Statistics from PDF processing"""
    file_name: str
    pages: int = 0
    text_chunks: int = 0
    images: int = 0
    errors: int = 0
    processing_time: float = 0.0

@dataclass
class RetrievalResult:
    """Result from document retrieval"""
    documents: list[Document]
    query: str
    similarities: list[float]
    retrieval_time: float = 0.0
