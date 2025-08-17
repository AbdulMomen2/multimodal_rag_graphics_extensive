"""Configuration for high-performance RAG system"""

import os
from dataclasses import dataclass

@dataclass
class RAGConfig:
    # Model settings
    text_embedding_model: str = "sentence-transformers/all-mpnet-base-v2"
    image_embedding_model: str = "openai/clip-vit-base-patch32"  # Corrected identifier
    openai_model: str = "gpt-4o"  # Latest multimodal model
    device: str = "auto"  # "auto", "cuda", "cpu"
    
    # Processing settings
    chunk_size: int = 1500
    chunk_overlap: int = 300
    max_image_size: tuple = (512, 512)
    batch_size: int = 16  # For efficient processing
    
    # Retrieval settings
    default_k: int = 7
    similarity_threshold: float = 0.3
    
    # API settings
    openai_api_key: str = None
    max_tokens: int = 1000
    temperature: float = 0.2
    
    # System settings
    enable_image_processing: bool = True
    index_save_path: str = "rag_index.pkl"
    cache_embeddings: bool = True
    
    def __post_init__(self):
        if self.openai_api_key is None:
            self.openai_api_key = os.getenv("OPENAI_API_KEY")
        if self.device == "auto":
            self.device = "cuda" if os.getenv("USE_GPU") == "1" else "cpu"