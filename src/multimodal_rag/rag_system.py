import pickle
import logging
import io  # Add this import
from typing import List, Optional, Callable
from .config import RAGConfig
from .models import Document, ProcessingStats, RetrievalResult
from .embeddings import EmbeddingGenerator
from .pdf_processor import PDFProcessor
from .retriever import DocumentRetriever
from .llm_interface import LLMInterface

logger = logging.getLogger(__name__)

class MultimodalRAGSystem:
    """Main class orchestrating the multimodal RAG system"""
    
    def __init__(self, config: RAGConfig = None):
        self.config = config or RAGConfig()
        
        # Initialize components
        self.embedding_generator = EmbeddingGenerator(self.config)
        self.pdf_processor = PDFProcessor(self.config, self.embedding_generator)
        self.retriever = DocumentRetriever(self.config, self.embedding_generator)
        self.llm_interface = LLMInterface(self.config)
        
        # Storage
        self.image_store: dict = {}
        
        logger.info("MultimodalRAGSystem initialized successfully")
    
    def process_pdf(self, pdf_content: bytes, file_name: str) -> ProcessingStats:
        """Process a PDF from bytes content"""
        # Create a file-like object from bytes
        pdf_file = io.BytesIO(pdf_content)  # Now uses the imported io
        documents, image_store, stats = self.pdf_processor.process_pdf(pdf_file, file_name)
        
        # Add to retriever
        self.retriever.add_documents(documents)
        
        # Update image store
        self.image_store.update(image_store)
        
        return stats
    
    def process_multiple_pdfs(self, pdf_files: List[tuple], 
                            progress_callback: Optional[Callable] = None) -> List[ProcessingStats]:
        """Process multiple PDFs with resource monitoring"""
        all_stats = []
        total_files = len(pdf_files)
        
        for i, (pdf_content, file_name) in enumerate(pdf_files):
            logger.info(f"Processing {file_name} ({i+1}/{total_files})")
            
            try:
                stats = self.process_pdf(pdf_content, file_name)
                all_stats.append(stats)
                
                if progress_callback:
                    progress_callback(i + 1, total_files, file_name, stats)
            
            except Exception as e:
                logger.error(f"Processing failed: {e}")
                stats = ProcessingStats(file_name=file_name, errors=1)
                all_stats.append(stats)
        
        return all_stats
    def get_stats(self) -> dict:
        """Get system statistics"""
        if not hasattr(self.retriever, 'get_stats'):
            return {
                'status': 'Retriever not initialized',
                'total_documents': 0
            }
        
        retriever_stats = self.retriever.get_stats()
        
        stats = {
            **retriever_stats,
            'images_stored': len(self.image_store),
            'config': {
                'chunk_size': self.config.chunk_size,
                'chunk_overlap': self.config.chunk_overlap,
                'model': self.config.openai_model,
                'clip_model': self.config.image_embedding_model
            }
        }
        
        return stats
    
    
    def query(self, query: str, k: int = None, generate_answer: bool = True) -> dict:
        """Optimized query processing"""
        k = k or self.config.default_k
        retrieval_result = self.retriever.retrieve(query, k)
        
        result = {
            'query': query,
            'retrieved_documents': retrieval_result.documents,
            'retrieval_time': retrieval_result.retrieval_time,
            'answer': None
        }
        
        if generate_answer and retrieval_result.documents:
            answer = self.llm_interface.generate_answer(query, retrieval_result.documents)
            result['answer'] = answer
        
        return result
    
    
    # ... other methods (save_index, load_index, etc.) ...