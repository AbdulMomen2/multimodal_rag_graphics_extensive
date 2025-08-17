"""High-performance retrieval with FAISS"""

import numpy as np
import time
import logging
import faiss
from typing import List
from .models import Document, RetrievalResult

logger = logging.getLogger(__name__)

class DocumentRetriever:
    """FAISS-based document retriever for efficient search"""
    
    def __init__(self, config, embedding_generator):
        self.config = config
        self.embedding_generator = embedding_generator
        self.documents: List[Document] = []
        self.index = None
        self.dimension = None
    
    def add_documents(self, documents: List[Document]):
        """Add documents with batch processing"""
        self.documents.extend(documents)
        self._build_index()
    
    def _build_index(self):
        """Build FAISS index for efficient search"""
        if not self.documents:
            return
        
        embeddings = []
        valid_docs = []
        
        for doc in self.documents:
            if doc.embedding is not None:
                embeddings.append(doc.embedding)
                valid_docs.append(doc)
        
        if not embeddings:
            return
        
        self.documents = valid_docs
        embeddings = np.array(embeddings).astype('float32')
        self.dimension = embeddings.shape[1]
        
        # Create FAISS index
        self.index = faiss.IndexFlatL2(self.dimension)
        self.index.add(embeddings)
        logger.info(f"Built FAISS index with {len(embeddings)} documents")


    def get_stats(self) -> dict:
        """Get retriever statistics"""
        if not hasattr(self, 'documents') or not self.documents:
            return {
                'total_documents': 0,
                'text_documents': 0,
                'image_documents': 0,
                'files': 0
            }
        
        text_count = sum(1 for doc in self.documents if doc.doc_type == DocumentType.TEXT)
        image_count = sum(1 for doc in self.documents if doc.doc_type == DocumentType.IMAGE)
        files = len(set(doc.metadata.get('file', 'Unknown') for doc in self.documents))
        
        return {
            'total_documents': len(self.documents),
            'text_documents': text_count,
            'image_documents': image_count,
            'files': files
        }    
    
    def retrieve(self, query: str, k: int = None) -> RetrievalResult:
        """Efficient similarity search with FAISS"""
        start_time = time.time()
        k = k or self.config.default_k
        
        if not self.documents or self.index is None:
            return RetrievalResult(documents=[], query=query, similarities=[], retrieval_time=0)
        
        # Generate query embedding
        query_embedding = self.embedding_generator.embed_text(query)
        query_embedding = np.array([query_embedding]).astype('float32')
        
        # FAISS search
        distances, indices = self.index.search(query_embedding, k)
        
        # Convert to similarity scores (1/distance)
        similarities = 1 / (1 + distances[0])
        
        # Retrieve documents
        retrieved_docs = []
        for idx, sim in zip(indices[0], similarities):
            if idx < 0:  # Invalid index
                continue
            doc = self.documents[idx]
            # Add similarity to metadata
            doc.metadata['similarity'] = float(sim)
            retrieved_docs.append(doc)
        
        return RetrievalResult(
            documents=retrieved_docs,
            query=query,
            similarities=similarities.tolist(),
            retrieval_time=time.time() - start_time
        )
    
    def get_stats(self) -> dict:
        return {
            'total_documents': len(self.documents),
            'text_documents': sum(1 for d in self.documents if d.doc_type == DocumentType.TEXT),
            'image_documents': sum(1 for d in self.documents if d.doc_type == DocumentType.IMAGE),
            'has_index': self.index is not None
        }