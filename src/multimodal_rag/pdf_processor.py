import fitz  # PyMuPDF
import time
import logging
import io
import base64
from PIL import Image
from typing import List, Tuple, BinaryIO
from .models import Document, ProcessingStats, DocumentType

logger = logging.getLogger(__name__)

class PDFProcessor:
    """Handles PDF processing with modern image extraction"""
    
    def __init__(self, config, embedding_generator):
        self.config = config
        self.embedding_generator = embedding_generator
    
    def chunk_text(self, text: str) -> List[str]:
        """Robust text chunking with empty sequence handling"""
        if not text or not text.strip():
            return []
            
        if len(text) <= self.config.chunk_size:
            return [text]
        
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + self.config.chunk_size, len(text))
            chunk = text[start:end]
            
            # Try to break at sentence boundary
            if end < len(text):
                # Find potential break points
                break_points = [
                    chunk.rfind('.'),
                    chunk.rfind('\n'),
                    chunk.rfind(' '),
                    chunk.rfind(';'),
                    chunk.rfind(',')
                ]
                
                # Filter valid break points
                valid_breaks = [bp for bp in break_points if bp > start + self.config.chunk_size//2]
                
                if valid_breaks:
                    break_point = max(valid_breaks)
                    end = break_point + 1
                    chunk = text[start:end]
            
            chunks.append(chunk.strip())
            start = end - self.config.chunk_overlap
            if start >= len(text):
                break
        
        return [chunk for chunk in chunks if chunk.strip()]
    
    def process_pdf(self, pdf_file: BinaryIO, file_name: str) -> Tuple[List[Document], dict, ProcessingStats]:
        """Process a single PDF file with modern image extraction"""
        start_time = time.time()
        documents = []
        image_store = {}
        stats = ProcessingStats(file_name=file_name)
        
        try:
            # Create a copy of the file stream
            pdf_content = pdf_file.read()
            pdf_stream = io.BytesIO(pdf_content)
            
            # Open the PDF
            with fitz.open(stream=pdf_stream, filetype="pdf") as doc:
                stats.pages = len(doc)
                
                # Process each page
                for page_num in range(len(doc)):
                    page = doc.load_page(page_num)
                    
                    # Extract text
                    text = page.get_text("text", sort=True)
                    if text and text.strip():
                        chunks = self.chunk_text(text.strip())
                        for chunk_idx, chunk in enumerate(chunks):
                            try:
                                embedding = self.embedding_generator.embed_text(chunk)
                                document = Document(
                                    content=chunk,
                                    metadata={
                                        'type': 'text',
                                        'file': file_name,
                                        'page': page_num,
                                        'chunk': chunk_idx,
                                        'char_count': len(chunk)
                                    },
                                    embedding=embedding,
                                    doc_type=DocumentType.TEXT
                                )
                                documents.append(document)
                                stats.text_chunks += 1
                            except Exception as e:
                                logger.error(f"Error processing text chunk: {e}")
                                stats.errors += 1
                    
                    # Extract images if enabled
                    if self.config.enable_image_processing:
                        try:
                            img_list = page.get_images(full=True)
                            if img_list:
                                logger.info(f"Found {len(img_list)} images on page {page_num}")
                                for img_idx, img_info in enumerate(img_list):
                                    try:
                                        xref = img_info[0]
                                        base_image = doc.extract_image(xref)
                                        
                                        if base_image:
                                            # Get image data
                                            image_bytes = base_image["image"]
                                            
                                            # Create PIL image
                                            pil_img = Image.open(io.BytesIO(image_bytes))
                                            if pil_img.mode != 'RGB':
                                                pil_img = pil_img.convert('RGB')
                                            
                                            # Create unique image ID
                                            image_id = f"{file_name}_page{page_num}_img{img_idx}"
                                            
                                            # Convert to base64 for storage
                                            buffered = io.BytesIO()
                                            pil_img.save(buffered, format=self.config.image_format)
                                            img_base64 = base64.b64encode(buffered.getvalue()).decode()
                                            image_store[image_id] = img_base64
                                            
                                            # Generate embedding
                                            embedding = self.embedding_generator.embed_image(pil_img)
                                            
                                            # Create document
                                            document = Document(
                                                content=f"[Image: {image_id}]",
                                                metadata={
                                                    'type': 'image',
                                                    'file': file_name,
                                                    'page': page_num,
                                                    'image_id': image_id,
                                                    'dimensions': pil_img.size,
                                                    'format': self.config.image_format
                                                },
                                                embedding=embedding,
                                                doc_type=DocumentType.IMAGE
                                            )
                                            documents.append(document)
                                            stats.images += 1
                                    except Exception as e:
                                        logger.error(f"Error processing image: {e}")
                                        stats.errors += 1
                        except Exception as e:
                            logger.error(f"Error processing images: {e}")
                            stats.errors += 1
            
            stats.processing_time = time.time() - start_time
            logger.info(f"Processed {file_name}: {stats.text_chunks} text chunks, {stats.images} images")
            
        except Exception as e:
            logger.error(f"Error processing PDF: {e}")
            stats.errors += 1
            raise
        
        return documents, image_store, stats