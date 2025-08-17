# Multimodal RAG System

A comprehensive, modular system for processing PDF documents and answering questions about both text and image content using CLIP embeddings and GPT models.

## Features

- 🔍 **Multimodal Processing**: Handle both text and images from PDFs
- 🧠 **CLIP Embeddings**: Unified embedding space for text and images
- 🤖 **GPT Integration**: Generate comprehensive answers using retrieved context
- 📊 **Streamlit Frontend**: User-friendly web interface
- 🔧 **Modular Design**: Easily integrate components into other projects
- 💾 **Persistent Storage**: Save and load processed indexes
- ⚡ **GPU Support**: Accelerated processing when CUDA is available

## Project Structure

```
multimodal-rag/
├── src/
│   └── multimodal_rag/
│       ├── __init__.py
│       ├── config.py          # Configuration settings
│       ├── models.py          # Data models and types
│       ├── embeddings.py      # CLIP embedding generation
│       ├── pdf_processor.py   # PDF processing logic
│       ├── retriever.py       # Document retrieval
│       ├── llm_interface.py   # OpenAI GPT interface
│       └── rag_system.py      # Main orchestrator
├── app.py                     # Streamlit application
├── example_usage.py           # Usage examples
├── requirements.txt           # Dependencies
├── setup.py                  # Package installation
└── README.md                 # This file
```

## Installation

### Option 1: Direct Installation
```bash
git clone https://github.com/yourusername/multimodal-rag
cd multimodal-rag
pip install -r requirements.txt
```

### Option 2: Package Installation
```bash
pip install -e .
```

## Quick Start

### 1. Using the Streamlit App
```bash
streamlit run app.py
```

### 2. Using the Library
```python
from multimodal_rag import MultimodalRAGSystem, RAGConfig

# Configure
config = RAGConfig(openai_api_key="your-key")
rag_system = MultimodalRAGSystem(config)

# Process PDFs
with open("document.pdf", "rb") as f:
    stats = rag_system.process_pdf(f, "document.pdf")

# Query
result = rag_system.query("What are the main findings?")
print(result['answer'])
```

## Configuration

The system is highly configurable through the `RAGConfig` class:

```python
config = RAGConfig(
    # Model settings
    openai_api_key="your-key",
    openai_model="gpt-4",
    clip_model_name="openai/clip-vit-base-patch32",
    
    # Processing settings
    chunk_size=1000,
    chunk_overlap=200,
    max_tokens=1000,
    temperature=0.1,
    
    # Retrieval settings
    default_k=5,
    similarity_threshold=0.0
)
```

## API Reference

### MultimodalRAGSystem

Main class for orchestrating the RAG pipeline.

#### Methods

- `process_pdf(pdf_file, file_name)`: Process a single PDF
- `process_multiple_pdfs(pdf_files, progress_callback)`: Process multiple PDFs
- `query(query, k, generate_answer)`: Query the system
- `query_by_type(query, doc_type, k)`: Query specific document types
- `save_index(filepath)`: Save processed index
- `load_index(filepath)`: Load processed index
- `get_stats()`: Get system statistics

### Individual Components

All components can be used independently:

```python
from multimodal_rag import EmbeddingGenerator, PDFProcessor, DocumentRetriever

# Use individual components
config = RAGConfig()
embedder = EmbeddingGenerator(config)
processor = PDFProcessor(config, embedder)
retriever = DocumentRetriever(config, embedder)
```

## Usage Examples

### Basic Usage

```python
import os
from multimodal_rag import MultimodalRAGSystem, RAGConfig

# Initialize
config = RAGConfig(openai_api_key=os.getenv("OPENAI_API_KEY"))
rag_system = MultimodalRAGSystem(config)

# Process documents
with open("research_paper.pdf", "rb") as f:
    stats = rag_system.process_pdf(f, "research_paper.pdf")

# Query
result = rag_system.query("What methodology was used?")
print(result['answer'])
```

### Advanced Usage

```python
# Custom configuration
config = RAGConfig(
    openai_api_key="your-key",
    chunk_size=1200,
    openai_model="gpt-4",
    temperature=0.2,
    default_k=10
)

rag_system = MultimodalRAGSystem(config)

# Process multiple files with progress tracking
def progress_callback(current, total, filename, stats):
    print(f"Processing {filename} ({current}/{total})")

pdf_files = [
    (open("doc1.pdf", "rb"), "doc1.pdf"),
    (open("doc2.pdf", "rb"), "doc2.pdf")
]

stats_list = rag_system.process_multiple_pdfs(pdf_files, progress_callback)

# Query with filtering
text_result = rag_system.query_by_type("Explain the findings", "text")
image_result = rag_system.query_by_type("Show charts", "image")

# Access retrieved images
for doc in image_result['retrieved_documents']:
    if doc.doc_type.value == 'image':
        image_data = rag_system.get_image_data(doc.metadata['image_id'])
        # Process image_data (base64 encoded)
```

### Integration Example

```python
# Use in your own application
class MyDocumentAnalyzer:
    def __init__(self, openai_key):
        config = RAGConfig(openai_api_key=openai_key)
        self.rag_system = MultimodalRAGSystem(config)
    
    def analyze_document(self, pdf_path):
        with open(pdf_path, "rb") as f:
            stats = self.rag_system.process_pdf(f, pdf_path)
        
        # Generate summary
        summary = self.rag_system.summarize_collection()
        
        # Extract key insights
        insights = self.rag_system.query("What are the key insights?")
        
        return {
            'summary': summary,
            'insights': insights['answer'],
            'stats': stats
        }
```

## Features in Detail

### Text Processing
- Intelligent chunking with overlap
- Sentence-boundary aware splitting
- Character count tracking
- Multi-language support via CLIP

### Image Processing
- Automatic image extraction from PDFs
- CLIP-based image embeddings
- Base64 encoding for storage
- Dimension and format metadata

### Retrieval
- Cosine similarity search
- Configurable similarity thresholds
- Type-based filtering
- File-based filtering
- Performance metrics

### Answer Generation
- Context-aware GPT responses
- Source attribution
- Relevance scoring
- Temperature control
- Token limit management

## Performance Considerations

### Memory Usage
- CLIP model: ~600MB GPU/RAM
- Embeddings: ~2KB per document
- Images: Stored as compressed base64

### Processing Speed
- Text processing: ~1000 chunks/second
- Image processing: ~10 images/second
- GPU acceleration available for embeddings

### Optimization Tips
- Use GPU when available (`device="cuda"`)
- Adjust chunk size based on content type
- Set appropriate similarity thresholds
- Cache embeddings for repeated use

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   ```python
   config = RAGConfig(device="cpu")  # Force CPU usage
   ```

2. **Large PDF Processing**
   ```python
   config = RAGConfig(
       chunk_size=500,  # Smaller chunks
       max_image_size=(512, 512)  # Smaller images
   )
   ```

3. **API Rate Limits**
   ```python
   config = RAGConfig(
       temperature=0.1,  # More deterministic
       max_tokens=500    # Shorter responses
   )
   ```

### Error Handling

The system includes comprehensive error handling:

```python
try:
    result = rag_system.query("My question")
except Exception as e:
    print(f"Query failed: {e}")
    # Handle error appropriately
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## License

MIT License - see LICENSE file for details.

## Changelog

### v1.0.0
- Initial release
- Basic multimodal RAG functionality
- Streamlit interface
- Modular architecture

## Support

- GitHub Issues: For bug reports and feature requests
- Documentation: Check the docstrings and examples
- Community: Join our discussions

---

*Built with ❤️ for the AI community*
'''

# Create project structure script
CREATE_PROJECT_SCRIPT = '''#!/bin/bash
# create_project.sh - Script to create the project structure

echo "Creating Multimodal RAG System project structure..."

# Create directories
mkdir -p multimodal-rag/src/multimodal_rag
mkdir -p multimodal-rag/tests
mkdir -p multimodal-rag/docs
mkdir -p multimodal-rag/examples

# Create __init__.py files
touch multimodal-rag/src/__init__.py
touch multimodal-rag/src/multimodal_rag/__init__.py
touch multimodal-rag/tests/__init__.py

echo "Project structure created successfully!"
echo ""
echo "Next steps:"
echo "1. Copy the module files into src/multimodal_rag/"
echo "2. Copy app.py to the root directory"
echo "3. Create requirements.txt and setup.py"
echo "4. Install dependencies: pip install -r requirements.txt"
echo "5. Run the app: streamlit run app.py"
'''

# Docker support
DOCKERFILE_CONTENT = '''# Dockerfile
FROM python:3.9-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Install the package
RUN pip install -e .

# Expose Streamlit port
EXPOSE 8501

# Health check
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health

# Run the application
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
'''

DOCKER_COMPOSE_CONTENT = '''# docker-compose.yml
version: '3.8'

services:
  multimodal-rag:
    build: .
    ports:
      - "8501:8501"
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
    volumes:
      - ./documents:/app/documents:ro
      - ./indexes:/app/indexes
    restart: unless-stopped

  # Optional: Add Redis for caching
  redis:
    image: redis:alpine
    ports:
      - "6379:6379"
    volumes:
      - redis_data:/data
    restart: unless-stopped

volumes:
  redis_data:
'''