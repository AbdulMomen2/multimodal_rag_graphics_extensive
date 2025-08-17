"""High-Performance Multimodal RAG System - Streamlit App"""

import streamlit as st
import time
import os
import base64
import logging
import psutil
import sys
from pathlib import Path
from datetime import datetime
from typing import List, Tuple
import numpy as np
from huggingface_hub import login
# Add the src directory to Python path
sys.path.append(str(Path(__file__).parent / "src"))

from multimodal_rag import (
    MultimodalRAGSystem, 
    RAGConfig,
    DocumentType
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page config
st.set_page_config(
    page_title="Multimodal RAG System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
<style>
    .stProgress > div > div > div > div {
        background-color: #4CAF50;
    }
    .stButton > button {
        width: 100%;
        padding: 10px !important;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        transform: scale(1.05);
        box-shadow: 0px 2px 10px rgba(0,0,0,0.2);
    }
    .stExpander {
        border: 1px solid rgba(49, 51, 63, 0.2);
        border-radius: 8px;
        padding: 10px;
        margin-bottom: 15px;
    }
    .file-item {
        padding: 8px;
        border-radius: 5px;
        margin-bottom: 5px;
        background-color: #f0f2f6;
    }
    .metric-card {
        padding: 15px;
        border-radius: 10px;
        background-color: #f8f9fa;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin-bottom: 15px;
    }
    .query-history-item {
        padding: 10px;
        border-radius: 8px;
        margin-bottom: 8px;
        background-color: #e9ecef;
        transition: all 0.2s;
    }
    .query-history-item:hover {
        background-color: #dde4e9;
        transform: translateX(5px);
    }
    .system-alert {
        background-color: #fff3cd;
        padding: 10px;
        border-radius: 5px;
        border-left: 4px solid #ffc107;
        margin-bottom: 15px;
    }
    .tab-content {
        padding: 20px;
        border-radius: 10px;
        background-color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin-top: 15px;
    }
    .result-card {
        border-left: 4px solid #4e73df;
        padding: 15px;
        margin-bottom: 15px;
        border-radius: 4px;
        background-color: #f8f9fc;
    }
    .image-result {
        border-left: 4px solid #1cc88a;
    }
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """Initialize session state variables"""
    defaults = {
        'rag_system': None,
        'api_key': None,
        'processing_stats': [],
        'query_history': [],
        'last_query': '',
        'active_tab': 'query',
        'system_status': {
            'cpu': 0,
            'memory': 0,
            'gpu': False
        },
        'file_store': {},
        'processed_files': set(),
        'enable_images': True,
        'use_gpu': False,
        'batch_size': 16
    }
    
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

def create_rag_system() -> MultimodalRAGSystem:
    """Create and configure RAG system"""
    config = RAGConfig(
        openai_api_key=st.session_state.api_key,
        enable_image_processing=st.session_state.enable_images,
        batch_size=st.session_state.batch_size,
        device="cuda" if st.session_state.use_gpu else "cpu"
    )
    return MultimodalRAGSystem(config)

def get_system_resources():
    """Get current system resources"""
    st.session_state.system_status = {
        'cpu': psutil.cpu_percent(),
        'memory': psutil.virtual_memory().percent,
        'gpu': st.session_state.use_gpu  # Simplified for demo
    }

def display_file_info(file_name: str, stats: dict):
    """Display file information card"""
    with st.expander(f"📄 {file_name}"):
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Pages", stats.get('pages', 0))
            st.metric("Text Chunks", stats.get('text_chunks', 0))
        with col2:
            st.metric("Images", stats.get('images', 0))
            st.metric("Processing Time", f"{stats.get('processing_time', 0):.2f}s")
        
        if st.button(f"❌ Remove {file_name}", key=f"remove_{file_name}"):
            try:
                # Implement file removal logic
                removed_count = st.session_state.rag_system.remove_documents_by_file(file_name)
                st.session_state.processed_files.discard(file_name)
                
                # Update processing stats
                st.session_state.processing_stats = [
                    s for s in st.session_state.processing_stats 
                    if s.file_name != file_name
                ]
                
                st.success(f"Removed {removed_count} documents from {file_name}")
                time.sleep(1)
                st.rerun()
            except Exception as e:
                st.error(f"Error removing file: {e}")

def display_retrieved_documents(documents: List[dict]):
    """Display retrieved documents with expandable sections"""
    if not documents:
        st.warning("No documents retrieved")
        return
    
    for i, doc in enumerate(documents):
        similarity = doc.metadata.get('similarity', 0)
        doc_type = doc.metadata.get('type', 'unknown')
        file_name = doc.metadata.get('file', 'Unknown')
        page_num = doc.metadata.get('page', 'Unknown')
        
        # Determine card class based on document type
        card_class = "result-card image-result" if doc.doc_type == DocumentType.IMAGE else "result-card"
        
        with st.container():
            st.markdown(f"""
            <div class="{card_class}">
                <div style="display:flex; justify-content:space-between; align-items:center">
                    <div>
                        <strong>{i+1}. {doc_type.title()}</strong> from {file_name} (Page {page_num})
                    </div>
                    <div style="background-color:#4e73df; color:white; padding:2px 8px; border-radius:4px">
                        Similarity: {similarity:.3f}
                    </div>
                </div>
            """, unsafe_allow_html=True)
            
            with st.expander("View Content", expanded=False):
                if doc.doc_type == DocumentType.TEXT:
                    st.markdown("**Content:**")
                    st.text_area("", doc.content, height=150, key=f"text_{i}", disabled=True)
                    
                    if 'char_count' in doc.metadata:
                        st.caption(f"Character count: {doc.metadata['char_count']}")
                
                elif doc.doc_type == DocumentType.IMAGE:
                    image_id = doc.metadata.get('image_id')
                    if image_id:
                        try:
                            # Get image from system store
                            image_data = st.session_state.rag_system.image_store.get(image_id)
                            if image_data:
                                image_bytes = base64.b64decode(image_data)
                                st.image(image_bytes, width=400, caption=f"Image ID: {image_id}")
                                
                                if 'dimensions' in doc.metadata:
                                    st.caption(f"Dimensions: {doc.metadata['dimensions']}")
                            else:
                                st.warning("Image data not available in store")
                        except Exception as e:
                            st.error(f"Error loading image: {e}")
                    else:
                        st.warning("Image ID not found in metadata")
            
            st.markdown("</div>", unsafe_allow_html=True)

def display_processing_stats():
    """Display processing statistics in a dashboard"""
    if not st.session_state.processing_stats:
        return
    
    st.subheader("📊 Processing Dashboard")
    
    # Summary cards
    total_files = len(st.session_state.processing_stats)
    total_pages = sum(s.pages for s in st.session_state.processing_stats)
    total_text = sum(s.text_chunks for s in st.session_state.processing_stats)
    total_images = sum(s.images for s in st.session_state.processing_stats)
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Files Processed", total_files)
    col2.metric("Total Pages", total_pages)
    col3.metric("Text Chunks", total_text)
    col4.metric("Images Extracted", total_images)
    
    # File details
    st.subheader("File Details")
    for stats in st.session_state.processing_stats:
        display_file_info(stats.file_name, {
            'pages': stats.pages,
            'text_chunks': stats.text_chunks,
            'images': stats.images,
            'processing_time': stats.processing_time
        })

def display_query_history():
    """Display query history in timeline view"""
    if not st.session_state.query_history:
        return
    
    st.subheader("📚 Query History")
    
    for i, hist in enumerate(reversed(st.session_state.query_history[-10:])):
        timestamp = datetime.fromtimestamp(hist['timestamp']).strftime('%H:%M:%S')
        
        with st.container():
            st.markdown(f"""
            <div class="query-history-item">
                <div><strong>{i+1}. {hist['query']}</strong></div>
                <div style="font-size:0.8em;color:#6c757d">
                    {timestamp} | Results: {hist['results_count']} | Time: {hist['query_time']:.2f}s
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            if st.button("🔁 Rerun", key=f"rerun_{i}", type="secondary"):
                st.session_state.last_query = hist['query']
                st.rerun()

def display_system_status():
    """Display system status metrics"""
    status = st.session_state.system_status
    
    st.subheader("⚙️ System Status")
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("CPU Usage", f"{status['cpu']}%")
    with col2:
        st.metric("Memory Usage", f"{status['memory']}%")
    
    if status['gpu']:
        st.success("GPU acceleration is active")
    else:
        st.info("Running on CPU")
    
    if status['cpu'] > 80 or status['memory'] > 80:
        st.markdown("""
        <div class="system-alert">
            ⚠️ High resource usage! Consider reducing batch size or disabling image processing
        </div>
        """, unsafe_allow_html=True)

def display_help_section():
    """Display help and documentation"""
    st.header("❓ Help & Documentation")
    
    with st.expander("Getting Started"):
        st.markdown("""
        **1. Configure API Key**  
        Enter your OpenAI API key in the sidebar to enable the system.
        
        **2. Upload Documents**  
        Use the document uploader in the sidebar to add PDF files.
        
        **3. Process Documents**  
        Click "Process Documents" to extract text and images.
        
        **4. Ask Questions**  
        Use the query interface to ask questions about your documents.
        """)
    
    with st.expander("Troubleshooting"):
        st.markdown("""
        **Problem: Processing is slow**  
        → Reduce batch size in Performance Settings  
        → Disable image processing  
        → Use smaller PDF files  
        
        **Problem: No results found**  
        → Try different query terms  
        → Increase number of results  
        → Check document processing was successful  
        
        **Problem: System crashes**  
        → Reduce batch size  
        → Disable image processing  
        → Add more system memory  
        """)
    
    with st.expander("Advanced Features"):
        st.markdown("""
        **Image Search**  
        Ask questions about images in your documents:  
        - "Show me charts about sales data"  
        - "What diagrams explain the process?"  
        
        **Document Filtering**  
        Filter results by document type:  
        - Text only  
        - Images only  
        - All content  
        
        **Index Management**  
        Save and load processed indexes for faster access.
        """)

def main():
    initialize_session_state()
    
    # Title and description
    st.title("🧠 Multimodal RAG System")
    st.markdown("""
    **Extract insights from documents using AI-powered text and image understanding.**  
    Upload PDFs, process content, and ask questions about both text and visual content.
    """)
    
    # Sidebar Configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # API Key Section
        api_key = st.text_input(
            "OpenAI API Key",
            type="password",
            value=st.session_state.get('api_key', ''),
            help="Required for text generation and embeddings"
        )
        
        if api_key:
            st.session_state.api_key = api_key
        
        if not api_key:
            st.warning("Please enter your OpenAI API key to continue")
            st.stop()
        
        # Performance Settings
        with st.expander("⚡ Performance Settings", expanded=True):
            # Simplified GPU detection
            try:
                import torch
                has_gpu = torch.cuda.is_available()
            except ImportError:
                has_gpu = False
                
            st.session_state.use_gpu = st.checkbox(
                "Use GPU Acceleration", 
                value=has_gpu,
                disabled=not has_gpu,
                help="GPU acceleration requires compatible hardware and drivers"
            )
            
            st.session_state.enable_images = st.checkbox(
                "Enable Image Processing", 
                value=True,
                help="Extract and process images from documents"
            )
            
            st.session_state.batch_size = st.slider(
                "Processing Batch Size",
                4, 32, 16,
                help="Larger batches are faster but require more memory"
            )
            st.divider()
        st.header("🤗 Hugging Face")
        
        hf_token = st.text_input(
            "Hugging Face Token (optional)",
            type="password",
            help="Required for some models",
            value=st.session_state.get('hf_token', '')
        )
        
        if hf_token:
            st.session_state.hf_token = hf_token
            os.environ["HF_TOKEN"] = hf_token
            try:
                login(token=hf_token)
                st.success("Hugging Face authenticated!")
            except Exception as e:
                st.error(f"Hugging Face login failed: {e}")
    
        # System Status
        get_system_resources()
        display_system_status()
        
        # File Upload Section
        st.divider()
        st.header("📁 Document Management")
        
        uploaded_files = st.file_uploader(
            "Upload PDF Documents",
            type="pdf",
            accept_multiple_files=True,
            help="Upload one or more PDF files to process"
        )
        
        # Process button with progress
        if st.button("🔄 Process Documents", disabled=not uploaded_files):
            with st.spinner("Processing documents..."):
                try:
                    # Prepare files
                    pdf_files = []
                    for file in uploaded_files:
                        content = file.read()
                        pdf_files.append((content, file.name))
                    
                    # Create system if not exists
                    if not st.session_state.rag_system:
                        st.session_state.rag_system = create_rag_system()
                    
                    # Process files
                    start_time = time.time()
                    stats_list = st.session_state.rag_system.process_multiple_pdfs(pdf_files)
                    processing_time = time.time() - start_time
                    
                    # Update state
                    st.session_state.processing_stats = stats_list
                    for stats in stats_list:
                        st.session_state.processed_files.add(stats.file_name)
                    
                    st.success(f"✅ Processed {len(uploaded_files)} files in {processing_time:.2f} seconds")
                    
                except Exception as e:
                    st.error(f"❌ Error processing files: {e}")
                    logger.exception("Processing error")
        
        # Show processed files
        if st.session_state.processed_files:
            st.subheader("Processed Files")
            for file in st.session_state.processed_files:
                st.markdown(f"<div class='file-item'>{file}</div>", unsafe_allow_html=True)
        
        # Index Management
        st.divider()
        st.header("💾 Index Management")
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("💾 Save Index"):
                try:
                    st.session_state.rag_system.save_index()
                    st.success("Index saved successfully!")
                except Exception as e:
                    st.error(f"Error saving index: {e}")
        
        with col2:
            if st.button("📂 Load Index"):
                try:
                    st.session_state.rag_system.load_index()
                    st.success("Index loaded successfully!")
                except Exception as e:
                    st.error(f"Error loading index: {e}")
        
        if st.button("🗑️ Clear All Data", type="secondary"):
            if st.session_state.rag_system:
                st.session_state.rag_system.clear_index()
            st.session_state.processing_stats = []
            st.session_state.query_history = []
            st.session_state.processed_files = set()
            st.success("All data cleared!")
    
    # Main Content Area - Tab Navigation
    tabs = {
        "📝 Query": display_query_tab,
        "📊 Statistics": display_stats_tab,
        "⚙️ Settings": display_settings_tab,
        "❓ Help": display_help_section
    }
    
    selected_tab = st.radio(
        "Navigation",
        list(tabs.keys()),
        horizontal=True,
        label_visibility="collapsed"
    )
    
    # Display selected tab
    st.markdown("<div class='tab-content'>", unsafe_allow_html=True)
    tabs[selected_tab]()
    st.markdown("</div>", unsafe_allow_html=True)

def display_query_tab():
    """Display the query tab content"""
    # Check if system is initialized
    if not st.session_state.rag_system:
        st.info("ℹ️ System not initialized. Please process documents first.")
        return
    
    # Check if documents are available
    system_stats = st.session_state.rag_system.get_stats()
    
    if system_stats.get('total_documents', 0) == 0:
        st.info("ℹ️ Please upload and process PDF files to start querying")
        return
    
    # Query Section
    st.header("🔍 Query Documents")
    
    # Query input with suggestions
    query = st.text_input(
        "Ask a question about your documents:",
        value=st.session_state.get('last_query', ''),
        placeholder="What is the main topic of these documents?",
        key="query_input"
    )
    
    # Query options
    with st.expander("🔧 Query Options", expanded=True):
        col1, col2, col3 = st.columns([1,1,2])
        
        with col1:
            k_results = st.slider("Results Count", 1, 20, 5)
        
        with col2:
            doc_type = st.selectbox(
                "Document Type",
                ["All", "Text", "Images"],
                index=0
            )
        
        with col3:
            generate_answer = st.checkbox("Generate AI Answer", value=True)
    
    # Query suggestions
    st.markdown("**💡 Quick Queries:**")
    suggestion_cols = st.columns(4)
    suggestions = [
        "Summarize key points",
        "Show relevant images",
        "What are the main findings?",
        "List important tables"
    ]
    
    for i, col in enumerate(suggestion_cols):
        if col.button(suggestions[i]):
            st.session_state.last_query = suggestions[i]
            st.rerun()
    
    # Execute query
    if st.button("🔍 Run Query", type="primary") or query:
        with st.spinner("Searching documents..."):
            try:
                start_time = time.time()
                
                # Apply document type filter
                if doc_type == "Text":
                    result = st.session_state.rag_system.query_by_type(
                        query, "text", k=k_results
                    )
                elif doc_type == "Images":
                    result = st.session_state.rag_system.query_by_type(
                        query, "image", k=k_results
                    )
                else:
                    result = st.session_state.rag_system.query(
                        query, k=k_results, generate_answer=generate_answer
                    )
                
                query_time = time.time() - start_time
                
                # Add to history
                st.session_state.query_history.append({
                    'query': query,
                    'timestamp': time.time(),
                    'results_count': len(result.get('retrieved_documents', [])),
                    'query_time': query_time
                })
                
                # Display results
                st.divider()
                
                # Answer section
                if result.get('answer') and generate_answer:
                    st.subheader("🤖 AI Response")
                    st.markdown(result['answer'])
                    st.caption(f"Generated in {query_time:.2f} seconds")
                
                # Performance metrics
                if result.get('retrieved_documents'):
                    st.subheader("🔍 Retrieved Context")
                    
                    col1, col2 = st.columns(2)
                    col1.metric("Results Found", len(result['retrieved_documents']))
                    col2.metric("Query Time", f"{query_time:.2f}s")
                    
                    # Display documents
                    display_retrieved_documents(result['retrieved_documents'])
                else:
                    st.warning("No documents found for your query")
                
            except Exception as e:
                st.error(f"❌ Error processing query: {e}")
                logger.error(f"Query error: {e}")
    
    # Query history
    display_query_history()


def display_stats_tab():
    """Display the statistics tab content"""
    st.header("📈 System Statistics")
    
    # System metrics
    if st.session_state.rag_system:
        try:
            system_stats = st.session_state.rag_system.get_stats()
        except Exception as e:
            st.error(f"Error getting system stats: {e}")
            system_stats = None
        
        if system_stats:
            # Check if stats are available
            if 'total_documents' in system_stats:
                col1, col2, col3 = st.columns(3)
                col1.metric("Total Documents", system_stats.get('total_documents', 0))
                col2.metric("Text Documents", system_stats.get('text_documents', 0))
                col3.metric("Image Documents", system_stats.get('image_documents', 0))
                
                st.divider()
                
                # Processing stats
                display_processing_stats()
            else:
                st.warning("System statistics not available yet")
        else:
            st.info("No system statistics available")
    else:
        st.info("System not initialized. Process documents first.")

def display_settings_tab():
    """Display the settings tab content"""
    st.header("⚙️ System Configuration")
    
    if not st.session_state.rag_system:
        st.info("System not initialized. Process documents first.")
        return
    
    # Current config
    st.subheader("Current Configuration")
    config = st.session_state.rag_system.config
    st.json({
        "Text Model": config.text_embedding_model,
        "Image Model": config.image_embedding_model,
        "AI Model": config.openai_model,
        "Chunk Size": config.chunk_size,
        "Batch Size": config.batch_size,
        "Image Processing": config.enable_image_processing,
        "Device": config.device
    })
    
    # Advanced settings
    st.subheader("Advanced Settings")
    
    with st.form("advanced_config"):
        col1, col2 = st.columns(2)
        
        with col1:
            new_chunk_size = st.slider(
                "Text Chunk Size", 
                500, 3000, config.chunk_size, 100
            )
            
            new_batch_size = st.slider(
                "Processing Batch Size",
                4, 32, config.batch_size
            )
        
        with col2:
            new_image_processing = st.checkbox(
                "Enable Image Processing", 
                value=config.enable_image_processing
            )
            
            # Simplified GPU detection
            try:
                import torch
                has_gpu = torch.cuda.is_available()
            except ImportError:
                has_gpu = False
                
            new_device = st.selectbox(
                "Processing Device",
                ["cpu", "cuda"],
                index=0 if config.device == "cpu" else 1,
                disabled=not has_gpu
            )
        
        if st.form_submit_button("Apply Configuration"):
            # Update configuration
            config.chunk_size = new_chunk_size
            config.batch_size = new_batch_size
            config.enable_image_processing = new_image_processing
            config.device = new_device
            
            # Reinitialize system
            with st.spinner("Updating system..."):
                st.session_state.rag_system = create_rag_system()
            st.success("Configuration updated!")

if __name__ == "__main__":
    main()