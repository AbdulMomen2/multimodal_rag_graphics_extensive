import openai
import logging
from typing import List
from .models import Document

logger = logging.getLogger(__name__)

class LLMInterface:
    """Interface for interacting with language models"""
    
    def __init__(self, config):
        self.config = config
        self.client = openai.OpenAI(api_key=config.openai_api_key)
    
    def generate_answer(self, query: str, retrieved_docs: List[Document]) -> str:
        """Generate answer using retrieved context"""
        try:
            # Prepare context
            text_context = []
            image_contexts = []
            
            for doc in retrieved_docs:
                if doc.doc_type.value == 'text':
                    similarity = doc.metadata.get('similarity', 0)
                    text_context.append(
                        f"From {doc.metadata['file']} (Page {doc.metadata['page']}, "
                        f"Relevance: {similarity:.3f}):\n{doc.content}"
                    )
                else:
                    image_contexts.append(doc)
            
            # Create system message
            system_message = """You are a helpful AI assistant that analyzes PDF documents containing both text and images. 
            You have access to relevant text excerpts and information about images that match the user's query.
            
            Guidelines:
            - Provide comprehensive, accurate answers based on the provided context
            - Always cite your sources with document name and page number
            - If referencing specific information, mention the relevance score
            - If you cannot find relevant information, say so clearly
            - Be concise but thorough in your explanations"""
            
            messages = [{"role": "system", "content": system_message}]
            
            # Add main query with context
            if text_context:
                context_text = "\n\n".join(text_context)
                user_message = f"""Query: {query}

Relevant text context:
{context_text}"""
            else:
                user_message = f"Query: {query}\n\nNo relevant text context found."
            
            # Add image context information
            if image_contexts:
                image_info = []
                for doc in image_contexts:
                    similarity = doc.metadata.get('similarity', 0)
                    img_info = (f"Image from {doc.metadata['file']} "
                               f"(Page {doc.metadata['page']}, Relevance: {similarity:.3f})")
                    image_info.append(img_info)
                
                user_message += f"\n\nRelevant images: {'; '.join(image_info)}"
            
            user_message += "\n\nPlease answer the query based on this context."
            messages.append({"role": "user", "content": user_message})
            
            # Generate response
            response = self.client.chat.completions.create(
                model=self.config.openai_model,
                messages=messages,
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            return f"Error generating answer: {str(e)}"
    
    def summarize_document(self, documents: List[Document]) -> str:
        """Generate a summary of documents"""
        if not documents:
            return "No documents to summarize."
        
        # Combine text content
        text_content = []
        image_count = 0
        
        for doc in documents:
            if doc.doc_type.value == 'text':
                text_content.append(doc.content)
            else:
                image_count += 1
        
        combined_text = "\n\n".join(text_content[:5])  # Limit to first 5 chunks
        
        messages = [
            {
                "role": "system",
                "content": "You are a helpful assistant that creates concise document summaries."
            },
            {
                "role": "user", 
                "content": f"Please provide a concise summary of the following document content:\n\n{combined_text}\n\nNote: This document also contains {image_count} images."
            }
        ]
        
        try:
            response = self.client.chat.completions.create(
                model=self.config.openai_model,
                messages=messages,
                max_tokens=300,
                temperature=0.3
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"Error generating summary: {e}")
            return f"Error generating summary: {str(e)}"
