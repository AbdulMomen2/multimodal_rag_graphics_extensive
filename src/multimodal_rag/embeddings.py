"""High-performance embedding generation"""

import torch
import numpy as np
import logging
from sentence_transformers import SentenceTransformer
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
from typing import List, Union

logger = logging.getLogger(__name__)
from huggingface_hub import login, HfFolder
import os
import logging
import torch
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
from typing import List, Union
from huggingface_hub import login, HfFolder

logger = logging.getLogger(__name__)

import os
import logging
import torch
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
from typing import List, Union
from huggingface_hub import login, HfFolder, try_to_load_from_cache

logger = logging.getLogger(__name__)

class EmbeddingGenerator:
    """Robust embedding generation with offline support"""
    
    def __init__(self, config):
        self.config = config
        self.device = self._get_device()
        self.text_model = None
        self.image_model = None
        self.image_processor = None
        self.image_enabled = config.enable_image_processing
        
        # Handle Hugging Face authentication
        self._authenticate_hf()
        self._load_models()
    
    def _get_device(self) -> torch.device:
        """Determine optimal device"""
        if self.config.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.config.device)
    
    def _authenticate_hf(self):
        """Authenticate with Hugging Face Hub"""
        hf_token = os.getenv("HF_TOKEN")
        if hf_token:
            try:
                login(token=hf_token)
                logger.info("Authenticated with Hugging Face Hub")
            except Exception as e:
                logger.error(f"Hugging Face authentication failed: {e}")
        else:
            logger.info("No HF_TOKEN found, using anonymous access")
    
    def _load_models(self):
        """Robust model loading with multiple fallbacks"""
        logger.info(f"Loading models on {self.device}")
        
        # ===== Text Model =====
        try:
            self.text_model = SentenceTransformer(
                self.config.text_embedding_model,
                device=self.device
            )
            logger.info(f"Loaded text model: {self.config.text_embedding_model}")
        except Exception as e:
            logger.error(f"Failed to load text model: {e}")
            # Fallback to lightweight model
            try:
                self.text_model = SentenceTransformer(
                    'all-MiniLM-L6-v2',  # Lightweight fallback
                    device=self.device
                )
                logger.warning("Using fallback text model: all-MiniLM-L6-v2")
            except Exception as fallback_e:
                logger.error(f"Fallback text model failed: {fallback_e}")
                raise RuntimeError("Critical error: Could not load any text model")
        
        # ===== Image Model =====
        if self.config.enable_image_processing:
            # Try to load from cache first
            if self._try_load_cached_image_model():
                logger.info("Loaded image model from cache")
                return
                
            # Try authenticated download
            if self._try_download_image_model():
                return
                
            # Final fallback: disable image processing
            logger.error("All image model loading attempts failed. Disabling image processing.")
            self.image_enabled = False
            self.config.enable_image_processing = False
    
    def _try_load_cached_image_model(self) -> bool:
        """Try loading image model from local cache"""
        try:
            # Check if model exists in cache
            if try_to_load_from_cache(self.config.image_embedding_model, "config.json"):
                self.image_model = CLIPModel.from_pretrained(
                    self.config.image_embedding_model,
                    local_files_only=True
                ).to(self.device)
                self.image_processor = CLIPProcessor.from_pretrained(
                    self.config.image_embedding_model,
                    local_files_only=True
                )
                return True
        except Exception as e:
            logger.warning(f"Could not load from cache: {e}")
        return False
    
    def _try_download_image_model(self) -> bool:
        """Try downloading image model with authentication"""
        try:
            self.image_model = CLIPModel.from_pretrained(
                self.config.image_embedding_model,
                local_files_only=False  # Allow download
            ).to(self.device)
            self.image_processor = CLIPProcessor.from_pretrained(
                self.config.image_embedding_model,
                local_files_only=False
            )
            logger.info(f"Downloaded image model: {self.config.image_embedding_model}")
            return True
        except Exception as e:
            logger.warning(f"Model download failed: {e}")
            return False
    
    # ... rest of the class methods ...
    
    def embed_text(self, text: str) -> np.ndarray:
        """Embed single text efficiently"""
        return self.text_model.encode([text], convert_to_numpy=True)[0]
    
    def embed_batch_text(self, texts: List[str]) -> np.ndarray:
        """Batch processing for text"""
        return self.text_model.encode(
            texts, 
            batch_size=self.config.batch_size,
            convert_to_numpy=True
        )
    
    def embed_image(self, image: Union[Image.Image, str]) -> np.ndarray:
        """Efficient image embedding with resizing"""
        if not self.config.enable_image_processing:
            return np.zeros(512)  # Return dummy embedding
        
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        
        # Resize large images
        if max(image.size) > max(self.config.max_image_size):
            image.thumbnail(self.config.max_image_size, Image.LANCZOS)
        
        inputs = self.image_processor(
            images=image, 
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            embeddings = self.image_model.get_image_features(**inputs)
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
            return embeddings.squeeze().cpu().numpy()
    
    def embed_batch_images(self, images: List[Union[Image.Image, str]]) -> np.ndarray:
        """Batch processing for images"""
        if not self.config.enable_image_processing:
            return np.zeros((len(images), 512))
        
        processed_images = []
        for img in images:
            if isinstance(img, str):
                img = Image.open(img).convert("RGB")
            if max(img.size) > max(self.config.max_image_size):
                img.thumbnail(self.config.max_image_size, Image.LANCZOS)
            processed_images.append(img)
        
        inputs = self.image_processor(
            images=processed_images, 
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            embeddings = self.image_model.get_image_features(**inputs)
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
            return embeddings.cpu().numpy()