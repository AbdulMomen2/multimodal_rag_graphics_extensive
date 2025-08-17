"""Script to pre-download required models"""
from sentence_transformers import SentenceTransformer
from transformers import CLIPProcessor, CLIPModel
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def download_models():
    """Download all required models"""
    logger.info("Downloading text model: all-mpnet-base-v2")
    try:
        text_model = SentenceTransformer('all-mpnet-base-v2')
        logger.info("Text model downloaded successfully")
    except Exception as e:
        logger.error(f"Text model download failed: {e}")
    
    logger.info("Downloading image model: openai/clip-vit-base-patch32")
    try:
        clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        logger.info("Image model downloaded successfully")
    except Exception as e:
        logger.error(f"Image model download failed: {e}")

if __name__ == "__main__":
    download_models()