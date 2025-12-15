import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from typing import List, Union
import numpy as np
import logging

from core.device import get_device, to_numpy
from core.config import CLIP_MODEL_NAME

logger = logging.getLogger(__name__)

class CLIPEmbeddingModel:
    """
    Wrapper around HuggingFace CLIP model for generating image and text embeddings.
    """
    
    def __init__(self):
        self.device = get_device()
        logger.info(f"Loading CLIP model: {CLIP_MODEL_NAME} on {self.device}")
        
        try:
            self.model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(self.device)
            self.processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
            self.model.eval() # Set to evaluation mode
            logger.info("CLIP model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load CLIP model: {e}")
            raise e

    def get_image_embedding(self, images: List[Image.Image]) -> np.ndarray:
        """
        Generates embeddings for a list of PIL Images.
        
        Args:
            images (List[Image.Image]): List of images to embed.
            
        Returns:
            np.ndarray: Array of normalized embeddings.
        """
        if not images:
            return np.array([])

        try:
            inputs = self.processor(images=images, return_tensors="pt", padding=True).to(self.device)
            
            with torch.no_grad():
                image_features = self.model.get_image_features(**inputs)
            
            # Normalize embeddings
            image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
            
            return to_numpy(image_features)
        except Exception as e:
            logger.error(f"Error generating image embeddings: {e}")
            raise e

    def get_text_embedding(self, texts: List[str]) -> np.ndarray:
        """
        Generates embeddings for a list of text strings.
        
        Args:
            texts (List[str]): List of text queries.
            
        Returns:
            np.ndarray: Array of normalized embeddings.
        """
        if not texts:
            return np.array([])

        try:
            inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
            
            with torch.no_grad():
                text_features = self.model.get_text_features(**inputs)
            
            # Normalize embeddings
            text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
            
            return to_numpy(text_features)
        except Exception as e:
            logger.error(f"Error generating text embeddings: {e}")
            raise e
