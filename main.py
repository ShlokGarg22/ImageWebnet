import sys
import os
import logging
from pathlib import Path
import numpy as np

# Add project root to python path
sys.path.append(str(Path(__file__).parent))

from ingestion.image_loader import ImageLoader
from vision.clip_model import CLIPEmbeddingModel
from vision.ocr import OCRProcessor
from index.vector_index import VectorIndex
from index.text_index import TextIndex

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    logger.info("Starting Phase 2 Verification (Indexing & Search)...")

    # 1. Initialize Components
    logger.info("Initializing components...")
    try:
        clip_model = CLIPEmbeddingModel()
        ocr_processor = OCRProcessor()
        vector_index = VectorIndex()
        text_index = TextIndex()
    except Exception as e:
        logger.error(f"Failed to initialize components: {e}")
        return

    # 2. Scan and Index Images
    scan_path = "." 
    logger.info(f"Scanning directory: {scan_path}")
    
    images_metadata = []
    images_to_process = []
    
    # Collect images
    for metadata in ImageLoader.scan_directory(scan_path):
        images_metadata.append(metadata)
        if len(images_metadata) >= 10: # Limit for testing
            break
    
    if not images_metadata:
        logger.warning("No images found.")
        return

    logger.info(f"Found {len(images_metadata)} images. Processing...")

    # Process batch
    batch_images = []
    batch_paths = []
    
    for meta in images_metadata:
        try:
            img = ImageLoader.load_image(meta["path"])
            
            # OCR
            text = ocr_processor.extract_text(img)
            if text:
                logger.info(f"OCR found text in {meta['filename']}: {text[:30]}...")
                meta["ocr_text"] = text
            
            # Add to Text Index
            text_index.add_image(meta)
            
            batch_images.append(img)
            batch_paths.append(meta["path"])
            
        except Exception as e:
            logger.error(f"Error processing {meta['path']}: {e}")

    # Generate Embeddings & Add to Vector Index
    if batch_images:
        logger.info("Generating embeddings...")
        embeddings = clip_model.get_image_embedding(batch_images)
        
        logger.info("Adding to vector index...")
        vector_index.add_vectors(embeddings, batch_paths)

    # 3. Test Search
    logger.info("\n--- TESTING SEARCH ---")
    
    # Text -> Image Search
    query = "screenshot of code" # Example query
    logger.info(f"Query: '{query}'")
    
    # Get query embedding
    query_emb = clip_model.get_text_embedding([query])
    
    # Search vector index
    results = vector_index.search(query_emb, k=3)
    
    logger.info("Search Results:")
    for path, score in results:
        logger.info(f"  [{score:.4f}] {path}")
        # Fetch metadata to show we can link them
        meta = text_index.get_metadata(path)
        if meta and meta.get("ocr_text"):
             logger.info(f"      OCR: {meta['ocr_text'][:50]}...")

    logger.info("Phase 2 Verification Complete.")

if __name__ == "__main__":
    main()
