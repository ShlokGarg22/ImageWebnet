import os
import hashlib
import logging
from pathlib import Path
from typing import List, Dict, Generator
from datetime import datetime
from PIL import Image

from core.config import SUPPORTED_FORMATS

logger = logging.getLogger(__name__)

class ImageLoader:
    """
    Handles scanning directories for images and extracting basic metadata.
    """

    @staticmethod
    def scan_directory(root_path: str) -> Generator[Dict, None, None]:
        """
        Recursively scans a directory for supported images.

        Args:
            root_path (str): The root directory to start scanning from.

        Yields:
            Dict: A dictionary containing image metadata (path, timestamp, hash).
        """
        root = Path(root_path)
        if not root.exists():
            logger.error(f"Directory not found: {root_path}")
            return

        logger.info(f"Scanning directory: {root_path}")
        
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in SUPPORTED_FORMATS:
                try:
                    metadata = ImageLoader._extract_metadata(path)
                    if metadata:
                        yield metadata
                except Exception as e:
                    logger.warning(f"Failed to process {path}: {e}")

    @staticmethod
    def _extract_metadata(file_path: Path) -> Dict:
        """
        Extracts metadata from a single image file.

        Args:
            file_path (Path): Path to the image file.

        Returns:
            Dict: Metadata dictionary.
        """
        try:
            # Get file stats
            stats = file_path.stat()
            timestamp = datetime.fromtimestamp(stats.st_mtime).isoformat()
            
            # Calculate hash for deduplication (using MD5 for speed, SHA256 is safer but slower)
            # Reading first 8kb is usually enough for quick check, but full read is safer for exact dedup
            file_hash = ImageLoader._compute_file_hash(file_path)

            return {
                "path": str(file_path.absolute()),
                "filename": file_path.name,
                "timestamp": timestamp,
                "hash": file_hash,
                "size_bytes": stats.st_size
            }
        except Exception as e:
            logger.error(f"Error extracting metadata for {file_path}: {e}")
            return None

    @staticmethod
    def _compute_file_hash(file_path: Path, chunk_size: int = 8192) -> str:
        """
        Computes MD5 hash of a file.
        """
        hasher = hashlib.md5()
        with open(file_path, "rb") as f:
            while chunk := f.read(chunk_size):
                hasher.update(chunk)
        return hasher.hexdigest()

    @staticmethod
    def load_image(file_path: str) -> Image.Image:
        """
        Loads an image from disk and converts to RGB.
        """
        try:
            img = Image.open(file_path)
            return img.convert("RGB")
        except Exception as e:
            logger.error(f"Error loading image {file_path}: {e}")
            raise e
