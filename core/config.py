import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).parent.parent
STORAGE_DIR = BASE_DIR / "storage"
EMBEDDINGS_DIR = STORAGE_DIR / "embeddings"
METADATA_DB_PATH = STORAGE_DIR / "metadata.db"

# Ensure storage directories exist
STORAGE_DIR.mkdir(exist_ok=True)
EMBEDDINGS_DIR.mkdir(exist_ok=True)

# Image Settings
SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
IMAGE_SIZE = 224  # Standard for CLIP

# Model Settings
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
# Alternative smaller model: "openai/clip-vit-base-patch16" or "M-CLIP/M-BERT-DistilBERT-40" for multilingual

# Search Settings
DEFAULT_SIMILARITY_THRESHOLD = 0.6
MAX_SEARCH_RESULTS = 50

# System Settings
BATCH_SIZE = 32
NUM_WORKERS = os.cpu_count() or 4
