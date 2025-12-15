import faiss
import numpy as np
import logging
import pickle
from pathlib import Path
from typing import List, Tuple, Optional

from core.config import EMBEDDINGS_DIR

logger = logging.getLogger(__name__)

class VectorIndex:
    """
    Manages the FAISS vector index for similarity search.
    Uses IndexFlatIP (Inner Product) which is equivalent to Cosine Similarity 
    on normalized vectors.
    """
    
    def __init__(self, dimension: int = 512):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.image_paths: List[str] = [] # Maps internal ID to file path
        self.index_path = EMBEDDINGS_DIR / "faiss_index.bin"
        self.paths_path = EMBEDDINGS_DIR / "image_paths.pkl"
        
        self.load_index()

    def add_vectors(self, vectors: np.ndarray, paths: List[str]):
        """
        Adds vectors to the index.
        
        Args:
            vectors (np.ndarray): Array of shape (n, dimension).
            paths (List[str]): List of file paths corresponding to the vectors.
        """
        if vectors.shape[1] != self.dimension:
            raise ValueError(f"Vector dimension mismatch. Expected {self.dimension}, got {vectors.shape[1]}")
        
        if len(paths) != vectors.shape[0]:
            raise ValueError("Number of paths must match number of vectors.")

        try:
            self.index.add(vectors)
            self.image_paths.extend(paths)
            logger.info(f"Added {len(vectors)} vectors to index. Total: {self.index.ntotal}")
            self.save_index()
        except Exception as e:
            logger.error(f"Error adding vectors to index: {e}")
            raise e

    def search(self, query_vector: np.ndarray, k: int = 5) -> List[Tuple[str, float]]:
        """
        Searches for the nearest neighbors.
        
        Args:
            query_vector (np.ndarray): Query vector of shape (1, dimension).
            k (int): Number of results to return.
            
        Returns:
            List[Tuple[str, float]]: List of (file_path, score) tuples.
        """
        if self.index.ntotal == 0:
            return []

        try:
            # FAISS expects shape (n, d)
            if len(query_vector.shape) == 1:
                query_vector = query_vector.reshape(1, -1)
                
            distances, indices = self.index.search(query_vector, k)
            
            results = []
            for i, idx in enumerate(indices[0]):
                if idx != -1 and idx < len(self.image_paths):
                    path = self.image_paths[idx]
                    score = float(distances[0][i])
                    results.append((path, score))
            
            return results
        except Exception as e:
            logger.error(f"Error searching index: {e}")
            return []

    def save_index(self):
        """Saves the FAISS index and paths mapping to disk."""
        try:
            faiss.write_index(self.index, str(self.index_path))
            with open(self.paths_path, "wb") as f:
                pickle.dump(self.image_paths, f)
            logger.info("Index saved successfully.")
        except Exception as e:
            logger.error(f"Error saving index: {e}")

    def load_index(self):
        """Loads the FAISS index and paths mapping from disk if they exist."""
        if self.index_path.exists() and self.paths_path.exists():
            try:
                self.index = faiss.read_index(str(self.index_path))
                with open(self.paths_path, "rb") as f:
                    self.image_paths = pickle.load(f)
                logger.info(f"Loaded index with {self.index.ntotal} vectors.")
            except Exception as e:
                logger.error(f"Error loading index: {e}")
                # Fallback to empty index is handled by __init__ defaults
