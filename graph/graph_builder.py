import networkx as nx
import logging
import numpy as np
from typing import List, Dict, Tuple
from pathlib import Path

from index.vector_index import VectorIndex
from index.text_index import TextIndex
from core.config import DEFAULT_SIMILARITY_THRESHOLD

logger = logging.getLogger(__name__)

class GraphBuilder:
    """
    Constructs a knowledge graph from image embeddings and metadata.
    """
    
    def __init__(self, vector_index: VectorIndex, text_index: TextIndex):
        self.vector_index = vector_index
        self.text_index = text_index
        self.graph = nx.Graph()

    def build_graph(self, threshold: float = DEFAULT_SIMILARITY_THRESHOLD, k_neighbors: int = 10) -> nx.Graph:
        """
        Builds the graph by connecting similar images.
        
        Args:
            threshold (float): Minimum similarity score to create an edge.
            k_neighbors (int): Number of neighbors to check for each node.
            
        Returns:
            nx.Graph: The constructed graph.
        """
        logger.info("Building graph...")
        self.graph.clear()
        
        # 1. Add Nodes
        # We need to iterate over all images in the vector index
        # The vector index stores paths in self.vector_index.image_paths
        paths = self.vector_index.image_paths
        total_images = len(paths)
        
        if total_images == 0:
            logger.warning("No images in index to build graph.")
            return self.graph

        logger.info(f"Adding {total_images} nodes...")
        for i, path in enumerate(paths):
            # Fetch metadata for the node
            meta = self.text_index.get_metadata(path)
            node_attrs = {
                "id": i,
                "path": path,
                "label": Path(path).name,
                "type": "image"
            }
            if meta:
                node_attrs["timestamp"] = meta.get("timestamp", "")
                # Truncate OCR for graph attribute to save space
                if meta.get("ocr_text"):
                    node_attrs["ocr_preview"] = meta["ocr_text"][:50]
            
            self.graph.add_node(path, **node_attrs)

        # 2. Add Edges (Visual Similarity)
        # We can reconstruct vectors from FAISS if it's an IndexFlat
        # Or we can just search for every vector against the index
        # For efficiency with FAISS, we can do a batch search.
        
        logger.info("Computing visual relationships...")
        try:
            # Reconstruct all vectors
            # Note: This assumes the index supports reconstruction (IndexFlatIP does)
            all_vectors = self.vector_index.index.reconstruct_n(0, total_images)
            
            # Search for k nearest neighbors for all vectors
            distances, indices = self.vector_index.index.search(all_vectors, k_neighbors + 1) # +1 because self is included
            
            edge_count = 0
            for i in range(total_images):
                source_path = paths[i]
                
                for j, target_idx in enumerate(indices[i]):
                    if target_idx == -1 or target_idx == i:
                        continue
                        
                    score = float(distances[i][j])
                    target_path = paths[target_idx]
                    
                    if score >= threshold:
                        # Add edge if not exists
                        if not self.graph.has_edge(source_path, target_path):
                            self.graph.add_edge(
                                source_path, 
                                target_path, 
                                weight=score, 
                                type="VISUAL_SIMILARITY"
                            )
                            edge_count += 1
                            
            logger.info(f"Graph built: {self.graph.number_of_nodes()} nodes, {self.graph.number_of_edges()} edges.")
            
        except Exception as e:
            logger.error(f"Error building graph: {e}")
            # Fallback: Iterate one by one if reconstruction fails (unlikely for FlatIP)
            
        return self.graph
