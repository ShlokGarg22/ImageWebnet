import networkx as nx
import logging
import pickle
from pathlib import Path
from core.config import STORAGE_DIR

logger = logging.getLogger(__name__)

class GraphStore:
    """
    Persists the NetworkX graph to disk.
    """
    
    def __init__(self):
        self.graph_path = STORAGE_DIR / "image_graph.gml"
        self.pickle_path = STORAGE_DIR / "image_graph.pkl"

    def save_graph(self, graph: nx.Graph):
        """Saves the graph to disk."""
        try:
            # Save as GML for portability/visualization tools
            # GML doesn't support None values well, so we might need to clean attributes
            # For now, let's use Pickle for full Python object fidelity
            with open(self.pickle_path, "wb") as f:
                pickle.dump(graph, f)
            logger.info(f"Graph saved to {self.pickle_path}")
            
            # Optional: Try saving GML for debugging (ignoring errors)
            try:
                # Convert non-string attributes to string for GML
                gml_graph = graph.copy()
                for node, data in gml_graph.nodes(data=True):
                    for k, v in data.items():
                        data[k] = str(v)
                nx.write_gml(gml_graph, str(self.graph_path))
            except Exception:
                pass
                
        except Exception as e:
            logger.error(f"Error saving graph: {e}")

    def load_graph(self) -> nx.Graph:
        """Loads the graph from disk."""
        if self.pickle_path.exists():
            try:
                with open(self.pickle_path, "rb") as f:
                    graph = pickle.load(f)
                logger.info(f"Loaded graph with {graph.number_of_nodes()} nodes.")
                return graph
            except Exception as e:
                logger.error(f"Error loading graph: {e}")
        
        return nx.Graph()
