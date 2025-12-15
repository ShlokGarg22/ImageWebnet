import sys
from pathlib import Path
from typing import List, Optional
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import uvicorn
import logging
import shutil
import os
import zipfile
import uuid
import networkx as nx

# Add project root to python path
sys.path.append(str(Path(__file__).parent.parent))

from ingestion.image_loader import ImageLoader
from vision.clip_model import CLIPEmbeddingModel
from vision.ocr import OCRProcessor
from index.vector_index import VectorIndex
from index.text_index import TextIndex
from graph.graph_builder import GraphBuilder
from graph.graph_store import GraphStore
from core.config import STORAGE_DIR

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Image Webnet API")

# Uploads Directory
UPLOADS_DIR = STORAGE_DIR / "uploads"
UPLOADS_DIR.mkdir(exist_ok=True)

# Global State (loaded on startup)
class SystemState:
    def __init__(self):
        self.clip_model = None
        self.ocr_processor = None
        self.vector_index = None
        self.text_index = None
        self.graph_store = None
        self.graph = None

state = SystemState()

@app.on_event("startup")
async def startup_event():
    logger.info("Loading system components...")
    state.clip_model = CLIPEmbeddingModel()
    state.ocr_processor = OCRProcessor()
    state.vector_index = VectorIndex()
    state.text_index = TextIndex()
    state.graph_store = GraphStore()
    state.graph = state.graph_store.load_graph()
    logger.info("System ready.")

# --- Pydantic Models ---
class SearchRequest(BaseModel):
    query: str
    limit: int = 20

class SearchResult(BaseModel):
    path: str
    score: float
    metadata: Optional[dict] = None

class IndexRequest(BaseModel):
    folder_path: str

# --- Endpoints ---

@app.post("/index/clear")
async def clear_index():
    """Clears all indexed data and uploads."""
    try:
        # Clear Vector Index
        state.vector_index = VectorIndex()
        # Clear Text Index (re-init DB)
        if os.path.exists(state.text_index.db_path):
            os.remove(state.text_index.db_path)
        state.text_index = TextIndex()
        
        # Clear Graph
        state.graph_store = GraphStore()
        state.graph = nx.Graph()
        
        # Clear Uploads
        if UPLOADS_DIR.exists():
            shutil.rmtree(UPLOADS_DIR)
        UPLOADS_DIR.mkdir(exist_ok=True)
        
        # Clear Embeddings
        if os.path.exists(state.vector_index.index_path):
            os.remove(state.vector_index.index_path)
        if os.path.exists(state.vector_index.paths_path):
            os.remove(state.vector_index.paths_path)
            
        return {"message": "Index cleared successfully"}
    except Exception as e:
        logger.error(f"Error clearing index: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/search/text", response_model=List[SearchResult])
async def search_text(request: SearchRequest):
    """Search images by text query (semantic search)."""
    if not state.clip_model:
        raise HTTPException(status_code=503, detail="System not initialized")

    # 1. Generate embedding
    query_emb = state.clip_model.get_text_embedding([request.query])
    
    # 2. Search vector index
    results = state.vector_index.search(query_emb, k=request.limit)
    
    response = []
    for path, score in results:
        meta = state.text_index.get_metadata(path)
        response.append(SearchResult(path=path, score=score, metadata=meta))
        
    return response

@app.post("/index/upload")
async def upload_images(files: List[UploadFile] = File(...)):
    """Upload and index multiple images."""
    count = 0
    batch_images = []
    batch_paths = []
    batch_metas = []
    
    for file in files:
        try:
            # Save file to disk
            file_path = UPLOADS_DIR / file.filename
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            
            # Handle ZIP files
            if file.filename.lower().endswith('.zip'):
                extract_dir = UPLOADS_DIR / f"extracted_{uuid.uuid4()}"
                extract_dir.mkdir(exist_ok=True)
                
                try:
                    with zipfile.ZipFile(file_path, 'r') as zip_ref:
                        zip_ref.extractall(extract_dir)
                    
                    # Recursively scan extracted directory
                    for meta in ImageLoader.scan_directory(extract_dir):
                        try:
                            img = ImageLoader.load_image(meta["path"])
                            
                            # OCR
                            text = state.ocr_processor.extract_text(img)
                            if text:
                                meta["ocr_text"] = text
                            
                            batch_images.append(img)
                            batch_paths.append(meta["path"])
                            batch_metas.append(meta)
                            
                            # Process in batches of 32
                            if len(batch_images) >= 32:
                                _process_batch(batch_images, batch_paths, batch_metas)
                                count += len(batch_images)
                                batch_images = []
                                batch_paths = []
                                batch_metas = []
                        except Exception as e:
                            logger.error(f"Error processing extracted file {meta['path']}: {e}")
                            
                except zipfile.BadZipFile:
                    logger.error(f"Invalid zip file: {file.filename}")
                continue

            # Handle Single Image
            # Extract metadata
            meta = ImageLoader._extract_metadata(file_path)
            if not meta:
                continue
                
            img = ImageLoader.load_image(str(file_path))
            
            # OCR
            text = state.ocr_processor.extract_text(img)
            if text:
                meta["ocr_text"] = text
            
            batch_images.append(img)
            batch_paths.append(meta["path"])
            batch_metas.append(meta)
            
        except Exception as e:
            logger.error(f"Error processing upload {file.filename}: {e}")
            
    # Process remaining batch
    if batch_images:
        _process_batch(batch_images, batch_paths, batch_metas)
        count += len(batch_images)
        
    return {"message": f"Uploaded and indexed {count} images", "count": count}

@app.post("/index/folder")
async def index_folder(request: IndexRequest):
    """Recursively scan and index a folder."""
    if not os.path.exists(request.folder_path):
        raise HTTPException(status_code=404, detail="Folder not found")
        
    count = 0
    batch_images = []
    batch_paths = []
    batch_metas = []
    
    # This should ideally be a background task for large folders
    for meta in ImageLoader.scan_directory(request.folder_path):
        try:
            img = ImageLoader.load_image(meta["path"])
            
            # OCR
            text = state.ocr_processor.extract_text(img)
            if text:
                meta["ocr_text"] = text
            
            batch_images.append(img)
            batch_paths.append(meta["path"])
            batch_metas.append(meta)
            
            # Process in batches of 32
            if len(batch_images) >= 32:
                _process_batch(batch_images, batch_paths, batch_metas)
                count += len(batch_images)
                batch_images = []
                batch_paths = []
                batch_metas = []
                
        except Exception as e:
            logger.error(f"Error processing {meta['path']}: {e}")
            
    # Process remaining
    if batch_images:
        _process_batch(batch_images, batch_paths, batch_metas)
        count += len(batch_images)
        
    return {"message": f"Indexed {count} images", "count": count}

def _process_batch(images, paths, metas):
    # Embed
    embeddings = state.clip_model.get_image_embedding(images)
    # Add to Vector Index
    state.vector_index.add_vectors(embeddings, paths)
    # Add to Text Index
    for meta in metas:
        state.text_index.add_image(meta)

class GraphBuildRequest(BaseModel):
    threshold: float = 0.6

@app.post("/graph/build")
async def build_graph(request: GraphBuildRequest = GraphBuildRequest()):
    """Rebuilds the knowledge graph."""
    builder = GraphBuilder(state.vector_index, state.text_index)
    graph = builder.build_graph(threshold=request.threshold)
    state.graph_store.save_graph(graph)
    state.graph = graph
    return {"nodes": graph.number_of_nodes(), "edges": graph.number_of_edges()}

@app.get("/index/stats")
async def get_index_stats():
    """Returns stats about the current index."""
    if not state.vector_index:
        return {"count": 0}
    return {
        "count": state.vector_index.index.ntotal,
        "paths": state.vector_index.image_paths[:100] # Return first 100 for debugging
    }

@app.get("/graph/stats")
async def graph_stats():
    if not state.graph:
        return {"status": "empty"}
    return {
        "nodes": state.graph.number_of_nodes(),
        "edges": state.graph.number_of_edges()
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
