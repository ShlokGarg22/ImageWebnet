import sqlite3
import logging
from pathlib import Path
from typing import Dict, List, Optional
import json

from core.config import METADATA_DB_PATH

logger = logging.getLogger(__name__)

class TextIndex:
    """
    Manages metadata storage and text search using SQLite.
    """
    
    def __init__(self):
        self.db_path = METADATA_DB_PATH
        self._init_db()

    def _get_connection(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        """Initialize the database schema."""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                
                # Main images table
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS images (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        path TEXT UNIQUE NOT NULL,
                        filename TEXT,
                        timestamp TEXT,
                        hash TEXT,
                        size_bytes INTEGER,
                        ocr_text TEXT,
                        metadata_json TEXT
                    )
                """)
                
                # Full Text Search (FTS5) virtual table
                # Check if FTS5 is supported
                try:
                    cursor.execute("CREATE VIRTUAL TABLE IF NOT EXISTS images_fts USING fts5(path, filename, ocr_text)")
                except sqlite3.OperationalError:
                    logger.warning("FTS5 not supported. Text search will be limited.")
                
                conn.commit()
        except Exception as e:
            logger.error(f"Database initialization failed: {e}")
            raise e

    def add_image(self, metadata: Dict):
        """
        Adds or updates image metadata.
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                
                # Prepare data
                path = metadata["path"]
                filename = metadata.get("filename", "")
                timestamp = metadata.get("timestamp", "")
                file_hash = metadata.get("hash", "")
                size = metadata.get("size_bytes", 0)
                ocr_text = metadata.get("ocr_text", "")
                meta_json = json.dumps(metadata)

                # Upsert into main table
                cursor.execute("""
                    INSERT INTO images (path, filename, timestamp, hash, size_bytes, ocr_text, metadata_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(path) DO UPDATE SET
                        timestamp=excluded.timestamp,
                        hash=excluded.hash,
                        ocr_text=excluded.ocr_text,
                        metadata_json=excluded.metadata_json
                """, (path, filename, timestamp, file_hash, size, ocr_text, meta_json))
                
                # Update FTS index
                # Ideally we should use triggers, but manual update is safer for portability
                cursor.execute("DELETE FROM images_fts WHERE path = ?", (path,))
                cursor.execute("INSERT INTO images_fts (path, filename, ocr_text) VALUES (?, ?, ?)", 
                               (path, filename, ocr_text))
                
                conn.commit()
        except Exception as e:
            logger.error(f"Error adding image to text index: {e}")

    def search_text(self, query: str, limit: int = 50) -> List[Dict]:
        """
        Performs a full-text search on filenames and OCR text.
        """
        results = []
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                
                # Use FTS if available, else LIKE
                try:
                    cursor.execute("""
                        SELECT path, filename, ocr_text 
                        FROM images_fts 
                        WHERE images_fts MATCH ? 
                        ORDER BY rank 
                        LIMIT ?
                    """, (query, limit))
                except sqlite3.OperationalError:
                    # Fallback to LIKE
                    wildcard_query = f"%{query}%"
                    cursor.execute("""
                        SELECT path, filename, ocr_text 
                        FROM images 
                        WHERE filename LIKE ? OR ocr_text LIKE ?
                        LIMIT ?
                    """, (wildcard_query, wildcard_query, limit))
                
                rows = cursor.fetchall()
                for row in rows:
                    results.append({
                        "path": row[0],
                        "filename": row[1],
                        "ocr_text": row[2]
                    })
                    
        except Exception as e:
            logger.error(f"Error searching text index: {e}")
            
        return results

    def get_metadata(self, path: str) -> Optional[Dict]:
        """Retrieve metadata for a specific file path."""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT metadata_json FROM images WHERE path = ?", (path,))
                row = cursor.fetchone()
                if row:
                    return json.loads(row[0])
        except Exception as e:
            logger.error(f"Error retrieving metadata: {e}")
        return None
