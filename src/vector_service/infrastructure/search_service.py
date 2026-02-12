import logging
import time
from typing import List, Dict, Optional
from sqlalchemy.orm import Session
from src.vector_service.infrastructure.search_logic import BM25SparseRetriever, load_documents_from_db

logger = logging.getLogger("fintax")

class SearchService:
    """
    Singleton service to manage Search Indices (BM25, etc.)
    Ensures indices are built ONCE at startup, not per request.
    """
    _instance: Optional['SearchService'] = None
    
    def __init__(self):
        self.sparse_retriever: Optional[BM25SparseRetriever] = None
        self.is_initialized = False
        self.doc_count = 0

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = SearchService()
        return cls._instance

    def initialize(self, db: Session):
        """
        Load documents from DB and build the BM25 index.
        Should be called on App Startup.
        """
        if self.is_initialized:
            logger.info("ℹ️ SearchService already initialized.")
            return

        logger.info("🚀 SearchService: Initializing Search Indices...")
        start_time = time.time()
        
        try:
            # Load all docs
            documents = load_documents_from_db(db)
            self.doc_count = len(documents)
            
            if self.doc_count > 0:
                # Build BM25
                try:
                    self.sparse_retriever = BM25SparseRetriever(documents)
                    logger.info(f"✅ BM25 Index built successfully with {self.doc_count} documents.")
                except ImportError:
                    logger.warning("⚠️ rank-bm25 not installed. Sparse search will be disabled.")
                except Exception as e:
                    logger.error(f"❌ Failed to build BM25 index: {e}")
            else:
                logger.warning("⚠️ No documents found in database. Search index is empty.")
                
            self.is_initialized = True
            duration = time.time() - start_time
            logger.info(f"✨ SearchService initialization complete in {duration:.2f}s")
            
        except Exception as e:
            logger.error(f"❌ SearchService initialization failed: {e}", exc_info=True)

    def get_retriever(self) -> Optional[BM25SparseRetriever]:
        """Get the active sparse retriever instance."""
        if not self.is_initialized:
            logger.warning("⚠️ SearchService accessed before initialization! Index may be empty.")
        return self.sparse_retriever

    def refresh_index(self, db: Session):
        """Force a rebuild of the index (e.g. after massive uploads)"""
        logger.info("🔄 Refreshing Search Index...")
        self.is_initialized = False
        self.initialize(db)

# Global Accessor
def get_search_service():
    return SearchService.get_instance()
