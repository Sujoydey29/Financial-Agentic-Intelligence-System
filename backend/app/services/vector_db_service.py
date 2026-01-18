from typing import List, Dict, Optional
import logging
from sqlalchemy.orm import Session
from sqlalchemy import text, func
from app.database.session import get_db
from app.database.models import DocumentChunk

logger = logging.getLogger(__name__)


class VectorDatabaseService:
    """Service for managing vector database operations with Supabase pgvector"""
    
    def __init__(self, db_session: Optional[Session] = None):
        """
        Initialize pgvector service with Supabase database
        
        Args:
            db_session: SQLAlchemy database session
        """
        self.db_session = db_session
        logger.info("✅ pgvector Vector Database Service initialized")
    
    def create_collection(self, name: str, metadata: Optional[Dict] = None) -> str:
        """
        Create a new collection (collections are tables in pgvector)
        For pgvector, collections are managed via the document_chunks table
        
        Args:
            name: Collection name (metadata only, all vectors in same table)
            metadata: Collection metadata
            
        Returns:
            Collection ID
        """
        logger.info(f"✅ Collection '{name}' ready (pgvector uses document_chunks table)")
        return name
    
    def add_documents(self, collection_name: str, documents: List[Dict]) -> bool:
        """
        Add documents with embeddings to pgvector
        
        Args:
            collection_name: Collection name (for metadata)
            documents: List of documents with embedding data
            
        Returns:
            True if successful
        """
        if self.db_session is None:
            logger.warning("No database session available")
            return False
        
        try:
            for doc in documents:
                # Create document chunk record
                chunk = DocumentChunk(
                    document_id=doc.get("document_id"),
                    chunk_index=doc.get("chunk_index", 0),
                    content=doc.get("content", ""),
                    token_count=doc.get("token_count", 0),
                    embedding_id=doc.get("id"),
                    chunk_metadata=doc.get("metadata", {})
                )
                self.db_session.add(chunk)
            
            self.db_session.commit()
            logger.info(f"✅ Added {len(documents)} documents to pgvector")
            return True
        except Exception as e:
            self.db_session.rollback()
            logger.error(f"❌ Failed to add documents: {str(e)}")
            return False
    
    def search(self, collection_name: str, query_embedding: List[float], top_k: int = 10) -> List[Dict]:
        """
        Search for similar documents using pgvector
        
        Args:
            collection_name: Collection name (metadata)
            query_embedding: Query embedding vector
            top_k: Number of results to return
            
        Returns:
            List of matching documents with distances
        """
        if self.db_session is None:
            logger.warning("No database session available")
            return []
        
        try:
            # Convert embedding to pgvector format
            embedding_str = f"[{','.join(map(str, query_embedding))}]"
            
            # Use raw SQL for cosine distance similarity search
            query = text("""
                SELECT 
                    id,
                    document_id,
                    chunk_index,
                    content,
                    chunk_metadata,
                    1 - (embedding <=> CAST(:embedding AS vector)) as similarity
                FROM document_chunks
                WHERE embedding IS NOT NULL
                ORDER BY embedding <=> CAST(:embedding AS vector)
                LIMIT :top_k
            """)
            
            results = self.db_session.execute(
                query,
                {"embedding": embedding_str, "top_k": top_k}
            ).fetchall()
            
            matches = []
            for result in results:
                matches.append({
                    "id": str(result[0]),
                    "document_id": result[1],
                    "content": result[3],
                    "metadata": result[4] or {},
                    "distance": float(result[5]),
                })
            
            logger.info(f"✅ Found {len(matches)} similar documents")
            return matches
        except Exception as e:
            logger.error(f"❌ Search failed: {str(e)}")
            return []
    
    def search_with_filters(self, collection_name: str, query_embedding: List[float], 
                           filters: Optional[Dict] = None, top_k: int = 10) -> List[Dict]:
        """
        Search with metadata filters
        
        Args:
            collection_name: Collection name
            query_embedding: Query embedding vector
            filters: Filter conditions
            top_k: Number of results to return
            
        Returns:
            List of matching documents
        """
        # For now, same as regular search (filters can be added later)
        return self.search(collection_name, query_embedding, top_k)
    
    def delete_document(self, collection_name: str, doc_id: str) -> bool:
        """
        Delete a document
        
        Args:
            collection_name: Collection name
            doc_id: Document ID
            
        Returns:
            True if successful
        """
        if self.db_session is None:
            return False
        
        try:
            self.db_session.query(DocumentChunk).filter(
                DocumentChunk.embedding_id == doc_id
            ).delete()
            self.db_session.commit()
            return True
        except Exception as e:
            self.db_session.rollback()
            logger.error(f"❌ Delete failed: {str(e)}")
            return False
    
    def update_document(self, collection_name: str, doc_id: str, content: str, 
                       embedding: List[float], metadata: Optional[Dict] = None) -> bool:
        """
        Update a document
        
        Args:
            collection_name: Collection name
            doc_id: Document ID
            content: New content
            embedding: New embedding
            metadata: New metadata
            
        Returns:
            True if successful
        """
        if self.db_session is None:
            return False
        
        try:
            chunk = self.db_session.query(DocumentChunk).filter(
                DocumentChunk.embedding_id == doc_id
            ).first()
            
            if chunk:
                setattr(chunk, 'content', content)  # type: ignore
                setattr(chunk, 'chunk_metadata', metadata or {})  # type: ignore
                self.db_session.commit()
                return True
            return False
        except Exception as e:
            self.db_session.rollback()
            logger.error(f"❌ Update failed: {str(e)}")
            return False
    
    def get_collection_stats(self, collection_name: str) -> Dict:
        """
        Get collection statistics
        
        Args:
            collection_name: Collection name
            
        Returns:
            Collection statistics
        """
        if self.db_session is None:
            return {}
        
        try:
            count = self.db_session.query(DocumentChunk).count()
            return {
                "name": collection_name,
                "count": count,
                "backend": "pgvector (Supabase)",
            }
        except Exception as e:
            logger.error(f"❌ Stats retrieval failed: {str(e)}")
            return {}
    
    def persist(self) -> None:
        """pgvector automatically persists to Supabase PostgreSQL"""
        pass


# Global singleton instances
_vector_db_service: Optional[VectorDatabaseService] = None
_pgvector_service: Optional['PGVectorService'] = None


def get_vector_db_service() -> VectorDatabaseService:
    """Get or create VectorDatabaseService singleton"""
    global _vector_db_service
    if _vector_db_service is None:
        _vector_db_service = VectorDatabaseService()
    return _vector_db_service


def get_pgvector_service() -> 'PGVectorService':
    """Get or create PGVectorService singleton"""
    global _pgvector_service
    if _pgvector_service is None:
        # Create a simple wrapper that uses VectorDatabaseService
        class PGVectorService:
            def __init__(self):
                self.db_service = VectorDatabaseService()
            
            def search_vectors(self, vectors: List[List[float]], collection_name: str, top_k: int = 10) -> List[Dict]:
                """Search using pgvector"""
                if not vectors:
                    return []
                # Use the first vector for search
                return self.db_service.search(collection_name, vectors[0], top_k)
        
        _pgvector_service = PGVectorService()
    return _pgvector_service
