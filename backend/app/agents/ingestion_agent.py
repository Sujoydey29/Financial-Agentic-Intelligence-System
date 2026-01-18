"""Ingestion Agent - Handles automatic document fetching and processing"""
import logging
import asyncio
from typing import Dict, List, Optional, Any
from datetime import datetime

from app.services.web_crawler_service import get_web_crawler
from app.pipelines.nlp_pipeline import NLPPipeline
from app.pipelines.embedding_pipeline import EmbeddingPipeline
from app.pipelines.chunking_strategy import ChunkingStrategy
from app.services.vector_db_service import get_pgvector_service
from app.database.models import Document, DocumentChunk
from app.database.session import SessionLocal
import hashlib

logger = logging.getLogger(__name__)


class IngestionAgent:
    """
    Ingestion Agent - Automatically fetches documents from web and processes them
    
    Responsibilities:
    1. Web crawling/fetching based on query entities
    2. Document processing (NLP pipeline)
    3. Chunking and embedding generation
    4. Storage in vector database
    5. Metadata enrichment
    """
    
    def __init__(self):
        self.web_crawler = get_web_crawler()
        self.nlp_pipeline = NLPPipeline()
        self.embedding_pipeline = EmbeddingPipeline()
        self.chunking_strategy = ChunkingStrategy()
        self.vector_db_service = get_pgvector_service()
        self.db = SessionLocal()
        
        logger.info("✅ IngestionAgent initialized")
    
    async def fetch_and_ingest_documents(
        self,
        query: str,
        entities: Dict[str, List[str]],
        sources: Optional[List[str]] = None,
        max_documents: int = 5
    ) -> Dict[str, Any]:
        """
        Fetch documents from web based on query and entities
        
        Args:
            query: User query
            entities: Extracted entities (companies, sectors, dates)
            sources: Optional preferred sources
            max_documents: Maximum documents to fetch and process
            
        Returns:
            Dictionary with ingestion results
        """
        try:
            logger.info(f"🔄 IngestionAgent: Fetching documents for query: {query}")
            
            ingestion_result = {
                "query": query,
                "documents_fetched": [],
                "documents_processed": [],
                "chunks_created": 0,
                "embeddings_generated": 0,
                "status": "in_progress",
                "timestamp": datetime.now().isoformat(),
                "errors": []
            }
            
            # Step 1: Fetch documents from web
            fetched_docs = await self._fetch_documents(
                query, entities, sources, max_documents
            )
            
            if not fetched_docs:
                ingestion_result["status"] = "no_documents_found"
                logger.warning("⚠️ No documents fetched from web")
                return ingestion_result
            
            ingestion_result["documents_fetched"] = [
                {"url": doc.get("url"), "title": doc.get("title")}
                for doc in fetched_docs
            ]
            
            logger.info(f"📄 Fetched {len(fetched_docs)} documents")
            
            # Step 2: Process each document
            for idx, doc_content in enumerate(fetched_docs):
                try:
                    processed_doc = await self._process_document(
                        doc_content,
                        idx,
                        entities
                    )
                    
                    if processed_doc:
                        ingestion_result["documents_processed"].append(processed_doc)
                        ingestion_result["chunks_created"] += processed_doc.get("chunks_count", 0)
                        ingestion_result["embeddings_generated"] += processed_doc.get("embeddings_count", 0)
                        
                        logger.info(f"✅ Processed document {idx + 1}/{len(fetched_docs)}")
                        
                except Exception as e:
                    error_msg = f"Error processing document {idx + 1}: {str(e)}"
                    ingestion_result["errors"].append(error_msg)
                    logger.error(f"❌ {error_msg}")
            
            ingestion_result["status"] = "completed"
            logger.info(f"🎉 IngestionAgent completed: {ingestion_result['chunks_created']} chunks created")
            
            return ingestion_result
            
        except Exception as e:
            logger.error(f"❌ IngestionAgent error: {e}")
            return {
                "query": query,
                "status": "failed",
                "error": str(e),
                "documents_fetched": [],
                "documents_processed": [],
                "chunks_created": 0
            }
    
    async def _fetch_documents(
        self,
        query: str,
        entities: Dict[str, List[str]],
        sources: Optional[List[str]],
        max_documents: int
    ) -> List[Dict]:
        """Fetch documents from web sources"""
        try:
            # Use web crawler service to fetch documents
            documents = await self.web_crawler.search_and_fetch(
                query=query,
                entities=entities,
                sources=sources or [
                    "rbi.org.in",
                    "sebi.gov.in",
                    "nseindia.com",
                    "bseindia.com",
                    "financialexpress.com",
                    "economictimes.indiatimes.com"
                ],
                max_results=max_documents
            )
            
            return documents if documents else []
            
        except Exception as e:
            logger.error(f"❌ Document fetching error: {e}")
            return []
    
    async def _process_document(
        self,
        doc_content: Dict,
        doc_index: int,
        entities: Dict
    ) -> Optional[Dict]:
        """
        Process a single document through NLP pipeline
        
        Steps:
        1. Extract text
        2. Run NLP pipeline (classification, NER, sentiment)
        3. Create chunks
        4. Generate embeddings
        5. Store in vector DB
        """
        try:
            doc_id = f"web_doc_{doc_index}_{int(datetime.now().timestamp())}"
            
            # Extract content
            content = doc_content.get("content", "")
            url = doc_content.get("url", "")
            title = doc_content.get("title", "")
            
            if not content or len(content) < 100:
                logger.warning(f"⚠️ Document too short: {title}")
                return None
            
            # Step 1: NLP Processing
            logger.info(f"🔍 NLP Processing: {title[:50]}...")
            nlp_result = self.nlp_pipeline.process_document(
                content.encode('utf-8'),
                title
            )
            
            if nlp_result.get("status") == "error":
                logger.error(f"❌ NLP error: {nlp_result.get('error')}")
                return None
            
            # Step 2: Create chunks
            logger.info(f"✂️ Chunking: {title[:50]}...")
            chunks = self.chunking_strategy.chunk_text(
                nlp_result["cleaned_text"],
                strategy="recursive",
                metadata={
                    "source_url": url,
                    "source_title": title,
                    "document_type": nlp_result.get("document_type", "web_article"),
                    "entities": nlp_result.get("entities", {}),
                    "sentiment": nlp_result.get("sentiment", {}),
                    "fetched_date": datetime.now().isoformat(),
                    "source_type": "web"
                }
            )
            
            if not chunks:
                logger.warning(f"⚠️ No chunks created for: {title}")
                return None
            
            # Step 3: Generate embeddings
            logger.info(f"🧬 Generating embeddings for {len(chunks)} chunks...")
            chunks_with_embeddings = self.embedding_pipeline.embed_chunks(chunks)
            
            # Step 4: Store in database
            logger.info(f"💾 Storing in vector DB...")
            
            # Calculate content hash for deduplication
            content_hash = hashlib.sha256(content.encode()).hexdigest()
            
            # Create document record
            db_document = Document(
                filename=title,
                document_type=nlp_result.get("document_type", "web_article"),
                content_hash=content_hash,
                file_path=url,
                file_size=len(content),
                pages=1,
                status="processed",
                extracted_entities=nlp_result.get("entities", {}),
                doc_metadata={
                    "url": url,
                    "fetched_date": datetime.now().isoformat(),
                    "source_type": "web",
                    "document_type": nlp_result.get("document_type"),
                    "confidence": nlp_result.get("document_type_confidence", 0.0)
                }
            )
            
            self.db.add(db_document)
            self.db.commit()
            self.db.refresh(db_document)
            
            logger.info(f"✅ Document stored with ID: {db_document.id}")
            
            # Store chunks in vector DB
            for chunk_idx, chunk in enumerate(chunks_with_embeddings):
                try:
                    db_chunk = DocumentChunk(
                        document_id=db_document.id,
                        chunk_index=chunk_idx,
                        content=chunk.get("content", ""),
                        token_count=chunk.get("token_count", 0),
                        embedding_id=f"emb_{db_document.id}_{chunk_idx}",
                        chunk_metadata={
                            "section": chunk.get("section", ""),
                            "chunk_type": chunk.get("chunk_type", "text"),
                            "metadata": chunk.get("metadata", {})
                        }
                    )
                    self.db.add(db_chunk)
                    
                except Exception as e:
                    logger.error(f"❌ Error storing chunk {chunk_idx}: {e}")
            
            self.db.commit()
            
            # Store embeddings in pgvector
            vectors_to_store = []
            for chunk_idx, chunk in enumerate(chunks_with_embeddings):
                vectors_to_store.append({
                    "document_id": db_document.id,
                    "chunk_id": chunk_idx,
                    "embedding": chunk.get("embedding", []),
                    "content": chunk.get("content", ""),
                    "metadata": {
                        "source_url": url,
                        "source_title": title,
                        "chunk_index": chunk_idx,
                        **chunk.get("metadata", {})
                    }
                })
            
            if vectors_to_store:
                self.vector_db_service.store_vectors(
                    vectors=vectors_to_store,
                    collection_name="documents"
                )
                logger.info(f"✅ Stored {len(vectors_to_store)} embeddings in pgvector")
            
            return {
                "document_id": db_document.id,
                "title": title,
                "url": url,
                "chunks_count": len(chunks),
                "embeddings_count": len(chunks_with_embeddings),
                "document_type": nlp_result.get("document_type"),
                "entities": nlp_result.get("entities", {})
            }
            
        except Exception as e:
            logger.error(f"❌ Document processing error: {e}")
            return None
    
    async def ingest_user_document(
        self,
        file_content: bytes,
        filename: str,
        user_id: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Process user-uploaded document (same pipeline as web documents)
        
        Args:
            file_content: Document content in bytes
            filename: Original filename
            user_id: User ID for access control
            
        Returns:
            Ingestion result
        """
        try:
            logger.info(f"📥 Ingesting user document: {filename}")
            
            # Process through NLP pipeline
            nlp_result = self.nlp_pipeline.process_document(file_content, filename)
            
            if nlp_result.get("status") == "error":
                return {
                    "status": "failed",
                    "error": nlp_result.get("error")
                }
            
            # Create chunks
            chunks = self.chunking_strategy.chunk_text(
                nlp_result["cleaned_text"],
                strategy="recursive",
                metadata={
                    "filename": filename,
                    "document_type": nlp_result.get("document_type"),
                    "user_id": user_id,
                    "uploaded_date": datetime.now().isoformat(),
                    "source_type": "user_upload"
                }
            )
            
            # Generate embeddings
            chunks_with_embeddings = self.embedding_pipeline.embed_chunks(chunks)
            
            # Store in database (same as web documents)
            content_hash = hashlib.sha256(file_content).hexdigest()
            
            db_document = Document(
                filename=filename,
                document_type=nlp_result.get("document_type"),
                content_hash=content_hash,
                file_path="user_upload",
                file_size=len(file_content),
                status="processed",
                extracted_entities=nlp_result.get("entities", {}),
                doc_metadata={
                    "user_id": user_id,
                    "uploaded_date": datetime.now().isoformat(),
                    "source_type": "user_upload"
                }
            )
            
            self.db.add(db_document)
            self.db.commit()
            self.db.refresh(db_document)
            
            logger.info(f"✅ User document stored with ID: {db_document.id}")
            
            return {
                "status": "completed",
                "document_id": db_document.id,
                "filename": filename,
                "chunks_count": len(chunks),
                "document_type": nlp_result.get("document_type")
            }
            
        except Exception as e:
            logger.error(f"❌ User document ingestion error: {e}")
            return {
                "status": "failed",
                "error": str(e)
            }
