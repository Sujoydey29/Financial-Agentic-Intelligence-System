from typing import List, Dict, Optional
import re
import logging
from nltk.tokenize import sent_tokenize

logger = logging.getLogger(__name__)


class ChunkingStrategy:
    """Implement various chunking strategies for text documents"""
    
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        """Initialize chunking strategy"""
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    @staticmethod
    def estimate_tokens(text: str) -> int:
        """Estimate number of tokens using word count"""
        return len(text.split())
    
    def fixed_size_chunking(self, text: str, metadata: Optional[Dict] = None) -> List[Dict]:
        """Split text into fixed-size chunks with overlap"""
        chunks = []
        words = text.split()
        words_per_chunk = self.chunk_size
        overlap_words = self.chunk_overlap
        
        for i in range(0, len(words), words_per_chunk - overlap_words):
            chunk_words = words[i:i + words_per_chunk]
            if len(chunk_words) > 0:
                chunk_text = " ".join(chunk_words)
                meta_dict = metadata or {}
                chunks.append({
                    "content": chunk_text,
                    "start_index": i,
                    "end_index": i + len(chunk_words),
                    "token_count": len(chunk_words),
                    "metadata": meta_dict,
                    "chunk_type": "fixed_size",
                })
        
        return chunks
    
    def recursive_chunking(self, text: str, metadata: Optional[Dict] = None) -> List[Dict]:
        """Recursively split text based on document structure"""
        chunks = []
        paragraphs = re.split(r'\n\n+', text)
        
        for para_idx, paragraph in enumerate(paragraphs):
            if not paragraph.strip():
                continue
            
            try:
                sentences = sent_tokenize(paragraph)
            except:
                sentences = paragraph.split('. ')
            
            current_chunk = []
            current_size = 0
            meta_dict = metadata or {}
            
            for sentence in sentences:
                sentence_size = self.estimate_tokens(sentence)
                
                if current_size + sentence_size > self.chunk_size and current_chunk:
                    chunk_text = " ".join(current_chunk)
                    chunks.append({
                        "content": chunk_text,
                        "token_count": current_size,
                        "metadata": {**meta_dict, "paragraph_index": para_idx, "chunk_type": "recursive"},
                    })
                    
                    current_chunk = current_chunk[-2:] if len(current_chunk) > 1 else []
                    current_size = sum(self.estimate_tokens(s) for s in current_chunk)
                
                current_chunk.append(sentence)
                current_size += sentence_size
            
            if current_chunk:
                chunk_text = " ".join(current_chunk)
                chunks.append({
                    "content": chunk_text,
                    "token_count": current_size,
                    "metadata": {**meta_dict, "paragraph_index": para_idx, "chunk_type": "recursive"},
                })
        
        return chunks
    
    def semantic_chunking(self, text: str, sections: Optional[List[str]] = None, metadata: Optional[Dict] = None) -> List[Dict]:
        """Chunk based on document sections and structure"""
        chunks = []
        
        # Financial document sections (extended)
        financial_sections = [
            'Abstract', 'Introduction', 'Background', 'Analysis', 'Risk', 'Conclusion',
            'Financial Highlights', 'Management Discussion', 'Risk Factors', 'Business Overview',
            'Operating Results', 'Liquidity', 'Capital Resources', 'Executive Summary',
            'Market Analysis', 'Performance', 'Outlook', 'Risks', 'Revenue', 'Earnings',
            'Balance Sheet', 'Cash Flow', 'Key Metrics', 'Consolidated Statements'
        ]
        
        sections = sections or financial_sections
        current_section = "Unknown"
        current_content = []
        lines = text.split('\n')
        meta_dict = metadata or {}
        
        for line in lines:
            is_section = any(section.lower() in line.lower() for section in sections)
            
            if is_section and current_content:
                section_text = "\n".join(current_content)
                if len(section_text.strip()) > 0:
                    chunk_metadata = {
                        **meta_dict,
                        "section": current_section,
                        "chunk_type": "semantic",
                        "section_confidence": 0.95  # High confidence for detected sections
                    }
                    chunks.append({
                        "content": section_text,
                        "section": current_section,
                        "token_count": self.estimate_tokens(section_text),
                        "metadata": chunk_metadata,
                    })
                
                current_section = line.strip().replace('#', '').strip()
                current_content = []
            else:
                current_content.append(line)
        
        if current_content:
            section_text = "\n".join(current_content)
            if len(section_text.strip()) > 0:
                chunk_metadata = {
                    **meta_dict,
                    "section": current_section,
                    "chunk_type": "semantic",
                    "section_confidence": 0.90
                }
                chunks.append({
                    "content": section_text,
                    "section": current_section,
                    "token_count": self.estimate_tokens(section_text),
                    "metadata": chunk_metadata,
                })
        
        if not chunks:
            logger.warning("⚠️ Semantic chunking found no sections, falling back to fixed-size")
            chunks = self.fixed_size_chunking(text, metadata)
        
        return chunks
    
    def enrich_chunks_with_metadata(self, chunks: List[Dict], enrichment: Dict) -> List[Dict]:
        """
        Enrich chunks with comprehensive metadata
        
        Adds:
        - Source information
        - Structural information (page, section, position)
        - Entity information
        - Timestamp information
        """
        for chunk_idx, chunk in enumerate(chunks):
            # Ensure metadata dict exists
            if "metadata" not in chunk:
                chunk["metadata"] = {}
            
            # Add enrichment data
            chunk["metadata"].update(enrichment)
            
            # Add structural position metadata
            chunk["metadata"]["chunk_index"] = chunk_idx
            chunk["metadata"]["total_chunks"] = len(chunks)
            
            # Add chunk position percentage
            chunk["metadata"]["chunk_position_percent"] = round(
                (chunk_idx / len(chunks)) * 100, 2
            ) if chunks else 0
            
            # Add content quality indicators
            content = chunk.get("content", "")
            chunk["metadata"]["content_length"] = len(content)
            chunk["metadata"]["content_chars"] = len(content.split())
            
            # Log enrichment
            logger.debug(f"✅ Enriched chunk {chunk_idx} with metadata")
        
        return chunks
    
    def chunk_text(self, text: str, strategy: str = "recursive", metadata: Optional[Dict] = None) -> List[Dict]:
        """Main method to chunk text using specified strategy"""
        if not text or not text.strip():
            logger.warning("⚠️ Empty text provided for chunking")
            return []
        
        logger.info(f"🚀 Chunking text ({len(text)} chars) using {strategy} strategy...")
        
        if strategy == "fixed":
            chunks = self.fixed_size_chunking(text, metadata)
        elif strategy == "semantic":
            chunks = self.semantic_chunking(text, metadata=metadata)
        else:
            chunks = self.recursive_chunking(text, metadata)
        
        logger.info(f"✅ Created {len(chunks)} chunks")
        return chunks
    
    def chunk_large_text(self, text: str, max_tokens: int = 8000, strategy: str = "recursive", metadata: Optional[Dict] = None) -> List[Dict]:
        """
        Handle very large texts that exceed LLM context window
        
        Recursively chunks text and can split across multiple chunks
        if content is too large.
        """
        if self.estimate_tokens(text) <= max_tokens:
            return self.chunk_text(text, strategy, metadata)
        
        logger.warning(f"🚨 Text exceeds {max_tokens} tokens, using aggressive chunking...")
        
        # Use fixed-size chunking for very large documents
        return self.fixed_size_chunking(text, metadata)
    
    def chunk_with_quality_score(self, chunks: List[Dict]) -> List[Dict]:
        """
        Add quality scores to chunks based on:
        - Token count (good range: 256-512)
        - Content completeness
        - Metadata richness
        """
        for chunk in chunks:
            score = 0.0
            token_count = chunk.get("token_count", 0)
            
            # Token count quality
            if 256 <= token_count <= 512:
                score += 40  # Optimal range
            elif 128 <= token_count <= 1024:
                score += 20  # Acceptable range
            else:
                score += 0   # Too small or too large
            
            # Content completeness
            content = chunk.get("content", "")
            if len(content) > 100:
                score += 30  # Has substantial content
            elif len(content) > 50:
                score += 15  # Minimum content
            
            # Metadata richness
            metadata = chunk.get("metadata", {})
            metadata_count = len(metadata)
            if metadata_count >= 5:
                score += 30  # Rich metadata
            elif metadata_count >= 2:
                score += 15  # Some metadata
            
            chunk["quality_score"] = min(score, 100)  # Cap at 100
            chunk["quality_level"] = (
                "high" if score >= 80 else
                "medium" if score >= 50 else
                "low"
            )
        
        return chunks
    
    def validate_chunks(self, chunks: List[Dict]) -> Dict:
        """
        Validate chunk quality and return statistics
        """
        if not chunks:
            return {"status": "error", "error": "No chunks provided", "chunk_count": 0}
        
        stats = {
            "total_chunks": len(chunks),
            "total_tokens": sum(c.get("token_count", 0) for c in chunks),
            "avg_tokens_per_chunk": 0,
            "min_tokens": float('inf'),
            "max_tokens": 0,
            "chunks_with_metadata": 0,
            "chunks_by_type": {}
        }
        
        for chunk in chunks:
            token_count = chunk.get("token_count", 0)
            stats["min_tokens"] = min(stats["min_tokens"], token_count)
            stats["max_tokens"] = max(stats["max_tokens"], token_count)
            
            if chunk.get("metadata"):
                stats["chunks_with_metadata"] += 1
            
            chunk_type = chunk.get("chunk_type", "unknown")
            stats["chunks_by_type"][chunk_type] = stats["chunks_by_type"].get(chunk_type, 0) + 1
        
        stats["avg_tokens_per_chunk"] = stats["total_tokens"] // len(chunks) if chunks else 0
        
        return stats
