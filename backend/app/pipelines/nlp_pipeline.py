import io
import re
from typing import List, Dict, Tuple, Optional
import numpy as np
from bs4 import BeautifulSoup
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords

try:
    import fitz  # type: ignore
except ImportError:
    fitz = None

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

class PDFExtractor:
    """Extract text from PDF files, handling complex layouts"""
    
    @staticmethod
    def extract_from_pdf(file_content: bytes) -> Dict:
        """
        Extract text and tables from PDF
        
        Args:
            file_content: PDF file bytes
            
        Returns:
            Dictionary with extracted text, tables, and metadata
        """
        if fitz is None:
            return {
                "error": "PyMuPDF not installed. Please install: pip install pymupdf",
                "text": [],
                "tables": [],
                "metadata": {},
                "pages": 0,
            }
        
        try:
            pdf_document = fitz.open(stream=file_content, filetype="pdf")  # type: ignore
            
            extracted_data = {
                "text": [],
                "tables": [],
                "metadata": {},
                "pages": pdf_document.page_count,
            }
            
            # Extract metadata
            metadata = pdf_document.metadata
            if metadata:
                extracted_data["metadata"] = {
                    "title": metadata.get("title", ""),
                    "author": metadata.get("author", ""),
                    "subject": metadata.get("subject", ""),
                    "creation_date": str(metadata.get("creationDate", "")),
                }
            
            # Extract text and tables from each page
            for page_num in range(pdf_document.page_count):
                page = pdf_document[page_num]
                
                # Extract text
                text = page.get_text()
                if text.strip():
                    extracted_data["text"].append({
                        "page": page_num + 1,
                        "content": text,
                    })
                
                # Extract tables (if any)
                try:
                    tables = page.find_tables()
                    if tables.tables:
                        for table in tables.tables:
                            extracted_data["tables"].append({
                                "page": page_num + 1,
                                "data": table.to_dict(),
                            })
                except:
                    pass
            
            pdf_document.close()
            return extracted_data
            
        except Exception as e:
            return {
                "error": str(e),
                "text": [],
                "tables": [],
                "metadata": {},
                "pages": 0,
            }


class TextCleaner:
    """Clean and preprocess extracted text"""
    
    @staticmethod
    def clean_text(text: str) -> str:
        """Clean text by removing noise and normalizing whitespace"""
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special Unicode characters
        text = text.encode('ascii', 'ignore').decode('ascii')
        
        # Remove HTML tags if any
        text = BeautifulSoup(text, 'html.parser').get_text()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove numbers that are isolated (optional - depends on use case)
        # text = re.sub(r'\b\d+\b', '', text)
        
        # Strip leading/trailing whitespace
        text = text.strip()
        
        return text
    
    @staticmethod
    def normalize_whitespace(text: str) -> str:
        """Normalize whitespace while preserving paragraph structure"""
        lines = text.split('\n')
        cleaned_lines = [line.strip() for line in lines if line.strip()]
        return '\n'.join(cleaned_lines)


class DocumentClassifier:
    """Classify documents into predefined categories"""
    
    DOCUMENT_TYPES = {
        'brokerage_report': ['brokerage', 'report', 'analyst', 'rating', 'target price'],
        'earnings_call': ['earnings', 'call', 'transcript', 'quarterly', 'results'],
        'regulatory_filing': ['rbi', 'sebi', 'regulatory', 'circular', 'guidelines'],
        'news_article': ['news', 'market', 'trading', 'closing', 'share price'],
        'internal_note': ['internal', 'memo', 'note', 'proprietary'],
    }
    
    @staticmethod
    def classify(text: str, metadata: Optional[Dict] = None) -> Tuple[str, float]:
        """
        Classify document type based on content
        
        Args:
            text: Document text
            metadata: Document metadata
            
        Returns:
            Tuple of (document_type, confidence)
        """
        text_lower = text.lower()
        scores = {}
        
        for doc_type, keywords in DocumentClassifier.DOCUMENT_TYPES.items():
            score = sum(1 for keyword in keywords if keyword in text_lower)
            scores[doc_type] = score
        
        if not scores or max(scores.values()) == 0:
            return "unknown", 0.0
        
        best_type = max(scores, key=lambda x: scores[x])
        max_score = scores[best_type]
        confidence = min(max_score / 5.0, 1.0)  # Normalize confidence
        
        return best_type, confidence


class NamedEntityRecognizer:
    """Extract named entities from financial documents"""
    
    ENTITY_PATTERNS = {
        'company': r'\b([A-Z][a-z]+(?:\s[A-Z][a-z]+)*)\s(?:Ltd|Inc|Corp|Bank|NBFC|Limited|plc)',
        'ticker': r'\b([A-Z]{1,5})\b(?:\s|$)',
        'date': r'\b(\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{4}[-/]\d{1,2}[-/]\d{1,2})\b',
        'currency': r'(?:Rs|₹|\$|€|£|¥)\s?\d+(?:,\d{3})*(?:\.\d{2})?',
        'percentage': r'\b(\d+(?:\.\d+)?)\s?%\b',
        'sector': r'\b(Banking|Financial|Technology|Healthcare|Manufacturing|Energy|Retail)\b',
    }
    
    @staticmethod
    def extract_entities(text: str) -> Dict[str, List[str]]:
        """
        Extract named entities from text
        
        Args:
            text: Input text
            
        Returns:
            Dictionary of entity types and extracted values
        """
        entities = {entity_type: [] for entity_type in NamedEntityRecognizer.ENTITY_PATTERNS}
        
        for entity_type, pattern in NamedEntityRecognizer.ENTITY_PATTERNS.items():
            matches = re.findall(pattern, text)
            entities[entity_type] = list(set(matches))  # Remove duplicates
        
        return entities


class SentimentAnalyzer:
    """Analyze sentiment of financial documents"""
    
    POSITIVE_WORDS = [
        'bullish', 'positive', 'outperform', 'strong', 'growth', 'improve',
        'increase', 'profit', 'gain', 'surge', 'recovery', 'upside',
    ]
    
    NEGATIVE_WORDS = [
        'bearish', 'negative', 'underperform', 'weak', 'decline', 'deteriorate',
        'decrease', 'loss', 'fall', 'crash', 'risk', 'downside', 'pressure',
    ]
    
    @staticmethod
    def analyze(text: str) -> Dict:
        """
        Perform sentiment analysis on financial text
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with sentiment metrics
        """
        text_lower = text.lower()
        
        positive_count = sum(1 for word in SentimentAnalyzer.POSITIVE_WORDS if word in text_lower)
        negative_count = sum(1 for word in SentimentAnalyzer.NEGATIVE_WORDS if word in text_lower)
        
        total = positive_count + negative_count
        if total == 0:
            sentiment = 0
            confidence = 0.0
        else:
            sentiment = (positive_count - negative_count) / total
            confidence = min(abs(sentiment) * 2, 1.0)
        
        return {
            "sentiment": sentiment,  # -1 to 1
            "confidence": confidence,
            "positive_count": positive_count,
            "negative_count": negative_count,
        }


class NLPPipeline:
    """End-to-end NLP pipeline for document processing"""
    
    def __init__(self):
        self.pdf_extractor = PDFExtractor()
        self.text_cleaner = TextCleaner()
        self.classifier = DocumentClassifier()
        self.ner = NamedEntityRecognizer()
        self.sentiment_analyzer = SentimentAnalyzer()
    
    def process_document(self, file_content: bytes, filename: str) -> Dict:
        """
        Process a document through the complete NLP pipeline
        
        Args:
            file_content: File bytes
            filename: Original filename
            
        Returns:
            Processed document with all extracted features
        """
        result = {
            "filename": filename,
            "status": "success",
            "text": "",
            "cleaned_text": "",
            "metadata": {},
            "document_type": "unknown",
            "document_type_confidence": 0.0,
            "entities": {},
            "sentiment": {},
            "pages": 0,
        }
        
        # Extract text from PDF
        if filename.lower().endswith('.pdf'):
            extracted = self.pdf_extractor.extract_from_pdf(file_content)
            if "error" in extracted:
                result["status"] = "error"
                result["error"] = extracted["error"]
                return result
            
            # Combine text from all pages
            text_content = "\n".join([page["content"] for page in extracted.get("text", [])])
            result["text"] = text_content
            result["pages"] = extracted.get("pages", 0)
            result["metadata"] = extracted.get("metadata", {})
        else:
            result["text"] = file_content.decode('utf-8', errors='ignore')
        
        # Clean text
        result["cleaned_text"] = self.text_cleaner.clean_text(result["text"])
        
        # Classify document
        doc_type, confidence = self.classifier.classify(result["cleaned_text"])
        result["document_type"] = doc_type
        result["document_type_confidence"] = confidence
        
        # Extract entities
        result["entities"] = self.ner.extract_entities(result["cleaned_text"])
        
        # Analyze sentiment
        result["sentiment"] = self.sentiment_analyzer.analyze(result["cleaned_text"])
        
        return result
