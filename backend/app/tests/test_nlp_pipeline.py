"""Test suite for NLP Pipeline components"""
import pytest
from app.pipelines.nlp_pipeline import (
    NLPPipeline,
    DocumentClassifier,
    NamedEntityRecognizer,
    SentimentAnalyzer,
    TextCleaner,
    PDFExtractor
)


class TestDocumentClassification:
    """Test document classification component"""
    
    def test_classify_earnings_call(self):
        """Test classification of earnings call transcript"""
        text = """
        Earnings Call Transcript Q3 2024
        Company: HDFC Bank Limited
        Call Date: October 15, 2024
        
        The quarterly results show strong earnings growth and performance metrics.
        """
        
        doc_type, confidence = DocumentClassifier.classify(text)
        
        assert doc_type == "earnings_call", f"Expected 'earnings_call' but got '{doc_type}'"
        assert confidence > 0.0, "Expected positive confidence score"
        assert confidence <= 1.0, "Confidence must be normalized to [0, 1]"
        print(f"✅ Earnings call classification: {doc_type} (confidence: {confidence:.2f})")
    
    def test_classify_brokerage_report(self):
        """Test classification of brokerage report"""
        text = """
        Brokerage Research Report
        Analyst: Goldman Sachs
        
        Rating: BUY
        Target Price: Rs. 2000
        The company shows strong fundamentals for investment.
        """
        
        doc_type, confidence = DocumentClassifier.classify(text)
        
        assert doc_type == "brokerage_report", f"Expected 'brokerage_report' but got '{doc_type}'"
        assert confidence > 0.0, "Expected positive confidence"
        print(f"✅ Brokerage report classification: {doc_type} (confidence: {confidence:.2f})")
    
    def test_classify_regulatory_filing(self):
        """Test classification of regulatory filing"""
        text = """
        RBI Circular - Regulatory Guidelines
        SEBI Guidelines for Banking Operations
        
        In compliance with regulatory requirements and circular issued by RBI,
        all banks must adhere to these guidelines.
        """
        
        doc_type, confidence = DocumentClassifier.classify(text)
        
        assert doc_type == "regulatory_filing", f"Expected 'regulatory_filing' but got '{doc_type}'"
        assert confidence > 0.0, "Expected positive confidence"
        print(f"✅ Regulatory filing classification: {doc_type} (confidence: {confidence:.2f})")
    
    def test_classify_news_article(self):
        """Test classification of news article"""
        text = """
        Market News Report - October 20, 2024
        Stock Market Closing Report
        
        Today's trading brought major movements in share prices.
        The BSE index showed strong gains in today's closing session.
        """
        
        doc_type, confidence = DocumentClassifier.classify(text)
        
        assert doc_type == "news_article", f"Expected 'news_article' but got '{doc_type}'"
        assert confidence > 0.0, "Expected positive confidence"
        print(f"✅ News article classification: {doc_type} (confidence: {confidence:.2f})")


class TestNER:
    """Test Named Entity Recognition"""
    
    def test_extract_companies(self):
        """Test company extraction"""
        text = "HDFC Bank Ltd and ICICI Bank Inc are major Indian financial institutions."
        
        entities = NamedEntityRecognizer.extract_entities(text)
        
        assert "company" in entities, "Should extract company entities"
        assert len(entities["company"]) > 0, "Should find companies in text"
        print(f"✅ Extracted companies: {entities['company']}")
    
    def test_extract_dates(self):
        """Test date extraction"""
        text = "The earnings call was held on 2024-10-15 and Q3 results were announced on 15/10/2024."
        
        entities = NamedEntityRecognizer.extract_entities(text)
        
        assert "date" in entities, "Should extract dates"
        assert len(entities["date"]) > 0, "Should find dates in text"
        print(f"✅ Extracted dates: {entities['date']}")
    
    def test_extract_currency(self):
        """Test currency/amount extraction"""
        text = "The stock price was Rs. 1500 and the market cap reached $100 million."
        
        entities = NamedEntityRecognizer.extract_entities(text)
        
        assert "currency" in entities, "Should extract currency amounts"
        assert len(entities["currency"]) > 0, "Should find currency values in text"
        print(f"✅ Extracted currency: {entities['currency']}")
    
    def test_extract_percentage(self):
        """Test percentage extraction"""
        text = "The company achieved 25.5% growth in revenue and 12% increase in profit margins."
        
        entities = NamedEntityRecognizer.extract_entities(text)
        
        assert "percentage" in entities, "Should extract percentages"
        assert len(entities["percentage"]) > 0, "Should find percentages in text"
        print(f"✅ Extracted percentages: {entities['percentage']}")
    
    def test_extract_sectors(self):
        """Test sector extraction"""
        text = "The Banking sector showed positive sentiment. Technology and Healthcare stocks rallied."
        
        entities = NamedEntityRecognizer.extract_entities(text)
        
        assert "sector" in entities, "Should extract sectors"
        assert len(entities["sector"]) > 0, "Should find sectors in text"
        print(f"✅ Extracted sectors: {entities['sector']}")


class TestSentimentAnalysis:
    """Test sentiment analysis component"""
    
    def test_positive_sentiment(self):
        """Test positive sentiment detection"""
        text = """
        Strong performance with bullish outlook.
        The company shows positive growth with improved fundamentals.
        Analyst rating is outperform with significant upside potential.
        """
        
        result = SentimentAnalyzer.analyze(text)
        
        assert "sentiment" in result, "Should return sentiment score"
        assert "confidence" in result, "Should return confidence"
        assert result["sentiment"] > 0, "Expected positive sentiment"
        assert result["positive_count"] > result["negative_count"], "More positive words expected"
        print(f"✅ Positive sentiment: {result['sentiment']:.2f} (confidence: {result['confidence']:.2f})")
    
    def test_negative_sentiment(self):
        """Test negative sentiment detection"""
        text = """
        Bearish market outlook with negative growth prospects.
        The company faces significant risks and declining performance.
        Analysts recommend underperform rating due to weak fundamentals.
        """
        
        result = SentimentAnalyzer.analyze(text)
        
        assert result["sentiment"] < 0, "Expected negative sentiment"
        assert result["negative_count"] > result["positive_count"], "More negative words expected"
        print(f"✅ Negative sentiment: {result['sentiment']:.2f} (confidence: {result['confidence']:.2f})")
    
    def test_neutral_sentiment(self):
        """Test neutral sentiment detection"""
        text = "The company reported quarterly results. Financial statements are available online."
        
        result = SentimentAnalyzer.analyze(text)
        
        assert abs(result["sentiment"]) < 0.5 or result["sentiment"] == 0, "Expected near-zero sentiment"
        print(f"✅ Neutral sentiment: {result['sentiment']:.2f} (confidence: {result['confidence']:.2f})")


class TestTextCleaning:
    """Test text preprocessing/cleaning"""
    
    def test_clean_extra_whitespace(self):
        """Test removal of extra whitespace"""
        text = "This   is    a    test   with    multiple    spaces."
        
        cleaned = TextCleaner.clean_text(text)
        
        assert "   " not in cleaned, "Extra whitespace should be removed"
        assert "a test with" in cleaned, "Content should be preserved"
        print(f"✅ Whitespace cleaning: '{cleaned}'")
    
    def test_remove_urls(self):
        """Test URL removal"""
        text = "Visit our website at https://www.example.com or http://test.com for more info."
        
        cleaned = TextCleaner.clean_text(text)
        
        assert "https://" not in cleaned, "URLs should be removed"
        assert "http://" not in cleaned, "URLs should be removed"
        assert "Visit our website" in cleaned, "Non-URL content preserved"
        print(f"✅ URL removal: '{cleaned}'")
    
    def test_remove_emails(self):
        """Test email removal"""
        text = "Contact us at support@example.com or info@company.org for assistance."
        
        cleaned = TextCleaner.clean_text(text)
        
        assert "@" not in cleaned, "Email addresses should be removed"
        assert "Contact us" in cleaned, "Non-email content preserved"
        print(f"✅ Email removal: '{cleaned}'")
    
    def test_normalize_whitespace(self):
        """Test whitespace normalization while preserving structure"""
        text = """
        First line
        
        Second line with extra spaces
        Third line
        """
        
        normalized = TextCleaner.normalize_whitespace(text)
        
        lines = normalized.split('\n')
        assert len(lines) == 3, "Should preserve paragraph structure"
        assert all(line.strip() for line in lines), "No empty lines should remain"
        print(f"✅ Whitespace normalization successful")


class TestNLPPipelineIntegration:
    """Integration tests for complete NLP pipeline"""
    
    def test_complete_pipeline(self):
        """Test complete NLP pipeline on a document"""
        
        # Simulate a financial document
        doc_content = b"""
        HDFC Bank Limited
        Quarterly Earnings Report - Q3 2024
        
        The bank reported strong earnings growth of 25% in the latest quarter.
        Revenue reached Rs. 50,000 crores with profit margins improving to 35%.
        
        Analyst consensus is bullish with target price of Rs. 2000.
        The company maintains regulatory compliance per RBI guidelines.
        
        Contact: investor@hdfcbank.com
        Website: https://www.hdfcbank.com
        """
        
        pipeline = NLPPipeline()
        result = pipeline.process_document(doc_content, "HDFC_Q3_2024.txt")
        
        # Verify all components ran
        assert result["status"] == "success", "Pipeline should complete successfully"
        assert result["cleaned_text"], "Should produce cleaned text"
        assert result["document_type"] in ["earnings_call", "unknown"], f"Got: {result['document_type']}"
        assert result["document_type_confidence"] >= 0.0, "Confidence should be non-negative"
        assert "entities" in result, "Should extract entities"
        assert "sentiment" in result, "Should analyze sentiment"
        
        # Verify entity extraction
        entities = result["entities"]
        assert isinstance(entities, dict), "Entities should be dictionary"
        assert "company" in entities, "Should have company field"
        
        # Verify sentiment analysis
        sentiment = result["sentiment"]
        assert isinstance(sentiment, dict), "Sentiment should be dictionary"
        assert "sentiment" in sentiment, "Should have sentiment score"
        assert "confidence" in sentiment, "Should have confidence"
        
        print(f"✅ Complete pipeline test passed")
        print(f"   Document type: {result['document_type']}")
        print(f"   Sentiment: {sentiment['sentiment']:.2f}")
        print(f"   Entities extracted: {sum(len(v) for v in entities.values() if isinstance(v, list))}")


if __name__ == "__main__":
    # Run tests manually
    print("=" * 60)
    print("NLP PIPELINE TEST SUITE")
    print("=" * 60)
    
    # Document Classification
    print("\n📋 DOCUMENT CLASSIFICATION TESTS")
    test_class = TestDocumentClassification()
    test_class.test_classify_earnings_call()
    test_class.test_classify_brokerage_report()
    test_class.test_classify_regulatory_filing()
    test_class.test_classify_news_article()
    
    # NER
    print("\n🏷️  NAMED ENTITY RECOGNITION TESTS")
    test_ner = TestNER()
    test_ner.test_extract_companies()
    test_ner.test_extract_dates()
    test_ner.test_extract_currency()
    test_ner.test_extract_percentage()
    test_ner.test_extract_sectors()
    
    # Sentiment
    print("\n😊 SENTIMENT ANALYSIS TESTS")
    test_sentiment = TestSentimentAnalysis()
    test_sentiment.test_positive_sentiment()
    test_sentiment.test_negative_sentiment()
    test_sentiment.test_neutral_sentiment()
    
    # Text Cleaning
    print("\n🧹 TEXT CLEANING TESTS")
    test_clean = TestTextCleaning()
    test_clean.test_clean_extra_whitespace()
    test_clean.test_remove_urls()
    test_clean.test_remove_emails()
    test_clean.test_normalize_whitespace()
    
    # Integration
    print("\n🔗 INTEGRATION TESTS")
    test_integration = TestNLPPipelineIntegration()
    test_integration.test_complete_pipeline()
    
    print("\n" + "=" * 60)
    print("✅ ALL NLP PIPELINE TESTS PASSED!")
    print("=" * 60)
