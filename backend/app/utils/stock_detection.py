"""Stock Symbol Detection Utility"""
import re
import logging
from typing import List, Set, Optional

logger = logging.getLogger(__name__)

# Common stock ticker symbols
COMMON_SYMBOLS = {
    # Tech
    'AAPL', 'MSFT', 'GOOGL', 'GOOG', 'META', 'AMZN', 'NVDA', 'TSLA', 'PYPL', 'INTC',
    # Finance
    'JPM', 'BAC', 'WFC', 'GS', 'BLK', 'PNC', 'TFC', 'RF', 'KEY', 'CFG',
    # Healthcare
    'JNJ', 'UNH', 'PFE', 'AbbV', 'CVS', 'MRK', 'ABT', 'THCO', 'LLY', 'ELV',
    # Energy
    'XOM', 'CVX', 'COP', 'SLB', 'EOG', 'MPC', 'VLO', 'PSX', 'HES', 'OXY',
    # Consumer
    'WMT', 'PG', 'KO', 'PEP', 'MCD', 'NKE', 'SBUX', 'CostCo', 'HD', 'LOW',
    # Automotive
    'F', 'GM', 'TSLA', 'HMC', 'NSANY', 'ALK', 'DAL', 'UAL', 'AAL', 'SAVE',
    # Indices/ETFs
    'SPY', 'QQQ', 'IWM', 'DIA', 'VOO', 'VTI', 'AGG', 'BND', 'TLT', 'GLD',
    # Common single letters (auto-detect with care)
    'F', 'T', 'M', 'C', 'IBM', 'TM', 'BA', 'MMM', 'AXP', 'CAT'
}

# Keywords that indicate stock-related queries
STOCK_KEYWORDS = {
    'stock', 'stocks', 'price', 'share', 'shares', 'trading', 'trade',
    'ticker', 'symbol', 'pe ratio', 'earnings', 'revenue', 'profit',
    'dividend', 'yield', 'portfolio', 'investment', 'bullish', 'bearish',
    'bullish', 'bearish', 'volatility', 'market cap', 'market',
    'bullish', 'bearish', 'fluctuation', '52-week', 'ipo', 'publicly traded',
    'stock market', 'wall street', 'nasdaq', 'nyse', 'compare', 'versus',
    'performance', 'valuation', 'beta', 'momentum', 'technical', 'analysis',
    'uptrend', 'downtrend', 'support', 'resistance', 'breakout', 'pullback',
    'publicly', 'equity', 'instrument', 'fintech', 'fin-tech'
}

# Company name to symbol mapping (common ones)
COMPANY_TO_SYMBOL = {
    'apple': 'AAPL',
    'microsoft': 'MSFT',
    'google': 'GOOGL',
    'alphabet': 'GOOGL',
    'amazon': 'AMZN',
    'meta': 'META',
    'facebook': 'META',
    'tesla': 'TSLA',
    'nvidia': 'NVDA',
    'intel': 'INTC',
    'paypal': 'PYPL',
    'jpmorgan': 'JPM',
    'bank of america': 'BAC',
    'wells fargo': 'WFC',
    'johnson & johnson': 'JNJ',
    'unitedhealth': 'UNH',
    'pfizer': 'PFE',
    'merck': 'MRK',
    'abbvie': 'ABBV',
    'exxon': 'XOM',
    'chevron': 'CVX',
    'walmart': 'WMT',
    'procter & gamble': 'PG',
    'coca cola': 'KO',
    'pepsi': 'PEP',
    'mcdonalds': 'MCD',
    'nike': 'NKE',
    'ford': 'F',
    'general motors': 'GM',
    'boeing': 'BA',
    'caterpillar': 'CAT',
    'ibm': 'IBM',
}


def is_stock_related_query(query: str) -> bool:
    """
    Detect if query is related to stocks
    
    Returns:
        True if query appears to be stock-related
    """
    query_lower = query.lower()
    
    # Check for stock keywords
    for keyword in STOCK_KEYWORDS:
        if keyword in query_lower:
            return True
    
    # Check for company names
    for company_name in COMPANY_TO_SYMBOL.keys():
        if company_name in query_lower:
            return True
    
    # Check for ticker symbols
    symbols = extract_stock_symbols(query)
    if symbols:
        return True
    
    return False


def extract_stock_symbols(query: str) -> List[str]:
    """
    Extract potential stock ticker symbols from query
    
    Returns:
        List of detected stock symbols
    """
    # Pattern: 1-5 uppercase letters, word boundaries
    pattern = r'\b([A-Z]{1,5})\b'
    potential_symbols = re.findall(pattern, query)
    
    # Filter out common words
    common_words = {
        'STOCK', 'PRICE', 'DATA', 'QUERY', 'HOW', 'WHAT', 'IS', 'THE', 'FOR',
        'AND', 'THIS', 'THAT', 'WITH', 'FROM', 'HAVE', 'BEEN', 'MORE', 'SOME',
        'JUST', 'THAN', 'ONLY', 'LIKE', 'OVER', 'ALSO', 'WHEN', 'WHICH', 'TIME',
        'ABOUT', 'AFTER', 'MUCH', 'THEN', 'THAN', 'COULD', 'WOULD', 'SHOULD',
        'WILL', 'YOUR', 'KNOW', 'THINK', 'GET', 'MAKE', 'WHERE', 'GOING'
    }
    
    filtered_symbols = []
    for symbol in potential_symbols:
        # Skip if it's a common word
        if symbol in common_words:
            continue
        
        # Add if it's a known symbol or not obviously a word
        if symbol in COMMON_SYMBOLS or len(symbol) == 1:
            filtered_symbols.append(symbol)
        elif symbol.isalpha() and len(symbol) in [2, 3, 4]:
            # Could be a valid symbol, check later with API
            filtered_symbols.append(symbol)
    
    # Remove duplicates and limit to 5
    return list(dict.fromkeys(filtered_symbols))[:5]


def extract_company_name_to_symbol(query: str) -> List[str]:
    """
    Extract company names from query and convert to symbols
    
    Returns:
        List of detected stock symbols from company names
    """
    query_lower = query.lower()
    symbols = []
    
    for company_name, symbol in COMPANY_TO_SYMBOL.items():
        if company_name in query_lower:
            symbols.append(symbol)
    
    return list(dict.fromkeys(symbols))[:5]  # Remove duplicates, limit to 5


def get_stock_symbols_from_query(query: str) -> List[str]:
    """
    Get all stock symbols from query using multiple detection methods
    
    Returns:
        Unique list of detected stock symbols
    """
    # Extract direct symbols
    direct_symbols = extract_stock_symbols(query)
    
    # Extract from company names
    company_symbols = extract_company_name_to_symbol(query)
    
    # Combine and deduplicate
    all_symbols = list(dict.fromkeys(direct_symbols + company_symbols))
    
    logger.info(f"🔍 Detected symbols: {all_symbols}")
    return all_symbols


def should_use_stock_endpoint(query: str) -> bool:
    """
    Determine if should route query to stock analysis endpoint
    
    Returns:
        True if should use stock endpoint instead of regular RAG
    """
    # Check if clearly stock-related
    if not is_stock_related_query(query):
        return False
    
    # Check if has stock symbols
    symbols = get_stock_symbols_from_query(query)
    if symbols:
        return True
    
    return False
