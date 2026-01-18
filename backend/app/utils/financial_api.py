"""Financial data API integrations"""
import logging
from typing import Dict, List, Optional
import httpx
from datetime import datetime, timedelta
import json

logger = logging.getLogger(__name__)


class FinancialDataAPI:
    """Integration with financial data APIs"""
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize financial data API
        
        Args:
            api_key: API key for services like Alpha Vantage
        """
        self.api_key = api_key
        self.cache = {}  # Simple in-memory cache
        self.cache_ttl = 3600  # 1 hour
    
    async def get_stock_price(self, symbol: str) -> Optional[Dict]:
        """Get current stock price"""
        try:
            # Check cache
            cache_key = f"stock_{symbol}"
            if cache_key in self.cache:
                cached = self.cache[cache_key]
                if (datetime.now() - cached["timestamp"]).seconds < self.cache_ttl:
                    return cached["data"]
            
            # Mock data for demo
            price_data = {
                "symbol": symbol,
                "price": 150.25 + hash(symbol) % 100,
                "currency": "USD",
                "timestamp": datetime.now().isoformat(),
                "source": "demo_data"
            }
            
            # Cache result
            self.cache[cache_key] = {
                "data": price_data,
                "timestamp": datetime.now()
            }
            
            return price_data
        except Exception as e:
            logger.error(f"Stock price error: {e}")
            return None
    
    async def get_historical_prices(self, symbol: str, days: int = 365) -> Optional[List[Dict]]:
        """Get historical price data"""
        try:
            # Check cache
            cache_key = f"history_{symbol}_{days}"
            if cache_key in self.cache:
                cached = self.cache[cache_key]
                if (datetime.now() - cached["timestamp"]).seconds < self.cache_ttl:
                    return cached["data"]
            
            # Generate mock historical data
            prices = []
            base_date = datetime.now() - timedelta(days=days)
            base_price = 150.0 + (hash(symbol) % 100)
            
            for i in range(days):
                current_date = base_date + timedelta(days=i)
                # Simple random walk
                price_change = (hash(f"{symbol}_{i}") % 100 - 50) / 1000
                current_price = base_price * (1 + price_change)
                
                prices.append({
                    "date": current_date.strftime("%Y-%m-%d"),
                    "open": current_price * 0.99,
                    "high": current_price * 1.02,
                    "low": current_price * 0.98,
                    "close": current_price,
                    "volume": 1000000 + (hash(f"{symbol}_{i}") % 4000000)
                })
            
            # Cache result
            self.cache[cache_key] = {
                "data": prices,
                "timestamp": datetime.now()
            }
            
            return prices
        except Exception as e:
            logger.error(f"Historical prices error: {e}")
            return None
    
    async def get_company_info(self, symbol: str) -> Optional[Dict]:
        """Get company information"""
        try:
            # Mock company data
            company_data = {
                "symbol": symbol,
                "name": f"{symbol} Corp",
                "sector": "Financial Services",
                "industry": "Banking",
                "market_cap": "500B USD",
                "pe_ratio": 12.5,
                "dividend_yield": 2.5,
                "description": f"Information about {symbol}"
            }
            
            return company_data
        except Exception as e:
            logger.error(f"Company info error: {e}")
            return None
    
    async def search_companies(self, query: str) -> Optional[List[Dict]]:
        """Search for companies by name or symbol"""
        try:
            # Mock search results
            results = [
                {
                    "symbol": "HDFC",
                    "name": "HDFC Bank Limited",
                    "exchange": "NSE"
                },
                {
                    "symbol": "INFY",
                    "name": "Infosys Limited",
                    "exchange": "NSE"
                },
                {
                    "symbol": "TCS",
                    "name": "Tata Consultancy Services",
                    "exchange": "NSE"
                }
            ]
            
            # Filter based on query
            filtered = [r for r in results if query.lower() in r["name"].lower()]
            return filtered if filtered else results[:2]
        except Exception as e:
            logger.error(f"Search error: {e}")
            return None
    
    async def get_market_indices(self) -> Optional[Dict]:
        """Get major market indices"""
        try:
            indices = {
                "nifty50": {
                    "value": 21500.50,
                    "change": 125.75,
                    "change_percent": 0.59,
                    "timestamp": datetime.now().isoformat()
                },
                "sensex": {
                    "value": 71250.25,
                    "change": 450.50,
                    "change_percent": 0.64,
                    "timestamp": datetime.now().isoformat()
                },
                "niftybank": {
                    "value": 49800.00,
                    "change": 250.00,
                    "change_percent": 0.50,
                    "timestamp": datetime.now().isoformat()
                }
            }
            return indices
        except Exception as e:
            logger.error(f"Market indices error: {e}")
            return None
    
    async def get_financial_news(self, symbol: Optional[str] = None) -> Optional[List[Dict]]:
        """Get financial news"""
        try:
            # Mock news data
            news = [
                {
                    "headline": f"Market Update: Strong gains in {symbol or 'markets'} today",
                    "source": "Financial Times",
                    "timestamp": datetime.now().isoformat(),
                    "url": "https://example.com/news1",
                    "sentiment": "positive"
                },
                {
                    "headline": f"{symbol or 'Banking'} sector shows resilience amid RBI policy",
                    "source": "Economic Times",
                    "timestamp": (datetime.now() - timedelta(hours=2)).isoformat(),
                    "url": "https://example.com/news2",
                    "sentiment": "positive"
                },
                {
                    "headline": "Regulatory changes impact financial institutions",
                    "source": "Mint",
                    "timestamp": (datetime.now() - timedelta(hours=4)).isoformat(),
                    "url": "https://example.com/news3",
                    "sentiment": "neutral"
                }
            ]
            
            return news
        except Exception as e:
            logger.error(f"News retrieval error: {e}")
            return None


class RealTimeMarketData:
    """Real-time market data streaming"""
    
    def __init__(self):
        self.subscriptions = {}  # Dict of symbol -> callback
        self.last_prices = {}  # Cache of last prices
    
    async def subscribe(self, symbol: str, callback) -> bool:
        """Subscribe to real-time price updates"""
        try:
            self.subscriptions[symbol] = callback
            logger.info(f"Subscribed to {symbol}")
            return True
        except Exception as e:
            logger.error(f"Subscription error: {e}")
            return False
    
    async def unsubscribe(self, symbol: str) -> bool:
        """Unsubscribe from price updates"""
        try:
            if symbol in self.subscriptions:
                del self.subscriptions[symbol]
                logger.info(f"Unsubscribed from {symbol}")
            return True
        except Exception as e:
            logger.error(f"Unsubscription error: {e}")
            return False
    
    async def publish_price_update(self, symbol: str, price: float, timestamp: datetime):
        """Publish price update to subscribers"""
        try:
            self.last_prices[symbol] = {
                "price": price,
                "timestamp": timestamp
            }
            
            if symbol in self.subscriptions:
                callback = self.subscriptions[symbol]
                await callback({
                    "symbol": symbol,
                    "price": price,
                    "timestamp": timestamp.isoformat()
                })
        except Exception as e:
            logger.error(f"Publish error: {e}")
