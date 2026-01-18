"""Stock Data Service - Integrates Alpha Vantage, and Key Statistics APIs"""
import logging
import os
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
import aiohttp
import asyncio

logger = logging.getLogger(__name__)


class StockDataService:
    """Fetches real stock data from multiple financial data providers"""
    
    def __init__(self):
        self.alpha_vantage_key = os.getenv('ALPHA_VANTAGE_API_KEY', 'demo')
        self.finnhub_key = os.getenv('FINANCE_API_KEY')
        self.key_stats_api = os.getenv('KEY_STATISTICS_API')
        
        # Base URLs
        self.alpha_vantage_url = "https://www.alphavantage.co/query"
        self.finnhub_url = "https://finnhub.io/api/v1"
        
        self.cache = {}
        self.cache_ttl = 3600  # 1 hour
        logger.info("✅ StockDataService initialized (Alpha Vantage as primary)")
    
    # ==================== ALPHA VANTAGE METHODS ====================
    
    async def get_stock_price_alpha_vantage(self, symbol: str) -> Optional[Dict]:
        """Get real-time stock price from Alpha Vantage"""
        try:
            if self.alpha_vantage_key == 'demo':
                logger.warning(f"⚠️ Using demo API key for Alpha Vantage. Get real key at https://www.alphavantage.co/")
                return self._generate_mock_stock_data(symbol)
            
            logger.info(f"📊 Fetching stock price for {symbol} from Alpha Vantage...")
            
            params = {
                "function": "GLOBAL_QUOTE",
                "symbol": symbol,
                "apikey": self.alpha_vantage_key
            }
            
            async with aiohttp.ClientSession() as session:
                async with session.get(self.alpha_vantage_url, params=params, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        quote = data.get("Global Quote", {})
                        
                        if quote:
                            return {
                                "symbol": symbol,
                                "price": float(quote.get("05. price", 0)),
                                "change": float(quote.get("09. change", 0)),
                                "change_percent": float(quote.get("10. change percent", "0").rstrip('%')),
                                "high": float(quote.get("03. high", 0)),
                                "low": float(quote.get("04. low", 0)),
                                "volume": int(quote.get("06. volume", 0)),
                                "timestamp": quote.get("07. latest trading day", datetime.now().isoformat()),
                                "source": "Alpha Vantage"
                            }
        except asyncio.TimeoutError:
            logger.warning(f"⏱️ Alpha Vantage timeout for {symbol}")
        except Exception as e:
            logger.warning(f"⚠️ Alpha Vantage error: {e}")
        
        return None
    
    async def get_stock_history_alpha_vantage(self, symbol: str, days: int = 365) -> Optional[Dict]:
        """Get historical stock data from Alpha Vantage"""
        try:
            if self.alpha_vantage_key == 'demo':
                logger.warning(f"⚠️ Using demo API key. Get real key at https://www.alphavantage.co/")
                return self._generate_mock_history(symbol, days)
            
            logger.info(f"📈 Fetching {days} days of history for {symbol} from Alpha Vantage...")
            
            # Use daily data
            params = {
                "function": "TIME_SERIES_DAILY",
                "symbol": symbol,
                "outputsize": "full",  # Get all data
                "apikey": self.alpha_vantage_key
            }
            
            async with aiohttp.ClientSession() as session:
                async with session.get(self.alpha_vantage_url, params=params, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        timeseries = data.get("Time Series (Daily)", {})
                        
                        if timeseries:
                            prices = []
                            dates = []
                            
                            # Get last N days
                            for date, values in list(timeseries.items())[-days:]:
                                dates.append(date)
                                prices.append(float(values.get("4. close", 0)))
                            
                            return {
                                "symbol": symbol,
                                "prices": list(reversed(prices)),
                                "dates": list(reversed(dates)),
                                "source": "Alpha Vantage",
                                "data_points": len(prices)
                            }
        except asyncio.TimeoutError:
            logger.warning(f"⏱️ Alpha Vantage timeout for {symbol} history")
        except Exception as e:
            logger.warning(f"⚠️ Alpha Vantage history error: {e}")
        
        return None
    
    # ==================== FINNHUB METHODS ====================
    
    async def get_stock_price_finnhub(self, symbol: str) -> Optional[Dict]:
        """Get real-time stock price from Finnhub"""
        try:
            if not self.finnhub_key or self.finnhub_key == 'your_finnhub_api_key_here':
                logger.info(f"ℹ️ Finnhub API key not configured. Get free key at https://finnhub.io/")
                return None
            
            logger.info(f"🔍 Fetching stock price for {symbol} from Finnhub...")
            
            url = f"{self.finnhub_url}/quote"
            params = {
                "symbol": symbol,
                "token": self.finnhub_key
            }
            
            async with aiohttp.ClientSession() as session:
                async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        
                        if data.get("c"):  # Check if price exists
                            return {
                                "symbol": symbol,
                                "price": data.get("c", 0),
                                "high": data.get("h", 0),
                                "low": data.get("l", 0),
                                "open": data.get("o", 0),
                                "previous_close": data.get("pc", 0),
                                "timestamp": data.get("t"),
                                "source": "Finnhub"
                            }
        except asyncio.TimeoutError:
            logger.warning(f"⏱️ Finnhub timeout for {symbol}")
        except Exception as e:
            logger.warning(f"⚠️ Finnhub error: {e}")
        
        return None
    
    async def get_company_profile_finnhub(self, symbol: str) -> Optional[Dict]:
        """Get company profile from Finnhub"""
        try:
            if not self.finnhub_key or self.finnhub_key == 'your_finnhub_api_key_here':
                return None
            
            logger.info(f"📋 Fetching company profile for {symbol} from Finnhub...")
            
            url = f"{self.finnhub_url}/stock/profile2"
            params = {
                "symbol": symbol,
                "token": self.finnhub_key
            }
            
            async with aiohttp.ClientSession() as session:
                async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        
                        return {
                            "symbol": symbol,
                            "company_name": data.get("name"),
                            "exchange": data.get("exchange"),
                            "industry": data.get("finnhubIndustry"),
                            "market_cap": data.get("marketCapitalization"),
                            "description": data.get("description"),
                            "website": data.get("weburl"),
                            "logo": data.get("logo"),
                            "source": "Finnhub"
                        }
        except asyncio.TimeoutError:
            logger.warning(f"⏱️ Finnhub timeout for {symbol} profile")
        except Exception as e:
            logger.warning(f"⚠️ Finnhub profile error: {e}")
        
        return None
    
    # ==================== KEY STATISTICS - DEPRECATED ====================
    # Note: KEY_STATISTICS_API is deprecated. All key statistics are now fetched via Finnhub
    
    async def get_key_statistics_aggregate(self, symbol: str) -> Optional[Dict]:
        """Get key statistics from Finnhub (KEY_STATISTICS_API deprecated)"""
        logger.info(f"📊 Getting key statistics for {symbol}...")
        
        # Use Finnhub company profile for advanced metrics
        finnhub_profile = await self.get_company_profile_finnhub(symbol)
        if finnhub_profile:
            logger.info(f"✅ Got company info from Finnhub")
            return finnhub_profile
        
        logger.warning(f"⚠️ No key statistics available for {symbol}")
        return None
    
    # ==================== AGGREGATE METHODS ====================
    
    async def get_stock_price(self, symbol: str) -> Optional[Dict]:
        """Get stock price - tries multiple providers (Alpha Vantage primary)"""
        logger.info(f"💹 Getting stock price for {symbol}...")
        
        # Try each provider in order of preference
        providers = [
            ("Alpha Vantage", self.get_stock_price_alpha_vantage),
            ("Finnhub", self.get_stock_price_finnhub),
        ]
        
        for provider_name, provider_func in providers:
            result = await provider_func(symbol)
            if result:
                logger.info(f"✅ Got price from {provider_name}")
                return result
        
        logger.warning(f"⚠️ All providers failed, returning mock data")
        return self._generate_mock_stock_data(symbol)
    
    async def get_stock_details(self, symbol: str) -> Optional[Dict]:
        """Get comprehensive stock details including key statistics"""
        logger.info(f"📊 Getting stock details for {symbol}...")
        
        # Get price
        price_data = await self.get_stock_price(symbol)
        
        # Try to get company profile
        profile = await self.get_company_profile_finnhub(symbol)
        
        # Try to get key statistics (tries KEY_STATISTICS_API first, then Alpha Vantage)
        stats = await self.get_key_statistics_aggregate(symbol)
        
        # Combine results
        if price_data:
            details = price_data.copy()
            if profile:
                details.update(profile)
            if stats:
                details.update(stats)
            return details
        
        return None
    
    # ==================== MOCK DATA GENERATORS ====================
    
    def _generate_mock_stock_data(self, symbol: str) -> Dict:
        """Generate realistic mock stock data"""
        logger.info(f"🎭 Generating mock stock data for {symbol}")
        
        # Generate realistic price based on symbol hash
        base_price = 50 + (hash(symbol) % 300)
        change = (hash(symbol) % 10 - 5) * 2  # -10 to +10
        
        return {
            "symbol": symbol,
            "price": base_price,
            "change": change,
            "change_percent": (change / base_price) * 100,
            "high": base_price * 1.02,
            "low": base_price * 0.98,
            "volume": int(5000000 + (hash(symbol) % 5000000)),
            "timestamp": datetime.now().isoformat(),
            "source": "Mock Data",
            "note": "Using mock data. Configure real API keys for live data."
        }
    
    def _generate_mock_history(self, symbol: str, days: int = 365) -> Dict:
        """Generate realistic mock historical data"""
        logger.info(f"📈 Generating mock history for {symbol}")
        
        prices = []
        dates = []
        base_price = 50 + (hash(symbol) % 300)
        current_price = base_price
        
        for i in range(days):
            # Random walk
            change = (hash(symbol + str(i)) % 10 - 5) * 0.01
            current_price = current_price * (1 + change)
            
            date = (datetime.now() - timedelta(days=days - i - 1)).strftime("%Y-%m-%d")
            dates.append(date)
            prices.append(round(current_price, 2))
        
        return {
            "symbol": symbol,
            "prices": prices,
            "dates": dates,
            "source": "Mock Data",
            "data_points": len(prices),
            "note": "Using mock data. Configure real API keys for live data."
        }


# Global instance
_stock_data_service: Optional[StockDataService] = None


def get_stock_data_service() -> StockDataService:
    """Get or create stock data service"""
    global _stock_data_service
    if _stock_data_service is None:
        _stock_data_service = StockDataService()
    return _stock_data_service
