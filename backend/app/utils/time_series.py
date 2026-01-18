"""Time series analysis and forecasting module"""
import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import json

logger = logging.getLogger(__name__)

# Try to import forecasting libraries
try:
    from prophet import Prophet  # type: ignore
    HAS_PROPHET = True
except ImportError:
    HAS_PROPHET = False
    logger.warning("Prophet not installed. Install with: pip install prophet")

try:
    from statsmodels.tsa.arima.model import ARIMA  # type: ignore
    HAS_ARIMA = True
except ImportError:
    HAS_ARIMA = False
    logger.warning("ARIMA not installed. Install with: pip install statsmodels")


class TimeSeriesForecaster:
    """Forecast financial time series using Prophet and ARIMA"""
    
    def __init__(self):
        self.has_prophet = HAS_PROPHET
        self.has_arima = HAS_ARIMA
    
    def prepare_data(self, prices: List[Dict], date_column: str = "date", 
                    value_column: str = "close") -> pd.DataFrame:
        """
        Prepare data for forecasting
        
        Args:
            prices: List of price dictionaries
            date_column: Name of date column
            value_column: Name of value column
            
        Returns:
            DataFrame with ds (date) and y (value) columns
        """
        df = pd.DataFrame(prices)
        df[date_column] = pd.to_datetime(df[date_column])
        df = df.sort_values(date_column)
        
        # Rename for Prophet compatibility
        df_prophet = df.rename(columns={
            date_column: 'ds',
            value_column: 'y'
        })
        
        return df_prophet[['ds', 'y']]  # type: ignore
    
    def forecast_prophet(self, df: pd.DataFrame, periods: int = 30) -> Dict:
        """
        Forecast using Facebook Prophet
        
        Args:
            df: DataFrame with 'ds' and 'y' columns
            periods: Number of periods to forecast
            
        Returns:
            Dictionary with forecast data
        """
        if not self.has_prophet:
            return {"error": "Prophet not installed"}
        
        try:
            model = Prophet(  # type: ignore
                yearly_seasonality=True,
                weekly_seasonality=True,
                daily_seasonality=False,
                interval_width=0.95
            )
            model.fit(df)
            
            # Make forecast
            future = model.make_future_dataframe(periods=periods)
            forecast = model.predict(future)
            
            # Extract results
            results = {
                "method": "Prophet",
                "forecast_dates": forecast['ds'].dt.strftime('%Y-%m-%d').tolist(),
                "forecast_values": forecast['yhat'].tolist(),
                "lower_bound": forecast['yhat_lower'].tolist(),
                "upper_bound": forecast['yhat_upper'].tolist(),
                "trend": forecast['trend'].tolist(),
                "success": True
            }
            
            logger.info(f"Prophet forecast completed for {periods} periods")
            return results
            
        except Exception as e:
            logger.error(f"Prophet forecast error: {e}")
            return {"error": str(e), "success": False}
    
    def forecast_arima(self, df: pd.DataFrame, periods: int = 30,
                      order: Tuple = (1, 1, 1)) -> Dict:
        """
        Forecast using ARIMA
        
        Args:
            df: DataFrame with 'ds' and 'y' columns
            periods: Number of periods to forecast
            order: ARIMA order (p, d, q)
            
        Returns:
            Dictionary with forecast data
        """
        if not self.has_arima:
            return {"error": "ARIMA not installed"}
        
        try:
            # Fit ARIMA model
            model = ARIMA(df['y'], order=order)  # type: ignore
            results = model.fit()
            
            # Make forecast
            forecast = results.get_forecast(steps=periods)
            forecast_df = forecast.conf_int(alpha=0.05)
            
            # Generate forecast dates
            last_date = df['ds'].iloc[-1]
            forecast_dates = [
                (last_date + timedelta(days=i)).strftime('%Y-%m-%d')
                for i in range(1, periods + 1)
            ]
            
            output = {
                "method": "ARIMA",
                "order": order,
                "forecast_dates": forecast_dates,
                "forecast_values": forecast.predicted_mean.tolist(),
                "lower_bound": forecast_df.iloc[:, 0].tolist(),
                "upper_bound": forecast_df.iloc[:, 1].tolist(),
                "aic": results.aic,
                "bic": results.bic,
                "success": True
            }
            
            logger.info(f"ARIMA forecast completed for {periods} periods")
            return output
            
        except Exception as e:
            logger.error(f"ARIMA forecast error: {e}")
            return {"error": str(e), "success": False}
    
    def analyze_trend(self, df: pd.DataFrame) -> Dict:
        """
        Analyze price trends
        
        Returns:
            Dictionary with trend analysis
        """
        try:
            values = df['y'].values
            
            # Calculate returns
            returns = np.diff(values) / values[:-1]  # type: ignore
            
            # Trend direction
            if len(returns) > 0:
                avg_return = np.mean(returns)
                trend_direction = "up" if avg_return > 0 else "down"
            else:
                avg_return = 0
                trend_direction = "neutral"
            
            # Volatility
            volatility = np.std(returns) if len(returns) > 0 else 0
            
            # Moving averages
            ma_20 = df['y'].rolling(window=20).mean().iloc[-1] if len(df) >= 20 else df['y'].iloc[-1]  # type: ignore
            ma_50 = df['y'].rolling(window=50).mean().iloc[-1] if len(df) >= 50 else df['y'].iloc[-1]  # type: ignore
            
            return {
                "current_price": float(values[-1]),
                "previous_price": float(values[-2]) if len(values) > 1 else values[-1],
                "price_change": float(values[-1] - values[-2]) if len(values) > 1 else 0,
                "price_change_pct": float((values[-1] / values[-2] - 1) * 100) if len(values) > 1 else 0,
                "trend_direction": trend_direction,
                "average_return": float(avg_return),
                "volatility": float(volatility),
                "ma_20": float(ma_20),
                "ma_50": float(ma_50),
                "high_52w": float(np.max(values[-260:])) if len(values) >= 260 else float(np.max(values)),  # type: ignore
                "low_52w": float(np.min(values[-260:])) if len(values) >= 260 else float(np.min(values)),  # type: ignore
                "success": True
            }
        except Exception as e:
            logger.error(f"Trend analysis error: {e}")
            return {"error": str(e), "success": False}


class MarketDataAnalyzer:
    """Analyze market data and generate insights"""
    
    @staticmethod
    def analyze_sector_performance(sector_data: List[Dict]) -> Dict:
        """Analyze sector performance"""
        try:
            df = pd.DataFrame(sector_data)
            
            if df.empty:
                return {"error": "No data", "success": False}
            
            # Calculate metrics
            avg_return = df['return'].mean() if 'return' in df.columns else 0
            volatility = df['return'].std() if 'return' in df.columns else 0
            top_stock = df.nlargest(1, 'return')[['symbol', 'return']].to_dict('records')  # type: ignore
            bottom_stock = df.nsmallest(1, 'return')[['symbol', 'return']].to_dict('records')  # type: ignore
            
            return {
                "avg_return": float(avg_return),
                "volatility": float(volatility),
                "top_stock": top_stock[0] if top_stock else None,
                "bottom_stock": bottom_stock[0] if bottom_stock else None,
                "stock_count": len(df),
                "success": True
            }
        except Exception as e:
            logger.error(f"Sector analysis error: {e}")
            return {"error": str(e), "success": False}
    
    @staticmethod
    def calculate_correlation(price_data_1: List[float], 
                            price_data_2: List[float]) -> float:
        """Calculate correlation between two price series"""
        try:
            arr1 = np.array(price_data_1)
            arr2 = np.array(price_data_2)
            
            if len(arr1) != len(arr2):
                # Align to shorter length
                min_len = min(len(arr1), len(arr2))
                arr1 = arr1[-min_len:]
                arr2 = arr2[-min_len:]
            
            correlation = np.corrcoef(arr1, arr2)[0, 1]
            return float(correlation) if not np.isnan(correlation) else 0.0
        except Exception as e:
            logger.error(f"Correlation error: {e}")
            return 0.0


# Mock data generator for demo
class MockMarketDataGenerator:
    """Generate realistic mock market data for demo"""
    
    @staticmethod
    def generate_price_series(
        initial_price: float = 100,
        days: int = 365,
        volatility: float = 0.02,
        trend: float = 0.0001
    ) -> List[Dict]:
        """Generate mock price series"""
        prices = []
        current_price = initial_price
        base_date = datetime.now() - timedelta(days=days)
        
        for i in range(days):
            # Random walk with drift
            change = np.random.normal(trend, volatility)
            current_price = current_price * (1 + change)
            
            prices.append({
                "date": (base_date + timedelta(days=i)).isoformat(),
                "open": current_price * (1 - np.random.uniform(0.001, 0.005)),
                "high": current_price * (1 + np.random.uniform(0.001, 0.005)),
                "low": current_price * (1 - np.random.uniform(0.001, 0.005)),
                "close": current_price,
                "volume": int(np.random.uniform(1000000, 5000000))
            })
        
        return prices
    
    @staticmethod
    def generate_forecast_data(
        current_price: float = 100,
        periods: int = 30,
        trend: str = "up"
    ) -> List[Dict]:
        """Generate mock forecast data"""
        forecast = []
        price = current_price
        
        # Trend direction
        trend_factor = 1.001 if trend == "up" else 0.999 if trend == "down" else 1.0
        volatility = 0.015
        
        for i in range(periods):
            change = np.random.normal(0.0001 * (trend_factor - 1), volatility)
            price = price * (1 + change)
            
            forecast.append({
                "date": (datetime.now() + timedelta(days=i)).isoformat(),
                "forecast": price,
                "lower_bound": price * 0.95,
                "upper_bound": price * 1.05,
                "confidence": 0.8 - (i / periods) * 0.3  # Decrease with forecast horizon
            })
        
        return forecast
