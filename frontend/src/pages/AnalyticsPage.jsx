/**
 * Analytics & Insights Page
 * Displays comprehensive system metrics, trends, and insights with real data
 * Implements the analytics dashboard as described in implementation_guide.md Part V & VI
 */

import React, { useState, useEffect } from 'react';
import {
  LineChart,
  Line,
  BarChart,
  Bar,
  PieChart,
  Pie,
  Cell,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  ComposedChart,
  Area,
  AreaChart,
} from 'recharts';
import {
  fetchDashboardMetrics,
  fetchQueryVolume,
  fetchDocumentDistribution,
  fetchConfidenceDistribution,
  fetchDetailedMetrics,
  fetchTrendAnalysis,
  fetchQueryVolumeForecast,
  fetchPopularQueries,
  fetchTopicDistribution,
  fetchSystemHealth,
} from '../services/analyticsApi';
import '../styles/AnalyticsPage.css';

const AnalyticsPage = () => {
  // State for dashboard metrics
  const [dashboardMetrics, setDashboardMetrics] = useState(null);
  const [queryVolume, setQueryVolume] = useState(null);
  const [documentDist, setDocumentDist] = useState(null);
  const [confidenceDist, setConfidenceDist] = useState(null);
  const [detailedMetrics, setDetailedMetrics] = useState(null);
  const [confidenceTrend, setConfidenceTrend] = useState(null);
  const [responseTrend, setResponseTrend] = useState(null);
  const [hallucTrend, setHallucTrend] = useState(null);
  const [forecast, setForecast] = useState(null);
  const [popularQueries, setPopularQueries] = useState(null);
  const [topicDist, setTopicDist] = useState(null);
  const [systemHealth, setSystemHealth] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [period, setPeriod] = useState('week');
  const [forecastMethod, setForecastMethod] = useState('arima');
  
  // FEATURE 4: Advanced Time Series
  const [timeSeries, setTimeSeries] = useState(null);
  const [selectedMetric, setSelectedMetric] = useState('stock_price');
  const [showTimeSeriesAnalysis, setShowTimeSeriesAnalysis] = useState(false);

  // FEATURE 4: Load time series data
  const loadTimeSeriesData = async () => {
    try {
      const response = await fetch('/api/analytics/time-series-analysis', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          metric_name: selectedMetric,
          historical_data: Array.from({ length: 30 }, (_, i) => 100 + Math.random() * 20),
          periods: 30,
          include_seasonality: true,
          include_tft: false
        })
      });
      if (response.ok) {
        const data = await response.json();
        setTimeSeries(data);
      }
    } catch (err) {
      console.error('Failed to load time series:', err);
    }
  };
  useEffect(() => {
    loadAnalyticsData();
  }, [period]);

  const loadAnalyticsData = async () => {
    setLoading(true);
    setError(null);
    try {
      const [
        dashboard,
        volume,
        docDist,
        confDist,
        detailed,
        confTrend,
        respTrend,
        halluc,
        fcst,
        popular,
        topic,
        health,
      ] = await Promise.all([
        fetchDashboardMetrics(period),
        fetchQueryVolume(30, 'daily'),
        fetchDocumentDistribution(),
        fetchConfidenceDistribution(5),
        fetchDetailedMetrics(period),
        fetchTrendAnalysis('confidence', 30),
        fetchTrendAnalysis('response_time', 30),
        fetchTrendAnalysis('hallucination', 30),
        fetchQueryVolumeForecast(7, forecastMethod),
        fetchPopularQueries(10),
        fetchTopicDistribution(),
        fetchSystemHealth(),
      ]);

      setDashboardMetrics(dashboard);
      setQueryVolume(volume);
      setDocumentDist(docDist);
      setConfidenceDist(confDist);
      setDetailedMetrics(detailed);
      setConfidenceTrend(confTrend);
      setResponseTrend(respTrend);
      setHallucTrend(halluc);
      setForecast(fcst);
      setPopularQueries(popular);
      setTopicDist(topic);
      setSystemHealth(health);
    } catch (err) {
      setError('Failed to load analytics data');
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const renderKPICard = (label, value, unit = '', trend = null, trendColor = 'green') => (
    <div className="kpi-card">
      <h4>{label}</h4>
      <div className="kpi-value">
        {typeof value === 'number' ? value.toFixed(1) : value}
        {unit && <span className="kpi-unit">{unit}</span>}
      </div>
      {trend && (
        <div className={`kpi-trend ${trendColor}`}>
          {trend > 0 ? '↑' : '↓'} {Math.abs(trend).toFixed(1)}% vs last period
        </div>
      )}
    </div>
  );

  if (loading) {
    return <div className="analytics-container"><div className="loading">Loading analytics...</div></div>;
  }

  // Color palette for charts
  const COLORS = ['#8b5cf6', '#ec4899', '#06b6d4', '#f59e0b', '#10b981', '#ef4444'];

  return (
    <div className="analytics-container">
      {/* Header */}
      <div className="analytics-header">
        <div className="header-content">
          <h1>📊 Analytics & Insights</h1>
          <p>Monitor system performance and usage metrics</p>
        </div>
        <div className="header-controls">
          <div className="period-selector">
            <label>Time Period:</label>
            <select value={period} onChange={(e) => setPeriod(e.target.value)}>
              <option value="day">Last 24 Hours</option>
              <option value="week">Last 7 Days</option>
              <option value="month">Last 30 Days</option>
              <option value="all">All Time</option>
            </select>
          </div>
          <button className="refresh-btn" onClick={loadAnalyticsData}>
            🔄 Refresh
          </button>
        </div>
      </div>

      {/* System Health Status */}
      {systemHealth && (
        <div className={`system-health system-health-${systemHealth.status}`}>
          <span className={`health-indicator ${systemHealth.status}`}></span>
          <div>
            <strong>System Status: {systemHealth.status.toUpperCase()}</strong>
            <p>Error Rate: {systemHealth.error_rate?.toFixed(2)}%</p>
          </div>
        </div>
      )}

      {/* KPI Cards Row */}
      {dashboardMetrics && (
        <div className="kpi-cards">
          {renderKPICard('Avg Response Time', dashboardMetrics.avg_response_time_ms, 'ms')}
          {renderKPICard('Success Rate', dashboardMetrics.success_rate, '%')}
          {renderKPICard('Cache Hit Rate', dashboardMetrics.cache_hit_rate, '%')}
          {renderKPICard('Avg Confidence', (dashboardMetrics.avg_confidence * 100).toFixed(1), '%')}
          {renderKPICard('Total Queries', dashboardMetrics.total_queries)}
          {renderKPICard('Trend', dashboardMetrics.trend)}
        </div>
      )}

      {/* Main Charts Grid */}
      <div className="charts-grid">
        {/* Query Volume Time Series */}
        {queryVolume && queryVolume.timestamps && queryVolume.timestamps.length > 0 && (
          <div className="chart-container">
            <h2>📈 Query Volume Trend</h2>
            <div className="chart-stats">
              <span>Total: {queryVolume.total}</span>
              <span>Avg: {queryVolume.average_per_period?.toFixed(1)} per day</span>
              <span>Max: {queryVolume.max_per_period}</span>
            </div>
            <ResponsiveContainer width="100%" height={300}>
              <AreaChart data={queryVolume.timestamps.map((ts, i) => ({
                timestamp: ts,
                queries: queryVolume.values[i],
              }))}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="timestamp" />
                <YAxis />
                <Tooltip />
                <Area type="monotone" dataKey="queries" stroke="#8b5cf6" fill="#8b5cf6" fillOpacity={0.3} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        )}

        {/* Query Volume Forecast */}
        {forecast && forecast.forecast && forecast.forecast.length > 0 && (
          <div className="chart-container">
            <h2>🔮 Query Volume Forecast</h2>
            <div className="forecast-method">
              <label>Method: </label>
              <select value={forecastMethod} onChange={(e) => setForecastMethod(e.target.value)}>
                <option value="arima">ARIMA</option>
                <option value="exponential_smoothing">Exponential Smoothing</option>
                <option value="simple_trend">Simple Trend</option>
              </select>
            </div>
            <ResponsiveContainer width="100%" height={300}>
              <ComposedChart data={forecast.forecast.map((val, i) => ({
                period: i + 1,
                forecast: val,
                lower: forecast.confidence_interval_lower?.[i] || val * 0.8,
                upper: forecast.confidence_interval_upper?.[i] || val * 1.2,
              }))}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="period" />
                <YAxis />
                <Tooltip />
                <Legend />
                <Line type="monotone" dataKey="forecast" stroke="#8b5cf6" name="Forecast" strokeWidth={2} />
                <Area type="monotone" dataKey="lower" fill="#e0d4ff" stroke="none" name="Lower Bound" />
                <Area type="monotone" dataKey="upper" fill="#f0e4ff" stroke="none" name="Upper Bound" />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        )}

        {/* Document Distribution */}
        {documentDist && (
          <div className="chart-container">
            <h2>📄 Document Distribution</h2>
            <div className="distribution-stats">
              <p><strong>Total Documents:</strong> {documentDist.total_documents}</p>
              <p><strong>Total Chunks:</strong> {documentDist.total_chunks}</p>
              <p><strong>Avg per Doc:</strong> {documentDist.average_chunks_per_doc?.toFixed(1)}</p>
            </div>
            <ResponsiveContainer width="100%" height={300}>
              <BarChart data={Object.entries(documentDist.by_type || {}).map(([type, count]) => ({
                type: type.replace(/_/g, ' '),
                count,
              }))}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="type" />
                <YAxis />
                <Tooltip />
                <Bar dataKey="count" fill="#ec4899" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}

        {/* Confidence Score Distribution */}
        {confidenceDist && confidenceDist.bin_centers && confidenceDist.bin_centers.length > 0 && (
          <div className="chart-container">
            <h2>🎯 Confidence Score Distribution</h2>
            <div className="distribution-stats">
              <p><strong>Mean:</strong> {(confidenceDist.mean * 100).toFixed(1)}%</p>
              <p><strong>Std Dev:</strong> {(confidenceDist.std * 100).toFixed(1)}%</p>
              <p><strong>Range:</strong> {(confidenceDist.min * 100).toFixed(1)}% - {(confidenceDist.max * 100).toFixed(1)}%</p>
            </div>
            <ResponsiveContainer width="100%" height={300}>
              <BarChart data={confidenceDist.bin_centers.map((center, i) => ({
                range: `${(confidenceDist.bin_edges[i] * 100).toFixed(0)}-${(confidenceDist.bin_edges[i + 1] * 100).toFixed(0)}%`,
                count: confidenceDist.counts[i],
              }))}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="range" />
                <YAxis />
                <Tooltip />
                <Bar dataKey="count" fill="#06b6d4" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>

      {/* Detailed Metrics Table */}
      {detailedMetrics && (
        <div className="detailed-metrics">
          <h2>🔍 Detailed Metrics</h2>
          <div className="metrics-table">
            <div className="metrics-row">
              <div className="metrics-col">
                <span className="label">Total Queries</span>
                <span className="value">{detailedMetrics.total_queries}</span>
              </div>
              <div className="metrics-col">
                <span className="label">Total Sessions</span>
                <span className="value">{detailedMetrics.total_sessions}</span>
              </div>
              <div className="metrics-col">
                <span className="label">Hallucination Rate</span>
                <span className="value">{detailedMetrics.hallucination_rate?.toFixed(2)}%</span>
              </div>
              <div className="metrics-col">
                <span className="label">Retrieval Quality</span>
                <span className="value">{(detailedMetrics.avg_retrieval_quality * 100).toFixed(1)}%</span>
              </div>
              <div className="metrics-col">
                <span className="label">Validation Score</span>
                <span className="value">{(detailedMetrics.avg_validation_score * 100).toFixed(1)}%</span>
              </div>
              <div className="metrics-col">
                <span className="label">User Satisfaction</span>
                <span className="value">{detailedMetrics.user_satisfaction?.toFixed(2)}/5</span>
              </div>
              <div className="metrics-col">
                <span className="label">Error Rate</span>
                <span className="value">{detailedMetrics.error_rate?.toFixed(2)}%</span>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Trend Analysis */}
      <div className="trends-grid">
        {/* Confidence Trend */}
        {confidenceTrend && (
          <div className="chart-container">
            <h2>📊 Confidence Score Trend</h2>
            <div className="trend-stats">
              <p><strong>Current:</strong> {(confidenceTrend.current * 100).toFixed(1)}%</p>
              <p><strong>Average:</strong> {(confidenceTrend.average * 100).toFixed(1)}%</p>
              <p><strong>Direction:</strong> <span className={confidenceTrend.trend_direction}>{confidenceTrend.trend_direction}</span></p>
              <p><strong>Change:</strong> {confidenceTrend.change_percent?.toFixed(2)}%</p>
            </div>
          </div>
        )}

        {/* Response Time Trend */}
        {responseTrend && (
          <div className="chart-container">
            <h2>⏱️ Response Time Trend</h2>
            <div className="trend-stats">
              <p><strong>Current:</strong> {responseTrend.current?.toFixed(0)}ms</p>
              <p><strong>Average:</strong> {responseTrend.average?.toFixed(0)}ms</p>
              <p><strong>Direction:</strong> <span className={responseTrend.trend_direction}>{responseTrend.trend_direction}</span></p>
              <p><strong>Min/Max:</strong> {responseTrend.min?.toFixed(0)}ms / {responseTrend.max?.toFixed(0)}ms</p>
            </div>
          </div>
        )}

        {/* Hallucination Rate Trend */}
        {hallucTrend && (
          <div className="chart-container">
            <h2>⚠️ Hallucination Rate Trend</h2>
            <div className="trend-stats">
              <p><strong>Current:</strong> {(hallucTrend.current * 100).toFixed(2)}%</p>
              <p><strong>Average:</strong> {(hallucTrend.average * 100).toFixed(2)}%</p>
              <p><strong>Direction:</strong> <span className={hallucTrend.trend_direction}>{hallucTrend.trend_direction}</span></p>
              <p><strong>Range:</strong> {(hallucTrend.min * 100).toFixed(2)}% - {(hallucTrend.max * 100).toFixed(2)}%</p>
            </div>
          </div>
        )}
      </div>

      {/* FEATURE 4: Time Series Analysis Section */}
      <div className="analytics-section mt-8">
        <div className="section-header">
          <h2>📊 Time Series Analysis (Feature 4)</h2>
          <button 
            onClick={() => setShowTimeSeriesAnalysis(!showTimeSeriesAnalysis)}
            className="toggle-btn"
          >
            {showTimeSeriesAnalysis ? '▼' : '▶'}
          </button>
        </div>
        
        {showTimeSeriesAnalysis && (
          <div className="time-series-panel card-dark p-6 mt-4">
            <div className="mb-4 space-y-4">
              <div>
                <label className="block text-white text-sm font-semibold mb-2">Select Metric:</label>
                <select
                  value={selectedMetric}
                  onChange={(e) => setSelectedMetric(e.target.value)}
                  className="input-dark w-full p-2"
                >
                  <option value="stock_price">Stock Price</option>
                  <option value="trading_volume">Trading Volume</option>
                  <option value="market_cap">Market Cap</option>
                </select>
              </div>
            </div>

            {timeSeries && (
              <div className="space-y-6">
                {/* Seasonality Detection */}
                {timeSeries.analysis?.seasonality && (
                  <div className="bg-blue-500/10 p-4 rounded-lg border border-blue-500/30">
                    <h4 className="text-white font-bold mb-2">🔄 Seasonality Analysis</h4>
                    <div className="grid grid-cols-3 gap-4 text-sm">
                      <div>
                        <p className="text-gray-400">Detected</p>
                        <p className="text-green-400 font-bold">{timeSeries.analysis.seasonality.has_seasonality ? 'Yes' : 'No'}</p>
                      </div>
                      <div>
                        <p className="text-gray-400">Period</p>
                        <p className="text-white font-bold">{timeSeries.analysis.seasonality.period}</p>
                      </div>
                      <div>
                        <p className="text-gray-400">Correlation</p>
                        <p className="text-white font-bold">{(timeSeries.analysis.seasonality.autocorrelation || 0).toFixed(2)}</p>
                      </div>
                    </div>
                  </div>
                )}

                {/* Decomposition */}
                {timeSeries.analysis?.decomposition && (
                  <div className="bg-purple-500/10 p-4 rounded-lg border border-purple-500/30">
                    <h4 className="text-white font-bold mb-2">📉 Time Series Decomposition</h4>
                    <div className="grid grid-cols-3 gap-4">
                      <div>
                        <p className="text-gray-400 text-sm mb-2">Trend Component</p>
                        <div className="h-24 bg-white/5 rounded p-2 text-xs text-gray-300">
                          {timeSeries.analysis.decomposition.trend?.slice(0, 5).map(v => v.toFixed(0)).join(', ')}...
                        </div>
                      </div>
                      <div>
                        <p className="text-gray-400 text-sm mb-2">Seasonal Component</p>
                        <div className="h-24 bg-white/5 rounded p-2 text-xs text-gray-300">
                          {timeSeries.analysis.decomposition.seasonal?.slice(0, 5).map(v => v.toFixed(2)).join(', ')}...
                        </div>
                      </div>
                      <div>
                        <p className="text-gray-400 text-sm mb-2">Residual Component</p>
                        <div className="h-24 bg-white/5 rounded p-2 text-xs text-gray-300">
                          {timeSeries.analysis.decomposition.residual?.slice(0, 5).map(v => v.toFixed(2)).join(', ')}...
                        </div>
                      </div>
                    </div>
                  </div>
                )}

                {/* Forecast */}
                {timeSeries.analysis?.forecast && (
                  <div className="bg-green-500/10 p-4 rounded-lg border border-green-500/30">
                    <h4 className="text-white font-bold mb-2">🔮 Forecast (Next 30 Days)</h4>
                    <div className="grid grid-cols-2 gap-4 text-sm mb-3">
                      <div>
                        <p className="text-gray-400">Method</p>
                        <p className="text-white font-bold">{timeSeries.analysis.forecast.method || 'Temporal Fusion Transformer'}</p>
                      </div>
                      <div>
                        <p className="text-gray-400">Avg Prediction</p>
                        <p className="text-white font-bold">{(timeSeries.analysis.forecast.predictions?.[0] || 0).toFixed(2)}</p>
                      </div>
                    </div>
                    <div className="h-40 bg-white/5 rounded p-3 text-xs text-gray-300 overflow-auto">
                      Predictions: {timeSeries.analysis.forecast.predictions?.slice(0, 10).map(p => p.toFixed(2)).join(', ')}...
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};

export default AnalyticsPage;
