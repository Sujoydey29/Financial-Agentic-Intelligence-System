/**
 * Analytics API Service
 * Client-side service for fetching analytics and metrics from backend
 * Implements real data visualization based on actual system metrics
 */

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';

/**
 * Fetch dashboard metrics for KPI display
 * @param {string} period - 'day', 'week', 'month', or 'all'
 * @returns {Promise<Object>} Dashboard metrics
 */
export const fetchDashboardMetrics = async (period = 'week') => {
  try {
    const response = await fetch(`${API_BASE_URL}/api/analytics/dashboard?period=${period}`, {
      headers: {
        'Authorization': `Bearer ${localStorage.getItem('token')}`,
      },
    });
    if (!response.ok) throw new Error('Failed to fetch dashboard metrics');
    return await response.json();
  } catch (error) {
    console.error('Error fetching dashboard metrics:', error);
    return null;
  }
};

/**
 * Fetch query volume time series data
 * @param {number} days - Number of days to fetch
 * @param {string} granularity - 'hourly', 'daily', or 'weekly'
 * @returns {Promise<Object>} Time series data with timestamps and values
 */
export const fetchQueryVolume = async (days = 30, granularity = 'daily') => {
  try {
    const response = await fetch(
      `${API_BASE_URL}/api/analytics/query-volume?days=${days}&granularity=${granularity}`,
      {
        headers: {
          'Authorization': `Bearer ${localStorage.getItem('token')}`,
        },
      }
    );
    if (!response.ok) throw new Error('Failed to fetch query volume');
    return await response.json();
  } catch (error) {
    console.error('Error fetching query volume:', error);
    return {
      timestamps: [],
      values: [],
      total: 0,
      average_per_period: 0,
      max_per_period: 0,
    };
  }
};

/**
 * Fetch document distribution data
 * @returns {Promise<Object>} Distribution by type, source, and reliability
 */
export const fetchDocumentDistribution = async () => {
  try {
    const response = await fetch(`${API_BASE_URL}/api/analytics/document-distribution`, {
      headers: {
        'Authorization': `Bearer ${localStorage.getItem('token')}`,
      },
    });
    if (!response.ok) throw new Error('Failed to fetch document distribution');
    return await response.json();
  } catch (error) {
    console.error('Error fetching document distribution:', error);
    return {
      by_type: {},
      by_source: {},
      total_documents: 0,
      total_chunks: 0,
      average_chunks_per_doc: 0,
    };
  }
};

/**
 * Fetch confidence score distribution
 * @param {number} bins - Number of histogram bins
 * @returns {Promise<Object>} Distribution data for confidence scores
 */
export const fetchConfidenceDistribution = async (bins = 5) => {
  try {
    const response = await fetch(`${API_BASE_URL}/api/analytics/confidence-distribution?bins=${bins}`, {
      headers: {
        'Authorization': `Bearer ${localStorage.getItem('token')}`,
      },
    });
    if (!response.ok) throw new Error('Failed to fetch confidence distribution');
    return await response.json();
  } catch (error) {
    console.error('Error fetching confidence distribution:', error);
    return {
      bin_edges: [],
      bin_centers: [],
      counts: [],
      mean: 0,
      std: 0,
      min: 0,
      max: 1,
    };
  }
};

/**
 * Fetch detailed metrics breakdown
 * @param {string} period - 'day', 'week', 'month', or 'all'
 * @returns {Promise<Object>} Detailed metrics
 */
export const fetchDetailedMetrics = async (period = 'month') => {
  try {
    const response = await fetch(`${API_BASE_URL}/api/analytics/detailed-metrics?period=${period}`, {
      headers: {
        'Authorization': `Bearer ${localStorage.getItem('token')}`,
      },
    });
    if (!response.ok) throw new Error('Failed to fetch detailed metrics');
    return await response.json();
  } catch (error) {
    console.error('Error fetching detailed metrics:', error);
    return {
      total_queries: 0,
      total_sessions: 0,
      hallucination_rate: 0,
      avg_retrieval_quality: 0,
      avg_validation_score: 0,
      user_satisfaction: 0,
      queries_with_feedback: 0,
      error_rate: 0,
    };
  }
};

/**
 * Fetch trend analysis for a specific metric
 * @param {string} metric - 'confidence', 'response_time', 'success_rate', or 'hallucination'
 * @param {number} days - Number of days to analyze
 * @returns {Promise<Object>} Trend data with direction and statistics
 */
export const fetchTrendAnalysis = async (metric, days = 30) => {
  try {
    const response = await fetch(
      `${API_BASE_URL}/api/analytics/trend/${metric}?days=${days}`,
      {
        headers: {
          'Authorization': `Bearer ${localStorage.getItem('token')}`,
        },
      }
    );
    if (!response.ok) throw new Error(`Failed to fetch ${metric} trend`);
    return await response.json();
  } catch (error) {
    console.error(`Error fetching ${metric} trend:`, error);
    return {
      metric,
      current: 0,
      average: 0,
      min: 0,
      max: 100,
      trend_direction: 'stable',
      change_percent: 0,
    };
  }
};

/**
 * Fetch forecasted query volume
 * @param {number} daysAhead - Number of days to forecast
 * @param {string} method - 'arima', 'exponential_smoothing', or 'simple_trend'
 * @returns {Promise<Object>} Forecast data with confidence intervals
 */
export const fetchQueryVolumeForecast = async (daysAhead = 7, method = 'arima') => {
  try {
    const response = await fetch(
      `${API_BASE_URL}/api/analytics/forecast/query-volume?days_ahead=${daysAhead}&method=${method}`,
      {
        headers: {
          'Authorization': `Bearer ${localStorage.getItem('token')}`,
        },
      }
    );
    if (!response.ok) throw new Error('Failed to fetch forecast');
    return await response.json();
  } catch (error) {
    console.error('Error fetching forecast:', error);
    return {
      method,
      forecast: [],
      confidence_interval_lower: [],
      confidence_interval_upper: [],
      periods: daysAhead,
    };
  }
};

/**
 * Fetch most popular queries
 * @param {number} limit - Number of top queries to return
 * @returns {Promise<Object>} Popular queries with statistics
 */
export const fetchPopularQueries = async (limit = 10) => {
  try {
    const response = await fetch(`${API_BASE_URL}/api/analytics/popular-queries?limit=${limit}`, {
      headers: {
        'Authorization': `Bearer ${localStorage.getItem('token')}`,
      },
    });
    if (!response.ok) throw new Error('Failed to fetch popular queries');
    return await response.json();
  } catch (error) {
    console.error('Error fetching popular queries:', error);
    return {
      queries: [],
      total: 0,
      limit,
    };
  }
};

/**
 * Fetch topic distribution
 * @returns {Promise<Object>} Topics and their mention counts
 */
export const fetchTopicDistribution = async () => {
  try {
    const response = await fetch(`${API_BASE_URL}/api/analytics/topic-distribution`, {
      headers: {
        'Authorization': `Bearer ${localStorage.getItem('token')}`,
      },
    });
    if (!response.ok) throw new Error('Failed to fetch topic distribution');
    return await response.json();
  } catch (error) {
    console.error('Error fetching topic distribution:', error);
    return {
      topics: {},
      total_unique_topics: 0,
      total_mentions: 0,
    };
  }
};

/**
 * Fetch system health status
 * @returns {Promise<Object>} System health information
 */
export const fetchSystemHealth = async () => {
  try {
    const response = await fetch(`${API_BASE_URL}/api/analytics/system-health`, {
      headers: {
        'Authorization': `Bearer ${localStorage.getItem('token')}`,
      },
    });
    if (!response.ok) throw new Error('Failed to fetch system health');
    return await response.json();
  } catch (error) {
    console.error('Error fetching system health:', error);
    return {
      status: 'unknown',
      error_rate: 0,
      components: {
        database: 'unknown',
        vector_db: 'unknown',
        cache: 'unknown',
      },
    };
  }
};
