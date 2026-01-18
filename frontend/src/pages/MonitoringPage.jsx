import React, { useState, useEffect } from 'react'
import apiClient from '../utils/api'

export default function MonitoringPage() {
  const [dashboard, setDashboard] = useState(null)
  const [loading, setLoading] = useState(true)
  const [autoRefresh, setAutoRefresh] = useState(true)

  useEffect(() => {
    fetchDashboard()
    
    if (autoRefresh) {
      const interval = setInterval(fetchDashboard, 10000) // Refresh every 10 seconds
      return () => clearInterval(interval)
    }
  }, [autoRefresh])

  const fetchDashboard = async () => {
    try {
      const response = await apiClient.get('/admin/monitoring/dashboard')
      setDashboard(response.data)
    } catch (err) {
      console.error('Error fetching dashboard:', err)
    } finally {
      setLoading(false)
    }
  }

  const handleResolveAlert = async (alertId) => {
    try {
      await apiClient.post(`/admin/monitoring/alerts/${alertId}/resolve`)
      fetchDashboard()
    } catch (err) {
      console.error('Error resolving alert:', err)
    }
  }

  if (loading) {
    return (
      <div className="flex items-center justify-center h-96">
        <div className="text-lg text-gray-500">Loading monitoring dashboard...</div>
      </div>
    )
  }

  const getSeverityColor = (severity) => {
    switch (severity) {
      case 'CRITICAL':
        return 'bg-red-100 text-red-800 border-red-300'
      case 'ERROR':
        return 'bg-orange-100 text-orange-800 border-orange-300'
      case 'WARNING':
        return 'bg-yellow-100 text-yellow-800 border-yellow-300'
      case 'INFO':
        return 'bg-blue-100 text-blue-800 border-blue-300'
      default:
        return 'bg-gray-100 text-gray-800 border-gray-300'
    }
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex justify-between items-center">
        <h1 className="text-3xl font-bold text-gray-900">System Monitoring</h1>
        <div className="flex gap-3">
          <label className="flex items-center gap-2 cursor-pointer">
            <input
              type="checkbox"
              checked={autoRefresh}
              onChange={(e) => setAutoRefresh(e.target.checked)}
              className="rounded"
            />
            <span className="text-sm text-gray-700">Auto-refresh</span>
          </label>
          <button
            onClick={fetchDashboard}
            className="px-4 py-2 border border-gray-300 rounded-lg text-gray-700 hover:bg-gray-50"
          >
            Refresh Now
          </button>
        </div>
      </div>

      {/* Key Metrics */}
      {dashboard?.metrics && (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <div className="bg-white p-4 rounded-lg shadow">
            <p className="text-sm text-gray-600">Avg Response Time</p>
            <p className="text-2xl font-bold text-gray-900">{dashboard.metrics.avg_response_time_ms?.toFixed(0)}ms</p>
          </div>
          <div className="bg-white p-4 rounded-lg shadow">
            <p className="text-sm text-gray-600">Error Rate</p>
            <p className="text-2xl font-bold text-red-600">{(dashboard.metrics.error_rate * 100).toFixed(2)}%</p>
          </div>
          <div className="bg-white p-4 rounded-lg shadow">
            <p className="text-sm text-gray-600">Cache Hit Rate</p>
            <p className="text-2xl font-bold text-green-600">{(dashboard.metrics.cache_hit_rate * 100).toFixed(1)}%</p>
          </div>
          <div className="bg-white p-4 rounded-lg shadow">
            <p className="text-sm text-gray-600">Hallucination Rate</p>
            <p className="text-2xl font-bold text-orange-600">{(dashboard.metrics.hallucination_rate * 100).toFixed(1)}%</p>
          </div>
        </div>
      )}

      {/* Alerts */}
      {dashboard?.alerts && (
        <div className="bg-white rounded-lg shadow">
          <div className="p-6 border-b border-gray-200">
            <div className="flex justify-between items-center">
              <h2 className="text-lg font-semibold text-gray-900">Active Alerts</h2>
              <div className="text-sm text-gray-600">
                Total: {dashboard.alerts.active_count} | 
                <span className="ml-2 text-red-600">Critical: {dashboard.alerts.by_severity?.CRITICAL || 0}</span>
              </div>
            </div>
          </div>

          <div className="divide-y divide-gray-200">
            {dashboard.alerts.recent_alerts?.length === 0 ? (
              <div className="p-6 text-center text-gray-500">No active alerts</div>
            ) : (
              dashboard.alerts.recent_alerts?.map((alert) => (
                <div key={alert.alert_id} className={`p-4 border-l-4 ${getSeverityColor(alert.severity)}`}>
                  <div className="flex justify-between items-start mb-2">
                    <div>
                      <h4 className="font-semibold">{alert.title}</h4>
                      <p className="text-sm mt-1">{alert.message}</p>
                    </div>
                    <button
                      onClick={() => handleResolveAlert(alert.alert_id)}
                      className="text-xs px-2 py-1 bg-gray-800 text-white rounded hover:bg-gray-900"
                    >
                      Resolve
                    </button>
                  </div>
                  <div className="text-xs mt-2 space-y-1">
                    <p>Source: {alert.source}</p>
                    <p>Time: {new Date(alert.created_at).toLocaleTimeString()}</p>
                  </div>
                </div>
              ))
            )}
          </div>
        </div>
      )}

      {/* Active Traces */}
      {dashboard?.active_traces && (
        <div className="bg-white rounded-lg shadow">
          <div className="p-6 border-b border-gray-200">
            <h2 className="text-lg font-semibold text-gray-900">Active Traces ({dashboard.active_traces})</h2>
          </div>

          <div className="p-6">
            <div className="space-y-4">
              <div className="bg-gray-50 p-4 rounded">
                <div className="flex justify-between items-center mb-3">
                  <div>
                    <h4 className="font-semibold text-gray-900">Sample Trace</h4>
                    <p className="text-sm text-gray-600">tr_abc123</p>
                  </div>
                  <span className="text-sm text-green-600">✓ Success</span>
                </div>
                
                <div className="space-y-2 ml-2 border-l border-gray-300 pl-4">
                  <div className="flex justify-between text-xs">
                    <span className="text-gray-700">embedding_query</span>
                    <span className="text-gray-600">150ms</span>
                  </div>
                  <div className="flex justify-between text-xs">
                    <span className="text-gray-700">vector_search</span>
                    <span className="text-gray-600">450ms</span>
                  </div>
                  <div className="flex justify-between text-xs">
                    <span className="text-gray-700">llm_generation</span>
                    <span className="text-gray-600">600ms</span>
                  </div>
                  <div className="flex justify-between text-xs">
                    <span className="text-gray-700">validation</span>
                    <span className="text-gray-600">100ms</span>
                  </div>
                </div>
                
                <div className="mt-3 text-xs text-gray-600">
                  Total: 1300ms
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Performance Metrics Over Time */}
      <div className="bg-white rounded-lg shadow p-6">
        <h2 className="text-lg font-semibold text-gray-900 mb-4">Performance Metrics (Last Hour)</h2>
        
        <div className="space-y-4">
          <div>
            <div className="flex justify-between text-sm mb-2">
              <span className="text-gray-700">Response Time</span>
              <span className="text-gray-600">Avg: {dashboard?.metrics?.avg_response_time_ms?.toFixed(0)}ms</span>
            </div>
            <div className="w-full h-2 bg-gray-200 rounded-full overflow-hidden">
              <div 
                className="h-full bg-blue-500"
                style={{ width: '45%' }}
              ></div>
            </div>
          </div>

          <div>
            <div className="flex justify-between text-sm mb-2">
              <span className="text-gray-700">Cache Hit Rate</span>
              <span className="text-gray-600">{(dashboard?.metrics?.cache_hit_rate * 100).toFixed(1)}%</span>
            </div>
            <div className="w-full h-2 bg-gray-200 rounded-full overflow-hidden">
              <div 
                className="h-full bg-green-500"
                style={{ width: `${(dashboard?.metrics?.cache_hit_rate || 0) * 100}%` }}
              ></div>
            </div>
          </div>

          <div>
            <div className="flex justify-between text-sm mb-2">
              <span className="text-gray-700">Error Rate</span>
              <span className="text-gray-600">{(dashboard?.metrics?.error_rate * 100).toFixed(2)}%</span>
            </div>
            <div className="w-full h-2 bg-gray-200 rounded-full overflow-hidden">
              <div 
                className="h-full bg-red-500"
                style={{ width: `${(dashboard?.metrics?.error_rate || 0) * 100}%` }}
              ></div>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
