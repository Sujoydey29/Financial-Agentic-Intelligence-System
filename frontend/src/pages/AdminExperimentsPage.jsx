import React, { useState, useEffect } from 'react'
import apiClient from '../utils/api'

export default function AdminExperimentsPage() {
  const [experiments, setExperiments] = useState([])
  const [loading, setLoading] = useState(true)
  const [showCreateModal, setShowCreateModal] = useState(false)
  const [formData, setFormData] = useState({
    experiment_id: '',
    name: '',
    variants: [
      { name: 'control', traffic_percentage: 0.5 },
      { name: 'test', traffic_percentage: 0.5 }
    ]
  })

  useEffect(() => {
    fetchExperiments()
  }, [])

  const fetchExperiments = async () => {
    try {
      const response = await apiClient.get('/admin/experiments')
      setExperiments(response.data.experiments || [])
    } catch (err) {
      console.error('Error fetching experiments:', err)
    } finally {
      setLoading(false)
    }
  }

  const handleCreateExperiment = async () => {
    try {
      await apiClient.post('/admin/experiments', formData)
      setShowCreateModal(false)
      setFormData({
        experiment_id: '',
        name: '',
        variants: [
          { name: 'control', traffic_percentage: 0.5 },
          { name: 'test', traffic_percentage: 0.5 }
        ]
      })
      fetchExperiments()
    } catch (err) {
      console.error('Error creating experiment:', err)
    }
  }

  const handleStartExperiment = async (experimentId) => {
    try {
      await apiClient.post(`/admin/experiments/${experimentId}/start`)
      fetchExperiments()
    } catch (err) {
      console.error('Error starting experiment:', err)
    }
  }

  if (loading) {
    return (
      <div className="flex items-center justify-center h-96">
        <div className="text-lg text-gray-500">Loading experiments...</div>
      </div>
    )
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex justify-between items-center">
        <h1 className="text-3xl font-bold text-gray-900">A/B Testing</h1>
        <button
          onClick={() => setShowCreateModal(true)}
          className="px-4 py-2 bg-blue-500 text-white rounded-lg hover:bg-blue-600"
        >
          + Create Experiment
        </button>
      </div>

      {/* Experiments Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {experiments.length === 0 ? (
          <div className="col-span-2 text-center py-12 bg-white rounded-lg">
            <p className="text-gray-500">No experiments yet. Create one to get started!</p>
          </div>
        ) : (
          experiments.map((exp) => (
            <div key={exp.experiment_id} className="bg-white rounded-lg shadow p-6">
              <div className="mb-4">
                <h3 className="text-lg font-semibold text-gray-900">{exp.name}</h3>
                <p className="text-sm text-gray-600">{exp.experiment_id}</p>
                <div className="mt-2 inline-block px-3 py-1 rounded-full text-xs font-semibold" 
                     style={{
                       backgroundColor: exp.status === 'running' ? '#d1f2eb' : '#e0e7ff',
                       color: exp.status === 'running' ? '#0d9488' : '#4f46e5'
                     }}>
                  {exp.status?.toUpperCase() || 'PENDING'}
                </div>
              </div>

              {/* Variants */}
              <div className="space-y-3 mb-4">
                {exp.variants?.map((variant, idx) => (
                  <div key={idx} className="bg-gray-50 p-3 rounded">
                    <div className="flex justify-between mb-2">
                      <span className="font-medium text-gray-900">{variant.name}</span>
                      <span className="text-xs text-gray-600">{(variant.traffic_percentage * 100).toFixed(0)}% traffic</span>
                    </div>
                    <div className="grid grid-cols-3 gap-2 text-xs text-gray-600">
                      <div>Impressions: {variant.impressions || 0}</div>
                      <div>Conversions: {variant.conversions || 0}</div>
                      <div>Rate: {variant.conversion_rate ? (variant.conversion_rate * 100).toFixed(1) : 0}%</div>
                    </div>
                  </div>
                ))}
              </div>

              {/* Statistical Results */}
              {exp.statistical_significance && (
                <div className="bg-blue-50 p-3 rounded mb-4 text-xs">
                  <div className="font-semibold text-blue-900 mb-1">Statistical Significance</div>
                  <div className="text-blue-800">
                    <div>p-value: {exp.statistical_significance.p_value?.toFixed(4)}</div>
                    <div>Significant: {exp.statistical_significance.significant ? '✓ Yes' : '✗ No'}</div>
                  </div>
                </div>
              )}

              {/* Actions */}
              <div className="flex gap-2">
                {exp.status !== 'running' && (
                  <button
                    onClick={() => handleStartExperiment(exp.experiment_id)}
                    className="flex-1 px-3 py-2 bg-green-500 text-white rounded text-sm hover:bg-green-600"
                  >
                    Start
                  </button>
                )}
                <button
                  className="flex-1 px-3 py-2 border border-gray-300 text-gray-700 rounded text-sm hover:bg-gray-50"
                >
                  View Details
                </button>
              </div>
            </div>
          ))
        )}
      </div>

      {/* Create Experiment Modal */}
      {showCreateModal && (
        <div className="fixed inset-0 bg-black/50 flex items-center justify-center z-50">
          <div className="bg-white rounded-lg shadow-xl max-w-md w-full mx-4">
            <div className="p-6 border-b border-gray-200">
              <h3 className="text-lg font-semibold text-gray-900">Create New Experiment</h3>
            </div>

            <div className="p-6 space-y-4">
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-1">Experiment ID</label>
                <input
                  type="text"
                  value={formData.experiment_id}
                  onChange={(e) => setFormData({...formData, experiment_id: e.target.value})}
                  placeholder="exp_2024_..."
                  className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500"
                />
              </div>

              <div>
                <label className="block text-sm font-medium text-gray-700 mb-1">Experiment Name</label>
                <input
                  type="text"
                  value={formData.name}
                  onChange={(e) => setFormData({...formData, name: e.target.value})}
                  placeholder="e.g., Ranking Algorithm V1 vs V2"
                  className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500"
                />
              </div>

              <div className="flex gap-3">
                <button
                  onClick={() => setShowCreateModal(false)}
                  className="flex-1 px-4 py-2 border border-gray-300 rounded-lg text-gray-700 hover:bg-gray-50"
                >
                  Cancel
                </button>
                <button
                  onClick={handleCreateExperiment}
                  className="flex-1 px-4 py-2 bg-blue-500 text-white rounded-lg hover:bg-blue-600"
                >
                  Create
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
