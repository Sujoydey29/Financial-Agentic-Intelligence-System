import React, { useState, useEffect } from 'react'
import apiClient from '../utils/api'

export default function WorkflowBuilderPage() {
  const [workflows, setWorkflows] = useState([])
  const [loading, setLoading] = useState(true)
  const [selectedWorkflow, setSelectedWorkflow] = useState(null)
  const [executingId, setExecutingId] = useState(null)
  const [executionResult, setExecutionResult] = useState(null)
  const [formData, setFormData] = useState({
    workflow_id: '',
    name: '',
    nodes: [
      { node_id: 'query_understanding', node_name: 'Query Understanding', type: 'agent' },
      { node_id: 'retrieval', node_name: 'Document Retrieval', type: 'agent' },
      { node_id: 'validation', node_name: 'Validation', type: 'agent' }
    ]
  })

  useEffect(() => {
    fetchWorkflows()
  }, [])

  const fetchWorkflows = async () => {
    try {
      const response = await apiClient.get('/workflows')
      setWorkflows(response.data.workflows || [])
    } catch (err) {
      console.error('Error fetching workflows:', err)
    } finally {
      setLoading(false)
    }
  }

  const handleCreateWorkflow = async () => {
    try {
      await apiClient.post('/workflows', formData)
      setFormData({
        workflow_id: '',
        name: '',
        nodes: [
          { node_id: 'query_understanding', node_name: 'Query Understanding', type: 'agent' },
          { node_id: 'retrieval', node_name: 'Document Retrieval', type: 'agent' },
          { node_id: 'validation', node_name: 'Validation', type: 'agent' }
        ]
      })
      fetchWorkflows()
    } catch (err) {
      console.error('Error creating workflow:', err)
    }
  }

  const handleExecuteWorkflow = async (workflowId) => {
    setExecutingId(workflowId)
    try {
      const response = await apiClient.post(`/workflows/${workflowId}/execute`, {
        initial_state: {
          query: 'What is HDFC Bank Q3 2024 revenue?',
          max_documents: 10
        }
      })
      setExecutionResult(response.data)
    } catch (err) {
      console.error('Error executing workflow:', err)
      alert('Failed to execute workflow')
    } finally {
      setExecutingId(null)
    }
  }

  if (loading) {
    return (
      <div className="flex items-center justify-center h-96">
        <div className="text-lg text-gray-500">Loading workflows...</div>
      </div>
    )
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex justify-between items-center">
        <h1 className="text-3xl font-bold text-gray-900">Workflow Builder</h1>
        <button
          onClick={() => setSelectedWorkflow('create')}
          className="px-4 py-2 bg-blue-500 text-white rounded-lg hover:bg-blue-600"
        >
          + Create Workflow
        </button>
      </div>

      {executionResult ? (
        // Execution Result View
        <div className="bg-white rounded-lg shadow p-6">
          <div className="flex justify-between items-center mb-6 pb-6 border-b border-gray-200">
            <div>
              <h2 className="text-2xl font-bold text-gray-900">Execution Result</h2>
              <p className="text-sm text-gray-600 mt-1">ID: {executionResult.execution_id}</p>
            </div>
            <button
              onClick={() => setExecutionResult(null)}
              className="px-4 py-2 border border-gray-300 rounded-lg text-gray-700 hover:bg-gray-50"
            >
              Back
            </button>
          </div>

          {/* Execution Path */}
          <div className="mb-6">
            <h3 className="text-lg font-semibold text-gray-900 mb-3">Execution Path</h3>
            <div className="flex items-center gap-2">
              {executionResult.execution_path?.map((node, idx) => (
                <React.Fragment key={idx}>
                  {idx > 0 && <div className="text-gray-400">→</div>}
                  <div className="px-3 py-2 bg-blue-100 text-blue-800 rounded-lg text-sm font-medium">
                    {node}
                  </div>
                </React.Fragment>
              ))}
            </div>
          </div>

          {/* Stats */}
          <div className="grid grid-cols-3 gap-4 mb-6">
            <div className="bg-gray-50 p-4 rounded">
              <p className="text-sm text-gray-600">Steps</p>
              <p className="text-2xl font-bold text-gray-900">{executionResult.execution_steps}</p>
            </div>
            <div className="bg-gray-50 p-4 rounded">
              <p className="text-sm text-gray-600">Status</p>
              <p className="text-2xl font-bold text-green-600">{executionResult.status?.toUpperCase()}</p>
            </div>
            <div className="bg-gray-50 p-4 rounded">
              <p className="text-sm text-gray-600">Duration</p>
              <p className="text-2xl font-bold text-gray-900">
                {executionResult.end_time && executionResult.start_time
                  ? ((new Date(executionResult.end_time) - new Date(executionResult.start_time)) / 1000).toFixed(2)
                  : 0}s
              </p>
            </div>
          </div>

          {/* Final State */}
          <div className="bg-gray-50 p-4 rounded">
            <h4 className="font-semibold text-gray-900 mb-3">Final State</h4>
            <pre className="text-xs text-gray-700 overflow-x-auto">
              {JSON.stringify(executionResult.final_state, null, 2)}
            </pre>
          </div>
        </div>
      ) : selectedWorkflow === 'create' ? (
        // Create Workflow Form
        <div className="max-w-2xl mx-auto">
          <div className="bg-white rounded-lg shadow p-6">
            <h2 className="text-lg font-semibold text-gray-900 mb-6">Create New Workflow</h2>

            <div className="space-y-4 mb-6">
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-1">Workflow ID</label>
                <input
                  type="text"
                  value={formData.workflow_id}
                  onChange={(e) => setFormData({...formData, workflow_id: e.target.value})}
                  placeholder="wf_research"
                  className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500"
                />
              </div>

              <div>
                <label className="block text-sm font-medium text-gray-700 mb-1">Workflow Name</label>
                <input
                  type="text"
                  value={formData.name}
                  onChange={(e) => setFormData({...formData, name: e.target.value})}
                  placeholder="Research Analysis Pipeline"
                  className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500"
                />
              </div>

              <div>
                <label className="block text-sm font-medium text-gray-700 mb-3">Nodes (default 3)</label>
                <div className="space-y-2">
                  {formData.nodes.map((node, idx) => (
                    <div key={idx} className="flex gap-2 items-center p-2 bg-gray-50 rounded">
                      <div className="flex-1">
                        <p className="text-sm font-medium text-gray-900">{node.node_name}</p>
                        <p className="text-xs text-gray-600">{node.node_id}</p>
                      </div>
                      <span className="text-xs bg-blue-100 text-blue-800 px-2 py-1 rounded">{node.type}</span>
                    </div>
                  ))}
                </div>
                <p className="text-xs text-gray-600 mt-2">Default nodes: Query Understanding → Retrieval → Validation</p>
              </div>
            </div>

            <div className="flex gap-3">
              <button
                onClick={() => setSelectedWorkflow(null)}
                className="flex-1 px-4 py-2 border border-gray-300 rounded-lg text-gray-700 hover:bg-gray-50"
              >
                Cancel
              </button>
              <button
                onClick={handleCreateWorkflow}
                className="flex-1 px-4 py-2 bg-blue-500 text-white rounded-lg hover:bg-blue-600"
              >
                Create
              </button>
            </div>
          </div>
        </div>
      ) : (
        // Workflows List
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {workflows.length === 0 ? (
            <div className="col-span-2 text-center py-12 bg-white rounded-lg">
              <p className="text-gray-500">No workflows yet. Create one to get started!</p>
            </div>
          ) : (
            workflows.map((workflow) => (
              <div key={workflow.workflow_id} className="bg-white rounded-lg shadow p-6">
                <h3 className="text-lg font-semibold text-gray-900 mb-2">{workflow.name}</h3>
                <p className="text-sm text-gray-600 mb-4">{workflow.workflow_id}</p>

                <div className="mb-4">
                  <p className="text-xs text-gray-600 font-semibold mb-2">
                    Nodes ({workflow.nodes?.length || 0})
                  </p>
                  <div className="space-y-1">
                    {workflow.nodes?.slice(0, 3).map((node, idx) => (
                      <div key={idx} className="text-xs text-gray-700">
                        {idx > 0 && <span className="text-gray-400">→ </span>}
                        {node.node_name || node.node_id}
                      </div>
                    ))}
                  </div>
                </div>

                <div className="flex gap-2">
                  <button
                    onClick={() => handleExecuteWorkflow(workflow.workflow_id)}
                    disabled={executingId === workflow.workflow_id}
                    className="flex-1 px-3 py-2 bg-green-500 text-white rounded text-sm hover:bg-green-600 disabled:opacity-50"
                  >
                    {executingId === workflow.workflow_id ? 'Executing...' : 'Execute'}
                  </button>
                  <button
                    className="flex-1 px-3 py-2 border border-gray-300 text-gray-700 rounded text-sm hover:bg-gray-50"
                  >
                    Details
                  </button>
                </div>
              </div>
            ))
          )}
        </div>
      )}
    </div>
  )
}
