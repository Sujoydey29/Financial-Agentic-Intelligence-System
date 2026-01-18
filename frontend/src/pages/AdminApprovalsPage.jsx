import React, { useState, useEffect } from 'react'
import apiClient from '../utils/api'

export default function AdminApprovalsPage() {
  const [requests, setRequests] = useState([])
  const [stats, setStats] = useState(null)
  const [loading, setLoading] = useState(true)
  const [selectedRequest, setSelectedRequest] = useState(null)
  const [feedback, setFeedback] = useState('')

  useEffect(() => {
    fetchApprovalRequests()
    fetchStats()
  }, [])

  const fetchApprovalRequests = async () => {
    try {
      const response = await apiClient.get('/admin/approval-requests')
      setRequests(response.data.approvals || [])
    } catch (err) {
      console.error('Error fetching requests:', err)
    } finally {
      setLoading(false)
    }
  }

  const fetchStats = async () => {
    try {
      const response = await apiClient.get('/admin/approval-stats')
      setStats(response.data)
    } catch (err) {
      console.error('Error fetching stats:', err)
    }
  }

  const handleApprove = async (requestId) => {
    try {
      await apiClient.post(`/admin/approval/${requestId}`, {
        approved: true,
        approver_id: 'user_001',
        feedback
      })
      setFeedback('')
      setSelectedRequest(null)
      fetchApprovalRequests()
      fetchStats()
    } catch (err) {
      console.error('Error approving:', err)
    }
  }

  const handleReject = async (requestId) => {
    try {
      await apiClient.post(`/admin/approval/${requestId}`, {
        approved: false,
        approver_id: 'user_001',
        feedback
      })
      setFeedback('')
      setSelectedRequest(null)
      fetchApprovalRequests()
      fetchStats()
    } catch (err) {
      console.error('Error rejecting:', err)
    }
  }

  if (loading) {
    return (
      <div className="flex items-center justify-center h-96">
        <div className="text-lg text-gray-500">Loading approvals...</div>
      </div>
    )
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex justify-between items-center">
        <h1 className="text-3xl font-bold text-gray-900">Approval Queue</h1>
        <div className="text-sm text-gray-600">
          Pending: {requests.filter(r => r.status === 'PENDING').length}
        </div>
      </div>

      {/* Statistics */}
      {stats && (
        <div className="grid grid-cols-4 gap-4">
          <div className="bg-white p-4 rounded-lg shadow">
            <div className="text-sm text-gray-600">Total Requests</div>
            <div className="text-2xl font-bold text-gray-900">{stats.total_requests}</div>
          </div>
          <div className="bg-white p-4 rounded-lg shadow">
            <div className="text-sm text-gray-600">Approved</div>
            <div className="text-2xl font-bold text-green-600">{stats.approved}</div>
          </div>
          <div className="bg-white p-4 rounded-lg shadow">
            <div className="text-sm text-gray-600">Rejected</div>
            <div className="text-2xl font-bold text-red-600">{stats.rejected}</div>
          </div>
          <div className="bg-white p-4 rounded-lg shadow">
            <div className="text-sm text-gray-600">Approval Rate</div>
            <div className="text-2xl font-bold text-blue-600">{(stats.approval_rate * 100).toFixed(1)}%</div>
          </div>
        </div>
      )}

      {/* Approval Requests */}
      <div className="bg-white rounded-lg shadow overflow-hidden">
        <div className="p-6 border-b border-gray-200">
          <h2 className="text-lg font-semibold text-gray-900">Pending Requests</h2>
        </div>

        {requests.length === 0 ? (
          <div className="p-6 text-center text-gray-500">No pending approval requests</div>
        ) : (
          <div className="divide-y divide-gray-200">
            {requests.map((request) => (
              <div key={request.request_id} className="p-6">
                <div className="flex justify-between items-start mb-4">
                  <div>
                    <div className="font-semibold text-gray-900">{request.request_id}</div>
                    <div className="text-sm text-gray-600 mt-1">Type: {request.type}</div>
                  </div>
                  <div className="flex items-center space-x-2">
                    <span className={`px-3 py-1 rounded-full text-xs font-semibold ${
                      request.context?.hallucination_risk === 'HIGH' 
                        ? 'bg-red-100 text-red-800' 
                        : 'bg-yellow-100 text-yellow-800'
                    }`}>
                      {request.context?.hallucination_risk || 'MEDIUM'} RISK
                    </span>
                  </div>
                </div>

                <div className="bg-gray-50 p-4 rounded mb-4 max-h-32 overflow-y-auto">
                  <p className="text-sm text-gray-700">{request.content}</p>
                </div>

                <div className="flex gap-2">
                  <button
                    onClick={() => setSelectedRequest(request)}
                    className="px-4 py-2 bg-blue-500 text-white rounded hover:bg-blue-600"
                  >
                    Review & Decide
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Modal */}
      {selectedRequest && (
        <div className="fixed inset-0 bg-black/50 flex items-center justify-center z-50">
          <div className="bg-white rounded-lg shadow-xl max-w-2xl w-full mx-4">
            <div className="p-6 border-b border-gray-200">
              <h3 className="text-lg font-semibold text-gray-900">Review Request</h3>
              <p className="text-sm text-gray-600 mt-1">{selectedRequest.request_id}</p>
            </div>

            <div className="p-6 space-y-4">
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">Content</label>
                <div className="bg-gray-50 p-4 rounded max-h-40 overflow-y-auto">
                  <p className="text-sm text-gray-700">{selectedRequest.content}</p>
                </div>
              </div>

              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">Your Feedback</label>
                <textarea
                  value={feedback}
                  onChange={(e) => setFeedback(e.target.value)}
                  placeholder="Add comments about this request..."
                  className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500"
                  rows="4"
                />
              </div>

              <div className="flex gap-3 justify-end">
                <button
                  onClick={() => {
                    setSelectedRequest(null)
                    setFeedback('')
                  }}
                  className="px-4 py-2 border border-gray-300 rounded-lg text-gray-700 hover:bg-gray-50"
                >
                  Cancel
                </button>
                <button
                  onClick={() => handleReject(selectedRequest.request_id)}
                  className="px-4 py-2 bg-red-500 text-white rounded-lg hover:bg-red-600"
                >
                  Reject
                </button>
                <button
                  onClick={() => handleApprove(selectedRequest.request_id)}
                  className="px-4 py-2 bg-green-500 text-white rounded-lg hover:bg-green-600"
                >
                  Approve
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
