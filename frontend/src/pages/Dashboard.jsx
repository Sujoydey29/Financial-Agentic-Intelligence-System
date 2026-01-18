import React, { useState } from 'react'

export default function Dashboard() {
  const [stats] = useState({
    totalQueries: 1234,
    totalDocuments: 56,
    avgConfidence: 87,
    activeUsers: 12,
  })

  const [recentQueries] = useState([
    { id: 1, query: "What is HDFC Bank's latest performance?", time: '2 hours ago', status: 'completed' },
    { id: 2, query: 'Analyze NIFTY sector trends', time: '4 hours ago', status: 'completed' },
    { id: 3, query: 'Compare banking stocks', time: '6 hours ago', status: 'completed' },
  ])

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900 p-6">
      <div className="mb-8">
        <h1 className="text-4xl font-bold text-white mb-2">📊 Dashboard</h1>
        <p className="text-gray-400">Welcome back! Here's your system overview.</p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6 mb-8">
        <div className="card-dark p-6 hover:scale-105 transition transform duration-300 group">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-gray-400 text-sm font-medium">Total Queries</p>
              <p className="text-3xl font-bold text-white mt-2">{stats.totalQueries.toLocaleString()}</p>
              <p className="text-xs text-green-400 font-semibold mt-2">Up 12% from last week</p>
            </div>
            <div className="text-5xl opacity-20 group-hover:opacity-30 transition">🔍</div>
          </div>
        </div>

        <div className="card-dark p-6 hover:scale-105 transition transform duration-300 group">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-gray-400 text-sm font-medium">Documents</p>
              <p className="text-3xl font-bold text-white mt-2">{stats.totalDocuments}</p>
              <p className="text-xs text-blue-400 font-semibold mt-2">3 new this week</p>
            </div>
            <div className="text-5xl opacity-20 group-hover:opacity-30 transition">📄</div>
          </div>
        </div>

        <div className="card-dark p-6 hover:scale-105 transition transform duration-300 group">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-gray-400 text-sm font-medium">Avg Confidence</p>
              <p className="text-3xl font-bold text-white mt-2">{stats.avgConfidence}%</p>
              <div className="w-full bg-gray-700 rounded-full h-2 mt-2">
                <div
                  className="bg-gradient-to-r from-purple-500 to-blue-500 h-2 rounded-full"
                  style={{ width: `${stats.avgConfidence}%` }}
                />
              </div>
            </div>
            <div className="text-5xl opacity-20 group-hover:opacity-30 transition">⭐</div>
          </div>
        </div>

        <div className="card-dark p-6 hover:scale-105 transition transform duration-300 group">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-gray-400 text-sm font-medium">Active Users</p>
              <p className="text-3xl font-bold text-white mt-2">{stats.activeUsers}</p>
              <p className="text-xs text-green-400 font-semibold mt-2">Online now</p>
            </div>
            <div className="text-5xl opacity-20 group-hover:opacity-30 transition">👥</div>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2">
          <div className="card-dark p-6">
            <h2 className="text-2xl font-bold text-white mb-4 flex items-center space-x-2">
              <span>⏰</span>
              <span>Recent Queries</span>
            </h2>
            <div className="space-y-3">
              {recentQueries.map((query) => (
                <div
                  key={query.id}
                  className="bg-white/5 hover:bg-white/10 p-4 rounded-lg border border-white/10 transition"
                >
                  <div className="flex items-center justify-between">
                    <div className="flex-1">
                      <p className="text-white font-semibold">{query.query}</p>
                      <p className="text-xs text-gray-400 mt-1">{query.time}</p>
                    </div>
                    <span className="badge bg-green-500/20 text-green-300 text-xs px-2 py-1">✓ {query.status}</span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>

        <div className="card-dark p-6">
          <h2 className="text-2xl font-bold text-white mb-4 flex items-center space-x-2">
            <span>🔧</span>
            <span>System Status</span>
          </h2>
          <div className="space-y-4">
            <div className="bg-white/5 p-4 rounded-lg border border-white/10">
              <div className="flex items-center justify-between">
                <span className="text-gray-400 text-sm">Database</span>
                <div className="flex items-center space-x-2">
                  <div className="w-3 h-3 bg-green-400 rounded-full animate-pulse" />
                  <span className="text-green-400 text-sm font-semibold">Online</span>
                </div>
              </div>
            </div>

            <div className="bg-white/5 p-4 rounded-lg border border-white/10">
              <div className="flex items-center justify-between">
                <span className="text-gray-400 text-sm">Vector DB</span>
                <div className="flex items-center space-x-2">
                  <div className="w-3 h-3 bg-green-400 rounded-full animate-pulse" />
                  <span className="text-green-400 text-sm font-semibold">Ready</span>
                </div>
              </div>
            </div>

            <div className="bg-white/5 p-4 rounded-lg border border-white/10">
              <div className="flex items-center justify-between">
                <span className="text-gray-400 text-sm">Cache</span>
                <div className="flex items-center space-x-2">
                  <div className="w-3 h-3 bg-blue-400 rounded-full animate-pulse" />
                  <span className="text-blue-400 text-sm font-semibold">Active</span>
                </div>
              </div>
            </div>

            <div className="bg-white/5 p-4 rounded-lg border border-white/10">
              <div className="flex items-center justify-between">
                <span className="text-gray-400 text-sm">API Server</span>
                <div className="flex items-center space-x-2">
                  <div className="w-3 h-3 bg-purple-400 rounded-full animate-pulse" />
                  <span className="text-purple-400 text-sm font-semibold">Running</span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>

      <div className="mt-8 grid grid-cols-1 md:grid-cols-3 gap-6">
        <div className="card-dark p-6">
          <h3 className="text-white font-bold mb-4">⚡ Query Performance</h3>
          <div className="space-y-3 text-sm">
            <div className="flex justify-between">
              <span className="text-gray-400">Avg Response Time</span>
              <span className="text-white font-semibold">1.2s</span>
            </div>
            <div className="flex justify-between">
              <span className="text-gray-400">Success Rate</span>
              <span className="text-green-400 font-semibold">98.5%</span>
            </div>
            <div className="flex justify-between">
              <span className="text-gray-400">Cache Hit Rate</span>
              <span className="text-blue-400 font-semibold">72%</span>
            </div>
          </div>
        </div>

        <div className="card-dark p-6">
          <h3 className="text-white font-bold mb-4">📚 Document Stats</h3>
          <div className="space-y-3 text-sm">
            <div className="flex justify-between">
              <span className="text-gray-400">Brokerage Reports</span>
              <span className="text-white font-semibold">24</span>
            </div>
            <div className="flex justify-between">
              <span className="text-gray-400">News Articles</span>
              <span className="text-white font-semibold">18</span>
            </div>
            <div className="flex justify-between">
              <span className="text-gray-400">Earnings Calls</span>
              <span className="text-white font-semibold">14</span>
            </div>
          </div>
        </div>

        <div className="card-dark p-6">
          <h3 className="text-white font-bold mb-4">🎯 User Engagement</h3>
          <div className="space-y-3 text-sm">
            <div className="flex justify-between">
              <span className="text-gray-400">Queries Today</span>
              <span className="text-white font-semibold">142</span>
            </div>
            <div className="flex justify-between">
              <span className="text-gray-400">Documents Uploaded</span>
              <span className="text-white font-semibold">8</span>
            </div>
            <div className="flex justify-between">
              <span className="text-gray-400">Feedback Received</span>
              <span className="text-white font-semibold">34</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
