import React, { useState, useEffect } from 'react'
import { BrowserRouter as Router, Routes, Route, Navigate } from 'react-router-dom'
import './App.css'
import Dashboard from './pages/Dashboard'
import QueryPage from './pages/QueryPage'
import DocumentsPage from './pages/DocumentsPage'
import AnalyticsPage from './pages/AnalyticsPage'
import SettingsPage from './pages/SettingsPage'
import LoginPage from './pages/LoginPage'
import AdminApprovalsPage from './pages/AdminApprovalsPage'
import AdminExperimentsPage from './pages/AdminExperimentsPage'
import ReportsPage from './pages/ReportsPage'
import WorkflowBuilderPage from './pages/WorkflowBuilderPage'
import MonitoringPage from './pages/MonitoringPage'
import ChatPage from './pages/ChatPage'
import Navbar from './components/Navbar'
import Sidebar from './components/Sidebar'
import apiClient from './utils/api'

function App() {
  const [isAuthenticated, setIsAuthenticated] = useState(false)
  const [user, setUser] = useState(null)
  const [sidebarOpen, setSidebarOpen] = useState(true)

  useEffect(() => {
    // Check if user is logged in
    const token = localStorage.getItem('access_token')
    if (token) {
      setIsAuthenticated(true)
      // Fetch user info
      const userInfo = JSON.parse(localStorage.getItem('user_info') || '{}')
      setUser(userInfo)
    }
  }, [])

  const handleLogout = async () => {
    try {
      // Call backend logout endpoint
      await apiClient.post('/auth/logout')
    } catch (err) {
      console.warn('Backend logout warning:', err.message)
    }
    
    // Clear localStorage
    localStorage.removeItem('access_token')
    localStorage.removeItem('user_info')
    
    // Update state
    setIsAuthenticated(false)
    setUser(null)
    
    // Force redirect to login
    window.location.href = '/'
  }

  const handleLoginSuccess = () => {
    setIsAuthenticated(true)
    const userInfo = JSON.parse(localStorage.getItem('user_info') || '{}')
    setUser(userInfo)
  }

  return (
    <Router>
      {isAuthenticated ? (
        <div className="flex h-screen bg-gray-100">
          <Sidebar isOpen={sidebarOpen} onToggle={() => setSidebarOpen(!sidebarOpen)} />
          <div className="flex-1 flex flex-col">
            <Navbar user={user} onLogout={handleLogout} onMenuClick={() => setSidebarOpen(!sidebarOpen)} />
            <main className="flex-1 overflow-auto p-4">
              <Routes>
                <Route path="/" element={<Dashboard />} />
                <Route path="/query" element={<QueryPage />} />
                <Route path="/documents" element={<DocumentsPage />} />
                <Route path="/analytics" element={<AnalyticsPage />} />
                <Route path="/reports" element={<ReportsPage />} />
                <Route path="/admin/approvals" element={<AdminApprovalsPage />} />
                <Route path="/admin/experiments" element={<AdminExperimentsPage />} />
                <Route path="/admin/workflows" element={<WorkflowBuilderPage />} />
                <Route path="/admin/monitoring" element={<MonitoringPage />} />
                <Route path="/chat" element={<ChatPage />} />
                <Route path="/settings" element={<SettingsPage />} />
                <Route path="*" element={<Navigate to="/" />} />
              </Routes>
            </main>
          </div>
        </div>
      ) : (
        <LoginPage onLoginSuccess={handleLoginSuccess} />
      )}
    </Router>
  )
}

export default App
