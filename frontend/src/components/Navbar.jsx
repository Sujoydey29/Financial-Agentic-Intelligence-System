import React, { useState } from 'react'
import { Link } from 'react-router-dom'

function Navbar({ user, onLogout, onMenuClick }) {
  const [showDropdown, setShowDropdown] = useState(false)

  return (
    <nav className="bg-gradient-to-r from-slate-800 to-slate-900 text-white shadow-xl border-b border-purple-500/20">
      <div className="max-w-full px-6 py-4 flex justify-between items-center">
        {/* Left section */}
        <div className="flex items-center space-x-4">
          <button
            onClick={onMenuClick}
            className="p-2 hover:bg-white/10 rounded-lg transition text-xl"
            title="Toggle sidebar"
          >
            ☰
          </button>
          <div className="flex items-center space-x-3">
            <span className="text-2xl">🚀</span>
            <div className="hidden sm:block">
              <h2 className="font-bold text-sm">RAG Workbench</h2>
              <p className="text-xs text-gray-400">Financial Research</p>
            </div>
          </div>
        </div>

        {/* Right section */}
        <div className="flex items-center space-x-4">
          {user && (
            <>
              <div className="hidden md:flex items-center space-x-2 px-3 py-1 bg-white/5 rounded-lg border border-white/10">
                <span className="text-sm text-gray-400">Welcome,</span>
                <span className="font-semibold text-purple-300">{user.username}</span>
              </div>

              <div className="relative">
                <button
                  onClick={() => setShowDropdown(!showDropdown)}
                  className="p-2 hover:bg-white/10 rounded-lg transition flex items-center space-x-2"
                >
                  <div className="w-8 h-8 bg-gradient-to-br from-purple-400 to-blue-500 rounded-full flex items-center justify-center text-sm font-bold">
                    {(user.username || 'U').charAt(0).toUpperCase()}
                  </div>
                  <span className="text-sm hidden sm:inline text-gray-400">▼</span>
                </button>

                {showDropdown && (
                  <div className="absolute right-0 mt-2 w-56 bg-slate-800 border border-purple-500/20 rounded-xl shadow-2xl z-50">
                    <div className="p-4 border-b border-white/10">
                      <p className="font-semibold text-white">{user.username}</p>
                      <p className="text-sm text-gray-400 truncate">{user.email}</p>
                    </div>
                    <button
                      onClick={() => {
                        onLogout()
                        setShowDropdown(false)
                      }}
                      className="w-full text-left px-4 py-3 hover:bg-white/10 text-red-400 hover:text-red-300 transition text-sm font-semibold"
                    >
                      🚪 Logout
                    </button>
                  </div>
                )}
              </div>
            </>
          )}
        </div>
      </div>
    </nav>
  )
}

export default Navbar
