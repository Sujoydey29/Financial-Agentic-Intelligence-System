import React from 'react'
import { Link, useLocation } from 'react-router-dom'

export default function Sidebar({ isOpen, onToggle }) {
  const location = useLocation()
  const [expandedMenu, setExpandedMenu] = React.useState(null)

  const menuItems = [
    { path: '/query', label: 'Query', icon: '🔍' },
    { path: '/documents', label: 'Documents', icon: '📄' },
    { path: '/analytics', label: 'Analytics', icon: '📈' },
    { path: '/chat', label: 'Chat Memory', icon: '💬' },
    { path: '/reports', label: 'Reports', icon: '📋' },
    {
      label: 'Admin',
      icon: '👨‍💼',
      submenu: [
        { path: '/admin/approvals', label: 'Approvals' },
        { path: '/admin/experiments', label: 'Experiments' },
        { path: '/admin/workflows', label: 'Workflows' },
        { path: '/admin/monitoring', label: 'Monitoring' }
      ]
    },
    { path: '/settings', label: 'Settings', icon: '⚙️' },
  ]

  const checkActive = (path) => location.pathname === path

  return (
    <>
      {/* Mobile overlay */}
      {isOpen && (
        <div
          className="fixed inset-0 bg-black/50 z-20 lg:hidden"
          onClick={onToggle}
        ></div>
      )}

      {/* Sidebar */}
      <aside
        className={`fixed lg:static left-0 top-0 h-screen w-64 bg-gradient-to-b from-slate-900 to-slate-800 border-r border-purple-500/20 transform transition-transform duration-300 z-30 ${
          isOpen ? 'translate-x-0' : '-translate-x-full lg:translate-x-0'
        }`}
      >
        {/* Sidebar header */}
        <div className="p-6 border-b border-white/10">
          <h3 className="text-lg font-bold text-white flex items-center space-x-2">
            <span>🎯</span>
            <span>Navigation</span>
          </h3>
        </div>

        {/* Menu items */}
        <nav className="p-4 space-y-2">
          {menuItems.map((item) => {
            const isSubmenu = item.submenu
            const isExpanded = expandedMenu === item.label
            const itemActive = !isSubmenu && checkActive(item.path)
            
            return (
              <div key={item.label || item.path}>
                {isSubmenu ? (
                  <>
                    <button
                      onClick={() => setExpandedMenu(isExpanded ? null : item.label)}
                      className={`w-full flex items-center space-x-3 px-4 py-3 rounded-lg transition transform hover:scale-105 ${
                        isExpanded
                          ? 'bg-gradient-to-r from-purple-500 to-blue-500 text-white shadow-lg'
                          : 'text-gray-300 hover:bg-white/10 hover:text-white'
                      }`}
                    >
                      <span className="text-xl">{item.icon}</span>
                      <span className="font-semibold flex-1 text-left">{item.label}</span>
                      <span className={`text-xs transition-transform ${isExpanded ? 'rotate-180' : ''}`}>▼</span>
                    </button>
                    
                    {isExpanded && (
                      <div className="ml-4 mt-1 space-y-1">
                        {item.submenu.map((subitem) => (
                          <Link
                            key={subitem.path}
                            to={subitem.path}
                            onClick={() => {
                              if (window.innerWidth < 1024) {
                                setExpandedMenu(null)
                                onToggle()
                              }
                            }}
                            className={`flex items-center space-x-3 px-4 py-2 rounded-lg transition text-sm ${
                              checkActive(subitem.path)
                                ? 'bg-white/20 text-white font-semibold'
                                : 'text-gray-400 hover:bg-white/5 hover:text-white'
                            }`}
                          >
                            <span>•</span>
                            <span>{subitem.label}</span>
                          </Link>
                        ))}
                      </div>
                    )}
                  </>
                ) : (
                  <Link
                    to={item.path}
                    onClick={() => {
                      if (window.innerWidth < 1024) onToggle()
                    }}
                    className={`flex items-center space-x-3 px-4 py-3 rounded-lg transition transform hover:scale-105 ${
                      itemActive
                        ? 'bg-gradient-to-r from-purple-500 to-blue-500 text-white shadow-lg'
                        : 'text-gray-300 hover:bg-white/10 hover:text-white'
                    }`}
                  >
                    <span className="text-xl">{item.icon}</span>
                    <span className="font-semibold">{item.label}</span>
                    {itemActive && <span className="ml-auto text-xs bg-white/20 px-2 py-1 rounded">Active</span>}
                  </Link>
                )}
              </div>
            )
          })}
        </nav>

        {/* System status */}
        <div className="absolute bottom-0 left-0 right-0 p-4 bg-slate-800/50 border-t border-white/10">
          <h4 className="text-xs font-semibold text-gray-400 mb-3 uppercase tracking-wide">System Status</h4>
          <div className="space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="text-gray-400">Database</span>
              <div className="flex items-center space-x-1">
                <div className="w-2 h-2 bg-green-400 rounded-full animate-pulse"></div>
                <span className="text-green-400 font-semibold">Online</span>
              </div>
            </div>
            <div className="flex items-center justify-between text-xs">
              <span className="text-gray-400">Vector DB</span>
              <div className="flex items-center space-x-1">
                <div className="w-2 h-2 bg-green-400 rounded-full animate-pulse"></div>
                <span className="text-green-400 font-semibold">Ready</span>
              </div>
            </div>
            <div className="flex items-center justify-between text-xs">
              <span className="text-gray-400">Cache</span>
              <div className="flex items-center space-x-1">
                <div className="w-2 h-2 bg-blue-400 rounded-full animate-pulse animation-delay-1000"></div>
                <span className="text-blue-400 font-semibold">Active</span>
              </div>
            </div>
          </div>
        </div>
      </aside>
    </>
  )
}
