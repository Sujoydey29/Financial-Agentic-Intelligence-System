import React, { useState } from 'react'
import apiClient from '../utils/api'

export default function DocumentsPage() {
  const [documents, setDocuments] = useState([
    { id: 1, name: 'HDFC Bank Annual Report 2023', type: 'pdf', size: '2.4 MB', date: '2024-01-15', status: 'processed' },
    { id: 2, name: 'Q3 Earnings Call Transcript', type: 'pdf', size: '1.8 MB', date: '2024-01-10', status: 'processed' },
    { id: 3, name: 'Market Analysis Report', type: 'pdf', size: '3.2 MB', date: '2024-01-08', status: 'processing' },
  ])

  const [dragActive, setDragActive] = useState(false)
  const [uploading, setUploading] = useState(false)
  
  // FEATURE 2: Web Crawling controls
  const [crawlerStatus, setCrawlerStatus] = useState(null)
  const [crawlingActive, setCrawlingActive] = useState(false)
  const [crawlerLoading, setCrawlerLoading] = useState(false)

  const handleDrag = (e) => {
    e.preventDefault()
    e.stopPropagation()
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setDragActive(true)
    } else if (e.type === 'dragleave') {
      setDragActive(false)
    }
  }

  const handleDrop = async (e) => {
    e.preventDefault()
    e.stopPropagation()
    setDragActive(false)

    const files = e.dataTransfer.files
    if (files && files.length > 0) {
      for (let i = 0; i < files.length; i++) {
        await uploadFile(files[i])
      }
    }
  }

  const uploadFile = async (file) => {
    setUploading(true)
    try {
      const formData = new FormData()
      formData.append('file', file)

      const response = await apiClient.post('/documents/upload', formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      })

      console.log('Upload response:', response.data)

      setDocuments([
        ...documents,
        {
          id: documents.length + 1,
          name: file.name,
          type: file.type,
          size: (file.size / 1024 / 1024).toFixed(2) + ' MB',
          date: new Date().toISOString().split('T')[0],
          status: 'processing',
        },
      ])
    } catch (error) {
      console.error('Upload failed:', error.message)
      alert('Upload failed: ' + (error.response?.data?.detail || error.message))
    } finally {
      setUploading(false)
    }
  }

  const handleFileInput = (e) => {
    const files = e.target.files
    if (files && files.length > 0) {
      for (let i = 0; i < files.length; i++) {
        uploadFile(files[i])
      }
    }
  }

  const deleteDocument = (id) => {
    setDocuments(documents.filter((doc) => doc.id !== id))
  }

  // FEATURE 2: Get crawler status
  const getCrawlerStatus = async () => {
    try {
      const response = await apiClient.get('/documents/crawler-status')
      setCrawlerStatus(response.data)
      setCrawlingActive(response.data.crawler_running || false)
    } catch (err) {
      console.error('Failed to get crawler status:', err)
    }
  }

  // FEATURE 2: Start manual crawl
  const startManualCrawl = async () => {
    setCrawlerLoading(true)
    try {
      const response = await apiClient.post('/documents/crawl-now')
      setCrawlerStatus(response.data)
      // Add crawled documents to list
      if (response.data.documents_found > 0) {
        setDocuments([...documents, {
          id: documents.length + 1,
          name: `Web Crawl - ${new Date().toLocaleDateString()}`,
          type: 'web',
          size: `${response.data.documents_found} docs`,
          date: new Date().toISOString().split('T')[0],
          status: 'processed'
        }])
      }
    } catch (err) {
      console.error('Crawl failed:', err)
    } finally {
      setCrawlerLoading(false)
    }
  }

  // Load crawler status on mount
  React.useEffect(() => {
    getCrawlerStatus()
  }, [])

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900 p-6">
      <div className="max-w-5xl mx-auto">
        {/* Header */}
        <div className="mb-8">
          <h1 className="text-4xl font-bold text-white mb-2">📄 Documents</h1>
          <p className="text-gray-400">Upload and manage your financial documents for analysis</p>
        </div>

        {/* Upload Section */}
        <div
          onDragEnter={handleDrag}
          onDragLeave={handleDrag}
          onDragOver={handleDrag}
          onDrop={handleDrop}
          className={`card-dark p-12 mb-8 text-center cursor-pointer transition-all ${
            dragActive ? 'border-purple-500 bg-white/10 scale-105' : 'border-white/20'
          }`}
        >
          <div className="text-6xl mb-4">📁</div>
          <h3 className="text-2xl font-bold text-white mb-2">Drag and drop your files here</h3>
          <p className="text-gray-400 mb-6">or click below to select files</p>

          <input
            type="file"
            multiple
            accept=".pdf,.txt,.docx"
            onChange={handleFileInput}
            disabled={uploading}
            id="file-input"
            className="hidden"
          />

          <label htmlFor="file-input">
            <button
              disabled={uploading}
              onClick={() => document.getElementById('file-input').click()}
              className="btn btn-primary py-3 px-8"
            >
              {uploading ? '⏳ Uploading...' : '📤 Select Files'}
            </button>
          </label>

          <p className="text-xs text-gray-500 mt-6">Supported formats: PDF, TXT, DOCX (Max 100 MB per file)</p>
        </div>

        {/* FEATURE 2: Web Crawler Controls */}
        {crawlerStatus && (
          <div className="card-dark p-6 mb-8 border border-blue-500/30 bg-blue-500/10">
            <div className="flex items-center justify-between">
              <div>
                <h3 className="text-xl font-bold text-white mb-2 flex items-center gap-2">
                  🕷️ Automated Web Crawler
                  <span className={`text-sm px-3 py-1 rounded-full ${
                    crawlingActive
                      ? 'bg-green-500/20 text-green-300'
                      : 'bg-gray-500/20 text-gray-300'
                  }`}>
                    {crawlingActive ? '🟢 Active' : '⚫ Idle'}
                  </span>
                </h3>
                <div className="grid grid-cols-2 md:grid-cols-4 gap-4 text-sm">
                  <div>
                    <p className="text-gray-400">Last Crawl</p>
                    <p className="text-white font-semibold">{crawlerStatus.last_crawl ? new Date(crawlerStatus.last_crawl).toLocaleDateString() : 'Never'}</p>
                  </div>
                  <div>
                    <p className="text-gray-400">Next Crawl</p>
                    <p className="text-white font-semibold">{crawlerStatus.next_crawl ? new Date(crawlerStatus.next_crawl).toLocaleDateString() : 'TBD'}</p>
                  </div>
                  <div>
                    <p className="text-gray-400">Sources Enabled</p>
                    <p className="text-white font-semibold">{crawlerStatus.sources_enabled || 0}</p>
                  </div>
                  <div>
                    <p className="text-gray-400">Today's Crawls</p>
                    <p className="text-white font-semibold">{crawlerStatus.documents_crawled_today || 0}</p>
                  </div>
                </div>
              </div>
              <button
                onClick={startManualCrawl}
                disabled={crawlerLoading}
                className="btn btn-primary h-fit"
              >
                {crawlerLoading ? '⏳ Crawling...' : '🕷️ Crawl Now'}
              </button>
            </div>
          </div>
        )}

        {/* Stats */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mb-8">
          <div className="card-dark p-4 text-center">
            <p className="text-3xl font-bold text-purple-400">{documents.length}</p>
            <p className="text-gray-400 text-sm mt-1">Total Documents</p>
          </div>
          <div className="card-dark p-4 text-center">
            <p className="text-3xl font-bold text-blue-400">{documents.filter(d => d.status === 'processed').length}</p>
            <p className="text-gray-400 text-sm mt-1">Processed</p>
          </div>
          <div className="card-dark p-4 text-center">
            <p className="text-3xl font-bold text-green-400">{documents.filter(d => d.type === 'web').length}</p>
            <p className="text-gray-400 text-sm mt-1">From Web</p>
          </div>
        </div>

        {/* Documents List */}
        <div className="card-dark p-8">
          <h2 className="text-2xl font-bold text-white mb-6 flex items-center space-x-2">
            <span>📚</span>
            <span>Your Documents</span>
          </h2>

          {documents.length === 0 ? (
            <div className="text-center py-12">
              <div className="text-4xl mb-4">📭</div>
              <p className="text-gray-400">No documents yet. Upload one to get started!</p>
            </div>
          ) : (
            <div className="space-y-3">
              {documents.map((doc) => (
                <div
                  key={doc.id}
                  className="bg-white/5 hover:bg-white/10 p-4 rounded-lg border border-white/10 transition"
                >
                  <div className="flex items-center justify-between">
                    <div className="flex items-center space-x-4 flex-1">
                      <div className="text-3xl">📄</div>
                      <div className="flex-1">
                        <p className="text-white font-semibold">{doc.name}</p>
                        <div className="flex items-center space-x-4 mt-1 text-xs text-gray-400">
                          <span>{doc.size}</span>
                          <span>•</span>
                          <span>{doc.date}</span>
                        </div>
                      </div>
                    </div>

                    <div className="flex items-center space-x-3">
                      <span
                        className={`px-3 py-1 rounded-full text-xs font-semibold ${
                          doc.status === 'processed'
                            ? 'bg-green-500/20 text-green-300'
                            : 'bg-yellow-500/20 text-yellow-300'
                        }`}
                      >
                        {doc.type === 'web' ? '🕷️' : '📄'} {doc.status === 'processed' ? '✓ Processed' : '⏳ Processing'}
                      </span>

                      <button className="btn btn-icon text-gray-400 hover:text-white">
                        👁️
                      </button>

                      <button
                        onClick={() => deleteDocument(doc.id)}
                        className="btn btn-icon text-red-400 hover:text-red-300"
                      >
                        🗑️
                      </button>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
