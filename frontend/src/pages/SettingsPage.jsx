import React, { useState, useEffect } from 'react'
import apiClient from '../utils/api'

export default function SettingsPage() {
  const [settings, setSettings] = useState({
    topK: 10,
    confidenceThreshold: 0.7,
    chunkSize: 512,
    embeddingModel: 'sentence-transformers/all-MiniLM-L6-v2',
    llmModel: 'gpt-4',
    llmProvider: 'openai',
    enableSemanticCache: true,
    enableFeedbackLearning: true,
    enableHallucinationDetection: true,
    enableTimeSeriesAnalysis: true,
  })
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [llmModels, setLlmModels] = useState([])
  const [promptTemplates, setPromptTemplates] = useState([])
  const [showLLMStrategy, setShowLLMStrategy] = useState(false)
  const [showFinetuning, setShowFinetuning] = useState(false)
  const [finetuniningDatasets, setFinetuningDatasets] = useState([])

  // Load settings from backend on page load
  useEffect(() => {
    loadSettings()
    loadLLMStrategy()
  }, [])

  const loadLLMStrategy = async () => {
    try {
      const modelsRes = await apiClient.get('/query/llm/models-available')
      setLlmModels(modelsRes.data.available_models || [])
      
      const templatesRes = await apiClient.post('/query/llm/prompt-templates')
      setPromptTemplates(templatesRes.data.templates || {})
      
      const datasetsRes = await apiClient.get('/query/llm/finetuning/datasets')
      setFinetuningDatasets(datasetsRes.data.datasets || {})
    } catch (err) {
      console.log('Error loading LLM strategy:', err.message)
    }
  }

  const loadSettings = async () => {
    try {
      setLoading(true)
      const response = await apiClient.get('/settings')
      const data = response.data
      
      setSettings({
        topK: data.top_k_retrieval || 10,
        confidenceThreshold: data.confidence_threshold || 0.7,
        chunkSize: data.chunk_size || 512,
        embeddingModel: data.embedding_model || 'sentence-transformers/all-MiniLM-L6-v2',
        llmModel: data.llm_model || 'gpt-4',
        llmProvider: data.llm_provider || 'openai',
        enableSemanticCache: data.enable_semantic_cache ?? true,
        enableFeedbackLearning: data.enable_feedback_learning ?? true,
        enableHallucinationDetection: data.enable_hallucination_detection ?? true,
        enableTimeSeriesAnalysis: data.enable_time_series_analysis ?? true,
      })
      setError('')
    } catch (err) {
      console.error('Error loading settings:', err)
      setError('Failed to load settings')
    } finally {
      setLoading(false)
    }
  }

  const handleToggle = (key) => {
    setSettings({
      ...settings,
      [key]: !settings[key],
    })
  }

  const handleChange = (key, value) => {
    setSettings({
      ...settings,
      [key]: value,
    })
  }

  const handleSave = async () => {
    try {
      setLoading(true)
      const payload = {
        top_k_retrieval: settings.topK,
        confidence_threshold: settings.confidenceThreshold,
        chunk_size: settings.chunkSize,
        embedding_model: settings.embeddingModel,
        llm_model: settings.llmModel,
        llm_provider: settings.llmProvider,
        enable_semantic_cache: settings.enableSemanticCache,
        enable_feedback_learning: settings.enableFeedbackLearning,
        enable_hallucination_detection: settings.enableHallucinationDetection,
        enable_time_series_analysis: settings.enableTimeSeriesAnalysis,
      }

      await apiClient.post('/settings', payload)
      alert('✅ Settings saved successfully!')
      setError('')
    } catch (err) {
      console.error('Error saving settings:', err)
      setError('Failed to save settings')
      alert('❌ Failed to save settings')
    } finally {
      setLoading(false)
    }
  }

  const handleReset = async () => {
    try {
      setLoading(true)
      await apiClient.post('/settings/reset')
      await loadSettings()
      alert('✅ Settings reset to defaults!')
    } catch (err) {
      console.error('Error resetting settings:', err)
      alert('❌ Failed to reset settings')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900 p-6">
      <div className="max-w-4xl mx-auto">
        <div className="mb-8">
          <h1 className="text-4xl font-bold text-white mb-2">⚙️ Settings</h1>
          <p className="text-gray-400">Configure system parameters and preferences</p>
        </div>

        {/* RAG Configuration */}
        <div className="card-dark p-8 mb-8">
          <h2 className="text-2xl font-bold text-white mb-6 flex items-center space-x-2">
            <span>🎯</span>
            <span>RAG Configuration</span>
          </h2>

          <div className="space-y-6">
            <div>
              <label className="block text-white font-semibold mb-2">Top K Results</label>
              <input
                type="number"
                value={settings.topK}
                onChange={(e) => handleChange('topK', parseInt(e.target.value))}
                className="input-dark input-base w-full"
                placeholder="Number of top documents to retrieve"
              />
              <p className="text-xs text-gray-400 mt-1">Number of top documents to retrieve for each query</p>
            </div>

            <div>
              <label className="block text-white font-semibold mb-2">Confidence Threshold</label>
              <input
                type="number"
                min="0"
                max="1"
                step="0.1"
                value={settings.confidenceThreshold}
                onChange={(e) => handleChange('confidenceThreshold', parseFloat(e.target.value))}
                className="input-dark input-base w-full"
              />
              <p className="text-xs text-gray-400 mt-1">Minimum confidence score for answer generation (0-1)</p>
            </div>

            <div>
              <label className="block text-white font-semibold mb-2">Chunk Size (Tokens)</label>
              <input
                type="number"
                value={settings.chunkSize}
                onChange={(e) => handleChange('chunkSize', parseInt(e.target.value))}
                className="input-dark input-base w-full"
              />
              <p className="text-xs text-gray-400 mt-1">Size of text chunks for embedding</p>
            </div>

            <div>
              <label className="block text-white font-semibold mb-2">Embedding Model</label>
              <select
                value={settings.embeddingModel}
                onChange={(e) => handleChange('embeddingModel', e.target.value)}
                className="input-dark input-base w-full"
              >
                <option value="sentence-transformers/all-MiniLM-L6-v2">sentence-transformers/all-MiniLM-L6-v2</option>
              </select>
              <p className="text-xs text-gray-400 mt-1">Selected embedding model for document processing</p>
            </div>

            <div>
              <label className="block text-white font-semibold mb-2">LLM Model</label>
              <select
                value={settings.llmModel}
                onChange={(e) => handleChange('llmModel', e.target.value)}
                className="input-dark input-base w-full"
              >
                <option value="gpt-4">GPT-4 (OpenAI)</option>
                <option value="gpt-3.5-turbo">GPT-3.5 Turbo (OpenAI)</option>
                <option value="gpt-4-turbo">GPT-4 Turbo (OpenAI)</option>
                <option value="llama3.2:1b">Llama 3.2 (Local Ollama)</option>
              </select>
              <p className="text-xs text-gray-400 mt-1">Selected language model for answer generation</p>
            </div>

            <div>
              <label className="block text-white font-semibold mb-2">LLM Provider</label>
              <select
                value={settings.llmProvider}
                onChange={(e) => handleChange('llmProvider', e.target.value)}
                className="input-dark input-base w-full"
              >
                <option value="openai">OpenAI</option>
                <option value="ollama">Ollama (Local)</option>
                <option value="perplexity">Perplexity</option>
              </select>
              <p className="text-xs text-gray-400 mt-1">LLM provider to use for processing</p>
            </div>
          </div>
        </div>

        {/* Advanced Settings */}
        <div className="card-dark p-8 mb-8">
          <h2 className="text-2xl font-bold text-white mb-6 flex items-center space-x-2">
            <span>⚡</span>
            <span>Advanced Settings</span>
          </h2>

          <div className="space-y-4">
            {[
              { key: 'enableSemanticCache', label: 'Semantic Query Caching', desc: 'Cache similar queries for faster responses' },
              { key: 'enableFeedbackLearning', label: 'Feedback Learning', desc: 'Learn from user feedback to improve answers' },
              { key: 'enableHallucinationDetection', label: 'Hallucination Detection', desc: 'Detect and prevent false claims' },
              { key: 'enableTimeSeriesAnalysis', label: 'Time Series Analysis', desc: 'Enable market data forecasting' },
            ].map((item) => (
              <div key={item.key} className="bg-white/5 p-4 rounded-lg border border-white/10 flex items-center justify-between">
                <div>
                  <p className="text-white font-semibold">{item.label}</p>
                  <p className="text-sm text-gray-400 mt-1">{item.desc}</p>
                </div>
                <button
                  onClick={() => handleToggle(item.key)}
                  className={`relative inline-flex h-8 w-14 items-center rounded-full transition ${
                    settings[item.key] ? 'bg-green-600' : 'bg-gray-600'
                  }`}
                >
                  <span
                    className={`inline-block h-6 w-6 transform rounded-full bg-white transition ${
                      settings[item.key] ? 'translate-x-7' : 'translate-x-1'
                    }`}
                  />
                </button>
              </div>
            ))}
          </div>
        </div>

        {/* LLM Strategy Section */}
        <div className="card-dark p-8 mb-8 border-2 border-purple-500/30 bg-purple-500/10">
          <button
            onClick={() => setShowLLMStrategy(!showLLMStrategy)}
            className="w-full flex items-center justify-between"
          >
            <h2 className="text-2xl font-bold text-purple-400 flex items-center space-x-2">
              <span>🧠</span>
              <span>LLM Strategy</span>
            </h2>
            <span className="text-purple-400">{showLLMStrategy ? '▼' : '▶'}</span>
          </button>

          {showLLMStrategy && (
            <div className="mt-6 space-y-6">
              {/* Tiered Models */}
              <div className="bg-white/5 p-4 rounded-lg border border-purple-500/20">
                <p className="text-white font-semibold mb-3">📊 Tiered Model Approach</p>
                <div className="space-y-2 text-sm">
                  <p className="text-gray-300">✨ Simple Queries → Fast, Cheap Models (GPT-4 Mini)</p>
                  <p className="text-gray-300">⚙️ Moderate → Balanced Models (GPT-4 Turbo)</p>
                  <p className="text-gray-300">🔥 Complex → Powerful Models (GPT-4)</p>
                  <p className="text-gray-300">⚡ Critical → Extended Reasoning (GPT-4 Extended)</p>
                </div>
              </div>

              {/* Prompt Templates */}
              <div className="bg-white/5 p-4 rounded-lg border border-purple-500/20">
                <p className="text-white font-semibold mb-3">📝 Prompt Templates ({Object.keys(promptTemplates).length})</p>
                <div className="space-y-2">
                  {Object.entries(promptTemplates).slice(0, 3).map(([name, data]) => (
                    <div key={name} className="text-xs text-gray-300 p-2 bg-black/20 rounded">
                      <p className="font-mono text-yellow-300">{name}</p>
                      <p className="text-gray-400">Type: {data.type} | Temp: {data.temperature} | Max: {data.max_tokens} tokens</p>
                    </div>
                  ))}
                </div>
              </div>

              {/* Fine-tuning Info */}
              <div className="bg-white/5 p-4 rounded-lg border border-purple-500/20">
                <button
                  onClick={() => setShowFinetuning(!showFinetuning)}
                  className="w-full text-left flex items-center justify-between"
                >
                  <p className="text-white font-semibold">🎯 Fine-tuning Datasets ({Object.keys(finetuniningDatasets).length})</p>
                  <span className="text-gray-400">{showFinetuning ? '▼' : '▶'}</span>
                </button>
                {showFinetuning && (
                  <div className="mt-3 space-y-2">
                    {Object.entries(finetuniningDatasets).map(([name, meta]) => (
                      <div key={name} className="text-xs text-gray-300 p-2 bg-black/20 rounded">
                        <p className="font-mono text-green-300">{name}</p>
                        <p className="text-gray-400">Examples: {meta.example_count} | Quality: {(meta.average_quality * 100).toFixed(0)}%</p>
                      </div>
                    ))}
                    {Object.keys(finetuniningDatasets).length === 0 && (
                      <p className="text-gray-500 italic">No datasets yet. Create one to start fine-tuning!</p>
                    )}
                  </div>
                )}
              </div>
            </div>
          )}
        </div>

        {/* Action Buttons */}
        <div className="flex gap-3">
          {error && <div className="text-red-500 text-sm">{error}</div>}
          <button
            onClick={handleSave}
            disabled={loading}
            className="flex-1 btn btn-primary py-3 text-lg font-bold disabled:opacity-50"
          >
            {loading ? '⏳ Saving...' : '💾 Save Settings'}
          </button>
          <button
            onClick={handleReset}
            disabled={loading}
            className="flex-1 btn btn-secondary py-3 text-lg font-bold disabled:opacity-50"
          >
            {loading ? '⏳ Resetting...' : '🔄 Reset to Defaults'}
          </button>
        </div>
      </div>
    </div>
  )
}
