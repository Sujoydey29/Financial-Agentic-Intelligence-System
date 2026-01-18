import React, { useState, useEffect, useRef } from 'react'
import apiClient from '../utils/api'

export default function ChatPage() {
  const [conversations, setConversations] = useState([])
  const [selectedConvId, setSelectedConvId] = useState(null)
  const [messages, setMessages] = useState([])
  const [loading, setLoading] = useState(false)
  const [inputMessage, setInputMessage] = useState('')
  const [creatingNewConv, setCreatingNewConv] = useState(false)
  const [conversationTitle, setConversationTitle] = useState('')
  const [contextInfo, setContextInfo] = useState(null)
  const messagesEndRef = useRef(null)

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }

  useEffect(() => {
    scrollToBottom()
  }, [messages])

  // Load conversations on mount
  useEffect(() => {
    loadConversations()
  }, [])

  // Load messages when conversation changes
  useEffect(() => {
    if (selectedConvId) {
      loadConversationMessages()
      loadContextInfo()
    }
  }, [selectedConvId])

  const loadConversations = async () => {
    try {
      const response = await apiClient.get('/conversations')
      setConversations(response.data.conversations || [])
      if (response.data.conversations?.length > 0 && !selectedConvId) {
        setSelectedConvId(response.data.conversations[0].conversation_id)
      }
    } catch (err) {
      console.error('Failed to load conversations:', err)
    }
  }

  const loadConversationMessages = async () => {
    try {
      const response = await apiClient.get(`/conversations/${selectedConvId}`)
      setMessages(response.data.messages || [])
    } catch (err) {
      console.error('Failed to load messages:', err)
    }
  }

  const loadContextInfo = async () => {
    try {
      const response = await apiClient.get(`/conversations/${selectedConvId}/context`)
      setContextInfo(response.data)
    } catch (err) {
      console.log('Failed to load context:', err)
    }
  }

  // FEATURE 10: Create new conversation
  const createNewConversation = async () => {
    if (!conversationTitle.trim()) return

    try {
      const response = await apiClient.post('/conversations', {
        title: conversationTitle
      })
      const newConvId = response.data.conversation_id
      setConversations([...conversations, response.data])
      setSelectedConvId(newConvId)
      setConversationTitle('')
      setCreatingNewConv(false)
      setMessages([])
    } catch (err) {
      console.error('Failed to create conversation:', err)
    }
  }

  // FEATURE 10: Send message and maintain context
  const sendMessage = async () => {
    if (!inputMessage.trim() || !selectedConvId) return

    const userMsg = inputMessage
    setInputMessage('')
    setLoading(true)

    try {
      // Add user message
      const userResponse = await apiClient.post(
        `/conversations/${selectedConvId}/messages`,
        {
          role: 'user',
          content: userMsg
        }
      )

      // Get updated messages
      await loadConversationMessages()

      // Generate assistant response
      const assistantResponse = await apiClient.post('/query/submit', {
        query: userMsg,
        session_id: `conv_${selectedConvId}`
      })

      // Add assistant response
      await apiClient.post(
        `/conversations/${selectedConvId}/messages`,
        {
          role: 'assistant',
          content: assistantResponse.data.answer || 'Unable to generate response',
          metadata: {
            confidence: assistantResponse.data.confidence,
            sources: assistantResponse.data.sources?.length || 0
          }
        }
      )

      // Reload messages and context
      await loadConversationMessages()
      await loadContextInfo()
    } catch (err) {
      console.error('Failed to send message:', err)
      setInputMessage(userMsg) // Restore input on error
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900 flex">
      {/* Sidebar - Conversations List */}
      <div className="w-80 bg-slate-800/50 border-r border-white/10 flex flex-col">
        {/* Header */}
        <div className="p-4 border-b border-white/10">
          <h2 className="text-lg font-bold text-white mb-3">💬 Conversations</h2>
          <button
            onClick={() => setCreatingNewConv(true)}
            className="w-full btn btn-primary py-2 text-sm"
          >
            + New Chat
          </button>
        </div>

        {/* New Conversation Form */}
        {creatingNewConv && (
          <div className="p-4 border-b border-white/10 space-y-2">
            <input
              type="text"
              value={conversationTitle}
              onChange={(e) => setConversationTitle(e.target.value)}
              placeholder="Chat title..."
              className="w-full input-dark text-sm p-2"
              autoFocus
            />
            <div className="flex gap-2">
              <button
                onClick={createNewConversation}
                disabled={!conversationTitle.trim()}
                className="flex-1 btn btn-primary py-1 text-sm"
              >
                Create
              </button>
              <button
                onClick={() => setCreatingNewConv(false)}
                className="flex-1 btn btn-secondary py-1 text-sm"
              >
                Cancel
              </button>
            </div>
          </div>
        )}

        {/* Conversations List */}
        <div className="flex-1 overflow-y-auto p-2 space-y-2">
          {conversations.map((conv) => (
            <button
              key={conv.conversation_id}
              onClick={() => setSelectedConvId(conv.conversation_id)}
              className={`w-full text-left p-3 rounded-lg transition ${
                selectedConvId === conv.conversation_id
                  ? 'bg-purple-500/30 border border-purple-500'
                  : 'hover:bg-white/5 border border-transparent'
              }`}
            >
              <p className="text-white font-semibold text-sm truncate">{conv.title}</p>
              <p className="text-gray-400 text-xs mt-1">{conv.message_count || 0} messages</p>
            </button>
          ))}
        </div>
      </div>

      {/* Main Chat Area */}
      <div className="flex-1 flex flex-col">
        {selectedConvId ? (
          <>
            {/* Messages */}
            <div className="flex-1 overflow-y-auto p-6 space-y-4">
              {messages.length === 0 ? (
                <div className="h-full flex items-center justify-center text-center">
                  <div>
                    <div className="text-6xl mb-4">💭</div>
                    <p className="text-gray-400">Start a conversation by typing a message</p>
                  </div>
                </div>
              ) : (
                messages.map((msg, idx) => (
                  <div
                    key={idx}
                    className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}
                  >
                    <div
                      className={`max-w-2xl p-4 rounded-lg ${
                        msg.role === 'user'
                          ? 'bg-purple-500/30 text-white border border-purple-500'
                          : 'bg-white/10 text-gray-200 border border-white/20'
                      }`}
                    >
                      <p className="text-sm">{msg.content}</p>
                      {msg.metadata && (
                        <p className="text-xs text-gray-400 mt-2">
                          📊 Confidence: {(msg.metadata.confidence * 100).toFixed(0)}% | 📚 Sources: {msg.metadata.sources}
                        </p>
                      )}
                    </div>
                  </div>
                ))
              )}
              <div ref={messagesEndRef} />
            </div>

            {/* Context Info */}
            {contextInfo && (
              <div className="px-6 py-2 bg-blue-500/10 border-t border-blue-500/30 text-xs text-blue-300">
                📌 Context: {contextInfo.message_count}/{contextInfo.max_messages} messages |
                {contextInfo.context_tokens}/{contextInfo.max_context_tokens} tokens
              </div>
            )}

            {/* Input Area */}
            <div className="p-6 bg-slate-800/50 border-t border-white/10">
              <div className="flex gap-3">
                <textarea
                  value={inputMessage}
                  onChange={(e) => setInputMessage(e.target.value)}
                  onKeyPress={(e) => {
                    if (e.key === 'Enter' && !e.shiftKey) {
                      e.preventDefault()
                      sendMessage()
                    }
                  }}
                  placeholder="Ask a question or continue the conversation..."
                  className="flex-1 input-dark p-3 text-sm resize-none h-20"
                  disabled={loading}
                />
                <button
                  onClick={sendMessage}
                  disabled={loading || !inputMessage.trim()}
                  className="self-end btn btn-primary px-6 py-3 h-20"
                >
                  {loading ? '⏳' : '📤'}
                </button>
              </div>
            </div>
          </>
        ) : (
          <div className="flex-1 flex items-center justify-center text-center">
            <div>
              <div className="text-6xl mb-4">📭</div>
              <p className="text-gray-400 mb-4">No conversations yet</p>
              <button
                onClick={() => setCreatingNewConv(true)}
                className="btn btn-primary py-2 px-6"
              >
                Start New Conversation
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
