import axios from 'axios'

// Create axios instance with base URL
const apiClient = axios.create({
  baseURL: '/api',  // This will proxy to http://localhost:8000/api
  headers: {
    'Content-Type': 'application/json',
  },
  timeout: 120000,  // 2 minutes for long-running queries
})

// Add request interceptor for auth token
apiClient.interceptors.request.use(
  (config) => {
    const token = localStorage.getItem('access_token')
    if (token) {
      config.headers.Authorization = `Bearer ${token}`
    }
    return config
  },
  (error) => {
    return Promise.reject(error)
  }
)

// Add response interceptor for error handling
apiClient.interceptors.response.use(
  (response) => response,
  (error) => {
    if (error.response?.status === 401) {
      // Token expired or invalid
      localStorage.removeItem('access_token')
      localStorage.removeItem('user_info')
      window.location.href = '/login'
    }
    // Handle timeout errors
    if (error.code === 'ECONNABORTED') {
      console.error('Request timeout - query is taking too long')
    }
    return Promise.reject(error)
  }
)

export default apiClient
