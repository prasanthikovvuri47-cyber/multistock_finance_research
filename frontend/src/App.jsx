
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom'

import Login from './pages/auth/Login'
import Register from './pages/auth/Register'
import Dashboard from './pages/dashboard/Dashboard'
import StockDetails from './pages/dashboard/StockDetails'
import Agents from './pages/Agents'
import AgentDetail from './pages/AgentDetail'
import Report from './pages/Report'
import ProtectedRoute from './routes/ProtectedRoute'

function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route
          path="/"
          element={<Navigate to="/login" replace />}
        />

        <Route
          path="/login"
          element={<Login />}
        />

        <Route
          path="/register"
          element={<Register />}
        />

        <Route
          path="/dashboard"
          element={
            <ProtectedRoute>
              <Dashboard />
            </ProtectedRoute>
          }
        />

        {/* Stock details route used by Dashboard */}
        <Route
          path="/stock/:symbol"
          element={
            <ProtectedRoute>
              <StockDetails />
            </ProtectedRoute>
          }
        />

        <Route
          path="/report/:taskId"
          element={
            <ProtectedRoute>
              <Report />
            </ProtectedRoute>
          }
        />

        <Route
          path="/research/:taskId/agents/fundamental"
          element={
            <ProtectedRoute>
              <AgentDetail agentKey="fundamental" />
            </ProtectedRoute>
          }
        />

        <Route
          path="/research/:taskId/agents/fundamental-ml"
          element={
            <ProtectedRoute>
              <AgentDetail agentKey="fundamental-ml" />
            </ProtectedRoute>
          }
        />

        <Route
          path="/research/:taskId/agents/technical"
          element={
            <ProtectedRoute>
              <AgentDetail agentKey="technical" />
            </ProtectedRoute>
          }
        />

        <Route
          path="/research/:taskId/agents/news"
          element={
            <ProtectedRoute>
              <AgentDetail agentKey="news" />
            </ProtectedRoute>
          }
        />

        <Route
          path="/research/:taskId/agents/risk"
          element={
            <ProtectedRoute>
              <AgentDetail agentKey="risk" />
            </ProtectedRoute>
          }
        />

        <Route
          path="/research/:taskId/agents/har-rv"
          element={
            <ProtectedRoute>
              <AgentDetail agentKey="har-rv" />
            </ProtectedRoute>
          }
        />

        <Route
          path="/research/:symbol/agents"
          element={
            <ProtectedRoute>
              <Agents />
            </ProtectedRoute>
          }
        />

        {/* Backward compatibility for older stock links */}
        <Route
          path="/stocks/:symbol"
          element={
            <ProtectedRoute>
              <StockDetails />
            </ProtectedRoute>
          }
        />

        <Route
          path="*"
          element={<Navigate to="/login" replace />}
        />
      </Routes>
    </BrowserRouter>
  )
}

export default App
