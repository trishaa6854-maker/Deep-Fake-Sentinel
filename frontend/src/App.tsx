import { BrowserRouter, Routes, Route } from 'react-router-dom'
import Layout from './components/layout'
import ImageAnalysis from './pages/ImageAnalysis'
import Results from './pages/Results'
import VideoAnalysis from './pages/VideoAnalysis'
import Models from './pages/Models'
import Reports from './pages/Reports'
import Dashboard from './pages/Dashboard'

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route path="/results/demo" element={<Results />} />
          <Route path="/results/backend" element={<Results />} />
          <Route path="/" element={<Dashboard />} />
          <Route path="/image" element={<ImageAnalysis />} />
          <Route path="/video" element={<VideoAnalysis />} />
          <Route path="/reports" element={<Reports />} />
          <Route path="/models" element={<Models />} />
        </Route>
      </Routes>
    </BrowserRouter>
  )
}