import { BrowserRouter, Routes, Route } from 'react-router-dom'
import Layout from './components/layout'
import PagePlaceholder from './pages/PagePlaceholder'
import ImageAnalysis from './pages/ImageAnalysis'
import Results from './pages/Results'

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route path="/results/demo" element={<Results />} />
          <Route path="/" element={<PagePlaceholder title="Dashboard" />} />
          <Route path="/image" element={<ImageAnalysis />} />
          <Route path="/video" element={<PagePlaceholder title="Video Analysis" />} />
          <Route path="/reports" element={<PagePlaceholder title="Reports" />} />
          <Route path="/models" element={<PagePlaceholder title="Models" />} />
          <Route path="/about" element={<PagePlaceholder title="Methodology" />} />
        </Route>
      </Routes>
    </BrowserRouter>
  )
}