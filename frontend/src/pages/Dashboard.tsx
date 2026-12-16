import { useState } from 'react'
import { Link } from 'react-router-dom'

function ImageIcon() {
  return <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true"><rect x="3" y="4" width="18" height="16" rx="3"/><circle cx="8.5" cy="9" r="1.5"/><path d="m21 15-5-5L5 20"/></svg>
}

function VideoIcon() {
  return <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true"><rect x="3" y="5" width="14" height="14" rx="3"/><path d="m17 10 4-2v8l-4-2z"/></svg>
}

export default function Dashboard() {
  const [showGuide, setShowGuide] = useState(false)

  return (
    <div className="dashboard home-dashboard">
      <section className="welcome-hero">
        <div className="welcome-copy">
          <span className="welcome-label"><i /> MEDIA INTEGRITY WORKSPACE</span>
          <h2>See beyond<br />the surface.</h2>
          <p>Check images and videos for signs of manipulation. Review detector findings, inspect visual evidence, and keep a traceable report.</p>
          <Link to="/image" className="welcome-primary-link">
            Analyze an image <span aria-hidden="true">→</span>
          </Link>
          <button className="hero-guide-button" onClick={() => setShowGuide((shown) => !shown)} aria-expanded={showGuide} aria-controls="analysis-guide">
            {showGuide ? 'Close the quick guide' : 'Need a hand? View the quick guide'} <span aria-hidden="true">{showGuide ? '−' : '↗'}</span>
          </button>
        </div>
        <div className="welcome-art" aria-hidden="true">
          <div className="art-grid" />
          <div className="art-ring ring-one" /><div className="art-ring ring-two" />
          <div className="art-scan"><span /><i /></div>
          <span className="art-point point-one" /><span className="art-point point-two" />
          <div className="art-status"><i /><span>READY TO ANALYZE</span></div>
          <div className="art-index">DS / 01</div>
        </div>
      </section>

      {showGuide && <section className="guide-panel" id="analysis-guide">
        <div className="guide-step"><span>01</span><div><strong>Choose media</strong><p>Select the format you want to inspect.</p><div className="guide-links"><Link to="/image">Choose an image <span aria-hidden="true">→</span></Link><Link to="/video">Choose a video <span aria-hidden="true">→</span></Link></div></div></div>
        <div className="guide-step"><span>02</span><div><strong>Review findings</strong><p>Compare detector outputs and visual evidence.</p></div></div>
        <div className="guide-step"><span>03</span><div><strong>Save the report</strong><p>Keep a traceable record of the analysis.</p></div></div>
      </section>}

      <section className="start-section">
        <div className="section-heading">
          <div><p className="section-kicker">Start here</p><h2>What would you like to check?</h2></div>
          <span className="item-count">Choose a format to begin</span>
        </div>
        <div className="analysis-grid">
          <Link to="/image" className="analysis-card analysis-card-blue home-action-card">
            <div className="card-icon"><ImageIcon /></div>
            <div><p className="card-title">Analyze an image</p><p className="card-copy">JPG, PNG or WebP <span>·</span> Up to 10 MB</p></div>
            <span className="card-arrow" aria-hidden="true">↗</span>
          </Link>
          <Link to="/video" className="analysis-card analysis-card-violet home-action-card">
            <div className="card-icon"><VideoIcon /></div>
            <div><p className="card-title">Analyze a video</p><p className="card-copy">MP4 or MOV <span>·</span> Up to 100 MB</p></div>
            <span className="card-arrow" aria-hidden="true">↗</span>
          </Link>
        </div>
      </section>

      <section className="workflow-section">
        <div className="workflow-heading"><div><p className="section-kicker">A clear process</p><h2>From upload to insight</h2></div><Link to="/models">Meet the detectors <span aria-hidden="true">→</span></Link></div>
        <div className="workflow-steps">
          <article><span className="workflow-number">01</span><div className="workflow-line" /><h3>Upload</h3><p>Choose the image or video you want to inspect.</p></article>
          <article><span className="workflow-number">02</span><div className="workflow-line" /><h3>Analyze</h3><p>Available detectors look for different manipulation signals.</p></article>
          <article><span className="workflow-number">03</span><div className="workflow-line" /><h3>Review</h3><p>Explore the findings, limitations, and downloadable report.</p></article>
        </div>
      </section>

      <section className="dashboard-footnote">
        <span className="footnote-icon" aria-hidden="true">i</span>
        <p><strong>Automated findings are a starting point.</strong> Detectors can be wrong. Review the evidence and limitations before making a decision.</p>
        <Link to="/reports">View reports <span aria-hidden="true">→</span></Link>
      </section>
    </div>
  )
}
