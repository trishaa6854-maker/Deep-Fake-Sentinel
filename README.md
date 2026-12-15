# Sentinel Core — Media Forensics Backend

A modular, research-oriented FastAPI backend for multi-signal deepfake and synthetic media forensics.

## Key Features
- **Binary Signature Validation**: Inspects magic bytes and computes SHA-256 chain-of-custody hashes before processing.
- **Pluggable Inference Manager**: Asynchronous GPU-safe semaphore orchestration for AI-generation and face-manipulation detectors.
- **Video Frame Pipeline**: Extracts evenly spaced frames with timestamps via FFmpeg.
- **Tri-State Forensic Fusion Engine**: Evaluates cross-detector agreement and metadata to output calibrated assessments (*No strong indicators*, *Suspicious indicators*, or *Inconclusive*).
- **PDF Forensic Dossiers**: Generates downloadable reports with model versions, scores, and epistemic limitations.

## Quick Start
```bash
cd backend
pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8080
```

In a second terminal:
```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. The frontend proxies `/api` requests to the backend on port `8080`.

## Deploy to Render

1. Open the [Render Blueprint deploy page](https://render.com/deploy?repo=https://github.com/trishaa6854-maker/Deep-Fake-Sentinel).
2. Sign in to Render, connect the GitHub repository, and deploy the `render.yaml` Blueprint.
3. Wait for the service health check to pass, then open the `onrender.com` URL Render provides.

The free service may sleep when idle, and its local database and stored reports are ephemeral;
they may be cleared when the service restarts or redeploys. The included detector implementations
are prototype baselines, not production deepfake models.

### Optional Claude report explanations

Create an API key in the [Anthropic Console](https://console.anthropic.com/settings/keys).
Set `ANTHROPIC_API_KEY` as a secret environment variable in Render (or in `backend/.env`
for local development, based on `backend/.env.example`) and redeploy/restart the service.
Claude receives only the report assessment, detector scores, agreement summary, and limitations;
the original media is not sent. API usage may incur Anthropic charges. Set an appropriate
spending limit in the Anthropic Console. Claude's explanation is informational and does not
change the forensic verdict. The service also caps Claude requests at 25 per rolling day per
running instance; this in-memory cap resets on restart and does not replace the Anthropic spend
limit.