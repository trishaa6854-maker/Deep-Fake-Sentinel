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