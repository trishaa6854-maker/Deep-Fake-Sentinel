# DeepFake Sentinel

Multi-model media forensics platform combining **Sentinel-Vision v2** (whole-image AI-generation detection) and **Sentinel-Face v2** (facial manipulation detection) with spatial Grad-CAM++ attribution and A4 forensic reporting.

## Repository Structure

- `frontend/` - React, TypeScript, Vite, and Tailwind CSS web interface
- `backend/` - FastAPI inference API, fusion engine, SQLite report store, and PDF export
- `ml/` - PyTorch inference pipeline (`image_sentinel.py`), Grad-CAM++ explainability, face detection, and training scripts

## Setup & Running Locally

### 1. Model Checkpoints (`ml/`)
Download the two pretrained checkpoint files from the team release link and place them in:
- `ml/checkpoints/image_detection/clip_vit_b16_v2_best.pt`
- `ml/checkpoints/face_manipulation/effnetv2_s_ffpp_v2_best.pt`

### 2. Backend (`backend/`)
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8080
```
*(Uses CUDA automatically on NVIDIA GPUs and falls back to CPU when `DEVICE="auto"`.)*

### 3. Frontend (`frontend/`)
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` in your browser.
