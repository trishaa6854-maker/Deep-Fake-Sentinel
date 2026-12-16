from contextlib import asynccontextmanager
import os
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from app.api.v1.routes import router as v1_router
from app.core.config import settings
from app.database.db import init_db

@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    yield

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static/heatmaps", StaticFiles(directory=str(settings.HEATMAP_DIR)), name="heatmaps")
app.include_router(v1_router, prefix=settings.API_V1_PREFIX)

frontend_dist = os.environ.get("FRONTEND_DIST_DIR")
if frontend_dist:
    frontend_path = Path(frontend_dist)
    if not frontend_path.is_dir():
        raise RuntimeError(f"Frontend build directory does not exist: {frontend_path}")
    app.mount("/", StaticFiles(directory=str(frontend_path), html=True), name="frontend")