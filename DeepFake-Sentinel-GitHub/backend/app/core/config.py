from pathlib import Path
from pydantic_settings import BaseSettings

_BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
_REPO_ML_DIR = _BACKEND_DIR.parent / "ml"
_PARENT_ML_DIR = _BACKEND_DIR.parent.parent / "ml"
_DEFAULT_ML_DIR = _REPO_ML_DIR if _REPO_ML_DIR.exists() else _PARENT_ML_DIR


class Settings(BaseSettings):
    PROJECT_NAME: str = "Sentinel Core (DeepFake Forensics)"
    VERSION: str = "0.1.0"
    API_V1_PREFIX: str = "/api/v1"

    # Paths
    BASE_DIR: Path = _BACKEND_DIR
    ML_DIR: Path = _DEFAULT_ML_DIR
    STORAGE_DIR: Path = BASE_DIR / "storage"
    UPLOAD_DIR: Path = STORAGE_DIR / "uploads"
    HEATMAP_DIR: Path = STORAGE_DIR / "heatmaps"
    REPORT_DIR: Path = STORAGE_DIR / "reports"

    # Hardware ("auto", "cpu", or "cuda")
    DEVICE: str = "auto"

    # Security Limits
    MAX_IMAGE_BYTES: int = 15 * 1024 * 1024   # 15 MB
    MAX_VIDEO_BYTES: int = 100 * 1024 * 1024  # 100 MB
    MAX_VIDEO_SECONDS: int = 60

    # Database
    DATABASE_URL: str = f"sqlite+aiosqlite:///{BASE_DIR}/sentinel.db"

    # Forensic Thresholds
    THRESHOLD_SUSPICIOUS: float = 0.65
    THRESHOLD_INCONCLUSIVE_LOW: float = 0.35

    ANTHROPIC_API_KEY: str | None = None
    ANTHROPIC_MODEL: str = "claude-haiku-5-5"

    class Config:
        env_file = ".env"


settings = Settings()

for folder in [settings.UPLOAD_DIR, settings.HEATMAP_DIR, settings.REPORT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)