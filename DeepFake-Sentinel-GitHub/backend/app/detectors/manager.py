import asyncio
import inspect
import sys
from pathlib import Path
import torch
from PIL import Image

from app.core.config import settings

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CANDIDATE_ML_DIRS = [
    getattr(settings, "ML_DIR", None),
    _REPO_ROOT / "ml",
    _REPO_ROOT.parent / "ml",
]
ML_DIR = next((Path(p) for p in _CANDIDATE_ML_DIRS if p and Path(p).exists()), _REPO_ROOT.parent / "ml")
ML_ROOT = ML_DIR.parent

if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from ml.inference.image_sentinel import ImageSentinel


def _resolve_device() -> str:
    pref = getattr(settings, "DEVICE", "auto").lower()
    if pref == "cpu":
        return "cpu"
    if pref == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


class InferenceManager:
    def __init__(self):
        self.gpu_semaphore = asyncio.Semaphore(1)
        self.device = _resolve_device()
        self.ai_model_name = "Sentinel-Vision v2"
        self.ai_model_version = "v2.0"
        self.face_model_name = "Sentinel-Face v2"
        self.face_model_version = "v2.0"

        init_kwargs = {
            "image_ckpt": str(ML_DIR / "checkpoints" / "image_detection" / "clip_vit_b16_v2_best.pt"),
            "face_ckpt": str(ML_DIR / "checkpoints" / "face_manipulation" / "effnetv2_s_ffpp_v2_best.pt"),
            "image_threshold": 0.55,
            "face_threshold": 0.60,
        }
        sig = inspect.signature(ImageSentinel.__init__)
        if "device" in sig.parameters:
            init_kwargs["device"] = self.device
        if "face_detector_ckpt" in sig.parameters:
            init_kwargs["face_detector_ckpt"] = str(
                ML_DIR / "checkpoints" / "face_detection" / "blaze_face_short_range.tflite"
            )

        self.sentinel = ImageSentinel(**init_kwargs)
        warmup = Image.new("RGB", (256, 256), color=(128, 128, 128))
        self.sentinel.analyze(warmup, include_gradcam=True, encode_base64=False)

    def _run_sync(self, image: Image.Image, include_gradcam: bool = True) -> dict:
        rgb = image.convert("RGB")
        w, h = rgb.size
        res = self.sentinel.analyze(rgb, include_gradcam=include_gradcam, encode_base64=False)

        ai_score = float(res["whole_image"]["fake_prob"])
        faces = res.get("faces", [])
        face_score = max((float(f["fake_prob"]) for f in faces), default=0.0)

        norm_faces = []
        for idx, f in enumerate(faces):
            x1, y1, x2, y2 = f["bbox"]
            norm_faces.append(
                {
                    "id": f"face-{idx + 1}",
                    "x": round(max(0.0, x1 / max(w, 1)), 4),
                    "y": round(max(0.0, y1 / max(h, 1)), 4),
                    "width": round(max(0.0, (x2 - x1) / max(w, 1)), 4),
                    "height": round(max(0.0, (y2 - y1) / max(h, 1)), 4),
                    "score": float(f["fake_prob"]),
                }
            )

        return {
            "detector_outputs": [
                {
                    "model_name": self.ai_model_name,
                    "model_version": self.ai_model_version,
                    "task": "ai_generation",
                    "raw_score": round(ai_score, 4),
                },
                {
                    "model_name": self.face_model_name,
                    "model_version": self.face_model_version,
                    "task": "face_manipulation",
                    "raw_score": round(face_score, 4),
                },
            ],
            "faces": norm_faces,
            "faces_detected": len(norm_faces),
            "combined_gradcam": res.get("combined_gradcam"),
        }

    async def analyze_image(self, image: Image.Image, include_gradcam: bool = True) -> dict:
        async with self.gpu_semaphore:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(None, self._run_sync, image, include_gradcam)


inference_manager = InferenceManager()
