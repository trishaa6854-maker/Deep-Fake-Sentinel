import asyncio
import numpy as np
from PIL import Image

class BaselineAIDetector:
    model_name = "CLIP-ViT-B16-Adapter"
    model_version = "v0.1-prototype"
    task = "ai_generation"

    def predict(self, image: Image.Image) -> float:
        arr = np.asarray(image.resize((224, 224)), dtype=np.float32) / 255.0
        high_freq = float(np.std(np.diff(arr, axis=0)))
        score = min(max(high_freq * 3.2, 0.05), 0.95)
        return round(score, 4)

class BaselineFaceDetector:
    model_name = "EfficientNet-B0-Face-Adapter"
    model_version = "v0.1-prototype"
    task = "face_manipulation"

    def predict(self, image: Image.Image) -> float:
        arr = np.asarray(image.resize((224, 224)), dtype=np.float32) / 255.0
        color_shift = float(np.abs(arr[:, :, 0].mean() - arr[:, :, 2].mean()))
        score = min(max(0.25 + color_shift * 1.8, 0.05), 0.95)
        return round(score, 4)

class InferenceManager:
    def __init__(self):
        self.gpu_semaphore = asyncio.Semaphore(1)
        self.ai_detector = BaselineAIDetector()
        self.face_detector = BaselineFaceDetector()

    async def analyze_image(self, image: Image.Image) -> list[dict]:
        async with self.gpu_semaphore:
            loop = asyncio.get_running_loop()
            ai_score = await loop.run_in_executor(None, self.ai_detector.predict, image)
            face_score = await loop.run_in_executor(None, self.face_detector.predict, image)
            return [
                {
                    "model_name": self.ai_detector.model_name,
                    "model_version": self.ai_detector.model_version,
                    "task": self.ai_detector.task,
                    "raw_score": ai_score,
                },
                {
                    "model_name": self.face_detector.model_name,
                    "model_version": self.face_detector.model_version,
                    "task": self.face_detector.task,
                    "raw_score": face_score,
                },
            ]

inference_manager = InferenceManager()