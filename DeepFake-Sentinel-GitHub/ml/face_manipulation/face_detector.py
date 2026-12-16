import os
import urllib.request
from dataclasses import dataclass
from typing import List, Tuple
import cv2
import numpy as np
from PIL import Image
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)
DEFAULT_MODEL_PATH = "ml/checkpoints/face_detection/blaze_face_short_range.tflite"


def ensure_model_downloaded(model_path: str = DEFAULT_MODEL_PATH) -> str:
    if not os.path.exists(model_path):
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        print(f"Downloading MediaPipe face detector model to {model_path}...")
        urllib.request.urlretrieve(MODEL_URL, model_path)
    return model_path


@dataclass
class DetectedFace:
    face_id: int
    bbox: Tuple[int, int, int, int]          # (x1, y1, x2, y2) with margin in pixel coords
    raw_bbox: Tuple[int, int, int, int]      # Tight MediaPipe box for UI overlay
    confidence: float
    crop: Image.Image                        # RGB PIL image ready for classifier


class MediaPipeFaceDetector:
    """Detects faces and extracts margin-padded crops using MediaPipe Tasks API."""

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        margin: float = 0.25,
        model_path: str = DEFAULT_MODEL_PATH,
    ):
        self.margin = margin
        resolved_path = ensure_model_downloaded(model_path)

        base_options = mp_python.BaseOptions(model_asset_path=resolved_path)
        options = vision.FaceDetectorOptions(
            base_options=base_options,
            min_detection_confidence=min_detection_confidence,
        )
        self.detector = vision.FaceDetector.create_from_options(options)

    def detect_and_crop(self, image: Image.Image) -> List[DetectedFace]:
        """Runs face detection on a PIL Image and returns a list of DetectedFace objects."""
        rgb_image = image.convert("RGB")
        np_img = np.ascontiguousarray(np.array(rgb_image, dtype=np.uint8))
        img_h, img_w = np_img.shape[:2]

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np_img)
        result = self.detector.detect(mp_image)
        if not result.detections:
            return []

        faces: List[DetectedFace] = []

        for idx, detection in enumerate(result.detections):
            box = detection.bounding_box
            score = float(detection.categories[0].score) if detection.categories else 0.0

            rx1 = max(0, int(box.origin_x))
            ry1 = max(0, int(box.origin_y))
            rw = int(box.width)
            rh = int(box.height)
            rx2 = min(img_w, rx1 + rw)
            ry2 = min(img_h, ry1 + rh)

            if rx2 <= rx1 or ry2 <= ry1:
                continue

            pad_x = int(rw * self.margin)
            pad_y = int(rh * self.margin)
            x1 = max(0, rx1 - pad_x)
            y1 = max(0, ry1 - pad_y)
            x2 = min(img_w, rx2 + pad_x)
            y2 = min(img_h, ry2 + pad_y)

            crop = rgb_image.crop((x1, y1, x2, y2))

            faces.append(
                DetectedFace(
                    face_id=idx,
                    bbox=(x1, y1, x2, y2),
                    raw_bbox=(rx1, ry1, rx2, ry2),
                    confidence=round(score, 4),
                    crop=crop,
                )
            )

        faces.sort(key=lambda f: f.raw_bbox[0])
        for new_id, f in enumerate(faces):
            f.face_id = new_id

        return faces

    def draw_boxes(self, image: Image.Image, faces: List[DetectedFace]) -> Image.Image:
        """Returns a copy of the image with face bounding boxes and IDs drawn."""
        canvas = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
        for face in faces:
            x1, y1, x2, y2 = face.raw_bbox
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 180), 2)
            label = f"Face #{face.face_id} ({face.confidence:.2f})"
            cv2.putText(
                canvas, label, (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 180), 2,
            )
        return Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))

    def close(self):
        self.detector.close()


if __name__ == "__main__":
    import glob

    sample_paths = glob.glob("datasets/openfake_5k/images/*.jpg")[:10]
    if not sample_paths:
        print("No sample images found in datasets/openfake_5k/images/.")
        raise SystemExit(1)

    out_dir = "experiments/face_crop_test"
    os.makedirs(out_dir, exist_ok=True)

    detector = MediaPipeFaceDetector(min_detection_confidence=0.5, margin=0.25)

    for path in sample_paths:
        img = Image.open(path)
        faces = detector.detect_and_crop(img)
        base = os.path.splitext(os.path.basename(path))[0]
        print(f"{base}.jpg -> Detected {len(faces)} face(s)")

        if faces:
            annotated = detector.draw_boxes(img, faces)
            annotated.save(os.path.join(out_dir, f"{base}_boxes.jpg"))
            for f in faces:
                print(f"   Face #{f.face_id} | conf={f.confidence} | crop_size={f.crop.size} | bbox={f.bbox}")
                f.crop.save(os.path.join(out_dir, f"{base}_face{f.face_id}.jpg"))

    detector.close()
    print(f"\nVisual check saved to: {out_dir}")