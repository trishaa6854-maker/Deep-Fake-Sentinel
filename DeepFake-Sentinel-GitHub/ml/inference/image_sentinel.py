import os
import io
import json
import time
import base64
import argparse
from typing import Any
import cv2
import numpy as np
from PIL import Image
import torch

from ml.face_manipulation.face_detector import MediaPipeFaceDetector
from ml.explainability.gradcam import SentinelGradCAM
from pathlib import Path

_ML_DIR = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE_CKPT = str(_ML_DIR / "checkpoints" / "image_detection" / "clip_vit_b16_v2_best.pt")
DEFAULT_FACE_CKPT = str(_ML_DIR / "checkpoints" / "face_manipulation" / "effnetv2_s_ffpp_v2_best.pt")


def pil_to_base64(img: Image.Image, quality: int = 92) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


class ImageSentinel:
    """
    Unified inference engine for Image Sentinel:
      1. Whole-image AI/diffusion detection (CLIP ViT-B/16)
      2. Face detection (MediaPipe) + Facial manipulation detection (EfficientNetV2-S)
      3. Single confidence-weighted, feathered combined Grad-CAM overlay on the full image
    """

    def __init__(
        self,
        image_ckpt: str = DEFAULT_IMAGE_CKPT,
        face_ckpt: str = DEFAULT_FACE_CKPT,
        image_threshold: float = 0.50,
        face_threshold: float = 0.60,
        device: str | None = None,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.image_threshold = image_threshold
        self.face_threshold = face_threshold

        self.image_engine = SentinelGradCAM(ckpt_path=image_ckpt, device=str(self.device))
        self.face_engine = SentinelGradCAM(ckpt_path=face_ckpt, device=str(self.device))
        self.face_detector = MediaPipeFaceDetector(min_detection_confidence=0.5, margin=0.25)

    @torch.no_grad()
    def _predict_fast(self, engine: SentinelGradCAM, pil_img: Image.Image) -> float:
        tensor = engine.transform(pil_img.convert("RGB")).unsqueeze(0).to(self.device)
        logit = engine.model(tensor)
        return round(float(torch.sigmoid(logit).item()), 4)

    @staticmethod
    def _fuse_and_render_combined_cam(
        base_rgb: Image.Image,
        image_cam: np.ndarray,
        image_prob: float,
        face_cams: list[tuple[list[int], np.ndarray, float]],
        min_alpha: float = 0.28,
        max_alpha: float = 0.64,
    ) -> Image.Image:
        """
        Blends confidence-weighted whole-image and face heatmaps onto a single
        full-resolution canvas with feathered elliptical face masks.
        """
        w, h = base_rgb.size

        # 1. Start with confidence-weighted whole-image activation map
        if image_cam.shape != (h, w):
            image_cam = cv2.resize(image_cam, (w, h), interpolation=cv2.INTER_CUBIC)
        combined_map = np.clip(image_cam.astype(np.float32) * float(image_prob), 0.0, 1.0)

        # 2. Feather each confidence-weighted face heatmap into its bounding box
        for bbox, f_cam, f_prob in face_cams:
            x1 = max(0, min(w, int(bbox[0])))
            y1 = max(0, min(h, int(bbox[1])))
            x2 = max(0, min(w, int(bbox[2])))
            y2 = max(0, min(h, int(bbox[3])))
            bw, bh = x2 - x1, y2 - y1
            if bw <= 1 or bh <= 1:
                continue

            f_resized = cv2.resize(f_cam.astype(np.float32), (bw, bh), interpolation=cv2.INTER_CUBIC)

            # Smooth radial falloff (1.0 inside core face -> 0.0 at box borders)
            yy, xx = np.ogrid[-1.0:1.0:complex(0, bh), -1.0:1.0:complex(0, bw)]
            dist = np.sqrt(xx ** 2 + yy ** 2)
            feather = np.clip((1.0 - dist) / 0.35, 0.0, 1.0)
            feather = (feather * feather * (3.0 - 2.0 * feather)).astype(np.float32)

            weighted_face = np.clip(f_resized * float(f_prob), 0.0, 1.0) * feather
            combined_map[y1:y2, x1:x2] = np.maximum(combined_map[y1:y2, x1:x2], weighted_face)

        # 3. Light proportional blur to unify the transitions cleanly
        ksize = max(9, (min(w, h) // 24) | 1)
        combined_map = cv2.GaussianBlur(combined_map, (ksize, ksize), 0)
        combined_map = np.clip(combined_map, 0.0, 1.0)

        # 4. Render TURBO colormap with blue-to-red alpha ramp
        cam_uint8 = np.uint8(255 * combined_map)
        heatmap_rgb = cv2.cvtColor(cv2.applyColorMap(cam_uint8, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)

        alpha_mask = (min_alpha + (max_alpha - min_alpha) * (combined_map ** 0.9))[..., None]
        base_np = np.array(base_rgb, dtype=np.float32)
        blended = (1.0 - alpha_mask) * base_np + alpha_mask * heatmap_rgb.astype(np.float32)
        blended = np.clip(blended, 0, 255).astype(np.uint8)

        return Image.fromarray(blended)

    def analyze(
        self,
        image: Image.Image | str,
        include_gradcam: bool = True,
        include_branch_gradcams: bool = False,
        encode_base64: bool = True,
        max_faces: int = 5,
    ) -> dict[str, Any]:
        """
        Runs full Image Sentinel analysis on a PIL Image or file path.
        Returns a JSON-serializable dict with a single unified `combined_gradcam`.
        """
        t0 = time.perf_counter()
        pil_img = Image.open(image).convert("RGB") if isinstance(image, str) else image.convert("RGB")

        # 1. Whole-Image AI Detection (CLIP ViT-B/16)
        if include_gradcam:
            img_res = self.image_engine.generate(pil_img)
            image_prob = img_res["fake_prob"]
            image_cam = img_res["heatmap"]
            image_overlay = img_res["overlay_pil"]
        else:
            image_prob = self._predict_fast(self.image_engine, pil_img)
            image_cam = None
            image_overlay = None

        image_is_fake = image_prob >= self.image_threshold

        # 2. Face Detection + Manipulation Analysis (MediaPipe + EfficientNetV2-S)
        detected_faces = self.face_detector.detect_and_crop(pil_img)
        detected_faces.sort(
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
            reverse=True,
        )
        detected_faces = detected_faces[:max_faces]

        face_results = []
        face_cams_for_fusion = []

        for idx, face in enumerate(detected_faces):
            bbox_list = [int(v) for v in face.bbox]
            if include_gradcam:
                f_res = self.face_engine.generate(face.crop)
                f_prob = f_res["fake_prob"]
                f_overlay = f_res["overlay_pil"]
                face_cams_for_fusion.append((bbox_list, f_res["heatmap"], f_prob))
            else:
                f_prob = self._predict_fast(self.face_engine, face.crop)
                f_overlay = None

            entry: dict[str, Any] = {
                "face_index": idx,
                "bbox": bbox_list,
                "fake_prob": f_prob,
                "is_fake": f_prob >= self.face_threshold,
            }
            if include_gradcam and include_branch_gradcams and f_overlay is not None:
                entry["gradcam"] = pil_to_base64(f_overlay) if encode_base64 else f_overlay
            face_results.append(entry)

        # 3. Unified Risk Score & Verdict
        max_face_prob = max((f["fake_prob"] for f in face_results), default=0.0)
        any_face_fake = any(f["is_fake"] for f in face_results)
        overall_fake_prob = round(max(image_prob, max_face_prob), 4)

        if image_is_fake and any_face_fake:
            verdict = "FAKE"
            reason = "Both whole-image AI generation and facial manipulation detected."
        elif any_face_fake:
            verdict = "FAKE"
            reason = "Facial manipulation detected."
        elif image_is_fake:
            verdict = "FAKE"
            reason = "Whole-image AI generation detected."
        else:
            verdict = "REAL"
            reason = "No significant AI generation or facial manipulation detected."

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

        response: dict[str, Any] = {
            "verdict": verdict,
            "reason": reason,
            "overall_fake_prob": overall_fake_prob,
            "latency_ms": elapsed_ms,
            "whole_image": {
                "fake_prob": image_prob,
                "threshold": self.image_threshold,
                "is_fake": image_is_fake,
            },
            "faces_detected": len(face_results),
            "faces": face_results,
        }

        if include_gradcam and image_cam is not None:
            combined_pil = self._fuse_and_render_combined_cam(
                pil_img, image_cam, image_prob, face_cams_for_fusion
            )
            response["combined_gradcam"] = (
                pil_to_base64(combined_pil) if encode_base64 else combined_pil
            )
            if include_branch_gradcams and image_overlay is not None:
                response["whole_image"]["gradcam"] = (
                    pil_to_base64(image_overlay) if encode_base64 else image_overlay
                )

        return response

    def close(self):
        self.image_engine.close()
        self.face_engine.close()
        self.face_detector.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run unified Image Sentinel inference with combined Grad-CAM.")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--out-dir", default="outputs/sentinel_combined", help="Folder to save Grad-CAM overlay")
    parser.add_argument("--no-gradcam", action="store_true", help="Skip Grad-CAM for faster inference")
    args = parser.parse_args()

    sentinel = ImageSentinel()
    result = sentinel.analyze(
        args.image,
        include_gradcam=not args.no_gradcam,
        encode_base64=False,
    )
    sentinel.close()

    os.makedirs(args.out_dir, exist_ok=True)

    if "combined_gradcam" in result:
        combined_path = os.path.join(args.out_dir, "combined_gradcam.jpg")
        result.pop("combined_gradcam").save(combined_path, quality=95)
        result["combined_gradcam_path"] = combined_path

    print(json.dumps(result, indent=2))