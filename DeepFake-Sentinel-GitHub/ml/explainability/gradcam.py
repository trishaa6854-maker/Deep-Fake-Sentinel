import os
import math
import argparse
import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
import timm

from ml.face_manipulation.face_detector import MediaPipeFaceDetector

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]

DEFAULT_FACE_CKPT = "ml/checkpoints/face_manipulation/effnetv2_s_ffpp_v2_best.pt"


class SentinelGradCAM:
    """
    Unified explainability engine:
      - CNNs (EfficientNet / EfficientNetV2) -> Grad-CAM++ on conv_head
      - Vision Transformers (CLIP ViT-B/16)  -> Multi-block Grad-CAM++ fusion on blocks[-3:].norm1
    Uses a smooth blue-to-red TURBO ramp (min_alpha -> max_alpha) so low-activation
    areas keep the classic cool-blue tint while hot spots glow vividly.
    """

    def __init__(self, ckpt_path: str = DEFAULT_FACE_CKPT, device: str | None = None, vit_blocks: int = 3):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)

        self.model_name = ckpt.get("model_name", "tf_efficientnetv2_s.in21k_ft_in1k")
        self.is_vit = "vit" in self.model_name.lower() or "clip" in self.model_name.lower()
        self.image_size = ckpt.get("image_size", 224 if self.is_vit else 256)

        self.model = timm.create_model(self.model_name, pretrained=False, num_classes=1)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device).eval()

        # Ensure gradients flow through hooked layers even if backbone was frozen during training
        for p in self.model.parameters():
            p.requires_grad_(True)

        mean = CLIP_MEAN if self.is_vit else IMAGENET_MEAN
        std = CLIP_STD if self.is_vit else IMAGENET_STD
        interp = transforms.InterpolationMode.BICUBIC if self.is_vit else transforms.InterpolationMode.BILINEAR

        self.transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size), interpolation=interp),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

        self._activations: dict[int, torch.Tensor] = {}
        self._gradients: dict[int, torch.Tensor] = {}
        self._handles = []

        if self.is_vit:
            target_layers = [blk.norm1 for blk in self.model.blocks[-vit_blocks:]]
        else:
            target_layers = [self.model.conv_head]

        for idx, layer in enumerate(target_layers):
            self._handles.append(layer.register_forward_hook(self._make_fwd_hook(idx)))
            self._handles.append(layer.register_full_backward_hook(self._make_bwd_hook(idx)))

        self.num_layers = len(target_layers)

    def _make_fwd_hook(self, idx: int):
        def hook(module, inp, output):
            self._activations[idx] = output.detach()
        return hook

    def _make_bwd_hook(self, idx: int):
        def hook(module, grad_input, grad_output):
            self._gradients[idx] = grad_output[0].detach()
        return hook

    @staticmethod
    def _gradcam_pp(acts: torch.Tensor, grads: torch.Tensor) -> np.ndarray:
        """Computes Grad-CAM++ map from [1, C, H, W] activations and gradients."""
        grads_sq = grads.pow(2)
        grads_cu = grads.pow(3)
        sum_acts = acts.sum(dim=(2, 3), keepdim=True)

        eps = 1e-7
        alpha_denom = 2.0 * grads_sq + sum_acts * grads_cu + eps
        alpha = grads_sq / alpha_denom

        positive_grads = torch.relu(grads)
        weights = (alpha * positive_grads).sum(dim=(2, 3), keepdim=True)

        cam = (weights * acts).sum(dim=1, keepdim=True)
        cam = torch.relu(cam).squeeze().cpu().numpy()

        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam

    def _compute_raw_cam(self) -> np.ndarray:
        if not self.is_vit:
            return self._gradcam_pp(self._activations[0], self._gradients[0])

        # Multi-block fusion for CLIP ViT-B/16 (higher weight on deeper blocks)
        block_weights = np.linspace(0.25, 0.45, self.num_layers)
        block_weights = block_weights / block_weights.sum()

        fused_cam = None
        for idx in range(self.num_layers):
            acts = self._activations[idx][:, 1:, :]  # drop CLS token
            grads = self._gradients[idx][:, 1:, :]
            grid = int(math.sqrt(acts.shape[1]))

            acts_2d = acts.reshape(1, grid, grid, -1).permute(0, 3, 1, 2)
            grads_2d = grads.reshape(1, grid, grid, -1).permute(0, 3, 1, 2)

            cam_i = self._gradcam_pp(acts_2d, grads_2d)
            fused_cam = block_weights[idx] * cam_i if fused_cam is None else fused_cam + block_weights[idx] * cam_i

        if fused_cam.max() > 0:
            fused_cam = (fused_cam - fused_cam.min()) / (fused_cam.max() - fused_cam.min() + 1e-8)
        return fused_cam

    def _render_polished_overlay(
        self,
        base_rgb: Image.Image,
        cam: np.ndarray,
        min_alpha: float = 0.28,
        max_alpha: float = 0.62,
    ) -> tuple[np.ndarray, Image.Image]:
        w, h = base_rgb.size

        # Upscale smoothly and apply proportional Gaussian blur to remove grid edges
        cam_resized = cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC)
        divisor = 14 if self.is_vit else 18
        ksize = max(11, (min(w, h) // divisor) | 1)
        cam_smooth = cv2.GaussianBlur(cam_resized, (ksize, ksize), 0)

        if cam_smooth.max() > 0:
            cam_smooth = (cam_smooth - cam_smooth.min()) / (cam_smooth.max() - cam_smooth.min() + 1e-8)

        # Keep the full 0..1 spectrum so cool blue/cyan tones stay intact
        cam_uint8 = np.uint8(255 * cam_smooth)
        heatmap_rgb = cv2.cvtColor(cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)

        # Smooth alpha ramp: subtle translucent blue in low areas, vivid red/yellow in hot spots
        alpha_mask = min_alpha + (max_alpha - min_alpha) * (cam_smooth ** 0.9)
        alpha_mask = alpha_mask[..., None]

        base_np = np.array(base_rgb, dtype=np.float32)
        blended = (1.0 - alpha_mask) * base_np + alpha_mask * heatmap_rgb.astype(np.float32)
        blended = np.clip(blended, 0, 255).astype(np.uint8)

        return cam_smooth, Image.fromarray(blended)

    def generate(self, pil_img: Image.Image, min_alpha: float = 0.28, max_alpha: float = 0.62) -> dict:
        rgb_img = pil_img.convert("RGB")
        tensor = self.transform(rgb_img).unsqueeze(0).to(self.device)
        tensor.requires_grad_(True)

        self._activations.clear()
        self._gradients.clear()
        self.model.zero_grad(set_to_none=True)

        logit = self.model(tensor)
        fake_prob = float(torch.sigmoid(logit).item())
        logit.backward()

        raw_cam = self._compute_raw_cam()
        cam_clean, overlay_pil = self._render_polished_overlay(
            rgb_img, raw_cam, min_alpha=min_alpha, max_alpha=max_alpha
        )

        return {
            "model_type": "vit_multiblock" if self.is_vit else "cnn_gradcam_pp",
            "fake_prob": round(fake_prob, 4),
            "label": "FAKE" if fake_prob >= 0.5 else "REAL",
            "heatmap": cam_clean,
            "overlay_pil": overlay_pil,
        }

    def close(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()


def save_side_by_side(original: Image.Image, overlay: Image.Image, out_path: str):
    w, h = original.size
    canvas = Image.new("RGB", (w * 2, h))
    canvas.paste(original, (0, 0))
    canvas.paste(overlay, (w, 0))
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=95)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Grad-CAM++ / Multi-Block ViT heatmaps.")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--ckpt", default=DEFAULT_FACE_CKPT, help="Path to CNN or CLIP ViT checkpoint")
    parser.add_argument("--out", default="outputs/gradcam_result.jpg", help="Output side-by-side image path")
    parser.add_argument("--use-mediapipe", action="store_true", help="Crop largest face first")
    args = parser.parse_args()

    img = Image.open(args.image).convert("RGB")

    if args.use_mediapipe:
        detector = MediaPipeFaceDetector(min_detection_confidence=0.5, margin=0.25)
        faces = detector.detect_and_crop(img)
        detector.close()
        if not faces:
            raise SystemExit("No face detected in the input image.")
        target_img = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])).crop
    else:
        target_img = img

    gradcam = SentinelGradCAM(ckpt_path=args.ckpt)
    result = gradcam.generate(target_img)
    gradcam.close()

    save_side_by_side(target_img, result["overlay_pil"], args.out)
    print(f"Model Type : {result['model_type'].upper()}")
    print(f"Prediction : {result['label']} (fake_prob={result['fake_prob']:.4f})")
    print(f"Saved visual to: {args.out}")