import os
import sys
import argparse
import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
import timm

from ml.face_manipulation.face_detector import MediaPipeFaceDetector


CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

CLIP_CKPT = "ml/checkpoints/image_detection/clip_vit_b16_expanded_best.pt"
FACE_CKPT = "ml/checkpoints/face_manipulation/efficientnet_b0_faces_best.pt"


def load_binary_model(ckpt_path: str, default_arch: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch = ckpt.get("model_name", default_arch)
    model = timm.create_model(arch, pretrained=False, num_classes=1)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model


def get_transforms():
    clip_tf = transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
    ])
    face_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return clip_tf, face_tf


@torch.no_grad()
def predict_prob(model, pil_img: Image.Image, tf, device: torch.device) -> float:
    tensor = tf(pil_img.convert("RGB")).unsqueeze(0).to(device)
    logit = model(tensor)
    return float(torch.sigmoid(logit).item())


def collect_images(target: str):
    exts = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
    if os.path.isfile(target):
        return [target]
    if os.path.isdir(target):
        return [
            os.path.join(target, f)
            for f in sorted(os.listdir(target))
            if f.lower().endswith(exts)
        ]
    return []


def draw_annotated(image: Image.Image, faces_results, ai_prob: float) -> Image.Image:
    canvas = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)

    # Top banner with whole-image AI score
    banner_color = (0, 0, 220) if ai_prob >= 0.5 else (0, 180, 0)
    cv2.putText(
        canvas,
        f"AI-Gen Prob: {ai_prob * 100:.1f}%",
        (12, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        banner_color,
        2,
    )

    for face, face_prob in faces_results:
        x1, y1, x2, y2 = face.raw_bbox
        color = (0, 0, 255) if face_prob >= 0.5 else (0, 255, 120)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f"Face #{face.face_id}: {face_prob * 100:.1f}% fake"
        cv2.putText(
            canvas,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )

    return Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))


def main():
    parser = argparse.ArgumentParser(description="Test Image Sentinel models on custom images.")
    parser.add_argument("path", help="Path to a single image or a folder of images")
    parser.add_argument("--out", default="experiments/custom_tests", help="Output folder for annotated images")
    args = parser.parse_args()

    image_paths = collect_images(args.path)
    if not image_paths:
        print(f"No valid images found at: {args.path}")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading checkpoints on {device}...")

    clip_model = load_binary_model(CLIP_CKPT, "vit_base_patch16_clip_224.openai", device)
    face_model = load_binary_model(FACE_CKPT, "efficientnet_b0", device)
    face_detector = MediaPipeFaceDetector(min_detection_confidence=0.5, margin=0.25)
    clip_tf, face_tf = get_transforms()

    os.makedirs(args.out, exist_ok=True)
    print(f"Running inference on {len(image_paths)} image(s)...\n")

    for path in image_paths:
        img = Image.open(path).convert("RGB")
        name = os.path.basename(path)

        # 1. Whole-image AI-generated score (CLIP)
        ai_prob = predict_prob(clip_model, img, clip_tf, device)
        ai_label = "AI-GENERATED" if ai_prob >= 0.5 else "REAL"

        # 2. Face detection + per-face manipulation score (EfficientNet-B0)
        faces = face_detector.detect_and_crop(img)
        faces_results = []
        for face in faces:
            face_prob = predict_prob(face_model, face.crop, face_tf, device)
            faces_results.append((face, face_prob))

        print(f"=== {name} ===")
        print(f"  [Whole Image - CLIP]  {ai_label:12s} | Fake Prob: {ai_prob * 100:5.1f}%")

        if not faces_results:
            print("  [Face Analysis]       No faces detected")
        else:
            for face, f_prob in faces_results:
                f_label = "MANIPULATED" if f_prob >= 0.5 else "REAL"
                print(
                    f"  [Face #{face.face_id} - EffNet]   {f_label:12s} | "
                    f"Fake Prob: {f_prob * 100:5.1f}% (det conf: {face.confidence:.2f})"
                )

        annotated = draw_annotated(img, faces_results, ai_prob)
        save_path = os.path.join(args.out, f"checked_{name}")
        annotated.save(save_path)
        print(f"  -> Saved visual output: {save_path}\n")

    face_detector.close()


if __name__ == "__main__":
    main()