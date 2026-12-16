import os
import csv
import argparse
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
import timm
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix
from tqdm import tqdm

from ml.face_manipulation.face_detector import MediaPipeFaceDetector


IMAGENET_MEAN = [0.48145466, 0.4578275, 0.40821073]
IMAGENET_STD = [0.26862954, 0.26130258, 0.27577711]
FACE_CKPT = "ml/checkpoints/face_manipulation/clip_vit_b16_faces_best.pt"


def load_face_model(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch = ckpt.get("model_name", "efficientnet_b0")
    model = timm.create_model(arch, pretrained=False, num_classes=1)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model


def load_samples_from_csv(csv_path: str, max_samples: int):
    samples = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            samples.append((row["filepath"], int(row["label"])))
            if max_samples and len(samples) >= max_samples:
                break
    return samples


def load_samples_from_folder(folder_path: str, max_samples: int):
    """Expects <folder_path>/real/ and <folder_path>/fake/ subfolders (e.g., FF++ or Celeb-DF)."""
    exts = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
    samples = []
    for sub, label in [("real", 0), ("fake", 1)]:
        sub_dir = os.path.join(folder_path, sub)
        if not os.path.isdir(sub_dir):
            continue
        files = [os.path.join(sub_dir, f) for f in sorted(os.listdir(sub_dir)) if f.lower().endswith(exts)]
        if max_samples:
            files = files[: max_samples // 2]
        samples.extend([(fp, label) for fp in files])
    return samples


@torch.no_grad()
def evaluate_cross_dataset(source: str, max_samples: int = 1000, use_mediapipe: bool = True):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_face_model(FACE_CKPT, device)
    detector = MediaPipeFaceDetector(min_detection_confidence=0.5, margin=0.25) if use_mediapipe else None

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    if os.path.isfile(source) and source.endswith(".csv"):
        samples = load_samples_from_csv(source, max_samples)
    elif os.path.isdir(source):
        samples = load_samples_from_folder(source, max_samples)
    else:
        raise ValueError(f"Unsupported source path: {source}")

    print(f"Loaded {len(samples)} candidate images from {source} (MediaPipe crop: {use_mediapipe})")

    y_true, y_prob = [], []
    skipped_no_face = 0

    for fp, label in tqdm(samples, desc="Cross-Dataset Eval"):
        try:
            img = Image.open(fp).convert("RGB")
        except Exception:
            continue

        if detector is not None:
            faces = detector.detect_and_crop(img)
            if not faces:
                skipped_no_face += 1
                continue
            # Use the largest detected face in the image
            face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            target_img = face.crop
        else:
            target_img = img

        tensor = tf(target_img).unsqueeze(0).to(device)
        prob = float(torch.sigmoid(model(tensor)).item())
        y_true.append(label)
        y_prob.append(prob)

    if detector is not None:
        detector.close()

    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    y_pred = (y_prob >= 0.5).astype(int)

    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) == 2 else float("nan")
    tn, fp_cnt, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    print("\n=== Cross-Dataset Evaluation Results ===")
    print(f"Evaluated faces : {len(y_true)} (skipped {skipped_no_face} non-face images)")
    print(f"Accuracy        : {acc:.4f}")
    print(f"Precision       : {prec:.4f}")
    print(f"Recall (Fake)   : {rec:.4f}")
    print(f"F1 Score        : {f1:.4f}")
    print(f"ROC-AUC         : {auc:.4f}")
    print(f"Confusion Matrix: TN={tn}, FP={fp_cnt}, FN={fn}, TP={tp}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cross-dataset benchmark for Facial Manipulation model.")
    parser.add_argument("--source", default="datasets/openfake_5k/metadata.csv", help="CSV manifest or folder with real/ and fake/")
    parser.add_argument("--max-samples", type=int, default=1000, help="Max candidate images to scan")
    parser.add_argument("--no-mediapipe", action="store_true", help="Skip MediaPipe if images are already cropped faces")
    args = parser.parse_args()

    evaluate_cross_dataset(args.source, args.max_samples, use_mediapipe=not args.no_mediapipe)