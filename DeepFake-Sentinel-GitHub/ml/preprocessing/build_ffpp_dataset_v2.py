import os
import csv
import random
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from ml.face_manipulation.face_detector import MediaPipeFaceDetector

FAKE_METHODS = [
    "DeepFakeDetection",
    "Deepfakes",
    "Face2Face",
    "FaceShifter",
    "FaceSwap",
    "NeuralTextures",
]
REAL_FOLDER = "original"

_worker_detector = None


def _init_worker():
    global _worker_detector
    _worker_detector = MediaPipeFaceDetector(min_detection_confidence=0.5, margin=0.25)


def _process_video(task):
    vp, label, method, split, frames_per_video, img_dir = task
    video_id = os.path.splitext(os.path.basename(vp))[0]

    cap = cv2.VideoCapture(vp)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return []

    indices = np.linspace(0, max(0, total_frames - 1), frames_per_video, dtype=int)
    rows = []

    for frame_idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = _worker_detector.detect_and_crop(Image.fromarray(rgb))
        if not faces:
            continue

        largest = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        crop = largest.crop.resize((256, 256), Image.Resampling.BICUBIC)

        fname = f"{split}_{method}_{video_id}_f{int(frame_idx):04d}.jpg"
        save_path = os.path.join(img_dir, fname)
        crop.save(save_path, format="JPEG", quality=94)
        rows.append([save_path, label, method, video_id, split])

    cap.release()
    return rows


def list_videos(folder: str):
    exts = (".mp4", ".avi", ".mov", ".mkv")
    if not os.path.isdir(folder):
        return []
    return [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.lower().endswith(exts)]


def assign_video_splits(videos, train_ratio=0.80, val_ratio=0.10):
    n = len(videos)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    out = []
    for i, vp in enumerate(videos):
        if i < n_train:
            out.append((vp, "train"))
        elif i < n_train + n_val:
            out.append((vp, "val"))
        else:
            out.append((vp, "test"))
    return out


def main():
    parser = argparse.ArgumentParser(description="Build ~48K balanced FF++ C23 face dataset with multiprocessing.")
    parser.add_argument("--ffpp-root", default="datasets/ffpp_c23_raw")
    parser.add_argument("--out-dir", default="datasets/ffpp_c23_v2")
    parser.add_argument("--fake-videos-per-method", type=int, default=500)
    parser.add_argument("--fake-frames", type=int, default=8)
    parser.add_argument("--real-frames", type=int, default=24)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    img_dir = os.path.join(args.out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    manifest_path = os.path.join(args.out_dir, "metadata.csv")

    tasks = []

    real_videos = list_videos(os.path.join(args.ffpp_root, REAL_FOLDER))
    rng.shuffle(real_videos)
    for vp, split in assign_video_splits(real_videos):
        tasks.append((vp, 0, REAL_FOLDER, split, args.real_frames, img_dir))

    for method in FAKE_METHODS:
        fake_videos = list_videos(os.path.join(args.ffpp_root, method))
        rng.shuffle(fake_videos)
        for vp, split in assign_video_splits(fake_videos[: args.fake_videos_per_method]):
            tasks.append((vp, 1, method, split, args.fake_frames, img_dir))

    print(f"Extracting from {len(tasks)} videos using {args.workers} CPU workers...")
    all_rows = []

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
        futures = [ex.submit(_process_video, t) for t in tasks]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Building FF++ v2"):
            all_rows.extend(fut.result())

    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filepath", "label", "method", "video_id", "split"])
        writer.writerows(all_rows)

    for s in ("train", "val", "test"):
        r_cnt = sum(1 for r in all_rows if r[4] == s and r[1] == 0)
        f_cnt = sum(1 for r in all_rows if r[4] == s and r[1] == 1)
        print(f"Split [{s:5s}] -> Real: {r_cnt} | Fake: {f_cnt} | Total: {r_cnt + f_cnt}")

    print(f"\nManifest saved to: {manifest_path}")


if __name__ == "__main__":
    main()