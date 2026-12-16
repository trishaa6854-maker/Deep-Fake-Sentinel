import os
import csv
import random
import argparse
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


def list_videos(folder: str):
    exts = (".mp4", ".avi", ".mov", ".mkv")
    if not os.path.isdir(folder):
        return []
    return [
        os.path.join(folder, f)
        for f in sorted(os.listdir(folder))
        if f.lower().endswith(exts)
    ]


def extract_crops_from_video(video_path: str, detector: MediaPipeFaceDetector, frames_per_video: int):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return []

    indices = np.linspace(0, max(0, total_frames - 1), frames_per_video, dtype=int)
    crops = []

    for frame_idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        faces = detector.detect_and_crop(pil_img)
        if not faces:
            continue

        # Take the largest detected face in the frame
        largest = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        crops.append((int(frame_idx), largest.crop))

    cap.release()
    return crops


def main():
    parser = argparse.ArgumentParser(description="Extract balanced MediaPipe face crops from FF++ videos.")
    parser.add_argument("--ffpp-root", required=True, help="Root folder containing original/ and fake method folders")
    parser.add_argument("--out-dir", default="datasets/ffpp_c23_faces", help="Output directory for crops and metadata.csv")
    parser.add_argument("--fake-videos-per-method", type=int, default=30, help="Videos to sample per fake method (6 methods)")
    parser.add_argument("--frames-per-video", type=int, default=8, help="Evenly spaced frames to extract per video")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    img_dir = os.path.join(args.out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    manifest_path = os.path.join(args.out_dir, "metadata.csv")

    # Build balanced video list: 6 * fake_videos_per_method real videos vs. fake_videos_per_method per fake folder
    tasks = []

    real_videos = list_videos(os.path.join(args.ffpp_root, REAL_FOLDER))
    rng.shuffle(real_videos)
    real_target = args.fake_videos_per_method * len(FAKE_METHODS)
    for vp in real_videos[:real_target]:
        tasks.append((vp, 0, REAL_FOLDER))

    for method in FAKE_METHODS:
        fake_videos = list_videos(os.path.join(args.ffpp_root, method))
        rng.shuffle(fake_videos)
        for vp in fake_videos[: args.fake_videos_per_method]:
            tasks.append((vp, 1, method))

    print(f"Selected {len(tasks)} videos total ({real_target} real + {args.fake_videos_per_method} x {len(FAKE_METHODS)} fake)")

    detector = MediaPipeFaceDetector(min_detection_confidence=0.5, margin=0.25)
    rows = []

    for vp, label, method in tqdm(tasks, desc="Extracting FF++ face crops"):
        video_id = os.path.splitext(os.path.basename(vp))[0]
        crops = extract_crops_from_video(vp, detector, args.frames_per_video)

        for frame_idx, crop in crops:
            crop = crop.resize((256, 256), Image.Resampling.BICUBIC)
            fname = f"{method}_{video_id}_f{frame_idx:04d}.jpg"
            save_path = os.path.join(img_dir, fname)
            crop.save(save_path, format="JPEG", quality=92)
            rows.append([save_path, label, method, video_id])

    detector.close()

    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filepath", "label", "method", "video_id"])
        writer.writerows(rows)

    real_n = sum(1 for r in rows if r[1] == 0)
    fake_n = sum(1 for r in rows if r[1] == 1)
    print(f"\nDone! Extracted {real_n} real and {fake_n} fake face crops.")
    print(f"Manifest saved to: {manifest_path}")


if __name__ == "__main__":
    main()