import io
import json
import subprocess
from pathlib import Path
from PIL import ExifTags, Image

def extract_image_metadata(image_bytes: bytes) -> dict:
    with Image.open(io.BytesIO(image_bytes)) as img:
        meta = {
            "format": img.format,
            "mode": img.mode,
            "width": img.width,
            "height": img.height,
            "exif_present": False,
            "software": None,
            "camera_make": None,
        }
        exif = img.getexif()
        if exif:
            meta["exif_present"] = True
            for tag_id, val in exif.items():
                tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                if tag_name == "Software":
                    meta["software"] = str(val)
                elif tag_name == "Make":
                    meta["camera_make"] = str(val)
        return meta

def probe_video_duration(video_path: Path) -> float:
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", str(video_path)
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(proc.stdout)
    return float(info.get("format", {}).get("duration", 0.0))

def extract_16_frames(video_path: Path, out_dir: Path, num_frames: int = 16) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    duration = probe_video_duration(video_path)
    if duration <= 0:
        raise ValueError("Video duration is invalid or zero.")

    fps = num_frames / duration
    output_pattern = str(out_dir / "frame_%03d.jpg")
    cmd = [
        "ffmpeg", "-i", str(video_path),
        "-vf", f"fps={fps:.4f}",
        "-vframes", str(num_frames),
        "-q:v", "2", output_pattern, "-y"
    ]
    subprocess.run(cmd, capture_output=True, check=True)

    extracted = []
    for idx, frame_path in enumerate(sorted(out_dir.glob("frame_*.jpg"))):
        ts = round((idx / num_frames) * duration, 2)
        extracted.append({"frame_index": idx, "timestamp_sec": ts, "path": frame_path})
    return extracted