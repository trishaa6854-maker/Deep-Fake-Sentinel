import hashlib
from fastapi import UploadFile, HTTPException

def detect_mime_from_header(header: bytes) -> str | None:
    """Inspect binary magic bytes instead of trusting file extensions."""
    if header.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return "image/webp"
    if len(header) >= 12 and header[4:8] == b"ftyp":
        brand = header[8:12]
        if brand in (b"qt  ",):
            return "video/quicktime"
        return "video/mp4"
    return None

async def validate_and_hash_upload(
    file: UploadFile, expected_kind: str, max_bytes: int
) -> tuple[bytes, str, str]:
    content = await file.read()

    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > max_bytes:
        raise HTTPException(status_code=413, detail="File exceeds maximum allowed size.")

    detected_mime = detect_mime_from_header(content[:32])
    allowed = (
        {"image/jpeg", "image/png", "image/webp"}
        if expected_kind == "image"
        else {"video/mp4", "video/quicktime"}
    )

    if detected_mime not in allowed:
        raise HTTPException(
            status_code=415,
            detail=f"Invalid file signature. Expected {expected_kind}, detected {detected_mime or 'unknown binary'}."
        )

    sha256_hash = hashlib.sha256(content).hexdigest()
    return content, sha256_hash, detected_mime