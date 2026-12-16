from app.core.config import settings
from app.schemas.forensics import DetectorOutput, ForensicAssessment


def fuse_evidence(
    outputs: list[DetectorOutput], metadata: dict
) -> tuple[ForensicAssessment, str, str]:
    by_task = {o.task: o.raw_score for o in outputs}
    ai_score = by_task.get("ai_generation", by_task.get("video_ai_generation_agg", 0.0))
    face_score = by_task.get("face_manipulation", by_task.get("video_face_manipulation_agg", 0.0))
    faces_detected = int(metadata.get("faces_detected", 1 if face_score > 0 else 0))

    ai_flagged = ai_score >= 0.55
    face_flagged = faces_detected > 0 and face_score >= 0.60
    peak = max(ai_score, face_score)

    if ai_flagged or face_flagged:
        if ai_flagged and face_flagged:
            summary = f"Both detectors flagged anomalies (AI: {ai_score:.2f}, Face: {face_score:.2f})."
        elif face_flagged:
            summary = f"Facial manipulation detector flagged localized anomalies (Face: {face_score:.2f})."
        else:
            summary = f"Whole-image AI detector flagged synthetic generation cues (AI: {ai_score:.2f})."

        exif_msg = (
            "EXIF metadata absent (consistent with synthetic generation or platform stripping)."
            if not metadata.get("exif_present")
            else f"EXIF metadata present (Software: {metadata.get('software') or 'None'})."
        )
        return (
            ForensicAssessment.SUSPICIOUS_INDICATORS,
            summary,
            f"Visual indicators exceed suspicion threshold (peak score: {peak:.2f}). {exif_msg}",
        )

    if peak >= settings.THRESHOLD_INCONCLUSIVE_LOW:
        return (
            ForensicAssessment.INCONCLUSIVE,
            f"Scores fall inside the gray-zone uncertainty band (peak score: {peak:.2f}).",
            "Compression artifacts, heavy filtering, or lighting conditions may be obscuring forensic cues.",
        )

    return (
        ForensicAssessment.NO_STRONG_INDICATORS,
        f"All detectors remained below suspicion threshold (peak score: {peak:.2f}).",
        "No strong manipulation indicators observed. Absence of indicators does not prove authenticity.",
    )
