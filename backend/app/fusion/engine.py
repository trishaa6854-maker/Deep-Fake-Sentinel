from app.core.config import settings
from app.schemas.forensics import DetectorOutput, ForensicAssessment

def fuse_evidence(
    outputs: list[DetectorOutput], metadata: dict
) -> tuple[ForensicAssessment, str, str]:
    scores = [o.raw_score for o in outputs]
    peak = max(scores)
    spread = max(scores) - min(scores)

    if len(scores) > 1 and spread > 0.40:
        return (
            ForensicAssessment.INCONCLUSIVE,
            f"Model disagreement detected (spread: {spread:.2f}). Detectors produced divergent signals.",
            "Conflicting evidence across tasks; manual inspection of attribution maps is required."
        )

    if peak >= settings.THRESHOLD_SUSPICIOUS:
        exif_msg = (
            "EXIF metadata absent (consistent with synthetic generation or platform stripping)."
            if not metadata.get("exif_present")
            else f"EXIF metadata present (Software: {metadata.get('software') or 'None'})."
        )
        return (
            ForensicAssessment.SUSPICIOUS_INDICATORS,
            f"Detectors aligned on elevated anomaly indicators (peak score: {peak:.2f}).",
            f"Visual indicators exceed suspicion threshold. {exif_msg}"
        )

    if peak >= settings.THRESHOLD_INCONCLUSIVE_LOW:
        return (
            ForensicAssessment.INCONCLUSIVE,
            f"Scores fall inside the gray-zone uncertainty band (peak score: {peak:.2f}).",
            "Compression artifacts or lighting conditions may be obscuring forensic cues."
        )

    return (
        ForensicAssessment.NO_STRONG_INDICATORS,
        f"All detectors remained below suspicion threshold (peak score: {peak:.2f}).",
        "No strong manipulation indicators observed. Absence of indicators does not prove authenticity."
    )