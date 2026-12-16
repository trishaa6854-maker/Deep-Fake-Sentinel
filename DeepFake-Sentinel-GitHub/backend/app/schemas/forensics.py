from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ForensicAssessment(str, Enum):
    NO_STRONG_INDICATORS = "No strong manipulation indicators detected"
    SUSPICIOUS_INDICATORS = "Suspicious manipulation indicators detected"
    INCONCLUSIVE = "Inconclusive — insufficient or conflicting evidence"


class JobStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class DetectorOutput(BaseModel):
    model_name: str
    model_version: str
    task: str
    raw_score: float = Field(..., ge=0.0, le=1.0)
    heatmap_url: Optional[str] = None


class FrameTimelinePoint(BaseModel):
    frame_index: int
    timestamp_sec: float
    raw_score: float


class ForensicReportSchema(BaseModel):
    analysis_id: str
    created_at: datetime
    media_type: str
    sha256_hash: str
    metadata: Dict[str, Any]
    final_assessment: ForensicAssessment
    confidence_note: str
    detector_outputs: List[DetectorOutput]
    frame_timeline: Optional[List[FrameTimelinePoint]] = None
    agreement_summary: str
    limitations: List[str]
    heatmap_url: Optional[str] = None
    faces: List[Dict[str, Any]] = Field(default_factory=list)


class JobStatusResponse(BaseModel):
    job_id: str
    status: JobStatus
    progress: str
    sha256_hash: str
    error_message: Optional[str] = None
    report: Optional[ForensicReportSchema] = None

class ClaudeExplanationResponse(BaseModel):
    explanation: str
    model: str
    