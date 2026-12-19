from pydantic import BaseModel
from typing import Any, Dict, List, Optional


class AgentResult(BaseModel):
    level: Optional[str]
    score: float
    reason: str
    status: Optional[str] = "success"
    error: Optional[str] = None


class FusionResult(BaseModel):
    final_level: str
    risk_percentage: float
    normalized_fusion_score: Optional[float] = None
    fused_score: Optional[float] = None
    weighted_confidence: Optional[float] = None
    modality_coverage: Optional[float] = None
    available_modalities: Optional[List[str]] = None
    missing_modalities: Optional[List[str]] = None
    failed_modalities: Optional[List[str]] = None
    status: Optional[str] = "success"


class RagResult(BaseModel):
    explanation: str
    details: List[str]


class PredictResponse(BaseModel):
    clinical: AgentResult
    ecg: AgentResult
    echo: AgentResult
    fusion: FusionResult
    rag: RagResult


from uuid import UUID

class PredictEndpointResponse(BaseModel):
    prediction: PredictResponse
    explanation: Dict[str, Any]
    digital_twin: Dict[str, Any]
    prediction_id: Optional[str] = None
    diagnosis_id: Optional[UUID] = None