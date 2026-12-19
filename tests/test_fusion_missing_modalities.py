import math
import pytest
from fusion_module.models.fusion_model import FusionModel
from echo_module.agent.echo_agent import echo_agent
from ecg_module.agent.ecg_agent import predict_ecg_signal
from clinical_module.agent.clinical_agent import clinical_agent
from api.repositories.prediction_repository import PredictionRepository


@pytest.fixture
def fusion_model():
    return FusionModel()


# ── TEST 1: All three modalities available ─────────────────────────────────────
def test_all_three_modalities_available(fusion_model):
    res = fusion_model.predict(
        echo={"level": "High", "score": 0.80, "status": "success"},
        ecg={"level": "High", "score": 0.85, "status": "success"},
        clinical={"level": "High", "score": 0.90, "status": "success"},
    )
    # S = (0.4*3 + 0.3*3 + 0.3*3) / (0.4 + 0.3 + 0.3) = 3.0 / 1.0 = 3.0
    assert res["final_level"] == "High"
    assert res["fused_score"] == 3.0
    assert res["normalized_fusion_score"] == 100.0
    assert res["risk_percentage"] == 100.0
    assert res["modality_coverage"] == 1.0
    expected_conf = round(0.4 * 0.90 + 0.3 * 0.85 + 0.3 * 0.80, 4)
    assert res["weighted_confidence"] == expected_conf
    assert set(res["available_modalities"]) == {"clinical", "ecg", "echo"}
    assert res["status"] == "success"


# ── TEST 2: Clinical + ECG only (Echo missing) ─────────────────────────────────
def test_clinical_plus_ecg_only(fusion_model):
    echo_missing = echo_agent(None)
    res = fusion_model.predict(
        echo=echo_missing,
        ecg={"level": "Medium", "score": 0.70, "status": "success"},
        clinical={"level": "High", "score": 0.80, "status": "success"},
    )
    # S = (0.4*3 + 0.3*2) / (0.4 + 0.3) = (1.2 + 0.6) / 0.7 = 1.8 / 0.7 = 2.5714
    assert res["final_level"] == "High"
    assert res["fused_score"] == 2.5714
    assert res["normalized_fusion_score"] == 85.71
    assert res["modality_coverage"] == 0.70
    expected_conf = round((0.4 * 0.80 + 0.3 * 0.70) / 0.7, 4)
    assert res["weighted_confidence"] == expected_conf
    assert set(res["available_modalities"]) == {"clinical", "ecg"}
    assert "echo" in res["missing_modalities"]


# ── TEST 3: Clinical + Echo only (ECG missing) ─────────────────────────────────
def test_clinical_plus_echo_only(fusion_model):
    ecg_missing = predict_ecg_signal(None)
    res = fusion_model.predict(
        echo={"level": "Low", "score": 0.80, "status": "success"},
        ecg=ecg_missing,
        clinical={"level": "Low", "score": 0.90, "status": "success"},
    )
    # S = (0.4*1 + 0.3*1) / (0.4 + 0.3) = 0.7 / 0.7 = 1.0
    assert res["final_level"] == "Low"
    assert res["fused_score"] == 1.0
    assert res["normalized_fusion_score"] == 33.33
    assert res["modality_coverage"] == 0.70
    assert set(res["available_modalities"]) == {"clinical", "echo"}
    assert "ecg" in res["missing_modalities"]


# ── TEST 4: ECG + Echo only (Clinical missing) ─────────────────────────────────
def test_ecg_plus_echo_only(fusion_model):
    clin_missing = clinical_agent(None)
    res = fusion_model.predict(
        echo={"level": "High", "score": 0.80, "status": "success"},
        ecg={"level": "Medium", "score": 0.70, "status": "success"},
        clinical=clin_missing,
    )
    # S = (0.3*3 + 0.3*2) / (0.3 + 0.3) = (0.9 + 0.6) / 0.6 = 1.5 / 0.6 = 2.50
    assert res["final_level"] == "High"
    assert res["fused_score"] == 2.50
    assert res["normalized_fusion_score"] == 83.33
    assert res["modality_coverage"] == 0.60
    assert set(res["available_modalities"]) == {"ecg", "echo"}
    assert "clinical" in res["missing_modalities"]


# ── TEST 5: Clinical only (ECG & Echo missing) ─────────────────────────────────
def test_clinical_only(fusion_model):
    res = fusion_model.predict(
        echo=echo_agent(None),
        ecg=predict_ecg_signal(None),
        clinical={"level": "Medium", "score": 0.85, "status": "success"},
    )
    # S = (0.4*2) / 0.4 = 2.0
    assert res["final_level"] == "Medium"
    assert res["fused_score"] == 2.0
    assert res["normalized_fusion_score"] == 66.67
    assert res["modality_coverage"] == 0.40
    assert res["weighted_confidence"] == 0.85
    assert res["available_modalities"] == ["clinical"]


# ── TEST 6: ECG only (Clinical & Echo missing) ─────────────────────────────────
def test_ecg_only(fusion_model):
    res = fusion_model.predict(
        echo=echo_agent(None),
        ecg={"level": "High", "score": 0.75, "status": "success"},
        clinical=clinical_agent(None),
    )
    # S = (0.3*3) / 0.3 = 3.0
    assert res["final_level"] == "High"
    assert res["fused_score"] == 3.0
    assert res["normalized_fusion_score"] == 100.0
    assert res["modality_coverage"] == 0.30
    assert res["weighted_confidence"] == 0.75
    assert res["available_modalities"] == ["ecg"]


# ── TEST 7: Echo only (Clinical & ECG missing) ─────────────────────────────────
def test_echo_only(fusion_model):
    res = fusion_model.predict(
        echo={"level": "Low", "score": 0.90, "status": "success"},
        ecg=predict_ecg_signal(None),
        clinical=clinical_agent(None),
    )
    # S = (0.3*1) / 0.3 = 1.0
    assert res["final_level"] == "Low"
    assert res["fused_score"] == 1.0
    assert res["normalized_fusion_score"] == 33.33
    assert res["modality_coverage"] == 0.30
    assert res["weighted_confidence"] == 0.90
    assert res["available_modalities"] == ["echo"]


# ── TEST 8: No modalities available ───────────────────────────────────────────
def test_no_modalities_available(fusion_model):
    res = fusion_model.predict(
        echo=echo_agent(None),
        ecg=predict_ecg_signal(None),
        clinical=clinical_agent(None),
    )
    assert res["final_level"] == "Unknown"
    assert res["normalized_fusion_score"] == 0.0
    assert res["risk_percentage"] == 0.0
    assert res["fused_score"] == 0.0
    assert res["weighted_confidence"] == 0.0
    assert res["modality_coverage"] == 0.0
    assert res["status"] == "unavailable"
    assert len(res["available_modalities"]) == 0


# ── TEST 9: Invalid ECG input handling ────────────────────────────────────────
def test_invalid_ecg_input(fusion_model):
    ecg_invalid = predict_ecg_signal("non_existent_waveform.csv")
    assert ecg_invalid["level"] is None
    assert ecg_invalid["status"] == "invalid_input"

    # Verify invalid ECG is excluded from fusion and does not dilute clinical score
    res = fusion_model.predict(
        echo=echo_agent(None),
        ecg=ecg_invalid,
        clinical={"level": "High", "score": 0.90, "status": "success"},
    )
    assert res["final_level"] == "High"
    assert res["fused_score"] == 3.0
    assert "ecg" in res["failed_modalities"]
    assert "ecg" not in res["available_modalities"]


# ── TEST 10: Missing Echo input handling ──────────────────────────────────────
def test_missing_echo_input(fusion_model):
    echo_missing = echo_agent(None)
    assert echo_missing["level"] is None
    assert echo_missing["status"] == "missing"
    assert echo_missing["score"] == 0.0

    # Ensure missing echo does not inject dummy 0.15 or dilute High clinical
    res = fusion_model.predict(
        echo=echo_missing,
        ecg=predict_ecg_signal(None),
        clinical={"level": "High", "score": 0.90, "status": "success"},
    )
    assert res["final_level"] == "High"
    assert res["fused_score"] == 3.0
    assert "echo" in res["missing_modalities"]


# ── TEST 11: Genuine Low-risk predictions preserved ───────────────────────────
def test_genuine_low_risk_predictions(fusion_model):
    res = fusion_model.predict(
        echo={"level": "Low", "score": 0.85, "status": "success"},
        ecg={"level": "Low", "score": 0.92, "status": "success"},
        clinical={"level": "Low", "score": 0.88, "status": "success"},
    )
    assert res["final_level"] == "Low"
    assert res["fused_score"] == 1.0
    assert res["normalized_fusion_score"] == 33.33
    assert res["status"] == "success"
    assert res["modality_coverage"] == 1.0


# ── TEST 12: Invalid confidence values (NaN, Inf, negatives, >1) ──────────────
def test_invalid_confidence_values(fusion_model):
    res = fusion_model.predict(
        echo={"level": "High", "score": float("nan"), "status": "success"},
        ecg={"level": "High", "score": float("inf"), "status": "success"},
        clinical={"level": "High", "score": -0.5, "status": "success"},
    )
    assert res["final_level"] == "High"
    assert res["fused_score"] == 3.0
    assert not math.isnan(res["weighted_confidence"])
    assert not math.isinf(res["weighted_confidence"])
    assert 0.0 <= res["weighted_confidence"] <= 1.0


# ── TEST 13: Unknown or unrecognized risk labels ──────────────────────────────
def test_unknown_risk_labels(fusion_model):
    res = fusion_model.predict(
        echo={"level": "BOGUS_LEVEL", "score": 0.80, "status": "success"},
        ecg={"level": "Critical", "score": 0.90, "status": "success"},
        clinical={"level": "High", "score": 0.90, "status": "success"},
    )
    # Only clinical is valid
    assert res["final_level"] == "High"
    assert res["fused_score"] == 3.0
    assert res["modality_coverage"] == 0.40
    assert res["available_modalities"] == ["clinical"]


# ── TEST 14: Failed modalities never included in fusion ───────────────────────
def test_failed_modalities_excluded(fusion_model):
    res = fusion_model.predict(
        echo={"level": "High", "score": 0.80, "status": "model_error"},
        ecg={"level": "High", "score": 0.90, "status": "invalid_input"},
        clinical={"level": "Medium", "score": 0.85, "status": "success"},
    )
    assert res["final_level"] == "Medium"
    assert res["fused_score"] == 2.0
    assert res["modality_coverage"] == 0.40
    assert res["available_modalities"] == ["clinical"]
    assert set(res["failed_modalities"]) == {"echo", "ecg"}


# ── TEST 15: No-modality requests rejected from database save ─────────────────
def test_no_modality_rejects_persistence():
    repo = PredictionRepository(db=None)
    unavailable_payload = {
        "prediction": {
            "clinical": {"level": None, "score": 0.0},
            "ecg": {"level": None, "score": 0.0},
            "echo": {"level": None, "score": 0.0},
            "fusion": {"final_level": "Unknown", "status": "unavailable", "risk_percentage": 0.0},
            "rag": {"explanation": "None"},
        }
    }
    with pytest.raises(ValueError, match="no valid modality outputs available"):
        repo.save(patient_db_id=1, prediction=unavailable_payload)
